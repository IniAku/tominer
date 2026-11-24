//! Safe external lifecycle hook execution (`--startup-script`, `--reboot-script`).
//!
//! Scripts are executed directly via `std::process::Command::new(path)` with **zero**
//! `sh -c` shell interpolation.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use thiserror::Error;

/// Maximum bytes retained in memory per hook output stream (`stdout` / `stderr`).
/// Output beyond this limit is still drained to EOF so child pipes cannot fill and deadlock.
const MAX_HOOK_OUTPUT_BYTES: usize = 256 * 1024;

/// External hook classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookKind {
    Startup,
    Reboot,
}

impl HookKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Startup => "startup",
            Self::Reboot => "reboot",
        }
    }
}

/// Captured output from executing a lifecycle hook script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookOutput {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

/// Errors encountered while validating or running a lifecycle hook script.
#[derive(Debug, Error)]
pub enum HookError {
    #[error("hook script '{path}' does not exist")]
    Missing { path: PathBuf },

    #[error("hook script '{path}' is not a regular file")]
    NotAFile { path: PathBuf },

    #[error("hook script '{path}' is not executable")]
    NotExecutable { path: PathBuf },

    #[error("failed to spawn hook script '{path}': {source}")]
    Spawn {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("hook script '{path}' timed out after {timeout_secs}s")]
    Timeout { path: PathBuf, timeout_secs: u64 },

    #[error("I/O error while waiting for hook script '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Validates that `path` exists, is a regular file, and is executable (on Unix).
pub fn validate_hook_path(path: &Path) -> Result<(), HookError> {
    if !path.exists() {
        return Err(HookError::Missing {
            path: path.to_path_buf(),
        });
    }
    let meta = std::fs::metadata(path).map_err(|source| HookError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !meta.is_file() {
        return Err(HookError::NotAFile {
            path: path.to_path_buf(),
        });
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(HookError::NotExecutable {
                path: path.to_path_buf(),
            });
        }
    }

    Ok(())
}

/// Spawns a background reader thread that drains `pipe` to EOF while retaining at most
/// `max_capture` bytes in memory, preventing `> 64 KiB` pipe-buffer deadlocks.
fn spawn_bounded_pipe_drainer<R: Read + Send + 'static>(
    mut pipe: R,
    max_capture: usize,
) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut captured = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if captured.len() < max_capture {
                        let keep = (max_capture - captured.len()).min(n);
                        captured.extend_from_slice(&chunk[..keep]);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        captured
    })
}

/// Executes `path` directly via [`Command::new`] (no shell invocation), injecting `envs`
/// and enforcing `timeout`.
pub fn run_hook_script(
    path: &Path,
    envs: &[(&str, &str)],
    timeout: Duration,
) -> Result<HookOutput, HookError> {
    validate_hook_path(path)?;

    let mut cmd = Command::new(path);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_remove("TOMINER_API_KEY")
        .env_remove("TOMINER_PASSWORD")
        .env_remove("TOMINER_PROXY")
        .env_remove("TOMINER_PROXY_USER")
        .env_remove("TOMINER_PROXY_PASS");
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("TOMINER_INTERNAL_") {
            cmd.env_remove(k);
        }
    }
    for &(k, v) in envs {
        cmd.env(k, v);
    }

    let mut child = cmd.spawn().map_err(|source| HookError::Spawn {
        path: path.to_path_buf(),
        source,
    })?;

    // Drain stdout and stderr concurrently in bounded reader threads while polling exit/timeout
    // so hooks emitting > 64 KiB cannot fill the OS pipe buffer and deadlock.
    let stdout_handle = child
        .stdout
        .take()
        .map(|p| spawn_bounded_pipe_drainer(p, MAX_HOOK_OUTPUT_BYTES));
    let stderr_handle = child
        .stderr
        .take()
        .map(|p| spawn_bounded_pipe_drainer(p, MAX_HOOK_OUTPUT_BYTES));

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(HookError::Timeout {
                        path: path.to_path_buf(),
                        timeout_secs: timeout.as_secs(),
                    });
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(source) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(HookError::Io {
                    path: path.to_path_buf(),
                    source,
                });
            }
        }
    };

    let stdout_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    Ok(HookOutput {
        exit_code: status.code(),
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_hook_rejects_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does-not-exist.sh");
        assert!(matches!(
            validate_hook_path(&missing),
            Err(HookError::Missing { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn validate_and_run_executable_hook_script() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("hook.sh");
        std::fs::write(&script, "#!/bin/sh\necho \"hook=$TOMINER_HOOK\"\n").unwrap();

        // Non-executable file is rejected.
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(
            validate_hook_path(&script),
            Err(HookError::NotExecutable { .. })
        ));

        // Executable file runs cleanly with injected env.
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let out = run_hook_script(
            &script,
            &[("TOMINER_HOOK", HookKind::Startup.as_str())],
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.stdout.trim(), "hook=startup");
    }

    #[cfg(unix)]
    #[test]
    fn hook_script_scrubs_secret_and_internal_env_vars() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("envcheck.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\nprintf 'key=%s;pw=%s;px=%s;pu=%s;pp=%s;int=%s' \"$TOMINER_API_KEY\" \"$TOMINER_PASSWORD\" \"$TOMINER_PROXY\" \"$TOMINER_PROXY_USER\" \"$TOMINER_PROXY_PASS\" \"$TOMINER_INTERNAL_IPC_TOKEN\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        // Set env vars temporarily in this test process and verify child sees none of them.
        std::env::set_var("TOMINER_API_KEY", "secret-api-key");
        std::env::set_var("TOMINER_PASSWORD", "secret-pool-pw");
        std::env::set_var("TOMINER_PROXY", "socks5://alice:secret@127.0.0.1:1080");
        std::env::set_var("TOMINER_PROXY_USER", "alice");
        std::env::set_var("TOMINER_PROXY_PASS", "secret-proxy-pw");
        std::env::set_var("TOMINER_INTERNAL_IPC_TOKEN", "secret-ipc-tok");

        let out = run_hook_script(&script, &[], Duration::from_secs(5)).unwrap();

        std::env::remove_var("TOMINER_API_KEY");
        std::env::remove_var("TOMINER_PASSWORD");
        std::env::remove_var("TOMINER_PROXY");
        std::env::remove_var("TOMINER_PROXY_USER");
        std::env::remove_var("TOMINER_PROXY_PASS");
        std::env::remove_var("TOMINER_INTERNAL_IPC_TOKEN");

        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.stdout, "key=;pw=;px=;pu=;pp=;int=");
    }

    #[cfg(unix)]
    #[test]
    fn hook_script_drains_large_stdout_and_stderr_without_deadlock() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("bigout.sh");
        // Emit 320 KiB to stdout (> 64 KiB pipe buffer and > 256 KiB capture cap)
        // and 128 KiB to stderr (> 64 KiB pipe buffer).
        std::fs::write(
            &script,
            "#!/bin/sh\ndd if=/dev/zero bs=1024 count=320 2>/dev/null | tr '\\0' 'A'\ndd if=/dev/zero bs=1024 count=128 2>/dev/null | tr '\\0' 'B' >&2\n",
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let started = Instant::now();
        let out = run_hook_script(&script, &[], Duration::from_secs(5)).unwrap();
        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.stdout.len(), MAX_HOOK_OUTPUT_BYTES);
        assert_eq!(out.stderr.len(), 128 * 1024);
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "large hook output must drain concurrently without hitting timeout"
        );
    }
}
