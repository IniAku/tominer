//! Safe external lifecycle hook execution (`--startup-script`, `--reboot-script`).
//!
//! Scripts are executed directly via `std::process::Command::new(path)` with **zero**
//! `sh -c` shell interpolation.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use thiserror::Error;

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

    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                let output = child.wait_with_output().map_err(|source| HookError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
                return Ok(HookOutput {
                    exit_code: output.status.code(),
                    stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
                    stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
                });
            }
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
    }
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
            "#!/bin/sh\nprintf 'key=%s;pw=%s;pp=%s;int=%s' \"$TOMINER_API_KEY\" \"$TOMINER_PASSWORD\" \"$TOMINER_PROXY_PASS\" \"$TOMINER_INTERNAL_IPC_TOKEN\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        // Set env vars temporarily in this test process and verify child sees none of them.
        std::env::set_var("TOMINER_API_KEY", "secret-api-key");
        std::env::set_var("TOMINER_PASSWORD", "secret-pool-pw");
        std::env::set_var("TOMINER_PROXY_PASS", "secret-proxy-pw");
        std::env::set_var("TOMINER_INTERNAL_IPC_TOKEN", "secret-ipc-tok");

        let out = run_hook_script(&script, &[], Duration::from_secs(5)).unwrap();

        std::env::remove_var("TOMINER_API_KEY");
        std::env::remove_var("TOMINER_PASSWORD");
        std::env::remove_var("TOMINER_PROXY_PASS");
        std::env::remove_var("TOMINER_INTERNAL_IPC_TOKEN");

        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.stdout, "key=;pw=;pp=;int=");
    }
}
