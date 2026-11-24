//! CLI entrypoint for the `tominer-oc-helper` privileged OC helper daemon.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use tominer_hwmon::{InProcessOcBackend, InProcessOcConfig, MockOcBackend, OcBackend};
use tominer_oc_helper::server::OcHelperServer;
use tominer_oc_helper::OcHelperConfig;

#[cfg(windows)]
const DEFAULT_CLI_SOCKET: &str = tominer_hwmon::oc::helper_ipc::DEFAULT_WINDOWS_PIPE_NAME;
#[cfg(not(windows))]
const DEFAULT_CLI_SOCKET: &str = tominer_oc_helper::DEFAULT_SOCKET_PATH;

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

fn parse_octal_mode(raw: &str) -> Result<u32, String> {
    let trimmed = raw.trim();
    let digits = trimmed
        .strip_prefix("0o")
        .or_else(|| trimmed.strip_prefix("0O"))
        .unwrap_or(trimmed);
    if digits.is_empty() {
        return Err("socket mode must not be empty".to_string());
    }
    let mode = u32::from_str_radix(digits, 8)
        .map_err(|_| format!("invalid octal socket mode '{raw}' (expected e.g. 0660)"))?;
    if mode > 0o777 {
        return Err(format!(
            "socket mode '{raw}' exceeds 0777 (special setuid/setgid/sticky bits are disallowed)"
        ));
    }
    Ok(mode)
}

#[cfg(unix)]
fn resolve_group_gid(group_name: &str) -> Result<u32, String> {
    let c_name = std::ffi::CString::new(group_name)
        .map_err(|_| format!("socket group name '{group_name}' contains NUL byte"))?;
    // SAFETY: `c_name` is a valid NUL-terminated C string; `getgrnam` returns either NULL or a
    // pointer to a static `libc::group` struct whose `gr_gid` field is read immediately on the
    // main startup thread before spawning workers.
    let grp = unsafe { libc::getgrnam(c_name.as_ptr()) };
    if grp.is_null() {
        return Err(format!("unknown Unix group '{group_name}'"));
    }
    // SAFETY: Checked non-null above.
    Ok(unsafe { (*grp).gr_gid })
}

#[derive(Debug, Parser)]
#[command(
    name = "tominer-oc-helper",
    version,
    about = "Privileged local OC helper daemon for tominer"
)]
struct Cli {
    /// Unix domain socket path to bind (or Named Pipe path on Windows).
    #[arg(long, default_value = DEFAULT_CLI_SOCKET)]
    socket: PathBuf,

    /// Octal permissions applied to the Unix domain socket (default: 0660).
    #[arg(long = "socket-mode", value_name = "OCTAL", value_parser = parse_octal_mode, default_value = "0660")]
    socket_mode: u32,

    /// Unix group name owning the socket (also authorized in SO_PEERCRED if --allow-gid is unset).
    #[arg(long = "socket-group", value_name = "GROUP")]
    socket_group: Option<String>,

    /// State directory for persisting atomic 0600 `oc-baseline.json` crash-recovery baselines.
    #[arg(long = "state-dir", value_name = "DIR")]
    state_dir: Option<PathBuf>,

    /// Allowed peer effective UID (repeatable; defaults to current effective UID when no UID/GID is given).
    #[arg(long = "allow-uid", value_name = "UID")]
    allow_uid: Vec<u32>,

    /// Allowed peer effective GID (repeatable).
    #[arg(long = "allow-gid", value_name = "GID")]
    allow_gid: Vec<u32>,

    /// Dead-man lease timeout in seconds before automatic baseline rollback.
    #[arg(long, default_value_t = tominer_hwmon::HELPER_LEASE_SECS)]
    lease_secs: u64,

    /// Use an in-memory mock OC backend for testing and dry runs.
    #[arg(long)]
    mock: bool,
}

#[cfg(unix)]
extern "C" fn handle_termination_signal(_sig: libc::c_int) {
    SHUTDOWN.store(true, Ordering::Release);
}

#[cfg(unix)]
fn install_signal_handlers() {
    // SAFETY: `handle_termination_signal` is an async-signal-safe `extern "C"` function that
    // only performs an atomic store to `SHUTDOWN`. `sigaction` structs are zero-initialized
    // and valid for `SIGINT` and `SIGTERM`.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handle_termination_signal as *const () as usize;
        sa.sa_flags = 0;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
    }
}

#[cfg(windows)]
unsafe extern "system" fn handle_console_ctrl(_ctrl_type: u32) -> i32 {
    SHUTDOWN.store(true, Ordering::Release);
    1
}

#[cfg(windows)]
fn install_signal_handlers() {
    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(
            handler_routine: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    // SAFETY: `handle_console_ctrl` is an `extern "system"` callback that only performs an
    // atomic store to `SHUTDOWN` and returns `TRUE (1)`.
    unsafe {
        let _ = SetConsoleCtrlHandler(Some(handle_console_ctrl), 1);
    }
}

fn main() {
    let cli = Cli::parse();

    install_signal_handlers();

    let backend: Arc<dyn OcBackend> = if cli.mock {
        Arc::new(MockOcBackend::default())
    } else {
        Arc::new(InProcessOcBackend::open(InProcessOcConfig::default()))
    };

    #[cfg(unix)]
    let (socket_gid, allow_gids) = {
        let mut allow_gids = cli.allow_gid;
        let socket_gid = match cli.socket_group.as_deref() {
            Some(group) => match resolve_group_gid(group) {
                Ok(gid) => {
                    if allow_gids.is_empty() {
                        allow_gids.push(gid);
                    }
                    Some(gid)
                }
                Err(e) => {
                    eprintln!("tominer-oc-helper invalid --socket-group: {e}");
                    std::process::exit(1);
                }
            },
            None => None,
        };
        (socket_gid, allow_gids)
    };
    #[cfg(not(unix))]
    let (socket_gid, allow_gids): (Option<u32>, Vec<u32>) = {
        let _ = &cli.socket_group;
        (None, cli.allow_gid)
    };

    let config = OcHelperConfig {
        socket_path: cli.socket,
        socket_mode: cli.socket_mode,
        socket_gid,
        allow_uids: cli.allow_uid,
        allow_gids,
        lease_duration: Duration::from_secs(cli.lease_secs.max(1)),
        state_dir: cli.state_dir,
    };

    let server = match OcHelperServer::bind(config, backend) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("tominer-oc-helper failed to start: {e}");
            std::process::exit(1);
        }
    };

    server.run_until(&SHUTDOWN);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_systemd_unit_flags() {
        let cli = Cli::try_parse_from([
            "tominer-oc-helper",
            "--socket",
            "/run/tominer/oc-helper.sock",
            "--socket-mode",
            "0660",
            "--socket-group",
            "tominer",
            "--state-dir",
            "/var/lib/tominer",
        ])
        .unwrap();
        assert_eq!(cli.socket, PathBuf::from("/run/tominer/oc-helper.sock"));
        assert_eq!(cli.socket_mode, 0o660);
        assert_eq!(cli.socket_group.as_deref(), Some("tominer"));
        assert_eq!(cli.state_dir, Some(PathBuf::from("/var/lib/tominer")));
    }

    #[test]
    fn parse_octal_mode_rejects_special_bits_and_non_octal() {
        assert_eq!(parse_octal_mode("0660").unwrap(), 0o660);
        assert_eq!(parse_octal_mode("0o600").unwrap(), 0o600);
        assert!(parse_octal_mode("4755").is_err());
        assert!(parse_octal_mode("0999").is_err());
    }
}
