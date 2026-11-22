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

    let config = OcHelperConfig {
        socket_path: cli.socket,
        allow_uids: cli.allow_uid,
        allow_gids: cli.allow_gid,
        lease_duration: Duration::from_secs(cli.lease_secs.max(1)),
        state_dir: None,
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
