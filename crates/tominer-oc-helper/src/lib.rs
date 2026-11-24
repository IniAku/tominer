//! Privileged out-of-process OC helper daemon (`tominer-oc-helper`).
//!
//! Listens on a local Unix domain socket (Linux/Unix) with `SO_PEERCRED` caller
//! authentication, bounded length-prefixed JSON IPC (`tominer_hwmon::oc::helper_ipc`),
//! PCI/UUID identity pinning via [`tominer_hwmon::OcController`], and automatic
//! dead-man lease rollback on client disconnect, lease expiry, or termination signal.

pub mod server;

use std::path::PathBuf;
use std::time::Duration;

use tominer_hwmon::HELPER_LEASE_SECS;

/// Default Unix domain socket path for `tominer-oc-helper`.
pub const DEFAULT_SOCKET_PATH: &str = "/run/tominer-oc-helper/oc.sock";

/// Default Unix socket file permissions (`0o660`).
pub const DEFAULT_SOCKET_MODE: u32 = 0o660;

/// Configuration for [`server::OcHelperServer`].
#[derive(Debug, Clone)]
pub struct OcHelperConfig {
    /// Unix domain socket path to bind.
    pub socket_path: PathBuf,
    /// Unix socket permissions applied after bind (masked to `0o777`, default `0o660`).
    pub socket_mode: u32,
    /// Optional Unix group ID (`chown`) applied to the bound socket file.
    pub socket_gid: Option<u32>,
    /// Allowed peer effective UIDs. When both `allow_uids` and `allow_gids` are empty,
    /// defaults to `[current_euid()]`.
    pub allow_uids: Vec<u32>,
    /// Allowed peer effective GIDs.
    pub allow_gids: Vec<u32>,
    /// Dead-man lease timeout: if no request/heartbeat arrives within this duration,
    /// all active OC mutations are rolled back and the session is closed.
    pub lease_duration: Duration,
    /// Optional state directory for persisting `oc-baseline.json` crash-recovery baselines.
    pub state_dir: Option<PathBuf>,
}

impl Default for OcHelperConfig {
    fn default() -> Self {
        Self {
            socket_path: PathBuf::from(DEFAULT_SOCKET_PATH),
            socket_mode: DEFAULT_SOCKET_MODE,
            socket_gid: None,
            allow_uids: Vec::new(),
            allow_gids: Vec::new(),
            lease_duration: Duration::from_secs(HELPER_LEASE_SECS),
            state_dir: None,
        }
    }
}

/// Errors returned by `tominer-oc-helper` server initialization or runtime.
#[derive(Debug, thiserror::Error)]
pub enum OcHelperError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("OC backend error: {0}")]
    Oc(#[from] tominer_hwmon::OcError),

    #[error("unsupported platform: {0}")]
    UnsupportedPlatform(String),
}
