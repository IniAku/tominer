//! Canonical exit-code contract and supervisor drain/rate-limit constants for `tominer`.
//!
//! Exit code `71` is permanently prohibited (never defined or emitted); if ever returned
//! by external corruption it is classified as [`ExitClassification::UnknownAbnormal`].

use std::process::ExitStatus;

use serde::{Deserialize, Serialize};

/// Clean shutdown (`SIGINT`/`SIGTERM`, `--help`, `--version`, `--list-devices`, `init-config`, `tune`).
pub const EXIT_OK: i32 = 0;

/// Semantic, cross-flag, config schema, or fatal hardware error.
pub const EXIT_ERROR: i32 = 1;

/// Fail-fast CLI syntax, unknown flag, enum, URI, or numeric range error.
pub const EXIT_CLI_ERROR: i32 = 2;

/// Terminal: all usable GPUs retired (failed self-test, unsupported arch, or fault budget exhausted).
pub const EXIT_ALL_GPUS_RETIRED: i32 = 70;

/// Recoverable GPU / driver context fault (triggers post-fault `vram_check` quarantine).
pub const EXIT_GPU_FAULT: i32 = 72;

/// Live API configuration reload (`PUT /config`, `DELETE /config/overlay`).
pub const EXIT_CONFIG_RELOAD: i32 = 73;

/// GPU mining thread freeze watchdog restart.
pub const EXIT_FREEZE_WATCHDOG: i32 = 74;

/// Maximum seconds to drain verified shares before terminal `exit 70`.
pub const DRAIN_ALL_RETIRED_SECS: u64 = 30;

/// Maximum seconds to drain verified shares before recoverable `exit 72` or `exit 73`.
pub const DRAIN_GPU_FAULT_SECS: u64 = 5;

/// Age in seconds after which stale fault/freeze report logs are purged (`1 hour`).
pub const STALE_FAULT_LOG_SECS: u64 = 3600;

/// Continuous healthy runtime in seconds required to reset fault & freeze restart counters (`30 min`).
pub const CLEAN_RUN_RESET_SECS: u64 = 1800;

/// Maximum API `exit 73` configuration reloads permitted within [`RECONFIG_WINDOW_SECS`].
pub const MAX_RECONFIGS_PER_HOUR: u32 = 12;

/// Rolling window in seconds for the API reconfiguration rate cap (`1 hour`).
pub const RECONFIG_WINDOW_SECS: u64 = 3600;

/// Semantic classification of a worker process exit code or signal termination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExitClassification {
    /// Clean exit (`0`).
    Clean,
    /// Fatal semantic/config/hardware error (`1`).
    Error,
    /// Fail-fast CLI syntax/range error (`2`).
    CliError,
    /// All GPUs retired (`70`), terminal.
    AllGpusRetired,
    /// Recoverable GPU fault (`72`), triggers bounded restart + VRAM quarantine.
    GpuFault,
    /// Live API configuration reload (`73`), rate-capped per hour.
    ConfigReload,
    /// Watchdog freeze restart (`74`), bounded restart with clean-run reset.
    FreezeWatchdog,
    /// Process terminated by an unhandled OS signal (Unix).
    Signal(i32),
    /// Any other unrecognized exit code (including prohibited code `71`).
    UnknownAbnormal(i32),
}

impl ExitClassification {
    /// Returns `true` if the supervisor must NOT restart the worker and should propagate termination.
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Clean | Self::Error | Self::CliError | Self::AllGpusRetired
        )
    }

    /// Returns `true` if the supervisor may attempt a bounded restart.
    pub const fn is_restartable(self) -> bool {
        !self.is_terminal()
    }

    /// Returns `true` if the next worker spawn should run post-fault `vram_check` quarantine.
    pub const fn requires_vram_quarantine(self) -> bool {
        matches!(self, Self::GpuFault | Self::Signal(_))
    }

    /// Returns the bounded share-drain duration in seconds associated with this exit reason.
    pub const fn drain_timeout_secs(self) -> u64 {
        match self {
            Self::AllGpusRetired => DRAIN_ALL_RETIRED_SECS,
            Self::GpuFault | Self::ConfigReload => DRAIN_GPU_FAULT_SECS,
            _ => 0,
        }
    }

    /// Returns the canonical numeric exit code when this classification maps to one.
    pub const fn exit_code(self) -> Option<i32> {
        match self {
            Self::Clean => Some(EXIT_OK),
            Self::Error => Some(EXIT_ERROR),
            Self::CliError => Some(EXIT_CLI_ERROR),
            Self::AllGpusRetired => Some(EXIT_ALL_GPUS_RETIRED),
            Self::GpuFault => Some(EXIT_GPU_FAULT),
            Self::ConfigReload => Some(EXIT_CONFIG_RELOAD),
            Self::FreezeWatchdog => Some(EXIT_FREEZE_WATCHDOG),
            Self::Signal(sig) => Some(128 + sig),
            Self::UnknownAbnormal(code) => Some(code),
        }
    }
}

/// Classifies a raw process exit code according to the `tominer` exit-code contract.
///
/// Code `71` is intentionally unclassified and maps to [`ExitClassification::UnknownAbnormal(71)`].
pub const fn classify_exit_code(code: i32) -> ExitClassification {
    match code {
        EXIT_OK => ExitClassification::Clean,
        EXIT_ERROR => ExitClassification::Error,
        EXIT_CLI_ERROR => ExitClassification::CliError,
        EXIT_ALL_GPUS_RETIRED => ExitClassification::AllGpusRetired,
        EXIT_GPU_FAULT => ExitClassification::GpuFault,
        EXIT_CONFIG_RELOAD => ExitClassification::ConfigReload,
        EXIT_FREEZE_WATCHDOG => ExitClassification::FreezeWatchdog,
        other => ExitClassification::UnknownAbnormal(other),
    }
}

/// Classifies a `std::process::ExitStatus`, capturing Unix signal termination when present.
pub fn classify_wait_status(status: ExitStatus) -> ExitClassification {
    if let Some(code) = status.code() {
        return classify_exit_code(code);
    }

    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return ExitClassification::Signal(sig);
        }
    }

    ExitClassification::UnknownAbnormal(-1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_exit_codes_classify_correctly() {
        assert_eq!(classify_exit_code(0), ExitClassification::Clean);
        assert_eq!(classify_exit_code(1), ExitClassification::Error);
        assert_eq!(classify_exit_code(2), ExitClassification::CliError);
        assert_eq!(classify_exit_code(70), ExitClassification::AllGpusRetired);
        assert_eq!(classify_exit_code(72), ExitClassification::GpuFault);
        assert_eq!(classify_exit_code(73), ExitClassification::ConfigReload);
        assert_eq!(classify_exit_code(74), ExitClassification::FreezeWatchdog);
    }

    #[test]
    fn exit_code_71_is_unknown_abnormal() {
        assert_eq!(
            classify_exit_code(71),
            ExitClassification::UnknownAbnormal(71)
        );
        assert_eq!(
            classify_exit_code(99),
            ExitClassification::UnknownAbnormal(99)
        );
    }

    #[test]
    fn terminal_and_quarantine_semantics() {
        assert!(ExitClassification::Clean.is_terminal());
        assert!(ExitClassification::Error.is_terminal());
        assert!(ExitClassification::CliError.is_terminal());
        assert!(ExitClassification::AllGpusRetired.is_terminal());

        assert!(ExitClassification::GpuFault.is_restartable());
        assert!(ExitClassification::ConfigReload.is_restartable());
        assert!(ExitClassification::FreezeWatchdog.is_restartable());
        assert!(ExitClassification::Signal(11).is_restartable());

        assert!(ExitClassification::GpuFault.requires_vram_quarantine());
        assert!(ExitClassification::Signal(11).requires_vram_quarantine());
        assert!(!ExitClassification::ConfigReload.requires_vram_quarantine());
        assert!(!ExitClassification::FreezeWatchdog.requires_vram_quarantine());

        assert_eq!(ExitClassification::AllGpusRetired.drain_timeout_secs(), 30);
        assert_eq!(ExitClassification::GpuFault.drain_timeout_secs(), 5);
        assert_eq!(ExitClassification::ConfigReload.drain_timeout_secs(), 5);
        assert_eq!(ExitClassification::Clean.drain_timeout_secs(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn wait_status_signal_and_exit_classification() {
        use std::os::unix::process::ExitStatusExt;

        let ok = ExitStatus::from_raw(0);
        assert_eq!(classify_wait_status(ok), ExitClassification::Clean);

        let fault = ExitStatus::from_raw(72 << 8);
        assert_eq!(classify_wait_status(fault), ExitClassification::GpuFault);

        let sigsegv = ExitStatus::from_raw(11);
        assert_eq!(classify_wait_status(sigsegv), ExitClassification::Signal(11));
        assert_eq!(ExitClassification::Signal(11).exit_code(), Some(139));
    }
}
