//! Typed error surface for the GPU Compute HAL (`tominer-hal`).

use thiserror::Error;

/// Unified error type returned by all `tominer-hal` backends, loaders, and verifiers.
#[derive(Debug, Error)]
pub enum HalError {
    /// Required vendor GPU driver shared library is not installed or failed to initialize.
    #[error("GPU driver missing or unavailable: {0}")]
    DriverMissing(String),

    /// Recoverable GPU/driver context fault (triggers worker exit 72 + post-fault VRAM quarantine).
    #[error("GPU device lost or faulted: {0}")]
    DeviceLost(String),

    /// Device or host-pinned memory allocation failed.
    #[error("GPU out of memory: {0}")]
    Oom(String),

    /// `.prlkb` bundle framing, schema, alignment, or code-object format is invalid.
    #[error("kernel bundle corrupt: {0}")]
    BundleCorrupt(String),

    /// `.prlkb` bundle SHA-256 digest mismatch (manifest or payload).
    #[error("kernel bundle tampered (SHA-256 mismatch): {0}")]
    BundleTampered(String),

    /// GPU architecture is below hardware floor or lacks a compatible kernel artifact.
    #[error("unsupported GPU architecture: {0}")]
    UnsupportedArch(String),

    /// Kernel or graph launch returned a non-zero driver error.
    #[error("GPU kernel launch failed: {0}")]
    KernelLaunchFailed(String),

    /// Insufficient OS permissions to access GPU device nodes (e.g. `/dev/kfd` `EACCES`).
    #[error("GPU device permission denied: {0}")]
    PermissionDenied(String),

    /// Invalid argument passed to a HAL function.
    #[error("invalid HAL argument: {0}")]
    InvalidArg(String),

    /// Post-fault `vram_check` quarantined too much memory or left insufficient usable VRAM.
    #[error("VRAM quarantine threshold exceeded: quarantined {quarantined_mib} MiB / tested {tested_mib} MiB (usable {usable_mib} MiB, required {min_required_mib} MiB)")]
    VramQuarantineExceeded {
        quarantined_mib: u64,
        tested_mib: u64,
        usable_mib: u64,
        min_required_mib: u64,
    },

    /// Underlying filesystem or OS I/O error.
    #[error("HAL I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Unexpected internal error inside the HAL or vendor driver wrapper.
    #[error("internal HAL error: {0}")]
    Internal(String),
}

impl HalError {
    /// Returns `true` if this error represents a recoverable GPU context/memory fault
    /// that should trigger worker exit `72` and post-fault VRAM quarantine.
    pub fn is_device_fault(&self) -> bool {
        matches!(self, Self::DeviceLost(_) | Self::KernelLaunchFailed(_))
    }
}
