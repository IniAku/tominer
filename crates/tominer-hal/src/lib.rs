//! Dynamic zero-link GPU Compute HAL, `.prlkb` bundle verifier, and `PRL_HAL_ABI_V1` seam.
//!
//! Never links against GPU runtimes at compile time and never loads `libOpenCL.so.1` or Mesa Rusticl.

pub mod bundle;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod device;
pub mod error;
pub mod ffi_seam;
#[cfg(feature = "hip")]
pub mod hip;
pub mod mock;
pub mod quarantine;
pub mod router;
pub mod sync;
pub mod traits;

use tracing::{debug, warn};

pub use bundle::{
    build_bundle, BundleBuildInput, BundleEntry, BundleFormat, BundleHeader, BundleManifest,
    BundleRole, VerifiedBundle, ELF_MACHINE_AMDGPU, ELF_MACHINE_CUDA, HOST_OS_ABI_ELF64,
    HOST_OS_ABI_PE32PLUS, HOST_OS_ABI_PORTABLE, PRLKB_FOOTER_MAGIC, PRLKB_HEADER_MAGIC,
};
pub use device::{
    DeviceBuf, EventHandle, FunctionHandle, GpuArch, GpuIdentity, GraphBuildSpec, HitRecord,
    JobDeviceBindings, LaneProfile, LaunchDims, MemoryClockSnapshot, ModuleHandle, PciBdf,
    PearlGeometry, PinnedBuf, SliceLaunchArgs, StreamHandle, StreamPriority, SyncPolicy,
    SyncWaitStats, TileDispatchConfig, Vendor,
};
pub use error::HalError;
pub use ffi_seam::{verify_abi_version, PrlDeviceDesc, PrlGraphSpec, PrlPciBdf, PrlSliceArgs, PrlStatus, PRL_HAL_ABI_V1};
pub use mock::{MockBackend, MockDevice};
pub use quarantine::{QuarantineConfig, QuarantineOps, QuarantineReport, VramQuarantineManager};
pub use router::{
    is_non_tensor_turing_gpu, is_non_tensor_turing_pci_device, is_non_tensor_turing_sku_name,
    resolve_compact128_candidates, resolve_compact128_entry, resolve_role_entry, select_gemm_route,
    specialized_lane_hint, LaneRoute, SpecializedDispatchKind, SpecializedLaneHint,
};
pub use sync::{calibrate_os_wakeup_margin, AdaptiveEventSync, EventBackendOps};
pub use traits::{
    CompiledLane, ComputeBackend, DiscoveredGpu, EventSync, ExecutionGraph, GpuDevice,
    PingPongGraphs, VramQuarantine,
};

/// Unified PCI-BDF-ordered GPU inventory across enabled vendor backends.
#[derive(Debug, Clone, Default)]
pub struct GpuInventory {
    pub gpus: Vec<DiscoveredGpu>,
}

impl GpuInventory {
    /// Discovers all physical GPUs across enabled NVIDIA (`cuda`) and AMD (`hip`) backends,
    /// sorting them strictly by ascending `PciBdf` (`domain`, `bus`, `device`, `function`).
    ///
    /// Missing vendor drivers are logged at `DEBUG` and skipped cleanly so single-vendor rigs
    /// (such as AMD-only or NVIDIA-only systems) start with zero spurious errors.
    pub fn discover(disable_nvidia: bool, disable_amd: bool) -> Result<Self, HalError> {
        let mut raw: Vec<GpuIdentity> = Vec::new();

        #[cfg(feature = "cuda")]
        if !disable_nvidia {
            match cuda::CudaBackend::load() {
                Ok(backend) => match backend.enumerate_devices() {
                    Ok(devs) => raw.extend(devs),
                    Err(e) => warn!(error = %e, "CUDA device enumeration failed"),
                },
                Err(HalError::DriverMissing(msg)) => {
                    debug!(reason = %msg, "NVIDIA CUDA driver not present; skipping");
                }
                Err(e) => warn!(error = %e, "NVIDIA CUDA backend load error"),
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = disable_nvidia;

        #[cfg(feature = "hip")]
        if !disable_amd {
            match hip::HipBackend::load() {
                Ok(backend) => match backend.enumerate_devices() {
                    Ok(devs) => raw.extend(devs),
                    Err(e) => warn!(error = %e, "AMD HIP device enumeration failed"),
                },
                Err(HalError::DriverMissing(msg)) => {
                    debug!(reason = %msg, "AMD HIP/KFD driver not present; skipping");
                }
                Err(HalError::PermissionDenied(msg)) => {
                    return Err(HalError::PermissionDenied(msg));
                }
                Err(e) => warn!(error = %e, "AMD HIP backend load error"),
            }
        }
        #[cfg(not(feature = "hip"))]
        let _ = disable_amd;

        Ok(Self::from_identities(raw))
    }

    /// Builds a deterministic PCI-BDF-sorted `GpuInventory` from a raw list of `GpuIdentity`s.
    pub fn from_identities(mut identities: Vec<GpuIdentity>) -> Self {
        identities.sort_by_key(|g| g.pci_bdf);
        let gpus = identities
            .into_iter()
            .enumerate()
            .map(|(idx, identity)| {
                let supported = identity.arch.is_supported();
                let unsupported_reason = if supported {
                    None
                } else {
                    Some(format!(
                        "architecture {} is below tominer hardware support floor",
                        identity.arch_tag
                    ))
                };
                DiscoveredGpu {
                    index: idx as u32,
                    identity,
                    supported,
                    unsupported_reason,
                }
            })
            .collect();
        Self { gpus }
    }
}
