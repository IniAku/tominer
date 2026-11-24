//! Core HAL trait contracts consumed by `tominer-pearl` and `tominer-daemon`.

use std::ffi::c_void;
use std::sync::atomic::AtomicU32;
use std::time::Duration;

use crate::bundle::VerifiedBundle;
use crate::device::{
    DeviceBuf, EventHandle, FunctionHandle, GpuIdentity, GraphBuildSpec, JobDeviceBindings,
    LaneProfile, LaunchDims, MemoryClockSnapshot, ModuleHandle, PearlGeometry, PinnedBuf,
    SliceLaunchArgs, StreamHandle, StreamPriority, SyncPolicy, SyncWaitStats, TileDispatchConfig,
    Vendor,
};
use crate::error::HalError;
use crate::quarantine::{QuarantineConfig, QuarantineReport};

/// 1. Vendor runtime discovery and device factory.
pub trait ComputeBackend: Send + Sync {
    fn vendor(&self) -> Vendor;
    fn driver_version(&self) -> (u32, u32);
    fn enumerate_devices(&self) -> Result<Vec<GpuIdentity>, HalError>;
    fn open_device(&self, id: &GpuIdentity) -> Result<Box<dyn GpuDevice>, HalError>;
}

/// 2. Per-GPU context, memory, module, kernel launch, stream, event, and clock-probe owner.
pub trait GpuDevice: Send {
    fn identity(&self) -> &GpuIdentity;
    fn make_current(&self) -> Result<(), HalError>;
    fn free_and_total_vram(&self) -> Result<(u64, u64), HalError>;

    // Device & coherent pinned memory
    fn alloc_device(&self, bytes: usize, align: usize) -> Result<DeviceBuf, HalError>;
    fn free_device(&self, buf: DeviceBuf) -> Result<(), HalError>;
    fn alloc_pinned_mapped(&self, bytes: usize) -> Result<PinnedBuf, HalError>;
    fn free_pinned_mapped(&self, buf: PinnedBuf) -> Result<(), HalError>;

    // Host <-> Device transfers and device memset
    fn memcpy_htod(&self, dst: DeviceBuf, src: &[u8]) -> Result<(), HalError>;
    fn memcpy_dtoh(&self, dst: &mut [u8], src: DeviceBuf) -> Result<(), HalError>;
    fn memcpy_htod_async(
        &self,
        dst: DeviceBuf,
        src: &[u8],
        stream: StreamHandle,
    ) -> Result<(), HalError>;
    fn memcpy_dtoh_async(
        &self,
        dst: &mut [u8],
        src: DeviceBuf,
        stream: StreamHandle,
    ) -> Result<(), HalError>;
    fn memset_d32_async(
        &self,
        dst: DeviceBuf,
        value: u32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<(), HalError>;

    // Raw module & kernel launch surface (used by `tominer-pearl` for jobprep, gemm, challenge,
    // vram_check, clock_probe across HIP, CUDA, and Mock backends).
    fn load_module_bytes(&self, code_obj: &[u8]) -> Result<ModuleHandle, HalError>;
    fn unload_module(&self, module: ModuleHandle) -> Result<(), HalError>;
    fn get_function(&self, module: ModuleHandle, name: &str) -> Result<FunctionHandle, HalError>;

    /// Launches a compiled GPU kernel function with caller-supplied parameter pointers.
    ///
    /// # Safety
    /// Each element of `kernel_params` must point to a valid, properly aligned argument
    /// matching the target kernel's exact ABI signature for the duration of the launch call.
    unsafe fn launch_kernel(
        &self,
        func: FunctionHandle,
        dims: LaunchDims,
        shared_mem_bytes: u32,
        stream: StreamHandle,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), HalError>;

    // Streams & events
    fn create_stream(&self, priority: StreamPriority) -> Result<StreamHandle, HalError>;
    fn destroy_stream(&self, stream: StreamHandle) -> Result<(), HalError>;
    fn stream_synchronize(&self, stream: StreamHandle) -> Result<(), HalError>;
    fn stream_wait_event(&self, stream: StreamHandle, event: EventHandle) -> Result<(), HalError>;
    fn device_synchronize(&self) -> Result<(), HalError>;

    fn create_event(&self, blocking: bool) -> Result<EventHandle, HalError>;
    fn destroy_event(&self, event: EventHandle) -> Result<(), HalError>;
    fn event_record(&self, event: EventHandle, stream: StreamHandle) -> Result<(), HalError>;
    /// Returns `Ok(true)` if the event has completed, `Ok(false)` if still in-flight.
    fn event_query(&self, event: EventHandle) -> Result<bool, HalError>;
    fn event_synchronize(&self, event: EventHandle) -> Result<(), HalError>;

    // L2 persistence (no-op returning `Ok(0)` on AMD)
    fn configure_l2_persistence(
        &self,
        stream: StreamHandle,
        base_ptr: u64,
        bytes: usize,
        hit_ratio: f32,
    ) -> Result<usize, HalError>;
    fn reset_l2_persistence(&self, stream: StreamHandle) -> Result<(), HalError>;

    // Clock probe, lane loading, and post-fault VRAM quarantine
    fn probe_loaded_clocks(&self, stream: StreamHandle) -> Result<MemoryClockSnapshot, HalError>;
    fn load_lane(
        &self,
        bundle: &VerifiedBundle,
        clock: MemoryClockSnapshot,
        override_profile: Option<LaneProfile>,
    ) -> Result<Box<dyn CompiledLane>, HalError>;
    fn vram_quarantine(&self) -> &dyn VramQuarantine;

    /// Attaches the authenticated `BundleRole::VramCheck` module from `bundle` to this device's
    /// `VramQuarantine` manager so post-fault checks run full 4-pass write/verify kernels before
    /// `load_lane`. No-op if already attached or unsupported by the backend.
    fn attach_vram_check_bundle(&self, _bundle: &VerifiedBundle) -> Result<(), HalError> {
        Ok(())
    }

    /// Creates a calibrated adaptive event synchronizer bound to a new GPU event (`P0-4`).
    fn create_event_sync(&self, policy: SyncPolicy) -> Result<Box<dyn EventSync>, HalError>;

    /// Creates a reusable 2-slot ping-pong `(chunk, slot)` execution graph pool (`P0-4`).
    fn create_ping_pong_graphs(
        &self,
        num_chunks: usize,
    ) -> Result<Option<Box<dyn PingPongGraphs>>, HalError> {
        let _ = num_chunks;
        Ok(None)
    }

    /// Loads an optional `compact128` CUDA module (`cuda-sm{86,89,120}-compact128-v1` or
    /// `cuda-ptx-compute80-compact128-v1`) if supported and present in `bundle` (`P0-1`).
    fn load_compact128_module(
        &self,
        bundle: &VerifiedBundle,
    ) -> Result<Option<(String, ModuleHandle)>, HalError> {
        let _ = bundle;
        Ok(None)
    }

    /// Pins compact128 `U_A` (`640 KiB * batch`) into the persisting L2 cache window on `stream`.
    fn pin_basis_a_l2(
        &self,
        stream: StreamHandle,
        u_a_base_ptr: u64,
        u_a_bytes: usize,
    ) -> Result<usize, HalError> {
        self.configure_l2_persistence(stream, u_a_base_ptr, u_a_bytes, 1.0)
    }
}

/// 3. Authenticated, architecture-routed GPU kernel bundle loaded into a GPU context.
pub trait CompiledLane: Send {
    fn artifact_id(&self) -> &str;
    fn gemm_symbol(&self) -> &str;
    fn profile(&self) -> LaneProfile;
    fn requires_extended_selftest(&self) -> bool;
    fn jobprep_module(&self) -> ModuleHandle;
    fn gemm_module(&self) -> ModuleHandle;
    fn challenge_module(&self) -> ModuleHandle;
    fn default_tile_config(&self, params: &PearlGeometry) -> TileDispatchConfig;
    /// Returns the physical GPU macro-tile dimensions `(macro_h, macro_w)` executed per
    /// CTA/workgroup for a given Pearl hash tile shape `(tile_h, tile_w)`.
    fn macro_tile_dims(&self, tile_h: u32, tile_w: u32) -> (u32, u32) {
        (tile_h, tile_w)
    }
    /// Returns `true` when this lane exposes the RDNA2 rank-128 basis-gather kernel (`P1-1`).
    fn supports_basis_gather(&self) -> bool {
        false
    }
    /// Returns `true` when this lane exposes the RDNA2 strided `8x16` (`base_fill=63`) rank-major
    /// basis-gather kernel (`prl_gemm_rdna2_dot4_basis_strided_8x16`).
    fn supports_rdna2_strided_8x16(&self) -> bool {
        false
    }
    /// Returns `true` when this lane exposes RDNA3 (`gfx11xx`) packed-WMMA strided `8x16`.
    fn supports_rdna3_wmma_packed(&self) -> bool {
        false
    }
    /// Returns `true` when this lane exposes RDNA3 (`gfx11xx`) basis-resident rank-128 WMMA strided `8x16`.
    fn supports_rdna3_wmma_basis(&self) -> bool {
        false
    }
    /// Returns `true` when this lane exposes RDNA4 (`gfx12xx`) Wave64 packed-WMMA strided `8x16`.
    fn supports_rdna4_wmma_packed(&self) -> bool {
        false
    }
    /// Returns `true` when this lane exposes RDNA4 (`gfx12xx`) Wave64 basis-resident rank-128 WMMA strided `8x16`.
    fn supports_rdna4_wmma_basis(&self) -> bool {
        false
    }
    /// Returns `true` when this lane exposes RDNA4 WMMA variants (`Lean`/`Wave64`) (`P1-2`).
    fn supports_rdna4_variants(&self) -> bool {
        false
    }
    /// Optional preferred shared-memory / LDS carveout percentage for startup diagnostics.
    fn smem_carveout_pct(&self) -> Option<u32> {
        None
    }
    fn build_execution_graph(
        &self,
        spec: &GraphBuildSpec,
    ) -> Result<Box<dyn ExecutionGraph>, HalError>;
}

/// 4b. Reusable 2-slot double-buffered `(chunk, slot)` CUDA/HIP execution graph pool (`P0-4`).
pub trait PingPongGraphs: Send {
    fn supports_graphs(&self) -> bool;
    fn is_slot_captured(&self, chunk: usize, slot: usize) -> bool;
    fn capture_and_upload_slot(
        &mut self,
        chunk: usize,
        slot: usize,
        stream: StreamHandle,
        record_ops: &mut dyn FnMut() -> Result<(), HalError>,
    ) -> Result<(), HalError>;
    fn launch_slot(
        &self,
        chunk: usize,
        slot: usize,
        stream: StreamHandle,
    ) -> Result<(), HalError>;
    fn invalidate_all(&mut self);
}

/// 4. Pre-instantiated CUDA/HIP Graph with cooperative device-side cancellation.
pub trait ExecutionGraph: Send {
    fn supports_device_conditional(&self) -> bool;
    fn update_job_bindings(&mut self, bindings: &JobDeviceBindings) -> Result<(), HalError>;
    fn launch_slice(
        &mut self,
        active_stream: StreamHandle,
        slice_args: &SliceLaunchArgs,
    ) -> Result<(), HalError>;
    /// Lock-free host pointer updated by `AbortFanout` to trigger sub-slice cancellation.
    fn cancel_epoch_ptr(&self) -> *const AtomicU32;
    fn teardown(self: Box<Self>) -> Result<(), HalError>;
}

/// 5. Calibrated adaptive spin-then-sleep or blocking event synchronization.
pub trait EventSync: Send {
    fn record(&self, stream: StreamHandle) -> Result<(), HalError>;
    fn wait_calibrated(
        &mut self,
        cancel_epoch: &AtomicU32,
        expected_epoch: u32,
    ) -> Result<SyncWaitStats, HalError>;
    fn set_policy(&mut self, policy: SyncPolicy);
    fn slice_duration_ewma(&self) -> Duration;
    /// Resets EWMA/MAD tracking back to warmup mode (e.g. after cancel, rebind, or slice resize).
    fn reset_warmup(&mut self) {}
    /// Rebases the recorded execution-start timestamp to `Instant::now()` (used for depth-2
    /// pre-launched steps whose GPU execution actually starts when the preceding step completes).
    fn rebase_origin_now(&self) {}
}

/// 6. Post-fault VRAM stress-check and failing-MiB quarantine reservation manager.
pub trait VramQuarantine: Send + Sync {
    fn run_post_fault_check(
        &self,
        config: &QuarantineConfig,
    ) -> Result<QuarantineReport, HalError>;
    fn quarantined_mib(&self) -> u64;
    fn release_all(&self);
}

/// Discovered GPU inventory entry pairing a physical `GpuIdentity` with its PCI-sorted index.
#[derive(Debug, Clone)]
pub struct DiscoveredGpu {
    pub index: u32,
    pub identity: GpuIdentity,
    pub supported: bool,
    pub unsupported_reason: Option<String>,
}
