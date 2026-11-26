//! Zero-link NVIDIA CUDA Driver API Compute HAL backend (`sm_75..120`, CUDA Graphs +
//! `cuGraphConditionalHandleCreate`, 64 MiB L2 A-band persistence, `405/810 MHz` routing,
//! and verified PTX fallback) (Doc 03 §2.2, §4, §7).
//!
//! Never links against `libcuda` at compile time; returns `Err(HalError::DriverMissing)` cleanly
//! on AMD-only hosts.

pub mod graph;
pub mod l2_persist;
pub mod loader;
pub mod sys;

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, Mutex};

use tracing::{info, warn};

use crate::bundle::{BundleEntry, BundleFormat, BundleRole, VerifiedBundle};
use crate::cuda::graph::{CudaExecutionGraph, CudaPingPongGraphPool};
use crate::cuda::l2_persist::{
    compute_l2_persist_plan, configure_stream_l2_persistence, pin_basis_a_l2,
    reset_stream_l2_persistence,
};
use crate::cuda::loader::CudaApi;
use crate::cuda::sys::{
    cu_check, CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUfunction_attribute,
    CUmodule, CUstream, CUtensorMap, CUtensorMapSwizzle, CUuuid, COMPACT128_DYNAMIC_SMEM_BYTES,
    CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    CU_EVENT_BLOCKING_SYNC, CU_EVENT_DISABLE_TIMING,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CU_JIT_ERROR_LOG_BUFFER,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_OPTIMIZATION_LEVEL, CU_MEMHOSTALLOC_DEVICEMAP,
    CU_MEMHOSTALLOC_PORTABLE, CU_STREAM_NON_BLOCKING, CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, SMEM_CARVEOUT_MAX_SHARED,
    TURING_COMPACT_DYNAMIC_SMEM_BYTES,
};
use crate::device::{
    DeviceBuf, EventHandle, FunctionHandle, GpuArch, GpuIdentity, GraphBuildSpec, LaneProfile,
    LaunchDims, MemoryClockSnapshot, ModuleHandle, PciBdf, PearlGeometry, PinnedBuf, StreamHandle,
    StreamPriority, SyncPolicy, TileDispatchConfig, Vendor,
};
use crate::error::HalError;
use crate::quarantine::{QuarantineOps, VramQuarantineManager};
use crate::router::{
    is_non_tensor_turing_gpu, resolve_compact128_candidates, resolve_role_candidates,
    select_gemm_route,
};
use crate::sync::{AdaptiveEventSync, EventBackendOps};
use crate::traits::{
    CompiledLane, ComputeBackend, EventSync, ExecutionGraph, GpuDevice, PingPongGraphs,
    VramQuarantine,
};

/// Calibrated adaptive `EventSync` specialized for NVIDIA CUDA Driver API events.
pub type CudaEventSync = AdaptiveEventSync<CudaEventOps>;

/// Returns `true` when `pci_device_id` identifies a non-Tensor-Core NVIDIA Turing (`sm_75`) SKU
/// (TU116 / TU117: GTX 16xx, MX450, Quadro T400/T500/T550/T600/T1000/T1200/T2000, CMP 30HX)
/// that must route to the `dp4a` lane rather than Tensor Core `mma.sync.m8n8k16` (`P1-3`).
pub const fn is_non_tensor_turing_pci_device(pci_device_id: u16) -> bool {
    crate::router::is_non_tensor_turing_pci_device(pci_device_id)
}

/// Returns `true` when an NVIDIA Turing (`sm_75`) GPU's SKU name identifies a non-Tensor-Core
/// TU116/TU117 card when `pci_device_id == 0` (e.g. Windows).
pub fn is_non_tensor_turing_sku_name(name: &str) -> bool {
    crate::router::is_non_tensor_turing_sku_name(name)
}

/// Resolves all available `compact128` rank-128 basis-resident CUDA candidates (`P0-1`) from a
/// verified `.prlkb` bundle in priority order: exact CUBIN (`cuda-sm{86,89,120}-compact128-v1`)
/// -> `cuda-ptx-compute120-compact128-v1` (on `sm_120`) -> portable `cuda-ptx-compute80-compact128-v1`.
pub fn resolve_cuda_compact128_candidates<'a>(
    identity: &GpuIdentity,
    bundle: &'a VerifiedBundle,
) -> Vec<(&'a BundleEntry, &'a [u8])> {
    resolve_compact128_candidates(bundle, identity)
        .into_iter()
        .map(|(entry, payload, _)| (entry, payload))
        .collect()
}

/// Resolves the highest-priority `compact128` rank-128 basis-resident CUDA module (`P0-1`) from a
/// verified `.prlkb` bundle for `sm_86`, `sm_89`, `sm_120` (`cuda-sm120-compact128-v1` ->
/// `cuda-ptx-compute120-compact128-v1` -> `cuda-ptx-compute80-compact128-v1`), or `sm >= 80` via
/// `cuda-ptx-compute80-compact128-v1`.
pub fn resolve_cuda_compact128_lane<'a>(
    identity: &GpuIdentity,
    bundle: &'a VerifiedBundle,
) -> Option<(&'a BundleEntry, &'a [u8])> {
    resolve_cuda_compact128_candidates(identity, bundle)
        .into_iter()
        .next()
}

/// Result of resolving a CUDA NoisyGEMM artifact from a verified `.prlkb` bundle.
#[derive(Debug, Clone)]
pub struct ResolvedCudaLane<'a> {
    pub entry: &'a BundleEntry,
    pub payload: &'a [u8],
    pub profile: LaneProfile,
    pub requires_extended_selftest: bool,
    pub enable_l2_persist: bool,
}

/// Resolves and SHA-256-verifies the target CUDA NoisyGEMM artifact from `bundle` for
/// `identity` under `clock` and `override_profile`.
///
/// Enforces the `sm_75` hardware floor and implements the exact-SM -> route fallback ->
/// highest compatible verified PTX (`compute_90` -> `compute_89` -> `compute_80`) cascade
/// (Doc 03 §4.5, §7.1).
pub fn resolve_cuda_lane<'a>(
    identity: &GpuIdentity,
    bundle: &'a VerifiedBundle,
    clock: MemoryClockSnapshot,
    override_profile: Option<LaneProfile>,
) -> Result<ResolvedCudaLane<'a>, HalError> {
    let sm = match identity.arch {
        GpuArch::CudaSm(sm) if sm >= 75 => sm,
        GpuArch::CudaSm(sm) => {
            return Err(HalError::UnsupportedArch(format!(
                "compute capability sm_{sm} below minimum sm_75 (rank-128 bit-exactness floor)"
            )));
        }
        other => {
            return Err(HalError::UnsupportedArch(format!(
                "CUDA backend cannot resolve non-NVIDIA architecture {other}"
            )));
        }
    };

    // Non-Tensor-Core Turing SKUs (GTX 16xx / MX450 / T400-T2000 / CMP 30HX) must route to `dp4a` lane.
    let effective_override = if is_non_tensor_turing_gpu(identity) {
        Some(LaneProfile::VerifiedPtxFallback)
    } else {
        override_profile
    };

    let route = select_gemm_route(identity, clock, effective_override)?;

    // 1. Primary routed artifact (exact-SM cubin or requested PTX lane).
    if let Some((entry, _)) = bundle.find_by_id(&route.artifact_id) {
        let payload = bundle.payload_for(entry)?;
        let is_ptx = entry.format == BundleFormat::PtxText
            || route.profile == LaneProfile::VerifiedPtxFallback;
        return Ok(ResolvedCudaLane {
            entry,
            payload,
            profile: if is_ptx {
                LaneProfile::VerifiedPtxFallback
            } else {
                route.profile
            },
            requires_extended_selftest: route.requires_extended_selftest || is_ptx,
            enable_l2_persist: route.enable_l2_persist,
        });
    }

    // 2. Route-specified fallback artifact (e.g., mem405 -> stock, azv3 -> base, compute_90 -> compute_80).
    if let Some(fb_id) = &route.fallback_artifact_id {
        if let Some((entry, _)) = bundle.find_by_id(fb_id) {
            let payload = bundle.payload_for(entry)?;
            let is_ptx = entry.format == BundleFormat::PtxText
                || route.profile == LaneProfile::VerifiedPtxFallback;
            return Ok(ResolvedCudaLane {
                entry,
                payload,
                profile: if is_ptx {
                    LaneProfile::VerifiedPtxFallback
                } else {
                    LaneProfile::Standard
                },
                requires_extended_selftest: route.requires_extended_selftest || is_ptx,
                enable_l2_persist: route.enable_l2_persist,
            });
        }
    }

    // 3. Verified PTX forward-compatibility cascade (`compute_90` -> `compute_89` -> `compute_80` -> `compute_75`).
    let ptx_candidates: &[&str] = if sm >= 90 {
        &["compute_90", "compute_89", "compute_80", "compute_75"]
    } else if sm >= 89 {
        &["compute_89", "compute_80", "compute_75"]
    } else if sm >= 80 {
        &["compute_80", "compute_75"]
    } else {
        &["compute_75"]
    };

    for ptx_arch in ptx_candidates {
        if let Some(entry) = bundle.entries().iter().find(|e| {
            e.vendor == Vendor::Nvidia
                && e.role == BundleRole::NoisyGemm
                && e.format == BundleFormat::PtxText
                && e.profile != "compact128"
                && e.arch == *ptx_arch
        }) {
            let payload = bundle.payload_for(entry)?;
            return Ok(ResolvedCudaLane {
                entry,
                payload,
                profile: LaneProfile::VerifiedPtxFallback,
                requires_extended_selftest: true,
                enable_l2_persist: sm >= 80,
            });
        }
    }

    Err(HalError::UnsupportedArch(format!(
        "no compatible CUDA NoisyGEMM cubin or verified PTX artifact found for {} (expected '{}')",
        identity.arch_tag, route.artifact_id
    )))
}

/// Dynamic zero-link NVIDIA CUDA Driver API backend.
pub struct CudaBackend {
    api: Arc<CudaApi>,
    driver_version: (u32, u32),
}

impl CudaBackend {
    /// Dynamically loads `libcuda.so.1` / `nvcuda.dll` (pinning `CUDA_MODULE_LOADING=LAZY` and
    /// `CUDA_DEVICE_ORDER=PCI_BUS_ID` unless `TOMINER_KEEP_CUDA_ENV=1`), invokes `cuInit(0)`,
    /// and queries the CUDA driver version.
    pub fn load() -> Result<Self, HalError> {
        let api = CudaApi::load()?;

        // SAFETY: `cuInit(0)` initializes the NVIDIA CUDA Driver API once per process.
        cu_check(unsafe { (api.cu_init)(0) }, "cuInit")?;

        let driver_version = api.driver_major_minor();
        Ok(Self {
            api,
            driver_version,
        })
    }

    /// Returns the raw integer driver version (e.g., `12040` for CUDA 12.4).
    pub fn raw_driver_version(&self) -> i32 {
        self.api.driver_version
    }

    fn device_attr(&self, dev: CUdevice, attr: c_int) -> i32 {
        let mut val: c_int = 0;
        // SAFETY: `val` is a valid mutable `c_int` out-pointer and `dev` is a valid `CUdevice`.
        let rc = unsafe { (self.api.cu_device_get_attribute)(&mut val, attr, dev) };
        if rc == CUDA_SUCCESS {
            val
        } else {
            0
        }
    }

    fn device_pci_bdf(&self, dev: CUdevice) -> Result<PciBdf, HalError> {
        let mut buf = [0u8; 32];
        // SAFETY: `buf` is a 32-byte writable buffer; `cuDeviceGetPCIBusId` writes a
        // NUL-terminated PCI BDF string (`dddd:bb:dd.f`).
        cu_check(
            unsafe {
                (self.api.cu_device_get_pci_bus_id)(
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len() as c_int,
                    dev,
                )
            },
            "cuDeviceGetPCIBusId",
        )?;
        let cstr = CStr::from_bytes_until_nul(&buf).map_err(|_| {
            HalError::Internal("cuDeviceGetPCIBusId returned non-NUL-terminated string".into())
        })?;
        let s = cstr
            .to_str()
            .map_err(|e| HalError::Internal(format!("cuDeviceGetPCIBusId invalid UTF-8: {e}")))?;
        PciBdf::parse(s)
    }

    fn device_name(&self, dev: CUdevice) -> String {
        let mut buf = [0u8; 128];
        // SAFETY: `buf` is a 128-byte writable buffer for `cuDeviceGetName`.
        let rc = unsafe {
            (self.api.cu_device_get_name)(
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len() as c_int,
                dev,
            )
        };
        if rc != CUDA_SUCCESS {
            return format!("NVIDIA GPU #{dev}");
        }
        CStr::from_bytes_until_nul(&buf)
            .ok()
            .and_then(|c| c.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("NVIDIA GPU #{dev}"))
    }

    fn device_uuid(&self, dev: CUdevice, pci_bdf: PciBdf) -> String {
        let mut uuid = CUuuid::default();
        // SAFETY: `uuid` is a valid mutable `CUuuid` out-pointer.
        let rc = unsafe { (self.api.cu_device_get_uuid)(&mut uuid, dev) };
        if rc == CUDA_SUCCESS {
            uuid.to_nvidia_string()
        } else {
            format!("nvidia-cuda:{pci_bdf}")
        }
    }
}

impl ComputeBackend for CudaBackend {
    fn vendor(&self) -> Vendor {
        Vendor::Nvidia
    }

    fn driver_version(&self) -> (u32, u32) {
        self.driver_version
    }

    fn enumerate_devices(&self) -> Result<Vec<GpuIdentity>, HalError> {
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid mutable `c_int` out-pointer.
        let rc = unsafe { (self.api.cu_device_get_count)(&mut count) };
        if rc != CUDA_SUCCESS || count <= 0 {
            return Ok(Vec::new());
        }

        let mut devices = Vec::with_capacity(count as usize);
        for ordinal in 0..count {
            let mut dev: CUdevice = 0;
            // SAFETY: `dev` is a valid mutable `CUdevice` out-pointer.
            cu_check(
                unsafe { (self.api.cu_device_get)(&mut dev, ordinal) },
                "cuDeviceGet",
            )?;

            let pci_bdf = self.device_pci_bdf(dev)?;
            let name = self.device_name(dev);
            let uuid = self.device_uuid(dev, pci_bdf);

            let cc_major = self
                .device_attr(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .max(0) as u16;
            let cc_minor = self
                .device_attr(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
                .max(0) as u16;
            let sm = cc_major * 10 + cc_minor;
            let arch = GpuArch::CudaSm(sm);

            let compute_units = self
                .device_attr(dev, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .max(0) as u32;
            let l2_cache_bytes = self
                .device_attr(dev, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
                .max(0) as u64;
            let max_l2_persist_bytes = self
                .device_attr(dev, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)
                .max(0) as u64;

            let mut total_vram: usize = 0;
            // SAFETY: `total_vram` is a valid mutable `usize` out-pointer.
            let _ = unsafe { (self.api.cu_device_total_mem)(&mut total_vram, dev) };

            let pci_device_id = read_linux_pci_device_id(pci_bdf).unwrap_or(0);

            devices.push(GpuIdentity {
                vendor: Vendor::Nvidia,
                backend_ordinal: ordinal as u32,
                pci_bdf,
                uuid,
                name,
                arch,
                arch_tag: arch.arch_tag(),
                compute_units,
                total_vram_bytes: total_vram as u64,
                l2_cache_bytes,
                max_l2_persist_bytes,
                pci_vendor_device: (0x10de, pci_device_id),
            });
        }

        devices.sort_by_key(|d| d.pci_bdf);
        Ok(devices)
    }

    fn open_device(&self, id: &GpuIdentity) -> Result<Box<dyn GpuDevice>, HalError> {
        if !id.arch.is_supported() {
            return Err(HalError::UnsupportedArch(format!(
                "compute capability {} below minimum sm_75 (rank-128 bit-exactness floor)",
                id.arch_tag
            )));
        }
        let dev = CudaDevice::new(Arc::clone(&self.api), id.clone())?;
        Ok(Box::new(dev))
    }
}

/// Refcounted RAII owner of a retained CUDA primary context (`cuDevicePrimaryCtxRetain` /
/// `cuDevicePrimaryCtxRelease`).
///
/// Shared via `Arc<PrimaryCtxGuard>` across `CudaDevice`, `CudaQuarantineOps`, `CudaEventOps`,
/// `CudaLane`, `CudaExecutionGraph`, and `CudaPingPongGraphPool` so child handles can never
/// invoke CUDA Driver APIs after the primary context has been released.
pub struct PrimaryCtxGuard {
    api: Arc<CudaApi>,
    dev: CUdevice,
    ctx: CUcontext,
}

// SAFETY: `CUcontext` is an opaque driver handle bound per thread via `cuCtxSetCurrent`;
// `PrimaryCtxGuard` releases the primary context only once the final `Arc` clone drops.
unsafe impl Send for PrimaryCtxGuard {}
// SAFETY: Sharing `&PrimaryCtxGuard` across threads only reads immutable handles and invokes
// thread-safe CUDA Driver API entry points.
unsafe impl Sync for PrimaryCtxGuard {}

impl PrimaryCtxGuard {
    /// Retains the primary context for `dev` and binds it to the calling thread.
    pub fn retain(api: Arc<CudaApi>, dev: CUdevice) -> Result<Arc<Self>, HalError> {
        let mut ctx: CUcontext = ptr::null_mut();
        // SAFETY: Retains the device's primary context; matched by `cuDevicePrimaryCtxRelease`
        // in `Drop`.
        cu_check(
            unsafe { (api.cu_device_primary_ctx_retain)(&mut ctx, dev) },
            "cuDevicePrimaryCtxRetain",
        )?;

        // SAFETY: Bind the newly retained primary context on this thread.
        if let Err(e) = cu_check(unsafe { (api.cu_ctx_set_current)(ctx) }, "cuCtxSetCurrent") {
            // SAFETY: Release primary context on error to prevent refcount leak.
            unsafe {
                let _ = (api.cu_device_primary_ctx_release)(dev);
            }
            return Err(e);
        }

        Ok(Arc::new(Self { api, dev, ctx }))
    }

    /// Returns the raw retained `CUcontext` handle.
    pub const fn raw(&self) -> CUcontext {
        self.ctx
    }

    /// Returns the owning `CUdevice` handle.
    pub const fn device(&self) -> CUdevice {
        self.dev
    }

    /// Binds this retained primary context as current on the calling thread.
    pub fn make_current(&self) -> Result<(), HalError> {
        // SAFETY: `self.ctx` is retained for the lifetime of `self`.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )
    }
}

impl Drop for PrimaryCtxGuard {
    fn drop(&mut self) {
        // SAFETY: Matches `cuDevicePrimaryCtxRetain` called in `PrimaryCtxGuard::retain`,
        // running only once `CudaDevice` and all child handles have dropped.
        unsafe {
            let _ = (self.api.cu_device_primary_ctx_release)(self.dev);
        }
    }
}

/// Quarantine adapter backed by live CUDA Driver API allocations and optional `vram_check`
/// (`compute_75` PTX / cubin) kernels.
struct CudaQuarantineOps {
    api: Arc<CudaApi>,
    ctx: Arc<PrimaryCtxGuard>,
    vram_check_fns: Arc<Mutex<Option<(FunctionHandle, FunctionHandle)>>>,
}

// SAFETY: `Arc<PrimaryCtxGuard>` is `Send + Sync` and `vram_check_fns` is protected by a `Mutex`.
unsafe impl Send for CudaQuarantineOps {}
// SAFETY: All mutable state is synchronized via `Mutex` and CUDA context binding is thread-local.
unsafe impl Sync for CudaQuarantineOps {}

impl QuarantineOps for CudaQuarantineOps {
    fn mem_info(&self) -> Result<(u64, u64), HalError> {
        self.ctx.make_current()?;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        // SAFETY: `free_b` and `total_b` are valid mutable `usize` out-pointers.
        cu_check(
            unsafe { (self.api.cu_mem_get_info)(&mut free_b, &mut total_b) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free_b as u64, total_b as u64))
    }

    fn alloc_slab(&self, bytes: usize) -> Result<DeviceBuf, HalError> {
        self.ctx.make_current()?;
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: `ptr` is a valid out-pointer for `cuMemAlloc_v2`.
        cu_check(
            unsafe { (self.api.cu_mem_alloc)(&mut ptr, bytes) },
            "cuMemAlloc_v2",
        )?;
        Ok(DeviceBuf { ptr, bytes })
    }

    fn free_slab(&self, buf: DeviceBuf) -> Result<(), HalError> {
        if buf.ptr == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        // SAFETY: `buf.ptr` was allocated by `cuMemAlloc_v2` in `alloc_slab`.
        cu_check(unsafe { (self.api.cu_mem_free)(buf.ptr) }, "cuMemFree_v2")
    }

    fn run_pass(&self, pass_index: u32, slabs: &[DeviceBuf]) -> Result<Vec<u32>, HalError> {
        self.ctx.make_current()?;

        let fns = *self
            .vram_check_fns
            .lock()
            .map_err(|_| HalError::Internal("cuda vram_check_fns lock poisoned".into()))?;

        let Some((write_handle, verify_handle)) = fns else {
            // Lightweight `cuMemsetD32Async` + `cuCtxSynchronize` pass when no `vram_check`
            // module has been attached yet.
            let pattern: c_uint = match pass_index {
                0 => 0x5555_5555,
                1 => 0xAAAA_AAAA,
                2 => 0xA5A5_5A5A,
                _ => 0x5A5A_A5A5,
            };
            for slab in slabs {
                let words = slab.bytes / 4;
                // SAFETY: `slab.ptr` is a valid CUDA device allocation of `slab.bytes` bytes.
                cu_check(
                    unsafe {
                        (self.api.cu_memset_d32_async)(slab.ptr, pattern, words, ptr::null_mut())
                    },
                    "cuMemsetD32Async(vram_check)",
                )?;
            }
            // SAFETY: Flush all queued memset commands on this context.
            cu_check(
                unsafe { (self.api.cu_ctx_synchronize)() },
                "cuCtxSynchronize",
            )?;
            return Ok(vec![0u32; slabs.len()]);
        };

        // Full 4-pass cache-bypassing `prl_vram_check_write` + `prl_vram_check_verify` execution.
        let write_fn = write_handle.0 as usize as CUfunction;
        let verify_fn = verify_handle.0 as usize as CUfunction;
        let flags_bytes = slabs.len().max(1) * std::mem::size_of::<u32>();
        let mut flags_dev: CUdeviceptr = 0;
        // SAFETY: Allocate device array for `bad_block_flags[slabs.len()]`.
        cu_check(
            unsafe { (self.api.cu_mem_alloc)(&mut flags_dev, flags_bytes) },
            "cuMemAlloc_v2(bad_block_flags)",
        )?;

        let run_res = (|| -> Result<Vec<u32>, HalError> {
            // SAFETY: Zero-initialize `bad_block_flags`.
            cu_check(
                unsafe { (self.api.cu_memset_d32)(flags_dev, 0, slabs.len().max(1)) },
                "cuMemsetD32_v2(bad_block_flags)",
            )?;

            let mut global_word_base: u64 = 0;
            for slab in slabs {
                let mut slab_ptr = slab.ptr;
                let mut n_words = (slab.bytes / 4) as u64;
                let mut pass_idx = pass_index;
                let mut word_base = global_word_base;
                let mut params: [*mut c_void; 4] = [
                    (&mut slab_ptr as *mut u64).cast(),
                    (&mut n_words as *mut u64).cast(),
                    (&mut pass_idx as *mut u32).cast(),
                    (&mut word_base as *mut u64).cast(),
                ];
                let block_x = 256u32;
                let grid_x = ((n_words.div_ceil(block_x as u64)).min(65_535)) as u32;
                // SAFETY: `params` matches `prl_vram_check_write(uint32_t*, uint64_t, uint32_t, uint64_t)`.
                cu_check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            write_fn,
                            grid_x.max(1),
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            0,
                            ptr::null_mut(),
                            params.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(prl_vram_check_write)",
                )?;
                global_word_base = global_word_base.wrapping_add(n_words);
            }

            // SAFETY: Synchronize context so writes flush through to physical DRAM before verify.
            cu_check(
                unsafe { (self.api.cu_ctx_synchronize)() },
                "cuCtxSynchronize(write)",
            )?;

            global_word_base = 0;
            for (idx, slab) in slabs.iter().enumerate() {
                let mut slab_ptr = slab.ptr;
                let mut n_words = (slab.bytes / 4) as u64;
                let mut pass_idx = pass_index;
                let mut word_base = global_word_base;
                let mut flags_ptr = flags_dev;
                let mut slab_idx = idx as u32;
                let mut params: [*mut c_void; 6] = [
                    (&mut slab_ptr as *mut u64).cast(),
                    (&mut n_words as *mut u64).cast(),
                    (&mut pass_idx as *mut u32).cast(),
                    (&mut word_base as *mut u64).cast(),
                    (&mut flags_ptr as *mut u64).cast(),
                    (&mut slab_idx as *mut u32).cast(),
                ];
                let block_x = 256u32;
                let grid_x = ((n_words.div_ceil(block_x as u64)).min(65_535)) as u32;
                // SAFETY: `params` matches `prl_vram_check_verify(const uint32_t*, uint64_t, uint32_t, uint64_t, uint32_t*, uint32_t)`.
                cu_check(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            verify_fn,
                            grid_x.max(1),
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            0,
                            ptr::null_mut(),
                            params.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(prl_vram_check_verify)",
                )?;
                global_word_base = global_word_base.wrapping_add(n_words);
            }

            // SAFETY: Wait for all verify kernels before reading flags back to host.
            cu_check(
                unsafe { (self.api.cu_ctx_synchronize)() },
                "cuCtxSynchronize(verify)",
            )?;

            let mut host_flags = vec![0u32; slabs.len()];
            if !host_flags.is_empty() {
                // SAFETY: `host_flags` has exact byte length `slabs.len() * 4 <= flags_bytes`.
                cu_check(
                    unsafe {
                        (self.api.cu_memcpy_dtoh)(
                            host_flags.as_mut_ptr().cast(),
                            flags_dev,
                            host_flags.len() * std::mem::size_of::<u32>(),
                        )
                    },
                    "cuMemcpyDtoH_v2(bad_block_flags)",
                )?;
            }
            Ok(host_flags)
        })();

        // SAFETY: Always free temporary `flags_dev` buffer.
        unsafe {
            let _ = (self.api.cu_mem_free)(flags_dev);
        }
        run_res
    }
}

/// Active NVIDIA CUDA GPU device handle owning a shared primary-context retention guard.
pub struct CudaDevice {
    api: Arc<CudaApi>,
    identity: GpuIdentity,
    dev: CUdevice,
    ctx: Arc<PrimaryCtxGuard>,
    least_stream_prio: c_int,
    greatest_stream_prio: c_int,
    vram_check_fns: Arc<Mutex<Option<(FunctionHandle, FunctionHandle)>>>,
    quarantine: VramQuarantineManager<CudaQuarantineOps>,
    loaded_modules: Mutex<Vec<ModuleHandle>>,
}

// SAFETY: `CudaDevice` is exclusively owned by a single GPU worker thread (`Send`), and its
// `Arc<PrimaryCtxGuard>` keeps the primary `CUcontext` retained across all child handles.
unsafe impl Send for CudaDevice {}

impl CudaDevice {
    fn new(api: Arc<CudaApi>, identity: GpuIdentity) -> Result<Self, HalError> {
        let mut dev: CUdevice = 0;
        // SAFETY: `dev` is a valid out-pointer; `backend_ordinal` came from `enumerate_devices`.
        cu_check(
            unsafe { (api.cu_device_get)(&mut dev, identity.backend_ordinal as c_int) },
            "cuDeviceGet",
        )?;

        let ctx = PrimaryCtxGuard::retain(Arc::clone(&api), dev)?;

        let mut least: c_int = 0;
        let mut greatest: c_int = 0;
        // SAFETY: `least` and `greatest` are valid mutable `c_int` out-pointers.
        let _ = unsafe { (api.cu_ctx_get_stream_priority_range)(&mut least, &mut greatest) };

        let vram_check_fns = Arc::new(Mutex::new(None));
        let quarantine_ops = CudaQuarantineOps {
            api: Arc::clone(&api),
            ctx: Arc::clone(&ctx),
            vram_check_fns: Arc::clone(&vram_check_fns),
        };
        let quarantine = VramQuarantineManager::new(quarantine_ops, identity.pci_bdf.to_string());

        Ok(Self {
            api,
            identity,
            dev,
            ctx,
            least_stream_prio: least,
            greatest_stream_prio: greatest,
            vram_check_fns,
            quarantine,
            loaded_modules: Mutex::new(Vec::new()),
        })
    }

    /// Creates a calibrated `CudaEventSync` (`AdaptiveEventSync<CudaEventOps>`) bound to a new
    /// CUDA event on this device.
    pub fn create_event_sync(&self, policy: SyncPolicy) -> Result<CudaEventSync, HalError> {
        let blocking = matches!(policy, SyncPolicy::Blocking);
        let event = self.create_event(blocking)?;
        Ok(AdaptiveEventSync::new(
            CudaEventOps {
                api: Arc::clone(&self.api),
                ctx: Arc::clone(&self.ctx),
                event,
            },
            policy,
        ))
    }

    /// Sets a CUDA function attribute via `cuFuncSetAttribute` (e.g. dynamic SMEM opt-in,
    /// SMEM carveout percentage, or non-portable cluster size).
    pub fn set_function_attribute(
        &self,
        func: FunctionHandle,
        attr: CUfunction_attribute,
        value: i32,
    ) -> Result<(), HalError> {
        let Some(set_attr) = self.api.cu_func_set_attribute else {
            return Err(HalError::UnsupportedArch(
                "loaded CUDA driver lacks cuFuncSetAttribute".into(),
            ));
        };
        self.make_current()?;
        // SAFETY: `func` is a valid `CUfunction` on `self.ctx`; `attr` and `value` match CUDA Driver API.
        cu_check(
            unsafe { set_attr(func.0 as usize as CUfunction, attr, value as c_int) },
            "cuFuncSetAttribute",
        )
    }

    /// Configures `prl_compact_gemm_jackpot` dynamic SMEM (`62,208 B` on Turing `sm_75`,
    /// `101,376 B` = `99 KiB` on `sm_80+`) and `100%` shared-memory carveout (`P0-1`).
    pub fn configure_compact128_function(&self, func: FunctionHandle) -> Result<(), HalError> {
        let dyn_smem_bytes = if matches!(self.identity.arch, GpuArch::CudaSm(75)) {
            TURING_COMPACT_DYNAMIC_SMEM_BYTES
        } else {
            COMPACT128_DYNAMIC_SMEM_BYTES
        };
        self.set_function_attribute(
            func,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            dyn_smem_bytes,
        )?;
        self.set_function_attribute(
            func,
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            SMEM_CARVEOUT_MAX_SHARED,
        )
    }

    /// Configures Turing `sm_75` (`prl_gemm_sm75_tile` / `prl_gemm_sm75_compact_tile`) for
    /// `60.75 KiB` (`62,208 B`) dynamic SMEM and `100%` shared-memory carveout (`P1-3`).
    pub fn configure_turing_compact_function(&self, func: FunctionHandle) -> Result<(), HalError> {
        self.set_function_attribute(
            func,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            TURING_COMPACT_DYNAMIC_SMEM_BYTES,
        )?;
        self.set_function_attribute(
            func,
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            SMEM_CARVEOUT_MAX_SHARED,
        )
    }

    /// Configures Hopper (`sm_90a`) / Blackwell (`sm_100a`/`sm_103a`) TMA kernel attributes
    /// (`100%` SMEM carveout and optional non-portable threadblock cluster opt-in) (`P1-3`).
    pub fn configure_hopper_blackwell_tma_function(
        &self,
        func: FunctionHandle,
        allow_non_portable_cluster: bool,
    ) -> Result<(), HalError> {
        self.set_function_attribute(
            func,
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            SMEM_CARVEOUT_MAX_SHARED,
        )?;
        if allow_non_portable_cluster {
            self.set_function_attribute(
                func,
                CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                1,
            )?;
        }
        Ok(())
    }

    /// Encodes a 2D `UINT8` tiled TMA descriptor (`CUtensorMap`) via `cuTensorMapEncodeTiled`
    /// for Hopper (`sm_90a`) and Blackwell (`sm_100a`/`sm_103a`) TMA lanes (`P1-3`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tma_tensor_map_2d(
        &self,
        global_addr: u64,
        width_bytes: u64,
        height_rows: u64,
        row_stride_bytes: u64,
        box_width_bytes: u32,
        box_height_rows: u32,
        swizzle: CUtensorMapSwizzle,
    ) -> Result<CUtensorMap, HalError> {
        let Some(encode_fn) = self.api.cu_tensor_map_encode_tiled else {
            return Err(HalError::UnsupportedArch(
                "loaded CUDA driver lacks cuTensorMapEncodeTiled (requires CUDA 12.0+ / sm_90+)".into(),
            ));
        };
        if global_addr == 0 || width_bytes == 0 || height_rows == 0 {
            return Err(HalError::InvalidArg(
                "encode_tma_tensor_map_2d requires non-zero address and dimensions".into(),
            ));
        }
        self.make_current()?;
        let mut map = CUtensorMap::default();
        let global_dim = [width_bytes, height_rows];
        let global_strides = [row_stride_bytes];
        let box_dim = [box_width_bytes, box_height_rows];
        let elem_strides = [1u32, 1u32];
        // SAFETY: All pointer arguments point to stack arrays matching `tensor_rank = 2`
        // (`global_strides` has length `rank - 1 = 1` per CUDA Driver API specification).
        cu_check(
            unsafe {
                encode_fn(
                    &mut map,
                    CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    2,
                    global_addr as usize as *mut c_void,
                    global_dim.as_ptr(),
                    global_strides.as_ptr(),
                    box_dim.as_ptr(),
                    elem_strides.as_ptr(),
                    CU_TENSOR_MAP_INTERLEAVE_NONE,
                    swizzle,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
                )
            },
            "cuTensorMapEncodeTiled",
        )?;
        Ok(map)
    }

    /// Pins compact128 `U_A` (`640 KiB * batch`) into the persisting L2 cache window on `stream`.
    pub fn pin_basis_a_l2(
        &self,
        stream: StreamHandle,
        u_a_base_ptr: u64,
        u_a_bytes: usize,
    ) -> Result<usize, HalError> {
        if self.identity.max_l2_persist_bytes == 0 {
            return Ok(0);
        }
        self.make_current()?;
        // SAFETY: `self.make_current()` bound `self.ctx`; `stream` is a valid `CUstream`.
        unsafe {
            pin_basis_a_l2(
                &self.api,
                stream.0 as usize as CUstream,
                u_a_base_ptr,
                u_a_bytes,
                self.identity.max_l2_persist_bytes as usize,
            )
        }
    }

    /// Allocates a reusable 2-slot ping-pong `(chunk, slot)` CUDA Graph pool (`P0-4`).
    pub fn create_ping_pong_graph_pool(
        &self,
        num_chunks: usize,
    ) -> Result<CudaPingPongGraphPool, HalError> {
        CudaPingPongGraphPool::new(Arc::clone(&self.api), Arc::clone(&self.ctx), num_chunks)
    }

    fn unload_tracked_module(&self, module: ModuleHandle) {
        if let Ok(mut g) = self.loaded_modules.lock() {
            if let Some(pos) = g.iter().rposition(|&m| m == module) {
                g.remove(pos);
            }
        }
        let _ = self.unload_module(module);
    }

    /// Loads the `compact128` 6-kernel CUDA module (`cuda-sm{86,89,120}-compact128-v1`,
    /// `cuda-ptx-compute120-compact128-v1`, or `cuda-ptx-compute80-compact128-v1`) from `bundle`
    /// if present and supported (`sm >= 80`).
    /// Iterates the ordered candidate cascade (exact CUBIN -> `compute_120a` PTX on `sm_120` ->
    /// portable `compute_80` PTX), logging a warning on fallback instead of failing on the first
    /// load error.
    /// Returns `Ok(Some((artifact_id, module_handle)))` and configures `prl_compact_gemm_jackpot`
    /// with `101,376 B` (`99 KiB`) dynamic SMEM + `100%` SMEM carveout.
    pub fn load_compact128_module(
        &self,
        bundle: &VerifiedBundle,
    ) -> Result<Option<(String, ModuleHandle)>, HalError> {
        let candidates = resolve_cuda_compact128_candidates(&self.identity, bundle);
        if candidates.is_empty() {
            return Ok(None);
        }

        let mut last_err: Option<HalError> = None;
        for (idx, (entry, payload)) in candidates.iter().enumerate() {
            let is_ptx = entry.format == BundleFormat::PtxText;
            match self.load_module_with_format(payload, is_ptx) {
                Ok(module) => {
                    let gemm_fn = match self.get_function(module, "prl_compact_gemm_jackpot") {
                        Ok(f) => f,
                        Err(err) => {
                            self.unload_tracked_module(module);
                            return Err(err);
                        }
                    };
                    if let Err(err) = self.configure_compact128_function(gemm_fn) {
                        self.unload_tracked_module(module);
                        if let Some((next_entry, _)) = candidates.get(idx + 1) {
                            warn!(
                                pci = %self.identity.pci_bdf,
                                arch = %self.identity.arch_tag,
                                failed = %entry.artifact_id,
                                fallback = %next_entry.artifact_id,
                                error = %err,
                                "compact128 SMEM attribute configuration failed; falling back to next candidate"
                            );
                        }
                        last_err = Some(err);
                        continue;
                    }
                    return Ok(Some((entry.artifact_id.clone(), module)));
                }
                Err(err) => {
                    if let Some((next_entry, _)) = candidates.get(idx + 1) {
                        warn!(
                            pci = %self.identity.pci_bdf,
                            arch = %self.identity.arch_tag,
                            failed = %entry.artifact_id,
                            fallback = %next_entry.artifact_id,
                            error = %err,
                            "compact128 CUDA module load failed; falling back to next candidate"
                        );
                    }
                    last_err = Some(err);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| {
            HalError::Internal("compact128 candidate list exhausted unexpectedly".into())
        }))
    }

    /// Loads a supporting role module (`Jobprep`, `Challenge`, `VramCheck`) using the ordered
    /// candidate cascade (exact-SM CUBIN first, automatically falling back to portable PTX if an
    /// older driver rejects a newer-toolkit CUBIN).
    fn load_role_module_with_fallback(
        &self,
        bundle: &VerifiedBundle,
        role: BundleRole,
    ) -> Result<Option<(String, ModuleHandle)>, HalError> {
        let candidates = resolve_role_candidates(bundle, &self.identity, role);
        if candidates.is_empty() {
            return Ok(None);
        }
        let mut last_err: Option<HalError> = None;
        for (idx, (entry, payload, _)) in candidates.iter().enumerate() {
            let is_ptx = entry.format == BundleFormat::PtxText;
            match self.load_module_with_format(payload, is_ptx) {
                Ok(module) => return Ok(Some((entry.artifact_id.clone(), module))),
                Err(err) => {
                    if let Some((next_entry, _, _)) = candidates.get(idx + 1) {
                        warn!(
                            pci = %self.identity.pci_bdf,
                            arch = %self.identity.arch_tag,
                            role = ?role,
                            failed = %entry.artifact_id,
                            fallback = %next_entry.artifact_id,
                            error = %err,
                            "CUDA role module load failed; falling back to next candidate"
                        );
                    }
                    last_err = Some(err);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| {
            HalError::Internal(format!("CUDA {role:?} candidate list exhausted unexpectedly"))
        }))
    }

    fn load_module_with_format(
        &self,
        code_obj: &[u8],
        is_ptx: bool,
    ) -> Result<ModuleHandle, HalError> {
        if code_obj.is_empty() {
            return Err(HalError::InvalidArg("empty CUDA code object".into()));
        }
        // Guard against passing a CUDA 13.0+ CUBIN ELF (`EI_OSABI = 0x41`, `EI_ABIVERSION >= 8`)
        // to an older CUDA 12.x driver (`driver_version < 13000`): older `nvcuda.dll` builds
        // (e.g. R551 / CUDA 12.4) can access-violate (`0xC0000005`) inside `cuModuleLoadDataEx`
        // instead of returning an error code. Reject early so callers seamlessly fall back to
        // portable PTX (`.version 6.3 / 7.0 / 7.8 / 8.7`).
        if !is_ptx {
            check_cubin_driver_abi_compat(code_obj, self.api.driver_version)?;
        }
        self.make_current()?;

        let owned_ptx: Option<Vec<u8>> = if is_ptx && *code_obj.last().unwrap_or(&0) != 0 {
            let mut v = Vec::with_capacity(code_obj.len() + 1);
            v.extend_from_slice(code_obj);
            v.push(0);
            Some(v)
        } else {
            None
        };
        let image_ptr = owned_ptx
            .as_deref()
            .unwrap_or(code_obj)
            .as_ptr()
            .cast::<c_void>();

        let mut module: CUmodule = ptr::null_mut();
        if is_ptx {
            let mut error_log = vec![0u8; 4096];
            let mut options = [
                CU_JIT_OPTIMIZATION_LEVEL,
                CU_JIT_ERROR_LOG_BUFFER,
                CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            ];
            let mut opt_values = [
                4usize as *mut c_void,
                error_log.as_mut_ptr().cast::<c_void>(),
                error_log.len() as *mut c_void,
            ];
            // SAFETY: `image_ptr` is NUL-terminated PTX text; `options` and `opt_values` have
            // identical length 3, setting `CU_JIT_OPTIMIZATION_LEVEL = 4` (per Doc 03 §4.5) and
            // providing a mutable 4096-byte `error_log` buffer valid for the duration of this call.
            let res = cu_check(
                unsafe {
                    (self.api.cu_module_load_data_ex)(
                        &mut module,
                        image_ptr,
                        options.len() as c_uint,
                        options.as_mut_ptr(),
                        opt_values.as_mut_ptr(),
                    )
                },
                "cuModuleLoadDataEx(PTX O4)",
            );
            if let Err(err) = res {
                let end = error_log
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(error_log.len());
                let log_str = String::from_utf8_lossy(&error_log[..end]);
                let log_trimmed = log_str.trim();
                if log_trimmed.is_empty() {
                    return Err(err);
                }
                return Err(match err {
                    HalError::UnsupportedArch(m) => {
                        HalError::UnsupportedArch(format!("{m}; jit_log: {log_trimmed}"))
                    }
                    HalError::KernelLaunchFailed(m) => {
                        HalError::KernelLaunchFailed(format!("{m}; jit_log: {log_trimmed}"))
                    }
                    HalError::DeviceLost(m) => {
                        HalError::DeviceLost(format!("{m}; jit_log: {log_trimmed}"))
                    }
                    other => HalError::Internal(format!("{other}; jit_log: {log_trimmed}")),
                });
            }
        } else {
            // SAFETY: `image_ptr` is a verified CUBIN ELF64 code object; 0 JIT options needed.
            cu_check(
                unsafe {
                    (self.api.cu_module_load_data_ex)(
                        &mut module,
                        image_ptr,
                        0,
                        ptr::null_mut(),
                        ptr::null_mut(),
                    )
                },
                "cuModuleLoadDataEx(CUBIN)",
            )?;
        }

        let handle = ModuleHandle(module as usize as u64);
        if let Ok(mut g) = self.loaded_modules.lock() {
            g.push(handle);
        }
        Ok(handle)
    }
}

/// Checks whether a CUBIN ELF64 payload's `EI_ABIVERSION` is compatible with the loaded CUDA
/// driver before invoking `cuModuleLoadDataEx`.
///
/// CUDA 13.0+ (`nvcc >= 13.0`) emits `EI_OSABI = 0x41` (`ELFOSABI_CUDA`) with `EI_ABIVERSION >= 8`.
/// Older CUDA 12.x drivers (`driver_version < 13_000`, e.g., R551 / CUDA 12.4) can access-violate
/// (`0xC0000005`) inside `nvcuda.dll` instead of returning an error code when given an ABI v8 CUBIN.
fn check_cubin_driver_abi_compat(code_obj: &[u8], driver_version: c_int) -> Result<(), HalError> {
    if code_obj.len() >= 16
        && &code_obj[0..4] == b"\x7fELF"
        && code_obj[7] == 0x41
        && code_obj[8] >= 8
        && driver_version > 0
        && driver_version < 13_000
    {
        let maj = driver_version / 1000;
        let min = (driver_version % 1000) / 10;
        return Err(HalError::UnsupportedArch(format!(
            "CUDA CUBIN ELF ABI v{} requires CUDA driver >= 13.0 (loaded {maj}.{min})",
            code_obj[8]
        )));
    }
    Ok(())
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        self.quarantine.release_all();
        // SAFETY: Bind owning CUDA primary context and synchronize before unloading modules.
        // The underlying primary context is released by `PrimaryCtxGuard::drop` once all child
        // handles (`CudaDevice`, lanes, events, graphs, quarantine) have dropped.
        unsafe {
            let _ = (self.api.cu_ctx_set_current)(self.ctx.raw());
            let _ = (self.api.cu_ctx_synchronize)();
        }
        let mods: Vec<ModuleHandle> = self
            .loaded_modules
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        for m in mods {
            let _ = self.unload_module(m);
        }
    }
}

/// `EventBackendOps` adapter wrapping a CUDA `CUevent` for `CudaEventSync`.
pub struct CudaEventOps {
    api: Arc<CudaApi>,
    ctx: Arc<PrimaryCtxGuard>,
    event: EventHandle,
}

// SAFETY: `CudaEventOps` is owned by one GPU worker thread (`Send`) and destroys its `CUevent`
// exclusively in `Drop`, while `Arc<PrimaryCtxGuard>` keeps the primary `CUcontext` alive.
unsafe impl Send for CudaEventOps {}

impl Drop for CudaEventOps {
    fn drop(&mut self) {
        if self.event.0 != 0 {
            // SAFETY: `self.event` is a valid `CUevent` owned exclusively by `CudaEventOps`
            // on `self.ctx`.
            unsafe {
                let _ = (self.api.cu_ctx_set_current)(self.ctx.raw());
                let _ = (self.api.cu_event_destroy)(self.event.0 as usize as CUevent);
            }
        }
    }
}

impl EventBackendOps for CudaEventOps {
    fn record_event(&self, stream: StreamHandle) -> Result<(), HalError> {
        self.ctx.make_current()?;
        // SAFETY: `self.event` and `stream` are valid CUDA handles on `self.ctx`.
        cu_check(
            unsafe {
                (self.api.cu_event_record)(
                    self.event.0 as usize as CUevent,
                    stream.0 as usize as CUstream,
                )
            },
            "cuEventRecord",
        )
    }

    fn query_event(&self) -> Result<bool, HalError> {
        self.ctx.make_current()?;
        // SAFETY: `self.event` is a valid `CUevent` handle on `self.ctx`.
        let rc = unsafe { (self.api.cu_event_query)(self.event.0 as usize as CUevent) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            cu_check(rc, "cuEventQuery")?;
            Ok(false)
        }
    }

    fn sync_event_blocking(&self) -> Result<(), HalError> {
        self.ctx.make_current()?;
        // SAFETY: `self.event` is a valid `CUevent` handle on `self.ctx`.
        cu_check(
            unsafe { (self.api.cu_event_synchronize)(self.event.0 as usize as CUevent) },
            "cuEventSynchronize",
        )
    }
}

impl GpuDevice for CudaDevice {
    fn identity(&self) -> &GpuIdentity {
        &self.identity
    }

    fn make_current(&self) -> Result<(), HalError> {
        self.ctx.make_current()
    }

    fn free_and_total_vram(&self) -> Result<(u64, u64), HalError> {
        self.make_current()?;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        // SAFETY: `free_b` and `total_b` are valid mutable `usize` out-pointers.
        cu_check(
            unsafe { (self.api.cu_mem_get_info)(&mut free_b, &mut total_b) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free_b as u64, total_b as u64))
    }

    fn alloc_device(&self, bytes: usize, _align: usize) -> Result<DeviceBuf, HalError> {
        self.make_current()?;
        let alloc_bytes = bytes.max(1);
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: `ptr` is a valid out-pointer; `cuMemAlloc_v2` returns 256-byte-aligned VRAM.
        cu_check(
            unsafe { (self.api.cu_mem_alloc)(&mut ptr, alloc_bytes) },
            "cuMemAlloc_v2",
        )?;
        Ok(DeviceBuf {
            ptr,
            bytes: alloc_bytes,
        })
    }

    fn free_device(&self, buf: DeviceBuf) -> Result<(), HalError> {
        if buf.ptr == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `buf.ptr` was allocated by `cuMemAlloc_v2` on `self.ctx`.
        cu_check(unsafe { (self.api.cu_mem_free)(buf.ptr) }, "cuMemFree_v2")
    }

    fn alloc_pinned_mapped(&self, bytes: usize) -> Result<PinnedBuf, HalError> {
        self.make_current()?;
        let alloc_bytes = bytes.max(1);
        let mut host_ptr: *mut c_void = ptr::null_mut();
        let flags = CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE;
        // SAFETY: `host_ptr` is a valid out-pointer for portable mapped pinned host memory.
        cu_check(
            unsafe { (self.api.cu_mem_host_alloc)(&mut host_ptr, alloc_bytes, flags) },
            "cuMemHostAlloc",
        )?;

        let mut dev_ptr: CUdeviceptr = 0;
        // SAFETY: `host_ptr` was allocated with `CU_MEMHOSTALLOC_DEVICEMAP`.
        if let Err(e) = cu_check(
            unsafe { (self.api.cu_mem_host_get_device_pointer)(&mut dev_ptr, host_ptr, 0) },
            "cuMemHostGetDevicePointer_v2",
        ) {
            // SAFETY: Free `host_ptr` on error to prevent leaking pinned host memory.
            unsafe {
                let _ = (self.api.cu_mem_free_host)(host_ptr);
            }
            return Err(e);
        }

        Ok(PinnedBuf {
            host_ptr: host_ptr.cast::<u8>(),
            device_ptr: dev_ptr,
            bytes: alloc_bytes,
        })
    }

    fn free_pinned_mapped(&self, buf: PinnedBuf) -> Result<(), HalError> {
        if buf.host_ptr.is_null() {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `buf.host_ptr` was allocated by `cuMemHostAlloc` in `alloc_pinned_mapped`.
        cu_check(
            unsafe { (self.api.cu_mem_free_host)(buf.host_ptr.cast::<c_void>()) },
            "cuMemFreeHost",
        )
    }

    fn memcpy_htod(&self, dst: DeviceBuf, src: &[u8]) -> Result<(), HalError> {
        if src.is_empty() {
            return Ok(());
        }
        if src.len() > dst.bytes {
            return Err(HalError::InvalidArg(format!(
                "memcpy_htod overflow: src {} > dst {}",
                src.len(),
                dst.bytes
            )));
        }
        self.make_current()?;
        // SAFETY: `src` is a valid readable slice and `dst.ptr` has at least `src.len()` bytes.
        cu_check(
            unsafe { (self.api.cu_memcpy_htod)(dst.ptr, src.as_ptr().cast(), src.len()) },
            "cuMemcpyHtoD_v2",
        )
    }

    fn memcpy_dtoh(&self, dst: &mut [u8], src: DeviceBuf) -> Result<(), HalError> {
        if dst.is_empty() {
            return Ok(());
        }
        if dst.len() > src.bytes {
            return Err(HalError::InvalidArg(format!(
                "memcpy_dtoh overflow: dst {} > src {}",
                dst.len(),
                src.bytes
            )));
        }
        self.make_current()?;
        // SAFETY: `dst` is a valid writable slice and `src.ptr` has at least `dst.len()` bytes.
        cu_check(
            unsafe { (self.api.cu_memcpy_dtoh)(dst.as_mut_ptr().cast(), src.ptr, dst.len()) },
            "cuMemcpyDtoH_v2",
        )
    }

    fn memcpy_htod_async(
        &self,
        dst: DeviceBuf,
        src: &[u8],
        stream: StreamHandle,
    ) -> Result<(), HalError> {
        if src.is_empty() {
            return Ok(());
        }
        if src.len() > dst.bytes {
            return Err(HalError::InvalidArg(format!(
                "memcpy_htod_async overflow: src {} > dst {}",
                src.len(),
                dst.bytes
            )));
        }
        self.make_current()?;
        // SAFETY: `src` and `dst.ptr` are valid for `src.len()` bytes on `stream`.
        cu_check(
            unsafe {
                (self.api.cu_memcpy_htod_async)(
                    dst.ptr,
                    src.as_ptr().cast(),
                    src.len(),
                    stream.0 as usize as CUstream,
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    fn memcpy_dtoh_async(
        &self,
        dst: &mut [u8],
        src: DeviceBuf,
        stream: StreamHandle,
    ) -> Result<(), HalError> {
        if dst.is_empty() {
            return Ok(());
        }
        if dst.len() > src.bytes {
            return Err(HalError::InvalidArg(format!(
                "memcpy_dtoh_async overflow: dst {} > src {}",
                dst.len(),
                src.bytes
            )));
        }
        self.make_current()?;
        // SAFETY: `dst` and `src.ptr` are valid for `dst.len()` bytes on `stream`.
        cu_check(
            unsafe {
                (self.api.cu_memcpy_dtoh_async)(
                    dst.as_mut_ptr().cast(),
                    src.ptr,
                    dst.len(),
                    stream.0 as usize as CUstream,
                )
            },
            "cuMemcpyDtoHAsync_v2",
        )
    }

    fn memset_d32_async(
        &self,
        dst: DeviceBuf,
        value: u32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<(), HalError> {
        if count == 0 {
            return Ok(());
        }
        if count.saturating_mul(4) > dst.bytes {
            return Err(HalError::InvalidArg(format!(
                "memset_d32_async overflow: {} bytes > dst {}",
                count.saturating_mul(4),
                dst.bytes
            )));
        }
        self.make_current()?;
        // SAFETY: `dst.ptr` has at least `count * 4` device bytes on `stream`.
        cu_check(
            unsafe {
                (self.api.cu_memset_d32_async)(
                    dst.ptr,
                    value as c_uint,
                    count,
                    stream.0 as usize as CUstream,
                )
            },
            "cuMemsetD32Async",
        )
    }

    fn load_module_bytes(&self, code_obj: &[u8]) -> Result<ModuleHandle, HalError> {
        let is_ptx = code_obj.starts_with(b".version ");
        self.load_module_with_format(code_obj, is_ptx)
    }

    fn unload_module(&self, module: ModuleHandle) -> Result<(), HalError> {
        if module.0 == 0 {
            return Ok(());
        }
        self.make_current()?;
        if let Ok(mut g) = self.loaded_modules.lock() {
            g.retain(|&m| m != module);
        }
        // SAFETY: `module` is a valid `CUmodule` handle loaded on `self.ctx`.
        cu_check(
            unsafe { (self.api.cu_module_unload)(module.0 as usize as CUmodule) },
            "cuModuleUnload",
        )
    }

    fn get_function(&self, module: ModuleHandle, name: &str) -> Result<FunctionHandle, HalError> {
        self.make_current()?;
        let c_name = CString::new(name)
            .map_err(|_| HalError::InvalidArg(format!("interior NUL in kernel name '{name}'")))?;
        let mut func: CUfunction = ptr::null_mut();
        // SAFETY: `module` is a valid `CUmodule` and `c_name` is a NUL-terminated C string.
        cu_check(
            unsafe {
                (self.api.cu_module_get_function)(
                    &mut func,
                    module.0 as usize as CUmodule,
                    c_name.as_ptr(),
                )
            },
            "cuModuleGetFunction",
        )?;
        if name == "prl_compact_gemm_jackpot" || name.starts_with("prl_gemm_") {
            if let Some(get_attr) = self.api.cu_func_get_attribute {
                let mut num_regs: c_int = -1;
                let mut local_bytes: c_int = -1;
                let mut shared_bytes: c_int = -1;
                let mut max_threads: c_int = -1;
                // SAFETY: `func` is a valid `CUfunction` just resolved in the current context.
                unsafe {
                    let _ = get_attr(&mut num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func);
                    let _ = get_attr(&mut local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func);
                    let _ = get_attr(&mut shared_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func);
                    let _ = get_attr(
                        &mut max_threads,
                        CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                        func,
                    );
                }
                info!(
                    pci = %self.identity.pci_bdf,
                    func = name,
                    num_regs,
                    local_bytes,
                    shared_bytes,
                    max_threads,
                    "CUDA kernel JIT attributes"
                );
            }
        }
        Ok(FunctionHandle(func as usize as u64))
    }

    unsafe fn launch_kernel(
        &self,
        func: FunctionHandle,
        dims: LaunchDims,
        shared_mem_bytes: u32,
        stream: StreamHandle,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), HalError> {
        self.make_current()?;
        let params_ptr = if kernel_params.is_empty() {
            ptr::null_mut()
        } else {
            kernel_params.as_mut_ptr()
        };
        // SAFETY: Caller upholds `GpuDevice::launch_kernel` contract that `func` is a valid
        // `CUfunction` and `kernel_params` matches the kernel's exact ABI signature.
        cu_check(
            unsafe {
                (self.api.cu_launch_kernel)(
                    func.0 as usize as CUfunction,
                    dims.grid[0],
                    dims.grid[1],
                    dims.grid[2],
                    dims.block[0],
                    dims.block[1],
                    dims.block[2],
                    shared_mem_bytes,
                    stream.0 as usize as CUstream,
                    params_ptr,
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    fn create_stream(&self, priority: StreamPriority) -> Result<StreamHandle, HalError> {
        self.make_current()?;
        let prio = match priority {
            StreamPriority::High => self.greatest_stream_prio,
            StreamPriority::Low => self.least_stream_prio,
        };
        let mut stream: CUstream = ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer; `prio` is within the context's priority range.
        cu_check(
            unsafe {
                (self.api.cu_stream_create_with_priority)(
                    &mut stream,
                    CU_STREAM_NON_BLOCKING,
                    prio,
                )
            },
            "cuStreamCreateWithPriority",
        )?;
        Ok(StreamHandle(stream as usize as u64))
    }

    fn destroy_stream(&self, stream: StreamHandle) -> Result<(), HalError> {
        if stream.0 == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `stream` is a valid `CUstream` created by `create_stream`.
        cu_check(
            unsafe { (self.api.cu_stream_destroy)(stream.0 as usize as CUstream) },
            "cuStreamDestroy_v2",
        )
    }

    fn stream_synchronize(&self, stream: StreamHandle) -> Result<(), HalError> {
        self.make_current()?;
        // SAFETY: `stream` is a valid `CUstream` on `self.ctx`.
        cu_check(
            unsafe { (self.api.cu_stream_synchronize)(stream.0 as usize as CUstream) },
            "cuStreamSynchronize",
        )
    }

    fn stream_wait_event(&self, stream: StreamHandle, event: EventHandle) -> Result<(), HalError> {
        self.make_current()?;
        // SAFETY: `stream` and `event` are valid CUDA handles on `self.ctx`.
        cu_check(
            unsafe {
                (self.api.cu_stream_wait_event)(
                    stream.0 as usize as CUstream,
                    event.0 as usize as CUevent,
                    0,
                )
            },
            "cuStreamWaitEvent",
        )
    }

    fn device_synchronize(&self) -> Result<(), HalError> {
        self.make_current()?;
        // SAFETY: Synchronizes all streams on `self.ctx`.
        cu_check(unsafe { (self.api.cu_ctx_synchronize)() }, "cuCtxSynchronize")
    }

    fn create_event(&self, blocking: bool) -> Result<EventHandle, HalError> {
        self.make_current()?;
        let flags = if blocking {
            CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING
        } else {
            CU_EVENT_DISABLE_TIMING
        };
        let mut event: CUevent = ptr::null_mut();
        // SAFETY: `event` is a valid out-pointer.
        cu_check(
            unsafe { (self.api.cu_event_create)(&mut event, flags) },
            "cuEventCreate",
        )?;
        Ok(EventHandle(event as usize as u64))
    }

    fn destroy_event(&self, event: EventHandle) -> Result<(), HalError> {
        if event.0 == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `event` is a valid `CUevent` created by `create_event`.
        cu_check(
            unsafe { (self.api.cu_event_destroy)(event.0 as usize as CUevent) },
            "cuEventDestroy_v2",
        )
    }

    fn event_record(&self, event: EventHandle, stream: StreamHandle) -> Result<(), HalError> {
        self.make_current()?;
        // SAFETY: `event` and `stream` are valid CUDA handles on `self.ctx`.
        cu_check(
            unsafe {
                (self.api.cu_event_record)(
                    event.0 as usize as CUevent,
                    stream.0 as usize as CUstream,
                )
            },
            "cuEventRecord",
        )
    }

    fn event_query(&self, event: EventHandle) -> Result<bool, HalError> {
        self.make_current()?;
        // SAFETY: `event` is a valid `CUevent`.
        let rc = unsafe { (self.api.cu_event_query)(event.0 as usize as CUevent) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            cu_check(rc, "cuEventQuery")?;
            Ok(false)
        }
    }

    fn event_synchronize(&self, event: EventHandle) -> Result<(), HalError> {
        self.make_current()?;
        // SAFETY: `event` is a valid `CUevent`.
        cu_check(
            unsafe { (self.api.cu_event_synchronize)(event.0 as usize as CUevent) },
            "cuEventSynchronize",
        )
    }

    fn configure_l2_persistence(
        &self,
        stream: StreamHandle,
        base_ptr: u64,
        bytes: usize,
        hit_ratio: f32,
    ) -> Result<usize, HalError> {
        if self.identity.max_l2_persist_bytes == 0 {
            return Ok(0);
        }
        self.make_current()?;
        let clamped_bytes = bytes.min(self.identity.max_l2_persist_bytes as usize);
        // SAFETY: `self.make_current()` bound `self.ctx` and `stream` is a valid `CUstream`
        // created on this device.
        unsafe {
            configure_stream_l2_persistence(
                &self.api,
                stream.0 as usize as CUstream,
                base_ptr,
                clamped_bytes,
                hit_ratio,
            )
        }
    }

    fn reset_l2_persistence(&self, stream: StreamHandle) -> Result<(), HalError> {
        if self.identity.max_l2_persist_bytes == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `self.make_current()` bound `self.ctx` and `stream` is a valid `CUstream`
        // created on this device.
        unsafe { reset_stream_l2_persistence(&self.api, stream.0 as usize as CUstream) }
    }

    fn probe_loaded_clocks(&self, _stream: StreamHandle) -> Result<MemoryClockSnapshot, HalError> {
        self.make_current()?;
        let mut core_khz: c_int = 0;
        let mut mem_khz: c_int = 0;
        // SAFETY: `core_khz` and `mem_khz` are valid mutable `c_int` out-pointers.
        unsafe {
            let _ = (self.api.cu_device_get_attribute)(
                &mut core_khz,
                CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
                self.dev,
            );
            let _ = (self.api.cu_device_get_attribute)(
                &mut mem_khz,
                CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
                self.dev,
            );
        }
        Ok(MemoryClockSnapshot {
            actual_mem_mhz: (mem_khz.max(0) as u32) / 1000,
            requested_lock_mhz: None,
            applied_lock_mhz: None,
            actual_core_mhz: (core_khz.max(0) as u32) / 1000,
        })
    }

    fn load_lane(
        &self,
        bundle: &VerifiedBundle,
        clock: MemoryClockSnapshot,
        override_profile: Option<LaneProfile>,
    ) -> Result<Box<dyn CompiledLane>, HalError> {
        let resolved = resolve_cuda_lane(&self.identity, bundle, clock, override_profile)?;
        let is_ptx = resolved.entry.format == BundleFormat::PtxText;

        let (artifact_id, gemm_symbol, gemm_mod, profile, requires_extended_selftest) =
            match self.load_module_with_format(resolved.payload, is_ptx) {
                Ok(m) => (
                    resolved.entry.artifact_id.clone(),
                    resolved.entry.primary_gemm_symbol("prl_gemm_ptx_tile"),
                    m,
                    resolved.profile,
                    resolved.requires_extended_selftest,
                ),
                Err(exact_err) if !is_ptx => {
                    // If exact-SM CUBIN failed to load on this driver, attempt verified PTX fallback.
                    warn!(
                        pci = %self.identity.pci_bdf,
                        arch = %self.identity.arch_tag,
                        exact = %resolved.entry.artifact_id,
                        error = %exact_err,
                        "Exact-SM CUBIN load failed; attempting verified PTX fallback"
                    );
                    let ptx_resolved = resolve_cuda_lane(
                        &self.identity,
                        bundle,
                        clock,
                        Some(LaneProfile::VerifiedPtxFallback),
                    )?;
                    let m = self.load_module_with_format(ptx_resolved.payload, true)?;
                    (
                        ptx_resolved.entry.artifact_id.clone(),
                        ptx_resolved.entry.primary_gemm_symbol("prl_gemm_ptx_tile"),
                        m,
                        LaneProfile::VerifiedPtxFallback,
                        true,
                    )
                }
                Err(e) => return Err(e),
            };

        info!(
            "GPU {} ({}, {}): clock snapshot actual_mem={}MHz requested_lock={:?} applied_lock={:?} -> selected lane={} (profile={}, extended_selftest={})",
            self.identity.backend_ordinal,
            self.identity.pci_bdf,
            self.identity.arch_tag,
            clock.actual_mem_mhz,
            clock.requested_lock_mhz,
            clock.applied_lock_mhz,
            artifact_id,
            profile,
            requires_extended_selftest
        );

        let jobprep_mod = self
            .load_role_module_with_fallback(bundle, BundleRole::Jobprep)?
            .map(|(_, m)| m)
            .unwrap_or(gemm_mod);

        let challenge_mod = self
            .load_role_module_with_fallback(bundle, BundleRole::Challenge)?
            .map(|(_, m)| m)
            .unwrap_or(gemm_mod);

        // Attach `vram_check` (`compute_75` PTX / exact-SM cubin) to the quarantine manager if not
        // already attached (tracked in `self.loaded_modules` for clean unload on drop).
        if let Err(e) = self.attach_vram_check_bundle(bundle) {
            warn!(
                pci = %self.identity.pci_bdf,
                arch = %self.identity.arch_tag,
                error = %e,
                "Failed to attach CUDA vram_check module during load_lane"
            );
        }

        // Opt-in Turing `sm_75` 60.75 KiB dynamic SMEM + 100% carveout before first launch.
        if matches!(
            gemm_symbol.as_str(),
            "prl_gemm_sm75_tile" | "prl_gemm_sm75_compact_tile"
        ) {
            if let Ok(f) = self.get_function(gemm_mod, &gemm_symbol) {
                self.configure_turing_compact_function(f)?;
            }
        } else if gemm_symbol == "prl_compact_gemm_jackpot" {
            let f = self.get_function(gemm_mod, &gemm_symbol)?;
            self.configure_compact128_function(f)?;
        }

        Ok(Box::new(CudaLane {
            api: Arc::clone(&self.api),
            ctx: Arc::clone(&self.ctx),
            l2_cache_bytes: self.identity.l2_cache_bytes as usize,
            max_l2_persist_bytes: self.identity.max_l2_persist_bytes as usize,
            artifact_id,
            gemm_symbol,
            profile,
            requires_extended_selftest,
            jobprep_mod,
            gemm_mod,
            challenge_mod,
        }))
    }

    fn vram_quarantine(&self) -> &dyn VramQuarantine {
        &self.quarantine
    }

    fn attach_vram_check_bundle(&self, bundle: &VerifiedBundle) -> Result<(), HalError> {
        {
            let guard = self
                .vram_check_fns
                .lock()
                .map_err(|_| HalError::Internal("cuda vram_check_fns lock poisoned".into()))?;
            if guard.is_some() {
                return Ok(());
            }
        }
        let Some((_, vc_mod)) =
            self.load_role_module_with_fallback(bundle, BundleRole::VramCheck)?
        else {
            warn!(
                pci = %self.identity.pci_bdf,
                arch = %self.identity.arch_tag,
                "No BundleRole::VramCheck artifact found in .prlkb for NVIDIA GPU"
            );
            return Ok(());
        };
        let (w, v) = match (
            self.get_function(vc_mod, "prl_vram_check_write"),
            self.get_function(vc_mod, "prl_vram_check_verify"),
        ) {
            (Ok(w), Ok(v)) => (w, v),
            (Err(e), _) | (_, Err(e)) => {
                self.unload_tracked_module(vc_mod);
                return Err(e);
            }
        };
        let mut guard = self
            .vram_check_fns
            .lock()
            .map_err(|_| HalError::Internal("cuda vram_check_fns lock poisoned".into()))?;
        *guard = Some((w, v));
        Ok(())
    }

    fn create_event_sync(&self, policy: SyncPolicy) -> Result<Box<dyn EventSync>, HalError> {
        Ok(Box::new(CudaDevice::create_event_sync(self, policy)?))
    }

    fn create_ping_pong_graphs(
        &self,
        num_chunks: usize,
    ) -> Result<Option<Box<dyn PingPongGraphs>>, HalError> {
        let pool = CudaDevice::create_ping_pong_graph_pool(self, num_chunks.max(1))?;
        if pool.supports_graphs() {
            Ok(Some(Box::new(pool)))
        } else {
            Ok(None)
        }
    }

    fn load_compact128_module(
        &self,
        bundle: &VerifiedBundle,
    ) -> Result<Option<(String, ModuleHandle)>, HalError> {
        CudaDevice::load_compact128_module(self, bundle)
    }

    fn pin_basis_a_l2(
        &self,
        stream: StreamHandle,
        u_a_base_ptr: u64,
        u_a_bytes: usize,
    ) -> Result<usize, HalError> {
        CudaDevice::pin_basis_a_l2(self, stream, u_a_base_ptr, u_a_bytes)
    }
}

/// Loaded NVIDIA CUDA `CompiledLane`.
pub struct CudaLane {
    api: Arc<CudaApi>,
    ctx: Arc<PrimaryCtxGuard>,
    l2_cache_bytes: usize,
    max_l2_persist_bytes: usize,
    artifact_id: String,
    gemm_symbol: String,
    profile: LaneProfile,
    requires_extended_selftest: bool,
    jobprep_mod: ModuleHandle,
    gemm_mod: ModuleHandle,
    challenge_mod: ModuleHandle,
}

// SAFETY: `CudaLane` is exclusively owned by a single GPU worker thread (`Send`), and its
// `Arc<PrimaryCtxGuard>` keeps the primary `CUcontext` alive for the lane and its graphs.
unsafe impl Send for CudaLane {}

impl CompiledLane for CudaLane {
    fn artifact_id(&self) -> &str {
        &self.artifact_id
    }

    fn gemm_symbol(&self) -> &str {
        &self.gemm_symbol
    }

    fn profile(&self) -> LaneProfile {
        self.profile
    }

    fn requires_extended_selftest(&self) -> bool {
        self.requires_extended_selftest
    }

    fn jobprep_module(&self) -> ModuleHandle {
        self.jobprep_mod
    }

    fn gemm_module(&self) -> ModuleHandle {
        self.gemm_mod
    }

    fn challenge_module(&self) -> ModuleHandle {
        self.challenge_mod
    }

    fn default_tile_config(&self, params: &PearlGeometry) -> TileDispatchConfig {
        let plan = compute_l2_persist_plan(
            self.l2_cache_bytes,
            self.max_l2_persist_bytes,
            params.k as usize,
            None,
        );
        let slice_rows = 4096u32.min(params.m).max(128);
        let (block_threads, shared_mem_bytes) = match self.gemm_symbol.as_str() {
            "prl_compact_gemm_jackpot" => (256u32, COMPACT128_DYNAMIC_SMEM_BYTES as u32),
            "prl_gemm_sm75_tile" | "prl_gemm_sm75_compact_tile" => {
                (384u32, TURING_COMPACT_DYNAMIC_SMEM_BYTES as u32)
            }
            _ => (256u32, 0u32),
        };
        TileDispatchConfig {
            slice_rows,
            batch_slices: 4,
            block_threads,
            shared_mem_bytes,
            a_band_bytes: plan.a_band_persist_bytes,
        }
    }

    fn macro_tile_dims(&self, tile_h: u32, tile_w: u32) -> (u32, u32) {
        match self.gemm_symbol.as_str() {
            "prl_compact_gemm_jackpot" => (128, 384),
            "prl_gemm_sm75_tile" | "prl_gemm_sm75_compact_tile" => match (tile_h, tile_w) {
                (16, 16) | (8, 16) => (128, 256),
                _ => (tile_h, tile_w),
            },
            "prl_gemm_sm75_dp4a_tile" => {
                if tile_h == 16 && tile_w == 16 {
                    (64, 64)
                } else {
                    (tile_h, tile_w)
                }
            }
            _ => match (tile_h, tile_w) {
                (16, 16) | (8, 16) | (8, 32) | (2, 64) => (128, 128),
                (16, 12) => (128, 96),
                _ => (tile_h, tile_w),
            },
        }
    }

    fn smem_carveout_pct(&self) -> Option<u32> {
        match self.gemm_symbol.as_str() {
            "prl_compact_gemm_jackpot"
            | "prl_gemm_sm75_tile"
            | "prl_gemm_sm75_compact_tile"
            | "prl_gemm_sm90_tma_tile"
            | "prl_gemm_sm100_tma_tile" => Some(100),
            _ => None,
        }
    }

    fn build_execution_graph(
        &self,
        spec: &GraphBuildSpec,
    ) -> Result<Box<dyn ExecutionGraph>, HalError> {
        let g = CudaExecutionGraph::new(Arc::clone(&self.api), Arc::clone(&self.ctx), *spec)?;
        Ok(Box::new(g))
    }
}

fn read_linux_pci_device_id(pci_bdf: PciBdf) -> Option<u16> {
    #[cfg(target_os = "linux")]
    {
        let path = format!("/sys/bus/pci/devices/{pci_bdf}/device");
        let raw = std::fs::read_to_string(path).ok()?;
        let trimmed = raw.trim().strip_prefix("0x").unwrap_or(raw.trim());
        u16::from_str_radix(trimmed, 16).ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pci_bdf;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::{
        build_bundle, BundleBuildInput, ELF_MACHINE_CUDA, HOST_OS_ABI_PORTABLE,
    };
    use crate::cuda::l2_persist::{compute_basis_a_l2_plan, COMPACT128_BASIS_A_ROW_BYTES};

    fn dummy_cubin() -> Vec<u8> {
        let mut b = vec![0u8; 80];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        b[6] = 1;
        b[18..20].copy_from_slice(&ELF_MACHINE_CUDA.to_le_bytes());
        b
    }

    fn dummy_ptx(target: &str, sym: &str) -> Vec<u8> {
        format!(".version 8.0\n.target {target}\n.address_size 64\n.visible .entry {sym}() {{ ret; }}\n\0")
            .into_bytes()
    }

    fn mock_nv_id(sm: u16, pci_dev_id: u16) -> GpuIdentity {
        let arch = GpuArch::CudaSm(sm);
        GpuIdentity {
            vendor: Vendor::Nvidia,
            backend_ordinal: 0,
            pci_bdf: PciBdf::new(0, 1, 0, 0),
            uuid: "GPU-test".into(),
            name: format!("NVIDIA sm_{sm}"),
            arch,
            arch_tag: arch.arch_tag(),
            compute_units: 48,
            total_vram_bytes: 12 * 1024 * 1024 * 1024,
            l2_cache_bytes: 48 * 1024 * 1024,
            max_l2_persist_bytes: 36 * 1024 * 1024,
            pci_vendor_device: (0x10de, pci_dev_id),
        }
    }

    #[test]
    fn non_tensor_turing_pci_blocklist_covers_gtx16_mx450_t500_cmp30hx() {
        // Non-Tensor Turing SKUs must match
        for dev_id in [0x2182, 0x2184, 0x21C4, 0x2187, 0x2189, 0x1F82, 0x1F97, 0x1FBB, 0x1FB0] {
            assert!(
                is_non_tensor_turing_pci_device(dev_id),
                "expected 0x{dev_id:04x} to be classified as non-Tensor Turing"
            );
        }
        // Tensor-Core Turing/Ampere/Ada/Blackwell SKUs must NOT match
        for dev_id in [0x1E07, 0x1F08, 0x2504, 0x2704, 0x2F04, 0x0000] {
            assert!(
                !is_non_tensor_turing_pci_device(dev_id),
                "expected 0x{dev_id:04x} NOT to be blocked as non-Tensor Turing"
            );
        }
    }

    #[test]
    fn resolve_cuda_lane_routes_non_tensor_turing_to_dp4a_and_resolves_compact128() {
        let inputs = vec![
            BundleBuildInput {
                artifact_id: "nvidia-sm75-gemm-base-v1".into(),
                vendor: Vendor::Nvidia,
                arch: "sm_75".into(),
                role: BundleRole::NoisyGemm,
                profile: "standard".into(),
                format: BundleFormat::CubinElf,
                min_driver: "525.60".into(),
                symbols: vec!["prl_gemm_sm75_tile".into()],
                payload: dummy_cubin(),
            },
            BundleBuildInput {
                artifact_id: "nvidia-compute_75-gemm-ptx-v1".into(),
                vendor: Vendor::Nvidia,
                arch: "compute_75".into(),
                role: BundleRole::NoisyGemm,
                profile: "verified_ptx".into(),
                format: BundleFormat::PtxText,
                min_driver: "525.60".into(),
                symbols: vec!["prl_gemm_sm75_dp4a_tile".into()],
                payload: dummy_ptx("sm_75", "prl_gemm_sm75_dp4a_tile"),
            },
            BundleBuildInput {
                artifact_id: "cuda-sm75-compact128-v1".into(),
                vendor: Vendor::Nvidia,
                arch: "sm_75".into(),
                role: BundleRole::NoisyGemm,
                profile: "compact128".into(),
                format: BundleFormat::CubinElf,
                min_driver: "525.60".into(),
                symbols: vec!["prl_compact_gemm_jackpot".into()],
                payload: dummy_cubin(),
            },
            BundleBuildInput {
                artifact_id: "cuda-ptx-compute75-compact128-v1".into(),
                vendor: Vendor::Nvidia,
                arch: "compute_75".into(),
                role: BundleRole::NoisyGemm,
                profile: "compact128".into(),
                format: BundleFormat::PtxText,
                min_driver: "525.60".into(),
                symbols: vec!["prl_compact_gemm_jackpot".into()],
                payload: dummy_ptx("sm_75", "prl_compact_gemm_jackpot"),
            },
            BundleBuildInput {
                artifact_id: "cuda-sm89-compact128-v1".into(),
                vendor: Vendor::Nvidia,
                arch: "sm_89".into(),
                role: BundleRole::NoisyGemm,
                profile: "compact128".into(),
                format: BundleFormat::CubinElf,
                min_driver: "550.54".into(),
                symbols: vec!["prl_compact_gemm_jackpot".into()],
                payload: dummy_cubin(),
            },
            BundleBuildInput {
                artifact_id: "cuda-ptx-compute80-compact128-v1".into(),
                vendor: Vendor::Nvidia,
                arch: "compute_80".into(),
                role: BundleRole::NoisyGemm,
                profile: "compact128".into(),
                format: BundleFormat::PtxText,
                min_driver: "525.60".into(),
                symbols: vec!["prl_compact_gemm_jackpot".into()],
                payload: dummy_ptx("sm_80", "prl_compact_gemm_jackpot"),
            },
            BundleBuildInput {
                artifact_id: "cuda-ptx-compute120-compact128-v1".into(),
                vendor: Vendor::Nvidia,
                arch: "compute_120a".into(),
                role: BundleRole::NoisyGemm,
                profile: "compact128".into(),
                format: BundleFormat::PtxText,
                min_driver: "570.00".into(),
                symbols: vec!["prl_compact_gemm_jackpot".into()],
                payload: dummy_ptx("sm_120a", "prl_compact_gemm_jackpot"),
            },
            BundleBuildInput {
                artifact_id: "nvidia-compute_80-gemm-ptx-v1".into(),
                vendor: Vendor::Nvidia,
                arch: "compute_80".into(),
                role: BundleRole::NoisyGemm,
                profile: "verified_ptx".into(),
                format: BundleFormat::PtxText,
                min_driver: "525.60".into(),
                symbols: vec!["prl_gemm_ptx_tile".into()],
                payload: dummy_ptx("sm_80", "prl_gemm_ptx_tile"),
            },
        ];
        let raw = build_bundle("test-compact128", HOST_OS_ABI_PORTABLE, 0b11, &inputs).unwrap();
        let bundle = VerifiedBundle::from_bytes(&raw).unwrap();

        // GTX 1660 Super (0x21C4) routes to compute_75 dp4a PTX instead of sm_75 Tensor Core cubin,
        // and never resolves any compact128 candidate.
        let gtx1660s = mock_nv_id(75, 0x21C4);
        let lane = resolve_cuda_lane(&gtx1660s, &bundle, MemoryClockSnapshot::default(), None).unwrap();
        assert_eq!(lane.entry.artifact_id, "nvidia-compute_75-gemm-ptx-v1");
        assert!(resolve_cuda_compact128_candidates(&gtx1660s, &bundle).is_empty());

        // RTX 2060 (0x1F08) resolves sm_75 Tensor Core cubin on dense path AND
        // sm_75 compact128 cubin -> compute_75 compact128 PTX on compact128 path.
        let rtx2060 = mock_nv_id(75, 0x1F08);
        let lane_tc = resolve_cuda_lane(&rtx2060, &bundle, MemoryClockSnapshot::default(), None).unwrap();
        assert_eq!(lane_tc.entry.artifact_id, "nvidia-sm75-gemm-base-v1");
        let c75_candidates: Vec<&str> = resolve_cuda_compact128_candidates(&rtx2060, &bundle)
            .into_iter()
            .map(|(e, _)| e.artifact_id.as_str())
            .collect();
        assert_eq!(
            c75_candidates,
            vec![
                "cuda-sm75-compact128-v1",
                "cuda-ptx-compute75-compact128-v1",
            ]
        );

        // Datacenter sm_100 / sm_103 resolve compute_80 compact128 PTX.
        for dc_sm in [100u16, 103u16] {
            let dc = mock_nv_id(dc_sm, 0x2900);
            let (cdc, _) = resolve_cuda_compact128_lane(&dc, &bundle).unwrap();
            assert_eq!(cdc.artifact_id, "cuda-ptx-compute80-compact128-v1");
        }

        // sm_89 resolves exact compact128 cubin; sm_86 and sm_90 fall back to compute_80 compact128 PTX.
        let rtx4080 = mock_nv_id(89, 0x2704);
        let (c89, _) = resolve_cuda_compact128_lane(&rtx4080, &bundle).unwrap();
        assert_eq!(c89.artifact_id, "cuda-sm89-compact128-v1");

        let rtx3060 = mock_nv_id(86, 0x2504);
        let (c86, _) = resolve_cuda_compact128_lane(&rtx3060, &bundle).unwrap();
        assert_eq!(c86.artifact_id, "cuda-ptx-compute80-compact128-v1");

        let h100 = mock_nv_id(90, 0x2330);
        let (c90, _) = resolve_cuda_compact128_lane(&h100, &bundle).unwrap();
        assert_eq!(c90.artifact_id, "cuda-ptx-compute80-compact128-v1");

        // sm_120 resolves compute_120a compact128 PTX when sm_120a cubin is absent;
        // sm_121+ avoids sm_120a-only PTX and falls back cleanly to compute_80 PTX.
        // Standard PTX cascade for sm_86 and sm_120 does NOT get shadowed by compact128 PTX.
        let rtx5070 = mock_nv_id(120, 0x2F04);
        let (c120, _) = resolve_cuda_compact128_lane(&rtx5070, &bundle).unwrap();
        assert_eq!(c120.artifact_id, "cuda-ptx-compute120-compact128-v1");

        let sm121 = mock_nv_id(121, 0x2F10);
        let (c121, _) = resolve_cuda_compact128_lane(&sm121, &bundle).unwrap();
        assert_eq!(c121.artifact_id, "cuda-ptx-compute80-compact128-v1");

        let dense_fb = resolve_cuda_lane(&rtx3060, &bundle, MemoryClockSnapshot::default(), None).unwrap();
        assert_eq!(dense_fb.entry.artifact_id, "nvidia-compute_80-gemm-ptx-v1");
        let dense_120 = resolve_cuda_lane(&rtx5070, &bundle, MemoryClockSnapshot::default(), None).unwrap();
        assert_eq!(dense_120.entry.artifact_id, "nvidia-compute_80-gemm-ptx-v1");

        // When cuda-sm120-compact128-v1 cubin is present, sm_120 prefers it over compute_120 PTX.
        let mut with_cubin = inputs.clone();
        with_cubin.push(BundleBuildInput {
            artifact_id: "cuda-sm120-compact128-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "sm_120a".into(),
            role: BundleRole::NoisyGemm,
            profile: "compact128".into(),
            format: BundleFormat::CubinElf,
            min_driver: "570.00".into(),
            symbols: vec!["prl_compact_gemm_jackpot".into()],
            payload: dummy_cubin(),
        });
        let raw_cubin = build_bundle("test-compact128-cubin", HOST_OS_ABI_PORTABLE, 0b11, &with_cubin).unwrap();
        let bundle_cubin = VerifiedBundle::from_bytes(&raw_cubin).unwrap();
        let (c120_cubin, _) = resolve_cuda_compact128_lane(&rtx5070, &bundle_cubin).unwrap();
        assert_eq!(c120_cubin.artifact_id, "cuda-sm120-compact128-v1");
        let c120_candidates: Vec<&str> = resolve_cuda_compact128_candidates(&rtx5070, &bundle_cubin)
            .into_iter()
            .map(|(e, _)| e.artifact_id.as_str())
            .collect();
        assert_eq!(
            c120_candidates,
            vec![
                "cuda-sm120-compact128-v1",
                "cuda-ptx-compute120-compact128-v1",
                "cuda-ptx-compute80-compact128-v1",
            ]
        );

        // Windows fallback (pci_device_id == 0): GTX 1660 SUPER still routes to dp4a PTX.
        let mut gtx_win = mock_nv_id(75, 0);
        gtx_win.name = "NVIDIA GeForce GTX 1660 SUPER".into();
        let lane_win =
            resolve_cuda_lane(&gtx_win, &bundle_cubin, MemoryClockSnapshot::default(), None)
                .unwrap();
        assert_eq!(lane_win.entry.artifact_id, "nvidia-compute_75-gemm-ptx-v1");

        // When neither sm_120 cubin nor compute_120 PTX is present, sm_120 falls back to compute_80 PTX.
        let without_120: Vec<_> = inputs
            .into_iter()
            .filter(|i| i.artifact_id != "cuda-ptx-compute120-compact128-v1")
            .collect();
        let raw_fb = build_bundle("test-compact128-fb", HOST_OS_ABI_PORTABLE, 0b11, &without_120).unwrap();
        let bundle_fb = VerifiedBundle::from_bytes(&raw_fb).unwrap();
        let (c120_fb, _) = resolve_cuda_compact128_lane(&rtx5070, &bundle_fb).unwrap();
        assert_eq!(c120_fb.artifact_id, "cuda-ptx-compute80-compact128-v1");
    }

    #[test]
    fn basis_a_l2_plan_and_tensor_map_layout() {
        assert_eq!(std::mem::size_of::<CUtensorMap>(), 128);
        assert_eq!(std::mem::align_of::<CUtensorMap>(), 64);

        // 5120 rows * 128 B = 640 KiB per nonce; batch=8 -> 5 MiB inside 36 MiB persist cap.
        let plan = compute_basis_a_l2_plan(48 * 1024 * 1024, 36 * 1024 * 1024, 5120, 8);
        assert!(plan.enabled);
        assert_eq!(plan.a_band_persist_bytes, 5120 * COMPACT128_BASIS_A_ROW_BYTES * 8);
        assert_eq!(plan.a_band_persist_bytes, 5 * 1024 * 1024);

        // Clamps cleanly when batch exceeds persist cap.
        let clamped = compute_basis_a_l2_plan(48 * 1024 * 1024, 4 * 1024 * 1024, 5120, 16);
        assert!(clamped.enabled);
        assert_eq!(clamped.a_band_persist_bytes, 4 * 1024 * 1024);
    }

    #[test]
    fn cubin_abi_v8_guard_rejects_cuda12_drivers_and_allows_cuda13() {
        let mut cubin_v8 = vec![0u8; 64];
        cubin_v8[0..4].copy_from_slice(b"\x7fELF");
        cubin_v8[7] = 0x41; // ELFOSABI_CUDA
        cubin_v8[8] = 8; // CUDA 13.x CUBIN ABI

        assert!(check_cubin_driver_abi_compat(&cubin_v8, 12_040).is_err());
        assert!(check_cubin_driver_abi_compat(&cubin_v8, 12_080).is_err());
        assert!(check_cubin_driver_abi_compat(&cubin_v8, 13_000).is_ok());
        assert!(check_cubin_driver_abi_compat(&cubin_v8, 13_050).is_ok());

        let mut cubin_v7 = cubin_v8.clone();
        cubin_v7[8] = 7; // CUDA 12.x CUBIN ABI
        assert!(check_cubin_driver_abi_compat(&cubin_v7, 12_040).is_ok());
    }
}
