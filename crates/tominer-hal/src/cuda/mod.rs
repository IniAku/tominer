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
use crate::cuda::graph::CudaExecutionGraph;
use crate::cuda::l2_persist::{
    compute_l2_persist_plan, configure_stream_l2_persistence, reset_stream_l2_persistence,
};
use crate::cuda::loader::CudaApi;
use crate::cuda::sys::{
    cu_check, CUcontext, CUdevice, CUdeviceptr, CUevent, CUfunction, CUmodule,
    CUstream, CUuuid, CUDA_ERROR_NOT_READY, CUDA_SUCCESS,
    CU_DEVICE_ATTRIBUTE_CLOCK_RATE, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_EVENT_BLOCKING_SYNC, CU_EVENT_DISABLE_TIMING,
    CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_OPTIMIZATION_LEVEL,
    CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE, CU_STREAM_NON_BLOCKING,
};
use crate::device::{
    DeviceBuf, EventHandle, FunctionHandle, GpuArch, GpuIdentity, GraphBuildSpec, LaneProfile,
    LaunchDims, MemoryClockSnapshot, ModuleHandle, PciBdf, PearlGeometry, PinnedBuf, StreamHandle,
    StreamPriority, SyncPolicy, TileDispatchConfig, Vendor,
};
use crate::error::HalError;
use crate::quarantine::{QuarantineOps, VramQuarantineManager};
use crate::router::{resolve_role_entry, select_gemm_route};
use crate::sync::{AdaptiveEventSync, EventBackendOps};
use crate::traits::{CompiledLane, ComputeBackend, ExecutionGraph, GpuDevice, VramQuarantine};

/// Calibrated adaptive `EventSync` specialized for NVIDIA CUDA Driver API events.
pub type CudaEventSync = AdaptiveEventSync<CudaEventOps>;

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

    let route = select_gemm_route(identity, clock, override_profile)?;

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
                pci_vendor_device: (0x10de, 0),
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

/// Quarantine adapter backed by live CUDA Driver API allocations and optional `vram_check`
/// (`compute_75` PTX / cubin) kernels.
struct CudaQuarantineOps {
    api: Arc<CudaApi>,
    ctx: CUcontext,
    vram_check_fns: Arc<Mutex<Option<(FunctionHandle, FunctionHandle)>>>,
}

// SAFETY: `CUcontext` and `CUfunction` are opaque driver handles; `cuCtxSetCurrent` binds the
// context per thread and `vram_check_fns` is protected by a `Mutex`.
unsafe impl Send for CudaQuarantineOps {}
// SAFETY: All mutable state is synchronized via `Mutex` and CUDA context binding is thread-local.
unsafe impl Sync for CudaQuarantineOps {}

impl QuarantineOps for CudaQuarantineOps {
    fn mem_info(&self) -> Result<(u64, u64), HalError> {
        // SAFETY: Bind owning CUDA context before querying memory info.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;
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
        // SAFETY: Bind owning CUDA context before `cuMemAlloc_v2`.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;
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
        // SAFETY: Bind owning CUDA context before `cuMemFree_v2`.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `buf.ptr` was allocated by `cuMemAlloc_v2` in `alloc_slab`.
        cu_check(unsafe { (self.api.cu_mem_free)(buf.ptr) }, "cuMemFree_v2")
    }

    fn run_pass(&self, pass_index: u32, slabs: &[DeviceBuf]) -> Result<Vec<u32>, HalError> {
        // SAFETY: Bind owning CUDA context before running quarantine pass.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;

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

/// Active NVIDIA CUDA GPU device handle owning a retained primary `CUcontext`.
pub struct CudaDevice {
    api: Arc<CudaApi>,
    identity: GpuIdentity,
    dev: CUdevice,
    ctx: CUcontext,
    least_stream_prio: c_int,
    greatest_stream_prio: c_int,
    vram_check_fns: Arc<Mutex<Option<(FunctionHandle, FunctionHandle)>>>,
    quarantine: VramQuarantineManager<CudaQuarantineOps>,
    loaded_modules: Mutex<Vec<ModuleHandle>>,
}

// SAFETY: `CudaDevice` is exclusively owned by a single GPU worker thread (`Send`), and its
// `CUcontext` is retained for the lifetime of `CudaDevice` and released in `Drop`.
unsafe impl Send for CudaDevice {}

impl CudaDevice {
    fn new(api: Arc<CudaApi>, identity: GpuIdentity) -> Result<Self, HalError> {
        let mut dev: CUdevice = 0;
        // SAFETY: `dev` is a valid out-pointer; `backend_ordinal` came from `enumerate_devices`.
        cu_check(
            unsafe { (api.cu_device_get)(&mut dev, identity.backend_ordinal as c_int) },
            "cuDeviceGet",
        )?;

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

        let mut least: c_int = 0;
        let mut greatest: c_int = 0;
        // SAFETY: `least` and `greatest` are valid mutable `c_int` out-pointers.
        let _ = unsafe { (api.cu_ctx_get_stream_priority_range)(&mut least, &mut greatest) };

        let vram_check_fns = Arc::new(Mutex::new(None));
        let quarantine_ops = CudaQuarantineOps {
            api: Arc::clone(&api),
            ctx,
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
                ctx: self.ctx,
                event,
            },
            policy,
        ))
    }

    fn load_module_with_format(
        &self,
        code_obj: &[u8],
        is_ptx: bool,
    ) -> Result<ModuleHandle, HalError> {
        if code_obj.is_empty() {
            return Err(HalError::InvalidArg("empty CUDA code object".into()));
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

impl Drop for CudaDevice {
    fn drop(&mut self) {
        self.quarantine.release_all();
        // SAFETY: Bind owning CUDA primary context and synchronize before unloading modules.
        unsafe {
            let _ = (self.api.cu_ctx_set_current)(self.ctx);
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
        // SAFETY: Matches `cuDevicePrimaryCtxRetain` called in `CudaDevice::new`.
        unsafe {
            let _ = (self.api.cu_device_primary_ctx_release)(self.dev);
        }
    }
}

/// `EventBackendOps` adapter wrapping a CUDA `CUevent` for `CudaEventSync`.
pub struct CudaEventOps {
    api: Arc<CudaApi>,
    ctx: CUcontext,
    event: EventHandle,
}

// SAFETY: `CudaEventOps` is owned by one GPU worker thread (`Send`) and destroys its `CUevent`
// exclusively in `Drop`.
unsafe impl Send for CudaEventOps {}

impl Drop for CudaEventOps {
    fn drop(&mut self) {
        if self.event.0 != 0 {
            // SAFETY: `self.event` is a valid `CUevent` owned exclusively by `CudaEventOps`.
            unsafe {
                let _ = (self.api.cu_ctx_set_current)(self.ctx);
                let _ = (self.api.cu_event_destroy)(self.event.0 as usize as CUevent);
            }
        }
    }
}

impl EventBackendOps for CudaEventOps {
    fn record_event(&self, stream: StreamHandle) -> Result<(), HalError> {
        // SAFETY: Bind owning context and record `self.event` on `stream`.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;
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
        // SAFETY: `self.event` is a valid `CUevent` handle.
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
        // SAFETY: `self.event` is a valid `CUevent` handle.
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
        // SAFETY: Binds this device's retained primary `CUcontext` to the calling thread.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )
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

        let jobprep_mod =
            if let Some((e, _, _)) = resolve_role_entry(bundle, &self.identity, BundleRole::Jobprep)
            {
                let payload = bundle.payload_for(e)?;
                self.load_module_with_format(payload, e.format == BundleFormat::PtxText)?
            } else {
                gemm_mod
            };

        let challenge_mod = if let Some((e, _, _)) =
            resolve_role_entry(bundle, &self.identity, BundleRole::Challenge)
        {
            let payload = bundle.payload_for(e)?;
            self.load_module_with_format(payload, e.format == BundleFormat::PtxText)?
        } else {
            gemm_mod
        };

        // Attach `vram_check` (`compute_75` PTX / exact-SM cubin) to the quarantine manager if present.
        if let Some((e, _, _)) = resolve_role_entry(bundle, &self.identity, BundleRole::VramCheck) {
            if let Ok(payload) = bundle.payload_for(e) {
                if let Ok(vc_mod) =
                    self.load_module_with_format(payload, e.format == BundleFormat::PtxText)
                {
                    if let (Ok(w), Ok(v)) = (
                        self.get_function(vc_mod, "prl_vram_check_write"),
                        self.get_function(vc_mod, "prl_vram_check_verify"),
                    ) {
                        if let Ok(mut guard) = self.vram_check_fns.lock() {
                            *guard = Some((w, v));
                        }
                    }
                }
            }
        }

        Ok(Box::new(CudaLane {
            api: Arc::clone(&self.api),
            ctx: self.ctx,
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
}

/// Loaded NVIDIA CUDA `CompiledLane`.
pub struct CudaLane {
    api: Arc<CudaApi>,
    ctx: CUcontext,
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
// `CUcontext` and `ModuleHandle`s are valid for the lifetime of the owning `CudaDevice`.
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
        let slice_rows = if plan.enabled {
            plan.a_band_rows.min(params.m).max(128)
        } else {
            1024.min(params.m)
        };
        TileDispatchConfig {
            slice_rows,
            batch_slices: 4,
            block_threads: 256,
            // All CUDA NoisyGEMM kernels declare static `__shared__` memory only (0 B dynamic).
            shared_mem_bytes: 0,
            a_band_bytes: plan.a_band_persist_bytes,
        }
    }

    fn macro_tile_dims(&self, tile_h: u32, tile_w: u32) -> (u32, u32) {
        if tile_h == 16 && tile_w == 16 {
            if matches!(
                self.gemm_symbol.as_str(),
                "prl_gemm_sm75_dp4a_tile" | "prl_gemm_sm75_tile"
            ) {
                (64, 64)
            } else {
                (64, 128)
            }
        } else {
            (tile_h, tile_w)
        }
    }

    fn build_execution_graph(
        &self,
        spec: &GraphBuildSpec,
    ) -> Result<Box<dyn ExecutionGraph>, HalError> {
        // SAFETY: `self.ctx` is a retained primary `CUcontext` owned by the parent `CudaDevice`
        // which outlives `CudaLane` and its execution graphs.
        let g = unsafe { CudaExecutionGraph::new(Arc::clone(&self.api), self.ctx, *spec)? };
        Ok(Box::new(g))
    }
}
