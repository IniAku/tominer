//! AMD ROCm HIP + `/dev/kfd` Compute HAL backend (Doc 03 §2.3, §5).
//!
//! Zero OpenCL ICD dependencies and zero `HSA_OVERRIDE_GFX_VERSION` user hacks.

pub mod graph;
pub mod kfd_topology;
pub mod loader;
pub mod sys;

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, Mutex};

use tracing::{info, warn};

use crate::bundle::{BundleEntry, BundleRole, VerifiedBundle};
use crate::device::{
    DeviceBuf, EventHandle, FunctionHandle, GpuArch, GpuIdentity, GraphBuildSpec, LaneProfile,
    LaunchDims, MemoryClockSnapshot, ModuleHandle, PciBdf, PearlGeometry, PinnedBuf, StreamHandle,
    StreamPriority, SyncPolicy, TileDispatchConfig, Vendor,
};
use crate::error::HalError;
use crate::hip::graph::{HipChunkedPingPongGraphs, HipExecutionGraph, HipPingPongGraphs};
use crate::hip::kfd_topology::{check_kfd_access, discover_kfd_gpus, KfdGpuNode};
use crate::hip::loader::HipApi;
use crate::hip::sys::{
    hip_check, HipDeviceptr, HipEvent, HipFunction, HipModule, HipStream,
    HIP_DEVICE_ATTRIBUTE_CLOCK_RATE, HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    HIP_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    HIP_ERROR_NOT_READY, HIP_EVENT_BLOCKING_SYNC, HIP_EVENT_DISABLE_TIMING,
    HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_MAPPED, HIP_PROP_R0600_GCN_ARCH_NAME_OFFSET,
    HIP_PROP_R0600_L2_CACHE_SIZE_OFFSET, HIP_PROP_R0600_MIN_SIZE,
    HIP_PROP_R0600_MULTI_PROCESSOR_COUNT_OFFSET, HIP_PROP_R0600_NAME_OFFSET,
    HIP_PROP_R0600_TOTAL_GLOBAL_MEM_OFFSET, HIP_STREAM_NON_BLOCKING, HIP_SUCCESS,
};
use crate::quarantine::{QuarantineOps, VramQuarantineManager};
use crate::router::{resolve_role_entry, select_gemm_route};
use crate::sync::{AdaptiveEventSync, EventBackendOps};
use crate::traits::{
    CompiledLane, ComputeBackend, EventSync, ExecutionGraph, GpuDevice, PingPongGraphs,
    VramQuarantine,
};

/// AMD HIP + `/dev/kfd` compute backend.
pub struct HipBackend {
    api: Arc<HipApi>,
    driver_version: (u32, u32),
    kfd_nodes: Vec<KfdGpuNode>,
}

impl HipBackend {
    /// Checks `/dev/kfd` access, probes KFD sysfs topology, dynamically loads `libamdhip64`,
    /// and initializes the HIP runtime.
    pub fn load() -> Result<Self, HalError> {
        check_kfd_access()?;
        let kfd_nodes = discover_kfd_gpus()?;
        let api = HipApi::load()?;

        // SAFETY: `hipInit(0)` initializes the HIP driver/runtime once per process.
        hip_check(unsafe { (api.hip_init)(0) }, "hipInit")?;

        let mut runtime_ver: c_int = 0;
        // SAFETY: `runtime_ver` is a valid mutable `c_int` out-pointer.
        let _ = unsafe { (api.hip_runtime_get_version)(&mut runtime_ver) };
        let major = (runtime_ver / 10_000_000).max(0) as u32;
        let minor = ((runtime_ver / 100_000) % 100).max(0) as u32;

        Ok(Self {
            api,
            driver_version: (major, minor),
            kfd_nodes,
        })
    }

    /// Returns the parsed KFD sysfs topology nodes discovered at load time.
    pub fn kfd_nodes(&self) -> &[KfdGpuNode] {
        &self.kfd_nodes
    }

    fn hip_device_pci_bdf(&self, ordinal: c_int) -> Result<PciBdf, HalError> {
        let mut buf = [0u8; 32];
        // SAFETY: `buf` is a 32-byte writable buffer; `hipDeviceGetPCIBusId` writes a
        // NUL-terminated PCI BDF string (`dddd:bb:dd.f`).
        hip_check(
            unsafe {
                (self.api.hip_device_get_pci_bus_id)(
                    buf.as_mut_ptr() as *mut c_char,
                    buf.len() as c_int,
                    ordinal,
                )
            },
            "hipDeviceGetPCIBusId",
        )?;
        let cstr = CStr::from_bytes_until_nul(&buf).map_err(|_| {
            HalError::Internal("hipDeviceGetPCIBusId returned non-NUL-terminated string".into())
        })?;
        let s = cstr.to_str().map_err(|e| {
            HalError::Internal(format!("hipDeviceGetPCIBusId invalid UTF-8: {e}"))
        })?;
        PciBdf::parse(s)
    }

    fn hip_device_attr(&self, ordinal: c_int, attr: c_int) -> i32 {
        let mut val: c_int = 0;
        // SAFETY: `val` is a valid mutable `c_int` out-pointer.
        let rc = unsafe { (self.api.hip_device_get_attribute)(&mut val, attr, ordinal) };
        if rc == HIP_SUCCESS {
            val
        } else {
            0
        }
    }

    fn query_hip_device_props(
        &self,
        ordinal: c_int,
    ) -> Option<(String, Option<GpuArch>, u64, u32, u64)> {
        let get_props = self.api.hip_get_device_properties;
        // 8-byte-aligned 4096 B buffer strictly larger than `hipDeviceProp_tR0600` (1472 B).
        let mut words = [0u64; 512];
        const { assert!(512 * 8 >= HIP_PROP_R0600_MIN_SIZE) };
        // SAFETY: `words` is zero-initialized, 8-byte aligned, and oversized (`4096 >= 1472` bytes)
        // for `hipDeviceProp_tR0600`; offsets below match verified LP64/LLP64 struct layout.
        let rc = unsafe { get_props(words.as_mut_ptr().cast::<c_void>(), ordinal) };
        if rc != HIP_SUCCESS {
            return None;
        }

        // SAFETY: `words` spans 4096 initialized bytes; converting `[u64; 512]` to `&[u8; 4096]`
        // preserves alignment and lifetime within this stack frame.
        let bytes = unsafe {
            std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8)
        };

        let parse_cstr_at = |offset: usize, max_len: usize| -> String {
            let slice = &bytes[offset..offset + max_len];
            let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            String::from_utf8_lossy(&slice[..end]).trim().to_string()
        };

        let name = parse_cstr_at(HIP_PROP_R0600_NAME_OFFSET, 256);
        let gcn_arch_raw = parse_cstr_at(HIP_PROP_R0600_GCN_ARCH_NAME_OFFSET, 256);
        let arch = GpuArch::from_gcn_arch_name(&gcn_arch_raw);

        let total_mem_sz = size_of::<usize>();
        let total_vram = if total_mem_sz == 8 {
            u64::from_ne_bytes(
                bytes[HIP_PROP_R0600_TOTAL_GLOBAL_MEM_OFFSET
                    ..HIP_PROP_R0600_TOTAL_GLOBAL_MEM_OFFSET + 8]
                    .try_into()
                    .unwrap_or([0; 8]),
            )
        } else {
            u32::from_ne_bytes(
                bytes[HIP_PROP_R0600_TOTAL_GLOBAL_MEM_OFFSET
                    ..HIP_PROP_R0600_TOTAL_GLOBAL_MEM_OFFSET + 4]
                    .try_into()
                    .unwrap_or([0; 4]),
            ) as u64
        };
        let cu_i32 = i32::from_ne_bytes(
            bytes[HIP_PROP_R0600_MULTI_PROCESSOR_COUNT_OFFSET
                ..HIP_PROP_R0600_MULTI_PROCESSOR_COUNT_OFFSET + 4]
                .try_into()
                .unwrap_or([0; 4]),
        );
        let l2_i32 = i32::from_ne_bytes(
            bytes[HIP_PROP_R0600_L2_CACHE_SIZE_OFFSET..HIP_PROP_R0600_L2_CACHE_SIZE_OFFSET + 4]
                .try_into()
                .unwrap_or([0; 4]),
        );

        Some((name, arch, total_vram, cu_i32.max(0) as u32, l2_i32.max(0) as u64))
    }

    fn query_hip_device_name(&self, ordinal: c_int) -> Option<String> {
        let get_name = self.api.hip_device_get_name?;
        let mut buf = [0u8; 256];
        // SAFETY: `buf` is a writable 256-byte NUL-terminated buffer passed to `hipDeviceGetName`.
        let rc = unsafe { get_name(buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_int, ordinal) };
        if rc != HIP_SUCCESS {
            return None;
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let name = String::from_utf8_lossy(&buf[..end]).trim().to_string();
        if name.is_empty() {
            None
        } else {
            Some(name)
        }
    }
}

impl ComputeBackend for HipBackend {
    fn vendor(&self) -> Vendor {
        Vendor::Amd
    }

    fn driver_version(&self) -> (u32, u32) {
        self.driver_version
    }

    fn enumerate_devices(&self) -> Result<Vec<GpuIdentity>, HalError> {
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid mutable `c_int` out-pointer.
        let rc = unsafe { (self.api.hip_get_device_count)(&mut count) };
        if rc != HIP_SUCCESS || count <= 0 {
            return Ok(Vec::new());
        }

        let kfd_by_bdf: HashMap<PciBdf, &KfdGpuNode> =
            self.kfd_nodes.iter().map(|n| (n.pci_bdf, n)).collect();

        let mut devices = Vec::with_capacity(count as usize);
        for ordinal in 0..count {
            let pci_bdf = self.hip_device_pci_bdf(ordinal)?;
            let l2_cache_bytes =
                self.hip_device_attr(ordinal, HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE).max(0) as u64;

            if let Some(kfd) = kfd_by_bdf.get(&pci_bdf) {
                devices.push(GpuIdentity {
                    vendor: Vendor::Amd,
                    backend_ordinal: ordinal as u32,
                    pci_bdf,
                    uuid: kfd.uuid_string(),
                    name: kfd.display_name(),
                    arch: kfd.arch,
                    arch_tag: kfd.arch_tag.clone(),
                    compute_units: kfd.compute_units,
                    total_vram_bytes: kfd.vram_bytes,
                    l2_cache_bytes,
                    max_l2_persist_bytes: 0,
                    pci_vendor_device: (kfd.pci_vendor_id, kfd.pci_device_id),
                });
            } else {
                // Fallback when KFD sysfs is unavailable (e.g., Windows Adrenalin HIP).
                let props = self.query_hip_device_props(ordinal);
                let (name, arch, total_vram_bytes, cu_count, prop_l2_bytes) =
                    if let Some((prop_name, prop_arch, prop_vram, prop_cu, prop_l2)) = props {
                        let resolved_name = if prop_name.is_empty() {
                            self.query_hip_device_name(ordinal)
                                .unwrap_or_else(|| format!("AMD GPU ({pci_bdf})"))
                        } else {
                            prop_name
                        };
                        let resolved_arch = prop_arch.unwrap_or(GpuArch::AmdGfx {
                            major: 0,
                            minor: 0,
                            stepping: 0,
                        });
                        (
                            resolved_name,
                            resolved_arch,
                            prop_vram,
                            prop_cu,
                            prop_l2,
                        )
                    } else {
                        let cu = self
                            .hip_device_attr(ordinal, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                            .max(0) as u32;
                        // SAFETY: Selecting HIP device to query total VRAM via `hipMemGetInfo`.
                        let _ = unsafe { (self.api.hip_set_device)(ordinal) };
                        let mut free_b: usize = 0;
                        let mut total_b: usize = 0;
                        // SAFETY: `free_b` and `total_b` are valid mutable `usize` out-pointers.
                        let _ = unsafe { (self.api.hip_mem_get_info)(&mut free_b, &mut total_b) };
                        let resolved_name = self
                            .query_hip_device_name(ordinal)
                            .unwrap_or_else(|| format!("AMD GPU ({pci_bdf})"));
                        (
                            resolved_name,
                            GpuArch::AmdGfx {
                                major: 0,
                                minor: 0,
                                stepping: 0,
                            },
                            total_b as u64,
                            cu,
                            0,
                        )
                    };
                let resolved_l2 = if l2_cache_bytes > 0 {
                    l2_cache_bytes
                } else {
                    prop_l2_bytes
                };
                // On Windows (where KFD sysfs is absent), `hipDeviceProp_t::multiProcessorCount`
                // reports WGP (Workgroup Processor) count in WGP mode for RDNA2/3/4 (`gfx10xx`–
                // `gfx12xx`), where each WGP contains 2 logical CUs. Multiply by 2 to match Linux
                // KFD logical CU count.
                let cu_count = normalize_hip_cu_count(arch, cu_count);
                devices.push(GpuIdentity {
                    vendor: Vendor::Amd,
                    backend_ordinal: ordinal as u32,
                    pci_bdf,
                    uuid: format!("amd-hip:{pci_bdf}"),
                    name,
                    arch,
                    arch_tag: arch.arch_tag(),
                    compute_units: cu_count,
                    total_vram_bytes,
                    l2_cache_bytes: resolved_l2,
                    max_l2_persist_bytes: 0,
                    pci_vendor_device: (0x1002, 0),
                });
            }
        }

        devices.sort_by_key(|d| d.pci_bdf);
        Ok(devices)
    }

    fn open_device(&self, id: &GpuIdentity) -> Result<Box<dyn GpuDevice>, HalError> {
        let dev = HipDevice::new(Arc::clone(&self.api), id.clone())?;
        Ok(Box::new(dev))
    }
}

/// Quarantine adapter backed by live HIP allocations and optional `vram_check` HSACO kernels.
struct HipQuarantineOps {
    api: Arc<HipApi>,
    device_ordinal: c_int,
    vram_check_fns: Arc<Mutex<Option<(FunctionHandle, FunctionHandle)>>>,
}

// SAFETY: `FunctionHandle` values represent opaque HIP kernel handles owned by the HIP runtime
// for this device; access is serialized via `Mutex`.
unsafe impl Send for HipQuarantineOps {}
// SAFETY: Shared access is synchronized via `Mutex`.
unsafe impl Sync for HipQuarantineOps {}

impl QuarantineOps for HipQuarantineOps {
    fn mem_info(&self) -> Result<(u64, u64), HalError> {
        // SAFETY: Select owning HIP device before querying memory info.
        hip_check(
            unsafe { (self.api.hip_set_device)(self.device_ordinal) },
            "hipSetDevice",
        )?;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        // SAFETY: `free_b` and `total_b` are valid mutable `usize` out-pointers.
        hip_check(
            unsafe { (self.api.hip_mem_get_info)(&mut free_b, &mut total_b) },
            "hipMemGetInfo",
        )?;
        Ok((free_b as u64, total_b as u64))
    }

    fn alloc_slab(&self, bytes: usize) -> Result<DeviceBuf, HalError> {
        // SAFETY: Select owning HIP device before `hipMalloc`.
        hip_check(
            unsafe { (self.api.hip_set_device)(self.device_ordinal) },
            "hipSetDevice",
        )?;
        let mut ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer; `hipMalloc` allocates `bytes` of device VRAM.
        hip_check(unsafe { (self.api.hip_malloc)(&mut ptr, bytes) }, "hipMalloc")?;
        Ok(DeviceBuf {
            ptr: ptr as usize as u64,
            bytes,
        })
    }

    fn free_slab(&self, buf: DeviceBuf) -> Result<(), HalError> {
        if buf.ptr == 0 {
            return Ok(());
        }
        // SAFETY: `buf.ptr` was allocated by `hipMalloc` in `alloc_slab`.
        hip_check(
            unsafe { (self.api.hip_free)(buf.ptr as usize as *mut c_void) },
            "hipFree",
        )
    }

    fn run_pass(&self, pass_index: u32, slabs: &[DeviceBuf]) -> Result<Vec<u32>, HalError> {
        // SAFETY: Select owning HIP device before running pass.
        hip_check(
            unsafe { (self.api.hip_set_device)(self.device_ordinal) },
            "hipSetDevice",
        )?;

        let fns = *self
            .vram_check_fns
            .lock()
            .map_err(|_| HalError::Internal("vram_check_fns lock poisoned".into()))?;

        let Some((write_handle, verify_handle)) = fns else {
            // If no `vram_check` HSACO module was attached yet, perform a lightweight
            // `hipMemsetD32Async` + `hipDeviceSynchronize` health pass across all slabs.
            let pattern: c_int = match pass_index {
                0 => 0x5555_5555u32 as c_int,
                1 => 0xAAAA_AAAAu32 as c_int,
                2 => 0xA5A5_5A5Au32 as c_int,
                _ => 0x5A5A_A5A5u32 as c_int,
            };
            for slab in slabs {
                let words = slab.bytes / 4;
                // SAFETY: `slab.ptr` is a valid device allocation of `slab.bytes` bytes.
                hip_check(
                    unsafe {
                        (self.api.hip_memset_d32_async)(
                            slab.ptr as usize as HipDeviceptr,
                            pattern,
                            words,
                            ptr::null_mut(),
                        )
                    },
                    "hipMemsetD32Async(vram_check)",
                )?;
            }
            // SAFETY: Flush all pending memset commands on this device.
            hip_check(
                unsafe { (self.api.hip_device_synchronize)() },
                "hipDeviceSynchronize",
            )?;
            return Ok(vec![0u32; slabs.len()]);
        };

        // Full 4-pass cache-bypassing `prl_vram_check_write` + `prl_vram_check_verify` execution.
        let write_fn = write_handle.0 as usize as HipFunction;
        let verify_fn = verify_handle.0 as usize as HipFunction;
        let flags_bytes = slabs.len().max(1) * std::mem::size_of::<u32>();
        let mut flags_dev: *mut c_void = ptr::null_mut();
        // SAFETY: Allocate device array for `bad_block_flags[slabs.len()]`.
        hip_check(
            unsafe { (self.api.hip_malloc)(&mut flags_dev, flags_bytes) },
            "hipMalloc(bad_block_flags)",
        )?;

        let run_res = (|| -> Result<Vec<u32>, HalError> {
            // SAFETY: Zero-initialize `bad_block_flags`.
            hip_check(
                unsafe {
                    (self.api.hip_memset_d32_async)(flags_dev, 0, slabs.len().max(1), ptr::null_mut())
                },
                "hipMemsetD32Async(bad_block_flags)",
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
                hip_check(
                    unsafe {
                        (self.api.hip_module_launch_kernel)(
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
                    "hipModuleLaunchKernel(prl_vram_check_write)",
                )?;
                global_word_base = global_word_base.wrapping_add(n_words);
            }

            // Flush L2/caches between write and verify passes.
            // SAFETY: Device-wide barrier before verify pass.
            hip_check(
                unsafe { (self.api.hip_device_synchronize)() },
                "hipDeviceSynchronize(write)",
            )?;

            global_word_base = 0;
            for (idx, slab) in slabs.iter().enumerate() {
                let mut slab_ptr = slab.ptr;
                let mut n_words = (slab.bytes / 4) as u64;
                let mut pass_idx = pass_index;
                let mut word_base = global_word_base;
                let mut flags_ptr = flags_dev as usize as u64;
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
                hip_check(
                    unsafe {
                        (self.api.hip_module_launch_kernel)(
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
                    "hipModuleLaunchKernel(prl_vram_check_verify)",
                )?;
                global_word_base = global_word_base.wrapping_add(n_words);
            }

            // SAFETY: Wait for all verify kernels to complete before reading flags back.
            hip_check(
                unsafe { (self.api.hip_device_synchronize)() },
                "hipDeviceSynchronize(verify)",
            )?;

            let mut host_flags = vec![0u32; slabs.len()];
            if !host_flags.is_empty() {
                // SAFETY: `host_flags` has exact byte length `slabs.len() * 4 <= flags_bytes`.
                hip_check(
                    unsafe {
                        (self.api.hip_memcpy_dtoh)(
                            host_flags.as_mut_ptr().cast(),
                            flags_dev,
                            host_flags.len() * std::mem::size_of::<u32>(),
                        )
                    },
                    "hipMemcpyDtoH(bad_block_flags)",
                )?;
            }
            Ok(host_flags)
        })();

        // SAFETY: Always free temporary `flags_dev` buffer.
        unsafe {
            let _ = (self.api.hip_free)(flags_dev);
        }
        run_res
    }
}

/// Active AMD HIP GPU device handle.
pub struct HipDevice {
    api: Arc<HipApi>,
    identity: GpuIdentity,
    ordinal: c_int,
    least_stream_prio: c_int,
    greatest_stream_prio: c_int,
    vram_check_fns: Arc<Mutex<Option<(FunctionHandle, FunctionHandle)>>>,
    quarantine: VramQuarantineManager<HipQuarantineOps>,
    loaded_modules: Mutex<Vec<ModuleHandle>>,
}

impl HipDevice {
    fn new(api: Arc<HipApi>, identity: GpuIdentity) -> Result<Self, HalError> {
        let ordinal = identity.backend_ordinal as c_int;
        // SAFETY: Bind this thread to `ordinal` before querying stream priority range.
        hip_check(unsafe { (api.hip_set_device)(ordinal) }, "hipSetDevice")?;

        let mut least: c_int = 0;
        let mut greatest: c_int = 0;
        // SAFETY: `least` and `greatest` are valid mutable `c_int` out-pointers.
        let _ = unsafe { (api.hip_device_get_stream_priority_range)(&mut least, &mut greatest) };

        let vram_check_fns = Arc::new(Mutex::new(None));
        let quarantine_ops = HipQuarantineOps {
            api: Arc::clone(&api),
            device_ordinal: ordinal,
            vram_check_fns: Arc::clone(&vram_check_fns),
        };
        let quarantine = VramQuarantineManager::new(quarantine_ops, identity.pci_bdf.to_string());

        Ok(Self {
            api,
            identity,
            ordinal,
            least_stream_prio: least,
            greatest_stream_prio: greatest,
            vram_check_fns,
            quarantine,
            loaded_modules: Mutex::new(Vec::new()),
        })
    }

    /// Creates a calibrated `AdaptiveEventSync` bound to a new HIP event on this device.
    pub fn create_event_sync(
        &self,
        policy: SyncPolicy,
    ) -> Result<AdaptiveEventSync<HipEventOps>, HalError> {
        let blocking = matches!(policy, SyncPolicy::Blocking);
        let event = self.create_event(blocking)?;
        Ok(AdaptiveEventSync::new(
            HipEventOps {
                api: Arc::clone(&self.api),
                ordinal: self.ordinal,
                event,
            },
            policy,
        ))
    }

    /// Allocates a 2-slot double-buffered ping-pong HIP Graph manager bound to this device.
    pub fn create_ping_pong_graphs(&self) -> Result<HipPingPongGraphs, HalError> {
        HipPingPongGraphs::new(Arc::clone(&self.api), self.ordinal)
    }

    fn load_module_tracked(&self, code_obj: &[u8]) -> Result<ModuleHandle, HalError> {
        let m = self.load_module_bytes(code_obj)?;
        if let Ok(mut g) = self.loaded_modules.lock() {
            g.push(m);
        }
        Ok(m)
    }

    fn unload_tracked_module(&self, module: ModuleHandle) {
        if let Ok(mut g) = self.loaded_modules.lock() {
            if let Some(pos) = g.iter().rposition(|&m| m == module) {
                g.remove(pos);
            }
        }
        let _ = self.unload_module(module);
    }
}

impl Drop for HipDevice {
    fn drop(&mut self) {
        self.quarantine.release_all();
        // SAFETY: Select owning HIP device and synchronize before unloading tracked modules.
        unsafe {
            let _ = (self.api.hip_set_device)(self.ordinal);
            let _ = (self.api.hip_device_synchronize)();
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

/// `EventBackendOps` adapter wrapping a HIP `hipEvent_t` for `AdaptiveEventSync`.
pub struct HipEventOps {
    api: Arc<HipApi>,
    ordinal: c_int,
    event: EventHandle,
}

impl Drop for HipEventOps {
    fn drop(&mut self) {
        if self.event.0 != 0 {
            // SAFETY: `self.event` is a valid `hipEvent_t` owned exclusively by `HipEventOps`.
            unsafe {
                let _ = (self.api.hip_set_device)(self.ordinal);
                let _ = (self.api.hip_event_destroy)(self.event.0 as usize as HipEvent);
            }
        }
    }
}

impl EventBackendOps for HipEventOps {
    fn record_event(&self, stream: StreamHandle) -> Result<(), HalError> {
        // SAFETY: `self.event` and `stream` are valid HIP handles for this device.
        hip_check(
            unsafe {
                (self.api.hip_event_record)(
                    self.event.0 as usize as HipEvent,
                    stream.0 as usize as HipStream,
                )
            },
            "hipEventRecord",
        )
    }

    fn query_event(&self) -> Result<bool, HalError> {
        // SAFETY: `self.event` is a valid `hipEvent_t`.
        let rc = unsafe { (self.api.hip_event_query)(self.event.0 as usize as HipEvent) };
        if rc == HIP_SUCCESS {
            Ok(true)
        } else if rc == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            hip_check(rc, "hipEventQuery")?;
            Ok(false)
        }
    }

    fn sync_event_blocking(&self) -> Result<(), HalError> {
        // SAFETY: `self.event` is a valid `hipEvent_t`.
        hip_check(
            unsafe { (self.api.hip_event_synchronize)(self.event.0 as usize as HipEvent) },
            "hipEventSynchronize",
        )
    }
}

impl GpuDevice for HipDevice {
    fn identity(&self) -> &GpuIdentity {
        &self.identity
    }

    fn make_current(&self) -> Result<(), HalError> {
        // SAFETY: Selecting this device's ordinal on the calling thread.
        hip_check(
            unsafe { (self.api.hip_set_device)(self.ordinal) },
            "hipSetDevice",
        )
    }

    fn free_and_total_vram(&self) -> Result<(u64, u64), HalError> {
        self.make_current()?;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        // SAFETY: `free_b` and `total_b` are valid mutable `usize` out-pointers.
        hip_check(
            unsafe { (self.api.hip_mem_get_info)(&mut free_b, &mut total_b) },
            "hipMemGetInfo",
        )?;
        Ok((free_b as u64, total_b as u64))
    }

    fn alloc_device(&self, bytes: usize, _align: usize) -> Result<DeviceBuf, HalError> {
        self.make_current()?;
        let alloc_bytes = bytes.max(1);
        let mut ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer; `hipMalloc` allocates `alloc_bytes` in VRAM.
        hip_check(
            unsafe { (self.api.hip_malloc)(&mut ptr, alloc_bytes) },
            "hipMalloc",
        )?;
        Ok(DeviceBuf {
            ptr: ptr as usize as u64,
            bytes: alloc_bytes,
        })
    }

    fn free_device(&self, buf: DeviceBuf) -> Result<(), HalError> {
        if buf.ptr == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `buf.ptr` was allocated by `hipMalloc` on this device.
        hip_check(
            unsafe { (self.api.hip_free)(buf.ptr as usize as *mut c_void) },
            "hipFree",
        )
    }

    fn alloc_pinned_mapped(&self, bytes: usize) -> Result<PinnedBuf, HalError> {
        self.make_current()?;
        let alloc_bytes = bytes.max(1);
        let mut host_ptr: *mut c_void = ptr::null_mut();
        let flags = HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT;
        // SAFETY: `host_ptr` is a valid out-pointer for coherent mapped host memory.
        hip_check(
            unsafe { (self.api.hip_host_malloc)(&mut host_ptr, alloc_bytes, flags) },
            "hipHostMalloc",
        )?;

        let mut dev_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `host_ptr` was allocated with `HIP_HOST_MALLOC_MAPPED`.
        if let Err(e) = hip_check(
            unsafe { (self.api.hip_host_get_device_pointer)(&mut dev_ptr, host_ptr, 0) },
            "hipHostGetDevicePointer",
        ) {
            // SAFETY: Free `host_ptr` on error to prevent leak.
            unsafe {
                let _ = (self.api.hip_host_free)(host_ptr);
            }
            return Err(e);
        }

        Ok(PinnedBuf {
            host_ptr: host_ptr as *mut u8,
            device_ptr: dev_ptr as usize as u64,
            bytes: alloc_bytes,
        })
    }

    fn free_pinned_mapped(&self, buf: PinnedBuf) -> Result<(), HalError> {
        if buf.host_ptr.is_null() {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `buf.host_ptr` was allocated via `hipHostMalloc`.
        hip_check(
            unsafe { (self.api.hip_host_free)(buf.host_ptr as *mut c_void) },
            "hipHostFree",
        )
    }

    fn memcpy_htod(&self, dst: DeviceBuf, src: &[u8]) -> Result<(), HalError> {
        if src.len() > dst.bytes {
            return Err(HalError::InvalidArg(format!(
                "memcpy_htod overflow: {} > {}",
                src.len(),
                dst.bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `dst.ptr` has capacity >= `src.len()` and `src.as_ptr()` is valid for `src.len()`.
        hip_check(
            unsafe {
                (self.api.hip_memcpy_htod)(
                    dst.ptr as usize as HipDeviceptr,
                    src.as_ptr().cast(),
                    src.len(),
                )
            },
            "hipMemcpyHtoD",
        )
    }

    fn memcpy_dtoh(&self, dst: &mut [u8], src: DeviceBuf) -> Result<(), HalError> {
        if dst.len() > src.bytes {
            return Err(HalError::InvalidArg(format!(
                "memcpy_dtoh overflow: {} > {}",
                dst.len(),
                src.bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `dst.as_mut_ptr()` is writable for `dst.len()` and `src.ptr` has >= `dst.len()`.
        hip_check(
            unsafe {
                (self.api.hip_memcpy_dtoh)(
                    dst.as_mut_ptr().cast(),
                    src.ptr as usize as HipDeviceptr,
                    dst.len(),
                )
            },
            "hipMemcpyDtoH",
        )
    }

    fn memcpy_htod_async(
        &self,
        dst: DeviceBuf,
        src: &[u8],
        stream: StreamHandle,
    ) -> Result<(), HalError> {
        if src.len() > dst.bytes {
            return Err(HalError::InvalidArg(format!(
                "memcpy_htod_async overflow: {} > {}",
                src.len(),
                dst.bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `dst.ptr`, `src.as_ptr()`, and `stream` are valid for the copy length.
        hip_check(
            unsafe {
                (self.api.hip_memcpy_htod_async)(
                    dst.ptr as usize as HipDeviceptr,
                    src.as_ptr().cast(),
                    src.len(),
                    stream.0 as usize as HipStream,
                )
            },
            "hipMemcpyHtoDAsync",
        )
    }

    fn memcpy_dtoh_async(
        &self,
        dst: &mut [u8],
        src: DeviceBuf,
        stream: StreamHandle,
    ) -> Result<(), HalError> {
        if dst.len() > src.bytes {
            return Err(HalError::InvalidArg(format!(
                "memcpy_dtoh_async overflow: {} > {}",
                dst.len(),
                src.bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `dst.as_mut_ptr()`, `src.ptr`, and `stream` are valid for the copy length.
        hip_check(
            unsafe {
                (self.api.hip_memcpy_dtoh_async)(
                    dst.as_mut_ptr().cast(),
                    src.ptr as usize as HipDeviceptr,
                    dst.len(),
                    stream.0 as usize as HipStream,
                )
            },
            "hipMemcpyDtoHAsync",
        )
    }

    fn memset_d32_async(
        &self,
        dst: DeviceBuf,
        value: u32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<(), HalError> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| HalError::InvalidArg("memset_d32_async count overflow".into()))?;
        if byte_len > dst.bytes {
            return Err(HalError::InvalidArg(format!(
                "memset_d32_async overflow: {byte_len} > {}",
                dst.bytes
            )));
        }
        if count == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `dst.ptr` has at least `count * 4` bytes and `stream` is valid.
        hip_check(
            unsafe {
                (self.api.hip_memset_d32_async)(
                    dst.ptr as usize as HipDeviceptr,
                    value as c_int,
                    count,
                    stream.0 as usize as HipStream,
                )
            },
            "hipMemsetD32Async",
        )
    }

    fn load_module_bytes(&self, code_obj: &[u8]) -> Result<ModuleHandle, HalError> {
        if code_obj.is_empty() {
            return Err(HalError::InvalidArg("empty HSACO code object".into()));
        }
        self.make_current()?;
        let mut module: HipModule = ptr::null_mut();
        // SAFETY: `code_obj` is a verified HSACO ELF image in memory; `hipModuleLoadData` copies
        // the image internally and returns an opaque `hipModule_t`.
        hip_check(
            unsafe { (self.api.hip_module_load_data)(&mut module, code_obj.as_ptr().cast()) },
            "hipModuleLoadData",
        )?;
        Ok(ModuleHandle(module as usize as u64))
    }

    fn unload_module(&self, module: ModuleHandle) -> Result<(), HalError> {
        if module.0 == 0 {
            return Ok(());
        }
        self.make_current()?;
        if let Ok(mut g) = self.loaded_modules.lock() {
            g.retain(|&m| m != module);
        }
        // SAFETY: `module` is a valid `hipModule_t` returned by `hipModuleLoadData`.
        hip_check(
            unsafe { (self.api.hip_module_unload)(module.0 as usize as HipModule) },
            "hipModuleUnload",
        )
    }

    fn get_function(&self, module: ModuleHandle, name: &str) -> Result<FunctionHandle, HalError> {
        let c_name = CString::new(name)
            .map_err(|_| HalError::InvalidArg(format!("kernel symbol '{name}' contains NUL")))?;
        self.make_current()?;
        let mut func: HipFunction = ptr::null_mut();
        // SAFETY: `module` is a valid `hipModule_t` and `c_name` is a NUL-terminated C string.
        hip_check(
            unsafe {
                (self.api.hip_module_get_function)(
                    &mut func,
                    module.0 as usize as HipModule,
                    c_name.as_ptr(),
                )
            },
            &format!("hipModuleGetFunction({name})"),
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
        // SAFETY: Caller upholds `launch_kernel` contract that `func` is a valid `hipFunction_t`
        // and `kernel_params` points to arguments matching the kernel's exact ABI signature.
        hip_check(
            unsafe {
                (self.api.hip_module_launch_kernel)(
                    func.0 as usize as HipFunction,
                    dims.grid[0],
                    dims.grid[1],
                    dims.grid[2],
                    dims.block[0],
                    dims.block[1],
                    dims.block[2],
                    shared_mem_bytes,
                    stream.0 as usize as HipStream,
                    params_ptr,
                    ptr::null_mut(),
                )
            },
            "hipModuleLaunchKernel",
        )
    }

    fn create_stream(&self, priority: StreamPriority) -> Result<StreamHandle, HalError> {
        self.make_current()?;
        let prio = match priority {
            StreamPriority::High => self.greatest_stream_prio,
            StreamPriority::Low => self.least_stream_prio,
        };
        let mut stream: HipStream = ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer; `prio` is within the device priority range.
        hip_check(
            unsafe {
                (self.api.hip_stream_create_with_priority)(
                    &mut stream,
                    HIP_STREAM_NON_BLOCKING,
                    prio,
                )
            },
            "hipStreamCreateWithPriority",
        )?;
        Ok(StreamHandle(stream as usize as u64))
    }

    fn destroy_stream(&self, stream: StreamHandle) -> Result<(), HalError> {
        if stream.0 == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `stream` is a valid `hipStream_t` created by `create_stream`.
        hip_check(
            unsafe { (self.api.hip_stream_destroy)(stream.0 as usize as HipStream) },
            "hipStreamDestroy",
        )
    }

    fn stream_synchronize(&self, stream: StreamHandle) -> Result<(), HalError> {
        self.make_current()?;
        // SAFETY: `stream` is a valid `hipStream_t` (or 0 for default stream).
        hip_check(
            unsafe { (self.api.hip_stream_synchronize)(stream.0 as usize as HipStream) },
            "hipStreamSynchronize",
        )
    }

    fn stream_wait_event(&self, stream: StreamHandle, event: EventHandle) -> Result<(), HalError> {
        self.make_current()?;
        // SAFETY: `stream` and `event` are valid HIP handles on this device.
        hip_check(
            unsafe {
                (self.api.hip_stream_wait_event)(
                    stream.0 as usize as HipStream,
                    event.0 as usize as HipEvent,
                    0,
                )
            },
            "hipStreamWaitEvent",
        )
    }

    fn device_synchronize(&self) -> Result<(), HalError> {
        self.make_current()?;
        // SAFETY: Synchronizes all streams on the current HIP device.
        hip_check(
            unsafe { (self.api.hip_device_synchronize)() },
            "hipDeviceSynchronize",
        )
    }

    fn create_event(&self, blocking: bool) -> Result<EventHandle, HalError> {
        self.make_current()?;
        let flags = if blocking {
            HIP_EVENT_BLOCKING_SYNC | HIP_EVENT_DISABLE_TIMING
        } else {
            HIP_EVENT_DISABLE_TIMING
        };
        let mut event: HipEvent = ptr::null_mut();
        // SAFETY: `event` is a valid out-pointer.
        hip_check(
            unsafe { (self.api.hip_event_create_with_flags)(&mut event, flags) },
            "hipEventCreateWithFlags",
        )?;
        Ok(EventHandle(event as usize as u64))
    }

    fn destroy_event(&self, event: EventHandle) -> Result<(), HalError> {
        if event.0 == 0 {
            return Ok(());
        }
        self.make_current()?;
        // SAFETY: `event` is a valid `hipEvent_t` created by `create_event`.
        hip_check(
            unsafe { (self.api.hip_event_destroy)(event.0 as usize as HipEvent) },
            "hipEventDestroy",
        )
    }

    fn event_record(&self, event: EventHandle, stream: StreamHandle) -> Result<(), HalError> {
        self.make_current()?;
        // SAFETY: `event` and `stream` are valid HIP handles on this device.
        hip_check(
            unsafe {
                (self.api.hip_event_record)(
                    event.0 as usize as HipEvent,
                    stream.0 as usize as HipStream,
                )
            },
            "hipEventRecord",
        )
    }

    fn event_query(&self, event: EventHandle) -> Result<bool, HalError> {
        self.make_current()?;
        // SAFETY: `event` is a valid `hipEvent_t`.
        let rc = unsafe { (self.api.hip_event_query)(event.0 as usize as HipEvent) };
        if rc == HIP_SUCCESS {
            Ok(true)
        } else if rc == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            hip_check(rc, "hipEventQuery")?;
            Ok(false)
        }
    }

    fn event_synchronize(&self, event: EventHandle) -> Result<(), HalError> {
        self.make_current()?;
        // SAFETY: `event` is a valid `hipEvent_t`.
        hip_check(
            unsafe { (self.api.hip_event_synchronize)(event.0 as usize as HipEvent) },
            "hipEventSynchronize",
        )
    }

    fn configure_l2_persistence(
        &self,
        _stream: StreamHandle,
        _base_ptr: u64,
        _bytes: usize,
        _hit_ratio: f32,
    ) -> Result<usize, HalError> {
        // AMD Infinity Cache persistence is controlled via outer-M tiling; no driver L2 pin API.
        Ok(0)
    }

    fn reset_l2_persistence(&self, _stream: StreamHandle) -> Result<(), HalError> {
        Ok(())
    }

    fn probe_loaded_clocks(&self, _stream: StreamHandle) -> Result<MemoryClockSnapshot, HalError> {
        self.make_current()?;
        let mut core_khz: c_int = 0;
        let mut mem_khz: c_int = 0;
        // SAFETY: `core_khz` and `mem_khz` are valid mutable `c_int` out-pointers.
        unsafe {
            let _ = (self.api.hip_device_get_attribute)(
                &mut core_khz,
                HIP_DEVICE_ATTRIBUTE_CLOCK_RATE,
                self.ordinal,
            );
            let _ = (self.api.hip_device_get_attribute)(
                &mut mem_khz,
                HIP_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
                self.ordinal,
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
        let route = select_gemm_route(&self.identity, clock, override_profile)?;

        // Deterministic 3-step RDNA2 cascade (Doc 03 §5.3):
        // Step 1: Try exact-SKU HSACO via `hipModuleLoadData`.
        // Step 2: If exact-SKU is missing or `hipModuleLoadData` rejects it, fall back cleanly
        //         to `amd-gfx10-3-generic-gemm-dot4-v1` (zero `HSA_OVERRIDE_GFX_VERSION` needed).
        let (artifact_id, gemm_symbol, gemm_mod, profile, extended_selftest) =
            if let Some((entry, bytes)) = bundle.find_by_id(&route.artifact_id) {
                let verified = bundle.payload_for(entry)?;
                debug_assert_eq!(verified.len(), bytes.len());
                match self.load_module_tracked(verified) {
                    Ok(m) => (
                        entry.artifact_id.clone(),
                        resolve_primary_hip_gemm_symbol(entry),
                        m,
                        route.profile,
                        route.requires_extended_selftest,
                    ),
                    Err(exact_err) => {
                        if let Some(fb_id) = &route.fallback_artifact_id {
                            warn!(
                                pci = %self.identity.pci_bdf,
                                arch = %self.identity.arch_tag,
                                exact = %route.artifact_id,
                                fallback = %fb_id,
                                error = %exact_err,
                                "Exact-SKU HSACO load failed; falling back to generic RDNA2 ISA"
                            );
                            let (fb_entry, _) = bundle.find_by_id(fb_id).ok_or_else(|| {
                                HalError::UnsupportedArch(format!(
                                    "exact HSACO '{}' failed ({exact_err}) and fallback '{fb_id}' missing",
                                    route.artifact_id
                                ))
                            })?;
                            let fb_bytes = bundle.payload_for(fb_entry)?;
                            let m = self.load_module_tracked(fb_bytes)?;
                            info!(
                                "GPU {} ({}, {}): loaded {} via HIP generic ISA fallback — no HSA_OVERRIDE_GFX_VERSION needed",
                                self.identity.backend_ordinal,
                                self.identity.pci_bdf,
                                self.identity.arch_tag,
                                fb_entry.artifact_id
                            );
                            (
                                fb_entry.artifact_id.clone(),
                                resolve_primary_hip_gemm_symbol(fb_entry),
                                m,
                                LaneProfile::GenericIsaFallback,
                                true,
                            )
                        } else {
                            return Err(exact_err);
                        }
                    }
                }
            } else if let Some(fb_id) = &route.fallback_artifact_id {
                let (fb_entry, _) = bundle.find_by_id(fb_id).ok_or_else(|| {
                    HalError::UnsupportedArch(format!(
                        "neither '{}' nor fallback '{fb_id}' present in .prlkb bundle",
                        route.artifact_id
                    ))
                })?;
                let fb_bytes = bundle.payload_for(fb_entry)?;
                let m = self.load_module_tracked(fb_bytes)?;
                info!(
                    "GPU {} ({}, {}): loaded {} — no HSA_OVERRIDE_GFX_VERSION needed",
                    self.identity.backend_ordinal,
                    self.identity.pci_bdf,
                    self.identity.arch_tag,
                    fb_entry.artifact_id
                );
                (
                    fb_entry.artifact_id.clone(),
                    resolve_primary_hip_gemm_symbol(fb_entry),
                    m,
                    LaneProfile::GenericIsaFallback,
                    true,
                )
            } else {
                return Err(HalError::UnsupportedArch(format!(
                    "artifact '{}' not found in .prlkb bundle",
                    route.artifact_id
                )));
            };

        let jobprep_mod =
            if let Some((e, _, _)) = resolve_role_entry(bundle, &self.identity, BundleRole::Jobprep)
            {
                let payload = bundle.payload_for(e)?;
                self.load_module_tracked(payload)?
            } else {
                gemm_mod
            };

        let challenge_mod = if let Some((e, _, _)) =
            resolve_role_entry(bundle, &self.identity, BundleRole::Challenge)
        {
            let payload = bundle.payload_for(e)?;
            self.load_module_tracked(payload)?
        } else {
            gemm_mod
        };

        if let Err(e) = self.attach_vram_check_bundle(bundle) {
            warn!(
                pci = %self.identity.pci_bdf,
                arch = %self.identity.arch_tag,
                error = %e,
                "Failed to attach HIP vram_check module during load_lane"
            );
        }

        let is_rdna2 = matches!(
            self.identity.arch,
            GpuArch::AmdGfx {
                major: 10,
                minor: 3,
                ..
            }
        );
        let supports_basis_gather = is_rdna2
            && self
                .get_function(gemm_mod, HIP_SYMBOL_RDNA2_BASIS_SLICE)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_BASIS_B)
                .is_ok();
        let supports_rdna2_strided_8x16 = is_rdna2
            && self
                .get_function(gemm_mod, HIP_SYMBOL_RDNA2_BASIS_STRIDED_8X16)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_BASIS_B_RM)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_SEEDS_PACK_A_RM)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_PAIRS)
                .is_ok()
            && self
                .get_function(jobprep_mod, "prl_jobprep_const_leaf_cvs")
                .is_ok();
        let supports_rdna3_wmma_packed = matches!(
            self.identity.arch,
            GpuArch::AmdGfx { major: 11, .. }
        ) && self
            .get_function(gemm_mod, HIP_SYMBOL_RDNA3_WMMA_STRIDED_8X16)
            .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_PACK_B_RDNA3_K16)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_PACK_A_RDNA3_K16)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_PAIRS)
                .is_ok();
        let supports_rdna3_wmma_basis = matches!(
            self.identity.arch,
            GpuArch::AmdGfx { major: 11, .. }
        ) && self
            .get_function(gemm_mod, HIP_SYMBOL_RDNA3_WMMA_BASIS_STRIDED_8X16)
            .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_BASIS_B_RDNA3_RM)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_SEEDS_PACK_A_RDNA3_RM)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_PAIRS)
                .is_ok()
            && self
                .get_function(jobprep_mod, "prl_jobprep_const_leaf_cvs")
                .is_ok();
        let supports_rdna4_wmma_packed = matches!(
            self.identity.arch,
            GpuArch::AmdGfx { major: 12, .. }
        ) && self
            .get_function(gemm_mod, HIP_SYMBOL_RDNA4_WMMA_W64_STRIDED_8X16)
            .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_PACK_B_RDNA4_K64)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_PACK_A_RDNA4_K64)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_PAIRS)
                .is_ok();
        let supports_rdna4_wmma_basis = matches!(
            self.identity.arch,
            GpuArch::AmdGfx { major: 12, .. }
        ) && self
            .get_function(gemm_mod, HIP_SYMBOL_RDNA4_WMMA_W64_BASIS_STRIDED_8X16)
            .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_BASIS_B_RDNA4_RM)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_SEEDS_PACK_A_RDNA4_RM)
                .is_ok()
            && self
                .get_function(jobprep_mod, HIP_SYMBOL_GEN_PAIRS)
                .is_ok()
            && self
                .get_function(jobprep_mod, "prl_jobprep_const_leaf_cvs")
                .is_ok();

        Ok(Box::new(HipLane {
            api: Arc::clone(&self.api),
            ordinal: self.ordinal,
            arch: self.identity.arch,
            artifact_id,
            gemm_symbol,
            profile,
            requires_extended_selftest: extended_selftest,
            supports_basis_gather,
            supports_rdna2_strided_8x16,
            supports_rdna3_wmma_packed,
            supports_rdna3_wmma_basis,
            supports_rdna4_wmma_packed,
            supports_rdna4_wmma_basis,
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
                .map_err(|_| HalError::Internal("hip vram_check_fns lock poisoned".into()))?;
            if guard.is_some() {
                return Ok(());
            }
        }
        let Some((entry, _, _)) = resolve_role_entry(bundle, &self.identity, BundleRole::VramCheck)
        else {
            warn!(
                pci = %self.identity.pci_bdf,
                arch = %self.identity.arch_tag,
                "No BundleRole::VramCheck artifact found in .prlkb for AMD GPU"
            );
            return Ok(());
        };
        let payload = bundle.payload_for(entry)?;
        let vc_mod = self.load_module_tracked(payload)?;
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
            .map_err(|_| HalError::Internal("hip vram_check_fns lock poisoned".into()))?;
        *guard = Some((w, v));
        Ok(())
    }

    fn create_event_sync(&self, policy: SyncPolicy) -> Result<Box<dyn EventSync>, HalError> {
        Ok(Box::new(HipDevice::create_event_sync(self, policy)?))
    }

    fn create_ping_pong_graphs(
        &self,
        num_chunks: usize,
    ) -> Result<Option<Box<dyn PingPongGraphs>>, HalError> {
        if !self.api.supports_graphs() {
            return Ok(None);
        }
        let pool = HipChunkedPingPongGraphs::new(
            Arc::clone(&self.api),
            self.ordinal,
            num_chunks.max(1),
        )?;
        Ok(Some(Box::new(pool)))
    }
}

/// Canonical HIP kernel symbol names exported by `jobprep.hip`, `gemm_rdna2_dot4.hip`,
/// and `gemm_rdna34_wmma.hip`.
pub const HIP_SYMBOL_RDNA2_DENSE_SLICE: &str = "prl_gemm_rdna2_dot4_slice";
pub const HIP_SYMBOL_RDNA2_BASIS_SLICE: &str = "prl_gemm_rdna2_dot4_basis_slice";
pub const HIP_SYMBOL_RDNA2_BASIS_STRIDED_8X16: &str = "prl_gemm_rdna2_dot4_basis_strided_8x16";
pub const HIP_SYMBOL_RDNA34_WMMA_SLICE: &str = "prl_gemm_rdna34_wmma_slice";
pub const HIP_SYMBOL_RDNA3_WMMA_STRIDED_8X16: &str = "prl_gemm_rdna3_wmma_strided_8x16";
pub const HIP_SYMBOL_RDNA3_WMMA_BASIS_STRIDED_8X16: &str = "prl_gemm_rdna3_wmma_basis_strided_8x16";
pub const HIP_SYMBOL_RDNA4_LEAN_SLICE: &str = "prl_gemm_rdna4_wmma_lean_slice";
pub const HIP_SYMBOL_RDNA4_WAVE64_SLICE: &str = "prl_gemm_rdna4_wmma_wave64_slice";
pub const HIP_SYMBOL_RDNA4_WMMA_W64_STRIDED_8X16: &str = "prl_gemm_rdna4_wmma_w64_strided_8x16";
pub const HIP_SYMBOL_RDNA4_WMMA_W64_BASIS_STRIDED_8X16: &str =
    "prl_gemm_rdna4_wmma_w64_basis_strided_8x16";
pub const HIP_SYMBOL_GEN_BASIS_B: &str = "prl_hip_gen_basis_b";
pub const HIP_SYMBOL_GEN_BASIS_B_RM: &str = "prl_hip_gen_basis_b_rm";
pub const HIP_SYMBOL_GEN_BASIS_B_RDNA3_RM: &str = "prl_hip_gen_basis_b_rdna3_rm";
pub const HIP_SYMBOL_GEN_BASIS_B_RDNA4_RM: &str = "prl_hip_gen_basis_b_rdna4_rm";
pub const HIP_SYMBOL_GEN_PAIRS: &str = "prl_hip_gen_pairs";
pub const HIP_SYMBOL_SEEDS_PACK_A: &str = "prl_hip_seeds_pack_a";
pub const HIP_SYMBOL_SEEDS_PACK_A_RM: &str = "prl_hip_seeds_pack_a_rm";
pub const HIP_SYMBOL_SEEDS_PACK_A_RDNA3_RM: &str = "prl_hip_seeds_pack_a_rdna3_rm";
pub const HIP_SYMBOL_SEEDS_PACK_A_RDNA4_RM: &str = "prl_hip_seeds_pack_a_rdna4_rm";
pub const HIP_SYMBOL_PACK_B_KMAJOR: &str = "prl_hip_pack_b_kmajor";
pub const HIP_SYMBOL_PACK_B_RDNA3_K16: &str = "prl_hip_pack_b_rdna3_k16";
pub const HIP_SYMBOL_GEN_PACK_A_RDNA3_K16: &str = "prl_hip_gen_pack_a_rdna3_k16";
pub const HIP_SYMBOL_GEN_PACK_B_RDNA3_K16: &str = "prl_hip_gen_pack_b_rdna3_k16";
pub const HIP_SYMBOL_PACK_B_RDNA4_K64: &str = "prl_hip_pack_b_rdna4_k64";
pub const HIP_SYMBOL_GEN_PACK_A_RDNA4_K64: &str = "prl_hip_gen_pack_a_rdna4_k64";
pub const HIP_SYMBOL_GEN_PACK_B_RDNA4_K64: &str = "prl_hip_gen_pack_b_rdna4_k64";

/// Selects the primary 19-arg dense NoisyGEMM entry point from a verified `.prlkb` entry,
/// ensuring multi-symbol HSACOs (basis-gather / RDNA4 variants) never displace the 19-arg ABI.
fn resolve_primary_hip_gemm_symbol(entry: &BundleEntry) -> String {
    for preferred in [HIP_SYMBOL_RDNA2_DENSE_SLICE, HIP_SYMBOL_RDNA34_WMMA_SLICE] {
        if entry.symbols.iter().any(|s| s == preferred) {
            return preferred.to_string();
        }
    }
    entry.primary_gemm_symbol(HIP_SYMBOL_RDNA2_DENSE_SLICE)
}

/// RDNA4 (`gfx1200`/`gfx1201`) WMMA kernel dispatch variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HipRdna4Variant {
    /// Default Wave32 `128x256` (`128x192` for `16x12`), `256` threads/WG, `36 KiB` LDS.
    Standard,
    /// Variant A: Wave32 `64x128`, `128` threads/WG, lean `<= 4 KiB` LDS, K-major pre-packed `B`.
    Lean,
    /// Variant B: Wave64 `128x256` (`128x192` for `16x12`), `512` threads/WG, `54 KiB` LDS, GFX12 split barriers.
    Wave64,
}

impl HipRdna4Variant {
    pub const fn symbol_name(self) -> &'static str {
        match self {
            Self::Standard => HIP_SYMBOL_RDNA34_WMMA_SLICE,
            Self::Lean => HIP_SYMBOL_RDNA4_LEAN_SLICE,
            Self::Wave64 => HIP_SYMBOL_RDNA4_WAVE64_SLICE,
        }
    }

    pub const fn block_threads(self) -> u32 {
        match self {
            Self::Standard => 256,
            Self::Lean => 128,
            Self::Wave64 => 512,
        }
    }

    pub const fn macro_tile_dims(self, tile_h: u32, tile_w: u32) -> (u32, u32) {
        match self {
            Self::Standard | Self::Wave64 => match (tile_h, tile_w) {
                (16, 16) | (8, 16) | (8, 32) => (128, 256),
                (16, 12) => (128, 192),
                _ => (tile_h, tile_w),
            },
            Self::Lean => match (tile_h, tile_w) {
                (16, 16) | (8, 16) | (8, 32) => (64, 128),
                _ => (tile_h, tile_w),
            },
        }
    }
}

/// Argument bundle for launching `prl_gemm_rdna2_dot4_basis_slice` (21-arg rank-128 basis-gather).
#[derive(Debug, Clone, Copy)]
pub struct HipBasisSliceArgs {
    /// Device pointer to rank-128 `U_A` (`search_m * 128`), or dense `noise_a` (`search_m * k`) when `pairs_a == 0`.
    pub basis_a_ptr: u64,
    /// Device pointer to `k` packed `uint16_t` pairs for A, or `0` to stream dense `noise_a`.
    pub pairs_a_ptr: u64,
    /// Device pointer to rank-128 `U_B` (`n * 128`).
    pub basis_b_ptr: u64,
    /// Device pointer to `k` packed `uint16_t` pairs for B.
    pub pairs_b_ptr: u64,
    pub a_noise_seed_ptr: u64,
    pub bound_le_ptr: u64,
    pub search_m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u32,
    pub tile_h: u32,
    pub tile_w: u32,
    pub row_start: u32,
    pub row_count: u32,
    pub nonce: u64,
    pub job_gen: u64,
    pub cancel_epoch_ptr: u64,
    pub expected_epoch: u32,
    pub hit_ring_ptr: u64,
    pub hit_count_ptr: u64,
    pub hit_ring_cap: u32,
}

/// Argument bundle for launching 19-arg dense HIP NoisyGEMM kernels (including RDNA4 variants).
#[derive(Debug, Clone, Copy)]
pub struct HipDenseSliceArgs {
    pub noise_a_ptr: u64,
    pub noise_b_ptr: u64,
    pub a_noise_seed_ptr: u64,
    pub bound_le_ptr: u64,
    pub search_m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u32,
    pub tile_h: u32,
    pub tile_w: u32,
    pub row_start: u32,
    pub row_count: u32,
    pub nonce: u64,
    pub job_gen: u64,
    pub cancel_epoch_ptr: u64,
    pub expected_epoch: u32,
    pub hit_ring_ptr: u64,
    pub hit_count_ptr: u64,
    pub hit_ring_cap: u32,
}

/// Computes the physical macro-tile dimensions `(macro_h, macro_w)` for `prl_gemm_rdna2_dot4_basis_slice`.
pub const fn rdna2_basis_macro_tile_dims(tile_h: u32, tile_w: u32) -> Option<(u32, u32)> {
    match (tile_h, tile_w) {
        (16, 16) | (8, 16) | (8, 32) => Some((128, 128)),
        (16, 12) => Some((128, 96)),
        _ => None,
    }
}

/// Launches `prl_hip_gen_basis_b` to generate rank-128 `U_B` (`num_cols * rank` bytes) on `stream`.
pub fn launch_hip_gen_basis_b(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    b_key_buf: DeviceBuf,
    num_cols: u32,
    rank: u32,
    out_basis_b: DeviceBuf,
) -> Result<(), HalError> {
    if rank == 0 || (rank & 31) != 0 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_basis_b requires non-zero multiple-of-32 rank, got {rank}"
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_GEN_BASIS_B)?;
    let total_blocks = (num_cols as u64) * ((rank >> 5) as u64);
    let grid_x = total_blocks.div_ceil(256).max(1) as u32;

    let mut arg_key = b_key_buf.ptr;
    let mut arg_cols = num_cols;
    let mut arg_rank = rank;
    let mut arg_out = out_basis_b.ptr;
    let mut params: [*mut c_void; 4] = [
        (&mut arg_key as *mut u64).cast(),
        (&mut arg_cols as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_out as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_gen_basis_b(const uint32_t*, uint32_t, uint32_t, int8_t*)`.
    unsafe { dev.launch_kernel(func, LaunchDims::linear(grid_x, 256), 0, stream, &mut params) }
}

/// Launches `prl_hip_gen_pairs` to generate compact `k` `uint16_t` `(pos_u8 | (neg_u8 << 8))` pairs.
#[allow(clippy::too_many_arguments)]
pub fn launch_hip_gen_pairs(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    key_buf: DeviceBuf,
    is_b: bool,
    k: u32,
    rank: u32,
    out_pairs: DeviceBuf,
) -> Result<(), HalError> {
    if rank == 0 || rank > 256 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_pairs requires 1..=256 rank, got {rank}"
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_GEN_PAIRS)?;
    let num_hashes = k.div_ceil(8);
    let grid_x = num_hashes.div_ceil(256).max(1);

    let mut arg_key = key_buf.ptr;
    let mut arg_is_b = u32::from(is_b);
    let mut arg_k = k;
    let mut arg_rank = rank;
    let mut arg_out = out_pairs.ptr;
    let mut params: [*mut c_void; 5] = [
        (&mut arg_key as *mut u64).cast(),
        (&mut arg_is_b as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_out as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_gen_pairs(const uint32_t*, uint32_t, uint32_t, uint32_t, uint16_t*)`.
    unsafe { dev.launch_kernel(func, LaunchDims::linear(grid_x, 256), 0, stream, &mut params) }
}

/// Launches fused `prl_hip_seeds_pack_a` to generate per-nonce `U_A` and/or `pairs_a` in one launch.
#[allow(clippy::too_many_arguments)]
pub fn launch_hip_seeds_pack_a(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    a_key_buf: DeviceBuf,
    search_m: u32,
    k: u32,
    rank: u32,
    out_basis_a: Option<DeviceBuf>,
    out_pairs_a: Option<DeviceBuf>,
) -> Result<(), HalError> {
    if rank == 0 || rank > 256 || (rank & 31) != 0 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_seeds_pack_a requires multiple-of-32 rank in 32..=256, got {rank}"
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_SEEDS_PACK_A)?;
    let a_blocks = out_basis_a
        .map(|_| (search_m as u64) * ((rank >> 5) as u64))
        .unwrap_or(0);
    let p_blocks = out_pairs_a.map(|_| k.div_ceil(8) as u64).unwrap_or(0);
    let total_work = a_blocks + p_blocks;
    if total_work == 0 {
        return Ok(());
    }
    let grid_x = total_work.div_ceil(256).max(1) as u32;

    let mut arg_key = a_key_buf.ptr;
    let mut arg_m = search_m;
    let mut arg_k = k;
    let mut arg_rank = rank;
    let mut arg_basis_a = out_basis_a.map_or(0, |b| b.ptr);
    let mut arg_pairs_a = out_pairs_a.map_or(0, |b| b.ptr);
    let mut params: [*mut c_void; 6] = [
        (&mut arg_key as *mut u64).cast(),
        (&mut arg_m as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_basis_a as *mut u64).cast(),
        (&mut arg_pairs_a as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_seeds_pack_a(const uint32_t*, uint32_t, uint32_t, uint32_t, int8_t*, uint16_t*)`.
    unsafe { dev.launch_kernel(func, LaunchDims::linear(grid_x, 256), 0, stream, &mut params) }
}

/// Launches `prl_hip_pack_b_kmajor` to pre-pack dense `noise_b_t` (`n x k`) once per job for
/// RDNA4 Variant A (`prl_gemm_rdna4_wmma_lean_slice`).
pub fn launch_hip_pack_b_kmajor(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    noise_b_t: DeviceBuf,
    n: u32,
    k: u32,
    out_b_packed: DeviceBuf,
) -> Result<(), HalError> {
    if (n & 15) != 0 || (k & 15) != 0 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_pack_b_kmajor requires n and k multiples of 16, got n={n} k={k}"
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_PACK_B_KMAJOR)?;
    let dims = LaunchDims {
        grid: [(n >> 4).max(1), (k >> 4).max(1), 1],
        block: [32, 1, 1],
    };
    let mut arg_src = noise_b_t.ptr;
    let mut arg_n = n;
    let mut arg_k = k;
    let mut arg_dst = out_b_packed.ptr;
    let mut params: [*mut c_void; 4] = [
        (&mut arg_src as *mut u64).cast(),
        (&mut arg_n as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_dst as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_pack_b_kmajor(const int8_t*, uint32_t, uint32_t, int8_t*)`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches the 21-arg RDNA2 rank-128 basis-gather kernel `prl_gemm_rdna2_dot4_basis_slice`.
pub fn launch_hip_basis_slice(
    dev: &dyn GpuDevice,
    func: FunctionHandle,
    stream: StreamHandle,
    args: &HipBasisSliceArgs,
) -> Result<(), HalError> {
    let Some((macro_h, macro_w)) = rdna2_basis_macro_tile_dims(args.tile_h, args.tile_w) else {
        return Err(HalError::InvalidArg(format!(
            "prl_gemm_rdna2_dot4_basis_slice unsupported tile {}x{}",
            args.tile_h, args.tile_w
        )));
    };
    let dims = LaunchDims {
        grid: [
            args.n.div_ceil(macro_w).max(1),
            args.row_count.div_ceil(macro_h).max(1),
            1,
        ],
        block: [256, 1, 1],
    };

    let mut a_basis_a = args.basis_a_ptr;
    let mut a_pairs_a = args.pairs_a_ptr;
    let mut a_basis_b = args.basis_b_ptr;
    let mut a_pairs_b = args.pairs_b_ptr;
    let mut a_seed = args.a_noise_seed_ptr;
    let mut a_bound = args.bound_le_ptr;
    let mut a_sm = args.search_m;
    let mut a_n = args.n;
    let mut a_k = args.k;
    let mut a_rank = args.rank;
    let mut a_th = args.tile_h;
    let mut a_tw = args.tile_w;
    let mut a_rstart = args.row_start;
    let mut a_rcount = args.row_count;
    let mut a_nonce = args.nonce;
    let mut a_jgen = args.job_gen;
    let mut a_cptr = args.cancel_epoch_ptr;
    let mut a_cepoch = args.expected_epoch;
    let mut a_ring = args.hit_ring_ptr;
    let mut a_hcnt = args.hit_count_ptr;
    let mut a_hcap = args.hit_ring_cap;

    let mut params: [*mut c_void; 21] = [
        (&mut a_basis_a as *mut u64).cast(),
        (&mut a_pairs_a as *mut u64).cast(),
        (&mut a_basis_b as *mut u64).cast(),
        (&mut a_pairs_b as *mut u64).cast(),
        (&mut a_seed as *mut u64).cast(),
        (&mut a_bound as *mut u64).cast(),
        (&mut a_sm as *mut u32).cast(),
        (&mut a_n as *mut u32).cast(),
        (&mut a_k as *mut u32).cast(),
        (&mut a_rank as *mut u32).cast(),
        (&mut a_th as *mut u32).cast(),
        (&mut a_tw as *mut u32).cast(),
        (&mut a_rstart as *mut u32).cast(),
        (&mut a_rcount as *mut u32).cast(),
        (&mut a_nonce as *mut u64).cast(),
        (&mut a_jgen as *mut u64).cast(),
        (&mut a_cptr as *mut u64).cast(),
        (&mut a_cepoch as *mut u32).cast(),
        (&mut a_ring as *mut u64).cast(),
        (&mut a_hcnt as *mut u64).cast(),
        (&mut a_hcap as *mut u32).cast(),
    ];
    // SAFETY: `params` strictly matches the 21-arg C ABI of `prl_gemm_rdna2_dot4_basis_slice`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches a selected RDNA4 (`gfx1200`/`gfx1201`) WMMA variant (`Standard`, `Lean`, or `Wave64`).
pub fn launch_hip_rdna4_variant_slice(
    dev: &dyn GpuDevice,
    gemm_mod: ModuleHandle,
    variant: HipRdna4Variant,
    stream: StreamHandle,
    args: &HipDenseSliceArgs,
) -> Result<(), HalError> {
    let func = dev.get_function(gemm_mod, variant.symbol_name())?;
    let (macro_h, macro_w) = variant.macro_tile_dims(args.tile_h, args.tile_w);
    let dims = LaunchDims {
        grid: [
            args.n.div_ceil(macro_w).max(1),
            args.row_count.div_ceil(macro_h).max(1),
            1,
        ],
        block: [variant.block_threads(), 1, 1],
    };

    let mut a_na = args.noise_a_ptr;
    let mut a_nb = args.noise_b_ptr;
    let mut a_seed = args.a_noise_seed_ptr;
    let mut a_bound = args.bound_le_ptr;
    let mut a_sm = args.search_m;
    let mut a_n = args.n;
    let mut a_k = args.k;
    let mut a_rank = args.rank;
    let mut a_th = args.tile_h;
    let mut a_tw = args.tile_w;
    let mut a_rstart = args.row_start;
    let mut a_rcount = args.row_count;
    let mut a_nonce = args.nonce;
    let mut a_jgen = args.job_gen;
    let mut a_cptr = args.cancel_epoch_ptr;
    let mut a_cepoch = args.expected_epoch;
    let mut a_ring = args.hit_ring_ptr;
    let mut a_hcnt = args.hit_count_ptr;
    let mut a_hcap = args.hit_ring_cap;

    let mut params: [*mut c_void; 19] = [
        (&mut a_na as *mut u64).cast(),
        (&mut a_nb as *mut u64).cast(),
        (&mut a_seed as *mut u64).cast(),
        (&mut a_bound as *mut u64).cast(),
        (&mut a_sm as *mut u32).cast(),
        (&mut a_n as *mut u32).cast(),
        (&mut a_k as *mut u32).cast(),
        (&mut a_rank as *mut u32).cast(),
        (&mut a_th as *mut u32).cast(),
        (&mut a_tw as *mut u32).cast(),
        (&mut a_rstart as *mut u32).cast(),
        (&mut a_rcount as *mut u32).cast(),
        (&mut a_nonce as *mut u64).cast(),
        (&mut a_jgen as *mut u64).cast(),
        (&mut a_cptr as *mut u64).cast(),
        (&mut a_cepoch as *mut u32).cast(),
        (&mut a_ring as *mut u64).cast(),
        (&mut a_hcnt as *mut u64).cast(),
        (&mut a_hcap as *mut u32).cast(),
    ];
    // SAFETY: `params` strictly matches the 19-arg C ABI of all RDNA4 WMMA entry points.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Byte size for rank-major RDNA2 `U_B` buffer (`ceil(num_cols / 256) * rank * 256`).
pub const fn rdna2_basis_b_rm_bytes(num_cols: u32, rank: u32) -> usize {
    (num_cols.div_ceil(256) as usize)
        .saturating_mul(rank as usize)
        .saturating_mul(256)
}

/// Byte size for rank-major RDNA2 `U_A` buffer (`batch_size * ceil(search_m / 128) * rank * 128`).
pub const fn rdna2_basis_a_rm_bytes(search_m: u32, rank: u32, batch_size: u32) -> usize {
    (batch_size as usize)
        .saturating_mul(search_m.div_ceil(128) as usize)
        .saturating_mul(rank as usize)
        .saturating_mul(128)
}

/// Argument bundle for launching RDNA2 strided `8x16` (`base_fill=63`) rank-major basis GEMM
/// (`prl_gemm_rdna2_dot4_basis_strided_8x16`, 21-arg ABI).
#[derive(Debug, Clone, Copy)]
pub struct HipRdna2BasisStrided8x16Args {
    pub basis_a_rm_ptr: u64,
    pub pairs_a_ptr: u64,
    pub basis_b_rm_ptr: u64,
    pub pairs_b_ptr: u64,
    pub a_noise_seeds_ptr: u64,
    pub bound_le_ptr: u64,
    /// Optional `[batch_size]` device array of `uint64_t` nonces (`0` -> `base_nonce + blockIdx.z`).
    pub nonces_ptr: u64,
    pub search_m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u32,
    pub row_start: u32,
    pub row_count: u32,
    pub batch_size: u32,
    pub base_nonce: u64,
    pub job_gen: u64,
    pub cancel_epoch_ptr: u64,
    pub expected_epoch: u32,
    pub hit_ring_ptr: u64,
    pub hit_count_ptr: u64,
    pub hit_ring_cap: u32,
}

/// Argument bundle for launching RDNA3 (`prl_gemm_rdna3_wmma_strided_8x16`) or RDNA4
/// (`prl_gemm_rdna4_wmma_w64_strided_8x16`) packed-WMMA strided `8x16` GEMM (18-arg ABI).
#[derive(Debug, Clone, Copy)]
pub struct HipWmmaStrided8x16Args {
    pub a_packed_ptr: u64,
    pub b_packed_ptr: u64,
    pub a_noise_seeds_ptr: u64,
    pub bound_le_ptr: u64,
    pub nonces_ptr: u64,
    pub search_m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u32,
    pub row_start: u32,
    pub row_count: u32,
    pub batch_size: u32,
    pub job_gen: u64,
    pub cancel_epoch_ptr: u64,
    pub expected_epoch: u32,
    pub hit_ring_ptr: u64,
    pub hit_count_ptr: u64,
    pub hit_ring_cap: u32,
}

/// Launches `prl_hip_gen_basis_b_rm` to generate tile-blocked rank-major unsigned `[0..63]` `U_B`
/// (`ceil(num_cols / 256) * rank * 256` bytes) for `prl_gemm_rdna2_dot4_basis_strided_8x16`.
pub fn launch_hip_gen_basis_b_rm(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    b_key_buf: DeviceBuf,
    num_cols: u32,
    rank: u32,
    out_basis_b_rm: DeviceBuf,
) -> Result<(), HalError> {
    if rank == 0 || (rank & 31) != 0 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_basis_b_rm requires non-zero multiple-of-32 rank, got {rank}"
        )));
    }
    let needed = rdna2_basis_b_rm_bytes(num_cols, rank);
    if out_basis_b_rm.bytes < needed {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_basis_b_rm output buffer too small: {} < {needed}",
            out_basis_b_rm.bytes
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_GEN_BASIS_B_RM)?;
    let grid_x = num_cols.div_ceil(256).max(1);

    let mut arg_key = b_key_buf.ptr;
    let mut arg_cols = num_cols;
    let mut arg_rank = rank;
    let mut arg_out = out_basis_b_rm.ptr;
    let mut params: [*mut c_void; 4] = [
        (&mut arg_key as *mut u64).cast(),
        (&mut arg_cols as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_out as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_gen_basis_b_rm(const uint32_t*, uint32_t, uint32_t, uint8_t*)`.
    unsafe { dev.launch_kernel(func, LaunchDims::linear(grid_x, 256), 0, stream, &mut params) }
}

/// Launches fused `prl_hip_seeds_pack_a_rm` to generate batched rank-major unsigned `[0..63]` `U_A`
/// and/or `pairs_a` for `prl_gemm_rdna2_dot4_basis_strided_8x16`.
#[allow(clippy::too_many_arguments)]
pub fn launch_hip_seeds_pack_a_rm(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    a_keys_buf: DeviceBuf,
    search_m: u32,
    k: u32,
    rank: u32,
    batch_size: u32,
    out_basis_a_rm: Option<DeviceBuf>,
    out_pairs_a: Option<DeviceBuf>,
) -> Result<(), HalError> {
    if rank == 0 || rank > 256 || (rank & 31) != 0 || batch_size == 0 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_seeds_pack_a_rm invalid args: rank={rank}, batch_size={batch_size}"
        )));
    }
    let num_m_tiles = out_basis_a_rm
        .map(|buf| {
            let needed = rdna2_basis_a_rm_bytes(search_m, rank, batch_size);
            if buf.bytes < needed {
                Err(HalError::InvalidArg(format!(
                    "prl_hip_seeds_pack_a_rm basis_a_rm buffer too small: {} < {needed}",
                    buf.bytes
                )))
            } else {
                Ok(search_m.div_ceil(128))
            }
        })
        .transpose()?
        .unwrap_or(0);
    let num_pair_wgs = out_pairs_a
        .map(|buf| {
            let needed = (batch_size as usize) * (k as usize) * 2;
            if buf.bytes < needed {
                Err(HalError::InvalidArg(format!(
                    "prl_hip_seeds_pack_a_rm pairs_a buffer too small: {} < {needed}",
                    buf.bytes
                )))
            } else {
                Ok(k.div_ceil(8).div_ceil(256))
            }
        })
        .transpose()?
        .unwrap_or(0);
    let grid_x = num_m_tiles + num_pair_wgs;
    if grid_x == 0 {
        return Ok(());
    }

    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_SEEDS_PACK_A_RM)?;
    let dims = LaunchDims {
        grid: [grid_x, 1, batch_size],
        block: [256, 1, 1],
    };
    let mut arg_keys = a_keys_buf.ptr;
    let mut arg_m = search_m;
    let mut arg_k = k;
    let mut arg_rank = rank;
    let mut arg_basis_a = out_basis_a_rm.map_or(0, |b| b.ptr);
    let mut arg_pairs_a = out_pairs_a.map_or(0, |b| b.ptr);
    let mut params: [*mut c_void; 6] = [
        (&mut arg_keys as *mut u64).cast(),
        (&mut arg_m as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_basis_a as *mut u64).cast(),
        (&mut arg_pairs_a as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_seeds_pack_a_rm(const uint32_t*, uint32_t, uint32_t, uint32_t, uint8_t*, uint16_t*)`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches the 21-arg RDNA2 strided `8x16` (`base_fill=63`) rank-major basis GEMM kernel
/// `prl_gemm_rdna2_dot4_basis_strided_8x16` (`128x256` macro-tile, 256 threads/WG).
pub fn launch_hip_rdna2_basis_strided_8x16(
    dev: &dyn GpuDevice,
    func: FunctionHandle,
    stream: StreamHandle,
    args: &HipRdna2BasisStrided8x16Args,
) -> Result<(), HalError> {
    if args.rank != 128
        || args.k < 128
        || (args.k & 127) != 0
        || (args.row_start & 127) != 0
        || args.row_count == 0
        || args.batch_size == 0
    {
        return Err(HalError::InvalidArg(format!(
            "prl_gemm_rdna2_dot4_basis_strided_8x16 invalid args: rank={} k={} row_start={} row_count={} batch={}",
            args.rank, args.k, args.row_start, args.row_count, args.batch_size
        )));
    }
    let dims = LaunchDims {
        grid: [
            args.n.div_ceil(256).max(1),
            args.row_count.div_ceil(128).max(1),
            args.batch_size,
        ],
        block: [256, 1, 1],
    };

    let mut a_basis_a = args.basis_a_rm_ptr;
    let mut a_pairs_a = args.pairs_a_ptr;
    let mut a_basis_b = args.basis_b_rm_ptr;
    let mut a_pairs_b = args.pairs_b_ptr;
    let mut a_seeds = args.a_noise_seeds_ptr;
    let mut a_bound = args.bound_le_ptr;
    let mut a_nonces = args.nonces_ptr;
    let mut a_sm = args.search_m;
    let mut a_n = args.n;
    let mut a_k = args.k;
    let mut a_rank = args.rank;
    let mut a_rstart = args.row_start;
    let mut a_rcount = args.row_count;
    let mut a_batch = args.batch_size;
    let mut a_base_nonce = args.base_nonce;
    let mut a_jgen = args.job_gen;
    let mut a_cptr = args.cancel_epoch_ptr;
    let mut a_cepoch = args.expected_epoch;
    let mut a_ring = args.hit_ring_ptr;
    let mut a_hcnt = args.hit_count_ptr;
    let mut a_hcap = args.hit_ring_cap;

    let mut params: [*mut c_void; 21] = [
        (&mut a_basis_a as *mut u64).cast(),
        (&mut a_pairs_a as *mut u64).cast(),
        (&mut a_basis_b as *mut u64).cast(),
        (&mut a_pairs_b as *mut u64).cast(),
        (&mut a_seeds as *mut u64).cast(),
        (&mut a_bound as *mut u64).cast(),
        (&mut a_nonces as *mut u64).cast(),
        (&mut a_sm as *mut u32).cast(),
        (&mut a_n as *mut u32).cast(),
        (&mut a_k as *mut u32).cast(),
        (&mut a_rank as *mut u32).cast(),
        (&mut a_rstart as *mut u32).cast(),
        (&mut a_rcount as *mut u32).cast(),
        (&mut a_batch as *mut u32).cast(),
        (&mut a_base_nonce as *mut u64).cast(),
        (&mut a_jgen as *mut u64).cast(),
        (&mut a_cptr as *mut u64).cast(),
        (&mut a_cepoch as *mut u32).cast(),
        (&mut a_ring as *mut u64).cast(),
        (&mut a_hcnt as *mut u64).cast(),
        (&mut a_hcap as *mut u32).cast(),
    ];
    // SAFETY: `params` strictly matches the 21-arg C ABI of `prl_gemm_rdna2_dot4_basis_strided_8x16`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches `prl_hip_pack_b_rdna3_k16` once per job to pack dense `noise_b_t` (`n * k` bytes) into
/// RDNA3 Wave32 `16x16` K-panels (`n % 32 == 0, k % 128 == 0`).
pub fn launch_hip_pack_b_rdna3_k16(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    noise_b_t: DeviceBuf,
    n: u32,
    k: u32,
    out_b_packed: DeviceBuf,
) -> Result<(), HalError> {
    if n < 32 || (n & 31) != 0 || k < 128 || (k & 127) != 0 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_pack_b_rdna3_k16 requires n%32==0 and k%128==0, got n={n} k={k}"
        )));
    }
    let needed = (n as usize) * (k as usize);
    if out_b_packed.bytes < needed {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_pack_b_rdna3_k16 output buffer too small: {} < {needed}",
            out_b_packed.bytes
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_PACK_B_RDNA3_K16)?;
    let dims = LaunchDims {
        grid: [n >> 5, k >> 7, 1],
        block: [256, 1, 1],
    };
    let mut arg_src = noise_b_t.ptr;
    let mut arg_n = n;
    let mut arg_k = k;
    let mut arg_dst = out_b_packed.ptr;
    let mut params: [*mut c_void; 4] = [
        (&mut arg_src as *mut u64).cast(),
        (&mut arg_n as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_dst as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_pack_b_rdna3_k16(const int8_t*, uint32_t, uint32_t, int8_t*)`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches fused `prl_hip_gen_pack_a_rdna3_k16` per nonce/batch to generate and pack `A` into
/// RDNA3 Wave32 `128x32` K-panels (`search_m % 128 == 0, k % 32 == 0`, power-of-two `rank in 32..=1024`).
#[allow(clippy::too_many_arguments)]
pub fn launch_hip_gen_pack_a_rdna3_k16(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    a_keys_buf: DeviceBuf,
    search_m: u32,
    k: u32,
    rank: u32,
    batch_size: u32,
    out_a_packed: DeviceBuf,
) -> Result<(), HalError> {
    if search_m < 128
        || (search_m & 127) != 0
        || k < 32
        || (k & 31) != 0
        || !(32..=1024).contains(&rank)
        || !rank.is_power_of_two()
        || batch_size == 0
    {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_pack_a_rdna3_k16 invalid args: search_m={search_m} k={k} rank={rank} batch={batch_size}"
        )));
    }
    let needed = (batch_size as usize) * (search_m as usize) * (k as usize);
    if out_a_packed.bytes < needed {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_pack_a_rdna3_k16 output buffer too small: {} < {needed}",
            out_a_packed.bytes
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_GEN_PACK_A_RDNA3_K16)?;
    let dims = LaunchDims {
        grid: [search_m >> 4, 1, batch_size],
        block: [256, 1, 1],
    };
    let mut arg_keys = a_keys_buf.ptr;
    let mut arg_sm = search_m;
    let mut arg_k = k;
    let mut arg_rank = rank;
    let mut arg_batch = batch_size;
    let mut arg_out = out_a_packed.ptr;
    let mut params: [*mut c_void; 6] = [
        (&mut arg_keys as *mut u64).cast(),
        (&mut arg_sm as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_batch as *mut u32).cast(),
        (&mut arg_out as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_gen_pack_a_rdna3_k16(const uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t, int8_t*)`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches fused `prl_hip_gen_pack_b_rdna3_k16` once per job to generate and pack `B` directly
/// into RDNA3 Wave32 `16x16` K-panels with zero intermediate `noise_b_t` allocation
/// (`n % 32 == 0, k % 128 == 0`, power-of-two `rank in 32..=256`).
#[allow(clippy::too_many_arguments)]
pub fn launch_hip_gen_pack_b_rdna3_k16(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    b_key_buf: DeviceBuf,
    pairs_b_buf: DeviceBuf,
    n: u32,
    k: u32,
    rank: u32,
    out_b_packed: DeviceBuf,
) -> Result<(), HalError> {
    if n < 32
        || (n & 31) != 0
        || k < 128
        || (k & 127) != 0
        || !(32..=256).contains(&rank)
        || !rank.is_power_of_two()
    {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_pack_b_rdna3_k16 invalid args: n={n} k={k} rank={rank}"
        )));
    }
    let needed = (n as usize) * (k as usize);
    if out_b_packed.bytes < needed {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_pack_b_rdna3_k16 output buffer too small: {} < {needed}",
            out_b_packed.bytes
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_GEN_PACK_B_RDNA3_K16)?;
    let dims = LaunchDims {
        grid: [n >> 5, 1, 1],
        block: [256, 1, 1],
    };
    let mut arg_key = b_key_buf.ptr;
    let mut arg_pairs = pairs_b_buf.ptr;
    let mut arg_n = n;
    let mut arg_k = k;
    let mut arg_rank = rank;
    let mut arg_out = out_b_packed.ptr;
    let mut params: [*mut c_void; 6] = [
        (&mut arg_key as *mut u64).cast(),
        (&mut arg_pairs as *mut u64).cast(),
        (&mut arg_n as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_out as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_gen_pack_b_rdna3_k16(const uint32_t*, const uint16_t*, uint32_t, uint32_t, uint32_t, int8_t*)`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches fused `prl_hip_gen_pack_b_rdna4_k64` once per job to generate and pack `B` directly
/// into RDNA4 Wave64 `16x64` quad-step K-panels with zero intermediate `noise_b_t` allocation
/// (`n % 64 == 0, k % 64 == 0`, power-of-two `rank in 32..=256`).
#[allow(clippy::too_many_arguments)]
pub fn launch_hip_gen_pack_b_rdna4_k64(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    b_key_buf: DeviceBuf,
    pairs_b_buf: DeviceBuf,
    n: u32,
    k: u32,
    rank: u32,
    out_b_packed: DeviceBuf,
) -> Result<(), HalError> {
    if n < 64
        || (n & 63) != 0
        || k < 64
        || (k & 63) != 0
        || !(32..=256).contains(&rank)
        || !rank.is_power_of_two()
    {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_pack_b_rdna4_k64 invalid args: n={n} k={k} rank={rank}"
        )));
    }
    let needed = (n as usize) * (k as usize);
    if out_b_packed.bytes < needed {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_pack_b_rdna4_k64 output buffer too small: {} < {needed}",
            out_b_packed.bytes
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_GEN_PACK_B_RDNA4_K64)?;
    let dims = LaunchDims {
        grid: [n >> 6, 1, 1],
        block: [256, 1, 1],
    };
    let mut arg_key = b_key_buf.ptr;
    let mut arg_pairs = pairs_b_buf.ptr;
    let mut arg_n = n;
    let mut arg_k = k;
    let mut arg_rank = rank;
    let mut arg_out = out_b_packed.ptr;
    let mut params: [*mut c_void; 6] = [
        (&mut arg_key as *mut u64).cast(),
        (&mut arg_pairs as *mut u64).cast(),
        (&mut arg_n as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_out as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_gen_pack_b_rdna4_k64(const uint32_t*, const uint16_t*, uint32_t, uint32_t, uint32_t, int8_t*)`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches `prl_hip_pack_b_rdna4_k64` once per job to pack dense `noise_b_t` (`n * k` bytes) into
/// RDNA4 Wave64 `16x64` quad-step K-panels (`n % 64 == 0, k % 64 == 0`).
pub fn launch_hip_pack_b_rdna4_k64(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    noise_b_t: DeviceBuf,
    n: u32,
    k: u32,
    out_b_packed: DeviceBuf,
) -> Result<(), HalError> {
    if n < 64 || (n & 63) != 0 || k < 64 || (k & 63) != 0 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_pack_b_rdna4_k64 requires n%64==0 and k%64==0, got n={n} k={k}"
        )));
    }
    let needed = (n as usize) * (k as usize);
    if out_b_packed.bytes < needed {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_pack_b_rdna4_k64 output buffer too small: {} < {needed}",
            out_b_packed.bytes
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_PACK_B_RDNA4_K64)?;
    let dims = LaunchDims {
        grid: [n >> 6, k >> 6, 1],
        block: [256, 1, 1],
    };
    let mut arg_src = noise_b_t.ptr;
    let mut arg_n = n;
    let mut arg_k = k;
    let mut arg_dst = out_b_packed.ptr;
    let mut params: [*mut c_void; 4] = [
        (&mut arg_src as *mut u64).cast(),
        (&mut arg_n as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_dst as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_pack_b_rdna4_k64(const int8_t*, uint32_t, uint32_t, int8_t*)`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches fused `prl_hip_gen_pack_a_rdna4_k64` per nonce/batch to generate and pack `A` into
/// RDNA4 Wave64 `256x64` quad-step K-panels (`search_m % 256 == 0, k % 64 == 0`, power-of-two `rank in 32..=1024`).
#[allow(clippy::too_many_arguments)]
pub fn launch_hip_gen_pack_a_rdna4_k64(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    a_keys_buf: DeviceBuf,
    search_m: u32,
    k: u32,
    rank: u32,
    batch_size: u32,
    out_a_packed: DeviceBuf,
) -> Result<(), HalError> {
    if search_m < 256
        || (search_m & 255) != 0
        || k < 64
        || (k & 63) != 0
        || !(32..=1024).contains(&rank)
        || !rank.is_power_of_two()
        || batch_size == 0
    {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_pack_a_rdna4_k64 invalid args: search_m={search_m} k={k} rank={rank} batch={batch_size}"
        )));
    }
    let needed = (batch_size as usize) * (search_m as usize) * (k as usize);
    if out_a_packed.bytes < needed {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_pack_a_rdna4_k64 output buffer too small: {} < {needed}",
            out_a_packed.bytes
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_GEN_PACK_A_RDNA4_K64)?;
    let dims = LaunchDims {
        grid: [search_m >> 4, 1, batch_size],
        block: [256, 1, 1],
    };
    let mut arg_keys = a_keys_buf.ptr;
    let mut arg_sm = search_m;
    let mut arg_k = k;
    let mut arg_rank = rank;
    let mut arg_batch = batch_size;
    let mut arg_out = out_a_packed.ptr;
    let mut params: [*mut c_void; 6] = [
        (&mut arg_keys as *mut u64).cast(),
        (&mut arg_sm as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_batch as *mut u32).cast(),
        (&mut arg_out as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_gen_pack_a_rdna4_k64(const uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t, int8_t*)`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Shared 18-arg launch helper for `prl_gemm_rdna3_wmma_strided_8x16` and
/// `prl_gemm_rdna4_wmma_w64_strided_8x16`.
fn launch_hip_wmma_strided_common(
    dev: &dyn GpuDevice,
    func: FunctionHandle,
    dims: LaunchDims,
    stream: StreamHandle,
    args: &HipWmmaStrided8x16Args,
) -> Result<(), HalError> {
    let mut a_ap = args.a_packed_ptr;
    let mut a_bp = args.b_packed_ptr;
    let mut a_seeds = args.a_noise_seeds_ptr;
    let mut a_bound = args.bound_le_ptr;
    let mut a_nonces = args.nonces_ptr;
    let mut a_sm = args.search_m;
    let mut a_n = args.n;
    let mut a_k = args.k;
    let mut a_rank = args.rank;
    let mut a_rstart = args.row_start;
    let mut a_rcount = args.row_count;
    let mut a_batch = args.batch_size;
    let mut a_jgen = args.job_gen;
    let mut a_cptr = args.cancel_epoch_ptr;
    let mut a_cepoch = args.expected_epoch;
    let mut a_ring = args.hit_ring_ptr;
    let mut a_hcnt = args.hit_count_ptr;
    let mut a_hcap = args.hit_ring_cap;

    let mut params: [*mut c_void; 18] = [
        (&mut a_ap as *mut u64).cast(),
        (&mut a_bp as *mut u64).cast(),
        (&mut a_seeds as *mut u64).cast(),
        (&mut a_bound as *mut u64).cast(),
        (&mut a_nonces as *mut u64).cast(),
        (&mut a_sm as *mut u32).cast(),
        (&mut a_n as *mut u32).cast(),
        (&mut a_k as *mut u32).cast(),
        (&mut a_rank as *mut u32).cast(),
        (&mut a_rstart as *mut u32).cast(),
        (&mut a_rcount as *mut u32).cast(),
        (&mut a_batch as *mut u32).cast(),
        (&mut a_jgen as *mut u64).cast(),
        (&mut a_cptr as *mut u64).cast(),
        (&mut a_cepoch as *mut u32).cast(),
        (&mut a_ring as *mut u64).cast(),
        (&mut a_hcnt as *mut u64).cast(),
        (&mut a_hcap as *mut u32).cast(),
    ];
    // SAFETY: `params` strictly matches the 18-arg C ABI of `prl_gemm_rdna3_wmma_strided_8x16`
    // and `prl_gemm_rdna4_wmma_w64_strided_8x16`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches RDNA3 (`gfx11xx`) Wave32 packed-WMMA strided `8x16` (`128x256` macro-tile, 256 th/WG).
pub fn launch_hip_rdna3_wmma_strided_8x16(
    dev: &dyn GpuDevice,
    func: FunctionHandle,
    stream: StreamHandle,
    args: &HipWmmaStrided8x16Args,
) -> Result<(), HalError> {
    if args.search_m < 128
        || (args.search_m & 127) != 0
        || (args.row_start & 127) != 0
        || args.row_count == 0
        || (args.row_count & 127) != 0
        || args.n < 256
        || (args.n & 255) != 0
        || args.k < 128
        || (args.k & 127) != 0
        || args.rank < 128
        || !args.rank.is_power_of_two()
        || args.batch_size == 0
    {
        return Err(HalError::InvalidArg(format!(
            "prl_gemm_rdna3_wmma_strided_8x16 invalid args: search_m={} n={} k={} rank={} row_start={} row_count={} batch={}",
            args.search_m, args.n, args.k, args.rank, args.row_start, args.row_count, args.batch_size
        )));
    }
    let dims = LaunchDims {
        grid: [args.n >> 8, args.row_count >> 7, args.batch_size],
        block: [256, 1, 1],
    };
    launch_hip_wmma_strided_common(dev, func, dims, stream, args)
}

/// Launches RDNA4 (`gfx12xx`) Wave64 packed-WMMA strided `8x16` (`256x256` macro-tile, 512 th/WG).
pub fn launch_hip_rdna4_wmma_w64_strided_8x16(
    dev: &dyn GpuDevice,
    func: FunctionHandle,
    stream: StreamHandle,
    args: &HipWmmaStrided8x16Args,
) -> Result<(), HalError> {
    if args.search_m < 256
        || (args.search_m & 255) != 0
        || (args.row_start & 255) != 0
        || args.row_count == 0
        || (args.row_count & 255) != 0
        || args.n < 256
        || (args.n & 255) != 0
        || args.k < 128
        || (args.k & 127) != 0
        || args.rank < 128
        || !args.rank.is_power_of_two()
        || args.batch_size == 0
    {
        return Err(HalError::InvalidArg(format!(
            "prl_gemm_rdna4_wmma_w64_strided_8x16 invalid args: search_m={} n={} k={} rank={} row_start={} row_count={} batch={}",
            args.search_m, args.n, args.k, args.rank, args.row_start, args.row_count, args.batch_size
        )));
    }
    let dims = LaunchDims {
        grid: [args.n >> 8, args.row_count >> 8, args.batch_size],
        block: [512, 1, 1],
    };
    launch_hip_wmma_strided_common(dev, func, dims, stream, args)
}

/// Byte size for RDNA3 (`gfx11xx`) tile-blocked rank-major unsigned `[0..63]` `U_B` buffer
/// (`ceil(num_cols / 32) * rank * 32`; `32.0 MiB` at `num_cols = 262,144`, `rank = 128`).
pub const fn rdna3_basis_b_rm_bytes(num_cols: u32, rank: u32) -> usize {
    (num_cols.div_ceil(32) as usize)
        .saturating_mul(rank as usize)
        .saturating_mul(32)
}

/// Byte size for RDNA3 (`gfx11xx`) tile-blocked rank-major unsigned `[0..63]` `U_A` buffer
/// (`batch_size * ceil(search_m / 128) * rank * 128`; `512 KiB` per nonce at `M = 4096, rank = 128`).
pub const fn rdna3_basis_a_rm_bytes(search_m: u32, rank: u32, batch_size: u32) -> usize {
    (batch_size as usize)
        .saturating_mul(search_m.div_ceil(128) as usize)
        .saturating_mul(rank as usize)
        .saturating_mul(128)
}

/// Byte size for RDNA4 (`gfx12xx`) Wave64 tile-blocked rank-major unsigned `[0..63]` `U_B` buffer
/// (`ceil(num_cols / 64) * rank * 64`; `32.0 MiB` at `num_cols = 262,144`, `rank = 128`).
pub const fn rdna4_basis_b_rm_bytes(num_cols: u32, rank: u32) -> usize {
    (num_cols.div_ceil(64) as usize)
        .saturating_mul(rank as usize)
        .saturating_mul(64)
}

/// Byte size for RDNA4 (`gfx12xx`) Wave64 tile-blocked rank-major unsigned `[0..63]` `U_A` buffer
/// (`batch_size * ceil(search_m / 256) * rank * 256`; `512 KiB` per nonce at `M = 4096, rank = 128`).
pub const fn rdna4_basis_a_rm_bytes(search_m: u32, rank: u32, batch_size: u32) -> usize {
    (batch_size as usize)
        .saturating_mul(search_m.div_ceil(256) as usize)
        .saturating_mul(rank as usize)
        .saturating_mul(256)
}

/// Argument bundle for launching RDNA3 (`prl_gemm_rdna3_wmma_basis_strided_8x16`) or RDNA4
/// (`prl_gemm_rdna4_wmma_w64_basis_strided_8x16`) basis-resident rank-128 strided `8x16`
/// (`base_fill = +63`) WMMA GEMM (21-arg ABI matching `HipRdna2BasisStrided8x16Args`).
#[derive(Debug, Clone, Copy)]
pub struct HipWmmaBasisStrided8x16Args {
    /// Device pointer to tile-blocked rank-major unsigned `[0..63]` `U_A`
    /// (`rdna3_basis_a_rm_bytes` for RDNA3, `rdna4_basis_a_rm_bytes` for RDNA4).
    pub basis_a_rm_ptr: u64,
    /// Device pointer to `[batch_size][k]` packed `uint16_t` pairs (`pos | (neg << 8)`).
    pub pairs_a_ptr: u64,
    /// Device pointer to tile-blocked rank-major unsigned `[0..63]` `U_B`
    /// (`rdna3_basis_b_rm_bytes` for RDNA3, `rdna4_basis_b_rm_bytes` for RDNA4).
    pub basis_b_rm_ptr: u64,
    /// Device pointer to `[k]` packed `uint16_t` pairs (`pos | (neg << 8)`).
    pub pairs_b_ptr: u64,
    /// Device pointer to `[batch_size][8]` `uint32_t` A noise seed words.
    pub a_noise_seeds_ptr: u64,
    /// Device pointer to `[8]` `uint32_t` LE difficulty bound words.
    pub bound_le_ptr: u64,
    /// Optional `[batch_size]` device array of `uint64_t` nonces (`0` -> `base_nonce + blockIdx.z`).
    pub nonces_ptr: u64,
    pub search_m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u32,
    pub row_start: u32,
    pub row_count: u32,
    pub batch_size: u32,
    pub base_nonce: u64,
    pub job_gen: u64,
    pub cancel_epoch_ptr: u64,
    pub expected_epoch: u32,
    pub hit_ring_ptr: u64,
    pub hit_count_ptr: u64,
    pub hit_ring_cap: u32,
}

/// Launches `prl_hip_gen_basis_b_rdna3_rm` once per job to generate RDNA3 tile-blocked rank-major
/// unsigned `[0..63]` `U_B` (`rdna3_basis_b_rm_bytes(num_cols, 128)` bytes, `32.0 MiB` at `N=262,144`).
pub fn launch_hip_gen_basis_b_rdna3_rm(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    b_key_buf: DeviceBuf,
    num_cols: u32,
    rank: u32,
    out_basis_b_rm: DeviceBuf,
) -> Result<(), HalError> {
    if rank != 128 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_basis_b_rdna3_rm requires rank == 128, got {rank}"
        )));
    }
    let needed = rdna3_basis_b_rm_bytes(num_cols, rank);
    if out_basis_b_rm.bytes < needed {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_basis_b_rdna3_rm output buffer too small: {} < {needed}",
            out_basis_b_rm.bytes
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_GEN_BASIS_B_RDNA3_RM)?;
    let grid_x = num_cols.div_ceil(64).max(1);

    let mut arg_key = b_key_buf.ptr;
    let mut arg_cols = num_cols;
    let mut arg_rank = rank;
    let mut arg_out = out_basis_b_rm.ptr;
    let mut params: [*mut c_void; 4] = [
        (&mut arg_key as *mut u64).cast(),
        (&mut arg_cols as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_out as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_gen_basis_b_rdna3_rm(const uint32_t*, uint32_t, uint32_t, uint8_t*)`.
    unsafe { dev.launch_kernel(func, LaunchDims::linear(grid_x, 256), 0, stream, &mut params) }
}

/// Launches fused `prl_hip_seeds_pack_a_rdna3_rm` per nonce/batch to generate RDNA3 tile-blocked
/// rank-major unsigned `[0..63]` `U_A` and/or `pairs_a` for `prl_gemm_rdna3_wmma_basis_strided_8x16`.
#[allow(clippy::too_many_arguments)]
pub fn launch_hip_seeds_pack_a_rdna3_rm(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    a_keys_buf: DeviceBuf,
    search_m: u32,
    k: u32,
    rank: u32,
    batch_size: u32,
    out_basis_a_rm: Option<DeviceBuf>,
    out_pairs_a: Option<DeviceBuf>,
) -> Result<(), HalError> {
    if rank != 128 || batch_size == 0 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_seeds_pack_a_rdna3_rm invalid args: rank={rank}, batch_size={batch_size}"
        )));
    }
    let num_m_tiles = out_basis_a_rm
        .map(|buf| {
            let needed = rdna3_basis_a_rm_bytes(search_m, rank, batch_size);
            if buf.bytes < needed {
                Err(HalError::InvalidArg(format!(
                    "prl_hip_seeds_pack_a_rdna3_rm basis_a_rm buffer too small: {} < {needed}",
                    buf.bytes
                )))
            } else {
                Ok(search_m.div_ceil(128))
            }
        })
        .transpose()?
        .unwrap_or(0);
    let num_pair_wgs = out_pairs_a
        .map(|buf| {
            let needed = (batch_size as usize)
                .saturating_mul(k as usize)
                .saturating_mul(2);
            if buf.bytes < needed {
                Err(HalError::InvalidArg(format!(
                    "prl_hip_seeds_pack_a_rdna3_rm pairs_a buffer too small: {} < {needed}",
                    buf.bytes
                )))
            } else {
                Ok(k.div_ceil(8).div_ceil(256))
            }
        })
        .transpose()?
        .unwrap_or(0);
    let grid_x = num_m_tiles + num_pair_wgs;
    if grid_x == 0 {
        return Ok(());
    }

    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_SEEDS_PACK_A_RDNA3_RM)?;
    let dims = LaunchDims {
        grid: [grid_x, 1, batch_size],
        block: [256, 1, 1],
    };
    let mut arg_keys = a_keys_buf.ptr;
    let mut arg_m = search_m;
    let mut arg_k = k;
    let mut arg_rank = rank;
    let mut arg_basis_a = out_basis_a_rm.map_or(0, |b| b.ptr);
    let mut arg_pairs_a = out_pairs_a.map_or(0, |b| b.ptr);
    let mut params: [*mut c_void; 6] = [
        (&mut arg_keys as *mut u64).cast(),
        (&mut arg_m as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_basis_a as *mut u64).cast(),
        (&mut arg_pairs_a as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_seeds_pack_a_rdna3_rm(const uint32_t*, uint32_t, uint32_t, uint32_t, uint8_t*, uint16_t*)`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches `prl_hip_gen_basis_b_rdna4_rm` once per job to generate RDNA4 Wave64 tile-blocked
/// rank-major unsigned `[0..63]` `U_B` (`rdna4_basis_b_rm_bytes(num_cols, 128)` bytes, `32.0 MiB` at `N=262,144`).
pub fn launch_hip_gen_basis_b_rdna4_rm(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    b_key_buf: DeviceBuf,
    num_cols: u32,
    rank: u32,
    out_basis_b_rm: DeviceBuf,
) -> Result<(), HalError> {
    if rank != 128 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_basis_b_rdna4_rm requires rank == 128, got {rank}"
        )));
    }
    let needed = rdna4_basis_b_rm_bytes(num_cols, rank);
    if out_basis_b_rm.bytes < needed {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_gen_basis_b_rdna4_rm output buffer too small: {} < {needed}",
            out_basis_b_rm.bytes
        )));
    }
    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_GEN_BASIS_B_RDNA4_RM)?;
    let grid_x = num_cols.div_ceil(64).max(1);

    let mut arg_key = b_key_buf.ptr;
    let mut arg_cols = num_cols;
    let mut arg_rank = rank;
    let mut arg_out = out_basis_b_rm.ptr;
    let mut params: [*mut c_void; 4] = [
        (&mut arg_key as *mut u64).cast(),
        (&mut arg_cols as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_out as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_gen_basis_b_rdna4_rm(const uint32_t*, uint32_t, uint32_t, uint8_t*)`.
    unsafe { dev.launch_kernel(func, LaunchDims::linear(grid_x, 256), 0, stream, &mut params) }
}

/// Launches fused `prl_hip_seeds_pack_a_rdna4_rm` per nonce/batch to generate RDNA4 Wave64
/// tile-blocked rank-major unsigned `[0..63]` `U_A` and/or `pairs_a` for
/// `prl_gemm_rdna4_wmma_w64_basis_strided_8x16`.
#[allow(clippy::too_many_arguments)]
pub fn launch_hip_seeds_pack_a_rdna4_rm(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    a_keys_buf: DeviceBuf,
    search_m: u32,
    k: u32,
    rank: u32,
    batch_size: u32,
    out_basis_a_rm: Option<DeviceBuf>,
    out_pairs_a: Option<DeviceBuf>,
) -> Result<(), HalError> {
    if rank != 128 || batch_size == 0 {
        return Err(HalError::InvalidArg(format!(
            "prl_hip_seeds_pack_a_rdna4_rm invalid args: rank={rank}, batch_size={batch_size}"
        )));
    }
    let num_m_tiles = out_basis_a_rm
        .map(|buf| {
            let needed = rdna4_basis_a_rm_bytes(search_m, rank, batch_size);
            if buf.bytes < needed {
                Err(HalError::InvalidArg(format!(
                    "prl_hip_seeds_pack_a_rdna4_rm basis_a_rm buffer too small: {} < {needed}",
                    buf.bytes
                )))
            } else {
                Ok(search_m.div_ceil(256))
            }
        })
        .transpose()?
        .unwrap_or(0);
    let num_pair_wgs = out_pairs_a
        .map(|buf| {
            let needed = (batch_size as usize)
                .saturating_mul(k as usize)
                .saturating_mul(2);
            if buf.bytes < needed {
                Err(HalError::InvalidArg(format!(
                    "prl_hip_seeds_pack_a_rdna4_rm pairs_a buffer too small: {} < {needed}",
                    buf.bytes
                )))
            } else {
                Ok(k.div_ceil(8).div_ceil(256))
            }
        })
        .transpose()?
        .unwrap_or(0);
    let grid_x = num_m_tiles + num_pair_wgs;
    if grid_x == 0 {
        return Ok(());
    }

    let func = dev.get_function(jobprep_mod, HIP_SYMBOL_SEEDS_PACK_A_RDNA4_RM)?;
    let dims = LaunchDims {
        grid: [grid_x, 1, batch_size],
        block: [256, 1, 1],
    };
    let mut arg_keys = a_keys_buf.ptr;
    let mut arg_m = search_m;
    let mut arg_k = k;
    let mut arg_rank = rank;
    let mut arg_basis_a = out_basis_a_rm.map_or(0, |b| b.ptr);
    let mut arg_pairs_a = out_pairs_a.map_or(0, |b| b.ptr);
    let mut params: [*mut c_void; 6] = [
        (&mut arg_keys as *mut u64).cast(),
        (&mut arg_m as *mut u32).cast(),
        (&mut arg_k as *mut u32).cast(),
        (&mut arg_rank as *mut u32).cast(),
        (&mut arg_basis_a as *mut u64).cast(),
        (&mut arg_pairs_a as *mut u64).cast(),
    ];
    // SAFETY: `params` strictly matches `prl_hip_seeds_pack_a_rdna4_rm(const uint32_t*, uint32_t, uint32_t, uint32_t, uint8_t*, uint16_t*)`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Shared 21-arg launch helper for `prl_gemm_rdna3_wmma_basis_strided_8x16` and
/// `prl_gemm_rdna4_wmma_w64_basis_strided_8x16`.
fn launch_hip_wmma_basis_strided_common(
    dev: &dyn GpuDevice,
    func: FunctionHandle,
    dims: LaunchDims,
    stream: StreamHandle,
    args: &HipWmmaBasisStrided8x16Args,
) -> Result<(), HalError> {
    let mut a_basis_a = args.basis_a_rm_ptr;
    let mut a_pairs_a = args.pairs_a_ptr;
    let mut a_basis_b = args.basis_b_rm_ptr;
    let mut a_pairs_b = args.pairs_b_ptr;
    let mut a_seeds = args.a_noise_seeds_ptr;
    let mut a_bound = args.bound_le_ptr;
    let mut a_nonces = args.nonces_ptr;
    let mut a_sm = args.search_m;
    let mut a_n = args.n;
    let mut a_k = args.k;
    let mut a_rank = args.rank;
    let mut a_rstart = args.row_start;
    let mut a_rcount = args.row_count;
    let mut a_batch = args.batch_size;
    let mut a_base_nonce = args.base_nonce;
    let mut a_jgen = args.job_gen;
    let mut a_cptr = args.cancel_epoch_ptr;
    let mut a_cepoch = args.expected_epoch;
    let mut a_ring = args.hit_ring_ptr;
    let mut a_hcnt = args.hit_count_ptr;
    let mut a_hcap = args.hit_ring_cap;

    let mut params: [*mut c_void; 21] = [
        (&mut a_basis_a as *mut u64).cast(),
        (&mut a_pairs_a as *mut u64).cast(),
        (&mut a_basis_b as *mut u64).cast(),
        (&mut a_pairs_b as *mut u64).cast(),
        (&mut a_seeds as *mut u64).cast(),
        (&mut a_bound as *mut u64).cast(),
        (&mut a_nonces as *mut u64).cast(),
        (&mut a_sm as *mut u32).cast(),
        (&mut a_n as *mut u32).cast(),
        (&mut a_k as *mut u32).cast(),
        (&mut a_rank as *mut u32).cast(),
        (&mut a_rstart as *mut u32).cast(),
        (&mut a_rcount as *mut u32).cast(),
        (&mut a_batch as *mut u32).cast(),
        (&mut a_base_nonce as *mut u64).cast(),
        (&mut a_jgen as *mut u64).cast(),
        (&mut a_cptr as *mut u64).cast(),
        (&mut a_cepoch as *mut u32).cast(),
        (&mut a_ring as *mut u64).cast(),
        (&mut a_hcnt as *mut u64).cast(),
        (&mut a_hcap as *mut u32).cast(),
    ];
    // SAFETY: `params` strictly matches the 21-arg C ABI of `prl_gemm_rdna3_wmma_basis_strided_8x16`
    // and `prl_gemm_rdna4_wmma_w64_basis_strided_8x16`.
    unsafe { dev.launch_kernel(func, dims, 0, stream, &mut params) }
}

/// Launches RDNA3 (`gfx11xx`) Wave32 basis-resident rank-128 WMMA strided `8x16` (`base_fill=+63`)
/// kernel `prl_gemm_rdna3_wmma_basis_strided_8x16` (`128x256` macro-tile, `256` th/WG, `28.5 KiB` LDS).
pub fn launch_hip_rdna3_wmma_basis_strided_8x16(
    dev: &dyn GpuDevice,
    func: FunctionHandle,
    stream: StreamHandle,
    args: &HipWmmaBasisStrided8x16Args,
) -> Result<(), HalError> {
    if args.search_m == 0
        || args.n == 0
        || args.rank != 128
        || args.k < 128
        || (args.k & 127) != 0
        || (args.row_start & 127) != 0
        || args.row_count == 0
        || args.batch_size == 0
    {
        return Err(HalError::InvalidArg(format!(
            "prl_gemm_rdna3_wmma_basis_strided_8x16 invalid args: search_m={} n={} k={} rank={} row_start={} row_count={} batch={}",
            args.search_m, args.n, args.k, args.rank, args.row_start, args.row_count, args.batch_size
        )));
    }
    let dims = LaunchDims {
        grid: [
            args.n.div_ceil(256).max(1),
            args.row_count.div_ceil(128).max(1),
            args.batch_size,
        ],
        block: [256, 1, 1],
    };
    launch_hip_wmma_basis_strided_common(dev, func, dims, stream, args)
}

/// Launches RDNA4 (`gfx12xx`) Wave64 basis-resident rank-128 WMMA strided `8x16` (`base_fill=+63`)
/// kernel `prl_gemm_rdna4_wmma_w64_basis_strided_8x16` (`256x256` macro-tile, `512` th/WG, `48.0 KiB` LDS).
pub fn launch_hip_rdna4_wmma_w64_basis_strided_8x16(
    dev: &dyn GpuDevice,
    func: FunctionHandle,
    stream: StreamHandle,
    args: &HipWmmaBasisStrided8x16Args,
) -> Result<(), HalError> {
    if args.search_m == 0
        || args.n == 0
        || args.rank != 128
        || args.k < 128
        || (args.k & 127) != 0
        || (args.row_start & 255) != 0
        || args.row_count == 0
        || args.batch_size == 0
    {
        return Err(HalError::InvalidArg(format!(
            "prl_gemm_rdna4_wmma_w64_basis_strided_8x16 invalid args: search_m={} n={} k={} rank={} row_start={} row_count={} batch={}",
            args.search_m, args.n, args.k, args.rank, args.row_start, args.row_count, args.batch_size
        )));
    }
    let dims = LaunchDims {
        grid: [
            args.n.div_ceil(256).max(1),
            args.row_count.div_ceil(256).max(1),
            args.batch_size,
        ],
        block: [512, 1, 1],
    };
    launch_hip_wmma_basis_strided_common(dev, func, dims, stream, args)
}

/// Probes whether a loaded HIP lane (`&dyn CompiledLane`) on `dev` exports all symbols required
/// for the RDNA3 (`gfx11xx`) basis-resident rank-128 WMMA strided `8x16` (`base_fill=+63`) path.
pub fn hip_lane_supports_rdna3_wmma_basis(dev: &dyn GpuDevice, lane: &dyn CompiledLane) -> bool {
    matches!(dev.identity().arch, GpuArch::AmdGfx { major: 11, .. })
        && dev
            .get_function(lane.gemm_module(), HIP_SYMBOL_RDNA3_WMMA_BASIS_STRIDED_8X16)
            .is_ok()
        && dev
            .get_function(lane.jobprep_module(), HIP_SYMBOL_GEN_BASIS_B_RDNA3_RM)
            .is_ok()
        && dev
            .get_function(lane.jobprep_module(), HIP_SYMBOL_SEEDS_PACK_A_RDNA3_RM)
            .is_ok()
        && dev
            .get_function(lane.jobprep_module(), HIP_SYMBOL_GEN_PAIRS)
            .is_ok()
        && dev
            .get_function(lane.jobprep_module(), "prl_jobprep_const_leaf_cvs")
            .is_ok()
}

/// Probes whether a loaded HIP lane (`&dyn CompiledLane`) on `dev` exports all symbols required
/// for the RDNA4 (`gfx12xx`) Wave64 basis-resident rank-128 WMMA strided `8x16` (`base_fill=+63`) path.
pub fn hip_lane_supports_rdna4_wmma_basis(dev: &dyn GpuDevice, lane: &dyn CompiledLane) -> bool {
    matches!(dev.identity().arch, GpuArch::AmdGfx { major: 12, .. })
        && dev
            .get_function(
                lane.gemm_module(),
                HIP_SYMBOL_RDNA4_WMMA_W64_BASIS_STRIDED_8X16,
            )
            .is_ok()
        && dev
            .get_function(lane.jobprep_module(), HIP_SYMBOL_GEN_BASIS_B_RDNA4_RM)
            .is_ok()
        && dev
            .get_function(lane.jobprep_module(), HIP_SYMBOL_SEEDS_PACK_A_RDNA4_RM)
            .is_ok()
        && dev
            .get_function(lane.jobprep_module(), HIP_SYMBOL_GEN_PAIRS)
            .is_ok()
        && dev
            .get_function(lane.jobprep_module(), "prl_jobprep_const_leaf_cvs")
            .is_ok()
}

/// Loaded AMD HIP `CompiledLane`.
pub struct HipLane {
    api: Arc<HipApi>,
    ordinal: c_int,
    arch: GpuArch,
    artifact_id: String,
    gemm_symbol: String,
    profile: LaneProfile,
    requires_extended_selftest: bool,
    supports_basis_gather: bool,
    supports_rdna2_strided_8x16: bool,
    supports_rdna3_wmma_packed: bool,
    supports_rdna3_wmma_basis: bool,
    supports_rdna4_wmma_packed: bool,
    supports_rdna4_wmma_basis: bool,
    jobprep_mod: ModuleHandle,
    gemm_mod: ModuleHandle,
    challenge_mod: ModuleHandle,
}

impl HipLane {
    /// Creates a 2-slot double-buffered ping-pong HIP Graph manager for this lane's device.
    pub fn create_ping_pong_graphs(&self) -> Result<HipPingPongGraphs, HalError> {
        HipPingPongGraphs::new(Arc::clone(&self.api), self.ordinal)
    }

    /// Returns `true` if this lane targets RDNA4 (`gfx12xx`).
    pub const fn is_rdna4(&self) -> bool {
        matches!(self.arch, GpuArch::AmdGfx { major: 12, .. })
    }

    /// Returns `true` if this lane supports the RDNA3 (`gfx11xx`) basis-resident rank-128 WMMA
    /// strided `8x16` (`base_fill=+63`) kernel and its rank-major jobprep generators.
    pub const fn supports_rdna3_wmma_basis(&self) -> bool {
        self.supports_rdna3_wmma_basis
    }

    /// Returns `true` if this lane supports the RDNA4 (`gfx12xx`) Wave64 basis-resident rank-128
    /// WMMA strided `8x16` (`base_fill=+63`) kernel and its rank-major jobprep generators.
    pub const fn supports_rdna4_wmma_basis(&self) -> bool {
        self.supports_rdna4_wmma_basis
    }
}

impl CompiledLane for HipLane {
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
        TileDispatchConfig {
            slice_rows: 1024.min(params.m),
            batch_slices: 2,
            block_threads: 256,
            // All HIP NoisyGEMM kernels allocate static `__shared__` LDS only (0 B dynamic).
            shared_mem_bytes: 0,
            a_band_bytes: 64 * 1024 * 1024,
        }
    }

    fn macro_tile_dims(&self, tile_h: u32, tile_w: u32) -> (u32, u32) {
        if self.is_rdna4() {
            match (tile_h, tile_w) {
                (16, 16) | (8, 16) | (8, 32) => (128, 256),
                (16, 12) => (128, 192),
                _ => (tile_h, tile_w),
            }
        } else {
            // RDNA2 (`dot4`) and RDNA3 (`wmma`) share `128x128` (`16x16`, `8x16`, `8x32`)
            // and `128x96` (`16x12`) macro-tiles.
            match (tile_h, tile_w) {
                (16, 16) | (8, 16) | (8, 32) => (128, 128),
                (16, 12) => (128, 96),
                _ => (tile_h, tile_w),
            }
        }
    }

    fn supports_basis_gather(&self) -> bool {
        self.supports_basis_gather
    }

    fn supports_rdna2_strided_8x16(&self) -> bool {
        self.supports_rdna2_strided_8x16
    }

    fn supports_rdna3_wmma_packed(&self) -> bool {
        self.supports_rdna3_wmma_packed
    }

    fn supports_rdna3_wmma_basis(&self) -> bool {
        self.supports_rdna3_wmma_basis
    }

    fn supports_rdna4_wmma_packed(&self) -> bool {
        self.supports_rdna4_wmma_packed
    }

    fn supports_rdna4_wmma_basis(&self) -> bool {
        self.supports_rdna4_wmma_basis
    }

    fn supports_rdna4_variants(&self) -> bool {
        self.is_rdna4()
    }

    fn build_execution_graph(
        &self,
        spec: &GraphBuildSpec,
    ) -> Result<Box<dyn ExecutionGraph>, HalError> {
        let g = HipExecutionGraph::new(Arc::clone(&self.api), self.ordinal, *spec)?;
        Ok(Box::new(g))
    }
}

/// Normalizes `hipDeviceProp_t::multiProcessorCount` to logical CU count when KFD sysfs is
/// unavailable (Windows Adrenalin HIP). On RDNA2/3/4 (`gfx10xx`–`gfx12xx`), HIP reports
/// Workgroup Processor (WGP) count in WGP mode (2 logical CUs per WGP).
fn normalize_hip_cu_count(arch: GpuArch, raw_mp_count: u32) -> u32 {
    match arch {
        GpuArch::AmdGfx { major: 10..=12, .. } => raw_mp_count.saturating_mul(2),
        _ => raw_mp_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_hip_cu_count_scales_rdna_wgp_mode() {
        // RDNA2 (RX 6700 XT gfx1031): 20 WGPs -> 40 logical CUs
        assert_eq!(
            normalize_hip_cu_count(
                GpuArch::AmdGfx {
                    major: 10,
                    minor: 3,
                    stepping: 1
                },
                20
            ),
            40
        );
        // RDNA3 (gfx1100): 48 WGPs -> 96 logical CUs
        assert_eq!(
            normalize_hip_cu_count(
                GpuArch::AmdGfx {
                    major: 11,
                    minor: 0,
                    stepping: 0
                },
                48
            ),
            96
        );
        // RDNA4 (gfx1201): 32 WGPs -> 64 logical CUs
        assert_eq!(
            normalize_hip_cu_count(
                GpuArch::AmdGfx {
                    major: 12,
                    minor: 0,
                    stepping: 1
                },
                32
            ),
            64
        );
        // Pre-RDNA / CDNA (gfx90a) and unknown arch remain unchanged
        assert_eq!(
            normalize_hip_cu_count(
                GpuArch::AmdGfx {
                    major: 9,
                    minor: 0,
                    stepping: 10
                },
                104
            ),
            104
        );
        assert_eq!(
            normalize_hip_cu_count(
                GpuArch::AmdGfx {
                    major: 0,
                    minor: 0,
                    stepping: 0
                },
                20
            ),
            20
        );
    }

    #[test]
    fn query_hip_device_props_matches_live_amd_gpu() {
        let backend = match HipBackend::load() {
            Ok(b) => b,
            Err(HalError::DriverMissing(_)) | Err(HalError::PermissionDenied(_)) => return,
            Err(e) => panic!("unexpected HipBackend::load error: {e}"),
        };
        let devs = backend.enumerate_devices().expect("enumerate_devices");
        if devs.is_empty() {
            return;
        }
        let props = backend
            .query_hip_device_props(0)
            .expect("hipGetDevicePropertiesR0600 should return valid properties");
        let (name, arch_opt, vram_bytes, cu_count, _l2) = props;
        assert!(!name.is_empty(), "device name must not be empty");
        assert!(vram_bytes > 0, "totalGlobalMem must be > 0");
        assert!(cu_count > 0, "multiProcessorCount must be > 0");
        let arch = arch_opt.expect("gcnArchName should parse into GpuArch::AmdGfx");
        if let Some(kfd) = backend
            .kfd_nodes()
            .iter()
            .find(|n| n.pci_bdf == devs[0].pci_bdf)
        {
            assert_eq!(arch, kfd.arch, "HIP gcnArchName must match KFD gfx target");
        }
    }

    #[test]
    fn hip_rdna4_variants_and_macro_tile_dims_contract() {
        assert_eq!(rdna2_basis_macro_tile_dims(16, 16), Some((128, 128)));
        assert_eq!(rdna2_basis_macro_tile_dims(8, 16), Some((128, 128)));
        assert_eq!(rdna2_basis_macro_tile_dims(8, 32), Some((128, 128)));
        assert_eq!(rdna2_basis_macro_tile_dims(16, 12), Some((128, 96)));
        assert_eq!(rdna2_basis_macro_tile_dims(2, 64), None);

        assert_eq!(HipRdna4Variant::Standard.block_threads(), 256);
        assert_eq!(HipRdna4Variant::Lean.block_threads(), 128);
        assert_eq!(HipRdna4Variant::Wave64.block_threads(), 512);
        assert_eq!(HipRdna4Variant::Standard.macro_tile_dims(16, 16), (128, 256));
        assert_eq!(HipRdna4Variant::Standard.macro_tile_dims(16, 12), (128, 192));
        assert_eq!(HipRdna4Variant::Lean.macro_tile_dims(8, 16), (64, 128));
        assert_eq!(HipRdna4Variant::Wave64.macro_tile_dims(8, 32), (128, 256));

        // Ensure multi-symbol sorted RDNA2 entry still selects 19-arg dense symbol as primary.
        let entry = crate::bundle::BundleEntry {
            artifact_id: "amd-gfx1031-gemm-dot4-v1".into(),
            vendor: Vendor::Amd,
            arch: "gfx1031".into(),
            role: BundleRole::NoisyGemm,
            profile: "standard".into(),
            format: crate::bundle::BundleFormat::HsacoElf,
            elf_machine: 224,
            min_driver: "6.2".into(),
            offset: 0,
            length: 0,
            sha256: String::new(),
            symbols: vec![
                HIP_SYMBOL_RDNA2_BASIS_SLICE.into(),
                HIP_SYMBOL_RDNA2_DENSE_SLICE.into(),
            ],
        };
        assert_eq!(
            resolve_primary_hip_gemm_symbol(&entry),
            HIP_SYMBOL_RDNA2_DENSE_SLICE
        );
    }

    #[test]
    fn rdna34_basis_buffer_sizes_and_launch_wrappers() {
        use crate::mock::MockBackend;

        // Canonical Pearl V2 geometry: M=4096, N=262144, rank=128
        assert_eq!(rdna3_basis_b_rm_bytes(262_144, 128), 32 * 1024 * 1024);
        assert_eq!(rdna3_basis_a_rm_bytes(4096, 128, 1), 512 * 1024);
        assert_eq!(rdna3_basis_a_rm_bytes(4096, 128, 4), 2 * 1024 * 1024);
        assert_eq!(rdna4_basis_b_rm_bytes(262_144, 128), 32 * 1024 * 1024);
        assert_eq!(rdna4_basis_a_rm_bytes(4096, 128, 1), 512 * 1024);
        assert_eq!(rdna4_basis_a_rm_bytes(4096, 128, 4), 2 * 1024 * 1024);

        // Non-multiple rounding edges
        assert_eq!(rdna3_basis_b_rm_bytes(33, 128), 2 * 4096);
        assert_eq!(rdna3_basis_a_rm_bytes(129, 128, 2), 2 * 2 * 16_384);
        assert_eq!(rdna4_basis_b_rm_bytes(65, 128), 2 * 8192);
        assert_eq!(rdna4_basis_a_rm_bytes(257, 128, 2), 2 * 2 * 32_768);

        // Multi-symbol RDNA3 and RDNA4 entries preserve 19-arg dense symbol as primary.
        for (arch, syms) in [
            (
                "gfx1102",
                vec![
                    HIP_SYMBOL_RDNA34_WMMA_SLICE.to_string(),
                    HIP_SYMBOL_RDNA3_WMMA_BASIS_STRIDED_8X16.to_string(),
                    HIP_SYMBOL_RDNA3_WMMA_STRIDED_8X16.to_string(),
                ],
            ),
            (
                "gfx1200",
                vec![
                    HIP_SYMBOL_RDNA34_WMMA_SLICE.to_string(),
                    HIP_SYMBOL_RDNA4_LEAN_SLICE.to_string(),
                    HIP_SYMBOL_RDNA4_WMMA_W64_BASIS_STRIDED_8X16.to_string(),
                    HIP_SYMBOL_RDNA4_WMMA_W64_STRIDED_8X16.to_string(),
                    HIP_SYMBOL_RDNA4_WAVE64_SLICE.to_string(),
                ],
            ),
        ] {
            let entry = crate::bundle::BundleEntry {
                artifact_id: format!("amd-{arch}-gemm-wmma-v1"),
                vendor: Vendor::Amd,
                arch: arch.into(),
                role: BundleRole::NoisyGemm,
                profile: "standard".into(),
                format: crate::bundle::BundleFormat::HsacoElf,
                elf_machine: 224,
                min_driver: "6.2".into(),
                offset: 0,
                length: 0,
                sha256: String::new(),
                symbols: syms,
            };
            assert_eq!(
                resolve_primary_hip_gemm_symbol(&entry),
                HIP_SYMBOL_RDNA34_WMMA_SLICE
            );
        }

        // Verify all 6 launch wrappers on MockBackend (symbols, dims, param counts, and validation).
        let launches: Arc<Mutex<Vec<(String, LaunchDims, usize)>>> =
            Arc::new(Mutex::new(Vec::new()));
        let launches_cb = Arc::clone(&launches);
        let backend = MockBackend::single_rx6700xt().with_kernel_hook(Arc::new(
            move |sym, dims, params| {
                launches_cb
                    .lock()
                    .unwrap()
                    .push((sym.to_string(), dims, params.len()));
                Ok(())
            },
        ));
        let id = &backend.enumerate_devices().unwrap()[0];
        let dev = backend.open_device(id).unwrap();
        let stream = dev.create_stream(StreamPriority::High).unwrap();
        let jobprep_mod = dev.load_module_bytes(b"mock-jobprep").unwrap();
        let gemm_mod = dev.load_module_bytes(b"mock-gemm").unwrap();

        let key_buf = DeviceBuf { ptr: 0x1000, bytes: 32 };
        let b3_buf = DeviceBuf {
            ptr: 0x2000,
            bytes: rdna3_basis_b_rm_bytes(262_144, 128),
        };
        let b4_buf = DeviceBuf {
            ptr: 0x3000,
            bytes: rdna4_basis_b_rm_bytes(262_144, 128),
        };
        let a3_buf = DeviceBuf {
            ptr: 0x4000,
            bytes: rdna3_basis_a_rm_bytes(4096, 128, 2),
        };
        let a4_buf = DeviceBuf {
            ptr: 0x5000,
            bytes: rdna4_basis_a_rm_bytes(4096, 128, 2),
        };
        let pairs_buf = DeviceBuf {
            ptr: 0x6000,
            bytes: 2 * 8192 * 2,
        };

        // Validation error paths
        assert!(matches!(
            launch_hip_gen_basis_b_rdna3_rm(dev.as_ref(), jobprep_mod, stream, key_buf, 256, 64, b3_buf),
            Err(HalError::InvalidArg(_))
        ));
        assert!(matches!(
            launch_hip_gen_basis_b_rdna3_rm(
                dev.as_ref(),
                jobprep_mod,
                stream,
                key_buf,
                256,
                128,
                DeviceBuf { ptr: 0x2000, bytes: 1024 }
            ),
            Err(HalError::InvalidArg(_))
        ));
        assert!(matches!(
            launch_hip_gen_basis_b_rdna4_rm(dev.as_ref(), jobprep_mod, stream, key_buf, 256, 256, b4_buf),
            Err(HalError::InvalidArg(_))
        ));
        assert!(matches!(
            launch_hip_seeds_pack_a_rdna3_rm(
                dev.as_ref(),
                jobprep_mod,
                stream,
                key_buf,
                4096,
                8192,
                128,
                0,
                Some(a3_buf),
                Some(pairs_buf),
            ),
            Err(HalError::InvalidArg(_))
        ));
        assert!(matches!(
            launch_hip_seeds_pack_a_rdna4_rm(
                dev.as_ref(),
                jobprep_mod,
                stream,
                key_buf,
                4096,
                8192,
                128,
                2,
                Some(DeviceBuf { ptr: 0x5000, bytes: 1024 }),
                Some(pairs_buf),
            ),
            Err(HalError::InvalidArg(_))
        ));

        // Happy paths for all 4 jobprep basis generators
        launch_hip_gen_basis_b_rdna3_rm(
            dev.as_ref(),
            jobprep_mod,
            stream,
            key_buf,
            262_144,
            128,
            b3_buf,
        )
        .unwrap();
        launch_hip_seeds_pack_a_rdna3_rm(
            dev.as_ref(),
            jobprep_mod,
            stream,
            key_buf,
            4096,
            8192,
            128,
            2,
            Some(a3_buf),
            Some(pairs_buf),
        )
        .unwrap();
        launch_hip_gen_basis_b_rdna4_rm(
            dev.as_ref(),
            jobprep_mod,
            stream,
            key_buf,
            262_144,
            128,
            b4_buf,
        )
        .unwrap();
        launch_hip_seeds_pack_a_rdna4_rm(
            dev.as_ref(),
            jobprep_mod,
            stream,
            key_buf,
            4096,
            8192,
            128,
            2,
            Some(a4_buf),
            Some(pairs_buf),
        )
        .unwrap();

        // Happy + invalid paths for both GEMM basis kernels
        let f3 = dev
            .get_function(gemm_mod, HIP_SYMBOL_RDNA3_WMMA_BASIS_STRIDED_8X16)
            .unwrap();
        let f4 = dev
            .get_function(gemm_mod, HIP_SYMBOL_RDNA4_WMMA_W64_BASIS_STRIDED_8X16)
            .unwrap();
        let mut gemm_args = HipWmmaBasisStrided8x16Args {
            basis_a_rm_ptr: a3_buf.ptr,
            pairs_a_ptr: pairs_buf.ptr,
            basis_b_rm_ptr: b3_buf.ptr,
            pairs_b_ptr: pairs_buf.ptr,
            a_noise_seeds_ptr: key_buf.ptr,
            bound_le_ptr: key_buf.ptr,
            nonces_ptr: 0,
            search_m: 4096,
            n: 262_144,
            k: 8192,
            rank: 128,
            row_start: 0,
            row_count: 4096,
            batch_size: 2,
            base_nonce: 100,
            job_gen: 7,
            cancel_epoch_ptr: 0,
            expected_epoch: 0,
            hit_ring_ptr: 0x7000,
            hit_count_ptr: 0x8000,
            hit_ring_cap: 64,
        };
        launch_hip_rdna3_wmma_basis_strided_8x16(dev.as_ref(), f3, stream, &gemm_args).unwrap();
        launch_hip_rdna4_wmma_w64_basis_strided_8x16(dev.as_ref(), f4, stream, &gemm_args).unwrap();

        // RDNA4 rejects row_start misaligned to 256, while RDNA3 accepts multiple of 128.
        gemm_args.row_start = 128;
        assert!(matches!(
            launch_hip_rdna4_wmma_w64_basis_strided_8x16(dev.as_ref(), f4, stream, &gemm_args),
            Err(HalError::InvalidArg(_))
        ));
        gemm_args.row_start = 64;
        assert!(matches!(
            launch_hip_rdna3_wmma_basis_strided_8x16(dev.as_ref(), f3, stream, &gemm_args),
            Err(HalError::InvalidArg(_))
        ));
        gemm_args.row_start = 0;
        gemm_args.k = 192;
        assert!(matches!(
            launch_hip_rdna3_wmma_basis_strided_8x16(dev.as_ref(), f3, stream, &gemm_args),
            Err(HalError::InvalidArg(_))
        ));
        assert!(matches!(
            launch_hip_rdna4_wmma_w64_basis_strided_8x16(dev.as_ref(), f4, stream, &gemm_args),
            Err(HalError::InvalidArg(_))
        ));

        let rec = launches.lock().unwrap();
        assert_eq!(rec.len(), 6);
        assert_eq!(
            rec[0],
            (
                HIP_SYMBOL_GEN_BASIS_B_RDNA3_RM.to_string(),
                LaunchDims::linear(4096, 256),
                4
            )
        );
        // 4096/128 = 32 M-tiles + ceil(ceil(8192/8)/256) = 4 pair WGs = 36
        assert_eq!(
            rec[1],
            (
                HIP_SYMBOL_SEEDS_PACK_A_RDNA3_RM.to_string(),
                LaunchDims {
                    grid: [36, 1, 2],
                    block: [256, 1, 1],
                },
                6
            )
        );
        assert_eq!(
            rec[2],
            (
                HIP_SYMBOL_GEN_BASIS_B_RDNA4_RM.to_string(),
                LaunchDims::linear(4096, 256),
                4
            )
        );
        // 4096/256 = 16 M-tiles + 4 pair WGs = 20
        assert_eq!(
            rec[3],
            (
                HIP_SYMBOL_SEEDS_PACK_A_RDNA4_RM.to_string(),
                LaunchDims {
                    grid: [20, 1, 2],
                    block: [256, 1, 1],
                },
                6
            )
        );
        assert_eq!(
            rec[4],
            (
                HIP_SYMBOL_RDNA3_WMMA_BASIS_STRIDED_8X16.to_string(),
                LaunchDims {
                    grid: [1024, 32, 2],
                    block: [256, 1, 1],
                },
                21
            )
        );
        assert_eq!(
            rec[5],
            (
                HIP_SYMBOL_RDNA4_WMMA_W64_BASIS_STRIDED_8X16.to_string(),
                LaunchDims {
                    grid: [1024, 16, 2],
                    block: [512, 1, 1],
                },
                21
            )
        );
    }

    #[test]
    #[ignore = "requires live AMD RX 6700 XT (gfx1031) + TOMINER_BUNDLE_PATH"]
    fn live_rdna2_basis_gather_parity_graphs_and_benchmark() {
        use std::collections::BTreeMap;
        use std::path::PathBuf;
        use std::time::Instant;
        use crate::device::HitRecord;

        let bundle_path = std::env::var("TOMINER_BUNDLE_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("target/prlkb/tominer-hip.prlkb"));
        let bundle = VerifiedBundle::from_file(&bundle_path)
            .unwrap_or_else(|e| panic!("failed to load {}: {e}", bundle_path.display()));
        let backend = HipBackend::load().expect("HipBackend::load");
        let devs = backend.enumerate_devices().expect("enumerate_devices");
        let gpu = devs.first().expect("expected AMD GPU");
        let dev = HipDevice::new(Arc::clone(&backend.api), gpu.clone()).expect("HipDevice::new");
        let hi = dev.create_stream(StreamPriority::High).expect("hi stream");
        let lo = dev.create_stream(StreamPriority::Low).expect("lo stream");
        let clock = dev.probe_loaded_clocks(hi).unwrap_or_default();
        let lane = dev.load_lane(&bundle, clock, None).expect("load_lane");

        let dense_fn = dev
            .get_function(lane.gemm_module(), HIP_SYMBOL_RDNA2_DENSE_SLICE)
            .expect("dense fn");
        let basis_fn = dev
            .get_function(lane.gemm_module(), HIP_SYMBOL_RDNA2_BASIS_SLICE)
            .expect("basis fn");
        let gen_perm_fn = dev
            .get_function(lane.jobprep_module(), "prl_jobprep_gen_perm")
            .expect("gen_perm");
        let expand_fn = dev
            .get_function(lane.jobprep_module(), "prl_jobprep_expand_noise")
            .expect("expand_noise");

        // Deterministic seeds & max bound (emit every tile to verify 100% bit-exact parity).
        let seed_a_bytes: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(13).wrapping_add(7));
        let seed_b_bytes: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(29).wrapping_add(3));
        let max_bound_bytes = [0xFFu8; 32];

        let seed_a_buf = dev.alloc_device(32, 64).unwrap();
        let seed_b_buf = dev.alloc_device(32, 64).unwrap();
        let bound_buf = dev.alloc_device(32, 64).unwrap();
        dev.memcpy_htod(seed_a_buf, &seed_a_bytes).unwrap();
        dev.memcpy_htod(seed_b_buf, &seed_b_bytes).unwrap();
        dev.memcpy_htod(bound_buf, &max_bound_bytes).unwrap();

        // 1. Verify 100% bit-exact parity between dense macro-tile and basis-gather across all 4 shapes.
        let shapes: [(u32, u32, u32, u32); 4] = [
            (16, 16, 128, 256),
            (8, 16, 128, 256),
            (8, 32, 128, 256),
            (16, 12, 128, 192),
        ];
        let k: u32 = 2048;
        let rank: u32 = 128;

        for (tile_h, tile_w, m, n) in shapes {
            let expected_tiles = ((m / tile_h) * (n / tile_w)) as usize;
            let ring_cap = (expected_tiles as u32) + 16;
            let ring_bytes = (ring_cap as usize) * std::mem::size_of::<HitRecord>();

            let perm_a = dev.alloc_device((k as usize) * 8, 64).unwrap();
            let perm_b = dev.alloc_device((k as usize) * 8, 64).unwrap();
            let dense_a = dev.alloc_device((m as usize) * (k as usize), 256).unwrap();
            let dense_b = dev.alloc_device((n as usize) * (k as usize), 256).unwrap();
            let basis_a = dev.alloc_device((m as usize) * (rank as usize), 256).unwrap();
            let basis_b = dev.alloc_device((n as usize) * (rank as usize), 256).unwrap();
            let pairs_a = dev.alloc_device((k as usize) * 2, 64).unwrap();
            let pairs_b = dev.alloc_device((k as usize) * 2, 64).unwrap();
            let ring_dense = dev.alloc_device(ring_bytes, 256).unwrap();
            let ring_basis = dev.alloc_device(ring_bytes, 256).unwrap();
            let cnt_dense = dev.alloc_device(4, 64).unwrap();
            let cnt_basis = dev.alloc_device(4, 64).unwrap();

            // Build dense A & B via existing jobprep kernels
            for (key_buf, is_b, perm_buf, out_buf, rows) in [
                (seed_a_buf, 0u32, perm_a, dense_a, m),
                (seed_b_buf, 1u32, perm_b, dense_b, n),
            ] {
                let mut p_key = key_buf.ptr;
                let mut p_isb = is_b;
                let mut p_k = k;
                let mut p_r = rank;
                let mut p_out = perm_buf.ptr;
                let mut gp_args: [*mut c_void; 5] = [
                    (&mut p_key as *mut u64).cast(),
                    (&mut p_isb as *mut u32).cast(),
                    (&mut p_k as *mut u32).cast(),
                    (&mut p_r as *mut u32).cast(),
                    (&mut p_out as *mut u64).cast(),
                ];
                let gx = k.div_ceil(8).div_ceil(256).max(1);
                // SAFETY: matches `prl_jobprep_gen_perm`.
                unsafe {
                    dev.launch_kernel(gen_perm_fn, LaunchDims::linear(gx, 256), 0, hi, &mut gp_args)
                        .unwrap();
                }

                let mut e_key = key_buf.ptr;
                let mut e_isb = is_b;
                let mut e_perm = perm_buf.ptr;
                let mut e_rows = rows;
                let mut e_k = k;
                let mut e_r = rank;
                let mut e_out = out_buf.ptr;
                let mut ex_args: [*mut c_void; 7] = [
                    (&mut e_key as *mut u64).cast(),
                    (&mut e_isb as *mut u32).cast(),
                    (&mut e_perm as *mut u64).cast(),
                    (&mut e_rows as *mut u32).cast(),
                    (&mut e_k as *mut u32).cast(),
                    (&mut e_r as *mut u32).cast(),
                    (&mut e_out as *mut u64).cast(),
                ];
                // SAFETY: matches `prl_jobprep_expand_noise`.
                unsafe {
                    dev.launch_kernel(expand_fn, LaunchDims::linear(rows, 256), 0, hi, &mut ex_args)
                        .unwrap();
                }
            }

            // Build rank-128 basis A, B & compact pairs via new P1-1 kernels
            launch_hip_gen_basis_b(&dev, lane.jobprep_module(), hi, seed_b_buf, n, rank, basis_b).unwrap();
            launch_hip_gen_pairs(&dev, lane.jobprep_module(), hi, seed_b_buf, true, k, rank, pairs_b).unwrap();
            launch_hip_seeds_pack_a(
                &dev,
                lane.jobprep_module(),
                hi,
                seed_a_buf,
                m,
                k,
                rank,
                Some(basis_a),
                Some(pairs_a),
            )
            .unwrap();

            // Launch dense macro-tile kernel
            dev.memset_d32_async(cnt_dense, 0, 1, hi).unwrap();
            let (mh, mw) = lane.macro_tile_dims(tile_h, tile_w);
            let mut d_na = dense_a.ptr;
            let mut d_nb = dense_b.ptr;
            let mut d_sa = seed_a_buf.ptr;
            let mut d_bd = bound_buf.ptr;
            let mut d_m = m;
            let mut d_n = n;
            let mut d_k = k;
            let mut d_r = rank;
            let mut d_th = tile_h;
            let mut d_tw = tile_w;
            let mut d_rs = 0u32;
            let mut d_rc = m;
            let mut d_nonce = 77u64;
            let mut d_jgen = 1u64;
            let mut d_cptr = 0u64;
            let mut d_ce = 0u32;
            let mut d_ring = ring_dense.ptr;
            let mut d_cnt = cnt_dense.ptr;
            let mut d_cap = ring_cap;
            let mut d_args: [*mut c_void; 19] = [
                (&mut d_na as *mut u64).cast(),
                (&mut d_nb as *mut u64).cast(),
                (&mut d_sa as *mut u64).cast(),
                (&mut d_bd as *mut u64).cast(),
                (&mut d_m as *mut u32).cast(),
                (&mut d_n as *mut u32).cast(),
                (&mut d_k as *mut u32).cast(),
                (&mut d_r as *mut u32).cast(),
                (&mut d_th as *mut u32).cast(),
                (&mut d_tw as *mut u32).cast(),
                (&mut d_rs as *mut u32).cast(),
                (&mut d_rc as *mut u32).cast(),
                (&mut d_nonce as *mut u64).cast(),
                (&mut d_jgen as *mut u64).cast(),
                (&mut d_cptr as *mut u64).cast(),
                (&mut d_ce as *mut u32).cast(),
                (&mut d_ring as *mut u64).cast(),
                (&mut d_cnt as *mut u64).cast(),
                (&mut d_cap as *mut u32).cast(),
            ];
            let dense_dims = LaunchDims {
                grid: [n.div_ceil(mw), m.div_ceil(mh), 1],
                block: [256, 1, 1],
            };
            // SAFETY: matches 19-arg `prl_gemm_rdna2_dot4_slice`.
            unsafe {
                dev.launch_kernel(dense_fn, dense_dims, 0, hi, &mut d_args).unwrap();
            }

            // Launch basis-gather kernel
            dev.memset_d32_async(cnt_basis, 0, 1, hi).unwrap();
            let b_args = HipBasisSliceArgs {
                basis_a_ptr: basis_a.ptr,
                pairs_a_ptr: pairs_a.ptr,
                basis_b_ptr: basis_b.ptr,
                pairs_b_ptr: pairs_b.ptr,
                a_noise_seed_ptr: seed_a_buf.ptr,
                bound_le_ptr: bound_buf.ptr,
                search_m: m,
                n,
                k,
                rank,
                tile_h,
                tile_w,
                row_start: 0,
                row_count: m,
                nonce: 77,
                job_gen: 1,
                cancel_epoch_ptr: 0,
                expected_epoch: 0,
                hit_ring_ptr: ring_basis.ptr,
                hit_count_ptr: cnt_basis.ptr,
                hit_ring_cap: ring_cap,
            };
            launch_hip_basis_slice(&dev, basis_fn, hi, &b_args).unwrap();
            dev.stream_synchronize(hi).unwrap();

            let read_hits = |cnt_buf: DeviceBuf, ring_buf: DeviceBuf| -> BTreeMap<(u32, u32), ([u8; 32], [i32; 8])> {
                let mut cb = [0u8; 4];
                dev.memcpy_dtoh(&mut cb, cnt_buf).unwrap();
                let count = u32::from_le_bytes(cb) as usize;
                assert_eq!(count, expected_tiles, "tile {tile_h}x{tile_w} hit count mismatch");
                let mut raw = vec![0u8; count * std::mem::size_of::<HitRecord>()];
                dev.memcpy_dtoh(&mut raw, ring_buf).unwrap();
                let mut map = BTreeMap::new();
                for chunk in raw.chunks_exact(std::mem::size_of::<HitRecord>()) {
                    // SAFETY: `HitRecord` is `#[repr(C)]` POD of 96 bytes.
                    let rec: HitRecord = unsafe { ptr::read_unaligned(chunk.as_ptr().cast()) };
                    map.insert((rec.tile_row, rec.tile_col), (rec.ticket_digest, rec.sample_words));
                }
                map
            };

            let dense_map = read_hits(cnt_dense, ring_dense);
            let basis_map = read_hits(cnt_basis, ring_basis);
            assert_eq!(dense_map.len(), expected_tiles);
            assert_eq!(
                dense_map, basis_map,
                "BIT-EXACT parity mismatch between dense macro-tile and basis-gather for {tile_h}x{tile_w}!"
            );
            eprintln!(
                "[live_rdna2_basis] {tile_h}x{tile_w} ({m}x{n}x{k}): 100% BIT-EXACT ({expected_tiles}/{expected_tiles} tiles identical)"
            );

            for buf in [
                perm_a, perm_b, dense_a, dense_b, basis_a, basis_b, pairs_a, pairs_b, ring_dense,
                ring_basis, cnt_dense, cnt_basis,
            ] {
                dev.free_device(buf).unwrap();
            }
        }

        // 2. Ping-pong HIP Graph capture/upload/launch + sustained RX 6700 XT TH/s benchmark
        let zero_bound = [0u8; 32];
        dev.memcpy_htod(bound_buf, &zero_bound).unwrap();
        let bench_ring = dev.alloc_device(64 * std::mem::size_of::<HitRecord>(), 256).unwrap();
        let bench_cnt = dev.alloc_device(4, 64).unwrap();

        for (label, bm, bn, bk, th, tw) in [
            ("Basis 4096x32768x4096 16x16", 4096u32, 32768u32, 4096u32, 16u32, 16u32),
            ("Basis 4096x262144x8192 16x16", 4096u32, 262144u32, 8192u32, 16u32, 16u32),
            ("Basis 4096x262144x8192 8x16", 4096u32, 262144u32, 8192u32, 8u32, 16u32),
        ] {
            let ba = dev.alloc_device((bm as usize) * 128, 256).unwrap();
            let bb = dev.alloc_device((bn as usize) * 128, 256).unwrap();
            let pa = dev.alloc_device((bk as usize) * 2, 64).unwrap();
            let pb = dev.alloc_device((bk as usize) * 2, 64).unwrap();

            launch_hip_gen_basis_b(&dev, lane.jobprep_module(), hi, seed_b_buf, bn, 128, bb).unwrap();
            launch_hip_gen_pairs(&dev, lane.jobprep_module(), hi, seed_b_buf, true, bk, 128, pb).unwrap();
            launch_hip_seeds_pack_a(&dev, lane.jobprep_module(), hi, seed_a_buf, bm, bk, 128, Some(ba), Some(pa)).unwrap();
            dev.stream_synchronize(hi).unwrap();

            let mut pp = dev.create_ping_pong_graphs().expect("create_ping_pong_graphs");
            let args = HipBasisSliceArgs {
                basis_a_ptr: ba.ptr,
                pairs_a_ptr: pa.ptr,
                basis_b_ptr: bb.ptr,
                pairs_b_ptr: pb.ptr,
                a_noise_seed_ptr: seed_a_buf.ptr,
                bound_le_ptr: bound_buf.ptr,
                search_m: bm,
                n: bn,
                k: bk,
                rank: 128,
                tile_h: th,
                tile_w: tw,
                row_start: 0,
                row_count: bm,
                nonce: 1,
                job_gen: 1,
                cancel_epoch_ptr: pp.cancel_epoch_device_ptr(),
                expected_epoch: 0,
                hit_ring_ptr: bench_ring.ptr,
                hit_count_ptr: bench_cnt.ptr,
                hit_ring_cap: 64,
            };

            // Capture slot 0 & slot 1 with ping-pong graph helper
            for slot in 0..2 {
                pp.capture_slot(slot, hi, || {
                    dev.memset_d32_async(bench_cnt, 0, 1, hi)?;
                    launch_hip_basis_slice(&dev, basis_fn, hi, &args)
                })
                .expect("capture_slot");
                assert!(pp.slot_ready(slot));
            }
            // Warmup
            pp.launch_slot(0, hi).unwrap();
            dev.stream_synchronize(hi).unwrap();

            let iters = if bn >= 262144 { 4u64 } else { 32u64 };
            let t0 = Instant::now();
            for i in 0..iters {
                pp.launch_slot((i & 1) as usize, hi).unwrap();
            }
            dev.stream_synchronize(hi).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let macs = (iters as f64) * (bm as f64) * (bn as f64) * (bk as f64);
            let ths = macs / dt / 1.0e12;
            eprintln!(
                "[live_rdna2_basis] BENCH {label}: {ths:.2} TH/s ({iters} iters in {dt:.3}s, U_B={} MiB)",
                (bn as usize * 128) / (1024 * 1024)
            );
            assert!(ths > 0.0);

            for buf in [ba, bb, pa, pb] {
                dev.free_device(buf).unwrap();
            }
        }

        for buf in [seed_a_buf, seed_b_buf, bound_buf, bench_ring, bench_cnt] {
            dev.free_device(buf).unwrap();
        }
        dev.destroy_stream(lo).unwrap();
        dev.destroy_stream(hi).unwrap();
    }
}
