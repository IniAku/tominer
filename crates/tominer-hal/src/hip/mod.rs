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

use crate::bundle::{BundleRole, VerifiedBundle};
use crate::device::{
    DeviceBuf, EventHandle, FunctionHandle, GpuArch, GpuIdentity, GraphBuildSpec, LaneProfile,
    LaunchDims, MemoryClockSnapshot, ModuleHandle, PciBdf, PearlGeometry, PinnedBuf, StreamHandle,
    StreamPriority, SyncPolicy, TileDispatchConfig, Vendor,
};
use crate::error::HalError;
use crate::hip::graph::HipExecutionGraph;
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
use crate::traits::{CompiledLane, ComputeBackend, ExecutionGraph, GpuDevice, VramQuarantine};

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
        let get_props = self.api.hip_get_device_properties?;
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
    vram_check_fns: Mutex<Option<(HipFunction, HipFunction)>>,
}

// SAFETY: `HipFunction` pointers are opaque handles owned by the HIP runtime for this device;
// access is serialized via `Mutex`.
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

        let Some((write_fn, verify_fn)) = fns else {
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

        let quarantine_ops = HipQuarantineOps {
            api: Arc::clone(&api),
            device_ordinal: ordinal,
            vram_check_fns: Mutex::new(None),
        };
        let quarantine = VramQuarantineManager::new(quarantine_ops, identity.pci_bdf.to_string());

        Ok(Self {
            api,
            identity,
            ordinal,
            least_stream_prio: least,
            greatest_stream_prio: greatest,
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

    fn load_module_tracked(&self, code_obj: &[u8]) -> Result<ModuleHandle, HalError> {
        let m = self.load_module_bytes(code_obj)?;
        if let Ok(mut g) = self.loaded_modules.lock() {
            g.push(m);
        }
        Ok(m)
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
                        entry.primary_gemm_symbol("prl_gemm_rdna2_dot4_slice"),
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
                                fb_entry.primary_gemm_symbol("prl_gemm_rdna2_dot4_slice"),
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
                    fb_entry.primary_gemm_symbol("prl_gemm_rdna2_dot4_slice"),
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

        Ok(Box::new(HipLane {
            api: Arc::clone(&self.api),
            ordinal: self.ordinal,
            artifact_id,
            gemm_symbol,
            profile,
            requires_extended_selftest: extended_selftest,
            jobprep_mod,
            gemm_mod,
            challenge_mod,
        }))
    }

    fn vram_quarantine(&self) -> &dyn VramQuarantine {
        &self.quarantine
    }
}

/// Loaded AMD HIP `CompiledLane`.
pub struct HipLane {
    api: Arc<HipApi>,
    ordinal: c_int,
    artifact_id: String,
    gemm_symbol: String,
    profile: LaneProfile,
    requires_extended_selftest: bool,
    jobprep_mod: ModuleHandle,
    gemm_mod: ModuleHandle,
    challenge_mod: ModuleHandle,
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
        if tile_h == 16 && tile_w == 16 {
            if self.gemm_symbol == "prl_gemm_rdna2_dot4_slice" {
                (128, 128)
            } else {
                (64, 64)
            }
        } else {
            (tile_h, tile_w)
        }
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
}
