//! Zero-link dynamic loader for `libcuda.so.1` / `nvcuda.dll` (Doc 03 §2.2).
//!
//! Enforces `CUDA_MODULE_LOADING=LAZY` and `CUDA_DEVICE_ORDER=PCI_BUS_ID` prior to `dlopen`
//! unless `TOMINER_KEEP_CUDA_ENV=1` is set, and resolves CUDA 12.4+ graph-conditional symbols
//! optionally so CUDA 12.0–12.3 drivers operate cleanly without hard-failing.

use std::ffi::{c_int, c_void, CString, OsStr};
use std::ptr;
use std::sync::Arc;

use libloading::Library;
use tracing::debug;

use crate::cuda::sys::*;
use crate::error::HalError;

/// Pins mandatory CUDA Driver API environment variables before `dlopen` (Doc 03 §2.2).
///
/// Sets `CUDA_MODULE_LOADING=LAZY` and `CUDA_DEVICE_ORDER=PCI_BUS_ID` unless
/// `TOMINER_KEEP_CUDA_ENV=1` is explicitly present in the environment.
pub fn pin_cuda_driver_env() {
    if std::env::var_os("TOMINER_KEEP_CUDA_ENV").as_deref() == Some(OsStr::new("1")) {
        debug!("TOMINER_KEEP_CUDA_ENV=1 set; preserving caller CUDA environment");
        return;
    }

    // SAFETY: Called during single-threaded driver initialization prior to `dlopen("libcuda.so.1")`.
    // Setting these variables before the NVIDIA user-mode driver loads is required by Doc 03 §2.2
    // to guarantee lazy module loading and ascending PCI-BDF device ordering.
    unsafe {
        std::env::set_var("CUDA_MODULE_LOADING", "LAZY");
        std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    }
}

/// Resolved dynamic NVIDIA CUDA Driver API table owning the underlying `dlopen` `Library`.
pub struct CudaApi {
    // Kept alive for the entire lifetime of every resolved function pointer below.
    _lib: Arc<Library>,
    pub library_path: String,
    /// Raw driver version returned by `cuDriverGetVersion` (e.g., `12040` for CUDA 12.4).
    pub driver_version: c_int,

    // Core & Versioning
    pub cu_init: FnCuInit,
    pub cu_driver_get_version: FnCuDriverGetVersion,
    pub cu_get_proc_address: Option<FnCuGetProcAddress>,
    pub cu_get_proc_address_v2: Option<FnCuGetProcAddressV2>,

    // Device & Context
    pub cu_device_get_count: FnCuDeviceGetCount,
    pub cu_device_get: FnCuDeviceGet,
    pub cu_device_get_name: FnCuDeviceGetName,
    pub cu_device_get_uuid: FnCuDeviceGetUuid,
    pub cu_device_get_pci_bus_id: FnCuDeviceGetPciBusId,
    pub cu_device_total_mem: FnCuDeviceTotalMem,
    pub cu_device_get_attribute: FnCuDeviceGetAttribute,
    pub cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    pub cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    pub cu_ctx_set_current: FnCuCtxSetCurrent,
    pub cu_ctx_set_limit: FnCuCtxSetLimit,
    pub cu_ctx_reset_persisting_l2_cache: Option<FnCuCtxResetPersistingL2Cache>,
    pub cu_ctx_synchronize: FnCuCtxSynchronize,

    // Memory & Zero-Copy Pinned Signals
    pub cu_mem_alloc: FnCuMemAlloc,
    pub cu_mem_free: FnCuMemFree,
    pub cu_mem_get_info: FnCuMemGetInfo,
    pub cu_memset_d32: FnCuMemsetD32,
    pub cu_memset_d32_async: FnCuMemsetD32Async,
    pub cu_memset_d8_async: Option<FnCuMemsetD8Async>,
    pub cu_memcpy_htod: FnCuMemcpyHtoD,
    pub cu_memcpy_dtoh: FnCuMemcpyDtoH,
    pub cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    pub cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    pub cu_mem_host_alloc: FnCuMemHostAlloc,
    pub cu_mem_free_host: FnCuMemFreeHost,
    pub cu_mem_host_register: Option<FnCuMemHostRegister>,
    pub cu_mem_host_get_device_pointer: FnCuMemHostGetDevicePointer,
    pub cu_mem_host_unregister: Option<FnCuMemHostUnregister>,

    // Modules, Function Attributes, TMA & Direct Kernel Launch
    pub cu_module_load_data_ex: FnCuModuleLoadDataEx,
    pub cu_module_unload: FnCuModuleUnload,
    pub cu_module_get_function: FnCuModuleGetFunction,
    pub cu_func_get_attribute: Option<FnCuFuncGetAttribute>,
    pub cu_func_set_attribute: Option<FnCuFuncSetAttribute>,
    pub cu_tensor_map_encode_tiled: Option<FnCuTensorMapEncodeTiled>,
    pub cu_launch_kernel: FnCuLaunchKernel,

    // Priority Streams, L2 Policy & Events
    pub cu_ctx_get_stream_priority_range: FnCuCtxGetStreamPriorityRange,
    pub cu_stream_create_with_priority: FnCuStreamCreateWithPriority,
    pub cu_stream_destroy: FnCuStreamDestroy,
    pub cu_stream_synchronize: FnCuStreamSynchronize,
    pub cu_stream_set_attribute: Option<FnCuStreamSetAttribute>,
    pub cu_stream_wait_event: FnCuStreamWaitEvent,
    pub cu_event_create: FnCuEventCreate,
    pub cu_event_destroy: FnCuEventDestroy,
    pub cu_event_record: FnCuEventRecord,
    pub cu_event_query: FnCuEventQuery,
    pub cu_event_synchronize: FnCuEventSynchronize,

    // CUDA Graphs (12.0+) & Conditional Handles (12.4+, optional)
    pub cu_graph_create: Option<FnCuGraphCreate>,
    pub cu_graph_add_node_v2: Option<FnCuGraphAddNodeV2>,
    pub cu_graph_add_kernel_node_v2: Option<FnCuGraphAddKernelNodeV2>,
    pub cu_graph_add_kernel_node: Option<FnCuGraphAddKernelNode>,
    pub cu_graph_conditional_handle_create: Option<FnCuGraphConditionalHandleCreate>,
    pub cu_stream_begin_capture: Option<FnCuStreamBeginCapture>,
    pub cu_stream_begin_capture_to_graph: Option<FnCuStreamBeginCaptureToGraph>,
    pub cu_stream_end_capture: Option<FnCuStreamEndCapture>,
    pub cu_graph_instantiate_with_flags: Option<FnCuGraphInstantiateWithFlags>,
    pub cu_graph_upload: Option<FnCuGraphUpload>,
    pub cu_graph_launch: Option<FnCuGraphLaunch>,
    pub cu_graph_exec_destroy: Option<FnCuGraphExecDestroy>,
    pub cu_graph_destroy: Option<FnCuGraphDestroy>,
}

// SAFETY: `CudaApi` owns an `Arc<Library>` keeping the CUDA driver shared object mapped for the
// entire lifetime of all resolved C function pointers; NVIDIA Driver API entry points are safe to
// invoke from any thread once the desired `CUcontext` is current.
unsafe impl Send for CudaApi {}
// SAFETY: Sharing `&CudaApi` across threads only reads immutable function pointers backed by the
// live `Arc<Library>`.
unsafe impl Sync for CudaApi {}

impl CudaApi {
    /// Pins CUDA driver environment variables and dynamically loads `libcuda.so.1` / `nvcuda.dll`.
    pub fn load() -> Result<Arc<Self>, HalError> {
        pin_cuda_driver_env();

        #[cfg(target_os = "linux")]
        let candidates = ["libcuda.so.1", "libcuda.so"];
        #[cfg(target_os = "windows")]
        let candidates = ["nvcuda.dll"];
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let candidates: [&str; 0] = [];

        let mut last_err = String::from("unsupported OS for NVIDIA CUDA");
        for path in candidates {
            // SAFETY: Loading the system NVIDIA CUDA user-mode driver shared library via `dlopen`.
            // Every symbol is resolved individually with its exact C ABI signature before use.
            match unsafe { Library::new(path) } {
                Ok(lib) => {
                    debug!(library = path, "Loaded NVIDIA CUDA Driver API library");
                    return Self::from_library(Arc::new(lib), path.to_string());
                }
                Err(e) => {
                    last_err = format!("{path}: {e}");
                }
            }
        }

        Err(HalError::DriverMissing(format!(
            "NVIDIA CUDA driver not available ({last_err})"
        )))
    }

    /// Returns `true` when the loaded driver exposes all CUDA 12.4+ device-conditional
    /// `WHILE` graph symbols (`cuGraphConditionalHandleCreate`, `cuGraphAddNode_v2`, etc.).
    pub fn has_conditional_graph_api(&self) -> bool {
        self.cu_graph_create.is_some()
            && self.cu_graph_add_node_v2.is_some()
            && (self.cu_graph_add_kernel_node_v2.is_some()
                || self.cu_graph_add_kernel_node.is_some())
            && self.cu_graph_conditional_handle_create.is_some()
            && self.cu_graph_instantiate_with_flags.is_some()
            && self.cu_graph_launch.is_some()
            && self.cu_graph_exec_destroy.is_some()
            && self.cu_graph_destroy.is_some()
    }

    /// Returns `true` when the loaded driver supports CUDA 12.0+ stream-capture micro-batch graphs.
    pub fn has_micro_batch_graph_api(&self) -> bool {
        (self.cu_stream_begin_capture.is_some() || self.cu_stream_begin_capture_to_graph.is_some())
            && self.cu_stream_end_capture.is_some()
            && self.cu_graph_instantiate_with_flags.is_some()
            && self.cu_graph_launch.is_some()
            && self.cu_graph_exec_destroy.is_some()
            && self.cu_graph_destroy.is_some()
    }

    /// Returns `true` when the loaded driver exposes `cuGraphUpload`.
    pub fn has_graph_upload_api(&self) -> bool {
        self.cu_graph_upload.is_some()
    }

    /// Returns `true` when the loaded driver exposes Hopper/Blackwell TMA `cuTensorMapEncodeTiled`.
    pub fn has_tma_api(&self) -> bool {
        self.cu_tensor_map_encode_tiled.is_some()
    }

    /// Resolves a versioned CUDA Driver API entry point via `cuGetProcAddress_v2` /
    /// `cuGetProcAddress` when supported by the loaded driver.
    pub fn resolve_proc_address(&self, symbol: &str, cuda_version: c_int) -> Option<*mut c_void> {
        let c_name = CString::new(symbol).ok()?;
        let mut pfn: *mut c_void = ptr::null_mut();

        if let Some(get_proc_v2) = self.cu_get_proc_address_v2 {
            let mut status: c_int = 0;
            // SAFETY: `c_name` is a valid NUL-terminated C string; `pfn` and `status` are valid
            // out-pointers.
            let rc = unsafe { get_proc_v2(c_name.as_ptr(), &mut pfn, cuda_version, 0, &mut status) };
            if rc == CUDA_SUCCESS && !pfn.is_null() {
                return Some(pfn);
            }
        }

        if let Some(get_proc) = self.cu_get_proc_address {
            // SAFETY: `c_name` is a valid NUL-terminated C string; `pfn` is a valid out-pointer.
            let rc = unsafe { get_proc(c_name.as_ptr(), &mut pfn, cuda_version, 0) };
            if rc == CUDA_SUCCESS && !pfn.is_null() {
                return Some(pfn);
            }
        }

        None
    }

    /// Decodes `driver_version` (e.g. `12040`) into `(major, minor)` (e.g. `(12, 4)`).
    pub const fn driver_major_minor(&self) -> (u32, u32) {
        let v = if self.driver_version > 0 {
            self.driver_version as u32
        } else {
            0
        };
        (v / 1000, (v % 1000) / 10)
    }

    fn from_library(lib: Arc<Library>, library_path: String) -> Result<Arc<Self>, HalError> {
        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: `$name` is a NUL-terminated NVIDIA Driver API symbol with exact C ABI
                // `$ty`. The returned function pointer remains valid for the lifetime of `_lib`.
                let sym: libloading::Symbol<'_, $ty> = unsafe {
                    lib.get(concat!($name, "\0").as_bytes()).map_err(|e| {
                        HalError::DriverMissing(format!(
                            "missing required CUDA symbol '{}' in {}: {e}",
                            $name, library_path
                        ))
                    })?
                };
                *sym
            }};
        }

        macro_rules! load_sym_fallback {
            ($primary:literal, $fallback:literal, $ty:ty) => {{
                // SAFETY: Both `$primary` and `$fallback` share the exact C ABI `$ty` and stay
                // valid for the lifetime of `_lib`.
                if let Ok(sym) = unsafe { lib.get::<$ty>(concat!($primary, "\0").as_bytes()) } {
                    *sym
                } else {
                    load_sym!($fallback, $ty)
                }
            }};
        }

        macro_rules! load_opt_sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Same ABI/lifetime guarantee as `load_sym!`; gracefully returns `None`
                // on older CUDA drivers (e.g., 12.0–12.3 lacking 12.4 conditional graph APIs).
                unsafe {
                    lib.get::<$ty>(concat!($name, "\0").as_bytes())
                        .ok()
                        .map(|s| *s)
                }
            }};
        }

        let cu_init: FnCuInit = load_sym!("cuInit", FnCuInit);
        let cu_driver_get_version: FnCuDriverGetVersion =
            load_sym!("cuDriverGetVersion", FnCuDriverGetVersion);

        let mut raw_driver_ver: c_int = 0;
        // SAFETY: `raw_driver_ver` is a valid mutable `c_int` out-pointer; `cuDriverGetVersion`
        // may be called before or after `cuInit`.
        let _ = unsafe { cu_driver_get_version(&mut raw_driver_ver) };

        let cu_get_proc_address_v2 = load_opt_sym!("cuGetProcAddress_v2", FnCuGetProcAddressV2);
        let cu_get_proc_address = load_opt_sym!("cuGetProcAddress", FnCuGetProcAddress);

        let api = Self {
            driver_version: raw_driver_ver,

            cu_init,
            cu_driver_get_version,
            cu_get_proc_address,
            cu_get_proc_address_v2,

            cu_device_get_count: load_sym!("cuDeviceGetCount", FnCuDeviceGetCount),
            cu_device_get: load_sym!("cuDeviceGet", FnCuDeviceGet),
            cu_device_get_name: load_sym!("cuDeviceGetName", FnCuDeviceGetName),
            cu_device_get_uuid: load_sym_fallback!(
                "cuDeviceGetUuid_v2",
                "cuDeviceGetUuid",
                FnCuDeviceGetUuid
            ),
            cu_device_get_pci_bus_id: load_sym!("cuDeviceGetPCIBusId", FnCuDeviceGetPciBusId),
            cu_device_total_mem: load_sym_fallback!(
                "cuDeviceTotalMem_v2",
                "cuDeviceTotalMem",
                FnCuDeviceTotalMem
            ),
            cu_device_get_attribute: load_sym!("cuDeviceGetAttribute", FnCuDeviceGetAttribute),
            cu_device_primary_ctx_retain: load_sym!(
                "cuDevicePrimaryCtxRetain",
                FnCuDevicePrimaryCtxRetain
            ),
            cu_device_primary_ctx_release: load_sym_fallback!(
                "cuDevicePrimaryCtxRelease_v2",
                "cuDevicePrimaryCtxRelease",
                FnCuDevicePrimaryCtxRelease
            ),
            cu_ctx_set_current: load_sym!("cuCtxSetCurrent", FnCuCtxSetCurrent),
            cu_ctx_set_limit: load_sym!("cuCtxSetLimit", FnCuCtxSetLimit),
            cu_ctx_reset_persisting_l2_cache: load_opt_sym!(
                "cuCtxResetPersistingL2Cache",
                FnCuCtxResetPersistingL2Cache
            ),
            cu_ctx_synchronize: load_sym!("cuCtxSynchronize", FnCuCtxSynchronize),

            cu_mem_alloc: load_sym_fallback!("cuMemAlloc_v2", "cuMemAlloc", FnCuMemAlloc),
            cu_mem_free: load_sym_fallback!("cuMemFree_v2", "cuMemFree", FnCuMemFree),
            cu_mem_get_info: load_sym_fallback!("cuMemGetInfo_v2", "cuMemGetInfo", FnCuMemGetInfo),
            cu_memset_d32: load_sym_fallback!("cuMemsetD32_v2", "cuMemsetD32", FnCuMemsetD32),
            cu_memset_d32_async: load_sym!("cuMemsetD32Async", FnCuMemsetD32Async),
            cu_memset_d8_async: load_opt_sym!("cuMemsetD8Async", FnCuMemsetD8Async),
            cu_memcpy_htod: load_sym_fallback!(
                "cuMemcpyHtoD_v2",
                "cuMemcpyHtoD",
                FnCuMemcpyHtoD
            ),
            cu_memcpy_dtoh: load_sym_fallback!(
                "cuMemcpyDtoH_v2",
                "cuMemcpyDtoH",
                FnCuMemcpyDtoH
            ),
            cu_memcpy_htod_async: load_sym_fallback!(
                "cuMemcpyHtoDAsync_v2",
                "cuMemcpyHtoDAsync",
                FnCuMemcpyHtoDAsync
            ),
            cu_memcpy_dtoh_async: load_sym_fallback!(
                "cuMemcpyDtoHAsync_v2",
                "cuMemcpyDtoHAsync",
                FnCuMemcpyDtoHAsync
            ),
            cu_mem_host_alloc: load_sym!("cuMemHostAlloc", FnCuMemHostAlloc),
            cu_mem_free_host: load_sym!("cuMemFreeHost", FnCuMemFreeHost),
            cu_mem_host_register: load_opt_sym!("cuMemHostRegister_v2", FnCuMemHostRegister)
                .or_else(|| load_opt_sym!("cuMemHostRegister", FnCuMemHostRegister)),
            cu_mem_host_get_device_pointer: load_sym_fallback!(
                "cuMemHostGetDevicePointer_v2",
                "cuMemHostGetDevicePointer",
                FnCuMemHostGetDevicePointer
            ),
            cu_mem_host_unregister: load_opt_sym!("cuMemHostUnregister", FnCuMemHostUnregister),

            cu_module_load_data_ex: load_sym!("cuModuleLoadDataEx", FnCuModuleLoadDataEx),
            cu_module_unload: load_sym!("cuModuleUnload", FnCuModuleUnload),
            cu_module_get_function: load_sym!("cuModuleGetFunction", FnCuModuleGetFunction),
            cu_func_get_attribute: load_opt_sym!("cuFuncGetAttribute", FnCuFuncGetAttribute),
            cu_func_set_attribute: load_opt_sym!("cuFuncSetAttribute", FnCuFuncSetAttribute),
            cu_tensor_map_encode_tiled: load_opt_sym!(
                "cuTensorMapEncodeTiled",
                FnCuTensorMapEncodeTiled
            ),
            cu_launch_kernel: load_sym!("cuLaunchKernel", FnCuLaunchKernel),

            cu_ctx_get_stream_priority_range: load_sym!(
                "cuCtxGetStreamPriorityRange",
                FnCuCtxGetStreamPriorityRange
            ),
            cu_stream_create_with_priority: load_sym!(
                "cuStreamCreateWithPriority",
                FnCuStreamCreateWithPriority
            ),
            cu_stream_destroy: load_sym_fallback!(
                "cuStreamDestroy_v2",
                "cuStreamDestroy",
                FnCuStreamDestroy
            ),
            cu_stream_synchronize: load_sym!("cuStreamSynchronize", FnCuStreamSynchronize),
            cu_stream_set_attribute: load_opt_sym!(
                "cuStreamSetAttribute",
                FnCuStreamSetAttribute
            ),
            cu_stream_wait_event: load_sym!("cuStreamWaitEvent", FnCuStreamWaitEvent),
            cu_event_create: load_sym!("cuEventCreate", FnCuEventCreate),
            cu_event_destroy: load_sym_fallback!(
                "cuEventDestroy_v2",
                "cuEventDestroy",
                FnCuEventDestroy
            ),
            cu_event_record: load_sym!("cuEventRecord", FnCuEventRecord),
            cu_event_query: load_sym!("cuEventQuery", FnCuEventQuery),
            cu_event_synchronize: load_sym!("cuEventSynchronize", FnCuEventSynchronize),

            cu_graph_create: load_opt_sym!("cuGraphCreate", FnCuGraphCreate),
            // Strictly bind 6-arg `cuGraphAddNode_v2`; never alias 5-arg `cuGraphAddNode`.
            cu_graph_add_node_v2: load_opt_sym!("cuGraphAddNode_v2", FnCuGraphAddNodeV2),
            // Bind v2 (72-byte `CudaKernelNodeParamsV2`) and v1 (56-byte `CUDA_KERNEL_NODE_PARAMS`)
            // separately so the struct ABI always matches the invoked symbol.
            cu_graph_add_kernel_node_v2: load_opt_sym!(
                "cuGraphAddKernelNode_v2",
                FnCuGraphAddKernelNodeV2
            ),
            cu_graph_add_kernel_node: load_opt_sym!(
                "cuGraphAddKernelNode",
                FnCuGraphAddKernelNode
            ),
            cu_graph_conditional_handle_create: load_opt_sym!(
                "cuGraphConditionalHandleCreate",
                FnCuGraphConditionalHandleCreate
            ),
            cu_stream_begin_capture: load_opt_sym!(
                "cuStreamBeginCapture_v2",
                FnCuStreamBeginCapture
            )
            .or_else(|| load_opt_sym!("cuStreamBeginCapture", FnCuStreamBeginCapture)),
            cu_stream_begin_capture_to_graph: load_opt_sym!(
                "cuStreamBeginCaptureToGraph",
                FnCuStreamBeginCaptureToGraph
            ),
            cu_stream_end_capture: load_opt_sym!("cuStreamEndCapture", FnCuStreamEndCapture),
            cu_graph_instantiate_with_flags: load_opt_sym!(
                "cuGraphInstantiateWithFlags",
                FnCuGraphInstantiateWithFlags
            ),
            cu_graph_upload: load_opt_sym!("cuGraphUpload", FnCuGraphUpload),
            cu_graph_launch: load_opt_sym!("cuGraphLaunch", FnCuGraphLaunch),
            cu_graph_exec_destroy: load_opt_sym!("cuGraphExecDestroy", FnCuGraphExecDestroy),
            cu_graph_destroy: load_opt_sym!("cuGraphDestroy", FnCuGraphDestroy),

            _lib: lib,
            library_path,
        };

        Ok(Arc::new(api))
    }
}
