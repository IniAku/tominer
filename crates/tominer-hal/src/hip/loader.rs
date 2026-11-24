//! Zero-link dynamic loader for `libamdhip64.so` / `amdhip64.dll` (Doc 03 §2.3).
//!
//! Never loads `libOpenCL.so.1` or Mesa Rusticl.

use std::sync::Arc;

use libloading::Library;
use tracing::debug;

use crate::error::HalError;
use crate::hip::sys::*;

/// Resolved dynamic HIP API table owning the underlying `dlopen` `Library` handle.
pub struct HipApi {
    // Kept alive for the entire lifetime of every resolved function pointer below.
    _lib: Arc<Library>,
    pub library_path: String,

    pub hip_init: FnHipInit,
    pub hip_driver_get_version: FnHipDriverGetVersion,
    pub hip_runtime_get_version: FnHipRuntimeGetVersion,
    pub hip_get_device_count: FnHipGetDeviceCount,
    pub hip_set_device: FnHipSetDevice,
    pub hip_device_get_pci_bus_id: FnHipDeviceGetPciBusId,
    pub hip_device_get_attribute: FnHipDeviceGetAttribute,
    pub hip_device_get_name: Option<FnHipDeviceGetName>,
    pub hip_get_device_properties: FnHipGetDeviceProperties,
    pub hip_device_synchronize: FnHipDeviceSynchronize,

    pub hip_malloc: FnHipMalloc,
    pub hip_free: FnHipFree,
    pub hip_mem_get_info: FnHipMemGetInfo,
    pub hip_host_malloc: FnHipHostMalloc,
    pub hip_host_free: FnHipHostFree,
    pub hip_host_get_device_pointer: FnHipHostGetDevicePointer,

    pub hip_memset_d32_async: FnHipMemsetD32Async,
    pub hip_memcpy_htod: FnHipMemcpyHtoD,
    pub hip_memcpy_dtoh: FnHipMemcpyDtoH,
    pub hip_memcpy_htod_async: FnHipMemcpyHtoDAsync,
    pub hip_memcpy_dtoh_async: FnHipMemcpyDtoHAsync,

    pub hip_module_load_data: FnHipModuleLoadData,
    pub hip_module_unload: FnHipModuleUnload,
    pub hip_module_get_function: FnHipModuleGetFunction,
    pub hip_module_launch_kernel: FnHipModuleLaunchKernel,

    pub hip_device_get_stream_priority_range: FnHipDeviceGetStreamPriorityRange,
    pub hip_stream_create_with_priority: FnHipStreamCreateWithPriority,
    pub hip_stream_destroy: FnHipStreamDestroy,
    pub hip_stream_synchronize: FnHipStreamSynchronize,
    pub hip_stream_wait_event: FnHipStreamWaitEvent,

    pub hip_event_create_with_flags: FnHipEventCreateWithFlags,
    pub hip_event_destroy: FnHipEventDestroy,
    pub hip_event_record: FnHipEventRecord,
    pub hip_event_query: FnHipEventQuery,
    pub hip_event_synchronize: FnHipEventSynchronize,

    // Optional HIP Graph symbols (resolved gracefully if absent on older runtimes).
    pub hip_graph_create: Option<FnHipGraphCreate>,
    pub hip_graph_instantiate: Option<FnHipGraphInstantiate>,
    pub hip_graph_launch: Option<FnHipGraphLaunch>,
    pub hip_graph_upload: Option<FnHipGraphUpload>,
    pub hip_graph_exec_destroy: Option<FnHipGraphExecDestroy>,
    pub hip_graph_destroy: Option<FnHipGraphDestroy>,
    pub hip_stream_begin_capture: Option<FnHipStreamBeginCapture>,
    pub hip_stream_end_capture: Option<FnHipStreamEndCapture>,
}

// SAFETY: `HipApi` stores an `Arc<Library>` keeping the shared object mapped plus plain
// C function pointers into that library; HIP runtime entry points are thread-safe to invoke.
unsafe impl Send for HipApi {}
// SAFETY: Sharing `&HipApi` across threads only dereferences immutable function pointers
// while the `Arc<Library>` guarantees the mapped code stays valid.
unsafe impl Sync for HipApi {}

impl HipApi {
    /// Dynamically loads `libamdhip64` following the canonical platform search order.
    pub fn load() -> Result<Arc<Self>, HalError> {
        #[cfg(target_os = "linux")]
        let candidates = [
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "libamdhip64.so",
            "/opt/rocm/lib/libamdhip64.so.7",
            "/opt/rocm/lib/libamdhip64.so",
        ];
        #[cfg(target_os = "windows")]
        let candidates = ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"];
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let candidates: [&str; 0] = [];

        let mut last_err = String::from("unsupported OS for HIP");
        for path in candidates {
            // SAFETY: Loading the AMD ROCm/Adrenalin HIP runtime shared library via `dlopen`.
            // All symbols are verified individually with exact C signatures before invocation.
            match unsafe { Library::new(path) } {
                Ok(lib) => {
                    debug!(library = path, "Loaded AMD HIP runtime library");
                    return Self::from_library(Arc::new(lib), path.to_string());
                }
                Err(e) => {
                    last_err = format!("{path}: {e}");
                }
            }
        }

        Err(HalError::DriverMissing(format!(
            "AMD HIP runtime not available ({last_err})"
        )))
    }

    fn from_library(lib: Arc<Library>, library_path: String) -> Result<Arc<Self>, HalError> {
        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Symbol name is a NUL-terminated C identifier matching ROCm HIP's
                // public C ABI; the returned function pointer stays valid because `_lib: Arc<Library>`
                // is owned by `HipApi` for its entire lifetime.
                let sym: libloading::Symbol<'_, $ty> = unsafe {
                    lib.get(concat!($name, "\0").as_bytes()).map_err(|e| {
                        HalError::DriverMissing(format!(
                            "missing required HIP symbol '{}' in {}: {e}",
                            $name, library_path
                        ))
                    })?
                };
                *sym
            }};
        }

        macro_rules! load_opt_sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Same lifetime and ABI guarantee as `load_sym!`, gracefully returning
                // `None` if an older HIP runtime lacks graph symbols.
                unsafe {
                    lib.get::<$ty>(concat!($name, "\0").as_bytes())
                        .ok()
                        .map(|s| *s)
                }
            }};
        }

        let api = Self {
            hip_init: load_sym!("hipInit", FnHipInit),
            hip_driver_get_version: load_sym!("hipDriverGetVersion", FnHipDriverGetVersion),
            hip_runtime_get_version: load_sym!("hipRuntimeGetVersion", FnHipRuntimeGetVersion),
            hip_get_device_count: load_sym!("hipGetDeviceCount", FnHipGetDeviceCount),
            hip_set_device: load_sym!("hipSetDevice", FnHipSetDevice),
            hip_device_get_pci_bus_id: load_sym!("hipDeviceGetPCIBusId", FnHipDeviceGetPciBusId),
            hip_device_get_attribute: load_sym!("hipDeviceGetAttribute", FnHipDeviceGetAttribute),
            hip_device_get_name: load_opt_sym!("hipDeviceGetName", FnHipDeviceGetName),
            // Require ROCm 6.0+ `hipGetDevicePropertiesR0600` to guarantee exact layout match
            // with `HIP_PROP_R0600_*` offsets (matching `min_driver: 6.2`).
            hip_get_device_properties: load_sym!(
                "hipGetDevicePropertiesR0600",
                FnHipGetDeviceProperties
            ),
            hip_device_synchronize: load_sym!("hipDeviceSynchronize", FnHipDeviceSynchronize),

            hip_malloc: load_sym!("hipMalloc", FnHipMalloc),
            hip_free: load_sym!("hipFree", FnHipFree),
            hip_mem_get_info: load_sym!("hipMemGetInfo", FnHipMemGetInfo),
            hip_host_malloc: load_sym!("hipHostMalloc", FnHipHostMalloc),
            hip_host_free: load_sym!("hipHostFree", FnHipHostFree),
            hip_host_get_device_pointer: load_sym!(
                "hipHostGetDevicePointer",
                FnHipHostGetDevicePointer
            ),

            hip_memset_d32_async: load_sym!("hipMemsetD32Async", FnHipMemsetD32Async),
            hip_memcpy_htod: load_sym!("hipMemcpyHtoD", FnHipMemcpyHtoD),
            hip_memcpy_dtoh: load_sym!("hipMemcpyDtoH", FnHipMemcpyDtoH),
            hip_memcpy_htod_async: load_sym!("hipMemcpyHtoDAsync", FnHipMemcpyHtoDAsync),
            hip_memcpy_dtoh_async: load_sym!("hipMemcpyDtoHAsync", FnHipMemcpyDtoHAsync),

            hip_module_load_data: load_sym!("hipModuleLoadData", FnHipModuleLoadData),
            hip_module_unload: load_sym!("hipModuleUnload", FnHipModuleUnload),
            hip_module_get_function: load_sym!("hipModuleGetFunction", FnHipModuleGetFunction),
            hip_module_launch_kernel: load_sym!("hipModuleLaunchKernel", FnHipModuleLaunchKernel),

            hip_device_get_stream_priority_range: load_sym!(
                "hipDeviceGetStreamPriorityRange",
                FnHipDeviceGetStreamPriorityRange
            ),
            hip_stream_create_with_priority: load_sym!(
                "hipStreamCreateWithPriority",
                FnHipStreamCreateWithPriority
            ),
            hip_stream_destroy: load_sym!("hipStreamDestroy", FnHipStreamDestroy),
            hip_stream_synchronize: load_sym!("hipStreamSynchronize", FnHipStreamSynchronize),
            hip_stream_wait_event: load_sym!("hipStreamWaitEvent", FnHipStreamWaitEvent),

            hip_event_create_with_flags: load_sym!(
                "hipEventCreateWithFlags",
                FnHipEventCreateWithFlags
            ),
            hip_event_destroy: load_sym!("hipEventDestroy", FnHipEventDestroy),
            hip_event_record: load_sym!("hipEventRecord", FnHipEventRecord),
            hip_event_query: load_sym!("hipEventQuery", FnHipEventQuery),
            hip_event_synchronize: load_sym!("hipEventSynchronize", FnHipEventSynchronize),

            hip_graph_create: load_opt_sym!("hipGraphCreate", FnHipGraphCreate),
            hip_graph_instantiate: load_opt_sym!("hipGraphInstantiate", FnHipGraphInstantiate),
            hip_graph_launch: load_opt_sym!("hipGraphLaunch", FnHipGraphLaunch),
            hip_graph_upload: load_opt_sym!("hipGraphUpload", FnHipGraphUpload),
            hip_graph_exec_destroy: load_opt_sym!("hipGraphExecDestroy", FnHipGraphExecDestroy),
            hip_graph_destroy: load_opt_sym!("hipGraphDestroy", FnHipGraphDestroy),
            hip_stream_begin_capture: load_opt_sym!(
                "hipStreamBeginCapture",
                FnHipStreamBeginCapture
            ),
            hip_stream_end_capture: load_opt_sym!("hipStreamEndCapture", FnHipStreamEndCapture),

            _lib: lib,
            library_path,
        };

        Ok(Arc::new(api))
    }

    /// Returns `true` if the loaded HIP runtime exposes HIP Graph capture/launch symbols.
    pub fn supports_graphs(&self) -> bool {
        self.hip_graph_create.is_some()
            && self.hip_graph_instantiate.is_some()
            && self.hip_graph_launch.is_some()
            && self.hip_graph_exec_destroy.is_some()
            && self.hip_graph_destroy.is_some()
            && self.hip_stream_begin_capture.is_some()
            && self.hip_stream_end_capture.is_some()
    }
}
