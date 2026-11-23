//! Handwritten `#[repr(C)]` ROCm HIP Driver/Runtime FFI types and constants.
//!
//! Verified against `/opt/rocm/include/hip/hip_runtime_api.h` (ROCm 6.x–10.x ABI).

use std::ffi::{c_char, c_int, c_uint, c_void};

use crate::error::HalError;

/// HIP API error code (`hipError_t`).
pub type HipError = c_int;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_ERROR_INVALID_VALUE: HipError = 1;
pub const HIP_ERROR_OUT_OF_MEMORY: HipError = 2;
pub const HIP_ERROR_NO_DEVICE: HipError = 100;
pub const HIP_ERROR_NO_BINARY_FOR_GPU: HipError = 209;
pub const HIP_ERROR_ECC_NOT_CORRECTABLE: HipError = 214;
pub const HIP_ERROR_NOT_READY: HipError = 600;
pub const HIP_ERROR_ILLEGAL_ADDRESS: HipError = 700;
pub const HIP_ERROR_LAUNCH_OUT_OF_RESOURCES: HipError = 701;
pub const HIP_ERROR_LAUNCH_TIMEOUT: HipError = 702;
pub const HIP_ERROR_CONTEXT_IS_DESTROYED: HipError = 709;

/// `hipStreamCreateWithPriority` flags.
pub const HIP_STREAM_NON_BLOCKING: c_uint = 0x01;

/// `hipEventCreateWithFlags` flags.
pub const HIP_EVENT_DEFAULT: c_uint = 0x00;
pub const HIP_EVENT_BLOCKING_SYNC: c_uint = 0x01;
pub const HIP_EVENT_DISABLE_TIMING: c_uint = 0x02;

/// `hipHostMalloc` flags.
pub const HIP_HOST_MALLOC_PORTABLE: c_uint = 0x01;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x02;
pub const HIP_HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;

/// `hipStreamCaptureMode` values.
pub const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

/// `hipDeviceAttribute_t` enum values.
pub const HIP_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 5;
pub const HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 19;
pub const HIP_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 60;
pub const HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 63;

/// Opaque HIP handles (`*mut c_void`).
pub type HipDeviceptr = *mut c_void;
pub type HipStream = *mut c_void;
pub type HipEvent = *mut c_void;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;
pub type HipGraph = *mut c_void;
pub type HipGraphExec = *mut c_void;
pub type HipGraphNode = *mut c_void;

/// `hipDeviceProp_tR0600` x86_64 ABI byte offsets (identical across SysV LP64 and Windows LLP64).
pub const HIP_PROP_R0600_NAME_OFFSET: usize = 0;
pub const HIP_PROP_R0600_TOTAL_GLOBAL_MEM_OFFSET: usize = 288;
pub const HIP_PROP_R0600_MULTI_PROCESSOR_COUNT_OFFSET: usize = 388;
pub const HIP_PROP_R0600_L2_CACHE_SIZE_OFFSET: usize = 616;
pub const HIP_PROP_R0600_GCN_ARCH_NAME_OFFSET: usize = 1160;
pub const HIP_PROP_R0600_MIN_SIZE: usize = 1472;

// Function pointer typedefs matching `libamdhip64.so` / `amdhip64.dll` C ABI.
pub type FnHipInit = unsafe extern "C" fn(flags: c_uint) -> HipError;
pub type FnHipDriverGetVersion = unsafe extern "C" fn(driver_version: *mut c_int) -> HipError;
pub type FnHipRuntimeGetVersion = unsafe extern "C" fn(runtime_version: *mut c_int) -> HipError;
pub type FnHipGetDeviceCount = unsafe extern "C" fn(count: *mut c_int) -> HipError;
pub type FnHipSetDevice = unsafe extern "C" fn(device_id: c_int) -> HipError;
pub type FnHipDeviceGetPciBusId =
    unsafe extern "C" fn(pci_bus_id: *mut c_char, len: c_int, device: c_int) -> HipError;
pub type FnHipDeviceGetAttribute =
    unsafe extern "C" fn(pi: *mut c_int, attr: c_int, device_id: c_int) -> HipError;
pub type FnHipDeviceGetName =
    unsafe extern "C" fn(name: *mut c_char, len: c_int, device: c_int) -> HipError;
pub type FnHipGetDeviceProperties =
    unsafe extern "C" fn(prop: *mut c_void, device_id: c_int) -> HipError;
pub type FnHipDeviceSynchronize = unsafe extern "C" fn() -> HipError;

pub type FnHipMalloc = unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize) -> HipError;
pub type FnHipFree = unsafe extern "C" fn(ptr: *mut c_void) -> HipError;
pub type FnHipMemGetInfo = unsafe extern "C" fn(free: *mut usize, total: *mut usize) -> HipError;
pub type FnHipHostMalloc =
    unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> HipError;
pub type FnHipHostFree = unsafe extern "C" fn(ptr: *mut c_void) -> HipError;
pub type FnHipHostGetDevicePointer =
    unsafe extern "C" fn(dev_ptr: *mut *mut c_void, hst_ptr: *mut c_void, flags: c_uint) -> HipError;

pub type FnHipMemsetD32Async = unsafe extern "C" fn(
    dst: HipDeviceptr,
    value: c_int,
    count: usize,
    stream: HipStream,
) -> HipError;
pub type FnHipMemcpyHtoD =
    unsafe extern "C" fn(dst: HipDeviceptr, src: *const c_void, size_bytes: usize) -> HipError;
pub type FnHipMemcpyDtoH =
    unsafe extern "C" fn(dst: *mut c_void, src: HipDeviceptr, size_bytes: usize) -> HipError;
pub type FnHipMemcpyHtoDAsync = unsafe extern "C" fn(
    dst: HipDeviceptr,
    src: *const c_void,
    size_bytes: usize,
    stream: HipStream,
) -> HipError;
pub type FnHipMemcpyDtoHAsync = unsafe extern "C" fn(
    dst: *mut c_void,
    src: HipDeviceptr,
    size_bytes: usize,
    stream: HipStream,
) -> HipError;

pub type FnHipModuleLoadData =
    unsafe extern "C" fn(module: *mut HipModule, image: *const c_void) -> HipError;
pub type FnHipModuleUnload = unsafe extern "C" fn(module: HipModule) -> HipError;
pub type FnHipModuleGetFunction = unsafe extern "C" fn(
    function: *mut HipFunction,
    module: HipModule,
    kname: *const c_char,
) -> HipError;
pub type FnHipModuleLaunchKernel = unsafe extern "C" fn(
    f: HipFunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    stream: HipStream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> HipError;

pub type FnHipDeviceGetStreamPriorityRange =
    unsafe extern "C" fn(least_priority: *mut c_int, greatest_priority: *mut c_int) -> HipError;
pub type FnHipStreamCreateWithPriority = unsafe extern "C" fn(
    stream: *mut HipStream,
    flags: c_uint,
    priority: c_int,
) -> HipError;
pub type FnHipStreamDestroy = unsafe extern "C" fn(stream: HipStream) -> HipError;
pub type FnHipStreamSynchronize = unsafe extern "C" fn(stream: HipStream) -> HipError;
pub type FnHipStreamWaitEvent =
    unsafe extern "C" fn(stream: HipStream, event: HipEvent, flags: c_uint) -> HipError;

pub type FnHipEventCreateWithFlags =
    unsafe extern "C" fn(event: *mut HipEvent, flags: c_uint) -> HipError;
pub type FnHipEventDestroy = unsafe extern "C" fn(event: HipEvent) -> HipError;
pub type FnHipEventRecord = unsafe extern "C" fn(event: HipEvent, stream: HipStream) -> HipError;
pub type FnHipEventQuery = unsafe extern "C" fn(event: HipEvent) -> HipError;
pub type FnHipEventSynchronize = unsafe extern "C" fn(event: HipEvent) -> HipError;

pub type FnHipGraphCreate =
    unsafe extern "C" fn(p_graph: *mut HipGraph, flags: c_uint) -> HipError;
pub type FnHipGraphInstantiate = unsafe extern "C" fn(
    p_graph_exec: *mut HipGraphExec,
    graph: HipGraph,
    p_error_node: *mut HipGraphNode,
    p_log_buffer: *mut c_char,
    buffer_size: usize,
) -> HipError;
pub type FnHipGraphLaunch =
    unsafe extern "C" fn(graph_exec: HipGraphExec, stream: HipStream) -> HipError;
pub type FnHipGraphUpload =
    unsafe extern "C" fn(graph_exec: HipGraphExec, stream: HipStream) -> HipError;
pub type FnHipGraphExecDestroy = unsafe extern "C" fn(graph_exec: HipGraphExec) -> HipError;
pub type FnHipGraphDestroy = unsafe extern "C" fn(graph: HipGraph) -> HipError;
pub type FnHipStreamBeginCapture =
    unsafe extern "C" fn(stream: HipStream, mode: c_int) -> HipError;
pub type FnHipStreamEndCapture =
    unsafe extern "C" fn(stream: HipStream, p_graph: *mut HipGraph) -> HipError;

/// Maps a non-zero `HipError` to the appropriate typed `HalError`.
pub fn hip_check(code: HipError, op: &str) -> Result<(), HalError> {
    if code == HIP_SUCCESS {
        return Ok(());
    }
    let msg = format!("{op} failed with hipError_t={code}");
    match code {
        HIP_ERROR_OUT_OF_MEMORY => Err(HalError::Oom(msg)),
        HIP_ERROR_NO_DEVICE => Err(HalError::DriverMissing(msg)),
        HIP_ERROR_NO_BINARY_FOR_GPU => Err(HalError::UnsupportedArch(msg)),
        HIP_ERROR_INVALID_VALUE => Err(HalError::InvalidArg(msg)),
        HIP_ERROR_ECC_NOT_CORRECTABLE
        | HIP_ERROR_ILLEGAL_ADDRESS
        | HIP_ERROR_LAUNCH_TIMEOUT
        | HIP_ERROR_CONTEXT_IS_DESTROYED => Err(HalError::DeviceLost(msg)),
        HIP_ERROR_LAUNCH_OUT_OF_RESOURCES => Err(HalError::KernelLaunchFailed(msg)),
        _ => Err(HalError::Internal(msg)),
    }
}
