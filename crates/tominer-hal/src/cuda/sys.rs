//! Handwritten `#[repr(C)]` NVIDIA CUDA Driver API types and resolved function pointer types
//! (Doc 03 §2.2).
//!
//! Zero compile-time linkage to `libcuda` / `nvcuda.dll`: every symbol is resolved dynamically
//! via `libloading` in `crate::cuda::loader`.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_uint, c_void};

use crate::error::HalError;

// ---------------------------------------------------------------------------
// Opaque & primitive CUDA Driver API types
// ---------------------------------------------------------------------------

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUgraphConditionalHandle = u64;
pub type CUdeviceptr = u64;

pub type CUdevice_attribute = c_int;
pub type CUfunction_attribute = c_int;
pub type CUlimit = c_int;
pub type CUaccessProperty = c_int;
pub type CUstreamAttrID = c_int;
pub type CUjit_option = c_int;
pub type CUstreamCaptureMode = c_int;
pub type CUgraphNodeType = c_int;
pub type CUgraphConditionalNodeType = c_int;
pub type CUtensorMapDataType = c_int;
pub type CUtensorMapInterleave = c_int;
pub type CUtensorMapSwizzle = c_int;
pub type CUtensorMapL2promotion = c_int;
pub type CUtensorMapFloatOOBfill = c_int;

/// 16-byte NVIDIA GPU UUID (`CUuuid`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CUuuid {
    pub bytes: [u8; 16],
}

impl CUuuid {
    /// Formats a `CUuuid` in canonical NVIDIA `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` form.
    pub fn to_nvidia_string(&self) -> String {
        let b = &self.bytes;
        format!(
            "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            b[0], b[1], b[2], b[3],
            b[4], b[5],
            b[6], b[7],
            b[8], b[9],
            b[10], b[11], b[12], b[13], b[14], b[15],
        )
    }
}

// ---------------------------------------------------------------------------
// CUresult status codes
// ---------------------------------------------------------------------------

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub const CUDA_ERROR_NOT_INITIALIZED: CUresult = 3;
pub const CUDA_ERROR_DEINITIALIZED: CUresult = 4;
pub const CUDA_ERROR_NO_DEVICE: CUresult = 100;
pub const CUDA_ERROR_INVALID_DEVICE: CUresult = 101;
pub const CUDA_ERROR_INVALID_IMAGE: CUresult = 200;
pub const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;
pub const CUDA_ERROR_NO_BINARY_FOR_GPU: CUresult = 209;
pub const CUDA_ERROR_ECC_UNCORRECTABLE: CUresult = 214;
pub const CUDA_ERROR_INVALID_PTX: CUresult = 218;
pub const CUDA_ERROR_JIT_COMPILER_NOT_FOUND: CUresult = 221;
pub const CUDA_ERROR_UNSUPPORTED_PTX_VERSION: CUresult = 222;
pub const CUDA_ERROR_NOT_FOUND: CUresult = 500;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;
pub const CUDA_ERROR_ILLEGAL_ADDRESS: CUresult = 700;
pub const CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: CUresult = 701;
pub const CUDA_ERROR_LAUNCH_TIMEOUT: CUresult = 702;
pub const CUDA_ERROR_CONTEXT_IS_DESTROYED: CUresult = 709;
pub const CUDA_ERROR_ILLEGAL_INSTRUCTION: CUresult = 715;
pub const CUDA_ERROR_MISALIGNED_ADDRESS: CUresult = 716;
pub const CUDA_ERROR_LAUNCH_FAILED: CUresult = 719;
pub const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;
pub const CUDA_ERROR_UNKNOWN: CUresult = 999;

// ---------------------------------------------------------------------------
// CUdevice_attribute constants
// ---------------------------------------------------------------------------

pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: CUdevice_attribute = 13;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: CUdevice_attribute = 16;
pub const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: CUdevice_attribute = 33;
pub const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: CUdevice_attribute = 34;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: CUdevice_attribute = 36;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: CUdevice_attribute = 38;
pub const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: CUdevice_attribute = 50;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: CUdevice_attribute = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: CUdevice_attribute = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: CUdevice_attribute = 108;

// ---------------------------------------------------------------------------
// CUfunction_attribute & dynamic SMEM / TMA constants (P0-1, P1-3)
// ---------------------------------------------------------------------------

pub const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: CUfunction_attribute = 0;
pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: CUfunction_attribute = 1;
pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: CUfunction_attribute = 3;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: CUfunction_attribute = 4;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: CUfunction_attribute = 8;
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: CUfunction_attribute = 9;
pub const CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED: CUfunction_attribute = 11;

/// Exact dynamic shared memory footprint (`90,240 B` = `0x16080`) for `prl_compact_gemm_jackpot`
/// (`48 KiB U_B + 16 KiB U_A + 8 KiB A_stage + 16 KiB jp[16] + 128 B meta`; fits `sm_120`
/// `101,376 B` ceiling even with `4096 B` dynamic SMEM alignment past `1024 B` driver-reserved SMEM).
pub const COMPACT128_DYNAMIC_SMEM_BYTES: c_int = 90_240;
/// Exact dynamic shared memory footprint (`62,208 B` = `60.75 KiB`) for Turing `sm_75` compact/128x256 kernels.
pub const TURING_COMPACT_DYNAMIC_SMEM_BYTES: c_int = 62_208;
/// Maximum shared-memory carveout preference (`100%`) for SMEM-heavy kernels (`sm_86..120`).
pub const SMEM_CARVEOUT_MAX_SHARED: c_int = 100;

// TMA (`cuTensorMapEncodeTiled`) enum constants (CUDA 12.0+ / Hopper `sm_90a` & Blackwell `sm_100a+`).
pub const CU_TENSOR_MAP_DATA_TYPE_UINT8: CUtensorMapDataType = 0;
pub const CU_TENSOR_MAP_INTERLEAVE_NONE: CUtensorMapInterleave = 0;
pub const CU_TENSOR_MAP_SWIZZLE_NONE: CUtensorMapSwizzle = 0;
pub const CU_TENSOR_MAP_SWIZZLE_32B: CUtensorMapSwizzle = 1;
pub const CU_TENSOR_MAP_SWIZZLE_64B: CUtensorMapSwizzle = 2;
pub const CU_TENSOR_MAP_SWIZZLE_128B: CUtensorMapSwizzle = 3;
pub const CU_TENSOR_MAP_L2_PROMOTION_NONE: CUtensorMapL2promotion = 0;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_64B: CUtensorMapL2promotion = 1;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_128B: CUtensorMapL2promotion = 2;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_256B: CUtensorMapL2promotion = 3;
pub const CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE: CUtensorMapFloatOOBfill = 0;

/// 128-byte, 64-byte-aligned opaque NVIDIA TMA descriptor (`CUtensorMap`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CUtensorMap {
    pub opaque: [u64; 16],
}

// ---------------------------------------------------------------------------
// L2 persistence, stream attributes, and JIT options
// ---------------------------------------------------------------------------

pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: CUlimit = 0x06;

pub const CU_ACCESS_PROPERTY_NORMAL: CUaccessProperty = 0;
pub const CU_ACCESS_PROPERTY_STREAMING: CUaccessProperty = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: CUaccessProperty = 2;

pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: CUstreamAttrID = 1;
pub const CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY: CUstreamAttrID = 3;

pub const CU_JIT_MAX_REGISTERS: CUjit_option = 0;
pub const CU_JIT_INFO_LOG_BUFFER: CUjit_option = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: CUjit_option = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: CUjit_option = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: CUjit_option = 6;
pub const CU_JIT_OPTIMIZATION_LEVEL: CUjit_option = 7;
pub const CU_JIT_TARGET: CUjit_option = 9;
pub const CU_JIT_GENERATE_LINE_INFO: CUjit_option = 13;

/// `CUaccessPolicyWindow` for persisting L2 A-band pinning (Doc 03 §4.3).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CUaccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: CUaccessProperty,
    pub miss_prop: CUaccessProperty,
}

impl Default for CUaccessPolicyWindow {
    fn default() -> Self {
        Self {
            base_ptr: std::ptr::null_mut(),
            num_bytes: 0,
            hit_ratio: 0.0,
            hit_prop: CU_ACCESS_PROPERTY_NORMAL,
            miss_prop: CU_ACCESS_PROPERTY_NORMAL,
        }
    }
}

/// `CUstreamAttrValue` union passed to `cuStreamSetAttribute`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union CUstreamAttrValue {
    pub access_policy_window: CUaccessPolicyWindow,
    pub sync_policy: c_int,
    pub _pad: [u64; 8],
}

impl Default for CUstreamAttrValue {
    fn default() -> Self {
        Self { _pad: [0u64; 8] }
    }
}

// ---------------------------------------------------------------------------
// Memory, Stream, Event, Capture, and Graph flags
// ---------------------------------------------------------------------------

pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;

pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 0x02;

pub const CU_STREAM_DEFAULT: c_uint = 0x00;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;

pub const CU_EVENT_DEFAULT: c_uint = 0x00;
pub const CU_EVENT_BLOCKING_SYNC: c_uint = 0x01;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;

pub const CU_STREAM_CAPTURE_MODE_GLOBAL: CUstreamCaptureMode = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: CUstreamCaptureMode = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: CUstreamCaptureMode = 2;

pub const CU_GRAPH_COND_ASSIGN_DEFAULT: c_uint = 0x01;
pub const CU_GRAPH_COND_TYPE_IF: CUgraphConditionalNodeType = 0;
pub const CU_GRAPH_COND_TYPE_WHILE: CUgraphConditionalNodeType = 1;

pub const CU_GRAPH_NODE_TYPE_KERNEL: CUgraphNodeType = 0;
pub const CU_GRAPH_NODE_TYPE_CONDITIONAL: CUgraphNodeType = 13;

/// `CUDA_KERNEL_NODE_PARAMS` (v1, 56 bytes) for `cuGraphAddKernelNode`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CUDA_KERNEL_NODE_PARAMS {
    pub func: CUfunction,
    pub grid_dim_x: c_uint,
    pub grid_dim_y: c_uint,
    pub grid_dim_z: c_uint,
    pub block_dim_x: c_uint,
    pub block_dim_y: c_uint,
    pub block_dim_z: c_uint,
    pub shared_mem_bytes: c_uint,
    pub kernel_params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
}

impl Default for CUDA_KERNEL_NODE_PARAMS {
    fn default() -> Self {
        Self {
            func: std::ptr::null_mut(),
            grid_dim_x: 1,
            grid_dim_y: 1,
            grid_dim_z: 1,
            block_dim_x: 1,
            block_dim_y: 1,
            block_dim_z: 1,
            shared_mem_bytes: 0,
            kernel_params: std::ptr::null_mut(),
            extra: std::ptr::null_mut(),
        }
    }
}

/// `CUDA_KERNEL_NODE_PARAMS_v2` (72 bytes) for `cuGraphAddKernelNode_v2` / `cuGraphAddNode_v2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaKernelNodeParamsV2 {
    pub func: CUfunction,
    pub grid_dim_x: c_uint,
    pub grid_dim_y: c_uint,
    pub grid_dim_z: c_uint,
    pub block_dim_x: c_uint,
    pub block_dim_y: c_uint,
    pub block_dim_z: c_uint,
    pub shared_mem_bytes: c_uint,
    pub kernel_params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: *mut c_void,
    pub ctx: CUcontext,
}

const _: () = assert!(std::mem::size_of::<CudaKernelNodeParamsV2>() == 72);

impl Default for CudaKernelNodeParamsV2 {
    fn default() -> Self {
        Self {
            func: std::ptr::null_mut(),
            grid_dim_x: 1,
            grid_dim_y: 1,
            grid_dim_z: 1,
            block_dim_x: 1,
            block_dim_y: 1,
            block_dim_z: 1,
            shared_mem_bytes: 0,
            kernel_params: std::ptr::null_mut(),
            extra: std::ptr::null_mut(),
            kern: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
        }
    }
}

/// Conditional node parameter payload inside `CUgraphNodeParams` (CUDA 12.4+).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CUgraphConditionalNodeParams {
    pub handle: CUgraphConditionalHandle,
    pub cond_type: CUgraphConditionalNodeType,
    pub size: c_uint,
    pub ph_graph_out: *mut CUgraph,
    pub ctx: CUcontext,
}

/// Union payload for `CUgraphNodeParams` (CUDA 12.4+ `cuGraphAddNode_v2`).
#[repr(C)]
#[derive(Clone, Copy)]
pub union CUgraphNodeParamsData {
    pub kernel: CudaKernelNodeParamsV2,
    pub conditional: CUgraphConditionalNodeParams,
    pub reserved: [i64; 29],
}

/// `CUgraphNodeParams` passed to `cuGraphAddNode_v2` (CUDA 12.4+, 256 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUgraphNodeParams {
    pub node_type: CUgraphNodeType,
    pub reserved0: [c_int; 3],
    pub data: CUgraphNodeParamsData,
    pub reserved2: i64,
}

const _: () = assert!(std::mem::size_of::<CUgraphNodeParams>() == 256);

impl Default for CUgraphNodeParams {
    fn default() -> Self {
        Self {
            node_type: CU_GRAPH_NODE_TYPE_KERNEL,
            reserved0: [0; 3],
            data: CUgraphNodeParamsData { reserved: [0i64; 29] },
            reserved2: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Resolved CUDA Driver API function pointer types (~38+ symbols, Doc 03 §2.2)
// ---------------------------------------------------------------------------

// Core & Versioning
pub type FnCuInit = unsafe extern "C" fn(flags: c_uint) -> CUresult;
pub type FnCuDriverGetVersion = unsafe extern "C" fn(driver_version: *mut c_int) -> CUresult;
pub type FnCuGetProcAddress = unsafe extern "C" fn(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    cuda_version: c_int,
    flags: u64,
) -> CUresult;
pub type FnCuGetProcAddressV2 = unsafe extern "C" fn(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    cuda_version: c_int,
    flags: u64,
    symbol_status: *mut c_int,
) -> CUresult;

// Device & Context
pub type FnCuDeviceGetCount = unsafe extern "C" fn(count: *mut c_int) -> CUresult;
pub type FnCuDeviceGet = unsafe extern "C" fn(device: *mut CUdevice, ordinal: c_int) -> CUresult;
pub type FnCuDeviceGetName =
    unsafe extern "C" fn(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
pub type FnCuDeviceGetUuid = unsafe extern "C" fn(uuid: *mut CUuuid, dev: CUdevice) -> CUresult;
pub type FnCuDeviceGetPciBusId =
    unsafe extern "C" fn(pci_bus_id: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
pub type FnCuDeviceTotalMem = unsafe extern "C" fn(bytes: *mut usize, dev: CUdevice) -> CUresult;
pub type FnCuDeviceGetAttribute = unsafe extern "C" fn(
    pi: *mut c_int,
    attrib: CUdevice_attribute,
    dev: CUdevice,
) -> CUresult;
pub type FnCuDevicePrimaryCtxRetain =
    unsafe extern "C" fn(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
pub type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(dev: CUdevice) -> CUresult;
pub type FnCuCtxSetCurrent = unsafe extern "C" fn(ctx: CUcontext) -> CUresult;
pub type FnCuCtxSetLimit = unsafe extern "C" fn(limit: CUlimit, value: usize) -> CUresult;
pub type FnCuCtxResetPersistingL2Cache = unsafe extern "C" fn() -> CUresult;
pub type FnCuCtxSynchronize = unsafe extern "C" fn() -> CUresult;

// Memory & Zero-Copy Pinned Signals
pub type FnCuMemAlloc = unsafe extern "C" fn(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
pub type FnCuMemFree = unsafe extern "C" fn(dptr: CUdeviceptr) -> CUresult;
pub type FnCuMemGetInfo = unsafe extern "C" fn(free: *mut usize, total: *mut usize) -> CUresult;
pub type FnCuMemsetD32 =
    unsafe extern "C" fn(dst_device: CUdeviceptr, ui: c_uint, n: usize) -> CUresult;
pub type FnCuMemsetD32Async = unsafe extern "C" fn(
    dst_device: CUdeviceptr,
    ui: c_uint,
    n: usize,
    hstream: CUstream,
) -> CUresult;
pub type FnCuMemsetD8Async = unsafe extern "C" fn(
    dst_device: CUdeviceptr,
    uc: u8,
    n: usize,
    hstream: CUstream,
) -> CUresult;
pub type FnCuMemcpyHtoD = unsafe extern "C" fn(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
) -> CUresult;
pub type FnCuMemcpyDtoH = unsafe extern "C" fn(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
) -> CUresult;
pub type FnCuMemcpyHtoDAsync = unsafe extern "C" fn(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
    hstream: CUstream,
) -> CUresult;
pub type FnCuMemcpyDtoHAsync = unsafe extern "C" fn(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
    hstream: CUstream,
) -> CUresult;
pub type FnCuMemHostAlloc =
    unsafe extern "C" fn(pp: *mut *mut c_void, bytesize: usize, flags: c_uint) -> CUresult;
pub type FnCuMemFreeHost = unsafe extern "C" fn(p: *mut c_void) -> CUresult;
pub type FnCuMemHostRegister =
    unsafe extern "C" fn(p: *mut c_void, bytesize: usize, flags: c_uint) -> CUresult;
pub type FnCuMemHostGetDevicePointer = unsafe extern "C" fn(
    pdptr: *mut CUdeviceptr,
    p: *mut c_void,
    flags: c_uint,
) -> CUresult;
pub type FnCuMemHostUnregister = unsafe extern "C" fn(p: *mut c_void) -> CUresult;

// Modules & Direct Kernel Launch
pub type FnCuModuleLoadDataEx = unsafe extern "C" fn(
    module: *mut CUmodule,
    image: *const c_void,
    num_options: c_uint,
    options: *mut CUjit_option,
    option_values: *mut *mut c_void,
) -> CUresult;
pub type FnCuModuleUnload = unsafe extern "C" fn(hmod: CUmodule) -> CUresult;
pub type FnCuModuleGetFunction = unsafe extern "C" fn(
    hfunc: *mut CUfunction,
    hmod: CUmodule,
    name: *const c_char,
) -> CUresult;
pub type FnCuFuncGetAttribute = unsafe extern "C" fn(
    pi: *mut c_int,
    attrib: CUfunction_attribute,
    hfunc: CUfunction,
) -> CUresult;
pub type FnCuFuncSetAttribute = unsafe extern "C" fn(
    hfunc: CUfunction,
    attrib: CUfunction_attribute,
    value: c_int,
) -> CUresult;
pub type FnCuTensorMapEncodeTiled = unsafe extern "C" fn(
    tensor_map: *mut CUtensorMap,
    tensor_data_type: CUtensorMapDataType,
    tensor_rank: c_uint,
    global_address: *mut c_void,
    global_dim: *const u64,
    global_strides: *const u64,
    box_dim: *const c_uint,
    element_strides: *const c_uint,
    interleave: CUtensorMapInterleave,
    swizzle: CUtensorMapSwizzle,
    l2_promotion: CUtensorMapL2promotion,
    oob_fill: CUtensorMapFloatOOBfill,
) -> CUresult;
pub type FnCuLaunchKernel = unsafe extern "C" fn(
    f: CUfunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    hstream: CUstream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CUresult;

// Priority Streams, L2 Policy & Events
pub type FnCuCtxGetStreamPriorityRange =
    unsafe extern "C" fn(least_priority: *mut c_int, greatest_priority: *mut c_int) -> CUresult;
pub type FnCuStreamCreateWithPriority = unsafe extern "C" fn(
    phstream: *mut CUstream,
    flags: c_uint,
    priority: c_int,
) -> CUresult;
pub type FnCuStreamDestroy = unsafe extern "C" fn(hstream: CUstream) -> CUresult;
pub type FnCuStreamSynchronize = unsafe extern "C" fn(hstream: CUstream) -> CUresult;
pub type FnCuStreamSetAttribute = unsafe extern "C" fn(
    hstream: CUstream,
    attr: CUstreamAttrID,
    value: *const CUstreamAttrValue,
) -> CUresult;
pub type FnCuStreamWaitEvent =
    unsafe extern "C" fn(hstream: CUstream, hevent: CUevent, flags: c_uint) -> CUresult;
pub type FnCuEventCreate =
    unsafe extern "C" fn(phevent: *mut CUevent, flags: c_uint) -> CUresult;
pub type FnCuEventDestroy = unsafe extern "C" fn(hevent: CUevent) -> CUresult;
pub type FnCuEventRecord =
    unsafe extern "C" fn(hevent: CUevent, hstream: CUstream) -> CUresult;
pub type FnCuEventQuery = unsafe extern "C" fn(hevent: CUevent) -> CUresult;
pub type FnCuEventSynchronize = unsafe extern "C" fn(hevent: CUevent) -> CUresult;

// CUDA Graphs & Conditional Handles (12.0+ and 12.4+ optional)
pub type FnCuGraphCreate =
    unsafe extern "C" fn(phgraph: *mut CUgraph, flags: c_uint) -> CUresult;
pub type FnCuGraphAddNodeV2 = unsafe extern "C" fn(
    ph_graph_node: *mut CUgraphNode,
    hgraph: CUgraph,
    dependencies: *const CUgraphNode,
    dependency_data: *const c_void,
    num_dependencies: usize,
    node_params: *mut CUgraphNodeParams,
) -> CUresult;
pub type FnCuGraphAddKernelNode = unsafe extern "C" fn(
    ph_graph_node: *mut CUgraphNode,
    hgraph: CUgraph,
    dependencies: *const CUgraphNode,
    num_dependencies: usize,
    node_params: *const CUDA_KERNEL_NODE_PARAMS,
) -> CUresult;
pub type FnCuGraphAddKernelNodeV2 = unsafe extern "C" fn(
    ph_graph_node: *mut CUgraphNode,
    hgraph: CUgraph,
    dependencies: *const CUgraphNode,
    num_dependencies: usize,
    node_params: *const CudaKernelNodeParamsV2,
) -> CUresult;
pub type FnCuGraphConditionalHandleCreate = unsafe extern "C" fn(
    phandle_out: *mut CUgraphConditionalHandle,
    hgraph: CUgraph,
    ctx: CUcontext,
    default_launch_value: c_uint,
    flags: c_uint,
) -> CUresult;
pub type FnCuStreamBeginCapture =
    unsafe extern "C" fn(hstream: CUstream, mode: CUstreamCaptureMode) -> CUresult;
pub type FnCuStreamBeginCaptureToGraph = unsafe extern "C" fn(
    hstream: CUstream,
    hgraph: CUgraph,
    dependencies: *const CUgraphNode,
    dependency_data: *const c_void,
    num_dependencies: usize,
    mode: CUstreamCaptureMode,
) -> CUresult;
pub type FnCuStreamEndCapture =
    unsafe extern "C" fn(hstream: CUstream, phgraph: *mut CUgraph) -> CUresult;
pub type FnCuGraphInstantiateWithFlags = unsafe extern "C" fn(
    ph_graph_exec: *mut CUgraphExec,
    hgraph: CUgraph,
    flags: u64,
) -> CUresult;
pub type FnCuGraphUpload =
    unsafe extern "C" fn(hgraph_exec: CUgraphExec, hstream: CUstream) -> CUresult;
pub type FnCuGraphLaunch =
    unsafe extern "C" fn(hgraph_exec: CUgraphExec, hstream: CUstream) -> CUresult;
pub type FnCuGraphExecDestroy = unsafe extern "C" fn(hgraph_exec: CUgraphExec) -> CUresult;
pub type FnCuGraphDestroy = unsafe extern "C" fn(hgraph: CUgraph) -> CUresult;

// ---------------------------------------------------------------------------
// Error mapping
// ---------------------------------------------------------------------------

/// Maps a CUDA Driver API `CUresult` into a typed `HalError`.
///
/// Context/memory/launch faults (`CUDA_ERROR_ECC_UNCORRECTABLE`, `CUDA_ERROR_ILLEGAL_ADDRESS`,
/// `CUDA_ERROR_LAUNCH_FAILED`, `CUDA_ERROR_CONTEXT_IS_DESTROYED`, etc.) map strictly to
/// `HalError::DeviceLost`, triggering worker `exit 72` and post-fault VRAM quarantine.
pub fn cu_check(res: CUresult, op: &str) -> Result<(), HalError> {
    match res {
        CUDA_SUCCESS => Ok(()),
        CUDA_ERROR_OUT_OF_MEMORY => Err(HalError::Oom(format!(
            "{op} failed: CUDA_ERROR_OUT_OF_MEMORY ({res})"
        ))),
        CUDA_ERROR_ECC_UNCORRECTABLE
        | CUDA_ERROR_ILLEGAL_ADDRESS
        | CUDA_ERROR_ILLEGAL_INSTRUCTION
        | CUDA_ERROR_MISALIGNED_ADDRESS
        | CUDA_ERROR_LAUNCH_FAILED
        | CUDA_ERROR_LAUNCH_TIMEOUT
        | CUDA_ERROR_CONTEXT_IS_DESTROYED => Err(HalError::DeviceLost(format!(
            "{op} failed with recoverable GPU fault (CUresult={res})"
        ))),
        CUDA_ERROR_NO_BINARY_FOR_GPU
        | CUDA_ERROR_INVALID_PTX
        | CUDA_ERROR_UNSUPPORTED_PTX_VERSION
        | CUDA_ERROR_JIT_COMPILER_NOT_FOUND
        | CUDA_ERROR_NOT_SUPPORTED => Err(HalError::UnsupportedArch(format!(
            "{op} failed: unsupported GPU binary/PTX or feature (CUresult={res})"
        ))),
        CUDA_ERROR_NO_DEVICE | CUDA_ERROR_NOT_INITIALIZED | CUDA_ERROR_DEINITIALIZED => {
            Err(HalError::DriverMissing(format!(
                "{op} failed: CUDA driver unavailable or uninitialized (CUresult={res})"
            )))
        }
        CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES => Err(HalError::KernelLaunchFailed(format!(
            "{op} failed: CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES ({res})"
        ))),
        CUDA_ERROR_INVALID_VALUE
        | CUDA_ERROR_INVALID_DEVICE
        | CUDA_ERROR_INVALID_IMAGE
        | CUDA_ERROR_INVALID_CONTEXT
        | CUDA_ERROR_NOT_FOUND => Err(HalError::InvalidArg(format!(
            "{op} failed: invalid CUDA argument/handle (CUresult={res})"
        ))),
        other => Err(HalError::Internal(format!(
            "{op} failed with CUresult={other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cu_uuid_formats_canonical_nvidia_string() {
        let uuid = CUuuid {
            bytes: [
                0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
                0x77, 0x88,
            ],
        };
        assert_eq!(
            uuid.to_nvidia_string(),
            "GPU-12345678-9abc-def0-1122-334455667788"
        );
    }

    #[test]
    fn cu_stream_attr_value_is_at_least_64_bytes() {
        assert!(std::mem::size_of::<CUstreamAttrValue>() >= 64);
    }
}
