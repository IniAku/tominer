//! CUDA Graph execution engine with CUDA 12.4+ `cuGraphConditionalHandleCreate` `WHILE` loop
//! and CUDA 12.0–12.3 micro-batch stream-capture fallback (Doc 03 §4.4).

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use crate::cuda::loader::CudaApi;
use crate::cuda::sys::{
    cu_check, CUcontext, CUdeviceptr, CUfunction, CUgraph, CUgraphConditionalHandle,
    CUgraphConditionalNodeParams, CUgraphExec, CUgraphNode, CUgraphNodeParams, CUstream,
    CudaKernelNodeParamsV2, CUDA_ERROR_NOT_SUPPORTED, CUDA_KERNEL_NODE_PARAMS,
    CU_GRAPH_COND_ASSIGN_DEFAULT, CU_GRAPH_COND_TYPE_WHILE, CU_GRAPH_NODE_TYPE_CONDITIONAL,
    CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
};
use crate::device::{
    GraphBuildSpec, HitRecord, JobDeviceBindings, LaunchDims, SliceLaunchArgs, StreamHandle,
};
use crate::error::HalError;
use crate::traits::{ExecutionGraph, PingPongGraphs};

/// Minimum CUDA Driver API version (`12.4` = `12040`) required for `CU_GRAPH_COND_TYPE_WHILE`.
pub const CUDA_MIN_CONDITIONAL_GRAPH_DRIVER: i32 = 12_040;

/// Number of pre-allocated `HitRecord` slots in the zero-copy host-pinned hit ring.
pub const CUDA_HIT_RING_CAPACITY: usize = 64;

/// Selected CUDA Graph execution mode based on driver version and resolved symbols.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaGraphMode {
    /// CUDA 12.4+ device-side `WHILE` conditional graph (`cuGraphConditionalHandleCreate`).
    ConditionalWhile12_4,
    /// CUDA 12.0–12.3 single-slice stream-captured micro-batch graph fallback.
    MicroBatchFallback12_0,
}

/// Deterministically selects the CUDA Graph execution mode from the driver version (`12040` = 12.4)
/// and whether all CUDA 12.4 conditional graph symbols were resolved.
pub const fn select_cuda_graph_mode(driver_version: i32, has_cond_api: bool) -> CudaGraphMode {
    if driver_version >= CUDA_MIN_CONDITIONAL_GRAPH_DRIVER && has_cond_api {
        CudaGraphMode::ConditionalWhile12_4
    } else {
        CudaGraphMode::MicroBatchFallback12_0
    }
}

/// 64-byte cache-line-aligned host-pinned, device-mapped control block shared between host
/// `AbortFanout` and GPU CUDA Graph kernels (Doc 03 §4.4).
#[repr(C, align(64))]
pub struct CudaControlBlock {
    /// Lock-free cancellation epoch written by host `AbortFanout` and polled by device kernels.
    pub cancel_epoch: AtomicU32,
    /// Monotonic write cursor into `hit_ring` updated by device kernels.
    pub hit_ring_head: AtomicU32,
    /// Completed slice counter updated by device epilogue for freeze-watchdog heartbeats.
    pub completed_slices: AtomicU64,
    /// Cache-line padding keeping `hit_ring` 64-byte aligned.
    pub _pad: [u64; 6],
    /// Zero-copy host-visible candidate solution ring buffer.
    pub hit_ring: [HitRecord; CUDA_HIT_RING_CAPACITY],
}

/// Pre-instantiated CUDA Graph owner supporting CUDA 12.4 `WHILE` conditional cancellation
/// and CUDA 12.0–12.3 micro-batch fallback.
pub struct CudaExecutionGraph {
    api: Arc<CudaApi>,
    ctx: CUcontext,
    spec: GraphBuildSpec,
    mode: CudaGraphMode,
    control_host_ptr: *mut CudaControlBlock,
    control_device_ptr: CUdeviceptr,
    bindings: Option<JobDeviceBindings>,
    root_graph: Option<CUgraph>,
    body_graph: Option<CUgraph>,
    cond_handle: CUgraphConditionalHandle,
    graph_exec: Option<CUgraphExec>,
}

// SAFETY: `CudaExecutionGraph` is exclusively owned by one GPU worker thread (`Send`). Its
// page-locked `control_host_ptr` and CUDA graph handles are destroyed only in `Drop`/`teardown`.
unsafe impl Send for CudaExecutionGraph {}

impl CudaExecutionGraph {
    /// Allocates the 64-byte-aligned host-pinned `CudaControlBlock` via
    /// `cuMemHostAlloc(..., CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE)` and
    /// initializes the execution graph owner.
    ///
    /// # Safety
    /// `ctx` must be a valid, retained `CUcontext` that outlives the returned `CudaExecutionGraph`.
    pub unsafe fn new(
        api: Arc<CudaApi>,
        ctx: CUcontext,
        spec: GraphBuildSpec,
    ) -> Result<Self, HalError> {
        // SAFETY: Bind the owning CUDA primary context before allocating mapped pinned memory.
        cu_check(unsafe { (api.cu_ctx_set_current)(ctx) }, "cuCtxSetCurrent")?;

        let alloc_bytes = std::mem::size_of::<CudaControlBlock>();
        let mut raw_host_ptr: *mut c_void = ptr::null_mut();
        let flags = CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE;

        // SAFETY: `raw_host_ptr` is a valid out-pointer; `cuMemHostAlloc` returns page-locked
        // memory aligned to at least 4 KiB (satisfying `CudaControlBlock`'s 64-byte alignment).
        cu_check(
            unsafe { (api.cu_mem_host_alloc)(&mut raw_host_ptr, alloc_bytes, flags) },
            "cuMemHostAlloc(CudaControlBlock)",
        )?;

        // SAFETY: `raw_host_ptr` is a freshly allocated writable buffer of `alloc_bytes`.
        unsafe {
            ptr::write_bytes(raw_host_ptr.cast::<u8>(), 0, alloc_bytes);
        }

        let mut dev_ptr: CUdeviceptr = 0;
        // SAFETY: `raw_host_ptr` was allocated with `CU_MEMHOSTALLOC_DEVICEMAP`; `dev_ptr` is valid.
        if let Err(e) = cu_check(
            unsafe { (api.cu_mem_host_get_device_pointer)(&mut dev_ptr, raw_host_ptr, 0) },
            "cuMemHostGetDevicePointer_v2(CudaControlBlock)",
        ) {
            // SAFETY: Roll back `cuMemHostAlloc` on error to prevent leaking pinned host memory.
            unsafe {
                let _ = (api.cu_mem_free_host)(raw_host_ptr);
            }
            return Err(e);
        }

        let mode = select_cuda_graph_mode(
            api.driver_version,
            spec.enable_conditional_cancel && api.has_conditional_graph_api(),
        );

        Ok(Self {
            api,
            ctx,
            spec,
            mode,
            control_host_ptr: raw_host_ptr.cast::<CudaControlBlock>(),
            control_device_ptr: dev_ptr,
            bindings: None,
            root_graph: None,
            body_graph: None,
            cond_handle: 0,
            graph_exec: None,
        })
    }

    /// Returns the active graph execution mode (`ConditionalWhile12_4` or `MicroBatchFallback12_0`).
    pub const fn mode(&self) -> CudaGraphMode {
        self.mode
    }

    /// Returns the build specification used to construct this graph.
    pub const fn spec(&self) -> &GraphBuildSpec {
        &self.spec
    }

    /// Returns the device-visible base pointer to `CudaControlBlock` (offset 0 = `cancel_epoch`).
    pub const fn control_device_ptr(&self) -> u64 {
        self.control_device_ptr
    }

    /// Returns the device-visible pointer to `cancel_epoch: AtomicU32` (offset 0 of control block).
    pub const fn cancel_epoch_device_ptr(&self) -> u64 {
        self.control_device_ptr
    }

    /// Returns the current device-updated `completed_slices` counter.
    pub fn completed_slices(&self) -> u64 {
        if self.control_host_ptr.is_null() {
            return 0;
        }
        // SAFETY: `control_host_ptr` is valid for the lifetime of `self` until `cleanup()`.
        unsafe { (*self.control_host_ptr).completed_slices.load(Ordering::Acquire) }
    }

    /// Returns the current device-updated `hit_ring_head` cursor.
    pub fn hit_ring_head(&self) -> u32 {
        if self.control_host_ptr.is_null() {
            return 0;
        }
        // SAFETY: `control_host_ptr` is valid for the lifetime of `self` until `cleanup()`.
        unsafe { (*self.control_host_ptr).hit_ring_head.load(Ordering::Acquire) }
    }

    /// Returns the active CUDA 12.4 conditional handle (`0` when in micro-batch fallback mode).
    pub const fn conditional_handle(&self) -> CUgraphConditionalHandle {
        self.cond_handle
    }

    /// Constructs and instantiates a CUDA 12.4+ `CU_GRAPH_COND_TYPE_WHILE` graph containing
    /// chained `gemm_tile_node -> cond_control_node` kernels inside the conditional body graph.
    ///
    /// If the driver returns `CUDA_ERROR_NOT_SUPPORTED` from `cuGraphConditionalHandleCreate`,
    /// this method automatically downgrades `self.mode` to `MicroBatchFallback12_0` and returns
    /// `Ok(false)` so the caller can use `capture_micro_batch`.
    ///
    /// # Safety
    /// `gemm_fn` and `cond_ctrl_fn` must be valid `CUfunction` handles on `self.ctx`, and
    /// `gemm_params` / `cond_ctrl_params` must point to valid kernel arguments matching each
    /// kernel's exact parameter ABI.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn build_conditional_while_graph(
        &mut self,
        gemm_fn: CUfunction,
        gemm_dims: LaunchDims,
        shared_mem_bytes: u32,
        gemm_params: &mut [*mut c_void],
        cond_ctrl_fn: CUfunction,
        cond_ctrl_params: &mut [*mut c_void],
    ) -> Result<bool, HalError> {
        if self.mode != CudaGraphMode::ConditionalWhile12_4 {
            return Ok(false);
        }

        let (
            Some(graph_create),
            Some(cond_create),
            Some(add_node_v2),
            Some(instantiate),
            Some(graph_destroy),
        ) = (
            self.api.cu_graph_create,
            self.api.cu_graph_conditional_handle_create,
            self.api.cu_graph_add_node_v2,
            self.api.cu_graph_instantiate_with_flags,
            self.api.cu_graph_destroy,
        )
        else {
            self.mode = CudaGraphMode::MicroBatchFallback12_0;
            return Ok(false);
        };
        if self.api.cu_graph_add_kernel_node_v2.is_none()
            && self.api.cu_graph_add_kernel_node.is_none()
        {
            self.mode = CudaGraphMode::MicroBatchFallback12_0;
            return Ok(false);
        }

        // SAFETY: Bind owning CUDA context before graph creation.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;

        let mut root: CUgraph = ptr::null_mut();
        // SAFETY: `root` is a valid out-pointer.
        cu_check(unsafe { graph_create(&mut root, 0) }, "cuGraphCreate")?;

        let mut cond_handle: CUgraphConditionalHandle = 0;
        // SAFETY: `root` and `self.ctx` are valid; default launch value `1` starts the WHILE loop.
        let cond_rc = unsafe {
            cond_create(
                &mut cond_handle,
                root,
                self.ctx,
                1,
                CU_GRAPH_COND_ASSIGN_DEFAULT,
            )
        };
        if cond_rc == CUDA_ERROR_NOT_SUPPORTED {
            // SAFETY: Clean up `root` graph before falling back to micro-batch mode.
            unsafe {
                let _ = graph_destroy(root);
            }
            self.mode = CudaGraphMode::MicroBatchFallback12_0;
            return Ok(false);
        }
        if let Err(e) = cu_check(cond_rc, "cuGraphConditionalHandleCreate") {
            // SAFETY: Destroy `root` on failure to avoid leaking CUDA graph handles.
            unsafe {
                let _ = graph_destroy(root);
            }
            return Err(e);
        }

        let mut body: CUgraph = ptr::null_mut();
        let mut cond_node: CUgraphNode = ptr::null_mut();
        // Zero-initialize all 256 bytes first so reserved union tail bytes are guaranteed zero.
        let mut cond_params = CUgraphNodeParams {
            node_type: CU_GRAPH_NODE_TYPE_CONDITIONAL,
            ..Default::default()
        };
        cond_params.data.conditional = CUgraphConditionalNodeParams {
            handle: cond_handle,
            cond_type: CU_GRAPH_COND_TYPE_WHILE,
            size: 1,
            ph_graph_out: &mut body,
            ctx: self.ctx,
        };

        // SAFETY: `cond_params` is fully zero-initialized 256-byte `CUgraphNodeParams` populated
        // with `CU_GRAPH_NODE_TYPE_CONDITIONAL` and `CU_GRAPH_COND_TYPE_WHILE` per CUDA 12.4 ABI.
        if let Err(e) = cu_check(
            unsafe {
                add_node_v2(
                    &mut cond_node,
                    root,
                    ptr::null(),
                    ptr::null(),
                    0,
                    &mut cond_params,
                )
            },
            "cuGraphAddNode_v2(CONDITIONAL_WHILE)",
        ) {
            // SAFETY: Destroy `root` on error.
            unsafe {
                let _ = graph_destroy(root);
            }
            return Err(e);
        }

        // Populate conditional `body` graph: 1. gemm_tile_node -> 2. cond_control_node
        let gemm_params_ptr = if gemm_params.is_empty() {
            ptr::null_mut()
        } else {
            gemm_params.as_mut_ptr()
        };
        let mut gemm_node: CUgraphNode = ptr::null_mut();
        let gemm_rc = if let Some(add_kernel_node_v2) = self.api.cu_graph_add_kernel_node_v2 {
            let gemm_node_params = CudaKernelNodeParamsV2 {
                func: gemm_fn,
                grid_dim_x: gemm_dims.grid[0],
                grid_dim_y: gemm_dims.grid[1],
                grid_dim_z: gemm_dims.grid[2],
                block_dim_x: gemm_dims.block[0],
                block_dim_y: gemm_dims.block[1],
                block_dim_z: gemm_dims.block[2],
                shared_mem_bytes,
                kernel_params: gemm_params_ptr,
                extra: ptr::null_mut(),
                kern: ptr::null_mut(),
                ctx: ptr::null_mut(),
            };
            // SAFETY: `gemm_node_params` matches 72-byte `CUDA_KERNEL_NODE_PARAMS_v2` ABI;
            // caller guarantees `gemm_fn` and `gemm_params` match the GEMM kernel ABI.
            unsafe { add_kernel_node_v2(&mut gemm_node, body, ptr::null(), 0, &gemm_node_params) }
        } else if let Some(add_kernel_node) = self.api.cu_graph_add_kernel_node {
            let gemm_node_params = CUDA_KERNEL_NODE_PARAMS {
                func: gemm_fn,
                grid_dim_x: gemm_dims.grid[0],
                grid_dim_y: gemm_dims.grid[1],
                grid_dim_z: gemm_dims.grid[2],
                block_dim_x: gemm_dims.block[0],
                block_dim_y: gemm_dims.block[1],
                block_dim_z: gemm_dims.block[2],
                shared_mem_bytes,
                kernel_params: gemm_params_ptr,
                extra: ptr::null_mut(),
            };
            // SAFETY: `gemm_node_params` matches 56-byte v1 `CUDA_KERNEL_NODE_PARAMS` ABI;
            // caller guarantees `gemm_fn` and `gemm_params` match the GEMM kernel ABI.
            unsafe { add_kernel_node(&mut gemm_node, body, ptr::null(), 0, &gemm_node_params) }
        } else {
            unreachable!("checked kernel node symbol availability above");
        };
        if let Err(e) = cu_check(gemm_rc, "cuGraphAddKernelNode(gemm_tile)") {
            // SAFETY: Destroy `root` (which owns `body`) on error.
            unsafe {
                let _ = graph_destroy(root);
            }
            return Err(e);
        }

        // 1-warp control kernel checking host-pinned `cancel_epoch` and calling cudaGraphSetConditional.
        let ctrl_params_ptr = if cond_ctrl_params.is_empty() {
            ptr::null_mut()
        } else {
            cond_ctrl_params.as_mut_ptr()
        };
        let deps = [gemm_node];
        let mut ctrl_node: CUgraphNode = ptr::null_mut();
        let ctrl_rc = if let Some(add_kernel_node_v2) = self.api.cu_graph_add_kernel_node_v2 {
            let ctrl_node_params = CudaKernelNodeParamsV2 {
                func: cond_ctrl_fn,
                grid_dim_x: 1,
                grid_dim_y: 1,
                grid_dim_z: 1,
                block_dim_x: 32,
                block_dim_y: 1,
                block_dim_z: 1,
                shared_mem_bytes: 0,
                kernel_params: ctrl_params_ptr,
                extra: ptr::null_mut(),
                kern: ptr::null_mut(),
                ctx: ptr::null_mut(),
            };
            // SAFETY: `ctrl_node_params` matches 72-byte `CUDA_KERNEL_NODE_PARAMS_v2` ABI;
            // `deps` chains `cond_control_node` strictly after `gemm_tile_node`.
            unsafe {
                add_kernel_node_v2(&mut ctrl_node, body, deps.as_ptr(), 1, &ctrl_node_params)
            }
        } else if let Some(add_kernel_node) = self.api.cu_graph_add_kernel_node {
            let ctrl_node_params = CUDA_KERNEL_NODE_PARAMS {
                func: cond_ctrl_fn,
                grid_dim_x: 1,
                grid_dim_y: 1,
                grid_dim_z: 1,
                block_dim_x: 32,
                block_dim_y: 1,
                block_dim_z: 1,
                shared_mem_bytes: 0,
                kernel_params: ctrl_params_ptr,
                extra: ptr::null_mut(),
            };
            // SAFETY: `ctrl_node_params` matches 56-byte v1 `CUDA_KERNEL_NODE_PARAMS` ABI;
            // `deps` chains `cond_control_node` strictly after `gemm_tile_node`.
            unsafe { add_kernel_node(&mut ctrl_node, body, deps.as_ptr(), 1, &ctrl_node_params) }
        } else {
            unreachable!("checked kernel node symbol availability above");
        };
        if let Err(e) = cu_check(ctrl_rc, "cuGraphAddKernelNode(cond_control)") {
            // SAFETY: Destroy `root` on error.
            unsafe {
                let _ = graph_destroy(root);
            }
            return Err(e);
        }

        let mut exec: CUgraphExec = ptr::null_mut();
        // SAFETY: `root` is a valid populated conditional `CUgraph`.
        if let Err(e) = cu_check(
            unsafe { instantiate(&mut exec, root, 0) },
            "cuGraphInstantiateWithFlags(WHILE)",
        ) {
            // SAFETY: Destroy `root` on instantiation error.
            unsafe {
                let _ = graph_destroy(root);
            }
            return Err(e);
        }

        self.destroy_graphs_if_present();
        self.root_graph = Some(root);
        self.body_graph = Some(body);
        self.cond_handle = cond_handle;
        self.graph_exec = Some(exec);
        Ok(true)
    }

    /// Captures a single-slice micro-batch graph on `stream` (CUDA 12.0–12.3 fallback path).
    pub fn capture_micro_batch<F>(
        &mut self,
        stream: StreamHandle,
        record_ops: F,
    ) -> Result<(), HalError>
    where
        F: FnOnce() -> Result<(), HalError>,
    {
        let (Some(end_cap), Some(instantiate), Some(destroy_graph)) = (
            self.api.cu_stream_end_capture,
            self.api.cu_graph_instantiate_with_flags,
            self.api.cu_graph_destroy,
        ) else {
            return Err(HalError::UnsupportedArch(
                "loaded CUDA driver does not expose CUDA Graph capture symbols".into(),
            ));
        };

        // SAFETY: Bind owning CUDA context before stream capture.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;

        let cu_stream = stream.0 as usize as CUstream;
        if let Some(begin_cap) = self.api.cu_stream_begin_capture {
            // SAFETY: `cu_stream` is a valid non-blocking `CUstream` on `self.ctx`.
            cu_check(
                unsafe { begin_cap(cu_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
                "cuStreamBeginCapture",
            )?;
        } else if let (Some(graph_create), Some(begin_to_graph)) = (
            self.api.cu_graph_create,
            self.api.cu_stream_begin_capture_to_graph,
        ) {
            let mut target_graph: CUgraph = ptr::null_mut();
            // SAFETY: `target_graph` is a valid out-pointer.
            cu_check(unsafe { graph_create(&mut target_graph, 0) }, "cuGraphCreate")?;
            // SAFETY: Capture into `target_graph` with thread-local capture mode.
            if let Err(e) = cu_check(
                unsafe {
                    begin_to_graph(
                        cu_stream,
                        target_graph,
                        ptr::null(),
                        ptr::null(),
                        0,
                        CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )
                },
                "cuStreamBeginCaptureToGraph",
            ) {
                // SAFETY: Clean up `target_graph` if capture failed to begin.
                unsafe {
                    let _ = destroy_graph(target_graph);
                }
                return Err(e);
            }
        } else {
            return Err(HalError::UnsupportedArch(
                "loaded CUDA driver lacks cuStreamBeginCapture".into(),
            ));
        }

        let record_res = record_ops();

        let mut captured: CUgraph = ptr::null_mut();
        // SAFETY: Always end capture to return `cu_stream` to normal non-capturing state.
        let end_res = cu_check(
            unsafe { end_cap(cu_stream, &mut captured) },
            "cuStreamEndCapture",
        );

        if let Err(e) = record_res {
            if !captured.is_null() {
                // SAFETY: Destroy captured graph handle before returning `record_ops` error.
                unsafe {
                    let _ = destroy_graph(captured);
                }
            }
            return Err(e);
        }
        if let Err(e) = end_res {
            if !captured.is_null() {
                // SAFETY: Release any non-null graph handle returned alongside an error.
                unsafe {
                    let _ = destroy_graph(captured);
                }
            }
            return Err(e);
        }

        let mut exec: CUgraphExec = ptr::null_mut();
        // SAFETY: `captured` is a valid `CUgraph` returned by `cuStreamEndCapture`.
        let inst_res = cu_check(
            unsafe { instantiate(&mut exec, captured, 0) },
            "cuGraphInstantiateWithFlags",
        );
        // SAFETY: `captured` is no longer needed once instantiated (or on error).
        unsafe {
            let _ = destroy_graph(captured);
        }
        inst_res?;

        self.destroy_graphs_if_present();
        self.graph_exec = Some(exec);
        Ok(())
    }

    /// Pre-uploads the instantiated `CUgraphExec` to the GPU via `cuGraphUpload` so the first
    /// `cuGraphLaunch` avoids lazy upload stalls (`P0-4`). No-op if `cuGraphUpload` is unavailable.
    pub fn upload(&self, stream: StreamHandle) -> Result<(), HalError> {
        let Some(exec) = self.graph_exec else {
            return Err(HalError::InvalidArg(
                "CudaExecutionGraph::upload called before graph instantiation".into(),
            ));
        };
        let Some(upload_fn) = self.api.cu_graph_upload else {
            return Ok(());
        };
        // SAFETY: Bind owning CUDA context before `cuGraphUpload`.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `exec` is a valid instantiated `CUgraphExec` and `stream` is a valid `CUstream`.
        cu_check(
            unsafe { upload_fn(exec, stream.0 as usize as CUstream) },
            "cuGraphUpload",
        )
    }

    fn destroy_graphs_if_present(&mut self) {
        if self.graph_exec.is_some() || self.root_graph.is_some() {
            // SAFETY: Bind owning CUDA context before destroying graph handles on this thread.
            unsafe {
                let _ = (self.api.cu_ctx_set_current)(self.ctx);
            }
        }
        if let Some(exec) = self.graph_exec.take() {
            if let Some(destroy_exec) = self.api.cu_graph_exec_destroy {
                // SAFETY: `exec` is a valid `CUgraphExec` owned exclusively by `self`.
                unsafe {
                    let _ = destroy_exec(exec);
                }
            }
        }
        if let Some(root) = self.root_graph.take() {
            if let Some(destroy_graph) = self.api.cu_graph_destroy {
                // SAFETY: `root` is a valid `CUgraph` owned exclusively by `self` (destroying
                // `root` also releases any child `body_graph`).
                unsafe {
                    let _ = destroy_graph(root);
                }
            }
        }
        self.body_graph = None;
        self.cond_handle = 0;
    }

    fn cleanup(&mut self) {
        if self.graph_exec.is_some()
            || self.root_graph.is_some()
            || !self.control_host_ptr.is_null()
        {
            // SAFETY: Bind owning CUDA context before releasing graph or pinned host resources.
            unsafe {
                let _ = (self.api.cu_ctx_set_current)(self.ctx);
            }
        }
        self.destroy_graphs_if_present();
        if !self.control_host_ptr.is_null() {
            let raw = self.control_host_ptr.cast::<c_void>();
            self.control_host_ptr = ptr::null_mut();
            self.control_device_ptr = 0;
            // SAFETY: `raw` was allocated by `cuMemHostAlloc` in `Self::new` and is freed
            // exactly once here with `self.ctx` bound.
            unsafe {
                let _ = (self.api.cu_mem_free_host)(raw);
            }
        }
    }
}

impl Drop for CudaExecutionGraph {
    fn drop(&mut self) {
        self.cleanup();
    }
}

impl ExecutionGraph for CudaExecutionGraph {
    fn supports_device_conditional(&self) -> bool {
        self.mode == CudaGraphMode::ConditionalWhile12_4
    }

    fn update_job_bindings(&mut self, bindings: &JobDeviceBindings) -> Result<(), HalError> {
        self.bindings = Some(*bindings);
        self.destroy_graphs_if_present();
        Ok(())
    }

    fn launch_slice(
        &mut self,
        active_stream: StreamHandle,
        _slice_args: &SliceLaunchArgs,
    ) -> Result<(), HalError> {
        let Some(exec) = self.graph_exec else {
            return Err(HalError::InvalidArg(
                "CudaExecutionGraph::launch_slice called before graph instantiation".into(),
            ));
        };
        let Some(launch) = self.api.cu_graph_launch else {
            return Err(HalError::UnsupportedArch(
                "loaded CUDA driver lacks cuGraphLaunch".into(),
            ));
        };
        // SAFETY: Bind owning CUDA context before launching the instantiated graph.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `exec` is a valid instantiated `CUgraphExec` and `active_stream` is a valid
        // `CUstream` on `self.ctx`. Zero heap allocations occur in this hot path.
        cu_check(
            unsafe { launch(exec, active_stream.0 as usize as CUstream) },
            "cuGraphLaunch",
        )
    }

    fn cancel_epoch_ptr(&self) -> *const AtomicU32 {
        if self.control_host_ptr.is_null() {
            ptr::null()
        } else {
            // SAFETY: `control_host_ptr` is 64-byte aligned, non-null, and lives until `cleanup()`;
            // `cancel_epoch` is at offset 0 of `CudaControlBlock`.
            unsafe { &(*self.control_host_ptr).cancel_epoch as *const AtomicU32 }
        }
    }

    fn teardown(mut self: Box<Self>) -> Result<(), HalError> {
        self.cleanup();
        Ok(())
    }
}

/// Number of double-buffered ping-pong pipeline slots (`slot in 0..2`).
pub const CUDA_PING_PONG_SLOTS: usize = 2;

/// Reusable 2-slot ping-pong `(chunk, slot)` CUDA Graph pool (`P0-4`).
///
/// Pre-captures and uploads (`cuGraphUpload`) one `CUgraphExec` per `(chunk, slot)` pair
/// (`slot in {0, 1}`), allowing `< 3 us` zero-allocation `launch_slot` dispatch while
/// overlapping slot `s` compute with slot `s ^ 1` preparation.
pub struct CudaPingPongGraphPool {
    api: Arc<CudaApi>,
    ctx: CUcontext,
    num_chunks: usize,
    execs: Vec<[Option<CUgraphExec>; CUDA_PING_PONG_SLOTS]>,
}

// SAFETY: `CudaPingPongGraphPool` is owned exclusively by one GPU worker thread (`Send`), and
// every captured `CUgraphExec` is destroyed on `invalidate_all` / `Drop`.
unsafe impl Send for CudaPingPongGraphPool {}

impl CudaPingPongGraphPool {
    /// Creates an empty 2-slot ping-pong graph pool sized for `num_chunks` chunk steps.
    ///
    /// # Safety
    /// `ctx` must be a valid retained `CUcontext` that outlives the returned pool.
    pub unsafe fn new(
        api: Arc<CudaApi>,
        ctx: CUcontext,
        num_chunks: usize,
    ) -> Result<Self, HalError> {
        if num_chunks == 0 {
            return Err(HalError::InvalidArg(
                "CudaPingPongGraphPool requires num_chunks >= 1".into(),
            ));
        }
        Ok(Self {
            api,
            ctx,
            num_chunks,
            execs: vec![[None, None]; num_chunks],
        })
    }

    /// Returns the configured number of chunk steps in this pool.
    pub fn num_chunks(&self) -> usize {
        self.num_chunks
    }

    /// Returns `true` if `(chunk, slot)` already has a captured `CUgraphExec`.
    pub fn is_slot_captured(&self, chunk: usize, slot: usize) -> bool {
        chunk < self.num_chunks
            && slot < CUDA_PING_PONG_SLOTS
            && self.execs[chunk][slot].is_some()
    }

    /// Captures stream operations recorded by `record_ops` on `stream` into `(chunk, slot)`,
    /// instantiates the `CUgraphExec`, and immediately pre-uploads it via `cuGraphUpload`.
    pub fn capture_and_upload_slot<F>(
        &mut self,
        chunk: usize,
        slot: usize,
        stream: StreamHandle,
        record_ops: F,
    ) -> Result<(), HalError>
    where
        F: FnOnce() -> Result<(), HalError>,
    {
        if chunk >= self.num_chunks || slot >= CUDA_PING_PONG_SLOTS {
            return Err(HalError::InvalidArg(format!(
                "ping-pong graph index ({chunk}, {slot}) out of bounds ({}, {CUDA_PING_PONG_SLOTS})",
                self.num_chunks
            )));
        }
        let (Some(begin_cap), Some(end_cap), Some(instantiate), Some(destroy_graph)) = (
            self.api.cu_stream_begin_capture,
            self.api.cu_stream_end_capture,
            self.api.cu_graph_instantiate_with_flags,
            self.api.cu_graph_destroy,
        ) else {
            return Err(HalError::UnsupportedArch(
                "loaded CUDA driver lacks CUDA Graph capture symbols".into(),
            ));
        };

        // SAFETY: Bind owning CUDA primary context before stream capture.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;

        let cu_stream = stream.0 as usize as CUstream;
        // SAFETY: `cu_stream` is a valid non-blocking `CUstream` on `self.ctx`.
        cu_check(
            unsafe { begin_cap(cu_stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture(ping_pong)",
        )?;

        let record_res = record_ops();

        let mut captured: CUgraph = ptr::null_mut();
        // SAFETY: Always end capture to restore `cu_stream` to normal mode.
        let end_res = cu_check(
            unsafe { end_cap(cu_stream, &mut captured) },
            "cuStreamEndCapture(ping_pong)",
        );

        if let Err(e) = record_res {
            if !captured.is_null() {
                // SAFETY: Destroy captured graph handle before returning `record_ops` error.
                unsafe {
                    let _ = destroy_graph(captured);
                }
            }
            return Err(e);
        }
        if let Err(e) = end_res {
            if !captured.is_null() {
                // SAFETY: Release any non-null graph handle returned alongside an error.
                unsafe {
                    let _ = destroy_graph(captured);
                }
            }
            return Err(e);
        }

        let mut exec: CUgraphExec = ptr::null_mut();
        // SAFETY: `captured` is a valid `CUgraph` returned by `cuStreamEndCapture`.
        let inst_res = cu_check(
            unsafe { instantiate(&mut exec, captured, 0) },
            "cuGraphInstantiateWithFlags(ping_pong)",
        );
        // SAFETY: Release temporary `CUgraph` template immediately after instantiation.
        unsafe {
            let _ = destroy_graph(captured);
        }
        inst_res?;

        if let Some(upload_fn) = self.api.cu_graph_upload {
            // SAFETY: Pre-upload instantiated `CUgraphExec` on `cu_stream` for zero-jitter first launch.
            if let Err(e) = cu_check(unsafe { upload_fn(exec, cu_stream) }, "cuGraphUpload(ping_pong)") {
                if let Some(destroy_exec) = self.api.cu_graph_exec_destroy {
                    // SAFETY: Destroy `exec` on upload failure to avoid leaking CUDA handles.
                    unsafe {
                        let _ = destroy_exec(exec);
                    }
                }
                return Err(e);
            }
        }

        if let Some(old_exec) = self.execs[chunk][slot].replace(exec) {
            if let Some(destroy_exec) = self.api.cu_graph_exec_destroy {
                // SAFETY: Destroy replaced `CUgraphExec` owned exclusively by `self`.
                unsafe {
                    let _ = destroy_exec(old_exec);
                }
            }
        }
        Ok(())
    }

    /// Launches the pre-captured `CUgraphExec` for `(chunk, slot)` on `stream` with zero heap
    /// allocations in the hot dispatch path.
    pub fn launch_slot(
        &self,
        chunk: usize,
        slot: usize,
        stream: StreamHandle,
    ) -> Result<(), HalError> {
        if chunk >= self.num_chunks || slot >= CUDA_PING_PONG_SLOTS {
            return Err(HalError::InvalidArg(format!(
                "ping-pong graph index ({chunk}, {slot}) out of bounds"
            )));
        }
        let Some(exec) = self.execs[chunk][slot] else {
            return Err(HalError::InvalidArg(format!(
                "ping-pong graph slot ({chunk}, {slot}) has not been captured"
            )));
        };
        let Some(launch_fn) = self.api.cu_graph_launch else {
            return Err(HalError::UnsupportedArch(
                "loaded CUDA driver lacks cuGraphLaunch".into(),
            ));
        };
        // SAFETY: Bind owning CUDA context before launching graph.
        cu_check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: `exec` is a valid instantiated `CUgraphExec` and `stream` is a valid `CUstream`.
        cu_check(
            unsafe { launch_fn(exec, stream.0 as usize as CUstream) },
            "cuGraphLaunch(ping_pong)",
        )
    }

    /// Destroys all captured `CUgraphExec` instances (e.g., on job geometry switch).
    pub fn invalidate_all(&mut self) {
        if let Some(destroy_exec) = self.api.cu_graph_exec_destroy {
            let mut ctx_bound = false;
            for pair in &mut self.execs {
                for slot in pair.iter_mut() {
                    if let Some(exec) = slot.take() {
                        if !ctx_bound {
                            // SAFETY: Bind owning CUDA context before destroying graph handles.
                            unsafe {
                                let _ = (self.api.cu_ctx_set_current)(self.ctx);
                            }
                            ctx_bound = true;
                        }
                        // SAFETY: `exec` is owned exclusively by `self` and destroyed once here.
                        unsafe {
                            let _ = destroy_exec(exec);
                        }
                    }
                }
            }
        } else {
            for pair in &mut self.execs {
                pair[0] = None;
                pair[1] = None;
            }
        }
    }
}

impl Drop for CudaPingPongGraphPool {
    fn drop(&mut self) {
        self.invalidate_all();
    }
}

impl PingPongGraphs for CudaPingPongGraphPool {
    fn supports_graphs(&self) -> bool {
        self.api.cu_stream_begin_capture.is_some()
            && self.api.cu_stream_end_capture.is_some()
            && self.api.cu_graph_instantiate_with_flags.is_some()
            && self.api.cu_graph_launch.is_some()
    }

    fn is_slot_captured(&self, chunk: usize, slot: usize) -> bool {
        CudaPingPongGraphPool::is_slot_captured(self, chunk, slot)
    }

    fn capture_and_upload_slot(
        &mut self,
        chunk: usize,
        slot: usize,
        stream: StreamHandle,
        record_ops: &mut dyn FnMut() -> Result<(), HalError>,
    ) -> Result<(), HalError> {
        CudaPingPongGraphPool::capture_and_upload_slot(self, chunk, slot, stream, record_ops)
    }

    fn launch_slot(
        &self,
        chunk: usize,
        slot: usize,
        stream: StreamHandle,
    ) -> Result<(), HalError> {
        CudaPingPongGraphPool::launch_slot(self, chunk, slot, stream)
    }

    fn invalidate_all(&mut self) {
        CudaPingPongGraphPool::invalidate_all(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_block_layout_is_64_byte_aligned() {
        assert_eq!(std::mem::align_of::<CudaControlBlock>(), 64);
        assert_eq!(
            std::mem::size_of::<CudaControlBlock>(),
            64 + CUDA_HIT_RING_CAPACITY * std::mem::size_of::<HitRecord>()
        );
    }
}
