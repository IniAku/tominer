//! HIP micro-batch execution graphs & 2-slot ping-pong graph helpers with coherent
//! host-pinned `cancel_epoch` (Doc 03 §5.3 & P0-4).

use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::atomic::AtomicU32;
use std::sync::Arc;

use crate::device::{GraphBuildSpec, JobDeviceBindings, SliceLaunchArgs, StreamHandle};
use crate::error::HalError;
use crate::hip::loader::HipApi;
use crate::hip::sys::{
    hip_check, HipGraphExec, HipStream, HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_MAPPED,
    HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL,
};
use crate::traits::{ExecutionGraph, PingPongGraphs};

/// Shared helper that captures a HIP stream sequence into an instantiated `hipGraphExec_t`
/// and pre-uploads it onto `stream` when `hipGraphUpload` is exposed by the runtime.
fn capture_and_upload_graph<F>(
    api: &HipApi,
    device_ordinal: c_int,
    stream: StreamHandle,
    record_ops: F,
) -> Result<HipGraphExec, HalError>
where
    F: FnOnce() -> Result<(), HalError>,
{
    let (Some(begin_cap), Some(end_cap), Some(instantiate), Some(destroy_graph)) = (
        api.hip_stream_begin_capture,
        api.hip_stream_end_capture,
        api.hip_graph_instantiate,
        api.hip_graph_destroy,
    ) else {
        return Err(HalError::UnsupportedArch(
            "loaded HIP runtime does not expose HIP Graph capture symbols".into(),
        ));
    };

    // SAFETY: Selecting owning HIP device before stream capture.
    hip_check(unsafe { (api.hip_set_device)(device_ordinal) }, "hipSetDevice")?;

    let hip_stream = stream.0 as usize as HipStream;
    // SAFETY: `hip_stream` is a valid non-blocking stream created by `HipDevice`.
    hip_check(
        unsafe { begin_cap(hip_stream, HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
        "hipStreamBeginCapture",
    )?;

    let record_res = record_ops();

    let mut graph = ptr::null_mut();
    // SAFETY: Always end capture to leave the stream in a clean non-capturing state.
    let end_res = hip_check(
        unsafe { end_cap(hip_stream, &mut graph) },
        "hipStreamEndCapture",
    );

    if let Err(e) = record_res {
        if !graph.is_null() {
            // SAFETY: Destroy captured graph handle before returning `record_ops` error.
            unsafe {
                let _ = destroy_graph(graph);
            }
        }
        return Err(e);
    }
    if let Err(e) = end_res {
        if !graph.is_null() {
            // SAFETY: Destroy any non-null graph handle returned alongside an error.
            unsafe {
                let _ = destroy_graph(graph);
            }
        }
        return Err(e);
    }

    let mut exec = ptr::null_mut();
    // SAFETY: `graph` is a valid captured `hipGraph_t`; error log pointers are optional NULL.
    let inst_res = hip_check(
        unsafe { instantiate(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0) },
        "hipGraphInstantiate",
    );
    // SAFETY: `graph` is no longer needed once instantiated (or on instantiation error).
    unsafe {
        let _ = destroy_graph(graph);
    }
    inst_res?;

    if let Some(upload) = api.hip_graph_upload {
        // SAFETY: `exec` is a freshly instantiated `hipGraphExec_t` and `hip_stream` is valid.
        if let Err(e) = hip_check(unsafe { upload(exec, hip_stream) }, "hipGraphUpload") {
            if let Some(destroy_exec) = api.hip_graph_exec_destroy {
                // SAFETY: Free `exec` on upload failure to avoid leaking graph resources.
                unsafe {
                    let _ = destroy_exec(exec);
                }
            }
            return Err(e);
        }
    }

    Ok(exec)
}

/// Allocates a 64-byte cache-line-aligned coherent mapped host control block for `cancel_epoch`.
fn alloc_cancel_epoch_block(api: &HipApi, device_ordinal: c_int) -> Result<(*mut u8, u64), HalError> {
    // SAFETY: Setting the active HIP device ordinal prior to allocating mapped host memory.
    hip_check(unsafe { (api.hip_set_device)(device_ordinal) }, "hipSetDevice")?;

    let mut host_ptr: *mut c_void = ptr::null_mut();
    let flags = HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT;
    // SAFETY: `host_ptr` is a valid out-pointer; allocates 64 bytes (one cache line) of
    // coherent mapped host memory for `cancel_epoch: AtomicU32`.
    hip_check(
        unsafe { (api.hip_host_malloc)(&mut host_ptr, 64, flags) },
        "hipHostMalloc(cancel_epoch)",
    )?;

    // SAFETY: `host_ptr` is a freshly allocated valid 64-byte host-accessible buffer.
    unsafe {
        ptr::write_bytes(host_ptr as *mut u8, 0, 64);
    }

    let mut dev_ptr: *mut c_void = ptr::null_mut();
    // SAFETY: `host_ptr` was allocated with `HIP_HOST_MALLOC_MAPPED`; `dev_ptr` is valid.
    if let Err(e) = hip_check(
        unsafe { (api.hip_host_get_device_pointer)(&mut dev_ptr, host_ptr, 0) },
        "hipHostGetDevicePointer(cancel_epoch)",
    ) {
        // SAFETY: Roll back `hipHostMalloc` on failure to avoid leaking pinned memory.
        unsafe {
            let _ = (api.hip_host_free)(host_ptr);
        }
        return Err(e);
    }

    Ok((host_ptr as *mut u8, dev_ptr as usize as u64))
}

/// HIP `ExecutionGraph` owning a coherent host-pinned `cancel_epoch` slot and optional
/// instantiated `hipGraphExec_t`.
pub struct HipExecutionGraph {
    api: Arc<HipApi>,
    device_ordinal: c_int,
    spec: GraphBuildSpec,
    cancel_host_ptr: *mut u8,
    cancel_device_ptr: u64,
    bindings: Option<JobDeviceBindings>,
    graph_exec: Option<HipGraphExec>,
}

// SAFETY: `HipExecutionGraph` is exclusively owned by a single GPU worker thread (`Send`),
// and its `cancel_host_ptr` is page-locked coherent HIP memory freed only in `Drop`/`teardown`.
unsafe impl Send for HipExecutionGraph {}

impl HipExecutionGraph {
    /// Allocates coherent host-pinned `cancel_epoch` memory and initializes the graph owner.
    pub fn new(
        api: Arc<HipApi>,
        device_ordinal: c_int,
        spec: GraphBuildSpec,
    ) -> Result<Self, HalError> {
        let (cancel_host_ptr, cancel_device_ptr) = alloc_cancel_epoch_block(&api, device_ordinal)?;
        Ok(Self {
            api,
            device_ordinal,
            spec,
            cancel_host_ptr,
            cancel_device_ptr,
            bindings: None,
            graph_exec: None,
        })
    }

    /// Returns the device-visible pointer to the coherent `cancel_epoch: AtomicU32` word
    /// passed into HIP NoisyGEMM workgroups for sub-slice cooperative cancellation.
    pub const fn cancel_epoch_device_ptr(&self) -> u64 {
        self.cancel_device_ptr
    }

    /// Returns the build spec for this graph.
    pub const fn spec(&self) -> &GraphBuildSpec {
        &self.spec
    }

    /// Returns `true` when an instantiated `hipGraphExec_t` is currently captured and ready.
    pub const fn has_captured_exec(&self) -> bool {
        self.graph_exec.is_some()
    }

    /// Destroys any currently captured `hipGraphExec_t` (e.g. on job geometry switch).
    pub fn invalidate_exec(&mut self) {
        self.destroy_exec_if_present();
    }

    /// Captures and uploads a sequence of HIP operations issued on `stream` into an executable graph.
    pub fn capture_from_stream<F>(&mut self, stream: StreamHandle, record_ops: F) -> Result<(), HalError>
    where
        F: FnOnce() -> Result<(), HalError>,
    {
        let exec = capture_and_upload_graph(&self.api, self.device_ordinal, stream, record_ops)?;
        self.destroy_exec_if_present();
        self.graph_exec = Some(exec);
        Ok(())
    }

    /// Captures and uploads into this graph only if no executable graph is currently cached.
    pub fn capture_if_empty<F>(&mut self, stream: StreamHandle, record_ops: F) -> Result<(), HalError>
    where
        F: FnOnce() -> Result<(), HalError>,
    {
        if self.graph_exec.is_none() {
            self.capture_from_stream(stream, record_ops)?;
        }
        Ok(())
    }

    fn destroy_exec_if_present(&mut self) {
        if let Some(exec) = self.graph_exec.take() {
            if let Some(destroy_exec) = self.api.hip_graph_exec_destroy {
                // SAFETY: `exec` is a valid `hipGraphExec_t` owned exclusively by `self`.
                unsafe {
                    let _ = destroy_exec(exec);
                }
            }
        }
    }

    fn cleanup(&mut self) {
        self.destroy_exec_if_present();
        if !self.cancel_host_ptr.is_null() {
            let ptr_to_free = self.cancel_host_ptr as *mut c_void;
            self.cancel_host_ptr = ptr::null_mut();
            self.cancel_device_ptr = 0;
            // SAFETY: `ptr_to_free` was allocated with `hipHostMalloc` in `Self::new` and is
            // freed exactly once here.
            unsafe {
                let _ = (self.api.hip_host_free)(ptr_to_free);
            }
        }
    }
}

impl Drop for HipExecutionGraph {
    fn drop(&mut self) {
        self.cleanup();
    }
}

impl ExecutionGraph for HipExecutionGraph {
    fn supports_device_conditional(&self) -> bool {
        // HIP uses coherent `cancel_epoch` workgroup polling + micro-batch graphs rather than
        // CUDA 12.4 `cuGraphConditionalHandleCreate`.
        false
    }

    fn update_job_bindings(&mut self, bindings: &JobDeviceBindings) -> Result<(), HalError> {
        self.bindings = Some(*bindings);
        self.destroy_exec_if_present();
        Ok(())
    }

    fn launch_slice(
        &mut self,
        active_stream: StreamHandle,
        _slice_args: &SliceLaunchArgs,
    ) -> Result<(), HalError> {
        if let (Some(exec), Some(launch)) = (self.graph_exec, self.api.hip_graph_launch) {
            // SAFETY: Setting owning HIP device and launching our instantiated `hipGraphExec_t`
            // on the caller-provided active `hipStream_t`.
            hip_check(
                unsafe { (self.api.hip_set_device)(self.device_ordinal) },
                "hipSetDevice",
            )?;
            let hip_stream = active_stream.0 as usize as HipStream;
            // SAFETY: `exec` is a live instantiated `hipGraphExec_t` owned by `self` and
            // `hip_stream` is a valid stream on the active device.
            hip_check(unsafe { launch(exec, hip_stream) }, "hipGraphLaunch")?;
        }
        Ok(())
    }

    fn cancel_epoch_ptr(&self) -> *const AtomicU32 {
        self.cancel_host_ptr as *const AtomicU32
    }

    fn teardown(mut self: Box<Self>) -> Result<(), HalError> {
        self.cleanup();
        Ok(())
    }
}

/// 2-slot double-buffered ping-pong HIP Graph manager (`slot ∈ {0, 1}`) for overlapping
/// nonce preparation on `shadow_stream` with GEMM graph execution on `active_stream` (P0-4).
pub struct HipPingPongGraphs {
    api: Arc<HipApi>,
    device_ordinal: c_int,
    cancel_host_ptr: *mut u8,
    cancel_device_ptr: u64,
    slots: [Option<HipGraphExec>; 2],
}

// SAFETY: `HipPingPongGraphs` is owned by a single GPU worker thread; `cancel_host_ptr` is
// coherent pinned HIP memory freed once on `Drop`.
unsafe impl Send for HipPingPongGraphs {}

impl HipPingPongGraphs {
    /// Allocates coherent mapped `cancel_epoch` control memory and empty `[slot 0, slot 1]` graphs.
    pub fn new(api: Arc<HipApi>, device_ordinal: c_int) -> Result<Self, HalError> {
        let (cancel_host_ptr, cancel_device_ptr) = alloc_cancel_epoch_block(&api, device_ordinal)?;
        Ok(Self {
            api,
            device_ordinal,
            cancel_host_ptr,
            cancel_device_ptr,
            slots: [None, None],
        })
    }

    /// Returns `true` if the loaded HIP runtime supports graph capture & launch.
    pub fn supports_graphs(&self) -> bool {
        self.api.supports_graphs()
    }

    /// Returns the coherent host pointer to `cancel_epoch: AtomicU32`.
    pub fn cancel_epoch_ptr(&self) -> *const AtomicU32 {
        self.cancel_host_ptr as *const AtomicU32
    }

    /// Returns the device-visible pointer to `cancel_epoch: AtomicU32`.
    pub const fn cancel_epoch_device_ptr(&self) -> u64 {
        self.cancel_device_ptr
    }

    /// Returns `true` if `slot & 1` currently holds an instantiated `hipGraphExec_t`.
    pub fn slot_ready(&self, slot: usize) -> bool {
        self.slots[slot & 1].is_some()
    }

    /// Captures and pre-uploads the HIP stream operations into `slot & 1`.
    pub fn capture_slot<F>(
        &mut self,
        slot: usize,
        stream: StreamHandle,
        record_ops: F,
    ) -> Result<(), HalError>
    where
        F: FnOnce() -> Result<(), HalError>,
    {
        let idx = slot & 1;
        let exec = capture_and_upload_graph(&self.api, self.device_ordinal, stream, record_ops)?;
        self.destroy_slot(idx);
        self.slots[idx] = Some(exec);
        Ok(())
    }

    /// Launches the pre-captured graph in `slot & 1` on `stream`.
    pub fn launch_slot(&self, slot: usize, stream: StreamHandle) -> Result<(), HalError> {
        let idx = slot & 1;
        let exec = self.slots[idx].ok_or_else(|| {
            HalError::InvalidArg(format!("HIP ping-pong graph slot {idx} not captured"))
        })?;
        let launch = self.api.hip_graph_launch.ok_or_else(|| {
            HalError::UnsupportedArch("loaded HIP runtime lacks hipGraphLaunch".into())
        })?;

        // SAFETY: Select owning HIP device before graph launch.
        hip_check(
            unsafe { (self.api.hip_set_device)(self.device_ordinal) },
            "hipSetDevice",
        )?;
        // SAFETY: `exec` is a live `hipGraphExec_t` owned by `self` and `stream` is valid.
        hip_check(
            unsafe { launch(exec, stream.0 as usize as HipStream) },
            "hipGraphLaunch",
        )
    }

    /// Destroys both captured graph slots (call on job switch or geometry change).
    pub fn invalidate_all(&mut self) {
        self.destroy_slot(0);
        self.destroy_slot(1);
    }

    fn destroy_slot(&mut self, idx: usize) {
        if let Some(exec) = self.slots[idx].take() {
            if let Some(destroy_exec) = self.api.hip_graph_exec_destroy {
                // SAFETY: `exec` is a valid `hipGraphExec_t` owned exclusively by `self`.
                unsafe {
                    let _ = destroy_exec(exec);
                }
            }
        }
    }
}

impl Drop for HipPingPongGraphs {
    fn drop(&mut self) {
        self.invalidate_all();
        if !self.cancel_host_ptr.is_null() {
            let ptr_to_free = self.cancel_host_ptr as *mut c_void;
            self.cancel_host_ptr = ptr::null_mut();
            self.cancel_device_ptr = 0;
            // SAFETY: `ptr_to_free` was allocated with `hipHostMalloc` in `Self::new`.
            unsafe {
                let _ = (self.api.hip_host_free)(ptr_to_free);
            }
        }
    }
}

/// Chunk-indexed 2-slot ping-pong HIP Graph pool implementing [`PingPongGraphs`].
pub struct HipChunkedPingPongGraphs {
    chunks: Vec<HipPingPongGraphs>,
}

impl HipChunkedPingPongGraphs {
    pub fn new(
        api: Arc<HipApi>,
        device_ordinal: c_int,
        num_chunks: usize,
    ) -> Result<Self, HalError> {
        let count = num_chunks.max(1);
        let mut chunks = Vec::with_capacity(count);
        for _ in 0..count {
            chunks.push(HipPingPongGraphs::new(Arc::clone(&api), device_ordinal)?);
        }
        Ok(Self { chunks })
    }
}

impl PingPongGraphs for HipChunkedPingPongGraphs {
    fn supports_graphs(&self) -> bool {
        self.chunks
            .first()
            .is_some_and(HipPingPongGraphs::supports_graphs)
    }

    fn is_slot_captured(&self, chunk: usize, slot: usize) -> bool {
        self.chunks
            .get(chunk)
            .is_some_and(|g| g.slot_ready(slot))
    }

    fn capture_and_upload_slot(
        &mut self,
        chunk: usize,
        slot: usize,
        stream: StreamHandle,
        record_ops: &mut dyn FnMut() -> Result<(), HalError>,
    ) -> Result<(), HalError> {
        let len = self.chunks.len();
        let g = self.chunks.get_mut(chunk).ok_or_else(|| {
            HalError::InvalidArg(format!(
                "HIP ping-pong chunk {chunk} out of bounds ({len})"
            ))
        })?;
        g.capture_slot(slot, stream, record_ops)
    }

    fn launch_slot(
        &self,
        chunk: usize,
        slot: usize,
        stream: StreamHandle,
    ) -> Result<(), HalError> {
        let g = self.chunks.get(chunk).ok_or_else(|| {
            HalError::InvalidArg(format!(
                "HIP ping-pong chunk {chunk} out of bounds ({})",
                self.chunks.len()
            ))
        })?;
        g.launch_slot(slot, stream)
    }

    fn invalidate_all(&mut self) {
        for g in &mut self.chunks {
            g.invalidate_all();
        }
    }
}
