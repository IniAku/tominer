//! HIP micro-batch execution graph with coherent host-pinned `cancel_epoch` (Doc 03 §5.3).

use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::atomic::AtomicU32;
use std::sync::Arc;

use crate::device::{
    GraphBuildSpec, JobDeviceBindings, SliceLaunchArgs, StreamHandle,
};
use crate::error::HalError;
use crate::hip::loader::HipApi;
use crate::hip::sys::{
    hip_check, HipGraphExec, HipStream, HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_MAPPED,
    HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL,
};
use crate::traits::ExecutionGraph;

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

        // Zero-initialize the 64-byte control block.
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

        Ok(Self {
            api,
            device_ordinal,
            spec,
            cancel_host_ptr: host_ptr as *mut u8,
            cancel_device_ptr: dev_ptr as usize as u64,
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

    /// Captures a sequence of HIP operations issued on `stream` into an executable graph.
    pub fn capture_from_stream<F>(&mut self, stream: StreamHandle, record_ops: F) -> Result<(), HalError>
    where
        F: FnOnce() -> Result<(), HalError>,
    {
        let (Some(begin_cap), Some(end_cap), Some(instantiate), Some(destroy_graph)) = (
            self.api.hip_stream_begin_capture,
            self.api.hip_stream_end_capture,
            self.api.hip_graph_instantiate,
            self.api.hip_graph_destroy,
        ) else {
            return Err(HalError::UnsupportedArch(
                "loaded HIP runtime does not expose HIP Graph capture symbols".into(),
            ));
        };

        // SAFETY: Selecting owning HIP device before stream capture.
        hip_check(
            unsafe { (self.api.hip_set_device)(self.device_ordinal) },
            "hipSetDevice",
        )?;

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

        record_res?;
        end_res?;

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

        self.destroy_exec_if_present();
        self.graph_exec = Some(exec);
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
