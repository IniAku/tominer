//! Deterministic in-memory `MockBackend` and `MockDevice` for offline `unshare -Urn` CI tests.
//!
//! Simulates GPU memory (`alloc_device`, `memcpy_htod`, `memcpy_dtoh`, `memset_d32_async`),
//! coherent pinned memory, streams, events, module/function handles, fault injection, and
//! post-fault VRAM slab quarantine corruption without physical GPU hardware.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::bundle::{BundleRole, VerifiedBundle};
use crate::device::{
    DeviceBuf, EventHandle, FunctionHandle, GpuArch, GpuIdentity, GraphBuildSpec,
    JobDeviceBindings, LaneProfile, LaunchDims, MemoryClockSnapshot, ModuleHandle, PciBdf,
    PearlGeometry, PinnedBuf, SliceLaunchArgs, StreamHandle, StreamPriority, SyncPolicy,
    TileDispatchConfig, Vendor,
};
use crate::error::HalError;
use crate::quarantine::{QuarantineOps, VramQuarantineManager};
use crate::router::{
    resolve_compact128_entry, resolve_role_entry, select_gemm_route, specialized_lane_hint,
};
use crate::sync::{AdaptiveEventSync, EventBackendOps};
use crate::traits::{
    CompiledLane, ComputeBackend, EventSync, ExecutionGraph, GpuDevice, PingPongGraphs,
    VramQuarantine,
};

/// Optional callback invoked when `MockDevice::launch_kernel` is called.
pub type MockKernelHook =
    Arc<dyn Fn(&str, LaunchDims, &mut [*mut c_void]) -> Result<(), HalError> + Send + Sync>;

/// Deterministic offline compute backend for CI and unit testing.
pub struct MockBackend {
    vendor: Vendor,
    driver_version: (u32, u32),
    devices: Vec<GpuIdentity>,
    fault_slabs: HashSet<usize>,
    inject_device_lost: Arc<AtomicBool>,
    kernel_hook: Option<MockKernelHook>,
}

impl MockBackend {
    /// Creates a `MockBackend` containing a single simulated RX 6700 XT (`gfx1031`).
    pub fn single_rx6700xt() -> Self {
        Self::new(
            Vendor::Amd,
            (6, 4),
            vec![GpuIdentity {
                vendor: Vendor::Amd,
                backend_ordinal: 0,
                pci_bdf: PciBdf::new(0, 0x09, 0x00, 0),
                uuid: "0x1002:0x73df:0000:09:00.0".into(),
                name: "Mock AMD Radeon RX 6700 XT".into(),
                arch: GpuArch::AmdGfx {
                    major: 10,
                    minor: 3,
                    stepping: 1,
                },
                arch_tag: "gfx1031".into(),
                compute_units: 40,
                total_vram_bytes: 12_272 * 1024 * 1024,
                l2_cache_bytes: 4 * 1024 * 1024,
                max_l2_persist_bytes: 0,
                pci_vendor_device: (0x1002, 0x73df),
            }],
        )
    }

    /// Creates a `MockBackend` with custom vendor, driver version, and identities.
    pub fn new(vendor: Vendor, driver_version: (u32, u32), devices: Vec<GpuIdentity>) -> Self {
        Self {
            vendor,
            driver_version,
            devices,
            fault_slabs: HashSet::new(),
            inject_device_lost: Arc::new(AtomicBool::new(false)),
            kernel_hook: None,
        }
    }

    /// Configures slab indices that will report corruption during `vram_check`.
    pub fn with_fault_slabs(mut self, slabs: impl IntoIterator<Item = usize>) -> Self {
        self.fault_slabs = slabs.into_iter().collect();
        self
    }

    /// Configures a custom hook invoked on `launch_kernel`.
    pub fn with_kernel_hook(mut self, hook: MockKernelHook) -> Self {
        self.kernel_hook = Some(hook);
        self
    }

    /// Returns a handle to toggle simulated `HalError::DeviceLost` faults at runtime.
    pub fn device_lost_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.inject_device_lost)
    }
}

impl ComputeBackend for MockBackend {
    fn vendor(&self) -> Vendor {
        self.vendor
    }

    fn driver_version(&self) -> (u32, u32) {
        self.driver_version
    }

    fn enumerate_devices(&self) -> Result<Vec<GpuIdentity>, HalError> {
        Ok(self.devices.clone())
    }

    fn open_device(&self, id: &GpuIdentity) -> Result<Box<dyn GpuDevice>, HalError> {
        if !self.devices.iter().any(|d| d.pci_bdf == id.pci_bdf) {
            return Err(HalError::InvalidArg(format!(
                "mock device {} not found",
                id.pci_bdf
            )));
        }
        Ok(Box::new(MockDevice::new(
            id.clone(),
            self.fault_slabs.clone(),
            Arc::clone(&self.inject_device_lost),
            self.kernel_hook.clone(),
        )))
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Aligned64([u8; 64]);

struct MockMemState {
    next_ptr: u64,
    used_bytes: u64,
    total_bytes: u64,
    allocs: HashMap<u64, Vec<u8>>,
    pinned: HashMap<u64, Box<[Aligned64]>>,
    modules: HashMap<u64, Vec<u8>>,
    functions: HashMap<u64, (ModuleHandle, String)>,
    next_handle: u64,
}

impl MockMemState {
    fn new(total_bytes: u64) -> Self {
        Self {
            next_ptr: 0x0001_0000_0000,
            used_bytes: 0,
            total_bytes,
            allocs: HashMap::new(),
            pinned: HashMap::new(),
            modules: HashMap::new(),
            functions: HashMap::new(),
            next_handle: 1,
        }
    }

    fn alloc(&mut self, bytes: usize) -> Result<DeviceBuf, HalError> {
        let len = bytes.max(1);
        if self.used_bytes.saturating_add(len as u64) > self.total_bytes {
            return Err(HalError::Oom(format!(
                "mock VRAM OOM requesting {len} bytes (used {} / total {})",
                self.used_bytes, self.total_bytes
            )));
        }
        let ptr = self.next_ptr;
        self.next_ptr = self.next_ptr.wrapping_add(((len as u64) + 255) & !255);
        self.used_bytes += len as u64;
        self.allocs.insert(ptr, vec![0u8; len]);
        Ok(DeviceBuf { ptr, bytes: len })
    }

    fn free(&mut self, buf: DeviceBuf) -> Result<(), HalError> {
        if let Some(v) = self.allocs.remove(&buf.ptr) {
            self.used_bytes = self.used_bytes.saturating_sub(v.len() as u64);
            Ok(())
        } else {
            Err(HalError::InvalidArg(format!(
                "unknown mock DeviceBuf ptr 0x{:x}",
                buf.ptr
            )))
        }
    }
}

struct MockQuarantineAdapter {
    mem: Arc<Mutex<MockMemState>>,
    fault_slabs: HashSet<usize>,
}

impl QuarantineOps for MockQuarantineAdapter {
    fn mem_info(&self) -> Result<(u64, u64), HalError> {
        let guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        Ok((
            guard.total_bytes.saturating_sub(guard.used_bytes),
            guard.total_bytes,
        ))
    }

    fn alloc_slab(&self, bytes: usize) -> Result<DeviceBuf, HalError> {
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        guard.alloc(bytes)
    }

    fn free_slab(&self, buf: DeviceBuf) -> Result<(), HalError> {
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        guard.free(buf)
    }

    fn run_pass(&self, pass_index: u32, slabs: &[DeviceBuf]) -> Result<Vec<u32>, HalError> {
        let mut flags = vec![0u32; slabs.len()];
        if pass_index == 2 {
            for &idx in &self.fault_slabs {
                if idx < flags.len() {
                    flags[idx] = 1;
                }
            }
        }
        Ok(flags)
    }
}

/// Simulated `GpuDevice` backed by in-memory byte buffers.
pub struct MockDevice {
    identity: GpuIdentity,
    mem: Arc<Mutex<MockMemState>>,
    inject_device_lost: Arc<AtomicBool>,
    kernel_hook: Option<MockKernelHook>,
    quarantine: VramQuarantineManager<MockQuarantineAdapter>,
    clock_snapshot: Mutex<MemoryClockSnapshot>,
}

impl MockDevice {
    pub fn new(
        identity: GpuIdentity,
        fault_slabs: HashSet<usize>,
        inject_device_lost: Arc<AtomicBool>,
        kernel_hook: Option<MockKernelHook>,
    ) -> Self {
        let mem = Arc::new(Mutex::new(MockMemState::new(identity.total_vram_bytes)));
        let quarantine = VramQuarantineManager::new(
            MockQuarantineAdapter {
                mem: Arc::clone(&mem),
                fault_slabs,
            },
            identity.pci_bdf.to_string(),
        );
        Self {
            identity,
            mem,
            inject_device_lost,
            kernel_hook,
            quarantine,
            clock_snapshot: Mutex::new(MemoryClockSnapshot {
                actual_mem_mhz: 1_000,
                requested_lock_mhz: None,
                applied_lock_mhz: None,
                actual_core_mhz: 2_400,
            }),
        }
    }

    /// Sets the `MemoryClockSnapshot` returned by `probe_loaded_clocks`.
    pub fn set_clock_snapshot(&self, snap: MemoryClockSnapshot) {
        if let Ok(mut g) = self.clock_snapshot.lock() {
            *g = snap;
        }
    }

    fn check_fault(&self) -> Result<(), HalError> {
        if self.inject_device_lost.load(Ordering::Relaxed) {
            Err(HalError::DeviceLost(format!(
                "injected fault on mock GPU {}",
                self.identity.pci_bdf
            )))
        } else {
            Ok(())
        }
    }
}

impl GpuDevice for MockDevice {
    fn identity(&self) -> &GpuIdentity {
        &self.identity
    }

    fn make_current(&self) -> Result<(), HalError> {
        self.check_fault()
    }

    fn free_and_total_vram(&self) -> Result<(u64, u64), HalError> {
        self.check_fault()?;
        let guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        Ok((
            guard.total_bytes.saturating_sub(guard.used_bytes),
            guard.total_bytes,
        ))
    }

    fn alloc_device(&self, bytes: usize, _align: usize) -> Result<DeviceBuf, HalError> {
        self.check_fault()?;
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        guard.alloc(bytes)
    }

    fn free_device(&self, buf: DeviceBuf) -> Result<(), HalError> {
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        guard.free(buf)
    }

    fn alloc_pinned_mapped(&self, bytes: usize) -> Result<PinnedBuf, HalError> {
        self.check_fault()?;
        let len = bytes.max(1);
        let blocks = len.div_ceil(64);
        let mut boxed = vec![Aligned64([0u8; 64]); blocks].into_boxed_slice();
        let host_ptr = boxed.as_mut_ptr().cast::<u8>();
        let device_ptr = host_ptr as usize as u64;
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        guard.pinned.insert(device_ptr, boxed);
        Ok(PinnedBuf {
            host_ptr,
            device_ptr,
            bytes: len,
        })
    }

    fn free_pinned_mapped(&self, buf: PinnedBuf) -> Result<(), HalError> {
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        guard.pinned.remove(&buf.device_ptr).ok_or_else(|| {
            HalError::InvalidArg(format!("unknown mock PinnedBuf 0x{:x}", buf.device_ptr))
        })?;
        Ok(())
    }

    fn memcpy_htod(&self, dst: DeviceBuf, src: &[u8]) -> Result<(), HalError> {
        self.check_fault()?;
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        let buf = guard.allocs.get_mut(&dst.ptr).ok_or_else(|| {
            HalError::InvalidArg(format!("unknown mock DeviceBuf 0x{:x}", dst.ptr))
        })?;
        if src.len() > buf.len() {
            return Err(HalError::InvalidArg(format!(
                "memcpy_htod overflow: {} > {}",
                src.len(),
                buf.len()
            )));
        }
        buf[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn memcpy_dtoh(&self, dst: &mut [u8], src: DeviceBuf) -> Result<(), HalError> {
        self.check_fault()?;
        let guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        let buf = guard.allocs.get(&src.ptr).ok_or_else(|| {
            HalError::InvalidArg(format!("unknown mock DeviceBuf 0x{:x}", src.ptr))
        })?;
        if dst.len() > buf.len() {
            return Err(HalError::InvalidArg(format!(
                "memcpy_dtoh overflow: {} > {}",
                dst.len(),
                buf.len()
            )));
        }
        dst.copy_from_slice(&buf[..dst.len()]);
        Ok(())
    }

    fn memcpy_htod_async(
        &self,
        dst: DeviceBuf,
        src: &[u8],
        _stream: StreamHandle,
    ) -> Result<(), HalError> {
        self.memcpy_htod(dst, src)
    }

    fn memcpy_dtoh_async(
        &self,
        dst: &mut [u8],
        src: DeviceBuf,
        _stream: StreamHandle,
    ) -> Result<(), HalError> {
        self.memcpy_dtoh(dst, src)
    }

    fn memset_d32_async(
        &self,
        dst: DeviceBuf,
        value: u32,
        count: usize,
        _stream: StreamHandle,
    ) -> Result<(), HalError> {
        self.check_fault()?;
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| HalError::InvalidArg("memset_d32 count overflow".into()))?;
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        let buf = guard.allocs.get_mut(&dst.ptr).ok_or_else(|| {
            HalError::InvalidArg(format!("unknown mock DeviceBuf 0x{:x}", dst.ptr))
        })?;
        if byte_len > buf.len() {
            return Err(HalError::InvalidArg(format!(
                "memset_d32 overflow: {byte_len} > {}",
                buf.len()
            )));
        }
        let pattern = value.to_le_bytes();
        for chunk in buf[..byte_len].chunks_exact_mut(4) {
            chunk.copy_from_slice(&pattern);
        }
        Ok(())
    }

    fn load_module_bytes(&self, code_obj: &[u8]) -> Result<ModuleHandle, HalError> {
        self.check_fault()?;
        if code_obj.is_empty() {
            return Err(HalError::InvalidArg("empty code_obj".into()));
        }
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        let h = guard.next_handle;
        guard.next_handle += 1;
        guard.modules.insert(h, code_obj.to_vec());
        Ok(ModuleHandle(h))
    }

    fn unload_module(&self, module: ModuleHandle) -> Result<(), HalError> {
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        guard.modules.remove(&module.0);
        Ok(())
    }

    fn get_function(&self, module: ModuleHandle, name: &str) -> Result<FunctionHandle, HalError> {
        self.check_fault()?;
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        if !guard.modules.contains_key(&module.0) {
            return Err(HalError::InvalidArg(format!(
                "unknown mock ModuleHandle {}",
                module.0
            )));
        }
        let h = guard.next_handle;
        guard.next_handle += 1;
        guard.functions.insert(h, (module, name.to_string()));
        Ok(FunctionHandle(h))
    }

    unsafe fn launch_kernel(
        &self,
        func: FunctionHandle,
        dims: LaunchDims,
        _shared_mem_bytes: u32,
        _stream: StreamHandle,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), HalError> {
        self.check_fault()?;
        let fn_name = {
            let guard = self
                .mem
                .lock()
                .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
            guard
                .functions
                .get(&func.0)
                .map(|(_, n)| n.clone())
                .ok_or_else(|| {
                    HalError::InvalidArg(format!("unknown mock FunctionHandle {}", func.0))
                })?
        };
        if let Some(hook) = &self.kernel_hook {
            hook(&fn_name, dims, kernel_params)?;
        }
        Ok(())
    }

    fn create_stream(&self, _priority: StreamPriority) -> Result<StreamHandle, HalError> {
        self.check_fault()?;
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        let h = guard.next_handle;
        guard.next_handle += 1;
        Ok(StreamHandle(h))
    }

    fn destroy_stream(&self, _stream: StreamHandle) -> Result<(), HalError> {
        Ok(())
    }

    fn stream_synchronize(&self, _stream: StreamHandle) -> Result<(), HalError> {
        self.check_fault()
    }

    fn stream_wait_event(
        &self,
        _stream: StreamHandle,
        _event: EventHandle,
    ) -> Result<(), HalError> {
        self.check_fault()
    }

    fn device_synchronize(&self) -> Result<(), HalError> {
        self.check_fault()
    }

    fn create_event(&self, _blocking: bool) -> Result<EventHandle, HalError> {
        self.check_fault()?;
        let mut guard = self
            .mem
            .lock()
            .map_err(|_| HalError::Internal("mock mem lock poisoned".into()))?;
        let h = guard.next_handle;
        guard.next_handle += 1;
        Ok(EventHandle(h))
    }

    fn destroy_event(&self, _event: EventHandle) -> Result<(), HalError> {
        Ok(())
    }

    fn event_record(&self, _event: EventHandle, _stream: StreamHandle) -> Result<(), HalError> {
        self.check_fault()
    }

    fn event_query(&self, _event: EventHandle) -> Result<bool, HalError> {
        self.check_fault()?;
        Ok(true)
    }

    fn event_synchronize(&self, _event: EventHandle) -> Result<(), HalError> {
        self.check_fault()
    }

    fn configure_l2_persistence(
        &self,
        _stream: StreamHandle,
        _base_ptr: u64,
        bytes: usize,
        _hit_ratio: f32,
    ) -> Result<usize, HalError> {
        match self.identity.vendor {
            Vendor::Amd => Ok(0),
            Vendor::Nvidia => Ok(bytes.min(self.identity.max_l2_persist_bytes as usize)),
        }
    }

    fn reset_l2_persistence(&self, _stream: StreamHandle) -> Result<(), HalError> {
        Ok(())
    }

    fn probe_loaded_clocks(&self, _stream: StreamHandle) -> Result<MemoryClockSnapshot, HalError> {
        self.check_fault()?;
        let snap = *self
            .clock_snapshot
            .lock()
            .map_err(|_| HalError::Internal("mock clock lock poisoned".into()))?;
        Ok(snap)
    }

    fn load_lane(
        &self,
        bundle: &VerifiedBundle,
        clock: MemoryClockSnapshot,
        override_profile: Option<LaneProfile>,
    ) -> Result<Box<dyn CompiledLane>, HalError> {
        self.check_fault()?;
        let route = select_gemm_route(&self.identity, clock, override_profile)?;
        let (gemm_entry, gemm_bytes, used_fallback) =
            if let Some((e, b)) = bundle.find_by_id(&route.artifact_id) {
                (e, b, false)
            } else if let Some(fb) = &route.fallback_artifact_id {
                let (e, b) = bundle.find_by_id(fb).ok_or_else(|| {
                    HalError::UnsupportedArch(format!(
                        "missing mock GEMM artifacts '{}' and '{fb}' in bundle",
                        route.artifact_id
                    ))
                })?;
                (e, b, true)
            } else {
                return Err(HalError::UnsupportedArch(format!(
                    "missing mock GEMM artifact '{}' in bundle",
                    route.artifact_id
                )));
            };

        let gemm_mod = self.load_module_bytes(gemm_bytes)?;
        let jobprep_mod =
            if let Some((_, b, _)) = resolve_role_entry(bundle, &self.identity, BundleRole::Jobprep)
            {
                self.load_module_bytes(b)?
            } else {
                gemm_mod
            };
        let challenge_mod = if let Some((_, b, _)) =
            resolve_role_entry(bundle, &self.identity, BundleRole::Challenge)
        {
            self.load_module_bytes(b)?
        } else {
            gemm_mod
        };

        let hint = specialized_lane_hint(&self.identity);
        let supports_rdna2_strided_8x16 = matches!(
            self.identity.arch,
            GpuArch::AmdGfx {
                major: 10,
                minor: 3,
                ..
            }
        );
        let supports_rdna3_wmma_packed = matches!(
            self.identity.arch,
            GpuArch::AmdGfx { major: 11, .. }
        );
        let supports_rdna3_wmma_basis = supports_rdna3_wmma_packed;
        let supports_rdna4_wmma_packed = matches!(
            self.identity.arch,
            GpuArch::AmdGfx { major: 12, .. }
        );
        let supports_rdna4_wmma_basis = supports_rdna4_wmma_packed;
        Ok(Box::new(MockLane {
            artifact_id: gemm_entry.artifact_id.clone(),
            gemm_symbol: gemm_entry.primary_gemm_symbol("prl_gemm_rdna2_dot4_slice"),
            profile: if used_fallback && self.identity.vendor == Vendor::Amd {
                LaneProfile::GenericIsaFallback
            } else {
                route.profile
            },
            requires_extended_selftest: route.requires_extended_selftest || used_fallback,
            supports_basis_gather: hint.supports_rdna2_basis_gather,
            supports_rdna2_strided_8x16,
            supports_rdna3_wmma_packed,
            supports_rdna3_wmma_basis,
            supports_rdna4_wmma_packed,
            supports_rdna4_wmma_basis,
            supports_rdna4_variants: hint.supports_rdna4_variants,
            jobprep_mod,
            gemm_mod,
            challenge_mod,
        }))
    }

    fn vram_quarantine(&self) -> &dyn VramQuarantine {
        &self.quarantine
    }

    fn create_event_sync(&self, policy: SyncPolicy) -> Result<Box<dyn EventSync>, HalError> {
        self.check_fault()?;
        Ok(Box::new(AdaptiveEventSync::with_wake_margin(
            MockEventOps {
                inject_device_lost: Arc::clone(&self.inject_device_lost),
            },
            policy,
            std::time::Duration::from_micros(200),
        )))
    }

    fn create_ping_pong_graphs(
        &self,
        num_chunks: usize,
    ) -> Result<Option<Box<dyn PingPongGraphs>>, HalError> {
        self.check_fault()?;
        Ok(Some(Box::new(MockPingPongGraphs {
            captured: vec![[false, false]; num_chunks.max(1)],
            launches: AtomicU64::new(0),
            inject_device_lost: Arc::clone(&self.inject_device_lost),
        })))
    }

    fn load_compact128_module(
        &self,
        bundle: &VerifiedBundle,
    ) -> Result<Option<(String, ModuleHandle)>, HalError> {
        self.check_fault()?;
        let Some((entry, payload, _)) = resolve_compact128_entry(bundle, &self.identity) else {
            return Ok(None);
        };
        let m = self.load_module_bytes(payload)?;
        Ok(Some((entry.artifact_id.clone(), m)))
    }
}

struct MockEventOps {
    inject_device_lost: Arc<AtomicBool>,
}

impl EventBackendOps for MockEventOps {
    fn record_event(&self, _stream: StreamHandle) -> Result<(), HalError> {
        if self.inject_device_lost.load(Ordering::Relaxed) {
            Err(HalError::DeviceLost("injected mock event fault".into()))
        } else {
            Ok(())
        }
    }

    fn query_event(&self) -> Result<bool, HalError> {
        if self.inject_device_lost.load(Ordering::Relaxed) {
            Err(HalError::DeviceLost("injected mock event fault".into()))
        } else {
            Ok(true)
        }
    }

    fn sync_event_blocking(&self) -> Result<(), HalError> {
        if self.inject_device_lost.load(Ordering::Relaxed) {
            Err(HalError::DeviceLost("injected mock event fault".into()))
        } else {
            Ok(())
        }
    }
}

struct MockPingPongGraphs {
    captured: Vec<[bool; 2]>,
    launches: AtomicU64,
    inject_device_lost: Arc<AtomicBool>,
}

impl PingPongGraphs for MockPingPongGraphs {
    fn supports_graphs(&self) -> bool {
        true
    }

    fn is_slot_captured(&self, chunk: usize, slot: usize) -> bool {
        self.captured
            .get(chunk)
            .is_some_and(|pair| pair[slot & 1])
    }

    fn capture_and_upload_slot(
        &mut self,
        chunk: usize,
        slot: usize,
        _stream: StreamHandle,
        record_ops: &mut dyn FnMut() -> Result<(), HalError>,
    ) -> Result<(), HalError> {
        if self.inject_device_lost.load(Ordering::Relaxed) {
            return Err(HalError::DeviceLost("injected mock graph fault".into()));
        }
        if chunk >= self.captured.len() {
            return Err(HalError::InvalidArg("mock graph chunk out of bounds".into()));
        }
        record_ops()?;
        self.captured[chunk][slot & 1] = true;
        Ok(())
    }

    fn launch_slot(
        &self,
        chunk: usize,
        slot: usize,
        _stream: StreamHandle,
    ) -> Result<(), HalError> {
        if self.inject_device_lost.load(Ordering::Relaxed) {
            return Err(HalError::DeviceLost("injected mock graph fault".into()));
        }
        if !self.is_slot_captured(chunk, slot) {
            return Err(HalError::InvalidArg("mock graph slot not captured".into()));
        }
        self.launches.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn invalidate_all(&mut self) {
        self.captured.fill([false, false]);
    }
}

/// Mock `CompiledLane` returned by `MockDevice::load_lane`.
pub struct MockLane {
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
    supports_rdna4_variants: bool,
    jobprep_mod: ModuleHandle,
    gemm_mod: ModuleHandle,
    challenge_mod: ModuleHandle,
}

impl CompiledLane for MockLane {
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
            shared_mem_bytes: 16_384,
            a_band_bytes: 64 * 1024 * 1024,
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
        self.supports_rdna4_variants
    }

    fn build_execution_graph(
        &self,
        spec: &GraphBuildSpec,
    ) -> Result<Box<dyn ExecutionGraph>, HalError> {
        Ok(Box::new(MockExecutionGraph {
            supports_conditional: spec.enable_conditional_cancel,
            cancel_epoch: Box::new(AtomicU32::new(0)),
            launches: AtomicU64::new(0),
            bindings: None,
        }))
    }
}

/// Mock `ExecutionGraph` tracking slice launches and cooperative cancellation epoch.
pub struct MockExecutionGraph {
    supports_conditional: bool,
    cancel_epoch: Box<AtomicU32>,
    launches: AtomicU64,
    bindings: Option<JobDeviceBindings>,
}

impl ExecutionGraph for MockExecutionGraph {
    fn supports_device_conditional(&self) -> bool {
        self.supports_conditional
    }

    fn update_job_bindings(&mut self, bindings: &JobDeviceBindings) -> Result<(), HalError> {
        self.bindings = Some(*bindings);
        Ok(())
    }

    fn launch_slice(
        &mut self,
        _active_stream: StreamHandle,
        _slice_args: &SliceLaunchArgs,
    ) -> Result<(), HalError> {
        self.launches.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn cancel_epoch_ptr(&self) -> *const AtomicU32 {
        &*self.cancel_epoch as *const AtomicU32
    }

    fn teardown(self: Box<Self>) -> Result<(), HalError> {
        Ok(())
    }
}
