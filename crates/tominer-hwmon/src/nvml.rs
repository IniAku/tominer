//! Zero-link `dlopen("libnvidia-ml.so.1")` / `"nvml.dll"` NVML telemetry and public OC backend.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};

use libloading::Library;
use serde::{Deserialize, Serialize};
use tominer_core::config::PowerLimit;
use tominer_core::types::PciBusId;

use crate::nvml_memlock::verify_nvml_symbol_linux;

pub type NvmlReturn = c_uint;
pub type NvmlDevice = *mut c_void;

pub const NVML_SUCCESS: NvmlReturn = 0;
pub const NVML_ERROR_NOT_SUPPORTED: NvmlReturn = 3;
pub const NVML_ERROR_NO_PERMISSION: NvmlReturn = 4;

const NVML_TEMPERATURE_GPU: c_uint = 0;
const NVML_CLOCK_GRAPHICS: c_uint = 0;
const NVML_CLOCK_MEM: c_uint = 2;
const NVML_FAN_POLICY_MANUAL: c_uint = 1;
const NVML_FAN_POLICY_TEMPERATURE_CONTOL: c_uint = 0;

#[repr(C)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
struct NvmlPciInfo {
    bus_id_legacy: [c_char; 16],
    domain: c_uint,
    bus: c_uint,
    device: c_uint,
    pci_device_id: c_uint,
    pci_sub_system_id: c_uint,
    bus_id: [c_char; 32],
}

/// Splits NVML's combined 32-bit `nvmlPciInfo_t.pciDeviceId` (`(device_id << 16) | vendor_id`)
/// into `(vendor_id, device_id)`. Returns `None` if either ID is zero.
pub fn decode_nvml_pci_device_id(pci_device_id: u32) -> Option<(u16, u16)> {
    let vendor_id = (pci_device_id & 0xFFFF) as u16;
    let device_id = ((pci_device_id >> 16) & 0xFFFF) as u16;
    if vendor_id == 0 || device_id == 0 {
        None
    } else {
        Some((vendor_id, device_id))
    }
}

/// Tuple of `(default_w, min_w, max_w)` GPU power management limits in Watts.
pub type PowerLimitsW = (Option<f32>, Option<f32>, Option<f32>);

/// Errors returned by NVML operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum NvmlError {
    #[error("NVML permission denied (NVML_ERROR_NO_PERMISSION)")]
    NoPermission,
    #[error("NVML feature not supported (NVML_ERROR_NOT_SUPPORTED)")]
    NotSupported,
    #[error("NVML API '{op}' failed with code {code}")]
    DriverError { op: &'static str, code: NvmlReturn },
    #[error("NVML device not found for PCI {pci}")]
    DeviceNotFound { pci: String },
    #[error("NVML lock verification mismatch: expected {expected} MHz, observed {observed} MHz")]
    LockVerifyMismatch { expected: u32, observed: u32 },
}

/// Raw NVML sensor snapshot for a single NVIDIA GPU.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NvmlSample {
    pub pci_bus_id: String,
    pub uuid: Option<String>,
    pub name: Option<String>,
    pub temperature_c: Option<f32>,
    pub hotspot_c: Option<f32>,
    pub fan_pct: Option<u8>,
    pub fan_rpm: Option<u32>,
    pub power_w: Option<f32>,
    pub power_default_w: Option<f32>,
    pub power_min_w: Option<f32>,
    pub power_max_w: Option<f32>,
    pub core_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub utilization_pct: Option<u8>,
    pub missing_fields: Vec<String>,
}

/// Discovered NVIDIA device descriptor from NVML.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvmlDeviceInfo {
    pub index: u32,
    pub pci_bus_id: PciBusId,
    pub uuid: Option<String>,
    pub name: Option<String>,
}

/// Captured baseline limits for NVML OC rollback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvmlBaseline {
    pub pci_bus_id: PciBusId,
    pub power_limit_mw: Option<u32>,
    pub gpu_locked_clocks_applied: bool,
    pub mem_locked_clocks_applied: bool,
    pub gpc_offset_applied: bool,
    pub mem_offset_applied: bool,
    pub fan_manual_applied: bool,
    pub num_fans: u32,
}

impl NvmlBaseline {
    /// Records which NVML OC and fan domains have been mutated so [`NvmlBackend::rollback_baseline`]
    /// reliably resets every touched domain on exit, fault, or lease expiry.
    pub fn mark_applied_domains(
        &mut self,
        gpu_locked_clocks: bool,
        mem_locked_clocks: bool,
        gpc_offset: bool,
        mem_offset: bool,
        fan_manual: bool,
    ) {
        self.gpu_locked_clocks_applied |= gpu_locked_clocks;
        self.mem_locked_clocks_applied |= mem_locked_clocks;
        self.gpc_offset_applied |= gpc_offset;
        self.mem_offset_applied |= mem_offset;
        self.fan_manual_applied |= fan_manual;
    }
}

type FnInitV2 = unsafe extern "C" fn() -> NvmlReturn;
type FnShutdown = unsafe extern "C" fn() -> NvmlReturn;
type FnDeviceGetCountV2 = unsafe extern "C" fn(*mut c_uint) -> NvmlReturn;
type FnDeviceGetHandleByIndexV2 = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn;
type FnDeviceGetHandleByPciBusIdV2 =
    unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> NvmlReturn;
type FnDeviceGetPciInfoV3 = unsafe extern "C" fn(NvmlDevice, *mut NvmlPciInfo) -> NvmlReturn;
type FnDeviceGetString = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn;
type FnDeviceGetTemperature = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetU32 = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn;
type FnDeviceGetPowerConstraints =
    unsafe extern "C" fn(NvmlDevice, *mut c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetFanSpeedV2 = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetClockInfo = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn;
type FnDeviceGetUtilization =
    unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn;

// Optional OC symbols
type FnSetPowerManagementLimit = unsafe extern "C" fn(NvmlDevice, c_uint) -> NvmlReturn;
type FnSetLockedClocks = unsafe extern "C" fn(NvmlDevice, c_uint, c_uint) -> NvmlReturn;
type FnResetLockedClocks = unsafe extern "C" fn(NvmlDevice) -> NvmlReturn;
type FnSetVfOffset = unsafe extern "C" fn(NvmlDevice, c_int) -> NvmlReturn;
type FnSetFanControlPolicy = unsafe extern "C" fn(NvmlDevice, c_uint, c_uint) -> NvmlReturn;
type FnSetFanSpeedV2 = unsafe extern "C" fn(NvmlDevice, c_uint, c_uint) -> NvmlReturn;
type FnSetDefaultFanSpeedV2 = unsafe extern "C" fn(NvmlDevice, c_uint) -> NvmlReturn;
type FnInternalGetExportTable =
    unsafe extern "C" fn(*mut *const c_void, *const [u8; 16]) -> NvmlReturn;

struct NvmlSymbols {
    init_v2: FnInitV2,
    shutdown: FnShutdown,
    device_get_count_v2: FnDeviceGetCountV2,
    device_get_handle_by_index_v2: FnDeviceGetHandleByIndexV2,
    device_get_handle_by_pci_bus_id_v2: FnDeviceGetHandleByPciBusIdV2,
    device_get_pci_info_v3: Option<FnDeviceGetPciInfoV3>,
    device_get_uuid: Option<FnDeviceGetString>,
    device_get_name: Option<FnDeviceGetString>,
    device_get_temperature: Option<FnDeviceGetTemperature>,
    device_get_power_usage: Option<FnDeviceGetU32>,
    device_get_power_limit: Option<FnDeviceGetU32>,
    device_get_power_default_limit: Option<FnDeviceGetU32>,
    device_get_power_constraints: Option<FnDeviceGetPowerConstraints>,
    device_get_num_fans: Option<FnDeviceGetU32>,
    device_get_fan_speed_v2: Option<FnDeviceGetFanSpeedV2>,
    device_get_fan_speed: Option<FnDeviceGetU32>,
    device_get_clock_info: Option<FnDeviceGetClockInfo>,
    device_get_utilization: Option<FnDeviceGetUtilization>,

    set_power_limit: Option<FnSetPowerManagementLimit>,
    set_gpu_locked_clocks: Option<FnSetLockedClocks>,
    reset_gpu_locked_clocks: Option<FnResetLockedClocks>,
    set_mem_locked_clocks: Option<FnSetLockedClocks>,
    reset_mem_locked_clocks: Option<FnResetLockedClocks>,
    set_gpc_vf_offset: Option<FnSetVfOffset>,
    set_mem_vf_offset: Option<FnSetVfOffset>,
    set_fan_control_policy: Option<FnSetFanControlPolicy>,
    set_fan_speed_v2: Option<FnSetFanSpeedV2>,
    set_default_fan_speed_v2: Option<FnSetDefaultFanSpeedV2>,
    internal_get_export_table: Option<FnInternalGetExportTable>,
}

/// Runtime-loaded NVML driver handle (`dlopen` only, zero `DT_NEEDED`).
pub struct NvmlBackend {
    _lib: Library,
    syms: NvmlSymbols,
}

// SAFETY: NVML library functions are thread-safe per NVIDIA NVML documentation once `nvmlInit_v2`
// succeeds, and `Library` holds only an OS handle freed on Drop after `nvmlShutdown`.
unsafe impl Send for NvmlBackend {}
// SAFETY: Same as `Send`; all NVML device queries take immutable device handles by value.
unsafe impl Sync for NvmlBackend {}

impl NvmlBackend {
    /// Attempts to `dlopen` NVML and initialize it.
    ///
    /// Returns `Ok(None)` silently when `libnvidia-ml.so.1` / `nvml.dll` is absent (e.g. AMD-only rig).
    pub fn try_open() -> Option<Self> {
        #[cfg(target_os = "windows")]
        let candidates = ["nvml.dll"];
        #[cfg(not(target_os = "windows"))]
        let candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"];

        let mut loaded: Option<Library> = None;
        for name in candidates {
            let res = unsafe {
                // SAFETY: Dynamically loading a standard vendor-provided NVML shared library by name.
                Library::new(name)
            };
            if let Ok(lib) = res {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;

        let syms = unsafe {
            // SAFETY: Each `lib.get` resolves a documented C ABI symbol matching NVML headers;
            // function pointers are copied out while `_lib` outlives `syms` inside `Self`.
            let init_v2: FnInitV2 = *lib.get::<FnInitV2>(b"nvmlInit_v2\0").ok()?;
            let shutdown: FnShutdown = *lib.get::<FnShutdown>(b"nvmlShutdown\0").ok()?;
            let device_get_count_v2: FnDeviceGetCountV2 =
                *lib.get::<FnDeviceGetCountV2>(b"nvmlDeviceGetCount_v2\0").ok()?;
            let device_get_handle_by_index_v2: FnDeviceGetHandleByIndexV2 = *lib
                .get::<FnDeviceGetHandleByIndexV2>(b"nvmlDeviceGetHandleByIndex_v2\0")
                .ok()?;
            let device_get_handle_by_pci_bus_id_v2: FnDeviceGetHandleByPciBusIdV2 = *lib
                .get::<FnDeviceGetHandleByPciBusIdV2>(b"nvmlDeviceGetHandleByPciBusId_v2\0")
                .ok()?;

            NvmlSymbols {
                init_v2,
                shutdown,
                device_get_count_v2,
                device_get_handle_by_index_v2,
                device_get_handle_by_pci_bus_id_v2,
                device_get_pci_info_v3: lib.get(b"nvmlDeviceGetPciInfo_v3\0").ok().map(|s| *s),
                device_get_uuid: lib.get(b"nvmlDeviceGetUUID\0").ok().map(|s| *s),
                device_get_name: lib.get(b"nvmlDeviceGetName\0").ok().map(|s| *s),
                device_get_temperature: lib.get(b"nvmlDeviceGetTemperature\0").ok().map(|s| *s),
                device_get_power_usage: lib.get(b"nvmlDeviceGetPowerUsage\0").ok().map(|s| *s),
                device_get_power_limit: lib
                    .get(b"nvmlDeviceGetPowerManagementLimit\0")
                    .ok()
                    .map(|s| *s),
                device_get_power_default_limit: lib
                    .get(b"nvmlDeviceGetPowerManagementDefaultLimit\0")
                    .ok()
                    .map(|s| *s),
                device_get_power_constraints: lib
                    .get(b"nvmlDeviceGetPowerManagementLimitConstraints\0")
                    .ok()
                    .map(|s| *s),
                device_get_num_fans: lib.get(b"nvmlDeviceGetNumFans\0").ok().map(|s| *s),
                device_get_fan_speed_v2: lib.get(b"nvmlDeviceGetFanSpeed_v2\0").ok().map(|s| *s),
                device_get_fan_speed: lib.get(b"nvmlDeviceGetFanSpeed\0").ok().map(|s| *s),
                device_get_clock_info: lib.get(b"nvmlDeviceGetClockInfo\0").ok().map(|s| *s),
                device_get_utilization: lib.get(b"nvmlDeviceGetUtilizationRates\0").ok().map(|s| *s),
                set_power_limit: lib
                    .get(b"nvmlDeviceSetPowerManagementLimit\0")
                    .ok()
                    .map(|s| *s),
                set_gpu_locked_clocks: lib
                    .get(b"nvmlDeviceSetGpuLockedClocks\0")
                    .ok()
                    .map(|s| *s),
                reset_gpu_locked_clocks: lib
                    .get(b"nvmlDeviceResetGpuLockedClocks\0")
                    .ok()
                    .map(|s| *s),
                set_mem_locked_clocks: lib
                    .get(b"nvmlDeviceSetMemoryLockedClocks\0")
                    .ok()
                    .map(|s| *s),
                reset_mem_locked_clocks: lib
                    .get(b"nvmlDeviceResetMemoryLockedClocks\0")
                    .ok()
                    .map(|s| *s),
                set_gpc_vf_offset: lib
                    .get(b"nvmlDeviceSetGpcClkVfOffset\0")
                    .ok()
                    .map(|s| *s),
                set_mem_vf_offset: lib
                    .get(b"nvmlDeviceSetMemClkVfOffset\0")
                    .ok()
                    .map(|s| *s),
                set_fan_control_policy: lib
                    .get(b"nvmlDeviceSetFanControlPolicy\0")
                    .ok()
                    .map(|s| *s),
                set_fan_speed_v2: lib.get(b"nvmlDeviceSetFanSpeed_v2\0").ok().map(|s| *s),
                set_default_fan_speed_v2: lib
                    .get(b"nvmlDeviceSetDefaultFanSpeed_v2\0")
                    .ok()
                    .map(|s| *s),
                internal_get_export_table: lib
                    .get(b"nvmlInternalGetExportTable\0")
                    .ok()
                    .map(|s| *s),
            }
        };

        let rc = unsafe {
            // SAFETY: `init_v2` takes no arguments and initializes NVML global state.
            (syms.init_v2)()
        };
        if rc != NVML_SUCCESS {
            tracing::debug!("nvmlInit_v2 returned code {rc}; NVML backend inactive");
            return None;
        }

        Some(Self { _lib: lib, syms })
    }

    /// Discovers all NVIDIA GPUs visible to NVML with canonical PCI BDF and UUID.
    pub fn discover_devices(&self) -> Vec<NvmlDeviceInfo> {
        let mut count: c_uint = 0;
        let rc = unsafe {
            // SAFETY: `count` points to valid stack storage.
            (self.syms.device_get_count_v2)(&mut count)
        };
        if rc != NVML_SUCCESS {
            return Vec::new();
        }

        let mut out = Vec::new();
        for idx in 0..count {
            let mut handle: NvmlDevice = std::ptr::null_mut();
            let rc = unsafe {
                // SAFETY: `handle` is valid stack storage for output `nvmlDevice_t`.
                (self.syms.device_get_handle_by_index_v2)(idx, &mut handle)
            };
            if rc != NVML_SUCCESS || handle.is_null() {
                continue;
            }
            if let Some(pci_bus_id) = self.read_pci_bus_id(handle) {
                out.push(NvmlDeviceInfo {
                    index: idx,
                    pci_bus_id,
                    uuid: self.read_uuid(handle),
                    name: self.read_name(handle),
                });
            }
        }
        out
    }

    /// Samples telemetry for the GPU identified by canonical PCI bus ID.
    pub fn read_sensors_by_pci(&self, pci: &PciBusId) -> Result<NvmlSample, NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        let mut sample = NvmlSample {
            pci_bus_id: pci.as_str().to_string(),
            uuid: self.read_uuid(handle),
            name: self.read_name(handle),
            ..Default::default()
        };

        if let Some(get_temp) = self.syms.device_get_temperature {
            let mut val: c_uint = 0;
            let rc = unsafe {
                // SAFETY: `handle` is a valid NVML device handle and `val` is stack storage.
                get_temp(handle, NVML_TEMPERATURE_GPU, &mut val)
            };
            if rc == NVML_SUCCESS {
                sample.temperature_c = Some(val as f32);
            } else {
                sample.missing_fields.push("temperature_c".into());
            }
        }

        if let Some(get_pwr) = self.syms.device_get_power_usage {
            let mut mw: c_uint = 0;
            let rc = unsafe {
                // SAFETY: `handle` is valid and `mw` is writable stack storage.
                get_pwr(handle, &mut mw)
            };
            if rc == NVML_SUCCESS {
                sample.power_w = Some(mw as f32 / 1000.0);
            } else {
                sample.missing_fields.push("power_w".into());
            }
        }

        if let Some(get_def) = self.syms.device_get_power_default_limit {
            let mut mw: c_uint = 0;
            let rc = unsafe {
                // SAFETY: `handle` is valid and `mw` is writable stack storage.
                get_def(handle, &mut mw)
            };
            if rc == NVML_SUCCESS {
                sample.power_default_w = Some(mw as f32 / 1000.0);
            }
        }

        if let Some(get_cons) = self.syms.device_get_power_constraints {
            let (mut min_mw, mut max_mw) = (0u32, 0u32);
            let rc = unsafe {
                // SAFETY: `handle` is valid and `min_mw`/`max_mw` are stack storage.
                get_cons(handle, &mut min_mw, &mut max_mw)
            };
            if rc == NVML_SUCCESS {
                sample.power_min_w = Some(min_mw as f32 / 1000.0);
                sample.power_max_w = Some(max_mw as f32 / 1000.0);
            }
        }

        // Fan speed: average across all fans via nvmlDeviceGetFanSpeed_v2, fallback to v1.
        let num_fans = self.read_num_fans(handle).unwrap_or(1);
        if let Some(get_fan_v2) = self.syms.device_get_fan_speed_v2 {
            let mut sum = 0u32;
            let mut count = 0u32;
            for fan_idx in 0..num_fans {
                let mut spd: c_uint = 0;
                let rc = unsafe {
                    // SAFETY: `handle` is valid and `spd` is stack storage.
                    get_fan_v2(handle, fan_idx, &mut spd)
                };
                if rc == NVML_SUCCESS && spd <= 100 {
                    sum += spd;
                    count += 1;
                }
            }
            if let Some(avg) = sum.checked_div(count) {
                sample.fan_pct = Some(avg as u8);
            }
        }
        if sample.fan_pct.is_none() {
            if let Some(get_fan) = self.syms.device_get_fan_speed {
                let mut spd: c_uint = 0;
                let rc = unsafe {
                    // SAFETY: `handle` is valid and `spd` is stack storage.
                    get_fan(handle, &mut spd)
                };
                if rc == NVML_SUCCESS && spd <= 100 {
                    sample.fan_pct = Some(spd as u8);
                }
            }
        }

        if let Some(get_clk) = self.syms.device_get_clock_info {
            let mut gfx_mhz: c_uint = 0;
            let rc = unsafe {
                // SAFETY: `handle` is valid and `gfx_mhz` is stack storage.
                get_clk(handle, NVML_CLOCK_GRAPHICS, &mut gfx_mhz)
            };
            if rc == NVML_SUCCESS {
                sample.core_clock_mhz = Some(gfx_mhz);
            }
            let mut mem_mhz: c_uint = 0;
            let rc = unsafe {
                // SAFETY: `handle` is valid and `mem_mhz` is stack storage.
                get_clk(handle, NVML_CLOCK_MEM, &mut mem_mhz)
            };
            if rc == NVML_SUCCESS {
                sample.mem_clock_mhz = Some(mem_mhz);
            }
        }

        if let Some(get_util) = self.syms.device_get_utilization {
            let mut util = NvmlUtilization { gpu: 0, memory: 0 };
            let rc = unsafe {
                // SAFETY: `handle` is valid and `util` is properly aligned stack storage.
                get_util(handle, &mut util)
            };
            if rc == NVML_SUCCESS && util.gpu <= 100 {
                sample.utilization_pct = Some(util.gpu as u8);
            }
        }

        Ok(sample)
    }

    /// Returns `true` if NVML owns a GPU at `pci`.
    pub fn has_device(&self, pci: &PciBusId) -> bool {
        self.handle_by_pci(pci).is_ok()
    }

    /// Reads the GPU's NVML UUID by PCI bus ID for identity pinning.
    pub fn query_uuid_by_pci(&self, pci: &PciBusId) -> Result<Option<String>, NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        Ok(self.read_uuid(handle))
    }

    /// Queries `(vendor_id, device_id)` for `pci` via `nvmlDeviceGetPciInfo_v3`.
    pub fn query_pci_vendor_device(&self, pci: &PciBusId) -> Result<(u16, u16), NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        let get_pci = self
            .syms
            .device_get_pci_info_v3
            .ok_or(NvmlError::NotSupported)?;
        let mut info: NvmlPciInfo = unsafe {
            // SAFETY: `NvmlPciInfo` is a plain C struct; zero-init is valid before NVML fills it.
            std::mem::zeroed()
        };
        let rc = unsafe {
            // SAFETY: `handle` is valid and `info` is stack storage.
            get_pci(handle, &mut info)
        };
        map_nvml_rc("nvmlDeviceGetPciInfo_v3", rc)?;
        decode_nvml_pci_device_id(info.pci_device_id).ok_or(NvmlError::NotSupported)
    }

    /// Queries the number of controllable fans on `pci` (`0` for passive/fanless cards).
    pub fn query_num_fans(&self, pci: &PciBusId) -> Result<u32, NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        if let Some(get_num) = self.syms.device_get_num_fans {
            let mut count: c_uint = 0;
            let rc = unsafe {
                // SAFETY: `handle` is valid and `count` is writable stack storage.
                get_num(handle, &mut count)
            };
            if rc == NVML_SUCCESS {
                return Ok(count);
            }
            if rc != NVML_ERROR_NOT_SUPPORTED {
                map_nvml_rc("nvmlDeviceGetNumFans", rc)?;
            }
        }
        if let Some(get_fan) = self.syms.device_get_fan_speed {
            let mut spd: c_uint = 0;
            let rc = unsafe {
                // SAFETY: `handle` is valid and `spd` is writable stack storage.
                get_fan(handle, &mut spd)
            };
            if rc == NVML_SUCCESS {
                return Ok(1);
            }
            if rc == NVML_ERROR_NOT_SUPPORTED {
                return Ok(0);
            }
            map_nvml_rc("nvmlDeviceGetFanSpeed", rc)?;
        }
        Err(NvmlError::NotSupported)
    }

    /// Queries `(default_w, min_w, max_w)` power limits for `pci`.
    pub fn query_power_limits_w(&self, pci: &PciBusId) -> Result<PowerLimitsW, NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        let default_w = self.syms.device_get_power_default_limit.and_then(|get_def| {
            let mut mw: c_uint = 0;
            let rc = unsafe {
                // SAFETY: `handle` is valid and `mw` is writable stack storage.
                get_def(handle, &mut mw)
            };
            (rc == NVML_SUCCESS).then_some(mw as f32 / 1000.0)
        });
        let (min_w, max_w) = self
            .syms
            .device_get_power_constraints
            .and_then(|get_cons| {
                let (mut min_mw, mut max_mw) = (0u32, 0u32);
                let rc = unsafe {
                    // SAFETY: `handle` is valid and `min_mw`/`max_mw` are writable stack storage.
                    get_cons(handle, &mut min_mw, &mut max_mw)
                };
                (rc == NVML_SUCCESS)
                    .then_some((Some(min_mw as f32 / 1000.0), Some(max_mw as f32 / 1000.0)))
            })
            .unwrap_or((None, None));
        Ok((default_w, min_w, max_w))
    }

    /// Reads current `(mem_clock_mhz, core_clock_mhz)` for `pci`.
    pub fn query_clocks_mhz(&self, pci: &PciBusId) -> Result<(u32, u32), NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        let get_clk = self
            .syms
            .device_get_clock_info
            .ok_or(NvmlError::NotSupported)?;
        let mut mem_mhz: c_uint = 0;
        let rc_mem = unsafe {
            // SAFETY: `handle` is valid and `mem_mhz` is stack storage.
            get_clk(handle, NVML_CLOCK_MEM, &mut mem_mhz)
        };
        map_nvml_rc("nvmlDeviceGetClockInfo(MEM)", rc_mem)?;
        let mut gfx_mhz: c_uint = 0;
        let rc_gfx = unsafe {
            // SAFETY: `handle` is valid and `gfx_mhz` is stack storage.
            get_clk(handle, NVML_CLOCK_GRAPHICS, &mut gfx_mhz)
        };
        map_nvml_rc("nvmlDeviceGetClockInfo(GRAPHICS)", rc_gfx)?;
        Ok((mem_mhz, gfx_mhz))
    }

    /// Captures pre-OC NVML baseline limits for rollback.
    pub fn capture_baseline(&self, pci: &PciBusId) -> Result<NvmlBaseline, NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        let power_limit_mw = self.syms.device_get_power_limit.and_then(|f| {
            let mut mw = 0u32;
            let rc = unsafe {
                // SAFETY: `handle` is valid and `mw` is writable stack storage.
                f(handle, &mut mw)
            };
            (rc == NVML_SUCCESS).then_some(mw)
        });
        let num_fans = self.read_num_fans(handle).unwrap_or(1);

        Ok(NvmlBaseline {
            pci_bus_id: pci.clone(),
            power_limit_mw,
            gpu_locked_clocks_applied: false,
            mem_locked_clocks_applied: false,
            gpc_offset_applied: false,
            mem_offset_applied: false,
            fan_manual_applied: false,
            num_fans,
        })
    }

    /// Applies power management limit in Watts or `%` of default TDP (clamped to `[min, max]`).
    pub fn set_power_limit(&self, pci: &PciBusId, limit: PowerLimit) -> Result<u32, NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        let set_fn = self.syms.set_power_limit.ok_or(NvmlError::NotSupported)?;

        let raw_mw = match limit {
            PowerLimit::Watts(w) => w.saturating_mul(1000),
            PowerLimit::Percent(pct) => {
                let get_def = self
                    .syms
                    .device_get_power_default_limit
                    .ok_or(NvmlError::NotSupported)?;
                let mut def_mw = 0u32;
                let rc = unsafe {
                    // SAFETY: `handle` is valid and `def_mw` is stack storage.
                    get_def(handle, &mut def_mw)
                };
                map_nvml_rc("nvmlDeviceGetPowerManagementDefaultLimit", rc)?;
                def_mw.saturating_mul(u32::from(pct)) / 100
            }
        };

        let clamped_mw = if let Some(get_cons) = self.syms.device_get_power_constraints {
            let (mut min_mw, mut max_mw) = (0u32, 0u32);
            let rc = unsafe {
                // SAFETY: `handle` is valid and `min_mw`/`max_mw` are stack storage.
                get_cons(handle, &mut min_mw, &mut max_mw)
            };
            if rc == NVML_SUCCESS && min_mw <= max_mw {
                raw_mw.clamp(min_mw, max_mw)
            } else {
                raw_mw
            }
        } else {
            raw_mw
        };

        let rc = unsafe {
            // SAFETY: `handle` is valid and `clamped_mw` is passed by value.
            set_fn(handle, clamped_mw)
        };
        map_nvml_rc("nvmlDeviceSetPowerManagementLimit", rc)?;
        Ok(clamped_mw)
    }

    /// Locks GPU core clock (`0` resets locked clocks).
    pub fn set_gpu_locked_clocks(&self, pci: &PciBusId, mhz: u32) -> Result<(), NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        if mhz == 0 {
            let reset_fn = self
                .syms
                .reset_gpu_locked_clocks
                .ok_or(NvmlError::NotSupported)?;
            let rc = unsafe {
                // SAFETY: `handle` is a valid NVML device handle.
                reset_fn(handle)
            };
            return map_nvml_rc("nvmlDeviceResetGpuLockedClocks", rc);
        }
        let set_fn = self
            .syms
            .set_gpu_locked_clocks
            .ok_or(NvmlError::NotSupported)?;
        let rc = unsafe {
            // SAFETY: `handle` is valid and `mhz` is passed by value.
            set_fn(handle, mhz, mhz)
        };
        map_nvml_rc("nvmlDeviceSetGpuLockedClocks", rc)
    }

    /// Attempts public `nvmlDeviceSetMemoryLockedClocks` and verifies observed `NVML_CLOCK_MEM`.
    pub fn set_memory_locked_clocks_public(
        &self,
        pci: &PciBusId,
        mhz: u32,
    ) -> Result<u32, NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        if mhz == 0 {
            let reset_fn = self
                .syms
                .reset_mem_locked_clocks
                .ok_or(NvmlError::NotSupported)?;
            let rc = unsafe {
                // SAFETY: `handle` is valid.
                reset_fn(handle)
            };
            map_nvml_rc("nvmlDeviceResetMemoryLockedClocks", rc)?;
            return Ok(0);
        }

        let set_fn = self
            .syms
            .set_mem_locked_clocks
            .ok_or(NvmlError::NotSupported)?;
        let rc = unsafe {
            // SAFETY: `handle` is valid and `mhz` bounds are passed by value.
            set_fn(handle, mhz, mhz)
        };
        map_nvml_rc("nvmlDeviceSetMemoryLockedClocks", rc)?;

        if let Some(get_clk) = self.syms.device_get_clock_info {
            let mut observed = 0u32;
            let rc = unsafe {
                // SAFETY: `handle` is valid and `observed` is stack storage.
                get_clk(handle, NVML_CLOCK_MEM, &mut observed)
            };
            if rc == NVML_SUCCESS && (mhz == 405 || mhz == 810) && observed > mhz + 150 {
                return Err(NvmlError::LockVerifyMismatch {
                    expected: mhz,
                    observed,
                });
            }
            if rc == NVML_SUCCESS {
                return Ok(observed);
            }
        }
        Ok(mhz)
    }

    /// Applies core clock VF offset (`MHz`).
    pub fn set_core_offset(&self, pci: &PciBusId, offset_mhz: i32) -> Result<(), NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        let set_fn = self.syms.set_gpc_vf_offset.ok_or(NvmlError::NotSupported)?;
        let rc = unsafe {
            // SAFETY: `handle` is valid and `offset_mhz` is passed by value.
            set_fn(handle, offset_mhz)
        };
        map_nvml_rc("nvmlDeviceSetGpcClkVfOffset", rc)
    }

    /// Applies memory clock VF offset (`MHz`).
    pub fn set_mem_offset(&self, pci: &PciBusId, offset_mhz: i32) -> Result<(), NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        let set_fn = self.syms.set_mem_vf_offset.ok_or(NvmlError::NotSupported)?;
        let rc = unsafe {
            // SAFETY: `handle` is valid and `offset_mhz` is passed by value.
            set_fn(handle, offset_mhz)
        };
        map_nvml_rc("nvmlDeviceSetMemClkVfOffset", rc)
    }

    /// Sets manual fan duty (`0..=100%`) across all fans on `pci`.
    pub fn set_fan_duty(&self, pci: &PciBusId, duty_pct: u8) -> Result<(), NvmlError> {
        let handle = self.handle_by_pci(pci)?;
        let num_fans = self.read_num_fans(handle).unwrap_or(1);
        let set_policy = self.syms.set_fan_control_policy;
        let set_speed = self.syms.set_fan_speed_v2.ok_or(NvmlError::NotSupported)?;
        let clamped = u32::from(duty_pct.min(100));

        for fan_idx in 0..num_fans {
            if let Some(policy_fn) = set_policy {
                let rc = unsafe {
                    // SAFETY: `handle` is valid and manual fan policy enum is passed by value.
                    policy_fn(handle, fan_idx, NVML_FAN_POLICY_MANUAL)
                };
                if rc != NVML_SUCCESS && rc != NVML_ERROR_NOT_SUPPORTED {
                    map_nvml_rc("nvmlDeviceSetFanControlPolicy", rc)?;
                }
            }
            let rc = unsafe {
                // SAFETY: `handle` is valid and `clamped` is in `0..=100`.
                set_speed(handle, fan_idx, clamped)
            };
            map_nvml_rc("nvmlDeviceSetFanSpeed_v2", rc)?;
        }
        Ok(())
    }

    /// Rolls back all NVML OC & fan mutations recorded in `baseline`.
    pub fn rollback_baseline(&self, baseline: &NvmlBaseline) -> Result<(), NvmlError> {
        let handle = self.handle_by_pci(&baseline.pci_bus_id)?;
        rollback_baseline_with_syms(&self.syms, handle, baseline)
    }

    /// Queries `nvmlInternalGetExportTable` for `guid` and verifies via `dladdr()` +
    /// `/proc/self/maps` (Linux) or PE module bounds (Windows) that the returned export
    /// table pointer resides within the selected NVML library bounds.
    pub fn verified_internal_export_table(&self, guid: &[u8; 16]) -> Result<*const c_void, String> {
        let get_table = self
            .syms
            .internal_get_export_table
            .ok_or_else(|| "nvmlInternalGetExportTable unavailable".to_string())?;
        let mut table_ptr: *const c_void = std::ptr::null();
        let rc = unsafe {
            // SAFETY: `table_ptr` is valid writable pointer storage and `guid` is a 16-byte GUID.
            get_table(&mut table_ptr, guid)
        };
        if rc != NVML_SUCCESS || table_ptr.is_null() {
            return Err(format!("nvmlInternalGetExportTable failed with rc={rc}"));
        }
        #[cfg(windows)]
        let expected_lib = "nvml";
        #[cfg(not(windows))]
        let expected_lib = "libnvidia-ml";
        verify_nvml_symbol_linux(table_ptr as usize, expected_lib)
            .map_err(|e| e.to_string())?;
        Ok(table_ptr)
    }

    fn handle_by_pci(&self, pci: &PciBusId) -> Result<NvmlDevice, NvmlError> {
        let c_pci = CString::new(pci.as_str()).map_err(|_| NvmlError::DeviceNotFound {
            pci: pci.to_string(),
        })?;
        let mut handle: NvmlDevice = std::ptr::null_mut();
        let rc = unsafe {
            // SAFETY: `c_pci` is NUL-terminated and `handle` is writable stack storage.
            (self.syms.device_get_handle_by_pci_bus_id_v2)(c_pci.as_ptr(), &mut handle)
        };
        if rc != NVML_SUCCESS || handle.is_null() {
            return Err(NvmlError::DeviceNotFound {
                pci: pci.to_string(),
            });
        }
        Ok(handle)
    }

    fn read_pci_bus_id(&self, handle: NvmlDevice) -> Option<PciBusId> {
        let get_pci = self.syms.device_get_pci_info_v3?;
        let mut info: NvmlPciInfo = unsafe {
            // SAFETY: `NvmlPciInfo` is a plain C struct; zero-init is valid before NVML fills it.
            std::mem::zeroed()
        };
        let rc = unsafe {
            // SAFETY: `handle` is valid and `info` is properly sized stack storage.
            get_pci(handle, &mut info)
        };
        if rc != NVML_SUCCESS {
            return None;
        }
        let raw = unsafe {
            // SAFETY: `bus_id` is zero-initialized and populated as a NUL-terminated ASCII string by NVML.
            CStr::from_ptr(info.bus_id.as_ptr()).to_string_lossy()
        };
        PciBusId::parse(&raw).ok()
    }

    fn read_uuid(&self, handle: NvmlDevice) -> Option<String> {
        let f = self.syms.device_get_uuid?;
        let mut buf = [0 as c_char; 96];
        let rc = unsafe {
            // SAFETY: `handle` is valid and `buf` has 96 bytes capacity matching `len`.
            f(handle, buf.as_mut_ptr(), buf.len() as c_uint)
        };
        if rc != NVML_SUCCESS {
            return None;
        }
        let s = unsafe {
            // SAFETY: `buf` is zero-initialized and written by NVML as a NUL-terminated string.
            CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
        };
        (!s.is_empty()).then_some(s)
    }

    fn read_name(&self, handle: NvmlDevice) -> Option<String> {
        let f = self.syms.device_get_name?;
        let mut buf = [0 as c_char; 96];
        let rc = unsafe {
            // SAFETY: `handle` is valid and `buf` has 96 bytes capacity matching `len`.
            f(handle, buf.as_mut_ptr(), buf.len() as c_uint)
        };
        if rc != NVML_SUCCESS {
            return None;
        }
        let s = unsafe {
            // SAFETY: `buf` is zero-initialized and written by NVML as a NUL-terminated string.
            CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
        };
        (!s.is_empty()).then_some(s)
    }

    fn read_num_fans(&self, handle: NvmlDevice) -> Option<u32> {
        let f = self.syms.device_get_num_fans?;
        let mut count: c_uint = 0;
        let rc = unsafe {
            // SAFETY: `handle` is valid and `count` is writable stack storage.
            f(handle, &mut count)
        };
        (rc == NVML_SUCCESS).then_some(count)
    }
}

impl Drop for NvmlBackend {
    fn drop(&mut self) {
        let _ = unsafe {
            // SAFETY: Paired with successful `nvmlInit_v2` in `try_open`, called before `_lib` drops.
            (self.syms.shutdown)()
        };
    }
}

fn rollback_baseline_with_syms(
    syms: &NvmlSymbols,
    handle: NvmlDevice,
    baseline: &NvmlBaseline,
) -> Result<(), NvmlError> {
    let mut first_err = None;

    if baseline.gpu_locked_clocks_applied {
        if let Some(reset_fn) = syms.reset_gpu_locked_clocks {
            let rc = unsafe {
                // SAFETY: `handle` is a valid NVML device handle.
                reset_fn(handle)
            };
            if let Err(e) = map_nvml_rc("nvmlDeviceResetGpuLockedClocks", rc) {
                first_err.get_or_insert(e);
            }
        }
    }
    if baseline.mem_locked_clocks_applied {
        if let Some(reset_fn) = syms.reset_mem_locked_clocks {
            let rc = unsafe {
                // SAFETY: `handle` is a valid NVML device handle.
                reset_fn(handle)
            };
            if let Err(e) = map_nvml_rc("nvmlDeviceResetMemoryLockedClocks", rc) {
                first_err.get_or_insert(e);
            }
        }
    }
    if baseline.gpc_offset_applied {
        if let Some(set_fn) = syms.set_gpc_vf_offset {
            let rc = unsafe {
                // SAFETY: `handle` is valid; resetting VF offset to 0 MHz.
                set_fn(handle, 0)
            };
            if let Err(e) = map_nvml_rc("nvmlDeviceSetGpcClkVfOffset", rc) {
                first_err.get_or_insert(e);
            }
        }
    }
    if baseline.mem_offset_applied {
        if let Some(set_fn) = syms.set_mem_vf_offset {
            let rc = unsafe {
                // SAFETY: `handle` is valid; resetting mem VF offset to 0 MHz.
                set_fn(handle, 0)
            };
            if let Err(e) = map_nvml_rc("nvmlDeviceSetMemClkVfOffset", rc) {
                first_err.get_or_insert(e);
            }
        }
    }
    if let Some(pwr_mw) = baseline.power_limit_mw {
        if let Some(set_fn) = syms.set_power_limit {
            let rc = unsafe {
                // SAFETY: `handle` is valid and `pwr_mw` is the previously saved baseline limit.
                set_fn(handle, pwr_mw)
            };
            if let Err(e) = map_nvml_rc("nvmlDeviceSetPowerManagementLimit", rc) {
                first_err.get_or_insert(e);
            }
        }
    }
    if baseline.fan_manual_applied {
        for fan_idx in 0..baseline.num_fans {
            if let Some(def_fn) = syms.set_default_fan_speed_v2 {
                let _ = unsafe {
                    // SAFETY: `handle` is valid; restores default VBIOS fan control.
                    def_fn(handle, fan_idx)
                };
            }
            if let Some(pol_fn) = syms.set_fan_control_policy {
                let _ = unsafe {
                    // SAFETY: `handle` is valid; restores temperature-controlled fan policy.
                    pol_fn(handle, fan_idx, NVML_FAN_POLICY_TEMPERATURE_CONTOL)
                };
            }
        }
    }

    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn map_nvml_rc(op: &'static str, rc: NvmlReturn) -> Result<(), NvmlError> {
    match rc {
        NVML_SUCCESS => Ok(()),
        NVML_ERROR_NOT_SUPPORTED => Err(NvmlError::NotSupported),
        NVML_ERROR_NO_PERMISSION => Err(NvmlError::NoPermission),
        code => Err(NvmlError::DriverError { op, code }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};

    static GPU_LOCK_RESETS: AtomicUsize = AtomicUsize::new(0);
    static MEM_LOCK_RESETS: AtomicUsize = AtomicUsize::new(0);
    static GPC_OFFSET_RESETS: AtomicUsize = AtomicUsize::new(0);
    static GPC_OFFSET_VAL: AtomicI32 = AtomicI32::new(-1);
    static MEM_OFFSET_RESETS: AtomicUsize = AtomicUsize::new(0);
    static MEM_OFFSET_VAL: AtomicI32 = AtomicI32::new(-1);
    static POWER_RESTORES: AtomicUsize = AtomicUsize::new(0);
    static POWER_RESTORED_MW: AtomicU32 = AtomicU32::new(0);
    static FAN_DEFAULT_RESETS: AtomicUsize = AtomicUsize::new(0);
    static FAN_POLICY_RESETS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn stub_init() -> NvmlReturn {
        NVML_SUCCESS
    }
    unsafe extern "C" fn stub_count(_: *mut c_uint) -> NvmlReturn {
        NVML_SUCCESS
    }
    unsafe extern "C" fn stub_by_idx(_: c_uint, _: *mut NvmlDevice) -> NvmlReturn {
        NVML_SUCCESS
    }
    unsafe extern "C" fn stub_by_pci(_: *const c_char, _: *mut NvmlDevice) -> NvmlReturn {
        NVML_SUCCESS
    }
    unsafe extern "C" fn mock_reset_gpu_locked(_: NvmlDevice) -> NvmlReturn {
        GPU_LOCK_RESETS.fetch_add(1, Ordering::SeqCst);
        NVML_SUCCESS
    }
    unsafe extern "C" fn mock_reset_mem_locked(_: NvmlDevice) -> NvmlReturn {
        MEM_LOCK_RESETS.fetch_add(1, Ordering::SeqCst);
        NVML_SUCCESS
    }
    unsafe extern "C" fn mock_set_gpc_offset(_: NvmlDevice, off: c_int) -> NvmlReturn {
        GPC_OFFSET_RESETS.fetch_add(1, Ordering::SeqCst);
        GPC_OFFSET_VAL.store(off, Ordering::SeqCst);
        NVML_SUCCESS
    }
    unsafe extern "C" fn mock_set_mem_offset(_: NvmlDevice, off: c_int) -> NvmlReturn {
        MEM_OFFSET_RESETS.fetch_add(1, Ordering::SeqCst);
        MEM_OFFSET_VAL.store(off, Ordering::SeqCst);
        NVML_SUCCESS
    }
    unsafe extern "C" fn mock_set_power(_: NvmlDevice, mw: c_uint) -> NvmlReturn {
        POWER_RESTORES.fetch_add(1, Ordering::SeqCst);
        POWER_RESTORED_MW.store(mw, Ordering::SeqCst);
        NVML_SUCCESS
    }
    unsafe extern "C" fn mock_set_default_fan(_: NvmlDevice, _idx: c_uint) -> NvmlReturn {
        FAN_DEFAULT_RESETS.fetch_add(1, Ordering::SeqCst);
        NVML_SUCCESS
    }
    unsafe extern "C" fn mock_set_fan_policy(
        _: NvmlDevice,
        _idx: c_uint,
        pol: c_uint,
    ) -> NvmlReturn {
        if pol == NVML_FAN_POLICY_TEMPERATURE_CONTOL {
            FAN_POLICY_RESETS.fetch_add(1, Ordering::SeqCst);
        }
        NVML_SUCCESS
    }

    #[test]
    fn rollback_baseline_resets_every_applied_domain() {
        GPU_LOCK_RESETS.store(0, Ordering::SeqCst);
        MEM_LOCK_RESETS.store(0, Ordering::SeqCst);
        GPC_OFFSET_RESETS.store(0, Ordering::SeqCst);
        GPC_OFFSET_VAL.store(-1, Ordering::SeqCst);
        MEM_OFFSET_RESETS.store(0, Ordering::SeqCst);
        MEM_OFFSET_VAL.store(-1, Ordering::SeqCst);
        POWER_RESTORES.store(0, Ordering::SeqCst);
        POWER_RESTORED_MW.store(0, Ordering::SeqCst);
        FAN_DEFAULT_RESETS.store(0, Ordering::SeqCst);
        FAN_POLICY_RESETS.store(0, Ordering::SeqCst);

        let syms = NvmlSymbols {
            init_v2: stub_init,
            shutdown: stub_init,
            device_get_count_v2: stub_count,
            device_get_handle_by_index_v2: stub_by_idx,
            device_get_handle_by_pci_bus_id_v2: stub_by_pci,
            device_get_pci_info_v3: None,
            device_get_uuid: None,
            device_get_name: None,
            device_get_temperature: None,
            device_get_power_usage: None,
            device_get_power_limit: None,
            device_get_power_default_limit: None,
            device_get_power_constraints: None,
            device_get_num_fans: None,
            device_get_fan_speed_v2: None,
            device_get_fan_speed: None,
            device_get_clock_info: None,
            device_get_utilization: None,
            set_power_limit: Some(mock_set_power),
            set_gpu_locked_clocks: None,
            reset_gpu_locked_clocks: Some(mock_reset_gpu_locked),
            set_mem_locked_clocks: None,
            reset_mem_locked_clocks: Some(mock_reset_mem_locked),
            set_gpc_vf_offset: Some(mock_set_gpc_offset),
            set_mem_vf_offset: Some(mock_set_mem_offset),
            set_fan_control_policy: Some(mock_set_fan_policy),
            set_fan_speed_v2: None,
            set_default_fan_speed_v2: Some(mock_set_default_fan),
            internal_get_export_table: None,
        };

        let mut baseline = NvmlBaseline {
            pci_bus_id: PciBusId::parse("0000:01:00.0").unwrap(),
            power_limit_mw: Some(320_000),
            gpu_locked_clocks_applied: false,
            mem_locked_clocks_applied: false,
            gpc_offset_applied: false,
            mem_offset_applied: false,
            fan_manual_applied: false,
            num_fans: 2,
        };
        baseline.mark_applied_domains(true, true, true, true, true);

        rollback_baseline_with_syms(&syms, std::ptr::null_mut(), &baseline).unwrap();

        assert_eq!(GPU_LOCK_RESETS.load(Ordering::SeqCst), 1);
        assert_eq!(MEM_LOCK_RESETS.load(Ordering::SeqCst), 1);
        assert_eq!(GPC_OFFSET_RESETS.load(Ordering::SeqCst), 1);
        assert_eq!(GPC_OFFSET_VAL.load(Ordering::SeqCst), 0);
        assert_eq!(MEM_OFFSET_RESETS.load(Ordering::SeqCst), 1);
        assert_eq!(MEM_OFFSET_VAL.load(Ordering::SeqCst), 0);
        assert_eq!(POWER_RESTORES.load(Ordering::SeqCst), 1);
        assert_eq!(POWER_RESTORED_MW.load(Ordering::SeqCst), 320_000);
        assert_eq!(FAN_DEFAULT_RESETS.load(Ordering::SeqCst), 2);
        assert_eq!(FAN_POLICY_RESETS.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn decode_nvml_pci_device_id_splits_vendor_and_device() {
        assert_eq!(
            decode_nvml_pci_device_id(0x2704_10de),
            Some((0x10de, 0x2704))
        );
        assert_eq!(
            decode_nvml_pci_device_id(0x1e09_10de),
            Some((0x10de, 0x1e09))
        );
        assert_eq!(decode_nvml_pci_device_id(0x0000_10de), None);
        assert_eq!(decode_nvml_pci_device_id(0x2704_0000), None);
    }
}
