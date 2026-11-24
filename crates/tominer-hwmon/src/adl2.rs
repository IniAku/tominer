//! Cross-platform AMD Windows ADL2 (`atiadlxx.dll` / `atiadlxy.dll`) telemetry & OC interface.
//!
//! On Linux/Unix, AMD telemetry and OC use unprivileged `amdgpu` sysfs ([`crate::amdgpu_sysfs`]),
//! and this module provides safe no-op stubs alongside platform-independent ADL2 PMLog/BDF
//! decoders covered by unit tests.
//!
//! Strictly preserves `null`-honesty: unsupported or out-of-range sensors yield `None` (JSON
//! `null`), never fabricated `0`.

use serde::{Deserialize, Serialize};
use tominer_core::config::PowerLimit;
use tominer_core::types::PciBusId;

/// Maximum number of sensors in AMD ADL2 `ADLPMLogDataOutput`.
pub const ADL_PMLOG_MAX_SENSORS: usize = 256;

/// AMD ADL2 `ADL_PMLOG_SENSORS` enum indices (`adl_defines.h`).
pub const ADL_PMLOG_CLK_GFXCLK: usize = 1;
pub const ADL_PMLOG_CLK_MEMCLK: usize = 2;
pub const ADL_PMLOG_TEMPERATURE_EDGE: usize = 8;
pub const ADL_PMLOG_TEMPERATURE_MEM: usize = 9;
pub const ADL_PMLOG_FAN_RPM: usize = 14;
pub const ADL_PMLOG_FAN_PERCENTAGE: usize = 15;
pub const ADL_PMLOG_INFO_ACTIVITY_GFX: usize = 19;
pub const ADL_PMLOG_ASIC_POWER: usize = 23;
pub const ADL_PMLOG_TEMPERATURE_HOTSPOT: usize = 27;
pub const ADL_PMLOG_TEMPERATURE_GFX: usize = 28;
pub const ADL_PMLOG_GFX_POWER: usize = 30;
pub const ADL_PMLOG_TEMPERATURE_HOTSPOT_GCD: usize = 50;
pub const ADL_PMLOG_BOARD_POWER: usize = 73;

/// AMD ADL2 OverdriveN temperature sensor selectors (`adl_defines.h`).
pub const ADL_ODN_TEMPERATURE_EDGE: i32 = 1;
pub const ADL_ODN_TEMPERATURE_MEM: i32 = 2;
pub const ADL_ODN_TEMPERATURE_HOTSPOT: i32 = 7;

/// AMD ADL2 OverdriveN fan speed modes (`adl_defines.h`).
pub const ADL_DL_FANCTRL_SPEED_TYPE_PERCENT: i32 = 1;
pub const ADL_DL_FANCTRL_SPEED_TYPE_RPM: i32 = 2;

/// Single sensor entry in AMD ADL2 `ADLPMLogDataOutput`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdlSingleSensorData {
    pub supported: i32,
    pub value: i32,
}

/// AMD ADL2 `ADLPMLogDataOutput` structure populated by `ADL2_New_QueryPMLogData_Get`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AdlPmLogDataOutput {
    pub size: i32,
    pub sensors: [AdlSingleSensorData; ADL_PMLOG_MAX_SENSORS],
}

impl Default for AdlPmLogDataOutput {
    fn default() -> Self {
        Self {
            size: std::mem::size_of::<Self>() as i32,
            sensors: [AdlSingleSensorData::default(); ADL_PMLOG_MAX_SENSORS],
        }
    }
}

/// Parsed `(bus, device, function)` identity for an ADL2 adapter entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdlAdapterBdf {
    pub adapter_index: i32,
    pub bus: i32,
    pub device: i32,
    pub function: i32,
    pub present: bool,
}

/// Raw ADL2 sensor reading for a single AMD GPU on Windows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Adl2Sample {
    pub pci_bus_id: String,
    pub temperature_c: Option<f32>,
    pub hotspot_c: Option<f32>,
    pub memory_temp_c: Option<f32>,
    pub fan_pct: Option<u8>,
    pub fan_rpm: Option<u32>,
    pub power_w: Option<f32>,
    pub core_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub utilization_pct: Option<u8>,
}

/// Captured Windows ADL2 baseline for OC rollback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Adl2Baseline {
    pub pci_bus_id: PciBusId,
    pub adapter_index: i32,
}

/// Errors returned by ADL2 initialization, telemetry, or Overdrive operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Adl2Error {
    #[error("ADL2 is only supported on Windows")]
    UnsupportedPlatform,
    #[error("ADL2 library (atiadlxx.dll / atiadlxy.dll) unavailable: {0}")]
    Unavailable(String),
    #[error("ADL2 adapter not found for PCI {pci}")]
    DeviceNotFound { pci: String },
    #[error("ADL2 call '{op}' failed with code {code}")]
    DriverError { op: &'static str, code: i32 },
    #[error("ADL2 OC write operation '{0}' is not implemented on Windows (read-only telemetry only)")]
    UnsupportedOperation(&'static str),
}

/// Parses `(bus, device, function)` from a canonical [`PciBusId`] (`dddd:bb:dd.f`).
pub fn parse_pci_bdf_components(pci: &PciBusId) -> Option<(u8, u8, u8)> {
    // Canonical format from `PciBusId::parse` is always `dddd:bb:dd.f`.
    let s = pci.as_str();
    let (_, rest) = s.split_once(':')?;
    let (bus_s, dev_func) = rest.split_once(':')?;
    let (dev_s, func_s) = dev_func.split_once('.')?;
    let bus = u8::from_str_radix(bus_s, 16).ok()?;
    let device = u8::from_str_radix(dev_s, 16).ok()?;
    let function = u8::from_str_radix(func_s, 16).ok()?;
    Some((bus, device, function))
}

/// Matches a [`PciBusId`] against enumerated ADL2 adapters by `(bus, device, function)`.
///
/// Prefers an entry with `present == true` when multiple display heads share the same PCI BDF,
/// falling back to the first matching adapter index if none report `present`.
pub fn match_adapter_index_by_pci(adapters: &[AdlAdapterBdf], pci: &PciBusId) -> Option<i32> {
    let (bus, dev, func) = parse_pci_bdf_components(pci)?;
    let (bus_i, dev_i, func_i) = (i32::from(bus), i32::from(dev), i32::from(func));

    let mut fallback: Option<i32> = None;
    for a in adapters {
        if a.bus == bus_i && a.device == dev_i && a.function == func_i {
            if a.present {
                return Some(a.adapter_index);
            }
            if fallback.is_none() {
                fallback = Some(a.adapter_index);
            }
        }
    }
    fallback
}

/// Parses `(vendor_id, device_id)` from a Windows PCI PnP or ADL2 UDID string such as
/// `PCI\VEN_1002&DEV_73DF&SUBSYS_...` or `PCI_VEN_1002&DEV_73DF&...`.
pub fn parse_pnp_vendor_device(raw: &str) -> Option<(u16, u16)> {
    let upper = raw.to_ascii_uppercase();
    let extract_hex4 = |tag: &str| -> Option<u16> {
        let idx = upper.find(tag)?;
        let rest = &upper[idx + tag.len()..];
        let hex: String = rest
            .chars()
            .take_while(|c| c.is_ascii_hexdigit())
            .take(4)
            .collect();
        if hex.len() != 4 {
            return None;
        }
        u16::from_str_radix(&hex, 16).ok()
    };
    let vendor_id = extract_hex4("VEN_")?;
    let device_id = extract_hex4("DEV_")?;
    if vendor_id == 0 || device_id == 0 {
        None
    } else {
        Some((vendor_id, device_id))
    }
}

/// Decodes a Windows ADL2 `ADLPMLogDataOutput` buffer into a `null`-honest [`Adl2Sample`].
///
/// Unsupported sensors (`supported == 0`) and implausible negative/out-of-range values
/// strictly yield `None` (JSON `null`), never fabricated `0`.
pub fn decode_pmlog_sample(pci: &PciBusId, pmlog: &AdlPmLogDataOutput) -> Adl2Sample {
    let supported_i32 = |idx: usize| -> Option<i32> {
        let entry = pmlog.sensors.get(idx)?;
        if entry.supported != 0 {
            Some(entry.value)
        } else {
            None
        }
    };

    let decode_temp = |idx: usize| -> Option<f32> {
        let v = supported_i32(idx)?;
        if (-40..=150).contains(&v) {
            Some(v as f32)
        } else {
            None
        }
    };

    let decode_pct = |idx: usize| -> Option<u8> {
        let v = supported_i32(idx)?;
        if (0..=100).contains(&v) {
            Some(v as u8)
        } else {
            None
        }
    };

    let decode_u32 = |idx: usize| -> Option<u32> {
        let v = supported_i32(idx)?;
        u32::try_from(v).ok()
    };

    // Prefer total board power (TBP), then ASIC power, then GFX power.
    let power_w = supported_i32(ADL_PMLOG_BOARD_POWER)
        .or_else(|| supported_i32(ADL_PMLOG_ASIC_POWER))
        .or_else(|| supported_i32(ADL_PMLOG_GFX_POWER))
        .and_then(|w| if (0..=2000).contains(&w) { Some(w as f32) } else { None });

    Adl2Sample {
        pci_bus_id: pci.as_str().to_string(),
        temperature_c: decode_temp(ADL_PMLOG_TEMPERATURE_EDGE)
            .or_else(|| decode_temp(ADL_PMLOG_TEMPERATURE_GFX)),
        hotspot_c: decode_temp(ADL_PMLOG_TEMPERATURE_HOTSPOT)
            .or_else(|| decode_temp(ADL_PMLOG_TEMPERATURE_HOTSPOT_GCD)),
        memory_temp_c: decode_temp(ADL_PMLOG_TEMPERATURE_MEM),
        fan_pct: decode_pct(ADL_PMLOG_FAN_PERCENTAGE),
        fan_rpm: decode_u32(ADL_PMLOG_FAN_RPM),
        power_w,
        core_clock_mhz: decode_u32(ADL_PMLOG_CLK_GFXCLK),
        mem_clock_mhz: decode_u32(ADL_PMLOG_CLK_MEMCLK),
        utilization_pct: decode_pct(ADL_PMLOG_INFO_ACTIVITY_GFX),
    }
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::{c_int, c_void};
    use libloading::Library;

    const ADL_OK: c_int = 0;
    const ADL_MAX_PATH: usize = 256;

    /// Windows `AdapterInfo` C struct (`adl_structures.h`).
    #[repr(C)]
    #[derive(Clone)]
    struct AdapterInfo {
        i_size: c_int,
        i_adapter_index: c_int,
        str_udid: [u8; ADL_MAX_PATH],
        i_bus_number: c_int,
        i_device_number: c_int,
        i_function_number: c_int,
        i_vendor_id: c_int,
        str_adapter_name: [u8; ADL_MAX_PATH],
        str_display_name: [u8; ADL_MAX_PATH],
        i_present: c_int,
        i_exist: c_int,
        str_driver_path: [u8; ADL_MAX_PATH],
        str_driver_path_ext: [u8; ADL_MAX_PATH],
        str_pnp_string: [u8; ADL_MAX_PATH],
        i_os_display_index: c_int,
    }

    impl Default for AdapterInfo {
        fn default() -> Self {
            Self {
                i_size: std::mem::size_of::<Self>() as c_int,
                i_adapter_index: -1,
                str_udid: [0; ADL_MAX_PATH],
                i_bus_number: -1,
                i_device_number: -1,
                i_function_number: -1,
                i_vendor_id: 0,
                str_adapter_name: [0; ADL_MAX_PATH],
                str_display_name: [0; ADL_MAX_PATH],
                i_present: 0,
                i_exist: 0,
                str_driver_path: [0; ADL_MAX_PATH],
                str_driver_path_ext: [0; ADL_MAX_PATH],
                str_pnp_string: [0; ADL_MAX_PATH],
                i_os_display_index: 0,
            }
        }
    }

    /// Windows `ADLODNPerformanceStatus` C struct (`adl_structures.h`).
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct AdlOdnPerformanceStatus {
        i_core_clock: c_int,
        i_memory_clock: c_int,
        i_dcef_clock: c_int,
        i_gfx_clock: c_int,
        i_uvd_clock: c_int,
        i_vce_clock: c_int,
        i_gpu_activity_percent: c_int,
        i_current_core_performance_level: c_int,
        i_current_memory_performance_level: c_int,
        i_current_dcef_performance_level: c_int,
        i_current_gfx_performance_level: c_int,
        i_uvd_performance_level: c_int,
        i_vce_performance_level: c_int,
        i_current_bus_speed: c_int,
        i_current_bus_lanes: c_int,
        i_maximum_bus_lanes: c_int,
        i_vddc: c_int,
        i_vddci: c_int,
    }

    /// Windows `ADLODNFanControl` C struct (`adl_structures.h`).
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct AdlOdnFanControl {
        i_mode: c_int,
        i_fan_control_mode: c_int,
        i_current_fan_speed_mode: c_int,
        i_current_fan_speed: c_int,
        i_target_fan_speed: c_int,
        i_target_temperature: c_int,
        i_min_performance_clock: c_int,
        i_min_fan_limit: c_int,
    }

    type FnAdl2MainControlCreate =
        unsafe extern "C" fn(*const c_void, c_int, *mut *mut c_void) -> c_int;
    type FnAdl2MainControlDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnAdl2AdapterNumberOfAdaptersGet = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;
    type FnAdl2AdapterAdapterInfoGet =
        unsafe extern "C" fn(*mut c_void, *mut AdapterInfo, c_int) -> c_int;
    type FnAdl2NewQueryPmLogDataGet =
        unsafe extern "C" fn(*mut c_void, c_int, *mut AdlPmLogDataOutput) -> c_int;
    type FnAdl2OdnTemperatureGet =
        unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut c_int) -> c_int;
    type FnAdl2OdnPerformanceStatusGet =
        unsafe extern "C" fn(*mut c_void, c_int, *mut AdlOdnPerformanceStatus) -> c_int;
    type FnAdl2OdnFanControlGet =
        unsafe extern "C" fn(*mut c_void, c_int, *mut AdlOdnFanControl) -> c_int;

    pub struct Adl2Backend {
        _lib: Library,
        context: *mut c_void,
        destroy_fn: FnAdl2MainControlDestroy,
        num_adapters_get: Option<FnAdl2AdapterNumberOfAdaptersGet>,
        adapter_info_get: Option<FnAdl2AdapterAdapterInfoGet>,
        pmlog_get: Option<FnAdl2NewQueryPmLogDataGet>,
        odn_temp_get: Option<FnAdl2OdnTemperatureGet>,
        odn_perf_get: Option<FnAdl2OdnPerformanceStatusGet>,
        odn_fan_get: Option<FnAdl2OdnFanControlGet>,
    }

    // SAFETY: ADL2 context handle is only accessed under `&self` / Drop teardown on Windows.
    unsafe impl Send for Adl2Backend {}
    // SAFETY: ADL2 context calls serialize at driver boundary.
    unsafe impl Sync for Adl2Backend {}

    impl Adl2Backend {
        pub fn try_open() -> Result<Option<Self>, Adl2Error> {
            let lib = unsafe {
                // SAFETY: Dynamically loading standard AMD Windows display library (`atiadlxx.dll` / `atiadlxy.dll`).
                Library::new("atiadlxx.dll").or_else(|_| Library::new("atiadlxy.dll"))
            }
            .map_err(|e| Adl2Error::Unavailable(e.to_string()))?;

            extern "C" {
                fn calloc(num: usize, size: usize) -> *mut c_void;
            }

            unsafe extern "C" fn adl_malloc(size: c_int) -> *mut c_void {
                if size <= 0 {
                    return std::ptr::null_mut();
                }
                // SAFETY: `size > 0` checked above; CRT `calloc` pairs safely with `atiadlxx.dll`'s
                // CRT `free()` without corrupting Rust's global allocator heap.
                calloc(1, size as usize)
            }

            let create_fn: FnAdl2MainControlCreate = unsafe {
                // SAFETY: Resolving documented `ADL2_Main_Control_Create` C ABI symbol.
                *lib.get::<FnAdl2MainControlCreate>(b"ADL2_Main_Control_Create\0")
                    .map_err(|e| Adl2Error::Unavailable(e.to_string()))?
            };
            let destroy_fn: FnAdl2MainControlDestroy = unsafe {
                // SAFETY: Resolving documented `ADL2_Main_Control_Destroy` C ABI symbol.
                *lib.get::<FnAdl2MainControlDestroy>(b"ADL2_Main_Control_Destroy\0")
                    .map_err(|e| Adl2Error::Unavailable(e.to_string()))?
            };

            let num_adapters_get = unsafe {
                // SAFETY: Optional resolution of documented `ADL2_Adapter_NumberOfAdapters_Get`.
                lib.get::<FnAdl2AdapterNumberOfAdaptersGet>(
                    b"ADL2_Adapter_NumberOfAdapters_Get\0",
                )
                .ok()
                .map(|s| *s)
            };
            let adapter_info_get = unsafe {
                // SAFETY: Optional resolution of documented `ADL2_Adapter_AdapterInfo_Get`.
                lib.get::<FnAdl2AdapterAdapterInfoGet>(b"ADL2_Adapter_AdapterInfo_Get\0")
                    .ok()
                    .map(|s| *s)
            };
            let pmlog_get = unsafe {
                // SAFETY: Optional resolution of documented `ADL2_New_QueryPMLogData_Get`.
                lib.get::<FnAdl2NewQueryPmLogDataGet>(b"ADL2_New_QueryPMLogData_Get\0")
                    .ok()
                    .map(|s| *s)
            };
            let odn_temp_get = unsafe {
                // SAFETY: Optional resolution of documented `ADL2_OverdriveN_Temperature_Get`.
                lib.get::<FnAdl2OdnTemperatureGet>(b"ADL2_OverdriveN_Temperature_Get\0")
                    .ok()
                    .map(|s| *s)
            };
            let odn_perf_get = unsafe {
                // SAFETY: Optional resolution of documented `ADL2_OverdriveN_PerformanceStatus_Get`.
                lib.get::<FnAdl2OdnPerformanceStatusGet>(
                    b"ADL2_OverdriveN_PerformanceStatus_Get\0",
                )
                .ok()
                .map(|s| *s)
            };
            let odn_fan_get = unsafe {
                // SAFETY: Optional resolution of documented `ADL2_OverdriveN_FanControl_Get`.
                lib.get::<FnAdl2OdnFanControlGet>(b"ADL2_OverdriveN_FanControl_Get\0")
                    .ok()
                    .map(|s| *s)
            };

            let mut context: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                // SAFETY: Valid allocator callback and stack pointer for `context`.
                create_fn(adl_malloc as *const c_void, 1, &mut context)
            };
            if rc != ADL_OK || context.is_null() {
                tracing::warn!("ADL2_Main_Control_Create failed with code {rc}");
                return Err(Adl2Error::DriverError {
                    op: "ADL2_Main_Control_Create",
                    code: rc,
                });
            }

            Ok(Some(Self {
                _lib: lib,
                context,
                destroy_fn,
                num_adapters_get,
                adapter_info_get,
                pmlog_get,
                odn_temp_get,
                odn_perf_get,
                odn_fan_get,
            }))
        }

        fn enumerate_adapter_infos(&self) -> Result<Vec<AdapterInfo>, Adl2Error> {
            let Some(num_fn) = self.num_adapters_get else {
                return Err(Adl2Error::Unavailable(
                    "ADL2_Adapter_NumberOfAdapters_Get missing".into(),
                ));
            };
            let Some(info_fn) = self.adapter_info_get else {
                return Err(Adl2Error::Unavailable(
                    "ADL2_Adapter_AdapterInfo_Get missing".into(),
                ));
            };

            let mut count: c_int = 0;
            let rc = unsafe {
                // SAFETY: `self.context` is a valid ADL2 context and `count` is writable stack storage.
                num_fn(self.context, &mut count)
            };
            if rc != ADL_OK {
                return Err(Adl2Error::DriverError {
                    op: "ADL2_Adapter_NumberOfAdapters_Get",
                    code: rc,
                });
            }
            if count <= 0 {
                return Ok(Vec::new());
            }

            let mut infos = vec![AdapterInfo::default(); count as usize];
            let buf_bytes = (infos.len() * std::mem::size_of::<AdapterInfo>()) as c_int;
            let rc = unsafe {
                // SAFETY: `infos` has capacity for `count` `AdapterInfo` structs and `buf_bytes` is its exact byte size.
                info_fn(self.context, infos.as_mut_ptr(), buf_bytes)
            };
            if rc != ADL_OK {
                return Err(Adl2Error::DriverError {
                    op: "ADL2_Adapter_AdapterInfo_Get",
                    code: rc,
                });
            }
            Ok(infos)
        }

        fn resolve_adapter_info(&self, pci: &PciBusId) -> Result<AdapterInfo, Adl2Error> {
            let infos = self.enumerate_adapter_infos()?;
            let bdfs: Vec<AdlAdapterBdf> = infos
                .iter()
                .map(|a| AdlAdapterBdf {
                    adapter_index: a.i_adapter_index,
                    bus: a.i_bus_number,
                    device: a.i_device_number,
                    function: a.i_function_number,
                    present: a.i_present != 0,
                })
                .collect();

            let idx =
                match_adapter_index_by_pci(&bdfs, pci).ok_or_else(|| Adl2Error::DeviceNotFound {
                    pci: pci.to_string(),
                })?;
            infos
                .into_iter()
                .find(|a| a.i_adapter_index == idx)
                .ok_or_else(|| Adl2Error::DeviceNotFound {
                    pci: pci.to_string(),
                })
        }

        fn resolve_adapter_index(&self, pci: &PciBusId) -> Result<c_int, Adl2Error> {
            self.resolve_adapter_info(pci).map(|a| a.i_adapter_index)
        }

        pub fn has_device(&self, pci: &PciBusId) -> bool {
            self.resolve_adapter_index(pci).is_ok()
        }

        pub fn capture_baseline(&self, pci: &PciBusId) -> Result<Adl2Baseline, Adl2Error> {
            let adapter_index = self.resolve_adapter_index(pci)?;
            Ok(Adl2Baseline {
                pci_bus_id: pci.clone(),
                adapter_index,
            })
        }

        pub fn query_pci_vendor_device(&self, pci: &PciBusId) -> Result<(u16, u16), Adl2Error> {
            let info = self.resolve_adapter_info(pci)?;
            let c_str_from = |bytes: &[u8]| -> String {
                let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                String::from_utf8_lossy(&bytes[..end]).into_owned()
            };
            let pnp = c_str_from(&info.str_pnp_string);
            if let Some(pair) = parse_pnp_vendor_device(&pnp) {
                return Ok(pair);
            }
            let udid = c_str_from(&info.str_udid);
            if let Some(pair) = parse_pnp_vendor_device(&udid) {
                return Ok(pair);
            }
            Err(Adl2Error::Unavailable(format!(
                "ADL2 PnP/UDID missing PCI vendor/device for {pci}"
            )))
        }

        pub fn query_num_fans(&self, pci: &PciBusId) -> Result<Option<u32>, Adl2Error> {
            let sample = self.read_sensors_by_pci(pci)?;
            if sample.fan_pct.is_some() || sample.fan_rpm.is_some() {
                Ok(Some(1))
            } else {
                Ok(None)
            }
        }

        pub fn read_sensors_by_pci(&self, pci: &PciBusId) -> Result<Adl2Sample, Adl2Error> {
            let adapter_idx = self.resolve_adapter_index(pci)?;

            let mut sample = Adl2Sample {
                pci_bus_id: pci.as_str().to_string(),
                ..Default::default()
            };

            // Primary path (RDNA2/3/4): `ADL2_New_QueryPMLogData_Get`.
            if let Some(pmlog_fn) = self.pmlog_get {
                let mut pmlog = AdlPmLogDataOutput::default();
                let rc = unsafe {
                    // SAFETY: `self.context` is valid and `pmlog` is initialized with `size = sizeof(AdlPmLogDataOutput)`.
                    pmlog_fn(self.context, adapter_idx, &mut pmlog)
                };
                if rc == ADL_OK {
                    sample = decode_pmlog_sample(pci, &pmlog);
                }
            }

            // Fallback path (OverdriveN) for any missing temperature sensors.
            if let Some(temp_fn) = self.odn_temp_get {
                let read_odn_temp = |selector: c_int| -> Option<f32> {
                    let mut milli_c: c_int = 0;
                    let rc = unsafe {
                        // SAFETY: `self.context` is valid and `milli_c` is writable stack storage.
                        temp_fn(self.context, adapter_idx, selector, &mut milli_c)
                    };
                    if rc == ADL_OK {
                        let c = (milli_c as f32) / 1000.0;
                        if (-40.0..=150.0).contains(&c) {
                            return Some(c);
                        }
                    }
                    None
                };

                if sample.temperature_c.is_none() {
                    sample.temperature_c = read_odn_temp(ADL_ODN_TEMPERATURE_EDGE);
                }
                if sample.hotspot_c.is_none() {
                    sample.hotspot_c = read_odn_temp(ADL_ODN_TEMPERATURE_HOTSPOT);
                }
                if sample.memory_temp_c.is_none() {
                    sample.memory_temp_c = read_odn_temp(ADL_ODN_TEMPERATURE_MEM);
                }
            }

            // Fallback path (OverdriveN) for core/mem clocks and GPU utilization.
            if (sample.core_clock_mhz.is_none()
                || sample.mem_clock_mhz.is_none()
                || sample.utilization_pct.is_none())
                && self.odn_perf_get.is_some()
            {
                if let Some(perf_fn) = self.odn_perf_get {
                    let mut perf = AdlOdnPerformanceStatus::default();
                    let rc = unsafe {
                        // SAFETY: `self.context` is valid and `perf` is zero-initialized writable stack storage.
                        perf_fn(self.context, adapter_idx, &mut perf)
                    };
                    if rc == ADL_OK {
                        if sample.core_clock_mhz.is_none() && perf.i_core_clock > 0 {
                            sample.core_clock_mhz = Some((perf.i_core_clock / 100) as u32);
                        }
                        if sample.mem_clock_mhz.is_none() && perf.i_memory_clock > 0 {
                            sample.mem_clock_mhz = Some((perf.i_memory_clock / 100) as u32);
                        }
                        if sample.utilization_pct.is_none()
                            && (0..=100).contains(&perf.i_gpu_activity_percent)
                        {
                            sample.utilization_pct = Some(perf.i_gpu_activity_percent as u8);
                        }
                    }
                }
            }

            // Fallback path (OverdriveN) for fan % / RPM.
            if (sample.fan_pct.is_none() || sample.fan_rpm.is_none()) && self.odn_fan_get.is_some()
            {
                if let Some(fan_fn) = self.odn_fan_get {
                    let mut fan = AdlOdnFanControl::default();
                    let rc = unsafe {
                        // SAFETY: `self.context` is valid and `fan` is zero-initialized writable stack storage.
                        fan_fn(self.context, adapter_idx, &mut fan)
                    };
                    if rc == ADL_OK {
                        if fan.i_current_fan_speed_mode == ADL_DL_FANCTRL_SPEED_TYPE_PERCENT
                            && sample.fan_pct.is_none()
                            && (0..=100).contains(&fan.i_current_fan_speed)
                        {
                            sample.fan_pct = Some(fan.i_current_fan_speed as u8);
                        } else if fan.i_current_fan_speed_mode == ADL_DL_FANCTRL_SPEED_TYPE_RPM
                            && sample.fan_rpm.is_none()
                            && fan.i_current_fan_speed >= 0
                        {
                            sample.fan_rpm = Some(fan.i_current_fan_speed as u32);
                        }
                    }
                }
            }

            Ok(sample)
        }

        pub fn set_power_limit(&self, _pci: &PciBusId, _limit: PowerLimit) -> Result<(), Adl2Error> {
            Err(Adl2Error::UnsupportedOperation("ADL2_Overdrive8_Setting_Set(power_limit)"))
        }

        pub fn set_vddc_offset(&self, _pci: &PciBusId, _offset_mv: i32) -> Result<(), Adl2Error> {
            Err(Adl2Error::UnsupportedOperation("ADL2_Overdrive8_Setting_Set(vddc_offset)"))
        }

        pub fn set_fan_duty(&self, _pci: &PciBusId, _duty_pct: u8) -> Result<(), Adl2Error> {
            Err(Adl2Error::UnsupportedOperation("ADL2_OverdriveN_FanControl_Set"))
        }

        pub fn rollback(&self, _baseline: &Adl2Baseline) -> Result<(), Adl2Error> {
            Ok(())
        }
    }

    impl Drop for Adl2Backend {
        fn drop(&mut self) {
            if !self.context.is_null() {
                let _ = unsafe {
                    // SAFETY: Paired with successful `ADL2_Main_Control_Create` before `_lib` drops.
                    (self.destroy_fn)(self.context)
                };
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;

    /// Safe non-Windows no-op stub for AMD ADL2.
    #[derive(Debug, Default)]
    pub struct Adl2Backend;

    impl Adl2Backend {
        pub fn try_open() -> Result<Option<Self>, Adl2Error> {
            Ok(None)
        }

        pub fn has_device(&self, _pci: &PciBusId) -> bool {
            false
        }

        pub fn capture_baseline(&self, _pci: &PciBusId) -> Result<Adl2Baseline, Adl2Error> {
            Err(Adl2Error::UnsupportedPlatform)
        }

        pub fn query_pci_vendor_device(&self, _pci: &PciBusId) -> Result<(u16, u16), Adl2Error> {
            Err(Adl2Error::UnsupportedPlatform)
        }

        pub fn query_num_fans(&self, _pci: &PciBusId) -> Result<Option<u32>, Adl2Error> {
            Err(Adl2Error::UnsupportedPlatform)
        }

        pub fn read_sensors_by_pci(&self, _pci: &PciBusId) -> Result<Adl2Sample, Adl2Error> {
            Err(Adl2Error::UnsupportedPlatform)
        }

        pub fn set_power_limit(&self, _pci: &PciBusId, _limit: PowerLimit) -> Result<(), Adl2Error> {
            Err(Adl2Error::UnsupportedPlatform)
        }

        pub fn set_vddc_offset(&self, _pci: &PciBusId, _offset_mv: i32) -> Result<(), Adl2Error> {
            Err(Adl2Error::UnsupportedPlatform)
        }

        pub fn set_fan_duty(&self, _pci: &PciBusId, _duty_pct: u8) -> Result<(), Adl2Error> {
            Err(Adl2Error::UnsupportedPlatform)
        }

        pub fn rollback(&self, _baseline: &Adl2Baseline) -> Result<(), Adl2Error> {
            Ok(())
        }
    }
}

pub use imp::Adl2Backend;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_pmlog_rdna_sensors_and_null_honesty() {
        let pci = PciBusId::parse("0000:09:00.0").unwrap();
        let mut pmlog = AdlPmLogDataOutput::default();
        pmlog.sensors[ADL_PMLOG_TEMPERATURE_EDGE] = AdlSingleSensorData {
            supported: 1,
            value: 58,
        };
        pmlog.sensors[ADL_PMLOG_TEMPERATURE_HOTSPOT] = AdlSingleSensorData {
            supported: 1,
            value: 74,
        };
        pmlog.sensors[ADL_PMLOG_TEMPERATURE_MEM] = AdlSingleSensorData {
            supported: 1,
            value: 66,
        };
        pmlog.sensors[ADL_PMLOG_BOARD_POWER] = AdlSingleSensorData {
            supported: 1,
            value: 145,
        };
        pmlog.sensors[ADL_PMLOG_FAN_RPM] = AdlSingleSensorData {
            supported: 1,
            value: 1820,
        };
        pmlog.sensors[ADL_PMLOG_FAN_PERCENTAGE] = AdlSingleSensorData {
            supported: 1,
            value: 52,
        };
        pmlog.sensors[ADL_PMLOG_CLK_GFXCLK] = AdlSingleSensorData {
            supported: 1,
            value: 2150,
        };
        pmlog.sensors[ADL_PMLOG_CLK_MEMCLK] = AdlSingleSensorData {
            supported: 1,
            value: 1000,
        };
        pmlog.sensors[ADL_PMLOG_INFO_ACTIVITY_GFX] = AdlSingleSensorData {
            supported: 1,
            value: 99,
        };

        let sample = decode_pmlog_sample(&pci, &pmlog);
        assert_eq!(sample.pci_bus_id, "0000:09:00.0");
        assert_eq!(sample.temperature_c, Some(58.0));
        assert_eq!(sample.hotspot_c, Some(74.0));
        assert_eq!(sample.memory_temp_c, Some(66.0));
        assert_eq!(sample.power_w, Some(145.0));
        assert_eq!(sample.fan_rpm, Some(1820));
        assert_eq!(sample.fan_pct, Some(52));
        assert_eq!(sample.core_clock_mhz, Some(2150));
        assert_eq!(sample.mem_clock_mhz, Some(1000));
        assert_eq!(sample.utilization_pct, Some(99));

        assert_eq!(ADL_PMLOG_TEMPERATURE_EDGE, 8);
        assert_eq!(ADL_PMLOG_TEMPERATURE_MEM, 9);
        assert_eq!(ADL_PMLOG_FAN_RPM, 14);
        assert_eq!(ADL_PMLOG_FAN_PERCENTAGE, 15);
        assert_eq!(ADL_PMLOG_INFO_ACTIVITY_GFX, 19);
        assert_eq!(ADL_PMLOG_ASIC_POWER, 23);
        assert_eq!(ADL_PMLOG_TEMPERATURE_HOTSPOT, 27);
        assert_eq!(ADL_PMLOG_TEMPERATURE_GFX, 28);
        assert_eq!(ADL_PMLOG_TEMPERATURE_HOTSPOT_GCD, 50);
        assert_eq!(ADL_PMLOG_BOARD_POWER, 73);

        // Unsupported sensors must yield None (never fabricated 0), and ASIC power is used
        // when board power is unsupported.
        let mut partial = AdlPmLogDataOutput::default();
        partial.sensors[ADL_PMLOG_ASIC_POWER] = AdlSingleSensorData {
            supported: 1,
            value: 118,
        };
        // Implausible glitch values must also yield None.
        partial.sensors[ADL_PMLOG_TEMPERATURE_EDGE] = AdlSingleSensorData {
            supported: 1,
            value: 999,
        };
        partial.sensors[ADL_PMLOG_FAN_PERCENTAGE] = AdlSingleSensorData {
            supported: 1,
            value: 150,
        };
        let p_sample = decode_pmlog_sample(&pci, &partial);
        assert_eq!(p_sample.power_w, Some(118.0));
        assert_eq!(p_sample.temperature_c, None);
        assert_eq!(p_sample.hotspot_c, None);
        assert_eq!(p_sample.memory_temp_c, None);
        assert_eq!(p_sample.fan_pct, None);
        assert_eq!(p_sample.fan_rpm, None);
        assert_eq!(p_sample.core_clock_mhz, None);
        assert_eq!(p_sample.mem_clock_mhz, None);
        assert_eq!(p_sample.utilization_pct, None);

        // RDNA3/4 chiplet temperature & GFX power fallbacks when EDGE / HOTSPOT / BOARD_POWER are absent.
        let mut rdna3 = AdlPmLogDataOutput::default();
        rdna3.sensors[ADL_PMLOG_TEMPERATURE_GFX] = AdlSingleSensorData {
            supported: 1,
            value: 61,
        };
        rdna3.sensors[ADL_PMLOG_TEMPERATURE_HOTSPOT_GCD] = AdlSingleSensorData {
            supported: 1,
            value: 79,
        };
        rdna3.sensors[ADL_PMLOG_GFX_POWER] = AdlSingleSensorData {
            supported: 1,
            value: 132,
        };
        let r3_sample = decode_pmlog_sample(&pci, &rdna3);
        assert_eq!(r3_sample.temperature_c, Some(61.0));
        assert_eq!(r3_sample.hotspot_c, Some(79.0));
        assert_eq!(r3_sample.power_w, Some(132.0));
    }

    #[test]
    fn match_adapter_index_by_pci_bdf_prefers_present_head() {
        let adapters = vec![
            AdlAdapterBdf {
                adapter_index: 0,
                bus: 0x09,
                device: 0x00,
                function: 0,
                present: false,
            },
            AdlAdapterBdf {
                adapter_index: 2,
                bus: 0x09,
                device: 0x00,
                function: 0,
                present: true,
            },
            AdlAdapterBdf {
                adapter_index: 5,
                bus: 0x0c,
                device: 0x00,
                function: 0,
                present: false,
            },
        ];

        let rx6700 = PciBusId::parse("0000:09:00.0").unwrap();
        assert_eq!(match_adapter_index_by_pci(&adapters, &rx6700), Some(2));

        let headless = PciBusId::parse("0c:00.0").unwrap();
        assert_eq!(match_adapter_index_by_pci(&adapters, &headless), Some(5));

        let missing = PciBusId::parse("01:00.0").unwrap();
        assert_eq!(match_adapter_index_by_pci(&adapters, &missing), None);
    }

    #[test]
    fn parse_pnp_and_udid_extracts_vendor_and_device_ids() {
        assert_eq!(
            parse_pnp_vendor_device(r"PCI\VEN_1002&DEV_73DF&SUBSYS_0E361002&REV_C1"),
            Some((0x1002, 0x73df))
        );
        assert_eq!(
            parse_pnp_vendor_device("PCI_ven_1002&dev_7550&subsys_00000000"),
            Some((0x1002, 0x7550))
        );
        assert_eq!(parse_pnp_vendor_device("PCI\\VEN_0000&DEV_73DF"), None);
        assert_eq!(parse_pnp_vendor_device("malformed"), None);
    }
}
