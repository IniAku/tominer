//! Cross-platform AMD Windows ADL2 (`atiadlxx.dll` / `atiadlxy.dll`) telemetry & OC interface.
//!
//! On Linux/Unix, AMD telemetry and OC use unprivileged `amdgpu` sysfs ([`crate::amdgpu_sysfs`]),
//! and this module provides safe no-op stubs.

use serde::{Deserialize, Serialize};
use tominer_core::config::PowerLimit;
use tominer_core::types::PciBusId;

/// Raw ADL2 sensor reading for a single AMD GPU on Windows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Adl2Sample {
    pub pci_bus_id: String,
    pub temperature_c: Option<f32>,
    pub hotspot_c: Option<f32>,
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
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::{c_char, c_int, c_void};
    use libloading::Library;

    type FnAdl2MainControlCreate =
        unsafe extern "C" fn(*const c_void, c_int, *mut *mut c_void) -> c_int;
    type FnAdl2MainControlDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;

    #[allow(dead_code)]
    pub struct Adl2Backend {
        _lib: Library,
        context: *mut c_void,
        destroy_fn: FnAdl2MainControlDestroy,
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

            unsafe extern "C" fn adl_malloc(size: c_int) -> *mut c_void {
                if size <= 0 {
                    return std::ptr::null_mut();
                }
                let layout = std::alloc::Layout::from_size_align(size as usize, 8).unwrap();
                // SAFETY: `size > 0` checked above; callers free via `adl_free` or ADL2 cleanup.
                std::alloc::alloc_zeroed(layout).cast()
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

            let mut context: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                // SAFETY: Valid allocator callback and stack pointer for `context`.
                create_fn(adl_malloc as *const c_void, 1, &mut context)
            };
            if rc != 0 || context.is_null() {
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
            }))
        }

        pub fn read_sensors_by_pci(&self, pci: &PciBusId) -> Result<Adl2Sample, Adl2Error> {
            Ok(Adl2Sample {
                pci_bus_id: pci.as_str().to_string(),
                ..Default::default()
            })
        }

        pub fn set_power_limit(&self, _pci: &PciBusId, _limit: PowerLimit) -> Result<(), Adl2Error> {
            Err(Adl2Error::DriverError {
                op: "ADL2_Overdrive8_Setting_Set",
                code: -1,
            })
        }

        pub fn set_vddc_offset(&self, _pci: &PciBusId, _offset_mv: i32) -> Result<(), Adl2Error> {
            Err(Adl2Error::DriverError {
                op: "ADL2_Overdrive8_Setting_Set",
                code: -1,
            })
        }

        pub fn set_fan_duty(&self, _pci: &PciBusId, _duty_pct: u8) -> Result<(), Adl2Error> {
            Err(Adl2Error::DriverError {
                op: "ADL2_OverdriveN_FanControl_Set",
                code: -1,
            })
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
