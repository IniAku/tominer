//! Cross-platform NVIDIA Windows NVAPI (`nvapi64.dll`) voltage/P-state OC interface.
//!
//! On Linux/Unix, NVIDIA telemetry and OC use `libnvidia-ml.so.1` ([`crate::nvml`]),
//! and this module provides safe no-op stubs.

use serde::{Deserialize, Serialize};
use tominer_core::types::PciBusId;

/// Captured Windows NVAPI baseline for rollback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvApiBaseline {
    pub pci_bus_id: PciBusId,
    pub vddc_offset_applied: bool,
    pub pstate_offset_applied: bool,
}

/// Errors returned by Windows NVAPI operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum NvApiError {
    #[error("NVAPI is only supported on Windows")]
    UnsupportedPlatform,
    #[error("nvapi64.dll unavailable: {0}")]
    Unavailable(String),
    #[error("NVAPI operation '{op}' failed with status {status}")]
    DriverError { op: &'static str, status: i32 },
    #[error("NVAPI operation '{0}' is not implemented on Windows; NVML controls remain active")]
    UnsupportedOperation(&'static str),
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::{c_int, c_void};
    use libloading::Library;

    type FnQueryInterface = unsafe extern "C" fn(u32) -> *const c_void;
    type FnInitialize = unsafe extern "C" fn() -> c_int;
    type FnUnload = unsafe extern "C" fn() -> c_int;

    pub struct NvApiBackend {
        _lib: Library,
        unload_fn: Option<FnUnload>,
    }

    // SAFETY: NVAPI library handle is thread-safe once initialized.
    unsafe impl Send for NvApiBackend {}
    // SAFETY: Same as `Send`.
    unsafe impl Sync for NvApiBackend {}

    impl NvApiBackend {
        pub fn try_open() -> Result<Option<Self>, NvApiError> {
            let lib = unsafe {
                // SAFETY: Dynamically loading standard NVIDIA Windows NVAPI library.
                Library::new("nvapi64.dll")
            }
            .map_err(|e| NvApiError::Unavailable(e.to_string()))?;

            let query_if: FnQueryInterface = unsafe {
                // SAFETY: `nvapi_QueryInterface` is the documented entry point of `nvapi64.dll`.
                *lib.get::<FnQueryInterface>(b"nvapi_QueryInterface\0")
                    .map_err(|e| NvApiError::Unavailable(e.to_string()))?
            };

            let init_ptr = unsafe {
                // SAFETY: Query ID `0x0150_E828` corresponds to `NvAPI_Initialize`.
                query_if(0x0150_E828)
            };
            if init_ptr.is_null() {
                return Err(NvApiError::Unavailable("NvAPI_Initialize missing".into()));
            }
            let init_fn: FnInitialize = unsafe {
                // SAFETY: Pointer returned by `nvapi_QueryInterface(0x0150_E828)` has `fn() -> i32` ABI.
                std::mem::transmute(init_ptr)
            };
            let rc = unsafe {
                // SAFETY: Initializes NVAPI session.
                init_fn()
            };
            if rc != 0 {
                return Err(NvApiError::DriverError {
                    op: "NvAPI_Initialize",
                    status: rc,
                });
            }

            let unload_ptr = unsafe {
                // SAFETY: Query ID `0xD22B_DD7E` corresponds to `NvAPI_Unload`.
                query_if(0xD22B_DD7E)
            };
            let unload_fn = if unload_ptr.is_null() {
                None
            } else {
                Some(unsafe {
                    // SAFETY: Pointer returned by `nvapi_QueryInterface(0xD22B_DD7E)` has `fn() -> i32` ABI.
                    std::mem::transmute::<*const c_void, FnUnload>(unload_ptr)
                })
            };

            Ok(Some(Self {
                _lib: lib,
                unload_fn,
            }))
        }

        pub fn set_vddc_offset(&self, _pci: &PciBusId, _offset_mv: i32) -> Result<(), NvApiError> {
            Err(NvApiError::UnsupportedOperation(
                "NvAPI_GPU_SetVoltageDomainsStatus",
            ))
        }

        pub fn set_pstate_offsets(
            &self,
            _pci: &PciBusId,
            _core_mhz: Option<i32>,
            _mem_mhz: Option<i32>,
        ) -> Result<(), NvApiError> {
            Err(NvApiError::UnsupportedOperation("NvAPI_GPU_SetPstates20"))
        }

        pub fn rollback(&self, _baseline: &NvApiBaseline) -> Result<(), NvApiError> {
            Ok(())
        }
    }

    impl Drop for NvApiBackend {
        fn drop(&mut self) {
            if let Some(unload) = self.unload_fn {
                let _ = unsafe {
                    // SAFETY: Paired with `NvAPI_Initialize` before `_lib` is unloaded.
                    unload()
                };
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;

    /// Safe non-Windows no-op stub for NVIDIA NVAPI.
    #[derive(Debug, Default)]
    pub struct NvApiBackend;

    impl NvApiBackend {
        pub fn try_open() -> Result<Option<Self>, NvApiError> {
            Ok(None)
        }

        pub fn set_vddc_offset(&self, _pci: &PciBusId, _offset_mv: i32) -> Result<(), NvApiError> {
            Err(NvApiError::UnsupportedPlatform)
        }

        pub fn set_pstate_offsets(
            &self,
            _pci: &PciBusId,
            _core_mhz: Option<i32>,
            _mem_mhz: Option<i32>,
        ) -> Result<(), NvApiError> {
            Err(NvApiError::UnsupportedPlatform)
        }

        pub fn rollback(&self, _baseline: &NvApiBaseline) -> Result<(), NvApiError> {
            Ok(())
        }
    }
}

pub use imp::NvApiBackend;
