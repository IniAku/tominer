//! Narrow versioned `extern "C"` ABI seam (`PRL_HAL_ABI_V1`) for optional Zig HAL (`libtominer_hal.a`).
//!
//! Layout and symbol signatures match `crates/tominer-hal/include/prl_hal_abi.h` verbatim.

use std::ffi::c_char;

use crate::device::PciBdf;
use crate::error::HalError;

/// Canonical HAL C-ABI version (`PRL_HAL_ABI_V1 = 1`).
pub const PRL_HAL_ABI_V1: u32 = 1;

/// C-ABI status codes returned across the `PRL_HAL_ABI_V1` boundary.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrlStatus {
    Ok = 0,
    ErrDriverMissing = 1,
    ErrInvalidArg = 2,
    ErrBundleVerify = 3,
    ErrDeviceLost = 4,
    ErrOom = 5,
    ErrUnsupportedArch = 6,
    ErrInternal = 7,
}

impl PrlStatus {
    /// Converts a `PrlStatus` into a `Result<(), HalError>`.
    pub fn into_result(self, context: &str) -> Result<(), HalError> {
        match self {
            Self::Ok => Ok(()),
            Self::ErrDriverMissing => Err(HalError::DriverMissing(context.to_string())),
            Self::ErrInvalidArg => Err(HalError::InvalidArg(context.to_string())),
            Self::ErrBundleVerify => Err(HalError::BundleCorrupt(context.to_string())),
            Self::ErrDeviceLost => Err(HalError::DeviceLost(context.to_string())),
            Self::ErrOom => Err(HalError::Oom(context.to_string())),
            Self::ErrUnsupportedArch => Err(HalError::UnsupportedArch(context.to_string())),
            Self::ErrInternal => Err(HalError::Internal(context.to_string())),
        }
    }

    /// Decodes a raw `u32` status returned across the `extern "C"` boundary into `Result<(), HalError>`.
    pub fn from_raw_result(raw: u32, context: &str) -> Result<(), HalError> {
        match Self::try_from(raw) {
            Ok(status) => status.into_result(context),
            Err(_) => Err(HalError::Internal(format!(
                "{context}: unknown PRL_HAL_ABI_V1 status code {raw}"
            ))),
        }
    }
}

impl TryFrom<u32> for PrlStatus {
    type Error = HalError;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        match raw {
            0 => Ok(Self::Ok),
            1 => Ok(Self::ErrDriverMissing),
            2 => Ok(Self::ErrInvalidArg),
            3 => Ok(Self::ErrBundleVerify),
            4 => Ok(Self::ErrDeviceLost),
            5 => Ok(Self::ErrOom),
            6 => Ok(Self::ErrUnsupportedArch),
            7 => Ok(Self::ErrInternal),
            other => Err(HalError::Internal(format!(
                "unknown PRL_HAL_ABI_V1 status code {other}"
            ))),
        }
    }
}

/// C-ABI PCI Bus-Device-Function descriptor (`prl_pci_bdf_t`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrlPciBdf {
    pub domain: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

impl From<PciBdf> for PrlPciBdf {
    fn from(bdf: PciBdf) -> Self {
        Self {
            domain: bdf.domain,
            bus: bdf.bus,
            device: bdf.device,
            function: bdf.function,
        }
    }
}

impl From<PrlPciBdf> for PciBdf {
    fn from(bdf: PrlPciBdf) -> Self {
        Self {
            domain: bdf.domain,
            bus: bdf.bus,
            device: bdf.device,
            function: bdf.function,
        }
    }
}

/// C-ABI device descriptor (`prl_device_desc_t`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrlDeviceDesc {
    pub vendor: u32,
    pub arch_code: u32,
    pub compute_units: u32,
    pub l2_cache_bytes: u32,
    pub total_vram_bytes: u64,
    pub bdf: PrlPciBdf,
    pub name: [c_char; 128],
    pub uuid: [c_char; 64],
}

/// C-ABI execution graph specification (`prl_graph_spec_t`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrlGraphSpec {
    pub module_handle: u64,
    pub jobprep_module_handle: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u32,
    pub flags: u32,
}

/// C-ABI per-slice launch arguments (`prl_slice_args_t`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrlSliceArgs {
    pub job_generation: u64,
    pub nonce_offset: u64,
    pub slice_rows: u32,
    pub flags: u32,
}

/// Opaque HAL context handle (`prl_hal_ctx_t`).
#[repr(C)]
pub struct PrlHalCtx {
    _private: [u8; 0],
}

/// Opaque HAL device handle (`prl_hal_dev_t`).
#[repr(C)]
pub struct PrlHalDev {
    _private: [u8; 0],
}

/// Opaque HAL graph handle (`prl_hal_graph_t`).
#[repr(C)]
pub struct PrlHalGraph {
    _private: [u8; 0],
}

/// Fail-fast ABI version guard verified before invoking any C-ABI function.
pub fn verify_abi_version(reported: u32) -> Result<(), HalError> {
    if reported == PRL_HAL_ABI_V1 {
        Ok(())
    } else {
        Err(HalError::Internal(format!(
            "PRL_HAL_ABI_V1 mismatch: expected {PRL_HAL_ABI_V1}, got {reported}"
        )))
    }
}

#[cfg(feature = "zig-hal")]
pub mod zig_extern {
    //! External `PRL_HAL_ABI_V1` symbols provided by optional `libtominer_hal.a`.

    use super::*;

    extern "C" {
        pub fn prl_hal_abi_version() -> u32;
        pub fn prl_hal_init(flags: u32, out_ctx: *mut *mut PrlHalCtx) -> u32;
        pub fn prl_hal_enumerate(
            ctx: *mut PrlHalCtx,
            buf: *mut PrlDeviceDesc,
            cap: u32,
            out_len: *mut u32,
        ) -> u32;
        pub fn prl_hal_shutdown(ctx: *mut PrlHalCtx);

        pub fn prl_hal_device_open(
            ctx: *mut PrlHalCtx,
            bdf: *const PrlPciBdf,
            out_dev: *mut *mut PrlHalDev,
        ) -> u32;
        pub fn prl_hal_module_load(
            dev: *mut PrlHalDev,
            code_obj: *const u8,
            len: usize,
            kind: u32,
            out_mod: *mut u64,
        ) -> u32;
        pub fn prl_hal_l2_persist(
            dev: *mut PrlHalDev,
            stream: u64,
            ptr: u64,
            bytes: usize,
            hit_ratio: f32,
        ) -> u32;

        pub fn prl_hal_graph_create(
            dev: *mut PrlHalDev,
            spec: *const PrlGraphSpec,
            out_graph: *mut *mut PrlHalGraph,
        ) -> u32;
        pub fn prl_hal_graph_launch(
            graph: *mut PrlHalGraph,
            stream: u64,
            args: *const PrlSliceArgs,
        ) -> u32;
        pub fn prl_hal_event_wait(
            dev: *mut PrlHalDev,
            event: u64,
            cancel_epoch_ptr: *const u32,
            expected_epoch: u32,
            mode: u32,
            out_wait_ns: *mut u64,
        ) -> u32;

        pub fn prl_hal_vram_quarantine(
            dev: *mut PrlHalDev,
            margin_mib: u32,
            out_failed_mib: *mut u32,
            out_tested_mib: *mut u32,
        ) -> u32;
    }

    /// Checks the linked `libtominer_hal.a` ABI version against `PRL_HAL_ABI_V1`.
    pub fn check_linked_zig_abi() -> Result<(), HalError> {
        // SAFETY: `prl_hal_abi_version` is a pure version-query function with no pointer
        // parameters or side effects, defined by the `PRL_HAL_ABI_V1` C-ABI contract.
        let version = unsafe { prl_hal_abi_version() };
        verify_abi_version(version)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_guard_accepts_v1_and_rejects_mismatch() {
        assert!(verify_abi_version(PRL_HAL_ABI_V1).is_ok());
        assert!(verify_abi_version(0).is_err());
        assert!(verify_abi_version(2).is_err());
    }

    #[test]
    fn c_abi_struct_layouts_match_header_expectations() {
        assert_eq!(std::mem::size_of::<PrlPciBdf>(), 6);
        assert_eq!(std::mem::size_of::<PrlSliceArgs>(), 24);
        assert_eq!(std::mem::size_of::<PrlGraphSpec>(), 40);
        assert_eq!(PrlStatus::Ok as u32, 0);
        assert_eq!(PrlStatus::ErrDeviceLost as u32, 4);
    }

    #[test]
    fn prl_status_try_from_u32_decodes_known_and_rejects_unknown() {
        for raw in 0u32..=7 {
            let status = PrlStatus::try_from(raw).expect("known status code");
            assert_eq!(status as u32, raw);
        }
        assert!(PrlStatus::from_raw_result(0, "ok").is_ok());
        assert!(matches!(
            PrlStatus::from_raw_result(5, "oom"),
            Err(HalError::Oom(_))
        ));
        assert!(matches!(
            PrlStatus::try_from(8),
            Err(HalError::Internal(_))
        ));
        assert!(matches!(
            PrlStatus::from_raw_result(u32::MAX, "corrupt"),
            Err(HalError::Internal(_))
        ));
    }
}
