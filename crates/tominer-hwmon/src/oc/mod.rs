//! Opt-in OC specification, PCI/UUID identity pinning, `OcBackend` trait, and in-process backend.

pub mod helper_ipc;
pub mod presets;
pub mod rollback;
pub mod tuner;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use tominer_core::config::PowerLimit;
use tominer_core::types::{DeviceVendor, PciBusId};

use crate::adl2::Adl2Backend;
use crate::amdgpu_sysfs::{
    discover_amd_devices, discover_amd_devices_at, AmdOcRequest, AmdSysfsDevice, AmdSysfsError,
    RealSysfsIo,
};
use crate::nvapi::NvApiBackend;
use crate::nvml::{NvmlBackend, NvmlError};
use crate::nvml_memlock::MemLockClockSnapshot;
use crate::oc::rollback::GpuBaselineSnapshot;

/// Validated per-GPU OC specification.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuOcSpec {
    pub core_offset_mhz: Option<i32>,
    pub lcore_mhz: Option<u32>,
    pub mem_offset_mhz: Option<i32>,
    pub lmem_mhz: Option<u32>,
    pub vddc_offset_mv: Option<i32>,
    pub power_limit: Option<PowerLimit>,
    pub fan_pct: Option<u8>,
    pub fan_target_c: Option<u8>,
}

impl GpuOcSpec {
    /// Enforces all documented OC parameter bounds before any hardware write.
    pub fn validate(&self) -> Result<(), OcError> {
        if let Some(v) = self.core_offset_mhz {
            if !(-4000..=4000).contains(&v) {
                return Err(OcError::Validation(format!(
                    "core_offset_mhz {v} out of range (-4000..=4000)"
                )));
            }
        }
        if let Some(v) = self.lcore_mhz {
            if v > 20_000 {
                return Err(OcError::Validation(format!(
                    "lcore_mhz {v} out of range (0..=20000)"
                )));
            }
        }
        if let Some(v) = self.mem_offset_mhz {
            if !(-30_000..=30_000).contains(&v) {
                return Err(OcError::Validation(format!(
                    "mem_offset_mhz {v} out of range (-30000..=30000)"
                )));
            }
        }
        if let Some(v) = self.lmem_mhz {
            if v > 30_000 {
                return Err(OcError::Validation(format!(
                    "lmem_mhz {v} out of range (0..=30000)"
                )));
            }
        }
        if let Some(v) = self.vddc_offset_mv {
            if !(-500..=0).contains(&v) {
                return Err(OcError::Validation(format!(
                    "vddc_offset_mv {v} out of range (-500..=0)"
                )));
            }
        }
        if let Some(pwr) = self.power_limit {
            match pwr {
                PowerLimit::Watts(w) if !(1..=1000).contains(&w) => {
                    return Err(OcError::Validation(format!(
                        "power_limit {w}W out of range (1..=1000)"
                    )));
                }
                PowerLimit::Percent(pct) if !(30..=150).contains(&pct) => {
                    return Err(OcError::Validation(format!(
                        "power_limit {pct}% out of range (30..=150)"
                    )));
                }
                _ => {}
            }
        }
        if let Some(v) = self.fan_pct {
            if v > 100 {
                return Err(OcError::Validation(format!(
                    "fan_pct {v}% out of range (0..=100)"
                )));
            }
        }
        if let Some(v) = self.fan_target_c {
            if v > 120 {
                return Err(OcError::Validation(format!(
                    "fan_target_c {v}°C out of range (0..=120)"
                )));
            }
        }
        Ok(())
    }

    /// Returns `true` if core offset or locked core clock is requested.
    pub fn has_core_oc(&self) -> bool {
        self.core_offset_mhz.is_some_and(|v| v != 0) || self.lcore_mhz.is_some()
    }

    /// Returns `true` if any non-fan hardware OC mutation is requested.
    pub fn has_hardware_oc(&self) -> bool {
        self.core_offset_mhz.is_some()
            || self.lcore_mhz.is_some()
            || self.mem_offset_mhz.is_some()
            || self.lmem_mhz.is_some()
            || self.vddc_offset_mv.is_some()
            || self.power_limit.is_some()
    }

    /// Returns a copy with core clock fields stripped (for `--gpu-core-delay` initial phase).
    pub fn without_core_oc(&self) -> Self {
        let mut copy = self.clone();
        copy.core_offset_mhz = None;
        copy.lcore_mhz = None;
        copy
    }

    /// Returns a spec containing only the deferred core clock fields.
    pub fn core_only_patch(&self) -> Self {
        Self {
            core_offset_mhz: self.core_offset_mhz,
            lcore_mhz: self.lcore_mhz,
            ..Default::default()
        }
    }
}

/// Hardware identity pin verified prior to every OC mutation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevicePin {
    pub pci_bus_id: PciBusId,
    pub uuid: Option<String>,
}

/// Outcome status of an OC application attempt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OcApplyStatus {
    Applied,
    SkippedUnprivileged,
    SkippedUnsupported,
    #[default]
    NoOp,
}

/// Detailed result returned by [`OcBackend::apply_oc`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcApplyResult {
    pub status: OcApplyStatus,
    pub actual_mem_mhz: Option<u32>,
    pub applied_lock_mhz: Option<u32>,
    pub clock_snapshot: Option<MemLockClockSnapshot>,
    pub warnings: Vec<String>,
}

/// Errors produced during OC validation, identity pinning, or backend execution.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OcError {
    #[error("PCI/UUID identity changed; refusing OC mutation (expected pci={expected_pci} uuid={expected_uuid:?}, actual pci={actual_pci} uuid={actual_uuid:?})")]
    IdentityMismatch {
        expected_pci: String,
        actual_pci: String,
        expected_uuid: Option<String>,
        actual_uuid: Option<String>,
    },

    #[error("invalid OC parameter: {0}")]
    Validation(String),

    #[error("OC permission denied: {0}")]
    PermissionDenied(String),

    #[error("OC I/O error: {0}")]
    Io(String),

    #[error("OC backend error: {0}")]
    Backend(String),

    #[error("OC device not found: {0}")]
    DeviceNotFound(String),
}

/// Abstract privileged OC backend (in-process driver writes, `tominer-oc-helper` IPC, or mock).
pub trait OcBackend: Send + Sync {
    fn query_device_pin(&self, pci: &PciBusId) -> Result<DevicePin, OcError>;

    fn capture_baseline(&self, pin: &DevicePin) -> Result<GpuBaselineSnapshot, OcError>;

    fn apply_oc(
        &self,
        pin: &DevicePin,
        baseline: &GpuBaselineSnapshot,
        spec: &GpuOcSpec,
    ) -> Result<OcApplyResult, OcError>;

    fn set_fan_duty(&self, pin: &DevicePin, duty_pct: u8) -> Result<(), OcError>;

    fn rollback_device(&self, baseline: &GpuBaselineSnapshot) -> Result<(), OcError>;

    fn check_external_drift(&self, _pin: &DevicePin) -> Result<bool, OcError> {
        Ok(false)
    }
}

/// Configuration for [`InProcessOcBackend`].
#[derive(Debug, Clone, Default)]
pub struct InProcessOcConfig {
    pub no_internal_nvml: bool,
    pub drm_sysfs_root: Option<PathBuf>,
}

/// Enforces the Linux NVIDIA `405 MHz` memory clock policy (`B11`): downgrades `810 MHz` to
/// `405 MHz` with a warning unless `force_mclock_810` is set.
pub fn sanitize_linux_nvidia_mem_clock(
    requested_mhz: u32,
    force_mclock_810: bool,
) -> (u32, Option<String>) {
    #[cfg(target_os = "linux")]
    if requested_mhz == 810 && !force_mclock_810 {
        let msg = "Linux NVIDIA RTX 810 MHz memory clock lock hurts core boost; downgrading to 405 MHz (pass --force-mclock-810 to override)".to_string();
        tracing::warn!("{msg}");
        return (405, Some(msg));
    }
    #[cfg(not(target_os = "linux"))]
    let _ = force_mclock_810;
    (requested_mhz, None)
}

/// Opt-in in-process OC backend using `amdgpu` sysfs, NVML, ADL2, and NVAPI.
///
/// Insufficient privileges (`EACCES`, `NVML_ERROR_NO_PERMISSION`) degrade gracefully to
/// [`OcApplyStatus::SkippedUnprivileged`] without crashing mining.
pub struct InProcessOcBackend {
    cfg: InProcessOcConfig,
    force_mclock_810: bool,
    amd_devices: HashMap<PciBusId, AmdSysfsDevice>,
    nvml: Option<NvmlBackend>,
    adl2: Option<Adl2Backend>,
    nvapi: Option<NvApiBackend>,
}

impl InProcessOcBackend {
    pub fn open(cfg: InProcessOcConfig) -> Self {
        Self::open_with_options(cfg, false)
    }

    /// Opens [`InProcessOcBackend`] with explicit `force_mclock_810` policy flag.
    pub fn open_with_options(cfg: InProcessOcConfig, force_mclock_810: bool) -> Self {
        let amd_list = match &cfg.drm_sysfs_root {
            Some(root) => discover_amd_devices_at(root),
            None => discover_amd_devices(),
        };
        let mut amd_devices = HashMap::new();
        for d in amd_list {
            amd_devices.insert(d.pci_bus_id.clone(), d);
        }
        let nvml = NvmlBackend::try_open();
        let adl2 = Adl2Backend::try_open().ok().flatten();
        let nvapi = NvApiBackend::try_open().ok().flatten();
        Self {
            cfg,
            force_mclock_810,
            amd_devices,
            nvml,
            adl2,
            nvapi,
        }
    }

    /// Updates `force_mclock_810` policy dynamically.
    pub fn set_force_mclock_810(&mut self, force: bool) {
        self.force_mclock_810 = force;
    }
}

impl OcBackend for InProcessOcBackend {
    fn query_device_pin(&self, pci: &PciBusId) -> Result<DevicePin, OcError> {
        if let Some(amd) = self.amd_devices.get(pci) {
            return Ok(DevicePin {
                pci_bus_id: amd.pci_bus_id.clone(),
                uuid: amd.unique_id.clone(),
            });
        }
        if let Some(ref nvml) = self.nvml {
            if let Ok(uuid) = nvml.query_uuid_by_pci(pci) {
                return Ok(DevicePin {
                    pci_bus_id: pci.clone(),
                    uuid,
                });
            }
        }
        Err(OcError::DeviceNotFound(pci.to_string()))
    }

    fn capture_baseline(&self, pin: &DevicePin) -> Result<GpuBaselineSnapshot, OcError> {
        if let Some(amd) = self.amd_devices.get(&pin.pci_bus_id) {
            let amd_base = amd.capture_baseline(&RealSysfsIo);
            return Ok(GpuBaselineSnapshot {
                pin: pin.clone(),
                vendor: DeviceVendor::Amd,
                amd: Some(amd_base),
                nvml: None,
                adl2: None,
                nvapi: None,
            });
        }
        if let Some(ref nvml) = self.nvml {
            let nvml_base = nvml
                .capture_baseline(&pin.pci_bus_id)
                .map_err(|e| OcError::Backend(e.to_string()))?;
            return Ok(GpuBaselineSnapshot {
                pin: pin.clone(),
                vendor: DeviceVendor::Nvidia,
                amd: None,
                nvml: Some(nvml_base),
                adl2: None,
                nvapi: None,
            });
        }
        Err(OcError::DeviceNotFound(pin.pci_bus_id.to_string()))
    }

    fn apply_oc(
        &self,
        pin: &DevicePin,
        baseline: &GpuBaselineSnapshot,
        spec: &GpuOcSpec,
    ) -> Result<OcApplyResult, OcError> {
        if let Some(amd) = self.amd_devices.get(&pin.pci_bus_id) {
            let mut warnings = Vec::new();
            if spec.core_offset_mhz.is_some_and(|v| v != 0) {
                warnings.push("AMD sysfs ignores flat --gpu-core offset; use --gpu-lcore".into());
                tracing::warn!(
                    "AMD device {}: flat --gpu-core ignored (use --gpu-lcore)",
                    pin.pci_bus_id
                );
            }
            if spec.mem_offset_mhz.is_some_and(|v| v != 0) {
                warnings.push("AMD sysfs ignores --gpu-mem offset; use --gpu-lmem".into());
                tracing::warn!(
                    "AMD device {}: --gpu-mem ignored (use --gpu-lmem)",
                    pin.pci_bus_id
                );
            }
            let req = AmdOcRequest {
                lcore_mhz: spec.lcore_mhz,
                lmem_mhz: spec.lmem_mhz,
                vddc_offset_mv: spec.vddc_offset_mv,
                power_limit: spec.power_limit,
                fan_pct: spec.fan_pct,
            };
            let amd_base = baseline
                .amd
                .clone()
                .unwrap_or_else(|| amd.capture_baseline(&RealSysfsIo));
            return match amd.apply_oc_transaction(&RealSysfsIo, &amd_base, &req) {
                Ok(out) => {
                    warnings.extend(out.warnings);
                    let sample = amd.read_sensors();
                    Ok(OcApplyResult {
                        status: if out.applied_od
                            || out.applied_power_uw.is_some()
                            || out.applied_fan_pct.is_some()
                        {
                            OcApplyStatus::Applied
                        } else {
                            OcApplyStatus::NoOp
                        },
                        actual_mem_mhz: sample.mem_clock_mhz,
                        applied_lock_mhz: spec.lmem_mhz,
                        clock_snapshot: Some(MemLockClockSnapshot {
                            actual_mem_mhz: sample.mem_clock_mhz.unwrap_or(0),
                            requested_lock_mhz: spec.lmem_mhz,
                            applied_lock_mhz: if out.applied_od { spec.lmem_mhz } else { None },
                            actual_core_mhz: sample.core_clock_mhz.unwrap_or(0),
                        }),
                        warnings,
                    })
                }
                Err(AmdSysfsError::PermissionDenied { .. }) => Ok(OcApplyResult {
                    status: OcApplyStatus::SkippedUnprivileged,
                    warnings,
                    ..Default::default()
                }),
                Err(e) => Err(OcError::Backend(e.to_string())),
            };
        }

        if let Some(ref nvml) = self.nvml {
            let mut result = OcApplyResult {
                status: OcApplyStatus::Applied,
                ..Default::default()
            };
            if let Some(pwr) = spec.power_limit {
                match nvml.set_power_limit(&pin.pci_bus_id, pwr) {
                    Ok(_) => {}
                    Err(NvmlError::NoPermission) => {
                        return Ok(OcApplyResult {
                            status: OcApplyStatus::SkippedUnprivileged,
                            ..Default::default()
                        });
                    }
                    Err(e) => return Err(OcError::Backend(e.to_string())),
                }
            }
            if let Some(lcore) = spec.lcore_mhz {
                match nvml.set_gpu_locked_clocks(&pin.pci_bus_id, lcore) {
                    Ok(()) => {}
                    Err(NvmlError::NoPermission) => {
                        return Ok(OcApplyResult {
                            status: OcApplyStatus::SkippedUnprivileged,
                            ..Default::default()
                        });
                    }
                    Err(e) => return Err(OcError::Backend(e.to_string())),
                }
            }
            if let Some(off) = spec.core_offset_mhz.filter(|&v| v != 0) {
                match nvml.set_core_offset(&pin.pci_bus_id, off) {
                    Ok(()) => {}
                    Err(NvmlError::NoPermission) => {
                        return Ok(OcApplyResult {
                            status: OcApplyStatus::SkippedUnprivileged,
                            ..Default::default()
                        });
                    }
                    Err(NvmlError::NotSupported) => {
                        if let Some(ref nvapi) = self.nvapi {
                            if let Err(err) =
                                nvapi.set_pstate_offsets(&pin.pci_bus_id, Some(off), None)
                            {
                                result.warnings.push(err.to_string());
                            }
                        } else {
                            result
                                .warnings
                                .push("nvmlDeviceSetGpcClkVfOffset unsupported".into());
                        }
                    }
                    Err(e) => return Err(OcError::Backend(e.to_string())),
                }
            }
            if let Some(off) = spec.mem_offset_mhz.filter(|&v| v != 0) {
                match nvml.set_mem_offset(&pin.pci_bus_id, off) {
                    Ok(()) => {}
                    Err(NvmlError::NoPermission) => {
                        return Ok(OcApplyResult {
                            status: OcApplyStatus::SkippedUnprivileged,
                            ..Default::default()
                        });
                    }
                    Err(NvmlError::NotSupported) => {
                        if let Some(ref nvapi) = self.nvapi {
                            if let Err(err) =
                                nvapi.set_pstate_offsets(&pin.pci_bus_id, None, Some(off))
                            {
                                result.warnings.push(err.to_string());
                            }
                        } else {
                            result
                                .warnings
                                .push("nvmlDeviceSetMemClkVfOffset unsupported".into());
                        }
                    }
                    Err(e) => return Err(OcError::Backend(e.to_string())),
                }
            }
            if let Some(vddc) = spec.vddc_offset_mv.filter(|&v| v != 0) {
                if let Some(ref nvapi) = self.nvapi {
                    if let Err(err) = nvapi.set_vddc_offset(&pin.pci_bus_id, vddc) {
                        result.warnings.push(err.to_string());
                    }
                } else {
                    result.warnings.push(
                        "NVIDIA Linux NVML does not expose --gpu-vddc-offset on this SKU; skipping"
                            .into(),
                    );
                }
            }
            if let Some(raw_lmem) = spec.lmem_mhz {
                let (lmem, warn_msg) =
                    sanitize_linux_nvidia_mem_clock(raw_lmem, self.force_mclock_810);
                if let Some(msg) = warn_msg {
                    result.warnings.push(msg);
                }
                match nvml.set_memory_locked_clocks_public(&pin.pci_bus_id, lmem) {
                    Ok(obs) => {
                        result.actual_mem_mhz = Some(obs);
                        result.applied_lock_mhz = Some(lmem);
                    }
                    Err(NvmlError::NoPermission) => {
                        return Ok(OcApplyResult {
                            status: OcApplyStatus::SkippedUnprivileged,
                            ..Default::default()
                        });
                    }
                    Err(e) => {
                        if (lmem == 405 || lmem == 810) && !self.cfg.no_internal_nvml {
                            result.warnings.push(format!(
                                "public NVML memlock rejected ({e}); requires guarded nvmlInternalGetExportTable fallback"
                            ));
                        } else {
                            return Err(OcError::Backend(e.to_string()));
                        }
                    }
                }
            }
            if let Some(fan) = spec.fan_pct {
                if let Err(err) = nvml.set_fan_duty(&pin.pci_bus_id, fan) {
                    result
                        .warnings
                        .push(format!("NVIDIA NVML fan duty write failed: {err}"));
                }
            }
            return Ok(result);
        }

        if let Some(ref adl2) = self.adl2 {
            return Ok(apply_adl2_with_warnings(adl2, &pin.pci_bus_id, spec));
        }

        Err(OcError::DeviceNotFound(pin.pci_bus_id.to_string()))
    }

    fn set_fan_duty(&self, pin: &DevicePin, duty_pct: u8) -> Result<(), OcError> {
        if let Some(amd) = self.amd_devices.get(&pin.pci_bus_id) {
            return amd.set_fan_duty_with(&RealSysfsIo, duty_pct).map_err(|e| match e {
                AmdSysfsError::PermissionDenied { detail, .. } => OcError::PermissionDenied(detail),
                other => OcError::Backend(other.to_string()),
            });
        }
        if let Some(ref nvml) = self.nvml {
            return nvml.set_fan_duty(&pin.pci_bus_id, duty_pct).map_err(|e| match e {
                NvmlError::NoPermission => OcError::PermissionDenied(e.to_string()),
                other => OcError::Backend(other.to_string()),
            });
        }
        if let Some(ref adl2) = self.adl2 {
            return adl2
                .set_fan_duty(&pin.pci_bus_id, duty_pct)
                .map_err(|e| OcError::Backend(e.to_string()));
        }
        Err(OcError::DeviceNotFound(pin.pci_bus_id.to_string()))
    }

    fn rollback_device(&self, baseline: &GpuBaselineSnapshot) -> Result<(), OcError> {
        if let Some(ref amd_base) = baseline.amd {
            if let Some(amd) = self.amd_devices.get(&baseline.pin.pci_bus_id) {
                amd.rollback_transaction(&RealSysfsIo, amd_base)
                    .map_err(|e| OcError::Backend(e.to_string()))?;
            }
        }
        if let Some(ref nvml_base) = baseline.nvml {
            if let Some(ref nvml) = self.nvml {
                nvml.rollback_baseline(nvml_base)
                    .map_err(|e| OcError::Backend(e.to_string()))?;
            }
        }
        if let Some(ref adl2_base) = baseline.adl2 {
            if let Some(ref adl2) = self.adl2 {
                let _ = adl2.rollback(adl2_base);
            }
        }
        if let Some(ref nvapi_base) = baseline.nvapi {
            if let Some(ref nvapi) = self.nvapi {
                let _ = nvapi.rollback(nvapi_base);
            }
        }
        Ok(())
    }
}

/// Evaluates Windows AMD ADL2 OC requests honestly: ADL2 telemetry is supported, while OC
/// writes currently return `UnsupportedOperation` warnings instead of silently claiming `Applied`.
fn apply_adl2_with_warnings(
    adl2: &Adl2Backend,
    pci: &PciBusId,
    spec: &GpuOcSpec,
) -> OcApplyResult {
    let mut warnings = Vec::new();
    if let Some(pwr) = spec.power_limit {
        if let Err(err) = adl2.set_power_limit(pci, pwr) {
            warnings.push(err.to_string());
        }
    }
    if let Some(vddc) = spec.vddc_offset_mv.filter(|&v| v != 0) {
        if let Err(err) = adl2.set_vddc_offset(pci, vddc) {
            warnings.push(err.to_string());
        }
    }
    if spec.lcore_mhz.is_some() {
        warnings.push(
            "Windows AMD ADL2 --gpu-lcore OC write is unsupported (telemetry only; use Adrenalin or Linux amdgpu sysfs)"
                .into(),
        );
    }
    if spec.lmem_mhz.is_some() {
        warnings.push(
            "Windows AMD ADL2 --gpu-lmem OC write is unsupported (telemetry only; use Adrenalin or Linux amdgpu sysfs)"
                .into(),
        );
    }
    if spec.core_offset_mhz.is_some_and(|v| v != 0) {
        warnings.push(
            "Windows AMD ADL2 --gpu-core offset write is unsupported (telemetry only)".into(),
        );
    }
    if spec.mem_offset_mhz.is_some_and(|v| v != 0) {
        warnings.push(
            "Windows AMD ADL2 --gpu-mem offset write is unsupported (telemetry only)".into(),
        );
    }
    if let Some(fan) = spec.fan_pct {
        if let Err(err) = adl2.set_fan_duty(pci, fan) {
            warnings.push(err.to_string());
        }
    }
    OcApplyResult {
        status: OcApplyStatus::SkippedUnprivileged,
        warnings,
        ..Default::default()
    }
}

/// Deterministic in-memory mock [`OcBackend`] for unit and integration testing.
#[derive(Debug, Default)]
pub struct MockOcBackend {
    pub pins: Mutex<HashMap<PciBusId, DevicePin>>,
    pub applied: Mutex<Vec<(PciBusId, GpuOcSpec)>>,
    pub rolled_back: Mutex<Vec<PciBusId>>,
    pub fan_updates: Mutex<Vec<(PciBusId, u8)>>,
    pub simulate_unprivileged: bool,
    pub simulate_apply_error: Option<String>,
}

impl MockOcBackend {
    pub fn with_devices(devices: impl IntoIterator<Item = DevicePin>) -> Self {
        let mut map = HashMap::new();
        for d in devices {
            map.insert(d.pci_bus_id.clone(), d);
        }
        Self {
            pins: Mutex::new(map),
            ..Default::default()
        }
    }
}

impl OcBackend for MockOcBackend {
    fn query_device_pin(&self, pci: &PciBusId) -> Result<DevicePin, OcError> {
        self.pins
            .lock()
            .unwrap()
            .get(pci)
            .cloned()
            .ok_or_else(|| OcError::DeviceNotFound(pci.to_string()))
    }

    fn capture_baseline(&self, pin: &DevicePin) -> Result<GpuBaselineSnapshot, OcError> {
        Ok(GpuBaselineSnapshot {
            pin: pin.clone(),
            vendor: DeviceVendor::Amd,
            amd: None,
            nvml: None,
            adl2: None,
            nvapi: None,
        })
    }

    fn apply_oc(
        &self,
        pin: &DevicePin,
        _baseline: &GpuBaselineSnapshot,
        spec: &GpuOcSpec,
    ) -> Result<OcApplyResult, OcError> {
        if self.simulate_unprivileged {
            return Ok(OcApplyResult {
                status: OcApplyStatus::SkippedUnprivileged,
                ..Default::default()
            });
        }
        if let Some(ref msg) = self.simulate_apply_error {
            return Err(OcError::Backend(msg.clone()));
        }
        self.applied
            .lock()
            .unwrap()
            .push((pin.pci_bus_id.clone(), spec.clone()));
        Ok(OcApplyResult {
            status: OcApplyStatus::Applied,
            actual_mem_mhz: spec.lmem_mhz,
            applied_lock_mhz: spec.lmem_mhz,
            clock_snapshot: spec.lmem_mhz.map(|m| MemLockClockSnapshot {
                actual_mem_mhz: m,
                requested_lock_mhz: Some(m),
                applied_lock_mhz: Some(m),
                actual_core_mhz: spec.lcore_mhz.unwrap_or(2100),
            }),
            warnings: Vec::new(),
        })
    }

    fn set_fan_duty(&self, pin: &DevicePin, duty_pct: u8) -> Result<(), OcError> {
        self.fan_updates
            .lock()
            .unwrap()
            .push((pin.pci_bus_id.clone(), duty_pct));
        Ok(())
    }

    fn rollback_device(&self, baseline: &GpuBaselineSnapshot) -> Result<(), OcError> {
        self.rolled_back
            .lock()
            .unwrap()
            .push(baseline.pin.pci_bus_id.clone());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oc::rollback::OcController;
    use std::sync::Arc;

    #[test]
    fn identity_pin_mismatch_refuses_oc_and_drop_rolls_back() {
        let pci0 = PciBusId::parse("01:00.0").unwrap();
        let pin_expected = DevicePin {
            pci_bus_id: pci0.clone(),
            uuid: Some("GPU-ORIGINAL-UUID".into()),
        };
        let backend = Arc::new(MockOcBackend::with_devices([pin_expected.clone()]));
        let mut ctl = OcController::new(backend.clone());

        let spec = GpuOcSpec {
            lcore_mhz: Some(2100),
            lmem_mhz: Some(405),
            vddc_offset_mv: Some(-75),
            power_limit: Some(PowerLimit::Percent(70)),
            ..Default::default()
        };
        let res = ctl.apply_pinned(&pin_expected, &spec).unwrap();
        assert_eq!(res.status, OcApplyStatus::Applied);
        assert_eq!(backend.applied.lock().unwrap().len(), 1);

        // Mutate UUID in backend -> identity mismatch refuses OC!
        backend.pins.lock().unwrap().insert(
            pci0.clone(),
            DevicePin {
                pci_bus_id: pci0.clone(),
                uuid: Some("GPU-SWAPPED-UUID".into()),
            },
        );
        let err = ctl.apply_pinned(&pin_expected, &spec).unwrap_err();
        assert!(matches!(err, OcError::IdentityMismatch { .. }));

        // Dropping OcController guarantees rollback_all() runs!
        drop(ctl);
        assert_eq!(*backend.rolled_back.lock().unwrap(), vec![pci0]);
    }

    #[test]
    fn oc_spec_validation_rejects_out_of_bounds() {
        let bad_vddc = GpuOcSpec {
            vddc_offset_mv: Some(-501),
            ..Default::default()
        };
        assert!(bad_vddc.validate().is_err());

        let pos_vddc = GpuOcSpec {
            vddc_offset_mv: Some(10),
            ..Default::default()
        };
        assert!(pos_vddc.validate().is_err());

        let bad_lcore = GpuOcSpec {
            lcore_mhz: Some(20_001),
            ..Default::default()
        };
        assert!(bad_lcore.validate().is_err());

        for bad_pwr in [
            PowerLimit::Watts(0),
            PowerLimit::Watts(1001),
            PowerLimit::Percent(29),
            PowerLimit::Percent(151),
        ] {
            let spec = GpuOcSpec {
                power_limit: Some(bad_pwr),
                ..Default::default()
            };
            assert!(spec.validate().is_err(), "expected {bad_pwr:?} to fail validation");
        }
        for ok_pwr in [
            PowerLimit::Watts(1),
            PowerLimit::Watts(1000),
            PowerLimit::Percent(30),
            PowerLimit::Percent(150),
        ] {
            let spec = GpuOcSpec {
                power_limit: Some(ok_pwr),
                ..Default::default()
            };
            assert!(spec.validate().is_ok(), "expected {ok_pwr:?} to pass validation");
        }
    }

    #[test]
    fn windows_oc_unimplemented_paths_emit_honest_warnings_never_silent_applied() {
        use crate::adl2::Adl2Error;
        use crate::nvapi::NvApiError;

        #[cfg(not(windows))]
        {
            let pci = PciBusId::parse("03:00.0").unwrap();
            let adl2 = Adl2Backend;
            let spec = GpuOcSpec {
                lcore_mhz: Some(2100),
                lmem_mhz: Some(1125),
                core_offset_mhz: Some(-100),
                mem_offset_mhz: Some(50),
                vddc_offset_mv: Some(-50),
                power_limit: Some(PowerLimit::Watts(150)),
                fan_pct: Some(60),
                ..Default::default()
            };
            let res = apply_adl2_with_warnings(&adl2, &pci, &spec);
            assert_eq!(res.status, OcApplyStatus::SkippedUnprivileged);
            assert_eq!(res.warnings.len(), 7);
        }

        let err_adl = Adl2Error::UnsupportedOperation("ADL2_Overdrive8_Setting_Set");
        assert!(err_adl.to_string().contains("not implemented on Windows"));
        let err_nvapi = NvApiError::UnsupportedOperation("NvAPI_GPU_SetPstates20");
        assert!(err_nvapi.to_string().contains("not implemented on Windows"));
    }
}
