//! Opt-in OC specification, PCI/UUID identity pinning, `OcBackend` trait, and in-process backend.

pub mod helper_ipc;
pub mod presets;
pub mod rollback;
pub mod tuner;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tominer_core::config::PowerLimit;
use tominer_core::types::{DeviceVendor, PciBusId};

use crate::adl2::{Adl2Backend, Adl2Error};
use crate::amdgpu_sysfs::{
    discover_amd_devices, discover_amd_devices_at, AmdOcRequest, AmdSysfsDevice, AmdSysfsError,
    RealSysfsIo,
};
use crate::nvapi::NvApiBackend;
use crate::nvml::{NvmlBackend, NvmlBaseline, NvmlError};
use crate::nvml_memlock::{
    MemLockClockSnapshot, MemLockError, MemPolicyIo, NvmlMemLockManager,
};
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

    /// Sends a keepalive heartbeat to out-of-process OC backends (e.g. `tominer-oc-helper`)
    /// so their dead-man rollback lease does not expire during quiet mining or tuning intervals.
    fn heartbeat(&self) -> Result<(), OcError> {
        Ok(())
    }
}

/// Internal NVML OC operations trait enabling deterministic unit testing of partial-OC rollback,
/// mixed-rig fallthrough, and `NvmlMemLockManager` fallback without live NVIDIA hardware.
trait NvmlOcOps: Send + Sync {
    fn has_device(&self, pci: &PciBusId) -> bool;
    fn query_uuid_by_pci(&self, pci: &PciBusId) -> Result<Option<String>, NvmlError>;
    fn capture_baseline(&self, pci: &PciBusId) -> Result<NvmlBaseline, NvmlError>;
    fn set_power_limit(&self, pci: &PciBusId, limit: PowerLimit) -> Result<u32, NvmlError>;
    fn set_gpu_locked_clocks(&self, pci: &PciBusId, mhz: u32) -> Result<(), NvmlError>;
    fn set_core_offset(&self, pci: &PciBusId, offset_mhz: i32) -> Result<(), NvmlError>;
    fn set_mem_offset(&self, pci: &PciBusId, offset_mhz: i32) -> Result<(), NvmlError>;
    fn set_memory_locked_clocks_public(&self, pci: &PciBusId, mhz: u32) -> Result<u32, NvmlError>;
    fn set_fan_duty(&self, pci: &PciBusId, duty_pct: u8) -> Result<(), NvmlError>;
    fn rollback_baseline(&self, baseline: &NvmlBaseline) -> Result<(), NvmlError>;
}

impl NvmlOcOps for NvmlBackend {
    fn has_device(&self, pci: &PciBusId) -> bool {
        NvmlBackend::has_device(self, pci)
    }

    fn query_uuid_by_pci(&self, pci: &PciBusId) -> Result<Option<String>, NvmlError> {
        NvmlBackend::query_uuid_by_pci(self, pci)
    }

    fn capture_baseline(&self, pci: &PciBusId) -> Result<NvmlBaseline, NvmlError> {
        NvmlBackend::capture_baseline(self, pci)
    }

    fn set_power_limit(&self, pci: &PciBusId, limit: PowerLimit) -> Result<u32, NvmlError> {
        NvmlBackend::set_power_limit(self, pci, limit)
    }

    fn set_gpu_locked_clocks(&self, pci: &PciBusId, mhz: u32) -> Result<(), NvmlError> {
        NvmlBackend::set_gpu_locked_clocks(self, pci, mhz)
    }

    fn set_core_offset(&self, pci: &PciBusId, offset_mhz: i32) -> Result<(), NvmlError> {
        NvmlBackend::set_core_offset(self, pci, offset_mhz)
    }

    fn set_mem_offset(&self, pci: &PciBusId, offset_mhz: i32) -> Result<(), NvmlError> {
        NvmlBackend::set_mem_offset(self, pci, offset_mhz)
    }

    fn set_memory_locked_clocks_public(&self, pci: &PciBusId, mhz: u32) -> Result<u32, NvmlError> {
        NvmlBackend::set_memory_locked_clocks_public(self, pci, mhz)
    }

    fn set_fan_duty(&self, pci: &PciBusId, duty_pct: u8) -> Result<(), NvmlError> {
        NvmlBackend::set_fan_duty(self, pci, duty_pct)
    }

    fn rollback_baseline(&self, baseline: &NvmlBaseline) -> Result<(), NvmlError> {
        NvmlBackend::rollback_baseline(self, baseline)
    }
}

/// Guarded NVML internal export-table [`MemPolicyIo`] adapter backed by [`NvmlBackend`].
///
/// Validates `nvmlInternalGetExportTable` symbol bounds against `libnvidia-ml` / `nvml.dll` via
/// `dladdr()` + `/proc/self/maps` (Linux) or PE `SizeOfImage` bounds (Windows) before any policy
/// table access and reads live clocks via public NVML.
struct NvmlExportPolicyIo(Arc<NvmlBackend>);

impl MemPolicyIo for NvmlExportPolicyIo {
    fn read_policy_bytes(&self, pci: &PciBusId) -> Result<Vec<u8>, MemLockError> {
        if !self.0.has_device(pci) {
            return Err(MemLockError::BackendError(format!(
                "NVML device not found for PCI {pci}"
            )));
        }
        // Standard internal export table probe GUID for memory clock policy interface; verified
        // strictly against the loaded NVML library bounds without dereferencing unverified slots.
        const MEM_POLICY_TABLE_GUID: [u8; 16] = [
            0x79, 0x73, 0x3b, 0x45, 0x8a, 0x1e, 0x4f, 0x92, 0xb1, 0x0c, 0x4e, 0x2d, 0x86, 0xa5,
            0x39, 0x11,
        ];
        self.0
            .verified_internal_export_table(&MEM_POLICY_TABLE_GUID)
            .map_err(MemLockError::BackendError)?;
        Err(MemLockError::BackendError(
            "nvmlInternalGetExportTable verified bounds, but driver-specific policy table layout is unsupported on this build"
                .into(),
        ))
    }

    fn write_policy_bytes(&self, _pci: &PciBusId, _bytes: &[u8]) -> Result<(), MemLockError> {
        Err(MemLockError::BackendError(
            "driver-specific NVML internal policy write unavailable".into(),
        ))
    }

    fn read_actual_clocks_mhz(&self, pci: &PciBusId) -> Result<(u32, u32), MemLockError> {
        self.0
            .query_clocks_mhz(pci)
            .map_err(|e| MemLockError::BackendError(e.to_string()))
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

#[derive(Debug, Default, Clone, Copy)]
struct AppliedNvmlDomains {
    power: bool,
    lcore: bool,
    gpc_offset: bool,
    mem_offset: bool,
}

impl AppliedNvmlDomains {
    const fn any_nvml_domain(self) -> bool {
        self.power || self.lcore || self.gpc_offset || self.mem_offset
    }
}

/// Opt-in in-process OC backend using `amdgpu` sysfs, NVML, ADL2, and NVAPI.
///
/// Insufficient privileges (`EACCES`, `NVML_ERROR_NO_PERMISSION`) on the first mutation degrade
/// gracefully to [`OcApplyStatus::SkippedUnprivileged`] without crashing mining; partial failures
/// after an earlier mutation roll back cleanly and return `Err`.
pub struct InProcessOcBackend {
    cfg: InProcessOcConfig,
    force_mclock_810: bool,
    amd_devices: HashMap<PciBusId, AmdSysfsDevice>,
    nvml: Option<Arc<dyn NvmlOcOps>>,
    adl2: Option<Adl2Backend>,
    nvapi: Option<NvApiBackend>,
    memlock_mgr: Mutex<NvmlMemLockManager>,
    mem_policy_io: Option<Arc<dyn MemPolicyIo>>,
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
        let nvml_raw = NvmlBackend::try_open().map(Arc::new);
        let mem_policy_io: Option<Arc<dyn MemPolicyIo>> = nvml_raw
            .as_ref()
            .map(|n| Arc::new(NvmlExportPolicyIo(Arc::clone(n))) as Arc<dyn MemPolicyIo>);
        let nvml: Option<Arc<dyn NvmlOcOps>> = nvml_raw.map(|n| n as Arc<dyn NvmlOcOps>);
        let adl2 = Adl2Backend::try_open().ok().flatten();
        let nvapi = NvApiBackend::try_open().ok().flatten();
        Self {
            cfg,
            force_mclock_810,
            amd_devices,
            nvml,
            adl2,
            nvapi,
            memlock_mgr: Mutex::new(NvmlMemLockManager::new()),
            mem_policy_io,
        }
    }

    /// Attaches a custom guarded [`MemPolicyIo`] implementation for `NvmlMemLockManager` fallback.
    pub fn with_mem_policy_io(mut self, io: Arc<dyn MemPolicyIo>) -> Self {
        self.mem_policy_io = Some(io);
        self
    }

    /// Updates `force_mclock_810` policy dynamically.
    pub fn set_force_mclock_810(&mut self, force: bool) {
        self.force_mclock_810 = force;
    }

    fn rollback_partial_nvml(
        &self,
        nvml: &dyn NvmlOcOps,
        pci: &PciBusId,
        baseline: &GpuBaselineSnapshot,
        applied: AppliedNvmlDomains,
    ) {
        if applied.any_nvml_domain() {
            let mut partial = NvmlBaseline {
                pci_bus_id: pci.clone(),
                power_limit_mw: if applied.power {
                    baseline.nvml.as_ref().and_then(|b| b.power_limit_mw)
                } else {
                    None
                },
                gpu_locked_clocks_applied: false,
                mem_locked_clocks_applied: false,
                gpc_offset_applied: false,
                mem_offset_applied: false,
                fan_manual_applied: false,
                num_fans: baseline.nvml.as_ref().map_or(1, |b| b.num_fans),
            };
            partial.mark_applied_domains(
                applied.lcore,
                false,
                applied.gpc_offset,
                applied.mem_offset,
                false,
            );
            if let Err(rb_err) = nvml.rollback_baseline(&partial) {
                tracing::error!(
                    pci = %pci,
                    error = %rb_err,
                    "partial NVML OC rollback failed"
                );
            }
        }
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
            match nvml.query_uuid_by_pci(pci) {
                Ok(uuid) => {
                    return Ok(DevicePin {
                        pci_bus_id: pci.clone(),
                        uuid,
                    });
                }
                Err(NvmlError::DeviceNotFound { .. }) => {}
                Err(e) => {
                    tracing::debug!(pci = %pci, error = %e, "NVML query_uuid_by_pci failed");
                }
            }
        }
        if let Some(ref adl2) = self.adl2 {
            if adl2.has_device(pci) {
                return Ok(DevicePin {
                    pci_bus_id: pci.clone(),
                    uuid: None,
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
            match nvml.capture_baseline(&pin.pci_bus_id) {
                Ok(nvml_base) => {
                    return Ok(GpuBaselineSnapshot {
                        pin: pin.clone(),
                        vendor: DeviceVendor::Nvidia,
                        amd: None,
                        nvml: Some(nvml_base),
                        adl2: None,
                        nvapi: None,
                    });
                }
                Err(NvmlError::DeviceNotFound { .. }) => {}
                Err(e) => return Err(OcError::Backend(e.to_string())),
            }
        }
        if let Some(ref adl2) = self.adl2 {
            match adl2.capture_baseline(&pin.pci_bus_id) {
                Ok(adl2_base) => {
                    return Ok(GpuBaselineSnapshot {
                        pin: pin.clone(),
                        vendor: DeviceVendor::Amd,
                        amd: None,
                        nvml: None,
                        adl2: Some(adl2_base),
                        nvapi: None,
                    });
                }
                Err(Adl2Error::DeviceNotFound { .. } | Adl2Error::UnsupportedPlatform) => {}
                Err(e) => return Err(OcError::Backend(e.to_string())),
            }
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
            if nvml.has_device(&pin.pci_bus_id) {
                let mut result = OcApplyResult::default();
                let mut mutated_any = false;
                let mut applied = AppliedNvmlDomains::default();

                if let Some(pwr) = spec.power_limit {
                    match nvml.set_power_limit(&pin.pci_bus_id, pwr) {
                        Ok(_) => {
                            mutated_any = true;
                            applied.power = true;
                        }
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
                        Ok(()) => {
                            mutated_any = true;
                            applied.lcore = lcore != 0;
                        }
                        Err(NvmlError::NoPermission) => {
                            if !mutated_any {
                                return Ok(OcApplyResult {
                                    status: OcApplyStatus::SkippedUnprivileged,
                                    ..Default::default()
                                });
                            }
                            self.rollback_partial_nvml(nvml.as_ref(), &pin.pci_bus_id, baseline, applied);
                            return Err(OcError::PermissionDenied(
                                "NVML permission denied on set_gpu_locked_clocks after earlier OC mutation (partial changes rolled back)"
                                    .into(),
                            ));
                        }
                        Err(e) => {
                            if mutated_any {
                                self.rollback_partial_nvml(nvml.as_ref(), &pin.pci_bus_id, baseline, applied);
                            }
                            return Err(OcError::Backend(e.to_string()));
                        }
                    }
                }
                if let Some(off) = spec.core_offset_mhz.filter(|&v| v != 0) {
                    match nvml.set_core_offset(&pin.pci_bus_id, off) {
                        Ok(()) => {
                            mutated_any = true;
                            applied.gpc_offset = true;
                        }
                        Err(NvmlError::NoPermission) => {
                            if !mutated_any {
                                return Ok(OcApplyResult {
                                    status: OcApplyStatus::SkippedUnprivileged,
                                    ..Default::default()
                                });
                            }
                            self.rollback_partial_nvml(nvml.as_ref(), &pin.pci_bus_id, baseline, applied);
                            return Err(OcError::PermissionDenied(
                                "NVML permission denied on set_core_offset after earlier OC mutation (partial changes rolled back)"
                                    .into(),
                            ));
                        }
                        Err(NvmlError::NotSupported) => {
                            if let Some(ref nvapi) = self.nvapi {
                                if let Err(err) =
                                    nvapi.set_pstate_offsets(&pin.pci_bus_id, Some(off), None)
                                {
                                    result.warnings.push(err.to_string());
                                } else {
                                    mutated_any = true;
                                }
                            } else {
                                result
                                    .warnings
                                    .push("nvmlDeviceSetGpcClkVfOffset unsupported".into());
                            }
                        }
                        Err(e) => {
                            if mutated_any {
                                self.rollback_partial_nvml(nvml.as_ref(), &pin.pci_bus_id, baseline, applied);
                            }
                            return Err(OcError::Backend(e.to_string()));
                        }
                    }
                }
                if let Some(off) = spec.mem_offset_mhz.filter(|&v| v != 0) {
                    match nvml.set_mem_offset(&pin.pci_bus_id, off) {
                        Ok(()) => {
                            mutated_any = true;
                            applied.mem_offset = true;
                        }
                        Err(NvmlError::NoPermission) => {
                            if !mutated_any {
                                return Ok(OcApplyResult {
                                    status: OcApplyStatus::SkippedUnprivileged,
                                    ..Default::default()
                                });
                            }
                            self.rollback_partial_nvml(nvml.as_ref(), &pin.pci_bus_id, baseline, applied);
                            return Err(OcError::PermissionDenied(
                                "NVML permission denied on set_mem_offset after earlier OC mutation (partial changes rolled back)"
                                    .into(),
                            ));
                        }
                        Err(NvmlError::NotSupported) => {
                            if let Some(ref nvapi) = self.nvapi {
                                if let Err(err) =
                                    nvapi.set_pstate_offsets(&pin.pci_bus_id, None, Some(off))
                                {
                                    result.warnings.push(err.to_string());
                                } else {
                                    mutated_any = true;
                                }
                            } else {
                                result
                                    .warnings
                                    .push("nvmlDeviceSetMemClkVfOffset unsupported".into());
                            }
                        }
                        Err(e) => {
                            if mutated_any {
                                self.rollback_partial_nvml(nvml.as_ref(), &pin.pci_bus_id, baseline, applied);
                            }
                            return Err(OcError::Backend(e.to_string()));
                        }
                    }
                }
                if let Some(vddc) = spec.vddc_offset_mv.filter(|&v| v != 0) {
                    if let Some(ref nvapi) = self.nvapi {
                        if let Err(err) = nvapi.set_vddc_offset(&pin.pci_bus_id, vddc) {
                            result.warnings.push(err.to_string());
                        } else {
                            mutated_any = true;
                        }
                    } else {
                        result.warnings.push(
                            "NVIDIA Linux NVML does not expose --gpu-vddc-offset on this SKU; skipping"
                                .into(),
                        );
                    }
                }
                if let Some(raw_lmem) = spec.lmem_mhz {
                    if raw_lmem == 0 {
                        if let Some(ref io) = self.mem_policy_io {
                            if let Ok(mut mgr) = self.memlock_mgr.lock() {
                                if mgr.active_snapshot(&pin.pci_bus_id).is_some() {
                                    if let Err(err) =
                                        mgr.rollback_device(io.as_ref(), &pin.pci_bus_id)
                                    {
                                        result.warnings.push(format!(
                                            "failed to unlock internal NVML memlock: {err}"
                                        ));
                                    } else {
                                        mutated_any = true;
                                    }
                                }
                            }
                        }
                        match nvml.set_memory_locked_clocks_public(&pin.pci_bus_id, 0) {
                            Ok(_) => {
                                mutated_any = true;
                            }
                            Err(NvmlError::NoPermission) => {
                                if !mutated_any {
                                    return Ok(OcApplyResult {
                                        status: OcApplyStatus::SkippedUnprivileged,
                                        ..Default::default()
                                    });
                                }
                                self.rollback_partial_nvml(nvml.as_ref(), &pin.pci_bus_id, baseline, applied);
                                return Err(OcError::PermissionDenied(
                                    "NVML permission denied on set_memory_locked_clocks_public(0) after earlier OC mutation (partial changes rolled back)"
                                        .into(),
                                ));
                            }
                            Err(e) => {
                                if mutated_any {
                                    self.rollback_partial_nvml(nvml.as_ref(), &pin.pci_bus_id, baseline, applied);
                                }
                                return Err(OcError::Backend(e.to_string()));
                            }
                        }
                    } else {
                        let (lmem, warn_msg) =
                            sanitize_linux_nvidia_mem_clock(raw_lmem, self.force_mclock_810);
                        if let Some(msg) = warn_msg {
                            result.warnings.push(msg);
                        }
                        match nvml.set_memory_locked_clocks_public(&pin.pci_bus_id, lmem) {
                            Ok(obs) => {
                                mutated_any = true;
                                result.actual_mem_mhz = Some(obs);
                                result.applied_lock_mhz = Some(lmem);
                            }
                            Err(NvmlError::NoPermission) => {
                                if !mutated_any {
                                    return Ok(OcApplyResult {
                                        status: OcApplyStatus::SkippedUnprivileged,
                                        ..Default::default()
                                    });
                                }
                                self.rollback_partial_nvml(nvml.as_ref(), &pin.pci_bus_id, baseline, applied);
                                return Err(OcError::PermissionDenied(
                                    "NVML permission denied on set_memory_locked_clocks_public after earlier OC mutation (partial changes rolled back)"
                                        .into(),
                                ));
                            }
                            Err(e) => {
                                if (lmem == 405 || lmem == 810) && !self.cfg.no_internal_nvml {
                                    if let Some(ref io) = self.mem_policy_io {
                                        let fallback_res = self
                                            .memlock_mgr
                                            .lock()
                                            .map_err(|_| {
                                                MemLockError::BackendError(
                                                    "NVML memlock mutex poisoned".into(),
                                                )
                                            })
                                            .and_then(|mut mgr| {
                                                mgr.apply_mem_lock_with_policy(
                                                    io.as_ref(),
                                                    &pin.pci_bus_id,
                                                    lmem,
                                                    self.force_mclock_810,
                                                )
                                            });
                                        match fallback_res {
                                            Ok(snap) => {
                                                mutated_any = true;
                                                result.actual_mem_mhz = Some(snap.actual_mem_mhz);
                                                result.applied_lock_mhz = snap.applied_lock_mhz;
                                                result.clock_snapshot = Some(snap);
                                            }
                                            Err(mem_err) => {
                                                result.warnings.push(format!(
                                                    "public NVML memlock rejected ({e}); guarded NvmlMemLockManager fallback failed ({mem_err})"
                                                ));
                                            }
                                        }
                                    } else {
                                        result.warnings.push(format!(
                                            "public NVML memlock rejected ({e}); guarded internal memlock I/O unavailable"
                                        ));
                                    }
                                } else {
                                    if mutated_any {
                                        self.rollback_partial_nvml(nvml.as_ref(), &pin.pci_bus_id, baseline, applied);
                                    }
                                    return Err(OcError::Backend(e.to_string()));
                                }
                            }
                        }
                    }
                }
                if let Some(fan) = spec.fan_pct {
                    match nvml.set_fan_duty(&pin.pci_bus_id, fan) {
                        Ok(()) => {
                            mutated_any = true;
                        }
                        Err(NvmlError::NoPermission)
                            if !mutated_any && !spec.has_hardware_oc() =>
                        {
                            return Ok(OcApplyResult {
                                status: OcApplyStatus::SkippedUnprivileged,
                                warnings: result.warnings,
                                ..Default::default()
                            });
                        }
                        Err(err) => {
                            result
                                .warnings
                                .push(format!("NVIDIA NVML fan duty write failed: {err}"));
                        }
                    }
                }
                result.status = if mutated_any {
                    OcApplyStatus::Applied
                } else {
                    OcApplyStatus::NoOp
                };
                return Ok(result);
            }
        }

        if let Some(ref adl2) = self.adl2 {
            if adl2.has_device(&pin.pci_bus_id) || baseline.adl2.is_some() {
                return Ok(apply_adl2_with_warnings(adl2, &pin.pci_bus_id, spec));
            }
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
            if nvml.has_device(&pin.pci_bus_id) {
                return nvml.set_fan_duty(&pin.pci_bus_id, duty_pct).map_err(|e| match e {
                    NvmlError::NoPermission => OcError::PermissionDenied(e.to_string()),
                    other => OcError::Backend(other.to_string()),
                });
            }
        }
        if let Some(ref adl2) = self.adl2 {
            if adl2.has_device(&pin.pci_bus_id) {
                return adl2
                    .set_fan_duty(&pin.pci_bus_id, duty_pct)
                    .map_err(|e| OcError::Backend(e.to_string()));
            }
        }
        Err(OcError::DeviceNotFound(pin.pci_bus_id.to_string()))
    }

    fn rollback_device(&self, baseline: &GpuBaselineSnapshot) -> Result<(), OcError> {
        let mut first_err: Option<OcError> = None;

        if let Some(ref amd_base) = baseline.amd {
            if let Some(amd) = self.amd_devices.get(&baseline.pin.pci_bus_id) {
                if let Err(e) = amd.rollback_transaction(&RealSysfsIo, amd_base) {
                    first_err.get_or_insert_with(|| OcError::Backend(e.to_string()));
                }
            }
        }
        if let Some(ref io) = self.mem_policy_io {
            if let Ok(mut mgr) = self.memlock_mgr.lock() {
                if mgr.active_snapshot(&baseline.pin.pci_bus_id).is_some() {
                    if let Err(e) = mgr.rollback_device(io.as_ref(), &baseline.pin.pci_bus_id) {
                        first_err.get_or_insert_with(|| OcError::Backend(e.to_string()));
                    }
                }
            }
        }
        if let Some(ref nvml_base) = baseline.nvml {
            if let Some(ref nvml) = self.nvml {
                if nvml.has_device(&baseline.pin.pci_bus_id) {
                    if let Err(e) = nvml.rollback_baseline(nvml_base) {
                        first_err.get_or_insert_with(|| OcError::Backend(e.to_string()));
                    }
                }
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
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn check_external_drift(&self, pin: &DevicePin) -> Result<bool, OcError> {
        if let Some(ref io) = self.mem_policy_io {
            if let Ok(mut mgr) = self.memlock_mgr.lock() {
                if mgr.active_snapshot(&pin.pci_bus_id).is_some() {
                    return mgr
                        .check_and_restore_on_drift(io.as_ref(), &pin.pci_bus_id)
                        .map_err(|e| OcError::Backend(e.to_string()));
                }
            }
        }
        Ok(false)
    }
}

/// Evaluates Windows AMD ADL2 OC requests honestly: ADL2 telemetry is supported, while OC
/// writes currently return `UnsupportedOperation` warnings with `SkippedUnsupported` instead
/// of silently claiming `Applied`.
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
        status: if warnings.is_empty() {
            OcApplyStatus::NoOp
        } else {
            OcApplyStatus::SkippedUnsupported
        },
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
            assert_eq!(res.status, OcApplyStatus::SkippedUnsupported);
            assert_eq!(res.warnings.len(), 7);
        }

        let err_adl = Adl2Error::UnsupportedOperation("ADL2_Overdrive8_Setting_Set");
        assert!(err_adl.to_string().contains("not implemented on Windows"));
        let err_nvapi = NvApiError::UnsupportedOperation("NvAPI_GPU_SetPstates20");
        assert!(err_nvapi.to_string().contains("not implemented on Windows"));
    }

    #[derive(Default)]
    struct MockNvmlState {
        owned_pcis: HashMap<PciBusId, Option<String>>,
        fail_power: Option<NvmlError>,
        fail_lcore: Option<NvmlError>,
        fail_core_offset: Option<NvmlError>,
        fail_lmem_public: Option<NvmlError>,
        applied_ops: Vec<&'static str>,
        rollbacks: Vec<NvmlBaseline>,
    }

    struct MockNvmlOps(Mutex<MockNvmlState>);

    impl NvmlOcOps for MockNvmlOps {
        fn has_device(&self, pci: &PciBusId) -> bool {
            self.0.lock().unwrap().owned_pcis.contains_key(pci)
        }

        fn query_uuid_by_pci(&self, pci: &PciBusId) -> Result<Option<String>, NvmlError> {
            self.0
                .lock()
                .unwrap()
                .owned_pcis
                .get(pci)
                .cloned()
                .ok_or_else(|| NvmlError::DeviceNotFound {
                    pci: pci.to_string(),
                })
        }

        fn capture_baseline(&self, pci: &PciBusId) -> Result<NvmlBaseline, NvmlError> {
            if !self.has_device(pci) {
                return Err(NvmlError::DeviceNotFound {
                    pci: pci.to_string(),
                });
            }
            Ok(NvmlBaseline {
                pci_bus_id: pci.clone(),
                power_limit_mw: Some(300_000),
                gpu_locked_clocks_applied: false,
                mem_locked_clocks_applied: false,
                gpc_offset_applied: false,
                mem_offset_applied: false,
                fan_manual_applied: false,
                num_fans: 2,
            })
        }

        fn set_power_limit(&self, pci: &PciBusId, _limit: PowerLimit) -> Result<u32, NvmlError> {
            let mut st = self.0.lock().unwrap();
            if !st.owned_pcis.contains_key(pci) {
                return Err(NvmlError::DeviceNotFound {
                    pci: pci.to_string(),
                });
            }
            if let Some(ref e) = st.fail_power {
                return Err(e.clone());
            }
            st.applied_ops.push("power_limit");
            Ok(220_000)
        }

        fn set_gpu_locked_clocks(&self, pci: &PciBusId, _mhz: u32) -> Result<(), NvmlError> {
            let mut st = self.0.lock().unwrap();
            if !st.owned_pcis.contains_key(pci) {
                return Err(NvmlError::DeviceNotFound {
                    pci: pci.to_string(),
                });
            }
            if let Some(ref e) = st.fail_lcore {
                return Err(e.clone());
            }
            st.applied_ops.push("lcore");
            Ok(())
        }

        fn set_core_offset(&self, pci: &PciBusId, _offset_mhz: i32) -> Result<(), NvmlError> {
            let mut st = self.0.lock().unwrap();
            if !st.owned_pcis.contains_key(pci) {
                return Err(NvmlError::DeviceNotFound {
                    pci: pci.to_string(),
                });
            }
            if let Some(ref e) = st.fail_core_offset {
                return Err(e.clone());
            }
            st.applied_ops.push("core_offset");
            Ok(())
        }

        fn set_mem_offset(&self, pci: &PciBusId, _offset_mhz: i32) -> Result<(), NvmlError> {
            let mut st = self.0.lock().unwrap();
            if !st.owned_pcis.contains_key(pci) {
                return Err(NvmlError::DeviceNotFound {
                    pci: pci.to_string(),
                });
            }
            st.applied_ops.push("mem_offset");
            Ok(())
        }

        fn set_memory_locked_clocks_public(
            &self,
            pci: &PciBusId,
            mhz: u32,
        ) -> Result<u32, NvmlError> {
            let mut st = self.0.lock().unwrap();
            if !st.owned_pcis.contains_key(pci) {
                return Err(NvmlError::DeviceNotFound {
                    pci: pci.to_string(),
                });
            }
            if mhz != 0 {
                if let Some(ref e) = st.fail_lmem_public {
                    return Err(e.clone());
                }
            }
            st.applied_ops.push("lmem_public");
            Ok(mhz)
        }

        fn set_fan_duty(&self, pci: &PciBusId, _duty_pct: u8) -> Result<(), NvmlError> {
            let mut st = self.0.lock().unwrap();
            if !st.owned_pcis.contains_key(pci) {
                return Err(NvmlError::DeviceNotFound {
                    pci: pci.to_string(),
                });
            }
            st.applied_ops.push("fan");
            Ok(())
        }

        fn rollback_baseline(&self, baseline: &NvmlBaseline) -> Result<(), NvmlError> {
            self.0.lock().unwrap().rollbacks.push(baseline.clone());
            Ok(())
        }
    }

    struct MockMemIo {
        bytes: Mutex<Vec<u8>>,
        clocks: (u32, u32),
    }

    impl MemPolicyIo for MockMemIo {
        fn read_policy_bytes(&self, _pci: &PciBusId) -> Result<Vec<u8>, MemLockError> {
            Ok(self.bytes.lock().unwrap().clone())
        }
        fn write_policy_bytes(&self, _pci: &PciBusId, bytes: &[u8]) -> Result<(), MemLockError> {
            *self.bytes.lock().unwrap() = bytes.to_vec();
            Ok(())
        }
        fn read_actual_clocks_mhz(&self, _pci: &PciBusId) -> Result<(u32, u32), MemLockError> {
            Ok(self.clocks)
        }
    }

    #[test]
    fn nvml_partial_oc_no_permission_rolls_back_and_returns_err() {
        let pci = PciBusId::parse("0000:01:00.0").unwrap();
        let pin = DevicePin {
            pci_bus_id: pci.clone(),
            uuid: Some("GPU-NV-1".into()),
        };

        // Case 1: First write returns NoPermission -> clean SkippedUnprivileged with 0 rollbacks.
        let nvml_first_fail = Arc::new(MockNvmlOps(Mutex::new(MockNvmlState {
            owned_pcis: HashMap::from([(pci.clone(), Some("GPU-NV-1".into()))]),
            fail_power: Some(NvmlError::NoPermission),
            ..Default::default()
        })));
        let backend1 = InProcessOcBackend {
            cfg: InProcessOcConfig::default(),
            force_mclock_810: false,
            amd_devices: HashMap::new(),
            nvml: Some(nvml_first_fail.clone()),
            adl2: None,
            nvapi: None,
            memlock_mgr: Mutex::new(NvmlMemLockManager::new()),
            mem_policy_io: None,
        };
        let base = backend1.capture_baseline(&pin).unwrap();
        let spec = GpuOcSpec {
            power_limit: Some(PowerLimit::Watts(220)),
            lcore_mhz: Some(2100),
            core_offset_mhz: Some(120),
            ..Default::default()
        };
        let res1 = backend1.apply_oc(&pin, &base, &spec).unwrap();
        assert_eq!(res1.status, OcApplyStatus::SkippedUnprivileged);
        assert!(nvml_first_fail.0.lock().unwrap().rollbacks.is_empty());

        // Case 2: power_limit + lcore succeed, then core_offset returns NoPermission ->
        // MUST roll back earlier writes and return Err(PermissionDenied), never SkippedUnprivileged!
        let nvml_partial_fail = Arc::new(MockNvmlOps(Mutex::new(MockNvmlState {
            owned_pcis: HashMap::from([(pci.clone(), Some("GPU-NV-1".into()))]),
            fail_core_offset: Some(NvmlError::NoPermission),
            ..Default::default()
        })));
        let backend2 = InProcessOcBackend {
            cfg: InProcessOcConfig::default(),
            force_mclock_810: false,
            amd_devices: HashMap::new(),
            nvml: Some(nvml_partial_fail.clone()),
            adl2: None,
            nvapi: None,
            memlock_mgr: Mutex::new(NvmlMemLockManager::new()),
            mem_policy_io: None,
        };
        let err = backend2.apply_oc(&pin, &base, &spec).unwrap_err();
        assert!(matches!(err, OcError::PermissionDenied(_)));
        let st = nvml_partial_fail.0.lock().unwrap();
        assert_eq!(st.applied_ops, vec!["power_limit", "lcore"]);
        assert_eq!(st.rollbacks.len(), 1);
        assert_eq!(st.rollbacks[0].power_limit_mw, Some(300_000));
        assert!(st.rollbacks[0].gpu_locked_clocks_applied);
        assert!(!st.rollbacks[0].gpc_offset_applied);
    }

    #[test]
    fn mixed_rig_nvml_only_handles_owned_pcis_and_falls_through_cleanly() {
        let nv_pci = PciBusId::parse("0000:01:00.0").unwrap();
        let amd_pci = PciBusId::parse("0000:09:00.0").unwrap();
        let unknown_pci = PciBusId::parse("0000:0a:00.0").unwrap();

        let dir = tempfile::tempdir().unwrap();
        let dev_dir = dir.path().join("card0/device");
        let hwmon_dir = dev_dir.join("hwmon/hwmon0");
        std::fs::create_dir_all(&hwmon_dir).unwrap();
        std::fs::write(
            dev_dir.join("uevent"),
            "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:09:00.0\n",
        )
        .unwrap();
        std::fs::write(dev_dir.join("vendor"), "0x1002\n").unwrap();
        std::fs::write(dev_dir.join("device"), "0x73df\n").unwrap();
        std::fs::write(dev_dir.join("unique_id"), "AMD-MIXED-UID\n").unwrap();
        let amd_list = discover_amd_devices_at(dir.path());
        let mut amd_devices = HashMap::new();
        for d in amd_list {
            amd_devices.insert(d.pci_bus_id.clone(), d);
        }

        let nvml_ops = Arc::new(MockNvmlOps(Mutex::new(MockNvmlState {
            owned_pcis: HashMap::from([(nv_pci.clone(), Some("NV-MIXED-UUID".into()))]),
            ..Default::default()
        })));

        let backend = InProcessOcBackend {
            cfg: InProcessOcConfig::default(),
            force_mclock_810: false,
            amd_devices,
            nvml: Some(nvml_ops),
            adl2: None,
            nvapi: None,
            memlock_mgr: Mutex::new(NvmlMemLockManager::new()),
            mem_policy_io: None,
        };

        // NVIDIA PCI routes to NVML.
        let nv_pin = backend.query_device_pin(&nv_pci).unwrap();
        assert_eq!(nv_pin.uuid.as_deref(), Some("NV-MIXED-UUID"));
        let nv_base = backend.capture_baseline(&nv_pin).unwrap();
        assert_eq!(nv_base.vendor, DeviceVendor::Nvidia);

        // AMD PCI routes to AMD sysfs.
        let amd_pin = backend.query_device_pin(&amd_pci).unwrap();
        assert_eq!(amd_pin.uuid.as_deref(), Some("AMD-MIXED-UID"));
        let amd_base = backend.capture_baseline(&amd_pin).unwrap();
        assert_eq!(amd_base.vendor, DeviceVendor::Amd);

        // Unknown PCI falls through NVML cleanly and yields DeviceNotFound (not NVML Backend error).
        assert!(matches!(
            backend.query_device_pin(&unknown_pci),
            Err(OcError::DeviceNotFound(_))
        ));
        let unk_pin = DevicePin {
            pci_bus_id: unknown_pci,
            uuid: None,
        };
        assert!(matches!(
            backend.capture_baseline(&unk_pin),
            Err(OcError::DeviceNotFound(_))
        ));
        assert!(matches!(
            backend.set_fan_duty(&unk_pin, 50),
            Err(OcError::DeviceNotFound(_))
        ));
    }

    #[test]
    fn nvml_memlock_manager_fallback_applies_drifts_and_unlocks_on_rollback() {
        use crate::nvml_memlock::{Layout1P8P0Table, MEMLOCK_405_KHZ};

        let pci = PciBusId::parse("0000:01:00.0").unwrap();
        let pin = DevicePin {
            pci_bus_id: pci.clone(),
            uuid: Some("GPU-MEMLOCK".into()),
        };

        let layout = Layout1P8P0Table {
            p8_mem_ref_khz: MEMLOCK_405_KHZ,
            p0_floor_triple_khz: [MEMLOCK_405_KHZ, 5_001_000, 10_501_000],
            active_lock_khz: 0,
        };
        let orig_bytes = layout.to_bytes();
        let policy_io = Arc::new(MockMemIo {
            bytes: Mutex::new(orig_bytes.clone()),
            clocks: (405, 2250),
        });

        let nvml_ops = Arc::new(MockNvmlOps(Mutex::new(MockNvmlState {
            owned_pcis: HashMap::from([(pci.clone(), Some("GPU-MEMLOCK".into()))]),
            fail_lmem_public: Some(NvmlError::NotSupported),
            ..Default::default()
        })));

        let backend = InProcessOcBackend {
            cfg: InProcessOcConfig {
                no_internal_nvml: false,
                drm_sysfs_root: None,
            },
            force_mclock_810: false,
            amd_devices: HashMap::new(),
            nvml: Some(nvml_ops.clone()),
            adl2: None,
            nvapi: None,
            memlock_mgr: Mutex::new(NvmlMemLockManager::new()),
            mem_policy_io: Some(policy_io.clone()),
        };

        let base = backend.capture_baseline(&pin).unwrap();
        let spec = GpuOcSpec {
            lmem_mhz: Some(405),
            ..Default::default()
        };

        // Public NVML fails with NotSupported -> NvmlMemLockManager fallback succeeds!
        let res = backend.apply_oc(&pin, &base, &spec).unwrap();
        assert_eq!(res.status, OcApplyStatus::Applied);
        assert_eq!(res.applied_lock_mhz, Some(405));
        assert_eq!(res.actual_mem_mhz, Some(405));
        assert!(res.clock_snapshot.unwrap().is_low_memclock());
        assert_ne!(*policy_io.bytes.lock().unwrap(), orig_bytes);

        // External drift is detected and restores baseline bytes.
        policy_io.bytes.lock().unwrap()[16] ^= 0xAA;
        assert!(backend.check_external_drift(&pin).unwrap());
        assert_eq!(*policy_io.bytes.lock().unwrap(), orig_bytes);

        // Re-apply and verify rollback_device unlocks and restores baseline policy bytes.
        let res2 = backend.apply_oc(&pin, &base, &spec).unwrap();
        assert_eq!(res2.status, OcApplyStatus::Applied);
        assert_ne!(*policy_io.bytes.lock().unwrap(), orig_bytes);
        backend.rollback_device(&base).unwrap();
        assert_eq!(*policy_io.bytes.lock().unwrap(), orig_bytes);

        // With no_internal_nvml = true, fallback is disabled and earlier power write is rolled back.
        let backend_no_internal = InProcessOcBackend {
            cfg: InProcessOcConfig {
                no_internal_nvml: true,
                drm_sysfs_root: None,
            },
            force_mclock_810: false,
            amd_devices: HashMap::new(),
            nvml: Some(nvml_ops.clone()),
            adl2: None,
            nvapi: None,
            memlock_mgr: Mutex::new(NvmlMemLockManager::new()),
            mem_policy_io: Some(policy_io.clone()),
        };
        nvml_ops.0.lock().unwrap().rollbacks.clear();
        let spec_pwr_and_mem = GpuOcSpec {
            power_limit: Some(PowerLimit::Watts(220)),
            lmem_mhz: Some(405),
            ..Default::default()
        };
        let err = backend_no_internal
            .apply_oc(&pin, &base, &spec_pwr_and_mem)
            .unwrap_err();
        assert!(matches!(err, OcError::Backend(_)));
        assert_eq!(*policy_io.bytes.lock().unwrap(), orig_bytes);
        assert_eq!(nvml_ops.0.lock().unwrap().rollbacks.len(), 1);
    }
}
