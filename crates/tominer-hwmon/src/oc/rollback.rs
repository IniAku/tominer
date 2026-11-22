//! Pinned baseline snapshot persistence and guaranteed OC rollback (`Drop`, shutdown, fault, `--gpu-reset-oc`).

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tominer_core::types::{DeviceVendor, PciBusId};

use crate::adl2::Adl2Baseline;
use crate::amdgpu_sysfs::AmdSysfsBaseline;
use crate::nvapi::NvApiBaseline;
use crate::nvml::NvmlBaseline;
use crate::oc::{DevicePin, GpuOcSpec, OcApplyResult, OcApplyStatus, OcBackend, OcError};

/// Canonical baseline filename persisted under `--state-dir` for `--gpu-reset-oc`.
pub const OC_BASELINE_FILENAME: &str = "oc-baseline.json";

/// Pre-mining hardware baseline snapshot captured before the first OC mutation on a GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuBaselineSnapshot {
    pub pin: DevicePin,
    pub vendor: DeviceVendor,
    pub amd: Option<AmdSysfsBaseline>,
    pub nvml: Option<NvmlBaseline>,
    pub adl2: Option<Adl2Baseline>,
    pub nvapi: Option<NvApiBaseline>,
}

/// Persisted collection of active GPU OC baselines for crash/`--gpu-reset-oc` recovery.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct BaselineLockfile {
    schema_version: u32,
    devices: BTreeMap<String, GpuBaselineSnapshot>,
}

/// Transactional OC controller enforcing PCI/UUID identity pinning, baseline capture,
/// external-drift monitoring, and automatic `rollback_all()` on `Drop`.
pub struct OcController {
    backend: Arc<dyn OcBackend>,
    baselines: BTreeMap<PciBusId, GpuBaselineSnapshot>,
    baseline_file: Option<PathBuf>,
    rolled_back: bool,
}

impl OcController {
    /// Creates a new controller backed by `backend` without disk baseline persistence.
    pub fn new(backend: Arc<dyn OcBackend>) -> Self {
        Self {
            backend,
            baselines: BTreeMap::new(),
            baseline_file: None,
            rolled_back: false,
        }
    }

    /// Creates a new controller persisting captured baselines atomically to `<state_dir>/oc-baseline.json`.
    pub fn with_state_dir(backend: Arc<dyn OcBackend>, state_dir: &Path) -> Self {
        Self {
            backend,
            baselines: BTreeMap::new(),
            baseline_file: Some(state_dir.join(OC_BASELINE_FILENAME)),
            rolled_back: false,
        }
    }

    /// Validates `spec`, verifies PCI/UUID identity pinning, captures baseline if absent,
    /// and applies OC through the configured [`OcBackend`].
    ///
    /// Any hard write/verification error rolls back the target GPU immediately.
    pub fn apply_pinned(
        &mut self,
        expected_pin: &DevicePin,
        spec: &GpuOcSpec,
    ) -> Result<OcApplyResult, OcError> {
        spec.validate()?;

        self.verify_identity(expected_pin)?;

        if !self.baselines.contains_key(&expected_pin.pci_bus_id) {
            let baseline = self.backend.capture_baseline(expected_pin)?;
            self.baselines
                .insert(expected_pin.pci_bus_id.clone(), baseline);
            self.persist_baselines();
        }

        let baseline = self
            .baselines
            .get(&expected_pin.pci_bus_id)
            .expect("baseline inserted immediately above")
            .clone();

        self.rolled_back = false;

        match self.backend.apply_oc(expected_pin, &baseline, spec) {
            Ok(res) => {
                if matches!(res.status, OcApplyStatus::SkippedUnprivileged) {
                    tracing::warn!(
                        "OC write skipped for {} (insufficient privileges — run with tominer-oc-helper or elevated permissions)",
                        expected_pin.pci_bus_id
                    );
                }
                Ok(res)
            }
            Err(err) => {
                tracing::warn!(
                    "OC apply failed for {} — rolling back baseline: {err}",
                    expected_pin.pci_bus_id
                );
                if let Err(rb_err) = self.backend.rollback_device(&baseline) {
                    tracing::error!(
                        "OC rollback failed for {}: {rb_err}",
                        expected_pin.pci_bus_id
                    );
                }
                Err(err)
            }
        }
    }

    /// Applies a pinned fan duty change after verifying PCI/UUID identity.
    pub fn set_fan_duty_pinned(
        &mut self,
        expected_pin: &DevicePin,
        duty_pct: u8,
    ) -> Result<(), OcError> {
        if duty_pct > 100 {
            return Err(OcError::Validation(format!(
                "fan duty {duty_pct}% out of range (0..=100)"
            )));
        }
        self.verify_identity(expected_pin)?;
        if !self.baselines.contains_key(&expected_pin.pci_bus_id) {
            let baseline = self.backend.capture_baseline(expected_pin)?;
            self.baselines
                .insert(expected_pin.pci_bus_id.clone(), baseline);
            self.persist_baselines();
        }
        self.rolled_back = false;
        self.backend.set_fan_duty(expected_pin, duty_pct)
    }

    /// Checks all managed GPUs for external OC/memory-policy drift; returns PCIs that rolled back.
    pub fn check_external_drift(&mut self) -> Vec<PciBusId> {
        let pcis: Vec<PciBusId> = self.baselines.keys().cloned().collect();
        let mut drifted = Vec::new();
        for pci in pcis {
            let Some(baseline) = self.baselines.get(&pci).cloned() else {
                continue;
            };
            match self.backend.check_external_drift(&baseline.pin) {
                Ok(true) => {
                    tracing::warn!(
                        "external OC drift detected on {} — restoring baseline",
                        pci
                    );
                    let _ = self.backend.rollback_device(&baseline);
                    drifted.push(pci);
                }
                Ok(false) => {}
                Err(e) => {
                    tracing::debug!("external drift check skipped for {pci}: {e}");
                }
            }
        }
        drifted
    }

    /// Rolls back a single GPU by PCI bus ID.
    pub fn rollback_device(&mut self, pci: &PciBusId) -> Result<(), OcError> {
        if let Some(baseline) = self.baselines.remove(pci) {
            let res = self.backend.rollback_device(&baseline);
            self.persist_baselines();
            res
        } else {
            Ok(())
        }
    }

    /// Rolls back all GPUs whose baselines were captured by this controller.
    pub fn rollback_all(&mut self) -> Vec<(PciBusId, Result<(), OcError>)> {
        if self.rolled_back && self.baselines.is_empty() {
            return Vec::new();
        }
        let entries: Vec<(PciBusId, GpuBaselineSnapshot)> =
            self.baselines.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let mut results = Vec::with_capacity(entries.len());
        for (pci, baseline) in entries {
            let res = self.backend.rollback_device(&baseline);
            if let Err(ref e) = res {
                tracing::error!("OC rollback failed for {}: {e}", pci);
            }
            results.push((pci, res));
        }
        self.baselines.clear();
        self.rolled_back = true;
        self.remove_baseline_file();
        results
    }

    /// Returns the number of GPUs with captured baselines.
    pub fn active_baseline_count(&self) -> usize {
        self.baselines.len()
    }

    /// Recovers and rolls back baselines from `<state_dir>/oc-baseline.json` (used by `--gpu-reset-oc`).
    pub fn recover_from_state_dir(
        backend: &dyn OcBackend,
        state_dir: &Path,
    ) -> Result<usize, OcError> {
        let path = state_dir.join(OC_BASELINE_FILENAME);
        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err(OcError::Io(format!("read {}: {e}", path.display()))),
        };
        let lockfile: BaselineLockfile = serde_json::from_str(&raw)
            .map_err(|e| OcError::Io(format!("parse {}: {e}", path.display())))?;
        let mut restored = 0usize;
        for baseline in lockfile.devices.values() {
            backend.rollback_device(baseline)?;
            restored += 1;
        }
        let _ = fs::remove_file(&path);
        Ok(restored)
    }

    fn verify_identity(&self, expected: &DevicePin) -> Result<(), OcError> {
        let actual = self.backend.query_device_pin(&expected.pci_bus_id)?;
        if actual.pci_bus_id != expected.pci_bus_id {
            return Err(OcError::IdentityMismatch {
                expected_pci: expected.pci_bus_id.to_string(),
                actual_pci: actual.pci_bus_id.to_string(),
                expected_uuid: expected.uuid.clone(),
                actual_uuid: actual.uuid,
            });
        }
        if let (Some(exp_uuid), Some(act_uuid)) = (&expected.uuid, &actual.uuid) {
            if exp_uuid != act_uuid {
                return Err(OcError::IdentityMismatch {
                    expected_pci: expected.pci_bus_id.to_string(),
                    actual_pci: actual.pci_bus_id.to_string(),
                    expected_uuid: Some(exp_uuid.clone()),
                    actual_uuid: Some(act_uuid.clone()),
                });
            }
        }
        Ok(())
    }

    fn persist_baselines(&self) {
        let Some(ref path) = self.baseline_file else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let lockfile = BaselineLockfile {
            schema_version: 1,
            devices: self
                .baselines
                .iter()
                .map(|(k, v)| (k.as_str().to_string(), v.clone()))
                .collect(),
        };
        let Ok(bytes) = serde_json::to_vec_pretty(&lockfile) else {
            return;
        };
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        if let Ok(mut f) = opts.open(&tmp) {
            if f.write_all(&bytes).is_ok() && f.sync_all().is_ok() {
                let _ = fs::rename(&tmp, path);
            } else {
                let _ = fs::remove_file(&tmp);
            }
        }
    }

    fn remove_baseline_file(&self) {
        if let Some(ref path) = self.baseline_file {
            let _ = fs::remove_file(path);
        }
    }
}

impl Drop for OcController {
    fn drop(&mut self) {
        if !self.baselines.is_empty() {
            let _ = self.rollback_all();
        }
    }
}
