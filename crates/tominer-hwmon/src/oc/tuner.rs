//! Tier 2 isolated single-GPU stabilized roofline autotuner (`tominer tune`),
//! disk checkpointing, `exit 72` crash recovery + blacklisting, and transparent TOML emission.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;
use tominer_core::config::PowerLimit;
use tominer_core::types::{DeviceVendor, PciBusId};

use crate::oc::{GpuOcSpec, OcError};

/// Schema version for Tier 2 tuned TOML profiles and checkpoints.
pub const TUNER_SCHEMA_VERSION: u32 = 1;

/// Default allowed hashrate drop vs baseline (`3.0%`).
pub const DEFAULT_TUNE_LOSS_PCT: f64 = 3.0;
/// Minimum allowed `--loss` budget (`1.0%`).
pub const MIN_TUNE_LOSS_PCT: f64 = 1.0;
/// Maximum allowed `--loss` budget (`25.0%`).
pub const MAX_TUNE_LOSS_PCT: f64 = 25.0;

/// Validated configuration for an isolated single-GPU efficiency sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TuneConfig {
    pub device: String,
    pub loss_budget_pct: f64,
    pub step_secs: u64,
    pub temp_limit_c: f32,
    pub output_path: Option<PathBuf>,
    pub state_dir: PathBuf,
    pub allow_unmonitored: bool,
    pub apply: bool,
}

impl TuneConfig {
    /// Enforces documented `--loss`, `--step-secs`, and `--temp-limit` bounds.
    pub fn validate(&self) -> Result<(), OcError> {
        if !self.loss_budget_pct.is_finite()
            || !(MIN_TUNE_LOSS_PCT..=MAX_TUNE_LOSS_PCT).contains(&self.loss_budget_pct)
        {
            return Err(OcError::Validation(format!(
                "loss_budget_pct {}% out of range ({MIN_TUNE_LOSS_PCT}..={MAX_TUNE_LOSS_PCT})",
                self.loss_budget_pct
            )));
        }
        if !(15..=120).contains(&self.step_secs) {
            return Err(OcError::Validation(format!(
                "step_secs {}s out of range (15..=120)",
                self.step_secs
            )));
        }
        if !self.temp_limit_c.is_finite() || !(50.0..=95.0).contains(&self.temp_limit_c) {
            return Err(OcError::Validation(format!(
                "temp_limit_c {}°C out of range (50..=95)",
                self.temp_limit_c
            )));
        }
        Ok(())
    }
}

/// Stages of the Tier 2 stabilized roofline sweep state machine (Doc 04 §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuneStage {
    Preflight,
    Baseline,
    MemLockProbe,
    PowerVddcSweep,
    FineSweep,
    SoakVerify,
    EmitToml,
    Completed,
}

/// Static device capabilities supplied to the tuner state machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneDeviceMetadata {
    pub vendor: DeviceVendor,
    pub gpu_model: String,
    pub pci_vendor_device: String,
    pub pci_bus_id: PciBusId,
    pub driver_version: String,
    pub nominal_lcore_mhz: u32,
    pub nominal_power_w: u32,
    pub min_power_w: u32,
    pub supports_vddc_offset: bool,
    pub min_vddc_offset_mv: i32,
}

/// A single V/F/Power point evaluated during the sweep.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneCandidate {
    pub lcore_mhz: Option<u32>,
    pub lmem_mhz: Option<u32>,
    pub core_offset_mhz: Option<i32>,
    pub mem_offset_mhz: Option<i32>,
    pub vddc_offset_mv: Option<i32>,
    pub power_limit_w: Option<u32>,
    pub fan_target_c: Option<u8>,
}

impl TuneCandidate {
    pub fn to_oc_spec(&self) -> GpuOcSpec {
        GpuOcSpec {
            core_offset_mhz: self.core_offset_mhz,
            lcore_mhz: self.lcore_mhz,
            mem_offset_mhz: self.mem_offset_mhz,
            lmem_mhz: self.lmem_mhz,
            vddc_offset_mv: self.vddc_offset_mv,
            power_limit: self.power_limit_w.map(PowerLimit::Watts),
            fan_pct: None,
            fan_target_c: self.fan_target_c,
        }
    }
}

/// Stabilized measurement observed for a single trial step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepMeasurement {
    pub hashrate_hs: f64,
    pub power_w: Option<f32>,
    pub temperature_c: Option<f32>,
    pub pow_ref_errors: u64,
}

impl StepMeasurement {
    pub fn efficiency_hw(&self) -> Option<f64> {
        self.power_w
            .filter(|&w| w.is_finite() && w > 0.0)
            .map(|w| self.hashrate_hs / f64::from(w))
    }
}

/// Action emitted by [`TuneStateMachine::next_action`].
#[derive(Debug, Clone, PartialEq)]
pub enum TuneAction {
    VerifyPreflight,
    RunTrial {
        stage: TuneStage,
        candidate: TuneCandidate,
        settle_secs: u64,
        measure_secs: u64,
    },
    EmitProfile(TunedProfileToml),
    Done(TunedProfileToml),
}

/// Transparent human-readable Tier 2 tuned profile matching Doc 04 §5.2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedProfileToml {
    pub schema_version: u32,
    pub generated_at: String,
    pub miner_version: String,
    pub device: TunedDeviceSection,
    pub constraints: TunedConstraintsSection,
    pub baseline: TunedBaselineSection,
    pub winning_profile: TunedWinningProfileSection,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TunedDeviceSection {
    pub vendor: String,
    pub gpu_model: String,
    pub pci_vendor_device: String,
    pub pci_bus_id: String,
    pub driver_version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedConstraintsSection {
    pub loss_budget_pct: f64,
    pub temp_limit_c: f32,
    pub pow_ref_errors: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedBaselineSection {
    pub hashrate_hs: f64,
    pub power_w: f64,
    pub efficiency_hw: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedWinningProfileSection {
    pub lcore_mhz: u32,
    pub lmem_mhz: u32,
    pub core_offset_mhz: i32,
    pub mem_offset_mhz: i32,
    pub vddc_offset_mv: i32,
    pub power_limit_w: u32,
    pub fan_target_c: u8,
    pub measured_hashrate_hs: f64,
    pub measured_power_w: f64,
    pub measured_efficiency_hw: f64,
}

impl TunedProfileToml {
    /// Renders transparent, fleet-portable TOML matching Doc 04 §5.2.
    pub fn render_toml(&self) -> Result<String, OcError> {
        let body = toml::to_string_pretty(self)
            .map_err(|e| OcError::Io(format!("serialize tuned profile: {e}")))?;
        Ok(format!(
            "# Auto-generated by `tominer tune` — 100% offline, human-readable & fleet-portable\n{body}"
        ))
    }

    /// Converts the winning profile back into a [`GpuOcSpec`] for runtime loading.
    pub fn to_oc_spec(&self) -> GpuOcSpec {
        GpuOcSpec {
            core_offset_mhz: (self.winning_profile.core_offset_mhz != 0)
                .then_some(self.winning_profile.core_offset_mhz),
            lcore_mhz: (self.winning_profile.lcore_mhz > 0)
                .then_some(self.winning_profile.lcore_mhz),
            mem_offset_mhz: (self.winning_profile.mem_offset_mhz != 0)
                .then_some(self.winning_profile.mem_offset_mhz),
            lmem_mhz: (self.winning_profile.lmem_mhz > 0)
                .then_some(self.winning_profile.lmem_mhz),
            vddc_offset_mv: (self.winning_profile.vddc_offset_mv != 0)
                .then_some(self.winning_profile.vddc_offset_mv),
            power_limit: Some(PowerLimit::Watts(self.winning_profile.power_limit_w)),
            fan_pct: None,
            fan_target_c: Some(self.winning_profile.fan_target_c),
        }
    }
}

/// Disk-persisted checkpoint saved after every sweep step (`$STATE_DIR/tune-state-<pci>.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TuneCheckpoint {
    pub schema_version: u32,
    pub config: TuneConfig,
    pub device: TuneDeviceMetadata,
    pub miner_version: String,
    pub stage: TuneStage,
    pub baseline_candidate: TuneCandidate,
    pub baseline_measurement: Option<StepMeasurement>,
    pub best_candidate: TuneCandidate,
    pub best_measurement: Option<StepMeasurement>,
    pub active_candidate: Option<TuneCandidate>,
    pub blacklisted: Vec<TuneCandidate>,
    pub mem_probe_queue: Vec<u32>,
    pub mem_probe_idx: usize,
    pub locked_mem_mhz: Option<u32>,
    pub coarse_power_w: u32,
    pub coarse_vddc_mv: i32,
    pub fine_queue: Vec<TuneCandidate>,
    pub fine_idx: usize,
    pub emitted: Option<TunedProfileToml>,
}

/// Returns the checkpoint path `<state_dir>/tune-state-<pci_sanitized>.json`.
pub fn checkpoint_path(state_dir: &Path, pci: &PciBusId) -> PathBuf {
    let sanitized = pci.as_str().replace(':', "_");
    state_dir.join(format!("tune-state-{sanitized}.json"))
}

/// Returns the default output profile path `<state_dir>/tuned/<vendor>_<device>_<pci>.toml`.
pub fn default_tuned_output_path(state_dir: &Path, dev: &TuneDeviceMetadata) -> PathBuf {
    let pci_s = dev.pci_bus_id.as_str().replace(':', "_");
    let dev_s = dev.pci_vendor_device.replace(':', "_");
    state_dir
        .join("tuned")
        .join(format!("{}_{}_{}.toml", dev.vendor, dev_s, pci_s))
}

/// Stabilized roofline single-GPU efficiency sweep state machine with crash recovery.
pub struct TuneStateMachine {
    state: TuneCheckpoint,
}

impl TuneStateMachine {
    /// Initializes a new sweep state machine after validating `config`.
    pub fn new(
        config: TuneConfig,
        device: TuneDeviceMetadata,
        miner_version: impl Into<String>,
    ) -> Result<Self, OcError> {
        config.validate()?;
        let mem_probe_queue = match device.vendor {
            DeviceVendor::Nvidia => vec![405, 810],
            DeviceVendor::Amd => vec![500, 675],
        };
        let baseline_candidate = TuneCandidate {
            lcore_mhz: Some(device.nominal_lcore_mhz),
            lmem_mhz: None,
            core_offset_mhz: None,
            mem_offset_mhz: None,
            vddc_offset_mv: None,
            power_limit_w: Some(device.nominal_power_w),
            fan_target_c: Some(65),
        };
        let coarse_power_w = device.nominal_power_w;

        Ok(Self {
            state: TuneCheckpoint {
                schema_version: TUNER_SCHEMA_VERSION,
                config,
                device,
                miner_version: miner_version.into(),
                stage: TuneStage::Preflight,
                baseline_candidate: baseline_candidate.clone(),
                baseline_measurement: None,
                best_candidate: baseline_candidate,
                best_measurement: None,
                active_candidate: None,
                blacklisted: Vec::new(),
                mem_probe_queue,
                mem_probe_idx: 0,
                locked_mem_mhz: None,
                coarse_power_w,
                coarse_vddc_mv: 0,
                fine_queue: Vec::new(),
                fine_idx: 0,
                emitted: None,
            },
        })
    }

    /// Resumes a sweep from an existing checkpoint file on disk.
    pub fn load_checkpoint(path: &Path) -> Result<Self, OcError> {
        let raw = fs::read_to_string(path)
            .map_err(|e| OcError::Io(format!("read tune checkpoint '{}': {e}", path.display())))?;
        let state: TuneCheckpoint = serde_json::from_str(&raw)
            .map_err(|e| OcError::Io(format!("parse tune checkpoint '{}': {e}", path.display())))?;
        if state.schema_version != TUNER_SCHEMA_VERSION {
            return Err(OcError::Validation(format!(
                "unsupported tune checkpoint schema {}",
                state.schema_version
            )));
        }
        Ok(Self { state })
    }

    /// Atomically persists the current sweep state to `<state_dir>/tune-state-<pci>.json`.
    pub fn save_checkpoint(&self) -> Result<PathBuf, OcError> {
        fs::create_dir_all(&self.state.config.state_dir)
            .map_err(|e| OcError::Io(format!("create state_dir: {e}")))?;
        let final_path = checkpoint_path(&self.state.config.state_dir, &self.state.device.pci_bus_id);
        let tmp_path = final_path.with_extension(format!("json.tmp.{}", std::process::id()));
        let bytes = serde_json::to_vec_pretty(&self.state)
            .map_err(|e| OcError::Io(format!("serialize tune checkpoint: {e}")))?;
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(|e| OcError::Io(format!("open tmp checkpoint: {e}")))?;
        f.write_all(&bytes)
            .and_then(|_| f.sync_all())
            .map_err(|e| OcError::Io(format!("write tmp checkpoint: {e}")))?;
        drop(f);
        fs::rename(&tmp_path, &final_path)
            .map_err(|e| OcError::Io(format!("rename checkpoint: {e}")))?;
        Ok(final_path)
    }

    pub fn stage(&self) -> TuneStage {
        self.state.stage
    }

    pub fn blacklisted(&self) -> &[TuneCandidate] {
        &self.state.blacklisted
    }

    pub fn best_candidate(&self) -> &TuneCandidate {
        &self.state.best_candidate
    }

    /// Completes preflight verification (requires temperature & power telemetry unless `--allow-unmonitored`).
    pub fn complete_preflight(
        &mut self,
        has_temp_and_power: bool,
    ) -> Result<(), OcError> {
        if self.state.stage != TuneStage::Preflight {
            return Ok(());
        }
        if !has_temp_and_power && !self.state.config.allow_unmonitored {
            return Err(OcError::Validation(
                "required temperature/power telemetry unavailable for tune (pass --allow-unmonitored to override)"
                    .into(),
            ));
        }
        self.state.stage = TuneStage::Baseline;
        self.state.active_candidate = Some(self.state.baseline_candidate.clone());
        Ok(())
    }

    /// Returns the next action the `tune` orchestrator should execute.
    pub fn next_action(&mut self) -> TuneAction {
        match self.state.stage {
            TuneStage::Preflight => TuneAction::VerifyPreflight,
            TuneStage::Baseline => {
                let cand = self.state.baseline_candidate.clone();
                self.state.active_candidate = Some(cand.clone());
                TuneAction::RunTrial {
                    stage: TuneStage::Baseline,
                    candidate: cand,
                    settle_secs: 20,
                    measure_secs: self.state.config.step_secs,
                }
            }
            TuneStage::MemLockProbe => {
                let cand = self.build_mem_probe_candidate();
                self.state.active_candidate = Some(cand.clone());
                TuneAction::RunTrial {
                    stage: TuneStage::MemLockProbe,
                    candidate: cand,
                    settle_secs: 5,
                    measure_secs: self.state.config.step_secs,
                }
            }
            TuneStage::PowerVddcSweep => {
                let cand = self.next_coarse_candidate();
                self.state.active_candidate = Some(cand.clone());
                TuneAction::RunTrial {
                    stage: TuneStage::PowerVddcSweep,
                    candidate: cand,
                    settle_secs: 5,
                    measure_secs: self.state.config.step_secs,
                }
            }
            TuneStage::FineSweep => {
                while self.state.fine_idx < self.state.fine_queue.len() {
                    let cand = self.state.fine_queue[self.state.fine_idx].clone();
                    if !self.is_blacklisted(&cand) {
                        self.state.active_candidate = Some(cand.clone());
                        return TuneAction::RunTrial {
                            stage: TuneStage::FineSweep,
                            candidate: cand,
                            settle_secs: 5,
                            measure_secs: self.state.config.step_secs,
                        };
                    }
                    self.state.fine_idx += 1;
                }
                self.state.stage = TuneStage::SoakVerify;
                self.next_action()
            }
            TuneStage::SoakVerify => {
                let cand = self.state.best_candidate.clone();
                self.state.active_candidate = Some(cand.clone());
                TuneAction::RunTrial {
                    stage: TuneStage::SoakVerify,
                    candidate: cand,
                    settle_secs: 5,
                    measure_secs: 60,
                }
            }
            TuneStage::EmitToml => {
                let profile = self.build_toml_profile();
                self.state.emitted = Some(profile.clone());
                TuneAction::EmitProfile(profile)
            }
            TuneStage::Completed => {
                let profile = self
                    .state
                    .emitted
                    .clone()
                    .unwrap_or_else(|| self.build_toml_profile());
                TuneAction::Done(profile)
            }
        }
    }

    /// Feeds a completed trial measurement into the state machine and advances stage transitions.
    pub fn record_measurement(&mut self, meas: StepMeasurement) -> Result<(), OcError> {
        match self.state.stage {
            TuneStage::Preflight => {
                return Err(OcError::Validation("cannot record measurement before preflight".into()));
            }
            TuneStage::Baseline => {
                if meas.pow_ref_errors > 0 || meas.hashrate_hs <= 0.0 {
                    return Err(OcError::Backend(
                        "baseline measurement failed pow_ref or produced 0 H/s".into(),
                    ));
                }
                self.state.baseline_measurement = Some(meas.clone());
                self.state.best_measurement = Some(meas);
                self.state.stage = TuneStage::MemLockProbe;
                self.state.mem_probe_idx = 0;
            }
            TuneStage::MemLockProbe => {
                let cand = self
                    .state
                    .active_candidate
                    .clone()
                    .unwrap_or_else(|| self.build_mem_probe_candidate());
                if self.passes_constraints(&meas) {
                    self.state.locked_mem_mhz = cand.lmem_mhz;
                    self.maybe_update_best(&cand, &meas);
                    self.prepare_first_coarse_step();
                    self.state.stage = TuneStage::PowerVddcSweep;
                } else {
                    self.state.blacklisted.push(cand);
                    self.state.mem_probe_idx += 1;
                    if self.state.mem_probe_idx >= self.state.mem_probe_queue.len() {
                        // Fallback to stock memory clock if all low-mem locks lose > budget.
                        self.state.locked_mem_mhz = None;
                        self.prepare_first_coarse_step();
                        self.state.stage = TuneStage::PowerVddcSweep;
                    }
                }
            }
            TuneStage::PowerVddcSweep => {
                let cand = self
                    .state
                    .active_candidate
                    .clone()
                    .unwrap_or_else(|| self.next_coarse_candidate());
                if self.passes_constraints(&meas) {
                    self.maybe_update_best(&cand, &meas);
                    if !self.advance_coarse_step() {
                        self.build_fine_queue();
                        self.state.stage = TuneStage::FineSweep;
                    }
                } else {
                    self.state.blacklisted.push(cand);
                    self.build_fine_queue();
                    self.state.stage = TuneStage::FineSweep;
                }
            }
            TuneStage::FineSweep => {
                if let Some(cand) = self.state.active_candidate.clone() {
                    if self.passes_constraints(&meas) {
                        self.maybe_update_best(&cand, &meas);
                    } else {
                        self.state.blacklisted.push(cand);
                    }
                }
                self.state.fine_idx += 1;
                if self.state.fine_idx >= self.state.fine_queue.len() {
                    self.state.stage = TuneStage::SoakVerify;
                }
            }
            TuneStage::SoakVerify => {
                if self.passes_constraints(&meas) {
                    let best = self.state.best_candidate.clone();
                    self.state.best_measurement = Some(meas);
                    self.state.best_candidate = best;
                    self.state.stage = TuneStage::EmitToml;
                } else {
                    // Soak failed: blacklist candidate and fall back to safe baseline.
                    let failed = self.state.best_candidate.clone();
                    self.state.blacklisted.push(failed);
                    self.state.best_candidate = self.state.baseline_candidate.clone();
                    self.state.best_measurement = self.state.baseline_measurement.clone();
                    self.state.stage = TuneStage::EmitToml;
                }
            }
            TuneStage::EmitToml | TuneStage::Completed => {}
        }
        self.state.active_candidate = None;
        Ok(())
    }

    /// Marks the profile emission step complete.
    pub fn mark_completed(&mut self) {
        self.state.stage = TuneStage::Completed;
    }

    /// Recovers cleanly after an isolated trial subprocess crash (`exit 72` / watchdog timeout):
    /// blacklists the unstable point and transitions cleanly from the previous safe step.
    pub fn recover_from_fault(&mut self) -> Result<(), OcError> {
        if let Some(failed) = self.state.active_candidate.take() {
            if !self.is_blacklisted(&failed) {
                self.state.blacklisted.push(failed);
            }
        }

        match self.state.stage {
            TuneStage::Baseline => {
                return Err(OcError::Backend(
                    "baseline trial crashed (exit 72); cannot safely tune".into(),
                ));
            }
            TuneStage::MemLockProbe => {
                self.state.mem_probe_idx += 1;
                if self.state.mem_probe_idx >= self.state.mem_probe_queue.len() {
                    self.state.locked_mem_mhz = None;
                    self.prepare_first_coarse_step();
                    self.state.stage = TuneStage::PowerVddcSweep;
                }
            }
            TuneStage::PowerVddcSweep => {
                // Coarse boundary found via crash -> switch to fine sweep around last safe point.
                self.build_fine_queue();
                self.state.stage = TuneStage::FineSweep;
            }
            TuneStage::FineSweep => {
                self.state.fine_idx += 1;
                if self.state.fine_idx >= self.state.fine_queue.len() {
                    self.state.stage = TuneStage::SoakVerify;
                }
            }
            TuneStage::SoakVerify => {
                self.state.best_candidate = self.state.baseline_candidate.clone();
                self.state.best_measurement = self.state.baseline_measurement.clone();
                self.state.stage = TuneStage::EmitToml;
            }
            TuneStage::Preflight | TuneStage::EmitToml | TuneStage::Completed => {}
        }

        Ok(())
    }

    fn passes_constraints(&self, meas: &StepMeasurement) -> bool {
        if meas.pow_ref_errors > 0 {
            return false;
        }
        if let Some(temp) = meas.temperature_c {
            if temp >= self.state.config.temp_limit_c {
                return false;
            }
        } else if !self.state.config.allow_unmonitored {
            return false;
        }
        let Some(ref base) = self.state.baseline_measurement else {
            return false;
        };
        let floor = base.hashrate_hs * (1.0 - self.state.config.loss_budget_pct / 100.0);
        meas.hashrate_hs >= floor
    }

    fn maybe_update_best(&mut self, cand: &TuneCandidate, meas: &StepMeasurement) {
        let replace = match (&self.state.best_measurement, meas.efficiency_hw()) {
            (Some(best_m), Some(new_eff)) => match best_m.efficiency_hw() {
                Some(best_eff) => new_eff > best_eff,
                None => true,
            },
            (None, _) => true,
            (Some(best_m), None) => meas.hashrate_hs > best_m.hashrate_hs,
        };
        if replace {
            self.state.best_candidate = cand.clone();
            self.state.best_measurement = Some(meas.clone());
        }
    }

    fn is_blacklisted(&self, cand: &TuneCandidate) -> bool {
        self.state.blacklisted.contains(cand)
    }

    fn build_mem_probe_candidate(&self) -> TuneCandidate {
        let mhz = self
            .state
            .mem_probe_queue
            .get(self.state.mem_probe_idx)
            .copied();
        TuneCandidate {
            lcore_mhz: Some(self.state.device.nominal_lcore_mhz),
            lmem_mhz: mhz,
            core_offset_mhz: None,
            mem_offset_mhz: None,
            vddc_offset_mv: None,
            power_limit_w: Some(self.state.device.nominal_power_w),
            fan_target_c: Some(65),
        }
    }

    fn prepare_first_coarse_step(&mut self) {
        self.state.coarse_power_w = self
            .state
            .device
            .nominal_power_w
            .saturating_sub(15)
            .max(self.state.device.min_power_w);
        self.state.coarse_vddc_mv = if self.state.device.supports_vddc_offset {
            -25_i32.max(self.state.device.min_vddc_offset_mv)
        } else {
            0
        };
    }

    fn next_coarse_candidate(&self) -> TuneCandidate {
        TuneCandidate {
            lcore_mhz: Some(self.state.device.nominal_lcore_mhz),
            lmem_mhz: self.state.locked_mem_mhz,
            core_offset_mhz: None,
            mem_offset_mhz: None,
            vddc_offset_mv: (self.state.coarse_vddc_mv < 0).then_some(self.state.coarse_vddc_mv),
            power_limit_w: Some(self.state.coarse_power_w),
            fan_target_c: Some(65),
        }
    }

    fn advance_coarse_step(&mut self) -> bool {
        let mut advanced = false;
        if self.state.coarse_power_w > self.state.device.min_power_w {
            self.state.coarse_power_w = self
                .state
                .coarse_power_w
                .saturating_sub(15)
                .max(self.state.device.min_power_w);
            advanced = true;
        }
        if self.state.device.supports_vddc_offset
            && self.state.coarse_vddc_mv > self.state.device.min_vddc_offset_mv
        {
            self.state.coarse_vddc_mv = (self.state.coarse_vddc_mv - 25)
                .max(self.state.device.min_vddc_offset_mv);
            advanced = true;
        }
        advanced
    }

    fn build_fine_queue(&mut self) {
        let best = self.state.best_candidate.clone();
        let best_pwr = best
            .power_limit_w
            .unwrap_or(self.state.device.nominal_power_w);
        let best_vddc = best.vddc_offset_mv.unwrap_or(0);
        let best_lcore = best.lcore_mhz.unwrap_or(self.state.device.nominal_lcore_mhz);

        let mut queue = Vec::new();
        // Bisect 5 W steps around best power.
        if best_pwr >= self.state.device.min_power_w + 5 {
            let mut c = best.clone();
            c.power_limit_w = Some(best_pwr - 5);
            queue.push(c);
        }
        // Bisect 10 mV steps around best undervolt.
        if self.state.device.supports_vddc_offset
            && best_vddc - 10 >= self.state.device.min_vddc_offset_mv
        {
            let mut c = best.clone();
            c.vddc_offset_mv = Some(best_vddc - 10);
            queue.push(c);
        }
        // Fine ±45 MHz locked core steps.
        if best_lcore > 45 {
            let mut c = best.clone();
            c.lcore_mhz = Some(best_lcore - 45);
            queue.push(c);
        }
        {
            let mut c = best;
            c.lcore_mhz = Some(best_lcore + 45);
            queue.push(c);
        }

        self.state.fine_queue = queue;
        self.state.fine_idx = 0;
    }

    fn build_toml_profile(&self) -> TunedProfileToml {
        let generated_at = OffsetDateTime::now_utc()
            .format(&Rfc3339)
            .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string());
        let base_m = self
            .state
            .baseline_measurement
            .clone()
            .unwrap_or(StepMeasurement {
                hashrate_hs: 0.0,
                power_w: Some(self.state.device.nominal_power_w as f32),
                temperature_c: None,
                pow_ref_errors: 0,
            });
        let win_m = self
            .state
            .best_measurement
            .clone()
            .unwrap_or_else(|| base_m.clone());

        let base_pwr = f64::from(base_m.power_w.unwrap_or(0.0));
        let win_pwr = f64::from(win_m.power_w.unwrap_or(0.0));
        let best = &self.state.best_candidate;

        TunedProfileToml {
            schema_version: TUNER_SCHEMA_VERSION,
            generated_at,
            miner_version: self.state.miner_version.clone(),
            device: TunedDeviceSection {
                vendor: self.state.device.vendor.to_string(),
                gpu_model: self.state.device.gpu_model.clone(),
                pci_vendor_device: self.state.device.pci_vendor_device.clone(),
                pci_bus_id: self.state.device.pci_bus_id.to_string(),
                driver_version: self.state.device.driver_version.clone(),
            },
            constraints: TunedConstraintsSection {
                loss_budget_pct: self.state.config.loss_budget_pct,
                temp_limit_c: self.state.config.temp_limit_c,
                pow_ref_errors: win_m.pow_ref_errors,
            },
            baseline: TunedBaselineSection {
                hashrate_hs: base_m.hashrate_hs,
                power_w: base_pwr,
                efficiency_hw: base_m.efficiency_hw().unwrap_or(0.0),
            },
            winning_profile: TunedWinningProfileSection {
                lcore_mhz: best
                    .lcore_mhz
                    .unwrap_or(self.state.device.nominal_lcore_mhz),
                lmem_mhz: best.lmem_mhz.unwrap_or(0),
                core_offset_mhz: best.core_offset_mhz.unwrap_or(0),
                mem_offset_mhz: best.mem_offset_mhz.unwrap_or(0),
                vddc_offset_mv: best.vddc_offset_mv.unwrap_or(0),
                power_limit_w: best
                    .power_limit_w
                    .unwrap_or(self.state.device.nominal_power_w),
                fan_target_c: best.fan_target_c.unwrap_or(65),
                measured_hashrate_hs: win_m.hashrate_hs,
                measured_power_w: win_pwr,
                measured_efficiency_hw: win_m.efficiency_hw().unwrap_or(0.0),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_meta() -> TuneDeviceMetadata {
        TuneDeviceMetadata {
            vendor: DeviceVendor::Nvidia,
            gpu_model: "NVIDIA GeForce RTX 4080".into(),
            pci_vendor_device: "10de:2704".into(),
            pci_bus_id: PciBusId::parse("01:00.0").unwrap(),
            driver_version: "565.57.01".into(),
            nominal_lcore_mhz: 2355,
            nominal_power_w: 300,
            min_power_w: 200,
            supports_vddc_offset: true,
            min_vddc_offset_mv: -150,
        }
    }

    #[test]
    fn tuner_state_machine_checkpoint_crash_recovery_and_toml_emission() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = TuneConfig {
            device: "0".into(),
            loss_budget_pct: 3.0,
            step_secs: 30,
            temp_limit_c: 85.0,
            output_path: None,
            state_dir: dir.path().to_path_buf(),
            allow_unmonitored: false,
            apply: false,
        };
        let mut sm = TuneStateMachine::new(cfg, sample_meta(), "0.1.0").unwrap();
        sm.complete_preflight(true).unwrap();

        // 1. Baseline step
        assert!(matches!(sm.next_action(), TuneAction::RunTrial { stage: TuneStage::Baseline, .. }));
        sm.record_measurement(StepMeasurement {
            hashrate_hs: 412.0,
            power_w: Some(298.0),
            temperature_c: Some(66.0),
            pow_ref_errors: 0,
        })
        .unwrap();

        // 2. MemLockProbe -> 405 MHz passes within 3% budget
        let action = sm.next_action();
        assert!(matches!(action, TuneAction::RunTrial { stage: TuneStage::MemLockProbe, .. }));
        sm.record_measurement(StepMeasurement {
            hashrate_hs: 408.0,
            power_w: Some(265.0),
            temperature_c: Some(62.0),
            pow_ref_errors: 0,
        })
        .unwrap();

        // 3. First PowerVddcSweep step succeeds and improves H/W
        let action = sm.next_action();
        assert!(matches!(action, TuneAction::RunTrial { stage: TuneStage::PowerVddcSweep, .. }));
        sm.record_measurement(StepMeasurement {
            hashrate_hs: 405.0,
            power_w: Some(240.0),
            temperature_c: Some(60.0),
            pow_ref_errors: 0,
        })
        .unwrap();

        // 4. Next PowerVddcSweep step triggers simulated exit 72 crash -> save checkpoint, reload, recover!
        let _crash_trial = sm.next_action();
        let cp_path = sm.save_checkpoint().unwrap();

        let mut recovered = TuneStateMachine::load_checkpoint(&cp_path).unwrap();
        recovered.recover_from_fault().unwrap();
        assert_eq!(recovered.blacklisted().len(), 1);
        assert_eq!(recovered.stage(), TuneStage::FineSweep);

        // Drain FineSweep cleanly
        loop {
            match recovered.next_action() {
                TuneAction::RunTrial {
                    stage: TuneStage::FineSweep,
                    ..
                } => {
                    recovered
                        .record_measurement(StepMeasurement {
                            hashrate_hs: 403.5,
                            power_w: Some(225.0),
                            temperature_c: Some(58.0),
                            pow_ref_errors: 0,
                        })
                        .unwrap();
                }
                TuneAction::RunTrial {
                    stage: TuneStage::SoakVerify,
                    ..
                } => {
                    recovered
                        .record_measurement(StepMeasurement {
                            hashrate_hs: 403.5,
                            power_w: Some(225.0),
                            temperature_c: Some(58.0),
                            pow_ref_errors: 0,
                        })
                        .unwrap();
                    break;
                }
                other => panic!("unexpected action: {other:?}"),
            }
        }

        let TuneAction::EmitProfile(profile) = recovered.next_action() else {
            panic!("expected EmitProfile");
        };
        let toml_text = profile.render_toml().unwrap();
        assert!(toml_text.contains("schema_version = 1"));
        assert!(toml_text.contains("[winning_profile]"));
        assert!(toml_text.contains("lmem_mhz = 405"));
        assert!(toml_text.contains("measured_efficiency_hw"));
    }
}
