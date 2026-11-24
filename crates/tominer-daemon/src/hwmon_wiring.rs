//! Shared `tominer-hwmon` wiring for both shared-worker and `--isolate-gpus` broker modes:
//! - Unprivileged `GpuSensorSampler` (`2 s` cadence, strict `null` on missing sensors)
//! - `10 s` `SafetyLoop` (`PauseReason::Thermal` & `PauseReason::Schedule`, closed-loop fan)
//! - `PresetCatalog` + `--oc-dry-run` table + opt-in `OcController` with guaranteed `rollback_all()`

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arc_swap::ArcSwap;
use tominer_api::{ControlError, OcApplyResponse};
use tominer_core::config::{
    OverlayFanSetting, OverlayGpuOc, PowerLimit, ResolvedConfig, ResolvedGpuOverride,
};
use tominer_core::exit_codes::EXIT_OK;
use tominer_core::pause_mask::RigPauseTable;
use tominer_core::schedule::GpuSchedule;
use tominer_core::types::{GpuRuntimeSnapshot, PciBusId, RigRuntimeSnapshot};
use tominer_hwmon::{
    format_dry_run_table, resolve_oc_plans, DevicePin, EmergencyShutdownTrigger, GpuOcSpec,
    GpuSafetyPolicy, GpuSensorSampler, GpuTelemetrySnapshot, InProcessOcBackend, InProcessOcConfig,
    OcApplyStatus, OcBackend, OcController, OcProfileSpec, PresetCatalog, PresetTargetDevice,
    ResolvedGpuOcPlan, RigSensorSnapshot, SafetyLoop, SafetyTickOutcome, SamplerConfig,
    TunedProfileToml, DEFAULT_FAN_MAX_PCT, DEFAULT_FAN_MIN_PCT, SAMPLER_POLL_INTERVAL,
};
#[cfg(any(unix, windows))]
use tominer_hwmon::OcHelperClient;
use tominer_stratum::PoolManagerHandle;

/// Starts the unprivileged `GpuSensorSampler` (`2 s` cadence, or disabled if `--gpu-sensors-disable`).
pub fn start_sensor_sampler(
    cfg: &ResolvedConfig,
    pcis: &[PciBusId],
) -> std::io::Result<GpuSensorSampler> {
    let sampler_cfg = SamplerConfig {
        disabled: cfg.gpu_sensors_disable,
        disable_amd: cfg.disable_gpu_amd,
        disable_nvidia: cfg.disable_gpu_nvidia,
        target_pcis: pcis.to_vec(),
        drm_sysfs_root: None,
        poll_interval: SAMPLER_POLL_INTERVAL,
    };
    GpuSensorSampler::start(sampler_cfg)
}

/// Syncs `RigSensorSnapshot` into `RigRuntimeSnapshot`, preserving strict `null` for missing sensors.
pub fn sync_sensors_into_snapshot(
    snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>,
    sensor_snap: &RigSensorSnapshot,
) {
    snapshot.rcu(|cur| {
        let mut next = (**cur).clone();
        let mut total_power_w = 0.0_f64;
        let mut any_power = false;

        for gpu in &mut next.gpus {
            let sensors = sensor_snap
                .get_by_pci(gpu.pci_bus_id.as_str())
                .map(GpuTelemetrySnapshot::to_core_sensors)
                .unwrap_or_default();

            gpu.hashrate_per_watt = sensors
                .power_w
                .filter(|&w| w.is_finite() && w > 0.0)
                .map(|w| gpu.hashrate / w);

            if let Some(w) = sensors.power_w.filter(|&w| w.is_finite() && w >= 0.0) {
                total_power_w += w;
                any_power = true;
            }
            gpu.sensors = sensors;
        }

        next.power_w = any_power.then_some(total_power_w);
        next.hashrate_per_watt = next
            .power_w
            .filter(|&w| w.is_finite() && w > 0.0)
            .map(|w| next.hashrate / w);
        next
    });
}

/// Resolves per-GPU OC plans from `PresetCatalog`, CLI/config overrides, `[[gpu]]` TOML overrides,
/// Tier-2 tuned profiles (`<state_dir>/tuned/*.toml`), and API overlay OC.
pub fn resolve_gpu_oc_plans(
    cfg: &ResolvedConfig,
    gpus: &[GpuRuntimeSnapshot],
    cwd: &Path,
) -> Result<(Vec<ResolvedGpuOcPlan>, BTreeMap<PciBusId, GpuOcSpec>), String> {
    let (catalog, _source) = PresetCatalog::load(cfg.oc_config.as_deref(), cwd)
        .map_err(|e| format!("failed to load OC presets catalog: {e}"))?;

    let global_profile = match cfg.oc_profile.as_deref() {
        Some(raw) => Some(
            OcProfileSpec::parse(raw)
                .map_err(|e| format!("invalid --oc-profile '{raw}': {e}"))?,
        ),
        None => None,
    };

    let mut targets = Vec::with_capacity(gpus.len());
    for (idx, gpu) in gpus.iter().enumerate() {
        let gpu_ov = find_gpu_override(cfg, gpu.id, &gpu.pci_bus_id);
        let manual = build_manual_oc_spec(cfg, idx, gpu.id, &gpu.pci_bus_id);
        let tier2_tuned = load_tier2_tuned_profile(&cfg.state_dir, &gpu.pci_bus_id);
        let hw = GpuSensorSampler::query_hardware_info_once(&gpu.pci_bus_id);
        let pci_vendor_device = hw
            .pci_vendor_device
            .unwrap_or_else(|| read_pci_vendor_device_pair(&gpu.pci_bus_id));
        targets.push(PresetTargetDevice {
            gpu_id: gpu.id,
            pci_bus_id: gpu.pci_bus_id.clone(),
            vendor: gpu.vendor,
            arch_tag: gpu.arch.clone(),
            pci_vendor_device,
            manual_override: (manual.has_hardware_oc()
                || manual.fan_pct.is_some()
                || manual.fan_target_c.is_some())
            .then_some(manual),
            per_gpu_oc_profile: gpu_ov.and_then(|o| o.oc_profile.clone()),
            tier2_tuned,
        });
    }

    let plans = resolve_oc_plans(&targets, &catalog, global_profile.as_ref())
        .map_err(|e| format!("failed to resolve OC plans: {e}"))?;

    let mut spec_map = BTreeMap::new();
    for plan in &plans {
        spec_map.insert(plan.pci_bus_id.clone(), plan.spec.clone());
    }

    Ok((plans, spec_map))
}

/// Builds `GpuSafetyPolicy` entries for each active GPU, merging global CLI/TOML settings,
/// per-GPU `[[gpu]]` TOML overrides, resolved `presets.toml`/Tier-2 OC fan settings,
/// `config.overlay.json` fan settings, and queried hardware fan counts.
pub fn build_safety_policies(
    cfg: &ResolvedConfig,
    gpus: &[GpuRuntimeSnapshot],
    specs: &BTreeMap<PciBusId, GpuOcSpec>,
) -> Vec<GpuSafetyPolicy> {
    gpus.iter()
        .enumerate()
        .map(|(idx, gpu)| {
            let gpu_ov = find_gpu_override(cfg, gpu.id, &gpu.pci_bus_id);
            let spec = specs.get(&gpu.pci_bus_id);
            let has_core_oc = spec.is_some_and(GpuOcSpec::has_core_oc);

            let mut fan_pct = cfg
                .gpu_fan
                .as_ref()
                .and_then(|s| s.get_for_index(idx).copied());
            let mut fan_target_c = cfg
                .gpu_fan_target
                .as_ref()
                .and_then(|s| s.get_for_index(idx).copied());
            let mut fan_min_pct = cfg
                .gpu_fan_min
                .get_for_index(idx)
                .copied()
                .unwrap_or(DEFAULT_FAN_MIN_PCT);
            let mut fan_max_pct = cfg
                .gpu_fan_max
                .get_for_index(idx)
                .copied()
                .unwrap_or(DEFAULT_FAN_MAX_PCT);
            let mut temp_stop_c = cfg
                .gpu_temp_stop
                .as_ref()
                .and_then(|s| s.get_for_index(idx).copied());
            let mut temp_start_c = cfg
                .gpu_temp_start
                .as_ref()
                .and_then(|s| s.get_for_index(idx).copied());
            let mut schedule = cfg
                .schedule
                .get_for_index(idx)
                .cloned()
                .unwrap_or_else(GpuSchedule::always_active);

            if let Some(ov) = gpu_ov {
                if let Some(v) = ov.fan_pct {
                    fan_pct = Some(v);
                }
                if let Some(v) = ov.fan_target_c {
                    fan_target_c = Some(v);
                }
                if let Some(v) = ov.fan_min_pct {
                    fan_min_pct = v;
                }
                if let Some(v) = ov.fan_max_pct {
                    fan_max_pct = v;
                }
                if let Some(v) = ov.temp_stop_c {
                    temp_stop_c = Some(v);
                }
                if let Some(v) = ov.temp_start_c {
                    temp_start_c = Some(v);
                }
                if let Some(ref s) = ov.schedule {
                    schedule = s.clone();
                }
            }

            // Propagate fan target / static fan from resolved OC plan (`presets.toml`, Tier-2 tuned,
            // or merged manual spec) when no explicit fan control was configured above.
            if let Some(sp) = spec {
                if fan_pct.is_none() && fan_target_c.is_none() {
                    if let Some(pct) = sp.fan_pct {
                        fan_pct = Some(pct);
                    } else if let Some(tc) = sp.fan_target_c {
                        fan_target_c = Some(tc);
                    }
                }
            }

            // Apply runtime API overlay fan settings (`Fixed` or `Auto { target_c, min_pct, max_pct }`).
            if let Some(ov_fan) = cfg
                .active_overlay_oc
                .as_ref()
                .and_then(|m| m.get(gpu.pci_bus_id.as_str()))
                .and_then(|o| o.fan.as_ref())
            {
                match ov_fan {
                    OverlayFanSetting::Fixed(pct) => {
                        fan_pct = Some(*pct);
                        fan_target_c = None;
                    }
                    OverlayFanSetting::Auto {
                        target_c,
                        min_pct,
                        max_pct,
                    } => {
                        fan_pct = None;
                        if let Some(tc) = target_c {
                            fan_target_c = Some(*tc);
                        }
                        if let Some(lo) = min_pct {
                            fan_min_pct = *lo;
                        }
                        if let Some(hi) = max_pct {
                            fan_max_pct = *hi;
                        }
                    }
                }
            }

            let hw = GpuSensorSampler::query_hardware_info_once(&gpu.pci_bus_id);
            let num_fans = hw
                .num_fans
                .map(|n| n.min(u8::MAX as u32) as u8)
                .unwrap_or(2);

            GpuSafetyPolicy {
                gpu_id: gpu.id,
                pci_bus_id: gpu.pci_bus_id.clone(),
                retired: false,
                fan_pct,
                fan_target_c,
                fan_min_pct,
                fan_max_pct,
                num_fans,
                temp_stop_c,
                temp_start_c,
                strict_thermals: cfg.strict_thermals,
                shutdown_temperature_c: cfg.shutdown_temperature_c,
                schedule,
                timezone: cfg.timezone,
                core_delay_secs: cfg.gpu_core_delay_secs,
                has_core_oc,
            }
        })
        .collect()
}

/// Constructs and validates the `10 s` [`SafetyLoop`].
pub fn init_safety_loop(
    cfg: &ResolvedConfig,
    gpus: &[GpuRuntimeSnapshot],
    specs: &BTreeMap<PciBusId, GpuOcSpec>,
    pause_table: Arc<RigPauseTable>,
    initial_sensors: Option<&RigSensorSnapshot>,
) -> Result<SafetyLoop, String> {
    let policies = build_safety_policies(cfg, gpus, specs);
    let mut safety = SafetyLoop::new(pause_table, policies)
        .map_err(|e| format!("invalid thermal/fan/schedule policy: {e}"))?;
    safety
        .validate_startup(initial_sensors)
        .map_err(|e| format!("safety startup check failed: {e}"))?;
    Ok(safety)
}

/// Active OC controller + device pins for applying initial/delayed OC, fan commands, and rollback.
pub struct ActiveOcManager {
    controller: OcController,
    pins: BTreeMap<PciBusId, DevicePin>,
    specs: BTreeMap<PciBusId, GpuOcSpec>,
    dry_run: bool,
    applied_any: bool,
}

impl ActiveOcManager {
    /// Initializes OC state: if `--oc-dry-run` is set, prints the dry-run table and
    /// performs ZERO hardware writes.
    pub fn initialize(
        cfg: &ResolvedConfig,
        gpus: &[GpuRuntimeSnapshot],
        plans: &[ResolvedGpuOcPlan],
        specs: BTreeMap<PciBusId, GpuOcSpec>,
        no_internal_nvml: bool,
    ) -> Result<Option<Self>, String> {
        if cfg.oc_dry_run {
            let table = format_dry_run_table(plans);
            eprintln!("{table}");
            tracing::info!("--oc-dry-run enabled: skipping all hardware OC/fan writes");
            return Ok(None);
        }

        let needs_fan = cfg.gpu_fan.is_some()
            || cfg.gpu_fan_target.is_some()
            || specs
                .values()
                .any(|s| s.fan_pct.is_some() || s.fan_target_c.is_some())
            || cfg
                .gpu_overrides
                .iter()
                .any(|o| o.fan_pct.is_some() || o.fan_target_c.is_some())
            || cfg
                .active_overlay_oc
                .as_ref()
                .is_some_and(|m| m.values().any(|o| o.fan.is_some()));
        let needs_oc = specs.values().any(GpuOcSpec::has_hardware_oc);
        let needs_live_api = cfg.api_control.oc;
        let needs_recovery = cfg.gpu_reset_oc;
        if !needs_fan && !needs_oc && !needs_live_api && !needs_recovery && cfg.oc_helper_socket.is_none()
        {
            return Ok(None);
        }

        let mut pins = BTreeMap::new();
        let mut pin_vec = Vec::with_capacity(gpus.len());
        for gpu in gpus {
            let hw = GpuSensorSampler::query_hardware_info_once(&gpu.pci_bus_id);
            let pin = DevicePin {
                pci_bus_id: gpu.pci_bus_id.clone(),
                uuid: hw.uuid,
            };
            pins.insert(gpu.pci_bus_id.clone(), pin.clone());
            pin_vec.push(pin);
        }

        let backend: Arc<dyn OcBackend> = match cfg.oc_helper_socket.as_deref() {
            Some(sock) => {
                #[cfg(any(unix, windows))]
                {
                    Arc::new(
                        OcHelperClient::connect(sock, pin_vec)
                            .map_err(|e| format!("failed to connect to oc-helper: {e}"))?,
                    )
                }
                #[cfg(not(any(unix, windows)))]
                {
                    let _ = (sock, pin_vec);
                    Arc::new(InProcessOcBackend::open_with_options(
                        InProcessOcConfig {
                            no_internal_nvml,
                            drm_sysfs_root: None,
                        },
                        cfg.force_mclock_810,
                    ))
                }
            }
            None => Arc::new(InProcessOcBackend::open_with_options(
                InProcessOcConfig {
                    no_internal_nvml,
                    drm_sysfs_root: None,
                },
                cfg.force_mclock_810,
            )),
        };

        if cfg.gpu_reset_oc {
            match OcController::recover_from_state_dir(backend.as_ref(), &cfg.state_dir) {
                Ok(restored) if restored > 0 => {
                    tracing::info!(
                        restored,
                        state_dir = %cfg.state_dir.display(),
                        "restored stale OC baselines on startup (--gpu-reset-oc)"
                    );
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        state_dir = %cfg.state_dir.display(),
                        "failed to recover stale OC baselines on startup"
                    );
                }
            }
            if !needs_fan && !needs_oc && !needs_live_api && cfg.oc_helper_socket.is_none() {
                return Ok(None);
            }
        }

        let mut controller = OcController::with_state_dir(backend, &cfg.state_dir);
        controller.set_no_reset_on_exit(cfg.no_reset_on_exit);
        let mut applied_any = false;

        for (pci, spec) in &specs {
            let initial_spec = if cfg.gpu_core_delay_secs > 0 && spec.has_core_oc() {
                spec.without_core_oc()
            } else {
                spec.clone()
            };
            if !initial_spec.has_hardware_oc() {
                continue;
            }
            if let Some(pin) = pins.get(pci) {
                match controller.apply_pinned(pin, &initial_spec) {
                    Ok(_) => applied_any = true,
                    Err(err) => {
                        tracing::warn!(pci = %pci, error = %err, "failed to apply initial OC");
                    }
                }
            }
        }

        Ok(Some(Self {
            controller,
            pins,
            specs,
            dry_run: false,
            applied_any,
        }))
    }

    /// Sends a keepalive heartbeat to the OC backend (required `<= 5 s` when connected to
    /// `tominer-oc-helper` so the helper's `10 s` dead-man watchdog does not trip).
    pub fn heartbeat(&self) {
        if self.dry_run {
            return;
        }
        if let Err(err) = self.controller.heartbeat() {
            tracing::warn!(error = %err, "OC backend heartbeat failed");
        }
    }

    /// Rolls back a single GPU by PCI bus ID (used on single-GPU fault/freeze in `--isolate-gpus`).
    pub fn rollback_device(&mut self, pci_bus_id: &str) {
        if self.dry_run {
            return;
        }
        if let Err(err) = self.controller.rollback_device_by_str(pci_bus_id) {
            tracing::warn!(pci = pci_bus_id, error = %err, "per-GPU OC rollback failed");
        }
    }

    /// Returns the currently resolved per-GPU OC settings keyed by GPU index for seeding
    /// `GET /control/oc`.
    pub fn initial_overlay_oc_map(&self, gpus: &[GpuRuntimeSnapshot]) -> BTreeMap<u32, OverlayGpuOc> {
        let mut out = BTreeMap::new();
        for gpu in gpus {
            if let Some(spec) = self.specs.get(&gpu.pci_bus_id) {
                if spec.has_hardware_oc() || spec.fan_pct.is_some() || spec.fan_target_c.is_some() {
                    out.insert(gpu.id, gpu_oc_spec_to_overlay(spec));
                }
            }
        }
        out
    }

    /// Live hardware handler for `POST /control/oc`: applies validated OC/fan patches directly
    /// to pinned GPUs and returns `Err(ControlError::Internal)` if any hardware write fails.
    pub fn apply_api_oc(
        &mut self,
        entries: &[(u32, PciBusId, OverlayGpuOc)],
    ) -> Result<OcApplyResponse, ControlError> {
        if self.dry_run {
            return Ok(OcApplyResponse {
                applied: Vec::new(),
                skipped: entries.iter().map(|(id, _, _)| *id).collect(),
            });
        }
        let mut applied = Vec::new();
        let mut skipped = Vec::new();
        for (gpu_id, pci, ov) in entries {
            let spec = overlay_to_gpu_oc_spec(ov)?;
            let pin = self.pins.get(pci).cloned().unwrap_or_else(|| {
                let hw = GpuSensorSampler::query_hardware_info_once(pci);
                DevicePin {
                    pci_bus_id: pci.clone(),
                    uuid: hw.uuid,
                }
            });
            self.pins.entry(pci.clone()).or_insert_with(|| pin.clone());

            if spec.has_hardware_oc() {
                let res = self
                    .controller
                    .apply_pinned(&pin, &spec)
                    .map_err(|e| ControlError::Internal(format!("GPU {gpu_id} ({pci}): {e}")))?;
                match res.status {
                    OcApplyStatus::Applied => {
                        self.applied_any = true;
                        self.specs.insert(pci.clone(), spec);
                        applied.push(*gpu_id);
                    }
                    OcApplyStatus::SkippedUnprivileged | OcApplyStatus::SkippedUnsupported => {
                        skipped.push(*gpu_id);
                    }
                    OcApplyStatus::NoOp => {
                        self.specs.insert(pci.clone(), spec);
                        applied.push(*gpu_id);
                    }
                }
            } else if let Some(duty_pct) = spec.fan_pct {
                self.controller
                    .set_fan_duty_pinned(&pin, duty_pct)
                    .map_err(|e| ControlError::Internal(format!("GPU {gpu_id} ({pci}) fan: {e}")))?;
                self.applied_any = true;
                self.specs.insert(pci.clone(), spec);
                applied.push(*gpu_id);
            } else {
                // Only fan auto target or empty patch; update tracked spec cleanly.
                self.specs.insert(pci.clone(), spec);
                applied.push(*gpu_id);
            }
        }
        Ok(OcApplyResponse { applied, skipped })
    }

    /// Live hardware handler for `POST /control/oc/reset`: rolls back the requested GPUs to
    /// their captured pre-mining baselines.
    pub fn reset_api_oc(
        &mut self,
        entries: &[(u32, PciBusId)],
    ) -> Result<OcApplyResponse, ControlError> {
        if self.dry_run {
            return Ok(OcApplyResponse {
                applied: Vec::new(),
                skipped: entries.iter().map(|(id, _)| *id).collect(),
            });
        }
        let mut applied = Vec::new();
        for (gpu_id, pci) in entries {
            self.controller
                .rollback_device_by_str(pci.as_str())
                .map_err(|e| {
                    ControlError::Internal(format!("GPU {gpu_id} ({pci}) rollback failed: {e}"))
                })?;
            self.specs.remove(pci);
            applied.push(*gpu_id);
        }
        Ok(OcApplyResponse {
            applied,
            skipped: Vec::new(),
        })
    }

    /// Applies fan commands and delayed core OC emitted by [`SafetyLoop::tick`].
    pub fn apply_tick_outcome(
        &mut self,
        outcome: &SafetyTickOutcome,
        pool_handle: &PoolManagerHandle,
    ) -> Option<EmergencyShutdownTrigger> {
        if let Some(off) = outcome.schedule_pool_transition {
            pool_handle.set_all_gpus_scheduled_off(off);
        }

        if !self.dry_run {
            for cmd in &outcome.fan_commands {
                if let Some(pin) = self.pins.get(&cmd.pci_bus_id) {
                    if let Err(err) = self.controller.set_fan_duty_pinned(pin, cmd.duty_pct) {
                        tracing::warn!(
                            pci = %cmd.pci_bus_id,
                            duty = cmd.duty_pct,
                            error = %err,
                            "failed to set fan duty"
                        );
                    } else {
                        self.applied_any = true;
                    }
                }
            }

            for (_gpu_id, pci) in &outcome.delayed_core_ready {
                if let (Some(pin), Some(spec)) = (self.pins.get(pci), self.specs.get(pci)) {
                    let patch = spec.core_only_patch();
                    if patch.has_core_oc() {
                        if let Err(err) = self.controller.apply_pinned(pin, &patch) {
                            tracing::warn!(
                                pci = %pci,
                                error = %err,
                                "failed to apply delayed core OC"
                            );
                        } else {
                            self.applied_any = true;
                        }
                    }
                }
            }
        }

        outcome.emergency_shutdown.clone()
    }

    /// Rolls back all applied OC/fan settings to their captured baselines.
    pub fn rollback_all(&mut self) {
        if self.dry_run || !self.applied_any {
            return;
        }
        for (pci, res) in self.controller.rollback_all() {
            if let Err(err) = res {
                tracing::warn!(pci = %pci, error = %err, "OC rollback failed");
            }
        }
        self.applied_any = false;
    }

    /// Exit-code-aware rollback respecting `--no-reset-on-exit` ONLY on clean `EXIT_OK` (`0`),
    /// while unconditionally rolling back on fault (`72`), freeze (`74`), thermal emergency, or error.
    pub fn rollback_for_exit(&mut self, exit_code: i32) {
        if self.dry_run || !self.applied_any {
            return;
        }
        let clean_exit = exit_code == EXIT_OK;
        for (pci, res) in self.controller.rollback_for_exit(clean_exit) {
            if let Err(err) = res {
                tracing::warn!(pci = %pci, error = %err, "OC rollback failed");
            }
        }
        self.applied_any = false;
    }
}

impl Drop for ActiveOcManager {
    fn drop(&mut self) {
        self.rollback_all();
    }
}

/// Applies `SafetyTickOutcome` when no `ActiveOcManager` is present (e.g. schedule-only mode).
pub fn apply_schedule_pool_state(
    outcome: &SafetyTickOutcome,
    pool_handle: &PoolManagerHandle,
) {
    if let Some(off) = outcome.schedule_pool_transition {
        pool_handle.set_all_gpus_scheduled_off(off);
    }
}

fn find_gpu_override<'a>(
    cfg: &'a ResolvedConfig,
    gpu_id: u32,
    pci: &PciBusId,
) -> Option<&'a ResolvedGpuOverride> {
    // Prefer an exact PCI-matched `[[gpu]]` entry over an ID-only entry when both exist.
    cfg.gpu_overrides
        .iter()
        .find(|ov| ov.pci_bus_id.is_some() && ov.matches_gpu(gpu_id, pci))
        .or_else(|| {
            cfg.gpu_overrides
                .iter()
                .find(|ov| ov.matches_gpu(gpu_id, pci))
        })
}

fn load_tier2_tuned_profile(state_dir: &Path, pci: &PciBusId) -> Option<(PathBuf, GpuOcSpec)> {
    let pci_sanitized = pci.as_str().replace(':', "_");
    let mut candidates = Vec::new();

    // 1. Canonical `tominer tune` output directory: `<state_dir>/tuned/<vendor>_<vid>_<did>_<pci>.toml`
    let tuned_dir = state_dir.join("tuned");
    if let Ok(entries) = fs::read_dir(&tuned_dir) {
        let suffix = format!("_{pci_sanitized}.toml");
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                continue;
            }
            let name_matches = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(&suffix));
            if name_matches {
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .ok();
                candidates.push((mtime, path));
            }
        }
    }

    // 2. Direct fallback path `<state_dir>/tuned-<pci_sanitized>.toml`
    let direct = state_dir.join(format!("tuned-{pci_sanitized}.toml"));
    if direct.is_file() {
        let mtime = fs::metadata(&direct).and_then(|m| m.modified()).ok();
        candidates.push((mtime, direct));
    }

    // Prefer newest matching profile if multiple exist.
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (_, path) in candidates {
        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(path = %path.display(), error = %err, "failed to read Tier-2 tuned profile");
                continue;
            }
        };
        match toml::from_str::<TunedProfileToml>(&raw) {
            Ok(profile) => {
                let parsed_pci = PciBusId::parse(&profile.device.pci_bus_id).ok();
                if parsed_pci.as_ref() == Some(pci)
                    || profile.device.pci_bus_id.eq_ignore_ascii_case(pci.as_str())
                {
                    return Some((path, profile.to_oc_spec()));
                }
            }
            Err(err) => {
                tracing::warn!(path = %path.display(), error = %err, "ignoring malformed Tier-2 tuned profile");
            }
        }
    }
    None
}

fn gpu_oc_spec_to_overlay(spec: &GpuOcSpec) -> OverlayGpuOc {
    let fan = match (spec.fan_pct, spec.fan_target_c) {
        (Some(pct), _) => Some(OverlayFanSetting::Fixed(pct)),
        (None, Some(tc)) => Some(OverlayFanSetting::Auto {
            target_c: Some(tc),
            min_pct: None,
            max_pct: None,
        }),
        (None, None) => None,
    };
    let power = spec.power_limit.map(|pl| match pl {
        PowerLimit::Watts(w) => format!("{w}W"),
        PowerLimit::Percent(p) => format!("{p}%"),
    });
    OverlayGpuOc {
        core: spec.core_offset_mhz,
        lcore: spec.lcore_mhz,
        mem: spec.mem_offset_mhz,
        lmem: spec.lmem_mhz,
        vddc_offset: spec.vddc_offset_mv,
        power,
        fan,
    }
}

fn overlay_to_gpu_oc_spec(ov: &OverlayGpuOc) -> Result<GpuOcSpec, ControlError> {
    let power_limit = match ov.power.as_deref() {
        Some(raw) => Some(
            PowerLimit::parse(raw)
                .map_err(|e| ControlError::Internal(format!("invalid power limit '{raw}': {e}")))?,
        ),
        None => None,
    };
    let (fan_pct, fan_target_c) = match ov.fan.as_ref() {
        Some(OverlayFanSetting::Fixed(pct)) => (Some(*pct), None),
        Some(OverlayFanSetting::Auto { target_c, .. }) => (None, *target_c),
        None => (None, None),
    };
    let spec = GpuOcSpec {
        core_offset_mhz: ov.core,
        lcore_mhz: ov.lcore,
        mem_offset_mhz: ov.mem,
        lmem_mhz: ov.lmem,
        vddc_offset_mv: ov.vddc_offset,
        power_limit,
        fan_pct,
        fan_target_c,
    };
    spec.validate()
        .map_err(|e| ControlError::Internal(format!("invalid OC spec: {e}")))?;
    Ok(spec)
}

fn build_manual_oc_spec(
    cfg: &ResolvedConfig,
    idx: usize,
    gpu_id: u32,
    pci: &PciBusId,
) -> GpuOcSpec {
    let mut spec = GpuOcSpec {
        core_offset_mhz: cfg.gpu_core.as_ref().and_then(|s| s.get_for_index(idx).copied()),
        lcore_mhz: cfg.gpu_lcore.as_ref().and_then(|s| s.get_for_index(idx).copied()),
        mem_offset_mhz: cfg.gpu_mem.as_ref().and_then(|s| s.get_for_index(idx).copied()),
        lmem_mhz: cfg.gpu_lmem.as_ref().and_then(|s| s.get_for_index(idx).copied()),
        vddc_offset_mv: cfg
            .gpu_vddc_offset
            .as_ref()
            .and_then(|s| s.get_for_index(idx).copied()),
        power_limit: cfg
            .gpu_power
            .as_ref()
            .and_then(|s| s.get_for_index(idx).copied()),
        fan_pct: cfg.gpu_fan.as_ref().and_then(|s| s.get_for_index(idx).copied()),
        fan_target_c: cfg
            .gpu_fan_target
            .as_ref()
            .and_then(|s| s.get_for_index(idx).copied()),
    };

    if let Some(ov) = find_gpu_override(cfg, gpu_id, pci) {
        if ov.core_offset_mhz.is_some() {
            spec.core_offset_mhz = ov.core_offset_mhz;
        }
        if ov.lcore_mhz.is_some() {
            spec.lcore_mhz = ov.lcore_mhz;
        }
        if ov.mem_offset_mhz.is_some() {
            spec.mem_offset_mhz = ov.mem_offset_mhz;
        }
        if ov.lmem_mhz.is_some() {
            spec.lmem_mhz = ov.lmem_mhz;
        }
        if ov.vddc_offset_mv.is_some() {
            spec.vddc_offset_mv = ov.vddc_offset_mv;
        }
        if ov.power_limit.is_some() {
            spec.power_limit = ov.power_limit;
        }
        if ov.fan_pct.is_some() {
            spec.fan_pct = ov.fan_pct;
            spec.fan_target_c = None;
        }
        if ov.fan_target_c.is_some() {
            spec.fan_target_c = ov.fan_target_c;
        }
    }

    if let Some(ref overlay_map) = cfg.active_overlay_oc {
        if let Some(ov) = overlay_map.get(pci.as_str()) {
            if ov.core.is_some() {
                spec.core_offset_mhz = ov.core;
            }
            if ov.lcore.is_some() {
                spec.lcore_mhz = ov.lcore;
            }
            if ov.mem.is_some() {
                spec.mem_offset_mhz = ov.mem;
            }
            if ov.lmem.is_some() {
                spec.lmem_mhz = ov.lmem;
            }
            if ov.vddc_offset.is_some() {
                spec.vddc_offset_mv = ov.vddc_offset;
            }
            if let Some(ref p_str) = ov.power {
                if let Ok(pl) = PowerLimit::parse(p_str) {
                    spec.power_limit = Some(pl);
                }
            }
            if let Some(ref fan) = ov.fan {
                match fan {
                    OverlayFanSetting::Fixed(pct) => {
                        spec.fan_pct = Some(*pct);
                        spec.fan_target_c = None;
                    }
                    OverlayFanSetting::Auto { target_c, .. } => {
                        spec.fan_pct = None;
                        if target_c.is_some() {
                            spec.fan_target_c = *target_c;
                        }
                    }
                }
            }
        }
    }

    spec
}

fn read_pci_vendor_device_pair(pci: &PciBusId) -> (u16, u16) {
    #[cfg(target_os = "linux")]
    {
        let base = Path::new("/sys/bus/pci/devices").join(pci.as_str());
        let v = fs::read_to_string(base.join("vendor"))
            .ok()
            .and_then(|s| u16::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok());
        let d = fs::read_to_string(base.join("device"))
            .ok()
            .and_then(|s| u16::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok());
        if let (Some(v), Some(d)) = (v, d) {
            return (v, d);
        }
    }
    let _ = pci;
    (0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tominer_core::config::{CliOverrides, EnvConfig, resolve_config};
    use tominer_core::types::{
        DeviceVendor, GpuLifecycleState, PoolRuntimeSnapshot, RigRuntimeSnapshot,
    };
    use tominer_hwmon::GpuSensorSampler;

    fn test_resolved_config(oc_dry_run: bool, oc_profile: Option<&str>) -> ResolvedConfig {
        let cli = CliOverrides {
            urls: Some(vec!["stratum+tcp://127.0.0.1:3333".to_string()]),
            user: Some("prl1qtest".to_string()),
            oc_dry_run: Some(oc_dry_run),
            oc_profile: oc_profile.map(str::to_string),
            ..Default::default()
        };
        resolve_config(&cli, None, None, &EnvConfig::default()).expect("valid test config")
    }

    #[test]
    fn oc_dry_run_formats_table_and_performs_zero_hardware_writes() {
        let cfg = test_resolved_config(true, Some("eco"));
        let pci = PciBusId::parse("0000:09:00.0").expect("valid pci");
        let gpu = GpuRuntimeSnapshot {
            id: 0,
            name: "AMD Radeon RX 6700 XT".to_string(),
            vendor: DeviceVendor::Amd,
            arch: "gfx1031".to_string(),
            pci_bus_id: pci,
            sensors: Default::default(),
            hashrate: 0.0,
            hashrate_per_watt: None,
            accepted_shares: 0,
            invalid_shares: 0,
            compute_errors: 0,
            status: GpuLifecycleState::Initializing,
            paused_by: Vec::new(),
            error: None,
            quarantined_vram_mib: 0,
            active_lane: None,
        };

        let cwd = std::env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf());
        let (plans, specs) =
            resolve_gpu_oc_plans(&cfg, std::slice::from_ref(&gpu), &cwd).expect("plans");
        assert_eq!(plans.len(), 1);
        let table = format_dry_run_table(&plans);
        assert!(table.contains("0000:09:00.0"));

        let oc_mgr = ActiveOcManager::initialize(&cfg, &[gpu], &plans, specs, false)
            .expect("dry-run init succeeds");
        assert!(
            oc_mgr.is_none(),
            "--oc-dry-run must return None and perform zero hardware writes"
        );
    }

    #[test]
    fn live_hwmon_snapshot_syncs_into_rig_snapshot_with_null_honesty() {
        let discovered = crate::list_devices::discover_devices(false, true);
        let pcis: Vec<PciBusId> = discovered.iter().map(|d| d.pci_bus_id.clone()).collect();
        let sampler_cfg = SamplerConfig {
            disabled: false,
            disable_amd: false,
            disable_nvidia: true,
            target_pcis: pcis,
            drm_sysfs_root: None,
            poll_interval: SAMPLER_POLL_INTERVAL,
        };
        let sensor_snap = GpuSensorSampler::sample_once(&sampler_cfg);

        let gpu_snaps: Vec<GpuRuntimeSnapshot> = discovered
            .into_iter()
            .map(|d| GpuRuntimeSnapshot {
                id: d.id,
                name: d.name,
                vendor: d.vendor,
                arch: d.arch_target,
                pci_bus_id: d.pci_bus_id,
                sensors: Default::default(),
                hashrate: 1_000_000.0,
                hashrate_per_watt: None,
                accepted_shares: 0,
                invalid_shares: 0,
                compute_errors: 0,
                status: GpuLifecycleState::Initializing,
                paused_by: Vec::new(),
                error: None,
                quarantined_vram_mib: 0,
                active_lane: None,
            })
            .collect();

        let pool = PoolRuntimeSnapshot {
            url: "stratum+tcp://127.0.0.1:3333".to_string(),
            ping_ms: None,
            difficulty: None,
            connected: false,
            user: "prl1qtest".to_string(),
            wallet: "prl1qtest".to_string(),
            worker: String::new(),
            index: 0,
            pools: vec!["stratum+tcp://127.0.0.1:3333".to_string()],
        };
        let rig = Arc::new(ArcSwap::from_pointee(RigRuntimeSnapshot::new(
            "1.0.0",
            pool,
            gpu_snaps,
        )));
        sync_sensors_into_snapshot(&rig, &sensor_snap);

        let after = rig.load();
        for gpu in &after.gpus {
            // Sensor honesty: missing sensors must be None (JSON null), never fabricated 0 °C.
            if let Some(t) = gpu.sensors.temperature_c {
                assert!(t > 0.0 && t < 150.0, "unexpected temperature {t}");
            }
        }
    }
}
