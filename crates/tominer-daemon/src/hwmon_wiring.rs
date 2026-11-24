//! Shared `tominer-hwmon` wiring for both shared-worker and `--isolate-gpus` broker modes:
//! - Unprivileged `GpuSensorSampler` (`2 s` cadence, strict `null` on missing sensors)
//! - `10 s` `SafetyLoop` (`PauseReason::Thermal` & `PauseReason::Schedule`, closed-loop fan)
//! - `PresetCatalog` + `--oc-dry-run` table + opt-in `OcController` with guaranteed `rollback_all()`

use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::fs;
use std::path::Path;
use std::sync::Arc;

use arc_swap::ArcSwap;
use tominer_core::config::{OverlayFanSetting, PowerLimit, ResolvedConfig};
use tominer_core::exit_codes::EXIT_OK;
use tominer_core::pause_mask::RigPauseTable;
use tominer_core::schedule::GpuSchedule;
use tominer_core::types::{GpuRuntimeSnapshot, PciBusId, RigRuntimeSnapshot};
use tominer_hwmon::{
    format_dry_run_table, resolve_oc_plans, DevicePin, EmergencyShutdownTrigger, GpuOcSpec,
    GpuSafetyPolicy, GpuSensorSampler, GpuTelemetrySnapshot, InProcessOcBackend, InProcessOcConfig,
    OcBackend, OcController, OcProfileSpec, PresetCatalog, PresetTargetDevice, ResolvedGpuOcPlan,
    RigSensorSnapshot, SafetyLoop, SafetyTickOutcome, SamplerConfig, DEFAULT_FAN_MAX_PCT,
    DEFAULT_FAN_MIN_PCT, SAMPLER_POLL_INTERVAL,
};
#[cfg(unix)]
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

/// Resolves per-GPU OC plans from `PresetCatalog`, CLI/config overrides, and overlay OC.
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
        let manual = build_manual_oc_spec(cfg, idx, &gpu.pci_bus_id);
        targets.push(PresetTargetDevice {
            gpu_id: gpu.id,
            pci_bus_id: gpu.pci_bus_id.clone(),
            vendor: gpu.vendor,
            arch_tag: gpu.arch.clone(),
            pci_vendor_device: read_pci_vendor_device_pair(&gpu.pci_bus_id),
            manual_override: manual.has_hardware_oc().then_some(manual),
            per_gpu_oc_profile: None,
            tier2_tuned: None,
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

/// Builds `GpuSafetyPolicy` entries for each active GPU.
pub fn build_safety_policies(
    cfg: &ResolvedConfig,
    gpus: &[GpuRuntimeSnapshot],
    specs: &BTreeMap<PciBusId, GpuOcSpec>,
) -> Vec<GpuSafetyPolicy> {
    gpus.iter()
        .enumerate()
        .map(|(idx, gpu)| {
            let has_core_oc = specs
                .get(&gpu.pci_bus_id)
                .is_some_and(GpuOcSpec::has_core_oc);
            GpuSafetyPolicy {
                gpu_id: gpu.id,
                pci_bus_id: gpu.pci_bus_id.clone(),
                retired: false,
                fan_pct: cfg.gpu_fan.as_ref().and_then(|s| s.get_for_index(idx).copied()),
                fan_target_c: cfg
                    .gpu_fan_target
                    .as_ref()
                    .and_then(|s| s.get_for_index(idx).copied()),
                fan_min_pct: cfg
                    .gpu_fan_min
                    .get_for_index(idx)
                    .copied()
                    .unwrap_or(DEFAULT_FAN_MIN_PCT),
                fan_max_pct: cfg
                    .gpu_fan_max
                    .get_for_index(idx)
                    .copied()
                    .unwrap_or(DEFAULT_FAN_MAX_PCT),
                num_fans: 2,
                temp_stop_c: cfg
                    .gpu_temp_stop
                    .as_ref()
                    .and_then(|s| s.get_for_index(idx).copied()),
                temp_start_c: cfg
                    .gpu_temp_start
                    .as_ref()
                    .and_then(|s| s.get_for_index(idx).copied()),
                strict_thermals: cfg.strict_thermals,
                shutdown_temperature_c: cfg.shutdown_temperature_c,
                schedule: cfg
                    .schedule
                    .get_for_index(idx)
                    .cloned()
                    .unwrap_or_else(GpuSchedule::always_active),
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

        let needs_fan = cfg.gpu_fan.is_some() || cfg.gpu_fan_target.is_some();
        let needs_oc = specs.values().any(GpuOcSpec::has_hardware_oc);
        if !needs_fan && !needs_oc && cfg.oc_helper_socket.is_none() {
            return Ok(None);
        }

        let mut pins = BTreeMap::new();
        let mut pin_vec = Vec::with_capacity(gpus.len());
        for gpu in gpus {
            let pin = DevicePin {
                pci_bus_id: gpu.pci_bus_id.clone(),
                uuid: None,
            };
            pins.insert(gpu.pci_bus_id.clone(), pin.clone());
            pin_vec.push(pin);
        }

        let backend: Arc<dyn OcBackend> = match cfg.oc_helper_socket.as_deref() {
            Some(sock) => {
                #[cfg(unix)]
                {
                    Arc::new(
                        OcHelperClient::connect(sock, pin_vec)
                            .map_err(|e| format!("failed to connect to oc-helper: {e}"))?,
                    )
                }
                #[cfg(not(unix))]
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

fn build_manual_oc_spec(cfg: &ResolvedConfig, idx: usize, pci: &PciBusId) -> GpuOcSpec {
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
