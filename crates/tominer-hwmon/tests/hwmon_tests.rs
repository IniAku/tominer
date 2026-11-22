//! Milestone M3 integration test suite for `tominer-hwmon`.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tominer_core::config::PowerLimit;
use tominer_core::pause_mask::RigPauseTable;
use tominer_core::schedule::{GpuSchedule, TimezoneOffset};
use tominer_core::types::{DeviceVendor, PauseReason, PciBusId};

use tominer_hwmon::amdgpu_sysfs::{
    discover_amd_devices, discover_amd_devices_at, AmdOcRequest, AmdSysfsDevice, SysfsIo,
    AMD_PCI_VENDOR_ID,
};
use tominer_hwmon::nvml_memlock::{
    parse_proc_maps_exec_ranges, verify_fn_in_library_bounds, Layout1P8P0Table,
    Layout2Legacy810Table, Layout3CompactShortTable, MemLockError, MemPolicyIo, NvmlLibraryBounds,
    NvmlMemLockManager, MEMLOCK_405_KHZ, MEMLOCK_810_KHZ, MEMLOCK_REF100_KHZ,
};
use tominer_hwmon::oc::presets::{
    format_dry_run_table, resolve_oc_plans, CatalogSource, OcPlanSource, OcProfileSpec,
    PresetCatalog, PresetTargetDevice,
};
use tominer_hwmon::oc::rollback::OcController;
use tominer_hwmon::oc::tuner::{
    StepMeasurement, TuneAction, TuneConfig, TuneDeviceMetadata, TuneStage, TuneStateMachine,
};
use tominer_hwmon::oc::{DevicePin, GpuOcSpec, MockOcBackend, OcApplyStatus, OcError};
use tominer_hwmon::safety_loop::{
    FanCommandReason, GpuSafetyPolicy, SafetyLoop,
};
use tominer_hwmon::sampler::{
    GpuSensorSampler, GpuTelemetrySnapshot, RigSensorSnapshot, SamplerConfig, TelemetryHealth,
};

#[test]
fn live_rx6700xt_unprivileged_amdgpu_hwmon_telemetry() {
    let devs = discover_amd_devices();
    if devs.is_empty() {
        eprintln!("skipping live amdgpu hwmon test: no amdgpu device under /sys/class/drm");
        return;
    }

    let cfg = SamplerConfig {
        poll_interval: Duration::from_millis(200),
        ..Default::default()
    };
    let mut sampler = GpuSensorSampler::start(cfg).expect("start unprivileged sampler");
    let snap = sampler.snapshot();
    assert!(!snap.sensors_disabled);
    assert!(!snap.gpus.is_empty());

    let rx = snap
        .gpus
        .iter()
        .find(|g| g.pci_bus_id == "0000:09:00.0")
        .unwrap_or(&snap.gpus[0]);

    if devs.iter().any(|d| d.pci_bus_id.as_str() == "0000:09:00.0") {
        assert_eq!(rx.pci_bus_id, "0000:09:00.0");
    }

    let temp = rx.temperature_c.expect("live temperature_c must not be null");
    assert!(temp > 10.0 && temp < 120.0, "unexpected live temp {temp} °C");

    let hotspot = rx.hotspot_c.expect("live hotspot_c must not be null");
    assert!(hotspot > 10.0 && hotspot < 125.0, "unexpected live hotspot {hotspot} °C");

    let core = rx.core_clock_mhz.expect("live core_clock_mhz must not be null");
    assert!(core > 0, "core_clock_mhz must be > 0");

    let mem = rx.mem_clock_mhz.expect("live mem_clock_mhz must not be null");
    assert!(mem > 0, "mem_clock_mhz must be > 0");

    let pwr = rx.power_w.expect("live power_w must not be null");
    assert!(pwr > 0.0, "power_w must be > 0");

    // Verify JSON output preserves exact numeric values and never fabricates missing fields.
    let json = serde_json::to_value(rx).unwrap();
    assert_eq!(json["pci_bus_id"], rx.pci_bus_id);
    assert!(json["temperature_c"].as_f64().unwrap() > 10.0);

    sampler.stop();
}

#[test]
fn mock_sysfs_missing_sensor_is_strict_null_and_sanity_checks_reject_glitches() {
    let dir = tempfile::tempdir().unwrap();
    let dev_dir = dir.path().join("card0/device");
    let hwmon_dir = dev_dir.join("hwmon/hwmon0");
    fs::create_dir_all(&hwmon_dir).unwrap();

    fs::write(
        dev_dir.join("uevent"),
        "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:0b:00.0\n",
    )
    .unwrap();
    fs::write(dev_dir.join("vendor"), "0x1002\n").unwrap();
    // Write an implausible temp1_input (250 °C -> 250000 m°C) and omit power1_average & fan entirely!
    fs::write(hwmon_dir.join("temp1_input"), "250000\n").unwrap();

    let cfg = SamplerConfig {
        drm_sysfs_root: Some(dir.path().to_path_buf()),
        disable_nvidia: true,
        ..Default::default()
    };
    let snap = GpuSensorSampler::sample_once(&cfg);
    assert_eq!(snap.gpus.len(), 1);
    let g = &snap.gpus[0];
    assert_eq!(g.temperature_c, None);
    assert_eq!(g.power_w, None);
    assert_eq!(g.fan_pct, None);
    assert_eq!(g.fan_rpm, None);
    assert!(!g.health.is_ok());

    let json = serde_json::to_value(g).unwrap();
    assert_eq!(json["temperature_c"], serde_json::Value::Null);
    assert_eq!(json["power_w"], serde_json::Value::Null);
    assert_eq!(json["fan_pct"], serde_json::Value::Null);

    let discovered = discover_amd_devices_at(dir.path());
    assert_eq!(discovered.len(), 1);
}

#[derive(Default)]
struct FaultableSysfsState {
    files: HashMap<PathBuf, String>,
    writes: Vec<(PathBuf, String)>,
    fail_target: Option<String>,
}

struct FaultableSysfsIo(Arc<Mutex<FaultableSysfsState>>);

impl SysfsIo for FaultableSysfsIo {
    fn exists(&self, path: &Path) -> bool {
        self.0.lock().unwrap().files.contains_key(path)
    }
    fn read_to_string(&self, path: &Path) -> io::Result<String> {
        self.0
            .lock()
            .unwrap()
            .files
            .get(path)
            .cloned()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing"))
    }
    fn write_str(&self, path: &Path, content: &str) -> io::Result<()> {
        let mut st = self.0.lock().unwrap();
        st.writes.push((path.to_path_buf(), content.to_string()));
        if let Some(ref pat) = st.fail_target {
            if content.contains(pat) || path.to_string_lossy().contains(pat) {
                return Err(io::Error::other("simulated EIO on sysfs write"));
            }
        }
        st.files.insert(path.to_path_buf(), content.to_string());
        Ok(())
    }
}

#[test]
fn amd_transactional_oc_write_and_error_triggers_full_r_rollback() {
    let dev_dir = PathBuf::from("/sys/class/drm/card1/device");
    let hwmon_dir = dev_dir.join("hwmon/hwmon3");
    let dev = AmdSysfsDevice {
        card_name: "card1".into(),
        device_dir: dev_dir.clone(),
        hwmon_dir: Some(hwmon_dir.clone()),
        pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
        vendor_id: AMD_PCI_VENDOR_ID,
        device_id: Some(0x73df),
        revision: None,
        product_name: None,
        unique_id: None,
        od_available: true,
    };

    let state = Arc::new(Mutex::new(FaultableSysfsState::default()));
    {
        let mut st = state.lock().unwrap();
        st.files
            .insert(dev_dir.join("power_dpm_force_performance_level"), "auto\n".into());
        st.files
            .insert(dev_dir.join("pp_od_clk_voltage"), "OD_SCLK:\n0: 500Mhz\n1: 2855Mhz\n".into());
        st.files.insert(hwmon_dir.join("power1_cap"), "211000000\n".into());
        st.files
            .insert(hwmon_dir.join("power1_cap_default"), "211000000\n".into());
        st.files
            .insert(hwmon_dir.join("power1_cap_min"), "150000000\n".into());
        st.files
            .insert(hwmon_dir.join("power1_cap_max"), "230000000\n".into());
        st.files.insert(hwmon_dir.join("pwm1_enable"), "2\n".into());
        st.files.insert(hwmon_dir.join("pwm1"), "0\n".into());
    }
    let io = FaultableSysfsIo(state.clone());
    let baseline = dev.capture_baseline(&io);

    // Inject EIO on commit `"c\n"` -> verifies "s 0", "s 1", "m 1", "vo" were staged and `"r\n"` rolled back!
    state.lock().unwrap().fail_target = Some("c\n".into());
    let req = AmdOcRequest {
        lcore_mhz: Some(2150),
        lmem_mhz: Some(500),
        vddc_offset_mv: Some(-90),
        power_limit: Some(PowerLimit::Watts(180)),
        fan_pct: Some(55),
    };
    let err = dev.apply_oc_transaction(&io, &baseline, &req).unwrap_err();
    assert!(err.to_string().contains("simulated EIO"));

    let st = state.lock().unwrap();
    let od_writes: Vec<&str> = st
        .writes
        .iter()
        .filter(|(p, _)| p.ends_with("pp_od_clk_voltage"))
        .map(|(_, c)| c.as_str())
        .collect();
    assert_eq!(
        od_writes,
        vec!["s 0 2150\n", "s 1 2150\n", "m 1 500\n", "vo -90\n", "c\n", "r\n"]
    );
    assert_eq!(
        st.files
            .get(&dev_dir.join("power_dpm_force_performance_level"))
            .map(String::as_str),
        Some("auto")
    );
    assert_eq!(
        st.files.get(&hwmon_dir.join("power1_cap")).map(String::as_str),
        Some("211000000")
    );
}

fn rig_snap(pci: &str, temp: Option<f32>, fan: Option<u8>) -> RigSensorSnapshot {
    RigSensorSnapshot {
        sampled_at_unix_ms: 42,
        sensors_disabled: false,
        gpus: vec![GpuTelemetrySnapshot {
            pci_bus_id: pci.into(),
            sampled_at_unix_ms: 42,
            health: TelemetryHealth::Ok,
            temperature_c: temp,
            hotspot_c: temp.map(|t| t + 4.0),
            fan_pct: fan,
            fan_rpm: Some(1200),
            power_w: Some(160.0),
            power_default_w: Some(211.0),
            power_min_w: Some(150.0),
            power_max_w: Some(211.0),
            core_clock_mhz: Some(2150),
            mem_clock_mhz: Some(500),
            utilization_pct: Some(100),
        }],
    }
}

#[test]
fn safety_loop_fan_hysteresis_strict_thermals_and_schedule_all_off() {
    let pci = PciBusId::parse("09:00.0").unwrap();
    let pause = Arc::new(RigPauseTable::new([pci.clone()]));
    // Pre-assert API pause to verify SafetyLoop NEVER clears PauseReason::Api.
    pause.get_by_pci(&pci).unwrap().set(PauseReason::Api);

    let policy = GpuSafetyPolicy {
        gpu_id: 0,
        pci_bus_id: pci.clone(),
        fan_pct: Some(50),
        fan_target_c: Some(64),
        fan_min_pct: 30,
        fan_max_pct: 90,
        temp_stop_c: Some(80),
        temp_start_c: None, // auto 70 °C
        strict_thermals: true,
        shutdown_temperature_c: Some(95),
        schedule: GpuSchedule::parse("00:00-06:00").unwrap(),
        timezone: TimezoneOffset::parse("+02:00").unwrap(),
        core_delay_secs: 30,
        has_core_oc: true,
        ..Default::default()
    };

    let mut sl = SafetyLoop::new(pause.clone(), vec![policy]).unwrap();
    sl.validate_startup(Some(&rig_snap("0000:09:00.0", Some(64.0), Some(50))))
        .unwrap();

    // 01:00 UTC = 03:00 +02:00 -> active schedule window.
    // Temp 64.5 °C within deadband -> no fan change, Thermal clear, Api remains set.
    let t0 = 3600;
    let out0 = sl.tick(t0, &rig_snap("0000:09:00.0", Some(64.5), Some(50)));
    assert!(!out0.all_gpus_scheduled_off);
    assert!(out0.fan_commands.is_empty());
    assert!(pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Api));

    // Temp 68 °C -> +3% step to 53%.
    let out1 = sl.tick(t0 + 10, &rig_snap("0000:09:00.0", Some(68.0), Some(50)));
    assert_eq!(out1.fan_commands[0].duty_pct, 53);

    // Temp 80 °C -> Thermal bit sets.
    let out2 = sl.tick(t0 + 20, &rig_snap("0000:09:00.0", Some(80.0), Some(53)));
    assert!(pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Thermal));
    assert!(out2.delayed_core_ready.is_empty());

    // Temp 70 °C at +30 s -> Thermal clears, delayed_core_ready triggers, Api still set!
    let out3 = sl.tick(t0 + 30, &rig_snap("0000:09:00.0", Some(70.0), Some(56)));
    assert!(!pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Thermal));
    assert!(pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Api));
    assert_eq!(out3.delayed_core_ready, vec![(0, pci.clone())]);

    // 3 ticks of null temperature -> strict_thermals latches Thermal AND fan jumps to safe fan_max (90%).
    let out4 = sl.tick(t0 + 40, &rig_snap("0000:09:00.0", None, None));
    assert_eq!(out4.fan_commands[0].duty_pct, 90);
    assert_eq!(out4.fan_commands[0].reason, FanCommandReason::SensorLossSafeHold);
    sl.tick(t0 + 50, &rig_snap("0000:09:00.0", None, None));
    sl.tick(t0 + 60, &rig_snap("0000:09:00.0", None, None));
    assert!(pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Thermal));

    // Outside schedule (10:00 UTC = 12:00 +02:00) -> all_gpus_scheduled_off = true & pool disconnect transition!
    let out_sched = sl.tick(10 * 3600, &rig_snap("0000:09:00.0", Some(60.0), Some(50)));
    assert!(out_sched.all_gpus_scheduled_off);
    assert_eq!(out_sched.schedule_pool_transition, Some(true));

    // Emergency shutdown temperature (96 °C >= 95 °C).
    let out_shut = sl.tick(10 * 3600 + 10, &rig_snap("0000:09:00.0", Some(96.0), Some(90)));
    assert_eq!(out_shut.emergency_shutdown.unwrap().threshold_c, 95);
}

#[test]
fn presets_resolution_dry_run_and_search_order() {
    let dir = tempfile::tempdir().unwrap();
    // Local tominer-presets.toml overrides embedded when --oc-config is None.
    let local_presets = dir.path().join("tominer-presets.toml");
    fs::write(
        &local_presets,
        r#"
schema_version = 1
[meta]
catalog_id = "local-override"

[profiles."nvidia:sm_89:10de:2704".eco]
label = "Custom Local 4080 Eco"
lcore_mhz = 2070
lmem_mhz = 405
vddc_offset_mv = -95
power_limit = "65%"
fan_target_c = 60
"#,
    )
    .unwrap();

    let (cat, src) = PresetCatalog::load(None, dir.path()).unwrap();
    assert_eq!(src, CatalogSource::LocalFile(local_presets));

    let embedded_cat = PresetCatalog::embedded().unwrap();
    let spec = OcProfileSpec::parse("0=eco,1002:73df=balanced").unwrap();
    let devs = vec![
        PresetTargetDevice {
            gpu_id: 0,
            pci_bus_id: PciBusId::parse("01:00.0").unwrap(),
            vendor: DeviceVendor::Nvidia,
            arch_tag: "sm_89".into(),
            pci_vendor_device: (0x10de, 0x2704),
            manual_override: None,
            per_gpu_oc_profile: None,
            tier2_tuned: None,
        },
        PresetTargetDevice {
            gpu_id: 1,
            pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
            vendor: DeviceVendor::Amd,
            arch_tag: "gfx1031".into(),
            pci_vendor_device: (0x1002, 0x73df),
            manual_override: Some(GpuOcSpec {
                vddc_offset_mv: Some(-110),
                ..Default::default()
            }),
            per_gpu_oc_profile: None,
            tier2_tuned: None,
        },
    ];

    // Local catalog matches GPU 0 eco; GPU 1 has manual override so skips preset!
    let plans_local = resolve_oc_plans(&devs, &cat, Some(&spec)).unwrap();
    assert_eq!(plans_local[0].spec.lcore_mhz, Some(2070));
    assert_eq!(plans_local[1].source, OcPlanSource::Manual);
    assert_eq!(plans_local[1].spec.vddc_offset_mv, Some(-110));

    // Embedded catalog covers both GPU 0 and GPU 1.
    let devs_auto = vec![devs[0].clone(), {
        let mut d = devs[1].clone();
        d.manual_override = None;
        d
    }];
    let plans_emb = resolve_oc_plans(&devs_auto, &embedded_cat, Some(&spec)).unwrap();
    assert_eq!(plans_emb[0].spec.lmem_mhz, Some(405));
    assert_eq!(plans_emb[1].spec.lcore_mhz, Some(2350));

    let dry_run = format_dry_run_table(&plans_emb);
    assert!(dry_run.contains("0000:01:00.0"));
    assert!(dry_run.contains("0000:09:00.0"));
    assert!(dry_run.contains("405"));
}

#[test]
fn oc_controller_pinning_mismatch_and_state_dir_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let pci = PciBusId::parse("09:00.0").unwrap();
    let pin = DevicePin {
        pci_bus_id: pci.clone(),
        uuid: Some("AMD-6700XT-PIN".into()),
    };
    let backend = Arc::new(MockOcBackend::with_devices([pin.clone()]));
    let mut ctl = OcController::with_state_dir(backend.clone(), dir.path());

    let res = ctl
        .apply_pinned(
            &pin,
            &GpuOcSpec {
                lcore_mhz: Some(2150),
                vddc_offset_mv: Some(-90),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(res.status, OcApplyStatus::Applied);
    assert!(dir.path().join("oc-baseline.json").exists());

    // Simulate process crash where OcController wasn't dropped cleanly -> test recover_from_state_dir!
    std::mem::forget(ctl);
    let recovered = OcController::recover_from_state_dir(backend.as_ref(), dir.path()).unwrap();
    assert_eq!(recovered, 1);
    assert_eq!(*backend.rolled_back.lock().unwrap(), vec![pci.clone()]);
    assert!(!dir.path().join("oc-baseline.json").exists());

    // Simulate PCI/UUID drift -> refusal!
    backend.pins.lock().unwrap().insert(
        pci.clone(),
        DevicePin {
            pci_bus_id: pci,
            uuid: Some("AMD-DIFFERENT-UUID".into()),
        },
    );
    let mut ctl2 = OcController::new(backend);
    let err = ctl2
        .apply_pinned(
            &pin,
            &GpuOcSpec {
                lcore_mhz: Some(2150),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(matches!(err, OcError::IdentityMismatch { .. }));
}

#[test]
fn tuner_exit_72_crash_recovery_and_toml_generation() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = TuneConfig {
        device: "0000:09:00.0".into(),
        loss_budget_pct: 3.0,
        step_secs: 30,
        temp_limit_c: 85.0,
        output_path: None,
        state_dir: dir.path().to_path_buf(),
        allow_unmonitored: false,
        apply: false,
    };
    let meta = TuneDeviceMetadata {
        vendor: DeviceVendor::Amd,
        gpu_model: "AMD Radeon RX 6700 XT".into(),
        pci_vendor_device: "1002:73df".into(),
        pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
        driver_version: "ROCm 6.2.0".into(),
        nominal_lcore_mhz: 2350,
        nominal_power_w: 211,
        min_power_w: 150,
        supports_vddc_offset: true,
        min_vddc_offset_mv: -150,
    };

    let mut sm = TuneStateMachine::new(cfg, meta, "0.1.0").unwrap();
    sm.complete_preflight(true).unwrap();
    let _ = sm.next_action();
    sm.record_measurement(StepMeasurement {
        hashrate_hs: 145.0,
        power_w: Some(195.0),
        temperature_c: Some(66.0),
        pow_ref_errors: 0,
    })
    .unwrap();

    // MemLockProbe 500 MHz
    let _ = sm.next_action();
    sm.record_measurement(StepMeasurement {
        hashrate_hs: 143.5,
        power_w: Some(170.0),
        temperature_c: Some(63.0),
        pow_ref_errors: 0,
    })
    .unwrap();

    // PowerVddcSweep trial crashes (simulated exit 72)!
    let _ = sm.next_action();
    let cp = sm.save_checkpoint().unwrap();

    let mut resumed = TuneStateMachine::load_checkpoint(&cp).unwrap();
    resumed.recover_from_fault().unwrap();
    assert_eq!(resumed.blacklisted().len(), 1);
    assert_eq!(resumed.stage(), TuneStage::FineSweep);

    // Finish FineSweep + SoakVerify -> EmitToml
    loop {
        match resumed.next_action() {
            TuneAction::RunTrial {
                stage: TuneStage::FineSweep | TuneStage::SoakVerify,
                ..
            } => {
                resumed
                    .record_measurement(StepMeasurement {
                        hashrate_hs: 142.8,
                        power_w: Some(158.0),
                        temperature_c: Some(60.0),
                        pow_ref_errors: 0,
                    })
                    .unwrap();
            }
            TuneAction::EmitProfile(profile) => {
                let rendered = profile.render_toml().unwrap();
                let parsed: toml::Value = toml::from_str(&rendered).unwrap();
                assert_eq!(parsed["schema_version"].as_integer(), Some(1));
                assert_eq!(parsed["device"]["pci_vendor_device"].as_str(), Some("1002:73df"));
                assert_eq!(parsed["constraints"]["pow_ref_errors"].as_integer(), Some(0));
                assert!(parsed["winning_profile"]["measured_efficiency_hw"].as_float().unwrap() > 0.8);
                break;
            }
            other => panic!("unexpected tuner action: {other:?}"),
        }
    }
}

struct TestPolicyIo {
    bytes: Mutex<Vec<u8>>,
    clocks: (u32, u32),
}

impl MemPolicyIo for TestPolicyIo {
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
fn nvml_memlock_three_layouts_bounds_and_drift_restore() {
    let pci = PciBusId::parse("01:00.0").unwrap();
    let mut mgr = NvmlMemLockManager::new();

    // Layout 1 (405,000 kHz = 0x62e08)
    let l1 = Layout1P8P0Table {
        p8_mem_ref_khz: MEMLOCK_405_KHZ,
        p0_floor_triple_khz: [MEMLOCK_405_KHZ, 5_001_000, 10_501_000],
        active_lock_khz: 0,
    };
    let io1 = TestPolicyIo {
        bytes: Mutex::new(l1.to_bytes()),
        clocks: (405, 2100),
    };
    let snap1 = mgr.apply_mem_lock(&io1, &pci, 405).unwrap();
    assert!(snap1.is_low_memclock());

    // External drift resets back to baseline bytes!
    io1.bytes.lock().unwrap()[16] = 0x77;
    assert!(mgr.check_and_restore_on_drift(&io1, &pci).unwrap());
    assert_eq!(*io1.bytes.lock().unwrap(), l1.to_bytes());

    // Layout 2 (810,000 kHz = 0xc5c10)
    let l2 = Layout2Legacy810Table {
        base_mem_khz: 5_001_000,
        entry_810_khz: MEMLOCK_810_KHZ,
        active_lock_khz: 0,
    };
    let io2 = TestPolicyIo {
        bytes: Mutex::new(l2.to_bytes()),
        clocks: (810, 2300),
    };
    let snap2 = mgr.apply_mem_lock(&io2, &pci, 810).unwrap();
    assert_eq!(snap2.applied_lock_mhz, Some(810));
    mgr.rollback_device(&io2, &pci).unwrap();
    assert_eq!(*io2.bytes.lock().unwrap(), l2.to_bytes());

    // Layout 3 (Compact Short reference100 + P5/P3 + echo)
    let l3 = Layout3CompactShortTable {
        reference100_khz: MEMLOCK_REF100_KHZ,
        p5_row_khz: MEMLOCK_405_KHZ,
        p3_row_khz: MEMLOCK_810_KHZ,
        policy_header_khz: 0,
        echoed_header_khz: 0,
    };
    let io3 = TestPolicyIo {
        bytes: Mutex::new(l3.to_bytes()),
        clocks: (405, 2280),
    };
    let snap3 = mgr.apply_mem_lock(&io3, &pci, 405).unwrap();
    assert_eq!(snap3.applied_lock_mhz, Some(405));
    mgr.rollback_all(&io3);
    assert_eq!(*io3.bytes.lock().unwrap(), l3.to_bytes());

    // Library bounds verifier rejects out-of-library function pointer.
    let maps = "7f0010000000-7f0010200000 r-xp 00000000 08:01 1 /usr/lib/libnvidia-ml.so.1\n";
    let bounds = NvmlLibraryBounds {
        lib_path: "/usr/lib/libnvidia-ml.so.1".into(),
        exec_ranges: parse_proc_maps_exec_ranges(maps, "/usr/lib/libnvidia-ml.so.1"),
    };
    assert!(verify_fn_in_library_bounds(0x7f00_1005_0000, &bounds).is_ok());
    assert!(matches!(
        verify_fn_in_library_bounds(0x7f00_9999_0000, &bounds),
        Err(MemLockError::FunctionOutsideLibrary { .. })
    ));
}
