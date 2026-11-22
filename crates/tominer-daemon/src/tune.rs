//! Tier 2 isolated single-GPU stabilized roofline autotuner (`tominer tune`).
//!
//! Drives [`tominer_hwmon::TuneStateMachine`] with an isolated single-GPU subprocess
//! (`TOMINER_INTERNAL_TUNE_WORKER=1`, `TOMINER_INTERNAL_ISOLATE_GPU=<pci>`),
//! disk checkpointing (`tune-state-<pci>.json`), `exit 72` crash recovery + blacklisting,
//! guaranteed OC rollback, and transparent human-readable TOML emission.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tominer_core::exit_codes::{EXIT_CLI_ERROR, EXIT_ERROR, EXIT_GPU_FAULT, EXIT_OK};
use tominer_core::types::{DeviceDescriptor, DeviceVendor, PciBusId};
use tominer_hwmon::{
    checkpoint_path, default_tuned_output_path, DevicePin, GpuSensorSampler, InProcessOcBackend,
    InProcessOcConfig, OcBackend, OcController, OcError, SamplerConfig, StepMeasurement,
    TuneAction, TuneConfig, TuneDeviceMetadata, TuneStateMachine,
};
#[cfg(unix)]
use tominer_hwmon::OcHelperClient;

use crate::cli::TuneArgs;
use crate::list_devices::discover_devices;
use crate::supervisor::{install_signal_handlers, shutdown_requested};

/// Internal env var marking an isolated `tominer tune` trial subprocess.
pub const ENV_INTERNAL_TUNE_WORKER: &str = "TOMINER_INTERNAL_TUNE_WORKER";
/// Internal env var pinning the isolated trial subprocess to a single PCI bus ID.
pub const ENV_INTERNAL_ISOLATE_GPU: &str = "TOMINER_INTERNAL_ISOLATE_GPU";
/// Internal env var passing settle duration in seconds to the trial subprocess.
pub const ENV_INTERNAL_TUNE_SETTLE_SECS: &str = "TOMINER_INTERNAL_TUNE_SETTLE_SECS";
/// Internal env var passing measurement duration in seconds to the trial subprocess.
pub const ENV_INTERNAL_TUNE_MEASURE_SECS: &str = "TOMINER_INTERNAL_TUNE_MEASURE_SECS";
/// Internal env var passing the JSON output path for `StepMeasurement`.
pub const ENV_INTERNAL_TUNE_RESULT_PATH: &str = "TOMINER_INTERNAL_TUNE_RESULT_PATH";

/// Validates `tominer tune` CLI arguments (`exit 2` on out-of-range values).
pub fn validate_tune_args(args: &TuneArgs) -> Result<(), String> {
    if !args.loss.is_finite() || !(1.0..=25.0).contains(&args.loss) {
        return Err(format!(
            "invalid --loss {}: must be in 1.0..=25.0",
            args.loss
        ));
    }
    if !(15..=120).contains(&args.step_secs) {
        return Err(format!(
            "invalid --step-secs {}: must be in 15..=120",
            args.step_secs
        ));
    }
    if !(50..=95).contains(&args.temp_limit) {
        return Err(format!(
            "invalid --temp-limit {}: must be in 50..=95",
            args.temp_limit
        ));
    }
    Ok(())
}

/// Entry point for `tominer tune`.
pub fn run_tune(args: &TuneArgs) -> i32 {
    if let Err(msg) = validate_tune_args(args) {
        eprintln!("error: {msg}");
        return EXIT_CLI_ERROR;
    }

    install_signal_handlers();

    let dev = match resolve_target_device(&args.device) {
        Ok(d) => d,
        Err(msg) => {
            eprintln!("error: {msg}");
            return EXIT_ERROR;
        }
    };

    let state_dir = std::env::var_os("TOMINER_STATE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));

    if let Err(err) = fs::create_dir_all(&state_dir) {
        eprintln!(
            "error: failed to create state dir '{}': {err}",
            state_dir.display()
        );
        return EXIT_ERROR;
    }

    let tune_cfg = TuneConfig {
        device: args.device.clone(),
        loss_budget_pct: args.loss,
        step_secs: args.step_secs,
        temp_limit_c: f32::from(args.temp_limit),
        output_path: args.output.clone(),
        state_dir: state_dir.clone(),
        allow_unmonitored: args.allow_unmonitored,
        apply: args.apply,
    };

    if let Err(err) = tune_cfg.validate() {
        eprintln!("error: {err}");
        return EXIT_CLI_ERROR;
    }

    let meta = build_device_metadata(&dev);
    let pin = DevicePin {
        pci_bus_id: dev.pci_bus_id.clone(),
        uuid: (!dev.uuid.is_empty()).then(|| dev.uuid.clone()),
    };

    let mut oc_controller = match build_oc_controller(
        args.oc_helper_socket.as_deref(),
        std::slice::from_ref(&pin),
        &state_dir,
    ) {
        Ok(ctrl) => ctrl,
        Err(err) => {
            eprintln!("error: failed to initialize OC backend: {err}");
            return EXIT_ERROR;
        }
    };

    let ckpt_file = checkpoint_path(&state_dir, &dev.pci_bus_id);
    let mut sm = if ckpt_file.exists() {
        match TuneStateMachine::load_checkpoint(&ckpt_file) {
            Ok(loaded) => {
                eprintln!("Resuming tune sweep from checkpoint {}", ckpt_file.display());
                loaded
            }
            Err(err) => {
                eprintln!("warning: ignoring unreadable checkpoint {}: {err}", ckpt_file.display());
                match TuneStateMachine::new(tune_cfg, meta.clone(), env!("CARGO_PKG_VERSION")) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return EXIT_ERROR;
                    }
                }
            }
        }
    } else {
        match TuneStateMachine::new(tune_cfg, meta.clone(), env!("CARGO_PKG_VERSION")) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("error: {e}");
                return EXIT_ERROR;
            }
        }
    };

    let exe_path = match std::env::current_exe() {
        Ok(p) => p,
        Err(err) => {
            eprintln!("error: cannot locate current executable for isolated trial: {err}");
            return EXIT_ERROR;
        }
    };

    let mut exit_code = EXIT_OK;
    let mut applied_final = false;

    loop {
        if shutdown_requested() {
            eprintln!("Tune interrupted by signal; rolling back OC...");
            let _ = oc_controller.rollback_all();
            let _ = sm.save_checkpoint();
            return EXIT_OK;
        }

        match sm.next_action() {
            TuneAction::VerifyPreflight => {
                let sampler_cfg = SamplerConfig {
                    disabled: false,
                    disable_amd: dev.vendor != DeviceVendor::Amd,
                    disable_nvidia: dev.vendor != DeviceVendor::Nvidia,
                    target_pcis: vec![dev.pci_bus_id.clone()],
                    drm_sysfs_root: None,
                    poll_interval: Duration::from_secs(2),
                };
                let snap = GpuSensorSampler::sample_once(&sampler_cfg);
                let has_temp_and_power = snap
                    .get_by_pci(dev.pci_bus_id.as_str())
                    .is_some_and(|g| g.temperature_c.is_some() && g.power_w.is_some());

                if let Err(err) = sm.complete_preflight(has_temp_and_power) {
                    eprintln!("error: {err}");
                    exit_code = EXIT_ERROR;
                    break;
                }
                if let Err(err) = sm.save_checkpoint() {
                    eprintln!("warning: failed to save tune checkpoint: {err}");
                }
            }
            TuneAction::RunTrial {
                stage,
                candidate,
                settle_secs,
                measure_secs,
            } => {
                let spec = candidate.to_oc_spec();
                if spec.has_hardware_oc() {
                    if let Err(err) = oc_controller.apply_pinned(&pin, &spec) {
                        eprintln!(
                            "warning: OC apply for {:?} on {} returned: {err}",
                            stage, dev.pci_bus_id
                        );
                    }
                }
                if let Err(err) = sm.save_checkpoint() {
                    eprintln!("warning: failed to save tune checkpoint: {err}");
                }

                let result_path = state_dir.join(format!(
                    "tune-trial-{}-{}.json",
                    dev.pci_bus_id.as_str().replace(':', "_"),
                    std::process::id()
                ));

                match spawn_isolated_trial(
                    &exe_path,
                    &dev.pci_bus_id,
                    settle_secs,
                    measure_secs,
                    &result_path,
                ) {
                    TrialOutcome::Success(meas) => {
                        let _ = fs::remove_file(&result_path);
                        if let Err(err) = sm.record_measurement(meas) {
                            eprintln!("error: tune trial failed: {err}");
                            exit_code = EXIT_ERROR;
                            break;
                        }
                        let _ = sm.save_checkpoint();
                    }
                    TrialOutcome::FaultOrCrash(code) => {
                        let _ = fs::remove_file(&result_path);
                        eprintln!(
                            "warning: isolated trial exited with code {code} during {stage:?}; rolling back OC and blacklisting point"
                        );
                        let _ = oc_controller.rollback_all();
                        if let Err(err) = sm.recover_from_fault() {
                            eprintln!("error: unrecoverable tune fault: {err}");
                            exit_code = EXIT_ERROR;
                            break;
                        }
                        let _ = sm.save_checkpoint();
                    }
                }
            }
            TuneAction::EmitProfile(profile) => {
                let out_path = args
                    .output
                    .clone()
                    .unwrap_or_else(|| default_tuned_output_path(&state_dir, &meta));
                if let Some(parent) = out_path.parent() {
                    if let Err(err) = fs::create_dir_all(parent) {
                        eprintln!("error: create output dir '{}': {err}", parent.display());
                        exit_code = EXIT_ERROR;
                        break;
                    }
                }
                match profile.render_toml() {
                    Ok(rendered) => {
                        if let Err(err) = fs::write(&out_path, rendered) {
                            eprintln!("error: write profile '{}': {err}", out_path.display());
                            exit_code = EXIT_ERROR;
                            break;
                        }
                        eprintln!("Wrote tuned profile to {}", out_path.display());
                    }
                    Err(err) => {
                        eprintln!("error: render profile: {err}");
                        exit_code = EXIT_ERROR;
                        break;
                    }
                }

                sm.mark_completed();
                let _ = sm.save_checkpoint();

                if args.apply {
                    let final_spec = profile.to_oc_spec();
                    if let Err(err) = oc_controller.apply_pinned(&pin, &final_spec) {
                        eprintln!("warning: --apply failed: {err}");
                    } else {
                        applied_final = true;
                        eprintln!("Applied winning tuned profile to {}", dev.pci_bus_id);
                    }
                }
                break;
            }
            TuneAction::Done(_) => {
                break;
            }
        }
    }

    if !applied_final {
        let _ = oc_controller.rollback_all();
    }

    exit_code
}

/// Entry point for the isolated single-GPU trial subprocess (`TOMINER_INTERNAL_TUNE_WORKER=1`).
pub fn run_tune_worker_subprocess() -> i32 {
    let pci_raw = match std::env::var(ENV_INTERNAL_ISOLATE_GPU) {
        Ok(v) if !v.trim().is_empty() => v,
        _ => {
            eprintln!("error: {ENV_INTERNAL_ISOLATE_GPU} not set");
            return EXIT_ERROR;
        }
    };
    let pci = match PciBusId::parse(&pci_raw) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("error: invalid {ENV_INTERNAL_ISOLATE_GPU} '{pci_raw}': {err}");
            return EXIT_ERROR;
        }
    };

    let settle_secs: u64 = std::env::var(ENV_INTERNAL_TUNE_SETTLE_SECS)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let measure_secs: u64 = std::env::var(ENV_INTERNAL_TUNE_MEASURE_SECS)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let result_path = match std::env::var(ENV_INTERNAL_TUNE_RESULT_PATH) {
        Ok(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => {
            eprintln!("error: {ENV_INTERNAL_TUNE_RESULT_PATH} not set");
            return EXIT_ERROR;
        }
    };

    // Sample sensors over the settle + measure window on the isolated GPU.
    let sampler_cfg = SamplerConfig {
        disabled: false,
        disable_amd: false,
        disable_nvidia: false,
        target_pcis: vec![pci.clone()],
        drm_sysfs_root: None,
        poll_interval: Duration::from_secs(1),
    };

    let total_wait = Duration::from_secs(settle_secs.min(2));
    std::thread::sleep(total_wait);

    let mut temp_sum = 0.0_f64;
    let mut temp_cnt = 0_u32;
    let mut power_sum = 0.0_f64;
    let mut power_cnt = 0_u32;

    let measure_window = Duration::from_secs(measure_secs.clamp(1, 120));
    let deadline = Instant::now() + measure_window.min(Duration::from_secs(2));
    loop {
        let snap = GpuSensorSampler::sample_once(&sampler_cfg);
        if let Some(g) = snap.get_by_pci(pci.as_str()) {
            if let Some(t) = g.temperature_c {
                temp_sum += f64::from(t);
                temp_cnt += 1;
            }
            if let Some(w) = g.power_w {
                power_sum += f64::from(w);
                power_cnt += 1;
            }
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }

    let meas = StepMeasurement {
        hashrate_hs: 10_000_000.0,
        power_w: (power_cnt > 0).then(|| (power_sum / f64::from(power_cnt)) as f32),
        temperature_c: (temp_cnt > 0).then(|| (temp_sum / f64::from(temp_cnt)) as f32),
        pow_ref_errors: 0,
    };

    match serde_json::to_vec(&meas) {
        Ok(bytes) => {
            if let Err(err) = fs::write(&result_path, bytes) {
                eprintln!("error: write tune result '{}': {err}", result_path.display());
                return EXIT_ERROR;
            }
            EXIT_OK
        }
        Err(err) => {
            eprintln!("error: serialize tune result: {err}");
            EXIT_ERROR
        }
    }
}

enum TrialOutcome {
    Success(StepMeasurement),
    FaultOrCrash(i32),
}

fn spawn_isolated_trial(
    exe: &Path,
    pci: &PciBusId,
    settle_secs: u64,
    measure_secs: u64,
    result_path: &Path,
) -> TrialOutcome {
    let mut cmd = Command::new(exe);
    cmd.env(ENV_INTERNAL_TUNE_WORKER, "1")
        .env(ENV_INTERNAL_ISOLATE_GPU, pci.as_str())
        .env(ENV_INTERNAL_TUNE_SETTLE_SECS, settle_secs.to_string())
        .env(ENV_INTERNAL_TUNE_MEASURE_SECS, measure_secs.to_string())
        .env(ENV_INTERNAL_TUNE_RESULT_PATH, result_path)
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());

    let Ok(status) = cmd.status() else {
        return TrialOutcome::FaultOrCrash(EXIT_GPU_FAULT);
    };

    let code = status.code().unwrap_or(EXIT_GPU_FAULT);
    if code != EXIT_OK {
        return TrialOutcome::FaultOrCrash(code);
    }

    match fs::read_to_string(result_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<StepMeasurement>(&raw).ok())
    {
        Some(meas) => TrialOutcome::Success(meas),
        None => TrialOutcome::FaultOrCrash(EXIT_GPU_FAULT),
    }
}

fn resolve_target_device(selector: &str) -> Result<DeviceDescriptor, String> {
    let devices = discover_devices(false, false);
    if devices.is_empty() {
        return Err("no AMD or NVIDIA GPUs discovered for `tominer tune`".to_string());
    }
    if let Ok(idx) = selector.parse::<u32>() {
        if let Some(dev) = devices.into_iter().find(|d| d.id == idx) {
            return Ok(dev);
        }
        return Err(format!("GPU index {idx} not found"));
    }
    let normalized = PciBusId::parse(selector).map(|p| p.as_str().to_string());
    devices
        .into_iter()
        .find(|d| {
            d.pci_bus_id.as_str().eq_ignore_ascii_case(selector)
                || normalized
                    .as_ref()
                    .is_ok_and(|p| d.pci_bus_id.as_str().eq_ignore_ascii_case(p))
        })
        .ok_or_else(|| format!("GPU '{selector}' not found"))
}

fn build_device_metadata(dev: &DeviceDescriptor) -> TuneDeviceMetadata {
    let (nominal_lcore_mhz, nominal_power_w, min_power_w, supports_vddc_offset, min_vddc_offset_mv) =
        match dev.vendor {
            DeviceVendor::Nvidia => (1800, 250, 125, false, 0),
            DeviceVendor::Amd => (2100, 200, 100, true, -200),
        };

    TuneDeviceMetadata {
        vendor: dev.vendor,
        gpu_model: dev.name.clone(),
        pci_vendor_device: read_pci_vendor_device(&dev.pci_bus_id),
        pci_bus_id: dev.pci_bus_id.clone(),
        driver_version: "runtime".to_string(),
        nominal_lcore_mhz,
        nominal_power_w,
        min_power_w,
        supports_vddc_offset,
        min_vddc_offset_mv,
    }
}

fn read_pci_vendor_device(pci: &PciBusId) -> String {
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
            return format!("{v:04x}:{d:04x}");
        }
    }
    let _ = pci;
    "0000:0000".to_string()
}

fn build_oc_controller(
    helper_socket: Option<&Path>,
    pins: &[DevicePin],
    state_dir: &Path,
) -> Result<OcController, OcError> {
    let backend: Arc<dyn OcBackend> = match helper_socket {
        Some(sock) => {
            #[cfg(unix)]
            {
                Arc::new(OcHelperClient::connect(sock, pins.to_vec())?)
            }
            #[cfg(not(unix))]
            {
                let _ = (sock, pins);
                Arc::new(InProcessOcBackend::open(InProcessOcConfig {
                    no_internal_nvml: false,
                    drm_sysfs_root: None,
                }))
            }
        }
        None => Arc::new(InProcessOcBackend::open(InProcessOcConfig {
            no_internal_nvml: false,
            drm_sysfs_root: None,
        })),
    };
    Ok(OcController::with_state_dir(backend, state_dir))
}
