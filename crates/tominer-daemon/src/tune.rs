//! Tier 2 isolated single-GPU stabilized roofline autotuner (`tominer tune`).
//!
//! Drives [`tominer_hwmon::TuneStateMachine`] with an isolated single-GPU subprocess
//! (`TOMINER_INTERNAL_TUNE_WORKER=1`, `TOMINER_INTERNAL_ISOLATE_GPU=<pci>`),
//! disk checkpointing (`tune-state-<pci>.json`), `exit 72` crash recovery + blacklisting,
//! guaranteed OC rollback, and transparent human-readable TOML emission.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tominer_core::config::{load_toml_file, EnvConfig};
use tominer_core::exit_codes::{
    EXIT_CLI_ERROR, EXIT_ERROR, EXIT_FREEZE_WATCHDOG, EXIT_GPU_FAULT, EXIT_OK,
};
use tominer_core::protocol::ActiveJob;
use tominer_core::types::{DeviceDescriptor, DeviceVendor, PciBusId};
use tominer_hal::{HitRecord, StreamPriority};
use tominer_hwmon::{
    checkpoint_path, default_tuned_output_path, DevicePin, GpuSensorSampler, InProcessOcBackend,
    InProcessOcConfig, OcApplyStatus, OcBackend, OcController, OcError, SamplerConfig,
    StepMeasurement, TuneAction, TuneConfig, TuneDeviceMetadata, TuneStateMachine,
};
#[cfg(any(unix, windows))]
use tominer_hwmon::OcHelperClient;
use tominer_pearl::{
    prepare_gpu_job_with_version, to_hal_geometry, verify_candidate, GpuHashrateMeter,
    QualifiedProfile, SliceExecutor,
};

use crate::cli::TuneArgs;
use crate::gpu_runtime::discover_compute_targets;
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

/// Resolves `--loss` precedence (`CLI > config.toml [tuning].tune_loss_pct > TOMINER_TUNE_LOSS > 3.0`)
/// and optional `oc_helper_socket` / `state_dir` from `config.toml` and environment variables.
fn resolve_tune_loss_and_defaults(
    args: &TuneArgs,
) -> Result<(f64, PathBuf, Option<PathBuf>), (i32, String)> {
    let env_cfg = EnvConfig::from_env().map_err(|e| (EXIT_CLI_ERROR, e.to_string()))?;

    let toml_cfg = if let Some(ref path) = args.config {
        Some(load_toml_file(path).map_err(|e| (EXIT_ERROR, e.to_string()))?)
    } else {
        let default_cfg = Path::new("config.toml");
        if default_cfg.is_file() {
            load_toml_file(default_cfg).ok()
        } else {
            None
        }
    };

    let loss = args
        .loss
        .or_else(|| toml_cfg.as_ref().and_then(|t| t.tuning.tune_loss_pct))
        .or(env_cfg.tune_loss_pct)
        .unwrap_or(3.0);

    let state_dir = args
        .state_dir
        .clone()
        .or_else(|| std::env::var_os("TOMINER_STATE_DIR").map(PathBuf::from))
        .or_else(|| toml_cfg.as_ref().and_then(|t| t.api.state_dir.clone()))
        .unwrap_or_else(|| PathBuf::from("."));

    let oc_helper_socket = args
        .oc_helper_socket
        .clone()
        .or_else(|| {
            toml_cfg
                .as_ref()
                .and_then(|t| t.tuning.oc_helper_socket.clone())
                .filter(|p| !p.as_os_str().is_empty())
        })
        .or(env_cfg.oc_helper_socket);

    Ok((loss, state_dir, oc_helper_socket))
}

/// Validates `tominer tune` CLI arguments (`exit 2` on out-of-range values).
pub fn validate_tune_args(args: &TuneArgs, resolved_loss: f64) -> Result<(), String> {
    if !resolved_loss.is_finite() || !(1.0..=25.0).contains(&resolved_loss) {
        return Err(format!(
            "invalid --loss {resolved_loss}: must be in 1.0..=25.0"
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
    let (resolved_loss, state_dir, oc_helper_socket) = match resolve_tune_loss_and_defaults(args) {
        Ok(v) => v,
        Err((code, msg)) => {
            eprintln!("error: {msg}");
            return code;
        }
    };
    if let Err(msg) = validate_tune_args(args, resolved_loss) {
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

    if let Err(err) = fs::create_dir_all(&state_dir) {
        eprintln!(
            "error: failed to create state dir '{}': {err}",
            state_dir.display()
        );
        return EXIT_ERROR;
    }

    let tune_cfg = TuneConfig {
        device: args.device.clone(),
        loss_budget_pct: resolved_loss,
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

    let hw = GpuSensorSampler::query_hardware_info_once(&dev.pci_bus_id);
    let meta = build_device_metadata(&dev, &hw);
    let pin = DevicePin {
        pci_bus_id: dev.pci_bus_id.clone(),
        uuid: (!dev.uuid.is_empty())
            .then(|| dev.uuid.clone())
            .or(hw.uuid),
    };

    let mut oc_controller = match build_oc_controller(
        oc_helper_socket.as_deref(),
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
            Ok(mut loaded) => {
                if !matches!(loaded.next_action(), TuneAction::Done(_)) {
                    eprintln!("Resuming tune sweep from checkpoint {}", ckpt_file.display());
                    loaded
                } else {
                    // Previous sweep already completed; remove stale checkpoint and start fresh.
                    let _ = fs::remove_file(&ckpt_file);
                    match TuneStateMachine::new(tune_cfg, meta.clone(), env!("CARGO_PKG_VERSION")) {
                        Ok(m) => m,
                        Err(e) => {
                            eprintln!("error: {e}");
                            return EXIT_ERROR;
                        }
                    }
                }
            }
            Err(err) => {
                eprintln!("warning: ignoring unreadable checkpoint {}: {err}", ckpt_file.display());
                let _ = fs::remove_file(&ckpt_file);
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

        let _ = oc_controller.heartbeat();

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
                    match oc_controller.apply_pinned(&pin, &spec) {
                        Ok(res) if res.status == OcApplyStatus::SkippedUnprivileged => {
                            eprintln!(
                                "error: OC write skipped due to insufficient privileges on {} (run as root/Administrator or pass --oc-helper-socket)",
                                dev.pci_bus_id
                            );
                            exit_code = EXIT_ERROR;
                            break;
                        }
                        Ok(_) => {}
                        Err(err) => {
                            eprintln!(
                                "error: OC apply for {:?} on {} failed: {err}",
                                stage, dev.pci_bus_id
                            );
                            exit_code = EXIT_ERROR;
                            break;
                        }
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
                    &oc_controller,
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
                    TrialOutcome::Interrupted => {
                        let _ = fs::remove_file(&result_path);
                        eprintln!("Tune interrupted by signal; rolling back OC...");
                        let _ = oc_controller.rollback_all();
                        let _ = sm.save_checkpoint();
                        return EXIT_OK;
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
                // Remove completed checkpoint so subsequent `tominer tune` runs start a fresh sweep.
                let _ = fs::remove_file(&ckpt_file);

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
                let _ = fs::remove_file(&ckpt_file);
                break;
            }
        }
    }

    if !applied_final {
        let _ = oc_controller.rollback_all();
    }

    exit_code
}

/// Environment variable capping settle + measurement windows to `<= 2 s` for fast tests.
pub const ENV_TUNE_FAST_TEST: &str = "TOMINER_TUNE_FAST_TEST";

const MAX_TUNE_VERIFY_HITS: usize = 16;

fn is_fast_test_mode() -> bool {
    std::env::var(ENV_TUNE_FAST_TEST)
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn effective_trial_durations(settle_secs: u64, measure_secs: u64, fast_test: bool) -> (Duration, Duration) {
    let measure_clamped = measure_secs.clamp(1, 120);
    if fast_test {
        (
            Duration::from_secs(settle_secs).min(Duration::from_secs(1)),
            Duration::from_secs(measure_clamped).min(Duration::from_secs(1)),
        )
    } else {
        (
            Duration::from_secs(settle_secs),
            Duration::from_secs(measure_clamped),
        )
    }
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

    let fast_test = is_fast_test_mode();
    let (settle_dur, measure_dur) = effective_trial_durations(settle_secs, measure_secs, fast_test);

    // Discover and open ONLY the assigned isolated GPU + verified `.prlkb` bundle.
    let targets = match discover_compute_targets(false, false, None, Some(pci.as_str())) {
        Ok(t) => t,
        Err((code, detail)) => {
            eprintln!("error: failed to load compute target for {pci}: {detail}");
            return code;
        }
    };
    let Some(target) = targets.into_iter().next() else {
        eprintln!("error: no compute target or verified .prlkb bundle found for GPU {pci}");
        return EXIT_ERROR;
    };

    let dev = match target.backend.open_device(&target.identity) {
        Ok(d) => d,
        Err(err) => {
            eprintln!("error: open_device({pci}) failed: {err}");
            return EXIT_GPU_FAULT;
        }
    };
    let active_stream = match dev.create_stream(StreamPriority::High) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: create_stream(High) on {pci} failed: {err}");
            return EXIT_GPU_FAULT;
        }
    };
    let shadow_stream = match dev.create_stream(StreamPriority::Low) {
        Ok(s) => s,
        Err(err) => {
            let _ = dev.destroy_stream(active_stream);
            eprintln!("error: create_stream(Low) on {pci} failed: {err}");
            return EXIT_GPU_FAULT;
        }
    };

    let clock = dev.probe_loaded_clocks(active_stream).unwrap_or_default();
    let lane = match dev.load_lane(&target.bundle, clock, None) {
        Ok(l) => l,
        Err(err) => {
            let _ = dev.destroy_stream(shadow_stream);
            let _ = dev.destroy_stream(active_stream);
            eprintln!("error: load_lane({pci}) failed: {err}");
            return EXIT_GPU_FAULT;
        }
    };

    // Use compact geometry in fast-test mode or <1 GiB devices; DefaultArch in production.
    let use_compact = fast_test || target.identity.total_vram_bytes < (1024 * 1024 * 1024);
    let params = if use_compact {
        QualifiedProfile::SelfTestCompact.params()
    } else {
        QualifiedProfile::DefaultArch.params()
    };

    let mut header_76b = [0u8; 76];
    for (i, b) in header_76b.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(29).wrapping_add(11);
    }
    let mut target_be = [0xffu8; 32];
    target_be[0] = 0x00;
    target_be[1] = 0x00;
    if use_compact {
        target_be[2] = 0x01;
    } else {
        target_be[2] = 0x08;
    }

    let gpu_job = match prepare_gpu_job_with_version(
        dev.as_ref(),
        lane.jobprep_module(),
        shadow_stream,
        &header_76b,
        params,
        3,
    ) {
        Ok(j) => j,
        Err(err) => {
            let _ = dev.destroy_stream(shadow_stream);
            let _ = dev.destroy_stream(active_stream);
            eprintln!("error: prepare_gpu_job({pci}) failed: {err}");
            return EXIT_GPU_FAULT;
        }
    };

    let geom = to_hal_geometry(&params);
    let tile_cfg = lane.default_tile_config(&geom);
    let persist_bytes = tile_cfg.a_band_bytes.min(gpu_job.noise_a_buf.bytes);
    if persist_bytes > 0 {
        let _ = dev.configure_l2_persistence(
            active_stream,
            gpu_job.noise_a_buf.ptr,
            persist_bytes,
            0.75,
        );
    }

    let mut slice_exec = match SliceExecutor::new(dev.as_ref(), lane.as_ref()) {
        Ok(exec) => exec,
        Err(err) => {
            let _ = dev.reset_l2_persistence(active_stream);
            gpu_job.free_all(dev.as_ref());
            let _ = dev.destroy_stream(shadow_stream);
            let _ = dev.destroy_stream(active_stream);
            eprintln!("error: SliceExecutor init({pci}) failed: {err}");
            return EXIT_GPU_FAULT;
        }
    };

    let cancel_pinned = match dev.alloc_pinned_mapped(64) {
        Ok(p) => p,
        Err(err) => {
            let _ = dev.reset_l2_persistence(active_stream);
            slice_exec.free_all(dev.as_ref());
            gpu_job.free_all(dev.as_ref());
            let _ = dev.destroy_stream(shadow_stream);
            let _ = dev.destroy_stream(active_stream);
            eprintln!("error: alloc_pinned_mapped({pci}) failed: {err}");
            return EXIT_GPU_FAULT;
        }
    };
    // SAFETY: `cancel_pinned.host_ptr` is a valid 64-byte coherent mapped host buffer
    // exclusively owned by this trial process until `free_pinned_mapped` below.
    let cancel_atomic = unsafe { &*(cancel_pinned.host_ptr as *const AtomicU32) };
    cancel_atomic.store(0, Ordering::Release);

    let sampler_cfg = SamplerConfig {
        disabled: false,
        disable_amd: false,
        disable_nvidia: false,
        target_pcis: vec![pci.clone()],
        drm_sysfs_root: None,
        poll_interval: Duration::from_millis(500),
    };
    let mut bg_sampler = GpuSensorSampler::start(sampler_cfg.clone()).ok();

    let search_m = params.search_m();
    let macs_per_tile =
        u64::from(params.rows_pattern) * u64::from(params.cols_pattern) * u64::from(params.k);
    let mut current_nonce: u64 = 1;
    let mut next_row_start: u32 = 0;

    // 1. Settle window: run real GPU NoisyGEMM slices to stabilize clocks & thermals.
    let settle_deadline = Instant::now() + settle_dur;
    while !settle_dur.is_zero() && Instant::now() < settle_deadline {
        let slice_rows = (params.rows_pattern * 8).min(search_m - next_row_start);
        if next_row_start == 0 {
            if let Err(err) = gpu_job.prepare_nonce_on_stream(
                dev.as_ref(),
                lane.jobprep_module(),
                active_stream,
                current_nonce,
                3,
            ) {
                if let Some(ref mut s) = bg_sampler {
                    s.stop();
                }
                let _ = dev.reset_l2_persistence(active_stream);
                slice_exec.free_all(dev.as_ref());
                gpu_job.free_all(dev.as_ref());
                let _ = dev.free_pinned_mapped(cancel_pinned);
                let _ = dev.destroy_stream(shadow_stream);
                let _ = dev.destroy_stream(active_stream);
                eprintln!("error: settle prepare_nonce failed on {pci}: {err}");
                return EXIT_GPU_FAULT;
            }
        }
        if let Err(err) = slice_exec.execute_slice(
            dev.as_ref(),
            active_stream,
            &gpu_job,
            &target_be,
            next_row_start,
            slice_rows,
            current_nonce,
            1,
            cancel_pinned.device_ptr,
            0,
        ) {
            if let Some(ref mut s) = bg_sampler {
                s.stop();
            }
            let _ = dev.reset_l2_persistence(active_stream);
            slice_exec.free_all(dev.as_ref());
            gpu_job.free_all(dev.as_ref());
            let _ = dev.free_pinned_mapped(cancel_pinned);
            let _ = dev.destroy_stream(shadow_stream);
            let _ = dev.destroy_stream(active_stream);
            eprintln!("error: settle GPU slice failed on {pci}: {err}");
            return EXIT_GPU_FAULT;
        }
        next_row_start += slice_rows;
        if next_row_start >= search_m {
            next_row_start = 0;
            current_nonce = current_nonce.wrapping_add(1);
        }
    }

    // 2. Measurement window: run back-to-back GPU NoisyGEMM slices while sampling sensors.
    let mut temp_sum = 0.0_f64;
    let mut temp_cnt = 0_u32;
    let mut power_sum = 0.0_f64;
    let mut power_cnt = 0_u32;
    let mut last_sensor_read = Instant::now() - Duration::from_secs(1);

    let mut meter = GpuHashrateMeter::new();
    let mut collected_hits: Vec<HitRecord> = Vec::with_capacity(MAX_TUNE_VERIFY_HITS);
    let mut slice_fault: Option<String> = None;

    let measure_start = Instant::now();
    let measure_deadline = measure_start + measure_dur;
    loop {
        let slice_rows = (params.rows_pattern * 8).min(search_m - next_row_start);
        let slice_tiles =
            u64::from(slice_rows / params.rows_pattern) * u64::from(params.n / params.cols_pattern);

        let slice_start = Instant::now();
        let slice_res = (|| -> Result<Vec<HitRecord>, tominer_pearl::SelfTestError> {
            if next_row_start == 0 {
                gpu_job.prepare_nonce_on_stream(
                    dev.as_ref(),
                    lane.jobprep_module(),
                    active_stream,
                    current_nonce,
                    3,
                )?;
            }
            slice_exec.execute_slice(
                dev.as_ref(),
                active_stream,
                &gpu_job,
                &target_be,
                next_row_start,
                slice_rows,
                current_nonce,
                2,
                cancel_pinned.device_ptr,
                0,
            )
        })();
        match slice_res {
            Ok(hits) => {
                let slice_elapsed = slice_start.elapsed();
                if let Err(err) = meter.record_slice(slice_tiles, macs_per_tile, slice_elapsed) {
                    slice_fault = Some(format!("hashrate meter overflow: {err}"));
                    break;
                }
                for rec in hits {
                    if collected_hits.len() < MAX_TUNE_VERIFY_HITS {
                        collected_hits.push(rec);
                    } else {
                        break;
                    }
                }
            }
            Err(err) => {
                slice_fault = Some(format!("GPU slice launch failed: {err}"));
                break;
            }
        }

        if last_sensor_read.elapsed() >= Duration::from_millis(250) {
            last_sensor_read = Instant::now();
            let snap = match bg_sampler.as_ref() {
                Some(s) => s.snapshot(),
                None => Arc::new(GpuSensorSampler::sample_once(&sampler_cfg)),
            };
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
        }

        next_row_start += slice_rows;
        if next_row_start >= search_m {
            next_row_start = 0;
            current_nonce = current_nonce.wrapping_add(1);
        }

        if Instant::now() >= measure_deadline {
            break;
        }
    }
    let measure_elapsed = measure_start.elapsed();

    if let Some(ref mut s) = bg_sampler {
        s.stop();
    }

    if let Some(err) = slice_fault {
        let _ = dev.reset_l2_persistence(active_stream);
        slice_exec.free_all(dev.as_ref());
        gpu_job.free_all(dev.as_ref());
        let _ = dev.free_pinned_mapped(cancel_pinned);
        let _ = dev.destroy_stream(shadow_stream);
        let _ = dev.destroy_stream(active_stream);
        eprintln!("error: {err} on {pci}");
        return EXIT_GPU_FAULT;
    }

    // Ensure at least one sensor sample if the loop finished faster than 250 ms.
    if temp_cnt == 0 && power_cnt == 0 {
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
    }

    // 3. Verify collected GPU hits against CPU `pow_ref` (`verify_candidate`) off the hot loop.
    let mut pow_ref_errors: u64 = 0;
    if !collected_hits.is_empty() {
        let bench_job = ActiveJob {
            job_generation: 2,
            job_id: "tune-bench".to_string(),
            header_76b,
            target_be,
            clean_jobs: true,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params,
        };

        for rec in &collected_hits {
            match gpu_job.open_plain_proof(rec.nonce, rec.tile_row, rec.tile_col) {
                Ok(proof) => {
                    if let Err(err) = verify_candidate(&bench_job, &proof, Some(&rec.sample_words))
                    {
                        eprintln!(
                            "warning: tune pow_ref rejected hit nonce=0x{:016x} ({},{}): {err}",
                            rec.nonce, rec.tile_row, rec.tile_col
                        );
                        pow_ref_errors = pow_ref_errors.saturating_add(1);
                    }
                }
                Err(e) => {
                    eprintln!("warning: tune failed to open PlainProof for {pci}: {e}");
                    pow_ref_errors = pow_ref_errors.saturating_add(1);
                }
            }
        }
    }

    let _ = dev.reset_l2_persistence(active_stream);
    slice_exec.free_all(dev.as_ref());
    gpu_job.free_all(dev.as_ref());
    let _ = dev.free_pinned_mapped(cancel_pinned);
    let _ = dev.destroy_stream(shadow_stream);
    let _ = dev.destroy_stream(active_stream);

    let meter_snap = meter.snapshot();
    let elapsed_secs = measure_elapsed.as_secs_f64();
    let hashrate_hs = if elapsed_secs > 0.0 && meter_snap.total_hashes > 0 {
        (meter_snap.total_hashes as f64) / elapsed_secs
    } else {
        meter_snap.hashrate_instant_hs
    };

    let meas = StepMeasurement {
        hashrate_hs,
        power_w: (power_cnt > 0).then(|| (power_sum / f64::from(power_cnt)) as f32),
        temperature_c: (temp_cnt > 0).then(|| (temp_sum / f64::from(temp_cnt)) as f32),
        pow_ref_errors,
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
    Interrupted,
}

fn spawn_isolated_trial(
    exe: &Path,
    pci: &PciBusId,
    settle_secs: u64,
    measure_secs: u64,
    result_path: &Path,
    oc_controller: &OcController,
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

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `getpid()` is safe and async-signal-safe; inside `pre_exec` ONLY async-signal-safe
        // libc functions (`prctl`, `getppid`, `_exit`) are invoked with zero allocations or locks.
        let expected_parent_pid = unsafe { libc::getpid() };
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::getppid() != expected_parent_pid {
                    libc::_exit(0);
                }
                Ok(())
            });
        }
    }

    #[cfg(windows)]
    let job = crate::supervisor::JobObjectGuard::create_kill_on_close().ok();

    let Ok(mut child) = cmd.spawn() else {
        return TrialOutcome::FaultOrCrash(EXIT_GPU_FAULT);
    };

    #[cfg(windows)]
    if let Some(ref j) = job {
        let _ = j.assign_child(&child);
    }

    let started = Instant::now();
    let hard_deadline = Duration::from_secs(settle_secs.saturating_add(measure_secs).saturating_add(60));
    let mut last_hb = Instant::now();

    let status = loop {
        if shutdown_requested() {
            let _ = child.kill();
            let _ = child.wait();
            return TrialOutcome::Interrupted;
        }
        if started.elapsed() >= hard_deadline {
            eprintln!(
                "warning: isolated trial on {pci} exceeded hard deadline ({}s); killing trial subprocess",
                hard_deadline.as_secs()
            );
            let _ = child.kill();
            let _ = child.wait();
            return TrialOutcome::FaultOrCrash(EXIT_FREEZE_WATCHDOG);
        }
        if last_hb.elapsed() >= Duration::from_secs(4) {
            let _ = oc_controller.heartbeat();
            last_hb = Instant::now();
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => std::thread::sleep(Duration::from_millis(100)),
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return TrialOutcome::FaultOrCrash(EXIT_GPU_FAULT);
            }
        }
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

fn build_device_metadata(
    dev: &DeviceDescriptor,
    hw: &tominer_hwmon::GpuHardwareInfo,
) -> TuneDeviceMetadata {
    let (
        nominal_lcore_mhz,
        fallback_nominal_power_w,
        fallback_min_power_w,
        supports_vddc_offset,
        min_vddc_offset_mv,
    ) = match dev.vendor {
        DeviceVendor::Nvidia => (1800, 250, 125, false, 0),
        DeviceVendor::Amd => (2100, 200, 100, true, -200),
    };

    let nominal_power_w = hw
        .power_default_w
        .filter(|w| w.is_finite() && *w >= 30.0 && *w <= 1500.0)
        .map(|w| w.round() as u32)
        .unwrap_or(fallback_nominal_power_w);
    let min_power_w = hw
        .power_min_w
        .filter(|w| w.is_finite() && *w >= 20.0)
        .map(|w| (w.round() as u32).min(nominal_power_w))
        .unwrap_or_else(|| fallback_min_power_w.min(nominal_power_w));

    let pci_vendor_device = hw
        .pci_vendor_device
        .map(|(v, d)| format!("{v:04x}:{d:04x}"))
        .unwrap_or_else(|| read_pci_vendor_device(&dev.pci_bus_id));

    TuneDeviceMetadata {
        vendor: dev.vendor,
        gpu_model: dev.name.clone(),
        pci_vendor_device,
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
            #[cfg(any(unix, windows))]
            {
                Arc::new(OcHelperClient::connect(sock, pins.to_vec())?)
            }
            #[cfg(not(any(unix, windows)))]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_trial_durations_honor_step_secs() {
        let (settle, measure) = effective_trial_durations(20, 45, false);
        assert_eq!(settle, Duration::from_secs(20));
        assert_eq!(measure, Duration::from_secs(45));

        let (settle2, measure2) = effective_trial_durations(5, 120, false);
        assert_eq!(settle2, Duration::from_secs(5));
        assert_eq!(measure2, Duration::from_secs(120));
    }

    #[test]
    fn fast_test_trial_durations_cap_at_2s_total() {
        let (settle, measure) = effective_trial_durations(20, 60, true);
        assert!(settle + measure <= Duration::from_secs(2));
        assert_eq!(settle, Duration::from_secs(1));
        assert_eq!(measure, Duration::from_secs(1));
    }
}
