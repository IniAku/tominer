//! Worker process runtime (`TOMINER_INTERNAL_WORKER=1`).
//!
//! Pins `CUDA_MODULE_LOADING=LAZY` and `CUDA_DEVICE_ORDER=PCI_BUS_ID` before spawning any
//! threads, attaches to `TOMINER_INTERNAL_IPC_FD` for `PRLI` handshake, and runs either:
//! - Shared Multi-GPU Mode (default): `PoolManager` + `tominer_api::serve` + `start_gpu_runtime`.
//! - Isolated Single-GPU Mode (`TOMINER_INTERNAL_ISOLATE_GPU=<pci>`): zero pool connections and
//!   zero HTTP server; communicates exclusively with the supervisor broker over `PRLI` IPC.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;
use tominer_api::{ApiState, DefaultControlBridge, PoolSwitchResponse};
use tominer_core::config::ResolvedConfig;
use tominer_core::exit_codes::{
    DRAIN_ALL_RETIRED_SECS, DRAIN_GPU_FAULT_SECS, EXIT_ALL_GPUS_RETIRED, EXIT_CONFIG_RELOAD,
    EXIT_ERROR, EXIT_FREEZE_WATCHDOG, EXIT_GPU_FAULT, EXIT_OK,
};
use tominer_core::ipc::{
    read_frame, write_frame, IncrementalFrameReader, IpcEnvelope, SupervisorToWorker,
    WorkerToSupervisor,
};
use tominer_core::logging::{init_logging, LogConfig};
use tominer_core::pause_mask::{PauseMask, RigPauseTable, BIT_API, BIT_SCHEDULE, BIT_THERMAL};
use tominer_core::protocol::{ActiveJob, ChallengeTask, PearlMiningParams, ProofEncoding};
use tominer_core::types::{
    GpuLifecycleState, GpuRuntimeSnapshot, GpuSensors, PauseReason, PciBusId, PoolRuntimeSnapshot,
    RigRuntimeSnapshot, RuntimeStage, WorkerDeviceDescriptor,
};
use tominer_hal::{
    GpuDevice, GpuIdentity, QuarantineConfig, StreamPriority, VerifiedBundle,
};
use tominer_hwmon::{RigSensorSnapshot, CONTROL_TICK_SECS, SAMPLER_POLL_INTERVAL};
use tominer_pearl::{
    encode_plain_proof_wire, run_startup_selftest, AbortFanout, CandidateHit, GpuChallengeRunner,
    ProofWorker, ProofWorkerConfig, ProofWorkerEvent, SelfTestFaultInjection, StalePolicy,
};
use tominer_stratum::{
    ChallengeSolver, ChannelChallengeSolver, CpuBlake3ChallengeSolver, PoolManager,
    PoolManagerConfig, PoolManagerHandle, PoolSwitchCommand, ShareOutcome, ShareOutcomeEvent,
};

use crate::cli::DaemonRuntimeOpts;
use crate::gpu_pipeline::{qualify_specialized_lanes, GpuExecutionPipeline};
use crate::gpu_runtime::{
    discover_compute_targets, gpu_selected_by_config, start_gpu_runtime,
};
use crate::hotkeys;
use crate::hwmon_wiring;
use crate::list_devices::discover_devices;
use crate::supervisor::{
    next_ipc_seq, now_unix_ms, now_unix_secs, FaultReportFile, FreezeReportFile,
    ENV_INTERNAL_FAULT_REPORT_PATH, ENV_INTERNAL_FREEZE_REPORT_PATH, ENV_INTERNAL_RECONFIG_COUNT,
    ENV_INTERNAL_RECONFIG_LAST_AGO,
};
#[cfg(unix)]
use crate::supervisor::ENV_INTERNAL_IPC_FD;
use crate::tips;

#[cfg(unix)]
use std::os::unix::io::FromRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;

#[cfg(unix)]
type IpcStream = UnixStream;
#[cfg(windows)]
type IpcStream = std::net::TcpStream;

/// Extracted fields from the supervisor's initial `HelloAck` frame.
#[derive(Debug, Clone)]
struct HandshakeInfo {
    assigned_pci: Option<String>,
    prior_fault_count: u32,
    prior_freeze_count: u32,
    vram_quarantine_required: bool,
}

/// Entry point when `TOMINER_INTERNAL_WORKER=1`.
pub fn run_worker(cfg: ResolvedConfig, daemon_opts: DaemonRuntimeOpts) -> i32 {
    // Pin CUDA driver environment BEFORE spawning any Tokio or background threads
    // (unless explicitly opted out via `TOMINER_KEEP_CUDA_ENV=1`).
    if std::env::var("TOMINER_KEEP_CUDA_ENV").as_deref() != Ok("1") {
        std::env::set_var("CUDA_MODULE_LOADING", "LAZY");
        std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    }

    #[cfg(unix)]
    let (mut ipc_stream, handshake) = {
        let mut s = match attach_unix_ipc_fd() {
            Ok(s) => s,
            Err(err) => {
                eprintln!("error: worker failed to attach to IPC fd: {err}");
                return EXIT_ERROR;
            }
        };
        let h = match read_hello_ack(&mut s) {
            Ok(h) => h,
            Err(err) => {
                eprintln!("error: worker IPC handshake failed: {err}");
                return EXIT_ERROR;
            }
        };
        (Some(s), h)
    };

    #[cfg(windows)]
    let (mut ipc_stream, handshake) = if std::env::var_os(
        crate::broker::ipc_transport::ENV_INTERNAL_IPC_ADDR,
    )
    .is_some()
    {
        let mut s = match crate::broker::ipc_transport::connect_worker_from_env() {
            Ok(s) => s,
            Err(err) => {
                eprintln!("error: worker failed to connect to supervisor IPC: {err}");
                return EXIT_ERROR;
            }
        };
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
        let h = match read_hello_ack(&mut s) {
            Ok(h) => h,
            Err(err) => {
                eprintln!("error: worker IPC handshake failed: {err}");
                return EXIT_ERROR;
            }
        };
        (Some(s), h)
    } else {
        (
            None,
            HandshakeInfo {
                assigned_pci: std::env::var(crate::supervisor::ENV_INTERNAL_ISOLATE_GPU).ok(),
                prior_fault_count: 0,
                prior_freeze_count: 0,
                vram_quarantine_required: false,
            },
        )
    };

    #[cfg(feature = "test-harness")]
    if let Ok(scenario) = std::env::var("TOMINER_TEST_SCENARIO") {
        if let Some(ref mut stream) = ipc_stream {
            if let Err(err) = send_worker_ready(stream, &cfg, &handshake, "test_harness") {
                eprintln!("error: failed to send WorkerReady in test scenario: {err}");
                return EXIT_ERROR;
            }
            return test_scenarios::run_test_scenario(&scenario, &cfg, &handshake, stream);
        }
        #[cfg(windows)]
        return test_scenarios::run_test_scenario_no_ipc(&scenario, &cfg, &handshake);
        #[cfg(not(windows))]
        {
            eprintln!("error: missing IPC stream for test scenario '{scenario}'");
            return EXIT_ERROR;
        }
    }

    // Initialize structured logging in production worker mode.
    let _ = init_logging(&LogConfig {
        level: cfg.log_level,
        format: cfg.log_format,
        file: cfg.log_file.clone(),
        append: cfg.log_append,
        max_size_mb: cfg.log_max_size_mb,
        max_files: cfg.log_max_files,
        rotation: cfg.log_rotation,
        timezone: cfg.timezone,
        no_color: cfg.no_color,
        force_color: false,
    });

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("tominer-worker")
        .build()
    {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error: failed to create Tokio runtime: {err}");
            return EXIT_ERROR;
        }
    };

    rt.block_on(async move {
        if handshake.assigned_pci.is_some() {
            let Some(stream) = ipc_stream else {
                tracing::error!("isolated worker started without supervisor IPC stream");
                return EXIT_ERROR;
            };
            run_isolated_worker_async(cfg, daemon_opts, handshake, stream).await
        } else {
            if let Some(ref mut stream) = ipc_stream {
                if let Err(err) = send_worker_ready(stream, &cfg, &handshake, "m0_scaffold") {
                    tracing::error!("worker failed to send WorkerReady: {err}");
                    return EXIT_ERROR;
                }
            }
            run_shared_worker_core(cfg, daemon_opts, handshake, ipc_stream).await
        }
    })
}

#[cfg(unix)]
fn attach_unix_ipc_fd() -> Result<UnixStream, String> {
    let raw_fd_str = std::env::var(ENV_INTERNAL_IPC_FD)
        .map_err(|_| format!("missing {ENV_INTERNAL_IPC_FD}"))?;
    let fd: i32 = raw_fd_str
        .parse()
        .map_err(|_| format!("invalid {ENV_INTERNAL_IPC_FD}='{raw_fd_str}'"))?;
    if fd < 0 {
        return Err(format!("negative IPC fd {fd}"));
    }
    // SAFETY: The supervisor created this Unix socketpair, cleared `FD_CLOEXEC` on `child_fd`
    // inside `pre_exec`, closed its copy of `child_fd`, and transferred exclusive ownership to
    // this worker process.
    let stream = unsafe { UnixStream::from_raw_fd(fd) };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    Ok(stream)
}

fn read_hello_ack(ipc: &mut IpcStream) -> Result<HandshakeInfo, String> {
    let (_, env): (_, IpcEnvelope<SupervisorToWorker>) =
        read_frame(ipc).map_err(|e| format!("reading HelloAck: {e}"))?;

    match env.body {
        SupervisorToWorker::HelloAck {
            assigned_pci,
            prior_fault_count,
            prior_freeze_count,
            vram_quarantine_required,
            ..
        } => Ok(HandshakeInfo {
            assigned_pci,
            prior_fault_count,
            prior_freeze_count,
            vram_quarantine_required,
        }),
        other => Err(format!("expected HelloAck, received {other:?}")),
    }
}

fn build_worker_descriptors(
    cfg: &ResolvedConfig,
    assigned_pci: Option<&str>,
    active_lane: &str,
) -> Vec<WorkerDeviceDescriptor> {
    let discovered = discover_devices(cfg.disable_gpu_amd, cfg.disable_gpu_nvidia);
    discovered
        .into_iter()
        .filter(|d| assigned_pci.is_none_or(|pci| pci == d.pci_bus_id.as_str()))
        .map(|d| WorkerDeviceDescriptor {
            id: d.id,
            vendor: d.vendor,
            name: d.name,
            pci_bus_id: d.pci_bus_id,
            uuid: d.uuid,
            arch_target: d.arch_target,
            vram_mib: d.vram_mib,
            compute_units: d.compute_units,
            backend: d.backend,
            active_lane: active_lane.to_string(),
        })
        .collect()
}

fn send_worker_ready(
    ipc: &mut IpcStream,
    cfg: &ResolvedConfig,
    handshake: &HandshakeInfo,
    active_lane: &str,
) -> Result<(), String> {
    let devices = build_worker_descriptors(cfg, handshake.assigned_pci.as_deref(), active_lane);
    let ready = IpcEnvelope {
        seq: next_ipc_seq(),
        sent_at_ms: now_unix_ms(),
        body: WorkerToSupervisor::WorkerReady {
            worker_pid: std::process::id(),
            devices,
        },
    };
    write_frame(ipc, &ready, 0).map_err(|e| format!("writing WorkerReady: {e}"))
}

fn send_ipc_locked(ipc_write: &Mutex<IpcStream>, body: WorkerToSupervisor) {
    let env = IpcEnvelope {
        seq: next_ipc_seq(),
        sent_at_ms: now_unix_ms(),
        body,
    };
    if let Ok(mut guard) = ipc_write.lock() {
        let _ = write_frame(&mut *guard, &env, 0);
    }
}

fn apply_pause_mask_bits(mask_store: &PauseMask, bits: u8) {
    for (bit, reason) in [
        (BIT_THERMAL, PauseReason::Thermal),
        (BIT_SCHEDULE, PauseReason::Schedule),
        (BIT_API, PauseReason::Api),
    ] {
        if bits & bit != 0 {
            mask_store.set(reason);
        } else {
            mask_store.clear(reason);
        }
    }
}

fn write_fault_report_file(pci: &str, driver_code: i64, stage: &str, detail: &str) {
    if let Ok(path) = std::env::var(ENV_INTERNAL_FAULT_REPORT_PATH) {
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let report = FaultReportFile {
            pci_bus_id: pci.to_string(),
            driver_code,
            stage: stage.to_string(),
            detail: detail.to_string(),
            timestamp_unix: now_secs,
        };
        if let Ok(json) = serde_json::to_string_pretty(&report) {
            let _ = std::fs::write(std::path::PathBuf::from(path), json);
        }
    }
}

fn write_freeze_report_file(pci: &str, device: &str, elapsed_secs: u64) {
    if let Ok(path) = std::env::var(ENV_INTERNAL_FREEZE_REPORT_PATH) {
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let report = FreezeReportFile {
            device: device.to_string(),
            pci: pci.to_string(),
            elapsed_secs,
            timestamp_unix: now_secs,
        };
        if let Ok(json) = serde_json::to_string_pretty(&report) {
            let _ = std::fs::write(std::path::PathBuf::from(path), json);
        }
    }
}

/// Isolated single-GPU worker mode (`--isolate-gpus`):
/// zero `PoolManager`, zero Axum HTTP server, communicates exclusively with broker over `PRLI` IPC.
async fn run_isolated_worker_async(
    cfg: ResolvedConfig,
    daemon_opts: DaemonRuntimeOpts,
    handshake: HandshakeInfo,
    ipc_stream: IpcStream,
) -> i32 {
    let assigned_pci = handshake
        .assigned_pci
        .clone()
        .expect("isolated worker requires assigned_pci");

    let ipc_write = match ipc_stream.try_clone() {
        Ok(s) => Arc::new(Mutex::new(s)),
        Err(err) => {
            tracing::error!("failed to clone IPC stream: {err}");
            return EXIT_ERROR;
        }
    };
    let _ = ipc_stream.set_read_timeout(Some(Duration::from_millis(100)));

    let (exit_tx, mut exit_rx) = oneshot::channel::<i32>();
    let exit_tx = Arc::new(Mutex::new(Some(exit_tx)));
    let trigger_exit = {
        let exit_tx = Arc::clone(&exit_tx);
        move |code: i32| {
            if let Ok(mut guard) = exit_tx.lock() {
                if let Some(tx) = guard.take() {
                    let _ = tx.send(code);
                }
            }
        }
    };

    // Probe optional GPU compute backend (NVIDIA CUDA or AMD HIP) + `.prlkb` bundle for `assigned_pci`.
    let gpu_target: Option<(Arc<dyn tominer_hal::ComputeBackend>, GpuIdentity, Arc<VerifiedBundle>)> =
        match discover_compute_targets(
            cfg.disable_gpu_amd,
            cfg.disable_gpu_nvidia,
            daemon_opts.kernel_bundle.as_deref(),
            Some(&assigned_pci),
        ) {
            Ok(mut list) => list
                .drain(..)
                .next()
                .map(|t| (t.backend, t.identity, t.bundle)),
            Err(_) => {
                send_ipc_locked(
                    &ipc_write,
                    WorkerToSupervisor::GpuStateChanged {
                        pci_bus_id: assigned_pci,
                        state: GpuLifecycleState::Retired,
                        error: Some("kernel bundle verification failed".to_string()),
                    },
                );
                return EXIT_ALL_GPUS_RETIRED;
            }
        };

    #[derive(Clone)]
    struct BrokerJobAssignment {
        job: ActiveJob,
        nonce_start: u64,
        nonce_stride: u64,
    }

    let pause_mask = Arc::new(PauseMask::new(0));
    let current_job_gen = Arc::new(AtomicU64::new(0));
    let abort_fanout = Arc::new(AbortFanout::new());
    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let (job_tx, job_rx) = watch::channel::<Option<BrokerJobAssignment>>(None);
    let (challenge_tx, mut challenge_rx) =
        mpsc::channel::<(ChallengeTask, CancellationToken)>(16);
    let challenge_cancels: Arc<Mutex<HashMap<u64, CancellationToken>>> =
        Arc::new(Mutex::new(HashMap::new()));

    // Spawn dedicated GPU thread (or control-plane heartbeat) after mandatory self-test.
    let mut gpu_thread: Option<std::thread::JoinHandle<()>> = None;
    let proof_worker_shared: Arc<std::sync::RwLock<Option<ProofWorker>>> =
        Arc::new(std::sync::RwLock::new(None));
    let drained_shares = Arc::new(AtomicU64::new(0));
    let dropped_shares = Arc::new(AtomicU64::new(0));

    if let Some((backend, identity, bundle)) = gpu_target {
        let dev: Box<dyn GpuDevice> = match backend.open_device(&identity) {
            Ok(d) => d,
            Err(err) => {
                send_ipc_locked(
                    &ipc_write,
                    WorkerToSupervisor::GpuStateChanged {
                        pci_bus_id: assigned_pci,
                        state: GpuLifecycleState::Retired,
                        error: Some(format!("open_device failed: {err}")),
                    },
                );
                return EXIT_ALL_GPUS_RETIRED;
            }
        };

        let mut quarantined_vram_mib: u32 = 0;
        if handshake.vram_quarantine_required {
            send_ipc_locked(
                &ipc_write,
                WorkerToSupervisor::GpuStateChanged {
                    pci_bus_id: assigned_pci.clone(),
                    state: GpuLifecycleState::VramChecking,
                    error: None,
                },
            );
            if let Err(err) = dev.attach_vram_check_bundle(&bundle) {
                tracing::warn!(
                    pci = %assigned_pci,
                    error = %err,
                    "failed to attach vram_check kernel bundle before isolated post-fault quarantine check"
                );
            }
            match dev
                .vram_quarantine()
                .run_post_fault_check(&QuarantineConfig::default())
            {
                Ok(report) => {
                    quarantined_vram_mib = report.quarantined_mib as u32;
                }
                Err(err) => {
                    send_ipc_locked(
                        &ipc_write,
                        WorkerToSupervisor::GpuStateChanged {
                            pci_bus_id: assigned_pci,
                            state: GpuLifecycleState::Retired,
                            error: Some(format!("post-fault vram_check failed: {err}")),
                        },
                    );
                    return EXIT_ALL_GPUS_RETIRED;
                }
            }
        }

        let active_stream = match dev.create_stream(StreamPriority::High) {
            Ok(s) => s,
            Err(err) => {
                send_ipc_locked(
                    &ipc_write,
                    WorkerToSupervisor::GpuStateChanged {
                        pci_bus_id: assigned_pci,
                        state: GpuLifecycleState::Retired,
                        error: Some(format!("create_stream(High) failed: {err}")),
                    },
                );
                return EXIT_ALL_GPUS_RETIRED;
            }
        };
        let shadow_stream = match dev.create_stream(StreamPriority::Low) {
            Ok(s) => s,
            Err(err) => {
                let _ = dev.destroy_stream(active_stream);
                send_ipc_locked(
                    &ipc_write,
                    WorkerToSupervisor::GpuStateChanged {
                        pci_bus_id: assigned_pci,
                        state: GpuLifecycleState::Retired,
                        error: Some(format!("create_stream(Low) failed: {err}")),
                    },
                );
                return EXIT_ALL_GPUS_RETIRED;
            }
        };

        let clock = dev.probe_loaded_clocks(active_stream).unwrap_or_default();
        let lane = match dev.load_lane(&bundle, clock, None) {
            Ok(l) => l,
            Err(err) => {
                let _ = dev.destroy_stream(shadow_stream);
                let _ = dev.destroy_stream(active_stream);
                send_ipc_locked(
                    &ipc_write,
                    WorkerToSupervisor::GpuStateChanged {
                        pci_bus_id: assigned_pci,
                        state: GpuLifecycleState::Retired,
                        error: Some(format!("load_lane failed: {err}")),
                    },
                );
                return EXIT_ALL_GPUS_RETIRED;
            }
        };
        let mut compact128_mod = match dev.load_compact128_module(&bundle) {
            Ok(opt) => opt,
            Err(err) => {
                tracing::warn!(
                    pci = %assigned_pci,
                    error = %err,
                    "failed to load compact128 kernel module in isolated worker; falling back to standard lane"
                );
                None
            }
        };
        let (drv_maj, drv_min) = backend.driver_version();
        let (free_vram, total_vram) = dev
            .free_and_total_vram()
            .unwrap_or((identity.total_vram_bytes, identity.total_vram_bytes));
        tracing::info!(
            pci = %identity.pci_bdf,
            vendor = %identity.vendor,
            arch = %identity.arch_tag,
            driver = format_args!("{drv_maj}.{drv_min}"),
            lane = %lane.artifact_id(),
            gemm_symbol = %lane.gemm_symbol(),
            compact128 = ?compact128_mod.as_ref().map(|(id, _)| id.as_str()),
            basis_gather = lane.supports_basis_gather(),
            smem_carveout_pct = ?lane.smem_carveout_pct(),
            vram_free_mib = free_vram / (1024 * 1024),
            vram_total_mib = total_vram / (1024 * 1024),
            "isolated GPU runtime probe diagnostics"
        );

        send_ipc_locked(
            &ipc_write,
            WorkerToSupervisor::GpuStateChanged {
                pci_bus_id: assigned_pci.clone(),
                state: GpuLifecycleState::SelfTesting,
                error: None,
            },
        );

        let report = match run_startup_selftest(
            dev.as_ref(),
            lane.as_ref(),
            shadow_stream,
            active_stream,
            SelfTestFaultInjection::None,
        ) {
            Ok(r) => {
                if let Err(spec_err) = qualify_specialized_lanes(
                    dev.as_ref(),
                    lane.as_ref(),
                    compact128_mod.as_ref(),
                    shadow_stream,
                    active_stream,
                ) {
                    let mut recovered = false;
                    if let Some((art_id, mod_h)) = compact128_mod.take() {
                        tracing::warn!(
                            pci = %assigned_pci,
                            compact128 = %art_id,
                            fallback_lane = %lane.artifact_id(),
                            error = %spec_err,
                            "compact128 specialized lane self-test failed; unloading and falling back to standard lane"
                        );
                        let _ = dev.unload_module(mod_h);
                        if let Err(fb_err) = qualify_specialized_lanes(
                            dev.as_ref(),
                            lane.as_ref(),
                            None,
                            shadow_stream,
                            active_stream,
                        ) {
                            let _ = dev.destroy_stream(shadow_stream);
                            let _ = dev.destroy_stream(active_stream);
                            send_ipc_locked(
                                &ipc_write,
                                WorkerToSupervisor::GpuStateChanged {
                                    pci_bus_id: assigned_pci,
                                    state: GpuLifecycleState::Retired,
                                    error: Some(format!("specialized self-test failed: {fb_err}")),
                                },
                            );
                            return EXIT_ALL_GPUS_RETIRED;
                        }
                        recovered = true;
                    }
                    if !recovered {
                        let _ = dev.destroy_stream(shadow_stream);
                        let _ = dev.destroy_stream(active_stream);
                        send_ipc_locked(
                            &ipc_write,
                            WorkerToSupervisor::GpuStateChanged {
                                pci_bus_id: assigned_pci,
                                state: GpuLifecycleState::Retired,
                                error: Some(format!("specialized self-test failed: {spec_err}")),
                            },
                        );
                        return EXIT_ALL_GPUS_RETIRED;
                    }
                }
                r
            }
            Err(err) => {
                let _ = dev.destroy_stream(shadow_stream);
                let _ = dev.destroy_stream(active_stream);
                send_ipc_locked(
                    &ipc_write,
                    WorkerToSupervisor::GpuStateChanged {
                        pci_bus_id: assigned_pci,
                        state: GpuLifecycleState::Retired,
                        error: Some(format!("startup self-test failed: {err}")),
                    },
                );
                return EXIT_ALL_GPUS_RETIRED;
            }
        };

        // Self-test passed -> send WorkerReady so broker transitions /readyz -> 200.
        let reported_lane_id = compact128_mod
            .as_ref()
            .map(|(id, _)| id.clone())
            .unwrap_or_else(|| report.artifact_id.clone());
        let mut descriptors =
            build_worker_descriptors(&cfg, Some(&assigned_pci), &reported_lane_id);
        if descriptors.is_empty() {
            let d = identity.to_device_descriptor(0, true);
            descriptors.push(WorkerDeviceDescriptor {
                id: d.id,
                vendor: d.vendor,
                name: d.name,
                pci_bus_id: d.pci_bus_id,
                uuid: d.uuid,
                arch_target: d.arch_target,
                vram_mib: d.vram_mib,
                compute_units: d.compute_units,
                backend: d.backend,
                active_lane: reported_lane_id.clone(),
            });
        }
        send_ipc_locked(
            &ipc_write,
            WorkerToSupervisor::WorkerReady {
                worker_pid: std::process::id(),
                devices: descriptors,
            },
        );

        let pow_ref_rejected = Arc::new(AtomicU64::new(0));
        let pow_ref_rejected_cb = Arc::clone(&pow_ref_rejected);
        let drained_shares_cb = Arc::clone(&drained_shares);
        let dropped_shares_cb = Arc::clone(&dropped_shares);
        let ipc_for_proof = Arc::clone(&ipc_write);
        let trigger_for_proof = trigger_exit.clone();
        let mut consecutive_mismatches = 0u32;

        let pw = match ProofWorker::spawn(
            ProofWorkerConfig {
                stale_policy: StalePolicy {
                    send_stales: cfg.send_stales,
                    ..StalePolicy::default()
                },
                ..ProofWorkerConfig::default()
            },
            Arc::clone(&current_job_gen),
            move |ev| match ev {
                ProofWorkerEvent::Verified(share) => {
                    consecutive_mismatches = 0;
                    match encode_plain_proof_wire(&share.plain_proof, ProofEncoding::Zstd) {
                        Ok(encoded) => {
                            send_ipc_locked(
                                &ipc_for_proof,
                                WorkerToSupervisor::VerifiedShare {
                                    pci_bus_id: share.pci_bus_id.as_str().to_string(),
                                    job_generation: share.job_generation,
                                    job_id: share.job_id,
                                    plain_proof_encoded: encoded,
                                    encoding: ProofEncoding::Zstd,
                                    reported_hs: share.reported_hs,
                                },
                            );
                            drained_shares_cb.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(err) => {
                            dropped_shares_cb.fetch_add(1, Ordering::Relaxed);
                            tracing::warn!(error = %err, "failed to encode PlainProof for IPC");
                        }
                    }
                }
                ProofWorkerEvent::StaleDropped { .. } => {
                    dropped_shares_cb.fetch_add(1, Ordering::Relaxed);
                }
                ProofWorkerEvent::PowRefMismatch { pci_bus_id, .. } => {
                    pow_ref_rejected_cb.fetch_add(1, Ordering::Relaxed);
                    dropped_shares_cb.fetch_add(1, Ordering::Relaxed);
                    consecutive_mismatches = consecutive_mismatches.saturating_add(1);
                    if consecutive_mismatches >= 8 {
                        let detail = format!(
                            "consecutive CPU pow_ref errors ({consecutive_mismatches}) exceeded threshold"
                        );
                        write_fault_report_file(pci_bus_id.as_str(), -1, "pow_ref_gate", &detail);
                        send_ipc_locked(
                            &ipc_for_proof,
                            WorkerToSupervisor::FaultReport {
                                pci_bus_id: pci_bus_id.as_str().to_string(),
                                driver_code: -1,
                                stage: "pow_ref_gate".to_string(),
                                detail,
                            },
                        );
                        trigger_for_proof(EXIT_GPU_FAULT);
                    }
                }
            },
        ) {
            Ok(pw) => pw,
            Err(err) => {
                let _ = dev.destroy_stream(shadow_stream);
                let _ = dev.destroy_stream(active_stream);
                tracing::error!(error = %err, "failed to spawn ProofWorker in isolated worker");
                return EXIT_GPU_FAULT;
            }
        };

        if let Ok(mut g) = proof_worker_shared.write() {
            *g = Some(pw);
        }
        let proof_worker_for_gpu = Arc::clone(&proof_worker_shared);

        let pci_bus_id = identity.pci_bdf.to_pci_bus_id();
        let active_lane_name = reported_lane_id;
        let ipc_for_gpu = Arc::clone(&ipc_write);
        let pause_for_gpu = Arc::clone(&pause_mask);
        let abort_for_gpu = Arc::clone(&abort_fanout);
        let shutdown_for_gpu = Arc::clone(&shutdown_flag);
        let job_gen_for_gpu = Arc::clone(&current_job_gen);
        let trigger_for_gpu = trigger_exit.clone();
        let mut job_rx_gpu = job_rx.clone();
        let vram_budget_mib = cfg.vram_budget_mib;
        let iter_profile_enabled = cfg.iter_profile;
        let dropped_shares_gpu = Arc::clone(&dropped_shares);
        let wd_last_progress = Arc::new(AtomicU64::new(now_unix_ms()));
        let wd_active_mining = Arc::new(AtomicBool::new(false));
        let wd_last_progress_task = Arc::clone(&wd_last_progress);
        let wd_active_mining_task = Arc::clone(&wd_active_mining);
        let wd_pci = pci_bus_id.as_str().to_string();
        let wd_dev_name = identity.name.clone();
        let wd_ipc = Arc::clone(&ipc_write);
        let wd_trigger = trigger_exit.clone();
        let wd_shutdown = Arc::clone(&shutdown_flag);
        if daemon_opts.watchdog_timeout_secs > 0 {
            let timeout_secs = daemon_opts.watchdog_timeout_secs;
            tokio::spawn(async move {
                let mut iv = tokio::time::interval(Duration::from_secs(1));
                iv.tick().await;
                while !wd_shutdown.load(Ordering::Acquire) {
                    iv.tick().await;
                    if !wd_active_mining_task.load(Ordering::Acquire) {
                        continue;
                    }
                    let last = wd_last_progress_task.load(Ordering::Acquire);
                    let elapsed_secs = now_unix_ms().saturating_sub(last) / 1_000;
                    if elapsed_secs >= timeout_secs {
                        tracing::error!(
                            pci = %wd_pci,
                            elapsed_secs,
                            timeout_secs,
                            "isolated GPU freeze watchdog triggered; exiting 74"
                        );
                        write_freeze_report_file(&wd_pci, &wd_dev_name, elapsed_secs);
                        send_ipc_locked(
                            &wd_ipc,
                            WorkerToSupervisor::FreezeReport {
                                pci_bus_id: wd_pci.clone(),
                                elapsed_secs,
                            },
                        );
                        wd_trigger(EXIT_FREEZE_WATCHDOG);
                        break;
                    }
                }
            });
        }

        let (gpu_chal_tx, mut gpu_chal_rx) =
            mpsc::channel::<(ChallengeTask, CancellationToken)>(8);
        let chal_ipc = Arc::clone(&ipc_write);
        let chal_cancels_cpu = Arc::clone(&challenge_cancels);
        tokio::spawn(async move {
            while let Some((task, cancel)) = challenge_rx.recv().await {
                if gpu_chal_tx.try_send((task.clone(), cancel.clone())).is_err() {
                    let cid = task.challenge_id;
                    if let Some(sol) = CpuBlake3ChallengeSolver.solve(task, cancel).await {
                        send_ipc_locked(
                            &chal_ipc,
                            WorkerToSupervisor::ChallengeResponse {
                                challenge_id: sol.challenge_id,
                                solution_hex: format!("{:016x}{}", sol.nonce, sol.hash_hex),
                            },
                        );
                    }
                    if let Ok(mut guard) = chal_cancels_cpu.lock() {
                        guard.remove(&cid);
                    }
                }
            }
        });

        let chal_cancels_gpu = Arc::clone(&challenge_cancels);
        let handle = std::thread::Builder::new()
            .name(format!("tominer-iso-{}", assigned_pci))
            .spawn(move || {
                let cancel_pinned = match dev.alloc_pinned_mapped(64) {
                    Ok(p) => p,
                    Err(err) => {
                        let detail = format!("alloc_pinned_mapped failed: {err}");
                        write_fault_report_file(pci_bus_id.as_str(), -1, "init", &detail);
                        send_ipc_locked(
                            &ipc_for_gpu,
                            WorkerToSupervisor::FaultReport {
                                pci_bus_id: pci_bus_id.as_str().to_string(),
                                driver_code: -1,
                                stage: "init".to_string(),
                                detail,
                            },
                        );
                        trigger_for_gpu(EXIT_GPU_FAULT);
                        return;
                    }
                };
                // SAFETY: `cancel_pinned.host_ptr` is a valid 64-byte coherent mapped host buffer.
                let cancel_atomic = unsafe { &*(cancel_pinned.host_ptr as *const AtomicU32) };
                cancel_atomic.store(0, Ordering::Release);
                // SAFETY: Pointer remains live until `unregister_gpu` is called before `free_pinned_mapped`.
                unsafe {
                    abort_for_gpu.register_pinned_ptr(0, cancel_pinned.host_ptr as *const AtomicU32);
                }

                let mut pipeline = match GpuExecutionPipeline::new(
                    dev.as_ref(),
                    compact128_mod,
                    vram_budget_mib,
                    iter_profile_enabled,
                ) {
                    Ok(p) => p,
                    Err(err) => {
                        abort_for_gpu.unregister_gpu(0);
                        let _ = dev.free_pinned_mapped(cancel_pinned);
                        let _ = dev.destroy_stream(shadow_stream);
                        let _ = dev.destroy_stream(active_stream);
                        let detail = format!("GpuExecutionPipeline init failed: {err}");
                        write_fault_report_file(pci_bus_id.as_str(), -1, "init", &detail);
                        send_ipc_locked(
                            &ipc_for_gpu,
                            WorkerToSupervisor::FaultReport {
                                pci_bus_id: pci_bus_id.as_str().to_string(),
                                driver_code: -1,
                                stage: "init".to_string(),
                                detail,
                            },
                        );
                        trigger_for_gpu(EXIT_GPU_FAULT);
                        return;
                    }
                };

                let challenge_runner = GpuChallengeRunner::new();
                let mut nonce_prefix: u64 = 0;
                let mut nonce_stride: u64 = 1;
                let mut nonce_counter: u64 = 0;
                let mut slices_completed: u64 = 0;
                let mut last_slice_ms: u64 = 0;
                let mut last_hb = Instant::now();

                while !shutdown_for_gpu.load(Ordering::Acquire) {
                    if let Ok((task, cancel)) = gpu_chal_rx.try_recv() {
                        let cid = task.challenge_id;
                        pipeline.cancel_and_drain_in_flight(
                            dev.as_ref(),
                            active_stream,
                            shadow_stream,
                            cancel_atomic,
                        );
                        if let Ok(Some(sol)) = challenge_runner.solve_on_gpu(
                            dev.as_ref(),
                            lane.challenge_module(),
                            active_stream,
                            &task,
                            &cancel,
                        ) {
                            send_ipc_locked(
                                &ipc_for_gpu,
                                WorkerToSupervisor::ChallengeResponse {
                                    challenge_id: sol.challenge_id,
                                    solution_hex: format!("{:016x}{}", sol.nonce, sol.hash_hex),
                                },
                            );
                        }
                        if let Ok(mut guard) = chal_cancels_gpu.lock() {
                            guard.remove(&cid);
                        }
                    }

                    let paused = pause_for_gpu.is_paused();
                    pipeline.set_paused(paused);
                    if paused {
                        pipeline.cancel_and_drain_in_flight(
                            dev.as_ref(),
                            active_stream,
                            shadow_stream,
                            cancel_atomic,
                        );
                        wd_active_mining.store(false, Ordering::Release);
                        wd_last_progress.store(now_unix_ms(), Ordering::Release);
                        if last_hb.elapsed() >= Duration::from_secs(1) {
                            last_hb = Instant::now();
                            send_ipc_locked(
                                &ipc_for_gpu,
                                WorkerToSupervisor::TelemetryHeartbeat {
                                    pci_bus_id: pci_bus_id.as_str().to_string(),
                                    state: GpuLifecycleState::Paused,
                                    hashrate_hs: 0.0,
                                    slices_completed,
                                    last_slice_ms,
                                    pow_ref_rejected_hits: pow_ref_rejected
                                        .load(Ordering::Relaxed),
                                    quarantined_vram_mib,
                                    active_lane: active_lane_name.clone(),
                                },
                            );
                        }
                        std::thread::sleep(Duration::from_millis(50));
                        continue;
                    }

                    if job_rx_gpu.has_changed().unwrap_or(false) || pipeline.active_job().is_none() {
                        let latest = job_rx_gpu.borrow_and_update().clone();
                        match latest {
                            Some(assigned) => {
                                job_gen_for_gpu
                                    .store(assigned.job.job_generation, Ordering::Release);
                                match pipeline.bind_job(
                                    dev.as_ref(),
                                    lane.as_ref(),
                                    active_stream,
                                    shadow_stream,
                                    assigned.job,
                                ) {
                                    Ok(is_new) => {
                                        if is_new {
                                            nonce_prefix = assigned.nonce_start;
                                            nonce_stride = assigned.nonce_stride.max(1);
                                            nonce_counter = 0;
                                        }
                                        wd_last_progress.store(now_unix_ms(), Ordering::Release);
                                        wd_active_mining.store(true, Ordering::Release);
                                    }
                                    Err(err) => {
                                        wd_active_mining.store(false, Ordering::Release);
                                        let detail = format!("GPU jobprep failed: {err}");
                                        write_fault_report_file(
                                            pci_bus_id.as_str(),
                                            -1,
                                            "jobprep",
                                            &detail,
                                        );
                                        send_ipc_locked(
                                            &ipc_for_gpu,
                                            WorkerToSupervisor::FaultReport {
                                                pci_bus_id: pci_bus_id.as_str().to_string(),
                                                driver_code: -1,
                                                stage: "jobprep".to_string(),
                                                detail,
                                            },
                                        );
                                        trigger_for_gpu(EXIT_GPU_FAULT);
                                        break;
                                    }
                                }
                            }
                            None => {
                                pipeline.clear_job(dev.as_ref(), active_stream, shadow_stream);
                                wd_active_mining.store(false, Ordering::Release);
                                wd_last_progress.store(now_unix_ms(), Ordering::Release);
                                if last_hb.elapsed() >= Duration::from_secs(1) {
                                    last_hb = Instant::now();
                                    send_ipc_locked(
                                        &ipc_for_gpu,
                                        WorkerToSupervisor::TelemetryHeartbeat {
                                            pci_bus_id: pci_bus_id.as_str().to_string(),
                                            state: GpuLifecycleState::Mining,
                                            hashrate_hs: 0.0,
                                            slices_completed,
                                            last_slice_ms,
                                            pow_ref_rejected_hits: pow_ref_rejected
                                                .load(Ordering::Relaxed),
                                            quarantined_vram_mib,
                                            active_lane: active_lane_name.clone(),
                                        },
                                    );
                                }
                                std::thread::sleep(Duration::from_millis(50));
                                continue;
                            }
                        }
                    }

                    if pipeline.active_job().is_none() {
                        wd_active_mining.store(false, Ordering::Release);
                        wd_last_progress.store(now_unix_ms(), Ordering::Release);
                        std::thread::sleep(Duration::from_millis(25));
                        continue;
                    }

                    let step_res = pipeline.step_ping_pong(
                        dev.as_ref(),
                        active_stream,
                        shadow_stream,
                        cancel_atomic,
                        cancel_pinned.device_ptr,
                        |count| {
                            let n = count.max(1);
                            let mut out = Vec::with_capacity(n as usize);
                            for _ in 0..n {
                                let v = (nonce_prefix & !0xFFFF_FFFF_FFFF)
                                    | ((nonce_prefix.wrapping_add(nonce_counter))
                                        & 0xFFFF_FFFF_FFFF);
                                nonce_counter =
                                    nonce_counter.wrapping_add(nonce_stride) & 0xFFFF_FFFF_FFFF;
                                out.push(v);
                            }
                            out
                        },
                    );
                    match step_res {
                        Ok(out) => {
                            wd_last_progress
                                .store(pipeline.last_progress_epoch_ms(), Ordering::Release);
                            if out.cancelled {
                                continue;
                            }
                            last_slice_ms = out.step_elapsed.as_millis() as u64;
                            slices_completed = slices_completed.saturating_add(1);
                            let hs = out
                                .meter_snapshot
                                .hashrate_1m_hs
                                .max(out.meter_snapshot.hashrate_instant_hs);

                            if last_hb.elapsed() >= Duration::from_secs(1) {
                                last_hb = Instant::now();
                                send_ipc_locked(
                                    &ipc_for_gpu,
                                    WorkerToSupervisor::TelemetryHeartbeat {
                                        pci_bus_id: pci_bus_id.as_str().to_string(),
                                        state: GpuLifecycleState::Mining,
                                        hashrate_hs: hs,
                                        slices_completed,
                                        last_slice_ms,
                                        pow_ref_rejected_hits: pow_ref_rejected
                                            .load(Ordering::Relaxed),
                                        quarantined_vram_mib,
                                        active_lane: active_lane_name.clone(),
                                    },
                                );
                            }

                            if !out.hits.is_empty() {
                                if let (Some(job), Some(gpu_job), Some(frame)) = (
                                    pipeline.active_job(),
                                    pipeline.active_gpu_job(),
                                    pipeline.active_frame(),
                                ) {
                                    for &rec in &out.hits {
                                        if let Ok(plain_proof) = gpu_job.open_plain_proof(
                                            rec.nonce,
                                            rec.tile_row,
                                            rec.tile_col,
                                        ) {
                                            let cand = CandidateHit {
                                                gpu_index: 0,
                                                pci_bus_id: pci_bus_id.clone(),
                                                job: Arc::clone(job),
                                                frame: Arc::clone(frame),
                                                hit_record: rec,
                                                plain_proof,
                                                reported_hs: hs,
                                            };
                                            if let Ok(pw_guard) = proof_worker_for_gpu.read() {
                                                if let Some(ref pw) = *pw_guard {
                                                    if pw.try_submit_candidate(cand).is_err() {
                                                        dropped_shares_gpu
                                                            .fetch_add(1, Ordering::Relaxed);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            wd_active_mining.store(false, Ordering::Release);
                            let detail = format!("GPU slice launch failed: {err}");
                            write_fault_report_file(pci_bus_id.as_str(), -1, "gemm_slice", &detail);
                            send_ipc_locked(
                                &ipc_for_gpu,
                                WorkerToSupervisor::FaultReport {
                                    pci_bus_id: pci_bus_id.as_str().to_string(),
                                    driver_code: -1,
                                    stage: "gemm_slice".to_string(),
                                    detail,
                                },
                            );
                            trigger_for_gpu(EXIT_GPU_FAULT);
                            break;
                        }
                    }
                }

                wd_active_mining.store(false, Ordering::Release);
                abort_for_gpu.unregister_gpu(0);
                pipeline.teardown(dev.as_ref(), active_stream, shadow_stream);
                let _ = dev.free_pinned_mapped(cancel_pinned);
                let _ = dev.destroy_stream(shadow_stream);
                let _ = dev.destroy_stream(active_stream);
            });

        match handle {
            Ok(h) => gpu_thread = Some(h),
            Err(err) => {
                tracing::error!(error = %err, "failed to spawn isolated GPU thread");
                return EXIT_ERROR;
            }
        }
    } else {
        // Headless / no-GPU control-plane standby mode.
        let descriptors = build_worker_descriptors(&cfg, Some(&assigned_pci), "control_plane");
        let ready = IpcEnvelope {
            seq: next_ipc_seq(),
            sent_at_ms: now_unix_ms(),
            body: WorkerToSupervisor::WorkerReady {
                worker_pid: std::process::id(),
                devices: descriptors,
            },
        };
        if let Ok(mut guard) = ipc_write.lock() {
            let _ = write_frame(&mut *guard, &ready, 0);
        }

        let chal_ipc = Arc::clone(&ipc_write);
        tokio::spawn(async move {
            while let Some((task, cancel)) = challenge_rx.recv().await {
                if let Some(sol) = CpuBlake3ChallengeSolver.solve(task, cancel).await {
                    send_ipc_locked(
                        &chal_ipc,
                        WorkerToSupervisor::ChallengeResponse {
                            challenge_id: sol.challenge_id,
                            solution_hex: format!("{:016x}{}", sol.nonce, sol.hash_hex),
                        },
                    );
                }
            }
        });

        let hb_ipc = Arc::clone(&ipc_write);
        let hb_pci = assigned_pci.clone();
        let hb_pause = Arc::clone(&pause_mask);
        let hb_shutdown = Arc::clone(&shutdown_flag);
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_secs(1));
            iv.tick().await;
            while !hb_shutdown.load(Ordering::Acquire) {
                iv.tick().await;
                let st = if hb_pause.is_paused() {
                    GpuLifecycleState::Paused
                } else {
                    GpuLifecycleState::Mining
                };
                send_ipc_locked(
                    &hb_ipc,
                    WorkerToSupervisor::TelemetryHeartbeat {
                        pci_bus_id: hb_pci.clone(),
                        state: st,
                        hashrate_hs: 0.0,
                        slices_completed: 0,
                        last_slice_ms: 0,
                        pow_ref_rejected_hits: 0,
                        quarantined_vram_mib: 0,
                        active_lane: "control_plane".to_string(),
                    },
                );
            }
        });
    }

    // IPC reader thread receiving AssignJob / CancelJob / SetPauseMask / ChallengeRequest / Shutdown.
    let trigger_from_ipc = trigger_exit.clone();
    let ipc_write_for_reader = Arc::clone(&ipc_write);
    let pause_for_reader = Arc::clone(&pause_mask);
    let abort_for_reader = Arc::clone(&abort_fanout);
    let job_gen_for_reader = Arc::clone(&current_job_gen);
    let cancels_for_reader = Arc::clone(&challenge_cancels);
    let pci_for_reader = assigned_pci.clone();

    std::thread::Builder::new()
        .name("tominer-iso-ipc".to_string())
        .spawn(move || {
            let mut stream = ipc_stream;
            let mut frame_reader = IncrementalFrameReader::new();
            let mut mining_params = PearlMiningParams::default_arch();
            loop {
                match frame_reader.read_frame::<_, SupervisorToWorker>(&mut stream) {
                    Ok((hdr, env)) => match env.body {
                        SupervisorToWorker::AssignJob {
                            job_generation,
                            job_id,
                            header_76b,
                            target_be,
                            clean_jobs,
                            cert_version,
                            nonce_start,
                            nonce_stride,
                        } => {
                            if clean_jobs || hdr.is_urgent() {
                                abort_for_reader.signal_all();
                            }
                            job_gen_for_reader.store(job_generation, Ordering::Release);
                            let _ = job_tx.send(Some(BrokerJobAssignment {
                                job: ActiveJob {
                                    job_generation,
                                    job_id,
                                    header_76b,
                                    target_be,
                                    clean_jobs,
                                    cert_version,
                                    height: None,
                                    diff: None,
                                    params: mining_params,
                                },
                                nonce_start,
                                nonce_stride,
                            }));
                        }
                        SupervisorToWorker::CancelJob {
                            superseded_generation,
                        } => {
                            abort_for_reader.signal_all();
                            if job_gen_for_reader.load(Ordering::Acquire) <= superseded_generation {
                                let _ = job_tx.send(None);
                            }
                        }
                        SupervisorToWorker::UpdateMiningParams {
                            m,
                            n,
                            k,
                            rank,
                            rows_pattern,
                            cols_pattern,
                        } => {
                            let h = rows_pattern.parse::<u32>().unwrap_or(mining_params.rows_pattern);
                            let w = cols_pattern.parse::<u32>().unwrap_or(mining_params.cols_pattern);
                            let candidate = PearlMiningParams {
                                m,
                                n,
                                k,
                                rank,
                                rows_pattern: h,
                                cols_pattern: w,
                            };
                            if candidate.validate().is_ok() {
                                mining_params = candidate;
                            }
                        }
                        SupervisorToWorker::SetPauseMask { pci_bus_id, mask } => {
                            if pci_bus_id == pci_for_reader {
                                apply_pause_mask_bits(&pause_for_reader, mask);
                            }
                        }
                        SupervisorToWorker::ChallengeRequest {
                            challenge_id,
                            seed_hex,
                            difficulty,
                        } => {
                            if let Ok(task) = ChallengeTask::new(challenge_id, &seed_hex, difficulty)
                            {
                                let token = CancellationToken::new();
                                if let Ok(mut guard) = cancels_for_reader.lock() {
                                    guard.insert(challenge_id, token.clone());
                                }
                                let _ = challenge_tx.try_send((task, token));
                            }
                        }
                        SupervisorToWorker::ChallengeCancel { challenge_id } => {
                            if let Ok(mut guard) = cancels_for_reader.lock() {
                                if let Some(tok) = guard.remove(&challenge_id) {
                                    tok.cancel();
                                }
                            }
                        }
                        SupervisorToWorker::Ping { nonce } => {
                            send_ipc_locked(
                                &ipc_write_for_reader,
                                WorkerToSupervisor::Pong { nonce },
                            );
                        }
                        SupervisorToWorker::RequestShutdown { .. } => {
                            trigger_from_ipc(EXIT_OK);
                            break;
                        }
                        SupervisorToWorker::HelloAck { .. } => {}
                    },
                    Err(tominer_core::ipc::IpcError::Io(ref ioe))
                        if matches!(
                            ioe.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) =>
                    {
                        continue;
                    }
                    Err(_) => {
                        trigger_from_ipc(EXIT_OK);
                        break;
                    }
                }
            }
        })
        .ok();

    let exit_code = tokio::select! {
        res = &mut exit_rx => res.unwrap_or(EXIT_OK),
        _ = tokio::signal::ctrl_c() => EXIT_OK,
    };

    shutdown_flag.store(true, Ordering::Release);
    abort_fanout.signal_all();
    if let Some(handle) = gpu_thread {
        let _ = tokio::time::timeout(
            Duration::from_secs(DRAIN_GPU_FAULT_SECS),
            tokio::task::spawn_blocking(move || {
                let _ = handle.join();
            }),
        )
        .await;
    }
    // ShareFinalizer: drain ProofWorker queue cleanly (bounded by 5 s DRAIN_GPU_FAULT_SECS)
    // before emitting DrainComplete to the supervisor broker.
    if let Some(pw) = proof_worker_shared.write().ok().and_then(|mut g| g.take()) {
        let _ = tokio::time::timeout(
            Duration::from_secs(DRAIN_GPU_FAULT_SECS),
            tokio::task::spawn_blocking(move || {
                pw.shutdown();
            }),
        )
        .await;
    }

    send_ipc_locked(
        &ipc_write,
        WorkerToSupervisor::DrainComplete {
            drained_shares: drained_shares.load(Ordering::Acquire).min(u32::MAX as u64) as u32,
            dropped_shares: dropped_shares.load(Ordering::Acquire).min(u32::MAX as u64) as u32,
        },
    );

    exit_code
}

async fn run_shared_worker_core(
    cfg: ResolvedConfig,
    daemon_opts: DaemonRuntimeOpts,
    handshake: HandshakeInfo,
    ipc_stream: Option<IpcStream>,
) -> i32 {
    let (exit_tx, mut exit_rx) = oneshot::channel::<i32>();
    let exit_tx = Arc::new(std::sync::Mutex::new(Some(exit_tx)));

    let trigger_exit = {
        let exit_tx = Arc::clone(&exit_tx);
        move |code: i32| {
            if let Ok(mut guard) = exit_tx.lock() {
                if let Some(tx) = guard.take() {
                    let _ = tx.send(code);
                }
            }
        }
    };

    // Build initial runtime snapshot and pause table (filtering by `--devices` & `--devices-pci`).
    let discovered = discover_devices(cfg.disable_gpu_amd, cfg.disable_gpu_nvidia);
    let gpu_snaps: Vec<GpuRuntimeSnapshot> = discovered
        .into_iter()
        .filter(|d| {
            handshake
                .assigned_pci
                .as_deref()
                .is_none_or(|pci| pci == d.pci_bus_id.as_str())
                && gpu_selected_by_config(&cfg, d.id, &d.pci_bus_id)
        })
        .map(|d| GpuRuntimeSnapshot {
            id: d.id,
            name: d.name,
            vendor: d.vendor,
            arch: d.arch_target,
            pci_bus_id: d.pci_bus_id,
            sensors: GpuSensors::default(),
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
        })
        .collect();

    let pcis: Vec<_> = gpu_snaps.iter().map(|g| g.pci_bus_id.clone()).collect();
    let pause_table = Arc::new(RigPauseTable::new(pcis.clone()));

    let pool_urls: Vec<String> = cfg.pools.iter().map(|p| p.display_url()).collect();
    let initial_pool = PoolRuntimeSnapshot {
        url: pool_urls.first().cloned().unwrap_or_default(),
        ping_ms: None,
        difficulty: None,
        connected: false,
        user: cfg.identity.raw_user.clone(),
        wallet: cfg.identity.raw_user.clone(),
        worker: cfg.identity.raw_worker.clone().unwrap_or_default(),
        index: 0,
        pools: pool_urls,
    };

    let mut rig_snap = RigRuntimeSnapshot::new(env!("CARGO_PKG_VERSION"), initial_pool, gpu_snaps);
    rig_snap.stage = RuntimeStage::Initializing;
    let snapshot = Arc::new(ArcSwap::from_pointee(rig_snap));

    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let (oc_plans, oc_specs) =
        match hwmon_wiring::resolve_gpu_oc_plans(&cfg, &snapshot.load().gpus, &cwd) {
            Ok(pair) => pair,
            Err(err) => {
                tracing::error!("{err}");
                return EXIT_ERROR;
            }
        };

    let mut sensor_sampler = match hwmon_wiring::start_sensor_sampler(&cfg, &pcis) {
        Ok(s) => Some(s),
        Err(err) => {
            tracing::warn!("failed to start GPU sensor sampler: {err}");
            None
        }
    };
    let initial_sensor_snap = sensor_sampler.as_ref().map(|s| s.snapshot());
    if let Some(ref s) = initial_sensor_snap {
        hwmon_wiring::sync_sensors_into_snapshot(&snapshot, s);
    }

    let mut safety_loop = match hwmon_wiring::init_safety_loop(
        &cfg,
        &snapshot.load().gpus,
        &oc_specs,
        Arc::clone(&pause_table),
        initial_sensor_snap.as_deref(),
    ) {
        Ok(s) => s,
        Err(err) => {
            tracing::error!("{err}");
            if let Some(ref mut sampler) = sensor_sampler {
                sampler.stop();
            }
            return EXIT_ERROR;
        }
    };

    let oc_manager = match hwmon_wiring::ActiveOcManager::initialize(
        &cfg,
        &snapshot.load().gpus,
        &oc_plans,
        oc_specs,
        daemon_opts.no_internal_nvml,
    ) {
        Ok(m) => Arc::new(Mutex::new(m)),
        Err(err) => {
            tracing::error!("{err}");
            if let Some(ref mut sampler) = sensor_sampler {
                sampler.stop();
            }
            return EXIT_ERROR;
        }
    };

    // Spawn Stratum PoolManager with GPU challenge dispatch channel.
    let (challenge_tx, challenge_rx) = tokio::sync::mpsc::channel(16);
    let challenge_solver = Arc::new(ChannelChallengeSolver::new(challenge_tx));
    let pool_cfg = PoolManagerConfig::from_resolved(&cfg);
    let (pool_handle, pool_task) = match PoolManager::spawn_with_solver(pool_cfg, challenge_solver) {
        Ok(pair) => pair,
        Err(err) => {
            tracing::error!("failed to start PoolManager: {err}");
            return EXIT_ERROR;
        }
    };

    // Wire live M1 GPU compute runtime (`tominer-hal` + `tominer-pearl`) when bundle & GPU present.
    let gpu_runtime = start_gpu_runtime(
        &cfg,
        daemon_opts.kernel_bundle.as_deref(),
        handshake.assigned_pci.as_deref(),
        daemon_opts.ramp_up_delay_secs,
        handshake.vram_quarantine_required,
        Arc::clone(&snapshot),
        Arc::clone(&pause_table),
        pool_handle.clone(),
        challenge_rx,
        trigger_exit.clone(),
    );

    // B2: Mark any discovered GPU not spawned by `start_gpu_runtime` (missing `.prlkb` bundle
    // or unsupported arch/iGPU) explicitly as Retired rather than leaving it stuck at Initializing.
    if let Some(ref rt) = gpu_runtime {
        mark_unspawned_gpus_retired(&snapshot, rt.active_pcis());
    }

    // Wire Axum HTTP API if enabled.
    let (api_shutdown_tx, api_shutdown_rx) = oneshot::channel::<()>();
    let api_task = if let Some(bind_addr) = cfg.api_bind.socket_addr() {
        let reconfig_count: u32 = std::env::var(ENV_INTERNAL_RECONFIG_COUNT)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let reconfig_last_ago: Option<u64> = std::env::var(ENV_INTERNAL_RECONFIG_LAST_AGO)
            .ok()
            .and_then(|s| s.parse().ok());

        let pool_handle_for_switch = pool_handle.clone();
        let trigger_reload = trigger_exit.clone();
        let initial_oc_map = oc_manager
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|oc| oc.initial_overlay_oc_map(&snapshot.load().gpus)))
            .unwrap_or_default();
        let oc_for_apply = Arc::clone(&oc_manager);
        let oc_for_reset = Arc::clone(&oc_manager);
        let bridge = DefaultControlBridge::new(Arc::clone(&snapshot))
            .with_pause_table(Arc::clone(&pause_table))
            .with_seed_oc_map(initial_oc_map)
            .with_oc_callbacks(
                move |entries| {
                    let mut guard = oc_for_apply.lock().map_err(|_| {
                        tominer_api::ControlError::Internal("OC manager lock poisoned".into())
                    })?;
                    match guard.as_mut() {
                        Some(oc) => oc.apply_api_oc(entries),
                        None => Ok(tominer_api::OcApplyResponse {
                            applied: Vec::new(),
                            skipped: entries.iter().map(|(id, _, _)| *id).collect(),
                        }),
                    }
                },
                move |entries| {
                    let mut guard = oc_for_reset.lock().map_err(|_| {
                        tominer_api::ControlError::Internal("OC manager lock poisoned".into())
                    })?;
                    match guard.as_mut() {
                        Some(oc) => oc.reset_api_oc(entries),
                        None => Ok(tominer_api::OcApplyResponse {
                            applied: Vec::new(),
                            skipped: entries.iter().map(|(id, _)| *id).collect(),
                        }),
                    }
                },
            )
            .with_on_pool_switch(move |resp: PoolSwitchResponse| {
                let _ = pool_handle_for_switch.switch_pool(PoolSwitchCommand::Index(resp.index));
            })
            .with_on_reload_exit_73(move || {
                trigger_reload(EXIT_CONFIG_RELOAD);
            });

        let api_state = Arc::new(ApiState::new(
            Arc::clone(&snapshot),
            Arc::new(cfg.clone()),
            Arc::new(bridge),
            env!("CARGO_PKG_VERSION"),
            reconfig_count,
            reconfig_last_ago,
        ));

        Some(tokio::spawn(async move {
            if let Err(err) = tominer_api::serve(bind_addr, api_state, async {
                let _ = api_shutdown_rx.await;
            })
            .await
            {
                tracing::error!("HTTP API server exited with error: {err}");
            }
        }))
    } else {
        None
    };

    // Spawn blocking IPC reader thread to respond to supervisor commands (`RequestShutdown`, `Ping`).
    let ipc_for_drain = if let Some(ipc_stream) = ipc_stream {
        let trigger_from_ipc = trigger_exit.clone();
        let pause_table_ipc = Arc::clone(&pause_table);
        let _ = ipc_stream.set_read_timeout(Some(Duration::from_millis(200)));
        let drain_clone = ipc_stream.try_clone().ok();
        std::thread::spawn(move || {
            let mut stream = ipc_stream;
            let mut frame_reader = IncrementalFrameReader::new();
            loop {
                match frame_reader.read_frame::<_, SupervisorToWorker>(&mut stream) {
                    Ok((_, env)) => match env.body {
                        SupervisorToWorker::RequestShutdown { .. } => {
                            trigger_from_ipc(EXIT_OK);
                            break;
                        }
                        SupervisorToWorker::Ping { nonce } => {
                            let pong = IpcEnvelope {
                                seq: next_ipc_seq(),
                                sent_at_ms: now_unix_ms(),
                                body: WorkerToSupervisor::Pong { nonce },
                            };
                            let _ = write_frame(&mut stream, &pong, 0);
                        }
                        SupervisorToWorker::SetPauseMask { pci_bus_id, mask } => {
                            if let Ok(pci) = PciBusId::parse(&pci_bus_id) {
                                if let Some(m) = pause_table_ipc.get_by_pci(&pci) {
                                    apply_pause_mask_bits(m, mask);
                                }
                            }
                        }
                        _ => {}
                    },
                    Err(tominer_core::ipc::IpcError::Io(ref ioe))
                        if matches!(
                            ioe.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) =>
                    {
                        continue;
                    }
                    Err(_) => {
                        // Supervisor closed IPC channel -> terminate cleanly.
                        trigger_from_ipc(EXIT_OK);
                        break;
                    }
                }
            }
        });
        drain_clone
    } else {
        None
    };

    let mut hotkeys_guard = hotkeys::spawn_tty_hotkeys(pool_handle.clone(), cfg.pools.len());
    let mut tips_engine = tips::TipsEngine::from_resolved(&cfg);
    let worker_started_at = Instant::now();
    let mut share_attribution = ShareAttributionState::from_pool_handle(&pool_handle);
    sync_rig_pool_and_counters(
        &snapshot,
        &pool_handle,
        worker_started_at,
        &mut share_attribution,
    );
    if cfg.report_stats {
        pool_handle.set_stats_payload(build_mining_stats_payload(&snapshot.load()));
    }
    let mut pool_sync_tick = tokio::time::interval(Duration::from_millis(50));
    pool_sync_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut sensor_tick = tokio::time::interval(SAMPLER_POLL_INTERVAL);
    sensor_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut safety_tick = tokio::time::interval(Duration::from_secs(CONTROL_TICK_SECS));
    safety_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut oc_heartbeat_tick = tokio::time::interval(Duration::from_secs(4));
    oc_heartbeat_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut watchdog_tick = tokio::time::interval(Duration::from_secs(1));
    watchdog_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut status_tick = if cfg.status_interval_secs > 0 {
        let first = Duration::from_secs(cfg.status_interval_secs.min(15));
        let period = Duration::from_secs(cfg.status_interval_secs);
        let mut t = tokio::time::interval_at(tokio::time::Instant::now() + first, period);
        t.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        Some(t)
    } else {
        None
    };

    tracing::info!(
        assigned_pci = ?handshake.assigned_pci,
        prior_fault_count = handshake.prior_fault_count,
        prior_freeze_count = handshake.prior_freeze_count,
        vram_quarantine = handshake.vram_quarantine_required,
        watchdog_secs = daemon_opts.watchdog_timeout_secs,
        "tominer worker ready (M3 runtime)"
    );

    let exit_code = loop {
        tokio::select! {
            res = &mut exit_rx => break res.unwrap_or(EXIT_OK),
            _ = tokio::signal::ctrl_c() => break EXIT_OK,
            _ = pool_sync_tick.tick() => {
                sync_rig_pool_and_counters(
                    &snapshot,
                    &pool_handle,
                    worker_started_at,
                    &mut share_attribution,
                );
            }
            _ = sensor_tick.tick() => {
                if let Some(ref sampler) = sensor_sampler {
                    let sensor_snap = sampler.snapshot();
                    hwmon_wiring::sync_sensors_into_snapshot(&snapshot, &sensor_snap);
                }
                if cfg.report_stats {
                    pool_handle.set_stats_payload(build_mining_stats_payload(&snapshot.load()));
                }
            }
            _ = watchdog_tick.tick() => {
                if daemon_opts.watchdog_timeout_secs > 0 {
                    if let Some(ref rt) = gpu_runtime {
                        let now_ms = now_unix_ms();
                        for wd in rt.watchdog_handles() {
                            if !wd.active_mining.load(Ordering::Acquire) {
                                continue;
                            }
                            let last = wd.last_progress_epoch_ms.load(Ordering::Acquire);
                            let elapsed_secs = now_ms.saturating_sub(last) / 1_000;
                            if elapsed_secs >= daemon_opts.watchdog_timeout_secs {
                                tracing::error!(
                                    pci = %wd.pci_bus_id,
                                    device = %wd.device_name,
                                    elapsed_secs,
                                    timeout_secs = daemon_opts.watchdog_timeout_secs,
                                    "GPU freeze watchdog triggered; rolling back OC and exiting 74"
                                );
                                write_freeze_report_file(
                                    wd.pci_bus_id.as_str(),
                                    &wd.device_name,
                                    elapsed_secs,
                                );
                                if let Some(ref stream) = ipc_for_drain {
                                    if let Ok(mut cloned) = stream.try_clone() {
                                        let env = IpcEnvelope {
                                            seq: next_ipc_seq(),
                                            sent_at_ms: now_unix_ms(),
                                            body: WorkerToSupervisor::FreezeReport {
                                                pci_bus_id: wd.pci_bus_id.as_str().to_string(),
                                                elapsed_secs,
                                            },
                                        };
                                        let _ = write_frame(&mut cloned, &env, 0);
                                    }
                                }
                                trigger_exit(EXIT_FREEZE_WATCHDOG);
                                break;
                            }
                        }
                    }
                }
            }
            _ = async {
                match status_tick.as_mut() {
                    Some(t) => t.tick().await,
                    None => std::future::pending().await,
                }
            } => {
                log_rig_status_summary(&snapshot.load());
            }
            _ = oc_heartbeat_tick.tick() => {
                if let Ok(guard) = oc_manager.lock() {
                    if let Some(ref oc) = *guard {
                        oc.heartbeat();
                    }
                }
            }
            _ = safety_tick.tick() => {
                let sensor_snap = sensor_sampler
                    .as_ref()
                    .map(|s| s.snapshot())
                    .unwrap_or_else(|| Arc::new(RigSensorSnapshot {
                        sampled_at_unix_ms: now_unix_ms(),
                        sensors_disabled: cfg.gpu_sensors_disable,
                        gpus: Vec::new(),
                    }));
                let outcome = safety_loop.tick(now_unix_secs(), &sensor_snap);
                let emergency = if let Ok(mut guard) = oc_manager.lock() {
                    if let Some(ref mut oc) = *guard {
                        oc.apply_tick_outcome(&outcome, &pool_handle)
                    } else {
                        hwmon_wiring::apply_schedule_pool_state(&outcome, &pool_handle);
                        outcome.emergency_shutdown.clone()
                    }
                } else {
                    hwmon_wiring::apply_schedule_pool_state(&outcome, &pool_handle);
                    outcome.emergency_shutdown.clone()
                };
                if let Some(trig) = emergency {
                    tracing::error!(
                        gpu_id = trig.gpu_id,
                        pci = %trig.pci_bus_id,
                        temp_c = trig.temperature_c,
                        threshold_c = trig.threshold_c,
                        "emergency thermal shutdown triggered"
                    );
                    // Always roll back OC immediately on emergency thermal shutdown even if --no-reset-on-exit.
                    if let Ok(mut guard) = oc_manager.lock() {
                        if let Some(ref mut oc) = *guard {
                            oc.rollback_all();
                        }
                    }
                    break EXIT_OK;
                }
                if cfg.report_stats {
                    pool_handle.set_stats_payload(build_mining_stats_payload(&snapshot.load()));
                }
                if let Some(tip) = tips_engine.poll(worker_started_at.elapsed().as_secs()) {
                    tracing::info!("{tip}");
                }
            }
        }
    };

    if let Some(ref mut guard) = hotkeys_guard {
        guard.stop();
    }
    if let Ok(mut guard) = oc_manager.lock() {
        if let Some(ref mut oc) = *guard {
            oc.rollback_for_exit(exit_code);
        }
    }
    if let Some(ref mut sampler) = sensor_sampler {
        sampler.stop();
    }

    if let Some(rt) = gpu_runtime {
        rt.shutdown();
    }

    let drain_secs = match exit_code {
        EXIT_ALL_GPUS_RETIRED => DRAIN_ALL_RETIRED_SECS,
        EXIT_GPU_FAULT | EXIT_CONFIG_RELOAD => DRAIN_GPU_FAULT_SECS,
        _ => 1,
    };

    pool_handle.shutdown(Duration::from_secs(drain_secs));
    let _ = api_shutdown_tx.send(());
    let _ = tokio::time::timeout(Duration::from_secs(drain_secs + 1), pool_task).await;
    if let Some(t) = api_task {
        let _ = tokio::time::timeout(Duration::from_secs(2), t).await;
    }

    if let Some(mut stream) = ipc_for_drain {
        let env = IpcEnvelope {
            seq: next_ipc_seq(),
            sent_at_ms: now_unix_ms(),
            body: WorkerToSupervisor::DrainComplete {
                drained_shares: 0,
                dropped_shares: 0,
            },
        };
        let _ = write_frame(&mut stream, &env, 0);
    }

    exit_code
}

/// B2: Marks any discovered GPU in `snapshot.gpus` that was not spawned by `start_gpu_runtime`
/// (missing `.prlkb` bundle or unsupported arch/iGPU) as `GpuLifecycleState::Retired` with an
/// explicit error message instead of leaving it stuck at `Initializing` / `0.0 H/s`.
pub(crate) fn mark_unspawned_gpus_retired(
    snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>,
    active_pcis: &[PciBusId],
) {
    snapshot.rcu(|cur| {
        let mut next = (**cur).clone();
        for gpu in &mut next.gpus {
            if !active_pcis.contains(&gpu.pci_bus_id)
                && gpu.status == GpuLifecycleState::Initializing
            {
                gpu.status = GpuLifecycleState::Retired;
                gpu.hashrate = 0.0;
                gpu.error = Some("no verified .prlkb bundle or unsupported arch".to_string());
            }
        }
        next
    });
}

/// B4: Serializes real rig telemetry JSON for periodic `mining.stats` pushes (`--report-stats`).
pub(crate) fn build_mining_stats_payload(snap: &RigRuntimeSnapshot) -> serde_json::Value {
    let gpus: Vec<serde_json::Value> = snap
        .gpus
        .iter()
        .map(|g| {
            let ext = snap.gpu_extended_telemetry(g.id);
            serde_json::json!({
                "id": g.id,
                "pci": g.pci_bus_id.as_str(),
                "name": g.name,
                "status": g.status,
                "hashrate": g.hashrate,
                "nonces_per_sec": ext.map(|e| e.nonces_per_sec),
                "geometry": ext.and_then(|e| e.geometry),
                "temp_c": g.sensors.temperature_c,
                "fan_pct": g.sensors.fan_pct,
                "power_w": g.sensors.power_w,
                "accepted": g.accepted_shares,
                "rejected": g.invalid_shares,
            })
        })
        .collect();
    serde_json::json!({
        "version": snap.version,
        "algo": snap.algo,
        "hashrate": snap.hashrate,
        "power_w": snap.power_w,
        "accepted": snap.accepted_shares,
        "rejected": snap.invalid_shares,
        "stale": snap.stale_shares,
        "uptime": snap.uptime,
        "gpus": gpus,
    })
}

/// B10 / P2-1: Tracks per-GPU share attribution using exact `req_id`-correlated
/// [`ShareOutcomeEvent`]s streamed from `tominer-stratum::share_writer` via
/// `PoolManagerHandle::subscribe_share_outcomes()` (zero FIFO drift under out-of-order ACKs
/// or local stale drops).
pub(crate) struct ShareAttributionState {
    outcomes_rx: broadcast::Receiver<ShareOutcomeEvent>,
    per_gpu_accepted: HashMap<PciBusId, u64>,
    per_gpu_rejected: HashMap<PciBusId, u64>,
}

impl ShareAttributionState {
    pub(crate) fn from_pool_handle(pool_handle: &PoolManagerHandle) -> Self {
        Self::from_receiver(pool_handle.subscribe_share_outcomes())
    }

    pub(crate) fn from_receiver(outcomes_rx: broadcast::Receiver<ShareOutcomeEvent>) -> Self {
        Self {
            outcomes_rx,
            per_gpu_accepted: HashMap::new(),
            per_gpu_rejected: HashMap::new(),
        }
    }

    /// Drains all pending `req_id`-correlated `ShareOutcomeEvent`s into per-GPU counters.
    pub(crate) fn drain_events(&mut self) {
        loop {
            match self.outcomes_rx.try_recv() {
                Ok(ev) => match ev.outcome {
                    ShareOutcome::Accepted => {
                        *self.per_gpu_accepted.entry(ev.pci_bus_id).or_insert(0) += 1;
                    }
                    ShareOutcome::Rejected { .. } => {
                        *self.per_gpu_rejected.entry(ev.pci_bus_id).or_insert(0) += 1;
                    }
                    ShareOutcome::StaleDroppedLocal
                    | ShareOutcome::UnackedExpired
                    | ShareOutcome::AbortedNoReplay => {}
                },
                Err(broadcast::error::TryRecvError::Lagged(skipped)) => {
                    tracing::warn!(skipped, "share outcome attribution receiver lagged");
                }
                Err(broadcast::error::TryRecvError::Empty | broadcast::error::TryRecvError::Closed) => {
                    break;
                }
            }
        }
    }
}

/// Syncs `PoolManager` runtime state, `ShareCounters`, uptime, and per-GPU share counts into
/// the shared worker's `RigRuntimeSnapshot` (matching `broker.rs::sync_rig_pool_and_counters`).
pub(crate) fn sync_rig_pool_and_counters(
    snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>,
    pool_handle: &PoolManagerHandle,
    started_at: Instant,
    attribution: &mut ShareAttributionState,
) {
    let pool_snap = pool_handle.runtime_snapshot().load();
    let counters = pool_handle.share_counters();
    let uptime = started_at.elapsed().as_secs();
    let eff = counters.efficiency_pct();

    attribution.drain_events();

    let cur = snapshot.load();
    let per_gpu_needs_update = if cur.gpus.len() == 1 {
        cur.gpus[0].accepted_shares != counters.accepted
            || cur.gpus[0].invalid_shares != counters.rejected
    } else {
        cur.gpus.iter().any(|g| {
            attribution
                .per_gpu_accepted
                .get(&g.pci_bus_id)
                .is_some_and(|&v| g.accepted_shares != v)
                || attribution
                    .per_gpu_rejected
                    .get(&g.pci_bus_id)
                    .is_some_and(|&v| g.invalid_shares != v)
        })
    };

    let needs_update = cur.uptime != uptime
        || cur.pool != **pool_snap
        || cur.accepted_shares != counters.accepted
        || cur.invalid_shares != counters.rejected
        || cur.stale_shares != counters.stale_dropped_local
        || cur.last_share_at != counters.last_share_at
        || per_gpu_needs_update;

    if !needs_update {
        return;
    }

    snapshot.rcu(|c| {
        let mut next = (**c).clone();
        next.uptime = uptime;
        next.pool = (**pool_snap).clone();
        next.accepted_shares = counters.accepted;
        next.invalid_shares = counters.rejected;
        next.stale_shares = counters.stale_dropped_local;
        next.efficiency_pct = eff;
        next.last_share_at = counters.last_share_at;
        if next.gpus.len() == 1 {
            next.gpus[0].accepted_shares = counters.accepted;
            next.gpus[0].invalid_shares = counters.rejected;
        } else {
            for g in &mut next.gpus {
                if let Some(&acc) = attribution.per_gpu_accepted.get(&g.pci_bus_id) {
                    g.accepted_shares = acc;
                }
                if let Some(&rej) = attribution.per_gpu_rejected.get(&g.pci_bus_id) {
                    g.invalid_shares = rej;
                }
            }
        }
        next
    });
}

/// Logs a concise periodic status line summarizing hashrate, share counters, pool diff, and sensors.
pub(crate) fn log_rig_status_summary(snap: &RigRuntimeSnapshot) {
    let total_ths = snap.hashrate / 1.0e12;
    let mut per_gpu = String::new();
    for (idx, g) in snap.gpus.iter().enumerate() {
        if idx > 0 {
            per_gpu.push_str(", ");
        }
        let g_ths = g.hashrate / 1.0e12;
        let t_str = g
            .sensors
            .temperature_c
            .map(|t| format!("{t:.0}C"))
            .unwrap_or_else(|| "-".to_string());
        let f_str = g
            .sensors
            .fan_pct
            .map(|f| format!("{f}%"))
            .unwrap_or_else(|| "-".to_string());
        let p_str = g
            .sensors
            .power_w
            .map(|w| format!("{w:.0}W"))
            .unwrap_or_else(|| "-".to_string());
        let _ = std::fmt::Write::write_fmt(
            &mut per_gpu,
            format_args!("GPU{}={:.2}TH/s[T={t_str} F={f_str} P={p_str}]", g.id, g_ths),
        );
    }
    let diff_str = snap
        .pool
        .difficulty
        .map(|d| format!("{d:.0}"))
        .unwrap_or_else(|| "-".to_string());
    tracing::info!(
        rate_ths = format_args!("{total_ths:.2}"),
        accepted = snap.accepted_shares,
        rejected = snap.invalid_shares,
        stale = snap.stale_shares,
        diff = %diff_str,
        connected = snap.pool.connected,
        gpus = %per_gpu,
        "status summary"
    );
}

#[cfg(feature = "test-harness")]
mod test_scenarios {
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use serde::Serialize;
    use tokio_util::sync::CancellationToken;
    use tominer_core::config::ResolvedConfig;
    use tominer_core::exit_codes::{
        EXIT_ALL_GPUS_RETIRED, EXIT_CONFIG_RELOAD, EXIT_ERROR, EXIT_FREEZE_WATCHDOG,
        EXIT_GPU_FAULT, EXIT_OK,
    };
    use tominer_core::ipc::{
        read_frame, write_frame, IpcEnvelope, SupervisorToWorker, WorkerToSupervisor,
    };
    use tominer_core::protocol::{
        ChallengeTask, MatrixMerkleProof, MerkleProof, PlainProof, ProofEncoding,
    };
    use tominer_core::types::GpuLifecycleState;
    use tominer_pearl::{encode_plain_proof_wire, NoncePartition};
    use tominer_stratum::{ChallengeSolver, CpuBlake3ChallengeSolver};

    use super::HandshakeInfo;
    use crate::supervisor::{
        next_ipc_seq, now_unix_ms, now_unix_secs, FaultReportFile, FreezeReportFile,
        ENV_INTERNAL_DEVICE_FAULTS, ENV_INTERNAL_FAULT_REPORT_PATH, ENV_INTERNAL_FREEZE_COUNTS,
        ENV_INTERNAL_FREEZE_REPORT_PATH, ENV_INTERNAL_RECONFIG_COUNT,
    };

    #[derive(Debug, Serialize)]
    struct TraceRecord {
        pid: u32,
        assigned_pci: Option<String>,
        prior_fault_count: u32,
        prior_freeze_count: u32,
        vram_quarantine_required: bool,
        reconfig_count: u32,
        env_device_faults: String,
        env_freeze_counts: String,
        resolved_url: String,
        resolved_user: String,
    }

    fn append_trace(cfg: &ResolvedConfig, handshake: &HandshakeInfo) -> usize {
        let reconfig_count: u32 = std::env::var(ENV_INTERNAL_RECONFIG_COUNT)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let rec = TraceRecord {
            pid: std::process::id(),
            assigned_pci: handshake.assigned_pci.clone(),
            prior_fault_count: handshake.prior_fault_count,
            prior_freeze_count: handshake.prior_freeze_count,
            vram_quarantine_required: handshake.vram_quarantine_required,
            reconfig_count,
            env_device_faults: std::env::var(ENV_INTERNAL_DEVICE_FAULTS).unwrap_or_default(),
            env_freeze_counts: std::env::var(ENV_INTERNAL_FREEZE_COUNTS).unwrap_or_default(),
            resolved_url: cfg
                .pools
                .first()
                .map(|p| p.display_url())
                .unwrap_or_default(),
            resolved_user: cfg.identity.raw_user.clone(),
        };

        let Ok(path) = std::env::var("TOMINER_TEST_TRACE_FILE") else {
            return 1;
        };
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
            if let Ok(mut line) = serde_json::to_string(&rec) {
                line.push('\n');
                let _ = f.write_all(line.as_bytes());
                let _ = f.flush();
            }
        }
        fs::read_to_string(&path)
            .map(|s| s.lines().count())
            .unwrap_or(1)
    }

    fn append_event(val: serde_json::Value) {
        let Ok(path) = std::env::var("TOMINER_TEST_EVENT_FILE") else {
            return;
        };
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
            if let Ok(mut line) = serde_json::to_string(&val) {
                line.push('\n');
                let _ = f.write_all(line.as_bytes());
                let _ = f.flush();
            }
        }
    }

    fn write_fault_file(pci: &str) {
        if let Ok(path) = std::env::var(ENV_INTERNAL_FAULT_REPORT_PATH) {
            let report = FaultReportFile {
                pci_bus_id: pci.to_string(),
                driver_code: 700,
                stage: "test_scenario".to_string(),
                detail: "synthetic test GPU fault".to_string(),
                timestamp_unix: now_unix_secs(),
            };
            if let Ok(json) = serde_json::to_string_pretty(&report) {
                let _ = fs::write(PathBuf::from(path), json);
            }
        }
    }

    fn write_freeze_file(pci: &str, elapsed_secs: u64) {
        if let Ok(path) = std::env::var(ENV_INTERNAL_FREEZE_REPORT_PATH) {
            let report = FreezeReportFile {
                device: "0".to_string(),
                pci: pci.to_string(),
                elapsed_secs,
                timestamp_unix: now_unix_secs(),
            };
            if let Ok(json) = serde_json::to_string_pretty(&report) {
                let _ = fs::write(PathBuf::from(path), json);
            }
        }
    }

    fn build_test_plain_proof(header_76b: &[u8; 76], nonce: u64) -> PlainProof {
        let mut chunk = [0xAA; 1024];
        chunk[..8].copy_from_slice(&nonce.to_le_bytes());
        let mp = MerkleProof {
            leaf_data: vec![chunk],
            leaf_indices: vec![0],
            total_leaves: 4,
            root: tominer_pearl::compute_header_hash(header_76b),
            siblings: vec![[0x11; 32]],
        };
        PlainProof {
            m: 4097,
            n: 32768,
            k: 4096,
            noise_rank: 128,
            a: MatrixMerkleProof {
                proof: mp.clone(),
                row_indices: vec![0],
            },
            bt: MatrixMerkleProof {
                proof: mp,
                row_indices: vec![0],
            },
            moe: None,
        }
    }

    pub(super) fn run_test_scenario(
        scenario: &str,
        cfg: &ResolvedConfig,
        handshake: &HandshakeInfo,
        ipc: &mut super::IpcStream,
    ) -> i32 {
        let attempt = append_trace(cfg, handshake);
        let pci = handshake
            .assigned_pci
            .clone()
            .unwrap_or_else(|| "0000:09:00.0".to_string());

        match scenario {
            "retire_70" => EXIT_ALL_GPUS_RETIRED,

            "fault_72_then_ok" => {
                if handshake.prior_fault_count == 0 {
                    write_fault_file(&pci);
                    let env = IpcEnvelope {
                        seq: next_ipc_seq(),
                        sent_at_ms: now_unix_ms(),
                        body: WorkerToSupervisor::FaultReport {
                            pci_bus_id: pci,
                            driver_code: 700,
                            stage: "test_scenario".to_string(),
                            detail: "synthetic test GPU fault".to_string(),
                        },
                    };
                    let _ = write_frame(ipc, &env, 0);
                    EXIT_GPU_FAULT
                } else {
                    EXIT_OK
                }
            }

            "freeze_74_then_ok" => {
                if handshake.prior_freeze_count == 0 {
                    write_freeze_file(&pci, 125);
                    let env = IpcEnvelope {
                        seq: next_ipc_seq(),
                        sent_at_ms: now_unix_ms(),
                        body: WorkerToSupervisor::FreezeReport {
                            pci_bus_id: pci,
                            elapsed_secs: 125,
                        },
                    };
                    let _ = write_frame(ipc, &env, 0);
                    EXIT_FREEZE_WATCHDOG
                } else {
                    EXIT_OK
                }
            }

            "freeze_74_clean_reset" => {
                if attempt <= 2 {
                    std::thread::sleep(Duration::from_millis(1100));
                    write_freeze_file(&pci, 125);
                    let env = IpcEnvelope {
                        seq: next_ipc_seq(),
                        sent_at_ms: now_unix_ms(),
                        body: WorkerToSupervisor::FreezeReport {
                            pci_bus_id: pci,
                            elapsed_secs: 125,
                        },
                    };
                    let _ = write_frame(ipc, &env, 0);
                    EXIT_FREEZE_WATCHDOG
                } else {
                    EXIT_OK
                }
            }

            "reload_73_then_ok" => {
                let reconfig_count: u32 = std::env::var(ENV_INTERNAL_RECONFIG_COUNT)
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                if reconfig_count == 0 {
                    EXIT_CONFIG_RELOAD
                } else {
                    EXIT_OK
                }
            }

            "reload_73_loop" => EXIT_CONFIG_RELOAD,

            "sleep_until_parent_death" => {
                let _ = ipc.set_read_timeout(Some(Duration::from_millis(100)));
                loop {
                    match read_frame::<_, SupervisorToWorker>(ipc) {
                        Ok((_, env)) => {
                            if matches!(env.body, SupervisorToWorker::RequestShutdown { .. }) {
                                return EXIT_OK;
                            }
                        }
                        Err(tominer_core::ipc::IpcError::Io(ref ioe))
                            if matches!(
                                ioe.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) =>
                        {
                            continue;
                        }
                        Err(_) => return EXIT_OK,
                    }
                }
            }

            "isolate_gpu_fault_single" => {
                if handshake.assigned_pci.as_deref() == Some("0000:01:00.0")
                    && handshake.prior_fault_count == 0
                {
                    std::thread::sleep(Duration::from_millis(150));
                    write_fault_file("0000:01:00.0");
                    let env = IpcEnvelope {
                        seq: next_ipc_seq(),
                        sent_at_ms: now_unix_ms(),
                        body: WorkerToSupervisor::FaultReport {
                            pci_bus_id: "0000:01:00.0".to_string(),
                            driver_code: 700,
                            stage: "isolate_test".to_string(),
                            detail: "single-gpu fault".to_string(),
                        },
                    };
                    let _ = write_frame(ipc, &env, 0);
                    return EXIT_GPU_FAULT;
                }

                let _ = ipc.set_read_timeout(Some(Duration::from_millis(100)));
                loop {
                    match read_frame::<_, SupervisorToWorker>(ipc) {
                        Ok((_, env)) => {
                            if matches!(env.body, SupervisorToWorker::RequestShutdown { .. }) {
                                return EXIT_OK;
                            }
                        }
                        Err(tominer_core::ipc::IpcError::Io(ref ioe))
                            if matches!(
                                ioe.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) =>
                        {
                            continue;
                        }
                        Err(_) => return EXIT_OK,
                    }
                }
            }

            "broker_mine_and_fault_one" => {
                let _ = ipc.set_read_timeout(Some(Duration::from_millis(40)));
                let base_hs = if pci == "0000:01:00.0" { 111.5 } else { 222.5 };
                let mut pause_mask: u8 = 0;
                let mut active_job: Option<(u64, String, [u8; 76], u64, u64)> = None;
                let mut shares_sent_for_job: u64 = 0;
                let mut slices_completed: u64 = 0;
                let mut last_hb = Instant::now();

                let send_msg = |stream: &mut super::IpcStream,
                                body: WorkerToSupervisor| {
                    let env = IpcEnvelope {
                        seq: next_ipc_seq(),
                        sent_at_ms: now_unix_ms(),
                        body,
                    };
                    let _ = write_frame(stream, &env, 0);
                };

                // Emit initial heartbeat immediately so broker sees live GPU state.
                send_msg(
                    ipc,
                    WorkerToSupervisor::TelemetryHeartbeat {
                        pci_bus_id: pci.clone(),
                        state: GpuLifecycleState::Mining,
                        hashrate_hs: base_hs,
                        slices_completed: 1,
                        last_slice_ms: 5,
                        pow_ref_rejected_hits: 0,
                        quarantined_vram_mib: 0,
                        active_lane: "test_isolated_lane".to_string(),
                    },
                );

                loop {
                    if pci == "0000:01:00.0" && handshake.prior_fault_count == 0 {
                        if let Ok(trig) = std::env::var("TOMINER_TEST_FAULT_TRIGGER_FILE") {
                            if PathBuf::from(trig).exists() {
                                write_fault_file(&pci);
                                send_msg(
                                    ipc,
                                    WorkerToSupervisor::FaultReport {
                                        pci_bus_id: pci.clone(),
                                        driver_code: 700,
                                        stage: "broker_e2e".to_string(),
                                        detail: "triggered single-gpu fault".to_string(),
                                    },
                                );
                                return EXIT_GPU_FAULT;
                            }
                        }
                    }

                    match read_frame::<_, SupervisorToWorker>(ipc) {
                        Ok((_, env)) => match env.body {
                            SupervisorToWorker::AssignJob {
                                job_generation,
                                job_id,
                                header_76b,
                                nonce_start,
                                nonce_stride,
                                ..
                            } => {
                                let (slot, epoch, salt, ctr) = NoncePartition::decode(nonce_start);
                                append_event(serde_json::json!({
                                    "kind": "assign_job",
                                    "pci": pci,
                                    "pid": std::process::id(),
                                    "job_id": job_id,
                                    "job_generation": job_generation,
                                    "nonce_start": nonce_start,
                                    "nonce_stride": nonce_stride,
                                    "slot": slot,
                                    "epoch": epoch,
                                    "salt": salt,
                                    "ctr": ctr,
                                    "prior_fault_count": handshake.prior_fault_count,
                                    "vram_quarantine_required": handshake.vram_quarantine_required,
                                }));
                                active_job = Some((
                                    job_generation,
                                    job_id.clone(),
                                    header_76b,
                                    nonce_start,
                                    nonce_stride.max(1),
                                ));
                                shares_sent_for_job = 0;

                                if pause_mask == 0 {
                                    let proof = build_test_plain_proof(&header_76b, nonce_start);
                                    if let Ok(encoded) =
                                        encode_plain_proof_wire(&proof, ProofEncoding::Zstd)
                                    {
                                        send_msg(
                                            ipc,
                                            WorkerToSupervisor::VerifiedShare {
                                                pci_bus_id: pci.clone(),
                                                job_generation,
                                                job_id,
                                                plain_proof_encoded: encoded,
                                                encoding: ProofEncoding::Zstd,
                                                reported_hs: base_hs,
                                            },
                                        );
                                        shares_sent_for_job = 1;
                                    }
                                }
                            }
                            SupervisorToWorker::CancelJob {
                                superseded_generation,
                            } => {
                                append_event(serde_json::json!({
                                    "kind": "cancel_job",
                                    "pci": pci,
                                    "pid": std::process::id(),
                                    "superseded_generation": superseded_generation,
                                }));
                                if active_job
                                    .as_ref()
                                    .is_some_and(|j| j.0 <= superseded_generation)
                                {
                                    active_job = None;
                                }
                            }
                            SupervisorToWorker::SetPauseMask { pci_bus_id, mask } => {
                                if pci_bus_id == pci {
                                    pause_mask = mask;
                                    append_event(serde_json::json!({
                                        "kind": "set_pause_mask",
                                        "pci": pci,
                                        "pid": std::process::id(),
                                        "mask": mask,
                                    }));
                                    send_msg(
                                        ipc,
                                        WorkerToSupervisor::TelemetryHeartbeat {
                                            pci_bus_id: pci.clone(),
                                            state: if mask != 0 {
                                                GpuLifecycleState::Paused
                                            } else {
                                                GpuLifecycleState::Mining
                                            },
                                            hashrate_hs: if mask != 0 { 0.0 } else { base_hs },
                                            slices_completed,
                                            last_slice_ms: 5,
                                            pow_ref_rejected_hits: 0,
                                            quarantined_vram_mib: 0,
                                            active_lane: "test_isolated_lane".to_string(),
                                        },
                                    );
                                }
                            }
                            SupervisorToWorker::ChallengeRequest {
                                challenge_id,
                                seed_hex,
                                difficulty,
                            } => {
                                if let Ok(task) =
                                    ChallengeTask::new(challenge_id, &seed_hex, difficulty)
                                {
                                    if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                                        .enable_all()
                                        .build()
                                    {
                                        if let Some(sol) = rt.block_on(
                                            CpuBlake3ChallengeSolver
                                                .solve(task, CancellationToken::new()),
                                        ) {
                                            send_msg(
                                                ipc,
                                                WorkerToSupervisor::ChallengeResponse {
                                                    challenge_id,
                                                    solution_hex: format!(
                                                        "{:016x}{}",
                                                        sol.nonce, sol.hash_hex
                                                    ),
                                                },
                                            );
                                        }
                                    }
                                }
                            }
                            SupervisorToWorker::Ping { nonce } => {
                                send_msg(ipc, WorkerToSupervisor::Pong { nonce });
                            }
                            SupervisorToWorker::RequestShutdown { .. } => {
                                send_msg(
                                    ipc,
                                    WorkerToSupervisor::DrainComplete {
                                        drained_shares: 0,
                                        dropped_shares: 0,
                                    },
                                );
                                return EXIT_OK;
                            }
                            _ => {}
                        },
                        Err(tominer_core::ipc::IpcError::Io(ref ioe))
                            if matches!(
                                ioe.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) =>
                        {
                            if last_hb.elapsed() >= Duration::from_millis(120) {
                                last_hb = Instant::now();
                                slices_completed = slices_completed.saturating_add(1);
                                send_msg(
                                    ipc,
                                    WorkerToSupervisor::TelemetryHeartbeat {
                                        pci_bus_id: pci.clone(),
                                        state: if pause_mask != 0 {
                                            GpuLifecycleState::Paused
                                        } else {
                                            GpuLifecycleState::Mining
                                        },
                                        hashrate_hs: if pause_mask != 0 { 0.0 } else { base_hs },
                                        slices_completed,
                                        last_slice_ms: 5,
                                        pow_ref_rejected_hits: 0,
                                        quarantined_vram_mib: 0,
                                        active_lane: "test_isolated_lane".to_string(),
                                    },
                                );
                                if let Some((
                                    job_gen,
                                    ref job_id,
                                    ref hdr,
                                    nonce_start,
                                    nonce_stride,
                                )) = active_job
                                {
                                    if pause_mask == 0 && shares_sent_for_job < 3 {
                                        let nonce = (nonce_start & !0xFFFF_FFFF_FFFF)
                                            | ((nonce_start.wrapping_add(
                                                shares_sent_for_job.saturating_mul(nonce_stride),
                                            )) & 0xFFFF_FFFF_FFFF);
                                        let proof = build_test_plain_proof(hdr, nonce);
                                        if let Ok(encoded) =
                                            encode_plain_proof_wire(&proof, ProofEncoding::Zstd)
                                        {
                                            send_msg(
                                                ipc,
                                                WorkerToSupervisor::VerifiedShare {
                                                    pci_bus_id: pci.clone(),
                                                    job_generation: job_gen,
                                                    job_id: job_id.clone(),
                                                    plain_proof_encoded: encoded,
                                                    encoding: ProofEncoding::Zstd,
                                                    reported_hs: base_hs,
                                                },
                                            );
                                            shares_sent_for_job += 1;
                                        }
                                    }
                                }
                            }
                        }
                        Err(_) => return EXIT_OK,
                    }
                }
            }

            other => {
                eprintln!("error: unknown TOMINER_TEST_SCENARIO '{other}'");
                EXIT_ERROR
            }
        }
    }

    #[cfg(windows)]
    pub(super) fn run_test_scenario_no_ipc(
        scenario: &str,
        cfg: &ResolvedConfig,
        handshake: &HandshakeInfo,
    ) -> i32 {
        let _ = append_trace(cfg, handshake);
        match scenario {
            "retire_70" => EXIT_ALL_GPUS_RETIRED,
            _ => EXIT_OK,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::{TcpListener, TcpStream};
    use tominer_core::config::{resolve_config, CliOverrides, EnvConfig};
    use tominer_core::protocol::{MatrixMerkleProof, MerkleProof, PlainProof, VerifiedShare};
    use tominer_core::types::DeviceVendor;

    use crate::gpu_runtime::update_gpu_snapshot;

    async fn http_get_json(addr: std::net::SocketAddr, path: &str) -> (u16, serde_json::Value) {
        let mut stream = TcpStream::connect(addr).await.expect("connect HTTP API");
        let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).await.expect("write HTTP");
        let mut raw = String::new();
        stream.read_to_string(&mut raw).await.expect("read HTTP");
        let (head, body) = raw
            .split_once("\r\n\r\n")
            .or_else(|| raw.split_once("\n\n"))
            .unwrap_or((raw.as_str(), ""));
        let status = head
            .lines()
            .next()
            .unwrap_or("")
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        let json: serde_json::Value =
            serde_json::from_str(body).expect("parse /summary JSON body");
        (status, json)
    }

    fn dummy_verified_share(
        pci: &PciBusId,
        job_id: &str,
        job_generation: u64,
        header_76b: &[u8; 76],
        nonce: u64,
    ) -> VerifiedShare {
        let mut chunk = [0xAB; 1024];
        chunk[..8].copy_from_slice(&nonce.to_le_bytes());
        let mp = MerkleProof {
            leaf_data: vec![chunk],
            leaf_indices: vec![0],
            total_leaves: 4,
            root: tominer_pearl::compute_header_hash(header_76b),
            siblings: vec![[0x12; 32]],
        };
        VerifiedShare {
            pci_bus_id: pci.clone(),
            job_id: job_id.to_string(),
            job_generation,
            plain_proof: PlainProof {
                m: 4097,
                n: 32768,
                k: 4096,
                noise_rank: 128,
                a: MatrixMerkleProof {
                    proof: mp.clone(),
                    row_indices: vec![0],
                },
                bt: MatrixMerkleProof {
                    proof: mp,
                    row_indices: vec![0],
                },
                moe: None,
            },
            reported_hs: 125_000.0,
        }
    }

    #[tokio::test]
    async fn shared_worker_summary_reports_pool_connected_rig_hashrate_and_accepted_shares() {
        let pool_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock stratum");
        let pool_addr = pool_listener.local_addr().expect("pool local_addr");

        let header = [0x42u8; 76];
        let header_hex = hex::encode(header);
        let target_hex = hex::encode([0xffu8; 32]);

        let mock_pool_task = tokio::spawn(async move {
            let Ok((socket, _)) = pool_listener.accept().await else {
                return;
            };
            let (rd, mut wr) = socket.into_split();
            let mut lines = BufReader::new(rd).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                    continue;
                };
                let id = val.get("id").cloned().unwrap_or(serde_json::json!(1));
                let method = val.get("method").and_then(|v| v.as_str()).unwrap_or("");
                if method == "mining.authorize" {
                    let resp = format!(
                        "{{\"id\":{id},\"result\":{{\"authorized\":true,\"type\":\"v2\",\"encoding\":\"zstd\"}},\"error\":null}}\n"
                    );
                    let _ = wr.write_all(resp.as_bytes()).await;
                    let notify = format!(
                        "{{\"id\":null,\"method\":\"mining.notify\",\"params\":{{\"job_id\":\"unit-job-1\",\"header\":\"{header_hex}\",\"target\":\"{target_hex}\",\"clean_jobs\":true}}}}\n"
                    );
                    let _ = wr.write_all(notify.as_bytes()).await;
                    let _ = wr.flush().await;
                } else if method == "mining.submit" {
                    let resp = format!("{{\"id\":{id},\"result\":true,\"error\":null}}\n");
                    let _ = wr.write_all(resp.as_bytes()).await;
                    let _ = wr.flush().await;
                }
            }
        });

        let pool_url = format!("stratum+tcp://{pool_addr}");
        let cli = CliOverrides {
            urls: Some(vec![pool_url.clone()]),
            user: Some("prl1qunittest.worker0".to_string()),
            ..Default::default()
        };
        let cfg = resolve_config(&cli, None, None, &EnvConfig::default()).expect("resolve config");

        let pci = PciBusId::parse("0000:09:00.0").expect("valid pci");
        let gpu_snap = GpuRuntimeSnapshot {
            id: 0,
            name: "Simulated GPU 0".to_string(),
            vendor: DeviceVendor::Amd,
            arch: "gfx1031".to_string(),
            pci_bus_id: pci.clone(),
            sensors: GpuSensors {
                power_w: Some(150.0),
                ..GpuSensors::default()
            },
            hashrate: 0.0,
            hashrate_per_watt: None,
            accepted_shares: 0,
            invalid_shares: 0,
            compute_errors: 0,
            status: GpuLifecycleState::Mining,
            paused_by: Vec::new(),
            error: None,
            quarantined_vram_mib: 0,
            active_lane: Some("mock_lane".to_string()),
        };

        let initial_pool = PoolRuntimeSnapshot {
            url: pool_url.clone(),
            ping_ms: None,
            difficulty: None,
            connected: false,
            user: cfg.identity.raw_user.clone(),
            wallet: cfg.identity.raw_user.clone(),
            worker: cfg.identity.raw_worker.clone().unwrap_or_default(),
            index: 0,
            pools: vec![pool_url],
        };
        let mut rig_snap = RigRuntimeSnapshot::new("1.0.0", initial_pool, vec![gpu_snap]);
        rig_snap.stage = RuntimeStage::Mining;
        let snapshot = Arc::new(ArcSwap::from_pointee(rig_snap));

        let pool_cfg = PoolManagerConfig::from_resolved(&cfg);
        let (pool_handle, pool_task) = PoolManager::spawn(pool_cfg).expect("spawn PoolManager");
        let mut job_rx = pool_handle.job_receiver();

        // Wait for mock Stratum authorization + initial job.
        let active_job = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some(job) = job_rx.borrow().clone() {
                    return job;
                }
                if job_rx.changed().await.is_err() {
                    panic!("job channel closed unexpectedly");
                }
            }
        })
        .await
        .expect("timed out waiting for mock Stratum job");

        // Update GPU snapshot hashrate via `gpu_runtime::update_gpu_snapshot` (verifies rig aggregation).
        update_gpu_snapshot(&snapshot, Some(&pci), 0, |g| {
            g.status = GpuLifecycleState::Mining;
            g.hashrate = 300_000.0;
        });

        // Subscribe to req_id-correlated ShareOutcomeEvents before submitting shares (B10).
        let mut attribution = ShareAttributionState::from_pool_handle(&pool_handle);
        for nonce in [101u64, 202u64] {
            let share = dummy_verified_share(
                &pci,
                &active_job.job_id,
                active_job.job_generation,
                &header,
                nonce,
            );
            pool_handle.submit_share(share).expect("submit share");
        }

        // Start Axum HTTP API on an ephemeral port.
        let api_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind API listener");
        let api_addr = api_listener.local_addr().expect("api local_addr");
        let (api_shutdown_tx, api_shutdown_rx) = oneshot::channel::<()>();
        let bridge = DefaultControlBridge::new(Arc::clone(&snapshot));
        let api_state = Arc::new(ApiState::new(
            Arc::clone(&snapshot),
            Arc::new(cfg),
            Arc::new(bridge),
            "1.0.0",
            0,
            None,
        ));
        let api_task = tokio::spawn(async move {
            let _ = tominer_api::serve_listener(api_listener, api_state, async {
                let _ = api_shutdown_rx.await;
            })
            .await;
        });

        // Periodically run `sync_rig_pool_and_counters` until both shares are acknowledged.
        let started_at = Instant::now();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            sync_rig_pool_and_counters(&snapshot, &pool_handle, started_at, &mut attribution);
            let cur = snapshot.load();
            if cur.pool.connected && cur.accepted_shares >= 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        let (status, summary) = http_get_json(api_addr, "/summary").await;
        assert_eq!(status, 200);
        assert_eq!(
            summary["pool"]["connected"],
            serde_json::Value::Bool(true),
            "expected pool.connected == true, got {summary}"
        );
        assert!(
            summary["hashrate"].as_f64().unwrap_or(0.0) > 0.0,
            "expected rig hashrate > 0.0, got {summary}"
        );
        assert!(
            summary["hashrate_1m"].as_f64().unwrap_or(0.0) > 0.0,
            "expected rig hashrate_1m > 0.0, got {summary}"
        );
        assert_eq!(summary["power_w"].as_f64(), Some(150.0));
        assert!((summary["hashrate_per_watt"].as_f64().unwrap() - 2_000.0).abs() < 1e-6);
        assert!(
            summary["accepted_shares"].as_u64().unwrap_or(0) >= 2,
            "expected accepted_shares >= 2, got {summary}"
        );
        assert!(
            summary["gpus"][0]["accepted_shares"].as_u64().unwrap_or(0) >= 2,
            "expected per-GPU accepted_shares >= 2, got {summary}"
        );

        pool_handle.shutdown(Duration::from_secs(1));
        let _ = api_shutdown_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(2), pool_task).await;
        let _ = tokio::time::timeout(Duration::from_secs(2), api_task).await;
        mock_pool_task.abort();
    }

    #[test]
    fn b2_mark_unspawned_gpus_retired_transitions_phantom_igpu() {
        let pci0 = PciBusId::parse("0000:01:00.0").unwrap();
        let pci1 = PciBusId::parse("0000:09:00.0").unwrap();
        let pool = PoolRuntimeSnapshot {
            url: "stratum+tcp://127.0.0.1:3333".into(),
            ping_ms: None,
            difficulty: None,
            connected: false,
            user: "prl1qtest".into(),
            wallet: "prl1qtest".into(),
            worker: String::new(),
            index: 0,
            pools: vec!["stratum+tcp://127.0.0.1:3333".into()],
        };
        let make_gpu = |id: u32, pci: PciBusId| GpuRuntimeSnapshot {
            id,
            name: format!("GPU {id}"),
            vendor: DeviceVendor::Amd,
            arch: "gfx1031".into(),
            pci_bus_id: pci,
            sensors: GpuSensors::default(),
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
        let snap = Arc::new(ArcSwap::from_pointee(RigRuntimeSnapshot::new(
            "1.0.0",
            pool,
            vec![make_gpu(0, pci0.clone()), make_gpu(1, pci1.clone())],
        )));

        // Only GPU 1 was spawned; GPU 0 (e.g. unbundled iGPU) must be marked Retired with error.
        mark_unspawned_gpus_retired(&snap, std::slice::from_ref(&pci1));
        let cur = snap.load();
        assert_eq!(cur.gpus[0].status, GpuLifecycleState::Retired);
        assert!(cur.gpus[0].error.is_some());
        assert_eq!(cur.gpus[1].status, GpuLifecycleState::Initializing);
        assert!(cur.gpus[1].error.is_none());
    }

    #[test]
    fn b4_mining_stats_payload_contains_real_rig_and_gpu_telemetry() {
        let pci0 = PciBusId::parse("0000:09:00.0").unwrap();
        let pool = PoolRuntimeSnapshot {
            url: "stratum+tcp://127.0.0.1:3333".into(),
            ping_ms: None,
            difficulty: None,
            connected: true,
            user: "prl1qtest".into(),
            wallet: "prl1qtest".into(),
            worker: String::new(),
            index: 0,
            pools: vec!["stratum+tcp://127.0.0.1:3333".into()],
        };
        let mut rig = RigRuntimeSnapshot::new(
            "1.0.0",
            pool,
            vec![GpuRuntimeSnapshot {
                id: 0,
                name: "RX 6700 XT".into(),
                vendor: DeviceVendor::Amd,
                arch: "gfx1031".into(),
                pci_bus_id: pci0,
                sensors: GpuSensors {
                    temperature_c: Some(62.0),
                    power_w: Some(155.0),
                    ..GpuSensors::default()
                },
                hashrate: 22.5e12,
                hashrate_per_watt: Some(22.5e12 / 155.0),
                accepted_shares: 7,
                invalid_shares: 1,
                compute_errors: 0,
                status: GpuLifecycleState::Mining,
                paused_by: Vec::new(),
                error: None,
                quarantined_vram_mib: 0,
                active_lane: Some("amd-gfx1031-gemm-dot4-v1".into()),
            }],
        );
        rig.hashrate = 22.5e12;
        rig.power_w = Some(155.0);
        rig.accepted_shares = 7;
        rig.invalid_shares = 1;
        rig.uptime = 123;

        let payload = build_mining_stats_payload(&rig);
        assert_eq!(payload["accepted"], 7);
        assert_eq!(payload["rejected"], 1);
        assert_eq!(payload["uptime"], 123);
        assert!((payload["hashrate"].as_f64().unwrap() - 22.5e12).abs() < 1.0);
        assert_eq!(payload["gpus"][0]["pci"], "0000:09:00.0");
        assert_eq!(payload["gpus"][0]["temp_c"], 62.0);
    }

    #[test]
    fn b10_req_id_share_attribution_handles_out_of_order_and_stale_drops() {
        let pci0 = PciBusId::parse("0000:01:00.0").unwrap();
        let pci1 = PciBusId::parse("0000:09:00.0").unwrap();
        let (tx, rx) = broadcast::channel(16);
        let mut attr = ShareAttributionState::from_receiver(rx);

        // GPU 0 submits req 10 (stale dropped), GPU 1 submits req 11 (accepted), GPU 0 submits req 12 (rejected)
        // Out-of-order outcomes arrive: req 11 accepted first, then req 10 stale, then req 12 rejected.
        tx.send(ShareOutcomeEvent {
            req_id: Some(11),
            pci_bus_id: pci1.clone(),
            job_id: "j1".into(),
            job_generation: 1,
            outcome: ShareOutcome::Accepted,
        })
        .unwrap();
        tx.send(ShareOutcomeEvent {
            req_id: Some(10),
            pci_bus_id: pci0.clone(),
            job_id: "j0".into(),
            job_generation: 0,
            outcome: ShareOutcome::StaleDroppedLocal,
        })
        .unwrap();
        tx.send(ShareOutcomeEvent {
            req_id: Some(12),
            pci_bus_id: pci0.clone(),
            job_id: "j1".into(),
            job_generation: 1,
            outcome: ShareOutcome::Rejected {
                reason: Some("low diff".into()),
            },
        })
        .unwrap();

        attr.drain_events();
        assert_eq!(attr.per_gpu_accepted.get(&pci1).copied(), Some(1));
        assert_eq!(attr.per_gpu_accepted.get(&pci0).copied(), None);
        assert_eq!(attr.per_gpu_rejected.get(&pci0).copied(), Some(1));
        assert_eq!(attr.per_gpu_rejected.get(&pci1).copied(), None);
    }

    #[test]
    fn cli_wave2_flags_resolve_into_config() {
        use clap::Parser;
        let wd_path = std::env::temp_dir().join(format!(
            "tominer_test_wd_{}.sh",
            std::process::id()
        ));
        std::fs::write(&wd_path, "#!/bin/sh\nexit 0\n").expect("write temp watchdog script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&wd_path).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&wd_path, perms).unwrap();
        }
        let wd_str = wd_path.to_string_lossy().to_string();

        let parsed = crate::cli::Cli::try_parse_from([
            "tominer",
            "-o",
            "stratum+tcp://127.0.0.1:3333",
            "-u",
            "prl1qtest",
            "--vram-budget-mib",
            "6144",
            "--max-rejects",
            "7",
            "--max-difficulty",
            "500000",
            "--diff-factor",
            "2.0",
            "--watchdog-script",
            wd_str.as_str(),
            "--devices-pci",
            "01:00.0,09:00.0",
            "--no-reset-on-exit",
            "--iter-profile",
            "--force-mclock-810",
        ])
        .expect("parse wave 2 CLI flags");

        let cwd = std::env::temp_dir();
        let (cfg, _opts) = parsed.run.resolve_all(&cwd).expect("resolve wave 2 config");
        let _ = std::fs::remove_file(&wd_path);
        assert_eq!(cfg.vram_budget_mib, Some(6144));
        assert_eq!(cfg.max_rejects, 7);
        assert_eq!(cfg.max_difficulty, Some(500_000.0));
        assert_eq!(cfg.diff_factor, Some(2.0));
        assert_eq!(cfg.watchdog_script, Some(wd_path));
        assert_eq!(
            cfg.devices_pci,
            Some(vec!["0000:01:00.0".into(), "0000:09:00.0".into()])
        );
        assert!(cfg.no_reset_on_exit);
        assert!(cfg.iter_profile);
        assert!(cfg.force_mclock_810);
    }
}
