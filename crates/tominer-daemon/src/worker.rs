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
use tokio::sync::{mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;
use tominer_api::{ApiState, DefaultControlBridge, PoolSwitchResponse};
use tominer_core::config::ResolvedConfig;
use tominer_core::exit_codes::{
    DRAIN_ALL_RETIRED_SECS, DRAIN_GPU_FAULT_SECS, EXIT_ALL_GPUS_RETIRED, EXIT_CONFIG_RELOAD,
    EXIT_ERROR, EXIT_GPU_FAULT, EXIT_OK,
};
use tominer_core::ipc::{
    read_frame, write_frame, IpcEnvelope, SupervisorToWorker, WorkerToSupervisor,
};
use tominer_core::logging::{init_logging, LogConfig};
use tominer_core::pause_mask::{PauseMask, RigPauseTable, BIT_API, BIT_SCHEDULE, BIT_THERMAL};
use tominer_core::protocol::{
    ActiveJob, ChallengeTask, MatrixMerkleProof, PearlMiningParams, ProofEncoding,
};
use tominer_core::types::{
    GpuLifecycleState, GpuRuntimeSnapshot, GpuSensors, PauseReason, PciBusId, PoolRuntimeSnapshot,
    RigRuntimeSnapshot, RuntimeStage, WorkerDeviceDescriptor,
};
use tominer_hal::hip::HipBackend;
use tominer_hal::{
    ComputeBackend, GpuDevice, GpuIdentity, QuarantineConfig, StreamPriority, VerifiedBundle,
};
use tominer_hwmon::{RigSensorSnapshot, CONTROL_TICK_SECS, SAMPLER_POLL_INTERVAL};
use tominer_pearl::{
    compute_header_hash, encode_plain_proof_wire, launch_gemm_slice_and_collect_hits,
    prepare_gpu_job, run_startup_selftest, AbortFanout, CandidateHit, CandidateSender,
    FrozenNonceFrame, GpuChallengeRunner, GpuHashrateMeter, ProofWorker, ProofWorkerConfig,
    ProofWorkerEvent, SelfTestFaultInjection, MERKLE_CHUNK_BYTES,
};
use tominer_stratum::{
    ChallengeSolver, ChannelChallengeSolver, CpuBlake3ChallengeSolver, PoolManager,
    PoolManagerConfig, PoolSwitchCommand,
};

use crate::cli::DaemonRuntimeOpts;
use crate::gpu_runtime::{resolve_kernel_bundle_path, start_gpu_runtime};
use crate::hotkeys;
use crate::hwmon_wiring;
use crate::list_devices::discover_devices;
use crate::supervisor::{
    next_ipc_seq, now_unix_ms, now_unix_secs, FaultReportFile, ENV_INTERNAL_FAULT_REPORT_PATH,
    ENV_INTERNAL_IPC_FD, ENV_INTERNAL_RECONFIG_COUNT, ENV_INTERNAL_RECONFIG_LAST_AGO,
};
use crate::tips;

#[cfg(unix)]
use std::os::unix::io::FromRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;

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
    // Pin CUDA driver environment BEFORE spawning any Tokio or background threads.
    std::env::set_var("CUDA_MODULE_LOADING", "LAZY");
    std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");

    #[cfg(unix)]
    let mut ipc_stream = match attach_unix_ipc_fd() {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: worker failed to attach to IPC fd: {err}");
            return EXIT_ERROR;
        }
    };

    #[cfg(unix)]
    let handshake = match read_hello_ack(&mut ipc_stream) {
        Ok(h) => h,
        Err(err) => {
            eprintln!("error: worker IPC handshake failed: {err}");
            return EXIT_ERROR;
        }
    };

    #[cfg(not(unix))]
    let handshake = HandshakeInfo {
        assigned_pci: std::env::var(crate::supervisor::ENV_INTERNAL_ISOLATE_GPU).ok(),
        prior_fault_count: 0,
        prior_freeze_count: 0,
        vram_quarantine_required: false,
    };

    #[cfg(feature = "test-harness")]
    if let Ok(scenario) = std::env::var("TOMINER_TEST_SCENARIO") {
        #[cfg(unix)]
        {
            if let Err(err) =
                send_worker_ready(&mut ipc_stream, &cfg, &handshake, "test_harness")
            {
                eprintln!("error: failed to send WorkerReady in test scenario: {err}");
                return EXIT_ERROR;
            }
            return test_scenarios::run_test_scenario(
                &scenario,
                &cfg,
                &handshake,
                &mut ipc_stream,
            );
        }
        #[cfg(not(unix))]
        return test_scenarios::run_test_scenario_no_ipc(&scenario, &cfg, &handshake);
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
        #[cfg(unix)]
        if handshake.assigned_pci.is_some() {
            run_isolated_worker_async(cfg, daemon_opts, handshake, ipc_stream).await
        } else {
            if let Err(err) = send_worker_ready(&mut ipc_stream, &cfg, &handshake, "m0_scaffold") {
                tracing::error!("worker failed to send WorkerReady: {err}");
                return EXIT_ERROR;
            }
            run_shared_worker_async(cfg, daemon_opts, handshake, ipc_stream).await
        }
        #[cfg(not(unix))]
        run_worker_async_no_ipc(cfg, daemon_opts, handshake).await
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

#[cfg(unix)]
fn read_hello_ack(ipc: &mut UnixStream) -> Result<HandshakeInfo, String> {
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

#[cfg(unix)]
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

#[cfg(unix)]
fn send_worker_ready(
    ipc: &mut UnixStream,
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

#[cfg(unix)]
fn send_ipc_locked(ipc_write: &Mutex<UnixStream>, body: WorkerToSupervisor) {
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

/// Isolated single-GPU worker mode (`--isolate-gpus`):
/// zero `PoolManager`, zero Axum HTTP server, communicates exclusively with broker over `PRLI` IPC.
#[cfg(unix)]
async fn run_isolated_worker_async(
    cfg: ResolvedConfig,
    daemon_opts: DaemonRuntimeOpts,
    handshake: HandshakeInfo,
    ipc_stream: UnixStream,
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

    // Probe optional GPU compute backend + `.prlkb` bundle for `assigned_pci`.
    let bundle_opt = if cfg.disable_gpu_amd {
        None
    } else if let Some(bundle_path) = resolve_kernel_bundle_path(daemon_opts.kernel_bundle.as_deref())
    {
        match VerifiedBundle::from_file(&bundle_path) {
            Ok(b) => Some(Arc::new(b)),
            Err(err) => {
                tracing::error!(path = %bundle_path.display(), error = %err, "failed to verify .prlkb bundle");
                send_ipc_locked(
                    &ipc_write,
                    WorkerToSupervisor::GpuStateChanged {
                        pci_bus_id: assigned_pci,
                        state: GpuLifecycleState::Retired,
                        error: Some(format!("kernel bundle verification failed: {err}")),
                    },
                );
                return EXIT_ALL_GPUS_RETIRED;
            }
        }
    } else {
        None
    };

    let hip_target: Option<(Arc<HipBackend>, GpuIdentity, Arc<VerifiedBundle>)> =
        if let Some(bundle) = bundle_opt {
            match HipBackend::load() {
                Ok(backend) => match backend.enumerate_devices() {
                    Ok(mut devs) => {
                        devs.sort_by_key(|g| g.pci_bdf);
                        devs.into_iter()
                            .find(|g| g.pci_bdf.to_string() == assigned_pci)
                            .map(|id| (Arc::new(backend), id, bundle))
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "HIP enumeration failed in isolated worker");
                        None
                    }
                },
                Err(err) => {
                    tracing::debug!(error = %err, "HIP runtime unavailable in isolated worker");
                    None
                }
            }
        } else {
            None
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
    let mut proof_worker: Option<ProofWorker> = None;

    if let Some((backend, identity, bundle)) = hip_target {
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
            Ok(r) => r,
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
        let mut descriptors =
            build_worker_descriptors(&cfg, Some(&assigned_pci), &report.artifact_id);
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
                active_lane: report.artifact_id.clone(),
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
        let ipc_for_proof = Arc::clone(&ipc_write);
        let trigger_for_proof = trigger_exit.clone();

        let pw = match ProofWorker::spawn(
            ProofWorkerConfig {
                gpu_count: 1,
                send_stales: cfg.send_stales,
                ..ProofWorkerConfig::default()
            },
            Arc::clone(&current_job_gen),
            move |ev| match ev {
                ProofWorkerEvent::Verified(share) => {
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
                        }
                        Err(err) => {
                            tracing::warn!(error = %err, "failed to encode PlainProof for IPC");
                        }
                    }
                }
                ProofWorkerEvent::StaleDropped { .. } => {}
                ProofWorkerEvent::ComputeError { .. } => {
                    pow_ref_rejected_cb.fetch_add(1, Ordering::Relaxed);
                }
                ProofWorkerEvent::FaultEscalation {
                    pci_bus_id,
                    consecutive,
                    ..
                } => {
                    let detail = format!(
                        "consecutive CPU pow_ref errors ({consecutive}) exceeded threshold"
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

        let proof_tx: CandidateSender = pw.sender().expect("fresh ProofWorker sender");
        proof_worker = Some(pw);

        let pci_bus_id = identity.pci_bdf.to_pci_bus_id();
        let active_lane_name = report.artifact_id;
        let ipc_for_gpu = Arc::clone(&ipc_write);
        let pause_for_gpu = Arc::clone(&pause_mask);
        let abort_for_gpu = Arc::clone(&abort_fanout);
        let shutdown_for_gpu = Arc::clone(&shutdown_flag);
        let job_gen_for_gpu = Arc::clone(&current_job_gen);
        let trigger_for_gpu = trigger_exit.clone();
        let mut job_rx_gpu = job_rx.clone();

        let (gpu_chal_tx, mut gpu_chal_rx) =
            mpsc::channel::<(ChallengeTask, CancellationToken)>(8);
        let chal_ipc = Arc::clone(&ipc_write);
        tokio::spawn(async move {
            while let Some((task, cancel)) = challenge_rx.recv().await {
                if gpu_chal_tx.try_send((task.clone(), cancel.clone())).is_err() {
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
            }
        });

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

                let challenge_runner = GpuChallengeRunner::new();
                let mut meter = GpuHashrateMeter::new();
                let mut active_job: Option<Arc<ActiveJob>> = None;
                let mut active_gpu_job: Option<tominer_pearl::PreparedGpuJob> = None;
                let mut active_frame: Option<Arc<FrozenNonceFrame>> = None;
                let mut active_zero_cache: Option<Arc<tominer_pearl::ZeroCvCache>> = None;
                let mut nonce_prefix: u64 = 0;
                let mut nonce_stride: u64 = 1;
                let mut nonce_counter: u64 = 0;
                let mut next_row_start: u32 = 0;
                let mut slices_completed: u64 = 0;
                let mut last_slice_ms: u64 = 0;
                let mut last_hb = Instant::now();

                while !shutdown_for_gpu.load(Ordering::Acquire) {
                    if let Ok((task, cancel)) = gpu_chal_rx.try_recv() {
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
                    }

                    let paused = pause_for_gpu.is_paused();
                    meter.set_paused(paused);
                    if paused {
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

                    if job_rx_gpu.has_changed().unwrap_or(false) || active_job.is_none() {
                        let latest = job_rx_gpu.borrow_and_update().clone();
                        match latest {
                            Some(assigned) => {
                                let is_new = active_job
                                    .as_ref()
                                    .map(|j| j.job_generation != assigned.job.job_generation)
                                    .unwrap_or(true);
                                if is_new {
                                    if let Some(old) = active_gpu_job.take() {
                                        old.free_all(dev.as_ref());
                                    }
                                    job_gen_for_gpu
                                        .store(assigned.job.job_generation, Ordering::Release);
                                    match prepare_gpu_job(
                                        dev.as_ref(),
                                        lane.jobprep_module(),
                                        shadow_stream,
                                        &assigned.job.header_76b,
                                        assigned.job.params,
                                    ) {
                                        Ok(prep) => {
                                            let frame = Arc::new(FrozenNonceFrame {
                                                job_generation: assigned.job.job_generation,
                                                job_id: assigned.job.job_id.clone(),
                                                header_hash: compute_header_hash(
                                                    &assigned.job.header_76b,
                                                ),
                                                params: assigned.job.params,
                                                root_a: prep.root_a,
                                                root_b: prep.root_b,
                                            });
                                            active_zero_cache =
                                                Some(Arc::new(prep.zero_cv_cache.clone()));
                                            active_frame = Some(frame);
                                            active_gpu_job = Some(prep);
                                            active_job = Some(Arc::new(assigned.job));
                                            nonce_prefix = assigned.nonce_start;
                                            nonce_stride = assigned.nonce_stride.max(1);
                                            nonce_counter = 0;
                                            next_row_start = 0;
                                        }
                                        Err(err) => {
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
                            }
                            None => {
                                if let Some(old) = active_gpu_job.take() {
                                    old.free_all(dev.as_ref());
                                }
                                active_job = None;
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

                    let (Some(job), Some(gpu_job), Some(frame), Some(zero_cache)) = (
                        active_job.as_ref(),
                        active_gpu_job.as_ref(),
                        active_frame.as_ref(),
                        active_zero_cache.as_ref(),
                    ) else {
                        std::thread::sleep(Duration::from_millis(25));
                        continue;
                    };

                    let p = job.params;
                    let slice_rows = (p.rows_pattern * 8).min(p.m - next_row_start);
                    let nonce_count = 32u32;
                    let nonce_base = (nonce_prefix & !0xFFFF_FFFF_FFFF)
                        | ((nonce_prefix.wrapping_add(nonce_counter)) & 0xFFFF_FFFF_FFFF);
                    nonce_counter = nonce_counter
                        .wrapping_add((nonce_count as u64).saturating_mul(nonce_stride))
                        & 0xFFFF_FFFF_FFFF;
                    let expected_epoch = cancel_atomic.load(Ordering::Acquire);

                    let slice_start = Instant::now();
                    match launch_gemm_slice_and_collect_hits(
                        dev.as_ref(),
                        lane.as_ref(),
                        active_stream,
                        gpu_job,
                        &job.target_be,
                        next_row_start,
                        slice_rows,
                        nonce_base,
                        nonce_count,
                        job.job_generation,
                        cancel_pinned.device_ptr,
                        expected_epoch,
                    ) {
                        Ok(hits) => {
                            let elapsed = slice_start.elapsed();
                            last_slice_ms = elapsed.as_millis() as u64;
                            slices_completed = slices_completed.saturating_add(1);
                            let slice_tiles = ((slice_rows / p.rows_pattern) as u64)
                                * ((p.n / p.cols_pattern) as u64);
                            let _ = meter.record_slice(slice_tiles, nonce_count as u64, elapsed);
                            let snap = meter.snapshot();
                            let hs = snap.hashrate_1m_hs.max(snap.hashrate_instant_hs);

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

                            for rec in hits {
                                let a_leaf = ((rec.tile_row as u64) * (p.k as u64))
                                    / (MERKLE_CHUNK_BYTES as u64);
                                let b_leaf = ((rec.tile_col as u64) * (p.k as u64))
                                    / (MERKLE_CHUNK_BYTES as u64);
                                if let (Ok(a_proof), Ok(b_proof)) = (
                                    gpu_job.open_a_merkle_proof(dev.as_ref(), a_leaf),
                                    gpu_job.open_b_merkle_proof(dev.as_ref(), b_leaf),
                                ) {
                                    let cand = CandidateHit {
                                        gpu_index: 0,
                                        pci_bus_id: pci_bus_id.clone(),
                                        job: Arc::clone(job),
                                        frame: Arc::clone(frame),
                                        zero_cv_cache: Arc::clone(zero_cache),
                                        hit_record: rec,
                                        matrix_proof: MatrixMerkleProof { a_proof, b_proof },
                                        raw_tail: Vec::new(),
                                        reported_hs: hs,
                                    };
                                    let _ = proof_tx.try_send(cand);
                                }
                            }

                            next_row_start += slice_rows;
                            if next_row_start >= p.m {
                                next_row_start = 0;
                            }
                        }
                        Err(err) => {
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

                abort_for_gpu.unregister_gpu(0);
                if let Some(old) = active_gpu_job.take() {
                    old.free_all(dev.as_ref());
                }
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
            let mut mining_params = PearlMiningParams::default_arch();
            loop {
                match read_frame::<_, SupervisorToWorker>(&mut stream) {
                    Ok((hdr, env)) => match env.body {
                        SupervisorToWorker::AssignJob {
                            job_generation,
                            job_id,
                            header_76b,
                            target_be,
                            clean_jobs,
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
        let _ = handle.join();
    }
    if let Some(pw) = proof_worker {
        pw.shutdown();
    }

    send_ipc_locked(
        &ipc_write,
        WorkerToSupervisor::DrainComplete {
            drained_shares: 0,
            dropped_shares: 0,
        },
    );

    exit_code
}

#[cfg(unix)]
async fn run_shared_worker_async(
    cfg: ResolvedConfig,
    daemon_opts: DaemonRuntimeOpts,
    handshake: HandshakeInfo,
    ipc_stream: UnixStream,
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

    // Build initial runtime snapshot and pause table.
    let discovered = discover_devices(cfg.disable_gpu_amd, cfg.disable_gpu_nvidia);
    let gpu_snaps: Vec<GpuRuntimeSnapshot> = discovered
        .into_iter()
        .filter(|d| {
            handshake
                .assigned_pci
                .as_deref()
                .is_none_or(|pci| pci == d.pci_bus_id.as_str())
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

    let mut oc_manager = match hwmon_wiring::ActiveOcManager::initialize(
        &cfg,
        &snapshot.load().gpus,
        &oc_plans,
        oc_specs,
        daemon_opts.no_internal_nvml,
    ) {
        Ok(m) => m,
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
        Arc::clone(&snapshot),
        Arc::clone(&pause_table),
        pool_handle.clone(),
        challenge_rx,
        trigger_exit.clone(),
    );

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
        let bridge = DefaultControlBridge::new(Arc::clone(&snapshot))
            .with_pause_table(Arc::clone(&pause_table))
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
    let trigger_from_ipc = trigger_exit.clone();
    let pause_table_ipc = Arc::clone(&pause_table);
    let _ = ipc_stream.set_read_timeout(Some(Duration::from_millis(200)));
    let ipc_for_drain = ipc_stream.try_clone().ok();
    std::thread::spawn(move || {
        let mut stream = ipc_stream;
        loop {
            match read_frame::<_, SupervisorToWorker>(&mut stream) {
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

    let mut hotkeys_guard = hotkeys::spawn_tty_hotkeys(pool_handle.clone(), cfg.pools.len());
    let mut tips_engine = tips::TipsEngine::from_resolved(&cfg);
    let worker_started_at = Instant::now();
    let mut sensor_tick = tokio::time::interval(SAMPLER_POLL_INTERVAL);
    sensor_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut safety_tick = tokio::time::interval(Duration::from_secs(CONTROL_TICK_SECS));
    safety_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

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
            _ = sensor_tick.tick() => {
                if let Some(ref sampler) = sensor_sampler {
                    let sensor_snap = sampler.snapshot();
                    hwmon_wiring::sync_sensors_into_snapshot(&snapshot, &sensor_snap);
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
                let emergency = if let Some(ref mut oc) = oc_manager {
                    oc.apply_tick_outcome(&outcome, &pool_handle)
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
                    break EXIT_OK;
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
    if let Some(ref mut oc) = oc_manager {
        oc.rollback_all();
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

#[cfg(not(unix))]
async fn run_worker_async_no_ipc(
    _cfg: ResolvedConfig,
    _daemon_opts: DaemonRuntimeOpts,
    _handshake: HandshakeInfo,
) -> i32 {
    let _ = tokio::signal::ctrl_c().await;
    EXIT_OK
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
    use tominer_pearl::{compute_header_hash, encode_plain_proof_wire, NoncePartition};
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
        let mp = MerkleProof {
            leaf_index: 0,
            leaf_data: vec![0xAA; 64],
            sibling_hashes: vec![[0x11; 32]],
            tree_depth: 1,
            root_hash: [0x22; 32],
        };
        PlainProof {
            header_hash: compute_header_hash(header_76b),
            nonce,
            matrix_proof: MatrixMerkleProof {
                a_proof: mp.clone(),
                b_proof: mp,
            },
            checker_coords: vec![(0, 0)],
            raw_tail: Vec::new(),
            ticket_digest: [0x33; 32],
        }
    }

    #[cfg(unix)]
    pub(super) fn run_test_scenario(
        scenario: &str,
        cfg: &ResolvedConfig,
        handshake: &HandshakeInfo,
        ipc: &mut std::os::unix::net::UnixStream,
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

                let send_msg = |stream: &mut std::os::unix::net::UnixStream,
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

    #[cfg(not(unix))]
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
