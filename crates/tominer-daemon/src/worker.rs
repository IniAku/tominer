//! Worker process runtime (`TOMINER_INTERNAL_WORKER=1`).
//!
//! Pins `CUDA_MODULE_LOADING=LAZY` and `CUDA_DEVICE_ORDER=PCI_BUS_ID` before spawning any
//! threads, attaches to `TOMINER_INTERNAL_IPC_FD` for `PRLI` handshake, and wires
//! `tominer_stratum::PoolManager` + `tominer_api::serve` (`DefaultControlBridge`).

use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use tokio::sync::oneshot;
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
use tominer_core::pause_mask::RigPauseTable;
use tominer_core::types::{
    GpuLifecycleState, GpuRuntimeSnapshot, GpuSensors, PoolRuntimeSnapshot, RigRuntimeSnapshot,
    RuntimeStage, WorkerDeviceDescriptor,
};
use tominer_stratum::{
    ChannelChallengeSolver, PoolManager, PoolManagerConfig, PoolSwitchCommand,
};

use crate::cli::DaemonRuntimeOpts;
use crate::gpu_runtime::start_gpu_runtime;
use crate::list_devices::discover_devices;
use crate::supervisor::{
    next_ipc_seq, now_unix_ms, ENV_INTERNAL_IPC_FD, ENV_INTERNAL_RECONFIG_COUNT,
    ENV_INTERNAL_RECONFIG_LAST_AGO,
};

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
    let handshake = match perform_handshake(&mut ipc_stream, &cfg) {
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
        return test_scenarios::run_test_scenario(&scenario, &cfg, &handshake, &mut ipc_stream);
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
        let exit_code = run_worker_async(cfg, daemon_opts, handshake, ipc_stream).await;
        #[cfg(not(unix))]
        let exit_code = run_worker_async_no_ipc(cfg, daemon_opts, handshake).await;
        exit_code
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
fn perform_handshake(
    ipc: &mut UnixStream,
    cfg: &ResolvedConfig,
) -> Result<HandshakeInfo, String> {
    let (_, env): (_, IpcEnvelope<SupervisorToWorker>) =
        read_frame(ipc).map_err(|e| format!("reading HelloAck: {e}"))?;

    let info = match env.body {
        SupervisorToWorker::HelloAck {
            assigned_pci,
            prior_fault_count,
            prior_freeze_count,
            vram_quarantine_required,
            ..
        } => HandshakeInfo {
            assigned_pci,
            prior_fault_count,
            prior_freeze_count,
            vram_quarantine_required,
        },
        other => {
            return Err(format!("expected HelloAck, received {other:?}"));
        }
    };

    let discovered = discover_devices(cfg.disable_gpu_amd, cfg.disable_gpu_nvidia);
    let devices: Vec<WorkerDeviceDescriptor> = discovered
        .into_iter()
        .filter(|d| {
            info.assigned_pci
                .as_deref()
                .is_none_or(|pci| pci == d.pci_bus_id.as_str())
        })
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
            active_lane: "m0_scaffold".to_string(),
        })
        .collect();

    let ready = IpcEnvelope {
        seq: next_ipc_seq(),
        sent_at_ms: now_unix_ms(),
        body: WorkerToSupervisor::WorkerReady {
            worker_pid: std::process::id(),
            devices,
        },
    };
    write_frame(ipc, &ready, 0).map_err(|e| format!("writing WorkerReady: {e}"))?;
    Ok(info)
}

#[cfg(unix)]
async fn run_worker_async(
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
    let pause_table = Arc::new(RigPauseTable::new(pcis));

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
                        if let Ok(pci) = tominer_core::types::PciBusId::parse(&pci_bus_id) {
                            if let Some(m) = pause_table_ipc.get_by_pci(&pci) {
                                use tominer_core::pause_mask::{
                                    BIT_API, BIT_SCHEDULE, BIT_THERMAL,
                                };
                                use tominer_core::types::PauseReason;
                                for (bit, reason) in [
                                    (BIT_THERMAL, PauseReason::Thermal),
                                    (BIT_SCHEDULE, PauseReason::Schedule),
                                    (BIT_API, PauseReason::Api),
                                ] {
                                    if mask & bit != 0 {
                                        m.set(reason);
                                    } else {
                                        m.clear(reason);
                                    }
                                }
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

    tracing::info!(
        assigned_pci = ?handshake.assigned_pci,
        prior_fault_count = handshake.prior_fault_count,
        prior_freeze_count = handshake.prior_freeze_count,
        vram_quarantine = handshake.vram_quarantine_required,
        watchdog_secs = daemon_opts.watchdog_timeout_secs,
        "tominer worker ready (M0 control-plane & Stratum runtime)"
    );

    let exit_code = tokio::select! {
        res = &mut exit_rx => res.unwrap_or(EXIT_OK),
        _ = tokio::signal::ctrl_c() => EXIT_OK,
    };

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
    use std::time::Duration;

    use serde::Serialize;
    use tominer_core::config::ResolvedConfig;
    use tominer_core::exit_codes::{
        EXIT_ALL_GPUS_RETIRED, EXIT_CONFIG_RELOAD, EXIT_ERROR, EXIT_FREEZE_WATCHDOG,
        EXIT_GPU_FAULT, EXIT_OK,
    };
    use tominer_core::ipc::{
        read_frame, write_frame, IpcEnvelope, SupervisorToWorker, WorkerToSupervisor,
    };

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
            if let Ok(line) = serde_json::to_string(&rec) {
                let _ = writeln!(f, "{line}");
                let _ = f.flush();
            }
        }
        fs::read_to_string(&path)
            .map(|s| s.lines().count())
            .unwrap_or(1)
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
