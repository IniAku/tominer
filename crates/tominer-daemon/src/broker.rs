//! `--isolate-gpus` multi-worker supervisor broker.
//!
//! Owns the single `tominer_stratum::PoolManager` (zero N-way pool connection multiplication),
//! the single `tominer_api::serve` HTTP control plane, the shared `Arc<ArcSwap<RigRuntimeSnapshot>>`,
//! and the authoritative `RigPauseTable`. Spawns one isolated worker subprocess per selected PCI GPU
//! (`TOMINER_INTERNAL_ISOLATE_GPU=<pci>`), multiplexes bidirectional `PRLI` IPC, routes
//! `pearl.challenge` to the fastest healthy unpaused worker, and restarts ONLY a faulted/frozen
//! GPU (`exit 72`/`74`) while healthy sibling GPUs and the Stratum connection remain uninterrupted.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::Path;
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::{mpsc, oneshot, Notify};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tominer_api::{
    ApiState, ControlBridge, ControlError, ControlStateResponse, DefaultControlBridge, GpuOcStatus,
    GpuPauseStatus, OcApplyResponse, OcMutationPayload, PoolSwitchRequest, PoolSwitchResponse,
};
use tominer_core::config::{ConfigOverlay, DeviceFilter, ResolvedConfig};
use tominer_core::exit_codes::{
    classify_wait_status, ExitClassification, DRAIN_ALL_RETIRED_SECS, DRAIN_GPU_FAULT_SECS,
    EXIT_ALL_GPUS_RETIRED, EXIT_CLI_ERROR, EXIT_CONFIG_RELOAD, EXIT_ERROR, EXIT_OK,
};
use tominer_core::ipc::{
    decode_frame_header, decode_frame_payload, encode_frame, IpcEnvelope, IpcError,
    IpcFrameHeader, ShutdownReason, SupervisorToWorker, WorkerToSupervisor, IPC_HEADER_BYTES,
};
use tominer_core::logging::{init_logging, LogConfig};
use tominer_core::pause_mask::RigPauseTable;
use tominer_core::protocol::{
    ActiveJob, ChallengeSolution, ChallengeTask, PearlMiningParams, VerifiedShare,
};
use tominer_core::types::{
    DeviceDescriptor, DeviceVendor, GpuLifecycleState, GpuRuntimeSnapshot, GpuSensors, PciBusId,
    PoolRuntimeSnapshot, RigRuntimeSnapshot, RuntimeStage,
};
use tominer_hwmon::{RigSensorSnapshot, CONTROL_TICK_SECS, SAMPLER_POLL_INTERVAL};
use tominer_pearl::NoncePartition;
use tominer_stratum::{
    decode_plain_proof, ChallengeDispatchMsg, ChallengeSolver, ChannelChallengeSolver,
    CpuBlake3ChallengeSolver, PoolManager, PoolManagerConfig, PoolManagerHandle, PoolSwitchCommand,
};
use tracing::{debug, error, info, warn};

use crate::cli::{DaemonRuntimeOpts, RunArgs};
use crate::gpu_runtime::{gpu_selected_by_config, select_rig_reported_hs};
use crate::hotkeys;
use crate::hwmon_wiring;
#[path = "ipc_transport.rs"]
pub(crate) mod ipc_transport;
use crate::list_devices::discover_devices;
use crate::supervisor::{
    effective_clean_run_secs, effective_max_reconfigs_per_hour, effective_stale_log_secs,
    install_signal_handlers, next_ipc_seq, now_unix_ms, now_unix_secs, prune_reconfig_window,
    purge_stale_reports, read_fault_report_pci, read_freeze_report_pci,
    run_reboot_hook_if_configured, run_startup_hook_if_configured, run_watchdog_hook_if_configured,
    shutdown_requested, spawn_worker_process, WorkerSpawnSpec, SHUTDOWN_GRACE_SECS,
};
use crate::tips;
use crate::worker::build_mining_stats_payload;

struct ManagedSlot {
    slot_idx: usize,
    pci: String,
    pci_bus_id: PciBusId,
    worker_gen: u64,
    child: Option<Child>,
    #[cfg(windows)]
    _job: Option<crate::supervisor::JobObjectGuard>,
    ipc_tx: Option<mpsc::UnboundedSender<SupervisorToWorker>>,
    ipc_reader_open: bool,
    ipc_tasks: Vec<JoinHandle<()>>,
    fault_report_path: std::path::PathBuf,
    freeze_report_path: std::path::PathBuf,
    spawned_at: Instant,
    fault_count: u32,
    freeze_count: u32,
    restart_epoch: u32,
    vram_quarantine_required: bool,
    retired: bool,
    cleanly_exited: bool,
    ready: bool,
    last_hashrate_hs: f64,
    last_sent_pause_mask: u8,
    last_ipc_fault_pci: Option<String>,
    last_ipc_freeze_pci: Option<String>,
}

enum BrokerIpcEvent {
    Message {
        slot_idx: usize,
        worker_gen: u64,
        body: WorkerToSupervisor,
    },
    Eof {
        slot_idx: usize,
        worker_gen: u64,
    },
}

struct PendingChallenge {
    slot_idx: usize,
    task: ChallengeTask,
    cancel: CancellationToken,
    resp_tx: oneshot::Sender<ChallengeSolution>,
}

/// Control bridge delegating to [`DefaultControlBridge`] while immediately waking the broker loop
/// so `POST /control/pause` and `POST /control/resume` push `SetPauseMask` over `PRLI` IPC.
struct BrokerControlBridge {
    inner: DefaultControlBridge,
    pause_notify: Arc<Notify>,
}

impl ControlBridge for BrokerControlBridge {
    fn control_state(&self) -> ControlStateResponse {
        self.inner.control_state()
    }

    fn pause_gpus(&self, gpus: Option<Vec<u32>>) -> Result<Vec<GpuPauseStatus>, ControlError> {
        let res = self.inner.pause_gpus(gpus)?;
        self.pause_notify.notify_one();
        Ok(res)
    }

    fn resume_gpus(&self, gpus: Option<Vec<u32>>) -> Result<Vec<GpuPauseStatus>, ControlError> {
        let res = self.inner.resume_gpus(gpus)?;
        self.pause_notify.notify_one();
        Ok(res)
    }

    fn switch_pool(&self, req: PoolSwitchRequest) -> Result<PoolSwitchResponse, ControlError> {
        self.inner.switch_pool(req)
    }

    fn trigger_config_reload_exit_73(&self) {
        self.inner.trigger_config_reload_exit_73();
    }

    fn validate_config_overlay(&self, overlay: &ConfigOverlay) -> Result<(), String> {
        self.inner.validate_config_overlay(overlay)
    }

    fn get_oc(&self, gpu: Option<u32>) -> Result<Vec<GpuOcStatus>, ControlError> {
        self.inner.get_oc(gpu)
    }

    fn apply_oc(
        &self,
        gpu: Option<u32>,
        payload: OcMutationPayload,
        merge: bool,
    ) -> Result<OcApplyResponse, ControlError> {
        self.inner.apply_oc(gpu, payload, merge)
    }

    fn reset_oc(&self, gpu: Option<u32>) -> Result<OcApplyResponse, ControlError> {
        self.inner.reset_oc(gpu)
    }
}

/// Resolves the ordered list of target PCI bus IDs and matching discovered metadata.
fn resolve_target_devices(cfg: &ResolvedConfig) -> Vec<(String, Option<DeviceDescriptor>)> {
    let discovered = discover_devices(cfg.disable_gpu_amd, cfg.disable_gpu_nvidia);

    #[cfg(feature = "test-harness")]
    if let Ok(raw) = std::env::var("TOMINER_TEST_ISOLATE_DEVICES") {
        let synthetic: Vec<(String, Option<DeviceDescriptor>)> = raw
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| {
                let norm = PciBusId::parse(s)
                    .map(|p| p.as_str().to_string())
                    .unwrap_or_else(|_| s.to_string());
                let matched = discovered
                    .iter()
                    .find(|d| d.pci_bus_id.as_str() == norm)
                    .cloned();
                (norm, matched)
            })
            .collect();
        if !synthetic.is_empty() {
            return synthetic;
        }
    }

    resolve_target_devices_from_discovered(cfg, discovered)
}

fn resolve_target_devices_from_discovered(
    cfg: &ResolvedConfig,
    discovered: Vec<DeviceDescriptor>,
) -> Vec<(String, Option<DeviceDescriptor>)> {
    let matched: Vec<(String, Option<DeviceDescriptor>)> = discovered
        .into_iter()
        .filter(|d| gpu_selected_by_config(cfg, d.id, &d.pci_bus_id))
        .map(|d| (d.pci_bus_id.as_str().to_string(), Some(d)))
        .collect();
    if !matched.is_empty() {
        return matched;
    }

    // Fallback when explicit PCI bus IDs were requested on a host where discovery returned none.
    if let Some(ref allowlist) = cfg.devices_pci {
        return match &cfg.devices {
            DeviceFilter::PciIds(pcis) => pcis
                .iter()
                .filter(|p| {
                    allowlist.iter().any(|raw| {
                        PciBusId::parse(raw)
                            .map(|parsed| parsed == **p)
                            .unwrap_or_else(|_| raw.eq_ignore_ascii_case(p.as_str()))
                    })
                })
                .map(|p| (p.as_str().to_string(), None))
                .collect(),
            DeviceFilter::All => allowlist
                .iter()
                .map(|raw| {
                    let norm = PciBusId::parse(raw)
                        .map(|p| p.as_str().to_string())
                        .unwrap_or_else(|_| raw.clone());
                    (norm, None)
                })
                .collect(),
            DeviceFilter::Indices(_) => Vec::new(),
        };
    }

    if let DeviceFilter::PciIds(pcis) = &cfg.devices {
        return pcis
            .iter()
            .map(|p| (p.as_str().to_string(), None))
            .collect();
    }

    Vec::new()
}

/// Runs the `--isolate-gpus` multi-worker supervisor broker loop.
pub fn run_isolated_broker(
    run_args: &RunArgs,
    initial_cfg: ResolvedConfig,
    daemon_opts: DaemonRuntimeOpts,
    cwd: &Path,
) -> i32 {
    install_signal_handlers();

    if let Err(code) = run_startup_hook_if_configured(&initial_cfg, &daemon_opts) {
        return code;
    }

    let _ = init_logging(&LogConfig {
        level: initial_cfg.log_level,
        format: initial_cfg.log_format,
        file: initial_cfg.log_file.clone(),
        append: initial_cfg.log_append,
        max_size_mb: initial_cfg.log_max_size_mb,
        max_files: initial_cfg.log_max_files,
        rotation: initial_cfg.log_rotation,
        timezone: initial_cfg.timezone,
        no_color: initial_cfg.no_color,
        force_color: false,
    });

    let _ = std::fs::create_dir_all(&initial_cfg.state_dir);
    let _ = purge_stale_reports(&initial_cfg.state_dir, effective_stale_log_secs());

    let targets = resolve_target_devices(&initial_cfg);
    if targets.is_empty() {
        eprintln!("error: no usable GPUs found for --isolate-gpus");
        return EXIT_ALL_GPUS_RETIRED;
    }

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("tominer-broker")
        .build()
    {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error: failed to create broker Tokio runtime: {err}");
            return EXIT_ERROR;
        }
    };

    rt.block_on(run_isolated_broker_async(
        run_args,
        initial_cfg,
        daemon_opts,
        cwd,
        targets,
    ))
}

async fn run_isolated_broker_async(
    run_args: &RunArgs,
    initial_cfg: ResolvedConfig,
    initial_daemon_opts: DaemonRuntimeOpts,
    cwd: &Path,
    targets: Vec<(String, Option<DeviceDescriptor>)>,
) -> i32 {
    let session_salt = NoncePartition::resolve_session_salt();
    let started_at = Instant::now();

    let mut cfg = initial_cfg;
    let mut daemon_opts = initial_daemon_opts;

    let mut slots: Vec<ManagedSlot> = targets
        .iter()
        .enumerate()
        .map(|(idx, (pci, _))| {
            let pci_bus_id = PciBusId::parse(pci)
                .unwrap_or_else(|_| PciBusId::parse("0000:00:00.0").expect("valid fallback pci"));
            ManagedSlot {
                slot_idx: idx,
                pci: pci.clone(),
                pci_bus_id,
                worker_gen: 0,
                child: None,
                #[cfg(windows)]
                _job: None,
                ipc_tx: None,
                ipc_reader_open: false,
                ipc_tasks: Vec::new(),
                fault_report_path: std::path::PathBuf::new(),
                freeze_report_path: std::path::PathBuf::new(),
                spawned_at: Instant::now(),
                fault_count: 0,
                freeze_count: 0,
                restart_epoch: 0,
                vram_quarantine_required: false,
                retired: false,
                cleanly_exited: false,
                ready: false,
                last_hashrate_hs: 0.0,
                last_sent_pause_mask: 0,
                last_ipc_fault_pci: None,
                last_ipc_freeze_pci: None,
            }
        })
        .collect();

    let mut reconfig_timestamps: Vec<Instant> = Vec::new();
    let mut spawn_seq: u32 = 0;
    let mut worker_gen_seq: u64 = 0;

    loop {
        // Build fresh RigRuntimeSnapshot + RigPauseTable for this config epoch.
        let gpu_snaps: Vec<GpuRuntimeSnapshot> = targets
            .iter()
            .enumerate()
            .map(|(idx, (pci, desc_opt))| {
                let slot = &slots[idx];
                let status = if slot.retired {
                    GpuLifecycleState::Retired
                } else {
                    GpuLifecycleState::Initializing
                };
                match desc_opt {
                    Some(d) => GpuRuntimeSnapshot {
                        id: idx as u32,
                        name: d.name.clone(),
                        vendor: d.vendor,
                        arch: d.arch_target.clone(),
                        pci_bus_id: d.pci_bus_id.clone(),
                        sensors: GpuSensors::default(),
                        hashrate: 0.0,
                        hashrate_per_watt: None,
                        accepted_shares: 0,
                        invalid_shares: 0,
                        compute_errors: 0,
                        status,
                        paused_by: Vec::new(),
                        error: None,
                        quarantined_vram_mib: 0,
                        active_lane: None,
                    },
                    None => GpuRuntimeSnapshot {
                        id: idx as u32,
                        name: format!("GPU {pci}"),
                        vendor: DeviceVendor::Amd,
                        arch: "isolated".to_string(),
                        pci_bus_id: slot.pci_bus_id.clone(),
                        sensors: GpuSensors::default(),
                        hashrate: 0.0,
                        hashrate_per_watt: None,
                        accepted_shares: 0,
                        invalid_shares: 0,
                        compute_errors: 0,
                        status,
                        paused_by: Vec::new(),
                        error: None,
                        quarantined_vram_mib: 0,
                        active_lane: None,
                    },
                }
            })
            .collect();

        let pcis: Vec<PciBusId> = slots.iter().map(|s| s.pci_bus_id.clone()).collect();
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
        let mut rig_snap =
            RigRuntimeSnapshot::new(env!("CARGO_PKG_VERSION"), initial_pool, gpu_snaps);
        rig_snap.stage = RuntimeStage::Initializing;
        let snapshot = Arc::new(ArcSwap::from_pointee(rig_snap));

        let (oc_plans, oc_specs) =
            match hwmon_wiring::resolve_gpu_oc_plans(&cfg, &snapshot.load().gpus, cwd) {
                Ok(pair) => pair,
                Err(err) => {
                    error!("{err}");
                    return EXIT_ERROR;
                }
            };

        let mut sensor_sampler = match hwmon_wiring::start_sensor_sampler(&cfg, &pcis) {
            Ok(s) => Some(s),
            Err(err) => {
                warn!("broker failed to start GPU sensor sampler: {err}");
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
                error!("{err}");
                if let Some(ref mut sampler) = sensor_sampler {
                    sampler.stop();
                }
                return EXIT_ERROR;
            }
        };
        for slot in &slots {
            if slot.retired {
                safety_loop.set_gpu_retired(&slot.pci_bus_id, true);
            }
        }

        let oc_manager = match hwmon_wiring::ActiveOcManager::initialize(
            &cfg,
            &snapshot.load().gpus,
            &oc_plans,
            oc_specs,
            daemon_opts.no_internal_nvml,
        ) {
            Ok(m) => Arc::new(Mutex::new(m)),
            Err(err) => {
                error!("{err}");
                if let Some(ref mut sampler) = sensor_sampler {
                    sampler.stop();
                }
                return EXIT_ERROR;
            }
        };

        // 1. Start the single Stratum PoolManager.
        let (challenge_tx, mut challenge_rx) = mpsc::channel::<ChallengeDispatchMsg>(16);
        let challenge_solver = Arc::new(ChannelChallengeSolver::new(challenge_tx));
        let pool_cfg = PoolManagerConfig::from_resolved(&cfg);
        let (pool_handle, pool_task) =
            match PoolManager::spawn_with_solver(pool_cfg, challenge_solver) {
                Ok(pair) => pair,
                Err(err) => {
                    error!(error = %err, "broker failed to start PoolManager");
                    return EXIT_ERROR;
                }
            };
        let mut job_rx = pool_handle.job_receiver();

        // 2. Start the single Axum HTTP telemetry & control plane (if enabled).
        let pause_notify = Arc::new(Notify::new());
        let reload_notify = Arc::new(Notify::new());
        let api_reload_flag = Arc::new(AtomicBool::new(false));
        let (api_shutdown_tx, api_shutdown_rx) = oneshot::channel::<()>();

        let api_task = if let Some(bind_addr) = cfg.api_bind.socket_addr() {
            let reconfig_count = reconfig_timestamps.len() as u32;
            let reconfig_last_ago = reconfig_timestamps.last().map(|t| t.elapsed().as_secs());

            let pool_for_switch = pool_handle.clone();
            let flag_for_reload = Arc::clone(&api_reload_flag);
            let notify_for_reload = Arc::clone(&reload_notify);
            let initial_oc_map = oc_manager
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(|oc| oc.initial_overlay_oc_map(&snapshot.load().gpus)))
                .unwrap_or_default();
            let oc_for_apply = Arc::clone(&oc_manager);
            let oc_for_reset = Arc::clone(&oc_manager);

            let inner_bridge = DefaultControlBridge::new(Arc::clone(&snapshot))
                .with_pause_table(Arc::clone(&pause_table))
                .with_seed_oc_map(initial_oc_map)
                .with_oc_callbacks(
                    move |entries| {
                        let mut guard = oc_for_apply.lock().map_err(|_| {
                            ControlError::Internal("OC manager lock poisoned".into())
                        })?;
                        match guard.as_mut() {
                            Some(oc) => oc.apply_api_oc(entries),
                            None => Ok(OcApplyResponse {
                                applied: Vec::new(),
                                skipped: entries.iter().map(|(id, _, _)| *id).collect(),
                            }),
                        }
                    },
                    move |entries| {
                        let mut guard = oc_for_reset.lock().map_err(|_| {
                            ControlError::Internal("OC manager lock poisoned".into())
                        })?;
                        match guard.as_mut() {
                            Some(oc) => oc.reset_api_oc(entries),
                            None => Ok(OcApplyResponse {
                                applied: Vec::new(),
                                skipped: entries.iter().map(|(id, _)| *id).collect(),
                            }),
                        }
                    },
                )
                .with_on_pool_switch(move |resp: PoolSwitchResponse| {
                    let _ = pool_for_switch.switch_pool(PoolSwitchCommand::Index(resp.index));
                })
                .with_on_reload_exit_73(move || {
                    flag_for_reload.store(true, Ordering::Release);
                    notify_for_reload.notify_one();
                });

            let bridge = BrokerControlBridge {
                inner: inner_bridge,
                pause_notify: Arc::clone(&pause_notify),
            };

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
                    error!(error = %err, "broker HTTP API server exited with error");
                }
            }))
        } else {
            None
        };

        // 3. Spawn isolated worker children (respecting --enable-workers-ramp-up).
        let (ipc_event_tx, mut ipc_event_rx) = mpsc::unbounded_channel::<BrokerIpcEvent>();
        let mut spawned_any = false;
        for slot in &mut slots {
            if slot.retired {
                continue;
            }
            if spawned_any && cfg.enable_workers_ramp_up {
                let ramp = Duration::from_secs(daemon_opts.ramp_up_delay_secs);
                let step = Duration::from_millis(25);
                let mut waited = Duration::ZERO;
                while waited < ramp {
                    if shutdown_requested() {
                        terminate_all_slots(&mut slots, ShutdownReason::Signal).await;
                        shutdown_control_plane(
                            &pool_handle,
                            pool_task,
                            api_shutdown_tx,
                            api_task,
                            Duration::from_secs(1),
                        )
                        .await;
                        return EXIT_OK;
                    }
                    tokio::time::sleep(step).await;
                    waited += step;
                }
            }
            spawn_seq = spawn_seq.wrapping_add(1);
            worker_gen_seq = worker_gen_seq.wrapping_add(1);
            slot.cleanly_exited = false;
            slot.ready = false;
            if let Err(err) = spawn_slot(
                slot,
                &cfg,
                spawn_seq,
                worker_gen_seq,
                &reconfig_timestamps,
                &ipc_event_tx,
            ) {
                error!(pci = %slot.pci, error = %err, "failed to spawn isolated worker");
                slot.retired = true;
                update_gpu_in_snapshot(&snapshot, slot.slot_idx, |g| {
                    g.status = GpuLifecycleState::Retired;
                    g.error = Some(format!("spawn failed: {err}"));
                });
            } else {
                spawned_any = true;
            }
        }

        let mut active_job: Option<ActiveJob> = job_rx.borrow().clone();
        let mut last_params: PearlMiningParams = active_job
            .as_ref()
            .map(|j| j.params)
            .unwrap_or_else(PearlMiningParams::default_arch);
        let mut pending_challenges: HashMap<u64, PendingChallenge> = HashMap::new();
        let mut share_attribution =
            crate::worker::ShareAttributionState::from_pool_handle(&pool_handle);
        if cfg.report_stats {
            pool_handle.set_stats_payload(build_mining_stats_payload(&snapshot.load()));
        }
        let mut tick = tokio::time::interval(Duration::from_millis(20));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut sensor_tick = tokio::time::interval(SAMPLER_POLL_INTERVAL);
        sensor_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut safety_tick = tokio::time::interval(Duration::from_secs(CONTROL_TICK_SECS));
        safety_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut oc_heartbeat_tick = tokio::time::interval(Duration::from_secs(4));
        oc_heartbeat_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut status_tick = if cfg.status_interval_secs > 0 {
            let first = Duration::from_secs(cfg.status_interval_secs.min(15));
            let period = Duration::from_secs(cfg.status_interval_secs);
            let mut t = tokio::time::interval_at(tokio::time::Instant::now() + first, period);
            t.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            Some(t)
        } else {
            None
        };
        let mut hotkeys_guard = hotkeys::spawn_tty_hotkeys(pool_handle.clone(), cfg.pools.len());
        let mut tips_engine = tips::TipsEngine::from_resolved(&cfg);

        let mut reload_requested = false;
        let mut exit_code_override: Option<i32> = None;

        'broker_epoch: loop {
            tokio::select! {
                Some(ev) = ipc_event_rx.recv() => {
                    handle_ipc_event(
                        ev,
                        &mut slots,
                        &snapshot,
                        &pause_table,
                        &pool_handle,
                        active_job.as_ref(),
                        &last_params,
                        session_salt,
                        &mut pending_challenges,
                    );
                }

                Ok(()) = job_rx.changed() => {
                    let prev_gen = active_job.as_ref().map(|j| j.job_generation);
                    let next_job = job_rx.borrow_and_update().clone();

                    if let Some(ref job) = next_job {
                        if let Some(pg) = prev_gen {
                            if job.clean_jobs {
                                broadcast_to_active_slots(
                                    &slots,
                                    SupervisorToWorker::CancelJob {
                                        superseded_generation: pg,
                                    },
                                );
                            }
                        }
                        if job.params != last_params {
                            last_params = job.params;
                            broadcast_to_active_slots(
                                &slots,
                                SupervisorToWorker::UpdateMiningParams {
                                    m: job.params.m,
                                    n: job.params.n,
                                    k: job.params.k,
                                    rank: job.params.rank,
                                    rows_pattern: job.params.rows_pattern.to_string(),
                                    cols_pattern: job.params.cols_pattern.to_string(),
                                },
                            );
                        }
                        for slot in &slots {
                            if slot.child.is_some() && !slot.retired {
                                send_assign_job_to_slot(slot, job, session_salt);
                            }
                        }
                    } else if let Some(pg) = prev_gen {
                        broadcast_to_active_slots(
                            &slots,
                            SupervisorToWorker::CancelJob {
                                superseded_generation: pg,
                            },
                        );
                    }
                    active_job = next_job;
                }

                Some((task, cancel, resp_tx)) = challenge_rx.recv() => {
                    dispatch_challenge(
                        task,
                        cancel,
                        resp_tx,
                        &slots,
                        &pause_table,
                        &mut pending_challenges,
                    );
                }

                _ = pause_notify.notified() => {
                    sync_pause_masks(&mut slots, &pause_table, &pool_handle);
                }

                _ = reload_notify.notified() => {
                    if api_reload_flag.load(Ordering::Acquire) {
                        reload_requested = true;
                        break 'broker_epoch;
                    }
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
                    sync_pause_masks(&mut slots, &pause_table, &pool_handle);
                    if cfg.report_stats {
                        pool_handle.set_stats_payload(build_mining_stats_payload(&snapshot.load()));
                    }
                    if let Some(trig) = emergency {
                        error!(
                            gpu_id = trig.gpu_id,
                            pci = %trig.pci_bus_id,
                            temp_c = trig.temperature_c,
                            threshold_c = trig.threshold_c,
                            "emergency thermal shutdown triggered in broker"
                        );
                        if let Ok(mut guard) = oc_manager.lock() {
                            if let Some(ref mut oc) = *guard {
                                oc.rollback_all();
                            }
                        }
                        exit_code_override = Some(EXIT_OK);
                        break 'broker_epoch;
                    }
                    if let Some(tip) = tips_engine.poll(started_at.elapsed().as_secs()) {
                        info!("{tip}");
                    }
                }

                _ = async {
                    match status_tick.as_mut() {
                        Some(t) => t.tick().await,
                        None => std::future::pending().await,
                    }
                } => {
                    crate::worker::log_rig_status_summary(&snapshot.load());
                }

                _ = tick.tick() => {
                    if shutdown_requested() {
                        exit_code_override = Some(EXIT_OK);
                        break 'broker_epoch;
                    }

                    if api_reload_flag.load(Ordering::Acquire) {
                        reload_requested = true;
                        break 'broker_epoch;
                    }

                    // Cancel any in-flight challenge whose CancellationToken fired.
                    cancel_aborted_challenges(&slots, &mut pending_challenges);

                    // Sync pause masks in case any external update occurred.
                    sync_pause_masks(&mut slots, &pause_table, &pool_handle);

                    // Sync PoolManager runtime snapshot, share counters, and uptime into RigRuntimeSnapshot.
                    crate::worker::sync_rig_pool_and_counters(
                        &snapshot,
                        &pool_handle,
                        started_at,
                        &mut share_attribution,
                    );

                    // Poll child exit statuses without blocking sibling GPUs.
                    let mut exited_indices = Vec::new();
                    for (idx, slot) in slots.iter_mut().enumerate() {
                        let Some(ref mut child) = slot.child else {
                            continue;
                        };
                        match child.try_wait() {
                            Ok(Some(status)) => exited_indices.push((idx, Ok(status))),
                            Ok(None) => {}
                            Err(err) => exited_indices.push((idx, Err(err))),
                        }
                    }

                    for (idx, wait_res) in exited_indices {
                        // Drain any trailing IPC frames (e.g. FaultReport/FreezeReport/VerifiedShare)
                        // emitted immediately before process exit.
                        drain_slot_ipc_before_reap(
                            idx,
                            slots[idx].worker_gen,
                            &mut ipc_event_rx,
                            &mut slots,
                            &snapshot,
                            &pause_table,
                            &pool_handle,
                            active_job.as_ref(),
                            &last_params,
                            session_salt,
                            &mut pending_challenges,
                        )
                        .await;

                        {
                            let slot = &mut slots[idx];
                            slot.child = None;
                            #[cfg(windows)]
                            {
                                slot._job = None;
                            }
                            slot.ipc_tx = None;
                            for t in slot.ipc_tasks.drain(..) {
                                t.abort();
                            }
                            slot.ready = false;
                            slot.last_hashrate_hs = 0.0;
                        }

                        // Reassign any pending challenge that was running on this exited worker.
                        requeue_slot_challenges(
                            idx,
                            &slots,
                            &pause_table,
                            &mut pending_challenges,
                        );

                        let slot = &mut slots[idx];
                        let status = match wait_res {
                            Ok(st) => st,
                            Err(err) => {
                                error!(pci = %slot.pci, error = %err, "try_wait failed; retiring GPU slot");
                                slot.retired = true;
                                update_gpu_in_snapshot(&snapshot, slot.slot_idx, |g| {
                                    g.status = GpuLifecycleState::Retired;
                                    g.hashrate = 0.0;
                                    g.error = Some(format!("wait error: {err}"));
                                });
                                continue;
                            }
                        };

                        let fault_path = slot.fault_report_path.clone();
                        let freeze_path = slot.freeze_report_path.clone();
                        let elapsed_secs = slot.spawned_at.elapsed().as_secs();
                        let classification = classify_wait_status(status);

                        match classification {
                            ExitClassification::Clean => {
                                slot.cleanly_exited = true;
                                update_gpu_in_snapshot(&snapshot, slot.slot_idx, |g| {
                                    g.hashrate = 0.0;
                                });
                            }
                            ExitClassification::CliError => {
                                exit_code_override = Some(EXIT_CLI_ERROR);
                                break 'broker_epoch;
                            }
                            ExitClassification::Error
                            | ExitClassification::AllGpusRetired
                            | ExitClassification::UnknownAbnormal(_) => {
                                slot.retired = true;
                                update_gpu_in_snapshot(&snapshot, slot.slot_idx, |g| {
                                    g.status = GpuLifecycleState::Retired;
                                    g.hashrate = 0.0;
                                    if g.error.is_none() {
                                        g.error = Some(format!("worker exited: {classification:?}"));
                                    }
                                });
                            }
                            ExitClassification::GpuFault | ExitClassification::Signal(_) => {
                                // Roll back ONLY the faulted GPU's OC so healthy sibling GPUs stay untouched.
                                if let Ok(mut guard) = oc_manager.lock() {
                                    if let Some(ref mut oc) = *guard {
                                        oc.rollback_device(&slot.pci);
                                    }
                                }
                                let _ = purge_stale_reports(
                                    &cfg.state_dir,
                                    effective_stale_log_secs(),
                                );
                                let failed_pci = read_fault_report_pci(&fault_path)
                                    .or_else(|| slot.last_ipc_fault_pci.take())
                                    .unwrap_or_else(|| slot.pci.clone());

                                if elapsed_secs >= effective_clean_run_secs() {
                                    slot.fault_count = 0;
                                    slot.freeze_count = 0;
                                }
                                slot.fault_count += 1;
                                slot.restart_epoch = slot.restart_epoch.wrapping_add(1);
                                slot.vram_quarantine_required = true;

                                if slot.fault_count > daemon_opts.max_gpu_restarts {
                                    run_reboot_hook_if_configured(&cfg, "fault", &failed_pci);
                                    slot.retired = true;
                                    update_gpu_in_snapshot(&snapshot, slot.slot_idx, |g| {
                                        g.status = GpuLifecycleState::Retired;
                                        g.hashrate = 0.0;
                                        if g.error.is_none() {
                                            g.error = Some("max GPU restarts exceeded after fault".to_string());
                                        }
                                    });
                                } else {
                                    spawn_seq = spawn_seq.wrapping_add(1);
                                    worker_gen_seq = worker_gen_seq.wrapping_add(1);
                                    update_gpu_in_snapshot(&snapshot, slot.slot_idx, |g| {
                                        g.status = GpuLifecycleState::Initializing;
                                        g.hashrate = 0.0;
                                    });
                                    if let Err(err) = spawn_slot(
                                        slot,
                                        &cfg,
                                        spawn_seq,
                                        worker_gen_seq,
                                        &reconfig_timestamps,
                                        &ipc_event_tx,
                                    ) {
                                        error!(
                                            pci = %slot.pci,
                                            error = %err,
                                            "failed to respawn isolated worker after fault"
                                        );
                                        slot.retired = true;
                                        update_gpu_in_snapshot(&snapshot, slot.slot_idx, |g| {
                                            g.status = GpuLifecycleState::Retired;
                                            g.hashrate = 0.0;
                                            g.error = Some(format!("respawn failed: {err}"));
                                        });
                                    }
                                }
                            }
                            ExitClassification::FreezeWatchdog => {
                                // Execute single-GPU OC rollback FIRST before invoking any external watchdog script,
                                // leaving healthy sibling GPUs' OC untouched.
                                if let Ok(mut guard) = oc_manager.lock() {
                                    if let Some(ref mut oc) = *guard {
                                        oc.rollback_device(&slot.pci);
                                    }
                                }
                                let _ = purge_stale_reports(
                                    &cfg.state_dir,
                                    effective_stale_log_secs(),
                                );
                                let failed_pci = read_freeze_report_pci(&freeze_path)
                                    .or_else(|| slot.last_ipc_freeze_pci.take())
                                    .unwrap_or_else(|| slot.pci.clone());
                                run_watchdog_hook_if_configured(&cfg, &failed_pci, elapsed_secs);

                                if elapsed_secs >= effective_clean_run_secs() {
                                    slot.fault_count = 0;
                                    slot.freeze_count = 0;
                                }
                                slot.freeze_count += 1;
                                slot.restart_epoch = slot.restart_epoch.wrapping_add(1);
                                slot.vram_quarantine_required = false;

                                if slot.freeze_count > daemon_opts.max_gpu_restarts {
                                    run_reboot_hook_if_configured(&cfg, "freeze", &failed_pci);
                                    slot.retired = true;
                                    update_gpu_in_snapshot(&snapshot, slot.slot_idx, |g| {
                                        g.status = GpuLifecycleState::Retired;
                                        g.hashrate = 0.0;
                                        if g.error.is_none() {
                                            g.error = Some("max GPU restarts exceeded after freeze".to_string());
                                        }
                                    });
                                } else {
                                    spawn_seq = spawn_seq.wrapping_add(1);
                                    worker_gen_seq = worker_gen_seq.wrapping_add(1);
                                    update_gpu_in_snapshot(&snapshot, slot.slot_idx, |g| {
                                        g.status = GpuLifecycleState::Initializing;
                                        g.hashrate = 0.0;
                                    });
                                    if let Err(err) = spawn_slot(
                                        slot,
                                        &cfg,
                                        spawn_seq,
                                        worker_gen_seq,
                                        &reconfig_timestamps,
                                        &ipc_event_tx,
                                    ) {
                                        error!(
                                            pci = %slot.pci,
                                            error = %err,
                                            "failed to respawn isolated worker after freeze"
                                        );
                                        slot.retired = true;
                                        update_gpu_in_snapshot(&snapshot, slot.slot_idx, |g| {
                                            g.status = GpuLifecycleState::Retired;
                                            g.hashrate = 0.0;
                                            g.error = Some(format!("respawn failed: {err}"));
                                        });
                                    }
                                }
                            }
                            ExitClassification::ConfigReload => {
                                reload_requested = true;
                            }
                        }
                    }

                    if reload_requested {
                        break 'broker_epoch;
                    }

                    let active_count = slots.iter().filter(|s| s.child.is_some()).count();
                    if active_count == 0 {
                        if slots.iter().all(|s| s.cleanly_exited) {
                            exit_code_override = Some(EXIT_OK);
                        } else {
                            snapshot.rcu(|cur| {
                                let mut next = (**cur).clone();
                                next.stage = RuntimeStage::Draining;
                                next
                            });
                            exit_code_override = Some(EXIT_ALL_GPUS_RETIRED);
                        }
                        break 'broker_epoch;
                    }
                }
            }
        }

        if let Some(ref mut guard) = hotkeys_guard {
            guard.stop();
        }
        if let Ok(mut guard) = oc_manager.lock() {
            if let Some(ref mut oc) = *guard {
                let teardown_code = if reload_requested {
                    EXIT_CONFIG_RELOAD
                } else {
                    exit_code_override.unwrap_or(EXIT_OK)
                };
                oc.rollback_for_exit(teardown_code);
            }
        }
        if let Some(ref mut sampler) = sensor_sampler {
            sampler.stop();
        }

        if let Some(code) = exit_code_override {
            let reason = match code {
                EXIT_OK => ShutdownReason::Signal,
                EXIT_ALL_GPUS_RETIRED => ShutdownReason::AllGpusRetired,
                _ => ShutdownReason::SupervisorShutdown,
            };
            terminate_all_slots(&mut slots, reason).await;
            let drain_secs = if code == EXIT_ALL_GPUS_RETIRED {
                DRAIN_ALL_RETIRED_SECS
            } else {
                1
            };
            shutdown_control_plane(
                &pool_handle,
                pool_task,
                api_shutdown_tx,
                api_task,
                Duration::from_secs(drain_secs),
            )
            .await;
            return code;
        }

        if reload_requested {
            prune_reconfig_window(&mut reconfig_timestamps);
            if (reconfig_timestamps.len() as u32) >= effective_max_reconfigs_per_hour() {
                terminate_all_slots(&mut slots, ShutdownReason::SupervisorShutdown).await;
                shutdown_control_plane(
                    &pool_handle,
                    pool_task,
                    api_shutdown_tx,
                    api_task,
                    Duration::from_secs(1),
                )
                .await;
                return EXIT_ERROR;
            }
            reconfig_timestamps.push(Instant::now());

            // Give Axum a brief moment to flush the HTTP 202 response before graceful shutdown.
            if api_reload_flag.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(25)).await;
            }

            terminate_all_slots(&mut slots, ShutdownReason::ApiConfigReload).await;
            shutdown_control_plane(
                &pool_handle,
                pool_task,
                api_shutdown_tx,
                api_task,
                Duration::from_secs(DRAIN_GPU_FAULT_SECS),
            )
            .await;

            match run_args.resolve_all(cwd) {
                Ok((new_cfg, new_opts)) => {
                    cfg = new_cfg;
                    daemon_opts = new_opts;
                }
                Err(err) => {
                    warn!(
                        error = %err,
                        "config reload after exit 73 failed; quarantining bad config.overlay.json and keeping previous config"
                    );
                    crate::supervisor::quarantine_broken_overlay(&cfg.state_dir);
                }
            }
            for slot in &mut slots {
                if !slot.retired {
                    slot.cleanly_exited = false;
                    slot.vram_quarantine_required = false;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_ipc_event(
    ev: BrokerIpcEvent,
    slots: &mut [ManagedSlot],
    snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>,
    pause_table: &Arc<RigPauseTable>,
    pool_handle: &PoolManagerHandle,
    active_job: Option<&ActiveJob>,
    last_params: &PearlMiningParams,
    session_salt: u8,
    pending_challenges: &mut HashMap<u64, PendingChallenge>,
) {
    match ev {
        BrokerIpcEvent::Eof {
            slot_idx,
            worker_gen,
        } => {
            if let Some(slot) = slots.get_mut(slot_idx) {
                if slot.worker_gen == worker_gen {
                    slot.ipc_reader_open = false;
                }
            }
        }
        BrokerIpcEvent::Message {
            slot_idx,
            worker_gen,
            body,
        } => {
            let Some(slot) = slots.get_mut(slot_idx) else {
                return;
            };
            if slot.worker_gen != worker_gen {
                return;
            }

            match body {
                WorkerToSupervisor::WorkerReady { devices, .. } => {
                    slot.ready = true;
                    let dev_desc = devices
                        .iter()
                        .find(|d| d.pci_bus_id == slot.pci_bus_id)
                        .or_else(|| devices.first())
                        .cloned();
                    let mask_bits = pause_table
                        .get_by_index(slot_idx)
                        .map(|m| m.load())
                        .unwrap_or(0);
                    let is_paused = mask_bits != 0;

                    snapshot.rcu(|cur| {
                        let mut next = (**cur).clone();
                        if let Some(g) = next.gpus.get_mut(slot_idx) {
                            if let Some(ref d) = dev_desc {
                                g.name = d.name.clone();
                                g.vendor = d.vendor;
                                g.arch = d.arch_target.clone();
                                g.active_lane = if d.active_lane.is_empty() {
                                    None
                                } else {
                                    Some(d.active_lane.clone())
                                };
                            }
                            g.error = None;
                            g.status = if is_paused {
                                GpuLifecycleState::Paused
                            } else {
                                GpuLifecycleState::Mining
                            };
                        }
                        if next.gpus.iter().any(|g| g.status.is_ready())
                            && matches!(
                                next.stage,
                                RuntimeStage::Initializing
                                    | RuntimeStage::VramCheck
                                    | RuntimeStage::GpuSelftest
                            )
                        {
                            next.stage = RuntimeStage::Mining;
                        }
                        next
                    });

                    // Send any non-default params, active pause mask, and current job immediately.
                    if *last_params != PearlMiningParams::default_arch() {
                        send_to_slot(
                            slot,
                            SupervisorToWorker::UpdateMiningParams {
                                m: last_params.m,
                                n: last_params.n,
                                k: last_params.k,
                                rank: last_params.rank,
                                rows_pattern: last_params.rows_pattern.to_string(),
                                cols_pattern: last_params.cols_pattern.to_string(),
                            },
                        );
                    }
                    if mask_bits != 0 {
                        slot.last_sent_pause_mask = mask_bits;
                        send_to_slot(
                            slot,
                            SupervisorToWorker::SetPauseMask {
                                pci_bus_id: slot.pci.clone(),
                                mask: mask_bits,
                            },
                        );
                    }
                    if let Some(job) = active_job {
                        send_assign_job_to_slot(slot, job, session_salt);
                    }
                }

                WorkerToSupervisor::TelemetryHeartbeat {
                    state,
                    hashrate_hs,
                    pow_ref_rejected_hits,
                    quarantined_vram_mib,
                    active_lane,
                    ..
                } => {
                    slot.last_hashrate_hs = hashrate_hs;
                    let mask = pause_table.get_by_index(slot_idx);
                    let is_paused = mask.is_some_and(|m| m.is_paused());
                    let paused_by = mask.map(|m| m.active_reasons()).unwrap_or_default();

                    snapshot.rcu(|cur| {
                        let mut next = (**cur).clone();
                        if let Some(g) = next.gpus.get_mut(slot_idx) {
                            g.status = if is_paused && state == GpuLifecycleState::Mining {
                                GpuLifecycleState::Paused
                            } else {
                                state
                            };
                            g.paused_by = paused_by.clone();
                            g.hashrate = hashrate_hs;
                            g.hashrate_per_watt = g
                                .sensors
                                .power_w
                                .filter(|&w| w.is_finite() && w > 0.0)
                                .map(|w| g.hashrate / w);
                            g.compute_errors = pow_ref_rejected_hits;
                            g.quarantined_vram_mib = quarantined_vram_mib;
                            g.active_lane = if active_lane.is_empty() {
                                None
                            } else {
                                Some(active_lane.clone())
                            };
                        }
                        let total_hs: f64 = next
                            .gpus
                            .iter()
                            .filter(|g| g.status != GpuLifecycleState::Retired)
                            .map(|g| g.hashrate)
                            .sum();
                        next.hashrate = total_hs;
                        next.hashrate_1m = total_hs;
                        next.hashrate_15m = total_hs;
                        next.hashrate_1h = total_hs;
                        next.hashrate_6h = total_hs;
                        next.hashrate_per_watt = next
                            .power_w
                            .filter(|&w| w.is_finite() && w > 0.0)
                            .map(|w| next.hashrate / w);
                        if next.gpus.iter().any(|g| g.status.is_ready())
                            && matches!(
                                next.stage,
                                RuntimeStage::Initializing
                                    | RuntimeStage::VramCheck
                                    | RuntimeStage::GpuSelftest
                            )
                        {
                            next.stage = RuntimeStage::Mining;
                        }
                        next
                    });
                }

                WorkerToSupervisor::VerifiedShare {
                    pci_bus_id,
                    job_generation,
                    job_id,
                    plain_proof_encoded,
                    encoding,
                    reported_hs,
                } => {
                    match decode_plain_proof(&plain_proof_encoded, encoding) {
                        Ok(plain_proof) => {
                            let parsed_pci = PciBusId::parse(&pci_bus_id)
                                .unwrap_or_else(|_| slot.pci_bus_id.clone());
                            // B3: Stamp rig-wide aggregate hashrate onto outbound shares
                            // (falling back to single-GPU hashrate only if rig total is 0).
                            let effective_hs =
                                select_rig_reported_hs(snapshot.load().hashrate, reported_hs);
                            let share = VerifiedShare {
                                pci_bus_id: parsed_pci,
                                job_id,
                                job_generation,
                                plain_proof,
                                reported_hs: effective_hs,
                            };
                            if let Err(err) = pool_handle.submit_share(share) {
                                warn!(
                                    pci = %slot.pci,
                                    error = %err,
                                    "failed to submit verified worker share to PoolManager"
                                );
                            }
                        }
                        Err(err) => {
                            warn!(
                                pci = %slot.pci,
                                error = %err,
                                "failed to decode PlainProof from worker IPC"
                            );
                        }
                    }
                }

                WorkerToSupervisor::ChallengeResponse {
                    challenge_id,
                    solution_hex,
                } => {
                    if let Some(pending) = pending_challenges.remove(&challenge_id) {
                        if let Some((nonce, hash_hex)) = parse_challenge_solution_hex(&solution_hex)
                        {
                            let _ = pending.resp_tx.send(ChallengeSolution {
                                challenge_id,
                                seed_hex: pending.task.seed_hex,
                                nonce,
                                hash_hex,
                            });
                        }
                    }
                }

                WorkerToSupervisor::GpuStateChanged { state, error, .. } => {
                    let is_paused = pause_table
                        .get_by_index(slot_idx)
                        .is_some_and(|m| m.is_paused());
                    snapshot.rcu(|cur| {
                        let mut next = (**cur).clone();
                        if let Some(g) = next.gpus.get_mut(slot_idx) {
                            g.status = if is_paused && state == GpuLifecycleState::Mining {
                                GpuLifecycleState::Paused
                            } else {
                                state
                            };
                            g.error = error.clone();
                            if matches!(
                                state,
                                GpuLifecycleState::Faulted | GpuLifecycleState::Retired
                            ) {
                                g.hashrate = 0.0;
                                g.hashrate_per_watt = None;
                            }
                        }
                        next
                    });
                }

                WorkerToSupervisor::FaultReport {
                    pci_bus_id,
                    driver_code,
                    stage,
                    detail,
                } => {
                    slot.last_ipc_fault_pci = Some(pci_bus_id);
                    snapshot.rcu(|cur| {
                        let mut next = (**cur).clone();
                        if let Some(g) = next.gpus.get_mut(slot_idx) {
                            g.status = GpuLifecycleState::Faulted;
                            g.hashrate = 0.0;
                            g.error = Some(format!("{stage} (code {driver_code}): {detail}"));
                        }
                        next
                    });
                }

                WorkerToSupervisor::FreezeReport {
                    pci_bus_id,
                    elapsed_secs,
                } => {
                    slot.last_ipc_freeze_pci = Some(pci_bus_id);
                    snapshot.rcu(|cur| {
                        let mut next = (**cur).clone();
                        if let Some(g) = next.gpus.get_mut(slot_idx) {
                            g.status = GpuLifecycleState::Faulted;
                            g.hashrate = 0.0;
                            g.error = Some(format!("freeze watchdog ({elapsed_secs}s)"));
                        }
                        next
                    });
                }

                WorkerToSupervisor::DrainComplete {
                    drained_shares,
                    dropped_shares,
                } => {
                    debug!(
                        pci = %slot.pci,
                        drained_shares,
                        dropped_shares,
                        "isolated worker drain complete"
                    );
                }

                WorkerToSupervisor::Pong { nonce } => {
                    debug!(pci = %slot.pci, nonce, "worker pong");
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn drain_slot_ipc_before_reap(
    slot_idx: usize,
    worker_gen: u64,
    ipc_event_rx: &mut mpsc::UnboundedReceiver<BrokerIpcEvent>,
    slots: &mut [ManagedSlot],
    snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>,
    pause_table: &Arc<RigPauseTable>,
    pool_handle: &PoolManagerHandle,
    active_job: Option<&ActiveJob>,
    last_params: &PearlMiningParams,
    session_salt: u8,
    pending_challenges: &mut HashMap<u64, PendingChallenge>,
) {
    let deadline = tokio::time::Instant::now() + Duration::from_millis(25);
    while slots
        .get(slot_idx)
        .is_some_and(|s| s.worker_gen == worker_gen && s.ipc_reader_open)
    {
        match tokio::time::timeout_at(deadline, ipc_event_rx.recv()).await {
            Ok(Some(ev)) => handle_ipc_event(
                ev,
                slots,
                snapshot,
                pause_table,
                pool_handle,
                active_job,
                last_params,
                session_salt,
                pending_challenges,
            ),
            _ => break,
        }
    }
}

fn dispatch_challenge(
    task: ChallengeTask,
    cancel: CancellationToken,
    resp_tx: oneshot::Sender<ChallengeSolution>,
    slots: &[ManagedSlot],
    pause_table: &RigPauseTable,
    pending_challenges: &mut HashMap<u64, PendingChallenge>,
) {
    if let Some(chosen_idx) = select_fastest_worker(slots, pause_table) {
        let challenge_id = task.challenge_id;
        send_to_slot(
            &slots[chosen_idx],
            SupervisorToWorker::ChallengeRequest {
                challenge_id,
                seed_hex: task.seed_hex.clone(),
                difficulty: task.difficulty,
            },
        );
        pending_challenges.insert(
            challenge_id,
            PendingChallenge {
                slot_idx: chosen_idx,
                task,
                cancel,
                resp_tx,
            },
        );
    } else {
        tokio::spawn(async move {
            if let Some(sol) = CpuBlake3ChallengeSolver.solve(task, cancel).await {
                let _ = resp_tx.send(sol);
            }
        });
    }
}

fn select_fastest_worker(slots: &[ManagedSlot], pause_table: &RigPauseTable) -> Option<usize> {
    slots
        .iter()
        .enumerate()
        .filter(|(idx, s)| {
            s.child.is_some()
                && !s.retired
                && s.ready
                && !pause_table
                    .get_by_index(*idx)
                    .is_some_and(|m| m.is_paused())
        })
        .max_by(|(idx_a, a), (idx_b, b)| {
            a.last_hashrate_hs
                .total_cmp(&b.last_hashrate_hs)
                .then_with(|| idx_b.cmp(idx_a))
        })
        .map(|(idx, _)| idx)
}

fn cancel_aborted_challenges(
    slots: &[ManagedSlot],
    pending_challenges: &mut HashMap<u64, PendingChallenge>,
) {
    let cancelled: Vec<(u64, usize)> = pending_challenges
        .iter()
        .filter(|(_, p)| p.cancel.is_cancelled())
        .map(|(&id, p)| (id, p.slot_idx))
        .collect();
    for (challenge_id, slot_idx) in cancelled {
        pending_challenges.remove(&challenge_id);
        if let Some(slot) = slots.get(slot_idx) {
            send_to_slot(slot, SupervisorToWorker::ChallengeCancel { challenge_id });
        }
    }
}

fn requeue_slot_challenges(
    exited_slot_idx: usize,
    slots: &[ManagedSlot],
    pause_table: &RigPauseTable,
    pending_challenges: &mut HashMap<u64, PendingChallenge>,
) {
    let orphaned_ids: Vec<u64> = pending_challenges
        .iter()
        .filter(|(_, p)| p.slot_idx == exited_slot_idx)
        .map(|(&id, _)| id)
        .collect();

    for cid in orphaned_ids {
        if let Some(pending) = pending_challenges.remove(&cid) {
            if pending.cancel.is_cancelled() {
                continue;
            }
            dispatch_challenge(
                pending.task,
                pending.cancel,
                pending.resp_tx,
                slots,
                pause_table,
                pending_challenges,
            );
        }
    }
}

fn parse_challenge_solution_hex(s: &str) -> Option<(u64, String)> {
    let trimmed = s.trim();
    if trimmed.len() == 80 {
        let nonce = u64::from_str_radix(&trimmed[..16], 16).ok()?;
        let hash_hex = trimmed[16..].to_ascii_lowercase();
        return Some((nonce, hash_hex));
    }
    None
}

fn sync_pause_masks(
    slots: &mut [ManagedSlot],
    pause_table: &RigPauseTable,
    pool_handle: &PoolManagerHandle,
) {
    for (idx, slot) in slots.iter_mut().enumerate() {
        let mask = pause_table.get_by_index(idx).map(|m| m.load()).unwrap_or(0);
        if slot.child.is_some() && !slot.retired && mask != slot.last_sent_pause_mask {
            slot.last_sent_pause_mask = mask;
            send_to_slot(
                slot,
                SupervisorToWorker::SetPauseMask {
                    pci_bus_id: slot.pci.clone(),
                    mask,
                },
            );
        }
    }
    pool_handle.set_all_gpus_paused(pause_table.all_paused());
}

fn send_to_slot(slot: &ManagedSlot, body: SupervisorToWorker) {
    if let Some(ref tx) = slot.ipc_tx {
        let _ = tx.send(body);
    }
}

fn broadcast_to_active_slots(slots: &[ManagedSlot], body: SupervisorToWorker) {
    for slot in slots {
        if slot.child.is_some() && !slot.retired {
            send_to_slot(slot, body.clone());
        }
    }
}

fn send_assign_job_to_slot(slot: &ManagedSlot, job: &ActiveJob, session_salt: u8) {
    let mut part = NoncePartition::new(
        (slot.slot_idx as u8) & 0x3F,
        (slot.restart_epoch as u8) & 0x03,
        session_salt,
    );
    let nonce_start = part.next_range(0);
    send_to_slot(
        slot,
        SupervisorToWorker::AssignJob {
            job_generation: job.job_generation,
            job_id: job.job_id.clone(),
            header_76b: job.header_76b,
            target_be: job.target_be,
            clean_jobs: job.clean_jobs,
            cert_version: job.cert_version,
            nonce_start,
            nonce_stride: 1,
        },
    );
}

fn update_gpu_in_snapshot<F>(
    snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>,
    slot_idx: usize,
    mutate: F,
) where
    F: Fn(&mut GpuRuntimeSnapshot),
{
    snapshot.rcu(|cur| {
        let mut next = (**cur).clone();
        if let Some(g) = next.gpus.get_mut(slot_idx) {
            mutate(g);
        }
        next
    });
}

fn spawn_slot(
    slot: &mut ManagedSlot,
    cfg: &ResolvedConfig,
    spawn_seq: u32,
    worker_gen: u64,
    reconfig_timestamps: &[Instant],
    ipc_event_tx: &mpsc::UnboundedSender<BrokerIpcEvent>,
) -> io::Result<()> {
    let sup_pid = std::process::id();
    let safe_pci = slot.pci.replace([':', '.'], "_");
    let fault_report_path = cfg
        .state_dir
        .join(format!("tominer-fault-{sup_pid}-{safe_pci}-{spawn_seq}.json"));
    let freeze_report_path = cfg
        .state_dir
        .join(format!("tominer-freeze-{sup_pid}-{safe_pci}-{spawn_seq}.json"));

    let mut device_faults = BTreeMap::new();
    if slot.fault_count > 0 {
        device_faults.insert(slot.pci.clone(), slot.fault_count);
    }
    let mut freeze_counts = BTreeMap::new();
    if slot.freeze_count > 0 {
        freeze_counts.insert(slot.pci.clone(), slot.freeze_count);
    }

    #[cfg(windows)]
    let (win_listener, extra_env) = {
        let listener = ipc_transport::LoopbackTokenListener::bind()?;
        let envs = vec![
            (
                ipc_transport::ENV_INTERNAL_IPC_ADDR.to_string(),
                listener.addr().to_string(),
            ),
            (
                ipc_transport::ENV_INTERNAL_IPC_TOKEN.to_string(),
                listener.token().to_string(),
            ),
        ];
        (listener, envs)
    };
    #[cfg(not(windows))]
    let extra_env: Vec<(String, String)> = Vec::new();

    let spec = WorkerSpawnSpec {
        worker_id: spawn_seq,
        assigned_pci: Some(slot.pci.clone()),
        fault_report_path: fault_report_path.clone(),
        freeze_report_path: freeze_report_path.clone(),
        device_faults,
        freeze_counts,
        prior_fault_count: slot.fault_count,
        prior_freeze_count: slot.freeze_count,
        vram_quarantine_required: slot.vram_quarantine_required,
        reconfig_count: reconfig_timestamps.len() as u32,
        reconfig_last_ago_secs: reconfig_timestamps.last().map(|t| t.elapsed().as_secs()),
        extra_env,
    };

    let spawned = spawn_worker_process(&spec)?;
    slot.worker_gen = worker_gen;
    slot.child = Some(spawned.child);
    #[cfg(windows)]
    {
        slot._job = Some(spawned._job);
    }
    slot.fault_report_path = spawned.fault_report_path;
    slot.freeze_report_path = spawned.freeze_report_path;
    slot.spawned_at = Instant::now();
    slot.last_sent_pause_mask = 0;

    #[cfg(unix)]
    {
        let async_ipc = ipc_transport::attach_unix_stream(spawned.ipc)?;
        attach_ipc_stream_to_slot(slot, worker_gen, async_ipc, ipc_event_tx);
    }

    #[cfg(windows)]
    {
        let async_listener = win_listener.into_async()?;
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<SupervisorToWorker>();
        let slot_idx = slot.slot_idx;
        let ev_tx = ipc_event_tx.clone();
        let hello_ack = SupervisorToWorker::HelloAck {
            protocol_version: tominer_core::ipc::IPC_PROTOCOL_VERSION,
            worker_id: spec.worker_id,
            assigned_pci: spec.assigned_pci.clone(),
            prior_fault_count: spec.prior_fault_count,
            prior_freeze_count: spec.prior_freeze_count,
            vram_quarantine_required: spec.vram_quarantine_required,
        };

        let task = tokio::spawn(async move {
            let Ok(mut stream) = async_listener
                .accept_authenticated_async(Duration::from_secs(10))
                .await
            else {
                let _ = ev_tx.send(BrokerIpcEvent::Eof {
                    slot_idx,
                    worker_gen,
                });
                return;
            };
            let hello_env = IpcEnvelope {
                seq: next_ipc_seq(),
                sent_at_ms: now_unix_ms(),
                body: hello_ack,
            };
            if write_frame_async(&mut stream, &hello_env, 0).await.is_err() {
                let _ = ev_tx.send(BrokerIpcEvent::Eof {
                    slot_idx,
                    worker_gen,
                });
                return;
            }
            let (read_half, write_half) = tokio::io::split(stream);
            tokio::select! {
                _ = run_ipc_reader_loop(read_half, slot_idx, worker_gen, ev_tx) => {}
                _ = run_ipc_writer_loop(write_half, cmd_rx) => {}
            }
        });

        slot.ipc_tx = Some(cmd_tx);
        slot.ipc_reader_open = true;
        slot.ipc_tasks.push(task);
    }

    info!(
        slot = slot.slot_idx,
        pci = %slot.pci,
        epoch = slot.restart_epoch,
        vram_quarantine = slot.vram_quarantine_required,
        "spawned isolated GPU worker"
    );

    Ok(())
}

#[cfg(unix)]
fn attach_ipc_stream_to_slot<S>(
    slot: &mut ManagedSlot,
    worker_gen: u64,
    stream: S,
    ipc_event_tx: &mpsc::UnboundedSender<BrokerIpcEvent>,
) where
    S: AsyncRead + AsyncWrite + Send + 'static,
{
    let (read_half, write_half) = tokio::io::split(stream);
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<SupervisorToWorker>();

    let slot_idx = slot.slot_idx;
    let ev_tx = ipc_event_tx.clone();
    let reader_task = tokio::spawn(run_ipc_reader_loop(read_half, slot_idx, worker_gen, ev_tx));
    let writer_task = tokio::spawn(run_ipc_writer_loop(write_half, cmd_rx));

    slot.ipc_tx = Some(cmd_tx);
    slot.ipc_reader_open = true;
    slot.ipc_tasks.push(reader_task);
    slot.ipc_tasks.push(writer_task);
}

async fn run_ipc_reader_loop<R>(
    mut read_half: R,
    slot_idx: usize,
    worker_gen: u64,
    ev_tx: mpsc::UnboundedSender<BrokerIpcEvent>,
) where
    R: AsyncRead + Unpin,
{
    loop {
        match read_frame_async::<_, WorkerToSupervisor>(&mut read_half).await {
            Ok((_, env)) => {
                if ev_tx
                    .send(BrokerIpcEvent::Message {
                        slot_idx,
                        worker_gen,
                        body: env.body,
                    })
                    .is_err()
                {
                    break;
                }
            }
            Err(_) => {
                let _ = ev_tx.send(BrokerIpcEvent::Eof {
                    slot_idx,
                    worker_gen,
                });
                break;
            }
        }
    }
}

async fn run_ipc_writer_loop<W>(
    mut write_half: W,
    mut cmd_rx: mpsc::UnboundedReceiver<SupervisorToWorker>,
) where
    W: AsyncWrite + Unpin,
{
    while let Some(body) = cmd_rx.recv().await {
        let flags = body.wire_flags();
        let env = IpcEnvelope {
            seq: next_ipc_seq(),
            sent_at_ms: now_unix_ms(),
            body,
        };
        if write_frame_async(&mut write_half, &env, flags)
            .await
            .is_err()
        {
            break;
        }
    }
}

async fn terminate_all_slots(slots: &mut [ManagedSlot], reason: ShutdownReason) {
    let grace = Duration::from_secs(SHUTDOWN_GRACE_SECS);
    let drain_secs = grace.as_secs().min(u16::MAX as u64) as u16;

    for slot in slots.iter() {
        if slot.child.is_some() {
            send_to_slot(
                slot,
                SupervisorToWorker::RequestShutdown {
                    reason,
                    drain_timeout_secs: drain_secs,
                },
            );
        }
    }

    let deadline = Instant::now() + grace;
    while Instant::now() < deadline {
        let mut any_alive = false;
        for slot in slots.iter_mut() {
            if let Some(ref mut child) = slot.child {
                match child.try_wait() {
                    Ok(Some(_)) | Err(_) => {
                        slot.child = None;
                    }
                    Ok(None) => {
                        any_alive = true;
                    }
                }
            }
        }
        if !any_alive {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    #[cfg(unix)]
    {
        let mut sent_term = false;
        for slot in slots.iter() {
            if let Some(ref child) = slot.child {
                let pid = child.id() as libc::pid_t;
                // SAFETY: `pid` belongs to our live unwaited child process.
                unsafe {
                    libc::kill(pid, libc::SIGTERM);
                }
                sent_term = true;
            }
        }
        if sent_term {
            let term_deadline = Instant::now() + Duration::from_secs(1);
            while Instant::now() < term_deadline {
                let mut any_alive = false;
                for slot in slots.iter_mut() {
                    if let Some(ref mut child) = slot.child {
                        match child.try_wait() {
                            Ok(Some(_)) | Err(_) => slot.child = None,
                            Ok(None) => any_alive = true,
                        }
                    }
                }
                if !any_alive {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    }

    for slot in slots.iter_mut() {
        if let Some(mut child) = slot.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(windows)]
        {
            slot._job = None;
        }
        slot.ipc_tx = None;
        slot.ipc_reader_open = false;
        for t in slot.ipc_tasks.drain(..) {
            t.abort();
        }
    }
}

async fn shutdown_control_plane(
    pool_handle: &PoolManagerHandle,
    pool_task: JoinHandle<()>,
    api_shutdown_tx: oneshot::Sender<()>,
    api_task: Option<JoinHandle<()>>,
    drain_timeout: Duration,
) {
    pool_handle.shutdown(drain_timeout);
    let _ = api_shutdown_tx.send(());
    let _ = tokio::time::timeout(drain_timeout + Duration::from_secs(1), pool_task).await;
    if let Some(t) = api_task {
        let _ = tokio::time::timeout(Duration::from_secs(2), t).await;
    }
}

async fn read_frame_async<R, T>(reader: &mut R) -> Result<(IpcFrameHeader, IpcEnvelope<T>), IpcError>
where
    R: AsyncRead + Unpin,
    T: serde::de::DeserializeOwned,
{
    let mut header_buf = [0u8; IPC_HEADER_BYTES];
    reader.read_exact(&mut header_buf).await?;
    let header = decode_frame_header(&header_buf)?;
    let mut payload = vec![0u8; header.payload_len as usize];
    reader.read_exact(&mut payload).await?;
    let envelope = decode_frame_payload(&payload)?;
    Ok((header, envelope))
}

async fn write_frame_async<W, T>(
    writer: &mut W,
    envelope: &IpcEnvelope<T>,
    flags: u16,
) -> Result<(), IpcError>
where
    W: AsyncWrite + Unpin,
    T: serde::Serialize,
{
    let frame = encode_frame(envelope, flags)?;
    writer.write_all(&frame).await?;
    writer.flush().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tominer_core::config::{resolve_config_with_ext, CliOverrides, EnvConfig, ExtendedCliOverrides};

    fn make_desc(id: u32, pci: &str) -> DeviceDescriptor {
        DeviceDescriptor {
            id,
            vendor: DeviceVendor::Amd,
            name: format!("GPU {id}"),
            pci_bus_id: PciBusId::parse(pci).expect("valid pci"),
            uuid: String::new(),
            vram_mib: 12_288,
            arch_target: "gfx1031".to_string(),
            compute_units: 40,
            backend: tominer_core::types::ComputeBackendKind::Hip,
            telemetry_available: true,
        }
    }

    #[test]
    fn broker_resolve_target_devices_honors_devices_pci_allowlist() {
        let cli = CliOverrides {
            urls: Some(vec!["stratum+tcp://127.0.0.1:3333".to_string()]),
            user: Some("prl1qtest".to_string()),
            ..Default::default()
        };
        let ext = ExtendedCliOverrides {
            devices_pci: Some(vec!["0000:09:00.0".to_string()]),
            ..Default::default()
        };
        let cfg = resolve_config_with_ext(&cli, Some(&ext), None, None, &EnvConfig::default())
            .expect("valid config");
        let discovered = vec![
            make_desc(0, "0000:01:00.0"),
            make_desc(1, "0000:09:00.0"),
        ];
        let resolved = resolve_target_devices_from_discovered(&cfg, discovered);
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].0, "0000:09:00.0");
        assert!(resolved[0].1.is_some());

        // Fallback when discovery is empty but --devices-pci was explicitly requested:
        let fallback = resolve_target_devices_from_discovered(&cfg, Vec::new());
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].0, "0000:09:00.0");
        assert!(fallback[0].1.is_none());
    }

    #[test]
    fn b3_broker_select_rig_reported_hs_prefers_aggregate_total() {
        assert_eq!(select_rig_reported_hs(185e12, 62e12), 185e12);
        assert_eq!(select_rig_reported_hs(0.0, 62e12), 62e12);
    }
}
