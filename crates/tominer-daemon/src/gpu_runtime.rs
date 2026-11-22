//! Live M1 GPU compute runtime wiring `tominer-hal` + `tominer-pearl` into `tominer-daemon`.
//!
//! Loads SHA-256-verified `.prlkb` kernel bundles, runs mandatory 3-tier startup self-tests
//! before transitioning `/readyz` to `RuntimeStage::Mining`, retires failing GPUs fail-closed
//! (`exit 70` if all GPUs retire), runs off-stream `ProofWorker` CPU `pow_ref` verification,
//! and services `pearl.challenge` requests on GPU.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use tokio::sync::{mpsc, watch};
use tominer_core::config::ResolvedConfig;
use tominer_core::exit_codes::{EXIT_ALL_GPUS_RETIRED, EXIT_GPU_FAULT};
use tominer_core::pause_mask::RigPauseTable;
use tominer_core::protocol::{ActiveJob, MatrixMerkleProof};
use tominer_core::types::{GpuLifecycleState, RigRuntimeSnapshot, RuntimeStage};
use tominer_hal::hip::HipBackend;
use tominer_hal::{
    ComputeBackend, GpuDevice, GpuIdentity, StreamPriority, VerifiedBundle,
};
use tominer_pearl::{
    compute_header_hash, launch_gemm_slice_and_collect_hits, prepare_gpu_job,
    ramp_up_delay_for_gpu, run_startup_selftest, tiles_per_nonce, AbortFanout, CandidateHit,
    CandidateSender, FleetHealthTracker, FrozenNonceFrame, GpuChallengeRunner, GpuHashrateMeter,
    NoncePartition, ProofWorker, ProofWorkerConfig, ProofWorkerEvent, SelfTestFaultInjection,
    MERKLE_CHUNK_BYTES,
};
use tominer_stratum::{ChallengeDispatchMsg, PoolManagerHandle};
use tracing::{debug, error, info, warn};

/// Environment variable pointing to a SHA-256-verified `.prlkb` kernel bundle.
pub const ENV_KERNEL_BUNDLE: &str = "TOMINER_KERNEL_BUNDLE";

/// Running GPU compute engine owned by the worker process.
pub struct GpuComputeRuntime {
    shutdown: Arc<AtomicBool>,
    abort_fanout: Arc<AbortFanout>,
    threads: Vec<JoinHandle<()>>,
    proof_worker: Option<ProofWorker>,
}

impl GpuComputeRuntime {
    /// Stops all GPU mining threads cooperatively and drains the off-stream `ProofWorker`.
    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::Release);
        self.abort_fanout.signal_all();
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
        if let Some(pw) = self.proof_worker.take() {
            pw.shutdown();
        }
    }
}

/// Resolves the `.prlkb` kernel bundle path from CLI `--kernel-bundle`, `TOMINER_KERNEL_BUNDLE`,
/// or well-known default locations (`target/prlkb/tominer-hip.prlkb`, `<exe_dir>/tominer-hip.prlkb`).
pub fn resolve_kernel_bundle_path(cli_path: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = cli_path {
        return Some(p.to_path_buf());
    }
    if let Ok(env_p) = std::env::var(ENV_KERNEL_BUNDLE) {
        if !env_p.trim().is_empty() {
            return Some(PathBuf::from(env_p));
        }
    }
    let workspace_default = PathBuf::from("target/prlkb/tominer-hip.prlkb");
    if workspace_default.is_file() {
        return Some(workspace_default);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("tominer-hip.prlkb");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    None
}

/// Starts the live M1 GPU compute runtime if a verified `.prlkb` bundle and AMD HIP GPUs are
/// available. Returns `Ok(None)` when running in a headless/no-GPU environment without a bundle.
#[allow(clippy::too_many_arguments)]
pub fn start_gpu_runtime<F>(
    cfg: &ResolvedConfig,
    cli_bundle: Option<&Path>,
    assigned_pci: Option<&str>,
    ramp_up_delay_secs: u64,
    snapshot: Arc<ArcSwap<RigRuntimeSnapshot>>,
    pause_table: Arc<RigPauseTable>,
    pool_handle: PoolManagerHandle,
    challenge_rx: mpsc::Receiver<ChallengeDispatchMsg>,
    trigger_exit: F,
) -> Option<GpuComputeRuntime>
where
    F: Fn(i32) + Send + Sync + Clone + 'static,
{
    if cfg.disable_gpu_amd {
        debug!("AMD GPUs disabled by config; skipping HIP compute runtime");
        return None;
    }

    let Some(bundle_path) = resolve_kernel_bundle_path(cli_bundle) else {
        debug!("no .prlkb kernel bundle found; worker running in control-plane mode");
        return None;
    };

    let bundle = match VerifiedBundle::from_file(&bundle_path) {
        Ok(b) => Arc::new(b),
        Err(err) => {
            error!(path = %bundle_path.display(), error = %err, "failed to verify .prlkb kernel bundle");
            trigger_exit(EXIT_ALL_GPUS_RETIRED);
            return None;
        }
    };

    let backend = match HipBackend::load() {
        Ok(b) => Arc::new(b),
        Err(err) => {
            debug!(error = %err, "HIP runtime unavailable; skipping GPU compute engine");
            return None;
        }
    };

    let mut identities: Vec<GpuIdentity> = match backend.enumerate_devices() {
        Ok(devs) => devs,
        Err(err) => {
            warn!(error = %err, "HIP device enumeration failed");
            return None;
        }
    };

    identities.sort_by_key(|g| g.pci_bdf);
    if let Some(pci) = assigned_pci {
        identities.retain(|g| g.pci_bdf.to_string() == pci);
    }
    if identities.is_empty() {
        debug!("no matching HIP GPUs assigned to this worker");
        return None;
    }

    // Update stage to GpuSelftest before running mandatory startup self-tests.
    update_rig_stage(&snapshot, RuntimeStage::GpuSelftest);

    let current_job_gen = Arc::new(AtomicU64::new(0));
    let pool_for_proof = pool_handle.clone();
    let snap_for_proof = Arc::clone(&snapshot);
    let trigger_for_proof = trigger_exit.clone();

    let proof_worker = match ProofWorker::spawn(
        ProofWorkerConfig {
            gpu_count: identities.len(),
            send_stales: cfg.send_stales,
            ..ProofWorkerConfig::default()
        },
        Arc::clone(&current_job_gen),
        move |ev| match ev {
            ProofWorkerEvent::Verified(share) => {
                if let Err(err) = pool_for_proof.submit_share(*share) {
                    warn!(error = %err, "failed to enqueue verified share to PoolManager");
                }
            }
            ProofWorkerEvent::StaleDropped { .. } => {}
            ProofWorkerEvent::ComputeError { gpu_index, .. } => {
                let mut next = (**snap_for_proof.load()).clone();
                if let Some(g) = next.gpus.get_mut(gpu_index as usize) {
                    g.compute_errors = g.compute_errors.saturating_add(1);
                }
                snap_for_proof.store(Arc::new(next));
            }
            ProofWorkerEvent::FaultEscalation { gpu_index, .. } => {
                error!(gpu = gpu_index, "consecutive CPU pow_ref errors exceeded threshold; exiting 72");
                trigger_for_proof(EXIT_GPU_FAULT);
            }
        },
    ) {
        Ok(pw) => pw,
        Err(err) => {
            error!(error = %err, "failed to spawn ProofWorker");
            trigger_exit(EXIT_GPU_FAULT);
            return None;
        }
    };

    let proof_tx = proof_worker.sender().expect("fresh ProofWorker sender");
    let abort_fanout = Arc::new(AbortFanout::new());
    let shutdown = Arc::new(AtomicBool::new(false));
    let session_salt = NoncePartition::resolve_session_salt();
    let shared_challenge_rx = Arc::new(Mutex::new(challenge_rx));

    let pci_list: Vec<String> = identities.iter().map(|g| g.pci_bdf.to_string()).collect();
    let fleet = Arc::new(Mutex::new(FleetHealthTracker::new(pci_list)));

    let mut threads = Vec::with_capacity(identities.len());

    for (gpu_idx, id) in identities.into_iter().enumerate() {
        let backend = Arc::clone(&backend);
        let bundle = Arc::clone(&bundle);
        let snapshot = Arc::clone(&snapshot);
        let pause_table = Arc::clone(&pause_table);
        let abort_fanout = Arc::clone(&abort_fanout);
        let shutdown = Arc::clone(&shutdown);
        let fleet = Arc::clone(&fleet);
        let proof_tx = proof_tx.clone();
        let job_rx = pool_handle.job_receiver();
        let current_job_gen = Arc::clone(&current_job_gen);
        let challenge_rx = Arc::clone(&shared_challenge_rx);
        let trigger_exit = trigger_exit.clone();
        let ramp_delay = ramp_up_delay_for_gpu(
            cfg.enable_workers_ramp_up,
            gpu_idx,
            ramp_up_delay_secs,
        );

        let handle = thread::Builder::new()
            .name(format!("tominer-gpu-{gpu_idx}"))
            .spawn(move || {
                if !ramp_delay.is_zero() {
                    thread::sleep(ramp_delay);
                }
                run_single_gpu_loop(
                    gpu_idx as u32,
                    id,
                    backend,
                    bundle,
                    session_salt,
                    snapshot,
                    pause_table,
                    abort_fanout,
                    shutdown,
                    fleet,
                    proof_tx,
                    job_rx,
                    current_job_gen,
                    challenge_rx,
                    trigger_exit,
                );
            });

        match handle {
            Ok(h) => threads.push(h),
            Err(err) => error!(gpu = gpu_idx, error = %err, "failed to spawn GPU worker thread"),
        }
    }

    Some(GpuComputeRuntime {
        shutdown,
        abort_fanout,
        threads,
        proof_worker: Some(proof_worker),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_single_gpu_loop<F>(
    gpu_idx: u32,
    identity: GpuIdentity,
    backend: Arc<HipBackend>,
    bundle: Arc<VerifiedBundle>,
    session_salt: u8,
    snapshot: Arc<ArcSwap<RigRuntimeSnapshot>>,
    pause_table: Arc<RigPauseTable>,
    abort_fanout: Arc<AbortFanout>,
    shutdown: Arc<AtomicBool>,
    fleet: Arc<Mutex<FleetHealthTracker>>,
    proof_tx: CandidateSender,
    mut job_rx: watch::Receiver<Option<ActiveJob>>,
    current_job_gen: Arc<AtomicU64>,
    challenge_rx: Arc<Mutex<mpsc::Receiver<ChallengeDispatchMsg>>>,
    trigger_exit: F,
) where
    F: Fn(i32) + Send + Sync + 'static,
{
    let pci_bus_id = identity.pci_bdf.to_pci_bus_id();
    let retire_self = |reason: &str| {
        update_gpu_snapshot(&snapshot, gpu_idx, |g| {
            g.status = GpuLifecycleState::Retired;
            g.error = Some(reason.to_string());
            g.hashrate = 0.0;
        });
        let terminal = fleet
            .lock()
            .ok()
            .and_then(|mut f| f.retire_gpu(gpu_idx as usize, reason));
        if let Some(code) = terminal {
            error!("all GPUs retired; triggering terminal exit {code}");
            trigger_exit(code);
        }
    };

    let dev: Box<dyn GpuDevice> = match backend.open_device(&identity) {
        Ok(d) => d,
        Err(err) => {
            retire_self(&format!("open_device failed: {err}"));
            return;
        }
    };

    let active_stream = match dev.create_stream(StreamPriority::High) {
        Ok(s) => s,
        Err(err) => {
            retire_self(&format!("create_stream(High) failed: {err}"));
            return;
        }
    };
    let shadow_stream = match dev.create_stream(StreamPriority::Low) {
        Ok(s) => s,
        Err(err) => {
            let _ = dev.destroy_stream(active_stream);
            retire_self(&format!("create_stream(Low) failed: {err}"));
            return;
        }
    };

    let clock = dev.probe_loaded_clocks(active_stream).unwrap_or_default();
    let lane = match dev.load_lane(&bundle, clock, None) {
        Ok(l) => l,
        Err(err) => {
            let _ = dev.destroy_stream(shadow_stream);
            let _ = dev.destroy_stream(active_stream);
            retire_self(&format!("load_lane failed: {err}"));
            return;
        }
    };

    update_gpu_snapshot(&snapshot, gpu_idx, |g| {
        g.status = GpuLifecycleState::SelfTesting;
        g.active_lane = Some(lane.artifact_id().to_string());
    });

    match run_startup_selftest(
        dev.as_ref(),
        lane.as_ref(),
        shadow_stream,
        active_stream,
        SelfTestFaultInjection::None,
    ) {
        Ok(report) => {
            info!(
                gpu = gpu_idx,
                pci = %identity.pci_bdf,
                lane = %report.artifact_id,
                "GPU passed mandatory 3-tier startup self-test"
            );
        }
        Err(err) => {
            let _ = dev.destroy_stream(shadow_stream);
            let _ = dev.destroy_stream(active_stream);
            retire_self(&format!("startup self-test failed: {err}"));
            return;
        }
    }

    if let Ok(mut f) = fleet.lock() {
        f.mark_active(gpu_idx as usize);
    }
    update_gpu_snapshot(&snapshot, gpu_idx, |g| {
        g.status = GpuLifecycleState::Mining;
        g.error = None;
    });
    update_rig_stage(&snapshot, RuntimeStage::Mining);

    // Coherent cancel_epoch slot registered in AbortFanout
    let cancel_pinned = match dev.alloc_pinned_mapped(64) {
        Ok(p) => p,
        Err(err) => {
            let _ = dev.destroy_stream(shadow_stream);
            let _ = dev.destroy_stream(active_stream);
            retire_self(&format!("alloc_pinned_mapped(cancel_epoch) failed: {err}"));
            return;
        }
    };
    // SAFETY: `cancel_pinned.host_ptr` is a valid 64-byte coherent mapped host buffer.
    let cancel_atomic = unsafe { &*(cancel_pinned.host_ptr as *const AtomicU32) };
    cancel_atomic.store(0, Ordering::Release);
    // SAFETY: Pointer remains live until `unregister_gpu` is called before `free_pinned_mapped`.
    unsafe {
        abort_fanout.register_pinned_ptr(gpu_idx, cancel_pinned.host_ptr as *const AtomicU32);
    }

    let challenge_runner = GpuChallengeRunner::new();
    let mut meter = GpuHashrateMeter::new();
    let mut nonce_part = NoncePartition::new(gpu_idx as u8, 0, session_salt);
    let mut active_job: Option<Arc<ActiveJob>> = None;
    let mut active_gpu_job: Option<tominer_pearl::PreparedGpuJob> = None;
    let mut active_frame: Option<Arc<FrozenNonceFrame>> = None;
    let mut active_zero_cache: Option<Arc<tominer_pearl::ZeroCvCache>> = None;
    let mut next_row_start: u32 = 0;

    while !shutdown.load(Ordering::Acquire) {
        // 1. Service any pending `pearl.challenge` task with priority preemption.
        if let Ok(mut rx) = challenge_rx.try_lock() {
            if let Ok((task, cancel, resp_tx)) = rx.try_recv() {
                match challenge_runner.solve_on_gpu(
                    dev.as_ref(),
                    lane.challenge_module(),
                    active_stream,
                    &task,
                    &cancel,
                ) {
                    Ok(Some(sol)) => {
                        let _ = resp_tx.send(sol);
                    }
                    Ok(None) => {}
                    Err(err) => warn!(gpu = gpu_idx, error = %err, "GPU challenge solve error"),
                }
            }
        }

        // 2. Respect ORed pause mask (thermal | schedule | api).
        let paused = pause_table
            .get_by_pci(&pci_bus_id)
            .map(|m| m.is_paused())
            .unwrap_or(false);
        meter.set_paused(paused);
        if paused {
            update_gpu_snapshot(&snapshot, gpu_idx, |g| {
                g.status = GpuLifecycleState::Paused;
                g.hashrate = 0.0;
            });
            thread::sleep(Duration::from_millis(50));
            continue;
        }

        // 3. Check for new or updated job from Stratum PoolManager.
        if job_rx.has_changed().unwrap_or(false) || active_job.is_none() {
            let latest = job_rx.borrow_and_update().clone();
            match latest {
                Some(job) => {
                    let is_new = active_job
                        .as_ref()
                        .map(|j| j.job_generation != job.job_generation)
                        .unwrap_or(true);
                    if is_new {
                        if let Some(old) = active_gpu_job.take() {
                            old.free_all(dev.as_ref());
                        }
                        current_job_gen.store(job.job_generation, Ordering::Release);
                        match prepare_gpu_job(
                            dev.as_ref(),
                            lane.jobprep_module(),
                            shadow_stream,
                            &job.header_76b,
                            job.params,
                        ) {
                            Ok(prep) => {
                                let frame = Arc::new(FrozenNonceFrame {
                                    job_generation: job.job_generation,
                                    job_id: job.job_id.clone(),
                                    header_hash: compute_header_hash(&job.header_76b),
                                    params: job.params,
                                    root_a: prep.root_a,
                                    root_b: prep.root_b,
                                });
                                active_zero_cache = Some(Arc::new(prep.zero_cv_cache.clone()));
                                active_frame = Some(frame);
                                active_gpu_job = Some(prep);
                                active_job = Some(Arc::new(job));
                                nonce_part.reset_for_new_job();
                                next_row_start = 0;
                            }
                            Err(err) => {
                                error!(
                                    gpu = gpu_idx,
                                    error = %err,
                                    "GPU jobprep failed (zero host fallback); retiring GPU"
                                );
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
                    thread::sleep(Duration::from_millis(50));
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
            thread::sleep(Duration::from_millis(25));
            continue;
        };

        // 4. Launch a bounded micro-slice on `active_stream`.
        let p = job.params;
        let slice_rows = (p.rows_pattern * 8).min(p.m - next_row_start);
        let nonce_count = 32u32;
        let nonce_base = nonce_part.next_range(nonce_count as u64);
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
                let slice_tiles = ((slice_rows / p.rows_pattern) as u64)
                    * ((p.n / p.cols_pattern) as u64);
                let _ = meter.record_slice(slice_tiles, nonce_count as u64, elapsed);
                let snap = meter.snapshot();
                update_gpu_snapshot(&snapshot, gpu_idx, |g| {
                    g.status = GpuLifecycleState::Mining;
                    g.hashrate = snap.hashrate_1m_hs.max(snap.hashrate_instant_hs);
                });

                for rec in hits {
                    let a_leaf =
                        ((rec.tile_row as u64) * (p.k as u64)) / (MERKLE_CHUNK_BYTES as u64);
                    let b_leaf =
                        ((rec.tile_col as u64) * (p.k as u64)) / (MERKLE_CHUNK_BYTES as u64);
                    if let (Ok(a_proof), Ok(b_proof)) = (
                        gpu_job.open_a_merkle_proof(dev.as_ref(), a_leaf),
                        gpu_job.open_b_merkle_proof(dev.as_ref(), b_leaf),
                    ) {
                        let cand = CandidateHit {
                            gpu_index: gpu_idx,
                            pci_bus_id: pci_bus_id.clone(),
                            job: Arc::clone(job),
                            frame: Arc::clone(frame),
                            zero_cv_cache: Arc::clone(zero_cache),
                            hit_record: rec,
                            matrix_proof: MatrixMerkleProof { a_proof, b_proof },
                            raw_tail: Vec::new(),
                            reported_hs: snap.hashrate_1m_hs.max(snap.hashrate_instant_hs),
                        };
                        let _ = proof_tx.try_send(cand);
                    }
                }

                next_row_start += slice_rows;
                if next_row_start >= p.m {
                    next_row_start = 0;
                }
                let _ = tiles_per_nonce(&p);
            }
            Err(err) => {
                error!(gpu = gpu_idx, error = %err, "GPU slice launch failed; triggering exit 72");
                trigger_exit(EXIT_GPU_FAULT);
                break;
            }
        }
    }

    abort_fanout.unregister_gpu(gpu_idx);
    if let Some(old) = active_gpu_job.take() {
        old.free_all(dev.as_ref());
    }
    let _ = dev.free_pinned_mapped(cancel_pinned);
    let _ = dev.destroy_stream(shadow_stream);
    let _ = dev.destroy_stream(active_stream);
}

fn update_rig_stage(snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>, stage: RuntimeStage) {
    let mut next = (**snapshot.load()).clone();
    next.stage = stage;
    snapshot.store(Arc::new(next));
}

fn update_gpu_snapshot<F>(snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>, gpu_idx: u32, f: F)
where
    F: FnOnce(&mut tominer_core::types::GpuRuntimeSnapshot),
{
    let mut next = (**snapshot.load()).clone();
    if let Some(g) = next.gpus.get_mut(gpu_idx as usize) {
        f(g);
    }
    snapshot.store(Arc::new(next));
}
