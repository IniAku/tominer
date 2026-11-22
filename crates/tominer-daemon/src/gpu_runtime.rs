//! Live multi-vendor M1/M4 GPU compute runtime wiring `tominer-hal` + `tominer-pearl` into `tominer-daemon`.
//!
//! Loads SHA-256-verified `.prlkb` kernel bundles (NVIDIA CUDA and/or AMD HIP), runs mandatory
//! 3-tier startup self-tests before transitioning `/readyz` to `RuntimeStage::Mining`, retires
//! failing GPUs fail-closed (`exit 70` if all GPUs retire), runs off-stream `ProofWorker` CPU
//! `pow_ref` verification, and services `pearl.challenge` requests on GPU.

use std::collections::VecDeque;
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
use tominer_core::protocol::{ActiveJob, MatrixMerkleProof, PearlMiningParams};
use tominer_core::types::{GpuLifecycleState, PciBusId, RigRuntimeSnapshot, RuntimeStage};
use tominer_hal::cuda::CudaBackend;
use tominer_hal::hip::HipBackend;
use tominer_hal::{
    ComputeBackend, ExecutionGraph, GpuDevice, GpuIdentity, GraphBuildSpec, JobDeviceBindings,
    PearlGeometry, SliceLaunchArgs, StreamPriority, TileDispatchConfig, Vendor, VerifiedBundle,
};
use tominer_pearl::{
    compute_header_hash, prepare_gpu_job, ramp_up_delay_for_gpu, run_startup_selftest, AbortFanout,
    CandidateHit, CandidateSender, FleetHealthTracker, FrozenNonceFrame, GpuChallengeRunner,
    GpuHashrateMeter, NoncePartition, ProofWorker, ProofWorkerConfig, ProofWorkerEvent,
    SelfTestFaultInjection, SliceExecutor, MERKLE_CHUNK_BYTES,
};
use tominer_stratum::{ChallengeDispatchMsg, PoolManagerHandle};
use tracing::{debug, error, info, warn};

/// Environment variable pointing to a SHA-256-verified `.prlkb` kernel bundle.
pub const ENV_KERNEL_BUNDLE: &str = "TOMINER_KERNEL_BUNDLE";

/// Target tile-nonce evaluations per micro-slice (~1M), amortizing `A * B_T` GEMM work
/// while preserving sub-100 ms cancellation responsiveness across compact and full matrices.
const TARGET_TILE_NONCES_PER_SLICE: u64 = 1_048_576;
const MIN_NONCES_PER_SLICE: u32 = 1;
const MAX_NONCES_PER_SLICE: u32 = 128;
const MAX_SUBMITTED_SHARE_QUEUE: usize = 2048;

/// Computes aligned `slice_rows` from `tile_cfg.slice_rows` (multiple of `params.rows_pattern`,
/// `>= params.rows_pattern`, capped at `params.m - next_row_start`) and scales `nonce_count`
/// cleanly for both compact smoke geometries (`256x512x256`) and full `16384x65536x8192` matrices.
pub(crate) fn compute_slice_dispatch(
    params: &PearlMiningParams,
    tile_cfg: &TileDispatchConfig,
    next_row_start: u32,
) -> (u32, u32) {
    let remaining = params.m.saturating_sub(next_row_start);
    let h = params.rows_pattern.max(1);
    let w = params.cols_pattern.max(1);

    let raw_rows = tile_cfg.slice_rows.min(remaining);
    let aligned_rows = (raw_rows / h) * h;
    let slice_rows = if remaining >= h {
        aligned_rows.max(h).min(remaining)
    } else {
        remaining
    };

    let tile_rows = (slice_rows / h).max(1) as u64;
    let tile_cols = (params.n / w).max(1) as u64;
    let slice_tiles = tile_rows.saturating_mul(tile_cols).max(1);
    let nonce_count = (TARGET_TILE_NONCES_PER_SLICE / slice_tiles)
        .clamp(MIN_NONCES_PER_SLICE as u64, MAX_NONCES_PER_SLICE as u64) as u32;

    (slice_rows, nonce_count)
}

/// Paired GPU device identity, vendor HAL backend, and verified kernel bundle.
pub struct GpuComputeTarget {
    pub identity: GpuIdentity,
    pub backend: Arc<dyn ComputeBackend>,
    pub bundle: Arc<VerifiedBundle>,
}

/// Running GPU compute engine owned by the worker process.
pub struct GpuComputeRuntime {
    shutdown: Arc<AtomicBool>,
    abort_fanout: Arc<AbortFanout>,
    threads: Vec<JoinHandle<()>>,
    proof_worker: Option<ProofWorker>,
    submitted_shares: Arc<Mutex<VecDeque<PciBusId>>>,
}

impl GpuComputeRuntime {
    /// Returns the FIFO queue of GPU PCI IDs for shares enqueued to `PoolManager` for
    /// per-GPU accepted/rejected share attribution.
    pub fn submitted_share_queue(&self) -> Arc<Mutex<VecDeque<PciBusId>>> {
        Arc::clone(&self.submitted_shares)
    }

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
/// or vendor-specific workspace / executable-adjacent bundle locations.
pub fn resolve_vendor_bundle_path(cli_path: Option<&Path>, vendor: Vendor) -> Option<PathBuf> {
    if let Some(p) = cli_path {
        return Some(p.to_path_buf());
    }
    if let Ok(env_p) = std::env::var(ENV_KERNEL_BUNDLE) {
        if !env_p.trim().is_empty() {
            return Some(PathBuf::from(env_p));
        }
    }

    let vendor_filename = match vendor {
        Vendor::Nvidia => "tominer-cuda.prlkb",
        Vendor::Amd => "tominer-hip.prlkb",
    };

    let candidates = [
        PathBuf::from("target/prlkb").join(vendor_filename),
        PathBuf::from(vendor_filename),
        PathBuf::from("target/prlkb/tominer-kernels.prlkb"),
    ];
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in [vendor_filename, "tominer-kernels.prlkb"] {
                let sibling = dir.join(name);
                if sibling.is_file() {
                    return Some(sibling);
                }
            }
        }
    }
    None
}

/// Discovers enabled NVIDIA CUDA and AMD HIP GPUs paired with their SHA-256-verified `.prlkb`
/// bundles, sorted strictly by ascending PCI bus ID (`pci_bdf`).
///
/// Fails closed (`Err(EXIT_ALL_GPUS_RETIRED)`) if a discovered `.prlkb` bundle fails integrity
/// verification. Returns `Ok(Vec::new())` in headless/no-GPU environments when no GPUs or
/// matching bundles are present.
pub fn discover_compute_targets(
    disable_amd: bool,
    disable_nvidia: bool,
    cli_bundle: Option<&Path>,
    assigned_pci: Option<&str>,
) -> Result<Vec<GpuComputeTarget>, (i32, String)> {
    let explicit_override = cli_bundle.map(Path::to_path_buf).or_else(|| {
        std::env::var(ENV_KERNEL_BUNDLE)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });

    let explicit_bundle: Option<Arc<VerifiedBundle>> = if let Some(ref path) = explicit_override {
        match VerifiedBundle::from_file(path) {
            Ok(b) => Some(Arc::new(b)),
            Err(err) => {
                error!(path = %path.display(), error = %err, "failed to verify .prlkb kernel bundle");
                return Err((EXIT_ALL_GPUS_RETIRED, format!("{}: {err}", path.display())));
            }
        }
    } else {
        None
    };

    let mut targets: Vec<GpuComputeTarget> = Vec::new();

    if !disable_nvidia {
        collect_vendor_targets(
            Vendor::Nvidia,
            || CudaBackend::load().map(|b| Arc::new(b) as Arc<dyn ComputeBackend>),
            explicit_bundle.as_ref(),
            assigned_pci,
            &mut targets,
        )?;
    }

    if !disable_amd {
        collect_vendor_targets(
            Vendor::Amd,
            || HipBackend::load().map(|b| Arc::new(b) as Arc<dyn ComputeBackend>),
            explicit_bundle.as_ref(),
            assigned_pci,
            &mut targets,
        )?;
    }

    targets.sort_by_key(|t| t.identity.pci_bdf);
    Ok(targets)
}

fn collect_vendor_targets<F>(
    vendor: Vendor,
    loader: F,
    explicit_bundle: Option<&Arc<VerifiedBundle>>,
    assigned_pci: Option<&str>,
    out: &mut Vec<GpuComputeTarget>,
) -> Result<(), (i32, String)>
where
    F: FnOnce() -> Result<Arc<dyn ComputeBackend>, tominer_hal::HalError>,
{
    let backend = match loader() {
        Ok(b) => b,
        Err(err) => {
            debug!(vendor = %vendor, error = %err, "compute backend unavailable");
            return Ok(());
        }
    };

    let mut devs = match backend.enumerate_devices() {
        Ok(d) => d,
        Err(err) => {
            warn!(vendor = %vendor, error = %err, "GPU device enumeration failed");
            return Ok(());
        }
    };

    if let Some(pci) = assigned_pci {
        devs.retain(|g| g.pci_bdf.to_string() == pci);
    }
    if devs.is_empty() {
        return Ok(());
    }

    let bundle_opt: Option<Arc<VerifiedBundle>> = if let Some(b) = explicit_bundle {
        if b.entries().iter().any(|e| e.vendor == vendor) {
            Some(Arc::clone(b))
        } else if let Some(path) = resolve_vendor_bundle_path(None, vendor) {
            Some(load_verified_bundle(&path)?)
        } else {
            None
        }
    } else if let Some(path) = resolve_vendor_bundle_path(None, vendor) {
        Some(load_verified_bundle(&path)?)
    } else {
        None
    };

    let Some(bundle) = bundle_opt else {
        debug!(vendor = %vendor, "no .prlkb kernel bundle found for detected GPUs");
        return Ok(());
    };

    for identity in devs {
        out.push(GpuComputeTarget {
            identity,
            backend: Arc::clone(&backend),
            bundle: Arc::clone(&bundle),
        });
    }

    Ok(())
}

fn load_verified_bundle(path: &Path) -> Result<Arc<VerifiedBundle>, (i32, String)> {
    match VerifiedBundle::from_file(path) {
        Ok(b) => Ok(Arc::new(b)),
        Err(err) => {
            error!(path = %path.display(), error = %err, "failed to verify .prlkb kernel bundle");
            Err((EXIT_ALL_GPUS_RETIRED, format!("{}: {err}", path.display())))
        }
    }
}

/// Starts the live multi-vendor GPU compute runtime if verified `.prlkb` bundles and GPUs are
/// available. Returns `None` when running in a headless/no-GPU environment without matching bundles.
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
    let targets = match discover_compute_targets(
        cfg.disable_gpu_amd,
        cfg.disable_gpu_nvidia,
        cli_bundle,
        assigned_pci,
    ) {
        Ok(t) => t,
        Err((exit_code, _detail)) => {
            trigger_exit(exit_code);
            return None;
        }
    };

    if targets.is_empty() {
        debug!("no matching GPUs + verified .prlkb bundles available; running control-plane mode");
        return None;
    }

    // Update stage to GpuSelftest before running mandatory startup self-tests.
    update_rig_stage(&snapshot, RuntimeStage::GpuSelftest);

    let current_job_gen = Arc::new(AtomicU64::new(0));
    let submitted_shares: Arc<Mutex<VecDeque<PciBusId>>> = Arc::new(Mutex::new(VecDeque::new()));
    let pool_for_proof = pool_handle.clone();
    let submitted_for_proof = Arc::clone(&submitted_shares);
    let snap_for_proof = Arc::clone(&snapshot);
    let trigger_for_proof = trigger_exit.clone();

    let proof_worker = match ProofWorker::spawn(
        ProofWorkerConfig {
            gpu_count: targets.len(),
            send_stales: cfg.send_stales,
            ..ProofWorkerConfig::default()
        },
        Arc::clone(&current_job_gen),
        move |ev| match ev {
            ProofWorkerEvent::Verified(share) => {
                let pci = share.pci_bus_id.clone();
                if let Err(err) = pool_for_proof.submit_share(*share) {
                    warn!(error = %err, "failed to enqueue verified share to PoolManager");
                } else if let Ok(mut q) = submitted_for_proof.lock() {
                    if q.len() >= MAX_SUBMITTED_SHARE_QUEUE {
                        q.pop_front();
                    }
                    q.push_back(pci);
                }
            }
            ProofWorkerEvent::StaleDropped { .. } => {}
            ProofWorkerEvent::ComputeError {
                gpu_index,
                pci_bus_id,
                ..
            } => {
                snap_for_proof.rcu(|cur| {
                    let mut next = (**cur).clone();
                    let target_idx = next
                        .gpus
                        .iter()
                        .position(|g| g.pci_bus_id == pci_bus_id)
                        .unwrap_or(gpu_index as usize);
                    if let Some(g) = next.gpus.get_mut(target_idx) {
                        g.compute_errors = g.compute_errors.saturating_add(1);
                    }
                    next
                });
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

    let pci_list: Vec<String> = targets
        .iter()
        .map(|t| t.identity.pci_bdf.to_string())
        .collect();
    let fleet = Arc::new(Mutex::new(FleetHealthTracker::new(pci_list)));

    let mut threads = Vec::with_capacity(targets.len());

    for (gpu_idx, target) in targets.into_iter().enumerate() {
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
                    target.identity,
                    target.backend,
                    target.bundle,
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
        submitted_shares,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_single_gpu_loop<F>(
    gpu_idx: u32,
    identity: GpuIdentity,
    backend: Arc<dyn ComputeBackend>,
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
        let reason_owned = reason.to_string();
        update_gpu_snapshot(&snapshot, Some(&pci_bus_id), gpu_idx, |g| {
            g.status = GpuLifecycleState::Retired;
            g.error = Some(reason_owned.clone());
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

    let lane_artifact = lane.artifact_id().to_string();
    update_gpu_snapshot(&snapshot, Some(&pci_bus_id), gpu_idx, |g| {
        g.status = GpuLifecycleState::SelfTesting;
        g.active_lane = Some(lane_artifact.clone());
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
                gemm_symbol = %lane.gemm_symbol(),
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
    update_gpu_snapshot(&snapshot, Some(&pci_bus_id), gpu_idx, |g| {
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

    // Pre-allocate zero-alloc hot-loop slice dispatcher once per GPU thread.
    let mut slice_exec = match SliceExecutor::new(dev.as_ref(), lane.as_ref()) {
        Ok(exec) => exec,
        Err(err) => {
            abort_fanout.unregister_gpu(gpu_idx);
            let _ = dev.free_pinned_mapped(cancel_pinned);
            let _ = dev.destroy_stream(shadow_stream);
            let _ = dev.destroy_stream(active_stream);
            retire_self(&format!("SliceExecutor init failed: {err}"));
            return;
        }
    };

    let challenge_runner = GpuChallengeRunner::new();
    let mut meter = GpuHashrateMeter::new();
    let mut nonce_part = NoncePartition::new(gpu_idx as u8, 0, session_salt);
    let mut active_job: Option<Arc<ActiveJob>> = None;
    let mut active_gpu_job: Option<tominer_pearl::PreparedGpuJob> = None;
    let mut active_frame: Option<Arc<FrozenNonceFrame>> = None;
    let mut active_zero_cache: Option<Arc<tominer_pearl::ZeroCvCache>> = None;
    let mut active_tile_cfg: Option<TileDispatchConfig> = None;
    let mut active_graph: Option<Box<dyn ExecutionGraph>> = None;
    let mut graph_launch_enabled = false;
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
        let pause_mask = pause_table.get_by_pci(&pci_bus_id);
        let paused = pause_mask.map(|m| m.is_paused()).unwrap_or(false);
        meter.set_paused(paused);
        if paused {
            let reasons = pause_mask.map(|m| m.active_reasons()).unwrap_or_default();
            update_gpu_snapshot(&snapshot, Some(&pci_bus_id), gpu_idx, |g| {
                g.status = GpuLifecycleState::Paused;
                g.paused_by = reasons.clone();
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
                        let _ = dev.reset_l2_persistence(active_stream);
                        if let Some(old_graph) = active_graph.take() {
                            let _ = old_graph.teardown();
                        }
                        graph_launch_enabled = false;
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
                                let geom = PearlGeometry {
                                    m: job.params.m,
                                    n: job.params.n,
                                    k: job.params.k,
                                    rank: job.params.rank,
                                    tile_h: job.params.rows_pattern,
                                    tile_w: job.params.cols_pattern,
                                };
                                let tile_cfg = lane.default_tile_config(&geom);
                                let persist_bytes = tile_cfg.a_band_bytes.min(prep.a_buf.bytes);
                                if persist_bytes > 0 {
                                    let _ = dev.configure_l2_persistence(
                                        active_stream,
                                        prep.a_buf.ptr,
                                        persist_bytes,
                                        0.75,
                                    );
                                }

                                // Attempt pre-instantiated micro-batch / conditional execution graph;
                                // cleanly falls back to zero-alloc `SliceExecutor` when unsupported.
                                let graph_spec = GraphBuildSpec {
                                    geometry: geom,
                                    tile_config: tile_cfg,
                                    enable_conditional_cancel: identity.vendor == Vendor::Nvidia,
                                    enable_shadow_stream: true,
                                };
                                match lane.build_execution_graph(&graph_spec) {
                                    Ok(mut graph) => {
                                        let bindings = JobDeviceBindings {
                                            job_generation: job.job_generation,
                                            a_buf: prep.a_buf,
                                            b_t_buf: prep.b_t_buf,
                                            header_buf: prep.k_job_buf,
                                            target_buf: slice_exec.target_buf(),
                                            hit_ring_buf: slice_exec.hit_ring_buf(),
                                            hit_count_buf: slice_exec.hit_count_buf(),
                                            hit_ring_capacity: slice_exec.hit_ring_cap(),
                                        };
                                        if let Err(err) = graph.update_job_bindings(&bindings) {
                                            debug!(
                                                gpu = gpu_idx,
                                                error = %err,
                                                "execution graph job binding failed; using SliceExecutor"
                                            );
                                            let _ = graph.teardown();
                                        } else {
                                            graph_launch_enabled =
                                                graph.supports_device_conditional();
                                            active_graph = Some(graph);
                                        }
                                    }
                                    Err(err) => {
                                        debug!(
                                            gpu = gpu_idx,
                                            error = %err,
                                            "execution graph unavailable; using SliceExecutor"
                                        );
                                    }
                                }

                                let frame = Arc::new(FrozenNonceFrame {
                                    job_generation: job.job_generation,
                                    job_id: job.job_id.clone(),
                                    header_hash: compute_header_hash(&job.header_76b),
                                    params: job.params,
                                    root_a: prep.root_a,
                                    root_b: prep.root_b,
                                });
                                slice_exec.reset_sync_warmup();
                                active_zero_cache = Some(Arc::new(prep.zero_cv_cache.clone()));
                                active_frame = Some(frame);
                                active_gpu_job = Some(prep);
                                active_tile_cfg = Some(tile_cfg);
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
                    let _ = dev.reset_l2_persistence(active_stream);
                    if let Some(old_graph) = active_graph.take() {
                        let _ = old_graph.teardown();
                    }
                    graph_launch_enabled = false;
                    if let Some(old) = active_gpu_job.take() {
                        old.free_all(dev.as_ref());
                    }
                    active_tile_cfg = None;
                    active_job = None;
                    thread::sleep(Duration::from_millis(50));
                    continue;
                }
            }
        }

        let (Some(job), Some(gpu_job), Some(frame), Some(zero_cache), Some(tile_cfg)) = (
            active_job.as_ref(),
            active_gpu_job.as_ref(),
            active_frame.as_ref(),
            active_zero_cache.as_ref(),
            active_tile_cfg,
        ) else {
            thread::sleep(Duration::from_millis(25));
            continue;
        };

        // 4. Launch a dynamically sized micro-slice on `active_stream` with zero hot-loop allocs.
        let p = job.params;
        let (slice_rows, nonce_count) = compute_slice_dispatch(&p, &tile_cfg, next_row_start);
        let nonce_base = nonce_part.next_range(nonce_count as u64);
        let expected_epoch = cancel_atomic.load(Ordering::Acquire);

        let slice_start = Instant::now();
        let mut launched_via_graph = false;
        if graph_launch_enabled {
            if let Some(ref mut graph) = active_graph {
                let launch_args = SliceLaunchArgs {
                    job_generation: job.job_generation,
                    nonce_start: nonce_base,
                    row_start: next_row_start,
                    row_count: slice_rows,
                    expected_cancel_epoch: expected_epoch,
                };
                match slice_exec
                    .prepare_buffers_for_launch(dev.as_ref(), active_stream, &job.target_be)
                    .and_then(|()| graph.launch_slice(active_stream, &launch_args))
                {
                    Ok(()) => {
                        launched_via_graph = true;
                    }
                    Err(err) => {
                        debug!(
                            gpu = gpu_idx,
                            error = %err,
                            "execution graph launch unavailable; falling back to SliceExecutor"
                        );
                        graph_launch_enabled = false;
                    }
                }
            } else {
                graph_launch_enabled = false;
            }
        }

        let slice_res = if launched_via_graph {
            slice_exec
                .sync_stream(
                    dev.as_ref(),
                    active_stream,
                    Some(cancel_atomic),
                    expected_epoch,
                )
                .and_then(|()| slice_exec.collect_hits(dev.as_ref()))
        } else {
            slice_exec.execute_slice(
                dev.as_ref(),
                active_stream,
                gpu_job,
                &job.target_be,
                next_row_start,
                slice_rows,
                nonce_base,
                nonce_count,
                job.job_generation,
                cancel_pinned.device_ptr,
                Some(cancel_atomic),
                expected_epoch,
            )
        };

        match slice_res {
            Ok(hits) => {
                let elapsed = slice_start.elapsed();
                let slice_tiles = ((slice_rows / p.rows_pattern) as u64)
                    * ((p.n / p.cols_pattern) as u64);
                let _ = meter.record_slice(slice_tiles, nonce_count as u64, elapsed);
                let snap = meter.snapshot();
                let hs = snap.hashrate_1m_hs.max(snap.hashrate_instant_hs);
                update_gpu_snapshot(&snapshot, Some(&pci_bus_id), gpu_idx, |g| {
                    g.status = GpuLifecycleState::Mining;
                    g.paused_by.clear();
                    g.hashrate = hs;
                });

                for &rec in hits {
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
                error!(gpu = gpu_idx, error = %err, "GPU slice launch failed; triggering exit 72");
                trigger_exit(EXIT_GPU_FAULT);
                break;
            }
        }
    }

    abort_fanout.unregister_gpu(gpu_idx);
    let _ = dev.reset_l2_persistence(active_stream);
    if let Some(old_graph) = active_graph.take() {
        let _ = old_graph.teardown();
    }
    slice_exec.free_all(dev.as_ref());
    if let Some(old) = active_gpu_job.take() {
        old.free_all(dev.as_ref());
    }
    let _ = dev.free_pinned_mapped(cancel_pinned);
    let _ = dev.destroy_stream(shadow_stream);
    let _ = dev.destroy_stream(active_stream);
}

fn update_rig_stage(snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>, stage: RuntimeStage) {
    snapshot.rcu(|cur| {
        let mut next = (**cur).clone();
        next.stage = stage;
        next
    });
}

/// Atomically updates one GPU entry in `snapshot` and recomputes rig-level `hashrate`,
/// `hashrate_1m`..`hashrate_6h`, `power_w`, and `hashrate_per_watt`.
pub(crate) fn update_gpu_snapshot<F>(
    snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>,
    pci_bus_id: Option<&PciBusId>,
    gpu_idx: u32,
    f: F,
) where
    F: Fn(&mut tominer_core::types::GpuRuntimeSnapshot),
{
    snapshot.rcu(|cur| {
        let mut next = (**cur).clone();
        let target_idx = pci_bus_id
            .and_then(|pci| next.gpus.iter().position(|g| g.pci_bus_id == *pci))
            .unwrap_or(gpu_idx as usize);
        if let Some(g) = next.gpus.get_mut(target_idx) {
            f(g);
        }

        let mut total_hs = 0.0_f64;
        let mut total_power_w = 0.0_f64;
        let mut any_power = false;

        for gpu in &mut next.gpus {
            gpu.hashrate_per_watt = gpu
                .sensors
                .power_w
                .filter(|&w| w.is_finite() && w > 0.0)
                .map(|w| gpu.hashrate / w);

            if gpu.status != GpuLifecycleState::Retired {
                total_hs += gpu.hashrate;
            }
            if let Some(w) = gpu.sensors.power_w.filter(|&w| w.is_finite() && w >= 0.0) {
                total_power_w += w;
                any_power = true;
            }
        }

        next.hashrate = total_hs;
        next.hashrate_1m = total_hs;
        next.hashrate_15m = total_hs;
        next.hashrate_1h = total_hs;
        next.hashrate_6h = total_hs;
        next.power_w = any_power.then_some(total_power_w);
        next.hashrate_per_watt = next
            .power_w
            .filter(|&w| w.is_finite() && w > 0.0)
            .map(|w| next.hashrate / w);
        next
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use tominer_core::types::{
        DeviceVendor, GpuRuntimeSnapshot, GpuSensors, PoolRuntimeSnapshot,
    };

    #[test]
    fn compute_slice_dispatch_aligns_rows_and_scales_nonces_across_geometries() {
        // Small smoke geometry: 256x512x256 (8x16)
        let smoke = PearlMiningParams {
            m: 256,
            n: 512,
            k: 256,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        let smoke_cfg = TileDispatchConfig {
            slice_rows: 256,
            batch_slices: 2,
            block_threads: 256,
            shared_mem_bytes: 0,
            a_band_bytes: 64 * 1024 * 1024,
        };
        let (rows, nonces) = compute_slice_dispatch(&smoke, &smoke_cfg, 0);
        assert_eq!(rows, 256);
        assert_eq!(rows % smoke.rows_pattern, 0);
        assert_eq!(nonces, MAX_NONCES_PER_SLICE);

        // Full default geometry: 16384x65536x8192 (8x16) with 1024-row band
        let full = PearlMiningParams::default_arch();
        let full_cfg = TileDispatchConfig {
            slice_rows: 1024,
            batch_slices: 4,
            block_threads: 256,
            shared_mem_bytes: 0,
            a_band_bytes: 64 * 1024 * 1024,
        };
        let (rows_full, nonces_full) = compute_slice_dispatch(&full, &full_cfg, 0);
        assert_eq!(rows_full, 1024);
        assert_eq!(rows_full % full.rows_pattern, 0);
        assert_eq!(nonces_full, 2);

        // Non-aligned slice_rows & tail remainder cap
        let unaligned_cfg = TileDispatchConfig {
            slice_rows: 1027,
            batch_slices: 2,
            block_threads: 256,
            shared_mem_bytes: 0,
            a_band_bytes: 0,
        };
        let (rows_aligned, _) = compute_slice_dispatch(&full, &unaligned_cfg, 0);
        assert_eq!(rows_aligned, 1024);
        let (rows_tail, nonces_tail) = compute_slice_dispatch(&full, &unaligned_cfg, 16384 - 512);
        assert_eq!(rows_tail, 512);
        assert_eq!(nonces_tail, 4);

        // slice_rows smaller than rows_pattern clamps up to rows_pattern
        let tiny_cfg = TileDispatchConfig {
            slice_rows: 3,
            batch_slices: 1,
            block_threads: 256,
            shared_mem_bytes: 0,
            a_band_bytes: 0,
        };
        let (rows_min, _) = compute_slice_dispatch(&smoke, &tiny_cfg, 0);
        assert_eq!(rows_min, smoke.rows_pattern);
    }

    #[test]
    fn update_gpu_snapshot_aggregates_rig_hashrate_power_and_efficiency() {
        let pool = PoolRuntimeSnapshot {
            url: "stratum+tcp://127.0.0.1:3333".into(),
            ping_ms: None,
            difficulty: None,
            connected: false,
            user: "prl1qtest".into(),
            wallet: "prl1qtest".into(),
            worker: "w0".into(),
            index: 0,
            pools: vec!["stratum+tcp://127.0.0.1:3333".into()],
        };
        let make_gpu = |id: u32, pci: &str, power_w: Option<f64>| GpuRuntimeSnapshot {
            id,
            name: format!("Mock GPU {id}"),
            vendor: DeviceVendor::Nvidia,
            arch: "sm_89".into(),
            pci_bus_id: PciBusId::parse(pci).unwrap(),
            sensors: GpuSensors {
                power_w,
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
            active_lane: None,
        };

        let snap = Arc::new(ArcSwap::from_pointee(RigRuntimeSnapshot::new(
            "0.1.0",
            pool,
            vec![
                make_gpu(0, "0000:01:00.0", Some(200.0)),
                make_gpu(1, "0000:02:00.0", Some(100.0)),
            ],
        )));

        update_gpu_snapshot(&snap, None, 0, |g| g.hashrate = 400.0);
        update_gpu_snapshot(&snap, None, 1, |g| g.hashrate = 200.0);

        let cur = snap.load();
        assert!((cur.hashrate - 600.0).abs() < 1e-9);
        assert!((cur.hashrate_1m - 600.0).abs() < 1e-9);
        assert_eq!(cur.power_w, Some(300.0));
        assert!((cur.hashrate_per_watt.unwrap() - 2.0).abs() < 1e-9);
        assert!((cur.gpus[0].hashrate_per_watt.unwrap() - 2.0).abs() < 1e-9);
        assert!((cur.gpus[1].hashrate_per_watt.unwrap() - 2.0).abs() < 1e-9);

        // Retiring GPU 1 excludes its hashrate from rig total.
        update_gpu_snapshot(&snap, None, 1, |g| {
            g.status = GpuLifecycleState::Retired;
            g.hashrate = 0.0;
        });
        let cur2 = snap.load();
        assert!((cur2.hashrate - 400.0).abs() < 1e-9);
        assert!((cur2.hashrate_1m - 400.0).abs() < 1e-9);
    }
}
