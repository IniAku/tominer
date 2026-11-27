//! Live multi-vendor M1/M4 GPU compute runtime wiring `tominer-hal` + `tominer-pearl` into `tominer-daemon`.
//!
//! Loads SHA-256-verified `.prlkb` kernel bundles (NVIDIA CUDA and/or AMD HIP), runs mandatory
//! 3-tier startup self-tests (+ `compact128` / RDNA2 basis-gather qualification) before
//! transitioning `/readyz` to `RuntimeStage::Mining`, drives the async 2-slot ping-pong
//! `GpuExecutionPipeline` (pre-captured graphs, `AdaptiveEventSync`, `150 ms` batch/chunk tuner),
//! retires failing GPUs fail-closed (`exit 70` if all GPUs retire), runs off-stream `ProofWorker`
//! CPU `pow_ref` verification, and services `pearl.challenge` requests on GPU.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use tokio::sync::{mpsc, watch};
use tominer_core::config::{DeviceFilter, ResolvedConfig};
use tominer_core::exit_codes::{EXIT_ALL_GPUS_RETIRED, EXIT_GPU_FAULT};
use tominer_core::pause_mask::RigPauseTable;
use tominer_core::protocol::{ActiveJob, PearlMiningParams};
use tominer_core::types::{
    GpuExtendedTelemetry, GpuLifecycleState, PciBusId, RigRuntimeSnapshot, RuntimeStage,
};
use tominer_hal::cuda::CudaBackend;
use tominer_hal::hip::HipBackend;
use tominer_hal::{
    ComputeBackend, GpuDevice, GpuIdentity, QuarantineConfig, StreamPriority, TileDispatchConfig,
    Vendor, VerifiedBundle,
};
use tominer_pearl::{
    ramp_up_delay_for_gpu, run_startup_selftest, AbortFanout, CandidateHit, GpuChallengeRunner,
    NoncePartition, ProofWorker, ProofWorkerConfig, ProofWorkerEvent, SelfTestFaultInjection,
    StalePolicy,
};
use tominer_stratum::{ChallengeDispatchMsg, PoolManagerHandle};
use tracing::{debug, error, info, warn};

use crate::gpu_pipeline::{qualify_specialized_lanes, GpuExecutionPipeline};

/// Environment variable pointing to a SHA-256-verified `.prlkb` kernel bundle.
pub const ENV_KERNEL_BUNDLE: &str = "TOMINER_KERNEL_BUNDLE";

/// Target tile-nonce evaluations per micro-slice (~1M) used by legacy slice dispatch helpers.
const TARGET_TILE_NONCES_PER_SLICE: u64 = 1_048_576;
const MIN_NONCES_PER_SLICE: u32 = 1;
const MAX_NONCES_PER_SLICE: u32 = 128;

/// Computes aligned `slice_rows` from `tile_cfg.slice_rows` (multiple of `params.rows_pattern`,
/// `>= params.rows_pattern`, capped at `params.m - next_row_start`) and scales `nonce_count`.
#[allow(dead_code)]
pub(crate) fn compute_slice_dispatch(
    params: &PearlMiningParams,
    tile_cfg: &TileDispatchConfig,
    next_row_start: u32,
) -> (u32, u32) {
    let remaining = params.search_m().saturating_sub(next_row_start);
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

/// Returns `true` if a GPU `(ordinal_idx, pci_bus_id)` passes both `--devices` (`DeviceFilter`)
/// and `--devices-pci` allowlist filtering.
pub(crate) fn gpu_selected_by_config(
    cfg: &ResolvedConfig,
    ordinal_idx: u32,
    pci_bus_id: &PciBusId,
) -> bool {
    let matches_devices = match &cfg.devices {
        DeviceFilter::All => true,
        DeviceFilter::Indices(indices) => indices.contains(&ordinal_idx),
        DeviceFilter::PciIds(pcis) => pcis.contains(pci_bus_id),
    };
    if !matches_devices {
        return false;
    }
    if let Some(ref allowlist) = cfg.devices_pci {
        return allowlist.iter().any(|entry| {
            PciBusId::parse(entry)
                .map(|p| p == *pci_bus_id)
                .unwrap_or_else(|_| entry.eq_ignore_ascii_case(pci_bus_id.as_str()))
        });
    }
    true
}

/// Computes the rig-wide aggregate `reported_hs` to stamp into `VerifiedShare.reported_hs` (`B3`),
/// falling back to the single GPU's `gpu_hs` only if the rig total is `0.0` or non-finite.
pub(crate) fn select_rig_reported_hs(rig_total_hs: f64, gpu_hs: f64) -> f64 {
    if rig_total_hs.is_finite() && rig_total_hs > 0.0 {
        rig_total_hs
    } else if gpu_hs.is_finite() && gpu_hs > 0.0 {
        gpu_hs
    } else {
        0.0
    }
}

/// Paired GPU device identity, vendor HAL backend, and verified kernel bundle.
pub struct GpuComputeTarget {
    pub identity: GpuIdentity,
    pub backend: Arc<dyn ComputeBackend>,
    pub bundle: Arc<VerifiedBundle>,
}

/// Watchdog heartbeat entry tracked per active GPU thread (`pci`, `name`, `last_progress_epoch_ms`, `active_mining`).
#[derive(Clone)]
pub struct GpuWatchdogHandle {
    pub pci_bus_id: PciBusId,
    pub device_name: String,
    pub last_progress_epoch_ms: Arc<AtomicU64>,
    pub active_mining: Arc<AtomicBool>,
}

/// Running GPU compute engine owned by the worker process.
pub struct GpuComputeRuntime {
    shutdown: Arc<AtomicBool>,
    abort_fanout: Arc<AbortFanout>,
    abort_watcher: Option<tokio::task::JoinHandle<()>>,
    threads: Vec<JoinHandle<()>>,
    proof_worker: Arc<std::sync::RwLock<Option<ProofWorker>>>,
    active_pcis: Vec<PciBusId>,
    watchdog_handles: Vec<GpuWatchdogHandle>,
}

impl GpuComputeRuntime {
    /// Returns the PCI bus IDs of GPUs actively spawned by `start_gpu_runtime` (used for `B2`).
    pub fn active_pcis(&self) -> &[PciBusId] {
        &self.active_pcis
    }

    /// Returns per-GPU freeze-watchdog progress handles polled by the worker watchdog loop.
    pub fn watchdog_handles(&self) -> &[GpuWatchdogHandle] {
        &self.watchdog_handles
    }

    /// Stops all GPU mining threads cooperatively and drains the off-stream `ProofWorker`.
    pub fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::Release);
        self.abort_fanout.signal_all();
        if let Some(watcher) = self.abort_watcher.take() {
            watcher.abort();
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
        if let Some(pw) = self.proof_worker.write().ok().and_then(|mut g| g.take()) {
            pw.shutdown();
        }
    }
}

/// Spawns a lightweight async watcher on `job_rx` that calls `abort_fanout.signal_all()`
/// whenever a new Stratum job arrives with `clean_jobs == true` or the active job is cleared
/// (`None`), matching `--isolate-gpus` (`worker.rs`) so cooperative GPU cancellation is active
/// in shared multi-GPU mode.
fn spawn_job_abort_watcher(
    mut job_rx: watch::Receiver<Option<ActiveJob>>,
    abort_fanout: Arc<AbortFanout>,
    current_job_gen: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
) -> Option<tokio::task::JoinHandle<()>> {
    let rt = tokio::runtime::Handle::try_current().ok()?;
    Some(rt.spawn(async move {
        // Mark the current watch value as seen so we only signal on subsequent job transitions.
        let _ = job_rx.borrow_and_update();
        while !shutdown.load(Ordering::Acquire) {
            if job_rx.changed().await.is_err() {
                break;
            }
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            let (should_signal, new_gen) = {
                let latest = job_rx.borrow_and_update();
                match latest.as_ref() {
                    Some(job) => (job.clean_jobs, Some(job.job_generation)),
                    None => (true, None),
                }
            };
            if let Some(jgen) = new_gen {
                current_job_gen.store(jgen, Ordering::Release);
            }
            if should_signal {
                abort_fanout.signal_all();
            }
        }
    }))
}

/// Expands a `NoncePartition::next_range` starting value into `count` consecutive nonces while
/// preserving the upper 16-bit prefix (`pci_slot | epoch | session_salt`) across 48-bit wraparound.
#[inline]
pub(crate) fn expand_nonce_range(start: u64, count: u32) -> Vec<u64> {
    let n = count.max(1);
    let prefix = start & !0xFFFF_FFFF_FFFF;
    (0..u64::from(n))
        .map(|i| prefix | (start.wrapping_add(i) & 0xFFFF_FFFF_FFFF))
        .collect()
}

struct FleetHealthTracker {
    retired: Vec<bool>,
}

impl FleetHealthTracker {
    fn new(pcis: Vec<String>) -> Self {
        Self {
            retired: vec![false; pcis.len()],
        }
    }

    fn mark_active(&mut self, gpu_idx: usize) {
        if let Some(slot) = self.retired.get_mut(gpu_idx) {
            *slot = false;
        }
    }

    fn retire_gpu(&mut self, gpu_idx: usize, _reason: &str) -> Option<i32> {
        if let Some(slot) = self.retired.get_mut(gpu_idx) {
            *slot = true;
        }
        if self.retired.iter().all(|&r| r) {
            Some(EXIT_ALL_GPUS_RETIRED)
        } else {
            None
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
            load_embedded_bundle(vendor)?
        }
    } else if let Some(path) = resolve_vendor_bundle_path(None, vendor) {
        Some(load_verified_bundle(&path)?)
    } else {
        load_embedded_bundle(vendor)?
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

/// Upper bound (`128 MiB`) on decompressed embedded `.prlkb` bundle bytes.
#[cfg(feature = "self-contained")]
const MAX_EMBEDDED_BUNDLE_BYTES: u64 = 128 * 1024 * 1024;

#[cfg(feature = "self-contained")]
fn embedded_bundle_zstd_bytes(vendor: Vendor) -> Option<&'static [u8]> {
    match vendor {
        Vendor::Nvidia => {
            #[cfg(has_embedded_cuda_prlkb)]
            {
                Some(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/embedded_cuda.prlkb.zst"
                )))
            }
            #[cfg(not(has_embedded_cuda_prlkb))]
            {
                None
            }
        }
        Vendor::Amd => {
            #[cfg(has_embedded_hip_prlkb)]
            {
                Some(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/embedded_hip.prlkb.zst"
                )))
            }
            #[cfg(not(has_embedded_hip_prlkb))]
            {
                None
            }
        }
    }
}

/// Loads and SHA-256-verifies the embedded zstd-compressed `.prlkb` bundle for `vendor` when
/// compiled with `--features self-contained`.
#[cfg(feature = "self-contained")]
pub fn load_embedded_bundle(vendor: Vendor) -> Result<Option<Arc<VerifiedBundle>>, (i32, String)> {
    use std::io::Read;

    let Some(compressed) = embedded_bundle_zstd_bytes(vendor) else {
        return Ok(None);
    };
    let decoder = zstd::stream::read::Decoder::new(compressed).map_err(|err| {
        error!(vendor = %vendor, error = %err, "failed to initialize zstd decoder for embedded .prlkb");
        (
            EXIT_ALL_GPUS_RETIRED,
            format!("embedded {vendor} .prlkb zstd init failed: {err}"),
        )
    })?;
    let mut raw = Vec::new();
    decoder
        .take(MAX_EMBEDDED_BUNDLE_BYTES + 1)
        .read_to_end(&mut raw)
        .map_err(|err| {
            error!(vendor = %vendor, error = %err, "failed to decompress embedded .prlkb");
            (
                EXIT_ALL_GPUS_RETIRED,
                format!("embedded {vendor} .prlkb decompression failed: {err}"),
            )
        })?;
    if (raw.len() as u64) > MAX_EMBEDDED_BUNDLE_BYTES {
        return Err((
            EXIT_ALL_GPUS_RETIRED,
            format!("embedded {vendor} .prlkb exceeded {MAX_EMBEDDED_BUNDLE_BYTES} B limit"),
        ));
    }
    let bundle = VerifiedBundle::from_bytes(&raw).map_err(|err| {
        error!(vendor = %vendor, error = %err, "failed to verify embedded .prlkb kernel bundle");
        (
            EXIT_ALL_GPUS_RETIRED,
            format!("embedded {vendor} .prlkb verification failed: {err}"),
        )
    })?;
    info!(
        vendor = %vendor,
        build_id = %bundle.manifest().build_id,
        entries = bundle.entries().len(),
        compressed_bytes = compressed.len(),
        raw_bytes = raw.len(),
        "loaded self-contained embedded .prlkb kernel bundle"
    );
    Ok(Some(Arc::new(bundle)))
}

#[cfg(not(feature = "self-contained"))]
pub fn load_embedded_bundle(_vendor: Vendor) -> Result<Option<Arc<VerifiedBundle>>, (i32, String)> {
    Ok(None)
}

/// Starts the live multi-vendor GPU compute runtime if verified `.prlkb` bundles and GPUs are
/// available. Returns `None` when running in a headless/no-GPU environment without matching bundles.
#[allow(clippy::too_many_arguments)]
pub fn start_gpu_runtime<F>(
    cfg: &ResolvedConfig,
    cli_bundle: Option<&Path>,
    assigned_pci: Option<&str>,
    ramp_up_delay_secs: u64,
    vram_quarantine_required: bool,
    snapshot: Arc<ArcSwap<RigRuntimeSnapshot>>,
    pause_table: Arc<RigPauseTable>,
    pool_handle: PoolManagerHandle,
    challenge_rx: mpsc::Receiver<ChallengeDispatchMsg>,
    trigger_exit: F,
) -> Option<GpuComputeRuntime>
where
    F: Fn(i32) + Send + Sync + Clone + 'static,
{
    let mut targets = match discover_compute_targets(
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

    // Apply `--devices` and `--devices-pci` allowlist filtering cleanly.
    targets = targets
        .into_iter()
        .enumerate()
        .filter(|(idx, t)| {
            let pci = t.identity.pci_bdf.to_pci_bus_id();
            gpu_selected_by_config(cfg, *idx as u32, &pci)
        })
        .map(|(_, t)| t)
        .collect();

    if targets.is_empty() {
        debug!("no matching GPUs + verified .prlkb bundles available; running control-plane mode");
        return None;
    }

    // Update stage to GpuSelftest before running mandatory startup self-tests.
    update_rig_stage(&snapshot, RuntimeStage::GpuSelftest);

    let active_pcis: Vec<PciBusId> = targets
        .iter()
        .map(|t| t.identity.pci_bdf.to_pci_bus_id())
        .collect();
    let pci_list: Vec<String> = targets
        .iter()
        .map(|t| t.identity.pci_bdf.to_string())
        .collect();

    let current_job_gen = Arc::new(AtomicU64::new(0));
    let pool_for_proof = pool_handle.clone();
    let snap_for_proof = Arc::clone(&snapshot);
    let trigger_for_proof = trigger_exit.clone();
    let pcis_for_proof = active_pcis.clone();
    let mut consecutive_pow_ref_errors = vec![0u32; targets.len()];

    let proof_worker = match ProofWorker::spawn(
        ProofWorkerConfig {
            stale_policy: StalePolicy {
                send_stales: cfg.send_stales,
                ..StalePolicy::default()
            },
            ..ProofWorkerConfig::default()
        },
        Arc::clone(&current_job_gen),
        move |ev| match ev {
            ProofWorkerEvent::Verified(mut share) => {
                if let Some(idx) = pcis_for_proof.iter().position(|p| *p == share.pci_bus_id) {
                    if let Some(cnt) = consecutive_pow_ref_errors.get_mut(idx) {
                        *cnt = 0;
                    }
                }
                // B3: Stamp rig-wide aggregate hashrate at submission time (fallback to single GPU hs).
                let rig_hs = snap_for_proof.load().hashrate;
                share.reported_hs = select_rig_reported_hs(rig_hs, share.reported_hs);
                if let Err(err) = pool_for_proof.submit_share(*share) {
                    warn!(error = %err, "failed to enqueue verified share to PoolManager");
                }
            }
            ProofWorkerEvent::StaleDropped { .. } => {}
            ProofWorkerEvent::PowRefMismatch {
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
                let err_idx = pcis_for_proof
                    .iter()
                    .position(|p| *p == pci_bus_id)
                    .unwrap_or(gpu_index as usize);
                if let Some(cnt) = consecutive_pow_ref_errors.get_mut(err_idx) {
                    *cnt = cnt.saturating_add(1);
                    if *cnt >= 8 {
                        error!(gpu = gpu_index, "consecutive CPU pow_ref errors exceeded threshold; exiting 72");
                        trigger_for_proof(EXIT_GPU_FAULT);
                    }
                }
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

    let proof_worker_shared = Arc::new(std::sync::RwLock::new(Some(proof_worker)));
    let abort_fanout = Arc::new(AbortFanout::new());
    let shutdown = Arc::new(AtomicBool::new(false));
    let abort_watcher = spawn_job_abort_watcher(
        pool_handle.job_receiver(),
        Arc::clone(&abort_fanout),
        Arc::clone(&current_job_gen),
        Arc::clone(&shutdown),
    );
    let session_salt = NoncePartition::resolve_session_salt();
    let shared_challenge_rx = Arc::new(Mutex::new(challenge_rx));

    let fleet = Arc::new(Mutex::new(FleetHealthTracker::new(pci_list)));

    let mut threads = Vec::with_capacity(targets.len());
    let mut watchdog_handles = Vec::with_capacity(targets.len());
    let vram_budget_mib = cfg.vram_budget_mib;
    let iter_profile_enabled = cfg.iter_profile;

    for (gpu_idx, target) in targets.into_iter().enumerate() {
        let snapshot_for_thread = Arc::clone(&snapshot);
        let pause_table_for_thread = Arc::clone(&pause_table);
        let abort_fanout_for_thread = Arc::clone(&abort_fanout);
        let shutdown_for_thread = Arc::clone(&shutdown);
        let fleet_for_thread = Arc::clone(&fleet);
        let proof_worker_ref = Arc::clone(&proof_worker_shared);
        let job_rx = pool_handle.job_receiver();
        let current_job_gen_for_thread = Arc::clone(&current_job_gen);
        let challenge_rx_for_thread = Arc::clone(&shared_challenge_rx);
        let trigger_exit_for_thread = trigger_exit.clone();
        let ramp_delay = ramp_up_delay_for_gpu(
            cfg.enable_workers_ramp_up,
            gpu_idx,
            ramp_up_delay_secs,
        );

        let wd_handle = GpuWatchdogHandle {
            pci_bus_id: target.identity.pci_bdf.to_pci_bus_id(),
            device_name: target.identity.name.clone(),
            last_progress_epoch_ms: Arc::new(AtomicU64::new(now_epoch_ms())),
            active_mining: Arc::new(AtomicBool::new(false)),
        };
        let wd_for_thread = wd_handle.clone();
        watchdog_handles.push(wd_handle);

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
                    vram_budget_mib,
                    iter_profile_enabled,
                    vram_quarantine_required,
                    snapshot_for_thread,
                    pause_table_for_thread,
                    abort_fanout_for_thread,
                    shutdown_for_thread,
                    fleet_for_thread,
                    proof_worker_ref,
                    job_rx,
                    current_job_gen_for_thread,
                    challenge_rx_for_thread,
                    wd_for_thread,
                    trigger_exit_for_thread,
                );
            });

        match handle {
            Ok(h) => threads.push(h),
            Err(err) => {
                error!(gpu = gpu_idx, error = %err, "failed to spawn GPU worker thread");
                let reason = format!("failed to spawn GPU worker thread: {err}");
                if let Some(pci) = active_pcis.get(gpu_idx) {
                    update_gpu_snapshot(&snapshot, Some(pci), gpu_idx as u32, |g| {
                        g.status = GpuLifecycleState::Retired;
                        g.error = Some(reason.clone());
                        g.hashrate = 0.0;
                    });
                }
                let terminal = fleet
                    .lock()
                    .ok()
                    .and_then(|mut f| f.retire_gpu(gpu_idx, &reason));
                if let Some(code) = terminal {
                    error!("all GPUs retired; triggering terminal exit {code}");
                    trigger_exit(code);
                }
            }
        }
    }

    Some(GpuComputeRuntime {
        shutdown,
        abort_fanout,
        abort_watcher,
        threads,
        proof_worker: proof_worker_shared,
        active_pcis,
        watchdog_handles,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_single_gpu_loop<F>(
    gpu_idx: u32,
    identity: GpuIdentity,
    backend: Arc<dyn ComputeBackend>,
    bundle: Arc<VerifiedBundle>,
    session_salt: u8,
    vram_budget_mib: Option<u64>,
    iter_profile_enabled: bool,
    vram_quarantine_required: bool,
    snapshot: Arc<ArcSwap<RigRuntimeSnapshot>>,
    pause_table: Arc<RigPauseTable>,
    abort_fanout: Arc<AbortFanout>,
    shutdown: Arc<AtomicBool>,
    fleet: Arc<Mutex<FleetHealthTracker>>,
    proof_worker: Arc<std::sync::RwLock<Option<ProofWorker>>>,
    mut job_rx: watch::Receiver<Option<ActiveJob>>,
    current_job_gen: Arc<AtomicU64>,
    challenge_rx: Arc<Mutex<mpsc::Receiver<ChallengeDispatchMsg>>>,
    watchdog: GpuWatchdogHandle,
    trigger_exit: F,
) where
    F: Fn(i32) + Send + Sync + 'static,
{
    let pci_bus_id = identity.pci_bdf.to_pci_bus_id();
    let retire_self = |reason: &str| {
        watchdog.active_mining.store(false, Ordering::Release);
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

    if vram_quarantine_required {
        update_gpu_snapshot(&snapshot, Some(&pci_bus_id), gpu_idx, |g| {
            g.status = GpuLifecycleState::VramChecking;
        });
        if let Err(err) = dev.attach_vram_check_bundle(&bundle) {
            warn!(
                gpu = gpu_idx,
                pci = %identity.pci_bdf,
                error = %err,
                "failed to attach vram_check kernel bundle before post-fault quarantine check"
            );
        }
        match dev
            .vram_quarantine()
            .run_post_fault_check(&QuarantineConfig::default())
        {
            Ok(report) => {
                let quarantined_mib = report.quarantined_mib as u32;
                info!(
                    gpu = gpu_idx,
                    pci = %identity.pci_bdf,
                    quarantined_mib,
                    passes = report.passes,
                    "post-fault VRAM quarantine check completed"
                );
                update_gpu_snapshot(&snapshot, Some(&pci_bus_id), gpu_idx, |g| {
                    g.quarantined_vram_mib = quarantined_mib;
                });
            }
            Err(err) => {
                let _ = dev.destroy_stream(shadow_stream);
                let _ = dev.destroy_stream(active_stream);
                retire_self(&format!("post-fault VRAM quarantine check failed: {err}"));
                return;
            }
        }
    }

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
    let mut compact128_mod = match dev.load_compact128_module(&bundle) {
        Ok(opt) => opt,
        Err(err) => {
            warn!(
                gpu = gpu_idx,
                pci = %identity.pci_bdf,
                error = %err,
                "failed to load compact128 kernel module; falling back to standard lane"
            );
            None
        }
    };
    let (drv_maj, drv_min) = backend.driver_version();
    let (free_vram, total_vram) = dev
        .free_and_total_vram()
        .unwrap_or((identity.total_vram_bytes, identity.total_vram_bytes));

    info!(
        gpu = gpu_idx,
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
        "GPU runtime probe diagnostics"
    );

    let lane_artifact = compact128_mod
        .as_ref()
        .map(|(id, _)| id.clone())
        .unwrap_or_else(|| lane.artifact_id().to_string());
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
            if let Err(spec_err) = qualify_specialized_lanes(
                dev.as_ref(),
                lane.as_ref(),
                compact128_mod.as_ref(),
                shadow_stream,
                active_stream,
            ) {
                let mut recovered = false;
                if let Some((art_id, mod_h)) = compact128_mod.take() {
                    warn!(
                        pci = %dev.identity().pci_bdf,
                        compact128 = %art_id,
                        fallback_lane = %lane.artifact_id(),
                        error = %spec_err,
                        "compact128 specialized lane self-test failed; unloading and falling back to standard lane"
                    );
                    let _ = dev.unload_module(mod_h);
                    update_gpu_snapshot(&snapshot, Some(&pci_bus_id), gpu_idx, |g| {
                        g.active_lane = Some(lane.artifact_id().to_string());
                    });
                    if let Err(fb_err) = qualify_specialized_lanes(
                        dev.as_ref(),
                        lane.as_ref(),
                        None,
                        shadow_stream,
                        active_stream,
                    ) {
                        error!(
                            pci = %dev.identity().pci_bdf,
                            error = %fb_err,
                            "fallback lane self-test also failed"
                        );
                        let _ = dev.destroy_stream(shadow_stream);
                        let _ = dev.destroy_stream(active_stream);
                        retire_self(&format!("specialized lane self-test failed: {fb_err}"));
                        return;
                    }
                    recovered = true;
                }
                if !recovered {
                    error!(
                        pci = %dev.identity().pci_bdf,
                        error = %spec_err,
                        "specialized lane self-test failed"
                    );
                    let _ = dev.destroy_stream(shadow_stream);
                    let _ = dev.destroy_stream(active_stream);
                    retire_self(&format!("specialized lane self-test failed: {spec_err}"));
                    return;
                }
            }
            info!(
                gpu = gpu_idx,
                pci = %identity.pci_bdf,
                lane = %report.artifact_id,
                gemm_symbol = %lane.gemm_symbol(),
                compact128 = ?compact128_mod.as_ref().map(|(id, _)| id.as_str()),
                basis_gather = lane.supports_basis_gather(),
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

    let mut pipeline = match GpuExecutionPipeline::new(
        dev.as_ref(),
        compact128_mod,
        vram_budget_mib,
        iter_profile_enabled,
    ) {
        Ok(p) => p,
        Err(err) => {
            abort_fanout.unregister_gpu(gpu_idx);
            let _ = dev.free_pinned_mapped(cancel_pinned);
            let _ = dev.destroy_stream(shadow_stream);
            let _ = dev.destroy_stream(active_stream);
            retire_self(&format!("GpuExecutionPipeline init failed: {err}"));
            return;
        }
    };

    let challenge_runner = GpuChallengeRunner::new();
    let mut nonce_part = NoncePartition::new(gpu_idx as u8, 0, session_salt);
    let snapshot_gpu_id = snapshot
        .load()
        .gpus
        .iter()
        .find(|g| g.pci_bus_id == pci_bus_id)
        .map(|g| g.id)
        .unwrap_or(gpu_idx);

    while !shutdown.load(Ordering::Acquire) {
        // 1. Service any pending `pearl.challenge` task with priority preemption.
        if let Ok(mut rx) = challenge_rx.try_lock() {
            if let Ok((task, cancel, resp_tx)) = rx.try_recv() {
                pipeline.cancel_and_drain_in_flight(
                    dev.as_ref(),
                    active_stream,
                    shadow_stream,
                    cancel_atomic,
                );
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
        pipeline.set_paused(paused);
        if paused {
            pipeline.cancel_and_drain_in_flight(
                dev.as_ref(),
                active_stream,
                shadow_stream,
                cancel_atomic,
            );
            watchdog.active_mining.store(false, Ordering::Release);
            watchdog
                .last_progress_epoch_ms
                .store(now_epoch_ms(), Ordering::Release);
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
        if job_rx.has_changed().unwrap_or(false) || pipeline.active_job().is_none() {
            let latest = job_rx.borrow_and_update().clone();
            match latest {
                Some(job) => {
                    let jgen = job.job_generation;
                    current_job_gen.store(jgen, Ordering::Release);
                    match pipeline.bind_job(
                        dev.as_ref(),
                        lane.as_ref(),
                        active_stream,
                        shadow_stream,
                        job,
                    ) {
                        Ok(is_new_job) => {
                            if is_new_job {
                                nonce_part.reset_for_new_job();
                            }
                            watchdog
                                .last_progress_epoch_ms
                                .store(now_epoch_ms(), Ordering::Release);
                            watchdog.active_mining.store(true, Ordering::Release);
                        }
                        Err(err) => {
                            error!(
                                gpu = gpu_idx,
                                error = %err,
                                "GPU jobprep failed (zero host fallback); retiring GPU"
                            );
                            // B1: Call `retire_self` BEFORE `break;` so failed GPUs transition to
                            // Retired, populate `g.error`, and trigger exit 70 if none remain.
                            retire_self(&format!("GPU jobprep failed: {err}"));
                            break;
                        }
                    }
                }
                None => {
                    pipeline.clear_job(dev.as_ref(), active_stream, shadow_stream);
                    watchdog.active_mining.store(false, Ordering::Release);
                    watchdog
                        .last_progress_epoch_ms
                        .store(now_epoch_ms(), Ordering::Release);
                    thread::sleep(Duration::from_millis(50));
                    continue;
                }
            }
        }

        if pipeline.active_job().is_none() {
            watchdog.active_mining.store(false, Ordering::Release);
            watchdog
                .last_progress_epoch_ms
                .store(now_epoch_ms(), Ordering::Release);
            thread::sleep(Duration::from_millis(25));
            continue;
        }

        // 4. Execute one overlapped async ping-pong step via pre-captured graphs + AdaptiveEventSync.
        let step_res = pipeline.step_ping_pong(
            dev.as_ref(),
            active_stream,
            shadow_stream,
            cancel_atomic,
            cancel_pinned.device_ptr,
            |count| {
                let n = count.max(1);
                let start = nonce_part.next_range(u64::from(n));
                expand_nonce_range(start, n)
            },
        );

        match step_res {
            Ok(out) => {
                watchdog
                    .last_progress_epoch_ms
                    .store(pipeline.last_progress_epoch_ms(), Ordering::Release);
                if out.cancelled {
                    continue;
                }
                let hs = out
                    .meter_snapshot
                    .hashrate_1m_hs
                    .max(out.meter_snapshot.hashrate_instant_hs);
                let ext = out.extended_telemetry;
                update_gpu_snapshot_with_telemetry(
                    &snapshot,
                    Some(&pci_bus_id),
                    gpu_idx,
                    snapshot_gpu_id,
                    Some(ext),
                    |g| {
                        g.status = GpuLifecycleState::Mining;
                        g.paused_by.clear();
                        g.hashrate = hs;
                    },
                );

                if !out.hits.is_empty() {
                    let rig_hs = select_rig_reported_hs(snapshot.load().hashrate, hs);
                    if let (Some(job), Some(gpu_job), Some(frame)) = (
                        pipeline.active_job(),
                        pipeline.active_gpu_job(),
                        pipeline.active_frame(),
                    ) {
                        for &rec in &out.hits {
                            if let Ok(plain_proof) =
                                gpu_job.open_plain_proof(rec.nonce, rec.tile_row, rec.tile_col)
                            {
                                let cand = CandidateHit {
                                    gpu_index: gpu_idx,
                                    pci_bus_id: pci_bus_id.clone(),
                                    job: Arc::clone(job),
                                    frame: Arc::clone(frame),
                                    hit_record: rec,
                                    plain_proof,
                                    reported_hs: rig_hs,
                                };
                                if let Ok(pw_guard) = proof_worker.read() {
                                    if let Some(ref pw) = *pw_guard {
                                        let _ = pw.try_submit_candidate(cand);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Err(err) => {
                watchdog.active_mining.store(false, Ordering::Release);
                error!(gpu = gpu_idx, error = %err, "GPU slice launch failed; triggering exit 72");
                trigger_exit(EXIT_GPU_FAULT);
                break;
            }
        }
    }

    watchdog.active_mining.store(false, Ordering::Release);
    abort_fanout.unregister_gpu(gpu_idx);
    pipeline.teardown(dev.as_ref(), active_stream, shadow_stream);
    let _ = dev.free_pinned_mapped(cancel_pinned);
    let _ = dev.destroy_stream(shadow_stream);
    let _ = dev.destroy_stream(active_stream);
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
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
    update_gpu_snapshot_with_telemetry(snapshot, pci_bus_id, gpu_idx, gpu_idx, None, f);
}

pub(crate) fn update_gpu_snapshot_with_telemetry<F>(
    snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>,
    pci_bus_id: Option<&PciBusId>,
    gpu_idx: u32,
    telemetry_gpu_id: u32,
    extended_telemetry: Option<GpuExtendedTelemetry>,
    f: F,
) where
    F: Fn(&mut tominer_core::types::GpuRuntimeSnapshot),
{
    snapshot.rcu(|cur| {
        let mut next = (**cur).clone();
        let target_idx = pci_bus_id
            .and_then(|pci| next.gpus.iter().position(|g| g.pci_bus_id == *pci))
            .unwrap_or(gpu_idx as usize);
        let mut actual_id = telemetry_gpu_id;
        if let Some(g) = next.gpus.get_mut(target_idx) {
            actual_id = g.id;
            f(g);
        }
        if let Some(ext) = extended_telemetry {
            next.set_gpu_telemetry(actual_id, ext);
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
    use tominer_core::config::{resolve_config_with_ext, CliOverrides, EnvConfig, ExtendedCliOverrides};
    use tominer_core::types::{
        DeviceVendor, GpuRuntimeSnapshot, GpuSensors, PoolRuntimeSnapshot,
    };
    use tominer_hal::{
        build_bundle, BundleBuildInput, BundleFormat, BundleRole, MockBackend, ELF_MACHINE_AMDGPU,
        HOST_OS_ABI_PORTABLE,
    };

    #[test]
    fn compute_slice_dispatch_aligns_rows_and_scales_nonces_across_geometries() {
        let smoke = PearlMiningParams {
            m: 257,
            n: 512,
            k: 2048,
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
        assert_eq!(nonces_full, 8);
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
            "1.0.0",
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

        // B3: Rig-wide reported_hs selects aggregate 600.0 over single GPU 400.0.
        assert!((select_rig_reported_hs(cur.hashrate, 400.0) - 600.0).abs() < 1e-9);
        assert!((select_rig_reported_hs(0.0, 400.0) - 400.0).abs() < 1e-9);

        // Retiring GPU 1 excludes its hashrate from rig total.
        update_gpu_snapshot(&snap, None, 1, |g| {
            g.status = GpuLifecycleState::Retired;
            g.hashrate = 0.0;
        });
        let cur2 = snap.load();
        assert!((cur2.hashrate - 400.0).abs() < 1e-9);
    }

    #[test]
    fn b1_jobprep_failure_retires_gpu_and_triggers_exit_70() {
        let mut elf = vec![0u8; 80];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[6] = 1;
        elf[18..20].copy_from_slice(&ELF_MACHINE_AMDGPU.to_le_bytes());

        let raw = build_bundle(
            "b1-test",
            HOST_OS_ABI_PORTABLE,
            0b10,
            &[BundleBuildInput {
                artifact_id: "amd-gfx1031-gemm-dot4-v1".into(),
                vendor: Vendor::Amd,
                arch: "gfx1031".into(),
                role: BundleRole::NoisyGemm,
                profile: "standard".into(),
                format: BundleFormat::HsacoElf,
                min_driver: "6.2".into(),
                symbols: vec!["prl_gemm_rdna2_dot4_slice".into()],
                payload: elf,
            }],
        )
        .unwrap();
        let bundle = Arc::new(VerifiedBundle::from_bytes(&raw).unwrap());
        let backend: Arc<dyn ComputeBackend> = Arc::new(MockBackend::single_rx6700xt());
        let identity = backend.enumerate_devices().unwrap().remove(0);
        let pci = identity.pci_bdf.to_pci_bus_id();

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
        let gpu = GpuRuntimeSnapshot {
            id: 0,
            name: identity.name.clone(),
            vendor: DeviceVendor::Amd,
            arch: identity.arch_tag.clone(),
            pci_bus_id: pci.clone(),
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
        let snapshot = Arc::new(ArcSwap::from_pointee(RigRuntimeSnapshot::new(
            "1.0.0",
            pool,
            vec![gpu],
        )));
        let pause_table = Arc::new(RigPauseTable::new(vec![pci.clone()]));
        let abort_fanout = Arc::new(AbortFanout::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let fleet = Arc::new(Mutex::new(FleetHealthTracker::new(vec![pci.to_string()])));
        let pw_shared = Arc::new(std::sync::RwLock::new(None));
        let current_job_gen = Arc::new(AtomicU64::new(0));
        let (_chal_tx, chal_rx) = mpsc::channel(4);
        let shared_chal_rx = Arc::new(Mutex::new(chal_rx));
        let wd = GpuWatchdogHandle {
            pci_bus_id: pci.clone(),
            device_name: identity.name.clone(),
            last_progress_epoch_ms: Arc::new(AtomicU64::new(now_epoch_ms())),
            active_mining: Arc::new(AtomicBool::new(false)),
        };

        // Deliver a job with invalid cert_version = 4 so jobprep fails fail-closed.
        let bad_job = ActiveJob {
            job_generation: 1,
            job_id: "bad-cert".into(),
            header_76b: [0x22; 76],
            target_be: [0x00; 32],
            clean_jobs: true,
            cert_version: 4,
            height: Some(1),
            diff: Some(1.0),
            params: PearlMiningParams::default_arch(),
        };
        let (_job_tx, job_rx) = watch::channel(Some(bad_job));

        let exit_code = Arc::new(AtomicU32::new(0));
        let exit_code_cb = Arc::clone(&exit_code);
        run_single_gpu_loop(
            0,
            identity,
            backend,
            bundle,
            0,
            None,
            false,
            false,
            Arc::clone(&snapshot),
            pause_table,
            abort_fanout,
            shutdown,
            fleet,
            pw_shared,
            job_rx,
            current_job_gen,
            shared_chal_rx,
            wd,
            move |code| {
                exit_code_cb.store(code as u32, Ordering::SeqCst);
            },
        );

        let after = snapshot.load();
        assert_eq!(after.gpus[0].status, GpuLifecycleState::Retired);
        assert!(
            after.gpus[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("GPU jobprep failed")),
            "expected jobprep error on retired GPU, got {:?}",
            after.gpus[0].error
        );
        assert_eq!(exit_code.load(Ordering::SeqCst), EXIT_ALL_GPUS_RETIRED as u32);
    }

    #[test]
    fn devices_pci_allowlist_filters_gpus_deterministically() {
        let cli = CliOverrides {
            urls: Some(vec!["stratum+tcp://127.0.0.1:3333".into()]),
            user: Some("prl1qtest".into()),
            ..Default::default()
        };
        let ext = ExtendedCliOverrides {
            devices_pci: Some(vec!["09:00.0".into()]),
            ..Default::default()
        };
        let cfg = resolve_config_with_ext(&cli, Some(&ext), None, None, &EnvConfig::default())
            .expect("resolved config");
        let pci_match = PciBusId::parse("0000:09:00.0").unwrap();
        let pci_other = PciBusId::parse("0000:01:00.0").unwrap();
        assert!(gpu_selected_by_config(&cfg, 0, &pci_match));
        assert!(!gpu_selected_by_config(&cfg, 1, &pci_other));
    }

    #[test]
    fn expand_nonce_range_preserves_upper_16_bit_prefix_across_48_bit_wrap() {
        let prefix = (0x2A_u64 << 58) | (0x03_u64 << 56) | (0xBC_u64 << 48);
        let start = prefix | 0x0000_FFFF_FFFF_FFFE;
        let nonces = expand_nonce_range(start, 4);
        assert_eq!(
            nonces,
            vec![
                prefix | 0x0000_FFFF_FFFF_FFFE,
                prefix | 0x0000_FFFF_FFFF_FFFF,
                prefix,
                prefix | 1,
            ]
        );
    }

    #[tokio::test]
    async fn job_abort_watcher_signals_on_clean_jobs_and_job_clear() {
        let abort_fanout = Arc::new(AbortFanout::new());
        let cancel_slot = Box::new(AtomicU32::new(0));
        // SAFETY: `cancel_slot` remains pinned in heap memory until `unregister_gpu` below.
        unsafe {
            abort_fanout.register_pinned_ptr(0, (&*cancel_slot) as *const AtomicU32);
        }

        let current_job_gen = Arc::new(AtomicU64::new(0));
        let shutdown = Arc::new(AtomicBool::new(false));
        let (job_tx, job_rx) = watch::channel::<Option<ActiveJob>>(None);

        let watcher = spawn_job_abort_watcher(
            job_rx,
            Arc::clone(&abort_fanout),
            Arc::clone(&current_job_gen),
            Arc::clone(&shutdown),
        )
        .expect("watcher should spawn inside tokio runtime");

        tokio::task::yield_now().await;
        assert_eq!(cancel_slot.load(Ordering::Acquire), 0);

        // Non-clean job should update generation without triggering AbortFanout.
        let mut job1 = ActiveJob {
            job_generation: 1,
            job_id: "j1".into(),
            header_76b: [0x11; 76],
            target_be: [0xFF; 32],
            clean_jobs: false,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params: PearlMiningParams::default_arch(),
        };
        job_tx.send(Some(job1.clone())).unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(current_job_gen.load(Ordering::Acquire), 1);
        assert_eq!(cancel_slot.load(Ordering::Acquire), 0);

        // Clean job should bump cancel_epoch via AbortFanout.
        job1.job_generation = 2;
        job1.clean_jobs = true;
        job_tx.send(Some(job1)).unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(current_job_gen.load(Ordering::Acquire), 2);
        assert_eq!(cancel_slot.load(Ordering::Acquire), 1);

        // Job clear (`None`) should also bump cancel_epoch via AbortFanout.
        job_tx.send(None).unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(cancel_slot.load(Ordering::Acquire), 2);

        shutdown.store(true, Ordering::Release);
        watcher.abort();
        let _ = watcher.await;
        abort_fanout.unregister_gpu(0);
    }

    #[test]
    fn embedded_bundle_loads_and_verifies_when_self_contained_enabled() {
        let cuda = load_embedded_bundle(Vendor::Nvidia).expect("embedded CUDA bundle decode/verify");
        let hip = load_embedded_bundle(Vendor::Amd).expect("embedded HIP bundle decode/verify");
        #[cfg(not(feature = "self-contained"))]
        {
            assert!(cuda.is_none());
            assert!(hip.is_none());
        }
        #[cfg(feature = "self-contained")]
        {
            #[cfg(has_embedded_cuda_prlkb)]
            {
                let b = cuda.expect("expected embedded CUDA bundle");
                assert!(b.entries().iter().any(|e| e.vendor == Vendor::Nvidia));
            }
            #[cfg(has_embedded_hip_prlkb)]
            {
                let b = hip.expect("expected embedded HIP bundle");
                assert!(b.entries().iter().any(|e| e.vendor == Vendor::Amd));
            }
        }
    }
}
