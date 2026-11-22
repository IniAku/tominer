//! Dedicated off-stream `proof-worker` OS thread + bounded Rayon CPU `pow_ref` gate (Doc 05 §5).

pub mod frame;
pub mod prefix;
pub mod tail_patch;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use tominer_core::protocol::{
    ActiveJob, MatrixMerkleProof, PlainProof, VerifiedShare,
};
use tominer_core::types::PciBusId;
use tominer_hal::HitRecord;
use tracing::{debug, error, warn};

use crate::pow_ref::{verify_candidate, VerificationContext, VerifyError, ZeroCvCache};
use crate::proof::frame::{validate_frame_and_coords, FrozenNonceFrame};
use crate::proof::tail_patch::validate_tail_patch_bytes;

/// Default bounded candidate queue capacity per GPU (`64`).
pub const DEFAULT_PROOF_QUEUE_PER_GPU: usize = 64;

/// Default consecutive CPU `pow_ref` false-hit threshold before triggering recoverable `exit 72`.
pub const DEFAULT_MAX_COMPUTE_ERRORS: u32 = 3;

/// Configuration for [`ProofWorker`].
#[derive(Debug, Clone)]
pub struct ProofWorkerConfig {
    pub gpu_count: usize,
    pub queue_per_gpu: usize,
    pub max_compute_errors: u32,
    pub send_stales: bool,
    pub rayon_threads: Option<usize>,
}

impl Default for ProofWorkerConfig {
    fn default() -> Self {
        Self {
            gpu_count: 1,
            queue_per_gpu: DEFAULT_PROOF_QUEUE_PER_GPU,
            max_compute_errors: DEFAULT_MAX_COMPUTE_ERRORS,
            send_stales: false,
            rayon_threads: None,
        }
    }
}

/// Candidate GPU hit forwarded off-stream from a GPU polling thread to `proof-worker`.
#[derive(Debug, Clone)]
pub struct CandidateHit {
    pub gpu_index: u32,
    pub pci_bus_id: PciBusId,
    pub job: Arc<ActiveJob>,
    pub frame: Arc<FrozenNonceFrame>,
    pub zero_cv_cache: Arc<ZeroCvCache>,
    pub hit_record: HitRecord,
    pub matrix_proof: MatrixMerkleProof,
    pub raw_tail: Vec<u8>,
    pub reported_hs: f64,
}

/// Events emitted by `proof-worker` back to the daemon / telemetry layer.
#[derive(Debug, Clone)]
pub enum ProofWorkerEvent {
    /// Candidate passed frame, tail-patch, and bit-exact CPU `pow_ref` verification.
    Verified(Box<VerifiedShare>),
    /// Candidate was superseded before verification (when `--send-stales` is false).
    StaleDropped {
        gpu_index: u32,
        job_id: String,
        job_generation: u64,
    },
    /// Candidate failed CPU `pow_ref` gate (device false hit dropped before network).
    ComputeError {
        gpu_index: u32,
        pci_bus_id: PciBusId,
        consecutive: u32,
        error: String,
    },
    /// Consecutive compute errors reached `max_compute_errors` -> trigger recoverable `exit 72`.
    FaultEscalation {
        gpu_index: u32,
        pci_bus_id: PciBusId,
        consecutive: u32,
    },
}

/// Non-blocking candidate sender type passed from `ProofWorker::sender()` to GPU threads.
pub type CandidateSender = Sender<CandidateHit>;

/// Handle to the dedicated `tominer-proof-wrk` OS thread.
pub struct ProofWorker {
    tx: Option<Sender<CandidateHit>>,
    join: Option<JoinHandle<()>>,
}

impl ProofWorker {
    /// Spawns the dedicated `tominer-proof-wrk` OS thread backed by a bounded Rayon pool
    /// (`clamp(num_cpus / 2, 1, 8)`).
    pub fn spawn<F>(
        config: ProofWorkerConfig,
        current_job_gen: Arc<AtomicU64>,
        on_event: F,
    ) -> std::io::Result<Self>
    where
        F: Fn(ProofWorkerEvent) + Send + Sync + 'static,
    {
        let capacity = config
            .gpu_count
            .max(1)
            .saturating_mul(config.queue_per_gpu.max(1));
        let (tx, rx) = bounded::<CandidateHit>(capacity);

        let default_threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(1, 8))
            .unwrap_or(2);
        let num_threads = config
            .rayon_threads
            .unwrap_or(default_threads)
            .clamp(1, 8);

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|i| format!("tominer-powref-{i}"))
            .build()
            .map_err(std::io::Error::other)?;

        let on_event = Arc::new(on_event);
        let join = thread::Builder::new()
            .name("tominer-proof-wrk".to_string())
            .spawn(move || {
                run_proof_worker_loop(rx, pool, current_job_gen, config, on_event);
            })?;

        Ok(Self {
            tx: Some(tx),
            join: Some(join),
        })
    }

    /// Returns a cloneable non-blocking sender for GPU polling threads.
    pub fn sender(&self) -> Option<Sender<CandidateHit>> {
        self.tx.clone()
    }

    /// Non-blocking enqueue from the GPU hot path (`try_send`, zero stream stall).
    pub fn try_submit_candidate(
        &self,
        hit: CandidateHit,
    ) -> Result<(), Box<TrySendError<CandidateHit>>> {
        match &self.tx {
            Some(tx) => tx.try_send(hit).map_err(Box::new),
            None => Err(Box::new(TrySendError::Disconnected(hit))),
        }
    }

    /// Gracefully closes the channel and waits for in-flight proofs to drain.
    pub fn shutdown(mut self) {
        self.tx.take();
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ProofWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

fn run_proof_worker_loop<F>(
    rx: Receiver<CandidateHit>,
    pool: rayon::ThreadPool,
    current_job_gen: Arc<AtomicU64>,
    config: ProofWorkerConfig,
    on_event: Arc<F>,
) where
    F: Fn(ProofWorkerEvent) + Send + Sync + 'static,
{
    let mut consecutive_errors: HashMap<u32, u32> = HashMap::new();

    while let Ok(cand) = rx.recv() {
        // Checkpoint 1: Drop superseded jobs before spending CPU cycles on pow_ref.
        let active_gen = current_job_gen.load(Ordering::Acquire);
        if !config.send_stales && active_gen > 0 && cand.hit_record.job_gen < active_gen {
            debug!(
                gpu = cand.gpu_index,
                job_id = %cand.job.job_id,
                hit_gen = cand.hit_record.job_gen,
                active_gen,
                "dropped stale candidate for superseded job"
            );
            on_event(ProofWorkerEvent::StaleDropped {
                gpu_index: cand.gpu_index,
                job_id: cand.job.job_id.clone(),
                job_generation: cand.hit_record.job_gen,
            });
            continue;
        }

        let checker_coords = vec![(cand.hit_record.tile_row, cand.hit_record.tile_col)];
        if let Err(err) =
            validate_frame_and_coords(&cand.frame, cand.hit_record.job_gen, &checker_coords)
        {
            handle_compute_error(
                &mut consecutive_errors,
                &config,
                &cand,
                &err.to_string(),
                &*on_event,
            );
            continue;
        }

        if let Err(err) = validate_tail_patch_bytes(&cand.raw_tail) {
            handle_compute_error(
                &mut consecutive_errors,
                &config,
                &cand,
                &err.to_string(),
                &*on_event,
            );
            continue;
        }

        let proof = PlainProof {
            header_hash: cand.frame.header_hash,
            nonce: cand.hit_record.nonce,
            matrix_proof: cand.matrix_proof.clone(),
            checker_coords,
            raw_tail: cand.raw_tail.clone(),
            ticket_digest: cand.hit_record.ticket_digest,
        };

        let verify_res = pool.install(|| {
            let ctx = VerificationContext::OnDemand {
                root_a: cand.frame.root_a,
                root_b: cand.frame.root_b,
                zero_cv_cache: &cand.zero_cv_cache,
            };
            verify_candidate(&cand.job, &proof, &ctx, Some(&cand.hit_record.sample_words))
        });

        match verify_res {
            Ok(()) => {
                consecutive_errors.insert(cand.gpu_index, 0);
                on_event(ProofWorkerEvent::Verified(Box::new(VerifiedShare {
                    pci_bus_id: cand.pci_bus_id,
                    job_id: cand.job.job_id.clone(),
                    job_generation: cand.hit_record.job_gen,
                    plain_proof: proof,
                    reported_hs: cand.reported_hs,
                })));
            }
            Err(err) => {
                log_pow_ref_rejection(&cand, &err);
                handle_compute_error(
                    &mut consecutive_errors,
                    &config,
                    &cand,
                    &err.to_string(),
                    &*on_event,
                );
            }
        }
    }
}

fn log_pow_ref_rejection(cand: &CandidateHit, err: &VerifyError) {
    match err {
        VerifyError::TranscriptMismatch {
            row,
            col,
            word_idx,
            gpu_word,
            cpu_word,
        } => {
            error!(
                gpu = cand.gpu_index,
                pci = %cand.pci_bus_id,
                job_id = %cand.job.job_id,
                nonce = format_args!("0x{:016x}", cand.hit_record.nonce),
                row,
                col,
                word = word_idx,
                gpu_val = format_args!("0x{:08x}", *gpu_word as u32),
                cpu_val = format_args!("0x{:08x}", *cpu_word as u32),
                hint = "check core/voltage stability or memory thermals",
                "local pow_ref gate rejected device false hit before submission"
            );
        }
        VerifyError::DigestMismatch {
            gpu_digest,
            cpu_digest,
        } => {
            error!(
                gpu = cand.gpu_index,
                pci = %cand.pci_bus_id,
                job_id = %cand.job.job_id,
                nonce = format_args!("0x{:016x}", cand.hit_record.nonce),
                gpu_digest = %hex::encode(gpu_digest),
                cpu_digest = %hex::encode(cpu_digest),
                hint = "check core/voltage stability or memory thermals",
                "local pow_ref gate rejected device false hit before submission"
            );
        }
        other => {
            error!(
                gpu = cand.gpu_index,
                pci = %cand.pci_bus_id,
                job_id = %cand.job.job_id,
                nonce = format_args!("0x{:016x}", cand.hit_record.nonce),
                error = %other,
                "local pow_ref gate rejected device false hit before submission"
            );
        }
    }
}

fn handle_compute_error<F>(
    consecutive_errors: &mut HashMap<u32, u32>,
    config: &ProofWorkerConfig,
    cand: &CandidateHit,
    err_str: &str,
    on_event: &F,
) where
    F: Fn(ProofWorkerEvent),
{
    let entry = consecutive_errors.entry(cand.gpu_index).or_insert(0);
    *entry = entry.saturating_add(1);
    let consecutive = *entry;

    on_event(ProofWorkerEvent::ComputeError {
        gpu_index: cand.gpu_index,
        pci_bus_id: cand.pci_bus_id.clone(),
        consecutive,
        error: err_str.to_string(),
    });

    if config.max_compute_errors > 0 && consecutive >= config.max_compute_errors {
        warn!(
            gpu = cand.gpu_index,
            pci = %cand.pci_bus_id,
            consecutive,
            threshold = config.max_compute_errors,
            "consecutive CPU pow_ref compute errors reached threshold; escalating recoverable GPU fault (exit 72)"
        );
        on_event(ProofWorkerEvent::FaultEscalation {
            gpu_index: cand.gpu_index,
            pci_bus_id: cand.pci_bus_id.clone(),
            consecutive,
        });
    }
}
