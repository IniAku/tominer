//! Off-hot-loop `PlainProof` verification worker and Rayon CPU `pow_ref` submission gate.

pub mod frame;
pub mod tail_patch;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use thiserror::Error;
use tominer_core::protocol::{ActiveJob, PlainProof, VerifiedShare};
use tominer_core::types::PciBusId;
use tominer_hal::HitRecord;
use tracing::{debug, warn};

use crate::pow_ref::{verify_plain_proof, VerifyError};
use crate::scheduler::StalePolicy;

pub use frame::FrozenNonceFrame;
pub use tail_patch::{decode_plain_proof_wire, encode_plain_proof_wire, MAX_COMPRESSED_PROOF_BYTES};

/// Default bounded capacity of the async GPU->CPU `CandidateHit` verification channel.
pub const DEFAULT_CANDIDATE_QUEUE_CAP: usize = 256;

/// Verifies a [`PlainProof`] against `job` and optional GPU `sample_words` via Rayon CPU `pow_ref`.
pub fn verify_candidate(
    job: &ActiveJob,
    proof: &PlainProof,
    expected_sample_words: Option<&[i32; 8]>,
) -> Result<[u8; 32], VerifyError> {
    verify_plain_proof(job, proof, expected_sample_words)
}

/// Configuration for [`ProofWorker`].
#[derive(Debug, Clone)]
pub struct ProofWorkerConfig {
    pub queue_capacity: usize,
    pub stale_policy: StalePolicy,
}

impl Default for ProofWorkerConfig {
    fn default() -> Self {
        Self {
            queue_capacity: DEFAULT_CANDIDATE_QUEUE_CAP,
            stale_policy: StalePolicy::default(),
        }
    }
}

/// Candidate hit forwarded from GPU slice completion off the hot loop to [`ProofWorker`].
#[derive(Debug, Clone)]
pub struct CandidateHit {
    pub gpu_index: u32,
    pub pci_bus_id: PciBusId,
    pub job: Arc<ActiveJob>,
    pub frame: Arc<FrozenNonceFrame>,
    pub hit_record: HitRecord,
    pub plain_proof: PlainProof,
    pub reported_hs: f64,
}

/// Outcome event emitted by [`ProofWorker`] to the pool submission bridge.
#[derive(Debug, Clone)]
pub enum ProofWorkerEvent {
    Verified(Box<VerifiedShare>),
    StaleDropped {
        gpu_index: u32,
        job_id: String,
        job_generation: u64,
        nonce: u64,
    },
    PowRefMismatch {
        gpu_index: u32,
        pci_bus_id: PciBusId,
        job_id: String,
        nonce: u64,
        detail: String,
    },
}

/// Errors while submitting a candidate hit to [`ProofWorker`].
#[derive(Debug, Error)]
pub enum ProofSubmitError {
    #[error("proof worker candidate queue is full")]
    QueueFull,

    #[error("proof worker thread has shut down")]
    Closed,
}

/// Dedicated background thread executing CPU `pow_ref` verification on candidate hits
/// before releasing verified shares to `tominer-stratum::share_writer`.
pub struct ProofWorker {
    tx: Option<mpsc::SyncSender<CandidateHit>>,
    join: Option<JoinHandle<()>>,
}

impl ProofWorker {
    /// Spawns the `proof-worker` OS thread.
    pub fn spawn<F>(
        config: ProofWorkerConfig,
        current_job_gen: Arc<AtomicU64>,
        on_event: F,
    ) -> std::io::Result<Self>
    where
        F: FnMut(ProofWorkerEvent) + Send + 'static,
    {
        let cap = config.queue_capacity.max(1);
        let (tx, rx) = mpsc::sync_channel::<CandidateHit>(cap);
        let handle = thread::Builder::new()
            .name("proof-worker".to_string())
            .spawn(move || run_proof_worker(rx, config.stale_policy, current_job_gen, on_event))?;

        Ok(Self {
            tx: Some(tx),
            join: Some(handle),
        })
    }

    /// Non-blocking enqueue of a GPU candidate hit. Never stalls a GPU worker stream.
    pub fn try_submit_candidate(&self, hit: CandidateHit) -> Result<(), ProofSubmitError> {
        let Some(ref tx) = self.tx else {
            return Err(ProofSubmitError::Closed);
        };
        tx.try_send(hit).map_err(|e| match e {
            mpsc::TrySendError::Full(_) => ProofSubmitError::QueueFull,
            mpsc::TrySendError::Disconnected(_) => ProofSubmitError::Closed,
        })
    }

    /// Closes the candidate queue and joins the background verification thread.
    pub fn shutdown(mut self) {
        self.tx.take();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ProofWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn run_proof_worker<F>(
    rx: mpsc::Receiver<CandidateHit>,
    stale_policy: StalePolicy,
    current_job_gen: Arc<AtomicU64>,
    mut on_event: F,
) where
    F: FnMut(ProofWorkerEvent),
{
    let mut last_seen_gen = 0u64;
    let mut last_rotation: Option<Instant> = None;

    while let Ok(hit) = rx.recv() {
        let active_gen = current_job_gen.load(Ordering::Acquire);
        if active_gen > last_seen_gen {
            if last_seen_gen != 0 {
                last_rotation = Some(Instant::now());
            }
            last_seen_gen = active_gen;
        }

        if stale_policy.should_drop(hit.frame.job_generation, active_gen, last_rotation) {
            debug!(
                gpu = hit.gpu_index,
                job_id = %hit.frame.job_id,
                hit_gen = hit.frame.job_generation,
                active_gen,
                "dropping stale candidate hit prior to proof assembly"
            );
            on_event(ProofWorkerEvent::StaleDropped {
                gpu_index: hit.gpu_index,
                job_id: hit.frame.job_id.clone(),
                job_generation: hit.frame.job_generation,
                nonce: hit.hit_record.nonce,
            });
            continue;
        }

        match verify_plain_proof(
            &hit.job,
            &hit.plain_proof,
            Some(&hit.hit_record.sample_words),
        ) {
            Ok(_digest) => {
                on_event(ProofWorkerEvent::Verified(Box::new(VerifiedShare {
                    pci_bus_id: hit.pci_bus_id.clone(),
                    job_id: hit.frame.job_id.clone(),
                    job_generation: hit.frame.job_generation,
                    plain_proof: hit.plain_proof,
                    reported_hs: hit.reported_hs,
                })));
            }
            Err(err) => {
                warn!(
                    gpu = hit.gpu_index,
                    pci = %hit.pci_bus_id,
                    job_id = %hit.frame.job_id,
                    nonce = format!("0x{:016x}", hit.hit_record.nonce),
                    row = hit.hit_record.tile_row,
                    col = hit.hit_record.tile_col,
                    error = %err,
                    "CPU pow_ref verification gate rejected GPU candidate"
                );
                on_event(ProofWorkerEvent::PowRefMismatch {
                    gpu_index: hit.gpu_index,
                    pci_bus_id: hit.pci_bus_id.clone(),
                    job_id: hit.frame.job_id.clone(),
                    nonce: hit.hit_record.nonce,
                    detail: err.to_string(),
                });
            }
        }
    }
}

/// Utility enforcing monotonic bounded wait before giving up on a drain.
#[allow(dead_code)]
fn _bounded_wait_hint() -> Duration {
    Duration::from_millis(5)
}
