//! Multi-GPU job distribution (`watch`), lock-free `AbortFanout`, disjoint 64-bit nonce
//! partitioning, PSU ramp-up stagger, pause-mask coordination, and stale policy (Doc 05 §3).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use rand::RngCore;
use tokio::sync::watch;
use tominer_core::pause_mask::PauseMask;
use tominer_core::protocol::ActiveJob;

/// Environment variable allowing deterministic `session_salt` override for benchmarks & CI tests.
pub const ENV_NONCE_SEED: &str = "TOMINER_NONCE_SEED";

/// Maximum supported GPU slots in the 6-bit `pci_slot` nonce header (`0..64`).
pub const MAX_NONCE_SLOTS: u8 = 64;

/// Default grace window for `--send-stales=true` (`5 s`).
pub const DEFAULT_STALE_GRACE_WINDOW: Duration = Duration::from_secs(5);

enum CancelTarget {
    /// Host-pinned coherent GPU pointer (owned by `ExecutionGraph` / `PinnedBuf`).
    RawPinned(*const AtomicU32),
    /// Shared Rust atomic (for mock backends and unit tests).
    Shared(Arc<AtomicU32>),
}

// SAFETY: `RawPinned` points to a coherent host-pinned `AtomicU32` that remains valid until
// unregistered via `AbortFanout::unregister_gpu` prior to freeing the pinned buffer.
unsafe impl Send for CancelTarget {}
// SAFETY: All accesses through `RawPinned` are lock-free `AtomicU32::fetch_add` operations.
unsafe impl Sync for CancelTarget {}

struct RegisteredSlot {
    gpu_index: u32,
    target: CancelTarget,
}

/// Lock-free cancellation fanout table broadcasting `cancel_epoch` increments to GPU contexts.
#[derive(Default)]
pub struct AbortFanout {
    slots: RwLock<Vec<RegisteredSlot>>,
    global_epoch: AtomicU32,
}

impl AbortFanout {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a GPU's coherent host-pinned `cancel_epoch` pointer.
    ///
    /// # Safety
    /// `ptr` must point to a valid, properly aligned `AtomicU32` that remains live until
    /// `unregister_gpu(gpu_index)` is called or this `AbortFanout` is dropped.
    pub unsafe fn register_pinned_ptr(&self, gpu_index: u32, ptr: *const AtomicU32) {
        if let Ok(mut guard) = self.slots.write() {
            guard.retain(|s| s.gpu_index != gpu_index);
            guard.push(RegisteredSlot {
                gpu_index,
                target: CancelTarget::RawPinned(ptr),
            });
        }
    }

    /// Registers a safe `Arc<AtomicU32>` cancel epoch slot (useful for tests & mock devices).
    pub fn register_shared(&self, gpu_index: u32, epoch: Arc<AtomicU32>) {
        if let Ok(mut guard) = self.slots.write() {
            guard.retain(|s| s.gpu_index != gpu_index);
            guard.push(RegisteredSlot {
                gpu_index,
                target: CancelTarget::Shared(epoch),
            });
        }
    }

    /// Removes a GPU's cancel epoch slot before freeing its pinned buffer.
    pub fn unregister_gpu(&self, gpu_index: u32) {
        if let Ok(mut guard) = self.slots.write() {
            guard.retain(|s| s.gpu_index != gpu_index);
        }
    }

    /// Increments `cancel_epoch` on every registered GPU with `Ordering::Release`.
    pub fn signal_all(&self) -> u32 {
        let next = self.global_epoch.fetch_add(1, Ordering::Release) + 1;
        if let Ok(guard) = self.slots.read() {
            for slot in guard.iter() {
                bump_target(&slot.target);
            }
        }
        next
    }

    /// Increments `cancel_epoch` on a single GPU (used for single-GPU `pearl.challenge` preemption).
    pub fn signal_gpu(&self, gpu_index: u32) {
        if let Ok(guard) = self.slots.read() {
            for slot in guard.iter() {
                if slot.gpu_index == gpu_index {
                    bump_target(&slot.target);
                }
            }
        }
    }

    /// Returns the monotonic global cancel epoch counter.
    pub fn current_global_epoch(&self) -> u32 {
        self.global_epoch.load(Ordering::Acquire)
    }
}

fn bump_target(target: &CancelTarget) {
    match target {
        CancelTarget::RawPinned(ptr) => {
            if !ptr.is_null() {
                // SAFETY: Caller registered a valid, aligned, live `AtomicU32` pointer.
                unsafe {
                    (*(*ptr)).fetch_add(1, Ordering::Release);
                }
            }
        }
        CancelTarget::Shared(arc) => {
            arc.fetch_add(1, Ordering::Release);
        }
    }
}

/// Disjoint 64-bit nonce partitioner:
/// `[pci_slot:6 | epoch:2 | session_salt:8 | monotonic_gpu_nonce_counter:48]`.
#[derive(Debug, Clone)]
pub struct NoncePartition {
    prefix_bits: u64,
    counter: u64,
}

const COUNTER_MASK_48: u64 = (1u64 << 48) - 1;

impl NoncePartition {
    /// Creates a disjoint partition for `(pci_slot, restart_epoch, session_salt)`.
    pub const fn new(pci_slot: u8, restart_epoch: u8, session_salt: u8) -> Self {
        let slot = (pci_slot as u64) & 0x3F;
        let epoch = (restart_epoch as u64) & 0x03;
        let salt = session_salt as u64;
        let prefix_bits = (slot << 58) | (epoch << 56) | (salt << 48);
        Self {
            prefix_bits,
            counter: 0,
        }
    }

    /// Resolves the 8-bit `session_salt` from `TOMINER_NONCE_SEED` (if set) or OS CSPRNG.
    pub fn resolve_session_salt() -> u8 {
        if let Ok(val) = std::env::var(ENV_NONCE_SEED) {
            if let Ok(parsed) = val.trim().parse::<u64>() {
                return (parsed & 0xFF) as u8;
            }
            let hash = blake3::hash(val.as_bytes());
            return hash.as_bytes()[0];
        }
        let mut buf = [0u8; 1];
        rand::thread_rng().fill_bytes(&mut buf);
        buf[0]
    }

    /// Resets the 48-bit monotonic counter to `0` for a new `job_id`.
    pub fn reset_for_new_job(&mut self) {
        self.counter = 0;
    }

    /// Allocates the next contiguous range of `count` nonces within this GPU's disjoint 48-bit space.
    pub fn next_range(&mut self, count: u64) -> u64 {
        let start = self.prefix_bits | (self.counter & COUNTER_MASK_48);
        self.counter = self.counter.wrapping_add(count) & COUNTER_MASK_48;
        start
    }

    /// Extracts `(pci_slot, epoch, session_salt, counter)` from an encoded 64-bit nonce.
    pub const fn decode(nonce: u64) -> (u8, u8, u8, u64) {
        let slot = ((nonce >> 58) & 0x3F) as u8;
        let epoch = ((nonce >> 56) & 0x03) as u8;
        let salt = ((nonce >> 48) & 0xFF) as u8;
        let ctr = nonce & COUNTER_MASK_48;
        (slot, epoch, salt, ctr)
    }
}

/// Broadcasts validated [`ActiveJob`]s over a lock-free `tokio::sync::watch` channel and
/// triggers [`AbortFanout::signal_all`] on `clean_jobs = true`.
pub struct JobDispatcher {
    tx: watch::Sender<Option<Arc<ActiveJob>>>,
    current_job_gen: Arc<AtomicU64>,
    abort_fanout: Arc<AbortFanout>,
}

impl JobDispatcher {
    pub fn new(abort_fanout: Arc<AbortFanout>) -> (Self, watch::Receiver<Option<Arc<ActiveJob>>>) {
        let (tx, rx) = watch::channel(None);
        let dispatcher = Self {
            tx,
            current_job_gen: Arc::new(AtomicU64::new(0)),
            abort_fanout,
        };
        (dispatcher, rx)
    }

    /// Publishes a new job; if `job.clean_jobs` is true, immediately cancels in-flight slices.
    pub fn publish(&self, job: ActiveJob) {
        let clean = job.clean_jobs;
        let gen = job.job_generation;
        self.current_job_gen.store(gen, Ordering::Release);
        let _ = self.tx.send(Some(Arc::new(job)));
        if clean {
            self.abort_fanout.signal_all();
        }
    }

    /// Clears the active job (e.g. on pool disconnect) and cancels all in-flight GPU slices.
    pub fn clear_job(&self) {
        let _ = self.tx.send(None);
        self.abort_fanout.signal_all();
    }

    pub fn subscribe(&self) -> watch::Receiver<Option<Arc<ActiveJob>>> {
        self.tx.subscribe()
    }

    pub fn current_job_gen(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.current_job_gen)
    }

    pub fn abort_fanout(&self) -> Arc<AbortFanout> {
        Arc::clone(&self.abort_fanout)
    }
}

/// Stale share decision policy (`--send-stales=false` local drop default vs `5 s` grace window).
#[derive(Debug, Clone, Copy)]
pub struct StalePolicy {
    pub send_stales: bool,
    pub grace_window: Duration,
}

impl Default for StalePolicy {
    fn default() -> Self {
        Self {
            send_stales: false,
            grace_window: DEFAULT_STALE_GRACE_WINDOW,
        }
    }
}

impl StalePolicy {
    /// Returns `true` if a share for `hit_job_gen` should be dropped as stale.
    pub fn should_drop(
        &self,
        hit_job_gen: u64,
        current_job_gen: u64,
        last_rotation: Option<Instant>,
    ) -> bool {
        if hit_job_gen >= current_job_gen {
            return false;
        }
        if !self.send_stales {
            return true;
        }
        // Only allow the immediately preceding job within the bounded grace window.
        if hit_job_gen + 1 != current_job_gen {
            return true;
        }
        match last_rotation {
            Some(ts) => ts.elapsed() > self.grace_window,
            None => true,
        }
    }
}

/// Helper computing the sequential startup delay for `--enable-workers-ramp-up`.
pub const fn ramp_up_delay_for_gpu(
    enabled: bool,
    gpu_ordinal: usize,
    delay_secs: u64,
) -> Duration {
    if !enabled || gpu_ordinal == 0 {
        Duration::ZERO
    } else {
        Duration::from_secs(delay_secs.saturating_mul(gpu_ordinal as u64))
    }
}

/// Checks whether a GPU should pause based on its ORed `thermal | schedule | api` [`PauseMask`].
#[inline]
pub fn is_gpu_paused(mask: &PauseMask) -> bool {
    mask.is_paused()
}
