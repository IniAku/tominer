//! Overflow-checked `u128` work accounting, freeze-watchdog heartbeat, and continuous-time
//! pause-aware multi-window EWMA (`10s`, `1m`, `15m`, `1h`, `6h`) hashrate meter (Doc 05 §6).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use thiserror::Error;

const TAU_1M_SECS: f64 = 60.0;
const TAU_15M_SECS: f64 = 900.0;
const TAU_1H_SECS: f64 = 3_600.0;
const TAU_6H_SECS: f64 = 21_600.0;
const INSTANT_WINDOW: Duration = Duration::from_secs(10);

/// Error returned if a corrupt device counter would overflow `u128` work accumulation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MeterOverflowError {
    #[error("completed-tile work product overflow: tiles={tiles} * work_per_tile={work_per_tile}")]
    ProductOverflow { tiles: u64, work_per_tile: u64 },

    #[error("total_hashes u128 accumulation overflow")]
    TotalOverflow,
}

/// Atomic telemetry snapshot exported to `tominer-api`, `tominer-hwmon`, and console status.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuMeterSnapshot {
    pub hashrate_instant_hs: f64,
    pub hashrate_1m_hs: f64,
    pub hashrate_15m_hs: f64,
    pub hashrate_1h_hs: f64,
    pub hashrate_6h_hs: f64,
    pub total_hashes: u128,
    pub completed_slices: u64,
    pub completed_tiles: u64,
    pub avg_slice_ms: f64,
    pub accepted_shares: u64,
    pub rejected_shares: u64,
    pub stale_dropped_local: u64,
    pub stale_submitted: u64,
    pub compute_errors: u64,
    pub consecutive_compute_errors: u32,
    pub last_progress_secs_ago: u64,
}

#[derive(Debug, Clone, Copy)]
struct EwmaWindow {
    tau_secs: f64,
    raw_value: f64,
    active_secs: f64,
}

impl EwmaWindow {
    const fn new(tau_secs: f64) -> Self {
        Self {
            tau_secs,
            raw_value: 0.0,
            active_secs: 0.0,
        }
    }

    fn update(&mut self, rate_hs: f64, dt_secs: f64) {
        if dt_secs <= 0.0 || !rate_hs.is_finite() {
            return;
        }
        let alpha = 1.0 - (-dt_secs / self.tau_secs).exp();
        self.raw_value = (1.0 - alpha) * self.raw_value + alpha * rate_hs;
        self.active_secs += dt_secs;
    }

    /// Cold-start bias-corrected EWMA rate in `H/s`.
    fn value(&self) -> f64 {
        if self.active_secs <= 0.0 {
            return 0.0;
        }
        let bias = 1.0 - (-self.active_secs / self.tau_secs).exp();
        if bias <= 1e-12 {
            self.raw_value
        } else {
            self.raw_value / bias
        }
    }
}

/// Per-GPU overflow-checked work and pause-aware EWMA hashrate meter.
#[derive(Debug)]
pub struct GpuHashrateMeter {
    total_hashes: u128,
    completed_slices: u64,
    completed_tiles: u64,
    total_slice_ms: f64,
    accepted_shares: u64,
    rejected_shares: u64,
    stale_dropped_local: u64,
    stale_submitted: u64,
    compute_errors: u64,
    consecutive_compute_errors: u32,
    paused: bool,
    instant_ring: VecDeque<(Instant, u128, Duration)>,
    ewma_1m: EwmaWindow,
    ewma_15m: EwmaWindow,
    ewma_1h: EwmaWindow,
    ewma_6h: EwmaWindow,
    last_progress_epoch_ms: AtomicU64,
}

impl Default for GpuHashrateMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuHashrateMeter {
    pub fn new() -> Self {
        Self {
            total_hashes: 0,
            completed_slices: 0,
            completed_tiles: 0,
            total_slice_ms: 0.0,
            accepted_shares: 0,
            rejected_shares: 0,
            stale_dropped_local: 0,
            stale_submitted: 0,
            compute_errors: 0,
            consecutive_compute_errors: 0,
            paused: false,
            instant_ring: VecDeque::new(),
            ewma_1m: EwmaWindow::new(TAU_1M_SECS),
            ewma_15m: EwmaWindow::new(TAU_15M_SECS),
            ewma_1h: EwmaWindow::new(TAU_1H_SECS),
            ewma_6h: EwmaWindow::new(TAU_6H_SECS),
            last_progress_epoch_ms: AtomicU64::new(now_epoch_ms()),
        }
    }

    /// Updates pause state; while paused, instant rate reports `0.0` and EWMA decay freezes.
    pub fn set_paused(&mut self, paused: bool) {
        if paused && !self.paused {
            self.instant_ring.clear();
        }
        self.paused = paused;
        if !paused {
            self.last_progress_epoch_ms
                .store(now_epoch_ms(), Ordering::Release);
        }
    }

    /// Records a completed GPU slice using strict overflow-checked `u128` arithmetic.
    pub fn record_slice(
        &mut self,
        completed_tiles: u64,
        work_units_per_tile: u64,
        slice_duration: Duration,
    ) -> Result<(), MeterOverflowError> {
        let delta_work = u128::from(completed_tiles)
            .checked_mul(u128::from(work_units_per_tile))
            .ok_or(MeterOverflowError::ProductOverflow {
                tiles: completed_tiles,
                work_per_tile: work_units_per_tile,
            })?;

        self.total_hashes = self
            .total_hashes
            .checked_add(delta_work)
            .ok_or(MeterOverflowError::TotalOverflow)?;
        self.completed_slices = self.completed_slices.saturating_add(1);
        self.completed_tiles = self.completed_tiles.saturating_add(completed_tiles);

        let dt_secs = slice_duration.as_secs_f64();
        self.total_slice_ms += dt_secs * 1_000.0;

        if delta_work > 0 {
            self.last_progress_epoch_ms
                .store(now_epoch_ms(), Ordering::Release);
        }

        if !self.paused && dt_secs > 0.0 {
            let now = Instant::now();
            self.instant_ring.push_back((now, delta_work, slice_duration));
            while let Some((ts, _, _)) = self.instant_ring.front() {
                if now.saturating_duration_since(*ts) > INSTANT_WINDOW {
                    self.instant_ring.pop_front();
                } else {
                    break;
                }
            }

            let inst_rate = (delta_work as f64) / dt_secs;
            self.ewma_1m.update(inst_rate, dt_secs);
            self.ewma_15m.update(inst_rate, dt_secs);
            self.ewma_1h.update(inst_rate, dt_secs);
            self.ewma_6h.update(inst_rate, dt_secs);
        }

        Ok(())
    }

    pub fn record_accepted_share(&mut self) {
        self.accepted_shares = self.accepted_shares.saturating_add(1);
        self.consecutive_compute_errors = 0;
    }

    pub fn record_rejected_share(&mut self) {
        self.rejected_shares = self.rejected_shares.saturating_add(1);
    }

    pub fn record_stale_dropped(&mut self) {
        self.stale_dropped_local = self.stale_dropped_local.saturating_add(1);
    }

    pub fn record_stale_submitted(&mut self) {
        self.stale_submitted = self.stale_submitted.saturating_add(1);
    }

    pub fn record_compute_error(&mut self) {
        self.compute_errors = self.compute_errors.saturating_add(1);
        self.consecutive_compute_errors = self.consecutive_compute_errors.saturating_add(1);
    }

    /// Returns the freeze-watchdog heartbeat timestamp in Unix epoch milliseconds.
    pub fn last_progress_epoch_ms(&self) -> u64 {
        self.last_progress_epoch_ms.load(Ordering::Acquire)
    }

    /// Returns seconds elapsed since the last strictly positive GPU work delta.
    pub fn secs_since_last_progress(&self) -> u64 {
        let now = now_epoch_ms();
        let last = self.last_progress_epoch_ms();
        now.saturating_sub(last) / 1_000
    }

    /// Captures a consistent telemetry snapshot.
    pub fn snapshot(&self) -> GpuMeterSnapshot {
        let hashrate_instant_hs = if self.paused || self.instant_ring.is_empty() {
            0.0
        } else {
            let mut work_sum = 0u128;
            let mut dur_sum = 0.0f64;
            for &(_, w, d) in &self.instant_ring {
                work_sum = work_sum.saturating_add(w);
                dur_sum += d.as_secs_f64();
            }
            if dur_sum > 0.0 {
                (work_sum as f64) / dur_sum
            } else {
                0.0
            }
        };

        let avg_slice_ms = if self.completed_slices > 0 {
            self.total_slice_ms / (self.completed_slices as f64)
        } else {
            0.0
        };

        GpuMeterSnapshot {
            hashrate_instant_hs,
            hashrate_1m_hs: self.ewma_1m.value(),
            hashrate_15m_hs: self.ewma_15m.value(),
            hashrate_1h_hs: self.ewma_1h.value(),
            hashrate_6h_hs: self.ewma_6h.value(),
            total_hashes: self.total_hashes,
            completed_slices: self.completed_slices,
            completed_tiles: self.completed_tiles,
            avg_slice_ms,
            accepted_shares: self.accepted_shares,
            rejected_shares: self.rejected_shares,
            stale_dropped_local: self.stale_dropped_local,
            stale_submitted: self.stale_submitted,
            compute_errors: self.compute_errors,
            consecutive_compute_errors: self.consecutive_compute_errors,
            last_progress_secs_ago: self.secs_since_last_progress(),
        }
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
