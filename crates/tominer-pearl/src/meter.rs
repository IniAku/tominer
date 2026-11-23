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

/// Opt-in `--iter-profile` per-stage GPU iteration timing averages (`ms`) and hit counts.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct IterProfileStats {
    pub samples: u64,
    pub prep_ms: f64,
    pub gemm_ms: f64,
    pub d2h_ms: f64,
    pub sync_wait_ms: f64,
    pub blake3_hits: u64,
}

/// Atomic telemetry snapshot exported to `tominer-api`, `tominer-hwmon`, and console status.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuMeterSnapshot {
    pub hashrate_instant_hs: f64,
    pub hashrate_1m_hs: f64,
    pub hashrate_15m_hs: f64,
    pub hashrate_1h_hs: f64,
    pub hashrate_6h_hs: f64,
    pub nonces_per_sec: f64,
    pub total_hashes: u128,
    pub completed_slices: u64,
    pub completed_tiles: u64,
    pub avg_slice_ms: f64,
    pub iter_profile: Option<IterProfileStats>,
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
    work_per_nonce: u128,
    iter_profile_enabled: bool,
    prof_samples: u64,
    prof_prep_ms_sum: f64,
    prof_gemm_ms_sum: f64,
    prof_d2h_ms_sum: f64,
    prof_sync_wait_ms_sum: f64,
    prof_blake3_hits: u64,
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
            work_per_nonce: 0,
            iter_profile_enabled: false,
            prof_samples: 0,
            prof_prep_ms_sum: 0.0,
            prof_gemm_ms_sum: 0.0,
            prof_d2h_ms_sum: 0.0,
            prof_sync_wait_ms_sum: 0.0,
            prof_blake3_hits: 0,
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

    /// Sets total `1x` protocol work units (`tiles_per_nonce * work_per_tile`) for the active
    /// geometry so [`GpuMeterSnapshot::nonces_per_sec`] can be derived cleanly.
    pub fn set_work_per_nonce(&mut self, work_per_nonce: u128) {
        self.work_per_nonce = work_per_nonce;
    }

    /// Enables or disables `--iter-profile` per-stage iteration breakdown tracking.
    pub fn set_iter_profile_enabled(&mut self, enabled: bool) {
        self.iter_profile_enabled = enabled;
    }

    /// Records one completed iteration's timing breakdown (no-op unless `--iter-profile` is enabled).
    pub fn record_iter_stage(
        &mut self,
        prep_ms: f64,
        gemm_ms: f64,
        d2h_ms: f64,
        sync_wait_ms: f64,
        blake3_hits: u64,
    ) {
        if !self.iter_profile_enabled {
            return;
        }
        self.prof_samples = self.prof_samples.saturating_add(1);
        if prep_ms.is_finite() && prep_ms >= 0.0 {
            self.prof_prep_ms_sum += prep_ms;
        }
        if gemm_ms.is_finite() && gemm_ms >= 0.0 {
            self.prof_gemm_ms_sum += gemm_ms;
        }
        if d2h_ms.is_finite() && d2h_ms >= 0.0 {
            self.prof_d2h_ms_sum += d2h_ms;
        }
        if sync_wait_ms.is_finite() && sync_wait_ms >= 0.0 {
            self.prof_sync_wait_ms_sum += sync_wait_ms;
        }
        self.prof_blake3_hits = self.prof_blake3_hits.saturating_add(blake3_hits);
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

        let nonces_per_sec = if !self.paused && self.work_per_nonce > 0 {
            hashrate_instant_hs / (self.work_per_nonce as f64)
        } else {
            0.0
        };

        let iter_profile = if self.iter_profile_enabled {
            let denom = self.prof_samples.max(1) as f64;
            Some(IterProfileStats {
                samples: self.prof_samples,
                prep_ms: self.prof_prep_ms_sum / denom,
                gemm_ms: self.prof_gemm_ms_sum / denom,
                d2h_ms: self.prof_d2h_ms_sum / denom,
                sync_wait_ms: self.prof_sync_wait_ms_sum / denom,
                blake3_hits: self.prof_blake3_hits,
            })
        } else {
            None
        };

        GpuMeterSnapshot {
            hashrate_instant_hs,
            hashrate_1m_hs: self.ewma_1m.value(),
            hashrate_15m_hs: self.ewma_15m.value(),
            hashrate_1h_hs: self.ewma_1h.value(),
            hashrate_6h_hs: self.ewma_6h.value(),
            nonces_per_sec,
            total_hashes: self.total_hashes,
            completed_slices: self.completed_slices,
            completed_tiles: self.completed_tiles,
            avg_slice_ms,
            iter_profile,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meter_reports_nonces_per_sec_and_opt_in_iter_profile() {
        let mut meter = GpuHashrateMeter::new();
        meter.set_work_per_nonce(1_000);
        meter
            .record_slice(10, 500, Duration::from_secs(1))
            .unwrap();
        let snap = meter.snapshot();
        assert!((snap.hashrate_instant_hs - 5_000.0).abs() < 1e-6);
        assert!((snap.nonces_per_sec - 5.0).abs() < 1e-6);
        assert_eq!(snap.iter_profile, None);

        // Disabled iter_profile ignores samples.
        meter.record_iter_stage(1.0, 2.0, 0.5, 0.25, 3);
        assert_eq!(meter.snapshot().iter_profile, None);

        meter.set_iter_profile_enabled(true);
        meter.record_iter_stage(1.0, 10.0, 0.4, 0.6, 2);
        meter.record_iter_stage(3.0, 14.0, 0.6, 0.4, 5);
        let prof = meter.snapshot().iter_profile.unwrap();
        assert_eq!(prof.samples, 2);
        assert!((prof.prep_ms - 2.0).abs() < 1e-9);
        assert!((prof.gemm_ms - 12.0).abs() < 1e-9);
        assert!((prof.d2h_ms - 0.5).abs() < 1e-9);
        assert!((prof.sync_wait_ms - 0.5).abs() < 1e-9);
        assert_eq!(prof.blake3_hits, 7);
    }
}
