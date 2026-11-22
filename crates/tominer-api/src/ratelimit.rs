//! Cooldown and rolling-window rate limiters for the Axum control-plane API.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tominer_core::exit_codes::{MAX_RECONFIGS_PER_HOUR, RECONFIG_WINDOW_SECS};

/// Enforces a minimum shared cooldown between state-mutating control operations
/// (`10 s` for pause/resume, `5 s` for pool switching).
#[derive(Debug)]
pub struct CooldownLimiter {
    cooldown: Duration,
    last_allowed: Mutex<Option<Instant>>,
}

impl CooldownLimiter {
    /// Creates a new cooldown limiter with the specified minimum interval.
    pub fn new(cooldown: Duration) -> Self {
        Self {
            cooldown,
            last_allowed: Mutex::new(None),
        }
    }

    /// Returns the configured cooldown duration.
    pub const fn cooldown(&self) -> Duration {
        self.cooldown
    }

    /// Checks whether the cooldown has elapsed. On success, records the current instant
    /// and returns `Ok(())`. On cooldown violation, returns `Err(retry_after_secs)` (`>= 1`).
    pub fn try_acquire(&self) -> Result<(), u64> {
        self.try_acquire_at(Instant::now())
    }

    /// Deterministic clock-injected variant of [`Self::try_acquire`].
    pub fn try_acquire_at(&self, now: Instant) -> Result<(), u64> {
        let mut guard = self
            .last_allowed
            .lock()
            .expect("cooldown limiter mutex poisoned");

        if let Some(last) = *guard {
            let elapsed = now.saturating_duration_since(last);
            if elapsed < self.cooldown {
                let remaining = self.cooldown - elapsed;
                let ceil_secs = ceil_duration_secs(remaining);
                return Err(ceil_secs);
            }
        }

        *guard = Some(now);
        Ok(())
    }
}

/// Rolling `3600 s` rate limiter enforcing [`MAX_RECONFIGS_PER_HOUR`] (`12`) on
/// `PUT /config` and `DELETE /config/overlay` before disk mutation or `exit 73`.
#[derive(Debug)]
pub struct ReconfigLimiter {
    max_reconfigs: u32,
    window: Duration,
    seeded_count: u32,
    seeded_expires_at: Option<Instant>,
    timestamps: VecDeque<Instant>,
}

impl ReconfigLimiter {
    /// Creates a limiter initialized from supervisor-provided reload history.
    ///
    /// `reconfig_count` is the count of recent `exit 73` reloads tracked by the supervisor,
    /// and `reconfig_last_ago_secs` is how many seconds ago the most recent reload occurred.
    pub fn from_supervisor(reconfig_count: u32, reconfig_last_ago_secs: Option<u64>) -> Self {
        Self::with_limits(
            MAX_RECONFIGS_PER_HOUR,
            Duration::from_secs(RECONFIG_WINDOW_SECS),
            reconfig_count,
            reconfig_last_ago_secs,
        )
    }

    /// Creates a limiter with custom cap, window duration, and optional prior history.
    pub fn with_limits(
        max_reconfigs: u32,
        window: Duration,
        reconfig_count: u32,
        reconfig_last_ago_secs: Option<u64>,
    ) -> Self {
        let now = Instant::now();
        let window_secs = window.as_secs();
        let (seeded_count, seeded_expires_at) = if reconfig_count == 0 {
            (0, None)
        } else {
            let ago = reconfig_last_ago_secs.unwrap_or(0);
            if ago >= window_secs {
                (0, None)
            } else {
                // Anchor expiry in the future so Instant never underflows on low-uptime hosts.
                let remaining = Duration::from_secs(window_secs - ago);
                (reconfig_count, Some(now + remaining))
            }
        };

        Self {
            max_reconfigs,
            window,
            seeded_count,
            seeded_expires_at,
            timestamps: VecDeque::new(),
        }
    }

    /// Returns the number of reloads currently counted inside the active rolling window.
    pub fn active_count(&mut self) -> u32 {
        self.active_count_at(Instant::now())
    }

    /// Deterministic clock-injected variant of [`Self::active_count`].
    pub fn active_count_at(&mut self, now: Instant) -> u32 {
        self.prune(now);
        self.seeded_count
            .saturating_add(self.timestamps.len() as u32)
    }

    /// Checks if another reload is permitted without recording one.
    /// Returns `Err(retry_after_secs)` if the rolling cap has been reached.
    pub fn check(&mut self) -> Result<(), u64> {
        self.check_at(Instant::now())
    }

    /// Deterministic clock-injected variant of [`Self::check`].
    pub fn check_at(&mut self, now: Instant) -> Result<(), u64> {
        self.prune(now);
        let current = self
            .seeded_count
            .saturating_add(self.timestamps.len() as u32);
        if current < self.max_reconfigs {
            return Ok(());
        }

        let ts_remaining = self.timestamps.front().map(|&ts| {
            let expires_at = ts + self.window;
            expires_at.saturating_duration_since(now)
        });
        let seeded_remaining = if self.seeded_count > 0 {
            self.seeded_expires_at
                .map(|exp| exp.saturating_duration_since(now))
        } else {
            None
        };

        let min_remaining = match (ts_remaining, seeded_remaining) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => Duration::from_secs(1),
        };

        Err(ceil_duration_secs(min_remaining))
    }

    /// Records a committed configuration reload at the current instant.
    pub fn record(&mut self) {
        self.record_at(Instant::now());
    }

    /// Deterministic clock-injected variant of [`Self::record`].
    pub fn record_at(&mut self, now: Instant) {
        self.prune(now);
        self.timestamps.push_back(now);
    }

    /// Atomically checks quota and records a reload if permitted.
    pub fn check_and_record(&mut self) -> Result<(), u64> {
        let now = Instant::now();
        self.check_at(now)?;
        self.record_at(now);
        Ok(())
    }

    fn prune(&mut self, now: Instant) {
        while let Some(&front) = self.timestamps.front() {
            if now.saturating_duration_since(front) >= self.window {
                self.timestamps.pop_front();
            } else {
                break;
            }
        }
        if let Some(exp) = self.seeded_expires_at {
            if now >= exp {
                self.seeded_count = 0;
                self.seeded_expires_at = None;
            }
        }
    }
}

fn ceil_duration_secs(d: Duration) -> u64 {
    let secs = d.as_secs() + u64::from(d.subsec_nanos() > 0);
    secs.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cooldown_limiter_blocks_until_elapsed() {
        let limiter = CooldownLimiter::new(Duration::from_secs(10));
        let t0 = Instant::now();

        assert_eq!(limiter.try_acquire_at(t0), Ok(()));
        assert_eq!(limiter.try_acquire_at(t0 + Duration::from_millis(1)), Err(10));
        assert_eq!(limiter.try_acquire_at(t0 + Duration::from_secs(6)), Err(4));
        assert_eq!(limiter.try_acquire_at(t0 + Duration::from_secs(10)), Ok(()));
    }

    #[test]
    fn reconfig_limiter_enforces_hourly_cap_and_supervisor_seed() {
        let mut limiter = ReconfigLimiter::from_supervisor(11, Some(10));
        assert_eq!(limiter.active_count(), 11);
        assert!(limiter.check_and_record().is_ok());
        assert_eq!(limiter.active_count(), 12);

        let err = limiter.check().unwrap_err();
        assert!((3580..=3600).contains(&err), "unexpected retry_after={err}");
    }

    #[test]
    fn reconfig_limiter_ignores_expired_supervisor_seed() {
        let mut limiter = ReconfigLimiter::from_supervisor(12, Some(RECONFIG_WINDOW_SECS));
        assert_eq!(limiter.active_count(), 0);
        assert!(limiter.check_and_record().is_ok());
    }
}
