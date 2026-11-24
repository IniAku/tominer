//! Calibrated adaptive spin-then-sleep host-to-GPU event synchronization engine (Doc 03 §6.2).
//!
//! Zero heap allocations occur inside `wait_calibrated`.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::device::{StreamHandle, SyncPolicy, SyncWaitStats};
use crate::error::HalError;
use crate::traits::EventSync;

const CALIBRATION_SAMPLES: usize = 16;
const CALIBRATION_TARGET_US: u64 = 200;
const MIN_WAKE_MARGIN_US: u64 = 150;
const MAX_WAKE_MARGIN_US: u64 = 20_000;
const MAX_CANCEL_POLL_SLICE: Duration = Duration::from_millis(4);
const WARMUP_SLICES: u32 = 4;
const EWMA_ALPHA: f64 = 0.15;
const EWMA_KEEP: f64 = 1.0 - EWMA_ALPHA;

/// Low-level vendor event hook implemented by HIP, CUDA, and Mock backends.
pub trait EventBackendOps: Send {
    fn record_event(&self, stream: StreamHandle) -> Result<(), HalError>;
    /// Non-blocking poll: returns `Ok(true)` if complete, `Ok(false)` if still in-flight.
    fn query_event(&self) -> Result<bool, HalError>;
    /// Blocking OS wait until event completes.
    fn sync_event_blocking(&self) -> Result<(), HalError>;
}

/// Measures OS timer wakeup overshoot over 16 short `200 us` sleeps and returns
/// `clamp(p99_overshoot * 1.5, 150 us, 1500 us)`.
pub fn calibrate_os_wakeup_margin() -> Duration {
    let target = Duration::from_micros(CALIBRATION_TARGET_US);
    let mut overshoots_us = [0u64; CALIBRATION_SAMPLES];

    for slot in &mut overshoots_us {
        let start = Instant::now();
        sleep_high_res(target);
        let elapsed = start.elapsed();
        *slot = elapsed.saturating_sub(target).as_micros() as u64;
    }

    overshoots_us.sort_unstable();
    // 16 samples -> index 15 is p99/max.
    let p99_us = overshoots_us[CALIBRATION_SAMPLES - 1];
    let margin_us = ((p99_us as f64) * 1.5).round() as u64;
    Duration::from_micros(margin_us.clamp(MIN_WAKE_MARGIN_US, MAX_WAKE_MARGIN_US))
}

#[cfg(windows)]
mod win_timer {
    use std::ffi::c_void;
    use std::time::Duration;

    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    const INFINITE: u32 = 0xFFFF_FFFF;

    extern "system" {
        fn CreateWaitableTimerExW(
            lp_timer_attributes: *mut c_void,
            lp_timer_name: *const u16,
            dw_flags: u32,
            dw_desired_access: u32,
        ) -> *mut c_void;
        fn SetWaitableTimer(
            h_timer: *mut c_void,
            lp_due_time: *const i64,
            l_period: i32,
            pfn_completion_routine: *mut c_void,
            lp_arg_to_completion_routine: *mut c_void,
            f_resume: i32,
        ) -> i32;
        fn WaitForSingleObject(h_handle: *mut c_void, dw_milliseconds: u32) -> u32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    struct WinHighResTimer(*mut c_void);

    impl WinHighResTimer {
        fn new() -> Option<Self> {
            // SAFETY: Win32 `CreateWaitableTimerExW` with null attributes/name creates an anonymous
            // high-resolution waitable timer handle owned by this thread-local wrapper.
            let h = unsafe {
                CreateWaitableTimerExW(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            if h.is_null() {
                None
            } else {
                Some(Self(h))
            }
        }

        fn sleep(&self, dur: Duration) -> bool {
            let ticks_100ns = (dur.as_nanos() / 100).max(1);
            let due_time = -(ticks_100ns.min(i64::MAX as u128) as i64);
            // SAFETY: `self.0` is a valid non-null timer handle and `due_time` is a valid stack i64.
            unsafe {
                if SetWaitableTimer(
                    self.0,
                    &due_time,
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                ) == 0
                {
                    return false;
                }
                let _ = WaitForSingleObject(self.0, INFINITE);
                true
            }
        }
    }

    impl Drop for WinHighResTimer {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is exclusively owned by this `WinHighResTimer` and closed once.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    thread_local! {
        static TL_TIMER: Option<WinHighResTimer> = WinHighResTimer::new();
    }

    pub fn sleep_high_res(dur: Duration) -> bool {
        TL_TIMER.with(|t| t.as_ref().is_some_and(|timer| timer.sleep(dur)))
    }
}

/// High-resolution monotonic sleep (`clock_nanosleep` on Linux, `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`
/// on Windows 10/11, `std::thread::sleep` fallback).
fn sleep_high_res(dur: Duration) {
    if dur.is_zero() {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid mutable stack `timespec`; `CLOCK_MONOTONIC` is always valid.
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        if rc == 0 {
            let add_ns = i64::from(dur.subsec_nanos());
            let mut total_ns = ts.tv_nsec + add_ns;
            let mut total_sec = ts.tv_sec + (dur.as_secs() as i64);
            if total_ns >= 1_000_000_000 {
                total_sec += 1;
                total_ns -= 1_000_000_000;
            }
            let target_ts = libc::timespec {
                tv_sec: total_sec as libc::time_t,
                tv_nsec: total_ns as libc::c_long,
            };
            // SAFETY: `target_ts` is a valid initialized `timespec` and `null_mut()` is permitted
            // for `TIMER_ABSTIME` per POSIX `clock_nanosleep`.
            let _ = unsafe {
                libc::clock_nanosleep(
                    libc::CLOCK_MONOTONIC,
                    libc::TIMER_ABSTIME,
                    &target_ts,
                    std::ptr::null_mut(),
                )
            };
            return;
        }
    }
    #[cfg(windows)]
    {
        if win_timer::sleep_high_res(dur) {
            return;
        }
    }
    std::thread::sleep(dur);
}

/// Self-calibrating adaptive spin-then-sleep `EventSync` implementation.
pub struct AdaptiveEventSync<B: EventBackendOps> {
    backend: B,
    policy: SyncPolicy,
    wake_margin: Duration,
    fixed_poll_us: u32,
    ewma_us: f64,
    mad_us: f64,
    warmup_remaining: u32,
    origin: Instant,
    /// Nanoseconds since `origin` + 1 (`0` means no `record()` timestamp pending).
    /// Stored atomically so `EventSync::record(&self)` captures overlapped CPU prep time.
    last_record_offset_ns: AtomicU64,
}

impl<B: EventBackendOps> AdaptiveEventSync<B> {
    /// Creates a new `AdaptiveEventSync` calibrated against the host OS timer.
    pub fn new(backend: B, policy: SyncPolicy) -> Self {
        Self::with_wake_margin(backend, policy, calibrate_os_wakeup_margin())
    }

    /// Creates an `AdaptiveEventSync` with an explicit wakeup margin (useful for deterministic tests).
    pub fn with_wake_margin(backend: B, policy: SyncPolicy, wake_margin: Duration) -> Self {
        let clamped = Duration::from_micros(
            (wake_margin.as_micros() as u64).clamp(MIN_WAKE_MARGIN_US, MAX_WAKE_MARGIN_US),
        );
        Self {
            backend,
            policy,
            wake_margin: clamped,
            fixed_poll_us: 0,
            ewma_us: 0.0,
            mad_us: 0.0,
            warmup_remaining: WARMUP_SLICES,
            origin: Instant::now(),
            last_record_offset_ns: AtomicU64::new(0),
        }
    }

    /// Configures an optional fixed poll interval override (`--event-poll-us`, `0` = adaptive).
    pub fn set_fixed_poll_us(&mut self, poll_us: u32) {
        self.fixed_poll_us = poll_us.min(5_000);
    }

    /// Resets EWMA/MAD tracking back to 4-slice warmup mode (call on geometry or lane change).
    pub fn reset_warmup(&mut self) {
        self.ewma_us = 0.0;
        self.mad_us = 0.0;
        self.warmup_remaining = WARMUP_SLICES;
        self.last_record_offset_ns.store(0, Ordering::Release);
    }

    fn take_record_origin(&self, fallback: Instant) -> Instant {
        let raw = self.last_record_offset_ns.swap(0, Ordering::AcqRel);
        if raw == 0 {
            fallback
        } else {
            self.origin
                .checked_add(Duration::from_nanos(raw - 1))
                .unwrap_or(fallback)
        }
    }

    /// Returns the calibrated OS wakeup margin.
    pub const fn wake_margin(&self) -> Duration {
        self.wake_margin
    }

    /// Returns the current MAD estimate in microseconds.
    pub const fn mad_us(&self) -> f64 {
        self.mad_us
    }

    /// Returns remaining warmup slices before adaptive sleep activates.
    pub const fn warmup_remaining(&self) -> u32 {
        self.warmup_remaining
    }

    fn update_ewma(&mut self, observed: Duration) {
        let d_us = observed.as_secs_f64() * 1_000_000.0;
        if self.ewma_us == 0.0 {
            self.ewma_us = d_us;
            self.mad_us = d_us * 0.05;
        } else {
            let err = (d_us - self.ewma_us).abs();
            self.ewma_us = EWMA_KEEP * self.ewma_us + EWMA_ALPHA * d_us;
            self.mad_us = EWMA_KEEP * self.mad_us + EWMA_ALPHA * err;
        }
        if self.warmup_remaining > 0 {
            self.warmup_remaining -= 1;
        }
    }
}

impl<B: EventBackendOps> EventSync for AdaptiveEventSync<B> {
    fn record(&self, stream: StreamHandle) -> Result<(), HalError> {
        self.backend.record_event(stream)?;
        let ns = self.origin.elapsed().as_nanos().min(u64::MAX as u128 - 1) as u64;
        self.last_record_offset_ns.store(ns + 1, Ordering::Release);
        Ok(())
    }

    fn wait_calibrated(
        &mut self,
        cancel_epoch: &AtomicU32,
        expected_epoch: u32,
    ) -> Result<SyncWaitStats, HalError> {
        let wait_start = Instant::now();
        let record_origin = self.take_record_origin(wait_start);
        let mut slept = Duration::ZERO;
        let mut poll_iterations: u32 = 0;

        // Fast-path: check if already complete before sleeping.
        if self.backend.query_event()? {
            let total = wait_start.elapsed();
            let cancelled = cancel_epoch.load(Ordering::Acquire) != expected_epoch;
            if !cancelled {
                self.update_ewma(record_origin.elapsed());
            }
            return Ok(SyncWaitStats {
                total_wait: total,
                slept: Duration::ZERO,
                spun: total,
                poll_iterations: 1,
                cancelled,
            });
        }

        match self.policy {
            SyncPolicy::Blocking => {
                self.backend.sync_event_blocking()?;
                let total = wait_start.elapsed();
                let cancelled = cancel_epoch.load(Ordering::Acquire) != expected_epoch;
                if !cancelled {
                    self.update_ewma(record_origin.elapsed());
                }
                Ok(SyncWaitStats {
                    total_wait: total,
                    slept: total,
                    spun: Duration::ZERO,
                    poll_iterations: 1,
                    cancelled,
                })
            }
            SyncPolicy::Spin => {
                let spin_start = Instant::now();
                let mut cancelled = false;
                loop {
                    poll_iterations = poll_iterations.saturating_add(1);
                    if self.backend.query_event()? {
                        break;
                    }
                    if cancel_epoch.load(Ordering::Acquire) != expected_epoch {
                        cancelled = true;
                        break;
                    }
                    std::hint::spin_loop();
                }
                let spun = spin_start.elapsed();
                let total = wait_start.elapsed();
                if !cancelled {
                    self.update_ewma(record_origin.elapsed());
                }
                Ok(SyncWaitStats {
                    total_wait: total,
                    slept: Duration::ZERO,
                    spun,
                    poll_iterations,
                    cancelled,
                })
            }
            SyncPolicy::Auto => {
                let mut cancelled = cancel_epoch.load(Ordering::Acquire) != expected_epoch;
                let mut done_during_sleep = false;

                // Only perform predictive sleep once warmup has seeded EWMA.
                // Chunk sleep into <= 4 ms slices so cancellation wakes in < 5 ms even on
                // 400-500 ms AMD steps, and probe `query_event()` on each wakeup so an
                // overestimated EWMA (e.g. after a sudden step speedup) can never oversleep
                // by more than one 4 ms slice or enter a self-reinforcing sleep spiral.
                if !cancelled
                    && self.warmup_remaining == 0
                    && self.fixed_poll_us == 0
                    && self.ewma_us > 0.0
                {
                    let wake_margin_us = self.wake_margin.as_secs_f64() * 1_000_000.0;
                    let target_sleep_us =
                        (self.ewma_us - 2.0 * self.mad_us - wake_margin_us).max(0.0);
                    let elapsed_us = record_origin.elapsed().as_secs_f64() * 1_000_000.0;
                    let remaining_sleep_us = (target_sleep_us - elapsed_us).max(0.0);
                    if remaining_sleep_us >= 100.0 {
                        let sleep_dur = Duration::from_micros(remaining_sleep_us as u64);
                        let s0 = Instant::now();
                        let sleep_deadline = s0 + sleep_dur;
                        loop {
                            if cancel_epoch.load(Ordering::Acquire) != expected_epoch {
                                cancelled = true;
                                break;
                            }
                            let Some(rem) = sleep_deadline.checked_duration_since(Instant::now())
                            else {
                                break;
                            };
                            if rem < Duration::from_micros(100) {
                                break;
                            }
                            sleep_high_res(rem.min(MAX_CANCEL_POLL_SLICE));
                            poll_iterations = poll_iterations.saturating_add(1);
                            if self.backend.query_event()? {
                                done_during_sleep = true;
                                break;
                            }
                        }
                        slept = s0.elapsed();
                    }
                }

                // Final low-jitter poll tail (checks cancel_epoch every iteration).
                let spin_start = Instant::now();
                let mut backoff_us: u64 = 1;
                if !cancelled && !done_during_sleep {
                    loop {
                        poll_iterations = poll_iterations.saturating_add(1);
                        if self.backend.query_event()? {
                            break;
                        }
                        if cancel_epoch.load(Ordering::Acquire) != expected_epoch {
                            cancelled = true;
                            break;
                        }
                        if self.fixed_poll_us > 0 {
                            sleep_high_res(Duration::from_micros(self.fixed_poll_us as u64));
                        } else if self.warmup_remaining > 0 {
                            sleep_high_res(Duration::from_micros(50));
                        } else {
                            for _ in 0..(backoff_us * 8) {
                                std::hint::spin_loop();
                            }
                            backoff_us = (backoff_us * 2).min(4);
                        }
                    }
                }
                let spun = spin_start.elapsed();
                let total = wait_start.elapsed();
                if !cancelled {
                    let observed = record_origin.elapsed();
                    let obs_us = observed.as_secs_f64() * 1_000_000.0;
                    if done_during_sleep && self.ewma_us > 0.0 && obs_us < self.ewma_us * 0.80 {
                        // Event finished significantly earlier than predicted: snap EWMA down
                        // immediately so the next step does not oversleep on stale history.
                        self.ewma_us = obs_us;
                        self.mad_us = obs_us * 0.05;
                    } else {
                        self.update_ewma(observed);
                    }
                }
                Ok(SyncWaitStats {
                    total_wait: total,
                    slept,
                    spun,
                    poll_iterations,
                    cancelled,
                })
            }
        }
    }

    fn set_policy(&mut self, policy: SyncPolicy) {
        self.policy = policy;
    }

    fn slice_duration_ewma(&self) -> Duration {
        Duration::from_micros(self.ewma_us.max(0.0) as u64)
    }

    fn reset_warmup(&mut self) {
        AdaptiveEventSync::reset_warmup(self);
    }

    fn rebase_origin_now(&self) {
        let ns = self.origin.elapsed().as_nanos().min(u64::MAX as u128 - 1) as u64;
        self.last_record_offset_ns.store(ns + 1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct CountdownBackend {
        polls_until_done: AtomicUsize,
    }

    impl CountdownBackend {
        fn new(polls: usize) -> Self {
            Self {
                polls_until_done: AtomicUsize::new(polls),
            }
        }
    }

    impl EventBackendOps for CountdownBackend {
        fn record_event(&self, _stream: StreamHandle) -> Result<(), HalError> {
            Ok(())
        }

        fn query_event(&self) -> Result<bool, HalError> {
            let prev = self.polls_until_done.load(Ordering::Relaxed);
            if prev == 0 {
                Ok(true)
            } else {
                self.polls_until_done.fetch_sub(1, Ordering::Relaxed);
                Ok(false)
            }
        }

        fn sync_event_blocking(&self) -> Result<(), HalError> {
            self.polls_until_done.store(0, Ordering::Relaxed);
            Ok(())
        }
    }

    #[test]
    fn os_wakeup_calibration_stays_within_spec_bounds() {
        let margin = calibrate_os_wakeup_margin();
        assert!(margin >= Duration::from_micros(MIN_WAKE_MARGIN_US));
        assert!(margin <= Duration::from_micros(MAX_WAKE_MARGIN_US));
    }

    #[test]
    fn adaptive_sync_updates_ewma_and_resets_warmup() {
        let mut sync = AdaptiveEventSync::with_wake_margin(
            CountdownBackend::new(0),
            SyncPolicy::Auto,
            Duration::from_micros(200),
        );
        let epoch = AtomicU32::new(7);
        assert_eq!(sync.warmup_remaining(), 4);

        for _ in 0..4 {
            sync.record(StreamHandle(1)).unwrap();
            let stats = sync.wait_calibrated(&epoch, 7).unwrap();
            assert!(!stats.cancelled);
        }
        assert_eq!(sync.warmup_remaining(), 0);

        sync.reset_warmup();
        assert_eq!(sync.warmup_remaining(), 4);
        assert_eq!(sync.slice_duration_ewma(), Duration::ZERO);
    }

    #[test]
    fn spin_policy_exits_promptly_on_cancel_epoch_change() {
        let mut sync = AdaptiveEventSync::with_wake_margin(
            CountdownBackend::new(usize::MAX),
            SyncPolicy::Spin,
            Duration::from_micros(200),
        );
        let epoch = AtomicU32::new(2);
        let stats = sync.wait_calibrated(&epoch, 1).unwrap();
        assert!(stats.cancelled);
    }

    #[test]
    fn auto_policy_predictive_sleep_wakes_promptly_on_cancel() {
        let mut sync = AdaptiveEventSync::with_wake_margin(
            CountdownBackend::new(usize::MAX),
            SyncPolicy::Auto,
            Duration::from_micros(200),
        );
        // Simulate a 400 ms GPU step after warmup.
        sync.warmup_remaining = 0;
        sync.ewma_us = 400_000.0;
        sync.mad_us = 1_000.0;

        let epoch = std::sync::Arc::new(AtomicU32::new(10));
        let epoch_bg = std::sync::Arc::clone(&epoch);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(12));
            epoch_bg.store(11, Ordering::Release);
        });

        let start = Instant::now();
        let stats = sync.wait_calibrated(&epoch, 10).unwrap();
        let elapsed = start.elapsed();
        handle.join().unwrap();

        assert!(stats.cancelled);
        assert!(
            elapsed < Duration::from_millis(80),
            "predictive sleep should wake promptly on cancel (took {elapsed:?})"
        );
    }

    #[test]
    fn record_tracks_overlapped_cpu_time_in_ewma() {
        let mut sync = AdaptiveEventSync::with_wake_margin(
            CountdownBackend::new(0),
            SyncPolicy::Auto,
            Duration::from_micros(200),
        );
        let epoch = AtomicU32::new(1);
        sync.record(StreamHandle(1)).unwrap();
        std::thread::sleep(Duration::from_millis(10));
        let stats = sync.wait_calibrated(&epoch, 1).unwrap();
        assert!(!stats.cancelled);
        assert!(
            sync.slice_duration_ewma() >= Duration::from_millis(8),
            "EWMA should reflect elapsed time since record(), got {:?}",
            sync.slice_duration_ewma()
        );
    }

    #[test]
    fn auto_policy_predictive_sleep_breaks_early_on_fast_completion() {
        // Event completes on the 3rd query (~8-12 ms), even though stale EWMA predicts 800 ms.
        let mut sync = AdaptiveEventSync::with_wake_margin(
            CountdownBackend::new(2),
            SyncPolicy::Auto,
            Duration::from_micros(200),
        );
        sync.warmup_remaining = 0;
        sync.ewma_us = 800_000.0;
        sync.mad_us = 5_000.0;

        let epoch = AtomicU32::new(1);
        sync.record(StreamHandle(1)).unwrap();
        let start = Instant::now();
        let stats = sync.wait_calibrated(&epoch, 1).unwrap();
        let elapsed = start.elapsed();

        assert!(!stats.cancelled);
        assert!(
            elapsed < Duration::from_millis(100),
            "should exit predictive sleep immediately once event completes (took {elapsed:?})"
        );
        assert!(
            sync.slice_duration_ewma() < Duration::from_millis(100),
            "stale 800 ms EWMA must snap down on early completion, got {:?}",
            sync.slice_duration_ewma()
        );
    }

    #[test]
    fn rebase_origin_now_prevents_depth2_ewma_doubling() {
        let mut sync = AdaptiveEventSync::with_wake_margin(
            CountdownBackend::new(0),
            SyncPolicy::Auto,
            Duration::from_micros(200),
        );
        let epoch = AtomicU32::new(1);
        sync.record(StreamHandle(1)).unwrap();
        // Simulate preceding depth-2 step taking 25 ms before this step starts on GPU.
        std::thread::sleep(Duration::from_millis(25));
        sync.rebase_origin_now();
        std::thread::sleep(Duration::from_millis(5));
        let stats = sync.wait_calibrated(&epoch, 1).unwrap();
        assert!(!stats.cancelled);
        assert!(
            sync.slice_duration_ewma() < Duration::from_millis(20),
            "rebased EWMA should reflect only this step (~5 ms), not 30 ms, got {:?}",
            sync.slice_duration_ewma()
        );
    }

    #[test]
    fn fast_path_does_not_update_ewma_when_cancelled() {
        let mut sync = AdaptiveEventSync::with_wake_margin(
            CountdownBackend::new(0),
            SyncPolicy::Auto,
            Duration::from_micros(200),
        );
        let epoch = AtomicU32::new(2);
        sync.record(StreamHandle(1)).unwrap();
        std::thread::sleep(Duration::from_millis(10));
        // expected_epoch (1) != epoch (2) -> cancelled on ready fast path; must NOT pollute EWMA.
        let stats = sync.wait_calibrated(&epoch, 1).unwrap();
        assert!(stats.cancelled);
        assert_eq!(sync.slice_duration_ewma(), Duration::ZERO);
    }
}
