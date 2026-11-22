//! `10 s` synchronous hardware safety, closed-loop fan, thermal hysteresis,
//! fixed-offset schedule, and `--gpu-core-delay` control loop.

use std::sync::Arc;

use tominer_core::pause_mask::RigPauseTable;
use tominer_core::schedule::{GpuSchedule, TimezoneOffset};
use tominer_core::types::{PauseReason, PciBusId};

use crate::sampler::RigSensorSnapshot;

/// Canonical control-loop tick cadence (`10 s`).
pub const CONTROL_TICK_SECS: u64 = 10;

/// Closed-loop fan slew step per `10 s` tick (`±3%`).
pub const FAN_SLEW_STEP_PCT: u8 = 3;

/// Closed-loop fan deadband around target temperature (`±1.0 °C`).
pub const FAN_DEADBAND_C: f32 = 1.0;

/// Default minimum fan duty (`30%`).
pub const DEFAULT_FAN_MIN_PCT: u8 = 30;

/// Default maximum fan duty (`100%`).
pub const DEFAULT_FAN_MAX_PCT: u8 = 100;

/// Recommended closed-loop fan target lower bound (`40 °C`).
pub const RECOMMENDED_FAN_TARGET_MIN_C: u8 = 40;

/// Recommended closed-loop fan target upper bound (`85 °C`).
pub const RECOMMENDED_FAN_TARGET_MAX_C: u8 = 85;

/// Default hysteresis offset when `--gpu-temp-start` is omitted (`stop - 10 °C`).
pub const DEFAULT_TEMP_HYSTERESIS_C: u8 = 10;

/// Consecutive `10 s` ticks (`30 s`) of `null` temperature before `--strict-thermals` latches `THERMAL`.
pub const STRICT_THERMAL_NULL_LATCH_TICKS: u32 = 3;

/// Configuration validation error for [`SafetyLoop`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SafetyConfigError {
    #[error("GPU {gpu_id} ({pci}): fan_min ({fan_min}%) must be < fan_max ({fan_max}%)")]
    InvalidFanBounds {
        gpu_id: u32,
        pci: PciBusId,
        fan_min: u8,
        fan_max: u8,
    },

    #[error("GPU {gpu_id} ({pci}): temp_start ({temp_start}°C) must be < temp_stop ({temp_stop}°C)")]
    InvalidTempBounds {
        gpu_id: u32,
        pci: PciBusId,
        temp_start: u8,
        temp_stop: u8,
    },

    #[error("GPU {gpu_id} ({pci}): shutdown_temperature ({shutdown}°C) must be >= temp_stop ({temp_stop}°C)")]
    ShutdownBelowStop {
        gpu_id: u32,
        pci: PciBusId,
        shutdown: u8,
        temp_stop: u8,
    },

    #[error("--strict-thermals cannot run with --gpu-sensors-disable")]
    StrictThermalsWithSensorsDisabled,

    #[error("--strict-thermals: GPU {gpu_id} ({pci}) temperature sensor unreadable at startup")]
    StrictThermalsMissingStartupSensor { gpu_id: u32, pci: PciBusId },
}

/// Per-GPU policy driving the `10 s` safety and schedule loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuSafetyPolicy {
    pub gpu_id: u32,
    pub pci_bus_id: PciBusId,
    pub retired: bool,
    pub fan_pct: Option<u8>,
    pub fan_target_c: Option<u8>,
    pub fan_min_pct: u8,
    pub fan_max_pct: u8,
    pub num_fans: u8,
    pub temp_stop_c: Option<u8>,
    pub temp_start_c: Option<u8>,
    pub strict_thermals: bool,
    pub shutdown_temperature_c: Option<u8>,
    pub schedule: GpuSchedule,
    pub timezone: TimezoneOffset,
    pub core_delay_secs: u64,
    pub has_core_oc: bool,
}

impl Default for GpuSafetyPolicy {
    fn default() -> Self {
        Self {
            gpu_id: 0,
            pci_bus_id: PciBusId::parse("0000:00:00.0").expect("valid zero pci"),
            retired: false,
            fan_pct: None,
            fan_target_c: None,
            fan_min_pct: DEFAULT_FAN_MIN_PCT,
            fan_max_pct: DEFAULT_FAN_MAX_PCT,
            num_fans: 2,
            temp_stop_c: None,
            temp_start_c: None,
            strict_thermals: false,
            shutdown_temperature_c: None,
            schedule: GpuSchedule::always_active(),
            timezone: TimezoneOffset::UTC,
            core_delay_secs: 0,
            has_core_oc: false,
        }
    }
}

/// Fan duty actuation emitted by [`SafetyLoop::tick`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FanCommand {
    pub gpu_id: u32,
    pub pci_bus_id: PciBusId,
    pub duty_pct: u8,
    pub reason: FanCommandReason,
}

/// Reason why a fan command was issued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanCommandReason {
    StaticPin,
    ClosedLoopStep,
    SensorLossSafeHold,
}

/// Emergency shutdown signal when a GPU reaches `--shutdown-temperature`.
#[derive(Debug, Clone, PartialEq)]
pub struct EmergencyShutdownTrigger {
    pub gpu_id: u32,
    pub pci_bus_id: PciBusId,
    pub temperature_c: f32,
    pub threshold_c: u8,
}

/// Outcome returned by each `10 s` [`SafetyLoop::tick`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SafetyTickOutcome {
    pub all_gpus_scheduled_off: bool,
    /// `Some(true)` on transition into all-scheduled-off; `Some(false)` on transition out.
    pub schedule_pool_transition: Option<bool>,
    pub fan_commands: Vec<FanCommand>,
    pub delayed_core_ready: Vec<(u32, PciBusId)>,
    pub emergency_shutdown: Option<EmergencyShutdownTrigger>,
}

struct GpuSafetyState {
    policy: GpuSafetyPolicy,
    current_fan_duty: Option<u8>,
    miner_owns_manual_fan: bool,
    static_fan_applied: bool,
    consecutive_null_ticks: u32,
    tripped_by_overtemp: bool,
    tripped_by_strict_null: bool,
    core_delay_applied: bool,
    warned_no_fans: bool,
    warned_thermal_degraded: bool,
    warned_fan_degraded: bool,
    warned_start_without_stop: bool,
}

impl GpuSafetyState {
    fn new(policy: GpuSafetyPolicy) -> Self {
        // When both `--gpu-fan` and `--gpu-fan-target` are set, `--gpu-fan` seeds the initial duty
        // before the first `10 s` tick adjusts it.
        let initial_duty = if policy.fan_target_c.is_some() {
            policy.fan_pct.map(|p| p.min(100))
        } else {
            None
        };
        let owns_manual = policy.fan_target_c.is_some() && policy.fan_pct.is_some();

        Self {
            policy,
            current_fan_duty: initial_duty,
            miner_owns_manual_fan: owns_manual,
            static_fan_applied: false,
            consecutive_null_ticks: 0,
            tripped_by_overtemp: false,
            tripped_by_strict_null: false,
            core_delay_applied: false,
            warned_no_fans: false,
            warned_thermal_degraded: false,
            warned_fan_degraded: false,
            warned_start_without_stop: false,
        }
    }
}

/// Pure synchronous `10 s` hardware safety, fan, thermal, schedule, and core-delay controller.
///
/// Updates ONLY `PauseReason::Thermal` and `PauseReason::Schedule` on the shared [`RigPauseTable`],
/// preserving `PauseReason::Api` untouched.
pub struct SafetyLoop {
    pause_table: Arc<RigPauseTable>,
    gpus: Vec<GpuSafetyState>,
    prev_all_scheduled_off: bool,
    core_delay_started_at_unix_secs: Option<i64>,
    warned_unused_core_delay: bool,
}

impl SafetyLoop {
    /// Validates per-GPU policies and constructs a [`SafetyLoop`] bound to `pause_table`.
    pub fn new(
        pause_table: Arc<RigPauseTable>,
        policies: Vec<GpuSafetyPolicy>,
    ) -> Result<Self, SafetyConfigError> {
        for p in &policies {
            if p.fan_min_pct >= p.fan_max_pct {
                return Err(SafetyConfigError::InvalidFanBounds {
                    gpu_id: p.gpu_id,
                    pci: p.pci_bus_id.clone(),
                    fan_min: p.fan_min_pct,
                    fan_max: p.fan_max_pct,
                });
            }
            if let Some(stop) = p.temp_stop_c {
                let start = p
                    .temp_start_c
                    .unwrap_or_else(|| stop.saturating_sub(DEFAULT_TEMP_HYSTERESIS_C));
                if start >= stop {
                    return Err(SafetyConfigError::InvalidTempBounds {
                        gpu_id: p.gpu_id,
                        pci: p.pci_bus_id.clone(),
                        temp_start: start,
                        temp_stop: stop,
                    });
                }
                if let Some(shut) = p.shutdown_temperature_c {
                    if shut < stop {
                        return Err(SafetyConfigError::ShutdownBelowStop {
                            gpu_id: p.gpu_id,
                            pci: p.pci_bus_id.clone(),
                            shutdown: shut,
                            temp_stop: stop,
                        });
                    }
                }
            }
        }

        let gpus = policies.into_iter().map(GpuSafetyState::new).collect();
        Ok(Self {
            pause_table,
            gpus,
            prev_all_scheduled_off: false,
            core_delay_started_at_unix_secs: None,
            warned_unused_core_delay: false,
        })
    }

    /// Runs startup checks (`--strict-thermals`, recommended `40–85 °C` fan target band,
    /// `--gpu-temp-start` without `--gpu-temp-stop`, and `--gpu-core-delay` logging).
    pub fn validate_startup(
        &mut self,
        initial_snapshot: Option<&RigSensorSnapshot>,
    ) -> Result<(), SafetyConfigError> {
        let any_strict = self.gpus.iter().any(|g| g.policy.strict_thermals);
        if let Some(snap) = initial_snapshot {
            if any_strict && snap.sensors_disabled {
                return Err(SafetyConfigError::StrictThermalsWithSensorsDisabled);
            }
        }

        let mut core_delay_secs_active: Option<u64> = None;
        let mut core_delay_devices = 0usize;

        for state in &mut self.gpus {
            let p = &state.policy;
            if let Some(target) = p.fan_target_c {
                if !(RECOMMENDED_FAN_TARGET_MIN_C..=RECOMMENDED_FAN_TARGET_MAX_C).contains(&target)
                {
                    tracing::warn!(
                        "GPU {}: --gpu-fan-target ({} °C) is outside recommended {}-{} °C band",
                        p.gpu_id,
                        target,
                        RECOMMENDED_FAN_TARGET_MIN_C,
                        RECOMMENDED_FAN_TARGET_MAX_C
                    );
                }
            }

            if p.temp_start_c.is_some() && p.temp_stop_c.is_none() && !state.warned_start_without_stop
            {
                tracing::warn!(
                    "device {}: --gpu-temp-start set without --gpu-temp-stop — thermal throttle disabled for this device",
                    p.gpu_id
                );
                state.warned_start_without_stop = true;
            }

            if p.strict_thermals && !p.retired {
                let temp_ok = initial_snapshot
                    .and_then(|s| s.get_by_pci(p.pci_bus_id.as_str()))
                    .and_then(|g| g.temperature_c)
                    .is_some();
                if !temp_ok {
                    return Err(SafetyConfigError::StrictThermalsMissingStartupSensor {
                        gpu_id: p.gpu_id,
                        pci: p.pci_bus_id.clone(),
                    });
                }
            }

            if p.core_delay_secs > 0 && p.has_core_oc && !p.retired {
                core_delay_secs_active = Some(
                    core_delay_secs_active
                        .map_or(p.core_delay_secs, |v| v.max(p.core_delay_secs)),
                );
                core_delay_devices += 1;
            }
        }

        let any_core_delay_configured = self.gpus.iter().any(|g| g.policy.core_delay_secs > 0);
        if any_core_delay_configured {
            if let Some(secs) = core_delay_secs_active {
                tracing::info!(
                    "GPU core offset scheduled in {} s for {} device(s)",
                    secs,
                    core_delay_devices
                );
            } else if !self.warned_unused_core_delay {
                tracing::warn!(
                    "--gpu-core-delay configured, but no GPU specifies --gpu-core or --gpu-lcore; ignoring delay"
                );
                self.warned_unused_core_delay = true;
            }
        }

        Ok(())
    }

    /// Marks a GPU as retired so it is excluded from active schedule/pool calculations.
    pub fn set_gpu_retired(&mut self, pci: &PciBusId, retired: bool) {
        if let Some(st) = self.gpus.iter_mut().find(|g| &g.policy.pci_bus_id == pci) {
            st.policy.retired = retired;
        }
    }

    /// Starts the `--gpu-core-delay` countdown at `now_unix_secs` once mining begins.
    pub fn start_core_delay(&mut self, now_unix_secs: i64) {
        if self.core_delay_started_at_unix_secs.is_none() {
            self.core_delay_started_at_unix_secs = Some(now_unix_secs);
        }
    }

    /// Returns the shared [`RigPauseTable`].
    pub fn pause_table(&self) -> &Arc<RigPauseTable> {
        &self.pause_table
    }

    /// Executes one `10 s` safety, schedule, fan, thermal, and core-delay evaluation tick.
    pub fn tick(
        &mut self,
        now_unix_secs: i64,
        snapshot: &RigSensorSnapshot,
    ) -> SafetyTickOutcome {
        let mut outcome = SafetyTickOutcome::default();
        if self.core_delay_started_at_unix_secs.is_none() {
            self.core_delay_started_at_unix_secs = Some(now_unix_secs);
        }
        let delay_start = self.core_delay_started_at_unix_secs.unwrap_or(now_unix_secs);

        let mut active_non_retired = 0usize;
        let mut scheduled_off_non_retired = 0usize;

        for state in &mut self.gpus {
            let gpu_id = state.policy.gpu_id;
            let pci = state.policy.pci_bus_id.clone();

            if state.policy.retired {
                continue;
            }
            active_non_retired += 1;

            let Some(mask) = self.pause_table.get_by_pci(&pci) else {
                continue;
            };

            // 1. Fixed-offset schedule evaluation (updates ONLY PauseReason::Schedule).
            let in_window = state
                .policy
                .schedule
                .is_active_at(now_unix_secs, state.policy.timezone);
            if in_window {
                mask.clear(PauseReason::Schedule);
            } else {
                mask.set(PauseReason::Schedule);
                scheduled_off_non_retired += 1;
            }

            // 2. Sample temperature for this GPU.
            let gpu_snap = snapshot.get_by_pci(pci.as_str());
            let temp_c = gpu_snap.and_then(|g| g.temperature_c);

            // 3. Thermal hysteresis, --strict-thermals, and --shutdown-temperature.
            if let Some(t) = temp_c {
                state.consecutive_null_ticks = 0;

                if let Some(shut) = state.policy.shutdown_temperature_c {
                    if t >= f32::from(shut) && outcome.emergency_shutdown.is_none() {
                        tracing::error!(
                            "CRITICAL: GPU {} ({}) reached {:.1} °C >= --shutdown-temperature {} °C",
                            gpu_id,
                            pci,
                            t,
                            shut
                        );
                        outcome.emergency_shutdown = Some(EmergencyShutdownTrigger {
                            gpu_id,
                            pci_bus_id: pci.clone(),
                            temperature_c: t,
                            threshold_c: shut,
                        });
                    }
                }

                if let Some(stop) = state.policy.temp_stop_c {
                    let start = state
                        .policy
                        .temp_start_c
                        .unwrap_or_else(|| stop.saturating_sub(DEFAULT_TEMP_HYSTERESIS_C));
                    if t >= f32::from(stop) {
                        state.tripped_by_overtemp = true;
                        state.tripped_by_strict_null = false;
                        mask.set(PauseReason::Thermal);
                    } else if t <= f32::from(start) {
                        state.tripped_by_overtemp = false;
                        state.tripped_by_strict_null = false;
                        mask.clear(PauseReason::Thermal);
                    } else if state.tripped_by_strict_null && !state.tripped_by_overtemp {
                        // Recovered from strict-thermals sensor-loss latch while below `stop`.
                        state.tripped_by_strict_null = false;
                        mask.clear(PauseReason::Thermal);
                    }
                } else if state.tripped_by_strict_null {
                    state.tripped_by_strict_null = false;
                    mask.clear(PauseReason::Thermal);
                }
            } else {
                state.consecutive_null_ticks = state.consecutive_null_ticks.saturating_add(1);
                if state.policy.temp_stop_c.is_some() && !state.warned_thermal_degraded {
                    tracing::warn!(
                        "GPU {}: thermal/fan control degraded for this device (temperature sensor unavailable — thermal throttle disabled)",
                        gpu_id
                    );
                    state.warned_thermal_degraded = true;
                }
                if state.policy.strict_thermals
                    && state.consecutive_null_ticks >= STRICT_THERMAL_NULL_LATCH_TICKS
                {
                    state.tripped_by_strict_null = true;
                    mask.set(PauseReason::Thermal);
                }
            }

            // 4. Closed-loop or static fan control.
            if state.policy.num_fans == 0 {
                if (state.policy.fan_target_c.is_some() || state.policy.fan_pct.is_some())
                    && !state.warned_no_fans
                {
                    tracing::warn!(
                        "GPU {}: num_fans == 0 — skipping fan control cleanly",
                        gpu_id
                    );
                    state.warned_no_fans = true;
                }
            } else if let Some(target_c) = state.policy.fan_target_c {
                let min_pct = state.policy.fan_min_pct;
                let max_pct = state.policy.fan_max_pct;

                if let Some(t) = temp_c {
                    state.warned_fan_degraded = false;
                    let cur = state.current_fan_duty.unwrap_or_else(|| {
                        gpu_snap
                            .and_then(|g| g.fan_pct)
                            .unwrap_or(min_pct.max(50))
                            .clamp(min_pct, max_pct)
                    });
                    let target_f = f32::from(target_c);
                    let next = if t > target_f + FAN_DEADBAND_C {
                        cur.saturating_add(FAN_SLEW_STEP_PCT).min(max_pct)
                    } else if t < target_f - FAN_DEADBAND_C {
                        cur.saturating_sub(FAN_SLEW_STEP_PCT).max(min_pct)
                    } else {
                        cur
                    };

                    if state.current_fan_duty != Some(next) {
                        state.current_fan_duty = Some(next);
                        state.miner_owns_manual_fan = true;
                        outcome.fan_commands.push(FanCommand {
                            gpu_id,
                            pci_bus_id: pci.clone(),
                            duty_pct: next,
                            reason: FanCommandReason::ClosedLoopStep,
                        });
                    } else if !state.miner_owns_manual_fan {
                        state.miner_owns_manual_fan = true;
                        outcome.fan_commands.push(FanCommand {
                            gpu_id,
                            pci_bus_id: pci.clone(),
                            duty_pct: next,
                            reason: FanCommandReason::ClosedLoopStep,
                        });
                    }
                } else if state.miner_owns_manual_fan {
                    if !state.warned_fan_degraded {
                        tracing::warn!(
                            "GPU {}: fan control degraded (temp unavailable) — holding safe duty {}%",
                            gpu_id,
                            max_pct
                        );
                        state.warned_fan_degraded = true;
                    }
                    if state.current_fan_duty != Some(max_pct) {
                        state.current_fan_duty = Some(max_pct);
                        outcome.fan_commands.push(FanCommand {
                            gpu_id,
                            pci_bus_id: pci.clone(),
                            duty_pct: max_pct,
                            reason: FanCommandReason::SensorLossSafeHold,
                        });
                    }
                }
            } else if let Some(static_pct) = state.policy.fan_pct {
                if !state.static_fan_applied {
                    let clamped = static_pct.min(100);
                    state.static_fan_applied = true;
                    state.current_fan_duty = Some(clamped);
                    state.miner_owns_manual_fan = true;
                    outcome.fan_commands.push(FanCommand {
                        gpu_id,
                        pci_bus_id: pci.clone(),
                        duty_pct: clamped,
                        reason: FanCommandReason::StaticPin,
                    });
                }
            }

            // 5. Delayed core offset application (`--gpu-core-delay`).
            if state.policy.has_core_oc
                && state.policy.core_delay_secs > 0
                && !state.core_delay_applied
                && now_unix_secs.saturating_sub(delay_start) >= state.policy.core_delay_secs as i64
            {
                state.core_delay_applied = true;
                outcome.delayed_core_ready.push((gpu_id, pci));
            }
        }

        let all_off = active_non_retired > 0 && scheduled_off_non_retired == active_non_retired;
        outcome.all_gpus_scheduled_off = all_off;
        if all_off != self.prev_all_scheduled_off {
            if all_off {
                tracing::info!("schedule: all GPUs scheduled-off — dropping pool connection");
            } else {
                tracing::info!("schedule: GPU entered active window — reconnecting pool");
            }
            outcome.schedule_pool_transition = Some(all_off);
            self.prev_all_scheduled_off = all_off;
        }

        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::{GpuTelemetrySnapshot, TelemetryHealth};

    fn snap_with_temp(pci: &str, temp: Option<f32>, fan: Option<u8>) -> RigSensorSnapshot {
        RigSensorSnapshot {
            sampled_at_unix_ms: 1000,
            sensors_disabled: false,
            gpus: vec![GpuTelemetrySnapshot {
                pci_bus_id: pci.into(),
                sampled_at_unix_ms: 1000,
                health: TelemetryHealth::Ok,
                temperature_c: temp,
                hotspot_c: temp.map(|t| t + 5.0),
                fan_pct: fan,
                fan_rpm: Some(1500),
                power_w: Some(150.0),
                power_default_w: Some(220.0),
                power_min_w: Some(150.0),
                power_max_w: Some(250.0),
                core_clock_mhz: Some(2100),
                mem_clock_mhz: Some(500),
                utilization_pct: Some(99),
            }],
        }
    }

    #[test]
    fn closed_loop_fan_stepping_deadband_and_sensor_loss_safe_hold() {
        let pci = PciBusId::parse("09:00.0").unwrap();
        let pause = Arc::new(RigPauseTable::new([pci.clone()]));
        let policy = GpuSafetyPolicy {
            gpu_id: 0,
            pci_bus_id: pci.clone(),
            fan_pct: Some(50),
            fan_target_c: Some(64),
            fan_min_pct: 30,
            fan_max_pct: 95,
            ..Default::default()
        };
        let mut loop_ctl = SafetyLoop::new(pause, vec![policy]).unwrap();

        // Within ±1 °C deadband (64.5 °C vs target 64 °C): keeps initial 50%.
        let out = loop_ctl.tick(100, &snap_with_temp("0000:09:00.0", Some(64.5), Some(50)));
        assert_eq!(out.fan_commands.len(), 0);

        // Above target + 1 °C (67.0 °C): steps +3% -> 53%.
        let out = loop_ctl.tick(110, &snap_with_temp("0000:09:00.0", Some(67.0), Some(50)));
        assert_eq!(out.fan_commands.len(), 1);
        assert_eq!(out.fan_commands[0].duty_pct, 53);

        // Below target - 1 °C (60.0 °C): steps -3% -> 50%.
        let out = loop_ctl.tick(120, &snap_with_temp("0000:09:00.0", Some(60.0), Some(53)));
        assert_eq!(out.fan_commands.len(), 1);
        assert_eq!(out.fan_commands[0].duty_pct, 50);

        // Sensor drops to None while miner owns manual fan -> jumps safely to fan_max (95%).
        let out = loop_ctl.tick(130, &snap_with_temp("0000:09:00.0", None, Some(50)));
        assert_eq!(out.fan_commands.len(), 1);
        assert_eq!(out.fan_commands[0].duty_pct, 95);
        assert_eq!(out.fan_commands[0].reason, FanCommandReason::SensorLossSafeHold);
    }

    #[test]
    fn thermal_hysteresis_strict_latch_and_api_bit_isolation() {
        let pci = PciBusId::parse("09:00.0").unwrap();
        let pause = Arc::new(RigPauseTable::new([pci.clone()]));
        pause.get_by_pci(&pci).unwrap().set(PauseReason::Api);

        let policy = GpuSafetyPolicy {
            gpu_id: 0,
            pci_bus_id: pci.clone(),
            temp_stop_c: Some(80),
            temp_start_c: None, // defaults to 70 °C
            strict_thermals: true,
            ..Default::default()
        };
        let mut loop_ctl = SafetyLoop::new(pause.clone(), vec![policy]).unwrap();

        // Hit 80 °C -> Thermal bit set alongside Api bit.
        loop_ctl.tick(10, &snap_with_temp("0000:09:00.0", Some(80.0), Some(60)));
        assert!(pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Thermal));
        assert!(pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Api));

        // Drops to 75 °C (> start 70 °C) -> stays thermally paused!
        loop_ctl.tick(20, &snap_with_temp("0000:09:00.0", Some(75.0), Some(60)));
        assert!(pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Thermal));

        // Drops to 70 °C (<= start) -> clears Thermal bit, NEVER clears Api bit!
        loop_ctl.tick(30, &snap_with_temp("0000:09:00.0", Some(70.0), Some(60)));
        assert!(!pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Thermal));
        assert!(pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Api));

        // 3 consecutive null temperature ticks -> strict_thermals latches Thermal!
        loop_ctl.tick(40, &snap_with_temp("0000:09:00.0", None, None));
        assert!(!pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Thermal));
        loop_ctl.tick(50, &snap_with_temp("0000:09:00.0", None, None));
        assert!(!pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Thermal));
        loop_ctl.tick(60, &snap_with_temp("0000:09:00.0", None, None));
        assert!(pause.get_by_pci(&pci).unwrap().is_set(PauseReason::Thermal));
    }

    #[test]
    fn schedule_all_off_signal_and_core_delay() {
        let pci0 = PciBusId::parse("01:00.0").unwrap();
        let pci1 = PciBusId::parse("09:00.0").unwrap();
        let pause = Arc::new(RigPauseTable::new([pci0.clone(), pci1.clone()]));
        let sched = GpuSchedule::parse("00:00-06:00").unwrap();

        let policies = vec![
            GpuSafetyPolicy {
                gpu_id: 0,
                pci_bus_id: pci0.clone(),
                schedule: sched.clone(),
                core_delay_secs: 20,
                has_core_oc: true,
                ..Default::default()
            },
            GpuSafetyPolicy {
                gpu_id: 1,
                pci_bus_id: pci1.clone(),
                schedule: sched,
                ..Default::default()
            },
        ];
        let mut loop_ctl = SafetyLoop::new(pause.clone(), policies).unwrap();

        let snap = RigSensorSnapshot::default();
        // 08:00 UTC -> outside 00:00-06:00 -> all GPUs scheduled off!
        let out = loop_ctl.tick(8 * 3600, &snap);
        assert!(out.all_gpus_scheduled_off);
        assert_eq!(out.schedule_pool_transition, Some(true));
        assert!(out.delayed_core_ready.is_empty());

        // 08:00:20 UTC -> core delay ready!
        let out2 = loop_ctl.tick(8 * 3600 + 20, &snap);
        assert_eq!(out2.delayed_core_ready, vec![(0, pci0.clone())]);

        // 02:00 UTC next day -> inside 00:00-06:00 -> pool reconnects!
        let out3 = loop_ctl.tick(26 * 3600, &snap);
        assert!(!out3.all_gpus_scheduled_off);
        assert_eq!(out3.schedule_pool_transition, Some(false));
    }
}
