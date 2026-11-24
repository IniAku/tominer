//! Unprivileged always-on telemetry, `10 s` safety/schedule loop, opt-in OC with rollback,
//! and hybrid autotuner (`crates/tominer-hwmon`).

pub mod adl2;
pub mod amdgpu_sysfs;
pub mod nvapi;
pub mod nvml;
pub mod nvml_memlock;
pub mod oc;
pub mod safety_loop;
pub mod sampler;

/// Compile-time embedded Schema v1 offline OC preset catalog from workspace root `presets.toml`.
pub const EMBEDDED_PRESETS_TOML: &str = include_str!("../../../presets.toml");

pub use oc::helper_ipc::{
    read_helper_frame, write_helper_frame, HelperFrameReader, OcHelperRequest, OcHelperResponse,
    PeerCredentials, HELPER_IPC_PROTOCOL_VERSION, HELPER_LEASE_SECS,
};
#[cfg(any(unix, windows))]
pub use oc::helper_ipc::OcHelperClient;
#[cfg(target_os = "linux")]
pub use oc::helper_ipc::extract_peer_credentials;
pub use oc::presets::{
    format_dry_run_table, resolve_oc_plans, CatalogSource, OcPlanSource, OcProfileSpec,
    PresetCatalog, PresetEntry, PresetTargetDevice, ResolvedGpuOcPlan,
};
pub use oc::rollback::{GpuBaselineSnapshot, OcController, OC_BASELINE_FILENAME};
pub use oc::tuner::{
    checkpoint_path, default_tuned_output_path, StepMeasurement, TuneAction, TuneCandidate,
    TuneCheckpoint, TuneConfig, TuneDeviceMetadata, TuneStage, TuneStateMachine,
    TunedProfileToml,
};
pub use oc::{
    DevicePin, GpuOcSpec, InProcessOcBackend, InProcessOcConfig, MockOcBackend, OcApplyResult,
    OcApplyStatus, OcBackend, OcError,
};
pub use safety_loop::{
    EmergencyShutdownTrigger, FanCommand, FanCommandReason, GpuSafetyPolicy, SafetyConfigError,
    SafetyLoop, SafetyTickOutcome, CONTROL_TICK_SECS, DEFAULT_FAN_MAX_PCT, DEFAULT_FAN_MIN_PCT,
    DEFAULT_TEMP_HYSTERESIS_C, FAN_DEADBAND_C, FAN_SLEW_STEP_PCT, STRICT_THERMAL_NULL_LATCH_TICKS,
};
pub use sampler::{
    GpuHardwareInfo, GpuSensorSampler, GpuTelemetrySnapshot, RigSensorSnapshot, SamplerConfig,
    TelemetryHealth, MAX_PLAUSIBLE_TEMP_C, MIN_PLAUSIBLE_TEMP_C, SAMPLER_POLL_INTERVAL,
    SAMPLER_THREAD_NAME,
};
