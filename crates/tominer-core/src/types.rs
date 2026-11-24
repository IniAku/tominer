//! Canonical domain types for devices, sensors, lifecycle state, and runtime snapshots.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

/// Schema version for `--list-devices --json` and `GET /summary`.
pub const SCHEMA_VERSION: u32 = 1;

/// Canonical algorithm identifier for PearlHash-only `tominer`.
pub const CANONICAL_ALGO: &str = "pearl";

/// Errors returned when parsing a PCI Bus-Device-Function identifier.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PciBusIdError {
    #[error("invalid PCI bus ID '{input}': expected BB:DD.F or DDDD:BB:DD.F with lowercase/uppercase hex digits")]
    InvalidFormat { input: String },
}

/// Canonical PCI Bus-Device-Function address normalized to lowercase `dddd:bb:dd.f`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PciBusId(String);

impl PciBusId {
    /// Parses either `BB:DD.F` (defaulting domain to `0000`) or `DDDD:BB:DD.F` with strict
    /// ASCII hex validation and normalizes to lowercase `dddd:bb:dd.f`.
    pub fn parse(input: &str) -> Result<Self, PciBusIdError> {
        let trimmed = input.trim();
        let (domain, rest) = match trimmed.split_once(':') {
            Some((first, after_first)) => match after_first.split_once(':') {
                Some((bus, dev_func)) => (first, (bus, dev_func)),
                None => ("0000", (first, after_first)),
            },
            None => {
                return Err(PciBusIdError::InvalidFormat {
                    input: input.to_string(),
                })
            }
        };

        let (bus, dev_func) = rest;
        let Some((device, function)) = dev_func.split_once('.') else {
            return Err(PciBusIdError::InvalidFormat {
                input: input.to_string(),
            });
        };

        let valid_lengths =
            domain.len() == 4 && bus.len() == 2 && device.len() == 2 && function.len() == 1;
        let valid_hex = domain.bytes().all(|b| b.is_ascii_hexdigit())
            && bus.bytes().all(|b| b.is_ascii_hexdigit())
            && device.bytes().all(|b| b.is_ascii_hexdigit())
            && function.bytes().all(|b| b.is_ascii_hexdigit());

        if !valid_lengths || !valid_hex {
            return Err(PciBusIdError::InvalidFormat {
                input: input.to_string(),
            });
        }

        let normalized = format!(
            "{}:{}:{}.{}",
            domain.to_ascii_lowercase(),
            bus.to_ascii_lowercase(),
            device.to_ascii_lowercase(),
            function.to_ascii_lowercase()
        );
        Ok(Self(normalized))
    }

    /// Returns the normalized lowercase `dddd:bb:dd.f` string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for PciBusId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PciBusId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for PciBusId {
    type Err = PciBusIdError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl Serialize for PciBusId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for PciBusId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// Supported GPU hardware vendors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceVendor {
    Nvidia,
    Amd,
}

impl fmt::Display for DeviceVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvidia => f.write_str("nvidia"),
            Self::Amd => f.write_str("amd"),
        }
    }
}

/// Supported native GPU compute backends (zero OpenCL / Mesa Rusticl).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeBackendKind {
    Cuda,
    Hip,
}

impl fmt::Display for ComputeBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cuda => f.write_str("cuda"),
            Self::Hip => f.write_str("hip"),
        }
    }
}

/// Device inventory entry emitted by `--list-devices --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceDescriptor {
    pub id: u32,
    pub vendor: DeviceVendor,
    pub name: String,
    pub pci_bus_id: PciBusId,
    pub uuid: String,
    pub arch_target: String,
    pub vram_mib: u64,
    pub compute_units: u32,
    pub backend: ComputeBackendKind,
    pub telemetry_available: bool,
}

/// Top-level JSON report emitted by `--list-devices --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceListReport {
    pub schema_version: u32,
    pub devices: Vec<DeviceDescriptor>,
}

impl DeviceListReport {
    /// Constructs a v1 device list report.
    pub fn new(devices: Vec<DeviceDescriptor>) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            devices,
        }
    }
}

/// Compact device descriptor reported by a worker in IPC `WorkerReady`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerDeviceDescriptor {
    pub id: u32,
    pub vendor: DeviceVendor,
    pub name: String,
    pub pci_bus_id: PciBusId,
    pub uuid: String,
    pub arch_target: String,
    pub vram_mib: u64,
    pub compute_units: u32,
    pub backend: ComputeBackendKind,
    pub active_lane: String,
}

/// Explicit per-GPU lifecycle state (never silent zero hashrate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuLifecycleState {
    Initializing,
    VramChecking,
    SelfTesting,
    Mining,
    Paused,
    Faulted,
    Retired,
}

impl GpuLifecycleState {
    /// Returns `true` once the GPU has passed init and mandatory self-tests.
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Mining | Self::Paused)
    }
}

impl fmt::Display for GpuLifecycleState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initializing => f.write_str("initializing"),
            Self::VramChecking => f.write_str("vram_checking"),
            Self::SelfTesting => f.write_str("self_testing"),
            Self::Mining => f.write_str("mining"),
            Self::Paused => f.write_str("paused"),
            Self::Faulted => f.write_str("faulted"),
            Self::Retired => f.write_str("retired"),
        }
    }
}

/// Overall worker runtime stage exposed by `GET /readyz`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeStage {
    Initializing,
    VramCheck,
    GpuSelftest,
    Mining,
    Draining,
    ShuttingDown,
}

impl RuntimeStage {
    /// Returns `true` when the miner is ready to serve mining traffic (`GET /readyz` -> `200`).
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Mining)
    }
}

/// Independent pause bit sources combined via bitwise OR in [`crate::pause_mask::PauseMask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PauseReason {
    Thermal,
    Schedule,
    Api,
}

impl fmt::Display for PauseReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Thermal => f.write_str("thermal"),
            Self::Schedule => f.write_str("schedule"),
            Self::Api => f.write_str("api"),
        }
    }
}

/// Honest GPU telemetry sensor readings.
///
/// Every numeric sensor is an `Option<...>` that serializes strictly as JSON `null`
/// when unavailable — never fabricated as `0`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuSensors {
    pub utilization_pct: Option<u8>,
    pub temperature_c: Option<f64>,
    pub hotspot_c: Option<f64>,
    pub memory_temp_c: Option<f64>,
    pub fan_pct: Option<u8>,
    pub fan_rpm: Option<u32>,
    pub power_w: Option<f64>,
    pub mem_clock_mhz: Option<u32>,
    pub core_clock_mhz: Option<u32>,
}

/// Per-GPU runtime snapshot serialized inside `GET /summary`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuRuntimeSnapshot {
    pub id: u32,
    pub name: String,
    pub vendor: DeviceVendor,
    pub arch: String,
    pub pci_bus_id: PciBusId,
    #[serde(flatten)]
    pub sensors: GpuSensors,
    pub hashrate: f64,
    pub hashrate_per_watt: Option<f64>,
    pub accepted_shares: u64,
    pub invalid_shares: u64,
    pub compute_errors: u64,
    pub status: GpuLifecycleState,
    pub paused_by: Vec<PauseReason>,
    pub error: Option<String>,
    pub quarantined_vram_mib: u32,
    pub active_lane: Option<String>,
}

/// Alias matching telemetry/API design naming for per-GPU runtime snapshots.
pub type GpuSnapshot = GpuRuntimeSnapshot;

/// Active PearlHash/NoisyGEMM geometry reported per GPU in `/summary` telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveGeometrySnapshot {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub tile_h: u32,
    pub tile_w: u32,
}

/// Opt-in per-iteration GPU stage timing breakdown (`--iter-profile`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct IterProfileSnapshot {
    pub samples: u64,
    pub prep_ms: f64,
    pub gemm_ms: f64,
    pub d2h_ms: f64,
    pub sync_wait_ms: f64,
    pub blake3_hits: u64,
}

/// Extended per-GPU telemetry attached side-by-side to [`RigRuntimeSnapshot`] so existing
/// [`GpuRuntimeSnapshot`] struct literals stay backwards-compatible across crates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuExtendedTelemetry {
    pub nonces_per_sec: f64,
    pub geometry: Option<ActiveGeometrySnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iter_profile: Option<IterProfileSnapshot>,
}

/// Active pool snapshot serialized inside `GET /summary`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoolRuntimeSnapshot {
    pub url: String,
    pub ping_ms: Option<u64>,
    pub difficulty: Option<f64>,
    pub connected: bool,
    pub user: String,
    pub wallet: String,
    pub worker: String,
    pub index: usize,
    pub pools: Vec<String>,
}

/// Rig-wide runtime snapshot serialized by `GET /summary` (`schema_version = 1`, `algo = "pearl"`,
/// `dev_fee_percent = 0.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RigRuntimeSnapshot {
    pub schema_version: u32,
    pub version: String,
    pub algo: String,
    pub uptime: u64,
    pub pool: PoolRuntimeSnapshot,
    pub dev_fee_percent: f64,
    pub hashrate: f64,
    pub hashrate_1m: f64,
    pub hashrate_15m: f64,
    pub hashrate_1h: f64,
    pub hashrate_6h: f64,
    pub power_w: Option<f64>,
    pub hashrate_per_watt: Option<f64>,
    pub accepted_shares: u64,
    pub invalid_shares: u64,
    pub stale_shares: u64,
    pub efficiency_pct: f64,
    pub last_share_at: Option<u64>,
    pub eta_share_secs: Option<f64>,
    pub effort_pct: Option<f64>,
    pub stage: RuntimeStage,
    pub gpus: Vec<GpuRuntimeSnapshot>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub gpu_telemetry: BTreeMap<u32, GpuExtendedTelemetry>,
}

impl RigRuntimeSnapshot {
    /// Creates a new rig runtime snapshot with canonical `schema_version = 1`, `algo = "pearl"`,
    /// and `dev_fee_percent = 0.0`.
    pub fn new(
        version: impl Into<String>,
        pool: PoolRuntimeSnapshot,
        gpus: Vec<GpuRuntimeSnapshot>,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            version: version.into(),
            algo: CANONICAL_ALGO.to_string(),
            uptime: 0,
            pool,
            dev_fee_percent: 0.0,
            hashrate: 0.0,
            hashrate_1m: 0.0,
            hashrate_15m: 0.0,
            hashrate_1h: 0.0,
            hashrate_6h: 0.0,
            power_w: None,
            hashrate_per_watt: None,
            accepted_shares: 0,
            invalid_shares: 0,
            stale_shares: 0,
            efficiency_pct: 100.0,
            last_share_at: None,
            eta_share_secs: None,
            effort_pct: None,
            stage: RuntimeStage::Initializing,
            gpus,
            gpu_telemetry: BTreeMap::new(),
        }
    }

    /// Attaches or updates extended per-GPU telemetry (`nonces_per_sec`, active geometry,
    /// and optional `--iter-profile` stage timings) keyed by logical GPU id.
    pub fn set_gpu_telemetry(&mut self, gpu_id: u32, telemetry: GpuExtendedTelemetry) {
        self.gpu_telemetry.insert(gpu_id, telemetry);
    }

    /// Looks up extended telemetry recorded for `gpu_id`.
    pub fn gpu_extended_telemetry(&self, gpu_id: u32) -> Option<&GpuExtendedTelemetry> {
        self.gpu_telemetry.get(&gpu_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pci_bus_id_normalizes_short_and_full_forms() {
        assert_eq!(
            PciBusId::parse("09:00.0").unwrap().as_str(),
            "0000:09:00.0"
        );
        assert_eq!(
            PciBusId::parse("0000:0A:1F.7").unwrap().as_str(),
            "0000:0a:1f.7"
        );
        assert_eq!(
            PciBusId::parse("  ABCD:12:34.5 ").unwrap().as_str(),
            "abcd:12:34.5"
        );
    }

    #[test]
    fn pci_bus_id_rejects_malformed_inputs() {
        for bad in [
            "",
            "09:00",
            "09:00.00",
            "000:09:00.0",
            "00000:09:00.0",
            "0000:GG:00.0",
            "0000:09:00.g",
            "0000:+9:00.0",
            "09:00.0:1",
            "bad_pci",
        ] {
            assert!(PciBusId::parse(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn gpu_sensors_serialize_none_strictly_as_null() {
        let sensors = GpuSensors::default();
        let v = serde_json::to_value(&sensors).unwrap();
        let obj = v.as_object().unwrap();
        for key in [
            "utilization_pct",
            "temperature_c",
            "hotspot_c",
            "memory_temp_c",
            "fan_pct",
            "fan_rpm",
            "power_w",
            "mem_clock_mhz",
            "core_clock_mhz",
        ] {
            assert_eq!(obj.get(key), Some(&serde_json::Value::Null), "key {key}");
        }
    }

    #[test]
    fn rig_summary_schema_invariants() {
        let pool = PoolRuntimeSnapshot {
            url: "stratum+tcp://127.0.0.1:3333".into(),
            ping_ms: Some(12),
            difficulty: Some(1024.0),
            connected: true,
            user: "prl1qtest".into(),
            wallet: "prl1qtest".into(),
            worker: "rig0".into(),
            index: 0,
            pools: vec!["stratum+tcp://127.0.0.1:3333".into()],
        };
        let gpu = GpuRuntimeSnapshot {
            id: 0,
            name: "AMD Radeon RX 6700 XT".into(),
            vendor: DeviceVendor::Amd,
            arch: "gfx1031".into(),
            pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
            sensors: GpuSensors::default(),
            hashrate: 123.4,
            hashrate_per_watt: None,
            accepted_shares: 5,
            invalid_shares: 0,
            compute_errors: 0,
            status: GpuLifecycleState::Mining,
            paused_by: vec![],
            error: None,
            quarantined_vram_mib: 0,
            active_lane: Some("rdna2_dot4_gfx1031".into()),
        };
        let mut snap = RigRuntimeSnapshot::new("1.0.0", pool, vec![gpu]);
        snap.set_gpu_telemetry(
            0,
            GpuExtendedTelemetry {
                nonces_per_sec: 15.5,
                geometry: Some(ActiveGeometrySnapshot {
                    m: 16_385,
                    n: 65_536,
                    k: 8_192,
                    tile_h: 16,
                    tile_w: 12,
                }),
                iter_profile: None,
            },
        );
        let json = serde_json::to_value(&snap).unwrap();
        assert_eq!(json["schema_version"], 1);
        assert_eq!(json["algo"], "pearl");
        assert_eq!(json["dev_fee_percent"], 0.0);
        assert_eq!(json["gpus"][0]["pci_bus_id"], "0000:09:00.0");
        assert_eq!(json["gpus"][0]["temperature_c"], serde_json::Value::Null);
        assert_eq!(json["gpus"][0]["status"], "mining");
        assert_eq!(json["gpu_telemetry"]["0"]["nonces_per_sec"], 15.5);
        assert_eq!(json["gpu_telemetry"]["0"]["geometry"]["tile_w"], 12);
    }

    #[test]
    fn device_list_report_schema_version_is_one() {
        let report = DeviceListReport::new(vec![DeviceDescriptor {
            id: 0,
            vendor: DeviceVendor::Amd,
            name: "AMD Radeon RX 6700 XT".into(),
            pci_bus_id: PciBusId::parse("0000:09:00.0").unwrap(),
            uuid: "0x1002:0x73df:0000:09:00.0".into(),
            arch_target: "gfx1031".into(),
            vram_mib: 12272,
            compute_units: 40,
            backend: ComputeBackendKind::Hip,
            telemetry_available: true,
        }]);
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["schema_version"], 1);
        assert_eq!(json["devices"][0]["vendor"], "amd");
        assert_eq!(json["devices"][0]["backend"], "hip");
    }
}
