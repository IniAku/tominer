//! Unprivileged always-on `gpu-sensor-sampler` OS thread (`2 s` cadence, `ArcSwap`).
//!
//! Missing or failed sensor reads strictly yield `None` (JSON `null`) — never fabricated `0`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use tominer_core::types::{GpuSensors, PciBusId};

use crate::adl2::Adl2Backend;
use crate::amdgpu_sysfs::{
    discover_amd_devices, discover_amd_devices_at, AmdSysfsDevice, AmdSysfsSample,
};
use crate::nvml::{NvmlBackend, NvmlSample};

/// Default polling interval for `gpu-sensor-sampler` (`2 s`).
pub const SAMPLER_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Minimum plausible GPU temperature (°C); readings below are rejected as driver glitches.
pub const MIN_PLAUSIBLE_TEMP_C: f32 = -40.0;

/// Maximum plausible GPU temperature (°C); readings above are rejected as driver glitches.
pub const MAX_PLAUSIBLE_TEMP_C: f32 = 150.0;

/// OS thread name for the unprivileged sensor sampler.
pub const SAMPLER_THREAD_NAME: &str = "tominer-hwmon-samp";

/// Health status of a GPU's telemetry feed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum TelemetryHealth {
    Ok,
    Degraded {
        missing: Vec<String>,
        reason: String,
    },
    Unavailable {
        reason: String,
    },
}

impl TelemetryHealth {
    pub fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }

    pub fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable { .. })
    }
}

/// Canonical per-GPU telemetry snapshot published every 2 s by `gpu-sensor-sampler`.
///
/// Unavailable or failed reads are strictly `None` (JSON `null`), never `0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuTelemetrySnapshot {
    pub pci_bus_id: String,
    pub sampled_at_unix_ms: u64,
    pub health: TelemetryHealth,
    pub temperature_c: Option<f32>,
    pub hotspot_c: Option<f32>,
    pub fan_pct: Option<u8>,
    pub fan_rpm: Option<u32>,
    pub power_w: Option<f32>,
    pub power_default_w: Option<f32>,
    pub power_min_w: Option<f32>,
    pub power_max_w: Option<f32>,
    pub core_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub utilization_pct: Option<u8>,
}

impl GpuTelemetrySnapshot {
    /// Constructs an unavailable snapshot with every numeric sensor set to `None` (`null`).
    pub fn unavailable(
        pci_bus_id: impl Into<String>,
        sampled_at_unix_ms: u64,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            pci_bus_id: pci_bus_id.into(),
            sampled_at_unix_ms,
            health: TelemetryHealth::Unavailable {
                reason: reason.into(),
            },
            temperature_c: None,
            hotspot_c: None,
            fan_pct: None,
            fan_rpm: None,
            power_w: None,
            power_default_w: None,
            power_min_w: None,
            power_max_w: None,
            core_clock_mhz: None,
            mem_clock_mhz: None,
            utilization_pct: None,
        }
    }

    /// Converts into `tominer_core::types::GpuSensors` for `/summary` and `/metrics` consumers.
    pub fn to_core_sensors(&self) -> GpuSensors {
        GpuSensors {
            utilization_pct: self.utilization_pct,
            temperature_c: self.temperature_c.map(f64::from),
            hotspot_c: self.hotspot_c.map(f64::from),
            memory_temp_c: None,
            fan_pct: self.fan_pct,
            fan_rpm: self.fan_rpm,
            power_w: self.power_w.map(f64::from),
            mem_clock_mhz: self.mem_clock_mhz,
            core_clock_mhz: self.core_clock_mhz,
        }
    }

    /// Enforces physical sanity bounds across all numeric sensor fields.
    ///
    /// Implausible temperatures (`< -40.0 °C` or `> 150.0 °C` or non-finite), out-of-range
    /// percentages (`> 100%`), and negative/non-finite powers are rejected to `None` with `WARN`.
    pub fn sanitize(&mut self) {
        let mut rejected = Vec::new();

        if let Some(t) = self.temperature_c {
            if !t.is_finite() || !(MIN_PLAUSIBLE_TEMP_C..=MAX_PLAUSIBLE_TEMP_C).contains(&t) {
                tracing::warn!(
                    "GPU {} rejected implausible temperature_c={} °C (outside -40..=150 °C) -> null",
                    self.pci_bus_id,
                    t
                );
                self.temperature_c = None;
                rejected.push("temperature_c".to_string());
            }
        }

        if let Some(t) = self.hotspot_c {
            if !t.is_finite() || !(MIN_PLAUSIBLE_TEMP_C..=MAX_PLAUSIBLE_TEMP_C).contains(&t) {
                tracing::warn!(
                    "GPU {} rejected implausible hotspot_c={} °C (outside -40..=150 °C) -> null",
                    self.pci_bus_id,
                    t
                );
                self.hotspot_c = None;
                rejected.push("hotspot_c".to_string());
            }
        }

        if let Some(pct) = self.fan_pct {
            if pct > 100 {
                tracing::warn!(
                    "GPU {} rejected implausible fan_pct={}% -> null",
                    self.pci_bus_id,
                    pct
                );
                self.fan_pct = None;
                rejected.push("fan_pct".to_string());
            }
        }

        if let Some(pct) = self.utilization_pct {
            if pct > 100 {
                tracing::warn!(
                    "GPU {} rejected implausible utilization_pct={}% -> null",
                    self.pci_bus_id,
                    pct
                );
                self.utilization_pct = None;
                rejected.push("utilization_pct".to_string());
            }
        }

        for (label, field) in [
            ("power_w", &mut self.power_w),
            ("power_default_w", &mut self.power_default_w),
            ("power_min_w", &mut self.power_min_w),
            ("power_max_w", &mut self.power_max_w),
        ] {
            if let Some(w) = *field {
                if !w.is_finite() || w < 0.0 || w > 2000.0 {
                    tracing::warn!(
                        "GPU {} rejected implausible {}={} W -> null",
                        self.pci_bus_id,
                        label,
                        w
                    );
                    *field = None;
                    rejected.push(label.to_string());
                }
            }
        }

        if !rejected.is_empty() {
            match &mut self.health {
                TelemetryHealth::Ok => {
                    self.health = TelemetryHealth::Degraded {
                        missing: rejected,
                        reason: "sensor failed physical sanity check".to_string(),
                    };
                }
                TelemetryHealth::Degraded { missing, .. } => {
                    for item in rejected {
                        if !missing.contains(&item) {
                            missing.push(item);
                        }
                    }
                }
                TelemetryHealth::Unavailable { .. } => {}
            }
        }
    }
}

/// Read-only hardware metadata and static limits queried per PCI bus ID via NVML,
/// Linux `amdgpu`/PCI sysfs, or Windows ADL2.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuHardwareInfo {
    pub pci_bus_id: String,
    pub pci_vendor_device: Option<(u16, u16)>,
    pub uuid: Option<String>,
    pub num_fans: Option<u32>,
    pub power_default_w: Option<f32>,
    pub power_min_w: Option<f32>,
    pub power_max_w: Option<f32>,
}

/// Rig-wide telemetry snapshot atomically published by [`GpuSensorSampler`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RigSensorSnapshot {
    pub sampled_at_unix_ms: u64,
    pub sensors_disabled: bool,
    pub gpus: Vec<GpuTelemetrySnapshot>,
}

impl RigSensorSnapshot {
    /// Looks up a GPU telemetry snapshot by canonical PCI bus ID (`dddd:bb:dd.f` or `bb:dd.f`).
    pub fn get_by_pci(&self, pci: &str) -> Option<&GpuTelemetrySnapshot> {
        let normalized = PciBusId::parse(pci).ok();
        self.gpus.iter().find(|g| {
            g.pci_bus_id.eq_ignore_ascii_case(pci)
                || normalized
                    .as_ref()
                    .is_some_and(|n| g.pci_bus_id.eq_ignore_ascii_case(n.as_str()))
        })
    }
}

/// Configuration for [`GpuSensorSampler`].
#[derive(Debug, Clone)]
pub struct SamplerConfig {
    /// `--gpu-sensors-disable`: emit strictly `null` sensors and skip hardware polling.
    pub disabled: bool,
    pub disable_amd: bool,
    pub disable_nvidia: bool,
    /// Optional ordered list of canonical PCI bus IDs to track; when empty, discovers all GPUs.
    pub target_pcis: Vec<PciBusId>,
    /// Override DRM sysfs root (defaults to `/sys/class/drm`).
    pub drm_sysfs_root: Option<PathBuf>,
    /// Polling cadence (defaults to `2 s`).
    pub poll_interval: Duration,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            disabled: false,
            disable_amd: false,
            disable_nvidia: false,
            target_pcis: Vec::new(),
            drm_sysfs_root: None,
            poll_interval: SAMPLER_POLL_INTERVAL,
        }
    }
}

struct SamplerBackends {
    amd_devices: HashMap<String, AmdSysfsDevice>,
    nvml: Option<NvmlBackend>,
    adl2: Option<Adl2Backend>,
    adl2_init_failed: bool,
}

impl SamplerBackends {
    fn open(cfg: &SamplerConfig) -> Self {
        if cfg.disabled {
            return Self {
                amd_devices: HashMap::new(),
                nvml: None,
                adl2: None,
                adl2_init_failed: false,
            };
        }

        let mut amd_devices = HashMap::new();
        let mut adl2 = None;
        #[allow(unused_mut)]
        let mut adl2_init_failed = false;

        if !cfg.disable_amd {
            let discovered = match &cfg.drm_sysfs_root {
                Some(root) => discover_amd_devices_at(root),
                None => discover_amd_devices(),
            };
            for dev in discovered {
                amd_devices.insert(dev.pci_bus_id.as_str().to_string(), dev);
            }

            #[cfg(windows)]
            {
                match Adl2Backend::try_open() {
                    Ok(opt) => adl2 = opt,
                    Err(e) => {
                        tracing::warn!("AMD ADL2 unavailable ({e}) — AMD Windows sensors will report null");
                        adl2_init_failed = true;
                    }
                }
            }
            #[cfg(not(windows))]
            {
                if let Ok(opt) = Adl2Backend::try_open() {
                    adl2 = opt;
                }
            }
        }

        let nvml = if !cfg.disable_nvidia {
            NvmlBackend::try_open()
        } else {
            None
        };

        Self {
            amd_devices,
            nvml,
            adl2,
            adl2_init_failed,
        }
    }

    fn sample_rig(&self, cfg: &SamplerConfig) -> RigSensorSnapshot {
        let now_ms = unix_now_ms();
        if cfg.disabled {
            let gpus = cfg
                .target_pcis
                .iter()
                .map(|pci| {
                    GpuTelemetrySnapshot::unavailable(
                        pci.as_str(),
                        now_ms,
                        "sensors disabled via --gpu-sensors-disable",
                    )
                })
                .collect();
            return RigSensorSnapshot {
                sampled_at_unix_ms: now_ms,
                sensors_disabled: true,
                gpus,
            };
        }

        let ordered_pcis: Vec<String> = if !cfg.target_pcis.is_empty() {
            cfg.target_pcis
                .iter()
                .map(|p| p.as_str().to_string())
                .collect()
        } else {
            let mut list: Vec<String> = self.amd_devices.keys().cloned().collect();
            if let Some(ref nvml) = self.nvml {
                for dev in nvml.discover_devices() {
                    let s = dev.pci_bus_id.as_str().to_string();
                    if !list.contains(&s) {
                        list.push(s);
                    }
                }
            }
            list.sort();
            list
        };

        let mut gpus = Vec::with_capacity(ordered_pcis.len());
        for pci_str in ordered_pcis {
            let mut snap = self.sample_single(&pci_str, now_ms);
            snap.sanitize();
            gpus.push(snap);
        }

        RigSensorSnapshot {
            sampled_at_unix_ms: now_ms,
            sensors_disabled: false,
            gpus,
        }
    }

    fn sample_single(&self, pci_str: &str, now_ms: u64) -> GpuTelemetrySnapshot {
        if let Some(amd) = self.amd_devices.get(pci_str) {
            return snapshot_from_amd(pci_str, now_ms, amd.read_sensors());
        }

        if let Ok(pci) = PciBusId::parse(pci_str) {
            if let Some(ref nvml) = self.nvml {
                if let Ok(sample) = nvml.read_sensors_by_pci(&pci) {
                    return snapshot_from_nvml(pci_str, now_ms, sample);
                }
            }

            if let Some(ref adl2) = self.adl2 {
                if let Ok(sample) = adl2.read_sensors_by_pci(&pci) {
                    let mut snap = GpuTelemetrySnapshot::unavailable(
                        pci_str,
                        now_ms,
                        "ADL2 partial telemetry",
                    );
                    snap.temperature_c = sample.temperature_c;
                    snap.hotspot_c = sample.hotspot_c;
                    snap.fan_pct = sample.fan_pct;
                    snap.fan_rpm = sample.fan_rpm;
                    snap.power_w = sample.power_w;
                    snap.core_clock_mhz = sample.core_clock_mhz;
                    snap.mem_clock_mhz = sample.mem_clock_mhz;
                    snap.utilization_pct = sample.utilization_pct;
                    if snap.temperature_c.is_some() || snap.power_w.is_some() {
                        snap.health = TelemetryHealth::Ok;
                    }
                    return snap;
                }
            }
        }

        let reason = if self.adl2_init_failed {
            "ADL2 initialization failed"
        } else {
            "no telemetry backend matched PCI bus ID"
        };
        GpuTelemetrySnapshot::unavailable(pci_str, now_ms, reason)
    }

    fn query_pci_vendor_device(&self, cfg: &SamplerConfig, pci: &PciBusId) -> Option<(u16, u16)> {
        if let Some(amd) = self.amd_devices.get(pci.as_str()) {
            if let Some(dev_id) = amd.device_id {
                return Some((amd.vendor_id, dev_id));
            }
        }
        if let Some(ref nvml) = self.nvml {
            if let Ok(pair) = nvml.query_pci_vendor_device(pci) {
                return Some(pair);
            }
        }
        if let Some(ref adl2) = self.adl2 {
            if let Ok(pair) = adl2.query_pci_vendor_device(pci) {
                return Some(pair);
            }
        }
        #[cfg(target_os = "linux")]
        if !cfg.disabled && cfg.drm_sysfs_root.is_none() {
            if let Some(pair) = read_linux_pci_vendor_device(pci) {
                return Some(pair);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = cfg;
        None
    }

    fn query_uuid(&self, pci: &PciBusId) -> Option<String> {
        if let Some(amd) = self.amd_devices.get(pci.as_str()) {
            return amd.unique_id.clone();
        }
        if let Some(ref nvml) = self.nvml {
            if let Ok(uuid) = nvml.query_uuid_by_pci(pci) {
                return uuid;
            }
        }
        None
    }

    fn query_num_fans(&self, pci: &PciBusId) -> Option<u32> {
        if let Some(amd) = self.amd_devices.get(pci.as_str()) {
            return Some(amd.count_fans());
        }
        if let Some(ref nvml) = self.nvml {
            if let Ok(count) = nvml.query_num_fans(pci) {
                return Some(count);
            }
        }
        if let Some(ref adl2) = self.adl2 {
            if let Ok(opt) = adl2.query_num_fans(pci) {
                return opt;
            }
        }
        None
    }

    fn query_power_limits_w(&self, pci: &PciBusId) -> (Option<f32>, Option<f32>, Option<f32>) {
        let sanitize_w = |opt: Option<f32>| -> Option<f32> {
            opt.filter(|&w| w.is_finite() && (0.0..=2000.0).contains(&w))
        };
        let raw = if let Some(amd) = self.amd_devices.get(pci.as_str()) {
            amd.read_power_limits_w()
        } else if let Some(ref nvml) = self.nvml {
            nvml.query_power_limits_w(pci)
                .unwrap_or((None, None, None))
        } else {
            (None, None, None)
        };
        (sanitize_w(raw.0), sanitize_w(raw.1), sanitize_w(raw.2))
    }

    fn query_hardware_info(&self, cfg: &SamplerConfig, pci: &PciBusId) -> GpuHardwareInfo {
        let (power_default_w, power_min_w, power_max_w) = self.query_power_limits_w(pci);
        GpuHardwareInfo {
            pci_bus_id: pci.as_str().to_string(),
            pci_vendor_device: self.query_pci_vendor_device(cfg, pci),
            uuid: self.query_uuid(pci),
            num_fans: self.query_num_fans(pci),
            power_default_w,
            power_min_w,
            power_max_w,
        }
    }
}

#[cfg(target_os = "linux")]
fn read_linux_pci_vendor_device(pci: &PciBusId) -> Option<(u16, u16)> {
    let base = std::path::Path::new("/sys/bus/pci/devices").join(pci.as_str());
    let parse_hex = |name: &str| -> Option<u16> {
        let raw = std::fs::read_to_string(base.join(name)).ok()?;
        let s = raw.trim();
        let hex = s
            .strip_prefix("0x")
            .or_else(|| s.strip_prefix("0X"))
            .unwrap_or(s);
        u16::from_str_radix(hex, 16).ok()
    };
    let v = parse_hex("vendor")?;
    let d = parse_hex("device")?;
    if v == 0 || d == 0 {
        None
    } else {
        Some((v, d))
    }
}

fn snapshot_from_amd(pci_str: &str, now_ms: u64, s: AmdSysfsSample) -> GpuTelemetrySnapshot {
    let health = if s.temperature_c.is_none() && s.power_w.is_none() && s.core_clock_mhz.is_none()
    {
        TelemetryHealth::Unavailable {
            reason: "amdgpu hwmon/drm attributes unreadable".to_string(),
        }
    } else if !s.missing_fields.is_empty() {
        TelemetryHealth::Degraded {
            missing: s.missing_fields,
            reason: "some amdgpu sysfs sensor files absent".to_string(),
        }
    } else {
        TelemetryHealth::Ok
    };

    GpuTelemetrySnapshot {
        pci_bus_id: pci_str.to_string(),
        sampled_at_unix_ms: now_ms,
        health,
        temperature_c: s.temperature_c,
        hotspot_c: s.hotspot_c,
        fan_pct: s.fan_pct,
        fan_rpm: s.fan_rpm,
        power_w: s.power_w,
        power_default_w: s.power_default_w,
        power_min_w: s.power_min_w,
        power_max_w: s.power_max_w,
        core_clock_mhz: s.core_clock_mhz,
        mem_clock_mhz: s.mem_clock_mhz,
        utilization_pct: s.utilization_pct,
    }
}

fn snapshot_from_nvml(pci_str: &str, now_ms: u64, s: NvmlSample) -> GpuTelemetrySnapshot {
    let health = if !s.missing_fields.is_empty() {
        TelemetryHealth::Degraded {
            missing: s.missing_fields,
            reason: "some NVML sensors unsupported or unreadable".to_string(),
        }
    } else {
        TelemetryHealth::Ok
    };

    GpuTelemetrySnapshot {
        pci_bus_id: pci_str.to_string(),
        sampled_at_unix_ms: now_ms,
        health,
        temperature_c: s.temperature_c,
        hotspot_c: s.hotspot_c,
        fan_pct: s.fan_pct,
        fan_rpm: s.fan_rpm,
        power_w: s.power_w,
        power_default_w: s.power_default_w,
        power_min_w: s.power_min_w,
        power_max_w: s.power_max_w,
        core_clock_mhz: s.core_clock_mhz,
        mem_clock_mhz: s.mem_clock_mhz,
        utilization_pct: s.utilization_pct,
    }
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Unprivileged always-on hardware sensor sampler running on a dedicated OS thread
/// (`tominer-hwmon-samp`) and publishing lock-free snapshots via `ArcSwap`.
pub struct GpuSensorSampler {
    cfg: SamplerConfig,
    backends: Arc<SamplerBackends>,
    latest: Arc<ArcSwap<RigSensorSnapshot>>,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl GpuSensorSampler {
    /// Performs a single synchronous sample without spawning the background thread.
    pub fn sample_once(cfg: &SamplerConfig) -> RigSensorSnapshot {
        if cfg.disabled {
            tracing::warn!(
                "--gpu-sensors-disable active: all GPU sensors report null and closed-loop fan/thermal cutoffs are disabled"
            );
        }
        let backends = SamplerBackends::open(cfg);
        backends.sample_rig(cfg)
    }

    /// Queries read-only hardware metadata (`(vendor_id, device_id)`, `uuid`, `num_fans`, and
    /// power limits) for `pci` using a custom [`SamplerConfig`] without spawning a thread.
    pub fn query_hardware_info_with_config(
        cfg: &SamplerConfig,
        pci: &PciBusId,
    ) -> GpuHardwareInfo {
        let backends = SamplerBackends::open(cfg);
        backends.query_hardware_info(cfg, pci)
    }

    /// Queries read-only hardware metadata for `pci` using default discovery backends.
    pub fn query_hardware_info_once(pci: &PciBusId) -> GpuHardwareInfo {
        Self::query_hardware_info_with_config(&SamplerConfig::default(), pci)
    }

    /// Queries `(vendor_id, device_id)` for `pci` via NVML, Linux `amdgpu`/PCI sysfs, or Windows ADL2.
    pub fn query_pci_vendor_device_once(pci: &PciBusId) -> Option<(u16, u16)> {
        let cfg = SamplerConfig::default();
        let backends = SamplerBackends::open(&cfg);
        backends.query_pci_vendor_device(&cfg, pci)
    }

    /// Queries the device UUID (`NVML` UUID or Linux `amdgpu` `unique_id`) for `pci`.
    pub fn query_uuid_once(pci: &PciBusId) -> Option<String> {
        let cfg = SamplerConfig::default();
        let backends = SamplerBackends::open(&cfg);
        backends.query_uuid(pci)
    }

    /// Queries controllable fan count (`0` for passive/fanless cards) for `pci`.
    pub fn query_num_fans_once(pci: &PciBusId) -> Option<u32> {
        let cfg = SamplerConfig::default();
        let backends = SamplerBackends::open(&cfg);
        backends.query_num_fans(pci)
    }

    /// Queries `(default_w, min_w, max_w)` power limits for `pci`.
    pub fn query_power_limits_w_once(pci: &PciBusId) -> (Option<f32>, Option<f32>, Option<f32>) {
        let cfg = SamplerConfig::default();
        let backends = SamplerBackends::open(&cfg);
        backends.query_power_limits_w(pci)
    }

    /// Starts the dedicated `tominer-hwmon-samp` background polling thread (`2 s` cadence)
    /// after publishing an initial synchronous snapshot so callers observe live sensors immediately.
    pub fn start(cfg: SamplerConfig) -> std::io::Result<Self> {
        if cfg.disabled {
            tracing::warn!(
                "--gpu-sensors-disable active: all GPU sensors report null and closed-loop fan/thermal cutoffs are disabled"
            );
        }

        let backends = Arc::new(SamplerBackends::open(&cfg));
        let initial = backends.sample_rig(&cfg);
        let latest = Arc::new(ArcSwap::from_pointee(initial));
        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));

        let backends_bg = Arc::clone(&backends);
        let latest_bg = Arc::clone(&latest);
        let stop_bg = Arc::clone(&stop_signal);
        let cfg_bg = cfg.clone();

        let thread = thread::Builder::new()
            .name(SAMPLER_THREAD_NAME.to_string())
            .spawn(move || {
                let (lock, cvar) = &*stop_bg;
                loop {
                    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        break;
                    }
                    let (guard, _) = cvar
                        .wait_timeout_while(guard, cfg_bg.poll_interval, |stopped| !*stopped)
                        .unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        break;
                    }
                    drop(guard);

                    let snap = backends_bg.sample_rig(&cfg_bg);
                    latest_bg.store(Arc::new(snap));
                }
            })?;

        Ok(Self {
            cfg,
            backends,
            latest,
            stop_signal,
            thread: Some(thread),
        })
    }

    /// Queries read-only hardware metadata (`(vendor_id, device_id)`, `uuid`, `num_fans`, and
    /// power limits) for `pci` using this sampler's already-open backends.
    pub fn query_hardware_info(&self, pci: &PciBusId) -> GpuHardwareInfo {
        self.backends.query_hardware_info(&self.cfg, pci)
    }

    /// Queries `(vendor_id, device_id)` for `pci` using this sampler's open backends.
    pub fn query_pci_vendor_device(&self, pci: &PciBusId) -> Option<(u16, u16)> {
        self.backends.query_pci_vendor_device(&self.cfg, pci)
    }

    /// Queries the hardware UUID (`NVML` UUID or Linux `amdgpu` `unique_id`) for `pci`.
    pub fn query_uuid(&self, pci: &PciBusId) -> Option<String> {
        self.backends.query_uuid(pci)
    }

    /// Queries controllable fan count (`0` for passive/fanless GPUs) for `pci`.
    pub fn query_num_fans(&self, pci: &PciBusId) -> Option<u32> {
        self.backends.query_num_fans(pci)
    }

    /// Queries `(default_w, min_w, max_w)` power limits for `pci`.
    pub fn query_power_limits_w(&self, pci: &PciBusId) -> (Option<f32>, Option<f32>, Option<f32>) {
        self.backends.query_power_limits_w(pci)
    }

    /// Returns the shared lock-free `ArcSwap<RigSensorSnapshot>` handle.
    pub fn shared_snapshot(&self) -> Arc<ArcSwap<RigSensorSnapshot>> {
        Arc::clone(&self.latest)
    }

    /// Loads the latest published [`RigSensorSnapshot`] without blocking.
    pub fn snapshot(&self) -> Arc<RigSensorSnapshot> {
        self.latest.load_full()
    }

    /// Returns the sampler configuration.
    pub fn config(&self) -> &SamplerConfig {
        &self.cfg
    }

    /// Signals the background sampler thread to stop and joins it gracefully.
    pub fn stop(&mut self) {
        let (lock, cvar) = &*self.stop_signal;
        if let Ok(mut stopped) = lock.lock() {
            *stopped = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for GpuSensorSampler {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_sanity_bounds_reject_implausible_sensors_to_null() {
        let mut snap = GpuTelemetrySnapshot {
            pci_bus_id: "0000:09:00.0".into(),
            sampled_at_unix_ms: 1,
            health: TelemetryHealth::Ok,
            temperature_c: Some(250.0), // > 150 °C glitch
            hotspot_c: Some(-55.0),     // < -40 °C glitch
            fan_pct: Some(120),         // > 100% glitch
            fan_rpm: Some(1500),
            power_w: Some(-5.0),        // negative glitch
            power_default_w: Some(211.0),
            power_min_w: Some(198.0),
            power_max_w: Some(211.0),
            core_clock_mhz: Some(2100),
            mem_clock_mhz: Some(500),
            utilization_pct: Some(101),
        };
        snap.sanitize();

        assert_eq!(snap.temperature_c, None);
        assert_eq!(snap.hotspot_c, None);
        assert_eq!(snap.fan_pct, None);
        assert_eq!(snap.power_w, None);
        assert_eq!(snap.utilization_pct, None);
        assert!(matches!(snap.health, TelemetryHealth::Degraded { .. }));
    }

    #[test]
    fn disabled_sampler_emits_strict_nulls_and_joins_cleanly() {
        let cfg = SamplerConfig {
            disabled: true,
            target_pcis: vec![PciBusId::parse("09:00.0").unwrap()],
            poll_interval: Duration::from_millis(50),
            ..Default::default()
        };
        let mut sampler = GpuSensorSampler::start(cfg).unwrap();
        let snap = sampler.snapshot();
        assert!(snap.sensors_disabled);
        assert_eq!(snap.gpus.len(), 1);
        let g = &snap.gpus[0];
        assert_eq!(g.temperature_c, None);
        assert_eq!(g.power_w, None);
        assert_eq!(g.fan_pct, None);
        assert!(g.health.is_unavailable());

        // Verify JSON serialization produces strict `null` rather than `0`.
        let json = serde_json::to_value(g).unwrap();
        assert_eq!(json["temperature_c"], serde_json::Value::Null);
        assert_eq!(json["power_w"], serde_json::Value::Null);

        sampler.stop();
    }

    #[test]
    fn sampler_hardware_info_queries_vendor_device_uuid_fans_and_power_limits() {
        let dir = tempfile::tempdir().unwrap();

        // Card 0: active fanned AMD GPU with unique_id and power caps.
        let dev0 = dir.path().join("card0/device");
        let hw0 = dev0.join("hwmon/hwmon0");
        std::fs::create_dir_all(&hw0).unwrap();
        std::fs::write(
            dev0.join("uevent"),
            "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:09:00.0\n",
        )
        .unwrap();
        std::fs::write(dev0.join("vendor"), "0x1002\n").unwrap();
        std::fs::write(dev0.join("device"), "0x73df\n").unwrap();
        std::fs::write(dev0.join("unique_id"), "0123456789abcdef\n").unwrap();
        std::fs::write(hw0.join("pwm1"), "128\n").unwrap();
        std::fs::write(hw0.join("power1_cap_default"), "211000000\n").unwrap();
        std::fs::write(hw0.join("power1_cap_min"), "150000000\n").unwrap();
        std::fs::write(hw0.join("power1_cap_max"), "230000000\n").unwrap();

        // Card 1: passive/fanless AMD GPU (no pwm* or fan*_input).
        let dev1 = dir.path().join("card1/device");
        let hw1 = dev1.join("hwmon/hwmon1");
        std::fs::create_dir_all(&hw1).unwrap();
        std::fs::write(
            dev1.join("uevent"),
            "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:0a:00.0\n",
        )
        .unwrap();
        std::fs::write(dev1.join("vendor"), "0x1002\n").unwrap();
        std::fs::write(dev1.join("device"), "0x740c\n").unwrap();
        std::fs::write(hw1.join("power1_cap_default"), "300000000\n").unwrap();

        let pci0 = PciBusId::parse("09:00.0").unwrap();
        let pci1 = PciBusId::parse("0a:00.0").unwrap();
        let cfg = SamplerConfig {
            disabled: false,
            disable_amd: false,
            disable_nvidia: true,
            target_pcis: vec![pci0.clone(), pci1.clone()],
            drm_sysfs_root: Some(dir.path().to_path_buf()),
            poll_interval: Duration::from_secs(60),
        };

        let mut sampler = GpuSensorSampler::start(cfg.clone()).unwrap();
        let info0 = sampler.query_hardware_info(&pci0);
        assert_eq!(info0.pci_vendor_device, Some((0x1002, 0x73df)));
        assert_eq!(info0.uuid.as_deref(), Some("0123456789abcdef"));
        assert_eq!(info0.num_fans, Some(1));
        assert_eq!(info0.power_default_w, Some(211.0));
        assert_eq!(info0.power_min_w, Some(150.0));
        assert_eq!(info0.power_max_w, Some(230.0));

        assert_eq!(sampler.query_pci_vendor_device(&pci0), Some((0x1002, 0x73df)));
        assert_eq!(sampler.query_uuid(&pci0).as_deref(), Some("0123456789abcdef"));
        assert_eq!(sampler.query_num_fans(&pci0), Some(1));
        assert_eq!(
            sampler.query_power_limits_w(&pci0),
            (Some(211.0), Some(150.0), Some(230.0))
        );

        let info1 = GpuSensorSampler::query_hardware_info_with_config(&cfg, &pci1);
        assert_eq!(info1.pci_vendor_device, Some((0x1002, 0x740c)));
        assert_eq!(info1.uuid, None);
        assert_eq!(info1.num_fans, Some(0));
        assert_eq!(info1.power_default_w, Some(300.0));
        assert_eq!(info1.power_min_w, None);
        assert_eq!(info1.power_max_w, None);

        sampler.stop();
    }
}
