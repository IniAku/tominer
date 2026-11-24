//! Unprivileged AMD Linux `amdgpu` DRM/hwmon sysfs telemetry reader and transactional OC engine.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tominer_core::config::PowerLimit;
use tominer_core::types::PciBusId;

/// Default Linux DRM sysfs class root.
pub const DEFAULT_DRM_SYSFS_ROOT: &str = "/sys/class/drm";

/// Expected PCI vendor ID for AMD GPUs.
pub const AMD_PCI_VENDOR_ID: u16 = 0x1002;

/// Errors returned by `amdgpu` sysfs discovery or OC transactions.
#[derive(Debug, thiserror::Error)]
pub enum AmdSysfsError {
    #[error("AMD OC permission denied at '{path}': {detail}")]
    PermissionDenied { path: PathBuf, detail: String },

    #[error("AMD sysfs I/O error at '{path}': {detail}")]
    Io { path: PathBuf, detail: String },

    #[error("AMD sysfs readback mismatch at '{path}': expected {expected}, got {actual}")]
    ReadbackMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },

    #[error("AMD device {pci} has no hwmon directory")]
    MissingHwmon { pci: PciBusId },
}

/// Discovered `amdgpu` DRM device paths and static PCI identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmdSysfsDevice {
    pub card_name: String,
    pub device_dir: PathBuf,
    pub hwmon_dir: Option<PathBuf>,
    pub pci_bus_id: PciBusId,
    pub vendor_id: u16,
    pub device_id: Option<u16>,
    pub revision: Option<String>,
    pub product_name: Option<String>,
    pub unique_id: Option<String>,
    pub od_available: bool,
}

/// Raw sensor values sampled from `amdgpu` sysfs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AmdSysfsSample {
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
    pub od_available: bool,
    pub missing_fields: Vec<String>,
}

/// Captured pre-OC hardware baseline for `amdgpu` sysfs rollback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmdSysfsBaseline {
    pub pci_bus_id: PciBusId,
    pub power_dpm_force_performance_level: Option<String>,
    pub pp_od_clk_voltage: Option<String>,
    pub power1_cap_uw: Option<String>,
    pub pwm1_enable: Option<String>,
    pub pwm1: Option<String>,
}

/// OC parameters targeted at an `amdgpu` sysfs device.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AmdOcRequest {
    pub lcore_mhz: Option<u32>,
    pub lmem_mhz: Option<u32>,
    pub vddc_offset_mv: Option<i32>,
    pub power_limit: Option<PowerLimit>,
    pub fan_pct: Option<u8>,
}

/// Result of applying an `amdgpu` OC transaction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AmdOcOutcome {
    pub applied_power_uw: Option<u64>,
    pub applied_fan_pct: Option<u8>,
    pub applied_od: bool,
    pub warnings: Vec<String>,
}

/// Low-level sysfs file I/O abstraction (allows deterministic fault injection in unit tests).
pub trait SysfsIo: Send + Sync {
    fn exists(&self, path: &Path) -> bool;
    fn read_to_string(&self, path: &Path) -> io::Result<String>;
    fn write_str(&self, path: &Path, content: &str) -> io::Result<()>;
}

/// Real OS filesystem implementation of [`SysfsIo`].
#[derive(Debug, Default, Clone, Copy)]
pub struct RealSysfsIo;

impl SysfsIo for RealSysfsIo {
    fn exists(&self, path: &Path) -> bool {
        path.exists()
    }

    fn read_to_string(&self, path: &Path) -> io::Result<String> {
        fs::read_to_string(path)
    }

    fn write_str(&self, path: &Path, content: &str) -> io::Result<()> {
        fs::write(path, content)
    }
}

/// Discovers all `amdgpu` cards under the default `/sys/class/drm` root.
pub fn discover_amd_devices() -> Vec<AmdSysfsDevice> {
    discover_amd_devices_at(Path::new(DEFAULT_DRM_SYSFS_ROOT))
}

/// Discovers all `amdgpu` cards under a configurable DRM sysfs root.
pub fn discover_amd_devices_at(drm_root: &Path) -> Vec<AmdSysfsDevice> {
    let Ok(entries) = fs::read_dir(drm_root) else {
        return Vec::new();
    };

    let mut cards: Vec<(u32, String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(num_str) = name.strip_prefix("card") {
            if !num_str.is_empty() && num_str.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(idx) = num_str.parse::<u32>() {
                    cards.push((idx, name, entry.path()));
                }
            }
        }
    }
    cards.sort_by_key(|(idx, _, _)| *idx);

    let mut devices = Vec::new();
    for (_idx, card_name, card_path) in cards {
        let device_dir = card_path.join("device");
        if !device_dir.is_dir() {
            continue;
        }
        if let Some(dev) = probe_amd_device(&card_name, &device_dir) {
            devices.push(dev);
        }
    }
    devices
}

fn probe_amd_device(card_name: &str, device_dir: &Path) -> Option<AmdSysfsDevice> {
    let uevent = fs::read_to_string(device_dir.join("uevent")).ok()?;
    let (driver, pci_slot) = parse_uevent(&uevent)?;
    if driver != "amdgpu" {
        return None;
    }
    let pci_bus_id = PciBusId::parse(&pci_slot).ok()?;

    let vendor_raw = fs::read_to_string(device_dir.join("vendor")).ok()?;
    let vendor_id = parse_hex_u16(&vendor_raw)?;
    if vendor_id != AMD_PCI_VENDOR_ID {
        return None;
    }

    let device_id = fs::read_to_string(device_dir.join("device"))
        .ok()
        .and_then(|s| parse_hex_u16(&s));
    let revision = read_trimmed_opt(&device_dir.join("revision"));
    let product_name = read_trimmed_opt(&device_dir.join("product_name"));
    let unique_id = read_trimmed_opt(&device_dir.join("unique_id"));
    let hwmon_dir = find_hwmon_dir(&device_dir.join("hwmon"));
    let od_available = device_dir.join("pp_od_clk_voltage").exists();

    Some(AmdSysfsDevice {
        card_name: card_name.to_string(),
        device_dir: device_dir.to_path_buf(),
        hwmon_dir,
        pci_bus_id,
        vendor_id,
        device_id,
        revision,
        product_name,
        unique_id,
        od_available,
    })
}

fn find_hwmon_dir(hwmon_root: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(hwmon_root).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with("hwmon") && e.path().is_dir() {
                Some(e.path())
            } else {
                None
            }
        })
        .collect();
    dirs.sort();
    dirs.into_iter().next()
}

/// Parses `DRIVER=...` and `PCI_SLOT_NAME=...` from a Linux sysfs `uevent` file.
pub fn parse_uevent(content: &str) -> Option<(String, String)> {
    let mut driver = None;
    let mut pci_slot = None;
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(val) = trimmed.strip_prefix("DRIVER=") {
            driver = Some(val.trim().to_string());
        } else if let Some(val) = trimmed.strip_prefix("PCI_SLOT_NAME=") {
            pci_slot = Some(val.trim().to_string());
        }
    }
    Some((driver?, pci_slot?))
}

fn parse_hex_u16(raw: &str) -> Option<u16> {
    let s = raw.trim();
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    u16::from_str_radix(hex, 16).ok()
}

fn read_trimmed_opt(path: &Path) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_u64_opt(io: &dyn SysfsIo, path: &Path) -> Option<u64> {
    io.read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn read_i64_opt(io: &dyn SysfsIo, path: &Path) -> Option<i64> {
    io.read_to_string(path).ok()?.trim().parse::<i64>().ok()
}

/// Parses an active DPM clock line marked with `*` from `pp_dpm_sclk` or `pp_dpm_mclk`.
///
/// Example input:
/// ```text
/// 0: 96Mhz *
/// 1: 456Mhz
/// ```
pub fn parse_pp_dpm_active_mhz(content: &str) -> Option<u32> {
    for line in content.lines() {
        if !line.contains('*') {
            continue;
        }
        // Expected form "<idx>: <num>Mhz *" (case-insensitive MHz/Mhz).
        let after_colon = line.split_once(':').map(|(_, r)| r).unwrap_or(line);
        for token in after_colon.split_whitespace() {
            let lower = token.to_ascii_lowercase();
            if let Some(num_str) = lower.strip_suffix("mhz") {
                if let Ok(mhz) = num_str.parse::<u32>() {
                    return Some(mhz);
                }
            }
        }
    }
    None
}

impl AmdSysfsDevice {
    /// Reads all available unprivileged sensors using real OS sysfs I/O.
    ///
    /// Missing or unreadable attributes strictly return `None` (`null`), never `0`.
    pub fn read_sensors(&self) -> AmdSysfsSample {
        self.read_sensors_with(&RealSysfsIo)
    }

    /// Counts distinct fan channels exposed under `hwmon` (`pwm{N}` or `fan{N}_input`).
    /// Returns `0` for passive/fanless GPUs.
    pub fn count_fans(&self) -> u32 {
        let Some(ref hwmon) = self.hwmon_dir else {
            return 0;
        };
        let Ok(entries) = fs::read_dir(hwmon) else {
            return 0;
        };
        let mut indices = std::collections::BTreeSet::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if let Some(rest) = name.strip_prefix("pwm") {
                if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(idx) = rest.parse::<u32>() {
                        if idx > 0 {
                            indices.insert(idx);
                        }
                    }
                }
            } else if let Some(rest) = name
                .strip_prefix("fan")
                .and_then(|s| s.strip_suffix("_input"))
            {
                if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(idx) = rest.parse::<u32>() {
                        if idx > 0 {
                            indices.insert(idx);
                        }
                    }
                }
            }
        }
        indices.len() as u32
    }

    /// Reads `(default_w, min_w, max_w)` power limits directly from `hwmon` sysfs.
    pub fn read_power_limits_w(&self) -> (Option<f32>, Option<f32>, Option<f32>) {
        self.read_power_limits_w_with(&RealSysfsIo)
    }

    /// Reads `(default_w, min_w, max_w)` power limits using `io`.
    pub fn read_power_limits_w_with(
        &self,
        io: &dyn SysfsIo,
    ) -> (Option<f32>, Option<f32>, Option<f32>) {
        let Some(ref hwmon) = self.hwmon_dir else {
            return (None, None, None);
        };
        let def_w = read_u64_opt(io, &hwmon.join("power1_cap_default"))
            .map(|uw| uw as f32 / 1_000_000.0);
        let min_w =
            read_u64_opt(io, &hwmon.join("power1_cap_min")).map(|uw| uw as f32 / 1_000_000.0);
        let max_w =
            read_u64_opt(io, &hwmon.join("power1_cap_max")).map(|uw| uw as f32 / 1_000_000.0);
        (def_w, min_w, max_w)
    }

    /// Reads all available unprivileged sensors using the provided [`SysfsIo`].
    pub fn read_sensors_with(&self, io: &dyn SysfsIo) -> AmdSysfsSample {
        let mut sample = AmdSysfsSample {
            od_available: io.exists(&self.device_dir.join("pp_od_clk_voltage")),
            ..Default::default()
        };

        if let Some(ref hwmon) = self.hwmon_dir {
            if let Some(milli_c) = read_i64_opt(io, &hwmon.join("temp1_input")) {
                sample.temperature_c = Some(milli_c as f32 / 1000.0);
            } else {
                sample.missing_fields.push("temperature_c".to_string());
            }

            if let Some(milli_c) = read_i64_opt(io, &hwmon.join("temp2_input")) {
                sample.hotspot_c = Some(milli_c as f32 / 1000.0);
            }

            // Note: pwm1 == 0 && fan1_input == 0 means 0 RPM zero-fan mode (valid 0%, not null).
            // Raw PWM readings > 255 are out-of-range driver glitches and yield None (null).
            if let Some(pwm) = read_u64_opt(io, &hwmon.join("pwm1")) {
                if pwm <= 255 {
                    let pct = ((pwm as f32 * 100.0) / 255.0).round().clamp(0.0, 100.0) as u8;
                    sample.fan_pct = Some(pct);
                } else {
                    tracing::warn!(
                        "AMD device {} rejected implausible pwm1={} (> 255) -> null",
                        self.pci_bus_id,
                        pwm
                    );
                    sample.missing_fields.push("fan_pct".to_string());
                }
            }
            if let Some(rpm) = read_u64_opt(io, &hwmon.join("fan1_input")) {
                sample.fan_rpm = u32::try_from(rpm).ok();
            }

            let power_uw = read_u64_opt(io, &hwmon.join("power1_average"))
                .or_else(|| read_u64_opt(io, &hwmon.join("power1_input")));
            if let Some(uw) = power_uw {
                sample.power_w = Some(uw as f32 / 1_000_000.0);
            } else {
                sample.missing_fields.push("power_w".to_string());
            }

            sample.power_default_w = read_u64_opt(io, &hwmon.join("power1_cap_default"))
                .map(|uw| uw as f32 / 1_000_000.0);
            sample.power_min_w = read_u64_opt(io, &hwmon.join("power1_cap_min"))
                .map(|uw| uw as f32 / 1_000_000.0);
            sample.power_max_w = read_u64_opt(io, &hwmon.join("power1_cap_max"))
                .map(|uw| uw as f32 / 1_000_000.0);
        } else {
            sample.missing_fields.push("temperature_c".to_string());
            sample.missing_fields.push("power_w".to_string());
        }

        if let Ok(sclk) = io.read_to_string(&self.device_dir.join("pp_dpm_sclk")) {
            sample.core_clock_mhz = parse_pp_dpm_active_mhz(&sclk);
        }
        if let Ok(mclk) = io.read_to_string(&self.device_dir.join("pp_dpm_mclk")) {
            sample.mem_clock_mhz = parse_pp_dpm_active_mhz(&mclk);
        }
        if let Some(busy) = read_u64_opt(io, &self.device_dir.join("gpu_busy_percent")) {
            if busy <= 100 {
                sample.utilization_pct = Some(busy as u8);
            }
        }

        sample
    }

    /// Captures exact pre-OC sysfs strings for transactional rollback.
    pub fn capture_baseline(&self, io: &dyn SysfsIo) -> AmdSysfsBaseline {
        let read_opt = |p: PathBuf| io.read_to_string(&p).ok().map(|s| s.trim().to_string());
        let (power1_cap_uw, pwm1_enable, pwm1) = if let Some(ref hwmon) = self.hwmon_dir {
            (
                read_opt(hwmon.join("power1_cap")),
                read_opt(hwmon.join("pwm1_enable")),
                read_opt(hwmon.join("pwm1")),
            )
        } else {
            (None, None, None)
        };

        AmdSysfsBaseline {
            pci_bus_id: self.pci_bus_id.clone(),
            power_dpm_force_performance_level: read_opt(
                self.device_dir.join("power_dpm_force_performance_level"),
            ),
            pp_od_clk_voltage: read_opt(self.device_dir.join("pp_od_clk_voltage")),
            power1_cap_uw,
            pwm1_enable,
            pwm1,
        }
    }

    /// Executes a transactional OC write on `amdgpu` sysfs, automatically rolling back
    /// (`"r"` to `pp_od_clk_voltage` and restoring baseline sysfs files) on any write error
    /// or readback mismatch.
    pub fn apply_oc_transaction(
        &self,
        io: &dyn SysfsIo,
        baseline: &AmdSysfsBaseline,
        req: &AmdOcRequest,
    ) -> Result<AmdOcOutcome, AmdSysfsError> {
        let mut outcome = AmdOcOutcome::default();
        let wants_od =
            req.lcore_mhz.is_some() || req.lmem_mhz.is_some() || req.vddc_offset_mv.is_some();

        let od_path = self.device_dir.join("pp_od_clk_voltage");
        let od_exists = io.exists(&od_path);

        if wants_od && !od_exists {
            let msg = format!(
                "AMD device {}: pp_od_clk_voltage absent (requires boot param amdgpu.ppfeaturemask=0xffffffff); power1_cap and pwm1 fan control remain usable",
                self.pci_bus_id
            );
            tracing::warn!("{msg}");
            outcome.warnings.push(msg);
        }

        let res = self.execute_oc_steps(io, req, wants_od && od_exists, &mut outcome);
        if let Err(err) = res {
            tracing::warn!(
                "AMD OC transaction failed for {} — rolling back: {err}",
                self.pci_bus_id
            );
            if let Err(rb_err) = self.rollback_transaction(io, baseline) {
                tracing::error!(
                    "AMD OC rollback encountered secondary error for {}: {rb_err}",
                    self.pci_bus_id
                );
            }
            return Err(err);
        }

        Ok(outcome)
    }

    fn execute_oc_steps(
        &self,
        io: &dyn SysfsIo,
        req: &AmdOcRequest,
        run_od: bool,
        outcome: &mut AmdOcOutcome,
    ) -> Result<(), AmdSysfsError> {
        if run_od {
            let dpm_path = self.device_dir.join("power_dpm_force_performance_level");
            if io.exists(&dpm_path) {
                write_sysfs(io, &dpm_path, "manual")?;
            }

            let od_path = self.device_dir.join("pp_od_clk_voltage");
            let mut cmds = Vec::new();
            if let Some(lcore) = req.lcore_mhz.filter(|&v| v > 0) {
                cmds.push(format!("s 0 {lcore}\n"));
                cmds.push(format!("s 1 {lcore}\n"));
            }
            if let Some(lmem) = req.lmem_mhz.filter(|&v| v > 0) {
                cmds.push(format!("m 1 {lmem}\n"));
            }
            if let Some(vddc_mv) = req.vddc_offset_mv.filter(|&v| v != 0) {
                cmds.push(format!("vo {vddc_mv}\n"));
            }

            if !cmds.is_empty() {
                for cmd in &cmds {
                    write_sysfs(io, &od_path, cmd)?;
                }
                write_sysfs(io, &od_path, "c\n")?;
                // Verify pp_od_clk_voltage remains readable after commit.
                let readback = io.read_to_string(&od_path).map_err(|e| map_io_err(&od_path, e))?;
                if readback.trim().is_empty() {
                    return Err(AmdSysfsError::ReadbackMismatch {
                        path: od_path,
                        expected: "non-empty OD table".to_string(),
                        actual: "<empty>".to_string(),
                    });
                }
                outcome.applied_od = true;
            }
        }

        if let Some(power_limit) = req.power_limit {
            let hwmon = self.hwmon_dir.as_ref().ok_or_else(|| AmdSysfsError::MissingHwmon {
                pci: self.pci_bus_id.clone(),
            })?;
            let target_uw = self.resolve_power_uw(io, hwmon, power_limit)?;
            let cap_path = hwmon.join("power1_cap");
            write_sysfs(io, &cap_path, &target_uw.to_string())?;
            let readback = io
                .read_to_string(&cap_path)
                .map_err(|e| map_io_err(&cap_path, e))?;
            let actual_uw: u64 =
                readback
                    .trim()
                    .parse()
                    .map_err(|_| AmdSysfsError::ReadbackMismatch {
                        path: cap_path.clone(),
                        expected: target_uw.to_string(),
                        actual: readback.trim().to_string(),
                    })?;
            // Allow <= 1 W (1_000_000 µW) driver rounding tolerance.
            if actual_uw.abs_diff(target_uw) > 1_000_000 {
                return Err(AmdSysfsError::ReadbackMismatch {
                    path: cap_path,
                    expected: target_uw.to_string(),
                    actual: actual_uw.to_string(),
                });
            }
            outcome.applied_power_uw = Some(actual_uw);
        }

        if let Some(fan_pct) = req.fan_pct {
            self.set_fan_duty_with(io, fan_pct)?;
            outcome.applied_fan_pct = Some(fan_pct.min(100));
        }

        Ok(())
    }

    fn resolve_power_uw(
        &self,
        io: &dyn SysfsIo,
        hwmon: &Path,
        limit: PowerLimit,
    ) -> Result<u64, AmdSysfsError> {
        let min_uw = read_u64_opt(io, &hwmon.join("power1_cap_min")).unwrap_or(1_000_000);
        let max_uw = read_u64_opt(io, &hwmon.join("power1_cap_max")).unwrap_or(1_000_000_000);
        let raw_uw = match limit {
            PowerLimit::Watts(w) => u64::from(w) * 1_000_000,
            PowerLimit::Percent(pct) => {
                let def_path = hwmon.join("power1_cap_default");
                let def_uw = read_u64_opt(io, &def_path).ok_or_else(|| AmdSysfsError::Io {
                    path: def_path,
                    detail: "power1_cap_default missing for percentage limit".to_string(),
                })?;
                (def_uw.saturating_mul(u64::from(pct))) / 100
            }
        };
        Ok(raw_uw.clamp(min_uw, max_uw))
    }

    /// Sets manual PWM fan duty (`0..=100%`) via `pwm1_enable=1` and `pwm1`.
    pub fn set_fan_duty_with(&self, io: &dyn SysfsIo, duty_pct: u8) -> Result<(), AmdSysfsError> {
        let hwmon = self.hwmon_dir.as_ref().ok_or_else(|| AmdSysfsError::MissingHwmon {
            pci: self.pci_bus_id.clone(),
        })?;
        let clamped = duty_pct.min(100);
        let pwm_val = ((f32::from(clamped) * 255.0) / 100.0).round().clamp(0.0, 255.0) as u8;

        let enable_path = hwmon.join("pwm1_enable");
        if io.exists(&enable_path) {
            write_sysfs(io, &enable_path, "1")?;
        }
        let pwm_path = hwmon.join("pwm1");
        write_sysfs(io, &pwm_path, &pwm_val.to_string())?;
        let readback = io
            .read_to_string(&pwm_path)
            .map_err(|e| map_io_err(&pwm_path, e))?;
        let actual_pwm: u8 =
            readback
                .trim()
                .parse()
                .map_err(|_| AmdSysfsError::ReadbackMismatch {
                    path: pwm_path.clone(),
                    expected: pwm_val.to_string(),
                    actual: readback.trim().to_string(),
                })?;
        if actual_pwm.abs_diff(pwm_val) > 2 {
            return Err(AmdSysfsError::ReadbackMismatch {
                path: pwm_path,
                expected: pwm_val.to_string(),
                actual: actual_pwm.to_string(),
            });
        }
        Ok(())
    }

    /// Rolls back `pp_od_clk_voltage` (`"r"`), DPM performance level, power cap, and PWM fan state.
    pub fn rollback_transaction(
        &self,
        io: &dyn SysfsIo,
        baseline: &AmdSysfsBaseline,
    ) -> Result<(), AmdSysfsError> {
        let mut first_err: Option<AmdSysfsError> = None;

        let od_path = self.device_dir.join("pp_od_clk_voltage");
        if io.exists(&od_path) && baseline.pp_od_clk_voltage.is_some() {
            if let Err(e) = write_sysfs(io, &od_path, "r\n") {
                first_err.get_or_insert(e);
            }
        }

        if let Some(ref dpm) = baseline.power_dpm_force_performance_level {
            let dpm_path = self.device_dir.join("power_dpm_force_performance_level");
            if io.exists(&dpm_path) {
                if let Err(e) = write_sysfs(io, &dpm_path, dpm) {
                    first_err.get_or_insert(e);
                }
            }
        }

        if let Some(ref hwmon) = self.hwmon_dir {
            if let Some(ref cap) = baseline.power1_cap_uw {
                let cap_path = hwmon.join("power1_cap");
                if let Err(e) = write_sysfs(io, &cap_path, cap) {
                    first_err.get_or_insert(e);
                }
            }
            if let Some(ref pwm) = baseline.pwm1 {
                let pwm_path = hwmon.join("pwm1");
                // Only restore raw pwm1 when baseline was already manual ("1"), otherwise restoring
                // pwm1_enable (e.g. "2" auto) returns control to VBIOS curve.
                if baseline.pwm1_enable.as_deref() == Some("1") {
                    if let Err(e) = write_sysfs(io, &pwm_path, pwm) {
                        first_err.get_or_insert(e);
                    }
                }
            }
            if let Some(ref enable) = baseline.pwm1_enable {
                let enable_path = hwmon.join("pwm1_enable");
                if let Err(e) = write_sysfs(io, &enable_path, enable) {
                    first_err.get_or_insert(e);
                }
            }
        }

        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

fn write_sysfs(io: &dyn SysfsIo, path: &Path, content: &str) -> Result<(), AmdSysfsError> {
    io.write_str(path, content).map_err(|e| map_io_err(path, e))
}

fn map_io_err(path: &Path, err: io::Error) -> AmdSysfsError {
    if err.kind() == io::ErrorKind::PermissionDenied {
        AmdSysfsError::PermissionDenied {
            path: path.to_path_buf(),
            detail: err.to_string(),
        }
    } else {
        AmdSysfsError::Io {
            path: path.to_path_buf(),
            detail: err.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    #[test]
    fn parse_uevent_and_dpm_clocks() {
        let uevent = "DRIVER=amdgpu\nPCI_CLASS=30000\nPCI_SLOT_NAME=0000:09:00.0\n";
        let (drv, slot) = parse_uevent(uevent).unwrap();
        assert_eq!(drv, "amdgpu");
        assert_eq!(slot, "0000:09:00.0");

        let sclk = "0: 500Mhz *\n1: 2855Mhz \n";
        assert_eq!(parse_pp_dpm_active_mhz(sclk), Some(2855 - 2355));

        let mclk = "0: 96Mhz \n1: 456Mhz \n2: 675Mhz *\n3: 1000Mhz \n";
        assert_eq!(parse_pp_dpm_active_mhz(mclk), Some(675));
    }

    #[test]
    fn mock_sysfs_discovery_and_missing_sensor_null_semantics() {
        let tmp = tempfile::tempdir().unwrap();
        let dev_dir = tmp.path().join("card0/device");
        let hwmon_dir = dev_dir.join("hwmon/hwmon3");
        fs::create_dir_all(&hwmon_dir).unwrap();

        fs::write(
            dev_dir.join("uevent"),
            "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:09:00.0\n",
        )
        .unwrap();
        fs::write(dev_dir.join("vendor"), "0x1002\n").unwrap();
        fs::write(dev_dir.join("device"), "0x73df\n").unwrap();
        fs::write(dev_dir.join("pp_dpm_sclk"), "0: 2150Mhz *\n").unwrap();
        fs::write(dev_dir.join("pp_dpm_mclk"), "0: 500Mhz *\n").unwrap();
        // Provide temp1_input and pwm1=0 + fan1_input=0, omit temp2_input & power1_average!
        fs::write(hwmon_dir.join("temp1_input"), "42000\n").unwrap();
        fs::write(hwmon_dir.join("pwm1"), "0\n").unwrap();
        fs::write(hwmon_dir.join("fan1_input"), "0\n").unwrap();

        // Also add a connector entry card0-DP-1 that must be skipped.
        fs::create_dir_all(tmp.path().join("card0-DP-1")).unwrap();

        let devs = discover_amd_devices_at(tmp.path());
        assert_eq!(devs.len(), 1);
        let d = &devs[0];
        assert_eq!(d.pci_bus_id.as_str(), "0000:09:00.0");
        assert!(!d.od_available);

        let s = d.read_sensors();
        assert_eq!(s.temperature_c, Some(42.0));
        assert_eq!(s.hotspot_c, None);
        assert_eq!(s.power_w, None); // NEVER fabricated as 0!
        assert_eq!(s.fan_pct, Some(0)); // 0% when pwm1=0 & fan1_input=0
        assert_eq!(s.fan_rpm, Some(0));
        assert_eq!(s.core_clock_mhz, Some(2150));
        assert_eq!(s.mem_clock_mhz, Some(500));
        assert!(s.missing_fields.contains(&"power_w".to_string()));
        assert_eq!(d.count_fans(), 1);
    }

    #[test]
    fn pwm1_above_255_returns_none_and_passive_card_reports_zero_fans() {
        let tmp = tempfile::tempdir().unwrap();
        let dev_dir = tmp.path().join("card0/device");
        let hwmon_dir = dev_dir.join("hwmon/hwmon0");
        fs::create_dir_all(&hwmon_dir).unwrap();

        fs::write(
            dev_dir.join("uevent"),
            "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:0a:00.0\n",
        )
        .unwrap();
        fs::write(dev_dir.join("vendor"), "0x1002\n").unwrap();
        fs::write(dev_dir.join("device"), "0x744c\n").unwrap();
        fs::write(hwmon_dir.join("temp1_input"), "50000\n").unwrap();
        fs::write(hwmon_dir.join("power1_average"), "150000000\n").unwrap();

        // Passive card: no pwm* or fan*_input files -> 0 fans.
        let devs = discover_amd_devices_at(tmp.path());
        assert_eq!(devs.len(), 1);
        assert_eq!(devs[0].count_fans(), 0);

        // Out-of-range pwm1 > 255 must yield None (null), never clamp to Some(100).
        fs::write(hwmon_dir.join("pwm1"), "256\n").unwrap();
        let s_oob = devs[0].read_sensors();
        assert_eq!(s_oob.fan_pct, None);
        assert!(s_oob.missing_fields.contains(&"fan_pct".to_string()));

        // Exact upper bound pwm1 == 255 yields Some(100).
        fs::write(hwmon_dir.join("pwm1"), "255\n").unwrap();
        let s_max = devs[0].read_sensors();
        assert_eq!(s_max.fan_pct, Some(100));

        // Multiple fan channels (pwm1 + fan1_input + pwm2) deduplicate to 2 fans.
        fs::write(hwmon_dir.join("fan1_input"), "1800\n").unwrap();
        fs::write(hwmon_dir.join("pwm2"), "128\n").unwrap();
        fs::write(hwmon_dir.join("pwm1_enable"), "2\n").unwrap();
        assert_eq!(devs[0].count_fans(), 2);
    }

    #[derive(Default)]
    struct MockSysfsState {
        files: HashMap<PathBuf, String>,
        writes: Vec<(PathBuf, String)>,
        fail_on_write_substr: Option<String>,
    }

    struct MockSysfsIo(Arc<Mutex<MockSysfsState>>);

    impl SysfsIo for MockSysfsIo {
        fn exists(&self, path: &Path) -> bool {
            self.0.lock().unwrap().files.contains_key(path)
        }
        fn read_to_string(&self, path: &Path) -> io::Result<String> {
            self.0
                .lock()
                .unwrap()
                .files
                .get(path)
                .cloned()
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "not found"))
        }
        fn write_str(&self, path: &Path, content: &str) -> io::Result<()> {
            let mut st = self.0.lock().unwrap();
            st.writes.push((path.to_path_buf(), content.to_string()));
            if let Some(ref pat) = st.fail_on_write_substr {
                if path.to_string_lossy().contains(pat) || content.contains(pat) {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "simulated EINVAL"));
                }
            }
            st.files.insert(path.to_path_buf(), content.to_string());
            Ok(())
        }
    }

    #[test]
    fn transactional_oc_write_and_error_rollback_to_r() {
        let dev_dir = PathBuf::from("/mock/card0/device");
        let hwmon_dir = dev_dir.join("hwmon/hwmon3");
        let dev = AmdSysfsDevice {
            card_name: "card0".into(),
            device_dir: dev_dir.clone(),
            hwmon_dir: Some(hwmon_dir.clone()),
            pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
            vendor_id: AMD_PCI_VENDOR_ID,
            device_id: Some(0x73df),
            revision: None,
            product_name: None,
            unique_id: None,
            od_available: true,
        };

        let state = Arc::new(Mutex::new(MockSysfsState::default()));
        {
            let mut st = state.lock().unwrap();
            st.files.insert(dev_dir.join("power_dpm_force_performance_level"), "auto\n".into());
            st.files.insert(dev_dir.join("pp_od_clk_voltage"), "OD_SCLK:\n0: 500Mhz\n1: 2500Mhz\n".into());
            st.files.insert(hwmon_dir.join("power1_cap"), "211000000\n".into());
            st.files.insert(hwmon_dir.join("power1_cap_default"), "211000000\n".into());
            st.files.insert(hwmon_dir.join("power1_cap_min"), "150000000\n".into());
            st.files.insert(hwmon_dir.join("power1_cap_max"), "230000000\n".into());
            st.files.insert(hwmon_dir.join("pwm1_enable"), "2\n".into());
            st.files.insert(hwmon_dir.join("pwm1"), "80\n".into());
        }
        let io = MockSysfsIo(state.clone());
        let baseline = dev.capture_baseline(&io);

        // 1. Successful transaction.
        let ok_req = AmdOcRequest {
            lcore_mhz: Some(2150),
            lmem_mhz: Some(500),
            vddc_offset_mv: Some(-90),
            power_limit: Some(PowerLimit::Percent(80)),
            fan_pct: Some(60),
        };
        let out = dev.apply_oc_transaction(&io, &baseline, &ok_req).unwrap();
        assert!(out.applied_od);
        assert_eq!(out.applied_fan_pct, Some(60));
        assert_eq!(out.applied_power_uw, Some(168_800_000));

        // 2. Simulated write failure on commit -> immediate "r\n" + baseline restore!
        state.lock().unwrap().writes.clear();
        state.lock().unwrap().fail_on_write_substr = Some("power1_cap".into());
        let err = dev.apply_oc_transaction(&io, &baseline, &ok_req).unwrap_err();
        assert!(matches!(err, AmdSysfsError::Io { .. }));

        let st = state.lock().unwrap();
        assert!(st.writes.iter().any(|(p, c)| p.ends_with("pp_od_clk_voltage") && c == "r\n"));
        assert_eq!(
            st.files.get(&dev_dir.join("power_dpm_force_performance_level")).map(String::as_str),
            Some("auto")
        );
        assert_eq!(
            st.files.get(&hwmon_dir.join("pwm1_enable")).map(String::as_str),
            Some("2")
        );
    }
}
