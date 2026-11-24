//! Tier 1 offline `presets.toml` loader, selector parser, precedence resolver, and `--oc-dry-run` formatter.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tominer_core::config::PowerLimit;
use tominer_core::types::{DeviceVendor, PciBusId};

use crate::oc::{GpuOcSpec, OcError};

/// Supported `presets.toml` schema version.
pub const PRESETS_SCHEMA_VERSION: u32 = 1;

/// `[meta]` table inside `presets.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetMeta {
    pub catalog_id: String,
}

/// Single OC profile entry inside `presets.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetEntry {
    pub label: Option<String>,
    pub lcore_mhz: Option<u32>,
    pub lmem_mhz: Option<u32>,
    pub core_offset_mhz: Option<i32>,
    pub mem_offset_mhz: Option<i32>,
    pub vddc_offset_mv: Option<i32>,
    pub power_limit: Option<String>,
    pub fan_target_c: Option<u8>,
}

impl PresetEntry {
    /// Converts and validates this preset entry into a [`GpuOcSpec`].
    pub fn to_oc_spec(&self) -> Result<GpuOcSpec, OcError> {
        let power_limit = match self.power_limit {
            Some(ref s) => Some(
                PowerLimit::parse(s)
                    .map_err(|e| OcError::Validation(format!("preset power_limit '{s}': {e}")))?,
            ),
            None => None,
        };
        let spec = GpuOcSpec {
            core_offset_mhz: self.core_offset_mhz,
            lcore_mhz: self.lcore_mhz,
            mem_offset_mhz: self.mem_offset_mhz,
            lmem_mhz: self.lmem_mhz,
            vddc_offset_mv: self.vddc_offset_mv,
            power_limit,
            fan_pct: None,
            fan_target_c: self.fan_target_c,
        };
        spec.validate()?;
        Ok(spec)
    }
}

/// Parsed offline `presets.toml` catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetCatalog {
    pub schema_version: u32,
    #[serde(default)]
    pub meta: PresetMeta,
    #[serde(default)]
    pub profiles: BTreeMap<String, BTreeMap<String, PresetEntry>>,
}

/// Source path from which [`PresetCatalog`] was loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogSource {
    Explicit(PathBuf),
    LocalFile(PathBuf),
    SystemFile(PathBuf),
    Embedded,
}

impl fmt::Display for CatalogSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Explicit(p) => write!(f, "{}", p.display()),
            Self::LocalFile(p) => write!(f, "{}", p.display()),
            Self::SystemFile(p) => write!(f, "{}", p.display()),
            Self::Embedded => f.write_str("embedded:presets.toml"),
        }
    }
}

impl PresetCatalog {
    /// Parses a `presets.toml` string and validates schema version + all profile entries.
    pub fn parse_toml(raw: &str) -> Result<Self, OcError> {
        let cat: Self = toml::from_str(raw)
            .map_err(|e| OcError::Validation(format!("invalid presets.toml: {e}")))?;
        if cat.schema_version != PRESETS_SCHEMA_VERSION {
            return Err(OcError::Validation(format!(
                "unsupported presets.toml schema_version {} (expected {PRESETS_SCHEMA_VERSION})",
                cat.schema_version
            )));
        }
        for (device_key, profiles) in &cat.profiles {
            for (prof_name, entry) in profiles {
                entry.to_oc_spec().map_err(|e| {
                    OcError::Validation(format!(
                        "preset '{device_key}.{prof_name}' validation failed: {e}"
                    ))
                })?;
            }
        }
        Ok(cat)
    }

    /// Loads the embedded compile-time `presets.toml`.
    pub fn embedded() -> Result<Self, OcError> {
        Self::parse_toml(crate::EMBEDDED_PRESETS_TOML)
    }

    /// Loads `presets.toml` using the documented search order:
    /// `--oc-config` -> `./tominer-presets.toml` -> `/etc/tominer/presets.toml` -> embedded `presets.toml`.
    pub fn load(oc_config: Option<&Path>, cwd: &Path) -> Result<(Self, CatalogSource), OcError> {
        if let Some(explicit) = oc_config {
            let raw = fs::read_to_string(explicit).map_err(|e| {
                OcError::Io(format!(
                    "failed to read --oc-config '{}': {e}",
                    explicit.display()
                ))
            })?;
            let cat = Self::parse_toml(&raw)?;
            return Ok((cat, CatalogSource::Explicit(explicit.to_path_buf())));
        }

        let local = cwd.join("tominer-presets.toml");
        if local.is_file() {
            let raw = fs::read_to_string(&local)
                .map_err(|e| OcError::Io(format!("read '{}': {e}", local.display())))?;
            return Ok((Self::parse_toml(&raw)?, CatalogSource::LocalFile(local)));
        }

        if let Some(sys) = system_presets_path() {
            if sys.is_file() {
                let raw = fs::read_to_string(&sys)
                    .map_err(|e| OcError::Io(format!("read '{}': {e}", sys.display())))?;
                return Ok((Self::parse_toml(&raw)?, CatalogSource::SystemFile(sys)));
            }
        }

        Ok((Self::embedded()?, CatalogSource::Embedded))
    }

    /// Looks up a profile entry for `(vendor, arch_tag, pci_vendor_device)` and `profile_name`:
    /// 1. Exact key `<vendor>:<arch>:<vvvv>:<dddd>`
    /// 2. PCI vendor:device suffix `*:<vvvv>:<dddd>`
    /// 3. Vendor+arch prefix `<vendor>:<arch>:*`
    pub fn lookup(
        &self,
        vendor: DeviceVendor,
        arch_tag: &str,
        pci_vendor_device: (u16, u16),
        profile_name: &str,
    ) -> Option<(&str, &PresetEntry)> {
        let vstr = vendor.to_string();
        let arch_lower = arch_tag.to_ascii_lowercase();
        let pci_suffix = format!(
            "{:04x}:{:04x}",
            pci_vendor_device.0, pci_vendor_device.1
        );
        let exact_key = format!("{vstr}:{arch_lower}:{pci_suffix}");

        if let Some(entry) = self
            .profiles
            .get(&exact_key)
            .and_then(|m| m.get(profile_name))
        {
            if let Some((stored_key, _)) = self.profiles.get_key_value(&exact_key) {
                return Some((stored_key.as_str(), entry));
            }
        }

        for (key, map) in &self.profiles {
            if key.ends_with(&format!(":{pci_suffix}")) {
                if let Some(entry) = map.get(profile_name) {
                    return Some((key.as_str(), entry));
                }
            }
        }

        let arch_prefix = format!("{vstr}:{arch_lower}:");
        for (key, map) in &self.profiles {
            if key.starts_with(&arch_prefix) {
                if let Some(entry) = map.get(profile_name) {
                    return Some((key.as_str(), entry));
                }
            }
        }

        None
    }
}

fn system_presets_path() -> Option<PathBuf> {
    #[cfg(unix)]
    {
        Some(PathBuf::from("/etc/tominer/presets.toml"))
    }
    #[cfg(windows)]
    {
        std::env::var_os("ProgramData")
            .map(|p| PathBuf::from(p).join("tominer").join("presets.toml"))
    }
}

/// Selector entry inside `--oc-profile` when using `key=profile` syntax.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectorMatcher {
    GpuRange { start: u32, end: u32 },
    PciVendorDevice { vendor_id: u16, device_id: u16 },
}

/// Parsed `--oc-profile` / `TOMINER_OC_PROFILE` specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OcProfileSpec {
    /// Global profile name (`eco`, `balanced`, `max`, or custom ID).
    Global(String),
    /// Comma empty-slot list (`eco,,max`) indexed by GPU position.
    EmptySlotList(Vec<Option<String>>),
    /// Keyed selector list (`0-3=eco,4=balanced` or `10de:2704=eco,1002:73df=balanced`).
    Selectors(Vec<(SelectorMatcher, String)>),
}

impl OcProfileSpec {
    /// Parses global, empty-slot comma list, index/range (`0-3=eco`), or PCI ID (`10de:2704=eco`) specs.
    pub fn parse(input: &str) -> Result<Self, OcError> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(OcError::Validation("empty --oc-profile specification".into()));
        }

        if !trimmed.contains(',') && !trimmed.contains('=') {
            return Ok(Self::Global(trimmed.to_string()));
        }

        if trimmed.contains('=') {
            let mut selectors = Vec::new();
            for item in trimmed.split(',') {
                let seg = item.trim();
                if seg.is_empty() {
                    continue;
                }
                let Some((lhs, rhs)) = seg.split_once('=') else {
                    return Err(OcError::Validation(format!(
                        "invalid --oc-profile selector '{seg}': expected <range|vvvv:dddd>=<profile>"
                    )));
                };
                let lhs = lhs.trim();
                let rhs = rhs.trim();
                if rhs.is_empty() {
                    return Err(OcError::Validation(format!(
                        "missing profile name in selector '{seg}'"
                    )));
                }
                let matcher = parse_selector_matcher(lhs)?;
                selectors.push((matcher, rhs.to_string()));
            }
            if selectors.is_empty() {
                return Err(OcError::Validation(format!(
                    "no selectors found in --oc-profile '{input}'"
                )));
            }
            return Ok(Self::Selectors(selectors));
        }

        let slots = trimmed
            .split(',')
            .map(|s| {
                let t = s.trim();
                (!t.is_empty()).then(|| t.to_string())
            })
            .collect();
        Ok(Self::EmptySlotList(slots))
    }

    /// Resolves the profile name targeting `(gpu_id, pci_vendor_device)` if any.
    pub fn profile_for(&self, gpu_id: u32, pci_vendor_device: (u16, u16)) -> Option<&str> {
        match self {
            Self::Global(name) => Some(name.as_str()),
            Self::EmptySlotList(slots) => slots
                .get(gpu_id as usize)
                .and_then(|s| s.as_deref()),
            Self::Selectors(items) => {
                // Later/more specific matches win; iterate in reverse or match last.
                let mut found = None;
                for (matcher, prof) in items {
                    let matched = match matcher {
                        SelectorMatcher::GpuRange { start, end } => {
                            gpu_id >= *start && gpu_id <= *end
                        }
                        SelectorMatcher::PciVendorDevice {
                            vendor_id,
                            device_id,
                        } => pci_vendor_device == (*vendor_id, *device_id),
                    };
                    if matched {
                        found = Some(prof.as_str());
                    }
                }
                found
            }
        }
    }
}

fn parse_selector_matcher(lhs: &str) -> Result<SelectorMatcher, OcError> {
    if let Some((v_str, d_str)) = lhs.split_once(':') {
        let vendor_id = u16::from_str_radix(v_str.trim(), 16).map_err(|_| {
            OcError::Validation(format!("invalid PCI vendor ID in selector '{lhs}'"))
        })?;
        let device_id = u16::from_str_radix(d_str.trim(), 16).map_err(|_| {
            OcError::Validation(format!("invalid PCI device ID in selector '{lhs}'"))
        })?;
        return Ok(SelectorMatcher::PciVendorDevice {
            vendor_id,
            device_id,
        });
    }

    if let Some((s_str, e_str)) = lhs.split_once('-') {
        let start: u32 = s_str.trim().parse().map_err(|_| {
            OcError::Validation(format!("invalid GPU range start in selector '{lhs}'"))
        })?;
        let end: u32 = e_str.trim().parse().map_err(|_| {
            OcError::Validation(format!("invalid GPU range end in selector '{lhs}'"))
        })?;
        if start > end {
            return Err(OcError::Validation(format!(
                "invalid GPU range {start}-{end} (start > end)"
            )));
        }
        return Ok(SelectorMatcher::GpuRange { start, end });
    }

    let idx: u32 = lhs.parse().map_err(|_| {
        OcError::Validation(format!(
            "invalid selector '{lhs}': expected GPU index, start-end, or vvvv:dddd"
        ))
    })?;
    Ok(SelectorMatcher::GpuRange {
        start: idx,
        end: idx,
    })
}

/// Device metadata and optional overrides passed into [`resolve_oc_plans`].
#[derive(Debug, Clone)]
pub struct PresetTargetDevice {
    pub gpu_id: u32,
    pub pci_bus_id: PciBusId,
    pub vendor: DeviceVendor,
    pub arch_tag: String,
    pub pci_vendor_device: (u16, u16),
    pub manual_override: Option<GpuOcSpec>,
    pub per_gpu_oc_profile: Option<String>,
    pub tier2_tuned: Option<(PathBuf, GpuOcSpec)>,
}

/// Provenance of the resolved OC plan for a single GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OcPlanSource {
    Manual,
    Tier2Tuned(PathBuf),
    Preset {
        catalog_key: String,
        profile_name: String,
    },
    Stock,
}

impl fmt::Display for OcPlanSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Manual => f.write_str("manual"),
            Self::Tier2Tuned(p) => write!(f, "tuned:{}", p.display()),
            Self::Preset {
                catalog_key,
                profile_name,
            } => write!(f, "preset:{catalog_key}.{profile_name}"),
            Self::Stock => f.write_str("stock"),
        }
    }
}

/// Final resolved OC plan for a GPU ready for `OcController` or `--oc-dry-run`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedGpuOcPlan {
    pub gpu_id: u32,
    pub pci_bus_id: PciBusId,
    pub source: OcPlanSource,
    pub spec: GpuOcSpec,
}

/// Resolves per-GPU OC plans obeying Doc 04 §5 precedence:
/// `Manual Overrides > [[gpu]].oc_profile / global --oc-profile (when explicit) > Tier 2 tuned > global --oc-profile > Stock`.
pub fn resolve_oc_plans(
    devices: &[PresetTargetDevice],
    catalog: &PresetCatalog,
    global_oc_profile: Option<&OcProfileSpec>,
) -> Result<Vec<ResolvedGpuOcPlan>, OcError> {
    let mut plans = Vec::with_capacity(devices.len());

    for dev in devices {
        // 1. Manual overrides beat all presets and tuned profiles.
        if let Some(ref manual) = dev.manual_override {
            if manual.has_hardware_oc() {
                manual.validate()?;
                if dev.per_gpu_oc_profile.is_some() || global_oc_profile.is_some() {
                    tracing::info!(
                        "GPU {} has manual OC overrides — skipping preset profile for this device",
                        dev.gpu_id
                    );
                }
                plans.push(ResolvedGpuOcPlan {
                    gpu_id: dev.gpu_id,
                    pci_bus_id: dev.pci_bus_id.clone(),
                    source: OcPlanSource::Manual,
                    spec: manual.clone(),
                });
                continue;
            }
        }

        // 2. Explicit per-GPU `[[gpu]].oc_profile` overrides Tier 2 and global `--oc-profile`.
        if let Some(ref prof_name) = dev.per_gpu_oc_profile {
            let plan = resolve_preset_for_device(dev, catalog, prof_name)?;
            plans.push(plan);
            continue;
        }

        // 3. Matching local Tier 2 tuned profile when no explicit `--oc-profile` override is set.
        if global_oc_profile.is_none() {
            if let Some((ref path, ref tuned_spec)) = dev.tier2_tuned {
                tuned_spec.validate()?;
                plans.push(ResolvedGpuOcPlan {
                    gpu_id: dev.gpu_id,
                    pci_bus_id: dev.pci_bus_id.clone(),
                    source: OcPlanSource::Tier2Tuned(path.clone()),
                    spec: tuned_spec.clone(),
                });
                continue;
            }
        }

        // 4. Global `--oc-profile` selector.
        if let Some(global_spec) = global_oc_profile {
            if let Some(prof_name) = global_spec.profile_for(dev.gpu_id, dev.pci_vendor_device) {
                let plan = resolve_preset_for_device(dev, catalog, prof_name)?;
                plans.push(plan);
                continue;
            }
        }

        // 5. Fallback: mine at stock hardware settings (preserving any fan-only setting).
        let stock_spec = dev.manual_override.clone().unwrap_or_default();
        plans.push(ResolvedGpuOcPlan {
            gpu_id: dev.gpu_id,
            pci_bus_id: dev.pci_bus_id.clone(),
            source: OcPlanSource::Stock,
            spec: stock_spec,
        });
    }

    Ok(plans)
}

fn resolve_preset_for_device(
    dev: &PresetTargetDevice,
    catalog: &PresetCatalog,
    prof_name: &str,
) -> Result<ResolvedGpuOcPlan, OcError> {
    if let Some((key, entry)) =
        catalog.lookup(dev.vendor, &dev.arch_tag, dev.pci_vendor_device, prof_name)
    {
        let mut spec = entry.to_oc_spec()?;
        // Preserve fan overrides from CLI if user passed --gpu-fan / --gpu-fan-target alongside preset.
        if let Some(ref manual) = dev.manual_override {
            if manual.fan_pct.is_some() {
                spec.fan_pct = manual.fan_pct;
            }
            if manual.fan_target_c.is_some() {
                spec.fan_target_c = manual.fan_target_c;
            }
        }
        Ok(ResolvedGpuOcPlan {
            gpu_id: dev.gpu_id,
            pci_bus_id: dev.pci_bus_id.clone(),
            source: OcPlanSource::Preset {
                catalog_key: key.to_string(),
                profile_name: prof_name.to_string(),
            },
            spec,
        })
    } else {
        tracing::warn!(
            "GPU {} ({} {} {:04x}:{:04x}): preset profile '{}' not found in catalog — keeping stock",
            dev.gpu_id,
            dev.vendor,
            dev.arch_tag,
            dev.pci_vendor_device.0,
            dev.pci_vendor_device.1,
            prof_name
        );
        Ok(ResolvedGpuOcPlan {
            gpu_id: dev.gpu_id,
            pci_bus_id: dev.pci_bus_id.clone(),
            source: OcPlanSource::Stock,
            spec: dev.manual_override.clone().unwrap_or_default(),
        })
    }
}

/// Formats resolved OC plans into the human-readable `--oc-dry-run` preview table
/// (`GPU | PCI | Source | lcore | lmem | core_off | mem_off | vddc_off | power | fan_target`).
pub fn format_dry_run_table(plans: &[ResolvedGpuOcPlan]) -> String {
    let mut out = String::new();
    out.push_str(
        "GPU | PCI          | Source                                     | lcore | lmem | core_off | mem_off | vddc_off | power | fan_target\n",
    );
    out.push_str(
        "----+--------------+--------------------------------------------+-------+------+----------+---------+----------+-------+-----------\n",
    );

    let opt_u32 = |v: Option<u32>| v.map_or_else(|| "-".into(), |x| x.to_string());
    let opt_i32 = |v: Option<i32>| v.map_or_else(|| "-".into(), |x| x.to_string());
    let opt_u8 = |v: Option<u8>| v.map_or_else(|| "-".into(), |x| format!("{x}C"));
    let opt_pwr = |v: Option<PowerLimit>| {
        v.map_or_else(
            || "-".into(),
            |p| match p {
                PowerLimit::Watts(w) => format!("{w}W"),
                PowerLimit::Percent(pct) => format!("{pct}%"),
            },
        )
    };

    for p in plans {
        out.push_str(&format!(
            "{:<3} | {:<12} | {:<42} | {:<5} | {:<4} | {:<8} | {:<7} | {:<8} | {:<5} | {}\n",
            p.gpu_id,
            p.pci_bus_id,
            p.source.to_string(),
            opt_u32(p.spec.lcore_mhz),
            opt_u32(p.spec.lmem_mhz),
            opt_i32(p.spec.core_offset_mhz),
            opt_i32(p.spec.mem_offset_mhz),
            opt_i32(p.spec.vddc_offset_mv),
            opt_pwr(p.spec.power_limit),
            opt_u8(p.spec.fan_target_c),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_catalog_covers_all_seven_target_gpus() {
        let cat = PresetCatalog::embedded().unwrap();
        assert_eq!(cat.schema_version, 1);

        let expected = [
            (DeviceVendor::Nvidia, "sm_89", (0x10de, 0x2704)),
            (DeviceVendor::Nvidia, "sm_86", (0x10de, 0x2206)),
            (DeviceVendor::Nvidia, "sm_120", (0x10de, 0x2b85)),
            (DeviceVendor::Nvidia, "sm_75", (0x10de, 0x2189)),
            (DeviceVendor::Nvidia, "sm_75", (0x10de, 0x1e09)),
            (DeviceVendor::Amd, "gfx1031", (0x1002, 0x73df)),
            (DeviceVendor::Amd, "gfx1100", (0x1002, 0x744c)),
            (DeviceVendor::Amd, "gfx1201", (0x1002, 0x7550)),
        ];

        for (vendor, arch, pci_id) in expected {
            for mode in ["eco", "balanced", "max"] {
                let hit = cat.lookup(vendor, arch, pci_id, mode);
                assert!(
                    hit.is_some(),
                    "missing {mode} preset for {vendor}:{arch}:{:04x}:{:04x}",
                    pci_id.0,
                    pci_id.1
                );
            }
        }

        let (k30, e30) = cat
            .lookup(DeviceVendor::Nvidia, "sm_75", (0x10de, 0x2189), "eco")
            .unwrap();
        assert_eq!(k30, "nvidia:sm_75:10de:2189");
        assert!(e30.label.as_deref().unwrap_or("").contains("CMP 30HX"));

        let (k50, e50) = cat
            .lookup(DeviceVendor::Nvidia, "sm_75", (0x10de, 0x1e09), "eco")
            .unwrap();
        assert_eq!(k50, "nvidia:sm_75:10de:1e09");
        assert!(e50.label.as_deref().unwrap_or("").contains("CMP 50HX"));
    }

    #[test]
    fn selectors_manual_precedence_and_dry_run_table() {
        let cat = PresetCatalog::embedded().unwrap();
        let spec = OcProfileSpec::parse("0-1=eco,1002:73df=balanced").unwrap();
        assert_eq!(spec.profile_for(0, (0x10de, 0x2704)), Some("eco"));
        assert_eq!(spec.profile_for(2, (0x1002, 0x73df)), Some("balanced"));
        assert_eq!(spec.profile_for(3, (0x10de, 0x2206)), None);

        let slot_spec = OcProfileSpec::parse("eco,,max").unwrap();
        assert_eq!(slot_spec.profile_for(0, (0, 0)), Some("eco"));
        assert_eq!(slot_spec.profile_for(1, (0, 0)), None);
        assert_eq!(slot_spec.profile_for(2, (0, 0)), Some("max"));

        let devs = vec![
            PresetTargetDevice {
                gpu_id: 0,
                pci_bus_id: PciBusId::parse("01:00.0").unwrap(),
                vendor: DeviceVendor::Nvidia,
                arch_tag: "sm_89".into(),
                pci_vendor_device: (0x10de, 0x2704),
                manual_override: Some(GpuOcSpec {
                    lcore_mhz: Some(2200),
                    ..Default::default()
                }),
                per_gpu_oc_profile: None,
                tier2_tuned: None,
            },
            PresetTargetDevice {
                gpu_id: 1,
                pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
                vendor: DeviceVendor::Amd,
                arch_tag: "gfx1031".into(),
                pci_vendor_device: (0x1002, 0x73df),
                manual_override: None,
                per_gpu_oc_profile: None,
                tier2_tuned: None,
            },
        ];

        let plans = resolve_oc_plans(&devs, &cat, Some(&spec)).unwrap();
        assert_eq!(plans[0].source, OcPlanSource::Manual);
        assert_eq!(plans[0].spec.lcore_mhz, Some(2200));
        assert!(matches!(
            plans[1].source,
            OcPlanSource::Preset {
                ref profile_name,
                ..
            } if profile_name == "balanced"
        ));
        assert_eq!(plans[1].spec.lcore_mhz, Some(2350));

        let table = format_dry_run_table(&plans);
        assert!(table.contains("lcore"));
        assert!(table.contains("0000:01:00.0"));
        assert!(table.contains("0000:09:00.0"));
        assert!(table.contains("manual"));
        assert!(table.contains("balanced"));
    }
}
