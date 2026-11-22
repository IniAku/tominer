//! Non-PTY pipe-safe `--list-devices [--json]` GPU discovery.
//!
//! Probes Linux `/sys/bus/pci/devices`, `/sys/class/drm`, and read-only
//! `/sys/class/kfd/kfd/topology/nodes` for AMD (`0x1002`) and NVIDIA (`0x10de`)
//! display/3D controllers — **zero** OpenCL ICD or Mesa Rusticl calls.

#[cfg(target_os = "linux")]
use std::collections::BTreeMap;
use std::io::{self, Write};
#[cfg(target_os = "linux")]
use std::path::Path;

use tominer_core::exit_codes::{EXIT_ERROR, EXIT_OK};
#[cfg(target_os = "linux")]
use tominer_core::types::{ComputeBackendKind, DeviceVendor, PciBusId};
use tominer_core::types::{DeviceDescriptor, DeviceListReport};
#[cfg(target_os = "windows")]
use tominer_hal::Vendor;

#[cfg(target_os = "linux")]
const PCI_VENDOR_AMD: u16 = 0x1002;
#[cfg(target_os = "linux")]
const PCI_VENDOR_NVIDIA: u16 = 0x10de;
#[cfg(target_os = "linux")]
const PCI_CLASS_VGA: u32 = 0x0300;
#[cfg(target_os = "linux")]
const PCI_CLASS_3D: u32 = 0x0302;

#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Default)]
struct KfdNodeInfo {
    arch_target: String,
    compute_units: u32,
}

/// Discovers AMD and NVIDIA GPUs via `tominer_hal::GpuInventory` (zero OpenCL / Mesa Rusticl),
/// falling back cleanly to Linux sysfs/KFD enumeration when runtime libraries are absent.
pub fn discover_devices(disable_amd: bool, disable_nvidia: bool) -> Vec<DeviceDescriptor> {
    if let Ok(inv) = tominer_hal::GpuInventory::discover(disable_nvidia, disable_amd) {
        if !inv.gpus.is_empty() {
            #[cfg(target_os = "windows")]
            let nvml_available =
                !disable_nvidia && tominer_hwmon::nvml::NvmlBackend::try_open().is_some();
            #[cfg(target_os = "windows")]
            let adl2_available = !disable_amd
                && matches!(tominer_hwmon::adl2::Adl2Backend::try_open(), Ok(Some(_)));

            return inv
                .gpus
                .into_iter()
                .map(|g| {
                    #[cfg(target_os = "linux")]
                    let telem = has_hwmon_or_drm(
                        &Path::new("/sys/bus/pci/devices").join(g.identity.pci_bdf.to_string()),
                    );
                    #[cfg(target_os = "windows")]
                    let telem = match g.identity.vendor {
                        Vendor::Nvidia => nvml_available,
                        Vendor::Amd => adl2_available,
                    };
                    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
                    let telem = false;
                    g.identity.to_device_descriptor(g.index, telem)
                })
                .collect();
        }
    }

    #[cfg(target_os = "linux")]
    {
        discover_linux_devices(disable_amd, disable_nvidia)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (disable_amd, disable_nvidia);
        Vec::new()
    }
}

/// Runs `--list-devices [--json]`, writing directly to `stdout` in a pipe-safe manner.
pub fn run_list_devices(json_output: bool, disable_amd: bool, disable_nvidia: bool) -> i32 {
    if disable_amd && disable_nvidia {
        eprintln!("error: cannot disable both AMD and NVIDIA GPUs simultaneously");
        return EXIT_ERROR;
    }

    let devices = discover_devices(disable_amd, disable_nvidia);
    let report = DeviceListReport::new(devices);

    let mut stdout = io::stdout().lock();
    if json_output {
        match serde_json::to_string_pretty(&report) {
            Ok(serialized) => {
                if writeln!(stdout, "{serialized}").is_err() {
                    return EXIT_ERROR;
                }
            }
            Err(err) => {
                eprintln!("error: failed to serialize device list: {err}");
                return EXIT_ERROR;
            }
        }
    } else if write_aligned_table(&mut stdout, &report).is_err() {
        return EXIT_ERROR;
    }

    let _ = stdout.flush();
    EXIT_OK
}

fn write_aligned_table<W: Write>(w: &mut W, report: &DeviceListReport) -> io::Result<()> {
    writeln!(
        w,
        "{:<3} {:<7} {:<14} {:<10} {:<10} {:<8} {:<10} NAME",
        "ID", "VENDOR", "PCI BUS ID", "TARGET", "VRAM", "CUs/SMs", "TELEMETRY"
    )?;
    for d in &report.devices {
        let vram = if d.vram_mib > 0 {
            format!("{} MiB", d.vram_mib)
        } else {
            "-".to_string()
        };
        let cus = if d.compute_units > 0 {
            d.compute_units.to_string()
        } else {
            "-".to_string()
        };
        let telem = if d.telemetry_available { "ok" } else { "none" };
        writeln!(
            w,
            "{:<3} {:<7} {:<14} {:<10} {:<10} {:<8} {:<10} {}",
            d.id,
            d.vendor.to_string(),
            d.pci_bus_id.as_str(),
            d.arch_target,
            vram,
            cus,
            telem,
            d.name
        )?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn discover_linux_devices(disable_amd: bool, disable_nvidia: bool) -> Vec<DeviceDescriptor> {
    let kfd_map = read_kfd_topology(Path::new("/sys/class/kfd/kfd/topology/nodes"));
    let pci_root = Path::new("/sys/bus/pci/devices");

    let Ok(entries) = std::fs::read_dir(pci_root) else {
        return Vec::new();
    };

    let mut pci_dirs: Vec<(PciBusId, std::path::PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if let Ok(pci) = PciBusId::parse(name_str) {
            pci_dirs.push((pci, entry.path()));
        }
    }
    pci_dirs.sort_by(|(a, _), (b, _)| a.cmp(b));

    let mut devices = Vec::new();
    for (pci, dev_path) in pci_dirs {
        let Some(vendor_id) = read_hex_u16(&dev_path.join("vendor")) else {
            continue;
        };
        let Some(class_raw) = read_hex_u32(&dev_path.join("class")) else {
            continue;
        };
        // PCI class file is 0xCCSSPP (24-bit); high 16 bits are class + subclass.
        let class_subclass = class_raw >> 8;
        if class_subclass != PCI_CLASS_VGA && class_subclass != PCI_CLASS_3D {
            continue;
        }

        let (vendor, backend) = match vendor_id {
            PCI_VENDOR_AMD if !disable_amd => (DeviceVendor::Amd, ComputeBackendKind::Hip),
            PCI_VENDOR_NVIDIA if !disable_nvidia => (DeviceVendor::Nvidia, ComputeBackendKind::Cuda),
            _ => continue,
        };

        let device_id = read_hex_u16(&dev_path.join("device")).unwrap_or(0);
        let uuid = format!("0x{vendor_id:04x}:0x{device_id:04x}:{pci}");

        let (arch_target, compute_units, vram_mib, name) = match vendor {
            DeviceVendor::Amd => {
                let kfd = kfd_map.get(pci.as_str());
                let arch = kfd
                    .map(|k| k.arch_target.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "amdgpu".to_string());
                let cus = kfd.map(|k| k.compute_units).unwrap_or(0);
                let vram_bytes = read_dec_u64(&dev_path.join("mem_info_vram_total")).unwrap_or(0);
                let vram = vram_bytes / (1024 * 1024);
                let label = amd_friendly_name(device_id, &arch);
                (arch, cus, vram, label)
            }
            DeviceVendor::Nvidia => {
                let label = format!("NVIDIA GPU (0x{device_id:04x})");
                ("cuda".to_string(), 0, 0, label)
            }
        };

        let telemetry_available = has_hwmon_or_drm(&dev_path);
        let id = devices.len() as u32;
        devices.push(DeviceDescriptor {
            id,
            vendor,
            name,
            pci_bus_id: pci,
            uuid,
            arch_target,
            vram_mib,
            compute_units,
            backend,
            telemetry_available,
        });
    }

    devices
}

#[cfg(target_os = "linux")]
fn has_hwmon_or_drm(dev_path: &Path) -> bool {
    let hwmon = dev_path.join("hwmon");
    if let Ok(mut rd) = std::fs::read_dir(&hwmon) {
        if rd.next().is_some() {
            return true;
        }
    }
    let drm = dev_path.join("drm");
    if let Ok(mut rd) = std::fs::read_dir(&drm) {
        if rd.next().is_some() {
            return true;
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn read_kfd_topology(nodes_root: &Path) -> BTreeMap<String, KfdNodeInfo> {
    let mut map = BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(nodes_root) else {
        return map;
    };

    for entry in entries.flatten() {
        let props_path = entry.path().join("properties");
        let Ok(content) = std::fs::read_to_string(&props_path) else {
            continue;
        };

        let mut domain: u32 = 0;
        let mut location_id: u32 = 0;
        let mut gfx_target_version: u32 = 0;
        let mut simd_count: u32 = 0;
        let mut simd_per_cu: u32 = 0;

        for line in content.lines() {
            let mut parts = line.split_whitespace();
            let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
                continue;
            };
            match k {
                "domain" => domain = v.parse().unwrap_or(0),
                "location_id" => location_id = v.parse().unwrap_or(0),
                "gfx_target_version" => gfx_target_version = v.parse().unwrap_or(0),
                "simd_count" => simd_count = v.parse().unwrap_or(0),
                "simd_per_cu" => simd_per_cu = v.parse().unwrap_or(0),
                _ => {}
            }
        }

        if gfx_target_version == 0 || location_id == 0 {
            continue;
        }

        let bus = (location_id >> 8) & 0xff;
        let dev = (location_id >> 3) & 0x1f;
        let func = location_id & 0x07;
        let pci = format!("{domain:04x}:{bus:02x}:{dev:02x}.{func:x}");

        let arch_target = decode_gfx_target_version(gfx_target_version);
        let compute_units = simd_count.checked_div(simd_per_cu).unwrap_or(0);

        map.insert(
            pci,
            KfdNodeInfo {
                arch_target,
                compute_units,
            },
        );
    }

    map
}

#[cfg(target_os = "linux")]
fn decode_gfx_target_version(version: u32) -> String {
    let major = version / 10_000;
    let minor = (version / 100) % 100;
    let stepping = version % 100;
    format!("gfx{major}{minor:x}{stepping:x}")
}

#[cfg(target_os = "linux")]
fn amd_friendly_name(device_id: u16, arch: &str) -> String {
    match device_id {
        0x73df => "AMD Radeon RX 6700 XT / 6750 XT".to_string(),
        0x73bf => "AMD Radeon RX 6800 / 6900 Series".to_string(),
        0x73ff => "AMD Radeon RX 6600 Series".to_string(),
        0x744c => "AMD Radeon RX 7900 Series".to_string(),
        0x747e => "AMD Radeon RX 7800 XT / 7700 XT".to_string(),
        _ => format!("AMD GPU ({arch}, 0x{device_id:04x})"),
    }
}

#[cfg(target_os = "linux")]
fn read_hex_u16(path: &Path) -> Option<u16> {
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim().strip_prefix("0x").unwrap_or(raw.trim());
    u16::from_str_radix(trimmed, 16).ok()
}

#[cfg(target_os = "linux")]
fn read_hex_u32(path: &Path) -> Option<u32> {
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim().strip_prefix("0x").unwrap_or(raw.trim());
    u32::from_str_radix(trimmed, 16).ok()
}

#[cfg(target_os = "linux")]
fn read_dec_u64(path: &Path) -> Option<u64> {
    let raw = std::fs::read_to_string(path).ok()?;
    raw.trim().parse().ok()
}
