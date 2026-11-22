//! Unprivileged Linux `/dev/kfd` + `/sys/class/kfd/kfd/topology` AMD GPU pre-probe.
//!
//! Bypasses OpenCL ICDs and Mesa Rusticl completely (Doc 03 §2.3).

use std::fs;
use std::path::Path;

use crate::device::{GpuArch, PciBdf};
use crate::error::HalError;

/// Discovered AMD GPU node from Linux `/sys/class/kfd/kfd/topology/nodes/<N>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KfdGpuNode {
    pub node_id: u32,
    pub gpu_id: u32,
    pub name: String,
    pub arch: GpuArch,
    pub arch_tag: String,
    pub compute_units: u32,
    pub pci_bdf: PciBdf,
    pub pci_vendor_id: u16,
    pub pci_device_id: u16,
    pub unique_id: u64,
    pub drm_render_minor: u32,
    pub vram_bytes: u64,
    pub max_engine_clk_mhz: u32,
}

impl KfdGpuNode {
    /// Returns a stable GPU UUID string (KFD `unique_id` hex when non-zero, else deterministic
    /// vendor:device:pci_bdf fallback).
    pub fn uuid_string(&self) -> String {
        if self.unique_id != 0 {
            format!("0x{:016x}", self.unique_id)
        } else {
            format!(
                "0x{:04x}:0x{:04x}:{}",
                self.pci_vendor_id, self.pci_device_id, self.pci_bdf
            )
        }
    }

    /// Friendly marketing/codename string for the GPU.
    pub fn display_name(&self) -> String {
        match (self.pci_vendor_id, self.pci_device_id) {
            (0x1002, 0x73df) => "AMD Radeon RX 6700 XT".to_string(),
            (0x1002, 0x73bf) => "AMD Radeon RX 6800/6900 Series".to_string(),
            (0x1002, 0x73ff) => "AMD Radeon RX 6600 Series".to_string(),
            (0x1002, 0x744c) => "AMD Radeon RX 7900 Series".to_string(),
            (0x1002, 0x747e) => "AMD Radeon RX 7800/7700 Series".to_string(),
            (0x1002, 0x7550) => "AMD Radeon RX 9070 Series".to_string(),
            _ if !self.name.is_empty() => format!("AMD {} ({})", self.name, self.arch_tag),
            _ => format!("AMD GPU ({})", self.arch_tag),
        }
    }
}

/// Checks unprivileged access to `/dev/kfd` via `open(O_RDONLY | O_NONBLOCK)` and immediate close.
///
/// Emits an actionable `HalError::PermissionDenied` message on `EACCES`/`EPERM`.
pub fn check_kfd_access() -> Result<(), HalError> {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;

        let path = CString::new("/dev/kfd").expect("static path has no NUL");
        // SAFETY: `path` is a valid NUL-terminated C string; `O_RDONLY | O_NONBLOCK` opens
        // `/dev/kfd` purely to test permissions without blocking or mutating driver state.
        let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK) };
        if fd >= 0 {
            // SAFETY: `fd` is a valid open file descriptor just returned by `libc::open`.
            unsafe {
                libc::close(fd);
            }
            return Ok(());
        }

        let err = std::io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EACCES) | Some(libc::EPERM) => Err(HalError::PermissionDenied(
                "AMD /dev/kfd permission denied — add user to 'render'/'video' group or map --device /dev/kfd"
                    .to_string(),
            )),
            Some(libc::ENOENT) => Err(HalError::DriverMissing(
                "/dev/kfd not present (AMDKFD kernel driver not loaded)".to_string(),
            )),
            _ => Err(HalError::Io(err)),
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        Ok(())
    }
}

/// Enumerates all GPU nodes under `/sys/class/kfd/kfd/topology/nodes/`.
pub fn discover_kfd_gpus() -> Result<Vec<KfdGpuNode>, HalError> {
    discover_kfd_gpus_at(Path::new("/sys/class/kfd/kfd/topology/nodes"))
}

/// Enumerates KFD GPU nodes from a custom topology root directory (testable offline).
pub fn discover_kfd_gpus_at(nodes_root: &Path) -> Result<Vec<KfdGpuNode>, HalError> {
    if !nodes_root.exists() {
        return Ok(Vec::new());
    }

    let mut nodes = Vec::new();
    for entry in fs::read_dir(nodes_root)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(node_id) = file_name.to_str().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };

        let node_dir = entry.path();
        let gpu_id_path = node_dir.join("gpu_id");
        let props_path = node_dir.join("properties");
        if !props_path.exists() {
            continue;
        }

        let gpu_id = fs::read_to_string(&gpu_id_path)
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        if gpu_id == 0 {
            continue; // CPU node (node 0)
        }

        let props_text = fs::read_to_string(&props_path)?;
        let name = fs::read_to_string(node_dir.join("name"))
            .unwrap_or_default()
            .trim()
            .to_string();

        let vram_bytes = read_kfd_vram_bytes(&node_dir.join("mem_banks"))?;
        if let Some(node) = parse_kfd_node(node_id, gpu_id, name, &props_text, vram_bytes) {
            nodes.push(node);
        }
    }

    nodes.sort_by_key(|n| n.pci_bdf);
    Ok(nodes)
}

fn read_kfd_vram_bytes(mem_banks_dir: &Path) -> Result<u64, HalError> {
    if !mem_banks_dir.exists() {
        return Ok(0);
    }

    let mut total_vram: u64 = 0;
    for bank in fs::read_dir(mem_banks_dir)? {
        let bank = bank?;
        let props_path = bank.path().join("properties");
        if !props_path.exists() {
            continue;
        }
        let text = fs::read_to_string(props_path)?;
        let mut heap_type: Option<u32> = None;
        let mut size_in_bytes: u64 = 0;
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
                continue;
            };
            match k {
                "heap_type" => heap_type = v.parse::<u32>().ok(),
                "size_in_bytes" => size_in_bytes = v.parse::<u64>().unwrap_or(0),
                _ => {}
            }
        }
        // heap_type 1 = FB_PUBLIC, heap_type 2 = FB_PRIVATE (discrete VRAM)
        if matches!(heap_type, Some(1 | 2)) {
            total_vram = total_vram.saturating_add(size_in_bytes);
        }
    }

    Ok(total_vram)
}

/// Pure parser for a single KFD node's `properties` file contents.
pub fn parse_kfd_node(
    node_id: u32,
    gpu_id: u32,
    name: String,
    props_text: &str,
    vram_bytes: u64,
) -> Option<KfdGpuNode> {
    let mut simd_count: u32 = 0;
    let mut simd_per_cu: u32 = 0;
    let mut gfx_target_version: u32 = 0;
    let mut domain: u16 = 0;
    let mut location_id: u32 = 0;
    let mut unique_id: u64 = 0;
    let mut drm_render_minor: u32 = 0;
    let mut vendor_id: u16 = 0;
    let mut device_id: u16 = 0;
    let mut max_engine_clk_mhz: u32 = 0;

    for line in props_text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
            continue;
        };
        match k {
            "simd_count" => simd_count = v.parse().unwrap_or(0),
            "simd_per_cu" => simd_per_cu = v.parse().unwrap_or(0),
            "gfx_target_version" => gfx_target_version = v.parse().unwrap_or(0),
            "domain" => domain = v.parse().unwrap_or(0),
            "location_id" => location_id = v.parse().unwrap_or(0),
            "unique_id" => unique_id = v.parse().unwrap_or(0),
            "drm_render_minor" => drm_render_minor = v.parse().unwrap_or(0),
            "vendor_id" => vendor_id = v.parse().unwrap_or(0),
            "device_id" => device_id = v.parse().unwrap_or(0),
            "max_engine_clk_fcompute" => max_engine_clk_mhz = v.parse().unwrap_or(0),
            _ => {}
        }
    }

    if simd_count == 0 {
        return None;
    }
    let arch = GpuArch::from_kfd_gfx_target_version(gfx_target_version)?;
    let compute_units = simd_count.checked_div(simd_per_cu).unwrap_or(simd_count);
    let pci_bdf = PciBdf::from_kfd(domain, location_id);
    let arch_tag = arch.arch_tag();

    Some(KfdGpuNode {
        node_id,
        gpu_id,
        name,
        arch,
        arch_tag,
        compute_units,
        pci_bdf,
        pci_vendor_id: vendor_id,
        pci_device_id: device_id,
        unique_id,
        drm_render_minor,
        vram_bytes,
        max_engine_clk_mhz,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rx6700xt_kfd_properties() {
        let sample = "\
simd_count 80
simd_per_cu 2
gfx_target_version 100301
vendor_id 4098
device_id 29663
location_id 2304
domain 0
drm_render_minor 128
max_engine_clk_fcompute 2855
unique_id 0
";
        let node = parse_kfd_node(
            1,
            30809,
            "navy_flounder".into(),
            sample,
            12_868_124_672,
        )
        .expect("parse_kfd_node");
        assert_eq!(node.arch_tag, "gfx1031");
        assert_eq!(node.compute_units, 40);
        assert_eq!(node.pci_bdf, PciBdf::new(0, 0x09, 0x00, 0));
        assert_eq!(node.drm_render_minor, 128);
        assert_eq!(node.vram_bytes / (1024 * 1024), 12_272);
        assert_eq!(node.display_name(), "AMD Radeon RX 6700 XT");
        assert_eq!(node.uuid_string(), "0x1002:0x73df:0000:09:00.0");
    }
}
