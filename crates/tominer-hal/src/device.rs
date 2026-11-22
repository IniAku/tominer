//! Canonical GPU identity, memory handles, launch descriptors, and `HitRecord` layout.

use std::fmt;
use std::str::FromStr;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tominer_core::types::{ComputeBackendKind, DeviceDescriptor, DeviceVendor, PciBusId};

use crate::error::HalError;

/// Canonical PCI Bus-Device-Function address (`dddd:bb:dd.f`, lowercase hex).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PciBdf {
    pub domain: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

impl PciBdf {
    /// Constructs a `PciBdf` from its numeric components.
    pub const fn new(domain: u16, bus: u8, device: u8, function: u8) -> Self {
        Self {
            domain,
            bus,
            device,
            function,
        }
    }

    /// Decodes a Linux KFD `domain` and `location_id` into a canonical `PciBdf`.
    ///
    /// Per Linux AMDKFD sysfs specification:
    /// `bus = (location_id >> 8) & 0xff`, `device = (location_id >> 3) & 0x1f`,
    /// `function = location_id & 0x7`.
    pub const fn from_kfd(domain: u16, location_id: u32) -> Self {
        Self {
            domain,
            bus: ((location_id >> 8) & 0xff) as u8,
            device: ((location_id >> 3) & 0x1f) as u8,
            function: (location_id & 0x07) as u8,
        }
    }

    /// Parses either `BB:DD.F` or `DDDD:BB:DD.F` into a `PciBdf`.
    pub fn parse(input: &str) -> Result<Self, HalError> {
        let bus_id = PciBusId::parse(input)
            .map_err(|e| HalError::InvalidArg(format!("invalid PCI BDF '{input}': {e}")))?;
        Ok(Self::from(&bus_id))
    }

    /// Converts to `tominer_core::types::PciBusId`.
    pub fn to_pci_bus_id(self) -> PciBusId {
        // Formatted string is guaranteed valid lowercase `dddd:bb:dd.f`.
        PciBusId::parse(&self.to_string()).expect("PciBdf formats as valid PciBusId")
    }
}

impl fmt::Display for PciBdf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}

impl FromStr for PciBdf {
    type Err = HalError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl From<&PciBusId> for PciBdf {
    fn from(id: &PciBusId) -> Self {
        // `PciBusId` guarantees canonical `dddd:bb:dd.f` ASCII hex format.
        let s = id.as_str();
        let domain = u16::from_str_radix(&s[0..4], 16).unwrap_or(0);
        let bus = u8::from_str_radix(&s[5..7], 16).unwrap_or(0);
        let device = u8::from_str_radix(&s[8..10], 16).unwrap_or(0);
        let function = u8::from_str_radix(&s[11..12], 16).unwrap_or(0);
        Self {
            domain,
            bus,
            device,
            function,
        }
    }
}

impl From<PciBusId> for PciBdf {
    fn from(id: PciBusId) -> Self {
        Self::from(&id)
    }
}

impl From<PciBdf> for PciBusId {
    fn from(bdf: PciBdf) -> Self {
        bdf.to_pci_bus_id()
    }
}

/// Supported GPU hardware vendors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vendor {
    Nvidia,
    Amd,
}

impl fmt::Display for Vendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvidia => f.write_str("nvidia"),
            Self::Amd => f.write_str("amd"),
        }
    }
}

impl From<Vendor> for DeviceVendor {
    fn from(v: Vendor) -> Self {
        match v {
            Vendor::Nvidia => DeviceVendor::Nvidia,
            Vendor::Amd => DeviceVendor::Amd,
        }
    }
}

impl From<DeviceVendor> for Vendor {
    fn from(v: DeviceVendor) -> Self {
        match v {
            DeviceVendor::Nvidia => Vendor::Nvidia,
            DeviceVendor::Amd => Vendor::Amd,
        }
    }
}

/// GPU ISA / compute architecture identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuArch {
    /// NVIDIA Compute Capability (e.g., `75` = `sm_75`, `89` = `sm_89`, `120` = `sm_120`).
    CudaSm(u16),
    /// AMD AMDGCN ISA version (e.g., `major = 10, minor = 3, stepping = 1` -> `gfx1031`).
    AmdGfx { major: u8, minor: u8, stepping: u8 },
}

impl GpuArch {
    /// Formats the canonical architecture tag (`sm_89`, `gfx1031`, `gfx1100`, `gfx1201`).
    pub fn arch_tag(self) -> String {
        match self {
            Self::CudaSm(sm) => format!("sm_{sm}"),
            Self::AmdGfx {
                major,
                minor,
                stepping,
            } => format!("gfx{major}{minor:x}{stepping:x}"),
        }
    }

    /// Parses an AMDGPU `gcnArchName` string (e.g., `"gfx1031:xnack-"`, `"gfx1102"`, `"gfx803"`,
    /// `"gfx90a"`) into a normalized `GpuArch::AmdGfx`.
    pub fn from_gcn_arch_name(raw: &str) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        let base = lower.split(':').next()?;
        let rest = base.strip_prefix("gfx")?;
        match rest.len() {
            3 => {
                let major = rest[0..1].parse::<u8>().ok()?;
                let minor = u8::from_str_radix(&rest[1..2], 16).ok()?;
                let stepping = u8::from_str_radix(&rest[2..3], 16).ok()?;
                Some(Self::AmdGfx {
                    major,
                    minor,
                    stepping,
                })
            }
            4 => {
                let major = rest[0..2].parse::<u8>().ok()?;
                let minor = u8::from_str_radix(&rest[2..3], 16).ok()?;
                let stepping = u8::from_str_radix(&rest[3..4], 16).ok()?;
                Some(Self::AmdGfx {
                    major,
                    minor,
                    stepping,
                })
            }
            _ => None,
        }
    }

    /// Decodes a KFD `gfx_target_version` integer (e.g., `100301` -> `gfx1031`).
    pub const fn from_kfd_gfx_target_version(version: u32) -> Option<Self> {
        if version == 0 {
            return None;
        }
        let major = (version / 10_000) as u8;
        let minor = ((version / 100) % 100) as u8;
        let stepping = (version % 100) as u8;
        Some(Self::AmdGfx {
            major,
            minor,
            stepping,
        })
    }

    /// Returns `true` if this architecture meets `tominer`'s hardware support floor:
    /// - NVIDIA Turing (`sm_75`) upward
    /// - AMD RDNA2 (`gfx1030..=gfx1036`), RDNA3 (`gfx1100..=gfx1103`), RDNA4 (`gfx1200..=gfx1201`)
    pub const fn is_supported(self) -> bool {
        match self {
            Self::CudaSm(sm) => sm >= 75,
            Self::AmdGfx {
                major: 10,
                minor: 3,
                stepping,
            } => stepping <= 6,
            Self::AmdGfx {
                major: 11,
                minor: 0,
                stepping,
            } => stepping <= 3,
            Self::AmdGfx {
                major: 12,
                minor: 0,
                stepping,
            } => stepping <= 1,
            Self::AmdGfx { .. } => false,
        }
    }

    /// Encodes the numeric architecture code used by `PRL_HAL_ABI_V1`.
    pub const fn abi_arch_code(self) -> u32 {
        match self {
            Self::CudaSm(sm) => (sm as u32) * 10,
            Self::AmdGfx {
                major,
                minor,
                stepping,
            } => (major as u32) * 100 + (minor as u32) * 10 + (stepping as u32),
        }
    }
}

impl fmt::Display for GpuArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.arch_tag())
    }
}

/// Complete physical identity and capability summary for a discovered GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuIdentity {
    pub vendor: Vendor,
    pub backend_ordinal: u32,
    pub pci_bdf: PciBdf,
    pub uuid: String,
    pub name: String,
    pub arch: GpuArch,
    pub arch_tag: String,
    pub compute_units: u32,
    pub total_vram_bytes: u64,
    pub l2_cache_bytes: u64,
    pub max_l2_persist_bytes: u64,
    pub pci_vendor_device: (u16, u16),
}

impl GpuIdentity {
    /// Converts this hardware identity into a `tominer_core::types::DeviceDescriptor`
    /// for `--list-devices --json`.
    pub fn to_device_descriptor(&self, id: u32, telemetry_available: bool) -> DeviceDescriptor {
        let backend = match self.vendor {
            Vendor::Nvidia => ComputeBackendKind::Cuda,
            Vendor::Amd => ComputeBackendKind::Hip,
        };
        DeviceDescriptor {
            id,
            vendor: self.vendor.into(),
            name: self.name.clone(),
            pci_bus_id: self.pci_bdf.to_pci_bus_id(),
            uuid: self.uuid.clone(),
            arch_target: self.arch_tag.clone(),
            vram_mib: self.total_vram_bytes / (1024 * 1024),
            compute_units: self.compute_units,
            backend,
            telemetry_available,
        }
    }
}

/// Snapshot of loaded GPU memory and core clocks captured during `probe_loaded_clocks`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryClockSnapshot {
    pub actual_mem_mhz: u32,
    pub requested_lock_mhz: Option<u32>,
    pub applied_lock_mhz: Option<u32>,
    pub actual_core_mhz: u32,
}

impl MemoryClockSnapshot {
    /// Returns `true` when the card is operating in a low-bandwidth (`405`/`810` MHz)
    /// memory-clock regime requiring bandwidth-frugal `-mem405` / `azv3` kernels.
    pub const fn is_low_memclock(&self) -> bool {
        if self.actual_mem_mhz > 0 && self.actual_mem_mhz <= 850 {
            return true;
        }
        matches!(self.applied_lock_mhz, Some(405 | 810))
    }
}

/// Architecture & bandwidth optimization profile for a compiled kernel lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaneProfile {
    Standard,
    Mem405LowBw,
    VerifiedPtxFallback,
    GenericIsaFallback,
}

impl LaneProfile {
    /// Canonical string identifier matching `.prlkb` manifest `"profile"` values.
    pub const fn manifest_tag(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Mem405LowBw => "mem405",
            Self::VerifiedPtxFallback => "ptx_fallback",
            Self::GenericIsaFallback => "generic_isa",
        }
    }
}

impl fmt::Display for LaneProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.manifest_tag())
    }
}

/// Priority tier for GPU command streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamPriority {
    /// Active NoisyGEMM / graph execution stream.
    High,
    /// Shadow `jobprep` Merkle / next-nonce prefetch stream.
    Low,
}

/// Operator-selectable host-to-GPU event synchronization policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncPolicy {
    /// Calibrated adaptive spin-then-sleep (`<5 us` launch bubble, `~1-3%` host CPU).
    #[default]
    Auto,
    /// Blocking OS IRQ wait (`~0.1%` host CPU).
    Blocking,
    /// Immediate poll loop with `spin_loop` hint (`<2 us` bubble, 100% of 1 core).
    Spin,
}

/// Opaque device memory allocation handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceBuf {
    pub ptr: u64,
    pub bytes: usize,
}

impl DeviceBuf {
    pub const fn null() -> Self {
        Self { ptr: 0, bytes: 0 }
    }

    pub const fn is_null(self) -> bool {
        self.ptr == 0
    }
}

/// Coherent host-pinned, device-mapped memory buffer (zero-copy `cancel_epoch` & hit ring).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedBuf {
    pub host_ptr: *mut u8,
    pub device_ptr: u64,
    pub bytes: usize,
}

impl PinnedBuf {
    pub const fn null() -> Self {
        Self {
            host_ptr: std::ptr::null_mut(),
            device_ptr: 0,
            bytes: 0,
        }
    }

    pub fn is_null(self) -> bool {
        self.host_ptr.is_null()
    }
}

// SAFETY: `PinnedBuf` is an opaque handle to page-locked host memory mapped into a GPU
// context. Ownership and concurrent access discipline are enforced by the owning `GpuDevice`
// / `ExecutionGraph` thread, which owns the buffer exclusively or uses atomic loads/stores.
unsafe impl Send for PinnedBuf {}
// SAFETY: Sharing a `PinnedBuf` reference across threads is only used for lock-free atomic
// slots (such as `cancel_epoch: AtomicU32`) managed by `ExecutionGraph`.
unsafe impl Sync for PinnedBuf {}

/// Opaque GPU stream handle (`CUstream` / `hipStream_t` / mock ID).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamHandle(pub u64);

/// Opaque GPU event handle (`CUevent` / `hipEvent_t` / mock ID).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EventHandle(pub u64);

/// Opaque loaded kernel module handle (`CUmodule` / `hipModule_t` / mock ID).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModuleHandle(pub u64);

/// Opaque resolved kernel function handle (`CUfunction` / `hipFunction_t` / mock ID).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FunctionHandle(pub u64);

/// 3D grid and block launch dimensions for direct kernel launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchDims {
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

impl LaunchDims {
    pub const fn linear(grid_x: u32, block_x: u32) -> Self {
        Self {
            grid: [grid_x, 1, 1],
            block: [block_x, 1, 1],
        }
    }

    pub const fn grid_2d(grid_x: u32, grid_y: u32, block_x: u32, block_y: u32) -> Self {
        Self {
            grid: [grid_x, grid_y, 1],
            block: [block_x, block_y, 1],
        }
    }
}

/// PearlHash NoisyGEMM matrix geometry descriptor passed to HAL tile/graph builders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PearlGeometry {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u32,
    pub tile_h: u32,
    pub tile_w: u32,
}

impl Default for PearlGeometry {
    fn default() -> Self {
        Self {
            m: 16_384,
            n: 65_536,
            k: 8_192,
            rank: 128,
            tile_h: 8,
            tile_w: 16,
        }
    }
}

/// Recommended per-architecture tile & micro-batch dispatch configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileDispatchConfig {
    pub slice_rows: u32,
    pub batch_slices: u32,
    pub block_threads: u32,
    pub shared_mem_bytes: u32,
    pub a_band_bytes: usize,
}

/// Specification for constructing a pre-instantiated `ExecutionGraph`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphBuildSpec {
    pub geometry: PearlGeometry,
    pub tile_config: TileDispatchConfig,
    pub enable_conditional_cancel: bool,
    pub enable_shadow_stream: bool,
}

/// Device-side buffer pointers bound into an `ExecutionGraph` for a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobDeviceBindings {
    pub job_generation: u64,
    pub a_buf: DeviceBuf,
    pub b_t_buf: DeviceBuf,
    pub header_buf: DeviceBuf,
    pub target_buf: DeviceBuf,
    pub hit_ring_buf: DeviceBuf,
    pub hit_count_buf: DeviceBuf,
    pub hit_ring_capacity: u32,
}

/// Per-slice launch arguments passed into `ExecutionGraph::launch_slice` (zero-alloc hot path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceLaunchArgs {
    pub job_generation: u64,
    pub nonce_start: u64,
    pub row_start: u32,
    pub row_count: u32,
    pub expected_cancel_epoch: u32,
}

/// Timing and cancellation telemetry returned by `EventSync::wait_calibrated`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyncWaitStats {
    pub total_wait: Duration,
    pub slept: Duration,
    pub spun: Duration,
    pub poll_iterations: u32,
    pub cancelled: bool,
}

/// Exact 96-byte GPU-to-host candidate hit record written by NoisyGEMM kernels.
///
/// Layout matches `kernels/hip/common/pearl_math.h` and `kernels/cuda/` verbatim:
/// - `nonce: u64` (offset 0, 8 B)
/// - `tile_row: u32` (offset 8, 4 B)
/// - `tile_col: u32` (offset 12, 4 B)
/// - `ticket_digest: [u8; 32]` (offset 16, 32 B)
/// - `sample_words: [i32; 8]` (offset 48, 32 B)
/// - `job_gen: u64` (offset 80, 8 B)
/// - `_pad: u64` (offset 88, 8 B)
///
/// Total: 96 bytes, 8-byte aligned.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HitRecord {
    pub nonce: u64,
    pub tile_row: u32,
    pub tile_col: u32,
    pub ticket_digest: [u8; 32],
    pub sample_words: [i32; 8],
    pub job_gen: u64,
    pub _pad: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_record_is_exact_96_bytes_and_8_byte_aligned() {
        assert_eq!(std::mem::size_of::<HitRecord>(), 96);
        assert_eq!(std::mem::align_of::<HitRecord>(), 8);
    }

    #[test]
    fn pci_bdf_round_trip_and_kfd_decode() {
        let bdf = PciBdf::from_kfd(0, 0x0900);
        assert_eq!(bdf, PciBdf::new(0, 0x09, 0x00, 0));
        assert_eq!(bdf.to_string(), "0000:09:00.0");

        let bus_id: PciBusId = bdf.into();
        assert_eq!(bus_id.as_str(), "0000:09:00.0");
        assert_eq!(PciBdf::from(bus_id), bdf);

        let parsed = PciBdf::parse("09:00.0").unwrap();
        assert_eq!(parsed, bdf);
    }

    #[test]
    fn gpu_arch_kfd_and_support_floor() {
        let rx6700xt = GpuArch::from_kfd_gfx_target_version(100_301).unwrap();
        assert_eq!(
            rx6700xt,
            GpuArch::AmdGfx {
                major: 10,
                minor: 3,
                stepping: 1
            }
        );
        assert_eq!(rx6700xt.arch_tag(), "gfx1031");
        assert!(rx6700xt.is_supported());

        assert!(GpuArch::CudaSm(75).is_supported());
        assert!(GpuArch::CudaSm(89).is_supported());
        assert!(GpuArch::CudaSm(120).is_supported());
        assert!(!GpuArch::CudaSm(70).is_supported());
        assert!(!GpuArch::CudaSm(61).is_supported());

        assert!(GpuArch::AmdGfx {
            major: 11,
            minor: 0,
            stepping: 0
        }
        .is_supported());
        assert!(GpuArch::AmdGfx {
            major: 12,
            minor: 0,
            stepping: 1
        }
        .is_supported());
        assert!(!GpuArch::AmdGfx {
            major: 10,
            minor: 1,
            stepping: 0
        }
        .is_supported());

        assert_eq!(
            GpuArch::from_gcn_arch_name("gfx1031:xnack-"),
            Some(GpuArch::AmdGfx {
                major: 10,
                minor: 3,
                stepping: 1
            })
        );
        assert_eq!(
            GpuArch::from_gcn_arch_name("gfx1032"),
            Some(GpuArch::AmdGfx {
                major: 10,
                minor: 3,
                stepping: 2
            })
        );
        assert_eq!(
            GpuArch::from_gcn_arch_name("gfx1102"),
            Some(GpuArch::AmdGfx {
                major: 11,
                minor: 0,
                stepping: 2
            })
        );
        assert_eq!(
            GpuArch::from_gcn_arch_name("gfx1201"),
            Some(GpuArch::AmdGfx {
                major: 12,
                minor: 0,
                stepping: 1
            })
        );
        assert_eq!(
            GpuArch::from_gcn_arch_name("gfx1010"),
            Some(GpuArch::AmdGfx {
                major: 10,
                minor: 1,
                stepping: 0
            })
        );
        assert_eq!(
            GpuArch::from_gcn_arch_name("gfx1012"),
            Some(GpuArch::AmdGfx {
                major: 10,
                minor: 1,
                stepping: 2
            })
        );
        assert_eq!(
            GpuArch::from_gcn_arch_name("gfx803"),
            Some(GpuArch::AmdGfx {
                major: 8,
                minor: 0,
                stepping: 3
            })
        );
        let gfx90a = GpuArch::from_gcn_arch_name("gfx90a").unwrap();
        assert_eq!(gfx90a.arch_tag(), "gfx90a");
        assert!(!gfx90a.is_supported());
        assert_eq!(GpuArch::from_gcn_arch_name("sm_89"), None);
        assert_eq!(GpuArch::from_gcn_arch_name("gfx"), None);
        assert_eq!(GpuArch::from_gcn_arch_name(""), None);
    }
}
