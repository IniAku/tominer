//! Guarded NVML `nvmlInternalGetExportTable` 405/810 MHz memory-clock lock fallback,
//! Linux `dladdr()` + `/proc/self/maps` library bounds verification, 3-layout policy
//! validation, snapshot retention, external-drift detection, and baseline rollback.

use std::collections::HashMap;
use std::fmt;
#[cfg(target_os = "linux")]
use std::fs;

use serde::{Deserialize, Serialize};
use tominer_core::types::PciBusId;

/// Exact 405 MHz memory clock constant in kHz (`0x62e08`).
pub const MEMLOCK_405_KHZ: u32 = 405_000;
/// Exact 810 MHz memory clock constant in kHz (`0xc5c10`).
pub const MEMLOCK_810_KHZ: u32 = 810_000;
/// Exact 100 MHz reference constant in kHz used by Compact Short policy tables.
pub const MEMLOCK_REF100_KHZ: u32 = 100_000;

/// Canonical clock snapshot emitted after memory-lock probing for `.prlkb` `-mem405` routing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemLockClockSnapshot {
    pub actual_mem_mhz: u32,
    pub requested_lock_mhz: Option<u32>,
    pub applied_lock_mhz: Option<u32>,
    pub actual_core_mhz: u32,
}

impl MemLockClockSnapshot {
    /// Returns `true` when memory clock indicates the bandwidth-frugal `-mem405` / `azv3` lane.
    pub const fn is_low_memclock(&self) -> bool {
        if self.actual_mem_mhz > 0 && self.actual_mem_mhz <= 850 {
            return true;
        }
        matches!(self.applied_lock_mhz, Some(405 | 810))
    }
}

/// Errors produced by guarded NVML internal memory-policy operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MemLockError {
    #[error("native memory-control function is outside the selected NVML library (addr=0x{addr:x}, lib='{lib}')")]
    FunctionOutsideLibrary { addr: usize, lib: String },

    #[error("failed to resolve NVML symbol via dladdr")]
    DladdrFailed,

    #[error("unable to read /proc/self/maps: {0}")]
    ProcMapsFailed(String),

    #[error("unsupported target memory lock {target_mhz} MHz for internal policy (expected 405 or 810)")]
    UnsupportedTargetMhz { target_mhz: u32 },

    #[error("no valid NVML memory policy layout matched target {target_khz} kHz")]
    LayoutMismatch { target_khz: u32 },

    #[error("native memory policy retention verification failed: expected {expected_len} B match")]
    RetentionMismatch { expected_len: usize },

    #[error("native memory policy backend failed: {0}")]
    BackendError(String),

    #[error("810 MHz NVML memory lock is blocked on Linux unless --force-mclock-810 is enabled (use 405 MHz)")]
    Linux810BlockedWithoutForce,
}

/// Verified executable address ranges belonging to the `dlopen`ed NVML library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvmlLibraryBounds {
    pub lib_path: String,
    pub exec_ranges: Vec<(usize, usize)>,
}

impl NvmlLibraryBounds {
    /// Checks whether `addr` resides inside any mapped executable range of the selected NVML library.
    pub fn contains(&self, addr: usize) -> bool {
        self.exec_ranges
            .iter()
            .any(|&(start, end)| addr >= start && addr < end)
    }
}

/// Parses executable (`r-xp` / `..x.`) memory mappings for `lib_path` from Linux `/proc/self/maps`.
pub fn parse_proc_maps_exec_ranges(maps_content: &str, lib_path: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let target_name = std::path::Path::new(lib_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(lib_path);

    for line in maps_content.lines() {
        let mut cols = line.split_whitespace();
        let Some(addr_range) = cols.next() else {
            continue;
        };
        let Some(perms) = cols.next() else {
            continue;
        };
        if !perms.contains('x') {
            continue;
        }
        // Skip offset, dev, inode; remaining tail is pathname (if present).
        let _offset = cols.next();
        let _dev = cols.next();
        let _inode = cols.next();
        let Some(mapped_path) = cols.next() else {
            continue;
        };
        if mapped_path != lib_path && !mapped_path.ends_with(target_name) {
            continue;
        }
        if let Some((start_s, end_s)) = addr_range.split_once('-') {
            if let (Ok(start), Ok(end)) = (
                usize::from_str_radix(start_s, 16),
                usize::from_str_radix(end_s, 16),
            ) {
                if start < end {
                    ranges.push((start, end));
                }
            }
        }
    }
    ranges
}

/// Verifies that `fn_addr` lies within `bounds.exec_ranges`.
pub fn verify_fn_in_library_bounds(
    fn_addr: usize,
    bounds: &NvmlLibraryBounds,
) -> Result<(), MemLockError> {
    if fn_addr != 0 && bounds.contains(fn_addr) {
        Ok(())
    } else {
        tracing::warn!(
            "native memory-control function is outside the selected NVML library (addr=0x{:x}, lib='{}')",
            fn_addr,
            bounds.lib_path
        );
        Err(MemLockError::FunctionOutsideLibrary {
            addr: fn_addr,
            lib: bounds.lib_path.clone(),
        })
    }
}

/// Verifies on Linux via `dladdr()` + `/proc/self/maps` that `fn_addr` resides inside the
/// executable segment of the expected `libnvidia-ml` shared library.
#[cfg(target_os = "linux")]
pub fn verify_nvml_symbol_linux(
    fn_addr: usize,
    expected_lib_substr: &str,
) -> Result<NvmlLibraryBounds, MemLockError> {
    if fn_addr == 0 {
        return Err(MemLockError::DladdrFailed);
    }

    let mut info: libc::Dl_info = unsafe {
        // SAFETY: `Dl_info` is a plain C struct; zero-initializing before `dladdr` is valid.
        std::mem::zeroed()
    };
    let rc = unsafe {
        // SAFETY: `fn_addr` is non-zero and `dladdr` only inspects ELF symbol tables without
        // dereferencing the pointer as Rust data; `info` points to writable stack storage.
        libc::dladdr(fn_addr as *const std::ffi::c_void, &mut info)
    };
    if rc == 0 || info.dli_fname.is_null() {
        return Err(MemLockError::DladdrFailed);
    }

    let lib_path = unsafe {
        // SAFETY: `dladdr` guarantees `dli_fname` is a NUL-terminated static C string when non-null.
        std::ffi::CStr::from_ptr(info.dli_fname)
            .to_string_lossy()
            .into_owned()
    };

    if !lib_path.contains(expected_lib_substr) {
        return Err(MemLockError::FunctionOutsideLibrary {
            addr: fn_addr,
            lib: lib_path,
        });
    }

    let maps = fs::read_to_string("/proc/self/maps")
        .map_err(|e| MemLockError::ProcMapsFailed(e.to_string()))?;
    let exec_ranges = parse_proc_maps_exec_ranges(&maps, &lib_path);
    let bounds = NvmlLibraryBounds {
        lib_path,
        exec_ranges,
    };
    verify_fn_in_library_bounds(fn_addr, &bounds)?;
    Ok(bounds)
}

/// Parses `OptionalHeader.SizeOfImage` from an in-memory Windows PE DOS/NT header buffer.
///
/// Supports both PE32 (`0x010b`) and PE32+ (`0x020b`) images and returns `None` on malformed
/// DOS/NT signatures, truncated buffers, or zero `SizeOfImage`.
pub fn parse_pe_size_of_image(header_bytes: &[u8]) -> Option<usize> {
    // DOS header is 64 bytes (`e_magic` at 0..2, `e_lfanew` at 60..64).
    if header_bytes.len() < 64 || &header_bytes[0..2] != b"MZ" {
        return None;
    }
    let e_lfanew = u32::from_le_bytes([
        header_bytes[60],
        header_bytes[61],
        header_bytes[62],
        header_bytes[63],
    ]) as usize;
    if e_lfanew < 64 {
        return None;
    }

    // NT headers: 4-byte "PE\0\0" signature + 20-byte IMAGE_FILE_HEADER + OptionalHeader.
    // `SizeOfImage` resides at offset 56..60 inside both PE32 and PE32+ OptionalHeaders.
    let opt_off = e_lfanew.checked_add(24)?;
    let size_of_image_end = opt_off.checked_add(60)?;
    if size_of_image_end > header_bytes.len() {
        return None;
    }
    if &header_bytes[e_lfanew..e_lfanew + 4] != b"PE\0\0" {
        return None;
    }

    let size_of_opt_header =
        u16::from_le_bytes([header_bytes[e_lfanew + 20], header_bytes[e_lfanew + 21]]) as usize;
    if size_of_opt_header < 60 {
        return None;
    }

    let opt_magic = u16::from_le_bytes([header_bytes[opt_off], header_bytes[opt_off + 1]]);
    if opt_magic != 0x010b && opt_magic != 0x020b {
        return None;
    }

    let size_of_image = u32::from_le_bytes([
        header_bytes[opt_off + 56],
        header_bytes[opt_off + 57],
        header_bytes[opt_off + 58],
        header_bytes[opt_off + 59],
    ]) as usize;
    if size_of_image == 0 {
        return None;
    }
    Some(size_of_image)
}

/// Validates a symbol address against a module's PE header `SizeOfImage` and expected DLL name.
pub fn verify_pe_symbol_bounds(
    module_base: usize,
    header_bytes: &[u8],
    lib_path: String,
    expected_lib_substr: &str,
    fn_addr: usize,
) -> Result<NvmlLibraryBounds, MemLockError> {
    if fn_addr == 0 || module_base == 0 {
        return Err(MemLockError::DladdrFailed);
    }
    if !lib_path
        .to_ascii_lowercase()
        .contains(&expected_lib_substr.to_ascii_lowercase())
    {
        return Err(MemLockError::FunctionOutsideLibrary {
            addr: fn_addr,
            lib: lib_path,
        });
    }
    let Some(size_of_image) = parse_pe_size_of_image(header_bytes) else {
        return Err(MemLockError::FunctionOutsideLibrary {
            addr: fn_addr,
            lib: lib_path,
        });
    };
    let end = module_base.saturating_add(size_of_image);
    let bounds = NvmlLibraryBounds {
        lib_path,
        exec_ranges: vec![(module_base, end)],
    };
    verify_fn_in_library_bounds(fn_addr, &bounds)?;
    Ok(bounds)
}

/// Verifies on Windows via `GetModuleHandleExW(FROM_ADDRESS | UNCHANGED_REFCOUNT)` +
/// `GetModuleFileNameW` + PE `SizeOfImage` bounds that `fn_addr` resides inside the expected
/// `nvml.dll` module image.
#[cfg(target_os = "windows")]
pub fn verify_nvml_symbol_windows(
    fn_addr: usize,
    expected_lib_substr: &str,
) -> Result<NvmlLibraryBounds, MemLockError> {
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    const PE_HEADER_PAGE_BYTES: usize = 4096;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleExW(
            dw_flags: u32,
            lp_module_name: *const u16,
            ph_module: *mut *mut std::ffi::c_void,
        ) -> i32;
        fn GetModuleFileNameW(
            h_module: *mut std::ffi::c_void,
            lp_filename: *mut u16,
            n_size: u32,
        ) -> u32;
    }

    if fn_addr == 0 {
        return Err(MemLockError::DladdrFailed);
    }

    let mut hmodule: *mut std::ffi::c_void = std::ptr::null_mut();
    let ok = unsafe {
        // SAFETY: `FROM_ADDRESS | UNCHANGED_REFCOUNT` instructs `GetModuleHandleExW` to treat
        // `fn_addr` as a code/data address without incrementing module refcount; `hmodule` is
        // writable stack storage.
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            fn_addr as *const u16,
            &mut hmodule,
        )
    };
    if ok == 0 || hmodule.is_null() {
        return Err(MemLockError::DladdrFailed);
    }

    let mut path_buf = [0u16; 1024];
    let path_len = unsafe {
        // SAFETY: `hmodule` is a valid loaded module handle returned by `GetModuleHandleExW`,
        // and `path_buf` has capacity `path_buf.len()` UTF-16 code units.
        GetModuleFileNameW(hmodule, path_buf.as_mut_ptr(), path_buf.len() as u32)
    };
    if path_len == 0 || (path_len as usize) >= path_buf.len() {
        return Err(MemLockError::DladdrFailed);
    }
    let lib_path = String::from_utf16_lossy(&path_buf[..path_len as usize]);

    let module_base = hmodule as usize;
    let header_bytes = unsafe {
        // SAFETY: `hmodule` is the base address of a live loaded PE image in the current process;
        // Windows guarantees the first 4096-byte header page of any loaded PE module is mapped
        // and readable.
        std::slice::from_raw_parts(module_base as *const u8, PE_HEADER_PAGE_BYTES)
    };

    verify_pe_symbol_bounds(
        module_base,
        header_bytes,
        lib_path,
        expected_lib_substr,
        fn_addr,
    )
}

/// Windows delegation for `verify_nvml_symbol_linux` callers (`nvml.rs`).
#[cfg(target_os = "windows")]
pub fn verify_nvml_symbol_linux(
    fn_addr: usize,
    expected_lib_substr: &str,
) -> Result<NvmlLibraryBounds, MemLockError> {
    let win_substr = if expected_lib_substr.eq_ignore_ascii_case("libnvidia-ml") {
        "nvml"
    } else {
        expected_lib_substr
    };
    verify_nvml_symbol_windows(fn_addr, win_substr)
}

/// Non-Linux, non-Windows stub for symbol bounds verification.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn verify_nvml_symbol_linux(
    fn_addr: usize,
    expected_lib_substr: &str,
) -> Result<NvmlLibraryBounds, MemLockError> {
    if fn_addr == 0 {
        return Err(MemLockError::DladdrFailed);
    }
    Ok(NvmlLibraryBounds {
        lib_path: expected_lib_substr.to_string(),
        exec_ranges: vec![(fn_addr, fn_addr.saturating_add(1))],
    })
}

/// Three supported NVML internal memory-policy table layouts (Doc 04 §4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemPolicyLayoutKind {
    /// Layout 1: P8 memory reference + P0 floor triple validated against `405,000` kHz (`0x62e08`).
    Layout1P8P0Fixed405,
    /// Layout 2: Legacy 810/Base table where base memory frequency exceeds `810 MHz` (`810,000` kHz).
    Layout2Legacy810Base,
    /// Layout 3: Compact short layout validating `reference100` (`100,000` kHz) + `P5/P3` rows + header echo.
    Layout3CompactShort,
}

impl fmt::Display for MemPolicyLayoutKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layout1P8P0Fixed405 => f.write_str("layout1_p8_p0_405khz"),
            Self::Layout2Legacy810Base => f.write_str("layout2_legacy_810khz"),
            Self::Layout3CompactShort => f.write_str("layout3_compact_short"),
        }
    }
}

/// Layout 1 — P8/P0 Fixed 405 MHz Policy Table (`405,000` kHz = `0x62e08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout1P8P0Table {
    pub p8_mem_ref_khz: u32,
    pub p0_floor_triple_khz: [u32; 3],
    pub active_lock_khz: u32,
}

impl Layout1P8P0Table {
    /// Validates Layout 1 against `405,000` kHz (`0x62e08`).
    pub fn validate(&self) -> bool {
        self.p8_mem_ref_khz == MEMLOCK_405_KHZ
            && self.p0_floor_triple_khz.contains(&MEMLOCK_405_KHZ)
            && self.p0_floor_triple_khz.iter().all(|&f| f >= MEMLOCK_405_KHZ)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(20);
        out.extend_from_slice(&self.p8_mem_ref_khz.to_le_bytes());
        for v in self.p0_floor_triple_khz {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.active_lock_khz.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 20 {
            return None;
        }
        let rd = |idx: usize| -> u32 {
            u32::from_le_bytes([
                bytes[idx],
                bytes[idx + 1],
                bytes[idx + 2],
                bytes[idx + 3],
            ])
        };
        Some(Self {
            p8_mem_ref_khz: rd(0),
            p0_floor_triple_khz: [rd(4), rd(8), rd(12)],
            active_lock_khz: rd(16),
        })
    }
}

/// Layout 2 — Legacy 810/Base Policy Table (`810,000` kHz = `0xc5c10`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout2Legacy810Table {
    pub base_mem_khz: u32,
    pub entry_810_khz: u32,
    pub active_lock_khz: u32,
}

impl Layout2Legacy810Table {
    /// Validates `810,000` kHz entry where base memory frequency strictly exceeds `810 MHz`.
    pub fn validate(&self) -> bool {
        self.entry_810_khz == MEMLOCK_810_KHZ && self.base_mem_khz > MEMLOCK_810_KHZ
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&self.base_mem_khz.to_le_bytes());
        out.extend_from_slice(&self.entry_810_khz.to_le_bytes());
        out.extend_from_slice(&self.active_lock_khz.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 12 {
            return None;
        }
        let rd = |idx: usize| -> u32 {
            u32::from_le_bytes([
                bytes[idx],
                bytes[idx + 1],
                bytes[idx + 2],
                bytes[idx + 3],
            ])
        };
        Some(Self {
            base_mem_khz: rd(0),
            entry_810_khz: rd(4),
            active_lock_khz: rd(8),
        })
    }
}

/// Layout 3 — Compact Short Policy Table (`reference100` + `P5/P3` rows + echoed policy header).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout3CompactShortTable {
    pub reference100_khz: u32,
    pub p5_row_khz: u32,
    pub p3_row_khz: u32,
    pub policy_header_khz: u32,
    pub echoed_header_khz: u32,
}

impl Layout3CompactShortTable {
    /// Validates `reference100` (`100,000` kHz), valid `P5`/`P3` rows, and exact header echo.
    pub fn validate(&self) -> bool {
        self.reference100_khz == MEMLOCK_REF100_KHZ
            && (self.p5_row_khz == MEMLOCK_405_KHZ || self.p5_row_khz == MEMLOCK_810_KHZ)
            && (self.p3_row_khz == MEMLOCK_405_KHZ || self.p3_row_khz == MEMLOCK_810_KHZ)
            && self.policy_header_khz == self.echoed_header_khz
            && (self.policy_header_khz == MEMLOCK_405_KHZ
                || self.policy_header_khz == MEMLOCK_810_KHZ
                || self.policy_header_khz == 0)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(20);
        out.extend_from_slice(&self.reference100_khz.to_le_bytes());
        out.extend_from_slice(&self.p5_row_khz.to_le_bytes());
        out.extend_from_slice(&self.p3_row_khz.to_le_bytes());
        out.extend_from_slice(&self.policy_header_khz.to_le_bytes());
        out.extend_from_slice(&self.echoed_header_khz.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 20 {
            return None;
        }
        let rd = |idx: usize| -> u32 {
            u32::from_le_bytes([
                bytes[idx],
                bytes[idx + 1],
                bytes[idx + 2],
                bytes[idx + 3],
            ])
        };
        Some(Self {
            reference100_khz: rd(0),
            p5_row_khz: rd(4),
            p3_row_khz: rd(8),
            policy_header_khz: rd(12),
            echoed_header_khz: rd(16),
        })
    }
}

/// Discovered and validated NVML memory policy table across the 3 layouts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiscoveredMemPolicy {
    Layout1(Layout1P8P0Table),
    Layout2(Layout2Legacy810Table),
    Layout3(Layout3CompactShortTable),
}

impl DiscoveredMemPolicy {
    pub fn kind(&self) -> MemPolicyLayoutKind {
        match self {
            Self::Layout1(_) => MemPolicyLayoutKind::Layout1P8P0Fixed405,
            Self::Layout2(_) => MemPolicyLayoutKind::Layout2Legacy810Base,
            Self::Layout3(_) => MemPolicyLayoutKind::Layout3CompactShort,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Layout1(t) => t.to_bytes(),
            Self::Layout2(t) => t.to_bytes(),
            Self::Layout3(t) => t.to_bytes(),
        }
    }

    /// Attempts to discover a valid layout for `target_khz` (`405_000` or `810_000`) from raw
    /// policy table bytes.
    pub fn discover_from_bytes(bytes: &[u8], target_khz: u32) -> Result<Self, MemLockError> {
        if target_khz != MEMLOCK_405_KHZ && target_khz != MEMLOCK_810_KHZ {
            return Err(MemLockError::UnsupportedTargetMhz {
                target_mhz: target_khz / 1000,
            });
        }

        // Check Layout 2 (12 bytes) first if length == 12.
        if let Some(l2) = Layout2Legacy810Table::from_bytes(bytes) {
            if target_khz == MEMLOCK_810_KHZ && l2.validate() {
                return Ok(Self::Layout2(l2));
            }
        }

        // Check Layout 3 (20 bytes, identifiable by exact reference100 = 100_000 kHz).
        if let Some(l3) = Layout3CompactShortTable::from_bytes(bytes) {
            if l3.validate()
                && (l3.p5_row_khz == target_khz || l3.p3_row_khz == target_khz)
            {
                return Ok(Self::Layout3(l3));
            }
        }

        // Check Layout 1 (20 bytes, P8 = 405_000 kHz & P0 floor triple).
        if let Some(l1) = Layout1P8P0Table::from_bytes(bytes) {
            if target_khz == MEMLOCK_405_KHZ && l1.validate() {
                return Ok(Self::Layout1(l1));
            }
        }

        Err(MemLockError::LayoutMismatch { target_khz })
    }

    /// Produces mutated policy bytes locking memory to `target_khz` (`405_000` or `810_000`).
    pub fn with_applied_lock(&self, target_khz: u32) -> Result<Self, MemLockError> {
        match self {
            Self::Layout1(t) if target_khz == MEMLOCK_405_KHZ => {
                let mut next = t.clone();
                next.active_lock_khz = MEMLOCK_405_KHZ;
                next.p0_floor_triple_khz = [MEMLOCK_405_KHZ, MEMLOCK_405_KHZ, MEMLOCK_405_KHZ];
                Ok(Self::Layout1(next))
            }
            Self::Layout2(t) if target_khz == MEMLOCK_810_KHZ => {
                let mut next = t.clone();
                next.active_lock_khz = MEMLOCK_810_KHZ;
                Ok(Self::Layout2(next))
            }
            Self::Layout3(t)
                if target_khz == MEMLOCK_405_KHZ || target_khz == MEMLOCK_810_KHZ =>
            {
                let mut next = t.clone();
                next.policy_header_khz = target_khz;
                next.echoed_header_khz = target_khz;
                Ok(Self::Layout3(next))
            }
            _ => Err(MemLockError::LayoutMismatch { target_khz }),
        }
    }
}

/// Retained snapshot of an owner-applied native memory policy row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemPolicySnapshot {
    pub pci_bus_id: PciBusId,
    pub layout: MemPolicyLayoutKind,
    pub target_khz: u32,
    pub baseline_bytes: Vec<u8>,
    pub applied_bytes: Vec<u8>,
}

/// Returns `true` when `current_bytes` differ from the owner-applied `snapshot.applied_bytes`.
pub fn detect_external_drift(snapshot: &MemPolicySnapshot, current_bytes: &[u8]) -> bool {
    snapshot.applied_bytes.as_slice() != current_bytes
}

/// Trait abstracting raw driver memory-policy table read/write for real NVML export tables or tests.
pub trait MemPolicyIo: Send + Sync {
    fn read_policy_bytes(&self, pci: &PciBusId) -> Result<Vec<u8>, MemLockError>;
    fn write_policy_bytes(&self, pci: &PciBusId, bytes: &[u8]) -> Result<(), MemLockError>;
    fn read_actual_clocks_mhz(&self, pci: &PciBusId) -> Result<(u32, u32), MemLockError>;
}

/// Manages guarded `405/810` MHz policy mutations, retention verification, external-drift
/// detection, and baseline rollback per GPU.
pub struct NvmlMemLockManager {
    active_snapshots: HashMap<PciBusId, MemPolicySnapshot>,
}

impl NvmlMemLockManager {
    pub fn new() -> Self {
        Self {
            active_snapshots: HashMap::new(),
        }
    }

    pub fn active_snapshot(&self, pci: &PciBusId) -> Option<&MemPolicySnapshot> {
        self.active_snapshots.get(pci)
    }

    /// Enforces the Linux `405 MHz` low-memclock policy (`B11`): on Linux, requesting `810 MHz`
    /// without `force_mclock_810` emits a warning and downgrades to `405 MHz`, or returns
    /// [`MemLockError::Linux810BlockedWithoutForce`] if only `810 MHz` is supported by the table.
    pub fn apply_mem_lock_with_policy(
        &mut self,
        io: &dyn MemPolicyIo,
        pci: &PciBusId,
        requested_mhz: u32,
        force_mclock_810: bool,
    ) -> Result<MemLockClockSnapshot, MemLockError> {
        #[cfg(not(target_os = "linux"))]
        let _ = force_mclock_810;
        #[cfg(target_os = "linux")]
        if requested_mhz == 810 && !force_mclock_810 {
            tracing::warn!(
                pci = %pci,
                "810 MHz memory clock lock hurts Linux RTX core clocks; downgrading to 405 MHz (pass --force-mclock-810 to override)"
            );
            return match self.apply_mem_lock(io, pci, 405) {
                Ok(mut snap) => {
                    snap.requested_lock_mhz = Some(requested_mhz);
                    Ok(snap)
                }
                Err(MemLockError::LayoutMismatch { .. }) => {
                    Err(MemLockError::Linux810BlockedWithoutForce)
                }
                Err(other) => Err(other),
            };
        }
        self.apply_mem_lock(io, pci, requested_mhz)
    }

    /// Strict Linux policy variant that blocks `810 MHz` unless `force_mclock_810 == true`.
    pub fn apply_mem_lock_strict(
        &mut self,
        io: &dyn MemPolicyIo,
        pci: &PciBusId,
        requested_mhz: u32,
        force_mclock_810: bool,
    ) -> Result<MemLockClockSnapshot, MemLockError> {
        #[cfg(not(target_os = "linux"))]
        let _ = force_mclock_810;
        #[cfg(target_os = "linux")]
        if requested_mhz == 810 && !force_mclock_810 {
            tracing::warn!(
                pci = %pci,
                "810 MHz memory clock lock blocked on Linux without --force-mclock-810"
            );
            return Err(MemLockError::Linux810BlockedWithoutForce);
        }
        self.apply_mem_lock(io, pci, requested_mhz)
    }

    /// Discovers the matching layout, captures baseline bytes, writes the `405`/`810` MHz
    /// lock, verifies post-write retention, and returns a [`MemLockClockSnapshot`] for `.prlkb`
    /// kernel routing.
    pub fn apply_mem_lock(
        &mut self,
        io: &dyn MemPolicyIo,
        pci: &PciBusId,
        target_mhz: u32,
    ) -> Result<MemLockClockSnapshot, MemLockError> {
        if target_mhz != 405 && target_mhz != 810 {
            return Err(MemLockError::UnsupportedTargetMhz { target_mhz });
        }
        let target_khz = target_mhz * 1000;

        let baseline_bytes = io.read_policy_bytes(pci)?;
        let discovered = DiscoveredMemPolicy::discover_from_bytes(&baseline_bytes, target_khz)?;
        let mutated = discovered.with_applied_lock(target_khz)?;
        let applied_bytes = mutated.to_bytes();

        if let Err(err) = io.write_policy_bytes(pci, &applied_bytes) {
            let _ = io.write_policy_bytes(pci, &baseline_bytes);
            return Err(err);
        }

        // Verify retention immediately post-write.
        let readback = io.read_policy_bytes(pci)?;
        if readback != applied_bytes {
            let _ = io.write_policy_bytes(pci, &baseline_bytes);
            return Err(MemLockError::RetentionMismatch {
                expected_len: applied_bytes.len(),
            });
        }

        let snapshot = MemPolicySnapshot {
            pci_bus_id: pci.clone(),
            layout: discovered.kind(),
            target_khz,
            baseline_bytes,
            applied_bytes,
        };
        self.active_snapshots.insert(pci.clone(), snapshot);

        let (actual_mem_mhz, actual_core_mhz) = io.read_actual_clocks_mhz(pci)?;
        tracing::info!(
            "kernel memory clock snapshot pci={} actual={} requested_lock={} applied_lock={}",
            pci,
            actual_mem_mhz,
            target_mhz,
            target_mhz
        );

        Ok(MemLockClockSnapshot {
            actual_mem_mhz,
            requested_lock_mhz: Some(target_mhz),
            applied_lock_mhz: Some(target_mhz),
            actual_core_mhz,
        })
    }

    /// Checks whether an external utility modified the owner-locked memory policy row.
    /// When drift is detected, immediately restores baseline bytes and clears the active lock.
    pub fn check_and_restore_on_drift(
        &mut self,
        io: &dyn MemPolicyIo,
        pci: &PciBusId,
    ) -> Result<bool, MemLockError> {
        let Some(snapshot) = self.active_snapshots.get(pci).cloned() else {
            return Ok(false);
        };
        let current = io.read_policy_bytes(pci)?;
        if !detect_external_drift(&snapshot, &current) {
            return Ok(false);
        }

        io.write_policy_bytes(pci, &snapshot.baseline_bytes)?;
        self.active_snapshots.remove(pci);
        tracing::warn!(
            "native memory policy row changed outside this owner ({}); previous native memory state restored",
            pci
        );
        Ok(true)
    }

    /// Restores pre-mining baseline memory policy bytes for `pci`.
    pub fn rollback_device(
        &mut self,
        io: &dyn MemPolicyIo,
        pci: &PciBusId,
    ) -> Result<(), MemLockError> {
        if let Some(snapshot) = self.active_snapshots.remove(pci) {
            io.write_policy_bytes(pci, &snapshot.baseline_bytes)?;
        }
        Ok(())
    }

    /// Restores all owner-locked GPUs back to baseline.
    pub fn rollback_all(&mut self, io: &dyn MemPolicyIo) -> Vec<Result<(), MemLockError>> {
        let keys: Vec<PciBusId> = self.active_snapshots.keys().cloned().collect();
        keys.into_iter()
            .map(|pci| self.rollback_device(io, &pci))
            .collect()
    }
}

impl Default for NvmlMemLockManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct MockPolicyIo {
        bytes: Mutex<Vec<u8>>,
        clocks: (u32, u32),
    }

    impl MemPolicyIo for MockPolicyIo {
        fn read_policy_bytes(&self, _pci: &PciBusId) -> Result<Vec<u8>, MemLockError> {
            Ok(self.bytes.lock().unwrap().clone())
        }
        fn write_policy_bytes(&self, _pci: &PciBusId, bytes: &[u8]) -> Result<(), MemLockError> {
            *self.bytes.lock().unwrap() = bytes.to_vec();
            Ok(())
        }
        fn read_actual_clocks_mhz(&self, _pci: &PciBusId) -> Result<(u32, u32), MemLockError> {
            Ok(self.clocks)
        }
    }

    #[test]
    fn three_layout_405_and_810_discovery_retention_drift_and_rollback() {
        let pci = PciBusId::parse("01:00.0").unwrap();

        // Layout 1: P8/P0 Fixed 405 MHz
        let l1 = Layout1P8P0Table {
            p8_mem_ref_khz: MEMLOCK_405_KHZ,
            p0_floor_triple_khz: [MEMLOCK_405_KHZ, 5_001_000, 10_501_000],
            active_lock_khz: 0,
        };
        let l1_orig = l1.to_bytes();
        let io1 = MockPolicyIo {
            bytes: Mutex::new(l1_orig.clone()),
            clocks: (405, 2280),
        };
        let mut mgr = NvmlMemLockManager::new();
        let snap1 = mgr.apply_mem_lock(&io1, &pci, 405).unwrap();
        assert!(snap1.is_low_memclock());
        assert_eq!(snap1.applied_lock_mhz, Some(405));
        assert!(!mgr.check_and_restore_on_drift(&io1, &pci).unwrap());

        // Simulate external utility tampering with the policy row -> auto-restores baseline!
        io1.bytes.lock().unwrap()[16] ^= 0xff;
        assert!(mgr.check_and_restore_on_drift(&io1, &pci).unwrap());
        assert_eq!(*io1.bytes.lock().unwrap(), l1_orig);

        // Layout 2: Legacy 810/Base Table
        let l2 = Layout2Legacy810Table {
            base_mem_khz: 5_001_000,
            entry_810_khz: MEMLOCK_810_KHZ,
            active_lock_khz: 0,
        };
        let l2_orig = l2.to_bytes();
        let io2 = MockPolicyIo {
            bytes: Mutex::new(l2_orig.clone()),
            clocks: (810, 2400),
        };
        let snap2 = mgr.apply_mem_lock(&io2, &pci, 810).unwrap();
        assert!(snap2.is_low_memclock());
        assert_eq!(snap2.applied_lock_mhz, Some(810));
        mgr.rollback_device(&io2, &pci).unwrap();
        assert_eq!(*io2.bytes.lock().unwrap(), l2_orig);

        // Layout 3: Compact Short Layout (reference100 + P5/P3 + echoed header)
        let l3 = Layout3CompactShortTable {
            reference100_khz: MEMLOCK_REF100_KHZ,
            p5_row_khz: MEMLOCK_405_KHZ,
            p3_row_khz: MEMLOCK_810_KHZ,
            policy_header_khz: 0,
            echoed_header_khz: 0,
        };
        let l3_orig = l3.to_bytes();
        let io3 = MockPolicyIo {
            bytes: Mutex::new(l3_orig.clone()),
            clocks: (405, 2100),
        };
        let snap3 = mgr.apply_mem_lock(&io3, &pci, 405).unwrap();
        assert_eq!(snap3.applied_lock_mhz, Some(405));
        mgr.rollback_all(&io3);
        assert_eq!(*io3.bytes.lock().unwrap(), l3_orig);
    }

    #[test]
    fn proc_maps_exec_bounds_verifier() {
        let sample_maps = "\
7f1234000000-7f1234010000 r--p 00000000 08:01 1234 /usr/lib/libnvidia-ml.so.565.57.01
7f1234010000-7f1234150000 r-xp 00010000 08:01 1234 /usr/lib/libnvidia-ml.so.565.57.01
7f1234150000-7f1234170000 rw-p 00150000 08:01 1234 /usr/lib/libnvidia-ml.so.565.57.01
7f9999000000-7f9999020000 r-xp 00000000 08:01 9999 /tmp/evil_hook.so
";
        let ranges = parse_proc_maps_exec_ranges(sample_maps, "/usr/lib/libnvidia-ml.so.565.57.01");
        assert_eq!(ranges, vec![(0x7f12_3401_0000, 0x7f12_3415_0000)]);

        let bounds = NvmlLibraryBounds {
            lib_path: "/usr/lib/libnvidia-ml.so.565.57.01".into(),
            exec_ranges: ranges,
        };
        assert!(verify_fn_in_library_bounds(0x7f12_3405_1234, &bounds).is_ok());
        assert!(matches!(
            verify_fn_in_library_bounds(0x7f99_9900_1234, &bounds),
            Err(MemLockError::FunctionOutsideLibrary { .. })
        ));
    }

    fn build_synthetic_pe_header(opt_magic: u16, size_of_image: u32) -> Vec<u8> {
        let mut buf = vec![0u8; 512];
        // DOS header: "MZ" + e_lfanew = 0x80
        buf[0..2].copy_from_slice(b"MZ");
        let e_lfanew: usize = 0x80;
        buf[60..64].copy_from_slice(&(e_lfanew as u32).to_le_bytes());
        // PE signature "PE\0\0"
        buf[e_lfanew..e_lfanew + 4].copy_from_slice(b"PE\0\0");
        // IMAGE_FILE_HEADER.SizeOfOptionalHeader at e_lfanew + 20
        buf[e_lfanew + 20..e_lfanew + 22].copy_from_slice(&240u16.to_le_bytes());
        // IMAGE_OPTIONAL_HEADER starts at e_lfanew + 24
        let opt = e_lfanew + 24;
        buf[opt..opt + 2].copy_from_slice(&opt_magic.to_le_bytes());
        buf[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
        buf
    }

    #[test]
    fn pe_header_size_of_image_and_bounds_verification() {
        // Valid PE32+ (64-bit) image
        let pe64 = build_synthetic_pe_header(0x020b, 0x0018_0000);
        assert_eq!(parse_pe_size_of_image(&pe64), Some(0x0018_0000));

        // Valid PE32 (32-bit) image
        let pe32 = build_synthetic_pe_header(0x010b, 0x0009_0000);
        assert_eq!(parse_pe_size_of_image(&pe32), Some(0x0009_0000));

        // Symbol inside nvml.dll image succeeds (case-insensitive DLL name match)
        let base = 0x7ff8_1000_0000usize;
        let bounds = verify_pe_symbol_bounds(
            base,
            &pe64,
            r"C:\Windows\System32\NVML.DLL".into(),
            "nvml",
            base + 0x0004_2100,
        )
        .unwrap();
        assert_eq!(bounds.exec_ranges, vec![(base, base + 0x0018_0000)]);

        // Symbol outside SizeOfImage is rejected
        assert!(matches!(
            verify_pe_symbol_bounds(
                base,
                &pe64,
                r"C:\Windows\System32\nvml.dll".into(),
                "nvml",
                base + 0x0020_0000,
            ),
            Err(MemLockError::FunctionOutsideLibrary { .. })
        ));

        // Wrong DLL name is rejected even if address is in range
        assert!(matches!(
            verify_pe_symbol_bounds(
                base,
                &pe64,
                r"C:\Temp\evil_hook.dll".into(),
                "nvml",
                base + 0x0004_2100,
            ),
            Err(MemLockError::FunctionOutsideLibrary { .. })
        ));

        // Malformed headers are rejected
        let mut bad_dos = pe64.clone();
        bad_dos[0] = b'X';
        assert_eq!(parse_pe_size_of_image(&bad_dos), None);

        let mut bad_pe = pe64.clone();
        bad_pe[0x80] = b'X';
        assert_eq!(parse_pe_size_of_image(&bad_pe), None);

        let zero_img = build_synthetic_pe_header(0x020b, 0);
        assert_eq!(parse_pe_size_of_image(&zero_img), None);

        assert_eq!(parse_pe_size_of_image(&pe64[..32]), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_405mhz_policy_downgrades_or_blocks_810_without_force() {
        struct MockIo(Vec<u8>);
        impl MemPolicyIo for MockIo {
            fn read_policy_bytes(&self, _pci: &PciBusId) -> Result<Vec<u8>, MemLockError> {
                Ok(self.0.clone())
            }
            fn write_policy_bytes(&self, _pci: &PciBusId, _bytes: &[u8]) -> Result<(), MemLockError> {
                Ok(())
            }
            fn read_actual_clocks_mhz(&self, _pci: &PciBusId) -> Result<(u32, u32), MemLockError> {
                Ok((405, 2550))
            }
        }

        let pci = PciBusId::parse("0000:01:00.0").unwrap();
        // Layout 2 only supports 810 -> strict & policy both block 810 unless force_mclock_810.
        let mut l2 = vec![0u8; 12];
        l2[0..4].copy_from_slice(&MEMLOCK_810_KHZ.to_le_bytes());
        l2[4..8].copy_from_slice(&MEMLOCK_810_KHZ.to_le_bytes());
        l2[8..12].copy_from_slice(&0u32.to_le_bytes());
        let io2 = MockIo(l2);
        let mut mgr = NvmlMemLockManager::new();
        assert_eq!(
            mgr.apply_mem_lock_with_policy(&io2, &pci, 810, false),
            Err(MemLockError::Linux810BlockedWithoutForce)
        );
    }
}
