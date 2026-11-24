//! Unencrypted SHA-256-verified `.prlkb` (`PRLKB-BUNDLE-V1` / `PRLKBIX1`) kernel bundle
//! builder and strict integrity verifier (Doc 03 §3.1).

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::device::Vendor;
use crate::error::HalError;

/// 16-byte `.prlkb` header magic (`PRLKB-BUNDLE-V1\0`).
pub const PRLKB_HEADER_MAGIC: &[u8; 16] = b"PRLKB-BUNDLE-V1\0";
/// 8-byte `.prlkb` footer magic (`PRLKBIX1`).
pub const PRLKB_FOOTER_MAGIC: &[u8; 8] = b"PRLKBIX1";
/// Fixed `.prlkb` binary header size (64 bytes).
pub const PRLKB_HEADER_SIZE: usize = 64;
/// Fixed `.prlkb` binary footer size (32 B SHA-256 + 8 B offset echo + 8 B magic = 48 bytes).
pub const PRLKB_FOOTER_SIZE: usize = 48;
/// Required payload alignment boundary (64 bytes).
pub const PRLKB_PAYLOAD_ALIGN: usize = 64;
/// Maximum allowed canonical JSON manifest size (65,536 bytes).
pub const PRLKB_MAX_MANIFEST_LEN: usize = 65_536;
/// Maximum allowed entries in a single `.prlkb` bundle.
pub const PRLKB_MAX_ENTRIES: usize = 256;
/// Current `.prlkb` container format version.
pub const PRLKB_FORMAT_VERSION: u32 = 1;
/// Current kernel ABI version (`PRL_KERNEL_ABI_V1`).
pub const PRLKB_KERNEL_ABI_V1: u32 = 1;

/// `host_os_abi` values in the `.prlkb` header.
pub const HOST_OS_ABI_PORTABLE: u32 = 0;
pub const HOST_OS_ABI_ELF64: u32 = 1;
pub const HOST_OS_ABI_PE32PLUS: u32 = 2;

/// ELF `e_machine` value for NVIDIA CUDA (`EM_CUDA`).
pub const ELF_MACHINE_CUDA: u16 = 190;
/// ELF `e_machine` value for AMD AMDGPU (`EM_AMDGPU`).
pub const ELF_MACHINE_AMDGPU: u16 = 224;

/// Payload encoding format inside a `.prlkb` bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleFormat {
    CubinElf,
    HsacoElf,
    PtxText,
}

/// Functional role of a kernel module inside a `.prlkb` bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleRole {
    Jobprep,
    #[serde(rename = "noisygemm")]
    NoisyGemm,
    Challenge,
    VramCheck,
    ClockProbe,
}

/// Single artifact metadata entry in the canonical `.prlkb` JSON manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleEntry {
    pub artifact_id: String,
    pub vendor: Vendor,
    pub arch: String,
    pub role: BundleRole,
    pub profile: String,
    pub format: BundleFormat,
    #[serde(default)]
    pub elf_machine: u16,
    pub min_driver: String,
    pub offset: u64,
    pub length: u64,
    pub sha256: String,
    pub symbols: Vec<String>,
}

impl BundleEntry {
    /// Selects the primary NoisyGEMM slice entry-point symbol advertised in this artifact.
    ///
    /// Skips graph conditional control helpers (`prl_gemm_cond_control`) and non-dense auxiliary
    /// entry points (`prl_gemm_sm75_compact_tile`, `prl_gemm_sm90_tma_tile`,
    /// `prl_gemm_sm100_tma_tile`) and falls back to the first listed symbol or caller-supplied
    /// default.
    pub fn primary_gemm_symbol(&self, fallback: &str) -> String {
        self.symbols
            .iter()
            .find(|s| {
                s.starts_with("prl_gemm_")
                    && !matches!(
                        s.as_str(),
                        "prl_gemm_cond_control"
                            | "prl_gemm_sm75_compact_tile"
                            | "prl_gemm_sm90_tma_tile"
                            | "prl_gemm_sm100_tma_tile"
                    )
            })
            .or_else(|| self.symbols.first())
            .cloned()
            .unwrap_or_else(|| fallback.to_string())
    }
}

/// Canonical JSON manifest stored between the payload region and the 48-byte footer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleManifest {
    pub schema_version: u32,
    pub build_id: String,
    pub kernel_abi: u32,
    pub entries: Vec<BundleEntry>,
}

/// Decoded 64-byte `.prlkb` binary header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleHeader {
    pub format_version: u32,
    pub kernel_abi_version: u32,
    pub host_os_abi: u32,
    pub entry_count: u32,
    pub payload_region_len: u64,
    pub manifest_offset: u64,
    pub manifest_len: u32,
    pub flags: u32,
}

/// Input descriptor for `build_bundle`.
#[derive(Debug, Clone)]
pub struct BundleBuildInput {
    pub artifact_id: String,
    pub vendor: Vendor,
    pub arch: String,
    pub role: BundleRole,
    pub profile: String,
    pub format: BundleFormat,
    pub min_driver: String,
    pub symbols: Vec<String>,
    pub payload: Vec<u8>,
}

/// Fully verified `.prlkb` bundle owning its contiguous container bytes.
#[derive(Debug, Clone)]
pub struct VerifiedBundle {
    header: BundleHeader,
    manifest: BundleManifest,
    bytes: Vec<u8>,
}

impl VerifiedBundle {
    /// Parses and strictly verifies a `.prlkb` bundle from raw bytes, enforcing all 5
    /// integrity rules from Doc 03 §3.1.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HalError> {
        let min_len = PRLKB_HEADER_SIZE + PRLKB_FOOTER_SIZE;
        if bytes.len() < min_len {
            return Err(HalError::BundleCorrupt(format!(
                "bundle too small: {} bytes (minimum {})",
                bytes.len(),
                min_len
            )));
        }

        // Rule 1: Header & footer framing
        if &bytes[0..16] != PRLKB_HEADER_MAGIC {
            return Err(HalError::BundleCorrupt(
                "invalid header magic (expected PRLKB-BUNDLE-V1\\0)".to_string(),
            ));
        }

        let format_version = read_u32_le(bytes, 0x10);
        let kernel_abi_version = read_u32_le(bytes, 0x14);
        let host_os_abi = read_u32_le(bytes, 0x18);
        let entry_count = read_u32_le(bytes, 0x1c);
        let payload_region_len = read_u64_le(bytes, 0x20);
        let manifest_offset = read_u64_le(bytes, 0x28);
        let manifest_len = read_u32_le(bytes, 0x30);
        let flags = read_u32_le(bytes, 0x34);
        let reserved = read_u64_le(bytes, 0x38);

        if format_version != PRLKB_FORMAT_VERSION {
            return Err(HalError::BundleCorrupt(format!(
                "unsupported format_version {format_version} (expected {PRLKB_FORMAT_VERSION})"
            )));
        }
        if kernel_abi_version != PRLKB_KERNEL_ABI_V1 {
            return Err(HalError::BundleCorrupt(format!(
                "unsupported kernel_abi_version {kernel_abi_version} (expected {PRLKB_KERNEL_ABI_V1})"
            )));
        }
        if reserved != 0 {
            return Err(HalError::BundleCorrupt(format!(
                "non-zero reserved header field: 0x{reserved:016x}"
            )));
        }
        if entry_count == 0 || (entry_count as usize) > PRLKB_MAX_ENTRIES {
            return Err(HalError::BundleCorrupt(format!(
                "entry_count {entry_count} out of range 1..={PRLKB_MAX_ENTRIES}"
            )));
        }
        if payload_region_len % (PRLKB_PAYLOAD_ALIGN as u64) != 0 {
            return Err(HalError::BundleCorrupt(format!(
                "payload_region_len {payload_region_len} is not 64-byte aligned"
            )));
        }
        let expected_manifest_offset = (PRLKB_HEADER_SIZE as u64)
            .checked_add(payload_region_len)
            .ok_or_else(|| HalError::BundleCorrupt("manifest_offset overflow".to_string()))?;
        if manifest_offset != expected_manifest_offset {
            return Err(HalError::BundleCorrupt(format!(
                "manifest_offset {manifest_offset} != 64 + payload_region_len ({expected_manifest_offset})"
            )));
        }
        if manifest_len == 0 || (manifest_len as usize) > PRLKB_MAX_MANIFEST_LEN {
            return Err(HalError::BundleCorrupt(format!(
                "manifest_len {manifest_len} out of range 1..={PRLKB_MAX_MANIFEST_LEN}"
            )));
        }

        let expected_total_len = manifest_offset
            .checked_add(manifest_len as u64)
            .and_then(|v| v.checked_add(PRLKB_FOOTER_SIZE as u64))
            .ok_or_else(|| HalError::BundleCorrupt("total length overflow".to_string()))?;
        if bytes.len() as u64 != expected_total_len {
            return Err(HalError::BundleCorrupt(format!(
                "exact file length mismatch: got {} bytes, expected {}",
                bytes.len(),
                expected_total_len
            )));
        }

        let manifest_start = manifest_offset as usize;
        let manifest_end = manifest_start + (manifest_len as usize);
        let footer = &bytes[manifest_end..];
        let footer_sha = &footer[0..32];
        let manifest_offset_echo = read_u64_le(footer, 32);
        let footer_magic = &footer[40..48];

        if footer_magic != PRLKB_FOOTER_MAGIC {
            return Err(HalError::BundleCorrupt(
                "invalid footer magic (expected PRLKBIX1)".to_string(),
            ));
        }
        if manifest_offset_echo != manifest_offset {
            return Err(HalError::BundleCorrupt(format!(
                "footer manifest_offset_echo {manifest_offset_echo} != header manifest_offset {manifest_offset}"
            )));
        }

        // Rule 4b: Host OS ABI check
        validate_host_os_abi(host_os_abi)?;

        // Rule 2: Manifest SHA-256 verification
        let manifest_bytes = &bytes[manifest_start..manifest_end];
        let actual_manifest_sha = Sha256::digest(manifest_bytes);
        if actual_manifest_sha.as_slice() != footer_sha {
            return Err(HalError::BundleTampered(
                "manifest SHA-256 digest mismatch".to_string(),
            ));
        }

        let manifest: BundleManifest = serde_json::from_slice(manifest_bytes).map_err(|e| {
            HalError::BundleCorrupt(format!("failed to parse JSON manifest: {e}"))
        })?;
        if manifest.schema_version != PRLKB_FORMAT_VERSION {
            return Err(HalError::BundleCorrupt(format!(
                "manifest schema_version {} != {PRLKB_FORMAT_VERSION}",
                manifest.schema_version
            )));
        }
        if manifest.kernel_abi != PRLKB_KERNEL_ABI_V1 {
            return Err(HalError::BundleCorrupt(format!(
                "manifest kernel_abi {} != {PRLKB_KERNEL_ABI_V1}",
                manifest.kernel_abi
            )));
        }
        if manifest.entries.len() != entry_count as usize {
            return Err(HalError::BundleCorrupt(format!(
                "manifest entries.len() {} != header entry_count {entry_count}",
                manifest.entries.len()
            )));
        }

        // Rule 3, 4, 5: Ordering, contiguity, zero-padding, code-object magic, and payload SHA-256
        let mut expected_offset = PRLKB_HEADER_SIZE as u64;
        let mut prev_id: Option<&str> = None;

        for entry in &manifest.entries {
            if entry.artifact_id.is_empty() {
                return Err(HalError::BundleCorrupt(
                    "empty artifact_id in manifest".to_string(),
                ));
            }
            if let Some(prev) = prev_id {
                if prev >= entry.artifact_id.as_str() {
                    return Err(HalError::BundleCorrupt(format!(
                        "manifest artifact_ids not strictly sorted/unique: '{prev}' >= '{}'",
                        entry.artifact_id
                    )));
                }
            }
            prev_id = Some(&entry.artifact_id);

            if entry.offset != expected_offset {
                return Err(HalError::BundleCorrupt(format!(
                    "entry '{}' offset {} != expected 64B-aligned offset {}",
                    entry.artifact_id, entry.offset, expected_offset
                )));
            }
            if entry.length == 0 {
                return Err(HalError::BundleCorrupt(format!(
                    "entry '{}' has zero length",
                    entry.artifact_id
                )));
            }

            let start = entry.offset as usize;
            let end = entry
                .offset
                .checked_add(entry.length)
                .ok_or_else(|| HalError::BundleCorrupt("entry end overflow".to_string()))?;
            let padded_end = align_up_u64(end, PRLKB_PAYLOAD_ALIGN as u64)?;
            if padded_end > manifest_offset {
                return Err(HalError::BundleCorrupt(format!(
                    "entry '{}' extends past payload region ({padded_end} > {manifest_offset})",
                    entry.artifact_id
                )));
            }

            // Verify all inter-entry alignment padding bytes are strictly 0x00.
            let pad_slice = &bytes[(end as usize)..(padded_end as usize)];
            if let Some(pos) = pad_slice.iter().position(|&b| b != 0) {
                return Err(HalError::BundleCorrupt(format!(
                    "non-zero padding byte 0x{:02x} after entry '{}' at offset {}",
                    pad_slice[pos],
                    entry.artifact_id,
                    (end as usize) + pos
                )));
            }

            let payload = &bytes[start..(end as usize)];
            validate_code_object(entry.format, entry.elf_machine, payload, &entry.artifact_id)?;
            verify_payload_sha256(payload, &entry.sha256, &entry.artifact_id)?;

            expected_offset = padded_end;
        }

        if expected_offset != manifest_offset {
            return Err(HalError::BundleCorrupt(format!(
                "trailing unauthenticated bytes in payload region ({expected_offset} != {manifest_offset})"
            )));
        }

        let header = BundleHeader {
            format_version,
            kernel_abi_version,
            host_os_abi,
            entry_count,
            payload_region_len,
            manifest_offset,
            manifest_len,
            flags,
        };

        Ok(Self {
            header,
            manifest,
            bytes: bytes.to_vec(),
        })
    }

    /// Reads and verifies a `.prlkb` bundle from disk.
    pub fn from_file(path: &Path) -> Result<Self, HalError> {
        let data = fs::read(path)?;
        Self::from_bytes(&data)
    }

    /// Returns the decoded binary header.
    pub const fn header(&self) -> &BundleHeader {
        &self.header
    }

    /// Returns the verified canonical manifest.
    pub const fn manifest(&self) -> &BundleManifest {
        &self.manifest
    }

    /// Returns all entries in strictly sorted `artifact_id` order.
    pub fn entries(&self) -> &[BundleEntry] {
        &self.manifest.entries
    }

    /// Finds an entry by exact `artifact_id` and returns `(entry, verified_payload_slice)`.
    pub fn find_by_id(&self, artifact_id: &str) -> Option<(&BundleEntry, &[u8])> {
        let idx = self
            .manifest
            .entries
            .binary_search_by(|e| e.artifact_id.as_str().cmp(artifact_id))
            .ok()?;
        let entry = &self.manifest.entries[idx];
        let payload = self.slice_unchecked(entry);
        Some((entry, payload))
    }

    /// Finds the first entry matching `(vendor, arch, role, profile)`.
    pub fn find(
        &self,
        vendor: Vendor,
        arch: &str,
        role: BundleRole,
        profile: &str,
    ) -> Option<(&BundleEntry, &[u8])> {
        let entry = self.manifest.entries.iter().find(|e| {
            e.vendor == vendor && e.arch == arch && e.role == role && e.profile == profile
        })?;
        Some((entry, self.slice_unchecked(entry)))
    }

    /// Returns the payload slice for `entry`, re-verifying its SHA-256 digest before returning
    /// it to a GPU driver API (`cuModuleLoadDataEx` / `hipModuleLoadData`).
    pub fn payload_for(&self, entry: &BundleEntry) -> Result<&[u8], HalError> {
        let start = entry.offset as usize;
        let end = start
            .checked_add(entry.length as usize)
            .ok_or_else(|| HalError::BundleCorrupt("entry slice overflow".to_string()))?;
        if end > self.header.manifest_offset as usize {
            return Err(HalError::BundleCorrupt(format!(
                "entry '{}' slice out of payload bounds",
                entry.artifact_id
            )));
        }
        let payload = &self.bytes[start..end];
        verify_payload_sha256(payload, &entry.sha256, &entry.artifact_id)?;
        Ok(payload)
    }

    fn slice_unchecked(&self, entry: &BundleEntry) -> &[u8] {
        let start = entry.offset as usize;
        let end = start + (entry.length as usize);
        &self.bytes[start..end]
    }
}

/// Builds a canonical, deterministic `.prlkb` (`PRLKB-BUNDLE-V1` / `PRLKBIX1`) container.
///
/// Entries are sorted by `artifact_id` (rejecting duplicates), validated for code-object magic,
/// 64-byte aligned with `0x00` padding, and sealed with SHA-256 digests.
pub fn build_bundle(
    build_id: impl Into<String>,
    host_os_abi: u32,
    flags: u32,
    inputs: &[BundleBuildInput],
) -> Result<Vec<u8>, HalError> {
    if inputs.is_empty() || inputs.len() > PRLKB_MAX_ENTRIES {
        return Err(HalError::InvalidArg(format!(
            "bundle input count {} must be in 1..={PRLKB_MAX_ENTRIES}",
            inputs.len()
        )));
    }

    let mut sorted: Vec<&BundleBuildInput> = inputs.iter().collect();
    sorted.sort_by(|a, b| a.artifact_id.cmp(&b.artifact_id));

    for window in sorted.windows(2) {
        if window[0].artifact_id == window[1].artifact_id {
            return Err(HalError::InvalidArg(format!(
                "duplicate artifact_id '{}'",
                window[0].artifact_id
            )));
        }
    }

    let mut payload_region = Vec::new();
    let mut entries = Vec::with_capacity(sorted.len());
    let mut has_ptx = false;

    for input in sorted {
        if input.artifact_id.is_empty() {
            return Err(HalError::InvalidArg("empty artifact_id".to_string()));
        }
        if input.payload.is_empty() {
            return Err(HalError::InvalidArg(format!(
                "empty payload for '{}'",
                input.artifact_id
            )));
        }

        let elf_machine = match input.format {
            BundleFormat::CubinElf => ELF_MACHINE_CUDA,
            BundleFormat::HsacoElf => ELF_MACHINE_AMDGPU,
            BundleFormat::PtxText => {
                has_ptx = true;
                0
            }
        };
        validate_code_object(input.format, elf_machine, &input.payload, &input.artifact_id)?;

        let offset = (PRLKB_HEADER_SIZE + payload_region.len()) as u64;
        let length = input.payload.len() as u64;
        let sha256 = hex::encode(Sha256::digest(&input.payload));

        payload_region.extend_from_slice(&input.payload);
        let rem = payload_region.len() % PRLKB_PAYLOAD_ALIGN;
        if rem != 0 {
            payload_region.resize(payload_region.len() + (PRLKB_PAYLOAD_ALIGN - rem), 0u8);
        }

        entries.push(BundleEntry {
            artifact_id: input.artifact_id.clone(),
            vendor: input.vendor,
            arch: input.arch.clone(),
            role: input.role,
            profile: input.profile.clone(),
            format: input.format,
            elf_machine,
            min_driver: input.min_driver.clone(),
            offset,
            length,
            sha256,
            symbols: input.symbols.clone(),
        });
    }

    let manifest = BundleManifest {
        schema_version: PRLKB_FORMAT_VERSION,
        build_id: build_id.into(),
        kernel_abi: PRLKB_KERNEL_ABI_V1,
        entries,
    };

    let manifest_bytes = serde_json::to_vec(&manifest).map_err(|e| {
        HalError::Internal(format!("failed to serialize canonical manifest JSON: {e}"))
    })?;
    if manifest_bytes.len() > PRLKB_MAX_MANIFEST_LEN {
        return Err(HalError::BundleCorrupt(format!(
            "manifest length {} exceeds {PRLKB_MAX_MANIFEST_LEN} bytes",
            manifest_bytes.len()
        )));
    }

    let payload_region_len = payload_region.len() as u64;
    let manifest_offset = (PRLKB_HEADER_SIZE as u64) + payload_region_len;
    let manifest_len = manifest_bytes.len() as u32;
    let manifest_sha256 = Sha256::digest(&manifest_bytes);
    let final_flags = if has_ptx { flags | 0x1 } else { flags };

    let total_size =
        PRLKB_HEADER_SIZE + payload_region.len() + manifest_bytes.len() + PRLKB_FOOTER_SIZE;
    let mut out = Vec::with_capacity(total_size);

    // 64-byte header
    out.extend_from_slice(PRLKB_HEADER_MAGIC);
    out.extend_from_slice(&PRLKB_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&PRLKB_KERNEL_ABI_V1.to_le_bytes());
    out.extend_from_slice(&host_os_abi.to_le_bytes());
    out.extend_from_slice(&(manifest.entries.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload_region_len.to_le_bytes());
    out.extend_from_slice(&manifest_offset.to_le_bytes());
    out.extend_from_slice(&manifest_len.to_le_bytes());
    out.extend_from_slice(&final_flags.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // reserved == 0
    debug_assert_eq!(out.len(), PRLKB_HEADER_SIZE);

    // Contiguous 64B-aligned zero-padded payloads
    out.extend_from_slice(&payload_region);

    // Canonical compact JSON manifest
    out.extend_from_slice(&manifest_bytes);

    // 48-byte footer
    out.extend_from_slice(manifest_sha256.as_slice());
    out.extend_from_slice(&manifest_offset.to_le_bytes());
    out.extend_from_slice(PRLKB_FOOTER_MAGIC);
    debug_assert_eq!(out.len(), total_size);

    Ok(out)
}

fn read_u32_le(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(buf[offset..offset + 4].try_into().expect("4 bytes"))
}

fn read_u64_le(buf: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(buf[offset..offset + 8].try_into().expect("8 bytes"))
}

fn align_up_u64(val: u64, align: u64) -> Result<u64, HalError> {
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or_else(|| HalError::BundleCorrupt("alignment overflow".to_string()))
    }
}

fn validate_host_os_abi(host_os_abi: u32) -> Result<(), HalError> {
    if host_os_abi == HOST_OS_ABI_PORTABLE {
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    let expected = HOST_OS_ABI_ELF64;
    #[cfg(target_os = "windows")]
    let expected = HOST_OS_ABI_PE32PLUS;
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let expected = HOST_OS_ABI_PORTABLE;

    if host_os_abi == expected {
        Ok(())
    } else {
        Err(HalError::BundleCorrupt(format!(
            "host_os_abi {host_os_abi} does not match current OS ABI ({expected})"
        )))
    }
}

fn validate_code_object(
    format: BundleFormat,
    declared_machine: u16,
    payload: &[u8],
    artifact_id: &str,
) -> Result<(), HalError> {
    match format {
        BundleFormat::CubinElf => {
            validate_elf64_le(payload, ELF_MACHINE_CUDA, declared_machine, artifact_id)
        }
        BundleFormat::HsacoElf => {
            validate_elf64_le(payload, ELF_MACHINE_AMDGPU, declared_machine, artifact_id)
        }
        BundleFormat::PtxText => {
            if payload.last() != Some(&0) {
                return Err(HalError::BundleCorrupt(format!(
                    "PTX entry '{artifact_id}' must be NUL-terminated"
                )));
            }
            if payload[..payload.len() - 1].contains(&0) {
                return Err(HalError::BundleCorrupt(format!(
                    "PTX entry '{artifact_id}' contains interior NUL byte"
                )));
            }
            let text = std::str::from_utf8(&payload[..payload.len() - 1]).map_err(|e| {
                HalError::BundleCorrupt(format!("PTX entry '{artifact_id}' invalid UTF-8: {e}"))
            })?;
            if !text.starts_with(".version ") {
                return Err(HalError::BundleCorrupt(format!(
                    "PTX entry '{artifact_id}' must start with '.version '"
                )));
            }
            Ok(())
        }
    }
}

fn validate_elf64_le(
    payload: &[u8],
    expected_machine: u16,
    declared_machine: u16,
    artifact_id: &str,
) -> Result<(), HalError> {
    if payload.len() < 20 {
        return Err(HalError::BundleCorrupt(format!(
            "ELF entry '{artifact_id}' truncated ({} bytes)",
            payload.len()
        )));
    }
    if &payload[0..4] != b"\x7fELF" {
        return Err(HalError::BundleCorrupt(format!(
            "ELF entry '{artifact_id}' missing \\x7fELF magic"
        )));
    }
    // EI_CLASS == 2 (ELFCLASS64), EI_DATA == 1 (ELFDATA2LSB)
    if payload[4] != 2 || payload[5] != 1 {
        return Err(HalError::BundleCorrupt(format!(
            "ELF entry '{artifact_id}' must be ELF64 little-endian (class={}, data={})",
            payload[4], payload[5]
        )));
    }
    let e_machine = u16::from_le_bytes([payload[18], payload[19]]);
    if e_machine != expected_machine || declared_machine != expected_machine {
        return Err(HalError::BundleCorrupt(format!(
            "ELF entry '{artifact_id}' e_machine={e_machine} (declared={declared_machine}) != expected {expected_machine}"
        )));
    }
    Ok(())
}

fn verify_payload_sha256(
    payload: &[u8],
    expected_hex: &str,
    artifact_id: &str,
) -> Result<(), HalError> {
    let actual = hex::encode(Sha256::digest(payload));
    if actual != expected_hex {
        return Err(HalError::BundleTampered(format!(
            "payload SHA-256 mismatch for '{artifact_id}': expected {expected_hex}, got {actual}"
        )));
    }
    Ok(())
}

/// Helper for constructing a minimal valid ELF64 LE header for tests.
#[cfg(test)]
pub(crate) fn make_synthetic_elf(e_machine: u16, extra_len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; 64 + extra_len];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[18..20].copy_from_slice(&e_machine.to_le_bytes());
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_inputs() -> Vec<BundleBuildInput> {
        vec![
            BundleBuildInput {
                artifact_id: "nvidia-sm89-gemm-mem405-v1".into(),
                vendor: Vendor::Nvidia,
                arch: "sm_89".into(),
                role: BundleRole::NoisyGemm,
                profile: "mem405".into(),
                format: BundleFormat::CubinElf,
                min_driver: "550.54".into(),
                symbols: vec!["prl_gemm_sm89_mem405_tile".into()],
                payload: make_synthetic_elf(ELF_MACHINE_CUDA, 17),
            },
            BundleBuildInput {
                artifact_id: "amd-gfx1031-gemm-dot4-v1".into(),
                vendor: Vendor::Amd,
                arch: "gfx1031".into(),
                role: BundleRole::NoisyGemm,
                profile: "standard".into(),
                format: BundleFormat::HsacoElf,
                min_driver: "6.2".into(),
                symbols: vec!["prl_gemm_rdna2_dot4_slice".into()],
                payload: make_synthetic_elf(ELF_MACHINE_AMDGPU, 33),
            },
            BundleBuildInput {
                artifact_id: "nvidia-compute80-gemm-ptx-v1".into(),
                vendor: Vendor::Nvidia,
                arch: "compute_80".into(),
                role: BundleRole::NoisyGemm,
                profile: "ptx_fallback".into(),
                format: BundleFormat::PtxText,
                min_driver: "525.60".into(),
                symbols: vec!["prl_gemm_ptx_slice".into()],
                payload: b".version 8.0\n.target sm_80\n\0".to_vec(),
            },
        ]
    }

    #[test]
    fn build_and_verify_round_trip() {
        let bytes = build_bundle("test-build-1", HOST_OS_ABI_PORTABLE, 0x2, &sample_inputs())
            .expect("build_bundle");
        let verified = VerifiedBundle::from_bytes(&bytes).expect("verify");
        assert_eq!(verified.entries().len(), 3);
        // Sorted lexicographically
        assert_eq!(verified.entries()[0].artifact_id, "amd-gfx1031-gemm-dot4-v1");
        assert_eq!(
            verified.entries()[1].artifact_id,
            "nvidia-compute80-gemm-ptx-v1"
        );
        assert_eq!(
            verified.entries()[2].artifact_id,
            "nvidia-sm89-gemm-mem405-v1"
        );
        // has_ptx bit0 automatically set
        assert_eq!(verified.header().flags & 0x1, 0x1);

        let (entry, payload) = verified
            .find(Vendor::Amd, "gfx1031", BundleRole::NoisyGemm, "standard")
            .expect("find amd");
        assert_eq!(entry.elf_machine, ELF_MACHINE_AMDGPU);
        assert_eq!(verified.payload_for(entry).unwrap(), payload);
    }

    #[test]
    fn rejects_non_zero_padding_byte() {
        let mut bytes = build_bundle("test-pad", HOST_OS_ABI_PORTABLE, 0, &sample_inputs())
            .expect("build_bundle");
        let verified = VerifiedBundle::from_bytes(&bytes).unwrap();
        let e0 = &verified.entries()[0];
        let pad_offset = (e0.offset + e0.length) as usize;
        bytes[pad_offset] = 0x42;
        assert!(matches!(
            VerifiedBundle::from_bytes(&bytes),
            Err(HalError::BundleCorrupt(_))
        ));
    }

    #[test]
    fn rejects_payload_sha256_tamper() {
        let mut bytes = build_bundle("test-sha", HOST_OS_ABI_PORTABLE, 0, &sample_inputs())
            .expect("build_bundle");
        // Flip a byte inside the first payload (after ELF header)
        bytes[PRLKB_HEADER_SIZE + 40] ^= 0xff;
        assert!(matches!(
            VerifiedBundle::from_bytes(&bytes),
            Err(HalError::BundleTampered(_))
        ));
    }

    #[test]
    fn accepts_ptx_manifest_entry_omitting_elf_machine() {
        let ptx_payload = b".version 7.8\n.target sm_89\n.address_size 64\n\0";
        let payload_sha = hex::encode(Sha256::digest(ptx_payload));
        let manifest_json = serde_json::json!({
            "schema_version": PRLKB_FORMAT_VERSION,
            "build_id": "xtask-ptx-test",
            "kernel_abi": PRLKB_KERNEL_ABI_V1,
            "entries": [{
                "artifact_id": "nvidia-compute_89-gemm-ptx-v1",
                "vendor": "nvidia",
                "arch": "compute_89",
                "role": "noisygemm",
                "profile": "verified_ptx",
                "format": "ptx_text",
                "min_driver": "550.54",
                "offset": PRLKB_HEADER_SIZE as u64,
                "length": ptx_payload.len() as u64,
                "sha256": payload_sha,
                "symbols": ["prl_gemm_ptx_tile"],
            }]
        });
        let manifest_bytes = serde_json::to_vec(&manifest_json).expect("serialize manifest");

        let padded_payload_len = align_up_u64(ptx_payload.len() as u64, PRLKB_PAYLOAD_ALIGN as u64)
            .expect("align payload") as usize;
        let manifest_offset = (PRLKB_HEADER_SIZE + padded_payload_len) as u64;

        let mut container = Vec::with_capacity(
            PRLKB_HEADER_SIZE + padded_payload_len + manifest_bytes.len() + PRLKB_FOOTER_SIZE,
        );
        container.extend_from_slice(PRLKB_HEADER_MAGIC);
        container.extend_from_slice(&PRLKB_FORMAT_VERSION.to_le_bytes());
        container.extend_from_slice(&PRLKB_KERNEL_ABI_V1.to_le_bytes());
        container.extend_from_slice(&HOST_OS_ABI_PORTABLE.to_le_bytes());
        container.extend_from_slice(&1u32.to_le_bytes());
        container.extend_from_slice(&(padded_payload_len as u64).to_le_bytes());
        container.extend_from_slice(&manifest_offset.to_le_bytes());
        container.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
        container.extend_from_slice(&0x1u32.to_le_bytes());
        container.extend_from_slice(&0u64.to_le_bytes());

        container.extend_from_slice(ptx_payload);
        container.resize(PRLKB_HEADER_SIZE + padded_payload_len, 0u8);
        container.extend_from_slice(&manifest_bytes);

        let manifest_sha = Sha256::digest(&manifest_bytes);
        container.extend_from_slice(&manifest_sha);
        container.extend_from_slice(&manifest_offset.to_le_bytes());
        container.extend_from_slice(PRLKB_FOOTER_MAGIC);

        let verified = VerifiedBundle::from_bytes(&container).expect("ptx without elf_machine");
        assert_eq!(verified.entries().len(), 1);
        assert_eq!(verified.entries()[0].elf_machine, 0);
        assert_eq!(verified.entries()[0].format, BundleFormat::PtxText);

        let repo_cuda_bundle = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("target/prlkb/tominer-cuda.prlkb");
        if repo_cuda_bundle.is_file() {
            let repo_verified =
                VerifiedBundle::from_file(&repo_cuda_bundle).expect("verify target tominer-cuda.prlkb");
            assert!(!repo_verified.entries().is_empty());
        }
    }

    #[test]
    fn primary_gemm_symbol_excludes_auxiliary_turing_and_tma_symbols() {
        let make_entry = |symbols: Vec<&str>| BundleEntry {
            artifact_id: "nvidia-sm75-gemm-base-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "sm_75".into(),
            role: BundleRole::NoisyGemm,
            profile: "standard".into(),
            format: BundleFormat::CubinElf,
            elf_machine: ELF_MACHINE_CUDA,
            min_driver: "525.60".into(),
            offset: 64,
            length: 80,
            sha256: "00".repeat(32),
            symbols: symbols.into_iter().map(str::to_string).collect(),
        };

        // Alphabetical sorting places `prl_gemm_sm75_compact_tile` before `prl_gemm_sm75_tile`.
        let sm75 = make_entry(vec![
            "prl_gemm_cond_control",
            "prl_gemm_sm75_compact_tile",
            "prl_gemm_sm75_tile",
        ]);
        assert_eq!(
            sm75.primary_gemm_symbol("prl_gemm_ptx_tile"),
            "prl_gemm_sm75_tile"
        );

        let sm90 = make_entry(vec![
            "prl_gemm_cond_control",
            "prl_gemm_sm90_tma_tile",
            "prl_gemm_sm90_tile",
        ]);
        assert_eq!(
            sm90.primary_gemm_symbol("prl_gemm_ptx_tile"),
            "prl_gemm_sm90_tile"
        );

        let sm100 = make_entry(vec![
            "prl_gemm_cond_control",
            "prl_gemm_sm100_tma_tile",
            "prl_gemm_sm100_tile",
        ]);
        assert_eq!(
            sm100.primary_gemm_symbol("prl_gemm_ptx_tile"),
            "prl_gemm_sm100_tile"
        );
    }

    #[test]
    fn rejects_ptx_with_interior_nul_byte() {
        let bad_ptx = b".version 8.0\n\0.target sm_80\n\0".to_vec();
        let inputs = vec![BundleBuildInput {
            artifact_id: "nvidia-compute80-bad-ptx-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "compute_80".into(),
            role: BundleRole::NoisyGemm,
            profile: "verified_ptx".into(),
            format: BundleFormat::PtxText,
            min_driver: "525.60".into(),
            symbols: vec!["prl_gemm_ptx_tile".into()],
            payload: bad_ptx,
        }];
        let err = build_bundle("bad-ptx", HOST_OS_ABI_PORTABLE, 0, &inputs)
            .expect_err("interior NUL byte in PTX must be rejected");
        assert!(matches!(err, HalError::BundleCorrupt(_)));
    }
}
