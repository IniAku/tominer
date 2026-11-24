//! `.prlkb` (`PRLKB-BUNDLE-V1` / `PRLKBIX1`) container packager and verifier.
//!
//! Binary container layout:
//! - 64-byte header (`PRLKB-BUNDLE-V1\0`, format v1, kernel ABI v1)
//! - 64-byte aligned, zero-padded contiguous code-object payload region
//! - Compact canonical UTF-8 JSON manifest (`<= 65,536` bytes, entries sorted by `artifact_id`)
//! - 48-byte footer (`manifest_sha256` + `manifest_offset_echo` + `PRLKBIX1`)

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const PRLKB_MAGIC: &[u8; 16] = b"PRLKB-BUNDLE-V1\0";
pub const PRLKB_FOOTER_MAGIC: &[u8; 8] = b"PRLKBIX1";
pub const PRLKB_HEADER_LEN: usize = 64;
pub const PRLKB_FOOTER_LEN: usize = 48;
pub const PRLKB_FORMAT_VERSION: u32 = 1;
pub const PRLKB_KERNEL_ABI_V1: u32 = 1;
pub const PRLKB_MAX_ENTRIES: usize = 256;
pub const PRLKB_MAX_MANIFEST_LEN: usize = 65_536;
pub const PRLKB_ALIGN: usize = 64;

pub const FLAG_HAS_PTX: u32 = 1 << 0;
pub const FLAG_REPRODUCIBLE_BUILD: u32 = 1 << 1;

pub const ELF_MACHINE_CUDA: u16 = 190;
pub const ELF_MACHINE_AMDGPU: u16 = 224;

#[derive(Debug, Error)]
pub enum BundleError {
    #[error("bundle must contain between 1 and {PRLKB_MAX_ENTRIES} entries (got {0})")]
    InvalidEntryCount(usize),

    #[error("duplicate artifact_id '{0}'")]
    DuplicateArtifactId(String),

    #[error("invalid code object for '{artifact_id}': {detail}")]
    InvalidCodeObject { artifact_id: String, detail: String },

    #[error("manifest JSON exceeds {PRLKB_MAX_MANIFEST_LEN} bytes (got {0})")]
    ManifestTooLarge(usize),

    #[error("manifest JSON serialization/deserialization failed: {0}")]
    Json(#[from] serde_json::Error),

    #[error("bundle verification failed: {0}")]
    Verify(String),
}

/// Raw input code object before packing into a `.prlkb` bundle.
#[derive(Debug, Clone)]
pub struct BundleInput {
    pub artifact_id: String,
    pub vendor: String,
    pub arch: String,
    pub role: String,
    pub profile: String,
    pub format: String,
    pub elf_machine: Option<u16>,
    pub min_driver: String,
    pub symbols: Vec<String>,
    pub payload: Vec<u8>,
}

/// Canonical manifest JSON schema stored in the `.prlkb` container.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PrlkbManifest {
    pub schema_version: u32,
    pub build_id: String,
    pub kernel_abi: u32,
    pub entries: Vec<PrlkbEntry>,
}

/// Single entry inside `PrlkbManifest::entries`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PrlkbEntry {
    pub artifact_id: String,
    pub vendor: String,
    pub arch: String,
    pub role: String,
    pub profile: String,
    pub format: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elf_machine: Option<u16>,
    pub min_driver: String,
    pub offset: u64,
    pub length: u64,
    pub sha256: String,
    pub symbols: Vec<String>,
}

/// Decoded header metadata returned by `verify_prlkb`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedPrlkb {
    pub format_version: u32,
    pub kernel_abi_version: u32,
    pub host_os_abi: u32,
    pub flags: u32,
    pub payload_region_len: u64,
    pub manifest_offset: u64,
    pub manifest_len: u32,
    pub manifest: PrlkbManifest,
}

#[inline]
pub fn align_up_64(val: usize) -> usize {
    (val + (PRLKB_ALIGN - 1)) & !(PRLKB_ALIGN - 1)
}

/// Validates raw code-object magic and architecture fields prior to packing or loading.
pub fn validate_code_object(
    artifact_id: &str,
    format: &str,
    elf_machine: Option<u16>,
    payload: &[u8],
) -> Result<(), BundleError> {
    match format {
        "hsaco_elf" | "cubin_elf" => {
            let expected_machine = if format == "hsaco_elf" {
                ELF_MACHINE_AMDGPU
            } else {
                ELF_MACHINE_CUDA
            };
            if payload.len() < 64 {
                return Err(BundleError::InvalidCodeObject {
                    artifact_id: artifact_id.to_string(),
                    detail: format!("ELF payload too small ({} bytes)", payload.len()),
                });
            }
            if &payload[0..4] != b"\x7fELF" {
                return Err(BundleError::InvalidCodeObject {
                    artifact_id: artifact_id.to_string(),
                    detail: "missing \\x7fELF magic".to_string(),
                });
            }
            if payload[4] != 2 {
                return Err(BundleError::InvalidCodeObject {
                    artifact_id: artifact_id.to_string(),
                    detail: format!("expected ELFCLASS64 (2), got {}", payload[4]),
                });
            }
            if payload[5] != 1 {
                return Err(BundleError::InvalidCodeObject {
                    artifact_id: artifact_id.to_string(),
                    detail: format!("expected ELFDATA2LSB (1), got {}", payload[5]),
                });
            }
            let machine = u16::from_le_bytes([payload[18], payload[19]]);
            if machine != expected_machine {
                return Err(BundleError::InvalidCodeObject {
                    artifact_id: artifact_id.to_string(),
                    detail: format!(
                        "expected e_machine == {expected_machine}, got {machine}"
                    ),
                });
            }
            if let Some(m) = elf_machine {
                if m != expected_machine {
                    return Err(BundleError::InvalidCodeObject {
                        artifact_id: artifact_id.to_string(),
                        detail: format!(
                            "manifest elf_machine ({m}) != expected ({expected_machine})"
                        ),
                    });
                }
            }
            Ok(())
        }
        "ptx_text" => {
            if !payload.ends_with(&[0u8]) {
                return Err(BundleError::InvalidCodeObject {
                    artifact_id: artifact_id.to_string(),
                    detail: "PTX payload must be NUL-terminated".to_string(),
                });
            }
            let text = std::str::from_utf8(&payload[..payload.len() - 1]).map_err(|e| {
                BundleError::InvalidCodeObject {
                    artifact_id: artifact_id.to_string(),
                    detail: format!("PTX payload is not valid UTF-8: {e}"),
                }
            })?;
            if !text.starts_with(".version ") {
                return Err(BundleError::InvalidCodeObject {
                    artifact_id: artifact_id.to_string(),
                    detail: "PTX payload must start with '.version '".to_string(),
                });
            }
            Ok(())
        }
        other => Err(BundleError::InvalidCodeObject {
            artifact_id: artifact_id.to_string(),
            detail: format!("unsupported code-object format '{other}'"),
        }),
    }
}

/// Packs code objects into a canonical, reproducible `PRLKB-BUNDLE-V1` binary container.
pub fn build_prlkb(
    build_id: &str,
    mut inputs: Vec<BundleInput>,
    reproducible: bool,
) -> Result<Vec<u8>, BundleError> {
    if inputs.is_empty() || inputs.len() > PRLKB_MAX_ENTRIES {
        return Err(BundleError::InvalidEntryCount(inputs.len()));
    }

    inputs.sort_by(|a, b| a.artifact_id.cmp(&b.artifact_id));
    for pair in inputs.windows(2) {
        if pair[0].artifact_id == pair[1].artifact_id {
            return Err(BundleError::DuplicateArtifactId(pair[0].artifact_id.clone()));
        }
    }

    let mut flags: u32 = if reproducible {
        FLAG_REPRODUCIBLE_BUILD
    } else {
        0
    };

    let mut payload_region = Vec::new();
    let mut entries = Vec::with_capacity(inputs.len());

    for mut item in inputs {
        validate_code_object(&item.artifact_id, &item.format, item.elf_machine, &item.payload)?;
        if item.format == "ptx_text" {
            flags |= FLAG_HAS_PTX;
        }
        item.symbols.sort();
        item.symbols.dedup();

        let offset = (PRLKB_HEADER_LEN + payload_region.len()) as u64;
        let length = item.payload.len() as u64;
        let digest = Sha256::digest(&item.payload);
        let sha256_hex = hex::encode(digest);

        payload_region.extend_from_slice(&item.payload);
        let aligned = align_up_64(payload_region.len());
        payload_region.resize(aligned, 0u8);

        entries.push(PrlkbEntry {
            artifact_id: item.artifact_id,
            vendor: item.vendor,
            arch: item.arch,
            role: item.role,
            profile: item.profile,
            format: item.format,
            elf_machine: item.elf_machine,
            min_driver: item.min_driver,
            offset,
            length,
            sha256: sha256_hex,
            symbols: item.symbols,
        });
    }

    let manifest = PrlkbManifest {
        schema_version: 1,
        build_id: build_id.to_string(),
        kernel_abi: PRLKB_KERNEL_ABI_V1,
        entries,
    };

    let manifest_bytes = serde_json::to_vec(&manifest)?;
    if manifest_bytes.is_empty() || manifest_bytes.len() > PRLKB_MAX_MANIFEST_LEN {
        return Err(BundleError::ManifestTooLarge(manifest_bytes.len()));
    }

    let payload_region_len = payload_region.len() as u64;
    let manifest_offset = (PRLKB_HEADER_LEN as u64) + payload_region_len;
    let manifest_len = manifest_bytes.len() as u32;
    let entry_count = manifest.entries.len() as u32;
    let manifest_sha256: [u8; 32] = Sha256::digest(&manifest_bytes).into();

    let total_len = PRLKB_HEADER_LEN + payload_region.len() + manifest_bytes.len() + PRLKB_FOOTER_LEN;
    let mut out = Vec::with_capacity(total_len);

    // 64-byte header
    out.extend_from_slice(PRLKB_MAGIC);
    out.extend_from_slice(&PRLKB_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&PRLKB_KERNEL_ABI_V1.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // host_os_abi = 0 (GPU-only portable)
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&payload_region_len.to_le_bytes());
    out.extend_from_slice(&manifest_offset.to_le_bytes());
    out.extend_from_slice(&manifest_len.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // reserved = 0
    debug_assert_eq!(out.len(), PRLKB_HEADER_LEN);

    // Payload region (64-byte aligned, zero-padded)
    out.extend_from_slice(&payload_region);

    // Canonical compact JSON manifest
    out.extend_from_slice(&manifest_bytes);

    // 48-byte footer
    out.extend_from_slice(&manifest_sha256);
    out.extend_from_slice(&manifest_offset.to_le_bytes());
    out.extend_from_slice(PRLKB_FOOTER_MAGIC);
    debug_assert_eq!(out.len(), total_len);

    Ok(out)
}

/// Verifies every framing, SHA-256, padding, ordering, and ELF/PTX invariant of a `.prlkb` buffer.
pub fn verify_prlkb(buf: &[u8]) -> Result<VerifiedPrlkb, BundleError> {
    if buf.len() < PRLKB_HEADER_LEN + PRLKB_FOOTER_LEN {
        return Err(BundleError::Verify(format!(
            "buffer too small ({} bytes)",
            buf.len()
        )));
    }
    if &buf[0..16] != PRLKB_MAGIC {
        return Err(BundleError::Verify("bad header magic".to_string()));
    }

    let format_version = u32::from_le_bytes(buf[16..20].try_into().unwrap());
    let kernel_abi_version = u32::from_le_bytes(buf[20..24].try_into().unwrap());
    let host_os_abi = u32::from_le_bytes(buf[24..28].try_into().unwrap());
    let entry_count = u32::from_le_bytes(buf[28..32].try_into().unwrap());
    let payload_region_len = u64::from_le_bytes(buf[32..40].try_into().unwrap());
    let manifest_offset = u64::from_le_bytes(buf[40..48].try_into().unwrap());
    let manifest_len = u32::from_le_bytes(buf[48..52].try_into().unwrap());
    let flags = u32::from_le_bytes(buf[52..56].try_into().unwrap());
    let reserved = u64::from_le_bytes(buf[56..64].try_into().unwrap());

    if format_version != PRLKB_FORMAT_VERSION {
        return Err(BundleError::Verify(format!(
            "unsupported format_version {format_version}"
        )));
    }
    if kernel_abi_version != PRLKB_KERNEL_ABI_V1 {
        return Err(BundleError::Verify(format!(
            "unsupported kernel_abi_version {kernel_abi_version}"
        )));
    }
    if reserved != 0 {
        return Err(BundleError::Verify(format!(
            "header reserved field must be 0 (got {reserved})"
        )));
    }
    if entry_count == 0 || (entry_count as usize) > PRLKB_MAX_ENTRIES {
        return Err(BundleError::Verify(format!(
            "invalid entry_count {entry_count}"
        )));
    }
    if payload_region_len % (PRLKB_ALIGN as u64) != 0 {
        return Err(BundleError::Verify(
            "payload_region_len is not a 64-byte multiple".to_string(),
        ));
    }
    let expected_manifest_offset = (PRLKB_HEADER_LEN as u64)
        .checked_add(payload_region_len)
        .ok_or_else(|| BundleError::Verify("manifest_offset overflow".to_string()))?;
    if manifest_offset != expected_manifest_offset {
        return Err(BundleError::Verify(
            "manifest_offset != 64 + payload_region_len".to_string(),
        ));
    }
    if manifest_len == 0 || (manifest_len as usize) > PRLKB_MAX_MANIFEST_LEN {
        return Err(BundleError::Verify(format!(
            "invalid manifest_len {manifest_len}"
        )));
    }

    let expected_total = (manifest_offset as usize)
        .checked_add(manifest_len as usize)
        .and_then(|v| v.checked_add(PRLKB_FOOTER_LEN))
        .ok_or_else(|| BundleError::Verify("size overflow".to_string()))?;
    if buf.len() != expected_total {
        return Err(BundleError::Verify(format!(
            "file length {} != expected {expected_total}",
            buf.len()
        )));
    }

    let m_start = manifest_offset as usize;
    let m_end = m_start + manifest_len as usize;
    let footer = &buf[m_end..];
    if &footer[40..48] != PRLKB_FOOTER_MAGIC {
        return Err(BundleError::Verify("bad footer magic".to_string()));
    }
    let echo = u64::from_le_bytes(footer[32..40].try_into().unwrap());
    if echo != manifest_offset {
        return Err(BundleError::Verify(
            "footer manifest_offset_echo mismatch".to_string(),
        ));
    }
    let manifest_bytes = &buf[m_start..m_end];
    let computed_manifest_sha: [u8; 32] = Sha256::digest(manifest_bytes).into();
    if computed_manifest_sha != footer[0..32] {
        return Err(BundleError::Verify("manifest SHA-256 mismatch".to_string()));
    }

    let manifest: PrlkbManifest = serde_json::from_slice(manifest_bytes)?;
    if manifest.schema_version != 1 {
        return Err(BundleError::Verify(format!(
            "unsupported manifest schema_version {} (expected 1)",
            manifest.schema_version
        )));
    }
    if manifest.kernel_abi != PRLKB_KERNEL_ABI_V1 {
        return Err(BundleError::Verify(format!(
            "unsupported manifest kernel_abi {} (expected {})",
            manifest.kernel_abi, PRLKB_KERNEL_ABI_V1
        )));
    }
    if manifest.entries.len() != entry_count as usize {
        return Err(BundleError::Verify(format!(
            "manifest entry count {} != header {}",
            manifest.entries.len(),
            entry_count
        )));
    }

    let mut expected_offset = PRLKB_HEADER_LEN;
    let mut prev_id: Option<&str> = None;

    for entry in &manifest.entries {
        if entry.length == 0 {
            return Err(BundleError::Verify(format!(
                "entry '{}' has zero payload length",
                entry.artifact_id
            )));
        }
        if let Some(prev) = prev_id {
            if entry.artifact_id.as_str() <= prev {
                return Err(BundleError::Verify(format!(
                    "entries not strictly sorted/unique: '{prev}' followed by '{}'",
                    entry.artifact_id
                )));
            }
        }
        prev_id = Some(&entry.artifact_id);

        if entry.offset as usize != expected_offset {
            return Err(BundleError::Verify(format!(
                "entry '{}' offset {} != expected {expected_offset}",
                entry.artifact_id, entry.offset
            )));
        }
        let end = expected_offset
            .checked_add(entry.length as usize)
            .ok_or_else(|| BundleError::Verify("entry length overflow".to_string()))?;
        if end > m_start {
            return Err(BundleError::Verify(format!(
                "entry '{}' extends past payload region",
                entry.artifact_id
            )));
        }
        let payload = &buf[expected_offset..end];
        let actual_sha = hex::encode(Sha256::digest(payload));
        if actual_sha != entry.sha256 {
            return Err(BundleError::Verify(format!(
                "entry '{}' payload SHA-256 mismatch",
                entry.artifact_id
            )));
        }
        validate_code_object(&entry.artifact_id, &entry.format, entry.elf_machine, payload)?;

        let next_aligned = align_up_64(end);
        if next_aligned > m_start {
            return Err(BundleError::Verify(format!(
                "entry '{}' alignment extends past payload region",
                entry.artifact_id
            )));
        }
        if buf[end..next_aligned].iter().any(|&b| b != 0u8) {
            return Err(BundleError::Verify(format!(
                "non-zero alignment padding after '{}'",
                entry.artifact_id
            )));
        }
        expected_offset = next_aligned;
    }

    if expected_offset != m_start {
        return Err(BundleError::Verify(format!(
            "unaccounted bytes at end of payload region ({expected_offset} != {m_start})"
        )));
    }

    Ok(VerifiedPrlkb {
        format_version,
        kernel_abi_version,
        host_os_abi,
        flags,
        payload_region_len,
        manifest_offset,
        manifest_len,
        manifest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_hsaco(extra_bytes: usize) -> Vec<u8> {
        let mut buf = vec![0u8; 64 + extra_bytes];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[18..20].copy_from_slice(&ELF_MACHINE_AMDGPU.to_le_bytes());
        for (i, b) in buf[64..].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        buf
    }

    #[test]
    fn round_trip_pack_and_verify_reproducible() {
        let inputs = vec![
            BundleInput {
                artifact_id: "amd-gfx1031-vramcheck-v1".to_string(),
                vendor: "amd".to_string(),
                arch: "gfx1031".to_string(),
                role: "vram_check".to_string(),
                profile: "standard".to_string(),
                format: "hsaco_elf".to_string(),
                elf_machine: Some(ELF_MACHINE_AMDGPU),
                min_driver: "6.2".to_string(),
                symbols: vec![
                    "prl_vram_check_write".to_string(),
                    "prl_vram_check_verify".to_string(),
                ],
                payload: fake_hsaco(13),
            },
            BundleInput {
                artifact_id: "amd-gfx1031-clockprobe-v1".to_string(),
                vendor: "amd".to_string(),
                arch: "gfx1031".to_string(),
                role: "clock_probe".to_string(),
                profile: "standard".to_string(),
                format: "hsaco_elf".to_string(),
                elf_machine: Some(ELF_MACHINE_AMDGPU),
                min_driver: "6.2".to_string(),
                symbols: vec!["prl_clock_probe".to_string()],
                payload: fake_hsaco(64),
            },
        ];

        let b1 = build_prlkb("test-build-1", inputs.clone(), true).unwrap();
        let b2 = build_prlkb("test-build-1", inputs, true).unwrap();
        assert_eq!(b1, b2, "bundle output must be bit-for-bit deterministic");

        let verified = verify_prlkb(&b1).unwrap();
        assert_eq!(verified.manifest.entries.len(), 2);
        assert_eq!(
            verified.manifest.entries[0].artifact_id,
            "amd-gfx1031-clockprobe-v1"
        );
        assert_eq!(
            verified.manifest.entries[1].artifact_id,
            "amd-gfx1031-vramcheck-v1"
        );
        assert_eq!(verified.manifest.entries[0].offset, 64);
        assert_eq!(verified.manifest.entries[1].offset, 64 + 128);
        assert_eq!(verified.flags, FLAG_REPRODUCIBLE_BUILD);
    }

    #[test]
    fn rejects_non_zero_padding_and_bad_elf_machine() {
        let inputs = vec![BundleInput {
            artifact_id: "amd-gfx1031-clockprobe-v1".to_string(),
            vendor: "amd".to_string(),
            arch: "gfx1031".to_string(),
            role: "clock_probe".to_string(),
            profile: "standard".to_string(),
            format: "hsaco_elf".to_string(),
            elf_machine: Some(ELF_MACHINE_AMDGPU),
            min_driver: "6.2".to_string(),
            symbols: vec!["prl_clock_probe".to_string()],
            payload: fake_hsaco(5), // length 69 -> 59 bytes of zero padding
        }];
        let mut bundle = build_prlkb("test-build", inputs, true).unwrap();
        // Flip a padding byte at offset 64 + 70
        bundle[64 + 70] = 0xFF;
        let err = verify_prlkb(&bundle).unwrap_err();
        assert!(matches!(err, BundleError::Verify(s) if s.contains("non-zero alignment padding")));

        // Bad ELF machine rejected before packing
        let mut bad_elf = fake_hsaco(0);
        bad_elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        let err = validate_code_object("bad", "hsaco_elf", Some(ELF_MACHINE_AMDGPU), &bad_elf)
            .unwrap_err();
        assert!(matches!(err, BundleError::InvalidCodeObject { .. }));
    }

    #[test]
    fn round_trip_cubin_and_ptx_bundle_sets_has_ptx_flag() {
        let mut cubin = vec![0u8; 80];
        cubin[0..4].copy_from_slice(b"\x7fELF");
        cubin[4] = 2; // ELFCLASS64
        cubin[5] = 1; // ELFDATA2LSB
        cubin[18..20].copy_from_slice(&ELF_MACHINE_CUDA.to_le_bytes());

        let ptx = b".version 8.4\n.target sm_89\n.visible .entry prl_gemm_ptx_tile() { ret; }\n\0"
            .to_vec();

        let inputs = vec![
            BundleInput {
                artifact_id: "nvidia-sm89-gemm-mem405-v1".to_string(),
                vendor: "nvidia".to_string(),
                arch: "sm_89".to_string(),
                role: "noisygemm".to_string(),
                profile: "mem405".to_string(),
                format: "cubin_elf".to_string(),
                elf_machine: Some(ELF_MACHINE_CUDA),
                min_driver: "550.54".to_string(),
                symbols: vec![
                    "prl_gemm_sm89_tile".to_string(),
                    "prl_gemm_cond_control".to_string(),
                ],
                payload: cubin,
            },
            BundleInput {
                artifact_id: "nvidia-compute_89-gemm-ptx-v1".to_string(),
                vendor: "nvidia".to_string(),
                arch: "compute_89".to_string(),
                role: "noisygemm".to_string(),
                profile: "verified_ptx".to_string(),
                format: "ptx_text".to_string(),
                elf_machine: None,
                min_driver: "550.54".to_string(),
                symbols: vec!["prl_gemm_ptx_tile".to_string()],
                payload: ptx,
            },
        ];

        let bundle = build_prlkb("cuda-test-1", inputs, true).unwrap();
        let verified = verify_prlkb(&bundle).unwrap();
        assert_eq!(verified.manifest.entries.len(), 2);
        assert_eq!(verified.flags, FLAG_REPRODUCIBLE_BUILD | FLAG_HAS_PTX);
        assert_eq!(
            verified.manifest.entries[0].artifact_id,
            "nvidia-compute_89-gemm-ptx-v1"
        );
        assert_eq!(verified.manifest.entries[0].elf_machine, None);
        assert_eq!(
            verified.manifest.entries[1].artifact_id,
            "nvidia-sm89-gemm-mem405-v1"
        );
        assert_eq!(
            verified.manifest.entries[1].elf_machine,
            Some(ELF_MACHINE_CUDA)
        );
    }
}
