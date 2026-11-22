//! Positive and negative tamper-detection test suite for `.prlkb` (`PRLKB-BUNDLE-V1` / `PRLKBIX1`).

use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use tominer_hal::bundle::{
    build_bundle, BundleBuildInput, BundleFormat, BundleRole, VerifiedBundle, ELF_MACHINE_AMDGPU,
    ELF_MACHINE_CUDA, HOST_OS_ABI_PORTABLE, PRLKB_HEADER_SIZE, PRLKB_MAX_MANIFEST_LEN,
};
#[cfg(target_os = "linux")]
use tominer_hal::bundle::HOST_OS_ABI_PE32PLUS;
use tominer_hal::{HalError, Vendor};

fn make_elf(e_machine: u16, extra: usize) -> Vec<u8> {
    let mut b = vec![0u8; 64 + extra];
    b[0..4].copy_from_slice(b"\x7fELF");
    b[4] = 2; // ELFCLASS64
    b[5] = 1; // ELFDATA2LSB
    b[6] = 1; // EV_CURRENT
    b[18..20].copy_from_slice(&e_machine.to_le_bytes());
    b
}

fn base_inputs() -> Vec<BundleBuildInput> {
    vec![
        BundleBuildInput {
            artifact_id: "amd-gfx1031-gemm-dot4-v1".into(),
            vendor: Vendor::Amd,
            arch: "gfx1031".into(),
            role: BundleRole::NoisyGemm,
            profile: "standard".into(),
            format: BundleFormat::HsacoElf,
            min_driver: "6.2".into(),
            symbols: vec!["prl_gemm_rdna2_dot4_slice".into()],
            payload: make_elf(ELF_MACHINE_AMDGPU, 19),
        },
        BundleBuildInput {
            artifact_id: "nvidia-sm89-gemm-mem405-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "sm_89".into(),
            role: BundleRole::NoisyGemm,
            profile: "mem405".into(),
            format: BundleFormat::CubinElf,
            min_driver: "550.54".into(),
            symbols: vec!["prl_gemm_sm89_mem405_tile".into()],
            payload: make_elf(ELF_MACHINE_CUDA, 11),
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
            payload: b".version 8.0\n.target sm_80\n.address_size 64\n\0".to_vec(),
        },
    ]
}

fn patch_manifest_and_footer(bundle: &mut Vec<u8>, new_manifest_json: &[u8]) {
    let manifest_offset = u64::from_le_bytes(bundle[0x28..0x30].try_into().unwrap()) as usize;
    bundle.truncate(manifest_offset);
    bundle.extend_from_slice(new_manifest_json);
    let sha = Sha256::digest(new_manifest_json);
    bundle.extend_from_slice(sha.as_slice());
    bundle.extend_from_slice(&(manifest_offset as u64).to_le_bytes());
    bundle.extend_from_slice(b"PRLKBIX1");
    bundle[0x30..0x34].copy_from_slice(&(new_manifest_json.len() as u32).to_le_bytes());
}

#[test]
fn positive_round_trip_file_and_lookup() {
    let bytes = build_bundle("ci-build-01", HOST_OS_ABI_PORTABLE, 0x2, &base_inputs()).unwrap();
    let tmp = NamedTempFile::new().unwrap();
    std::fs::write(tmp.path(), &bytes).unwrap();

    let verified = VerifiedBundle::from_file(tmp.path()).unwrap();
    assert_eq!(verified.manifest().build_id, "ci-build-01");
    assert_eq!(verified.entries().len(), 3);
    assert!(verified.find_by_id("amd-gfx1031-gemm-dot4-v1").is_some());
    assert!(verified
        .find(Vendor::Nvidia, "sm_89", BundleRole::NoisyGemm, "mem405")
        .is_some());
}

#[test]
fn rejects_bad_header_magic_and_footer_magic() {
    let mut bad_hdr = build_bundle("b1", HOST_OS_ABI_PORTABLE, 0, &base_inputs()).unwrap();
    bad_hdr[0] = b'X';
    assert!(matches!(
        VerifiedBundle::from_bytes(&bad_hdr),
        Err(HalError::BundleCorrupt(_))
    ));

    let mut bad_ftr = build_bundle("b1", HOST_OS_ABI_PORTABLE, 0, &base_inputs()).unwrap();
    let len = bad_ftr.len();
    bad_ftr[len - 1] = b'9';
    assert!(matches!(
        VerifiedBundle::from_bytes(&bad_ftr),
        Err(HalError::BundleCorrupt(_))
    ));
}

#[test]
fn rejects_non_zero_reserved_header_field() {
    let mut bytes = build_bundle("b1", HOST_OS_ABI_PORTABLE, 0, &base_inputs()).unwrap();
    bytes[0x38] = 1;
    assert!(matches!(
        VerifiedBundle::from_bytes(&bytes),
        Err(HalError::BundleCorrupt(_))
    ));
}

#[test]
fn rejects_manifest_exceeding_65536_bytes() {
    let mut bytes = build_bundle("b1", HOST_OS_ABI_PORTABLE, 0, &base_inputs()).unwrap();
    let oversized = vec![b' '; PRLKB_MAX_MANIFEST_LEN + 1];
    patch_manifest_and_footer(&mut bytes, &oversized);
    assert!(matches!(
        VerifiedBundle::from_bytes(&bytes),
        Err(HalError::BundleCorrupt(_))
    ));
}

#[test]
fn rejects_unsorted_and_duplicate_artifact_ids() {
    let mut bytes = build_bundle("b1", HOST_OS_ABI_PORTABLE, 0, &base_inputs()).unwrap();
    let verified = VerifiedBundle::from_bytes(&bytes).unwrap();
    let mut manifest = verified.manifest().clone();
    manifest.entries.swap(0, 1);
    let json = serde_json::to_vec(&manifest).unwrap();
    patch_manifest_and_footer(&mut bytes, &json);
    assert!(matches!(
        VerifiedBundle::from_bytes(&bytes),
        Err(HalError::BundleCorrupt(_))
    ));

    // Duplicate artifact_id rejected by builder too
    let mut dup_inputs = base_inputs();
    dup_inputs[1].artifact_id = dup_inputs[0].artifact_id.clone();
    assert!(matches!(
        build_bundle("dup", HOST_OS_ABI_PORTABLE, 0, &dup_inputs),
        Err(HalError::InvalidArg(_))
    ));
}

#[test]
fn rejects_non_zero_gap_padding_byte() {
    let mut bytes = build_bundle("b1", HOST_OS_ABI_PORTABLE, 0, &base_inputs()).unwrap();
    let verified = VerifiedBundle::from_bytes(&bytes).unwrap();
    let e0 = &verified.entries()[0];
    let pad_pos = (e0.offset + e0.length) as usize;
    bytes[pad_pos] = 0x01;
    assert!(matches!(
        VerifiedBundle::from_bytes(&bytes),
        Err(HalError::BundleCorrupt(_))
    ));
}

#[test]
fn rejects_manifest_and_payload_sha256_tampering() {
    let mut bad_payload = build_bundle("b1", HOST_OS_ABI_PORTABLE, 0, &base_inputs()).unwrap();
    bad_payload[PRLKB_HEADER_SIZE + 32] ^= 0xaa;
    assert!(matches!(
        VerifiedBundle::from_bytes(&bad_payload),
        Err(HalError::BundleTampered(_))
    ));

    let mut bad_manifest = build_bundle("b1", HOST_OS_ABI_PORTABLE, 0, &base_inputs()).unwrap();
    let manifest_offset = u64::from_le_bytes(bad_manifest[0x28..0x30].try_into().unwrap()) as usize;
    bad_manifest[manifest_offset + 5] ^= 0x01;
    assert!(matches!(
        VerifiedBundle::from_bytes(&bad_manifest),
        Err(HalError::BundleTampered(_))
    ));
}

#[test]
fn rejects_bad_elf_machine_and_bad_ptx_header() {
    // HSACO with CUDA e_machine (190 instead of 224)
    let bad_elf = BundleBuildInput {
        artifact_id: "amd-bad-elf".into(),
        vendor: Vendor::Amd,
        arch: "gfx1031".into(),
        role: BundleRole::NoisyGemm,
        profile: "standard".into(),
        format: BundleFormat::HsacoElf,
        min_driver: "6.2".into(),
        symbols: vec!["k".into()],
        payload: make_elf(ELF_MACHINE_CUDA, 0),
    };
    assert!(matches!(
        build_bundle("bad-elf", HOST_OS_ABI_PORTABLE, 0, &[bad_elf]),
        Err(HalError::BundleCorrupt(_))
    ));

    // PTX missing NUL terminator
    let bad_ptx_nul = BundleBuildInput {
        artifact_id: "nv-bad-ptx-1".into(),
        vendor: Vendor::Nvidia,
        arch: "compute_80".into(),
        role: BundleRole::NoisyGemm,
        profile: "ptx_fallback".into(),
        format: BundleFormat::PtxText,
        min_driver: "525.60".into(),
        symbols: vec!["k".into()],
        payload: b".version 8.0\n.target sm_80\n".to_vec(),
    };
    assert!(matches!(
        build_bundle("bad-ptx-1", HOST_OS_ABI_PORTABLE, 0, &[bad_ptx_nul]),
        Err(HalError::BundleCorrupt(_))
    ));

    // PTX missing `.version ` prefix
    let bad_ptx_hdr = BundleBuildInput {
        artifact_id: "nv-bad-ptx-2".into(),
        vendor: Vendor::Nvidia,
        arch: "compute_80".into(),
        role: BundleRole::NoisyGemm,
        profile: "ptx_fallback".into(),
        format: BundleFormat::PtxText,
        min_driver: "525.60".into(),
        symbols: vec!["k".into()],
        payload: b"// not ptx\0".to_vec(),
    };
    assert!(matches!(
        build_bundle("bad-ptx-2", HOST_OS_ABI_PORTABLE, 0, &[bad_ptx_hdr]),
        Err(HalError::BundleCorrupt(_))
    ));
}

#[cfg(target_os = "linux")]
#[test]
fn rejects_mismatched_host_os_abi_on_linux() {
    let bytes = build_bundle("pe-only", HOST_OS_ABI_PE32PLUS, 0, &base_inputs()).unwrap();
    assert!(matches!(
        VerifiedBundle::from_bytes(&bytes),
        Err(HalError::BundleCorrupt(_))
    ));
}
