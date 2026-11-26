//! Clock-driven kernel lane router for NVIDIA (`sm_75..120` + PTX) and AMD (`gfx103x..120x`).
//!
//! Implements the deterministic routing matrix from Doc 03 §7.1.

use crate::bundle::{BundleEntry, BundleRole, VerifiedBundle};
use crate::device::{GpuArch, GpuIdentity, LaneProfile, MemoryClockSnapshot, Vendor};
use crate::error::HalError;

/// Returns `true` when `pci_device_id` identifies a non-Tensor-Core NVIDIA Turing (`sm_75`) SKU
/// (TU116 / TU117: GTX 16xx, MX450, Quadro T400/T500/T550/T600/T1000/T1200/T2000, CMP 30HX)
/// that must route to the `dp4a` lane rather than Tensor Core `mma.sync.m8n8k16` (`P1-3`).
pub const fn is_non_tensor_turing_pci_device(pci_device_id: u16) -> bool {
    matches!(
        pci_device_id,
        // TU116: GTX 1660 Ti / 1660 / 1660 Super / 1650 Super / 1650 TU116 / CMP 30HX / Mobile
        0x2182
            | 0x2184
            | 0x2187
            | 0x2188
            | 0x2189
            | 0x2191
            | 0x2192
            | 0x21C4
            | 0x21D1
            // TU117: GTX 1650 / 1650 Ti / 1630 / MX450 / MX550 / Quadro T400-T2000
            | 0x1F82
            | 0x1F83
            | 0x1F91
            | 0x1F92
            | 0x1F94
            | 0x1F95
            | 0x1F96
            | 0x1F97
            | 0x1F98
            | 0x1F99
            | 0x1F9C
            | 0x1F9D
            | 0x1F9F
            | 0x1FA0
            | 0x1FB0
            | 0x1FB1
            | 0x1FB2
            | 0x1FB6
            | 0x1FB7
            | 0x1FB8
            | 0x1FB9
            | 0x1FBA
            | 0x1FBB
            | 0x1FBC
            | 0x1FD9
            | 0x1FDD
            | 0x1FF0
            | 0x1FF2
            | 0x1FF9
    )
}

fn contains_ascii_token(haystack_upper: &str, token: &str) -> bool {
    let hb = haystack_upper.as_bytes();
    let tb = token.as_bytes();
    if tb.is_empty() || hb.len() < tb.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack_upper[start..].find(token) {
        let idx = start + rel;
        let left_ok = idx == 0 || !hb[idx - 1].is_ascii_alphanumeric();
        let right = idx + tb.len();
        let right_ok = right == hb.len() || !hb[right].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Returns `true` when an NVIDIA Turing (`sm_75`) GPU's SKU name identifies a non-Tensor-Core
/// TU116/TU117 card (`GTX 16xx`, `MX450`, `MX550`, `T400`, `T500`, `T550`, `T600`, `T1000`,
/// `T1200`, `T2000`, `CMP 30HX`).
///
/// Used as a fallback when `pci_vendor_device.1 == 0` (e.g. Windows without Linux sysfs) so
/// TU116/TU117 GPUs are never misrouted to `mma.sync.m8n8k16` Tensor-Core CUBINs.
pub fn is_non_tensor_turing_sku_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    if upper.contains("GTX 16") || upper.contains("GTX16") {
        return true;
    }
    const TOKENS: &[&str] = &[
        "MX450",
        "MX550",
        "T400",
        "T500",
        "T550",
        "T600",
        "T1000",
        "T1200",
        "T2000",
        "CMP 30HX",
    ];
    TOKENS
        .iter()
        .any(|tok| contains_ascii_token(&upper, tok))
}

/// Returns `true` when `identity` is a non-Tensor-Core NVIDIA Turing (`sm_75`) GPU (TU116/TU117)
/// that physically lacks INT8 Tensor Cores and must route to the `dp4a` lane.
///
/// Checks `pci_vendor_device.1` first; when the PCI device ID is unavailable (`0`, e.g. on
/// Windows), falls back to [`is_non_tensor_turing_sku_name`].
pub fn is_non_tensor_turing_gpu(identity: &GpuIdentity) -> bool {
    if identity.arch != GpuArch::CudaSm(75) {
        return false;
    }
    let pci_dev_id = identity.pci_vendor_device.1;
    if pci_dev_id != 0 {
        is_non_tensor_turing_pci_device(pci_dev_id)
    } else {
        is_non_tensor_turing_sku_name(&identity.name)
    }
}

/// High-level specialized kernel dispatch family preferred for a GPU architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecializedDispatchKind {
    /// Standard dense macro-tiled Tensor Core / WMMA / dot4 path.
    DenseMacroTile,
    /// NVIDIA `sm_86`/`sm_89`/`sm_120` rank-128 basis-resident `compact128` (`96 KiB` SMEM, strided `16x12`).
    CudaCompact128,
    /// NVIDIA Turing `sm_75` Tensor-Core compact lane (`60.75 KiB` SMEM, `384` threads).
    CudaTuringCompact,
    /// NVIDIA Turing `sm_75` non-Tensor-Core `dp4a` lane (GTX 16xx / MX450 / T500 / CMP 30HX).
    CudaTuringDp4a,
    /// NVIDIA Hopper (`sm_90a`) / Blackwell Datacenter (`sm_100a`/`sm_103a`) TMA lane (`2x64`).
    CudaTma,
    /// AMD RDNA2 (`gfx103x`) rank-128 basis-gather (`prl_gemm_rdna2_dot4_basis_slice`) lane.
    HipRdna2BasisGather,
    /// AMD RDNA4 (`gfx1200`/`gfx1201`) WMMA multi-variant (`Standard`/`Lean`/`Wave64`) lane.
    HipRdna4Variants,
}

/// Architecture-derived routing hints for specialized compute lanes, preserving dense fallback
/// whenever an optional specialized artifact is absent or geometry does not match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecializedLaneHint {
    pub kind: SpecializedDispatchKind,
    pub compact128_artifact_id: Option<String>,
    pub compact128_ptx_artifact_id: Option<String>,
    pub compact128_fallback_id: Option<String>,
    pub supports_rdna2_basis_gather: bool,
    pub supports_rdna4_variants: bool,
    pub prefers_tma: bool,
    pub is_non_tensor_turing_dp4a: bool,
}

/// Returns specialized lane routing metadata for `identity` across NVIDIA and AMD generations.
pub fn specialized_lane_hint(identity: &GpuIdentity) -> SpecializedLaneHint {
    match identity.arch {
        GpuArch::CudaSm(75) => {
            if is_non_tensor_turing_gpu(identity) {
                SpecializedLaneHint {
                    kind: SpecializedDispatchKind::CudaTuringDp4a,
                    compact128_artifact_id: None,
                    compact128_ptx_artifact_id: None,
                    compact128_fallback_id: None,
                    supports_rdna2_basis_gather: false,
                    supports_rdna4_variants: false,
                    prefers_tma: false,
                    is_non_tensor_turing_dp4a: true,
                }
            } else {
                SpecializedLaneHint {
                    kind: SpecializedDispatchKind::CudaTuringCompact,
                    compact128_artifact_id: Some("cuda-sm75-compact128-v1".into()),
                    compact128_ptx_artifact_id: None,
                    compact128_fallback_id: Some("cuda-ptx-compute75-compact128-v1".into()),
                    supports_rdna2_basis_gather: false,
                    supports_rdna4_variants: false,
                    prefers_tma: false,
                    is_non_tensor_turing_dp4a: false,
                }
            }
        }
        GpuArch::CudaSm(sm @ (86 | 89 | 120)) => SpecializedLaneHint {
            kind: SpecializedDispatchKind::CudaCompact128,
            compact128_artifact_id: Some(format!("cuda-sm{sm}-compact128-v1")),
            compact128_ptx_artifact_id: (sm == 120)
                .then(|| "cuda-ptx-compute120-compact128-v1".into()),
            compact128_fallback_id: Some("cuda-ptx-compute80-compact128-v1".into()),
            supports_rdna2_basis_gather: false,
            supports_rdna4_variants: false,
            prefers_tma: false,
            is_non_tensor_turing_dp4a: false,
        },
        GpuArch::CudaSm(sm @ (80 | 90)) => SpecializedLaneHint {
            kind: SpecializedDispatchKind::CudaCompact128,
            compact128_artifact_id: None,
            compact128_ptx_artifact_id: None,
            compact128_fallback_id: Some("cuda-ptx-compute80-compact128-v1".into()),
            supports_rdna2_basis_gather: false,
            supports_rdna4_variants: false,
            prefers_tma: sm == 90,
            is_non_tensor_turing_dp4a: false,
        },
        GpuArch::CudaSm(100 | 103) => SpecializedLaneHint {
            kind: SpecializedDispatchKind::CudaCompact128,
            compact128_artifact_id: None,
            compact128_ptx_artifact_id: None,
            compact128_fallback_id: Some("cuda-ptx-compute80-compact128-v1".into()),
            supports_rdna2_basis_gather: false,
            supports_rdna4_variants: false,
            prefers_tma: true,
            is_non_tensor_turing_dp4a: false,
        },
        GpuArch::CudaSm(sm) if sm > 120 => SpecializedLaneHint {
            kind: SpecializedDispatchKind::CudaCompact128,
            compact128_artifact_id: None,
            compact128_ptx_artifact_id: None,
            compact128_fallback_id: Some("cuda-ptx-compute80-compact128-v1".into()),
            supports_rdna2_basis_gather: false,
            supports_rdna4_variants: false,
            prefers_tma: false,
            is_non_tensor_turing_dp4a: false,
        },
        GpuArch::CudaSm(sm) if sm >= 80 => SpecializedLaneHint {
            kind: SpecializedDispatchKind::DenseMacroTile,
            compact128_artifact_id: None,
            compact128_ptx_artifact_id: None,
            compact128_fallback_id: Some("cuda-ptx-compute80-compact128-v1".into()),
            supports_rdna2_basis_gather: false,
            supports_rdna4_variants: false,
            prefers_tma: false,
            is_non_tensor_turing_dp4a: false,
        },
        GpuArch::AmdGfx {
            major: 10,
            minor: 3,
            stepping,
        } if stepping <= 6 => SpecializedLaneHint {
            kind: SpecializedDispatchKind::HipRdna2BasisGather,
            compact128_artifact_id: None,
            compact128_ptx_artifact_id: None,
            compact128_fallback_id: None,
            supports_rdna2_basis_gather: true,
            supports_rdna4_variants: false,
            prefers_tma: false,
            is_non_tensor_turing_dp4a: false,
        },
        GpuArch::AmdGfx {
            major: 12,
            minor: 0,
            stepping,
        } if stepping <= 1 => SpecializedLaneHint {
            kind: SpecializedDispatchKind::HipRdna4Variants,
            compact128_artifact_id: None,
            compact128_ptx_artifact_id: None,
            compact128_fallback_id: None,
            supports_rdna2_basis_gather: false,
            supports_rdna4_variants: true,
            prefers_tma: false,
            is_non_tensor_turing_dp4a: false,
        },
        _ => SpecializedLaneHint {
            kind: SpecializedDispatchKind::DenseMacroTile,
            compact128_artifact_id: None,
            compact128_ptx_artifact_id: None,
            compact128_fallback_id: None,
            supports_rdna2_basis_gather: false,
            supports_rdna4_variants: false,
            prefers_tma: false,
            is_non_tensor_turing_dp4a: false,
        },
    }
}

/// Resolves all available `compact128` CUDA candidate entries in priority order:
/// exact CUBIN (`cuda-sm{86,89,120}-compact128-v1`) -> arch-specific PTX
/// (`cuda-ptx-compute120-compact128-v1` on `sm_120`) -> portable `cuda-ptx-compute80-compact128-v1`.
/// Each returned tuple is `(entry, payload_bytes, used_ptx_fallback)`.
pub fn resolve_compact128_candidates<'a>(
    bundle: &'a VerifiedBundle,
    identity: &GpuIdentity,
) -> Vec<(&'a BundleEntry, &'a [u8], bool)> {
    let hint = specialized_lane_hint(identity);
    let mut out = Vec::with_capacity(3);
    if let Some(ref exact_id) = hint.compact128_artifact_id {
        if let Some((entry, _)) = bundle.find_by_id(exact_id) {
            if let Ok(payload) = bundle.payload_for(entry) {
                out.push((entry, payload, false));
            }
        }
    }
    if let Some(ref ptx_id) = hint.compact128_ptx_artifact_id {
        if let Some((entry, _)) = bundle.find_by_id(ptx_id) {
            if let Ok(payload) = bundle.payload_for(entry) {
                out.push((entry, payload, true));
            }
        }
    }
    if let Some(ref fb_id) = hint.compact128_fallback_id {
        if let Some((entry, _)) = bundle.find_by_id(fb_id) {
            if let Ok(payload) = bundle.payload_for(entry) {
                out.push((entry, payload, true));
            }
        }
    }
    out
}

/// Resolves the highest-priority optional `compact128` CUDA entry (`cuda-sm{86,89,120}-compact128-v1`,
/// `cuda-ptx-compute120-compact128-v1`, or `cuda-ptx-compute80-compact128-v1`) from `bundle` for
/// `identity`. Returns `(entry, payload_bytes, used_ptx_fallback)`.
pub fn resolve_compact128_entry<'a>(
    bundle: &'a VerifiedBundle,
    identity: &GpuIdentity,
) -> Option<(&'a BundleEntry, &'a [u8], bool)> {
    resolve_compact128_candidates(bundle, identity)
        .into_iter()
        .next()
}

/// Routing decision produced by `select_gemm_route`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneRoute {
    pub vendor: Vendor,
    /// Primary artifact ID to look up in `.prlkb` (e.g. `nvidia-sm89-gemm-mem405-v1`).
    pub artifact_id: String,
    /// Optional fallback artifact ID (e.g. `amd-gfx10-3-generic-gemm-dot4-v1` on RDNA2).
    pub fallback_artifact_id: Option<String>,
    /// Target architecture string in the manifest (`sm_89`, `compute_80`, `gfx1031`, `gfx10-3-generic`).
    pub target_arch: String,
    /// Selected optimization profile.
    pub profile: LaneProfile,
    /// Whether the lane requires the extended multi-geometry `pow_ref` startup qualification.
    pub requires_extended_selftest: bool,
    /// Whether persisting L2 A-band pinning should be enabled on this lane.
    pub enable_l2_persist: bool,
}

/// Computes the deterministic NoisyGEMM kernel lane route for `identity` under `clock`
/// and an optional operator `override_profile`.
pub fn select_gemm_route(
    identity: &GpuIdentity,
    clock: MemoryClockSnapshot,
    override_profile: Option<LaneProfile>,
) -> Result<LaneRoute, HalError> {
    if !identity.arch.is_supported() {
        return Err(HalError::UnsupportedArch(format!(
            "{} ({}) is below tominer hardware support floor",
            identity.name, identity.arch_tag
        )));
    }

    let low_memclock = match override_profile {
        Some(LaneProfile::Mem405LowBw) => true,
        Some(LaneProfile::Standard) => false,
        _ => clock.is_low_memclock(),
    };

    match identity.arch {
        GpuArch::CudaSm(sm) => {
            // P1-3: Non-Tensor-Core Turing SKUs (TU116/TU117: GTX 16xx / MX450 / T500 / CMP 30HX)
            // physically lack INT8 Tensor Cores and must route directly to the `dp4a` lane.
            let effective_override = if is_non_tensor_turing_gpu(identity) {
                Some(LaneProfile::VerifiedPtxFallback)
            } else {
                override_profile
            };
            route_nvidia(sm, low_memclock, effective_override)
        }
        GpuArch::AmdGfx {
            major,
            minor,
            stepping,
        } => route_amd(major, minor, stepping, override_profile),
    }
}

fn route_nvidia(
    sm: u16,
    low_memclock: bool,
    override_profile: Option<LaneProfile>,
) -> Result<LaneRoute, HalError> {
    if matches!(override_profile, Some(LaneProfile::VerifiedPtxFallback)) {
        return Ok(nvidia_ptx_route(sm));
    }

    let route = match sm {
        75 => {
            if low_memclock {
                LaneRoute {
                    vendor: Vendor::Nvidia,
                    artifact_id: "nvidia-sm75-gemm-azv3-v1".into(),
                    fallback_artifact_id: Some("nvidia-sm75-gemm-base-v1".into()),
                    target_arch: "sm_75".into(),
                    profile: LaneProfile::Mem405LowBw,
                    requires_extended_selftest: false,
                    enable_l2_persist: false,
                }
            } else {
                LaneRoute {
                    vendor: Vendor::Nvidia,
                    artifact_id: "nvidia-sm75-gemm-base-v1".into(),
                    fallback_artifact_id: None,
                    target_arch: "sm_75".into(),
                    profile: LaneProfile::Standard,
                    requires_extended_selftest: false,
                    enable_l2_persist: false,
                }
            }
        }
        80 => LaneRoute {
            vendor: Vendor::Nvidia,
            artifact_id: "nvidia-sm80-gemm-stock-v1".into(),
            fallback_artifact_id: None,
            target_arch: "sm_80".into(),
            profile: LaneProfile::Standard,
            requires_extended_selftest: false,
            enable_l2_persist: true,
        },
        86 => {
            if low_memclock {
                LaneRoute {
                    vendor: Vendor::Nvidia,
                    artifact_id: "nvidia-sm86-gemm-mem405-v1".into(),
                    fallback_artifact_id: Some("nvidia-sm86-gemm-stock-v1".into()),
                    target_arch: "sm_86".into(),
                    profile: LaneProfile::Mem405LowBw,
                    requires_extended_selftest: false,
                    enable_l2_persist: true,
                }
            } else {
                LaneRoute {
                    vendor: Vendor::Nvidia,
                    artifact_id: "nvidia-sm86-gemm-stock-v1".into(),
                    fallback_artifact_id: None,
                    target_arch: "sm_86".into(),
                    profile: LaneProfile::Standard,
                    requires_extended_selftest: false,
                    enable_l2_persist: true,
                }
            }
        }
        89 => {
            if low_memclock {
                LaneRoute {
                    vendor: Vendor::Nvidia,
                    artifact_id: "nvidia-sm89-gemm-mem405-v1".into(),
                    fallback_artifact_id: Some("nvidia-sm89-gemm-stock-v1".into()),
                    target_arch: "sm_89".into(),
                    profile: LaneProfile::Mem405LowBw,
                    requires_extended_selftest: false,
                    enable_l2_persist: true,
                }
            } else {
                LaneRoute {
                    vendor: Vendor::Nvidia,
                    artifact_id: "nvidia-sm89-gemm-stock-v1".into(),
                    fallback_artifact_id: None,
                    target_arch: "sm_89".into(),
                    profile: LaneProfile::Standard,
                    requires_extended_selftest: false,
                    enable_l2_persist: true,
                }
            }
        }
        90 => LaneRoute {
            vendor: Vendor::Nvidia,
            artifact_id: "nvidia-sm90a-gemm-stock-v1".into(),
            fallback_artifact_id: None,
            target_arch: "sm_90a".into(),
            profile: LaneProfile::Standard,
            requires_extended_selftest: false,
            enable_l2_persist: true,
        },
        100 => LaneRoute {
            vendor: Vendor::Nvidia,
            artifact_id: "nvidia-sm100a-gemm-stock-v1".into(),
            fallback_artifact_id: None,
            target_arch: "sm_100a".into(),
            profile: LaneProfile::Standard,
            requires_extended_selftest: false,
            enable_l2_persist: true,
        },
        103 => LaneRoute {
            vendor: Vendor::Nvidia,
            artifact_id: "nvidia-sm103a-gemm-stock-v1".into(),
            fallback_artifact_id: None,
            target_arch: "sm_103a".into(),
            profile: LaneProfile::Standard,
            requires_extended_selftest: false,
            enable_l2_persist: true,
        },
        120 => {
            if low_memclock {
                LaneRoute {
                    vendor: Vendor::Nvidia,
                    artifact_id: "nvidia-sm120-gemm-mem405-v1".into(),
                    fallback_artifact_id: Some("nvidia-sm120-gemm-stock-v1".into()),
                    target_arch: "sm_120".into(),
                    profile: LaneProfile::Mem405LowBw,
                    requires_extended_selftest: false,
                    enable_l2_persist: true,
                }
            } else {
                LaneRoute {
                    vendor: Vendor::Nvidia,
                    artifact_id: "nvidia-sm120-gemm-stock-v1".into(),
                    fallback_artifact_id: None,
                    target_arch: "sm_120".into(),
                    profile: LaneProfile::Standard,
                    requires_extended_selftest: false,
                    enable_l2_persist: true,
                }
            }
        }
        other if other >= 75 => nvidia_ptx_route(other),
        other => {
            return Err(HalError::UnsupportedArch(format!(
                "NVIDIA sm_{other} below minimum sm_75"
            )))
        }
    };

    Ok(route)
}

fn nvidia_ptx_route(sm: u16) -> LaneRoute {
    let (ptx_arch, fallback_artifact_id) = if sm >= 90 {
        ("compute_90", Some("nvidia-compute_80-gemm-ptx-v1".into()))
    } else if sm >= 89 {
        ("compute_89", Some("nvidia-compute_80-gemm-ptx-v1".into()))
    } else if sm >= 80 {
        ("compute_80", Some("nvidia-compute_75-gemm-ptx-v1".into()))
    } else {
        ("compute_75", None)
    };
    LaneRoute {
        vendor: Vendor::Nvidia,
        artifact_id: format!("nvidia-{ptx_arch}-gemm-ptx-v1"),
        fallback_artifact_id,
        target_arch: ptx_arch.into(),
        profile: LaneProfile::VerifiedPtxFallback,
        requires_extended_selftest: true,
        enable_l2_persist: sm >= 80,
    }
}

fn route_amd(
    major: u8,
    minor: u8,
    stepping: u8,
    override_profile: Option<LaneProfile>,
) -> Result<LaneRoute, HalError> {
    let arch_tag = format!("gfx{major}{minor}{stepping}");

    match (major, minor, stepping) {
        // RDNA2 exact SKUs (RX 6800/6900, RX 6700 XT, RX 6600) -> fallback to gfx10-3-generic
        (10, 3, 0..=2) => {
            if matches!(override_profile, Some(LaneProfile::GenericIsaFallback)) {
                return Ok(amd_rdna2_generic_route());
            }
            Ok(LaneRoute {
                vendor: Vendor::Amd,
                artifact_id: format!("amd-{arch_tag}-gemm-dot4-v1"),
                fallback_artifact_id: Some("amd-gfx10-3-generic-gemm-dot4-v1".into()),
                target_arch: arch_tag,
                profile: LaneProfile::Standard,
                requires_extended_selftest: false,
                enable_l2_persist: false,
            })
        }
        // Unindexed RDNA2 siblings (BC-250, gfx1034, gfx1035, gfx1036) -> generic RDNA2 ISA
        (10, 3, 3..=6) => Ok(amd_rdna2_generic_route()),
        // RDNA3 Wave32 INT8 WMMA
        (11, 0, 0..=3) => Ok(LaneRoute {
            vendor: Vendor::Amd,
            artifact_id: format!("amd-{arch_tag}-gemm-wmma-v1"),
            fallback_artifact_id: None,
            target_arch: arch_tag,
            profile: LaneProfile::Standard,
            requires_extended_selftest: false,
            enable_l2_persist: false,
        }),
        // RDNA4 Wave32 INT8 WMMA
        (12, 0, 0..=1) => Ok(LaneRoute {
            vendor: Vendor::Amd,
            artifact_id: format!("amd-{arch_tag}-gemm-wmma-v1"),
            fallback_artifact_id: None,
            target_arch: arch_tag,
            profile: LaneProfile::Standard,
            requires_extended_selftest: false,
            enable_l2_persist: false,
        }),
        _ => Err(HalError::UnsupportedArch(format!(
            "AMD architecture {arch_tag} is not supported (requires RDNA2 gfx103x, RDNA3 gfx110x, or RDNA4 gfx120x)"
        ))),
    }
}

fn amd_rdna2_generic_route() -> LaneRoute {
    LaneRoute {
        vendor: Vendor::Amd,
        artifact_id: "amd-gfx10-3-generic-gemm-dot4-v1".into(),
        fallback_artifact_id: None,
        target_arch: "gfx10-3-generic".into(),
        profile: LaneProfile::GenericIsaFallback,
        requires_extended_selftest: true,
        enable_l2_persist: false,
    }
}

/// Resolves all available candidates for a supporting role (`Jobprep`, `Challenge`, `VramCheck`,
/// `ClockProbe`) from a verified `.prlkb` bundle in priority order (exact-SKU CUBIN/HSACO first,
/// followed by generic / portable PTX fallback entries).
pub fn resolve_role_candidates<'a>(
    bundle: &'a VerifiedBundle,
    identity: &GpuIdentity,
    role: BundleRole,
) -> Vec<(&'a BundleEntry, &'a [u8], bool)> {
    let mut out: Vec<(&'a BundleEntry, &'a [u8], bool)> = Vec::with_capacity(4);
    let mut push_unique = |entry: &'a BundleEntry, bytes: &'a [u8], is_fallback: bool| {
        if !out.iter().any(|(e, _, _)| e.artifact_id == entry.artifact_id) {
            out.push((entry, bytes, is_fallback));
        }
    };

    // 1. Exact architecture + standard profile
    if let Some((e, bytes)) = bundle.find(identity.vendor, &identity.arch_tag, role, "standard") {
        push_unique(e, bytes, false);
    }
    // 2. Exact architecture, any profile
    for entry in bundle
        .entries()
        .iter()
        .filter(|e| e.vendor == identity.vendor && e.arch == identity.arch_tag && e.role == role)
    {
        if let Ok(bytes) = bundle.payload_for(entry) {
            push_unique(entry, bytes, false);
        }
    }
    // 3. Fallback cascade (RDNA2 -> gfx10-3-generic, NVIDIA -> compute_90/89/80/75 PTX)
    match identity.arch {
        GpuArch::AmdGfx {
            major: 10,
            minor: 3,
            ..
        } => {
            if let Some(entry) = bundle.entries().iter().find(|e| {
                e.vendor == Vendor::Amd && e.arch == "gfx10-3-generic" && e.role == role
            }) {
                if let Ok(bytes) = bundle.payload_for(entry) {
                    push_unique(entry, bytes, true);
                }
            }
        }
        GpuArch::CudaSm(sm) if sm >= 75 => {
            let candidates: &[&str] = if sm >= 90 {
                &["compute_90", "compute_89", "compute_80", "compute_75"]
            } else if sm >= 89 {
                &["compute_89", "compute_80", "compute_75"]
            } else if sm >= 80 {
                &["compute_80", "compute_75"]
            } else {
                &["compute_75"]
            };
            for ptx_arch in candidates {
                if let Some(entry) = bundle
                    .entries()
                    .iter()
                    .find(|e| e.vendor == Vendor::Nvidia && e.arch == *ptx_arch && e.role == role)
                {
                    if let Ok(bytes) = bundle.payload_for(entry) {
                        push_unique(entry, bytes, true);
                    }
                }
            }
        }
        _ => {}
    }
    out
}

/// Resolves a supporting role (`Jobprep`, `Challenge`, `VramCheck`, `ClockProbe`) from a
/// verified `.prlkb` bundle for a given GPU, applying the exact-SKU -> generic fallback cascade.
pub fn resolve_role_entry<'a>(
    bundle: &'a VerifiedBundle,
    identity: &GpuIdentity,
    role: BundleRole,
) -> Option<(&'a BundleEntry, &'a [u8], bool)> {
    resolve_role_candidates(bundle, identity, role)
        .into_iter()
        .next()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::PciBdf;

    fn mock_identity(vendor: Vendor, arch: GpuArch) -> GpuIdentity {
        GpuIdentity {
            vendor,
            backend_ordinal: 0,
            pci_bdf: PciBdf::new(0, 1, 0, 0),
            uuid: "test-uuid".into(),
            name: "Test GPU".into(),
            arch,
            arch_tag: arch.arch_tag(),
            compute_units: 40,
            total_vram_bytes: 12 * 1024 * 1024 * 1024,
            l2_cache_bytes: 64 * 1024 * 1024,
            max_l2_persist_bytes: 48 * 1024 * 1024,
            pci_vendor_device: (0x10de, 0x2704),
        }
    }

    #[test]
    fn nvidia_clock_driven_routing_matrix() {
        let stock = MemoryClockSnapshot {
            actual_mem_mhz: 11_200,
            requested_lock_mhz: None,
            applied_lock_mhz: None,
            actual_core_mhz: 2505,
        };
        let lock405 = MemoryClockSnapshot {
            actual_mem_mhz: 405,
            requested_lock_mhz: Some(405),
            applied_lock_mhz: Some(405),
            actual_core_mhz: 2505,
        };
        let lock810 = MemoryClockSnapshot {
            actual_mem_mhz: 810,
            requested_lock_mhz: Some(810),
            applied_lock_mhz: Some(810),
            actual_core_mhz: 2100,
        };

        // sm_75 base vs azv3
        let r75_stock =
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(75)), stock, None)
                .unwrap();
        assert_eq!(r75_stock.artifact_id, "nvidia-sm75-gemm-base-v1");
        assert_eq!(r75_stock.profile, LaneProfile::Standard);

        let r75_azv3 =
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(75)), lock810, None)
                .unwrap();
        assert_eq!(r75_azv3.artifact_id, "nvidia-sm75-gemm-azv3-v1");
        assert_eq!(r75_azv3.profile, LaneProfile::Mem405LowBw);

        // sm_80 HBM2e
        let r80 =
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(80)), stock, None)
                .unwrap();
        assert_eq!(r80.artifact_id, "nvidia-sm80-gemm-stock-v1");
        assert!(r80.enable_l2_persist);

        // sm_86 stock vs mem405
        let r86_low =
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(86)), lock405, None)
                .unwrap();
        assert_eq!(r86_low.artifact_id, "nvidia-sm86-gemm-mem405-v1");

        // sm_89 RTX 4080 stock vs mem405
        let r89_stock =
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(89)), stock, None)
                .unwrap();
        assert_eq!(r89_stock.artifact_id, "nvidia-sm89-gemm-stock-v1");
        assert!(r89_stock.enable_l2_persist);

        let r89_405 =
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(89)), lock405, None)
                .unwrap();
        assert_eq!(r89_405.artifact_id, "nvidia-sm89-gemm-mem405-v1");
        assert_eq!(r89_405.profile, LaneProfile::Mem405LowBw);
        assert!(r89_405.enable_l2_persist);

        // sm_90 / 100 / 103
        assert_eq!(
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(90)), stock, None)
                .unwrap()
                .artifact_id,
            "nvidia-sm90a-gemm-stock-v1"
        );
        assert_eq!(
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(100)), stock, None)
                .unwrap()
                .artifact_id,
            "nvidia-sm100a-gemm-stock-v1"
        );
        assert_eq!(
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(103)), stock, None)
                .unwrap()
                .artifact_id,
            "nvidia-sm103a-gemm-stock-v1"
        );

        // sm_120 stock vs mem405
        assert_eq!(
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(120)), lock405, None)
                .unwrap()
                .artifact_id,
            "nvidia-sm120-gemm-mem405-v1"
        );

        // Future sm_130 -> verified PTX fallback
        let r130 =
            select_gemm_route(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(130)), stock, None)
                .unwrap();
        assert_eq!(r130.profile, LaneProfile::VerifiedPtxFallback);
        assert!(r130.requires_extended_selftest);
    }

    #[test]
    fn amd_rdna2_rdna3_rdna4_routing_matrix() {
        let clock = MemoryClockSnapshot::default();

        let rx6700xt = select_gemm_route(
            &mock_identity(
                Vendor::Amd,
                GpuArch::AmdGfx {
                    major: 10,
                    minor: 3,
                    stepping: 1,
                },
            ),
            clock,
            None,
        )
        .unwrap();
        assert_eq!(rx6700xt.artifact_id, "amd-gfx1031-gemm-dot4-v1");
        assert_eq!(
            rx6700xt.fallback_artifact_id.as_deref(),
            Some("amd-gfx10-3-generic-gemm-dot4-v1")
        );
        assert!(!rx6700xt.requires_extended_selftest);

        // Unindexed RDNA2 sibling (BC-250 / gfx1034) -> generic ISA + extended selftest
        let bc250 = select_gemm_route(
            &mock_identity(
                Vendor::Amd,
                GpuArch::AmdGfx {
                    major: 10,
                    minor: 3,
                    stepping: 4,
                },
            ),
            clock,
            None,
        )
        .unwrap();
        assert_eq!(bc250.artifact_id, "amd-gfx10-3-generic-gemm-dot4-v1");
        assert_eq!(bc250.profile, LaneProfile::GenericIsaFallback);
        assert!(bc250.requires_extended_selftest);

        // RDNA3 & RDNA4 WMMA
        let rdna3 = select_gemm_route(
            &mock_identity(
                Vendor::Amd,
                GpuArch::AmdGfx {
                    major: 11,
                    minor: 0,
                    stepping: 0,
                },
            ),
            clock,
            None,
        )
        .unwrap();
        assert_eq!(rdna3.artifact_id, "amd-gfx1100-gemm-wmma-v1");

        let rdna4 = select_gemm_route(
            &mock_identity(
                Vendor::Amd,
                GpuArch::AmdGfx {
                    major: 12,
                    minor: 0,
                    stepping: 1,
                },
            ),
            clock,
            None,
        )
        .unwrap();
        assert_eq!(rdna4.artifact_id, "amd-gfx1201-gemm-wmma-v1");
    }

    #[test]
    fn non_tensor_turing_routes_directly_to_dp4a_and_specialized_hints_match() {
        let stock = MemoryClockSnapshot::default();
        // GTX 1660 Super (TU116 0x21C4) -> direct dp4a lane
        let mut gtx1660s = mock_identity(Vendor::Nvidia, GpuArch::CudaSm(75));
        gtx1660s.pci_vendor_device = (0x10de, 0x21C4);
        let r_dp4a = select_gemm_route(&gtx1660s, stock, None).unwrap();
        assert_eq!(r_dp4a.artifact_id, "nvidia-compute_75-gemm-ptx-v1");
        assert_eq!(r_dp4a.profile, LaneProfile::VerifiedPtxFallback);
        assert!(r_dp4a.requires_extended_selftest);
        let h_dp4a = specialized_lane_hint(&gtx1660s);
        assert_eq!(h_dp4a.kind, SpecializedDispatchKind::CudaTuringDp4a);
        assert!(h_dp4a.is_non_tensor_turing_dp4a);

        // RTX 2060 (TU106 0x1F08) -> Tensor Core Turing compact lane
        let mut rtx2060 = mock_identity(Vendor::Nvidia, GpuArch::CudaSm(75));
        rtx2060.pci_vendor_device = (0x10de, 0x1F08);
        let r_tc = select_gemm_route(&rtx2060, stock, None).unwrap();
        assert_eq!(r_tc.artifact_id, "nvidia-sm75-gemm-base-v1");
        assert_eq!(
            specialized_lane_hint(&rtx2060).kind,
            SpecializedDispatchKind::CudaTuringCompact
        );

        // sm_86 / sm_89 / sm_120 -> compact128 hints (with compute_120a PTX on sm_120)
        for (sm, expected_id, expected_ptx) in [
            (86u16, "cuda-sm86-compact128-v1", None),
            (89u16, "cuda-sm89-compact128-v1", None),
            (
                120u16,
                "cuda-sm120-compact128-v1",
                Some("cuda-ptx-compute120-compact128-v1"),
            ),
        ] {
            let h = specialized_lane_hint(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(sm)));
            assert_eq!(h.kind, SpecializedDispatchKind::CudaCompact128);
            assert_eq!(h.compact128_artifact_id.as_deref(), Some(expected_id));
            assert_eq!(h.compact128_ptx_artifact_id.as_deref(), expected_ptx);
            assert_eq!(
                h.compact128_fallback_id.as_deref(),
                Some("cuda-ptx-compute80-compact128-v1")
            );
        }

        // sm_80 / sm_90 -> compact128 via compute_80 PTX (sm_90 retains prefers_tma for dense fallback)
        let h80 = specialized_lane_hint(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(80)));
        assert_eq!(h80.kind, SpecializedDispatchKind::CudaCompact128);
        assert_eq!(
            h80.compact128_fallback_id.as_deref(),
            Some("cuda-ptx-compute80-compact128-v1")
        );
        assert!(!h80.prefers_tma);

        let h90 = specialized_lane_hint(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(90)));
        assert_eq!(h90.kind, SpecializedDispatchKind::CudaCompact128);
        assert!(h90.prefers_tma);
        assert_eq!(
            h90.compact128_fallback_id.as_deref(),
            Some("cuda-ptx-compute80-compact128-v1")
        );

        // sm_100 / sm_103 -> compact128 via compute_80 PTX (retains prefers_tma for dense fallback)
        for sm in [100u16, 103u16] {
            let h = specialized_lane_hint(&mock_identity(Vendor::Nvidia, GpuArch::CudaSm(sm)));
            assert_eq!(h.kind, SpecializedDispatchKind::CudaCompact128);
            assert!(h.prefers_tma);
            assert_eq!(
                h.compact128_fallback_id.as_deref(),
                Some("cuda-ptx-compute80-compact128-v1")
            );
        }

        // AMD RDNA2 basis-gather & RDNA4 variants
        let h_rdna2 = specialized_lane_hint(&mock_identity(
            Vendor::Amd,
            GpuArch::AmdGfx {
                major: 10,
                minor: 3,
                stepping: 1,
            },
        ));
        assert_eq!(h_rdna2.kind, SpecializedDispatchKind::HipRdna2BasisGather);
        assert!(h_rdna2.supports_rdna2_basis_gather);

        let h_rdna4 = specialized_lane_hint(&mock_identity(
            Vendor::Amd,
            GpuArch::AmdGfx {
                major: 12,
                minor: 0,
                stepping: 0,
            },
        ));
        assert_eq!(h_rdna4.kind, SpecializedDispatchKind::HipRdna4Variants);
        assert!(h_rdna4.supports_rdna4_variants);
    }

    #[test]
    fn non_tensor_turing_sku_name_fallback_routes_dp4a_when_pci_id_zero() {
        let stock = MemoryClockSnapshot::default();
        for name in [
            "NVIDIA GeForce GTX 1660 SUPER",
            "NVIDIA GeForce GTX 1650 Ti",
            "NVIDIA GeForce MX450",
            "NVIDIA T400",
            "NVIDIA T600",
            "Quadro T1000",
            "NVIDIA T1200 Laptop GPU",
            "Quadro T2000 with Max-Q Design",
            "NVIDIA CMP 30HX",
        ] {
            let mut id = mock_identity(Vendor::Nvidia, GpuArch::CudaSm(75));
            id.pci_vendor_device = (0x10de, 0);
            id.name = name.into();
            assert!(
                is_non_tensor_turing_gpu(&id),
                "expected '{name}' with pci_device_id=0 to classify as non-Tensor Turing"
            );
            let route = select_gemm_route(&id, stock, None).unwrap();
            assert_eq!(route.artifact_id, "nvidia-compute_75-gemm-ptx-v1");
            assert_eq!(route.profile, LaneProfile::VerifiedPtxFallback);
            assert_eq!(
                specialized_lane_hint(&id).kind,
                SpecializedDispatchKind::CudaTuringDp4a
            );
        }

        // Tensor-Core Turing cards must NOT be misclassified when pci_device_id == 0.
        for name in [
            "NVIDIA GeForce RTX 2060",
            "NVIDIA GeForce RTX 2080 Ti",
            "Tesla T4",
            "Quadro RTX 4000",
        ] {
            let mut id = mock_identity(Vendor::Nvidia, GpuArch::CudaSm(75));
            id.pci_vendor_device = (0x10de, 0);
            id.name = name.into();
            assert!(
                !is_non_tensor_turing_gpu(&id),
                "Tensor-Core Turing '{name}' must NOT match non-Tensor fallback"
            );
            let route = select_gemm_route(&id, stock, None).unwrap();
            assert_eq!(route.artifact_id, "nvidia-sm75-gemm-base-v1");
            assert_eq!(
                specialized_lane_hint(&id).kind,
                SpecializedDispatchKind::CudaTuringCompact
            );
        }
    }
}
