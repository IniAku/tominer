//! Clock-driven kernel lane router for NVIDIA (`sm_75..120` + PTX) and AMD (`gfx103x..120x`).
//!
//! Implements the deterministic routing matrix from Doc 03 §7.1.

use crate::bundle::{BundleEntry, BundleRole, VerifiedBundle};
use crate::device::{GpuArch, GpuIdentity, LaneProfile, MemoryClockSnapshot, Vendor};
use crate::error::HalError;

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
        GpuArch::CudaSm(sm) => route_nvidia(sm, low_memclock, override_profile),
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

/// Resolves a supporting role (`Jobprep`, `Challenge`, `VramCheck`, `ClockProbe`) from a
/// verified `.prlkb` bundle for a given GPU, applying the exact-SKU -> generic fallback cascade.
pub fn resolve_role_entry<'a>(
    bundle: &'a VerifiedBundle,
    identity: &GpuIdentity,
    role: BundleRole,
) -> Option<(&'a BundleEntry, &'a [u8], bool)> {
    // 1. Exact architecture + standard profile
    if let Some((e, bytes)) = bundle.find(identity.vendor, &identity.arch_tag, role, "standard") {
        return Some((e, bytes, false));
    }
    // 2. Exact architecture, any profile
    if let Some(entry) = bundle
        .entries()
        .iter()
        .find(|e| e.vendor == identity.vendor && e.arch == identity.arch_tag && e.role == role)
    {
        if let Ok(bytes) = bundle.payload_for(entry) {
            return Some((entry, bytes, false));
        }
    }
    // 3. Fallback cascade (RDNA2 -> gfx10-3-generic, NVIDIA -> compute_80/75 PTX)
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
                    return Some((entry, bytes, true));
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
                        return Some((entry, bytes, true));
                    }
                }
            }
        }
        _ => {}
    }
    None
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
}
