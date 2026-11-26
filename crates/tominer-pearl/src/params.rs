//! PearlHash / NoisyGEMM geometry validation and qualified pool profiles.

use tominer_core::protocol::{PearlMiningConfig, PearlMiningParams, ProtocolError};
use tominer_hal::{GpuArch, PearlGeometry};

/// Minimum VRAM headroom reserved for the driver, display server, and pinned host/graph staging
/// when running `vram-guard` auto-geometry selection (`512 MiB`).
pub const VRAM_GUARD_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// Constant zero-seed prefix region length (`8,192 B` = `8 * 1,024 B` BLAKE3 chunks).
pub const ZERO_SEED_REGION_BYTES: usize = 8_192;

/// Native BLAKE3 leaf chunk granularity (`1,024 B`).
pub const MERKLE_CHUNK_BYTES: usize = 1_024;

/// Number of `1,024 B` chunks in the `8,192 B` zero-seed prefix region.
pub const ZERO_SEED_CHUNKS: usize = ZERO_SEED_REGION_BYTES / MERKLE_CHUNK_BYTES;

/// Sole protocol-qualified rank (`rank == 128`).
pub const PEARL_RANK: u32 = 128;

/// Maximum qualified K reduction depth (`PAD4` ceiling).
pub const PEARL_MAX_K: u32 = 65_536;

/// Named qualified PearlHash pool geometry profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QualifiedProfile {
    /// Canonical default architecture (`4097 x 32768 x 4096`, `h=16, w=16`).
    DefaultArch,
    /// Deep-K strided `16x12` compact128 geometry (`m=5121`, `searchM=5120`, `N=261120`, `K=32768`, `h=16, w=12`).
    Gen16x12,
    /// Deep-K Turing (`sm_75`) strided `16x8` compact128 geometry (`m=5121`, `searchM=5120`, `N=262144`, `K=32768`, `h=16, w=8`).
    Turing16x8,
    /// Deep-K RDNA2 strided `8x16` basis-resident geometry (`m=4097`, `searchM=4096`, `N=65536`, `K=32768`, `h=8, w=16`).
    /// Keeps identical `8.796 T MACs/nonce` (`~391 ms/step` on RX 6700 XT) as `Main8192` while
    /// cutting `U_B` VRAM 4x (`8 MiB` vs `32 MiB`, fitting inside even 16–32 MiB Infinity Cache)
    /// and amortizing epilogue/prologue 4x (`+0.55%` throughput, `-0.6 W` power).
    Rdna2Deep32k,
    /// Standard mainnet K=8192 (`m=4097`, `searchM=4096`, `N=262144`, `K=8192`, `h=8, w=16`).
    Main8192,
    /// Fast-turn K=4096 (`m=4097`, `searchM=4096`, `N=262144`, `K=4096`, `h=8, w=16`).
    Main4096,
    /// PAD4 `h=8, w=32` profile (`4097 x 65536 x 8192`).
    Pad4,
    /// Compact deterministic self-test geometry (`129 x 256 x 2048`, `h=16, w=16`).
    SelfTestCompact,
}

impl QualifiedProfile {
    /// Returns the canonical `PearlMiningParams` for this profile.
    pub const fn params(self) -> PearlMiningParams {
        match self {
            Self::DefaultArch => PearlMiningParams::default_arch(),
            Self::Gen16x12 => PearlMiningParams {
                m: 5_121,
                n: 261_120,
                k: 32_768,
                rank: PEARL_RANK,
                rows_pattern: 16,
                cols_pattern: 12,
            },
            Self::Turing16x8 => PearlMiningParams {
                m: 5_121,
                n: 262_144,
                k: 32_768,
                rank: PEARL_RANK,
                rows_pattern: 16,
                cols_pattern: 8,
            },
            Self::Rdna2Deep32k => PearlMiningParams {
                m: 4_097,
                n: 65_536,
                k: 32_768,
                rank: PEARL_RANK,
                rows_pattern: 8,
                cols_pattern: 16,
            },
            Self::Main8192 => PearlMiningParams {
                m: 4_097,
                n: 262_144,
                k: 8_192,
                rank: PEARL_RANK,
                rows_pattern: 8,
                cols_pattern: 16,
            },
            Self::Main4096 => PearlMiningParams {
                m: 4_097,
                n: 262_144,
                k: 4_096,
                rank: PEARL_RANK,
                rows_pattern: 8,
                cols_pattern: 16,
            },
            Self::Pad4 => PearlMiningParams {
                m: 4_097,
                n: 65_536,
                k: 8_192,
                rank: PEARL_RANK,
                rows_pattern: 8,
                cols_pattern: 32,
            },
            Self::SelfTestCompact => PearlMiningParams {
                m: 129,
                n: 256,
                k: 2_048,
                rank: PEARL_RANK,
                rows_pattern: 16,
                cols_pattern: 16,
            },
        }
    }

    /// Searchable row count `0..search_m()` (multiple of `rows_pattern`, keeping row `m - 1` disjoint).
    pub const fn search_m(self) -> u32 {
        self.params().search_m()
    }

    /// Returns the full [`PearlMiningConfig`] including canonical strided pattern specs for
    /// [`Self::Gen16x12`] and [`Self::Rdna2Deep32k`], and contiguous defaults for all other profiles.
    pub fn mining_config(self) -> PearlMiningConfig {
        let p = self.params();
        match self {
            Self::Gen16x12 => PearlMiningConfig::with_strided_16x12(p),
            Self::Turing16x8 => PearlMiningConfig::with_strided_turing_16x8(p),
            Self::Rdna2Deep32k => PearlMiningConfig::with_strided_rdna2_8x16(p),
            _ => PearlMiningConfig::from_params(p),
        }
    }
}

/// Output of `vram-guard` per-GPU geometry selection ([`select_auto_geometry`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoGeometrySelection {
    pub config: PearlMiningConfig,
    pub compact128: bool,
    pub estimated_vram_bytes: u64,
    pub effective_budget_bytes: u64,
}

impl AutoGeometrySelection {
    /// Returns the scalar [`PearlMiningParams`] of the selected geometry.
    pub const fn params(&self) -> PearlMiningParams {
        self.config.params
    }
}

/// Estimates total GPU VRAM footprint (basis/dense matrices + streaming Merkle buffers) for
/// `params` under either `compact128` basis storage or dense `A`/`B_T` materialization.
pub const fn estimate_vram_bytes(params: &PearlMiningParams, compact128: bool) -> u64 {
    let search_m = params.search_m() as u64;
    let n = params.n as u64;
    let k = params.k as u64;
    let rank = params.rank as u64;

    if compact128 {
        // U_B (N * 128) + up to 4 in-flight nonce U_A slots + pair tables/schedules + bounded 64 MiB
        // streaming Merkle workspace (48 MiB on smaller K).
        let u_b = n.saturating_mul(rank);
        let u_a_slots = 4u64.saturating_mul(search_m).saturating_mul(rank);
        let pair_tables = 16u64.saturating_mul(k);
        let merkle_stream_ws = if k >= 16_384 {
            64 * 1024 * 1024
        } else {
            32 * 1024 * 1024
        };
        u_b.saturating_add(u_a_slots)
            .saturating_add(pair_tables)
            .saturating_add(merkle_stream_ws)
    } else {
        // Dense noise_a (search_m * K) + noise_b_t (N * K) + 2x leaf CV folding buffer + 16 MiB overhead.
        let noise_a = search_m.saturating_mul(k);
        let noise_b_t = n.saturating_mul(k);
        let a_leaves = a_leaf_count(params);
        let b_leaves = b_leaf_count(params);
        let max_leaves = if a_leaves > b_leaves {
            a_leaves
        } else {
            b_leaves
        };
        let merkle_buf = max_leaves.saturating_mul(64);
        noise_a
            .saturating_add(noise_b_t)
            .saturating_add(merkle_buf)
            .saturating_add(16 * 1024 * 1024)
    }
}

/// Computes effective VRAM budget in bytes after reserving `VRAM_GUARD_HEADROOM_BYTES` (`512 MiB`)
/// and capping by optional user `--vram-budget` (`MiB`).
pub const fn effective_vram_budget_bytes(
    free_vram_bytes: u64,
    vram_budget_mib: Option<u64>,
) -> u64 {
    let free_after_headroom = free_vram_bytes.saturating_sub(VRAM_GUARD_HEADROOM_BYTES);
    match vram_budget_mib {
        Some(mib) => {
            let user_cap = mib.saturating_mul(1024 * 1024);
            if free_after_headroom < user_cap {
                free_after_headroom
            } else {
                user_cap
            }
        }
        None => free_after_headroom,
    }
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

const fn lcm_u32(a: u32, b: u32) -> u32 {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd_u32(a, b)).saturating_mul(b)
    }
}

fn try_scale_n_to_fit(
    mut base: PearlMiningParams,
    n_min: u32,
    compact128: bool,
    budget: u64,
) -> Option<(PearlMiningParams, u64)> {
    let step = lcm_u32(256, base.cols_pattern).max(256);
    // Walk downward monotonically from base.n to n_min keeping divisibility by lcm(256, cols_pattern).
    let mut n = (base.n / step) * step;
    while n >= n_min.max(step) {
        base.n = n;
        if base.validate().is_ok() {
            let est = estimate_vram_bytes(&base, compact128);
            if est <= budget {
                return Some((base, est));
            }
        }
        if n == step || n <= n_min {
            break;
        }
        n = n.saturating_sub(step);
    }
    None
}

/// Scales `N` downward in 256-col steps for RDNA3/4 fused packed-WMMA (`prl_hip_gen_pack_b_*`),
/// which generates `b_packed` directly (`N * K` bytes, zero intermediate `noise_b_t`) plus
/// double-buffered `a_packed` (`2 * search_m * K`) and Merkle leaf workspace (`~2.2 GiB` peak on `Main8192`).
fn try_scale_n_to_fit_wmma_packed(
    mut base: PearlMiningParams,
    n_min: u32,
    budget: u64,
) -> Option<(PearlMiningParams, u64)> {
    let step = lcm_u32(256, base.cols_pattern).max(256);
    let mut n = (base.n / step) * step;
    while n >= n_min.max(step) {
        base.n = n;
        if base.validate().is_ok() {
            let est = estimate_vram_bytes(&base, false)
                .saturating_add((base.search_m() as u64).saturating_mul(base.k as u64));
            if est <= budget {
                return Some((base, est));
            }
        }
        if n == step || n <= n_min {
            break;
        }
        n = n.saturating_sub(step);
    }
    None
}

/// `vram-guard` auto-geometry selector per spec §4 `P0-2`.
///
/// When the pool has not pushed `pearl.set_mining_params`, selects the highest-efficiency qualified
/// `(M, N, K, rows_pattern, cols_pattern)` geometry for `(arch, free_vram_bytes, vram_budget_mib,
/// has_compact128_lane)` after reserving `512 MiB` driver/display headroom.
pub fn select_auto_geometry(
    arch: GpuArch,
    free_vram_bytes: u64,
    vram_budget_mib: Option<u64>,
    has_compact128_lane: bool,
) -> AutoGeometrySelection {
    let budget = effective_vram_budget_bytes(free_vram_bytes, vram_budget_mib);

    match arch {
        GpuArch::CudaSm(75) if has_compact128_lane => {
            // Turing (`sm_75`) Tensor Core `compact128` (`128x256` CTA, `60 KiB` SMEM, strided
            // `16x8`, `base_fill=+63`), cutting RTX 20 VRAM from ~2.2 GiB dense to ~34 MiB basis.
            let preferred = QualifiedProfile::Turing16x8.params();
            if let Some((params, est)) = try_scale_n_to_fit(preferred, 256, true, budget) {
                return AutoGeometrySelection {
                    config: PearlMiningConfig::with_strided_turing_16x8(params),
                    compact128: true,
                    estimated_vram_bytes: est,
                    effective_budget_bytes: budget,
                };
            }
            select_standard_fallback(budget)
        }
        GpuArch::CudaSm(sm) if has_compact128_lane && sm >= 80 => {
            // Step 384 (strided 16x12 period) & 256 -> lcm(384, 256) = 768.
            // Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell
            // (`sm_100`/`sm_103`/`sm >= 120`) share `mma.sync.aligned.m16n8k32.s8`,
            // cutting steady-state app VRAM from ~2.2 GiB dense to ~34 MiB basis-resident.
            let preferred = QualifiedProfile::Gen16x12.params();
            if let Some((params, est)) = try_scale_n_to_fit(preferred, 768, true, budget) {
                return AutoGeometrySelection {
                    config: PearlMiningConfig::with_strided_16x12(params),
                    compact128: true,
                    estimated_vram_bytes: est,
                    effective_budget_bytes: budget,
                };
            }
            // Fallback to Main8192 -> DefaultArch -> SelfTestCompact when budget is extreme.
            select_standard_fallback(budget)
        }
        GpuArch::CudaSm(sm) if sm == 90 || sm == 100 || sm == 103 => {
            // TMA 2x64 lane (`DenseMacroTile`): try 393216 first, then scale N down in 256-col
            // steps using dense VRAM estimates (`compact128 = false`).
            let tma_wide = PearlMiningParams {
                m: 4_097,
                n: 393_216,
                k: 4_096,
                rank: PEARL_RANK,
                rows_pattern: 2,
                cols_pattern: 64,
            };
            if let Some((params, est)) = try_scale_n_to_fit(tma_wide, 32_768, false, budget) {
                return AutoGeometrySelection {
                    config: PearlMiningConfig::from_params(params),
                    compact128: false,
                    estimated_vram_bytes: est,
                    effective_budget_bytes: budget,
                };
            }
            select_standard_fallback(budget)
        }
        GpuArch::AmdGfx {
            major: 10,
            minor: 3,
            ..
        } => {
            // RDNA2 (`gfx103x`): when basis-capable (`has_compact128_lane == true`), prefer
            // `Rdna2Deep32k` (`4097 x 65536 x 32768`, strided `8x16`, `base_fill=63`): identical
            // `8.796 T MACs/nonce` (`~391 ms/step`) as `Main8192`, 4x smaller `U_B` (`8 MiB` vs
            // `32 MiB`, fitting 100% inside even RX 6500 XT / RX 6600 Infinity Cache), ~14 MiB
            // total live app VRAM, and +0.55% higher throughput from 4x K-epilogue amortization.
            if has_compact128_lane {
                let deep = QualifiedProfile::Rdna2Deep32k.params();
                if let Some((params, est)) = try_scale_n_to_fit(deep, 256, true, budget) {
                    return AutoGeometrySelection {
                        config: PearlMiningConfig::with_strided_rdna2_8x16(params),
                        compact128: true,
                        estimated_vram_bytes: est,
                        effective_budget_bytes: budget,
                    };
                }
            }
            let preferred = QualifiedProfile::Main8192.params();
            if let Some((params, est)) = try_scale_n_to_fit(preferred, 256, false, budget) {
                return AutoGeometrySelection {
                    config: PearlMiningConfig::with_strided_rdna2_8x16(params),
                    compact128: false,
                    estimated_vram_bytes: est,
                    effective_budget_bytes: budget,
                };
            }
            select_standard_fallback(budget)
        }
        GpuArch::AmdGfx { major: 11, .. } => {
            // RDNA3 (`gfx11xx`): when basis-resident rank-128 WMMA is available, select
            // `Rdna2Deep32k` (`4097 x 65536 x 32768`, `8x16`, `base_fill=+63`): `U_B = 8 MiB`
            // (fits 100% inside Infinity Cache -> frees ~25-30 W GDDR6 board power for higher
            // core clocks and slashes total VRAM from ~2.2 GiB to <150 MiB).
            if has_compact128_lane {
                let deep = QualifiedProfile::Rdna2Deep32k.params();
                if let Some((params, est)) = try_scale_n_to_fit(deep, 256, true, budget) {
                    return AutoGeometrySelection {
                        config: PearlMiningConfig::with_strided_rdna3_8x16(params),
                        compact128: true,
                        estimated_vram_bytes: est,
                        effective_budget_bytes: budget,
                    };
                }
            }
            // Fallback to packed-WMMA `Main8192` when basis-resident lane is absent.
            let preferred = QualifiedProfile::Main8192.params();
            if let Some((params, est)) = try_scale_n_to_fit_wmma_packed(preferred, 256, budget) {
                return AutoGeometrySelection {
                    config: PearlMiningConfig::with_strided_rdna3_8x16(params),
                    compact128: false,
                    estimated_vram_bytes: est,
                    effective_budget_bytes: budget,
                };
            }
            select_standard_fallback(budget)
        }
        GpuArch::AmdGfx { major: 12, .. } => {
            // RDNA4 (`gfx12xx`): when basis-resident Wave64 rank-128 WMMA is available, select
            // `Rdna2Deep32k` (`4097 x 65536 x 32768`, `search_m % 256 == 0`, `n % 256 == 0`,
            // `k % 128 == 0`, `8x16`, `base_fill=+63`): `U_B = 8 MiB`, `<150 MiB` total VRAM.
            if has_compact128_lane {
                let deep = QualifiedProfile::Rdna2Deep32k.params();
                if let Some((params, est)) = try_scale_n_to_fit(deep, 256, true, budget) {
                    return AutoGeometrySelection {
                        config: PearlMiningConfig::with_strided_rdna4_8x16(params),
                        compact128: true,
                        estimated_vram_bytes: est,
                        effective_budget_bytes: budget,
                    };
                }
            }
            // Fallback to packed-WMMA `Main8192` when basis-resident lane is absent.
            let preferred = QualifiedProfile::Main8192.params();
            if let Some((params, est)) = try_scale_n_to_fit_wmma_packed(preferred, 256, budget) {
                return AutoGeometrySelection {
                    config: PearlMiningConfig::with_strided_rdna4_8x16(params),
                    compact128: false,
                    estimated_vram_bytes: est,
                    effective_budget_bytes: budget,
                };
            }
            select_standard_fallback(budget)
        }
        _ => select_standard_fallback(budget),
    }
}

fn select_standard_fallback(budget: u64) -> AutoGeometrySelection {
    let candidates = [
        QualifiedProfile::Main8192.params(),
        QualifiedProfile::DefaultArch.params(),
        QualifiedProfile::SelfTestCompact.params(),
    ];
    for base in candidates {
        let min_n = if base.n >= 32_768 { 16_384 } else { 256 };
        if let Some((params, est)) = try_scale_n_to_fit(base, min_n, false, budget) {
            return AutoGeometrySelection {
                config: PearlMiningConfig::from_params(params),
                compact128: false,
                estimated_vram_bytes: est,
                effective_budget_bytes: budget,
            };
        }
    }
    let fallback = QualifiedProfile::SelfTestCompact.params();
    AutoGeometrySelection {
        config: PearlMiningConfig::from_params(fallback),
        compact128: false,
        estimated_vram_bytes: estimate_vram_bytes(&fallback, false),
        effective_budget_bytes: budget,
    }
}

/// Validates `PearlMiningParams` fail-fast before GPU dispatch or CPU verification.
pub fn validate_params(params: &PearlMiningParams) -> Result<(), ProtocolError> {
    params.validate()?;
    let search_m = params.search_m();
    if search_m == 0 || search_m % params.rows_pattern != 0 || params.n % params.cols_pattern != 0 {
        return Err(ProtocolError::InvalidMiningParams {
            reason: format!(
                "searchable geometry {}x{} not divisible by tile {}x{}",
                search_m, params.n, params.rows_pattern, params.cols_pattern
            ),
        });
    }
    Ok(())
}

/// Converts validated `PearlMiningParams` into `tominer_hal::PearlGeometry`.
pub const fn to_hal_geometry(params: &PearlMiningParams) -> PearlGeometry {
    PearlGeometry {
        m: params.m,
        n: params.n,
        k: params.k,
        rank: params.rank,
        tile_h: params.rows_pattern,
        tile_w: params.cols_pattern,
    }
}

/// Number of `1,024 B` Merkle leaves in matrix `A` (`ceil(m * k / 1024)`).
pub const fn a_leaf_count(params: &PearlMiningParams) -> u64 {
    (params.m as u64)
        .saturating_mul(params.k as u64)
        .div_ceil(MERKLE_CHUNK_BYTES as u64)
}

/// Number of `1,024 B` Merkle leaves in transposed matrix `B_T` (`ceil(n * k / 1024)`).
pub const fn b_leaf_count(params: &PearlMiningParams) -> u64 {
    (params.n as u64)
        .saturating_mul(params.k as u64)
        .div_ceil(MERKLE_CHUNK_BYTES as u64)
}

/// Leaf index inside row `m - 1` dedicated to encoding the 64-bit nonce.
pub const fn nonce_leaf_index(params: &PearlMiningParams) -> u64 {
    ((params.m.saturating_sub(1)) as u64)
        .saturating_mul(params.k as u64)
        .div_ceil(MERKLE_CHUNK_BYTES as u64)
}

/// Number of `1,024 B` leaves in rank-128 factor `U_B` (`ceil(k * 128 / 1024)`).
pub const fn u_b_leaf_count(params: &PearlMiningParams) -> u64 {
    (params.k as u64)
        .saturating_mul(params.rank as u64)
        .div_ceil(MERKLE_CHUNK_BYTES as u64)
}

/// Number of `1,024 B` leaves in rank-128 factor `V_B` (`ceil(128 * n / 1024)`).
pub const fn v_b_leaf_count(params: &PearlMiningParams) -> u64 {
    (params.rank as u64)
        .saturating_mul(params.n as u64)
        .div_ceil(MERKLE_CHUNK_BYTES as u64)
}

/// Returns total number of searched tiles `(search_m / tile_h) * (n / tile_w)`.
pub const fn tiles_per_nonce(params: &PearlMiningParams) -> u64 {
    ((params.search_m() / params.rows_pattern) as u64) * ((params.n / params.cols_pattern) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_qualified_profiles_validate() {
        for profile in [
            QualifiedProfile::DefaultArch,
            QualifiedProfile::Gen16x12,
            QualifiedProfile::Rdna2Deep32k,
            QualifiedProfile::Main8192,
            QualifiedProfile::Main4096,
            QualifiedProfile::Pad4,
            QualifiedProfile::SelfTestCompact,
        ] {
            let p = profile.params();
            validate_params(&p).expect("qualified profile must validate");
            assert!(profile.search_m() < p.m);
            assert!(nonce_leaf_index(&p) < a_leaf_count(&p));
            assert!(a_leaf_count(&p) > 0);
            assert!(b_leaf_count(&p) > 0);
        }
        let gen16 = QualifiedProfile::Gen16x12.params();
        assert_eq!(gen16.rows_pattern, 16);
        assert_eq!(gen16.cols_pattern, 12);
        let cfg16 = QualifiedProfile::Gen16x12.mining_config();
        assert!(cfg16.validate().is_ok());
        assert!(cfg16.rows_pattern_spec.is_some());
        assert!(cfg16.cols_pattern_spec.is_some());
    }

    #[test]
    fn vram_guard_auto_geometry_selection_fits_profiles_and_scales_budget() {
        // sm_80 (A100) and sm_90 (H100) with compact128 route to Gen16x12 strided 16x12 (< 120 MiB VRAM).
        for sm in [80u16, 86, 89, 90, 120] {
            let sel = select_auto_geometry(GpuArch::CudaSm(sm), 12 * 1024 * 1024 * 1024, None, true);
            assert_eq!(
                sel.params(),
                QualifiedProfile::Gen16x12.params(),
                "sm_{sm} with compact128 must select Gen16x12"
            );
            assert!(sel.compact128, "sm_{sm} must set compact128=true");
            assert!(
                sel.estimated_vram_bytes < 120 * 1024 * 1024,
                "sm_{sm} compact128 estimate must be < 120 MiB"
            );
            assert!(sel.config.rows_pattern_spec.is_some());
            assert!(sel.config.cols_pattern_spec.is_some());
        }

        // sm_90 TMA lane picks 2x64 wide profile on large VRAM when compact128 is absent.
        let h100 = select_auto_geometry(GpuArch::CudaSm(90), 24 * 1024 * 1024 * 1024, None, false);
        assert_eq!(h100.params().rows_pattern, 2);
        assert_eq!(h100.params().cols_pattern, 64);
        assert_eq!(h100.params().n, 393_216);
        assert!(!h100.compact128);

        // sm_80 without compact128 falls back cleanly to standard dense profile.
        let a100_dense =
            select_auto_geometry(GpuArch::CudaSm(80), 40 * 1024 * 1024 * 1024, None, false);
        assert_eq!(a100_dense.params(), QualifiedProfile::Main8192.params());
        assert!(!a100_dense.compact128);

        // AMD RDNA2 (RX 6700 XT, 12 GiB) basis-capable selects Rdna2Deep32k + RDNA2 strided 8x16 (~74 MiB est, ~14 MiB live).
        let rx6700xt_basis = select_auto_geometry(
            GpuArch::AmdGfx {
                major: 10,
                minor: 3,
                stepping: 1,
            },
            12 * 1024 * 1024 * 1024,
            None,
            true,
        );
        assert_eq!(
            rx6700xt_basis.params(),
            QualifiedProfile::Rdna2Deep32k.params()
        );
        assert!(rx6700xt_basis.compact128);
        assert!(rx6700xt_basis.config.is_strided_rdna2_8x16());
        assert!(rx6700xt_basis.estimated_vram_bytes < 80 * 1024 * 1024);

        // AMD RDNA2 dense VRAM estimate path still fits Main8192 on 12 GiB.
        let rx6700xt = select_auto_geometry(
            GpuArch::AmdGfx {
                major: 10,
                minor: 3,
                stepping: 1,
            },
            12 * 1024 * 1024 * 1024,
            None,
            false,
        );
        assert_eq!(rx6700xt.params(), QualifiedProfile::Main8192.params());
        assert!(!rx6700xt.compact128);
        assert!(rx6700xt.config.is_strided_rdna2_8x16());

        // AMD RDNA3 (RX 7600, 8 GiB) fits Main8192 + RDNA3 WMMA strided 8x16.
        let rx7600 = select_auto_geometry(
            GpuArch::AmdGfx {
                major: 11,
                minor: 0,
                stepping: 2,
            },
            8 * 1024 * 1024 * 1024,
            None,
            false,
        );
        assert_eq!(rx7600.params(), QualifiedProfile::Main8192.params());
        assert!(rx7600.config.is_strided_rdna3_8x16());
        assert_eq!(rx7600.params().n % 256, 0);
        assert_eq!(rx7600.params().search_m() % 128, 0);
        assert_eq!(rx7600.params().k % 128, 0);

        // AMD RDNA4 (RX 9060 XT / 9070 XT, 8-16 GiB) fits Main8192 + RDNA4 WMMA strided 8x16.
        let rx9070xt = select_auto_geometry(
            GpuArch::AmdGfx {
                major: 12,
                minor: 0,
                stepping: 1,
            },
            8 * 1024 * 1024 * 1024,
            None,
            false,
        );
        assert_eq!(rx9070xt.params(), QualifiedProfile::Main8192.params());
        assert!(rx9070xt.config.is_strided_rdna4_8x16());
        assert_eq!(rx9070xt.params().n % 256, 0);
        assert_eq!(rx9070xt.params().search_m() % 256, 0);
        assert_eq!(rx9070xt.params().k % 128, 0);

        // Tight vram_budget_mib (1200 MiB) on dense path scales N down below 262144 while fitting budget.
        let constrained = select_auto_geometry(
            GpuArch::AmdGfx {
                major: 10,
                minor: 3,
                stepping: 1,
            },
            12 * 1024 * 1024 * 1024,
            Some(1_200),
            false,
        );
        assert!(constrained.params().validate().is_ok());
        assert!(constrained.params().n < 262_144);
        assert!(constrained.estimated_vram_bytes <= 1_200 * 1024 * 1024);

        // Tight vram_budget_mib (1500 MiB) on RDNA3 scales N down so fused gen_pack_b never OOMs.
        let r3_tight = select_auto_geometry(
            GpuArch::AmdGfx {
                major: 11,
                minor: 0,
                stepping: 2,
            },
            8 * 1024 * 1024 * 1024,
            Some(1_500),
            false,
        );
        assert!(r3_tight.params().validate().is_ok());
        assert!(r3_tight.config.is_strided_rdna3_8x16());
        assert!(r3_tight.params().n < 262_144);
        assert_eq!(r3_tight.params().n % 256, 0);
        assert!(r3_tight.estimated_vram_bytes <= 1_500 * 1024 * 1024);
    }

    #[test]
    fn dense_tma_and_standard_fallback_never_use_compact128_vram_estimate() {
        // When `compact128` is unavailable (`has_compact128_lane == false`), sm_100 / sm_103
        // (Blackwell Datacenter) dispatch via DenseMacroTile 2x64 and must use dense VRAM sizing.
        for sm in [100u16, 103u16] {
            let full = select_auto_geometry(
                GpuArch::CudaSm(sm),
                80 * 1024 * 1024 * 1024,
                None,
                false,
            );
            assert!(!full.compact128, "sm_{sm} 2x64 TMA fallback must set compact128=false");
            assert!(
                full.estimated_vram_bytes > 1024 * 1024 * 1024,
                "sm_{sm} 2x64 dense estimate must reflect >1 GiB dense matrices, got {}",
                full.estimated_vram_bytes
            );

            // Tight 1,200 MiB budget must scale N down rather than assuming ~80 MiB compact128.
            let tight = select_auto_geometry(
                GpuArch::CudaSm(sm),
                80 * 1024 * 1024 * 1024,
                Some(1_200),
                false,
            );
            assert!(!tight.compact128);
            assert!(tight.params().n < 393_216);
            assert!(tight.estimated_vram_bytes <= 1_200 * 1024 * 1024);

            // When `compact128` IS available, sm_100 / sm_103 select Gen16x12 basis-resident mode.
            let c128 = select_auto_geometry(
                GpuArch::CudaSm(sm),
                80 * 1024 * 1024 * 1024,
                None,
                true,
            );
            assert!(c128.compact128, "sm_{sm} with compact128 must select Gen16x12");
            assert!(c128.config.is_strided_16x12());
            assert_eq!(c128.params(), QualifiedProfile::Gen16x12.params());
            assert!(c128.estimated_vram_bytes < 200 * 1024 * 1024);
        }

        // Non-Tensor Turing (has_compact128_lane == false) falls back to dense sizing (`compact128 = false`).
        let gtx1660s = select_auto_geometry(GpuArch::CudaSm(75), 8 * 1024 * 1024 * 1024, None, false);
        assert!(!gtx1660s.compact128);
        assert!(gtx1660s.estimated_vram_bytes > 1024 * 1024 * 1024);

        // Tensor-Core Turing (`sm_75`, has_compact128_lane == true) selects Turing16x8 compact128.
        let rtx2060s = select_auto_geometry(GpuArch::CudaSm(75), 8 * 1024 * 1024 * 1024, None, true);
        assert!(rtx2060s.compact128);
        assert!(rtx2060s.config.is_strided_turing_16x8());
        assert_eq!(rtx2060s.params(), QualifiedProfile::Turing16x8.params());
        assert!(rtx2060s.estimated_vram_bytes < 200 * 1024 * 1024);
    }
}
