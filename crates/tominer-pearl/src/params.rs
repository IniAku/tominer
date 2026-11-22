//! PearlHash / NoisyGEMM geometry validation and qualified pool profiles (Doc 05 §1.2).

use tominer_core::protocol::{PearlMiningParams, ProtocolError};
use tominer_hal::PearlGeometry;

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
    /// Canonical default architecture (`16384 x 65536 x 8192`, `h=8, w=16`).
    DefaultArch,
    /// Deep-K mainnet pool geometry (`searchM=5120`, `logicalM=5121`, `N=261120`, `K=32768`, `h=8, w=16`).
    Gen16x12,
    /// Standard mainnet K=8192 (`searchM=4096`, `logicalM=4097`, `N=262144`, `K=8192`, `h=8, w=16`).
    Main8192,
    /// Fast-turn K=4096 (`searchM=4096`, `logicalM=4097`, `N=262144`, `K=4096`, `h=8, w=16`).
    Main4096,
    /// PAD4 `h=8, w=32` profile (`4096 x 65536 x 8192`).
    Pad4,
    /// Compact deterministic self-test geometry (`256 x 512 x 256`, `h=8, w=16`).
    SelfTestCompact,
}

impl QualifiedProfile {
    /// Returns the canonical `PearlMiningParams` for this profile.
    pub const fn params(self) -> PearlMiningParams {
        match self {
            Self::DefaultArch => PearlMiningParams::default_arch(),
            Self::Gen16x12 => PearlMiningParams {
                m: 5_120,
                n: 261_120,
                k: 32_768,
                rank: PEARL_RANK,
                rows_pattern: 8,
                cols_pattern: 16,
            },
            Self::Main8192 => PearlMiningParams {
                m: 4_096,
                n: 262_144,
                k: 8_192,
                rank: PEARL_RANK,
                rows_pattern: 8,
                cols_pattern: 16,
            },
            Self::Main4096 => PearlMiningParams {
                m: 4_096,
                n: 262_144,
                k: 4_096,
                rank: PEARL_RANK,
                rows_pattern: 8,
                cols_pattern: 16,
            },
            Self::Pad4 => PearlMiningParams {
                m: 4_096,
                n: 65_536,
                k: 8_192,
                rank: PEARL_RANK,
                rows_pattern: 8,
                cols_pattern: 32,
            },
            Self::SelfTestCompact => PearlMiningParams {
                m: 256,
                n: 512,
                k: 256,
                rank: PEARL_RANK,
                rows_pattern: 8,
                cols_pattern: 16,
            },
        }
    }

    /// Logical M (including header row on mainnet profiles where `logicalM = searchM + 1`).
    pub const fn logical_m(self) -> u32 {
        match self {
            Self::Gen16x12 => 5_121,
            Self::Main8192 | Self::Main4096 => 4_097,
            _ => self.params().m,
        }
    }
}

/// Validates `PearlMiningParams` fail-fast before GPU dispatch or CPU verification.
pub fn validate_params(params: &PearlMiningParams) -> Result<(), ProtocolError> {
    params.validate()?;
    let tile_cells = params.rows_pattern.saturating_mul(params.cols_pattern);
    if tile_cells == 0 || tile_cells > 256 {
        return Err(ProtocolError::InvalidMiningParams {
            reason: format!(
                "tile_h*tile_w={} exceeds 256-cell wave limit",
                tile_cells
            ),
        });
    }
    if params.m % params.rows_pattern != 0 || params.n % params.cols_pattern != 0 {
        return Err(ProtocolError::InvalidMiningParams {
            reason: format!(
                "geometry {}x{} not divisible by tile {}x{}",
                params.m, params.n, params.rows_pattern, params.cols_pattern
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

/// Number of `1,024 B` Merkle leaves in matrix `A` (`m * k / 1024`).
pub const fn a_leaf_count(params: &PearlMiningParams) -> u64 {
    ((params.m as u64) * (params.k as u64)) / (MERKLE_CHUNK_BYTES as u64)
}

/// Number of `1,024 B` Merkle leaves in transposed matrix `B_T` (`n * k / 1024`).
pub const fn b_leaf_count(params: &PearlMiningParams) -> u64 {
    ((params.n as u64) * (params.k as u64)) / (MERKLE_CHUNK_BYTES as u64)
}

/// Number of `1,024 B` leaves in rank-128 factor `U_B` (`k * 128 / 1024`).
pub const fn u_b_leaf_count(params: &PearlMiningParams) -> u64 {
    ((params.k as u64) * (params.rank as u64)) / (MERKLE_CHUNK_BYTES as u64)
}

/// Number of `1,024 B` leaves in rank-128 factor `V_B` (`128 * n / 1024`).
pub const fn v_b_leaf_count(params: &PearlMiningParams) -> u64 {
    ((params.rank as u64) * (params.n as u64)) / (MERKLE_CHUNK_BYTES as u64)
}

/// Returns total number of searched tiles `(m / tile_h) * (n / tile_w)`.
pub const fn tiles_per_nonce(params: &PearlMiningParams) -> u64 {
    ((params.m / params.rows_pattern) as u64) * ((params.n / params.cols_pattern) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_qualified_profiles_validate() {
        for profile in [
            QualifiedProfile::DefaultArch,
            QualifiedProfile::Gen16x12,
            QualifiedProfile::Main8192,
            QualifiedProfile::Main4096,
            QualifiedProfile::Pad4,
            QualifiedProfile::SelfTestCompact,
        ] {
            let p = profile.params();
            validate_params(&p).expect("qualified profile must validate");
            assert!(profile.logical_m() >= p.m);
            assert!(a_leaf_count(&p) > 0);
            assert!(b_leaf_count(&p) > 0);
        }
    }
}
