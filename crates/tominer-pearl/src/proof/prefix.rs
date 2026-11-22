//! `8,192 B` zero-seed BLAKE3 chaining-value prefix tree helper (Doc 05 §5.2).

use crate::params::{ZERO_SEED_CHUNKS, ZERO_SEED_REGION_BYTES};
use crate::pow_ref::{compute_zero_cv_cache, ZeroCvCache};

/// Cached `8,192 B` zero-seed prefix tree (`8` leaf CVs + 3-level subtree root).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroPrefixTree {
    cache: ZeroCvCache,
}

impl ZeroPrefixTree {
    /// Builds the zero-seed prefix tree for job key `k_job`.
    pub fn build(k_job: &[u8; 32]) -> Self {
        Self {
            cache: compute_zero_cv_cache(k_job),
        }
    }

    /// Wraps an already-computed [`ZeroCvCache`] (e.g. downloaded from GPU `prl_jobprep_zero_cv`).
    pub const fn from_cache(cache: ZeroCvCache) -> Self {
        Self { cache }
    }

    /// Returns the `8` leaf chaining values covering the `8,192 B` zero-seed prefix.
    pub const fn leaf_cvs(&self) -> &[[u8; 32]; ZERO_SEED_CHUNKS] {
        &self.cache.leaf_cvs
    }

    /// Returns the 3-level subtree root of the `8,192 B` zero-seed prefix.
    pub const fn subtree_root(&self) -> &[u8; 32] {
        &self.cache.subtree_root
    }

    /// Returns the canonical zero-leaf CV (`leaf_cvs[0]`) used for odd-node Merkle padding.
    pub const fn padding_zero_cv(&self) -> &[u8; 32] {
        &self.cache.leaf_cvs[0]
    }

    /// Returns the underlying [`ZeroCvCache`].
    pub const fn cache(&self) -> &ZeroCvCache {
        &self.cache
    }

    /// Returns the byte size of the zero-seed prefix region (`8,192 B`).
    pub const fn region_bytes() -> usize {
        ZERO_SEED_REGION_BYTES
    }

    /// Counts how many sibling hashes in a Merkle opening match the canonical zero-seed CV.
    pub fn count_zero_siblings(&self, sibling_hashes: &[[u8; 32]]) -> usize {
        let zero = self.padding_zero_cv();
        sibling_hashes.iter().filter(|s| *s == zero).count()
    }
}
