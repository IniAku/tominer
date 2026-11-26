//! Bit-exact Rust CPU reference implementation (`pow_ref`) for Pearl mainnet consensus.
//!
//! Implements the exact `pearl-blake3` Merkle tree, `cert_version >= 3` salted root derivation,
//! `A_tensor`/`B_tensor` keyed-BLAKE3 low-rank noise generation, cumulative XOR-rotate jackpot
//! transcript folding, rank-penalized little-endian U256 bound comparison, and full
//! `PlainProof` verification.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use thiserror::Error;
use tominer_core::protocol::{
    ActiveJob, MerkleProof, PearlMiningConfig, PearlMiningParams, PeriodicPatternSpec, PlainProof,
    SeedDerivation,
};

use crate::params::{MERKLE_CHUNK_BYTES, ZERO_SEED_CHUNKS, ZERO_SEED_REGION_BYTES};

/// Minimum accepted noise rank and normalization base for rank penalty.
pub const PEARL_BASE_RANK: usize = 128;

/// Number of 32-bit words in the XOR-rotated jackpot message (`64 B`).
pub const JACKPOT_WORDS: usize = 16;

/// Cyclic left-rotation per rank-slice reduction (`13` bits).
pub const LROT_PER_TILE: u32 = 13;

/// Padded seed label for A noise generation (`"A_tensor"` + 24 zero bytes).
pub const SEED_LABEL_A: [u8; 32] = padded_seed_label(*b"A_tensor");

/// Padded seed label for B noise generation (`"B_tensor"` + 24 zero bytes).
pub const SEED_LABEL_B: [u8; 32] = padded_seed_label(*b"B_tensor");

/// Domain-separation salt for A's Merkle root: `blake3("pearl/cert-v3/noise-seed/A")`.
pub const SEED_SALT_A: [u8; 32] = [
    0x82, 0x49, 0x40, 0x6c, 0xa0, 0xed, 0x15, 0x16, 0x96, 0x16, 0xf6, 0x92, 0xfc, 0xf0, 0x76, 0xf8,
    0x92, 0xdb, 0xdb, 0x2a, 0x70, 0x23, 0xb8, 0x52, 0xf0, 0xd4, 0x77, 0x19, 0xc3, 0x90, 0x01, 0x7b,
];

/// Domain-separation salt for B's Merkle root: `blake3("pearl/cert-v3/noise-seed/B")`.
pub const SEED_SALT_B: [u8; 32] = [
    0x11, 0x30, 0x06, 0x32, 0xec, 0x63, 0x01, 0xca, 0x2b, 0xe2, 0xaf, 0x71, 0x8b, 0x3f, 0x4d, 0x4f,
    0x1a, 0xe9, 0xc6, 0x39, 0x88, 0xe8, 0xcc, 0x04, 0x48, 0x44, 0x30, 0x1d, 0x71, 0xb8, 0x9a, 0xa9,
];

const fn padded_seed_label(label: [u8; 8]) -> [u8; 32] {
    let mut result = [0u8; 32];
    let mut i = 0;
    while i < label.len() {
        result[i] = label[i];
        i += 1;
    }
    result
}

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const FLAG_CHUNK_START: u32 = 1;
const FLAG_CHUNK_END: u32 = 2;
const FLAG_PARENT: u32 = 4;
const FLAG_ROOT: u32 = 8;
const FLAG_KEYED_HASH: u32 = 16;

/// Detailed verification error returned by [`verify_plain_proof`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VerifyError {
    #[error("invalid geometry parameters: {0}")]
    InvalidParams(String),

    #[error("unsupported cert_version {version} (max supported: {max_supported})")]
    UnsupportedCertVersion { version: u32, max_supported: u32 },

    #[error("invalid proof structure: {0}")]
    InvalidProofStructure(String),

    #[error("value {val} at {matrix}[{row}][{col}] out of allowed range [-64, 64]")]
    InvalidValueRange {
        matrix: &'static str,
        row: usize,
        col: usize,
        val: i8,
    },

    #[error(
        "checker coordinate ({row}, {col}) out of bounds [0,{max_row}) x [0,{max_col}) or misaligned to {tile_h}x{tile_w}"
    )]
    OutOfBoundsCheckerCoord {
        row: u32,
        col: u32,
        max_row: u32,
        max_col: u32,
        tile_h: u32,
        tile_w: u32,
    },

    #[error("non-periodic indices for {matrix}: {detail}")]
    NonPeriodicPattern {
        matrix: &'static str,
        detail: String,
    },

    #[error("Merkle proof verification failed for {matrix}: {detail}")]
    MerkleMismatch {
        matrix: &'static str,
        detail: String,
    },

    #[error(
        "jackpot sample mismatch at row={row} col={col} word={word_idx}: gpu=0x{gpu_word:08x} cpu=0x{cpu_word:08x}"
    )]
    TranscriptMismatch {
        row: u32,
        col: u32,
        word_idx: usize,
        gpu_word: i32,
        cpu_word: i32,
    },

    #[error("target bound overflowed 256 bits for job configuration")]
    TargetOverflow,

    #[error(
        "jackpot hash {} (LE) exceeds penalized target bound derived from target_be {}",
        hex::encode(hash_jackpot),
        hex::encode(target_be)
    )]
    TargetNotMet {
        hash_jackpot: [u8; 32],
        target_be: [u8; 32],
    },
}

/// Precomputed `8,192 B` zero-seed prefix BLAKE3 chaining values (`8` leaf CVs + 3-level subtree root).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroCvCache {
    pub leaf_cvs: [[u8; 32]; ZERO_SEED_CHUNKS],
    pub subtree_root: [u8; 32],
}

// ── PeriodicPattern & MiningConfiguration (exact 52-byte Pearl config) ─────

/// 3D generalized arithmetic progression defining row/column sampling patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeriodicPattern {
    pub shape: [(u32, u32); 3],
}

impl PeriodicPattern {
    pub const NUM_DIMS: usize = 3;

    /// Constructs the canonical contiguous periodic pattern `[0, 1, ..., len - 1]`.
    pub fn contiguous(len: u32) -> Result<Self, VerifyError> {
        if len == 0 || len > 256 {
            return Err(VerifyError::InvalidParams(format!(
                "contiguous pattern length {len} must be in 1..=256"
            )));
        }
        let list: Vec<u32> = (0..len).collect();
        Self::from_list(&list).map_err(VerifyError::InvalidParams)
    }

    /// Canonical hardware-aligned strided 16-row pattern for `128x384` compact128 CTAs:
    /// `shape = [(1, 2), (8, 2), (32, 4)]` (period `128`, indices
    /// `[0, 1, 8, 9, 32, 33, 40, 41, 64, 65, 72, 73, 96, 97, 104, 105]`).
    pub const fn strided_16_rows() -> Self {
        Self {
            shape: [(1, 2), (8, 2), (32, 4)],
        }
    }

    /// Canonical hardware-aligned strided 12-col pattern for `128x384` compact128 CTAs:
    /// `shape = [(1, 2), (64, 6), (384, 1)]` (period `384`, indices
    /// `[0, 1, 64, 65, 128, 129, 192, 193, 256, 257, 320, 321]`).
    pub const fn strided_12_cols() -> Self {
        Self {
            shape: [(1, 2), (64, 6), (384, 1)],
        }
    }

    /// Returns the canonical `(rows_pattern, cols_pattern)` pair for hardware-aligned `16x12`.
    pub const fn strided_16x12() -> (Self, Self) {
        (Self::strided_16_rows(), Self::strided_12_cols())
    }

    /// Canonical Turing (`sm_75`) `128x256` compact128 strided 8-col pattern:
    /// `shape = [(1, 2), (64, 4), (256, 1)]` (period `256`, indices
    /// `[0, 1, 64, 65, 128, 129, 192, 193]`).
    pub const fn strided_turing_8_cols() -> Self {
        Self {
            shape: [(1, 2), (64, 4), (256, 1)],
        }
    }

    /// Returns the canonical `(rows_pattern, cols_pattern)` pair for Turing (`sm_75`) `16x8`.
    pub const fn strided_turing_16x8() -> (Self, Self) {
        (Self::strided_16_rows(), Self::strided_turing_8_cols())
    }

    /// Converts a serializable [`PeriodicPatternSpec`] into a validated 3D [`PeriodicPattern`].
    pub fn from_spec(spec: &PeriodicPatternSpec) -> Result<Self, VerifyError> {
        spec.validate()
            .map_err(|e| VerifyError::InvalidParams(e.to_string()))?;
        if spec.strides.len() > Self::NUM_DIMS {
            return Err(VerifyError::InvalidParams(format!(
                "PeriodicPatternSpec has {} dims, expected <= {}",
                spec.strides.len(),
                Self::NUM_DIMS
            )));
        }
        let mut shape = [(1u32, 1u32); Self::NUM_DIMS];
        let mut period = 1u32;
        for (i, &(stride, count)) in spec.strides.iter().enumerate() {
            shape[i] = (stride, count);
            period = stride.checked_mul(count).ok_or_else(|| {
                VerifyError::InvalidParams(format!(
                    "PeriodicPatternSpec {:?} period overflow",
                    spec.strides
                ))
            })?;
        }
        for slot in &mut shape[spec.strides.len()..] {
            *slot = (period, 1);
        }
        let pat = Self { shape };
        if !pat.is_valid() {
            return Err(VerifyError::InvalidParams(format!(
                "PeriodicPatternSpec {:?} is not canonical",
                spec.strides
            )));
        }
        Ok(pat)
    }

    /// Exports this [`PeriodicPattern`] to a serializable [`PeriodicPatternSpec`].
    pub fn to_spec(&self) -> PeriodicPatternSpec {
        PeriodicPatternSpec {
            strides: self.shape.to_vec(),
        }
    }

    /// Returns all valid base offsets `offset` within `[0, limit)` such that
    /// `offset_is_valid(offset)` and every generated index `offset + max < limit`.
    pub fn valid_offsets_in(&self, limit: u32) -> Vec<u32> {
        let max_rel = self.max();
        (0..limit)
            .filter(|&off| off.saturating_add(max_rel) < limit && self.offset_is_valid(off))
            .collect()
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() != 2 * Self::NUM_DIMS {
            return Err(format!(
                "expected {} bytes for PeriodicPattern, got {}",
                2 * Self::NUM_DIMS,
                data.len()
            ));
        }

        let mut shape = [(0u32, 0u32); Self::NUM_DIMS];
        let mut min_stride = 1u32;
        let mut is_done = false;

        for (i, chunk) in data.chunks(2).enumerate() {
            let factor = 1 + (chunk[0] as u32);
            let length = 1 + (chunk[1] as u32);

            if length == 1 || is_done {
                if factor != 1 || length != 1 {
                    return Err("non-canonical PeriodicPattern representation".to_string());
                }
                is_done = true;
            } else if factor <= 1 && min_stride != 1 {
                return Err("single stride must not be broken".to_string());
            }

            if min_stride > (1 << 24) / (factor * length) {
                return Err("PeriodicPattern period exceeds 2^24".to_string());
            }
            let stride = factor * min_stride;
            shape[i] = (stride, length);
            min_stride = stride * length;
        }

        let result = Self { shape };
        if result.try_to_bytes().ok().as_ref().map(|b| b.as_slice()) != Some(data) {
            return Err("PeriodicPattern round-trip mismatch".to_string());
        }
        Ok(result)
    }

    pub fn try_to_bytes(&self) -> Result<[u8; 2 * Self::NUM_DIMS], String> {
        let mut data = [0u8; 2 * Self::NUM_DIMS];
        let mut min_stride = 1u32;

        for (i, &(stride, length)) in self.shape.iter().enumerate() {
            if stride == 0 || length == 0 || length > 256 {
                return Err(format!(
                    "invalid PeriodicPattern dim {i}: stride={stride}, length={length}"
                ));
            }
            if stride % min_stride != 0 {
                return Err(format!(
                    "PeriodicPattern dim {i} stride {stride} is not divisible by min_stride {min_stride}"
                ));
            }
            let factor = stride / min_stride;
            if factor == 0 || factor > 256 {
                return Err(format!(
                    "PeriodicPattern dim {i} factor {factor} must be in 1..=256"
                ));
            }
            data[2 * i] = (factor - 1) as u8;
            data[2 * i + 1] = (length - 1) as u8;
            min_stride = stride.checked_mul(length).ok_or_else(|| {
                format!("PeriodicPattern dim {i} stride * length overflow ({stride} * {length})")
            })?;
        }

        Ok(data)
    }

    pub fn to_bytes(&self) -> [u8; 2 * Self::NUM_DIMS] {
        self.try_to_bytes()
            .expect("PeriodicPattern::to_bytes called on invalid PeriodicPattern")
    }

    pub fn to_list(&self) -> Vec<u32> {
        let mut res = vec![0u32];
        for &(stride, length) in &self.shape {
            let mut new_res = Vec::with_capacity(res.len() * length as usize);
            for i in 0..length {
                for &r in &res {
                    new_res.push(r + i * stride);
                }
            }
            res = new_res;
        }
        res
    }

    pub fn max(&self) -> u32 {
        self.to_list().into_iter().max().unwrap_or(0)
    }

    pub fn from_list(pattern: &[u32]) -> Result<Self, String> {
        if pattern.is_empty() {
            return Err("pattern cannot be empty".to_string());
        }
        if !pattern.windows(2).all(|w| w[0] < w[1]) {
            return Err("pattern must be strictly increasing".to_string());
        }
        if pattern[0] != 0 {
            return Err("pattern must start at 0".to_string());
        }

        let mut p = pattern.to_vec();
        let mut shape_vec = Vec::new();

        while p.len() > 1 {
            let mut found = false;
            for period in 1..p.len() {
                if p.len() % period == 0 {
                    let s = p[period];
                    let is_periodic = (0..p.len() - period).all(|i| p[i] + s == p[i + period]);
                    if is_periodic {
                        shape_vec.push((s, (p.len() / period) as u32));
                        p.truncate(period);
                        found = true;
                        break;
                    }
                }
            }
            if !found {
                return Err("pattern is not periodic".to_string());
            }
        }

        shape_vec.reverse();
        let period = shape_vec.last().map_or(1, |&(s, l)| s * l);
        while shape_vec.len() < Self::NUM_DIMS {
            shape_vec.push((period, 1));
        }

        let result = Self {
            shape: shape_vec.try_into().map_err(|_| "invalid shape dim")?,
        };
        if !result.is_valid() {
            return Err("constructed PeriodicPattern is not canonical".to_string());
        }
        Ok(result)
    }

    pub fn offset_is_valid(&self, mut offset: u32) -> bool {
        for &(stride, length) in self.shape.iter().rev() {
            offset %= stride * length;
            if offset >= stride {
                return false;
            }
        }
        true
    }

    pub fn is_valid(&self) -> bool {
        self.try_to_bytes()
            .ok()
            .and_then(|bytes| Self::from_bytes(&bytes).ok())
            .is_some_and(|r| r.shape == self.shape)
    }

    pub fn period(&self) -> u32 {
        let &(stride, length) = self.shape.last().expect("3 dims");
        stride * length
    }

    pub fn size(&self) -> u32 {
        self.shape.iter().map(|&(_, length)| length).product()
    }

    pub fn indices_with_offset(&self, offset: u32) -> Vec<u32> {
        self.to_list().into_iter().map(|i| i + offset).collect()
    }
}

/// Parses strictly increasing indices into `(PeriodicPattern, base_offset)`.
pub fn list_to_pattern(indices: &[u32]) -> Result<(PeriodicPattern, u32), String> {
    if indices.is_empty() {
        return Err("empty indices".to_string());
    }
    if !indices.windows(2).all(|w| w[0] < w[1]) {
        return Err("indices are not strictly increasing".to_string());
    }
    let offset = indices[0];
    let normalized: Vec<u32> = indices.iter().map(|&i| i - offset).collect();
    let pattern = PeriodicPattern::from_list(&normalized)?;
    if !pattern.offset_is_valid(offset) {
        return Err(format!("offset {offset} is not valid for pattern"));
    }
    Ok((pattern, offset))
}

/// 52-byte Pearl mining configuration serialized into `job_key = blake3(header || config)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MiningConfiguration {
    pub common_dim: u32,
    pub rank: u16,
    pub mma_type: u16,
    pub rows_pattern: PeriodicPattern,
    pub cols_pattern: PeriodicPattern,
}

impl MiningConfiguration {
    pub const RESERVED_SIZE: usize = 32;
    pub const SERIALIZED_SIZE: usize = 52;

    /// Builds a dense (`moe = None`) `MiningConfiguration` defaulting to contiguous tiles
    /// `(rows_pattern, cols_pattern)` when only scalar dimensions are provided, while enforcing the
    /// `rank >= 128` consensus guard.
    pub fn from_params(params: &PearlMiningParams) -> Result<Self, VerifyError> {
        Self::from_explicit_patterns(params, None, None)
    }

    /// Builds a dense `MiningConfiguration` with optional explicit [`PeriodicPattern`] overrides,
    /// defaulting each omitted side to [`PeriodicPattern::contiguous`].
    pub fn from_explicit_patterns(
        params: &PearlMiningParams,
        rows_pattern: Option<PeriodicPattern>,
        cols_pattern: Option<PeriodicPattern>,
    ) -> Result<Self, VerifyError> {
        let rank: u16 = params
            .rank
            .try_into()
            .map_err(|_| VerifyError::InvalidParams(format!("rank {} overflows u16", params.rank)))?;
        if (rank as usize) < PEARL_BASE_RANK || !rank.is_power_of_two() || (rank as usize) > 1024 {
            return Err(VerifyError::InvalidParams(format!(
                "rank {} violates consensus guard (must be power of two in {}..=1024)",
                rank, PEARL_BASE_RANK
            )));
        }
        let rows_pattern = match rows_pattern {
            Some(p) => {
                if !p.is_valid() || p.size() != params.rows_pattern {
                    return Err(VerifyError::InvalidParams(format!(
                        "explicit rows_pattern size {} != params.rows_pattern {}",
                        p.size(),
                        params.rows_pattern
                    )));
                }
                p
            }
            None => PeriodicPattern::contiguous(params.rows_pattern)?,
        };
        let cols_pattern = match cols_pattern {
            Some(p) => {
                if !p.is_valid() || p.size() != params.cols_pattern {
                    return Err(VerifyError::InvalidParams(format!(
                        "explicit cols_pattern size {} != params.cols_pattern {}",
                        p.size(),
                        params.cols_pattern
                    )));
                }
                p
            }
            None => PeriodicPattern::contiguous(params.cols_pattern)?,
        };
        Ok(Self {
            common_dim: params.k,
            rank,
            mma_type: 0, // Int7xInt7ToInt32
            rows_pattern,
            cols_pattern,
        })
    }

    /// Builds a dense `MiningConfiguration` from scalar params and optional serializable
    /// [`PeriodicPatternSpec`] overrides.
    pub fn from_params_with_patterns(
        params: &PearlMiningParams,
        rows_pattern_spec: Option<&PeriodicPatternSpec>,
        cols_pattern_spec: Option<&PeriodicPatternSpec>,
    ) -> Result<Self, VerifyError> {
        let rows = rows_pattern_spec
            .map(PeriodicPattern::from_spec)
            .transpose()?;
        let cols = cols_pattern_spec
            .map(PeriodicPattern::from_spec)
            .transpose()?;
        Self::from_explicit_patterns(params, rows, cols)
    }

    /// Builds a dense `MiningConfiguration` from a [`PearlMiningConfig`].
    pub fn from_mining_config(cfg: &PearlMiningConfig) -> Result<Self, VerifyError> {
        Self::from_params_with_patterns(
            &cfg.params,
            cfg.rows_pattern_spec.as_ref(),
            cfg.cols_pattern_spec.as_ref(),
        )
    }

    pub fn to_bytes(&self) -> [u8; Self::SERIALIZED_SIZE] {
        let mut out = [0u8; Self::SERIALIZED_SIZE];
        out[0..4].copy_from_slice(&self.common_dim.to_le_bytes());
        out[4..6].copy_from_slice(&self.rank.to_le_bytes());
        out[6..8].copy_from_slice(&self.mma_type.to_le_bytes());
        out[8..14].copy_from_slice(&self.rows_pattern.to_bytes());
        out[14..20].copy_from_slice(&self.cols_pattern.to_bytes());
        // Remaining 32 bytes [20..52] are zero for dense mode.
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() != Self::SERIALIZED_SIZE {
            return Err(format!(
                "expected {} bytes, got {}",
                Self::SERIALIZED_SIZE,
                data.len()
            ));
        }
        let common_dim = u32::from_le_bytes(data[0..4].try_into().unwrap());
        let rank = u16::from_le_bytes(data[4..6].try_into().unwrap());
        let mma_type = u16::from_le_bytes(data[6..8].try_into().unwrap());
        if mma_type != 0 {
            return Err(format!("invalid MMAType {mma_type}"));
        }
        let rows_pattern = PeriodicPattern::from_bytes(&data[8..14])?;
        let cols_pattern = PeriodicPattern::from_bytes(&data[14..20])?;
        if !data[20..52].iter().all(|&b| b == 0) {
            return Err("non-zero MoE/reserved trailer not supported".to_string());
        }
        Ok(Self {
            common_dim,
            rank,
            mma_type,
            rows_pattern,
            cols_pattern,
        })
    }

    pub fn dot_product_length(&self) -> usize {
        let k = self.common_dim as usize;
        let r = self.rank as usize;
        k - (k % r)
    }

    pub fn tile_size(&self) -> usize {
        (self.rows_pattern.size() as usize) * (self.cols_pattern.size() as usize)
    }

    pub fn penalized_adjustment_factor(&self) -> usize {
        let r = self.rank as usize;
        if r == 0 {
            return 0;
        }
        self.tile_size() * (self.dot_product_length() / r) * PEARL_BASE_RANK
    }
}

// ── Low-Level BLAKE3 Compression Primitives (exact parity with blake3_device) ──

#[inline]
pub fn bytes_to_words_le(bytes: &[u8; 32]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        out[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    out
}

#[inline]
pub fn words_to_bytes_le(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, &w) in words.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

#[inline]
fn g_mix(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline]
fn round_fn(state: &mut [u32; 16], m: &[u32; 16]) {
    g_mix(state, 0, 4, 8, 12, m[0], m[1]);
    g_mix(state, 1, 5, 9, 13, m[2], m[3]);
    g_mix(state, 2, 6, 10, 14, m[4], m[5]);
    g_mix(state, 3, 7, 11, 15, m[6], m[7]);
    g_mix(state, 0, 5, 10, 15, m[8], m[9]);
    g_mix(state, 1, 6, 11, 12, m[10], m[11]);
    g_mix(state, 2, 7, 8, 13, m[12], m[13]);
    g_mix(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn permute_msg(m: &mut [u32; 16]) {
    let p = [
        m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13], m[1], m[11], m[12], m[5], m[9], m[14],
        m[15], m[8],
    ];
    *m = p;
}

#[inline]
fn blake3_compress(
    cv: &[u32; 8],
    block: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *block;

    for r in 0..7 {
        round_fn(&mut state, &m);
        if r < 6 {
            permute_msg(&mut m);
        }
    }

    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

/// Computes the keyed BLAKE3 chunk chaining value (non-root) for a `1,024 B` chunk at `chunk_counter`.
pub fn blake3_keyed_chunk_cv(
    key: &[u8; 32],
    data_1024b: &[u8; MERKLE_CHUNK_BYTES],
    chunk_counter: u64,
) -> [u8; 32] {
    let mut cv = bytes_to_words_le(key);
    for blk in 0..16usize {
        let slice = &data_1024b[blk * 64..(blk + 1) * 64];
        let mut block = [0u32; 16];
        for (w, ch) in slice.chunks_exact(4).enumerate() {
            block[w] = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        }
        let flags = FLAG_KEYED_HASH
            | if blk == 0 { FLAG_CHUNK_START } else { 0 }
            | if blk == 15 { FLAG_CHUNK_END } else { 0 };
        let out16 = blake3_compress(&cv, &block, chunk_counter, 64, flags);
        cv.copy_from_slice(&out16[..8]);
    }
    words_to_bytes_le(&cv)
}

/// Constructs a `1,024 B` constant-fill leaf chunk for `leaf_idx`, filled with `base_fill as u8`
/// up to `total_bytes` and zero-padded past `total_bytes` on a partial final leaf.
pub fn const_leaf_bytes(
    base_fill: i8,
    total_bytes: usize,
    leaf_idx: usize,
) -> [u8; MERKLE_CHUNK_BYTES] {
    let mut chunk = [0u8; MERKLE_CHUNK_BYTES];
    if base_fill != 0 {
        let leaf_start = leaf_idx.saturating_mul(MERKLE_CHUNK_BYTES);
        let valid = total_bytes
            .saturating_sub(leaf_start)
            .min(MERKLE_CHUNK_BYTES);
        chunk[..valid].fill(base_fill as u8);
    }
    chunk
}

/// Computes the keyed BLAKE3 chunk chaining value for an all-zero `1,024 B` chunk at `chunk_counter`.
pub fn blake3_keyed_zero_chunk_cv(key: &[u8; 32], chunk_counter: u64) -> [u8; 32] {
    let mut cv = bytes_to_words_le(key);
    let zero_block = [0u32; 16];
    for blk in 0..16usize {
        let flags = FLAG_KEYED_HASH
            | if blk == 0 { FLAG_CHUNK_START } else { 0 }
            | if blk == 15 { FLAG_CHUNK_END } else { 0 };
        let out16 = blake3_compress(&cv, &zero_block, chunk_counter, 64, flags);
        cv.copy_from_slice(&out16[..8]);
    }
    words_to_bytes_le(&cv)
}

/// Computes the keyed BLAKE3 chunk chaining value for a constant-fill `1,024 B` chunk at
/// `chunk_counter` (`base_fill as u8` across valid matrix bytes up to `total_bytes`, zero-padded
/// beyond `total_bytes` on a partial final leaf).
pub fn blake3_keyed_const_chunk_cv(
    key: &[u8; 32],
    base_fill: i8,
    total_bytes: usize,
    chunk_counter: u64,
) -> [u8; 32] {
    if base_fill == 0 {
        return blake3_keyed_zero_chunk_cv(key, chunk_counter);
    }
    let leaf_start = chunk_counter.saturating_mul(MERKLE_CHUNK_BYTES as u64);
    let valid = (total_bytes as u64)
        .saturating_sub(leaf_start)
        .min(MERKLE_CHUNK_BYTES as u64);
    if valid == MERKLE_CHUNK_BYTES as u64 {
        let mut cv = bytes_to_words_le(key);
        let fill_word = u32::from_le_bytes([base_fill as u8; 4]);
        let block = [fill_word; 16];
        for blk in 0..16usize {
            let flags = FLAG_KEYED_HASH
                | if blk == 0 { FLAG_CHUNK_START } else { 0 }
                | if blk == 15 { FLAG_CHUNK_END } else { 0 };
            let out16 = blake3_compress(&cv, &block, chunk_counter, 64, flags);
            cv.copy_from_slice(&out16[..8]);
        }
        return words_to_bytes_le(&cv);
    }
    let chunk = const_leaf_bytes(base_fill, total_bytes, chunk_counter as usize);
    blake3_keyed_chunk_cv(key, &chunk, chunk_counter)
}

#[inline(always)]
fn g_mix_const_x8(
    state: &mut [[u32; 8]; 16],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    fill_word: u32,
) {
    for l in 0..8 {
        state[a][l] = state[a][l].wrapping_add(state[b][l]).wrapping_add(fill_word);
        state[d][l] = (state[d][l] ^ state[a][l]).rotate_right(16);
        state[c][l] = state[c][l].wrapping_add(state[d][l]);
        state[b][l] = (state[b][l] ^ state[c][l]).rotate_right(12);
        state[a][l] = state[a][l].wrapping_add(state[b][l]).wrapping_add(fill_word);
        state[d][l] = (state[d][l] ^ state[a][l]).rotate_right(8);
        state[c][l] = state[c][l].wrapping_add(state[d][l]);
        state[b][l] = (state[b][l] ^ state[c][l]).rotate_right(7);
    }
}

/// Computes 8 consecutive full `1,024 B` constant-fill chunk CVs in lockstep for SIMD vectorization.
/// Because all 16 message words equal `fill_word`, BLAKE3 message permutation is a no-op.
fn blake3_keyed_const_chunk_cvs_x8(
    key_words: &[u32; 8],
    fill_word: u32,
    start_counter: u64,
) -> [[u8; 32]; 8] {
    let mut cv = [
        [key_words[0]; 8],
        [key_words[1]; 8],
        [key_words[2]; 8],
        [key_words[3]; 8],
        [key_words[4]; 8],
        [key_words[5]; 8],
        [key_words[6]; 8],
        [key_words[7]; 8],
    ];
    let mut t0 = [0u32; 8];
    let mut t1 = [0u32; 8];
    for l in 0..8 {
        let ctr = start_counter + l as u64;
        t0[l] = ctr as u32;
        t1[l] = (ctr >> 32) as u32;
    }

    for blk in 0..16usize {
        let flags = FLAG_KEYED_HASH
            | if blk == 0 { FLAG_CHUNK_START } else { 0 }
            | if blk == 15 { FLAG_CHUNK_END } else { 0 };
        let mut state = [
            cv[0],
            cv[1],
            cv[2],
            cv[3],
            cv[4],
            cv[5],
            cv[6],
            cv[7],
            [BLAKE3_IV[0]; 8],
            [BLAKE3_IV[1]; 8],
            [BLAKE3_IV[2]; 8],
            [BLAKE3_IV[3]; 8],
            t0,
            t1,
            [64u32; 8],
            [flags; 8],
        ];
        for _ in 0..7 {
            g_mix_const_x8(&mut state, 0, 4, 8, 12, fill_word);
            g_mix_const_x8(&mut state, 1, 5, 9, 13, fill_word);
            g_mix_const_x8(&mut state, 2, 6, 10, 14, fill_word);
            g_mix_const_x8(&mut state, 3, 7, 11, 15, fill_word);
            g_mix_const_x8(&mut state, 0, 5, 10, 15, fill_word);
            g_mix_const_x8(&mut state, 1, 6, 11, 12, fill_word);
            g_mix_const_x8(&mut state, 2, 7, 8, 13, fill_word);
            g_mix_const_x8(&mut state, 3, 4, 9, 14, fill_word);
        }
        for i in 0..8 {
            for l in 0..8 {
                cv[i][l] = state[i][l] ^ state[i + 8][l];
            }
        }
    }

    let mut out = [[0u8; 32]; 8];
    for l in 0..8 {
        let words = [
            cv[0][l], cv[1][l], cv[2][l], cv[3][l],
            cv[4][l], cv[5][l], cv[6][l], cv[7][l],
        ];
        out[l] = words_to_bytes_le(&words);
    }
    out
}

fn compute_const_leaf_range(
    key: &[u8; 32],
    base_fill: i8,
    total_bytes: usize,
    start_leaf: usize,
    end_leaf: usize,
) -> Vec<[u8; 32]> {
    let count = end_leaf.saturating_sub(start_leaf);
    let mut out = Vec::with_capacity(count);
    let key_words = bytes_to_words_le(key);
    let fill_word = u32::from_le_bytes([base_fill as u8; 4]);
    let full_leaves = total_bytes / MERKLE_CHUNK_BYTES;
    let simd_end = end_leaf.min(full_leaves);

    let mut idx = start_leaf;
    while idx + 8 <= simd_end {
        let batch = blake3_keyed_const_chunk_cvs_x8(&key_words, fill_word, idx as u64);
        out.extend_from_slice(&batch);
        idx += 8;
    }
    while idx < end_leaf {
        out.push(blake3_keyed_const_chunk_cv(
            key,
            base_fill,
            total_bytes,
            idx as u64,
        ));
        idx += 1;
    }
    out
}

/// Combines two 32-byte chaining values into a keyed parent CV (or final root digest).
pub fn blake3_keyed_parent_cv(
    key: &[u8; 32],
    left_cv: &[u8; 32],
    right_cv: &[u8; 32],
    is_root: bool,
) -> [u8; 32] {
    let key_words = bytes_to_words_le(key);
    let left_words = bytes_to_words_le(left_cv);
    let right_words = bytes_to_words_le(right_cv);
    let mut block = [0u32; 16];
    block[..8].copy_from_slice(&left_words);
    block[8..16].copy_from_slice(&right_words);
    let flags = FLAG_KEYED_HASH | FLAG_PARENT | if is_root { FLAG_ROOT } else { 0 };
    let out16 = blake3_compress(&key_words, &block, 0, 64, flags);
    let mut out_words = [0u32; 8];
    out_words.copy_from_slice(&out16[..8]);
    words_to_bytes_le(&out_words)
}

// ── Seed Derivation & Commitment Hash Chain ─────────────────────────────────

/// Computes `BLAKE3(header_76b)` (unkeyed header identifier used in logs and frames).
pub fn compute_header_hash(header_76b: &[u8; 76]) -> [u8; 32] {
    *blake3::hash(header_76b).as_bytes()
}

/// Computes Pearl `job_key = blake3(header_76b || mining_config.to_bytes())` (128 bytes unkeyed).
pub fn derive_job_key(header_76b: &[u8; 76], config: &MiningConfiguration) -> [u8; 32] {
    let mut msg = [0u8; 76 + MiningConfiguration::SERIALIZED_SIZE];
    msg[..76].copy_from_slice(header_76b);
    msg[76..].copy_from_slice(&config.to_bytes());
    *blake3::hash(&msg).as_bytes()
}

fn bind_message(root: &[u8; 32], dim: u32) -> [u8; 64] {
    let mut msg = [0u8; 64];
    msg[..32].copy_from_slice(root);
    msg[32..36].copy_from_slice(&dim.to_le_bytes());
    msg
}

/// V3 salting of A's Merkle root: `blake3(hash_a || dim(u32 LE) || 0^28, key=SEED_SALT_A)`.
pub fn bind_root_a(hash_a: &[u8; 32], m: u32) -> [u8; 32] {
    *blake3::keyed_hash(&SEED_SALT_A, &bind_message(hash_a, m)).as_bytes()
}

/// V3 salting of B's Merkle root: `blake3(hash_b || dim(u32 LE) || 0^28, key=SEED_SALT_B)`.
pub fn bind_root_b(hash_b: &[u8; 32], n: u32) -> [u8; 32] {
    *blake3::keyed_hash(&SEED_SALT_B, &bind_message(hash_b, n)).as_bytes()
}

/// Computes Pearl `(b_noise_seed, a_noise_seed)` from `(job_key, hash_a, hash_b, m, n, derivation)`.
pub fn compute_commitment_hash(
    job_key: &[u8; 32],
    hash_a: &[u8; 32],
    hash_b: &[u8; 32],
    m: u32,
    n: u32,
    derivation: SeedDerivation,
) -> ([u8; 32], [u8; 32]) {
    let (bound_a, bound_b) = match derivation {
        SeedDerivation::Legacy => (*hash_a, *hash_b),
        SeedDerivation::Salted => (bind_root_a(hash_a, m), bind_root_b(hash_b, n)),
    };

    let mut b_in = [0u8; 64];
    b_in[..32].copy_from_slice(job_key);
    b_in[32..64].copy_from_slice(&bound_b);
    let b_noise_seed = *blake3::hash(&b_in).as_bytes();

    let mut a_in = [0u8; 64];
    a_in[..32].copy_from_slice(&b_noise_seed);
    a_in[32..64].copy_from_slice(&bound_a);
    let a_noise_seed = *blake3::hash(&a_in).as_bytes();

    (b_noise_seed, a_noise_seed)
}

/// Precomputes the `8` leaf CVs and 3-level subtree root of an `8,192 B` constant-fill prefix.
pub fn compute_const_cv_cache(k_job: &[u8; 32], base_fill: i8) -> ZeroCvCache {
    let mut leaf_cvs = [[0u8; 32]; ZERO_SEED_CHUNKS];
    for (i, cv) in leaf_cvs.iter_mut().enumerate() {
        *cv = blake3_keyed_const_chunk_cv(k_job, base_fill, ZERO_SEED_REGION_BYTES, i as u64);
    }

    let mut lvl1 = [[0u8; 32]; 4];
    for i in 0..4 {
        lvl1[i] = blake3_keyed_parent_cv(k_job, &leaf_cvs[i * 2], &leaf_cvs[i * 2 + 1], false);
    }

    let mut lvl2 = [[0u8; 32]; 2];
    for i in 0..2 {
        lvl2[i] = blake3_keyed_parent_cv(k_job, &lvl1[i * 2], &lvl1[i * 2 + 1], false);
    }

    let subtree_root = blake3_keyed_parent_cv(k_job, &lvl2[0], &lvl2[1], true);

    ZeroCvCache {
        leaf_cvs,
        subtree_root,
    }
}

/// Precomputes the `8` leaf CVs and 3-level subtree root of an `8,192 B` zero-seed prefix.
pub fn compute_zero_cv_cache(k_job: &[u8; 32]) -> ZeroCvCache {
    compute_const_cv_cache(k_job, 0)
}

/// Reference check confirming uncached `8,192 B` constant-fill `blake3::keyed_hash` matches
/// [`compute_const_cv_cache`].
pub fn uncached_const_seed_root(k_job: &[u8; 32], base_fill: i8) -> [u8; 32] {
    let filled = [base_fill as u8; ZERO_SEED_REGION_BYTES];
    *blake3::keyed_hash(k_job, &filled).as_bytes()
}

/// Reference check confirming uncached `8,192 B` all-zero `blake3::keyed_hash` equals [`compute_zero_cv_cache`].
pub fn uncached_zero_seed_root(k_job: &[u8; 32]) -> [u8; 32] {
    uncached_const_seed_root(k_job, 0)
}

// ── Exact `pearl-blake3` Merkle Tree & Multi-Leaf Proof Operations ─────────

/// Folds `leaf_cvs` bottom-up using exact `pearl-blake3::MerkleTree` rules:
/// odd trailing nodes when `level.len() > 2` are promoted unchanged (`next[last] = prev[last]`).
pub fn fold_merkle_tree(key: &[u8; 32], leaf_cvs: &[[u8; 32]]) -> Vec<Vec<[u8; 32]>> {
    assert!(!leaf_cvs.is_empty(), "Merkle tree requires >= 1 leaf");
    let mut levels = Vec::new();
    levels.push(leaf_cvs.to_vec());

    while levels.last().unwrap().len() > 2 {
        let prev = levels.last().unwrap();
        let next: Vec<[u8; 32]> = prev
            .par_chunks(2)
            .map(|pair| {
                if pair.len() == 2 {
                    blake3_keyed_parent_cv(key, &pair[0], &pair[1], false)
                } else {
                    pair[0]
                }
            })
            .collect();
        levels.push(next);
    }

    let last = levels.last().unwrap();
    if last.len() == 2 {
        let root = blake3_keyed_parent_cv(key, &last[0], &last[1], true);
        levels.push(vec![root]);
    }
    levels
}

/// Encodes a 64-bit nonce as 16 base-16 nibbles (`0..=15`) in bytes `0..16` of a `1,024 B` leaf.
/// Every byte stays strictly inside signed `int7` range `[-64, 64]`.
pub fn encode_nonce_leaf(nonce: u64) -> [u8; MERKLE_CHUNK_BYTES] {
    let mut chunk = [0u8; MERKLE_CHUNK_BYTES];
    for (i, slot) in chunk[..16].iter_mut().enumerate() {
        *slot = ((nonce >> (i * 4)) & 0x0F) as u8;
    }
    chunk
}

/// Computes the sorted unique `1,024 B` leaf indices covering the specified rows of length `row_len`.
pub fn compute_leaf_indices_from_rows(row_indices: &[usize], row_len: usize) -> Vec<usize> {
    let mut indices = BTreeSet::new();
    for &row in row_indices {
        let first = (row * row_len) / MERKLE_CHUNK_BYTES;
        let last = ((row + 1) * row_len - 1) / MERKLE_CHUNK_BYTES;
        for idx in first..=last {
            indices.insert(idx);
        }
    }
    indices.into_iter().collect()
}

/// Compact O(log N) (`<= 24` sibling CVs = `<= 768 B` payload) spine cache for patching a single
/// nonce leaf (`nonce_leaf_idx`) without keeping `64–267 MiB` of matrix leaves on the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonceSpineCache {
    pub key: [u8; 32],
    pub total_leaves: usize,
    pub leaf_idx: usize,
    pub unpatched_root: [u8; 32],
    /// `siblings[lvl]` holds the sibling CV at tree level `lvl`, or `None` if the spine node at
    /// `lvl` is an odd trailing node promoted unchanged.
    pub siblings: Vec<Option<[u8; 32]>>,
}

impl NonceSpineCache {
    /// Returns the number of parent-folding transitions in a tree with `total_leaves` leaves.
    pub fn num_transitions(total_leaves: usize) -> usize {
        let mut len = total_leaves;
        let mut transitions = 0usize;
        while len > 1 {
            len = len.div_ceil(2);
            transitions += 1;
        }
        transitions
    }

    /// Computes `(cur_idx, cur_hash)` at every tree level `0..=siblings.len()` when leaf
    /// `self.leaf_idx` is patched with `patched_cv`. Runs in O(log N) (`<= 24` compressions).
    pub fn compute_patched_spine(&self, patched_cv: [u8; 32]) -> Vec<(usize, [u8; 32])> {
        let mut out = Vec::with_capacity(self.siblings.len() + 1);
        let mut cur_idx = self.leaf_idx;
        let mut cur_hash = patched_cv;
        out.push((cur_idx, cur_hash));

        for (lvl, sib_opt) in self.siblings.iter().enumerate() {
            let is_root = lvl + 1 == self.siblings.len();
            if let Some(sib) = sib_opt {
                cur_hash = if cur_idx % 2 == 0 {
                    blake3_keyed_parent_cv(&self.key, &cur_hash, sib, is_root)
                } else {
                    blake3_keyed_parent_cv(&self.key, sib, &cur_hash, is_root)
                };
            }
            cur_idx /= 2;
            out.push((cur_idx, cur_hash));
        }

        out
    }

    /// Computes the updated Merkle root when leaf `self.leaf_idx` is patched with `patched_cv`
    /// in O(log N) compressions (< 2 us).
    pub fn root_with_patched_leaf(&self, patched_cv: [u8; 32]) -> [u8; 32] {
        self.compute_patched_spine(patched_cv)
            .last()
            .map(|&(_, h)| h)
            .unwrap_or([0u8; 32])
    }
}

/// Number of nodes at tree level `lvl` for a Merkle tree with `total_leaves` leaves.
#[inline]
pub fn merkle_level_len(total_leaves: usize, lvl: usize) -> usize {
    if total_leaves == 0 {
        return 0;
    }
    if lvl >= usize::BITS as usize {
        return 1;
    }
    ((total_leaves - 1) >> lvl) + 1
}

/// Computes the exact constant-fill `pearl-blake3` subtree node at `(target_lvl, target_idx)` on
/// demand without materializing the full tree on the host.
///
/// Correctly sets `is_root = false` for all subtrees strictly below the full tree's single root
/// level even when a partial odd-tail block happens to contain 2 leaves.
pub fn compute_const_subtree_node(
    key: &[u8; 32],
    total_leaves: usize,
    base_fill: i8,
    total_bytes: usize,
    target_lvl: usize,
    target_idx: usize,
) -> [u8; 32] {
    if target_lvl == 0 {
        return blake3_keyed_const_chunk_cv(key, base_fill, total_bytes, target_idx as u64);
    }

    let shift = target_lvl.min(usize::BITS as usize - 1);
    let start_leaf = target_idx.saturating_mul(1usize << shift);
    let end_leaf = ((target_idx + 1).saturating_mul(1usize << shift)).min(total_leaves);

    let count = end_leaf.saturating_sub(start_leaf);
    let mut cur: Vec<[u8; 32]> = if count >= 128 {
        let num_chunks = count.div_ceil(64);
        (0..num_chunks)
            .into_par_iter()
            .flat_map(|c| {
                let s = start_leaf + c * 64;
                let e = (s + 64).min(end_leaf);
                compute_const_leaf_range(key, base_fill, total_bytes, s, e)
            })
            .collect()
    } else {
        compute_const_leaf_range(key, base_fill, total_bytes, start_leaf, end_leaf)
    };

    for step in 0..target_lvl {
        if cur.len() <= 1 {
            continue;
        }
        let next_global_len = merkle_level_len(total_leaves, step + 1);
        let is_root = next_global_len == 1 && (step + 1) == target_lvl;
        let next: Vec<[u8; 32]> = if cur.len() >= 256 {
            cur.par_chunks(2)
                .map(|pair| {
                    if pair.len() == 2 {
                        blake3_keyed_parent_cv(key, &pair[0], &pair[1], is_root)
                    } else {
                        pair[0]
                    }
                })
                .collect()
        } else {
            cur.chunks(2)
                .map(|pair| {
                    if pair.len() == 2 {
                        blake3_keyed_parent_cv(key, &pair[0], &pair[1], is_root)
                    } else {
                        pair[0]
                    }
                })
                .collect()
        };
        cur = next;
    }

    cur.first().copied().unwrap_or([0u8; 32])
}

/// Computes the exact all-zero `pearl-blake3` subtree node at `(target_lvl, target_idx)` on demand
/// without materializing the full tree on the host.
pub fn compute_zero_subtree_node(
    key: &[u8; 32],
    total_leaves: usize,
    target_lvl: usize,
    target_idx: usize,
) -> [u8; 32] {
    compute_const_subtree_node(
        key,
        total_leaves,
        0,
        total_leaves.saturating_mul(MERKLE_CHUNK_BYTES),
        target_lvl,
        target_idx,
    )
}

/// Precomputed constant-fill matrix Merkle tree (default `base_fill = 0i8` or `63i8` (`0x3F`) for
/// `compact128`) allowing sub-microsecond single-leaf nonce patching and proofs.
///
/// Supports both full level storage (`cut_level == 0`) and compact sparse storage (`cut_level > 0`,
/// keeping only top levels `cut_level..=top` plus an optional O(log N) [`NonceSpineCache`]) with
/// lazy on-demand subtree opening inside [`Self::open_multileaf_proof`].
#[derive(Debug, Clone)]
pub struct ZeroMatrixMerkleTree {
    pub key: [u8; 32],
    pub total_leaves: usize,
    pub levels: Vec<Vec<[u8; 32]>>,
    cut_level: usize,
    nonce_spine: Option<NonceSpineCache>,
    base_fill: i8,
    total_bytes: usize,
}

impl ZeroMatrixMerkleTree {
    /// Wraps full GPU-computed or CPU-computed zero-fill Merkle levels (`cut_level = 0`).
    pub fn from_levels(key: [u8; 32], levels: Vec<Vec<[u8; 32]>>) -> Result<Self, String> {
        let total_leaves = levels.first().map(|l| l.len()).unwrap_or(0);
        Self::from_levels_with_fill(
            key,
            levels,
            0,
            total_leaves.saturating_mul(MERKLE_CHUNK_BYTES),
        )
    }

    /// Wraps full GPU-computed or CPU-computed constant-fill Merkle levels (`cut_level = 0`).
    pub fn from_levels_with_fill(
        key: [u8; 32],
        levels: Vec<Vec<[u8; 32]>>,
        base_fill: i8,
        total_bytes: usize,
    ) -> Result<Self, String> {
        if levels.is_empty() || levels[0].len() < 2 {
            return Err("ZeroMatrixMerkleTree requires >= 2 leaves".to_string());
        }
        if !(-64..=64).contains(&base_fill) {
            return Err(format!("base_fill={base_fill} out of consensus range [-64, 64]"));
        }
        let total_leaves = levels[0].len();
        if total_bytes.div_ceil(MERKLE_CHUNK_BYTES) != total_leaves {
            return Err(format!(
                "total_bytes={total_bytes} does not match total_leaves={total_leaves}"
            ));
        }
        Ok(Self {
            key,
            total_leaves,
            levels,
            cut_level: 0,
            nonce_spine: None,
            base_fill,
            total_bytes,
        })
    }

    /// Wraps compact top-level zero-fill Merkle hashes (`cut_level..=top`) and an optional O(log N)
    /// [`NonceSpineCache`], avoiding keeping `total_leaves` (`64–267 MiB`) on host memory.
    pub fn from_top_levels_and_spine(
        key: [u8; 32],
        total_leaves: usize,
        cut_level: usize,
        top_levels: Vec<Vec<[u8; 32]>>,
        nonce_spine: Option<NonceSpineCache>,
    ) -> Result<Self, String> {
        Self::from_top_levels_and_spine_with_fill(
            key,
            total_leaves,
            cut_level,
            top_levels,
            nonce_spine,
            0,
            total_leaves.saturating_mul(MERKLE_CHUNK_BYTES),
        )
    }

    /// Wraps compact top-level constant-fill Merkle hashes (`cut_level..=top`) and an optional
    /// O(log N) [`NonceSpineCache`].
    pub fn from_top_levels_and_spine_with_fill(
        key: [u8; 32],
        total_leaves: usize,
        cut_level: usize,
        top_levels: Vec<Vec<[u8; 32]>>,
        nonce_spine: Option<NonceSpineCache>,
        base_fill: i8,
        total_bytes: usize,
    ) -> Result<Self, String> {
        if total_leaves < 2 {
            return Err("ZeroMatrixMerkleTree requires >= 2 leaves".to_string());
        }
        if !(-64..=64).contains(&base_fill) {
            return Err(format!("base_fill={base_fill} out of consensus range [-64, 64]"));
        }
        if total_bytes.div_ceil(MERKLE_CHUNK_BYTES) != total_leaves {
            return Err(format!(
                "total_bytes={total_bytes} does not match total_leaves={total_leaves}"
            ));
        }
        if top_levels.is_empty() || top_levels.last().map(|l| l.len()) != Some(1) {
            return Err("top_levels must terminate in single root level".to_string());
        }
        let expected_cut_len = merkle_level_len(total_leaves, cut_level);
        if top_levels[0].len() != expected_cut_len {
            return Err(format!(
                "top_levels[0] len {} != expected {} at cut_level {}",
                top_levels[0].len(),
                expected_cut_len,
                cut_level
            ));
        }
        if let Some(ref spine) = nonce_spine {
            if spine.key != key || spine.total_leaves != total_leaves {
                return Err("NonceSpineCache key/total_leaves mismatch".to_string());
            }
            if spine.unpatched_root != top_levels.last().unwrap()[0] {
                return Err("NonceSpineCache unpatched_root mismatch".to_string());
            }
        }
        Ok(Self {
            key,
            total_leaves,
            levels: top_levels,
            cut_level,
            nonce_spine,
            base_fill,
            total_bytes,
        })
    }

    /// Constructs a minimal sparse tree backed solely by an O(log N) [`NonceSpineCache`]
    /// (`<= 768 B` payload + `32 B` root) and lazy CPU subtree computation on share hits.
    pub fn from_nonce_spine(spine: NonceSpineCache) -> Result<Self, String> {
        let total_bytes = spine.total_leaves.saturating_mul(MERKLE_CHUNK_BYTES);
        Self::from_nonce_spine_with_fill(spine, 0, total_bytes)
    }

    /// Constructs a minimal sparse constant-fill tree backed solely by a [`NonceSpineCache`].
    pub fn from_nonce_spine_with_fill(
        spine: NonceSpineCache,
        base_fill: i8,
        total_bytes: usize,
    ) -> Result<Self, String> {
        let cut_level = NonceSpineCache::num_transitions(spine.total_leaves);
        let root_vec = vec![vec![spine.unpatched_root]];
        Self::from_top_levels_and_spine_with_fill(
            spine.key,
            spine.total_leaves,
            cut_level,
            root_vec,
            Some(spine),
            base_fill,
            total_bytes,
        )
    }

    /// Reference CPU builder for all-zero (`0x00`) constant matrices.
    pub fn build_zero_tree(key: [u8; 32], total_leaves: usize) -> Self {
        Self::build_const_tree(
            key,
            total_leaves,
            0,
            total_leaves.saturating_mul(MERKLE_CHUNK_BYTES),
        )
    }

    /// Reference CPU builder for arbitrary constant-fill (`base_fill in -64..=64`) matrices,
    /// truncating the final partial leaf at `total_bytes` with `0u8` padding if needed.
    pub fn build_const_tree(
        key: [u8; 32],
        total_leaves: usize,
        base_fill: i8,
        total_bytes: usize,
    ) -> Self {
        assert!(
            (-64..=64).contains(&base_fill),
            "base_fill={base_fill} out of consensus range [-64, 64]"
        );
        assert_eq!(
            total_bytes.div_ceil(MERKLE_CHUNK_BYTES),
            total_leaves,
            "total_bytes={total_bytes} incompatible with total_leaves={total_leaves}"
        );
        let num_chunks = total_leaves.div_ceil(64);
        let leaf_cvs: Vec<[u8; 32]> = (0..num_chunks)
            .into_par_iter()
            .flat_map(|c| {
                let s = c * 64;
                let e = (s + 64).min(total_leaves);
                compute_const_leaf_range(&key, base_fill, total_bytes, s, e)
            })
            .collect();
        let levels = fold_merkle_tree(&key, &leaf_cvs);
        Self {
            key,
            total_leaves,
            levels,
            cut_level: 0,
            nonce_spine: None,
            base_fill,
            total_bytes,
        }
    }

    /// Streaming Rayon builder producing a compact sparse constant-fill tree (`<= cut_limit` nodes
    /// at `cut_level >= 1` plus optional [`NonceSpineCache`]) without storing all `total_leaves`
    /// CVs in host RAM.
    pub fn build_const_tree_compact(
        key: [u8; 32],
        total_leaves: usize,
        base_fill: i8,
        total_bytes: usize,
        cut_limit: usize,
        nonce_leaf_idx_opt: Option<usize>,
    ) -> Result<Self, String> {
        if total_leaves < 2 {
            return Err("ZeroMatrixMerkleTree requires >= 2 leaves".to_string());
        }
        if !(-64..=64).contains(&base_fill) {
            return Err(format!("base_fill={base_fill} out of consensus range [-64, 64]"));
        }
        if total_bytes.div_ceil(MERKLE_CHUNK_BYTES) != total_leaves {
            return Err(format!(
                "total_bytes={total_bytes} does not match total_leaves={total_leaves}"
            ));
        }
        if let Some(idx) = nonce_leaf_idx_opt {
            if idx >= total_leaves {
                return Err(format!(
                    "nonce_leaf_idx={idx} out of bounds for total_leaves={total_leaves}"
                ));
            }
        }

        if total_leaves == 2 {
            let leaves = compute_const_leaf_range(&key, base_fill, total_bytes, 0, 2);
            let root = blake3_keyed_parent_cv(&key, &leaves[0], &leaves[1], true);
            if let Some(idx) = nonce_leaf_idx_opt {
                let sib = if idx == 0 { leaves[1] } else { leaves[0] };
                let spine = NonceSpineCache {
                    key,
                    total_leaves: 2,
                    leaf_idx: idx,
                    unpatched_root: root,
                    siblings: vec![Some(sib)],
                };
                return Self::from_nonce_spine_with_fill(spine, base_fill, total_bytes);
            }
            return Self::from_top_levels_and_spine_with_fill(
                key,
                2,
                1,
                vec![vec![root]],
                None,
                base_fill,
                total_bytes,
            );
        }

        let eff_limit = cut_limit.max(2);
        let mut cut_level = 1usize;
        while merkle_level_len(total_leaves, cut_level) > eff_limit {
            cut_level += 1;
        }
        let num_blocks = merkle_level_len(total_leaves, cut_level);
        let block_size = 1usize << cut_level;
        let nonce_block_opt = nonce_leaf_idx_opt.map(|idx| idx / block_size);

        struct SubtreeBlockFold {
            node: [u8; 32],
            local_siblings: Option<Vec<Option<[u8; 32]>>>,
        }

        let block_results: Vec<SubtreeBlockFold> = (0..num_blocks)
            .into_par_iter()
            .map(|b| {
                let start = b * block_size;
                let end = ((b + 1) * block_size).min(total_leaves);
                let mut cur = compute_const_leaf_range(&key, base_fill, total_bytes, start, end);
                let mut local_idx_opt = if Some(b) == nonce_block_opt {
                    Some(nonce_leaf_idx_opt.unwrap() - start)
                } else {
                    None
                };
                let mut local_siblings = local_idx_opt.map(|_| Vec::with_capacity(cut_level));

                for _step in 0..cut_level {
                    if let (Some(c_idx), Some(sibs)) = (local_idx_opt, local_siblings.as_mut()) {
                        let sib = if c_idx % 2 == 1 {
                            Some(cur[c_idx - 1])
                        } else if c_idx + 1 < cur.len() {
                            Some(cur[c_idx + 1])
                        } else {
                            None
                        };
                        sibs.push(sib);
                        local_idx_opt = Some(c_idx / 2);
                    }
                    if cur.len() > 1 {
                        let mut next = Vec::with_capacity(cur.len().div_ceil(2));
                        for pair in cur.chunks(2) {
                            if pair.len() == 2 {
                                next.push(blake3_keyed_parent_cv(&key, &pair[0], &pair[1], false));
                            } else {
                                next.push(pair[0]);
                            }
                        }
                        cur = next;
                    }
                }
                SubtreeBlockFold {
                    node: cur[0],
                    local_siblings,
                }
            })
            .collect();

        let mut cut_nodes = Vec::with_capacity(num_blocks);
        let mut lower_siblings: Option<Vec<Option<[u8; 32]>>> = None;
        for blk in block_results {
            cut_nodes.push(blk.node);
            if blk.local_siblings.is_some() {
                lower_siblings = blk.local_siblings;
            }
        }

        let top_levels = fold_merkle_tree(&key, &cut_nodes);
        let unpatched_root = top_levels
            .last()
            .and_then(|l| l.first())
            .copied()
            .unwrap_or([0u8; 32]);

        let spine = if let Some(orig_leaf_idx) = nonce_leaf_idx_opt {
            let mut siblings = lower_siblings.unwrap_or_default();
            let mut c_idx = orig_leaf_idx / block_size;
            for level_vec in top_levels.iter().take(top_levels.len().saturating_sub(1)) {
                let sib = if c_idx % 2 == 1 {
                    Some(level_vec[c_idx - 1])
                } else if c_idx + 1 < level_vec.len() {
                    Some(level_vec[c_idx + 1])
                } else {
                    None
                };
                siblings.push(sib);
                c_idx /= 2;
            }
            Some(NonceSpineCache {
                key,
                total_leaves,
                leaf_idx: orig_leaf_idx,
                unpatched_root,
                siblings,
            })
        } else {
            None
        };

        Self::from_top_levels_and_spine_with_fill(
            key,
            total_leaves,
            cut_level,
            top_levels,
            spine,
            base_fill,
            total_bytes,
        )
    }

    /// Extracts an O(log N) [`NonceSpineCache`] for `leaf_idx` from this tree.
    pub fn extract_nonce_spine(&self, leaf_idx: usize) -> Option<NonceSpineCache> {
        if leaf_idx >= self.total_leaves {
            return None;
        }
        let transitions = NonceSpineCache::num_transitions(self.total_leaves);
        let mut siblings = Vec::with_capacity(transitions);
        let mut cur = leaf_idx;
        let mut len = self.total_leaves;
        for lvl in 0..transitions {
            let sib = if cur % 2 == 1 {
                Some(self.unpatched_node_at(lvl, cur - 1))
            } else if cur + 1 < len {
                Some(self.unpatched_node_at(lvl, cur + 1))
            } else {
                None
            };
            siblings.push(sib);
            cur /= 2;
            len = len.div_ceil(2);
        }
        Some(NonceSpineCache {
            key: self.key,
            total_leaves: self.total_leaves,
            leaf_idx,
            unpatched_root: self.root(),
            siblings,
        })
    }

    /// Returns a reference to the optional cached [`NonceSpineCache`].
    pub fn nonce_spine(&self) -> Option<&NonceSpineCache> {
        self.nonce_spine.as_ref()
    }

    /// Returns the first level index materialized in `self.levels` (`0` for full trees).
    pub const fn cut_level(&self) -> usize {
        self.cut_level
    }

    /// Returns the constant fill value (`0i8` for standard zero matrices, `63i8` for `compact128`).
    pub const fn base_fill(&self) -> i8 {
        self.base_fill
    }

    /// Returns the total matrix byte length represented by this tree (`rows * k`).
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Unpatched constant-fill Merkle root.
    pub fn root(&self) -> [u8; 32] {
        self.levels.last().and_then(|l| l.first()).copied().unwrap_or([0u8; 32])
    }

    fn unpatched_node_at(&self, lvl: usize, idx: usize) -> [u8; 32] {
        if lvl >= self.cut_level {
            if let Some(level) = self.levels.get(lvl - self.cut_level) {
                if let Some(&val) = level.get(idx) {
                    return val;
                }
            }
        }
        compute_const_subtree_node(
            &self.key,
            self.total_leaves,
            self.base_fill,
            self.total_bytes,
            lvl,
            idx,
        )
    }

    fn compute_patched_spine(
        &self,
        leaf_idx: usize,
        patched_cv: [u8; 32],
    ) -> Vec<(usize, [u8; 32])> {
        if let Some(ref cached) = self.nonce_spine {
            if cached.leaf_idx == leaf_idx {
                return cached.compute_patched_spine(patched_cv);
            }
        }

        let transitions = NonceSpineCache::num_transitions(self.total_leaves);
        let mut spine = Vec::with_capacity(transitions + 1);
        let mut cur_idx = leaf_idx;
        let mut cur_hash = patched_cv;
        let mut len = self.total_leaves;
        spine.push((cur_idx, cur_hash));

        for lvl in 0..transitions {
            let is_root = lvl + 1 == transitions;
            if cur_idx % 2 == 0 {
                if cur_idx + 1 < len {
                    let sib = self.unpatched_node_at(lvl, cur_idx + 1);
                    cur_hash = blake3_keyed_parent_cv(&self.key, &cur_hash, &sib, is_root);
                }
            } else {
                let sib = self.unpatched_node_at(lvl, cur_idx - 1);
                cur_hash = blake3_keyed_parent_cv(&self.key, &sib, &cur_hash, is_root);
            }
            cur_idx /= 2;
            len = len.div_ceil(2);
            spine.push((cur_idx, cur_hash));
        }

        spine
    }

    /// Computes the updated Merkle root when leaf `leaf_idx` is replaced with `patched_cv`
    /// in O(log N) compressions (< 2 us).
    pub fn root_with_patched_leaf(&self, leaf_idx: usize, patched_cv: [u8; 32]) -> [u8; 32] {
        self.compute_patched_spine(leaf_idx, patched_cv)
            .last()
            .map(|&(_, h)| h)
            .unwrap_or([0u8; 32])
    }

    /// Generates an exact `pearl-blake3` multi-leaf [`MerkleProof`] for `leaf_indices`,
    /// optionally applying a single-leaf nonce patch at `(patched_idx, patched_cv, patched_data)`.
    pub fn open_multileaf_proof(
        &self,
        leaf_indices: &[usize],
        patched_leaf: Option<(usize, [u8; 32], [u8; MERKLE_CHUNK_BYTES])>,
    ) -> MerkleProof {
        assert!(!leaf_indices.is_empty(), "leaf_indices must be non-empty");
        let unique: BTreeSet<usize> = leaf_indices.iter().copied().collect();
        assert!(
            *unique.last().unwrap() < self.total_leaves,
            "leaf index out of bounds"
        );

        let spine = patched_leaf
            .as_ref()
            .map(|&(idx, cv, _)| self.compute_patched_spine(idx, cv))
            .unwrap_or_default();

        let node_at = |lvl: usize, idx: usize| -> [u8; 32] {
            if let Some(&(p_idx, p_hash)) = spine.get(lvl) {
                if p_idx == idx {
                    return p_hash;
                }
            }
            self.unpatched_node_at(lvl, idx)
        };

        let root = if let Some(&(_, r)) = spine.last() {
            r
        } else {
            self.root()
        };

        let sorted_indices: Vec<usize> = unique.iter().copied().collect();
        let leaf_data: Vec<[u8; MERKLE_CHUNK_BYTES]> = sorted_indices
            .iter()
            .map(|&idx| {
                if let Some((p_idx, _, ref p_data)) = patched_leaf {
                    if idx == p_idx {
                        return *p_data;
                    }
                }
                const_leaf_bytes(self.base_fill, self.total_bytes, idx)
            })
            .collect();

        let mut siblings = Vec::new();
        let mut current_set = unique;
        let mut level_len = self.total_leaves;
        let mut level = 0usize;

        while level_len > 1 && !current_set.is_empty() {
            for &i in &current_set {
                if i % 2 == 1 {
                    if !current_set.contains(&(i - 1)) {
                        siblings.push(node_at(level, i - 1));
                    }
                } else if !current_set.contains(&(i + 1)) && (i + 1) < level_len {
                    siblings.push(node_at(level, i + 1));
                }
            }
            current_set = current_set.iter().map(|&i| i / 2).collect();
            level_len = level_len.div_ceil(2);
            level += 1;
        }

        MerkleProof {
            leaf_data,
            leaf_indices: sorted_indices,
            total_leaves: self.total_leaves,
            root,
            siblings,
        }
    }
}

/// Reconstructs the Merkle root of a `pearl-blake3::MerkleProof`. Returns `None` on malformed shape.
pub fn merkle_proof_compute_root(proof: &MerkleProof, key: &[u8; 32]) -> Option<[u8; 32]> {
    if proof.leaf_indices.is_empty()
        || proof.leaf_indices.len() != proof.leaf_data.len()
        || !proof.leaf_indices.windows(2).all(|w| w[0] < w[1])
        || proof.total_leaves < 2
        || *proof.leaf_indices.last()? >= proof.total_leaves
    {
        return None;
    }

    let mut current: BTreeMap<usize, [u8; 32]> = proof
        .leaf_indices
        .iter()
        .zip(proof.leaf_data.iter())
        .map(|(&idx, data)| (idx, blake3_keyed_chunk_cv(key, data, idx as u64)))
        .collect();

    let mut level_len = proof.total_leaves;
    let mut sib_iter = proof.siblings.iter();

    while level_len > 2 {
        let mut next: BTreeMap<usize, [u8; 32]> = BTreeMap::new();
        for (&i, &cv) in &current {
            if i % 2 == 0 {
                let right = if let Some(&r) = current.get(&(i + 1)) {
                    Some(r)
                } else if (i + 1) < level_len {
                    Some(*sib_iter.next()?)
                } else {
                    None
                };
                let parent = match right {
                    Some(r) => blake3_keyed_parent_cv(key, &cv, &r, false),
                    None => cv,
                };
                next.insert(i / 2, parent);
            } else if current.contains_key(&(i - 1)) {
                continue;
            } else {
                let left = *sib_iter.next()?;
                next.insert(i / 2, blake3_keyed_parent_cv(key, &left, &cv, false));
            }
        }
        current = next;
        level_len = level_len.div_ceil(2);
    }

    let left = match current.get(&0) {
        Some(&v) => v,
        None => *sib_iter.next()?,
    };
    let right = match current.get(&1) {
        Some(&v) => v,
        None => *sib_iter.next()?,
    };

    if sib_iter.next().is_some() {
        return None;
    }

    Some(blake3_keyed_parent_cv(key, &left, &right, true))
}

/// Verifies a multi-leaf [`MerkleProof`] against `key`.
pub fn verify_merkle_proof(
    key: &[u8; 32],
    proof: &MerkleProof,
    matrix_name: &'static str,
) -> Result<(), VerifyError> {
    let computed = merkle_proof_compute_root(proof, key).ok_or_else(|| {
        VerifyError::MerkleMismatch {
            matrix: matrix_name,
            detail: "malformed MerkleProof shape or sibling count".to_string(),
        }
    })?;
    if computed != proof.root {
        return Err(VerifyError::MerkleMismatch {
            matrix: matrix_name,
            detail: format!(
                "reconstructed root {} != proof root {}",
                hex::encode(computed),
                hex::encode(proof.root)
            ),
        });
    }
    Ok(())
}

/// Extracts `length` contiguous bytes starting at byte offset `global_start` from `proof`.
pub fn extract_bytes_from_proof(
    proof: &MerkleProof,
    global_start: usize,
    length: usize,
) -> Result<Vec<u8>, String> {
    let mut result = vec![0u8; length];
    let global_end = global_start
        .checked_add(length)
        .ok_or_else(|| "byte range overflow".to_string())?;
    let mut copied = 0usize;

    for (&leaf_idx, data) in proof.leaf_indices.iter().zip(proof.leaf_data.iter()) {
        let leaf_start = leaf_idx * MERKLE_CHUNK_BYTES;
        let leaf_end = leaf_start + MERKLE_CHUNK_BYTES;
        if leaf_start < global_end && global_start < leaf_end {
            let copy_start = global_start.max(leaf_start);
            let copy_end = global_end.min(leaf_end);
            let len = copy_end - copy_start;
            result[copy_start - global_start..][..len]
                .copy_from_slice(&data[copy_start - leaf_start..][..len]);
            copied += len;
        }
    }

    if copied != length {
        return Err(format!(
            "missing bytes at offset {global_start} (copied {copied}/{length})"
        ));
    }
    Ok(result)
}

/// Extracts `row_indices` strips of length `k` from `proof` and enforces range `[-64, 64]`.
pub fn extract_rows_from_proof(
    proof: &MerkleProof,
    row_indices: &[usize],
    k: usize,
    matrix_name: &'static str,
) -> Result<Vec<Vec<i8>>, VerifyError> {
    let mut rows = Vec::with_capacity(row_indices.len());
    for &row in row_indices {
        let bytes = extract_bytes_from_proof(proof, row * k, k).map_err(|detail| {
            VerifyError::MerkleMismatch {
                matrix: matrix_name,
                detail,
            }
        })?;
        let mut strip = Vec::with_capacity(k);
        for (col, b) in bytes.into_iter().enumerate() {
            let val = b as i8;
            if !(-64..=64).contains(&val) {
                return Err(VerifyError::InvalidValueRange {
                    matrix: matrix_name,
                    row,
                    col,
                    val,
                });
            }
            strip.push(val);
        }
        rows.push(strip);
    }
    Ok(rows)
}

// ── Exact Pearl Noise & Jackpot Arithmetic ──────────────────────────────────

/// Keyed BLAKE3 block generator matching `zk_pow::circuit::pearl_noise::get_random_hash`.
#[inline]
pub fn get_random_hash(
    index: usize,
    seed: &[u8; 32],
    key: &[u8; 32],
    prepend_index: usize,
) -> [u8; 32] {
    let mut message = [0u8; 64];
    let prepend_value = (1 + index) as i32;
    message[prepend_index * 4..prepend_index * 4 + 4]
        .copy_from_slice(&prepend_value.to_le_bytes());
    message[32..64].copy_from_slice(seed);
    *blake3::keyed_hash(key, &message).as_bytes()
}

/// High 32 bits of the 64-bit unsigned product `a * b`.
#[inline]
pub const fn mul_hi_u32(a: u32, b: u32) -> u32 {
    ((a as u64 * b as u64) >> 32) as u32
}

/// Generates dense uniform random `r`-column slices for `row_indices` (`prepend_index = 0`).
pub fn generate_uniform_random_matrix(
    seed: &[u8; 32],
    key: &[u8; 32],
    row_indices: &[usize],
    num_cols: usize,
) -> Vec<Vec<i8>> {
    const RANGE_MASK: u8 = 63;
    const ZERO_POINT_TRANSLATION: i8 = 32;

    row_indices
        .par_iter()
        .map(|&row_idx| {
            let start_idx = row_idx * num_cols;
            let first_blk = start_idx / 32;
            let last_blk = (start_idx + num_cols).div_ceil(32);
            let mut row = Vec::with_capacity(num_cols);
            for block in first_blk..last_blk {
                let hash = get_random_hash(block, seed, key, 0);
                for (k, byte) in hash.into_iter().enumerate() {
                    let idx = block * 32 + k;
                    if idx >= start_idx && idx < start_idx + num_cols {
                        row.push((byte & RANGE_MASK) as i8 - ZERO_POINT_TRANSLATION);
                    }
                }
            }
            row
        })
        .collect()
}

/// Generates `k` sparse difference pairs `[pos_idx, neg_idx]` in `0..noise_rank` (`prepend_index = 1`).
pub fn generate_permutation_matrix(
    seed: &[u8; 32],
    key: &[u8; 32],
    k: usize,
    noise_rank: usize,
) -> Vec<[u32; 2]> {
    const LINES_PER_HASH: usize = 32 / 4;
    let rank_mask = (noise_rank - 1) as u32;
    let mut res = vec![[0u32; 2]; k];

    res.par_chunks_mut(LINES_PER_HASH)
        .enumerate()
        .for_each(|(i, chunk)| {
            let random_hash = get_random_hash(i, seed, key, 1);
            for (j, slot) in chunk.iter_mut().enumerate() {
                let random_uint32 = u32::from_le_bytes([
                    random_hash[j * 4],
                    random_hash[j * 4 + 1],
                    random_hash[j * 4 + 2],
                    random_hash[j * 4 + 3],
                ]);
                let first_idx = random_uint32 & rank_mask;
                let second_idx =
                    first_idx ^ (1 + mul_hi_u32((noise_rank - 1) as u32, random_uint32));
                *slot = [first_idx, second_idx];
            }
        });

    res
}

fn matvec_sparse_perm(perm: &[[u32; 2]], vec: &[i8]) -> Vec<i8> {
    perm.iter()
        .map(|&[first_idx, second_idx]| {
            let pos = vec[first_idx as usize] as i32;
            let neg = vec[second_idx as usize] as i32;
            (pos - neg) as i8
        })
        .collect()
}

/// Computes `(noise_a, noise_b_t)` for the specified row/column slices matching `pearl_noise::compute_noise`.
pub fn compute_noise_for_indices(
    k: usize,
    noise_rank: usize,
    commitment_hash: ([u8; 32], [u8; 32]),
    a_rows_indices: &[usize],
    b_cols_indices: &[usize],
) -> (Vec<Vec<i8>>, Vec<Vec<i8>>) {
    let (b_noise_seed, a_noise_seed) = commitment_hash;

    let e_al = generate_uniform_random_matrix(&SEED_LABEL_A, &a_noise_seed, a_rows_indices, noise_rank);
    let e_ar_t = generate_permutation_matrix(&SEED_LABEL_A, &a_noise_seed, k, noise_rank);

    let e_bl = generate_permutation_matrix(&SEED_LABEL_B, &b_noise_seed, k, noise_rank);
    let e_br_t = generate_uniform_random_matrix(&SEED_LABEL_B, &b_noise_seed, b_cols_indices, noise_rank);

    let noise_a: Vec<Vec<i8>> = e_al
        .par_iter()
        .map(|row| matvec_sparse_perm(&e_ar_t, row))
        .collect();
    let noise_b_t: Vec<Vec<i8>> = e_br_t
        .par_iter()
        .map(|col| matvec_sparse_perm(&e_bl, col))
        .collect();

    (noise_a, noise_b_t)
}

/// Computes the 16-word XOR-rotated jackpot message over `k` reduction elements.
///
/// Matches `zk_pow::circuit::chip::jackpot::helper::compute_jackpot`:
/// accumulators persist across slices `ll = r, 2r, ..., k`, XOR-fold across the `h x w` tile after
/// each `r`-step slice, and fold via `rotl(msg[tid], 13) ^ xored_tile`.
#[allow(clippy::too_many_arguments)]
pub fn compute_jackpot(
    h: usize,
    w: usize,
    k: usize,
    r: usize,
    s_a: &[Vec<i8>],
    s_b: &[Vec<i8>],
    noise_a: &[Vec<i8>],
    noise_b_t: &[Vec<i8>],
) -> [u32; JACKPOT_WORDS] {
    let mut jackpot = vec![0i32; h * w];
    let mut jackpot_msg = [0u32; JACKPOT_WORDS];

    for (slice_idx, ll) in (r..=k).step_by(r).enumerate() {
        for u in 0..h {
            for v in 0..w {
                let mut acc = jackpot[u * w + v];
                for l in (ll - r)..ll {
                    let a_val = (s_a[u][l] as i32) + (noise_a[u][l] as i32);
                    let b_val = (s_b[v][l] as i32) + (noise_b_t[v][l] as i32);
                    acc = acc.wrapping_add(a_val * b_val);
                }
                jackpot[u * w + v] = acc;
            }
        }
        let xored_tile = jackpot.iter().fold(0u32, |acc, &x| acc ^ (x as u32));
        let tid = slice_idx % JACKPOT_WORDS;
        jackpot_msg[tid] = jackpot_msg[tid].rotate_left(LROT_PER_TILE) ^ xored_tile;
    }

    jackpot_msg
}

/// Hashes the 16-word `jackpot_msg` (64 LE bytes) with keyed BLAKE3 under `a_noise_seed`.
pub fn compute_jackpot_hash(jackpot_msg: &[u32; JACKPOT_WORDS], a_noise_seed: &[u8; 32]) -> [u8; 32] {
    let mut msg = [0u8; 64];
    for (i, &word) in jackpot_msg.iter().enumerate() {
        msg[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    *blake3::keyed_hash(a_noise_seed, &msg).as_bytes()
}

// ── 256-Bit Target Scaling & Little-Endian Bound Comparison ─────────────────

/// Converts a 32-byte big-endian target to 8 little-endian `u32` words (`[0]` = LSW, `[7]` = MSW).
#[inline]
pub fn target_be_to_words_le(target_be: &[u8; 32]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for (i, slot) in out.iter_mut().enumerate() {
        let be_off = (7 - i) * 4;
        *slot = u32::from_be_bytes([
            target_be[be_off],
            target_be[be_off + 1],
            target_be[be_off + 2],
            target_be[be_off + 3],
        ]);
    }
    out
}

/// Converts 8 little-endian `u32` words (`[0]` = LSW, `[7]` = MSW) back to a 32-byte big-endian array.
#[inline]
pub fn words_le_to_target_be(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, &word) in words.iter().enumerate() {
        let be_off = (7 - i) * 4;
        out[be_off..be_off + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Scales `target_be` by `penalized_adjustment_factor(config)` matching `zk-pow::penalized_target_bound`.
///
/// Returns `None` if `factor == 0` or `target * factor > U256::MAX` (unusable target).
pub fn penalized_target_bound_le(
    target_be: &[u8; 32],
    config: &MiningConfiguration,
) -> Option<[u32; 8]> {
    let factor = config.penalized_adjustment_factor() as u128;
    if factor == 0 {
        return None;
    }
    let src = target_be_to_words_le(target_be);
    let mut out = [0u32; 8];
    let mut carry = 0u128;
    for i in 0..8 {
        let prod = u128::from(src[i]) * factor + carry;
        out[i] = prod as u32;
        carry = prod >> 32;
    }
    if carry != 0 {
        return None;
    }
    Some(out)
}

/// Returns `true` iff `U256::from_little_endian(hash_jackpot) <= U256(bound_le)`.
#[inline]
pub fn meets_bound_le(hash_jackpot: &[u8; 32], bound_le: &[u32; 8]) -> bool {
    let hash_words = bytes_to_words_le(hash_jackpot);
    for i in (0..8).rev() {
        if hash_words[i] < bound_le[i] {
            return true;
        }
        if hash_words[i] > bound_le[i] {
            return false;
        }
    }
    true
}

// ── Full Pearl Proof Builder (Constant Matrices + Nonce Leaf) & Verifier Gate ───

/// Assembles a dense constant-fill (`base_fill in -64..=64`) [`PlainProof`] by patching `nonce` at
/// `nonce_leaf_idx` of `A` and opening `config.rows_pattern.indices_with_offset(tile_row)` in `A`
/// and `config.cols_pattern.indices_with_offset(tile_col)` in `B^T`.
#[allow(clippy::too_many_arguments)]
pub fn build_dense_const_plain_proof_with_config(
    config: &MiningConfiguration,
    m: u32,
    n: u32,
    a_tree: &ZeroMatrixMerkleTree,
    b_tree: &ZeroMatrixMerkleTree,
    nonce_leaf_idx: usize,
    nonce: u64,
    tile_row: u32,
    tile_col: u32,
    base_fill: i8,
) -> Result<PlainProof, VerifyError> {
    if (config.rank as usize) < PEARL_BASE_RANK {
        return Err(VerifyError::InvalidParams(format!(
            "rank {} violates consensus minimum >= {}",
            config.rank, PEARL_BASE_RANK
        )));
    }
    if !(-64..=64).contains(&base_fill) {
        return Err(VerifyError::InvalidParams(format!(
            "base_fill {base_fill} out of allowed consensus range [-64, 64]"
        )));
    }
    if a_tree.base_fill() != base_fill {
        return Err(VerifyError::MerkleMismatch {
            matrix: "A",
            detail: format!(
                "tree base_fill {} != requested {base_fill}",
                a_tree.base_fill()
            ),
        });
    }
    if b_tree.base_fill() != base_fill {
        return Err(VerifyError::MerkleMismatch {
            matrix: "B",
            detail: format!(
                "tree base_fill {} != requested {base_fill}",
                b_tree.base_fill()
            ),
        });
    }
    if base_fill != 0 {
        let expected_a_bytes = (m as usize).saturating_mul(config.common_dim as usize);
        if a_tree.total_bytes() != expected_a_bytes {
            return Err(VerifyError::MerkleMismatch {
                matrix: "A",
                detail: format!(
                    "tree total_bytes {} != expected {expected_a_bytes}",
                    a_tree.total_bytes()
                ),
            });
        }
        let expected_b_bytes = (n as usize).saturating_mul(config.common_dim as usize);
        if b_tree.total_bytes() != expected_b_bytes {
            return Err(VerifyError::MerkleMismatch {
                matrix: "B",
                detail: format!(
                    "tree total_bytes {} != expected {expected_b_bytes}",
                    b_tree.total_bytes()
                ),
            });
        }
    }
    let h = config.rows_pattern.size();
    let w = config.cols_pattern.size();
    if tile_row.saturating_add(config.rows_pattern.max()) >= m
        || !config.rows_pattern.offset_is_valid(tile_row)
    {
        return Err(VerifyError::OutOfBoundsCheckerCoord {
            row: tile_row,
            col: tile_col,
            max_row: m,
            max_col: n,
            tile_h: h,
            tile_w: w,
        });
    }
    if tile_col.saturating_add(config.cols_pattern.max()) >= n
        || !config.cols_pattern.offset_is_valid(tile_col)
    {
        return Err(VerifyError::OutOfBoundsCheckerCoord {
            row: tile_row,
            col: tile_col,
            max_row: m,
            max_col: n,
            tile_h: h,
            tile_w: w,
        });
    }

    let k = config.common_dim as usize;
    let a_rows: Vec<usize> = config
        .rows_pattern
        .indices_with_offset(tile_row)
        .into_iter()
        .map(|r| r as usize)
        .collect();
    let b_cols: Vec<usize> = config
        .cols_pattern
        .indices_with_offset(tile_col)
        .into_iter()
        .map(|c| c as usize)
        .collect();

    let nonce_chunk = encode_nonce_leaf(nonce);
    let nonce_cv = blake3_keyed_chunk_cv(&a_tree.key, &nonce_chunk, nonce_leaf_idx as u64);

    let a_leaf_indices = compute_leaf_indices_from_rows(&a_rows, k);
    let b_leaf_indices = compute_leaf_indices_from_rows(&b_cols, k);

    let a_proof = a_tree.open_multileaf_proof(
        &a_leaf_indices,
        Some((nonce_leaf_idx, nonce_cv, nonce_chunk)),
    );
    let b_proof = b_tree.open_multileaf_proof(&b_leaf_indices, None);

    Ok(PlainProof {
        m: m as usize,
        n: n as usize,
        k,
        noise_rank: config.rank as usize,
        a: tominer_core::protocol::MatrixMerkleProof {
            proof: a_proof,
            row_indices: a_rows,
        },
        bt: tominer_core::protocol::MatrixMerkleProof {
            proof: b_proof,
            row_indices: b_cols,
        },
        moe: None,
    })
}

/// Assembles a dense constant-fill (`base_fill in -64..=64`) [`PlainProof`] using scalar
/// [`PearlMiningParams`] (defaulting to contiguous `rows_pattern x cols_pattern` tiles).
#[allow(clippy::too_many_arguments)]
pub fn build_dense_const_plain_proof(
    params: &PearlMiningParams,
    a_tree: &ZeroMatrixMerkleTree,
    b_tree: &ZeroMatrixMerkleTree,
    nonce_leaf_idx: usize,
    nonce: u64,
    tile_row: u32,
    tile_col: u32,
    base_fill: i8,
) -> Result<PlainProof, VerifyError> {
    let config = MiningConfiguration::from_params(params)?;
    build_dense_const_plain_proof_with_config(
        &config,
        params.m,
        params.n,
        a_tree,
        b_tree,
        nonce_leaf_idx,
        nonce,
        tile_row,
        tile_col,
        base_fill,
    )
}

/// Assembles a dense zero-matrix [`PlainProof`] by patching `nonce` at `nonce_leaf_idx` of `A`
/// and opening `config.rows_pattern.indices_with_offset(tile_row)` in `A` and
/// `config.cols_pattern.indices_with_offset(tile_col)` in `B^T`.
#[allow(clippy::too_many_arguments)]
pub fn build_dense_zero_plain_proof_with_config(
    config: &MiningConfiguration,
    m: u32,
    n: u32,
    a_tree: &ZeroMatrixMerkleTree,
    b_tree: &ZeroMatrixMerkleTree,
    nonce_leaf_idx: usize,
    nonce: u64,
    tile_row: u32,
    tile_col: u32,
) -> Result<PlainProof, VerifyError> {
    build_dense_const_plain_proof_with_config(
        config,
        m,
        n,
        a_tree,
        b_tree,
        nonce_leaf_idx,
        nonce,
        tile_row,
        tile_col,
        0,
    )
}

/// Assembles a dense zero-matrix [`PlainProof`] using scalar [`PearlMiningParams`] (defaulting to
/// contiguous `rows_pattern x cols_pattern` tiles).
pub fn build_dense_zero_plain_proof(
    params: &PearlMiningParams,
    a_tree: &ZeroMatrixMerkleTree,
    b_tree: &ZeroMatrixMerkleTree,
    nonce_leaf_idx: usize,
    nonce: u64,
    tile_row: u32,
    tile_col: u32,
) -> Result<PlainProof, VerifyError> {
    build_dense_const_plain_proof(
        params,
        a_tree,
        b_tree,
        nonce_leaf_idx,
        nonce,
        tile_row,
        tile_col,
        0,
    )
}

/// Complete Rayon CPU reference verifier matching `zk_pow::api::verify::verify_plain_proof`.
///
/// Verifies Merkle proofs, reconstructs `MiningConfiguration` and `job_key`, derives seeded noise
/// (`SeedDerivation::from_cert_version(job.cert_version)`), computes `compute_jackpot` +
/// `compute_jackpot_hash`, optionally checks `jackpot_msg[0..8]` against GPU `sample_words`, and
/// checks `meets_bound_le` against `penalized_target_bound_le(job.target_be, &config)`.
pub fn verify_plain_proof(
    job: &ActiveJob,
    proof: &PlainProof,
    expected_sample_words: Option<&[i32; 8]>,
) -> Result<[u8; 32], VerifyError> {
    proof
        .validate_structure()
        .map_err(|e| VerifyError::InvalidProofStructure(e.to_string()))?;

    let m = u32::try_from(proof.m)
        .map_err(|_| VerifyError::InvalidProofStructure("m overflows u32".into()))?;
    let n = u32::try_from(proof.n)
        .map_err(|_| VerifyError::InvalidProofStructure("n overflows u32".into()))?;
    let k_u32 = u32::try_from(proof.k)
        .map_err(|_| VerifyError::InvalidProofStructure("k overflows u32".into()))?;
    let r_u16 = u16::try_from(proof.noise_rank)
        .map_err(|_| VerifyError::InvalidProofStructure("noise_rank overflows u16".into()))?;

    let a_expected = (proof.m * proof.k).div_ceil(MERKLE_CHUNK_BYTES);
    if proof.a.proof.total_leaves != a_expected {
        return Err(VerifyError::MerkleMismatch {
            matrix: "A",
            detail: format!(
                "total_leaves {} != expected {}",
                proof.a.proof.total_leaves, a_expected
            ),
        });
    }
    let b_expected = (proof.n * proof.k).div_ceil(MERKLE_CHUNK_BYTES);
    if proof.bt.proof.total_leaves != b_expected {
        return Err(VerifyError::MerkleMismatch {
            matrix: "B",
            detail: format!(
                "total_leaves {} != expected {}",
                proof.bt.proof.total_leaves, b_expected
            ),
        });
    }

    let a_u32: Vec<u32> = proof
        .a
        .row_indices
        .iter()
        .map(|&x| {
            u32::try_from(x).map_err(|_| {
                VerifyError::InvalidProofStructure("A row index overflows u32".into())
            })
        })
        .collect::<Result<_, _>>()?;
    let b_u32: Vec<u32> = proof
        .bt
        .row_indices
        .iter()
        .map(|&x| {
            u32::try_from(x).map_err(|_| {
                VerifyError::InvalidProofStructure("B col index overflows u32".into())
            })
        })
        .collect::<Result<_, _>>()?;

    let (rows_pattern, t_rows) = list_to_pattern(&a_u32).map_err(|detail| {
        VerifyError::NonPeriodicPattern {
            matrix: "A",
            detail,
        }
    })?;
    let (cols_pattern, t_cols) = list_to_pattern(&b_u32).map_err(|detail| {
        VerifyError::NonPeriodicPattern {
            matrix: "B",
            detail,
        }
    })?;

    let config = MiningConfiguration {
        common_dim: k_u32,
        rank: r_u16,
        mma_type: 0,
        rows_pattern,
        cols_pattern,
    };

    let h = rows_pattern.size() as usize;
    let w = cols_pattern.size() as usize;
    let k = proof.k;
    let r = proof.noise_rank;

    if !r.is_power_of_two() || !(PEARL_BASE_RANK..=1024).contains(&r) {
        return Err(VerifyError::InvalidParams(format!("invalid rank {r}")));
    }
    if k < 16 * r || k > (1 << 16) || k % 64 != 0 || k % r != 0 {
        return Err(VerifyError::InvalidParams(format!("invalid k={k} for r={r}")));
    }
    if h * w < 32 || h * w > 256 {
        return Err(VerifyError::InvalidParams(format!(
            "invalid tile size {h}x{w}"
        )));
    }
    if t_rows.saturating_add(rows_pattern.max()) >= m
        || t_cols.saturating_add(cols_pattern.max()) >= n
    {
        return Err(VerifyError::OutOfBoundsCheckerCoord {
            row: t_rows,
            col: t_cols,
            max_row: m,
            max_col: n,
            tile_h: h as u32,
            tile_w: w as u32,
        });
    }

    let job_key = derive_job_key(&job.header_76b, &config);

    verify_merkle_proof(&job_key, &proof.a.proof, "A")?;
    verify_merkle_proof(&job_key, &proof.bt.proof, "B")?;

    let dot_len = config.dot_product_length();
    let s_a = extract_rows_from_proof(&proof.a.proof, &proof.a.row_indices, dot_len, "A")?;
    let s_b = extract_rows_from_proof(&proof.bt.proof, &proof.bt.row_indices, dot_len, "B")?;

    let a_rows_indices: Vec<usize> = rows_pattern
        .indices_with_offset(t_rows)
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let b_cols_indices: Vec<usize> = cols_pattern
        .indices_with_offset(t_cols)
        .into_iter()
        .map(|v| v as usize)
        .collect();

    let derivation = SeedDerivation::try_from_cert_version(job.cert_version).map_err(|_| {
        VerifyError::UnsupportedCertVersion {
            version: job.cert_version,
            max_supported: tominer_core::protocol::MAX_SUPPORTED_CERT_VERSION,
        }
    })?;
    let commitment = compute_commitment_hash(
        &job_key,
        &proof.a.proof.root,
        &proof.bt.proof.root,
        m,
        n,
        derivation,
    );

    let (noise_a, noise_b_t) =
        compute_noise_for_indices(k, r, commitment, &a_rows_indices, &b_cols_indices);
    let jackpot_msg = compute_jackpot(h, w, k, r, &s_a, &s_b, &noise_a, &noise_b_t);

    if let Some(gpu_words) = expected_sample_words {
        for word_idx in 0..8usize {
            let gpu_w = gpu_words[word_idx];
            let cpu_w = jackpot_msg[word_idx] as i32;
            if gpu_w != cpu_w {
                return Err(VerifyError::TranscriptMismatch {
                    row: t_rows,
                    col: t_cols,
                    word_idx,
                    gpu_word: gpu_w,
                    cpu_word: cpu_w,
                });
            }
        }
    }

    let hash_jackpot = compute_jackpot_hash(&jackpot_msg, &commitment.1);
    let bound_le =
        penalized_target_bound_le(&job.target_be, &config).ok_or(VerifyError::TargetOverflow)?;
    if !meets_bound_le(&hash_jackpot, &bound_le) {
        return Err(VerifyError::TargetNotMet {
            hash_jackpot,
            target_be: job.target_be,
        });
    }

    Ok(hash_jackpot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{a_leaf_count, b_leaf_count, nonce_leaf_index, QualifiedProfile};

    #[test]
    fn cert_v3_seed_salts_and_pinned_commitment_vectors() {
        assert_eq!(
            SEED_SALT_A,
            *blake3::hash(b"pearl/cert-v3/noise-seed/A").as_bytes()
        );
        assert_eq!(
            SEED_SALT_B,
            *blake3::hash(b"pearl/cert-v3/noise-seed/B").as_bytes()
        );

        let job_key = [0x11u8; 32];
        let hash_a = [0xAAu8; 32];
        let hash_b = [0xBBu8; 32];

        let expected_legacy_b = [
            0xad, 0xd6, 0xf7, 0xea, 0x5f, 0xee, 0xbf, 0x89, 0xc8, 0xa7, 0x7e, 0x2e, 0xbf, 0xa0,
            0xd8, 0x24, 0x42, 0xe7, 0xdb, 0xb0, 0x04, 0x6d, 0xbd, 0x48, 0x97, 0x18, 0x61, 0xd1,
            0x2f, 0xcb, 0x01, 0x77,
        ];
        let expected_legacy_a = [
            0x48, 0x3b, 0x07, 0xb6, 0xf7, 0x31, 0x05, 0x03, 0x0b, 0x94, 0x82, 0x25, 0x5f, 0x37,
            0x72, 0x3f, 0x3f, 0xed, 0x69, 0xae, 0x91, 0x67, 0x24, 0xee, 0x82, 0x91, 0x84, 0x8b,
            0x8c, 0x28, 0x79, 0x4b,
        ];
        let (leg_b, leg_a) = compute_commitment_hash(
            &job_key,
            &hash_a,
            &hash_b,
            192,
            320,
            SeedDerivation::Legacy,
        );
        assert_eq!(leg_b, expected_legacy_b);
        assert_eq!(leg_a, expected_legacy_a);

        let expected_salted_b = [
            0x60, 0xed, 0x9b, 0x73, 0xc5, 0xa9, 0x59, 0x9b, 0x20, 0x0b, 0x6c, 0xd5, 0x63, 0xe7,
            0xf0, 0xd5, 0xd9, 0xa6, 0x7d, 0x24, 0x02, 0xd8, 0x5f, 0xd4, 0xef, 0x96, 0x6c, 0x58,
            0x00, 0x80, 0xd0, 0xe5,
        ];
        let expected_salted_a = [
            0x30, 0x17, 0x84, 0x16, 0x80, 0x05, 0xec, 0x83, 0x3a, 0xb0, 0xaa, 0x60, 0x00, 0x6f,
            0x7f, 0xe7, 0xfa, 0xaa, 0x95, 0x30, 0x7d, 0x8c, 0x1f, 0xc6, 0x81, 0x9b, 0x2f, 0xfd,
            0xd7, 0x17, 0xec, 0xcf,
        ];
        let (sal_b, sal_a) = compute_commitment_hash(
            &job_key,
            &hash_a,
            &hash_b,
            192,
            320,
            SeedDerivation::Salted,
        );
        assert_eq!(sal_b, expected_salted_b);
        assert_eq!(sal_a, expected_salted_a);
    }

    #[test]
    fn odd_leaf_merkle_tree_and_nonce_patch_match_full_blake3() {
        let key = [0x42u8; 32];
        for total_leaves in [3usize, 5, 7, 16, 17, 258] {
            let tree = ZeroMatrixMerkleTree::build_zero_tree(key, total_leaves);
            let zeros = vec![0u8; total_leaves * MERKLE_CHUNK_BYTES];
            assert_eq!(
                tree.root(),
                *blake3::keyed_hash(&key, &zeros).as_bytes(),
                "unpatched zero root mismatch for total_leaves={total_leaves}"
            );

            // Patch the last leaf and verify spine root + multi-leaf proof for [0, 1]
            let patch_idx = total_leaves - 1;
            let nonce_chunk = encode_nonce_leaf(0xDEAD_BEEF_CAFE_BABEu64);
            let patch_cv = blake3_keyed_chunk_cv(&key, &nonce_chunk, patch_idx as u64);
            let mut patched_full = zeros.clone();
            patched_full[patch_idx * MERKLE_CHUNK_BYTES..(patch_idx + 1) * MERKLE_CHUNK_BYTES]
                .copy_from_slice(&nonce_chunk);
            let expected_root = *blake3::keyed_hash(&key, &patched_full).as_bytes();

            assert_eq!(
                tree.root_with_patched_leaf(patch_idx, patch_cv),
                expected_root,
                "patched spine root mismatch for total_leaves={total_leaves}"
            );

            let opened = if total_leaves > 2 {
                vec![0, 1]
            } else {
                vec![0]
            };
            let proof =
                tree.open_multileaf_proof(&opened, Some((patch_idx, patch_cv, nonce_chunk)));
            assert_eq!(proof.root, expected_root);
            verify_merkle_proof(&key, &proof, "test").expect("patched multileaf proof valid");
        }
    }

    #[test]
    fn penalized_target_bound_scales_and_compares_little_endian() {
        let params = PearlMiningParams {
            m: 4097,
            n: 32768,
            k: 8192,
            rank: 128,
            rows_pattern: 16,
            cols_pattern: 16,
        };
        let config = MiningConfiguration::from_params(&params).unwrap();
        assert_eq!(config.penalized_adjustment_factor(), 16 * 16 * 8192);

        // Live target from pool.peryn.ai (diff=2097152):
        let target_be: [u8; 32] = hex::decode(
            "00000000000007fff80000000000000000000000000000000000000000000000",
        )
        .unwrap()
        .try_into()
        .unwrap();
        let bound_le = penalized_target_bound_le(&target_be, &config).unwrap();
        let bound_be = words_le_to_target_be(&bound_le);
        // 0x07fff8 * 2^-208? No: 0x07fff8 at byte 6 * 2^(21) = 0xffff at byte 4!
        assert_eq!(
            hex::encode(bound_be),
            "00000000ffff0000000000000000000000000000000000000000000000000000"
        );

        // Overflow returns None
        assert!(penalized_target_bound_le(&[0xff; 32], &config).is_none());

        // Little-endian comparison
        let pass_hash = [
            0u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x00,
            0xff, 0xfe, 0x00, 0x00, 0x00, 0x00,
        ];
        assert!(meets_bound_le(&pass_hash, &bound_le));
        let mut fail_hash = [0u8; 32];
        fail_hash[31] = 0x01;
        assert!(!meets_bound_le(&fail_hash, &bound_le));
    }

    #[test]
    fn full_verify_plain_proof_roundtrip_and_tamper_detection() {
        let mut header = [0u8; 76];
        header[..4].copy_from_slice(&0x2000_0000u32.to_le_bytes());
        header[72..76].copy_from_slice(&0x1d00_ffffu32.to_le_bytes());

        let params = QualifiedProfile::SelfTestCompact.params();
        let config = MiningConfiguration::from_params(&params).unwrap();
        let job_key = derive_job_key(&header, &config);

        let a_tree =
            ZeroMatrixMerkleTree::build_zero_tree(job_key, a_leaf_count(&params) as usize);
        let b_tree =
            ZeroMatrixMerkleTree::build_zero_tree(job_key, b_leaf_count(&params) as usize);
        let nonce_leaf = nonce_leaf_index(&params) as usize;
        let nonce = 42u64;

        let proof = build_dense_zero_plain_proof(&params, &a_tree, &b_tree, nonce_leaf, nonce, 16, 32)
            .expect("build proof");

        // Easy valid non-overflowing target for test (`target * factor` reaches MSB `0xff`, 255/256),
        // or derive deterministically from a nonce if needed. Let's pick nonce=0..256 or deterministic bound.
        let mut easy_target = [0u8; 32];
        easy_target[2] = 0x1f;
        easy_target[3] = 0xff;
        let bound_le = penalized_target_bound_le(&easy_target, &config).expect("valid target bound");
        let _ = bound_le;
        let job = ActiveJob {
            job_generation: 1,
            job_id: "test-v3".into(),
            header_76b: header,
            target_be: easy_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(147024),
            diff: Some(1.0),
            params,
        };

        let commitment = compute_commitment_hash(
            &job_key,
            &proof.a.proof.root,
            &proof.bt.proof.root,
            params.m,
            params.n,
            SeedDerivation::Salted,
        );
        let a_rows: Vec<usize> = (16..32).collect();
        let b_cols: Vec<usize> = (32..48).collect();
        let (na, nbt) = compute_noise_for_indices(
            params.k as usize,
            params.rank as usize,
            commitment,
            &a_rows,
            &b_cols,
        );
        let zeros = vec![vec![0i8; params.k as usize]; 16];
        let jp = compute_jackpot(16, 16, params.k as usize, 128, &zeros, &zeros, &na, &nbt);
        let mut samples = [0i32; 8];
        for i in 0..8 {
            samples[i] = jp[i] as i32;
        }

        let digest = verify_plain_proof(&job, &proof, Some(&samples)).expect("proof must verify");
        assert_eq!(digest, compute_jackpot_hash(&jp, &commitment.1));

        // Sample mismatch triggers exact row/col/word error
        let mut bad_samples = samples;
        bad_samples[3] ^= 1;
        assert_eq!(
            verify_plain_proof(&job, &proof, Some(&bad_samples)).unwrap_err(),
            VerifyError::TranscriptMismatch {
                row: 16,
                col: 32,
                word_idx: 3,
                gpu_word: bad_samples[3],
                cpu_word: samples[3],
            }
        );

        // Wrong cert_version fails due to salted vs legacy root mismatch
        let mut legacy_job = job.clone();
        legacy_job.cert_version = 2;
        assert_ne!(
            verify_plain_proof(&legacy_job, &proof, None).unwrap(),
            digest
        );
    }

    #[test]
    fn roundtrip_verify_plain_proof_kats_16x16_8x16_8x32_and_strided_16x12() {
        let mut header = [0u8; 76];
        header[..4].copy_from_slice(&0x2000_0001u32.to_le_bytes());
        header[72..76].copy_from_slice(&0x1d00_ffffu32.to_le_bytes());

        let mut easy_target = [0u8; 32];
        easy_target[2] = 0x1f;
        easy_target[3] = 0xff;

        let cases: &[(&str, PearlMiningConfig, u32, u32)] = &[
            (
                "contiguous_16x16",
                PearlMiningConfig::from_params(PearlMiningParams {
                    m: 129,
                    n: 256,
                    k: 2048,
                    rank: 128,
                    rows_pattern: 16,
                    cols_pattern: 16,
                }),
                16,
                32,
            ),
            (
                "contiguous_8x16",
                PearlMiningConfig::from_params(PearlMiningParams {
                    m: 129,
                    n: 256,
                    k: 2048,
                    rank: 128,
                    rows_pattern: 8,
                    cols_pattern: 16,
                }),
                8,
                32,
            ),
            (
                "contiguous_8x32",
                PearlMiningConfig::from_params(PearlMiningParams {
                    m: 129,
                    n: 256,
                    k: 2048,
                    rank: 128,
                    rows_pattern: 8,
                    cols_pattern: 32,
                }),
                16,
                64,
            ),
            (
                "strided_16x12",
                PearlMiningConfig::with_strided_16x12(PearlMiningParams {
                    m: 257,
                    n: 768,
                    k: 2048,
                    rank: 128,
                    rows_pattern: 16,
                    cols_pattern: 12,
                }),
                18,  // valid strided row offset: 18 % 128 == 18 (< 32, %16 == 2 < 8, %2 == 0 < 1)
                386, // valid strided col offset: 386 % 384 == 2 (< 64, %2 == 0 < 1), 386 + 321 = 707 < 768
            ),
        ];

        for (label, cfg, tile_row, tile_col) in cases {
            let mining_cfg = MiningConfiguration::from_mining_config(cfg).expect(label);
            let mut case_target = easy_target;
            if mining_cfg.tile_size() == 192 {
                case_target[2] = 0x29;
            }
            let job_key = derive_job_key(&header, &mining_cfg);
            let a_leaves = a_leaf_count(&cfg.params) as usize;
            let b_leaves = b_leaf_count(&cfg.params) as usize;
            let a_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, a_leaves);
            let b_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, b_leaves);
            let nonce_leaf = nonce_leaf_index(&cfg.params) as usize;

            let proof = build_dense_zero_plain_proof_with_config(
                &mining_cfg,
                cfg.params.m,
                cfg.params.n,
                &a_tree,
                &b_tree,
                nonce_leaf,
                77,
                *tile_row,
                *tile_col,
            )
            .expect(label);

            let job = ActiveJob {
                job_generation: 1,
                job_id: (*label).into(),
                header_76b: header,
                target_be: case_target,
                clean_jobs: true,
                cert_version: 3,
                height: Some(150_000),
                diff: Some(1.0),
                params: cfg.params,
            };

            let digest = verify_plain_proof(&job, &proof, None).expect(label);

            // Also verify sparse spine-cached tree yields bit-exact identical proof & root!
            let spine = a_tree.extract_nonce_spine(nonce_leaf).unwrap();
            let sparse_a = ZeroMatrixMerkleTree::from_nonce_spine(spine).unwrap();
            let sparse_b = ZeroMatrixMerkleTree::from_top_levels_and_spine(
                job_key,
                b_leaves,
                b_tree.levels.len() - 1,
                vec![b_tree.levels.last().unwrap().clone()],
                None,
            )
            .unwrap();
            let sparse_proof = build_dense_zero_plain_proof_with_config(
                &mining_cfg,
                cfg.params.m,
                cfg.params.n,
                &sparse_a,
                &sparse_b,
                nonce_leaf,
                77,
                *tile_row,
                *tile_col,
            )
            .expect(label);
            assert_eq!(proof, sparse_proof, "{label}: sparse proof mismatch");
            assert_eq!(
                verify_plain_proof(&job, &sparse_proof, None).expect(label),
                digest
            );
        }
    }

    #[test]
    fn spine_cache_bit_exact_parity_across_even_and_odd_leaf_counts() {
        let key = [0x5Au8; 32];
        for total_leaves in [2usize, 3, 5, 6, 7, 13, 17, 65, 129, 257] {
            let full = ZeroMatrixMerkleTree::build_zero_tree(key, total_leaves);
            for nonce_leaf in [0usize, total_leaves / 2, total_leaves - 1] {
                let spine = full.extract_nonce_spine(nonce_leaf).unwrap();
                assert!(spine.siblings.len() <= 24);
                let sparse = ZeroMatrixMerkleTree::from_nonce_spine(spine.clone()).unwrap();

                let patched_chunk = encode_nonce_leaf(0xDEAD_BEEF_CAFE_0042);
                let patched_cv =
                    blake3_keyed_chunk_cv(&key, &patched_chunk, nonce_leaf as u64);

                assert_eq!(
                    full.root_with_patched_leaf(nonce_leaf, patched_cv),
                    spine.root_with_patched_leaf(patched_cv),
                    "patched root parity failed for leaves={total_leaves}, idx={nonce_leaf}"
                );
                assert_eq!(
                    full.root_with_patched_leaf(nonce_leaf, patched_cv),
                    sparse.root_with_patched_leaf(nonce_leaf, patched_cv),
                );

                // Partial top levels (cut_level where len <= 4)
                let cut = full
                    .levels
                    .iter()
                    .position(|l| l.len() <= 4)
                    .unwrap_or(0);
                let cut_tree = ZeroMatrixMerkleTree::from_top_levels_and_spine(
                    key,
                    total_leaves,
                    cut,
                    full.levels[cut..].to_vec(),
                    Some(spine),
                )
                .unwrap();

                let open_indices: Vec<usize> =
                    [0usize, total_leaves - 1, nonce_leaf].into_iter().collect();
                let p_full = full.open_multileaf_proof(
                    &open_indices,
                    Some((nonce_leaf, patched_cv, patched_chunk)),
                );
                let p_sparse = sparse.open_multileaf_proof(
                    &open_indices,
                    Some((nonce_leaf, patched_cv, patched_chunk)),
                );
                let p_cut = cut_tree.open_multileaf_proof(
                    &open_indices,
                    Some((nonce_leaf, patched_cv, patched_chunk)),
                );
                assert_eq!(p_full, p_sparse);
                assert_eq!(p_full, p_cut);
                assert_eq!(
                    merkle_proof_compute_root(&p_sparse, &key),
                    Some(p_full.root)
                );
            }
        }
    }

    #[test]
    fn const_fill_x8_and_partial_leaf_match_reference_blake3() {
        let key = [0x3Cu8; 32];
        let key_words = bytes_to_words_le(&key);

        for fill in [0i8, 63, 64, -64, 17] {
            let fill_word = u32::from_le_bytes([fill as u8; 4]);
            let full_chunk = [fill as u8; MERKLE_CHUNK_BYTES];

            for start_ctr in [0u64, u32::MAX as u64 - 3] {
                let batch = blake3_keyed_const_chunk_cvs_x8(&key_words, fill_word, start_ctr);
                for (lane, cv) in batch.iter().enumerate() {
                    let ctr = start_ctr + lane as u64;
                    let expected = blake3_keyed_chunk_cv(&key, &full_chunk, ctr);
                    assert_eq!(*cv, expected, "x8 CV mismatch fill={fill} ctr={ctr}");
                }
            }

            assert_eq!(
                compute_const_cv_cache(&key, fill).subtree_root,
                uncached_const_seed_root(&key, fill),
                "const cv cache mismatch fill={fill}"
            );
        }

        // Partial final leaf and compact streaming tree parity across odd/even leaf counts.
        for total_leaves in [2usize, 3, 5, 7, 13, 17, 258] {
            for total_bytes in [
                total_leaves * MERKLE_CHUNK_BYTES,
                total_leaves * MERKLE_CHUNK_BYTES - 128,
                total_leaves * MERKLE_CHUNK_BYTES - 1,
            ] {
                let full = ZeroMatrixMerkleTree::build_const_tree(key, total_leaves, 63, total_bytes);
                let mut raw_matrix = vec![0x3Fu8; total_bytes];
                raw_matrix.resize(total_leaves * MERKLE_CHUNK_BYTES, 0u8);
                assert_eq!(
                    full.root(),
                    *blake3::keyed_hash(&key, &raw_matrix).as_bytes(),
                    "full const root mismatch leaves={total_leaves} bytes={total_bytes}"
                );

                for nonce_leaf in [0usize, total_leaves / 2, total_leaves - 1] {
                    let compact = ZeroMatrixMerkleTree::build_const_tree_compact(
                        key,
                        total_leaves,
                        63,
                        total_bytes,
                        4,
                        Some(nonce_leaf),
                    )
                    .expect("compact const tree");
                    assert!(compact.cut_level() > 0);
                    assert_eq!(compact.root(), full.root());

                    let patched_chunk = encode_nonce_leaf(0xDEAD_BEEF_CAFE_0042);
                    let patched_cv =
                        blake3_keyed_chunk_cv(&key, &patched_chunk, nonce_leaf as u64);
                    assert_eq!(
                        compact.root_with_patched_leaf(nonce_leaf, patched_cv),
                        full.root_with_patched_leaf(nonce_leaf, patched_cv)
                    );

                    let open_indices: Vec<usize> = [0usize, total_leaves - 1].into_iter().collect();
                    let p_full = full.open_multileaf_proof(
                        &open_indices,
                        Some((nonce_leaf, patched_cv, patched_chunk)),
                    );
                    let p_compact = compact.open_multileaf_proof(
                        &open_indices,
                        Some((nonce_leaf, patched_cv, patched_chunk)),
                    );
                    assert_eq!(p_full, p_compact);
                    verify_merkle_proof(&key, &p_compact, "const64").expect("compact proof valid");
                }
            }
        }
    }

    #[test]
    fn const_fill_64_strided_16x12_verify_plain_proof_and_tamper_detection() {
        let mut header = [0u8; 76];
        header[..4].copy_from_slice(&0x2000_0007u32.to_le_bytes());
        header[72..76].copy_from_slice(&0x1d00_ffffu32.to_le_bytes());

        let mut easy_target = [0u8; 32];
        easy_target[2] = 0x29;
        easy_target[3] = 0xff;

        let cfg = PearlMiningConfig::with_strided_16x12(PearlMiningParams {
            m: 257,
            n: 768,
            k: 2048,
            rank: 128,
            rows_pattern: 16,
            cols_pattern: 12,
        });
        let mining_cfg = MiningConfiguration::from_mining_config(&cfg).expect("strided 16x12");
        let job_key = derive_job_key(&header, &mining_cfg);
        let a_leaves = a_leaf_count(&cfg.params) as usize;
        let b_leaves = b_leaf_count(&cfg.params) as usize;
        let a_total_bytes = (cfg.params.m as usize) * (cfg.params.k as usize);
        let b_total_bytes = (cfg.params.n as usize) * (cfg.params.k as usize);
        let nonce_leaf = nonce_leaf_index(&cfg.params) as usize;

        let a_tree = ZeroMatrixMerkleTree::build_const_tree(job_key, a_leaves, 64, a_total_bytes);
        let b_tree = ZeroMatrixMerkleTree::build_const_tree(job_key, b_leaves, 64, b_total_bytes);
        let compact_a = ZeroMatrixMerkleTree::build_const_tree_compact(
            job_key,
            a_leaves,
            64,
            a_total_bytes,
            16,
            Some(nonce_leaf),
        )
        .expect("compact a");
        let compact_b = ZeroMatrixMerkleTree::build_const_tree_compact(
            job_key,
            b_leaves,
            64,
            b_total_bytes,
            16,
            None,
        )
        .expect("compact b");

        let tile_row = 18u32;
        let tile_col = 386u32;
        let nonce = 77u64;

        let proof = build_dense_const_plain_proof_with_config(
            &mining_cfg,
            cfg.params.m,
            cfg.params.n,
            &a_tree,
            &b_tree,
            nonce_leaf,
            nonce,
            tile_row,
            tile_col,
            64,
        )
        .expect("build +64 plain proof");
        let compact_proof = build_dense_const_plain_proof_with_config(
            &mining_cfg,
            cfg.params.m,
            cfg.params.n,
            &compact_a,
            &compact_b,
            nonce_leaf,
            nonce,
            tile_row,
            tile_col,
            64,
        )
        .expect("build compact +64 plain proof");
        assert_eq!(proof, compact_proof);
        assert!(proof.a.proof.leaf_data.iter().all(|l| l.iter().all(|&b| b == 0x40)));
        assert!(proof.bt.proof.leaf_data.iter().all(|l| l.iter().all(|&b| b == 0x40)));

        let job = ActiveJob {
            job_generation: 1,
            job_id: "strided-16x12-const64".into(),
            header_76b: header,
            target_be: easy_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(155_000),
            diff: Some(1.0),
            params: cfg.params,
        };

        let digest = verify_plain_proof(&job, &proof, None).expect("+64 proof must verify");

        // Cross-check exact sample_words with s_a = +64, s_b = +64.
        let commitment = compute_commitment_hash(
            &job_key,
            &proof.a.proof.root,
            &proof.bt.proof.root,
            cfg.params.m,
            cfg.params.n,
            SeedDerivation::Salted,
        );
        let a_rows: Vec<usize> = mining_cfg
            .rows_pattern
            .indices_with_offset(tile_row)
            .into_iter()
            .map(|r| r as usize)
            .collect();
        let b_cols: Vec<usize> = mining_cfg
            .cols_pattern
            .indices_with_offset(tile_col)
            .into_iter()
            .map(|c| c as usize)
            .collect();
        let (na, nbt) = compute_noise_for_indices(
            cfg.params.k as usize,
            cfg.params.rank as usize,
            commitment,
            &a_rows,
            &b_cols,
        );
        let plus64_a = vec![vec![64i8; cfg.params.k as usize]; 16];
        let plus64_b = vec![vec![64i8; cfg.params.k as usize]; 12];
        let jp64 = compute_jackpot(
            16,
            12,
            cfg.params.k as usize,
            128,
            &plus64_a,
            &plus64_b,
            &na,
            &nbt,
        );
        let mut samples64 = [0i32; 8];
        for i in 0..8 {
            samples64[i] = jp64[i] as i32;
        }
        assert_eq!(
            verify_plain_proof(&job, &proof, Some(&samples64)).expect("+64 samples must verify"),
            digest
        );

        // Zero-base sample_words against +64 proof must fail TranscriptMismatch.
        let zeros_a = vec![vec![0i8; cfg.params.k as usize]; 16];
        let zeros_b = vec![vec![0i8; cfg.params.k as usize]; 12];
        let jp0 = compute_jackpot(
            16,
            12,
            cfg.params.k as usize,
            128,
            &zeros_a,
            &zeros_b,
            &na,
            &nbt,
        );
        let mut samples0 = [0i32; 8];
        for i in 0..8 {
            samples0[i] = jp0[i] as i32;
        }
        assert!(matches!(
            verify_plain_proof(&job, &proof, Some(&samples0)).unwrap_err(),
            VerifyError::TranscriptMismatch { .. }
        ));

        // Tampering a single byte in opened A or B leaf fails Merkle verification.
        let mut bad_a_proof = proof.clone();
        bad_a_proof.a.proof.leaf_data[0][0] ^= 1;
        assert!(matches!(
            verify_plain_proof(&job, &bad_a_proof, None).unwrap_err(),
            VerifyError::MerkleMismatch { matrix: "A", .. }
        ));

        let mut bad_b_proof = proof.clone();
        bad_b_proof.bt.proof.leaf_data[0][512] ^= 1;
        assert!(matches!(
            verify_plain_proof(&job, &bad_b_proof, None).unwrap_err(),
            VerifyError::MerkleMismatch { matrix: "B", .. }
        ));

        // Mismatching base_fill (0 vs 64) fails cleanly at build time.
        let a_tree_zero = ZeroMatrixMerkleTree::build_zero_tree(job_key, a_leaves);
        let b_tree_zero = ZeroMatrixMerkleTree::build_zero_tree(job_key, b_leaves);
        assert!(matches!(
            build_dense_const_plain_proof_with_config(
                &mining_cfg,
                cfg.params.m,
                cfg.params.n,
                &a_tree,
                &b_tree,
                nonce_leaf,
                nonce,
                tile_row,
                tile_col,
                0,
            )
            .unwrap_err(),
            VerifyError::MerkleMismatch { matrix: "A", .. }
        ));
        assert!(matches!(
            build_dense_const_plain_proof_with_config(
                &mining_cfg,
                cfg.params.m,
                cfg.params.n,
                &a_tree_zero,
                &b_tree_zero,
                nonce_leaf,
                nonce,
                tile_row,
                tile_col,
                64,
            )
            .unwrap_err(),
            VerifyError::MerkleMismatch { matrix: "A", .. }
        ));

        // Also verify base_fill = +63 (0x3F) locked compact128 consensus value end-to-end.
        let a_tree_63 = ZeroMatrixMerkleTree::build_const_tree(job_key, a_leaves, 63, a_total_bytes);
        let b_tree_63 = ZeroMatrixMerkleTree::build_const_tree(job_key, b_leaves, 63, b_total_bytes);
        let proof_63 = build_dense_const_plain_proof_with_config(
            &mining_cfg,
            cfg.params.m,
            cfg.params.n,
            &a_tree_63,
            &b_tree_63,
            nonce_leaf,
            nonce,
            tile_row,
            tile_col,
            63,
        )
        .expect("build +63 plain proof");
        assert!(proof_63.a.proof.leaf_data.iter().all(|l| l.iter().all(|&b| b == 0x3F)));
        assert!(proof_63.bt.proof.leaf_data.iter().all(|l| l.iter().all(|&b| b == 0x3F)));
        verify_plain_proof(&job, &proof_63, None).expect("+63 proof must verify");

        // Out-of-range base_fill (65) fails InvalidParams.
        assert!(matches!(
            build_dense_const_plain_proof_with_config(
                &mining_cfg,
                cfg.params.m,
                cfg.params.n,
                &a_tree,
                &b_tree,
                nonce_leaf,
                nonce,
                tile_row,
                tile_col,
                65,
            )
            .unwrap_err(),
            VerifyError::InvalidParams(_)
        ));
    }

    #[test]
    fn amd_strided_8x16_specs_roundtrip_and_valid_offsets_match_kernels() {
        // RDNA2 rows: [(1, 4), (64, 2)], period 128, valid offsets 0, 4, ..., 60 mod 128.
        let r2_rows = PeriodicPattern::from_spec(&PeriodicPatternSpec::strided_rdna2_8_rows())
            .expect("RDNA2 8-row spec must be canonical");
        assert_eq!(r2_rows.shape, [(1, 4), (64, 2), (128, 1)]);
        let r2_row_offs = r2_rows.valid_offsets_in(128);
        assert_eq!(r2_row_offs, (0..16).map(|ty| ty * 4).collect::<Vec<u32>>());
        assert_eq!(r2_rows.valid_offsets_in(256).len(), 32);

        // RDNA2 cols: [(1, 4), (64, 4)], period 256, valid offsets 0, 4, ..., 60 mod 256.
        let r2_cols = PeriodicPattern::from_spec(&PeriodicPatternSpec::strided_rdna2_16_cols())
            .expect("RDNA2 16-col spec must be canonical");
        assert_eq!(r2_cols.shape, [(1, 4), (64, 4), (256, 1)]);
        let r2_col_offs = r2_cols.valid_offsets_in(256);
        assert_eq!(r2_col_offs, (0..16).map(|tx| tx * 4).collect::<Vec<u32>>());
        assert_eq!(r2_cols.valid_offsets_in(512).len(), 32);

        // RDNA3/4 rows: [(16, 8)], period 128, valid offsets 0..=15 mod 128.
        let r34_rows = PeriodicPattern::from_spec(&PeriodicPatternSpec::strided_rdna34_8_rows())
            .expect("RDNA3/4 8-row spec must be canonical");
        assert_eq!(r34_rows.shape, [(16, 8), (128, 1), (128, 1)]);
        assert_eq!(r34_rows.valid_offsets_in(128), (0..16).collect::<Vec<u32>>());
        assert_eq!(r34_rows.valid_offsets_in(256).len(), 32);

        // RDNA3 cols: [(2, 16)], period 32, valid offsets 0, 1 mod 32.
        let r3_cols = PeriodicPattern::from_spec(&PeriodicPatternSpec::strided_rdna3_16_cols())
            .expect("RDNA3 16-col spec must be canonical");
        assert_eq!(r3_cols.shape, [(2, 16), (32, 1), (32, 1)]);
        assert_eq!(r3_cols.valid_offsets_in(32), vec![0, 1]);
        assert_eq!(r3_cols.valid_offsets_in(256).len(), 16);

        // RDNA4 cols: [(1, 4), (16, 4)], period 64, valid offsets 0, 4, 8, 12 mod 64.
        let r4_cols = PeriodicPattern::from_spec(&PeriodicPatternSpec::strided_rdna4_16_cols())
            .expect("RDNA4 16-col spec must be canonical");
        assert_eq!(r4_cols.shape, [(1, 4), (16, 4), (64, 1)]);
        assert_eq!(r4_cols.valid_offsets_in(64), vec![0, 4, 8, 12]);
        assert_eq!(r4_cols.valid_offsets_in(256).len(), 16);

        // Verify byte round-trip for all 5 patterns.
        for pat in [r2_rows, r2_cols, r34_rows, r3_cols, r4_cols] {
            let bytes = pat.to_bytes();
            assert_eq!(PeriodicPattern::from_bytes(&bytes).unwrap(), pat);
        }

        // Turing `sm_75` compact128 strided 8 cols: [(1, 2), (64, 4), (256, 1)], period 256.
        let t_cols = PeriodicPattern::from_spec(&PeriodicPatternSpec::strided_turing_8_cols())
            .expect("Turing 8-col spec must be canonical");
        assert_eq!(t_cols, PeriodicPattern::strided_turing_8_cols());
        assert_eq!(t_cols.shape, [(1, 2), (64, 4), (256, 1)]);
        assert_eq!(t_cols.to_list(), vec![0, 1, 64, 65, 128, 129, 192, 193]);
        // Valid tile_col offsets in [0, 256) are exact 8*w + 2*tig (w in 0..8, tig in 0..4) -> 32 offsets.
        let expected_valid: Vec<u32> = (0..8)
            .flat_map(|w| (0..4).map(move |tig| w * 8 + tig * 2))
            .collect();
        assert_eq!(t_cols.valid_offsets_in(256), expected_valid);
        let t_bytes = t_cols.to_bytes();
        assert_eq!(PeriodicPattern::from_bytes(&t_bytes).unwrap(), t_cols);
    }

    #[test]
    fn periodic_pattern_rejects_crafted_overflow_and_non_divisible_specs_without_panicking() {
        // Non-divisible stride: dim0 min_stride becomes 4, dim1 stride=3 => factor=0 / non-divisible.
        let non_div = PeriodicPatternSpec {
            strides: vec![(2, 2), (3, 2)],
        };
        assert!(PeriodicPattern::from_spec(&non_div).is_err());

        // Overflowing stride * count: 0x8000_0000 * 2 wraps u32 to 0 (previously div-by-zero in release).
        let overflow_spec = PeriodicPatternSpec {
            strides: vec![(0x8000_0000, 2)],
        };
        assert!(PeriodicPattern::from_spec(&overflow_spec).is_err());

        // Direct struct construction with crafted overflow/zero/out-of-range fields must not panic.
        let crafted = [
            PeriodicPattern {
                shape: [(2, 2), (3, 2), (6, 1)],
            },
            PeriodicPattern {
                shape: [(0x8000_0000, 2), (1, 1), (1, 1)],
            },
            PeriodicPattern {
                shape: [(0, 2), (2, 1), (2, 1)],
            },
            PeriodicPattern {
                shape: [(1, 0), (1, 1), (1, 1)],
            },
            PeriodicPattern {
                shape: [(1, 257), (257, 1), (257, 1)],
            },
            PeriodicPattern {
                shape: [(257, 2), (514, 1), (514, 1)],
            },
        ];
        for pat in crafted {
            assert!(pat.try_to_bytes().is_err());
            assert!(!pat.is_valid());
        }
    }

    #[test]
    fn verify_plain_proof_rejects_k_not_divisible_by_rank_and_unsupported_cert_version() {
        let params = QualifiedProfile::SelfTestCompact.params();
        let header_76b = [0x3Cu8; 76];
        let cfg = MiningConfiguration::from_params(&params).unwrap();
        let job_key = derive_job_key(&header_76b, &cfg);
        let a_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, a_leaf_count(&params) as usize);
        let b_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, b_leaf_count(&params) as usize);
        let nonce_leaf = nonce_leaf_index(&params) as usize;
        let proof = build_dense_zero_plain_proof(
            &params, &a_tree, &b_tree, nonce_leaf, 7, 0, 0,
        )
        .expect("build proof");
        let mut easy_target = [0u8; 32];
        easy_target[2] = 0x1f;
        easy_target[3] = 0xff;
        let job = ActiveJob {
            job_generation: 1,
            job_id: "ver-check".into(),
            header_76b,
            target_be: easy_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params,
        };
        assert!(verify_plain_proof(&job, &proof, None).is_ok());

        // Unsupported cert_version > 3 must fail with VerifyError::UnsupportedCertVersion.
        let mut bad_ver_job = job.clone();
        bad_ver_job.cert_version = 4;
        assert!(matches!(
            verify_plain_proof(&bad_ver_job, &proof, None).unwrap_err(),
            VerifyError::UnsupportedCertVersion { version: 4, .. }
        ));

        // k divisible by 64 but NOT divisible by rank (e.g. k = 4160, r = 256) must fail InvalidParams.
        let mut bad_k_proof = proof.clone();
        bad_k_proof.noise_rank = 256;
        bad_k_proof.k = 4160; // 4160 >= 16*256 (4096), 4160 % 64 == 0, but 4160 % 256 == 64 != 0
        bad_k_proof.a.proof.total_leaves = (bad_k_proof.m * bad_k_proof.k).div_ceil(MERKLE_CHUNK_BYTES);
        bad_k_proof.bt.proof.total_leaves = (bad_k_proof.n * bad_k_proof.k).div_ceil(MERKLE_CHUNK_BYTES);
        assert!(matches!(
            verify_plain_proof(&job, &bad_k_proof, None).unwrap_err(),
            VerifyError::InvalidParams(_)
        ));
    }
}
