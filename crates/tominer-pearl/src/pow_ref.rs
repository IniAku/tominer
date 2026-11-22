//! Pure-Rust Rayon CPU bit-exact reference implementation (`pow_ref`) for PearlHash / NoisyGEMM.
//!
//! Matches `kernels/hip/common/blake3_device.h`, `kernels/hip/common/pearl_math.h`,
//! `kernels/hip/jobprep.hip`, and `kernels/hip/gemm_rdna2_dot4.hip` bit-for-bit across all
//! qualified geometries (`default_arch`, `gen16x12`, `main8192`, `main4096`, `PAD4`, compact).

use std::collections::HashMap;

use rayon::prelude::*;
use thiserror::Error;
use tominer_core::protocol::{
    ActiveJob, MatrixMerkleProof, MerkleProof, PearlMiningParams, PlainProof,
};

use crate::params::{
    a_leaf_count, b_leaf_count, u_b_leaf_count, v_b_leaf_count, validate_params,
    MERKLE_CHUNK_BYTES, PEARL_RANK, ZERO_SEED_CHUNKS, ZERO_SEED_REGION_BYTES,
};

/// Domain key for `K_job = BLAKE3_keyed(KEY_PEARL_JOB_DOMAIN, header_76b)`.
/// Matches `KEY_PEARL_JOB_DOMAIN_WORDS` in `kernels/hip/common/pearl_math.h`.
pub const KEY_PEARL_JOB_DOMAIN: [u8; 32] = *b"TOMINER-PEARL-JOB-DOMAIN-V1\0\0\0\0\0";

/// Domain key for `D_ticket = BLAKE3_keyed(KEY_PEARL_TICKET_DOMAIN, ticket_msg)`.
/// Matches `KEY_PEARL_TICKET_DOMAIN_WORDS` in `kernels/hip/common/pearl_math.h`.
pub const KEY_PEARL_TICKET_DOMAIN: [u8; 32] = *b"TOMINER-PEARL-TICKET-DIGEST-V1\0\0";

/// XOF domain separation byte for matrix `A` leaf generation.
pub const DOMAIN_BYTE_A: u8 = 0x01;
/// XOF domain separation byte for rank-128 factor `U_B` generation.
pub const DOMAIN_BYTE_U_B: u8 = 0x02;
/// XOF domain separation byte for rank-128 factor `V_B` generation.
pub const DOMAIN_BYTE_V_B: u8 = 0x03;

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

/// Detailed verification error returned by `pow_ref::verify_candidate`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VerifyError {
    #[error("invalid geometry parameters: {0}")]
    InvalidParams(String),

    #[error("header hash mismatch: proof header_hash does not match job header")]
    HeaderHashMismatch,

    #[error("invalid tail_patch length {len}: must be strictly 0 or 64 bytes")]
    InvalidTailPatch { len: usize },

    #[error("checker coordinate ({row}, {col}) out of searched bounds [0,{max_row}) x [0,{max_col}) or misaligned to tile {tile_h}x{tile_w}")]
    OutOfBoundsCheckerCoord {
        row: u32,
        col: u32,
        max_row: u32,
        max_col: u32,
        tile_h: u32,
        tile_w: u32,
    },

    #[error("Merkle proof verification failed for {matrix}: {detail}")]
    MerkleMismatch { matrix: &'static str, detail: String },

    #[error("NoisyGEMM transcript mismatch at row={row} col={col} word={word_idx}: gpu=0x{gpu_word:08x} cpu=0x{cpu_word:08x}")]
    TranscriptMismatch {
        row: u32,
        col: u32,
        word_idx: usize,
        gpu_word: i32,
        cpu_word: i32,
    },

    #[error("ticket digest mismatch: gpu={} cpu={}", hex::encode(gpu_digest), hex::encode(cpu_digest))]
    DigestMismatch {
        gpu_digest: [u8; 32],
        cpu_digest: [u8; 32],
    },

    #[error("ticket digest {} does not meet target {}", hex::encode(digest), hex::encode(target_be))]
    TargetNotMet {
        digest: [u8; 32],
        target_be: [u8; 32],
    },
}

/// Precomputed `8,192 B` zero-seed prefix BLAKE3 chaining values (`8` leaf CVs + 3-level subtree root).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroCvCache {
    pub leaf_cvs: [[u8; 32]; ZERO_SEED_CHUNKS],
    pub subtree_root: [u8; 32],
}

/// Materialized reference matrices and binary Merkle trees for compact/self-test geometries.
#[derive(Debug, Clone)]
pub struct JobReferenceMatrices {
    pub k_job: [u8; 32],
    pub zero_cv_cache: ZeroCvCache,
    pub params: PearlMiningParams,
    pub a_mat: Vec<i8>,
    pub a_leaf_cvs: Vec<[u8; 32]>,
    pub a_levels: Vec<Vec<[u8; 32]>>,
    pub root_a: [u8; 32],
    pub b_t_mat: Vec<i8>,
    pub b_leaf_cvs: Vec<[u8; 32]>,
    pub b_levels: Vec<Vec<[u8; 32]>>,
    pub root_b: [u8; 32],
}

/// Either pre-materialized matrices (fast for compact self-tests) or on-demand evaluation
/// (low-memory path for large mainnet geometries like `main8192` / `gen16x12`).
pub enum VerificationContext<'a> {
    Materialized(&'a JobReferenceMatrices),
    OnDemand {
        root_a: [u8; 32],
        root_b: [u8; 32],
        zero_cv_cache: &'a ZeroCvCache,
    },
}

// ── Low-Level BLAKE3 Primitives (exact parity with blake3_device.h) ──────────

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

/// Computes the keyed BLAKE3 chunk chaining value for a `1,024 B` chunk at `chunk_counter`
/// (matching `blake3_keyed_chunk_cv` in `blake3_device.h` bit-for-bit).
pub fn blake3_keyed_chunk_cv(
    k_job: &[u8; 32],
    data_1024b: &[u8; MERKLE_CHUNK_BYTES],
    chunk_counter: u64,
) -> [u8; 32] {
    let mut cv = bytes_to_words_le(k_job);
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

/// Computes the keyed BLAKE3 chunk chaining value for an all-zero `1,024 B` chunk at `chunk_counter`.
pub fn blake3_keyed_zero_chunk_cv(k_job: &[u8; 32], chunk_counter: u64) -> [u8; 32] {
    let mut cv = bytes_to_words_le(k_job);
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

/// Combines two 32-byte chaining values into a keyed parent CV (or final root digest).
pub fn blake3_keyed_parent_cv(
    k_job: &[u8; 32],
    left_cv: &[u8; 32],
    right_cv: &[u8; 32],
    is_root: bool,
) -> [u8; 32] {
    let key_words = bytes_to_words_le(k_job);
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

/// Keyed BLAKE3 XOF generating `1,024` bytes for a single-block input (`msg.len() <= 64`).
#[inline]
pub fn blake3_keyed_xof_1024(k_job: &[u8; 32], msg: &[u8]) -> [u8; MERKLE_CHUNK_BYTES] {
    let mut out = [0u8; MERKLE_CHUNK_BYTES];
    let mut hasher = blake3::Hasher::new_keyed(k_job);
    hasher.update(msg);
    hasher.finalize_xof().fill(&mut out);
    out
}

// ── PearlHash Domain Math (exact parity with pearl_math.h & jobprep.hip) ─────

/// Quantizes a raw byte to signed `int7` in `[-64, 63]` stored as `i8`.
#[inline]
pub const fn quantize_int7(b: u8) -> i8 {
    ((b & 0x7F) as i32 - 64) as i8
}

/// Computes `K_job = BLAKE3_keyed(KEY_PEARL_JOB_DOMAIN, header_76b)`.
pub fn derive_job_key(header_76b: &[u8; 76]) -> [u8; 32] {
    *blake3::keyed_hash(&KEY_PEARL_JOB_DOMAIN, header_76b).as_bytes()
}

/// Computes `header_hash = BLAKE3(header_76b)` used to bind `PlainProof::header_hash`.
pub fn compute_header_hash(header_76b: &[u8; 76]) -> [u8; 32] {
    *blake3::hash(header_76b).as_bytes()
}

/// Precomputes the `8` leaf CVs and 3-level subtree root of the `8,192 B` zero-seed prefix.
pub fn compute_zero_cv_cache(k_job: &[u8; 32]) -> ZeroCvCache {
    let mut leaf_cvs = [[0u8; 32]; ZERO_SEED_CHUNKS];
    for (i, cv) in leaf_cvs.iter_mut().enumerate() {
        *cv = blake3_keyed_zero_chunk_cv(k_job, i as u64);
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

/// Generates a single `1,024 B` quantized `int7` leaf of matrix `A` and its chunk CV.
pub fn generate_a_leaf(k_job: &[u8; 32], leaf_idx: u64) -> ([i8; MERKLE_CHUNK_BYTES], [u8; 32]) {
    let mut msg = [0u8; 9];
    msg[0] = DOMAIN_BYTE_A;
    msg[1..9].copy_from_slice(&leaf_idx.to_le_bytes());
    let raw = blake3_keyed_xof_1024(k_job, &msg);

    let mut q_i8 = [0i8; MERKLE_CHUNK_BYTES];
    let mut q_u8 = [0u8; MERKLE_CHUNK_BYTES];
    for i in 0..MERKLE_CHUNK_BYTES {
        let q = quantize_int7(raw[i]);
        q_i8[i] = q;
        q_u8[i] = q as u8;
    }
    let cv = blake3_keyed_chunk_cv(k_job, &q_u8, leaf_idx);
    (q_i8, cv)
}

/// Generates a single `1,024 B` quantized `int7` leaf for `U_B` (`0x02`) or `V_B` (`0x03`).
pub fn generate_uv_leaf(
    k_job: &[u8; 32],
    domain_byte: u8,
    leaf_idx: u64,
) -> [i8; MERKLE_CHUNK_BYTES] {
    let mut msg = [0u8; 9];
    msg[0] = domain_byte;
    msg[1..9].copy_from_slice(&leaf_idx.to_le_bytes());
    let raw = blake3_keyed_xof_1024(k_job, &msg);

    let mut q_i8 = [0i8; MERKLE_CHUNK_BYTES];
    for i in 0..MERKLE_CHUNK_BYTES {
        q_i8[i] = quantize_int7(raw[i]);
    }
    q_i8
}

/// Builds a binary keyed BLAKE3 Merkle tree from `leaf_cvs`, pairing odd trailing nodes with `zero_cv`.
///
/// Returns `(levels, root)` where `levels[0] == leaf_cvs` and `levels.last()[0] == root`.
pub fn build_merkle_tree(
    k_job: &[u8; 32],
    leaf_cvs: &[[u8; 32]],
    zero_cv: &[u8; 32],
) -> (Vec<Vec<[u8; 32]>>, [u8; 32]) {
    assert!(!leaf_cvs.is_empty(), "Merkle tree requires >= 1 leaf");
    if leaf_cvs.len() == 1 {
        let root = blake3_keyed_parent_cv(k_job, &leaf_cvs[0], zero_cv, true);
        return (vec![leaf_cvs.to_vec(), vec![root]], root);
    }

    let mut levels: Vec<Vec<[u8; 32]>> = Vec::new();
    levels.push(leaf_cvs.to_vec());

    loop {
        let prev = levels.last().expect("non-empty levels");
        let out_count = prev.len().div_ceil(2);
        let is_root = out_count == 1;
        let next: Vec<[u8; 32]> = (0..out_count)
            .into_par_iter()
            .map(|idx| {
                let left = &prev[idx * 2];
                let right = prev.get(idx * 2 + 1).unwrap_or(zero_cv);
                blake3_keyed_parent_cv(k_job, left, right, is_root)
            })
            .collect();
        levels.push(next);
        if is_root {
            break;
        }
    }

    let root = levels.last().expect("root level")[0];
    (levels, root)
}

/// Constructs a `MerkleProof` for `leaf_idx` from materialized leaf bytes and tree levels.
pub fn open_merkle_proof(
    leaf_data_i8: &[i8],
    levels: &[Vec<[u8; 32]>],
    leaf_idx: u64,
    zero_cv: &[u8; 32],
    root: [u8; 32],
) -> MerkleProof {
    let start = (leaf_idx as usize) * MERKLE_CHUNK_BYTES;
    let leaf_data: Vec<u8> = leaf_data_i8[start..start + MERKLE_CHUNK_BYTES]
        .iter()
        .map(|&v| v as u8)
        .collect();

    let depth = levels.len().saturating_sub(1);
    let mut sibling_hashes = Vec::with_capacity(depth);
    let mut idx = leaf_idx as usize;
    for level in levels.iter().take(depth) {
        let sib_idx = idx ^ 1;
        let sib = level.get(sib_idx).copied().unwrap_or(*zero_cv);
        sibling_hashes.push(sib);
        idx >>= 1;
    }

    MerkleProof {
        leaf_index: leaf_idx,
        leaf_data,
        sibling_hashes,
        tree_depth: depth as u8,
        root_hash: root,
    }
}

/// Verifies a `MerkleProof` against `k_job` and `proof.root_hash`.
pub fn verify_merkle_proof(
    k_job: &[u8; 32],
    proof: &MerkleProof,
    matrix_name: &'static str,
) -> Result<(), VerifyError> {
    if proof.leaf_data.len() != MERKLE_CHUNK_BYTES {
        return Err(VerifyError::MerkleMismatch {
            matrix: matrix_name,
            detail: format!(
                "leaf_data len {} != {MERKLE_CHUNK_BYTES}",
                proof.leaf_data.len()
            ),
        });
    }
    if proof.sibling_hashes.len() != proof.tree_depth as usize || proof.tree_depth == 0 {
        return Err(VerifyError::MerkleMismatch {
            matrix: matrix_name,
            detail: format!(
                "sibling_hashes.len() {} != tree_depth {}",
                proof.sibling_hashes.len(),
                proof.tree_depth
            ),
        });
    }

    let leaf_arr: &[u8; MERKLE_CHUNK_BYTES] =
        proof.leaf_data.as_slice().try_into().expect("1024 bytes");
    let mut cur = blake3_keyed_chunk_cv(k_job, leaf_arr, proof.leaf_index);
    let mut idx = proof.leaf_index;
    let depth = proof.sibling_hashes.len();

    for (lvl, sib) in proof.sibling_hashes.iter().enumerate() {
        let is_root = lvl + 1 == depth;
        cur = if (idx & 1) == 0 {
            blake3_keyed_parent_cv(k_job, &cur, sib, is_root)
        } else {
            blake3_keyed_parent_cv(k_job, sib, &cur, is_root)
        };
        idx >>= 1;
    }

    if cur != proof.root_hash {
        return Err(VerifyError::MerkleMismatch {
            matrix: matrix_name,
            detail: format!(
                "reconstructed root {} != proof root {}",
                hex::encode(cur),
                hex::encode(proof.root_hash)
            ),
        });
    }
    Ok(())
}

/// Output tuple from building a matrix (`A` or `B_T`) together with its binary Merkle tree.
pub type MatrixMerkleBuild = (Vec<i8>, Vec<[u8; 32]>, Vec<Vec<[u8; 32]>>, [u8; 32]);

/// Builds matrix `A` (`m x k`, row-major) and its binary keyed BLAKE3 Merkle tree in parallel.
pub fn build_a_matrix_and_merkle(
    k_job: &[u8; 32],
    m: u32,
    k: u32,
    zero_cv: &[u8; 32],
) -> MatrixMerkleBuild {
    let total_leaves = ((m as u64) * (k as u64)) / (MERKLE_CHUNK_BYTES as u64);
    let results: Vec<([i8; MERKLE_CHUNK_BYTES], [u8; 32])> = (0..total_leaves)
        .into_par_iter()
        .map(|leaf_idx| generate_a_leaf(k_job, leaf_idx))
        .collect();

    let mut a_mat = Vec::with_capacity((total_leaves as usize) * MERKLE_CHUNK_BYTES);
    let mut leaf_cvs = Vec::with_capacity(total_leaves as usize);
    for (leaf_data, cv) in results {
        a_mat.extend_from_slice(&leaf_data);
        leaf_cvs.push(cv);
    }
    let (levels, root_a) = build_merkle_tree(k_job, &leaf_cvs, zero_cv);
    (a_mat, leaf_cvs, levels, root_a)
}

/// Generates rank-128 factors `U_B` (`k x 128`) and `V_B` (`128 x n`).
pub fn generate_uv_factors(k_job: &[u8; 32], k: u32, n: u32) -> (Vec<i8>, Vec<i8>) {
    let u_leaves = ((k as u64) * (PEARL_RANK as u64)) / (MERKLE_CHUNK_BYTES as u64);
    let v_leaves = ((PEARL_RANK as u64) * (n as u64)) / (MERKLE_CHUNK_BYTES as u64);

    let u_chunks: Vec<[i8; MERKLE_CHUNK_BYTES]> = (0..u_leaves)
        .into_par_iter()
        .map(|idx| generate_uv_leaf(k_job, DOMAIN_BYTE_U_B, idx))
        .collect();
    let v_chunks: Vec<[i8; MERKLE_CHUNK_BYTES]> = (0..v_leaves)
        .into_par_iter()
        .map(|idx| generate_uv_leaf(k_job, DOMAIN_BYTE_V_B, idx))
        .collect();

    let mut u_b = Vec::with_capacity((u_leaves as usize) * MERKLE_CHUNK_BYTES);
    for c in u_chunks {
        u_b.extend_from_slice(&c);
    }
    let mut v_b = Vec::with_capacity((v_leaves as usize) * MERKLE_CHUNK_BYTES);
    for c in v_chunks {
        v_b.extend_from_slice(&c);
    }
    (u_b, v_b)
}

/// Expands `B_T[j * k + t]` from rank-128 factors `(U_B, V_B)` and builds its Merkle tree.
pub fn expand_b_t_and_merkle(
    k_job: &[u8; 32],
    k: u32,
    n: u32,
    zero_cv: &[u8; 32],
) -> MatrixMerkleBuild {
    let (u_b, v_b) = generate_uv_factors(k_job, k, n);
    let k_job_0 = u32::from_le_bytes([k_job[0], k_job[1], k_job[2], k_job[3]]);
    let total_leaves = ((n as u64) * (k as u64)) / (MERKLE_CHUNK_BYTES as u64);
    let k_usize = k as usize;
    let n_usize = n as usize;

    let results: Vec<([i8; MERKLE_CHUNK_BYTES], [u8; 32])> = (0..total_leaves)
        .into_par_iter()
        .map(|leaf_idx| {
            let base_elem = (leaf_idx as usize) * MERKLE_CHUNK_BYTES;
            let mut j = base_elem / k_usize;
            let mut t = base_elem - j * k_usize;
            let mut q_i8 = [0i8; MERKLE_CHUNK_BYTES];
            let mut q_u8 = [0u8; MERKLE_CHUNK_BYTES];

            for i in 0..MERKLE_CHUNK_BYTES {
                let u_row = &u_b[t * 128..(t + 1) * 128];
                let mut dot_u = 0u32;
                for r in 0..128usize {
                    let prod = (u_row[r] as i32) * (v_b[r * n_usize + j] as i32);
                    dot_u = dot_u.wrapping_add(prod as u32);
                }
                let mixed = dot_u.wrapping_mul(0x9E37_79B9)
                    ^ (t as u32).wrapping_mul(0x85EB_CA6B)
                    ^ (j as u32).wrapping_mul(0xC2B2_AE35)
                    ^ k_job_0;
                let q = quantize_int7(((mixed ^ (mixed >> 16)) & 0x7F) as u8);
                q_i8[i] = q;
                q_u8[i] = q as u8;

                t += 1;
                if t == k_usize {
                    t = 0;
                    j += 1;
                }
            }

            let cv = blake3_keyed_chunk_cv(k_job, &q_u8, leaf_idx);
            (q_i8, cv)
        })
        .collect();

    let mut b_t_mat = Vec::with_capacity((total_leaves as usize) * MERKLE_CHUNK_BYTES);
    let mut leaf_cvs = Vec::with_capacity(total_leaves as usize);
    for (leaf_data, cv) in results {
        b_t_mat.extend_from_slice(&leaf_data);
        leaf_cvs.push(cv);
    }
    let (levels, root_b) = build_merkle_tree(k_job, &leaf_cvs, zero_cv);
    (b_t_mat, leaf_cvs, levels, root_b)
}

/// Materializes full `A`, `B_T`, and Merkle trees for compact geometries (e.g. startup self-test).
pub fn build_reference_matrices(
    header_76b: &[u8; 76],
    params: PearlMiningParams,
) -> Result<JobReferenceMatrices, VerifyError> {
    validate_params(&params).map_err(|e| VerifyError::InvalidParams(e.to_string()))?;
    let k_job = derive_job_key(header_76b);
    let zero_cv_cache = compute_zero_cv_cache(&k_job);
    let zero_cv = &zero_cv_cache.leaf_cvs[0];
    let (a_mat, a_leaf_cvs, a_levels, root_a) =
        build_a_matrix_and_merkle(&k_job, params.m, params.k, zero_cv);
    let (b_t_mat, b_leaf_cvs, b_levels, root_b) =
        expand_b_t_and_merkle(&k_job, params.k, params.n, zero_cv);

    Ok(JobReferenceMatrices {
        k_job,
        zero_cv_cache,
        params,
        a_mat,
        a_leaf_cvs,
        a_levels,
        root_a,
        b_t_mat,
        b_leaf_cvs,
        b_levels,
        root_b,
    })
}

#[inline]
fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    x
}

/// Deterministic 32-bit noise term matching `pearl_noise32` in `pearl_math.h` bit-for-bit.
#[inline]
pub fn pearl_noise32(s_nu: &[u32; 8], row: u32, col: u32) -> i32 {
    let x = s_nu[0]
        ^ row.wrapping_mul(0x9E37_79B1)
        ^ col.wrapping_mul(0x85EB_CA77)
        ^ s_nu[1].rotate_left(row & 31)
        ^ s_nu[2].rotate_left(col & 31);
    mix32(x) as i32
}

/// Computes per-nonce seed `S_nu` (`8` LE `u32` words) matching `compute_nonce_seed` in `pearl_math.h`.
pub fn compute_nonce_seed(
    k_job: &[u8; 32],
    nonce: u64,
    params: &PearlMiningParams,
) -> [u32; 8] {
    let mut msg = [0u8; 24];
    msg[0..8].copy_from_slice(&nonce.to_le_bytes());
    msg[8..12].copy_from_slice(&params.m.to_le_bytes());
    msg[12..16].copy_from_slice(&params.n.to_le_bytes());
    msg[16..20].copy_from_slice(&params.k.to_le_bytes());
    msg[20..24].copy_from_slice(&params.rank.to_le_bytes());
    let digest = *blake3::keyed_hash(k_job, &msg).as_bytes();
    bytes_to_words_le(&digest)
}

/// Computes the exact NoisyGEMM accumulator tile `C[tile_row..+h, tile_col..+w]` in row-major order.
#[allow(clippy::too_many_arguments)]
pub fn compute_tile_c(
    a_mat: &[i8],
    b_t_mat: &[i8],
    k: u32,
    s_nu: &[u32; 8],
    tile_row: u32,
    tile_col: u32,
    h: u32,
    w: u32,
) -> Vec<i32> {
    let k_usize = k as usize;
    let h_usize = h as usize;
    let w_usize = w as usize;
    let mut out = vec![0i32; h_usize * w_usize];

    for tr in 0..h_usize {
        let row = tile_row as usize + tr;
        let a_row = &a_mat[row * k_usize..(row + 1) * k_usize];
        for tc in 0..w_usize {
            let col = tile_col as usize + tc;
            let b_row = &b_t_mat[col * k_usize..(col + 1) * k_usize];
            let mut acc: i32 = 0;
            for t in 0..k_usize {
                acc = acc.wrapping_add((a_row[t] as i32).wrapping_mul(b_row[t] as i32));
            }
            let noise = pearl_noise32(s_nu, row as u32, col as u32);
            out[tr * w_usize + tc] = acc.wrapping_add(noise);
        }
    }
    out
}

/// On-demand single-tile evaluator for large mainnet geometries (`main8192`, `gen16x12`, `default_arch`).
///
/// Generates only the `A`, `U_B`, and `V_B` leaves touched by `(tile_row..+h, tile_col..+w)`,
/// keeping host memory to a few MiB and runtime to a few milliseconds.
pub fn evaluate_tile_on_demand(
    k_job: &[u8; 32],
    params: &PearlMiningParams,
    nonce: u64,
    tile_row: u32,
    tile_col: u32,
) -> Result<Vec<i32>, VerifyError> {
    validate_params(params).map_err(|e| VerifyError::InvalidParams(e.to_string()))?;
    let h = params.rows_pattern;
    let w = params.cols_pattern;
    if tile_row >= params.m
        || tile_col >= params.n
        || tile_row % h != 0
        || tile_col % w != 0
        || tile_row + h > params.m
        || tile_col + w > params.n
    {
        return Err(VerifyError::OutOfBoundsCheckerCoord {
            row: tile_row,
            col: tile_col,
            max_row: params.m,
            max_col: params.n,
            tile_h: h,
            tile_w: w,
        });
    }

    let k_usize = params.k as usize;
    let n_usize = params.n as usize;
    let h_usize = h as usize;
    let w_usize = w as usize;

    // 1. Materialize only the A rows [tile_row .. tile_row + h)
    let a_start_elem = (tile_row as usize) * k_usize;
    let a_end_elem = a_start_elem + h_usize * k_usize;
    let a_first_leaf = (a_start_elem / MERKLE_CHUNK_BYTES) as u64;
    let a_last_leaf = ((a_end_elem - 1) / MERKLE_CHUNK_BYTES) as u64;
    let a_leaves: Vec<[i8; MERKLE_CHUNK_BYTES]> = (a_first_leaf..=a_last_leaf)
        .into_par_iter()
        .map(|leaf_idx| generate_a_leaf(k_job, leaf_idx).0)
        .collect();
    let mut a_rows = vec![0i8; h_usize * k_usize];
    for (idx, dst) in a_rows.iter_mut().enumerate() {
        let abs_elem = a_start_elem + idx;
        let leaf_off = (abs_elem / MERKLE_CHUNK_BYTES) - (a_first_leaf as usize);
        let in_leaf = abs_elem % MERKLE_CHUNK_BYTES;
        *dst = a_leaves[leaf_off][in_leaf];
    }

    // 2. Materialize U_B (k * 128 bytes; e.g. 1 MiB for k=8192, 4 MiB for k=32768)
    let u_leaves = u_b_leaf_count(params);
    let u_chunks: Vec<[i8; MERKLE_CHUNK_BYTES]> = (0..u_leaves)
        .into_par_iter()
        .map(|idx| generate_uv_leaf(k_job, DOMAIN_BYTE_U_B, idx))
        .collect();
    let mut u_b = Vec::with_capacity((u_leaves as usize) * MERKLE_CHUNK_BYTES);
    for c in u_chunks {
        u_b.extend_from_slice(&c);
    }

    // 3. Materialize only the V_B leaves covering columns [tile_col .. tile_col + w) for r in 0..128
    let mut needed_v_leaves = Vec::with_capacity(128 * 2);
    for r in 0..128usize {
        let start_elem = r * n_usize + (tile_col as usize);
        let end_elem = start_elem + w_usize - 1;
        let lf0 = (start_elem / MERKLE_CHUNK_BYTES) as u64;
        let lf1 = (end_elem / MERKLE_CHUNK_BYTES) as u64;
        needed_v_leaves.push(lf0);
        if lf1 != lf0 {
            needed_v_leaves.push(lf1);
        }
    }
    needed_v_leaves.sort_unstable();
    needed_v_leaves.dedup();
    let v_leaf_map: HashMap<u64, [i8; MERKLE_CHUNK_BYTES]> = needed_v_leaves
        .into_par_iter()
        .map(|lf| (lf, generate_uv_leaf(k_job, DOMAIN_BYTE_V_B, lf)))
        .collect();

    // Extract compact v_cols[tc][r] = V_B[r * n + (tile_col + tc)]
    let mut v_cols = vec![[0i8; 128]; w_usize];
    for (tc, v_col) in v_cols.iter_mut().enumerate() {
        let j = (tile_col as usize) + tc;
        for (r, slot) in v_col.iter_mut().enumerate() {
            let elem = r * n_usize + j;
            let lf = (elem / MERKLE_CHUNK_BYTES) as u64;
            let off = elem % MERKLE_CHUNK_BYTES;
            *slot = v_leaf_map[&lf][off];
        }
    }

    // 4. Expand B_T rows [tile_col .. tile_col + w) in parallel
    let k_job_0 = u32::from_le_bytes([k_job[0], k_job[1], k_job[2], k_job[3]]);
    let b_t_cols: Vec<Vec<i8>> = (0..w_usize)
        .into_par_iter()
        .map(|tc| {
            let j = (tile_col as usize) + tc;
            let v_col = &v_cols[tc];
            let mut col_buf = vec![0i8; k_usize];
            for (t, dst) in col_buf.iter_mut().enumerate() {
                let u_row = &u_b[t * 128..(t + 1) * 128];
                let mut dot_u = 0u32;
                for r in 0..128usize {
                    let prod = (u_row[r] as i32) * (v_col[r] as i32);
                    dot_u = dot_u.wrapping_add(prod as u32);
                }
                let mixed = dot_u.wrapping_mul(0x9E37_79B9)
                    ^ (t as u32).wrapping_mul(0x85EB_CA6B)
                    ^ (j as u32).wrapping_mul(0xC2B2_AE35)
                    ^ k_job_0;
                *dst = quantize_int7(((mixed ^ (mixed >> 16)) & 0x7F) as u8);
            }
            col_buf
        })
        .collect();

    // 5. Exact wrapping INT32 dot product + noise
    let s_nu = compute_nonce_seed(k_job, nonce, params);
    let mut out = vec![0i32; h_usize * w_usize];
    for tr in 0..h_usize {
        let a_row = &a_rows[tr * k_usize..(tr + 1) * k_usize];
        for tc in 0..w_usize {
            let b_row = &b_t_cols[tc];
            let mut acc: i32 = 0;
            for t in 0..k_usize {
                acc = acc.wrapping_add((a_row[t] as i32).wrapping_mul(b_row[t] as i32));
            }
            let noise = pearl_noise32(&s_nu, tile_row + tr as u32, tile_col + tc as u32);
            out[tr * w_usize + tc] = acc.wrapping_add(noise);
        }
    }

    Ok(out)
}

/// Computes `c_tile_hash = BLAKE3_keyed(K_job, c_tile_le_bytes)`.
pub fn compute_tile_digest(k_job: &[u8; 32], c_tile: &[i32]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(c_tile.len() * 4);
    for &w in c_tile {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    *blake3::keyed_hash(k_job, &buf).as_bytes()
}

/// Computes `D_ticket = BLAKE3_keyed(KEY_PEARL_TICKET_DOMAIN, root_a || root_b || nonce || tile_row || tile_col || c_tile_hash)`.
pub fn compute_ticket_digest(
    root_a: &[u8; 32],
    root_b: &[u8; 32],
    nonce: u64,
    tile_row: u32,
    tile_col: u32,
    c_tile_hash: &[u8; 32],
) -> [u8; 32] {
    let mut msg = [0u8; 112];
    msg[0..32].copy_from_slice(root_a);
    msg[32..64].copy_from_slice(root_b);
    msg[64..72].copy_from_slice(&nonce.to_le_bytes());
    msg[72..76].copy_from_slice(&tile_row.to_le_bytes());
    msg[76..80].copy_from_slice(&tile_col.to_le_bytes());
    msg[80..112].copy_from_slice(c_tile_hash);
    *blake3::keyed_hash(&KEY_PEARL_TICKET_DOMAIN, &msg).as_bytes()
}

/// Big-endian 256-bit unsigned comparison: returns `true` iff `digest <= target_be`.
#[inline]
pub fn meets_target_be(digest: &[u8; 32], target_be: &[u8; 32]) -> bool {
    digest <= target_be
}

/// Builds a complete valid `PlainProof` from materialized reference matrices for a winning tile.
pub fn build_plain_proof_from_ref(
    job: &ActiveJob,
    mats: &JobReferenceMatrices,
    nonce: u64,
    tile_row: u32,
    tile_col: u32,
    raw_tail: Vec<u8>,
) -> Result<(PlainProof, Vec<i32>), VerifyError> {
    if !(raw_tail.is_empty() || raw_tail.len() == 64) {
        return Err(VerifyError::InvalidTailPatch {
            len: raw_tail.len(),
        });
    }
    let s_nu = compute_nonce_seed(&mats.k_job, nonce, &job.params);
    let c_tile = compute_tile_c(
        &mats.a_mat,
        &mats.b_t_mat,
        job.params.k,
        &s_nu,
        tile_row,
        tile_col,
        job.params.rows_pattern,
        job.params.cols_pattern,
    );
    let c_tile_hash = compute_tile_digest(&mats.k_job, &c_tile);
    let ticket_digest = compute_ticket_digest(
        &mats.root_a,
        &mats.root_b,
        nonce,
        tile_row,
        tile_col,
        &c_tile_hash,
    );

    let a_leaf_idx = ((tile_row as u64) * (job.params.k as u64)) / (MERKLE_CHUNK_BYTES as u64);
    let b_leaf_idx = ((tile_col as u64) * (job.params.k as u64)) / (MERKLE_CHUNK_BYTES as u64);
    let zero_cv = &mats.zero_cv_cache.leaf_cvs[0];

    let a_proof = open_merkle_proof(&mats.a_mat, &mats.a_levels, a_leaf_idx, zero_cv, mats.root_a);
    let b_proof = open_merkle_proof(
        &mats.b_t_mat,
        &mats.b_levels,
        b_leaf_idx,
        zero_cv,
        mats.root_b,
    );

    let proof = PlainProof {
        header_hash: compute_header_hash(&job.header_76b),
        nonce,
        matrix_proof: MatrixMerkleProof { a_proof, b_proof },
        checker_coords: vec![(tile_row, tile_col)],
        raw_tail,
        ticket_digest,
    };
    Ok((proof, c_tile))
}

/// Mandatory Rayon CPU `pow_ref` verification gate.
///
/// Replays Merkle inclusion proofs, exact NoisyGEMM tile computation, optional GPU `sample_words`
/// comparison (reporting exact `row/col/word` on single-bit GPU corruption), ticket digest, and
/// 256-bit target comparison.
pub fn verify_candidate(
    job: &ActiveJob,
    proof: &PlainProof,
    ctx: &VerificationContext<'_>,
    gpu_sample_words: Option<&[i32; 8]>,
) -> Result<(), VerifyError> {
    validate_params(&job.params).map_err(|e| VerifyError::InvalidParams(e.to_string()))?;

    // 1. Header hash binding
    let expected_header_hash = compute_header_hash(&job.header_76b);
    if proof.header_hash != expected_header_hash {
        return Err(VerifyError::HeaderHashMismatch);
    }

    // 2. Strict 0 | 64 B tail patch check
    if !(proof.raw_tail.is_empty() || proof.raw_tail.len() == 64) {
        return Err(VerifyError::InvalidTailPatch {
            len: proof.raw_tail.len(),
        });
    }

    // 3. Checker coordinates non-empty & strictly inside [0, searchM) x [0, N)
    let h = job.params.rows_pattern;
    let w = job.params.cols_pattern;
    if proof.checker_coords.is_empty() {
        return Err(VerifyError::OutOfBoundsCheckerCoord {
            row: 0,
            col: 0,
            max_row: job.params.m,
            max_col: job.params.n,
            tile_h: h,
            tile_w: w,
        });
    }
    for &(row, col) in &proof.checker_coords {
        if row >= job.params.m
            || col >= job.params.n
            || row % h != 0
            || col % w != 0
            || row + h > job.params.m
            || col + w > job.params.n
        {
            return Err(VerifyError::OutOfBoundsCheckerCoord {
                row,
                col,
                max_row: job.params.m,
                max_col: job.params.n,
                tile_h: h,
                tile_w: w,
            });
        }
    }

    let k_job = derive_job_key(&job.header_76b);
    let (expected_root_a, expected_root_b) = match ctx {
        VerificationContext::Materialized(m) => (m.root_a, m.root_b),
        VerificationContext::OnDemand { root_a, root_b, .. } => (*root_a, *root_b),
    };

    // 4. Merkle proof checks for A and B
    if proof.matrix_proof.a_proof.root_hash != expected_root_a {
        return Err(VerifyError::MerkleMismatch {
            matrix: "A",
            detail: "proof root_a does not match job commitment root_a".to_string(),
        });
    }
    if proof.matrix_proof.b_proof.root_hash != expected_root_b {
        return Err(VerifyError::MerkleMismatch {
            matrix: "B",
            detail: "proof root_b does not match job commitment root_b".to_string(),
        });
    }
    if proof.matrix_proof.a_proof.leaf_index >= a_leaf_count(&job.params) {
        return Err(VerifyError::MerkleMismatch {
            matrix: "A",
            detail: format!("leaf_index {} out of range", proof.matrix_proof.a_proof.leaf_index),
        });
    }
    if proof.matrix_proof.b_proof.leaf_index >= b_leaf_count(&job.params) {
        return Err(VerifyError::MerkleMismatch {
            matrix: "B",
            detail: format!("leaf_index {} out of range", proof.matrix_proof.b_proof.leaf_index),
        });
    }
    verify_merkle_proof(&k_job, &proof.matrix_proof.a_proof, "A")?;
    verify_merkle_proof(&k_job, &proof.matrix_proof.b_proof, "B")?;

    // 5. Recompute primary winning tile C and compare sample_words (exact row/col/word diff)
    let (tile_row, tile_col) = proof.checker_coords[0];
    let cpu_c_tile = match ctx {
        VerificationContext::Materialized(m) => {
            let s_nu = compute_nonce_seed(&k_job, proof.nonce, &job.params);
            compute_tile_c(
                &m.a_mat,
                &m.b_t_mat,
                job.params.k,
                &s_nu,
                tile_row,
                tile_col,
                h,
                w,
            )
        }
        VerificationContext::OnDemand { .. } => {
            evaluate_tile_on_demand(&k_job, &job.params, proof.nonce, tile_row, tile_col)?
        }
    };

    if let Some(gpu_words) = gpu_sample_words {
        let check_len = cpu_c_tile.len().min(8);
        for (word_idx, (&gpu_word, &cpu_word)) in gpu_words[..check_len]
            .iter()
            .zip(cpu_c_tile[..check_len].iter())
            .enumerate()
        {
            if gpu_word != cpu_word {
                let tr = (word_idx as u32) / w;
                let tc = (word_idx as u32) % w;
                return Err(VerifyError::TranscriptMismatch {
                    row: tile_row + tr,
                    col: tile_col + tc,
                    word_idx,
                    gpu_word,
                    cpu_word,
                });
            }
        }
    }

    // 6. Recompute tile digest & ticket digest
    let c_tile_hash = compute_tile_digest(&k_job, &cpu_c_tile);
    let cpu_digest = compute_ticket_digest(
        &expected_root_a,
        &expected_root_b,
        proof.nonce,
        tile_row,
        tile_col,
        &c_tile_hash,
    );
    if cpu_digest != proof.ticket_digest {
        return Err(VerifyError::DigestMismatch {
            gpu_digest: proof.ticket_digest,
            cpu_digest,
        });
    }

    // 7. Check target_be
    if !meets_target_be(&cpu_digest, &job.target_be) {
        return Err(VerifyError::TargetNotMet {
            digest: cpu_digest,
            target_be: job.target_be,
        });
    }

    Ok(())
}

/// Validates that `v_b_leaf_count` helper matches expected rank-128 factor sizing.
#[inline]
pub const fn expected_v_b_leaves(params: &PearlMiningParams) -> u64 {
    v_b_leaf_count(params)
}

/// Reference check confirming `ZERO_SEED_REGION_BYTES` uncached keyed BLAKE3 equals `compute_zero_cv_cache`.
pub fn uncached_zero_seed_root(k_job: &[u8; 32]) -> [u8; 32] {
    let zeros = [0u8; ZERO_SEED_REGION_BYTES];
    *blake3::keyed_hash(k_job, &zeros).as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::QualifiedProfile;

    fn sample_header() -> [u8; 76] {
        let mut h = [0u8; 76];
        for (i, b) in h.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(7);
        }
        h
    }

    #[test]
    fn domain_key_words_match_hip_header_verbatim() {
        let job_words = bytes_to_words_le(&KEY_PEARL_JOB_DOMAIN);
        assert_eq!(
            job_words,
            [
                0x494D_4F54,
                0x2D52_454E,
                0x5241_4550,
                0x4F4A_2D4C,
                0x4F44_2D42,
                0x4E49_414D,
                0x0031_562D,
                0x0000_0000,
            ]
        );
        let ticket_words = bytes_to_words_le(&KEY_PEARL_TICKET_DOMAIN);
        assert_eq!(
            ticket_words,
            [
                0x494D_4F54,
                0x2D52_454E,
                0x5241_4550,
                0x4954_2D4C,
                0x5445_4B43,
                0x4749_442D,
                0x2D54_5345,
                0x0000_3156,
            ]
        );
    }

    #[test]
    fn zero_seed_cv_cache_matches_uncached_blake3_keyed_hash() {
        let k_job = derive_job_key(&sample_header());
        let cache = compute_zero_cv_cache(&k_job);
        let uncached = uncached_zero_seed_root(&k_job);
        assert_eq!(
            cache.subtree_root, uncached,
            "8,192 B zero-seed CV tree root must match standard blake3::keyed_hash bit-for-bit"
        );
    }

    #[test]
    fn compact_materialized_and_on_demand_tile_match_bit_for_bit() {
        let header = sample_header();
        let params = QualifiedProfile::SelfTestCompact.params();
        let mats = build_reference_matrices(&header, params).unwrap();

        let nonce = 0x0001_0000_0000_002Au64;
        let s_nu = compute_nonce_seed(&mats.k_job, nonce, &params);
        let tile_mat = compute_tile_c(
            &mats.a_mat,
            &mats.b_t_mat,
            params.k,
            &s_nu,
            16,
            32,
            params.rows_pattern,
            params.cols_pattern,
        );
        let tile_ondemand =
            evaluate_tile_on_demand(&mats.k_job, &params, nonce, 16, 32).unwrap();
        assert_eq!(tile_mat, tile_ondemand);
    }

    #[test]
    fn on_demand_evaluates_all_mainnet_geometries_fast() {
        let k_job = derive_job_key(&sample_header());
        for profile in [
            QualifiedProfile::DefaultArch,
            QualifiedProfile::Gen16x12,
            QualifiedProfile::Main8192,
            QualifiedProfile::Main4096,
            QualifiedProfile::Pad4,
        ] {
            let p = profile.params();
            let tile = evaluate_tile_on_demand(&k_job, &p, 12345, 0, 0).unwrap();
            assert_eq!(tile.len(), (p.rows_pattern * p.cols_pattern) as usize);
        }
    }

    #[test]
    fn verify_candidate_accepts_valid_and_reports_exact_row_col_word_on_mutation() {
        let header = sample_header();
        let params = QualifiedProfile::SelfTestCompact.params();
        let mats = build_reference_matrices(&header, params).unwrap();
        let job = ActiveJob {
            job_generation: 1,
            job_id: "kat-1".into(),
            header_76b: header,
            target_be: [0xff; 32],
            clean_jobs: true,
            params,
        };

        let (proof, c_tile) =
            build_plain_proof_from_ref(&job, &mats, 77, 24, 64, vec![0xAB; 64]).unwrap();
        let mut sample_words = [0i32; 8];
        sample_words.copy_from_slice(&c_tile[..8]);

        let ctx = VerificationContext::Materialized(&mats);
        verify_candidate(&job, &proof, &ctx, Some(&sample_words)).expect("valid proof must pass");

        // Inject single-bit flip in word 5 -> row = 24 + 0, col = 64 + 5 = 69
        let mut bad_words = sample_words;
        bad_words[5] ^= 1;
        let err = verify_candidate(&job, &proof, &ctx, Some(&bad_words)).unwrap_err();
        assert_eq!(
            err,
            VerifyError::TranscriptMismatch {
                row: 24,
                col: 69,
                word_idx: 5,
                gpu_word: bad_words[5],
                cpu_word: sample_words[5],
            }
        );

        // Invalid tail_patch lengths rejected
        for bad_len in [1usize, 32, 63, 65] {
            let mut bad_proof = proof.clone();
            bad_proof.raw_tail = vec![0u8; bad_len];
            assert!(matches!(
                verify_candidate(&job, &bad_proof, &ctx, None),
                Err(VerifyError::InvalidTailPatch { len }) if len == bad_len
            ));
        }

        // Out-of-bounds checker coordinate rejected
        let mut oob_proof = proof.clone();
        oob_proof.checker_coords = vec![(params.m, 0)];
        assert!(matches!(
            verify_candidate(&job, &oob_proof, &ctx, None),
            Err(VerifyError::OutOfBoundsCheckerCoord { .. })
        ));
    }
}
