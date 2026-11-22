//! Tier-1 GPU PearlHash Jobprep, Merkle Commitment & Low-Rank Noise Expansion (`tominer-pearl`).
//!
//! Offloads `8,192 B` zero-CV precomputation, `A`/`B_T` zero-matrix Merkle leaf CVs and binary
//! tree folding (with exact `pearl-blake3` odd-node promotion), once-per-job `B_tensor` expansion,
//! and per-nonce `A_tensor` low-rank noise expansion directly to GPU global memory.

use std::ffi::c_void;

use thiserror::Error;
use tominer_core::protocol::{PearlMiningParams, PlainProof, SeedDerivation};
use tominer_hal::{DeviceBuf, GpuDevice, HalError, LaunchDims, ModuleHandle, StreamHandle};

use crate::params::{a_leaf_count, b_leaf_count, nonce_leaf_index, validate_params, ZERO_SEED_CHUNKS};

pub(crate) fn is_mock_device(dev: &dyn GpuDevice) -> bool {
    dev.identity().name.starts_with("Mock ")
}
use crate::pow_ref::{
    blake3_keyed_chunk_cv, build_dense_zero_plain_proof, compute_commitment_hash,
    compute_header_hash, compute_zero_cv_cache, derive_job_key, encode_nonce_leaf,
    fold_merkle_tree, words_to_bytes_le, MiningConfiguration, VerifyError, ZeroCvCache,
    ZeroMatrixMerkleTree,
};

/// Errors during Tier-1 GPU job preparation or per-nonce noise expansion.
#[derive(Debug, Error)]
pub enum JobPrepError {
    #[error("invalid Pearl mining geometry: {0}")]
    InvalidGeometry(String),

    #[error("GPU HAL error during jobprep: {0}")]
    Hal(#[from] HalError),

    #[error("proof verification/construction error: {0}")]
    Verify(#[from] VerifyError),

    #[error("GPU Merkle parity mismatch against CPU reference: {0}")]
    MerkleParity(String),
}

/// GPU buffers, precomputed `ZeroMatrixMerkleTree`s, and per-job `B_tensor` noise allocation
/// retained for the lifetime of an active mining job on a single GPU.
pub struct PreparedGpuJob {
    pub header_hash: [u8; 32],
    pub job_key: [u8; 32],
    pub params: PearlMiningParams,
    pub a_tree: ZeroMatrixMerkleTree,
    pub b_tree: ZeroMatrixMerkleTree,
    pub root_a: [u8; 32],
    pub root_b: [u8; 32],
    pub b_noise_seed: [u8; 32],
    pub zero_cv_cache: ZeroCvCache,
    pub nonce_leaf_idx: usize,
    pub cert_version: u32,
    pub noise_a_buf: DeviceBuf,
    pub noise_b_t_buf: DeviceBuf,
    pub a_noise_seed_buf: DeviceBuf,
    pub k_job_buf: DeviceBuf,
    perm_a_buf: DeviceBuf,
    perm_b_buf: DeviceBuf,
    b_noise_seed_buf: DeviceBuf,
    freed: bool,
}

impl PreparedGpuJob {
    /// Expands `B_tensor` once for `cert_version` if it changed since initial job prep.
    pub fn ensure_cert_version_on_stream(
        &mut self,
        dev: &dyn GpuDevice,
        jobprep_mod: ModuleHandle,
        stream: StreamHandle,
        cert_version: u32,
    ) -> Result<(), JobPrepError> {
        if cert_version == self.cert_version {
            return Ok(());
        }
        let derivation = SeedDerivation::from_cert_version(cert_version);
        let (b_noise_seed, _) = compute_commitment_hash(
            &self.job_key,
            &self.root_a,
            &self.root_b,
            self.params.m,
            self.params.n,
            derivation,
        );
        self.b_noise_seed = b_noise_seed;
        self.cert_version = cert_version;
        if !is_mock_device(dev) {
            expand_b_noise_on_stream(
                dev,
                jobprep_mod,
                stream,
                self.b_noise_seed_buf,
                self.perm_b_buf,
                self.noise_b_t_buf,
                &b_noise_seed,
                self.params.n,
                self.params.k,
                self.params.rank,
            )?;
            dev.stream_synchronize(stream)?;
        }
        Ok(())
    }

    /// Computes per-nonce salted commitment `a_noise_seed` for `nonce` (in row `m - 1` of `A`)
    /// and asynchronously launches GPU `A_tensor` permutation + noise expansion into `noise_a_buf`
    /// on `stream`.
    pub fn prepare_nonce_on_stream(
        &self,
        dev: &dyn GpuDevice,
        jobprep_mod: ModuleHandle,
        stream: StreamHandle,
        nonce: u64,
        cert_version: u32,
    ) -> Result<[u8; 32], JobPrepError> {
        let nonce_chunk = encode_nonce_leaf(nonce);
        let nonce_cv =
            blake3_keyed_chunk_cv(&self.job_key, &nonce_chunk, self.nonce_leaf_idx as u64);
        let hash_a = self
            .a_tree
            .root_with_patched_leaf(self.nonce_leaf_idx, nonce_cv);
        let derivation = SeedDerivation::from_cert_version(cert_version);
        let (_b_seed, a_noise_seed) = compute_commitment_hash(
            &self.job_key,
            &hash_a,
            &self.root_b,
            self.params.m,
            self.params.n,
            derivation,
        );

        if !is_mock_device(dev) {
            dev.memcpy_htod_async(self.a_noise_seed_buf, &a_noise_seed, stream)?;

            let gen_perm_fn = dev.get_function(jobprep_mod, "prl_jobprep_gen_perm")?;
            let expand_fn = dev.get_function(jobprep_mod, "prl_jobprep_expand_noise")?;

            let mut p_key = self.a_noise_seed_buf.ptr;
            let mut is_b: u32 = 0;
            let mut k_val = self.params.k;
            let mut rank_val = self.params.rank;
            let mut p_perm = self.perm_a_buf.ptr;
            let mut perm_args: [*mut c_void; 5] = [
                (&mut p_key as *mut u64).cast(),
                (&mut is_b as *mut u32).cast(),
                (&mut k_val as *mut u32).cast(),
                (&mut rank_val as *mut u32).cast(),
                (&mut p_perm as *mut u64).cast(),
            ];
            let num_perm_hashes = self.params.k.div_ceil(8);
            let perm_grid_x = num_perm_hashes.div_ceil(256).max(1);
            // SAFETY: `perm_args` matches `prl_jobprep_gen_perm(const u32*, u32, u32, u32, u32*)`.
            unsafe {
                dev.launch_kernel(
                    gen_perm_fn,
                    LaunchDims::linear(perm_grid_x, 256),
                    0,
                    stream,
                    &mut perm_args,
                )?;
            }

            let mut p_key2 = self.a_noise_seed_buf.ptr;
            let mut is_b2: u32 = 0;
            let mut p_perm2 = self.perm_a_buf.ptr;
            let mut num_rows = self.params.search_m();
            let mut k_val2 = self.params.k;
            let mut rank_val2 = self.params.rank;
            let mut p_out = self.noise_a_buf.ptr;
            let mut expand_args: [*mut c_void; 7] = [
                (&mut p_key2 as *mut u64).cast(),
                (&mut is_b2 as *mut u32).cast(),
                (&mut p_perm2 as *mut u64).cast(),
                (&mut num_rows as *mut u32).cast(),
                (&mut k_val2 as *mut u32).cast(),
                (&mut rank_val2 as *mut u32).cast(),
                (&mut p_out as *mut u64).cast(),
            ];
            // SAFETY: `expand_args` matches `prl_jobprep_expand_noise(const u32*, u32, const u32*, u32, u32, u32, int8_t*)`.
            unsafe {
                dev.launch_kernel(
                    expand_fn,
                    LaunchDims::linear(num_rows, 256),
                    0,
                    stream,
                    &mut expand_args,
                )?;
            }
        }

        Ok(a_noise_seed)
    }

    /// Assembles a complete [`PlainProof`] for `(nonce, tile_row, tile_col)` using the
    /// precomputed zero-matrix Merkle trees with the `nonce` leaf patched into `A`.
    pub fn open_plain_proof(
        &self,
        nonce: u64,
        tile_row: u32,
        tile_col: u32,
    ) -> Result<PlainProof, VerifyError> {
        build_dense_zero_plain_proof(
            &self.params,
            &self.a_tree,
            &self.b_tree,
            self.nonce_leaf_idx,
            nonce,
            tile_row,
            tile_col,
        )
    }

    /// Releases all GPU device buffers owned by this job.
    pub fn free_all(mut self, dev: &dyn GpuDevice) {
        self.free_inner(dev);
    }

    fn free_inner(&mut self, dev: &dyn GpuDevice) {
        if self.freed {
            return;
        }
        self.freed = true;
        let _ = dev.free_device(self.noise_a_buf);
        let _ = dev.free_device(self.noise_b_t_buf);
        let _ = dev.free_device(self.a_noise_seed_buf);
        let _ = dev.free_device(self.k_job_buf);
        let _ = dev.free_device(self.perm_a_buf);
        let _ = dev.free_device(self.perm_b_buf);
        let _ = dev.free_device(self.b_noise_seed_buf);
    }
}

/// Allocates persistent per-job buffers, constructs the GPU Merkle trees for zero matrices `A`
/// and `B_T`, and expands `B_tensor` noise once into GPU VRAM (`cert_version: 3` salted default).
pub fn prepare_gpu_job(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    header_76b: &[u8; 76],
    params: PearlMiningParams,
) -> Result<PreparedGpuJob, JobPrepError> {
    prepare_gpu_job_with_version(dev, jobprep_mod, stream, header_76b, params, 3)
}

/// Same as [`prepare_gpu_job`], parameterized by explicit `cert_version` (`>= 3` salted vs legacy).
pub fn prepare_gpu_job_with_version(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    header_76b: &[u8; 76],
    params: PearlMiningParams,
    cert_version: u32,
) -> Result<PreparedGpuJob, JobPrepError> {
    validate_params(&params).map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
    let config = MiningConfiguration::from_params(&params)
        .map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;

    let header_hash = compute_header_hash(header_76b);
    let job_key = derive_job_key(header_76b, &config);
    let zero_cv_cache = compute_zero_cv_cache(&job_key);

    let a_leaves = a_leaf_count(&params) as usize;
    let b_leaves = b_leaf_count(&params) as usize;
    let nonce_leaf_idx = nonce_leaf_index(&params) as usize;
    let search_m = params.search_m() as usize;

    let noise_a_bytes = search_m
        .checked_mul(params.k as usize)
        .ok_or_else(|| JobPrepError::InvalidGeometry("noise_a size overflow".into()))?;
    let noise_b_bytes = (params.n as usize)
        .checked_mul(params.k as usize)
        .ok_or_else(|| JobPrepError::InvalidGeometry("noise_b size overflow".into()))?;
    let perm_bytes = (params.k as usize)
        .checked_mul(8)
        .ok_or_else(|| JobPrepError::InvalidGeometry("perm buffer size overflow".into()))?;

    let k_job_buf = dev.alloc_device(32, 64)?;
    let a_noise_seed_buf = dev.alloc_device(32, 64)?;
    let b_noise_seed_buf = dev.alloc_device(32, 64)?;
    let perm_a_buf = dev.alloc_device(perm_bytes.max(64), 64)?;
    let perm_b_buf = dev.alloc_device(perm_bytes.max(64), 64)?;
    let noise_a_buf = dev.alloc_device(noise_a_bytes.max(64), 256)?;
    let noise_b_t_buf = dev.alloc_device(noise_b_bytes.max(64), 256)?;

    let init_res = (|| -> Result<(ZeroMatrixMerkleTree, ZeroMatrixMerkleTree, [u8; 32]), JobPrepError> {
        if is_mock_device(dev) {
            let a_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, a_leaves);
            let b_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, b_leaves);
            let root_b = b_tree.root();
            let derivation = SeedDerivation::from_cert_version(cert_version);
            let (b_noise_seed, _) = compute_commitment_hash(
                &job_key,
                &a_tree.root(),
                &root_b,
                params.m,
                params.n,
                derivation,
            );
            return Ok((a_tree, b_tree, b_noise_seed));
        }

        dev.memcpy_htod_async(k_job_buf, &job_key, stream)?;

        // Verify GPU `prl_jobprep_zero_cv` matches host `compute_zero_cv_cache`.
        let zero_cvs_buf = dev.alloc_device(ZERO_SEED_CHUNKS * 32, 64)?;
        let zero_root_buf = dev.alloc_device(32, 64)?;
        let zero_check_res = (|| -> Result<(), JobPrepError> {
            let fn_zero_cv = dev.get_function(jobprep_mod, "prl_jobprep_zero_cv")?;
            let mut p_k = k_job_buf.ptr;
            let mut p_cvs = zero_cvs_buf.ptr;
            let mut p_root = zero_root_buf.ptr;
            let mut args: [*mut c_void; 3] = [
                (&mut p_k as *mut u64).cast(),
                (&mut p_cvs as *mut u64).cast(),
                (&mut p_root as *mut u64).cast(),
            ];
            // SAFETY: `args` matches `prl_jobprep_zero_cv(const u32*, u32*, u32*)`.
            unsafe {
                dev.launch_kernel(fn_zero_cv, LaunchDims::linear(1, 32), 0, stream, &mut args)?;
            }
            dev.stream_synchronize(stream)?;
            let mut raw_root = [0u8; 32];
            dev.memcpy_dtoh(&mut raw_root, zero_root_buf)?;
            if raw_root != zero_cv_cache.subtree_root {
                return Err(JobPrepError::MerkleParity(format!(
                    "prl_jobprep_zero_cv root {} != CPU {}",
                    hex::encode(raw_root),
                    hex::encode(zero_cv_cache.subtree_root)
                )));
            }
            Ok(())
        })();
        let _ = dev.free_device(zero_cvs_buf);
        let _ = dev.free_device(zero_root_buf);
        zero_check_res?;

        // Build all-zero chunk CVs once for `max(a_leaves, b_leaves)` and fold `A` + `B_T` on GPU.
        let max_leaves = a_leaves.max(b_leaves);
        let zero_leaves_buf = dev.alloc_device(max_leaves * 32, 256)?;
        let scratch_a_buf = dev.alloc_device(max_leaves.div_ceil(2).max(1) * 32, 256)?;
        let scratch_b_buf = dev.alloc_device(max_leaves.div_ceil(4).max(1) * 32, 256)?;

        let trees_res = (|| -> Result<(ZeroMatrixMerkleTree, ZeroMatrixMerkleTree), JobPrepError> {
            let fn_leaf = dev.get_function(jobprep_mod, "prl_jobprep_zero_leaf_cvs")?;
            let fn_merkle = dev.get_function(jobprep_mod, "prl_jobprep_merkle_level")?;

            let mut p_k = k_job_buf.ptr;
            let mut p_out = zero_leaves_buf.ptr;
            let mut total_l = max_leaves as u64;
            let mut leaf_args: [*mut c_void; 3] = [
                (&mut p_k as *mut u64).cast(),
                (&mut p_out as *mut u64).cast(),
                (&mut total_l as *mut u64).cast(),
            ];
            let grid_x = (max_leaves as u64).div_ceil(256).max(1) as u32;
            // SAFETY: `leaf_args` matches `prl_jobprep_zero_leaf_cvs(const u32*, u32*, u64)`.
            unsafe {
                dev.launch_kernel(
                    fn_leaf,
                    LaunchDims::linear(grid_x, 256),
                    0,
                    stream,
                    &mut leaf_args,
                )?;
            }
            dev.stream_synchronize(stream)?;

            let mut all_leaf_bytes = vec![0u8; max_leaves * 32];
            dev.memcpy_dtoh(&mut all_leaf_bytes, zero_leaves_buf)?;
            let all_leaf_cvs = bytes_slice_to_cvs(&all_leaf_bytes);

            let a_tree = fold_tree_on_gpu(
                dev,
                fn_merkle,
                stream,
                k_job_buf,
                job_key,
                zero_leaves_buf,
                scratch_a_buf,
                scratch_b_buf,
                &all_leaf_cvs[..a_leaves],
            )?;
            let b_tree = fold_tree_on_gpu(
                dev,
                fn_merkle,
                stream,
                k_job_buf,
                job_key,
                zero_leaves_buf,
                scratch_a_buf,
                scratch_b_buf,
                &all_leaf_cvs[..b_leaves],
            )?;
            Ok((a_tree, b_tree))
        })();

        let _ = dev.free_device(zero_leaves_buf);
        let _ = dev.free_device(scratch_a_buf);
        let _ = dev.free_device(scratch_b_buf);

        let (a_tree, b_tree) = trees_res?;
        let root_a = a_tree.root();
        let root_b = b_tree.root();
        let derivation = SeedDerivation::from_cert_version(cert_version);
        let (b_noise_seed, _) = compute_commitment_hash(
            &job_key,
            &root_a,
            &root_b,
            params.m,
            params.n,
            derivation,
        );

        expand_b_noise_on_stream(
            dev,
            jobprep_mod,
            stream,
            b_noise_seed_buf,
            perm_b_buf,
            noise_b_t_buf,
            &b_noise_seed,
            params.n,
            params.k,
            params.rank,
        )?;
        dev.stream_synchronize(stream)?;

        Ok((a_tree, b_tree, b_noise_seed))
    })();

    match init_res {
        Ok((a_tree, b_tree, b_noise_seed)) => {
            let root_a = a_tree.root();
            let root_b = b_tree.root();
            Ok(PreparedGpuJob {
                header_hash,
                job_key,
                params,
                a_tree,
                b_tree,
                root_a,
                root_b,
                b_noise_seed,
                zero_cv_cache,
                nonce_leaf_idx,
                cert_version,
                noise_a_buf,
                noise_b_t_buf,
                a_noise_seed_buf,
                k_job_buf,
                perm_a_buf,
                perm_b_buf,
                b_noise_seed_buf,
                freed: false,
            })
        }
        Err(e) => {
            let _ = dev.free_device(noise_a_buf);
            let _ = dev.free_device(noise_b_t_buf);
            let _ = dev.free_device(a_noise_seed_buf);
            let _ = dev.free_device(k_job_buf);
            let _ = dev.free_device(perm_a_buf);
            let _ = dev.free_device(perm_b_buf);
            let _ = dev.free_device(b_noise_seed_buf);
            Err(e)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_b_noise_on_stream(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    b_noise_seed_buf: DeviceBuf,
    perm_b_buf: DeviceBuf,
    noise_b_t_buf: DeviceBuf,
    b_noise_seed: &[u8; 32],
    n: u32,
    k: u32,
    rank: u32,
) -> Result<(), JobPrepError> {
    dev.memcpy_htod_async(b_noise_seed_buf, b_noise_seed, stream)?;

    let gen_perm_fn = dev.get_function(jobprep_mod, "prl_jobprep_gen_perm")?;
    let expand_fn = dev.get_function(jobprep_mod, "prl_jobprep_expand_noise")?;

    let mut p_key = b_noise_seed_buf.ptr;
    let mut is_b: u32 = 1;
    let mut k_val = k;
    let mut rank_val = rank;
    let mut p_perm = perm_b_buf.ptr;
    let mut perm_args: [*mut c_void; 5] = [
        (&mut p_key as *mut u64).cast(),
        (&mut is_b as *mut u32).cast(),
        (&mut k_val as *mut u32).cast(),
        (&mut rank_val as *mut u32).cast(),
        (&mut p_perm as *mut u64).cast(),
    ];
    let perm_grid_x = k.div_ceil(8).div_ceil(256).max(1);
    // SAFETY: `perm_args` matches `prl_jobprep_gen_perm(const u32*, u32, u32, u32, u32*)`.
    unsafe {
        dev.launch_kernel(
            gen_perm_fn,
            LaunchDims::linear(perm_grid_x, 256),
            0,
            stream,
            &mut perm_args,
        )?;
    }

    let mut p_key2 = b_noise_seed_buf.ptr;
    let mut is_b2: u32 = 1;
    let mut p_perm2 = perm_b_buf.ptr;
    let mut num_rows = n;
    let mut k_val2 = k;
    let mut rank_val2 = rank;
    let mut p_out = noise_b_t_buf.ptr;
    let mut expand_args: [*mut c_void; 7] = [
        (&mut p_key2 as *mut u64).cast(),
        (&mut is_b2 as *mut u32).cast(),
        (&mut p_perm2 as *mut u64).cast(),
        (&mut num_rows as *mut u32).cast(),
        (&mut k_val2 as *mut u32).cast(),
        (&mut rank_val2 as *mut u32).cast(),
        (&mut p_out as *mut u64).cast(),
    ];
    // SAFETY: `expand_args` matches `prl_jobprep_expand_noise(const u32*, u32, const u32*, u32, u32, u32, int8_t*)`.
    unsafe {
        dev.launch_kernel(
            expand_fn,
            LaunchDims::linear(n, 256),
            0,
            stream,
            &mut expand_args,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fold_tree_on_gpu(
    dev: &dyn GpuDevice,
    fn_merkle: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    job_key: [u8; 32],
    zero_leaves_buf: DeviceBuf,
    scratch_a: DeviceBuf,
    scratch_b: DeviceBuf,
    leaves: &[[u8; 32]],
) -> Result<ZeroMatrixMerkleTree, JobPrepError> {
    if leaves.is_empty() {
        return Err(JobPrepError::InvalidGeometry("empty Merkle leaf slice".into()));
    }
    if leaves.len() == 1 {
        return ZeroMatrixMerkleTree::from_levels(job_key, vec![leaves.to_vec()])
            .map_err(JobPrepError::InvalidGeometry);
    }

    let mut levels: Vec<Vec<[u8; 32]>> = Vec::new();
    levels.push(leaves.to_vec());

    let mut cur_len = leaves.len();
    let mut in_buf = zero_leaves_buf;
    let mut out_buf = scratch_a;

    while cur_len > 2 {
        let next_len = cur_len.div_ceil(2);
        debug_assert_ne!(in_buf.ptr, out_buf.ptr);
        launch_merkle_level(
            dev,
            fn_merkle,
            stream,
            k_job_buf,
            in_buf,
            out_buf,
            cur_len as u64,
            false,
        )?;
        dev.stream_synchronize(stream)?;
        let mut raw = vec![0u8; next_len * 32];
        dev.memcpy_dtoh(&mut raw, out_buf)?;
        levels.push(bytes_slice_to_cvs(&raw));

        in_buf = out_buf;
        out_buf = if in_buf.ptr == scratch_a.ptr {
            scratch_b
        } else {
            scratch_a
        };
        cur_len = next_len;
    }

    if cur_len == 2 {
        debug_assert_ne!(in_buf.ptr, out_buf.ptr);
        launch_merkle_level(
            dev,
            fn_merkle,
            stream,
            k_job_buf,
            in_buf,
            out_buf,
            2,
            true,
        )?;
        dev.stream_synchronize(stream)?;
        let mut root_raw = [0u8; 32];
        dev.memcpy_dtoh(&mut root_raw, out_buf)?;
        levels.push(vec![root_raw]);
    }

    let expected = fold_merkle_tree(&job_key, leaves);
    if levels.last() != expected.last() {
        let first_div = levels
            .iter()
            .zip(expected.iter())
            .enumerate()
            .find_map(|(lvl, (g, e))| {
                if g != e {
                    let pos = g.iter().zip(e.iter()).position(|(a, b)| a != b);
                    Some((lvl, g.len(), e.len(), pos))
                } else {
                    None
                }
            });
        return Err(JobPrepError::MerkleParity(format!(
            "leaves={} div={first_div:?} GPU root {:?} != CPU {:?}",
            leaves.len(),
            levels.last().and_then(|l| l.first()).map(hex::encode),
            expected.last().and_then(|l| l.first()).map(hex::encode)
        )));
    }

    ZeroMatrixMerkleTree::from_levels(job_key, levels).map_err(JobPrepError::InvalidGeometry)
}

#[allow(clippy::too_many_arguments)]
fn launch_merkle_level(
    dev: &dyn GpuDevice,
    fn_merkle: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    in_buf: DeviceBuf,
    out_buf: DeviceBuf,
    in_count: u64,
    is_root: bool,
) -> Result<(), HalError> {
    let out_count = in_count.div_ceil(2);
    let grid_x = out_count.div_ceil(256).max(1) as u32;
    let mut p_k = k_job_buf.ptr;
    let mut p_in = in_buf.ptr;
    let mut p_out = out_buf.ptr;
    let mut count = in_count;
    let mut root_flag: u32 = u32::from(is_root);
    let mut args: [*mut c_void; 5] = [
        (&mut p_k as *mut u64).cast(),
        (&mut p_in as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut count as *mut u64).cast(),
        (&mut root_flag as *mut u32).cast(),
    ];
    // SAFETY: `args` matches `prl_jobprep_merkle_level(const u32*, const u32*, u32*, u64, u32)`.
    unsafe {
        dev.launch_kernel(fn_merkle, LaunchDims::linear(grid_x, 256), 0, stream, &mut args)
    }
}

fn bytes_slice_to_cvs(bytes: &[u8]) -> Vec<[u8; 32]> {
    bytes
        .chunks_exact(32)
        .map(|ch| ch.try_into().unwrap())
        .collect()
}

/// Converts a 32-byte digest into `[u32; 8]` little-endian words (matching kernel parameter layout).
#[inline]
pub fn digest_to_le_words(digest: &[u8; 32]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for (i, w) in out.iter_mut().enumerate() {
        *w = u32::from_le_bytes(digest[i * 4..i * 4 + 4].try_into().unwrap());
    }
    out
}

#[inline]
pub fn le_words_to_digest(words: &[u32; 8]) -> [u8; 32] {
    words_to_bytes_le(words)
}
