//! Tier-1 GPU Merkle commitment orchestrator (`jobprep`) on lo-pri `shadow_stream` (Doc 05 §2).
//!
//! Strictly enforces the Zero-Host-Fallback policy: if GPU `jobprep` fails to load or execute,
//! returns an error immediately so the caller retires the device cleanly instead of falling back
//! to CPU commitment hashing.

use std::ffi::c_void;

use thiserror::Error;
use tominer_core::protocol::{MerkleProof, PearlMiningParams};
use tominer_hal::{DeviceBuf, GpuDevice, HalError, LaunchDims, ModuleHandle, StreamHandle};

use crate::params::{
    a_leaf_count, b_leaf_count, u_b_leaf_count, v_b_leaf_count, validate_params,
    MERKLE_CHUNK_BYTES, ZERO_SEED_CHUNKS,
};
use crate::pow_ref::{derive_job_key, ZeroCvCache, DOMAIN_BYTE_U_B, DOMAIN_BYTE_V_B};

const JOBPREP_BLOCK_X: u32 = 256;

/// Errors returned by Tier-1 GPU `jobprep` commitment construction.
#[derive(Debug, Error)]
pub enum JobprepError {
    #[error("invalid Pearl geometry: {0}")]
    InvalidParams(String),

    #[error("GPU jobprep HAL failure (refusing host commitment fallback): {0}")]
    Hal(#[from] HalError),

    #[error("Merkle leaf index {leaf_idx} out of range (max {max_leaves})")]
    LeafIndexOutOfRange { leaf_idx: u64, max_leaves: u64 },
}

/// GPU-resident prepared job buffers, Merkle roots, and device Merkle levels for fast proof openings.
#[derive(Debug)]
pub struct PreparedGpuJob {
    pub params: PearlMiningParams,
    pub k_job: [u8; 32],
    pub zero_cv_cache: ZeroCvCache,
    pub root_a: [u8; 32],
    pub root_b: [u8; 32],
    pub k_job_buf: DeviceBuf,
    pub zero_cvs_buf: DeviceBuf,
    pub subtree_root_buf: DeviceBuf,
    pub a_buf: DeviceBuf,
    pub b_t_buf: DeviceBuf,
    pub root_a_buf: DeviceBuf,
    pub root_b_buf: DeviceBuf,
    pub a_tree_levels: Vec<(DeviceBuf, u64)>,
    pub b_tree_levels: Vec<(DeviceBuf, u64)>,
}

impl PreparedGpuJob {
    /// Frees all GPU allocations owned by this prepared job.
    pub fn free_all(self, dev: &dyn GpuDevice) {
        let _ = dev.free_device(self.k_job_buf);
        let _ = dev.free_device(self.zero_cvs_buf);
        let _ = dev.free_device(self.subtree_root_buf);
        let _ = dev.free_device(self.a_buf);
        let _ = dev.free_device(self.b_t_buf);
        for (buf, _) in self.a_tree_levels {
            let _ = dev.free_device(buf);
        }
        for (buf, _) in self.b_tree_levels {
            let _ = dev.free_device(buf);
        }
    }

    /// Opens a `MerkleProof` for matrix `A` leaf `leaf_idx` directly from GPU device buffers.
    pub fn open_a_merkle_proof(
        &self,
        dev: &dyn GpuDevice,
        leaf_idx: u64,
    ) -> Result<MerkleProof, JobprepError> {
        open_gpu_merkle_proof(
            dev,
            self.a_buf,
            &self.a_tree_levels,
            leaf_idx,
            &self.zero_cv_cache.leaf_cvs[0],
            self.root_a,
        )
    }

    /// Opens a `MerkleProof` for transposed matrix `B_T` leaf `leaf_idx` directly from GPU buffers.
    pub fn open_b_merkle_proof(
        &self,
        dev: &dyn GpuDevice,
        leaf_idx: u64,
    ) -> Result<MerkleProof, JobprepError> {
        open_gpu_merkle_proof(
            dev,
            self.b_t_buf,
            &self.b_tree_levels,
            leaf_idx,
            &self.zero_cv_cache.leaf_cvs[0],
            self.root_b,
        )
    }
}

/// Runs the 4-stage Tier-1 GPU `jobprep` pipeline on `shadow_stream` with strictly zero host fallback:
/// - J1: `prl_jobprep_zero_cv` (`8,192 B` zero-seed CV cache + 3-level subtree root)
/// - J2: `prl_jobprep_gen_a_leaves` + `prl_jobprep_merkle_level` -> `A` + `root_A`
/// - J3: `prl_jobprep_gen_uv` + `prl_jobprep_expand_b_and_leaves` + immediate free of `U_B`/`V_B`
/// - J4: `prl_jobprep_merkle_level` -> `B_T` + `root_B`
pub fn prepare_gpu_job(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    shadow_stream: StreamHandle,
    header_76b: &[u8; 76],
    params: PearlMiningParams,
) -> Result<PreparedGpuJob, JobprepError> {
    validate_params(&params).map_err(|e| JobprepError::InvalidParams(e.to_string()))?;

    let fn_zero_cv = dev.get_function(jobprep_mod, "prl_jobprep_zero_cv")?;
    let fn_gen_a = dev.get_function(jobprep_mod, "prl_jobprep_gen_a_leaves")?;
    let fn_gen_uv = dev.get_function(jobprep_mod, "prl_jobprep_gen_uv")?;
    let fn_expand_b = dev.get_function(jobprep_mod, "prl_jobprep_expand_b_and_leaves")?;
    let fn_merkle = dev.get_function(jobprep_mod, "prl_jobprep_merkle_level")?;

    let k_job = derive_job_key(header_76b);
    let a_leaves = a_leaf_count(&params);
    let b_leaves = b_leaf_count(&params);
    let u_leaves = u_b_leaf_count(&params);
    let v_leaves = v_b_leaf_count(&params);

    let k_job_buf = dev.alloc_device(32, 256)?;
    let zero_cvs_buf = dev.alloc_device(ZERO_SEED_CHUNKS * 32, 256)?;
    let subtree_root_buf = dev.alloc_device(32, 256)?;
    let a_buf = dev.alloc_device((a_leaves as usize) * MERKLE_CHUNK_BYTES, 256)?;
    let a_leaf_cvs_buf = dev.alloc_device((a_leaves as usize) * 32, 256)?;
    let b_t_buf = dev.alloc_device((b_leaves as usize) * MERKLE_CHUNK_BYTES, 256)?;
    let b_leaf_cvs_buf = dev.alloc_device((b_leaves as usize) * 32, 256)?;

    // Upload K_job (32 bytes = 8 LE u32 words)
    dev.memcpy_htod_async(k_job_buf, &k_job, shadow_stream)?;

    // Stage J1: zero_cv cache + 3-level subtree root
    {
        let mut p_k = k_job_buf.ptr;
        let mut p_zero = zero_cvs_buf.ptr;
        let mut p_sub = subtree_root_buf.ptr;
        let mut args: [*mut c_void; 3] = [
            (&mut p_k as *mut u64).cast(),
            (&mut p_zero as *mut u64).cast(),
            (&mut p_sub as *mut u64).cast(),
        ];
        // SAFETY: `args` matches `prl_jobprep_zero_cv(const uint32_t*, uint32_t*, uint32_t*)`
        // and all device buffers are allocated and live for the duration of the kernel launch.
        unsafe {
            dev.launch_kernel(fn_zero_cv, LaunchDims::linear(1, 64), 0, shadow_stream, &mut args)?;
        }
    }

    // Stage J2: generate A leaves + leaf CVs
    {
        let mut p_k = k_job_buf.ptr;
        let mut p_a = a_buf.ptr;
        let mut p_cvs = a_leaf_cvs_buf.ptr;
        let mut total = a_leaves;
        let mut args: [*mut c_void; 4] = [
            (&mut p_k as *mut u64).cast(),
            (&mut p_a as *mut u64).cast(),
            (&mut p_cvs as *mut u64).cast(),
            (&mut total as *mut u64).cast(),
        ];
        let grid_x = a_leaves.div_ceil(JOBPREP_BLOCK_X as u64) as u32;
        // SAFETY: `args` matches `prl_jobprep_gen_a_leaves(const uint32_t*, int8_t*, uint32_t*, uint64_t)`.
        unsafe {
            dev.launch_kernel(
                fn_gen_a,
                LaunchDims::linear(grid_x.max(1), JOBPREP_BLOCK_X),
                0,
                shadow_stream,
                &mut args,
            )?;
        }
    }

    // Stage J3: generate temporary U_B and V_B, expand B_T + leaf CVs, then free U_B/V_B immediately
    let u_buf = dev.alloc_device((u_leaves as usize) * MERKLE_CHUNK_BYTES, 256)?;
    let v_buf = dev.alloc_device((v_leaves as usize) * MERKLE_CHUNK_BYTES, 256)?;

    let uv_res = (|| -> Result<(), HalError> {
        {
            let mut p_k = k_job_buf.ptr;
            let mut dom = DOMAIN_BYTE_U_B as u32;
            let mut p_u = u_buf.ptr;
            let mut total = u_leaves;
            let mut args: [*mut c_void; 4] = [
                (&mut p_k as *mut u64).cast(),
                (&mut dom as *mut u32).cast(),
                (&mut p_u as *mut u64).cast(),
                (&mut total as *mut u64).cast(),
            ];
            let grid_x = u_leaves.div_ceil(JOBPREP_BLOCK_X as u64) as u32;
            // SAFETY: `args` matches `prl_jobprep_gen_uv(const uint32_t*, uint32_t, int8_t*, uint64_t)`.
            unsafe {
                dev.launch_kernel(
                    fn_gen_uv,
                    LaunchDims::linear(grid_x.max(1), JOBPREP_BLOCK_X),
                    0,
                    shadow_stream,
                    &mut args,
                )?;
            }
        }
        {
            let mut p_k = k_job_buf.ptr;
            let mut dom = DOMAIN_BYTE_V_B as u32;
            let mut p_v = v_buf.ptr;
            let mut total = v_leaves;
            let mut args: [*mut c_void; 4] = [
                (&mut p_k as *mut u64).cast(),
                (&mut dom as *mut u32).cast(),
                (&mut p_v as *mut u64).cast(),
                (&mut total as *mut u64).cast(),
            ];
            let grid_x = v_leaves.div_ceil(JOBPREP_BLOCK_X as u64) as u32;
            // SAFETY: `args` matches `prl_jobprep_gen_uv(const uint32_t*, uint32_t, int8_t*, uint64_t)`.
            unsafe {
                dev.launch_kernel(
                    fn_gen_uv,
                    LaunchDims::linear(grid_x.max(1), JOBPREP_BLOCK_X),
                    0,
                    shadow_stream,
                    &mut args,
                )?;
            }
        }
        {
            let mut p_k = k_job_buf.ptr;
            let mut p_u = u_buf.ptr;
            let mut p_v = v_buf.ptr;
            let mut p_bt = b_t_buf.ptr;
            let mut p_cvs = b_leaf_cvs_buf.ptr;
            let mut k_val = params.k;
            let mut n_val = params.n;
            let mut args: [*mut c_void; 7] = [
                (&mut p_k as *mut u64).cast(),
                (&mut p_u as *mut u64).cast(),
                (&mut p_v as *mut u64).cast(),
                (&mut p_bt as *mut u64).cast(),
                (&mut p_cvs as *mut u64).cast(),
                (&mut k_val as *mut u32).cast(),
                (&mut n_val as *mut u32).cast(),
            ];
            let grid_x = b_leaves.div_ceil(JOBPREP_BLOCK_X as u64) as u32;
            // SAFETY: `args` matches `prl_jobprep_expand_b_and_leaves(const uint32_t*, const int8_t*, const int8_t*, int8_t*, uint32_t*, uint32_t, uint32_t)`.
            unsafe {
                dev.launch_kernel(
                    fn_expand_b,
                    LaunchDims::linear(grid_x.max(1), JOBPREP_BLOCK_X),
                    0,
                    shadow_stream,
                    &mut args,
                )?;
            }
        }
        // Synchronize before freeing temporary U_B / V_B (`free_raw_b`)
        dev.stream_synchronize(shadow_stream)?;
        Ok(())
    })();

    let _ = dev.free_device(u_buf);
    let _ = dev.free_device(v_buf);
    uv_res?;

    // Stage J4: Fold Merkle trees for A and B_T on GPU
    let a_tree_levels = fold_gpu_merkle_tree(
        dev,
        fn_merkle,
        shadow_stream,
        k_job_buf,
        zero_cvs_buf,
        a_leaf_cvs_buf,
        a_leaves,
    )?;
    let b_tree_levels = fold_gpu_merkle_tree(
        dev,
        fn_merkle,
        shadow_stream,
        k_job_buf,
        zero_cvs_buf,
        b_leaf_cvs_buf,
        b_leaves,
    )?;

    dev.stream_synchronize(shadow_stream)?;

    let root_a_buf = a_tree_levels.last().expect("non-empty A tree").0;
    let root_b_buf = b_tree_levels.last().expect("non-empty B tree").0;

    let mut zero_cvs_raw = [0u8; ZERO_SEED_CHUNKS * 32];
    let mut subtree_root = [0u8; 32];
    let mut root_a = [0u8; 32];
    let mut root_b = [0u8; 32];

    dev.memcpy_dtoh(&mut zero_cvs_raw, zero_cvs_buf)?;
    dev.memcpy_dtoh(&mut subtree_root, subtree_root_buf)?;
    dev.memcpy_dtoh(&mut root_a, root_a_buf)?;
    dev.memcpy_dtoh(&mut root_b, root_b_buf)?;

    let mut leaf_cvs = [[0u8; 32]; ZERO_SEED_CHUNKS];
    for (i, slot) in leaf_cvs.iter_mut().enumerate() {
        slot.copy_from_slice(&zero_cvs_raw[i * 32..(i + 1) * 32]);
    }

    Ok(PreparedGpuJob {
        params,
        k_job,
        zero_cv_cache: ZeroCvCache {
            leaf_cvs,
            subtree_root,
        },
        root_a,
        root_b,
        k_job_buf,
        zero_cvs_buf,
        subtree_root_buf,
        a_buf,
        b_t_buf,
        root_a_buf,
        root_b_buf,
        a_tree_levels,
        b_tree_levels,
    })
}

fn fold_gpu_merkle_tree(
    dev: &dyn GpuDevice,
    fn_merkle: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    zero_cv_buf: DeviceBuf,
    leaf_cvs_buf: DeviceBuf,
    leaf_count: u64,
) -> Result<Vec<(DeviceBuf, u64)>, HalError> {
    let mut levels = Vec::new();
    levels.push((leaf_cvs_buf, leaf_count));

    let mut cur_buf = leaf_cvs_buf;
    let mut cur_count = leaf_count;

    loop {
        let next_count = cur_count.div_ceil(2);
        let is_root: u32 = if next_count == 1 { 1 } else { 0 };
        let next_buf = dev.alloc_device((next_count as usize) * 32, 256)?;

        let mut p_k = k_job_buf.ptr;
        let mut p_in = cur_buf.ptr;
        let mut p_out = next_buf.ptr;
        let mut in_cnt = cur_count;
        let mut p_zero = zero_cv_buf.ptr;
        let mut root_flag = is_root;
        let mut args: [*mut c_void; 6] = [
            (&mut p_k as *mut u64).cast(),
            (&mut p_in as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut in_cnt as *mut u64).cast(),
            (&mut p_zero as *mut u64).cast(),
            (&mut root_flag as *mut u32).cast(),
        ];
        let grid_x = next_count.div_ceil(JOBPREP_BLOCK_X as u64) as u32;
        // SAFETY: `args` matches `prl_jobprep_merkle_level(const uint32_t*, const uint32_t*, uint32_t*, uint64_t, const uint32_t*, uint32_t)`.
        unsafe {
            dev.launch_kernel(
                fn_merkle,
                LaunchDims::linear(grid_x.max(1), JOBPREP_BLOCK_X),
                0,
                stream,
                &mut args,
            )?;
        }

        levels.push((next_buf, next_count));
        cur_buf = next_buf;
        cur_count = next_count;
        if is_root != 0 {
            break;
        }
    }

    Ok(levels)
}

fn open_gpu_merkle_proof(
    dev: &dyn GpuDevice,
    matrix_buf: DeviceBuf,
    levels: &[(DeviceBuf, u64)],
    leaf_idx: u64,
    zero_cv: &[u8; 32],
    root_hash: [u8; 32],
) -> Result<MerkleProof, JobprepError> {
    let max_leaves = levels.first().map(|&(_, c)| c).unwrap_or(0);
    if leaf_idx >= max_leaves {
        return Err(JobprepError::LeafIndexOutOfRange {
            leaf_idx,
            max_leaves,
        });
    }

    let mut leaf_data = vec![0u8; MERKLE_CHUNK_BYTES];
    let leaf_offset = leaf_idx * (MERKLE_CHUNK_BYTES as u64);
    let leaf_slice_buf = DeviceBuf {
        ptr: matrix_buf.ptr + leaf_offset,
        bytes: MERKLE_CHUNK_BYTES,
    };
    dev.memcpy_dtoh(&mut leaf_data, leaf_slice_buf)?;

    let depth = levels.len().saturating_sub(1);
    let mut sibling_hashes = Vec::with_capacity(depth);
    let mut idx = leaf_idx;

    for &(lvl_buf, lvl_count) in levels.iter().take(depth) {
        let sib_idx = idx ^ 1;
        let sib = if sib_idx < lvl_count {
            let mut node = [0u8; 32];
            let node_buf = DeviceBuf {
                ptr: lvl_buf.ptr + sib_idx * 32,
                bytes: 32,
            };
            dev.memcpy_dtoh(&mut node, node_buf)?;
            node
        } else {
            *zero_cv
        };
        sibling_hashes.push(sib);
        idx >>= 1;
    }

    Ok(MerkleProof {
        leaf_index: leaf_idx,
        leaf_data,
        sibling_hashes,
        tree_depth: depth as u8,
        root_hash,
    })
}
