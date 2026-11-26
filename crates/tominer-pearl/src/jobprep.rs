//! Tier-1 GPU PearlHash Jobprep, Merkle Commitment & Low-Rank Noise Expansion (`tominer-pearl`).
//!
//! Offloads `8,192 B` zero-CV precomputation, `A`/`B_T` zero-matrix Merkle leaf CVs and binary
//! tree folding (with exact `pearl-blake3` odd-node promotion), once-per-job `B_tensor` expansion,
//! and per-nonce `A_tensor` low-rank noise expansion directly to GPU global memory.

use std::ffi::c_void;

use thiserror::Error;
use tominer_core::protocol::{
    PearlMiningParams, PeriodicPatternSpec, PlainProof, SeedDerivation, MIN_PEARL_RANK,
};
use tominer_hal::{DeviceBuf, GpuDevice, HalError, LaunchDims, ModuleHandle, StreamHandle};

use crate::params::{a_leaf_count, b_leaf_count, nonce_leaf_index, validate_params, ZERO_SEED_CHUNKS};

pub(crate) fn is_mock_device(dev: &dyn GpuDevice) -> bool {
    dev.identity().name.starts_with("Mock ")
}
use crate::pow_ref::{
    blake3_keyed_chunk_cv, build_dense_const_plain_proof_with_config, compute_commitment_hash,
    compute_const_cv_cache, compute_header_hash, derive_job_key, encode_nonce_leaf,
    fold_merkle_tree, words_to_bytes_le, MiningConfiguration, NonceSpineCache, PeriodicPattern,
    VerifyError, ZeroCvCache, ZeroMatrixMerkleTree,
};

/// Maximum node count at `cut_level` downloaded to the host in compact live-mining mode (`<= 64 KiB`
/// per top level, cutting per-job host RAM from `~530 MiB` to `< 300 KiB` with `<= 2 ms` lazy open).
const SPARSE_TOP_LEVEL_CUT: usize = 2_048;

/// Dynamic shared memory requirement for the `128x384` `1x8`-warp compact128 GEMM CTA
/// (`101,376 B` = exact `99 KiB`: `98,304 B` 2x barrier-fused payload + `3,072 B` upward
/// 4 KiB-alignment slack for Blackwell `sm_120`, where `dyn_smem` starts at `0x0400`).
pub const COMPACT128_CTA_SMEM_BYTES: usize = 101_376;

/// Dynamic shared memory requirement for the Turing (`sm_75`) `128x256` `1x8`-warp compact128 CTA
/// (`61,440 B` = `60 KiB`: `57,472 B` planar `U_B` + `U_A` + ping-pong `A_stage` + alignment slack,
/// well within Turing's `64 KiB` opt-in limit).
pub const COMPACT128_SM75_CTA_SMEM_BYTES: usize = 61_440;

/// Options controlling [`prepare_gpu_job_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobPrepOptions {
    /// Block/job consensus `cert_version` (`<= 3`).
    pub cert_version: u32,
    /// When `true` (Tier-1 startup self-test ONLY), downloads all leaf CVs and cross-checks GPU
    /// Merkle folding against CPU `fold_merkle_tree`. Disabled during live mining (`false`).
    pub verify_merkle_parity: bool,
    /// Optional explicit row pattern override (e.g. strided 16-row `PeriodicPatternSpec`).
    pub rows_pattern_spec: Option<PeriodicPatternSpec>,
    /// Optional explicit col pattern override (e.g. strided 12-col `PeriodicPatternSpec`).
    pub cols_pattern_spec: Option<PeriodicPatternSpec>,
    /// Use `P0-1` rank-128 compact basis buffer sizing (`U_A`, `U_B`) instead of dense `N * K`.
    pub compact128: bool,
    /// Use rank-128 basis-only allocation (`U_A`, `U_B`, skipping dense `noise_b_t` expansion)
    /// for backends such as AMD RDNA2 basis-gather (`prl_gemm_rdna2_dot4_basis_slice` /
    /// `prl_gemm_rdna2_dot4_basis_strided_8x16`) without requiring strided `16x12` `compact128`
    /// geometry.
    pub basis_only: bool,
    /// Use constant `base_fill = +63` (`0x3F`) matrix base fill (enables SWAR unsigned `[0..63]`
    /// difference packing on RDNA2 strided `8x16` as well as CUDA `compact128`).
    pub use_base_fill_63: bool,
}

impl Default for JobPrepOptions {
    fn default() -> Self {
        Self {
            cert_version: 3,
            verify_merkle_parity: false,
            rows_pattern_spec: None,
            cols_pattern_spec: None,
            compact128: false,
            basis_only: false,
            use_base_fill_63: false,
        }
    }
}

/// Device buffer sizing breakdown for the `P0-1` rank-128 basis-resident pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Compact128BufferLayout {
    pub batch_nonces: u32,
    pub search_m: u32,
    pub n: u32,
    pub k: u32,
    pub u_a_bytes: usize,
    pub u_b_bytes: usize,
    pub pairs_a_bytes: usize,
    pub pairs_b_bytes: usize,
    pub schedule_b_bytes: usize,
    pub schedule_joint_bytes: usize,
    /// Factored `W_0 = lo8(U_A * G^s)` bytes (`batch * search_m * k`, exact `ldmatrix` swizzled layout).
    pub w0_bytes: usize,
    /// Sparse carry `c = (U_A * G^s - W_0) >> 8` list bytes (`batch * (search_m/128) * (k/128) * 8 * 64 * 4`).
    pub ov_bytes: usize,
}

impl Compact128BufferLayout {
    /// Computes checked `P0-1` buffer sizes for `(params, batch_nonces)`.
    pub fn compute(params: &PearlMiningParams, batch_nonces: u32) -> Result<Self, JobPrepError> {
        validate_params(params).map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
        if params.rank != MIN_PEARL_RANK {
            return Err(JobPrepError::InvalidGeometry(format!(
                "compact128 requires rank={}, got {}",
                MIN_PEARL_RANK, params.rank
            )));
        }
        if batch_nonces == 0 {
            return Err(JobPrepError::InvalidGeometry(
                "compact128 batch_nonces must be >= 1".into(),
            ));
        }
        let search_m = params.search_m();
        let rank = params.rank as usize;
        let batch = batch_nonces as usize;
        let k = params.k as usize;
        let n = params.n as usize;

        let u_a_bytes = batch
            .checked_mul(search_m as usize)
            .and_then(|v| v.checked_mul(rank))
            .ok_or_else(|| JobPrepError::InvalidGeometry("compact128 u_a overflow".into()))?;
        let u_b_bytes = n
            .checked_mul(rank)
            .ok_or_else(|| JobPrepError::InvalidGeometry("compact128 u_b overflow".into()))?;
        let pairs_b_bytes = k
            .checked_mul(2)
            .ok_or_else(|| JobPrepError::InvalidGeometry("compact128 pairs_b overflow".into()))?;
        let pairs_a_bytes = batch
            .checked_mul(pairs_b_bytes)
            .ok_or_else(|| JobPrepError::InvalidGeometry("compact128 pairs_a overflow".into()))?;
        let schedule_b_bytes = k
            .checked_add(256)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| JobPrepError::InvalidGeometry("compact128 sched_b overflow".into()))?;
        let schedule_joint_bytes = batch
            .checked_mul(schedule_b_bytes)
            .ok_or_else(|| {
                JobPrepError::InvalidGeometry("compact128 sched_joint overflow".into())
            })?;
        let w0_bytes = 64usize;
        let ov_bytes = 64usize;

        Ok(Self {
            batch_nonces,
            search_m,
            n: params.n,
            k: params.k,
            u_a_bytes,
            u_b_bytes,
            pairs_a_bytes,
            pairs_b_bytes,
            schedule_b_bytes,
            schedule_joint_bytes,
            w0_bytes,
            ov_bytes,
        })
    }

    /// Total global device memory (bytes) required across all `compact128` basis & factored buffers.
    pub const fn total_device_bytes(&self) -> usize {
        self.u_a_bytes
            .saturating_add(self.u_b_bytes)
            .saturating_add(self.pairs_a_bytes)
            .saturating_add(self.pairs_b_bytes)
            .saturating_add(self.schedule_b_bytes)
            .saturating_add(self.schedule_joint_bytes)
            .saturating_add(self.w0_bytes)
            .saturating_add(self.ov_bytes)
    }

    /// Returns CTA dynamic shared memory required (`101,376 B` = exact `99 KiB`, including `sm_120` alignment slack).
    pub const fn smem_bytes_per_cta() -> usize {
        COMPACT128_CTA_SMEM_BYTES
    }
}

/// Validates that `(config, params)` satisfies all `P0-1`/`P0-2` compact128 CTA invariants:
/// - `sm_80+` `128x384`: `search_m % 128 == 0`, `n % 384 == 0`, `k % 128 == 0`, `rank == 128`, strided `16x12`.
/// - `sm_75` `128x256`: `search_m % 128 == 0`, `n % 256 == 0`, `k % 128 == 0`, `rank == 128`, strided `16x8`.
pub fn validate_compact128_geometry(
    config: &MiningConfiguration,
    params: &PearlMiningParams,
) -> Result<(), JobPrepError> {
    validate_params(params).map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
    if params.rank != MIN_PEARL_RANK || (config.rank as u32) != MIN_PEARL_RANK {
        return Err(JobPrepError::InvalidGeometry(format!(
            "compact128 requires rank == {} (got {}/{})",
            MIN_PEARL_RANK, params.rank, config.rank
        )));
    }
    if params.search_m() < 128 || params.search_m() % 128 != 0 {
        return Err(JobPrepError::InvalidGeometry(format!(
            "compact128 requires search_m={} >= 128 and divisible by 128",
            params.search_m()
        )));
    }
    if params.k < 2048 || params.k % 128 != 0 {
        return Err(JobPrepError::InvalidGeometry(format!(
            "compact128 requires k={} >= 2048 and divisible by 128",
            params.k
        )));
    }
    let is_16x12 = config.rows_pattern == PeriodicPattern::strided_16_rows()
        && config.cols_pattern == PeriodicPattern::strided_12_cols();
    let is_turing_16x8 = config.rows_pattern == PeriodicPattern::strided_16_rows()
        && config.cols_pattern == PeriodicPattern::strided_turing_8_cols();
    if is_16x12 {
        if params.n < 384 || params.n % 384 != 0 {
            return Err(JobPrepError::InvalidGeometry(format!(
                "compact128 (16x12) requires n={} >= 384 and divisible by 384",
                params.n
            )));
        }
    } else if is_turing_16x8 {
        if params.n < 256 || params.n % 256 != 0 {
            return Err(JobPrepError::InvalidGeometry(format!(
                "compact128 (Turing 16x8) requires n={} >= 256 and divisible by 256",
                params.n
            )));
        }
    } else {
        return Err(JobPrepError::InvalidGeometry(
            "compact128 requires canonical strided 16x12 or Turing 16x8 PeriodicPatterns".into(),
        ));
    }
    Ok(())
}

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
    pub config: MiningConfiguration,
    pub a_tree: ZeroMatrixMerkleTree,
    pub b_tree: ZeroMatrixMerkleTree,
    pub root_a: [u8; 32],
    pub root_b: [u8; 32],
    pub b_noise_seed: [u8; 32],
    pub zero_cv_cache: ZeroCvCache,
    pub nonce_leaf_idx: usize,
    pub cert_version: u32,
    pub compact128: bool,
    pub basis_only: bool,
    /// Constant base matrix fill entry (`0i8` for standard dense/HIP/Turing lanes, `63i8` (`0x3F`)
    /// when `compact128` is enabled).
    pub base_fill: i8,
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
    /// Returns the active 52-byte consensus [`MiningConfiguration`] (including strided patterns).
    pub const fn mining_config(&self) -> &MiningConfiguration {
        &self.config
    }

    /// Returns the constant fill byte (`0i8` for dense/HIP/Turing lanes, `63i8` for `compact128`).
    pub const fn base_fill(&self) -> i8 {
        self.base_fill
    }

    /// Expands `B_tensor` once for `cert_version` if it changed since initial job prep.
    pub fn ensure_cert_version_on_stream(
        &mut self,
        dev: &dyn GpuDevice,
        jobprep_mod: ModuleHandle,
        stream: StreamHandle,
        cert_version: u32,
    ) -> Result<(), JobPrepError> {
        let derivation = SeedDerivation::try_from_cert_version(cert_version)
            .map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
        if cert_version == self.cert_version {
            return Ok(());
        }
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
        if !is_mock_device(dev) && !self.compact128 && !self.basis_only {
            if self.b_noise_seed_buf.ptr == 0
                || self.perm_b_buf.ptr == 0
                || self.noise_b_t_buf.ptr == 0
            {
                return Err(JobPrepError::InvalidGeometry(
                    "dense B noise buffers were already released".into(),
                ));
            }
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

    /// Computes the per-nonce salted commitment `a_noise_seed` for `nonce` in `< 1 us` via
    /// `NonceSpineCache` without mutating any GPU buffers.
    pub fn compute_nonce_seed(
        &self,
        nonce: u64,
        cert_version: u32,
    ) -> Result<[u8; 32], JobPrepError> {
        let nonce_chunk = encode_nonce_leaf(nonce);
        let nonce_cv =
            blake3_keyed_chunk_cv(&self.job_key, &nonce_chunk, self.nonce_leaf_idx as u64);
        let hash_a = self
            .a_tree
            .root_with_patched_leaf(self.nonce_leaf_idx, nonce_cv);
        let derivation = SeedDerivation::try_from_cert_version(cert_version)
            .map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
        let (_b_seed, a_noise_seed) = compute_commitment_hash(
            &self.job_key,
            &hash_a,
            &self.root_b,
            self.params.m,
            self.params.n,
            derivation,
        );
        Ok(a_noise_seed)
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
        let a_noise_seed = self.compute_nonce_seed(nonce, cert_version)?;

        if !is_mock_device(dev) && !self.compact128 && !self.basis_only {
            if self.a_noise_seed_buf.ptr == 0
                || self.perm_a_buf.ptr == 0
                || self.noise_a_buf.ptr == 0
            {
                return Err(JobPrepError::InvalidGeometry(
                    "dense A noise buffers were already released".into(),
                ));
            }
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
    /// precomputed constant-matrix Merkle trees (`base_fill`) with the `nonce` leaf patched into `A`.
    pub fn open_plain_proof(
        &self,
        nonce: u64,
        tile_row: u32,
        tile_col: u32,
    ) -> Result<PlainProof, VerifyError> {
        build_dense_const_plain_proof_with_config(
            &self.config,
            self.params.m,
            self.params.n,
            &self.a_tree,
            &self.b_tree,
            self.nonce_leaf_idx,
            nonce,
            tile_row,
            tile_col,
            self.base_fill,
        )
    }

    /// Releases `noise_b_t_buf` early (e.g. after packing B into a backend-specific layout on
    /// RDNA3/4) to reclaim dense `N * K` VRAM while preserving all Merkle trees and metadata.
    pub fn release_noise_b_t(&mut self, dev: &dyn GpuDevice) {
        if self.noise_b_t_buf.ptr != 0 {
            let _ = dev.free_device(self.noise_b_t_buf);
            self.noise_b_t_buf = DeviceBuf { ptr: 0, bytes: 0 };
        }
    }

    /// Releases `noise_a_buf` early when a backend owns dedicated packed per-slot A buffers.
    pub fn release_noise_a(&mut self, dev: &dyn GpuDevice) {
        if self.noise_a_buf.ptr != 0 {
            let _ = dev.free_device(self.noise_a_buf);
            self.noise_a_buf = DeviceBuf { ptr: 0, bytes: 0 };
        }
    }

    /// Releases per-nonce dense A scratch buffers (`noise_a_buf`, `perm_a_buf`, `a_noise_seed_buf`)
    /// when a ping-pong backend owns dedicated 2-slot A buffers and only retains `noise_b_t_buf`.
    pub fn release_per_nonce_scratch(&mut self, dev: &dyn GpuDevice) {
        self.release_noise_a(dev);
        if self.perm_a_buf.ptr != 0 {
            let _ = dev.free_device(self.perm_a_buf);
            self.perm_a_buf = DeviceBuf { ptr: 0, bytes: 0 };
        }
        if self.a_noise_seed_buf.ptr != 0 {
            let _ = dev.free_device(self.a_noise_seed_buf);
            self.a_noise_seed_buf = DeviceBuf { ptr: 0, bytes: 0 };
        }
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
        for buf in [
            self.noise_a_buf,
            self.noise_b_t_buf,
            self.a_noise_seed_buf,
            self.k_job_buf,
            self.perm_a_buf,
            self.perm_b_buf,
            self.b_noise_seed_buf,
        ] {
            if buf.ptr != 0 {
                let _ = dev.free_device(buf);
            }
        }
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

/// Same as [`prepare_gpu_job`], parameterized by explicit `cert_version` (`<= 3`, salted vs legacy)
/// with live-mining fast Merkle spine extraction (`verify_merkle_parity = false`).
pub fn prepare_gpu_job_with_version(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    header_76b: &[u8; 76],
    params: PearlMiningParams,
    cert_version: u32,
) -> Result<PreparedGpuJob, JobPrepError> {
    prepare_gpu_job_with_options(
        dev,
        jobprep_mod,
        stream,
        header_76b,
        params,
        JobPrepOptions {
            cert_version,
            ..Default::default()
        },
    )
}

/// Full job preparation entry point supporting [`JobPrepOptions`]:
/// - Enforces consensus `cert_version <= 3` and `rank >= 128` guards.
/// - When `opts.verify_merkle_parity` is `false` (live mining), avoids downloading all
///   `64–267 MiB` of matrix leaves and running full CPU `fold_merkle_tree`, instead caching only
///   the O(log N) (`<= 768 B`) [`NonceSpineCache`] and compact top levels (`<= 2048` nodes).
/// - When `opts.compact128` is `true`, validates `128x384` strided geometry and allocates `U_A`/`U_B`
///   compact buffers instead of dense `N * K` VRAM.
pub fn prepare_gpu_job_with_options(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    header_76b: &[u8; 76],
    params: PearlMiningParams,
    opts: JobPrepOptions,
) -> Result<PreparedGpuJob, JobPrepError> {
    let derivation = SeedDerivation::try_from_cert_version(opts.cert_version)
        .map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
    validate_params(&params).map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
    if params.rank < MIN_PEARL_RANK {
        return Err(JobPrepError::InvalidGeometry(format!(
            "rank={} violates consensus minimum >= {}",
            params.rank, MIN_PEARL_RANK
        )));
    }
    let config = MiningConfiguration::from_params_with_patterns(
        &params,
        opts.rows_pattern_spec.as_ref(),
        opts.cols_pattern_spec.as_ref(),
    )
    .map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
    if opts.compact128 {
        validate_compact128_geometry(&config, &params)?;
    }

    let base_fill: i8 = if opts.compact128 || opts.use_base_fill_63 {
        63
    } else {
        0
    };
    let header_hash = compute_header_hash(header_76b);
    let job_key = derive_job_key(header_76b, &config);
    let zero_cv_cache = compute_const_cv_cache(&job_key, base_fill);

    let a_leaves = a_leaf_count(&params) as usize;
    let b_leaves = b_leaf_count(&params) as usize;
    let a_total_bytes = (params.m as usize)
        .checked_mul(params.k as usize)
        .ok_or_else(|| JobPrepError::InvalidGeometry("a_total_bytes overflow".into()))?;
    let b_total_bytes = (params.n as usize)
        .checked_mul(params.k as usize)
        .ok_or_else(|| JobPrepError::InvalidGeometry("b_total_bytes overflow".into()))?;
    let nonce_leaf_idx = nonce_leaf_index(&params) as usize;
    let search_m = params.search_m() as usize;

    let skip_dense_bufs = opts.compact128 || opts.basis_only;

    struct DeviceBufGuard<'a> {
        dev: &'a dyn GpuDevice,
        buf: Option<DeviceBuf>,
    }

    impl<'a> DeviceBufGuard<'a> {
        fn alloc(dev: &'a dyn GpuDevice, bytes: usize, align: usize) -> Result<Self, JobPrepError> {
            Ok(Self {
                dev,
                buf: Some(dev.alloc_device(bytes, align)?),
            })
        }

        fn empty(dev: &'a dyn GpuDevice) -> Self {
            Self {
                dev,
                buf: Some(DeviceBuf { ptr: 0, bytes: 0 }),
            }
        }

        fn buf(&self) -> DeviceBuf {
            self.buf.expect("DeviceBufGuard buffer still owned")
        }

        fn into_inner(mut self) -> DeviceBuf {
            self.buf.take().expect("DeviceBufGuard buffer still owned")
        }
    }

    impl Drop for DeviceBufGuard<'_> {
        fn drop(&mut self) {
            if let Some(buf) = self.buf.take() {
                if buf.ptr != 0 {
                    let _ = self.dev.free_device(buf);
                }
            }
        }
    }

    let (
        k_job_guard,
        a_noise_seed_guard,
        b_noise_seed_guard,
        perm_a_guard,
        perm_b_guard,
        noise_a_guard,
        noise_b_t_guard,
    ) = if skip_dense_bufs {
        // Basis-resident / packed backends (`Compact128JobState`, `Rdna2BasisJobState`,
        // `HipWmmaPackedJobState`) own all device basis/packed buffers themselves and never
        // touch `PreparedGpuJob`'s dense buffers; skip allocating ~33 MiB of dead duplicate VRAM.
        (
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
        )
    } else {
        let noise_a_bytes = search_m
            .checked_mul(params.k as usize)
            .ok_or_else(|| JobPrepError::InvalidGeometry("noise_a size overflow".into()))?;
        let noise_b_bytes = (params.n as usize)
            .checked_mul(params.k as usize)
            .ok_or_else(|| JobPrepError::InvalidGeometry("noise_b size overflow".into()))?;
        let perm_bytes = (params.k as usize)
            .checked_mul(8)
            .ok_or_else(|| JobPrepError::InvalidGeometry("perm buffer size overflow".into()))?;
        (
            DeviceBufGuard::alloc(dev, 32, 64)?,
            DeviceBufGuard::alloc(dev, 32, 64)?,
            DeviceBufGuard::alloc(dev, 32, 64)?,
            DeviceBufGuard::alloc(dev, perm_bytes.max(64), 64)?,
            DeviceBufGuard::alloc(dev, perm_bytes.max(64), 64)?,
            DeviceBufGuard::alloc(dev, noise_a_bytes.max(64), 256)?,
            DeviceBufGuard::alloc(dev, noise_b_bytes.max(64), 256)?,
        )
    };

    let k_job_buf = k_job_guard.buf();
    let b_noise_seed_buf = b_noise_seed_guard.buf();
    let perm_b_buf = perm_b_guard.buf();
    let noise_b_t_buf = noise_b_t_guard.buf();

    let build_cpu_const_trees = || -> Result<(ZeroMatrixMerkleTree, ZeroMatrixMerkleTree), JobPrepError> {
        if opts.verify_merkle_parity {
            let full_a = ZeroMatrixMerkleTree::build_const_tree(
                job_key,
                a_leaves,
                base_fill,
                a_total_bytes,
            );
            let full_b = ZeroMatrixMerkleTree::build_const_tree(
                job_key,
                b_leaves,
                base_fill,
                b_total_bytes,
            );
            Ok((full_a, full_b))
        } else {
            let sparse_a = ZeroMatrixMerkleTree::build_const_tree_compact(
                job_key,
                a_leaves,
                base_fill,
                a_total_bytes,
                SPARSE_TOP_LEVEL_CUT,
                Some(nonce_leaf_idx),
            )
            .map_err(JobPrepError::InvalidGeometry)?;
            let sparse_b = ZeroMatrixMerkleTree::build_const_tree_compact(
                job_key,
                b_leaves,
                base_fill,
                b_total_bytes,
                SPARSE_TOP_LEVEL_CUT,
                None,
            )
            .map_err(JobPrepError::InvalidGeometry)?;
            Ok((sparse_a, sparse_b))
        }
    };

    let init_res = (|| -> Result<(ZeroMatrixMerkleTree, ZeroMatrixMerkleTree, [u8; 32]), JobPrepError> {
        if is_mock_device(dev) {
            let (a_tree, b_tree) = build_cpu_const_trees()?;
            let root_b = b_tree.root();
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

        // When `base_fill != 0` (`compact128`), use GPU `prl_jobprep_const_leaf_cvs` if exported
        // by `jobprep_mod`; otherwise fall back cleanly to CPU `build_const_tree_compact` (e.g.
        // HIP bundles that only ship `prl_jobprep_zero_leaf_cvs`).
        let const_leaf_fn = if base_fill != 0 {
            match dev.get_function(jobprep_mod, "prl_jobprep_const_leaf_cvs") {
                Ok(f) => Some(f),
                Err(_) => {
                    let (a_tree, b_tree) = build_cpu_const_trees()?;
                    let root_b = b_tree.root();
                    let (b_noise_seed, _) = compute_commitment_hash(
                        &job_key,
                        &a_tree.root(),
                        &root_b,
                        params.m,
                        params.n,
                        derivation,
                    );
                    if !opts.compact128 && !opts.basis_only {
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
                    }
                    return Ok((a_tree, b_tree, b_noise_seed));
                }
            }
        } else {
            None
        };

        let tmp_k_job_guard = if skip_dense_bufs {
            Some(DeviceBufGuard::alloc(dev, 32, 64)?)
        } else {
            None
        };
        let k_job_buf = tmp_k_job_guard
            .as_ref()
            .map_or(k_job_buf, DeviceBufGuard::buf);

        dev.memcpy_htod_async(k_job_buf, &job_key, stream)?;

        if base_fill == 0 {
            // Verify GPU `prl_jobprep_zero_cv` matches host `compute_zero_cv_cache`.
            let zero_cvs_guard = DeviceBufGuard::alloc(dev, ZERO_SEED_CHUNKS * 32, 64)?;
            let zero_root_guard = DeviceBufGuard::alloc(dev, 32, 64)?;
            let zero_cvs_buf = zero_cvs_guard.buf();
            let zero_root_buf = zero_root_guard.buf();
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
        }

        // Build chunk CVs and fold `A` + `B_T` on GPU (`prl_jobprep_const_leaf_cvs` or
        // `prl_jobprep_zero_leaf_cvs` + `prl_jobprep_merkle_level`).
        let max_leaves = a_leaves.max(b_leaves);
        let zero_leaves_guard = DeviceBufGuard::alloc(dev, max_leaves * 32, 256)?;
        let scratch_a_guard = DeviceBufGuard::alloc(dev, max_leaves.div_ceil(2).max(1) * 32, 256)?;
        let scratch_b_guard = DeviceBufGuard::alloc(dev, max_leaves.div_ceil(4).max(1) * 32, 256)?;
        let zero_leaves_buf = zero_leaves_guard.buf();
        let scratch_a_buf = scratch_a_guard.buf();
        let scratch_b_buf = scratch_b_guard.buf();

        let trees_res = (|| -> Result<(ZeroMatrixMerkleTree, ZeroMatrixMerkleTree), JobPrepError> {
            let fn_merkle = dev.get_function(jobprep_mod, "prl_jobprep_merkle_level")?;
            let can_share_leaves = base_fill == 0
                || (a_total_bytes % crate::params::MERKLE_CHUNK_BYTES == 0
                    && b_total_bytes % crate::params::MERKLE_CHUNK_BYTES == 0);

            if can_share_leaves {
                if let Some(fn_const_leaf) = const_leaf_fn {
                    launch_const_leaf_cvs(
                        dev,
                        fn_const_leaf,
                        stream,
                        k_job_buf,
                        zero_leaves_buf,
                        max_leaves,
                        max_leaves * crate::params::MERKLE_CHUNK_BYTES,
                        base_fill,
                    )?;
                } else {
                    let fn_leaf = dev.get_function(jobprep_mod, "prl_jobprep_zero_leaf_cvs")?;
                    launch_zero_leaf_cvs(dev, fn_leaf, stream, k_job_buf, zero_leaves_buf, max_leaves)?;
                }
                dev.stream_synchronize(stream)?;

                if opts.verify_merkle_parity {
                    // Tier-1 startup self-test ONLY: download full leaf CVs & cross-check every level.
                    let mut all_leaf_bytes = vec![0u8; max_leaves * 32];
                    dev.memcpy_dtoh(&mut all_leaf_bytes, zero_leaves_buf)?;
                    let all_leaf_cvs = bytes_slice_to_cvs(&all_leaf_bytes);
                    if base_fill != 0 {
                        for &check_idx in &[0usize, a_leaves - 1, b_leaves - 1] {
                            let expected_cv = crate::pow_ref::blake3_keyed_const_chunk_cv(
                                &job_key,
                                base_fill,
                                max_leaves * crate::params::MERKLE_CHUNK_BYTES,
                                check_idx as u64,
                            );
                            if all_leaf_cvs[check_idx] != expected_cv {
                                return Err(JobPrepError::MerkleParity(format!(
                                    "prl_jobprep_const_leaf_cvs leaf[{check_idx}] mismatch"
                                )));
                            }
                        }
                    }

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
                        base_fill,
                        a_total_bytes,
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
                        base_fill,
                        b_total_bytes,
                    )?;
                    Ok((a_tree, b_tree))
                } else {
                    // Live mining path: ZERO 64-267 MiB leaf download & ZERO CPU fold_merkle_tree.
                    let a_tree = fold_tree_on_gpu_compact(
                        dev,
                        fn_merkle,
                        stream,
                        k_job_buf,
                        job_key,
                        zero_leaves_buf,
                        scratch_a_buf,
                        scratch_b_buf,
                        a_leaves,
                        Some(nonce_leaf_idx),
                        base_fill,
                        a_total_bytes,
                    )?;
                    let b_tree = fold_tree_on_gpu_compact(
                        dev,
                        fn_merkle,
                        stream,
                        k_job_buf,
                        job_key,
                        zero_leaves_buf,
                        scratch_a_buf,
                        scratch_b_buf,
                        b_leaves,
                        None,
                        base_fill,
                        b_total_bytes,
                    )?;
                    Ok((a_tree, b_tree))
                }
            } else {
                // Non-zero constant fill with a partial final leaf (`total_bytes % 1024 != 0`):
                // compute exact per-matrix leaves so A and B tail truncation remain independent.
                let fn_const_leaf = const_leaf_fn.expect("non-zero base_fill requires fn_const_leaf");
                let build_single =
                    |leaf_count: usize, total_bytes: usize, nonce_idx: Option<usize>| -> Result<ZeroMatrixMerkleTree, JobPrepError> {
                        launch_const_leaf_cvs(
                            dev,
                            fn_const_leaf,
                            stream,
                            k_job_buf,
                            zero_leaves_buf,
                            leaf_count,
                            total_bytes,
                            base_fill,
                        )?;
                        dev.stream_synchronize(stream)?;
                        if opts.verify_merkle_parity {
                            let mut raw = vec![0u8; leaf_count * 32];
                            let slice_buf = DeviceBuf {
                                ptr: zero_leaves_buf.ptr,
                                bytes: leaf_count * 32,
                            };
                            dev.memcpy_dtoh(&mut raw, slice_buf)?;
                            let leaf_cvs = bytes_slice_to_cvs(&raw);
                            fold_tree_on_gpu(
                                dev,
                                fn_merkle,
                                stream,
                                k_job_buf,
                                job_key,
                                zero_leaves_buf,
                                scratch_a_buf,
                                scratch_b_buf,
                                &leaf_cvs,
                                base_fill,
                                total_bytes,
                            )
                        } else {
                            fold_tree_on_gpu_compact(
                                dev,
                                fn_merkle,
                                stream,
                                k_job_buf,
                                job_key,
                                zero_leaves_buf,
                                scratch_a_buf,
                                scratch_b_buf,
                                leaf_count,
                                nonce_idx,
                                base_fill,
                                total_bytes,
                            )
                        }
                    };
                let a_tree = build_single(a_leaves, a_total_bytes, Some(nonce_leaf_idx))?;
                let b_tree = build_single(b_leaves, b_total_bytes, None)?;
                Ok((a_tree, b_tree))
            }
        })();

        if trees_res.is_err() {
            let _ = dev.stream_synchronize(stream);
        }
        drop(scratch_b_guard);
        drop(scratch_a_guard);
        drop(zero_leaves_guard);
        drop(tmp_k_job_guard);

        let (a_tree, b_tree) = trees_res?;
        let root_a = a_tree.root();
        let root_b = b_tree.root();
        let (b_noise_seed, _) = compute_commitment_hash(
            &job_key,
            &root_a,
            &root_b,
            params.m,
            params.n,
            derivation,
        );

        if !opts.compact128 && !opts.basis_only {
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
        }

        Ok((a_tree, b_tree, b_noise_seed))
    })();

    let (a_tree, b_tree, b_noise_seed) = init_res?;
    let root_a = a_tree.root();
    let root_b = b_tree.root();
    Ok(PreparedGpuJob {
        header_hash,
        job_key,
        params,
        config,
        a_tree,
        b_tree,
        root_a,
        root_b,
        b_noise_seed,
        zero_cv_cache,
        nonce_leaf_idx,
        cert_version: opts.cert_version,
        compact128: opts.compact128,
        basis_only: opts.basis_only,
        base_fill,
        noise_a_buf: noise_a_guard.into_inner(),
        noise_b_t_buf: noise_b_t_guard.into_inner(),
        a_noise_seed_buf: a_noise_seed_guard.into_inner(),
        k_job_buf: k_job_guard.into_inner(),
        perm_a_buf: perm_a_guard.into_inner(),
        perm_b_buf: perm_b_guard.into_inner(),
        b_noise_seed_buf: b_noise_seed_guard.into_inner(),
        freed: false,
    })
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
fn launch_zero_leaf_cvs(
    dev: &dyn GpuDevice,
    fn_leaf: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    out_leaves_buf: DeviceBuf,
    total_leaves: usize,
) -> Result<(), HalError> {
    let mut p_k = k_job_buf.ptr;
    let mut p_out = out_leaves_buf.ptr;
    let mut total_l = total_leaves as u64;
    let mut leaf_args: [*mut c_void; 3] = [
        (&mut p_k as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut total_l as *mut u64).cast(),
    ];
    let grid_x = (total_leaves as u64).div_ceil(256).max(1) as u32;
    // SAFETY: `leaf_args` matches `prl_jobprep_zero_leaf_cvs(const u32*, u32*, u64)`.
    unsafe {
        dev.launch_kernel(
            fn_leaf,
            LaunchDims::linear(grid_x, 256),
            0,
            stream,
            &mut leaf_args,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_const_leaf_cvs(
    dev: &dyn GpuDevice,
    fn_const_leaf: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    out_leaves_buf: DeviceBuf,
    total_leaves: usize,
    total_bytes: usize,
    base_fill: i8,
) -> Result<(), HalError> {
    let mut p_k = k_job_buf.ptr;
    let mut p_out = out_leaves_buf.ptr;
    let mut total_l = total_leaves as u64;
    let mut total_b = total_bytes as u64;
    let mut fill_u32 = u32::from(base_fill as u8);
    let mut leaf_args: [*mut c_void; 5] = [
        (&mut p_k as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut total_l as *mut u64).cast(),
        (&mut total_b as *mut u64).cast(),
        (&mut fill_u32 as *mut u32).cast(),
    ];
    let grid_x = (total_leaves as u64).div_ceil(256).max(1) as u32;
    // SAFETY: `leaf_args` matches `prl_jobprep_const_leaf_cvs(const u32*, u32*, u64, u64, u32)`.
    unsafe {
        dev.launch_kernel(
            fn_const_leaf,
            LaunchDims::linear(grid_x, 256),
            0,
            stream,
            &mut leaf_args,
        )
    }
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
    base_fill: i8,
    total_bytes: usize,
) -> Result<ZeroMatrixMerkleTree, JobPrepError> {
    if leaves.is_empty() {
        return Err(JobPrepError::InvalidGeometry("empty Merkle leaf slice".into()));
    }
    if leaves.len() == 1 {
        return ZeroMatrixMerkleTree::from_levels_with_fill(
            job_key,
            vec![leaves.to_vec()],
            base_fill,
            total_bytes,
        )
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

    ZeroMatrixMerkleTree::from_levels_with_fill(job_key, levels, base_fill, total_bytes)
        .map_err(JobPrepError::InvalidGeometry)
}

#[allow(clippy::too_many_arguments)]
fn fold_tree_on_gpu_compact(
    dev: &dyn GpuDevice,
    fn_merkle: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    job_key: [u8; 32],
    zero_leaves_buf: DeviceBuf,
    scratch_a: DeviceBuf,
    scratch_b: DeviceBuf,
    leaf_count: usize,
    nonce_leaf_idx_opt: Option<usize>,
    base_fill: i8,
    total_bytes: usize,
) -> Result<ZeroMatrixMerkleTree, JobPrepError> {
    if leaf_count < 2 {
        return Err(JobPrepError::InvalidGeometry(
            "Merkle tree requires >= 2 leaves".into(),
        ));
    }

    let mut cur_len = leaf_count;
    let mut in_buf = zero_leaves_buf;
    let mut out_buf = scratch_a;
    let mut lvl = 0usize;
    let mut cur_spine_idx = nonce_leaf_idx_opt;
    let mut spine_siblings: Vec<Option<[u8; 32]>> = Vec::new();
    let mut cut_level: Option<usize> = None;
    let mut top_levels: Vec<Vec<[u8; 32]>> = Vec::new();

    while cur_len >= 2 {
        if cut_level.is_none() {
            if let Some(c_idx) = cur_spine_idx {
                let sib_opt = if c_idx % 2 == 1 {
                    Some(c_idx - 1)
                } else if c_idx + 1 < cur_len {
                    Some(c_idx + 1)
                } else {
                    None
                };
                if let Some(sib_idx) = sib_opt {
                    if lvl > 0 {
                        dev.stream_synchronize(stream)?;
                    }
                    let mut sib_bytes = [0u8; 32];
                    let sib_slice = DeviceBuf {
                        ptr: in_buf.ptr + (sib_idx as u64) * 32,
                        bytes: 32,
                    };
                    dev.memcpy_dtoh(&mut sib_bytes, sib_slice)?;
                    spine_siblings.push(Some(sib_bytes));
                } else {
                    spine_siblings.push(None);
                }
                cur_spine_idx = Some(c_idx / 2);
            }
        }

        let is_root = cur_len == 2;
        debug_assert_ne!(in_buf.ptr, out_buf.ptr);
        launch_merkle_level(
            dev,
            fn_merkle,
            stream,
            k_job_buf,
            in_buf,
            out_buf,
            cur_len as u64,
            is_root,
        )?;
        let next_len = cur_len.div_ceil(2);
        if cut_level.is_some() || next_len <= SPARSE_TOP_LEVEL_CUT {
            if cut_level.is_none() {
                cut_level = Some(lvl + 1);
            }
            dev.stream_synchronize(stream)?;
            let mut raw = vec![0u8; next_len * 32];
            dev.memcpy_dtoh(&mut raw, out_buf)?;
            top_levels.push(bytes_slice_to_cvs(&raw));
        }

        in_buf = out_buf;
        out_buf = if in_buf.ptr == scratch_a.ptr {
            scratch_b
        } else {
            scratch_a
        };
        cur_len = next_len;
        lvl += 1;
    }

    let cut_val = cut_level.ok_or_else(|| {
        JobPrepError::InvalidGeometry("compact Merkle fold did not reach root level".into())
    })?;
    let spine = if let Some(orig_leaf_idx) = nonce_leaf_idx_opt {
        let mut c_idx = cur_spine_idx.unwrap_or(0);
        for level_vec in top_levels.iter().take(top_levels.len().saturating_sub(1)) {
            let sib = if c_idx % 2 == 1 {
                Some(level_vec[c_idx - 1])
            } else if c_idx + 1 < level_vec.len() {
                Some(level_vec[c_idx + 1])
            } else {
                None
            };
            spine_siblings.push(sib);
            c_idx /= 2;
        }
        Some(NonceSpineCache {
            key: job_key,
            total_leaves: leaf_count,
            leaf_idx: orig_leaf_idx,
            unpatched_root: top_levels.last().and_then(|l| l.first()).copied().unwrap_or([0u8; 32]),
            siblings: spine_siblings,
        })
    } else {
        None
    };

    ZeroMatrixMerkleTree::from_top_levels_and_spine_with_fill(
        job_key,
        leaf_count,
        cut_val,
        top_levels,
        spine,
        base_fill,
        total_bytes,
    )
    .map_err(JobPrepError::InvalidGeometry)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::QualifiedProfile;

    #[test]
    fn consensus_guards_and_compact128_helpers() {
        let p = QualifiedProfile::Gen16x12.params();
        let cfg = MiningConfiguration::from_mining_config(&QualifiedProfile::Gen16x12.mining_config())
            .expect("strided 16x12 config");
        assert!(validate_compact128_geometry(&cfg, &p).is_ok());

        let layout = Compact128BufferLayout::compute(&p, 2).expect("layout");
        assert_eq!(layout.u_b_bytes, 261_120 * 128);
        assert_eq!(layout.u_a_bytes, 2 * 5_120 * 128);
        assert_eq!(layout.w0_bytes, 64);
        assert!(layout.total_device_bytes() < 36 * 1024 * 1024);
        assert_eq!(Compact128BufferLayout::smem_bytes_per_cta(), 101_376);

        // Contiguous 16x12 fails compact128 strided validation.
        let contiguous_cfg = MiningConfiguration::from_params(&p).unwrap();
        assert!(validate_compact128_geometry(&contiguous_cfg, &p).is_err());

        // cert_version > 3 rejected cleanly.
        let backend = tominer_hal::mock::MockBackend::single_rx6700xt();
        use tominer_hal::ComputeBackend;
        let ids = backend.enumerate_devices().unwrap();
        let dev = backend.open_device(&ids[0]).unwrap();
        let mod_h = dev.load_module_bytes(&[0u8; 4]).unwrap();
        let stream = dev.create_stream(tominer_hal::StreamPriority::Low).unwrap();
        let err = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &[0u8; 76],
            QualifiedProfile::SelfTestCompact.params(),
            JobPrepOptions {
                cert_version: 4,
                verify_merkle_parity: false,
                ..Default::default()
            },
        )
        .err()
        .expect("cert_version 4 must fail");
        assert!(err.to_string().contains("cert_version"));

        // Live-mining mock prep produces sparse spine-cached A tree (< 768 B spine) without full leaves.
        let job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &[0u8; 76],
            QualifiedProfile::SelfTestCompact.params(),
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                ..Default::default()
            },
        )
        .expect("live mock prep");
        assert!(job.a_tree.cut_level() > 0);
        assert!(job.a_tree.nonce_spine().is_some());
        let proof = job.open_plain_proof(99, 0, 0).expect("open proof");
        assert_eq!(proof.noise_rank, 128);
        assert_eq!(job.base_fill, 0);
        job.free_all(dev.as_ref());
    }

    #[test]
    fn compact128_base_fill_63_prep_and_proof_roundtrip() {
        use crate::pow_ref::{
            compute_commitment_hash, compute_jackpot, compute_noise_for_indices, verify_plain_proof,
        };
        use tominer_core::protocol::{ActiveJob, PearlMiningConfig, SeedDerivation};
        use tominer_hal::ComputeBackend;

        let backend = tominer_hal::mock::MockBackend::single_rx6700xt();
        let ids = backend.enumerate_devices().unwrap();
        let dev = backend.open_device(&ids[0]).unwrap();
        let mod_h = dev.load_module_bytes(&[0u8; 4]).unwrap();
        let stream = dev.create_stream(tominer_hal::StreamPriority::Low).unwrap();

        let p = PearlMiningParams {
            m: 129,
            n: 768,
            k: 2_048,
            rank: 128,
            rows_pattern: 16,
            cols_pattern: 12,
        };
        let cfg = PearlMiningConfig::with_strided_16x12(p);
        let mut header = [0u8; 76];
        header[..4].copy_from_slice(&0x2000_0009u32.to_le_bytes());
        let mut easy_target = [0u8; 32];
        easy_target[2] = 0x29;
        easy_target[3] = 0xff;

        let full_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &header,
            p,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: true,
                rows_pattern_spec: cfg.rows_pattern_spec.clone(),
                cols_pattern_spec: cfg.cols_pattern_spec.clone(),
                compact128: true,
                basis_only: false,
                use_base_fill_63: false,
            },
        )
        .expect("full compact128 jobprep");

        let compact_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &header,
            p,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                rows_pattern_spec: cfg.rows_pattern_spec,
                cols_pattern_spec: cfg.cols_pattern_spec,
                compact128: true,
                basis_only: false,
                use_base_fill_63: false,
            },
        )
        .expect("compact compact128 jobprep");

        assert_eq!(full_job.base_fill, 63);
        assert_eq!(full_job.base_fill(), 63);
        assert_eq!(compact_job.base_fill, 63);
        assert_eq!(compact_job.a_tree.base_fill(), 63);
        assert_eq!(compact_job.b_tree.base_fill(), 63);
        assert!(compact_job.a_tree.cut_level() > 0);
        assert!(compact_job.a_tree.nonce_spine().is_some());

        assert_eq!(full_job.root_a, compact_job.root_a);
        assert_eq!(full_job.root_b, compact_job.root_b);
        assert_eq!(full_job.b_noise_seed, compact_job.b_noise_seed);

        let nonce = 77u64;
        let a_seed_full = full_job.compute_nonce_seed(nonce, 3).unwrap();
        let a_seed_compact = compact_job.compute_nonce_seed(nonce, 3).unwrap();
        assert_eq!(a_seed_full, a_seed_compact);

        let proof_full = full_job.open_plain_proof(nonce, 0, 0).expect("open full proof");
        let proof_compact = compact_job
            .open_plain_proof(nonce, 0, 0)
            .expect("open compact proof");
        assert_eq!(proof_full, proof_compact);
        assert!(proof_compact
            .a
            .proof
            .leaf_data
            .iter()
            .all(|l| l.iter().all(|&b| b == 0x3F)));
        assert!(proof_compact
            .bt
            .proof
            .leaf_data
            .iter()
            .all(|l| l.iter().all(|&b| b == 0x3F)));

        let active_job = ActiveJob {
            job_generation: 1,
            job_id: "compact128-const63".into(),
            header_76b: header,
            target_be: easy_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(155_000),
            diff: Some(1.0),
            params: p,
        };
        let commitment = compute_commitment_hash(
            &compact_job.job_key,
            &proof_compact.a.proof.root,
            &proof_compact.bt.proof.root,
            p.m,
            p.n,
            SeedDerivation::Salted,
        );
        assert_eq!(commitment.0, compact_job.b_noise_seed);
        assert_eq!(commitment.1, a_seed_compact);

        let a_rows: Vec<usize> = compact_job
            .config
            .rows_pattern
            .indices_with_offset(0)
            .into_iter()
            .map(|r| r as usize)
            .collect();
        let b_cols: Vec<usize> = compact_job
            .config
            .cols_pattern
            .indices_with_offset(0)
            .into_iter()
            .map(|c| c as usize)
            .collect();
        let (na, nbt) =
            compute_noise_for_indices(p.k as usize, p.rank as usize, commitment, &a_rows, &b_cols);
        let plus63_a = vec![vec![63i8; p.k as usize]; 16];
        let plus63_b = vec![vec![63i8; p.k as usize]; 12];
        let jp63 = compute_jackpot(16, 12, p.k as usize, 128, &plus63_a, &plus63_b, &na, &nbt);
        let mut samples = [0i32; 8];
        for i in 0..8 {
            samples[i] = jp63[i] as i32;
        }

        verify_plain_proof(&active_job, &proof_compact, Some(&samples))
            .expect("compact128 +63 proof and sample_words must verify");

        full_job.free_all(dev.as_ref());
        compact_job.free_all(dev.as_ref());
    }

    #[test]
    fn compact128_and_basis_only_skip_dead_duplicate_vram_allocations() {
        use tominer_core::protocol::PearlMiningConfig;
        use tominer_hal::ComputeBackend;

        let backend = tominer_hal::mock::MockBackend::single_rx6700xt();
        let ids = backend.enumerate_devices().unwrap();
        let dev = backend.open_device(&ids[0]).unwrap();
        let mod_h = dev.load_module_bytes(&[0u8; 4]).unwrap();
        let stream = dev.create_stream(tominer_hal::StreamPriority::Low).unwrap();
        let header = [0x33u8; 76];

        let (free_initial, _) = dev.free_and_total_vram().unwrap();

        // 1. compact128 (Gen16x12 live path): 0 bytes of persistent VRAM held in PreparedGpuJob
        //    (previously wasted ~33.0 MiB in dead noise_b_t/noise_a/perm_a/perm_b buffers).
        let gen16 = QualifiedProfile::Gen16x12.mining_config();
        let mut c128_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &header,
            gen16.params,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                rows_pattern_spec: gen16.rows_pattern_spec,
                cols_pattern_spec: gen16.cols_pattern_spec,
                compact128: true,
                basis_only: false,
                use_base_fill_63: false,
            },
        )
        .expect("Gen16x12 compact128 prep");
        let (free_after_c128, _) = dev.free_and_total_vram().unwrap();
        assert_eq!(
            free_after_c128, free_initial,
            "compact128 PreparedGpuJob must allocate 0 persistent device bytes"
        );
        assert_eq!(c128_job.noise_a_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.noise_b_t_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.a_noise_seed_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.k_job_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.perm_a_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.perm_b_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.b_noise_seed_buf, DeviceBuf { ptr: 0, bytes: 0 });
        // Safe no-op calls on skipped buffers:
        let seed = c128_job
            .prepare_nonce_on_stream(dev.as_ref(), mod_h, stream, 42, 3)
            .expect("prepare_nonce_on_stream on compact128");
        assert_eq!(seed, c128_job.compute_nonce_seed(42, 3).unwrap());
        c128_job
            .ensure_cert_version_on_stream(dev.as_ref(), mod_h, stream, 2)
            .expect("ensure_cert_version_on_stream on compact128");
        let _proof = c128_job.open_plain_proof(42, 0, 0).expect("open_plain_proof");
        c128_job.free_all(dev.as_ref());
        assert_eq!(dev.free_and_total_vram().unwrap().0, free_initial);

        // 2. basis_only (RDNA2 strided 8x16 Main8192 + RDNA3/4 WMMA packed): also 0 persistent VRAM!
        let r2_cfg = PearlMiningConfig::with_strided_rdna2_8x16(QualifiedProfile::Main8192.params());
        let basis_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &header,
            r2_cfg.params,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                rows_pattern_spec: r2_cfg.rows_pattern_spec,
                cols_pattern_spec: r2_cfg.cols_pattern_spec,
                compact128: false,
                basis_only: true,
                use_base_fill_63: true,
            },
        )
        .expect("Main8192 basis_only prep");
        assert_eq!(
            dev.free_and_total_vram().unwrap().0,
            free_initial,
            "basis_only PreparedGpuJob must allocate 0 persistent device bytes"
        );
        assert_eq!(basis_job.noise_a_buf.ptr, 0);
        assert_eq!(basis_job.noise_b_t_buf.ptr, 0);
        assert_eq!(basis_job.perm_a_buf.ptr, 0);
        assert_eq!(basis_job.perm_b_buf.ptr, 0);
        basis_job.free_all(dev.as_ref());
        assert_eq!(dev.free_and_total_vram().unwrap().0, free_initial);

        // 3. Dense mode still allocates noise_a + noise_b_t, and release_per_nonce_scratch reclaims A.
        let dense_p = QualifiedProfile::SelfTestCompact.params();
        let mut dense_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &header,
            dense_p,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                ..Default::default()
            },
        )
        .expect("dense prep");
        assert_ne!(dense_job.noise_a_buf.ptr, 0);
        assert_ne!(dense_job.noise_b_t_buf.ptr, 0);
        let free_dense_full = dev.free_and_total_vram().unwrap().0;
        assert!(free_dense_full < free_initial);
        let expected_reclaimed = (dense_job.noise_a_buf.bytes
            + dense_job.perm_a_buf.bytes
            + dense_job.a_noise_seed_buf.bytes) as u64;
        dense_job.release_per_nonce_scratch(dev.as_ref());
        assert_eq!(dense_job.noise_a_buf.ptr, 0);
        assert_eq!(dense_job.perm_a_buf.ptr, 0);
        assert_eq!(dense_job.a_noise_seed_buf.ptr, 0);
        assert_ne!(dense_job.noise_b_t_buf.ptr, 0);
        assert_eq!(
            dev.free_and_total_vram().unwrap().0,
            free_dense_full + expected_reclaimed
        );
        dense_job.free_all(dev.as_ref());
        assert_eq!(dev.free_and_total_vram().unwrap().0, free_initial);
    }
}
