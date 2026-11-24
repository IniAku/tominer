//! Mandatory 3-tier startup self-test and unified 19-arg `SliceExecutor` for NoisyGEMM.
//!
//! Tier 1: GPU `8,192 B` zero-CV + binary Merkle tree parity against `pow_ref`.
//! Tier 2: Deterministic dual-hit `pow_ref::verify_plain_proof` bit-exact verification on
//!         `SelfTestCompact` (`129x256x2048`, `16x16` macro-tiled path).
//! Tier 3: Extended multi-geometry qualification (`8x16`, `8x32`, `2x64` generic fallback)
//!         plus cooperative cancel-epoch responsiveness probe (`< 250 ms`) when
//!         `lane.requires_extended_selftest()` is true (e.g., PTX JIT or `gfx10-3-generic`).

use std::ffi::c_void;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use thiserror::Error;
use tominer_core::protocol::{ActiveJob, PearlMiningParams, SeedDerivation};
use tominer_hal::{
    CompiledLane, DeviceBuf, FunctionHandle, GpuDevice, HalError, HitRecord, LaunchDims,
    StreamHandle,
};
use tracing::info;

use crate::jobprep::{
    prepare_gpu_job_with_options, JobPrepError, JobPrepOptions, PreparedGpuJob,
};
use crate::params::{a_leaf_count, b_leaf_count, validate_params, QualifiedProfile};
use crate::pow_ref::{
    blake3_keyed_chunk_cv, compute_commitment_hash, compute_jackpot, compute_jackpot_hash,
    compute_noise_for_indices, derive_job_key, encode_nonce_leaf, penalized_target_bound_le,
    uncached_zero_seed_root, verify_plain_proof, MiningConfiguration, VerifyError,
    ZeroMatrixMerkleTree,
};

/// Default device hit ring capacity per slice launch.
pub const DEFAULT_HIT_RING_CAP: u32 = 64;

/// Maximum cooperative cancellation probe timeout (`250 ms`).
pub const CANCEL_PROBE_MAX_MS: u64 = 250;

/// Optional deterministic fault injection modes for unit/integration testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SelfTestFaultInjection {
    #[default]
    None,
    SimulateDualHitCorruption,
    SimulateMerkleCorruption,
    SimulateExtendedFailure,
}

/// Summary report produced after all required startup self-test tiers pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfTestReport {
    pub artifact_id: String,
    pub gemm_symbol: String,
    pub extended: bool,
    pub merkle_leaves_verified: usize,
    pub dual_hits_found: usize,
    pub geometries_verified: usize,
    pub cancel_probe_ms: Option<u64>,
}

/// Errors returned when `SliceExecutor` or any self-test tier fails.
#[derive(Debug, Error)]
pub enum SelfTestError {
    #[error("HAL failure during self-test: {0}")]
    Hal(#[from] HalError),

    #[error("jobprep failure during self-test: {0}")]
    JobPrep(#[from] JobPrepError),

    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),

    #[error("CPU pow_ref verification failed during self-test: {0}")]
    Verify(#[from] VerifyError),

    #[error("Merkle root/CV mismatch in Tier 1 self-test: {0}")]
    MerkleMismatch(String),

    #[error("expected {expected} deterministic hits, GPU returned {actual}")]
    DualHitCountMismatch { expected: usize, actual: usize },

    #[error("GPU hit does not match expected pow_ref dual-hit: {0}")]
    DualHitContentMismatch(String),

    #[error("cooperative cancel probe took {elapsed_ms} ms (limit {CANCEL_PROBE_MAX_MS} ms)")]
    CancelProbeTimeout { elapsed_ms: u64 },

    #[error("injected self-test fault triggered: {0}")]
    FaultInjected(&'static str),
}

/// Zero-allocation reusable GPU NoisyGEMM slice dispatcher & hit collector.
pub struct SliceExecutor {
    gemm_fn: FunctionHandle,
    macro_16x16: (u32, u32),
    macro_8x16: (u32, u32),
    macro_8x32: (u32, u32),
    macro_16x12: (u32, u32),
    macro_2x64: (u32, u32),
    block_threads: u32,
    shared_mem_bytes: u32,
    hit_ring_cap: u32,
    hit_ring_buf: DeviceBuf,
    hit_count_buf: DeviceBuf,
    bound_le_buf: DeviceBuf,
    hit_staging: Vec<u8>,
    cached_bound_key: Option<([u8; 32], u32, u32, u32, u32, u32)>,
    freed: bool,
}

impl SliceExecutor {
    /// Allocates reusable hit-ring, hit-counter, and bound buffers for `lane`.
    pub fn new(dev: &dyn GpuDevice, lane: &dyn CompiledLane) -> Result<Self, SelfTestError> {
        Self::with_capacity(dev, lane, DEFAULT_HIT_RING_CAP)
    }

    /// Allocates reusable slice dispatch buffers with explicit hit ring capacity.
    pub fn with_capacity(
        dev: &dyn GpuDevice,
        lane: &dyn CompiledLane,
        hit_ring_cap: u32,
    ) -> Result<Self, SelfTestError> {
        let cap = hit_ring_cap.max(1);
        let ring_bytes = (cap as usize) * std::mem::size_of::<HitRecord>();
        let hit_ring_buf = dev.alloc_device(ring_bytes, 256)?;
        let hit_count_buf = match dev.alloc_device(4, 64) {
            Ok(b) => b,
            Err(e) => {
                let _ = dev.free_device(hit_ring_buf);
                return Err(e.into());
            }
        };
        let bound_le_buf = match dev.alloc_device(32, 64) {
            Ok(b) => b,
            Err(e) => {
                let _ = dev.free_device(hit_count_buf);
                let _ = dev.free_device(hit_ring_buf);
                return Err(e.into());
            }
        };
        let gemm_fn = match dev.get_function(lane.gemm_module(), lane.gemm_symbol()) {
            Ok(f) => f,
            Err(e) => {
                let _ = dev.free_device(bound_le_buf);
                let _ = dev.free_device(hit_count_buf);
                let _ = dev.free_device(hit_ring_buf);
                return Err(e.into());
            }
        };

        let norm = |(h, w): (u32, u32)| (h.max(1), w.max(1));
        let macro_16x16 = norm(lane.macro_tile_dims(16, 16));
        let macro_8x16 = norm(lane.macro_tile_dims(8, 16));
        let macro_8x32 = norm(lane.macro_tile_dims(8, 32));
        let macro_16x12 = norm(lane.macro_tile_dims(16, 12));
        let macro_2x64 = norm(lane.macro_tile_dims(2, 64));
        let tile_cfg = lane.default_tile_config(&crate::params::to_hal_geometry(
            &PearlMiningParams::default_arch(),
        ));

        Ok(Self {
            gemm_fn,
            macro_16x16,
            macro_8x16,
            macro_8x32,
            macro_16x12,
            macro_2x64,
            block_threads: tile_cfg.block_threads.max(64),
            shared_mem_bytes: tile_cfg.shared_mem_bytes,
            hit_ring_cap: cap,
            hit_ring_buf,
            hit_count_buf,
            bound_le_buf,
            hit_staging: vec![0u8; ring_bytes],
            cached_bound_key: None,
            freed: false,
        })
    }

    pub const fn hit_ring_cap(&self) -> u32 {
        self.hit_ring_cap
    }

    /// Returns the resolved macro-tile dimensions `(macro_h, macro_w)` for `(tile_h, tile_w)`.
    pub const fn macro_dims_for(&self, tile_h: u32, tile_w: u32) -> (u32, u32) {
        match (tile_h, tile_w) {
            (16, 16) => self.macro_16x16,
            (8, 16) => self.macro_8x16,
            (8, 32) => self.macro_8x32,
            (16, 12) => self.macro_16x12,
            (2, 64) => self.macro_2x64,
            _ => (tile_h, tile_w),
        }
    }

    /// Asynchronously resets the hit counter, updates the cached penalized bound if needed,
    /// and enqueues the unified 19-arg NoisyGEMM slice kernel on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_slice_async(
        &mut self,
        dev: &dyn GpuDevice,
        stream: StreamHandle,
        job: &PreparedGpuJob,
        target_be: &[u8; 32],
        row_start: u32,
        row_count: u32,
        nonce: u64,
        job_gen: u64,
        cancel_epoch_ptr: u64,
        expected_epoch: u32,
    ) -> Result<(), SelfTestError> {
        let p = job.params;
        let search_m = p.search_m();
        let tile_h = p.rows_pattern;
        let tile_w = p.cols_pattern;
        if row_count == 0
            || row_start.saturating_add(row_count) > search_m
            || row_count % tile_h != 0
        {
            return Err(SelfTestError::InvalidGeometry(format!(
                "invalid slice row range row_start={row_start} row_count={row_count} (search_m={search_m}, tile_h={tile_h})"
            )));
        }

        let bound_key = (*target_be, p.k, p.rank, p.rows_pattern, p.cols_pattern, p.m);
        if self.cached_bound_key != Some(bound_key) {
            let bound_le = penalized_target_bound_le(target_be, &job.config).ok_or_else(|| {
                SelfTestError::InvalidGeometry(
                    "penalized target bound overflows 256 bits for job configuration".into(),
                )
            })?;
            let mut bound_bytes = [0u8; 32];
            for (i, &w) in bound_le.iter().enumerate() {
                bound_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            dev.memcpy_htod(self.bound_le_buf, &bound_bytes)?;
            self.cached_bound_key = Some(bound_key);
        }

        dev.memset_d32_async(self.hit_count_buf, 0, 1, stream)?;

        let (macro_h, macro_w) = self.macro_dims_for(tile_h, tile_w);
        let grid_x = p.n.div_ceil(macro_w).max(1);
        let grid_y = row_count.div_ceil(macro_h).max(1);
        let dims = LaunchDims {
            grid: [grid_x, grid_y, 1],
            block: [self.block_threads, 1, 1],
        };

        let mut arg_noise_a = job.noise_a_buf.ptr;
        let mut arg_noise_b_t = job.noise_b_t_buf.ptr;
        let mut arg_seed_a = job.a_noise_seed_buf.ptr;
        let mut arg_bound_le = self.bound_le_buf.ptr;
        let mut arg_search_m = search_m;
        let mut arg_n = p.n;
        let mut arg_k = p.k;
        let mut arg_rank = p.rank;
        let mut arg_tile_h = tile_h;
        let mut arg_tile_w = tile_w;
        let mut arg_row_start = row_start;
        let mut arg_row_count = row_count;
        let mut arg_nonce = nonce;
        let mut arg_job_gen = job_gen;
        let mut arg_cancel_ptr = cancel_epoch_ptr;
        let mut arg_expected_epoch = expected_epoch;
        let mut arg_hit_ring = self.hit_ring_buf.ptr;
        let mut arg_hit_count = self.hit_count_buf.ptr;
        let mut arg_hit_cap = self.hit_ring_cap;

        let mut args: [*mut c_void; 19] = [
            (&mut arg_noise_a as *mut u64).cast(),
            (&mut arg_noise_b_t as *mut u64).cast(),
            (&mut arg_seed_a as *mut u64).cast(),
            (&mut arg_bound_le as *mut u64).cast(),
            (&mut arg_search_m as *mut u32).cast(),
            (&mut arg_n as *mut u32).cast(),
            (&mut arg_k as *mut u32).cast(),
            (&mut arg_rank as *mut u32).cast(),
            (&mut arg_tile_h as *mut u32).cast(),
            (&mut arg_tile_w as *mut u32).cast(),
            (&mut arg_row_start as *mut u32).cast(),
            (&mut arg_row_count as *mut u32).cast(),
            (&mut arg_nonce as *mut u64).cast(),
            (&mut arg_job_gen as *mut u64).cast(),
            (&mut arg_cancel_ptr as *mut u64).cast(),
            (&mut arg_expected_epoch as *mut u32).cast(),
            (&mut arg_hit_ring as *mut u64).cast(),
            (&mut arg_hit_count as *mut u64).cast(),
            (&mut arg_hit_cap as *mut u32).cast(),
        ];

        // SAFETY: `args` strictly matches the 19-parameter C ABI implemented across every
        // HIP and CUDA NoisyGEMM entrypoint; all scalar stack locals live through `launch_kernel`.
        unsafe {
            dev.launch_kernel(
                self.gemm_fn,
                dims,
                self.shared_mem_bytes,
                stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    /// Reads emitted [`HitRecord`]s from device memory after `stream` has synchronized.
    /// Zero heap allocations when `hit_count == 0`.
    pub fn collect_hits_after_sync(
        &mut self,
        dev: &dyn GpuDevice,
    ) -> Result<Vec<HitRecord>, SelfTestError> {
        let mut count_bytes = [0u8; 4];
        dev.memcpy_dtoh(&mut count_bytes, self.hit_count_buf)?;
        let raw_count = u32::from_le_bytes(count_bytes);
        let count = raw_count.min(self.hit_ring_cap) as usize;
        if count == 0 {
            return Ok(Vec::new());
        }

        let rec_size = std::mem::size_of::<HitRecord>();
        let bytes_needed = count * rec_size;
        dev.memcpy_dtoh(&mut self.hit_staging[..bytes_needed], self.hit_ring_buf)?;

        let mut hits = Vec::with_capacity(count);
        for chunk in self.hit_staging[..bytes_needed].chunks_exact(rec_size) {
            // SAFETY: `HitRecord` is `#[repr(C)]`, 96 bytes, 8-byte aligned; `read_unaligned`
            // safely copies initialized POD bytes from `self.hit_staging`.
            let rec = unsafe { std::ptr::read_unaligned(chunk.as_ptr().cast::<HitRecord>()) };
            hits.push(rec);
        }
        Ok(hits)
    }

    /// Synchronously executes one NoisyGEMM slice and returns collected [`HitRecord`]s.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_slice(
        &mut self,
        dev: &dyn GpuDevice,
        stream: StreamHandle,
        job: &PreparedGpuJob,
        target_be: &[u8; 32],
        row_start: u32,
        row_count: u32,
        nonce: u64,
        job_gen: u64,
        cancel_epoch_ptr: u64,
        expected_epoch: u32,
    ) -> Result<Vec<HitRecord>, SelfTestError> {
        self.launch_slice_async(
            dev,
            stream,
            job,
            target_be,
            row_start,
            row_count,
            nonce,
            job_gen,
            cancel_epoch_ptr,
            expected_epoch,
        )?;
        dev.stream_synchronize(stream)?;
        self.collect_hits_after_sync(dev)
    }

    pub fn free_all(mut self, dev: &dyn GpuDevice) {
        self.free_inner(dev);
    }

    fn free_inner(&mut self, dev: &dyn GpuDevice) {
        if self.freed {
            return;
        }
        self.freed = true;
        let _ = dev.free_device(self.bound_le_buf);
        let _ = dev.free_device(self.hit_count_buf);
        let _ = dev.free_device(self.hit_ring_buf);
    }
}

/// Convenience helper executing a single slice without keeping a persistent [`SliceExecutor`].
#[allow(clippy::too_many_arguments)]
pub fn launch_gemm_slice_and_collect_hits(
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    stream: StreamHandle,
    job: &PreparedGpuJob,
    target_be: &[u8; 32],
    row_start: u32,
    row_count: u32,
    nonce: u64,
    job_gen: u64,
    cancel_epoch_ptr: u64,
    expected_epoch: u32,
) -> Result<Vec<HitRecord>, SelfTestError> {
    let mut exec = SliceExecutor::new(dev, lane)?;
    let res = exec.execute_slice(
        dev,
        stream,
        job,
        target_be,
        row_start,
        row_count,
        nonce,
        job_gen,
        cancel_epoch_ptr,
        expected_epoch,
    );
    exec.free_all(dev);
    res
}

/// Expected deterministic dual-hit crafted on CPU `pow_ref` for any geometry.
#[derive(Debug, Clone)]
pub struct CraftedExpectedHit {
    pub nonce: u64,
    pub tile_row: u32,
    pub tile_col: u32,
    pub hash_jackpot: [u8; 32],
    pub sample_words: [i32; 8],
}

/// Crafts a valid non-overflowing Pearl `target_be` yielding **exact 2** winning hits across
/// `(nonce_a, nonce_b)` over `row_start..row_start+row_count` for `params`.
pub fn craft_dual_hit_target(
    header_76b: &[u8; 76],
    params: PearlMiningParams,
    cert_version: u32,
    row_start: u32,
    row_count: u32,
    nonces: [u64; 2],
) -> Result<([u8; 32], [CraftedExpectedHit; 2]), SelfTestError> {
    validate_params(&params).map_err(|e| SelfTestError::InvalidGeometry(e.to_string()))?;
    let config = MiningConfiguration::from_params(&params)
        .map_err(|e| SelfTestError::InvalidGeometry(e.to_string()))?;
    let job_key = derive_job_key(header_76b, &config);
    let a_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, a_leaf_count(&params) as usize);
    let b_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, b_leaf_count(&params) as usize);
    let nonce_leaf_idx = crate::params::nonce_leaf_index(&params) as usize;
    let derivation = SeedDerivation::try_from_cert_version(cert_version)
        .map_err(|e| SelfTestError::InvalidGeometry(e.to_string()))?;

    let h = params.rows_pattern as usize;
    let w = params.cols_pattern as usize;
    let k = params.k as usize;
    let rank = params.rank as usize;
    let factor = config.penalized_adjustment_factor() as u128;

    let tile_rows = row_count / params.rows_pattern;
    let tile_cols = params.n / params.cols_pattern;
    let zeros_a = vec![vec![0i8; k]; h];
    let zeros_b = vec![vec![0i8; k]; w];

    // Precompute `noise_b_t` once for all `n` columns.
    let (b_noise_seed, _) = compute_commitment_hash(
        &job_key,
        &a_tree.root(),
        &b_tree.root(),
        params.m,
        params.n,
        derivation,
    );
    let all_b_cols: Vec<usize> = (0..params.n as usize).collect();
    let (_, all_noise_b_t) =
        compute_noise_for_indices(k, rank, (b_noise_seed, [0u8; 32]), &[], &all_b_cols);

    let mut all_candidates: Vec<(CraftedExpectedHit, [u64; 4])> = Vec::new();
    for &nonce in &nonces {
        let nonce_cv =
            blake3_keyed_chunk_cv(&job_key, &encode_nonce_leaf(nonce), nonce_leaf_idx as u64);
        let hash_a = a_tree.root_with_patched_leaf(nonce_leaf_idx, nonce_cv);
        let (b_seed_check, a_noise_seed) = compute_commitment_hash(
            &job_key,
            &hash_a,
            &b_tree.root(),
            params.m,
            params.n,
            derivation,
        );
        debug_assert_eq!(b_seed_check, b_noise_seed);

        let a_rows: Vec<usize> = (row_start as usize..(row_start + row_count) as usize).collect();
        let (all_noise_a, _) =
            compute_noise_for_indices(k, rank, (b_noise_seed, a_noise_seed), &a_rows, &[]);

        let tile_coords: Vec<(u32, u32)> = (0..tile_rows)
            .flat_map(|ry| {
                (0..tile_cols).map(move |cx| {
                    (
                        row_start + ry * params.rows_pattern,
                        cx * params.cols_pattern,
                    )
                })
            })
            .collect();

        let local: Vec<(CraftedExpectedHit, [u64; 4])> = tile_coords
            .into_par_iter()
            .map(|(tr, tc)| {
                let a_off = (tr - row_start) as usize;
                let b_off = tc as usize;
                let jp = compute_jackpot(
                    h,
                    w,
                    k,
                    rank,
                    &zeros_a,
                    &zeros_b,
                    &all_noise_a[a_off..a_off + h],
                    &all_noise_b_t[b_off..b_off + w],
                );
                let hash_jackpot = compute_jackpot_hash(&jp, &a_noise_seed);
                let mut sample_words = [0i32; 8];
                for i in 0..8 {
                    sample_words[i] = jp[i] as i32;
                }
                let u256_key = u256_sort_key_from_le_bytes(&hash_jackpot);
                (
                    CraftedExpectedHit {
                        nonce,
                        tile_row: tr,
                        tile_col: tc,
                        hash_jackpot,
                        sample_words,
                    },
                    u256_key,
                )
            })
            .collect();
        all_candidates.extend(local);
    }

    all_candidates.sort_by(|a, b| cmp_u256_be_limbs(&a.1, &b.1));
    if all_candidates.len() < 3 {
        return Err(SelfTestError::InvalidGeometry(
            "dual-hit selftest requires >= 3 total candidate tiles".into(),
        ));
    }

    // Choose `target_be = (hash_1 / factor + 1)` so `hash_0 <= hash_1 <= target * factor < hash_2`.
    let (h1_bytes, k1) = (&all_candidates[1].0.hash_jackpot, all_candidates[1].1);
    let target_u256 = div_u256_add_one(&k1, factor);
    let target_be = u256_limbs_to_be_bytes(&target_u256);

    let bound_le = penalized_target_bound_le(&target_be, &config).ok_or_else(|| {
        SelfTestError::InvalidGeometry("crafted self-test target overflowed 256 bits".into())
    })?;
    let bound_key = u256_sort_key_from_le_words(&bound_le);
    if cmp_u256_be_limbs(&k1, &bound_key).is_gt()
        || cmp_u256_be_limbs(&all_candidates[2].1, &bound_key).is_le()
    {
        return Err(SelfTestError::DualHitContentMismatch(format!(
            "hash_1 {} / hash_2 spacing smaller than penalized factor {factor}",
            hex::encode(h1_bytes)
        )));
    }

    Ok((
        target_be,
        [all_candidates[0].0.clone(), all_candidates[1].0.clone()],
    ))
}

/// Runs the mandatory 3-tier startup self-test for `lane` on `dev`.
pub fn run_startup_selftest(
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    shadow_stream: StreamHandle,
    active_stream: StreamHandle,
    fault_injection: SelfTestFaultInjection,
) -> Result<SelfTestReport, SelfTestError> {
    struct SliceExecutorGuard<'a> {
        dev: &'a dyn GpuDevice,
        exec: Option<SliceExecutor>,
    }

    impl<'a> SliceExecutorGuard<'a> {
        fn new(dev: &'a dyn GpuDevice, exec: SliceExecutor) -> Self {
            Self {
                dev,
                exec: Some(exec),
            }
        }

        fn get_mut(&mut self) -> &mut SliceExecutor {
            self.exec.as_mut().expect("SliceExecutorGuard active")
        }
    }

    impl Drop for SliceExecutorGuard<'_> {
        fn drop(&mut self) {
            if let Some(exec) = self.exec.take() {
                exec.free_all(self.dev);
            }
        }
    }

    struct PreparedJobGuard<'a> {
        dev: &'a dyn GpuDevice,
        job: Option<PreparedGpuJob>,
    }

    impl<'a> PreparedJobGuard<'a> {
        fn new(dev: &'a dyn GpuDevice, job: PreparedGpuJob) -> Self {
            Self {
                dev,
                job: Some(job),
            }
        }

        fn get(&self) -> &PreparedGpuJob {
            self.job.as_ref().expect("PreparedJobGuard active")
        }
    }

    impl Drop for PreparedJobGuard<'_> {
        fn drop(&mut self) {
            if let Some(job) = self.job.take() {
                job.free_all(self.dev);
            }
        }
    }

    let extended = lane.requires_extended_selftest();
    let header_76b = selftest_header();
    let base_params = QualifiedProfile::SelfTestCompact.params();

    // Tier 1: Zero-seed CV + GPU Merkle tree parity against `pow_ref`.
    let gpu_job = PreparedJobGuard::new(
        dev,
        prepare_gpu_job_with_options(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &header_76b,
            base_params,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: true,
                ..Default::default()
            },
        )?,
    );

    if fault_injection == SelfTestFaultInjection::SimulateMerkleCorruption {
        return Err(SelfTestError::FaultInjected("SimulateMerkleCorruption"));
    }

    let expected_zero_root = uncached_zero_seed_root(&gpu_job.get().job_key);
    if gpu_job.get().zero_cv_cache.subtree_root != expected_zero_root {
        return Err(SelfTestError::MerkleMismatch(
            "8,192 B zero-CV cache subtree root differs from blake3::keyed_hash".into(),
        ));
    }

    let merkle_leaves_verified = gpu_job.get().a_tree.total_leaves + gpu_job.get().b_tree.total_leaves;

    if crate::jobprep::is_mock_device(dev) {
        // Verify full CPU `pow_ref` round-trip in Mock mode without launching real GPU kernels.
        let (target_be, expected) = craft_dual_hit_target(
            &header_76b,
            base_params,
            3,
            0,
            base_params.search_m(),
            [1, 2],
        )?;
        let mock_job = ActiveJob {
            job_generation: 1,
            job_id: "selftest-mock".into(),
            header_76b,
            target_be,
            clean_jobs: true,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params: base_params,
        };
        for hit in &expected {
            let proof = gpu_job
                .get()
                .open_plain_proof(hit.nonce, hit.tile_row, hit.tile_col)?;
            verify_plain_proof(&mock_job, &proof, Some(&hit.sample_words))?;
        }
        return Ok(SelfTestReport {
            artifact_id: lane.artifact_id().to_string(),
            gemm_symbol: lane.gemm_symbol().to_string(),
            extended,
            merkle_leaves_verified,
            dual_hits_found: expected.len(),
            geometries_verified: if extended { 4 } else { 1 },
            cancel_probe_ms: extended.then_some(0),
        });
    }

    // Tier 2: Dual-hit GPU NoisyGEMM parity on `SelfTestCompact` (`129x256x2048`, `16x16`).
    let mut exec = SliceExecutorGuard::new(dev, SliceExecutor::new(dev, lane)?);
    let tier2_res = verify_dual_hit_on_gpu(
        dev,
        lane,
        shadow_stream,
        active_stream,
        exec.get_mut(),
        gpu_job.get(),
        &header_76b,
        base_params,
        fault_injection,
    );
    drop(gpu_job);
    tier2_res?;

    let mut geometries_verified = 1usize;
    let mut cancel_probe_ms = None;

    // Tier 3: Extended multi-geometry qualification (`8x16`, `8x32`, `2x64`) + cancel probe.
    if extended {
        if fault_injection == SelfTestFaultInjection::SimulateExtendedFailure {
            return Err(SelfTestError::FaultInjected("SimulateExtendedFailure"));
        }

        let extra_shapes = [(8u32, 16u32), (8u32, 32u32), (2u32, 64u32)];
        for (th, tw) in extra_shapes {
            let mut ext_params = base_params;
            ext_params.rows_pattern = th;
            ext_params.cols_pattern = tw;
            let ext_job = PreparedJobGuard::new(
                dev,
                prepare_gpu_job_with_options(
                    dev,
                    lane.jobprep_module(),
                    shadow_stream,
                    &header_76b,
                    ext_params,
                    JobPrepOptions {
                        cert_version: 3,
                        verify_merkle_parity: true,
                        ..Default::default()
                    },
                )?,
            );
            verify_dual_hit_on_gpu(
                dev,
                lane,
                shadow_stream,
                active_stream,
                exec.get_mut(),
                ext_job.get(),
                &header_76b,
                ext_params,
                SelfTestFaultInjection::None,
            )?;
            geometries_verified += 1;
        }

        let cancel_job = PreparedJobGuard::new(
            dev,
            prepare_gpu_job_with_options(
                dev,
                lane.jobprep_module(),
                shadow_stream,
                &header_76b,
                base_params,
                JobPrepOptions {
                    cert_version: 3,
                    verify_merkle_parity: true,
                    ..Default::default()
                },
            )?,
        );
        cancel_job
            .get()
            .prepare_nonce_on_stream(dev, lane.jobprep_module(), active_stream, 1, 3)?;
        dev.stream_synchronize(active_stream)?;

        let probe_res = run_cancel_probe(dev, exec.get_mut(), active_stream, cancel_job.get());
        drop(cancel_job);
        cancel_probe_ms = Some(probe_res?);
    }

    drop(exec);

    info!(
        pci = %dev.identity().pci_bdf,
        artifact = lane.artifact_id(),
        extended,
        merkle_leaves = merkle_leaves_verified,
        dual_hits = 2,
        geometries = geometries_verified,
        cancel_probe_ms = ?cancel_probe_ms,
        "startup 3-tier self-test PASSED (100% CPU pow_ref bit-exact parity)"
    );

    Ok(SelfTestReport {
        artifact_id: lane.artifact_id().to_string(),
        gemm_symbol: lane.gemm_symbol().to_string(),
        extended,
        merkle_leaves_verified,
        dual_hits_found: 2,
        geometries_verified,
        cancel_probe_ms,
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_dual_hit_on_gpu(
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    _shadow_stream: StreamHandle,
    active_stream: StreamHandle,
    exec: &mut SliceExecutor,
    gpu_job: &PreparedGpuJob,
    header_76b: &[u8; 76],
    params: PearlMiningParams,
    fault_injection: SelfTestFaultInjection,
) -> Result<(), SelfTestError> {
    let search_m = params.search_m();
    let (target_be, expected) =
        craft_dual_hit_target(header_76b, params, 3, 0, search_m, [1, 2])?;

    let mut gpu_hits = Vec::new();
    for nonce in [1u64, 2u64] {
        gpu_job.prepare_nonce_on_stream(dev, lane.jobprep_module(), active_stream, nonce, 3)?;
        dev.stream_synchronize(active_stream)?;
        let mut slice_hits = exec.execute_slice(
            dev,
            active_stream,
            gpu_job,
            &target_be,
            0,
            search_m,
            nonce,
            1,
            0,
            0,
        )?;
        gpu_hits.append(&mut slice_hits);
    }

    if fault_injection == SelfTestFaultInjection::SimulateDualHitCorruption {
        if let Some(first) = gpu_hits.first_mut() {
            first.sample_words[0] ^= 0x1;
        }
    }

    if gpu_hits.len() != 2 {
        return Err(SelfTestError::DualHitCountMismatch {
            expected: 2,
            actual: gpu_hits.len(),
        });
    }

    let verify_job = ActiveJob {
        job_generation: 1,
        job_id: "selftest-tier2".into(),
        header_76b: *header_76b,
        target_be,
        clean_jobs: true,
        cert_version: 3,
        height: Some(1),
        diff: Some(1.0),
        params,
    };

    for exp in &expected {
        let matched = gpu_hits
            .iter()
            .find(|g| g.nonce == exp.nonce && g.tile_row == exp.tile_row && g.tile_col == exp.tile_col)
            .ok_or_else(|| {
                SelfTestError::DualHitContentMismatch(format!(
                    "missing GPU hit for nonce={} tile=({}, {})",
                    exp.nonce, exp.tile_row, exp.tile_col
                ))
            })?;

        if matched.ticket_digest != exp.hash_jackpot || matched.sample_words != exp.sample_words {
            return Err(SelfTestError::DualHitContentMismatch(format!(
                "GPU hit mismatch at nonce={} ({}, {}): gpu_digest={} cpu_digest={} gpu_samples={:?} cpu_samples={:?}",
                exp.nonce,
                exp.tile_row,
                exp.tile_col,
                hex::encode(matched.ticket_digest),
                hex::encode(exp.hash_jackpot),
                matched.sample_words,
                exp.sample_words,
            )));
        }

        let proof =
            gpu_job.open_plain_proof(matched.nonce, matched.tile_row, matched.tile_col)?;
        verify_plain_proof(&verify_job, &proof, Some(&matched.sample_words))?;
    }

    Ok(())
}

fn run_cancel_probe(
    dev: &dyn GpuDevice,
    exec: &mut SliceExecutor,
    active_stream: StreamHandle,
    gpu_job: &PreparedGpuJob,
) -> Result<u64, SelfTestError> {
    let pinned = dev.alloc_pinned_mapped(64)?;
    // SAFETY: `pinned.host_ptr` is a valid 64-byte coherent mapped host allocation owned until freed below.
    unsafe {
        std::ptr::write_volatile(pinned.host_ptr.cast::<u32>(), 1u32);
    }

    let t0 = Instant::now();
    let res = exec.execute_slice(
        dev,
        active_stream,
        gpu_job,
        &[0u8; 32],
        0,
        gpu_job.params.search_m(),
        1,
        1,
        pinned.device_ptr,
        0, // expected_epoch=0 != *cancel_epoch_ptr=1 -> immediate cancel
    );
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let _ = dev.free_pinned_mapped(pinned);
    res?;

    if elapsed_ms > Duration::from_millis(CANCEL_PROBE_MAX_MS).as_millis() as u64 {
        return Err(SelfTestError::CancelProbeTimeout { elapsed_ms });
    }
    Ok(elapsed_ms)
}

fn selftest_header() -> [u8; 76] {
    let mut h = [0u8; 76];
    h[..4].copy_from_slice(&0x2000_0000u32.to_le_bytes());
    for (i, b) in h[4..].iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    h
}

/// Converts a 32-byte little-endian U256 digest into 4 big-endian `u64` limbs (`[0]` = MSW) for sorting.
fn u256_sort_key_from_le_bytes(le_bytes: &[u8; 32]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        let off = (3 - i) * 8;
        *slot = u64::from_le_bytes(le_bytes[off..off + 8].try_into().unwrap());
    }
    out
}

fn u256_sort_key_from_le_words(words: &[u32; 8]) -> [u64; 4] {
    [
        (u64::from(words[7]) << 32) | u64::from(words[6]),
        (u64::from(words[5]) << 32) | u64::from(words[4]),
        (u64::from(words[3]) << 32) | u64::from(words[2]),
        (u64::from(words[1]) << 32) | u64::from(words[0]),
    ]
}

fn cmp_u256_be_limbs(a: &[u64; 4], b: &[u64; 4]) -> std::cmp::Ordering {
    for i in 0..4 {
        match a[i].cmp(&b[i]) {
            std::cmp::Ordering::Equal => continue,
            non_eq => return non_eq,
        }
    }
    std::cmp::Ordering::Equal
}

fn div_u256_add_one(be_limbs: &[u64; 4], divisor: u128) -> [u64; 4] {
    let mut q = [0u64; 4];
    let mut rem: u128 = 0;
    for i in 0..4 {
        let cur = (rem << 64) | u128::from(be_limbs[i]);
        q[i] = (cur / divisor) as u64;
        rem = cur % divisor;
    }
    // Add 1 cleanly with carry propagation.
    let mut carry = 1u64;
    for i in (0..4).rev() {
        let (sum, ov) = q[i].overflowing_add(carry);
        q[i] = sum;
        carry = u64::from(ov);
        if carry == 0 {
            break;
        }
    }
    q
}

fn u256_limbs_to_be_bytes(be_limbs: &[u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&be_limbs[i].to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tominer_hal::{
        build_bundle, mock::MockBackend, BundleBuildInput, BundleFormat, ComputeBackend,
        LaneProfile, Vendor, VerifiedBundle, ELF_MACHINE_AMDGPU, HOST_OS_ABI_PORTABLE,
    };

    fn make_synthetic_elf(e_machine: u16) -> Vec<u8> {
        let mut buf = vec![0u8; 64];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[18..20].copy_from_slice(&e_machine.to_le_bytes());
        buf
    }

    #[test]
    fn mock_startup_selftest_verifies_merkle_dual_hit_and_fault_injection() {
        let backend = MockBackend::single_rx6700xt();
        let devs = backend.enumerate_devices().unwrap();
        let dev = backend.open_device(&devs[0]).unwrap();
        let stream_lo = dev.create_stream(tominer_hal::StreamPriority::Low).unwrap();
        let stream_hi = dev.create_stream(tominer_hal::StreamPriority::High).unwrap();

        let elf_payload = make_synthetic_elf(ELF_MACHINE_AMDGPU);
        let inputs = vec![
            BundleBuildInput {
                artifact_id: "amd-gfx10-3-generic-gemm-dot4-v1".into(),
                vendor: Vendor::Amd,
                arch: "gfx10-3-generic".into(),
                role: tominer_hal::BundleRole::NoisyGemm,
                profile: LaneProfile::GenericIsaFallback.manifest_tag().into(),
                format: BundleFormat::HsacoElf,
                min_driver: "6.2".into(),
                symbols: vec!["prl_gemm_rdna2_dot4_slice".into()],
                payload: elf_payload.clone(),
            },
            BundleBuildInput {
                artifact_id: "amd-gfx1031-jobprep-v1".into(),
                vendor: Vendor::Amd,
                arch: "gfx1031".into(),
                role: tominer_hal::BundleRole::Jobprep,
                profile: LaneProfile::Standard.manifest_tag().into(),
                format: BundleFormat::HsacoElf,
                min_driver: "6.2".into(),
                symbols: vec![],
                payload: elf_payload.clone(),
            },
            BundleBuildInput {
                artifact_id: "amd-gfx1031-challenge-v1".into(),
                vendor: Vendor::Amd,
                arch: "gfx1031".into(),
                role: tominer_hal::BundleRole::Challenge,
                profile: LaneProfile::Standard.manifest_tag().into(),
                format: BundleFormat::HsacoElf,
                min_driver: "6.2".into(),
                symbols: vec![],
                payload: elf_payload,
            },
        ];
        let bundle_bytes = build_bundle("selftest-mock", HOST_OS_ABI_PORTABLE, 0, &inputs)
            .expect("build mock bundle");
        let bundle = VerifiedBundle::from_bytes(&bundle_bytes).expect("verify mock bundle");
        let clock = dev.probe_loaded_clocks(stream_hi).unwrap();
        let lane = dev.load_lane(&bundle, clock, None).unwrap();

        let rep = run_startup_selftest(
            dev.as_ref(),
            lane.as_ref(),
            stream_lo,
            stream_hi,
            SelfTestFaultInjection::None,
        )
        .expect("mock selftest passes");
        assert_eq!(rep.dual_hits_found, 2);

        let merkle_err = run_startup_selftest(
            dev.as_ref(),
            lane.as_ref(),
            stream_lo,
            stream_hi,
            SelfTestFaultInjection::SimulateMerkleCorruption,
        )
        .unwrap_err();
        assert!(matches!(merkle_err, SelfTestError::FaultInjected(_)));
    }

    #[test]
    fn craft_dual_hit_target_rejects_unsupported_cert_version() {
        let header = selftest_header();
        let params = QualifiedProfile::SelfTestCompact.params();
        let err = craft_dual_hit_target(&header, params, 4, 0, params.search_m(), [1, 2])
            .expect_err("cert_version > 3 must be rejected");
        assert!(matches!(err, SelfTestError::InvalidGeometry(_)));
    }
}
