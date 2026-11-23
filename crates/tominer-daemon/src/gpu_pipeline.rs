//! Async 2-slot ping-pong GPU execution pipeline with pre-captured CUDA/HIP Graphs,
//! `AdaptiveEventSync`, `150 ms` target adaptive batch/chunk tuning, `compact128` CUDA dispatch,
//! RDNA2 rank-128 basis-gather dispatch, and dense macro-tiled fallback (`P0-1`, `P0-2`, `P0-4`, `P1-1`).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use tominer_core::protocol::{ActiveJob, PearlMiningConfig, PearlMiningParams};
use tominer_core::types::{ActiveGeometrySnapshot, GpuExtendedTelemetry, IterProfileSnapshot};
use tominer_hal::hip::{
    launch_hip_basis_slice, launch_hip_gen_basis_b, launch_hip_gen_pairs, launch_hip_seeds_pack_a,
    rdna2_basis_macro_tile_dims, HipBasisSliceArgs, HIP_SYMBOL_GEN_BASIS_B,
    HIP_SYMBOL_RDNA2_BASIS_SLICE,
};
use tominer_hal::{
    CompiledLane, DeviceBuf, EventHandle, EventSync, FunctionHandle, GpuArch, GpuDevice, HalError,
    HitRecord, LaunchDims, ModuleHandle, PingPongGraphs, PinnedBuf, StreamHandle, SyncPolicy,
};
use tominer_pearl::{
    compute_header_hash, estimate_vram_bytes, penalized_target_bound_le,
    prepare_gpu_job_with_options, select_auto_geometry, validate_compact128_geometry,
    Compact128BufferLayout, FrozenNonceFrame, GpuHashrateMeter, GpuMeterSnapshot, JobPrepError,
    JobPrepOptions, PreparedGpuJob, SelfTestError, COMPACT128_CTA_SMEM_BYTES,
    VRAM_GUARD_HEADROOM_BYTES,
};
use tracing::{debug, info, warn};

/// Default per-slot hit ring capacity (`64` x `96 B` = `6 KiB`).
pub const PIPELINE_HIT_RING_CAP: u32 = 64;

/// Target GPU step duration (`150 ms`) balancing saturation against `< 200 ms` cancel latency.
#[allow(dead_code)]
pub const ADAPTIVE_TARGET_STEP_MS: f64 = 150.0;
/// Step durations strictly below `75 ms` double batch size / merge chunks.
pub const ADAPTIVE_DOUBLE_THRESH_MS: f64 = 75.0;
/// Step durations at or above `180 ms` halve batch size / split chunks.
pub const ADAPTIVE_HALVE_THRESH_MS: f64 = 180.0;
/// Maximum power-of-2 batch size for `compact128` (`1..=64`).
pub const ADAPTIVE_MAX_BATCH: u32 = 64;

/// Selected active dispatch backend for the current job geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveDispatchMode {
    /// NVIDIA `sm_86`/`sm_89`/`sm_120` rank-128 basis-resident `compact128` (`128x384`, `96 KiB` SMEM).
    CudaCompact128,
    /// AMD RDNA2 (`gfx103x`) rank-128 basis-gather (`prl_gemm_rdna2_dot4_basis_slice`).
    HipRdna2Basis,
    /// Universal dense macro-tiled CUDA/HIP/Mock dispatch.
    DenseMacroTile,
}

impl ActiveDispatchMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CudaCompact128 => "compact128",
            Self::HipRdna2Basis => "rdna2-basis",
            Self::DenseMacroTile => "dense-macro",
        }
    }
}

/// Resolved effective job geometry & dispatch mode after `vram-guard` auto-geometry selection.
#[derive(Debug, Clone)]
pub struct ResolvedJobDispatch {
    pub config: PearlMiningConfig,
    pub mode: ActiveDispatchMode,
    pub auto_selected: bool,
}

/// Resolves the effective geometry and dispatch mode for `pool_job` on a GPU.
///
/// When the pool has not pushed explicit `pearl.set_mining_params` (`params == default_arch()`),
/// invokes `select_auto_geometry(arch, free_vram_bytes, vram_budget_mib, has_basis_or_compact)`
/// (`P0-2`, `vram-guard`).
pub fn resolve_job_dispatch(
    arch: GpuArch,
    free_vram_bytes: u64,
    vram_budget_mib: Option<u64>,
    has_compact128: bool,
    supports_rdna2_basis: bool,
    pool_job: &ActiveJob,
) -> ResolvedJobDispatch {
    let pool_explicit = pool_job.params != PearlMiningParams::default_arch();
    let effective_budget = effective_budget(free_vram_bytes, vram_budget_mib);

    if !pool_explicit {
        let basis_capable = has_compact128 || supports_rdna2_basis;
        let auto = select_auto_geometry(arch, free_vram_bytes, vram_budget_mib, basis_capable);
        let p = auto.config.params;

        if has_compact128
            && auto.compact128
            && auto.config.rows_pattern_spec.is_some()
            && auto.config.cols_pattern_spec.is_some()
            && p.search_m() >= 128
            && p.search_m() % 128 == 0
            && p.n >= 384
            && p.n % 384 == 0
            && p.k >= 2048
            && p.k % 128 == 0
        {
            return ResolvedJobDispatch {
                config: auto.config,
                mode: ActiveDispatchMode::CudaCompact128,
                auto_selected: true,
            };
        }

        if supports_rdna2_basis
            && p.rank == 128
            && rdna2_basis_macro_tile_dims(p.rows_pattern, p.cols_pattern).is_some()
        {
            return ResolvedJobDispatch {
                config: auto.config,
                mode: ActiveDispatchMode::HipRdna2Basis,
                auto_selected: true,
            };
        }

        return ResolvedJobDispatch {
            config: auto.config,
            mode: ActiveDispatchMode::DenseMacroTile,
            auto_selected: true,
        };
    }

    // Pool pushed explicit `pearl.set_mining_params`: preserve exact `(m, n, k, rank, h, w)`.
    let p = pool_job.params;
    if has_compact128
        && p.is_16x12()
        && p.rank == 128
        && p.search_m() >= 128
        && p.search_m() % 128 == 0
        && p.n >= 384
        && p.n % 384 == 0
        && p.k >= 2048
        && p.k % 128 == 0
    {
        return ResolvedJobDispatch {
            config: PearlMiningConfig::with_strided_16x12(p),
            mode: ActiveDispatchMode::CudaCompact128,
            auto_selected: false,
        };
    }

    if supports_rdna2_basis
        && p.rank == 128
        && rdna2_basis_macro_tile_dims(p.rows_pattern, p.cols_pattern).is_some()
    {
        let dense_vram = estimate_vram_bytes(&p, false);
        let u_b_bytes = (p.n as u64).saturating_mul(128);
        let fits_infinity_cache = u_b_bytes <= 96 * 1024 * 1024;
        if fits_infinity_cache && (dense_vram > effective_budget || p.n >= 32_768 || p.k >= 4_096) {
            return ResolvedJobDispatch {
                config: PearlMiningConfig::from_params(p),
                mode: ActiveDispatchMode::HipRdna2Basis,
                auto_selected: false,
            };
        }
    }

    ResolvedJobDispatch {
        config: PearlMiningConfig::from_params(p),
        mode: ActiveDispatchMode::DenseMacroTile,
        auto_selected: false,
    }
}

const fn effective_budget(free_vram_bytes: u64, vram_budget_mib: Option<u64>) -> u64 {
    let after_headroom = free_vram_bytes.saturating_sub(VRAM_GUARD_HEADROOM_BYTES);
    match vram_budget_mib {
        Some(mib) => {
            let cap = mib.saturating_mul(1024 * 1024);
            if after_headroom < cap {
                after_headroom
            } else {
                cap
            }
        }
        None => after_headroom,
    }
}

/// `150 ms` target adaptive batch & chunk tuner (`batch = 1..=64` power-of-2; `< 75 ms` double,
/// `>= 180 ms` halve) (`P0-4`).
#[derive(Debug, Clone)]
pub struct AdaptiveBatchTuner {
    batch_exp: u32,
    max_batch_exp: u32,
    /// Exact ascending divisors of `total_n_blks` for compact128 chunk splitting.
    chunk_divisors: Vec<u32>,
    chunk_div_idx: usize,
    /// For single-nonce row-sliced modes (RDNA2 basis-gather / dense): row slice tuning.
    row_sliced: bool,
    search_m: u32,
    min_rows: u32,
    slice_rows: u32,
}

impl AdaptiveBatchTuner {
    /// Creates a tuner for `compact128` (`batch = 1..=max_batch` power-of-2, chunked by N-blocks).
    pub fn for_compact128(total_n_blks: u32, max_batch: u32) -> Self {
        let clamped_max = max_batch.clamp(1, ADAPTIVE_MAX_BATCH);
        let max_batch_exp = (31 - clamped_max.leading_zeros()).min(6);
        let divs = compute_divisors(total_n_blks.max(1));
        Self {
            batch_exp: 0,
            max_batch_exp,
            chunk_divisors: divs,
            chunk_div_idx: 0,
            row_sliced: false,
            search_m: 0,
            min_rows: 1,
            slice_rows: 1,
        }
    }

    /// Advances the initial N-chunk divisor to the first exact divisor `>= min_chunks`
    /// (prevents > 2 s Windows WDDM TDR timeouts on step 0 for mid-range GPUs).
    pub fn with_initial_min_chunks(mut self, min_chunks: u32) -> Self {
        if !self.row_sliced && min_chunks > 1 {
            if let Some(idx) = self.chunk_divisors.iter().position(|&d| d >= min_chunks) {
                self.chunk_div_idx = idx;
            }
        }
        self
    }

    /// Creates a tuner for row-sliced single-nonce dispatch (RDNA2 basis-gather / dense macro-tile).
    pub fn for_row_sliced(search_m: u32, min_rows: u32, initial_rows: u32) -> Self {
        let min_r = min_rows.max(1).min(search_m.max(1));
        let init_aligned = ((initial_rows.max(min_r).min(search_m.max(min_r))) / min_r) * min_r;
        Self {
            batch_exp: 0,
            max_batch_exp: 0,
            chunk_divisors: vec![1],
            chunk_div_idx: 0,
            row_sliced: true,
            search_m: search_m.max(min_r),
            min_rows: min_r,
            slice_rows: init_aligned.max(min_r),
        }
    }

    /// Current power-of-2 nonce batch size (`1..=64`).
    pub const fn batch_size(&self) -> u32 {
        1u32 << self.batch_exp
    }

    /// Current number of N-chunk steps per batch (`>= 1`, always divides `total_n_blks`).
    pub fn chunk_steps(&self) -> u32 {
        self.chunk_divisors
            .get(self.chunk_div_idx)
            .copied()
            .unwrap_or(1)
    }

    /// Current row slice height for row-sliced modes (`min_rows..=search_m`).
    pub const fn slice_rows(&self) -> u32 {
        self.slice_rows
    }

    /// Number of row chunks per nonce for row-sliced modes.
    pub fn row_chunk_count(&self) -> usize {
        if self.row_sliced {
            self.search_m.div_ceil(self.slice_rows.max(1)).max(1) as usize
        } else {
            self.chunk_steps() as usize
        }
    }

    /// Feeds one observed GPU step duration (`ms`). Returns `true` if batch or chunking changed.
    pub fn observe_step_ms(&mut self, step_ms: f64) -> bool {
        if !step_ms.is_finite() || step_ms <= 0.0 {
            return false;
        }
        if self.row_sliced {
            if step_ms < ADAPTIVE_DOUBLE_THRESH_MS && self.slice_rows < self.search_m {
                let next = (self.slice_rows.saturating_mul(2)).min(self.search_m);
                let aligned = ((next / self.min_rows) * self.min_rows).max(self.min_rows);
                if aligned > self.slice_rows {
                    self.slice_rows = aligned;
                    return true;
                }
            } else if step_ms >= ADAPTIVE_HALVE_THRESH_MS && self.slice_rows > self.min_rows {
                let next = (self.slice_rows / 2).max(self.min_rows);
                let aligned = ((next / self.min_rows) * self.min_rows).max(self.min_rows);
                if aligned < self.slice_rows {
                    self.slice_rows = aligned;
                    return true;
                }
            }
            return false;
        }

        // Compact128 mode: prefer merging N-chunks before doubling batch; halve batch before splitting N-chunks.
        if step_ms < ADAPTIVE_DOUBLE_THRESH_MS {
            if self.chunk_div_idx > 0 {
                self.chunk_div_idx -= 1;
                return true;
            }
            if self.batch_exp < self.max_batch_exp {
                self.batch_exp += 1;
                return true;
            }
        } else if step_ms >= ADAPTIVE_HALVE_THRESH_MS {
            if self.batch_exp > 0 {
                self.batch_exp -= 1;
                return true;
            }
            if self.chunk_div_idx + 1 < self.chunk_divisors.len() {
                self.chunk_div_idx += 1;
                return true;
            }
        }
        false
    }
}

fn compute_divisors(n: u32) -> Vec<u32> {
    let mut small = Vec::new();
    let mut large = Vec::new();
    let mut d = 1u32;
    while (d as u64) * (d as u64) <= (n as u64) {
        if n % d == 0 {
            small.push(d);
            let q = n / d;
            if q != d {
                large.push(q);
            }
        }
        d += 1;
    }
    large.reverse();
    small.extend(large);
    // Keep a bounded practical set of chunk counts (<= 64 chunks per nonce).
    small.retain(|&v| v <= 64);
    if small.is_empty() {
        small.push(1);
    }
    small
}

/// Output of one completed ping-pong pipeline step.
pub struct PipelineStepOutput {
    pub hits: Vec<HitRecord>,
    pub meter_snapshot: GpuMeterSnapshot,
    pub extended_telemetry: GpuExtendedTelemetry,
    pub cancelled: bool,
    pub step_elapsed: Duration,
}

struct CompactSlotBufs {
    batch_cap: u32,
    u_a_buf: DeviceBuf,
    pairs_a_buf: DeviceBuf,
    schedule_joint_buf: DeviceBuf,
    seeds_a_dev: DeviceBuf,
    nonces_dev: DeviceBuf,
    seeds_a_pinned: PinnedBuf,
    nonces_pinned: PinnedBuf,
    hit_ring_buf: DeviceBuf,
    hit_count_buf: DeviceBuf,
    hit_staging: Vec<u8>,
    prep_done: EventHandle,
}

impl CompactSlotBufs {
    fn alloc(
        dev: &dyn GpuDevice,
        params: &PearlMiningParams,
        batch_cap: u32,
    ) -> Result<Self, HalError> {
        let layout = Compact128BufferLayout::compute(params, batch_cap)
            .map_err(|e| HalError::InvalidArg(e.to_string()))?;
        let ring_bytes = (PIPELINE_HIT_RING_CAP as usize) * std::mem::size_of::<HitRecord>();
        let seeds_bytes = (batch_cap as usize) * 32;
        let nonces_bytes = (batch_cap as usize) * 8;

        let u_a_buf = dev.alloc_device(layout.u_a_bytes.max(64), 256)?;
        let pairs_a_buf = dev.alloc_device(layout.pairs_a_bytes.max(64) + 64, 64)?;
        let schedule_joint_buf = dev.alloc_device(layout.schedule_joint_bytes.max(64), 256)?;
        let seeds_a_dev = dev.alloc_device(seeds_bytes.max(64), 64)?;
        let nonces_dev = dev.alloc_device(nonces_bytes.max(64), 64)?;
        let seeds_a_pinned = dev.alloc_pinned_mapped(seeds_bytes.max(64))?;
        let nonces_pinned = dev.alloc_pinned_mapped(nonces_bytes.max(64))?;
        let hit_ring_buf = dev.alloc_device(ring_bytes, 256)?;
        let hit_count_buf = dev.alloc_device(4, 64)?;
        let prep_done = dev.create_event(false)?;

        Ok(Self {
            batch_cap,
            u_a_buf,
            pairs_a_buf,
            schedule_joint_buf,
            seeds_a_dev,
            nonces_dev,
            seeds_a_pinned,
            nonces_pinned,
            hit_ring_buf,
            hit_count_buf,
            hit_staging: vec![0u8; ring_bytes],
            prep_done,
        })
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let _ = dev.destroy_event(self.prep_done);
        let _ = dev.free_device(self.hit_count_buf);
        let _ = dev.free_device(self.hit_ring_buf);
        let _ = dev.free_pinned_mapped(self.nonces_pinned);
        let _ = dev.free_pinned_mapped(self.seeds_a_pinned);
        let _ = dev.free_device(self.nonces_dev);
        let _ = dev.free_device(self.seeds_a_dev);
        let _ = dev.free_device(self.schedule_joint_buf);
        let _ = dev.free_device(self.pairs_a_buf);
        let _ = dev.free_device(self.u_a_buf);
    }
}

struct Compact128JobState {
    fn_basis_b: FunctionHandle,
    fn_pairs_b: FunctionHandle,
    fn_schedule_b: FunctionHandle,
    fn_basis_a: FunctionHandle,
    fn_pairs_a: FunctionHandle,
    fn_schedule_joint: FunctionHandle,
    fn_gemm_jackpot: FunctionHandle,
    b_seed_buf: DeviceBuf,
    bound_le_buf: DeviceBuf,
    u_b_buf: DeviceBuf,
    pairs_b_buf: DeviceBuf,
    schedule_b_buf: DeviceBuf,
    slots: [CompactSlotBufs; 2],
    compute_units: u32,
}

impl Compact128JobState {
    fn new(
        dev: &dyn GpuDevice,
        compact_mod: ModuleHandle,
        shadow_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
        initial_batch_cap: u32,
    ) -> Result<Self, SelfTestError> {
        validate_compact128_geometry(&gpu_job.config, &gpu_job.params)?;
        let p = gpu_job.params;
        let layout = Compact128BufferLayout::compute(&p, 1)?;

        let fn_basis_b = dev.get_function(compact_mod, "prl_compact_basis_b")?;
        let fn_pairs_b = dev.get_function(compact_mod, "prl_compact_pairs_b")?;
        let fn_schedule_b = dev.get_function(compact_mod, "prl_compact_schedule_b")?;
        let fn_basis_a = dev.get_function(compact_mod, "prl_compact_basis_a")?;
        let fn_pairs_a = dev.get_function(compact_mod, "prl_compact_pairs_a")?;
        let fn_schedule_joint = dev.get_function(compact_mod, "prl_compact_schedule_joint")?;
        let fn_gemm_jackpot = dev.get_function(compact_mod, "prl_compact_gemm_jackpot")?;

        let b_seed_buf = dev.alloc_device(32, 64)?;
        let bound_le_buf = dev.alloc_device(32, 64)?;
        let u_b_buf = dev.alloc_device(layout.u_b_bytes.max(64), 256)?;
        // +64 B zeroed tail matches `pairs_a_buf` for branchless final-stage lookahead.
        let pairs_b_buf = dev.alloc_device(layout.pairs_b_bytes.max(64) + 64, 64)?;
        let schedule_b_buf = dev.alloc_device(layout.schedule_b_bytes.max(64), 64)?;

        let slot0 = CompactSlotBufs::alloc(dev, &p, initial_batch_cap)?;
        let slot1 = CompactSlotBufs::alloc(dev, &p, initial_batch_cap)?;

        let state = Self {
            fn_basis_b,
            fn_pairs_b,
            fn_schedule_b,
            fn_basis_a,
            fn_pairs_a,
            fn_schedule_joint,
            fn_gemm_jackpot,
            b_seed_buf,
            bound_le_buf,
            u_b_buf,
            pairs_b_buf,
            schedule_b_buf,
            slots: [slot0, slot1],
            compute_units: dev.identity().compute_units.max(1),
        };

        state.upload_bound(dev, shadow_stream, gpu_job, target_be)?;
        if !is_mock_dev(dev) {
            dev.memcpy_htod_async(state.b_seed_buf, &gpu_job.b_noise_seed, shadow_stream)?;
            // 1. prl_compact_basis_b(b_seed, n, u_b)
            {
                let mut a_seed = state.b_seed_buf.ptr;
                let mut a_n = p.n;
                let mut a_ub = state.u_b_buf.ptr;
                let mut args: [*mut c_void; 3] = [
                    (&mut a_seed as *mut u64).cast(),
                    (&mut a_n as *mut u32).cast(),
                    (&mut a_ub as *mut u64).cast(),
                ];
                let dims = LaunchDims::linear((p.n / 384).max(1), 256);
                // SAFETY: `args` strictly matches `prl_compact_basis_b(const u32*, u32, i8*)`.
                unsafe { dev.launch_kernel(state.fn_basis_b, dims, 0, shadow_stream, &mut args)? };
            }
            // 2. prl_compact_pairs_b(b_seed, k, pairs_b)
            {
                let mut a_seed = state.b_seed_buf.ptr;
                let mut a_k = p.k;
                let mut a_pb = state.pairs_b_buf.ptr;
                let mut args: [*mut c_void; 3] = [
                    (&mut a_seed as *mut u64).cast(),
                    (&mut a_k as *mut u32).cast(),
                    (&mut a_pb as *mut u64).cast(),
                ];
                let dims = LaunchDims::linear(p.k.div_ceil(8).div_ceil(128).max(1), 128);
                // SAFETY: `args` strictly matches `prl_compact_pairs_b(const u32*, u32, u16*)`.
                unsafe { dev.launch_kernel(state.fn_pairs_b, dims, 0, shadow_stream, &mut args)? };
            }
            // 3. prl_compact_schedule_b(pairs_b, k, schedule_b)
            {
                let mut a_pb = state.pairs_b_buf.ptr;
                let mut a_k = p.k;
                let mut a_sb = state.schedule_b_buf.ptr;
                let mut args: [*mut c_void; 3] = [
                    (&mut a_pb as *mut u64).cast(),
                    (&mut a_k as *mut u32).cast(),
                    (&mut a_sb as *mut u64).cast(),
                ];
                let dims = LaunchDims::linear((p.k / 128).max(1), 128);
                // SAFETY: `args` strictly matches `prl_compact_schedule_b(const u16*, u32, u32*)`.
                unsafe {
                    dev.launch_kernel(state.fn_schedule_b, dims, 0, shadow_stream, &mut args)?
                };
            }
            dev.stream_synchronize(shadow_stream)?;
        }

        Ok(state)
    }

    fn upload_bound(
        &self,
        dev: &dyn GpuDevice,
        stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
    ) -> Result<(), SelfTestError> {
        let bound_le = penalized_target_bound_le(target_be, &gpu_job.config).ok_or_else(|| {
            SelfTestError::InvalidGeometry("penalized target bound overflow".into())
        })?;
        let mut bound_bytes = [0u8; 32];
        for (i, &w) in bound_le.iter().enumerate() {
            bound_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        dev.memcpy_htod_async(self.bound_le_buf, &bound_bytes, stream)?;
        Ok(())
    }

    fn ensure_slot_capacity(
        &mut self,
        dev: &dyn GpuDevice,
        params: &PearlMiningParams,
        needed_batch: u32,
    ) -> Result<bool, HalError> {
        if self.slots[0].batch_cap >= needed_batch && self.slots[1].batch_cap >= needed_batch {
            return Ok(false);
        }
        let new_cap = needed_batch.next_power_of_two().min(ADAPTIVE_MAX_BATCH);
        let new0 = CompactSlotBufs::alloc(dev, params, new_cap)?;
        let new1 = match CompactSlotBufs::alloc(dev, params, new_cap) {
            Ok(s) => s,
            Err(e) => {
                new0.free_all(dev);
                return Err(e);
            }
        };
        let old0 = std::mem::replace(&mut self.slots[0], new0);
        let old1 = std::mem::replace(&mut self.slots[1], new1);
        old0.free_all(dev);
        old1.free_all(dev);
        Ok(true)
    }

    fn enqueue_prep(
        &self,
        dev: &dyn GpuDevice,
        shadow_stream: StreamHandle,
        slot: usize,
        gpu_job: &PreparedGpuJob,
        cert_version: u32,
        nonces: &[u64],
    ) -> Result<(), SelfTestError> {
        let s = &self.slots[slot & 1];
        let batch = nonces.len() as u32;
        let p = gpu_job.params;
        let search_m = p.search_m();

        let seed_bytes = (nonces.len()) * 32;
        let nonce_bytes = (nonces.len()) * 8;
        // SAFETY: `seeds_a_pinned` and `nonces_pinned` were allocated with `batch_cap >= batch`
        // bytes and are exclusively accessed by this GPU thread while `slot` is idle.
        let (seed_slice, nonce_slice) = unsafe {
            let ss = std::slice::from_raw_parts_mut(s.seeds_a_pinned.host_ptr, seed_bytes);
            let ns = std::slice::from_raw_parts_mut(s.nonces_pinned.host_ptr, nonce_bytes);
            (ss, ns)
        };

        for (i, &nonce) in nonces.iter().enumerate() {
            let a_seed = gpu_job.compute_nonce_seed(nonce, cert_version)?;
            seed_slice[i * 32..(i + 1) * 32].copy_from_slice(&a_seed);
            nonce_slice[i * 8..(i + 1) * 8].copy_from_slice(&nonce.to_le_bytes());
        }

        if !is_mock_dev(dev) {
            dev.memcpy_htod_async(s.seeds_a_dev, seed_slice, shadow_stream)?;
            dev.memcpy_htod_async(s.nonces_dev, nonce_slice, shadow_stream)?;

            // prl_compact_basis_a(seeds, search_m, batch, u_a)
            {
                let mut a_seeds = s.seeds_a_dev.ptr;
                let mut a_sm = search_m;
                let mut a_b = batch;
                let mut a_ua = s.u_a_buf.ptr;
                let mut args: [*mut c_void; 4] = [
                    (&mut a_seeds as *mut u64).cast(),
                    (&mut a_sm as *mut u32).cast(),
                    (&mut a_b as *mut u32).cast(),
                    (&mut a_ua as *mut u64).cast(),
                ];
                let dims = LaunchDims::grid_2d((search_m / 128).max(1), batch, 256, 1);
                // SAFETY: `args` strictly matches `prl_compact_basis_a`.
                unsafe { dev.launch_kernel(self.fn_basis_a, dims, 0, shadow_stream, &mut args)? };
            }
            // prl_compact_pairs_a(seeds, k, batch, pairs_a)
            {
                let mut a_seeds = s.seeds_a_dev.ptr;
                let mut a_k = p.k;
                let mut a_b = batch;
                let mut a_pa = s.pairs_a_buf.ptr;
                let mut args: [*mut c_void; 4] = [
                    (&mut a_seeds as *mut u64).cast(),
                    (&mut a_k as *mut u32).cast(),
                    (&mut a_b as *mut u32).cast(),
                    (&mut a_pa as *mut u64).cast(),
                ];
                let dims = LaunchDims::grid_2d(p.k.div_ceil(8).div_ceil(128).max(1), batch, 128, 1);
                // SAFETY: `args` strictly matches `prl_compact_pairs_a`.
                unsafe { dev.launch_kernel(self.fn_pairs_a, dims, 0, shadow_stream, &mut args)? };
            }
            // prl_compact_schedule_joint(pairs_a, schedule_b, k, batch, out_schedule_joint)
            {
                let mut a_pa = s.pairs_a_buf.ptr;
                let mut a_sb = self.schedule_b_buf.ptr;
                let mut a_k = p.k;
                let mut a_b = batch;
                let mut a_sj = s.schedule_joint_buf.ptr;
                let mut args: [*mut c_void; 5] = [
                    (&mut a_pa as *mut u64).cast(),
                    (&mut a_sb as *mut u64).cast(),
                    (&mut a_k as *mut u32).cast(),
                    (&mut a_b as *mut u32).cast(),
                    (&mut a_sj as *mut u64).cast(),
                ];
                let dims = LaunchDims::grid_2d((p.k / 128).max(1), batch, 128, 1);
                // SAFETY: `args` strictly matches `prl_compact_schedule_joint(const u16*, const u32*, u32, u32, uint2*)`.
                unsafe {
                    dev.launch_kernel(self.fn_schedule_joint, dims, 0, shadow_stream, &mut args)?
                };
            }
        }
        dev.event_record(s.prep_done, shadow_stream)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_chunk_ops(
        &self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        slot: usize,
        params: &PearlMiningParams,
        n_blk_start: u32,
        n_blk_count: u32,
        batch_size: u32,
        job_gen: u64,
        cancel_ptr: u64,
        expected_epoch: u32,
    ) -> Result<(), HalError> {
        let s = &self.slots[slot & 1];
        dev.memset_d32_async(s.hit_count_buf, 0, 1, active_stream)?;
        if is_mock_dev(dev) {
            return Ok(());
        }
        let search_m = params.search_m();
        let m_blk_count = (search_m / 128).max(1);
        let total_work = batch_size
            .saturating_mul(m_blk_count)
            .saturating_mul(n_blk_count)
            .max(1);
        let grid_x = total_work.min(self.compute_units.max(1));
        let dims = LaunchDims::linear(grid_x, 256);

        let mut a_ua = s.u_a_buf.ptr;
        let mut a_ub = self.u_b_buf.ptr;
        let mut a_pa = s.schedule_joint_buf.ptr;
        let mut a_pb = self.pairs_b_buf.ptr;
        let mut a_seeds = s.seeds_a_dev.ptr;
        let mut a_bound = self.bound_le_buf.ptr;
        let mut a_nonces = s.nonces_dev.ptr;
        let mut a_sm = search_m;
        let mut a_n = params.n;
        let mut a_k = params.k;
        let mut a_mstart = 0u32;
        let mut a_mcount = m_blk_count;
        let mut a_nstart = n_blk_start;
        let mut a_ncount = n_blk_count;
        let mut a_batch = batch_size;
        let mut a_jgen = job_gen;
        let mut a_cptr = cancel_ptr;
        let mut a_cepoch = expected_epoch;
        let mut a_ring = s.hit_ring_buf.ptr;
        let mut a_hcnt = s.hit_count_buf.ptr;
        let mut a_hcap = PIPELINE_HIT_RING_CAP;

        let mut args: [*mut c_void; 21] = [
            (&mut a_ua as *mut u64).cast(),
            (&mut a_ub as *mut u64).cast(),
            (&mut a_pa as *mut u64).cast(),
            (&mut a_pb as *mut u64).cast(),
            (&mut a_seeds as *mut u64).cast(),
            (&mut a_bound as *mut u64).cast(),
            (&mut a_nonces as *mut u64).cast(),
            (&mut a_sm as *mut u32).cast(),
            (&mut a_n as *mut u32).cast(),
            (&mut a_k as *mut u32).cast(),
            (&mut a_mstart as *mut u32).cast(),
            (&mut a_mcount as *mut u32).cast(),
            (&mut a_nstart as *mut u32).cast(),
            (&mut a_ncount as *mut u32).cast(),
            (&mut a_batch as *mut u32).cast(),
            (&mut a_jgen as *mut u64).cast(),
            (&mut a_cptr as *mut u64).cast(),
            (&mut a_cepoch as *mut u32).cast(),
            (&mut a_ring as *mut u64).cast(),
            (&mut a_hcnt as *mut u64).cast(),
            (&mut a_hcap as *mut u32).cast(),
        ];

        // SAFETY: `args` strictly matches the 21-parameter C ABI of `prl_compact_gemm_jackpot`
        // with `COMPACT128_CTA_SMEM_BYTES` (`98,432 B`) dynamic SMEM.
        unsafe {
            dev.launch_kernel(
                self.fn_gemm_jackpot,
                dims,
                COMPACT128_CTA_SMEM_BYTES as u32,
                active_stream,
                &mut args,
            )
        }
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let [s0, s1] = self.slots;
        s0.free_all(dev);
        s1.free_all(dev);
        let _ = dev.free_device(self.schedule_b_buf);
        let _ = dev.free_device(self.pairs_b_buf);
        let _ = dev.free_device(self.u_b_buf);
        let _ = dev.free_device(self.bound_le_buf);
        let _ = dev.free_device(self.b_seed_buf);
    }
}

struct Rdna2BasisSlotBufs {
    seed_a_dev: DeviceBuf,
    seed_a_pinned: PinnedBuf,
    basis_a_buf: DeviceBuf,
    pairs_a_buf: DeviceBuf,
    hit_ring_buf: DeviceBuf,
    hit_count_buf: DeviceBuf,
    hit_staging: Vec<u8>,
    prep_done: EventHandle,
}

impl Rdna2BasisSlotBufs {
    fn alloc(dev: &dyn GpuDevice, params: &PearlMiningParams) -> Result<Self, HalError> {
        let ring_bytes = (PIPELINE_HIT_RING_CAP as usize) * std::mem::size_of::<HitRecord>();
        let basis_a_bytes = (params.search_m() as usize) * (params.rank as usize);
        let pairs_a_bytes = (params.k as usize) * 2;
        Ok(Self {
            seed_a_dev: dev.alloc_device(32, 64)?,
            seed_a_pinned: dev.alloc_pinned_mapped(64)?,
            basis_a_buf: dev.alloc_device(basis_a_bytes.max(64), 256)?,
            pairs_a_buf: dev.alloc_device(pairs_a_bytes.max(64), 64)?,
            hit_ring_buf: dev.alloc_device(ring_bytes, 256)?,
            hit_count_buf: dev.alloc_device(4, 64)?,
            hit_staging: vec![0u8; ring_bytes],
            prep_done: dev.create_event(false)?,
        })
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let _ = dev.destroy_event(self.prep_done);
        let _ = dev.free_device(self.hit_count_buf);
        let _ = dev.free_device(self.hit_ring_buf);
        let _ = dev.free_device(self.pairs_a_buf);
        let _ = dev.free_device(self.basis_a_buf);
        let _ = dev.free_pinned_mapped(self.seed_a_pinned);
        let _ = dev.free_device(self.seed_a_dev);
    }
}

struct Rdna2BasisJobState {
    basis_fn: FunctionHandle,
    jobprep_mod: ModuleHandle,
    b_seed_buf: DeviceBuf,
    bound_le_buf: DeviceBuf,
    basis_b_buf: DeviceBuf,
    pairs_b_buf: DeviceBuf,
    slots: [Rdna2BasisSlotBufs; 2],
}

impl Rdna2BasisJobState {
    fn new(
        dev: &dyn GpuDevice,
        lane: &dyn CompiledLane,
        shadow_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
    ) -> Result<Self, SelfTestError> {
        let p = gpu_job.params;
        let basis_fn = dev.get_function(lane.gemm_module(), HIP_SYMBOL_RDNA2_BASIS_SLICE)?;
        let _ = dev.get_function(lane.jobprep_module(), HIP_SYMBOL_GEN_BASIS_B)?;

        let b_seed_buf = dev.alloc_device(32, 64)?;
        let bound_le_buf = dev.alloc_device(32, 64)?;
        let basis_b_buf = dev.alloc_device(((p.n as usize) * (p.rank as usize)).max(64), 256)?;
        let pairs_b_buf = dev.alloc_device(((p.k as usize) * 2).max(64), 64)?;
        let slot0 = Rdna2BasisSlotBufs::alloc(dev, &p)?;
        let slot1 = Rdna2BasisSlotBufs::alloc(dev, &p)?;

        let state = Self {
            basis_fn,
            jobprep_mod: lane.jobprep_module(),
            b_seed_buf,
            bound_le_buf,
            basis_b_buf,
            pairs_b_buf,
            slots: [slot0, slot1],
        };

        state.upload_bound(dev, shadow_stream, gpu_job, target_be)?;
        if !is_mock_dev(dev) {
            dev.memcpy_htod_async(state.b_seed_buf, &gpu_job.b_noise_seed, shadow_stream)?;
            launch_hip_gen_basis_b(
                dev,
                state.jobprep_mod,
                shadow_stream,
                state.b_seed_buf,
                p.n,
                p.rank,
                state.basis_b_buf,
            )?;
            launch_hip_gen_pairs(
                dev,
                state.jobprep_mod,
                shadow_stream,
                state.b_seed_buf,
                true,
                p.k,
                p.rank,
                state.pairs_b_buf,
            )?;
            dev.stream_synchronize(shadow_stream)?;
        }

        Ok(state)
    }

    fn upload_bound(
        &self,
        dev: &dyn GpuDevice,
        stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
    ) -> Result<(), SelfTestError> {
        let bound_le = penalized_target_bound_le(target_be, &gpu_job.config).ok_or_else(|| {
            SelfTestError::InvalidGeometry("penalized target bound overflow".into())
        })?;
        let mut bound_bytes = [0u8; 32];
        for (i, &w) in bound_le.iter().enumerate() {
            bound_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        dev.memcpy_htod_async(self.bound_le_buf, &bound_bytes, stream)?;
        Ok(())
    }

    fn enqueue_prep(
        &self,
        dev: &dyn GpuDevice,
        shadow_stream: StreamHandle,
        slot: usize,
        gpu_job: &PreparedGpuJob,
        cert_version: u32,
        nonce: u64,
    ) -> Result<(), SelfTestError> {
        let s = &self.slots[slot & 1];
        let a_seed = gpu_job.compute_nonce_seed(nonce, cert_version)?;
        // SAFETY: `seed_a_pinned` is 64 B pinned buffer owned exclusively by this GPU thread.
        let seed_slice = unsafe { std::slice::from_raw_parts_mut(s.seed_a_pinned.host_ptr, 32) };
        seed_slice.copy_from_slice(&a_seed);

        if !is_mock_dev(dev) {
            dev.memcpy_htod_async(s.seed_a_dev, seed_slice, shadow_stream)?;
            launch_hip_seeds_pack_a(
                dev,
                self.jobprep_mod,
                shadow_stream,
                s.seed_a_dev,
                gpu_job.params.search_m(),
                gpu_job.params.k,
                gpu_job.params.rank,
                Some(s.basis_a_buf),
                Some(s.pairs_a_buf),
            )?;
        }
        dev.event_record(s.prep_done, shadow_stream)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_chunk_ops(
        &self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        slot: usize,
        params: &PearlMiningParams,
        row_start: u32,
        row_count: u32,
        job_gen: u64,
        cancel_ptr: u64,
        expected_epoch: u32,
    ) -> Result<(), HalError> {
        let s = &self.slots[slot & 1];
        dev.memset_d32_async(s.hit_count_buf, 0, 1, active_stream)?;
        if is_mock_dev(dev) {
            return Ok(());
        }
        let args = HipBasisSliceArgs {
            basis_a_ptr: s.basis_a_buf.ptr,
            pairs_a_ptr: s.pairs_a_buf.ptr,
            basis_b_ptr: self.basis_b_buf.ptr,
            pairs_b_ptr: self.pairs_b_buf.ptr,
            a_noise_seed_ptr: s.seed_a_dev.ptr,
            bound_le_ptr: self.bound_le_buf.ptr,
            search_m: params.search_m(),
            n: params.n,
            k: params.k,
            rank: params.rank,
            tile_h: params.rows_pattern,
            tile_w: params.cols_pattern,
            row_start,
            row_count,
            nonce: 0, // Stamped per-slot on host upon rare hit readback to allow graph replay.
            job_gen,
            cancel_epoch_ptr: cancel_ptr,
            expected_epoch,
            hit_ring_ptr: s.hit_ring_buf.ptr,
            hit_count_ptr: s.hit_count_buf.ptr,
            hit_ring_cap: PIPELINE_HIT_RING_CAP,
        };
        launch_hip_basis_slice(dev, self.basis_fn, active_stream, &args)
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let [s0, s1] = self.slots;
        s0.free_all(dev);
        s1.free_all(dev);
        let _ = dev.free_device(self.pairs_b_buf);
        let _ = dev.free_device(self.basis_b_buf);
        let _ = dev.free_device(self.bound_le_buf);
        let _ = dev.free_device(self.b_seed_buf);
    }
}

struct DenseSlotBufs {
    seed_a_dev: DeviceBuf,
    seed_a_pinned: PinnedBuf,
    perm_a_buf: DeviceBuf,
    noise_a_buf: DeviceBuf,
    hit_ring_buf: DeviceBuf,
    hit_count_buf: DeviceBuf,
    hit_staging: Vec<u8>,
    prep_done: EventHandle,
}

impl DenseSlotBufs {
    fn alloc(dev: &dyn GpuDevice, params: &PearlMiningParams) -> Result<Self, HalError> {
        let ring_bytes = (PIPELINE_HIT_RING_CAP as usize) * std::mem::size_of::<HitRecord>();
        let noise_a_bytes = (params.search_m() as usize) * (params.k as usize);
        let perm_bytes = (params.k as usize) * 8;
        Ok(Self {
            seed_a_dev: dev.alloc_device(32, 64)?,
            seed_a_pinned: dev.alloc_pinned_mapped(64)?,
            perm_a_buf: dev.alloc_device(perm_bytes.max(64), 64)?,
            noise_a_buf: dev.alloc_device(noise_a_bytes.max(64), 256)?,
            hit_ring_buf: dev.alloc_device(ring_bytes, 256)?,
            hit_count_buf: dev.alloc_device(4, 64)?,
            hit_staging: vec![0u8; ring_bytes],
            prep_done: dev.create_event(false)?,
        })
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let _ = dev.destroy_event(self.prep_done);
        let _ = dev.free_device(self.hit_count_buf);
        let _ = dev.free_device(self.hit_ring_buf);
        let _ = dev.free_device(self.noise_a_buf);
        let _ = dev.free_device(self.perm_a_buf);
        let _ = dev.free_pinned_mapped(self.seed_a_pinned);
        let _ = dev.free_device(self.seed_a_dev);
    }
}

struct DensePingPongJobState {
    gemm_fn: FunctionHandle,
    gen_perm_fn: Option<FunctionHandle>,
    expand_fn: Option<FunctionHandle>,
    macro_h: u32,
    macro_w: u32,
    block_threads: u32,
    shared_mem_bytes: u32,
    a_band_bytes: usize,
    bound_le_buf: DeviceBuf,
    slots: [DenseSlotBufs; 2],
}

impl DensePingPongJobState {
    fn new(
        dev: &dyn GpuDevice,
        lane: &dyn CompiledLane,
        shadow_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
    ) -> Result<Self, SelfTestError> {
        let p = gpu_job.params;
        let gemm_fn = dev.get_function(lane.gemm_module(), lane.gemm_symbol())?;
        let (gen_perm_fn, expand_fn) = if is_mock_dev(dev) {
            (None, None)
        } else {
            (
                Some(dev.get_function(lane.jobprep_module(), "prl_jobprep_gen_perm")?),
                Some(dev.get_function(lane.jobprep_module(), "prl_jobprep_expand_noise")?),
            )
        };
        let (macro_h, macro_w) = lane.macro_tile_dims(p.rows_pattern, p.cols_pattern);
        let tile_cfg = lane.default_tile_config(&tominer_pearl::to_hal_geometry(&p));
        let bound_le_buf = dev.alloc_device(32, 64)?;
        let slot0 = DenseSlotBufs::alloc(dev, &p)?;
        let slot1 = DenseSlotBufs::alloc(dev, &p)?;

        let state = Self {
            gemm_fn,
            gen_perm_fn,
            expand_fn,
            macro_h: macro_h.max(1),
            macro_w: macro_w.max(1),
            block_threads: tile_cfg.block_threads.max(64),
            shared_mem_bytes: tile_cfg.shared_mem_bytes,
            a_band_bytes: tile_cfg.a_band_bytes,
            bound_le_buf,
            slots: [slot0, slot1],
        };
        state.upload_bound(dev, shadow_stream, gpu_job, target_be)?;
        Ok(state)
    }

    fn upload_bound(
        &self,
        dev: &dyn GpuDevice,
        stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
    ) -> Result<(), SelfTestError> {
        let bound_le = penalized_target_bound_le(target_be, &gpu_job.config).ok_or_else(|| {
            SelfTestError::InvalidGeometry("penalized target bound overflow".into())
        })?;
        let mut bound_bytes = [0u8; 32];
        for (i, &w) in bound_le.iter().enumerate() {
            bound_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        dev.memcpy_htod_async(self.bound_le_buf, &bound_bytes, stream)?;
        Ok(())
    }

    fn enqueue_prep(
        &self,
        dev: &dyn GpuDevice,
        shadow_stream: StreamHandle,
        slot: usize,
        gpu_job: &PreparedGpuJob,
        cert_version: u32,
        nonce: u64,
    ) -> Result<(), SelfTestError> {
        let s = &self.slots[slot & 1];
        let a_seed = gpu_job.compute_nonce_seed(nonce, cert_version)?;
        // SAFETY: `seed_a_pinned` is 64 B pinned buffer owned exclusively by this GPU thread.
        let seed_slice = unsafe { std::slice::from_raw_parts_mut(s.seed_a_pinned.host_ptr, 32) };
        seed_slice.copy_from_slice(&a_seed);

        if let (Some(gen_perm_fn), Some(expand_fn)) = (self.gen_perm_fn, self.expand_fn) {
            let p = gpu_job.params;
            dev.memcpy_htod_async(s.seed_a_dev, seed_slice, shadow_stream)?;

            let mut p_key = s.seed_a_dev.ptr;
            let mut is_b: u32 = 0;
            let mut k_val = p.k;
            let mut rank_val = p.rank;
            let mut p_perm = s.perm_a_buf.ptr;
            let mut perm_args: [*mut c_void; 5] = [
                (&mut p_key as *mut u64).cast(),
                (&mut is_b as *mut u32).cast(),
                (&mut k_val as *mut u32).cast(),
                (&mut rank_val as *mut u32).cast(),
                (&mut p_perm as *mut u64).cast(),
            ];
            let perm_grid_x = p.k.div_ceil(8).div_ceil(256).max(1);
            // SAFETY: `perm_args` matches `prl_jobprep_gen_perm`.
            unsafe {
                dev.launch_kernel(
                    gen_perm_fn,
                    LaunchDims::linear(perm_grid_x, 256),
                    0,
                    shadow_stream,
                    &mut perm_args,
                )?;
            }

            let mut p_key2 = s.seed_a_dev.ptr;
            let mut is_b2: u32 = 0;
            let mut p_perm2 = s.perm_a_buf.ptr;
            let mut num_rows = p.search_m();
            let mut k_val2 = p.k;
            let mut rank_val2 = p.rank;
            let mut p_out = s.noise_a_buf.ptr;
            let mut expand_args: [*mut c_void; 7] = [
                (&mut p_key2 as *mut u64).cast(),
                (&mut is_b2 as *mut u32).cast(),
                (&mut p_perm2 as *mut u64).cast(),
                (&mut num_rows as *mut u32).cast(),
                (&mut k_val2 as *mut u32).cast(),
                (&mut rank_val2 as *mut u32).cast(),
                (&mut p_out as *mut u64).cast(),
            ];
            // SAFETY: `expand_args` matches `prl_jobprep_expand_noise`.
            unsafe {
                dev.launch_kernel(
                    expand_fn,
                    LaunchDims::linear(num_rows, 256),
                    0,
                    shadow_stream,
                    &mut expand_args,
                )?;
            }
        }
        dev.event_record(s.prep_done, shadow_stream)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_chunk_ops(
        &self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        slot: usize,
        gpu_job: &PreparedGpuJob,
        row_start: u32,
        row_count: u32,
        job_gen: u64,
        cancel_ptr: u64,
        expected_epoch: u32,
    ) -> Result<(), HalError> {
        let s = &self.slots[slot & 1];
        dev.memset_d32_async(s.hit_count_buf, 0, 1, active_stream)?;
        if is_mock_dev(dev) {
            return Ok(());
        }
        let p = gpu_job.params;
        let search_m = p.search_m();
        let grid_x = p.n.div_ceil(self.macro_w).max(1);
        let grid_y = row_count.div_ceil(self.macro_h).max(1);
        let dims = LaunchDims {
            grid: [grid_x, grid_y, 1],
            block: [self.block_threads, 1, 1],
        };

        let mut arg_noise_a = s.noise_a_buf.ptr;
        let mut arg_noise_b_t = gpu_job.noise_b_t_buf.ptr;
        let mut arg_seed_a = s.seed_a_dev.ptr;
        let mut arg_bound_le = self.bound_le_buf.ptr;
        let mut arg_search_m = search_m;
        let mut arg_n = p.n;
        let mut arg_k = p.k;
        let mut arg_rank = p.rank;
        let mut arg_tile_h = p.rows_pattern;
        let mut arg_tile_w = p.cols_pattern;
        let mut arg_row_start = row_start;
        let mut arg_row_count = row_count;
        let mut arg_nonce = 0u64;
        let mut arg_job_gen = job_gen;
        let mut arg_cancel_ptr = cancel_ptr;
        let mut arg_expected_epoch = expected_epoch;
        let mut arg_hit_ring = s.hit_ring_buf.ptr;
        let mut arg_hit_count = s.hit_count_buf.ptr;
        let mut arg_hit_cap = PIPELINE_HIT_RING_CAP;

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

        // SAFETY: `args` strictly matches the 19-parameter C ABI of dense NoisyGEMM kernels.
        unsafe {
            dev.launch_kernel(
                self.gemm_fn,
                dims,
                self.shared_mem_bytes,
                active_stream,
                &mut args,
            )
        }
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let [s0, s1] = self.slots;
        s0.free_all(dev);
        s1.free_all(dev);
        let _ = dev.free_device(self.bound_le_buf);
    }
}

enum BackendJobState {
    Compact128(Compact128JobState),
    Rdna2Basis(Rdna2BasisJobState),
    Dense(DensePingPongJobState),
}

impl BackendJobState {
    fn free_all(self, dev: &dyn GpuDevice) {
        match self {
            Self::Compact128(s) => s.free_all(dev),
            Self::Rdna2Basis(s) => s.free_all(dev),
            Self::Dense(s) => s.free_all(dev),
        }
    }
}

#[derive(Debug, Clone)]
struct PreparedSlotMeta {
    nonces: Vec<u64>,
    prep_ms: f64,
    next_chunk: usize,
    total_chunks: usize,
    /// Frozen `compact128` N-chunk divisor captured when this slot was prepared (never read live
    /// `self.tuner` mid-slot, preventing `n_blk_start >= total_n_blks` OOB `CUresult=700`).
    chunk_steps: u32,
    /// Frozen row-slice height captured when this slot was prepared (for RDNA2/dense modes).
    slice_rows: u32,
}

#[derive(Debug, Clone)]
struct InFlightStep {
    slot: usize,
    nonces: Vec<u64>,
    step_tiles: u64,
    macs_per_tile: u64,
    prep_ms: f64,
    launched_at: Instant,
    expected_epoch: u32,
    job_gen: u64,
}

/// Reusable async 2-slot ping-pong GPU execution engine shared by both `gpu_runtime.rs`
/// (shared mode) and `worker.rs` (`--isolate-gpus` mode).
pub struct GpuExecutionPipeline {
    compact128_mod: Option<(String, ModuleHandle)>,
    vram_budget_mib: Option<u64>,
    event_syncs: [Box<dyn EventSync>; 2],
    graphs: Option<Box<dyn PingPongGraphs>>,
    graphs_chunk_cap: usize,
    graphs_epoch: Option<u32>,
    active_job: Option<std::sync::Arc<ActiveJob>>,
    pool_params: Option<PearlMiningParams>,
    active_gpu_job: Option<PreparedGpuJob>,
    active_frame: Option<std::sync::Arc<FrozenNonceFrame>>,
    active_mode: Option<ActiveDispatchMode>,
    backend_state: Option<BackendJobState>,
    tuner: Option<AdaptiveBatchTuner>,
    meter: GpuHashrateMeter,
    prepared: [Option<PreparedSlotMeta>; 2],
    in_flight: Option<InFlightStep>,
    active_slot: usize,
    use_graphs: bool,
    /// Nonces already submitted for the active Stratum job (prevents `[22, "duplicate"]`
    /// pool rejects when multiple winning tiles occur within the same `43.8 TH` nonce).
    submitted_nonces: std::collections::HashSet<u64>,
    /// Latched when `AdaptiveBatchTuner` mutates batch/chunk sizing mid-slot so pre-captured
    /// CUDA/HIP graphs are always invalidated once the active slot finishes.
    pending_tuner_reconfig: bool,
}

impl GpuExecutionPipeline {
    pub fn new(
        dev: &dyn GpuDevice,
        compact128_mod: Option<(String, ModuleHandle)>,
        vram_budget_mib: Option<u64>,
        iter_profile_enabled: bool,
    ) -> Result<Self, HalError> {
        let sync0 = dev.create_event_sync(SyncPolicy::Auto)?;
        let sync1 = dev.create_event_sync(SyncPolicy::Auto)?;
        let mut meter = GpuHashrateMeter::new();
        meter.set_iter_profile_enabled(iter_profile_enabled);
        Ok(Self {
            compact128_mod,
            vram_budget_mib,
            event_syncs: [sync0, sync1],
            graphs: None,
            graphs_chunk_cap: 0,
            graphs_epoch: None,
            active_job: None,
            pool_params: None,
            active_gpu_job: None,
            active_frame: None,
            active_mode: None,
            backend_state: None,
            tuner: None,
            meter,
            prepared: [None, None],
            in_flight: None,
            active_slot: 0,
            use_graphs: !is_mock_dev(dev),
            submitted_nonces: std::collections::HashSet::new(),
            pending_tuner_reconfig: false,
        })
    }

    pub fn active_job(&self) -> Option<&std::sync::Arc<ActiveJob>> {
        self.active_job.as_ref()
    }

    pub fn active_gpu_job(&self) -> Option<&PreparedGpuJob> {
        self.active_gpu_job.as_ref()
    }

    pub fn active_frame(&self) -> Option<&std::sync::Arc<FrozenNonceFrame>> {
        self.active_frame.as_ref()
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.meter.set_paused(paused);
    }

    pub fn last_progress_epoch_ms(&self) -> u64 {
        self.meter.last_progress_epoch_ms()
    }

    /// Drains any in-flight GPU work and clears the active job, freeing all job device buffers.
    pub fn clear_job(
        &mut self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        shadow_stream: StreamHandle,
    ) {
        let _ = dev.stream_synchronize(active_stream);
        let _ = dev.stream_synchronize(shadow_stream);
        let _ = dev.reset_l2_persistence(active_stream);
        self.in_flight = None;
        self.prepared = [None, None];
        if let Some(ref mut g) = self.graphs {
            g.invalidate_all();
        }
        self.graphs_epoch = None;
        if let Some(st) = self.backend_state.take() {
            st.free_all(dev);
        }
        if let Some(old) = self.active_gpu_job.take() {
            old.free_all(dev);
        }
        self.active_frame = None;
        self.active_job = None;
        self.pool_params = None;
        self.active_mode = None;
        self.tuner = None;
        self.submitted_nonces.clear();
        self.pending_tuner_reconfig = false;
    }

    /// Binds a new Stratum job (or updates target/difficulty on the same geometry).
    /// Returns `Ok(true)` if a full job re-bind occurred (caller should reset nonce partition).
    pub fn bind_job(
        &mut self,
        dev: &dyn GpuDevice,
        lane: &dyn CompiledLane,
        active_stream: StreamHandle,
        shadow_stream: StreamHandle,
        job: ActiveJob,
    ) -> Result<bool, JobPrepError> {
        let raw_pool_params = job.params;
        let is_new = self
            .active_job
            .as_ref()
            .map(|j| {
                j.job_generation != job.job_generation
                    || self.pool_params != Some(raw_pool_params)
                    || j.cert_version != job.cert_version
            })
            .unwrap_or(true);

        if !is_new {
            // Difficulty / target update on same geometry: refresh bound_le cleanly.
            let _ = dev.stream_synchronize(active_stream);
            self.in_flight = None;
            if let (Some(ref st), Some(ref gpu_job)) = (&self.backend_state, &self.active_gpu_job) {
                match st {
                    BackendJobState::Compact128(c) => {
                        let _ = c.upload_bound(dev, active_stream, gpu_job, &job.target_be);
                    }
                    BackendJobState::Rdna2Basis(b) => {
                        let _ = b.upload_bound(dev, active_stream, gpu_job, &job.target_be);
                    }
                    BackendJobState::Dense(d) => {
                        let _ = d.upload_bound(dev, active_stream, gpu_job, &job.target_be);
                    }
                }
            }
            let mut updated = job;
            if let Some(ref gj) = self.active_gpu_job {
                updated.params = gj.params;
            }
            self.active_job = Some(std::sync::Arc::new(updated));
            return Ok(false);
        }

        self.clear_job(dev, active_stream, shadow_stream);
        self.pool_params = Some(raw_pool_params);

        let (free_vram, _total_vram) = dev
            .free_and_total_vram()
            .unwrap_or((dev.identity().total_vram_bytes, dev.identity().total_vram_bytes));
        let dispatch = resolve_job_dispatch(
            dev.identity().arch,
            free_vram,
            self.vram_budget_mib,
            self.compact128_mod.is_some(),
            lane.supports_basis_gather(),
            &job,
        );

        let eff_params = dispatch.config.params;
        let opts = JobPrepOptions {
            cert_version: job.cert_version,
            verify_merkle_parity: false, // P0-3 / B7: NEVER re-fold full Merkle on CPU live!
            rows_pattern_spec: dispatch.config.rows_pattern_spec,
            cols_pattern_spec: dispatch.config.cols_pattern_spec,
            compact128: dispatch.mode == ActiveDispatchMode::CudaCompact128,
            basis_only: dispatch.mode == ActiveDispatchMode::HipRdna2Basis,
        };

        let prep = prepare_gpu_job_with_options(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &job.header_76b,
            eff_params,
            opts,
        )?;

        let (backend_state, tuner, actual_mode) = match dispatch.mode {
            ActiveDispatchMode::CudaCompact128 => {
                let (_, compact_mod) = self
                    .compact128_mod
                    .as_ref()
                    .expect("compact128 mode requires compact128_mod");
                let max_batch = compute_compact128_max_batch(
                    &eff_params,
                    effective_budget(free_vram, self.vram_budget_mib),
                );
                match Compact128JobState::new(
                    dev,
                    *compact_mod,
                    shadow_stream,
                    &prep,
                    &job.target_be,
                    1,
                ) {
                    Ok(c) => (
                        BackendJobState::Compact128(c),
                        AdaptiveBatchTuner::for_compact128((eff_params.n / 384).max(1), max_batch)
                            .with_initial_min_chunks(4),
                        ActiveDispatchMode::CudaCompact128,
                    ),
                    Err(e) => {
                        prep.free_all(dev);
                        return Err(JobPrepError::InvalidGeometry(format!(
                            "compact128 init failed: {e}"
                        )));
                    }
                }
            }
            ActiveDispatchMode::HipRdna2Basis => {
                match Rdna2BasisJobState::new(dev, lane, shadow_stream, &prep, &job.target_be) {
                    Ok(b) => {
                        let (macro_h, _) =
                            rdna2_basis_macro_tile_dims(eff_params.rows_pattern, eff_params.cols_pattern)
                                .unwrap_or((128, 128));
                        let initial_rows = 1024u32.min(eff_params.search_m()).max(macro_h);
                        (
                            BackendJobState::Rdna2Basis(b),
                            AdaptiveBatchTuner::for_row_sliced(
                                eff_params.search_m(),
                                macro_h,
                                initial_rows,
                            ),
                            ActiveDispatchMode::HipRdna2Basis,
                        )
                    }
                    Err(e) => {
                        warn!(error = %e, "RDNA2 basis-gather init failed; falling back to dense");
                        prep.free_all(dev);
                        let dense_prep = prepare_gpu_job_with_options(
                            dev,
                            lane.jobprep_module(),
                            shadow_stream,
                            &job.header_76b,
                            eff_params,
                            JobPrepOptions {
                                cert_version: job.cert_version,
                                verify_merkle_parity: false,
                                ..Default::default()
                            },
                        )?;
                        let d = DensePingPongJobState::new(
                            dev,
                            lane,
                            shadow_stream,
                            &dense_prep,
                            &job.target_be,
                        )
                        .map_err(|de| JobPrepError::InvalidGeometry(de.to_string()))?;
                        let tile_cfg =
                            lane.default_tile_config(&tominer_pearl::to_hal_geometry(&eff_params));
                        let min_rows = d.macro_h.max(eff_params.rows_pattern);
                        let init_rows = tile_cfg
                            .slice_rows
                            .min(eff_params.search_m())
                            .max(min_rows);
                        let tuner = AdaptiveBatchTuner::for_row_sliced(
                            eff_params.search_m(),
                            min_rows,
                            init_rows,
                        );
                        self.finish_bind(dev, active_stream, job, dense_prep, BackendJobState::Dense(d), tuner, ActiveDispatchMode::DenseMacroTile, dispatch.auto_selected);
                        return Ok(true);
                    }
                }
            }
            ActiveDispatchMode::DenseMacroTile => {
                let d = DensePingPongJobState::new(dev, lane, shadow_stream, &prep, &job.target_be)
                    .map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
                let tile_cfg =
                    lane.default_tile_config(&tominer_pearl::to_hal_geometry(&eff_params));
                let min_rows = d.macro_h.max(eff_params.rows_pattern);
                let init_rows = tile_cfg
                    .slice_rows
                    .min(eff_params.search_m())
                    .max(min_rows);
                (
                    BackendJobState::Dense(d),
                    AdaptiveBatchTuner::for_row_sliced(eff_params.search_m(), min_rows, init_rows),
                    ActiveDispatchMode::DenseMacroTile,
                )
            }
        };

        self.finish_bind(
            dev,
            active_stream,
            job,
            prep,
            backend_state,
            tuner,
            actual_mode,
            dispatch.auto_selected,
        );
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_bind(
        &mut self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        mut job: ActiveJob,
        prep: PreparedGpuJob,
        backend_state: BackendJobState,
        tuner: AdaptiveBatchTuner,
        mode: ActiveDispatchMode,
        auto_selected: bool,
    ) {
        let p = prep.params;
        job.params = p;
        let work_per_nonce = (p.search_m() as u128)
            .saturating_mul(p.n as u128)
            .saturating_mul(p.k as u128);
        self.meter.set_work_per_nonce(work_per_nonce);

        let chunk_count = tuner.row_chunk_count().max(1);
        self.ensure_graph_pool(dev, chunk_count);

        info!(
            pci = %dev.identity().pci_bdf,
            mode = mode.as_str(),
            auto_geometry = auto_selected,
            m = p.m,
            n = p.n,
            k = p.k,
            tile = format_args!("{}x{}", p.rows_pattern, p.cols_pattern),
            batch = tuner.batch_size(),
            chunks = chunk_count,
            "bound GPU job geometry"
        );

        let _ = active_stream;
        let frame = std::sync::Arc::new(FrozenNonceFrame {
            job_generation: job.job_generation,
            job_id: job.job_id.clone(),
            header_hash: compute_header_hash(&job.header_76b),
            params: p,
            root_a: prep.root_a,
            root_b: prep.root_b,
        });
        self.active_frame = Some(frame);
        self.active_gpu_job = Some(prep);
        self.active_job = Some(std::sync::Arc::new(job));
        self.backend_state = Some(backend_state);
        self.tuner = Some(tuner);
        self.active_mode = Some(mode);
        self.active_slot = 0;
        self.submitted_nonces.clear();
        self.pending_tuner_reconfig = false;
    }

    fn ensure_graph_pool(&mut self, dev: &dyn GpuDevice, needed_chunks: usize) {
        if !self.use_graphs {
            return;
        }
        let target = needed_chunks.max(1);
        if self.graphs.is_none() || self.graphs_chunk_cap < target {
            match dev.create_ping_pong_graphs(target) {
                Ok(Some(pool)) if pool.supports_graphs() => {
                    self.graphs = Some(pool);
                    self.graphs_chunk_cap = target;
                    self.graphs_epoch = None;
                }
                Ok(_) => {
                    self.graphs = None;
                    self.graphs_chunk_cap = 0;
                    self.use_graphs = false;
                }
                Err(err) => {
                    debug!(error = %err, "ping-pong graph pool unavailable; using direct stream launch");
                    self.graphs = None;
                    self.graphs_chunk_cap = 0;
                    self.use_graphs = false;
                }
            }
        } else if let Some(ref mut g) = self.graphs {
            g.invalidate_all();
            self.graphs_epoch = None;
        }
    }

    /// Executes one overlapped ping-pong step:
    /// 1. Ensures `active_slot` is prepped & launched on `active_stream`.
    /// 2. Immediately overlaps `active_slot ^ 1` prep on `shadow_stream` while GPU runs `active_slot`.
    /// 3. Waits for `active_slot` via `AdaptiveEventSync` (zero blocking `stream_synchronize`).
    /// 4. Collects hits, updates `GpuHashrateMeter` + `--iter-profile`, and tunes `150 ms` batch/chunks.
    #[allow(clippy::too_many_arguments)]
    pub fn step_ping_pong<FAllocNonces>(
        &mut self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        shadow_stream: StreamHandle,
        cancel_atomic: &AtomicU32,
        cancel_device_ptr: u64,
        mut alloc_nonces: FAllocNonces,
    ) -> Result<PipelineStepOutput, SelfTestError>
    where
        FAllocNonces: FnMut(u32) -> Vec<u64>,
    {
        let expected_epoch = cancel_atomic.load(Ordering::Acquire);
        if self.graphs_epoch != Some(expected_epoch) {
            if let Some(ref mut g) = self.graphs {
                g.invalidate_all();
            }
            self.graphs_epoch = Some(expected_epoch);
        }

        // 1. Ensure current `active_slot` has a prepared batch/nonce.
        let slot = self.active_slot & 1;
        if self.prepared[slot].is_none() {
            self.prepare_slot_async(dev, shadow_stream, slot, &mut alloc_nonces)?;
        }

        // 2. Launch the current chunk of `slot` on `active_stream` if nothing is in-flight.
        if self.in_flight.is_none() {
            self.launch_prepared_chunk(
                dev,
                active_stream,
                slot,
                cancel_device_ptr,
                expected_epoch,
            )?;
        }

        // 3. Overlap: while `active_stream` executes `slot`, prepare `slot ^ 1` on `shadow_stream`!
        let other = slot ^ 1;
        if self.prepared[other].is_none()
            && cancel_atomic.load(Ordering::Acquire) == expected_epoch
        {
            let _ = self.prepare_slot_async(dev, shadow_stream, other, &mut alloc_nonces);
        }

        // 4. Wait for the in-flight `slot` via calibrated `AdaptiveEventSync`.
        let step = self
            .in_flight
            .take()
            .expect("in_flight must be populated after launch_prepared_chunk");
        let sync_stats = self.event_syncs[step.slot]
            .wait_calibrated(cancel_atomic, step.expected_epoch)?;
        let step_elapsed = step.launched_at.elapsed();
        let sync_wait_ms = sync_stats.total_wait.as_secs_f64() * 1_000.0;

        if sync_stats.cancelled {
            let _ = dev.stream_synchronize(active_stream);
            self.prepared = [None, None];
            let meter_snapshot = self.meter.snapshot();
            let extended_telemetry = self.build_extended_telemetry(&meter_snapshot);
            return Ok(PipelineStepOutput {
                hits: Vec::new(),
                meter_snapshot,
                extended_telemetry,
                cancelled: true,
                step_elapsed,
            });
        }

        // 5. Read back `hit_count` and any rare winning `HitRecord`s, deduplicating by nonce
        //    per job (Pearl pools deduplicate shares by `(job_id, nonce)` and reject secondary
        //    winning tiles from the same nonce with `[22, "duplicate"]`).
        let d2h_start = Instant::now();
        let raw_hits = self.collect_slot_hits(dev, &step)?;
        let hits = deduplicate_hits_by_nonce(raw_hits, &mut self.submitted_nonces);
        let d2h_ms = d2h_start.elapsed().as_secs_f64() * 1_000.0;

        let gemm_ms = (step_elapsed.as_secs_f64() * 1_000.0 - d2h_ms).max(0.0);
        let _ = self
            .meter
            .record_slice(step.step_tiles, step.macs_per_tile, step_elapsed);
        self.meter.record_iter_stage(
            step.prep_ms,
            gemm_ms,
            d2h_ms,
            sync_wait_ms,
            hits.len() as u64,
        );

        // Advance chunk cursor; if this slot finished all its chunks, free it & switch to `other`.
        let finished_slot = if let Some(ref mut meta) = self.prepared[step.slot] {
            meta.next_chunk += 1;
            meta.next_chunk >= meta.total_chunks
        } else {
            true
        };
        if finished_slot {
            self.prepared[step.slot] = None;
            self.active_slot = other;
        }

        // 6. Feed step latency into the `150 ms` adaptive batch & chunk tuner ONLY on slot
        //    boundaries (`finished_slot`), preventing mid-slot chunk-divisor drift and ensuring
        //    both slots + pre-captured CUDA/HIP graphs re-sync atomically.
        let step_ms = step_elapsed.as_secs_f64() * 1_000.0;
        if finished_slot {
            let tuner_changed = self
                .tuner
                .as_mut()
                .is_some_and(|t| t.observe_step_ms(step_ms));
            self.pending_tuner_reconfig |= tuner_changed;
        }
        if self.pending_tuner_reconfig && finished_slot {
            self.pending_tuner_reconfig = false;
            // Sync both streams and ALWAYS invalidate pre-captured graphs before resizing
            // slot buffers or changing chunk geometry (prevents CUresult=700 dangling pointers).
            let _ = dev.stream_synchronize(active_stream);
            let _ = dev.stream_synchronize(shadow_stream);
            self.prepared = [None, None];
            if let Some(ref mut g) = self.graphs {
                g.invalidate_all();
            }
            self.graphs_epoch = None;
            let (new_batch, new_chunks) = self
                .tuner
                .as_ref()
                .map(|t| (t.batch_size(), t.row_chunk_count()))
                .unwrap_or((1, 1));
            if let (Some(BackendJobState::Compact128(ref mut c)), Some(ref gj)) =
                (&mut self.backend_state, &self.active_gpu_job)
            {
                let _ = c.ensure_slot_capacity(dev, &gj.params, new_batch);
            }
            self.ensure_graph_pool(dev, new_chunks);
        }

        let meter_snapshot = self.meter.snapshot();
        let extended_telemetry = self.build_extended_telemetry(&meter_snapshot);

        Ok(PipelineStepOutput {
            hits,
            meter_snapshot,
            extended_telemetry,
            cancelled: false,
            step_elapsed,
        })
    }

    fn prepare_slot_async<FAllocNonces>(
        &mut self,
        dev: &dyn GpuDevice,
        shadow_stream: StreamHandle,
        slot: usize,
        alloc_nonces: &mut FAllocNonces,
    ) -> Result<(), SelfTestError>
    where
        FAllocNonces: FnMut(u32) -> Vec<u64>,
    {
        let job = self
            .active_job
            .as_ref()
            .ok_or_else(|| SelfTestError::InvalidGeometry("no active job".into()))?;
        let gpu_job = self
            .active_gpu_job
            .as_ref()
            .ok_or_else(|| SelfTestError::InvalidGeometry("no prepared gpu job".into()))?;
        let tuner = self
            .tuner
            .as_ref()
            .ok_or_else(|| SelfTestError::InvalidGeometry("no active tuner".into()))?;

        let batch = tuner.batch_size();
        let total_chunks = tuner.row_chunk_count().max(1);
        let chunk_steps = tuner.chunk_steps().max(1);
        let slice_rows = tuner.slice_rows();
        let nonces = alloc_nonces(batch);
        let t0 = Instant::now();

        match self.backend_state.as_mut() {
            Some(BackendJobState::Compact128(c)) => {
                if c.ensure_slot_capacity(dev, &gpu_job.params, batch)? {
                    if let Some(ref mut g) = self.graphs {
                        g.invalidate_all();
                    }
                    self.graphs_epoch = None;
                }
                c.enqueue_prep(dev, shadow_stream, slot, gpu_job, job.cert_version, &nonces)?;
            }
            Some(BackendJobState::Rdna2Basis(b)) => {
                b.enqueue_prep(dev, shadow_stream, slot, gpu_job, job.cert_version, nonces[0])?;
            }
            Some(BackendJobState::Dense(d)) => {
                d.enqueue_prep(dev, shadow_stream, slot, gpu_job, job.cert_version, nonces[0])?;
            }
            None => return Err(SelfTestError::InvalidGeometry("missing backend state".into())),
        }

        let prep_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        self.prepared[slot & 1] = Some(PreparedSlotMeta {
            nonces,
            prep_ms,
            next_chunk: 0,
            total_chunks,
            chunk_steps,
            slice_rows,
        });
        Ok(())
    }

    fn launch_prepared_chunk(
        &mut self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        slot: usize,
        cancel_device_ptr: u64,
        expected_epoch: u32,
    ) -> Result<(), SelfTestError> {
        let job = self
            .active_job
            .as_ref()
            .ok_or_else(|| SelfTestError::InvalidGeometry("no active job".into()))?;
        let gpu_job = self
            .active_gpu_job
            .as_ref()
            .ok_or_else(|| SelfTestError::InvalidGeometry("no prepared gpu job".into()))?;
        let meta = self.prepared[slot & 1]
            .as_ref()
            .ok_or_else(|| SelfTestError::InvalidGeometry("slot not prepared".into()))?;

        let p = gpu_job.params;
        let search_m = p.search_m();
        let chunk = meta.next_chunk;
        let batch_size = meta.nonces.len() as u32;
        let frozen_chunk_steps = meta.chunk_steps.max(1);
        let frozen_slice_rows = meta.slice_rows;
        let job_gen = job.job_generation;
        let macs_per_tile = (p.rows_pattern as u64) * (p.cols_pattern as u64) * (p.k as u64);

        let step_tiles: u64;
        let launched_at = Instant::now();

        match self.backend_state.as_ref() {
            Some(BackendJobState::Compact128(c)) => {
                let s = &c.slots[slot & 1];
                if chunk == 0 {
                    dev.stream_wait_event(active_stream, s.prep_done)?;
                }
                let total_n_blks = (p.n / 384).max(1);
                let base_n_blk_count = (total_n_blks / frozen_chunk_steps).max(1);
                let n_blk_start = ((chunk as u32) * base_n_blk_count).min(total_n_blks);
                let n_blk_count = base_n_blk_count.min(total_n_blks.saturating_sub(n_blk_start));
                // Pin active `U_B` chunk (`n_blk_count * 48 KiB` ~ 8.16 MiB) in L2 persisting cache.
                let ub_chunk_ptr = c.u_b_buf.ptr + (n_blk_start as u64) * 49_152u64;
                let ub_chunk_bytes = (n_blk_count as usize) * 49_152;
                let _ = dev.pin_basis_a_l2(active_stream, ub_chunk_ptr, ub_chunk_bytes);

                let chunk_cols = (n_blk_count * 384) as u64;
                step_tiles = (batch_size as u64)
                    * ((search_m / p.rows_pattern) as u64)
                    * (chunk_cols / (p.cols_pattern as u64));

                if let Some(ref mut graphs) = self.graphs {
                    if !graphs.is_slot_captured(chunk, slot) {
                        let mut record = || {
                            c.launch_chunk_ops(
                                dev,
                                active_stream,
                                slot,
                                &p,
                                n_blk_start,
                                n_blk_count,
                                batch_size,
                                job_gen,
                                cancel_device_ptr,
                                expected_epoch,
                            )
                        };
                        if let Err(err) =
                            graphs.capture_and_upload_slot(chunk, slot, active_stream, &mut record)
                        {
                            debug!(error = %err, "compact128 graph capture failed; falling back to direct launch");
                            self.use_graphs = false;
                            self.graphs = None;
                            c.launch_chunk_ops(
                                dev,
                                active_stream,
                                slot,
                                &p,
                                n_blk_start,
                                n_blk_count,
                                batch_size,
                                job_gen,
                                cancel_device_ptr,
                                expected_epoch,
                            )?;
                        } else {
                            graphs.launch_slot(chunk, slot, active_stream)?;
                        }
                    } else {
                        graphs.launch_slot(chunk, slot, active_stream)?;
                    }
                } else {
                    c.launch_chunk_ops(
                        dev,
                        active_stream,
                        slot,
                        &p,
                        n_blk_start,
                        n_blk_count,
                        batch_size,
                        job_gen,
                        cancel_device_ptr,
                        expected_epoch,
                    )?;
                }
            }
            Some(BackendJobState::Rdna2Basis(b)) => {
                let s = &b.slots[slot & 1];
                if chunk == 0 {
                    dev.stream_wait_event(active_stream, s.prep_done)?;
                }
                let slice_rows_cfg = frozen_slice_rows;
                let row_start = (chunk as u32) * slice_rows_cfg;
                let row_count = slice_rows_cfg.min(search_m.saturating_sub(row_start));
                step_tiles = ((row_count / p.rows_pattern) as u64)
                    * ((p.n / p.cols_pattern) as u64);

                if let Some(ref mut graphs) = self.graphs {
                    if !graphs.is_slot_captured(chunk, slot) {
                        let mut record = || {
                            b.launch_chunk_ops(
                                dev,
                                active_stream,
                                slot,
                                &p,
                                row_start,
                                row_count,
                                job_gen,
                                cancel_device_ptr,
                                expected_epoch,
                            )
                        };
                        if let Err(err) =
                            graphs.capture_and_upload_slot(chunk, slot, active_stream, &mut record)
                        {
                            debug!(error = %err, "RDNA2 basis graph capture failed; using direct launch");
                            self.use_graphs = false;
                            self.graphs = None;
                            b.launch_chunk_ops(
                                dev,
                                active_stream,
                                slot,
                                &p,
                                row_start,
                                row_count,
                                job_gen,
                                cancel_device_ptr,
                                expected_epoch,
                            )?;
                        } else {
                            graphs.launch_slot(chunk, slot, active_stream)?;
                        }
                    } else {
                        graphs.launch_slot(chunk, slot, active_stream)?;
                    }
                } else {
                    b.launch_chunk_ops(
                        dev,
                        active_stream,
                        slot,
                        &p,
                        row_start,
                        row_count,
                        job_gen,
                        cancel_device_ptr,
                        expected_epoch,
                    )?;
                }
            }
            Some(BackendJobState::Dense(d)) => {
                let s = &d.slots[slot & 1];
                if chunk == 0 {
                    dev.stream_wait_event(active_stream, s.prep_done)?;
                    let persist = d.a_band_bytes.min(s.noise_a_buf.bytes);
                    if persist > 0 {
                        let _ = dev.configure_l2_persistence(
                            active_stream,
                            s.noise_a_buf.ptr,
                            persist,
                            0.75,
                        );
                    }
                }
                let slice_rows_cfg = frozen_slice_rows;
                let row_start = (chunk as u32) * slice_rows_cfg;
                let row_count = slice_rows_cfg.min(search_m.saturating_sub(row_start));
                step_tiles = ((row_count / p.rows_pattern) as u64)
                    * ((p.n / p.cols_pattern) as u64);

                if let Some(ref mut graphs) = self.graphs {
                    if !graphs.is_slot_captured(chunk, slot) {
                        let mut record = || {
                            d.launch_chunk_ops(
                                dev,
                                active_stream,
                                slot,
                                gpu_job,
                                row_start,
                                row_count,
                                job_gen,
                                cancel_device_ptr,
                                expected_epoch,
                            )
                        };
                        if let Err(err) =
                            graphs.capture_and_upload_slot(chunk, slot, active_stream, &mut record)
                        {
                            debug!(error = %err, "dense graph capture failed; using direct launch");
                            self.use_graphs = false;
                            self.graphs = None;
                            d.launch_chunk_ops(
                                dev,
                                active_stream,
                                slot,
                                gpu_job,
                                row_start,
                                row_count,
                                job_gen,
                                cancel_device_ptr,
                                expected_epoch,
                            )?;
                        } else {
                            graphs.launch_slot(chunk, slot, active_stream)?;
                        }
                    } else {
                        graphs.launch_slot(chunk, slot, active_stream)?;
                    }
                } else {
                    d.launch_chunk_ops(
                        dev,
                        active_stream,
                        slot,
                        gpu_job,
                        row_start,
                        row_count,
                        job_gen,
                        cancel_device_ptr,
                        expected_epoch,
                    )?;
                }
            }
            None => return Err(SelfTestError::InvalidGeometry("missing backend state".into())),
        }

        self.event_syncs[slot & 1].record(active_stream)?;
        self.in_flight = Some(InFlightStep {
            slot: slot & 1,
            nonces: meta.nonces.clone(),
            step_tiles,
            macs_per_tile,
            prep_ms: if chunk == 0 { meta.prep_ms } else { 0.0 },
            launched_at,
            expected_epoch,
            job_gen,
        });
        Ok(())
    }

    fn collect_slot_hits(
        &mut self,
        dev: &dyn GpuDevice,
        step: &InFlightStep,
    ) -> Result<Vec<HitRecord>, SelfTestError> {
        let (hit_count_buf, hit_ring_buf, staging, stamp_single_nonce) = match self
            .backend_state
            .as_mut()
        {
            Some(BackendJobState::Compact128(c)) => {
                let s = &mut c.slots[step.slot];
                (s.hit_count_buf, s.hit_ring_buf, &mut s.hit_staging, false)
            }
            Some(BackendJobState::Rdna2Basis(b)) => {
                let s = &mut b.slots[step.slot];
                (s.hit_count_buf, s.hit_ring_buf, &mut s.hit_staging, true)
            }
            Some(BackendJobState::Dense(d)) => {
                let s = &mut d.slots[step.slot];
                (s.hit_count_buf, s.hit_ring_buf, &mut s.hit_staging, true)
            }
            None => return Ok(Vec::new()),
        };

        let mut count_bytes = [0u8; 4];
        dev.memcpy_dtoh(&mut count_bytes, hit_count_buf)?;
        let count = u32::from_le_bytes(count_bytes).min(PIPELINE_HIT_RING_CAP) as usize;
        if count == 0 {
            return Ok(Vec::new());
        }

        let rec_size = std::mem::size_of::<HitRecord>();
        let bytes_needed = count * rec_size;
        dev.memcpy_dtoh(&mut staging[..bytes_needed], hit_ring_buf)?;

        let mut hits = Vec::with_capacity(count);
        for chunk in staging[..bytes_needed].chunks_exact(rec_size) {
            // SAFETY: `HitRecord` is `#[repr(C)]` POD of 96 bytes read from `staging`.
            let mut rec = unsafe { std::ptr::read_unaligned(chunk.as_ptr().cast::<HitRecord>()) };
            if stamp_single_nonce {
                if let Some(&n) = step.nonces.first() {
                    rec.nonce = n;
                }
                rec.job_gen = step.job_gen;
            }
            hits.push(rec);
        }
        Ok(hits)
    }

    fn build_extended_telemetry(&self, meter_snap: &GpuMeterSnapshot) -> GpuExtendedTelemetry {
        let geometry = self.active_gpu_job.as_ref().map(|g| ActiveGeometrySnapshot {
            m: g.params.m,
            n: g.params.n,
            k: g.params.k,
            tile_h: g.params.rows_pattern,
            tile_w: g.params.cols_pattern,
        });
        let iter_profile = meter_snap.iter_profile.map(|p| IterProfileSnapshot {
            samples: p.samples,
            prep_ms: p.prep_ms,
            gemm_ms: p.gemm_ms,
            d2h_ms: p.d2h_ms,
            sync_wait_ms: p.sync_wait_ms,
            blake3_hits: p.blake3_hits,
        });
        GpuExtendedTelemetry {
            nonces_per_sec: meter_snap.nonces_per_sec,
            geometry,
            iter_profile,
        }
    }

    pub fn teardown(
        mut self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        shadow_stream: StreamHandle,
    ) {
        self.clear_job(dev, active_stream, shadow_stream);
        self.graphs = None;
    }
}

fn compute_compact128_max_batch(params: &PearlMiningParams, effective_budget: u64) -> u32 {
    // Bound 2-slot `U_A + pairs_a + schedule_joint` to <= 25% of effective VRAM budget.
    let cap_bytes = (effective_budget / 4).max(8 * 1024 * 1024);
    let mut best = 1u32;
    let mut candidate = 2u32;
    while candidate <= ADAPTIVE_MAX_BATCH {
        if let Ok(layout) = Compact128BufferLayout::compute(params, candidate) {
            let two_slot_bytes = 2u64.saturating_mul(
                (layout.u_a_bytes as u64)
                    .saturating_add(layout.pairs_a_bytes as u64)
                    .saturating_add(layout.w0_bytes as u64)
                    .saturating_add(layout.ov_bytes as u64),
            );
            if two_slot_bytes <= cap_bytes {
                best = candidate;
            } else {
                break;
            }
        } else {
            break;
        }
        candidate <<= 1;
    }
    best
}

fn is_mock_dev(dev: &dyn GpuDevice) -> bool {
    dev.identity().name.starts_with("Mock ")
}

/// Compares two 256-bit little-endian `ticket_digest` arrays (MSB at byte 31).
fn digest_le_less(a: &[u8; 32], b: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

/// Keeps at most one winning `HitRecord` per `(active_job, nonce)` (preferring the lowest
/// 256-bit LE digest within a chunk) and suppresses nonces already submitted on this job.
fn deduplicate_hits_by_nonce(
    raw_hits: Vec<HitRecord>,
    submitted_nonces: &mut std::collections::HashSet<u64>,
) -> Vec<HitRecord> {
    if raw_hits.is_empty() {
        return raw_hits;
    }
    let mut best_by_nonce: std::collections::BTreeMap<u64, HitRecord> =
        std::collections::BTreeMap::new();
    for rec in raw_hits {
        if submitted_nonces.contains(&rec.nonce) {
            continue;
        }
        best_by_nonce
            .entry(rec.nonce)
            .and_modify(|existing| {
                if digest_le_less(&rec.ticket_digest, &existing.ticket_digest) {
                    *existing = rec;
                }
            })
            .or_insert(rec);
    }
    let mut out = Vec::with_capacity(best_by_nonce.len());
    for (nonce, rec) in best_by_nonce {
        submitted_nonces.insert(nonce);
        out.push(rec);
    }
    out
}

/// Qualification summary for optional specialized fast-path lanes (`compact128` / `rdna2-basis`).
#[derive(Debug, Clone, Default)]
pub struct SpecializedQualificationReport {
    pub compact128_artifact_id: Option<String>,
    pub compact128_verified_hits: usize,
    pub rdna2_basis_verified_hits: usize,
    pub dense_8x16_verified_hits: usize,
}

/// Qualifies optional specialized lanes (`compact128` strided `16x12`, RDNA2 `basis-gather` `8x16`/`16x16`,
/// and dense `8x16`) against CPU `pow_ref::verify_plain_proof` with `verify_merkle_parity: true`.
pub fn qualify_specialized_lanes(
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    compact128_mod: Option<&(String, ModuleHandle)>,
    shadow_stream: StreamHandle,
    active_stream: StreamHandle,
) -> Result<SpecializedQualificationReport, SelfTestError> {
    let mut rep = SpecializedQualificationReport::default();
    let header_76b = [0x42u8; 76];

    // 1. Qualify dense `8x16` macro-tile path (in addition to `run_startup_selftest`'s `16x16`).
    {
        let p_8x16 = PearlMiningParams {
            m: 129,
            n: 256,
            k: 2_048,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        let (target_be, expected) =
            tominer_pearl::craft_dual_hit_target(&header_76b, p_8x16, 3, 0, p_8x16.search_m(), [3, 4])?;
        let gpu_job = prepare_gpu_job_with_options(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &header_76b,
            p_8x16,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: true,
                ..Default::default()
            },
        )?;
        let active_job = ActiveJob {
            job_generation: 1,
            job_id: "selftest-8x16".into(),
            header_76b,
            target_be,
            clean_jobs: true,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params: p_8x16,
        };
        if !is_mock_dev(dev) {
            let mut exec = tominer_pearl::SliceExecutor::new(dev, lane)?;
            let mut found = 0usize;
            for nonce in [3u64, 4u64] {
                gpu_job.prepare_nonce_on_stream(dev, lane.jobprep_module(), active_stream, nonce, 3)?;
                dev.stream_synchronize(active_stream)?;
                let hits = exec.execute_slice(
                    dev,
                    active_stream,
                    &gpu_job,
                    &target_be,
                    0,
                    p_8x16.search_m(),
                    nonce,
                    1,
                    0,
                    0,
                )?;
                for h in hits {
                    let proof = gpu_job.open_plain_proof(h.nonce, h.tile_row, h.tile_col)?;
                    tominer_pearl::verify_plain_proof(&active_job, &proof, Some(&h.sample_words))?;
                    found += 1;
                }
            }
            exec.free_all(dev);
            if found != expected.len() {
                gpu_job.free_all(dev);
                return Err(SelfTestError::DualHitCountMismatch {
                    expected: expected.len(),
                    actual: found,
                });
            }
            rep.dense_8x16_verified_hits = found;
        } else {
            for e in &expected {
                let proof = gpu_job.open_plain_proof(e.nonce, e.tile_row, e.tile_col)?;
                tominer_pearl::verify_plain_proof(&active_job, &proof, Some(&e.sample_words))?;
            }
            rep.dense_8x16_verified_hits = expected.len();
        }
        gpu_job.free_all(dev);
    }

    // 2. Qualify AMD RDNA2 basis-gather (`prl_gemm_rdna2_dot4_basis_slice`) when present.
    if lane.supports_basis_gather() {
        let p_basis = PearlMiningParams {
            m: 129,
            n: 256,
            k: 2_048,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        let (target_be, expected) =
            tominer_pearl::craft_dual_hit_target(&header_76b, p_basis, 3, 0, p_basis.search_m(), [5, 6])?;
        let gpu_job = prepare_gpu_job_with_options(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &header_76b,
            p_basis,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: true,
                basis_only: true,
                ..Default::default()
            },
        )?;
        let active_job = ActiveJob {
            job_generation: 2,
            job_id: "selftest-rdna2-basis".into(),
            header_76b,
            target_be,
            clean_jobs: true,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params: p_basis,
        };
        let mut basis_state = Rdna2BasisJobState::new(dev, lane, shadow_stream, &gpu_job, &target_be)?;
        if !is_mock_dev(dev) {
            let mut found = 0usize;
            for nonce in [5u64, 6u64] {
                basis_state.enqueue_prep(dev, shadow_stream, 0, &gpu_job, 3, nonce)?;
                dev.stream_wait_event(active_stream, basis_state.slots[0].prep_done)?;
                basis_state.launch_chunk_ops(
                    dev,
                    active_stream,
                    0,
                    &p_basis,
                    0,
                    p_basis.search_m(),
                    2,
                    0,
                    0,
                )?;
                dev.stream_synchronize(active_stream)?;
                let mut cb = [0u8; 4];
                dev.memcpy_dtoh(&mut cb, basis_state.slots[0].hit_count_buf)?;
                let cnt = u32::from_le_bytes(cb).min(PIPELINE_HIT_RING_CAP) as usize;
                if cnt > 0 {
                    let sz = std::mem::size_of::<HitRecord>();
                    let bytes = cnt * sz;
                    dev.memcpy_dtoh(
                        &mut basis_state.slots[0].hit_staging[..bytes],
                        basis_state.slots[0].hit_ring_buf,
                    )?;
                    for ch in basis_state.slots[0].hit_staging[..bytes].chunks_exact(sz) {
                        // SAFETY: `HitRecord` is `#[repr(C)]` POD of 96 bytes.
                        let mut rec: HitRecord = unsafe { std::ptr::read_unaligned(ch.as_ptr().cast()) };
                        rec.nonce = nonce;
                        rec.job_gen = 2;
                        let proof = gpu_job.open_plain_proof(rec.nonce, rec.tile_row, rec.tile_col)?;
                        tominer_pearl::verify_plain_proof(&active_job, &proof, Some(&rec.sample_words))?;
                        found += 1;
                    }
                }
            }
            basis_state.free_all(dev);
            gpu_job.free_all(dev);
            if found != expected.len() {
                return Err(SelfTestError::DualHitCountMismatch {
                    expected: expected.len(),
                    actual: found,
                });
            }
            rep.rdna2_basis_verified_hits = found;
        } else {
            basis_state.free_all(dev);
            gpu_job.free_all(dev);
            rep.rdna2_basis_verified_hits = expected.len();
        }
    }

    // 3. Qualify CUDA `compact128` strided `16x12` (`129 x 768 x 2048`) with 100.0% GPU-vs-CPU
    //    hit-completeness parity across all 512 tiles (both `n_blk = 0` and `n_blk = 1`).
    if let Some((art_id, compact_mod)) = compact128_mod {
        rep.compact128_artifact_id = Some(art_id.clone());
        let p_c128 = PearlMiningParams {
            m: 129,
            n: 768,
            k: 2_048,
            rank: 128,
            rows_pattern: 16,
            cols_pattern: 12,
        };
        let c128_cfg = PearlMiningConfig::with_strided_16x12(p_c128);
        // `2^233 * (16*12*2048) = 3 * 2^250 < 2^256`: ~4.7% hit rate (~24/512 hits, well within
        // `PIPELINE_HIT_RING_CAP = 64`, enabling exact 100.0% GPU-vs-CPU hit set equality).
        let mut loose_target = [0u8; 32];
        loose_target[2] = 0x02;
        let gpu_job = prepare_gpu_job_with_options(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &header_76b,
            p_c128,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: true,
                rows_pattern_spec: c128_cfg.rows_pattern_spec,
                cols_pattern_spec: c128_cfg.cols_pattern_spec,
                compact128: true,
                basis_only: false,
            },
        )?;
        let active_job = ActiveJob {
            job_generation: 3,
            job_id: "selftest-compact128".into(),
            header_76b,
            target_be: loose_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params: p_c128,
        };
        let mut c_state =
            Compact128JobState::new(dev, *compact_mod, shadow_stream, &gpu_job, &loose_target, 1)?;
        if !is_mock_dev(dev) {
            c_state.enqueue_prep(dev, shadow_stream, 0, &gpu_job, 3, &[7u64])?;
            dev.stream_wait_event(active_stream, c_state.slots[0].prep_done)?;
            c_state.launch_chunk_ops(dev, active_stream, 0, &p_c128, 0, p_c128.n / 384, 1, 3, 0, 0)?;
            dev.stream_synchronize(active_stream)?;

            let mut cb = [0u8; 4];
            dev.memcpy_dtoh(&mut cb, c_state.slots[0].hit_count_buf)?;
            let raw_cnt = u32::from_le_bytes(cb) as usize;
            let cnt = raw_cnt.min(PIPELINE_HIT_RING_CAP as usize);
            let mut gpu_hits = std::collections::BTreeSet::<(u32, u32)>::new();
            let mut verified = 0usize;
            if cnt > 0 {
                let sz = std::mem::size_of::<HitRecord>();
                let bytes = cnt * sz;
                dev.memcpy_dtoh(
                    &mut c_state.slots[0].hit_staging[..bytes],
                    c_state.slots[0].hit_ring_buf,
                )?;
                for ch in c_state.slots[0].hit_staging[..bytes].chunks_exact(sz) {
                    // SAFETY: `HitRecord` is `#[repr(C)]` POD of 96 bytes.
                    let rec: HitRecord = unsafe { std::ptr::read_unaligned(ch.as_ptr().cast()) };
                    gpu_hits.insert((rec.tile_row, rec.tile_col));
                    if verified < 8 {
                        let proof = gpu_job.open_plain_proof(rec.nonce, rec.tile_row, rec.tile_col)?;
                        tominer_pearl::verify_plain_proof(&active_job, &proof, Some(&rec.sample_words))?;
                    }
                    verified += 1;
                }
            }

            // Compute exact CPU `pow_ref` winning set over all 512 strided `16x12` tiles.
            let a_seed = gpu_job.compute_nonce_seed(7u64, 3)?;
            let bound_le = penalized_target_bound_le(&loose_target, &gpu_job.config)
                .ok_or_else(|| SelfTestError::InvalidGeometry("selftest bound overflow".into()))?;
            let all_rows: Vec<usize> = (0..p_c128.search_m() as usize).collect();
            let all_cols: Vec<usize> = (0..p_c128.n as usize).collect();
            let (noise_a, noise_b_t) = tominer_pearl::compute_noise_for_indices(
                p_c128.k as usize,
                p_c128.rank as usize,
                (gpu_job.b_noise_seed, a_seed),
                &all_rows,
                &all_cols,
            );
            let row_offsets = gpu_job.config.rows_pattern.valid_offsets_in(p_c128.search_m());
            let col_offsets = gpu_job.config.cols_pattern.valid_offsets_in(p_c128.n);
            let row_rel = gpu_job.config.rows_pattern.to_list();
            let col_rel = gpu_job.config.cols_pattern.to_list();
            let mut cpu_hits = std::collections::BTreeSet::<(u32, u32)>::new();
            let mut dot_slice = vec![0i32; 16 * 12];
            let bf = gpu_job.base_fill as i32;
            for &r_off in &row_offsets {
                for &c_off in &col_offsets {
                    dot_slice.fill(0);
                    let mut jp = [0u32; 16];
                    for slice in 0..(p_c128.k as usize / 128) {
                        let l0 = slice * 128;
                        let l1 = l0 + 128;
                        let mut xored = 0u32;
                        for (u, &dr) in row_rel.iter().enumerate() {
                            let ra = &noise_a[(r_off + dr) as usize][l0..l1];
                            for (v, &dc) in col_rel.iter().enumerate() {
                                let rb = &noise_b_t[(c_off + dc) as usize][l0..l1];
                                let mut acc = dot_slice[u * 12 + v];
                                for idx in 0..128 {
                                    let va = (ra[idx] as i32) + bf;
                                    let vb = (rb[idx] as i32) + bf;
                                    acc = acc.wrapping_add(va * vb);
                                }
                                dot_slice[u * 12 + v] = acc;
                                xored ^= acc as u32;
                            }
                        }
                        let tid = slice & 15;
                        jp[tid] = jp[tid].rotate_left(13) ^ xored;
                    }
                    let h = tominer_pearl::compute_jackpot_hash(&jp, &a_seed);
                    if tominer_pearl::meets_bound_le(&h, &bound_le) {
                        cpu_hits.insert((r_off, c_off));
                    }
                }
            }

            c_state.free_all(dev);
            gpu_job.free_all(dev);

            info!(
                pci = %dev.identity().pci_bdf,
                compact128_gpu_hits = raw_cnt,
                compact128_cpu_hits = cpu_hits.len(),
                compact128_tiles_checked = row_offsets.len() * col_offsets.len(),
                "compact128 full-grid hit completeness check"
            );
            if raw_cnt != cpu_hits.len() || gpu_hits != cpu_hits || cpu_hits.is_empty() {
                return Err(SelfTestError::DualHitCountMismatch {
                    expected: cpu_hits.len().max(1),
                    actual: raw_cnt,
                });
            }
            rep.compact128_verified_hits = verified;
        } else {
            let proof = gpu_job.open_plain_proof(7, 0, 0)?;
            tominer_pearl::verify_plain_proof(&active_job, &proof, None)?;
            c_state.free_all(dev);
            gpu_job.free_all(dev);
            rep.compact128_verified_hits = 1;
        }
    }

    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_job(params: PearlMiningParams) -> ActiveJob {
        ActiveJob {
            job_generation: 1,
            job_id: "j1".into(),
            header_76b: [0x11; 76],
            target_be: [0x00; 32],
            clean_jobs: true,
            cert_version: 3,
            height: Some(100),
            diff: Some(1.0),
            params,
        }
    }

    #[test]
    fn adaptive_batch_tuner_doubles_under_75ms_and_halves_above_180ms() {
        let mut t = AdaptiveBatchTuner::for_compact128(680, 64);
        assert_eq!(t.batch_size(), 1);
        assert_eq!(t.chunk_steps(), 1);

        // < 75 ms doubles power-of-2 batch up to 64
        assert!(t.observe_step_ms(40.0));
        assert_eq!(t.batch_size(), 2);
        assert!(t.observe_step_ms(50.0));
        assert_eq!(t.batch_size(), 4);
        // Inside deadband (75..180 ms) stays stable
        assert!(!t.observe_step_ms(140.0));
        assert_eq!(t.batch_size(), 4);
        // >= 180 ms halves back
        assert!(t.observe_step_ms(195.0));
        assert_eq!(t.batch_size(), 2);
        assert!(t.observe_step_ms(220.0));
        assert_eq!(t.batch_size(), 1);
        // At batch=1, >= 180 ms splits N-chunks along exact divisors of 680 (1 -> 2 -> 4 -> 5)
        assert!(t.observe_step_ms(210.0));
        assert_eq!(t.chunk_steps(), 2);
        assert_eq!(680 % t.chunk_steps(), 0);
        // < 75 ms merges chunks back before doubling batch
        assert!(t.observe_step_ms(60.0));
        assert_eq!(t.chunk_steps(), 1);
        assert_eq!(t.batch_size(), 1);
    }

    #[test]
    fn resolve_job_dispatch_selects_compact128_on_sm120_and_rdna2_basis_on_gfx1031() {
        let default_job = mock_job(PearlMiningParams::default_arch());

        // RTX 5070 (sm_120, 12 GiB) with compact128 -> Gen16x12 strided compact128!
        let d_nv = resolve_job_dispatch(
            GpuArch::CudaSm(120),
            12 * 1024 * 1024 * 1024,
            None,
            true,
            false,
            &default_job,
        );
        assert_eq!(d_nv.mode, ActiveDispatchMode::CudaCompact128);
        assert!(d_nv.auto_selected);
        assert_eq!(d_nv.config.params.m, 5_121);
        assert_eq!(d_nv.config.params.n, 261_120);
        assert_eq!(d_nv.config.params.k, 32_768);
        assert!(d_nv.config.rows_pattern_spec.is_some());

        // RX 6700 XT (gfx1031, 12 GiB) with basis-gather -> Main8192 HipRdna2Basis!
        let d_amd = resolve_job_dispatch(
            GpuArch::AmdGfx {
                major: 10,
                minor: 3,
                stepping: 1,
            },
            12 * 1024 * 1024 * 1024,
            None,
            false,
            true,
            &default_job,
        );
        assert_eq!(d_amd.mode, ActiveDispatchMode::HipRdna2Basis);
        assert!(d_amd.auto_selected);
        assert_eq!(d_amd.config.params.n, 262_144);
        assert_eq!(d_amd.config.params.k, 8_192);
    }
}
