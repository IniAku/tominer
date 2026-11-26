//! Async 2-slot ping-pong GPU execution pipeline with pre-captured CUDA/HIP Graphs,
//! `AdaptiveEventSync`, `150 ms` target adaptive batch/chunk tuning, `compact128` CUDA dispatch,
//! RDNA2 rank-128 basis-gather dispatch, and dense macro-tiled fallback (`P0-1`, `P0-2`, `P0-4`, `P1-1`).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use tominer_core::protocol::{ActiveJob, PearlMiningConfig, PearlMiningParams};
use tominer_core::types::{ActiveGeometrySnapshot, GpuExtendedTelemetry, IterProfileSnapshot};
use tominer_hal::hip::{
    launch_hip_basis_slice, launch_hip_gen_basis_b, launch_hip_gen_basis_b_rdna3_rm,
    launch_hip_gen_basis_b_rdna4_rm, launch_hip_gen_basis_b_rm, launch_hip_gen_pack_a_rdna3_k16,
    launch_hip_gen_pack_a_rdna4_k64, launch_hip_gen_pack_b_rdna3_k16,
    launch_hip_gen_pack_b_rdna4_k64, launch_hip_gen_pairs, launch_hip_rdna2_basis_strided_8x16,
    launch_hip_rdna3_wmma_basis_strided_8x16, launch_hip_rdna3_wmma_strided_8x16,
    launch_hip_rdna4_wmma_w64_basis_strided_8x16, launch_hip_rdna4_wmma_w64_strided_8x16,
    launch_hip_seeds_pack_a, launch_hip_seeds_pack_a_rdna3_rm, launch_hip_seeds_pack_a_rdna4_rm,
    launch_hip_seeds_pack_a_rm, rdna2_basis_a_rm_bytes, rdna2_basis_b_rm_bytes,
    rdna2_basis_macro_tile_dims, rdna3_basis_a_rm_bytes, rdna3_basis_b_rm_bytes,
    rdna4_basis_a_rm_bytes, rdna4_basis_b_rm_bytes, HipBasisSliceArgs,
    HipRdna2BasisStrided8x16Args, HipWmmaBasisStrided8x16Args, HipWmmaStrided8x16Args,
    HIP_SYMBOL_GEN_BASIS_B, HIP_SYMBOL_GEN_BASIS_B_RDNA3_RM, HIP_SYMBOL_GEN_BASIS_B_RDNA4_RM,
    HIP_SYMBOL_GEN_BASIS_B_RM, HIP_SYMBOL_GEN_PACK_A_RDNA3_K16, HIP_SYMBOL_GEN_PACK_A_RDNA4_K64,
    HIP_SYMBOL_GEN_PACK_B_RDNA3_K16, HIP_SYMBOL_GEN_PACK_B_RDNA4_K64, HIP_SYMBOL_GEN_PAIRS,
    HIP_SYMBOL_RDNA2_BASIS_SLICE, HIP_SYMBOL_RDNA2_BASIS_STRIDED_8X16,
    HIP_SYMBOL_RDNA3_WMMA_BASIS_STRIDED_8X16, HIP_SYMBOL_RDNA3_WMMA_STRIDED_8X16,
    HIP_SYMBOL_RDNA4_WMMA_W64_BASIS_STRIDED_8X16, HIP_SYMBOL_RDNA4_WMMA_W64_STRIDED_8X16,
    HIP_SYMBOL_SEEDS_PACK_A_RDNA3_RM, HIP_SYMBOL_SEEDS_PACK_A_RDNA4_RM,
    HIP_SYMBOL_SEEDS_PACK_A_RM,
};
use tominer_hal::{
    CompiledLane, DeviceBuf, EventHandle, EventSync, FunctionHandle, GpuArch, GpuDevice, HalError,
    HitRecord, LaunchDims, ModuleHandle, PingPongGraphs, PinnedBuf, StreamHandle, StreamPriority,
    SyncPolicy,
};
use tominer_pearl::{
    compute_header_hash, estimate_vram_bytes, penalized_target_bound_le,
    prepare_gpu_job_with_options, select_auto_geometry, validate_compact128_geometry,
    Compact128BufferLayout, FrozenNonceFrame, GpuHashrateMeter, GpuMeterSnapshot, JobPrepError,
    JobPrepOptions, PreparedGpuJob, SelfTestError, COMPACT128_CTA_SMEM_BYTES,
    COMPACT128_SM75_CTA_SMEM_BYTES, VRAM_GUARD_HEADROOM_BYTES,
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
    /// AMD RDNA2 (`gfx103x`) rank-128 basis-gather (`prl_gemm_rdna2_dot4_basis_strided_8x16` or
    /// legacy contiguous `prl_gemm_rdna2_dot4_basis_slice`).
    HipRdna2Basis,
    /// AMD RDNA3/4 (`gfx11xx`/`gfx12xx`) basis-resident rank-128 WMMA strided `8x16` (`base_fill=+63`,
    /// `< 150 MiB` total VRAM, `8-32 MiB` Infinity-Cache `U_B`).
    HipWmmaBasis,
    /// AMD RDNA3/4 (`gfx11xx`/`gfx12xx`) K-panel packed-WMMA strided `8x16` fallback (`rank > 128`).
    HipWmmaPacked,
    /// Universal dense macro-tiled CUDA/HIP/Mock dispatch.
    DenseMacroTile,
}

impl ActiveDispatchMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CudaCompact128 => "compact128",
            Self::HipRdna2Basis => "rdna2-basis",
            Self::HipWmmaBasis => "hip-wmma-basis",
            Self::HipWmmaPacked => "hip-wmma-packed",
            Self::DenseMacroTile => "dense-macro",
        }
    }
}

/// Capabilities probed from the loaded GPU lane + optional `compact128` module for dispatch routing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LaneDispatchCaps {
    pub has_compact128: bool,
    pub supports_rdna2_basis: bool,
    pub supports_rdna2_strided_8x16: bool,
    pub supports_rdna3_wmma_basis: bool,
    pub supports_rdna4_wmma_basis: bool,
    pub supports_rdna3_wmma_packed: bool,
    pub supports_rdna4_wmma_packed: bool,
}

impl LaneDispatchCaps {
    pub fn from_lane(lane: &dyn CompiledLane, has_compact128: bool) -> Self {
        Self {
            has_compact128,
            supports_rdna2_basis: lane.supports_basis_gather(),
            supports_rdna2_strided_8x16: lane.supports_rdna2_strided_8x16(),
            supports_rdna3_wmma_basis: lane.supports_rdna3_wmma_basis(),
            supports_rdna4_wmma_basis: lane.supports_rdna4_wmma_basis(),
            supports_rdna3_wmma_packed: lane.supports_rdna3_wmma_packed(),
            supports_rdna4_wmma_packed: lane.supports_rdna4_wmma_packed(),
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
    caps: LaneDispatchCaps,
    pool_job: &ActiveJob,
) -> ResolvedJobDispatch {
    let pool_explicit = pool_job.params != PearlMiningParams::default_arch();
    let effective_budget = effective_budget(free_vram_bytes, vram_budget_mib);

    if !pool_explicit {
        let basis_capable = caps.has_compact128
            || caps.supports_rdna2_basis
            || caps.supports_rdna2_strided_8x16
            || caps.supports_rdna3_wmma_basis
            || caps.supports_rdna4_wmma_basis;
        let auto = select_auto_geometry(arch, free_vram_bytes, vram_budget_mib, basis_capable);
        let p = auto.config.params;

        let compact128_cta_n: u32 = if matches!(arch, GpuArch::CudaSm(75)) {
            256
        } else {
            384
        };
        if caps.has_compact128
            && auto.compact128
            && auto.config.rows_pattern_spec.is_some()
            && auto.config.cols_pattern_spec.is_some()
            && p.search_m() >= 128
            && p.search_m() % 128 == 0
            && p.n >= compact128_cta_n
            && p.n % compact128_cta_n == 0
            && p.k >= 2048
            && p.k % 128 == 0
        {
            return ResolvedJobDispatch {
                config: auto.config,
                mode: ActiveDispatchMode::CudaCompact128,
                auto_selected: true,
            };
        }

        if caps.supports_rdna2_strided_8x16
            && auto.config.is_strided_rdna2_8x16()
            && p.rank == 128
            && p.k >= 128
            && p.k % 128 == 0
        {
            return ResolvedJobDispatch {
                config: auto.config,
                mode: ActiveDispatchMode::HipRdna2Basis,
                auto_selected: true,
            };
        }

        if caps.supports_rdna2_basis
            && p.rank == 128
            && rdna2_basis_macro_tile_dims(p.rows_pattern, p.cols_pattern).is_some()
        {
            return ResolvedJobDispatch {
                config: PearlMiningConfig::from_params(p),
                mode: ActiveDispatchMode::HipRdna2Basis,
                auto_selected: true,
            };
        }

        if caps.supports_rdna3_wmma_basis
            && matches!(arch, GpuArch::AmdGfx { major: 11, .. })
            && auto.config.is_strided_rdna3_8x16()
            && p.rank == 128
            && p.search_m() >= 128
            && p.search_m() % 128 == 0
            && p.n >= 256
            && p.n % 256 == 0
            && p.k >= 128
            && p.k % 128 == 0
        {
            return ResolvedJobDispatch {
                config: auto.config,
                mode: ActiveDispatchMode::HipWmmaBasis,
                auto_selected: true,
            };
        }

        if caps.supports_rdna4_wmma_basis
            && matches!(arch, GpuArch::AmdGfx { major: 12, .. })
            && auto.config.is_strided_rdna4_8x16()
            && p.rank == 128
            && p.search_m() >= 256
            && p.search_m() % 256 == 0
            && p.n >= 256
            && p.n % 256 == 0
            && p.k >= 128
            && p.k % 128 == 0
        {
            return ResolvedJobDispatch {
                config: auto.config,
                mode: ActiveDispatchMode::HipWmmaBasis,
                auto_selected: true,
            };
        }

        if caps.supports_rdna3_wmma_packed
            && matches!(arch, GpuArch::AmdGfx { major: 11, .. })
            && auto.config.is_strided_rdna3_8x16()
            && p.rank >= 128
            && p.rank <= 256
            && p.rank.is_power_of_two()
            && p.search_m() >= 128
            && p.search_m() % 128 == 0
            && p.n >= 256
            && p.n % 256 == 0
            && p.k >= 128
            && p.k % 128 == 0
        {
            return ResolvedJobDispatch {
                config: auto.config,
                mode: ActiveDispatchMode::HipWmmaPacked,
                auto_selected: true,
            };
        }

        if caps.supports_rdna4_wmma_packed
            && matches!(arch, GpuArch::AmdGfx { major: 12, .. })
            && auto.config.is_strided_rdna4_8x16()
            && p.rank >= 128
            && p.rank <= 256
            && p.rank.is_power_of_two()
            && p.search_m() >= 256
            && p.search_m() % 256 == 0
            && p.n >= 256
            && p.n % 256 == 0
            && p.k >= 128
            && p.k % 128 == 0
        {
            return ResolvedJobDispatch {
                config: auto.config,
                mode: ActiveDispatchMode::HipWmmaPacked,
                auto_selected: true,
            };
        }

        return ResolvedJobDispatch {
            config: PearlMiningConfig::from_params(p),
            mode: ActiveDispatchMode::DenseMacroTile,
            auto_selected: true,
        };
    }

    // Pool pushed explicit `pearl.set_mining_params`: preserve exact `(m, n, k, rank, h, w)`.
    let p = pool_job.params;
    if caps.has_compact128 && matches!(arch, GpuArch::CudaSm(75))
        && p.rows_pattern == 16
        && p.cols_pattern == 8
        && p.rank == 128
        && p.search_m() >= 128
        && p.search_m() % 128 == 0
        && p.n >= 256
        && p.n % 256 == 0
        && p.k >= 2048
        && p.k % 128 == 0
    {
        return ResolvedJobDispatch {
            config: PearlMiningConfig::with_strided_turing_16x8(p),
            mode: ActiveDispatchMode::CudaCompact128,
            auto_selected: false,
        };
    }
    if caps.has_compact128
        && !matches!(arch, GpuArch::CudaSm(75))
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

    if caps.supports_rdna2_basis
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

    if caps.supports_rdna3_wmma_basis
        && matches!(arch, GpuArch::AmdGfx { major: 11, .. })
        && p.rows_pattern == 8
        && p.cols_pattern == 16
        && p.rank == 128
        && p.search_m() >= 128
        && p.search_m() % 128 == 0
        && p.n >= 256
        && p.n % 256 == 0
        && p.k >= 128
        && p.k % 128 == 0
    {
        return ResolvedJobDispatch {
            config: PearlMiningConfig::with_strided_rdna3_8x16(p),
            mode: ActiveDispatchMode::HipWmmaBasis,
            auto_selected: false,
        };
    }

    if caps.supports_rdna4_wmma_basis
        && matches!(arch, GpuArch::AmdGfx { major: 12, .. })
        && p.rows_pattern == 8
        && p.cols_pattern == 16
        && p.rank == 128
        && p.search_m() >= 256
        && p.search_m() % 256 == 0
        && p.n >= 256
        && p.n % 256 == 0
        && p.k >= 128
        && p.k % 128 == 0
    {
        return ResolvedJobDispatch {
            config: PearlMiningConfig::with_strided_rdna4_8x16(p),
            mode: ActiveDispatchMode::HipWmmaBasis,
            auto_selected: false,
        };
    }

    if caps.supports_rdna3_wmma_packed
        && matches!(arch, GpuArch::AmdGfx { major: 11, .. })
        && p.rows_pattern == 8
        && p.cols_pattern == 16
        && p.rank >= 128
        && p.rank <= 256
        && p.rank.is_power_of_two()
        && p.search_m() >= 128
        && p.search_m() % 128 == 0
        && p.n >= 256
        && p.n % 256 == 0
        && p.k >= 128
        && p.k % 128 == 0
    {
        let peak_vram = estimate_vram_bytes(&p, false)
            .saturating_add((p.search_m() as u64).saturating_mul(p.k as u64));
        if peak_vram <= effective_budget {
            return ResolvedJobDispatch {
                config: PearlMiningConfig::with_strided_rdna3_8x16(p),
                mode: ActiveDispatchMode::HipWmmaPacked,
                auto_selected: false,
            };
        }
    }

    if caps.supports_rdna4_wmma_packed
        && matches!(arch, GpuArch::AmdGfx { major: 12, .. })
        && p.rows_pattern == 8
        && p.cols_pattern == 16
        && p.rank >= 128
        && p.rank <= 256
        && p.rank.is_power_of_two()
        && p.search_m() >= 256
        && p.search_m() % 256 == 0
        && p.n >= 256
        && p.n % 256 == 0
        && p.k >= 128
        && p.k % 128 == 0
    {
        let peak_vram = estimate_vram_bytes(&p, false)
            .saturating_add((p.search_m() as u64).saturating_mul(p.k as u64));
        if peak_vram <= effective_budget {
            return ResolvedJobDispatch {
                config: PearlMiningConfig::with_strided_rdna4_8x16(p),
                mode: ActiveDispatchMode::HipWmmaPacked,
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
    double_thresh_ms: f64,
    halve_thresh_ms: f64,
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
            double_thresh_ms: ADAPTIVE_DOUBLE_THRESH_MS,
            halve_thresh_ms: ADAPTIVE_HALVE_THRESH_MS,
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
            double_thresh_ms: ADAPTIVE_DOUBLE_THRESH_MS,
            halve_thresh_ms: ADAPTIVE_HALVE_THRESH_MS,
        }
    }

    /// Overrides the step-duration double/merge threshold (used with `with_halve_thresh_ms` for
    /// persistent-CTA kernels with `< 2 ms` cooperative cancellation).
    pub fn with_double_thresh_ms(mut self, double_ms: f64) -> Self {
        if double_ms.is_finite() && double_ms > 0.0 && double_ms < self.halve_thresh_ms {
            self.double_thresh_ms = double_ms;
        }
        self
    }

    /// Overrides the step-duration halve threshold (e.g. `600 ms` for kernels with
    /// `< 2 ms` VRAM cooperative cancellation so full-nonce launches maximize
    /// throughput while staying safely below Windows WDDM's `2000 ms` TDR).
    pub fn with_halve_thresh_ms(mut self, halve_ms: f64) -> Self {
        if halve_ms.is_finite() && halve_ms > self.double_thresh_ms {
            self.halve_thresh_ms = halve_ms;
        }
        self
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
            } else if step_ms >= self.halve_thresh_ms && self.slice_rows > self.min_rows {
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
        if step_ms < self.double_thresh_ms {
            if self.chunk_div_idx > 0 {
                // Guard against oscillation when non-standard `n` produces an adjacent divisor
                // jump larger than `halve_thresh_ms / double_thresh_ms`.
                let cur_divs = self.chunk_divisors[self.chunk_div_idx] as f64;
                let next_divs = self.chunk_divisors[self.chunk_div_idx - 1] as f64;
                if step_ms * (cur_divs / next_divs) < self.halve_thresh_ms * 0.90 {
                    self.chunk_div_idx -= 1;
                    return true;
                }
                return false;
            }
            if self.batch_exp < self.max_batch_exp {
                self.batch_exp += 1;
                return true;
            }
        } else if step_ms >= self.halve_thresh_ms {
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

/// RAII guard that frees a `DeviceBuf` on drop unless disarmed via `take()`.
struct DeviceBufGuard<'a> {
    dev: &'a dyn GpuDevice,
    buf: DeviceBuf,
    armed: bool,
}

impl<'a> DeviceBufGuard<'a> {
    fn alloc(dev: &'a dyn GpuDevice, bytes: usize, align: usize) -> Result<Self, HalError> {
        Ok(Self {
            dev,
            buf: dev.alloc_device(bytes, align)?,
            armed: true,
        })
    }

    fn take(mut self) -> DeviceBuf {
        self.armed = false;
        self.buf
    }
}

impl Drop for DeviceBufGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.dev.free_device(self.buf);
        }
    }
}

/// RAII guard that frees a `PinnedBuf` on drop unless disarmed via `take()`.
struct PinnedBufGuard<'a> {
    dev: &'a dyn GpuDevice,
    buf: PinnedBuf,
    armed: bool,
}

impl<'a> PinnedBufGuard<'a> {
    fn alloc(dev: &'a dyn GpuDevice, bytes: usize) -> Result<Self, HalError> {
        Ok(Self {
            dev,
            buf: dev.alloc_pinned_mapped(bytes)?,
            armed: true,
        })
    }

    fn take(mut self) -> PinnedBuf {
        self.armed = false;
        self.buf
    }
}

impl Drop for PinnedBufGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.dev.free_pinned_mapped(self.buf);
        }
    }
}

/// RAII guard that destroys an `EventHandle` on drop unless disarmed via `take()`.
struct EventGuard<'a> {
    dev: &'a dyn GpuDevice,
    ev: EventHandle,
    armed: bool,
}

impl<'a> EventGuard<'a> {
    fn create(dev: &'a dyn GpuDevice, timing: bool) -> Result<Self, HalError> {
        Ok(Self {
            dev,
            ev: dev.create_event(timing)?,
            armed: true,
        })
    }

    fn take(mut self) -> EventHandle {
        self.armed = false;
        self.ev
    }
}

impl Drop for EventGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.dev.destroy_event(self.ev);
        }
    }
}

/// RAII guard that destroys a `StreamHandle` on drop unless disarmed via `take()`.
struct StreamGuard<'a> {
    dev: &'a dyn GpuDevice,
    stream: StreamHandle,
    armed: bool,
}

impl<'a> StreamGuard<'a> {
    fn create(dev: &'a dyn GpuDevice, priority: StreamPriority) -> Result<Self, HalError> {
        Ok(Self {
            dev,
            stream: dev.create_stream(priority)?,
            armed: true,
        })
    }

    fn take(mut self) -> StreamHandle {
        self.armed = false;
        self.stream
    }
}

impl Drop for StreamGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.dev.destroy_stream(self.stream);
        }
    }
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
    hit_count_pinned: PinnedBuf,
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

        let u_a_buf = DeviceBufGuard::alloc(dev, layout.u_a_bytes.max(64), 256)?;
        let pairs_a_buf = DeviceBufGuard::alloc(dev, layout.pairs_a_bytes.max(64) + 64, 64)?;
        let schedule_joint_buf =
            DeviceBufGuard::alloc(dev, layout.schedule_joint_bytes.max(64), 256)?;
        let seeds_a_dev = DeviceBufGuard::alloc(dev, seeds_bytes.max(64), 64)?;
        let nonces_dev = DeviceBufGuard::alloc(dev, nonces_bytes.max(64), 64)?;
        let seeds_a_pinned = PinnedBufGuard::alloc(dev, seeds_bytes.max(64))?;
        let nonces_pinned = PinnedBufGuard::alloc(dev, nonces_bytes.max(64))?;
        let hit_ring_buf = DeviceBufGuard::alloc(dev, ring_bytes, 256)?;
        let hit_count_buf = DeviceBufGuard::alloc(dev, 4, 64)?;
        let hit_count_pinned = PinnedBufGuard::alloc(dev, 64)?;
        let prep_done = EventGuard::create(dev, false)?;

        Ok(Self {
            batch_cap,
            u_a_buf: u_a_buf.take(),
            pairs_a_buf: pairs_a_buf.take(),
            schedule_joint_buf: schedule_joint_buf.take(),
            seeds_a_dev: seeds_a_dev.take(),
            nonces_dev: nonces_dev.take(),
            seeds_a_pinned: seeds_a_pinned.take(),
            nonces_pinned: nonces_pinned.take(),
            hit_ring_buf: hit_ring_buf.take(),
            hit_count_buf: hit_count_buf.take(),
            hit_count_pinned: hit_count_pinned.take(),
            hit_staging: vec![0u8; ring_bytes],
            prep_done: prep_done.take(),
        })
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let _ = dev.destroy_event(self.prep_done);
        let _ = dev.free_pinned_mapped(self.hit_count_pinned);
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
    params: PearlMiningParams,
    /// CTA column tile width (`256` on Turing `sm_75`, `384` on Ampere/Ada/Hopper/Blackwell `sm_80+`).
    cta_n: u32,
    /// CTA dynamic SMEM launch bytes (`61,440 B` on `sm_75`, `101,376 B` on `sm_80+`).
    cta_smem_bytes: u32,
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

        let b_seed_buf = DeviceBufGuard::alloc(dev, 32, 64)?;
        let bound_le_buf = DeviceBufGuard::alloc(dev, 32, 64)?;
        let u_b_buf = DeviceBufGuard::alloc(dev, layout.u_b_bytes.max(64), 256)?;
        // +64 B zeroed tail matches `pairs_a_buf` for branchless final-stage lookahead.
        let pairs_b_buf = DeviceBufGuard::alloc(dev, layout.pairs_b_bytes.max(64) + 64, 64)?;
        let schedule_b_buf = DeviceBufGuard::alloc(dev, layout.schedule_b_bytes.max(64), 64)?;

        let slot0 = CompactSlotBufs::alloc(dev, &p, initial_batch_cap)?;
        let slot1 = match CompactSlotBufs::alloc(dev, &p, initial_batch_cap) {
            Ok(s) => s,
            Err(e) => {
                slot0.free_all(dev);
                return Err(e.into());
            }
        };

        let is_turing = matches!(dev.identity().arch, GpuArch::CudaSm(75));
        let (cta_n, cta_smem_bytes) = if is_turing {
            (256u32, COMPACT128_SM75_CTA_SMEM_BYTES as u32)
        } else {
            (384u32, COMPACT128_CTA_SMEM_BYTES as u32)
        };
        let state = Self {
            params: p,
            cta_n,
            cta_smem_bytes,
            fn_basis_b,
            fn_pairs_b,
            fn_schedule_b,
            fn_basis_a,
            fn_pairs_a,
            fn_schedule_joint,
            fn_gemm_jackpot,
            b_seed_buf: b_seed_buf.take(),
            bound_le_buf: bound_le_buf.take(),
            u_b_buf: u_b_buf.take(),
            pairs_b_buf: pairs_b_buf.take(),
            schedule_b_buf: schedule_b_buf.take(),
            slots: [slot0, slot1],
            compute_units: dev.identity().compute_units.max(1),
        };

        if let Err(e) = state.rebind_job(dev, shadow_stream, gpu_job, target_be) {
            let _ = dev.stream_synchronize(shadow_stream);
            state.free_all(dev);
            return Err(e);
        }

        Ok(state)
    }

    /// Recomputes `U_B`, `pairs_b`, `schedule_b`, and `bound_le_buf` in-place for a new
    /// same-geometry job without freeing or reallocating any device/pinned buffers.
    fn rebind_job(
        &self,
        dev: &dyn GpuDevice,
        shadow_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
    ) -> Result<(), SelfTestError> {
        validate_compact128_geometry(&gpu_job.config, &gpu_job.params)?;
        if gpu_job.params != self.params {
            return Err(SelfTestError::InvalidGeometry(
                "compact128 in-place rebind geometry mismatch".into(),
            ));
        }
        let p = gpu_job.params;
        self.upload_bound(dev, gpu_job, target_be)?;
        if !is_mock_dev(dev) {
            dev.memcpy_htod(self.b_seed_buf, &gpu_job.b_noise_seed)?;
            // 1. prl_compact_basis_b(b_seed, n, u_b)
            {
                let mut a_seed = self.b_seed_buf.ptr;
                let mut a_n = p.n;
                let mut a_ub = self.u_b_buf.ptr;
                let mut args: [*mut c_void; 3] = [
                    (&mut a_seed as *mut u64).cast(),
                    (&mut a_n as *mut u32).cast(),
                    (&mut a_ub as *mut u64).cast(),
                ];
                let dims = LaunchDims::linear((p.n / self.cta_n).max(1), 256);
                // SAFETY: `args` strictly matches `prl_compact_basis_b(const u32*, u32, i8*)`.
                unsafe { dev.launch_kernel(self.fn_basis_b, dims, 0, shadow_stream, &mut args)? };
            }
            // 2. prl_compact_pairs_b(b_seed, k, pairs_b)
            {
                let mut a_seed = self.b_seed_buf.ptr;
                let mut a_k = p.k;
                let mut a_pb = self.pairs_b_buf.ptr;
                let mut args: [*mut c_void; 3] = [
                    (&mut a_seed as *mut u64).cast(),
                    (&mut a_k as *mut u32).cast(),
                    (&mut a_pb as *mut u64).cast(),
                ];
                let dims = LaunchDims::linear(p.k.div_ceil(8).div_ceil(128).max(1), 128);
                // SAFETY: `args` strictly matches `prl_compact_pairs_b(const u32*, u32, u16*)`.
                unsafe { dev.launch_kernel(self.fn_pairs_b, dims, 0, shadow_stream, &mut args)? };
            }
            // 3. prl_compact_schedule_b(pairs_b, k, schedule_b)
            {
                let mut a_pb = self.pairs_b_buf.ptr;
                let mut a_k = p.k;
                let mut a_sb = self.schedule_b_buf.ptr;
                let mut args: [*mut c_void; 3] = [
                    (&mut a_pb as *mut u64).cast(),
                    (&mut a_k as *mut u32).cast(),
                    (&mut a_sb as *mut u64).cast(),
                ];
                let dims = LaunchDims::linear((p.k / 128).max(1), 128);
                // SAFETY: `args` strictly matches `prl_compact_schedule_b(const u16*, u32, u32*)`.
                unsafe {
                    dev.launch_kernel(self.fn_schedule_b, dims, 0, shadow_stream, &mut args)?
                };
            }
            dev.stream_synchronize(shadow_stream)?;
        }
        Ok(())
    }

    fn upload_bound(
        &self,
        dev: &dyn GpuDevice,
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
        dev.memcpy_htod(self.bound_le_buf, &bound_bytes)?;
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
        if batch == 0 || batch > s.batch_cap {
            return Err(SelfTestError::InvalidGeometry(format!(
                "compact128 batch {batch} exceeds slot capacity {}",
                s.batch_cap
            )));
        }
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
            // Keep `hit_count_pinned` synchronized with `hit_count_buf` on MockDevice too so
            // `collect_slot_hits` observes mock kernel hook writes without special-casing.
            // SAFETY: `hit_count_pinned` is a 64-byte aligned host buffer owned by `slot`.
            let dst = unsafe { std::slice::from_raw_parts_mut(s.hit_count_pinned.host_ptr, 4) };
            return dev.memcpy_dtoh_async(dst, s.hit_count_buf, active_stream);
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
        // with `self.cta_smem_bytes` (`61,440 B` on `sm_75`, `101,376 B` on `sm_80+`) dynamic SMEM.
        unsafe {
            dev.launch_kernel(
                self.fn_gemm_jackpot,
                dims,
                self.cta_smem_bytes,
                active_stream,
                &mut args,
            )?;
        }
        // Queue a 4-byte pinned D2H copy of `hit_count_buf` right behind the kernel on
        // `active_stream` (captured inside the CUDA graph and completed before the slot's
        // completion event fires), eliminating cross-stream WDDM `stream_synchronize` stalls.
        // SAFETY: `hit_count_pinned` has 64 bytes of page-locked host memory owned by `slot`
        // and is only read on the host after `active_stream`'s completion event fires.
        let dst = unsafe { std::slice::from_raw_parts_mut(s.hit_count_pinned.host_ptr, 4) };
        dev.memcpy_dtoh_async(dst, s.hit_count_buf, active_stream)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HipBasisVariant {
    Rdna2Legacy,
    Rdna2Strided,
    Rdna3WmmaBasis,
    Rdna4WmmaBasis,
}

impl HipBasisVariant {
    const fn uses_base_fill_63(self) -> bool {
        !matches!(self, Self::Rdna2Legacy)
    }

    const fn mode_label(self) -> &'static str {
        match self {
            Self::Rdna2Legacy | Self::Rdna2Strided => "rdna2-basis",
            Self::Rdna3WmmaBasis | Self::Rdna4WmmaBasis => "hip-wmma-basis",
        }
    }
}

struct Rdna2BasisSlotBufs {
    batch_cap: u32,
    hit_ring_cap: u32,
    seed_a_dev: DeviceBuf,
    nonces_dev: DeviceBuf,
    seed_a_pinned: PinnedBuf,
    nonces_pinned: PinnedBuf,
    basis_a_buf: DeviceBuf,
    pairs_a_buf: DeviceBuf,
    hit_ring_buf: DeviceBuf,
    hit_count_buf: DeviceBuf,
    hit_staging: Vec<u8>,
    prep_done: EventHandle,
}

impl Rdna2BasisSlotBufs {
    fn alloc(
        dev: &dyn GpuDevice,
        params: &PearlMiningParams,
        variant: HipBasisVariant,
        batch_cap: u32,
        hit_ring_cap: u32,
    ) -> Result<Self, HalError> {
        let cap = hit_ring_cap.max(1);
        let bcap = batch_cap.max(1);
        let ring_bytes = (cap as usize) * std::mem::size_of::<HitRecord>();
        let seeds_bytes = (bcap as usize) * 32;
        let nonces_bytes = (bcap as usize) * 8;
        let basis_a_bytes = match variant {
            HipBasisVariant::Rdna2Legacy => (params.search_m() as usize) * (params.rank as usize),
            HipBasisVariant::Rdna2Strided => {
                rdna2_basis_a_rm_bytes(params.search_m(), params.rank, bcap)
            }
            HipBasisVariant::Rdna3WmmaBasis => {
                rdna3_basis_a_rm_bytes(params.search_m(), params.rank, bcap)
            }
            HipBasisVariant::Rdna4WmmaBasis => {
                rdna4_basis_a_rm_bytes(params.search_m(), params.rank, bcap)
            }
        };
        let pairs_a_bytes = (bcap as usize) * (params.k as usize) * 2;
        let seed_a_dev = DeviceBufGuard::alloc(dev, seeds_bytes.max(64), 64)?;
        let nonces_dev = DeviceBufGuard::alloc(dev, nonces_bytes.max(64), 64)?;
        let seed_a_pinned = PinnedBufGuard::alloc(dev, seeds_bytes.max(64))?;
        let nonces_pinned = PinnedBufGuard::alloc(dev, nonces_bytes.max(64))?;
        let basis_a_buf = DeviceBufGuard::alloc(dev, basis_a_bytes.max(64), 256)?;
        let pairs_a_buf = DeviceBufGuard::alloc(dev, pairs_a_bytes.max(64), 64)?;
        let hit_ring_buf = DeviceBufGuard::alloc(dev, ring_bytes, 256)?;
        let hit_count_buf = DeviceBufGuard::alloc(dev, 4, 64)?;
        let prep_done = EventGuard::create(dev, false)?;
        Ok(Self {
            batch_cap: bcap,
            hit_ring_cap: cap,
            seed_a_dev: seed_a_dev.take(),
            nonces_dev: nonces_dev.take(),
            seed_a_pinned: seed_a_pinned.take(),
            nonces_pinned: nonces_pinned.take(),
            basis_a_buf: basis_a_buf.take(),
            pairs_a_buf: pairs_a_buf.take(),
            hit_ring_buf: hit_ring_buf.take(),
            hit_count_buf: hit_count_buf.take(),
            hit_staging: vec![0u8; ring_bytes],
            prep_done: prep_done.take(),
        })
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let _ = dev.destroy_event(self.prep_done);
        let _ = dev.free_device(self.hit_count_buf);
        let _ = dev.free_device(self.hit_ring_buf);
        let _ = dev.free_device(self.pairs_a_buf);
        let _ = dev.free_device(self.basis_a_buf);
        let _ = dev.free_pinned_mapped(self.nonces_pinned);
        let _ = dev.free_pinned_mapped(self.seed_a_pinned);
        let _ = dev.free_device(self.nonces_dev);
        let _ = dev.free_device(self.seed_a_dev);
    }
}

struct Rdna2BasisJobState {
    params: PearlMiningParams,
    variant: HipBasisVariant,
    basis_fn: FunctionHandle,
    jobprep_mod: ModuleHandle,
    b_seed_buf: DeviceBuf,
    bound_le_buf: DeviceBuf,
    basis_b_buf: DeviceBuf,
    pairs_b_buf: DeviceBuf,
    /// Device-VRAM cancel epoch mirror (avoids uncached host-PCIe coherent atomic stalls
    /// on AMD GPUs while preserving `< 2 ms` cooperative cancellation via `cancel_stream`).
    cancel_epoch_dev: DeviceBuf,
    /// Dedicated high-priority stream for immediate `cancel_epoch_dev` signaling without
    /// queuing behind `shadow_stream` prep work.
    cancel_stream: StreamHandle,
    cancel_epoch_synced: Option<u32>,
    slots: [Rdna2BasisSlotBufs; 2],
}

impl Rdna2BasisJobState {
    fn new(
        dev: &dyn GpuDevice,
        lane: &dyn CompiledLane,
        shadow_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
        strided_8x16: bool,
    ) -> Result<Self, SelfTestError> {
        let variant = if strided_8x16 {
            HipBasisVariant::Rdna2Strided
        } else {
            HipBasisVariant::Rdna2Legacy
        };
        Self::new_with_variant(
            dev,
            lane,
            shadow_stream,
            gpu_job,
            target_be,
            variant,
            1,
            PIPELINE_HIT_RING_CAP,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn new_with_caps(
        dev: &dyn GpuDevice,
        lane: &dyn CompiledLane,
        shadow_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
        strided_8x16: bool,
        batch_cap: u32,
        hit_ring_cap: u32,
    ) -> Result<Self, SelfTestError> {
        let variant = if strided_8x16 {
            HipBasisVariant::Rdna2Strided
        } else {
            HipBasisVariant::Rdna2Legacy
        };
        Self::new_with_variant(
            dev,
            lane,
            shadow_stream,
            gpu_job,
            target_be,
            variant,
            batch_cap,
            hit_ring_cap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_variant(
        dev: &dyn GpuDevice,
        lane: &dyn CompiledLane,
        shadow_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
        variant: HipBasisVariant,
        batch_cap: u32,
        hit_ring_cap: u32,
    ) -> Result<Self, SelfTestError> {
        let p = gpu_job.params;
        let basis_fn = match variant {
            HipBasisVariant::Rdna2Legacy => {
                let f = dev.get_function(lane.gemm_module(), HIP_SYMBOL_RDNA2_BASIS_SLICE)?;
                let _ = dev.get_function(lane.jobprep_module(), HIP_SYMBOL_GEN_BASIS_B)?;
                f
            }
            HipBasisVariant::Rdna2Strided => {
                let f = dev.get_function(lane.gemm_module(), HIP_SYMBOL_RDNA2_BASIS_STRIDED_8X16)?;
                let _ = dev.get_function(lane.jobprep_module(), HIP_SYMBOL_GEN_BASIS_B_RM)?;
                let _ = dev.get_function(lane.jobprep_module(), HIP_SYMBOL_SEEDS_PACK_A_RM)?;
                f
            }
            HipBasisVariant::Rdna3WmmaBasis => {
                let f =
                    dev.get_function(lane.gemm_module(), HIP_SYMBOL_RDNA3_WMMA_BASIS_STRIDED_8X16)?;
                let _ = dev.get_function(lane.jobprep_module(), HIP_SYMBOL_GEN_BASIS_B_RDNA3_RM)?;
                let _ = dev.get_function(lane.jobprep_module(), HIP_SYMBOL_SEEDS_PACK_A_RDNA3_RM)?;
                f
            }
            HipBasisVariant::Rdna4WmmaBasis => {
                let f = dev.get_function(
                    lane.gemm_module(),
                    HIP_SYMBOL_RDNA4_WMMA_W64_BASIS_STRIDED_8X16,
                )?;
                let _ = dev.get_function(lane.jobprep_module(), HIP_SYMBOL_GEN_BASIS_B_RDNA4_RM)?;
                let _ = dev.get_function(lane.jobprep_module(), HIP_SYMBOL_SEEDS_PACK_A_RDNA4_RM)?;
                f
            }
        };

        let basis_b_bytes = match variant {
            HipBasisVariant::Rdna2Legacy => (p.n as usize) * (p.rank as usize),
            HipBasisVariant::Rdna2Strided => rdna2_basis_b_rm_bytes(p.n, p.rank),
            HipBasisVariant::Rdna3WmmaBasis => rdna3_basis_b_rm_bytes(p.n, p.rank),
            HipBasisVariant::Rdna4WmmaBasis => rdna4_basis_b_rm_bytes(p.n, p.rank),
        };

        let b_seed_buf = DeviceBufGuard::alloc(dev, 32, 64)?;
        let bound_le_buf = DeviceBufGuard::alloc(dev, 32, 64)?;
        let basis_b_buf = DeviceBufGuard::alloc(dev, basis_b_bytes.max(64), 256)?;
        let pairs_b_buf = DeviceBufGuard::alloc(dev, ((p.k as usize) * 2).max(64), 64)?;
        let cancel_epoch_dev = DeviceBufGuard::alloc(dev, 64, 64)?;
        let cancel_stream = StreamGuard::create(dev, StreamPriority::High)?;
        let slot0 = Rdna2BasisSlotBufs::alloc(dev, &p, variant, batch_cap, hit_ring_cap)?;
        let slot1 = match Rdna2BasisSlotBufs::alloc(dev, &p, variant, batch_cap, hit_ring_cap) {
            Ok(s) => s,
            Err(e) => {
                slot0.free_all(dev);
                return Err(e.into());
            }
        };

        let state = Self {
            params: p,
            variant,
            basis_fn,
            jobprep_mod: lane.jobprep_module(),
            b_seed_buf: b_seed_buf.take(),
            bound_le_buf: bound_le_buf.take(),
            basis_b_buf: basis_b_buf.take(),
            pairs_b_buf: pairs_b_buf.take(),
            cancel_epoch_dev: cancel_epoch_dev.take(),
            cancel_stream: cancel_stream.take(),
            cancel_epoch_synced: None,
            slots: [slot0, slot1],
        };

        if let Err(e) = state.rebind_job(dev, shadow_stream, gpu_job, target_be) {
            let _ = dev.stream_synchronize(shadow_stream);
            state.free_all(dev);
            return Err(e);
        }

        Ok(state)
    }

    /// Recomputes `basis_b_buf`, `pairs_b_buf`, and `bound_le_buf` in-place for a new
    /// same-geometry job without freeing or reallocating VRAM buffers or streams.
    fn rebind_job(
        &self,
        dev: &dyn GpuDevice,
        shadow_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
    ) -> Result<(), SelfTestError> {
        if gpu_job.params != self.params {
            return Err(SelfTestError::InvalidGeometry(
                "HIP basis in-place rebind geometry mismatch".into(),
            ));
        }
        let p = gpu_job.params;
        self.upload_bound(dev, gpu_job, target_be)?;
        if !is_mock_dev(dev) {
            dev.memcpy_htod(self.b_seed_buf, &gpu_job.b_noise_seed)?;
            match self.variant {
                HipBasisVariant::Rdna2Legacy => launch_hip_gen_basis_b(
                    dev,
                    self.jobprep_mod,
                    shadow_stream,
                    self.b_seed_buf,
                    p.n,
                    p.rank,
                    self.basis_b_buf,
                )?,
                HipBasisVariant::Rdna2Strided => launch_hip_gen_basis_b_rm(
                    dev,
                    self.jobprep_mod,
                    shadow_stream,
                    self.b_seed_buf,
                    p.n,
                    p.rank,
                    self.basis_b_buf,
                )?,
                HipBasisVariant::Rdna3WmmaBasis => launch_hip_gen_basis_b_rdna3_rm(
                    dev,
                    self.jobprep_mod,
                    shadow_stream,
                    self.b_seed_buf,
                    p.n,
                    p.rank,
                    self.basis_b_buf,
                )?,
                HipBasisVariant::Rdna4WmmaBasis => launch_hip_gen_basis_b_rdna4_rm(
                    dev,
                    self.jobprep_mod,
                    shadow_stream,
                    self.b_seed_buf,
                    p.n,
                    p.rank,
                    self.basis_b_buf,
                )?,
            }
            launch_hip_gen_pairs(
                dev,
                self.jobprep_mod,
                shadow_stream,
                self.b_seed_buf,
                true,
                p.k,
                p.rank,
                self.pairs_b_buf,
            )?;
            dev.stream_synchronize(shadow_stream)?;
        }
        Ok(())
    }

    fn upload_bound(
        &self,
        dev: &dyn GpuDevice,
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
        dev.memcpy_htod(self.bound_le_buf, &bound_bytes)?;
        Ok(())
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
        if batch == 0 || batch > s.batch_cap {
            return Err(SelfTestError::InvalidGeometry(format!(
                "RDNA2 basis batch {batch} exceeds slot capacity {}",
                s.batch_cap
            )));
        }
        let seed_bytes = nonces.len() * 32;
        let nonce_bytes = nonces.len() * 8;
        // SAFETY: `seed_a_pinned` and `nonces_pinned` are sized >= `batch_cap` and owned
        // exclusively by this GPU thread while `slot` is idle.
        let (seed_slice, nonce_slice) = unsafe {
            let ss = std::slice::from_raw_parts_mut(s.seed_a_pinned.host_ptr, seed_bytes);
            let ns = std::slice::from_raw_parts_mut(s.nonces_pinned.host_ptr, nonce_bytes);
            (ss, ns)
        };
        for (i, &nonce) in nonces.iter().enumerate() {
            let a_seed = gpu_job.compute_nonce_seed(nonce, cert_version)?;
            seed_slice[i * 32..(i + 1) * 32].copy_from_slice(&a_seed);
            nonce_slice[i * 8..(i + 1) * 8].copy_from_slice(&nonce.to_le_bytes());
        }

        if !is_mock_dev(dev) {
            dev.memcpy_htod_async(s.seed_a_dev, seed_slice, shadow_stream)?;
            match self.variant {
                HipBasisVariant::Rdna2Legacy => {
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
                HipBasisVariant::Rdna2Strided => {
                    dev.memcpy_htod_async(s.nonces_dev, nonce_slice, shadow_stream)?;
                    launch_hip_seeds_pack_a_rm(
                        dev,
                        self.jobprep_mod,
                        shadow_stream,
                        s.seed_a_dev,
                        gpu_job.params.search_m(),
                        gpu_job.params.k,
                        gpu_job.params.rank,
                        batch,
                        Some(s.basis_a_buf),
                        Some(s.pairs_a_buf),
                    )?;
                }
                HipBasisVariant::Rdna3WmmaBasis => {
                    dev.memcpy_htod_async(s.nonces_dev, nonce_slice, shadow_stream)?;
                    launch_hip_seeds_pack_a_rdna3_rm(
                        dev,
                        self.jobprep_mod,
                        shadow_stream,
                        s.seed_a_dev,
                        gpu_job.params.search_m(),
                        gpu_job.params.k,
                        gpu_job.params.rank,
                        batch,
                        Some(s.basis_a_buf),
                        Some(s.pairs_a_buf),
                    )?;
                }
                HipBasisVariant::Rdna4WmmaBasis => {
                    dev.memcpy_htod_async(s.nonces_dev, nonce_slice, shadow_stream)?;
                    launch_hip_seeds_pack_a_rdna4_rm(
                        dev,
                        self.jobprep_mod,
                        shadow_stream,
                        s.seed_a_dev,
                        gpu_job.params.search_m(),
                        gpu_job.params.k,
                        gpu_job.params.rank,
                        batch,
                        Some(s.basis_a_buf),
                        Some(s.pairs_a_buf),
                    )?;
                }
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
        row_start: u32,
        row_count: u32,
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
        match self.variant {
            HipBasisVariant::Rdna2Strided => {
                let args = HipRdna2BasisStrided8x16Args {
                    basis_a_rm_ptr: s.basis_a_buf.ptr,
                    pairs_a_ptr: s.pairs_a_buf.ptr,
                    basis_b_rm_ptr: self.basis_b_buf.ptr,
                    pairs_b_ptr: self.pairs_b_buf.ptr,
                    a_noise_seeds_ptr: s.seed_a_dev.ptr,
                    bound_le_ptr: self.bound_le_buf.ptr,
                    nonces_ptr: s.nonces_dev.ptr,
                    search_m: params.search_m(),
                    n: params.n,
                    k: params.k,
                    rank: params.rank,
                    row_start,
                    row_count,
                    batch_size,
                    base_nonce: 0,
                    job_gen,
                    cancel_epoch_ptr: cancel_ptr,
                    expected_epoch,
                    hit_ring_ptr: s.hit_ring_buf.ptr,
                    hit_count_ptr: s.hit_count_buf.ptr,
                    hit_ring_cap: s.hit_ring_cap,
                };
                launch_hip_rdna2_basis_strided_8x16(dev, self.basis_fn, active_stream, &args)
            }
            HipBasisVariant::Rdna3WmmaBasis | HipBasisVariant::Rdna4WmmaBasis => {
                let args = HipWmmaBasisStrided8x16Args {
                    basis_a_rm_ptr: s.basis_a_buf.ptr,
                    pairs_a_ptr: s.pairs_a_buf.ptr,
                    basis_b_rm_ptr: self.basis_b_buf.ptr,
                    pairs_b_ptr: self.pairs_b_buf.ptr,
                    a_noise_seeds_ptr: s.seed_a_dev.ptr,
                    bound_le_ptr: self.bound_le_buf.ptr,
                    nonces_ptr: s.nonces_dev.ptr,
                    search_m: params.search_m(),
                    n: params.n,
                    k: params.k,
                    rank: params.rank,
                    row_start,
                    row_count,
                    batch_size,
                    base_nonce: 0,
                    job_gen,
                    cancel_epoch_ptr: cancel_ptr,
                    expected_epoch,
                    hit_ring_ptr: s.hit_ring_buf.ptr,
                    hit_count_ptr: s.hit_count_buf.ptr,
                    hit_ring_cap: s.hit_ring_cap,
                };
                if self.variant == HipBasisVariant::Rdna3WmmaBasis {
                    launch_hip_rdna3_wmma_basis_strided_8x16(
                        dev,
                        self.basis_fn,
                        active_stream,
                        &args,
                    )
                } else {
                    launch_hip_rdna4_wmma_w64_basis_strided_8x16(
                        dev,
                        self.basis_fn,
                        active_stream,
                        &args,
                    )
                }
            }
            HipBasisVariant::Rdna2Legacy => {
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
                    hit_ring_cap: s.hit_ring_cap,
                };
                launch_hip_basis_slice(dev, self.basis_fn, active_stream, &args)
            }
        }
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let _ = dev.stream_synchronize(self.cancel_stream);
        let _ = dev.destroy_stream(self.cancel_stream);
        let [s0, s1] = self.slots;
        s0.free_all(dev);
        s1.free_all(dev);
        let _ = dev.free_device(self.cancel_epoch_dev);
        let _ = dev.free_device(self.pairs_b_buf);
        let _ = dev.free_device(self.basis_b_buf);
        let _ = dev.free_device(self.bound_le_buf);
        let _ = dev.free_device(self.b_seed_buf);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HipWmmaArch {
    Rdna3,
    Rdna4,
}

struct HipWmmaPackedSlotBufs {
    batch_cap: u32,
    hit_ring_cap: u32,
    seeds_a_dev: DeviceBuf,
    nonces_dev: DeviceBuf,
    seeds_a_pinned: PinnedBuf,
    nonces_pinned: PinnedBuf,
    a_packed_buf: DeviceBuf,
    hit_ring_buf: DeviceBuf,
    hit_count_buf: DeviceBuf,
    hit_staging: Vec<u8>,
    prep_done: EventHandle,
}

impl HipWmmaPackedSlotBufs {
    fn alloc(
        dev: &dyn GpuDevice,
        params: &PearlMiningParams,
        batch_cap: u32,
        hit_ring_cap: u32,
    ) -> Result<Self, HalError> {
        let bcap = batch_cap.max(1);
        let cap = hit_ring_cap.max(1);
        let ring_bytes = (cap as usize) * std::mem::size_of::<HitRecord>();
        let seeds_bytes = (bcap as usize) * 32;
        let nonces_bytes = (bcap as usize) * 8;
        let a_packed_bytes = (bcap as usize)
            .checked_mul(params.search_m() as usize)
            .and_then(|v| v.checked_mul(params.k as usize))
            .ok_or_else(|| HalError::InvalidArg("HipWmmaPacked a_packed overflow".into()))?;
        let seeds_a_dev = DeviceBufGuard::alloc(dev, seeds_bytes.max(64), 64)?;
        let nonces_dev = DeviceBufGuard::alloc(dev, nonces_bytes.max(64), 64)?;
        let seeds_a_pinned = PinnedBufGuard::alloc(dev, seeds_bytes.max(64))?;
        let nonces_pinned = PinnedBufGuard::alloc(dev, nonces_bytes.max(64))?;
        let a_packed_buf = DeviceBufGuard::alloc(dev, a_packed_bytes.max(64), 256)?;
        let hit_ring_buf = DeviceBufGuard::alloc(dev, ring_bytes, 256)?;
        let hit_count_buf = DeviceBufGuard::alloc(dev, 4, 64)?;
        let prep_done = EventGuard::create(dev, false)?;
        Ok(Self {
            batch_cap: bcap,
            hit_ring_cap: cap,
            seeds_a_dev: seeds_a_dev.take(),
            nonces_dev: nonces_dev.take(),
            seeds_a_pinned: seeds_a_pinned.take(),
            nonces_pinned: nonces_pinned.take(),
            a_packed_buf: a_packed_buf.take(),
            hit_ring_buf: hit_ring_buf.take(),
            hit_count_buf: hit_count_buf.take(),
            hit_staging: vec![0u8; ring_bytes],
            prep_done: prep_done.take(),
        })
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let _ = dev.destroy_event(self.prep_done);
        let _ = dev.free_device(self.hit_count_buf);
        let _ = dev.free_device(self.hit_ring_buf);
        let _ = dev.free_device(self.a_packed_buf);
        let _ = dev.free_pinned_mapped(self.nonces_pinned);
        let _ = dev.free_pinned_mapped(self.seeds_a_pinned);
        let _ = dev.free_device(self.nonces_dev);
        let _ = dev.free_device(self.seeds_a_dev);
    }
}

struct HipWmmaPackedJobState {
    wmma_arch: HipWmmaArch,
    packed_params: PearlMiningParams,
    gemm_fn: FunctionHandle,
    jobprep_mod: ModuleHandle,
    b_seed_buf: DeviceBuf,
    pairs_b_buf: DeviceBuf,
    bound_le_buf: DeviceBuf,
    b_packed_buf: DeviceBuf,
    /// Device-VRAM cancel epoch mirror (avoids uncached host-PCIe coherent atomic stalls
    /// on AMD GPUs while preserving `< 2 ms` cooperative cancellation via `cancel_stream`).
    cancel_epoch_dev: DeviceBuf,
    /// Dedicated high-priority stream for immediate `cancel_epoch_dev` signaling without
    /// queuing behind `shadow_stream` prep work.
    cancel_stream: StreamHandle,
    cancel_epoch_synced: Option<u32>,
    slots: [HipWmmaPackedSlotBufs; 2],
}

impl HipWmmaPackedJobState {
    fn new(
        dev: &dyn GpuDevice,
        lane: &dyn CompiledLane,
        shadow_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
        wmma_arch: HipWmmaArch,
    ) -> Result<Self, SelfTestError> {
        let p = gpu_job.params;
        let (gemm_sym, gen_b_sym, gen_a_sym) = match wmma_arch {
            HipWmmaArch::Rdna3 => (
                HIP_SYMBOL_RDNA3_WMMA_STRIDED_8X16,
                HIP_SYMBOL_GEN_PACK_B_RDNA3_K16,
                HIP_SYMBOL_GEN_PACK_A_RDNA3_K16,
            ),
            HipWmmaArch::Rdna4 => (
                HIP_SYMBOL_RDNA4_WMMA_W64_STRIDED_8X16,
                HIP_SYMBOL_GEN_PACK_B_RDNA4_K64,
                HIP_SYMBOL_GEN_PACK_A_RDNA4_K64,
            ),
        };
        let gemm_fn = dev.get_function(lane.gemm_module(), gemm_sym)?;
        let jobprep_mod = lane.jobprep_module();
        let _ = dev.get_function(jobprep_mod, gen_b_sym)?;
        let _ = dev.get_function(jobprep_mod, gen_a_sym)?;
        let _ = dev.get_function(jobprep_mod, HIP_SYMBOL_GEN_PAIRS)?;

        let b_packed_bytes = (p.n as usize)
            .checked_mul(p.k as usize)
            .ok_or_else(|| SelfTestError::InvalidGeometry("HipWmmaPacked b_packed overflow".into()))?;
        let b_seed_buf = DeviceBufGuard::alloc(dev, 32, 64)?;
        let pairs_b_buf = DeviceBufGuard::alloc(dev, ((p.k as usize) * 2).max(64), 64)?;
        let bound_le_buf = DeviceBufGuard::alloc(dev, 32, 64)?;
        let b_packed_buf = DeviceBufGuard::alloc(dev, b_packed_bytes.max(64), 256)?;
        let cancel_epoch_dev = DeviceBufGuard::alloc(dev, 64, 64)?;
        let cancel_stream = StreamGuard::create(dev, StreamPriority::High)?;

        let slot0 = HipWmmaPackedSlotBufs::alloc(dev, &p, 1, PIPELINE_HIT_RING_CAP)?;
        let slot1 = match HipWmmaPackedSlotBufs::alloc(dev, &p, 1, PIPELINE_HIT_RING_CAP) {
            Ok(s) => s,
            Err(e) => {
                slot0.free_all(dev);
                return Err(e.into());
            }
        };

        let state = Self {
            wmma_arch,
            packed_params: p,
            gemm_fn,
            jobprep_mod,
            b_seed_buf: b_seed_buf.take(),
            pairs_b_buf: pairs_b_buf.take(),
            bound_le_buf: bound_le_buf.take(),
            b_packed_buf: b_packed_buf.take(),
            cancel_epoch_dev: cancel_epoch_dev.take(),
            cancel_stream: cancel_stream.take(),
            cancel_epoch_synced: None,
            slots: [slot0, slot1],
        };
        if let Err(e) = state.rebind_job(dev, shadow_stream, gpu_job, target_be) {
            let _ = dev.stream_synchronize(shadow_stream);
            state.free_all(dev);
            return Err(e);
        }
        Ok(state)
    }

    /// Generates `b_packed_buf` directly from `gpu_job.b_noise_seed` (fused `gen_pack_b`, zero
    /// intermediate `noise_b_t` allocation) and uploads `bound_le_buf`. Reuses all existing VRAM
    /// allocations across same-geometry job switches for sub-100 ms bind latency.
    fn rebind_job(
        &self,
        dev: &dyn GpuDevice,
        shadow_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
    ) -> Result<(), SelfTestError> {
        let p = gpu_job.params;
        self.upload_bound(dev, gpu_job, target_be)?;
        if !is_mock_dev(dev) {
            dev.memcpy_htod(self.b_seed_buf, &gpu_job.b_noise_seed)?;
            launch_hip_gen_pairs(
                dev,
                self.jobprep_mod,
                shadow_stream,
                self.b_seed_buf,
                true,
                p.k,
                p.rank,
                self.pairs_b_buf,
            )?;
            match self.wmma_arch {
                HipWmmaArch::Rdna3 => launch_hip_gen_pack_b_rdna3_k16(
                    dev,
                    self.jobprep_mod,
                    shadow_stream,
                    self.b_seed_buf,
                    self.pairs_b_buf,
                    p.n,
                    p.k,
                    p.rank,
                    self.b_packed_buf,
                )?,
                HipWmmaArch::Rdna4 => launch_hip_gen_pack_b_rdna4_k64(
                    dev,
                    self.jobprep_mod,
                    shadow_stream,
                    self.b_seed_buf,
                    self.pairs_b_buf,
                    p.n,
                    p.k,
                    p.rank,
                    self.b_packed_buf,
                )?,
            }
            dev.stream_synchronize(shadow_stream)?;
        }
        Ok(())
    }

    fn upload_bound(
        &self,
        dev: &dyn GpuDevice,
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
        dev.memcpy_htod(self.bound_le_buf, &bound_bytes)?;
        Ok(())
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
        if batch == 0 || batch > s.batch_cap {
            return Err(SelfTestError::InvalidGeometry(format!(
                "HipWmmaPacked batch {batch} exceeds slot capacity {}",
                s.batch_cap
            )));
        }
        let seed_bytes = nonces.len() * 32;
        let nonce_bytes = nonces.len() * 8;
        // SAFETY: `seeds_a_pinned` and `nonces_pinned` have capacity >= `batch_cap` and are
        // exclusively accessed by this GPU thread while `slot` is idle.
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
            let p = gpu_job.params;
            dev.memcpy_htod_async(s.seeds_a_dev, seed_slice, shadow_stream)?;
            dev.memcpy_htod_async(s.nonces_dev, nonce_slice, shadow_stream)?;
            match self.wmma_arch {
                HipWmmaArch::Rdna3 => launch_hip_gen_pack_a_rdna3_k16(
                    dev,
                    self.jobprep_mod,
                    shadow_stream,
                    s.seeds_a_dev,
                    p.search_m(),
                    p.k,
                    p.rank,
                    batch,
                    s.a_packed_buf,
                )?,
                HipWmmaArch::Rdna4 => launch_hip_gen_pack_a_rdna4_k64(
                    dev,
                    self.jobprep_mod,
                    shadow_stream,
                    s.seeds_a_dev,
                    p.search_m(),
                    p.k,
                    p.rank,
                    batch,
                    s.a_packed_buf,
                )?,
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
        row_start: u32,
        row_count: u32,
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
        let args = HipWmmaStrided8x16Args {
            a_packed_ptr: s.a_packed_buf.ptr,
            b_packed_ptr: self.b_packed_buf.ptr,
            a_noise_seeds_ptr: s.seeds_a_dev.ptr,
            bound_le_ptr: self.bound_le_buf.ptr,
            nonces_ptr: s.nonces_dev.ptr,
            search_m: params.search_m(),
            n: params.n,
            k: params.k,
            rank: params.rank,
            row_start,
            row_count,
            batch_size,
            job_gen,
            cancel_epoch_ptr: cancel_ptr,
            expected_epoch,
            hit_ring_ptr: s.hit_ring_buf.ptr,
            hit_count_ptr: s.hit_count_buf.ptr,
            hit_ring_cap: s.hit_ring_cap,
        };
        match self.wmma_arch {
            HipWmmaArch::Rdna3 => {
                launch_hip_rdna3_wmma_strided_8x16(dev, self.gemm_fn, active_stream, &args)
            }
            HipWmmaArch::Rdna4 => {
                launch_hip_rdna4_wmma_w64_strided_8x16(dev, self.gemm_fn, active_stream, &args)
            }
        }
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        let _ = dev.stream_synchronize(self.cancel_stream);
        let _ = dev.destroy_stream(self.cancel_stream);
        let [s0, s1] = self.slots;
        s0.free_all(dev);
        s1.free_all(dev);
        let _ = dev.free_device(self.cancel_epoch_dev);
        let _ = dev.free_device(self.b_packed_buf);
        let _ = dev.free_device(self.bound_le_buf);
        let _ = dev.free_device(self.pairs_b_buf);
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
        let seed_a_dev = DeviceBufGuard::alloc(dev, 32, 64)?;
        let seed_a_pinned = PinnedBufGuard::alloc(dev, 64)?;
        let perm_a_buf = DeviceBufGuard::alloc(dev, perm_bytes.max(64), 64)?;
        let noise_a_buf = DeviceBufGuard::alloc(dev, noise_a_bytes.max(64), 256)?;
        let hit_ring_buf = DeviceBufGuard::alloc(dev, ring_bytes, 256)?;
        let hit_count_buf = DeviceBufGuard::alloc(dev, 4, 64)?;
        let prep_done = EventGuard::create(dev, false)?;
        Ok(Self {
            seed_a_dev: seed_a_dev.take(),
            seed_a_pinned: seed_a_pinned.take(),
            perm_a_buf: perm_a_buf.take(),
            noise_a_buf: noise_a_buf.take(),
            hit_ring_buf: hit_ring_buf.take(),
            hit_count_buf: hit_count_buf.take(),
            hit_staging: vec![0u8; ring_bytes],
            prep_done: prep_done.take(),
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
        let bound_le_buf = DeviceBufGuard::alloc(dev, 32, 64)?;
        let slot0 = DenseSlotBufs::alloc(dev, &p)?;
        let slot1 = match DenseSlotBufs::alloc(dev, &p) {
            Ok(s) => s,
            Err(e) => {
                slot0.free_all(dev);
                return Err(e.into());
            }
        };

        let state = Self {
            gemm_fn,
            gen_perm_fn,
            expand_fn,
            macro_h: macro_h.max(1),
            macro_w: macro_w.max(1),
            block_threads: tile_cfg.block_threads.max(64),
            shared_mem_bytes: tile_cfg.shared_mem_bytes,
            a_band_bytes: tile_cfg.a_band_bytes,
            bound_le_buf: bound_le_buf.take(),
            slots: [slot0, slot1],
        };
        if let Err(e) = state.upload_bound(dev, gpu_job, target_be) {
            state.free_all(dev);
            return Err(e);
        }
        Ok(state)
    }

    fn upload_bound(
        &self,
        dev: &dyn GpuDevice,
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
        dev.memcpy_htod(self.bound_le_buf, &bound_bytes)?;
        Ok(())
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
        let &nonce = nonces.first().ok_or_else(|| {
            SelfTestError::InvalidGeometry("dense prep requires at least one nonce".into())
        })?;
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
    HipWmmaPacked(HipWmmaPackedJobState),
    Dense(DensePingPongJobState),
}

impl BackendJobState {
    /// Ensures the device-VRAM `cancel_epoch` mirror matches `expected_epoch` on AMD HIP
    /// backends and returns the device pointer to pass into kernels (falling back to the
    /// caller's coherent pointer for CUDA / dense modes).
    fn prepare_cancel_ptr(
        &mut self,
        dev: &dyn GpuDevice,
        stream: StreamHandle,
        fallback_ptr: u64,
        expected_epoch: u32,
    ) -> Result<u64, HalError> {
        let (buf, synced) = match self {
            Self::Rdna2Basis(s) => (s.cancel_epoch_dev, &mut s.cancel_epoch_synced),
            Self::HipWmmaPacked(s) => (s.cancel_epoch_dev, &mut s.cancel_epoch_synced),
            Self::Compact128(_) | Self::Dense(_) => return Ok(fallback_ptr),
        };
        if is_mock_dev(dev) || buf.ptr == 0 {
            return Ok(fallback_ptr);
        }
        if *synced != Some(expected_epoch) {
            dev.memset_d32_async(buf, expected_epoch, 1, stream)?;
            *synced = Some(expected_epoch);
        }
        Ok(buf.ptr)
    }

    /// Writes the new `cur_epoch` into the device-VRAM `cancel_epoch` mirror on a dedicated
    /// high-priority non-blocking `cancel_stream` so running AMD WGs abort immediately without
    /// queuing behind `shadow_stream` prep work.
    fn signal_cancel_dev(&mut self, dev: &dyn GpuDevice, cur_epoch: u32) {
        let (buf, cancel_stream, synced) = match self {
            Self::Rdna2Basis(s) => (s.cancel_epoch_dev, s.cancel_stream, &mut s.cancel_epoch_synced),
            Self::HipWmmaPacked(s) => {
                (s.cancel_epoch_dev, s.cancel_stream, &mut s.cancel_epoch_synced)
            }
            Self::Compact128(_) | Self::Dense(_) => return,
        };
        if !is_mock_dev(dev) && buf.ptr != 0 {
            let _ = dev.memset_d32_async(buf, cur_epoch, 1, cancel_stream);
            *synced = Some(cur_epoch);
        }
    }

    /// Synchronizes the dedicated AMD `cancel_stream` after cancellation so the device-VRAM
    /// `cancel_epoch_dev` write cannot race with subsequent `prepare_cancel_ptr` calls.
    fn sync_cancel_stream(&self, dev: &dyn GpuDevice) {
        let cancel_stream = match self {
            Self::Rdna2Basis(s) => s.cancel_stream,
            Self::HipWmmaPacked(s) => s.cancel_stream,
            Self::Compact128(_) | Self::Dense(_) => return,
        };
        if !is_mock_dev(dev) {
            let _ = dev.stream_synchronize(cancel_stream);
        }
    }

    fn free_all(self, dev: &dyn GpuDevice) {
        match self {
            Self::Compact128(s) => s.free_all(dev),
            Self::Rdna2Basis(s) => s.free_all(dev),
            Self::HipWmmaPacked(s) => s.free_all(dev),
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
    in_flight: std::collections::VecDeque<InFlightStep>,
    last_step_completed_at: Option<Instant>,
    tuner_settled_steps: u32,
    pending_tuner_reconfig: bool,
    active_slot: usize,
    use_graphs: bool,
    /// Nonces already submitted for the active Stratum job (prevents `[22, "duplicate"]`
    /// pool rejects when multiple winning tiles occur within the same `43.8 TH` nonce).
    submitted_nonces: std::collections::HashSet<u64>,
}

impl Drop for GpuExecutionPipeline {
    fn drop(&mut self) {
        if self.backend_state.is_some() || self.active_gpu_job.is_some() {
            warn!("GpuExecutionPipeline dropped with active GPU buffers (teardown() not called)");
        }
    }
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
            in_flight: std::collections::VecDeque::with_capacity(2),
            last_step_completed_at: None,
            tuner_settled_steps: 0,
            pending_tuner_reconfig: false,
            active_slot: 0,
            use_graphs: !is_mock_dev(dev),
            submitted_nonces: std::collections::HashSet::new(),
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

    /// Cancels and drains any depth-2 pre-launched GPU step before entering pause (thermal,
    /// schedule, API) or before running an out-of-band GPU `pearl.challenge`, ensuring the GPU
    /// stops hashing immediately and `AdaptiveEventSync` EWMA is not polluted by pause/challenge time.
    pub fn cancel_and_drain_in_flight(
        &mut self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        shadow_stream: StreamHandle,
        cancel_atomic: &AtomicU32,
    ) {
        if self.in_flight.is_empty() {
            return;
        }
        let next_epoch = cancel_atomic.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        if let Some(st) = self.backend_state.as_mut() {
            st.signal_cancel_dev(dev, next_epoch);
        }
        let _ = dev.stream_synchronize(active_stream);
        let _ = dev.stream_synchronize(shadow_stream);
        if let Some(st) = self.backend_state.as_ref() {
            st.sync_cancel_stream(dev);
        }
        self.in_flight.clear();
        self.last_step_completed_at = None;
        self.tuner_settled_steps = 0;
        self.pending_tuner_reconfig = false;
        self.prepared = [None, None];
        for es in &mut self.event_syncs {
            es.reset_warmup();
        }
        if let Some(ref mut g) = self.graphs {
            g.invalidate_all();
        }
        self.graphs_epoch = None;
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
        self.in_flight.clear();
        self.last_step_completed_at = None;
        self.tuner_settled_steps = 0;
        self.pending_tuner_reconfig = false;
        self.prepared = [None, None];
        for es in &mut self.event_syncs {
            es.reset_warmup();
        }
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
            // Difficulty / target update on same geometry: synchronize both streams, reset
            // queued/prepared state cleanly so no chunk is silently re-executed with stale sync
            // history, and upload the new penalized target bound.
            let _ = dev.stream_synchronize(active_stream);
            let _ = dev.stream_synchronize(shadow_stream);
            if let Some(st) = self.backend_state.as_ref() {
                st.sync_cancel_stream(dev);
            }
            self.in_flight.clear();
            self.prepared = [None, None];
            self.last_step_completed_at = None;
            self.tuner_settled_steps = 0;
            self.pending_tuner_reconfig = false;
            for es in &mut self.event_syncs {
                es.reset_warmup();
            }
            if let (Some(ref st), Some(ref gpu_job)) = (&self.backend_state, &self.active_gpu_job) {
                let res = match st {
                    BackendJobState::Compact128(c) => {
                        c.upload_bound(dev, gpu_job, &job.target_be)
                    }
                    BackendJobState::Rdna2Basis(b) => {
                        b.upload_bound(dev, gpu_job, &job.target_be)
                    }
                    BackendJobState::HipWmmaPacked(w) => {
                        w.upload_bound(dev, gpu_job, &job.target_be)
                    }
                    BackendJobState::Dense(d) => d.upload_bound(dev, gpu_job, &job.target_be),
                };
                res.map_err(|e| {
                    JobPrepError::InvalidGeometry(format!("upload_bound failed: {e}"))
                })?;
            }
            let mut updated = job;
            if let Some(ref gj) = self.active_gpu_job {
                updated.params = gj.params;
            }
            self.active_job = Some(std::sync::Arc::new(updated));
            return Ok(false);
        }

        // Fast-path in-place rebind for `Compact128`, `Rdna2Basis`, and `HipWmmaPacked`: when
        // pool geometry is unchanged across a new block/job, keep all existing VRAM/pinned slot
        // allocations (and converged adaptive batch/chunk tuner state) and regenerate B in-place.
        if self.pool_params == Some(raw_pool_params) {
            let rebind_meta = match (&self.backend_state, &self.active_gpu_job) {
                (Some(BackendJobState::Compact128(_)), Some(prev_gj)) => Some((
                    prev_gj.params,
                    Some(prev_gj.config.rows_pattern.to_spec()),
                    Some(prev_gj.config.cols_pattern.to_spec()),
                    true,
                    false,
                    false,
                    "compact128",
                )),
                (Some(BackendJobState::Rdna2Basis(b)), Some(prev_gj)) => Some((
                    prev_gj.params,
                    Some(prev_gj.config.rows_pattern.to_spec()),
                    Some(prev_gj.config.cols_pattern.to_spec()),
                    false,
                    true,
                    b.variant.uses_base_fill_63(),
                    b.variant.mode_label(),
                )),
                (Some(BackendJobState::HipWmmaPacked(_)), Some(prev_gj)) => Some((
                    prev_gj.params,
                    Some(prev_gj.config.rows_pattern.to_spec()),
                    Some(prev_gj.config.cols_pattern.to_spec()),
                    false,
                    true,
                    false,
                    "hip-wmma-packed",
                )),
                _ => None,
            };

            if let Some((
                prev_params,
                prev_rows_spec,
                prev_cols_spec,
                compact128,
                basis_only,
                use_base_fill_63,
                mode_label,
            )) = rebind_meta
            {
                let _ = dev.stream_synchronize(active_stream);
                let _ = dev.stream_synchronize(shadow_stream);
                if let Some(st) = self.backend_state.as_ref() {
                    st.sync_cancel_stream(dev);
                }
                self.in_flight.clear();
                self.last_step_completed_at = None;
                self.tuner_settled_steps = 0;
                self.pending_tuner_reconfig = false;
                self.prepared = [None, None];
                self.active_slot = 0;
                for es in &mut self.event_syncs {
                    es.reset_warmup();
                }
                if let Some(ref mut g) = self.graphs {
                    g.invalidate_all();
                }
                self.graphs_epoch = None;
                self.submitted_nonces.clear();

                let opts = JobPrepOptions {
                    cert_version: job.cert_version,
                    verify_merkle_parity: false,
                    rows_pattern_spec: prev_rows_spec,
                    cols_pattern_spec: prev_cols_spec,
                    compact128,
                    basis_only,
                    use_base_fill_63,
                };
                if let Ok(prep) = prepare_gpu_job_with_options(
                    dev,
                    lane.jobprep_module(),
                    shadow_stream,
                    &job.header_76b,
                    prev_params,
                    opts,
                ) {
                    let desired_batch = self
                        .tuner
                        .as_ref()
                        .map(|t| t.batch_size())
                        .unwrap_or(1);
                    let rebind_ok = match self.backend_state.as_mut() {
                        Some(BackendJobState::Compact128(c)) if c.params == prev_params => {
                            c.ensure_slot_capacity(dev, &prev_params, desired_batch)
                                .map_err(SelfTestError::from)
                                .and_then(|_| {
                                    c.rebind_job(dev, shadow_stream, &prep, &job.target_be)
                                })
                        }
                        Some(BackendJobState::Rdna2Basis(b)) if b.params == prev_params => {
                            b.rebind_job(dev, shadow_stream, &prep, &job.target_be)
                        }
                        Some(BackendJobState::HipWmmaPacked(w))
                            if w.packed_params == prev_params =>
                        {
                            w.rebind_job(dev, shadow_stream, &prep, &job.target_be)
                        }
                        _ => Err(SelfTestError::InvalidGeometry("state mismatch".into())),
                    };
                    match rebind_ok {
                        Ok(()) => {
                            let root_a = prep.root_a;
                            let root_b = prep.root_b;
                            if let Some(old_gj) = self.active_gpu_job.replace(prep) {
                                old_gj.free_all(dev);
                            }
                            let eff_job = {
                                let mut j = job;
                                j.params = prev_params;
                                std::sync::Arc::new(j)
                            };
                            let frame = std::sync::Arc::new(FrozenNonceFrame {
                                job_generation: eff_job.job_generation,
                                job_id: eff_job.job_id.clone(),
                                header_hash: compute_header_hash(&eff_job.header_76b),
                                params: prev_params,
                                root_a,
                                root_b,
                            });
                            self.active_frame = Some(frame);
                            self.active_job = Some(eff_job);
                            let (batch, chunks) = self
                                .tuner
                                .as_ref()
                                .map(|t| (t.batch_size(), t.row_chunk_count()))
                                .unwrap_or((1, 1));
                            self.ensure_graph_pool(dev, chunks);
                            info!(
                                pci = %dev.identity().pci_bdf,
                                mode = mode_label,
                                in_place = true,
                                m = prev_params.m,
                                n = prev_params.n,
                                k = prev_params.k,
                                tile = format_args!("{}x{}", prev_params.rows_pattern, prev_params.cols_pattern),
                                batch,
                                chunks,
                                "rebound GPU job geometry (in-place)"
                            );
                            return Ok(true);
                        }
                        Err(err) => {
                            warn!(
                                mode = mode_label,
                                error = %err,
                                "in-place job rebind failed; performing full rebind"
                            );
                            prep.free_all(dev);
                        }
                    }
                }
            }
        }

        self.clear_job(dev, active_stream, shadow_stream);
        self.pool_params = Some(raw_pool_params);

        let (free_vram, _total_vram) = dev
            .free_and_total_vram()
            .unwrap_or((dev.identity().total_vram_bytes, dev.identity().total_vram_bytes));
        let caps = LaneDispatchCaps::from_lane(lane, self.compact128_mod.is_some());
        let dispatch = resolve_job_dispatch(
            dev.identity().arch,
            free_vram,
            self.vram_budget_mib,
            caps,
            &job,
        );

        let eff_params = dispatch.config.params;
        let is_rdna2_strided = dispatch.mode == ActiveDispatchMode::HipRdna2Basis
            && dispatch.config.is_strided_rdna2_8x16();
        let is_rdna4_wmma = matches!(
            dispatch.mode,
            ActiveDispatchMode::HipWmmaBasis | ActiveDispatchMode::HipWmmaPacked
        ) && dispatch.config.is_strided_rdna4_8x16();
        let opts = JobPrepOptions {
            cert_version: job.cert_version,
            verify_merkle_parity: false, // P0-3 / B7: NEVER re-fold full Merkle on CPU live!
            rows_pattern_spec: dispatch.config.rows_pattern_spec.clone(),
            cols_pattern_spec: dispatch.config.cols_pattern_spec.clone(),
            compact128: dispatch.mode == ActiveDispatchMode::CudaCompact128,
            basis_only: matches!(
                dispatch.mode,
                ActiveDispatchMode::HipRdna2Basis
                    | ActiveDispatchMode::HipWmmaBasis
                    | ActiveDispatchMode::HipWmmaPacked
            ),
            use_base_fill_63: is_rdna2_strided
                || dispatch.mode == ActiveDispatchMode::HipWmmaBasis,
        };

        let mut prep = prepare_gpu_job_with_options(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &job.header_76b,
            eff_params,
            opts,
        )?;

        let (backend_state, tuner, actual_mode) = match dispatch.mode {
            ActiveDispatchMode::CudaCompact128 => {
                let Some((_, compact_mod)) = self.compact128_mod.as_ref() else {
                    prep.free_all(dev);
                    return Err(JobPrepError::InvalidGeometry(
                        "compact128 mode requires compact128_mod".into(),
                    ));
                };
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
                    Ok(c) => {
                        // Persistent-CTA `compact128` checks `cancel_epoch_ptr` every ~0.6-1.1 ms,
                        // so merging to `chunks = 1` (target ~340-700 ms, well below 2 s WDDM TDR)
                        // enables 100% depth-2 zero-bubble pre-launch and cuts SM tail imbalance 4x.
                        // Scale initial step-0 chunk floor with `(search_m * k)` relative to default
                        // `5120 x 32768` (and start Turing `sm_75` at `>= 4` chunks) so step 0 stays
                        // safely under WDDM 2 s TDR on all cards.
                        let work_scale = ((eff_params.search_m() as u64)
                            .saturating_mul(eff_params.k as u64)
                            / (5120u64 * 32_768u64))
                            .clamp(1, 4) as u32;
                        let base_min_chunks = if c.cta_n == 256 { 4u32 } else { 2u32 };
                        let init_min_chunks = base_min_chunks.saturating_mul(work_scale).min(8);
                        let total_n_blks = (eff_params.n / c.cta_n).max(1);
                        (
                            BackendJobState::Compact128(c),
                            AdaptiveBatchTuner::for_compact128(total_n_blks, max_batch)
                                .with_initial_min_chunks(init_min_chunks)
                                .with_halve_thresh_ms(780.0)
                                .with_double_thresh_ms(220.0),
                            ActiveDispatchMode::CudaCompact128,
                        )
                    }
                    Err(e) => {
                        prep.free_all(dev);
                        return Err(JobPrepError::InvalidGeometry(format!(
                            "compact128 init failed: {e}"
                        )));
                    }
                }
            }
            ActiveDispatchMode::HipRdna2Basis => {
                match Rdna2BasisJobState::new(
                    dev,
                    lane,
                    shadow_stream,
                    &prep,
                    &job.target_be,
                    is_rdna2_strided,
                ) {
                    Ok(b) => {
                        let macro_h = if is_rdna2_strided {
                            128
                        } else {
                            rdna2_basis_macro_tile_dims(
                                eff_params.rows_pattern,
                                eff_params.cols_pattern,
                            )
                            .map(|(h, _)| h)
                            .unwrap_or(128)
                        };
                        let initial_rows = if is_rdna2_strided {
                            eff_params.search_m().max(macro_h)
                        } else {
                            1024u32.min(eff_params.search_m()).max(macro_h)
                        };
                        let mut tuner = AdaptiveBatchTuner::for_row_sliced(
                            eff_params.search_m(),
                            macro_h,
                            initial_rows,
                        );
                        if is_rdna2_strided {
                            tuner = tuner.with_halve_thresh_ms(600.0);
                        }
                        (
                            BackendJobState::Rdna2Basis(b),
                            tuner,
                            ActiveDispatchMode::HipRdna2Basis,
                        )
                    }
                    Err(e) => {
                        warn!(error = %e, "RDNA2 basis-gather init failed; falling back to dense");
                        prep.free_all(dev);
                        let mut dense_prep = prepare_gpu_job_with_options(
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
                        dense_prep.release_per_nonce_scratch(dev);
                        let d = match DensePingPongJobState::new(
                            dev,
                            lane,
                            &dense_prep,
                            &job.target_be,
                        ) {
                            Ok(d) => d,
                            Err(de) => {
                                dense_prep.free_all(dev);
                                return Err(JobPrepError::InvalidGeometry(de.to_string()));
                            }
                        };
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
            ActiveDispatchMode::HipWmmaBasis => {
                let variant = if is_rdna4_wmma {
                    HipBasisVariant::Rdna4WmmaBasis
                } else {
                    HipBasisVariant::Rdna3WmmaBasis
                };
                match Rdna2BasisJobState::new_with_variant(
                    dev,
                    lane,
                    shadow_stream,
                    &prep,
                    &job.target_be,
                    variant,
                    1,
                    PIPELINE_HIT_RING_CAP,
                ) {
                    Ok(b) => {
                        let macro_h = if is_rdna4_wmma { 256u32 } else { 128u32 };
                        let initial_rows = eff_params.search_m().max(macro_h);
                        let tuner = AdaptiveBatchTuner::for_row_sliced(
                            eff_params.search_m(),
                            macro_h,
                            initial_rows,
                        )
                        .with_halve_thresh_ms(600.0);
                        (
                            BackendJobState::Rdna2Basis(b),
                            tuner,
                            ActiveDispatchMode::HipWmmaBasis,
                        )
                    }
                    Err(e) => {
                        warn!(
                            error = %e,
                            "HIP basis-resident WMMA init failed; falling back to dense"
                        );
                        prep.free_all(dev);
                        let mut dense_prep = prepare_gpu_job_with_options(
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
                        dense_prep.release_per_nonce_scratch(dev);
                        let d = match DensePingPongJobState::new(
                            dev,
                            lane,
                            &dense_prep,
                            &job.target_be,
                        ) {
                            Ok(d) => d,
                            Err(de) => {
                                dense_prep.free_all(dev);
                                return Err(JobPrepError::InvalidGeometry(de.to_string()));
                            }
                        };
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
                        self.finish_bind(
                            dev,
                            active_stream,
                            job,
                            dense_prep,
                            BackendJobState::Dense(d),
                            tuner,
                            ActiveDispatchMode::DenseMacroTile,
                            dispatch.auto_selected,
                        );
                        return Ok(true);
                    }
                }
            }
            ActiveDispatchMode::HipWmmaPacked => {
                let wmma_arch = if is_rdna4_wmma {
                    HipWmmaArch::Rdna4
                } else {
                    HipWmmaArch::Rdna3
                };
                match HipWmmaPackedJobState::new(
                    dev,
                    lane,
                    shadow_stream,
                    &prep,
                    &job.target_be,
                    wmma_arch,
                ) {
                    Ok(w) => {
                        let macro_h = match wmma_arch {
                            HipWmmaArch::Rdna3 => 128u32,
                            HipWmmaArch::Rdna4 => 256u32,
                        };
                        let initial_rows = eff_params.search_m().max(macro_h);
                        (
                            BackendJobState::HipWmmaPacked(w),
                            AdaptiveBatchTuner::for_row_sliced(
                                eff_params.search_m(),
                                macro_h,
                                initial_rows,
                            )
                            .with_halve_thresh_ms(600.0),
                            ActiveDispatchMode::HipWmmaPacked,
                        )
                    }
                    Err(e) => {
                        warn!(error = %e, "HIP packed-WMMA init failed; falling back to dense");
                        prep.free_all(dev);
                        let mut dense_prep = prepare_gpu_job_with_options(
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
                        dense_prep.release_per_nonce_scratch(dev);
                        let d = match DensePingPongJobState::new(
                            dev,
                            lane,
                            &dense_prep,
                            &job.target_be,
                        ) {
                            Ok(d) => d,
                            Err(de) => {
                                dense_prep.free_all(dev);
                                return Err(JobPrepError::InvalidGeometry(de.to_string()));
                            }
                        };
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
                // `DensePingPongJobState` owns dedicated 2-slot `noise_a`/`perm_a`/`seed_a`
                // buffers; free `PreparedGpuJob`'s unused single-slot A scratch before alloc.
                prep.release_per_nonce_scratch(dev);
                let d = match DensePingPongJobState::new(dev, lane, &prep, &job.target_be) {
                    Ok(d) => d,
                    Err(e) => {
                        prep.free_all(dev);
                        return Err(JobPrepError::InvalidGeometry(e.to_string()));
                    }
                };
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
        self.active_mode = Some(mode);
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
        self.active_slot = 0;
        self.submitted_nonces.clear();
    }

    fn ensure_graph_pool(&mut self, dev: &dyn GpuDevice, needed_chunks: usize) {
        // On RDNA2/3/4 basis-resident lanes (`HipRdna2Basis` / `HipWmmaBasis`), each step
        // dispatches a single ~100-440 ms kernel: ROCm `hipGraphExec_t` adds 8-12 MiB of
        // command-buffer VRAM and ~200 ms capture latency on job/epoch switches with zero
        // throughput gain over direct depth-2 stream submission.
        if !self.use_graphs
            || matches!(
                self.active_mode,
                Some(ActiveDispatchMode::HipRdna2Basis | ActiveDispatchMode::HipWmmaBasis)
            )
        {
            self.graphs = None;
            self.graphs_chunk_cap = 0;
            self.graphs_epoch = None;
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
    /// 1. Ensures `active_slot` is prepped & launched on `active_stream` (if queue is empty).
    /// 2. Overlaps `front_slot ^ 1` prep on `shadow_stream` while GPU runs `front_slot`.
    /// 3. Once the adaptive tuner & graph capture have settled (`depth-2`), immediately pre-launches
    ///    `front_slot ^ 1` onto `active_stream` before waiting on `front_slot` so the GPU transitions
    ///    between back-to-back nonces with zero host wakeup/D2H idle bubble.
    /// 4. Waits for `front_slot` via `AdaptiveEventSync` (zero blocking `stream_synchronize`).
    /// 5. Collects hits on non-blocking `shadow_stream` (never stalling `active_stream`), updates
    ///    `GpuHashrateMeter` + `--iter-profile`, and tunes `150 ms` batch/chunks.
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
        if self.graphs_epoch != Some(expected_epoch) && self.in_flight.is_empty() {
            if let Some(ref mut g) = self.graphs {
                g.invalidate_all();
            }
            self.graphs_epoch = Some(expected_epoch);
        }

        // 1. If nothing is in-flight yet, ensure `active_slot` is prepared and launch it.
        if self.in_flight.is_empty() {
            let slot = self.active_slot & 1;
            if self.prepared[slot].is_none() {
                self.prepare_slot_async(dev, shadow_stream, slot, &mut alloc_nonces)?;
            }
            let effective_cancel_ptr = match self.backend_state.as_mut() {
                Some(st) => st.prepare_cancel_ptr(
                    dev,
                    active_stream,
                    cancel_device_ptr,
                    expected_epoch,
                )?,
                None => cancel_device_ptr,
            };
            self.launch_prepared_chunk(
                dev,
                active_stream,
                slot,
                effective_cancel_ptr,
                expected_epoch,
            )?;
        }

        let (front_slot, front_epoch) = self
            .in_flight
            .front()
            .map(|s| (s.slot, s.expected_epoch))
            .expect("in_flight must be populated after launch_prepared_chunk");
        let other = front_slot ^ 1;
        let epoch_steady =
            front_epoch == expected_epoch && cancel_atomic.load(Ordering::Acquire) == front_epoch;

        // 2. Overlap: while `active_stream` executes `front_slot`, prepare `other` on `shadow_stream`!
        if !self.pending_tuner_reconfig && self.prepared[other].is_none() && epoch_steady {
            let _ = self.prepare_slot_async(dev, shadow_stream, other, &mut alloc_nonces);
        }

        // 3. Depth-2 zero-bubble pre-launch: when `front_slot` is on its final chunk, the adaptive
        //    tuner has settled (`>= 2` unchanged slot boundaries), no tuner resize is pending, and
        //    any active graph slot for `other` is already captured, enqueue `other` onto
        //    `active_stream` right behind `front_slot` BEFORE waiting on `front_slot`.
        //    `slots[front_slot]` and `slots[other]` have strictly disjoint device buffers & events,
        //    so `active_stream` transitions back-to-back with zero GPU idle gap while the host
        //    wakes up and reads `front_slot`'s hits on non-blocking `shadow_stream`.
        let front_is_final_chunk = self.prepared[front_slot]
            .as_ref()
            .is_none_or(|m| m.next_chunk + 1 >= m.total_chunks);
        let other_ready_at_chunk0 = self.prepared[other]
            .as_ref()
            .is_some_and(|m| m.next_chunk == 0);
        let other_graph_ready = self
            .graphs
            .as_ref()
            .is_none_or(|g| g.is_slot_captured(0, other));
        // Depth-2 zero-bubble pre-launch is safe for AMD HIP lanes and `CudaCompact128`
        // (neither mutates stream L2 persistence attributes per chunk; `DenseMacroTile` still
        // updates persisting L2 windows on `active_stream`).
        let allow_depth2 = dev.identity().vendor == tominer_hal::Vendor::Amd
            || matches!(self.active_mode, Some(ActiveDispatchMode::CudaCompact128));
        if allow_depth2
            && self.in_flight.len() == 1
            && !self.pending_tuner_reconfig
            && self.tuner_settled_steps >= 2
            && front_is_final_chunk
            && other_ready_at_chunk0
            && other_graph_ready
            && epoch_steady
            && cancel_atomic.load(Ordering::Acquire) == front_epoch
        {
            let effective_cancel_ptr = match self.backend_state.as_mut() {
                Some(st) => st.prepare_cancel_ptr(
                    dev,
                    active_stream,
                    cancel_device_ptr,
                    front_epoch,
                )?,
                None => cancel_device_ptr,
            };
            self.launch_prepared_chunk(
                dev,
                active_stream,
                other,
                effective_cancel_ptr,
                front_epoch,
            )?;
        }

        // 4. Wait for the front in-flight step via calibrated `AdaptiveEventSync`.
        let step = self
            .in_flight
            .pop_front()
            .expect("in_flight must have a front step");
        let sync_stats = self.event_syncs[step.slot]
            .wait_calibrated(cancel_atomic, step.expected_epoch)?;
        let now = Instant::now();
        let eff_start = self
            .last_step_completed_at
            .map_or(step.launched_at, |prev| prev.max(step.launched_at));
        let step_elapsed = now.saturating_duration_since(eff_start);
        let sync_wait_ms = sync_stats.total_wait.as_secs_f64() * 1_000.0;

        if sync_stats.cancelled {
            let cur_epoch = cancel_atomic.load(Ordering::Acquire);
            if let Some(st) = self.backend_state.as_mut() {
                st.signal_cancel_dev(dev, cur_epoch);
            }
            let _ = dev.stream_synchronize(active_stream);
            let _ = dev.stream_synchronize(shadow_stream);
            if let Some(st) = self.backend_state.as_ref() {
                st.sync_cancel_stream(dev);
            }
            self.in_flight.clear();
            self.last_step_completed_at = None;
            self.tuner_settled_steps = 0;
            self.pending_tuner_reconfig = false;
            self.prepared = [None, None];
            for es in &mut self.event_syncs {
                es.reset_warmup();
            }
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
        self.last_step_completed_at = Some(now);
        // When depth-2 pre-launch already queued the next step behind `step` on `active_stream`,
        // its actual GPU execution starts right now (`now`), not when it was enqueued earlier.
        // Rebase its EventSync origin so EWMA tracks true single-step duration (`1x`) rather than `2x`.
        if let Some(next_step) = self.in_flight.front() {
            self.event_syncs[next_step.slot].rebase_origin_now();
        }

        // 5. Read back `hit_count` and any rare winning `HitRecord`s. When a depth-2 step is
        //    already queued on `active_stream`, use non-blocking `shadow_stream` so we never
        //    stall the running kernel; when `in_flight` is empty, use `active_stream` directly
        //    so we don't wait behind overlapped `prepare_slot_async` work on `shadow_stream`.
        let d2h_stream = if self.in_flight.is_empty() {
            active_stream
        } else {
            shadow_stream
        };
        let d2h_start = Instant::now();
        let raw_hits = self.collect_slot_hits(dev, d2h_stream, &step)?;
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
        //    boundaries (`finished_slot`). If a resize/chunk change is triggered while depth-2
        //    still has `other` in-flight, defer applying the resize until `in_flight.is_empty()`
        //    (the very next step, since `pending_tuner_reconfig` halts pre-launching).
        let step_ms = step_elapsed.as_secs_f64() * 1_000.0;
        if finished_slot {
            if !self.pending_tuner_reconfig {
                let tuner_changed = self
                    .tuner
                    .as_mut()
                    .is_some_and(|t| t.observe_step_ms(step_ms));
                if tuner_changed {
                    self.tuner_settled_steps = 0;
                    self.pending_tuner_reconfig = true;
                } else {
                    self.tuner_settled_steps = self.tuner_settled_steps.saturating_add(1);
                }
            }
            if self.pending_tuner_reconfig && self.in_flight.is_empty() {
                // Sync both streams and ALWAYS invalidate pre-captured graphs before resizing
                // slot buffers or changing chunk geometry (prevents CUresult=700 dangling pointers).
                let _ = dev.stream_synchronize(active_stream);
                let _ = dev.stream_synchronize(shadow_stream);
                self.prepared = [None, None];
                self.last_step_completed_at = None;
                self.tuner_settled_steps = 0;
                self.pending_tuner_reconfig = false;
                for es in &mut self.event_syncs {
                    es.reset_warmup();
                }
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
                    c.ensure_slot_capacity(dev, &gj.params, new_batch)?;
                }
                self.ensure_graph_pool(dev, new_chunks);
            }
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
                // Slot resizing happens exclusively on synchronized slot boundaries when
                // `self.in_flight.is_none()` (never mid-flight during overlapped prep).
                c.enqueue_prep(dev, shadow_stream, slot, gpu_job, job.cert_version, &nonces)?;
            }
            Some(BackendJobState::Rdna2Basis(b)) => {
                b.enqueue_prep(dev, shadow_stream, slot, gpu_job, job.cert_version, &nonces)?;
            }
            Some(BackendJobState::HipWmmaPacked(w)) => {
                w.enqueue_prep(dev, shadow_stream, slot, gpu_job, job.cert_version, &nonces)?;
            }
            Some(BackendJobState::Dense(d)) => {
                d.enqueue_prep(dev, shadow_stream, slot, gpu_job, job.cert_version, &nonces)?;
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
        let mut launched_at = Instant::now();

        match self.backend_state.as_ref() {
            Some(BackendJobState::Compact128(c)) => {
                let s = &c.slots[slot & 1];
                if chunk == 0 {
                    dev.stream_wait_event(active_stream, s.prep_done)?;
                }
                let total_n_blks = (p.n / c.cta_n).max(1);
                let base_n_blk_count = (total_n_blks / frozen_chunk_steps).max(1);
                let n_blk_start = ((chunk as u32) * base_n_blk_count).min(total_n_blks);
                let n_blk_count = base_n_blk_count.min(total_n_blks.saturating_sub(n_blk_start));
                // Compact128 has 24,576 MACs/B arithmetic intensity (~1% mem bus); skip per-chunk
                // `cuCtxSetLimit` + `cuStreamSetAttribute` L2 window mutations so depth-2 zero-bubble
                // pre-launch runs without driver-level context-limit stalls.

                let chunk_cols = (n_blk_count * c.cta_n) as u64;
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
                            launched_at = Instant::now();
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
                            launched_at = Instant::now();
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
                step_tiles = (batch_size as u64)
                    * ((row_count / p.rows_pattern) as u64)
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
                                batch_size,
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
                            launched_at = Instant::now();
                            b.launch_chunk_ops(
                                dev,
                                active_stream,
                                slot,
                                &p,
                                row_start,
                                row_count,
                                batch_size,
                                job_gen,
                                cancel_device_ptr,
                                expected_epoch,
                            )?;
                        } else {
                            launched_at = Instant::now();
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
                        batch_size,
                        job_gen,
                        cancel_device_ptr,
                        expected_epoch,
                    )?;
                }
            }
            Some(BackendJobState::HipWmmaPacked(w)) => {
                let s = &w.slots[slot & 1];
                if chunk == 0 {
                    dev.stream_wait_event(active_stream, s.prep_done)?;
                }
                let slice_rows_cfg = frozen_slice_rows;
                let row_start = (chunk as u32) * slice_rows_cfg;
                let row_count = slice_rows_cfg.min(search_m.saturating_sub(row_start));
                step_tiles = (batch_size as u64)
                    * ((row_count / p.rows_pattern) as u64)
                    * ((p.n / p.cols_pattern) as u64);

                if let Some(ref mut graphs) = self.graphs {
                    if !graphs.is_slot_captured(chunk, slot) {
                        let mut record = || {
                            w.launch_chunk_ops(
                                dev,
                                active_stream,
                                slot,
                                &p,
                                row_start,
                                row_count,
                                batch_size,
                                job_gen,
                                cancel_device_ptr,
                                expected_epoch,
                            )
                        };
                        if let Err(err) =
                            graphs.capture_and_upload_slot(chunk, slot, active_stream, &mut record)
                        {
                            debug!(error = %err, "HIP packed-WMMA graph capture failed; using direct launch");
                            self.use_graphs = false;
                            self.graphs = None;
                            launched_at = Instant::now();
                            w.launch_chunk_ops(
                                dev,
                                active_stream,
                                slot,
                                &p,
                                row_start,
                                row_count,
                                batch_size,
                                job_gen,
                                cancel_device_ptr,
                                expected_epoch,
                            )?;
                        } else {
                            launched_at = Instant::now();
                            graphs.launch_slot(chunk, slot, active_stream)?;
                        }
                    } else {
                        graphs.launch_slot(chunk, slot, active_stream)?;
                    }
                } else {
                    w.launch_chunk_ops(
                        dev,
                        active_stream,
                        slot,
                        &p,
                        row_start,
                        row_count,
                        batch_size,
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
                            launched_at = Instant::now();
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
                            launched_at = Instant::now();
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
        self.in_flight.push_back(InFlightStep {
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
        shadow_stream: StreamHandle,
        step: &InFlightStep,
    ) -> Result<Vec<HitRecord>, SelfTestError> {
        let (hit_count_buf, hit_count_pinned, hit_ring_buf, staging, hit_cap, stamp_single_nonce) =
            match self.backend_state.as_mut() {
                Some(BackendJobState::Compact128(c)) => {
                    let s = &mut c.slots[step.slot];
                    (
                        s.hit_count_buf,
                        Some(s.hit_count_pinned),
                        s.hit_ring_buf,
                        &mut s.hit_staging,
                        PIPELINE_HIT_RING_CAP,
                        false,
                    )
                }
                Some(BackendJobState::Rdna2Basis(b)) => {
                    let stamp_nonce = b.variant == HipBasisVariant::Rdna2Legacy;
                    let s = &mut b.slots[step.slot];
                    (
                        s.hit_count_buf,
                        None,
                        s.hit_ring_buf,
                        &mut s.hit_staging,
                        s.hit_ring_cap,
                        stamp_nonce,
                    )
                }
                Some(BackendJobState::HipWmmaPacked(w)) => {
                    let s = &mut w.slots[step.slot];
                    (
                        s.hit_count_buf,
                        None,
                        s.hit_ring_buf,
                        &mut s.hit_staging,
                        s.hit_ring_cap,
                        false,
                    )
                }
                Some(BackendJobState::Dense(d)) => {
                    let s = &mut d.slots[step.slot];
                    (
                        s.hit_count_buf,
                        None,
                        s.hit_ring_buf,
                        &mut s.hit_staging,
                        PIPELINE_HIT_RING_CAP,
                        true,
                    )
                }
                None => return Ok(Vec::new()),
            };

        let count_bytes: [u8; 4] = if let Some(pinned) = hit_count_pinned {
            // SAFETY: `launch_chunk_ops` already copied `hit_count_buf` into `hit_count_pinned`
            // on `active_stream` before `event_syncs[step.slot]` signaled completion, and both
            // `CudaDevice` (`cuMemHostAlloc`) and `MockDevice` (`Aligned64`) guarantee >= 64 B
            // alignment, so a volatile host `u32` read observes the exact hit count with zero
            // cross-stream synchronization.
            debug_assert_eq!(
                (pinned.host_ptr as usize) % std::mem::align_of::<u32>(),
                0,
                "hit_count_pinned must be at least 4-byte aligned"
            );
            let p = pinned.host_ptr.cast::<u32>();
            unsafe { std::ptr::read_volatile(p) }.to_le_bytes()
        } else {
            let mut buf = [0u8; 4];
            dev.memcpy_dtoh_async(&mut buf, hit_count_buf, shadow_stream)?;
            dev.stream_synchronize(shadow_stream)?;
            buf
        };
        let count = u32::from_le_bytes(count_bytes).min(hit_cap) as usize;
        if count == 0 {
            return Ok(Vec::new());
        }

        let rec_size = std::mem::size_of::<HitRecord>();
        let bytes_needed = count * rec_size;
        dev.memcpy_dtoh_async(&mut staging[..bytes_needed], hit_ring_buf, shadow_stream)?;
        dev.stream_synchronize(shadow_stream)?;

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
                    .saturating_add(layout.schedule_joint_bytes as u64),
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

type WinningTileSet = std::collections::BTreeSet<(u64, u32, u32)>;

/// Computes the exact CPU `pow_ref` winning set `(nonce, tile_row, tile_col)` for a given
/// `PreparedGpuJob`, `target_be`, `cert_version`, `nonces`, and optional column-offset range
/// `(col_start, col_end)` (`c_off >= col_start && c_off < col_end`).
fn compute_cpu_winning_tiles(
    gpu_job: &PreparedGpuJob,
    target_be: &[u8; 32],
    cert_version: u32,
    nonces: &[u64],
    col_range: Option<(u32, u32)>,
) -> Result<(WinningTileSet, usize), SelfTestError> {
    let p = gpu_job.params;
    let bound_le = penalized_target_bound_le(target_be, &gpu_job.config)
        .ok_or_else(|| SelfTestError::InvalidGeometry("selftest bound overflow".into()))?;
    let row_offsets = gpu_job.config.rows_pattern.valid_offsets_in(p.search_m());
    let col_offsets: Vec<u32> = gpu_job
        .config
        .cols_pattern
        .valid_offsets_in(p.n)
        .into_iter()
        .filter(|&c| col_range.map(|(lo, hi)| c >= lo && c < hi).unwrap_or(true))
        .collect();
    let row_rel = gpu_job.config.rows_pattern.to_list();
    let col_rel = gpu_job.config.cols_pattern.to_list();
    let tile_h = row_rel.len();
    let tile_w = col_rel.len();
    let all_rows: Vec<usize> = (0..p.search_m() as usize).collect();
    let all_cols: Vec<usize> = (0..p.n as usize).collect();
    let bf = gpu_job.base_fill as i32;
    let mut dot_slice = vec![0i32; tile_h * tile_w];
    let mut cpu_hits = std::collections::BTreeSet::<(u64, u32, u32)>::new();
    let mut noise_b_cached: Option<Vec<Vec<i8>>> = None;

    for &nonce in nonces {
        let a_seed = gpu_job.compute_nonce_seed(nonce, cert_version)?;
        let (noise_a, noise_b_t) = tominer_pearl::compute_noise_for_indices(
            p.k as usize,
            p.rank as usize,
            (gpu_job.b_noise_seed, a_seed),
            &all_rows,
            &all_cols,
        );
        let nb = noise_b_cached.get_or_insert(noise_b_t);
        for &r_off in &row_offsets {
            for &c_off in &col_offsets {
                dot_slice.fill(0);
                let mut jp = [0u32; 16];
                for slice in 0..(p.k as usize / 128) {
                    let l0 = slice * 128;
                    let l1 = l0 + 128;
                    let mut xored = 0u32;
                    for (u, &dr) in row_rel.iter().enumerate() {
                        let ra = &noise_a[(r_off + dr) as usize][l0..l1];
                        for (v, &dc) in col_rel.iter().enumerate() {
                            let rb = &nb[(c_off + dc) as usize][l0..l1];
                            let mut acc = dot_slice[u * tile_w + v];
                            for idx in 0..128 {
                                let va = (ra[idx] as i32) + bf;
                                let vb = (rb[idx] as i32) + bf;
                                acc = acc.wrapping_add(va * vb);
                            }
                            dot_slice[u * tile_w + v] = acc;
                            xored ^= acc as u32;
                        }
                    }
                    let tid = slice & 15;
                    jp[tid] = jp[tid].rotate_left(13) ^ xored;
                }
                let h = tominer_pearl::compute_jackpot_hash(&jp, &a_seed);
                if tominer_pearl::meets_bound_le(&h, &bound_le) {
                    cpu_hits.insert((nonce, r_off, c_off));
                }
            }
        }
    }

    let tiles_checked = nonces.len() * row_offsets.len() * col_offsets.len();
    Ok((cpu_hits, tiles_checked))
}

/// Qualifies optional specialized lanes (`compact128` strided `16x12`, RDNA2 `basis-gather` `8x16`/`16x16`,
/// RDNA3/4 WMMA basis/packed `8x16`, and dense `8x16`) against CPU `pow_ref::verify_plain_proof` with
/// `verify_merkle_parity: true` and exact GPU-vs-CPU hit-set equality.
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
        let res = (|| -> Result<usize, SelfTestError> {
            if !is_mock_dev(dev) {
                let mut exec = tominer_pearl::SliceExecutor::new(dev, lane)?;
                let run_res = (|| -> Result<usize, SelfTestError> {
                    let mut found = 0usize;
                    for nonce in [3u64, 4u64] {
                        gpu_job.prepare_nonce_on_stream(
                            dev,
                            lane.jobprep_module(),
                            active_stream,
                            nonce,
                            3,
                        )?;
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
                            tominer_pearl::verify_plain_proof(
                                &active_job,
                                &proof,
                                Some(&h.sample_words),
                            )?;
                            found += 1;
                        }
                    }
                    Ok(found)
                })();
                let _ = dev.stream_synchronize(active_stream);
                exec.free_all(dev);
                let found = run_res?;
                if found != expected.len() {
                    return Err(SelfTestError::DualHitCountMismatch {
                        expected: expected.len(),
                        actual: found,
                    });
                }
                Ok(found)
            } else {
                for e in &expected {
                    let proof = gpu_job.open_plain_proof(e.nonce, e.tile_row, e.tile_col)?;
                    tominer_pearl::verify_plain_proof(&active_job, &proof, Some(&e.sample_words))?;
                }
                Ok(expected.len())
            }
        })();
        gpu_job.free_all(dev);
        rep.dense_8x16_verified_hits = res?;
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
        let res = (|| -> Result<usize, SelfTestError> {
            let mut basis_state =
                Rdna2BasisJobState::new(dev, lane, shadow_stream, &gpu_job, &target_be, false)?;
            let run_res = (|| -> Result<usize, SelfTestError> {
                if !is_mock_dev(dev) {
                    let mut found = 0usize;
                    for nonce in [5u64, 6u64] {
                        basis_state.enqueue_prep(dev, shadow_stream, 0, &gpu_job, 3, &[nonce])?;
                        dev.stream_wait_event(active_stream, basis_state.slots[0].prep_done)?;
                        basis_state.launch_chunk_ops(
                            dev,
                            active_stream,
                            0,
                            &p_basis,
                            0,
                            p_basis.search_m(),
                            1,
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
                                let mut rec: HitRecord =
                                    unsafe { std::ptr::read_unaligned(ch.as_ptr().cast()) };
                                rec.nonce = nonce;
                                rec.job_gen = 2;
                                let proof =
                                    gpu_job.open_plain_proof(rec.nonce, rec.tile_row, rec.tile_col)?;
                                tominer_pearl::verify_plain_proof(
                                    &active_job,
                                    &proof,
                                    Some(&rec.sample_words),
                                )?;
                                found += 1;
                            }
                        }
                    }
                    if found != expected.len() {
                        return Err(SelfTestError::DualHitCountMismatch {
                            expected: expected.len(),
                            actual: found,
                        });
                    }
                    Ok(found)
                } else {
                    Ok(expected.len())
                }
            })();
            let _ = dev.stream_synchronize(active_stream);
            let _ = dev.stream_synchronize(shadow_stream);
            basis_state.free_all(dev);
            run_res
        })();
        gpu_job.free_all(dev);
        rep.rdna2_basis_verified_hits = res?;
    }

    // 2b. Qualify AMD RDNA2 strided `8x16` (`base_fill = 63`, `prl_gemm_rdna2_dot4_basis_strided_8x16`)
    //     with exact 100.0% GPU-vs-CPU hit-set equality.
    if lane.supports_rdna2_strided_8x16() {
        let p_strided = PearlMiningParams {
            m: 129,
            n: 256,
            k: 2_048,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        let cfg_strided = PearlMiningConfig::with_strided_rdna2_8x16(p_strided);
        let mut loose_target = [0u8; 32];
        // `2^233 * (8*16*2048) = 2^251 = 1/32 * 2^256`: ~8/256 hits (well within 64-entry ring),
        // enabling exact 100.0% GPU-vs-CPU hit-set equality.
        loose_target[2] = 0x02;
        let gpu_job = prepare_gpu_job_with_options(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &header_76b,
            p_strided,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: true,
                rows_pattern_spec: cfg_strided.rows_pattern_spec,
                cols_pattern_spec: cfg_strided.cols_pattern_spec,
                compact128: false,
                basis_only: true,
                use_base_fill_63: true,
            },
        )?;
        let active_job = ActiveJob {
            job_generation: 22,
            job_id: "selftest-rdna2-strided-8x16".into(),
            header_76b,
            target_be: loose_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params: p_strided,
        };
        let res = (|| -> Result<usize, SelfTestError> {
            let mut st_state =
                Rdna2BasisJobState::new(dev, lane, shadow_stream, &gpu_job, &loose_target, true)?;
            let run_res = (|| -> Result<usize, SelfTestError> {
                if !is_mock_dev(dev) {
                    let test_nonces = [9u64];
                    st_state.enqueue_prep(dev, shadow_stream, 0, &gpu_job, 3, &test_nonces)?;
                    dev.stream_wait_event(active_stream, st_state.slots[0].prep_done)?;
                    st_state.launch_chunk_ops(
                        dev,
                        active_stream,
                        0,
                        &p_strided,
                        0,
                        p_strided.search_m(),
                        test_nonces.len() as u32,
                        22,
                        0,
                        0,
                    )?;
                    dev.stream_synchronize(active_stream)?;
                    let mut cb = [0u8; 4];
                    dev.memcpy_dtoh(&mut cb, st_state.slots[0].hit_count_buf)?;
                    let raw_cnt = u32::from_le_bytes(cb) as usize;
                    let cnt = raw_cnt.min(PIPELINE_HIT_RING_CAP as usize);
                    let mut gpu_hits = std::collections::BTreeSet::<(u64, u32, u32)>::new();
                    let mut verified = 0usize;
                    if cnt > 0 {
                        let sz = std::mem::size_of::<HitRecord>();
                        let bytes = cnt * sz;
                        dev.memcpy_dtoh(
                            &mut st_state.slots[0].hit_staging[..bytes],
                            st_state.slots[0].hit_ring_buf,
                        )?;
                        for ch in st_state.slots[0].hit_staging[..bytes].chunks_exact(sz) {
                            // SAFETY: `HitRecord` is `#[repr(C)]` POD of 96 bytes.
                            let rec: HitRecord =
                                unsafe { std::ptr::read_unaligned(ch.as_ptr().cast()) };
                            gpu_hits.insert((rec.nonce, rec.tile_row, rec.tile_col));
                            let proof =
                                gpu_job.open_plain_proof(rec.nonce, rec.tile_row, rec.tile_col)?;
                            tominer_pearl::verify_plain_proof(
                                &active_job,
                                &proof,
                                Some(&rec.sample_words),
                            )?;
                            verified += 1;
                        }
                    }
                    let (cpu_hits, tiles_checked) = compute_cpu_winning_tiles(
                        &gpu_job,
                        &loose_target,
                        3,
                        &test_nonces,
                        None,
                    )?;
                    info!(
                        pci = %dev.identity().pci_bdf,
                        rdna2_strided_gpu_hits = raw_cnt,
                        rdna2_strided_cpu_hits = cpu_hits.len(),
                        rdna2_strided_tiles_checked = tiles_checked,
                        "rdna2 strided 8x16 full-grid hit completeness check"
                    );
                    if raw_cnt != cpu_hits.len() || gpu_hits != cpu_hits || cpu_hits.is_empty() {
                        return Err(SelfTestError::DualHitCountMismatch {
                            expected: cpu_hits.len().max(1),
                            actual: raw_cnt,
                        });
                    }
                    Ok(verified)
                } else {
                    let mut mock_job_ok = active_job;
                    let mut permissive = [0xFFu8; 32];
                    permissive[0] = 0x00;
                    permissive[1] = 0x00;
                    permissive[2] = 0x3F;
                    mock_job_ok.target_be = permissive;
                    let proof = gpu_job.open_plain_proof(9, 0, 0)?;
                    tominer_pearl::verify_plain_proof(&mock_job_ok, &proof, None)?;
                    Ok(1)
                }
            })();
            let _ = dev.stream_synchronize(active_stream);
            let _ = dev.stream_synchronize(shadow_stream);
            st_state.free_all(dev);
            run_res
        })();
        gpu_job.free_all(dev);
        rep.rdna2_basis_verified_hits = rep.rdna2_basis_verified_hits.max(res?);
    }

    // 2c. Qualify AMD RDNA3/4 basis-resident rank-128 WMMA strided `8x16` (`base_fill = 63`)
    //     with exact 100.0% GPU-vs-CPU hit-set equality.
    for (enabled, variant, m_val, job_gen, job_id) in [
        (
            lane.supports_rdna3_wmma_basis(),
            HipBasisVariant::Rdna3WmmaBasis,
            129u32,
            23u64,
            "selftest-rdna3-wmma-basis-8x16",
        ),
        (
            lane.supports_rdna4_wmma_basis(),
            HipBasisVariant::Rdna4WmmaBasis,
            257u32,
            24u64,
            "selftest-rdna4-wmma-basis-8x16",
        ),
    ] {
        if !enabled {
            continue;
        }
        let p_wb = PearlMiningParams {
            m: m_val,
            n: 256,
            k: 2_048,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        let cfg_wb = if variant == HipBasisVariant::Rdna4WmmaBasis {
            PearlMiningConfig::with_strided_rdna4_8x16(p_wb)
        } else {
            PearlMiningConfig::with_strided_rdna3_8x16(p_wb)
        };
        let mut loose_target = [0u8; 32];
        loose_target[2] = 0x02;
        let gpu_job = prepare_gpu_job_with_options(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &header_76b,
            p_wb,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: true,
                rows_pattern_spec: cfg_wb.rows_pattern_spec,
                cols_pattern_spec: cfg_wb.cols_pattern_spec,
                compact128: false,
                basis_only: true,
                use_base_fill_63: true,
            },
        )?;
        let active_job = ActiveJob {
            job_generation: job_gen,
            job_id: job_id.into(),
            header_76b,
            target_be: loose_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params: p_wb,
        };
        let res = (|| -> Result<usize, SelfTestError> {
            let mut st_state = Rdna2BasisJobState::new_with_variant(
                dev,
                lane,
                shadow_stream,
                &gpu_job,
                &loose_target,
                variant,
                1,
                PIPELINE_HIT_RING_CAP,
            )?;
            let run_res = (|| -> Result<usize, SelfTestError> {
                if !is_mock_dev(dev) {
                    let test_nonces = [9u64];
                    st_state.enqueue_prep(dev, shadow_stream, 0, &gpu_job, 3, &test_nonces)?;
                    dev.stream_wait_event(active_stream, st_state.slots[0].prep_done)?;
                    st_state.launch_chunk_ops(
                        dev,
                        active_stream,
                        0,
                        &p_wb,
                        0,
                        p_wb.search_m(),
                        test_nonces.len() as u32,
                        job_gen,
                        0,
                        0,
                    )?;
                    dev.stream_synchronize(active_stream)?;
                    let mut cb = [0u8; 4];
                    dev.memcpy_dtoh(&mut cb, st_state.slots[0].hit_count_buf)?;
                    let raw_cnt = u32::from_le_bytes(cb) as usize;
                    let cnt = raw_cnt.min(PIPELINE_HIT_RING_CAP as usize);
                    let mut gpu_hits = std::collections::BTreeSet::<(u64, u32, u32)>::new();
                    let mut verified = 0usize;
                    if cnt > 0 {
                        let sz = std::mem::size_of::<HitRecord>();
                        let bytes = cnt * sz;
                        dev.memcpy_dtoh(
                            &mut st_state.slots[0].hit_staging[..bytes],
                            st_state.slots[0].hit_ring_buf,
                        )?;
                        for ch in st_state.slots[0].hit_staging[..bytes].chunks_exact(sz) {
                            // SAFETY: `HitRecord` is `#[repr(C)]` POD of 96 bytes.
                            let rec: HitRecord =
                                unsafe { std::ptr::read_unaligned(ch.as_ptr().cast()) };
                            gpu_hits.insert((rec.nonce, rec.tile_row, rec.tile_col));
                            let proof =
                                gpu_job.open_plain_proof(rec.nonce, rec.tile_row, rec.tile_col)?;
                            tominer_pearl::verify_plain_proof(
                                &active_job,
                                &proof,
                                Some(&rec.sample_words),
                            )?;
                            verified += 1;
                        }
                    }
                    let (cpu_hits, tiles_checked) = compute_cpu_winning_tiles(
                        &gpu_job,
                        &loose_target,
                        3,
                        &test_nonces,
                        None,
                    )?;
                    info!(
                        pci = %dev.identity().pci_bdf,
                        lane = job_id,
                        wmma_basis_gpu_hits = raw_cnt,
                        wmma_basis_cpu_hits = cpu_hits.len(),
                        wmma_basis_tiles_checked = tiles_checked,
                        "wmma basis strided 8x16 full-grid hit completeness check"
                    );
                    if raw_cnt != cpu_hits.len() || gpu_hits != cpu_hits || cpu_hits.is_empty() {
                        return Err(SelfTestError::DualHitCountMismatch {
                            expected: cpu_hits.len().max(1),
                            actual: raw_cnt,
                        });
                    }
                    Ok(verified)
                } else {
                    let mut mock_job_ok = active_job;
                    let mut permissive = [0xFFu8; 32];
                    permissive[0] = 0x00;
                    permissive[1] = 0x00;
                    permissive[2] = 0x3F;
                    mock_job_ok.target_be = permissive;
                    let proof = gpu_job.open_plain_proof(9, 0, 0)?;
                    tominer_pearl::verify_plain_proof(&mock_job_ok, &proof, None)?;
                    Ok(1)
                }
            })();
            let _ = dev.stream_synchronize(active_stream);
            let _ = dev.stream_synchronize(shadow_stream);
            st_state.free_all(dev);
            run_res
        })();
        gpu_job.free_all(dev);
        rep.rdna2_basis_verified_hits = rep.rdna2_basis_verified_hits.max(res?);
    }

    // 2d. Qualify AMD RDNA3/4 K-panel packed WMMA strided `8x16` (`HipWmmaPacked`)
    //     with exact 100.0% GPU-vs-CPU hit-set equality.
    for (enabled, wmma_arch, m_val, job_gen, job_id) in [
        (
            lane.supports_rdna3_wmma_packed(),
            HipWmmaArch::Rdna3,
            129u32,
            25u64,
            "selftest-rdna3-wmma-packed-8x16",
        ),
        (
            lane.supports_rdna4_wmma_packed(),
            HipWmmaArch::Rdna4,
            257u32,
            26u64,
            "selftest-rdna4-wmma-packed-8x16",
        ),
    ] {
        if !enabled {
            continue;
        }
        let p_wp = PearlMiningParams {
            m: m_val,
            n: 256,
            k: 2_048,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        let cfg_wp = if wmma_arch == HipWmmaArch::Rdna4 {
            PearlMiningConfig::with_strided_rdna4_8x16(p_wp)
        } else {
            PearlMiningConfig::with_strided_rdna3_8x16(p_wp)
        };
        let mut loose_target = [0u8; 32];
        loose_target[2] = 0x02;
        let gpu_job = prepare_gpu_job_with_options(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &header_76b,
            p_wp,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: true,
                rows_pattern_spec: cfg_wp.rows_pattern_spec,
                cols_pattern_spec: cfg_wp.cols_pattern_spec,
                compact128: false,
                basis_only: true,
                use_base_fill_63: false,
            },
        )?;
        let active_job = ActiveJob {
            job_generation: job_gen,
            job_id: job_id.into(),
            header_76b,
            target_be: loose_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params: p_wp,
        };
        let res = (|| -> Result<usize, SelfTestError> {
            let mut st_state = HipWmmaPackedJobState::new(
                dev,
                lane,
                shadow_stream,
                &gpu_job,
                &loose_target,
                wmma_arch,
            )?;
            let run_res = (|| -> Result<usize, SelfTestError> {
                if !is_mock_dev(dev) {
                    let test_nonces = [9u64];
                    st_state.enqueue_prep(dev, shadow_stream, 0, &gpu_job, 3, &test_nonces)?;
                    dev.stream_wait_event(active_stream, st_state.slots[0].prep_done)?;
                    st_state.launch_chunk_ops(
                        dev,
                        active_stream,
                        0,
                        &p_wp,
                        0,
                        p_wp.search_m(),
                        test_nonces.len() as u32,
                        job_gen,
                        0,
                        0,
                    )?;
                    dev.stream_synchronize(active_stream)?;
                    let mut cb = [0u8; 4];
                    dev.memcpy_dtoh(&mut cb, st_state.slots[0].hit_count_buf)?;
                    let raw_cnt = u32::from_le_bytes(cb) as usize;
                    let cnt = raw_cnt.min(PIPELINE_HIT_RING_CAP as usize);
                    let mut gpu_hits = std::collections::BTreeSet::<(u64, u32, u32)>::new();
                    let mut verified = 0usize;
                    if cnt > 0 {
                        let sz = std::mem::size_of::<HitRecord>();
                        let bytes = cnt * sz;
                        dev.memcpy_dtoh(
                            &mut st_state.slots[0].hit_staging[..bytes],
                            st_state.slots[0].hit_ring_buf,
                        )?;
                        for ch in st_state.slots[0].hit_staging[..bytes].chunks_exact(sz) {
                            // SAFETY: `HitRecord` is `#[repr(C)]` POD of 96 bytes.
                            let rec: HitRecord =
                                unsafe { std::ptr::read_unaligned(ch.as_ptr().cast()) };
                            gpu_hits.insert((rec.nonce, rec.tile_row, rec.tile_col));
                            let proof =
                                gpu_job.open_plain_proof(rec.nonce, rec.tile_row, rec.tile_col)?;
                            tominer_pearl::verify_plain_proof(
                                &active_job,
                                &proof,
                                Some(&rec.sample_words),
                            )?;
                            verified += 1;
                        }
                    }
                    let (cpu_hits, tiles_checked) = compute_cpu_winning_tiles(
                        &gpu_job,
                        &loose_target,
                        3,
                        &test_nonces,
                        None,
                    )?;
                    info!(
                        pci = %dev.identity().pci_bdf,
                        lane = job_id,
                        wmma_packed_gpu_hits = raw_cnt,
                        wmma_packed_cpu_hits = cpu_hits.len(),
                        wmma_packed_tiles_checked = tiles_checked,
                        "wmma packed strided 8x16 full-grid hit completeness check"
                    );
                    if raw_cnt != cpu_hits.len() || gpu_hits != cpu_hits || cpu_hits.is_empty() {
                        return Err(SelfTestError::DualHitCountMismatch {
                            expected: cpu_hits.len().max(1),
                            actual: raw_cnt,
                        });
                    }
                    Ok(verified)
                } else {
                    let mut mock_job_ok = active_job;
                    let mut permissive = [0xFFu8; 32];
                    permissive[0] = 0x00;
                    permissive[1] = 0x00;
                    permissive[2] = 0x3F;
                    mock_job_ok.target_be = permissive;
                    let proof = gpu_job.open_plain_proof(9, 0, 0)?;
                    tominer_pearl::verify_plain_proof(&mock_job_ok, &proof, None)?;
                    Ok(1)
                }
            })();
            let _ = dev.stream_synchronize(active_stream);
            let _ = dev.stream_synchronize(shadow_stream);
            st_state.free_all(dev);
            run_res
        })();
        gpu_job.free_all(dev);
        rep.rdna2_basis_verified_hits = rep.rdna2_basis_verified_hits.max(res?);
    }

    // 3. Qualify CUDA `compact128` (`sm_75`: strided `16x8` `257 x 1024 x 2048`; `sm_80+`: strided
    //    `16x12` `257 x 1536 x 2048`, `batch = 2`) with `compute_units = 1` (forcing the persistent
    //    CTA loop across `b`, `m_blk`, and `prev_n_blk` reuse + reload transitions), non-null
    //    `cancel_epoch_dev`, and exact 100.0% GPU-vs-CPU `(nonce, tile_row, tile_col)` hit-set
    //    equality across both `n_blk_start = 0..1` and `1..3`.
    if let Some((art_id, compact_mod)) = compact128_mod {
        rep.compact128_artifact_id = Some(art_id.clone());
        let is_turing = matches!(dev.identity().arch, GpuArch::CudaSm(75));
        let cta_n: u32 = if is_turing { 256 } else { 384 };
        let (p_c128, c128_cfg) = if is_turing {
            let p = PearlMiningParams {
                m: 257,
                n: 1_024, // 4 * 256
                k: 2_048,
                rank: 128,
                rows_pattern: 16,
                cols_pattern: 8,
            };
            (p, PearlMiningConfig::with_strided_turing_16x8(p))
        } else {
            let p = PearlMiningParams {
                m: 257,
                n: 1_536, // lcm(256, 384) * 2 = 4 * 384 so `n % 256 == 0` and `n % 384 == 0`.
                k: 2_048,
                rank: 128,
                rows_pattern: 16,
                cols_pattern: 12,
            };
            (p, PearlMiningConfig::with_strided_16x12(p))
        };
        // ~1.17% hit rate (~12/1024 hits for `n_blk 0..1`, ~24/2048 hits for `n_blk 1..3`,
        // well within 64-entry hit ring) across both `16x8` (Turing) and `16x12` (sm_80+).
        let mut loose_target = [0u8; 32];
        loose_target[2] = 0x00;
        loose_target[3] = if is_turing { 0xC0 } else { 0x80 };
        let test_nonces = [7u64, 8u64];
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
                use_base_fill_63: false,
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
        let res = (|| -> Result<usize, SelfTestError> {
            let mut c_state = Compact128JobState::new(
                dev,
                *compact_mod,
                shadow_stream,
                &gpu_job,
                &loose_target,
                test_nonces.len() as u32,
            )?;
            // Force a single persistent CTA so it iterates across every `(b, m_blk, n_blk)`
            // work item, exercising both `prev_n_blk` reuse and reload transitions.
            c_state.compute_units = 1;
            let run_res = (|| -> Result<usize, SelfTestError> {
                if !is_mock_dev(dev) {
                    let cancel_epoch_dev = DeviceBufGuard::alloc(dev, 64, 64)?;
                    dev.memcpy_htod(cancel_epoch_dev.buf, &0u32.to_le_bytes())?;
                    c_state.enqueue_prep(dev, shadow_stream, 0, &gpu_job, 3, &test_nonces)?;
                    dev.stream_wait_event(active_stream, c_state.slots[0].prep_done)?;

                    let mut total_verified = 0usize;
                    for (n_blk_start, n_blk_count) in [(0u32, 1u32), (1u32, 2u32)] {
                        c_state.launch_chunk_ops(
                            dev,
                            active_stream,
                            0,
                            &p_c128,
                            n_blk_start,
                            n_blk_count,
                            test_nonces.len() as u32,
                            3,
                            cancel_epoch_dev.buf.ptr,
                            0,
                        )?;
                        dev.stream_synchronize(active_stream)?;

                        let mut cb = [0u8; 4];
                        dev.memcpy_dtoh(&mut cb, c_state.slots[0].hit_count_buf)?;
                        let raw_cnt = u32::from_le_bytes(cb) as usize;
                        let cnt = raw_cnt.min(PIPELINE_HIT_RING_CAP as usize);
                        let mut gpu_hits = std::collections::BTreeSet::<(u64, u32, u32)>::new();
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
                                let rec: HitRecord =
                                    unsafe { std::ptr::read_unaligned(ch.as_ptr().cast()) };
                                gpu_hits.insert((rec.nonce, rec.tile_row, rec.tile_col));
                                if verified < 8 {
                                    let proof = gpu_job.open_plain_proof(
                                        rec.nonce,
                                        rec.tile_row,
                                        rec.tile_col,
                                    )?;
                                    tominer_pearl::verify_plain_proof(
                                        &active_job,
                                        &proof,
                                        Some(&rec.sample_words),
                                    )?;
                                }
                                verified += 1;
                            }
                        }

                        let col_lo = n_blk_start * cta_n;
                        let col_hi = (n_blk_start + n_blk_count) * cta_n;
                        let (cpu_hits, tiles_checked) = compute_cpu_winning_tiles(
                            &gpu_job,
                            &loose_target,
                            3,
                            &test_nonces,
                            Some((col_lo, col_hi)),
                        )?;

                        info!(
                            pci = %dev.identity().pci_bdf,
                            n_blk_start,
                            n_blk_count,
                            compact128_gpu_hits = raw_cnt,
                            compact128_cpu_hits = cpu_hits.len(),
                            compact128_tiles_checked = tiles_checked,
                            "compact128 persistent-CTA full-grid hit completeness check"
                        );
                        if raw_cnt != cpu_hits.len() || gpu_hits != cpu_hits || cpu_hits.is_empty()
                        {
                            return Err(SelfTestError::DualHitCountMismatch {
                                expected: cpu_hits.len().max(1),
                                actual: raw_cnt,
                            });
                        }
                        total_verified += verified;
                    }
                    Ok(total_verified)
                } else {
                    let mut mock_job_ok = active_job;
                    let mut permissive = [0xFFu8; 32];
                    permissive[0] = 0x00;
                    permissive[1] = 0x00;
                    permissive[2] = 0x3F;
                    mock_job_ok.target_be = permissive;
                    let proof = gpu_job.open_plain_proof(7, 0, 0)?;
                    tominer_pearl::verify_plain_proof(&mock_job_ok, &proof, None)?;
                    Ok(1)
                }
            })();
            let _ = dev.stream_synchronize(active_stream);
            let _ = dev.stream_synchronize(shadow_stream);
            c_state.free_all(dev);
            run_res
        })();
        gpu_job.free_all(dev);
        rep.compact128_verified_hits = res?;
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
    fn resolve_job_dispatch_routes_cuda_rdna2_rdna3_rdna4_and_explicit_fallbacks() {
        let default_job = mock_job(PearlMiningParams::default_arch());

        // 1. RTX 5070 (sm_120, 12 GiB) with compact128 -> Gen16x12 strided compact128!
        let d_nv = resolve_job_dispatch(
            GpuArch::CudaSm(120),
            12 * 1024 * 1024 * 1024,
            None,
            LaneDispatchCaps {
                has_compact128: true,
                ..Default::default()
            },
            &default_job,
        );
        assert_eq!(d_nv.mode, ActiveDispatchMode::CudaCompact128);
        assert!(d_nv.auto_selected);
        assert_eq!(d_nv.config.params.m, 5_121);
        assert_eq!(d_nv.config.params.n, 261_120);
        assert_eq!(d_nv.config.params.k, 32_768);
        assert!(d_nv.config.rows_pattern_spec.is_some());

        // 1b. RTX 2060 SUPER (sm_75, 8 GiB, Tensor Core) with compact128 -> Turing16x8 compact128!
        let d_turing = resolve_job_dispatch(
            GpuArch::CudaSm(75),
            8 * 1024 * 1024 * 1024,
            None,
            LaneDispatchCaps {
                has_compact128: true,
                ..Default::default()
            },
            &default_job,
        );
        assert_eq!(d_turing.mode, ActiveDispatchMode::CudaCompact128);
        assert!(d_turing.auto_selected);
        assert_eq!(d_turing.config.params.m, 5_121);
        assert_eq!(d_turing.config.params.n, 262_144);
        assert_eq!(d_turing.config.params.k, 32_768);
        assert!(d_turing.config.is_strided_turing_16x8());

        // 1c. Non-Tensor Turing (GTX 1660 SUPER, has_compact128 = false) stays DenseMacroTile!
        let d_gtx16 = resolve_job_dispatch(
            GpuArch::CudaSm(75),
            6 * 1024 * 1024 * 1024,
            None,
            LaneDispatchCaps::default(),
            &default_job,
        );
        assert_eq!(d_gtx16.mode, ActiveDispatchMode::DenseMacroTile);

        // 1d. Datacenter Blackwell (sm_100) with compact128 -> Gen16x12 compact128!
        let d_b200 = resolve_job_dispatch(
            GpuArch::CudaSm(100),
            80 * 1024 * 1024 * 1024,
            None,
            LaneDispatchCaps {
                has_compact128: true,
                ..Default::default()
            },
            &default_job,
        );
        assert_eq!(d_b200.mode, ActiveDispatchMode::CudaCompact128);
        assert!(d_b200.config.is_strided_16x12());

        // 2. RX 6700 XT (gfx1031, 12 GiB) -> Rdna2Deep32k (4097x65536x32768) HipRdna2Basis + strided RDNA2 8x16!
        let rdna2_arch = GpuArch::AmdGfx {
            major: 10,
            minor: 3,
            stepping: 1,
        };
        let rdna2_caps = LaneDispatchCaps {
            supports_rdna2_basis: true,
            supports_rdna2_strided_8x16: true,
            ..Default::default()
        };
        let d_r2 = resolve_job_dispatch(
            rdna2_arch,
            12 * 1024 * 1024 * 1024,
            None,
            rdna2_caps,
            &default_job,
        );
        assert_eq!(d_r2.mode, ActiveDispatchMode::HipRdna2Basis);
        assert!(d_r2.auto_selected);
        assert_eq!(d_r2.config.params.n, 65_536);
        assert_eq!(d_r2.config.params.k, 32_768);
        assert!(d_r2.config.is_strided_rdna2_8x16());

        // 3. RX 7600 (gfx1102, 8 GiB) -> Main8192 HipWmmaPacked + strided RDNA3 8x16!
        let rdna3_arch = GpuArch::AmdGfx {
            major: 11,
            minor: 0,
            stepping: 2,
        };
        let rdna3_caps = LaneDispatchCaps {
            supports_rdna3_wmma_packed: true,
            ..Default::default()
        };
        let d_r3 = resolve_job_dispatch(
            rdna3_arch,
            8 * 1024 * 1024 * 1024,
            None,
            rdna3_caps,
            &default_job,
        );
        assert_eq!(d_r3.mode, ActiveDispatchMode::HipWmmaPacked);
        assert!(d_r3.auto_selected);
        assert_eq!(d_r3.config.params.n, 262_144);
        assert_eq!(d_r3.config.params.k, 8_192);
        assert!(d_r3.config.is_strided_rdna3_8x16());

        // 4. RX 9070 / RX 9060 XT (gfx1200, 8 GiB) -> Main8192 HipWmmaPacked + strided RDNA4 8x16!
        let rdna4_arch = GpuArch::AmdGfx {
            major: 12,
            minor: 0,
            stepping: 0,
        };
        let rdna4_caps = LaneDispatchCaps {
            supports_rdna4_wmma_packed: true,
            ..Default::default()
        };
        let d_r4 = resolve_job_dispatch(
            rdna4_arch,
            8 * 1024 * 1024 * 1024,
            None,
            rdna4_caps,
            &default_job,
        );
        assert_eq!(d_r4.mode, ActiveDispatchMode::HipWmmaPacked);
        assert!(d_r4.auto_selected);
        assert_eq!(d_r4.config.params.n, 262_144);
        assert_eq!(d_r4.config.params.k, 8_192);
        assert!(d_r4.config.is_strided_rdna4_8x16());

        // 5. Explicit pool contiguous params:
        //    - RDNA2 explicit 8x16 uses legacy contiguous HipRdna2Basis (no strided specs -> base_fill=0).
        let explicit_8x16 = mock_job(PearlMiningParams {
            m: 4_097,
            n: 65_536,
            k: 8_192,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        });
        let d_r2_exp = resolve_job_dispatch(
            rdna2_arch,
            12 * 1024 * 1024 * 1024,
            None,
            rdna2_caps,
            &explicit_8x16,
        );
        assert_eq!(d_r2_exp.mode, ActiveDispatchMode::HipRdna2Basis);
        assert!(!d_r2_exp.auto_selected);
        assert_eq!(d_r2_exp.config.rows_pattern_spec, None);
        assert_eq!(d_r2_exp.config.cols_pattern_spec, None);

        //    - RDNA3/4 explicit 16x16 falls back cleanly to DenseMacroTile contiguous.
        let explicit_16x16 = mock_job(PearlMiningParams {
            m: 4_097,
            n: 65_536,
            k: 8_192,
            rank: 128,
            rows_pattern: 16,
            cols_pattern: 16,
        });
        for (arch, caps) in [(rdna3_arch, rdna3_caps), (rdna4_arch, rdna4_caps)] {
            let d_exp = resolve_job_dispatch(
                arch,
                16 * 1024 * 1024 * 1024,
                None,
                caps,
                &explicit_16x16,
            );
            assert_eq!(d_exp.mode, ActiveDispatchMode::DenseMacroTile);
            assert!(!d_exp.auto_selected);
            assert_eq!(d_exp.config.rows_pattern_spec, None);
            assert_eq!(d_exp.config.cols_pattern_spec, None);
        }

        //    - RDNA3/4 explicit 8x16 upgrades to HipWmmaPacked strided 8x16 when aligned & in budget.
        let d_r3_exp8x16 = resolve_job_dispatch(
            rdna3_arch,
            8 * 1024 * 1024 * 1024,
            None,
            rdna3_caps,
            &explicit_8x16,
        );
        assert_eq!(d_r3_exp8x16.mode, ActiveDispatchMode::HipWmmaPacked);
        assert!(d_r3_exp8x16.config.is_strided_rdna3_8x16());

        let d_r4_exp8x16 = resolve_job_dispatch(
            rdna4_arch,
            8 * 1024 * 1024 * 1024,
            None,
            rdna4_caps,
            &explicit_8x16,
        );
        assert_eq!(d_r4_exp8x16.mode, ActiveDispatchMode::HipWmmaPacked);
        assert!(d_r4_exp8x16.config.is_strided_rdna4_8x16());
    }

    /// Permanent live RX 6700 XT (`gfx103x`) GPU-vs-CPU bit-exact parity gate for the strided
    /// `8x16` + `base_fill = 63` RDNA2 pipeline (`M=257 (search_m=256), N=512, K=2048`).
    ///
    /// Verifies ALL `1024/1024` tiles across 2 row chunks (`row_start=0` and `row_start=128`) and
    /// 2 N-tiles (`N=512`) against `pow_ref` CPU `verify_candidate` + `verify_plain_proof` with
    /// 0 mismatches and 0 dropped hits, plus end-to-end `GpuExecutionPipeline` auto-dispatch +
    /// HIP Graph capture/replay.
    #[test]
    fn live_rx6700xt_strided_8x16_base_fill_63_full_1024_tile_parity() {
        use std::collections::BTreeSet;
        use std::path::PathBuf;

        use tominer_hal::hip::HipBackend;
        use tominer_hal::{ComputeBackend, StreamPriority, VerifiedBundle};

        let backend = match HipBackend::load() {
            Ok(b) => b,
            Err(HalError::DriverMissing(_)) | Err(HalError::PermissionDenied(_)) => return,
            Err(e) => panic!("unexpected HipBackend::load error: {e}"),
        };
        let devs = backend.enumerate_devices().expect("enumerate_devices");
        let Some(gpu) = devs.iter().find(|d| {
            matches!(
                d.arch,
                GpuArch::AmdGfx {
                    major: 10,
                    minor: 3,
                    ..
                }
            )
        }) else {
            return;
        };

        let bundle_path = std::env::var("TOMINER_BUNDLE_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../target/prlkb/tominer-hip.prlkb")
            });
        if !bundle_path.is_file() {
            return;
        }
        let bundle = VerifiedBundle::from_file(&bundle_path)
            .unwrap_or_else(|e| panic!("failed to load {}: {e}", bundle_path.display()));
        let dev = backend.open_device(gpu).expect("open_device");
        let active_stream = dev.create_stream(StreamPriority::High).expect("hi stream");
        let shadow_stream = dev.create_stream(StreamPriority::Low).expect("lo stream");
        let clock = dev.probe_loaded_clocks(active_stream).unwrap_or_default();
        let lane = dev.load_lane(&bundle, clock, None).expect("load_lane");
        assert!(
            lane.supports_rdna2_strided_8x16(),
            "rebuilt tominer-hip.prlkb must export RDNA2 strided 8x16 symbols"
        );

        let p = PearlMiningParams {
            m: 257,
            n: 512,
            k: 2_048,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        let cfg = PearlMiningConfig::with_strided_rdna2_8x16(p);
        let mut header_76b = [0u8; 76];
        header_76b[..4].copy_from_slice(&0x2000_0007u32.to_le_bytes());
        for (i, b) in header_76b[4..].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }

        // Maximum non-overflowing 256-bit BE target for scale `8 * 16 * 2048 = 2^18`:
        // `0x0000_3FFF_FFFF... * 2^18 = 0xFFFF_FFFF..._FC0000 < 2^256`, emitting all 1024/1024 tiles!
        let mut permissive_target = [0xFFu8; 32];
        permissive_target[0] = 0x00;
        permissive_target[1] = 0x00;
        permissive_target[2] = 0x3F;

        let gpu_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            lane.jobprep_module(),
            shadow_stream,
            &header_76b,
            p,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: true,
                rows_pattern_spec: cfg.rows_pattern_spec.clone(),
                cols_pattern_spec: cfg.cols_pattern_spec.clone(),
                compact128: false,
                basis_only: true,
                use_base_fill_63: true,
            },
        )
        .expect("prepare_gpu_job_with_options(strided RDNA2 base_fill=63)");
        assert_eq!(gpu_job.base_fill, 63);

        let active_job = ActiveJob {
            job_generation: 42,
            job_id: "live-rdna2-strided-1024".into(),
            header_76b,
            target_be: permissive_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(200_000),
            diff: Some(1.0),
            params: p,
        };

        let mut basis_state = Rdna2BasisJobState::new_with_caps(
            dev.as_ref(),
            lane.as_ref(),
            shadow_stream,
            &gpu_job,
            &permissive_target,
            true,
            1,
            1024,
        )
        .expect("Rdna2BasisJobState::new_with_caps(strided)");

        let nonce = 0x0000_0000_1234_5678u64;
        basis_state
            .enqueue_prep(dev.as_ref(), shadow_stream, 0, &gpu_job, 3, &[nonce])
            .expect("enqueue_prep");
        dev.stream_wait_event(active_stream, basis_state.slots[0].prep_done)
            .expect("stream_wait_event");

        // Launch 2 chunks of 128 rows (`row_start = 0` and `row_start = 128`) -> 512 + 512 = 1024 tiles.
        let mut all_hits: Vec<HitRecord> = Vec::with_capacity(1024);
        for row_start in [0u32, 128u32] {
            basis_state
                .launch_chunk_ops(
                    dev.as_ref(),
                    active_stream,
                    0,
                    &p,
                    row_start,
                    128,
                    1,
                    active_job.job_generation,
                    0,
                    0,
                )
                .expect("launch_chunk_ops");
            dev.stream_synchronize(active_stream)
                .expect("stream_synchronize");

            let mut cb = [0u8; 4];
            dev.memcpy_dtoh(&mut cb, basis_state.slots[0].hit_count_buf)
                .expect("memcpy hit_count");
            let raw_cnt = u32::from_le_bytes(cb);
            assert_eq!(
                raw_cnt, 512,
                "row_start={row_start}: expected all 512 tiles emitted with 0 dropped hits"
            );
            let rec_sz = std::mem::size_of::<HitRecord>();
            let bytes = (raw_cnt as usize) * rec_sz;
            dev.memcpy_dtoh(
                &mut basis_state.slots[0].hit_staging[..bytes],
                basis_state.slots[0].hit_ring_buf,
            )
            .expect("memcpy hit_ring");
            for chunk in basis_state.slots[0].hit_staging[..bytes].chunks_exact(rec_sz) {
                // SAFETY: `HitRecord` is `#[repr(C)]` POD of 96 bytes.
                let rec: HitRecord = unsafe { std::ptr::read_unaligned(chunk.as_ptr().cast()) };
                assert_eq!(rec.nonce, nonce, "kernel must stamp exact nonce from nonces_dev");
                assert_eq!(rec.job_gen, active_job.job_generation);
                all_hits.push(rec);
            }
        }
        assert_eq!(all_hits.len(), 1024, "must collect all 1024/1024 tiles");

        // Verify exact coordinate set matches canonical `PeriodicPattern::valid_offsets_in`.
        let expected_coords: BTreeSet<(u32, u32)> = gpu_job
            .config
            .rows_pattern
            .valid_offsets_in(p.search_m())
            .into_iter()
            .flat_map(|r| {
                gpu_job
                    .config
                    .cols_pattern
                    .valid_offsets_in(p.n)
                    .into_iter()
                    .map(move |c| (r, c))
            })
            .collect();
        assert_eq!(expected_coords.len(), 1024);
        let actual_coords: BTreeSet<(u32, u32)> =
            all_hits.iter().map(|h| (h.tile_row, h.tile_col)).collect();
        assert_eq!(actual_coords, expected_coords, "emitted tile coordinate set mismatch");

        // Verify EVERY SINGLE ONE of the 1024 tiles via `build_dense_const_plain_proof_with_config(..., 63)`
        // + `verify_candidate` + `verify_plain_proof` in parallel on CPU `pow_ref`.
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8);
        let chunk_len = all_hits.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for slice in all_hits.chunks(chunk_len) {
                let gj = &gpu_job;
                let aj = &active_job;
                s.spawn(move || {
                    for rec in slice {
                        let proof = gj
                            .open_plain_proof(rec.nonce, rec.tile_row, rec.tile_col)
                            .unwrap_or_else(|e| {
                                panic!(
                                    "open_plain_proof failed for ({}, {}): {e}",
                                    rec.tile_row, rec.tile_col
                                )
                            });
                        let digest = tominer_pearl::verify_candidate(
                            aj,
                            &proof,
                            Some(&rec.sample_words),
                        )
                        .unwrap_or_else(|e| {
                            panic!(
                                "CPU pow_ref verify_candidate mismatch at ({}, {}): {e}",
                                rec.tile_row, rec.tile_col
                            )
                        });
                        assert_eq!(
                            digest, rec.ticket_digest,
                            "BLAKE3 ticket digest mismatch at ({}, {})",
                            rec.tile_row, rec.tile_col
                        );
                        let digest2 = tominer_pearl::verify_plain_proof(
                            aj,
                            &proof,
                            Some(&rec.sample_words),
                        )
                        .expect("verify_plain_proof must match");
                        assert_eq!(digest2, rec.ticket_digest);
                    }
                });
            }
        });

        basis_state.free_all(dev.as_ref());
        gpu_job.free_all(dev.as_ref());

        // Also exercise full `GpuExecutionPipeline::bind_job` + `step_ping_pong` (auto-geometry +
        // HIP Graph capture/replay) on live RX 6700 XT and verify any emitted hit passes `verify_candidate`.
        let mut pipe = GpuExecutionPipeline::new(dev.as_ref(), None, None, true)
            .expect("GpuExecutionPipeline::new");
        let mut auto_target = [0u8; 32];
        // Loose enough to guarantee >= 1 hit inside a single `1024`-row chunk on `Main8192`
        // (`scale = 8*16*8192 = 2^20`, `target = 2^230` -> `bound = 2^250` -> ~1/64 hit rate).
        auto_target[3] = 0x40;
        let auto_job = ActiveJob {
            job_generation: 99,
            job_id: "live-pipe-rdna2-strided".into(),
            header_76b,
            target_be: auto_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(200_001),
            diff: Some(1.0),
            params: PearlMiningParams::default_arch(),
        };
        assert!(pipe
            .bind_job(
                dev.as_ref(),
                lane.as_ref(),
                active_stream,
                shadow_stream,
                auto_job
            )
            .expect("bind_job"));
        assert_eq!(pipe.active_mode, Some(ActiveDispatchMode::HipRdna2Basis));
        assert_eq!(pipe.active_gpu_job().unwrap().base_fill, 63);

        let cancel = AtomicU32::new(0);
        let mut next_nonce = 100u64;
        // Run 4 steps so steps 0..1 warm up and steps 2..3 exercise depth-2 pre-launch + async
        // `shadow_stream` D2H hit readback on live `Rdna2Deep32k` (`4097x65536x32768`, `base_fill=63`).
        assert_eq!(pipe.active_gpu_job().unwrap().params.n, 65_536);
        assert_eq!(pipe.active_gpu_job().unwrap().params.k, 32_768);
        assert!(pipe.graphs.is_none(), "HipRdna2Basis skips HIP Graph pool to save VRAM and capture stalls");
        let mut verified_pipe_hits = 0usize;
        for _ in 0..4 {
            let out = pipe
                .step_ping_pong(
                    dev.as_ref(),
                    active_stream,
                    shadow_stream,
                    &cancel,
                    0,
                    |n| {
                        let v: Vec<u64> = (next_nonce..next_nonce + n as u64).collect();
                        next_nonce += n as u64;
                        v
                    },
                )
                .expect("step_ping_pong");
            assert!(!out.cancelled);
            let gj = pipe.active_gpu_job().unwrap();
            let aj = pipe.active_job().unwrap();
            for h in &out.hits {
                let proof = gj
                    .open_plain_proof(h.nonce, h.tile_row, h.tile_col)
                    .expect("pipe open_plain_proof");
                let d = tominer_pearl::verify_candidate(aj, &proof, Some(&h.sample_words))
                    .expect("pipe verify_candidate");
                assert_eq!(d, h.ticket_digest);
                verified_pipe_hits += 1;
            }
        }
        assert!(
            verified_pipe_hits >= 1,
            "expected at least 1 verified hit from GpuExecutionPipeline on Main8192"
        );

        pipe.teardown(dev.as_ref(), active_stream, shadow_stream);
        dev.destroy_stream(shadow_stream).unwrap();
        dev.destroy_stream(active_stream).unwrap();
    }

    #[test]
    fn live_hip_fused_gen_pack_b_rdna3_and_rdna4_bit_exact_parity() {
        use tominer_hal::hip::{
            launch_hip_gen_pack_b_rdna3_k16, launch_hip_gen_pack_b_rdna4_k64,
            launch_hip_pack_b_rdna3_k16, launch_hip_pack_b_rdna4_k64, HipBackend,
        };
        use tominer_hal::{ComputeBackend, StreamPriority, VerifiedBundle};

        let bundle_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/prlkb/tominer-hip.prlkb");
        if !bundle_path.is_file() {
            eprintln!("skipping fused gen_pack_b parity test (bundle absent)");
            return;
        }
        let Ok(backend) = HipBackend::load() else {
            eprintln!("skipping fused gen_pack_b parity test (HIP unavailable)");
            return;
        };
        let Ok(devs) = backend.enumerate_devices() else {
            return;
        };
        if devs.is_empty() {
            return;
        }
        let bundle = VerifiedBundle::from_file(&bundle_path).expect("verify hip bundle");
        let dev = backend.open_device(&devs[0]).expect("open HIP device 0");
        let stream = dev.create_stream(StreamPriority::Low).expect("stream");
        let clock = dev.probe_loaded_clocks(stream).unwrap_or_default();
        let lane = dev.load_lane(&bundle, clock, None).expect("load HIP lane");

        let p = PearlMiningParams {
            m: 129,
            n: 256,
            k: 2_048,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        let header = [0x5Au8; 76];
        let dense_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            lane.jobprep_module(),
            stream,
            &header,
            p,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                ..Default::default()
            },
        )
        .expect("prepare dense reference job");

        let n_bytes = (p.n as usize) * (p.k as usize);
        let b_seed_buf = dev.alloc_device(32, 64).unwrap();
        let pairs_b_buf = dev.alloc_device((p.k as usize) * 2, 64).unwrap();
        let ref_buf = dev.alloc_device(n_bytes, 256).unwrap();
        let fused_buf = dev.alloc_device(n_bytes, 256).unwrap();

        dev.memcpy_htod_async(b_seed_buf, &dense_job.b_noise_seed, stream)
            .unwrap();
        launch_hip_gen_pairs(
            dev.as_ref(),
            lane.jobprep_module(),
            stream,
            b_seed_buf,
            true,
            p.k,
            p.rank,
            pairs_b_buf,
        )
        .unwrap();

        // 1. RDNA3 K=16 panel layout parity
        launch_hip_pack_b_rdna3_k16(
            dev.as_ref(),
            lane.jobprep_module(),
            stream,
            dense_job.noise_b_t_buf,
            p.n,
            p.k,
            ref_buf,
        )
        .unwrap();
        launch_hip_gen_pack_b_rdna3_k16(
            dev.as_ref(),
            lane.jobprep_module(),
            stream,
            b_seed_buf,
            pairs_b_buf,
            p.n,
            p.k,
            p.rank,
            fused_buf,
        )
        .unwrap();
        dev.stream_synchronize(stream).unwrap();
        let mut ref_host = vec![0u8; n_bytes];
        let mut fused_host = vec![0u8; n_bytes];
        dev.memcpy_dtoh(&mut ref_host, ref_buf).unwrap();
        dev.memcpy_dtoh(&mut fused_host, fused_buf).unwrap();
        assert_eq!(
            ref_host, fused_host,
            "prl_hip_gen_pack_b_rdna3_k16 must match expand_noise + pack_b_rdna3_k16 bit-for-bit"
        );

        // 2. RDNA4 K=64 quad-step panel layout parity
        launch_hip_pack_b_rdna4_k64(
            dev.as_ref(),
            lane.jobprep_module(),
            stream,
            dense_job.noise_b_t_buf,
            p.n,
            p.k,
            ref_buf,
        )
        .unwrap();
        launch_hip_gen_pack_b_rdna4_k64(
            dev.as_ref(),
            lane.jobprep_module(),
            stream,
            b_seed_buf,
            pairs_b_buf,
            p.n,
            p.k,
            p.rank,
            fused_buf,
        )
        .unwrap();
        dev.stream_synchronize(stream).unwrap();
        dev.memcpy_dtoh(&mut ref_host, ref_buf).unwrap();
        dev.memcpy_dtoh(&mut fused_host, fused_buf).unwrap();
        assert_eq!(
            ref_host, fused_host,
            "prl_hip_gen_pack_b_rdna4_k64 must match expand_noise + pack_b_rdna4_k64 bit-for-bit"
        );

        let _ = dev.free_device(fused_buf);
        let _ = dev.free_device(ref_buf);
        let _ = dev.free_device(pairs_b_buf);
        let _ = dev.free_device(b_seed_buf);
        dense_job.free_all(dev.as_ref());
        dev.destroy_stream(stream).unwrap();
    }

    #[test]
    fn compute_compact128_max_batch_accounts_for_schedule_joint_bytes() {
        let p = PearlMiningParams {
            m: 16_385,
            n: 261_120,
            k: 8_192,
            rank: 128,
            rows_pattern: 16,
            cols_pattern: 12,
        };
        let layout1 = Compact128BufferLayout::compute(&p, 1).expect("layout1");
        let layout2 = Compact128BufferLayout::compute(&p, 2).expect("layout2");
        assert!(
            layout1.schedule_joint_bytes > 0,
            "schedule_joint_bytes should be non-zero for compact128"
        );
        let two_slot_batch2 = 2u64
            * (layout2.u_a_bytes as u64
                + layout2.pairs_a_bytes as u64
                + layout2.schedule_joint_bytes as u64);
        // With budget just below `4 * two_slot_batch2` (cap = budget / 4), batch=2 must NOT fit.
        let tight_budget = two_slot_batch2.saturating_mul(4).saturating_sub(4);
        assert_eq!(compute_compact128_max_batch(&p, tight_budget), 1);
        // With budget == `4 * two_slot_batch2`, batch=2 fits cleanly.
        assert!(compute_compact128_max_batch(&p, two_slot_batch2 * 4) >= 2);
    }

    #[test]
    fn resolve_job_dispatch_routes_sm80_and_sm90_to_compact128_with_dense_fallback() {
        let default_job = mock_job(PearlMiningParams::default_arch());

        for (sm, vram_gib) in [(80u16, 40u64), (90u16, 80u64)] {
            let d = resolve_job_dispatch(
                GpuArch::CudaSm(sm),
                vram_gib * 1024 * 1024 * 1024,
                None,
                LaneDispatchCaps {
                    has_compact128: true,
                    ..Default::default()
                },
                &default_job,
            );
            assert_eq!(
                d.mode,
                ActiveDispatchMode::CudaCompact128,
                "sm_{sm} with compact128 must dispatch CudaCompact128"
            );
            assert!(d.auto_selected);
            assert_eq!(d.config.params.m, 5_121);
            assert_eq!(d.config.params.n, 261_120);
            assert_eq!(d.config.params.k, 32_768);
            assert!(d.config.rows_pattern_spec.is_some());
            assert!(d.config.cols_pattern_spec.is_some());
        }

        // Without compact128 module, sm_80/sm_90 fall back cleanly to DenseMacroTile.
        let d_a100_fb = resolve_job_dispatch(
            GpuArch::CudaSm(80),
            40 * 1024 * 1024 * 1024,
            None,
            LaneDispatchCaps::default(),
            &default_job,
        );
        assert_eq!(d_a100_fb.mode, ActiveDispatchMode::DenseMacroTile);

        let d_h100_fb = resolve_job_dispatch(
            GpuArch::CudaSm(90),
            80 * 1024 * 1024 * 1024,
            None,
            LaneDispatchCaps::default(),
            &default_job,
        );
        assert_eq!(d_h100_fb.mode, ActiveDispatchMode::DenseMacroTile);
        assert_eq!(d_h100_fb.config.params.rows_pattern, 2);
        assert_eq!(d_h100_fb.config.params.cols_pattern, 64);
    }

    #[test]
    fn compact128_and_rdna2_basis_rebind_in_place_without_vram_churn() {
        use tominer_hal::{
            build_bundle, BundleBuildInput, BundleFormat, BundleRole, ComputeBackend, GpuIdentity,
            MemoryClockSnapshot, MockBackend, PciBdf, Vendor, VerifiedBundle, ELF_MACHINE_AMDGPU,
            HOST_OS_ABI_PORTABLE,
        };

        // --- 1. NVIDIA sm_80 (A100) Compact128 in-place rebind across same-geometry jobs ---
        let mut ptx = b".version 8.0\n.target sm_80\n.address_size 64\n".to_vec();
        ptx.push(0);
        let nv_raw = build_bundle(
            "test-nv-c128-rebind",
            HOST_OS_ABI_PORTABLE,
            0b01,
            &[
                BundleBuildInput {
                    artifact_id: "nvidia-sm80-gemm-stock-v1".into(),
                    vendor: Vendor::Nvidia,
                    arch: "sm_80".into(),
                    role: BundleRole::NoisyGemm,
                    profile: "stock".into(),
                    format: BundleFormat::PtxText,
                    min_driver: "550.00".into(),
                    symbols: vec!["prl_gemm_ptx_tile".into()],
                    payload: ptx.clone(),
                },
                BundleBuildInput {
                    artifact_id: "cuda-ptx-compute80-compact128-v1".into(),
                    vendor: Vendor::Nvidia,
                    arch: "compute_80".into(),
                    role: BundleRole::NoisyGemm,
                    profile: "compact128".into(),
                    format: BundleFormat::PtxText,
                    min_driver: "550.00".into(),
                    symbols: vec!["prl_compact_gemm_jackpot".into()],
                    payload: ptx,
                },
            ],
        )
        .expect("build mock CUDA bundle");
        let nv_bundle = VerifiedBundle::from_bytes(&nv_raw).expect("verify mock CUDA bundle");
        let a100_id = GpuIdentity {
            vendor: Vendor::Nvidia,
            backend_ordinal: 0,
            pci_bdf: PciBdf::new(0, 0x01, 0x00, 0),
            uuid: "GPU-mock-a100".into(),
            name: "Mock NVIDIA A100-SXM4-40GB".into(),
            arch: GpuArch::CudaSm(80),
            arch_tag: "sm_80".into(),
            compute_units: 108,
            total_vram_bytes: 16 * 1024 * 1024 * 1024,
            l2_cache_bytes: 40 * 1024 * 1024,
            max_l2_persist_bytes: 30 * 1024 * 1024,
            pci_vendor_device: (0x10DE, 0x20B0),
        };
        let nv_backend = MockBackend::new(Vendor::Nvidia, (570, 0), vec![a100_id.clone()]);
        let nv_dev = nv_backend.open_device(&a100_id).expect("open mock A100");
        let nv_act = nv_dev.create_stream(StreamPriority::High).unwrap();
        let nv_shd = nv_dev.create_stream(StreamPriority::Low).unwrap();
        let nv_lane = nv_dev
            .load_lane(&nv_bundle, MemoryClockSnapshot::default(), None)
            .expect("load A100 lane");
        let c128_mod = nv_dev
            .load_compact128_module(&nv_bundle)
            .expect("load compact128")
            .expect("A100 must resolve compute80 compact128");
        let mut nv_pipe =
            GpuExecutionPipeline::new(nv_dev.as_ref(), Some(c128_mod), None, false).unwrap();

        let (nv_free_0, _) = nv_dev.free_and_total_vram().unwrap();
        let mut job1 = mock_job(PearlMiningParams::default_arch());
        job1.job_generation = 10;
        job1.header_76b = [0x11; 76];
        assert!(nv_pipe
            .bind_job(nv_dev.as_ref(), nv_lane.as_ref(), nv_act, nv_shd, job1)
            .expect("bind job1"));
        assert_eq!(nv_pipe.active_mode, Some(ActiveDispatchMode::CudaCompact128));
        assert_eq!(nv_pipe.active_gpu_job().unwrap().noise_b_t_buf.ptr, 0);
        assert_eq!(nv_pipe.active_gpu_job().unwrap().noise_a_buf.ptr, 0);

        // Simulate adaptive tuner converging before the next block arrives.
        let _ = nv_pipe.tuner.as_mut().unwrap().observe_step_ms(40.0);
        let tuned_chunks_before = nv_pipe.tuner.as_ref().unwrap().chunk_steps();

        let (nv_ptrs_1, nv_free_1, nv_bseed_1) = {
            let Some(BackendJobState::Compact128(c)) = nv_pipe.backend_state.as_ref() else {
                panic!("expected Compact128 backend state");
            };
            let ptrs = (
                c.u_b_buf.ptr,
                c.pairs_b_buf.ptr,
                c.schedule_b_buf.ptr,
                c.slots[0].u_a_buf.ptr,
                c.slots[1].u_a_buf.ptr,
            );
            (
                ptrs,
                nv_dev.free_and_total_vram().unwrap().0,
                nv_pipe.active_gpu_job().unwrap().b_noise_seed,
            )
        };
        // Persistent app VRAM for Gen16x12 compact128 (batch=1) should be ~34 MiB (not ~67 MiB!).
        let nv_used_bytes = nv_free_0 - nv_free_1;
        assert!(
            nv_used_bytes < 40 * 1024 * 1024,
            "expected < 40 MiB persistent compact128 VRAM, got {} MiB",
            nv_used_bytes / (1024 * 1024)
        );

        let mut job2 = mock_job(PearlMiningParams::default_arch());
        job2.job_generation = 11;
        job2.job_id = "j2".into();
        job2.header_76b = [0x22; 76];
        assert!(nv_pipe
            .bind_job(nv_dev.as_ref(), nv_lane.as_ref(), nv_act, nv_shd, job2)
            .expect("in-place rebind job2"));

        let (nv_ptrs_2, nv_free_2, nv_bseed_2) = {
            let Some(BackendJobState::Compact128(c)) = nv_pipe.backend_state.as_ref() else {
                panic!("expected Compact128 backend state after in-place rebind");
            };
            let ptrs = (
                c.u_b_buf.ptr,
                c.pairs_b_buf.ptr,
                c.schedule_b_buf.ptr,
                c.slots[0].u_a_buf.ptr,
                c.slots[1].u_a_buf.ptr,
            );
            (
                ptrs,
                nv_dev.free_and_total_vram().unwrap().0,
                nv_pipe.active_gpu_job().unwrap().b_noise_seed,
            )
        };
        assert_eq!(nv_ptrs_1, nv_ptrs_2, "Compact128 must reuse all VRAM buffers in-place");
        assert_eq!(nv_free_1, nv_free_2, "in-place Compact128 rebind must not leak or realloc VRAM");
        assert_ne!(nv_bseed_1, nv_bseed_2, "in-place rebind must refresh job commitment seed");
        assert_eq!(nv_pipe.active_frame().unwrap().job_generation, 11);
        assert_eq!(
            nv_pipe.tuner.as_ref().unwrap().chunk_steps(),
            tuned_chunks_before,
            "in-place rebind must preserve converged tuner state"
        );
        nv_pipe.teardown(nv_dev.as_ref(), nv_act, nv_shd);
        assert_eq!(nv_dev.free_and_total_vram().unwrap().0, nv_free_0);
        nv_dev.destroy_stream(nv_shd).unwrap();
        nv_dev.destroy_stream(nv_act).unwrap();

        // --- 2. AMD RDNA2 (gfx1031) Rdna2Basis in-place rebind (strided 8x16 + contiguous + geom change) ---
        let mut elf = vec![0u8; 80];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[6] = 1;
        elf[18..20].copy_from_slice(&ELF_MACHINE_AMDGPU.to_le_bytes());
        let amd_raw = build_bundle(
            "test-amd-r2-rebind",
            HOST_OS_ABI_PORTABLE,
            0b10,
            &[BundleBuildInput {
                artifact_id: "amd-gfx1031-gemm-dot4-v1".into(),
                vendor: Vendor::Amd,
                arch: "gfx1031".into(),
                role: BundleRole::NoisyGemm,
                profile: "standard".into(),
                format: BundleFormat::HsacoElf,
                min_driver: "6.2".into(),
                symbols: vec!["prl_gemm_rdna2_dot4_slice".into()],
                payload: elf,
            }],
        )
        .expect("build mock HIP bundle");
        let amd_bundle = VerifiedBundle::from_bytes(&amd_raw).expect("verify mock HIP bundle");
        let amd_backend = MockBackend::single_rx6700xt();
        let amd_id = amd_backend.enumerate_devices().unwrap().remove(0);
        let amd_dev = amd_backend.open_device(&amd_id).unwrap();
        let amd_act = amd_dev.create_stream(StreamPriority::High).unwrap();
        let amd_shd = amd_dev.create_stream(StreamPriority::Low).unwrap();
        let amd_lane = amd_dev
            .load_lane(&amd_bundle, MemoryClockSnapshot::default(), None)
            .expect("load RDNA2 lane");
        let mut amd_pipe =
            GpuExecutionPipeline::new(amd_dev.as_ref(), None, None, false).unwrap();

        let (amd_free_0, _) = amd_dev.free_and_total_vram().unwrap();
        let mut r2_job1 = mock_job(PearlMiningParams::default_arch());
        r2_job1.job_generation = 20;
        r2_job1.header_76b = [0x44; 76];
        assert!(amd_pipe
            .bind_job(amd_dev.as_ref(), amd_lane.as_ref(), amd_act, amd_shd, r2_job1)
            .expect("bind RDNA2 strided job1"));
        assert_eq!(amd_pipe.active_mode, Some(ActiveDispatchMode::HipRdna2Basis));
        assert_eq!(amd_pipe.active_gpu_job().unwrap().base_fill, 63);
        assert_eq!(amd_pipe.active_gpu_job().unwrap().noise_b_t_buf.ptr, 0);

        let (r2_ptrs_1, amd_free_1, r2_bseed_1) = {
            let Some(BackendJobState::Rdna2Basis(b)) = amd_pipe.backend_state.as_ref() else {
                panic!("expected Rdna2Basis state");
            };
            assert_eq!(b.variant, HipBasisVariant::Rdna2Strided);
            (
                (
                    b.basis_b_buf.ptr,
                    b.pairs_b_buf.ptr,
                    b.cancel_epoch_dev.ptr,
                    b.slots[0].basis_a_buf.ptr,
                    b.slots[1].basis_a_buf.ptr,
                ),
                amd_dev.free_and_total_vram().unwrap().0,
                amd_pipe.active_gpu_job().unwrap().b_noise_seed,
            )
        };
        // Persistent app VRAM for Rdna2Deep32k (4097x65536x32768) RDNA2 strided basis should be ~9.5 MiB (not ~66 MiB!).
        assert_eq!(amd_pipe.active_gpu_job().unwrap().params.n, 65_536);
        assert_eq!(amd_pipe.active_gpu_job().unwrap().params.k, 32_768);
        let amd_used_bytes = amd_free_0 - amd_free_1;
        assert!(
            amd_used_bytes < 14 * 1024 * 1024,
            "expected < 14 MiB persistent RDNA2 basis VRAM, got {} MiB",
            amd_used_bytes / (1024 * 1024)
        );

        let mut r2_job2 = mock_job(PearlMiningParams::default_arch());
        r2_job2.job_generation = 21;
        r2_job2.job_id = "r2-j2".into();
        r2_job2.header_76b = [0x55; 76];
        assert!(amd_pipe
            .bind_job(amd_dev.as_ref(), amd_lane.as_ref(), amd_act, amd_shd, r2_job2)
            .expect("in-place rebind RDNA2 strided job2"));
        let (r2_ptrs_2, amd_free_2, r2_bseed_2) = {
            let Some(BackendJobState::Rdna2Basis(b)) = amd_pipe.backend_state.as_ref() else {
                panic!("expected Rdna2Basis state after in-place rebind");
            };
            (
                (
                    b.basis_b_buf.ptr,
                    b.pairs_b_buf.ptr,
                    b.cancel_epoch_dev.ptr,
                    b.slots[0].basis_a_buf.ptr,
                    b.slots[1].basis_a_buf.ptr,
                ),
                amd_dev.free_and_total_vram().unwrap().0,
                amd_pipe.active_gpu_job().unwrap().b_noise_seed,
            )
        };
        assert_eq!(r2_ptrs_1, r2_ptrs_2, "Rdna2Basis must reuse all VRAM buffers in-place");
        assert_eq!(amd_free_1, amd_free_2, "in-place Rdna2Basis rebind must not leak VRAM");
        assert_ne!(r2_bseed_1, r2_bseed_2);
        assert_eq!(amd_pipe.active_gpu_job().unwrap().base_fill, 63);
        assert_eq!(amd_pipe.active_frame().unwrap().job_generation, 21);

        // Changing pool geometry to explicit contiguous 8x16 must perform a full rebind (new ptrs, base_fill=0),
        // and a second job with that explicit geometry must then rebind in-place!
        let explicit_p = PearlMiningParams {
            m: 257,
            n: 32_768,
            k: 4_096,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        let mut r2_exp1 = mock_job(explicit_p);
        r2_exp1.job_generation = 22;
        r2_exp1.header_76b = [0x66; 76];
        assert!(amd_pipe
            .bind_job(amd_dev.as_ref(), amd_lane.as_ref(), amd_act, amd_shd, r2_exp1)
            .expect("full rebind to explicit contiguous geometry"));
        assert_eq!(amd_pipe.active_gpu_job().unwrap().base_fill, 0);
        let exp_ptrs_1 = {
            let Some(BackendJobState::Rdna2Basis(b)) = amd_pipe.backend_state.as_ref() else {
                panic!("expected contiguous Rdna2Basis state");
            };
            assert_eq!(b.variant, HipBasisVariant::Rdna2Legacy);
            assert_ne!(b.basis_b_buf.ptr, r2_ptrs_2.0, "geometry change must reallocate");
            (b.basis_b_buf.ptr, b.pairs_b_buf.ptr, b.slots[0].basis_a_buf.ptr)
        };
        let mut r2_exp2 = mock_job(explicit_p);
        r2_exp2.job_generation = 23;
        r2_exp2.header_76b = [0x77; 76];
        assert!(amd_pipe
            .bind_job(amd_dev.as_ref(), amd_lane.as_ref(), amd_act, amd_shd, r2_exp2)
            .expect("in-place rebind on explicit contiguous geometry"));
        let exp_ptrs_2 = {
            let Some(BackendJobState::Rdna2Basis(b)) = amd_pipe.backend_state.as_ref() else {
                panic!("expected contiguous Rdna2Basis state");
            };
            (b.basis_b_buf.ptr, b.pairs_b_buf.ptr, b.slots[0].basis_a_buf.ptr)
        };
        assert_eq!(exp_ptrs_1, exp_ptrs_2);
        assert_eq!(amd_pipe.active_gpu_job().unwrap().base_fill, 0);

        // Dense fallback path releases unused single-slot A scratch from PreparedGpuJob.
        let dense_p = PearlMiningParams {
            m: 129,
            n: 256,
            k: 2_048,
            rank: 128,
            rows_pattern: 2,
            cols_pattern: 64,
        };
        let mut dense_job = mock_job(dense_p);
        dense_job.job_generation = 24;
        assert!(amd_pipe
            .bind_job(amd_dev.as_ref(), amd_lane.as_ref(), amd_act, amd_shd, dense_job)
            .expect("bind DenseMacroTile job"));
        assert_eq!(amd_pipe.active_mode, Some(ActiveDispatchMode::DenseMacroTile));
        assert_eq!(amd_pipe.active_gpu_job().unwrap().noise_a_buf.ptr, 0);
        assert_ne!(amd_pipe.active_gpu_job().unwrap().noise_b_t_buf.ptr, 0);

        amd_pipe.teardown(amd_dev.as_ref(), amd_act, amd_shd);
        assert_eq!(amd_dev.free_and_total_vram().unwrap().0, amd_free_0);
        amd_dev.destroy_stream(amd_shd).unwrap();
        amd_dev.destroy_stream(amd_act).unwrap();
    }

    #[test]
    fn depth2_prelaunch_and_cancel_drain_on_mock_pipeline() {
        use tominer_hal::{
            build_bundle, BundleBuildInput, BundleFormat, BundleRole, ComputeBackend,
            MemoryClockSnapshot, MockBackend, StreamPriority, Vendor, VerifiedBundle,
            ELF_MACHINE_AMDGPU, HOST_OS_ABI_PORTABLE,
        };

        let mut elf = vec![0u8; 80];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[6] = 1;
        elf[18..20].copy_from_slice(&ELF_MACHINE_AMDGPU.to_le_bytes());
        let raw = build_bundle(
            "test-depth2-mock",
            HOST_OS_ABI_PORTABLE,
            0b10,
            &[BundleBuildInput {
                artifact_id: "amd-gfx1031-gemm-dot4-v1".into(),
                vendor: Vendor::Amd,
                arch: "gfx1031".into(),
                role: BundleRole::NoisyGemm,
                profile: "standard".into(),
                format: BundleFormat::HsacoElf,
                min_driver: "6.2".into(),
                symbols: vec!["prl_gemm_rdna2_dot4_slice".into()],
                payload: elf,
            }],
        )
        .expect("build mock bundle");
        let bundle = VerifiedBundle::from_bytes(&raw).expect("verify mock bundle");
        let backend = MockBackend::single_rx6700xt();
        let id = backend.enumerate_devices().unwrap().remove(0);
        let dev = backend.open_device(&id).unwrap();
        let active_stream = dev.create_stream(StreamPriority::High).unwrap();
        let shadow_stream = dev.create_stream(StreamPriority::Low).unwrap();
        let lane = dev
            .load_lane(&bundle, MemoryClockSnapshot::default(), None)
            .expect("load lane");
        let mut pipe = GpuExecutionPipeline::new(dev.as_ref(), None, None, false).unwrap();

        // Use a compact explicit 8x16 geometry so mock CPU jobprep runs in < 5 ms.
        let p = PearlMiningParams {
            m: 129,
            n: 256,
            k: 4_096,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        };
        assert!(pipe
            .bind_job(dev.as_ref(), lane.as_ref(), active_stream, shadow_stream, mock_job(p))
            .expect("bind compact rdna2 job"));
        assert_eq!(pipe.active_mode, Some(ActiveDispatchMode::HipRdna2Basis));
        assert!(pipe.graphs.is_none());

        let cancel = AtomicU32::new(1);
        let mut next_nonce = 10u64;
        // Steps 0..1 settle tuner (`in_flight` drains to 0 after each step).
        for step_idx in 0..2 {
            let out = pipe
                .step_ping_pong(dev.as_ref(), active_stream, shadow_stream, &cancel, 0, |n| {
                    let v: Vec<u64> = (next_nonce..next_nonce + n as u64).collect();
                    next_nonce += n as u64;
                    v
                })
                .expect("warmup step");
            assert!(!out.cancelled);
            assert_eq!(pipe.in_flight.len(), 0, "step {step_idx} should stay depth-1");
            assert_eq!(pipe.tuner_settled_steps, (step_idx + 1) as u32);
        }

        // Steps 2..4 engage depth-2 pre-launch: `in_flight` retains `other` across steps!
        for step_idx in 2..5 {
            let out = pipe
                .step_ping_pong(dev.as_ref(), active_stream, shadow_stream, &cancel, 0, |n| {
                    let v: Vec<u64> = (next_nonce..next_nonce + n as u64).collect();
                    next_nonce += n as u64;
                    v
                })
                .expect("depth-2 step");
            assert!(!out.cancelled);
            assert_eq!(
                pipe.in_flight.len(),
                1,
                "step {step_idx} must keep pre-launched other slot in_flight"
            );
            assert_eq!(
                pipe.in_flight.front().unwrap().slot,
                pipe.active_slot & 1,
                "pre-launched front slot must match active_slot"
            );
        }

        // Bumping cancel epoch while a pre-launched slot is queued must cancel & drain cleanly.
        cancel.store(2, Ordering::Release);
        let out_cancel = pipe
            .step_ping_pong(dev.as_ref(), active_stream, shadow_stream, &cancel, 0, |n| {
                let v: Vec<u64> = (next_nonce..next_nonce + n as u64).collect();
                next_nonce += n as u64;
                v
            })
            .expect("cancelled step");
        assert!(out_cancel.cancelled);
        assert!(pipe.in_flight.is_empty());
        assert!(pipe.prepared[0].is_none() && pipe.prepared[1].is_none());
        assert_eq!(pipe.tuner_settled_steps, 0);

        // Resuming on the new epoch works cleanly.
        let out_resume = pipe
            .step_ping_pong(dev.as_ref(), active_stream, shadow_stream, &cancel, 0, |n| {
                let v: Vec<u64> = (next_nonce..next_nonce + n as u64).collect();
                next_nonce += n as u64;
                v
            })
            .expect("resumed step");
        assert!(!out_resume.cancelled);
        assert_eq!(pipe.tuner_settled_steps, 1);

        pipe.teardown(dev.as_ref(), active_stream, shadow_stream);
        dev.destroy_stream(shadow_stream).unwrap();
        dev.destroy_stream(active_stream).unwrap();
    }

    #[test]
    #[ignore]
    fn live_rx6700xt_pipeline_vram_and_bench() {
        use tominer_hal::{ComputeBackend, MemoryClockSnapshot, StreamPriority};

        let bundle_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/prlkb/tominer-hip.prlkb");
        let raw = std::fs::read(&bundle_path).expect("read tominer-hip.prlkb");
        let bundle = tominer_hal::VerifiedBundle::from_bytes(&raw).expect("verify bundle");
        let hip = tominer_hal::hip::HipBackend::load().expect("load HIP");
        let ids = hip.enumerate_devices().expect("enumerate HIP");
        let dev = hip.open_device(&ids[0]).expect("open RX 6700 XT");
        let active_stream = dev.create_stream(StreamPriority::High).unwrap();
        let shadow_stream = dev.create_stream(StreamPriority::Low).unwrap();
        let lane = dev
            .load_lane(&bundle, MemoryClockSnapshot::default(), None)
            .expect("load lane");

        let (free_before_pipe, total_vram) = dev.free_and_total_vram().unwrap();
        let mut pipe = GpuExecutionPipeline::new(dev.as_ref(), None, None, true).unwrap();
        let (free_after_pipe, _) = dev.free_and_total_vram().unwrap();

        let make_job = |gen: u64, h: u8, params: PearlMiningParams| ActiveJob {
            job_generation: gen,
            job_id: format!("bench-{gen}"),
            header_76b: [h; 76],
            target_be: [0u8; 32],
            clean_jobs: true,
            cert_version: 3,
            height: Some(300_000 + gen),
            diff: Some(1.0),
            params,
        };

        // 1. Bind default auto-geometry (`Rdna2Deep32k`, `4097x65536x32768`, strided 8x16) and
        //    verify live VRAM delta (~14 MiB) + in-place job switch delta (0.00 MiB).
        assert!(pipe
            .bind_job(
                dev.as_ref(),
                lane.as_ref(),
                active_stream,
                shadow_stream,
                make_job(1, 0x11, PearlMiningParams::default_arch()),
            )
            .expect("bind job 1"));
        assert_eq!(pipe.active_gpu_job().unwrap().params.n, 65_536);
        assert_eq!(pipe.active_gpu_job().unwrap().params.k, 32_768);
        assert!(pipe.graphs.is_none());
        let (free_after_bind1, _) = dev.free_and_total_vram().unwrap();

        assert!(pipe
            .bind_job(
                dev.as_ref(),
                lane.as_ref(),
                active_stream,
                shadow_stream,
                make_job(2, 0x22, PearlMiningParams::default_arch()),
            )
            .expect("rebind job 2"));
        let (free_after_rebind, _) = dev.free_and_total_vram().unwrap();

        println!(
            "[VRAM] total={:.1} MiB | free_before_pipe={:.2} MiB | bind1_delta={:.2} MiB | rebind_delta={:.2} MiB",
            total_vram as f64 / 1048576.0,
            free_before_pipe as f64 / 1048576.0,
            free_after_pipe.saturating_sub(free_after_bind1) as f64 / 1048576.0,
            free_after_bind1.saturating_sub(free_after_rebind) as f64 / 1048576.0,
        );
        assert_eq!(free_after_bind1, free_after_rebind, "in-place rebind must use 0 MiB extra VRAM");

        let read_sclk_pwr = || -> (f64, f64) {
            let sclk = std::fs::read_to_string("/sys/class/drm/card1/device/pp_dpm_sclk")
                .ok()
                .and_then(|s| {
                    s.lines().find(|l| l.contains('*')).and_then(|l| {
                        l.split_whitespace()
                            .nth(1)
                            .and_then(|tok| tok.trim_end_matches("Mhz").parse::<f64>().ok())
                    })
                })
                .unwrap_or(0.0);
            let pwr_uw = std::fs::read_to_string("/sys/class/drm/card1/device/hwmon/hwmon3/power1_average")
                .ok()
                .and_then(|s| s.trim().parse::<f64>().ok())
                .unwrap_or(0.0);
            (sclk, pwr_uw / 1e6)
        };

        let cancel = AtomicU32::new(0);
        let mut next_nonce = 1u64;
        for _ in 0..6 {
            pipe.step_ping_pong(dev.as_ref(), active_stream, shadow_stream, &cancel, 0, |n| {
                let v: Vec<u64> = (next_nonce..next_nonce + n as u64).collect();
                next_nonce += n as u64;
                v
            })
            .expect("warmup");
        }

        let stop_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_c = std::sync::Arc::clone(&stop_flag);
        let sampler = std::thread::spawn(move || {
            let mut sum_m = 0.0;
            let mut sum_w = 0.0;
            let mut cnt = 0u32;
            while !stop_c.load(Ordering::Relaxed) {
                let (m, w) = read_sclk_pwr();
                if m > 500.0 {
                    sum_m += m;
                    sum_w += w;
                    cnt += 1;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            if cnt > 0 {
                (sum_m / cnt as f64, sum_w / cnt as f64)
            } else {
                (0.0, 0.0)
            }
        });

        let steps = 20u32;
        let t0 = Instant::now();
        let mut last_out = None;
        for _ in 0..steps {
            last_out = Some(
                pipe.step_ping_pong(dev.as_ref(), active_stream, shadow_stream, &cancel, 0, |n| {
                    let v: Vec<u64> = (next_nonce..next_nonce + n as u64).collect();
                    next_nonce += n as u64;
                    v
                })
                .expect("step"),
            );
        }
        let wall_s = t0.elapsed().as_secs_f64();
        stop_flag.store(true, Ordering::Relaxed);
        let (avg_mhz, avg_w) = sampler.join().unwrap();

        let p = pipe.active_gpu_job().unwrap().params;
        let macs_per_step = (p.search_m() as f64) * (p.n as f64) * (p.k as f64);
        let wall_ths = (steps as f64 * macs_per_step) / (wall_s * 1e12);
        let pct_peak = if avg_mhz > 0.0 {
            100.0 * wall_ths / (40.0 * 256.0 * avg_mhz / 1e6)
        } else {
            0.0
        };
        let snap = last_out.unwrap();
        let ip = snap.extended_telemetry.iter_profile.unwrap();
        println!(
            "[Rdna2Deep32k live] wall={:.3} TH/s ({:.2}% @ {:.1} MHz, {:.1} W) | {:.2} ms/step | meter_1m={:.3} TH/s | prep={:.2}ms gemm={:.2}ms d2h={:.2}ms sync={:.2}ms",
            wall_ths,
            pct_peak,
            avg_mhz,
            avg_w,
            wall_s * 1000.0 / steps as f64,
            snap.meter_snapshot.hashrate_1m_hs / 1e12,
            ip.prep_ms,
            ip.gemm_ms,
            ip.d2h_ms,
            ip.sync_wait_ms,
        );

        pipe.teardown(dev.as_ref(), active_stream, shadow_stream);
        dev.destroy_stream(shadow_stream).unwrap();
        dev.destroy_stream(active_stream).unwrap();
    }

    #[test]
    fn adaptive_tuner_avoids_oscillation_across_large_divisor_gaps() {
        // total_n_blks = 26 -> divisors [1, 2, 13, 26]; 13 -> 2 is a 6.5x jump (> 780 / 220).
        let mut tuner = AdaptiveBatchTuner::for_compact128(26, 4)
            .with_initial_min_chunks(13)
            .with_halve_thresh_ms(780.0)
            .with_double_thresh_ms(220.0);
        assert_eq!(tuner.chunk_steps(), 13);
        // 180 ms * 6.5 = 1170 ms >= 780 * 0.90 -> must NOT merge to 2 chunks (would oscillate).
        assert!(!tuner.observe_step_ms(180.0));
        assert_eq!(tuner.chunk_steps(), 13);
        // 90 ms * 6.5 = 585 ms < 702 ms -> safe to merge without crossing halve_thresh_ms.
        assert!(tuner.observe_step_ms(90.0));
        assert_eq!(tuner.chunk_steps(), 2);
        // Standard Gen16x12 (170 -> [1, 2, 5, 10, 17, 34]): 200 ms at chunks=2 merges to 1 cleanly.
        let mut std_tuner = AdaptiveBatchTuner::for_compact128(170, 4)
            .with_initial_min_chunks(2)
            .with_halve_thresh_ms(780.0)
            .with_double_thresh_ms(220.0);
        assert!(std_tuner.observe_step_ms(200.0));
        assert_eq!(std_tuner.chunk_steps(), 1);
    }

    #[test]
    fn mock_pinned_buffer_is_64_byte_aligned() {
        use tominer_hal::{ComputeBackend, MockBackend};
        let backend = MockBackend::single_rx6700xt();
        let dev = backend
            .open_device(&backend.enumerate_devices().unwrap()[0])
            .unwrap();
        let pinned = dev.alloc_pinned_mapped(64).unwrap();
        assert_eq!((pinned.host_ptr as usize) % 64, 0);
        dev.free_pinned_mapped(pinned).unwrap();
    }
}
