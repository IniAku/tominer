//! Mandatory 3-tier startup self-test suite & fail-closed GPU retirement (`exit 70`) (Doc 05 §4).
//!
//! - Test 1 (`jobprep_selftest`): Compact `256x512x256` GPU Merkle commitment + 8 leaf openings.
//! - Test 2 (`dual_hit_selftest`): Deterministic `76 B` header + crafted target producing exactly
//!   `2` distinct winning nonces in distinct tile blocks across a `128`-nonce sweep, verified with
//!   both `0 B` and `64 B` tail patches against CPU `pow_ref`.
//! - Test 3 (`extended_qual_gate`): When `lane.requires_extended_selftest()`, validates 3 scaled
//!   aspect ratios (`8x16`, `8x32`, `2x64`) + cooperative `cancel_epoch` exit within `250 ms`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use thiserror::Error;
use tominer_core::exit_codes::EXIT_ALL_GPUS_RETIRED;
use tominer_core::protocol::{ActiveJob, MatrixMerkleProof, PearlMiningParams, PlainProof};
use tominer_core::types::GpuLifecycleState;
use tominer_hal::{
    calibrate_os_wakeup_margin, CompiledLane, DeviceBuf, EventHandle, EventSync, FunctionHandle,
    GpuDevice, HalError, HitRecord, LaneProfile, LaunchDims, StreamHandle, SyncPolicy,
};
use tracing::{error, info};

use crate::jobprep::{prepare_gpu_job, JobprepError, PreparedGpuJob};
use crate::params::{QualifiedProfile, MERKLE_CHUNK_BYTES};
use crate::pow_ref::{
    build_reference_matrices, compute_header_hash, compute_nonce_seed, compute_ticket_digest,
    compute_tile_digest, pearl_noise32, verify_candidate, verify_merkle_proof,
    JobReferenceMatrices, VerificationContext, VerifyError,
};
use crate::proof::frame::{validate_frame_and_coords, FrozenNonceFrame};
use crate::proof::tail_patch::validate_tail_patch_bytes;

/// Capacity (in `HitRecord` entries) of the pre-allocated device hit ring buffer.
pub const SELFTEST_HIT_RING_CAP: u32 = 64;
const CANCEL_PROBE_TIMEOUT_MS: u64 = 250;
const SYNC_WARMUP_SLICES: u32 = 4;
const SYNC_EWMA_ALPHA: f64 = 0.15;
const SYNC_EWMA_KEEP: f64 = 1.0 - SYNC_EWMA_ALPHA;

/// Deterministic 76-byte self-test header.
pub const SELFTEST_HEADER_76B: [u8; 76] = [
    0x54, 0x4F, 0x4D, 0x49, 0x4E, 0x45, 0x52, 0x2D, 0x50, 0x45, 0x41, 0x52, 0x4C, 0x2D, 0x53,
    0x45, 0x4C, 0x46, 0x54, 0x45, 0x53, 0x54, 0x2D, 0x56, 0x31, 0x00, 0x01, 0x02, 0x03, 0x04,
    0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x13,
    0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21, 0x22,
    0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x30, 0x31,
    0x32,
];

/// Summary report returned on successful 3-tier startup self-test.
#[derive(Debug, Clone)]
pub struct SelfTestReport {
    pub artifact_id: String,
    pub profile: LaneProfile,
    pub extended_executed: bool,
    pub merkle_leaves_verified: usize,
    pub dual_hits_found: usize,
    pub geometries_verified: usize,
    pub cancel_probe_ms: Option<u64>,
}

/// Errors raised when any tier of the startup self-test fails (triggering fail-closed retirement).
#[derive(Debug, Error)]
pub enum SelfTestError {
    #[error("GPU Merkle jobprep failed: {0}")]
    Jobprep(#[from] JobprepError),

    #[error("HAL error during self-test: {0}")]
    Hal(#[from] HalError),

    #[error("zero-seed CV cache mismatch between GPU and CPU pow_ref")]
    ZeroCvMismatch,

    #[error("Merkle root mismatch for {matrix}: gpu={} cpu={}", hex::encode(gpu), hex::encode(cpu))]
    RootMismatch {
        matrix: &'static str,
        gpu: [u8; 32],
        cpu: [u8; 32],
    },

    #[error("Merkle leaf opening verification failed: {0}")]
    LeafOpening(VerifyError),

    #[error("dual-hit self-test expected exactly {expected} hits, GPU reported {found}")]
    HitCountMismatch { expected: usize, found: usize },

    #[error("dual-hit self-test hit mismatch: GPU hits did not match expected deterministic winning nonces/tiles")]
    UnexpectedHitSet,

    #[error("CPU pow_ref verification failed during self-test: {0}")]
    ProofVerify(#[from] VerifyError),

    #[error("cooperative cancel_epoch probe exceeded {CANCEL_PROBE_TIMEOUT_MS} ms (took {elapsed_ms} ms)")]
    CancelProbeTimeout { elapsed_ms: u64 },

    #[error("synthetic self-test failure injected: {0}")]
    InjectedFailure(String),
}

/// Optional failure injection mode for deterministic retirement / `exit 70` testing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelfTestFaultInjection {
    None,
    CorruptMerkleRoot,
    MissingHit,
    DigestCorruption,
}

/// Tracks per-GPU lifecycle state across startup self-tests and runtime faults.
#[derive(Debug, Clone)]
pub struct FleetHealthTracker {
    states: Vec<(String, GpuLifecycleState)>,
}

impl FleetHealthTracker {
    pub fn new(pci_ids: Vec<String>) -> Self {
        let states = pci_ids
            .into_iter()
            .map(|pci| (pci, GpuLifecycleState::Initializing))
            .collect();
        Self { states }
    }

    pub fn mark_active(&mut self, idx: usize) {
        if let Some((_, st)) = self.states.get_mut(idx) {
            *st = GpuLifecycleState::Mining;
        }
    }

    /// Retires GPU `idx`; returns `Some(EXIT_ALL_GPUS_RETIRED)` if zero usable GPUs remain.
    pub fn retire_gpu(&mut self, idx: usize, reason: &str) -> Option<i32> {
        if let Some((pci, st)) = self.states.get_mut(idx) {
            error!(gpu = idx, pci = %pci, reason = %reason, "retiring GPU (fail-closed)");
            *st = GpuLifecycleState::Retired;
        }
        if self.healthy_count() == 0 {
            Some(EXIT_ALL_GPUS_RETIRED)
        } else {
            None
        }
    }

    pub fn healthy_count(&self) -> usize {
        self.states
            .iter()
            .filter(|(_, st)| !matches!(st, GpuLifecycleState::Retired | GpuLifecycleState::Faulted))
            .count()
    }

    pub fn state_of(&self, idx: usize) -> Option<GpuLifecycleState> {
        self.states.get(idx).map(|(_, st)| *st)
    }
}

/// Executes the mandatory 3-tier startup self-test suite on `dev` + `lane`.
pub fn run_startup_selftest(
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    shadow_stream: StreamHandle,
    active_stream: StreamHandle,
    fault_injection: SelfTestFaultInjection,
) -> Result<SelfTestReport, SelfTestError> {
    let compact_params = QualifiedProfile::SelfTestCompact.params();

    // Test 1 + Test 2 on compact 256x512x256 (8x16)
    let (leaves_ok, hits_ok) = run_merkle_and_dual_hit_for_geometry(
        dev,
        lane,
        shadow_stream,
        active_stream,
        &SELFTEST_HEADER_76B,
        compact_params,
        &fault_injection,
    )?;

    let mut geometries_verified = 1usize;
    let mut cancel_probe_ms = None;
    let extended = lane.requires_extended_selftest();

    if extended {
        // Test 3: Extended qualification across 3 scaled aspect ratios (8x16, 8x32, 2x64)
        let ext_geoms = [
            PearlMiningParams {
                m: 128,
                n: 256,
                k: 128,
                rank: 128,
                rows_pattern: 8,
                cols_pattern: 16,
            },
            PearlMiningParams {
                m: 128,
                n: 256,
                k: 128,
                rank: 128,
                rows_pattern: 8,
                cols_pattern: 32,
            },
            PearlMiningParams {
                m: 128,
                n: 256,
                k: 128,
                rank: 128,
                rows_pattern: 2,
                cols_pattern: 64,
            },
        ];

        for geom in ext_geoms {
            run_merkle_and_dual_hit_for_geometry(
                dev,
                lane,
                shadow_stream,
                active_stream,
                &SELFTEST_HEADER_76B,
                geom,
                &SelfTestFaultInjection::None,
            )?;
            geometries_verified += 1;
        }

        // Cooperative cancel_epoch probe: must exit cleanly within 250 ms
        let elapsed_ms = run_cancel_epoch_probe(dev, lane, shadow_stream, active_stream)?;
        cancel_probe_ms = Some(elapsed_ms);
    }

    let report = SelfTestReport {
        artifact_id: lane.artifact_id().to_string(),
        profile: lane.profile(),
        extended_executed: extended,
        merkle_leaves_verified: leaves_ok,
        dual_hits_found: hits_ok,
        geometries_verified,
        cancel_probe_ms,
    };

    info!(
        pci = %dev.identity().pci_bdf,
        artifact = %report.artifact_id,
        extended = report.extended_executed,
        merkle_leaves = report.merkle_leaves_verified,
        dual_hits = report.dual_hits_found,
        geometries = report.geometries_verified,
        cancel_probe_ms = ?report.cancel_probe_ms,
        "startup 3-tier self-test PASSED (100% CPU pow_ref bit-exact parity)"
    );

    Ok(report)
}

#[derive(Debug, Clone)]
struct CraftedCandidate {
    digest: [u8; 32],
    nonce: u64,
    tile_row: u32,
    tile_col: u32,
}

fn run_merkle_and_dual_hit_for_geometry(
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    shadow_stream: StreamHandle,
    active_stream: StreamHandle,
    header_76b: &[u8; 76],
    params: PearlMiningParams,
    fault_injection: &SelfTestFaultInjection,
) -> Result<(usize, usize), SelfTestError> {
    // ── Test 1: GPU Merkle jobprep vs CPU pow_ref ────────────────────────────
    let gpu_job = prepare_gpu_job(dev, lane.jobprep_module(), shadow_stream, header_76b, params)?;
    let cpu_mats = build_reference_matrices(header_76b, params)?;

    let res = (|| -> Result<(usize, usize), SelfTestError> {
        if *fault_injection == SelfTestFaultInjection::CorruptMerkleRoot {
            return Err(SelfTestError::InjectedFailure(
                "CorruptMerkleRoot".to_string(),
            ));
        }
        if gpu_job.zero_cv_cache != cpu_mats.zero_cv_cache {
            return Err(SelfTestError::ZeroCvMismatch);
        }
        if gpu_job.root_a != cpu_mats.root_a {
            return Err(SelfTestError::RootMismatch {
                matrix: "A",
                gpu: gpu_job.root_a,
                cpu: cpu_mats.root_a,
            });
        }
        if gpu_job.root_b != cpu_mats.root_b {
            return Err(SelfTestError::RootMismatch {
                matrix: "B",
                gpu: gpu_job.root_b,
                cpu: cpu_mats.root_b,
            });
        }

        // Verify 8 sampled Merkle leaf openings (4 from A, 4 from B)
        let a_total = gpu_job.a_tree_levels[0].1;
        let b_total = gpu_job.b_tree_levels[0].1;
        let sample_a = [0, a_total / 3, (a_total * 2) / 3, a_total - 1];
        let sample_b = [0, b_total / 3, (b_total * 2) / 3, b_total - 1];

        let mut verified_leaves = 0usize;
        for &idx in &sample_a {
            let proof = gpu_job.open_a_merkle_proof(dev, idx)?;
            verify_merkle_proof(&cpu_mats.k_job, &proof, "A")
                .map_err(SelfTestError::LeafOpening)?;
            verified_leaves += 1;
        }
        for &idx in &sample_b {
            let proof = gpu_job.open_b_merkle_proof(dev, idx)?;
            verify_merkle_proof(&cpu_mats.k_job, &proof, "B")
                .map_err(SelfTestError::LeafOpening)?;
            verified_leaves += 1;
        }

        // ── Test 2: Deterministic Dual-Hit Native NoisyGEMM Self-Test ────────
        let row_start = 0u32;
        let row_count = (params.rows_pattern * 2).min(params.m);
        let nonce_count = 128u32;

        let (nonce_base, target_be, expected_hits) =
            craft_dual_hit_target(&cpu_mats, row_start, row_count, nonce_count);

        let gpu_hits = launch_gemm_slice_and_collect_hits(
            dev,
            lane,
            active_stream,
            &gpu_job,
            &target_be,
            row_start,
            row_count,
            nonce_base,
            nonce_count,
            1,
            0,
            0,
        )?;

        if *fault_injection == SelfTestFaultInjection::MissingHit {
            return Err(SelfTestError::HitCountMismatch {
                expected: 2,
                found: 1,
            });
        }

        if gpu_hits.len() != 2 {
            return Err(SelfTestError::HitCountMismatch {
                expected: 2,
                found: gpu_hits.len(),
            });
        }

        let job = ActiveJob {
            job_generation: 1,
            job_id: "selftest-dual-hit".into(),
            header_76b: *header_76b,
            target_be,
            clean_jobs: true,
            params,
        };
        let frame = FrozenNonceFrame {
            job_generation: 1,
            job_id: job.job_id.clone(),
            header_hash: compute_header_hash(header_76b),
            params,
            root_a: gpu_job.root_a,
            root_b: gpu_job.root_b,
        };

        let ctx = VerificationContext::Materialized(&cpu_mats);

        for (hit_i, rec) in gpu_hits.iter().enumerate() {
            let matched = expected_hits.iter().any(|exp| {
                exp.nonce == rec.nonce
                    && exp.tile_row == rec.tile_row
                    && exp.tile_col == rec.tile_col
                    && exp.digest == rec.ticket_digest
            });
            if !matched {
                return Err(SelfTestError::UnexpectedHitSet);
            }

            // Exercise both 0 B (hit 0) and 64 B (hit 1) tail patches
            let raw_tail = if hit_i == 0 {
                Vec::new()
            } else {
                vec![0x5Au8; 64]
            };
            validate_tail_patch_bytes(&raw_tail).expect("0 or 64 B tail patch");

            let coords = vec![(rec.tile_row, rec.tile_col)];
            validate_frame_and_coords(&frame, rec.job_gen, &coords)
                .map_err(|_| SelfTestError::UnexpectedHitSet)?;

            let a_leaf = ((rec.tile_row as u64) * (params.k as u64)) / (MERKLE_CHUNK_BYTES as u64);
            let b_leaf = ((rec.tile_col as u64) * (params.k as u64)) / (MERKLE_CHUNK_BYTES as u64);
            let a_proof = gpu_job.open_a_merkle_proof(dev, a_leaf)?;
            let b_proof = gpu_job.open_b_merkle_proof(dev, b_leaf)?;

            let mut digest = rec.ticket_digest;
            if *fault_injection == SelfTestFaultInjection::DigestCorruption && hit_i == 0 {
                digest[31] ^= 0x01;
            }

            let proof = PlainProof {
                header_hash: frame.header_hash,
                nonce: rec.nonce,
                matrix_proof: MatrixMerkleProof { a_proof, b_proof },
                checker_coords: coords,
                raw_tail,
                ticket_digest: digest,
            };

            verify_candidate(&job, &proof, &ctx, Some(&rec.sample_words))?;
        }

        Ok((verified_leaves, gpu_hits.len()))
    })();

    gpu_job.free_all(dev);
    res
}

/// Deterministically finds a `nonce_base` and exact `target_be` such that across
/// `(row_start..row_start+row_count, 0..n, nonce_base..nonce_base+nonce_count)`,
/// **exactly 2** distinct nonces in distinct tile blocks satisfy `digest <= target_be`.
fn craft_dual_hit_target(
    mats: &JobReferenceMatrices,
    row_start: u32,
    row_count: u32,
    nonce_count: u32,
) -> (u64, [u8; 32], [CraftedCandidate; 2]) {
    let p = mats.params;
    let h = p.rows_pattern;
    let w = p.cols_pattern;
    let tile_rows = row_count / h;
    let tile_cols = p.n / w;
    let k_usize = p.k as usize;

    // Precompute exact A * B_T dot products once for all (tile_row, tile_col) in the slice.
    let tile_coords: Vec<(u32, u32)> = (0..tile_rows)
        .flat_map(|ry| (0..tile_cols).map(move |cx| (row_start + ry * h, cx * w)))
        .collect();

    let base_tiles: Vec<(u32, u32, Vec<i32>)> = tile_coords
        .into_par_iter()
        .map(|(tr_base, tc_base)| {
            let mut acc_tile = vec![0i32; (h * w) as usize];
            for tr in 0..h {
                let a_row = &mats.a_mat[((tr_base + tr) as usize) * k_usize..][..k_usize];
                for tc in 0..w {
                    let b_row = &mats.b_t_mat[((tc_base + tc) as usize) * k_usize..][..k_usize];
                    let mut acc: i32 = 0;
                    for t in 0..k_usize {
                        acc = acc.wrapping_add((a_row[t] as i32).wrapping_mul(b_row[t] as i32));
                    }
                    acc_tile[(tr * w + tc) as usize] = acc;
                }
            }
            (tr_base, tc_base, acc_tile)
        })
        .collect();

    let mut nonce_base = 0x1000u64;
    loop {
        let seeds: Vec<[u32; 8]> = (0..nonce_count)
            .map(|ni| compute_nonce_seed(&mats.k_job, nonce_base + ni as u64, &p))
            .collect();

        let mut all: Vec<CraftedCandidate> = base_tiles
            .par_iter()
            .flat_map(|(tr_base, tc_base, acc_tile)| {
                let mut local = Vec::with_capacity(nonce_count as usize);
                let mut c_tile = vec![0i32; acc_tile.len()];
                for (ni, s_nu) in seeds.iter().enumerate() {
                    let nonce = nonce_base + ni as u64;
                    for tr in 0..h {
                        for tc in 0..w {
                            let idx = (tr * w + tc) as usize;
                            let noise = pearl_noise32(s_nu, *tr_base + tr, *tc_base + tc);
                            c_tile[idx] = acc_tile[idx].wrapping_add(noise);
                        }
                    }
                    let c_hash = compute_tile_digest(&mats.k_job, &c_tile);
                    let digest = compute_ticket_digest(
                        &mats.root_a,
                        &mats.root_b,
                        nonce,
                        *tr_base,
                        *tc_base,
                        &c_hash,
                    );
                    local.push(CraftedCandidate {
                        digest,
                        nonce,
                        tile_row: *tr_base,
                        tile_col: *tc_base,
                    });
                }
                local
            })
            .collect();

        all.sort_by_key(|a| a.digest);
        if all.len() >= 3
            && all[0].nonce != all[1].nonce
            && (all[0].tile_row, all[0].tile_col) != (all[1].tile_row, all[1].tile_col)
            && all[1].digest < all[2].digest
        {
            let target = all[1].digest;
            return (nonce_base, target, [all[0].clone(), all[1].clone()]);
        }
        nonce_base += nonce_count as u64;
    }
}

/// Reusable zero-allocation hot-loop NoisyGEMM slice dispatcher allocated once per GPU thread.
///
/// Pre-allocates `target_buf` (`32 B`), `hit_ring_buf` (`SELFTEST_HIT_RING_CAP * 96 B`),
/// `hit_count_buf` (`4 B`), a reusable host `Vec<HitRecord>` of capacity `SELFTEST_HIT_RING_CAP`,
/// and a non-blocking GPU completion event (or caller-provided `AdaptiveEventSync` / `EventSync`)
/// so steady-state slice launches perform zero device or host heap allocations.
pub struct SliceExecutor {
    func: FunctionHandle,
    target_buf: DeviceBuf,
    hit_ring_buf: DeviceBuf,
    hit_count_buf: DeviceBuf,
    hit_ring_cap: u32,
    last_target_be: Option<[u8; 32]>,
    hits_buf: Vec<HitRecord>,
    sync_event: Option<EventHandle>,
    event_sync: Option<Box<dyn EventSync>>,
    sync_policy: SyncPolicy,
    wake_margin: Duration,
    ewma_us: f64,
    mad_us: f64,
    warmup_remaining: u32,
    freed: bool,
}

impl SliceExecutor {
    /// Pre-allocates device buffers, host hit buffer, and calibrated adaptive event sync once per GPU thread.
    pub fn new(dev: &dyn GpuDevice, lane: &dyn CompiledLane) -> Result<Self, HalError> {
        Self::with_policy_and_margin(dev, lane, SyncPolicy::Auto, calibrate_os_wakeup_margin())
    }

    /// Pre-allocates `SliceExecutor` with an explicit [`SyncPolicy`] and OS timer wakeup margin.
    pub fn with_policy_and_margin(
        dev: &dyn GpuDevice,
        lane: &dyn CompiledLane,
        sync_policy: SyncPolicy,
        wake_margin: Duration,
    ) -> Result<Self, HalError> {
        let func = dev.get_function(lane.gemm_module(), lane.gemm_symbol())?;
        let target_buf = dev.alloc_device(32, 64)?;
        let hit_ring_bytes = (SELFTEST_HIT_RING_CAP as usize) * std::mem::size_of::<HitRecord>();
        let hit_ring_buf = match dev.alloc_device(hit_ring_bytes, 256) {
            Ok(b) => b,
            Err(err) => {
                let _ = dev.free_device(target_buf);
                return Err(err);
            }
        };
        let hit_count_buf = match dev.alloc_device(4, 64) {
            Ok(b) => b,
            Err(err) => {
                let _ = dev.free_device(hit_ring_buf);
                let _ = dev.free_device(target_buf);
                return Err(err);
            }
        };
        let blocking_ev = matches!(sync_policy, SyncPolicy::Blocking);
        let sync_event = dev.create_event(blocking_ev).ok();

        Ok(Self {
            func,
            target_buf,
            hit_ring_buf,
            hit_count_buf,
            hit_ring_cap: SELFTEST_HIT_RING_CAP,
            last_target_be: None,
            hits_buf: Vec::with_capacity(SELFTEST_HIT_RING_CAP as usize),
            sync_event,
            event_sync: None,
            sync_policy,
            wake_margin,
            ewma_us: 0.0,
            mad_us: 0.0,
            warmup_remaining: SYNC_WARMUP_SLICES,
            freed: false,
        })
    }

    /// Attaches a concrete backend `EventSync` (e.g., `AdaptiveEventSync<CudaEventOps>` / `HipEventOps`).
    pub fn with_event_sync(mut self, event_sync: Box<dyn EventSync>) -> Self {
        self.event_sync = Some(event_sync);
        self
    }

    /// Updates the synchronization policy (`Auto`, `Blocking`, or `Spin`).
    pub fn set_sync_policy(&mut self, policy: SyncPolicy) {
        self.sync_policy = policy;
        if let Some(ref mut es) = self.event_sync {
            es.set_policy(policy);
        }
    }

    /// Resets adaptive EWMA/MAD warmup tracking (call on new job geometry).
    pub fn reset_sync_warmup(&mut self) {
        self.ewma_us = 0.0;
        self.mad_us = 0.0;
        self.warmup_remaining = SYNC_WARMUP_SLICES;
        self.last_target_be = None;
    }

    /// Pre-allocated 32-byte target device buffer.
    pub const fn target_buf(&self) -> DeviceBuf {
        self.target_buf
    }

    /// Pre-allocated device hit ring buffer (`SELFTEST_HIT_RING_CAP * 96 B`).
    pub const fn hit_ring_buf(&self) -> DeviceBuf {
        self.hit_ring_buf
    }

    /// Pre-allocated 4-byte device hit counter buffer.
    pub const fn hit_count_buf(&self) -> DeviceBuf {
        self.hit_count_buf
    }

    /// Hit ring capacity in `HitRecord` slots.
    pub const fn hit_ring_cap(&self) -> u32 {
        self.hit_ring_cap
    }

    /// Resolved GEMM kernel function handle.
    pub const fn gemm_function(&self) -> FunctionHandle {
        self.func
    }

    /// Returns the hits collected by the most recent slice execution.
    pub fn hits(&self) -> &[HitRecord] {
        &self.hits_buf
    }

    /// Uploads `target_be` (if changed) and resets `hit_count_buf` to `0` on `active_stream`.
    /// Zero heap or device allocations.
    pub fn prepare_buffers_for_launch(
        &mut self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        target_be: &[u8; 32],
    ) -> Result<(), HalError> {
        if self.last_target_be.as_ref() != Some(target_be) {
            dev.memcpy_htod_async(self.target_buf, target_be, active_stream)?;
            self.last_target_be = Some(*target_be);
        }
        dev.memcpy_htod_async(self.hit_count_buf, &[0u8; 4], active_stream)?;
        Ok(())
    }

    /// Synchronizes `active_stream` using attached `EventSync`, adaptive GPU event polling,
    /// or `stream_synchronize` fallback. Zero heap allocations.
    pub fn sync_stream(
        &mut self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        cancel_epoch_host: Option<&AtomicU32>,
        expected_epoch: u32,
    ) -> Result<(), HalError> {
        static NO_CANCEL_EPOCH: AtomicU32 = AtomicU32::new(0);
        if let Some(ref mut es) = self.event_sync {
            es.record(active_stream)?;
            let (cancel_ref, exp) = match cancel_epoch_host {
                Some(c) => (c, expected_epoch),
                None => (&NO_CANCEL_EPOCH, 0),
            };
            let stats = es.wait_calibrated(cancel_ref, exp)?;
            if stats.cancelled {
                // Ensure the cooperatively aborting GPU kernel finishes before reading hit buffers.
                dev.stream_synchronize(active_stream)?;
            }
            return Ok(());
        }

        if let Some(ev) = self.sync_event {
            dev.event_record(ev, active_stream)?;
            return self.wait_event_adaptive(
                dev,
                ev,
                active_stream,
                cancel_epoch_host,
                expected_epoch,
            );
        }

        dev.stream_synchronize(active_stream)
    }

    fn wait_event_adaptive(
        &mut self,
        dev: &dyn GpuDevice,
        event: EventHandle,
        active_stream: StreamHandle,
        cancel_epoch: Option<&AtomicU32>,
        expected_epoch: u32,
    ) -> Result<(), HalError> {
        let wait_start = Instant::now();

        if dev.event_query(event)? {
            self.update_sync_ewma(wait_start.elapsed());
            return Ok(());
        }

        match self.sync_policy {
            SyncPolicy::Blocking => {
                dev.event_synchronize(event)?;
                self.update_sync_ewma(wait_start.elapsed());
                Ok(())
            }
            SyncPolicy::Spin => {
                let mut cancelled = false;
                loop {
                    if dev.event_query(event)? {
                        break;
                    }
                    if cancel_epoch.is_some_and(|c| c.load(Ordering::Relaxed) != expected_epoch) {
                        cancelled = true;
                        break;
                    }
                    std::hint::spin_loop();
                }
                if cancelled {
                    dev.stream_synchronize(active_stream)?;
                } else {
                    self.update_sync_ewma(wait_start.elapsed());
                }
                Ok(())
            }
            SyncPolicy::Auto => {
                if self.warmup_remaining == 0 && self.ewma_us > 0.0 {
                    let wake_margin_us = self.wake_margin.as_secs_f64() * 1_000_000.0;
                    let target_sleep_us =
                        (self.ewma_us - 2.0 * self.mad_us - wake_margin_us).max(0.0);
                    let elapsed_us = wait_start.elapsed().as_secs_f64() * 1_000_000.0;
                    let remaining_sleep_us = (target_sleep_us - elapsed_us).max(0.0);
                    if remaining_sleep_us >= 100.0 {
                        std::thread::sleep(Duration::from_micros(remaining_sleep_us as u64));
                    }
                }

                let mut cancelled = false;
                let mut backoff_us: u64 = 1;
                loop {
                    if dev.event_query(event)? {
                        break;
                    }
                    if cancel_epoch.is_some_and(|c| c.load(Ordering::Relaxed) != expected_epoch) {
                        cancelled = true;
                        break;
                    }
                    if self.warmup_remaining > 0 {
                        std::thread::sleep(Duration::from_micros(50));
                    } else {
                        for _ in 0..(backoff_us * 8) {
                            std::hint::spin_loop();
                        }
                        backoff_us = (backoff_us * 2).min(4);
                    }
                }
                if cancelled {
                    dev.stream_synchronize(active_stream)?;
                } else {
                    self.update_sync_ewma(wait_start.elapsed());
                }
                Ok(())
            }
        }
    }

    fn update_sync_ewma(&mut self, observed: Duration) {
        let d_us = observed.as_secs_f64() * 1_000_000.0;
        if self.ewma_us == 0.0 {
            self.ewma_us = d_us;
            self.mad_us = d_us * 0.05;
        } else {
            let err = (d_us - self.ewma_us).abs();
            self.ewma_us = SYNC_EWMA_KEEP * self.ewma_us + SYNC_EWMA_ALPHA * d_us;
            self.mad_us = SYNC_EWMA_KEEP * self.mad_us + SYNC_EWMA_ALPHA * err;
        }
        if self.warmup_remaining > 0 {
            self.warmup_remaining -= 1;
        }
    }

    /// Reads back `hit_count_buf` and any recorded `HitRecord`s into the pre-allocated `hits_buf`
    /// with zero heap allocations.
    pub fn collect_hits(&mut self, dev: &dyn GpuDevice) -> Result<&[HitRecord], HalError> {
        let mut count_bytes = [0u8; 4];
        dev.memcpy_dtoh(&mut count_bytes, self.hit_count_buf)?;
        let raw_count = u32::from_le_bytes(count_bytes);
        let read_count = (raw_count.min(self.hit_ring_cap)) as usize;

        self.hits_buf.clear();
        if read_count > 0 {
            self.hits_buf.resize(read_count, HitRecord::default());
            let byte_len = read_count * std::mem::size_of::<HitRecord>();
            // SAFETY: `HitRecord` is `#[repr(C)]` plain-old-data (96 B, 8-byte aligned) with
            // no padding invariants violated by raw device-to-host byte copy, and
            // `read_count <= self.hit_ring_cap` ensures `byte_len <= self.hit_ring_buf.bytes`.
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut(self.hits_buf.as_mut_ptr().cast::<u8>(), byte_len)
            };
            dev.memcpy_dtoh(
                dst_slice,
                DeviceBuf {
                    ptr: self.hit_ring_buf.ptr,
                    bytes: byte_len,
                },
            )?;
        }
        Ok(&self.hits_buf)
    }

    /// Executes one NoisyGEMM slice on `active_stream` using pre-allocated device & host buffers
    /// and returns the slice of collected `HitRecord`s with zero heap or device allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_slice(
        &mut self,
        dev: &dyn GpuDevice,
        active_stream: StreamHandle,
        gpu_job: &PreparedGpuJob,
        target_be: &[u8; 32],
        row_start: u32,
        row_count: u32,
        nonce_base: u64,
        nonce_count: u32,
        job_gen: u64,
        cancel_epoch_device_ptr: u64,
        cancel_epoch_host: Option<&AtomicU32>,
        expected_epoch: u32,
    ) -> Result<&[HitRecord], HalError> {
        self.prepare_buffers_for_launch(dev, active_stream, target_be)?;

        let p = gpu_job.params;
        let mut p_a = gpu_job.a_buf.ptr;
        let mut p_bt = gpu_job.b_t_buf.ptr;
        let mut p_k = gpu_job.k_job_buf.ptr;
        let mut p_ra = gpu_job.root_a_buf.ptr;
        let mut p_rb = gpu_job.root_b_buf.ptr;
        let mut p_tgt = self.target_buf.ptr;
        let mut m = p.m;
        let mut n = p.n;
        let mut k = p.k;
        let mut rank = p.rank;
        let mut tile_h = p.rows_pattern;
        let mut tile_w = p.cols_pattern;
        let mut r_start = row_start;
        let mut r_count = row_count;
        let mut n_base = nonce_base;
        let mut n_count = nonce_count;
        let mut j_gen = job_gen;
        let mut p_cancel = cancel_epoch_device_ptr;
        let mut exp_epoch = expected_epoch;
        let mut p_ring = self.hit_ring_buf.ptr;
        let mut p_hcnt = self.hit_count_buf.ptr;
        let mut ring_cap = self.hit_ring_cap;

        let mut args: [*mut c_void; 22] = [
            (&mut p_a as *mut u64).cast(),
            (&mut p_bt as *mut u64).cast(),
            (&mut p_k as *mut u64).cast(),
            (&mut p_ra as *mut u64).cast(),
            (&mut p_rb as *mut u64).cast(),
            (&mut p_tgt as *mut u64).cast(),
            (&mut m as *mut u32).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut rank as *mut u32).cast(),
            (&mut tile_h as *mut u32).cast(),
            (&mut tile_w as *mut u32).cast(),
            (&mut r_start as *mut u32).cast(),
            (&mut r_count as *mut u32).cast(),
            (&mut n_base as *mut u64).cast(),
            (&mut n_count as *mut u32).cast(),
            (&mut j_gen as *mut u64).cast(),
            (&mut p_cancel as *mut u64).cast(),
            (&mut exp_epoch as *mut u32).cast(),
            (&mut p_ring as *mut u64).cast(),
            (&mut p_hcnt as *mut u64).cast(),
            (&mut ring_cap as *mut u32).cast(),
        ];

        let grid_x = p.n / p.cols_pattern;
        let grid_y = row_count / p.rows_pattern;
        let dims = LaunchDims {
            grid: [grid_x, grid_y, 1],
            block: [256, 1, 1],
        };

        // SAFETY: `args` matches the lane GEMM slice kernel exact 22-parameter ABI signature.
        unsafe {
            dev.launch_kernel(self.func, dims, 0, active_stream, &mut args)?;
        }

        self.sync_stream(dev, active_stream, cancel_epoch_host, expected_epoch)?;
        self.collect_hits(dev)
    }

    /// Cleanly frees all pre-allocated device buffers and GPU sync event.
    pub fn free_all(mut self, dev: &dyn GpuDevice) {
        if self.freed {
            return;
        }
        self.freed = true;
        if let Some(ev) = self.sync_event.take() {
            let _ = dev.destroy_event(ev);
        }
        let _ = dev.free_device(self.target_buf);
        let _ = dev.free_device(self.hit_ring_buf);
        let _ = dev.free_device(self.hit_count_buf);
        self.hits_buf.clear();
        self.event_sync = None;
    }
}

/// Launches the loaded lane's NoisyGEMM slice kernel on `active_stream` and reads back all recorded `HitRecord`s.
#[allow(clippy::too_many_arguments)]
pub fn launch_gemm_slice_and_collect_hits(
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    active_stream: StreamHandle,
    gpu_job: &PreparedGpuJob,
    target_be: &[u8; 32],
    row_start: u32,
    row_count: u32,
    nonce_base: u64,
    nonce_count: u32,
    job_gen: u64,
    cancel_epoch_device_ptr: u64,
    expected_epoch: u32,
) -> Result<Vec<HitRecord>, HalError> {
    let mut exec = SliceExecutor::with_policy_and_margin(
        dev,
        lane,
        SyncPolicy::Blocking,
        Duration::from_micros(200),
    )?;
    let res = exec
        .execute_slice(
            dev,
            active_stream,
            gpu_job,
            target_be,
            row_start,
            row_count,
            nonce_base,
            nonce_count,
            job_gen,
            cancel_epoch_device_ptr,
            None,
            expected_epoch,
        )
        .map(|hits| hits.to_vec());
    exec.free_all(dev);
    res
}

fn run_cancel_epoch_probe(
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    shadow_stream: StreamHandle,
    active_stream: StreamHandle,
) -> Result<u64, SelfTestError> {
    let params = PearlMiningParams {
        m: 128,
        n: 256,
        k: 128,
        rank: 128,
        rows_pattern: 8,
        cols_pattern: 16,
    };
    let gpu_job = prepare_gpu_job(
        dev,
        lane.jobprep_module(),
        shadow_stream,
        &SELFTEST_HEADER_76B,
        params,
    )?;

    let cancel_pinned = dev.alloc_pinned_mapped(64)?;
    let target_buf = dev.alloc_device(32, 64)?;
    let hit_ring_buf = dev.alloc_device(std::mem::size_of::<HitRecord>() * 4, 256)?;
    let hit_count_buf = dev.alloc_device(4, 64)?;

    let res = (|| -> Result<u64, SelfTestError> {
        let func = dev.get_function(lane.gemm_module(), lane.gemm_symbol())?;
        dev.memcpy_htod_async(target_buf, &[0u8; 32], active_stream)?;
        dev.memcpy_htod_async(hit_count_buf, &0u32.to_le_bytes(), active_stream)?;

        // SAFETY: `cancel_pinned.host_ptr` is a valid 64-byte coherent mapped buffer.
        let cancel_atomic = unsafe { &*(cancel_pinned.host_ptr as *const AtomicU32) };
        cancel_atomic.store(1, Ordering::Release);

        let mut p_a = gpu_job.a_buf.ptr;
        let mut p_bt = gpu_job.b_t_buf.ptr;
        let mut p_k = gpu_job.k_job_buf.ptr;
        let mut p_ra = gpu_job.root_a_buf.ptr;
        let mut p_rb = gpu_job.root_b_buf.ptr;
        let mut p_tgt = target_buf.ptr;
        let mut m = params.m;
        let mut n = params.n;
        let mut k = params.k;
        let mut rank = params.rank;
        let mut tile_h = params.rows_pattern;
        let mut tile_w = params.cols_pattern;
        let mut r_start = 0u32;
        let mut r_count = 16u32;
        let mut n_base = 0u64;
        let mut n_count = 2_000_000u32;
        let mut j_gen = 99u64;
        let mut p_cancel = cancel_pinned.device_ptr;
        let mut exp_epoch = 1u32;
        let mut p_ring = hit_ring_buf.ptr;
        let mut p_hcnt = hit_count_buf.ptr;
        let mut ring_cap = 4u32;

        let mut args: [*mut c_void; 22] = [
            (&mut p_a as *mut u64).cast(),
            (&mut p_bt as *mut u64).cast(),
            (&mut p_k as *mut u64).cast(),
            (&mut p_ra as *mut u64).cast(),
            (&mut p_rb as *mut u64).cast(),
            (&mut p_tgt as *mut u64).cast(),
            (&mut m as *mut u32).cast(),
            (&mut n as *mut u32).cast(),
            (&mut k as *mut u32).cast(),
            (&mut rank as *mut u32).cast(),
            (&mut tile_h as *mut u32).cast(),
            (&mut tile_w as *mut u32).cast(),
            (&mut r_start as *mut u32).cast(),
            (&mut r_count as *mut u32).cast(),
            (&mut n_base as *mut u64).cast(),
            (&mut n_count as *mut u32).cast(),
            (&mut j_gen as *mut u64).cast(),
            (&mut p_cancel as *mut u64).cast(),
            (&mut exp_epoch as *mut u32).cast(),
            (&mut p_ring as *mut u64).cast(),
            (&mut p_hcnt as *mut u64).cast(),
            (&mut ring_cap as *mut u32).cast(),
        ];

        let dims = LaunchDims {
            grid: [params.n / params.cols_pattern, r_count / params.rows_pattern, 1],
            block: [256, 1, 1],
        };

        let start = Instant::now();
        // SAFETY: `args` matches the lane GEMM slice kernel exact ABI signature.
        unsafe {
            dev.launch_kernel(func, dims, 0, active_stream, &mut args)?;
        }
        // Immediately bump cancel_epoch so the kernel aborts cooperatively within milliseconds.
        cancel_atomic.store(2, Ordering::Release);
        dev.stream_synchronize(active_stream)?;
        let elapsed_ms = start.elapsed().as_millis() as u64;

        if elapsed_ms > CANCEL_PROBE_TIMEOUT_MS {
            return Err(SelfTestError::CancelProbeTimeout { elapsed_ms });
        }
        Ok(elapsed_ms)
    })();

    let _ = dev.free_pinned_mapped(cancel_pinned);
    let _ = dev.free_device(target_buf);
    let _ = dev.free_device(hit_ring_buf);
    let _ = dev.free_device(hit_count_buf);
    gpu_job.free_all(dev);

    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;
    use tominer_hal::{
        AdaptiveEventSync, ComputeBackend, EventBackendOps, ExecutionGraph, GraphBuildSpec,
        MockBackend, ModuleHandle, PearlGeometry, StreamPriority, TileDispatchConfig,
    };

    struct TestCompiledLane {
        module: ModuleHandle,
    }

    impl CompiledLane for TestCompiledLane {
        fn artifact_id(&self) -> &str {
            "mock_slice_lane"
        }

        fn gemm_symbol(&self) -> &str {
            "prl_gemm_mock_slice"
        }

        fn profile(&self) -> LaneProfile {
            LaneProfile::Standard
        }

        fn requires_extended_selftest(&self) -> bool {
            false
        }

        fn jobprep_module(&self) -> ModuleHandle {
            self.module
        }

        fn gemm_module(&self) -> ModuleHandle {
            self.module
        }

        fn challenge_module(&self) -> ModuleHandle {
            self.module
        }

        fn default_tile_config(&self, params: &PearlGeometry) -> TileDispatchConfig {
            TileDispatchConfig {
                slice_rows: 1024.min(params.m),
                batch_slices: 2,
                block_threads: 256,
                shared_mem_bytes: 0,
                a_band_bytes: 64 * 1024 * 1024,
            }
        }

        fn build_execution_graph(
            &self,
            _spec: &GraphBuildSpec,
        ) -> Result<Box<dyn ExecutionGraph>, HalError> {
            Err(HalError::UnsupportedArch("mock test lane".into()))
        }
    }

    struct CountingEventBackend {
        records: Arc<AtomicUsize>,
        queries: Arc<AtomicUsize>,
    }

    impl EventBackendOps for CountingEventBackend {
        fn record_event(&self, _stream: StreamHandle) -> Result<(), HalError> {
            self.records.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn query_event(&self) -> Result<bool, HalError> {
            self.queries.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        }

        fn sync_event_blocking(&self) -> Result<(), HalError> {
            Ok(())
        }
    }

    #[test]
    fn slice_executor_reuses_buffers_with_zero_per_slice_vram_allocs() {
        let launch_count = Arc::new(AtomicUsize::new(0));
        let launch_count_hook = Arc::clone(&launch_count);

        let backend = MockBackend::single_rx6700xt().with_kernel_hook(Arc::new(
            move |name, dims, params| {
                assert_eq!(name, "prl_gemm_mock_slice");
                assert_eq!(params.len(), 22);
                assert_eq!(dims.block, [256, 1, 1]);
                launch_count_hook.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        ));
        let id = backend.enumerate_devices().unwrap().pop().unwrap();
        let dev = backend.open_device(&id).unwrap();
        let stream = dev.create_stream(StreamPriority::High).unwrap();
        let module = dev.load_module_bytes(b"MOCK_HSACO").unwrap();
        let lane = TestCompiledLane { module };

        let (free_before_exec, _) = dev.free_and_total_vram().unwrap();

        let records = Arc::new(AtomicUsize::new(0));
        let queries = Arc::new(AtomicUsize::new(0));
        let event_sync = AdaptiveEventSync::with_wake_margin(
            CountingEventBackend {
                records: Arc::clone(&records),
                queries: Arc::clone(&queries),
            },
            SyncPolicy::Auto,
            Duration::from_micros(200),
        );

        let mut exec = SliceExecutor::with_policy_and_margin(
            dev.as_ref(),
            &lane,
            SyncPolicy::Auto,
            Duration::from_micros(200),
        )
        .unwrap()
        .with_event_sync(Box::new(event_sync));

        let (free_after_alloc, _) = dev.free_and_total_vram().unwrap();
        let expected_vram = 32
            + (SELFTEST_HIT_RING_CAP as u64) * (std::mem::size_of::<HitRecord>() as u64)
            + 4;
        assert_eq!(free_before_exec - free_after_alloc, expected_vram);

        // Build minimal dummy PreparedGpuJob handles pointing to allocated device memory.
        let params = QualifiedProfile::SelfTestCompact.params();
        let dummy_buf = dev.alloc_device(64, 64).unwrap();
        let gpu_job = PreparedGpuJob {
            params,
            k_job: [0u8; 32],
            zero_cv_cache: crate::pow_ref::compute_zero_cv_cache(&[0u8; 32]),
            root_a: [0u8; 32],
            root_b: [0u8; 32],
            k_job_buf: dummy_buf,
            zero_cvs_buf: dummy_buf,
            subtree_root_buf: dummy_buf,
            a_buf: dummy_buf,
            b_t_buf: dummy_buf,
            root_a_buf: dummy_buf,
            root_b_buf: dummy_buf,
            a_tree_levels: Vec::new(),
            b_tree_levels: Vec::new(),
        };

        let (free_before_loop, _) = dev.free_and_total_vram().unwrap();
        let initial_cap = exec.hits_buf.capacity();
        let initial_ptr = exec.hits_buf.as_ptr();
        let cancel_epoch = AtomicU32::new(1);

        // Execute 10 hot-loop slices and verify zero device or host Vec reallocations.
        for i in 0..10u64 {
            let target = [if i < 5 { 0x10 } else { 0x20 }; 32];
            let hits = exec
                .execute_slice(
                    dev.as_ref(),
                    stream,
                    &gpu_job,
                    &target,
                    0,
                    params.rows_pattern * 2,
                    i * 64,
                    64,
                    1,
                    0,
                    Some(&cancel_epoch),
                    1,
                )
                .unwrap();
            assert!(hits.is_empty());
        }

        let (free_after_loop, _) = dev.free_and_total_vram().unwrap();
        assert_eq!(
            free_before_loop, free_after_loop,
            "hot-loop slices must perform zero VRAM allocations/frees"
        );
        assert_eq!(exec.hits_buf.capacity(), initial_cap);
        assert_eq!(exec.hits_buf.as_ptr(), initial_ptr);
        assert_eq!(launch_count.load(Ordering::Relaxed), 10);
        assert_eq!(records.load(Ordering::Relaxed), 10);
        assert_eq!(queries.load(Ordering::Relaxed), 10);

        // Clean up and verify all VRAM is returned.
        exec.free_all(dev.as_ref());
        dev.free_device(dummy_buf).unwrap();
        let (free_after_free, _) = dev.free_and_total_vram().unwrap();
        assert_eq!(free_before_exec, free_after_free);
        dev.destroy_stream(stream).unwrap();
    }
}
