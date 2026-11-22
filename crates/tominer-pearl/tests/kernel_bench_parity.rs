//! GPU NoisyGEMM bit-exact `pow_ref` parity across all 6 tile shapes
//! (`16x16`, `8x16`, `8x32`, `2x64`, `1x256`, `256x1`) and sustained throughput benchmark
//! on available GPU hardware (AMD HIP on local RX 6700 XT, NVIDIA CUDA when present;
//! self-skips cleanly if neither driver/bundle is available).

use std::ffi::c_void;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use tominer_core::protocol::{ActiveJob, MatrixMerkleProof, PearlMiningParams, PlainProof};
use tominer_hal::{
    CompiledLane, ComputeBackend, DeviceBuf, GpuDevice, HalError, HitRecord, LaunchDims,
    MemoryClockSnapshot, StreamHandle, StreamPriority, VerifiedBundle,
};
use tominer_pearl::{
    build_reference_matrices, compute_header_hash, compute_nonce_seed, compute_ticket_digest,
    compute_tile_digest, compute_zero_cv_cache, derive_job_key, pearl_noise32, prepare_gpu_job,
    to_hal_geometry, verify_candidate, verify_merkle_proof, GpuHashrateMeter,
    JobReferenceMatrices, PreparedGpuJob, SliceExecutor, VerificationContext, MERKLE_CHUNK_BYTES,
    PEARL_RANK,
};

const ALL_SIX_TILE_SHAPES: [(u32, u32); 6] = [
    (16, 16),
    (8, 16),
    (8, 32),
    (2, 64),
    (1, 256),
    (256, 1),
];

fn parity_header() -> [u8; 76] {
    let mut h = [0u8; 76];
    for (i, b) in h.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    h
}

fn find_bundle(file_name: &str) -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_bundle = manifest_dir
        .join("../..")
        .join("target/prlkb")
        .join(file_name);
    if workspace_bundle.is_file() {
        return Some(workspace_bundle);
    }
    let cwd_bundle = PathBuf::from("target/prlkb").join(file_name);
    if cwd_bundle.is_file() {
        return Some(cwd_bundle);
    }
    None
}

#[derive(Debug, Clone)]
struct ExpectedHit {
    digest: [u8; 32],
    nonce: u64,
    tile_row: u32,
    tile_col: u32,
    sample_words: [i32; 8],
}

/// Deterministically crafts a `(nonce_base, target_be)` pair yielding **exact 2** distinct
/// winning `(nonce, tile_row, tile_col)` hits on CPU `pow_ref` for any `(tile_h, tile_w)`.
fn craft_exact_dual_hit_for_tile(
    mats: &JobReferenceMatrices,
    tile_h: u32,
    tile_w: u32,
    row_start: u32,
    row_count: u32,
    nonce_count: u32,
) -> (u64, [u8; 32], [ExpectedHit; 2]) {
    let p = mats.params;
    let tile_rows = row_count / tile_h;
    let tile_cols = p.n / tile_w;
    let k_usize = p.k as usize;
    let tile_cells = (tile_h * tile_w) as usize;

    let tile_coords: Vec<(u32, u32)> = (0..tile_rows)
        .flat_map(|ry| (0..tile_cols).map(move |cx| (row_start + ry * tile_h, cx * tile_w)))
        .collect();

    let base_tiles: Vec<(u32, u32, Vec<i32>)> = tile_coords
        .into_par_iter()
        .map(|(tr_base, tc_base)| {
            let mut acc_tile = vec![0i32; tile_cells];
            for tr in 0..tile_h {
                let a_row = &mats.a_mat[((tr_base + tr) as usize) * k_usize..][..k_usize];
                for tc in 0..tile_w {
                    let b_row = &mats.b_t_mat[((tc_base + tc) as usize) * k_usize..][..k_usize];
                    let mut acc: i32 = 0;
                    for t in 0..k_usize {
                        acc = acc.wrapping_add((a_row[t] as i32).wrapping_mul(b_row[t] as i32));
                    }
                    acc_tile[(tr * tile_w + tc) as usize] = acc;
                }
            }
            (tr_base, tc_base, acc_tile)
        })
        .collect();

    let mut nonce_base = 0x2000u64;
    loop {
        let seeds: Vec<[u32; 8]> = (0..nonce_count)
            .map(|ni| compute_nonce_seed(&mats.k_job, nonce_base + ni as u64, &p))
            .collect();

        let mut all: Vec<ExpectedHit> = base_tiles
            .par_iter()
            .flat_map(|(tr_base, tc_base, acc_tile)| {
                let mut local = Vec::with_capacity(nonce_count as usize);
                let mut c_tile = vec![0i32; tile_cells];
                for (ni, s_nu) in seeds.iter().enumerate() {
                    let nonce = nonce_base + ni as u64;
                    for tr in 0..tile_h {
                        for tc in 0..tile_w {
                            let idx = (tr * tile_w + tc) as usize;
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
                    let mut sample_words = [0i32; 8];
                    for (i, w) in sample_words.iter_mut().enumerate() {
                        *w = if i < tile_cells { c_tile[i] } else { 0 };
                    }
                    local.push(ExpectedHit {
                        digest,
                        nonce,
                        tile_row: *tr_base,
                        tile_col: *tc_base,
                        sample_words,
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

/// Launches the lane's 22-parameter GEMM slice kernel directly with arbitrary `(tile_h, tile_w)`.
#[allow(clippy::too_many_arguments)]
fn launch_gemm_for_tile_shape(
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    active_stream: StreamHandle,
    gpu_job: &PreparedGpuJob,
    target_be: &[u8; 32],
    tile_h: u32,
    tile_w: u32,
    row_start: u32,
    row_count: u32,
    nonce_base: u64,
    nonce_count: u32,
) -> Result<Vec<HitRecord>, HalError> {
    const HIT_RING_CAP: u32 = 32;
    let func = dev.get_function(lane.gemm_module(), lane.gemm_symbol())?;
    let target_buf = dev.alloc_device(32, 64)?;
    let hit_ring_buf = dev.alloc_device((HIT_RING_CAP as usize) * std::mem::size_of::<HitRecord>(), 256)?;
    let hit_count_buf = dev.alloc_device(4, 64)?;

    let res = (|| -> Result<Vec<HitRecord>, HalError> {
        dev.memcpy_htod_async(target_buf, target_be, active_stream)?;
        dev.memcpy_htod_async(hit_count_buf, &0u32.to_le_bytes(), active_stream)?;

        let p = gpu_job.params;
        let mut p_a = gpu_job.a_buf.ptr;
        let mut p_bt = gpu_job.b_t_buf.ptr;
        let mut p_k = gpu_job.k_job_buf.ptr;
        let mut p_ra = gpu_job.root_a_buf.ptr;
        let mut p_rb = gpu_job.root_b_buf.ptr;
        let mut p_tgt = target_buf.ptr;
        let mut m = p.m;
        let mut n = p.n;
        let mut k = p.k;
        let mut rank = p.rank;
        let mut th = tile_h;
        let mut tw = tile_w;
        let mut r_start = row_start;
        let mut r_count = row_count;
        let mut n_base = nonce_base;
        let mut n_count = nonce_count;
        let mut j_gen = 1u64;
        let mut p_cancel = 0u64;
        let mut exp_epoch = 0u32;
        let mut p_ring = hit_ring_buf.ptr;
        let mut p_hcnt = hit_count_buf.ptr;
        let mut ring_cap = HIT_RING_CAP;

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
            (&mut th as *mut u32).cast(),
            (&mut tw as *mut u32).cast(),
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
            grid: [p.n / tile_w, row_count / tile_h, 1],
            block: [256, 1, 1],
        };

        // SAFETY: `args` matches the exact 22-parameter GEMM kernel ABI and all buffers are live.
        unsafe {
            dev.launch_kernel(func, dims, 0, active_stream, &mut args)?;
        }
        dev.stream_synchronize(active_stream)?;

        let mut count_bytes = [0u8; 4];
        dev.memcpy_dtoh(&mut count_bytes, hit_count_buf)?;
        let raw_count = u32::from_le_bytes(count_bytes);
        let read_count = (raw_count.min(HIT_RING_CAP)) as usize;

        let mut hits = vec![HitRecord::default(); read_count];
        if read_count > 0 {
            let byte_len = read_count * std::mem::size_of::<HitRecord>();
            // SAFETY: `HitRecord` is `#[repr(C)]` POD (96 B, 8-byte aligned).
            let dst =
                unsafe { std::slice::from_raw_parts_mut(hits.as_mut_ptr().cast::<u8>(), byte_len) };
            dev.memcpy_dtoh(
                dst,
                DeviceBuf {
                    ptr: hit_ring_buf.ptr,
                    bytes: byte_len,
                },
            )?;
        }
        Ok(hits)
    })();

    let _ = dev.free_device(target_buf);
    let _ = dev.free_device(hit_ring_buf);
    let _ = dev.free_device(hit_count_buf);
    res
}

fn verify_all_six_tile_shapes_on_device(
    backend_label: &str,
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    shadow_stream: StreamHandle,
    active_stream: StreamHandle,
) {
    let header = parity_header();
    let header_hash = compute_header_hash(&header);

    // m=256, n=256, k=512, rank=128: satisfies m%128==0, n%256==0, k%128==0,
    // divides all 6 tile shapes evenly, and exercises 8 x 64 B K-chunks.
    // Matrix generation (A, B_T, root_A, root_B) is invariant to (tile_h, tile_w).
    let base_params = PearlMiningParams {
        m: 256,
        n: 256,
        k: 512,
        rank: PEARL_RANK,
        rows_pattern: 8,
        cols_pattern: 16,
    };

    let gpu_job = prepare_gpu_job(dev, lane.jobprep_module(), shadow_stream, &header, base_params)
        .unwrap_or_else(|e| panic!("[{backend_label}] prepare_gpu_job: {e}"));
    let cpu_mats = build_reference_matrices(&header, base_params)
        .unwrap_or_else(|e| panic!("build_reference_matrices: {e}"));

    assert_eq!(
        gpu_job.zero_cv_cache, cpu_mats.zero_cv_cache,
        "[{backend_label}] zero_cv_cache mismatch"
    );
    assert_eq!(
        gpu_job.root_a, cpu_mats.root_a,
        "[{backend_label}] root_a mismatch"
    );
    assert_eq!(
        gpu_job.root_b, cpu_mats.root_b,
        "[{backend_label}] root_b mismatch"
    );

    for &(tile_h, tile_w) in &ALL_SIX_TILE_SHAPES {
        let row_start = 0u32;
        let row_count = (tile_h * 2).min(base_params.m);
        let nonce_count = 64u32;

        let (nonce_base, target_be, expected_hits) = craft_exact_dual_hit_for_tile(
            &cpu_mats,
            tile_h,
            tile_w,
            row_start,
            row_count,
            nonce_count,
        );

        let t0 = Instant::now();
        let gpu_hits = launch_gemm_for_tile_shape(
            dev,
            lane,
            active_stream,
            &gpu_job,
            &target_be,
            tile_h,
            tile_w,
            row_start,
            row_count,
            nonce_base,
            nonce_count,
        )
        .unwrap_or_else(|e| panic!("[{backend_label}] GEMM slice {tile_h}x{tile_w}: {e}"));
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(
            gpu_hits.len(),
            2,
            "[{backend_label}] {tile_h}x{tile_w}: expected exactly 2 hits, got {}",
            gpu_hits.len()
        );

        let shape_params = PearlMiningParams {
            rows_pattern: tile_h,
            cols_pattern: tile_w,
            ..base_params
        };
        let protocol_qualified = shape_params.validate().is_ok();

        for rec in &gpu_hits {
            let matched = expected_hits.iter().find(|exp| {
                exp.nonce == rec.nonce
                    && exp.tile_row == rec.tile_row
                    && exp.tile_col == rec.tile_col
            });
            let exp = matched.unwrap_or_else(|| {
                panic!(
                    "[{backend_label}] {tile_h}x{tile_w}: unexpected GPU hit nonce={} tile=({},{}) digest={}",
                    rec.nonce,
                    rec.tile_row,
                    rec.tile_col,
                    hex::encode(rec.ticket_digest)
                )
            });
            assert_eq!(
                rec.ticket_digest, exp.digest,
                "[{backend_label}] {tile_h}x{tile_w}: ticket_digest mismatch at tile=({},{}) nonce={}",
                rec.tile_row, rec.tile_col, rec.nonce
            );
            assert_eq!(
                rec.sample_words, exp.sample_words,
                "[{backend_label}] {tile_h}x{tile_w}: sample_words mismatch at tile=({},{}) nonce={}",
                rec.tile_row, rec.tile_col, rec.nonce
            );

            if protocol_qualified {
                let job = ActiveJob {
                    job_generation: 1,
                    job_id: format!("parity-{tile_h}x{tile_w}"),
                    header_76b: header,
                    target_be,
                    clean_jobs: true,
                    params: shape_params,
                };
                let mats_view = JobReferenceMatrices {
                    params: shape_params,
                    k_job: cpu_mats.k_job,
                    zero_cv_cache: cpu_mats.zero_cv_cache.clone(),
                    a_mat: cpu_mats.a_mat.clone(),
                    b_t_mat: cpu_mats.b_t_mat.clone(),
                    a_leaf_cvs: cpu_mats.a_leaf_cvs.clone(),
                    b_leaf_cvs: cpu_mats.b_leaf_cvs.clone(),
                    root_a: cpu_mats.root_a,
                    root_b: cpu_mats.root_b,
                    a_levels: cpu_mats.a_levels.clone(),
                    b_levels: cpu_mats.b_levels.clone(),
                };
                let a_leaf =
                    ((rec.tile_row as u64) * (base_params.k as u64)) / (MERKLE_CHUNK_BYTES as u64);
                let b_leaf =
                    ((rec.tile_col as u64) * (base_params.k as u64)) / (MERKLE_CHUNK_BYTES as u64);
                let a_proof = gpu_job.open_a_merkle_proof(dev, a_leaf).expect("a_proof");
                let b_proof = gpu_job.open_b_merkle_proof(dev, b_leaf).expect("b_proof");
                let proof = PlainProof {
                    header_hash,
                    nonce: rec.nonce,
                    matrix_proof: MatrixMerkleProof { a_proof, b_proof },
                    checker_coords: vec![(rec.tile_row, rec.tile_col)],
                    raw_tail: Vec::new(),
                    ticket_digest: rec.ticket_digest,
                };
                verify_candidate(
                    &job,
                    &proof,
                    &VerificationContext::Materialized(&mats_view),
                    Some(&rec.sample_words),
                )
                .unwrap_or_else(|e| {
                    panic!("[{backend_label}] {tile_h}x{tile_w} verify_candidate failed: {e}")
                });
            }
        }

        eprintln!(
            "[kernel_bench_parity] {backend_label} lane={} tile={tile_h}x{tile_w} ({}x{}x{}): BIT-EXACT pow_ref PASS (2/2 hits, {:.2} ms)",
            lane.artifact_id(),
            base_params.m,
            base_params.n,
            base_params.k,
            elapsed_ms
        );
    }

    gpu_job.free_all(dev);
}

#[allow(clippy::too_many_arguments)]
fn measure_shape_throughput(
    backend_label: &str,
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    shadow_stream: StreamHandle,
    active_stream: StreamHandle,
    m: u32,
    n: u32,
    k: u32,
    tile_h: u32,
    tile_w: u32,
    nonce_count: u32,
    min_duration: Duration,
) -> (f64, f64) {
    let header = parity_header();
    let prep_params = PearlMiningParams {
        m,
        n,
        k,
        rank: PEARL_RANK,
        rows_pattern: 8,
        cols_pattern: 16,
    };
    let gpu_job = prepare_gpu_job(dev, lane.jobprep_module(), shadow_stream, &header, prep_params)
        .expect("prepare_gpu_job for benchmark");

    let func = dev
        .get_function(lane.gemm_module(), lane.gemm_symbol())
        .expect("get GEMM function");

    let target_buf = dev.alloc_device(32, 64).expect("alloc target");
    let hit_ring_cap: u32 = 16;
    let hit_ring_buf = dev
        .alloc_device((hit_ring_cap as usize) * std::mem::size_of::<HitRecord>(), 256)
        .expect("alloc hit_ring");
    let hit_count_buf = dev.alloc_device(4, 64).expect("alloc hit_count");

    dev.memcpy_htod_async(target_buf, &[0u8; 32], active_stream)
        .expect("upload zero target");
    dev.memcpy_htod_async(hit_count_buf, &0u32.to_le_bytes(), active_stream)
        .expect("zero hit_count");
    dev.stream_synchronize(active_stream).expect("sync init");

    let grid_x = n / tile_w;
    let grid_y = m / tile_h;
    let dims = LaunchDims {
        grid: [grid_x, grid_y, 1],
        block: [256, 1, 1],
    };
    let tiles_per_launch = (grid_x as u64) * (grid_y as u64);

    let launch_once = |n_base_val: u64| {
        let mut p_a = gpu_job.a_buf.ptr;
        let mut p_bt = gpu_job.b_t_buf.ptr;
        let mut p_k = gpu_job.k_job_buf.ptr;
        let mut p_ra = gpu_job.root_a_buf.ptr;
        let mut p_rb = gpu_job.root_b_buf.ptr;
        let mut p_tgt = target_buf.ptr;
        let mut m_arg = m;
        let mut n_arg = n;
        let mut k_arg = k;
        let mut rank = PEARL_RANK;
        let mut th = tile_h;
        let mut tw = tile_w;
        let mut r_start = 0u32;
        let mut r_count = m;
        let mut n_base = n_base_val;
        let mut n_count = nonce_count;
        let mut j_gen = 1u64;
        let mut p_cancel = 0u64;
        let mut exp_epoch = 0u32;
        let mut p_ring = hit_ring_buf.ptr;
        let mut p_hcnt = hit_count_buf.ptr;
        let mut ring_cap = hit_ring_cap;

        let mut args: [*mut c_void; 22] = [
            (&mut p_a as *mut u64).cast(),
            (&mut p_bt as *mut u64).cast(),
            (&mut p_k as *mut u64).cast(),
            (&mut p_ra as *mut u64).cast(),
            (&mut p_rb as *mut u64).cast(),
            (&mut p_tgt as *mut u64).cast(),
            (&mut m_arg as *mut u32).cast(),
            (&mut n_arg as *mut u32).cast(),
            (&mut k_arg as *mut u32).cast(),
            (&mut rank as *mut u32).cast(),
            (&mut th as *mut u32).cast(),
            (&mut tw as *mut u32).cast(),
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

        // SAFETY: `args` matches the exact 22-parameter GEMM slice kernel ABI and all buffers are live.
        unsafe {
            dev.launch_kernel(func, dims, 0, active_stream, &mut args)
                .expect("launch GEMM benchmark kernel");
        }
        dev.stream_synchronize(active_stream)
            .expect("sync benchmark stream");
    };

    // Warmup launch
    launch_once(0);

    let mut meter = GpuHashrateMeter::new();
    let mut iters = 0u64;
    let bench_start = Instant::now();
    while iters < 8 || bench_start.elapsed() < min_duration {
        let t_iter = Instant::now();
        launch_once((iters + 1) * (nonce_count as u64));
        let dt = t_iter.elapsed();
        meter
            .record_slice(tiles_per_launch, nonce_count as u64, dt)
            .expect("record_slice");
        iters += 1;
    }
    let total_elapsed = bench_start.elapsed().as_secs_f64();
    let total_hashes = (iters as f64) * (tiles_per_launch as f64) * (nonce_count as f64);
    let sustained_hs = total_hashes / total_elapsed;

    let gmac_per_launch = (m as f64) * (n as f64) * (k as f64) / 1.0e9;
    let sustained_gmac_s = (iters as f64) * gmac_per_launch / total_elapsed;
    let snap = meter.snapshot();

    let _ = dev.free_device(target_buf);
    let _ = dev.free_device(hit_ring_buf);
    let _ = dev.free_device(hit_count_buf);
    gpu_job.free_all(dev);

    eprintln!(
        "[kernel_bench_parity] {backend_label} BENCH {m}x{n}x{k} tile={tile_h}x{tile_w} nonces={nonce_count}: {:.1} H/s (meter={:.1} H/s, {:.2} GMAC/s, {iters} iters in {:.3}s, avg {:.2} ms/launch)",
        sustained_hs,
        snap.hashrate_instant_hs,
        sustained_gmac_s,
        total_elapsed,
        snap.avg_slice_ms
    );

    assert!(sustained_hs > 0.0, "sustained H/s must be positive");
    (sustained_hs, sustained_gmac_s)
}

fn try_run_hip<F>(mut f: F) -> bool
where
    F: FnMut(&str, &dyn GpuDevice, &dyn CompiledLane, StreamHandle, StreamHandle),
{
    let Some(bundle_path) = find_bundle("tominer-hip.prlkb") else {
        eprintln!("[kernel_bench_parity] HIP skipped: target/prlkb/tominer-hip.prlkb not found");
        return false;
    };
    let backend = match tominer_hal::hip::HipBackend::load() {
        Ok(b) => b,
        Err(HalError::DriverMissing(msg)) => {
            eprintln!("[kernel_bench_parity] HIP skipped: {msg}");
            return false;
        }
        Err(e) => panic!("unexpected HipBackend::load error: {e}"),
    };
    let devices = backend.enumerate_devices().expect("HIP enumerate_devices");
    if devices.is_empty() {
        eprintln!("[kernel_bench_parity] HIP skipped: no AMD HIP GPUs detected");
        return false;
    }
    let bundle = VerifiedBundle::from_file(&bundle_path).expect("verify tominer-hip.prlkb");
    let gpu = &devices[0];
    let label = format!("HIP:{}({})", gpu.name, gpu.arch_tag);
    let dev = backend.open_device(gpu).expect("HIP open_device");
    let active_stream = dev.create_stream(StreamPriority::High).expect("hi stream");
    let shadow_stream = dev.create_stream(StreamPriority::Low).expect("lo stream");
    let clock = dev
        .probe_loaded_clocks(active_stream)
        .unwrap_or(MemoryClockSnapshot::default());
    let lane = dev.load_lane(&bundle, clock, None).expect("HIP load_lane");

    f(&label, dev.as_ref(), lane.as_ref(), shadow_stream, active_stream);

    dev.destroy_stream(shadow_stream).expect("destroy lo");
    dev.destroy_stream(active_stream).expect("destroy hi");
    true
}

fn try_run_cuda<F>(mut f: F) -> bool
where
    F: FnMut(&str, &dyn GpuDevice, &dyn CompiledLane, StreamHandle, StreamHandle),
{
    let Some(bundle_path) = find_bundle("tominer-cuda.prlkb") else {
        eprintln!("[kernel_bench_parity] CUDA skipped: target/prlkb/tominer-cuda.prlkb not found");
        return false;
    };
    let backend = match tominer_hal::cuda::CudaBackend::load() {
        Ok(b) => b,
        Err(HalError::DriverMissing(msg)) => {
            eprintln!("[kernel_bench_parity] CUDA skipped: {msg}");
            return false;
        }
        Err(e) => panic!("unexpected CudaBackend::load error: {e}"),
    };
    let devices = backend.enumerate_devices().expect("CUDA enumerate_devices");
    if devices.is_empty() {
        eprintln!("[kernel_bench_parity] CUDA skipped: no NVIDIA CUDA GPUs detected");
        return false;
    }
    let bundle = VerifiedBundle::from_file(&bundle_path).expect("verify tominer-cuda.prlkb");
    let gpu = &devices[0];
    let label = format!("CUDA:{}({})", gpu.name, gpu.arch_tag);
    let dev = backend.open_device(gpu).expect("CUDA open_device");
    let active_stream = dev.create_stream(StreamPriority::High).expect("hi stream");
    let shadow_stream = dev.create_stream(StreamPriority::Low).expect("lo stream");
    let clock = dev
        .probe_loaded_clocks(active_stream)
        .unwrap_or(MemoryClockSnapshot::default());
    let lane = dev.load_lane(&bundle, clock, None).expect("CUDA load_lane");

    f(&label, dev.as_ref(), lane.as_ref(), shadow_stream, active_stream);

    dev.destroy_stream(shadow_stream).expect("destroy lo");
    dev.destroy_stream(active_stream).expect("destroy hi");
    true
}

#[test]
fn gpu_all_six_tile_shapes_pow_ref_parity() {
    let mut ran_any = false;
    ran_any |= try_run_hip(verify_all_six_tile_shapes_on_device);
    ran_any |= try_run_cuda(verify_all_six_tile_shapes_on_device);
    if !ran_any {
        eprintln!("[kernel_bench_parity] skipping parity test: no supported GPU + .prlkb bundle present");
    }
}

#[test]
fn gpu_sustained_throughput_benchmark() {
    let mut ran_any = false;
    let run_bench = |label: &str,
                     dev: &dyn GpuDevice,
                     lane: &dyn CompiledLane,
                     shadow_stream: StreamHandle,
                     active_stream: StreamHandle| {
        // GEMM-bound single-nonce sweep + realistic multi-nonce amortized sweep on 1024x2048x1024
        let _ = measure_shape_throughput(
            label,
            dev,
            lane,
            shadow_stream,
            active_stream,
            1024,
            2048,
            1024,
            8,
            16,
            1,
            Duration::from_millis(600),
        );
        let _ = measure_shape_throughput(
            label,
            dev,
            lane,
            shadow_stream,
            active_stream,
            1024,
            2048,
            1024,
            8,
            16,
            16,
            Duration::from_millis(600),
        );
        let _ = measure_shape_throughput(
            label,
            dev,
            lane,
            shadow_stream,
            active_stream,
            1024,
            2048,
            1024,
            16,
            16,
            1,
            Duration::from_millis(600),
        );
    };

    ran_any |= try_run_hip(run_bench);
    ran_any |= try_run_cuda(run_bench);
    if !ran_any {
        eprintln!("[kernel_bench_parity] skipping benchmark: no supported GPU + .prlkb bundle present");
    }
}

fn verify_mainnet_geometry_on_device(
    backend_label: &str,
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    shadow_stream: StreamHandle,
    active_stream: StreamHandle,
) {
    let (free_before, total_vram) = dev.free_and_total_vram().expect("free_and_total_vram");
    let min_vram_bytes = 2048u64 * 1024 * 1024;
    if free_before < min_vram_bytes {
        eprintln!(
            "[kernel_bench_parity] {backend_label} mainnet 16384x65536x8192 skipped: free VRAM {} MiB < 2048 MiB",
            free_before / (1024 * 1024)
        );
        return;
    }

    let params = PearlMiningParams::default_arch();
    let header = parity_header();
    let k_job = derive_job_key(&header);
    let expected_zero_cvs = compute_zero_cv_cache(&k_job);

    let t_prep = Instant::now();
    let gpu_job = prepare_gpu_job(dev, lane.jobprep_module(), shadow_stream, &header, params)
        .unwrap_or_else(|e| panic!("[{backend_label}] mainnet prepare_gpu_job: {e}"));
    let prep_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

    let (free_after_prep, _) = dev.free_and_total_vram().expect("free_and_total_vram after prep");
    let vram_used_mib = free_before.saturating_sub(free_after_prep) / (1024 * 1024);

    assert_eq!(
        gpu_job.zero_cv_cache, expected_zero_cvs,
        "[{backend_label}] mainnet zero_cv_cache mismatch"
    );

    // Verify deterministic GPU Merkle leaf openings (`A` leaf 0 and `B_T` last leaf) on mainnet job.
    let a_proof = gpu_job
        .open_a_merkle_proof(dev, 0)
        .expect("mainnet open_a_merkle_proof(0)");
    verify_merkle_proof(&k_job, &a_proof, "A").expect("mainnet A Merkle leaf 0 verification");

    let last_b_leaf = ((params.n as u64) * (params.k as u64) / (MERKLE_CHUNK_BYTES as u64)) - 1;
    let b_proof = gpu_job
        .open_b_merkle_proof(dev, last_b_leaf)
        .expect("mainnet open_b_merkle_proof(last)");
    verify_merkle_proof(&k_job, &b_proof, "B").expect("mainnet B Merkle last leaf verification");

    let geom = to_hal_geometry(&params);
    let tile_cfg = lane.default_tile_config(&geom);
    let mut slice_rows = tile_cfg
        .slice_rows
        .max(params.rows_pattern)
        .min(params.m);
    slice_rows = (slice_rows / params.rows_pattern) * params.rows_pattern;
    if slice_rows == 0 {
        slice_rows = params.rows_pattern;
    }
    let nonce_count = 4u32;
    let tiles_per_slice = ((slice_rows / params.rows_pattern) as u64)
        * ((params.n / params.cols_pattern) as u64);

    // Impossible target so all 4 slices complete predictably while exercising full mainnet kernels;
    // also spot-verify any hit via CPU on-demand `compute_tile_c` if an easier target were used.
    let impossible_target = [0u8; 32];
    let mut exec = SliceExecutor::new(dev, lane).expect("SliceExecutor::new");

    // Warmup slice
    let _ = exec
        .execute_slice(
            dev,
            active_stream,
            &gpu_job,
            &impossible_target,
            0,
            slice_rows,
            0,
            nonce_count,
            1,
            0,
            None,
            0,
        )
        .expect("mainnet warmup slice");

    let mut meter = GpuHashrateMeter::new();
    let t_slices = Instant::now();
    for s in 0..4u32 {
        let row_start = ((s * slice_rows) % params.m) as u32;
        let actual_rows = slice_rows.min(params.m - row_start);
        let actual_tiles = ((actual_rows / params.rows_pattern) as u64)
            * ((params.n / params.cols_pattern) as u64);
        let t0 = Instant::now();
        let hits = exec
            .execute_slice(
                dev,
                active_stream,
                &gpu_job,
                &impossible_target,
                row_start,
                actual_rows,
                ((s as u64) + 1) * (nonce_count as u64),
                nonce_count,
                1,
                0,
                None,
                0,
            )
            .expect("mainnet slice execution");
        assert!(hits.is_empty(), "zero-target slice should emit 0 hits");
        meter
            .record_slice(actual_tiles, nonce_count as u64, t0.elapsed())
            .expect("record mainnet slice");
    }
    let slices_elapsed = t_slices.elapsed().as_secs_f64();
    let total_hashes = 4.0 * (tiles_per_slice as f64) * (nonce_count as f64);
    let mainnet_hs = total_hashes / slices_elapsed;
    let snap = meter.snapshot();

    exec.free_all(dev);
    gpu_job.free_all(dev);

    eprintln!(
        "[kernel_bench_parity] {backend_label} MAINNET 16384x65536x8192: jobprep={prep_ms:.1}ms, vram_delta={vram_used_mib}MiB (total={}MiB), slice_rows={slice_rows} nonces={nonce_count}: {:.1} H/s (meter={:.1} H/s, avg {:.2} ms/slice)",
        total_vram / (1024 * 1024),
        mainnet_hs,
        snap.hashrate_instant_hs,
        snap.avg_slice_ms
    );
    assert!(mainnet_hs > 0.0);
}

#[test]
fn gpu_mainnet_16384x65536x8192_smoke() {
    let mut ran_any = false;
    ran_any |= try_run_hip(verify_mainnet_geometry_on_device);
    ran_any |= try_run_cuda(verify_mainnet_geometry_on_device);
    if !ran_any {
        eprintln!(
            "[kernel_bench_parity] skipping mainnet 16384x65536x8192 smoke: no supported GPU + .prlkb bundle present"
        );
    }
}
