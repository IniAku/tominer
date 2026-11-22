//! GPU NoisyGEMM bit-exact `pow_ref` parity across all 6 tile shapes
//! (`16x16`, `8x16`, `8x32`, `2x64`, `1x256`, `256x1`) and sustained throughput benchmark
//! on available GPU hardware (AMD HIP on local RX 6700 XT, NVIDIA CUDA when present;
//! self-skips cleanly if neither driver/bundle is available).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use tominer_core::protocol::{ActiveJob, PearlMiningParams};
use tominer_hal::{
    CompiledLane, ComputeBackend, GpuDevice, HalError, StreamHandle, StreamPriority,
    VerifiedBundle,
};
use tominer_pearl::{
    compute_zero_cv_cache, craft_dual_hit_target, derive_job_key, prepare_gpu_job_with_version,
    verify_merkle_proof, verify_plain_proof, GpuHashrateMeter, MiningConfiguration,
    PreparedGpuJob, SliceExecutor, PEARL_RANK,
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
    h[..4].copy_from_slice(&0x2000_0000u32.to_le_bytes());
    for (i, b) in h[4..].iter_mut().enumerate() {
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

fn verify_all_six_tile_shapes_on_device(
    backend_label: &str,
    dev: &dyn GpuDevice,
    lane: &dyn CompiledLane,
    shadow_stream: StreamHandle,
    active_stream: StreamHandle,
) {
    let header = parity_header();
    let mut exec = SliceExecutor::new(dev, lane).expect("SliceExecutor::new");

    for &(tile_h, tile_w) in &ALL_SIX_TILE_SHAPES {
        let params = PearlMiningParams {
            m: 257, // search_m = 256 -> divisible by 16, 8, 2, 1, and 256
            n: 256,
            k: 2048,
            rank: PEARL_RANK,
            rows_pattern: tile_h,
            cols_pattern: tile_w,
        };
        let search_m = params.search_m();

        let gpu_job: PreparedGpuJob = prepare_gpu_job_with_version(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &header,
            params,
            3,
        )
        .unwrap_or_else(|e| panic!("[{backend_label}] prepare_gpu_job {tile_h}x{tile_w}: {e}"));

        let cfg = MiningConfiguration::from_params(&params).unwrap();
        let k_job = derive_job_key(&header, &cfg);
        assert_eq!(
            gpu_job.zero_cv_cache,
            compute_zero_cv_cache(&k_job),
            "[{backend_label}] zero_cv_cache mismatch"
        );

        let row_start = 0u32;
        let row_count = (tile_h * 2).min(search_m);
        let nonces = [1u64, 2u64];
        let (target_be, expected_hits) =
            craft_dual_hit_target(&header, params, 3, row_start, row_count, nonces)
                .unwrap_or_else(|e| panic!("[{backend_label}] craft_dual_hit {tile_h}x{tile_w}: {e}"));

        let t0 = Instant::now();
        let mut gpu_hits = Vec::new();
        for &nonce in &nonces {
            gpu_job
                .prepare_nonce_on_stream(dev, lane.jobprep_module(), active_stream, nonce, 3)
                .expect("prepare_nonce_on_stream");
            dev.stream_synchronize(active_stream).unwrap();
            let mut slice_hits = exec
                .execute_slice(
                    dev,
                    active_stream,
                    &gpu_job,
                    &target_be,
                    row_start,
                    row_count,
                    nonce,
                    1,
                    0,
                    0,
                )
                .unwrap_or_else(|e| panic!("[{backend_label}] GEMM slice {tile_h}x{tile_w}: {e}"));
            gpu_hits.append(&mut slice_hits);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(
            gpu_hits.len(),
            2,
            "[{backend_label}] {tile_h}x{tile_w}: expected exactly 2 hits, got {}",
            gpu_hits.len()
        );

        let verify_job = ActiveJob {
            job_generation: 1,
            job_id: format!("parity-{tile_h}x{tile_w}"),
            header_76b: header,
            target_be,
            clean_jobs: true,
            cert_version: 3,
            height: Some(1),
            diff: Some(1.0),
            params,
        };

        for rec in &gpu_hits {
            let exp = expected_hits
                .iter()
                .find(|exp| {
                    exp.nonce == rec.nonce
                        && exp.tile_row == rec.tile_row
                        && exp.tile_col == rec.tile_col
                })
                .unwrap_or_else(|| {
                    panic!(
                        "[{backend_label}] {tile_h}x{tile_w}: unexpected GPU hit nonce={} tile=({},{}) digest={}",
                        rec.nonce,
                        rec.tile_row,
                        rec.tile_col,
                        hex::encode(rec.ticket_digest)
                    )
                });
            assert_eq!(rec.ticket_digest, exp.hash_jackpot);
            assert_eq!(rec.sample_words, exp.sample_words);

            let proof = gpu_job
                .open_plain_proof(rec.nonce, rec.tile_row, rec.tile_col)
                .expect("open_plain_proof");
            verify_plain_proof(&verify_job, &proof, Some(&rec.sample_words)).unwrap_or_else(|e| {
                panic!("[{backend_label}] {tile_h}x{tile_w} verify_plain_proof failed: {e}")
            });
        }

        eprintln!(
            "[kernel_bench_parity] {backend_label} lane={} tile={tile_h}x{tile_w} ({search_m}x{}x{}): BIT-EXACT pow_ref PASS (2/2 hits, {elapsed_ms:.2} ms)",
            lane.artifact_id(),
            params.n,
            params.k,
        );
        gpu_job.free_all(dev);
    }

    exec.free_all(dev);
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
    min_duration: Duration,
) -> f64 {
    let header = parity_header();
    let params = PearlMiningParams {
        m,
        n,
        k,
        rank: PEARL_RANK,
        rows_pattern: tile_h,
        cols_pattern: tile_w,
    };
    let search_m = params.search_m();
    let gpu_job = prepare_gpu_job_with_version(
        dev,
        lane.jobprep_module(),
        shadow_stream,
        &header,
        params,
        3,
    )
    .expect("prepare_gpu_job for benchmark");
    let mut exec = SliceExecutor::new(dev, lane).expect("SliceExecutor::new");

    let zero_target = [0u8; 32];
    gpu_job
        .prepare_nonce_on_stream(dev, lane.jobprep_module(), active_stream, 1, 3)
        .expect("prepare_nonce warmup");
    dev.stream_synchronize(active_stream).unwrap();
    let _ = exec
        .execute_slice(
            dev,
            active_stream,
            &gpu_job,
            &zero_target,
            0,
            search_m,
            1,
            1,
            0,
            0,
        )
        .expect("warmup");

    let tiles = ((search_m / tile_h) as u64) * ((n / tile_w) as u64);
    let macs_per_tile = (tile_h as u64) * (tile_w as u64) * (k as u64);
    let mut meter = GpuHashrateMeter::new();
    let mut iters = 0u64;
    let start = Instant::now();
    while iters < 8 || start.elapsed() < min_duration {
        let nonce = iters + 2;
        let t_iter = Instant::now();
        gpu_job
            .prepare_nonce_on_stream(dev, lane.jobprep_module(), active_stream, nonce, 3)
            .expect("prepare_nonce");
        exec.launch_slice_async(
            dev,
            active_stream,
            &gpu_job,
            &zero_target,
            0,
            search_m,
            nonce,
            1,
            0,
            0,
        )
        .expect("launch_slice_async");
        dev.stream_synchronize(active_stream).unwrap();
        let dt = t_iter.elapsed();
        meter.record_slice(tiles, macs_per_tile, dt).unwrap();
        iters += 1;
    }
    let total_elapsed = start.elapsed().as_secs_f64();
    let total_macs = (iters as f64) * (tiles as f64) * (macs_per_tile as f64);
    let sustained_ths = total_macs / total_elapsed / 1.0e12;
    let snap = meter.snapshot();

    exec.free_all(dev);
    gpu_job.free_all(dev);

    eprintln!(
        "[kernel_bench_parity] {backend_label} BENCH {search_m}x{n}x{k} tile={tile_h}x{tile_w}: {sustained_ths:.2} TH/s (meter={:.2} TH/s, {iters} nonces in {total_elapsed:.3}s, avg {:.2} ms/nonce)",
        snap.hashrate_instant_hs / 1.0e12,
        snap.avg_slice_ms
    );

    assert!(sustained_ths > 0.0);
    sustained_ths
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
        return false;
    }
    let bundle = VerifiedBundle::from_file(&bundle_path).expect("verify tominer-hip.prlkb");
    let gpu = &devices[0];
    let label = format!("HIP:{}({})", gpu.name, gpu.arch_tag);
    let dev = backend.open_device(gpu).expect("HIP open_device");
    let active_stream = dev.create_stream(StreamPriority::High).expect("hi stream");
    let shadow_stream = dev.create_stream(StreamPriority::Low).expect("lo stream");
    let clock = dev.probe_loaded_clocks(active_stream).unwrap_or_default();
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
        return false;
    }
    let bundle = VerifiedBundle::from_file(&bundle_path).expect("verify tominer-cuda.prlkb");
    let gpu = &devices[0];
    let label = format!("CUDA:{}({})", gpu.name, gpu.arch_tag);
    let dev = backend.open_device(gpu).expect("CUDA open_device");
    let active_stream = dev.create_stream(StreamPriority::High).expect("hi stream");
    let shadow_stream = dev.create_stream(StreamPriority::Low).expect("lo stream");
    let clock = dev.probe_loaded_clocks(active_stream).unwrap_or_default();
    let lane = dev.load_lane(&bundle, clock, None).expect("CUDA load_lane");

    f(&label, dev.as_ref(), lane.as_ref(), shadow_stream, active_stream);

    dev.destroy_stream(shadow_stream).expect("destroy lo");
    dev.destroy_stream(active_stream).expect("destroy hi");
    true
}

static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn gpu_all_six_tile_shapes_pow_ref_parity() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran_any = false;
    ran_any |= try_run_hip(verify_all_six_tile_shapes_on_device);
    ran_any |= try_run_cuda(verify_all_six_tile_shapes_on_device);
    if !ran_any {
        eprintln!("[kernel_bench_parity] skipping parity test: no supported GPU + .prlkb bundle");
    }
}

#[test]
fn gpu_sustained_throughput_and_mainnet_default_arch_benchmark() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran_any = false;
    let run_bench = |label: &str,
                     dev: &dyn GpuDevice,
                     lane: &dyn CompiledLane,
                     shadow_stream: StreamHandle,
                     active_stream: StreamHandle| {
        let ths = measure_shape_throughput(
            label,
            dev,
            lane,
            shadow_stream,
            active_stream,
            4097,
            32768,
            4096,
            16,
            16,
            Duration::from_millis(1200),
        );
        // Quick Merkle verification on mainnet 4097x32768x4096
        let params = PearlMiningParams::default_arch();
        let header = parity_header();
        let gpu_job = prepare_gpu_job_with_version(
            dev,
            lane.jobprep_module(),
            shadow_stream,
            &header,
            params,
            3,
        )
        .expect("prepare mainnet job");
        let cfg = MiningConfiguration::from_params(&params).unwrap();
        let k_job = derive_job_key(&header, &cfg);
        let proof = gpu_job.open_plain_proof(42, 0, 0).expect("open_plain_proof");
        verify_merkle_proof(&k_job, &proof.a.proof, "A").unwrap();
        verify_merkle_proof(&k_job, &proof.bt.proof, "B").unwrap();
        gpu_job.free_all(dev);
        assert!(ths > 0.0);
    };

    ran_any |= try_run_hip(run_bench);
    ran_any |= try_run_cuda(run_bench);
    if !ran_any {
        eprintln!("[kernel_bench_parity] skipping mainnet benchmark: no supported GPU + .prlkb bundle");
    }
}
