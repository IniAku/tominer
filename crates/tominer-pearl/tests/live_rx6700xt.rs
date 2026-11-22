//! Live AMD Radeon RX 6700 XT (`gfx1031`) end-to-end M1 validation test.
//!
//! Executes directly on the local RX 6700 XT (`/dev/kfd` + `/opt/rocm/lib/libamdhip64.so` +
//! `target/prlkb/tominer-hip.prlkb`), verifying:
//! 1. `VerifiedBundle::from_file("target/prlkb/tominer-hip.prlkb")` integrity.
//! 2. Test 1 (GPU Merkle) + Test 2 (Dual-Hit `v_dot4_i32_i8`) on exact `gfx1031` lane.
//! 3. Test 3 (Extended Qualification: `8x16`, `8x32`, `2x64` + cooperative `cancel_epoch` probe)
//!    on `gfx10-3-generic` lane -> 100% bit-exact CPU `pow_ref` parity.
//! 4. 4-pass `vram_check` HSACO (`64 MiB` test budget) -> `0` bad slabs.
//! 5. `pearl.challenge` (`difficulty=16`) solved on RX 6700 XT -> verified by CPU `blake3`.
//! 6. Live RX 6700 XT mining against an in-process loopback mock Pearl Stratum v2 server:
//!    at least 2 real RX 6700 XT `pow_ref`-verified `PlainProof` shares accepted, 0 rejected,
//!    0 `comgr` cache files created, and 0 `libOpenCL`/`rusticl` mapped in `/proc/self/maps`.

#![cfg(target_os = "linux")]

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tominer_core::protocol::{
    ActiveJob, ChallengeTask, MatrixMerkleProof, PoolIdentity, PoolUri, ProofEncoding,
};
use tominer_hal::hip::HipBackend;
use tominer_hal::{
    resolve_role_entry, BundleRole, ComputeBackend, DeviceBuf, GpuDevice, HalError, LaneProfile,
    LaunchDims, MemoryClockSnapshot, StreamPriority, VerifiedBundle,
};
use tominer_pearl::{
    build_reference_matrices, compute_header_hash, decode_plain_proof_wire,
    launch_gemm_slice_and_collect_hits, prepare_gpu_job, run_startup_selftest, verify_candidate,
    verify_challenge_solution_cpu, CandidateHit, FrozenNonceFrame, GpuChallengeRunner,
    GpuHashrateMeter, NoncePartition, ProofWorker, ProofWorkerConfig, ProofWorkerEvent,
    QualifiedProfile, SelfTestFaultInjection, VerificationContext, MERKLE_CHUNK_BYTES,
};
use tominer_stratum::{PoolManager, PoolManagerConfig};

fn find_hip_bundle() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_bundle = manifest_dir
        .join("../..")
        .join("target/prlkb/tominer-hip.prlkb");
    if workspace_bundle.is_file() {
        return Some(workspace_bundle);
    }
    let cwd_bundle = PathBuf::from("target/prlkb/tominer-hip.prlkb");
    if cwd_bundle.is_file() {
        return Some(cwd_bundle);
    }
    None
}

#[test]
fn live_rx6700xt_full_m1_validation_and_mock_pool_mining() {
    // Isolate XDG_CACHE_HOME before loading HIP to prove zero `comgr` runtime JIT cache files.
    let cache_dir = tempfile::tempdir().expect("temp XDG_CACHE_HOME");
    std::env::set_var("XDG_CACHE_HOME", cache_dir.path());

    let Some(bundle_path) = find_hip_bundle() else {
        eprintln!("skipping live_rx6700xt: target/prlkb/tominer-hip.prlkb not present");
        return;
    };

    let backend = match HipBackend::load() {
        Ok(b) => b,
        Err(HalError::DriverMissing(msg)) => {
            eprintln!("skipping live_rx6700xt: {msg}");
            return;
        }
        Err(e) => panic!("unexpected HipBackend::load error: {e}"),
    };

    let devices = backend.enumerate_devices().expect("enumerate_devices");
    if devices.is_empty() {
        eprintln!("skipping live_rx6700xt: no AMD HIP GPUs present");
        return;
    }

    let gpu = &devices[0];
    eprintln!(
        "[live_rx6700xt] GPU 0: {} ({}, {}, {} CUs, {} MiB VRAM)",
        gpu.name,
        gpu.pci_bdf,
        gpu.arch_tag,
        gpu.compute_units,
        gpu.total_vram_bytes / (1024 * 1024)
    );

    // 1. Verify .prlkb bundle
    let bundle = VerifiedBundle::from_file(&bundle_path).expect("VerifiedBundle::from_file");
    assert!(!bundle.entries().is_empty());
    eprintln!(
        "[live_rx6700xt] Step 1 PASS: verified {} ({} entries)",
        bundle_path.display(),
        bundle.entries().len()
    );

    let dev = backend.open_device(gpu).expect("open_device");
    let active_stream = dev.create_stream(StreamPriority::High).expect("hi stream");
    let shadow_stream = dev.create_stream(StreamPriority::Low).expect("lo stream");
    let clock = dev
        .probe_loaded_clocks(active_stream)
        .unwrap_or(MemoryClockSnapshot::default());

    // Capture baseline ROCclr init cache count BEFORE loading any .prlkb HSACO module.
    let baseline_comgr_files = collect_files_recursive(cache_dir.path());

    // 2a. Exact gfx1031 lane: Test 1 (GPU Merkle) + Test 2 (Dual-Hit v_dot4_i32_i8)
    let t0 = Instant::now();
    let exact_lane = dev
        .load_lane(&bundle, clock, None)
        .expect("load exact gfx1031 lane");
    assert!(!exact_lane.requires_extended_selftest());
    let exact_report = run_startup_selftest(
        dev.as_ref(),
        exact_lane.as_ref(),
        shadow_stream,
        active_stream,
        SelfTestFaultInjection::None,
    )
    .expect("exact gfx1031 startup self-test MUST pass bit-for-bit");
    assert_eq!(exact_report.merkle_leaves_verified, 8);
    assert_eq!(exact_report.dual_hits_found, 2);
    eprintln!(
        "[live_rx6700xt] Step 2a PASS: lane={} leaves={} dual_hits={} ({:.1} ms)",
        exact_report.artifact_id,
        exact_report.merkle_leaves_verified,
        exact_report.dual_hits_found,
        t0.elapsed().as_secs_f64() * 1000.0
    );

    // 2b. Generic gfx10-3-generic lane: Test 3 (Extended 8x16, 8x32, 2x64 + cancel_epoch probe)
    let t1 = Instant::now();
    let generic_lane = dev
        .load_lane(&bundle, clock, Some(LaneProfile::GenericIsaFallback))
        .expect("load gfx10-3-generic lane");
    assert!(generic_lane.requires_extended_selftest());
    let ext_report = run_startup_selftest(
        dev.as_ref(),
        generic_lane.as_ref(),
        shadow_stream,
        active_stream,
        SelfTestFaultInjection::None,
    )
    .expect("gfx10-3-generic extended qualification MUST pass bit-for-bit");
    assert!(ext_report.extended_executed);
    assert_eq!(ext_report.geometries_verified, 4);
    assert!(ext_report.cancel_probe_ms.unwrap() <= 250);
    eprintln!(
        "[live_rx6700xt] Step 2b PASS: lane={} geometries={} cancel_probe={} ms ({:.1} ms total)",
        ext_report.artifact_id,
        ext_report.geometries_verified,
        ext_report.cancel_probe_ms.unwrap(),
        t1.elapsed().as_secs_f64() * 1000.0
    );

    // 3. 4-pass vram_check HSACO on RX 6700 XT (4 x 16 MiB = 64 MiB fast budget)
    let t2 = Instant::now();
    let bad_slabs = run_4pass_vram_check_hsaco(dev.as_ref(), &bundle, active_stream, 4, 16);
    assert_eq!(bad_slabs, 0, "expected 0 bad VRAM slabs on healthy RX 6700 XT");
    eprintln!(
        "[live_rx6700xt] Step 3 PASS: 4-pass vram_check HSACO 64 MiB -> 0 bad slabs ({:.1} ms)",
        t2.elapsed().as_secs_f64() * 1000.0
    );

    // 4. pearl.challenge (difficulty=16) solved on RX 6700 XT -> verified by CPU blake3
    let t3 = Instant::now();
    let challenge_runner = GpuChallengeRunner::new();
    let task = ChallengeTask::new(
        1,
        "deadbeefcafebabe0123456789abcdef00112233445566778899aabbccddeeff",
        16,
    )
    .expect("challenge task");
    let cancel = CancellationToken::new();
    let sol = challenge_runner
        .solve_on_gpu(
            dev.as_ref(),
            exact_lane.challenge_module(),
            active_stream,
            &task,
            &cancel,
        )
        .expect("GPU challenge solve")
        .expect("challenge solution");
    verify_challenge_solution_cpu(&task.seed_bytes, sol.nonce, task.difficulty)
        .expect("CPU blake3 verifies GPU challenge solution");
    eprintln!(
        "[live_rx6700xt] Step 4 PASS: pearl.challenge diff=16 nonce={} hash={} ({:.1} ms)",
        sol.nonce,
        &sol.hash_hex[..16],
        t3.elapsed().as_secs_f64() * 1000.0
    );

    // 5. Live RX 6700 XT mining against in-process loopback mock Pearl Stratum v2 server
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    let (accepted, rejected, live_hs) = rt.block_on(run_live_mock_pool_mining(
        dev.as_ref(),
        exact_lane.as_ref(),
        shadow_stream,
        active_stream,
    ));
    assert!(
        accepted >= 2,
        "expected >= 2 real RX 6700 XT pow_ref-verified shares accepted, got {accepted}"
    );
    assert_eq!(rejected, 0, "expected 0 rejected shares");
    eprintln!(
        "[live_rx6700xt] Step 5 PASS: live Stratum v2 mock pool accepted={accepted} rejected={rejected} rate={live_hs:.1} tiles/s"
    );

    // Cleanup GPU streams
    dev.destroy_stream(shadow_stream).expect("destroy lo");
    dev.destroy_stream(active_stream).expect("destroy hi");

    // 6. Assert 0 new comgr/llvmcache JIT files created by loading/running .prlkb HSACOs
    //    and 0 OpenCL/Rusticl shared objects mapped in /proc/self/maps.
    let final_cache_files = collect_files_recursive(cache_dir.path());
    let new_comgr_files: Vec<&PathBuf> = final_cache_files
        .iter()
        .filter(|p| !baseline_comgr_files.contains(p))
        .filter(|p| {
            let s = p.to_string_lossy();
            s.contains("comgr") || s.contains("llvmcache")
        })
        .collect();
    assert!(
        new_comgr_files.is_empty(),
        "expected 0 comgr/llvmcache JIT files from .prlkb HSACO loads (baseline={}), found new: {new_comgr_files:?}",
        baseline_comgr_files.len()
    );

    let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    assert!(
        !maps.contains("libOpenCL") && !maps.contains("rusticl"),
        "libOpenCL / Mesa Rusticl must NEVER be mapped into process memory"
    );
    eprintln!(
        "[live_rx6700xt] Step 6 PASS: 0 new comgr JIT files from HSACO modules (rocclr baseline={}), 0 libOpenCL/rusticl in /proc/self/maps",
        baseline_comgr_files.len()
    );
}

fn run_4pass_vram_check_hsaco(
    dev: &dyn GpuDevice,
    bundle: &VerifiedBundle,
    stream: tominer_hal::StreamHandle,
    slab_count: usize,
    slab_mib: usize,
) -> u32 {
    let (_, bytes, _) = resolve_role_entry(bundle, dev.identity(), BundleRole::VramCheck)
        .expect("vram_check entry in bundle");
    let module = dev.load_module_bytes(bytes).expect("load vram_check HSACO");
    let fn_write = dev
        .get_function(module, "prl_vram_check_write")
        .expect("prl_vram_check_write");
    let fn_verify = dev
        .get_function(module, "prl_vram_check_verify")
        .expect("prl_vram_check_verify");

    let slab_bytes = slab_mib * 1024 * 1024;
    let slabs: Vec<DeviceBuf> = (0..slab_count)
        .map(|_| dev.alloc_device(slab_bytes, 4096).expect("alloc slab"))
        .collect();
    let flags_buf = dev.alloc_device(slab_count * 4, 64).expect("alloc flags");
    let zero_flags = vec![0u8; slab_count * 4];
    dev.memcpy_htod_async(flags_buf, &zero_flags, stream)
        .expect("zero flags");

    for pass in 0..4u32 {
        let mut word_base = 0u64;
        for slab in &slabs {
            let mut p_slab = slab.ptr;
            let mut n_words = (slab.bytes / 4) as u64;
            let mut pass_idx = pass;
            let mut g_base = word_base;
            let mut args: [*mut c_void; 4] = [
                (&mut p_slab as *mut u64).cast(),
                (&mut n_words as *mut u64).cast(),
                (&mut pass_idx as *mut u32).cast(),
                (&mut g_base as *mut u64).cast(),
            ];
            let grid_x = (n_words.div_ceil(256).min(65_535)) as u32;
            // SAFETY: `args` matches `prl_vram_check_write(uint32_t*, uint64_t, uint32_t, uint64_t)`.
            unsafe {
                dev.launch_kernel(fn_write, LaunchDims::linear(grid_x, 256), 0, stream, &mut args)
                    .expect("launch vram_check_write");
            }
            word_base += n_words;
        }
        dev.stream_synchronize(stream).expect("sync write");

        word_base = 0;
        for (idx, slab) in slabs.iter().enumerate() {
            let mut p_slab = slab.ptr;
            let mut n_words = (slab.bytes / 4) as u64;
            let mut pass_idx = pass;
            let mut g_base = word_base;
            let mut p_flags = flags_buf.ptr;
            let mut slab_idx = idx as u32;
            let mut args: [*mut c_void; 6] = [
                (&mut p_slab as *mut u64).cast(),
                (&mut n_words as *mut u64).cast(),
                (&mut pass_idx as *mut u32).cast(),
                (&mut g_base as *mut u64).cast(),
                (&mut p_flags as *mut u64).cast(),
                (&mut slab_idx as *mut u32).cast(),
            ];
            let grid_x = (n_words.div_ceil(256).min(65_535)) as u32;
            // SAFETY: `args` matches `prl_vram_check_verify(const uint32_t*, uint64_t, uint32_t, uint64_t, uint32_t*, uint32_t)`.
            unsafe {
                dev.launch_kernel(fn_verify, LaunchDims::linear(grid_x, 256), 0, stream, &mut args)
                    .expect("launch vram_check_verify");
            }
            word_base += n_words;
        }
        dev.stream_synchronize(stream).expect("sync verify");
    }

    let mut raw_flags = vec![0u8; slab_count * 4];
    dev.memcpy_dtoh(&mut raw_flags, flags_buf)
        .expect("read flags");
    let bad_count = raw_flags
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .filter(|&e| e > 0)
        .count() as u32;

    let _ = dev.free_device(flags_buf);
    for slab in slabs {
        let _ = dev.free_device(slab);
    }
    let _ = dev.unload_module(module);
    bad_count
}

async fn run_live_mock_pool_mining(
    dev: &dyn GpuDevice,
    lane: &dyn tominer_hal::CompiledLane,
    shadow_stream: tominer_hal::StreamHandle,
    active_stream: tominer_hal::StreamHandle,
) -> (usize, usize, f64) {
    let params = QualifiedProfile::SelfTestCompact.params();
    let mut header = [0u8; 76];
    for (i, b) in header.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(17).wrapping_add(5);
    }
    // Easy target (1-in-256 tiles) so RX 6700 XT finds multiple real pow_ref-verified shares fast.
    let mut target_be = [0xffu8; 32];
    target_be[0] = 0x00;
    target_be[1] = 0xff;

    let ref_mats = Arc::new(build_reference_matrices(&header, params).expect("ref mats"));
    let verify_job = Arc::new(ActiveJob {
        job_generation: 1,
        job_id: "mock-live-1".into(),
        header_76b: header,
        target_be,
        clean_jobs: true,
        params,
    });

    let accepted = Arc::new(AtomicUsize::new(0));
    let rejected = Arc::new(AtomicUsize::new(0));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock pool");
    let addr = listener.local_addr().expect("local_addr");

    let srv_acc = Arc::clone(&accepted);
    let srv_rej = Arc::clone(&rejected);
    let srv_mats = Arc::clone(&ref_mats);
    let srv_job = Arc::clone(&verify_job);
    let header_hex = hex::encode(header);
    let target_hex = hex::encode(target_be);

    let server_task = tokio::spawn(async move {
        let Ok((socket, _)) = listener.accept().await else {
            return;
        };
        let (rd, mut wr) = socket.into_split();
        let mut lines = BufReader::new(rd).lines();

        while let Ok(Some(line)) = lines.next_line().await {
            let id = extract_json_u64(&line, "\"id\":").unwrap_or(1);
            if line.contains("\"mining.authorize\"") {
                let resp = format!(
                    "{{\"id\":{id},\"result\":{{\"authorized\":true,\"type\":\"v2\",\"encoding\":\"zstd\"}},\"error\":null}}\n"
                );
                let _ = wr.write_all(resp.as_bytes()).await;

                let set_params = format!(
                    "{{\"id\":null,\"method\":\"pearl.set_mining_params\",\"params\":{{\"m\":{},\"n\":{},\"k\":{},\"rank\":{},\"rows_pattern\":{},\"cols_pattern\":{}}}}}\n",
                    params.m, params.n, params.k, params.rank, params.rows_pattern, params.cols_pattern
                );
                let _ = wr.write_all(set_params.as_bytes()).await;

                let notify = format!(
                    "{{\"id\":null,\"method\":\"mining.notify\",\"params\":{{\"job_id\":\"mock-live-1\",\"header\":\"{header_hex}\",\"target\":\"{target_hex}\",\"clean_jobs\":true}}}}\n"
                );
                let _ = wr.write_all(notify.as_bytes()).await;
                let _ = wr.flush().await;
            } else if line.contains("\"mining.submit\"") {
                let b64 = extract_json_str(&line, "\"plain_proof\":\"").unwrap_or_default();
                let ok = decode_plain_proof_wire(&b64, ProofEncoding::Zstd)
                    .ok()
                    .and_then(|proof| {
                        verify_candidate(
                            &srv_job,
                            &proof,
                            &VerificationContext::Materialized(&srv_mats),
                            None,
                        )
                        .ok()
                    })
                    .is_some();
                if ok {
                    srv_acc.fetch_add(1, Ordering::SeqCst);
                } else {
                    srv_rej.fetch_add(1, Ordering::SeqCst);
                }
                let resp = format!("{{\"id\":{id},\"result\":{ok},\"error\":null}}\n");
                let _ = wr.write_all(resp.as_bytes()).await;
                let _ = wr.flush().await;
            }
        }
    });

    let uri = PoolUri::parse(&format!("stratum+tcp://{addr}")).unwrap();
    let ident = PoolIdentity::resolve("prl1qrx6700xt", Some("rig0")).unwrap();
    let pm_cfg = PoolManagerConfig::new(vec![uri], ident, "x");
    let (pool_handle, pool_task) = PoolManager::spawn(pm_cfg).expect("PoolManager::spawn");

    // Wait for mock pool's ActiveJob
    let mut job_rx = pool_handle.job_receiver();
    let job = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Some(j) = job_rx.borrow().clone() {
                return j;
            }
            let _ = job_rx.changed().await;
        }
    })
    .await
    .expect("received job from mock pool");

    assert_eq!(job.params, params);

    // Wire ProofWorker -> PoolManagerHandle::submit_share
    let current_gen = Arc::new(AtomicU64::new(job.job_generation));
    let submitted_ok = Arc::new(AtomicBool::new(false));
    let pool_for_pw = pool_handle.clone();
    let sub_flag = Arc::clone(&submitted_ok);
    let proof_worker = ProofWorker::spawn(
        ProofWorkerConfig::default(),
        current_gen,
        move |ev| {
            if let ProofWorkerEvent::Verified(share) = ev {
                if pool_for_pw.submit_share(*share).is_ok() {
                    sub_flag.store(true, Ordering::Release);
                }
            }
        },
    )
    .expect("spawn ProofWorker");

    // Prepare GPU job & mine slices on live RX 6700 XT until >= 2 shares accepted by mock pool
    let gpu_job = prepare_gpu_job(
        dev,
        lane.jobprep_module(),
        shadow_stream,
        &job.header_76b,
        job.params,
    )
    .expect("GPU jobprep");

    let frame = Arc::new(FrozenNonceFrame {
        job_generation: job.job_generation,
        job_id: job.job_id.clone(),
        header_hash: compute_header_hash(&job.header_76b),
        params: job.params,
        root_a: gpu_job.root_a,
        root_b: gpu_job.root_b,
    });
    let zero_cache = Arc::new(gpu_job.zero_cv_cache.clone());
    let pci_bus_id = dev.identity().pci_bdf.to_pci_bus_id();
    let mut nonce_part = NoncePartition::new(0, 0, 0x42);
    let mut meter = GpuHashrateMeter::new();
    let job_arc = Arc::new(job.clone());

    let deadline = Instant::now() + Duration::from_secs(10);
    while accepted.load(Ordering::SeqCst) < 2 && Instant::now() < deadline {
        let nonce_base = nonce_part.next_range(16);
        let t_slice = Instant::now();
        let hits = launch_gemm_slice_and_collect_hits(
            dev,
            lane,
            active_stream,
            &gpu_job,
            &job.target_be,
            0,
            job.params.rows_pattern * 4,
            nonce_base,
            16,
            job.job_generation,
            0,
            0,
        )
        .expect("GPU GEMM slice");
        let slice_tiles = 4u64 * ((job.params.n / job.params.cols_pattern) as u64);
        let _ = meter.record_slice(slice_tiles, 16, t_slice.elapsed());
        let hs = meter.snapshot().hashrate_instant_hs;

        for rec in hits.into_iter().take(4) {
            let a_leaf =
                ((rec.tile_row as u64) * (job.params.k as u64)) / (MERKLE_CHUNK_BYTES as u64);
            let b_leaf =
                ((rec.tile_col as u64) * (job.params.k as u64)) / (MERKLE_CHUNK_BYTES as u64);
            let a_proof = gpu_job.open_a_merkle_proof(dev, a_leaf).expect("a_proof");
            let b_proof = gpu_job.open_b_merkle_proof(dev, b_leaf).expect("b_proof");
            let _ = proof_worker.try_submit_candidate(CandidateHit {
                gpu_index: 0,
                pci_bus_id: pci_bus_id.clone(),
                job: Arc::clone(&job_arc),
                frame: Arc::clone(&frame),
                zero_cv_cache: Arc::clone(&zero_cache),
                hit_record: rec,
                matrix_proof: MatrixMerkleProof { a_proof, b_proof },
                raw_tail: Vec::new(),
                reported_hs: hs,
            });
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let live_hs = meter.snapshot().hashrate_instant_hs;
    gpu_job.free_all(dev);
    proof_worker.shutdown();
    pool_handle.shutdown(Duration::from_secs(1));
    let _ = tokio::time::timeout(Duration::from_secs(2), pool_task).await;
    server_task.abort();

    (
        accepted.load(Ordering::SeqCst),
        rejected.load(Ordering::SeqCst),
        live_hs,
    )
}

fn extract_json_u64(line: &str, key: &str) -> Option<u64> {
    let idx = line.find(key)? + key.len();
    let rest = line[idx..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn extract_json_str(line: &str, key_prefix: &str) -> Option<String> {
    let idx = line.find(key_prefix)? + key_prefix.len();
    let rest = &line[idx..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn collect_files_recursive(path: &std::path::Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(path) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                out.extend(collect_files_recursive(&p));
            } else {
                out.push(p);
            }
        }
    }
    out
}
