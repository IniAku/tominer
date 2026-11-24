//! `tominer self-test` — bounded hardware, telemetry, kernel, L2 persistence, `pow_ref`,
//! optional `vram_check`, and `pearl.challenge` diagnostic command.

use std::ffi::c_void;
use std::time::Instant;

use serde::Serialize;
use tokio_util::sync::CancellationToken;
use tominer_core::exit_codes::{EXIT_ERROR, EXIT_OK};
use tominer_core::protocol::ChallengeTask;
use tominer_core::types::{GpuSensors, PciBusId};
use tominer_hal::{
    resolve_role_entry, BundleRole, DeviceBuf, GpuDevice, LaunchDims, StreamHandle, VerifiedBundle,
};
use tominer_hwmon::{GpuSensorSampler, SamplerConfig, SAMPLER_POLL_INTERVAL};
use tominer_pearl::{
    run_startup_selftest, verify_challenge_solution_cpu, GpuChallengeRunner, SelfTestFaultInjection,
};

use crate::cli::SelfTestArgs;
use crate::gpu_pipeline::{qualify_specialized_lanes, resolve_job_dispatch, LaneDispatchCaps};
use crate::gpu_runtime::discover_compute_targets;

#[derive(Debug, Serialize)]
struct SelfTestGpuReport {
    index: u32,
    vendor: String,
    driver_version: String,
    name: String,
    pci_bus_id: String,
    uuid: String,
    arch_target: String,
    compute_units: u32,
    vram_free_mib: u64,
    vram_total_mib: u64,
    actual_mem_mhz: u32,
    actual_core_mhz: u32,
    sensors: Option<GpuSensors>,
    artifact_id: String,
    gemm_symbol: String,
    profile: String,
    compact128_artifact_id: Option<String>,
    supports_basis_gather: bool,
    smem_carveout_pct: Option<u32>,
    auto_geometry: Option<String>,
    requires_extended_selftest: bool,
    l2_persist_tested_bytes: Option<usize>,
    merkle_leaves_verified: usize,
    dual_hits_found: usize,
    geometries_verified: usize,
    dense_8x16_verified_hits: usize,
    rdna2_basis_verified_hits: usize,
    compact128_verified_hits: usize,
    cancel_probe_ms: Option<u64>,
    selftest_ms: u64,
    vram_check_mib: u64,
    vram_check_bad_slabs: Option<u32>,
    challenge_difficulty: Option<u64>,
    challenge_nonce: Option<u64>,
    challenge_hash_prefix: Option<String>,
    challenge_ms: Option<u64>,
    status: &'static str,
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct SelfTestSummaryReport {
    schema_version: u32,
    status: &'static str,
    gpus: Vec<SelfTestGpuReport>,
}

/// Runs `tominer self-test` on all discovered supported GPUs and prints concise diagnostics.
pub fn run_self_test(args: &SelfTestArgs) -> i32 {
    if args.disable_gpu_amd && args.disable_gpu_nvidia {
        eprintln!("error: cannot disable both AMD and NVIDIA GPUs simultaneously");
        return EXIT_ERROR;
    }

    let targets = match discover_compute_targets(
        args.disable_gpu_amd,
        args.disable_gpu_nvidia,
        args.kernel_bundle.as_deref(),
        None,
    ) {
        Ok(t) => t,
        Err((code, detail)) => {
            eprintln!("error: kernel bundle verification failed (exit {code}): {detail}");
            return EXIT_ERROR;
        }
    };

    if targets.is_empty() {
        if args.json {
            let report = SelfTestSummaryReport {
                schema_version: 1,
                status: "error",
                gpus: Vec::new(),
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_default()
            );
        } else {
            eprintln!(
                "error: no supported GPUs paired with a verified .prlkb kernel bundle were found"
            );
        }
        return EXIT_ERROR;
    }

    let target_pcis: Vec<PciBusId> = targets
        .iter()
        .map(|t| t.identity.pci_bdf.to_pci_bus_id())
        .collect();
    let sampler_cfg = SamplerConfig {
        disabled: false,
        disable_amd: args.disable_gpu_amd,
        disable_nvidia: args.disable_gpu_nvidia,
        target_pcis,
        drm_sysfs_root: None,
        poll_interval: SAMPLER_POLL_INTERVAL,
    };
    let rig_sensors = GpuSensorSampler::sample_once(&sampler_cfg);

    let mut reports = Vec::with_capacity(targets.len());
    let mut all_ok = true;

    for (idx, target) in targets.into_iter().enumerate() {
        let id = &target.identity;
        let pci_str = id.pci_bdf.to_string();
        let sensors = rig_sensors
            .get_by_pci(&pci_str)
            .map(|s| s.to_core_sensors());

        match execute_gpu_self_test(
            idx as u32,
            target.backend.as_ref(),
            id,
            &target.bundle,
            sensors,
            args.vram_check_mib,
            args.challenge,
        ) {
            Ok(rep) => reports.push(rep),
            Err(boxed) => {
                all_ok = false;
                let (mut rep, err) = *boxed;
                rep.status = "failed";
                rep.error = Some(err);
                reports.push(rep);
            }
        }
    }

    let overall_status = if all_ok { "ok" } else { "failed" };
    if args.json {
        let report = SelfTestSummaryReport {
            schema_version: 1,
            status: overall_status,
            gpus: reports,
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        for rep in &reports {
            println!(
                "[GPU {}] {} ({}, {}, {} CUs, {}/{} MiB free/total) -> {}",
                rep.index,
                rep.name,
                rep.pci_bus_id,
                rep.arch_target,
                rep.compute_units,
                rep.vram_free_mib,
                rep.vram_total_mib,
                rep.status
            );
            println!(
                "  lane: {} symbol={} profile={} driver={} carveout={:?}% compact128={:?} basis_gather={} auto_geom={:?} extended={}",
                rep.artifact_id,
                rep.gemm_symbol,
                rep.profile,
                rep.driver_version,
                rep.smem_carveout_pct,
                rep.compact128_artifact_id,
                rep.supports_basis_gather,
                rep.auto_geometry,
                rep.requires_extended_selftest
            );
            if let Some(ref s) = rep.sensors {
                println!(
                    "  sensors: temp={:?}C fan={:?}% power={:?}W core={:?}MHz mem={:?}MHz util={:?}%",
                    s.temperature_c,
                    s.fan_pct,
                    s.power_w,
                    s.core_clock_mhz,
                    s.mem_clock_mhz,
                    s.utilization_pct
                );
            } else {
                println!("  sensors: unavailable (null)");
            }
            println!(
                "  selftest: leaves={} dual_hits={} geometries={} dense_8x16_hits={} basis_hits={} compact128_hits={} cancel_probe_ms={:?} l2_persist_bytes={:?} ({} ms)",
                rep.merkle_leaves_verified,
                rep.dual_hits_found,
                rep.geometries_verified,
                rep.dense_8x16_verified_hits,
                rep.rdna2_basis_verified_hits,
                rep.compact128_verified_hits,
                rep.cancel_probe_ms,
                rep.l2_persist_tested_bytes,
                rep.selftest_ms
            );
            if let Some(bad) = rep.vram_check_bad_slabs {
                println!(
                    "  vram_check: {} MiB -> {} bad slabs",
                    rep.vram_check_mib, bad
                );
            }
            if let Some(nonce) = rep.challenge_nonce {
                println!(
                    "  challenge: diff={} nonce={} hash={} ({} ms)",
                    rep.challenge_difficulty.unwrap_or(0),
                    nonce,
                    rep.challenge_hash_prefix.as_deref().unwrap_or(""),
                    rep.challenge_ms.unwrap_or(0)
                );
            }
            if let Some(ref err) = rep.error {
                eprintln!("  error: {err}");
            }
        }
    }

    if all_ok {
        EXIT_OK
    } else {
        EXIT_ERROR
    }
}

fn execute_gpu_self_test(
    index: u32,
    backend: &dyn tominer_hal::ComputeBackend,
    id: &tominer_hal::GpuIdentity,
    bundle: &VerifiedBundle,
    sensors: Option<GpuSensors>,
    vram_check_mib: u64,
    run_challenge: bool,
) -> Result<SelfTestGpuReport, Box<(SelfTestGpuReport, String)>> {
    let (drv_maj, drv_min) = backend.driver_version();
    let mut rep = SelfTestGpuReport {
        index,
        vendor: id.vendor.to_string(),
        driver_version: format!("{drv_maj}.{drv_min}"),
        name: id.name.clone(),
        pci_bus_id: id.pci_bdf.to_string(),
        uuid: id.uuid.clone(),
        arch_target: id.arch_tag.clone(),
        compute_units: id.compute_units,
        vram_free_mib: 0,
        vram_total_mib: id.total_vram_bytes / (1024 * 1024),
        actual_mem_mhz: 0,
        actual_core_mhz: 0,
        sensors,
        artifact_id: String::new(),
        gemm_symbol: String::new(),
        profile: String::new(),
        compact128_artifact_id: None,
        supports_basis_gather: false,
        smem_carveout_pct: None,
        auto_geometry: None,
        requires_extended_selftest: false,
        l2_persist_tested_bytes: None,
        merkle_leaves_verified: 0,
        dual_hits_found: 0,
        geometries_verified: 0,
        dense_8x16_verified_hits: 0,
        rdna2_basis_verified_hits: 0,
        compact128_verified_hits: 0,
        cancel_probe_ms: None,
        selftest_ms: 0,
        vram_check_mib,
        vram_check_bad_slabs: None,
        challenge_difficulty: None,
        challenge_nonce: None,
        challenge_hash_prefix: None,
        challenge_ms: None,
        status: "running",
        error: None,
    };

    let dev = match backend.open_device(id) {
        Ok(d) => d,
        Err(e) => return Err(Box::new((rep, format!("open_device failed: {e}")))),
    };

    if let Ok((free_b, total_b)) = dev.free_and_total_vram() {
        rep.vram_free_mib = free_b / (1024 * 1024);
        rep.vram_total_mib = total_b / (1024 * 1024);
    }

    let active_stream = match dev.create_stream(tominer_hal::StreamPriority::High) {
        Ok(s) => s,
        Err(e) => return Err(Box::new((rep, format!("create_stream(High) failed: {e}")))),
    };
    let shadow_stream = match dev.create_stream(tominer_hal::StreamPriority::Low) {
        Ok(s) => s,
        Err(e) => {
            let _ = dev.destroy_stream(active_stream);
            return Err(Box::new((rep, format!("create_stream(Low) failed: {e}"))));
        }
    };

    let res = (|| -> Result<(), String> {
        let clock = dev.probe_loaded_clocks(active_stream).unwrap_or_default();
        rep.actual_mem_mhz = clock.actual_mem_mhz;
        rep.actual_core_mhz = clock.actual_core_mhz;

        let lane = dev
            .load_lane(bundle, clock, None)
            .map_err(|e| format!("load_lane failed: {e}"))?;
        let compact128_mod = dev.load_compact128_module(bundle).unwrap_or(None);
        rep.artifact_id = lane.artifact_id().to_string();
        rep.gemm_symbol = lane.gemm_symbol().to_string();
        rep.profile = lane.profile().to_string();
        rep.compact128_artifact_id = compact128_mod.as_ref().map(|(id, _)| id.clone());
        rep.supports_basis_gather = lane.supports_basis_gather()
            || lane.supports_rdna3_wmma_basis()
            || lane.supports_rdna4_wmma_basis();
        rep.smem_carveout_pct = lane.smem_carveout_pct();
        rep.requires_extended_selftest = lane.requires_extended_selftest();

        let probe_job = tominer_core::protocol::ActiveJob {
            job_generation: 0,
            job_id: "probe".into(),
            header_76b: [0u8; 76],
            target_be: [0u8; 32],
            clean_jobs: true,
            cert_version: 3,
            height: None,
            diff: None,
            params: tominer_core::protocol::PearlMiningParams::default_arch(),
        };
        let free_bytes = rep.vram_free_mib.saturating_mul(1024 * 1024);
        let auto_disp = resolve_job_dispatch(
            id.arch,
            free_bytes,
            None,
            LaneDispatchCaps::from_lane(lane.as_ref(), compact128_mod.is_some()),
            &probe_job,
        );
        let ap = auto_disp.config.params;
        rep.auto_geometry = Some(format!(
            "{} ({}x{}x{}, {}x{})",
            auto_disp.mode.as_str(),
            ap.m,
            ap.n,
            ap.k,
            ap.rows_pattern,
            ap.cols_pattern
        ));

        // Exercise L2 persistence API with a tiny <= 4 MiB buffer when supported.
        if id.max_l2_persist_bytes > 0 {
            let test_bytes = (id.max_l2_persist_bytes as usize).min(4 * 1024 * 1024);
            let tmp_buf = dev
                .alloc_device(test_bytes, 256)
                .map_err(|e| format!("alloc L2 test buffer failed: {e}"))?;
            let cfg_res = dev.configure_l2_persistence(active_stream, tmp_buf.ptr, test_bytes, 0.75);
            let _ = dev.reset_l2_persistence(active_stream);
            let _ = dev.free_device(tmp_buf);
            let pinned = cfg_res.map_err(|e| format!("configure_l2_persistence failed: {e}"))?;
            rep.l2_persist_tested_bytes = Some(pinned);
        }

        let t_st = Instant::now();
        let st_report = run_startup_selftest(
            dev.as_ref(),
            lane.as_ref(),
            shadow_stream,
            active_stream,
            SelfTestFaultInjection::None,
        )
        .map_err(|e| format!("run_startup_selftest failed: {e}"))?;
        let spec_report = qualify_specialized_lanes(
            dev.as_ref(),
            lane.as_ref(),
            compact128_mod.as_ref(),
            shadow_stream,
            active_stream,
        )
        .map_err(|e| format!("specialized lane qualification failed: {e}"))?;
        rep.selftest_ms = t_st.elapsed().as_millis() as u64;
        rep.merkle_leaves_verified = st_report.merkle_leaves_verified;
        rep.dual_hits_found = st_report.dual_hits_found;
        rep.geometries_verified = st_report.geometries_verified
            + usize::from(spec_report.dense_8x16_verified_hits > 0)
            + usize::from(spec_report.rdna2_basis_verified_hits > 0)
            + usize::from(spec_report.compact128_verified_hits > 0);
        rep.dense_8x16_verified_hits = spec_report.dense_8x16_verified_hits;
        rep.rdna2_basis_verified_hits = spec_report.rdna2_basis_verified_hits;
        rep.compact128_verified_hits = spec_report.compact128_verified_hits;
        rep.cancel_probe_ms = st_report.cancel_probe_ms;

        if vram_check_mib > 0 {
            let bad = run_bounded_vram_check(dev.as_ref(), bundle, active_stream, vram_check_mib)?;
            rep.vram_check_bad_slabs = Some(bad);
            if bad != 0 {
                return Err(format!("vram_check detected {bad} failing slab(s)"));
            }
        }

        if run_challenge {
            let t_ch = Instant::now();
            let runner = GpuChallengeRunner::new();
            let task = ChallengeTask::new(
                1,
                "deadbeefcafebabe0123456789abcdef00112233445566778899aabbccddeeff",
                16,
            )
            .map_err(|e| format!("ChallengeTask::new failed: {e}"))?;
            let cancel = CancellationToken::new();
            let sol = runner
                .solve_on_gpu(
                    dev.as_ref(),
                    lane.challenge_module(),
                    active_stream,
                    &task,
                    &cancel,
                )
                .map_err(|e| format!("solve_on_gpu failed: {e}"))?
                .ok_or_else(|| "solve_on_gpu cancelled unexpectedly".to_string())?;
            verify_challenge_solution_cpu(&task.seed_bytes, sol.nonce, task.difficulty)
                .map_err(|e| format!("CPU blake3 verify failed: {e}"))?;
            rep.challenge_difficulty = Some(task.difficulty);
            rep.challenge_nonce = Some(sol.nonce);
            rep.challenge_hash_prefix = Some(sol.hash_hex[..16.min(sol.hash_hex.len())].to_string());
            rep.challenge_ms = Some(t_ch.elapsed().as_millis() as u64);
        }

        Ok(())
    })();

    let _ = dev.destroy_stream(shadow_stream);
    let _ = dev.destroy_stream(active_stream);

    match res {
        Ok(()) => {
            rep.status = "ok";
            Ok(rep)
        }
        Err(err) => Err(Box::new((rep, err))),
    }
}

fn run_bounded_vram_check(
    dev: &dyn GpuDevice,
    bundle: &VerifiedBundle,
    stream: StreamHandle,
    total_mib: u64,
) -> Result<u32, String> {
    let (_, bytes, _) = resolve_role_entry(bundle, dev.identity(), BundleRole::VramCheck)
        .ok_or_else(|| "vram_check entry missing from .prlkb bundle".to_string())?;
    let module = dev
        .load_module_bytes(bytes)
        .map_err(|e| format!("load vram_check module failed: {e}"))?;

    let res = (|| -> Result<u32, String> {
        let fn_write = dev
            .get_function(module, "prl_vram_check_write")
            .map_err(|e| format!("get prl_vram_check_write failed: {e}"))?;
        let fn_verify = dev
            .get_function(module, "prl_vram_check_verify")
            .map_err(|e| format!("get prl_vram_check_verify failed: {e}"))?;

        let slab_mib = total_mib.clamp(1, 4) as usize;
        let slab_count = (total_mib as usize).div_ceil(slab_mib).max(1);
        let slab_bytes = slab_mib * 1024 * 1024;

        let mut slabs: Vec<DeviceBuf> = Vec::with_capacity(slab_count);
        for _ in 0..slab_count {
            match dev.alloc_device(slab_bytes, 4096) {
                Ok(b) => slabs.push(b),
                Err(e) => {
                    for s in slabs {
                        let _ = dev.free_device(s);
                    }
                    return Err(format!("alloc vram_check slab failed: {e}"));
                }
            }
        }

        let flags_buf = match dev.alloc_device(slab_count * 4, 64) {
            Ok(b) => b,
            Err(e) => {
                for s in slabs {
                    let _ = dev.free_device(s);
                }
                return Err(format!("alloc vram_check flags failed: {e}"));
            }
        };

        let run_res = (|| -> Result<u32, String> {
            let zero_flags = vec![0u8; slab_count * 4];
            dev.memcpy_htod(flags_buf, &zero_flags)
                .map_err(|e| format!("zero vram_check flags failed: {e}"))?;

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
                        dev.launch_kernel(
                            fn_write,
                            LaunchDims::linear(grid_x, 256),
                            0,
                            stream,
                            &mut args,
                        )
                        .map_err(|e| format!("launch prl_vram_check_write failed: {e}"))?;
                    }
                    word_base += n_words;
                }
                dev.stream_synchronize(stream)
                    .map_err(|e| format!("sync write pass {pass} failed: {e}"))?;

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
                        dev.launch_kernel(
                            fn_verify,
                            LaunchDims::linear(grid_x, 256),
                            0,
                            stream,
                            &mut args,
                        )
                        .map_err(|e| format!("launch prl_vram_check_verify failed: {e}"))?;
                    }
                    word_base += n_words;
                }
                dev.stream_synchronize(stream)
                    .map_err(|e| format!("sync verify pass {pass} failed: {e}"))?;
            }

            let mut raw_flags = vec![0u8; slab_count * 4];
            dev.memcpy_dtoh(&mut raw_flags, flags_buf)
                .map_err(|e| format!("read vram_check flags failed: {e}"))?;
            let bad = raw_flags
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .filter(|&e| e > 0)
                .count() as u32;
            Ok(bad)
        })();

        let _ = dev.free_device(flags_buf);
        for slab in slabs {
            let _ = dev.free_device(slab);
        }
        run_res
    })();

    let _ = dev.unload_module(module);
    res
}
