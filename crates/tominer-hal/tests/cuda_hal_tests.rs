//! Unit and integration tests for the zero-link NVIDIA CUDA Driver API HAL
//! (`crates/tominer-hal/src/cuda/`).
//!
//! Designed to execute cleanly on AMD-only development hosts (no `libcuda.so.1` or `nvcc` required)
//! as well as NVIDIA systems.

#![cfg(feature = "cuda")]

use tominer_hal::bundle::{
    build_bundle, BundleBuildInput, BundleFormat, BundleRole, VerifiedBundle, ELF_MACHINE_CUDA,
    HOST_OS_ABI_PORTABLE,
};
use tominer_hal::cuda::graph::{
    select_cuda_graph_mode, CudaControlBlock, CudaGraphMode, CUDA_HIT_RING_CAPACITY,
    CUDA_MIN_CONDITIONAL_GRAPH_DRIVER,
};
use tominer_hal::cuda::l2_persist::compute_l2_persist_plan;
use tominer_hal::cuda::sys::{
    cu_check, CUDA_ERROR_CONTEXT_IS_DESTROYED, CUDA_ERROR_ECC_UNCORRECTABLE,
    CUDA_ERROR_ILLEGAL_ADDRESS, CUDA_ERROR_INVALID_PTX, CUDA_ERROR_INVALID_VALUE,
    CUDA_ERROR_LAUNCH_FAILED, CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, CUDA_ERROR_NO_BINARY_FOR_GPU,
    CUDA_ERROR_NO_DEVICE, CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS,
};
use tominer_hal::cuda::{resolve_cuda_lane, CudaBackend};
use tominer_hal::{
    ComputeBackend, GpuArch, GpuIdentity, HalError, HitRecord, LaneProfile, MemoryClockSnapshot,
    PciBdf, Vendor,
};

const MIB: usize = 1024 * 1024;

fn make_cubin_elf(tag: u8) -> Vec<u8> {
    let mut b = vec![tag; 80];
    b[0..4].copy_from_slice(b"\x7fELF");
    b[4] = 2; // ELFCLASS64
    b[5] = 1; // ELFDATA2LSB
    b[6] = 1; // EV_CURRENT
    b[18..20].copy_from_slice(&ELF_MACHINE_CUDA.to_le_bytes());
    b
}

fn make_ptx(target: &str) -> Vec<u8> {
    format!(".version 8.0\n.target {target}\n.address_size 64\n.visible .entry prl_gemm() {{ ret; }}\n\0")
        .into_bytes()
}

fn nvidia_identity(sm: u16, l2_mb: u64, max_persist_mb: u64) -> GpuIdentity {
    let arch = GpuArch::CudaSm(sm);
    GpuIdentity {
        vendor: Vendor::Nvidia,
        backend_ordinal: 0,
        pci_bdf: PciBdf::new(0, 1, 0, 0),
        uuid: format!("GPU-00000000-0000-0000-0000-0000000000{sm:02x}"),
        name: format!("NVIDIA Test sm_{sm}"),
        arch,
        arch_tag: arch.arch_tag(),
        compute_units: 76,
        total_vram_bytes: 16 * 1024 * 1024 * 1024,
        l2_cache_bytes: l2_mb * 1024 * 1024,
        max_l2_persist_bytes: max_persist_mb * 1024 * 1024,
        pci_vendor_device: (0x10de, 0x2704),
    }
}

fn build_cuda_test_bundle() -> VerifiedBundle {
    let inputs = vec![
        BundleBuildInput {
            artifact_id: "nvidia-sm75-gemm-base-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "sm_75".into(),
            role: BundleRole::NoisyGemm,
            profile: "standard".into(),
            format: BundleFormat::CubinElf,
            min_driver: "525.60".into(),
            symbols: vec!["prl_gemm_sm75_base".into()],
            payload: make_cubin_elf(0x75),
        },
        BundleBuildInput {
            artifact_id: "nvidia-sm75-gemm-azv3-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "sm_75".into(),
            role: BundleRole::NoisyGemm,
            profile: "mem405".into(),
            format: BundleFormat::CubinElf,
            min_driver: "525.60".into(),
            symbols: vec!["prl_gemm_sm75_azv3".into()],
            payload: make_cubin_elf(0x76),
        },
        BundleBuildInput {
            artifact_id: "nvidia-sm89-gemm-stock-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "sm_89".into(),
            role: BundleRole::NoisyGemm,
            profile: "standard".into(),
            format: BundleFormat::CubinElf,
            min_driver: "550.54".into(),
            symbols: vec!["prl_gemm_sm89_stock".into()],
            payload: make_cubin_elf(0x89),
        },
        BundleBuildInput {
            artifact_id: "nvidia-sm89-gemm-mem405-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "sm_89".into(),
            role: BundleRole::NoisyGemm,
            profile: "mem405".into(),
            format: BundleFormat::CubinElf,
            min_driver: "550.54".into(),
            symbols: vec!["prl_gemm_sm89_mem405".into()],
            payload: make_cubin_elf(0x8a),
        },
        BundleBuildInput {
            artifact_id: "nvidia-sm120-gemm-stock-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "sm_120".into(),
            role: BundleRole::NoisyGemm,
            profile: "standard".into(),
            format: BundleFormat::CubinElf,
            min_driver: "570.00".into(),
            symbols: vec!["prl_gemm_sm120_stock".into()],
            payload: make_cubin_elf(0xc0),
        },
        BundleBuildInput {
            artifact_id: "nvidia-sm120-gemm-mem405-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "sm_120".into(),
            role: BundleRole::NoisyGemm,
            profile: "mem405".into(),
            format: BundleFormat::CubinElf,
            min_driver: "570.00".into(),
            symbols: vec!["prl_gemm_sm120_mem405".into()],
            payload: make_cubin_elf(0xc1),
        },
        BundleBuildInput {
            artifact_id: "nvidia-compute_80-gemm-ptx-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "compute_80".into(),
            role: BundleRole::NoisyGemm,
            profile: "ptx_fallback".into(),
            format: BundleFormat::PtxText,
            min_driver: "525.60".into(),
            symbols: vec!["prl_gemm_ptx".into()],
            payload: make_ptx("sm_80"),
        },
        BundleBuildInput {
            artifact_id: "nvidia-compute_89-gemm-ptx-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "compute_89".into(),
            role: BundleRole::NoisyGemm,
            profile: "ptx_fallback".into(),
            format: BundleFormat::PtxText,
            min_driver: "550.54".into(),
            symbols: vec!["prl_gemm_ptx".into()],
            payload: make_ptx("sm_89"),
        },
        BundleBuildInput {
            artifact_id: "nvidia-compute_90-gemm-ptx-v1".into(),
            vendor: Vendor::Nvidia,
            arch: "compute_90".into(),
            role: BundleRole::NoisyGemm,
            profile: "ptx_fallback".into(),
            format: BundleFormat::PtxText,
            min_driver: "550.54".into(),
            symbols: vec!["prl_gemm_ptx".into()],
            payload: make_ptx("sm_90"),
        },
    ];

    let raw = build_bundle("test-cuda-m2", HOST_OS_ABI_PORTABLE, 0b11, &inputs)
        .expect("build_bundle should succeed");
    VerifiedBundle::from_bytes(&raw).expect("bundle SHA-256 and format verification should pass")
}

#[test]
fn cuda_backend_load_returns_driver_missing_cleanly_without_libcuda() {
    match CudaBackend::load() {
        Err(HalError::DriverMissing(msg)) => {
            assert!(
                msg.contains("CUDA"),
                "expected clear CUDA driver-missing diagnostic, got: {msg}"
            );
            // Mandatory pre-dlopen env pinning must have been applied unless TOMINER_KEEP_CUDA_ENV=1.
            if std::env::var_os("TOMINER_KEEP_CUDA_ENV").is_none() {
                assert_eq!(
                    std::env::var("CUDA_MODULE_LOADING").as_deref(),
                    Ok("LAZY")
                );
                assert_eq!(
                    std::env::var("CUDA_DEVICE_ORDER").as_deref(),
                    Ok("PCI_BUS_ID")
                );
            }
        }
        Ok(backend) => {
            // If executed on an NVIDIA machine, verify basic trait contract works without crashing.
            assert_eq!(backend.vendor(), Vendor::Nvidia);
            let _ = backend.enumerate_devices().expect("enumerate_devices");
        }
        Err(other) => panic!("unexpected CudaBackend::load error: {other}"),
    }
}

#[test]
fn l2_persist_plan_ad103_k8192_k32768_disabled_and_turing() {
    // 1. RTX 4080 AD103: 64 MiB L2, 48 MiB persist ceiling, K = 8192, auto (7/8ths = 42 MiB).
    let ad103_auto = compute_l2_persist_plan(64 * MIB, 48 * MIB, 8_192, None);
    assert!(ad103_auto.enabled);
    assert_eq!(ad103_auto.target_persist_bytes, 42 * MIB);
    assert_eq!(ad103_auto.a_band_rows, 5_376); // 42 * 128
    assert_eq!(ad103_auto.a_band_rows % 128, 0);
    assert_eq!(ad103_auto.a_band_persist_bytes, 42 * MIB);

    // 2. RTX 4080 AD103 with explicit 40 MiB cap -> exact 5120 rows = 40 MiB (Doc 03 §4.3 example).
    let ad103_40mb = compute_l2_persist_plan(64 * MIB, 48 * MIB, 8_192, Some(40));
    assert!(ad103_40mb.enabled);
    assert_eq!(ad103_40mb.target_persist_bytes, 40 * MIB);
    assert_eq!(ad103_40mb.a_band_rows, 5_120);
    assert_eq!(ad103_40mb.a_band_persist_bytes, 40 * MIB);

    // 3. Config cap exceeding hardware ceiling clamps cleanly to max_persist_bytes (48 MiB).
    let ad103_clamped = compute_l2_persist_plan(64 * MIB, 48 * MIB, 8_192, Some(96));
    assert!(ad103_clamped.enabled);
    assert_eq!(ad103_clamped.target_persist_bytes, 48 * MIB);
    assert_eq!(ad103_clamped.a_band_rows, 6_144);
    assert_eq!(ad103_clamped.a_band_persist_bytes, 48 * MIB);

    // 4. gen16x12 geometry (K = 32768): 128 rows = 4 MiB; inside 42 MiB target -> 1280 rows = 40 MiB.
    let ad103_k32768 = compute_l2_persist_plan(64 * MIB, 48 * MIB, 32_768, None);
    assert!(ad103_k32768.enabled);
    assert_eq!(ad103_k32768.target_persist_bytes, 42 * MIB);
    assert_eq!(ad103_k32768.a_band_rows, 1_280);
    assert_eq!(ad103_k32768.a_band_rows % 128, 0);
    assert_eq!(ad103_k32768.a_band_persist_bytes, 40 * MIB);

    // 5. Explicit config = 0 disables L2 persistence cleanly.
    let disabled = compute_l2_persist_plan(64 * MIB, 48 * MIB, 8_192, Some(0));
    assert!(!disabled.enabled);
    assert_eq!(disabled.target_persist_bytes, 0);
    assert_eq!(disabled.a_band_rows, 0);
    assert_eq!(disabled.a_band_persist_bytes, 0);

    // 6. Turing sm_75 (max_persist = 0) disables L2 persistence cleanly.
    let turing = compute_l2_persist_plan(4 * MIB, 0, 8_192, None);
    assert!(!turing.enabled);
    assert_eq!(turing.target_persist_bytes, 0);
    assert_eq!(turing.a_band_rows, 0);
    assert_eq!(turing.a_band_persist_bytes, 0);
}

#[test]
fn cuda_graph_mode_selection_12_4_vs_12_0_fallback() {
    // CUDA 12.4+ with conditional API symbols -> ConditionalWhile12_4
    assert_eq!(
        select_cuda_graph_mode(CUDA_MIN_CONDITIONAL_GRAPH_DRIVER, true),
        CudaGraphMode::ConditionalWhile12_4
    );
    assert_eq!(
        select_cuda_graph_mode(12_080, true),
        CudaGraphMode::ConditionalWhile12_4
    );

    // CUDA 12.4+ without conditional symbols -> MicroBatchFallback12_0
    assert_eq!(
        select_cuda_graph_mode(12_040, false),
        CudaGraphMode::MicroBatchFallback12_0
    );

    // CUDA 12.0–12.3 drivers -> MicroBatchFallback12_0 even if symbols existed
    assert_eq!(
        select_cuda_graph_mode(12_030, true),
        CudaGraphMode::MicroBatchFallback12_0
    );
    assert_eq!(
        select_cuda_graph_mode(12_000, true),
        CudaGraphMode::MicroBatchFallback12_0
    );
    assert_eq!(
        select_cuda_graph_mode(11_800, false),
        CudaGraphMode::MicroBatchFallback12_0
    );

    // Verify 64-byte alignment and HitRecord[64] footprint of CudaControlBlock.
    assert_eq!(std::mem::align_of::<CudaControlBlock>(), 64);
    assert_eq!(
        std::mem::size_of::<CudaControlBlock>(),
        64 + CUDA_HIT_RING_CAPACITY * std::mem::size_of::<HitRecord>()
    );
}

#[test]
fn prlkb_cuda_bundle_routing_405_ptx_fallback_and_floor_rejection() {
    let bundle = build_cuda_test_bundle();

    let stock_clk = MemoryClockSnapshot {
        actual_mem_mhz: 11_200,
        requested_lock_mhz: None,
        applied_lock_mhz: None,
        actual_core_mhz: 2505,
    };
    let lock405_clk = MemoryClockSnapshot {
        actual_mem_mhz: 405,
        requested_lock_mhz: Some(405),
        applied_lock_mhz: Some(405),
        actual_core_mhz: 2505,
    };
    let lock810_clk = MemoryClockSnapshot {
        actual_mem_mhz: 810,
        requested_lock_mhz: Some(810),
        applied_lock_mhz: Some(810),
        actual_core_mhz: 2050,
    };

    // sm_89 stock vs 405 MHz (mem405)
    let r89_stock =
        resolve_cuda_lane(&nvidia_identity(89, 64, 48), &bundle, stock_clk, None).unwrap();
    assert_eq!(r89_stock.entry.artifact_id, "nvidia-sm89-gemm-stock-v1");
    assert_eq!(r89_stock.entry.format, BundleFormat::CubinElf);
    assert_eq!(r89_stock.profile, LaneProfile::Standard);
    assert!(!r89_stock.requires_extended_selftest);
    assert!(r89_stock.enable_l2_persist);

    let r89_405 =
        resolve_cuda_lane(&nvidia_identity(89, 64, 48), &bundle, lock405_clk, None).unwrap();
    assert_eq!(r89_405.entry.artifact_id, "nvidia-sm89-gemm-mem405-v1");
    assert_eq!(r89_405.profile, LaneProfile::Mem405LowBw);
    assert!(!r89_405.requires_extended_selftest);
    assert!(r89_405.enable_l2_persist);

    // sm_89 with --hal-force-ptx override -> verified PTX + extended selftest
    let r89_force_ptx = resolve_cuda_lane(
        &nvidia_identity(89, 64, 48),
        &bundle,
        lock405_clk,
        Some(LaneProfile::VerifiedPtxFallback),
    )
    .unwrap();
    assert_eq!(
        r89_force_ptx.entry.artifact_id,
        "nvidia-compute_89-gemm-ptx-v1"
    );
    assert_eq!(r89_force_ptx.entry.format, BundleFormat::PtxText);
    assert_eq!(r89_force_ptx.profile, LaneProfile::VerifiedPtxFallback);
    assert!(r89_force_ptx.requires_extended_selftest);

    // sm_75 base vs azv3 (810 MHz)
    let r75_base =
        resolve_cuda_lane(&nvidia_identity(75, 4, 0), &bundle, stock_clk, None).unwrap();
    assert_eq!(r75_base.entry.artifact_id, "nvidia-sm75-gemm-base-v1");
    assert_eq!(r75_base.profile, LaneProfile::Standard);

    let r75_azv3 =
        resolve_cuda_lane(&nvidia_identity(75, 4, 0), &bundle, lock810_clk, None).unwrap();
    assert_eq!(r75_azv3.entry.artifact_id, "nvidia-sm75-gemm-azv3-v1");
    assert_eq!(r75_azv3.profile, LaneProfile::Mem405LowBw);

    // sm_120 stock vs mem405
    let r120_405 =
        resolve_cuda_lane(&nvidia_identity(120, 64, 48), &bundle, lock405_clk, None).unwrap();
    assert_eq!(r120_405.entry.artifact_id, "nvidia-sm120-gemm-mem405-v1");
    assert_eq!(r120_405.profile, LaneProfile::Mem405LowBw);

    // Unrecognized future sm_130 -> verified PTX fallback (compute_90) + extended selftest
    let r130 =
        resolve_cuda_lane(&nvidia_identity(130, 96, 64), &bundle, stock_clk, None).unwrap();
    assert_eq!(r130.entry.artifact_id, "nvidia-compute_90-gemm-ptx-v1");
    assert_eq!(r130.entry.format, BundleFormat::PtxText);
    assert_eq!(r130.profile, LaneProfile::VerifiedPtxFallback);
    assert!(r130.requires_extended_selftest);
    assert!(r130.payload.starts_with(b".version 8.0"));

    // Below hardware floor: sm_70 (Volta) and sm_61 (Pascal) must be rejected cleanly.
    let err70 = resolve_cuda_lane(&nvidia_identity(70, 6, 0), &bundle, stock_clk, None)
        .expect_err("sm_70 must be rejected");
    assert!(matches!(err70, HalError::UnsupportedArch(_)));

    let err61 = resolve_cuda_lane(&nvidia_identity(61, 2, 0), &bundle, stock_clk, None)
        .expect_err("sm_61 must be rejected");
    assert!(matches!(err61, HalError::UnsupportedArch(_)));
}

#[test]
fn cu_check_maps_device_lost_oom_and_unsupported_arch_correctly() {
    assert!(cu_check(CUDA_SUCCESS, "cuInit").is_ok());

    // Recoverable GPU faults -> DeviceLost (`is_device_fault() == true`, triggers worker exit 72)
    for fault_rc in [
        CUDA_ERROR_ECC_UNCORRECTABLE,
        CUDA_ERROR_ILLEGAL_ADDRESS,
        CUDA_ERROR_LAUNCH_FAILED,
        CUDA_ERROR_CONTEXT_IS_DESTROYED,
    ] {
        let err = cu_check(fault_rc, "cuLaunchKernel").unwrap_err();
        assert!(
            matches!(err, HalError::DeviceLost(_)),
            "expected DeviceLost for CUresult={fault_rc}, got {err:?}"
        );
        assert!(err.is_device_fault());
    }

    // OOM -> HalError::Oom (not a device fault)
    let oom = cu_check(CUDA_ERROR_OUT_OF_MEMORY, "cuMemAlloc_v2").unwrap_err();
    assert!(matches!(oom, HalError::Oom(_)));
    assert!(!oom.is_device_fault());

    // Unsupported binary / PTX -> HalError::UnsupportedArch
    for arch_rc in [CUDA_ERROR_NO_BINARY_FOR_GPU, CUDA_ERROR_INVALID_PTX] {
        let err = cu_check(arch_rc, "cuModuleLoadDataEx").unwrap_err();
        assert!(matches!(err, HalError::UnsupportedArch(_)));
        assert!(!err.is_device_fault());
    }

    // Driver missing, invalid arg, launch out of resources
    assert!(matches!(
        cu_check(CUDA_ERROR_NO_DEVICE, "cuInit"),
        Err(HalError::DriverMissing(_))
    ));
    assert!(matches!(
        cu_check(CUDA_ERROR_INVALID_VALUE, "cuCtxSetLimit"),
        Err(HalError::InvalidArg(_))
    ));
    assert!(matches!(
        cu_check(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "cuLaunchKernel"),
        Err(HalError::KernelLaunchFailed(_))
    ));
}
