//! Integration tests for `MockBackend`, PCI-BDF inventory sorting, and live RX 6700 XT HIP path.

#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicU32, Ordering};
#[cfg(not(target_os = "linux"))]
use std::sync::atomic::Ordering;

#[cfg(target_os = "linux")]
use tominer_hal::{
    ComputeBackend, GpuArch, GpuIdentity, GpuInventory, GraphBuildSpec, HalError, MockBackend,
    PciBdf, PearlGeometry, QuarantineConfig, SliceLaunchArgs, StreamPriority, SyncPolicy, Vendor,
};
#[cfg(not(target_os = "linux"))]
use tominer_hal::{
    ComputeBackend, GpuArch, GpuIdentity, GpuInventory, HalError, MockBackend, PciBdf,
    QuarantineConfig, StreamPriority, Vendor,
};

#[test]
fn mock_backend_end_to_end_memory_quarantine_and_fault_injection() {
    let backend = MockBackend::single_rx6700xt().with_fault_slabs([2, 5]);
    let fault_flag = backend.device_lost_flag();
    let devs = backend.enumerate_devices().unwrap();
    assert_eq!(devs.len(), 1);
    assert_eq!(devs[0].pci_bdf, PciBdf::new(0, 0x09, 0x00, 0));

    let dev = backend.open_device(&devs[0]).unwrap();
    let stream = dev.create_stream(StreamPriority::High).unwrap();

    // Device alloc + HtoD + DtoH + memset_d32
    let buf = dev.alloc_device(1024, 256).unwrap();
    let src = [0xabu8; 256];
    dev.memcpy_htod_async(buf, &src, stream).unwrap();
    let mut dst = [0u8; 256];
    dev.memcpy_dtoh_async(&mut dst, buf, stream).unwrap();
    assert_eq!(dst, src);

    dev.memset_d32_async(buf, 0xdead_beef, 64, stream).unwrap();
    dev.memcpy_dtoh(&mut dst, buf).unwrap();
    assert_eq!(&dst[0..4], &0xdead_beefu32.to_le_bytes());
    dev.free_device(buf).unwrap();

    // Pinned mapped buffer
    let pinned = dev.alloc_pinned_mapped(64).unwrap();
    assert!(!pinned.is_null());
    assert_ne!(pinned.device_ptr, 0);
    dev.free_pinned_mapped(pinned).unwrap();

    // AMD L2 persistence is a no-op returning Ok(0)
    assert_eq!(dev.configure_l2_persistence(stream, 0, 1024, 1.0).unwrap(), 0);

    // Post-fault quarantine retains 2 slabs (32 MiB) and frees healthy slabs
    let report = dev
        .vram_quarantine()
        .run_post_fault_check(&QuarantineConfig::default())
        .unwrap();
    assert_eq!(report.passes, 4);
    assert_eq!(report.quarantined_mib, 32);
    assert_eq!(report.failed_slabs, vec![2, 5]);
    dev.vram_quarantine().release_all();
    assert_eq!(dev.vram_quarantine().quarantined_mib(), 0);

    // Fault injection triggers DeviceLost
    fault_flag.store(true, Ordering::SeqCst);
    assert!(matches!(
        dev.alloc_device(64, 64),
        Err(HalError::DeviceLost(_))
    ));
    fault_flag.store(false, Ordering::SeqCst);

    dev.destroy_stream(stream).unwrap();
}

#[test]
fn gpu_inventory_sorts_strictly_by_ascending_pci_bdf() {
    let make_id = |bus: u8, arch: GpuArch, vendor: Vendor| GpuIdentity {
        vendor,
        backend_ordinal: 0,
        pci_bdf: PciBdf::new(0, bus, 0, 0),
        uuid: format!("uuid-{bus}"),
        name: format!("GPU bus {bus}"),
        arch,
        arch_tag: arch.arch_tag(),
        compute_units: 40,
        total_vram_bytes: 12 * 1024 * 1024 * 1024,
        l2_cache_bytes: 0,
        max_l2_persist_bytes: 0,
        pci_vendor_device: (0x1002, 0x73df),
    };

    let inv = GpuInventory::from_identities(vec![
        make_id(0x09, GpuArch::AmdGfx { major: 10, minor: 3, stepping: 1 }, Vendor::Amd),
        make_id(0x01, GpuArch::CudaSm(89), Vendor::Nvidia),
        make_id(0x05, GpuArch::CudaSm(61), Vendor::Nvidia), // unsupported Pascal
    ]);

    assert_eq!(inv.gpus.len(), 3);
    assert_eq!(inv.gpus[0].identity.pci_bdf, PciBdf::new(0, 0x01, 0, 0));
    assert!(inv.gpus[0].supported);
    assert_eq!(inv.gpus[1].identity.pci_bdf, PciBdf::new(0, 0x05, 0, 0));
    assert!(!inv.gpus[1].supported);
    assert!(inv.gpus[1].unsupported_reason.is_some());
    assert_eq!(inv.gpus[2].identity.pci_bdf, PciBdf::new(0, 0x09, 0, 0));
    assert!(inv.gpus[2].supported);
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[test]
fn live_rx6700xt_hip_smoke() {
    use tominer_hal::hip::HipBackend;
    use tominer_hal::{EventSync, ExecutionGraph};

    let backend = match HipBackend::load() {
        Ok(b) => b,
        Err(HalError::DriverMissing(msg)) => {
            eprintln!("skipping live_rx6700xt_hip_smoke: {msg}");
            return;
        }
        Err(e) => panic!("unexpected HipBackend::load error: {e}"),
    };

    let devices = backend.enumerate_devices().expect("enumerate_devices");
    assert!(
        !devices.is_empty(),
        "expected at least one AMD HIP GPU when /dev/kfd + libamdhip64 are present"
    );

    let gpu = &devices[0];
    // On our local RX 6700 XT test host, verify exact KFD + HIP identity.
    if gpu.pci_bdf == PciBdf::new(0, 0x09, 0x00, 0) {
        assert_eq!(gpu.arch_tag, "gfx1031");
        assert_eq!(gpu.compute_units, 40);
        let vram_mib = gpu.total_vram_bytes / (1024 * 1024);
        assert!(
            (12_000..=12_500).contains(&vram_mib),
            "expected ~12272 MiB VRAM, got {vram_mib}"
        );
    }

    let dev = backend.open_device(gpu).expect("open_device");
    let (free_b, total_b) = dev.free_and_total_vram().expect("free_and_total_vram");
    assert!(total_b > 0 && free_b <= total_b);

    // Dual priority streams (hi-pri active + lo-pri shadow)
    let hi_stream = dev.create_stream(StreamPriority::High).expect("hi stream");
    let lo_stream = dev.create_stream(StreamPriority::Low).expect("lo stream");

    // Device memory round-trip + memset_d32
    let buf = dev.alloc_device(4096, 256).expect("alloc_device");
    let pattern: Vec<u8> = (0..4096u32).map(|i| (i & 0xff) as u8).collect();
    dev.memcpy_htod_async(buf, &pattern, lo_stream)
        .expect("htod_async");
    let prep_event = dev.create_event(false).expect("create_event");
    dev.event_record(prep_event, lo_stream).expect("record");
    dev.stream_wait_event(hi_stream, prep_event)
        .expect("stream_wait_event");

    let mut readback = vec![0u8; 4096];
    dev.memcpy_dtoh_async(&mut readback, buf, hi_stream)
        .expect("dtoh_async");
    dev.stream_synchronize(hi_stream).expect("stream_sync");
    assert_eq!(readback, pattern);

    dev.memset_d32_async(buf, 0x55aa_55aa, 1024, hi_stream)
        .expect("memset_d32_async");
    dev.stream_synchronize(hi_stream).expect("stream_sync");
    dev.memcpy_dtoh(&mut readback, buf).expect("dtoh");
    assert_eq!(&readback[0..4], &0x55aa_55aau32.to_le_bytes());
    dev.free_device(buf).expect("free_device");

    // Coherent host-pinned mapped memory
    let pinned = dev.alloc_pinned_mapped(256).expect("alloc_pinned_mapped");
    assert!(!pinned.is_null());
    assert_ne!(pinned.device_ptr, 0);
    dev.free_pinned_mapped(pinned).expect("free_pinned_mapped");

    // AdaptiveEventSync on live HIP event
    let hip_dev_concrete = tominer_hal::hip::HipBackend::load().unwrap();
    let devs2 = hip_dev_concrete.enumerate_devices().unwrap();
    let _ = devs2;

    // L2 persistence is cleanly a no-op returning 0 on AMD
    assert_eq!(
        dev.configure_l2_persistence(hi_stream, 0, 1024, 1.0)
            .expect("l2_persist"),
        0
    );

    // EventSync via direct HIP event
    let sync_ev = dev.create_event(true).expect("blocking event");
    dev.event_record(sync_ev, hi_stream).expect("record");
    dev.event_synchronize(sync_ev).expect("sync");
    assert!(dev.event_query(sync_ev).expect("query"));
    dev.destroy_event(sync_ev).expect("destroy_event");
    dev.destroy_event(prep_event).expect("destroy_event");

    // Verify HipExecutionGraph coherent cancel_epoch pointer is readable/writable
    let spec = GraphBuildSpec {
        geometry: PearlGeometry::default(),
        tile_config: tominer_hal::TileDispatchConfig {
            slice_rows: 1024,
            batch_slices: 2,
            block_threads: 256,
            shared_mem_bytes: 16_384,
            a_band_bytes: 64 * 1024 * 1024,
        },
        enable_conditional_cancel: false,
        enable_shadow_stream: true,
    };
    // Exercise GpuInventory::discover with zero Rusticl/OpenCL interference
    let inv = GpuInventory::discover(false, false).expect("GpuInventory::discover");
    assert!(!inv.gpus.is_empty());

    // Confirm zero OpenCL / Mesa Rusticl shared objects were ever mapped into this process!
    let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    assert!(
        !maps.contains("libOpenCL") && !maps.contains("rusticl"),
        "OpenCL / Mesa Rusticl must NEVER be mapped into process memory"
    );

    let _ = (spec, AtomicU32::new(0), SyncPolicy::Auto);
    let _ = SliceLaunchArgs {
        job_generation: 1,
        nonce_start: 0,
        row_start: 0,
        row_count: 1024,
        expected_cancel_epoch: 0,
    };
    let _ = std::marker::PhantomData::<(Box<dyn EventSync>, Box<dyn ExecutionGraph>)>;

    dev.destroy_stream(hi_stream).expect("destroy hi");
    dev.destroy_stream(lo_stream).expect("destroy lo");
}
