#![cfg(unix)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use tominer_core::types::PciBusId;
use tominer_hwmon::{
    DevicePin, GpuOcSpec, MockOcBackend, OcApplyStatus, OcBackend, OcError, OcHelperClient,
};
use tominer_oc_helper::server::{current_euid, OcHelperServer};
use tominer_oc_helper::OcHelperConfig;

#[test]
fn handshake_apply_fan_snapshot_and_validation_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("oc-helper.sock");

    let pci0 = PciBusId::parse("09:00.0").unwrap();
    let pin0 = DevicePin {
        pci_bus_id: pci0.clone(),
        uuid: Some("AMD-6700XT-UUID".into()),
    };
    let backend = Arc::new(MockOcBackend::with_devices([pin0.clone()]));

    let config = OcHelperConfig {
        socket_path: sock_path.clone(),
        allow_uids: vec![current_euid()],
        lease_duration: Duration::from_secs(5),
        ..Default::default()
    };
    let server = OcHelperServer::bind(config, backend.clone()).unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_srv = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        server.run_until(&shutdown_srv);
    });

    let client = OcHelperClient::connect(&sock_path, vec![pin0.clone()]).unwrap();
    client.send_heartbeat().unwrap();

    let spec = GpuOcSpec {
        lcore_mhz: Some(2100),
        lmem_mhz: Some(1000),
        vddc_offset_mv: Some(-75),
        ..Default::default()
    };
    let dummy_base = backend.capture_baseline(&pin0).unwrap();
    let apply_res = client.apply_oc(&pin0, &dummy_base, &spec).unwrap();
    assert_eq!(apply_res.status, OcApplyStatus::Applied);
    assert_eq!(apply_res.applied_lock_mhz, Some(1000));

    client.set_fan_duty(&pin0, 65).unwrap();

    // Verify invalid vddc_offset = +50 mV is rejected cleanly without mutating backend.
    let bad_spec = GpuOcSpec {
        vddc_offset_mv: Some(50),
        ..Default::default()
    };
    let bad_err = client.apply_oc(&pin0, &dummy_base, &bad_spec).unwrap_err();
    assert!(
        matches!(bad_err, OcError::Backend(ref msg) if msg.contains("validation")),
        "expected validation error, got: {bad_err:?}"
    );

    // QuerySnapshot must reflect the captured baseline and valid applied spec + fan duty.
    let (baseline, current) = client.query_snapshot(&pci0).unwrap();
    assert!(baseline.is_some());
    assert_eq!(baseline.unwrap().pin, pin0);
    let current = current.expect("current spec must be recorded");
    assert_eq!(current.lcore_mhz, Some(2100));
    assert_eq!(current.lmem_mhz, Some(1000));
    assert_eq!(current.vddc_offset_mv, Some(-75));
    assert_eq!(current.fan_pct, Some(65));

    // Verify backend received exact mutations and did not record the invalid spec.
    {
        let applied = backend.applied.lock().unwrap();
        assert_eq!(applied.len(), 1);
        assert_eq!(applied[0], (pci0.clone(), spec));
    }
    {
        let fans = backend.fan_updates.lock().unwrap();
        assert_eq!(*fans, vec![(pci0.clone(), 65)]);
    }

    client.rollback_all_remote().unwrap();
    assert_eq!(*backend.rolled_back.lock().unwrap(), vec![pci0]);

    drop(client);
    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn unauthorized_uid_allowlist_drops_connection_immediately() {
    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("oc-unauth.sock");

    let pci0 = PciBusId::parse("09:00.0").unwrap();
    let pin0 = DevicePin {
        pci_bus_id: pci0,
        uuid: Some("AMD-UUID".into()),
    };
    let backend = Arc::new(MockOcBackend::with_devices([pin0.clone()]));

    // Configure an impossible UID so current process UID is rejected.
    let impossible_uid = u32::MAX - 1;
    assert_ne!(current_euid(), impossible_uid);

    let config = OcHelperConfig {
        socket_path: sock_path.clone(),
        allow_uids: vec![impossible_uid],
        lease_duration: Duration::from_secs(5),
        ..Default::default()
    };
    let server = OcHelperServer::bind(config, backend).unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_srv = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        server.run_until(&shutdown_srv);
    });

    let err = match OcHelperClient::connect(&sock_path, vec![pin0]) {
        Ok(_) => panic!("unauthorized client connection must fail"),
        Err(e) => e,
    };
    assert!(
        matches!(err, OcError::Io(_)),
        "expected immediate socket drop (Io error), got: {err:?}"
    );

    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn dead_man_auto_rollback_on_abrupt_disconnect() {
    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("oc-deadman-eof.sock");

    let pci0 = PciBusId::parse("09:00.0").unwrap();
    let pin0 = DevicePin {
        pci_bus_id: pci0.clone(),
        uuid: Some("AMD-UUID".into()),
    };
    let backend = Arc::new(MockOcBackend::with_devices([pin0.clone()]));

    let config = OcHelperConfig {
        socket_path: sock_path.clone(),
        allow_uids: vec![current_euid()],
        lease_duration: Duration::from_secs(15),
        ..Default::default()
    };
    let server = OcHelperServer::bind(config, backend.clone()).unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_srv = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        server.run_until(&shutdown_srv);
    });

    let client = OcHelperClient::connect(&sock_path, vec![pin0.clone()]).unwrap();
    let dummy_base = backend.capture_baseline(&pin0).unwrap();
    let spec = GpuOcSpec {
        lcore_mhz: Some(2000),
        ..Default::default()
    };
    let res = client.apply_oc(&pin0, &dummy_base, &spec).unwrap();
    assert_eq!(res.status, OcApplyStatus::Applied);
    assert!(backend.rolled_back.lock().unwrap().is_empty());

    // Abruptly drop socket without calling rollback_all_remote().
    let dropped_at = Instant::now();
    drop(client);

    let mut rolled_back = false;
    while dropped_at.elapsed() < Duration::from_millis(500) {
        if !backend.rolled_back.lock().unwrap().is_empty() {
            rolled_back = true;
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        rolled_back,
        "server must auto-rollback within < 500 ms of abrupt client disconnect"
    );
    assert_eq!(*backend.rolled_back.lock().unwrap(), vec![pci0]);

    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn dead_man_lease_timeout_triggers_auto_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("oc-deadman-lease.sock");

    let pci0 = PciBusId::parse("09:00.0").unwrap();
    let pin0 = DevicePin {
        pci_bus_id: pci0.clone(),
        uuid: Some("AMD-UUID".into()),
    };
    let backend = Arc::new(MockOcBackend::with_devices([pin0.clone()]));

    let config = OcHelperConfig {
        socket_path: sock_path.clone(),
        allow_uids: vec![current_euid()],
        lease_duration: Duration::from_millis(200),
        ..Default::default()
    };
    let server = OcHelperServer::bind(config, backend.clone()).unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_srv = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        server.run_until(&shutdown_srv);
    });

    let client = OcHelperClient::connect(&sock_path, vec![pin0.clone()]).unwrap();
    let dummy_base = backend.capture_baseline(&pin0).unwrap();
    let spec = GpuOcSpec {
        lmem_mhz: Some(900),
        ..Default::default()
    };
    client.apply_oc(&pin0, &dummy_base, &spec).unwrap();

    // Keep client alive without sending Heartbeat past the 200ms lease.
    let start = Instant::now();
    let mut rolled_back = false;
    while start.elapsed() < Duration::from_millis(800) {
        if !backend.rolled_back.lock().unwrap().is_empty() {
            rolled_back = true;
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }
    assert!(
        rolled_back,
        "server must auto-rollback when client lease expires without heartbeat"
    );
    assert_eq!(*backend.rolled_back.lock().unwrap(), vec![pci0]);

    drop(client);
    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn enforces_handshake_pinning_repeat_handshake_rollback_and_state_dir_persistence() {
    use std::os::unix::net::UnixStream;
    use tominer_hwmon::{
        read_helper_frame, write_helper_frame, OcHelperRequest, OcHelperResponse,
        HELPER_IPC_PROTOCOL_VERSION, OC_BASELINE_FILENAME,
    };

    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("oc-hardened.sock");
    let state_dir = dir.path().join("state");

    let pci0 = PciBusId::parse("09:00.0").unwrap();
    let pci_unpinned = PciBusId::parse("0a:00.0").unwrap();
    let pin0 = DevicePin {
        pci_bus_id: pci0.clone(),
        uuid: Some("AMD-PINNED".into()),
    };
    let pin_unpinned = DevicePin {
        pci_bus_id: pci_unpinned.clone(),
        uuid: Some("AMD-UNPINNED".into()),
    };
    let backend = Arc::new(MockOcBackend::with_devices([
        pin0.clone(),
        pin_unpinned.clone(),
    ]));

    let config = OcHelperConfig {
        socket_path: sock_path.clone(),
        socket_mode: 0o600,
        allow_uids: vec![current_euid()],
        lease_duration: Duration::from_secs(5),
        state_dir: Some(state_dir.clone()),
        ..Default::default()
    };
    let server = OcHelperServer::bind(config, backend.clone()).unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_srv = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        server.run_until(&shutdown_srv);
    });

    // 1. Pre-handshake RollbackDevice, RollbackAll, QuerySnapshot must all fail with not_handshaked.
    let mut raw_stream = UnixStream::connect(&sock_path).unwrap();
    for pre_req in [
        OcHelperRequest::QuerySnapshot {
            pci_bus_id: pci0.clone(),
        },
        OcHelperRequest::RollbackDevice {
            pci_bus_id: pci0.clone(),
        },
        OcHelperRequest::RollbackAll,
    ] {
        write_helper_frame(&mut raw_stream, &pre_req).unwrap();
        let resp: OcHelperResponse = read_helper_frame(&mut raw_stream).unwrap();
        assert!(
            matches!(resp, OcHelperResponse::Error { ref code, .. } if code == "not_handshaked"),
            "expected not_handshaked for {pre_req:?}, got {resp:?}"
        );
    }

    // 2. Handshake pinning only pci0.
    write_helper_frame(
        &mut raw_stream,
        &OcHelperRequest::Handshake {
            protocol_version: HELPER_IPC_PROTOCOL_VERSION,
            miner_pid: std::process::id(),
            devices: vec![pin0.clone()],
        },
    )
    .unwrap();
    let ack: OcHelperResponse = read_helper_frame(&mut raw_stream).unwrap();
    assert!(matches!(ack, OcHelperResponse::HandshakeAck { .. }));

    // 3. ApplyOc targeting unpinned pci_unpinned must be rejected!
    write_helper_frame(
        &mut raw_stream,
        &OcHelperRequest::ApplyOc {
            pci_bus_id: pci_unpinned.clone(),
            uuid: pin_unpinned.uuid.clone(),
            spec: GpuOcSpec {
                lcore_mhz: Some(2000),
                ..Default::default()
            },
        },
    )
    .unwrap();
    let resp: OcHelperResponse = read_helper_frame(&mut raw_stream).unwrap();
    assert!(
        matches!(resp, OcHelperResponse::Error { ref code, .. } if code == "device_not_found"),
        "expected device_not_found for unpinned PCI, got {resp:?}"
    );

    // 4. ApplyOc targeting pinned pci0 succeeds and persists oc-baseline.json in state_dir.
    write_helper_frame(
        &mut raw_stream,
        &OcHelperRequest::ApplyOc {
            pci_bus_id: pci0.clone(),
            uuid: pin0.uuid.clone(),
            spec: GpuOcSpec {
                lcore_mhz: Some(2000),
                ..Default::default()
            },
        },
    )
    .unwrap();
    let resp: OcHelperResponse = read_helper_frame(&mut raw_stream).unwrap();
    assert!(matches!(resp, OcHelperResponse::OcApplied { .. }));
    assert!(state_dir.join(OC_BASELINE_FILENAME).exists());

    // 5. Repeat Handshake rolls back active OC before clearing pinned_devices.
    assert!(backend.rolled_back.lock().unwrap().is_empty());
    write_helper_frame(
        &mut raw_stream,
        &OcHelperRequest::Handshake {
            protocol_version: HELPER_IPC_PROTOCOL_VERSION,
            miner_pid: std::process::id(),
            devices: vec![pin_unpinned],
        },
    )
    .unwrap();
    let ack2: OcHelperResponse = read_helper_frame(&mut raw_stream).unwrap();
    assert!(matches!(ack2, OcHelperResponse::HandshakeAck { .. }));
    assert_eq!(*backend.rolled_back.lock().unwrap(), vec![pci0]);

    drop(raw_stream);
    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}
