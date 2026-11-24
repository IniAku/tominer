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

#[test]
fn partial_frame_across_poll_timeouts_does_not_desync_server() {
    use std::io::Write;
    use std::os::unix::net::UnixStream;
    use tominer_hwmon::{
        read_helper_frame, write_helper_frame, OcHelperRequest, OcHelperResponse,
        HELPER_IPC_PROTOCOL_VERSION,
    };

    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("oc-split-frame.sock");
    let pci0 = PciBusId::parse("09:00.0").unwrap();
    let pin0 = DevicePin {
        pci_bus_id: pci0.clone(),
        uuid: Some("AMD-SPLIT-UUID".into()),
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

    let mut raw_stream = UnixStream::connect(&sock_path).unwrap();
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

    // Serialize ApplyOc into raw wire bytes and dribble it across TWO >200 ms poll timeouts!
    let mut wire = Vec::new();
    write_helper_frame(
        &mut wire,
        &OcHelperRequest::ApplyOc {
            pci_bus_id: pci0.clone(),
            uuid: pin0.uuid.clone(),
            spec: GpuOcSpec {
                lcore_mhz: Some(2150),
                lmem_mhz: Some(500),
                ..Default::default()
            },
        },
    )
    .unwrap();

    // Chunk 1: first 2 bytes of the 4-byte length header, then pause > 200 ms READ_POLL_SLICE.
    raw_stream.write_all(&wire[..2]).unwrap();
    raw_stream.flush().unwrap();
    thread::sleep(Duration::from_millis(260));

    // Chunk 2: remaining 2 header bytes + half of JSON payload, then pause > 200 ms again.
    let mid = 4 + (wire.len() - 4) / 2;
    raw_stream.write_all(&wire[2..mid]).unwrap();
    raw_stream.flush().unwrap();
    thread::sleep(Duration::from_millis(260));

    // Chunk 3: remainder of JSON payload.
    raw_stream.write_all(&wire[mid..]).unwrap();
    raw_stream.flush().unwrap();

    let resp: OcHelperResponse = read_helper_frame(&mut raw_stream).unwrap();
    assert!(
        matches!(
            resp,
            OcHelperResponse::OcApplied { ref result } if result.status == OcApplyStatus::Applied
        ),
        "expected OcApplied after split frame, got {resp:?}"
    );
    assert_eq!(backend.applied.lock().unwrap().len(), 1);

    // Follow-up Heartbeat proves stream remained completely synchronized.
    write_helper_frame(&mut raw_stream, &OcHelperRequest::Heartbeat).unwrap();
    let hb_resp: OcHelperResponse = read_helper_frame(&mut raw_stream).unwrap();
    assert_eq!(hb_resp, OcHelperResponse::HeartbeatAck);

    drop(raw_stream);
    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn oc_controller_heartbeat_keeps_helper_dead_man_lease_alive() {
    use tominer_hwmon::OcController;

    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("oc-heartbeat-lease.sock");
    let pci0 = PciBusId::parse("09:00.0").unwrap();
    let pin0 = DevicePin {
        pci_bus_id: pci0.clone(),
        uuid: Some("AMD-HB-UUID".into()),
    };
    let backend = Arc::new(MockOcBackend::with_devices([pin0.clone()]));

    let config = OcHelperConfig {
        socket_path: sock_path.clone(),
        allow_uids: vec![current_euid()],
        lease_duration: Duration::from_millis(250),
        ..Default::default()
    };
    let server = OcHelperServer::bind(config, backend.clone()).unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_srv = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        server.run_until(&shutdown_srv);
    });

    let client = Arc::new(OcHelperClient::connect(&sock_path, vec![pin0.clone()]).unwrap());
    let mut controller = OcController::new(client);
    let res = controller
        .apply_pinned(
            &pin0,
            &GpuOcSpec {
                lcore_mhz: Some(2100),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(res.status, OcApplyStatus::Applied);

    // Renew lease for >2x lease_duration via OcController::heartbeat().
    for _ in 0..6 {
        thread::sleep(Duration::from_millis(80));
        controller.heartbeat().unwrap();
        assert!(
            backend.rolled_back.lock().unwrap().is_empty(),
            "heartbeat must keep dead-man lease alive"
        );
    }

    // Now stop sending heartbeats; server must auto-rollback once 250 ms lease expires.
    let start = Instant::now();
    let mut rolled_back = false;
    while start.elapsed() < Duration::from_millis(800) {
        if !backend.rolled_back.lock().unwrap().is_empty() {
            rolled_back = true;
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }
    assert!(rolled_back, "expected dead-man rollback after heartbeats stopped");

    // Avoid drop rollback racing with already-closed server connection.
    let _ = controller.rollback_for_exit(true);
    shutdown.store(true, Ordering::Release);
    handle.join().unwrap();
}

#[test]
fn unix_socket_bind_rejects_symlink_and_writable_parents_and_preexisting_symlinks() {
    use std::os::unix::fs::{symlink, PermissionsExt};

    let dir = tempfile::tempdir().unwrap();
    let pci0 = PciBusId::parse("09:00.0").unwrap();
    let backend = Arc::new(MockOcBackend::with_devices([DevicePin {
        pci_bus_id: pci0,
        uuid: Some("AMD-SEC".into()),
    }]));

    // 1. Symlink parent component must be rejected.
    let real_parent = dir.path().join("real_parent");
    std::fs::create_dir(&real_parent).unwrap();
    std::fs::set_permissions(&real_parent, std::fs::Permissions::from_mode(0o700)).unwrap();
    let link_parent = dir.path().join("link_parent");
    symlink(&real_parent, &link_parent).unwrap();
    let err_symlink_parent = OcHelperServer::bind(
        OcHelperConfig {
            socket_path: link_parent.join("oc.sock"),
            allow_uids: vec![current_euid()],
            ..Default::default()
        },
        backend.clone(),
    )
    .err()
    .expect("symlink parent must be rejected");
    assert!(err_symlink_parent.to_string().contains("symlink"));

    // 2. Group-writable (0o770), world-writable (0o777), and sticky world-writable (0o1777)
    // parent directories must all be rejected.
    for (name, bad_mode) in [
        ("group_w", 0o770),
        ("world_w", 0o777),
        ("sticky_world_w", 0o1777),
    ] {
        let bad_dir = dir.path().join(name);
        std::fs::create_dir(&bad_dir).unwrap();
        std::fs::set_permissions(&bad_dir, std::fs::Permissions::from_mode(bad_mode)).unwrap();
        let err = OcHelperServer::bind(
            OcHelperConfig {
                socket_path: bad_dir.join("oc.sock"),
                allow_uids: vec![current_euid()],
                ..Default::default()
            },
            backend.clone(),
        )
        .err()
        .expect("group/world-writable parent must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("world-writable"),
            "unexpected error for {name}: {msg}"
        );
    }

    // 3. Binding directly inside shared world-writable /tmp must be rejected.
    let tmp_sock = std::path::PathBuf::from(format!(
        "/tmp/tominer-toctou-reject-{}.sock",
        std::process::id()
    ));
    let err_tmp = OcHelperServer::bind(
        OcHelperConfig {
            socket_path: tmp_sock,
            allow_uids: vec![current_euid()],
            ..Default::default()
        },
        backend.clone(),
    )
    .err()
    .expect("direct bind inside /tmp must be rejected");
    assert!(err_tmp.to_string().contains("group- or world-writable"));

    // 4. Pre-existing symlink at target socket path must be rejected without modifying target file.
    let victim = real_parent.join("victim.txt");
    std::fs::write(&victim, "untouched").unwrap();
    std::fs::set_permissions(&victim, std::fs::Permissions::from_mode(0o600)).unwrap();
    let sock_link = real_parent.join("sym.sock");
    symlink(&victim, &sock_link).unwrap();
    let err_link_target = OcHelperServer::bind(
        OcHelperConfig {
            socket_path: sock_link,
            socket_mode: 0o660,
            allow_uids: vec![current_euid()],
            ..Default::default()
        },
        backend.clone(),
    )
    .err()
    .expect("pre-existing symlink at socket path must be rejected");
    assert!(err_link_target.to_string().contains("non-socket"));
    let victim_mode = std::fs::metadata(&victim).unwrap().permissions().mode() & 0o777;
    assert_eq!(victim_mode, 0o600, "victim permissions must not be altered");

    // 5. Safe 0o700 owned parent binds cleanly with requested 0o660 mode.
    let ok_sock = real_parent.join("safe.sock");
    let srv = OcHelperServer::bind(
        OcHelperConfig {
            socket_path: ok_sock.clone(),
            socket_mode: 0o660,
            allow_uids: vec![current_euid()],
            ..Default::default()
        },
        backend,
    )
    .unwrap();
    let sock_mode = std::fs::symlink_metadata(&ok_sock)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(sock_mode, 0o660);
    drop(srv);
    assert!(!ok_sock.exists(), "Drop must clean up bound socket");
}
