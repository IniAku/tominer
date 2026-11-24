//! End-to-end HTTP integration tests for `tominer-api` (`API-01` verification contract).

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arc_swap::ArcSwap;
use http::{header, Method, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper_util::rt::TokioIo;
use serde_json::Value;
use tempfile::TempDir;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

use tominer_api::{serve_listener, ApiState, DefaultControlBridge};
use tominer_core::config::{
    load_overlay, overlay_path, resolve_config, write_overlay_atomic, CliOverrides,
    ConfigOverlay, EnvConfig, OverlayConfigSection, OverlayFanSetting, OverlayGpuOc,
    ResolvedConfig,
};
use tominer_core::exit_codes::MAX_RECONFIGS_PER_HOUR;
use tominer_core::pause_mask::RigPauseTable;
use tominer_core::types::{
    DeviceVendor, GpuLifecycleState, GpuRuntimeSnapshot, GpuSensors, PauseReason, PciBusId,
    PoolRuntimeSnapshot, RigRuntimeSnapshot, RuntimeStage,
};

struct TestServer {
    addr: SocketAddr,
    state: Arc<ApiState>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    _state_dir: TempDir,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

fn sample_snapshot(stage: RuntimeStage) -> RigRuntimeSnapshot {
    let pool = PoolRuntimeSnapshot {
        url: "stratum+ssl://prl.example.invalid:8048".to_string(),
        ping_ms: Some(24),
        difficulty: Some(4096.0),
        connected: true,
        user: "prl1qexamplewallet".to_string(),
        wallet: "prl1qexamplewallet".to_string(),
        worker: "rig01".to_string(),
        index: 0,
        pools: vec![
            "stratum+ssl://prl.example.invalid:8048".to_string(),
            "stratum+tcp://backup.example.invalid:1200".to_string(),
        ],
    };

    let gpu0 = GpuRuntimeSnapshot {
        id: 0,
        name: "NVIDIA GeForce RTX 4080".to_string(),
        vendor: DeviceVendor::Nvidia,
        arch: "sm_89".to_string(),
        pci_bus_id: PciBusId::parse("01:00.0").unwrap(),
        sensors: GpuSensors {
            utilization_pct: Some(100),
            temperature_c: Some(61.0),
            hotspot_c: Some(70.5),
            memory_temp_c: None,
            fan_pct: Some(58),
            fan_rpm: Some(1640),
            power_w: Some(223.8),
            mem_clock_mhz: Some(405),
            core_clock_mhz: Some(2280),
        },
        hashrate: 403.10,
        hashrate_per_watt: Some(1.8012),
        accepted_shares: 304,
        invalid_shares: 1,
        compute_errors: 0,
        status: GpuLifecycleState::Mining,
        paused_by: vec![],
        error: None,
        quarantined_vram_mib: 0,
        active_lane: Some("sm_89_mem405".to_string()),
    };

    let gpu1 = GpuRuntimeSnapshot {
        id: 1,
        name: "AMD Radeon RX 6700 XT".to_string(),
        vendor: DeviceVendor::Amd,
        arch: "gfx1031".to_string(),
        pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
        sensors: GpuSensors::default(), // all None -> must be JSON null & omitted in /metrics
        hashrate: 0.0,
        hashrate_per_watt: None,
        accepted_shares: 108,
        invalid_shares: 0,
        compute_errors: 2,
        status: GpuLifecycleState::Faulted,
        paused_by: vec![],
        error: Some("HIP_ERROR_ECC_UNCORRECTABLE".to_string()),
        quarantined_vram_mib: 128,
        active_lane: Some("rdna2_dot4_gfx1031".to_string()),
    };

    let mut snap = RigRuntimeSnapshot::new("1.0.0", pool, vec![gpu0, gpu1]);
    snap.uptime = 3612;
    snap.stage = stage;
    snap.hashrate = 403.10;
    snap.accepted_shares = 412;
    snap.invalid_shares = 1;
    snap
}

fn build_resolved_config(
    state_dir: &Path,
    api_key: Option<&str>,
    api_control: Option<&str>,
    proxy: Option<&str>,
    api_stats_html: bool,
) -> Arc<ResolvedConfig> {
    let cli = CliOverrides {
        urls: Some(vec![
            "stratum+ssl://prl.example.invalid:8048".to_string(),
            "stratum+tcp://backup.example.invalid:1200".to_string(),
        ]),
        user: Some("prl1qexamplewallet".to_string()),
        worker: Some("rig01".to_string()),
        api_key: api_key.map(ToString::to_string),
        api_control: api_control.map(ToString::to_string),
        api_stats_html: Some(api_stats_html),
        proxy: proxy.map(ToString::to_string),
        state_dir: Some(state_dir.to_path_buf()),
        ..Default::default()
    };

    Arc::new(resolve_config(&cli, None, None, &EnvConfig::default()).expect("valid test config"))
}

async fn spawn_test_server(
    stage: RuntimeStage,
    api_key: Option<&str>,
    api_control: Option<&str>,
    proxy: Option<&str>,
    api_stats_html: bool,
    reconfig_count: u32,
    reconfig_last_ago: Option<u64>,
) -> (TestServer, Arc<AtomicUsize>) {
    let state_dir = tempfile::tempdir().unwrap();
    let cfg = build_resolved_config(
        state_dir.path(),
        api_key,
        api_control,
        proxy,
        api_stats_html,
    );
    let snap = Arc::new(ArcSwap::from_pointee(sample_snapshot(stage)));

    let reload_hits = Arc::new(AtomicUsize::new(0));
    let reload_hits_cb = Arc::clone(&reload_hits);
    let bridge = Arc::new(
        DefaultControlBridge::new(Arc::clone(&snap)).with_on_reload_exit_73(move || {
            reload_hits_cb.fetch_add(1, Ordering::SeqCst);
        }),
    );

    let api_state = Arc::new(ApiState::new(
        snap,
        cfg,
        bridge,
        "1.0.0",
        reconfig_count,
        reconfig_last_ago,
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let state_clone = Arc::clone(&api_state);
    tokio::spawn(async move {
        serve_listener(listener, state_clone, async move {
            let _ = shutdown_rx.await;
        })
        .await
        .unwrap();
    });

    (
        TestServer {
            addr,
            state: api_state,
            shutdown_tx: Some(shutdown_tx),
            _state_dir: state_dir,
        },
        reload_hits,
    )
}

async fn send_request(
    addr: SocketAddr,
    method: Method,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
) -> (StatusCode, http::HeaderMap, Vec<u8>) {
    let stream = TcpStream::connect(addr).await.unwrap();
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header(header::HOST, addr.to_string());
    for &(k, v) in headers {
        builder = builder.header(k, v);
    }
    let body_bytes = body.map(Bytes::copy_from_slice).unwrap_or_default();
    let req = builder.body(Full::new(body_bytes)).unwrap();

    let resp = sender.send_request(req).await.unwrap();
    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let collected = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    (status, resp_headers, collected)
}

#[tokio::test]
async fn public_health_and_readyz_transition_without_auth() {
    let (srv, _) = spawn_test_server(
        RuntimeStage::GpuSelftest,
        Some("super-secret-key"),
        None,
        None,
        false,
        0,
        None,
    )
    .await;

    // GET /health is always 200 without credentials
    let (status, _, body) = send_request(srv.addr, Method::GET, "/health", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["ok"], true);
    assert_eq!(json["version"], "1.0.0");

    // GET /readyz is 503 pre-selftest without credentials
    let (status, _, body) = send_request(srv.addr, Method::GET, "/readyz", &[], None).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["ready"], false);
    assert_eq!(json["stage"], "gpu_selftest");
    assert_eq!(json["gpus_total"], 2);
    assert_eq!(json["gpus_ready"], 1);

    // Transition snapshot stage -> Mining; GPU 1 stays Faulted -> /readyz becomes 200
    srv.state.snapshot.rcu(|cur| {
        let mut next = (**cur).clone();
        next.stage = RuntimeStage::Mining;
        next
    });

    let (status, _, body) = send_request(srv.addr, Method::GET, "/readyz", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["ready"], true);
    assert_eq!(json["stage"], "mining");
    assert_eq!(json["gpus_total"], 2);
    assert_eq!(json["gpus_ready"], 1);
}

#[tokio::test]
async fn auth_enforces_401_headers_and_accepts_x_api_key_or_bearer() {
    let (srv, _) = spawn_test_server(
        RuntimeStage::Mining,
        Some("secret-token-123"),
        None,
        None,
        false,
        0,
        None,
    )
    .await;

    for path in ["/summary", "/metrics"] {
        // Missing key -> 401 + WWW-Authenticate: Bearer + Content-Length: 0 + empty body
        let (status, headers, body) = send_request(srv.addr, Method::GET, path, &[], None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "path {path}");
        assert_eq!(
            headers
                .get(header::WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok()),
            Some("Bearer")
        );
        assert_eq!(
            headers
                .get(header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok()),
            Some("0")
        );
        assert!(body.is_empty(), "401 body must be empty for {path}");

        // Wrong key -> 401
        let (status, _, _) = send_request(
            srv.addr,
            Method::GET,
            path,
            &[("X-API-Key", "wrong-key")],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        // Correct X-API-Key -> 200
        let (status, _, _) = send_request(
            srv.addr,
            Method::GET,
            path,
            &[("X-API-Key", "secret-token-123")],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        // Correct Authorization: Bearer -> 200
        let (status, _, _) = send_request(
            srv.addr,
            Method::GET,
            path,
            &[("Authorization", "Bearer secret-token-123")],
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }
}

#[tokio::test]
async fn summary_and_metrics_enforce_null_sensors_and_explicit_gpu_errors() {
    let (srv, _) =
        spawn_test_server(RuntimeStage::Mining, None, None, None, false, 0, None).await;

    // GET /summary assertions
    let (status, _, body) = send_request(srv.addr, Method::GET, "/summary", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let summary: Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(summary["schema_version"], 1);
    assert_eq!(summary["algo"], "pearl");
    assert_eq!(summary["dev_fee_percent"], 0.0);
    assert_eq!(summary["gpus"][0]["status"], "mining");
    assert_eq!(summary["gpus"][0]["error"], Value::Null);
    assert_eq!(summary["gpus"][0]["memory_temp_c"], Value::Null);

    // GPU 1 has all sensors None -> strictly JSON null (never 0) + explicit fault status & error
    for sensor_key in [
        "utilization_pct",
        "temperature_c",
        "hotspot_c",
        "memory_temp_c",
        "fan_pct",
        "fan_rpm",
        "power_w",
        "mem_clock_mhz",
        "core_clock_mhz",
        "hashrate_per_watt",
    ] {
        assert_eq!(
            summary["gpus"][1][sensor_key],
            Value::Null,
            "missing sensor {sensor_key} must serialize as null"
        );
    }
    assert_eq!(summary["gpus"][1]["status"], "faulted");
    assert_eq!(summary["gpus"][1]["error"], "HIP_ERROR_ECC_UNCORRECTABLE");

    // GET /metrics assertions
    let (status, headers, body) = send_request(srv.addr, Method::GET, "/metrics", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("text/plain; version=0.0.4; charset=utf-8")
    );
    let text = String::from_utf8(body).unwrap();
    assert!(text.contains("prl_miner_up 1"));
    assert!(text.contains("prl_miner_uptime_seconds 3612"));
    assert!(text.contains("prl_pool_connected{pool_index=\"0\",url=\"stratum+ssl://prl.example.invalid:8048\"} 1"));
    assert!(text.contains("prl_pool_difficulty 4096"));
    assert!(text.contains("prl_pool_ping_milliseconds 24"));
    // GPU 0 present sensors emitted
    assert!(text.contains("prl_gpu_temperature_celsius{gpu=\"0\",pci_bus_id=\"0000:01:00.0\",sensor=\"core\"} 61.0"));
    assert!(text.contains("prl_gpu_temperature_celsius{gpu=\"0\",pci_bus_id=\"0000:01:00.0\",sensor=\"hotspot\"} 70.5"));
    assert!(text.contains("prl_gpu_power_watts{gpu=\"0\",pci_bus_id=\"0000:01:00.0\"} 223.8"));
    assert!(text.contains("prl_gpu_fan_percent{gpu=\"0\",pci_bus_id=\"0000:01:00.0\"} 58"));
    assert!(text.contains("prl_gpu_clock_mhz{gpu=\"0\",pci_bus_id=\"0000:01:00.0\",domain=\"core\"} 2280"));
    assert!(text.contains("prl_gpu_clock_mhz{gpu=\"0\",pci_bus_id=\"0000:01:00.0\",domain=\"mem\"} 405"));
    // GPU 1 has None sensors -> strictly omitted (never 0!)
    assert!(!text.contains("sensor=\"memory\""));
    assert!(!text.contains("prl_gpu_temperature_celsius{gpu=\"1\""));
    assert!(!text.contains("prl_gpu_power_watts{gpu=\"1\""));
    assert!(!text.contains("prl_gpu_fan_percent{gpu=\"1\""));
    assert!(!text.contains("prl_gpu_clock_mhz{gpu=\"1\""));
    // GPU 1 explicit state emitted
    assert!(text.contains("prl_gpu_state{gpu=\"1\",pci_bus_id=\"0000:09:00.0\",state=\"faulted\"} 1"));

    // If ALL GPUs have None sensors and pool difficulty/ping are None, omit metric headers too
    srv.state.snapshot.rcu(|cur| {
        let mut next = (**cur).clone();
        next.pool.difficulty = None;
        next.pool.ping_ms = None;
        next.gpus[0].sensors = GpuSensors::default();
        next
    });
    let (status, _, body) = send_request(srv.addr, Method::GET, "/metrics", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8(body).unwrap();
    assert!(!text.contains("prl_pool_difficulty"));
    assert!(!text.contains("prl_pool_ping_milliseconds"));
    assert!(!text.contains("prl_gpu_temperature_celsius"));
    assert!(!text.contains("prl_gpu_power_watts"));
    assert!(!text.contains("prl_gpu_fan_percent"));
    assert!(!text.contains("prl_gpu_clock_mhz"));
}

#[tokio::test]
async fn control_pause_cooldown_and_ored_thermal_api_mask() {
    // 1. Verify 10 s shared cooldown between POST /control/pause and POST /control/resume
    let (srv, _) = spawn_test_server(
        RuntimeStage::Mining,
        Some("k"),
        Some("pause"),
        None,
        false,
        0,
        None,
    )
    .await;

    // Invalid GPU ID returns 400 without consuming cooldown
    let (status, _, _) = send_request(
        srv.addr,
        Method::POST,
        "/control/pause",
        &[("X-API-Key", "k"), ("Content-Type", "application/json")],
        Some(br#"{"gpus":[99]}"#),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Pause GPU 0 (with empty body? Let's test explicit [0] first, then immediate resume -> 429)
    let (status, _, body) = send_request(
        srv.addr,
        Method::POST,
        "/control/pause",
        &[("X-API-Key", "k"), ("Content-Type", "application/json")],
        Some(br#"{"gpus":[0]}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let arr: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(arr[0]["id"], 0);
    assert_eq!(arr[0]["paused"], true);
    assert_eq!(arr[0]["paused_by"], serde_json::json!(["api"]));

    // Immediate POST /control/resume hits shared 10 s cooldown -> 429 + Retry-After
    let (status, headers, body) = send_request(
        srv.addr,
        Method::POST,
        "/control/resume",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    let retry_after: u64 = headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .unwrap()
        .parse()
        .unwrap();
    assert!((1..=10).contains(&retry_after));
    let err_json: Value = serde_json::from_slice(&body).unwrap();
    assert!(err_json["error"].as_str().unwrap().contains("try again in"));

    // 2. Verify ORed thermal | api mask: POST /control/resume clears ONLY api, leaving thermal active!
    let state_dir = tempfile::tempdir().unwrap();
    let cfg = build_resolved_config(state_dir.path(), Some("k"), Some("pause"), None, false);
    let mut snap_val = sample_snapshot(RuntimeStage::Mining);
    snap_val.gpus[1].status = GpuLifecycleState::Mining;
    snap_val.gpus[1].error = None;
    let snap = Arc::new(ArcSwap::from_pointee(snap_val));

    let pause_table = Arc::new(RigPauseTable::new([
        PciBusId::parse("01:00.0").unwrap(),
        PciBusId::parse("09:00.0").unwrap(),
    ]));
    pause_table
        .get_by_index(0)
        .unwrap()
        .set(PauseReason::Thermal);
    pause_table.get_by_index(0).unwrap().set(PauseReason::Api);
    pause_table.get_by_index(1).unwrap().set(PauseReason::Api);

    snap.rcu(|cur| {
        let mut next = (**cur).clone();
        next.gpus[0].paused_by = pause_table.get_by_index(0).unwrap().active_reasons();
        next.gpus[0].status = GpuLifecycleState::Paused;
        next.gpus[1].paused_by = pause_table.get_by_index(1).unwrap().active_reasons();
        next.gpus[1].status = GpuLifecycleState::Paused;
        next
    });

    let bridge = Arc::new(DefaultControlBridge::new(Arc::clone(&snap)).with_pause_table(pause_table));
    let api_state = Arc::new(ApiState::new(snap, cfg, bridge, "1.0.0", 0, None));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = oneshot::channel();
    tokio::spawn(async move {
        serve_listener(listener, api_state, async move {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });

    // Resume all GPUs (empty body)
    let (status, _, body) = send_request(
        addr,
        Method::POST,
        "/control/resume",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let statuses: Value = serde_json::from_slice(&body).unwrap();
    // GPU 0 MUST remain paused by thermal!
    assert_eq!(statuses[0]["id"], 0);
    assert_eq!(statuses[0]["paused"], true);
    assert_eq!(statuses[0]["paused_by"], serde_json::json!(["thermal"]));
    // GPU 1 had only api -> now unpaused!
    assert_eq!(statuses[1]["id"], 1);
    assert_eq!(statuses[1]["paused"], false);
    assert_eq!(statuses[1]["paused_by"], serde_json::json!([]));

    // Verify /summary reflects GPU 0 paused & GPU 1 mining
    let (status, _, body) =
        send_request(addr, Method::GET, "/summary", &[("X-API-Key", "k")], None).await;
    assert_eq!(status, StatusCode::OK);
    let summary: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(summary["gpus"][0]["status"], "paused");
    assert_eq!(summary["gpus"][0]["paused_by"], serde_json::json!(["thermal"]));
    assert_eq!(summary["gpus"][1]["status"], "mining");
    assert_eq!(summary["gpus"][1]["paused_by"], serde_json::json!([]));

    let _ = tx.send(());
}

#[tokio::test]
async fn control_pool_validation_synchronous_summary_update_and_cooldown() {
    let (srv, _) = spawn_test_server(
        RuntimeStage::Mining,
        Some("k"),
        Some("pool"),
        None,
        false,
        0,
        None,
    )
    .await;

    // Pause control must be 404 since only 'pool' is enabled
    let (status, _, _) = send_request(
        srv.addr,
        Method::POST,
        "/control/pause",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // 400 on empty, ambiguous, invalid action, and out-of-range (none should consume cooldown)
    for bad_body in [
        br#"{}"#.as_slice(),
        br#"{"index":1,"action":"next"}"#.as_slice(),
        br#"{"action":"invalid"}"#.as_slice(),
        br#"{"index":99}"#.as_slice(),
    ] {
        let (status, _, _) = send_request(
            srv.addr,
            Method::POST,
            "/control/pool",
            &[("X-API-Key", "k")],
            Some(bad_body),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    // Valid pool switch to index 1
    let (status, _, body) = send_request(
        srv.addr,
        Method::POST,
        "/control/pool",
        &[("X-API-Key", "k")],
        Some(br#"{"index":1}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp["index"], 1);
    assert_eq!(resp["url"], "stratum+tcp://backup.example.invalid:1200");
    assert_eq!(resp["changed"], true);

    // Immediate next GET /summary MUST reflect pool.index == 1 & pool.url synchronously!
    let (status, _, body) = send_request(
        srv.addr,
        Method::GET,
        "/summary",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let summary: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(summary["pool"]["index"], 1);
    assert_eq!(
        summary["pool"]["url"],
        "stratum+tcp://backup.example.invalid:1200"
    );

    // Immediate GET /control/state matches
    let (status, _, body) = send_request(
        srv.addr,
        Method::GET,
        "/control/state",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let cstate: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(cstate["pool_index"], 1);
    assert_eq!(cstate["pool_count"], 2);

    // Immediate repeat POST /control/pool within 5 s -> 429 + Retry-After
    let (status, headers, _) = send_request(
        srv.addr,
        Method::POST,
        "/control/pool",
        &[("X-API-Key", "k")],
        Some(br#"{"action":"prev"}"#),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    let retry_after: u64 = headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .unwrap()
        .parse()
        .unwrap();
    assert!((1..=5).contains(&retry_after));
}

#[tokio::test]
async fn config_get_redacts_proxy_and_put_delete_overlay_0600_reload_and_cap() {
    let (srv, reload_hits) = spawn_test_server(
        RuntimeStage::Mining,
        Some("k"),
        Some("config"),
        Some("socks5://alice:supersecretpass@127.0.0.1:1080"),
        false,
        MAX_RECONFIGS_PER_HOUR - 2, // 10 reloads used -> 2 remaining before cap of 12
        Some(30),
    )
    .await;

    // GET /config shows provenance & redacted proxy (must NEVER contain password!)
    let (status, _, body) = send_request(
        srv.addr,
        Method::GET,
        "/config",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let raw_text = String::from_utf8(body.clone()).unwrap();
    assert!(
        !raw_text.contains("supersecretpass"),
        "proxy password leaked in GET /config"
    );
    let cfg_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(cfg_json["proxy"], "socks5://***@127.0.0.1:1080");
    assert_eq!(cfg_json["source"]["pools"], "cli");
    assert_eq!(cfg_json["api"]["key_set"], true);
    assert_eq!(cfg_json["api"]["control"], serde_json::json!(["config"]));
    assert_eq!(cfg_json["overlay"], Value::Null);

    // Invalid PUT /config returns 400 and does NOT write overlay or consume reconfig cap
    for bad_payload in [
        br#"{}"#.as_slice(),
        br#"{"pools":[]}"#.as_slice(),
        br#"{"pools":["stratum+proprietary://bad.host:1234"]}"#.as_slice(),
        br#"{"user":""}"#.as_slice(),
        br#"{"worker":"bad worker"}"#.as_slice(),
    ] {
        let (status, _, _) = send_request(
            srv.addr,
            Method::PUT,
            "/config",
            &[("X-API-Key", "k")],
            Some(bad_payload),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    assert!(!overlay_path(&srv.state.state_dir).exists());
    assert_eq!(reload_hits.load(Ordering::SeqCst), 0);

    // Seed an OC section in existing overlay to confirm PUT /config preserves it
    let mut oc_map = BTreeMap::new();
    oc_map.insert(
        "0".to_string(),
        OverlayGpuOc {
            lmem: Some(405),
            ..Default::default()
        },
    );
    write_overlay_atomic(
        &srv.state.state_dir,
        &ConfigOverlay::new("test", None, Some(oc_map)),
    )
    .unwrap();

    // Valid PUT /config (reload #11 of 12) -> writes 0600 config.overlay.json, 202, triggers exit 73
    let (status, _, body) = send_request(
        srv.addr,
        Method::PUT,
        "/config",
        &[("X-API-Key", "k")],
        Some(br#"{"pools":["stratum+tcp://new.example.invalid:3333"],"user":"prl1qnew","worker":"rig99"}"#),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp["reloading"], true);
    assert_eq!(resp["exit_code"], 73);
    assert_eq!(reload_hits.load(Ordering::SeqCst), 1);

    let ov_file = overlay_path(&srv.state.state_dir);
    assert!(ov_file.exists());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&ov_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
    let loaded = load_overlay(&srv.state.state_dir).unwrap().unwrap();
    assert_eq!(
        loaded.config.as_ref().unwrap().user.as_deref(),
        Some("prl1qnew")
    );
    assert!(loaded.oc.is_some(), "existing OC overlay should be preserved");

    // DELETE /config/overlay?part=config (reload #12 of 12) -> removes config part, preserves oc, 202
    let (status, _, body) = send_request(
        srv.addr,
        Method::DELETE,
        "/config/overlay?part=config",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp["reloading"], true);
    assert_eq!(resp["exit_code"], 73);
    assert_eq!(reload_hits.load(Ordering::SeqCst), 2);
    let loaded_after = load_overlay(&srv.state.state_dir).unwrap().unwrap();
    assert!(loaded_after.config.is_none());
    assert!(loaded_after.oc.is_some());

    // Hourly cap reached (12/12): next PUT /config MUST return 429 + Retry-After BEFORE writing disk
    let (status, headers, _) = send_request(
        srv.addr,
        Method::PUT,
        "/config",
        &[("X-API-Key", "k")],
        Some(br#"{"user":"prl1qblocked"}"#),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(headers.contains_key(header::RETRY_AFTER));
    assert_eq!(reload_hits.load(Ordering::SeqCst), 2);
    let unchanged = load_overlay(&srv.state.state_dir).unwrap().unwrap();
    assert!(unchanged.config.is_none(), "blocked PUT must not mutate overlay");

    // Full DELETE /config/overlay also respects cap -> 429 before deleting
    let (status, headers, _) = send_request(
        srv.addr,
        Method::DELETE,
        "/config/overlay",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(headers.contains_key(header::RETRY_AFTER));
    assert!(ov_file.exists(), "blocked DELETE must not delete overlay");
}

#[tokio::test]
async fn config_disabled_returns_404_and_delete_absent_overlay_returns_404() {
    let (srv_no_ctrl, _) =
        spawn_test_server(RuntimeStage::Mining, Some("k"), None, None, false, 0, None).await;

    let (status, _, _) = send_request(
        srv_no_ctrl.addr,
        Method::GET,
        "/config",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let (status, _, _) = send_request(
        srv_no_ctrl.addr,
        Method::GET,
        "/control/state",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let (status, _, _) = send_request(
        srv_no_ctrl.addr,
        Method::GET,
        "/stats",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // With config control enabled: DELETE on absent overlay returns 404 without triggering reload
    let (srv_cfg, reload_hits) = spawn_test_server(
        RuntimeStage::Mining,
        Some("k"),
        Some("config"),
        None,
        true,
        0,
        None,
    )
    .await;

    let (status, _, _) = send_request(
        srv_cfg.addr,
        Method::DELETE,
        "/config/overlay",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(reload_hits.load(Ordering::SeqCst), 0);

    // Also verify /stats HTML dashboard when api_stats_html == true
    let (status, headers, body) = send_request(
        srv_cfg.addr,
        Method::GET,
        "/stats",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers
            .get("Content-Security-Policy")
            .and_then(|v| v.to_str().ok()),
        Some("default-src 'self'; style-src 'unsafe-inline'")
    );
    assert_eq!(
        headers
            .get("X-Content-Type-Options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    let html = String::from_utf8(body).unwrap();
    assert!(html.contains("NVIDIA GeForce RTX 4080"));
    assert!(html.contains("HIP_ERROR_ECC_UNCORRECTABLE"));

    // And full DELETE after a PUT succeeds with 202 and removes file
    let (status, _, _) = send_request(
        srv_cfg.addr,
        Method::PUT,
        "/config",
        &[("X-API-Key", "k")],
        Some(br#"{"user":"prl1qupdated"}"#),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert!(overlay_path(&srv_cfg.state.state_dir).exists());

    let (status, _, _) = send_request(
        srv_cfg.addr,
        Method::DELETE,
        "/config/overlay",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert!(!overlay_path(&srv_cfg.state.state_dir).exists());
    assert_eq!(reload_hits.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn stats_html_auth_csp_null_dash_and_xss_escaping() {
    // Disabled -> 404 even with valid key
    let (srv_off, _) =
        spawn_test_server(RuntimeStage::Mining, Some("k"), None, None, false, 0, None).await;
    let (status, _, _) =
        send_request(srv_off.addr, Method::GET, "/stats", &[("X-API-Key", "k")], None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Enabled -> 401 without key, 200 with key, CSP + nosniff + escaping + em-dash for None
    let (srv_on, _) =
        spawn_test_server(RuntimeStage::Mining, Some("k"), None, None, true, 0, None).await;

    let (status, _, _) = send_request(srv_on.addr, Method::GET, "/stats", &[], None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    srv_on.state.snapshot.rcu(|cur| {
        let mut next = (**cur).clone();
        next.pool.url = "stratum+tcp://pool.local:3333/?a=1&b=2\"'<script>".to_string();
        next.pool.wallet = "prl1q<xss>&\"'".to_string();
        next.gpus[0].name = "RTX <img src=x onerror=alert(1)> & 'test'".to_string();
        next.gpus[1].error = Some("<script>alert('xss')</script>".to_string());
        next
    });

    let (status, headers, body) =
        send_request(srv_on.addr, Method::GET, "/stats", &[("X-API-Key", "k")], None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(
        headers
            .get("Content-Security-Policy")
            .and_then(|v| v.to_str().ok()),
        Some("default-src 'self'; style-src 'unsafe-inline'")
    );
    assert_eq!(
        headers
            .get("X-Content-Type-Options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );

    let html = String::from_utf8(body).unwrap();
    assert!(!html.contains("<script>alert"));
    assert!(!html.contains("<img src=x"));
    assert!(html.contains("&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;"));
    assert!(html.contains("prl1q&lt;xss&gt;&amp;&quot;&#x27;"));
    assert!(html.contains("RTX &lt;img src=x onerror=alert(1)&gt; &amp; &#x27;test&#x27;"));
    assert!(html.contains("—"));
}

#[tokio::test]
async fn control_oc_gates_validation_roundtrip_and_overlay_persistence() {
    // OC disabled (only pause+config enabled) -> 404
    let (srv_no_oc, _) = spawn_test_server(
        RuntimeStage::Mining,
        Some("k"),
        Some("pause,config"),
        None,
        false,
        0,
        None,
    )
    .await;
    let (status, _, _) = send_request(
        srv_no_oc.addr,
        Method::GET,
        "/control/oc",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let (status, _, _) = send_request(
        srv_no_oc.addr,
        Method::PUT,
        "/control/oc/0",
        &[("X-API-Key", "k")],
        Some(br#"{"core":100}"#),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // OC enabled (with zero cooldown for rapid multi-step roundtrip assertions; cooldown is tested separately)
    let state_dir = tempfile::tempdir().unwrap();
    let cfg = build_resolved_config(state_dir.path(), Some("k"), Some("oc"), None, false);
    let snap = Arc::new(ArcSwap::from_pointee(sample_snapshot(RuntimeStage::Mining)));
    let reload_hits = Arc::new(AtomicUsize::new(0));
    let reload_hits_cb = Arc::clone(&reload_hits);
    let bridge = Arc::new(
        DefaultControlBridge::new(Arc::clone(&snap)).with_on_reload_exit_73(move || {
            reload_hits_cb.fetch_add(1, Ordering::SeqCst);
        }),
    );
    let api_state = Arc::new(
        ApiState::new(snap, cfg, bridge, "1.0.0", 0, None)
            .with_oc_cooldown(std::time::Duration::ZERO),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let state_clone = Arc::clone(&api_state);
    tokio::spawn(async move {
        serve_listener(listener, state_clone, async move {
            let _ = shutdown_rx.await;
        })
        .await
        .unwrap();
    });
    let srv = TestServer {
        addr,
        state: api_state,
        shutdown_tx: Some(shutdown_tx),
        _state_dir: state_dir,
    };

    // Seed existing config section in config.overlay.json to verify OC writes preserve it
    let seeded_cfg = OverlayConfigSection {
        pools: Some(vec!["stratum+tcp://seed.example.invalid:3333".to_string()]),
        user: Some("prl1qseed".to_string()),
        worker: Some("rig-seed".to_string()),
        password: None,
    };
    write_overlay_atomic(
        &srv.state.state_dir,
        &ConfigOverlay::new("127.0.0.1", Some(seeded_cfg.clone()), None),
    )
    .unwrap();

    // Unknown GPU index or PCI -> 404
    for bad_path in ["/control/oc/99", "/control/oc/0a:00.0", "/control/oc/not-a-gpu"] {
        let (status, _, _) =
            send_request(srv.addr, Method::GET, bad_path, &[("X-API-Key", "k")], None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "path {bad_path}");
    }

    // Out-of-range bounds -> 400
    for bad_payload in [
        r#"{}"#,
        r#"{"vddc_offset":50}"#,
        r#"{"vddc_offset":-501}"#,
        r#"{"core":4001}"#,
        r#"{"lcore":20001}"#,
        r#"{"mem":-30001}"#,
        r#"{"lmem":30001}"#,
        r#"{"power":"2000W"}"#,
        r#"{"fan":101}"#,
        r#"{"fan":{"target_c":65,"min_pct":80,"max_pct":70}}"#,
    ] {
        let (status, _, body) = send_request(
            srv.addr,
            Method::PUT,
            "/control/oc/0",
            &[("X-API-Key", "k")],
            Some(bad_payload.as_bytes()),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "payload {bad_payload}");
        let err_json: Value = serde_json::from_slice(&body).unwrap();
        assert!(err_json["error"].is_string());
    }

    // PUT /control/oc/0 -> replaces GPU 0 OC, persists 0600 overlay, preserves config, no exit 73
    let (status, _, body) = send_request(
        srv.addr,
        Method::PUT,
        "/control/oc/0",
        &[("X-API-Key", "k")],
        Some(br#"{"core":150,"lmem":405,"vddc_offset":-50,"power":"240W","fan":65}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp["applied"], serde_json::json!([0]));
    assert_eq!(resp["skipped"], serde_json::json!([]));
    assert_eq!(reload_hits.load(Ordering::SeqCst), 0);

    // PATCH /control/oc/01:00.0 -> merges partial update onto GPU 0
    let (status, _, body) = send_request(
        srv.addr,
        Method::PATCH,
        "/control/oc/01:00.0",
        &[("X-API-Key", "k")],
        Some(br#"{"fan":{"target_c":62,"min_pct":40,"max_pct":90}}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp["applied"], serde_json::json!([0]));

    // GET /control/oc/0 -> shows merged OC state
    let (status, _, body) = send_request(
        srv.addr,
        Method::GET,
        "/control/oc/0",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let gpu0: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(gpu0["id"], 0);
    assert_eq!(gpu0["oc"]["core"], 150);
    assert_eq!(gpu0["oc"]["lmem"], 405);
    assert_eq!(gpu0["oc"]["vddc_offset"], -50);
    assert_eq!(gpu0["oc"]["power"], "240W");
    assert_eq!(gpu0["oc"]["fan"]["target_c"], 62);
    assert_eq!(gpu0["oc"]["fan"]["min_pct"], 40);
    assert_eq!(gpu0["oc"]["fan"]["max_pct"], 90);

    // Verify 0600 permissions & preserved config section in config.overlay.json
    let _ov_file = overlay_path(&srv.state.state_dir);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&_ov_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
    let loaded = load_overlay(&srv.state.state_dir).unwrap().unwrap();
    assert_eq!(loaded.config.as_ref(), Some(&seeded_cfg));
    let oc_map = loaded.oc.as_ref().unwrap();
    assert_eq!(
        oc_map.get("0000:01:00.0").unwrap(),
        &OverlayGpuOc {
            core: Some(150),
            lcore: None,
            mem: None,
            lmem: Some(405),
            vddc_offset: Some(-50),
            power: Some("240W".to_string()),
            fan: Some(OverlayFanSetting::Auto {
                target_c: Some(62),
                min_pct: Some(40),
                max_pct: Some(90),
            }),
        }
    );

    // PUT /control/oc (all GPUs) + GET /control/oc
    let (status, _, body) = send_request(
        srv.addr,
        Method::PUT,
        "/control/oc",
        &[("X-API-Key", "k")],
        Some(br#"{"vddc_offset":-25}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp["applied"], serde_json::json!([0, 1]));

    let (status, _, body) = send_request(
        srv.addr,
        Method::GET,
        "/control/oc",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let all_oc: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(all_oc["gpus"].as_array().unwrap().len(), 2);
    assert_eq!(all_oc["gpus"][0]["oc"]["vddc_offset"], -25);
    assert_eq!(all_oc["gpus"][1]["oc"]["vddc_offset"], -25);

    // DELETE /control/oc/09:00.0 -> resets only GPU 1, preserves GPU 0 and config
    let (status, _, body) = send_request(
        srv.addr,
        Method::DELETE,
        "/control/oc/09:00.0",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp["applied"], serde_json::json!([1]));

    let loaded_mid = load_overlay(&srv.state.state_dir).unwrap().unwrap();
    assert_eq!(loaded_mid.config.as_ref(), Some(&seeded_cfg));
    assert!(loaded_mid.oc.as_ref().unwrap().contains_key("0000:01:00.0"));
    assert!(!loaded_mid.oc.as_ref().unwrap().contains_key("0000:09:00.0"));

    // DELETE /control/oc -> resets all GPUs, keeps seeded config section, still 0 reload_hits
    let (status, _, body) = send_request(
        srv.addr,
        Method::DELETE,
        "/control/oc",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp["applied"], serde_json::json!([0, 1]));
    assert_eq!(reload_hits.load(Ordering::SeqCst), 0);

    let loaded_end = load_overlay(&srv.state.state_dir).unwrap().unwrap();
    assert_eq!(loaded_end.config.as_ref(), Some(&seeded_cfg));
    assert!(loaded_end.oc.is_none());
}

#[tokio::test]
async fn metrics_summary_and_opt_in_iter_profile_telemetry() {
    use tominer_core::types::{
        ActiveGeometrySnapshot, GpuExtendedTelemetry, IterProfileSnapshot,
    };

    let (srv, _) = spawn_test_server(
        RuntimeStage::Mining,
        None,
        None,
        None,
        true,
        0,
        None,
    )
    .await;

    // 1. Verify opt-out /stats does NOT render Iter Profile Breakdown when iter_profile is unset.
    let (status, _, body) = send_request(srv.addr, Method::GET, "/stats", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let html_no_prof = String::from_utf8(body).unwrap();
    assert!(!html_no_prof.contains("Iter Profile Breakdown"));

    // 2. Attach per-GPU extended telemetry (`nonces_per_sec`, active `16x12` geometry, and `iter_profile`).
    let mut updated = (*srv.state.snapshot.load_full()).clone();
    updated.set_gpu_telemetry(
        0,
        GpuExtendedTelemetry {
            nonces_per_sec: 3.12,
            geometry: Some(ActiveGeometrySnapshot {
                m: 5_121,
                n: 261_120,
                k: 32_768,
                tile_h: 16,
                tile_w: 12,
            }),
            iter_profile: Some(IterProfileSnapshot {
                samples: 4,
                prep_ms: 1.25,
                gemm_ms: 142.5,
                d2h_ms: 0.35,
                sync_wait_ms: 0.15,
                blake3_hits: 9,
            }),
        },
    );
    srv.state.snapshot.store(Arc::new(updated));

    // 3. `/metrics` documents `tominer_rig_hashrate_hs` as 1x protocol MACs/s (`tiles/s * DAF`).
    let (status, _, body) = send_request(srv.addr, Method::GET, "/metrics", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let prom = String::from_utf8(body).unwrap();
    assert!(prom.contains(
        "# HELP tominer_rig_hashrate_hs Rig-wide PearlHash rate in 1x protocol MACs/s (tiles/s * DAF)."
    ));
    assert!(prom.contains("tominer_rig_hashrate_hs "));

    // 4. `/summary` enriches per-GPU `nonces_per_sec` & `geometry`.
    let (status, _, body) = send_request(srv.addr, Method::GET, "/summary", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let sum: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(sum["gpus"][0]["nonces_per_sec"], 3.12);
    assert_eq!(sum["gpus"][0]["geometry"]["m"], 5_121);
    assert_eq!(sum["gpus"][0]["geometry"]["n"], 261_120);
    assert_eq!(sum["gpus"][0]["geometry"]["k"], 32_768);
    assert_eq!(sum["gpus"][0]["geometry"]["tile_h"], 16);
    assert_eq!(sum["gpus"][0]["geometry"]["tile_w"], 12);
    assert_eq!(sum["gpus"][1]["nonces_per_sec"], 0.0);
    assert_eq!(sum["gpus"][1]["geometry"], Value::Null);

    // 5. `/stats` renders opt-in `iter_profile` stage breakdown table.
    let (status, _, body) = send_request(srv.addr, Method::GET, "/stats", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let html_prof = String::from_utf8(body).unwrap();
    assert!(html_prof.contains("Iter Profile Breakdown"));
    assert!(html_prof.contains("prep_ms"));
    assert!(html_prof.contains("gemm_ms"));
    assert!(html_prof.contains("142.500"));
    assert!(html_prof.contains("blake3_hits"));
}

#[tokio::test]
async fn config_get_never_leaks_overlay_password() {
    let (srv, _) = spawn_test_server(
        RuntimeStage::Mining,
        Some("k"),
        Some("config"),
        None,
        false,
        0,
        None,
    )
    .await;

    // Write an overlay containing a plaintext password via PUT /config.
    let (status, _, _) = send_request(
        srv.addr,
        Method::PUT,
        "/config",
        &[("X-API-Key", "k")],
        Some(br#"{"user":"prl1qsecretuser","password":"ultra-secret-pool-password"}"#),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);

    // Persisted 0600 overlay on disk retains the actual password for worker startup.
    let persisted = load_overlay(&srv.state.state_dir).unwrap().unwrap();
    assert_eq!(
        persisted.config.as_ref().unwrap().password.as_deref(),
        Some("ultra-secret-pool-password")
    );

    // GET /config MUST redact overlay.config.password and never leak the plaintext!
    let (status, _, body) = send_request(
        srv.addr,
        Method::GET,
        "/config",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let raw_text = String::from_utf8(body.clone()).unwrap();
    assert!(
        !raw_text.contains("ultra-secret-pool-password"),
        "GET /config leaked overlay.config.password in response body"
    );
    let cfg_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(cfg_json["overlay"]["config"]["password"], "***");
}

#[tokio::test]
async fn control_oc_enforces_cooldown_and_body_limit() {
    let (srv, _) = spawn_test_server(
        RuntimeStage::Mining,
        Some("k"),
        Some("oc"),
        None,
        false,
        0,
        None,
    )
    .await;

    // Oversized body (> 64 KiB) is rejected with 413 Payload Too Large.
    let huge = vec![b'a'; 70 * 1024];
    let (status, _, _) = send_request(
        srv.addr,
        Method::PUT,
        "/control/oc/0",
        &[("X-API-Key", "k")],
        Some(&huge),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);

    // First valid OC mutation succeeds.
    let (status, _, _) = send_request(
        srv.addr,
        Method::PUT,
        "/control/oc/0",
        &[("X-API-Key", "k")],
        Some(br#"{"core":100}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Immediate subsequent OC mutation (PATCH / DELETE) hits cooldown -> 429 + Retry-After.
    let (status, headers, _) = send_request(
        srv.addr,
        Method::PATCH,
        "/control/oc/0",
        &[("X-API-Key", "k")],
        Some(br#"{"mem":200}"#),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(headers.contains_key(header::RETRY_AFTER));

    let (status, headers, _) = send_request(
        srv.addr,
        Method::DELETE,
        "/control/oc/0",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(headers.contains_key(header::RETRY_AFTER));
}

#[tokio::test]
async fn put_config_rejects_semantic_doh_and_custom_validator_before_persisting() {
    let state_dir = tempfile::tempdir().unwrap();
    let cli = CliOverrides {
        urls: Some(vec!["stratum+ssl://prl.example.invalid:8048".to_string()]),
        user: Some("prl1qexamplewallet".to_string()),
        api_key: Some("secret-k".to_string()),
        api_control: Some("config".to_string()),
        dns_over_https: Some("strict".to_string()),
        state_dir: Some(state_dir.path().to_path_buf()),
        ..Default::default()
    };
    let cfg = Arc::new(resolve_config(&cli, None, None, &EnvConfig::default()).unwrap());
    let snap = Arc::new(ArcSwap::from_pointee(sample_snapshot(RuntimeStage::Mining)));
    let reload_hits = Arc::new(AtomicUsize::new(0));
    let reload_cb = Arc::clone(&reload_hits);

    let bridge = Arc::new(
        DefaultControlBridge::new(Arc::clone(&snap))
            .with_on_reload_exit_73(move || {
                reload_cb.fetch_add(1, Ordering::SeqCst);
            })
            .with_config_validator(|ov| {
                if ov
                    .config
                    .as_ref()
                    .and_then(|c| c.user.as_deref())
                    == Some("forbidden_by_bridge")
                {
                    return Err("bridge semantic check rejected user".to_string());
                }
                Ok(())
            }),
    );

    let api_state = Arc::new(
        ApiState::new(snap, cfg, bridge, "1.0.1", 0, None).with_config_validator(|ov| {
            if ov
                .config
                .as_ref()
                .and_then(|c| c.user.as_deref())
                == Some("forbidden_by_state")
            {
                return Err("state semantic check rejected user".to_string());
            }
            Ok(())
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        serve_listener(listener, api_state, async move {
            let _ = shutdown_rx.await;
        })
        .await
        .unwrap();
    });

    // 1. Strict DoH built-in semantic guard rejects `.local` pool BEFORE persisting or exit 73.
    let (status, _, body) = send_request(
        addr,
        Method::PUT,
        "/config",
        &[("X-API-Key", "secret-k")],
        Some(br#"{"pools":["stratum+tcp://rig.local:3333"]}"#),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(String::from_utf8_lossy(&body).contains("dns-over-https strict"));
    assert!(!overlay_path(state_dir.path()).exists());
    assert_eq!(reload_hits.load(Ordering::SeqCst), 0);

    // 2. Bridge `validate_config_overlay` rejects candidate overlay -> 400, no file, no reload.
    let (status, _, body) = send_request(
        addr,
        Method::PUT,
        "/config",
        &[("X-API-Key", "secret-k")],
        Some(br#"{"user":"forbidden_by_bridge"}"#),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(String::from_utf8_lossy(&body).contains("bridge semantic check"));
    assert!(!overlay_path(state_dir.path()).exists());
    assert_eq!(reload_hits.load(Ordering::SeqCst), 0);

    // 3. ApiState `config_validator` rejects candidate overlay -> 400, no file, no reload.
    let (status, _, body) = send_request(
        addr,
        Method::PUT,
        "/config",
        &[("X-API-Key", "secret-k")],
        Some(br#"{"user":"forbidden_by_state"}"#),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(String::from_utf8_lossy(&body).contains("state semantic check"));
    assert!(!overlay_path(state_dir.path()).exists());
    assert_eq!(reload_hits.load(Ordering::SeqCst), 0);

    // 4. Valid candidate passes all validators -> 202, persists overlay, triggers exit 73.
    let (status, _, _) = send_request(
        addr,
        Method::PUT,
        "/config",
        &[("X-API-Key", "secret-k")],
        Some(br#"{"pools":["stratum+ssl://198.51.100.10:8048"],"user":"valid_user"}"#),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert!(overlay_path(state_dir.path()).exists());
    assert_eq!(reload_hits.load(Ordering::SeqCst), 1);

    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn control_oc_live_callbacks_seed_map_and_only_persist_after_hardware_success() {
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicBool;
    use tominer_api::{ControlError, OcApplyResponse};
    use tominer_core::config::OverlayGpuOc;

    let state_dir = tempfile::tempdir().unwrap();
    let cfg = build_resolved_config(state_dir.path(), Some("k"), Some("oc"), None, false);
    let snap = Arc::new(ArcSwap::from_pointee(sample_snapshot(RuntimeStage::Mining)));

    let fail_apply = Arc::new(AtomicBool::new(true));
    let fail_reset = Arc::new(AtomicBool::new(true));
    let skip_gpu1 = Arc::new(AtomicBool::new(false));
    let applied_calls = Arc::new(std::sync::Mutex::new(Vec::<(u32, Option<i32>)>::new()));

    let fa = Arc::clone(&fail_apply);
    let sg1_a = Arc::clone(&skip_gpu1);
    let ac = Arc::clone(&applied_calls);
    let fr = Arc::clone(&fail_reset);
    let sg1_r = Arc::clone(&skip_gpu1);

    let mut initial_oc = BTreeMap::new();
    initial_oc.insert(
        0u32,
        OverlayGpuOc {
            lcore: Some(1800),
            ..Default::default()
        },
    );

    let bridge = Arc::new(
        DefaultControlBridge::new(Arc::clone(&snap))
            .with_seed_oc_map(initial_oc)
            .with_oc_callbacks(
                move |targets| {
                    if fa.load(Ordering::SeqCst) {
                        return Err(ControlError::Internal("hardware write rejected".into()));
                    }
                    let mut applied = Vec::new();
                    let mut skipped = Vec::new();
                    let mut log = ac.lock().unwrap();
                    for (id, _pci, oc) in targets {
                        if *id == 1 && sg1_a.load(Ordering::SeqCst) {
                            skipped.push(*id);
                        } else {
                            log.push((*id, oc.core));
                            applied.push(*id);
                        }
                    }
                    Ok(OcApplyResponse { applied, skipped })
                },
                move |targets| {
                    if fr.load(Ordering::SeqCst) {
                        return Err(ControlError::Internal("hardware reset failed".into()));
                    }
                    let mut applied = Vec::new();
                    let mut skipped = Vec::new();
                    for (id, _pci) in targets {
                        if *id == 1 && sg1_r.load(Ordering::SeqCst) {
                            skipped.push(*id);
                        } else {
                            applied.push(*id);
                        }
                    }
                    Ok(OcApplyResponse { applied, skipped })
                },
            ),
    );

    let api_state = Arc::new(
        ApiState::new(snap, cfg, bridge, "1.0.1", 0, None)
            .with_oc_cooldown(std::time::Duration::ZERO),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        serve_listener(listener, api_state, async move {
            let _ = shutdown_rx.await;
        })
        .await
        .unwrap();
    });

    // 1. Seeded initial OC map is visible immediately on `GET /control/oc/0`.
    let (status, _, body) = send_request(
        addr,
        Method::GET,
        "/control/oc/0",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let g0: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(g0["oc"]["lcore"], 1800);

    // 2. When hardware apply callback returns Err, PUT fails (500), overlay is NOT written,
    //    and in-memory OC map remains untouched.
    let (status, _, _) = send_request(
        addr,
        Method::PUT,
        "/control/oc/0",
        &[("X-API-Key", "k")],
        Some(br#"{"core":120}"#),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!overlay_path(state_dir.path()).exists());
    let (_, _, body) = send_request(
        addr,
        Method::GET,
        "/control/oc/0",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    let g0_after_err: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(g0_after_err["oc"]["lcore"], 1800);
    assert!(g0_after_err["oc"]["core"].is_null());

    // 3. Hardware apply succeeds on GPU 0 and skips GPU 1 -> overlay ONLY persists GPU 0.
    fail_apply.store(false, Ordering::SeqCst);
    skip_gpu1.store(true, Ordering::SeqCst);
    let (status, _, body) = send_request(
        addr,
        Method::PUT,
        "/control/oc",
        &[("X-API-Key", "k")],
        Some(br#"{"core":150}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp["applied"], serde_json::json!([0]));
    assert_eq!(resp["skipped"], serde_json::json!([1]));
    let ov = load_overlay(state_dir.path()).unwrap().unwrap();
    let oc_map = ov.oc.unwrap();
    assert!(oc_map.contains_key("0000:01:00.0"));
    assert!(!oc_map.contains_key("0000:09:00.0"));

    // Also apply GPU 1 successfully so both GPUs are persisted, then test partial/failing reset.
    skip_gpu1.store(false, Ordering::SeqCst);
    let (status, _, _) = send_request(
        addr,
        Method::PUT,
        "/control/oc/1",
        &[("X-API-Key", "k")],
        Some(br#"{"core":90}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let ov_both = load_overlay(state_dir.path()).unwrap().unwrap().oc.unwrap();
    assert!(ov_both.contains_key("0000:01:00.0"));
    assert!(ov_both.contains_key("0000:09:00.0"));

    // 4. Failing hardware reset returns 500 and preserves overlay on disk.
    let (status, _, _) = send_request(
        addr,
        Method::DELETE,
        "/control/oc",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let ov_still = load_overlay(state_dir.path()).unwrap().unwrap().oc.unwrap();
    assert!(ov_still.contains_key("0000:01:00.0"));
    assert!(ov_still.contains_key("0000:09:00.0"));

    // 5. Partial hardware reset (GPU 0 reset, GPU 1 skipped) removes ONLY GPU 0 from overlay.
    fail_reset.store(false, Ordering::SeqCst);
    skip_gpu1.store(true, Ordering::SeqCst);
    let (status, _, body) = send_request(
        addr,
        Method::DELETE,
        "/control/oc",
        &[("X-API-Key", "k")],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(resp["applied"], serde_json::json!([0]));
    assert_eq!(resp["skipped"], serde_json::json!([1]));
    let ov_partial = load_overlay(state_dir.path()).unwrap().unwrap().oc.unwrap();
    assert!(!ov_partial.contains_key("0000:01:00.0"));
    assert!(ov_partial.contains_key("0000:09:00.0"));

    let _ = shutdown_tx.send(());
}
