//! Milestone M2/M3 soak & recovery integration tests designed for offline `unshare -Urn` execution:
//!
//! 1. Real `tominer` daemon primary-to-failover switch, multi-job `mining.notify` churn,
//!    HTTP control API checks, and clean `SIGTERM` shutdown with zero orphaned worker children.
//! 2. Multi-job `mining.notify` churn + active cancellation (`CancellationToken`, `AbortFanout`,
//!    and stale-share suppression).
//! 3. Primary-to-failover pool switch and automatic `--main-pool-reconnect` primary recovery.
//! 4. ORed API (`BIT_API`) + `--schedule` (`BIT_SCHEDULE`) pause-resume transitions across
//!    `SafetyLoop`, `RigPauseTable`, `DefaultControlBridge`, Axum API, and `PoolManagerHandle`.

use std::net::SocketAddr;
#[cfg(target_os = "linux")]
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use http::{header, Method, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use tominer_api::{ApiState, ControlBridge, DefaultControlBridge};
use tominer_core::config::{CliOverrides, EnvConfig};
use tominer_core::pause_mask::{RigPauseTable, BIT_API, BIT_SCHEDULE};
use tominer_core::protocol::{
    ChallengeSolution, ChallengeTask, MatrixMerkleProof, MerkleProof, PlainProof, PoolIdentity,
    PoolUri, VerifiedShare,
};
use tominer_core::schedule::{GpuSchedule, TimezoneOffset};
use tominer_core::types::{
    DeviceVendor, GpuLifecycleState, GpuRuntimeSnapshot, GpuSensors, PciBusId, PoolRuntimeSnapshot,
    RigRuntimeSnapshot,
};
use tominer_hwmon::{GpuSafetyPolicy, RigSensorSnapshot, SafetyLoop};
use tominer_pearl::AbortFanout;
use tominer_stratum::{
    ChallengeSolver, PoolManager, PoolManagerConfig, PoolSwitchCommand,
};

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn id(&self) -> u32 {
        self.0.as_ref().expect("child present").id()
    }

    fn wait(&mut self) -> std::io::Result<std::process::ExitStatus> {
        self.0.take().expect("child present").wait()
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn alloc_free_loopback_addr() -> SocketAddr {
    let std_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.local_addr().unwrap()
}

async fn http_request(
    addr: SocketAddr,
    method: Method,
    path: &str,
    api_key: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value) {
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
    if let Some(key) = api_key {
        builder = builder.header("X-API-Key", key);
    }

    let bytes = match body {
        Some(v) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Bytes::from(serde_json::to_vec(&v).unwrap())
        }
        None => Bytes::new(),
    };

    let req = builder.body(Full::new(bytes)).unwrap();
    let resp = sender.send_request(req).await.unwrap();
    let status = resp.status();
    let raw = resp.into_body().collect().await.unwrap().to_bytes();
    let json_val = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    (status, json_val)
}

#[cfg(target_os = "linux")]
fn is_pid_alive(pid: u32) -> bool {
    let proc_dir = Path::new("/proc").join(pid.to_string());
    if !proc_dir.exists() {
        return false;
    }
    if let Ok(stat) = std::fs::read_to_string(proc_dir.join("stat")) {
        if let Some(after_comm) = stat.rsplit_once(')') {
            if let Some(state_ch) = after_comm.1.trim_start().chars().next() {
                if state_ch == 'Z' {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(target_os = "linux")]
fn find_child_pids(parent_pid: u32) -> Vec<u32> {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    let mut children = Vec::new();
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Ok(pid) = name.parse::<u32>() else {
            continue;
        };
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        let Some(after_comm) = stat.rsplit_once(')') else {
            continue;
        };
        let mut fields = after_comm.1.split_whitespace();
        let Some(state) = fields.next() else {
            continue;
        };
        if state == "Z" {
            continue;
        }
        if let Some(ppid) = fields.next().and_then(|s| s.parse::<u32>().ok()) {
            if ppid == parent_pid {
                children.push(pid);
            }
        }
    }
    children
}

#[cfg(target_os = "linux")]
fn wait_until_pid_dead(pid: u32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if !is_pid_alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    !is_pid_alive(pid)
}

fn dummy_verified_share(job_id: &str, job_generation: u64, _header: &[u8; 76], nonce: u64) -> VerifiedShare {
    let mut chunk = [0xAA; 1024];
    chunk[..8].copy_from_slice(&nonce.to_le_bytes());
    let mp = MerkleProof {
        leaf_data: vec![chunk],
        leaf_indices: vec![0],
        total_leaves: 4,
        root: [0x22; 32],
        siblings: vec![[0x11; 32]],
    };
    VerifiedShare {
        pci_bus_id: PciBusId::parse("0000:09:00.0").unwrap(),
        job_id: job_id.to_string(),
        job_generation,
        plain_proof: PlainProof {
            m: 4097,
            n: 32768,
            k: 4096,
            noise_rank: 128,
            a: MatrixMerkleProof {
                proof: mp.clone(),
                row_indices: vec![0],
            },
            bt: MatrixMerkleProof {
                proof: mp,
                row_indices: vec![0],
            },
            moe: None,
        },
        reported_hs: 1_000_000.0,
    }
}

#[tokio::test]
async fn daemon_failover_notify_churn_api_control_and_clean_sigterm_zero_orphans() {
    let tmp = tempfile::tempdir().unwrap();

    // Reserve a primary address with no active listener (immediate connection refused -> failover).
    let dead_primary_addr = alloc_free_loopback_addr();
    let failover_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let failover_addr = failover_listener.local_addr().unwrap();

    let failover_conns = Arc::new(AtomicUsize::new(0));
    let notify_churn_sent = Arc::new(AtomicUsize::new(0));
    let failover_disconnected = Arc::new(AtomicBool::new(false));

    let fc = Arc::clone(&failover_conns);
    let ncs = Arc::clone(&notify_churn_sent);
    let fdisc = Arc::clone(&failover_disconnected);

    let failover_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = failover_listener.accept().await {
            fc.fetch_add(1, Ordering::SeqCst);
            let ncs_inner = Arc::clone(&ncs);
            let fdisc_inner = Arc::clone(&fdisc);
            tokio::spawn(async move {
                let (rh, mut wh) = sock.split();
                let mut reader = BufReader::new(rh);
                let mut line = String::new();
                let mut churned = false;

                loop {
                    line.clear();
                    let Ok(n) = reader.read_line(&mut line).await else {
                        fdisc_inner.store(true, Ordering::SeqCst);
                        break;
                    };
                    if n == 0 {
                        fdisc_inner.store(true, Ordering::SeqCst);
                        break;
                    }
                    let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };
                    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
                    let id = msg.get("id").cloned().unwrap_or(Value::Null);

                    match method {
                        "mining.authorize" => {
                            let resp = json!({
                                "id": id,
                                "result": {"authorized": true, "type": "v2", "encoding": "zstd"},
                                "error": null
                            });
                            let _ = wh.write_all(format!("{resp}\n").as_bytes()).await;

                            if !churned {
                                churned = true;
                                for seq in 0..16u32 {
                                    let header_hex = format!("{:02x}", (seq as u8).wrapping_add(1)).repeat(76);
                                    let notify = json!({
                                        "id": null,
                                        "method": "mining.notify",
                                        "params": {
                                            "job_id": format!("soak-job-{seq}"),
                                            "header": header_hex,
                                            "target": "ff".repeat(32),
                                            "clean_jobs": seq % 2 == 0
                                        }
                                    });
                                    let _ = wh.write_all(format!("{notify}\n").as_bytes()).await;
                                    ncs_inner.fetch_add(1, Ordering::SeqCst);
                                }
                                let _ = wh.flush().await;
                            }
                        }
                        _ => {
                            let resp = json!({"id": id, "result": true, "error": null});
                            let _ = wh.write_all(format!("{resp}\n").as_bytes()).await;
                            let _ = wh.flush().await;
                        }
                    }
                }
            });
        }
    });

    let api_addr = alloc_free_loopback_addr();
    let api_key = "soak-test-secret";

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tominer"));
    for (k, _) in std::env::vars() {
        if k.starts_with("TOMINER_") {
            cmd.env_remove(k);
        }
    }
    let mut sup = ChildGuard::new(
        cmd.current_dir(tmp.path())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .args([
                "-o",
                &format!("stratum+tcp://{}", dead_primary_addr),
                "-o",
                &format!("stratum+tcp://{}", failover_addr),
                "-u",
                "prl1qsoakwallet",
                "-w",
                "rig0",
                "--give-up-limit",
                "1",
                "--retry-time",
                "1s",
                "--main-pool-reconnect",
                "2m",
                "--api-port",
                &api_addr.to_string(),
                "--api-key",
                api_key,
                "--api-control",
                "all",
                "--no-tips",
                "--no-color",
                "--state-dir",
                &tmp.path().to_string_lossy(),
            ])
            .spawn()
            .unwrap(),
    );

    // Wait for failover connection, notify churn, and live API /health + /summary.
    let deadline = Instant::now() + Duration::from_secs(12);
    loop {
        if let Ok(s) = TcpStream::connect(api_addr).await {
            drop(s);
            let (hst, _) = http_request(api_addr, Method::GET, "/health", None, None).await;
            let (sst, _sum) =
                http_request(api_addr, Method::GET, "/summary", Some(api_key), None).await;
            if hst == StatusCode::OK
                && sst == StatusCode::OK
                && failover_conns.load(Ordering::SeqCst) >= 1
                && notify_churn_sent.load(Ordering::SeqCst) == 16
            {
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for failover pool connection and API summary (failover_conns={}, notifies={})",
            failover_conns.load(Ordering::SeqCst),
            notify_churn_sent.load(Ordering::SeqCst),
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(
        failover_conns.load(Ordering::SeqCst),
        1,
        "failover Stratum session must stay open without disconnect loops across 16 notify jobs"
    );
    assert!(
        !failover_disconnected.load(Ordering::SeqCst),
        "failover Stratum connection must remain open after notify churn"
    );

    // Exercise control endpoints on the running daemon.
    let (ctrl_st, _ctrl_state) =
        http_request(api_addr, Method::GET, "/control/state", Some(api_key), None).await;
    assert_eq!(ctrl_st, StatusCode::OK);

    let (pause_st, _) = http_request(
        api_addr,
        Method::POST,
        "/control/pause",
        Some(api_key),
        Some(json!({})),
    )
    .await;
    assert_eq!(pause_st, StatusCode::OK);

    // Immediate resume hits shared 10s cooldown -> 429 Retry-After.
    let (resume_st, _) = http_request(
        api_addr,
        Method::POST,
        "/control/resume",
        Some(api_key),
        Some(json!({})),
    )
    .await;
    assert_eq!(resume_st, StatusCode::TOO_MANY_REQUESTS);

    let _sup_pid = sup.id();
    #[cfg(target_os = "linux")]
    let child_pids = find_child_pids(_sup_pid);
    #[cfg(target_os = "linux")]
    assert!(
        !child_pids.is_empty(),
        "expected supervisor {_sup_pid} to own at least 1 live worker child process"
    );

    // Clean SIGTERM shutdown and zero orphaned children check.
    #[cfg(unix)]
    // SAFETY: `_sup_pid` belongs to our live child `tominer` supervisor process.
    unsafe {
        libc::kill(_sup_pid as libc::pid_t, libc::SIGTERM);
    }
    let exit_status = sup.wait().unwrap();
    assert_eq!(
        exit_status.code(),
        Some(0),
        "supervisor must exit 0 on clean SIGTERM"
    );

    #[cfg(target_os = "linux")]
    {
        for &cpid in &child_pids {
            assert!(
                wait_until_pid_dead(cpid, Duration::from_secs(3)),
                "worker child {cpid} remained alive after supervisor SIGTERM"
            );
        }
        assert!(
            find_child_pids(_sup_pid).is_empty(),
            "orphaned children remained under supervisor {_sup_pid}"
        );
    }

    failover_task.abort();
}

#[tokio::test]
async fn multi_job_notify_churn_and_active_cancellation() {
    struct CancellableSolver {
        started: Arc<Notify>,
        cancelled: Arc<AtomicBool>,
    }

    impl ChallengeSolver for CancellableSolver {
        fn solve(
            &self,
            task: ChallengeTask,
            cancel: CancellationToken,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<ChallengeSolution>> + Send>>
        {
            let started = Arc::clone(&self.started);
            let cancelled = Arc::clone(&self.cancelled);
            Box::pin(async move {
                let _ = task;
                started.notify_one();
                cancel.cancelled().await;
                cancelled.store(true, Ordering::SeqCst);
                None
            })
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let accepted_shares = Arc::new(tokio::sync::Mutex::new(Vec::<String>::new()));
    let acc_srv = Arc::clone(&accepted_shares);
    let release_churn = Arc::new(Notify::new());
    let release_srv = Arc::clone(&release_churn);

    let srv_task = tokio::spawn(async move {
        let Ok((mut sock, _)) = listener.accept().await else {
            return;
        };
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        let mut line = String::new();
        let mut initialized = false;

        loop {
            line.clear();
            let Ok(n) = reader.read_line(&mut line).await else {
                break;
            };
            if n == 0 {
                break;
            }
            let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
            let id = msg.get("id").cloned().unwrap_or(Value::Null);

            match method {
                "mining.authorize" => {
                    let resp = json!({
                        "id": id,
                        "result": {"authorized": true, "type": "v2", "encoding": "zstd"},
                        "error": null
                    });
                    let _ = wh.write_all(format!("{resp}\n").as_bytes()).await;

                    if !initialized {
                        initialized = true;
                        // Initial challenge that should be cancelled when superseded.
                        let chal1 = json!({
                            "id": null,
                            "method": "pearl.challenge",
                            "params": {
                                "seed": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                                "difficulty": 20
                            }
                        });
                        let _ = wh.write_all(format!("{chal1}\n").as_bytes()).await;
                        let _ = wh.flush().await;

                        // Wait until solver starts, then supersede challenge & blast 25 notify jobs.
                        release_srv.notified().await;

                        let chal2 = json!({
                            "id": null,
                            "method": "pearl.challenge",
                            "params": {
                                "seed": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                                "difficulty": 20
                            }
                        });
                        let _ = wh.write_all(format!("{chal2}\n").as_bytes()).await;

                        for i in 1..=25u32 {
                            let hdr = format!("{:02x}", (i % 200) as u8).repeat(76);
                            let notify = json!({
                                "id": null,
                                "method": "mining.notify",
                                "params": {
                                    "job_id": format!("churn-{i}"),
                                    "header": hdr,
                                    "target": "ff".repeat(32),
                                    "clean_jobs": i == 25 || i % 3 == 0
                                }
                            });
                            let _ = wh.write_all(format!("{notify}\n").as_bytes()).await;
                        }
                        let _ = wh.flush().await;
                    }
                }
                "mining.submit" => {
                    let jid = msg["params"]["job_id"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                    acc_srv.lock().await.push(jid);
                    let resp = json!({"id": id, "result": true, "error": null});
                    let _ = wh.write_all(format!("{resp}\n").as_bytes()).await;
                    let _ = wh.flush().await;
                }
                _ => {
                    let resp = json!({"id": id, "result": true, "error": null});
                    let _ = wh.write_all(format!("{resp}\n").as_bytes()).await;
                    let _ = wh.flush().await;
                }
            }
        }
    });

    let started = Arc::new(Notify::new());
    let cancelled = Arc::new(AtomicBool::new(false));
    let solver = Arc::new(CancellableSolver {
        started: Arc::clone(&started),
        cancelled: Arc::clone(&cancelled),
    });

    let p0 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
    let mut cfg = PoolManagerConfig::new(vec![p0], PoolIdentity::resolve("w", None).unwrap(), "x");
    cfg.send_stales = false;
    let (handle, task) = PoolManager::spawn_with_solver(cfg, solver).unwrap();

    // Wait for first challenge to start, then release the notify churn + challenge supersession.
    tokio::time::timeout(Duration::from_secs(3), started.notified())
        .await
        .expect("initial challenge started");
    release_churn.notify_one();

    let mut job_rx = handle.job_receiver();
    let final_job = tokio::time::timeout(
        Duration::from_secs(4),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "churn-25")),
    )
    .await
    .expect("timed out waiting for churn-25")
    .unwrap()
    .clone()
    .expect("active job present");

    assert!(final_job.job_generation >= 25);
    assert!(
        cancelled.load(Ordering::SeqCst),
        "superseded challenge CancellationToken must cancel active solver"
    );

    // Verify AbortFanout active GPU kernel cancellation atomically bumps cancel_epoch.
    let fanout = AbortFanout::new();
    let epoch_slot = std::sync::atomic::AtomicU32::new(0);
    // SAFETY: `epoch_slot` outlives `fanout.unregister_gpu(0)` at the end of this block.
    unsafe {
        fanout.register_pinned_ptr(0, &epoch_slot as *const std::sync::atomic::AtomicU32);
    }
    assert_eq!(epoch_slot.load(Ordering::Acquire), 0);
    fanout.signal_all();
    assert_eq!(epoch_slot.load(Ordering::Acquire), 1);
    fanout.unregister_gpu(0);

    // Submitting a stale share for superseded job generation 1 is dropped locally (`stale_dropped_local`).
    let stale_share = dummy_verified_share("churn-1", 1, &final_job.header_76b, 1);
    handle.submit_share(stale_share).unwrap();

    let fresh_share = dummy_verified_share(
        &final_job.job_id,
        final_job.job_generation,
        &final_job.header_76b,
        2,
    );
    handle.submit_share(fresh_share).unwrap();

    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let counters = handle.share_counters();
            if counters.accepted == 1 && counters.stale_dropped_local == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("expected 1 accepted fresh share and 1 locally dropped stale share");

    let submitted = accepted_shares.lock().await;
    assert_eq!(submitted.as_slice(), &["churn-25".to_string()]);

    handle.shutdown(Duration::from_millis(200));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
    srv_task.abort();
}

#[tokio::test]
async fn failover_switch_and_main_pool_reconnect_recovery() {
    async fn handle_pool(mut sock: TcpStream, job_id: &'static str) {
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        let mut line = String::new();
        while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
            if let Ok(msg) = serde_json::from_str::<Value>(&line) {
                let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
                let id = msg.get("id").cloned().unwrap_or(Value::Null);
                if method == "mining.authorize" {
                    let resp = json!({
                        "id": id,
                        "result": {"authorized": true, "type": "v2", "encoding": "zstd"},
                        "error": null
                    });
                    let _ = wh.write_all(format!("{resp}\n").as_bytes()).await;
                    let notify = json!({
                        "id": null,
                        "method": "mining.notify",
                        "params": {
                            "job_id": job_id,
                            "header": "cd".repeat(76),
                            "target": "ff".repeat(32),
                            "clean_jobs": true
                        }
                    });
                    let _ = wh.write_all(format!("{notify}\n").as_bytes()).await;
                    let _ = wh.flush().await;
                }
            }
            line.clear();
        }
    }

    let primary_addr = alloc_free_loopback_addr();
    let backup_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let backup_addr = backup_listener.local_addr().unwrap();

    let backup_task = tokio::spawn(async move {
        while let Ok((sock, _)) = backup_listener.accept().await {
            tokio::spawn(handle_pool(sock, "backup-soak-job"));
        }
    });

    let p0 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", primary_addr.port())).unwrap();
    let p1 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", backup_addr.port())).unwrap();
    let mut cfg = PoolManagerConfig::new(
        vec![p0, p1],
        PoolIdentity::resolve("prl1qsoak", None).unwrap(),
        "x",
    );
    cfg.give_up_limit = 1;
    cfg.retry_time = Duration::from_millis(30);
    cfg.main_pool_reconnect = Duration::from_millis(200);

    let (handle, task) = PoolManager::spawn(cfg).unwrap();
    let mut job_rx = handle.job_receiver();

    // 1. Primary down -> automatically switches to failover pool (index 1).
    tokio::time::timeout(
        Duration::from_secs(4),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "backup-soak-job")),
    )
    .await
    .expect("failover to backup pool")
    .unwrap();
    assert_eq!(handle.runtime_snapshot().load().index, 1);

    // 2. Primary comes back online -> `--main-pool-reconnect` probe promotes pool 0 automatically.
    let primary_listener = TcpListener::bind(primary_addr).await.unwrap();
    let primary_task = tokio::spawn(async move {
        while let Ok((sock, _)) = primary_listener.accept().await {
            tokio::spawn(handle_pool(sock, "primary-recovered-job"));
        }
    });

    tokio::time::timeout(
        Duration::from_secs(4),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "primary-recovered-job")),
    )
    .await
    .expect("--main-pool-reconnect recovery to primary")
    .unwrap();
    assert_eq!(handle.runtime_snapshot().load().index, 0);
    assert!(handle.runtime_snapshot().load().connected);

    // 3. Manual switch back to backup (Next) and back to primary (Prev).
    let sw = handle.switch_pool(PoolSwitchCommand::Next).unwrap();
    assert_eq!(sw.index, 1);
    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "backup-soak-job")),
    )
    .await
    .unwrap()
    .unwrap();

    handle.shutdown(Duration::from_millis(200));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
    primary_task.abort();
    backup_task.abort();
}

#[tokio::test]
async fn api_and_schedule_ored_pause_resume_transitions() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool_addr = listener.local_addr().unwrap();
    let pool_task = tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            tokio::spawn(async move {
                let (rh, mut wh) = sock.split();
                let mut reader = BufReader::new(rh);
                let mut line = String::new();
                while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                    if let Ok(msg) = serde_json::from_str::<Value>(&line) {
                        if msg.get("method").and_then(Value::as_str) == Some("mining.authorize") {
                            let id = msg.get("id").cloned().unwrap_or(Value::Null);
                            let resp = json!({
                                "id": id,
                                "result": {"authorized": true, "type": "v2", "encoding": "zstd"},
                                "error": null
                            });
                            let _ = wh.write_all(format!("{resp}\n").as_bytes()).await;
                            let notify = json!({
                                "id": null,
                                "method": "mining.notify",
                                "params": {
                                    "job_id": "sched-job",
                                    "header": "ef".repeat(76),
                                    "target": "ff".repeat(32),
                                    "clean_jobs": true
                                }
                            });
                            let _ = wh.write_all(format!("{notify}\n").as_bytes()).await;
                            let _ = wh.flush().await;
                        }
                    }
                    line.clear();
                }
            });
        }
    });

    let p0 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", pool_addr.port())).unwrap();
    let pm_cfg = PoolManagerConfig::new(vec![p0], PoolIdentity::resolve("w", None).unwrap(), "x");
    let (pool_handle, pm_task) = PoolManager::spawn(pm_cfg).unwrap();

    // Wait for initial pool connection.
    tokio::time::timeout(Duration::from_secs(3), async {
        while !pool_handle.runtime_snapshot().load().connected {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("pool connected");

    let pci0 = PciBusId::parse("0000:01:00.0").unwrap();
    let pci1 = PciBusId::parse("0000:09:00.0").unwrap();
    let pause_table = Arc::new(RigPauseTable::new(vec![pci0.clone(), pci1.clone()]));

    let schedule = GpuSchedule::parse("08:00-18:00").unwrap();
    let policies = vec![
        GpuSafetyPolicy {
            gpu_id: 0,
            pci_bus_id: pci0.clone(),
            schedule: schedule.clone(),
            timezone: TimezoneOffset::UTC,
            ..GpuSafetyPolicy::default()
        },
        GpuSafetyPolicy {
            gpu_id: 1,
            pci_bus_id: pci1.clone(),
            schedule,
            timezone: TimezoneOffset::UTC,
            ..GpuSafetyPolicy::default()
        },
    ];
    let mut safety = SafetyLoop::new(Arc::clone(&pause_table), policies).unwrap();

    let empty_sensors = RigSensorSnapshot {
        sampled_at_unix_ms: 0,
        sensors_disabled: true,
        gpus: Vec::new(),
    };

    // 1. Inside active window (12:00 UTC) -> unpaused.
    let t_inside = 12 * 3600;
    let out_in = safety.tick(t_inside, &empty_sensors);
    assert!(!out_in.all_gpus_scheduled_off);
    assert!(!pause_table.get_by_index(0).unwrap().is_paused());
    assert!(!pause_table.get_by_index(1).unwrap().is_paused());

    // 2. Wire DefaultControlBridge + Axum API server and issue POST /control/pause on GPU 0.
    let snap = Arc::new(ArcSwap::from_pointee(RigRuntimeSnapshot::new(
        env!("CARGO_PKG_VERSION"),
        PoolRuntimeSnapshot {
            url: pool_handle.runtime_snapshot().load().url.clone(),
            ping_ms: None,
            difficulty: None,
            connected: true,
            user: "w".to_string(),
            wallet: "w".to_string(),
            worker: String::new(),
            index: 0,
            pools: pool_handle.runtime_snapshot().load().pools.clone(),
        },
        vec![
            GpuRuntimeSnapshot {
                id: 0,
                name: "GPU 0".into(),
                vendor: DeviceVendor::Amd,
                arch: "gfx1031".into(),
                pci_bus_id: pci0.clone(),
                sensors: GpuSensors::default(),
                hashrate: 100.0,
                hashrate_per_watt: None,
                accepted_shares: 0,
                invalid_shares: 0,
                compute_errors: 0,
                status: GpuLifecycleState::Mining,
                paused_by: Vec::new(),
                error: None,
                quarantined_vram_mib: 0,
                active_lane: None,
            },
            GpuRuntimeSnapshot {
                id: 1,
                name: "GPU 1".into(),
                vendor: DeviceVendor::Amd,
                arch: "gfx1031".into(),
                pci_bus_id: pci1.clone(),
                sensors: GpuSensors::default(),
                hashrate: 100.0,
                hashrate_per_watt: None,
                accepted_shares: 0,
                invalid_shares: 0,
                compute_errors: 0,
                status: GpuLifecycleState::Mining,
                paused_by: Vec::new(),
                error: None,
                quarantined_vram_mib: 0,
                active_lane: None,
            },
        ],
    )));

    let api_addr = alloc_free_loopback_addr();
    let api_key = "api-sched-key";
    let overrides = CliOverrides {
        urls: Some(vec![format!("stratum+tcp://127.0.0.1:{}", pool_addr.port())]),
        user: Some("w".into()),
        api_key: Some(api_key.into()),
        api_control: Some("all".into()),
        ..CliOverrides::default()
    };
    let resolved_cfg =
        tominer_core::config::resolve_config(&overrides, None, None, &EnvConfig::default())
            .unwrap();

    let bridge = Arc::new(
        DefaultControlBridge::new(Arc::clone(&snap)).with_pause_table(Arc::clone(&pause_table)),
    );
    let api_state = Arc::new(ApiState::new(
        Arc::clone(&snap),
        Arc::new(resolved_cfg),
        bridge.clone(),
        env!("CARGO_PKG_VERSION"),
        0,
        None,
    ));
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let api_task = tokio::spawn(async move {
        let _ = tominer_api::serve(api_addr, api_state, async {
            let _ = shutdown_rx.await;
        })
        .await;
    });

    tokio::time::timeout(Duration::from_secs(2), async {
        while TcpStream::connect(api_addr).await.is_err() {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .unwrap();

    let (pst, pbody) = http_request(
        api_addr,
        Method::POST,
        "/control/pause",
        Some(api_key),
        Some(json!({"gpus": [0]})),
    )
    .await;
    assert_eq!(pst, StatusCode::OK);
    assert_eq!(pbody[0]["paused"], true);
    assert_eq!(pause_table.get_by_index(0).unwrap().load(), BIT_API);
    assert_eq!(pause_table.get_by_index(1).unwrap().load(), 0);

    // 3. Transition outside schedule window (20:00 UTC):
    //    GPU 0 now holds BOTH BIT_API | BIT_SCHEDULE, GPU 1 holds BIT_SCHEDULE,
    //    and PoolManager drops socket cleanly (`IdleScheduleOff`).
    let t_outside = 20 * 3600;
    let out_off = safety.tick(t_outside, &empty_sensors);
    assert!(out_off.all_gpus_scheduled_off);
    assert_eq!(
        pause_table.get_by_index(0).unwrap().load(),
        BIT_API | BIT_SCHEDULE
    );
    assert_eq!(pause_table.get_by_index(1).unwrap().load(), BIT_SCHEDULE);

    pool_handle.set_all_gpus_scheduled_off(true);
    pool_handle.set_all_gpus_paused(pause_table.all_paused());
    tokio::time::timeout(Duration::from_secs(3), async {
        while pool_handle.runtime_snapshot().load().connected {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("pool disconnected on schedule off");

    // 4. Resume API pause on GPU 0 while still outside schedule -> BIT_API clears, BIT_SCHEDULE stays!
    bridge.resume_gpus(Some(vec![0])).unwrap();
    assert_eq!(pause_table.get_by_index(0).unwrap().load(), BIT_SCHEDULE);
    assert!(pause_table.get_by_index(0).unwrap().is_paused());

    // 5. Re-enter active schedule window (09:00 UTC next day) -> both GPUs unpaused & pool reconnects!
    let t_back_in = 24 * 3600 + 9 * 3600;
    let out_back = safety.tick(t_back_in, &empty_sensors);
    assert!(!out_back.all_gpus_scheduled_off);
    assert!(!pause_table.get_by_index(0).unwrap().is_paused());
    assert!(!pause_table.get_by_index(1).unwrap().is_paused());

    pool_handle.set_all_gpus_scheduled_off(false);
    pool_handle.set_all_gpus_paused(false);
    tokio::time::timeout(Duration::from_secs(3), async {
        while !pool_handle.runtime_snapshot().load().connected {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("pool reconnected when schedule window resumed");

    let _ = shutdown_tx.send(());
    let _ = tokio::time::timeout(Duration::from_secs(2), api_task).await;
    pool_handle.shutdown(Duration::from_millis(200));
    let _ = tokio::time::timeout(Duration::from_secs(2), pm_task).await;
    pool_task.abort();
}
