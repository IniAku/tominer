//! End-to-end `--isolate-gpus` brokered IPC integration tests (Milestone M2).
//!
//! Runs completely offline over loopback (compatible with `unshare -Urn`) using the real
//! `tominer` binary with `--isolate-gpus`:
//! - Verifies single Stratum `v2` TCP connection across 2 isolated GPU workers.
//! - Verifies disjoint 64-bit nonce partitions (`pci_slot`, `epoch`, `session_salt`).
//! - Verifies real `PlainProof` `VerifiedShare` submission through `PRLI` IPC -> `PoolManager`.
//! - Verifies `pearl.challenge` routing through `PRLI` IPC -> `pearl.challenge_response`.
//! - Verifies broker Axum `/readyz`, `/summary`, and `POST /control/pause` -> `SetPauseMask`.
//! - Verifies single-GPU `exit 72` fault restarts ONLY GPU 0 with incremented `epoch` and
//!   `vram_quarantine_required = true`, while GPU 1 keeps its exact same PID and the single
//!   Stratum TCP connection remains completely uninterrupted.

#![cfg(feature = "test-harness")]

use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use http::{header, Method, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;
use tominer_core::pause_mask::BIT_API;
use tominer_core::protocol::{PlainProof, ProofEncoding};
use tominer_pearl::{compute_header_hash, NoncePartition};
use tominer_stratum::decode_plain_proof;

#[derive(Debug, Deserialize)]
struct TraceRecord {
    pid: u32,
    assigned_pci: Option<String>,
    prior_fault_count: u32,
    #[allow(dead_code)]
    prior_freeze_count: u32,
    vram_quarantine_required: bool,
}

#[derive(Debug, Clone)]
struct SubmittedShareRecord {
    job_id: String,
    proof: PlainProof,
    slot: u8,
    epoch: u8,
}

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    #[allow(dead_code)]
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

fn read_traces(path: &Path) -> Vec<TraceRecord> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<TraceRecord>(l).ok())
        .collect()
}

fn read_events(path: &Path) -> Vec<Value> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect()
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
    if let Ok(stat) = fs::read_to_string(proc_dir.join("stat")) {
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

#[tokio::test]
async fn broker_isolate_gpus_single_stratum_disjoint_nonces_api_pause_and_fault_isolation() {
    let tmp = tempfile::tempdir().unwrap();
    let trace_file = tmp.path().join("trace.jsonl");
    let event_file = tmp.path().join("events.jsonl");
    let fault_trigger_file = tmp.path().join("trigger_gpu0_fault");

    let header_76b = [0xABu8; 76];
    let expected_header_hash = compute_header_hash(&header_76b);
    let header_hex = "ab".repeat(76);
    let target_hex = "ff".repeat(32);

    // 1. In-process mock Pearl Stratum v2 server counting exact TCP connections accepted.
    let stratum_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let stratum_addr = stratum_listener.local_addr().unwrap();
    let accept_count = Arc::new(AtomicUsize::new(0));
    let submitted_shares = Arc::new(Mutex::new(Vec::<SubmittedShareRecord>::new()));
    let challenge_responses = Arc::new(Mutex::new(Vec::<Value>::new()));

    let accept_count_srv = Arc::clone(&accept_count);
    let shares_srv = Arc::clone(&submitted_shares);
    let chal_srv = Arc::clone(&challenge_responses);
    let hdr_hex_srv = header_hex.clone();
    let tgt_hex_srv = target_hex.clone();

    let server_task = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = stratum_listener.accept().await else {
                break;
            };
            accept_count_srv.fetch_add(1, Ordering::SeqCst);

            let shares = Arc::clone(&shares_srv);
            let chals = Arc::clone(&chal_srv);
            let h_hex = hdr_hex_srv.clone();
            let t_hex = tgt_hex_srv.clone();

            tokio::spawn(async move {
                let (rh, mut wh) = sock.split();
                let mut reader = BufReader::new(rh);
                let mut line = String::new();
                let mut sent_initial_job = false;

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
                            assert_eq!(msg["params"]["type"], "v2");
                            let resp = json!({
                                "id": id,
                                "result": {"authorized": true, "type": "v2", "encoding": "zstd"},
                                "error": null
                            });
                            let _ = wh.write_all(format!("{resp}\n").as_bytes()).await;

                            if !sent_initial_job {
                                sent_initial_job = true;
                                let notify = json!({
                                    "id": null,
                                    "method": "mining.notify",
                                    "params": {
                                        "job_id": "broker-job-1",
                                        "header": h_hex,
                                        "target": t_hex,
                                        "clean_jobs": true
                                    }
                                });
                                let _ = wh.write_all(format!("{notify}\n").as_bytes()).await;

                                let challenge = json!({
                                    "id": null,
                                    "method": "pearl.challenge",
                                    "params": {
                                        "seed": "0102030405060708090a0b0c0d0e0f10",
                                        "difficulty": 4
                                    }
                                });
                                let _ = wh.write_all(format!("{challenge}\n").as_bytes()).await;
                                let _ = wh.flush().await;
                            }
                        }
                        "mining.submit" => {
                            let job_id = msg["params"]["job_id"]
                                .as_str()
                                .unwrap_or_default()
                                .to_string();
                            let b64 = msg["params"]["plain_proof"].as_str().unwrap_or_default();
                            if let Ok(proof) = decode_plain_proof(b64, ProofEncoding::Zstd) {
                                let nonce = u64::from_le_bytes(
                                    proof.a.proof.leaf_data[0][..8]
                                        .try_into()
                                        .unwrap_or([0; 8]),
                                );
                                let (slot, epoch, _, _) = NoncePartition::decode(nonce);
                                shares.lock().await.push(SubmittedShareRecord {
                                    job_id,
                                    proof,
                                    slot,
                                    epoch,
                                });
                                let resp = json!({"id": id, "result": true, "error": null});
                                let _ = wh.write_all(format!("{resp}\n").as_bytes()).await;
                                let _ = wh.flush().await;
                            } else {
                                let resp = json!({"id": id, "result": false, "error": "bad proof"});
                                let _ = wh.write_all(format!("{resp}\n").as_bytes()).await;
                                let _ = wh.flush().await;
                            }
                        }
                        "pearl.challenge_response" => {
                            chals.lock().await.push(msg["params"].clone());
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
        }
    });

    // 2. Spawn real `tominer --isolate-gpus` broker with 2 isolated GPU slots.
    let api_addr = alloc_free_loopback_addr();
    let api_key = "broker-test-secret";

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tominer"));
    for (k, _) in std::env::vars() {
        if k.starts_with("TOMINER_") {
            cmd.env_remove(k);
        }
    }
    let mut sup = ChildGuard::new(
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("TOMINER_TEST_ISOLATE_DEVICES", "0000:01:00.0,0000:09:00.0")
            .env("TOMINER_TEST_SCENARIO", "broker_mine_and_fault_one")
            .env("TOMINER_TEST_TRACE_FILE", &trace_file)
            .env("TOMINER_TEST_EVENT_FILE", &event_file)
            .env("TOMINER_TEST_FAULT_TRIGGER_FILE", &fault_trigger_file)
            .args([
                "--isolate-gpus",
                "-o",
                &format!("stratum+tcp://127.0.0.1:{}", stratum_addr.port()),
                "-u",
                "prl1qbrokerwallet",
                "-w",
                "rig0",
                "--api-port",
                &api_addr.to_string(),
                "--api-key",
                api_key,
                "--api-control",
                "all",
                "--state-dir",
                &tmp.path().to_string_lossy(),
            ])
            .spawn()
            .unwrap(),
    );

    // 3. Wait for broker `/readyz` -> 200 OK and `/summary` showing both GPUs live + pool connected.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(stream) = TcpStream::connect(api_addr).await {
            drop(stream);
            let (st, rz) = http_request(api_addr, Method::GET, "/readyz", None, None).await;
            let (st2, sum) =
                http_request(api_addr, Method::GET, "/summary", Some(api_key), None).await;
            let share_count = submitted_shares.lock().await.len();
            let chal_count = challenge_responses.lock().await.len();
            if st == StatusCode::OK
                && rz["ready"] == true
                && st2 == StatusCode::OK
                && sum["pool"]["connected"] == true
                && sum["gpus"].as_array().is_some_and(|g| {
                    g.len() == 2
                        && g[0]["hashrate"].as_f64().unwrap_or(0.0) > 0.0
                        && g[1]["hashrate"].as_f64().unwrap_or(0.0) > 0.0
                })
                && sum["accepted_shares"].as_u64().unwrap_or(0) >= 2
                && share_count >= 2
                && chal_count >= 1
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for broker /readyz 200 & live summary: readyz=({st},{rz}), summary=({st2},{sum}), shares={share_count}, chals={chal_count}"
            );
        } else {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for broker API listener on {api_addr}"
            );
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }

    // 4. Assert exactly 1 Stratum TCP connection and >= 2 decoded PlainProof shares from BOTH slots.
    assert_eq!(
        accept_count.load(Ordering::SeqCst),
        1,
        "broker must multiplex both isolated GPUs over exactly 1 Stratum connection"
    );

    {
        let shares = submitted_shares.lock().await;
        assert!(shares.len() >= 2);
        assert!(shares
            .iter()
            .all(|s| s.job_id == "broker-job-1" && s.proof.a.proof.root == expected_header_hash));
        assert!(
            shares.iter().any(|s| s.slot == 0 && s.epoch == 0),
            "expected verified share from GPU slot 0 (epoch 0), got {:?}",
            shares.iter().map(|s| (s.slot, s.epoch)).collect::<Vec<_>>()
        );
        assert!(
            shares.iter().any(|s| s.slot == 1 && s.epoch == 0),
            "expected verified share from GPU slot 1 (epoch 0), got {:?}",
            shares.iter().map(|s| (s.slot, s.epoch)).collect::<Vec<_>>()
        );
    }

    // Verify AssignJob events show strictly disjoint nonce_start partitions across GPU 0 & GPU 1.
    let initial_events = read_events(&event_file);
    let gpu0_assign = initial_events
        .iter()
        .find(|e| e["kind"] == "assign_job" && e["pci"] == "0000:01:00.0")
        .expect("GPU 0 received AssignJob");
    let gpu1_assign = initial_events
        .iter()
        .find(|e| e["kind"] == "assign_job" && e["pci"] == "0000:09:00.0")
        .expect("GPU 1 received AssignJob");
    assert_ne!(
        gpu0_assign["nonce_start"], gpu1_assign["nonce_start"],
        "GPU 0 and GPU 1 must receive strictly disjoint nonce partitions"
    );
    assert_eq!(gpu0_assign["slot"], 0);
    assert_eq!(gpu1_assign["slot"], 1);
    assert_eq!(gpu0_assign["epoch"], 0);
    assert_eq!(gpu1_assign["epoch"], 0);

    // 5. POST /control/pause targeting GPU 1 -> verify worker 1 receives SetPauseMask (BIT_API = 4).
    let (pause_st, pause_body) = http_request(
        api_addr,
        Method::POST,
        "/control/pause",
        Some(api_key),
        Some(json!({ "gpus": [1] })),
    )
    .await;
    assert_eq!(pause_st, StatusCode::OK);
    assert_eq!(pause_body[0]["id"], 1);
    assert_eq!(pause_body[0]["paused"], true);

    let pause_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let evs = read_events(&event_file);
        if evs.iter().any(|e| {
            e["kind"] == "set_pause_mask"
                && e["pci"] == "0000:09:00.0"
                && e["mask"] == u64::from(BIT_API)
        }) {
            break;
        }
        assert!(
            Instant::now() < pause_deadline,
            "timed out waiting for SetPauseMask on GPU 1; events={evs:?}"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let (sum_st, paused_sum) =
        http_request(api_addr, Method::GET, "/summary", Some(api_key), None).await;
    assert_eq!(sum_st, StatusCode::OK);
    assert_eq!(paused_sum["gpus"][1]["status"], "paused");

    // 6. Trigger exit 72 fault on GPU 0 worker:
    //    Assert ONLY GPU 0 restarts (with epoch=1 and vram_quarantine_required=true),
    //    GPU 1 keeps its exact same PID uninterrupted, and mock Stratum STILL has only 1 connection!
    fs::write(&fault_trigger_file, b"fault\n").unwrap();

    let restart_deadline = Instant::now() + Duration::from_secs(8);
    loop {
        let traces = read_traces(&trace_file);
        let evs = read_events(&event_file);
        let gpu0_epoch1_assign = evs.iter().any(|e| {
            e["kind"] == "assign_job"
                && e["pci"] == "0000:01:00.0"
                && e["epoch"] == 1
                && e["vram_quarantine_required"] == true
        });
        let gpu0_epoch1_share = submitted_shares
            .lock()
            .await
            .iter()
            .any(|s| s.slot == 0 && s.epoch == 1);

        if traces.len() >= 3 && gpu0_epoch1_assign && gpu0_epoch1_share {
            break;
        }
        assert!(
            Instant::now() < restart_deadline,
            "timed out waiting for GPU 0 epoch=1 restart & share; traces={}, events={}",
            traces.len(),
            evs.len()
        );
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    let final_traces = read_traces(&trace_file);
    let gpu0_runs: Vec<&TraceRecord> = final_traces
        .iter()
        .filter(|t| t.assigned_pci.as_deref() == Some("0000:01:00.0"))
        .collect();
    let gpu1_runs: Vec<&TraceRecord> = final_traces
        .iter()
        .filter(|t| t.assigned_pci.as_deref() == Some("0000:09:00.0"))
        .collect();

    assert_eq!(gpu0_runs.len(), 2, "GPU 0 must restart exactly once");
    assert_eq!(gpu1_runs.len(), 1, "GPU 1 must NOT restart");
    assert_ne!(gpu0_runs[0].pid, gpu0_runs[1].pid);
    assert_eq!(gpu0_runs[1].prior_fault_count, 1);
    assert!(gpu0_runs[1].vram_quarantine_required);

    let _gpu1_pid = gpu1_runs[0].pid;
    let _gpu0_new_pid = gpu0_runs[1].pid;
    #[cfg(target_os = "linux")]
    assert!(
        is_pid_alive(_gpu1_pid),
        "GPU 1 worker PID {_gpu1_pid} must remain alive uninterrupted"
    );

    // Critical M2 invariant: zero Stratum reconnect drop across single-GPU fault/restart!
    assert_eq!(
        accept_count.load(Ordering::SeqCst),
        1,
        "Stratum TCP connection count must remain 1 across single-GPU fault & restart"
    );

    // 7. Clean SIGTERM teardown of broker + both workers.
    #[cfg(unix)]
    // SAFETY: `sup.id()` is our live child broker process.
    unsafe {
        libc::kill(sup.id() as libc::pid_t, libc::SIGTERM);
    }
    let status = sup.wait().unwrap();
    assert_eq!(status.code(), Some(0));

    #[cfg(target_os = "linux")]
    {
        assert!(wait_until_pid_dead(_gpu1_pid, Duration::from_secs(2)));
        assert!(wait_until_pid_dead(_gpu0_new_pid, Duration::from_secs(2)));
    }

    server_task.abort();
}
