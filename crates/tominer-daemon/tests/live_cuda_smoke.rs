//! Gentle cross-platform live NVIDIA CUDA end-to-end smoke test.
//!
//! Spawns the real `tominer` daemon against an in-process localhost mock Pearl Stratum v2 pool
//! serving a tiny `256x512x256` job with a generous target, verifies `/readyz` -> 200,
//! inspects `/summary` (GPU lane + NVML telemetry), accepts 2 real `pow_ref`-verified shares,
//! and terminates immediately (< 1 s compute).
//!
//! Self-skips cleanly on hosts without NVIDIA CUDA drivers/devices or `tominer-cuda.prlkb`.

use std::net::TcpListener as StdTcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tominer_core::protocol::{ActiveJob, ProofEncoding};
use tominer_hal::cuda::CudaBackend;
use tominer_hal::{ComputeBackend, HalError};
use tominer_pearl::{
    build_reference_matrices, decode_plain_proof_wire, verify_candidate, QualifiedProfile,
    VerificationContext,
};

struct ChildGuard(Option<Child>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn find_tominer_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("TOMINER_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(p) = option_env!("CARGO_BIN_EXE_tominer") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            let exe_name = if cfg!(windows) {
                "tominer.exe"
            } else {
                "tominer"
            };
            let sibling = dir.join(exe_name);
            if sibling.is_file() {
                return Some(sibling);
            }
            if let Some(parent) = dir.parent() {
                let up = parent.join(exe_name);
                if up.is_file() {
                    return Some(up);
                }
            }
        }
    }
    None
}

fn find_cuda_bundle() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("TOMINER_KERNEL_BUNDLE") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            let sibling = dir.join("tominer-cuda.prlkb");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ws_bundle = manifest_dir
        .join("../..")
        .join("target/prlkb/tominer-cuda.prlkb");
    if ws_bundle.is_file() {
        return Some(ws_bundle);
    }
    let cwd_bundle = PathBuf::from("target/prlkb/tominer-cuda.prlkb");
    if cwd_bundle.is_file() {
        return Some(cwd_bundle);
    }
    None
}

fn reserve_ephemeral_port() -> u16 {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local_addr").port()
}

async fn http_get(addr: &str, path: &str) -> Result<(u16, String), std::io::Error> {
    let mut stream = TcpStream::connect(addr).await?;
    let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).await?;

    let (head, body) = raw
        .split_once("\r\n\r\n")
        .or_else(|| raw.split_once("\n\n"))
        .unwrap_or((raw.as_str(), ""));
    let status_line = head.lines().next().unwrap_or("");
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((code, body.to_string()))
}

fn run_live_cuda_smoke(mode_label: &str, isolate_gpus: bool) {
    let backend = match CudaBackend::load() {
        Ok(b) => b,
        Err(HalError::DriverMissing(msg)) => {
            eprintln!("skipping {mode_label}: {msg}");
            return;
        }
        Err(e) => panic!("unexpected CudaBackend::load error: {e}"),
    };

    let devs = backend
        .enumerate_devices()
        .expect("CudaBackend::enumerate_devices");
    if devs.is_empty() {
        eprintln!("skipping {mode_label}: no NVIDIA CUDA GPUs present");
        return;
    }

    let Some(bundle_path) = find_cuda_bundle() else {
        eprintln!("skipping {mode_label}: tominer-cuda.prlkb not found");
        return;
    };
    let Some(bin_path) = find_tominer_bin() else {
        eprintln!("skipping {mode_label}: tominer binary not found");
        return;
    };

    eprintln!(
        "[{mode_label}] detected {} ({}, {}), isolate_gpus={isolate_gpus}, bin={}, bundle={}",
        devs[0].name,
        devs[0].pci_bdf,
        devs[0].arch_tag,
        bin_path.display(),
        bundle_path.display()
    );

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    rt.block_on(async move {
        let params = QualifiedProfile::SelfTestCompact.params();
        let mut header = [0u8; 76];
        for (i, b) in header.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(7);
        }
        // Very generous target (~1 in 16 tiles) so 2 shares are found within 1-2 tiny slices (< 50 ms GPU time).
        let mut target_be = [0xffu8; 32];
        target_be[0] = 0x10;

        let ref_mats = Arc::new(build_reference_matrices(&header, params).expect("ref mats"));
        let verify_job = Arc::new(ActiveJob {
            job_generation: 1,
            job_id: "cuda-smoke-1".into(),
            header_76b: header,
            target_be,
            clean_jobs: true,
            params,
        });

        let accepted = Arc::new(AtomicUsize::new(0));
        let rejected = Arc::new(AtomicUsize::new(0));
        let authorized = Arc::new(AtomicUsize::new(0));

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock Stratum");
        let pool_addr = listener.local_addr().expect("pool addr");
        let api_port = reserve_ephemeral_port();
        let api_addr = format!("127.0.0.1:{api_port}");

        let srv_acc = Arc::clone(&accepted);
        let srv_rej = Arc::clone(&rejected);
        let srv_auth = Arc::clone(&authorized);
        let srv_mats = Arc::clone(&ref_mats);
        let srv_job = Arc::clone(&verify_job);
        let header_hex = hex::encode(header);
        let target_hex = hex::encode(target_be);

        let srv_task = tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                let acc = Arc::clone(&srv_acc);
                let rej = Arc::clone(&srv_rej);
                let auth = Arc::clone(&srv_auth);
                let mats = Arc::clone(&srv_mats);
                let job = Arc::clone(&srv_job);
                let h_hex = header_hex.clone();
                let t_hex = target_hex.clone();

                tokio::spawn(async move {
                    let (rd, mut wr) = socket.into_split();
                    let mut lines = BufReader::new(rd).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                            continue;
                        };
                        let id = val.get("id").cloned().unwrap_or(serde_json::json!(1));
                        let method = val.get("method").and_then(|v| v.as_str()).unwrap_or("");
                        if method == "mining.authorize" {
                            auth.fetch_add(1, Ordering::SeqCst);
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
                                "{{\"id\":null,\"method\":\"mining.notify\",\"params\":{{\"job_id\":\"cuda-smoke-1\",\"header\":\"{h_hex}\",\"target\":\"{t_hex}\",\"clean_jobs\":true}}}}\n"
                            );
                            let _ = wr.write_all(notify.as_bytes()).await;
                            let _ = wr.flush().await;
                        } else if method == "mining.submit" {
                            let b64 = val
                                .get("params")
                                .and_then(|p| p.get("plain_proof"))
                                .and_then(|s| s.as_str())
                                .unwrap_or("");
                            let ok = decode_plain_proof_wire(b64, ProofEncoding::Zstd)
                                .ok()
                                .and_then(|proof| {
                                    verify_candidate(
                                        &job,
                                        &proof,
                                        &VerificationContext::Materialized(&mats),
                                        None,
                                    )
                                    .ok()
                                })
                                .is_some();
                            if ok {
                                acc.fetch_add(1, Ordering::SeqCst);
                            } else {
                                rej.fetch_add(1, Ordering::SeqCst);
                            }
                            let resp = format!("{{\"id\":{id},\"result\":{ok},\"error\":null}}\n");
                            let _ = wr.write_all(resp.as_bytes()).await;
                            let _ = wr.flush().await;
                        }
                    }
                });
            }
        });

        let state_dir = tempfile::tempdir().expect("temp state dir");
        let mut cmd = Command::new(&bin_path);
        cmd.args([
            "-o",
            &format!("stratum+tcp://{pool_addr}"),
            "-u",
            "prl1qtestcudasmoke.worker0",
            "-a",
            &api_addr,
            "--disable-gpu-amd",
            "--no-tips",
            "--no-color",
            "--log-level",
            "info",
        ]);
        if isolate_gpus {
            cmd.arg("--isolate-gpus");
        }
        cmd.arg("--kernel-bundle")
            .arg(&bundle_path)
            .arg("--state-dir")
            .arg(state_dir.path())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let child = cmd.spawn().expect("spawn tominer");
        let guard = ChildGuard(Some(child));

        // Wait for /readyz -> 200, >= 2 accepted shares, and /summary reflecting connected pool,
        // non-zero rig hashrate, and >= 2 accepted shares (bounded 30 s budget for cold PTX JIT).
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut ready = false;
        let mut last_summary = String::new();
        let mut last_summary_json: Option<serde_json::Value> = None;
        while Instant::now() < deadline {
            if let Ok((code, body)) = http_get(&api_addr, "/readyz").await {
                if code == 200 {
                    ready = true;
                }
                let _ = body;
            }
            if ready && accepted.load(Ordering::SeqCst) >= 2 {
                if let Ok((200, sum)) = http_get(&api_addr, "/summary").await {
                    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&sum) {
                        let pool_ok = parsed["pool"]["connected"].as_bool().unwrap_or(false);
                        let hs_ok = parsed["hashrate"].as_f64().unwrap_or(0.0) > 0.0;
                        let shares_ok = parsed["accepted_shares"].as_u64().unwrap_or(0) >= 2
                            && parsed["gpus"][0]["accepted_shares"].as_u64().unwrap_or(0) >= 2;
                        last_summary = sum;
                        last_summary_json = Some(parsed);
                        if pool_ok && hs_ok && shares_ok {
                            break;
                        }
                    } else {
                        last_summary = sum;
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        // Terminate daemon + child worker immediately (Job Object on Windows cleans up children too).
        drop(guard);
        srv_task.abort();

        let acc_cnt = accepted.load(Ordering::SeqCst);
        let rej_cnt = rejected.load(Ordering::SeqCst);
        let auth_cnt = authorized.load(Ordering::SeqCst);
        eprintln!(
            "[{mode_label}] ready={ready} auth={auth_cnt} accepted={acc_cnt} rejected={rej_cnt}"
        );
        if !last_summary.is_empty() {
            eprintln!("[{mode_label}] /summary={last_summary}");
        }

        assert!(ready, "{mode_label}: /readyz did not become 200 within 30s");
        assert!(auth_cnt >= 1, "{mode_label}: expected mining.authorize");
        assert!(
            acc_cnt >= 2,
            "{mode_label}: expected >= 2 pow_ref-verified CUDA shares accepted, got {acc_cnt}"
        );
        assert_eq!(rej_cnt, 0, "{mode_label}: expected 0 rejected shares, got {rej_cnt}");

        let sum = last_summary_json.expect("expected valid JSON from GET /summary");
        assert_eq!(
            sum["pool"]["connected"],
            serde_json::Value::Bool(true),
            "{mode_label}: expected /summary pool.connected == true, got {sum}"
        );
        assert!(
            sum["hashrate"].as_f64().unwrap_or(0.0) > 0.0,
            "{mode_label}: expected /summary rig hashrate > 0.0, got {sum}"
        );
        assert!(
            sum["hashrate_1m"].as_f64().unwrap_or(0.0) > 0.0,
            "{mode_label}: expected /summary rig hashrate_1m > 0.0, got {sum}"
        );
        assert!(
            sum["accepted_shares"].as_u64().unwrap_or(0) >= 2,
            "{mode_label}: expected /summary accepted_shares >= 2, got {sum}"
        );
        assert!(
            sum["gpus"][0]["accepted_shares"].as_u64().unwrap_or(0) >= 2,
            "{mode_label}: expected /summary gpus[0].accepted_shares >= 2, got {sum}"
        );
        if sum["power_w"].as_f64().is_some_and(|w| w > 0.0) {
            assert!(
                sum["hashrate_per_watt"].as_f64().unwrap_or(0.0) > 0.0,
                "{mode_label}: expected /summary hashrate_per_watt > 0.0 when power_w > 0, got {sum}"
            );
            assert!(
                sum["gpus"][0]["hashrate_per_watt"].as_f64().unwrap_or(0.0) > 0.0,
                "{mode_label}: expected /summary gpus[0].hashrate_per_watt > 0.0 when power_w > 0, got {sum}"
            );
        }
    });
}

#[test]
fn live_cuda_mock_pool_smoke() {
    run_live_cuda_smoke("live_cuda_smoke", false);
}

#[test]
fn live_cuda_isolate_gpus_smoke() {
    run_live_cuda_smoke("live_cuda_isolate_gpus", true);
}
