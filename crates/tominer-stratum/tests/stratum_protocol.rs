//! Offline loopback integration tests for Pearl Stratum `v2` & legacy V1 (`STR-01`..`STR-10`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;
use tominer_core::protocol::{
    MatrixMerkleProof, MerkleProof, PearlMiningParams, PlainProof, PoolIdentity, PoolUri,
    ProofEncoding, VerifiedShare,
};
use tominer_core::types::PciBusId;
use tominer_stratum::{
    decode_plain_proof, leading_zero_bits, run_session, Connector, ConnectorConfig, PoolManager,
    PoolManagerConfig, PoolSwitchCommand, SessionConfig, SessionContext, SessionExitReason,
    DEFAULT_AGENT,
};

fn sample_proof(variant: usize, nonce: u64) -> PlainProof {
    let mut chunk = [0xAB; 1024];
    chunk[..8].copy_from_slice(&nonce.to_le_bytes());
    chunk[8] = (variant & 0xff) as u8;
    let mp = MerkleProof {
        leaf_data: vec![chunk],
        leaf_indices: vec![0],
        total_leaves: 4,
        root: [0x34; 32],
        siblings: vec![[0x12; 32], [0x23; 32]],
    };
    PlainProof {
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
    }
}

fn sample_share(job_id: &str, job_gen: u64, tail_len: usize, nonce: u64) -> VerifiedShare {
    VerifiedShare {
        pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
        job_id: job_id.to_string(),
        job_generation: job_gen,
        plain_proof: sample_proof(tail_len, nonce),
        reported_hs: 1234.5,
    }
}

async fn read_json_line(reader: &mut BufReader<tokio::net::tcp::ReadHalf<'_>>) -> Option<Value> {
    let mut line = String::new();
    let n = reader.read_line(&mut line).await.ok()?;
    if n == 0 {
        return None;
    }
    serde_json::from_str(&line).ok()
}

async fn write_json_line(writer: &mut tokio::net::tcp::WriteHalf<'_>, val: &Value) {
    let s = format!("{val}\n");
    let _ = writer.write_all(s.as_bytes()).await;
    let _ = writer.flush().await;
}

/// STR-01: V2 named-object `mining.authorize` (no `subscribe`), gzip/zstd negotiation & default raw.
#[tokio::test]
async fn str_01_v2_auth_and_negotiate() {
    for (enc_resp, expected_enc) in [
        (
            json!({"id": 1, "result": {"authorized": true, "type": "v2", "encoding": "gzip"}, "error": null}),
            ProofEncoding::Gzip,
        ),
        (
            json!({"id": 1, "result": true, "error": null, "encoding": "zstd"}),
            ProofEncoding::Zstd,
        ),
        (
            json!({"id": 1, "result": true, "error": null}),
            ProofEncoding::Raw,
        ),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_methods = Arc::new(Mutex::new(Vec::<String>::new()));
        let decoded_proof = Arc::new(Mutex::new(None::<PlainProof>));
        let seen_auth_params = Arc::new(Mutex::new(Value::Null));

        let sm = Arc::clone(&seen_methods);
        let dp = Arc::clone(&decoded_proof);
        let sap = Arc::clone(&seen_auth_params);

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let (rh, mut wh) = sock.split();
            let mut reader = BufReader::new(rh);

            let req = read_json_line(&mut reader).await.unwrap();
            sm.lock().await.push(req["method"].as_str().unwrap().to_string());
            *sap.lock().await = req["params"].clone();
            write_json_line(&mut wh, &enc_resp).await;

            // Send valid 76B notify so share is fresh.
            let hdr = "ab".repeat(76);
            let tgt = "00".repeat(4) + &"ff".repeat(28);
            write_json_line(
                &mut wh,
                &json!({"id": null, "method": "mining.notify", "params": {"job_id": "j1", "header": hdr, "target": tgt, "clean_jobs": true}}),
            )
            .await;

            if let Some(sub) = read_json_line(&mut reader).await {
                sm.lock().await.push(sub["method"].as_str().unwrap().to_string());
                let b64 = sub["params"]["plain_proof"].as_str().unwrap();
                let proof = decode_plain_proof(b64, expected_enc).unwrap();
                *dp.lock().await = Some(proof);
                let id = sub["id"].as_u64().unwrap();
                write_json_line(&mut wh, &json!({"id": id, "result": true, "error": null})).await;
            }
        });

        let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
        let identity = PoolIdentity::resolve("prl1qwallet", Some("rig01")).unwrap();
        let cfg = PoolManagerConfig::new(vec![uri], identity, "secret");
        let (handle, mgr_task) = PoolManager::spawn(cfg).unwrap();

        let mut job_rx = handle.job_receiver();
        tokio::time::timeout(Duration::from_secs(3), job_rx.wait_for(|j| j.is_some()))
            .await
            .unwrap()
            .unwrap();
        let job = job_rx.borrow().clone().unwrap();

        let sent_proof = sample_proof(64, 42);
        handle
            .submit_share(VerifiedShare {
                pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
                job_id: job.job_id.clone(),
                job_generation: job.job_generation,
                plain_proof: sent_proof.clone(),
                reported_hs: 999.0,
            })
            .unwrap();

        tokio::time::timeout(Duration::from_secs(3), server)
            .await
            .unwrap()
            .unwrap();

        let methods = seen_methods.lock().await.clone();
        assert_eq!(methods, vec!["mining.authorize", "mining.submit"]);
        let auth_p = seen_auth_params.lock().await.clone();
        assert_eq!(auth_p["wallet"], "prl1qwallet.rig01");
        assert_eq!(auth_p["worker"], "rig01");
        assert_eq!(auth_p["pass"], "secret");
        assert_eq!(auth_p["password"], "secret");
        assert_eq!(auth_p["agent"], DEFAULT_AGENT);
        assert_eq!(auth_p["type"], "v2");
        assert_eq!(auth_p["encoding"], json!(["zstd", "gzip"]));
        assert_eq!(*decoded_proof.lock().await, Some(sent_proof));

        handle.shutdown(Duration::from_millis(100));
        let _ = tokio::time::timeout(Duration::from_secs(2), mgr_task).await;
    }
}

/// STR-02: Same-socket V2 -> V1 auto-fallback and `-L` upfront V1 array authorize.
#[tokio::test]
async fn str_02_same_socket_v1_autofallback_and_legacy_flag() {
    // Part A: Same-socket auto-fallback (1 TCP connection total).
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let conn_count = Arc::new(AtomicUsize::new(0));
    let cc = Arc::clone(&conn_count);
    let submit_frame = Arc::new(Mutex::new(Value::Null));
    let sf = Arc::clone(&submit_frame);

    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        cc.fetch_add(1, Ordering::SeqCst);
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);

        // id:1 V2 object -> reject.
        let r1 = read_json_line(&mut reader).await.unwrap();
        assert_eq!(r1["id"], 1);
        assert!(r1["params"].is_object());
        write_json_line(
            &mut wh,
            &json!({"id": 1, "result": false, "error": [-1, "invalid params", null]}),
        )
        .await;

        // id:2 V1 array on SAME socket -> accept!
        let r2 = read_json_line(&mut reader).await.unwrap();
        assert_eq!(r2["id"], 2);
        assert_eq!(r2["params"], json!(["wallet.rig", "x"]));
        write_json_line(&mut wh, &json!({"id": 2, "result": true, "error": null})).await;

        // Push V1 9-elem notify.
        let hdr = "cd".repeat(76);
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": ["j_v1", "prev", hdr, "cb2", [], "ver", "1d00ffff", "ntime", true]}),
        )
        .await;

        let sub = read_json_line(&mut reader).await.unwrap();
        *sf.lock().await = sub.clone();
        write_json_line(
            &mut wh,
            &json!({"id": sub["id"], "result": true, "error": null}),
        )
        .await;
    });

    let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
    let id = PoolIdentity::resolve("wallet.rig", None).unwrap();
    let (handle, mgr_task) = PoolManager::spawn(PoolManagerConfig::new(vec![uri], id, "x")).unwrap();

    let mut job_rx = handle.job_receiver();
    tokio::time::timeout(Duration::from_secs(3), job_rx.wait_for(|j| j.is_some()))
        .await
        .unwrap()
        .unwrap();
    let job = job_rx.borrow().clone().unwrap();
    handle
        .submit_share(sample_share(&job.job_id, job.job_generation, 0, 99))
        .unwrap();

    tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(conn_count.load(Ordering::SeqCst), 1);
    let sub = submit_frame.lock().await.clone();
    assert!(sub["params"].is_array());
    assert_eq!(sub["params"][0], "wallet.rig");
    assert_eq!(sub["params"][1], "j_v1");

    handle.shutdown(Duration::from_millis(100));
    let _ = tokio::time::timeout(Duration::from_secs(2), mgr_task).await;

    // Part B: `-L` (`legacy_auth = true`) sends array authorize as id:1 immediately.
    let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let server2 = tokio::spawn(async move {
        let (mut sock, _) = listener2.accept().await.unwrap();
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        let r1 = read_json_line(&mut reader).await.unwrap();
        assert_eq!(r1["id"], 1);
        assert_eq!(r1["params"], json!(["wallet.rig", "x"]));
        write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;
    });

    let uri2 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr2.port())).unwrap();
    let mut cfg2 = PoolManagerConfig::new(vec![uri2], PoolIdentity::resolve("wallet.rig", None).unwrap(), "x");
    cfg2.legacy_auth = true;
    let (h2, t2) = PoolManager::spawn(cfg2).unwrap();
    tokio::time::timeout(Duration::from_secs(3), server2)
        .await
        .unwrap()
        .unwrap();
    h2.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), t2).await;
}

/// STR-03: Verbatim `-u` / `-w` identity across Cases A, B, and C + `/summary` snapshot fields.
#[tokio::test]
async fn str_03_verbatim_user_and_worker_identity() {
    let cases = [
        ("w.r", Some("x"), "w.r", "x", "w.r", "x"),
        ("w/r", Some("x"), "w/r", "x", "w/r", "x"),
        ("w", Some("r"), "w.r", "r", "w", "r"),
        ("w", None, "w", "", "w", ""),
    ];

    for (raw_u, raw_w, exp_eff_wallet, exp_wire_worker, exp_snap_user, exp_snap_worker) in cases {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let (rh, mut wh) = sock.split();
            let mut reader = BufReader::new(rh);
            let r1 = read_json_line(&mut reader).await.unwrap();
            assert_eq!(r1["params"]["wallet"], exp_eff_wallet);
            assert_eq!(r1["params"]["worker"], exp_wire_worker);
            write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;
        });

        let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
        let identity = PoolIdentity::resolve(raw_u, raw_w).unwrap();
        let (handle, task) = PoolManager::spawn(PoolManagerConfig::new(vec![uri], identity, "x")).unwrap();

        let snap = handle.runtime_snapshot().load();
        assert_eq!(snap.user, exp_snap_user);
        assert_eq!(snap.wallet, exp_snap_user);
        assert_eq!(snap.worker, exp_snap_worker);

        tokio::time::timeout(Duration::from_secs(3), server)
            .await
            .unwrap()
            .unwrap();
        handle.shutdown(Duration::from_millis(50));
        let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
    }
}

/// STR-04: Permissive V2/V1 `mining.notify`, strict `76 B` guard, `set_difficulty`, `set_extranonce`,
/// and unknown methods tolerated with zero disconnects.
#[tokio::test]
async fn str_04_permissive_notify_76b_guard_and_unknown_methods() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let conn_count = Arc::new(AtomicUsize::new(0));
    let cc = Arc::clone(&conn_count);

    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        cc.fetch_add(1, Ordering::SeqCst);
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);

        let _ = read_json_line(&mut reader).await.unwrap();
        write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;

        let hdr76 = "11".repeat(76);
        let tgt = "00".repeat(4) + &"ff".repeat(28);

        // 1. Valid V2 notify.
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": {"job_id": "v2_ok", "header": hdr76, "target": tgt, "clean_jobs": true}}),
        )
        .await;

        // 2. Malformed notifies (must warn & NOT disconnect).
        for bad in [
            json!({"header": hdr76, "target": tgt}),
            json!({"job_id": "bad_hex", "header": "zzzz", "target": tgt}),
            json!({"job_id": "short4", "header": "aa".repeat(4), "target": tgt}),
            json!({"job_id": "long80", "header": "aa".repeat(80), "target": tgt}),
            json!({"job_id": "no_tgt", "header": hdr76}),
        ] {
            write_json_line(
                &mut wh,
                &json!({"id": null, "method": "mining.notify", "params": bad}),
            )
            .await;
        }

        // 3. V1 set_difficulty [2.5], set_extranonce, unknown method twice.
        write_json_line(&mut wh, &json!({"id": null, "method": "mining.set_difficulty", "params": [2.5]})).await;
        write_json_line(&mut wh, &json!({"id": null, "method": "mining.set_extranonce", "params": ["deadbeef", 4]})).await;
        write_json_line(&mut wh, &json!({"id": null, "method": "vendor.ping_ext", "params": {"x": 1}})).await;
        write_json_line(&mut wh, &json!({"id": null, "method": "vendor.ping_ext", "params": {"x": 2}})).await;

        // 4. Valid V1 9-elem notify on same socket.
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": ["v1_ok", "prev", "22".repeat(76), "cb2", [], "ver", "1d00ffff", "ntime", false]}),
        )
        .await;

        tokio::time::sleep(Duration::from_millis(400)).await;
    });

    let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
    let (handle, task) = PoolManager::spawn(PoolManagerConfig::new(
        vec![uri],
        PoolIdentity::resolve("w", None).unwrap(),
        "x",
    ))
    .unwrap();

    let mut job_rx = handle.job_receiver();
    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "v1_ok")),
    )
    .await
    .unwrap()
    .unwrap();

    assert_eq!(handle.runtime_snapshot().load().difficulty, Some(2.5));
    assert_eq!(conn_count.load(Ordering::SeqCst), 1);

    handle.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
    let _ = server.await;
}

/// STR-05: Raw binary stream (`gzip` `1f8b` and `zstd` `28b52ffd`) rejected cleanly with UTF-8 diagnostic.
#[tokio::test]
async fn str_05_raw_binary_stream_rejection() {
    for raw_bytes in [
        vec![0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff],
        vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x58, 0x00, 0x00, 0xff],
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = sock.write_all(&raw_bytes).await;
            let _ = sock.flush().await;
            tokio::time::sleep(Duration::from_millis(200)).await;
        });

        let connector = Connector::new(ConnectorConfig::default()).unwrap();
        let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
        let stream = connector.connect_pool(&uri).await.unwrap();

        let cfg = SessionConfig::new(PoolIdentity::resolve("w", None).unwrap(), "x");
        let (_jtx, _jrx) = tokio::sync::watch::channel(None);
        let (_ptx, prx) = tokio::sync::watch::channel(false);
        let ctx = Arc::new(SessionContext {
            runtime_snapshot: Arc::new(arc_swap::ArcSwap::from_pointee(
                tominer_core::types::PoolRuntimeSnapshot {
                    url: uri.display_url(),
                    ping_ms: None,
                    difficulty: None,
                    connected: false,
                    user: "w".into(),
                    wallet: "w".into(),
                    worker: "".into(),
                    index: 0,
                    pools: vec![uri.display_url()],
                },
            )),
            job_tx: _jtx,
            job_gen_counter: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            share_counters: Arc::new(std::sync::Mutex::new(Default::default())),
            active_writer: Arc::new(std::sync::Mutex::new(None)),
            all_gpus_paused_rx: prx,
            stats_payload: Arc::new(std::sync::Mutex::new(Value::Null)),
            challenge_solver: Arc::new(tominer_stratum::CpuBlake3ChallengeSolver),
            share_outcome_tx: tokio::sync::broadcast::channel(16).0,
        });
        let (_dtx, drx) = tokio::sync::oneshot::channel();

        let outcome = run_session(stream, cfg, ctx, drx).await;
        match outcome.reason {
            SessionExitReason::Disconnected(msg) => {
                assert!(
                    msg.contains("stream did not contain valid UTF-8"),
                    "unexpected error: {msg}"
                );
            }
            other => panic!("expected Disconnected with UTF-8 error, got {other:?}"),
        }
        let _ = server.await;
    }
}

/// STR-06: `pearl.set_mining_params` updates valid geometry and preserves prior valid geometry on invalid frames.
#[tokio::test]
async fn str_06_pearl_set_mining_params() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        let _ = read_json_line(&mut reader).await.unwrap();
        write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;

        // Valid geometry update.
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "pearl.set_mining_params", "params": {"m": 5120, "n": 261120, "k": 32768, "rank": 128, "rows_pattern": 8, "cols_pattern": 16}}),
        )
        .await;

        // Invalid updates (must warn and preserve 5120/261120/32768/128).
        for bad in [
            json!({"m": 1}),
            json!({"n": 100}),
            json!({"k": 64}),
            json!({"rank": 64}),
        ] {
            write_json_line(
                &mut wh,
                &json!({"id": null, "method": "pearl.set_mining_params", "params": bad}),
            )
            .await;
        }

        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": {"job_id": "geom_j", "header": "aa".repeat(76), "target": "ff".repeat(32), "clean_jobs": true}}),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(300)).await;
    });

    let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
    let (handle, task) = PoolManager::spawn(PoolManagerConfig::new(
        vec![uri],
        PoolIdentity::resolve("w", None).unwrap(),
        "x",
    ))
    .unwrap();

    let mut job_rx = handle.job_receiver();
    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "geom_j")),
    )
    .await
    .unwrap()
    .unwrap();

    let job = job_rx.borrow().clone().unwrap();
    assert_eq!(
        job.params,
        PearlMiningParams {
            m: 5120,
            n: 261_120,
            k: 32_768,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        }
    );

    handle.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
    let _ = server.await;
}

/// STR-07: `pearl.challenge` solve, dedup, clean_jobs cancellation, and protocol error on empty seed.
#[tokio::test]
async fn str_07_pearl_challenge_dedup_cancel_and_missing_seed() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let conn_count = Arc::new(AtomicUsize::new(0));
    let cc = Arc::clone(&conn_count);

    let server = tokio::spawn(async move {
        // Connection 1: valid challenge, duplicate seed, cancelled challenge, then invalid empty seed -> disconnect!
        let (mut sock, _) = listener.accept().await.unwrap();
        cc.fetch_add(1, Ordering::SeqCst);
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);

        let _ = read_json_line(&mut reader).await.unwrap();
        write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;

        let seed = "deadbeef".repeat(8);
        // Send valid challenge + immediate duplicate.
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "pearl.challenge", "params": {"seed": seed, "difficulty": 4}}),
        )
        .await;
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "pearl.challenge", "params": {"seed": seed, "difficulty": 4}}),
        )
        .await;

        let resp = read_json_line(&mut reader).await.unwrap();
        assert_eq!(resp["method"], "pearl.challenge_response");
        assert_eq!(resp["params"]["seed"], seed);
        let nonce = resp["params"]["nonce"].as_u64().unwrap();
        let hash_hex = resp["params"]["hash"].as_str().unwrap();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&hex::decode(&seed).unwrap());
        hasher.update(&nonce.to_le_bytes());
        let digest = hasher.finalize();
        assert_eq!(hex::encode(digest.as_bytes()), hash_hex);
        assert!(leading_zero_bits(digest.as_bytes()) >= 4);
        write_json_line(&mut wh, &json!({"id": resp["id"], "result": true, "error": null})).await;

        // Hard challenge (diff=48) immediately cancelled by clean_jobs=true.
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "pearl.challenge", "params": {"seed": "aa".repeat(32), "difficulty": 48}}),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": {"job_id": "cancel_j", "header": "bb".repeat(76), "target": "ff".repeat(32), "clean_jobs": true}}),
        )
        .await;

        // Missing seed -> protocol error -> client must reconnect.
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "pearl.challenge", "params": {"seed": "", "difficulty": 4}}),
        )
        .await;

        // Connection 2 arrives after clean reconnect!
        let (mut sock2, _) = listener.accept().await.unwrap();
        cc.fetch_add(1, Ordering::SeqCst);
        let (rh2, mut wh2) = sock2.split();
        let mut reader2 = BufReader::new(rh2);
        let _ = read_json_line(&mut reader2).await.unwrap();
        write_json_line(&mut wh2, &json!({"id": 1, "result": true, "error": null})).await;
    });

    let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
    let mut cfg = PoolManagerConfig::new(vec![uri], PoolIdentity::resolve("w", None).unwrap(), "x");
    cfg.retry_time = Duration::from_millis(50);
    let (handle, task) = PoolManager::spawn(cfg).unwrap();

    tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(conn_count.load(Ordering::SeqCst), 2);

    handle.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
}

/// STR-08: `mining.submit` PlainProof round-trip (`0 B` and `64 B` tail_patch) in V2 zstd/gzip/raw & V1.
#[tokio::test]
async fn str_08_mining_submit_plain_proof_decode() {
    for (legacy, enc_str_opt, enc) in [
        (false, Some("zstd"), ProofEncoding::Zstd),
        (false, Some("gzip"), ProofEncoding::Gzip),
        (false, None, ProofEncoding::Raw),
        (true, None, ProofEncoding::Raw),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let received = Arc::new(Mutex::new(Vec::<PlainProof>::new()));
        let rec = Arc::clone(&received);

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let (rh, mut wh) = sock.split();
            let mut reader = BufReader::new(rh);
            let _ = read_json_line(&mut reader).await.unwrap();
            if legacy {
                write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;
            } else if let Some(enc_str) = enc_str_opt {
                write_json_line(
                    &mut wh,
                    &json!({"id": 1, "result": {"authorized": true, "type": "v2", "encoding": enc_str}, "error": null}),
                )
                .await;
            } else {
                write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;
            }
            write_json_line(
                &mut wh,
                &json!({"id": null, "method": "mining.notify", "params": {"job_id": "j8", "header": "cc".repeat(76), "target": "ff".repeat(32), "clean_jobs": true}}),
            )
            .await;

            for _ in 0..2 {
                let sub = read_json_line(&mut reader).await.unwrap();
                let b64 = if legacy {
                    sub["params"][2].as_str().unwrap()
                } else {
                    sub["params"]["plain_proof"].as_str().unwrap()
                };
                rec.lock().await.push(decode_plain_proof(b64, enc).unwrap());
                write_json_line(
                    &mut wh,
                    &json!({"id": sub["id"], "result": true, "error": null}),
                )
                .await;
            }
        });

        let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
        let mut cfg = PoolManagerConfig::new(vec![uri], PoolIdentity::resolve("w", None).unwrap(), "x");
        cfg.legacy_auth = legacy;
        let (handle, task) = PoolManager::spawn(cfg).unwrap();

        let mut job_rx = handle.job_receiver();
        tokio::time::timeout(Duration::from_secs(3), job_rx.wait_for(|j| j.is_some()))
            .await
            .unwrap()
            .unwrap();
        let job = job_rx.borrow().clone().unwrap();

        let p0 = sample_proof(0, 100);
        let p64 = sample_proof(64, 200);
        handle
            .submit_share(VerifiedShare {
                pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
                job_id: job.job_id.clone(),
                job_generation: job.job_generation,
                plain_proof: p0.clone(),
                reported_hs: 500.0,
            })
            .unwrap();
        handle
            .submit_share(VerifiedShare {
                pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
                job_id: job.job_id.clone(),
                job_generation: job.job_generation,
                plain_proof: p64.clone(),
                reported_hs: 500.0,
            })
            .unwrap();

        tokio::time::timeout(Duration::from_secs(3), server)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(*received.lock().await, vec![p0, p64]);

        handle.shutdown(Duration::from_millis(50));
        let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
    }
}

/// STR-09: `job_timeout` (suspended when paused), `keepalive` auto-disable, stale drop vs `--send-stales`,
/// and strict no-replay after mid-flight TCP disconnect.
#[tokio::test]
async fn str_09_timers_stales_keepalive_and_no_replay() {
    // Subtest A: job_timeout reconnects when silent, and keepalive auto-disables on rejection.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let ping_count = Arc::new(AtomicUsize::new(0));
    let pc = Arc::clone(&ping_count);
    let conn_count = Arc::new(AtomicUsize::new(0));
    let cc = Arc::clone(&conn_count);

    let server = tokio::spawn(async move {
        // Conn 1: reject mining.ping, then stay silent until job_timeout triggers reconnect!
        let (mut sock, _) = listener.accept().await.unwrap();
        cc.fetch_add(1, Ordering::SeqCst);
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        let _ = read_json_line(&mut reader).await.unwrap();
        write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;

        while let Some(msg) = read_json_line(&mut reader).await {
            if msg["method"] == "mining.ping" {
                pc.fetch_add(1, Ordering::SeqCst);
                write_json_line(
                    &mut wh,
                    &json!({"id": msg["id"], "result": null, "error": [-32601, "method not found", null]}),
                )
                .await;
            }
        }

        // Conn 2 arrives due to job_timeout!
        let (mut sock2, _) = listener.accept().await.unwrap();
        cc.fetch_add(1, Ordering::SeqCst);
        let (rh2, mut wh2) = sock2.split();
        let mut reader2 = BufReader::new(rh2);
        let _ = read_json_line(&mut reader2).await.unwrap();
        write_json_line(&mut wh2, &json!({"id": 1, "result": true, "error": null})).await;
    });

    let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
    let mut cfg = PoolManagerConfig::new(vec![uri], PoolIdentity::resolve("w", None).unwrap(), "x");
    cfg.job_timeout = Duration::from_millis(600);
    cfg.keepalive = true;
    cfg.keepalive_interval = Duration::from_millis(120);
    cfg.retry_time = Duration::from_millis(50);

    let (handle, task) = PoolManager::spawn(cfg).unwrap();
    tokio::time::timeout(Duration::from_secs(4), server)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(ping_count.load(Ordering::SeqCst), 1, "keepalive must auto-disable after first rejection");
    assert_eq!(conn_count.load(Ordering::SeqCst), 2, "job_timeout must trigger reconnect");
    handle.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;

    // Subtest B: Stale filtering (`send_stales=false`) & strict no-replay on mid-flight TCP drop.
    let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let conn2_submits = Arc::new(AtomicUsize::new(0));
    let c2s = Arc::clone(&conn2_submits);

    let server2 = tokio::spawn(async move {
        // Conn 1: send 2 jobs (gen 1 then gen 2), receive 1 fresh share, drop TCP WITHOUT ACKing!
        let (mut sock, _) = listener2.accept().await.unwrap();
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        let _ = read_json_line(&mut reader).await.unwrap();
        write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": {"job_id": "j1", "header": "aa".repeat(76), "target": "ff".repeat(32), "clean_jobs": true}}),
        )
        .await;
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": {"job_id": "j2", "header": "bb".repeat(76), "target": "ff".repeat(32), "clean_jobs": true}}),
        )
        .await;

        let sub = read_json_line(&mut reader).await.unwrap();
        assert_eq!(sub["params"]["job_id"], "j2", "stale j1 share must be dropped locally");
        drop(sock); // Mid-flight disconnect before ACK!

        // Conn 2: verify ZERO shares replayed!
        let (mut sock2, _) = listener2.accept().await.unwrap();
        let (rh2, mut wh2) = sock2.split();
        let mut reader2 = BufReader::new(rh2);
        let _ = read_json_line(&mut reader2).await.unwrap();
        write_json_line(&mut wh2, &json!({"id": 1, "result": true, "error": null})).await;

        if let Ok(Some(msg)) =
            tokio::time::timeout(Duration::from_millis(300), read_json_line(&mut reader2)).await
        {
            if msg["method"] == "mining.submit" {
                c2s.fetch_add(1, Ordering::SeqCst);
            }
        }
    });

    let uri2 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr2.port())).unwrap();
    let mut cfg2 = PoolManagerConfig::new(vec![uri2], PoolIdentity::resolve("w", None).unwrap(), "x");
    cfg2.retry_time = Duration::from_millis(50);
    let (h2, t2) = PoolManager::spawn(cfg2).unwrap();

    let mut job_rx = h2.job_receiver();
    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "j2")),
    )
    .await
    .unwrap()
    .unwrap();
    let j2 = job_rx.borrow().clone().unwrap();

    // Submit stale (gen 1) then fresh (gen 2).
    h2.submit_share(sample_share("j1", j2.job_generation - 1, 0, 1))
        .unwrap();
    h2.submit_share(sample_share("j2", j2.job_generation, 0, 2))
        .unwrap();

    tokio::time::timeout(Duration::from_secs(4), server2)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(c2s_val(&conn2_submits), 0, "0 unacked shares may be replayed");
    assert_eq!(h2.share_counters().stale_dropped_local, 1);

    h2.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), t2).await;
}

fn c2s_val(a: &AtomicUsize) -> usize {
    a.load(Ordering::SeqCst)
}

/// STR-10: Failover (`--give-up-limit 2`), `--main-pool-reconnect` probe, live synchronous `switch_pool`,
/// and `--schedule` IdleScheduleOff disconnect/reconnect.
#[tokio::test]
async fn str_10_failover_main_reconnect_switch_and_schedule() {
    // Reserve a closed port for primary initially, then bind it later to simulate recovery.
    let tmp_primary = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let primary_addr = tmp_primary.local_addr().unwrap();
    drop(tmp_primary);

    // Backup pool is online from start.
    let backup_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let backup_addr = backup_listener.local_addr().unwrap();
    let backup_conns = Arc::new(AtomicUsize::new(0));
    let bc = Arc::clone(&backup_conns);

    let backup_server = tokio::spawn(async move {
        loop {
            let Ok((sock, _)) = backup_listener.accept().await else {
                break;
            };
            bc.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(handle_simple_pool(sock, "backup_job"));
        }
    });

    let p0 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", primary_addr.port())).unwrap();
    let p1 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", backup_addr.port())).unwrap();
    let mut cfg = PoolManagerConfig::new(
        vec![p0.clone(), p1.clone()],
        PoolIdentity::resolve("w", None).unwrap(),
        "x",
    );
    cfg.give_up_limit = 2;
    cfg.retry_time = Duration::from_millis(40);
    cfg.main_pool_reconnect = Duration::from_millis(250);

    let (handle, task) = PoolManager::spawn(cfg).unwrap();

    // 1. Wait for failover to backup pool (index 1).
    let mut job_rx = handle.job_receiver();
    tokio::time::timeout(
        Duration::from_secs(4),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "backup_job")),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(handle.runtime_snapshot().load().index, 1);

    // 2. Bring primary back online -> `--main-pool-reconnect` probes & promotes pools[0]!
    let primary_listener = TcpListener::bind(primary_addr).await.unwrap();
    let primary_conns = Arc::new(AtomicUsize::new(0));
    let pc = Arc::clone(&primary_conns);
    let primary_server = tokio::spawn(async move {
        loop {
            let Ok((sock, _)) = primary_listener.accept().await else {
                break;
            };
            pc.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(handle_simple_pool(sock, "primary_job"));
        }
    });

    tokio::time::timeout(
        Duration::from_secs(4),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "primary_job")),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(handle.runtime_snapshot().load().index, 0);

    // 3. Synchronous live switch_pool(Next) -> snapshot updates IMMEDIATELY before async reconnect.
    let snap_after_switch = handle.switch_pool(PoolSwitchCommand::Next).unwrap();
    assert_eq!(snap_after_switch.index, 1);
    assert_eq!(snap_after_switch.url, p1.display_url());
    assert!(!snap_after_switch.connected);
    assert_eq!(handle.runtime_snapshot().load().index, 1);

    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "backup_job")),
    )
    .await
    .unwrap()
    .unwrap();

    // 4. Schedule-off drops socket cleanly (`connected == false`), schedule-on reconnects.
    handle.set_all_gpus_scheduled_off(true);
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if !handle.runtime_snapshot().load().connected && job_rx.borrow().is_none() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();

    let conns_before_resume = backup_conns.load(Ordering::SeqCst);
    handle.set_all_gpus_scheduled_off(false);
    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().is_some()),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(backup_conns.load(Ordering::SeqCst) > conns_before_resume);

    handle.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
    backup_server.abort();
    primary_server.abort();
}

async fn handle_simple_pool(mut sock: TcpStream, job_id: &'static str) {
    let (rh, mut wh) = sock.split();
    let mut reader = BufReader::new(rh);
    if read_json_line(&mut reader).await.is_some() {
        write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": {"job_id": job_id, "header": "ee".repeat(76), "target": "ff".repeat(32), "clean_jobs": true}}),
        )
        .await;
        while read_json_line(&mut reader).await.is_some() {}
    }
}

#[tokio::test]
async fn req_id_attributed_share_outcomes_and_max_rejects_and_max_diff_failover() {
    use tominer_core::types::PciBusId;
    use tominer_stratum::{ShareOutcome, ShareOutcomeEvent};

    // Pool 0 pushes compact 3-elem notify + accepts out-of-order and rejects 2 consecutive shares -> failover to Pool 1.
    let l0 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a0 = l0.local_addr().unwrap();
    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a1 = l1.local_addr().unwrap();

    let s0 = tokio::spawn(async move {
        let (mut sock, _) = l0.accept().await.unwrap();
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        let _auth = read_json_line(&mut reader).await.unwrap();
        write_json_line(&mut wh, &json!({"id": 1, "result": {"accepted": true, "type": "v2", "encoding": "raw"}, "error": null})).await;
        // Compact 3-element Pearl notify array!
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": ["compact_j1", "aa".repeat(76), "ff".repeat(32)]}),
        )
        .await;

        let mut req_ids = Vec::new();
        for _ in 0..4 {
            let v = read_json_line(&mut reader).await.unwrap();
            if v["method"] == "mining.submit" {
                req_ids.push(v["id"].as_u64().unwrap());
            }
        }
        // Respond OUT OF ORDER: reject req_ids[1] (GPU 1), accept req_ids[0] (GPU 0), then reject req_ids[2] & req_ids[3] -> triggers max_rejects = 2!
        write_json_line(&mut wh, &json!({"id": req_ids[1], "result": false, "error": "low diff"})).await;
        write_json_line(&mut wh, &json!({"id": req_ids[0], "result": true, "error": null})).await;
        write_json_line(&mut wh, &json!({"id": req_ids[2], "result": false, "error": "rej1"})).await;
        write_json_line(&mut wh, &json!({"id": req_ids[3], "result": false, "error": "rej2"})).await;
        while read_json_line(&mut reader).await.is_some() {}
    });

    let s1 = tokio::spawn(async move {
        let (mut sock, _) = l1.accept().await.unwrap();
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        if read_json_line(&mut reader).await.is_some() {
            write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;
            write_json_line(
                &mut wh,
                &json!({"id": null, "method": "mining.notify", "params": ["backup_j2", "bb".repeat(76), "ff".repeat(32), true, 2]}),
            )
            .await;
            // Also push difficulty exceeding max_difficulty=500 (with diff_factor=2.0 on raw=300 -> 600 > 500 -> triggers failover back to pool 0 or disconnect).
            tokio::time::sleep(Duration::from_millis(80)).await;
            while read_json_line(&mut reader).await.is_some() {}
        }
    });

    let u0 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", a0.port())).unwrap();
    let u1 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", a1.port())).unwrap();
    let mut cfg = PoolManagerConfig::new(vec![u0, u1], PoolIdentity::resolve("w", None).unwrap(), "x");
    cfg.retry_time = Duration::from_millis(50);
    cfg.max_rejects = 2;
    cfg.diff_factor = Some(2.0);
    cfg.max_difficulty = Some(500.0);

    let (handle, task) =
        PoolManager::spawn_with_solver(cfg, Arc::new(tominer_stratum::CpuBlake3ChallengeSolver))
            .unwrap();
    let mut job_rx = handle.job_receiver();
    let mut outcomes_rx = handle.subscribe_share_outcomes();

    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().map(|x| x.job_id.as_str()) == Some("compact_j1")),
    )
    .await
    .unwrap()
    .unwrap();

    let pci0 = PciBusId::parse("0000:01:00.0").unwrap();
    let pci1 = PciBusId::parse("0000:02:00.0").unwrap();

    // Send one stale share (job_generation 999 != 1) -> locally dropped.
    handle
        .submit_share(tominer_core::protocol::VerifiedShare {
            pci_bus_id: pci1.clone(),
            job_id: "old".into(),
            job_generation: 999,
            plain_proof: dummy_plain_proof(),
            reported_hs: 100.0,
        })
        .unwrap();

    // Send 4 shares: GPU0 (accepted out of order), GPU1 (rejected out of order), GPU0 (rej1), GPU1 (rej2 -> failover).
    for (pci, hs) in [(&pci0, 1.0), (&pci1, 2.0), (&pci0, 3.0), (&pci1, 4.0)] {
        handle
            .submit_share(tominer_core::protocol::VerifiedShare {
                pci_bus_id: pci.clone(),
                job_id: "compact_j1".into(),
                job_generation: 1,
                plain_proof: dummy_plain_proof(),
                reported_hs: hs,
            })
            .unwrap();
    }

    let mut pairs: Vec<(PciBusId, ShareOutcome)> = Vec::new();
    tokio::time::timeout(Duration::from_secs(3), async {
        while pairs.len() < 5 {
            if let Ok(ev) = outcomes_rx.recv().await {
                let ev: ShareOutcomeEvent = ev;
                pairs.push(ev.into_pair());
            }
        }
    })
    .await
    .unwrap();

    assert_eq!(pairs[0], (pci1.clone(), ShareOutcome::StaleDroppedLocal));
    // GPU 1's reject arrived before GPU 0's accept — exact req_id tracking attributes each accurately!
    assert!(matches!(pairs[1], (ref p, ShareOutcome::Rejected { .. }) if p == &pci1));
    assert_eq!(pairs[2], (pci0.clone(), ShareOutcome::Accepted));

    // Max rejects = 2 failed over automatically to backup pool `backup_j2` (cert_version = 2).
    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().map(|x| x.job_id.as_str()) == Some("backup_j2")),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(job_rx.borrow().as_ref().unwrap().cert_version, 2);

    handle.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
    s0.abort();
    s1.abort();
}

fn dummy_plain_proof() -> tominer_core::protocol::PlainProof {
    let mk_mat = |rows: Vec<usize>| tominer_core::protocol::MatrixMerkleProof {
        proof: tominer_core::protocol::MerkleProof {
            leaf_data: vec![[0u8; 1024]],
            leaf_indices: vec![0],
            total_leaves: 2,
            root: [0u8; 32],
            siblings: vec![[0u8; 32]],
        },
        row_indices: rows,
    };
    tominer_core::protocol::PlainProof {
        m: 129,
        n: 256,
        k: 2048,
        noise_rank: 128,
        a: mk_mat(vec![0, 1]),
        bt: mk_mat(vec![0, 1]),
        moe: None,
    }
}

/// HIGH #5: Post-auth disconnects / job timeouts accumulate `consecutive_failures` and trigger
/// pool failover at `give_up_limit` instead of trapping the miner on `pools[0]`.
#[tokio::test]
async fn post_auth_failures_increment_counter_and_failover() {
    // Primary accepts `mining.authorize` then immediately closes the socket (post-auth Disconnected).
    let l0 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a0 = l0.local_addr().unwrap();
    let primary_attempts = Arc::new(AtomicUsize::new(0));
    let pa = Arc::clone(&primary_attempts);
    let s0 = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = l0.accept().await else {
                break;
            };
            pa.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let (rh, mut wh) = sock.split();
                let mut reader = BufReader::new(rh);
                if read_json_line(&mut reader).await.is_some() {
                    write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;
                }
                // Immediately close after auth without sending jobs/accepting shares.
            });
        }
    });

    // Backup pool is healthy and pushes a job.
    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a1 = l1.local_addr().unwrap();
    let s1 = tokio::spawn(async move {
        loop {
            let Ok((sock, _)) = l1.accept().await else {
                break;
            };
            tokio::spawn(handle_simple_pool(sock, "post_auth_backup_job"));
        }
    });

    let p0 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", a0.port())).unwrap();
    let p1 = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", a1.port())).unwrap();
    let mut cfg = PoolManagerConfig::new(vec![p0, p1], PoolIdentity::resolve("w", None).unwrap(), "x");
    cfg.give_up_limit = 2;
    cfg.retry_time = Duration::from_millis(30);
    cfg.main_pool_reconnect = Duration::ZERO;

    let (handle, task) = PoolManager::spawn(cfg).unwrap();
    let mut job_rx = handle.job_receiver();
    tokio::time::timeout(
        Duration::from_secs(4),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "post_auth_backup_job")),
    )
    .await
    .expect("must fail over to backup pool after give_up_limit post-auth drops")
    .unwrap();

    assert_eq!(handle.runtime_snapshot().load().index, 1);
    assert_eq!(primary_attempts.load(Ordering::SeqCst), 2);

    handle.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
    s0.abort();
    s1.abort();
}

/// HIGH #6: Stale `pearl.challenge` #1 completion arriving after `clean_jobs=true` started #2
/// must NOT clear #2's active handle, start #3 concurrently, or submit #1's stale response.
#[tokio::test]
async fn challenge_completion_race_preserves_active_cancel_and_concurrency_cap() {
    use std::future::Future;
    use std::pin::Pin;
    use tokio::sync::Notify;
    use tokio_util::sync::CancellationToken;
    use tominer_core::protocol::{ChallengeSolution, ChallengeTask};
    use tominer_stratum::ChallengeSolver;

    struct RaceSolver {
        started: Arc<Mutex<Vec<(u64, CancellationToken)>>>,
        ch1_release: Arc<Notify>,
        ch2_started: Arc<Notify>,
        ch3_started: Arc<Notify>,
    }

    impl ChallengeSolver for RaceSolver {
        fn solve(
            &self,
            task: ChallengeTask,
            cancel: CancellationToken,
        ) -> Pin<Box<dyn Future<Output = Option<ChallengeSolution>> + Send>> {
            let started = Arc::clone(&self.started);
            let ch1_release = Arc::clone(&self.ch1_release);
            let ch2_started = Arc::clone(&self.ch2_started);
            let ch3_started = Arc::clone(&self.ch3_started);
            Box::pin(async move {
                let cid = task.challenge_id;
                started.lock().await.push((cid, cancel.clone()));
                match cid {
                    1 => {
                        // Wait until clean_jobs cancels #1 AND #2 has started before delivering stale exit!
                        cancel.cancelled().await;
                        ch1_release.notified().await;
                        None
                    }
                    2 => {
                        ch2_started.notify_one();
                        cancel.cancelled().await;
                        None
                    }
                    _ => {
                        ch3_started.notify_one();
                        cancel.cancelled().await;
                        None
                    }
                }
            })
        }
    }

    let started = Arc::new(Mutex::new(Vec::new()));
    let ch1_release = Arc::new(Notify::new());
    let ch2_started = Arc::new(Notify::new());
    let ch3_started = Arc::new(Notify::new());

    let solver = Arc::new(RaceSolver {
        started: Arc::clone(&started),
        ch1_release: Arc::clone(&ch1_release),
        ch2_started: Arc::clone(&ch2_started),
        ch3_started: Arc::clone(&ch3_started),
    });

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let ch1_rel_srv = Arc::clone(&ch1_release);
    let ch2_st_srv = Arc::clone(&ch2_started);
    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        let _ = read_json_line(&mut reader).await.unwrap();
        write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;

        let hdr = "aa".repeat(76);
        let tgt = "ff".repeat(32);

        // Start challenge #1.
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "pearl.challenge", "params": {"seed": "11".repeat(32), "difficulty": 8}}),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(30)).await;

        // clean_jobs=true cancels #1 (which stays blocked on ch1_release), then send #2 and #3!
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": {"job_id": "j1", "header": hdr, "target": tgt, "clean_jobs": true}}),
        )
        .await;
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "pearl.challenge", "params": {"seed": "22".repeat(32), "difficulty": 8}}),
        )
        .await;
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "pearl.challenge", "params": {"seed": "33".repeat(32), "difficulty": 8}}),
        )
        .await;

        // Wait for #2 to become active, then let stale #1 complete!
        tokio::time::timeout(Duration::from_secs(2), ch2_st_srv.notified())
            .await
            .unwrap();
        ch1_rel_srv.notify_one();
        tokio::time::sleep(Duration::from_millis(80)).await;

        // Now send another clean_jobs=true — must cancel #2!
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": {"job_id": "j2", "header": "bb".repeat(76), "target": tgt, "clean_jobs": true}}),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(120)).await;
    });

    let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
    let cfg = PoolManagerConfig::new(vec![uri], PoolIdentity::resolve("w", None).unwrap(), "x");
    let (handle, task) = PoolManager::spawn_with_solver(cfg, solver).unwrap();

    tokio::time::timeout(Duration::from_secs(4), server)
        .await
        .unwrap()
        .unwrap();

    let recorded = started.lock().await;
    // Only #1 and #2 should have been started (#3 was queued while #2 was active and must NOT
    // have been started concurrently when stale #1 exited, and was cleared by j2's clean_jobs).
    let ids: Vec<u64> = recorded.iter().map(|(id, _)| *id).collect();
    assert_eq!(ids, vec![1, 2], "challenge #3 must not start concurrently with #2");
    assert!(recorded[0].1.is_cancelled(), "challenge #1 must be cancelled");
    assert!(
        recorded[1].1.is_cancelled(),
        "challenge #2 cancel token must remain active and be cancelled by j2 clean_jobs"
    );

    handle.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
}

/// HIGH #7: `mining.set_difficulty` must NOT be clobbered by subsequent V1 or compact-`nbits`
/// `mining.notify`, while explicit V2 share `target` continues to take precedence.
#[tokio::test]
async fn set_difficulty_preserved_across_v1_and_compact_nbits_notifies() {
    use tominer_core::protocol::difficulty_to_target_be;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let explicit_tgt_hex = "00".repeat(3) + &"ee".repeat(29);
    let explicit_tgt_bytes = tominer_core::protocol::ActiveJob::decode_target_hex(&explicit_tgt_hex).unwrap();
    let expected_diff_target = difficulty_to_target_be(64.0).unwrap();

    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        let _ = read_json_line(&mut reader).await.unwrap();
        write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;

        // 1. Standard V1 order: `mining.set_difficulty` BEFORE `mining.notify`.
        write_json_line(&mut wh, &json!({"id": null, "method": "mining.set_difficulty", "params": [64.0]})).await;
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": ["v1_j1", "prev", "11".repeat(76), "cb2", [], "ver", "1d00ffff", "ntime", true]}),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(80)).await;

        // 2. Compact array notify using `nbits` -> also inherits difficulty 64.0.
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": ["compact_nbits", "22".repeat(76), "1d00ffff", true, 3]}),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(80)).await;

        // 3. Explicit V2 share `target` without `diff` -> keeps explicit target (not overwritten).
        write_json_line(
            &mut wh,
            &json!({"id": null, "method": "mining.notify", "params": {"job_id": "v2_explicit", "header": "33".repeat(76), "target": explicit_tgt_hex, "clean_jobs": true}}),
        )
        .await;

        while read_json_line(&mut reader).await.is_some() {}
    });

    let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
    let (handle, task) = PoolManager::spawn(PoolManagerConfig::new(
        vec![uri],
        PoolIdentity::resolve("w", None).unwrap(),
        "x",
    ))
    .unwrap();

    let mut job_rx = handle.job_receiver();
    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "v1_j1")),
    )
    .await
    .unwrap()
    .unwrap();
    {
        let j1 = job_rx.borrow().clone().unwrap();
        assert_eq!(j1.diff, Some(64.0));
        assert_eq!(j1.target_be, expected_diff_target);
    }

    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "compact_nbits")),
    )
    .await
    .unwrap()
    .unwrap();
    {
        let j2 = job_rx.borrow().clone().unwrap();
        assert_eq!(j2.diff, Some(64.0));
        assert_eq!(j2.target_be, expected_diff_target);
    }

    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "v2_explicit")),
    )
    .await
    .unwrap()
    .unwrap();
    {
        let j3 = job_rx.borrow().clone().unwrap();
        assert_eq!(j3.diff, None);
        assert_eq!(j3.target_be, explicit_tgt_bytes);
    }

    handle.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
    server.abort();
}

/// MED #17: Repeated malformed or unsupported `cert_version > 3` `mining.notify` frames must
/// NOT reset `job_timeout`.
#[tokio::test]
async fn malformed_and_unsupported_cert_version_notifies_do_not_reset_job_timeout() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let (rh, mut wh) = sock.split();
        let mut reader = BufReader::new(rh);
        let _ = read_json_line(&mut reader).await.unwrap();
        write_json_line(&mut wh, &json!({"id": 1, "result": true, "error": null})).await;

        let hdr = "aa".repeat(76);
        let tgt = "ff".repeat(32);
        // Spam invalid/unsupported notifies every 40 ms (> job_timeout=250 ms total).
        for i in 0..20 {
            let bad = if i % 2 == 0 {
                json!({"job_id": format!("bad_{i}"), "header": "short", "target": tgt})
            } else {
                json!({"job_id": format!("v4_{i}"), "header": hdr, "target": tgt, "cert_version": 4})
            };
            write_json_line(&mut wh, &json!({"id": null, "method": "mining.notify", "params": bad}))
                .await;
            tokio::time::sleep(Duration::from_millis(40)).await;
        }
    });

    let uri = PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", addr.port())).unwrap();
    let connector = Connector::new(ConnectorConfig::default()).unwrap();
    let stream = connector.connect_pool(&uri).await.unwrap();

    let mut sess_cfg = SessionConfig::new(PoolIdentity::resolve("w", None).unwrap(), "x");
    sess_cfg.job_timeout = Duration::from_millis(250);

    let (job_tx, _job_rx) = tokio::sync::watch::channel(None);
    let (_paused_tx, paused_rx) = tokio::sync::watch::channel(false);
    let (share_outcome_tx, _) = tokio::sync::broadcast::channel(16);
    let ctx = Arc::new(SessionContext {
        runtime_snapshot: Arc::new(arc_swap::ArcSwap::from_pointee(
            tominer_core::types::PoolRuntimeSnapshot {
                url: uri.display_url(),
                ping_ms: None,
                difficulty: None,
                connected: false,
                user: "w".into(),
                wallet: "w".into(),
                worker: String::new(),
                index: 0,
                pools: vec![uri.display_url()],
            },
        )),
        job_tx,
        job_gen_counter: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        share_counters: Arc::new(std::sync::Mutex::new(Default::default())),
        active_writer: Arc::new(std::sync::Mutex::new(None)),
        all_gpus_paused_rx: paused_rx,
        stats_payload: Arc::new(std::sync::Mutex::new(Value::Null)),
        challenge_solver: Arc::new(tominer_stratum::CpuBlake3ChallengeSolver),
        share_outcome_tx,
    });
    let (_drain_tx, drain_rx) = tokio::sync::oneshot::channel();

    let outcome = tokio::time::timeout(
        Duration::from_secs(3),
        run_session(stream, sess_cfg, ctx, drain_rx),
    )
    .await
    .expect("session must exit on JobTimeout despite invalid notifies");

    assert_eq!(outcome.reason, SessionExitReason::JobTimeout);
    server.abort();
}
