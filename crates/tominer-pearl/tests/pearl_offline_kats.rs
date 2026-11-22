//! Offline KATs, proof round-trips, false-hit mutation, scheduler, meter, and retirement tests.

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tominer_core::exit_codes::EXIT_ALL_GPUS_RETIRED;
use tominer_core::pause_mask::PauseMask;
use tominer_core::protocol::{
    ActiveJob, ChallengeTask, PearlMiningParams, ProofEncoding,
};
use tominer_core::types::{GpuLifecycleState, PauseReason, PciBusId};
use tominer_hal::HitRecord;
use tominer_pearl::{
    build_plain_proof_from_ref, build_reference_matrices, compute_header_hash, compute_nonce_seed,
    compute_tile_c, compute_zero_cv_cache, decode_plain_proof_wire, derive_job_key,
    encode_plain_proof_wire, evaluate_tile_on_demand, pow_ref::uncached_zero_seed_root,
    verify_candidate, CandidateHit, ChallengeAdmission, ChallengeError, ChallengeGuard,
    FleetHealthTracker, FrozenNonceFrame, GpuHashrateMeter, NoncePartition, ProofWorker,
    ProofWorkerConfig, ProofWorkerEvent, QualifiedProfile, StalePolicy, TailPatchError,
    VerificationContext, VerifyError, ZeroPrefixTree,
};

fn kat_header() -> [u8; 76] {
    let mut h = [0u8; 76];
    for (i, b) in h.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(29).wrapping_add(3);
    }
    h
}

#[test]
fn kat_blake3_zero_seed_cache_matches_uncached_reference() {
    let k_job = derive_job_key(&kat_header());
    let tree = ZeroPrefixTree::build(&k_job);
    let cache = compute_zero_cv_cache(&k_job);
    assert_eq!(tree.cache(), &cache);
    assert_eq!(tree.subtree_root(), &uncached_zero_seed_root(&k_job));
    assert_eq!(ZeroPrefixTree::region_bytes(), 8_192);
}

#[test]
fn kat_noisygemm_rank128_across_all_qualified_geometries() {
    let header = kat_header();
    let k_job = derive_job_key(&header);

    for profile in [
        QualifiedProfile::DefaultArch,
        QualifiedProfile::Gen16x12,
        QualifiedProfile::Main8192,
        QualifiedProfile::Main4096,
        QualifiedProfile::Pad4,
        QualifiedProfile::SelfTestCompact,
    ] {
        let p = profile.params();
        assert_eq!(p.rank, 128);
        assert_eq!(p.m % 128, 0);
        assert_eq!(p.n % 256, 0);
        assert_eq!(p.k % 128, 0);

        let tile1 = evaluate_tile_on_demand(&k_job, &p, 0xDEAD_BEEF, 0, 0).unwrap();
        let tile2 = evaluate_tile_on_demand(&k_job, &p, 0xDEAD_BEEF, 0, 0).unwrap();
        assert_eq!(tile1, tile2, "deterministic replay for {profile:?}");
        assert_eq!(tile1.len(), (p.rows_pattern * p.cols_pattern) as usize);
    }
}

#[test]
fn kat_plain_proof_bincode_zstd_gzip_base64_and_tail_patch_guards() {
    let header = kat_header();
    let params = QualifiedProfile::SelfTestCompact.params();
    let mats = build_reference_matrices(&header, params).unwrap();
    let job = ActiveJob {
        job_generation: 7,
        job_id: "kat-wire".into(),
        header_76b: header,
        target_be: [0xff; 32],
        clean_jobs: true,
        params,
    };

    for raw_tail in [Vec::new(), vec![0xCCu8; 64]] {
        let (proof, _) =
            build_plain_proof_from_ref(&job, &mats, 999, 16, 48, raw_tail).unwrap();
        for enc in [ProofEncoding::Zstd, ProofEncoding::Gzip] {
            let b64 = encode_plain_proof_wire(&proof, enc).expect("encode");
            let decoded = decode_plain_proof_wire(&b64, enc).expect("decode");
            assert_eq!(decoded, proof);
            verify_candidate(&job, &decoded, &VerificationContext::Materialized(&mats), None)
                .expect("decoded proof passes pow_ref");
        }
    }

    // Invalid tail_patch lengths (1..63 and >64) strictly rejected
    let (mut bad_proof, _) =
        build_plain_proof_from_ref(&job, &mats, 999, 16, 48, Vec::new()).unwrap();
    for bad_len in [1usize, 17, 63, 65, 128] {
        bad_proof.raw_tail = vec![0xAA; bad_len];
        assert!(matches!(
            encode_plain_proof_wire(&bad_proof, ProofEncoding::Zstd),
            Err(TailPatchError::InvalidTailLength { len }) if len == bad_len
        ));
    }
}

#[test]
fn kat_single_bit_false_hit_mutation_and_proof_worker_escalation() {
    let header = kat_header();
    let params = QualifiedProfile::SelfTestCompact.params();
    let mats = build_reference_matrices(&header, params).unwrap();
    let job = Arc::new(ActiveJob {
        job_generation: 10,
        job_id: "kat-escalate".into(),
        header_76b: header,
        target_be: [0xff; 32],
        clean_jobs: true,
        params,
    });

    let (proof, c_tile) =
        build_plain_proof_from_ref(&job, &mats, 42, 32, 80, Vec::new()).unwrap();
    let mut sample_words = [0i32; 8];
    sample_words.copy_from_slice(&c_tile[..8]);

    // Exact row/col/word check on word 3 -> row=32, col=83
    let mut mutated = sample_words;
    mutated[3] ^= 1 << 7;
    let err = verify_candidate(
        &job,
        &proof,
        &VerificationContext::Materialized(&mats),
        Some(&mutated),
    )
    .unwrap_err();
    assert_eq!(
        err,
        VerifyError::TranscriptMismatch {
            row: 32,
            col: 83,
            word_idx: 3,
            gpu_word: mutated[3],
            cpu_word: sample_words[3],
        }
    );

    // ProofWorker escalates to FaultEscalation (exit 72) after 3 consecutive false hits
    let events: Arc<Mutex<Vec<ProofWorkerEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let ev_sink = Arc::clone(&events);
    let current_gen = Arc::new(AtomicU64::new(10));
    let worker = ProofWorker::spawn(
        ProofWorkerConfig {
            gpu_count: 1,
            max_compute_errors: 3,
            send_stales: false,
            rayon_threads: Some(2),
            ..ProofWorkerConfig::default()
        },
        current_gen,
        move |ev| {
            ev_sink.lock().unwrap().push(ev);
        },
    )
    .expect("spawn proof worker");

    let frame = Arc::new(FrozenNonceFrame {
        job_generation: 10,
        job_id: job.job_id.clone(),
        header_hash: compute_header_hash(&header),
        params,
        root_a: mats.root_a,
        root_b: mats.root_b,
    });
    let zero_cache = Arc::new(mats.zero_cv_cache.clone());
    let pci = PciBusId::parse("0000:09:00.0").unwrap();

    for _ in 0..3 {
        worker
            .try_submit_candidate(CandidateHit {
                gpu_index: 0,
                pci_bus_id: pci.clone(),
                job: Arc::clone(&job),
                frame: Arc::clone(&frame),
                zero_cv_cache: Arc::clone(&zero_cache),
                hit_record: HitRecord {
                    nonce: 42,
                    tile_row: 32,
                    tile_col: 80,
                    ticket_digest: proof.ticket_digest,
                    sample_words: mutated,
                    job_gen: 10,
                    _pad: 0,
                },
                matrix_proof: proof.matrix_proof.clone(),
                raw_tail: Vec::new(),
                reported_hs: 100.0,
            })
            .expect("enqueue");
    }
    worker.shutdown();

    let recorded = events.lock().unwrap();
    let compute_errs = recorded
        .iter()
        .filter(|e| matches!(e, ProofWorkerEvent::ComputeError { .. }))
        .count();
    let escalations = recorded
        .iter()
        .filter(|e| matches!(e, ProofWorkerEvent::FaultEscalation { consecutive: 3, .. }))
        .count();
    assert_eq!(compute_errs, 3);
    assert_eq!(escalations, 1);
}

#[test]
fn disjoint_nonce_partitions_and_stale_policy_and_pause_mask() {
    let salt = 0x5Au8;
    let mut seen = std::collections::HashSet::new();
    for slot in 0..64u8 {
        let mut p = NoncePartition::new(slot, 2, salt);
        let n0 = p.next_range(1024);
        let n1 = p.next_range(1024);
        assert_eq!(NoncePartition::decode(n0), (slot, 2, salt, 0));
        assert_eq!(NoncePartition::decode(n1), (slot, 2, salt, 1024));
        assert!(seen.insert(n0));
        assert!(seen.insert(n1));
    }

    let drop_policy = StalePolicy::default();
    assert!(drop_policy.should_drop(4, 5, Some(Instant::now())));
    assert!(!drop_policy.should_drop(5, 5, Some(Instant::now())));

    let send_policy = StalePolicy {
        send_stales: true,
        grace_window: Duration::from_secs(5),
    };
    assert!(!send_policy.should_drop(4, 5, Some(Instant::now())));
    assert!(send_policy.should_drop(3, 5, Some(Instant::now())));

    let mask = PauseMask::new(0);
    mask.set(PauseReason::Thermal);
    assert!(tominer_pearl::is_gpu_paused(&mask));
    mask.clear(PauseReason::Api);
    assert!(tominer_pearl::is_gpu_paused(&mask));
}

#[test]
fn fleet_retirement_retires_single_gpu_and_signals_exit_70_on_last_gpu() {
    let mut fleet = FleetHealthTracker::new(vec![
        "0000:01:00.0".to_string(),
        "0000:09:00.0".to_string(),
    ]);
    fleet.mark_active(0);
    fleet.mark_active(1);
    assert_eq!(fleet.healthy_count(), 2);

    // Retiring GPU 0 leaves GPU 1 active -> no exit 70
    assert_eq!(fleet.retire_gpu(0, "injected self-test failure"), None);
    assert_eq!(fleet.state_of(0), Some(GpuLifecycleState::Retired));
    assert_eq!(fleet.state_of(1), Some(GpuLifecycleState::Mining));
    assert_eq!(fleet.healthy_count(), 1);

    // Retiring last GPU triggers terminal exit 70
    assert_eq!(
        fleet.retire_gpu(1, "injected second failure"),
        Some(EXIT_ALL_GPUS_RETIRED)
    );
    assert_eq!(fleet.healthy_count(), 0);
}

#[test]
fn ewma_meter_pause_awareness_and_challenge_guard_limits() {
    let mut meter = GpuHashrateMeter::new();
    for _ in 0..10 {
        meter
            .record_slice(1_000, 100, Duration::from_millis(100))
            .unwrap();
    }
    let s1 = meter.snapshot();
    assert_eq!(s1.total_hashes, 1_000_000);
    assert!((s1.hashrate_instant_hs - 1_000_000.0).abs() < 10_000.0);
    assert!((s1.hashrate_1m_hs - 1_000_000.0).abs() < 10_000.0);

    // Pausing drops instant to 0 while freezing 1m EWMA
    meter.set_paused(true);
    let s_paused = meter.snapshot();
    assert_eq!(s_paused.hashrate_instant_hs, 0.0);
    assert!((s_paused.hashrate_1m_hs - 1_000_000.0).abs() < 10_000.0);

    // ChallengeGuard dedup & queue cap (4)
    let guard = ChallengeGuard::new();
    for i in 0..4u64 {
        let task = ChallengeTask::new(i, &format!("{:016x}", i + 1), 8).unwrap();
        assert_eq!(guard.admit(1, &task).unwrap(), ChallengeAdmission::Solve);
    }
    // Duplicate in-flight suppressed
    let dup = ChallengeTask::new(99, &format!("{:016x}", 1u64), 8).unwrap();
    assert_eq!(
        guard.admit(1, &dup).unwrap(),
        ChallengeAdmission::DuplicateInFlight
    );
    // 5th distinct queued challenge rejected with QueueFull
    let fifth = ChallengeTask::new(5, &format!("{:016x}", 5u64), 8).unwrap();
    assert!(matches!(
        guard.admit(1, &fifth),
        Err(ChallengeError::QueueFull)
    ));

    // Also exercise compute_tile_c directly on compact geometry
    let p = PearlMiningParams {
        m: 128,
        n: 256,
        k: 128,
        rank: 128,
        rows_pattern: 8,
        cols_pattern: 16,
    };
    let mats = build_reference_matrices(&kat_header(), p).unwrap();
    let s_nu = compute_nonce_seed(&mats.k_job, 7, &p);
    let tile = compute_tile_c(&mats.a_mat, &mats.b_t_mat, p.k, &s_nu, 0, 0, 8, 16);
    assert_eq!(tile.len(), 128);
}
