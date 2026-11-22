//! Offline deterministic KATs for `tominer-pearl` under Pearl mainnet `cert_version: 3`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use tominer_core::pause_mask::PauseMask;
use tominer_core::protocol::{ActiveJob, ProofEncoding, SeedDerivation};
use tominer_core::types::{PauseReason, PciBusId};
use tominer_hal::HitRecord;
use tominer_pearl::pow_ref::{
    compute_commitment_hash, compute_header_hash, compute_jackpot, compute_jackpot_hash,
    compute_noise_for_indices, compute_zero_cv_cache, derive_job_key, uncached_zero_seed_root,
    ZeroMatrixMerkleTree,
};
use tominer_pearl::{
    a_leaf_count, b_leaf_count, build_dense_zero_plain_proof, decode_plain_proof_wire,
    encode_plain_proof_wire, is_gpu_paused, nonce_leaf_index, verify_candidate, CandidateHit,
    FrozenNonceFrame, MiningConfiguration, NoncePartition, ProofWorker, ProofWorkerConfig,
    ProofWorkerEvent, QualifiedProfile, StalePolicy, MERKLE_CHUNK_BYTES, ZERO_SEED_REGION_BYTES,
};

#[test]
fn kat_zero_seed_8192b_cv_matches_blake3_keyed() {
    let params = QualifiedProfile::SelfTestCompact.params();
    let cfg = MiningConfiguration::from_params(&params).unwrap();
    let k_job = derive_job_key(&[0x5Au8; 76], &cfg);
    let cache = compute_zero_cv_cache(&k_job);
    assert_eq!(cache.subtree_root, uncached_zero_seed_root(&k_job));
    assert_eq!(ZERO_SEED_REGION_BYTES, 8 * MERKLE_CHUNK_BYTES);
}

#[test]
fn kat_proof_worker_verifies_candidate_drops_stale_and_catches_tamper() {
    let mut header = [0u8; 76];
    header[..4].copy_from_slice(&0x2000_0000u32.to_le_bytes());
    let params = QualifiedProfile::SelfTestCompact.params();
    let cfg = MiningConfiguration::from_params(&params).unwrap();
    let job_key = derive_job_key(&header, &cfg);

    let a_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, a_leaf_count(&params) as usize);
    let b_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, b_leaf_count(&params) as usize);
    let nonce_leaf = nonce_leaf_index(&params) as usize;

    let mut easy_target = [0u8; 32];
    easy_target[2] = 0x1f;
    easy_target[3] = 0xff;

    let job = ActiveJob {
        job_generation: 1,
        job_id: "kat-v3-1".into(),
        header_76b: header,
        target_be: easy_target,
        clean_jobs: true,
        cert_version: 3,
        height: Some(147_024),
        diff: Some(1.0),
        params,
    };

    let nonce = NoncePartition::new(1, 0, 0xAB).next_range(1);
    let (tile_row, tile_col) = (16u32, 32u32);
    let proof =
        build_dense_zero_plain_proof(&params, &a_tree, &b_tree, nonce_leaf, nonce, tile_row, tile_col)
            .expect("build dense zero proof");

    let commitment = compute_commitment_hash(
        &job_key,
        &proof.a.proof.root,
        &proof.bt.proof.root,
        params.m,
        params.n,
        SeedDerivation::Salted,
    );
    let a_rows: Vec<usize> = (tile_row as usize..(tile_row + 16) as usize).collect();
    let b_cols: Vec<usize> = (tile_col as usize..(tile_col + 16) as usize).collect();
    let (na, nbt) = compute_noise_for_indices(
        params.k as usize,
        params.rank as usize,
        commitment,
        &a_rows,
        &b_cols,
    );
    let zeros = vec![vec![0i8; params.k as usize]; 16];
    let jp = compute_jackpot(16, 16, params.k as usize, 128, &zeros, &zeros, &na, &nbt);
    let digest = compute_jackpot_hash(&jp, &commitment.1);
    let mut sample_words = [0i32; 8];
    for i in 0..8 {
        sample_words[i] = jp[i] as i32;
    }

    // Wire round-trip check
    for enc in [ProofEncoding::Raw, ProofEncoding::Zstd, ProofEncoding::Gzip] {
        let encoded = encode_plain_proof_wire(&proof, enc).unwrap();
        let decoded = decode_plain_proof_wire(&encoded, enc).unwrap();
        assert_eq!(decoded, proof);
        verify_candidate(&job, &decoded, Some(&sample_words)).unwrap();
    }

    let frame = Arc::new(FrozenNonceFrame {
        job_generation: job.job_generation,
        job_id: job.job_id.clone(),
        header_hash: compute_header_hash(&job.header_76b),
        params,
        root_a: proof.a.proof.root,
        root_b: proof.bt.proof.root,
    });
    let current_gen = Arc::new(AtomicU64::new(1));
    let (ev_tx, ev_rx) = mpsc::channel();
    let worker = ProofWorker::spawn(
        ProofWorkerConfig {
            queue_capacity: 16,
            stale_policy: StalePolicy::default(),
        },
        Arc::clone(&current_gen),
        move |ev| {
            let _ = ev_tx.send(ev);
        },
    )
    .expect("spawn ProofWorker");

    let pci = PciBusId::parse("0000:09:00.0").unwrap();
    worker
        .try_submit_candidate(CandidateHit {
            gpu_index: 0,
            pci_bus_id: pci.clone(),
            job: Arc::new(job.clone()),
            frame: Arc::clone(&frame),
            hit_record: HitRecord {
                nonce,
                tile_row,
                tile_col,
                ticket_digest: digest,
                sample_words,
                job_gen: 1,
                _pad: 0,
            },
            plain_proof: proof.clone(),
            reported_hs: 1.5e13,
        })
        .unwrap();

    match ev_rx.recv_timeout(Duration::from_secs(2)).unwrap() {
        ProofWorkerEvent::Verified(share) => {
            assert_eq!(share.job_id, "kat-v3-1");
            assert_eq!(share.plain_proof, proof);
        }
        other => panic!("expected Verified, got {other:?}"),
    }

    // Tampered sample word must trigger PowRefMismatch
    let mut bad_samples = sample_words;
    bad_samples[2] ^= 0x10;
    worker
        .try_submit_candidate(CandidateHit {
            gpu_index: 0,
            pci_bus_id: pci.clone(),
            job: Arc::new(job.clone()),
            frame: Arc::clone(&frame),
            hit_record: HitRecord {
                nonce,
                tile_row,
                tile_col,
                ticket_digest: digest,
                sample_words: bad_samples,
                job_gen: 1,
                _pad: 0,
            },
            plain_proof: proof.clone(),
            reported_hs: 1.0,
        })
        .unwrap();
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        ProofWorkerEvent::PowRefMismatch { .. }
    ));

    // Stale job generation must drop immediately
    current_gen.store(2, Ordering::Release);
    worker
        .try_submit_candidate(CandidateHit {
            gpu_index: 0,
            pci_bus_id: pci,
            job: Arc::new(job),
            frame,
            hit_record: HitRecord {
                nonce,
                tile_row,
                tile_col,
                ticket_digest: digest,
                sample_words,
                job_gen: 1,
                _pad: 0,
            },
            plain_proof: proof,
            reported_hs: 1.0,
        })
        .unwrap();
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        ProofWorkerEvent::StaleDropped { .. }
    ));

    worker.shutdown();
}

#[test]
fn kat_pause_mask_coordination() {
    let mask = PauseMask::default();
    assert!(!is_gpu_paused(&mask));
    mask.set(PauseReason::Thermal);
    assert!(is_gpu_paused(&mask));
    mask.clear(PauseReason::Thermal);
    assert!(!is_gpu_paused(&mask));
}
