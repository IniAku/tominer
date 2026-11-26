//! PearlHash (`PRL`) mathematical reference, GPU Merkle/noise jobprep, startup self-test,
//! `ProofWorker`, `AbortFanout`, nonce partitioning, hashrate metering, and `pearl.challenge` solver.

pub mod challenge;
pub mod jobprep;
pub mod meter;
pub mod params;
pub mod pow_ref;
pub mod proof;
pub mod scheduler;
pub mod selftest;

pub use challenge::{
    leading_zero_bits, verify_challenge_solution_cpu, ChallengeError, GpuChallengeRunner,
};
pub use jobprep::{
    digest_to_le_words, le_words_to_digest, prepare_gpu_job, prepare_gpu_job_with_options,
    prepare_gpu_job_with_version, validate_compact128_geometry, Compact128BufferLayout,
    JobPrepError, JobPrepOptions, PreparedGpuJob, COMPACT128_CTA_SMEM_BYTES,
    COMPACT128_SM75_CTA_SMEM_BYTES,
};
pub use meter::{GpuHashrateMeter, GpuMeterSnapshot, IterProfileStats, MeterOverflowError};
pub use params::{
    a_leaf_count, b_leaf_count, effective_vram_budget_bytes, estimate_vram_bytes,
    nonce_leaf_index, select_auto_geometry, tiles_per_nonce, to_hal_geometry, u_b_leaf_count,
    v_b_leaf_count, validate_params, AutoGeometrySelection, QualifiedProfile, MERKLE_CHUNK_BYTES,
    PEARL_MAX_K, PEARL_RANK, VRAM_GUARD_HEADROOM_BYTES, ZERO_SEED_CHUNKS, ZERO_SEED_REGION_BYTES,
};
pub use pow_ref::{
    bind_root_a, bind_root_b, blake3_keyed_chunk_cv, blake3_keyed_parent_cv,
    blake3_keyed_zero_chunk_cv, build_dense_zero_plain_proof,
    build_dense_zero_plain_proof_with_config, bytes_to_words_le, compute_commitment_hash,
    compute_header_hash, compute_jackpot, compute_jackpot_hash, compute_noise_for_indices,
    compute_zero_cv_cache, compute_zero_subtree_node, derive_job_key, encode_nonce_leaf,
    extract_bytes_from_proof, extract_rows_from_proof, fold_merkle_tree,
    generate_permutation_matrix, generate_uniform_random_matrix, get_random_hash, meets_bound_le,
    merkle_proof_compute_root, mul_hi_u32, penalized_target_bound_le, target_be_to_words_le,
    uncached_zero_seed_root, verify_merkle_proof, verify_plain_proof, words_le_to_target_be,
    words_to_bytes_le, MiningConfiguration, NonceSpineCache, PeriodicPattern, VerifyError,
    ZeroCvCache, ZeroMatrixMerkleTree, JACKPOT_WORDS, LROT_PER_TILE, PEARL_BASE_RANK,
    SEED_LABEL_A, SEED_LABEL_B, SEED_SALT_A, SEED_SALT_B,
};
pub use proof::{
    decode_plain_proof_wire, encode_plain_proof_wire, verify_candidate, CandidateHit,
    FrozenNonceFrame, ProofSubmitError, ProofWorker, ProofWorkerConfig, ProofWorkerEvent,
    DEFAULT_CANDIDATE_QUEUE_CAP, MAX_COMPRESSED_PROOF_BYTES,
};
pub use scheduler::{
    is_gpu_paused, ramp_up_delay_for_gpu, AbortFanout, JobDispatcher, NoncePartition, StalePolicy,
    DEFAULT_STALE_GRACE_WINDOW, ENV_NONCE_SEED, MAX_NONCE_SLOTS,
};
pub use selftest::{
    craft_dual_hit_target, launch_gemm_slice_and_collect_hits, run_startup_selftest,
    SelfTestError, SelfTestFaultInjection, SelfTestReport, SliceExecutor, CANCEL_PROBE_MAX_MS,
    DEFAULT_HIT_RING_CAP,
};
