//! Clean-room PearlHash / NoisyGEMM (`rank=128`) CPU reference verifier (`pow_ref`),
//! GPU Merkle commitment orchestrator, 3-tier startup self-test, proof-worker,
//! multi-GPU scheduler, challenge solver, and hashrate meter.

pub mod challenge;
pub mod jobprep;
pub mod meter;
pub mod params;
pub mod pow_ref;
pub mod proof;
pub mod scheduler;
pub mod selftest;

pub use challenge::{
    leading_zero_bits, verify_challenge_solution_cpu, ChallengeAdmission, ChallengeError,
    ChallengeGuard, GpuChallengeRunner,
};
pub use jobprep::{prepare_gpu_job, JobprepError, PreparedGpuJob};
pub use meter::{GpuHashrateMeter, GpuMeterSnapshot, MeterOverflowError};
pub use params::{
    a_leaf_count, b_leaf_count, tiles_per_nonce, to_hal_geometry, u_b_leaf_count, v_b_leaf_count,
    validate_params, QualifiedProfile, MERKLE_CHUNK_BYTES, PEARL_MAX_K, PEARL_RANK,
    ZERO_SEED_CHUNKS, ZERO_SEED_REGION_BYTES,
};
pub use pow_ref::{
    build_a_matrix_and_merkle, build_merkle_tree, build_plain_proof_from_ref,
    build_reference_matrices, compute_header_hash, compute_nonce_seed, compute_ticket_digest,
    compute_tile_c, compute_tile_digest, compute_zero_cv_cache, derive_job_key,
    evaluate_tile_on_demand, expand_b_t_and_merkle, generate_a_leaf, generate_uv_factors,
    meets_target_be, open_merkle_proof, pearl_noise32, quantize_int7, verify_candidate,
    verify_merkle_proof, JobReferenceMatrices, VerificationContext, VerifyError, ZeroCvCache,
    KEY_PEARL_JOB_DOMAIN, KEY_PEARL_TICKET_DOMAIN,
};
pub use proof::frame::{validate_frame_and_coords, FrameError, FrozenNonceFrame};
pub use proof::prefix::ZeroPrefixTree;
pub use proof::tail_patch::{
    decode_plain_proof_wire, encode_plain_proof_wire, validate_tail_patch_bytes, TailPatchError,
    TAIL_PATCH_BYTES,
};
pub use proof::{
    CandidateHit, CandidateSender, ProofWorker, ProofWorkerConfig, ProofWorkerEvent,
    DEFAULT_MAX_COMPUTE_ERRORS, DEFAULT_PROOF_QUEUE_PER_GPU,
};
pub use scheduler::{
    is_gpu_paused, ramp_up_delay_for_gpu, AbortFanout, JobDispatcher, NoncePartition, StalePolicy,
    ENV_NONCE_SEED,
};
pub use selftest::{
    launch_gemm_slice_and_collect_hits, run_startup_selftest, FleetHealthTracker, SelfTestError,
    SelfTestFaultInjection, SelfTestReport, SliceExecutor, SELFTEST_HEADER_76B,
    SELFTEST_HIT_RING_CAP,
};
