//! Per-connection Pearl Stratum `v2` / legacy V1 session FSM, timers, and `pearl.challenge` orchestration.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use serde_json::Value;
use tokio::io::{AsyncWriteExt, ReadHalf};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio::time::{interval, timeout, MissedTickBehavior};
use tokio_util::sync::CancellationToken;
use tominer_core::protocol::{
    difficulty_to_target_be, ActiveJob, ChallengeSolution, ChallengeTask, PearlMiningParams,
    PoolIdentity, MAX_SUPPORTED_CERT_VERSION,
};
use tominer_core::share_lifecycle::ShareCounters;
use tominer_core::types::PoolRuntimeSnapshot;
use tracing::{debug, error, info, warn};

use crate::codec::{
    encode_authorize_v1, encode_authorize_v2, encode_challenge_response, encode_ping, encode_stats,
    encode_subscribe, parse_authorize_v1_response, parse_authorize_v2_response, parse_challenge,
    parse_mining_params, parse_notify, parse_rpc_line, parse_set_difficulty, AuthorizeOutcome,
    BoundedLineReader, CodecError, RpcMessage, DEFAULT_AGENT, MAX_CONSECUTIVE_JSON_ERRORS,
};
use crate::net::NetStream;
use crate::share_writer::{
    spawn_share_writer_with_outcomes, ShareOutcomeEvent, ShareWriterConfig, ShareWriterExit,
    ShareWriterHandle, StratumDialect, SubmitAck,
};

/// Default job-timeout interval (`180 s`).
pub const DEFAULT_JOB_TIMEOUT: Duration = Duration::from_secs(180);

/// Default `mining.ping` keepalive interval (`20 s`).
pub const DEFAULT_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(20);

/// Default `mining.stats` push interval (`60 s`).
pub const DEFAULT_STATS_INTERVAL: Duration = Duration::from_secs(60);

/// Default authorization handshake timeout (`15 s`).
pub const DEFAULT_AUTH_TIMEOUT: Duration = Duration::from_secs(15);

/// Bounded deduplication ring capacity for `pearl.challenge` seeds per connection.
pub const CHALLENGE_DEDUP_CAP: usize = 64;

/// Maximum queued (pending) challenges behind the 1 active challenge per connection.
pub const MAX_PENDING_CHALLENGES: usize = 4;

/// Maximum `pearl.challenge` requests accepted per 60-second sliding window per connection.
pub const MAX_CHALLENGES_PER_MINUTE: usize = 12;

/// Maximum early notifications buffered during the authorize handshake window.
pub const MAX_EARLY_NOTIFICATIONS: usize = 64;

/// Maximum distinct unknown Stratum method names tracked per session.
pub const MAX_SEEN_UNKNOWN_METHODS: usize = 256;

/// Maximum unacknowledged control request IDs (`ping`/`stats`/`challenge_response`) tracked per session.
pub const MAX_PENDING_CONTROL_IDS: usize = 256;

/// Pluggable async solver for `pearl.challenge` tasks (GPU BLAKE3 solver in `tominer-daemon`
/// or [`CpuBlake3ChallengeSolver`] for tests/fallback).
pub trait ChallengeSolver: Send + Sync + 'static {
    fn solve(
        &self,
        task: ChallengeTask,
        cancel: CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Option<ChallengeSolution>> + Send>>;
}

/// Lightweight cooperative CPU BLAKE3 challenge solver (`blake3(seed || nonce_le)` with
/// `difficulty` leading zero bits), useful for unit/integration tests and CPU fallback.
#[derive(Debug, Default, Clone)]
pub struct CpuBlake3ChallengeSolver;

impl ChallengeSolver for CpuBlake3ChallengeSolver {
    fn solve(
        &self,
        task: ChallengeTask,
        cancel: CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Option<ChallengeSolution>> + Send>> {
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let mut nonce = 0u64;
                loop {
                    if nonce % 1024 == 0 && cancel.is_cancelled() {
                        return None;
                    }
                    let mut hasher = blake3::Hasher::new();
                    hasher.update(&task.seed_bytes);
                    hasher.update(&nonce.to_le_bytes());
                    let hash = hasher.finalize();
                    if leading_zero_bits(hash.as_bytes()) >= task.difficulty {
                        return Some(ChallengeSolution {
                            challenge_id: task.challenge_id,
                            seed_hex: task.seed_hex,
                            nonce,
                            hash_hex: hex::encode(hash.as_bytes()),
                        });
                    }
                    nonce = nonce.wrapping_add(1);
                }
            })
            .await
            .ok()
            .flatten()
        })
    }
}

/// Channel-backed [`ChallengeSolver`] that forwards `(ChallengeTask, CancellationToken, oneshot)`
/// to an external GPU worker in `tominer-daemon`.
pub type ChallengeDispatchMsg = (
    ChallengeTask,
    CancellationToken,
    oneshot::Sender<ChallengeSolution>,
);

#[derive(Clone)]
pub struct ChannelChallengeSolver {
    tx: mpsc::Sender<ChallengeDispatchMsg>,
}

impl ChannelChallengeSolver {
    pub fn new(tx: mpsc::Sender<ChallengeDispatchMsg>) -> Self {
        Self { tx }
    }
}

impl ChallengeSolver for ChannelChallengeSolver {
    fn solve(
        &self,
        task: ChallengeTask,
        cancel: CancellationToken,
    ) -> Pin<Box<dyn Future<Output = Option<ChallengeSolution>> + Send>> {
        let tx = self.tx.clone();
        Box::pin(async move {
            let (resp_tx, resp_rx) = oneshot::channel();
            if tx.send((task, cancel.clone(), resp_tx)).await.is_err() {
                return None;
            }
            tokio::select! {
                _ = cancel.cancelled() => None,
                res = resp_rx => res.ok(),
            }
        })
    }
}

/// Counts leading zero bits in a 32-byte digest.
pub fn leading_zero_bits(bytes: &[u8; 32]) -> u64 {
    let mut total = 0u64;
    for &b in bytes {
        if b == 0 {
            total += 8;
        } else {
            total += u64::from(b.leading_zeros());
            break;
        }
    }
    total
}

/// Configuration for a single Stratum connection session.
#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub identity: PoolIdentity,
    pub password: String,
    pub agent: String,
    pub legacy_auth: bool,
    pub preferred_dialect: Option<StratumDialect>,
    pub job_timeout: Duration,
    pub keepalive: bool,
    pub keepalive_interval: Duration,
    pub report_stats: bool,
    pub stats_interval: Duration,
    pub auth_timeout: Duration,
    pub max_difficulty: Option<f64>,
    pub diff_factor: Option<f64>,
    pub share_writer: ShareWriterConfig,
}

impl SessionConfig {
    pub fn new(identity: PoolIdentity, password: impl Into<String>) -> Self {
        Self {
            identity,
            password: password.into(),
            agent: DEFAULT_AGENT.to_string(),
            legacy_auth: false,
            preferred_dialect: None,
            job_timeout: DEFAULT_JOB_TIMEOUT,
            keepalive: false,
            keepalive_interval: DEFAULT_KEEPALIVE_INTERVAL,
            report_stats: false,
            stats_interval: DEFAULT_STATS_INTERVAL,
            auth_timeout: DEFAULT_AUTH_TIMEOUT,
            max_difficulty: None,
            diff_factor: None,
            share_writer: ShareWriterConfig::default(),
        }
    }
}

/// Shared runtime hooks wired between [`run_session`] and [`crate::failover::PoolManager`].
pub struct SessionContext {
    pub runtime_snapshot: Arc<ArcSwap<PoolRuntimeSnapshot>>,
    pub job_tx: watch::Sender<Option<ActiveJob>>,
    pub job_gen_counter: Arc<AtomicU64>,
    pub share_counters: Arc<Mutex<ShareCounters>>,
    pub active_writer: Arc<Mutex<Option<ShareWriterHandle>>>,
    pub all_gpus_paused_rx: watch::Receiver<bool>,
    pub stats_payload: Arc<Mutex<Value>>,
    pub challenge_solver: Arc<dyn ChallengeSolver>,
    pub share_outcome_tx: broadcast::Sender<ShareOutcomeEvent>,
}

/// Result of a completed Stratum session.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionOutcome {
    pub dialect: Option<StratumDialect>,
    pub reason: SessionExitReason,
}

/// Reason why a Stratum session terminated.
#[derive(Debug, Clone, PartialEq)]
pub enum SessionExitReason {
    Disconnected(String),
    AuthFailed(String),
    JobTimeout,
    WriteStall,
    ProtocolError(String),
    UnackLimitExceeded,
    MaxRejectsExceeded,
    MaxDifficultyExceeded { difficulty: f64, limit: f64 },
    Drained,
}

/// Successful authorization handshake result, carrying the negotiated dialect,
/// any early notifications received during auth, and the remaining buffered reader.
pub struct AuthorizedStream {
    pub dialect: StratumDialect,
    pub reader: BoundedLineReader<ReadHalf<NetStream>>,
    pub writer: tokio::io::WriteHalf<NetStream>,
    pub next_req_id: u64,
    pub early_notifications: Vec<(String, Value)>,
}

/// Performs Pearl Stratum `v2` (default, with same-socket V1 auto-fallback) or `-L` legacy V1
/// authorization on an already-connected [`NetStream`].
///
/// Used both by [`run_session`] and by `--main-pool-reconnect` non-disruptive primary probes.
pub async fn authorize_stream(
    stream: NetStream,
    config: &SessionConfig,
) -> Result<AuthorizedStream, SessionExitReason> {
    let (read_half, mut write_half) = tokio::io::split(stream);
    let mut reader = BoundedLineReader::new(read_half);
    let mut early_notifications = Vec::new();
    let mut next_id = 1u64;

    let start_legacy =
        config.legacy_auth || matches!(config.preferred_dialect, Some(StratumDialect::LegacyV1));

    if !start_legacy {
        let auth_id = next_id;
        next_id += 1;
        let frame = encode_authorize_v2(auth_id, &config.identity, &config.password, &config.agent);
        write_auth_frame(&mut write_half, &frame, config.auth_timeout).await?;

        let (result, error, raw) = wait_for_rpc_response(
            &mut reader,
            auth_id,
            config.auth_timeout,
            &mut early_notifications,
        )
        .await?;

        match parse_authorize_v2_response(result.as_ref(), error.as_ref(), &raw) {
            AuthorizeOutcome::V2 { encoding } => {
                info!(%encoding, "authorized Pearl Stratum v2 session");
                return Ok(AuthorizedStream {
                    dialect: StratumDialect::V2(encoding),
                    reader,
                    writer: write_half,
                    next_req_id: next_id,
                    early_notifications,
                });
            }
            AuthorizeOutcome::Accepted => {
                info!("authorized Pearl Stratum v2 session (raw bincode)");
                return Ok(AuthorizedStream {
                    dialect: StratumDialect::V2(tominer_core::protocol::ProofEncoding::Raw),
                    reader,
                    writer: write_half,
                    next_req_id: next_id,
                    early_notifications,
                });
            }
            AuthorizeOutcome::Rejected { reason } => {
                warn!(
                    reason,
                    "Pearl Stratum v2 named authorize rejected; falling back to legacy V1 on same socket"
                );
            }
        }
    }

    // Legacy V1 array authorize (either `-L`, cached dialect, or same-socket fallback).
    let v1_id = next_id;
    next_id += 1;
    let v1_frame = encode_authorize_v1(v1_id, &config.identity, &config.password);
    write_auth_frame(&mut write_half, &v1_frame, config.auth_timeout).await?;

    let (result, error, _raw) = wait_for_rpc_response(
        &mut reader,
        v1_id,
        config.auth_timeout,
        &mut early_notifications,
    )
    .await?;

    match parse_authorize_v1_response(result.as_ref(), error.as_ref()) {
        AuthorizeOutcome::Accepted | AuthorizeOutcome::V2 { .. } => {
            info!("authorized legacy Stratum V1 session");
            Ok(AuthorizedStream {
                dialect: StratumDialect::LegacyV1,
                reader,
                writer: write_half,
                next_req_id: next_id,
                early_notifications,
            })
        }
        AuthorizeOutcome::Rejected { reason } => {
            // Optional legacy fallback: some V1 pools demand `mining.subscribe` before `authorize`.
            if should_try_subscribe(&reason) {
                debug!(reason, "legacy pool may require mining.subscribe; attempting subscribe + retry");
                let sub_id = next_id;
                next_id += 1;
                let sub_frame = encode_subscribe(sub_id, &config.agent);
                write_auth_frame(&mut write_half, &sub_frame, config.auth_timeout).await?;
                let _ = wait_for_rpc_response(
                    &mut reader,
                    sub_id,
                    config.auth_timeout,
                    &mut early_notifications,
                )
                .await?;

                let retry_id = next_id;
                next_id += 1;
                let retry_frame = encode_authorize_v1(retry_id, &config.identity, &config.password);
                write_auth_frame(&mut write_half, &retry_frame, config.auth_timeout).await?;
                let (r2, e2, _) = wait_for_rpc_response(
                    &mut reader,
                    retry_id,
                    config.auth_timeout,
                    &mut early_notifications,
                )
                .await?;

                if matches!(
                    parse_authorize_v1_response(r2.as_ref(), e2.as_ref()),
                    AuthorizeOutcome::Accepted | AuthorizeOutcome::V2 { .. }
                ) {
                    info!("authorized legacy Stratum V1 session after mining.subscribe");
                    return Ok(AuthorizedStream {
                        dialect: StratumDialect::LegacyV1,
                        reader,
                        writer: write_half,
                        next_req_id: next_id,
                        early_notifications,
                    });
                }
            }
            Err(SessionExitReason::AuthFailed(reason))
        }
    }
}

fn should_try_subscribe(reason: &str) -> bool {
    let lc = reason.to_ascii_lowercase();
    lc.contains("subscribe") || lc.contains("not subscribed") || lc.contains("25")
}

async fn write_auth_frame(
    writer: &mut tokio::io::WriteHalf<NetStream>,
    frame: &str,
    auth_timeout: Duration,
) -> Result<(), SessionExitReason> {
    timeout(auth_timeout, async {
        writer.write_all(frame.as_bytes()).await?;
        writer.flush().await
    })
    .await
    .map_err(|_| SessionExitReason::Disconnected("authorize write timed out".to_string()))?
    .map_err(|e| SessionExitReason::Disconnected(format!("authorize write failed: {e}")))
}

async fn wait_for_rpc_response(
    reader: &mut BoundedLineReader<ReadHalf<NetStream>>,
    expected_id: u64,
    auth_timeout: Duration,
    early_notifications: &mut Vec<(String, Value)>,
) -> Result<(Option<Value>, Option<Value>, Value), SessionExitReason> {
    let deadline = Instant::now() + auth_timeout;
    let mut consecutive_json_errors = 0usize;

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(SessionExitReason::Disconnected(
                "authorize response timed out".to_string(),
            ));
        }

        let line = match timeout(remaining, reader.read_line()).await {
            Ok(Ok(Some(l))) => l,
            Ok(Ok(None)) => {
                return Err(SessionExitReason::Disconnected(
                    "EOF during authorize handshake".to_string(),
                ));
            }
            Ok(Err(e)) => {
                return Err(SessionExitReason::Disconnected(e.to_string()));
            }
            Err(_) => {
                return Err(SessionExitReason::Disconnected(
                    "authorize response timed out".to_string(),
                ));
            }
        };

        if line.trim().is_empty() {
            continue;
        }

        match parse_rpc_line(&line) {
            Ok(RpcMessage::Response {
                id,
                result,
                error,
                raw,
            }) if id == expected_id => {
                return Ok((result, error, raw));
            }
            Ok(RpcMessage::Response { id, .. }) => {
                debug!(id, expected_id, "ignoring unexpected response ID during authorize");
            }
            Ok(RpcMessage::Notification { method, params, .. }) => {
                if early_notifications.len() < MAX_EARLY_NOTIFICATIONS {
                    early_notifications.push((method, params));
                } else {
                    warn!(
                        method,
                        cap = MAX_EARLY_NOTIFICATIONS,
                        "dropping early notification during authorize: buffer cap reached"
                    );
                }
            }
            Err(CodecError::JsonParse(e)) => {
                consecutive_json_errors += 1;
                warn!(error = %e, consecutive_json_errors, "malformed JSON during authorize");
                if consecutive_json_errors >= MAX_CONSECUTIVE_JSON_ERRORS {
                    return Err(SessionExitReason::ProtocolError(format!(
                        "exceeded {MAX_CONSECUTIVE_JSON_ERRORS} consecutive malformed JSON lines"
                    )));
                }
            }
            Err(e) => return Err(SessionExitReason::Disconnected(e.to_string())),
        }
    }
}

/// Runs a complete Stratum session on an already-authorized stream until disconnect,
/// timeout, protocol error, or bounded drain.
pub async fn run_authorized_session(
    auth: AuthorizedStream,
    config: SessionConfig,
    ctx: Arc<SessionContext>,
    mut drain_rx: oneshot::Receiver<Duration>,
) -> SessionOutcome {
    let dialect = auth.dialect;
    let mut reader = auth.reader;
    let next_req_id = Arc::new(AtomicU64::new(auth.next_req_id));

    let (writer_handle, mut writer_task) = spawn_share_writer_with_outcomes(
        auth.writer,
        dialect,
        config.identity.effective_wallet.clone(),
        Arc::clone(&ctx.job_gen_counter),
        Arc::clone(&next_req_id),
        Arc::clone(&ctx.share_counters),
        Some(ctx.share_outcome_tx.clone()),
        config.share_writer.clone(),
    );

    if let Ok(mut slot) = ctx.active_writer.lock() {
        *slot = Some(writer_handle.clone());
    }

    // Mark snapshot connected.
    update_snapshot(&ctx.runtime_snapshot, |s| {
        s.connected = true;
    });

    let mut state = ActiveSessionState::new(
        config.keepalive,
        config.max_difficulty,
        config.diff_factor,
        Arc::clone(&ctx.challenge_solver),
        writer_handle.clone(),
        Arc::clone(&next_req_id),
    );

    // Process any notifications that arrived interleaved with the authorize response.
    for (method, params) in auth.early_notifications {
        if let Err(exit) = handle_notification(&method, &params, &mut state, &ctx).await {
            return finish_session(dialect, exit, &writer_handle, &mut writer_task, &ctx, &mut state).await;
        }
    }

    let mut all_gpus_paused_rx = ctx.all_gpus_paused_rx.clone();
    let mut all_gpus_paused = *all_gpus_paused_rx.borrow();
    let mut last_job_at = Instant::now();

    let job_check_period = if config.job_timeout.is_zero() {
        Duration::from_secs(3600)
    } else {
        (config.job_timeout / 4).clamp(Duration::from_millis(100), Duration::from_secs(1))
    };
    let mut job_check_tick = interval(job_check_period);
    job_check_tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    job_check_tick.tick().await;

    let mut keepalive_tick = interval(config.keepalive_interval.max(Duration::from_millis(100)));
    keepalive_tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    keepalive_tick.tick().await;

    let mut stats_tick = interval(config.stats_interval.max(Duration::from_millis(100)));
    stats_tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    stats_tick.tick().await;

    let mut draining = false;

    let exit_reason = loop {
        tokio::select! {
            // 1. Bounded drain signal (pool switch / schedule-off / shutdown).
            res = &mut drain_rx, if !draining => {
                draining = true;
                let dur = res.unwrap_or(Duration::ZERO);
                state.cancel_all_challenges();
                writer_handle.trigger_drain(dur);
            }

            // 2. Writer task termination (drain finished, write stall, unack limit, I/O error).
            writer_res = &mut writer_task => {
                let exit = match writer_res {
                    Ok(ShareWriterExit::Drained) => SessionExitReason::Drained,
                    Ok(ShareWriterExit::WriteStall) => SessionExitReason::WriteStall,
                    Ok(ShareWriterExit::UnackLimitExceeded) => SessionExitReason::UnackLimitExceeded,
                    Ok(ShareWriterExit::MaxRejectsExceeded) => SessionExitReason::MaxRejectsExceeded,
                    Ok(ShareWriterExit::IoError(e)) => SessionExitReason::Disconnected(e),
                    Ok(ShareWriterExit::ChannelClosed) => SessionExitReason::Disconnected("writer closed".to_string()),
                    Err(e) => SessionExitReason::Disconnected(format!("writer task join error: {e}")),
                };
                break exit;
            }

            // 3. Inbound NDJSON line from pool.
            read_res = reader.read_line() => {
                match read_res {
                    Ok(Some(line)) => {
                        if line.trim().is_empty() {
                            continue;
                        }
                        match parse_rpc_line(&line) {
                            Ok(RpcMessage::Notification { method, params, .. }) => {
                                state.consecutive_json_errors = 0;
                                match handle_notification(&method, &params, &mut state, &ctx).await
                                {
                                    Ok(job_accepted) => {
                                        if job_accepted {
                                            last_job_at = Instant::now();
                                        }
                                    }
                                    Err(exit) => break exit,
                                }
                            }
                            Ok(RpcMessage::Response { id, result, error, .. }) => {
                                state.consecutive_json_errors = 0;
                                handle_response(id, result, error, &mut state, &writer_handle, &ctx).await;
                            }
                            Err(CodecError::JsonParse(e)) => {
                                state.consecutive_json_errors += 1;
                                warn!(
                                    error = %e,
                                    consecutive = state.consecutive_json_errors,
                                    "malformed JSON-RPC line from pool"
                                );
                                if state.consecutive_json_errors >= MAX_CONSECUTIVE_JSON_ERRORS {
                                    break SessionExitReason::ProtocolError(format!(
                                        "exceeded {MAX_CONSECUTIVE_JSON_ERRORS} consecutive malformed JSON lines"
                                    ));
                                }
                            }
                            Err(e) => {
                                break SessionExitReason::Disconnected(e.to_string());
                            }
                        }
                    }
                    Ok(None) => {
                        if draining {
                            break SessionExitReason::Drained;
                        }
                        break SessionExitReason::Disconnected("pool closed connection (EOF)".to_string());
                    }
                    Err(e) => {
                        error!(error = %e, "Stratum read error");
                        break SessionExitReason::Disconnected(e.to_string());
                    }
                }
            }

            // 4. Completed challenge solution ready to transmit.
            maybe_sol = state.challenge_done_rx.recv() => {
                if let Some((challenge_id, maybe_solution)) = maybe_sol {
                    if state
                        .active_challenge
                        .as_ref()
                        .is_some_and(|a| a.challenge_id == challenge_id)
                    {
                        state.active_challenge = None;
                        if let Some(sol) = maybe_solution {
                            let req_id = next_req_id.fetch_add(1, Ordering::Relaxed);
                            state.track_pending_control(req_id, PendingControl::ChallengeResponse);
                            let frame = encode_challenge_response(req_id, &sol);
                            let _ = writer_handle.send_control(frame).await;
                            debug!(challenge_id, req_id, "submitted pearl.challenge_response");
                        }
                        state.maybe_start_next_challenge();
                    } else {
                        debug!(
                            challenge_id,
                            "ignoring stale challenge completion for superseded challenge"
                        );
                    }
                }
            }

            // 5. All-GPUs-paused state transition (suspends job_timeout while paused).
            Ok(()) = all_gpus_paused_rx.changed() => {
                let now_paused = *all_gpus_paused_rx.borrow();
                if all_gpus_paused && !now_paused {
                    last_job_at = Instant::now();
                }
                all_gpus_paused = now_paused;
            }

            // 6. Job timeout check (suspended when all GPUs paused or job_timeout == 0).
            _ = job_check_tick.tick(), if !draining && !config.job_timeout.is_zero() => {
                if !all_gpus_paused && last_job_at.elapsed() >= config.job_timeout {
                    warn!(
                        timeout_secs = config.job_timeout.as_secs(),
                        "no new job received for {}s; reconnecting",
                        config.job_timeout.as_secs()
                    );
                    break SessionExitReason::JobTimeout;
                }
            }

            // 7. Keepalive (`mining.ping`).
            _ = keepalive_tick.tick(), if !draining && state.keepalive_enabled => {
                let req_id = next_req_id.fetch_add(1, Ordering::Relaxed);
                state.track_pending_control(req_id, PendingControl::Ping(Instant::now()));
                let frame = encode_ping(req_id);
                let _ = writer_handle.send_control(frame).await;
            }

            // 8. Opt-in `mining.stats` push.
            _ = stats_tick.tick(), if !draining && config.report_stats => {
                let payload = ctx
                    .stats_payload
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_else(|_| Value::Object(Default::default()));
                let req_id = next_req_id.fetch_add(1, Ordering::Relaxed);
                state.track_pending_control(req_id, PendingControl::Stats);
                let frame = encode_stats(req_id, &payload);
                let _ = writer_handle.send_control(frame).await;
            }
        }
    };

    finish_session(dialect, exit_reason, &writer_handle, &mut writer_task, &ctx, &mut state).await
}

/// Convenience helper combining [`authorize_stream`] and [`run_authorized_session`].
pub async fn run_session(
    stream: NetStream,
    config: SessionConfig,
    ctx: Arc<SessionContext>,
    drain_rx: oneshot::Receiver<Duration>,
) -> SessionOutcome {
    match authorize_stream(stream, &config).await {
        Ok(auth) => run_authorized_session(auth, config, ctx, drain_rx).await,
        Err(reason) => SessionOutcome {
            dialect: None,
            reason,
        },
    }
}

async fn finish_session(
    dialect: StratumDialect,
    reason: SessionExitReason,
    writer_handle: &ShareWriterHandle,
    writer_task: &mut tokio::task::JoinHandle<ShareWriterExit>,
    ctx: &SessionContext,
    state: &mut ActiveSessionState,
) -> SessionOutcome {
    state.cancel_all_challenges();
    if let Ok(mut slot) = ctx.active_writer.lock() {
        *slot = None;
    }
    writer_handle.trigger_drain(Duration::ZERO);
    if !writer_task.is_finished() {
        let _ = timeout(Duration::from_secs(2), writer_task).await;
    }
    update_snapshot(&ctx.runtime_snapshot, |s| {
        s.connected = false;
    });
    SessionOutcome {
        dialect: Some(dialect),
        reason,
    }
}

enum PendingControl {
    Ping(Instant),
    ChallengeResponse,
    Stats,
}

struct ActiveChallenge {
    challenge_id: u64,
    cancel: CancellationToken,
}

struct ActiveSessionState {
    params: PearlMiningParams,
    last_job: Option<ActiveJob>,
    current_difficulty: Option<f64>,
    seen_unknown_methods: HashSet<String>,
    consecutive_json_errors: usize,
    keepalive_enabled: bool,
    warned_legacy_cert_version: bool,
    max_difficulty: Option<f64>,
    diff_factor: Option<f64>,
    pending_control_ids: BTreeMap<u64, PendingControl>,

    // Challenge dedup, rate-limiting & cancellation state.
    challenge_dedup_set: HashSet<String>,
    challenge_dedup_ring: VecDeque<String>,
    challenge_timestamps: VecDeque<Instant>,
    challenge_queue: VecDeque<ChallengeTask>,
    active_challenge: Option<ActiveChallenge>,
    next_challenge_id: u64,
    challenge_solver: Arc<dyn ChallengeSolver>,
    challenge_done_tx: mpsc::Sender<(u64, Option<ChallengeSolution>)>,
    challenge_done_rx: mpsc::Receiver<(u64, Option<ChallengeSolution>)>,
    _writer_handle: ShareWriterHandle,
    _next_req_id: Arc<AtomicU64>,
}

impl ActiveSessionState {
    fn new(
        keepalive_enabled: bool,
        max_difficulty: Option<f64>,
        diff_factor: Option<f64>,
        challenge_solver: Arc<dyn ChallengeSolver>,
        writer_handle: ShareWriterHandle,
        next_req_id: Arc<AtomicU64>,
    ) -> Self {
        let (challenge_done_tx, challenge_done_rx) = mpsc::channel(8);
        Self {
            params: PearlMiningParams::default_arch(),
            last_job: None,
            current_difficulty: None,
            seen_unknown_methods: HashSet::new(),
            consecutive_json_errors: 0,
            keepalive_enabled,
            warned_legacy_cert_version: false,
            max_difficulty,
            diff_factor,
            pending_control_ids: BTreeMap::new(),
            challenge_dedup_set: HashSet::new(),
            challenge_dedup_ring: VecDeque::with_capacity(CHALLENGE_DEDUP_CAP),
            challenge_timestamps: VecDeque::with_capacity(MAX_CHALLENGES_PER_MINUTE),
            challenge_queue: VecDeque::with_capacity(MAX_PENDING_CHALLENGES),
            active_challenge: None,
            next_challenge_id: 1,
            challenge_solver,
            challenge_done_tx,
            challenge_done_rx,
            _writer_handle: writer_handle,
            _next_req_id: next_req_id,
        }
    }

    fn track_pending_control(&mut self, req_id: u64, ctrl: PendingControl) {
        while self.pending_control_ids.len() >= MAX_PENDING_CONTROL_IDS {
            let _ = self.pending_control_ids.pop_first();
        }
        self.pending_control_ids.insert(req_id, ctrl);
    }

    fn cancel_all_challenges(&mut self) {
        if let Some(active) = self.active_challenge.take() {
            active.cancel.cancel();
        }
        self.challenge_queue.clear();
    }

    fn enqueue_challenge(&mut self, task: ChallengeTask) {
        // Deduplication ring (64 seeds per connection).
        if self.challenge_dedup_set.contains(&task.seed_hex) {
            debug!(seed = %task.seed_hex, "ignoring duplicate pearl.challenge seed");
            return;
        }

        // Per-connection sliding window rate cap (12/min).
        let now = Instant::now();
        while let Some(&front) = self.challenge_timestamps.front() {
            if now.duration_since(front) >= Duration::from_secs(60) {
                self.challenge_timestamps.pop_front();
            } else {
                break;
            }
        }
        if self.challenge_timestamps.len() >= MAX_CHALLENGES_PER_MINUTE {
            warn!(
                limit = MAX_CHALLENGES_PER_MINUTE,
                "dropping pearl.challenge: per-connection rate limit reached"
            );
            return;
        }

        // Pending queue cap (1 active + 4 pending).
        if self.active_challenge.is_some() && self.challenge_queue.len() >= MAX_PENDING_CHALLENGES {
            warn!(
                pending_cap = MAX_PENDING_CHALLENGES,
                "dropping pearl.challenge: pending challenge queue full"
            );
            return;
        }

        // Record in dedup ring and rate window.
        if self.challenge_dedup_ring.len() >= CHALLENGE_DEDUP_CAP {
            if let Some(evicted) = self.challenge_dedup_ring.pop_front() {
                self.challenge_dedup_set.remove(&evicted);
            }
        }
        self.challenge_dedup_set.insert(task.seed_hex.clone());
        self.challenge_dedup_ring.push_back(task.seed_hex.clone());
        self.challenge_timestamps.push_back(now);

        self.challenge_queue.push_back(task);
        self.maybe_start_next_challenge();
    }

    fn maybe_start_next_challenge(&mut self) {
        if self.active_challenge.is_some() {
            return;
        }
        let Some(task) = self.challenge_queue.pop_front() else {
            return;
        };
        let cancel = CancellationToken::new();
        let solver = Arc::clone(&self.challenge_solver);
        let done_tx = self.challenge_done_tx.clone();
        let challenge_id = task.challenge_id;
        let cancel_clone = cancel.clone();

        self.active_challenge = Some(ActiveChallenge {
            challenge_id,
            cancel,
        });

        tokio::spawn(async move {
            let sol = solver.solve(task, cancel_clone.clone()).await;
            let result = if cancel_clone.is_cancelled() {
                None
            } else {
                sol
            };
            let _ = done_tx.send((challenge_id, result)).await;
        });
    }
}

async fn handle_notification(
    method: &str,
    params: &Value,
    state: &mut ActiveSessionState,
    ctx: &SessionContext,
) -> Result<bool, SessionExitReason> {
    match method {
        "mining.notify" => match parse_notify(params) {
            Ok(parsed) => {
                if parsed.cert_version > MAX_SUPPORTED_CERT_VERSION {
                    warn!(
                        cert_version = parsed.cert_version,
                        max_supported = MAX_SUPPORTED_CERT_VERSION,
                        "ignoring unsupported PearlHash cert_version {} > {}",
                        parsed.cert_version,
                        MAX_SUPPORTED_CERT_VERSION
                    );
                    return Ok(false);
                }
                if parsed.cert_version < 3 && !state.warned_legacy_cert_version {
                    state.warned_legacy_cert_version = true;
                    warn!(
                        cert_version = parsed.cert_version,
                        "pool sent legacy pre-V3 job (cert_version {} < 3); using unsalted noise-seed derivation",
                        parsed.cert_version
                    );
                }
                if parsed.clean_jobs {
                    state.cancel_all_challenges();
                }
                let mut effective_diff =
                    parsed.diff.map(|raw| scale_diff(raw, state.diff_factor));
                if let (Some(eff), Some(max_d)) = (effective_diff, state.max_difficulty) {
                    if eff > max_d {
                        warn!(
                            difficulty = eff,
                            max_difficulty = max_d,
                            "pool difficulty {eff} exceeds --max-difficulty ceiling {max_d}; disconnecting for failover"
                        );
                        return Err(SessionExitReason::MaxDifficultyExceeded {
                            difficulty: eff,
                            limit: max_d,
                        });
                    }
                }
                let mut target_be = parsed.target_be;
                if let Some(eff) = effective_diff {
                    state.current_difficulty = Some(eff);
                    update_snapshot(&ctx.runtime_snapshot, |s| {
                        s.difficulty = Some(eff);
                    });
                    if let Some(factor) = state.diff_factor {
                        if (factor - 1.0).abs() > f64::EPSILON {
                            if let Ok(scaled) = difficulty_to_target_be(eff) {
                                target_be = scaled;
                            }
                        }
                    }
                } else if !parsed.explicit_target {
                    if let Some(d) = state.current_difficulty {
                        if let Ok(derived) = difficulty_to_target_be(d) {
                            target_be = derived;
                            effective_diff = Some(d);
                        }
                    }
                }
                let gen = ctx.job_gen_counter.fetch_add(1, Ordering::AcqRel) + 1;
                let job = ActiveJob {
                    job_generation: gen,
                    job_id: parsed.job_id,
                    header_76b: parsed.header_76b,
                    target_be,
                    clean_jobs: parsed.clean_jobs,
                    cert_version: parsed.cert_version,
                    height: parsed.height,
                    diff: effective_diff,
                    params: state.params,
                };
                info!(
                    job_id = %job.job_id,
                    height = ?job.height,
                    diff = ?job.diff,
                    cert_version = job.cert_version,
                    clean_jobs = job.clean_jobs,
                    "received new mining job"
                );
                state.last_job = Some(job.clone());
                let _ = ctx.job_tx.send(Some(job));
                return Ok(true);
            }
            Err(msg) => {
                warn!("malformed notify: {msg}");
            }
        },
        "mining.set_difficulty" => match parse_set_difficulty(params) {
            Ok(raw_diff) => {
                let diff = scale_diff(raw_diff, state.diff_factor);
                if let Some(max_d) = state.max_difficulty {
                    if diff > max_d {
                        warn!(
                            difficulty = diff,
                            max_difficulty = max_d,
                            "pool difficulty {diff} exceeds --max-difficulty ceiling {max_d}; disconnecting for failover"
                        );
                        return Err(SessionExitReason::MaxDifficultyExceeded {
                            difficulty: diff,
                            limit: max_d,
                        });
                    }
                }
                state.current_difficulty = Some(diff);
                update_snapshot(&ctx.runtime_snapshot, |s| {
                    s.difficulty = Some(diff);
                });
                if let (Ok(target_be), Some(mut job)) =
                    (difficulty_to_target_be(diff), state.last_job.clone())
                {
                    job.target_be = target_be;
                    job.diff = Some(diff);
                    state.last_job = Some(job.clone());
                    let _ = ctx.job_tx.send(Some(job));
                }
                debug!(difficulty = diff, raw_difficulty = raw_diff, "updated pool difficulty");
            }
            Err(msg) => {
                warn!("malformed mining.set_difficulty: {msg}");
            }
        },
        "mining.set_extranonce" => {
            debug!("set_extranonce received (unused for Pearl)");
        }
        "pearl.set_mining_params" => match parse_mining_params(params, state.params) {
            Ok(next) => {
                info!(
                    m = next.m,
                    n = next.n,
                    k = next.k,
                    rank = next.rank,
                    h = next.rows_pattern,
                    w = next.cols_pattern,
                    "updated Pearl mining geometry"
                );
                state.params = next;
                if let Some(mut job) = state.last_job.clone() {
                    job.params = next;
                    state.last_job = Some(job.clone());
                    let _ = ctx.job_tx.send(Some(job));
                }
            }
            Err(e) => {
                warn!("rejecting invalid pearl.set_mining_params: {e}");
            }
        },
        "pearl.challenge" => {
            let cid = state.next_challenge_id;
            state.next_challenge_id = state.next_challenge_id.wrapping_add(1);
            match parse_challenge(cid, params) {
                Ok(task) => {
                    debug!(challenge_id = cid, difficulty = task.difficulty, "received pearl.challenge");
                    state.enqueue_challenge(task);
                }
                Err(msg) => {
                    error!("pool protocol error: {msg}");
                    return Err(SessionExitReason::ProtocolError(msg));
                }
            }
        }
        "client.show_message" => {
            info!(message = %params, "pool message");
        }
        "client.reconnect" => {
            warn!(params = %params, "ignoring unsolicited client.reconnect");
        }
        other => {
            if state.seen_unknown_methods.contains(other) {
                debug!(method = other, "ignoring unknown Stratum method");
            } else if state.seen_unknown_methods.len() < MAX_SEEN_UNKNOWN_METHODS {
                state.seen_unknown_methods.insert(other.to_string());
                warn!(method = other, "ignoring unknown Stratum method (logged once per session)");
            } else {
                debug!(
                    method = other,
                    cap = MAX_SEEN_UNKNOWN_METHODS,
                    "ignoring unknown Stratum method (seen-method cap reached)"
                );
            }
        }
    }
    Ok(false)
}

async fn handle_response(
    id: u64,
    result: Option<Value>,
    error: Option<Value>,
    state: &mut ActiveSessionState,
    writer_handle: &ShareWriterHandle,
    ctx: &SessionContext,
) {
    let has_error = error.as_ref().is_some_and(|v| !v.is_null());

    if let Some(ctrl) = state.pending_control_ids.remove(&id) {
        match ctrl {
            PendingControl::Ping(sent_at) => {
                if has_error || result == Some(Value::Bool(false)) {
                    debug!(
                        id,
                        error = ?error,
                        "pool rejected mining.ping; disabling keepalive for this session"
                    );
                    state.keepalive_enabled = false;
                } else {
                    let rtt_ms = sent_at.elapsed().as_millis() as u64;
                    update_snapshot(&ctx.runtime_snapshot, |s| {
                        s.ping_ms = Some(rtt_ms);
                    });
                }
            }
            PendingControl::ChallengeResponse => {
                debug!(id, ?result, ?error, "pearl.challenge_response acknowledged");
            }
            PendingControl::Stats => {
                debug!(id, ?result, ?error, "mining.stats acknowledged");
            }
        }
        return;
    }

    let accepted = !has_error && result == Some(Value::Bool(true));
    let reason = if has_error {
        error.map(|v| v.to_string())
    } else if !accepted {
        result.map(|v| v.to_string())
    } else {
        None
    };

    writer_handle
        .notify_ack(SubmitAck {
            req_id: id,
            accepted,
            reason,
        })
        .await;
}

fn scale_diff(raw_diff: f64, factor: Option<f64>) -> f64 {
    match factor {
        Some(f) if f.is_finite() && f > 0.0 => raw_diff * f,
        _ => raw_diff,
    }
}

fn update_snapshot(
    snap: &ArcSwap<PoolRuntimeSnapshot>,
    mutate: impl FnOnce(&mut PoolRuntimeSnapshot),
) {
    let mut next = (**snap.load()).clone();
    mutate(&mut next);
    snap.store(Arc::new(next));
}
