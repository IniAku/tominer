//! Dedicated bounded outbound writer, stale share filter, `300 s` unacked share tracker,
//! write-stall detector, and strict no-replay teardown for Pearl Stratum.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tokio::io::{AsyncWrite, AsyncWriteExt};
use tokio::sync::{broadcast, mpsc, oneshot};
use tokio::time::{interval, timeout, MissedTickBehavior};
use tominer_core::protocol::{ProofEncoding, VerifiedShare};
use tominer_core::share_lifecycle::{ShareCounters, UNACK_WARN_SECS};
use tominer_core::types::PciBusId;
use tracing::{debug, error, info, warn};

use crate::codec::{encode_plain_proof, encode_submit_v1, encode_submit_v2};

/// Default bounded capacity for priority control frames (`authorize`, `challenge_response`, `ping`, `stats`).
pub const DEFAULT_CONTROL_CAPACITY: usize = 32;

/// Default bounded capacity for outbound `VerifiedShare` payloads.
pub const DEFAULT_SHARE_CAPACITY: usize = 256;

/// Default write-progress stall timeout (`20 s`).
pub const DEFAULT_WRITE_STALL_TIMEOUT: Duration = Duration::from_secs(20);

/// Default consecutive unacknowledged/timed-out submits before forcing reconnect (`10`).
pub const DEFAULT_MAX_NO_SUBMIT_RESPONSES: u32 = 10;

/// Default consecutive pool rejects before triggering failover (`5`).
pub const DEFAULT_MAX_REJECTS: u32 = 5;

/// Active Stratum wire dialect negotiated on the current connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StratumDialect {
    V2(ProofEncoding),
    LegacyV1,
}

impl StratumDialect {
    /// Compression codec used for `PlainProof` encoding.
    pub const fn proof_encoding(self) -> ProofEncoding {
        match self {
            Self::V2(enc) => enc,
            Self::LegacyV1 => ProofEncoding::Raw,
        }
    }
}

/// Configuration for [`ShareWriterHandle`] / [`spawn_share_writer`].
#[derive(Debug, Clone)]
pub struct ShareWriterConfig {
    pub control_capacity: usize,
    pub share_capacity: usize,
    pub write_stall_timeout: Duration,
    pub unack_warn_secs: u64,
    pub max_no_submit_responses: u32,
    pub max_rejects: u32,
    pub send_stales: bool,
    pub dry_run: bool,
}

impl Default for ShareWriterConfig {
    fn default() -> Self {
        Self {
            control_capacity: DEFAULT_CONTROL_CAPACITY,
            share_capacity: DEFAULT_SHARE_CAPACITY,
            write_stall_timeout: DEFAULT_WRITE_STALL_TIMEOUT,
            unack_warn_secs: UNACK_WARN_SECS,
            max_no_submit_responses: DEFAULT_MAX_NO_SUBMIT_RESPONSES,
            max_rejects: DEFAULT_MAX_REJECTS,
            send_stales: false,
            dry_run: false,
        }
    }
}

/// Per-GPU share outcome attributed via exact `req_id` lookup in `share_writer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShareOutcome {
    Accepted,
    Rejected { reason: Option<String> },
    StaleDroppedLocal,
    UnackedExpired,
    AbortedNoReplay,
}

/// Emitted `(PciBusId, ShareOutcome)` event for exact out-of-order-safe GPU attribution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShareOutcomeEvent {
    pub req_id: Option<u64>,
    pub pci_bus_id: PciBusId,
    pub job_id: String,
    pub job_generation: u64,
    pub outcome: ShareOutcome,
}

impl ShareOutcomeEvent {
    /// Extracts the canonical `(PciBusId, ShareOutcome)` attribution pair.
    pub fn into_pair(self) -> (PciBusId, ShareOutcome) {
        (self.pci_bus_id, self.outcome)
    }
}

/// Outcome of a `mining.submit` response delivered by the session reader.
#[derive(Debug, Clone)]
pub struct SubmitAck {
    pub req_id: u64,
    pub accepted: bool,
    pub reason: Option<String>,
}

/// Reason why the `share_writer` background task terminated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShareWriterExit {
    Drained,
    WriteStall,
    IoError(String),
    UnackLimitExceeded,
    MaxRejectsExceeded,
    ChannelClosed,
}

/// Cloneable handle to enqueue control frames, submit shares, deliver ACKs, and drain.
#[derive(Clone)]
pub struct ShareWriterHandle {
    control_tx: mpsc::Sender<String>,
    share_tx: mpsc::Sender<VerifiedShare>,
    ack_tx: mpsc::Sender<SubmitAck>,
    drain_tx: Arc<Mutex<Option<oneshot::Sender<Duration>>>>,
}

impl ShareWriterHandle {
    /// Sends a priority control frame (`challenge_response`, `ping`, `stats`, etc.).
    pub async fn send_control(&self, frame: String) -> Result<(), String> {
        self.control_tx
            .send(frame)
            .await
            .map_err(|_| "share_writer control channel closed".to_string())
    }

    /// Non-blocking enqueue of a verified share. Never OOMs under TCP backpressure.
    pub fn try_send_share(&self, share: VerifiedShare) -> Result<(), String> {
        match self.share_tx.try_send(share) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Full(_)) => {
                warn!("share_writer queue full (backpressure); dropping incoming share");
                Err("share_writer share queue full".to_string())
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err("share_writer share channel closed".to_string())
            }
        }
    }

    /// Notifies `share_writer` that a `mining.submit` response arrived.
    pub async fn notify_ack(&self, ack: SubmitAck) {
        let _ = self.ack_tx.send(ack).await;
    }

    /// Initiates a bounded drain (e.g., `30 s` for `exit 70`, `5 s` for `exit 72` or pool switch).
    pub fn trigger_drain(&self, drain_timeout: Duration) {
        if let Ok(mut guard) = self.drain_tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(drain_timeout);
            }
        }
    }
}

struct UnackedEntry {
    pci_bus_id: PciBusId,
    job_id: String,
    job_generation: u64,
    submitted_at: Instant,
}

/// Spawns the dedicated `share_writer` task owning the outbound write half of the pool socket.
pub fn spawn_share_writer<W>(
    writer: W,
    dialect: StratumDialect,
    effective_wallet: String,
    active_job_gen: Arc<AtomicU64>,
    next_req_id: Arc<AtomicU64>,
    share_counters: Arc<Mutex<ShareCounters>>,
    config: ShareWriterConfig,
) -> (ShareWriterHandle, tokio::task::JoinHandle<ShareWriterExit>)
where
    W: AsyncWrite + Unpin + Send + 'static,
{
    spawn_share_writer_with_outcomes(
        writer,
        dialect,
        effective_wallet,
        active_job_gen,
        next_req_id,
        share_counters,
        None,
        config,
    )
}

/// Spawns `share_writer` with an optional `(PciBusId, ShareOutcome)` broadcast channel for exact
/// `req_id`-keyed GPU attribution.
#[allow(clippy::too_many_arguments)]
pub fn spawn_share_writer_with_outcomes<W>(
    writer: W,
    dialect: StratumDialect,
    effective_wallet: String,
    active_job_gen: Arc<AtomicU64>,
    next_req_id: Arc<AtomicU64>,
    share_counters: Arc<Mutex<ShareCounters>>,
    share_outcome_tx: Option<broadcast::Sender<ShareOutcomeEvent>>,
    config: ShareWriterConfig,
) -> (ShareWriterHandle, tokio::task::JoinHandle<ShareWriterExit>)
where
    W: AsyncWrite + Unpin + Send + 'static,
{
    let (control_tx, control_rx) = mpsc::channel(config.control_capacity.max(1));
    let (share_tx, share_rx) = mpsc::channel(config.share_capacity.max(1));
    let (ack_tx, ack_rx) = mpsc::channel(config.share_capacity.max(32));
    let (drain_tx, drain_rx) = oneshot::channel();

    let handle = ShareWriterHandle {
        control_tx,
        share_tx,
        ack_tx,
        drain_tx: Arc::new(Mutex::new(Some(drain_tx))),
    };

    let task = tokio::spawn(run_share_writer(
        writer,
        dialect,
        effective_wallet,
        active_job_gen,
        next_req_id,
        share_counters,
        share_outcome_tx,
        config,
        control_rx,
        share_rx,
        ack_rx,
        drain_rx,
    ));

    (handle, task)
}

#[allow(clippy::too_many_arguments)]
async fn run_share_writer<W>(
    mut writer: W,
    dialect: StratumDialect,
    effective_wallet: String,
    active_job_gen: Arc<AtomicU64>,
    next_req_id: Arc<AtomicU64>,
    share_counters: Arc<Mutex<ShareCounters>>,
    share_outcome_tx: Option<broadcast::Sender<ShareOutcomeEvent>>,
    config: ShareWriterConfig,
    mut control_rx: mpsc::Receiver<String>,
    mut share_rx: mpsc::Receiver<VerifiedShare>,
    mut ack_rx: mpsc::Receiver<SubmitAck>,
    mut drain_rx: oneshot::Receiver<Duration>,
) -> ShareWriterExit
where
    W: AsyncWrite + Unpin + Send + 'static,
{
    let mut unacked: BTreeMap<u64, UnackedEntry> = BTreeMap::new();
    let mut inflight_pci: HashMap<u64, PciBusId> = HashMap::new();
    let mut consecutive_unacked: u32 = 0;
    let mut consecutive_rejects: u32 = 0;

    let tick_secs = config.unack_warn_secs.clamp(1, 10);
    let mut unack_tick = interval(Duration::from_secs(tick_secs));
    unack_tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    // Consume immediate first tick.
    unack_tick.tick().await;

    let mut drain_deadline: Option<Instant> = None;

    let exit_reason = loop {
        if let Some(deadline) = drain_deadline {
            if unacked.is_empty() {
                break ShareWriterExit::Drained;
            }
            if Instant::now() >= deadline {
                break ShareWriterExit::Drained;
            }
        }

        tokio::select! {
            biased;

            // 1. Drain trigger.
            res = &mut drain_rx, if drain_deadline.is_none() => {
                let dur = res.unwrap_or(Duration::ZERO);
                let deadline = Instant::now() + dur;
                drain_deadline = Some(deadline);
                if dur.is_zero() {
                    break ShareWriterExit::Drained;
                }
                // Flush any already-queued shares within the remaining drain budget before waiting for ACKs.
                while let Ok(share) = share_rx.try_recv() {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    let write_timeout = config.write_stall_timeout.min(remaining);
                    if let Err(exit) = write_verified_share(
                        &mut writer,
                        dialect,
                        &effective_wallet,
                        &active_job_gen,
                        &next_req_id,
                        &share_counters,
                        share_outcome_tx.as_ref(),
                        &config,
                        write_timeout,
                        &mut unacked,
                        &mut inflight_pci,
                        share,
                    ).await {
                        if matches!(exit, ShareWriterExit::WriteStall)
                            && Instant::now() >= deadline
                        {
                            // Drain budget expired while flushing queued share.
                            break;
                        }
                        log_no_replay(&mut unacked, &mut inflight_pci, share_outcome_tx.as_ref());
                        let _ = writer.shutdown().await;
                        return exit;
                    }
                }
                if unacked.is_empty() || Instant::now() >= deadline {
                    break ShareWriterExit::Drained;
                }
            }

            // 2. Priority control frames always precede share submits.
            maybe_ctrl = control_rx.recv() => {
                match maybe_ctrl {
                    Some(frame) => {
                        let write_timeout = match drain_deadline {
                            Some(deadline) => {
                                let remaining = deadline.saturating_duration_since(Instant::now());
                                if remaining.is_zero() {
                                    break ShareWriterExit::Drained;
                                }
                                config.write_stall_timeout.min(remaining)
                            }
                            None => config.write_stall_timeout,
                        };
                        if let Err(exit) = write_frame_with_stall(&mut writer, frame.as_bytes(), write_timeout).await {
                            if matches!(exit, ShareWriterExit::WriteStall)
                                && drain_deadline.is_some_and(|d| Instant::now() >= d)
                            {
                                break ShareWriterExit::Drained;
                            }
                            break exit;
                        }
                    }
                    None => break ShareWriterExit::ChannelClosed,
                }
            }

            // 3. Submit ACKs from session reader (`req_id` keyed in `inflight_pci`).
            maybe_ack = ack_rx.recv() => {
                if let Some(ack) = maybe_ack {
                    let pci_opt = inflight_pci.remove(&ack.req_id);
                    if let Some(entry) = unacked.remove(&ack.req_id) {
                        let pci_bus_id = pci_opt.unwrap_or(entry.pci_bus_id);
                        consecutive_unacked = 0;
                        let mut counts = None;
                        if let Ok(mut c) = share_counters.lock() {
                            if ack.accepted {
                                c.record_accepted(unix_now_secs());
                            } else {
                                c.record_rejected();
                            }
                            counts = Some((c.accepted, c.rejected));
                        }
                        let (accepted, rejected) = counts.unwrap_or((0, 0));
                        let outcome = if ack.accepted {
                            consecutive_rejects = 0;
                            info!(
                                req_id = ack.req_id,
                                pci = %pci_bus_id,
                                accepted,
                                rejected,
                                "share ACCEPTED by pool"
                            );
                            ShareOutcome::Accepted
                        } else {
                            consecutive_rejects = consecutive_rejects.saturating_add(1);
                            warn!(
                                req_id = ack.req_id,
                                pci = %pci_bus_id,
                                accepted,
                                rejected,
                                consecutive_rejects,
                                max_rejects = config.max_rejects,
                                reason = ?ack.reason,
                                "share REJECTED by pool"
                            );
                            ShareOutcome::Rejected {
                                reason: ack.reason.clone(),
                            }
                        };
                        emit_share_outcome(
                            share_outcome_tx.as_ref(),
                            ShareOutcomeEvent {
                                req_id: Some(ack.req_id),
                                pci_bus_id,
                                job_id: entry.job_id,
                                job_generation: entry.job_generation,
                                outcome,
                            },
                        );
                        if !ack.accepted
                            && config.max_rejects > 0
                            && consecutive_rejects >= config.max_rejects
                        {
                            warn!(
                                consecutive_rejects,
                                limit = config.max_rejects,
                                "consecutive rejected shares exceeded --max-rejects limit; triggering failover"
                            );
                            break ShareWriterExit::MaxRejectsExceeded;
                        }
                    }
                }
            }

            // 4. Explicit drain deadline wakeup (enforces bounded drain budget even when
            //    `unack_tick` interval exceeds the drain timeout, e.g. 5 s for `exit 72`).
            _ = async {
                if let Some(deadline) = drain_deadline {
                    tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)).await;
                }
            }, if drain_deadline.is_some() => {
                break ShareWriterExit::Drained;
            }

            // 5. Verified shares (only when not draining).
            maybe_share = share_rx.recv(), if drain_deadline.is_none() => {
                match maybe_share {
                    Some(share) => {
                        if let Err(exit) = write_verified_share(
                            &mut writer,
                            dialect,
                            &effective_wallet,
                            &active_job_gen,
                            &next_req_id,
                            &share_counters,
                            share_outcome_tx.as_ref(),
                            &config,
                            config.write_stall_timeout,
                            &mut unacked,
                            &mut inflight_pci,
                            share,
                        ).await {
                            break exit;
                        }
                    }
                    None => break ShareWriterExit::ChannelClosed,
                }
            }

            // 5. Unacknowledged share expiry ticker (default 300s, configurable for CI).
            _ = unack_tick.tick() => {
                let warn_dur = Duration::from_secs(config.unack_warn_secs);
                let now = Instant::now();
                let expired_ids: Vec<u64> = unacked
                    .iter()
                    .filter(|(_, e)| now.duration_since(e.submitted_at) >= warn_dur)
                    .map(|(&id, _)| id)
                    .collect();

                if !expired_ids.is_empty() {
                    let count = expired_ids.len();
                    for id in expired_ids {
                        inflight_pci.remove(&id);
                        if let Some(entry) = unacked.remove(&id) {
                            debug!(req_id = id, job_id = %entry.job_id, "expired unacknowledged share");
                            emit_share_outcome(
                                share_outcome_tx.as_ref(),
                                ShareOutcomeEvent {
                                    req_id: Some(id),
                                    pci_bus_id: entry.pci_bus_id,
                                    job_id: entry.job_id,
                                    job_generation: entry.job_generation,
                                    outcome: ShareOutcome::UnackedExpired,
                                },
                            );
                        }
                    }
                    warn!(
                        count,
                        threshold_secs = config.unack_warn_secs,
                        "pool did not acknowledge {count} submitted shares within {}s — outcomes unknown",
                        config.unack_warn_secs
                    );
                    if let Ok(mut c) = share_counters.lock() {
                        c.record_unacked_expired(count as u64);
                    }
                    consecutive_unacked = consecutive_unacked.saturating_add(count as u32);
                    if config.max_no_submit_responses > 0
                        && consecutive_unacked >= config.max_no_submit_responses
                    {
                        warn!(
                            consecutive_unacked,
                            limit = config.max_no_submit_responses,
                            "max consecutive unacknowledged submits exceeded; reconnecting"
                        );
                        break ShareWriterExit::UnackLimitExceeded;
                    }
                }
            }
        }
    };

    log_no_replay(&mut unacked, &mut inflight_pci, share_outcome_tx.as_ref());
    let _ = writer.shutdown().await;
    exit_reason
}

#[allow(clippy::too_many_arguments)]
async fn write_verified_share<W: AsyncWrite + Unpin>(
    writer: &mut W,
    dialect: StratumDialect,
    effective_wallet: &str,
    active_job_gen: &AtomicU64,
    next_req_id: &AtomicU64,
    share_counters: &Mutex<ShareCounters>,
    share_outcome_tx: Option<&broadcast::Sender<ShareOutcomeEvent>>,
    config: &ShareWriterConfig,
    write_timeout: Duration,
    unacked: &mut BTreeMap<u64, UnackedEntry>,
    inflight_pci: &mut HashMap<u64, PciBusId>,
    share: VerifiedShare,
) -> Result<(), ShareWriterExit> {
    let current_gen = active_job_gen.load(Ordering::Acquire);
    let is_stale = current_gen != 0 && share.job_generation != current_gen;

    if is_stale && !config.send_stales {
        debug!(
            job_id = %share.job_id,
            pci = %share.pci_bus_id,
            share_gen = share.job_generation,
            active_gen = current_gen,
            "built share for job {} became stale while waiting; dropping locally",
            share.job_id
        );
        if let Ok(mut c) = share_counters.lock() {
            c.record_stale_dropped();
        }
        emit_share_outcome(
            share_outcome_tx,
            ShareOutcomeEvent {
                req_id: None,
                pci_bus_id: share.pci_bus_id,
                job_id: share.job_id,
                job_generation: share.job_generation,
                outcome: ShareOutcome::StaleDroppedLocal,
            },
        );
        return Ok(());
    }

    if config.dry_run {
        info!(job_id = %share.job_id, "[dry-run] verified share for job {}", share.job_id);
        return Ok(());
    }

    let encoded_proof = match encode_plain_proof(&share.plain_proof, dialect.proof_encoding()) {
        Ok(b64) => b64,
        Err(e) => {
            warn!(job_id = %share.job_id, error = %e, "failed to encode PlainProof; dropping share");
            return Ok(());
        }
    };

    let req_id = next_req_id.fetch_add(1, Ordering::Relaxed);
    let frame = match dialect {
        StratumDialect::V2(_) => {
            encode_submit_v2(req_id, &share.job_id, &encoded_proof, share.reported_hs)
        }
        StratumDialect::LegacyV1 => {
            encode_submit_v1(req_id, effective_wallet, &share.job_id, &encoded_proof)
        }
    };

    if is_stale {
        if let Ok(mut c) = share_counters.lock() {
            c.record_stale_submitted();
        }
    }

    // Record before write so partial flush is still treated as outcome-unknown / no-replay.
    inflight_pci.insert(req_id, share.pci_bus_id.clone());
    unacked.insert(
        req_id,
        UnackedEntry {
            pci_bus_id: share.pci_bus_id,
            job_id: share.job_id,
            job_generation: share.job_generation,
            submitted_at: Instant::now(),
        },
    );

    write_frame_with_stall(writer, frame.as_bytes(), write_timeout).await
}

async fn write_frame_with_stall<W: AsyncWrite + Unpin>(
    writer: &mut W,
    bytes: &[u8],
    stall_timeout: Duration,
) -> Result<(), ShareWriterExit> {
    let res = timeout(stall_timeout, async {
        writer.write_all(bytes).await?;
        writer.flush().await
    })
    .await;

    match res {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(ShareWriterExit::IoError(e.to_string())),
        Err(_) => {
            error!(
                timeout_secs = stall_timeout.as_secs(),
                "Pearl transport made no write progress for {}s",
                stall_timeout.as_secs()
            );
            Err(ShareWriterExit::WriteStall)
        }
    }
}

fn emit_share_outcome(
    tx: Option<&broadcast::Sender<ShareOutcomeEvent>>,
    event: ShareOutcomeEvent,
) {
    if let Some(sender) = tx {
        let _ = sender.send(event);
    }
}

fn log_no_replay(
    unacked: &mut BTreeMap<u64, UnackedEntry>,
    inflight_pci: &mut HashMap<u64, PciBusId>,
    tx: Option<&broadcast::Sender<ShareOutcomeEvent>>,
) {
    let remaining = unacked.len();
    if remaining > 0 {
        warn!(
            remaining,
            "outcome unknown for {remaining} submitted share(s); closing old connection without replay"
        );
        for (req_id, entry) in std::mem::take(unacked) {
            inflight_pci.remove(&req_id);
            emit_share_outcome(
                tx,
                ShareOutcomeEvent {
                    req_id: Some(req_id),
                    pci_bus_id: entry.pci_bus_id,
                    job_id: entry.job_id,
                    job_generation: entry.job_generation,
                    outcome: ShareOutcome::AbortedNoReplay,
                },
            );
        }
    }
    inflight_pci.clear();
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::Pin;
    use std::task::{Context, Poll};
    use tominer_core::protocol::{MatrixMerkleProof, MerkleProof, PlainProof, ProofEncoding};

    fn test_share() -> VerifiedShare {
        let mp = MerkleProof {
            leaf_data: vec![[0xAB; 1024]],
            leaf_indices: vec![0],
            total_leaves: 2,
            root: [0x11; 32],
            siblings: vec![[0x22; 32]],
        };
        VerifiedShare {
            pci_bus_id: PciBusId::parse("0000:01:00.0").unwrap(),
            job_id: "j1".to_string(),
            job_generation: 1,
            plain_proof: PlainProof {
                m: 129,
                n: 256,
                k: 2048,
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
            reported_hs: 100.0,
        }
    }

    struct PendingWriteSink;

    impl AsyncWrite for PendingWriteSink {
        fn poll_write(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            _buf: &[u8],
        ) -> Poll<std::io::Result<usize>> {
            Poll::Pending
        }

        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            Poll::Pending
        }

        fn poll_shutdown(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<std::io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[tokio::test]
    async fn drain_deadline_fires_promptly_despite_long_unack_tick() {
        let (client_io, _server_io) = tokio::io::duplex(64 * 1024);
        let cfg = ShareWriterConfig {
            unack_warn_secs: 300, // unack_tick period = 10 s
            write_stall_timeout: Duration::from_secs(20),
            ..ShareWriterConfig::default()
        };
        let (handle, task) = spawn_share_writer(
            client_io,
            StratumDialect::V2(ProofEncoding::Raw),
            "wallet".to_string(),
            Arc::new(AtomicU64::new(1)),
            Arc::new(AtomicU64::new(10)),
            Arc::new(Mutex::new(ShareCounters::default())),
            cfg,
        );

        // Submit 1 share and never ACK it so `unacked` is non-empty.
        handle.try_send_share(test_share()).unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;

        let started = Instant::now();
        handle.trigger_drain(Duration::from_millis(180));
        let exit = tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("drain must not wait for 10 s unack_tick")
            .unwrap();
        let elapsed = started.elapsed();

        assert_eq!(exit, ShareWriterExit::Drained);
        assert!(
            elapsed < Duration::from_secs(1),
            "drain took {elapsed:?}, expected ~180 ms (not 10 s unack_tick)"
        );
    }

    #[tokio::test]
    async fn drain_clamps_stalled_flush_writes_to_remaining_budget() {
        let cfg = ShareWriterConfig {
            unack_warn_secs: 300,
            write_stall_timeout: Duration::from_secs(20),
            ..ShareWriterConfig::default()
        };
        let (handle, task) = spawn_share_writer(
            PendingWriteSink,
            StratumDialect::V2(ProofEncoding::Raw),
            "wallet".to_string(),
            Arc::new(AtomicU64::new(1)),
            Arc::new(AtomicU64::new(10)),
            Arc::new(Mutex::new(ShareCounters::default())),
            cfg,
        );

        // Queue a control frame and trigger drain simultaneously so drain must clamp
        // write timeout to remaining budget (~150 ms), not full 20 s write_stall_timeout.
        let started = Instant::now();
        handle.trigger_drain(Duration::from_millis(150));
        handle.try_send_share(test_share()).ok();
        let exit = tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("clamped drain write must not block for 20 s")
            .unwrap();
        let elapsed = started.elapsed();

        assert_eq!(exit, ShareWriterExit::Drained);
        assert!(
            elapsed < Duration::from_secs(1),
            "clamped drain flush took {elapsed:?}"
        );
    }
}
