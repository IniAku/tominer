//! Multi-pool priority failover engine, jittered exponential backoff, `--main-pool-reconnect`
//! primary probing, live pool switching (`l`/`h` + `/control/pool`), and `--schedule` coordination.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use rand::Rng;
use serde_json::Value;
use thiserror::Error;
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tominer_core::config::ResolvedConfig;
use tominer_core::protocol::{ActiveJob, PoolIdentity, PoolUri, VerifiedShare};
use tominer_core::share_lifecycle::{ShareCounters, UNACK_WARN_SECS};
use tominer_core::types::PoolRuntimeSnapshot;
use tracing::{debug, info, warn};

use crate::codec::DEFAULT_AGENT;
use crate::net::{Connector, ConnectorConfig, NetError};
use crate::session::{
    authorize_stream, run_authorized_session, AuthorizedStream, ChallengeSolver,
    CpuBlake3ChallengeSolver, SessionConfig, SessionContext, SessionExitReason,
    DEFAULT_AUTH_TIMEOUT, DEFAULT_JOB_TIMEOUT, DEFAULT_KEEPALIVE_INTERVAL, DEFAULT_STATS_INTERVAL,
};
use crate::share_writer::{
    ShareOutcomeEvent, ShareWriterConfig, ShareWriterHandle, StratumDialect,
    DEFAULT_CONTROL_CAPACITY, DEFAULT_MAX_NO_SUBMIT_RESPONSES, DEFAULT_MAX_REJECTS,
    DEFAULT_SHARE_CAPACITY, DEFAULT_WRITE_STALL_TIMEOUT,
};

/// Default backoff ceiling (`60 s`).
pub const DEFAULT_MAX_BACKOFF: Duration = Duration::from_secs(60);

/// Default drain timeout for graceful pool switch or schedule-off (`5 s`).
pub const DEFAULT_SWITCH_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Minimum sustained healthy session uptime (`60 s`) before resetting `consecutive_failures`
/// on a session without an accepted share.
pub const HEALTHY_SESSION_MIN_UPTIME: Duration = Duration::from_secs(60);

/// Errors returned by [`PoolManager`] / [`PoolManagerHandle`].
#[derive(Debug, Error)]
pub enum PoolManagerError {
    #[error("at least one pool URI is required")]
    NoPoolsConfigured,

    #[error("pool index {index} out of range (configured pools: {count})")]
    InvalidPoolIndex { index: usize, count: usize },

    #[error("transport connector configuration error: {0}")]
    Connector(#[from] NetError),

    #[error("no active Stratum session available for share submission")]
    NoActiveSession,

    #[error("failed to enqueue share: {0}")]
    SubmitFailed(String),
}

/// Live pool-switching command emitted by `l`/`h` hotkeys or `POST /control/pool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolSwitchCommand {
    Index(usize),
    Next,
    Prev,
}

/// Full configuration for [`PoolManager`].
#[derive(Debug, Clone)]
pub struct PoolManagerConfig {
    pub pools: Vec<PoolUri>,
    pub identity: PoolIdentity,
    pub password: String,
    pub agent: String,
    pub legacy_auth: bool,
    pub job_timeout: Duration,
    pub keepalive: bool,
    pub keepalive_interval: Duration,
    pub send_stales: bool,
    pub dry_run: bool,
    pub give_up_limit: u32,
    pub retry_time: Duration,
    pub max_backoff: Duration,
    pub main_pool_reconnect: Duration,
    pub report_stats: bool,
    pub stats_interval: Duration,
    pub auth_timeout: Duration,
    pub write_stall_timeout: Duration,
    pub unack_warn_secs: u64,
    pub max_no_submit_responses: u32,
    pub max_rejects: u32,
    pub max_difficulty: Option<f64>,
    pub diff_factor: Option<f64>,
    pub connector: ConnectorConfig,
}

impl PoolManagerConfig {
    /// Constructs a [`PoolManagerConfig`] directly from a validated [`ResolvedConfig`].
    pub fn from_resolved(cfg: &ResolvedConfig) -> Self {
        Self {
            pools: cfg.pools.clone(),
            identity: cfg.identity.clone(),
            password: cfg.password.clone(),
            agent: DEFAULT_AGENT.to_string(),
            legacy_auth: cfg.legacy_auth,
            job_timeout: Duration::from_secs(cfg.job_timeout_secs),
            keepalive: cfg.keepalive,
            keepalive_interval: DEFAULT_KEEPALIVE_INTERVAL,
            send_stales: cfg.send_stales,
            dry_run: cfg.dry_run,
            give_up_limit: cfg.give_up_limit,
            retry_time: Duration::from_secs(cfg.retry_time_secs),
            max_backoff: DEFAULT_MAX_BACKOFF,
            main_pool_reconnect: Duration::from_secs(cfg.main_pool_reconnect_secs),
            report_stats: cfg.report_stats,
            stats_interval: DEFAULT_STATS_INTERVAL,
            auth_timeout: DEFAULT_AUTH_TIMEOUT,
            write_stall_timeout: DEFAULT_WRITE_STALL_TIMEOUT,
            unack_warn_secs: UNACK_WARN_SECS,
            max_no_submit_responses: DEFAULT_MAX_NO_SUBMIT_RESPONSES,
            max_rejects: cfg.max_rejects,
            max_difficulty: cfg.max_difficulty,
            diff_factor: cfg.diff_factor,
            connector: ConnectorConfig {
                proxy: cfg.proxy.clone(),
                doh_mode: cfg.dns_over_https,
                doh_urls: cfg.doh_urls.clone(),
                ..ConnectorConfig::default()
            },
        }
    }

    /// Creates a minimal config for tests or programmatic wiring with sane production defaults.
    pub fn new(pools: Vec<PoolUri>, identity: PoolIdentity, password: impl Into<String>) -> Self {
        Self {
            pools,
            identity,
            password: password.into(),
            agent: DEFAULT_AGENT.to_string(),
            legacy_auth: false,
            job_timeout: DEFAULT_JOB_TIMEOUT,
            keepalive: false,
            keepalive_interval: DEFAULT_KEEPALIVE_INTERVAL,
            send_stales: false,
            dry_run: false,
            give_up_limit: 3,
            retry_time: Duration::from_secs(5),
            max_backoff: DEFAULT_MAX_BACKOFF,
            main_pool_reconnect: Duration::from_secs(600),
            report_stats: false,
            stats_interval: DEFAULT_STATS_INTERVAL,
            auth_timeout: DEFAULT_AUTH_TIMEOUT,
            write_stall_timeout: DEFAULT_WRITE_STALL_TIMEOUT,
            unack_warn_secs: UNACK_WARN_SECS,
            max_no_submit_responses: DEFAULT_MAX_NO_SUBMIT_RESPONSES,
            max_rejects: DEFAULT_MAX_REJECTS,
            max_difficulty: None,
            diff_factor: None,
            connector: ConnectorConfig::default(),
        }
    }

    fn session_config(&self, preferred_dialect: Option<StratumDialect>) -> SessionConfig {
        SessionConfig {
            identity: self.identity.clone(),
            password: self.password.clone(),
            agent: self.agent.clone(),
            legacy_auth: self.legacy_auth,
            preferred_dialect,
            job_timeout: self.job_timeout,
            keepalive: self.keepalive,
            keepalive_interval: self.keepalive_interval,
            report_stats: self.report_stats,
            stats_interval: self.stats_interval,
            auth_timeout: self.auth_timeout,
            max_difficulty: self.max_difficulty,
            diff_factor: self.diff_factor,
            share_writer: ShareWriterConfig {
                control_capacity: DEFAULT_CONTROL_CAPACITY,
                share_capacity: DEFAULT_SHARE_CAPACITY,
                write_stall_timeout: self.write_stall_timeout,
                unack_warn_secs: self.unack_warn_secs,
                max_no_submit_responses: self.max_no_submit_responses,
                max_rejects: self.max_rejects,
                send_stales: self.send_stales,
                dry_run: self.dry_run,
            },
        }
    }
}

enum ManagerCommand {
    SwitchPool(usize),
    Shutdown(Duration),
}

/// Cloneable control & observation handle for a running [`PoolManager`].
#[derive(Clone)]
pub struct PoolManagerHandle {
    pools: Arc<Vec<PoolUri>>,
    runtime_snapshot: Arc<ArcSwap<PoolRuntimeSnapshot>>,
    job_rx: watch::Receiver<Option<ActiveJob>>,
    share_counters: Arc<Mutex<ShareCounters>>,
    active_writer: Arc<Mutex<Option<ShareWriterHandle>>>,
    cmd_tx: mpsc::UnboundedSender<ManagerCommand>,
    scheduled_off_tx: Arc<watch::Sender<bool>>,
    paused_tx: Arc<watch::Sender<bool>>,
    stats_payload: Arc<Mutex<Value>>,
    share_outcome_tx: broadcast::Sender<ShareOutcomeEvent>,
}

impl PoolManagerHandle {
    /// Subscribes to exact `req_id`-attributed `(PciBusId, ShareOutcome)` events emitted by
    /// `share_writer`.
    pub fn subscribe_share_outcomes(&self) -> broadcast::Receiver<ShareOutcomeEvent> {
        self.share_outcome_tx.subscribe()
    }

    /// Shared lock-free pool runtime snapshot for `GET /summary` and `GET /control/state`.
    pub fn runtime_snapshot(&self) -> Arc<ArcSwap<PoolRuntimeSnapshot>> {
        Arc::clone(&self.runtime_snapshot)
    }

    /// Subscribe to validated `ActiveJob` broadcasts.
    pub fn job_receiver(&self) -> watch::Receiver<Option<ActiveJob>> {
        self.job_rx.clone()
    }

    /// Returns a snapshot of cumulative share counters.
    pub fn share_counters(&self) -> ShareCounters {
        self.share_counters
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Shared handle to cumulative share counters.
    pub fn share_counters_arc(&self) -> Arc<Mutex<ShareCounters>> {
        Arc::clone(&self.share_counters)
    }

    /// Non-blocking submission of a CPU `pow_ref`-verified share into the active `share_writer`.
    pub fn submit_share(&self, share: VerifiedShare) -> Result<(), PoolManagerError> {
        let writer = self
            .active_writer
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .ok_or(PoolManagerError::NoActiveSession)?;
        writer
            .try_send_share(share)
            .map_err(PoolManagerError::SubmitFailed)
    }

    /// Switches the active pool synchronously in [`PoolRuntimeSnapshot`] (eliminating any
    /// `/summary` vs `/control/state` race) and triggers async drain + reconnect.
    pub fn switch_pool(
        &self,
        cmd: PoolSwitchCommand,
    ) -> Result<PoolRuntimeSnapshot, PoolManagerError> {
        let count = self.pools.len();
        if count == 0 {
            return Err(PoolManagerError::NoPoolsConfigured);
        }

        let current = self.runtime_snapshot.load();
        let target = match cmd {
            PoolSwitchCommand::Index(idx) => {
                if idx >= count {
                    return Err(PoolManagerError::InvalidPoolIndex { index: idx, count });
                }
                idx
            }
            PoolSwitchCommand::Next => (current.index + 1) % count,
            PoolSwitchCommand::Prev => (current.index + count - 1) % count,
        };

        let mut next = (**current).clone();
        next.index = target;
        next.url = self.pools[target].display_url();
        next.connected = false;
        next.difficulty = None;
        next.ping_ms = None;
        self.runtime_snapshot.store(Arc::new(next.clone()));

        let _ = self.cmd_tx.send(ManagerCommand::SwitchPool(target));
        Ok(next)
    }

    /// Notifies `PoolManager` whether all GPUs are currently scheduled off (`--schedule`).
    ///
    /// On `false -> true`, drains and drops the pool socket (`IdleScheduleOff`).
    /// On `true -> false`, reconnects immediately.
    pub fn set_all_gpus_scheduled_off(&self, off: bool) {
        let _ = self.scheduled_off_tx.send(off);
    }

    /// Notifies `PoolManager` whether all GPUs are paused (`thermal | schedule | api`).
    ///
    /// Suspends `--job-timeout` while all GPUs are paused.
    pub fn set_all_gpus_paused(&self, paused: bool) {
        let _ = self.paused_tx.send(paused);
    }

    /// Updates the JSON payload transmitted by opt-in `--report-stats` (`mining.stats`).
    pub fn set_stats_payload(&self, stats: Value) {
        if let Ok(mut guard) = self.stats_payload.lock() {
            *guard = stats;
        }
    }

    /// Initiates graceful shutdown, draining queued/in-flight shares up to `drain_timeout`
    /// (`30 s` for `exit 70`, `5 s` for `exit 72`).
    pub fn shutdown(&self, drain_timeout: Duration) {
        let _ = self.cmd_tx.send(ManagerCommand::Shutdown(drain_timeout));
    }
}

/// Multi-pool Stratum supervisor task.
pub struct PoolManager;

impl PoolManager {
    /// Spawns [`PoolManager`] with the default [`CpuBlake3ChallengeSolver`].
    pub fn spawn(
        config: PoolManagerConfig,
    ) -> Result<(PoolManagerHandle, tokio::task::JoinHandle<()>), PoolManagerError> {
        Self::spawn_with_solver(config, Arc::new(CpuBlake3ChallengeSolver))
    }

    /// Spawns [`PoolManager`] with a custom [`ChallengeSolver`] (e.g., GPU BLAKE3 solver in `tominer-daemon`).
    pub fn spawn_with_solver(
        config: PoolManagerConfig,
        challenge_solver: Arc<dyn ChallengeSolver>,
    ) -> Result<(PoolManagerHandle, tokio::task::JoinHandle<()>), PoolManagerError> {
        if config.pools.is_empty() {
            return Err(PoolManagerError::NoPoolsConfigured);
        }

        let connector = Connector::new(config.connector.clone())?;
        let pool_urls: Vec<String> = config.pools.iter().map(PoolUri::display_url).collect();

        let initial_snapshot = PoolRuntimeSnapshot {
            url: pool_urls[0].clone(),
            ping_ms: None,
            difficulty: None,
            connected: false,
            user: config.identity.raw_user.clone(),
            wallet: config.identity.raw_user.clone(),
            worker: config
                .identity
                .raw_worker
                .clone()
                .unwrap_or_default(),
            index: 0,
            pools: pool_urls,
        };

        let runtime_snapshot = Arc::new(ArcSwap::from_pointee(initial_snapshot));
        let (job_tx, job_rx) = watch::channel(None);
        let share_counters = Arc::new(Mutex::new(ShareCounters::default()));
        let active_writer = Arc::new(Mutex::new(None));
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (scheduled_off_tx, scheduled_off_rx) = watch::channel(false);
        let (paused_tx, paused_rx) = watch::channel(false);
        let stats_payload = Arc::new(Mutex::new(Value::Object(Default::default())));
        let (share_outcome_tx, _) = broadcast::channel(256);

        let handle = PoolManagerHandle {
            pools: Arc::new(config.pools.clone()),
            runtime_snapshot: Arc::clone(&runtime_snapshot),
            job_rx,
            share_counters: Arc::clone(&share_counters),
            active_writer: Arc::clone(&active_writer),
            cmd_tx,
            scheduled_off_tx: Arc::new(scheduled_off_tx),
            paused_tx: Arc::new(paused_tx),
            stats_payload: Arc::clone(&stats_payload),
            share_outcome_tx: share_outcome_tx.clone(),
        };

        let ctx = Arc::new(SessionContext {
            runtime_snapshot,
            job_tx,
            job_gen_counter: Arc::new(AtomicU64::new(0)),
            share_counters,
            active_writer,
            all_gpus_paused_rx: paused_rx,
            stats_payload,
            challenge_solver,
            share_outcome_tx,
        });

        let task = tokio::spawn(run_pool_manager(
            config,
            connector,
            ctx,
            cmd_rx,
            scheduled_off_rx,
        ));

        Ok((handle, task))
    }
}

async fn run_pool_manager(
    config: PoolManagerConfig,
    connector: Connector,
    ctx: Arc<SessionContext>,
    mut cmd_rx: mpsc::UnboundedReceiver<ManagerCommand>,
    mut scheduled_off_rx: watch::Receiver<bool>,
) {
    let pool_count = config.pools.len();
    let mut active_idx: usize = 0;
    let mut consecutive_failures: u32 = 0;
    let mut preferred_dialects: Vec<Option<StratumDialect>> = vec![None; pool_count];
    let mut promoted_primary: Option<AuthorizedStream> = None;
    let mut backup_entered_at: Option<Instant> = None;

    loop {
        // 1. Honor IdleScheduleOff before attempting any outbound connection.
        if *scheduled_off_rx.borrow() {
            let off_since = Instant::now();
            info!("schedule: all GPUs scheduled-off — idling without pool connection");
            let _ = ctx.job_tx.send(None);
            set_snapshot_pool(&ctx.runtime_snapshot, active_idx, &config.pools[active_idx], false);

            loop {
                tokio::select! {
                    changed = scheduled_off_rx.changed() => {
                        if changed.is_err() {
                            return;
                        }
                        if !*scheduled_off_rx.borrow() {
                            if !config.main_pool_reconnect.is_zero()
                                && off_since.elapsed() >= config.main_pool_reconnect
                            {
                                active_idx = 0;
                            }
                            info!(pool = %config.pools[active_idx], "schedule: active window resumed — reconnecting");
                            break;
                        }
                    }
                    cmd = cmd_rx.recv() => {
                        match cmd {
                            Some(ManagerCommand::SwitchPool(idx)) => {
                                active_idx = idx;
                                consecutive_failures = 0;
                            }
                            Some(ManagerCommand::Shutdown(_)) | None => return,
                        }
                    }
                }
            }
        }

        // 2. Obtain an authorized stream (either promoted from primary probe or freshly connected).
        let auth_stream = if let Some(promoted) = promoted_primary.take() {
            active_idx = 0;
            consecutive_failures = 0;
            backup_entered_at = None;
            set_snapshot_pool(&ctx.runtime_snapshot, 0, &config.pools[0], false);
            promoted
        } else {
            let pool_uri = &config.pools[active_idx];
            set_snapshot_pool(&ctx.runtime_snapshot, active_idx, pool_uri, false);
            let sess_cfg = config.session_config(preferred_dialects[active_idx]);

            let connect_res = tokio::select! {
                res = connect_and_authorize(&connector, pool_uri, &sess_cfg) => Some(res),
                cmd = cmd_rx.recv() => {
                    match cmd {
                        Some(ManagerCommand::SwitchPool(idx)) => {
                            active_idx = idx;
                            consecutive_failures = 0;
                            backup_entered_at = if idx > 0 { Some(Instant::now()) } else { None };
                            continue;
                        }
                        Some(ManagerCommand::Shutdown(_)) | None => return,
                    }
                }
                Ok(()) = scheduled_off_rx.changed() => {
                    if *scheduled_off_rx.borrow() {
                        continue;
                    }
                    None
                }
            };

            let Some(res) = connect_res else {
                continue;
            };

            match res {
                Ok(auth) => {
                    // Do NOT reset `consecutive_failures` here: only sustained healthy session
                    // uptime (>= 60 s) or an accepted share resets the failure counter so a pool
                    // that accepts `mining.authorize` and immediately stalls/drops still fails over.
                    if auth.dialect == StratumDialect::LegacyV1 {
                        preferred_dialects[active_idx] = Some(StratumDialect::LegacyV1);
                    }
                    if active_idx > 0 && backup_entered_at.is_none() {
                        backup_entered_at = Some(Instant::now());
                    }
                    auth
                }
                Err(err_msg) => {
                    warn!(
                        pool = %pool_uri,
                        attempt = consecutive_failures + 1,
                        error = %err_msg,
                        "pool connect/authorize failed"
                    );
                    consecutive_failures = consecutive_failures.saturating_add(1);

                    if config.give_up_limit > 0
                        && consecutive_failures >= config.give_up_limit
                        && pool_count > 1
                    {
                        active_idx = (active_idx + 1) % pool_count;
                        consecutive_failures = 0;
                        backup_entered_at = if active_idx > 0 {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        info!(
                            index = active_idx,
                            url = %config.pools[active_idx],
                            "switching to failover pool [{}] {}",
                            active_idx,
                            config.pools[active_idx]
                        );
                        set_snapshot_pool(
                            &ctx.runtime_snapshot,
                            active_idx,
                            &config.pools[active_idx],
                            false,
                        );
                        continue;
                    }

                    let delay = compute_jittered_backoff(
                        config.retry_time,
                        config.max_backoff,
                        consecutive_failures.saturating_sub(1),
                    );
                    debug!(delay_ms = delay.as_millis(), "waiting before pool reconnect");

                    tokio::select! {
                        _ = tokio::time::sleep(delay) => {}
                        cmd = cmd_rx.recv() => {
                            match cmd {
                                Some(ManagerCommand::SwitchPool(idx)) => {
                                    active_idx = idx;
                                    consecutive_failures = 0;
                                    backup_entered_at = if idx > 0 { Some(Instant::now()) } else { None };
                                }
                                Some(ManagerCommand::Shutdown(_)) | None => return,
                            }
                        }
                        Ok(()) = scheduled_off_rx.changed() => {}
                    }
                    continue;
                }
            }
        };

        // 3. Run the active session while listening for switch/shutdown/schedule-off/main-pool-probe.
        let sess_cfg = config.session_config(preferred_dialects[active_idx]);
        let session_started_at = Instant::now();
        let accepted_before = ctx
            .share_counters
            .lock()
            .map(|c| c.accepted)
            .unwrap_or(0);
        let job_gen_before = ctx.job_gen_counter.load(Ordering::Acquire);
        let (drain_tx, drain_rx) = oneshot::channel();
        let mut session_task = tokio::spawn(run_authorized_session(
            auth_stream,
            sess_cfg,
            Arc::clone(&ctx),
            drain_rx,
        ));

        let mut drain_tx_opt = Some(drain_tx);
        let mut shutdown_requested = false;
        let mut switched_to: Option<usize> = None;

        // Background primary-pool probe state (only active when on backup pool and interval > 0).
        let probe_enabled = active_idx > 0 && !config.main_pool_reconnect.is_zero();
        let mut next_probe_at = Instant::now() + config.main_pool_reconnect;
        let mut probe_task: Option<tokio::task::JoinHandle<Result<AuthorizedStream, String>>> =
            None;

        let outcome = loop {
            let should_sleep_probe = probe_enabled && probe_task.is_none();
            let probe_sleep = async {
                if should_sleep_probe {
                    tokio::time::sleep_until(tokio::time::Instant::from_std(next_probe_at)).await;
                } else {
                    std::future::pending::<()>().await;
                }
            };

            let probe_join = async {
                if let Some(ref mut handle) = probe_task {
                    handle.await
                } else {
                    std::future::pending().await
                }
            };

            tokio::select! {
                res = &mut session_task => {
                    break res.ok();
                }
                cmd = cmd_rx.recv() => {
                    match cmd {
                        Some(ManagerCommand::SwitchPool(idx)) => {
                            switched_to = Some(idx);
                            if let Some(tx) = drain_tx_opt.take() {
                                let _ = tx.send(DEFAULT_SWITCH_DRAIN_TIMEOUT);
                            }
                        }
                        Some(ManagerCommand::Shutdown(dur)) => {
                            shutdown_requested = true;
                            if let Some(tx) = drain_tx_opt.take() {
                                let _ = tx.send(dur);
                            }
                        }
                        None => {
                            shutdown_requested = true;
                            if let Some(tx) = drain_tx_opt.take() {
                                let _ = tx.send(Duration::ZERO);
                            }
                        }
                    }
                }
                Ok(()) = scheduled_off_rx.changed() => {
                    if *scheduled_off_rx.borrow() {
                        info!("schedule: all GPUs scheduled-off — dropping pool connection");
                        if let Some(tx) = drain_tx_opt.take() {
                            let _ = tx.send(DEFAULT_SWITCH_DRAIN_TIMEOUT);
                        }
                    }
                }
                _ = probe_sleep => {
                    let probe_connector = connector.clone();
                    let primary_uri = config.pools[0].clone();
                    let primary_cfg = config.session_config(preferred_dialects[0]);
                    debug!(pool = %primary_uri, "probing primary pool for --main-pool-reconnect");
                    probe_task = Some(tokio::spawn(async move {
                        connect_and_authorize(&probe_connector, &primary_uri, &primary_cfg).await
                    }));
                }
                probe_res = probe_join => {
                    probe_task = None;
                    match probe_res {
                        Ok(Ok(primary_auth)) => {
                            info!(
                                pool = %config.pools[0],
                                "primary pool recovered; draining backup and switching back to pools[0]"
                            );
                            promoted_primary = Some(primary_auth);
                            if let Some(tx) = drain_tx_opt.take() {
                                let _ = tx.send(DEFAULT_SWITCH_DRAIN_TIMEOUT);
                            }
                        }
                        Ok(Err(e)) => {
                            debug!(error = %e, "primary pool probe failed; remaining on backup pool");
                            next_probe_at = Instant::now() + config.main_pool_reconnect;
                        }
                        Err(e) => {
                            debug!(error = %e, "primary pool probe task failed");
                            next_probe_at = Instant::now() + config.main_pool_reconnect;
                        }
                    }
                }
            }
        };

        if let Some(pt) = probe_task {
            pt.abort();
        }

        if shutdown_requested {
            return;
        }

        if let Some(target_idx) = switched_to {
            active_idx = target_idx;
            consecutive_failures = 0;
            backup_entered_at = if target_idx > 0 {
                Some(Instant::now())
            } else {
                None
            };
            promoted_primary = None;
            continue;
        }

        if promoted_primary.is_some() {
            continue;
        }

        if *scheduled_off_rx.borrow() {
            continue;
        }

        // Unexpected disconnect / timeout / write stall -> health check, backoff & failover logic.
        let session_uptime = session_started_at.elapsed();
        let accepted_after = ctx
            .share_counters
            .lock()
            .map(|c| c.accepted)
            .unwrap_or(accepted_before);
        let accepted_delta = accepted_after.saturating_sub(accepted_before);
        let received_valid_job = ctx.job_gen_counter.load(Ordering::Acquire) > job_gen_before;

        if is_healthy_session(
            session_uptime,
            outcome.as_ref().map(|o| &o.reason),
            config.job_timeout,
            config.write_stall_timeout,
            accepted_delta,
            received_valid_job,
        ) {
            consecutive_failures = 0;
        }

        if let Some(out) = outcome {
            if let Some(StratumDialect::LegacyV1) = out.dialect {
                preferred_dialects[active_idx] = Some(StratumDialect::LegacyV1);
            }
            match out.reason {
                SessionExitReason::Drained => continue,
                SessionExitReason::MaxRejectsExceeded
                | SessionExitReason::MaxDifficultyExceeded { .. } => {
                    warn!(
                        pool = %config.pools[active_idx],
                        reason = ?out.reason,
                        "Stratum QoL guard triggered; failing over"
                    );
                    if pool_count > 1 {
                        active_idx = (active_idx + 1) % pool_count;
                        consecutive_failures = 0;
                        backup_entered_at = if active_idx > 0 {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        set_snapshot_pool(
                            &ctx.runtime_snapshot,
                            active_idx,
                            &config.pools[active_idx],
                            false,
                        );
                        continue;
                    }
                    consecutive_failures = consecutive_failures.saturating_add(1);
                }
                other => {
                    consecutive_failures = consecutive_failures.saturating_add(1);
                    warn!(
                        pool = %config.pools[active_idx],
                        reason = ?other,
                        consecutive_failures,
                        give_up_limit = config.give_up_limit,
                        "Stratum session ended unexpectedly; scheduling reconnect"
                    );
                    if config.give_up_limit > 0
                        && consecutive_failures >= config.give_up_limit
                        && pool_count > 1
                    {
                        active_idx = (active_idx + 1) % pool_count;
                        consecutive_failures = 0;
                        backup_entered_at = if active_idx > 0 {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        info!(
                            index = active_idx,
                            url = %config.pools[active_idx],
                            "switching to failover pool [{}] {} after post-auth session failures",
                            active_idx,
                            config.pools[active_idx]
                        );
                        set_snapshot_pool(
                            &ctx.runtime_snapshot,
                            active_idx,
                            &config.pools[active_idx],
                            false,
                        );
                        continue;
                    }
                }
            }
        } else {
            consecutive_failures = consecutive_failures.saturating_add(1);
            if config.give_up_limit > 0
                && consecutive_failures >= config.give_up_limit
                && pool_count > 1
            {
                active_idx = (active_idx + 1) % pool_count;
                consecutive_failures = 0;
                backup_entered_at = if active_idx > 0 {
                    Some(Instant::now())
                } else {
                    None
                };
                info!(
                    index = active_idx,
                    url = %config.pools[active_idx],
                    "switching to failover pool [{}] {} after session task failure",
                    active_idx,
                    config.pools[active_idx]
                );
                set_snapshot_pool(
                    &ctx.runtime_snapshot,
                    active_idx,
                    &config.pools[active_idx],
                    false,
                );
                continue;
            }
        }

        let delay = compute_jittered_backoff(
            config.retry_time,
            config.max_backoff,
            consecutive_failures.saturating_sub(1),
        );
        tokio::select! {
            _ = tokio::time::sleep(delay) => {}
            cmd = cmd_rx.recv() => {
                match cmd {
                    Some(ManagerCommand::SwitchPool(idx)) => {
                        active_idx = idx;
                        consecutive_failures = 0;
                        backup_entered_at = if idx > 0 {
                            Some(Instant::now())
                        } else {
                            None
                        };
                    }
                    Some(ManagerCommand::Shutdown(_)) | None => return,
                }
            }
            Ok(()) = scheduled_off_rx.changed() => {}
        }
    }
}

fn is_healthy_session(
    uptime: Duration,
    reason: Option<&SessionExitReason>,
    job_timeout: Duration,
    write_stall_timeout: Duration,
    accepted_delta: u64,
    received_valid_job: bool,
) -> bool {
    if accepted_delta > 0 {
        return true;
    }
    if !received_valid_job {
        return false;
    }
    let effective_uptime = match reason {
        Some(SessionExitReason::JobTimeout) => uptime.saturating_sub(job_timeout),
        Some(SessionExitReason::WriteStall) => uptime.saturating_sub(write_stall_timeout),
        _ => uptime,
    };
    effective_uptime >= HEALTHY_SESSION_MIN_UPTIME
}

async fn connect_and_authorize(
    connector: &Connector,
    uri: &PoolUri,
    sess_cfg: &SessionConfig,
) -> Result<AuthorizedStream, String> {
    let stream = connector
        .connect_pool(uri)
        .await
        .map_err(|e| e.to_string())?;
    authorize_stream(stream, sess_cfg)
        .await
        .map_err(|e| format!("{e:?}"))
}

/// Computes jittered exponential backoff:
/// `min(max_backoff, base * 2^min(attempt, 4)) * uniform(0.8, 1.2)`.
pub fn compute_jittered_backoff(base: Duration, max_backoff: Duration, attempt: u32) -> Duration {
    let shift = attempt.min(4);
    let factor = 1u64 << shift;
    let base_ms = (base.as_millis() as u64).saturating_mul(factor);
    let max_ms = max_backoff.as_millis() as u64;
    let capped_ms = base_ms.min(max_ms.max(base.as_millis() as u64));
    let jitter: f64 = rand::thread_rng().gen_range(0.8..=1.2);
    let final_ms = ((capped_ms as f64) * jitter).round().max(1.0) as u64;
    Duration::from_millis(final_ms)
}

fn set_snapshot_pool(
    snap: &ArcSwap<PoolRuntimeSnapshot>,
    index: usize,
    uri: &PoolUri,
    connected: bool,
) {
    let mut next = (**snap.load()).clone();
    next.index = index;
    next.url = uri.display_url();
    next.connected = connected;
    if !connected {
        next.difficulty = None;
        next.ping_ms = None;
    }
    snap.store(Arc::new(next));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn healthy_session_requires_accepted_share_or_sustained_valid_job_uptime() {
        let jt = Duration::from_secs(180);
        let wst = Duration::from_secs(20);

        // Accepted share resets failures even on short session.
        assert!(is_healthy_session(
            Duration::from_secs(3),
            Some(&SessionExitReason::Disconnected("drop".into())),
            jt,
            wst,
            1,
            true,
        ));

        // Immediate post-auth drop without accepted share is NOT healthy.
        assert!(!is_healthy_session(
            Duration::from_secs(5),
            Some(&SessionExitReason::Disconnected("drop".into())),
            jt,
            wst,
            0,
            true,
        ));

        // 60 s sustained uptime with valid job -> healthy.
        assert!(is_healthy_session(
            Duration::from_secs(60),
            Some(&SessionExitReason::Disconnected("drop".into())),
            jt,
            wst,
            0,
            true,
        ));

        // Black-hole pool that never sends a valid job is NOT healthy even after 180 s.
        assert!(!is_healthy_session(
            Duration::from_secs(180),
            Some(&SessionExitReason::JobTimeout),
            jt,
            wst,
            0,
            false,
        ));

        // Pool that sends 1 job at t=1 s and then stalls for full 180 s job_timeout is NOT healthy.
        assert!(!is_healthy_session(
            Duration::from_secs(181),
            Some(&SessionExitReason::JobTimeout),
            jt,
            wst,
            0,
            true,
        ));

        // Pool that mined validly for 120 s before hitting 180 s job_timeout WAS healthy.
        assert!(is_healthy_session(
            Duration::from_secs(300),
            Some(&SessionExitReason::JobTimeout),
            jt,
            wst,
            0,
            true,
        ));
    }
}
