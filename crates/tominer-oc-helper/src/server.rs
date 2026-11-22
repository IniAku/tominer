//! Synchronous IPC server for `tominer-oc-helper`.
//!
//! On Linux/Unix, binds a `0o660` Unix domain socket, authenticates every peer
//! via `SO_PEERCRED` against the configured UID/GID allowlist, and enforces a
//! dead-man lease that rolls back all active OC mutations on disconnect, lease
//! expiry, or termination signal.

#[cfg(unix)]
mod unix_impl {
    use std::collections::BTreeMap;
    use std::fs::{self, Permissions};
    use std::io;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use tominer_core::types::PciBusId;
    use tominer_hwmon::{
        read_helper_frame, write_helper_frame, DevicePin, GpuBaselineSnapshot, GpuOcSpec,
        OcBackend, OcController, OcError, OcHelperRequest, OcHelperResponse,
        HELPER_IPC_PROTOCOL_VERSION,
    };

    use crate::{OcHelperConfig, OcHelperError};

    /// Maximum poll slice for `SO_RCVTIMEO` so shutdown signals are observed promptly
    /// even when `lease_duration` is long.
    const READ_POLL_SLICE: Duration = Duration::from_millis(200);

    /// Returns the effective UID of the current process.
    pub fn current_euid() -> u32 {
        // SAFETY: `libc::geteuid()` is always safe to call and has no preconditions.
        unsafe { libc::geteuid() }
    }

    /// Synchronous Unix-socket server hosting an [`OcController`] for `tominer`.
    pub struct OcHelperServer {
        config: OcHelperConfig,
        backend: Arc<dyn OcBackend>,
        listener: UnixListener,
    }

    impl OcHelperServer {
        /// Binds the Unix domain socket at `config.socket_path`, sets `0o660` permissions,
        /// and prepares to accept authenticated clients.
        pub fn bind(
            mut config: OcHelperConfig,
            backend: Arc<dyn OcBackend>,
        ) -> Result<Self, OcHelperError> {
            if config.allow_uids.is_empty() && config.allow_gids.is_empty() {
                config.allow_uids.push(current_euid());
            }
            if config.lease_duration.is_zero() {
                config.lease_duration = Duration::from_secs(tominer_hwmon::HELPER_LEASE_SECS);
            }

            if let Some(parent) = config.socket_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }

            if config.socket_path.exists() {
                fs::remove_file(&config.socket_path)?;
            }

            let listener = UnixListener::bind(&config.socket_path)?;
            fs::set_permissions(&config.socket_path, Permissions::from_mode(0o660))?;
            listener.set_nonblocking(true)?;

            tracing::info!(
                socket = %config.socket_path.display(),
                lease_secs = config.lease_duration.as_secs_f64(),
                allow_uids = ?config.allow_uids,
                allow_gids = ?config.allow_gids,
                "tominer-oc-helper listening"
            );

            Ok(Self {
                config,
                backend,
                listener,
            })
        }

        /// Returns the bound socket path.
        pub fn socket_path(&self) -> &Path {
            &self.config.socket_path
        }

        /// Accepts and serves connections sequentially until `shutdown` becomes `true`.
        pub fn run_until(&self, shutdown: &AtomicBool) {
            while !shutdown.load(Ordering::Acquire) {
                match self.listener.accept() {
                    Ok((stream, _addr)) => {
                        self.handle_connection(stream, shutdown);
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    Err(e) => {
                        tracing::error!("accept error on {}: {e}", self.config.socket_path.display());
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            }
        }

        fn is_authorized(&self, uid: u32, gid: u32) -> bool {
            self.config.allow_uids.contains(&uid) || self.config.allow_gids.contains(&gid)
        }

        fn handle_connection(&self, mut stream: UnixStream, shutdown: &AtomicBool) {
            if let Err(e) = stream.set_nonblocking(false) {
                tracing::warn!("failed to set blocking mode on peer stream: {e}");
                return;
            }

            #[cfg(target_os = "linux")]
            match tominer_hwmon::extract_peer_credentials(&stream) {
                Ok(creds) => {
                    if !self.is_authorized(creds.uid, creds.gid) {
                        tracing::warn!(
                            pid = creds.pid,
                            uid = creds.uid,
                            gid = creds.gid,
                            "rejecting unauthorized oc-helper peer"
                        );
                        return;
                    }
                    tracing::debug!(
                        pid = creds.pid,
                        uid = creds.uid,
                        gid = creds.gid,
                        "accepted authorized oc-helper peer"
                    );
                }
                Err(e) => {
                    tracing::warn!("failed to extract SO_PEERCRED from peer: {e}");
                    return;
                }
            }

            let read_timeout = self.config.lease_duration.min(READ_POLL_SLICE);
            if let Err(e) = stream.set_read_timeout(Some(read_timeout)) {
                tracing::warn!("failed to set read timeout on peer stream: {e}");
                return;
            }

            let mut session =
                SessionState::new(Arc::clone(&self.backend), self.config.state_dir.as_deref());
            let mut last_activity = Instant::now();

            loop {
                if shutdown.load(Ordering::Acquire) {
                    tracing::info!("shutdown requested during active session; rolling back");
                    break;
                }

                match read_helper_frame::<_, OcHelperRequest>(&mut stream) {
                    Ok(req) => {
                        last_activity = Instant::now();
                        let resp = session.handle_request(req);
                        if let Err(e) = write_helper_frame(&mut stream, &resp) {
                            tracing::debug!("failed to write helper response: {e}");
                            break;
                        }
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                    {
                        if shutdown.load(Ordering::Acquire) {
                            tracing::info!("shutdown requested; rolling back active OC");
                            break;
                        }
                        if last_activity.elapsed() >= self.config.lease_duration {
                            tracing::warn!(
                                lease_secs = self.config.lease_duration.as_secs_f64(),
                                "dead-man lease expired; rolling back active OC"
                            );
                            break;
                        }
                    }
                    Err(e) => {
                        tracing::debug!(
                            "client disconnected or sent invalid frame ({e}); rolling back active OC"
                        );
                        break;
                    }
                }
            }

            session.rollback_all();
        }
    }

    impl Drop for OcHelperServer {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.config.socket_path);
        }
    }

    struct SessionState {
        backend: Arc<dyn OcBackend>,
        controller: OcController,
        handshaked: bool,
        pinned_devices: BTreeMap<PciBusId, DevicePin>,
        baselines: BTreeMap<PciBusId, GpuBaselineSnapshot>,
        current_specs: BTreeMap<PciBusId, GpuOcSpec>,
    }

    impl SessionState {
        fn new(backend: Arc<dyn OcBackend>, state_dir: Option<&Path>) -> Self {
            let controller = match state_dir {
                Some(dir) => OcController::with_state_dir(Arc::clone(&backend), dir),
                None => OcController::new(Arc::clone(&backend)),
            };
            Self {
                backend,
                controller,
                handshaked: false,
                pinned_devices: BTreeMap::new(),
                baselines: BTreeMap::new(),
                current_specs: BTreeMap::new(),
            }
        }

        fn handle_request(&mut self, req: OcHelperRequest) -> OcHelperResponse {
            match req {
                OcHelperRequest::Handshake {
                    protocol_version,
                    miner_pid,
                    devices,
                } => {
                    if protocol_version != HELPER_IPC_PROTOCOL_VERSION {
                        return OcHelperResponse::Error {
                            code: "protocol_mismatch".into(),
                            message: format!(
                                "unsupported protocol_version {protocol_version}, expected {HELPER_IPC_PROTOCOL_VERSION}"
                            ),
                        };
                    }
                    self.handshaked = true;
                    self.pinned_devices.clear();
                    for pin in devices {
                        self.pinned_devices.insert(pin.pci_bus_id.clone(), pin);
                    }
                    tracing::info!(
                        miner_pid,
                        pinned_count = self.pinned_devices.len(),
                        "oc-helper handshake complete"
                    );
                    OcHelperResponse::HandshakeAck {
                        protocol_version: HELPER_IPC_PROTOCOL_VERSION,
                        server_pid: std::process::id(),
                    }
                }
                OcHelperRequest::Heartbeat => OcHelperResponse::HeartbeatAck,
                OcHelperRequest::ApplyOc {
                    pci_bus_id,
                    uuid,
                    spec,
                } => {
                    if !self.handshaked {
                        return OcHelperResponse::Error {
                            code: "not_handshaked".into(),
                            message: "handshake required before ApplyOc".into(),
                        };
                    }
                    if let Err(e) = spec.validate() {
                        return oc_error_response(e);
                    }
                    let expected_pin = match self.resolve_pin(&pci_bus_id, uuid) {
                        Ok(pin) => pin,
                        Err(e) => return oc_error_response(e),
                    };
                    match self.controller.apply_pinned(&expected_pin, &spec) {
                        Ok(result) => {
                            if !self.baselines.contains_key(&pci_bus_id) {
                                if let Ok(baseline) = self.backend.capture_baseline(&expected_pin) {
                                    self.baselines.insert(pci_bus_id.clone(), baseline);
                                }
                            }
                            self.current_specs.insert(pci_bus_id, spec);
                            OcHelperResponse::OcApplied { result }
                        }
                        Err(e) => oc_error_response(e),
                    }
                }
                OcHelperRequest::SetFanDuty {
                    pci_bus_id,
                    duty_pct,
                } => {
                    if !self.handshaked {
                        return OcHelperResponse::Error {
                            code: "not_handshaked".into(),
                            message: "handshake required before SetFanDuty".into(),
                        };
                    }
                    if duty_pct > 100 {
                        return oc_error_response(OcError::Validation(format!(
                            "fan duty {duty_pct}% out of range (0..=100)"
                        )));
                    }
                    let expected_pin = match self.resolve_pin(&pci_bus_id, None) {
                        Ok(pin) => pin,
                        Err(e) => return oc_error_response(e),
                    };
                    match self.controller.set_fan_duty_pinned(&expected_pin, duty_pct) {
                        Ok(()) => {
                            if !self.baselines.contains_key(&pci_bus_id) {
                                if let Ok(baseline) = self.backend.capture_baseline(&expected_pin) {
                                    self.baselines.insert(pci_bus_id.clone(), baseline);
                                }
                            }
                            self.current_specs.entry(pci_bus_id).or_default().fan_pct =
                                Some(duty_pct);
                            OcHelperResponse::FanSet
                        }
                        Err(e) => oc_error_response(e),
                    }
                }
                OcHelperRequest::QuerySnapshot { pci_bus_id } => OcHelperResponse::Snapshot {
                    baseline: self.baselines.get(&pci_bus_id).cloned().map(Box::new),
                    current: self.current_specs.get(&pci_bus_id).cloned(),
                },
                OcHelperRequest::RollbackDevice { pci_bus_id } => {
                    match self.controller.rollback_device(&pci_bus_id) {
                        Ok(()) => {
                            self.baselines.remove(&pci_bus_id);
                            self.current_specs.remove(&pci_bus_id);
                            OcHelperResponse::RolledBack
                        }
                        Err(e) => oc_error_response(e),
                    }
                }
                OcHelperRequest::RollbackAll => {
                    let results = self.controller.rollback_all();
                    self.baselines.clear();
                    self.current_specs.clear();
                    for (_, res) in results {
                        if let Err(e) = res {
                            return oc_error_response(e);
                        }
                    }
                    OcHelperResponse::RolledBack
                }
            }
        }

        fn resolve_pin(
            &self,
            pci_bus_id: &PciBusId,
            req_uuid: Option<String>,
        ) -> Result<DevicePin, OcError> {
            if let Some(pinned) = self.pinned_devices.get(pci_bus_id) {
                if let (Some(pinned_uuid), Some(ref req_u)) = (&pinned.uuid, &req_uuid) {
                    if pinned_uuid != req_u {
                        return Err(OcError::IdentityMismatch {
                            expected_pci: pci_bus_id.to_string(),
                            actual_pci: pci_bus_id.to_string(),
                            expected_uuid: Some(pinned_uuid.clone()),
                            actual_uuid: Some(req_u.clone()),
                        });
                    }
                }
                Ok(DevicePin {
                    pci_bus_id: pci_bus_id.clone(),
                    uuid: req_uuid.or_else(|| pinned.uuid.clone()),
                })
            } else {
                Ok(DevicePin {
                    pci_bus_id: pci_bus_id.clone(),
                    uuid: req_uuid,
                })
            }
        }

        fn rollback_all(&mut self) {
            let _ = self.controller.rollback_all();
            self.baselines.clear();
            self.current_specs.clear();
        }
    }

    fn oc_error_response(err: OcError) -> OcHelperResponse {
        let code = match &err {
            OcError::IdentityMismatch { .. } => "identity_mismatch",
            OcError::Validation(_) => "validation",
            OcError::PermissionDenied(_) => "permission_denied",
            OcError::Io(_) => "io_error",
            OcError::Backend(_) => "backend_error",
            OcError::DeviceNotFound(_) => "device_not_found",
        };
        OcHelperResponse::Error {
            code: code.into(),
            message: err.to_string(),
        }
    }
}

#[cfg(unix)]
pub use unix_impl::{current_euid, OcHelperServer};

/// Windows Named Pipe stub so cross-platform builds compile cleanly.
#[cfg(windows)]
pub struct OcHelperServer;

#[cfg(windows)]
impl OcHelperServer {
    pub fn bind(
        _config: crate::OcHelperConfig,
        _backend: std::sync::Arc<dyn tominer_hwmon::OcBackend>,
    ) -> Result<Self, crate::OcHelperError> {
        Err(crate::OcHelperError::UnsupportedPlatform(
            "tominer-oc-helper Named Pipe IPC on Windows is not yet implemented".into(),
        ))
    }

    pub fn run_until(&self, _shutdown: &std::sync::atomic::AtomicBool) {}
}
