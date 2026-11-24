//! Axum HTTP telemetry and control-plane server for `tominer`.

pub mod auth;
pub mod ratelimit;
pub mod router;
pub mod routes;
pub mod state;

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;

use thiserror::Error;
use tokio::net::TcpListener;

pub use router::build_router;
pub use state::{
    ApiState, ConfigValidatorCallback, ControlBridge, ControlError, ControlStateResponse,
    DefaultControlBridge, GpuOcStatus, GpuPauseStatus, OcApplyCallback, OcApplyResponse,
    OcFanSetting, OcMutationPayload, OcResetCallback, OcStateResponse, PoolSwitchAction,
    PoolSwitchRequest, PoolSwitchResponse, OC_COOLDOWN_SECS, PAUSE_COOLDOWN_SECS,
    POOL_SWITCH_COOLDOWN_SECS,
};

/// Errors returned by the HTTP API server listener.
#[derive(Debug, Error)]
pub enum ApiError {
    #[error("failed to bind API listener on {addr}: {source}")]
    Bind {
        addr: SocketAddr,
        #[source]
        source: std::io::Error,
    },
    #[error("API server exited with I/O error: {0}")]
    Serve(#[from] std::io::Error),
}

/// Binds `bind_addr` and serves the Axum API until `shutdown` resolves.
pub async fn serve<F>(
    bind_addr: SocketAddr,
    state: Arc<ApiState>,
    shutdown: F,
) -> Result<(), ApiError>
where
    F: Future<Output = ()> + Send + 'static,
{
    let listener = TcpListener::bind(bind_addr)
        .await
        .map_err(|source| ApiError::Bind {
            addr: bind_addr,
            source,
        })?;
    serve_listener(listener, state, shutdown).await
}

/// Serves the Axum API on a pre-bound [`TcpListener`] until `shutdown` resolves.
pub async fn serve_listener<F>(
    listener: TcpListener,
    state: Arc<ApiState>,
    shutdown: F,
) -> Result<(), ApiError>
where
    F: Future<Output = ()> + Send + 'static,
{
    let local_addr = listener.local_addr()?;
    if !local_addr.ip().is_loopback() {
        if state.api_key.as_deref().is_none_or(str::is_empty) {
            tracing::warn!(
                addr = %local_addr,
                "HTTP API bound to non-loopback address without --api-key; telemetry endpoints are unauthenticated on the network"
            );
        }
        if state.api_control.is_any_enabled() {
            tracing::warn!(
                addr = %local_addr,
                control = ?state.api_control.to_vec(),
                "HTTP API --api-control is enabled on a non-loopback cleartext HTTP listener; bind to 127.0.0.1 or front with TLS/VPN"
            );
        }
    }
    tracing::info!(addr = %local_addr, "HTTP telemetry & control API listening");

    let app = build_router(state);
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown)
    .await?;

    Ok(())
}
