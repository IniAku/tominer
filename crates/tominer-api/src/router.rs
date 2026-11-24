//! Axum router assembly separating public health probes from authenticated endpoints.

use std::sync::Arc;

use axum::extract::DefaultBodyLimit;
use axum::middleware;
use axum::routing::{delete, get, post};
use axum::Router;

use crate::auth;
use crate::routes;
use crate::state::ApiState;

/// Hard cap on inbound HTTP API request body size (`64 KiB`).
pub const MAX_API_BODY_BYTES: usize = 64 * 1024;

/// Constructs the complete [`Router`] for `tominer-api`.
///
/// `/health` and `/readyz` are mounted outside the API-key middleware so probes remain public.
/// All telemetry, configuration, and control routes pass through [`auth::require_api_key`].
pub fn build_router(state: Arc<ApiState>) -> Router {
    let public_routes = Router::new()
        .route("/health", get(routes::health::health))
        .route("/readyz", get(routes::health::readyz));

    let protected_routes = Router::new()
        .route("/summary", get(routes::summary::summary))
        .route("/metrics", get(routes::metrics::metrics))
        .route("/stats", get(routes::stats::stats_html))
        .route(
            "/config",
            get(routes::config::get_config).put(routes::config::put_config),
        )
        .route(
            "/config/overlay",
            delete(routes::config::delete_config_overlay),
        )
        .route("/control/state", get(routes::control::control_state))
        .route("/control/pause", post(routes::control::pause_gpus))
        .route("/control/resume", post(routes::control::resume_gpus))
        .route("/control/pool", post(routes::control::switch_pool))
        .route(
            "/control/oc",
            get(routes::oc::get_all_oc)
                .put(routes::oc::put_all_oc)
                .patch(routes::oc::patch_all_oc)
                .delete(routes::oc::delete_all_oc),
        )
        .route(
            "/control/oc/{gpu}",
            get(routes::oc::get_gpu_oc)
                .put(routes::oc::put_gpu_oc)
                .patch(routes::oc::patch_gpu_oc)
                .delete(routes::oc::delete_gpu_oc),
        )
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::require_api_key,
        ));

    public_routes
        .merge(protected_routes)
        .layer(DefaultBodyLimit::max(MAX_API_BODY_BYTES))
        .with_state(state)
}
