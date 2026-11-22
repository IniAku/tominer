//! Public liveness (`GET /health`) and readiness (`GET /readyz`) probes.

use std::sync::Arc;

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use http::StatusCode;
use serde::Serialize;

use tominer_core::types::RuntimeStage;

use crate::state::ApiState;

#[derive(Debug, Serialize)]
struct HealthResponse {
    ok: bool,
    version: String,
}

#[derive(Debug, Serialize)]
struct ReadyzResponse {
    ready: bool,
    stage: RuntimeStage,
    gpus_total: usize,
    gpus_ready: usize,
}

/// `GET /health` -> `200 {"ok":true,"version":"..."}` (unauthenticated).
pub async fn health(State(state): State<Arc<ApiState>>) -> impl IntoResponse {
    Json(HealthResponse {
        ok: true,
        version: state.version.clone(),
    })
}

/// `GET /readyz` -> `503` while `!snapshot.stage.is_ready()`, `200` once ready (unauthenticated).
pub async fn readyz(State(state): State<Arc<ApiState>>) -> Response {
    let snap = state.snapshot.load();
    let ready = snap.stage.is_ready();
    let gpus_total = snap.gpus.len();
    let gpus_ready = snap.gpus.iter().filter(|g| g.status.is_ready()).count();

    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };

    (
        status,
        Json(ReadyzResponse {
            ready,
            stage: snap.stage,
            gpus_total,
            gpus_ready,
        }),
    )
        .into_response()
}
