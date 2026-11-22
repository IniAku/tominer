//! Runtime telemetry JSON (`GET /summary`).

use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::response::Response;
use http::{header, StatusCode};

use crate::routes::json_error;
use crate::state::ApiState;

/// `GET /summary` -> serializes [`tominer_core::types::RigRuntimeSnapshot`] atomically.
pub async fn summary(State(state): State<Arc<ApiState>>) -> Response {
    let snap = state.snapshot.load();
    match serde_json::to_vec(snap.as_ref()) {
        Ok(bytes) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(bytes))
            .expect("valid summary response"),
        Err(err) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to serialize runtime summary: {err}"),
        ),
    }
}
