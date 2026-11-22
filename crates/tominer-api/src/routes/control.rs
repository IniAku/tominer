//! Runtime control endpoints: `GET /control/state`, `POST /control/pause`,
//! `POST /control/resume`, and `POST /control/pool`.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use http::StatusCode;
use serde::Deserialize;

use crate::routes::{json_error, too_many_requests};
use crate::state::{ApiState, ControlError, PoolSwitchAction, PoolSwitchRequest};

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PauseControlPayload {
    #[serde(default)]
    gpus: Option<Vec<u32>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PoolSwitchPayload {
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    action: Option<PoolSwitchAction>,
}

/// `GET /control/state` -> per-GPU pause state and active pool indices.
/// Requires at least one `--api-control` level enabled, else returns `404`.
pub async fn control_state(State(state): State<Arc<ApiState>>) -> Response {
    if !state.api_control.is_any_enabled() {
        return json_error(StatusCode::NOT_FOUND, "API control is disabled");
    }
    (StatusCode::OK, Json(state.control.control_state())).into_response()
}

/// `POST /control/pause` -> sets `PauseReason::Api` on target GPUs (`10 s` shared cooldown).
pub async fn pause_gpus(State(state): State<Arc<ApiState>>, body: Bytes) -> Response {
    handle_pause_or_resume(state, body, true)
}

/// `POST /control/resume` -> clears `PauseReason::Api` on target GPUs (`10 s` shared cooldown).
pub async fn resume_gpus(State(state): State<Arc<ApiState>>, body: Bytes) -> Response {
    handle_pause_or_resume(state, body, false)
}

fn handle_pause_or_resume(state: Arc<ApiState>, body: Bytes, pause: bool) -> Response {
    if !state.api_control.pause {
        return json_error(StatusCode::NOT_FOUND, "API pause control is disabled");
    }

    let trimmed = body.trim_ascii();
    let target_gpus = if trimmed.is_empty() {
        None
    } else {
        match serde_json::from_slice::<PauseControlPayload>(trimmed) {
            Ok(payload) => payload.gpus,
            Err(err) => {
                return json_error(StatusCode::BAD_REQUEST, format!("invalid JSON payload: {err}"));
            }
        }
    };

    if let Some(ref ids) = target_gpus {
        if ids.is_empty() {
            return json_error(
                StatusCode::BAD_REQUEST,
                "gpus list must not be empty; omit 'gpus' to target all GPUs",
            );
        }
        let snap = state.snapshot.load();
        for &id in ids {
            if !snap.gpus.iter().any(|g| g.id == id) {
                return json_error(StatusCode::BAD_REQUEST, format!("unknown GPU id {id}"));
            }
        }
    }

    if let Err(retry_after) = state.pause_limiter.try_acquire() {
        return too_many_requests(retry_after);
    }

    let result = if pause {
        state.control.pause_gpus(target_gpus)
    } else {
        state.control.resume_gpus(target_gpus)
    };

    match result {
        Ok(statuses) => (StatusCode::OK, Json(statuses)).into_response(),
        Err(err) => map_control_error(err),
    }
}

/// `POST /control/pool` -> switches active pool synchronously (`5 s` cooldown).
pub async fn switch_pool(State(state): State<Arc<ApiState>>, body: Bytes) -> Response {
    if !state.api_control.pool {
        return json_error(StatusCode::NOT_FOUND, "API pool control is disabled");
    }

    let payload: PoolSwitchPayload = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(err) => {
            return json_error(StatusCode::BAD_REQUEST, format!("invalid JSON payload: {err}"));
        }
    };

    let req = match (payload.index, payload.action) {
        (Some(idx), None) => PoolSwitchRequest::Index(idx),
        (None, Some(action)) => PoolSwitchRequest::Action(action),
        _ => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "send exactly one of {\"index\": n} or {\"action\": \"next\"|\"prev\"}",
            );
        }
    };

    let pool_count = state.snapshot.load().pool.pools.len();
    if pool_count == 0 {
        return json_error(StatusCode::BAD_REQUEST, "no pools configured");
    }
    if let PoolSwitchRequest::Index(idx) = req {
        if idx >= pool_count {
            return json_error(
                StatusCode::BAD_REQUEST,
                format!("pool index {idx} out of range (0..{pool_count})"),
            );
        }
    }

    if let Err(retry_after) = state.pool_limiter.try_acquire() {
        return too_many_requests(retry_after);
    }

    match state.control.switch_pool(req) {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => map_control_error(err),
    }
}

fn map_control_error(err: ControlError) -> Response {
    match err {
        ControlError::UnknownGpu { .. }
        | ControlError::PoolIndexOutOfRange { .. }
        | ControlError::NoPoolsConfigured => json_error(StatusCode::BAD_REQUEST, err.to_string()),
        ControlError::Internal(_) => {
            json_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string())
        }
    }
}
