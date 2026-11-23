//! Runtime telemetry JSON (`GET /summary`).

use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::response::Response;
use http::{header, StatusCode};
use serde_json::Value;

use crate::routes::json_error;
use crate::state::ApiState;

/// `GET /summary` -> serializes [`tominer_core::types::RigRuntimeSnapshot`] atomically, enriching
/// each `gpus[]` entry (`GpuSnapshot`) with `nonces_per_sec` and `geometry` (`{m, n, k, tile_h,
/// tile_w}` or `null`).
pub async fn summary(State(state): State<Arc<ApiState>>) -> Response {
    let snap = state.snapshot.load();
    let mut val = match serde_json::to_value(snap.as_ref()) {
        Ok(v) => v,
        Err(err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to serialize runtime summary: {err}"),
            );
        }
    };

    if let Some(gpus_arr) = val.get_mut("gpus").and_then(Value::as_array_mut) {
        for (idx, gpu_val) in gpus_arr.iter_mut().enumerate() {
            let gpu_id = snap.gpus.get(idx).map(|g| g.id);
            let ext = gpu_id.and_then(|id| snap.gpu_extended_telemetry(id));
            if let Some(obj) = gpu_val.as_object_mut() {
                let nps = ext.map(|e| e.nonces_per_sec).unwrap_or(0.0);
                obj.insert("nonces_per_sec".to_string(), serde_json::json!(nps));
                let geom_val = match ext.and_then(|e| e.geometry) {
                    Some(g) => serde_json::to_value(g).unwrap_or(Value::Null),
                    None => Value::Null,
                };
                obj.insert("geometry".to_string(), geom_val);
                if let Some(prof) = ext.and_then(|e| e.iter_profile) {
                    if let Ok(pv) = serde_json::to_value(prof) {
                        obj.insert("iter_profile".to_string(), pv);
                    }
                }
            }
        }
    }

    match serde_json::to_vec(&val) {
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
