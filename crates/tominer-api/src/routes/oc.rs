//! Live overclocking and fan control endpoints (`GET`/`PUT`/`PATCH`/`DELETE`
//! `/control/oc` and `/control/oc/{gpu}`).

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::response::{IntoResponse, Response};
use axum::Json;
use http::StatusCode;

use tominer_core::config::{
    delete_overlay, load_overlay, write_overlay_atomic, ConfigOverlay, OverlayGpuOc, PowerLimit,
};
use tominer_core::types::{GpuRuntimeSnapshot, PciBusId};

use crate::routes::{json_error, too_many_requests, ClientIp};
use crate::state::{
    ApiState, ControlError, OcApplyResponse, OcFanSetting, OcMutationPayload, OcStateResponse,
};

/// `GET /control/oc` -> returns current live OC settings for all GPUs.
pub async fn get_all_oc(State(state): State<Arc<ApiState>>) -> Response {
    handle_get_oc(state, None)
}

/// `GET /control/oc/{gpu}` -> returns current live OC settings for a single GPU (by index or PCI).
pub async fn get_gpu_oc(
    State(state): State<Arc<ApiState>>,
    Path(gpu): Path<String>,
) -> Response {
    handle_get_oc(state, Some(gpu))
}

/// `PUT /control/oc` -> replaces live OC settings for all GPUs.
pub async fn put_all_oc(
    State(state): State<Arc<ApiState>>,
    ClientIp(client_ip): ClientIp,
    body: Bytes,
) -> Response {
    handle_mutate_oc(state, client_ip, None, body, false).await
}

/// `PUT /control/oc/{gpu}` -> replaces live OC settings for a single GPU (by index or PCI).
pub async fn put_gpu_oc(
    State(state): State<Arc<ApiState>>,
    ClientIp(client_ip): ClientIp,
    Path(gpu): Path<String>,
    body: Bytes,
) -> Response {
    handle_mutate_oc(state, client_ip, Some(gpu), body, false).await
}

/// `PATCH /control/oc` -> partially updates live OC settings for all GPUs.
pub async fn patch_all_oc(
    State(state): State<Arc<ApiState>>,
    ClientIp(client_ip): ClientIp,
    body: Bytes,
) -> Response {
    handle_mutate_oc(state, client_ip, None, body, true).await
}

/// `PATCH /control/oc/{gpu}` -> partially updates live OC settings for a single GPU.
pub async fn patch_gpu_oc(
    State(state): State<Arc<ApiState>>,
    ClientIp(client_ip): ClientIp,
    Path(gpu): Path<String>,
    body: Bytes,
) -> Response {
    handle_mutate_oc(state, client_ip, Some(gpu), body, true).await
}

/// `DELETE /control/oc` -> resets live OC settings for all GPUs.
pub async fn delete_all_oc(
    State(state): State<Arc<ApiState>>,
    ClientIp(client_ip): ClientIp,
) -> Response {
    handle_delete_oc(state, client_ip, None).await
}

/// `DELETE /control/oc/{gpu}` -> resets live OC settings for a single GPU (by index or PCI).
pub async fn delete_gpu_oc(
    State(state): State<Arc<ApiState>>,
    ClientIp(client_ip): ClientIp,
    Path(gpu): Path<String>,
) -> Response {
    handle_delete_oc(state, client_ip, Some(gpu)).await
}

fn handle_get_oc(state: Arc<ApiState>, gpu_selector: Option<String>) -> Response {
    if !state.api_control.oc {
        return json_error(StatusCode::NOT_FOUND, "API OC control is disabled");
    }

    let target_id = match resolve_gpu_selector(&state, gpu_selector.as_deref()) {
        Ok(id) => id,
        Err((status, msg)) => return json_error(status, msg),
    };

    match state.control.get_oc(target_id) {
        Ok(gpus) => {
            if target_id.is_some() {
                match gpus.into_iter().next() {
                    Some(single) => (StatusCode::OK, Json(single)).into_response(),
                    None => json_error(StatusCode::NOT_FOUND, "GPU not found"),
                }
            } else {
                (StatusCode::OK, Json(OcStateResponse { gpus })).into_response()
            }
        }
        Err(err) => map_oc_error(err),
    }
}

async fn handle_mutate_oc(
    state: Arc<ApiState>,
    client_ip: String,
    gpu_selector: Option<String>,
    body: Bytes,
    merge: bool,
) -> Response {
    if !state.api_control.oc {
        return json_error(StatusCode::NOT_FOUND, "API OC control is disabled");
    }

    let target_id = match resolve_gpu_selector(&state, gpu_selector.as_deref()) {
        Ok(id) => id,
        Err((status, msg)) => return json_error(status, msg),
    };

    let payload: OcMutationPayload = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(err) => {
            return json_error(StatusCode::BAD_REQUEST, format!("invalid JSON payload: {err}"));
        }
    };

    if let Err(msg) = validate_oc_payload(&payload) {
        return json_error(StatusCode::BAD_REQUEST, msg);
    }

    if let Err(retry_after) = state.oc_limiter.try_acquire() {
        return too_many_requests(retry_after);
    }

    let _overlay_guard = state.overlay_lock.lock().await;

    let result = match state.control.apply_oc(target_id, payload.clone(), merge) {
        Ok(resp) => resp,
        Err(err) => return map_oc_error(err),
    };

    if let Err((status, msg)) = persist_oc_apply(&state, &client_ip, &result, &payload, merge) {
        return json_error(status, msg);
    }

    (StatusCode::OK, Json(result)).into_response()
}

async fn handle_delete_oc(
    state: Arc<ApiState>,
    client_ip: String,
    gpu_selector: Option<String>,
) -> Response {
    if !state.api_control.oc {
        return json_error(StatusCode::NOT_FOUND, "API OC control is disabled");
    }

    let target_id = match resolve_gpu_selector(&state, gpu_selector.as_deref()) {
        Ok(id) => id,
        Err((status, msg)) => return json_error(status, msg),
    };

    if let Err(retry_after) = state.oc_limiter.try_acquire() {
        return too_many_requests(retry_after);
    }

    let _overlay_guard = state.overlay_lock.lock().await;

    let result = match state.control.reset_oc(target_id) {
        Ok(resp) => resp,
        Err(err) => return map_oc_error(err),
    };

    if let Err((status, msg)) = persist_oc_reset(&state, &client_ip, target_id.is_none(), &result) {
        return json_error(status, msg);
    }

    (StatusCode::OK, Json(result)).into_response()
}

fn resolve_gpu_selector(
    state: &ApiState,
    selector: Option<&str>,
) -> Result<Option<u32>, (StatusCode, String)> {
    let Some(raw) = selector else {
        return Ok(None);
    };
    let snap = state.snapshot.load();

    if let Ok(id) = raw.parse::<u32>() {
        if snap.gpus.iter().any(|g| g.id == id) {
            return Ok(Some(id));
        }
    }

    if let Ok(pci) = PciBusId::parse(raw) {
        if let Some(gpu) = snap.gpus.iter().find(|g| g.pci_bus_id == pci) {
            return Ok(Some(gpu.id));
        }
    }

    Err((StatusCode::NOT_FOUND, format!("unknown GPU '{raw}'")))
}

fn validate_oc_payload(payload: &OcMutationPayload) -> Result<(), String> {
    if payload.is_empty() {
        return Err("at least one OC field must be provided".to_string());
    }
    if let Some(core) = payload.core {
        if !(-4000..=4000).contains(&core) {
            return Err(format!("core offset {core} MHz out of range (-4000..=4000)"));
        }
    }
    if let Some(lcore) = payload.lcore {
        if lcore > 20000 {
            return Err(format!("locked core clock {lcore} MHz out of range (0..=20000)"));
        }
    }
    if let Some(mem) = payload.mem {
        if !(-30000..=30000).contains(&mem) {
            return Err(format!(
                "memory offset {mem} MHz out of range (-30000..=30000)"
            ));
        }
    }
    if let Some(lmem) = payload.lmem {
        if lmem > 30000 {
            return Err(format!(
                "locked memory clock {lmem} MHz out of range (0..=30000)"
            ));
        }
    }
    if let Some(vddc) = payload.vddc_offset {
        if !(-500..=0).contains(&vddc) {
            return Err(format!(
                "vddc_offset {vddc} mV out of range (-500..=0)"
            ));
        }
    }
    if let Some(ref power) = payload.power {
        PowerLimit::parse(power).map_err(|e| e.to_string())?;
    }
    if let Some(ref fan) = payload.fan {
        match fan {
            OcFanSetting::Fixed(pct) => {
                if *pct > 100 {
                    return Err(format!("fan duty {pct}% out of range (0..=100)"));
                }
            }
            OcFanSetting::Auto {
                target_c,
                min_pct,
                max_pct,
            } => {
                if *target_c > 120 {
                    return Err(format!(
                        "fan target_c {target_c}°C out of range (0..=120)"
                    ));
                }
                let min = min_pct.unwrap_or(30);
                let max = max_pct.unwrap_or(100);
                if min > 100 {
                    return Err(format!("fan min_pct {min}% out of range (0..=100)"));
                }
                if max > 100 {
                    return Err(format!("fan max_pct {max}% out of range (0..=100)"));
                }
                if min >= max {
                    return Err(format!(
                        "fan min_pct ({min}%) must be strictly less than max_pct ({max}%)"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn persist_oc_apply(
    state: &ApiState,
    client_ip: &str,
    result: &OcApplyResponse,
    payload: &OcMutationPayload,
    merge: bool,
) -> Result<(), (StatusCode, String)> {
    if result.applied.is_empty() {
        return Ok(());
    }

    let existing = load_overlay(&state.state_dir).map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to read config.overlay.json: {err}"),
        )
    })?;

    let existing_cfg = existing.as_ref().and_then(|ov| ov.config.clone());
    let mut oc_map = existing.and_then(|ov| ov.oc).unwrap_or_default();

    let snap = state.snapshot.load();
    let incoming = payload.clone().into_overlay();

    for &gpu_id in &result.applied {
        let Some(key) = gpu_overlay_key(&snap.gpus, gpu_id) else {
            continue;
        };
        if merge {
            let entry = oc_map.entry(key).or_default();
            merge_overlay_entry(entry, &incoming);
        } else {
            oc_map.insert(key, incoming.clone());
        }
    }

    let overlay = ConfigOverlay::new(client_ip, existing_cfg, Some(oc_map));
    write_overlay_atomic(&state.state_dir, &overlay).map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to persist config.overlay.json: {err}"),
        )
    })?;

    Ok(())
}

fn persist_oc_reset(
    state: &ApiState,
    client_ip: &str,
    reset_all: bool,
    result: &OcApplyResponse,
) -> Result<(), (StatusCode, String)> {
    if result.applied.is_empty() {
        return Ok(());
    }

    let existing = load_overlay(&state.state_dir).map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to read config.overlay.json: {err}"),
        )
    })?;

    let Some(existing_ov) = existing else {
        return Ok(());
    };

    let existing_cfg = existing_ov.config;
    let mut oc_map: BTreeMap<String, OverlayGpuOc> = existing_ov.oc.unwrap_or_default();

    if reset_all && result.skipped.is_empty() {
        oc_map.clear();
    } else {
        let snap = state.snapshot.load();
        for &gpu_id in &result.applied {
            if let Some(key) = gpu_overlay_key(&snap.gpus, gpu_id) {
                oc_map.remove(&key);
            }
            oc_map.remove(&gpu_id.to_string());
        }
    }

    let next_oc = if oc_map.is_empty() { None } else { Some(oc_map) };
    if existing_cfg.is_none() && next_oc.is_none() {
        delete_overlay(&state.state_dir).map_err(|err| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to remove config.overlay.json: {err}"),
            )
        })?;
    } else {
        let overlay = ConfigOverlay::new(client_ip, existing_cfg, next_oc);
        write_overlay_atomic(&state.state_dir, &overlay).map_err(|err| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to update config.overlay.json: {err}"),
            )
        })?;
    }

    Ok(())
}

fn gpu_overlay_key(gpus: &[GpuRuntimeSnapshot], gpu_id: u32) -> Option<String> {
    gpus.iter()
        .find(|g| g.id == gpu_id)
        .map(|g| g.pci_bus_id.as_str().to_string())
}

fn merge_overlay_entry(dst: &mut OverlayGpuOc, src: &OverlayGpuOc) {
    if src.core.is_some() {
        dst.core = src.core;
    }
    if src.lcore.is_some() {
        dst.lcore = src.lcore;
    }
    if src.mem.is_some() {
        dst.mem = src.mem;
    }
    if src.lmem.is_some() {
        dst.lmem = src.lmem;
    }
    if src.vddc_offset.is_some() {
        dst.vddc_offset = src.vddc_offset;
    }
    if src.power.is_some() {
        dst.power = src.power.clone();
    }
    if src.fan.is_some() {
        dst.fan = src.fan.clone();
    }
}

fn map_oc_error(err: ControlError) -> Response {
    match err {
        ControlError::UnknownGpu { .. } => json_error(StatusCode::NOT_FOUND, err.to_string()),
        ControlError::PoolIndexOutOfRange { .. } | ControlError::NoPoolsConfigured => {
            json_error(StatusCode::BAD_REQUEST, err.to_string())
        }
        ControlError::Internal(_) => {
            json_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string())
        }
    }
}
