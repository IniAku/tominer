//! Configuration inspection (`GET /config`) and atomic `0600` overlay reload
//! (`PUT /config`, `DELETE /config/overlay`).

use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::response::{IntoResponse, Response};
use axum::Json;
use http::StatusCode;
use serde::{Deserialize, Serialize};

use tominer_core::config::{
    delete_overlay, load_overlay, write_overlay_atomic, ApiControlLevel, ConfigOverlay,
    ConfigProvenance, DnsOverHttpsMode, OverlayConfigSection, ProxyConfig, ProxyDnsMode,
};
use tominer_core::exit_codes::EXIT_CONFIG_RELOAD;
use tominer_core::protocol::{PoolIdentity, PoolUri};

use crate::routes::{json_error, too_many_requests, ClientIp};
use crate::state::ApiState;

#[derive(Debug, Serialize)]
struct ConfigApiView {
    bind: String,
    key_set: bool,
    control: Vec<ApiControlLevel>,
}

#[derive(Debug, Serialize)]
struct ConfigResponse {
    pools: Vec<String>,
    user: String,
    wallet: String,
    worker: Option<String>,
    devices: String,
    dry_run: bool,
    api: ConfigApiView,
    proxy: Option<String>,
    source: ConfigProvenance,
    overlay: Option<ConfigOverlay>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PutConfigRequest {
    #[serde(default)]
    pools: Option<Vec<String>>,
    #[serde(default)]
    user: Option<String>,
    #[serde(default)]
    worker: Option<String>,
    #[serde(default)]
    password: Option<String>,
}

#[derive(Debug, Serialize)]
struct ReloadResponse {
    reloading: bool,
    exit_code: i32,
}

fn redact_overlay_secrets(mut overlay: ConfigOverlay) -> ConfigOverlay {
    if let Some(ref mut cfg) = overlay.config {
        if cfg.password.as_deref().is_some_and(|p| !p.is_empty()) {
            cfg.password = Some("***".to_string());
        }
    }
    overlay
}

/// `GET /config` -> returns effective config, redacted proxy, provenance, and loaded overlay.
/// Requires at least one `--api-control` level enabled, else returns `404`.
pub async fn get_config(State(state): State<Arc<ApiState>>) -> Response {
    if !state.api_control.is_any_enabled() {
        return json_error(StatusCode::NOT_FOUND, "API control is disabled");
    }

    let overlay = match load_overlay(&state.state_dir) {
        Ok(ov) => ov.map(redact_overlay_secrets),
        Err(err) => {
            tracing::warn!(error = %err, "failed to read config.overlay.json for GET /config");
            None
        }
    };

    let cfg = &state.config;
    let resp = ConfigResponse {
        pools: cfg.pools.iter().map(PoolUri::display_url).collect(),
        user: cfg.identity.raw_user.clone(),
        wallet: cfg.identity.effective_wallet.clone(),
        worker: cfg.identity.raw_worker.clone(),
        devices: cfg.devices.to_string(),
        dry_run: cfg.dry_run,
        api: ConfigApiView {
            bind: cfg.api_bind.to_string(),
            key_set: state.api_key.is_some(),
            control: state.api_control.to_vec(),
        },
        proxy: cfg.proxy.as_ref().map(ProxyConfig::redacted_display),
        source: cfg.provenance.clone(),
        overlay,
    };

    (StatusCode::OK, Json(resp)).into_response()
}

/// `PUT /config` -> validates pools/user/worker, enforces hourly reconfig cap, atomically writes
/// `0600` `config.overlay.json`, responds `202`, and invokes `trigger_config_reload_exit_73`.
pub async fn put_config(
    State(state): State<Arc<ApiState>>,
    ClientIp(client_ip): ClientIp,
    body: Bytes,
) -> Response {
    if !state.api_control.config {
        return json_error(StatusCode::NOT_FOUND, "API config control is disabled");
    }

    let req: PutConfigRequest = match serde_json::from_slice(&body) {
        Ok(parsed) => parsed,
        Err(err) => {
            return json_error(StatusCode::BAD_REQUEST, format!("invalid JSON payload: {err}"));
        }
    };

    if req.pools.is_none() && req.user.is_none() && req.worker.is_none() && req.password.is_none() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "at least one of pools, user, worker, or password must be provided",
        );
    }

    let normalized_pools = if let Some(ref pools) = req.pools {
        if pools.is_empty() {
            return json_error(StatusCode::BAD_REQUEST, "pools list must not be empty");
        }
        let remote_proxy_dns = state
            .config
            .proxy
            .as_ref()
            .is_some_and(|p| p.dns_mode == ProxyDnsMode::Remote);
        let mut parsed_urls = Vec::with_capacity(pools.len());
        for raw in pools {
            match PoolUri::parse(raw) {
                Ok(uri) => {
                    if state.config.dns_over_https == DnsOverHttpsMode::Strict
                        && !remote_proxy_dns
                        && uri.is_single_label_or_local()
                    {
                        return json_error(
                            StatusCode::BAD_REQUEST,
                            format!(
                                "--dns-over-https strict refuses single-label or local pool host '{}' (use an IP literal or --proxy-dns remote)",
                                uri.host
                            ),
                        );
                    }
                    parsed_urls.push(uri.display_url());
                }
                Err(err) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        format!("invalid pool URI '{raw}': {err}"),
                    );
                }
            }
        }
        Some(parsed_urls)
    } else {
        None
    };

    if let Some(ref user) = req.user {
        if user.is_empty() {
            return json_error(StatusCode::BAD_REQUEST, "user must not be empty");
        }
    }

    if let Some(ref worker) = req.worker {
        if worker.bytes().any(|b| b.is_ascii_whitespace()) {
            return json_error(
                StatusCode::BAD_REQUEST,
                "worker must not contain ASCII whitespace",
            );
        }
    }

    let effective_user = req
        .user
        .as_deref()
        .unwrap_or(&state.config.identity.raw_user);
    let effective_worker = req
        .worker
        .as_deref()
        .or(state.config.identity.raw_worker.as_deref());
    if let Err(err) = PoolIdentity::resolve(effective_user, effective_worker) {
        return json_error(
            StatusCode::BAD_REQUEST,
            format!("invalid pool identity: {err}"),
        );
    }

    let mut limiter = state.reconfig_tracker.lock().await;
    if let Err(retry_after) = limiter.check() {
        return too_many_requests(retry_after);
    }

    let _overlay_guard = state.overlay_lock.lock().await;
    let existing_oc = match load_overlay(&state.state_dir) {
        Ok(Some(existing)) => existing.oc,
        Ok(None) => None,
        Err(err) => {
            tracing::warn!(error = %err, "failed to read existing overlay before PUT /config");
            None
        }
    };

    let overlay_cfg = OverlayConfigSection {
        pools: normalized_pools,
        user: req.user,
        worker: req.worker,
        password: req.password,
    };
    let overlay = ConfigOverlay::new(client_ip, Some(overlay_cfg), existing_oc);

    // Run semantic overlay validation hooks BEFORE persisting `config.overlay.json`
    // or triggering `exit 73`.
    if let Err(err) = state.control.validate_config_overlay(&overlay) {
        return json_error(StatusCode::BAD_REQUEST, err);
    }
    if let Some(ref validator) = state.config_validator {
        if let Err(err) = validator(&overlay) {
            return json_error(StatusCode::BAD_REQUEST, err);
        }
    }

    if let Err(err) = write_overlay_atomic(&state.state_dir, &overlay) {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to persist config.overlay.json: {err}"),
        );
    }

    drop(_overlay_guard);
    limiter.record();
    drop(limiter);

    tracing::info!(
        path = %tominer_core::config::overlay_path(&state.state_dir).display(),
        "wrote config.overlay.json; triggering exit 73 reload"
    );
    state.control.trigger_config_reload_exit_73();

    (
        StatusCode::ACCEPTED,
        Json(ReloadResponse {
            reloading: true,
            exit_code: EXIT_CONFIG_RELOAD,
        }),
    )
        .into_response()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OverlayPart {
    Config,
    Oc,
}

/// `DELETE /config/overlay` -> removes `config.overlay.json` (or `?part=config|oc`),
/// enforces hourly reconfig cap, responds `202`, and invokes `trigger_config_reload_exit_73`.
pub async fn delete_config_overlay(
    State(state): State<Arc<ApiState>>,
    ClientIp(client_ip): ClientIp,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if !state.api_control.config {
        return json_error(StatusCode::NOT_FOUND, "API config control is disabled");
    }

    let part = match query.get("part").map(String::as_str) {
        None => None,
        Some("config") => Some(OverlayPart::Config),
        Some("oc") => Some(OverlayPart::Oc),
        Some(other) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                format!("invalid part '{other}': expected 'config' or 'oc'"),
            );
        }
    };

    let mut limiter = state.reconfig_tracker.lock().await;
    if let Err(retry_after) = limiter.check() {
        return too_many_requests(retry_after);
    }

    let _overlay_guard = state.overlay_lock.lock().await;
    match part {
        None => match delete_overlay(&state.state_dir) {
            Ok(true) => {}
            Ok(false) => {
                return json_error(StatusCode::NOT_FOUND, "config overlay not found");
            }
            Err(err) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to delete config.overlay.json: {err}"),
                );
            }
        },
        Some(selected) => {
            let existing = match load_overlay(&state.state_dir) {
                Ok(Some(ov)) => ov,
                Ok(None) => {
                    return json_error(StatusCode::NOT_FOUND, "config overlay not found");
                }
                Err(err) => {
                    return json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("failed to read config.overlay.json: {err}"),
                    );
                }
            };

            let (new_cfg, new_oc) = match selected {
                OverlayPart::Config => {
                    if existing.config.is_none() {
                        return json_error(
                            StatusCode::NOT_FOUND,
                            "config section not present in overlay",
                        );
                    }
                    (None, existing.oc)
                }
                OverlayPart::Oc => {
                    if existing.oc.is_none() {
                        return json_error(
                            StatusCode::NOT_FOUND,
                            "oc section not present in overlay",
                        );
                    }
                    (existing.config, None)
                }
            };

            if new_cfg.is_none() && new_oc.is_none() {
                if let Err(err) = delete_overlay(&state.state_dir) {
                    return json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("failed to delete config.overlay.json: {err}"),
                    );
                }
            } else {
                let updated = ConfigOverlay::new(client_ip, new_cfg, new_oc);
                if let Err(err) = write_overlay_atomic(&state.state_dir, &updated) {
                    return json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("failed to update config.overlay.json: {err}"),
                    );
                }
            }
        }
    }

    drop(_overlay_guard);
    limiter.record();
    drop(limiter);

    tracing::info!("removed config overlay; triggering exit 73 reload");
    state.control.trigger_config_reload_exit_73();

    (
        StatusCode::ACCEPTED,
        Json(ReloadResponse {
            reloading: true,
            exit_code: EXIT_CONFIG_RELOAD,
        }),
    )
        .into_response()
}
