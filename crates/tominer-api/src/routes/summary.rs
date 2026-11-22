//! Runtime telemetry JSON (`GET /summary`) and optional HTML dashboard (`GET /stats`).

use std::fmt::Write as _;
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

/// `GET /stats` -> opt-in self-contained HTML dashboard (`404` when disabled).
pub async fn stats_html(State(state): State<Arc<ApiState>>) -> Response {
    if !state.config.api_stats_html {
        return StatusCode::NOT_FOUND.into_response_empty();
    }

    let snap = state.snapshot.load();
    let mut html = String::with_capacity(2048);
    let _ = write!(
        html,
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>tominer {}</title>\
         <style>body{{font-family:monospace;background:#111;color:#eee;padding:1.5rem}}\
         table{{border-collapse:collapse;width:100%;margin-top:1rem}}\
         th,td{{border:1px solid #333;padding:.4rem .6rem;text-align:left}}\
         th{{background:#1c1c1c}}</style></head><body>\
         <h1>tominer {} ({})</h1>\
         <p>Pool: {} | Connected: {} | Hashrate: {:.2} H/s | Shares: {}/{}/{}</p>\
         <table><thead><tr><th>ID</th><th>Name</th><th>Vendor</th><th>PCI</th><th>Status</th>\
         <th>Hashrate</th><th>Temp C</th><th>Power W</th><th>Fan %</th><th>Error</th></tr></thead><tbody>",
        escape_html(&snap.version),
        escape_html(&snap.version),
        escape_html(&snap.algo),
        escape_html(&snap.pool.url),
        snap.pool.connected,
        snap.hashrate,
        snap.accepted_shares,
        snap.invalid_shares,
        snap.stale_shares,
    );

    for gpu in &snap.gpus {
        let temp = gpu
            .sensors
            .temperature_c
            .map_or_else(|| "null".to_string(), |v| format!("{v:.1}"));
        let power = gpu
            .sensors
            .power_w
            .map_or_else(|| "null".to_string(), |v| format!("{v:.1}"));
        let fan = gpu
            .sensors
            .fan_pct
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        let err = gpu.error.as_deref().unwrap_or("");
        let _ = write!(
            html,
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:.2}</td>\
             <td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            gpu.id,
            escape_html(&gpu.name),
            escape_html(&gpu.vendor.to_string()),
            escape_html(gpu.pci_bus_id.as_str()),
            escape_html(&gpu.status.to_string()),
            gpu.hashrate,
            temp,
            power,
            fan,
            escape_html(err),
        );
    }

    html.push_str("</tbody></table></body></html>");

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
        .header("Content-Security-Policy", "default-src 'self'")
        .header("X-Content-Type-Options", "nosniff")
        .body(Body::from(html))
        .expect("valid stats HTML response")
}

trait EmptyResponseExt {
    fn into_response_empty(self) -> Response;
}

impl EmptyResponseExt for StatusCode {
    fn into_response_empty(self) -> Response {
        Response::builder()
            .status(self)
            .body(Body::empty())
            .expect("valid empty status response")
    }
}

fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}
