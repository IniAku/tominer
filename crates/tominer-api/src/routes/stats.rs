//! Opt-in self-contained HTML telemetry dashboard (`GET /stats`).

use std::fmt::Write as _;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::response::Response;
use http::{header, StatusCode};

use tominer_core::types::RuntimeStage;

use crate::routes::json_error;
use crate::state::ApiState;

/// `GET /stats` -> opt-in self-contained HTML5 dashboard (`404` when disabled).
pub async fn stats_html(State(state): State<Arc<ApiState>>) -> Response {
    if !state.config.api_stats_html {
        return json_error(StatusCode::NOT_FOUND, "HTML stats dashboard is disabled");
    }

    let snap = state.snapshot.load();
    let mut html = String::with_capacity(4096);

    let connected_label = if snap.pool.connected {
        "connected"
    } else {
        "disconnected"
    };
    let diff_label = snap
        .pool
        .difficulty
        .map_or_else(|| "—".to_string(), |d| format!("{d:.2}"));
    let ping_label = snap
        .pool
        .ping_ms
        .map_or_else(|| "—".to_string(), |ms| format!("{ms} ms"));
    let rig_power_label = snap
        .power_w
        .map_or_else(|| "—".to_string(), |p| format!("{p:.1} W"));
    let uptime_label = format_uptime(snap.uptime);

    let _ = write!(
        html,
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\
         <title>tominer {}</title>\
         <style>\
         body{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#0e1116;color:#e6edf3;margin:0;padding:1.5rem}}\
         h1{{margin:0 0 .75rem;font-size:1.25rem}}\
         .meta{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.75rem;margin-bottom:1.25rem}}\
         .card{{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:.75rem 1rem}}\
         .label{{color:#8b949e;font-size:.75rem;text-transform:uppercase;margin-bottom:.25rem}}\
         .val{{font-size:.95rem;word-break:break-all}}\
         table{{border-collapse:collapse;width:100%;background:#161b22;border:1px solid #30363d}}\
         th,td{{border:1px solid #30363d;padding:.45rem .6rem;text-align:left;font-size:.85rem}}\
         th{{background:#1f242c;color:#8b949e;font-weight:600}}\
         </style></head><body>\
         <h1>tominer {} ({}) &mdash; {}</h1>\
         <div class=\"meta\">\
           <div class=\"card\"><div class=\"label\">Uptime</div><div class=\"val\">{}</div></div>\
           <div class=\"card\"><div class=\"label\">Pool ({})</div><div class=\"val\">{}</div></div>\
           <div class=\"card\"><div class=\"label\">Pool Diff / Ping</div><div class=\"val\">{} / {}</div></div>\
           <div class=\"card\"><div class=\"label\">Wallet / Worker</div><div class=\"val\">{} / {}</div></div>\
           <div class=\"card\"><div class=\"label\">Hashrate / Power</div><div class=\"val\">{:.2} H/s / {}</div></div>\
           <div class=\"card\"><div class=\"label\">Shares (A/I/S)</div><div class=\"val\">{} / {} / {}</div></div>\
         </div>\
         <table><thead><tr>\
         <th>ID</th><th>Name</th><th>PCI</th><th>Status</th><th>Hashrate</th>\
         <th>Temp</th><th>Fan</th><th>Power</th><th>Clocks (Core/Mem)</th><th>Error</th>\
         </tr></thead><tbody>",
        escape_html(&snap.version),
        escape_html(&snap.version),
        escape_html(&snap.algo),
        stage_label(snap.stage),
        escape_html(&uptime_label),
        escape_html(connected_label),
        escape_html(&snap.pool.url),
        escape_html(&diff_label),
        escape_html(&ping_label),
        escape_html(&snap.pool.wallet),
        escape_html(&snap.pool.worker),
        snap.hashrate,
        escape_html(&rig_power_label),
        snap.accepted_shares,
        snap.invalid_shares,
        snap.stale_shares,
    );

    for gpu in &snap.gpus {
        let temp = gpu
            .sensors
            .temperature_c
            .map_or_else(|| "—".to_string(), |v| format!("{v:.1} °C"));
        let fan = gpu
            .sensors
            .fan_pct
            .map_or_else(|| "—".to_string(), |v| format!("{v}%"));
        let power = gpu
            .sensors
            .power_w
            .map_or_else(|| "—".to_string(), |v| format!("{v:.1} W"));
        let clocks = match (gpu.sensors.core_clock_mhz, gpu.sensors.mem_clock_mhz) {
            (None, None) => "—".to_string(),
            (c, m) => {
                let cs = c.map_or_else(|| "—".to_string(), |v| format!("{v} MHz"));
                let ms = m.map_or_else(|| "—".to_string(), |v| format!("{v} MHz"));
                format!("{cs} / {ms}")
            }
        };
        let err = gpu.error.as_deref().map_or_else(|| "—".to_string(), escape_html);

        let _ = write!(
            html,
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:.2} H/s</td>\
             <td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            gpu.id,
            escape_html(&gpu.name),
            escape_html(gpu.pci_bus_id.as_str()),
            escape_html(&gpu.status.to_string()),
            gpu.hashrate,
            escape_html(&temp),
            escape_html(&fan),
            escape_html(&power),
            escape_html(&clocks),
            err,
        );
    }

    html.push_str("</tbody></table>");

    let has_any_profile = snap
        .gpus
        .iter()
        .any(|g| snap.gpu_extended_telemetry(g.id).and_then(|e| e.iter_profile).is_some());

    if state.config.iter_profile || has_any_profile {
        html.push_str(
            "<h2 style=\"margin:1.25rem 0 .5rem;font-size:1rem\">Iter Profile Breakdown (--iter-profile)</h2>\
             <table><thead><tr>\
             <th>GPU</th><th>Samples</th><th>prep_ms</th><th>gemm_ms</th><th>d2h_ms</th><th>sync_wait_ms</th><th>blake3_hits</th>\
             </tr></thead><tbody>",
        );
        for gpu in &snap.gpus {
            let prof = snap
                .gpu_extended_telemetry(gpu.id)
                .and_then(|e| e.iter_profile)
                .unwrap_or_default();
            let _ = write!(
                html,
                "<tr><td>{}</td><td>{}</td><td>{:.3}</td><td>{:.3}</td><td>{:.3}</td><td>{:.3}</td><td>{}</td></tr>",
                gpu.id,
                prof.samples,
                prof.prep_ms,
                prof.gemm_ms,
                prof.d2h_ms,
                prof.sync_wait_ms,
                prof.blake3_hits,
            );
        }
        html.push_str("</tbody></table>");
    }

    html.push_str("</body></html>");

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
        .header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'unsafe-inline'",
        )
        .header("X-Content-Type-Options", "nosniff")
        .body(Body::from(html))
        .expect("valid stats HTML response")
}

fn stage_label(stage: RuntimeStage) -> &'static str {
    match stage {
        RuntimeStage::Initializing => "initializing",
        RuntimeStage::VramCheck => "vram_check",
        RuntimeStage::GpuSelftest => "gpu_selftest",
        RuntimeStage::Mining => "mining",
        RuntimeStage::Draining => "draining",
        RuntimeStage::ShuttingDown => "shutting_down",
    }
}

fn format_uptime(secs: u64) -> String {
    let days = secs / 86_400;
    let hours = (secs % 86_400) / 3_600;
    let mins = (secs % 3_600) / 60;
    let rem = secs % 60;
    if days > 0 {
        format!("{days}d {hours:02}h {mins:02}m {rem:02}s")
    } else if hours > 0 {
        format!("{hours}h {mins:02}m {rem:02}s")
    } else {
        format!("{mins}m {rem:02}s")
    }
}

/// Escapes `&`, `<`, `>`, `"`, and `'` for safe HTML text and attribute interpolation.
pub(crate) fn escape_html(input: &str) -> String {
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
