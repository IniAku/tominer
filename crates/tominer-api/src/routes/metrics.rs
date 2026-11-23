//! Prometheus v0.0.4 text exposition endpoint (`GET /metrics`).

use std::fmt::Write as _;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::response::Response;
use http::{header, StatusCode};

use tominer_core::types::PauseReason;

use crate::state::ApiState;

const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// `GET /metrics` -> Prometheus v0.0.4 exposition strictly omitting `None` (`null`) sensors.
pub async fn metrics(State(state): State<Arc<ApiState>>) -> Response {
    let snap = state.snapshot.load();
    let mut out = String::with_capacity(2048);

    // 1. Miner process health & uptime
    out.push_str("# HELP prl_miner_up 1 when the tominer API process is running.\n");
    out.push_str("# TYPE prl_miner_up gauge\n");
    out.push_str("prl_miner_up 1\n");

    out.push_str("# HELP prl_miner_uptime_seconds Worker uptime in seconds.\n");
    out.push_str("# TYPE prl_miner_uptime_seconds gauge\n");
    let _ = writeln!(out, "prl_miner_uptime_seconds {}", snap.uptime);

    out.push_str("# HELP tominer_rig_hashrate_hs Rig-wide PearlHash rate in 1x protocol MACs/s (tiles/s * DAF).\n");
    out.push_str("# TYPE tominer_rig_hashrate_hs gauge\n");
    let _ = writeln!(out, "tominer_rig_hashrate_hs {:.2}", snap.hashrate);

    // 2. Pool state
    out.push_str("# HELP prl_pool_connected 1 when connected and authorized to the active pool.\n");
    out.push_str("# TYPE prl_pool_connected gauge\n");
    let _ = writeln!(
        out,
        "prl_pool_connected{{pool_index=\"{}\",url=\"{}\"}} {}",
        snap.pool.index,
        escape_prom_label(&snap.pool.url),
        u8::from(snap.pool.connected)
    );

    if let Some(diff) = snap.pool.difficulty {
        out.push_str("# HELP prl_pool_difficulty Current pool share difficulty.\n");
        out.push_str("# TYPE prl_pool_difficulty gauge\n");
        let _ = writeln!(out, "prl_pool_difficulty {diff}");
    }

    if let Some(ping) = snap.pool.ping_ms {
        out.push_str("# HELP prl_pool_ping_milliseconds Most recent pool round-trip latency in ms.\n");
        out.push_str("# TYPE prl_pool_ping_milliseconds gauge\n");
        let _ = writeln!(out, "prl_pool_ping_milliseconds {ping}");
    }

    if !snap.gpus.is_empty() {
        // 3. Per-GPU hashrate
        out.push_str("# HELP prl_gpu_hashrate_hs Instant/EWMA PearlHash rate in 1x protocol MACs/s (tiles/s * DAF).\n");
        out.push_str("# TYPE prl_gpu_hashrate_hs gauge\n");
        for g in &snap.gpus {
            let _ = writeln!(
                out,
                "prl_gpu_hashrate_hs{{gpu=\"{}\",pci_bus_id=\"{}\",vendor=\"{}\",arch=\"{}\"}} {:.2}",
                g.id,
                escape_prom_label(g.pci_bus_id.as_str()),
                escape_prom_label(&g.vendor.to_string()),
                escape_prom_label(&g.arch),
                g.hashrate
            );
        }

        // 4. Per-GPU share counters
        out.push_str("# HELP prl_gpu_shares_total Total shares by outcome.\n");
        out.push_str("# TYPE prl_gpu_shares_total counter\n");
        for g in &snap.gpus {
            let pci = escape_prom_label(g.pci_bus_id.as_str());
            let _ = writeln!(
                out,
                "prl_gpu_shares_total{{gpu=\"{}\",pci_bus_id=\"{pci}\",status=\"accepted\"}} {}",
                g.id, g.accepted_shares
            );
            let _ = writeln!(
                out,
                "prl_gpu_shares_total{{gpu=\"{}\",pci_bus_id=\"{pci}\",status=\"rejected\"}} {}",
                g.id, g.invalid_shares
            );
        }
    }

    // 5. Temperatures (strictly omit None)
    let mut temp_lines = String::new();
    for g in &snap.gpus {
        let pci = escape_prom_label(g.pci_bus_id.as_str());
        if let Some(t) = g.sensors.temperature_c {
            let _ = writeln!(
                temp_lines,
                "prl_gpu_temperature_celsius{{gpu=\"{}\",pci_bus_id=\"{pci}\",sensor=\"core\"}} {t:.1}",
                g.id
            );
        }
        if let Some(t) = g.sensors.hotspot_c {
            let _ = writeln!(
                temp_lines,
                "prl_gpu_temperature_celsius{{gpu=\"{}\",pci_bus_id=\"{pci}\",sensor=\"hotspot\"}} {t:.1}",
                g.id
            );
        }
        if let Some(t) = g.sensors.memory_temp_c {
            let _ = writeln!(
                temp_lines,
                "prl_gpu_temperature_celsius{{gpu=\"{}\",pci_bus_id=\"{pci}\",sensor=\"memory\"}} {t:.1}",
                g.id
            );
        }
    }
    if !temp_lines.is_empty() {
        out.push_str("# HELP prl_gpu_temperature_celsius GPU temperature in Celsius (omitted when null).\n");
        out.push_str("# TYPE prl_gpu_temperature_celsius gauge\n");
        out.push_str(&temp_lines);
    }

    // 6. Power draw (strictly omit None)
    let mut power_lines = String::new();
    for g in &snap.gpus {
        if let Some(w) = g.sensors.power_w {
            let pci = escape_prom_label(g.pci_bus_id.as_str());
            let _ = writeln!(
                power_lines,
                "prl_gpu_power_watts{{gpu=\"{}\",pci_bus_id=\"{pci}\"}} {w:.1}",
                g.id
            );
        }
    }
    if !power_lines.is_empty() {
        out.push_str("# HELP prl_gpu_power_watts GPU board power draw in Watts (omitted when null).\n");
        out.push_str("# TYPE prl_gpu_power_watts gauge\n");
        out.push_str(&power_lines);
    }

    // 7. Fan duty % (strictly omit None)
    let mut fan_lines = String::new();
    for g in &snap.gpus {
        if let Some(pct) = g.sensors.fan_pct {
            let pci = escape_prom_label(g.pci_bus_id.as_str());
            let _ = writeln!(
                fan_lines,
                "prl_gpu_fan_percent{{gpu=\"{}\",pci_bus_id=\"{pci}\"}} {pct}",
                g.id
            );
        }
    }
    if !fan_lines.is_empty() {
        out.push_str("# HELP prl_gpu_fan_percent GPU fan duty percentage (omitted when null).\n");
        out.push_str("# TYPE prl_gpu_fan_percent gauge\n");
        out.push_str(&fan_lines);
    }

    // 8. Clock frequencies (strictly omit None)
    let mut clock_lines = String::new();
    for g in &snap.gpus {
        let pci = escape_prom_label(g.pci_bus_id.as_str());
        if let Some(mhz) = g.sensors.core_clock_mhz {
            let _ = writeln!(
                clock_lines,
                "prl_gpu_clock_mhz{{gpu=\"{}\",pci_bus_id=\"{pci}\",domain=\"core\"}} {mhz}",
                g.id
            );
        }
        if let Some(mhz) = g.sensors.mem_clock_mhz {
            let _ = writeln!(
                clock_lines,
                "prl_gpu_clock_mhz{{gpu=\"{}\",pci_bus_id=\"{pci}\",domain=\"mem\"}} {mhz}",
                g.id
            );
        }
    }
    if !clock_lines.is_empty() {
        out.push_str("# HELP prl_gpu_clock_mhz Active GPU clock frequency in MHz (omitted when null).\n");
        out.push_str("# TYPE prl_gpu_clock_mhz gauge\n");
        out.push_str(&clock_lines);
    }

    if !snap.gpus.is_empty() {
        // 9. Pause mask reasons
        out.push_str("# HELP prl_gpu_paused 1 if GPU is paused by the given reason.\n");
        out.push_str("# TYPE prl_gpu_paused gauge\n");
        for g in &snap.gpus {
            let pci = escape_prom_label(g.pci_bus_id.as_str());
            for reason in [PauseReason::Thermal, PauseReason::Schedule, PauseReason::Api] {
                let active = u8::from(g.paused_by.contains(&reason));
                let _ = writeln!(
                    out,
                    "prl_gpu_paused{{gpu=\"{}\",pci_bus_id=\"{pci}\",reason=\"{reason}\"}} {active}",
                    g.id
                );
            }
        }

        // 10. Explicit lifecycle state
        out.push_str("# HELP prl_gpu_state 1 for the active lifecycle state of each GPU.\n");
        out.push_str("# TYPE prl_gpu_state gauge\n");
        for g in &snap.gpus {
            let pci = escape_prom_label(g.pci_bus_id.as_str());
            let _ = writeln!(
                out,
                "prl_gpu_state{{gpu=\"{}\",pci_bus_id=\"{pci}\",state=\"{}\"}} 1",
                g.id, g.status
            );
        }
    }

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, PROMETHEUS_CONTENT_TYPE)
        .body(Body::from(out))
        .expect("valid prometheus metrics response")
}

fn escape_prom_label(val: &str) -> String {
    let mut out = String::with_capacity(val.len());
    for ch in val.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}
