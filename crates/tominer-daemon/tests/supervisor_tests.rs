//! SUP-01 integration tests exercising real supervisor + spawned worker processes,
//! `PRLI` `socketpair` IPC, exit-code FSM (`70`/`72`/`73`/`74`), stale fault log purging,
//! clean-run reset, `--isolate-gpus` single-GPU fault isolation, and Linux `PR_SET_PDEATHSIG`
//! zero-orphan enforcement on `SIGKILL`.

#![cfg(feature = "test-harness")]

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;
#[cfg(target_os = "linux")]
use std::time::Instant;

use serde::Deserialize;
use tominer_core::config::{write_overlay_atomic, ConfigOverlay, OverlayConfigSection};

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct TraceRecord {
    pid: u32,
    assigned_pci: Option<String>,
    prior_fault_count: u32,
    prior_freeze_count: u32,
    vram_quarantine_required: bool,
    reconfig_count: u32,
    env_device_faults: String,
    #[allow(dead_code)]
    env_freeze_counts: String,
    resolved_url: String,
    resolved_user: String,
}

fn base_supervisor_cmd(state_dir: &Path, trace_file: &Path, scenario: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tominer"));
    for (k, _) in std::env::vars() {
        if k.starts_with("TOMINER_") {
            cmd.env_remove(k);
        }
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("TOMINER_TEST_SCENARIO", scenario)
        .env("TOMINER_TEST_TRACE_FILE", trace_file)
        .args([
            "-o",
            "stratum+tcp://127.0.0.1:3333",
            "-u",
            "prl1qtest",
            "-a",
            "0",
            "--state-dir",
            &state_dir.to_string_lossy(),
        ]);
    cmd
}

fn read_traces(trace_file: &Path) -> Vec<TraceRecord> {
    let Ok(raw) = fs::read_to_string(trace_file) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<TraceRecord>(l).ok())
        .collect()
}

#[cfg(target_os = "linux")]
fn wait_for_trace_count(trace_file: &Path, expected: usize, timeout: Duration) -> Vec<TraceRecord> {
    let deadline = Instant::now() + timeout;
    loop {
        let traces = read_traces(trace_file);
        if traces.len() >= expected {
            return traces;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {expected} trace records (got {})",
            traces.len()
        );
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[cfg(target_os = "linux")]
fn is_pid_alive(pid: u32) -> bool {
    let proc_dir = Path::new("/proc").join(pid.to_string());
    if !proc_dir.exists() {
        return false;
    }
    // Check stat for zombie ('Z') state; a zombie is already terminated.
    if let Ok(stat) = fs::read_to_string(proc_dir.join("stat")) {
        if let Some(after_comm) = stat.rsplit_once(')') {
            if let Some(state_ch) = after_comm.1.trim_start().chars().next() {
                if state_ch == 'Z' {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(target_os = "linux")]
fn wait_until_pid_dead(pid: u32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if !is_pid_alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    !is_pid_alive(pid)
}

#[test]
fn sup_exit_70_is_terminal_without_restart() {
    let tmp = tempfile::tempdir().unwrap();
    let trace_file = tmp.path().join("trace.jsonl");

    let out = base_supervisor_cmd(tmp.path(), &trace_file, "retire_70")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(70));

    let traces = read_traces(&trace_file);
    assert_eq!(traces.len(), 1, "exit 70 must not restart worker");
}

#[test]
fn sup_exit_72_writes_fault_log_purges_stale_and_restarts_with_quarantine() {
    let tmp = tempfile::tempdir().unwrap();
    let trace_file = tmp.path().join("trace.jsonl");

    // Pre-seed a stale fault log and wait 1.1s so TOMINER_TEST_STALE_LOG_SECS=1 purges it.
    let stale_log = tmp.path().join("tominer-fault-stale-999.json");
    fs::write(&stale_log, r#"{"pci_bus_id":"0000:09:00.0"}"#).unwrap();
    std::thread::sleep(Duration::from_millis(1100));

    let out = base_supervisor_cmd(tmp.path(), &trace_file, "fault_72_then_ok")
        .env("TOMINER_TEST_STALE_LOG_SECS", "1")
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    assert!(!stale_log.exists(), "stale fault log should have been purged");

    let traces = read_traces(&trace_file);
    assert_eq!(traces.len(), 2);
    assert_eq!(traces[0].prior_fault_count, 0);
    assert!(!traces[0].vram_quarantine_required);
    assert_eq!(traces[1].prior_fault_count, 1);
    assert!(traces[1].vram_quarantine_required);
    assert!(
        traces[1].env_device_faults.contains("0000:09:00.0=1"),
        "expected env_device_faults to contain 0000:09:00.0=1, got {:?}",
        traces[1].env_device_faults
    );
}

#[test]
fn sup_exit_73_reloads_overlay_and_enforces_hourly_cap() {
    let tmp = tempfile::tempdir().unwrap();
    let trace_file = tmp.path().join("trace.jsonl");

    // Write config.toml + config.overlay.json; CLI omits -o/-u so overlay wins!
    let cfg_path = tmp.path().join("config.toml");
    fs::write(
        &cfg_path,
        r#"
schema_version = 1
[pool]
urls = ["stratum+tcp://127.0.0.1:3333"]
user = "toml_wallet"
[api]
bind = "127.0.0.1:4068"
key = "secret"
control = ["config"]
"#,
    )
    .unwrap();

    let overlay = ConfigOverlay {
        version: 1,
        written_at: "2026-11-22T00:00:00Z".to_string(),
        by: "test".to_string(),
        config: Some(OverlayConfigSection {
            pools: Some(vec!["stratum+tcp://127.0.0.1:4444".to_string()]),
            user: Some("overlay_wallet".to_string()),
            worker: None,
            password: None,
        }),
        oc: None,
    };
    write_overlay_atomic(tmp.path(), &overlay).unwrap();

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tominer"));
    for (k, _) in std::env::vars() {
        if k.starts_with("TOMINER_") {
            cmd.env_remove(k);
        }
    }
    let out = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("TOMINER_TEST_SCENARIO", "reload_73_then_ok")
        .env("TOMINER_TEST_TRACE_FILE", &trace_file)
        .args([
            "-c",
            &cfg_path.to_string_lossy(),
            "--state-dir",
            &tmp.path().to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let traces = read_traces(&trace_file);
    assert_eq!(traces.len(), 2);
    assert_eq!(traces[0].reconfig_count, 0);
    assert_eq!(traces[1].reconfig_count, 1);
    assert_eq!(traces[1].resolved_url, "stratum+tcp://127.0.0.1:4444");
    assert_eq!(traces[1].resolved_user, "overlay_wallet");

    // Hourly cap test: cap=2 -> initial + 2 reloads = 3 runs, 3rd exit 73 rejected with exit 1.
    let cap_trace = tmp.path().join("cap_trace.jsonl");
    let cap_out = base_supervisor_cmd(tmp.path(), &cap_trace, "reload_73_loop")
        .env("TOMINER_TEST_MAX_RECONFIGS_PER_HOUR", "2")
        .output()
        .unwrap();
    assert_eq!(cap_out.status.code(), Some(1));
    assert_eq!(read_traces(&cap_trace).len(), 3);
}

#[test]
fn sup_exit_74_restarts_and_resets_counter_after_clean_run() {
    let tmp = tempfile::tempdir().unwrap();
    let trace_file = tmp.path().join("trace.jsonl");

    // Basic exit 74 restart.
    let out = base_supervisor_cmd(tmp.path(), &trace_file, "freeze_74_then_ok")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    let traces = read_traces(&trace_file);
    assert_eq!(traces.len(), 2);
    assert_eq!(traces[0].prior_freeze_count, 0);
    assert_eq!(traces[1].prior_freeze_count, 1);
    assert!(!traces[1].vram_quarantine_required);

    // Clean-run counter reset: max-gpu-restarts=1, clean_run_secs=1, two 1.1s runs exit 74 ->
    // each resets counter before incrementing to 1, so 3rd attempt succeeds with exit 0!
    let reset_trace = tmp.path().join("reset_trace.jsonl");
    let out_reset = base_supervisor_cmd(tmp.path(), &reset_trace, "freeze_74_clean_reset")
        .args(["--max-gpu-restarts", "1"])
        .env("TOMINER_TEST_CLEAN_RUN_SECS", "1")
        .output()
        .unwrap();
    assert_eq!(
        out_reset.status.code(),
        Some(0),
        "clean-run reset should prevent exhausting max-gpu-restarts=1; stderr={}",
        String::from_utf8_lossy(&out_reset.stderr)
    );
    let reset_traces = read_traces(&reset_trace);
    assert_eq!(reset_traces.len(), 3);
    assert_eq!(reset_traces[1].prior_freeze_count, 1);
    assert_eq!(reset_traces[2].prior_freeze_count, 1);
}

#[cfg(target_os = "linux")]
#[test]
fn sup_sigkill_parent_kills_shared_worker_via_pdeathsig() {
    let tmp = tempfile::tempdir().unwrap();
    let trace_file = tmp.path().join("trace.jsonl");

    let mut sup = base_supervisor_cmd(tmp.path(), &trace_file, "sleep_until_parent_death")
        .spawn()
        .unwrap();

    let traces = wait_for_trace_count(&trace_file, 1, Duration::from_secs(5));
    let worker_pid = traces[0].pid;
    assert!(is_pid_alive(worker_pid), "worker {worker_pid} should be alive");

    // SIGKILL the supervisor directly.
    sup.kill().unwrap();
    let _ = sup.wait();

    assert!(
        wait_until_pid_dead(worker_pid, Duration::from_secs(2)),
        "worker {worker_pid} lingered after supervisor SIGKILL (PR_SET_PDEATHSIG failed)"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn sup_isolate_gpus_sigkill_and_single_gpu_fault_isolation() {
    let tmp = tempfile::tempdir().unwrap();

    // 1. SIGKILL supervisor in --isolate-gpus mode -> BOTH workers die via PR_SET_PDEATHSIG.
    let kill_trace = tmp.path().join("iso_kill_trace.jsonl");
    let mut sup = base_supervisor_cmd(tmp.path(), &kill_trace, "sleep_until_parent_death")
        .args(["--isolate-gpus"])
        .env("TOMINER_TEST_ISOLATE_DEVICES", "0000:01:00.0,0000:09:00.0")
        .spawn()
        .unwrap();

    let traces = wait_for_trace_count(&kill_trace, 2, Duration::from_secs(5));
    let pids: Vec<u32> = traces.iter().map(|t| t.pid).collect();
    for &pid in &pids {
        assert!(is_pid_alive(pid), "isolated worker {pid} should be alive");
    }

    sup.kill().unwrap();
    let _ = sup.wait();

    for &pid in &pids {
        assert!(
            wait_until_pid_dead(pid, Duration::from_secs(2)),
            "isolated worker {pid} lingered after supervisor SIGKILL"
        );
    }

    // 2. Single-GPU exit 72 restarts ONLY 0000:01:00.0 while 0000:09:00.0 keeps exact same PID.
    let fault_trace = tmp.path().join("iso_fault_trace.jsonl");
    let mut sup2 = base_supervisor_cmd(tmp.path(), &fault_trace, "isolate_gpu_fault_single")
        .args(["--isolate-gpus"])
        .env("TOMINER_TEST_ISOLATE_DEVICES", "0000:01:00.0,0000:09:00.0")
        .spawn()
        .unwrap();

    // Expect 3 trace entries: initial 01:00.0, initial 09:00.0, respawned 01:00.0.
    let traces2 = wait_for_trace_count(&fault_trace, 3, Duration::from_secs(5));

    let gpu0_runs: Vec<&TraceRecord> = traces2
        .iter()
        .filter(|t| t.assigned_pci.as_deref() == Some("0000:01:00.0"))
        .collect();
    let gpu1_runs: Vec<&TraceRecord> = traces2
        .iter()
        .filter(|t| t.assigned_pci.as_deref() == Some("0000:09:00.0"))
        .collect();

    assert_eq!(gpu0_runs.len(), 2, "0000:01:00.0 should have restarted once");
    assert_eq!(gpu1_runs.len(), 1, "0000:09:00.0 must NOT have restarted");
    assert_ne!(gpu0_runs[0].pid, gpu0_runs[1].pid);
    assert!(gpu0_runs[1].vram_quarantine_required);
    assert_eq!(gpu0_runs[1].prior_fault_count, 1);

    let healthy_sibling_pid = gpu1_runs[0].pid;
    let respawned_gpu0_pid = gpu0_runs[1].pid;
    assert!(
        is_pid_alive(healthy_sibling_pid),
        "healthy sibling worker {healthy_sibling_pid} must remain alive"
    );

    // Send SIGTERM to supervisor for clean shutdown of both workers.
    // SAFETY: `sup2.id()` is our live child supervisor process.
    unsafe {
        libc::kill(sup2.id() as libc::pid_t, libc::SIGTERM);
    }
    let status = sup2.wait().unwrap();
    assert_eq!(status.code(), Some(0));
    assert!(wait_until_pid_dead(
        healthy_sibling_pid,
        Duration::from_secs(2)
    ));
    assert!(wait_until_pid_dead(
        respawned_gpu0_pid,
        Duration::from_secs(2)
    ));
}
