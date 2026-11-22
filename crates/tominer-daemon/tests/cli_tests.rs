//! CLI-01 integration tests for fail-fast `exit 2` / `exit 1`, non-PTY pipe safety,
//! `init-config`, `--list-devices`, and bare `--dns-over-https` parsing.

use std::process::{Command, Stdio};
use std::time::Instant;

use tominer_core::types::DeviceListReport;

fn tominer_bin() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tominer"));
    // Isolate from ambient TOMINER_* environment variables.
    for (k, _) in std::env::vars() {
        if k.starts_with("TOMINER_") {
            cmd.env_remove(k);
        }
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd
}

#[test]
fn cli_tier1_syntax_and_range_errors_exit_2() {
    let cases: &[(&str, &[&str])] = &[
        (
            "main-pool-reconnect 1m",
            &[
                "-o",
                "stratum+tcp://127.0.0.1:3333",
                "-u",
                "prl1qtest",
                "--main-pool-reconnect",
                "1m",
            ],
        ),
        (
            "api-port 99999",
            &[
                "-o",
                "stratum+tcp://127.0.0.1:3333",
                "-u",
                "prl1qtest",
                "--api-port",
                "99999",
            ],
        ),
        (
            "gpu-fan 110",
            &[
                "-o",
                "stratum+tcp://127.0.0.1:3333",
                "-u",
                "prl1qtest",
                "--gpu-fan",
                "110",
            ],
        ),
        (
            "gpu-vddc-offset 50",
            &[
                "-o",
                "stratum+tcp://127.0.0.1:3333",
                "-u",
                "prl1qtest",
                "--gpu-vddc-offset",
                "50",
            ],
        ),
        (
            "schedule 12:00-12:00",
            &[
                "-o",
                "stratum+tcp://127.0.0.1:3333",
                "-u",
                "prl1qtest",
                "--schedule",
                "12:00-12:00",
            ],
        ),
        (
            "timezone IANA rejected",
            &[
                "-o",
                "stratum+tcp://127.0.0.1:3333",
                "-u",
                "prl1qtest",
                "--timezone",
                "America/New_York",
            ],
        ),
        (
            "proprietary scheme rejected",
            &["-o", "stratum+proprietary://x:1", "-u", "prl1qtest"],
        ),
        ("unknown flag --bogus", &["--bogus"]),
        (
            "whitespace in worker",
            &[
                "-o",
                "stratum+tcp://127.0.0.1:3333",
                "-u",
                "prl1qtest",
                "-w",
                "bad worker",
            ],
        ),
        ("missing url/user in mining mode", &[]),
        (
            "invalid dns-over-https mode",
            &[
                "-o",
                "stratum+tcp://127.0.0.1:3333",
                "-u",
                "prl1qtest",
                "--dns-over-https",
                "bogus",
            ],
        ),
    ];

    let empty_cwd = tempfile::tempdir().unwrap();
    for &(label, args) in cases {
        let out = tominer_bin()
            .current_dir(empty_cwd.path())
            .args(args)
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "case '{label}' expected exit 2, got {:?}; stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn bare_dns_over_https_does_not_swallow_following_flag() {
    // `--dns-over-https -o stratum+tcp://127.0.0.1:3333 -u prl1qtest --api-control all`
    // If `--dns-over-https` swallowed `-o`, we'd get exit 2 (missing url / bad doh mode).
    // Because it does NOT swallow `-o`, it parses cleanly and reaches Tier 2 semantic check
    // (`--api-control all` without `--api-key`), returning exit 1!
    let empty_cwd = tempfile::tempdir().unwrap();
    let out = tominer_bin()
        .current_dir(empty_cwd.path())
        .args([
            "--dns-over-https",
            "-o",
            "stratum+tcp://127.0.0.1:3333",
            "-u",
            "prl1qtest",
            "--api-control",
            "all",
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(1),
        "expected Tier 2 exit 1 (proving -o was not swallowed by --dns-over-https), stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn cli_tier2_semantic_errors_exit_1() {
    let tmp = tempfile::tempdir().unwrap();
    let missing_cfg = tmp.path().join("nonexistent.toml");
    let missing_hook = tmp.path().join("no-such-hook.sh");

    let cases: Vec<(&str, Vec<String>)> = vec![
        (
            "api-control all without api-key",
            vec![
                "-o".into(),
                "stratum+tcp://127.0.0.1:3333".into(),
                "-u".into(),
                "prl1qtest".into(),
                "--api-control".into(),
                "all".into(),
            ],
        ),
        (
            "api-control with -a 0",
            vec![
                "-o".into(),
                "stratum+tcp://127.0.0.1:3333".into(),
                "-u".into(),
                "prl1qtest".into(),
                "--api-control".into(),
                "pause".into(),
                "--api-key".into(),
                "k".into(),
                "-a".into(),
                "0".into(),
            ],
        ),
        (
            "gpu-temp-start >= gpu-temp-stop",
            vec![
                "-o".into(),
                "stratum+tcp://127.0.0.1:3333".into(),
                "-u".into(),
                "prl1qtest".into(),
                "--gpu-temp-start".into(),
                "80".into(),
                "--gpu-temp-stop".into(),
                "75".into(),
            ],
        ),
        (
            "gpu-fan-min >= gpu-fan-max",
            vec![
                "-o".into(),
                "stratum+tcp://127.0.0.1:3333".into(),
                "-u".into(),
                "prl1qtest".into(),
                "--gpu-fan-min".into(),
                "80".into(),
                "--gpu-fan-max".into(),
                "80".into(),
            ],
        ),
        (
            "mixed device index and PCI",
            vec![
                "-o".into(),
                "stratum+tcp://127.0.0.1:3333".into(),
                "-u".into(),
                "prl1qtest".into(),
                "-d".into(),
                "0,09:00.0".into(),
            ],
        ),
        (
            "missing explicit -c config",
            vec!["-c".into(), missing_cfg.to_string_lossy().into_owned()],
        ),
        (
            "strict-thermals + gpu-sensors-disable",
            vec![
                "-o".into(),
                "stratum+tcp://127.0.0.1:3333".into(),
                "-u".into(),
                "prl1qtest".into(),
                "--strict-thermals".into(),
                "--gpu-sensors-disable".into(),
            ],
        ),
        (
            "strict DoH with hostname doh-url",
            vec![
                "-o".into(),
                "stratum+tcp://127.0.0.1:3333".into(),
                "-u".into(),
                "prl1qtest".into(),
                "--dns-over-https".into(),
                "strict".into(),
                "--doh-url".into(),
                "https://dns.google/dns-query".into(),
            ],
        ),
        (
            "missing startup-script",
            vec![
                "-o".into(),
                "stratum+tcp://127.0.0.1:3333".into(),
                "-u".into(),
                "prl1qtest".into(),
                "--startup-script".into(),
                missing_hook.to_string_lossy().into_owned(),
            ],
        ),
    ];

    for (label, args) in cases {
        let out = tominer_bin()
            .current_dir(tmp.path())
            .args(&args)
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(1),
            "case '{label}' expected exit 1, got {:?}; stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn non_pty_list_devices_json_and_table_complete_fast() {
    let start = Instant::now();
    let out = tominer_bin()
        .args(["--list-devices", "--json"])
        .output()
        .unwrap();
    let elapsed = start.elapsed();

    assert_eq!(out.status.code(), Some(0));
    assert!(
        elapsed.as_millis() < 500,
        "--list-devices --json took {:?}",
        elapsed
    );

    let report: DeviceListReport = serde_json::from_slice(&out.stdout).expect("valid JSON report");
    assert_eq!(report.schema_version, 1);

    let table_out = tominer_bin().args(["--list-devices"]).output().unwrap();
    assert_eq!(table_out.status.code(), Some(0));
    let table_str = String::from_utf8_lossy(&table_out.stdout);
    assert!(table_str.contains("PCI BUS ID"));
}

#[test]
fn non_pty_init_config_generates_and_respects_force() {
    let tmp = tempfile::tempdir().unwrap();
    let out_path = tmp.path().join("config.toml");

    let start = Instant::now();
    let out = tominer_bin()
        .args([
            "init-config",
            "--output",
            &out_path.to_string_lossy(),
            "--url",
            "stratum+tcp://127.0.0.1:3333",
            "--user",
            "prl1qtestwallet",
            "--worker",
            "rig0",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(start.elapsed().as_millis() < 500);
    assert!(out_path.is_file());

    let content = std::fs::read_to_string(&out_path).unwrap();
    assert!(content.contains("stratum+tcp://127.0.0.1:3333"));
    assert!(content.contains("prl1qtestwallet"));
    assert!(content.contains("rig0"));

    // Second run without --force fails with exit 1.
    let second = tominer_bin()
        .args(["init-config", "--output", &out_path.to_string_lossy()])
        .output()
        .unwrap();
    assert_eq!(second.status.code(), Some(1));

    // With --force succeeds with exit 0.
    let forced = tominer_bin()
        .args([
            "init-config",
            "--output",
            &out_path.to_string_lossy(),
            "--force",
        ])
        .output()
        .unwrap();
    assert_eq!(forced.status.code(), Some(0));
}

#[test]
fn tune_invalid_loss_and_range_errors_exit_2() {
    let cases: &[(&str, &[&str])] = &[
        ("loss 0", &["tune", "--device", "0", "--loss", "0"]),
        ("loss 26", &["tune", "--device", "0", "--loss", "26"]),
        (
            "tune-loss alias 0",
            &["tune", "--device", "0", "--tune-loss", "0"],
        ),
        (
            "step-secs 10",
            &["tune", "--device", "0", "--step-secs", "10"],
        ),
        (
            "temp-limit 99",
            &["tune", "--device", "0", "--temp-limit", "99"],
        ),
    ];

    for (label, args) in cases {
        let out = tominer_bin().args(*args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for tune case '{label}', got {:?}, stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
