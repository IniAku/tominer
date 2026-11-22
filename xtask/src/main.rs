//! `tominer` workspace automation (`cargo xtask ...`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};

use clap::{Parser, Subcommand};
use serde::Serialize;
use thiserror::Error;

const FORBIDDEN_CORE_DEPS: &[&str] = &[
    "tokio",
    "axum",
    "hyper",
    "rustls",
    "libloading",
    "reqwest",
];

const FORBIDDEN_SOURCE_PATTERNS: &[(&str, &str)] = &[
    ("Command::new(\"wget\")", "external wget subprocess call"),
    ("Command::new(\"curl\")", "external curl subprocess call"),
    ("telemetry.invalid.example", "third-party third-party call-home domain"),
    ("devfee.invalid.example", "third-party third-party call-home domain"),
    ("oc.invalid.example", "third-party OC call-home domain"),
    ("EXIT_DEV_FEE", "prohibited dev-fee exit constant"),
    ("exit(71)", "prohibited exit 71 emission"),
];

#[derive(Debug, Error)]
enum XtaskError {
    #[error("failed to locate workspace root from '{0}'")]
    WorkspaceRootNotFound(PathBuf),

    #[error("I/O error at '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse TOML '{path}': {detail}")]
    TomlParse { path: PathBuf, detail: String },

    #[error("forbidden dependencies found in crates/tominer-core/Cargo.toml: {0}")]
    ForbiddenCoreDeps(String),

    #[error("forbidden clean-room patterns found in crates/:\n{0}")]
    ForbiddenPatterns(String),

    #[error("`cargo test --workspace --all-features` failed with exit code {0:?}")]
    TestsFailed(Option<i32>),
}

#[derive(Debug, Parser)]
#[command(name = "xtask", about = "tominer workspace CI, kernel build, and release verification")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run Milestone M0 clean-room, dependency-DAG, and workspace test verification.
    CiM0 {
        /// Skip executing `cargo test --workspace --all-features` (static checks only).
        #[arg(long)]
        skip_tests: bool,
        /// Emit machine-readable JSON report to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Offline CUDA (`nvcc`) and HIP (`hipcc`) kernel compilation matrix (Milestone M1).
    BuildKernels,

    /// Package compiled CUBIN/PTX/HSACO objects into plain SHA-256 `.prlkb` bundle (Milestone M1/M4).
    Bundle,

    /// Verify release binary hardening (`PIE`, `Full RELRO`, `NX`, `CET/CFG`) (Milestone M4).
    VerifyRelease,
}

#[derive(Debug, Serialize)]
struct CiM0Report {
    status: &'static str,
    core_deps_checked: bool,
    scanned_rs_files: usize,
    workspace_tests_run: bool,
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::CiM0 { skip_tests, json } => run_ci_m0(skip_tests, json),
        Commands::BuildKernels => {
            println!("xtask build-kernels: scheduled for Milestone M1 (offline nvcc/hipcc kernel matrix).");
            Ok(())
        }
        Commands::Bundle => {
            println!("xtask bundle: scheduled for Milestone M1/M4 (plain SHA-256 PRLKB-BUNDLE-V1 builder).");
            Ok(())
        }
        Commands::VerifyRelease => {
            println!("xtask verify-release: scheduled for Milestone M4 (PIE + Full RELRO + NX + CET/CFG gate).");
            Ok(())
        }
    };

    if let Err(err) = res {
        eprintln!("xtask error: {err}");
        process::exit(1);
    }
}

fn find_workspace_root() -> Result<PathBuf, XtaskError> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| XtaskError::WorkspaceRootNotFound(manifest_dir.clone()))?;
    if root.join("Cargo.toml").is_file() && root.join("crates").is_dir() {
        Ok(root)
    } else {
        Err(XtaskError::WorkspaceRootNotFound(root))
    }
}

fn run_ci_m0(skip_tests: bool, json_output: bool) -> Result<(), XtaskError> {
    let root = find_workspace_root()?;
    check_core_dependencies(&root.join("crates/tominer-core/Cargo.toml"))?;
    let scanned_rs_files = scan_sources_for_forbidden_patterns(&root.join("crates"))?;

    if !skip_tests {
        let status = Command::new("cargo")
            .args(["test", "--workspace", "--all-features"])
            .current_dir(&root)
            .status()
            .map_err(|source| XtaskError::Io {
                path: PathBuf::from("cargo"),
                source,
            })?;
        if !status.success() {
            return Err(XtaskError::TestsFailed(status.code()));
        }
    }

    let report = CiM0Report {
        status: "ok",
        core_deps_checked: true,
        scanned_rs_files,
        workspace_tests_run: !skip_tests,
    };

    if json_output {
        let serialized = serde_json::to_string_pretty(&report).unwrap_or_default();
        println!("{serialized}");
    } else {
        println!(
            "ci-m0 PASSED: core DAG clean, {scanned_rs_files} .rs files clean, workspace tests {}",
            if skip_tests { "skipped" } else { "passed" }
        );
    }
    Ok(())
}

fn check_core_dependencies(manifest_path: &Path) -> Result<(), XtaskError> {
    let raw = fs::read_to_string(manifest_path).map_err(|source| XtaskError::Io {
        path: manifest_path.to_path_buf(),
        source,
    })?;
    let doc: toml::Value = toml::from_str(&raw).map_err(|e| XtaskError::TomlParse {
        path: manifest_path.to_path_buf(),
        detail: e.to_string(),
    })?;

    let mut violations = Vec::new();
    if let Some(deps) = doc.get("dependencies").and_then(toml::Value::as_table) {
        for &forbidden in FORBIDDEN_CORE_DEPS {
            if deps.contains_key(forbidden) {
                violations.push(forbidden.to_string());
            }
        }
    }
    if let Some(targets) = doc.get("target").and_then(toml::Value::as_table) {
        for (target_name, target_tbl) in targets {
            if let Some(deps) = target_tbl.get("dependencies").and_then(toml::Value::as_table) {
                for &forbidden in FORBIDDEN_CORE_DEPS {
                    if deps.contains_key(forbidden) {
                        violations.push(format!("{target_name}:{forbidden}"));
                    }
                }
            }
        }
    }

    if !violations.is_empty() {
        return Err(XtaskError::ForbiddenCoreDeps(violations.join(", ")));
    }
    Ok(())
}

fn scan_sources_for_forbidden_patterns(crates_dir: &Path) -> Result<usize, XtaskError> {
    let mut rs_files = Vec::new();
    collect_rs_files(crates_dir, &mut rs_files)?;

    let mut hits = Vec::new();
    for file in &rs_files {
        let content = fs::read_to_string(file).map_err(|source| XtaskError::Io {
            path: file.clone(),
            source,
        })?;
        for (idx, line) in content.lines().enumerate() {
            for &(pattern, reason) in FORBIDDEN_SOURCE_PATTERNS {
                if line.contains(pattern) {
                    hits.push(format!(
                        "  {}:{}: matched '{}' ({})",
                        file.display(),
                        idx + 1,
                        pattern,
                        reason
                    ));
                }
            }
        }
    }

    if !hits.is_empty() {
        return Err(XtaskError::ForbiddenPatterns(hits.join("\n")));
    }
    Ok(rs_files.len())
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), XtaskError> {
    let entries = fs::read_dir(dir).map_err(|source| XtaskError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_core_deps_and_sources_pass_ci_m0() {
        let root = find_workspace_root().unwrap();
        check_core_dependencies(&root.join("crates/tominer-core/Cargo.toml")).unwrap();
        let count = scan_sources_for_forbidden_patterns(&root.join("crates")).unwrap();
        assert!(count > 0, "expected to scan workspace .rs files");
    }

    #[test]
    fn forbidden_core_dep_is_detected() {
        let dir = std::env::temp_dir().join(format!("tominer_xtask_dep_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let manifest = dir.join("Cargo.toml");
        fs::write(
            &manifest,
            "[package]\nname = \"dummy\"\nversion = \"0.1.0\"\n[dependencies]\ntokio = \"1\"\n",
        )
        .unwrap();

        let err = check_core_dependencies(&manifest).unwrap_err();
        assert!(matches!(err, XtaskError::ForbiddenCoreDeps(ref s) if s.contains("tokio")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn forbidden_source_pattern_is_detected() {
        let dir = std::env::temp_dir().join(format!("tominer_xtask_src_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let bad_rs = dir.join("bad.rs");
        fs::write(&bad_rs, "fn f() { std::process::exit(71); }\n").unwrap();

        let err = scan_sources_for_forbidden_patterns(&dir).unwrap_err();
        assert!(matches!(err, XtaskError::ForbiddenPatterns(ref s) if s.contains("exit(71)")));
        let _ = fs::remove_dir_all(&dir);
    }
}
