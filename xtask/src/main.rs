//! `tominer` workspace automation (`cargo xtask ...`).

mod bundle_prlkb;
mod hardening_check;
mod hipcc;
mod nvcc;
mod release;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};

use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::bundle_prlkb::{verify_prlkb, BundleError};
use crate::hipcc::{build_hip_bundle, resolve_targets, HipBuildError, HipBuildOptions};
use crate::nvcc::{build_cuda_bundle, NvccBuildError, NvccBuildOptions};
use crate::release::{
    run_build_release, run_ci_all, run_package_release, run_verify_release, ReleaseError,
};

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

    #[error("forbidden hygiene/policy patterns found in crates/:\n{0}")]
    ForbiddenPatterns(String),

    #[error("`cargo test --workspace --all-features` failed with exit code {0:?}")]
    TestsFailed(Option<i32>),

    #[error("HIP kernel build failed: {0}")]
    HipBuild(#[from] HipBuildError),

    #[error("CUDA kernel build failed: {0}")]
    NvccBuild(#[from] NvccBuildError),

    #[error("bundle verification failed: {0}")]
    Bundle(#[from] BundleError),

    #[error("release verification/packaging failed: {0}")]
    Release(#[from] ReleaseError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum KernelVendor {
    Amd,
    #[value(alias = "nvidia")]
    Cuda,
    All,
}

#[derive(Debug, Parser)]
#[command(name = "xtask", about = "tominer workspace CI, kernel build, and release verification")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run Milestone M0 hygiene, dependency-DAG, and workspace test verification.
    CiM0 {
        /// Skip executing `cargo test --workspace --all-features` (static checks only).
        #[arg(long)]
        skip_tests: bool,
        /// Emit machine-readable JSON report to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Offline CUDA (`nvcc`) and HIP (`amdclang++`) kernel compilation matrix (Milestone M1/M2).
    BuildKernels {
        /// GPU vendor kernel suite to compile (`cuda`, `amd`, or `all`; `nvidia` accepted as alias for `cuda`).
        #[arg(long, value_enum, default_value_t = KernelVendor::Amd)]
        vendor: KernelVendor,
        /// Comma-separated target list (e.g. `gfx1030,gfx1031` or `sm_89,compute_89`).
        #[arg(long, value_delimiter = ',')]
        targets: Option<Vec<String>>,
        /// Include RDNA3 (`gfx1100..1103`) and RDNA4 (`gfx1200..1201`) in addition to RDNA2.
        #[arg(long)]
        all_amd: bool,
        /// Output `.prlkb` bundle path (defaults to `target/prlkb/tominer-{hip,cuda}.prlkb`).
        #[arg(long)]
        output: Option<PathBuf>,
        /// Keep intermediate `.hsaco`/`.cubin`/`.ptx` object files under `target/prlkb/`.
        #[arg(long)]
        keep_intermediates: bool,
        /// Validate source files and print planned CUDA build matrix without invoking `nvcc`.
        #[arg(long)]
        dry_run: bool,
        /// Compile NVIDIA PTX fallback entries via `clang++` NVPTX backend (no `nvcc` required).
        #[arg(long)]
        clang_ptx: bool,
        /// Emit machine-readable JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Package or verify plain SHA-256 `.prlkb` kernel bundles (Milestone M1/M4).
    Bundle {
        /// Verify an existing `.prlkb` bundle file instead of building one.
        #[arg(long)]
        verify: Option<PathBuf>,
        /// GPU vendor bundle to build when `--verify` is not specified.
        #[arg(long, value_enum, default_value_t = KernelVendor::Amd)]
        vendor: KernelVendor,
        /// Comma-separated target list when building a bundle.
        #[arg(long, value_delimiter = ',')]
        targets: Option<Vec<String>>,
        /// Include RDNA3 and RDNA4 targets when building an AMD bundle.
        #[arg(long)]
        all_amd: bool,
        /// Output `.prlkb` bundle path.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Emit machine-readable JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Build path-remapped, symbol-stripped release binaries and audit zero host-path leakage.
    BuildRelease {
        /// Optional Cargo target triple (e.g. `x86_64-pc-windows-gnu`).
        #[arg(long)]
        target: Option<String>,
        /// Enable `tominer-daemon/self-contained` to embed zstd-compressed `.prlkb` bundles inside `tominer`.
        #[arg(long)]
        self_contained: bool,
        /// Skip post-build hardening & privacy verification.
        #[arg(long)]
        skip_verify: bool,
        /// Emit machine-readable JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Verify release binary hardening (`PIE`, `Full RELRO`, `NX`, `CET/CFG`) & hygiene (Milestone M4).
    VerifyRelease {
        /// Optional Cargo target triple (e.g. `x86_64-pc-windows-gnu`).
        #[arg(long)]
        target: Option<String>,
        /// Specific binary path(s) to audit (defaults to `target/release/tominer` and `target/release/tominer-oc-helper` if present).
        #[arg(long = "bin")]
        bins: Vec<PathBuf>,
        /// Specific `.prlkb` bundle path(s) to verify (defaults to `target/prlkb/*.prlkb` if present).
        #[arg(long = "prlkb")]
        prlkbs: Vec<PathBuf>,
        /// Emit machine-readable JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Stage reproducible release bundle and generate deterministic `SHA256SUMS` (Milestone M4).
    PackageRelease {
        /// Optional Cargo target triple (e.g. `x86_64-pc-windows-gnu`).
        #[arg(long)]
        target: Option<String>,
        /// Omit external `.prlkb` bundle files (for binaries built with `--self-contained`).
        #[arg(long)]
        self_contained: bool,
        /// Output staging directory (defaults to `target/release-bundle`).
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Emit machine-readable JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Run full workspace CI (`ci-m0` + hygiene + ELF64 hardening audit on built binaries) (Milestone M4).
    CiAll {
        /// Skip executing `cargo test --workspace --all-features`.
        #[arg(long)]
        skip_tests: bool,
        /// Emit machine-readable JSON summary to stdout.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Serialize)]
struct CiM0Report {
    status: &'static str,
    core_deps_checked: bool,
    scanned_rs_files: usize,
    workspace_tests_run: bool,
}

#[derive(Debug, Serialize)]
struct BuildKernelsJsonReport {
    status: &'static str,
    vendor: &'static str,
    output_path: String,
    build_id: String,
    compiler_version: String,
    targets: Vec<String>,
    entry_count: usize,
    total_bytes: usize,
    bundle_sha256: String,
}

#[derive(Debug, Serialize)]
struct VerifyBundleJsonReport {
    status: &'static str,
    path: String,
    build_id: String,
    format_version: u32,
    kernel_abi_version: u32,
    entry_count: usize,
    total_bytes: usize,
    bundle_sha256: String,
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::CiM0 { skip_tests, json } => run_ci_m0(skip_tests, json),
        Commands::BuildKernels {
            vendor,
            targets,
            all_amd,
            output,
            keep_intermediates,
            dry_run,
            clang_ptx,
            json,
        } => run_build_kernels(
            vendor,
            targets,
            all_amd,
            output,
            keep_intermediates,
            dry_run,
            clang_ptx,
            json,
        ),
        Commands::Bundle {
            verify,
            vendor,
            targets,
            all_amd,
            output,
            json,
        } => {
            if let Some(path) = verify {
                run_verify_bundle(&path, json)
            } else {
                run_build_kernels(vendor, targets, all_amd, output, false, false, false, json)
            }
        }
        Commands::BuildRelease {
            target,
            self_contained,
            skip_verify,
            json,
        } => find_workspace_root().and_then(|root| {
            run_build_release(&root, target.as_deref(), self_contained, !skip_verify, json)
                .map_err(XtaskError::from)
        }),
        Commands::VerifyRelease {
            target,
            bins,
            prlkbs,
            json,
        } => find_workspace_root().and_then(|root| {
            run_verify_release(&root, target.as_deref(), &bins, &prlkbs, json)
                .map_err(XtaskError::from)
        }),
        Commands::PackageRelease {
            target,
            self_contained,
            out_dir,
            json,
        } => find_workspace_root().and_then(|root| {
            let dest = out_dir.unwrap_or_else(|| root.join("target/release-bundle"));
            run_package_release(&root, target.as_deref(), self_contained, &dest, json)
                .map_err(XtaskError::from)
        }),
        Commands::CiAll { skip_tests, json } => find_workspace_root()
            .and_then(|root| run_ci_all(&root, skip_tests, json).map_err(XtaskError::from)),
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

#[allow(clippy::too_many_arguments)]
fn run_build_kernels(
    vendor: KernelVendor,
    targets: Option<Vec<String>>,
    all_amd: bool,
    output: Option<PathBuf>,
    keep_intermediates: bool,
    dry_run: bool,
    clang_ptx: bool,
    json_output: bool,
) -> Result<(), XtaskError> {
    let root = find_workspace_root()?;
    match vendor {
        KernelVendor::Amd => {
            run_build_amd(&root, targets.as_deref(), all_amd, output, keep_intermediates, json_output)
        }
        KernelVendor::Cuda => {
            run_build_cuda(&root, targets, output, keep_intermediates, dry_run, clang_ptx, json_output)
        }
        KernelVendor::All => {
            run_build_amd(&root, None, all_amd, None, keep_intermediates, json_output)?;
            run_build_cuda(&root, None, None, keep_intermediates, dry_run, clang_ptx, json_output)?;
            Ok(())
        }
    }
}

fn run_build_amd(
    root: &Path,
    targets: Option<&[String]>,
    all_amd: bool,
    output: Option<PathBuf>,
    keep_intermediates: bool,
    json_output: bool,
) -> Result<(), XtaskError> {
    let resolved_targets = resolve_targets(targets, all_amd);
    let output_path = output.unwrap_or_else(|| root.join("target/prlkb/tominer-hip.prlkb"));
    let opts = HipBuildOptions {
        targets: resolved_targets,
        output_path,
        keep_intermediates,
    };
    let report = build_hip_bundle(root, &opts)?;
    if json_output {
        let payload = BuildKernelsJsonReport {
            status: "ok",
            vendor: "amd",
            output_path: report.output_path.display().to_string(),
            build_id: report.build_id,
            compiler_version: report.compiler_version,
            targets: report.targets,
            entry_count: report.entry_count,
            total_bytes: report.total_bytes,
            bundle_sha256: report.bundle_sha256,
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
    } else {
        println!(
            "built AMD HIP bundle '{}' ({} entries, {} bytes, sha256={})",
            report.output_path.display(),
            report.entry_count,
            report.total_bytes,
            report.bundle_sha256
        );
        println!("  build_id: {}", report.build_id);
        println!("  compiler: {}", report.compiler_version);
        println!("  targets:  {}", report.targets.join(", "));
    }
    Ok(())
}

fn run_build_cuda(
    root: &Path,
    targets: Option<Vec<String>>,
    output: Option<PathBuf>,
    keep_intermediates: bool,
    dry_run: bool,
    clang_ptx: bool,
    json_output: bool,
) -> Result<(), XtaskError> {
    let output_path = output.unwrap_or_else(|| root.join("target/prlkb/tominer-cuda.prlkb"));
    let opts = NvccBuildOptions {
        targets,
        output_path,
        keep_intermediates,
        dry_run,
        clang_ptx,
    };
    let report = build_cuda_bundle(root, &opts)?;
    if json_output {
        let payload = BuildKernelsJsonReport {
            status: if report.dry_run { "dry_run" } else { "ok" },
            vendor: "cuda",
            output_path: report.output_path.display().to_string(),
            build_id: report.build_id,
            compiler_version: report.compiler_version,
            targets: report.targets,
            entry_count: report.entry_count,
            total_bytes: report.total_bytes,
            bundle_sha256: report.bundle_sha256,
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
    } else if report.dry_run {
        println!(
            "CUDA dry-run matrix validated: {} planned entries -> '{}'",
            report.entry_count,
            report.output_path.display()
        );
        println!("  build_id: {}", report.build_id);
        println!("  targets:  {}", report.targets.join(", "));
        for spec in &report.planned_artifacts {
            println!(
                "  - {:34} ({:10} {:9} {:12}) <- {}",
                spec.artifact_id,
                spec.arch,
                spec.format.as_manifest_str(),
                spec.profile,
                spec.source_file
            );
        }
    } else {
        println!(
            "built NVIDIA CUDA bundle '{}' ({} entries, {} bytes, sha256={})",
            report.output_path.display(),
            report.entry_count,
            report.total_bytes,
            report.bundle_sha256
        );
        println!("  build_id: {}", report.build_id);
        println!("  compiler: {}", report.compiler_version);
        println!("  targets:  {}", report.targets.join(", "));
    }
    Ok(())
}

fn run_verify_bundle(path: &Path, json_output: bool) -> Result<(), XtaskError> {
    let bytes = fs::read(path).map_err(|source| XtaskError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let verified = verify_prlkb(&bytes)?;
    let bundle_sha256 = hex::encode(Sha256::digest(&bytes));
    if json_output {
        let payload = VerifyBundleJsonReport {
            status: "ok",
            path: path.display().to_string(),
            build_id: verified.manifest.build_id,
            format_version: verified.format_version,
            kernel_abi_version: verified.kernel_abi_version,
            entry_count: verified.manifest.entries.len(),
            total_bytes: bytes.len(),
            bundle_sha256,
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
    } else {
        println!(
            "verified '{}' OK: {} entries, {} bytes, build_id={}, sha256={}",
            path.display(),
            verified.manifest.entries.len(),
            bytes.len(),
            verified.manifest.build_id,
            bundle_sha256
        );
    }
    Ok(())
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
