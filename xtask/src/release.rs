//! Release verification, deterministic packaging (`SHA256SUMS`), and `ci-all` orchestration (Milestone M4).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::bundle_prlkb::{verify_prlkb, BundleError};
use crate::hardening_check::{
    audit_elf64_bytes, audit_pe32_plus_bytes, audit_workspace_hygiene, Elf64AuditReport,
    HardeningError, PeAuditReport, WorkspaceHygieneReport,
};

#[derive(Debug, Error)]
pub enum ReleaseError {
    #[error("I/O error at '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("hardening check failed: {0}")]
    Hardening(#[from] HardeningError),

    #[error("bundle verification failed: {0}")]
    Bundle(#[from] BundleError),

    #[error("required release binary not found: '{0}' (run `cargo build --release` first)")]
    MissingReleaseBinary(PathBuf),

    #[error("`cargo test --workspace --all-features` failed with exit code {0:?}")]
    TestsFailed(Option<i32>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "format", rename_all = "snake_case")]
pub enum BinaryAuditKind {
    Elf64(Elf64AuditReport),
    Pe32Plus(PeAuditReport),
}

#[derive(Debug, Serialize)]
pub struct AuditedBinaryReport {
    pub path: String,
    pub sha256: String,
    #[serde(flatten)]
    pub audit: BinaryAuditKind,
}

#[derive(Debug, Serialize)]
pub struct VerifiedBundleSummary {
    pub path: String,
    pub build_id: String,
    pub entry_count: usize,
    pub bundle_sha256: String,
}

#[derive(Debug, Serialize)]
pub struct VerifyReleaseReport {
    pub status: &'static str,
    pub hygiene: WorkspaceHygieneReport,
    pub binaries: Vec<AuditedBinaryReport>,
    pub bundles: Vec<VerifiedBundleSummary>,
}

#[derive(Debug, Serialize)]
pub struct PackageReleaseReport {
    pub status: &'static str,
    pub out_dir: String,
    pub files: Vec<String>,
    pub sha256sums_path: String,
}

#[derive(Debug, Serialize)]
pub struct CiAllReport {
    pub status: &'static str,
    pub hygiene: WorkspaceHygieneReport,
    pub workspace_tests_run: bool,
    pub binaries: Vec<AuditedBinaryReport>,
    pub bundles: Vec<VerifiedBundleSummary>,
}

pub fn run_verify_release(
    root: &Path,
    bins: &[PathBuf],
    prlkbs: &[PathBuf],
    json_output: bool,
) -> Result<(), ReleaseError> {
    let hygiene = audit_workspace_hygiene(root)?;

    let target_bins = resolve_target_bins(root, bins)?;
    let mut binaries = Vec::with_capacity(target_bins.len());
    for bin_path in target_bins {
        binaries.push(audit_binary_file(&bin_path)?);
    }

    let target_bundles = resolve_target_bundles(root, prlkbs)?;
    let mut bundles = Vec::with_capacity(target_bundles.len());
    for bundle_path in target_bundles {
        bundles.push(verify_bundle_file(&bundle_path)?);
    }

    let report = VerifyReleaseReport {
        status: "ok",
        hygiene,
        binaries,
        bundles,
    };

    if json_output {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        println!(
            "verify-release PASSED: {} .rs files clean, {} binary(ies) audited, {} .prlkb bundle(s) verified",
            report.hygiene.scanned_rs_files,
            report.binaries.len(),
            report.bundles.len()
        );
        for b in &report.binaries {
            match &b.audit {
                BinaryAuditKind::Elf64(e) => {
                    println!(
                        "  [ELF64] {} (PIE={}, RELRO={}, NX={}, CET_IBT={}, CET_SHSTK={}, DT_NEEDED={:?})",
                        b.path, e.pie, e.full_relro, e.nx_stack, e.cet_ibt, e.cet_shstk, e.dt_needed
                    );
                }
                BinaryAuditKind::Pe32Plus(p) => {
                    println!(
                        "  [PE32+] {} (ASLR={}, HIGH_ENTROPY={}, NX={}, CFG={}, sections={})",
                        b.path, p.dynamic_base, p.high_entropy_va, p.nx_compat, p.guard_cf, p.section_count
                    );
                }
            }
        }
    }

    Ok(())
}

pub fn run_package_release(
    root: &Path,
    out_dir: &Path,
    json_output: bool,
) -> Result<(), ReleaseError> {
    let hygiene = audit_workspace_hygiene(root)?;
    let _ = hygiene;

    let main_bin = root.join("target/release/tominer");
    if !main_bin.is_file() {
        return Err(ReleaseError::MissingReleaseBinary(main_bin));
    }

    if out_dir.exists() {
        fs::remove_dir_all(out_dir).map_err(|source| ReleaseError::Io {
            path: out_dir.to_path_buf(),
            source,
        })?;
    }
    fs::create_dir_all(out_dir).map_err(|source| ReleaseError::Io {
        path: out_dir.to_path_buf(),
        source,
    })?;

    let mut staged: BTreeMap<String, Vec<u8>> = BTreeMap::new();

    // Audit and stage primary binary.
    let _ = audit_binary_file(&main_bin)?;
    stage_file(&main_bin, out_dir, "tominer", &mut staged)?;

    // Audit and stage optional helper binary.
    let oc_bin = root.join("target/release/tominer-oc-helper");
    if oc_bin.is_file() {
        let _ = audit_binary_file(&oc_bin)?;
        stage_file(&oc_bin, out_dir, "tominer-oc-helper", &mut staged)?;
    }

    // Stage optional presets.toml.
    for candidate in ["presets.toml", "config/presets.toml"] {
        let p = root.join(candidate);
        if p.is_file() {
            stage_file(&p, out_dir, "presets.toml", &mut staged)?;
            break;
        }
    }

    // Verify and stage optional .prlkb kernel bundles.
    for bundle_name in ["tominer-hip.prlkb", "tominer-cuda.prlkb"] {
        let bundle_path = root.join("target/prlkb").join(bundle_name);
        if bundle_path.is_file() {
            let _ = verify_bundle_file(&bundle_path)?;
            stage_file(&bundle_path, out_dir, bundle_name, &mut staged)?;
        }
    }

    // Stage deploy/ templates if present.
    let deploy_dir = root.join("deploy");
    if deploy_dir.is_dir() {
        stage_dir_recursive(&deploy_dir, out_dir, "deploy", &mut staged)?;
    }

    // Write deterministic SHA256SUMS sorted by relative path.
    let mut sums_content = String::new();
    let mut files = Vec::with_capacity(staged.len());
    for (rel_path, bytes) in &staged {
        let digest = hex::encode(Sha256::digest(bytes));
        sums_content.push_str(&format!("{digest}  {rel_path}\n"));
        files.push(rel_path.clone());
    }

    let sums_path = out_dir.join("SHA256SUMS");
    fs::write(&sums_path, sums_content).map_err(|source| ReleaseError::Io {
        path: sums_path.clone(),
        source,
    })?;

    let report = PackageReleaseReport {
        status: "ok",
        out_dir: out_dir.display().to_string(),
        files,
        sha256sums_path: sums_path.display().to_string(),
    };

    if json_output {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        println!(
            "packaged release bundle in '{}' ({} files, SHA256SUMS written)",
            report.out_dir,
            report.files.len()
        );
    }
    Ok(())
}

pub fn run_ci_all(root: &Path, skip_tests: bool, json_output: bool) -> Result<(), ReleaseError> {
    let hygiene = audit_workspace_hygiene(root)?;

    if !skip_tests {
        let status = Command::new("cargo")
            .args(["test", "--workspace", "--all-features"])
            .current_dir(root)
            .status()
            .map_err(|source| ReleaseError::Io {
                path: PathBuf::from("cargo"),
                source,
            })?;
        if !status.success() {
            return Err(ReleaseError::TestsFailed(status.code()));
        }
    }

    // Audit any built binaries on disk (preferring release, falling back to debug).
    let mut candidate_bins = Vec::new();
    for rel in [
        "target/release/tominer",
        "target/release/tominer-oc-helper",
        "target/debug/tominer",
        "target/debug/tominer-oc-helper",
        "target/debug/xtask",
    ] {
        let p = root.join(rel);
        if p.is_file() {
            candidate_bins.push(p);
        }
    }

    let mut binaries = Vec::with_capacity(candidate_bins.len());
    for bin_path in candidate_bins {
        binaries.push(audit_binary_file(&bin_path)?);
    }

    let target_bundles = resolve_target_bundles(root, &[])?;
    let mut bundles = Vec::with_capacity(target_bundles.len());
    for bundle_path in target_bundles {
        bundles.push(verify_bundle_file(&bundle_path)?);
    }

    let report = CiAllReport {
        status: "ok",
        hygiene,
        workspace_tests_run: !skip_tests,
        binaries,
        bundles,
    };

    if json_output {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        println!(
            "ci-all PASSED: {} .rs files clean, workspace tests {}, {} binary(ies) audited, {} bundle(s) verified",
            report.hygiene.scanned_rs_files,
            if skip_tests { "skipped" } else { "passed" },
            report.binaries.len(),
            report.bundles.len()
        );
    }

    Ok(())
}

fn resolve_target_bins(root: &Path, explicit: &[PathBuf]) -> Result<Vec<PathBuf>, ReleaseError> {
    if !explicit.is_empty() {
        let mut out = Vec::with_capacity(explicit.len());
        for p in explicit {
            let resolved = if p.is_absolute() {
                p.clone()
            } else {
                root.join(p)
            };
            if !resolved.is_file() {
                return Err(ReleaseError::MissingReleaseBinary(resolved));
            }
            out.push(resolved);
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    for rel in ["target/release/tominer", "target/release/tominer-oc-helper"] {
        let p = root.join(rel);
        if p.is_file() {
            out.push(p);
        }
    }
    Ok(out)
}

fn resolve_target_bundles(root: &Path, explicit: &[PathBuf]) -> Result<Vec<PathBuf>, ReleaseError> {
    if !explicit.is_empty() {
        let mut out = Vec::with_capacity(explicit.len());
        for p in explicit {
            let resolved = if p.is_absolute() {
                p.clone()
            } else {
                root.join(p)
            };
            if !resolved.is_file() {
                return Err(ReleaseError::Io {
                    path: resolved,
                    source: std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "bundle file not found",
                    ),
                });
            }
            out.push(resolved);
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    for rel in [
        "target/prlkb/tominer-hip.prlkb",
        "target/prlkb/tominer-cuda.prlkb",
    ] {
        let p = root.join(rel);
        if p.is_file() {
            out.push(p);
        }
    }
    Ok(out)
}

fn audit_binary_file(path: &Path) -> Result<AuditedBinaryReport, ReleaseError> {
    let bytes = fs::read(path).map_err(|source| ReleaseError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let audit = if bytes.starts_with(b"MZ") {
        BinaryAuditKind::Pe32Plus(audit_pe32_plus_bytes(&bytes)?)
    } else {
        BinaryAuditKind::Elf64(audit_elf64_bytes(&bytes)?)
    };

    Ok(AuditedBinaryReport {
        path: path.display().to_string(),
        sha256,
        audit,
    })
}

fn verify_bundle_file(path: &Path) -> Result<VerifiedBundleSummary, ReleaseError> {
    let bytes = fs::read(path).map_err(|source| ReleaseError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let verified = verify_prlkb(&bytes)?;
    let bundle_sha256 = hex::encode(Sha256::digest(&bytes));
    Ok(VerifiedBundleSummary {
        path: path.display().to_string(),
        build_id: verified.manifest.build_id,
        entry_count: verified.manifest.entries.len(),
        bundle_sha256,
    })
}

fn stage_file(
    src: &Path,
    out_dir: &Path,
    rel_dest: &str,
    staged: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), ReleaseError> {
    let dest = out_dir.join(rel_dest);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|source| ReleaseError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let bytes = fs::read(src).map_err(|source| ReleaseError::Io {
        path: src.to_path_buf(),
        source,
    })?;
    fs::write(&dest, &bytes).map_err(|source| ReleaseError::Io {
        path: dest.clone(),
        source,
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(src) {
            let mode = meta.permissions().mode();
            let _ = fs::set_permissions(&dest, fs::Permissions::from_mode(mode));
        }
    }

    staged.insert(rel_dest.replace('\\', "/"), bytes);
    Ok(())
}

fn stage_dir_recursive(
    src_dir: &Path,
    out_dir: &Path,
    rel_prefix: &str,
    staged: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), ReleaseError> {
    let mut entries: Vec<PathBuf> = fs::read_dir(src_dir)
        .map_err(|source| ReleaseError::Io {
            path: src_dir.to_path_buf(),
            source,
        })?
        .flatten()
        .map(|e| e.path())
        .collect();
    entries.sort();

    for path in entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let rel = format!("{rel_prefix}/{name}");
        if path.is_dir() {
            stage_dir_recursive(&path, out_dir, &rel, staged)?;
        } else if path.is_file() {
            stage_file(&path, out_dir, &rel, staged)?;
        }
    }
    Ok(())
}
