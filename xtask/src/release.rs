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
    audit_binary_privacy_bytes, audit_elf64_bytes, audit_pe32_plus_basic_bytes,
    audit_pe32_plus_bytes, audit_workspace_hygiene, Elf64AuditReport, HardeningError,
    PeAuditReport, WorkspaceHygieneReport,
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

    #[error("required release binary not found: '{0}' (run `cargo xtask build-release` first)")]
    MissingReleaseBinary(PathBuf),

    #[error("cargo release build failed with exit code {0:?}")]
    BuildFailed(Option<i32>),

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
    pub privacy_clean: bool,
    #[serde(flatten)]
    pub audit: BinaryAuditKind,
}

#[derive(Debug, Serialize)]
pub struct VerifiedBundleSummary {
    pub path: String,
    pub build_id: String,
    pub entry_count: usize,
    pub bundle_sha256: String,
    pub privacy_clean: bool,
}

#[derive(Debug, Serialize)]
pub struct BuildReleaseReport {
    pub status: &'static str,
    pub target: Option<String>,
    pub self_contained: bool,
    pub verify_ran: bool,
    pub binaries: Vec<AuditedBinaryReport>,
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

fn resolve_target_base(root: &Path) -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .map(|p| if p.is_absolute() { p } else { root.join(p) })
        .unwrap_or_else(|| root.join("target"))
}

fn target_exe_ext(target: Option<&str>) -> &'static str {
    match target {
        Some(t) if t.contains("windows") => ".exe",
        Some(_) => "",
        None => std::env::consts::EXE_SUFFIX,
    }
}

fn target_is_mingw_gnu(target: Option<&str>) -> bool {
    match target {
        Some(t) => t.contains("windows-gnu"),
        None => cfg!(all(target_os = "windows", target_env = "gnu")),
    }
}

fn target_is_linux(target: Option<&str>) -> bool {
    match target {
        Some(t) => t.contains("linux"),
        None => cfg!(target_os = "linux"),
    }
}

fn target_is_windows_msvc(target: Option<&str>) -> bool {
    match target {
        Some(t) => t.contains("windows-msvc"),
        None => cfg!(all(target_os = "windows", target_env = "msvc")),
    }
}

pub fn run_build_release(
    root: &Path,
    target: Option<&str>,
    self_contained: bool,
    verify: bool,
    json_output: bool,
) -> Result<(), ReleaseError> {
    let root_str = root
        .to_string_lossy()
        .trim_end_matches(['/', '\\'])
        .to_string();
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()
        .map(|s| s.trim_end_matches(['/', '\\']).to_string())
        .filter(|s| !s.is_empty());
    let cargo_home = std::env::var("CARGO_HOME")
        .ok()
        .or_else(|| home.as_ref().map(|h| format!("{h}/.cargo")))
        .map(|s| s.trim_end_matches(['/', '\\']).to_string())
        .filter(|s| !s.is_empty());
    let rustup_home = std::env::var("RUSTUP_HOME")
        .ok()
        .or_else(|| home.as_ref().map(|h| format!("{h}/.rustup")))
        .map(|s| s.trim_end_matches(['/', '\\']).to_string())
        .filter(|s| !s.is_empty());

    let mut rustflags: Vec<String> = if let Ok(encoded) = std::env::var("CARGO_ENCODED_RUSTFLAGS") {
        encoded
            .split('\x1f')
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect()
    } else if let Ok(raw) = std::env::var("RUSTFLAGS") {
        raw.split_whitespace().map(ToString::to_string).collect()
    } else {
        Vec::new()
    };

    if let Some(h) = &home {
        rustflags.push(format!("--remap-path-prefix={h}=/build"));
    }
    if let Some(ch) = &cargo_home {
        rustflags.push(format!("--remap-path-prefix={ch}=/cargo"));
    }
    if let Some(rh) = &rustup_home {
        rustflags.push(format!("--remap-path-prefix={rh}=/rustup"));
    }
    rustflags.push(format!("--remap-path-prefix={root_str}=/src"));
    rustflags.push("--remap-path-scope=all".to_string());
    rustflags.push("-C".to_string());
    rustflags.push("strip=symbols".to_string());
    if target_is_linux(target) {
        rustflags.push("-C".to_string());
        rustflags.push("link-arg=-Wl,-z,relro,-z,now".to_string());
        rustflags.push("-C".to_string());
        rustflags.push("link-arg=-Wl,-z,noexecstack".to_string());
    } else if target_is_windows_msvc(target) {
        rustflags.push("-C".to_string());
        rustflags.push("control-flow-guard=yes".to_string());
    }

    let mut c_prefix_flags = Vec::new();
    if let Some(h) = &home {
        c_prefix_flags.push(format!("-ffile-prefix-map={h}=/build"));
    }
    if let Some(ch) = &cargo_home {
        c_prefix_flags.push(format!("-ffile-prefix-map={ch}=/cargo"));
    }
    c_prefix_flags.push(format!("-ffile-prefix-map={root_str}=/src"));
    let c_prefix_str = c_prefix_flags.join(" ");
    let merge_c_flags = |var: &str| -> String {
        match std::env::var(var) {
            Ok(existing) if !existing.trim().is_empty() => format!("{existing} {c_prefix_str}"),
            _ => c_prefix_str.clone(),
        }
    };

    let mut cmd = Command::new("cargo");
    cmd.current_dir(root)
        .args([
            "build",
            "--release",
            "-p",
            "tominer-daemon",
            "-p",
            "tominer-oc-helper",
        ])
        .env_remove("RUSTFLAGS")
        .env("CARGO_ENCODED_RUSTFLAGS", rustflags.join("\x1f"))
        .env("CARGO_INCREMENTAL", "0")
        .env("CFLAGS", merge_c_flags("CFLAGS"))
        .env("CXXFLAGS", merge_c_flags("CXXFLAGS"));

    if self_contained {
        cmd.args(["--features", "tominer-daemon/self-contained"]);
    }

    if let Some(t) = target {
        cmd.args(["--target", t]);
        let underscored = t.replace('-', "_");
        let c_target_var = format!("CFLAGS_{underscored}");
        let cxx_target_var = format!("CXXFLAGS_{underscored}");
        cmd.env(&c_target_var, merge_c_flags(&c_target_var))
            .env(&cxx_target_var, merge_c_flags(&cxx_target_var));
    }

    let status = cmd.status().map_err(|source| ReleaseError::Io {
        path: PathBuf::from("cargo"),
        source,
    })?;
    if !status.success() {
        return Err(ReleaseError::BuildFailed(status.code()));
    }

    let target_base = resolve_target_base(root);
    let profile_dir = match target {
        Some(t) => target_base.join(t).join("release"),
        None => target_base.join("release"),
    };
    let is_mingw_gnu = target_is_mingw_gnu(target);
    let exe_ext = target_exe_ext(target);

    let mut built_paths = Vec::with_capacity(2);
    for name in ["tominer", "tominer-oc-helper"] {
        let p = profile_dir.join(format!("{name}{exe_ext}"));
        if !p.is_file() {
            return Err(ReleaseError::MissingReleaseBinary(p));
        }
        built_paths.push(p);
    }

    let mut binaries = Vec::with_capacity(built_paths.len());
    if verify {
        for bin_path in &built_paths {
            binaries.push(audit_binary_file(bin_path, Some(root), true, !is_mingw_gnu)?);
        }
    } else {
        for bin_path in &built_paths {
            let bytes = fs::read(bin_path).map_err(|source| ReleaseError::Io {
                path: bin_path.clone(),
                source,
            })?;
            let sha256 = hex::encode(Sha256::digest(&bytes));
            let audit = if bytes.starts_with(b"MZ") {
                BinaryAuditKind::Pe32Plus(audit_pe32_plus_basic_bytes(&bytes)?)
            } else {
                BinaryAuditKind::Elf64(audit_elf64_bytes(&bytes)?)
            };
            binaries.push(AuditedBinaryReport {
                path: bin_path.display().to_string(),
                sha256,
                privacy_clean: false,
                audit,
            });
        }
    }

    let report = BuildReleaseReport {
        status: "ok",
        target: target.map(ToString::to_string),
        self_contained,
        verify_ran: verify,
        binaries,
    };

    if json_output {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        println!(
            "build-release PASSED: target={}, self_contained={}, verify={}, {} binary(ies)",
            target.unwrap_or("host"),
            self_contained,
            verify,
            report.binaries.len()
        );
        for b in &report.binaries {
            println!("  {} (sha256={}, privacy_clean={})", b.path, b.sha256, b.privacy_clean);
        }
    }

    Ok(())
}

pub fn run_verify_release(
    root: &Path,
    target: Option<&str>,
    bins: &[PathBuf],
    prlkbs: &[PathBuf],
    json_output: bool,
) -> Result<(), ReleaseError> {
    let hygiene = audit_workspace_hygiene(root)?;

    let target_bins = resolve_target_bins(root, target, bins)?;
    let enforce_pe_dll_chars = !target_is_mingw_gnu(target);
    let mut binaries = Vec::with_capacity(target_bins.len());
    for bin_path in target_bins {
        let bin_enforce_pe = enforce_pe_dll_chars
            && !bin_path
                .to_string_lossy()
                .contains("windows-gnu");
        binaries.push(audit_binary_file(&bin_path, Some(root), true, bin_enforce_pe)?);
    }

    let target_bundles = resolve_target_bundles(root, prlkbs)?;
    let mut bundles = Vec::with_capacity(target_bundles.len());
    for bundle_path in target_bundles {
        bundles.push(verify_bundle_file(&bundle_path, Some(root))?);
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
    target: Option<&str>,
    self_contained: bool,
    out_dir: &Path,
    json_output: bool,
) -> Result<(), ReleaseError> {
    let hygiene = audit_workspace_hygiene(root)?;
    let _ = hygiene;

    let target_base = resolve_target_base(root);
    let profile_dir = match target {
        Some(t) => target_base.join(t).join("release"),
        None => target_base.join("release"),
    };
    let exe_ext = target_exe_ext(target);
    let enforce_pe_dll_chars = !target_is_mingw_gnu(target);

    let main_name = format!("tominer{exe_ext}");
    let main_bin = profile_dir.join(&main_name);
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
    let _ = audit_binary_file(&main_bin, Some(root), true, enforce_pe_dll_chars)?;
    stage_file(&main_bin, out_dir, &main_name, &mut staged)?;

    // Audit and stage optional helper binary.
    let oc_name = format!("tominer-oc-helper{exe_ext}");
    let oc_bin = profile_dir.join(&oc_name);
    if oc_bin.is_file() {
        let _ = audit_binary_file(&oc_bin, Some(root), true, enforce_pe_dll_chars)?;
        stage_file(&oc_bin, out_dir, &oc_name, &mut staged)?;
    }

    // Stage optional presets.toml.
    for candidate in ["presets.toml", "config/presets.toml"] {
        let p = root.join(candidate);
        if p.is_file() {
            stage_file(&p, out_dir, "presets.toml", &mut staged)?;
            break;
        }
    }

    // Stage release documentation & license files when present.
    for doc_name in ["README.md", "CHANGELOG.md", "LICENSE"] {
        let p = root.join(doc_name);
        if p.is_file() {
            stage_file(&p, out_dir, doc_name, &mut staged)?;
        }
    }

    // Verify and stage optional external .prlkb kernel bundles (omitted when self-contained).
    if !self_contained {
        let prlkb_dir = target_base.join("prlkb");
        for bundle_name in ["tominer-hip.prlkb", "tominer-cuda.prlkb"] {
            let bundle_path = prlkb_dir.join(bundle_name);
            if bundle_path.is_file() {
                let _ = verify_bundle_file(&bundle_path, Some(root))?;
                stage_file(&bundle_path, out_dir, bundle_name, &mut staged)?;
            }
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

    // Audit any built binaries on disk (preferring release; privacy gate enforced on release binaries only).
    let target_base = resolve_target_base(root);
    let exe_ext = target_exe_ext(None);
    let enforce_pe_dll_chars = !target_is_mingw_gnu(None);
    let mut candidate_bins = Vec::new();
    for (dir, name, check_privacy) in [
        ("release", "tominer", true),
        ("release", "tominer-oc-helper", true),
        ("debug", "tominer", false),
        ("debug", "tominer-oc-helper", false),
        ("debug", "xtask", false),
    ] {
        let p = target_base.join(dir).join(format!("{name}{exe_ext}"));
        if p.is_file() {
            candidate_bins.push((p, check_privacy));
        }
    }

    let mut binaries = Vec::with_capacity(candidate_bins.len());
    for (bin_path, check_privacy) in candidate_bins {
        binaries.push(audit_binary_file(
            &bin_path,
            Some(root),
            check_privacy,
            enforce_pe_dll_chars,
        )?);
    }

    let target_bundles = resolve_target_bundles(root, &[])?;
    let mut bundles = Vec::with_capacity(target_bundles.len());
    for bundle_path in target_bundles {
        bundles.push(verify_bundle_file(&bundle_path, Some(root))?);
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

fn resolve_target_bins(
    root: &Path,
    target: Option<&str>,
    explicit: &[PathBuf],
) -> Result<Vec<PathBuf>, ReleaseError> {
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

    let target_base = resolve_target_base(root);
    let profile_dir = match target {
        Some(t) => target_base.join(t).join("release"),
        None => target_base.join("release"),
    };
    let exe_ext = target_exe_ext(target);
    let mut out = Vec::new();
    for name in ["tominer", "tominer-oc-helper"] {
        let p = profile_dir.join(format!("{name}{exe_ext}"));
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

    let prlkb_dir = resolve_target_base(root).join("prlkb");
    let mut out = Vec::new();
    for name in ["tominer-hip.prlkb", "tominer-cuda.prlkb"] {
        let p = prlkb_dir.join(name);
        if p.is_file() {
            out.push(p);
        }
    }
    Ok(out)
}

fn audit_binary_file(
    path: &Path,
    workspace_root: Option<&Path>,
    check_privacy: bool,
    enforce_pe_dll_chars: bool,
) -> Result<AuditedBinaryReport, ReleaseError> {
    let bytes = fs::read(path).map_err(|source| ReleaseError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if check_privacy {
        audit_binary_privacy_bytes(&bytes, workspace_root)?;
    }
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let audit = if bytes.starts_with(b"MZ") {
        let pe_report = if enforce_pe_dll_chars {
            audit_pe32_plus_bytes(&bytes)?
        } else {
            audit_pe32_plus_basic_bytes(&bytes)?
        };
        BinaryAuditKind::Pe32Plus(pe_report)
    } else {
        BinaryAuditKind::Elf64(audit_elf64_bytes(&bytes)?)
    };

    Ok(AuditedBinaryReport {
        path: path.display().to_string(),
        sha256,
        privacy_clean: check_privacy,
        audit,
    })
}

fn verify_bundle_file(
    path: &Path,
    workspace_root: Option<&Path>,
) -> Result<VerifiedBundleSummary, ReleaseError> {
    let bytes = fs::read(path).map_err(|source| ReleaseError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    audit_binary_privacy_bytes(&bytes, workspace_root)?;
    let verified = verify_prlkb(&bytes)?;
    let bundle_sha256 = hex::encode(Sha256::digest(&bytes));
    Ok(VerifiedBundleSummary {
        path: path.display().to_string(),
        build_id: verified.manifest.build_id,
        entry_count: verified.manifest.entries.len(),
        bundle_sha256,
        privacy_clean: true,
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
