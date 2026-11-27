use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const PRLKB_HEADER_MAGIC: &[u8; 16] = b"PRLKB-BUNDLE-V1\0";
const PRLKB_FOOTER_MAGIC: &[u8; 8] = b"PRLKBIX1";

enum BundleSelection {
    Disabled,
    Explicit(PathBuf),
    Auto(PathBuf),
}

fn resolve_bundle_selection(env_var: &str, default_dir: &Path, filename: &str) -> BundleSelection {
    if let Ok(raw) = env::var(env_var) {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed == "0"
        {
            return BundleSelection::Disabled;
        }
        return BundleSelection::Explicit(PathBuf::from(trimmed));
    }
    BundleSelection::Auto(default_dir.join(filename))
}

fn validate_prlkb_magic(path: &Path, bytes: &[u8]) {
    if bytes.len() < 112
        || &bytes[..PRLKB_HEADER_MAGIC.len()] != PRLKB_HEADER_MAGIC
        || &bytes[bytes.len() - PRLKB_FOOTER_MAGIC.len()..] != PRLKB_FOOTER_MAGIC
    {
        panic!(
            "self-contained build error: '{}' is not a valid PRLKB-BUNDLE-V1 file",
            path.display()
        );
    }
}

fn embed_vendor_bundle(
    vendor_label: &str,
    env_var: &str,
    cfg_flag: &str,
    out_filename: &str,
    default_dir: &Path,
    default_filename: &str,
    out_dir: &Path,
    zstd_level: i32,
) -> (bool, bool) {
    let selection = resolve_bundle_selection(env_var, default_dir, default_filename);
    let (path, is_explicit) = match selection {
        BundleSelection::Disabled => return (false, true),
        BundleSelection::Explicit(p) => (p, true),
        BundleSelection::Auto(p) => (p, false),
    };

    println!("cargo:rerun-if-changed={}", path.display());

    if !path.is_file() {
        if is_explicit {
            panic!(
                "self-contained build error: {env_var}='{}' does not exist",
                path.display()
            );
        }
        println!(
            "cargo:warning=self-contained: {vendor_label} bundle '{}' not found; skipping {vendor_label} embedding (set {env_var}=none to silence)",
            path.display()
        );
        return (false, false);
    }

    let raw = fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "self-contained build error: failed to read '{}': {e}",
            path.display()
        )
    });
    validate_prlkb_magic(&path, &raw);

    let compressed = zstd::bulk::compress(&raw, zstd_level).unwrap_or_else(|e| {
        panic!(
            "self-contained build error: failed to zstd-compress '{}': {e}",
            path.display()
        )
    });

    let dst = out_dir.join(out_filename);
    fs::write(&dst, &compressed).unwrap_or_else(|e| {
        panic!(
            "self-contained build error: failed to write '{}': {e}",
            dst.display()
        )
    });

    println!("cargo:rustc-cfg={cfg_flag}");
    (true, false)
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_embedded_cuda_prlkb)");
    println!("cargo:rustc-check-cfg=cfg(has_embedded_hip_prlkb)");
    println!("cargo:rerun-if-env-changed=TOMINER_EMBED_CUDA_PRLKB");
    println!("cargo:rerun-if-env-changed=TOMINER_EMBED_HIP_PRLKB");
    println!("cargo:rerun-if-env-changed=TOMINER_EMBED_PRLKB_DIR");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SELF_CONTAINED");

    if env::var_os("CARGO_FEATURE_SELF_CONTAINED").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or(manifest_dir);

    let default_dir = if let Ok(custom) = env::var("TOMINER_EMBED_PRLKB_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_absolute() {
                p
            } else {
                workspace_root.join(p)
            }
        } else {
            workspace_root.join("target/prlkb")
        }
    } else if let Some(target_dir) = env::var_os("CARGO_TARGET_DIR") {
        let p = PathBuf::from(target_dir);
        let base = if p.is_absolute() {
            p
        } else {
            workspace_root.join(p)
        };
        base.join("prlkb")
    } else {
        workspace_root.join("target/prlkb")
    };

    if default_dir.is_dir() {
        println!("cargo:rerun-if-changed={}", default_dir.display());
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let is_release = env::var("PROFILE").as_deref() == Ok("release");
    let zstd_level = if is_release { 19 } else { 3 };

    let (cuda_embedded, cuda_disabled) = embed_vendor_bundle(
        "NVIDIA CUDA",
        "TOMINER_EMBED_CUDA_PRLKB",
        "has_embedded_cuda_prlkb",
        "embedded_cuda.prlkb.zst",
        &default_dir,
        "tominer-cuda.prlkb",
        &out_dir,
        zstd_level,
    );

    let (hip_embedded, hip_disabled) = embed_vendor_bundle(
        "AMD HIP",
        "TOMINER_EMBED_HIP_PRLKB",
        "has_embedded_hip_prlkb",
        "embedded_hip.prlkb.zst",
        &default_dir,
        "tominer-hip.prlkb",
        &out_dir,
        zstd_level,
    );

    if !cuda_embedded && !hip_embedded && !(cuda_disabled && hip_disabled) {
        if is_release {
            panic!(
                "self-contained release build found no .prlkb bundles in '{}'. \
                 Build kernels first (`cargo run -p xtask -- build-kernels --vendor all --all-amd`) \
                 or set TOMINER_EMBED_PRLKB_DIR / TOMINER_EMBED_{{CUDA,HIP}}_PRLKB.",
                default_dir.display()
            );
        } else {
            println!(
                "cargo:warning=self-contained debug/test build has no embedded .prlkb bundles in '{}'",
                default_dir.display()
            );
        }
    }
}
