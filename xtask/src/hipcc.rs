//! Offline AMD HIP (`amdclang++`) kernel compiler and `.prlkb` bundle builder.
//!
//! Compiles clean-room HIP kernels under `kernels/hip/` directly to raw AMDGPU ELF64
//! HSACO objects (`--offload-device-only --no-gpu-bundle-output`, `e_machine == 224`)
//! with deterministic debug path remapping and zero runtime `comgr` / OpenCL involvement.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::bundle_prlkb::{
    build_prlkb, verify_prlkb, BundleError, BundleInput, ELF_MACHINE_AMDGPU,
};

pub const DEFAULT_RDNA2_TARGETS: &[&str] = &[
    "gfx1030",
    "gfx1031",
    "gfx1032",
    "gfx10-3-generic",
];

pub const ALL_AMD_EXTRA_TARGETS: &[&str] = &[
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
    "gfx1200",
    "gfx1201",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GemmFlavor {
    None,
    Rdna2Dot4,
    Rdna3Wmma,
    Rdna4Wmma,
}

#[derive(Debug, Clone, Copy)]
struct KernelSpec {
    source_file: &'static str,
    id_suffix: &'static str,
    role: &'static str,
    gemm_flavor: GemmFlavor,
    symbols: &'static [&'static str],
}

const COMMON_HIP_KERNELS: &[KernelSpec] = &[
    KernelSpec {
        source_file: "challenge_blake3.hip",
        id_suffix: "challenge-v1",
        role: "challenge",
        gemm_flavor: GemmFlavor::None,
        symbols: &["prl_challenge_blake3_search"],
    },
    KernelSpec {
        source_file: "clock_probe.hip",
        id_suffix: "clockprobe-v1",
        role: "clock_probe",
        gemm_flavor: GemmFlavor::None,
        symbols: &["prl_clock_probe"],
    },
    KernelSpec {
        source_file: "jobprep.hip",
        id_suffix: "jobprep-v1",
        role: "jobprep",
        gemm_flavor: GemmFlavor::None,
        symbols: &[
            "prl_hip_gen_basis_b",
            "prl_hip_gen_basis_b_rdna3_rm",
            "prl_hip_gen_basis_b_rdna4_rm",
            "prl_hip_gen_basis_b_rm",
            "prl_hip_gen_pack_a_rdna3_k16",
            "prl_hip_gen_pack_a_rdna4_k64",
            "prl_hip_gen_pack_b_rdna3_k16",
            "prl_hip_gen_pack_b_rdna4_k64",
            "prl_hip_gen_pairs",
            "prl_hip_pack_b_kmajor",
            "prl_hip_pack_b_rdna3_k16",
            "prl_hip_pack_b_rdna4_k64",
            "prl_hip_seeds_pack_a",
            "prl_hip_seeds_pack_a_rdna3_rm",
            "prl_hip_seeds_pack_a_rdna4_rm",
            "prl_hip_seeds_pack_a_rm",
            "prl_jobprep_const_leaf_cvs",
            "prl_jobprep_expand_noise",
            "prl_jobprep_gen_perm",
            "prl_jobprep_merkle_level",
            "prl_jobprep_zero_cv",
            "prl_jobprep_zero_leaf_cvs",
        ],
    },
    KernelSpec {
        source_file: "vram_check.hip",
        id_suffix: "vramcheck-v1",
        role: "vram_check",
        gemm_flavor: GemmFlavor::None,
        symbols: &["prl_vram_check_verify", "prl_vram_check_write"],
    },
];

const RDNA2_GEMM_KERNEL: KernelSpec = KernelSpec {
    source_file: "gemm_rdna2_dot4.hip",
    id_suffix: "gemm-dot4-v1",
    role: "noisygemm",
    gemm_flavor: GemmFlavor::Rdna2Dot4,
    symbols: &[
        "prl_gemm_rdna2_dot4_basis_slice",
        "prl_gemm_rdna2_dot4_basis_strided_8x16",
        "prl_gemm_rdna2_dot4_slice",
    ],
};

const RDNA3_GEMM_KERNEL: KernelSpec = KernelSpec {
    source_file: "gemm_rdna34_wmma.hip",
    id_suffix: "gemm-wmma-v1",
    role: "noisygemm",
    gemm_flavor: GemmFlavor::Rdna3Wmma,
    symbols: &[
        "prl_gemm_rdna34_wmma_slice",
        "prl_gemm_rdna3_wmma_basis_strided_8x16",
        "prl_gemm_rdna3_wmma_strided_8x16",
    ],
};

const RDNA4_GEMM_KERNEL: KernelSpec = KernelSpec {
    source_file: "gemm_rdna34_wmma.hip",
    id_suffix: "gemm-wmma-v1",
    role: "noisygemm",
    gemm_flavor: GemmFlavor::Rdna4Wmma,
    symbols: &[
        "prl_gemm_rdna34_wmma_slice",
        "prl_gemm_rdna4_wmma_lean_slice",
        "prl_gemm_rdna4_wmma_w64_basis_strided_8x16",
        "prl_gemm_rdna4_wmma_w64_strided_8x16",
        "prl_gemm_rdna4_wmma_wave64_slice",
    ],
};

pub fn is_rdna4_target(arch: &str) -> bool {
    arch.starts_with("gfx12")
}

#[allow(dead_code)]
pub fn is_rdna34_target(arch: &str) -> bool {
    arch.starts_with("gfx11") || is_rdna4_target(arch)
}

fn kernels_for_arch(arch: &str) -> [KernelSpec; 5] {
    let gemm = if is_rdna4_target(arch) {
        RDNA4_GEMM_KERNEL
    } else if arch.starts_with("gfx11") {
        RDNA3_GEMM_KERNEL
    } else {
        RDNA2_GEMM_KERNEL
    };
    [
        COMMON_HIP_KERNELS[0],
        COMMON_HIP_KERNELS[1],
        gemm,
        COMMON_HIP_KERNELS[2],
        COMMON_HIP_KERNELS[3],
    ]
}

#[derive(Debug, Error)]
pub enum HipBuildError {
    #[error("AMD HIP compiler (`amdclang++`) not found (checked TOMINER_AMDCLANG, /opt/rocm/bin/amdclang++, PATH)")]
    CompilerNotFound,

    #[error("I/O error at '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("amdclang++ failed compiling '{source_file}' for '{arch}' (exit {code:?}):\n{stderr}")]
    CompileFailed {
        source_file: String,
        arch: String,
        code: Option<i32>,
        stderr: String,
    },

    #[error("compiled HSACO '{artifact_id}' missing expected kernel symbol(s): {missing}")]
    MissingSymbols {
        artifact_id: String,
        missing: String,
    },

    #[error("bundle packaging failed: {0}")]
    Bundle(#[from] BundleError),
}

#[derive(Debug, Clone)]
pub struct HipBuildOptions {
    pub targets: Vec<String>,
    pub output_path: PathBuf,
    pub keep_intermediates: bool,
}

#[derive(Debug, Clone)]
pub struct HipBuildReport {
    pub output_path: PathBuf,
    pub build_id: String,
    pub compiler_version: String,
    pub targets: Vec<String>,
    pub entry_count: usize,
    pub total_bytes: usize,
    pub bundle_sha256: String,
}

pub fn resolve_targets(custom_targets: Option<&[String]>, all_amd: bool) -> Vec<String> {
    if let Some(list) = custom_targets {
        if !list.is_empty() {
            return list.to_vec();
        }
    }
    let mut out: Vec<String> = DEFAULT_RDNA2_TARGETS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    if all_amd {
        out.extend(ALL_AMD_EXTRA_TARGETS.iter().map(|s| (*s).to_string()));
    }
    out
}

pub fn find_amdclang() -> Result<PathBuf, HipBuildError> {
    if let Ok(env_path) = std::env::var("TOMINER_AMDCLANG") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Ok(p);
        }
    }
    let rocm_default = PathBuf::from("/opt/rocm/bin/amdclang++");
    if rocm_default.is_file() {
        return Ok(rocm_default);
    }
    if let Ok(output) = Command::new("amdclang++").arg("--version").output() {
        if output.status.success() {
            return Ok(PathBuf::from("amdclang++"));
        }
    }
    Err(HipBuildError::CompilerNotFound)
}

fn query_compiler_version(compiler: &Path) -> Result<String, HipBuildError> {
    let out = Command::new(compiler)
        .arg("--version")
        .output()
        .map_err(|source| HipBuildError::Io {
            path: compiler.to_path_buf(),
            source,
        })?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let first_line = stdout.lines().next().unwrap_or("amdclang++").trim();
    Ok(first_line.to_string())
}

fn hash_hip_source_tree(hip_dir: &Path) -> Result<String, HipBuildError> {
    let mut files = Vec::new();
    collect_files_sorted(hip_dir, &mut files)?;
    files.sort();

    let mut hasher = Sha256::new();
    for path in files {
        let rel = path.strip_prefix(hip_dir).unwrap_or(&path);
        hasher.update(rel.to_string_lossy().as_bytes());
        hasher.update(b"\0");
        let bytes = fs::read(&path).map_err(|source| HipBuildError::Io {
            path: path.clone(),
            source,
        })?;
        hasher.update(&bytes);
        hasher.update(b"\0");
    }
    Ok(hex::encode(hasher.finalize()))
}

fn collect_files_sorted(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), HipBuildError> {
    let entries = fs::read_dir(dir).map_err(|source| HipBuildError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files_sorted(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

/// Extracts all defined global/weak function symbol names from an ELF64 LE object.
pub fn extract_elf64_defined_symbols(elf: &[u8]) -> BTreeSet<String> {
    let mut syms = BTreeSet::new();
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return syms;
    }
    let e_shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
    let e_shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
    if e_shoff == 0 || e_shentsize < 64 || e_shnum == 0 {
        return syms;
    }

    let read_shdr = |idx: usize| -> Option<(u32, usize, usize, u32, usize)> {
        let off = e_shoff.checked_add(idx.checked_mul(e_shentsize)?)?;
        if off + 64 > elf.len() {
            return None;
        }
        let sh_type = u32::from_le_bytes(elf[off + 4..off + 8].try_into().ok()?);
        let sh_offset = u64::from_le_bytes(elf[off + 24..off + 32].try_into().ok()?) as usize;
        let sh_size = u64::from_le_bytes(elf[off + 32..off + 40].try_into().ok()?) as usize;
        let sh_link = u32::from_le_bytes(elf[off + 40..off + 44].try_into().ok()?);
        let sh_entsize = u64::from_le_bytes(elf[off + 56..off + 64].try_into().ok()?) as usize;
        Some((sh_type, sh_offset, sh_size, sh_link, sh_entsize))
    };

    // SHT_SYMTAB = 2, SHT_DYNSYM = 11
    for idx in 0..e_shnum {
        let Some((sh_type, sh_offset, sh_size, sh_link, sh_entsize)) = read_shdr(idx) else {
            continue;
        };
        if (sh_type != 2 && sh_type != 11) || sh_entsize < 24 {
            continue;
        }
        let Some((_, str_offset, str_size, _, _)) = read_shdr(sh_link as usize) else {
            continue;
        };
        if sh_offset + sh_size > elf.len() || str_offset + str_size > elf.len() {
            continue;
        }
        let strtab = &elf[str_offset..str_offset + str_size];
        let count = sh_size / sh_entsize;
        for i in 0..count {
            let sym_off = sh_offset + i * sh_entsize;
            let st_name = u32::from_le_bytes(elf[sym_off..sym_off + 4].try_into().unwrap()) as usize;
            let st_shndx = u16::from_le_bytes(elf[sym_off + 6..sym_off + 8].try_into().unwrap());
            if st_shndx == 0 || st_name >= strtab.len() {
                continue;
            }
            let tail = &strtab[st_name..];
            let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            if let Ok(name) = std::str::from_utf8(&tail[..end]) {
                if !name.is_empty() {
                    syms.insert(name.to_string());
                }
            }
        }
    }
    syms
}

pub fn find_lld() -> Result<PathBuf, HipBuildError> {
    if let Ok(env_path) = std::env::var("TOMINER_AMD_LLD") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Ok(p);
        }
    }
    for candidate in ["/opt/rocm/llvm/bin/ld.lld", "/opt/rocm/lib/llvm/bin/ld.lld"] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Ok(output) = Command::new("ld.lld").arg("--version").output() {
        if output.status.success() {
            return Ok(PathBuf::from("ld.lld"));
        }
    }
    Err(HipBuildError::CompilerNotFound)
}

/// Compiles all 5 HIP kernels across `opts.targets` and emits a verified `.prlkb` bundle.
pub fn build_hip_bundle(
    workspace_root: &Path,
    opts: &HipBuildOptions,
) -> Result<HipBuildReport, HipBuildError> {
    let compiler = find_amdclang()?;
    let compiler_version = query_compiler_version(&compiler)?;
    let hip_dir = workspace_root.join("kernels/hip");
    let src_hash = hash_hip_source_tree(&hip_dir)?;
    let ver_hash = hex::encode(Sha256::digest(compiler_version.as_bytes()));
    let build_id = format!("rocm-{}-src-{}", &ver_hash[..8], &src_hash[..12]);

    let scratch_dir = if let Ok(target_dir) = std::env::var("CARGO_TARGET_DIR") {
        PathBuf::from(target_dir).join("prlkb/hsaco-obj")
    } else {
        workspace_root.join("target/prlkb/hsaco-obj")
    };
    fs::create_dir_all(&scratch_dir).map_err(|source| HipBuildError::Io {
        path: scratch_dir.clone(),
        source,
    })?;

    let debug_prefix_map = format!("-fdebug-prefix-map={}=.", workspace_root.display());
    let file_prefix_map = format!("-ffile-prefix-map={}=.", workspace_root.display());
    let mut inputs = Vec::with_capacity(opts.targets.len() * 5);

    for arch in &opts.targets {
        let profile = if arch == "gfx10-3-generic" {
            "generic_isa"
        } else {
            "standard"
        };

        for spec in kernels_for_arch(arch) {
            let artifact_id = format!("amd-{arch}-{}", spec.id_suffix);
            let src_path = hip_dir.join(spec.source_file);
            let out_hsaco = scratch_dir.join(format!("{artifact_id}.hsaco"));

            if spec.gemm_flavor == GemmFlavor::Rdna4Wmma {
                // RDNA4 (`gfx1200`/`gfx1201`) links both Wave32 (standard + lean) and Wave64
                // (split-barrier wide macro-tile) device bitcodes into one unified HSACO ELF.
                let lld = find_lld()?;
                let bc32 = scratch_dir.join(format!("{artifact_id}.w32.bc"));
                let bc64 = scratch_dir.join(format!("{artifact_id}.w64.bc"));

                for (wave_flag, extra_def, out_bc) in [
                    ("-mno-wavefrontsize64", None, &bc32),
                    ("-mwavefrontsize64", Some("-DPRL_RDNA4_WAVE64=1"), &bc64),
                ] {
                    let mut cmd = Command::new(&compiler);
                    cmd.arg("-x")
                        .arg("hip")
                        .arg(format!("--offload-arch={arch}"))
                        .arg("--offload-device-only")
                        .arg("--no-gpu-bundle-output")
                        .arg("-fgpu-rdc")
                        .arg("-c")
                        .arg("-O3")
                        .arg("-gline-tables-only")
                        .arg(&debug_prefix_map)
                        .arg(&file_prefix_map)
                        .arg("-I")
                        .arg(&hip_dir)
                        .arg(wave_flag)
                        .arg("-DPRL_RDNA_WMMA=1");
                    if let Some(def) = extra_def {
                        cmd.arg(def);
                    }
                    cmd.arg("-o").arg(out_bc).arg(&src_path);
                    let output = cmd.output().map_err(|source| HipBuildError::Io {
                        path: compiler.clone(),
                        source,
                    })?;
                    if !output.status.success() {
                        return Err(HipBuildError::CompileFailed {
                            source_file: spec.source_file.to_string(),
                            arch: arch.clone(),
                            code: output.status.code(),
                            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
                        });
                    }
                }

                let link_out = Command::new(&lld)
                    .arg("-flavor")
                    .arg("gnu")
                    .arg("-m")
                    .arg("elf64_amdgpu")
                    .arg("--no-undefined")
                    .arg("-shared")
                    .arg("-plugin-opt=-amdgpu-internalize-symbols")
                    .arg(format!("-plugin-opt=mcpu={arch}"))
                    .arg("-plugin-opt=O3")
                    .arg("-o")
                    .arg(&out_hsaco)
                    .arg(&bc32)
                    .arg(&bc64)
                    .output()
                    .map_err(|source| HipBuildError::Io {
                        path: lld.clone(),
                        source,
                    })?;
                if !link_out.status.success() {
                    return Err(HipBuildError::CompileFailed {
                        source_file: format!("{} (lld Wave32+Wave64 link)", spec.source_file),
                        arch: arch.clone(),
                        code: link_out.status.code(),
                        stderr: String::from_utf8_lossy(&link_out.stderr).into_owned(),
                    });
                }
            } else {
                let mut cmd = Command::new(&compiler);
                cmd.arg("-x")
                    .arg("hip")
                    .arg(format!("--offload-arch={arch}"))
                    .arg("--offload-device-only")
                    .arg("--no-gpu-bundle-output")
                    .arg("-O3")
                    .arg("-gline-tables-only")
                    .arg(&debug_prefix_map)
                    .arg(&file_prefix_map)
                    .arg("-I")
                    .arg(&hip_dir);

                match spec.gemm_flavor {
                    GemmFlavor::Rdna2Dot4 => {
                        cmd.arg("-mno-wavefrontsize64").arg("-DPRL_RDNA2_DOT4=1");
                    }
                    GemmFlavor::Rdna3Wmma => {
                        cmd.arg("-mno-wavefrontsize64").arg("-DPRL_RDNA_WMMA=1");
                    }
                    GemmFlavor::None | GemmFlavor::Rdna4Wmma => {}
                }

                cmd.arg("-o").arg(&out_hsaco).arg(&src_path);

                let output = cmd.output().map_err(|source| HipBuildError::Io {
                    path: compiler.clone(),
                    source,
                })?;
                if !output.status.success() {
                    return Err(HipBuildError::CompileFailed {
                        source_file: spec.source_file.to_string(),
                        arch: arch.clone(),
                        code: output.status.code(),
                        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
                    });
                }
            }

            let payload = fs::read(&out_hsaco).map_err(|source| HipBuildError::Io {
                path: out_hsaco.clone(),
                source,
            })?;

            // Verify every expected kernel symbol is exported in the HSACO ELF.
            let exported = extract_elf64_defined_symbols(&payload);
            let missing: Vec<&str> = spec
                .symbols
                .iter()
                .copied()
                .filter(|sym| !exported.contains(*sym))
                .collect();
            if !missing.is_empty() {
                return Err(HipBuildError::MissingSymbols {
                    artifact_id,
                    missing: missing.join(", "),
                });
            }

            inputs.push(BundleInput {
                artifact_id,
                vendor: "amd".to_string(),
                arch: arch.clone(),
                role: spec.role.to_string(),
                profile: profile.to_string(),
                format: "hsaco_elf".to_string(),
                elf_machine: Some(ELF_MACHINE_AMDGPU),
                min_driver: "6.2".to_string(),
                symbols: spec.symbols.iter().map(|s| (*s).to_string()).collect(),
                payload,
            });
        }
    }

    if !opts.keep_intermediates {
        let _ = fs::remove_dir_all(&scratch_dir);
    }

    let bundle_bytes = build_prlkb(&build_id, inputs, true)?;
    let verified = verify_prlkb(&bundle_bytes)?;
    let bundle_sha256 = hex::encode(Sha256::digest(&bundle_bytes));

    if let Some(parent) = opts.output_path.parent() {
        fs::create_dir_all(parent).map_err(|source| HipBuildError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let tmp_path = opts.output_path.with_extension("prlkb.tmp");
    fs::write(&tmp_path, &bundle_bytes).map_err(|source| HipBuildError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    fs::rename(&tmp_path, &opts.output_path).map_err(|source| HipBuildError::Io {
        path: opts.output_path.clone(),
        source,
    })?;

    Ok(HipBuildReport {
        output_path: opts.output_path.clone(),
        build_id,
        compiler_version,
        targets: opts.targets.clone(),
        entry_count: verified.manifest.entries.len(),
        total_bytes: bundle_bytes.len(),
        bundle_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_targets_match_m1_rdna2_set() {
        let t = resolve_targets(None, false);
        assert_eq!(
            t,
            vec!["gfx1030", "gfx1031", "gfx1032", "gfx10-3-generic"]
        );
        let all = resolve_targets(None, true);
        assert_eq!(all.len(), 10);
        assert!(all.contains(&"gfx1100".to_string()));
        assert!(all.contains(&"gfx1201".to_string()));
    }

    #[test]
    fn rdna2_uses_dot4_and_rdna34_uses_wmma() {
        for arch in DEFAULT_RDNA2_TARGETS {
            assert!(!is_rdna34_target(arch));
            let specs = kernels_for_arch(arch);
            let gemm = specs.iter().find(|s| s.role == "noisygemm").unwrap();
            assert_eq!(gemm.id_suffix, "gemm-dot4-v1");
            assert_eq!(gemm.source_file, "gemm_rdna2_dot4.hip");
            assert_eq!(
                gemm.symbols,
                &[
                    "prl_gemm_rdna2_dot4_basis_slice",
                    "prl_gemm_rdna2_dot4_basis_strided_8x16",
                    "prl_gemm_rdna2_dot4_slice"
                ]
            );
        }
        for arch in ALL_AMD_EXTRA_TARGETS {
            assert!(is_rdna34_target(arch));
            let specs = kernels_for_arch(arch);
            let gemm = specs.iter().find(|s| s.role == "noisygemm").unwrap();
            assert_eq!(gemm.id_suffix, "gemm-wmma-v1");
            assert_eq!(gemm.source_file, "gemm_rdna34_wmma.hip");
            if is_rdna4_target(arch) {
                assert_eq!(
                    gemm.symbols,
                    &[
                        "prl_gemm_rdna34_wmma_slice",
                        "prl_gemm_rdna4_wmma_lean_slice",
                        "prl_gemm_rdna4_wmma_w64_basis_strided_8x16",
                        "prl_gemm_rdna4_wmma_w64_strided_8x16",
                        "prl_gemm_rdna4_wmma_wave64_slice"
                    ]
                );
            } else {
                assert_eq!(
                    gemm.symbols,
                    &[
                        "prl_gemm_rdna34_wmma_slice",
                        "prl_gemm_rdna3_wmma_basis_strided_8x16",
                        "prl_gemm_rdna3_wmma_strided_8x16"
                    ]
                );
            }
        }
    }
}
