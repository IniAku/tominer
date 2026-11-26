//! Offline NVIDIA CUDA (`nvcc`) kernel compiler and `.prlkb` bundle builder.
//!
//! Compiles CUDA kernels under `kernels/cuda/` into raw CUBIN ELF64 objects
//! (`e_machine == 190`) and NUL-terminated PTX text (`compute_75`/`80`/`89`/`90`)
//! matching the Doc 03 §3.2 matrix and `crates/tominer-hal/src/router.rs` artifact IDs.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::bundle_prlkb::{
    build_prlkb, verify_prlkb, BundleError, BundleInput, ELF_MACHINE_CUDA,
};
use crate::hipcc::extract_elf64_defined_symbols;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum CudaOutputFormat {
    CubinElf,
    PtxText,
}

impl CudaOutputFormat {
    pub fn as_manifest_str(self) -> &'static str {
        match self {
            Self::CubinElf => "cubin_elf",
            Self::PtxText => "ptx_text",
        }
    }

    pub fn elf_machine(self) -> Option<u16> {
        match self {
            Self::CubinElf => Some(ELF_MACHINE_CUDA),
            Self::PtxText => None,
        }
    }

    pub fn nvcc_flag(self) -> &'static str {
        match self {
            Self::CubinElf => "-cubin",
            Self::PtxText => "-ptx",
        }
    }

    pub fn file_ext(self) -> &'static str {
        match self {
            Self::CubinElf => "cubin",
            Self::PtxText => "ptx",
        }
    }
}

/// One entry in the Doc 03 §3.2 offline `nvcc` build matrix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CudaArtifactSpec {
    pub artifact_id: String,
    pub source_file: &'static str,
    pub arch: &'static str,
    pub role: &'static str,
    pub profile: &'static str,
    pub format: CudaOutputFormat,
    pub min_driver: &'static str,
    pub extra_defines: &'static [&'static str],
    pub symbols: &'static [&'static str],
}

#[derive(Debug, Error)]
pub enum NvccBuildError {
    #[error(
        "NVIDIA CUDA compiler (`nvcc`) not found (checked TOMINER_NVCC, /usr/local/cuda/bin/nvcc, /opt/cuda/bin/nvcc, PATH). Install CUDA Toolkit >= 12.4, pass `--clang-ptx` to compile PTX with `clang++`, or pass `--dry-run` to inspect the CUDA build matrix."
    )]
    CompilerNotFound,

    #[error("Clang NVPTX compiler (`clang++`) not found (checked TOMINER_CLANG, PATH).")]
    ClangNotFound,

    #[error("I/O error at '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("nvcc failed compiling '{source_file}' for '{arch}' (exit {code:?}):\n{stderr}")]
    CompileFailed {
        source_file: String,
        arch: String,
        code: Option<i32>,
        stderr: String,
    },

    #[error("compiled CUDA artifact '{artifact_id}' missing expected kernel symbol(s): {missing}")]
    MissingSymbols {
        artifact_id: String,
        missing: String,
    },

    #[error("invalid PTX output for '{artifact_id}': {detail}")]
    InvalidPtx { artifact_id: String, detail: String },

    #[error("no CUDA matrix targets matched filter: {0}")]
    EmptyTargetFilter(String),

    #[error("bundle packaging failed: {0}")]
    Bundle(#[from] BundleError),
}

#[derive(Debug, Clone)]
pub struct NvccBuildOptions {
    pub targets: Option<Vec<String>>,
    pub output_path: PathBuf,
    pub keep_intermediates: bool,
    pub dry_run: bool,
    pub clang_ptx: bool,
}

#[derive(Debug, Clone)]
pub struct NvccBuildReport {
    pub output_path: PathBuf,
    pub build_id: String,
    pub compiler_version: String,
    pub targets: Vec<String>,
    pub entry_count: usize,
    pub total_bytes: usize,
    pub bundle_sha256: String,
    pub dry_run: bool,
    pub planned_artifacts: Vec<CudaArtifactSpec>,
}

const JOBPREP_SYMBOLS: &[&str] = &[
    "prl_jobprep_const_leaf_cvs",
    "prl_jobprep_expand_noise",
    "prl_jobprep_gen_perm",
    "prl_jobprep_merkle_level",
    "prl_jobprep_zero_cv",
    "prl_jobprep_zero_leaf_cvs",
];

const COMPACT128_SYMBOLS: &[&str] = &[
    "prl_compact_basis_b",
    "prl_compact_pairs_b",
    "prl_compact_schedule_b",
    "prl_compact_basis_a",
    "prl_compact_pairs_a",
    "prl_compact_schedule_joint",
    "prl_compact_gemm_jackpot",
];

fn min_driver_for_arch(arch: &str) -> &'static str {
    match arch {
        "sm_100a" | "sm_103a" | "sm_120" | "sm_120a" | "compute_120" | "compute_120a" => "570.00",
        "sm_90a" | "compute_90" => "550.54",
        "sm_89" | "compute_89" => "550.54",
        _ => "525.60",
    }
}

fn id_arch_token(arch: &str) -> String {
    if arch.starts_with("sm_") {
        arch.replace('_', "")
    } else {
        arch.to_string()
    }
}

struct GemmMatrixRow {
    artifact_id: &'static str,
    source_file: &'static str,
    arch: &'static str,
    profile: &'static str,
    format: CudaOutputFormat,
    extra_defines: &'static [&'static str],
    symbols: &'static [&'static str],
}

/// Constructs the complete Doc 03 §3.2 CUDA offline compilation matrix,
/// optionally filtered to a comma-separated list of target architectures (e.g. `sm_89,compute_89`).
pub fn build_cuda_matrix(custom_targets: Option<&[String]>) -> Vec<CudaArtifactSpec> {
    let mut specs = Vec::with_capacity(56);

    // 1. NoisyGEMM SM-specialized CUBINs + verified PTX fallbacks
    //    Artifact IDs match `crates/tominer-hal/src/router.rs::route_nvidia` 1-to-1.
    let gemm_entries: &[GemmMatrixRow] = &[
        GemmMatrixRow {
            artifact_id: "nvidia-sm75-gemm-base-v1",
            source_file: "gemm_sm75_turing.cu",
            arch: "sm_75",
            profile: "standard",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &["-DPRL_LANE_TURING_BASE=1"],
            symbols: &["prl_gemm_sm75_compact_tile", "prl_gemm_sm75_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm75-gemm-azv3-v1",
            source_file: "gemm_sm75_turing.cu",
            arch: "sm_75",
            profile: "mem405",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &["-DPRL_LANE_AZV3=1", "-DPRL_H2W64=1"],
            symbols: &["prl_gemm_sm75_compact_tile", "prl_gemm_sm75_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm80-gemm-stock-v1",
            source_file: "gemm_sm80_ampere.cu",
            arch: "sm_80",
            profile: "standard",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &[],
            symbols: &["prl_gemm_sm80_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm86-gemm-stock-v1",
            source_file: "gemm_sm86_ampere.cu",
            arch: "sm_86",
            profile: "standard",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &[],
            symbols: &["prl_gemm_sm86_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm86-gemm-mem405-v1",
            source_file: "gemm_sm86_ampere.cu",
            arch: "sm_86",
            profile: "mem405",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &["-DPRL_MEM405=1"],
            symbols: &["prl_gemm_sm86_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm89-gemm-stock-v1",
            source_file: "gemm_sm89_ada.cu",
            arch: "sm_89",
            profile: "standard",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &[],
            symbols: &["prl_gemm_cond_control", "prl_gemm_sm89_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm89-gemm-mem405-v1",
            source_file: "gemm_sm89_ada.cu",
            arch: "sm_89",
            profile: "mem405",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &["-DPRL_MEM405=1", "-DPRL_L2_PERSIST=1"],
            symbols: &["prl_gemm_cond_control", "prl_gemm_sm89_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm90a-gemm-stock-v1",
            source_file: "gemm_sm90_hopper.cu",
            arch: "sm_90a",
            profile: "standard",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &[],
            symbols: &["prl_gemm_sm90_tile", "prl_gemm_sm90_tma_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm100a-gemm-stock-v1",
            source_file: "gemm_sm100_blackwell.cu",
            arch: "sm_100a",
            profile: "standard",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &[],
            symbols: &["prl_gemm_sm100_tile", "prl_gemm_sm100_tma_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm103a-gemm-stock-v1",
            source_file: "gemm_sm100_blackwell.cu",
            arch: "sm_103a",
            profile: "standard",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &[],
            symbols: &["prl_gemm_sm100_tile", "prl_gemm_sm100_tma_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm120-gemm-stock-v1",
            source_file: "gemm_sm100_blackwell.cu",
            arch: "sm_120",
            profile: "standard",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &[],
            symbols: &["prl_gemm_sm120_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-sm120-gemm-mem405-v1",
            source_file: "gemm_sm100_blackwell.cu",
            arch: "sm_120",
            profile: "mem405",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &["-DPRL_MEM405=1"],
            symbols: &["prl_gemm_sm120_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-compute_75-gemm-ptx-v1",
            source_file: "gemm_sm75_dp4a.cu",
            arch: "compute_75",
            profile: "verified_ptx",
            format: CudaOutputFormat::PtxText,
            extra_defines: &[],
            symbols: &["prl_gemm_sm75_dp4a_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-compute_80-gemm-ptx-v1",
            source_file: "gemm_ptx_fallback.cu",
            arch: "compute_80",
            profile: "verified_ptx",
            format: CudaOutputFormat::PtxText,
            extra_defines: &[],
            symbols: &["prl_gemm_ptx_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-compute_89-gemm-ptx-v1",
            source_file: "gemm_ptx_fallback.cu",
            arch: "compute_89",
            profile: "verified_ptx",
            format: CudaOutputFormat::PtxText,
            extra_defines: &[],
            symbols: &["prl_gemm_ptx_tile"],
        },
        GemmMatrixRow {
            artifact_id: "nvidia-compute_90-gemm-ptx-v1",
            source_file: "gemm_ptx_fallback.cu",
            arch: "compute_90",
            profile: "verified_ptx",
            format: CudaOutputFormat::PtxText,
            extra_defines: &[],
            symbols: &["prl_gemm_ptx_tile"],
        },
        // P0-1 Rank-128 Basis-Resident `compact128` 7-Kernel Suite
        // (`sm_75` + `compute_75` PTX Turing 128x256, `sm_86`/`sm_89`/`sm_120a` + `compute_80`/`120a` PTX 128x384)
        GemmMatrixRow {
            artifact_id: "cuda-sm75-compact128-v1",
            source_file: "compact128/compact128_sm75_kernels.cu",
            arch: "sm_75",
            profile: "compact128",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &[],
            symbols: COMPACT128_SYMBOLS,
        },
        GemmMatrixRow {
            artifact_id: "cuda-ptx-compute75-compact128-v1",
            source_file: "compact128/compact128_sm75_kernels.cu",
            arch: "compute_75",
            profile: "compact128",
            format: CudaOutputFormat::PtxText,
            extra_defines: &[],
            symbols: COMPACT128_SYMBOLS,
        },
        GemmMatrixRow {
            artifact_id: "cuda-sm86-compact128-v1",
            source_file: "compact128/compact128_kernels.cu",
            arch: "sm_86",
            profile: "compact128",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &[],
            symbols: COMPACT128_SYMBOLS,
        },
        GemmMatrixRow {
            artifact_id: "cuda-sm89-compact128-v1",
            source_file: "compact128/compact128_kernels.cu",
            arch: "sm_89",
            profile: "compact128",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &[],
            symbols: COMPACT128_SYMBOLS,
        },
        GemmMatrixRow {
            artifact_id: "cuda-sm120-compact128-v1",
            source_file: "compact128/compact128_kernels.cu",
            arch: "sm_120a",
            profile: "compact128",
            format: CudaOutputFormat::CubinElf,
            extra_defines: &["-DPRL_COMPACT128_SM120=1"],
            symbols: COMPACT128_SYMBOLS,
        },
        GemmMatrixRow {
            artifact_id: "cuda-ptx-compute80-compact128-v1",
            source_file: "compact128/compact128_kernels.cu",
            arch: "compute_80",
            profile: "compact128",
            format: CudaOutputFormat::PtxText,
            extra_defines: &[],
            symbols: COMPACT128_SYMBOLS,
        },
        GemmMatrixRow {
            artifact_id: "cuda-ptx-compute120-compact128-v1",
            source_file: "compact128/compact128_kernels.cu",
            arch: "compute_120a",
            profile: "compact128",
            format: CudaOutputFormat::PtxText,
            extra_defines: &["-DPRL_COMPACT128_SM120=1"],
            symbols: COMPACT128_SYMBOLS,
        },
    ];

    for row in gemm_entries {
        specs.push(CudaArtifactSpec {
            artifact_id: row.artifact_id.to_string(),
            source_file: row.source_file,
            arch: row.arch,
            role: "noisygemm",
            profile: row.profile,
            format: row.format,
            min_driver: min_driver_for_arch(row.arch),
            extra_defines: row.extra_defines,
            symbols: row.symbols,
        });
    }

    // 2. Tier-1 GPU Jobprep across all SM targets + compute_75 / compute_80 PTX
    let jobprep_arches: &[(&str, CudaOutputFormat, &str)] = &[
        ("sm_75", CudaOutputFormat::CubinElf, "standard"),
        ("sm_80", CudaOutputFormat::CubinElf, "standard"),
        ("sm_86", CudaOutputFormat::CubinElf, "standard"),
        ("sm_89", CudaOutputFormat::CubinElf, "standard"),
        ("sm_90a", CudaOutputFormat::CubinElf, "standard"),
        ("sm_100a", CudaOutputFormat::CubinElf, "standard"),
        ("sm_103a", CudaOutputFormat::CubinElf, "standard"),
        ("sm_120", CudaOutputFormat::CubinElf, "standard"),
        ("compute_75", CudaOutputFormat::PtxText, "verified_ptx"),
        ("compute_80", CudaOutputFormat::PtxText, "verified_ptx"),
    ];
    for &(arch, format, profile) in jobprep_arches {
        let tok = id_arch_token(arch);
        specs.push(CudaArtifactSpec {
            artifact_id: format!("nvidia-{tok}-jobprep-v1"),
            source_file: "jobprep.cu",
            arch,
            role: "jobprep",
            profile,
            format,
            min_driver: min_driver_for_arch(arch),
            extra_defines: &[],
            symbols: JOBPREP_SYMBOLS,
        });
    }

    // 3. Supporting roles: challenge_blake3, vram_check, clock_probe
    //    Compiled for sm_75/80/86/89/90a/120 + compute_75 PTX fallback.
    let support_arches: &[(&str, CudaOutputFormat, &str)] = &[
        ("sm_75", CudaOutputFormat::CubinElf, "standard"),
        ("sm_80", CudaOutputFormat::CubinElf, "standard"),
        ("sm_86", CudaOutputFormat::CubinElf, "standard"),
        ("sm_89", CudaOutputFormat::CubinElf, "standard"),
        ("sm_90a", CudaOutputFormat::CubinElf, "standard"),
        ("sm_120", CudaOutputFormat::CubinElf, "standard"),
        ("compute_75", CudaOutputFormat::PtxText, "verified_ptx"),
    ];
    let support_roles: &[(&str, &str, &str, &[&str])] = &[
        (
            "challenge_blake3.cu",
            "challenge-v1",
            "challenge",
            &["prl_challenge_blake3_search"],
        ),
        (
            "vram_check.cu",
            "vramcheck-v1",
            "vram_check",
            &["prl_vram_check_verify", "prl_vram_check_write"],
        ),
        (
            "clock_probe.cu",
            "clockprobe-v1",
            "clock_probe",
            &["prl_clock_probe"],
        ),
    ];

    for &(arch, format, profile) in support_arches {
        let tok = id_arch_token(arch);
        for &(source_file, suffix, role, symbols) in support_roles {
            specs.push(CudaArtifactSpec {
                artifact_id: format!("nvidia-{tok}-{suffix}"),
                source_file,
                arch,
                role,
                profile,
                format,
                min_driver: min_driver_for_arch(arch),
                extra_defines: &[],
                symbols,
            });
        }
    }

    if let Some(filter) = custom_targets {
        if !filter.is_empty() {
            specs.retain(|s| filter.iter().any(|t| t == s.arch));
        }
    }

    specs.sort_by(|a, b| a.artifact_id.cmp(&b.artifact_id));
    specs
}

pub fn find_nvcc() -> Result<PathBuf, NvccBuildError> {
    if let Ok(env_path) = std::env::var("TOMINER_NVCC") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Ok(p);
        }
    }
    for candidate in ["/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Ok(output) = Command::new("nvcc").arg("--version").output() {
        if output.status.success() {
            return Ok(PathBuf::from("nvcc"));
        }
    }
    Err(NvccBuildError::CompilerNotFound)
}

fn query_nvcc_version(compiler: &Path) -> Result<String, NvccBuildError> {
    let out = Command::new(compiler)
        .arg("--version")
        .output()
        .map_err(|source| NvccBuildError::Io {
            path: compiler.to_path_buf(),
            source,
        })?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let release_line = stdout
        .lines()
        .find(|line| line.contains("release "))
        .or_else(|| stdout.lines().next())
        .unwrap_or("nvcc")
        .trim();
    Ok(release_line.to_string())
}

fn hash_cuda_source_tree(cuda_dir: &Path) -> Result<String, NvccBuildError> {
    let mut files = Vec::new();
    collect_files_sorted(cuda_dir, &mut files)?;
    files.sort();

    let mut hasher = Sha256::new();
    for path in files {
        let rel = path.strip_prefix(cuda_dir).unwrap_or(&path);
        hasher.update(rel.to_string_lossy().as_bytes());
        hasher.update(b"\0");
        let bytes = fs::read(&path).map_err(|source| NvccBuildError::Io {
            path: path.clone(),
            source,
        })?;
        hasher.update(&bytes);
        hasher.update(b"\0");
    }
    Ok(hex::encode(hasher.finalize()))
}

fn collect_files_sorted(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), NvccBuildError> {
    let entries = fs::read_dir(dir).map_err(|source| NvccBuildError::Io {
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

/// Normalizes `nvcc -ptx` output for `.prlkb`: strips leading comment/blank lines up to
/// `.version `, normalizes CRLF to LF, and appends a trailing NUL terminator.
pub fn normalize_ptx_for_bundle(artifact_id: &str, raw: &[u8]) -> Result<Vec<u8>, NvccBuildError> {
    let text = std::str::from_utf8(raw).map_err(|e| NvccBuildError::InvalidPtx {
        artifact_id: artifact_id.to_string(),
        detail: format!("PTX is not valid UTF-8: {e}"),
    })?;

    let normalized = text.replace("\r\n", "\n");
    let start = normalized
        .find(".version ")
        .ok_or_else(|| NvccBuildError::InvalidPtx {
            artifact_id: artifact_id.to_string(),
            detail: "PTX output missing '.version ' directive".to_string(),
        })?;

    let trimmed = normalized[start..].trim_end_matches('\0');
    let mut sanitized = String::with_capacity(trimmed.len() + 1);
    for (idx, line) in trimmed.split('\n').enumerate() {
        if idx > 0 {
            sanitized.push('\n');
        }
        if line.trim_start().starts_with(".file ") {
            if let (Some(q1), Some(q2)) = (line.find('"'), line.rfind('"')) {
                if q2 > q1 {
                    let raw_path = &line[q1 + 1..q2];
                    let rel = raw_path
                        .split("kernels/cuda/")
                        .nth(1)
                        .or_else(|| raw_path.rsplit(['/', '\\']).next())
                        .unwrap_or(raw_path);
                    sanitized.push_str(&line[..=q1]);
                    sanitized.push_str(rel);
                    sanitized.push_str(&line[q2..]);
                    continue;
                }
            }
        }
        sanitized.push_str(line);
    }
    let mut out = sanitized.into_bytes();
    out.push(0u8);
    Ok(out)
}

/// Extracts all `.entry <symbol>` kernel names from PTX assembly text.
pub fn extract_ptx_entry_symbols(ptx_text: &str) -> BTreeSet<String> {
    let mut syms = BTreeSet::new();
    for line in ptx_text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed
            .strip_prefix(".visible .entry ")
            .or_else(|| trimmed.strip_prefix(".entry "))
        {
            let sym = rest
                .split(|c: char| c == '(' || c.is_whitespace())
                .next()
                .unwrap_or("")
                .trim();
            if !sym.is_empty() {
                syms.insert(sym.to_string());
            }
        }
    }
    syms
}

pub fn find_clang() -> Result<PathBuf, NvccBuildError> {
    if let Ok(env_path) = std::env::var("TOMINER_CLANG") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Ok(output) = Command::new("clang++").arg("--version").output() {
        if output.status.success() {
            return Ok(PathBuf::from("clang++"));
        }
    }
    Err(NvccBuildError::ClangNotFound)
}

fn query_clang_version(compiler: &Path) -> Result<String, NvccBuildError> {
    let out = Command::new(compiler)
        .arg("--version")
        .output()
        .map_err(|source| NvccBuildError::Io {
            path: compiler.to_path_buf(),
            source,
        })?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .next()
        .unwrap_or("clang++")
        .trim()
        .to_string();
    Ok(line)
}

fn clang_ptx_arch_flag(spec_arch: &str) -> String {
    if let Some(num) = spec_arch.strip_prefix("compute_") {
        format!("sm_{num}")
    } else {
        spec_arch.to_string()
    }
}

/// Compiles the offline CUDA build matrix via `nvcc` (or PTX-only via `clang++` NVPTX when
/// `opts.clang_ptx` is set) and emits a verified `.prlkb` bundle.
/// When `opts.dry_run` is true, validates source presence and returns the planned matrix
/// without requiring `nvcc` to be installed locally.
pub fn build_cuda_bundle(
    workspace_root: &Path,
    opts: &NvccBuildOptions,
) -> Result<NvccBuildReport, NvccBuildError> {
    let cuda_dir = workspace_root.join("kernels/cuda");
    let mut matrix = build_cuda_matrix(opts.targets.as_deref());
    if opts.clang_ptx {
        matrix.retain(|s| s.format == CudaOutputFormat::PtxText);
    }
    if matrix.is_empty() {
        let requested = opts
            .targets
            .as_ref()
            .map(|v| v.join(","))
            .unwrap_or_default();
        return Err(NvccBuildError::EmptyTargetFilter(requested));
    }

    let src_hash = hash_cuda_source_tree(&cuda_dir)?;
    let unique_targets: Vec<String> = matrix
        .iter()
        .map(|s| s.arch.to_string())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    if opts.dry_run {
        for spec in &matrix {
            let src_path = cuda_dir.join(spec.source_file);
            if !src_path.is_file() {
                return Err(NvccBuildError::Io {
                    path: src_path,
                    source: std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "CUDA kernel source file missing",
                    ),
                });
            }
        }
        return Ok(NvccBuildReport {
            output_path: opts.output_path.clone(),
            build_id: format!("cuda-dryrun-src-{}", &src_hash[..12]),
            compiler_version: "dry-run (nvcc not invoked)".to_string(),
            targets: unique_targets,
            entry_count: matrix.len(),
            total_bytes: 0,
            bundle_sha256: String::new(),
            dry_run: true,
            planned_artifacts: matrix,
        });
    }

    let (nvcc_compiler, clang_compiler, compiler_version, build_id) = if opts.clang_ptx {
        let clang = find_clang()?;
        let ver = query_clang_version(&clang)?;
        let ver_hash = hex::encode(Sha256::digest(ver.as_bytes()));
        let bid = format!("cuda-clang-ptx-{}-src-{}", &ver_hash[..8], &src_hash[..12]);
        (None, Some(clang), ver, bid)
    } else {
        let nvcc = find_nvcc()?;
        let nvcc_ver = query_nvcc_version(&nvcc)?;
        // Prefer compiling PTX entries with `clang++` NVPTX when available so `.prlkb` bundles
        // carry exact SM CUBINs from `nvcc` alongside driver-portable PTX (`.version 6.3/7.0/7.8/8.7`)
        // instead of `nvcc 13.5+` `.version 9.5` PTX that older CUDA drivers reject at JIT time.
        let has_ptx_entries = matrix.iter().any(|s| s.format == CudaOutputFormat::PtxText);
        if has_ptx_entries {
            if let Ok(clang) = find_clang() {
                let clang_ver = query_clang_version(&clang)?;
                let combined_ver = format!("{nvcc_ver} + {clang_ver} (hybrid PTX)");
                let ver_hash = hex::encode(Sha256::digest(combined_ver.as_bytes()));
                let bid = format!("cuda-hybrid-{}-src-{}", &ver_hash[..8], &src_hash[..12]);
                (Some(nvcc), Some(clang), combined_ver, bid)
            } else {
                let ver_hash = hex::encode(Sha256::digest(nvcc_ver.as_bytes()));
                let bid = format!("cuda-{}-src-{}", &ver_hash[..8], &src_hash[..12]);
                (Some(nvcc), None, nvcc_ver, bid)
            }
        } else {
            let ver_hash = hex::encode(Sha256::digest(nvcc_ver.as_bytes()));
            let bid = format!("cuda-{}-src-{}", &ver_hash[..8], &src_hash[..12]);
            (Some(nvcc), None, nvcc_ver, bid)
        }
    };

    let target_base = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .map(|p| if p.is_absolute() { p } else { workspace_root.join(p) })
        .unwrap_or_else(|| workspace_root.join("target"));
    let scratch_dir = target_base.join("prlkb/cuda-obj");
    fs::create_dir_all(&scratch_dir).map_err(|source| NvccBuildError::Io {
        path: scratch_dir.clone(),
        source,
    })?;

    let shim_inc_dir = scratch_dir.join("clang-shim");
    if clang_compiler.is_some() {
        fs::create_dir_all(&shim_inc_dir).map_err(|source| NvccBuildError::Io {
            path: shim_inc_dir.clone(),
            source,
        })?;
        let shim_header = shim_inc_dir.join("cuda_runtime.h");
        fs::write(&shim_header, "#include \"common/clang_nvptx_shim.cuh\"\n").map_err(|source| {
            NvccBuildError::Io {
                path: shim_header,
                source,
            }
        })?;
    }

    let debug_prefix_map = format!("-fdebug-prefix-map={}=.", workspace_root.display());
    let file_prefix_map = format!("-ffile-prefix-map={}=.", workspace_root.display());
    let mut inputs = Vec::with_capacity(matrix.len());
    for spec in &matrix {
        let out_file = scratch_dir.join(format!("{}.{}", spec.artifact_id, spec.format.file_ext()));

        let use_clang_for_spec = spec.format == CudaOutputFormat::PtxText && clang_compiler.is_some();
        let compiler = if use_clang_for_spec {
            clang_compiler.as_ref().expect("checked above")
        } else {
            nvcc_compiler.as_ref().expect("nvcc required for cubin")
        };

        let mut cmd = Command::new(compiler);
        cmd.current_dir(&cuda_dir);
        if use_clang_for_spec {
            let clang_arch = clang_ptx_arch_flag(spec.arch);
            cmd.arg("-x")
                .arg("cuda")
                .arg("--cuda-device-only")
                .arg(format!("--cuda-gpu-arch={clang_arch}"))
                .arg("--cuda-path=/nonexistent")
                .arg("-S")
                .arg("-O3")
                .arg("-std=c++17")
                .arg("-nocudalib")
                .arg("-nocudainc")
                .arg(&debug_prefix_map)
                .arg(&file_prefix_map)
                .arg("-I")
                .arg(&shim_inc_dir)
                .arg("-I")
                .arg(".");
            if spec.arch == "compute_75" && spec.profile == "compact128" {
                // `ldmatrix.m8n8.x4.trans.b16` and `mma.m8n8k16.s8` require PTX ISA 6.5 (CUDA 10.2+).
                cmd.args(["-Xclang", "-target-feature", "-Xclang", "+ptx65"]);
            }
        } else {
            cmd.arg(spec.format.nvcc_flag())
                .arg(format!("-arch={}", spec.arch))
                .arg("-O3")
                .arg("-std=c++17")
                .arg("-I")
                .arg(".");
        }

        for def in spec.extra_defines {
            cmd.arg(def);
        }

        cmd.arg("-o").arg(&out_file).arg(spec.source_file);

        let output = cmd.output().map_err(|source| NvccBuildError::Io {
            path: compiler.clone(),
            source,
        })?;
        if !output.status.success() {
            return Err(NvccBuildError::CompileFailed {
                source_file: spec.source_file.to_string(),
                arch: spec.arch.to_string(),
                code: output.status.code(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }

        let raw_payload = fs::read(&out_file).map_err(|source| NvccBuildError::Io {
            path: out_file.clone(),
            source,
        })?;

        let payload = match spec.format {
            CudaOutputFormat::CubinElf => {
                let exported = extract_elf64_defined_symbols(&raw_payload);
                let missing: Vec<&str> = spec
                    .symbols
                    .iter()
                    .copied()
                    .filter(|sym| !exported.contains(*sym))
                    .collect();
                if !missing.is_empty() {
                    return Err(NvccBuildError::MissingSymbols {
                        artifact_id: spec.artifact_id.clone(),
                        missing: missing.join(", "),
                    });
                }
                raw_payload
            }
            CudaOutputFormat::PtxText => {
                let normalized = normalize_ptx_for_bundle(&spec.artifact_id, &raw_payload)?;
                let text = std::str::from_utf8(&normalized[..normalized.len() - 1]).unwrap_or("");
                let exported = extract_ptx_entry_symbols(text);
                let missing: Vec<&str> = spec
                    .symbols
                    .iter()
                    .copied()
                    .filter(|sym| !exported.contains(*sym))
                    .collect();
                if !missing.is_empty() {
                    return Err(NvccBuildError::MissingSymbols {
                        artifact_id: spec.artifact_id.clone(),
                        missing: missing.join(", "),
                    });
                }
                normalized
            }
        };

        inputs.push(BundleInput {
            artifact_id: spec.artifact_id.clone(),
            vendor: "nvidia".to_string(),
            arch: spec.arch.to_string(),
            role: spec.role.to_string(),
            profile: spec.profile.to_string(),
            format: spec.format.as_manifest_str().to_string(),
            elf_machine: spec.format.elf_machine(),
            min_driver: spec.min_driver.to_string(),
            symbols: spec.symbols.iter().map(|s| (*s).to_string()).collect(),
            payload,
        });
    }

    if !opts.keep_intermediates {
        let _ = fs::remove_dir_all(&scratch_dir);
    }

    let bundle_bytes = build_prlkb(&build_id, inputs, true)?;
    let verified = verify_prlkb(&bundle_bytes)?;
    let bundle_sha256 = hex::encode(Sha256::digest(&bundle_bytes));

    if let Some(parent) = opts.output_path.parent() {
        fs::create_dir_all(parent).map_err(|source| NvccBuildError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let tmp_path = opts.output_path.with_extension("prlkb.tmp");
    fs::write(&tmp_path, &bundle_bytes).map_err(|source| NvccBuildError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    fs::rename(&tmp_path, &opts.output_path).map_err(|source| NvccBuildError::Io {
        path: opts.output_path.clone(),
        source,
    })?;

    Ok(NvccBuildReport {
        output_path: opts.output_path.clone(),
        build_id,
        compiler_version,
        targets: unique_targets,
        entry_count: verified.manifest.entries.len(),
        total_bytes: bundle_bytes.len(),
        bundle_sha256,
        dry_run: false,
        planned_artifacts: matrix,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle_prlkb::validate_code_object;

    #[test]
    fn cuda_matrix_matches_hal_router_artifact_ids_and_sources_exist() {
        let matrix = build_cuda_matrix(None);
        // 23 GEMM (16 standard/PTX + 7 compact128) + 10 jobprep + (7 * 3) support = 54 entries
        assert_eq!(matrix.len(), 54);

        let ids: BTreeSet<&str> = matrix.iter().map(|s| s.artifact_id.as_str()).collect();
        assert_eq!(ids.len(), matrix.len(), "artifact IDs must be unique");

        // Every single NVIDIA NoisyGEMM artifact_id routed by `tominer-hal::router::route_nvidia`
        // plus the 5 `compact128` P0-1 artifacts.
        let required_router_ids = [
            "nvidia-sm75-gemm-base-v1",
            "nvidia-sm75-gemm-azv3-v1",
            "nvidia-sm80-gemm-stock-v1",
            "nvidia-sm86-gemm-stock-v1",
            "nvidia-sm86-gemm-mem405-v1",
            "nvidia-sm89-gemm-stock-v1",
            "nvidia-sm89-gemm-mem405-v1",
            "nvidia-sm90a-gemm-stock-v1",
            "nvidia-sm100a-gemm-stock-v1",
            "nvidia-sm103a-gemm-stock-v1",
            "nvidia-sm120-gemm-stock-v1",
            "nvidia-sm120-gemm-mem405-v1",
            "nvidia-compute_75-gemm-ptx-v1",
            "nvidia-compute_80-gemm-ptx-v1",
            "nvidia-compute_89-gemm-ptx-v1",
            "nvidia-compute_90-gemm-ptx-v1",
            "cuda-sm75-compact128-v1",
            "cuda-ptx-compute75-compact128-v1",
            "cuda-sm86-compact128-v1",
            "cuda-sm89-compact128-v1",
            "cuda-sm120-compact128-v1",
            "cuda-ptx-compute80-compact128-v1",
            "cuda-ptx-compute120-compact128-v1",
            "nvidia-compute_75-jobprep-v1",
            "nvidia-compute_80-jobprep-v1",
            "nvidia-compute_75-challenge-v1",
            "nvidia-compute_75-vramcheck-v1",
            "nvidia-compute_75-clockprobe-v1",
        ];
        for req in required_router_ids {
            assert!(
                ids.contains(req),
                "CUDA build matrix missing router artifact_id '{req}'"
            );
        }

        // Verify sm_89 exports both tile and CUDA 12.4 conditional control kernel
        let sm89 = matrix
            .iter()
            .find(|s| s.artifact_id == "nvidia-sm89-gemm-mem405-v1")
            .unwrap();
        assert!(sm89.symbols.contains(&"prl_gemm_sm89_tile"));
        assert!(sm89.symbols.contains(&"prl_gemm_cond_control"));
        assert!(sm89.extra_defines.contains(&"-DPRL_MEM405=1"));
        assert!(sm89.extra_defines.contains(&"-DPRL_L2_PERSIST=1"));

        // Verify compact128 exports all 7 rank-128 basis-resident kernel symbols and sm_120 defines
        for compact_id in [
            "cuda-ptx-compute80-compact128-v1",
            "cuda-ptx-compute120-compact128-v1",
            "cuda-sm120-compact128-v1",
        ] {
            let entry = matrix.iter().find(|s| s.artifact_id == compact_id).unwrap();
            for sym in COMPACT128_SYMBOLS {
                assert!(entry.symbols.contains(sym));
            }
            if compact_id.contains("120") {
                assert!(entry.extra_defines.contains(&"-DPRL_COMPACT128_SM120=1"));
            } else {
                assert!(!entry.extra_defines.contains(&"-DPRL_COMPACT128_SM120=1"));
            }
        }

        let jobprep_ptx = matrix
            .iter()
            .find(|s| s.artifact_id == "nvidia-compute_80-jobprep-v1")
            .unwrap();
        assert!(jobprep_ptx.symbols.contains(&"prl_jobprep_const_leaf_cvs"));
        assert!(jobprep_ptx.symbols.contains(&"prl_jobprep_zero_leaf_cvs"));

        // Verify dry-run confirms every referenced .cu file exists under kernels/cuda/
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        let report = build_cuda_bundle(
            &root,
            &NvccBuildOptions {
                targets: None,
                output_path: root.join("target/prlkb/tominer-cuda.prlkb"),
                keep_intermediates: false,
                dry_run: true,
                clang_ptx: false,
            },
        )
        .unwrap();
        assert!(report.dry_run);
        assert_eq!(report.entry_count, 54);
    }

    #[test]
    fn ptx_normalization_and_symbol_extraction() {
        let raw_ptx = b"// Generated by NVIDIA NVVM Compiler\r\n//\r\n.version 8.4\r\n.target sm_89\r\n.visible .entry prl_gemm_ptx_tile(\r\n    .param .u64 a\r\n)\r\n{\r\n    ret;\r\n}\r\n";
        let normalized = normalize_ptx_for_bundle("nvidia-compute_89-gemm-ptx-v1", raw_ptx).unwrap();
        validate_code_object("nvidia-compute_89-gemm-ptx-v1", "ptx_text", None, &normalized)
            .unwrap();
        let text = std::str::from_utf8(&normalized[..normalized.len() - 1]).unwrap();
        let syms = extract_ptx_entry_symbols(text);
        assert!(syms.contains("prl_gemm_ptx_tile"));
    }
}
