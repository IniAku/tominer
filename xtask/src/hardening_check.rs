//! Pure-Rust ELF64, PE32+, and workspace hygiene hardening auditors (Milestone M4).

use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;
use thiserror::Error;

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ET_DYN: u16 = 3;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_NOTE: u32 = 4;
const PT_GNU_STACK: u32 = 0x6474_e551;
const PT_GNU_RELRO: u32 = 0x6474_e552;
const PT_GNU_PROPERTY: u32 = 0x6474_e553;

const PF_X: u32 = 0x1;
const PF_W: u32 = 0x2;

const DT_NULL: i64 = 0;
const DT_NEEDED: i64 = 1;
const DT_STRTAB: i64 = 5;
const DT_STRSZ: i64 = 10;
const DT_BIND_NOW: i64 = 24;
const DT_FLAGS: i64 = 30;
const DT_FLAGS_1: i64 = 0x6fff_fffb;

const DF_BIND_NOW: u64 = 0x8;
const DF_1_NOW: u64 = 0x1;
const DF_1_PIE: u64 = 0x0800_0000;

const SHT_NOBITS: u32 = 8;
const SHF_EXECINSTR: u64 = 0x4;

const NT_GNU_PROPERTY_TYPE_0: u32 = 5;
const GNU_PROPERTY_X86_FEATURE_1_AND: u32 = 0xc000_0002;
const GNU_PROPERTY_X86_FEATURE_1_IBT: u32 = 0x1;
const GNU_PROPERTY_X86_FEATURE_1_SHSTK: u32 = 0x2;

const PE32_PLUS_MAGIC: u16 = 0x020b;
const IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA: u16 = 0x0020;
const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
const IMAGE_DLLCHARACTERISTICS_NX_COMPAT: u16 = 0x0100;
const IMAGE_DLLCHARACTERISTICS_GUARD_CF: u16 = 0x4000;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

/// XOR key used so `xtask` itself does not embed forbidden literal signatures in `.rodata`.
const MARKER_XOR_KEY: u8 = 0xAA;

const FORBIDDEN_CORE_DEPS: &[&str] = &[
    "tokio",
    "axum",
    "hyper",
    "rustls",
    "libloading",
    "reqwest",
];

const FORBIDDEN_OC_HELPER_DEPS: &[&str] = &[
    "tokio",
    "axum",
    "tominer-stratum",
    "tominer-pearl",
    "tominer-hal",
];

const FORBIDDEN_GPU_DT_NEEDED: &[&str] = &[
    "libcuda",
    "libamdhip64",
    "libnvidia-ml",
    "libOpenCL",
    "libhsa-runtime64",
];

/// Encoded forbidden binary markers (`byte ^ 0xAA`).
struct EncodedMarker {
    label: &'static str,
    encoded: &'static [u8],
}

const FORBIDDEN_BINARY_MARKERS: &[EncodedMarker] = &[
    // U-P-X-!
    EncodedMarker {
        label: "UPX-packer signature",
        encoded: &[0xFF, 0xFA, 0xF2, 0x8B],
    },
    // a-n-t-i-p-r-o-f-i-l-e-r-.-r-s
    EncodedMarker {
        label: "anti-profiler-rs marker",
        encoded: &[
            0xCB, 0xC4, 0xDE, 0xC3, 0xDA, 0xD8, 0xC5, 0xCC, 0xC3, 0xC6, 0xCF, 0xD8, 0x84, 0xD8,
            0xD9,
        ],
    },
    // W-i-n-R-i-n-g-0-x-6-4-.-s-y-s
    EncodedMarker {
        label: "WinRing0x64-sys ring-0 driver",
        encoded: &[
            0xFD, 0xC3, 0xC4, 0xF8, 0xC3, 0xC4, 0xCD, 0x9A, 0xD2, 0x9C, 0x9E, 0x84, 0xD9, 0xD3,
            0xD9,
        ],
    },
];

const FORBIDDEN_SOURCE_PATTERNS: &[(&str, &str)] = &[
    ("Command::new(\"wget\")", "external wget subprocess call"),
    ("Command::new(\"curl\")", "external curl subprocess call"),
    ("PR_SET_DUMPABLE", "anti-profiler PR_SET_DUMPABLE call"),
    ("ptrace", "anti-debug ptrace usage"),
    ("EXIT_DEV_FEE", "prohibited dev-fee exit constant"),
    ("exit(71)", "prohibited exit 71 emission"),
];

#[derive(Debug, Error)]
pub enum HardeningError {
    #[error("I/O error at '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("malformed binary: {0}")]
    MalformedBinary(String),

    #[error("ELF64 hardening violation(s):\n{0}")]
    ElfHardeningFailed(String),

    #[error("PE32+ hardening violation(s):\n{0}")]
    PeHardeningFailed(String),

    #[error("binary privacy/path leak(s) detected:\n{0}")]
    PrivacyLeak(String),

    #[error("failed to parse TOML '{path}': {detail}")]
    TomlParse { path: PathBuf, detail: String },

    #[error("workspace dependency violation in '{manifest}': {deps}")]
    ForbiddenWorkspaceDeps { manifest: PathBuf, deps: String },

    #[error("workspace source hygiene violation(s):\n{0}")]
    ForbiddenSourcePatterns(String),

    #[error("prohibited .sys driver file(s) found in repository:\n{0}")]
    ForbiddenSysFiles(String),
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Elf64AuditReport {
    pub pie: bool,
    pub full_relro: bool,
    pub nx_stack: bool,
    pub rwx_load_segments: usize,
    pub executable_nobits_sections: usize,
    pub gnu_property_present: bool,
    pub cet_ibt: bool,
    pub cet_shstk: bool,
    pub dt_needed: Vec<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PeAuditReport {
    pub dynamic_base: bool,
    pub high_entropy_va: bool,
    pub nx_compat: bool,
    pub guard_cf: bool,
    pub rwx_sections: usize,
    pub section_count: usize,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct WorkspaceHygieneReport {
    pub core_deps_checked: bool,
    pub oc_helper_deps_checked: bool,
    pub scanned_rs_files: usize,
    pub sys_files_found: usize,
}

/// Audits an ELF64 binary in memory against M4 hardening, `dlopen`-only, and policy invariants.
pub fn audit_elf64_bytes(bytes: &[u8]) -> Result<Elf64AuditReport, HardeningError> {
    if bytes.len() < 64 {
        return Err(HardeningError::MalformedBinary(
            "file smaller than 64-byte ELF64 header".to_string(),
        ));
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err(HardeningError::MalformedBinary("missing ELF magic".to_string()));
    }
    if bytes[4] != ELFCLASS64 {
        return Err(HardeningError::MalformedBinary(format!(
            "expected ELFCLASS64 (2), found {}",
            bytes[4]
        )));
    }
    if bytes[5] != ELFDATA2LSB {
        return Err(HardeningError::MalformedBinary(format!(
            "expected little-endian ELFDATA2LSB (1), found {}",
            bytes[5]
        )));
    }

    let e_type = read_u16_le(bytes, 16)?;
    let e_phoff = read_u64_le(bytes, 32)? as usize;
    let e_shoff = read_u64_le(bytes, 40)? as usize;
    let e_ehsize = read_u16_le(bytes, 52)? as usize;
    let e_phentsize = read_u16_le(bytes, 54)? as usize;
    let e_phnum = read_u16_le(bytes, 56)? as usize;
    let e_shentsize = read_u16_le(bytes, 58)? as usize;
    let e_shnum = read_u16_le(bytes, 60)? as usize;

    if e_ehsize < 64 {
        return Err(HardeningError::MalformedBinary(format!(
            "invalid e_ehsize {e_ehsize}"
        )));
    }
    if e_phnum > 0 && e_phentsize < 56 {
        return Err(HardeningError::MalformedBinary(format!(
            "invalid e_phentsize {e_phentsize}"
        )));
    }

    let mut load_segments = Vec::new();
    let mut rwx_load_segments = 0usize;
    let mut has_relro = false;
    let mut stack_flags: Option<u32> = None;
    let mut dynamic_range: Option<(usize, usize)> = None;
    let mut note_ranges: Vec<(usize, usize)> = Vec::new();

    for i in 0..e_phnum {
        let ph_delta = i
            .checked_mul(e_phentsize)
            .ok_or_else(|| HardeningError::MalformedBinary("phdr index overflow".to_string()))?;
        let off = e_phoff
            .checked_add(ph_delta)
            .ok_or_else(|| HardeningError::MalformedBinary("phdr offset overflow".to_string()))?;
        let off_end = off
            .checked_add(56)
            .ok_or_else(|| HardeningError::MalformedBinary("phdr end overflow".to_string()))?;
        if off_end > bytes.len() {
            return Err(HardeningError::MalformedBinary(
                "program header out of bounds".to_string(),
            ));
        }

        let p_type = read_u32_le(bytes, off)?;
        let p_flags = read_u32_le(bytes, off + 4)?;
        let p_offset = read_u64_le(bytes, off + 8)? as usize;
        let p_vaddr = read_u64_le(bytes, off + 16)?;
        let p_filesz = read_u64_le(bytes, off + 32)? as usize;

        match p_type {
            PT_LOAD => {
                if (p_flags & (PF_W | PF_X)) == (PF_W | PF_X) {
                    rwx_load_segments += 1;
                }
                load_segments.push((p_vaddr, p_offset, p_filesz));
            }
            PT_DYNAMIC => {
                dynamic_range = Some((p_offset, p_filesz));
            }
            PT_GNU_RELRO => {
                has_relro = true;
            }
            PT_GNU_STACK => {
                stack_flags = Some(p_flags);
            }
            PT_NOTE | PT_GNU_PROPERTY => {
                note_ranges.push((p_offset, p_filesz));
            }
            _ => {}
        }
    }

    let mut has_bind_now = false;
    let mut df_bind_now = false;
    let mut df_1_now = false;
    let mut df_1_pie = false;
    let mut strtab_vaddr: Option<u64> = None;
    let mut strtab_sz: Option<usize> = None;
    let mut needed_offsets: Vec<usize> = Vec::new();

    if let Some((dyn_off, dyn_sz)) = dynamic_range {
        let dyn_end = dyn_off.checked_add(dyn_sz).unwrap_or(bytes.len()).min(bytes.len());
        let mut cur = dyn_off;
        while cur + 16 <= dyn_end {
            let d_tag = read_i64_le(bytes, cur)?;
            let d_val = read_u64_le(bytes, cur + 8)?;
            cur += 16;

            if d_tag == DT_NULL {
                break;
            }
            match d_tag {
                DT_NEEDED => needed_offsets.push(d_val as usize),
                DT_STRTAB => strtab_vaddr = Some(d_val),
                DT_STRSZ => strtab_sz = Some(d_val as usize),
                DT_BIND_NOW => has_bind_now = true,
                DT_FLAGS => {
                    if (d_val & DF_BIND_NOW) != 0 {
                        df_bind_now = true;
                    }
                }
                DT_FLAGS_1 => {
                    if (d_val & DF_1_NOW) != 0 {
                        df_1_now = true;
                    }
                    if (d_val & DF_1_PIE) != 0 {
                        df_1_pie = true;
                    }
                }
                _ => {}
            }
        }
    }

    let dt_needed = extract_dt_needed(bytes, &load_segments, strtab_vaddr, strtab_sz, &needed_offsets)?;
    let (gnu_property_present, cet_ibt, cet_shstk) = parse_gnu_property_notes(bytes, &note_ranges);
    let executable_nobits_sections = count_executable_nobits(bytes, e_shoff, e_shentsize, e_shnum)?;

    let pie = e_type == ET_DYN && df_1_pie;
    let full_relro = has_relro && (has_bind_now || df_bind_now || df_1_now);
    let nx_stack = matches!(stack_flags, Some(flags) if (flags & PF_X) == 0);

    let mut violations = Vec::new();
    if !pie {
        violations.push(format!(
            "PIE not enabled (e_type={e_type}, expected ET_DYN=3; DF_1_PIE={df_1_pie})"
        ));
    }
    if !full_relro {
        violations.push(format!(
            "Full RELRO not enabled (PT_GNU_RELRO={has_relro}, BIND_NOW={})",
            has_bind_now || df_bind_now || df_1_now
        ));
    }
    if !nx_stack {
        violations.push(format!(
            "NX stack not enforced (PT_GNU_STACK flags={stack_flags:?})"
        ));
    }
    if rwx_load_segments > 0 {
        violations.push(format!(
            "found {rwx_load_segments} RWX PT_LOAD segment(s) with PF_W | PF_X"
        ));
    }
    if executable_nobits_sections > 0 {
        violations.push(format!(
            "found {executable_nobits_sections} executable SHT_NOBITS (.bss unpack) section(s)"
        ));
    }

    for lib in &dt_needed {
        for &forbidden in FORBIDDEN_GPU_DT_NEEDED {
            if lib.starts_with(forbidden) {
                violations.push(format!(
                    "forbidden compile-time GPU library in DT_NEEDED: '{lib}' (dlopen-only invariant violated)"
                ));
            }
        }
    }

    for marker in scan_forbidden_markers(bytes, FORBIDDEN_BINARY_MARKERS) {
        violations.push(format!("forbidden binary marker detected: {marker}"));
    }

    if !violations.is_empty() {
        return Err(HardeningError::ElfHardeningFailed(violations.join("\n")));
    }

    Ok(Elf64AuditReport {
        pie,
        full_relro,
        nx_stack,
        rwx_load_segments,
        executable_nobits_sections,
        gnu_property_present,
        cet_ibt,
        cet_shstk,
        dt_needed,
    })
}

/// Audits a PE32+ (Windows x86_64) binary in memory against M4 ASLR, NX, CFG, and policy gates.
pub fn audit_pe32_plus_bytes(bytes: &[u8]) -> Result<PeAuditReport, HardeningError> {
    audit_pe32_plus_bytes_inner(bytes, true)
}

/// Audits a PE32+ binary without requiring MSVC-specific DllCharacteristics (`DYNAMIC_BASE`,
/// `HIGH_ENTROPY_VA`, `NX_COMPAT`, `GUARD_CF`), used for MinGW `-gnu` cross-builds while still
/// enforcing valid `MZ`/`PE\0\0` structure, zero RWX sections, and zero forbidden markers.
pub fn audit_pe32_plus_basic_bytes(bytes: &[u8]) -> Result<PeAuditReport, HardeningError> {
    audit_pe32_plus_bytes_inner(bytes, false)
}

fn audit_pe32_plus_bytes_inner(
    bytes: &[u8],
    enforce_dll_characteristics: bool,
) -> Result<PeAuditReport, HardeningError> {
    if bytes.len() < 0x40 || &bytes[0..2] != b"MZ" {
        return Err(HardeningError::MalformedBinary(
            "missing DOS MZ header".to_string(),
        ));
    }

    let e_lfanew = read_u32_le(bytes, 0x3c)? as usize;
    if e_lfanew + 24 > bytes.len() || &bytes[e_lfanew..e_lfanew + 4] != b"PE\0\0" {
        return Err(HardeningError::MalformedBinary(
            "missing PE\\0\\0 signature".to_string(),
        ));
    }

    let coff_off = e_lfanew + 4;
    let num_sections = read_u16_le(bytes, coff_off + 2)? as usize;
    let size_of_opt_hdr = read_u16_le(bytes, coff_off + 16)? as usize;
    let opt_off = coff_off + 20;

    if size_of_opt_hdr < 72 || opt_off + size_of_opt_hdr > bytes.len() {
        return Err(HardeningError::MalformedBinary(
            "PE32+ optional header truncated".to_string(),
        ));
    }

    let magic = read_u16_le(bytes, opt_off)?;
    if magic != PE32_PLUS_MAGIC {
        return Err(HardeningError::MalformedBinary(format!(
            "expected PE32+ magic 0x020b, found 0x{magic:04x}"
        )));
    }

    let dll_chars = read_u16_le(bytes, opt_off + 70)?;
    let dynamic_base = (dll_chars & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE) != 0;
    let high_entropy_va = (dll_chars & IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA) != 0;
    let nx_compat = (dll_chars & IMAGE_DLLCHARACTERISTICS_NX_COMPAT) != 0;
    let guard_cf = (dll_chars & IMAGE_DLLCHARACTERISTICS_GUARD_CF) != 0;

    let sec_table_off = opt_off + size_of_opt_hdr;
    let mut rwx_sections = 0usize;
    for i in 0..num_sections {
        let sec_off = sec_table_off + i * 40;
        if sec_off + 40 > bytes.len() {
            return Err(HardeningError::MalformedBinary(
                "PE section header out of bounds".to_string(),
            ));
        }
        let characteristics = read_u32_le(bytes, sec_off + 36)?;
        if (characteristics & (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE))
            == (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE)
        {
            rwx_sections += 1;
        }
    }

    let mut violations = Vec::new();
    if enforce_dll_characteristics {
        if !dynamic_base {
            violations.push("missing IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE (ASLR)".to_string());
        }
        if !high_entropy_va {
            violations.push(
                "missing IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA (64-bit ASLR)".to_string(),
            );
        }
        if !nx_compat {
            violations.push("missing IMAGE_DLLCHARACTERISTICS_NX_COMPAT (DEP/NX)".to_string());
        }
        if !guard_cf {
            violations
                .push("missing IMAGE_DLLCHARACTERISTICS_GUARD_CF (Control Flow Guard)".to_string());
        }
    }
    if rwx_sections > 0 {
        violations.push(format!("found {rwx_sections} RWX PE section(s)"));
    }

    for marker in scan_forbidden_markers(bytes, FORBIDDEN_BINARY_MARKERS) {
        violations.push(format!("forbidden binary marker detected: {marker}"));
    }

    if !violations.is_empty() {
        return Err(HardeningError::PeHardeningFailed(violations.join("\n")));
    }

    Ok(PeAuditReport {
        dynamic_base,
        high_entropy_va,
        nx_compat,
        guard_cf,
        rwx_sections,
        section_count: num_sections,
    })
}

/// Scans a compiled release binary or `.prlkb` bundle for leaked host user paths,
/// Cargo/Rustup toolchain locations, workspace parent directory names, or username strings.
pub fn audit_binary_privacy_bytes(
    bytes: &[u8],
    workspace_root: Option<&Path>,
) -> Result<(), HardeningError> {
    let mut needles: Vec<(String, Vec<u8>)> = Vec::new();
    let mut push_needle = |label: String, pat: String| {
        if pat.len() < 4 {
            return;
        }
        let raw = pat.into_bytes();
        if !needles.iter().any(|(_, existing)| existing == &raw) {
            needles.push((label, raw));
        }
    };

    // Generic host user & toolchain prefixes constructed without embedding contiguous host-path literals.
    push_needle("unix home path prefix".to_string(), ["", "home", ""].join("/"));
    push_needle("macos home path prefix".to_string(), ["", "Users", ""].join("/"));
    push_needle(
        "windows user profile prefix".to_string(),
        ["C:", "Users", ""].join("\\"),
    );
    push_needle(
        "cargo registry path (unix)".to_string(),
        [".cargo", "registry"].join("/"),
    );
    push_needle(
        "cargo registry path (win)".to_string(),
        [".cargo", "registry"].join("\\"),
    );
    push_needle(
        "rustup toolchain path (unix)".to_string(),
        [".rustup", "toolchains"].join("/"),
    );
    push_needle(
        "rustup toolchain path (win)".to_string(),
        [".rustup", "toolchains"].join("\\"),
    );

    const REMAPPED_TARGETS: &[&str] = &["/src", "/cargo", "/rustup", "/build"];
    for var in ["HOME", "USERPROFILE", "CARGO_HOME", "RUSTUP_HOME"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim_end_matches(['/', '\\']).to_string();
            if trimmed.len() >= 4 && !REMAPPED_TARGETS.contains(&trimmed.as_str()) {
                let unix_form = trimmed.replace('\\', "/");
                let win_form = trimmed.replace('/', "\\");
                push_needle(format!("env {var} path"), unix_form.clone());
                if win_form != unix_form {
                    push_needle(format!("env {var} path (win)"), win_form);
                }
            }
        }
    }

    if let Some(root) = workspace_root {
        let root_str = root.to_string_lossy().trim_end_matches(['/', '\\']).to_string();
        if root_str.len() >= 4 && !REMAPPED_TARGETS.contains(&root_str.as_str()) {
            let unix_form = root_str.replace('\\', "/");
            let win_form = root_str.replace('/', "\\");
            push_needle("workspace root path".to_string(), unix_form.clone());
            if win_form != unix_form {
                push_needle("workspace root path (win)".to_string(), win_form);
            }
        }
        if let Some(parent_name) = root
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
        {
            if parent_name.len() >= 6 {
                push_needle(
                    "workspace parent directory (unix)".to_string(),
                    format!("/{parent_name}/"),
                );
                push_needle(
                    "workspace parent directory (win)".to_string(),
                    format!("\\{parent_name}\\"),
                );
                if parent_name.len() >= 10 {
                    push_needle(
                        "workspace parent directory name".to_string(),
                        parent_name.to_string(),
                    );
                }
            }
        }
    }

    const GENERIC_USER_TOKENS: &[&str] = &[
        "root", "user", "main", "test", "rust", "code", "work", "data", "home", "temp", "build",
        "builder", "admin", "linux", "arch", "runner",
    ];
    for var in ["USER", "USERNAME"] {
        if let Ok(user) = std::env::var(var) {
            let trimmed = user.trim();
            if trimmed.len() >= 4 {
                push_needle(format!("{var} path segment (unix)"), format!("/{trimmed}/"));
                push_needle(format!("{var} path segment (win)"), format!("\\{trimmed}\\"));
                let lower = trimmed.to_ascii_lowercase();
                if !GENERIC_USER_TOKENS.contains(&lower.as_str()) {
                    push_needle(format!("{var} identifier"), trimmed.to_string());
                }
            }
        }
    }

    if needles.is_empty() {
        return Ok(());
    }

    // Index needles by first byte so we scan `bytes` in a single linear pass.
    let mut by_first: [Vec<usize>; 256] = std::array::from_fn(|_| Vec::new());
    for (idx, (_, pat)) in needles.iter().enumerate() {
        by_first[pat[0] as usize].push(idx);
    }

    let mut matched = vec![false; needles.len()];
    let mut hits = Vec::new();
    for (pos, &b) in bytes.iter().enumerate() {
        let candidates = &by_first[b as usize];
        if candidates.is_empty() {
            continue;
        }
        let tail = &bytes[pos..];
        for &idx in candidates {
            if matched[idx] {
                continue;
            }
            let (ref label, ref pat) = needles[idx];
            if tail.starts_with(pat) {
                matched[idx] = true;
                let preview = String::from_utf8_lossy(pat);
                hits.push(format!("  {label} at byte offset 0x{pos:x} ('{preview}')"));
            }
        }
    }

    if !hits.is_empty() {
        return Err(HardeningError::PrivacyLeak(hits.join("\n")));
    }
    Ok(())
}

/// Audits workspace Cargo manifests, `.rs` sources under `crates/`, and checks for `.sys` drivers.
pub fn audit_workspace_hygiene(root: &Path) -> Result<WorkspaceHygieneReport, HardeningError> {
    check_manifest_forbidden_deps(&root.join("crates/tominer-core/Cargo.toml"), FORBIDDEN_CORE_DEPS)?;

    let oc_helper_manifest = root.join("crates/tominer-oc-helper/Cargo.toml");
    let oc_helper_deps_checked = if oc_helper_manifest.is_file() {
        check_manifest_forbidden_deps(&oc_helper_manifest, FORBIDDEN_OC_HELPER_DEPS)?;
        true
    } else {
        false
    };

    let scanned_rs_files = scan_sources_for_forbidden_patterns(&root.join("crates"))?;

    let mut sys_files = Vec::new();
    collect_sys_files(root, &mut sys_files)?;
    if !sys_files.is_empty() {
        let joined = sys_files
            .iter()
            .map(|p| format!("  {}", p.display()))
            .collect::<Vec<_>>()
            .join("\n");
        return Err(HardeningError::ForbiddenSysFiles(joined));
    }

    Ok(WorkspaceHygieneReport {
        core_deps_checked: true,
        oc_helper_deps_checked,
        scanned_rs_files,
        sys_files_found: 0,
    })
}

pub fn check_manifest_forbidden_deps(
    manifest_path: &Path,
    forbidden_list: &[&str],
) -> Result<(), HardeningError> {
    let raw = fs::read_to_string(manifest_path).map_err(|source| HardeningError::Io {
        path: manifest_path.to_path_buf(),
        source,
    })?;
    let doc: toml::Value = toml::from_str(&raw).map_err(|e| HardeningError::TomlParse {
        path: manifest_path.to_path_buf(),
        detail: e.to_string(),
    })?;

    let mut violations = Vec::new();
    if let Some(deps) = doc.get("dependencies").and_then(toml::Value::as_table) {
        for &forbidden in forbidden_list {
            if deps.contains_key(forbidden) {
                violations.push(forbidden.to_string());
            }
        }
    }
    if let Some(targets) = doc.get("target").and_then(toml::Value::as_table) {
        for (target_name, target_tbl) in targets {
            if let Some(deps) = target_tbl.get("dependencies").and_then(toml::Value::as_table) {
                for &forbidden in forbidden_list {
                    if deps.contains_key(forbidden) {
                        violations.push(format!("{target_name}:{forbidden}"));
                    }
                }
            }
        }
    }

    if !violations.is_empty() {
        return Err(HardeningError::ForbiddenWorkspaceDeps {
            manifest: manifest_path.to_path_buf(),
            deps: violations.join(", "),
        });
    }
    Ok(())
}

pub fn scan_sources_for_forbidden_patterns(crates_dir: &Path) -> Result<usize, HardeningError> {
    let mut rs_files = Vec::new();
    collect_rs_files(crates_dir, &mut rs_files)?;

    let mut hits = Vec::new();
    for file in &rs_files {
        let content = fs::read_to_string(file).map_err(|source| HardeningError::Io {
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
        return Err(HardeningError::ForbiddenSourcePatterns(hits.join("\n")));
    }
    Ok(rs_files.len())
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), HardeningError> {
    let entries = fs::read_dir(dir).map_err(|source| HardeningError::Io {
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

fn collect_sys_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), HardeningError> {
    let entries = fs::read_dir(dir).map_err(|source| HardeningError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if name == "target" || name == ".git" {
                    continue;
                }
            }
            collect_sys_files(&path, out)?;
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("sys"))
        {
            out.push(path);
        }
    }
    Ok(())
}

fn extract_dt_needed(
    bytes: &[u8],
    load_segments: &[(u64, usize, usize)],
    strtab_vaddr: Option<u64>,
    strtab_sz: Option<usize>,
    needed_offsets: &[usize],
) -> Result<Vec<String>, HardeningError> {
    if needed_offsets.is_empty() {
        return Ok(Vec::new());
    }
    let Some(vaddr) = strtab_vaddr else {
        return Err(HardeningError::MalformedBinary(
            "DT_NEEDED present without DT_STRTAB".to_string(),
        ));
    };
    let strtab_off = vaddr_to_offset(vaddr, load_segments).ok_or_else(|| {
        HardeningError::MalformedBinary(format!("failed to map DT_STRTAB 0x{vaddr:x}"))
    })?;
    let max_len = strtab_sz.unwrap_or_else(|| bytes.len().saturating_sub(strtab_off));
    let strtab_end = strtab_off.saturating_add(max_len).min(bytes.len());

    let mut out = Vec::with_capacity(needed_offsets.len());
    for &rel_off in needed_offsets {
        let start = strtab_off.saturating_add(rel_off);
        if start >= strtab_end {
            return Err(HardeningError::MalformedBinary(
                "DT_NEEDED offset outside DT_STRTAB".to_string(),
            ));
        }
        let end = bytes[start..strtab_end]
            .iter()
            .position(|&b| b == 0)
            .map(|pos| start + pos)
            .unwrap_or(strtab_end);
        out.push(String::from_utf8_lossy(&bytes[start..end]).into_owned());
    }
    Ok(out)
}

fn vaddr_to_offset(vaddr: u64, load_segments: &[(u64, usize, usize)]) -> Option<usize> {
    for &(seg_vaddr, seg_off, seg_filesz) in load_segments {
        let seg_end = seg_vaddr.checked_add(seg_filesz as u64)?;
        if vaddr >= seg_vaddr && vaddr < seg_end {
            let delta = (vaddr - seg_vaddr) as usize;
            return seg_off.checked_add(delta);
        }
    }
    None
}

fn parse_gnu_property_notes(bytes: &[u8], note_ranges: &[(usize, usize)]) -> (bool, bool, bool) {
    let mut gnu_property_present = false;
    let mut cet_ibt = false;
    let mut cet_shstk = false;

    for &(start, size) in note_ranges {
        let end = start.saturating_add(size).min(bytes.len());
        let mut cur = start;
        while cur + 12 <= end {
            let Ok(namesz) = read_u32_le(bytes, cur) else {
                break;
            };
            let Ok(descsz) = read_u32_le(bytes, cur + 4) else {
                break;
            };
            let Ok(ntype) = read_u32_le(bytes, cur + 8) else {
                break;
            };
            cur += 12;

            let name_aligned = align_up(namesz as usize, 4);
            let desc_aligned = align_up(descsz as usize, 4);
            if cur + name_aligned + desc_aligned > end {
                break;
            }

            let name_bytes = &bytes[cur..cur + (namesz as usize)];
            let desc_start = cur + name_aligned;
            let desc_end = desc_start + (descsz as usize);
            cur = desc_start + desc_aligned;

            if ntype == NT_GNU_PROPERTY_TYPE_0 && name_bytes == b"GNU\0" {
                gnu_property_present = true;
                let mut prop_cur = desc_start;
                while prop_cur + 8 <= desc_end {
                    let Ok(pr_type) = read_u32_le(bytes, prop_cur) else {
                        break;
                    };
                    let Ok(pr_datasz) = read_u32_le(bytes, prop_cur + 4) else {
                        break;
                    };
                    prop_cur += 8;
                    let data_aligned = align_up(pr_datasz as usize, 8);
                    if prop_cur + (pr_datasz as usize) > desc_end {
                        break;
                    }
                    if pr_type == GNU_PROPERTY_X86_FEATURE_1_AND && pr_datasz >= 4 {
                        if let Ok(bits) = read_u32_le(bytes, prop_cur) {
                            if (bits & GNU_PROPERTY_X86_FEATURE_1_IBT) != 0 {
                                cet_ibt = true;
                            }
                            if (bits & GNU_PROPERTY_X86_FEATURE_1_SHSTK) != 0 {
                                cet_shstk = true;
                            }
                        }
                    }
                    prop_cur = prop_cur.saturating_add(data_aligned);
                }
            }
        }
    }

    (gnu_property_present, cet_ibt, cet_shstk)
}

fn count_executable_nobits(
    bytes: &[u8],
    e_shoff: usize,
    e_shentsize: usize,
    e_shnum: usize,
) -> Result<usize, HardeningError> {
    if e_shnum == 0 || e_shoff == 0 {
        return Ok(0);
    }
    if e_shentsize < 64 {
        return Err(HardeningError::MalformedBinary(format!(
            "invalid e_shentsize {e_shentsize}"
        )));
    }
    let mut count = 0usize;
    for i in 0..e_shnum {
        let off = e_shoff
            .checked_add(i * e_shentsize)
            .ok_or_else(|| HardeningError::MalformedBinary("shdr offset overflow".to_string()))?;
        if off + 64 > bytes.len() {
            return Err(HardeningError::MalformedBinary(
                "section header out of bounds".to_string(),
            ));
        }
        let sh_type = read_u32_le(bytes, off + 4)?;
        let sh_flags = read_u64_le(bytes, off + 8)?;
        if sh_type == SHT_NOBITS && (sh_flags & SHF_EXECINSTR) != 0 {
            count += 1;
        }
    }
    Ok(count)
}

fn scan_forbidden_markers(haystack: &[u8], markers: &[EncodedMarker]) -> Vec<&'static str> {
    let mut hits = Vec::new();
    for marker in markers {
        let pat = marker.encoded;
        if pat.is_empty() || haystack.len() < pat.len() {
            continue;
        }
        let found = haystack
            .windows(pat.len())
            .any(|win| win.iter().zip(pat.iter()).all(|(&h, &e)| (h ^ MARKER_XOR_KEY) == e));
        if found {
            hits.push(marker.label);
        }
    }
    hits
}

fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, HardeningError> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| HardeningError::MalformedBinary(format!("u16 OOB at 0x{offset:x}")))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, HardeningError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| HardeningError::MalformedBinary(format!("u32 OOB at 0x{offset:x}")))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, HardeningError> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| HardeningError::MalformedBinary(format!("u64 OOB at 0x{offset:x}")))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_i64_le(bytes: &[u8], offset: usize) -> Result<i64, HardeningError> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| HardeningError::MalformedBinary(format!("i64 OOB at 0x{offset:x}")))?;
    Ok(i64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Elf64BuilderOpts {
        e_type: u16,
        relro: bool,
        bind_now: bool,
        df_1_pie: bool,
        stack_flags: u32,
        rwx_load: bool,
        exec_bss: bool,
        needed: Vec<&'static str>,
        include_cet: bool,
        extra_payload: Vec<u8>,
    }

    impl Default for Elf64BuilderOpts {
        fn default() -> Self {
            Self {
                e_type: ET_DYN,
                relro: true,
                bind_now: true,
                df_1_pie: true,
                stack_flags: 0x6, // PF_R | PF_W
                rwx_load: false,
                exec_bss: false,
                needed: vec!["libc.so.6"],
                include_cet: true,
                extra_payload: Vec::new(),
            }
        }
    }

    fn build_synthetic_elf64(opts: &Elf64BuilderOpts) -> Vec<u8> {
        // Layout:
        // 0x000..0x040: Elf64_Ehdr
        // 0x040..0x200: Elf64_Phdr table (max 7 phdrs * 56 = 392 B)
        // 0x200..0x300: .dynstr
        // 0x300..0x400: .dynamic
        // 0x400..0x480: .note.gnu.property
        // 0x480..0x500: extra payload
        // 0x500..0x580: Elf64_Shdr (optional)
        let mut buf = vec![0u8; 0x600];

        // .dynstr at 0x200
        let mut dynstr = vec![0u8];
        let mut needed_offs = Vec::new();
        for lib in &opts.needed {
            needed_offs.push(dynstr.len() as u64);
            dynstr.extend_from_slice(lib.as_bytes());
            dynstr.push(0);
        }
        buf[0x200..0x200 + dynstr.len()].copy_from_slice(&dynstr);

        // .dynamic at 0x300
        let mut dyn_entries: Vec<(i64, u64)> = Vec::new();
        for off in needed_offs {
            dyn_entries.push((DT_NEEDED, off));
        }
        dyn_entries.push((DT_STRTAB, 0x200));
        dyn_entries.push((DT_STRSZ, dynstr.len() as u64));
        if opts.bind_now {
            dyn_entries.push((DT_BIND_NOW, 0));
            dyn_entries.push((DT_FLAGS, DF_BIND_NOW));
        }
        let mut flags_1 = 0u64;
        if opts.bind_now {
            flags_1 |= DF_1_NOW;
        }
        if opts.df_1_pie {
            flags_1 |= DF_1_PIE;
        }
        dyn_entries.push((DT_FLAGS_1, flags_1));
        dyn_entries.push((DT_NULL, 0));

        for (idx, &(tag, val)) in dyn_entries.iter().enumerate() {
            let base = 0x300 + idx * 16;
            buf[base..base + 8].copy_from_slice(&tag.to_le_bytes());
            buf[base + 8..base + 16].copy_from_slice(&val.to_le_bytes());
        }
        let dyn_sz = (dyn_entries.len() * 16) as u64;

        // .note.gnu.property at 0x400 (32 bytes)
        if opts.include_cet {
            let n = 0x400;
            buf[n..n + 4].copy_from_slice(&4u32.to_le_bytes()); // namesz
            buf[n + 4..n + 8].copy_from_slice(&16u32.to_le_bytes()); // descsz
            buf[n + 8..n + 12].copy_from_slice(&NT_GNU_PROPERTY_TYPE_0.to_le_bytes());
            buf[n + 12..n + 16].copy_from_slice(b"GNU\0");
            buf[n + 16..n + 20].copy_from_slice(&GNU_PROPERTY_X86_FEATURE_1_AND.to_le_bytes());
            buf[n + 20..n + 24].copy_from_slice(&4u32.to_le_bytes());
            buf[n + 24..n + 28].copy_from_slice(
                &(GNU_PROPERTY_X86_FEATURE_1_IBT | GNU_PROPERTY_X86_FEATURE_1_SHSTK).to_le_bytes(),
            );
        }

        if !opts.extra_payload.is_empty() {
            let end = 0x480 + opts.extra_payload.len();
            if end > buf.len() {
                buf.resize(end, 0);
            }
            buf[0x480..end].copy_from_slice(&opts.extra_payload);
        }

        // Program headers
        let mut phdrs: Vec<(u32, u32, u64, u64, u64)> = vec![
            (
                PT_LOAD,
                if opts.rwx_load { 0x7 } else { 0x5 },
                0,
                0,
                0x500,
            ),
            (PT_DYNAMIC, 0x6, 0x300, 0x300, dyn_sz),
            (PT_GNU_STACK, opts.stack_flags, 0, 0, 0),
        ];
        if opts.relro {
            phdrs.push((PT_GNU_RELRO, 0x4, 0x300, 0x300, 0x100));
        }
        if opts.include_cet {
            phdrs.push((PT_NOTE, 0x4, 0x400, 0x400, 32));
        }

        for (idx, &(ptype, pflags, poff, pvaddr, pfilesz)) in phdrs.iter().enumerate() {
            let base = 0x40 + idx * 56;
            buf[base..base + 4].copy_from_slice(&ptype.to_le_bytes());
            buf[base + 4..base + 8].copy_from_slice(&pflags.to_le_bytes());
            buf[base + 8..base + 16].copy_from_slice(&poff.to_le_bytes());
            buf[base + 16..base + 24].copy_from_slice(&pvaddr.to_le_bytes());
            buf[base + 24..base + 32].copy_from_slice(&pvaddr.to_le_bytes());
            buf[base + 32..base + 40].copy_from_slice(&pfilesz.to_le_bytes());
            buf[base + 40..base + 48].copy_from_slice(&pfilesz.to_le_bytes());
            buf[base + 48..base + 56].copy_from_slice(&8u64.to_le_bytes());
        }

        // Optional section header at 0x500
        let mut shnum = 0u16;
        if opts.exec_bss {
            shnum = 1;
            let s = 0x500;
            buf[s + 4..s + 8].copy_from_slice(&SHT_NOBITS.to_le_bytes());
            buf[s + 8..s + 16].copy_from_slice(&(SHF_EXECINSTR | 0x2).to_le_bytes());
        }

        // ELF64 header
        buf[0..4].copy_from_slice(&ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = ELFDATA2LSB;
        buf[6] = 1;
        buf[16..18].copy_from_slice(&opts.e_type.to_le_bytes());
        buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        buf[20..24].copy_from_slice(&1u32.to_le_bytes());
        buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        buf[40..48].copy_from_slice(&(if shnum > 0 { 0x500u64 } else { 0 }).to_le_bytes());
        buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        buf[56..58].copy_from_slice(&(phdrs.len() as u16).to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        buf[60..62].copy_from_slice(&shnum.to_le_bytes());

        buf
    }

    fn build_synthetic_pe32_plus(
        dll_chars: u16,
        section_chars: u32,
        extra_payload: &[u8],
    ) -> Vec<u8> {
        let mut buf = vec![0u8; 0x400 + extra_payload.len()];
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        buf[0x80..0x84].copy_from_slice(b"PE\0\0");
        // COFF: num_sections=1, size_of_opt=112
        buf[0x84 + 2..0x84 + 4].copy_from_slice(&1u16.to_le_bytes());
        buf[0x84 + 16..0x84 + 18].copy_from_slice(&112u16.to_le_bytes());
        // Optional header at 0x84 + 20 = 0x98
        buf[0x98..0x9a].copy_from_slice(&PE32_PLUS_MAGIC.to_le_bytes());
        buf[0x98 + 70..0x98 + 72].copy_from_slice(&dll_chars.to_le_bytes());
        // Section header at 0x98 + 112 = 0x108
        buf[0x108 + 36..0x108 + 40].copy_from_slice(&section_chars.to_le_bytes());
        if !extra_payload.is_empty() {
            buf[0x400..0x400 + extra_payload.len()].copy_from_slice(extra_payload);
        }
        buf
    }

    #[test]
    fn elf64_hardened_binary_passes_and_reports_cet() {
        let bytes = build_synthetic_elf64(&Elf64BuilderOpts::default());
        let report = audit_elf64_bytes(&bytes).unwrap();
        assert!(report.pie);
        assert!(report.full_relro);
        assert!(report.nx_stack);
        assert_eq!(report.rwx_load_segments, 0);
        assert_eq!(report.executable_nobits_sections, 0);
        assert!(report.gnu_property_present);
        assert!(report.cet_ibt);
        assert!(report.cet_shstk);
        assert_eq!(report.dt_needed, vec!["libc.so.6"]);
    }

    #[test]
    fn elf64_rejects_missing_pie_relro_nx_and_rwx() {
        let no_pie = build_synthetic_elf64(&Elf64BuilderOpts {
            df_1_pie: false,
            ..Default::default()
        });
        assert!(audit_elf64_bytes(&no_pie).is_err());

        let no_relro = build_synthetic_elf64(&Elf64BuilderOpts {
            relro: false,
            ..Default::default()
        });
        assert!(audit_elf64_bytes(&no_relro).is_err());

        let no_bind_now = build_synthetic_elf64(&Elf64BuilderOpts {
            bind_now: false,
            ..Default::default()
        });
        assert!(audit_elf64_bytes(&no_bind_now).is_err());

        let rwe_stack = build_synthetic_elf64(&Elf64BuilderOpts {
            stack_flags: 0x7,
            ..Default::default()
        });
        assert!(audit_elf64_bytes(&rwe_stack).is_err());

        let rwx_load = build_synthetic_elf64(&Elf64BuilderOpts {
            rwx_load: true,
            ..Default::default()
        });
        assert!(audit_elf64_bytes(&rwx_load).is_err());
    }

    #[test]
    fn elf64_rejects_forbidden_dt_needed_exec_bss_and_upx() {
        let cuda_linked = build_synthetic_elf64(&Elf64BuilderOpts {
            needed: vec!["libc.so.6", "libcuda.so.1"],
            ..Default::default()
        });
        let err = audit_elf64_bytes(&cuda_linked).unwrap_err().to_string();
        assert!(err.contains("libcuda.so.1"), "unexpected err: {err}");

        let exec_bss = build_synthetic_elf64(&Elf64BuilderOpts {
            exec_bss: true,
            ..Default::default()
        });
        assert!(audit_elf64_bytes(&exec_bss).is_err());

        let upx_payload: Vec<u8> = FORBIDDEN_BINARY_MARKERS[0]
            .encoded
            .iter()
            .map(|b| b ^ MARKER_XOR_KEY)
            .collect();
        let upx = build_synthetic_elf64(&Elf64BuilderOpts {
            extra_payload: upx_payload,
            ..Default::default()
        });
        let err = audit_elf64_bytes(&upx).unwrap_err().to_string();
        assert!(err.contains("UPX-packer"), "unexpected err: {err}");
    }

    #[test]
    fn pe32_plus_positive_and_negative_gates() {
        let good_chars = IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE
            | IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA
            | IMAGE_DLLCHARACTERISTICS_NX_COMPAT
            | IMAGE_DLLCHARACTERISTICS_GUARD_CF;
        let good = build_synthetic_pe32_plus(good_chars, 0x6000_0020, b"");
        let report = audit_pe32_plus_bytes(&good).unwrap();
        assert!(report.dynamic_base && report.high_entropy_va && report.nx_compat && report.guard_cf);
        assert_eq!(report.rwx_sections, 0);

        let no_cfg = build_synthetic_pe32_plus(
            good_chars & !IMAGE_DLLCHARACTERISTICS_GUARD_CF,
            0x6000_0020,
            b"",
        );
        assert!(audit_pe32_plus_bytes(&no_cfg).is_err());

        let rwx = build_synthetic_pe32_plus(
            good_chars,
            IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE,
            b"",
        );
        assert!(audit_pe32_plus_bytes(&rwx).is_err());

        let winring_marker = FORBIDDEN_BINARY_MARKERS
            .iter()
            .find(|m| m.label.contains("WinRing0x64"))
            .expect("WinRing0x64 marker present");
        let winring_payload: Vec<u8> = winring_marker
            .encoded
            .iter()
            .map(|b| b ^ MARKER_XOR_KEY)
            .collect();
        let winring = build_synthetic_pe32_plus(good_chars, 0x6000_0020, &winring_payload);
        assert!(audit_pe32_plus_bytes(&winring).is_err());
    }

    #[test]
    fn binary_privacy_audit_accepts_remapped_and_rejects_host_paths() {
        let clean = b"/src/crates/tominer-daemon/src/main.rs\0/cargo/registry/src/axum.rs\0/rustup/toolchains/lib/core.rs\0/build/work\0";
        audit_binary_privacy_bytes(clean, None).expect("clean remapped paths should pass");

        let home_leak = format!(
            "panic at {}",
            ["", "home", "alice", ".cargo", "registry", "src", "foo.rs:12"].join("/")
        );
        let err = audit_binary_privacy_bytes(home_leak.as_bytes(), None).unwrap_err();
        assert!(matches!(err, HardeningError::PrivacyLeak(_)));

        let win_leak = b"C:\\Users\\alice\\project\\main.rs";
        assert!(matches!(
            audit_binary_privacy_bytes(win_leak, None),
            Err(HardeningError::PrivacyLeak(_))
        ));

        let rustup_leak = b"library path .rustup/toolchains/stable-x86_64/src/lib.rs";
        assert!(matches!(
            audit_binary_privacy_bytes(rustup_leak, None),
            Err(HardeningError::PrivacyLeak(_))
        ));

        let custom_root = Path::new("/tmp/supersecret-parent-dir-xyz/tominer");
        let parent_leak = b"built from /tmp/supersecret-parent-dir-xyz/tominer/src/lib.rs";
        assert!(matches!(
            audit_binary_privacy_bytes(parent_leak, Some(custom_root)),
            Err(HardeningError::PrivacyLeak(_))
        ));
    }

    #[test]
    fn real_compiled_xtask_elf64_passes_hardening_audit() {
        let exe = std::env::current_exe().expect("current_exe");
        let bytes = fs::read(&exe).expect("read current_exe");
        let report = audit_elf64_bytes(&bytes).expect("real xtask ELF64 should pass hardening");
        assert!(report.pie);
        assert!(report.full_relro);
        assert!(report.nx_stack);
        assert_eq!(report.rwx_load_segments, 0);
        assert_eq!(report.executable_nobits_sections, 0);
    }
}
