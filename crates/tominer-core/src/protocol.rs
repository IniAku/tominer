//! Pearl Stratum `v2` / legacy V1 wire types, URI & identity rules, and target math.

use std::fmt;
use std::net::IpAddr;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_big_array::BigArray;
use thiserror::Error;

use crate::types::PciBusId;

/// Allowed Pearl Stratum transport schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolScheme {
    StratumTcp,
    StratumSsl,
    StratumTls,
    StratumSslInsecure,
}

impl PoolScheme {
    /// Canonical lowercase scheme string (without `://`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StratumTcp => "stratum+tcp",
            Self::StratumSsl => "stratum+ssl",
            Self::StratumTls => "stratum+tls",
            Self::StratumSslInsecure => "stratum+ssl-insecure",
        }
    }

    /// Returns `true` if the scheme wraps TCP in TLS (`rustls`).
    pub const fn uses_tls(self) -> bool {
        !matches!(self, Self::StratumTcp)
    }

    /// Returns `true` if TLS certificate verification is enforced.
    pub const fn verify_tls(self) -> bool {
        matches!(self, Self::StratumSsl | Self::StratumTls)
    }
}

impl fmt::Display for PoolScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Errors returned by Pearl protocol, URI, identity, or proof validation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProtocolError {
    #[error("invalid pool URI '{input}': missing '://' scheme separator")]
    MissingScheme { input: String },

    #[error("unsupported pool URI scheme '{scheme}': clean-room tominer supports stratum+tcp://, stratum+ssl://, stratum+tls://, stratum+ssl-insecure://")]
    UnsupportedScheme { scheme: String },

    #[error("invalid pool URI '{input}': {reason}")]
    InvalidUri { input: String, reason: &'static str },

    #[error("invalid pool port in '{input}': expected integer in 1..=65535")]
    InvalidPort { input: String },

    #[error("pool user/wallet must not be empty")]
    EmptyUser,

    #[error("pool worker '{worker}' must not contain ASCII whitespace")]
    InvalidWorkerWhitespace { worker: String },

    #[error("invalid Pearl mining params: {reason}")]
    InvalidMiningParams { reason: String },

    #[error("invalid proof encoding '{input}': expected 'zstd' or 'gzip'")]
    InvalidProofEncoding { input: String },

    #[error("invalid PlainProof raw_tail length {len}: must be 0 or 64 bytes")]
    InvalidTailPatchLen { len: usize },

    #[error("invalid hex for {field}: {detail}")]
    InvalidHex { field: &'static str, detail: String },

    #[error("invalid byte length for {field}: got {actual}, expected {expected}")]
    InvalidLength {
        field: &'static str,
        actual: usize,
        expected: usize,
    },

    #[error("invalid challenge difficulty {difficulty}: must be <= 64")]
    InvalidChallengeDifficulty { difficulty: u64 },

    #[error("invalid compact nbits 0x{nbits:08x}: {reason}")]
    InvalidNbits { nbits: u32, reason: &'static str },

    #[error("invalid difficulty {difficulty}: must be finite and > 0")]
    InvalidDifficulty { difficulty: String },
}

/// Parsed and validated Pearl Stratum pool endpoint URI.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PoolUri {
    pub scheme: PoolScheme,
    pub host: String,
    pub port: u16,
}

impl PoolUri {
    /// Parses a Stratum pool URI (`stratum+tcp://`, `stratum+ssl://`, `stratum+tls://`,
    /// or `stratum+ssl-insecure://`), rejecting proprietary/unsupported schemes upfront.
    pub fn parse(input: &str) -> Result<Self, ProtocolError> {
        let trimmed = input.trim();
        let Some((raw_scheme, authority)) = trimmed.split_once("://") else {
            return Err(ProtocolError::MissingScheme {
                input: input.to_string(),
            });
        };

        let scheme_lc = raw_scheme.to_ascii_lowercase();
        let scheme = match scheme_lc.as_str() {
            "stratum+tcp" => PoolScheme::StratumTcp,
            "stratum+ssl" => PoolScheme::StratumSsl,
            "stratum+tls" => PoolScheme::StratumTls,
            "stratum+ssl-insecure" => PoolScheme::StratumSslInsecure,
            _ => {
                return Err(ProtocolError::UnsupportedScheme {
                    scheme: raw_scheme.to_string(),
                });
            }
        };

        if authority.is_empty() {
            return Err(ProtocolError::InvalidUri {
                input: input.to_string(),
                reason: "empty host:port",
            });
        }
        if authority.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control()) {
            return Err(ProtocolError::InvalidUri {
                input: input.to_string(),
                reason: "authority contains whitespace or control characters",
            });
        }
        if authority.contains('/') || authority.contains('?') || authority.contains('#') {
            return Err(ProtocolError::InvalidUri {
                input: input.to_string(),
                reason: "path, query, or fragment is not permitted in Stratum URI",
            });
        }
        if authority.contains('@') {
            return Err(ProtocolError::InvalidUri {
                input: input.to_string(),
                reason: "embedded credentials are not permitted in Stratum URI",
            });
        }

        let (host, port_str) = if let Some(rest) = authority.strip_prefix('[') {
            let Some((v6_host, after_bracket)) = rest.split_once(']') else {
                return Err(ProtocolError::InvalidUri {
                    input: input.to_string(),
                    reason: "unclosed IPv6 bracket",
                });
            };
            let Some(port_s) = after_bracket.strip_prefix(':') else {
                return Err(ProtocolError::InvalidPort {
                    input: input.to_string(),
                });
            };
            if v6_host.parse::<std::net::Ipv6Addr>().is_err() {
                return Err(ProtocolError::InvalidUri {
                    input: input.to_string(),
                    reason: "invalid IPv6 literal",
                });
            }
            (v6_host.to_ascii_lowercase(), port_s)
        } else {
            let Some((h, port_s)) = authority.rsplit_once(':') else {
                return Err(ProtocolError::InvalidPort {
                    input: input.to_string(),
                });
            };
            if h.contains(':') {
                return Err(ProtocolError::InvalidUri {
                    input: input.to_string(),
                    reason: "IPv6 literals must be enclosed in brackets",
                });
            }
            if !is_valid_host(h) {
                return Err(ProtocolError::InvalidUri {
                    input: input.to_string(),
                    reason: "invalid hostname or IPv4 literal",
                });
            }
            (h.to_ascii_lowercase(), port_s)
        };

        let port: u16 = port_str.parse().map_err(|_| ProtocolError::InvalidPort {
            input: input.to_string(),
        })?;
        if port == 0 {
            return Err(ProtocolError::InvalidPort {
                input: input.to_string(),
            });
        }

        Ok(Self { scheme, host, port })
    }

    /// Formats the canonical display URI (with brackets around IPv6 literals).
    pub fn display_url(&self) -> String {
        if self.host.contains(':') {
            format!("{}://[{}]:{}", self.scheme, self.host, self.port)
        } else {
            format!("{}://{}:{}", self.scheme, self.host, self.port)
        }
    }

    /// Returns `true` if the host is a numeric IPv4 or IPv6 literal.
    pub fn is_ip_literal(&self) -> bool {
        self.host.parse::<IpAddr>().is_ok()
    }

    /// Returns `true` if the host is a non-IP single-label or local-only DNS name
    /// (lacking `.`, or ending in `.local`, `.internal`, `.lan`, `.localhost`, or `localhost`).
    pub fn is_single_label_or_local(&self) -> bool {
        if self.is_ip_literal() {
            return false;
        }
        is_single_label_or_local_host(&self.host)
    }
}

/// Checks whether a hostname string (non-IP) is single-label or local-only.
pub fn is_single_label_or_local_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if h.parse::<IpAddr>().is_ok() {
        return false;
    }
    !h.contains('.')
        || h == "localhost"
        || h.ends_with(".localhost")
        || h.ends_with(".local")
        || h.ends_with(".internal")
        || h.ends_with(".lan")
}

fn is_valid_host(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 {
        return false;
    }
    if host.parse::<std::net::Ipv4Addr>().is_ok() {
        return true;
    }
    if host.starts_with('.') || host.ends_with('.') {
        return false;
    }
    for label in host.split('.') {
        if label.is_empty() || label.len() > 63 {
            return false;
        }
        if label.starts_with('-') || label.ends_with('-') {
            return false;
        }
        if !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return false;
        }
    }
    true
}

impl fmt::Display for PoolUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.display_url())
    }
}

impl FromStr for PoolUri {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl Serialize for PoolUri {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.display_url())
    }
}

impl<'de> Deserialize<'de> for PoolUri {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// Resolved pool login identity preserving verbatim `-u` and `-w` rules (Cases A/B/C).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolIdentity {
    /// Raw verbatim user/wallet string as supplied by the operator (never split).
    pub raw_user: String,
    /// Raw explicit worker string if provided and non-empty.
    pub raw_worker: Option<String>,
    /// Effective wallet string transmitted on the wire (`mining.authorize`).
    pub effective_wallet: String,
    /// Worker string transmitted in `mining.authorize` (`""` if unset).
    pub wire_worker: String,
}

impl PoolIdentity {
    /// Resolves `user` and optional `worker` per Cases A, B, and C:
    /// - Never splits `user`.
    /// - Rejects empty `user` or any ASCII whitespace in `worker`.
    /// - Case A (`user` contains `.` or `/`): `effective_wallet = user`, `wire_worker = worker.unwrap_or("")`.
    /// - Case B (`user` lacks `.` and `/`, non-empty `worker`): `effective_wallet = "{user}.{worker}"`, `wire_worker = worker`.
    /// - Case C (`user` lacks `.` and `/`, empty/unset `worker`): `effective_wallet = user`, `wire_worker = ""`.
    pub fn resolve(user: &str, worker: Option<&str>) -> Result<Self, ProtocolError> {
        if user.is_empty() {
            return Err(ProtocolError::EmptyUser);
        }

        if let Some(w) = worker {
            if w.bytes().any(|b| b.is_ascii_whitespace()) {
                return Err(ProtocolError::InvalidWorkerWhitespace {
                    worker: w.to_string(),
                });
            }
        }

        let explicit_worker = worker.filter(|w| !w.is_empty());
        let has_separator = user.contains('.') || user.contains('/');

        let (effective_wallet, wire_worker) = if has_separator {
            (
                user.to_string(),
                explicit_worker.unwrap_or_default().to_string(),
            )
        } else if let Some(w) = explicit_worker {
            (format!("{user}.{w}"), w.to_string())
        } else {
            (user.to_string(), String::new())
        };

        Ok(Self {
            raw_user: user.to_string(),
            raw_worker: explicit_worker.map(ToString::to_string),
            effective_wallet,
            wire_worker,
        })
    }
}

/// PearlHash / NoisyGEMM matrix geometry pushed by `pearl.set_mining_params`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PearlMiningParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u32,
    pub rows_pattern: u32,
    pub cols_pattern: u32,
}

impl PearlMiningParams {
    /// Canonical default architecture geometry (`16384 x 65536 x 8192`, `rank=128`, `8x16`).
    pub const fn default_arch() -> Self {
        Self {
            m: 16_384,
            n: 65_536,
            k: 8_192,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        }
    }

    /// Validates strict NoisyGEMM geometry invariants:
    /// `m > 0 && m % 128 == 0`, `n > 0 && n % 256 == 0`, `k > 0 && k % 128 == 0 && k <= 65536`,
    /// `rank == 128`, and `(rows_pattern, cols_pattern)` in `{(8, 16), (8, 32), (2, 64)}`.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.m == 0 || self.m % 128 != 0 {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!("m={} must be > 0 and divisible by 128", self.m),
            });
        }
        if self.n == 0 || self.n % 256 != 0 {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!("n={} must be > 0 and divisible by 256", self.n),
            });
        }
        if self.k == 0 || self.k % 128 != 0 || self.k > 65_536 {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!("k={} must be in 1..=65536 and divisible by 128", self.k),
            });
        }
        if self.rank != 128 {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!("rank={} is unsupported (must be 128)", self.rank),
            });
        }
        if !matches!(
            (self.rows_pattern, self.cols_pattern),
            (8, 16) | (8, 32) | (2, 64)
        ) {
            return Err(ProtocolError::InvalidMiningParams {
                reason: format!(
                    "unsupported checker pattern ({}, {}); expected (8,16), (8,32), or (2,64)",
                    self.rows_pattern, self.cols_pattern
                ),
            });
        }
        Ok(())
    }
}

impl Default for PearlMiningParams {
    fn default() -> Self {
        Self::default_arch()
    }
}

/// Negotiated compression codec for `mining.submit` `"plain_proof"` payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProofEncoding {
    #[default]
    Zstd,
    Gzip,
}

impl fmt::Display for ProofEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Zstd => f.write_str("zstd"),
            Self::Gzip => f.write_str("gzip"),
        }
    }
}

impl FromStr for ProofEncoding {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "zstd" => Ok(Self::Zstd),
            "gzip" => Ok(Self::Gzip),
            _ => Err(ProtocolError::InvalidProofEncoding {
                input: s.to_string(),
            }),
        }
    }
}

/// 5-field BLAKE3 Merkle inclusion proof over `1,024 B` operand/commitment leaves.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProof {
    pub leaf_index: u64,
    pub leaf_data: Vec<u8>,
    pub sibling_hashes: Vec<[u8; 32]>,
    pub tree_depth: u8,
    pub root_hash: [u8; 32],
}

/// 2-field paired matrix commitment opening for left operand `A` and sparse right operand `B`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatrixMerkleProof {
    pub a_proof: MerkleProof,
    pub b_proof: MerkleProof,
}

/// 6-field canonical Pearl submission proof serialized via `bincode -> zstd|gzip -> base64`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlainProof {
    pub header_hash: [u8; 32],
    pub nonce: u64,
    pub matrix_proof: MatrixMerkleProof,
    pub checker_coords: Vec<(u32, u32)>,
    pub raw_tail: Vec<u8>,
    pub ticket_digest: [u8; 32],
}

impl PlainProof {
    /// Enforces the strict tail-patch invariant: `raw_tail` must be exactly `0` or `64` bytes.
    pub fn validate_tail_patch(&self) -> Result<(), ProtocolError> {
        let len = self.raw_tail.len();
        if len == 0 || len == 64 {
            Ok(())
        } else {
            Err(ProtocolError::InvalidTailPatchLen { len })
        }
    }
}

/// Active validated Pearl mining job distributed via `watch` or IPC.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveJob {
    pub job_generation: u64,
    pub job_id: String,
    #[serde(with = "BigArray")]
    pub header_76b: [u8; 76],
    pub target_be: [u8; 32],
    pub clean_jobs: bool,
    pub params: PearlMiningParams,
}

impl ActiveJob {
    /// Decodes a strict 76-byte (152 hex chars) Pearl block header.
    pub fn decode_header_hex(hex_str: &str) -> Result<[u8; 76], ProtocolError> {
        let bytes = hex::decode(hex_str.trim()).map_err(|e| ProtocolError::InvalidHex {
            field: "header",
            detail: e.to_string(),
        })?;
        let actual = bytes.len();
        bytes.try_into().map_err(|_| ProtocolError::InvalidLength {
            field: "header",
            actual,
            expected: 76,
        })
    }

    /// Decodes a strict 32-byte (64 hex chars) 256-bit target.
    pub fn decode_target_hex(hex_str: &str) -> Result<[u8; 32], ProtocolError> {
        let bytes = hex::decode(hex_str.trim()).map_err(|e| ProtocolError::InvalidHex {
            field: "target",
            detail: e.to_string(),
        })?;
        let actual = bytes.len();
        bytes.try_into().map_err(|_| ProtocolError::InvalidLength {
            field: "target",
            actual,
            expected: 32,
        })
    }
}

/// CPU `pow_ref`-verified candidate share ready for `mining.submit` encoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedShare {
    pub pci_bus_id: PciBusId,
    pub job_id: String,
    pub job_generation: u64,
    pub plain_proof: PlainProof,
    pub reported_hs: f64,
}

/// Pool anti-bot `pearl.challenge` task dispatched to the GPU BLAKE3 solver.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChallengeTask {
    pub challenge_id: u64,
    pub seed_hex: String,
    pub seed_bytes: Vec<u8>,
    pub difficulty: u64,
}

impl ChallengeTask {
    /// Validates and constructs a [`ChallengeTask`] (`1..=256 B` valid hex seed, `difficulty <= 64`).
    pub fn new(challenge_id: u64, seed_hex: &str, difficulty: u64) -> Result<Self, ProtocolError> {
        if difficulty > 64 {
            return Err(ProtocolError::InvalidChallengeDifficulty { difficulty });
        }
        let normalized = seed_hex.trim().to_ascii_lowercase();
        let seed_bytes = hex::decode(&normalized).map_err(|e| ProtocolError::InvalidHex {
            field: "challenge.seed",
            detail: e.to_string(),
        })?;
        if seed_bytes.is_empty() || seed_bytes.len() > 256 {
            return Err(ProtocolError::InvalidLength {
                field: "challenge.seed",
                actual: seed_bytes.len(),
                expected: 32,
            });
        }
        Ok(Self {
            challenge_id,
            seed_hex: normalized,
            seed_bytes,
            difficulty,
        })
    }
}

/// Completed `pearl.challenge_response` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChallengeSolution {
    pub challenge_id: u64,
    pub seed_hex: String,
    pub nonce: u64,
    pub hash_hex: String,
}

/// Expands a Bitcoin/Pearl compact 32-bit `nbits` value into a 256-bit big-endian target.
pub fn nbits_to_target_be(nbits: u32) -> Result<[u8; 32], ProtocolError> {
    let exponent = (nbits >> 24) as usize;
    let mantissa = nbits & 0x007f_ffff;
    let is_negative = (nbits & 0x0080_0000) != 0;

    if is_negative && mantissa != 0 {
        return Err(ProtocolError::InvalidNbits {
            nbits,
            reason: "negative target mantissa",
        });
    }

    let mut target = [0u8; 32];
    if mantissa == 0 || exponent == 0 {
        return Ok(target);
    }

    if exponent <= 3 {
        let shifted = mantissa >> (8 * (3 - exponent));
        target[29] = ((shifted >> 16) & 0xff) as u8;
        target[30] = ((shifted >> 8) & 0xff) as u8;
        target[31] = (shifted & 0xff) as u8;
        return Ok(target);
    }

    let b0 = ((mantissa >> 16) & 0xff) as u8;
    let b1 = ((mantissa >> 8) & 0xff) as u8;
    let b2 = (mantissa & 0xff) as u8;

    // Position of the 3 mantissa bytes (b0, b1, b2) in a 32-byte big-endian array:
    // byte index = 32 - exponent + {0, 1, 2}.
    let bytes = [b0, b1, b2];
    for (i, &byte) in bytes.iter().enumerate() {
        if byte == 0 {
            continue;
        }
        let pos_from_end = exponent.saturating_sub(i);
        if pos_from_end > 32 {
            return Err(ProtocolError::InvalidNbits {
                nbits,
                reason: "target overflows 256 bits",
            });
        }
        target[32 - pos_from_end] = byte;
    }

    Ok(target)
}

/// Converts a positive finite pool share difficulty to a 256-bit big-endian target.
///
/// Uses canonical Stratum diff-1 target `0x00000000ffff0000...0000` (`0xffff * 2^208`),
/// so `difficulty_to_target_be(1.0) == nbits_to_target_be(0x1d00ffff)`.
pub fn difficulty_to_target_be(diff: f64) -> Result<[u8; 32], ProtocolError> {
    if !diff.is_finite() || diff <= 0.0 {
        return Err(ProtocolError::InvalidDifficulty {
            difficulty: diff.to_string(),
        });
    }

    // diff-1 target = 0xffff * 2^208.
    // Compute scaled = 0xffff_f64 / diff = mantissa * 2^(exp_2), then total bit shift = exp_2 + 208.
    let ratio = (0xffffu64 as f64) / diff;
    if !ratio.is_finite() {
        return Ok([0xff; 32]);
    }
    let bits = ratio.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    let (sig_u64, exp2): (u64, i32) = if raw_exp == 0 {
        if frac == 0 {
            return Ok([0u8; 32]);
        }
        (frac, -1022 - 52)
    } else {
        (frac | (1u64 << 52), raw_exp - 1023 - 52)
    };

    // Value = sig_u64 * 2^(exp2 + 208).
    let total_shift = exp2 + 208;
    // Highest set bit index of sig_u64 is at most 52; check if value >= 2^256.
    let leading_bit = 63 - sig_u64.leading_zeros() as i32;
    if total_shift + leading_bit >= 256 {
        return Ok([0xff; 32]);
    }
    if total_shift + leading_bit < 0 {
        return Ok([0u8; 32]);
    }

    // Place sig_u64 into 4 big-endian u64 limbs (limb 0 = bits 192..255, limb 3 = bits 0..63).
    let mut limbs = [0u64; 4];
    for bit_idx in 0..=leading_bit {
        if (sig_u64 >> bit_idx) & 1 != 0 {
            let dst_bit = total_shift + bit_idx;
            if (0..256).contains(&dst_bit) {
                let limb_from_lsb = (dst_bit / 64) as usize;
                let bit_in_limb = (dst_bit % 64) as u32;
                limbs[3 - limb_from_lsb] |= 1u64 << bit_in_limb;
            }
        }
    }

    let mut out = [0u8; 32];
    for (i, limb) in limbs.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&limb.to_be_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_uri_accepts_valid_and_rejects_proprietary_schemes() {
        let tcp = PoolUri::parse("stratum+tcp://127.0.0.1:3333").unwrap();
        assert_eq!(tcp.scheme, PoolScheme::StratumTcp);
        assert!(!tcp.scheme.uses_tls());
        assert!(tcp.is_ip_literal());
        assert!(!tcp.is_single_label_or_local());
        assert_eq!(tcp.display_url(), "stratum+tcp://127.0.0.1:3333");

        let ssl = PoolUri::parse("stratum+ssl://prl.kryptex.network:8048").unwrap();
        assert!(ssl.scheme.uses_tls());
        assert!(ssl.scheme.verify_tls());
        assert!(!ssl.is_ip_literal());
        assert!(!ssl.is_single_label_or_local());

        let insec = PoolUri::parse("stratum+ssl-insecure://[::1]:4444").unwrap();
        assert!(insec.scheme.uses_tls());
        assert!(!insec.scheme.verify_tls());
        assert!(insec.is_ip_literal());
        assert_eq!(insec.display_url(), "stratum+ssl-insecure://[::1]:4444");

        let local = PoolUri::parse("stratum+tcp://pool.local:3333").unwrap();
        assert!(local.is_single_label_or_local());

        let single = PoolUri::parse("stratum+tcp://myrig:3333").unwrap();
        assert!(single.is_single_label_or_local());

        for bad in [
            "stratum+proprietary://example.com:3333",
            "stratum+sv2://example.com:3333",
            "quic://example.com:3333",
            "http://example.com:3333",
            "example.com:3333",
            "stratum+tcp://example.com:0",
            "stratum+tcp://example.com:99999",
            "stratum+tcp://:3333",
            "stratum+tcp://example.com",
            "stratum+tcp://::1:3333",
        ] {
            assert!(PoolUri::parse(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn pool_identity_cases_a_b_c() {
        // Case A: user contains '.' or '/' -> never append worker.
        let a1 = PoolIdentity::resolve("wallet.rig1", Some("override")).unwrap();
        assert_eq!(a1.effective_wallet, "wallet.rig1");
        assert_eq!(a1.wire_worker, "override");
        assert_eq!(a1.raw_user, "wallet.rig1");
        assert_eq!(a1.raw_worker.as_deref(), Some("override"));

        let a2 = PoolIdentity::resolve("wallet/rig2", None).unwrap();
        assert_eq!(a2.effective_wallet, "wallet/rig2");
        assert_eq!(a2.wire_worker, "");

        // Case B: user lacks '.' and '/', non-empty worker -> wallet.worker.
        let b = PoolIdentity::resolve("prl1qwallet", Some("ada01")).unwrap();
        assert_eq!(b.effective_wallet, "prl1qwallet.ada01");
        assert_eq!(b.wire_worker, "ada01");
        assert_eq!(b.raw_user, "prl1qwallet");

        // Case C: user lacks '.' and '/', unset/empty worker.
        let c = PoolIdentity::resolve("prl1qwallet", Some("")).unwrap();
        assert_eq!(c.effective_wallet, "prl1qwallet");
        assert_eq!(c.wire_worker, "");
        assert_eq!(c.raw_worker, None);

        // Rejects empty user and whitespace in worker.
        assert!(PoolIdentity::resolve("", None).is_err());
        assert!(PoolIdentity::resolve("prl1qwallet", Some("bad worker")).is_err());
        assert!(PoolIdentity::resolve("prl1qwallet", Some("tab\tworker")).is_err());
    }

    #[test]
    fn pearl_mining_params_validation() {
        assert!(PearlMiningParams::default_arch().validate().is_ok());

        let mut bad_m = PearlMiningParams::default_arch();
        bad_m.m = 1;
        assert!(bad_m.validate().is_err());

        let mut bad_n = PearlMiningParams::default_arch();
        bad_n.n = 128;
        assert!(bad_n.validate().is_err());

        let mut bad_k = PearlMiningParams::default_arch();
        bad_k.k = 65_536 + 128;
        assert!(bad_k.validate().is_err());

        let mut bad_rank = PearlMiningParams::default_arch();
        bad_rank.rank = 256;
        assert!(bad_rank.validate().is_err());

        let mut bad_pat = PearlMiningParams::default_arch();
        bad_pat.rows_pattern = 4;
        assert!(bad_pat.validate().is_err());
    }

    #[test]
    fn plain_proof_tail_patch_validation() {
        let mk = |len| PlainProof {
            header_hash: [0u8; 32],
            nonce: 42,
            matrix_proof: MatrixMerkleProof {
                a_proof: MerkleProof {
                    leaf_index: 0,
                    leaf_data: vec![],
                    sibling_hashes: vec![],
                    tree_depth: 0,
                    root_hash: [0u8; 32],
                },
                b_proof: MerkleProof {
                    leaf_index: 0,
                    leaf_data: vec![],
                    sibling_hashes: vec![],
                    tree_depth: 0,
                    root_hash: [0u8; 32],
                },
            },
            checker_coords: vec![(0, 0)],
            raw_tail: vec![0u8; len],
            ticket_digest: [0u8; 32],
        };
        assert!(mk(0).validate_tail_patch().is_ok());
        assert!(mk(64).validate_tail_patch().is_ok());
        assert!(mk(1).validate_tail_patch().is_err());
        assert!(mk(32).validate_tail_patch().is_err());
        assert!(mk(65).validate_tail_patch().is_err());
    }

    #[test]
    fn nbits_and_difficulty_target_parity() {
        let diff1_nbits = nbits_to_target_be(0x1d00ffff).unwrap();
        let diff1_float = difficulty_to_target_be(1.0).unwrap();
        assert_eq!(diff1_nbits, diff1_float);
        assert_eq!(diff1_nbits[4], 0xff);
        assert_eq!(diff1_nbits[5], 0xff);
        assert_eq!(diff1_nbits[3], 0x00);
        assert_eq!(diff1_nbits[6], 0x00);

        let diff2 = difficulty_to_target_be(2.0).unwrap();
        assert_eq!(diff2[4], 0x7f);
        assert_eq!(diff2[5], 0xff);
        assert_eq!(diff2[6], 0x80);

        assert!(difficulty_to_target_be(0.0).is_err());
        assert!(difficulty_to_target_be(-1.0).is_err());
        assert!(difficulty_to_target_be(f64::NAN).is_err());
        assert!(nbits_to_target_be(0x1d80ffff).is_err());
    }
}
