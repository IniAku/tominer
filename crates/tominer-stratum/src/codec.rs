//! Pearl Stratum `v2` & legacy V1 NDJSON framing, tolerant JSON-RPC parsing,
//! and `PlainProof` (`bincode -> zstd|gzip -> base64`) encoding/decoding.

use std::io::{Read, Write};

use base64::engine::general_purpose::STANDARD as B64_STANDARD;
use base64::Engine;
use bincode::Options;
use bytes::BytesMut;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::{json, Value};
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt};
use tominer_core::protocol::{
    nbits_to_target_be, ActiveJob, ChallengeSolution, ChallengeTask, PearlMiningParams, PlainProof,
    PoolIdentity, ProofEncoding, ProtocolError, MAX_SUPPORTED_CERT_VERSION,
};
use tracing::{debug, warn};

/// Hard maximum inbound NDJSON line size (`1 MiB`) to prevent OOM DoS.
pub const MAX_INBOUND_LINE_BYTES: usize = 1_048_576;

/// Hard maximum wire `PlainProof` payload size (`4 MiB`) before base64 encoding.
/// Accommodates uncompressed (`ProofEncoding::Raw`) `K=32768` proofs (`~934 KiB`) as well as
/// compressed (`zstd`/`gzip`) proofs while still bounding memory allocation.
pub const MAX_SUBMIT_BYTES: usize = 4 * 1024 * 1024;

/// Maximum base64-encoded length for a [`MAX_SUBMIT_BYTES`] compressed `PlainProof` payload.
const MAX_SUBMIT_B64_BYTES: usize = MAX_SUBMIT_BYTES.div_ceil(3) * 4 + 4;

/// Hard maximum decompressed `PlainProof` byte size (`4 MiB`) to defeat zstd/gzip decompression
/// bombs and `bincode` OOM allocations.
pub const MAX_DECOMPRESSED_BYTES: usize = MAX_SUBMIT_BYTES;

/// Maximum consecutive unparseable JSON lines before tearing down a Stratum session.
pub const MAX_CONSECUTIVE_JSON_ERRORS: usize = 3;

/// Canonical Stratum `agent` string (`tominer/<semver>`).
pub const DEFAULT_AGENT: &str = concat!("tominer/", env!("CARGO_PKG_VERSION"));

/// Framing, JSON-RPC, and proof serialization errors.
#[derive(Debug, Error)]
pub enum CodecError {
    #[error("pool socket read error: {0}")]
    Io(#[from] std::io::Error),

    #[error("pool socket closed (EOF)")]
    Eof,

    #[error("inbound Stratum line exceeded {MAX_INBOUND_LINE_BYTES} byte limit")]
    FrameTooLarge,

    #[error("pool socket read error: stream did not contain valid UTF-8 (prefix={prefix_hex})")]
    InvalidUtf8 { prefix_hex: String },

    #[error("malformed JSON-RPC line: {0}")]
    JsonParse(String),

    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),

    #[error("PlainProof encode error: {0}")]
    ProofEncode(String),

    #[error("PlainProof decode error: {0}")]
    ProofDecode(String),

    #[error("compressed PlainProof size {actual} exceeds {MAX_SUBMIT_BYTES} byte limit")]
    SubmitTooLarge { actual: usize },
}

/// Incremental bounded UTF-8 NDJSON line reader.
///
/// Enforces [`MAX_INBOUND_LINE_BYTES`] and rejects non-UTF-8 byte streams (such as accidental
/// raw `gzip` `1f8b` or `zstd` `28b52ffd` TCP streams) immediately without waiting for `\n`.
pub struct BoundedLineReader<R> {
    inner: R,
    buf: BytesMut,
    max_line_bytes: usize,
    scanned_newline_pos: usize,
    valid_utf8_up_to: usize,
}

impl<R: AsyncRead + Unpin> BoundedLineReader<R> {
    pub fn new(inner: R) -> Self {
        Self::with_limit(inner, MAX_INBOUND_LINE_BYTES)
    }

    pub fn with_limit(inner: R, max_line_bytes: usize) -> Self {
        Self {
            inner,
            buf: BytesMut::with_capacity(8192),
            max_line_bytes,
            scanned_newline_pos: 0,
            valid_utf8_up_to: 0,
        }
    }

    /// Reads the next `\n`-delimited UTF-8 line (with optional `\r` stripped).
    /// Returns `Ok(None)` on clean EOF with an empty buffer.
    pub async fn read_line(&mut self) -> Result<Option<String>, CodecError> {
        loop {
            let search_start = self.scanned_newline_pos.min(self.buf.len());
            if let Some(rel_pos) = self.buf[search_start..].iter().position(|&b| b == b'\n') {
                let newline_pos = search_start + rel_pos;
                if newline_pos > self.max_line_bytes {
                    return Err(CodecError::FrameTooLarge);
                }
                let mut line_bytes = self.buf.split_to(newline_pos + 1);
                self.scanned_newline_pos = 0;
                self.valid_utf8_up_to = 0;
                line_bytes.truncate(newline_pos);
                if line_bytes.last() == Some(&b'\r') {
                    line_bytes.truncate(line_bytes.len() - 1);
                }
                return decode_utf8_bytes(&line_bytes).map(Some);
            }
            self.scanned_newline_pos = self.buf.len();

            if self.buf.len() > self.max_line_bytes {
                return Err(CodecError::FrameTooLarge);
            }

            // Detect definitively invalid UTF-8 (e.g. raw gzip 1f8b / zstd 28b52ffd) immediately
            // even before a newline arrives, scanning only newly appended bytes (plus at most
            // 3 trailing bytes of an incomplete multi-byte UTF-8 sequence).
            let utf8_start = self.valid_utf8_up_to.min(self.buf.len());
            match std::str::from_utf8(&self.buf[utf8_start..]) {
                Ok(_) => {
                    self.valid_utf8_up_to = self.buf.len();
                }
                Err(err) => {
                    if err.error_len().is_some() {
                        let prefix_hex = hex_prefix_8(&self.buf);
                        debug!(prefix_hex, "inbound Stratum stream contained non-UTF-8 bytes");
                        return Err(CodecError::InvalidUtf8 { prefix_hex });
                    }
                    self.valid_utf8_up_to = utf8_start + err.valid_up_to();
                }
            }

            let n = self.inner.read_buf(&mut self.buf).await?;
            if n == 0 {
                if self.buf.is_empty() {
                    return Ok(None);
                }
                if self.buf.len() > self.max_line_bytes {
                    return Err(CodecError::FrameTooLarge);
                }
                let remaining = self.buf.split();
                self.scanned_newline_pos = 0;
                self.valid_utf8_up_to = 0;
                let mut slice = remaining.as_ref();
                if slice.last() == Some(&b'\r') {
                    slice = &slice[..slice.len() - 1];
                }
                if slice.len() > self.max_line_bytes {
                    return Err(CodecError::FrameTooLarge);
                }
                return decode_utf8_bytes(slice).map(Some);
            }
        }
    }

    /// Consumes the reader and returns the underlying stream and any unread buffered bytes.
    pub fn into_inner(self) -> (R, BytesMut) {
        (self.inner, self.buf)
    }

    /// Discards any buffered bytes.
    pub fn clear_buffer(&mut self) {
        self.buf.clear();
        self.scanned_newline_pos = 0;
        self.valid_utf8_up_to = 0;
    }
}

fn hex_prefix_8(bytes: &[u8]) -> String {
    let prefix = &bytes[..bytes.len().min(8)];
    hex::encode(prefix)
}

fn decode_utf8_bytes(bytes: &[u8]) -> Result<String, CodecError> {
    match std::str::from_utf8(bytes) {
        Ok(s) => Ok(s.to_string()),
        Err(_) => {
            let prefix_hex = hex_prefix_8(bytes);
            debug!(prefix_hex, "inbound Stratum line failed UTF-8 validation");
            Err(CodecError::InvalidUtf8 { prefix_hex })
        }
    }
}

/// Parsed inbound JSON-RPC message.
#[derive(Debug, Clone)]
pub enum RpcMessage {
    Response {
        id: u64,
        result: Option<Value>,
        error: Option<Value>,
        raw: Value,
    },
    Notification {
        id: Option<Value>,
        method: String,
        params: Value,
    },
}

/// Parses a single JSON-RPC NDJSON line into an [`RpcMessage`].
pub fn parse_rpc_line(line: &str) -> Result<RpcMessage, CodecError> {
    let val: Value =
        serde_json::from_str(line).map_err(|e| CodecError::JsonParse(e.to_string()))?;
    let Some(obj) = val.as_object() else {
        return Err(CodecError::JsonParse(
            "JSON-RPC frame must be a JSON object".to_string(),
        ));
    };

    if let Some(method) = obj.get("method").and_then(Value::as_str) {
        let id = obj.get("id").cloned();
        let params = obj.get("params").cloned().unwrap_or(Value::Null);
        return Ok(RpcMessage::Notification {
            id,
            method: method.to_string(),
            params,
        });
    }

    if let Some(id) = obj.get("id").and_then(Value::as_u64) {
        let result = obj.get("result").cloned();
        let error = obj.get("error").cloned();
        return Ok(RpcMessage::Response {
            id,
            result,
            error,
            raw: val,
        });
    }

    Err(CodecError::JsonParse(
        "JSON-RPC frame has neither 'method' nor numeric 'id'".to_string(),
    ))
}

/// Outcome of inspecting a `mining.authorize` JSON-RPC response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthorizeOutcome {
    /// Authorized in Pearl Stratum v2 with negotiated proof compression codec.
    V2 { encoding: ProofEncoding },
    /// Authorized (boolean `true`, e.g. Legacy V1 response).
    Accepted,
    /// Rejected by pool.
    Rejected { reason: String },
}

/// Evaluates a V2 `mining.authorize` response.
pub fn parse_authorize_v2_response(
    result: Option<&Value>,
    error: Option<&Value>,
    raw: &Value,
) -> AuthorizeOutcome {
    if let Some(err) = error.filter(|v| !v.is_null()) {
        return AuthorizeOutcome::Rejected {
            reason: err.to_string(),
        };
    }

    match result {
        Some(Value::Bool(true)) => {
            // Check optional top-level "encoding" extension field; default to uncompressed raw bincode.
            if let Some(enc_str) = raw.get("encoding").and_then(Value::as_str) {
                match enc_str.parse::<ProofEncoding>() {
                    Ok(encoding) => AuthorizeOutcome::V2 { encoding },
                    Err(e) => AuthorizeOutcome::Rejected {
                        reason: e.to_string(),
                    },
                }
            } else {
                AuthorizeOutcome::V2 {
                    encoding: ProofEncoding::Raw,
                }
            }
        }
        Some(Value::Object(map)) => {
            let authorized = map
                .get("authorized")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if !authorized {
                return AuthorizeOutcome::Rejected {
                    reason: "authorized=false".to_string(),
                };
            }
            let enc_opt = map
                .get("encoding")
                .and_then(Value::as_str)
                .or_else(|| raw.get("encoding").and_then(Value::as_str));
            let encoding = match enc_opt {
                Some(enc_str) => match enc_str.parse::<ProofEncoding>() {
                    Ok(e) => e,
                    Err(e) => {
                        return AuthorizeOutcome::Rejected {
                            reason: e.to_string(),
                        };
                    }
                },
                None => ProofEncoding::Raw,
            };
            AuthorizeOutcome::V2 { encoding }
        }
        Some(Value::Bool(false)) => AuthorizeOutcome::Rejected {
            reason: "result=false".to_string(),
        },
        _ => AuthorizeOutcome::Rejected {
            reason: "unexpected authorize result".to_string(),
        },
    }
}

/// Evaluates a legacy V1 array `mining.authorize` response.
pub fn parse_authorize_v1_response(
    result: Option<&Value>,
    error: Option<&Value>,
) -> AuthorizeOutcome {
    if let Some(err) = error.filter(|v| !v.is_null()) {
        return AuthorizeOutcome::Rejected {
            reason: err.to_string(),
        };
    }
    match result {
        Some(Value::Bool(true)) => AuthorizeOutcome::Accepted,
        Some(Value::Object(map)) if map.get("authorized").and_then(Value::as_bool) == Some(true) => {
            AuthorizeOutcome::Accepted
        }
        Some(Value::Bool(false)) => AuthorizeOutcome::Rejected {
            reason: "result=false".to_string(),
        },
        _ => AuthorizeOutcome::Rejected {
            reason: "unexpected V1 authorize result".to_string(),
        },
    }
}

/// Parsed `mining.notify` payload (normalized from V2 object or V1 9-element array).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedNotify {
    pub job_id: String,
    pub header_76b: [u8; 76],
    pub target_be: [u8; 32],
    /// `true` only when an explicit share `target` hex field was supplied in the notify
    /// (as opposed to a target expanded from V1/compact `nbits`).
    pub explicit_target: bool,
    pub clean_jobs: bool,
    pub cert_version: u32,
    pub height: Option<u64>,
    pub diff: Option<f64>,
}

/// Parses `mining.notify` permissively across V2 object and V1 9-element array formats while
/// enforcing strict 76-byte hex header and `target`/`nbits` invariants.
pub fn parse_notify(params: &Value) -> Result<ParsedNotify, String> {
    match params {
        Value::Object(map) => {
            let job_id = map
                .get("job_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "missing job_id".to_string())?
                .to_string();

            let header_hex = map
                .get("header")
                .and_then(Value::as_str)
                .or_else(|| map.get("coinbase1").and_then(Value::as_str))
                .ok_or_else(|| "missing header in notify".to_string())?;

            let header_76b = decode_strict_header(header_hex)?;
            let (target_be, explicit_target) =
                if let Some(t_hex) = map.get("target").and_then(Value::as_str) {
                    let target = ActiveJob::decode_target_hex(t_hex)
                        .map_err(|e| format!("target is not valid hex: {e}"))?;
                    (target, true)
                } else if let Some(nbits_val) = map.get("nbits") {
                    (parse_nbits_value(nbits_val)?, false)
                } else {
                    return Err("missing target/nbits in notify".to_string());
                };

            let clean_jobs = map
                .get("clean_jobs")
                .and_then(Value::as_bool)
                .unwrap_or(true);

            let cert_version = match map.get("cert_version") {
                None | Some(Value::Null) => 3,
                Some(v) => {
                    let raw = v
                        .as_u64()
                        .ok_or_else(|| "invalid cert_version in notify".to_string())?;
                    u32::try_from(raw)
                        .map_err(|_| format!("cert_version {raw} overflows u32"))?
                }
            };
            validate_cert_version(cert_version)?;
            let height = map.get("height").and_then(Value::as_u64);
            let diff = map
                .get("diff")
                .or_else(|| map.get("difficulty"))
                .and_then(Value::as_f64)
                .filter(|d| d.is_finite() && *d > 0.0);

            Ok(ParsedNotify {
                job_id,
                header_76b,
                target_be,
                explicit_target,
                clean_jobs,
                cert_version,
                height,
                diff,
            })
        }
        Value::Array(arr) => {
            if arr.len() >= 9 {
                let job_id = arr[0]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "missing job_id".to_string())?
                    .to_string();

                let header_hex = arr[2]
                    .as_str()
                    .ok_or_else(|| "missing coinbase1/header in V1 notify".to_string())?;
                let header_76b = decode_strict_header(header_hex)?;

                let (target_be, explicit_target) = parse_v1_target_or_nbits(&arr[6])?;
                let clean_jobs = arr[8].as_bool().unwrap_or(false);

                Ok(ParsedNotify {
                    job_id,
                    header_76b,
                    target_be,
                    explicit_target,
                    clean_jobs,
                    cert_version: 3,
                    height: None,
                    diff: None,
                })
            } else if arr.len() >= 3 {
                // Compact Pearl Stratum array (`[job_id, header_hex, target_hex, clean_jobs?, cert_version?]`).
                let job_id = arr[0]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "missing job_id".to_string())?
                    .to_string();

                let header_hex = arr[1]
                    .as_str()
                    .ok_or_else(|| "missing header in compact Pearl notify".to_string())?;
                let header_76b = decode_strict_header(header_hex)?;

                let (target_be, explicit_target) = parse_v1_target_or_nbits(&arr[2])?;
                let clean_jobs = arr.get(3).and_then(Value::as_bool).unwrap_or(true);
                let cert_version = match arr.get(4) {
                    None | Some(Value::Null) => 3,
                    Some(v) => {
                        let raw = v.as_u64().ok_or_else(|| {
                            "invalid cert_version in compact notify".to_string()
                        })?;
                        u32::try_from(raw)
                            .map_err(|_| format!("cert_version {raw} overflows u32"))?
                    }
                };
                validate_cert_version(cert_version)?;

                Ok(ParsedNotify {
                    job_id,
                    header_76b,
                    target_be,
                    explicit_target,
                    clean_jobs,
                    cert_version,
                    height: None,
                    diff: None,
                })
            } else {
                Err(format!(
                    "notify array has {} elements (need >= 3 for compact Pearl or >= 9 for V1)",
                    arr.len()
                ))
            }
        }
        _ => Err("notify params must be a JSON object or array".to_string()),
    }
}

fn validate_cert_version(cert_version: u32) -> Result<(), String> {
    if cert_version > MAX_SUPPORTED_CERT_VERSION {
        warn!(
            cert_version,
            max_supported = MAX_SUPPORTED_CERT_VERSION,
            "ignoring unsupported PearlHash cert_version {cert_version} > {MAX_SUPPORTED_CERT_VERSION}"
        );
        return Err(format!(
            "unsupported PearlHash cert_version {cert_version} > {MAX_SUPPORTED_CERT_VERSION}"
        ));
    }
    Ok(())
}

fn decode_strict_header(header_hex: &str) -> Result<[u8; 76], String> {
    let bytes = hex::decode(header_hex.trim())
        .map_err(|_| "header is not valid hex".to_string())?;
    let actual = bytes.len();
    bytes.try_into().map_err(|_| {
        format!("notify: header decoded to {actual} bytes (need 76)")
    })
}

fn parse_nbits_value(val: &Value) -> Result<[u8; 32], String> {
    if let Some(s) = val.as_str() {
        let trimmed = s.trim().trim_start_matches("0x").trim_start_matches("0X");
        let nbits = u32::from_str_radix(trimmed, 16)
            .map_err(|_| format!("nbits '{s}' is not valid 32-bit hex"))?;
        nbits_to_target_be(nbits).map_err(|e| e.to_string())
    } else if let Some(n) = val.as_u64() {
        let nbits = u32::try_from(n).map_err(|_| format!("nbits {n} overflows u32"))?;
        nbits_to_target_be(nbits).map_err(|e| e.to_string())
    } else {
        Err("nbits must be hex string or u32".to_string())
    }
}

fn parse_v1_target_or_nbits(val: &Value) -> Result<([u8; 32], bool), String> {
    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if trimmed.len() == 64 {
            let target = ActiveJob::decode_target_hex(trimmed)
                .map_err(|e| format!("target is not valid hex: {e}"))?;
            return Ok((target, true));
        }
    }
    parse_nbits_value(val).map(|target| (target, false))
}

/// Parses `mining.set_difficulty` in V1 array `[diff]` or V2 object `{"difficulty": diff}` form.
pub fn parse_set_difficulty(params: &Value) -> Result<f64, String> {
    let raw = match params {
        Value::Array(arr) => arr.first().and_then(Value::as_f64),
        Value::Object(map) => map.get("difficulty").and_then(Value::as_f64),
        Value::Number(n) => n.as_f64(),
        _ => None,
    };

    let diff = raw.ok_or_else(|| "missing numeric difficulty".to_string())?;
    if !diff.is_finite() || diff <= 0.0 {
        return Err(format!("invalid difficulty {diff}: must be finite and > 0"));
    }
    Ok(diff)
}

/// Parses `pearl.set_mining_params` (accepting `rows_pattern`/`cols_pattern` and `h`/`w` aliases),
/// inheriting omitted fields from `current` and validating via [`PearlMiningParams::validate`].
pub fn parse_mining_params(
    params: &Value,
    current: PearlMiningParams,
) -> Result<PearlMiningParams, ProtocolError> {
    let map = params
        .as_object()
        .ok_or_else(|| ProtocolError::InvalidMiningParams {
            reason: "pearl.set_mining_params params must be a JSON object".to_string(),
        })?;

    let read_u32 = |keys: &[&str], default: u32| -> Result<u32, ProtocolError> {
        for &k in keys {
            if let Some(v) = map.get(k) {
                let raw = v.as_u64().ok_or_else(|| ProtocolError::InvalidMiningParams {
                    reason: format!("field '{k}' must be a non-negative integer"),
                })?;
                return u32::try_from(raw).map_err(|_| ProtocolError::InvalidMiningParams {
                    reason: format!("field '{k}'={raw} overflows u32"),
                });
            }
        }
        Ok(default)
    };

    let next = PearlMiningParams {
        m: read_u32(&["m"], current.m)?,
        n: read_u32(&["n"], current.n)?,
        k: read_u32(&["k"], current.k)?,
        rank: read_u32(&["rank"], current.rank)?,
        rows_pattern: read_u32(&["rows_pattern", "h"], current.rows_pattern)?,
        cols_pattern: read_u32(&["cols_pattern", "w"], current.cols_pattern)?,
    };

    next.validate()?;
    Ok(next)
}

/// Parses `pearl.challenge` (`{"seed": "<hex>", "difficulty": <u64>}`).
///
/// Missing/invalid seed or out-of-range difficulty returns an error that triggers clean reconnect.
pub fn parse_challenge(challenge_id: u64, params: &Value) -> Result<ChallengeTask, String> {
    let map = params
        .as_object()
        .ok_or_else(|| "missing challenge seed (params not an object)".to_string())?;

    let seed = map
        .get("seed")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "missing challenge seed".to_string())?;

    let difficulty = map
        .get("difficulty")
        .and_then(Value::as_u64)
        .ok_or_else(|| "missing or invalid challenge difficulty".to_string())?;

    ChallengeTask::new(challenge_id, seed, difficulty).map_err(|e| e.to_string())
}

/// Encodes a [`PlainProof`] through the canonical Pearl pipeline:
/// `bincode::serialize` (1.3) -> `zstd(level=3)` or `gzip` -> `MAX_SUBMIT_BYTES` guard -> `base64`.
pub fn encode_plain_proof(
    proof: &PlainProof,
    encoding: ProofEncoding,
) -> Result<String, CodecError> {
    proof.validate_structure()?;

    let raw = bincode::serialize(proof).map_err(|e| CodecError::ProofEncode(e.to_string()))?;
    let compressed = match encoding {
        ProofEncoding::Raw => raw,
        ProofEncoding::Zstd => {
            zstd::encode_all(raw.as_slice(), 3).map_err(|e| CodecError::ProofEncode(e.to_string()))?
        }
        ProofEncoding::Gzip => {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&raw)
                .map_err(|e| CodecError::ProofEncode(e.to_string()))?;
            enc.finish()
                .map_err(|e| CodecError::ProofEncode(e.to_string()))?
        }
    };

    if compressed.len() > MAX_SUBMIT_BYTES {
        return Err(CodecError::SubmitTooLarge {
            actual: compressed.len(),
        });
    }

    Ok(B64_STANDARD.encode(compressed))
}

fn decompress_bounded<R: Read>(mut reader: R, codec_name: &str) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::new();
    let limit = (MAX_DECOMPRESSED_BYTES as u64).saturating_add(1);
    reader
        .by_ref()
        .take(limit)
        .read_to_end(&mut out)
        .map_err(|e| CodecError::ProofDecode(format!("{codec_name} decode failed: {e}")))?;
    if out.len() > MAX_DECOMPRESSED_BYTES {
        return Err(CodecError::ProofDecode(format!(
            "{codec_name} decompressed payload exceeded {MAX_DECOMPRESSED_BYTES} byte limit"
        )));
    }
    Ok(out)
}

/// Decodes a base64-encoded compressed `PlainProof` (inverse of [`encode_plain_proof`]).
pub fn decode_plain_proof(
    encoded_b64: &str,
    encoding: ProofEncoding,
) -> Result<PlainProof, CodecError> {
    let trimmed = encoded_b64.trim();
    if trimmed.len() > MAX_SUBMIT_B64_BYTES {
        return Err(CodecError::SubmitTooLarge {
            actual: (trimmed.len() / 4).saturating_mul(3),
        });
    }

    let compressed = B64_STANDARD
        .decode(trimmed)
        .map_err(|e| CodecError::ProofDecode(format!("base64 decode failed: {e}")))?;

    if compressed.len() > MAX_SUBMIT_BYTES {
        return Err(CodecError::SubmitTooLarge {
            actual: compressed.len(),
        });
    }

    let raw = match encoding {
        ProofEncoding::Raw => compressed,
        ProofEncoding::Zstd => {
            let dec = zstd::stream::read::Decoder::new(compressed.as_slice())
                .map_err(|e| CodecError::ProofDecode(format!("zstd decode failed: {e}")))?;
            decompress_bounded(dec, "zstd")?
        }
        ProofEncoding::Gzip => {
            let dec = GzDecoder::new(compressed.as_slice());
            decompress_bounded(dec, "gzip")?
        }
    };

    let proof: PlainProof = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .allow_trailing_bytes()
        .with_limit(MAX_DECOMPRESSED_BYTES as u64)
        .deserialize(&raw)
        .map_err(|e| CodecError::ProofDecode(format!("bincode deserialize failed: {e}")))?;
    proof.validate_structure()?;
    Ok(proof)
}

/// Encodes default Pearl Stratum `v2` named-object `mining.authorize`.
pub fn encode_authorize_v2(
    id: u64,
    identity: &PoolIdentity,
    password: &str,
    agent: &str,
) -> String {
    let frame = json!({
        "id": id,
        "method": "mining.authorize",
        "params": {
            "wallet": identity.effective_wallet,
            "worker": identity.wire_worker,
            "agent": agent,
            "pass": password,
            "password": password,
            "type": "v2",
            "encoding": ["zstd", "gzip"],
        }
    });
    format!("{frame}\n")
}

/// Encodes legacy Stratum V1 array `mining.authorize`.
pub fn encode_authorize_v1(id: u64, identity: &PoolIdentity, password: &str) -> String {
    let frame = json!({
        "id": id,
        "method": "mining.authorize",
        "params": [identity.effective_wallet, password]
    });
    format!("{frame}\n")
}

/// Encodes optional legacy `mining.subscribe`.
pub fn encode_subscribe(id: u64, agent: &str) -> String {
    let frame = json!({
        "id": id,
        "method": "mining.subscribe",
        "params": [agent]
    });
    format!("{frame}\n")
}

/// Encodes Pearl Stratum `v2` object `mining.submit`.
pub fn encode_submit_v2(id: u64, job_id: &str, encoded_proof: &str, hs: f64) -> String {
    let frame = json!({
        "id": id,
        "method": "mining.submit",
        "params": {
            "job_id": job_id,
            "plain_proof": encoded_proof,
            "hs": hs,
        }
    });
    format!("{frame}\n")
}

/// Encodes legacy Stratum V1 3-element array `mining.submit`.
pub fn encode_submit_v1(
    id: u64,
    effective_wallet: &str,
    job_id: &str,
    encoded_proof: &str,
) -> String {
    let frame = json!({
        "id": id,
        "method": "mining.submit",
        "params": [effective_wallet, job_id, encoded_proof]
    });
    format!("{frame}\n")
}

/// Encodes `pearl.challenge_response`.
pub fn encode_challenge_response(id: u64, sol: &ChallengeSolution) -> String {
    let frame = json!({
        "id": id,
        "method": "pearl.challenge_response",
        "params": {
            "seed": sol.seed_hex,
            "nonce": sol.nonce,
            "hash": sol.hash_hex,
        }
    });
    format!("{frame}\n")
}

/// Encodes `mining.ping` keepalive probe.
pub fn encode_ping(id: u64) -> String {
    let frame = json!({
        "id": id,
        "method": "mining.ping",
        "params": []
    });
    format!("{frame}\n")
}

/// Encodes opt-in `mining.stats` push.
pub fn encode_stats(id: u64, stats: &Value) -> String {
    let frame = json!({
        "id": id,
        "method": "mining.stats",
        "params": stats
    });
    format!("{frame}\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tominer_core::protocol::{MatrixMerkleProof, MerkleProof};

    fn sample_proof(k: usize, noise_rank: usize) -> PlainProof {
        let mp = MerkleProof {
            leaf_data: vec![[0xAB; 1024]],
            leaf_indices: vec![0],
            total_leaves: 4,
            root: [0x33; 32],
            siblings: vec![[0x11; 32], [0x22; 32]],
        };
        PlainProof {
            m: 4097,
            n: 32768,
            k,
            noise_rank,
            a: MatrixMerkleProof {
                proof: mp.clone(),
                row_indices: vec![0],
            },
            bt: MatrixMerkleProof {
                proof: mp,
                row_indices: vec![0],
            },
            moe: None,
        }
    }

    #[test]
    fn plain_proof_raw_zstd_and_gzip_roundtrip() {
        for enc in [ProofEncoding::Raw, ProofEncoding::Zstd, ProofEncoding::Gzip] {
            let proof = sample_proof(4096, 128);
            let b64 = encode_plain_proof(&proof, enc).unwrap();
            let decoded = decode_plain_proof(&b64, enc).unwrap();
            assert_eq!(decoded, proof);
        }

        // Structurally invalid PlainProof (e.g. k < 1024 or noise_rank < 128) must be rejected.
        let bad_k = sample_proof(512, 128);
        assert!(encode_plain_proof(&bad_k, ProofEncoding::Zstd).is_err());
        let bad_rank = sample_proof(4096, 64);
        assert!(encode_plain_proof(&bad_rank, ProofEncoding::Zstd).is_err());
    }

    #[test]
    fn parse_notify_v2_and_v1_and_guards() {
        let hdr = "aa".repeat(76);
        let tgt = "00".repeat(4) + &"ff".repeat(28);

        let v2 = json!({
            "job_id": "j1",
            "header": hdr,
            "target": tgt,
            "clean_jobs": true,
            "cert_version": 3,
            "height": 123456,
            "diff": 2097152.0
        });
        let p2 = parse_notify(&v2).unwrap();
        assert_eq!(p2.job_id, "j1");
        assert_eq!(p2.header_76b, [0xaa; 76]);
        assert!(p2.explicit_target);
        assert!(p2.clean_jobs);
        assert_eq!(p2.cert_version, 3);
        assert_eq!(p2.height, Some(123456));
        assert_eq!(p2.diff, Some(2097152.0));

        let v2_nbits = json!({
            "job_id": "j1_nbits",
            "header": hdr,
            "nbits": "1d00ffff"
        });
        let p2_nb = parse_notify(&v2_nbits).unwrap();
        assert!(!p2_nb.explicit_target);
        assert_eq!(p2_nb.diff, None);

        let v1 = json!(["j2", "prev", hdr, "cb2", [], "ver", "1d00ffff", "ntime", false]);
        let p1 = parse_notify(&v1).unwrap();
        assert_eq!(p1.job_id, "j2");
        assert!(!p1.explicit_target);
        assert!(!p1.clean_jobs);
        assert_eq!(p1.cert_version, 3);
        assert_eq!(p1.height, None);
        assert_eq!(p1.diff, None);

        // Malformed frames must return Err (never panic).
        assert!(parse_notify(&json!({"header": hdr, "target": tgt})).is_err());
        assert!(parse_notify(&json!({"job_id": "j", "header": "zzzz", "target": tgt})).is_err());
        assert!(parse_notify(&json!({"job_id": "j", "header": "aa".repeat(4), "target": tgt})).is_err());
        assert!(parse_notify(&json!({"job_id": "j", "header": "aa".repeat(80), "target": tgt})).is_err());
        assert!(parse_notify(&json!({"job_id": "j", "header": hdr})).is_err());

        // Compact 3..5-element Pearl Stratum arrays (`[job_id, header_hex, target_hex, clean_jobs?, cert_version?]`).
        let c3 = parse_notify(&json!(["jc3", hdr, tgt])).unwrap();
        assert_eq!(c3.job_id, "jc3");
        assert!(c3.explicit_target);
        assert!(c3.clean_jobs);
        assert_eq!(c3.cert_version, 3);

        let c5 = parse_notify(&json!(["jc5", hdr, "1d00ffff", false, 2])).unwrap();
        assert_eq!(c5.job_id, "jc5");
        assert!(!c5.explicit_target);
        assert!(!c5.clean_jobs);
        assert_eq!(c5.cert_version, 2);

        // cert_version > 3 must be rejected explicitly (both object and compact array).
        assert!(parse_notify(&json!({"job_id": "j4", "header": hdr, "target": tgt, "cert_version": 4})).is_err());
        assert!(parse_notify(&json!(["j4", hdr, tgt, true, 4])).is_err());
        // < 3 array elements rejected.
        assert!(parse_notify(&json!(["j2", hdr])).is_err());
    }

    #[test]
    fn parse_mining_params_aliases_and_validation() {
        let base = PearlMiningParams::default_arch();
        let valid = parse_mining_params(
            &json!({"m": 5120, "n": 261120, "k": 32768, "rank": 128, "h": 8, "w": 16}),
            base,
        )
        .unwrap();
        assert_eq!(valid.m, 5120);
        assert_eq!(valid.n, 261_120);
        assert_eq!(valid.k, 32_768);
        assert_eq!(valid.rows_pattern, 8);
        assert_eq!(valid.cols_pattern, 16);

        assert!(parse_mining_params(&json!({"m": 1}), base).is_err());
        assert!(parse_mining_params(&json!({"n": 100}), base).is_err());
        assert!(parse_mining_params(&json!({"k": 64}), base).is_err());
        assert!(parse_mining_params(&json!({"rank": 64}), base).is_err());
    }

    #[tokio::test]
    async fn bounded_line_reader_rejects_raw_gzip_and_oversized_lines() {
        // Raw gzip stream (1f 8b 08 00 ...) without newline -> immediate InvalidUtf8.
        let gzip_bytes: &[u8] = &[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff];
        let mut reader = BoundedLineReader::new(gzip_bytes);
        let err = reader.read_line().await.unwrap_err();
        assert!(err.to_string().contains("stream did not contain valid UTF-8"));

        // Oversized line -> FrameTooLarge.
        let long_line = vec![b'a'; 128];
        let mut small_reader = BoundedLineReader::with_limit(long_line.as_slice(), 64);
        assert!(matches!(
            small_reader.read_line().await,
            Err(CodecError::FrameTooLarge)
        ));

        // Oversized line at EOF (no trailing newline) even if already buffered -> FrameTooLarge.
        let mut eof_reader = BoundedLineReader::with_limit(&[][..], 16);
        eof_reader.buf.extend_from_slice(&[b'x'; 20]);
        assert!(matches!(
            eof_reader.read_line().await,
            Err(CodecError::FrameTooLarge)
        ));
    }

    #[test]
    fn decode_plain_proof_rejects_zstd_and_gzip_decompression_bombs() {
        let bomb_raw = vec![0u8; MAX_DECOMPRESSED_BYTES + 65_536];

        let zstd_bomb = zstd::encode_all(bomb_raw.as_slice(), 3).unwrap();
        assert!(zstd_bomb.len() < MAX_SUBMIT_BYTES);
        let zstd_b64 = B64_STANDARD.encode(&zstd_bomb);
        let err = decode_plain_proof(&zstd_b64, ProofEncoding::Zstd).unwrap_err();
        assert!(matches!(err, CodecError::ProofDecode(ref m) if m.contains("exceeded")));

        let mut gz_enc = GzEncoder::new(Vec::new(), Compression::best());
        gz_enc.write_all(&bomb_raw).unwrap();
        let gz_bomb = gz_enc.finish().unwrap();
        assert!(gz_bomb.len() < MAX_SUBMIT_BYTES);
        let gz_b64 = B64_STANDARD.encode(&gz_bomb);
        let err = decode_plain_proof(&gz_b64, ProofEncoding::Gzip).unwrap_err();
        assert!(matches!(err, CodecError::ProofDecode(ref m) if m.contains("exceeded")));
    }

    #[test]
    fn decode_plain_proof_rejects_oversized_base64_before_decode() {
        // Contains invalid base64 characters ('!') so if base64 decoding were attempted first,
        // it would return `CodecError::ProofDecode` instead of `CodecError::SubmitTooLarge`.
        let oversized = "!".repeat(MAX_SUBMIT_B64_BYTES + 1);
        let err = decode_plain_proof(&oversized, ProofEncoding::Raw).unwrap_err();
        assert!(matches!(err, CodecError::SubmitTooLarge { .. }));
    }

    struct TrickleReader {
        data: Vec<u8>,
        pos: usize,
        chunk_size: usize,
    }

    impl AsyncRead for TrickleReader {
        fn poll_read(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            buf: &mut tokio::io::ReadBuf<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            if self.pos >= self.data.len() {
                return std::task::Poll::Ready(Ok(()));
            }
            let end = (self.pos + self.chunk_size).min(self.data.len());
            let take = (end - self.pos).min(buf.remaining());
            buf.put_slice(&self.data[self.pos..self.pos + take]);
            self.pos += take;
            std::task::Poll::Ready(Ok(()))
        }
    }

    #[tokio::test]
    async fn bounded_line_reader_incremental_trickled_utf8_and_multiline() {
        // Trickle 1 byte at a time across multi-byte UTF-8 characters (4-byte emoji + CRLF + LF).
        let payload = format!("hello-🦀-{}\r\nsecond-€-line\n", "a".repeat(16_384));
        let trickle = TrickleReader {
            data: payload.as_bytes().to_vec(),
            pos: 0,
            chunk_size: 1,
        };
        let mut reader = BoundedLineReader::new(trickle);
        let l1 = reader.read_line().await.unwrap().unwrap();
        assert_eq!(l1, format!("hello-🦀-{}", "a".repeat(16_384)));
        let l2 = reader.read_line().await.unwrap().unwrap();
        assert_eq!(l2, "second-€-line");
        assert!(reader.read_line().await.unwrap().is_none());

        // Trickled invalid UTF-8 in the middle of a line fails immediately before newline.
        let mut bad = b"valid-prefix-".to_vec();
        bad.extend_from_slice(&[0xf0, 0x9f, 0x20]); // truncated 4-byte sequence followed by space
        bad.extend_from_slice(b"never-reached\n");
        let trickle_bad = TrickleReader {
            data: bad,
            pos: 0,
            chunk_size: 1,
        };
        let mut bad_reader = BoundedLineReader::new(trickle_bad);
        assert!(matches!(
            bad_reader.read_line().await,
            Err(CodecError::InvalidUtf8 { .. })
        ));
    }
}
