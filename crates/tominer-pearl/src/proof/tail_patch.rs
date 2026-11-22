//! Strict `0 B | 64 B` raw operand tail-patch validator and `bincode -> zstd|gzip -> base64`
//! wire encoder/decoder (Doc 05 §5.2).

use std::io::{Read, Write};

use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use thiserror::Error;
use tominer_core::protocol::{PlainProof, ProofEncoding};

/// Strict allowed non-empty raw operand tail-patch size (`64 B`).
pub const TAIL_PATCH_BYTES: usize = 64;

/// Maximum decompressed `bincode` `PlainProof` payload size (`4 MiB`).
pub const MAX_DECOMPRESSED_PROOF_BYTES: usize = 4 * 1024 * 1024;

/// Errors raised during tail-patch validation or wire proof encoding/decoding.
#[derive(Debug, Error)]
pub enum TailPatchError {
    #[error("invalid raw_tail length {len}: must be strictly 0 or 64 bytes")]
    InvalidTailLength { len: usize },

    #[error("bincode serialization/deserialization error: {0}")]
    Bincode(#[from] bincode::Error),

    #[error("compression/decompression I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("base64 decode error: {0}")]
    Base64(#[from] base64::DecodeError),

    #[error("decompressed proof exceeds maximum size ({MAX_DECOMPRESSED_PROOF_BYTES} B)")]
    OversizedProof,
}

/// Strictly validates that `raw_tail` is either `0` bytes or `64` bytes.
pub fn validate_tail_patch_bytes(raw_tail: &[u8]) -> Result<(), TailPatchError> {
    let len = raw_tail.len();
    if len == 0 || len == TAIL_PATCH_BYTES {
        Ok(())
    } else {
        Err(TailPatchError::InvalidTailLength { len })
    }
}

/// Encodes a [`PlainProof`] via `bincode -> zstd|gzip -> base64` after enforcing the strict
/// `0 | 64 B` tail-patch invariant.
pub fn encode_plain_proof_wire(
    proof: &PlainProof,
    encoding: ProofEncoding,
) -> Result<String, TailPatchError> {
    validate_tail_patch_bytes(&proof.raw_tail)?;
    let raw = bincode::serialize(proof)?;
    let compressed = match encoding {
        ProofEncoding::Zstd => zstd::encode_all(raw.as_slice(), 3)?,
        ProofEncoding::Gzip => {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&raw)?;
            enc.finish()?
        }
    };
    Ok(BASE64_STD.encode(compressed))
}

/// Decodes a wire `base64 -> zstd|gzip -> bincode` [`PlainProof`] and validates its tail patch.
pub fn decode_plain_proof_wire(
    encoded_b64: &str,
    encoding: ProofEncoding,
) -> Result<PlainProof, TailPatchError> {
    let compressed = BASE64_STD.decode(encoded_b64.trim())?;
    let mut decompressed = Vec::new();
    match encoding {
        ProofEncoding::Zstd => {
            let mut dec = zstd::Decoder::new(compressed.as_slice())?;
            dec.by_ref()
                .take((MAX_DECOMPRESSED_PROOF_BYTES + 1) as u64)
                .read_to_end(&mut decompressed)?;
        }
        ProofEncoding::Gzip => {
            let mut dec = GzDecoder::new(compressed.as_slice());
            dec.by_ref()
                .take((MAX_DECOMPRESSED_PROOF_BYTES + 1) as u64)
                .read_to_end(&mut decompressed)?;
        }
    }
    if decompressed.len() > MAX_DECOMPRESSED_PROOF_BYTES {
        return Err(TailPatchError::OversizedProof);
    }
    let proof: PlainProof = bincode::deserialize(&decompressed)?;
    validate_tail_patch_bytes(&proof.raw_tail)?;
    Ok(proof)
}
