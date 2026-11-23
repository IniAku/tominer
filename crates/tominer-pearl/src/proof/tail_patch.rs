//! Pearl wire encoding (`bincode -> zstd|gzip -> base64`) for [`PlainProof`].

use std::io::{Read, Write};

use base64::engine::general_purpose::STANDARD as B64_STANDARD;
use base64::Engine;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use tominer_core::protocol::{PlainProof, ProofEncoding, ProtocolError};

/// Maximum wire proof size accepted before base64 encoding (`4 MiB`).
/// Accommodates uncompressed (`ProofEncoding::Raw`) `K=32768` proofs (`~934 KiB`) as well as
/// compressed (`zstd`/`gzip`) proofs while still bounding memory allocation.
pub const MAX_COMPRESSED_PROOF_BYTES: usize = 4 * 1024 * 1024;

/// Serializes and compresses a structurally validated `PlainProof` for Stratum `mining.submit`.
pub fn encode_plain_proof_wire(
    proof: &PlainProof,
    encoding: ProofEncoding,
) -> Result<String, ProtocolError> {
    proof.validate_structure()?;
    let raw = bincode::serialize(proof).map_err(|e| ProtocolError::InvalidProofStructure {
        reason: format!("bincode serialize PlainProof failed: {e}"),
    })?;

    let compressed = match encoding {
        ProofEncoding::Raw => raw,
        ProofEncoding::Zstd => zstd::stream::encode_all(raw.as_slice(), 3).map_err(|e| {
            ProtocolError::InvalidProofStructure {
                reason: format!("zstd compress PlainProof failed: {e}"),
            }
        })?,
        ProofEncoding::Gzip => {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&raw)
                .map_err(|e| ProtocolError::InvalidProofStructure {
                    reason: format!("gzip compress PlainProof failed: {e}"),
                })?;
            enc.finish().map_err(|e| ProtocolError::InvalidProofStructure {
                reason: format!("gzip finish PlainProof failed: {e}"),
            })?
        }
    };

    if compressed.len() > MAX_COMPRESSED_PROOF_BYTES {
        return Err(ProtocolError::InvalidProofStructure {
            reason: format!(
                "compressed PlainProof {} exceeds {} B limit",
                compressed.len(),
                MAX_COMPRESSED_PROOF_BYTES
            ),
        });
    }

    Ok(B64_STANDARD.encode(&compressed))
}

/// Decodes and validates a wire-encoded `PlainProof` string.
pub fn decode_plain_proof_wire(
    encoded_b64: &str,
    encoding: ProofEncoding,
) -> Result<PlainProof, ProtocolError> {
    let compressed = B64_STANDARD
        .decode(encoded_b64.as_bytes())
        .map_err(|e| ProtocolError::InvalidProofStructure {
            reason: format!("base64 decode PlainProof failed: {e}"),
        })?;
    if compressed.len() > MAX_COMPRESSED_PROOF_BYTES {
        return Err(ProtocolError::InvalidProofStructure {
            reason: format!(
                "compressed PlainProof {} exceeds {} B limit",
                compressed.len(),
                MAX_COMPRESSED_PROOF_BYTES
            ),
        });
    }

    let raw = match encoding {
        ProofEncoding::Raw => compressed,
        ProofEncoding::Zstd => zstd::stream::decode_all(compressed.as_slice()).map_err(|e| {
            ProtocolError::InvalidProofStructure {
                reason: format!("zstd decompress PlainProof failed: {e}"),
            }
        })?,
        ProofEncoding::Gzip => {
            let mut dec = GzDecoder::new(compressed.as_slice());
            let mut out = Vec::new();
            dec.read_to_end(&mut out).map_err(|e| {
                ProtocolError::InvalidProofStructure {
                    reason: format!("gzip decompress PlainProof failed: {e}"),
                }
            })?;
            out
        }
    };

    let proof: PlainProof =
        bincode::deserialize(&raw).map_err(|e| ProtocolError::InvalidProofStructure {
            reason: format!("bincode deserialize PlainProof failed: {e}"),
        })?;
    proof.validate_structure()?;
    Ok(proof)
}
