//! Pearl wire encoding (`bincode -> zstd|gzip -> base64`) for [`PlainProof`].

use std::io::{Read, Write};

use base64::engine::general_purpose::STANDARD as B64_STANDARD;
use base64::Engine;
use bincode::Options as _;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use tominer_core::protocol::{PlainProof, ProofEncoding, ProtocolError};

/// Maximum wire proof size accepted before base64 encoding (`4 MiB`).
/// Accommodates uncompressed (`ProofEncoding::Raw`) `K=32768` proofs (`~934 KiB`) as well as
/// compressed (`zstd`/`gzip`) proofs while still bounding memory allocation.
pub const MAX_COMPRESSED_PROOF_BYTES: usize = 4 * 1024 * 1024;

/// Maximum decompressed `PlainProof` byte size accepted by wire decoders (`8 MiB`).
/// Prevents zstd/gzip decompression bombs and unbounded `bincode` allocations.
pub const MAX_DECOMPRESSED_PROOF_BYTES: usize = 8 * 1024 * 1024;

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
    let max_b64_len = MAX_COMPRESSED_PROOF_BYTES.div_ceil(3) * 4;
    if encoded_b64.len() > max_b64_len {
        return Err(ProtocolError::InvalidProofStructure {
            reason: format!(
                "base64 PlainProof {} exceeds {} B limit",
                encoded_b64.len(),
                max_b64_len
            ),
        });
    }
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
        ProofEncoding::Zstd => {
            let dec = zstd::stream::read::Decoder::new(compressed.as_slice()).map_err(|e| {
                ProtocolError::InvalidProofStructure {
                    reason: format!("zstd decoder init PlainProof failed: {e}"),
                }
            })?;
            let mut out = Vec::new();
            dec.take((MAX_DECOMPRESSED_PROOF_BYTES + 1) as u64)
                .read_to_end(&mut out)
                .map_err(|e| ProtocolError::InvalidProofStructure {
                    reason: format!("zstd decompress PlainProof failed: {e}"),
                })?;
            if out.len() > MAX_DECOMPRESSED_PROOF_BYTES {
                return Err(ProtocolError::InvalidProofStructure {
                    reason: format!(
                        "decompressed zstd PlainProof exceeds {} B limit",
                        MAX_DECOMPRESSED_PROOF_BYTES
                    ),
                });
            }
            out
        }
        ProofEncoding::Gzip => {
            let dec = GzDecoder::new(compressed.as_slice());
            let mut out = Vec::new();
            dec.take((MAX_DECOMPRESSED_PROOF_BYTES + 1) as u64)
                .read_to_end(&mut out)
                .map_err(|e| ProtocolError::InvalidProofStructure {
                    reason: format!("gzip decompress PlainProof failed: {e}"),
                })?;
            if out.len() > MAX_DECOMPRESSED_PROOF_BYTES {
                return Err(ProtocolError::InvalidProofStructure {
                    reason: format!(
                        "decompressed gzip PlainProof exceeds {} B limit",
                        MAX_DECOMPRESSED_PROOF_BYTES
                    ),
                });
            }
            out
        }
    };

    if raw.len() > MAX_DECOMPRESSED_PROOF_BYTES {
        return Err(ProtocolError::InvalidProofStructure {
            reason: format!(
                "PlainProof payload {} exceeds {} B limit",
                raw.len(),
                MAX_DECOMPRESSED_PROOF_BYTES
            ),
        });
    }

    let proof: PlainProof = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .allow_trailing_bytes()
        .with_limit(MAX_DECOMPRESSED_PROOF_BYTES as u64)
        .deserialize(&raw)
        .map_err(|e| ProtocolError::InvalidProofStructure {
            reason: format!("bincode deserialize PlainProof failed: {e}"),
        })?;
    proof.validate_structure()?;
    Ok(proof)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tominer_core::protocol::{MatrixMerkleProof, MerkleProof, PlainProof};

    fn sample_plain_proof() -> PlainProof {
        let mat = MatrixMerkleProof {
            proof: MerkleProof {
                leaf_data: vec![[0xABu8; 1024]],
                leaf_indices: vec![0],
                total_leaves: 1,
                root: [0x11u8; 32],
                siblings: vec![],
            },
            row_indices: vec![0, 1],
        };
        PlainProof {
            m: 128,
            n: 128,
            k: 2048,
            noise_rank: 128,
            a: mat.clone(),
            bt: mat,
            moe: None,
        }
    }

    #[test]
    fn wire_roundtrip_matches_standard_bincode_across_all_encodings() {
        let proof = sample_plain_proof();
        for enc in [ProofEncoding::Raw, ProofEncoding::Zstd, ProofEncoding::Gzip] {
            let wire = encode_plain_proof_wire(&proof, enc).expect("encode");
            let decoded = decode_plain_proof_wire(&wire, enc).expect("decode");
            assert_eq!(decoded, proof);
        }
    }

    #[test]
    fn wire_decoder_rejects_zstd_and_gzip_decompression_bombs() {
        let bomb = vec![0u8; MAX_DECOMPRESSED_PROOF_BYTES + 4096];

        let zstd_bomb = zstd::stream::encode_all(bomb.as_slice(), 3).expect("zstd bomb");
        assert!(zstd_bomb.len() < 64 * 1024);
        let zstd_b64 = B64_STANDARD.encode(&zstd_bomb);
        let err = decode_plain_proof_wire(&zstd_b64, ProofEncoding::Zstd).unwrap_err();
        assert!(err.to_string().contains("exceeds"));

        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&bomb).unwrap();
        let gz_bomb = gz.finish().unwrap();
        assert!(gz_bomb.len() < 64 * 1024);
        let gz_b64 = B64_STANDARD.encode(&gz_bomb);
        let err = decode_plain_proof_wire(&gz_b64, ProofEncoding::Gzip).unwrap_err();
        assert!(err.to_string().contains("exceeds"));
    }

    #[test]
    fn wire_decoder_rejects_crafted_bincode_huge_vec_allocation() {
        // 4 usize/u64 fields (m, n, k, noise_rank) followed by a Vec length of u64::MAX.
        let mut crafted = Vec::new();
        crafted.extend_from_slice(&128u64.to_le_bytes());
        crafted.extend_from_slice(&128u64.to_le_bytes());
        crafted.extend_from_slice(&2048u64.to_le_bytes());
        crafted.extend_from_slice(&128u64.to_le_bytes());
        crafted.extend_from_slice(&u64::MAX.to_le_bytes());
        let b64 = B64_STANDARD.encode(&crafted);
        assert!(decode_plain_proof_wire(&b64, ProofEncoding::Raw).is_err());
    }
}
