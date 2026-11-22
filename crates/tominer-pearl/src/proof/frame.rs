//! Frozen nonce-frame validation & checker coordinate bounds verification (Doc 05 §5.2).

use std::collections::HashSet;

use thiserror::Error;
use tominer_core::protocol::PearlMiningParams;

/// Immutable job frame snapshot attached to GPU hits so `proof-worker` can reject torn or
/// cross-job artifacts prior to CPU `pow_ref` replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenNonceFrame {
    pub job_generation: u64,
    pub job_id: String,
    pub header_hash: [u8; 32],
    pub params: PearlMiningParams,
    pub root_a: [u8; 32],
    pub root_b: [u8; 32],
}

/// Errors raised during frozen nonce-frame or checker coordinate validation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FrameError {
    #[error("frozen nonce frame mismatch: hit job_gen={hit_gen} != frame job_gen={frame_gen}")]
    GenerationMismatch { hit_gen: u64, frame_gen: u64 },

    #[error("checker_coords must contain at least one (row, col) coordinate")]
    EmptyCheckerCoords,

    #[error("checker coordinate ({row}, {col}) out of searched bounds [0,{max_row}) x [0,{max_col}) or misaligned to {tile_h}x{tile_w}")]
    OutOfBounds {
        row: u32,
        col: u32,
        max_row: u32,
        max_col: u32,
        tile_h: u32,
        tile_w: u32,
    },

    #[error("duplicate checker coordinate ({row}, {col})")]
    DuplicateCoord { row: u32, col: u32 },
}

/// Enforces frozen nonce-frame binding and strict `[0, searchM) x [0, N)` non-overlapping
/// checker coordinate bounds.
pub fn validate_frame_and_coords(
    frame: &FrozenNonceFrame,
    hit_job_gen: u64,
    checker_coords: &[(u32, u32)],
) -> Result<(), FrameError> {
    if hit_job_gen != frame.job_generation {
        return Err(FrameError::GenerationMismatch {
            hit_gen: hit_job_gen,
            frame_gen: frame.job_generation,
        });
    }
    if checker_coords.is_empty() {
        return Err(FrameError::EmptyCheckerCoords);
    }

    let h = frame.params.rows_pattern;
    let w = frame.params.cols_pattern;
    let mut seen = HashSet::with_capacity(checker_coords.len());

    for &(row, col) in checker_coords {
        if row >= frame.params.m
            || col >= frame.params.n
            || row % h != 0
            || col % w != 0
            || row + h > frame.params.m
            || col + w > frame.params.n
        {
            return Err(FrameError::OutOfBounds {
                row,
                col,
                max_row: frame.params.m,
                max_col: frame.params.n,
                tile_h: h,
                tile_w: w,
            });
        }
        if !seen.insert((row, col)) {
            return Err(FrameError::DuplicateCoord { row, col });
        }
    }

    Ok(())
}
