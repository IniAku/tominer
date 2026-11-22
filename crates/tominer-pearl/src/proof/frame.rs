//! Immutable per-job frame metadata captured cleanly on job activation.

use tominer_core::protocol::PearlMiningParams;

/// Immutable metadata captured on `mining.notify` activation so candidate proof
/// assembly stays decoupled from concurrent job updates.
#[derive(Debug, Clone)]
pub struct FrozenNonceFrame {
    pub job_generation: u64,
    pub job_id: String,
    pub header_hash: [u8; 32],
    pub params: PearlMiningParams,
    pub root_a: [u8; 32],
    pub root_b: [u8; 32],
}
