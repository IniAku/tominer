//! Share lifecycle accounting and `300 s` unacknowledged share tracking (strict no-replay).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::types::PciBusId;

/// Threshold in seconds after which an unacknowledged submitted share triggers a warning.
pub const UNACK_WARN_SECS: u64 = 300;

/// Metadata for a submitted `mining.submit` awaiting a pool JSON-RPC response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnackedShareEntry {
    pub req_id: u64,
    pub job_id: String,
    pub pci_bus_id: Option<PciBusId>,
    pub submitted_at_secs: u64,
}

/// Tracks in-flight unacknowledged shares per Stratum connection.
///
/// Enforces the strict no-replay invariant: calling [`Self::clear_no_replay`] on disconnect
/// discards all pending entries so they are never re-transmitted on a new socket.
#[derive(Debug, Default)]
pub struct UnackedTracker {
    entries: BTreeMap<u64, UnackedShareEntry>,
}

impl UnackedTracker {
    /// Creates an empty tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a newly transmitted `mining.submit` request ID.
    pub fn record(
        &mut self,
        req_id: u64,
        job_id: impl Into<String>,
        pci_bus_id: Option<PciBusId>,
        now_secs: u64,
    ) {
        self.entries.insert(
            req_id,
            UnackedShareEntry {
                req_id,
                job_id: job_id.into(),
                pci_bus_id,
                submitted_at_secs: now_secs,
            },
        );
    }

    /// Marks `req_id` as acknowledged by the pool and removes it from tracking.
    pub fn acknowledge(&mut self, req_id: u64) -> Option<UnackedShareEntry> {
        self.entries.remove(&req_id)
    }

    /// Removes and returns all entries whose age is `>= UNACK_WARN_SECS` (`300 s`).
    pub fn drain_expired(&mut self, now_secs: u64) -> Vec<UnackedShareEntry> {
        let expired_ids: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, e)| now_secs.saturating_sub(e.submitted_at_secs) >= UNACK_WARN_SECS)
            .map(|(&id, _)| id)
            .collect();

        let mut expired = Vec::with_capacity(expired_ids.len());
        for id in expired_ids {
            if let Some(entry) = self.entries.remove(&id) {
                expired.push(entry);
            }
        }
        expired
    }

    /// Discards all pending unacknowledged shares on connection teardown (strict no-replay).
    /// Returns the number of shares whose outcomes became unknown.
    pub fn clear_no_replay(&mut self) -> usize {
        let count = self.entries.len();
        self.entries.clear();
        count
    }

    /// Number of currently pending unacknowledged shares.
    pub fn pending_count(&self) -> usize {
        self.entries.len()
    }
}

/// Cumulative share lifecycle counters for a GPU or rig.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShareCounters {
    pub accepted: u64,
    pub rejected: u64,
    pub stale_dropped_local: u64,
    pub stale_submitted: u64,
    pub compute_errors: u64,
    pub unacked_expired: u64,
    pub last_share_at: Option<u64>,
}

impl ShareCounters {
    pub fn record_accepted(&mut self, now_secs: u64) {
        self.accepted = self.accepted.saturating_add(1);
        self.last_share_at = Some(now_secs);
    }

    pub fn record_rejected(&mut self) {
        self.rejected = self.rejected.saturating_add(1);
    }

    pub fn record_stale_dropped(&mut self) {
        self.stale_dropped_local = self.stale_dropped_local.saturating_add(1);
    }

    pub fn record_stale_submitted(&mut self) {
        self.stale_submitted = self.stale_submitted.saturating_add(1);
    }

    pub fn record_compute_error(&mut self) {
        self.compute_errors = self.compute_errors.saturating_add(1);
    }

    pub fn record_unacked_expired(&mut self, count: u64) {
        self.unacked_expired = self.unacked_expired.saturating_add(count);
    }

    /// Acceptance efficiency percentage (`100.0` when no shares have been resolved yet).
    pub fn efficiency_pct(&self) -> f64 {
        let total = self.accepted.saturating_add(self.rejected);
        if total == 0 {
            return 100.0;
        }
        (self.accepted as f64 / total as f64) * 100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unacked_tracker_expires_at_300s_and_clears_without_replay() {
        let mut tracker = UnackedTracker::new();
        tracker.record(1, "j1", None, 1000);
        tracker.record(2, "j2", None, 1100);
        tracker.record(3, "j3", None, 1250);
        assert_eq!(tracker.pending_count(), 3);

        assert!(tracker.acknowledge(2).is_some());
        assert_eq!(tracker.pending_count(), 2);

        // At t=1299, req 1 is 299s old -> not expired yet.
        assert!(tracker.drain_expired(1299).is_empty());

        // At t=1300, req 1 hits 300s -> expired; req 3 (50s old) remains.
        let expired = tracker.drain_expired(1300);
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].req_id, 1);
        assert_eq!(tracker.pending_count(), 1);

        // Disconnect clears remaining without replay.
        assert_eq!(tracker.clear_no_replay(), 1);
        assert_eq!(tracker.pending_count(), 0);
    }

    #[test]
    fn share_counters_efficiency_and_updates() {
        let mut c = ShareCounters::default();
        assert_eq!(c.efficiency_pct(), 100.0);

        c.record_accepted(100);
        c.record_accepted(105);
        c.record_accepted(110);
        c.record_rejected();
        c.record_stale_dropped();
        c.record_compute_error();

        assert_eq!(c.accepted, 3);
        assert_eq!(c.rejected, 1);
        assert_eq!(c.stale_dropped_local, 1);
        assert_eq!(c.compute_errors, 1);
        assert_eq!(c.last_share_at, Some(110));
        assert!((c.efficiency_pct() - 75.0).abs() < 1e-9);
    }
}
