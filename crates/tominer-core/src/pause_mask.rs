//! Atomic ORed per-GPU pause bitmask (`thermal | schedule | api`) and multi-GPU table.

use std::sync::atomic::{AtomicU8, Ordering};

use crate::types::{PauseReason, PciBusId};

/// Pause bit set by thermal hysteresis (`temperature >= temp_stop`).
pub const BIT_THERMAL: u8 = 0x01;

/// Pause bit set when the current time falls outside the GPU's `--schedule` window.
pub const BIT_SCHEDULE: u8 = 0x02;

/// Pause bit set via `POST /control/pause`.
pub const BIT_API: u8 = 0x04;

/// Bitmask covering all valid pause bits.
pub const BIT_ALL: u8 = BIT_THERMAL | BIT_SCHEDULE | BIT_API;

/// Maps a [`PauseReason`] to its single-bit flag.
pub const fn bit_for_reason(reason: PauseReason) -> u8 {
    match reason {
        PauseReason::Thermal => BIT_THERMAL,
        PauseReason::Schedule => BIT_SCHEDULE,
        PauseReason::Api => BIT_API,
    }
}

/// Decodes active [`PauseReason`] values from a raw bitmask in deterministic order
/// (`Thermal`, `Schedule`, `Api`).
pub fn reasons_from_bits(bits: u8) -> Vec<PauseReason> {
    let mut out = Vec::with_capacity(3);
    if bits & BIT_THERMAL != 0 {
        out.push(PauseReason::Thermal);
    }
    if bits & BIT_SCHEDULE != 0 {
        out.push(PauseReason::Schedule);
    }
    if bits & BIT_API != 0 {
        out.push(PauseReason::Api);
    }
    out
}

/// Lock-free per-GPU ORed pause mask.
///
/// Resuming via API clears only [`BIT_API`] and can never override an active thermal
/// or schedule pause.
#[derive(Debug, Default)]
pub struct PauseMask(AtomicU8);

impl PauseMask {
    /// Creates a new pause mask initialized to `initial & BIT_ALL`.
    pub const fn new(initial: u8) -> Self {
        Self(AtomicU8::new(initial & BIT_ALL))
    }

    /// Loads the current bitmask with `Acquire` ordering.
    pub fn load(&self) -> u8 {
        self.0.load(Ordering::Acquire) & BIT_ALL
    }

    /// Returns `true` if any pause reason is currently active.
    pub fn is_paused(&self) -> bool {
        self.load() != 0
    }

    /// Returns `true` if the specified pause reason bit is set.
    pub fn is_set(&self, reason: PauseReason) -> bool {
        self.load() & bit_for_reason(reason) != 0
    }

    /// Atomically sets the bit for `reason` and returns the resulting mask.
    pub fn set(&self, reason: PauseReason) -> u8 {
        let bit = bit_for_reason(reason);
        let prev = self.0.fetch_or(bit, Ordering::AcqRel);
        (prev | bit) & BIT_ALL
    }

    /// Atomically clears the bit for `reason` and returns the resulting mask.
    pub fn clear(&self, reason: PauseReason) -> u8 {
        let bit = bit_for_reason(reason);
        let prev = self.0.fetch_and(!bit, Ordering::AcqRel);
        (prev & !bit) & BIT_ALL
    }

    /// Atomically replaces the raw bitmask (masked to [`BIT_ALL`]).
    pub fn store_raw(&self, mask: u8) {
        self.0.store(mask & BIT_ALL, Ordering::Release);
    }

    /// Returns the list of currently active pause reasons.
    pub fn active_reasons(&self) -> Vec<PauseReason> {
        reasons_from_bits(self.load())
    }
}

/// Multi-GPU collection of [`PauseMask`] entries indexed by GPU slot and PCI bus ID.
#[derive(Debug, Default)]
pub struct RigPauseTable {
    entries: Vec<(PciBusId, PauseMask)>,
}

impl RigPauseTable {
    /// Creates a new pause table with all GPUs initially unpaused (`0`).
    pub fn new(devices: impl IntoIterator<Item = PciBusId>) -> Self {
        let entries = devices
            .into_iter()
            .map(|pci| (pci, PauseMask::new(0)))
            .collect();
        Self { entries }
    }

    /// Number of tracked GPUs.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no GPUs are tracked.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a GPU's [`PauseMask`] by numeric index.
    pub fn get_by_index(&self, index: usize) -> Option<&PauseMask> {
        self.entries.get(index).map(|(_, m)| m)
    }

    /// Looks up a GPU's [`PauseMask`] by normalized [`PciBusId`].
    pub fn get_by_pci(&self, pci: &PciBusId) -> Option<&PauseMask> {
        self.entries
            .iter()
            .find(|(p, _)| p == pci)
            .map(|(_, m)| m)
    }

    /// Sets `reason` on every tracked GPU.
    pub fn set_all(&self, reason: PauseReason) {
        for (_, mask) in &self.entries {
            mask.set(reason);
        }
    }

    /// Clears `reason` on every tracked GPU.
    pub fn clear_all(&self, reason: PauseReason) {
        for (_, mask) in &self.entries {
            mask.clear(reason);
        }
    }

    /// Returns `true` if the table is non-empty and every GPU has `reason` set.
    pub fn all_paused_by(&self, reason: PauseReason) -> bool {
        !self.entries.is_empty() && self.entries.iter().all(|(_, m)| m.is_set(reason))
    }

    /// Returns `true` if every GPU is paused for at least one reason (or no GPUs exist).
    pub fn all_paused(&self) -> bool {
        self.entries.iter().all(|(_, m)| m.is_paused())
    }

    /// Returns `true` if at least one GPU is currently unpaused.
    pub fn any_active(&self) -> bool {
        self.entries.iter().any(|(_, m)| !m.is_paused())
    }

    /// Produces a point-in-time snapshot of `(pci_bus_id, raw_mask, active_reasons)`.
    pub fn snapshot(&self) -> Vec<(PciBusId, u8, Vec<PauseReason>)> {
        self.entries
            .iter()
            .map(|(pci, m)| {
                let raw = m.load();
                (pci.clone(), raw, reasons_from_bits(raw))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_mask_ors_and_isolates_reasons() {
        let mask = PauseMask::new(0);
        assert!(!mask.is_paused());
        assert!(mask.active_reasons().is_empty());

        assert_eq!(mask.set(PauseReason::Thermal), BIT_THERMAL);
        assert_eq!(mask.set(PauseReason::Api), BIT_THERMAL | BIT_API);
        assert!(mask.is_paused());
        assert_eq!(
            mask.active_reasons(),
            vec![PauseReason::Thermal, PauseReason::Api]
        );

        // Clearing API must NOT clear Thermal.
        assert_eq!(mask.clear(PauseReason::Api), BIT_THERMAL);
        assert!(mask.is_paused());
        assert!(mask.is_set(PauseReason::Thermal));
        assert!(!mask.is_set(PauseReason::Api));

        assert_eq!(mask.clear(PauseReason::Thermal), 0);
        assert!(!mask.is_paused());
    }

    #[test]
    fn rig_pause_table_multi_gpu_queries() {
        let pci0 = PciBusId::parse("01:00.0").unwrap();
        let pci1 = PciBusId::parse("09:00.0").unwrap();
        let table = RigPauseTable::new([pci0.clone(), pci1.clone()]);

        assert_eq!(table.len(), 2);
        assert!(table.any_active());
        assert!(!table.all_paused());

        table.get_by_pci(&pci0).unwrap().set(PauseReason::Schedule);
        assert!(!table.all_paused_by(PauseReason::Schedule));
        assert!(table.any_active());

        table.get_by_index(1).unwrap().set(PauseReason::Schedule);
        assert!(table.all_paused_by(PauseReason::Schedule));
        assert!(table.all_paused());
        assert!(!table.any_active());

        table.clear_all(PauseReason::Schedule);
        assert!(table.any_active());
    }
}
