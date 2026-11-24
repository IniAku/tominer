//! Post-fault 4-pass `vram_check` quarantine orchestrator (Doc 02 §7, Doc 03 §7.2).

use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::device::DeviceBuf;
use crate::error::HalError;
use crate::traits::VramQuarantine;

const BYTES_PER_MIB: u64 = 1024 * 1024;
const QUARANTINE_PASSES: u32 = 4;

/// Configuration for the post-fault 4-pass `vram_check` quarantine pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineConfig {
    /// OS/display headroom left untouched during slab allocation (default `256 MiB`).
    pub margin_mib: u64,
    /// Per-slab allocation granularity (default `16 MiB`).
    pub slab_mib: u64,
    /// Minimum usable VRAM required after quarantining bad slabs (default `1536 MiB`).
    pub min_required_vram_mib: u64,
    /// Hard upper cap on quarantined VRAM before retiring the GPU (default `512 MiB`).
    pub max_quarantine_mib: u64,
}

impl Default for QuarantineConfig {
    fn default() -> Self {
        Self {
            margin_mib: 256,
            slab_mib: 16,
            min_required_vram_mib: 1_536,
            max_quarantine_mib: 512,
        }
    }
}

/// Telemetry report returned by `VramQuarantine::run_post_fault_check`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineReport {
    pub tested_mib: u64,
    pub quarantined_mib: u64,
    pub passes: u32,
    pub failed_slabs: Vec<u32>,
    pub usable_vram_mib: u64,
}

/// Low-level slab allocator and 4-pass write/verify execution hook.
///
/// Implemented by HIP, CUDA, and Mock/fault-injection test backends.
pub trait QuarantineOps: Send + Sync {
    /// Queries `(free_bytes, total_bytes)` of device VRAM.
    fn mem_info(&self) -> Result<(u64, u64), HalError>;
    /// Allocates a single VRAM slab of `bytes` size.
    fn alloc_slab(&self, bytes: usize) -> Result<DeviceBuf, HalError>;
    /// Frees a VRAM slab back to the driver allocator.
    fn free_slab(&self, buf: DeviceBuf) -> Result<(), HalError>;
    /// Runs `prl_vram_check_write` + device sync + `prl_vram_check_verify` for `pass_index in 0..4`
    /// across all `slabs`, returning `bad_block_flags[i] > 0` for each failing slab.
    fn run_pass(&self, pass_index: u32, slabs: &[DeviceBuf]) -> Result<Vec<u32>, HalError>;
}

/// Manages held failing VRAM slabs for the lifetime of a `GpuDevice` / worker process.
pub struct VramQuarantineManager<O: QuarantineOps> {
    ops: O,
    device_label: String,
    held_slabs: Mutex<Vec<DeviceBuf>>,
}

impl<O: QuarantineOps> VramQuarantineManager<O> {
    pub fn new(ops: O, device_label: impl Into<String>) -> Self {
        Self {
            ops,
            device_label: device_label.into(),
            held_slabs: Mutex::new(Vec::new()),
        }
    }

    /// Returns the number of currently quarantined slabs retained in memory.
    pub fn held_slab_count(&self) -> usize {
        self.held_slabs
            .lock()
            .map(|g| g.len())
            .unwrap_or(0)
    }
}

impl<O: QuarantineOps> Drop for VramQuarantineManager<O> {
    fn drop(&mut self) {
        self.release_all();
    }
}

impl<O: QuarantineOps> VramQuarantine for VramQuarantineManager<O> {
    fn run_post_fault_check(
        &self,
        config: &QuarantineConfig,
    ) -> Result<QuarantineReport, HalError> {
        if config.slab_mib == 0 {
            return Err(HalError::InvalidArg("slab_mib must be > 0".to_string()));
        }

        let (free_bytes, total_bytes) = self.ops.mem_info()?;
        let total_mib = total_bytes / BYTES_PER_MIB;
        let free_mib = free_bytes / BYTES_PER_MIB;
        let testable_mib = free_mib.saturating_sub(config.margin_mib);
        let slab_count = (testable_mib / config.slab_mib) as usize;
        let slab_bytes = (config.slab_mib * BYTES_PER_MIB) as usize;

        if slab_count == 0 {
            return Err(HalError::VramQuarantineExceeded {
                quarantined_mib: 0,
                tested_mib: 0,
                usable_mib: free_mib,
                min_required_mib: config.min_required_vram_mib,
            });
        }

        // Allocate testable VRAM in `slab_mib` chunks (stopping early on driver OOM).
        let mut slabs = Vec::with_capacity(slab_count);
        for _ in 0..slab_count {
            match self.ops.alloc_slab(slab_bytes) {
                Ok(buf) => slabs.push(buf),
                Err(HalError::Oom(_)) => break,
                Err(e) => {
                    for b in slabs {
                        let _ = self.ops.free_slab(b);
                    }
                    return Err(e);
                }
            }
        }

        if slabs.is_empty() {
            return Err(HalError::Oom(format!(
                "vram_check on {} could not allocate even one {} MiB slab (requested {slab_count} slabs)",
                self.device_label, config.slab_mib
            )));
        }

        let tested_mib = (slabs.len() as u64) * config.slab_mib;
        let mut cumulative_bad = vec![0u32; slabs.len()];

        // 4-pass deterministic bit-stress sweep (pass 0..4).
        for pass in 0..QUARANTINE_PASSES {
            match self.ops.run_pass(pass, &slabs) {
                Ok(flags) => {
                    if flags.len() != slabs.len() {
                        let expected_len = slabs.len();
                        for b in slabs {
                            let _ = self.ops.free_slab(b);
                        }
                        return Err(HalError::Internal(format!(
                            "vram_check pass {pass} returned {} flags for {expected_len} slabs",
                            flags.len()
                        )));
                    }
                    for (acc, f) in cumulative_bad.iter_mut().zip(flags) {
                        *acc = acc.saturating_add(f);
                    }
                }
                Err(e) => {
                    for b in slabs {
                        let _ = self.ops.free_slab(b);
                    }
                    return Err(e);
                }
            }
        }

        // Release healthy slabs immediately; retain failing slabs in `held_slabs`.
        let mut failed_slabs = Vec::new();
        let mut newly_quarantined = Vec::new();
        for (idx, (buf, &bad_count)) in slabs.into_iter().zip(cumulative_bad.iter()).enumerate() {
            if bad_count > 0 {
                failed_slabs.push(idx as u32);
                newly_quarantined.push(buf);
            } else {
                let _ = self.ops.free_slab(buf);
            }
        }

        let newly_quarantined_mib = (newly_quarantined.len() as u64) * config.slab_mib;
        {
            let mut guard = self
                .held_slabs
                .lock()
                .map_err(|_| HalError::Internal("quarantine lock poisoned".to_string()))?;
            guard.extend(newly_quarantined);
        }

        let total_quarantined_mib = self.quarantined_mib();
        let (post_free_bytes, _) = self.ops.mem_info()?;
        let usable_vram_mib = post_free_bytes / BYTES_PER_MIB;
        let max_allowed_quarantine = config.max_quarantine_mib.min(total_mib / 10);

        if total_quarantined_mib > max_allowed_quarantine
            || usable_vram_mib < config.min_required_vram_mib
        {
            warn!(
                device = %self.device_label,
                tested_mib,
                quarantined_mib = total_quarantined_mib,
                usable_vram_mib,
                max_allowed_quarantine,
                min_required_vram_mib = config.min_required_vram_mib,
                "VRAM quarantine threshold exceeded; GPU must be retired"
            );
            return Err(HalError::VramQuarantineExceeded {
                quarantined_mib: total_quarantined_mib,
                tested_mib,
                usable_mib: usable_vram_mib,
                min_required_mib: config.min_required_vram_mib,
            });
        }

        info!(
            device = %self.device_label,
            tested_mib,
            newly_quarantined_mib,
            total_quarantined_mib,
            usable_vram_mib,
            "VRAM check after fault on {}: quarantined {} MiB out of {} MiB tested across 4 passes ({} MiB usable)",
            self.device_label,
            total_quarantined_mib,
            tested_mib,
            usable_vram_mib
        );

        Ok(QuarantineReport {
            tested_mib,
            quarantined_mib: total_quarantined_mib,
            passes: QUARANTINE_PASSES,
            failed_slabs,
            usable_vram_mib,
        })
    }

    fn quarantined_mib(&self) -> u64 {
        let bytes: usize = self
            .held_slabs
            .lock()
            .map(|g| g.iter().map(|b| b.bytes).sum())
            .unwrap_or(0);
        (bytes as u64) / BYTES_PER_MIB
    }

    fn release_all(&self) {
        if let Ok(mut guard) = self.held_slabs.lock() {
            for buf in guard.drain(..) {
                let _ = self.ops.free_slab(buf);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct MockQuarantineOps {
        total_bytes: u64,
        allocated_bytes: AtomicU64,
        next_ptr: AtomicU64,
        fault_indices: HashSet<usize>,
        passes_seen: Mutex<Vec<u32>>,
    }

    impl MockQuarantineOps {
        fn new(total_mib: u64, fault_indices: impl IntoIterator<Item = usize>) -> Self {
            Self {
                total_bytes: total_mib * BYTES_PER_MIB,
                allocated_bytes: AtomicU64::new(0),
                next_ptr: AtomicU64::new(0x1000_0000),
                fault_indices: fault_indices.into_iter().collect(),
                passes_seen: Mutex::new(Vec::new()),
            }
        }
    }

    impl QuarantineOps for MockQuarantineOps {
        fn mem_info(&self) -> Result<(u64, u64), HalError> {
            let used = self.allocated_bytes.load(Ordering::SeqCst);
            Ok((self.total_bytes.saturating_sub(used), self.total_bytes))
        }

        fn alloc_slab(&self, bytes: usize) -> Result<DeviceBuf, HalError> {
            let used = self.allocated_bytes.load(Ordering::SeqCst);
            if used + (bytes as u64) > self.total_bytes {
                return Err(HalError::Oom("mock vram exhausted".into()));
            }
            self.allocated_bytes
                .fetch_add(bytes as u64, Ordering::SeqCst);
            let ptr = self.next_ptr.fetch_add(bytes as u64, Ordering::SeqCst);
            Ok(DeviceBuf { ptr, bytes })
        }

        fn free_slab(&self, buf: DeviceBuf) -> Result<(), HalError> {
            self.allocated_bytes
                .fetch_sub(buf.bytes as u64, Ordering::SeqCst);
            Ok(())
        }

        fn run_pass(&self, pass_index: u32, slabs: &[DeviceBuf]) -> Result<Vec<u32>, HalError> {
            self.passes_seen.lock().unwrap().push(pass_index);
            let mut flags = vec![0u32; slabs.len()];
            if pass_index == 2 {
                for &idx in &self.fault_indices {
                    if idx < flags.len() {
                        flags[idx] = 1;
                    }
                }
            }
            Ok(flags)
        }
    }

    #[test]
    fn retains_failing_slabs_and_frees_healthy_slabs() {
        let ops = MockQuarantineOps::new(4096, [3, 17]);
        let mgr = VramQuarantineManager::new(ops, "0000:09:00.0");
        let cfg = QuarantineConfig::default();

        let report = mgr.run_post_fault_check(&cfg).expect("quarantine ok");
        assert_eq!(report.passes, 4);
        assert_eq!(report.failed_slabs, vec![3, 17]);
        assert_eq!(report.quarantined_mib, 32);
        assert_eq!(mgr.held_slab_count(), 2);
        assert_eq!(mgr.quarantined_mib(), 32);
        assert_eq!(report.usable_vram_mib, 4096 - 32);

        mgr.release_all();
        assert_eq!(mgr.quarantined_mib(), 0);
        assert_eq!(mgr.held_slab_count(), 0);
    }

    #[test]
    fn retires_gpu_when_quarantine_exceeds_threshold() {
        // 4096 MiB GPU -> 10% cap = 409 MiB. 30 failing 16 MiB slabs = 480 MiB > 409 MiB.
        let ops = MockQuarantineOps::new(4096, 0..30);
        let mgr = VramQuarantineManager::new(ops, "0000:09:00.0");
        let cfg = QuarantineConfig::default();

        let err = mgr
            .run_post_fault_check(&cfg)
            .expect_err("must exceed threshold");
        assert!(matches!(err, HalError::VramQuarantineExceeded { .. }));
    }

    #[test]
    fn returns_oom_when_zero_slabs_can_be_allocated() {
        struct AlwaysOomOps;
        impl QuarantineOps for AlwaysOomOps {
            fn mem_info(&self) -> Result<(u64, u64), HalError> {
                Ok((4096 * BYTES_PER_MIB, 4096 * BYTES_PER_MIB))
            }
            fn alloc_slab(&self, _bytes: usize) -> Result<DeviceBuf, HalError> {
                Err(HalError::Oom("driver allocation failed".into()))
            }
            fn free_slab(&self, _buf: DeviceBuf) -> Result<(), HalError> {
                Ok(())
            }
            fn run_pass(&self, _pass_index: u32, _slabs: &[DeviceBuf]) -> Result<Vec<u32>, HalError> {
                panic!("run_pass must not be called when zero slabs were allocated");
            }
        }

        let mgr = VramQuarantineManager::new(AlwaysOomOps, "0000:09:00.0");
        let err = mgr
            .run_post_fault_check(&QuarantineConfig::default())
            .expect_err("0 allocated slabs must fail with Oom instead of succeeding");
        assert!(matches!(err, HalError::Oom(_)));
    }
}
