//! Progressive non-repeating operator hint engine (`5m`, `15m`, `35m`, `75m` ramp).
//!
//! Disabled when `--no-tips` / `TOMINER_NO_TIPS=1`, and filters out hints for
//! features already configured by the operator.

use tominer_core::config::ResolvedConfig;

/// Progressive emission thresholds in seconds (`5m`, `15m`, `35m`, `75m`).
pub const TIP_INTERVALS_SECS: [u64; 4] = [5 * 60, 15 * 60, 35 * 60, 75 * 60];

/// Identifier for each operator hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TipId {
    LockedMemClock,
    TuneProfile,
    ApiAuth,
    IsolateGpus,
}

#[derive(Debug, Clone, Copy)]
struct TipEntry {
    id: TipId,
    message: &'static str,
}

const ALL_TIPS: [TipEntry; 4] = [
    TipEntry {
        id: TipId::LockedMemClock,
        message: "Tip: PearlHash is compute-bound; locking memory clock (`--gpu-lmem 405` or `--oc-profile eco`) can cut power draw with minimal hashrate loss.",
    },
    TipEntry {
        id: TipId::TuneProfile,
        message: "Tip: Run `tominer tune --device 0 --loss 3` to automatically find the optimal efficiency profile for your GPU.",
    },
    TipEntry {
        id: TipId::ApiAuth,
        message: "Tip: Set `--api-key <secret>` (and `--api-control pause,pool`) to enable authenticated remote control on `:4068`.",
    },
    TipEntry {
        id: TipId::IsolateGpus,
        message: "Tip: Multi-GPU rigs can pass `--isolate-gpus` so a fault on one GPU restarts only that GPU without interrupting siblings.",
    },
];

/// Configuration context used to filter out already-configured hints.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TipContext {
    pub no_tips: bool,
    pub has_lmem_or_oc: bool,
    pub has_tune_or_profile: bool,
    pub has_api_key: bool,
    pub isolate_gpus: bool,
}

impl TipContext {
    /// Derives tip filtering context from [`ResolvedConfig`].
    pub fn from_resolved(cfg: &ResolvedConfig) -> Self {
        Self {
            no_tips: cfg.no_tips,
            has_lmem_or_oc: cfg.gpu_lmem.is_some() || cfg.oc_profile.is_some(),
            has_tune_or_profile: cfg.oc_profile.is_some() || cfg.oc_config.is_some(),
            has_api_key: cfg.api_key.is_some(),
            isolate_gpus: cfg.isolate_gpus,
        }
    }

    fn should_include(&self, id: TipId) -> bool {
        if self.no_tips {
            return false;
        }
        match id {
            TipId::LockedMemClock => !self.has_lmem_or_oc,
            TipId::TuneProfile => !self.has_tune_or_profile,
            TipId::ApiAuth => !self.has_api_key,
            TipId::IsolateGpus => !self.isolate_gpus,
        }
    }
}

/// Progressive, non-repeating operator hint state machine.
#[derive(Debug, Clone)]
pub struct TipsEngine {
    queue: Vec<TipEntry>,
    next_idx: usize,
}

impl TipsEngine {
    /// Constructs a filtered tip queue from `ctx`.
    pub fn new(ctx: &TipContext) -> Self {
        let queue = ALL_TIPS
            .iter()
            .copied()
            .filter(|entry| ctx.should_include(entry.id))
            .collect();
        Self { queue, next_idx: 0 }
    }

    /// Constructs a [`TipsEngine`] directly from [`ResolvedConfig`].
    pub fn from_resolved(cfg: &ResolvedConfig) -> Self {
        Self::new(&TipContext::from_resolved(cfg))
    }

    /// Returns `true` if at least one unemitted tip remains.
    #[cfg(test)]
    pub fn has_pending(&self) -> bool {
        self.next_idx < self.queue.len()
    }

    /// Returns the number of remaining unemitted tips.
    #[cfg(test)]
    pub fn remaining(&self) -> usize {
        self.queue.len().saturating_sub(self.next_idx)
    }

    /// Polls at `uptime_secs`, returning at most one newly due tip without repeating.
    pub fn poll(&mut self, uptime_secs: u64) -> Option<&'static str> {
        let entry = self.queue.get(self.next_idx)?;
        let due_secs = TIP_INTERVALS_SECS
            .get(self.next_idx)
            .copied()
            .unwrap_or(u64::MAX);
        if uptime_secs < due_secs {
            return None;
        }
        self.next_idx += 1;
        Some(entry.message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_tips_disables_all_hints() {
        let ctx = TipContext {
            no_tips: true,
            ..Default::default()
        };
        let mut engine = TipsEngine::new(&ctx);
        assert!(!engine.has_pending());
        assert_eq!(engine.remaining(), 0);
        assert_eq!(engine.poll(10_000), None);
    }

    #[test]
    fn filters_already_configured_features() {
        let ctx = TipContext {
            no_tips: false,
            has_lmem_or_oc: true,
            has_tune_or_profile: false,
            has_api_key: true,
            isolate_gpus: true,
        };
        let mut engine = TipsEngine::new(&ctx);
        assert_eq!(engine.remaining(), 1);
        assert_eq!(engine.poll(299), None);
        let msg = engine.poll(300).expect("only TuneProfile tip should remain");
        assert!(msg.contains("tominer tune"));
        assert_eq!(engine.poll(10_000), None);
    }

    #[test]
    fn progressive_ramp_5m_15m_35m_75m_non_repeating() {
        let mut engine = TipsEngine::new(&TipContext::default());
        assert_eq!(engine.remaining(), 4);

        assert_eq!(engine.poll(299), None);
        let t1 = engine.poll(300).expect("5m tip");
        assert_eq!(engine.poll(301), None, "must not repeat before 15m");

        assert_eq!(engine.poll(899), None);
        let t2 = engine.poll(900).expect("15m tip");
        assert_ne!(t1, t2);

        assert_eq!(engine.poll(2099), None);
        let t3 = engine.poll(2100).expect("35m tip");
        assert_ne!(t2, t3);

        assert_eq!(engine.poll(4499), None);
        let t4 = engine.poll(4500).expect("75m tip");
        assert_ne!(t3, t4);

        assert!(!engine.has_pending());
        assert_eq!(engine.poll(99_999), None);
    }
}
