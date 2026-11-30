//! Shared API state, control-plane bridge trait, and request/response DTOs.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::Mutex;

use tominer_core::config::{
    ApiControlFlags, ConfigOverlay, OverlayFanSetting, OverlayGpuOc, ResolvedConfig,
};
use tominer_core::pause_mask::{bit_for_reason, reasons_from_bits, RigPauseTable, BIT_API};
use tominer_core::types::{
    DeviceVendor, GpuLifecycleState, PauseReason, PciBusId, RigRuntimeSnapshot,
};

use crate::ratelimit::{CooldownLimiter, ReconfigLimiter};

/// Default shared cooldown between `POST /control/pause` and `POST /control/resume`.
pub const PAUSE_COOLDOWN_SECS: u64 = 10;

/// Pause/resume cooldown; `TOMINER_PAUSE_COOLDOWN_MS` overrides it (iniaku: a supervising launcher
/// that hands the GPU to another algorithm on every block turn needs `0`).
fn pause_cooldown() -> Duration {
    std::env::var("TOMINER_PAUSE_COOLDOWN_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(Duration::from_secs(PAUSE_COOLDOWN_SECS))
}

/// Default cooldown between `POST /control/pool` switches.
pub const POOL_SWITCH_COOLDOWN_SECS: u64 = 5;

/// Default cooldown between mutating `/control/oc` (`PUT`/`PATCH`/`DELETE`) operations.
pub const OC_COOLDOWN_SECS: u64 = 5;

/// Relative pool switch direction for `POST /control/pool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolSwitchAction {
    Next,
    Prev,
}

/// Validated pool switch instruction sent to [`ControlBridge::switch_pool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PoolSwitchRequest {
    Index(usize),
    Action(PoolSwitchAction),
}

/// Response returned by `POST /control/pool`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolSwitchResponse {
    pub index: usize,
    pub url: String,
    pub changed: bool,
}

/// Per-GPU pause status returned by `GET /control/state`, `POST /control/pause`,
/// and `POST /control/resume`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuPauseStatus {
    pub id: u32,
    pub pci_bus_id: PciBusId,
    pub paused: bool,
    pub paused_by: Vec<PauseReason>,
}

/// Response returned by `GET /control/state`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlStateResponse {
    pub gpus: Vec<GpuPauseStatus>,
    pub pool_index: usize,
    pub pool_count: usize,
}

/// Fan control setting accepted by `PUT`/`PATCH /control/oc`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OcFanSetting {
    Fixed(u8),
    Auto {
        target_c: u8,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_pct: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_pct: Option<u8>,
    },
}

impl From<OcFanSetting> for OverlayFanSetting {
    fn from(value: OcFanSetting) -> Self {
        match value {
            OcFanSetting::Fixed(pct) => Self::Fixed(pct),
            OcFanSetting::Auto {
                target_c,
                min_pct,
                max_pct,
            } => Self::Auto {
                target_c: Some(target_c),
                min_pct,
                max_pct,
            },
        }
    }
}

/// Validated OC mutation payload accepted by `PUT`/`PATCH /control/oc` and `/control/oc/{gpu}`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OcMutationPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lcore: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lmem: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vddc_offset: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fan: Option<OcFanSetting>,
}

impl OcMutationPayload {
    /// Returns `true` when all optional fields are `None`.
    pub fn is_empty(&self) -> bool {
        self.core.is_none()
            && self.lcore.is_none()
            && self.mem.is_none()
            && self.lmem.is_none()
            && self.vddc_offset.is_none()
            && self.power.is_none()
            && self.fan.is_none()
    }

    /// Converts this payload into an [`OverlayGpuOc`] entry.
    pub fn into_overlay(self) -> OverlayGpuOc {
        OverlayGpuOc {
            core: self.core,
            lcore: self.lcore,
            mem: self.mem,
            lmem: self.lmem,
            vddc_offset: self.vddc_offset,
            power: self.power,
            fan: self.fan.map(Into::into),
        }
    }
}

/// Per-GPU OC state returned by `GET /control/oc` and `GET /control/oc/{gpu}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuOcStatus {
    pub id: u32,
    pub pci_bus_id: PciBusId,
    pub name: String,
    pub vendor: DeviceVendor,
    pub oc: OverlayGpuOc,
}

/// Response returned by `GET /control/oc`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcStateResponse {
    pub gpus: Vec<GpuOcStatus>,
}

/// Response returned by `PUT`/`PATCH`/`DELETE /control/oc` and `/control/oc/{gpu}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcApplyResponse {
    pub applied: Vec<u32>,
    pub skipped: Vec<u32>,
}

/// Errors returned by [`ControlBridge`] operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ControlError {
    #[error("unknown GPU id {id}")]
    UnknownGpu { id: u32 },
    #[error("pool index {index} out of range (0..{count})")]
    PoolIndexOutOfRange { index: usize, count: usize },
    #[error("no pools configured")]
    NoPoolsConfigured,
    #[error("control operation failed: {0}")]
    Internal(String),
}

/// Synchronous bridge between the HTTP API handlers and the miner supervisor/worker runtime.
pub trait ControlBridge: Send + Sync {
    /// Returns the current per-GPU pause status and active pool indices.
    fn control_state(&self) -> ControlStateResponse;

    /// Sets [`PauseReason::Api`] on all GPUs (`None`) or the specified GPU IDs (`Some`).
    fn pause_gpus(&self, gpus: Option<Vec<u32>>) -> Result<Vec<GpuPauseStatus>, ControlError>;

    /// Clears [`PauseReason::Api`] on all GPUs (`None`) or the specified GPU IDs (`Some`),
    /// never clearing [`PauseReason::Thermal`] or [`PauseReason::Schedule`].
    fn resume_gpus(&self, gpus: Option<Vec<u32>>) -> Result<Vec<GpuPauseStatus>, ControlError>;

    /// Switches the active pool and updates the shared `ArcSwap<RigRuntimeSnapshot>`
    /// synchronously BEFORE returning `Ok`.
    fn switch_pool(&self, req: PoolSwitchRequest) -> Result<PoolSwitchResponse, ControlError>;

    /// Signals the supervisor/worker runtime to drain and exit with code `73` (`EXIT_CONFIG_RELOAD`).
    fn trigger_config_reload_exit_73(&self);

    /// Validates a candidate [`ConfigOverlay`] semantically before `PUT /config` persists it
    /// to disk and triggers an `exit 73` reload. Returning `Err(msg)` rejects with `400 Bad Request`.
    fn validate_config_overlay(&self, _overlay: &ConfigOverlay) -> Result<(), String> {
        Ok(())
    }

    /// Returns per-GPU live OC overrides (`None` targets all GPUs).
    fn get_oc(&self, _gpu: Option<u32>) -> Result<Vec<GpuOcStatus>, ControlError> {
        Err(ControlError::Internal(
            "OC control is not supported by this bridge".to_string(),
        ))
    }

    /// Applies (`merge = false` for `PUT`, `merge = true` for `PATCH`) live OC settings
    /// to all GPUs (`None`) or a specific GPU ID (`Some`).
    fn apply_oc(
        &self,
        _gpu: Option<u32>,
        _payload: OcMutationPayload,
        _merge: bool,
    ) -> Result<OcApplyResponse, ControlError> {
        Err(ControlError::Internal(
            "OC control is not supported by this bridge".to_string(),
        ))
    }

    /// Resets live OC settings for all GPUs (`None`) or a specific GPU ID (`Some`).
    fn reset_oc(&self, _gpu: Option<u32>) -> Result<OcApplyResponse, ControlError> {
        Err(ControlError::Internal(
            "OC control is not supported by this bridge".to_string(),
        ))
    }
}

type PoolSwitchCallback = Arc<dyn Fn(PoolSwitchResponse) + Send + Sync>;
type ReloadCallback = Arc<dyn Fn() + Send + Sync>;

/// Semantic validator callback invoked by `PUT /config` before persisting `config.overlay.json`.
pub type ConfigValidatorCallback =
    Arc<dyn Fn(&ConfigOverlay) -> Result<(), String> + Send + Sync>;

/// Hardware OC apply callback receiving `(gpu_id, pci_bus_id, effective_overlay_oc)` entries.
pub type OcApplyCallback = Arc<
    dyn Fn(&[(u32, PciBusId, OverlayGpuOc)]) -> Result<OcApplyResponse, ControlError>
        + Send
        + Sync,
>;

/// Hardware OC reset callback receiving `(gpu_id, pci_bus_id)` entries.
pub type OcResetCallback =
    Arc<dyn Fn(&[(u32, PciBusId)]) -> Result<OcApplyResponse, ControlError> + Send + Sync>;

/// In-memory [`ControlBridge`] implementation backed by `Arc<ArcSwap<RigRuntimeSnapshot>>`
/// and optional [`RigPauseTable`] + supervisor/hardware hooks.
pub struct DefaultControlBridge {
    snapshot: Arc<ArcSwap<RigRuntimeSnapshot>>,
    pause_table: Option<Arc<RigPauseTable>>,
    on_pool_switch: Option<PoolSwitchCallback>,
    on_reload_exit_73: Option<ReloadCallback>,
    config_validator: Option<ConfigValidatorCallback>,
    oc_callbacks: StdMutex<Option<(OcApplyCallback, OcResetCallback)>>,
    oc_overrides: StdMutex<BTreeMap<u32, OverlayGpuOc>>,
}

impl DefaultControlBridge {
    /// Creates a bridge operating directly on `snapshot`.
    pub fn new(snapshot: Arc<ArcSwap<RigRuntimeSnapshot>>) -> Self {
        Self {
            snapshot,
            pause_table: None,
            on_pool_switch: None,
            on_reload_exit_73: None,
            config_validator: None,
            oc_callbacks: StdMutex::new(None),
            oc_overrides: StdMutex::new(BTreeMap::new()),
        }
    }

    /// Attaches a shared [`RigPauseTable`] as the authoritative pause bitmask store.
    pub fn with_pause_table(mut self, pause_table: Arc<RigPauseTable>) -> Self {
        self.pause_table = Some(pause_table);
        self
    }

    /// Attaches a callback invoked after [`Self::switch_pool`] updates `snapshot`.
    pub fn with_on_pool_switch<F>(mut self, cb: F) -> Self
    where
        F: Fn(PoolSwitchResponse) + Send + Sync + 'static,
    {
        self.on_pool_switch = Some(Arc::new(cb));
        self
    }

    /// Attaches a callback invoked by [`Self::trigger_config_reload_exit_73`].
    pub fn with_on_reload_exit_73<F>(mut self, cb: F) -> Self
    where
        F: Fn() + Send + Sync + 'static,
    {
        self.on_reload_exit_73 = Some(Arc::new(cb));
        self
    }

    /// Attaches a semantic config overlay validator invoked by `PUT /config` before persisting.
    pub fn with_config_validator<F>(mut self, validator: F) -> Self
    where
        F: Fn(&ConfigOverlay) -> Result<(), String> + Send + Sync + 'static,
    {
        self.config_validator = Some(Arc::new(validator));
        self
    }

    /// Attaches live hardware OC `apply` and `reset` callbacks at construction time.
    pub fn with_oc_callbacks<A, R>(self, on_apply: A, on_reset: R) -> Self
    where
        A: Fn(&[(u32, PciBusId, OverlayGpuOc)]) -> Result<OcApplyResponse, ControlError>
            + Send
            + Sync
            + 'static,
        R: Fn(&[(u32, PciBusId)]) -> Result<OcApplyResponse, ControlError> + Send + Sync + 'static,
    {
        self.set_oc_callbacks(on_apply, on_reset);
        self
    }

    /// Installs or replaces live hardware OC `apply` and `reset` callbacks on a shared bridge.
    pub fn set_oc_callbacks<A, R>(&self, on_apply: A, on_reset: R)
    where
        A: Fn(&[(u32, PciBusId, OverlayGpuOc)]) -> Result<OcApplyResponse, ControlError>
            + Send
            + Sync
            + 'static,
        R: Fn(&[(u32, PciBusId)]) -> Result<OcApplyResponse, ControlError> + Send + Sync + 'static,
    {
        if let Ok(mut guard) = self.oc_callbacks.lock() {
            *guard = Some((Arc::new(on_apply), Arc::new(on_reset)));
        }
    }

    /// Seeds initial per-GPU OC state (e.g. from resolved presets/CLI/overlay at startup)
    /// so `GET /control/oc` accurately reflects active OC settings.
    pub fn seed_oc_map(&self, initial: BTreeMap<u32, OverlayGpuOc>) {
        if let Ok(mut guard) = self.oc_overrides.lock() {
            *guard = initial;
        }
    }

    /// Builder variant of [`Self::seed_oc_map`].
    pub fn with_seed_oc_map(self, initial: BTreeMap<u32, OverlayGpuOc>) -> Self {
        self.seed_oc_map(initial);
        self
    }

    fn update_api_pause(
        &self,
        gpus: Option<Vec<u32>>,
        pause: bool,
    ) -> Result<Vec<GpuPauseStatus>, ControlError> {
        let cur = self.snapshot.load();
        if let Some(ref ids) = gpus {
            for &id in ids {
                if !cur.gpus.iter().any(|g| g.id == id) {
                    return Err(ControlError::UnknownGpu { id });
                }
            }
        }

        let target_ids = gpus.as_deref();

        // Update authoritative pause table once outside rcu retry loop when attached.
        if let Some(ref table) = self.pause_table {
            for (idx, gpu) in cur.gpus.iter().enumerate() {
                if is_targeted(gpu.id, target_ids) {
                    if let Some(mask) = table
                        .get_by_pci(&gpu.pci_bus_id)
                        .or_else(|| table.get_by_index(idx))
                    {
                        if pause {
                            mask.set(PauseReason::Api);
                        } else {
                            mask.clear(PauseReason::Api);
                        }
                    }
                }
            }
        }

        let updated = self.snapshot.rcu(|snap| {
            let mut next = (**snap).clone();
            for (idx, gpu) in next.gpus.iter_mut().enumerate() {
                if !is_targeted(gpu.id, target_ids) {
                    continue;
                }

                let reasons = if let Some(ref table) = self.pause_table {
                    table
                        .get_by_pci(&gpu.pci_bus_id)
                        .or_else(|| table.get_by_index(idx))
                        .map(|m| m.active_reasons())
                        .unwrap_or_else(|| gpu.paused_by.clone())
                } else {
                    let mut bits: u8 = gpu
                        .paused_by
                        .iter()
                        .fold(0u8, |acc, &r| acc | bit_for_reason(r));
                    if pause {
                        bits |= BIT_API;
                    } else {
                        bits &= !BIT_API;
                    }
                    reasons_from_bits(bits)
                };

                gpu.paused_by = reasons;
                if gpu.paused_by.is_empty() {
                    if gpu.status == GpuLifecycleState::Paused {
                        gpu.status = GpuLifecycleState::Mining;
                    }
                } else if gpu.status == GpuLifecycleState::Mining {
                    gpu.status = GpuLifecycleState::Paused;
                }
            }
            next
        });

        let _ = updated;
        let latest = self.snapshot.load();
        let statuses = latest
            .gpus
            .iter()
            .filter(|g| is_targeted(g.id, target_ids))
            .map(|g| GpuPauseStatus {
                id: g.id,
                pci_bus_id: g.pci_bus_id.clone(),
                paused: !g.paused_by.is_empty(),
                paused_by: g.paused_by.clone(),
            })
            .collect();
        Ok(statuses)
    }
}

impl ControlBridge for DefaultControlBridge {
    fn control_state(&self) -> ControlStateResponse {
        let snap = self.snapshot.load();
        let gpus = snap
            .gpus
            .iter()
            .enumerate()
            .map(|(idx, g)| {
                let paused_by = if let Some(ref table) = self.pause_table {
                    table
                        .get_by_pci(&g.pci_bus_id)
                        .or_else(|| table.get_by_index(idx))
                        .map(|m| m.active_reasons())
                        .unwrap_or_else(|| g.paused_by.clone())
                } else {
                    g.paused_by.clone()
                };
                GpuPauseStatus {
                    id: g.id,
                    pci_bus_id: g.pci_bus_id.clone(),
                    paused: !paused_by.is_empty(),
                    paused_by,
                }
            })
            .collect();

        ControlStateResponse {
            gpus,
            pool_index: snap.pool.index,
            pool_count: snap.pool.pools.len(),
        }
    }

    fn pause_gpus(&self, gpus: Option<Vec<u32>>) -> Result<Vec<GpuPauseStatus>, ControlError> {
        self.update_api_pause(gpus, true)
    }

    fn resume_gpus(&self, gpus: Option<Vec<u32>>) -> Result<Vec<GpuPauseStatus>, ControlError> {
        self.update_api_pause(gpus, false)
    }

    fn switch_pool(&self, req: PoolSwitchRequest) -> Result<PoolSwitchResponse, ControlError> {
        let cur = self.snapshot.load();
        let count = cur.pool.pools.len();
        if count == 0 {
            return Err(ControlError::NoPoolsConfigured);
        }
        if let PoolSwitchRequest::Index(idx) = req {
            if idx >= count {
                return Err(ControlError::PoolIndexOutOfRange { index: idx, count });
            }
        }

        let mut prev_index = cur.pool.index;
        let new_snap = self.snapshot.rcu(|snap| {
            let mut next = (**snap).clone();
            let len = next.pool.pools.len();
            if len == 0 {
                return next;
            }
            prev_index = next.pool.index;
            let target = match req {
                PoolSwitchRequest::Index(i) => i.min(len - 1),
                PoolSwitchRequest::Action(PoolSwitchAction::Next) => (prev_index + 1) % len,
                PoolSwitchRequest::Action(PoolSwitchAction::Prev) => (prev_index + len - 1) % len,
            };
            next.pool.index = target;
            next.pool.url = next.pool.pools[target].clone();
            next
        });

        let _ = new_snap;
        let latest = self.snapshot.load();
        let resp = PoolSwitchResponse {
            index: latest.pool.index,
            url: latest.pool.url.clone(),
            changed: latest.pool.index != prev_index,
        };

        if let Some(ref cb) = self.on_pool_switch {
            cb(resp.clone());
        }
        Ok(resp)
    }

    fn trigger_config_reload_exit_73(&self) {
        if let Some(ref cb) = self.on_reload_exit_73 {
            cb();
        }
    }

    fn validate_config_overlay(&self, overlay: &ConfigOverlay) -> Result<(), String> {
        if let Some(ref validator) = self.config_validator {
            validator(overlay)
        } else {
            Ok(())
        }
    }

    fn get_oc(&self, gpu: Option<u32>) -> Result<Vec<GpuOcStatus>, ControlError> {
        let snap = self.snapshot.load();
        if let Some(id) = gpu {
            if !snap.gpus.iter().any(|g| g.id == id) {
                return Err(ControlError::UnknownGpu { id });
            }
        }
        let guard = self
            .oc_overrides
            .lock()
            .map_err(|_| ControlError::Internal("OC state lock poisoned".to_string()))?;

        let statuses = snap
            .gpus
            .iter()
            .filter(|g| gpu.is_none_or(|id| g.id == id))
            .map(|g| GpuOcStatus {
                id: g.id,
                pci_bus_id: g.pci_bus_id.clone(),
                name: g.name.clone(),
                vendor: g.vendor,
                oc: guard.get(&g.id).cloned().unwrap_or_default(),
            })
            .collect();
        Ok(statuses)
    }

    fn apply_oc(
        &self,
        gpu: Option<u32>,
        payload: OcMutationPayload,
        merge: bool,
    ) -> Result<OcApplyResponse, ControlError> {
        let snap = self.snapshot.load();
        if let Some(id) = gpu {
            if !snap.gpus.iter().any(|g| g.id == id) {
                return Err(ControlError::UnknownGpu { id });
            }
        }

        let incoming = payload.into_overlay();
        let apply_cb = self
            .oc_callbacks
            .lock()
            .map_err(|_| ControlError::Internal("OC callback lock poisoned".to_string()))?
            .as_ref()
            .map(|(apply, _)| Arc::clone(apply));

        if let Some(cb) = apply_cb {
            // Compute per-GPU candidate OC state, then release `oc_overrides` lock before
            // invoking hardware/IPC callbacks.
            let candidates: Vec<(u32, PciBusId, OverlayGpuOc)> = {
                let guard = self
                    .oc_overrides
                    .lock()
                    .map_err(|_| ControlError::Internal("OC state lock poisoned".to_string()))?;
                snap.gpus
                    .iter()
                    .filter(|g| gpu.is_none_or(|id| g.id == id))
                    .map(|g| {
                        let effective = if merge {
                            let mut next = guard.get(&g.id).cloned().unwrap_or_default();
                            merge_overlay_oc(&mut next, &incoming);
                            next
                        } else {
                            incoming.clone()
                        };
                        (g.id, g.pci_bus_id.clone(), effective)
                    })
                    .collect()
            };

            let resp = cb(&candidates)?;

            if !resp.applied.is_empty() {
                let mut guard = self
                    .oc_overrides
                    .lock()
                    .map_err(|_| ControlError::Internal("OC state lock poisoned".to_string()))?;
                for (id, _pci, effective) in candidates {
                    if resp.applied.contains(&id) {
                        guard.insert(id, effective);
                    }
                }
            }
            return Ok(resp);
        }

        let mut guard = self
            .oc_overrides
            .lock()
            .map_err(|_| ControlError::Internal("OC state lock poisoned".to_string()))?;

        let mut applied = Vec::new();
        for g in &snap.gpus {
            if gpu.is_some_and(|id| g.id != id) {
                continue;
            }
            if merge {
                let entry = guard.entry(g.id).or_default();
                merge_overlay_oc(entry, &incoming);
            } else {
                guard.insert(g.id, incoming.clone());
            }
            applied.push(g.id);
        }

        Ok(OcApplyResponse {
            applied,
            skipped: Vec::new(),
        })
    }

    fn reset_oc(&self, gpu: Option<u32>) -> Result<OcApplyResponse, ControlError> {
        let snap = self.snapshot.load();
        if let Some(id) = gpu {
            if !snap.gpus.iter().any(|g| g.id == id) {
                return Err(ControlError::UnknownGpu { id });
            }
        }

        let reset_cb = self
            .oc_callbacks
            .lock()
            .map_err(|_| ControlError::Internal("OC callback lock poisoned".to_string()))?
            .as_ref()
            .map(|(_, reset)| Arc::clone(reset));

        if let Some(cb) = reset_cb {
            let targets: Vec<(u32, PciBusId)> = snap
                .gpus
                .iter()
                .filter(|g| gpu.is_none_or(|id| g.id == id))
                .map(|g| (g.id, g.pci_bus_id.clone()))
                .collect();

            let resp = cb(&targets)?;

            if !resp.applied.is_empty() {
                let mut guard = self
                    .oc_overrides
                    .lock()
                    .map_err(|_| ControlError::Internal("OC state lock poisoned".to_string()))?;
                for &id in &resp.applied {
                    guard.remove(&id);
                }
            }
            return Ok(resp);
        }

        let mut guard = self
            .oc_overrides
            .lock()
            .map_err(|_| ControlError::Internal("OC state lock poisoned".to_string()))?;

        let mut applied = Vec::new();
        for g in &snap.gpus {
            if gpu.is_some_and(|id| g.id != id) {
                continue;
            }
            guard.remove(&g.id);
            applied.push(g.id);
        }

        Ok(OcApplyResponse {
            applied,
            skipped: Vec::new(),
        })
    }
}

fn merge_overlay_oc(dst: &mut OverlayGpuOc, src: &OverlayGpuOc) {
    if src.core.is_some() {
        dst.core = src.core;
    }
    if src.lcore.is_some() {
        dst.lcore = src.lcore;
    }
    if src.mem.is_some() {
        dst.mem = src.mem;
    }
    if src.lmem.is_some() {
        dst.lmem = src.lmem;
    }
    if src.vddc_offset.is_some() {
        dst.vddc_offset = src.vddc_offset;
    }
    if src.power.is_some() {
        dst.power = src.power.clone();
    }
    if src.fan.is_some() {
        dst.fan = src.fan.clone();
    }
}

fn is_targeted(gpu_id: u32, target_ids: Option<&[u32]>) -> bool {
    match target_ids {
        None => true,
        Some(ids) => ids.contains(&gpu_id),
    }
}

/// Shared state injected into every Axum route and middleware layer.
pub struct ApiState {
    pub snapshot: Arc<ArcSwap<RigRuntimeSnapshot>>,
    pub config: Arc<ResolvedConfig>,
    pub api_key: Option<String>,
    pub api_control: ApiControlFlags,
    pub state_dir: PathBuf,
    pub control: Arc<dyn ControlBridge>,
    pub config_validator: Option<ConfigValidatorCallback>,
    pub pause_limiter: Arc<CooldownLimiter>,
    pub pool_limiter: Arc<CooldownLimiter>,
    pub oc_limiter: Arc<CooldownLimiter>,
    pub reconfig_tracker: Arc<Mutex<ReconfigLimiter>>,
    pub overlay_lock: Arc<Mutex<()>>,
    pub version: String,
}

impl ApiState {
    /// Builds [`ApiState`] from a [`ResolvedConfig`] and runtime dependencies.
    pub fn new(
        snapshot: Arc<ArcSwap<RigRuntimeSnapshot>>,
        config: Arc<ResolvedConfig>,
        control: Arc<dyn ControlBridge>,
        version: impl Into<String>,
        reconfig_count: u32,
        reconfig_last_ago_secs: Option<u64>,
    ) -> Self {
        let api_key = config.api_key.clone().filter(|k| !k.is_empty());
        let api_control = config.api_control;
        let state_dir = config.state_dir.clone();

        Self {
            snapshot,
            config,
            api_key,
            api_control,
            state_dir,
            control,
            config_validator: None,
            pause_limiter: Arc::new(CooldownLimiter::new(pause_cooldown())),
            pool_limiter: Arc::new(CooldownLimiter::new(Duration::from_secs(
                POOL_SWITCH_COOLDOWN_SECS,
            ))),
            oc_limiter: Arc::new(CooldownLimiter::new(Duration::from_secs(
                OC_COOLDOWN_SECS,
            ))),
            reconfig_tracker: Arc::new(Mutex::new(ReconfigLimiter::from_supervisor(
                reconfig_count,
                reconfig_last_ago_secs,
            ))),
            overlay_lock: Arc::new(Mutex::new(())),
            version: version.into(),
        }
    }

    /// Attaches an optional semantic validator called by `PUT /config` before persisting
    /// `config.overlay.json`.
    pub fn with_config_validator<F>(mut self, validator: F) -> Self
    where
        F: Fn(&ConfigOverlay) -> Result<(), String> + Send + Sync + 'static,
    {
        self.config_validator = Some(Arc::new(validator));
        self
    }

    /// Overrides the `/control/oc` mutation cooldown duration (primarily for tests).
    pub fn with_oc_cooldown(mut self, cooldown: Duration) -> Self {
        self.oc_limiter = Arc::new(CooldownLimiter::new(cooldown));
        self
    }
}
