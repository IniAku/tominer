//! Atomic `0600` persistence for `config.overlay.json` written by `PUT /config` and `/control/oc`.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use crate::config::ConfigError;

/// Canonical filename for the API-managed overlay inside `--state-dir`.
pub const OVERLAY_FILENAME: &str = "config.overlay.json";

/// Schema version for [`ConfigOverlay`].
pub const OVERLAY_SCHEMA_VERSION: u32 = 1;

/// Pool/identity overrides stored in `config.overlay.json`'s `config` section.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayConfigSection {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pools: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub password: Option<String>,
}

/// Fan control override stored inside an OC overlay entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OverlayFanSetting {
    Fixed(u8),
    Auto {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_c: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_pct: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_pct: Option<u8>,
    },
}

/// Per-GPU live OC overrides stored in `config.overlay.json`'s `oc` section.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayGpuOc {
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
    pub fan: Option<OverlayFanSetting>,
}

/// Persistent `config.overlay.json` document (mode `0600`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigOverlay {
    pub version: u32,
    pub written_at: String,
    pub by: String,
    #[serde(default)]
    pub config: Option<OverlayConfigSection>,
    #[serde(default)]
    pub oc: Option<BTreeMap<String, OverlayGpuOc>>,
}

impl ConfigOverlay {
    /// Creates a new v1 overlay stamped with the current UTC RFC 3339 timestamp.
    pub fn new(
        by: impl Into<String>,
        config: Option<OverlayConfigSection>,
        oc: Option<BTreeMap<String, OverlayGpuOc>>,
    ) -> Self {
        let written_at = OffsetDateTime::now_utc()
            .format(&Rfc3339)
            .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string());
        Self {
            version: OVERLAY_SCHEMA_VERSION,
            written_at,
            by: by.into(),
            config,
            oc,
        }
    }
}

/// Returns `<state_dir>/config.overlay.json`.
pub fn overlay_path(state_dir: &Path) -> PathBuf {
    state_dir.join(OVERLAY_FILENAME)
}

/// Atomically writes `config.overlay.json` with mode `0600`, `sync_all()`, and `rename()`.
pub fn write_overlay_atomic(
    state_dir: &Path,
    overlay: &ConfigOverlay,
) -> Result<PathBuf, ConfigError> {
    if overlay.version != OVERLAY_SCHEMA_VERSION {
        return Err(ConfigError::OverlayParse {
            path: overlay_path(state_dir),
            detail: format!(
                "unsupported overlay version {} (expected {OVERLAY_SCHEMA_VERSION})",
                overlay.version
            ),
        });
    }

    fs::create_dir_all(state_dir).map_err(|e| ConfigError::OverlayIo {
        path: state_dir.to_path_buf(),
        detail: e.to_string(),
    })?;

    let final_path = overlay_path(state_dir);
    let rand_suffix: u64 = rand::random();
    let tmp_name = format!(
        "{OVERLAY_FILENAME}.tmp.{}.{rand_suffix:016x}",
        std::process::id()
    );
    let tmp_path = state_dir.join(tmp_name);

    let serialized = serde_json::to_vec_pretty(overlay).map_err(|e| ConfigError::OverlayParse {
        path: final_path.clone(),
        detail: e.to_string(),
    })?;

    let write_res = (|| -> std::io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(&serialized)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(ConfigError::OverlayIo {
            path: final_path,
            detail: err.to_string(),
        });
    }

    Ok(final_path)
}

/// Loads `<state_dir>/config.overlay.json` if present.
pub fn load_overlay(state_dir: &Path) -> Result<Option<ConfigOverlay>, ConfigError> {
    let path = overlay_path(state_dir);
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(ConfigError::OverlayIo {
                path,
                detail: e.to_string(),
            })
        }
    };

    let overlay: ConfigOverlay =
        serde_json::from_str(&raw).map_err(|e| ConfigError::OverlayParse {
            path: path.clone(),
            detail: e.to_string(),
        })?;

    if overlay.version != OVERLAY_SCHEMA_VERSION {
        return Err(ConfigError::OverlayParse {
            path,
            detail: format!(
                "unsupported overlay version {} (expected {OVERLAY_SCHEMA_VERSION})",
                overlay.version
            ),
        });
    }

    Ok(Some(overlay))
}

/// Deletes `<state_dir>/config.overlay.json`. Returns `Ok(true)` if removed, `Ok(false)` if absent.
pub fn delete_overlay(state_dir: &Path) -> Result<bool, ConfigError> {
    let path = overlay_path(state_dir);
    match fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(ConfigError::OverlayIo {
            path,
            detail: e.to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_overlay_write_load_delete_and_0600_mode() {
        let dir = tempfile::tempdir().unwrap();
        let overlay = ConfigOverlay::new(
            "127.0.0.1",
            Some(OverlayConfigSection {
                pools: Some(vec!["stratum+tcp://127.0.0.1:3333".into()]),
                user: Some("prl1qtest".into()),
                worker: Some("rig01".into()),
                password: None,
            }),
            None,
        );

        let path = write_overlay_atomic(dir.path(), &overlay).unwrap();
        assert!(path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let loaded = load_overlay(dir.path()).unwrap().unwrap();
        assert_eq!(loaded, overlay);

        assert!(delete_overlay(dir.path()).unwrap());
        assert!(!delete_overlay(dir.path()).unwrap());
        assert!(load_overlay(dir.path()).unwrap().is_none());
    }
}
