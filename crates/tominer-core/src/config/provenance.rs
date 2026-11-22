//! Per-field configuration source provenance tracking for `GET /config`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Origin layer from which a resolved configuration field obtained its effective value.
///
/// Precedence order: `Cli > Overlay > ConfigToml > Env > Default`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigSource {
    Cli,
    Overlay,
    ConfigToml,
    Env,
    Default,
}

/// Map of field names to their winning [`ConfigSource`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ConfigProvenance {
    sources: BTreeMap<String, ConfigSource>,
}

impl ConfigProvenance {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&mut self, field: impl Into<String>, source: ConfigSource) {
        self.sources.insert(field.into(), source);
    }

    pub fn get(&self, field: &str) -> Option<ConfigSource> {
        self.sources.get(field).copied()
    }

    pub fn as_map(&self) -> &BTreeMap<String, ConfigSource> {
        &self.sources
    }
}
