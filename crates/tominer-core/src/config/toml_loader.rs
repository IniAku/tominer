//! `config.toml` schema loader, discovery, and deterministic `init-config` renderer.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::ConfigError;

/// Supported `config.toml` schema version.
pub const TOML_SCHEMA_VERSION: u32 = 1;

/// Top-level `config.toml` document.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlConfig {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub pool: TomlPoolConfig,
    #[serde(default)]
    pub network: TomlNetworkConfig,
    #[serde(default)]
    pub api: TomlApiConfig,
    #[serde(default)]
    pub tuning: TomlTuningConfig,
    #[serde(default)]
    pub gpu: Vec<TomlGpuConfig>,
}

const fn default_schema_version() -> u32 {
    TOML_SCHEMA_VERSION
}

/// `[pool]` table in `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlPoolConfig {
    pub urls: Option<Vec<String>>,
    pub user: Option<String>,
    pub worker: Option<String>,
    pub password: Option<String>,
    pub legacy_auth: Option<bool>,
    pub job_timeout_secs: Option<u64>,
    pub keepalive: Option<bool>,
    pub send_stales: Option<bool>,
    pub give_up_limit: Option<u32>,
    pub retry_time: Option<String>,
    pub main_pool_reconnect: Option<String>,
    pub report_stats: Option<bool>,
    pub max_rejects: Option<u32>,
    pub max_difficulty: Option<f64>,
    pub diff_factor: Option<f64>,
}

/// `[network]` table in `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlNetworkConfig {
    pub dns_over_https: Option<String>,
    pub doh_urls: Option<Vec<String>>,
    pub proxy: Option<String>,
    pub proxy_user: Option<String>,
    pub proxy_pass: Option<String>,
    pub proxy_dns: Option<String>,
}

/// `[api]` table in `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlApiConfig {
    pub bind: Option<String>,
    pub key: Option<String>,
    pub control: Option<Vec<String>>,
    pub state_dir: Option<PathBuf>,
    pub stats_html: Option<bool>,
}

/// `[tuning.logging]` table in `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlLoggingConfig {
    pub level: Option<String>,
    pub format: Option<String>,
    pub file: Option<PathBuf>,
    pub append: Option<bool>,
    pub max_size_mb: Option<u32>,
    pub max_files: Option<u32>,
    pub rotation: Option<String>,
    pub no_tips: Option<bool>,
    pub no_color: Option<bool>,
}

/// `[tuning]` table in `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlTuningConfig {
    pub devices: Option<String>,
    pub disable_gpu_amd: Option<bool>,
    pub disable_gpu_nvidia: Option<bool>,
    pub isolate_gpus: Option<bool>,
    pub enable_workers_ramp_up: Option<bool>,
    pub dry_run: Option<bool>,
    pub status_interval_secs: Option<u64>,
    pub timezone: Option<String>,
    pub oc_profile: Option<String>,
    pub oc_config: Option<PathBuf>,
    pub oc_dry_run: Option<bool>,
    pub oc_helper_socket: Option<PathBuf>,
    pub gpu_core_delay_secs: Option<u64>,
    pub gpu_reset_oc: Option<bool>,
    pub tune_loss_pct: Option<f64>,
    pub strict_thermals: Option<bool>,
    pub shutdown_temperature_c: Option<u8>,
    pub gpu_sensors_disable: Option<bool>,
    pub startup_script: Option<PathBuf>,
    pub reboot_script: Option<PathBuf>,
    pub watchdog_script: Option<PathBuf>,
    pub vram_budget_mib: Option<u64>,
    pub devices_pci: Option<Vec<String>>,
    pub no_reset_on_exit: Option<bool>,
    pub iter_profile: Option<bool>,
    pub force_mclock_810: Option<bool>,
    #[serde(default)]
    pub logging: TomlLoggingConfig,
}

/// `[[gpu]]` per-card override table in `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TomlGpuConfig {
    pub id: Option<u32>,
    pub pci_bus_id: Option<String>,
    pub oc_profile: Option<String>,
    pub lcore_mhz: Option<u32>,
    pub lmem_mhz: Option<u32>,
    pub core_offset_mhz: Option<i32>,
    pub mem_offset_mhz: Option<i32>,
    pub vddc_offset_mv: Option<i32>,
    pub power_limit: Option<String>,
    pub fan_pct: Option<u8>,
    pub fan_target_c: Option<u8>,
    pub fan_min_pct: Option<u8>,
    pub fan_max_pct: Option<u8>,
    pub temp_stop_c: Option<u8>,
    pub temp_start_c: Option<u8>,
    pub schedule: Option<String>,
}

/// Loads and validates a `config.toml` file from disk.
pub fn load_toml_file(path: &Path) -> Result<TomlConfig, ConfigError> {
    let raw = fs::read_to_string(path).map_err(|e| ConfigError::TomlIo {
        path: path.to_path_buf(),
        detail: e.to_string(),
    })?;

    let cfg: TomlConfig = toml::from_str(&raw).map_err(|e| ConfigError::TomlParse {
        path: path.to_path_buf(),
        detail: e.to_string(),
    })?;

    if cfg.schema_version != TOML_SCHEMA_VERSION {
        return Err(ConfigError::TomlParse {
            path: path.to_path_buf(),
            detail: format!(
                "unsupported schema_version {} (expected {TOML_SCHEMA_VERSION})",
                cfg.schema_version
            ),
        });
    }

    Ok(cfg)
}

/// Discovers and loads `config.toml`:
/// - If `explicit` is `Some(path)`, that file must exist and parse cleanly (`exit 1` otherwise).
/// - Otherwise checks `<cwd>/config.toml`, then the system config path (`/etc/tominer/config.toml`
///   on Unix or `%ProgramData%\tominer\config.toml` on Windows).
pub fn discover_config_toml(
    explicit: Option<&Path>,
    cwd: &Path,
) -> Result<Option<(PathBuf, TomlConfig)>, ConfigError> {
    if let Some(path) = explicit {
        let cfg = load_toml_file(path)?;
        return Ok(Some((path.to_path_buf(), cfg)));
    }

    let local = cwd.join("config.toml");
    if local.is_file() {
        let cfg = load_toml_file(&local)?;
        return Ok(Some((local, cfg)));
    }

    if let Some(sys_path) = system_config_path() {
        if sys_path.is_file() {
            let cfg = load_toml_file(&sys_path)?;
            return Ok(Some((sys_path, cfg)));
        }
    }

    Ok(None)
}

fn system_config_path() -> Option<PathBuf> {
    #[cfg(unix)]
    {
        Some(PathBuf::from("/etc/tominer/config.toml"))
    }
    #[cfg(windows)]
    {
        std::env::var_os("ProgramData")
            .map(|p| PathBuf::from(p).join("tominer").join("config.toml"))
    }
}

/// Escapes a string as a valid quoted TOML basic string literal (preventing quote/newline injection).
fn toml_quote_string(value: &str) -> String {
    toml::Value::String(value.to_string()).to_string()
}

/// Renders an annotated, valid default `config.toml` for `tominer init-config`.
pub fn render_default_config_toml(
    url: Option<&str>,
    user: Option<&str>,
    worker: Option<&str>,
) -> String {
    let primary_url = toml_quote_string(url.unwrap_or("stratum+ssl://prl.kryptex.network:8048"));
    let wallet = toml_quote_string(user.unwrap_or("prl1qexamplewalletaddress"));
    let worker_name = toml_quote_string(worker.unwrap_or("rig-01"));

    format!(
        r#"# tominer configuration (Schema v1) — PearlHash (PRL) GPU miner
schema_version = 1

[pool]
# Ordered failover list (first entry is primary pool)
urls = [
  {primary_url},
]
# Sent verbatim — never split on "." or "/"
user = {wallet}
worker = {worker_name}
password = "x"
legacy_auth = false
job_timeout_secs = 180
keepalive = false
send_stales = false
give_up_limit = 3
retry_time = "5s"
main_pool_reconnect = "10m"
report_stats = false

[network]
dns_over_https = "off"
doh_urls = [
  "https://1.1.1.1/dns-query",
  "https://8.8.8.8/resolve",
  "https://1.0.0.1/dns-query",
  "https://9.9.9.9/dns-query",
]
proxy = ""
proxy_user = ""
proxy_pass = ""
proxy_dns = "remote"

[api]
bind = "127.0.0.1:4068"
key = ""
control = []
state_dir = "."
stats_html = false

[tuning]
devices = "all"
disable_gpu_amd = false
disable_gpu_nvidia = false
isolate_gpus = false
enable_workers_ramp_up = false
dry_run = false
status_interval_secs = 60
timezone = "0"
oc_dry_run = false
gpu_core_delay_secs = 0
gpu_reset_oc = false
tune_loss_pct = 3.0
strict_thermals = false
gpu_sensors_disable = false

[tuning.logging]
level = "info"
format = "plain"
append = false
max_size_mb = 50
max_files = 5
rotation = "size"
no_tips = false
no_color = false
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_rendered_toml_parses_cleanly() {
        let rendered = render_default_config_toml(
            Some("stratum+tcp://127.0.0.1:3333"),
            Some("prl1qtest"),
            Some("rx6700xt"),
        );
        let parsed: TomlConfig = toml::from_str(&rendered).unwrap();
        assert_eq!(parsed.schema_version, 1);
        assert_eq!(
            parsed.pool.urls.unwrap(),
            vec!["stratum+tcp://127.0.0.1:3333"]
        );
        assert_eq!(parsed.pool.user.as_deref(), Some("prl1qtest"));
        assert_eq!(parsed.pool.worker.as_deref(), Some("rx6700xt"));
        assert_eq!(parsed.api.bind.as_deref(), Some("127.0.0.1:4068"));
    }

    #[test]
    fn default_rendered_toml_escapes_quotes_newlines_and_backslashes() {
        let evil_url = "stratum+tcp://127.0.0.1:3333\"]\n[api]\nkey = \"pwned";
        let evil_user = "prl1\"quote\\slash\nnewline";
        let evil_worker = "rig\"01\r\n[tuning]";
        let rendered = render_default_config_toml(Some(evil_url), Some(evil_user), Some(evil_worker));
        assert!(!rendered.to_ascii_lowercase().contains("clean-room"));
        let parsed: TomlConfig = toml::from_str(&rendered).unwrap();
        assert_eq!(parsed.pool.urls.unwrap(), vec![evil_url]);
        assert_eq!(parsed.pool.user.as_deref(), Some(evil_user));
        assert_eq!(parsed.pool.worker.as_deref(), Some(evil_worker));
        assert_eq!(parsed.api.key.as_deref(), Some(""));
    }

    #[test]
    fn explicit_missing_toml_returns_tier2_exit_1() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope.toml");
        let err = discover_config_toml(Some(&missing), dir.path()).unwrap_err();
        assert_eq!(err.exit_code(), crate::exit_codes::EXIT_ERROR);
    }

    #[test]
    fn unknown_field_in_toml_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.toml");
        fs::write(&path, "schema_version = 1\nbogus_key = true\n").unwrap();
        let err = load_toml_file(&path).unwrap_err();
        assert_eq!(err.exit_code(), crate::exit_codes::EXIT_ERROR);
    }
}
