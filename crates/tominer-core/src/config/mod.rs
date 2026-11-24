//! Five-layer unified configuration resolver (`CLI > overlay > config.toml > TOMINER_* > defaults`),
//! per-GPU empty-slot parsing, and two-tier fail-fast validation (`exit 2` vs `exit 1`).

pub mod env_loader;
pub mod overlay;
pub mod provenance;
pub mod toml_loader;

use std::fmt;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::exit_codes::{EXIT_CLI_ERROR, EXIT_ERROR};
use crate::hooks::validate_hook_path;
use crate::protocol::{is_single_label_or_local_host, PoolIdentity, PoolUri};
use crate::schedule::{GpuSchedule, TimezoneOffset};
use crate::types::PciBusId;

pub use env_loader::EnvConfig;
pub use overlay::{
    delete_overlay, load_overlay, overlay_path, write_overlay_atomic, ConfigOverlay,
    OverlayConfigSection, OverlayFanSetting, OverlayGpuOc, OVERLAY_FILENAME,
    OVERLAY_SCHEMA_VERSION,
};
pub use provenance::{ConfigProvenance, ConfigSource};
pub use toml_loader::{
    discover_config_toml, load_toml_file, render_default_config_toml, TomlApiConfig, TomlConfig,
    TomlGpuConfig, TomlLoggingConfig, TomlNetworkConfig, TomlPoolConfig, TomlTuningConfig,
    TOML_SCHEMA_VERSION,
};

/// Built-in bootstrap-free IP-literal DoH resolver endpoints.
pub const DEFAULT_DOH_URLS: [&str; 4] = [
    "https://1.1.1.1/dns-query",
    "https://8.8.8.8/resolve",
    "https://1.0.0.1/dns-query",
    "https://9.9.9.9/dns-query",
];

/// Default Axum HTTP API port (`127.0.0.1:4068`).
pub const DEFAULT_API_PORT: u16 = 4068;

/// Minimum non-zero `--main-pool-reconnect` duration (`2m` = `120 s`).
pub const MIN_MAIN_POOL_RECONNECT_SECS: u64 = 120;

/// Two-tier configuration error distinguishing Tier 1 (`exit 2`) from Tier 2 (`exit 1`).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConfigError {
    /// Tier 1 (`exit 2`): syntax, enum, URI, duration, or numeric range error.
    #[error("invalid value for {field}: {detail}")]
    SyntaxOrRange { field: String, detail: String },

    /// Tier 2 (`exit 1`): cross-flag semantic conflict or runtime prerequisite failure.
    #[error("configuration error: {detail}")]
    Semantic { detail: String },

    /// Tier 2 (`exit 1`): `config.toml` read/open error.
    #[error("failed to read config file '{path}': {detail}")]
    TomlIo { path: PathBuf, detail: String },

    /// Tier 2 (`exit 1`): `config.toml` syntax or schema error.
    #[error("invalid config file '{path}': {detail}")]
    TomlParse { path: PathBuf, detail: String },

    /// Tier 2 (`exit 1`): `config.overlay.json` read/write error.
    #[error("overlay I/O error at '{path}': {detail}")]
    OverlayIo { path: PathBuf, detail: String },

    /// Tier 2 (`exit 1`): `config.overlay.json` JSON/schema error.
    #[error("invalid overlay file '{path}': {detail}")]
    OverlayParse { path: PathBuf, detail: String },

    /// Tier 2 (`exit 1`): missing or non-executable lifecycle hook script.
    #[error("hook validation failed: {detail}")]
    HookError { detail: String },
}

impl ConfigError {
    /// Returns the canonical `tominer` process exit code (`2` for Tier 1, `1` for Tier 2).
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::SyntaxOrRange { .. } => EXIT_CLI_ERROR,
            Self::Semantic { .. }
            | Self::TomlIo { .. }
            | Self::TomlParse { .. }
            | Self::OverlayIo { .. }
            | Self::OverlayParse { .. }
            | Self::HookError { .. } => EXIT_ERROR,
        }
    }
}

/// Per-GPU setting supporting either a broadcast scalar (`80%`) or empty-slot comma syntax
/// (`100,,200`) where empty slots remain `None` (never coerced to `0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PerGpuSetting<T> {
    Scalar(T),
    PerSlot(Vec<Option<T>>),
}

impl<T> PerGpuSetting<T> {
    /// Parses a scalar or comma-separated empty-slot list using `parse_item`.
    pub fn parse_list<F>(field: &str, input: &str, mut parse_item: F) -> Result<Self, ConfigError>
    where
        F: FnMut(&str) -> Result<T, ConfigError>,
    {
        if !input.contains(',') {
            let trimmed = input.trim();
            if trimmed.is_empty() {
                return Err(ConfigError::SyntaxOrRange {
                    field: field.to_string(),
                    detail: "empty value".to_string(),
                });
            }
            return Ok(Self::Scalar(parse_item(trimmed)?));
        }

        let mut slots = Vec::new();
        for part in input.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                slots.push(None);
            } else {
                slots.push(Some(parse_item(trimmed)?));
            }
        }
        Ok(Self::PerSlot(slots))
    }

    /// Resolves the value targeting GPU `index` (returns `None` for an empty slot or out-of-range index).
    pub fn get_for_index(&self, index: usize) -> Option<&T> {
        match self {
            Self::Scalar(v) => Some(v),
            Self::PerSlot(slots) => slots.get(index).and_then(|s| s.as_ref()),
        }
    }

    /// Iterates over all populated values in this setting (for validation).
    pub fn values(&self) -> Vec<&T> {
        match self {
            Self::Scalar(v) => vec![v],
            Self::PerSlot(slots) => slots.iter().filter_map(|s| s.as_ref()).collect(),
        }
    }
}

/// Parses a duration string in seconds (`"5"`, `"5s"`, `"10m"`, `"2h"`, `"0"`).
pub fn parse_duration_secs(field: &str, input: &str) -> Result<u64, ConfigError> {
    let s = input.trim();
    if s.is_empty() {
        return Err(ConfigError::SyntaxOrRange {
            field: field.to_string(),
            detail: "duration must not be empty".to_string(),
        });
    }

    let (num_str, mult): (&str, u64) = if let Some(n) = s.strip_suffix('s') {
        (n, 1)
    } else if let Some(n) = s.strip_suffix('m') {
        (n, 60)
    } else if let Some(n) = s.strip_suffix('h') {
        (n, 3600)
    } else {
        (s, 1)
    };

    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ConfigError::SyntaxOrRange {
            field: field.to_string(),
            detail: format!("invalid duration '{input}': expected <int>[s|m|h]"),
        });
    }

    let base: u64 = num_str.parse().map_err(|_| ConfigError::SyntaxOrRange {
        field: field.to_string(),
        detail: format!("duration overflow '{input}'"),
    })?;

    base.checked_mul(mult).ok_or_else(|| ConfigError::SyntaxOrRange {
        field: field.to_string(),
        detail: format!("duration overflow '{input}'"),
    })
}

/// DNS-over-HTTPS mode (`off | on | strict`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DnsOverHttpsMode {
    #[default]
    Off,
    On,
    Strict,
}

impl FromStr for DnsOverHttpsMode {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "on" => Ok(Self::On),
            "strict" => Ok(Self::Strict),
            _ => Err(ConfigError::SyntaxOrRange {
                field: "dns_over_https".to_string(),
                detail: format!("invalid mode '{s}': expected off, on, or strict"),
            }),
        }
    }
}

impl fmt::Display for DnsOverHttpsMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::On => f.write_str("on"),
            Self::Strict => f.write_str("strict"),
        }
    }
}

/// SOCKS5 DNS resolution mode (`remote | local`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProxyDnsMode {
    #[default]
    Remote,
    Local,
}

impl FromStr for ProxyDnsMode {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "remote" => Ok(Self::Remote),
            "local" => Ok(Self::Local),
            _ => Err(ConfigError::SyntaxOrRange {
                field: "proxy_dns".to_string(),
                detail: format!("invalid proxy-dns mode '{s}': expected remote or local"),
            }),
        }
    }
}

impl fmt::Display for ProxyDnsMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Remote => f.write_str("remote"),
            Self::Local => f.write_str("local"),
        }
    }
}

/// Parsed SOCKS5 proxy configuration supporting `socks5://`, `socks5h://`, and bare `host:port`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyConfig {
    pub host: String,
    pub port: u16,
    pub username: Option<String>,
    pub password: Option<String>,
    pub dns_mode: ProxyDnsMode,
}

impl ProxyConfig {
    /// Parses a SOCKS5 proxy string with optional credential overrides.
    pub fn parse(
        raw: &str,
        user_override: Option<&str>,
        pass_override: Option<&str>,
        dns_mode: ProxyDnsMode,
    ) -> Result<Self, ConfigError> {
        let trimmed = raw.trim();
        let authority = if let Some(rest) = trimmed.strip_prefix("socks5://") {
            rest
        } else if let Some(rest) = trimmed.strip_prefix("socks5h://") {
            rest
        } else if trimmed.contains("://") {
            return Err(ConfigError::SyntaxOrRange {
                field: "proxy".to_string(),
                detail: format!(
                    "unsupported proxy scheme in '{raw}': expected socks5://, socks5h://, or host:port"
                ),
            });
        } else {
            trimmed
        };

        if authority.is_empty()
            || authority.contains('/')
            || authority.bytes().any(|b| b.is_ascii_whitespace())
        {
            return Err(ConfigError::SyntaxOrRange {
                field: "proxy".to_string(),
                detail: format!("invalid proxy authority '{raw}'"),
            });
        }

        let (creds, host_port) = match authority.rsplit_once('@') {
            Some((c, hp)) => (Some(c), hp),
            None => (None, authority),
        };

        let (mut username, mut password) = match creds {
            Some(c) => match c.split_once(':') {
                Some((u, p)) => (Some(u.to_string()), Some(p.to_string())),
                None => (Some(c.to_string()), None),
            },
            None => (None, None),
        };

        if let Some(u) = user_override.filter(|s| !s.is_empty()) {
            username = Some(u.to_string());
        }
        if let Some(p) = pass_override.filter(|s| !s.is_empty()) {
            password = Some(p.to_string());
        }

        let (host, port_s) = if let Some(rest) = host_port.strip_prefix('[') {
            let Some((v6, after)) = rest.split_once(']') else {
                return Err(ConfigError::SyntaxOrRange {
                    field: "proxy".to_string(),
                    detail: format!("unclosed IPv6 bracket in '{raw}'"),
                });
            };
            let Some(p) = after.strip_prefix(':') else {
                return Err(ConfigError::SyntaxOrRange {
                    field: "proxy".to_string(),
                    detail: format!("missing port in proxy '{raw}'"),
                });
            };
            if v6.parse::<std::net::Ipv6Addr>().is_err() {
                return Err(ConfigError::SyntaxOrRange {
                    field: "proxy".to_string(),
                    detail: format!("invalid IPv6 address in proxy '{raw}'"),
                });
            }
            (v6.to_ascii_lowercase(), p)
        } else {
            let Some((h, p)) = host_port.rsplit_once(':') else {
                return Err(ConfigError::SyntaxOrRange {
                    field: "proxy".to_string(),
                    detail: format!("missing port in proxy '{raw}'"),
                });
            };
            if h.is_empty() || h.contains(':') {
                return Err(ConfigError::SyntaxOrRange {
                    field: "proxy".to_string(),
                    detail: format!("invalid proxy host in '{raw}'"),
                });
            }
            (h.to_ascii_lowercase(), p)
        };

        let port: u16 = port_s.parse().map_err(|_| ConfigError::SyntaxOrRange {
            field: "proxy".to_string(),
            detail: format!("invalid proxy port in '{raw}'"),
        })?;
        if port == 0 {
            return Err(ConfigError::SyntaxOrRange {
                field: "proxy".to_string(),
                detail: "proxy port must be in 1..=65535".to_string(),
            });
        }

        Ok(Self {
            host,
            port,
            username,
            password,
            dns_mode,
        })
    }

    /// Formats the proxy URL with credentials redacted (`socks5://***@host:port`).
    pub fn redacted_display(&self) -> String {
        let host_part = if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        };
        if self.username.is_some() || self.password.is_some() {
            format!("socks5://***@{host_part}")
        } else {
            format!("socks5://{host_part}")
        }
    }
}

/// Axum HTTP API bind specification (`"0"` disables; bare port binds `127.0.0.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ApiBindAddr {
    Disabled,
    Addr(SocketAddr),
}

impl ApiBindAddr {
    /// Default bind address `127.0.0.1:4068`.
    pub const fn default_bind() -> Self {
        Self::Addr(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            DEFAULT_API_PORT,
        ))
    }

    /// Parses `"0"`, bare `"4068"` (binds `127.0.0.1`), or `"host:port"`.
    pub fn parse(input: &str) -> Result<Self, ConfigError> {
        let s = input.trim();
        if s == "0" {
            return Ok(Self::Disabled);
        }
        if !s.contains(':') {
            let port: u16 = s.parse().map_err(|_| ConfigError::SyntaxOrRange {
                field: "api_port".to_string(),
                detail: format!("invalid API port '{input}': expected 0 or 1..=65535"),
            })?;
            return Ok(Self::Addr(SocketAddr::new(
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                port,
            )));
        }

        let addr: SocketAddr = s.parse().map_err(|_| ConfigError::SyntaxOrRange {
            field: "api_port".to_string(),
            detail: format!("invalid API bind address '{input}': expected <ip>:<port>"),
        })?;
        if addr.port() == 0 {
            return Err(ConfigError::SyntaxOrRange {
                field: "api_port".to_string(),
                detail: "API bind port must be 1..=65535 (use '0' alone to disable)".to_string(),
            });
        }
        Ok(Self::Addr(addr))
    }

    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Addr(_))
    }

    pub const fn socket_addr(self) -> Option<SocketAddr> {
        match self {
            Self::Disabled => None,
            Self::Addr(a) => Some(a),
        }
    }
}

impl Default for ApiBindAddr {
    fn default() -> Self {
        Self::default_bind()
    }
}

impl fmt::Display for ApiBindAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => f.write_str("0"),
            Self::Addr(addr) => write!(f, "{addr}"),
        }
    }
}

/// Individual API control capability level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiControlLevel {
    Pause,
    Pool,
    Config,
    Oc,
}

/// Enabled HTTP control-plane capabilities (`--api-control`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ApiControlFlags {
    pub pause: bool,
    pub pool: bool,
    pub config: bool,
    pub oc: bool,
}

impl ApiControlFlags {
    pub const fn all() -> Self {
        Self {
            pause: true,
            pool: true,
            config: true,
            oc: true,
        }
    }

    /// Parses comma-separated levels (`pause,pool,config,oc` or `all`).
    pub fn parse_list(input: &str) -> Result<Self, ConfigError> {
        let mut flags = Self::default();
        for raw in input.split(',') {
            let item = raw.trim().to_ascii_lowercase();
            if item.is_empty() {
                continue;
            }
            match item.as_str() {
                "pause" => flags.pause = true,
                "pool" => flags.pool = true,
                "config" => flags.config = true,
                "oc" => flags.oc = true,
                "all" => return Ok(Self::all()),
                _ => {
                    return Err(ConfigError::SyntaxOrRange {
                        field: "api_control".to_string(),
                        detail: format!(
                            "unknown api-control level '{item}': expected pause, pool, config, oc, or all"
                        ),
                    });
                }
            }
        }
        Ok(flags)
    }

    /// Parses a slice of string tokens (e.g., from `config.toml` `control = [...]`).
    pub fn parse_slice(items: &[String]) -> Result<Self, ConfigError> {
        Self::parse_list(&items.join(","))
    }

    pub const fn is_any_enabled(self) -> bool {
        self.pause || self.pool || self.config || self.oc
    }

    pub fn to_vec(self) -> Vec<ApiControlLevel> {
        let mut out = Vec::with_capacity(4);
        if self.pause {
            out.push(ApiControlLevel::Pause);
        }
        if self.pool {
            out.push(ApiControlLevel::Pool);
        }
        if self.config {
            out.push(ApiControlLevel::Config);
        }
        if self.oc {
            out.push(ApiControlLevel::Oc);
        }
        out
    }
}

/// GPU device selection filter (`all`, numeric indices, or PCI bus IDs — never mixed).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DeviceFilter {
    #[default]
    All,
    Indices(Vec<u32>),
    PciIds(Vec<PciBusId>),
}

impl DeviceFilter {
    /// Parses `"all"`, `"0,1"`, or `"01:00.0,09:00.0"`. Mixed index + PCI fails with Tier 2 (`exit 1`).
    pub fn parse(input: &str) -> Result<Self, ConfigError> {
        let trimmed = input.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
            return Ok(Self::All);
        }

        let mut indices = Vec::new();
        let mut pcis = Vec::new();

        for part in trimmed.split(',') {
            let token = part.trim();
            if token.is_empty() {
                return Err(ConfigError::Semantic {
                    detail: format!("empty entry in device filter '{input}'"),
                });
            }
            if token.bytes().all(|b| b.is_ascii_digit()) {
                let idx: u32 = token.parse().map_err(|_| ConfigError::Semantic {
                    detail: format!("invalid device index '{token}'"),
                })?;
                indices.push(idx);
            } else if let Ok(pci) = PciBusId::parse(token) {
                pcis.push(pci);
            } else {
                return Err(ConfigError::Semantic {
                    detail: format!(
                        "invalid device selector '{token}': expected numeric index or PCI bus ID (BB:DD.F / DDDD:BB:DD.F)"
                    ),
                });
            }
        }

        if !indices.is_empty() && !pcis.is_empty() {
            return Err(ConfigError::Semantic {
                detail: format!(
                    "cannot mix numeric device indices and PCI bus IDs in '{input}'"
                ),
            });
        }

        if !indices.is_empty() {
            Ok(Self::Indices(indices))
        } else {
            Ok(Self::PciIds(pcis))
        }
    }
}

impl fmt::Display for DeviceFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::All => f.write_str("all"),
            Self::Indices(ids) => {
                for (i, id) in ids.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{id}")?;
                }
                Ok(())
            }
            Self::PciIds(pcis) => {
                for (i, pci) in pcis.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{pci}")?;
                }
                Ok(())
            }
        }
    }
}

/// GPU power limit in Watts (`1..=1000 W`) or percentage (`30%..=150%`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PowerLimit {
    Watts(u32),
    Percent(u8),
}

impl PowerLimit {
    pub fn parse(input: &str) -> Result<Self, ConfigError> {
        let s = input.trim();
        if let Some(pct_s) = s.strip_suffix('%') {
            let pct: u8 = pct_s.parse().map_err(|_| ConfigError::SyntaxOrRange {
                field: "gpu_power".to_string(),
                detail: format!("invalid power percentage '{input}'"),
            })?;
            if !(30..=150).contains(&pct) {
                return Err(ConfigError::SyntaxOrRange {
                    field: "gpu_power".to_string(),
                    detail: format!("power percentage {pct}% out of range (30..=150)"),
                });
            }
            return Ok(Self::Percent(pct));
        }

        let watts_s = s.strip_suffix(['W', 'w']).unwrap_or(s);
        let watts: u32 = watts_s.parse().map_err(|_| ConfigError::SyntaxOrRange {
            field: "gpu_power".to_string(),
            detail: format!("invalid power limit '{input}': expected <1..=1000>[W] or <30..=150>%"),
        })?;
        if !(1..=1000).contains(&watts) {
            return Err(ConfigError::SyntaxOrRange {
                field: "gpu_power".to_string(),
                detail: format!("power limit {watts}W out of range (1..=1000)"),
            });
        }
        Ok(Self::Watts(watts))
    }
}

/// Structured log verbosity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogLevel {
    Error,
    Warn,
    #[default]
    Info,
    Debug,
    Trace,
}

impl LogLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
            Self::Trace => "trace",
        }
    }
}

impl FromStr for LogLevel {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "error" => Ok(Self::Error),
            "warn" | "warning" => Ok(Self::Warn),
            "info" => Ok(Self::Info),
            "debug" => Ok(Self::Debug),
            "trace" => Ok(Self::Trace),
            _ => Err(ConfigError::SyntaxOrRange {
                field: "log_level".to_string(),
                detail: format!("invalid log level '{s}': expected error, warn, info, debug, or trace"),
            }),
        }
    }
}

/// Structured log output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogFormat {
    #[default]
    Plain,
    Json,
}

impl FromStr for LogFormat {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "plain" => Ok(Self::Plain),
            "json" => Ok(Self::Json),
            _ => Err(ConfigError::SyntaxOrRange {
                field: "log_format".to_string(),
                detail: format!("invalid log format '{s}': expected plain or json"),
            }),
        }
    }
}

/// Log file rotation policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogRotation {
    #[default]
    Size,
    Daily,
    Hourly,
    Never,
}

impl FromStr for LogRotation {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "size" => Ok(Self::Size),
            "daily" => Ok(Self::Daily),
            "hourly" => Ok(Self::Hourly),
            "never" => Ok(Self::Never),
            _ => Err(ConfigError::SyntaxOrRange {
                field: "log_rotation".to_string(),
                detail: format!("invalid log rotation '{s}': expected size, daily, hourly, or never"),
            }),
        }
    }
}

/// Optional CLI overrides supplied by `tominer-daemon` (`clap`) into [`resolve_config`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CliOverrides {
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

    pub dns_over_https: Option<String>,
    pub doh_urls: Option<Vec<String>>,
    pub proxy: Option<String>,
    pub proxy_user: Option<String>,
    pub proxy_pass: Option<String>,
    pub proxy_dns: Option<String>,

    pub api_bind: Option<String>,
    pub api_key: Option<String>,
    pub api_control: Option<String>,
    pub api_stats_html: Option<bool>,
    pub state_dir: Option<PathBuf>,

    pub devices: Option<String>,
    pub disable_gpu_amd: Option<bool>,
    pub disable_gpu_nvidia: Option<bool>,
    pub isolate_gpus: Option<bool>,
    pub enable_workers_ramp_up: Option<bool>,
    pub dry_run: Option<bool>,
    pub status_interval_secs: Option<u64>,
    pub timezone: Option<String>,

    pub log_level: Option<String>,
    pub log_format: Option<String>,
    pub log_file: Option<PathBuf>,
    pub log_append: Option<bool>,
    pub log_max_size_mb: Option<u32>,
    pub log_max_files: Option<u32>,
    pub log_rotation: Option<String>,
    pub no_tips: Option<bool>,
    pub no_color: Option<bool>,

    pub gpu_core: Option<String>,
    pub gpu_core_delay_secs: Option<u64>,
    pub gpu_lcore: Option<String>,
    pub gpu_mem: Option<String>,
    pub gpu_lmem: Option<String>,
    pub gpu_power: Option<String>,
    pub gpu_vddc_offset: Option<String>,
    pub gpu_fan: Option<String>,
    pub gpu_fan_target: Option<String>,
    pub gpu_fan_min: Option<String>,
    pub gpu_fan_max: Option<String>,
    pub gpu_temp_stop: Option<String>,
    pub gpu_temp_start: Option<String>,
    pub strict_thermals: Option<bool>,
    pub shutdown_temperature_c: Option<u8>,
    pub gpu_sensors_disable: Option<bool>,
    pub gpu_reset_oc: Option<bool>,
    pub schedule: Option<String>,

    pub oc_profile: Option<String>,
    pub oc_config: Option<PathBuf>,
    pub oc_dry_run: Option<bool>,
    pub oc_helper_socket: Option<PathBuf>,
    pub tune_loss_pct: Option<f64>,

    pub startup_script: Option<PathBuf>,
    pub reboot_script: Option<PathBuf>,
}

/// Optional Wave-2 CLI overrides kept separate from [`CliOverrides`] so legacy callers constructing
/// full `CliOverrides` struct literals keep compiling cleanly.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtendedCliOverrides {
    pub vram_budget_mib: Option<u64>,
    pub max_rejects: Option<u32>,
    pub max_difficulty: Option<f64>,
    pub diff_factor: Option<f64>,
    pub watchdog_script: Option<PathBuf>,
    pub devices_pci: Option<Vec<String>>,
    pub no_reset_on_exit: Option<bool>,
    pub iter_profile: Option<bool>,
    pub force_mclock_810: Option<bool>,
}

/// Validated per-GPU override resolved from a `[[gpu]]` table in `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedGpuOverride {
    pub id: Option<u32>,
    pub pci_bus_id: Option<PciBusId>,
    pub oc_profile: Option<String>,
    pub lcore_mhz: Option<u32>,
    pub lmem_mhz: Option<u32>,
    pub core_offset_mhz: Option<i32>,
    pub mem_offset_mhz: Option<i32>,
    pub vddc_offset_mv: Option<i32>,
    pub power_limit: Option<PowerLimit>,
    pub fan_pct: Option<u8>,
    pub fan_target_c: Option<u8>,
    pub fan_min_pct: Option<u8>,
    pub fan_max_pct: Option<u8>,
    pub temp_stop_c: Option<u8>,
    pub temp_start_c: Option<u8>,
    pub schedule: Option<GpuSchedule>,
}

impl ResolvedGpuOverride {
    /// Returns `true` when this `[[gpu]]` override targets the GPU identified by `(gpu_id, pci_bus_id)`.
    pub fn matches_gpu(&self, gpu_id: u32, pci_bus_id: &PciBusId) -> bool {
        match (&self.pci_bus_id, self.id) {
            (Some(p), Some(id)) => p == pci_bus_id && id == gpu_id,
            (Some(p), None) => p == pci_bus_id,
            (None, Some(id)) => id == gpu_id,
            (None, None) => false,
        }
    }
}

/// Fully resolved and validated runtime configuration produced by [`resolve_config`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedConfig {
    pub pools: Vec<PoolUri>,
    pub identity: PoolIdentity,
    pub password: String,
    pub legacy_auth: bool,
    pub job_timeout_secs: u64,
    pub keepalive: bool,
    pub send_stales: bool,
    pub give_up_limit: u32,
    pub retry_time_secs: u64,
    pub main_pool_reconnect_secs: u64,
    pub report_stats: bool,
    pub max_rejects: u32,
    pub max_difficulty: Option<f64>,
    pub diff_factor: Option<f64>,

    pub dns_over_https: DnsOverHttpsMode,
    pub doh_urls: Vec<String>,
    pub proxy: Option<ProxyConfig>,

    pub api_bind: ApiBindAddr,
    pub api_key: Option<String>,
    pub api_control: ApiControlFlags,
    pub api_stats_html: bool,
    pub state_dir: PathBuf,

    pub devices: DeviceFilter,
    pub disable_gpu_amd: bool,
    pub disable_gpu_nvidia: bool,
    pub isolate_gpus: bool,
    pub enable_workers_ramp_up: bool,
    pub dry_run: bool,
    pub status_interval_secs: u64,
    pub timezone: TimezoneOffset,

    pub log_level: LogLevel,
    pub log_format: LogFormat,
    pub log_file: Option<PathBuf>,
    pub log_append: bool,
    pub log_max_size_mb: u32,
    pub log_max_files: u32,
    pub log_rotation: LogRotation,
    pub no_tips: bool,
    pub no_color: bool,

    pub gpu_core: Option<PerGpuSetting<i32>>,
    pub gpu_core_delay_secs: u64,
    pub gpu_lcore: Option<PerGpuSetting<u32>>,
    pub gpu_mem: Option<PerGpuSetting<i32>>,
    pub gpu_lmem: Option<PerGpuSetting<u32>>,
    pub gpu_power: Option<PerGpuSetting<PowerLimit>>,
    pub gpu_vddc_offset: Option<PerGpuSetting<i32>>,
    pub gpu_fan: Option<PerGpuSetting<u8>>,
    pub gpu_fan_target: Option<PerGpuSetting<u8>>,
    pub gpu_fan_min: PerGpuSetting<u8>,
    pub gpu_fan_max: PerGpuSetting<u8>,
    pub gpu_temp_stop: Option<PerGpuSetting<u8>>,
    pub gpu_temp_start: Option<PerGpuSetting<u8>>,
    pub strict_thermals: bool,
    pub shutdown_temperature_c: Option<u8>,
    pub gpu_sensors_disable: bool,
    pub gpu_reset_oc: bool,
    pub schedule: PerGpuSetting<GpuSchedule>,

    pub oc_profile: Option<String>,
    pub oc_config: Option<PathBuf>,
    pub oc_dry_run: bool,
    pub oc_helper_socket: Option<PathBuf>,
    pub tune_loss_pct: f64,

    pub startup_script: Option<PathBuf>,
    pub reboot_script: Option<PathBuf>,
    pub watchdog_script: Option<PathBuf>,
    pub vram_budget_mib: Option<u64>,
    pub devices_pci: Option<Vec<String>>,
    pub no_reset_on_exit: bool,
    pub iter_profile: bool,
    pub force_mclock_810: bool,

    pub provenance: ConfigProvenance,
    pub active_overlay_oc: Option<std::collections::BTreeMap<String, OverlayGpuOc>>,
    pub gpu_overrides: Vec<ResolvedGpuOverride>,
}

/// Resolves all 5 configuration layers (`CLI > overlay > config.toml > TOMINER_* > defaults`),
/// enforces overlay control-gates with `tracing::warn!`, and runs Tier 1 (`exit 2`) and
/// Tier 2 (`exit 1`) cross-flag validations.
pub fn resolve_config(
    cli: &CliOverrides,
    overlay: Option<&ConfigOverlay>,
    toml_cfg: Option<&TomlConfig>,
    env: &EnvConfig,
) -> Result<ResolvedConfig, ConfigError> {
    resolve_config_with_ext(cli, None, overlay, toml_cfg, env)
}

/// Extended version of [`resolve_config`] accepting optional [`ExtendedCliOverrides`].
pub fn resolve_config_with_ext(
    cli: &CliOverrides,
    ext_cli: Option<&ExtendedCliOverrides>,
    overlay: Option<&ConfigOverlay>,
    toml_cfg: Option<&TomlConfig>,
    env: &EnvConfig,
) -> Result<ResolvedConfig, ConfigError> {
    let default_ext = ExtendedCliOverrides::default();
    let ext = ext_cli.unwrap_or(&default_ext);
    let mut prov = ConfigProvenance::new();

    // 1. Resolve API bind, key, and control flags first so we can gate overlay sections.
    let (api_bind_raw, api_bind_src) = pick4(
        cli.api_bind.clone(),
        None,
        toml_cfg.and_then(|t| t.api.bind.clone()),
        env.api_bind.clone(),
    );
    let api_bind = match api_bind_raw {
        Some(s) => ApiBindAddr::parse(&s)?,
        None => ApiBindAddr::default_bind(),
    };
    prov.set("api.bind", api_bind_src);

    let (api_key_raw, api_key_src) = pick4(
        cli.api_key.clone().filter(|s| !s.is_empty()),
        None,
        toml_cfg
            .and_then(|t| t.api.key.clone())
            .filter(|s| !s.is_empty()),
        env.api_key.clone().filter(|s| !s.is_empty()),
    );
    prov.set("api.key", api_key_src);

    let (api_control, api_control_src) = if let Some(ref s) = cli.api_control {
        (ApiControlFlags::parse_list(s)?, ConfigSource::Cli)
    } else if let Some(ref items) = toml_cfg.and_then(|t| t.api.control.clone()) {
        (ApiControlFlags::parse_slice(items)?, ConfigSource::ConfigToml)
    } else if let Some(ref s) = env.api_control {
        (ApiControlFlags::parse_list(s)?, ConfigSource::Env)
    } else {
        (ApiControlFlags::default(), ConfigSource::Default)
    };
    prov.set("api.control", api_control_src);

    // Fail-closed API control check (Tier 2 -> exit 1).
    if api_control.is_any_enabled() {
        if api_key_raw.is_none() {
            return Err(ConfigError::Semantic {
                detail: "--api-control requires a non-empty --api-key (or TOMINER_API_KEY / [api].key)".to_string(),
            });
        }
        if !api_bind.is_enabled() {
            return Err(ConfigError::Semantic {
                detail: "--api-control cannot be enabled when API server is disabled (--api-port 0)".to_string(),
            });
        }
    }

    // 2. Gate config.overlay.json sections by --api-control and warn if ignored.
    let gated_overlay_cfg = match overlay.and_then(|o| o.config.as_ref()) {
        Some(sec) if api_control.config => Some(sec),
        Some(_) => {
            tracing::warn!(
                "ignoring config.overlay.json 'config' section because --api-control does not enable 'config'"
            );
            None
        }
        None => None,
    };

    let active_overlay_oc = match overlay.and_then(|o| o.oc.as_ref()) {
        Some(oc_map) if api_control.oc => Some(oc_map.clone()),
        Some(_) => {
            tracing::warn!(
                "ignoring config.overlay.json 'oc' section because --api-control does not enable 'oc'"
            );
            None
        }
        None => None,
    };

    // Warn when CLI masks active overlay fields.
    if let Some(ov) = gated_overlay_cfg {
        if cli.urls.is_some() && ov.pools.is_some() {
            tracing::warn!("CLI --url overrides config.overlay.json pools");
        }
        if cli.user.is_some() && ov.user.is_some() {
            tracing::warn!("CLI --user overrides config.overlay.json user");
        }
        if cli.worker.is_some() && ov.worker.is_some() {
            tracing::warn!("CLI --worker overrides config.overlay.json worker");
        }
    }

    // 3. Pool URLs, identity, password, and pool timing knobs.
    let (raw_urls, urls_src) = pick4(
        cli.urls.clone().filter(|v| !v.is_empty()),
        gated_overlay_cfg
            .and_then(|o| o.pools.clone())
            .filter(|v| !v.is_empty()),
        toml_cfg
            .and_then(|t| t.pool.urls.clone())
            .filter(|v| !v.is_empty()),
        env.pools.clone().filter(|v| !v.is_empty()),
    );
    prov.set("pools", urls_src);
    let raw_urls = raw_urls.ok_or_else(|| ConfigError::SyntaxOrRange {
        field: "url".to_string(),
        detail: "at least one pool URL is required (--url, config.toml, or TOMINER_POOL)".to_string(),
    })?;
    let mut pools = Vec::with_capacity(raw_urls.len());
    for u in &raw_urls {
        let parsed = PoolUri::parse(u).map_err(|e| ConfigError::SyntaxOrRange {
            field: "url".to_string(),
            detail: e.to_string(),
        })?;
        pools.push(parsed);
    }

    let (raw_user, user_src) = pick4(
        cli.user.clone().filter(|s| !s.is_empty()),
        gated_overlay_cfg
            .and_then(|o| o.user.clone())
            .filter(|s| !s.is_empty()),
        toml_cfg
            .and_then(|t| t.pool.user.clone())
            .filter(|s| !s.is_empty()),
        env.user.clone().filter(|s| !s.is_empty()),
    );
    prov.set("user", user_src);
    let raw_user = raw_user.ok_or_else(|| ConfigError::SyntaxOrRange {
        field: "user".to_string(),
        detail: "pool user/wallet is required (--user, config.toml, or TOMINER_WALLET)".to_string(),
    })?;

    let (raw_worker, worker_src) = pick4(
        cli.worker.clone(),
        gated_overlay_cfg.and_then(|o| o.worker.clone()),
        toml_cfg.and_then(|t| t.pool.worker.clone()),
        env.worker.clone(),
    );
    prov.set("worker", worker_src);
    let identity =
        PoolIdentity::resolve(&raw_user, raw_worker.as_deref()).map_err(|e| {
            ConfigError::SyntaxOrRange {
                field: "worker".to_string(),
                detail: e.to_string(),
            }
        })?;

    let (password, pass_src) = pick4_default(
        cli.password.clone(),
        gated_overlay_cfg.and_then(|o| o.password.clone()),
        toml_cfg.and_then(|t| t.pool.password.clone()),
        env.password.clone(),
        "x".to_string(),
    );
    prov.set("password", pass_src);

    let (legacy_auth, src) = pick4_default(
        cli.legacy_auth,
        None,
        toml_cfg.and_then(|t| t.pool.legacy_auth),
        env.legacy_auth,
        false,
    );
    prov.set("legacy_auth", src);

    let (job_timeout_secs, src) = pick4_default(
        cli.job_timeout_secs,
        None,
        toml_cfg.and_then(|t| t.pool.job_timeout_secs),
        env.job_timeout_secs,
        180,
    );
    if job_timeout_secs > 86_400 {
        return Err(ConfigError::SyntaxOrRange {
            field: "job_timeout".to_string(),
            detail: format!("{job_timeout_secs}s exceeds max 86400s"),
        });
    }
    prov.set("job_timeout_secs", src);

    let (keepalive, src) = pick4_default(
        cli.keepalive,
        None,
        toml_cfg.and_then(|t| t.pool.keepalive),
        env.keepalive,
        false,
    );
    prov.set("keepalive", src);

    let (send_stales, src) = pick4_default(
        cli.send_stales,
        None,
        toml_cfg.and_then(|t| t.pool.send_stales),
        env.send_stales,
        false,
    );
    prov.set("send_stales", src);

    let (give_up_limit, src) = pick4_default(
        cli.give_up_limit,
        None,
        toml_cfg.and_then(|t| t.pool.give_up_limit),
        env.give_up_limit,
        3,
    );
    if give_up_limit > 100 {
        return Err(ConfigError::SyntaxOrRange {
            field: "give_up_limit".to_string(),
            detail: format!("{give_up_limit} exceeds max 100"),
        });
    }
    prov.set("give_up_limit", src);

    let (retry_raw, src) = pick4_default(
        cli.retry_time.clone(),
        None,
        toml_cfg.and_then(|t| t.pool.retry_time.clone()),
        env.retry_time.clone(),
        "5s".to_string(),
    );
    let retry_time_secs = parse_duration_secs("retry_time", &retry_raw)?;
    if !(1..=300).contains(&retry_time_secs) {
        return Err(ConfigError::SyntaxOrRange {
            field: "retry_time".to_string(),
            detail: format!("{retry_time_secs}s out of range (1s..=300s)"),
        });
    }
    prov.set("retry_time", src);

    let (mpr_raw, src) = pick4_default(
        cli.main_pool_reconnect.clone(),
        None,
        toml_cfg.and_then(|t| t.pool.main_pool_reconnect.clone()),
        env.main_pool_reconnect.clone(),
        "10m".to_string(),
    );
    let main_pool_reconnect_secs = parse_duration_secs("main_pool_reconnect", &mpr_raw)?;
    if main_pool_reconnect_secs > 0
        && !(MIN_MAIN_POOL_RECONNECT_SECS..=86_400).contains(&main_pool_reconnect_secs)
    {
        return Err(ConfigError::SyntaxOrRange {
            field: "main_pool_reconnect".to_string(),
            detail: format!(
                "{main_pool_reconnect_secs}s must be 0 (disabled) or between 2m (120s) and 24h (86400s)"
            ),
        });
    }
    prov.set("main_pool_reconnect", src);

    let (report_stats, src) = pick4_default(
        cli.report_stats,
        None,
        toml_cfg.and_then(|t| t.pool.report_stats),
        env.report_stats,
        false,
    );
    prov.set("report_stats", src);

    let (max_rejects, src) = pick4_default(
        ext.max_rejects,
        None,
        toml_cfg.and_then(|t| t.pool.max_rejects),
        env.max_rejects,
        5,
    );
    if max_rejects > 10_000 {
        return Err(ConfigError::SyntaxOrRange {
            field: "max_rejects".to_string(),
            detail: format!("{max_rejects} exceeds max 10000"),
        });
    }
    prov.set("max_rejects", src);

    let (max_difficulty, src) = pick4(
        ext.max_difficulty,
        None,
        toml_cfg.and_then(|t| t.pool.max_difficulty),
        env.max_difficulty,
    );
    if let Some(md) = max_difficulty {
        if !md.is_finite() || md <= 0.0 {
            return Err(ConfigError::SyntaxOrRange {
                field: "max_difficulty".to_string(),
                detail: format!("{md} must be finite and > 0"),
            });
        }
    }
    prov.set("max_difficulty", src);

    let (diff_factor, src) = pick4(
        ext.diff_factor,
        None,
        toml_cfg.and_then(|t| t.pool.diff_factor),
        env.diff_factor,
    );
    if let Some(df) = diff_factor {
        if !df.is_finite() || df <= 0.0 {
            return Err(ConfigError::SyntaxOrRange {
                field: "diff_factor".to_string(),
                detail: format!("{df} must be finite and > 0"),
            });
        }
    }
    prov.set("diff_factor", src);

    // 4. Network (DoH & SOCKS5).
    let (doh_mode_raw, src) = pick4_default(
        cli.dns_over_https.clone(),
        None,
        toml_cfg.and_then(|t| t.network.dns_over_https.clone()),
        env.dns_over_https.clone(),
        "off".to_string(),
    );
    let dns_over_https = DnsOverHttpsMode::from_str(&doh_mode_raw)?;
    prov.set("dns_over_https", src);

    let (doh_urls, src) = pick4_default(
        cli.doh_urls.clone().filter(|v| !v.is_empty()),
        None,
        toml_cfg
            .and_then(|t| t.network.doh_urls.clone())
            .filter(|v| !v.is_empty()),
        env.doh_urls.clone().filter(|v| !v.is_empty()),
        DEFAULT_DOH_URLS.iter().map(|s| (*s).to_string()).collect(),
    );
    for url in &doh_urls {
        if !url.starts_with("https://") {
            return Err(ConfigError::SyntaxOrRange {
                field: "doh_url".to_string(),
                detail: format!("DoH URL '{url}' must start with https://"),
            });
        }
    }
    prov.set("doh_urls", src);

    let (proxy_dns_raw, src) = pick4_default(
        cli.proxy_dns.clone(),
        None,
        toml_cfg.and_then(|t| t.network.proxy_dns.clone()),
        env.proxy_dns.clone(),
        "remote".to_string(),
    );
    let proxy_dns = ProxyDnsMode::from_str(&proxy_dns_raw)?;
    prov.set("proxy_dns", src);

    let (proxy_raw, proxy_src) = pick4(
        cli.proxy.clone().filter(|s| !s.is_empty()),
        None,
        toml_cfg
            .and_then(|t| t.network.proxy.clone())
            .filter(|s| !s.is_empty()),
        env.proxy.clone().filter(|s| !s.is_empty()),
    );
    let (proxy_user, _) = pick4(
        cli.proxy_user.clone().filter(|s| !s.is_empty()),
        None,
        toml_cfg
            .and_then(|t| t.network.proxy_user.clone())
            .filter(|s| !s.is_empty()),
        env.proxy_user.clone().filter(|s| !s.is_empty()),
    );
    let (proxy_pass, _) = pick4(
        cli.proxy_pass.clone().filter(|s| !s.is_empty()),
        None,
        toml_cfg
            .and_then(|t| t.network.proxy_pass.clone())
            .filter(|s| !s.is_empty()),
        env.proxy_pass.clone().filter(|s| !s.is_empty()),
    );
    let proxy = match proxy_raw {
        Some(raw) => Some(ProxyConfig::parse(
            &raw,
            proxy_user.as_deref(),
            proxy_pass.as_deref(),
            proxy_dns,
        )?),
        None => None,
    };
    prov.set("proxy", proxy_src);

    // Strict DoH semantic checks (Tier 2 -> exit 1).
    let remote_proxy_dns = proxy
        .as_ref()
        .is_some_and(|p| p.dns_mode == ProxyDnsMode::Remote);
    if dns_over_https == DnsOverHttpsMode::Strict && !remote_proxy_dns {
        for url in &doh_urls {
            if !https_url_host_is_ip_literal(url) {
                return Err(ConfigError::Semantic {
                    detail: format!(
                        "--dns-over-https strict requires IP-literal --doh-url endpoints (rejected '{url}')"
                    ),
                });
            }
        }
        for pool in &pools {
            if pool.is_single_label_or_local() {
                return Err(ConfigError::Semantic {
                    detail: format!(
                        "--dns-over-https strict refuses single-label or local pool host '{}' (use an IP literal or --proxy-dns remote)",
                        pool.host
                    ),
                });
            }
        }
    }

    // 5. API misc + devices + tuning + logging.
    let (api_stats_html, src) = pick4_default(
        cli.api_stats_html,
        None,
        toml_cfg.and_then(|t| t.api.stats_html),
        env.api_stats_html,
        false,
    );
    prov.set("api.stats_html", src);

    let (state_dir, src) = pick4_default(
        cli.state_dir.clone(),
        None,
        toml_cfg.and_then(|t| t.api.state_dir.clone()),
        env.state_dir.clone(),
        PathBuf::from("."),
    );
    prov.set("state_dir", src);

    let (devices_raw, src) = pick4_default(
        cli.devices.clone(),
        None,
        toml_cfg.and_then(|t| t.tuning.devices.clone()),
        env.devices.clone(),
        "all".to_string(),
    );
    let devices = DeviceFilter::parse(&devices_raw)?;
    prov.set("devices", src);

    let (disable_gpu_amd, src) = pick4_default(
        cli.disable_gpu_amd,
        None,
        toml_cfg.and_then(|t| t.tuning.disable_gpu_amd),
        env.disable_gpu_amd,
        false,
    );
    prov.set("disable_gpu_amd", src);

    let (disable_gpu_nvidia, src) = pick4_default(
        cli.disable_gpu_nvidia,
        None,
        toml_cfg.and_then(|t| t.tuning.disable_gpu_nvidia),
        env.disable_gpu_nvidia,
        false,
    );
    prov.set("disable_gpu_nvidia", src);

    if disable_gpu_amd && disable_gpu_nvidia {
        return Err(ConfigError::Semantic {
            detail: "cannot disable both AMD and NVIDIA GPUs simultaneously".to_string(),
        });
    }

    let (isolate_gpus, src) = pick4_default(
        cli.isolate_gpus,
        None,
        toml_cfg.and_then(|t| t.tuning.isolate_gpus),
        env.isolate_gpus,
        false,
    );
    prov.set("isolate_gpus", src);

    let (enable_workers_ramp_up, src) = pick4_default(
        cli.enable_workers_ramp_up,
        None,
        toml_cfg.and_then(|t| t.tuning.enable_workers_ramp_up),
        env.enable_workers_ramp_up,
        false,
    );
    prov.set("enable_workers_ramp_up", src);

    let (dry_run, src) = pick4_default(
        cli.dry_run,
        None,
        toml_cfg.and_then(|t| t.tuning.dry_run),
        env.dry_run,
        false,
    );
    prov.set("dry_run", src);

    let (status_interval_secs, src) = pick4_default(
        cli.status_interval_secs,
        None,
        toml_cfg.and_then(|t| t.tuning.status_interval_secs),
        env.status_interval_secs,
        60,
    );
    if status_interval_secs > 0 && !(5..=3600).contains(&status_interval_secs) {
        return Err(ConfigError::SyntaxOrRange {
            field: "status_interval".to_string(),
            detail: format!("{status_interval_secs}s must be 0 (disabled) or in 5..=3600"),
        });
    }
    prov.set("status_interval_secs", src);

    let (tz_raw, src) = pick4_default(
        cli.timezone.clone(),
        None,
        toml_cfg.and_then(|t| t.tuning.timezone.clone()),
        env.timezone.clone(),
        "0".to_string(),
    );
    let timezone = TimezoneOffset::parse(&tz_raw).map_err(|e| ConfigError::SyntaxOrRange {
        field: "timezone".to_string(),
        detail: e.to_string(),
    })?;
    prov.set("timezone", src);

    // Logging
    let (log_level_raw, src) = pick4_default(
        cli.log_level.clone(),
        None,
        toml_cfg.and_then(|t| t.tuning.logging.level.clone()),
        env.log_level.clone(),
        "info".to_string(),
    );
    let log_level = LogLevel::from_str(&log_level_raw)?;
    prov.set("logging.level", src);

    let (log_format_raw, src) = pick4_default(
        cli.log_format.clone(),
        None,
        toml_cfg.and_then(|t| t.tuning.logging.format.clone()),
        env.log_format.clone(),
        "plain".to_string(),
    );
    let log_format = LogFormat::from_str(&log_format_raw)?;
    prov.set("logging.format", src);

    let (log_file, src) = pick4(
        cli.log_file.clone(),
        None,
        toml_cfg.and_then(|t| t.tuning.logging.file.clone()),
        env.log_file.clone(),
    );
    prov.set("logging.file", src);

    let (log_append, src) = pick4_default(
        cli.log_append,
        None,
        toml_cfg.and_then(|t| t.tuning.logging.append),
        env.log_append,
        false,
    );
    prov.set("logging.append", src);

    let (log_max_size_mb, src) = pick4_default(
        cli.log_max_size_mb,
        None,
        toml_cfg.and_then(|t| t.tuning.logging.max_size_mb),
        env.log_max_size_mb,
        50,
    );
    prov.set("logging.max_size_mb", src);

    let (log_max_files, src) = pick4_default(
        cli.log_max_files,
        None,
        toml_cfg.and_then(|t| t.tuning.logging.max_files),
        env.log_max_files,
        5,
    );
    prov.set("logging.max_files", src);

    let (log_rot_raw, src) = pick4_default(
        cli.log_rotation.clone(),
        None,
        toml_cfg.and_then(|t| t.tuning.logging.rotation.clone()),
        env.log_rotation.clone(),
        "size".to_string(),
    );
    let log_rotation = LogRotation::from_str(&log_rot_raw)?;
    prov.set("logging.rotation", src);

    let (no_tips, src) = pick4_default(
        cli.no_tips,
        None,
        toml_cfg.and_then(|t| t.tuning.logging.no_tips),
        env.no_tips,
        false,
    );
    prov.set("logging.no_tips", src);

    let (no_color, src) = pick4_default(
        cli.no_color,
        None,
        toml_cfg.and_then(|t| t.tuning.logging.no_color),
        env.no_color,
        false,
    );
    prov.set("logging.no_color", src);

    // 6. Per-GPU OC, fan, thermal, and schedule settings.
    let gpu_core = parse_opt_per_gpu(
        "gpu_core",
        cli.gpu_core.as_deref().or(env.gpu_core.as_deref()),
        |s| parse_i32_range("gpu_core", s, -4000, 4000),
    )?;
    let (gpu_core_delay_secs, _) = pick4_default(
        cli.gpu_core_delay_secs,
        None,
        toml_cfg.and_then(|t| t.tuning.gpu_core_delay_secs),
        env.gpu_core_delay_secs,
        0,
    );
    if gpu_core_delay_secs > 300 {
        return Err(ConfigError::SyntaxOrRange {
            field: "gpu_core_delay".to_string(),
            detail: format!("{gpu_core_delay_secs}s exceeds max 300s"),
        });
    }

    let gpu_lcore = parse_opt_per_gpu(
        "gpu_lcore",
        cli.gpu_lcore.as_deref().or(env.gpu_lcore.as_deref()),
        |s| parse_u32_range("gpu_lcore", s, 0, 20_000),
    )?;
    let gpu_mem = parse_opt_per_gpu(
        "gpu_mem",
        cli.gpu_mem.as_deref().or(env.gpu_mem.as_deref()),
        |s| parse_i32_range("gpu_mem", s, -30_000, 30_000),
    )?;
    let gpu_lmem = parse_opt_per_gpu(
        "gpu_lmem",
        cli.gpu_lmem.as_deref().or(env.gpu_lmem.as_deref()),
        |s| parse_u32_range("gpu_lmem", s, 0, 30_000),
    )?;
    let gpu_power = parse_opt_per_gpu(
        "gpu_power",
        cli.gpu_power.as_deref().or(env.gpu_power.as_deref()),
        PowerLimit::parse,
    )?;
    let gpu_vddc_offset = parse_opt_per_gpu(
        "gpu_vddc_offset",
        cli.gpu_vddc_offset
            .as_deref()
            .or(env.gpu_vddc_offset.as_deref()),
        |s| parse_i32_range("gpu_vddc_offset", s, -500, 0),
    )?;
    let gpu_fan = parse_opt_per_gpu(
        "gpu_fan",
        cli.gpu_fan.as_deref().or(env.gpu_fan.as_deref()),
        |s| parse_u8_range("gpu_fan", s, 0, 100),
    )?;
    let gpu_fan_target = parse_opt_per_gpu(
        "gpu_fan_target",
        cli.gpu_fan_target
            .as_deref()
            .or(env.gpu_fan_target.as_deref()),
        |s| parse_u8_range("gpu_fan_target", s, 0, 120),
    )?;

    let gpu_fan_min = match cli.gpu_fan_min.as_deref().or(env.gpu_fan_min.as_deref()) {
        Some(raw) => PerGpuSetting::parse_list("gpu_fan_min", raw, |s| {
            parse_u8_range("gpu_fan_min", s, 0, 100)
        })?,
        None => PerGpuSetting::Scalar(30),
    };
    let gpu_fan_max = match cli.gpu_fan_max.as_deref().or(env.gpu_fan_max.as_deref()) {
        Some(raw) => PerGpuSetting::parse_list("gpu_fan_max", raw, |s| {
            parse_u8_range("gpu_fan_max", s, 0, 100)
        })?,
        None => PerGpuSetting::Scalar(100),
    };
    validate_pair_lt("gpu_fan_min", "gpu_fan_max", &gpu_fan_min, &gpu_fan_max)?;

    let gpu_temp_stop = parse_opt_per_gpu(
        "gpu_temp_stop",
        cli.gpu_temp_stop
            .as_deref()
            .or(env.gpu_temp_stop.as_deref()),
        |s| parse_u8_range("gpu_temp_stop", s, 30, 120),
    )?;
    let gpu_temp_start_explicit = parse_opt_per_gpu(
        "gpu_temp_start",
        cli.gpu_temp_start
            .as_deref()
            .or(env.gpu_temp_start.as_deref()),
        |s| parse_u8_range("gpu_temp_start", s, 20, 120),
    )?;
    let gpu_temp_start = match (&gpu_temp_stop, gpu_temp_start_explicit) {
        (Some(stop), Some(start)) => {
            validate_pair_lt("gpu_temp_start", "gpu_temp_stop", &start, stop)?;
            Some(start)
        }
        (Some(stop), None) => Some(derive_default_temp_start(stop)),
        (None, Some(start)) => Some(start),
        (None, None) => None,
    };

    // Fully validate and resolve every `[[gpu]]` override table from `config.toml`.
    let mut gpu_overrides = Vec::new();
    if let Some(t) = toml_cfg {
        gpu_overrides.reserve(t.gpu.len());
        for (i, g) in t.gpu.iter().enumerate() {
            let pci_bus_id = match g.pci_bus_id.as_deref() {
                Some(raw) => Some(PciBusId::parse(raw).map_err(|e| ConfigError::SyntaxOrRange {
                    field: format!("gpu[{i}].pci_bus_id"),
                    detail: e.to_string(),
                })?),
                None => None,
            };
            let oc_profile = match g.oc_profile.as_deref() {
                Some(raw) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        return Err(ConfigError::SyntaxOrRange {
                            field: format!("gpu[{i}].oc_profile"),
                            detail: "oc_profile must not be empty".to_string(),
                        });
                    }
                    Some(trimmed.to_string())
                }
                None => None,
            };
            if let Some(lcore) = g.lcore_mhz {
                if lcore > 20_000 {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].lcore_mhz"),
                        detail: format!("{lcore} out of range (0..=20000)"),
                    });
                }
            }
            if let Some(lmem) = g.lmem_mhz {
                if lmem > 30_000 {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].lmem_mhz"),
                        detail: format!("{lmem} out of range (0..=30000)"),
                    });
                }
            }
            if let Some(core) = g.core_offset_mhz {
                if !(-4000..=4000).contains(&core) {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].core_offset_mhz"),
                        detail: format!("{core} out of range (-4000..=4000)"),
                    });
                }
            }
            if let Some(mem) = g.mem_offset_mhz {
                if !(-30_000..=30_000).contains(&mem) {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].mem_offset_mhz"),
                        detail: format!("{mem} out of range (-30000..=30000)"),
                    });
                }
            }
            if let Some(vddc) = g.vddc_offset_mv {
                if !(-500..=0).contains(&vddc) {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].vddc_offset_mv"),
                        detail: format!("{vddc} out of range (-500..=0)"),
                    });
                }
            }
            let power_limit = match g.power_limit.as_deref() {
                Some(raw) => Some(PowerLimit::parse(raw).map_err(|e| match e {
                    ConfigError::SyntaxOrRange { detail, .. } => ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].power_limit"),
                        detail,
                    },
                    other => other,
                })?),
                None => None,
            };
            if let Some(fan) = g.fan_pct {
                if fan > 100 {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].fan_pct"),
                        detail: format!("{fan} out of range (0..=100)"),
                    });
                }
            }
            if let Some(target_c) = g.fan_target_c {
                if !(30..=95).contains(&target_c) {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].fan_target_c"),
                        detail: format!("{target_c} out of range (30..=95)"),
                    });
                }
            }
            if let Some(fmin) = g.fan_min_pct {
                if fmin > 100 {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].fan_min_pct"),
                        detail: format!("{fmin} out of range (0..=100)"),
                    });
                }
            }
            if let Some(fmax) = g.fan_max_pct {
                if fmax > 100 {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].fan_max_pct"),
                        detail: format!("{fmax} out of range (0..=100)"),
                    });
                }
            }
            if let (Some(fmin), Some(fmax)) = (g.fan_min_pct, g.fan_max_pct) {
                if fmin >= fmax {
                    return Err(ConfigError::Semantic {
                        detail: format!(
                            "gpu[{i}]: fan_min_pct ({fmin}) must be < fan_max_pct ({fmax})"
                        ),
                    });
                }
            }
            if let Some(tstop) = g.temp_stop_c {
                if !(40..=110).contains(&tstop) {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].temp_stop_c"),
                        detail: format!("{tstop} out of range (40..=110)"),
                    });
                }
            }
            if let Some(tstart) = g.temp_start_c {
                if !(20..=109).contains(&tstart) {
                    return Err(ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].temp_start_c"),
                        detail: format!("{tstart} out of range (20..=109)"),
                    });
                }
            }
            if let (Some(tstart), Some(tstop)) = (g.temp_start_c, g.temp_stop_c) {
                if tstart >= tstop {
                    return Err(ConfigError::Semantic {
                        detail: format!(
                            "gpu[{i}]: temp_start_c ({tstart}) must be < temp_stop_c ({tstop})"
                        ),
                    });
                }
            }
            let schedule = match g.schedule.as_deref() {
                Some(sched) => Some(GpuSchedule::parse(sched).map_err(|e| {
                    ConfigError::SyntaxOrRange {
                        field: format!("gpu[{i}].schedule"),
                        detail: e.to_string(),
                    }
                })?),
                None => None,
            };

            if g.id.is_none() && pci_bus_id.is_none() {
                tracing::warn!(
                    index = i,
                    "[[gpu]] entry in config.toml specifies neither 'id' nor 'pci_bus_id'; it will not match any GPU"
                );
            }

            gpu_overrides.push(ResolvedGpuOverride {
                id: g.id,
                pci_bus_id,
                oc_profile,
                lcore_mhz: g.lcore_mhz,
                lmem_mhz: g.lmem_mhz,
                core_offset_mhz: g.core_offset_mhz,
                mem_offset_mhz: g.mem_offset_mhz,
                vddc_offset_mv: g.vddc_offset_mv,
                power_limit,
                fan_pct: g.fan_pct,
                fan_target_c: g.fan_target_c,
                fan_min_pct: g.fan_min_pct,
                fan_max_pct: g.fan_max_pct,
                temp_stop_c: g.temp_stop_c,
                temp_start_c: g.temp_start_c,
                schedule,
            });
        }
    }

    let (strict_thermals, _) = pick4_default(
        cli.strict_thermals,
        None,
        toml_cfg.and_then(|t| t.tuning.strict_thermals),
        env.strict_thermals,
        false,
    );
    let (gpu_sensors_disable, _) = pick4_default(
        cli.gpu_sensors_disable,
        None,
        toml_cfg.and_then(|t| t.tuning.gpu_sensors_disable),
        env.gpu_sensors_disable,
        false,
    );
    if strict_thermals && gpu_sensors_disable {
        return Err(ConfigError::Semantic {
            detail: "--strict-thermals cannot be combined with --gpu-sensors-disable".to_string(),
        });
    }

    let (shutdown_temperature_c, _) = pick4(
        cli.shutdown_temperature_c,
        None,
        toml_cfg.and_then(|t| t.tuning.shutdown_temperature_c),
        env.shutdown_temperature_c,
    );
    if let Some(t) = shutdown_temperature_c {
        if !(40..=125).contains(&t) {
            return Err(ConfigError::SyntaxOrRange {
                field: "shutdown_temperature".to_string(),
                detail: format!("{t}C out of range (40..=125)"),
            });
        }
    }

    let (gpu_reset_oc, _) = pick4_default(
        cli.gpu_reset_oc,
        None,
        toml_cfg.and_then(|t| t.tuning.gpu_reset_oc),
        env.gpu_reset_oc,
        false,
    );

    let schedule = match cli.schedule.as_deref().or(env.schedule.as_deref()) {
        Some(raw) => PerGpuSetting::parse_list("schedule", raw, |s| {
            GpuSchedule::parse(s).map_err(|e| ConfigError::SyntaxOrRange {
                field: "schedule".to_string(),
                detail: e.to_string(),
            })
        })?,
        None => PerGpuSetting::Scalar(GpuSchedule::always_active()),
    };

    // OC & tune knobs
    let (oc_profile, _) = pick4(
        cli.oc_profile.clone(),
        None,
        toml_cfg.and_then(|t| t.tuning.oc_profile.clone()),
        env.oc_profile.clone(),
    );
    let (oc_config, _) = pick4(
        cli.oc_config.clone(),
        None,
        toml_cfg.and_then(|t| t.tuning.oc_config.clone()),
        env.oc_config.clone(),
    );
    let (oc_dry_run, _) = pick4_default(
        cli.oc_dry_run,
        None,
        toml_cfg.and_then(|t| t.tuning.oc_dry_run),
        env.oc_dry_run,
        false,
    );
    let (oc_helper_socket, _) = pick4(
        cli.oc_helper_socket.clone(),
        None,
        toml_cfg
            .and_then(|t| t.tuning.oc_helper_socket.clone())
            .filter(|p| !p.as_os_str().is_empty()),
        env.oc_helper_socket.clone(),
    );
    let (tune_loss_pct, _) = pick4_default(
        cli.tune_loss_pct,
        None,
        toml_cfg.and_then(|t| t.tuning.tune_loss_pct),
        env.tune_loss_pct,
        3.0,
    );
    if !tune_loss_pct.is_finite() || !(1.0..=25.0).contains(&tune_loss_pct) {
        return Err(ConfigError::SyntaxOrRange {
            field: "tune_loss".to_string(),
            detail: format!("{tune_loss_pct}% out of range (1.0..=25.0)"),
        });
    }

    // Lifecycle hook scripts (missing/non-executable -> Tier 2 exit 1).
    let (startup_script, _) = pick4(
        cli.startup_script.clone(),
        None,
        toml_cfg
            .and_then(|t| t.tuning.startup_script.clone())
            .filter(|p| !p.as_os_str().is_empty()),
        env.startup_script.clone(),
    );
    if let Some(ref p) = startup_script {
        validate_hook_path(p).map_err(|e| ConfigError::HookError {
            detail: e.to_string(),
        })?;
    }

    let (reboot_script, _) = pick4(
        cli.reboot_script.clone(),
        None,
        toml_cfg
            .and_then(|t| t.tuning.reboot_script.clone())
            .filter(|p| !p.as_os_str().is_empty()),
        env.reboot_script.clone(),
    );
    if let Some(ref p) = reboot_script {
        validate_hook_path(p).map_err(|e| ConfigError::HookError {
            detail: e.to_string(),
        })?;
    }

    let (watchdog_script, src) = pick4(
        ext.watchdog_script.clone(),
        None,
        toml_cfg
            .and_then(|t| t.tuning.watchdog_script.clone())
            .filter(|p| !p.as_os_str().is_empty()),
        env.watchdog_script.clone(),
    );
    if let Some(ref p) = watchdog_script {
        validate_hook_path(p).map_err(|e| ConfigError::HookError {
            detail: e.to_string(),
        })?;
    }
    prov.set("watchdog_script", src);

    let (vram_budget_mib, src) = pick4(
        ext.vram_budget_mib,
        None,
        toml_cfg.and_then(|t| t.tuning.vram_budget_mib),
        env.vram_budget_mib,
    );
    if let Some(0) = vram_budget_mib {
        return Err(ConfigError::SyntaxOrRange {
            field: "vram_budget_mib".to_string(),
            detail: "vram_budget_mib must be > 0 MiB".to_string(),
        });
    }
    prov.set("vram_budget_mib", src);

    let (devices_pci_raw, src) = pick4(
        ext.devices_pci.clone(),
        None,
        toml_cfg.and_then(|t| t.tuning.devices_pci.clone()),
        env.devices_pci.clone(),
    );
    let devices_pci = match devices_pci_raw {
        Some(list) => {
            if list.is_empty() {
                return Err(ConfigError::SyntaxOrRange {
                    field: "devices_pci".to_string(),
                    detail: "devices_pci must contain at least one PCI bus ID".to_string(),
                });
            }
            let mut normalized = Vec::with_capacity(list.len());
            for raw in list {
                let pci = crate::types::PciBusId::parse(&raw).map_err(|e| {
                    ConfigError::SyntaxOrRange {
                        field: "devices_pci".to_string(),
                        detail: e.to_string(),
                    }
                })?;
                normalized.push(pci.to_string());
            }
            Some(normalized)
        }
        None => None,
    };
    prov.set("devices_pci", src);

    let (no_reset_on_exit, src) = pick4_default(
        ext.no_reset_on_exit,
        None,
        toml_cfg.and_then(|t| t.tuning.no_reset_on_exit),
        env.no_reset_on_exit,
        false,
    );
    prov.set("no_reset_on_exit", src);

    let (iter_profile, src) = pick4_default(
        ext.iter_profile,
        None,
        toml_cfg.and_then(|t| t.tuning.iter_profile),
        env.iter_profile,
        false,
    );
    prov.set("iter_profile", src);

    let (force_mclock_810, src) = pick4_default(
        ext.force_mclock_810,
        None,
        toml_cfg.and_then(|t| t.tuning.force_mclock_810),
        env.force_mclock_810,
        false,
    );
    prov.set("force_mclock_810", src);

    Ok(ResolvedConfig {
        pools,
        identity,
        password,
        legacy_auth,
        job_timeout_secs,
        keepalive,
        send_stales,
        give_up_limit,
        retry_time_secs,
        main_pool_reconnect_secs,
        report_stats,
        max_rejects,
        max_difficulty,
        diff_factor,
        dns_over_https,
        doh_urls,
        proxy,
        api_bind,
        api_key: api_key_raw,
        api_control,
        api_stats_html,
        state_dir,
        devices,
        disable_gpu_amd,
        disable_gpu_nvidia,
        isolate_gpus,
        enable_workers_ramp_up,
        dry_run,
        status_interval_secs,
        timezone,
        log_level,
        log_format,
        log_file,
        log_append,
        log_max_size_mb,
        log_max_files,
        log_rotation,
        no_tips,
        no_color,
        gpu_core,
        gpu_core_delay_secs,
        gpu_lcore,
        gpu_mem,
        gpu_lmem,
        gpu_power,
        gpu_vddc_offset,
        gpu_fan,
        gpu_fan_target,
        gpu_fan_min,
        gpu_fan_max,
        gpu_temp_stop,
        gpu_temp_start,
        strict_thermals,
        shutdown_temperature_c,
        gpu_sensors_disable,
        gpu_reset_oc,
        schedule,
        oc_profile,
        oc_config,
        oc_dry_run,
        oc_helper_socket,
        tune_loss_pct,
        startup_script,
        reboot_script,
        watchdog_script,
        vram_budget_mib,
        devices_pci,
        no_reset_on_exit,
        iter_profile,
        force_mclock_810,
        provenance: prov,
        active_overlay_oc,
        gpu_overrides,
    })
}

fn pick4<T>(
    cli: Option<T>,
    overlay: Option<T>,
    toml_v: Option<T>,
    env_v: Option<T>,
) -> (Option<T>, ConfigSource) {
    if let Some(v) = cli {
        (Some(v), ConfigSource::Cli)
    } else if let Some(v) = overlay {
        (Some(v), ConfigSource::Overlay)
    } else if let Some(v) = toml_v {
        (Some(v), ConfigSource::ConfigToml)
    } else if let Some(v) = env_v {
        (Some(v), ConfigSource::Env)
    } else {
        (None, ConfigSource::Default)
    }
}

fn pick4_default<T>(
    cli: Option<T>,
    overlay: Option<T>,
    toml_v: Option<T>,
    env_v: Option<T>,
    default: T,
) -> (T, ConfigSource) {
    let (opt, src) = pick4(cli, overlay, toml_v, env_v);
    (opt.unwrap_or(default), src)
}

fn parse_opt_per_gpu<T, F>(
    field: &str,
    raw: Option<&str>,
    parse_item: F,
) -> Result<Option<PerGpuSetting<T>>, ConfigError>
where
    F: FnMut(&str) -> Result<T, ConfigError>,
{
    match raw {
        Some(s) => Ok(Some(PerGpuSetting::parse_list(field, s, parse_item)?)),
        None => Ok(None),
    }
}

fn parse_i32_range(field: &str, s: &str, min: i32, max: i32) -> Result<i32, ConfigError> {
    let v: i32 = s.parse().map_err(|_| ConfigError::SyntaxOrRange {
        field: field.to_string(),
        detail: format!("invalid integer '{s}'"),
    })?;
    if !(min..=max).contains(&v) {
        return Err(ConfigError::SyntaxOrRange {
            field: field.to_string(),
            detail: format!("{v} out of range ({min}..={max})"),
        });
    }
    Ok(v)
}

fn parse_u32_range(field: &str, s: &str, min: u32, max: u32) -> Result<u32, ConfigError> {
    let v: u32 = s.parse().map_err(|_| ConfigError::SyntaxOrRange {
        field: field.to_string(),
        detail: format!("invalid integer '{s}'"),
    })?;
    if !(min..=max).contains(&v) {
        return Err(ConfigError::SyntaxOrRange {
            field: field.to_string(),
            detail: format!("{v} out of range ({min}..={max})"),
        });
    }
    Ok(v)
}

fn parse_u8_range(field: &str, s: &str, min: u8, max: u8) -> Result<u8, ConfigError> {
    let v: u8 = s.parse().map_err(|_| ConfigError::SyntaxOrRange {
        field: field.to_string(),
        detail: format!("invalid integer '{s}'"),
    })?;
    if !(min..=max).contains(&v) {
        return Err(ConfigError::SyntaxOrRange {
            field: field.to_string(),
            detail: format!("{v} out of range ({min}..={max})"),
        });
    }
    Ok(v)
}

fn validate_pair_lt(
    low_name: &str,
    high_name: &str,
    low: &PerGpuSetting<u8>,
    high: &PerGpuSetting<u8>,
) -> Result<(), ConfigError> {
    let max_len = match (low, high) {
        (PerGpuSetting::Scalar(_), PerGpuSetting::Scalar(_)) => 1,
        (PerGpuSetting::PerSlot(a), PerGpuSetting::Scalar(_)) => a.len(),
        (PerGpuSetting::Scalar(_), PerGpuSetting::PerSlot(b)) => b.len(),
        (PerGpuSetting::PerSlot(a), PerGpuSetting::PerSlot(b)) => a.len().max(b.len()),
    };

    for idx in 0..max_len {
        if let (Some(&lo), Some(&hi)) = (low.get_for_index(idx), high.get_for_index(idx)) {
            if lo >= hi {
                return Err(ConfigError::Semantic {
                    detail: format!(
                        "{low_name} ({lo}) must be strictly less than {high_name} ({hi}) for GPU slot {idx}"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn derive_default_temp_start(stop: &PerGpuSetting<u8>) -> PerGpuSetting<u8> {
    match stop {
        PerGpuSetting::Scalar(v) => PerGpuSetting::Scalar(v.saturating_sub(10)),
        PerGpuSetting::PerSlot(slots) => PerGpuSetting::PerSlot(
            slots
                .iter()
                .map(|opt| opt.map(|v| v.saturating_sub(10)))
                .collect(),
        ),
    }
}

fn https_url_host_is_ip_literal(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    let host = if let Some(v6_rest) = authority.strip_prefix('[') {
        v6_rest.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    host.parse::<IpAddr>().is_ok() && !is_single_label_or_local_host(host)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_cli() -> CliOverrides {
        CliOverrides {
            urls: Some(vec!["stratum+tcp://127.0.0.1:3333".into()]),
            user: Some("prl1qtest".into()),
            ..Default::default()
        }
    }

    #[test]
    fn five_layer_precedence_and_provenance() {
        let mut env_map = std::collections::BTreeMap::new();
        env_map.insert("TOMINER_POOL".into(), "stratum+tcp://10.0.0.1:3333".into());
        env_map.insert("TOMINER_WALLET".into(), "env_wallet".into());
        env_map.insert("TOMINER_WORKER".into(), "env_worker".into());
        env_map.insert("TOMINER_API_KEY".into(), "secret".into());
        env_map.insert("TOMINER_API_CONTROL".into(), "config".into());
        let env = EnvConfig::from_env_map(&env_map).unwrap();

        let toml_cfg = TomlConfig {
            schema_version: 1,
            pool: TomlPoolConfig {
                urls: Some(vec!["stratum+tcp://10.0.0.2:3333".into()]),
                user: Some("toml_wallet".into()),
                worker: Some("toml_worker".into()),
                ..Default::default()
            },
            ..Default::default()
        };

        let overlay = ConfigOverlay::new(
            "127.0.0.1",
            Some(OverlayConfigSection {
                pools: Some(vec!["stratum+tcp://10.0.0.3:3333".into()]),
                user: Some("overlay_wallet".into()),
                worker: None,
                password: None,
            }),
            None,
        );

        let cli = CliOverrides {
            urls: Some(vec!["stratum+tcp://10.0.0.4:3333".into()]),
            ..Default::default()
        };

        let resolved = resolve_config(&cli, Some(&overlay), Some(&toml_cfg), &env).unwrap();
        // CLI wins for pools
        assert_eq!(resolved.pools[0].host, "10.0.0.4");
        assert_eq!(resolved.provenance.get("pools"), Some(ConfigSource::Cli));
        // Overlay wins for user (since api_control includes config)
        assert_eq!(resolved.identity.raw_user, "overlay_wallet");
        assert_eq!(resolved.provenance.get("user"), Some(ConfigSource::Overlay));
        // TOML wins for worker
        assert_eq!(
            resolved.identity.raw_worker.as_deref(),
            Some("toml_worker")
        );
        assert_eq!(
            resolved.provenance.get("worker"),
            Some(ConfigSource::ConfigToml)
        );
        // Env wins for api.key
        assert_eq!(resolved.provenance.get("api.key"), Some(ConfigSource::Env));
        // Default wins for job_timeout_secs
        assert_eq!(resolved.job_timeout_secs, 180);
        assert_eq!(
            resolved.provenance.get("job_timeout_secs"),
            Some(ConfigSource::Default)
        );
    }

    #[test]
    fn overlay_ignored_when_api_control_disables_config() {
        let env = EnvConfig::default();
        let toml_cfg = TomlConfig {
            schema_version: 1,
            pool: TomlPoolConfig {
                urls: Some(vec!["stratum+tcp://127.0.0.1:3333".into()]),
                user: Some("toml_wallet".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        let overlay = ConfigOverlay::new(
            "127.0.0.1",
            Some(OverlayConfigSection {
                user: Some("overlay_wallet".into()),
                ..Default::default()
            }),
            None,
        );

        let resolved =
            resolve_config(&CliOverrides::default(), Some(&overlay), Some(&toml_cfg), &env)
                .unwrap();
        assert_eq!(resolved.identity.raw_user, "toml_wallet");
        assert_eq!(
            resolved.provenance.get("user"),
            Some(ConfigSource::ConfigToml)
        );
    }

    #[test]
    fn per_gpu_empty_slot_syntax_preserves_none() {
        let parsed = PerGpuSetting::parse_list("gpu_core", "100,,200", |s| {
            parse_i32_range("gpu_core", s, -4000, 4000)
        })
        .unwrap();
        assert_eq!(parsed.get_for_index(0), Some(&100));
        assert_eq!(parsed.get_for_index(1), None);
        assert_eq!(parsed.get_for_index(2), Some(&200));
        assert_eq!(parsed.get_for_index(3), None);
    }

    #[test]
    fn proxy_parsing_and_redaction() {
        let p = ProxyConfig::parse(
            "socks5://alice:secret@127.0.0.1:1080",
            None,
            Some("override"),
            ProxyDnsMode::Remote,
        )
        .unwrap();
        assert_eq!(p.host, "127.0.0.1");
        assert_eq!(p.port, 1080);
        assert_eq!(p.username.as_deref(), Some("alice"));
        assert_eq!(p.password.as_deref(), Some("override"));
        assert_eq!(p.redacted_display(), "socks5://***@127.0.0.1:1080");

        let bare = ProxyConfig::parse("127.0.0.1:9050", None, None, ProxyDnsMode::Local).unwrap();
        assert_eq!(bare.redacted_display(), "socks5://127.0.0.1:9050");
    }

    #[test]
    fn semantic_tier2_and_syntax_tier1_validations() {
        let env = EnvConfig::default();

        // --api-control without key -> exit 1
        let mut c = base_cli();
        c.api_control = Some("all".into());
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_ERROR
        );

        // --api-control with -a 0 -> exit 1
        let mut c = base_cli();
        c.api_control = Some("pause".into());
        c.api_key = Some("secret".into());
        c.api_bind = Some("0".into());
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_ERROR
        );

        // temp_start >= temp_stop -> exit 1
        let mut c = base_cli();
        c.gpu_temp_stop = Some("75".into());
        c.gpu_temp_start = Some("75".into());
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_ERROR
        );

        // default temp_start = temp_stop - 10
        let mut c = base_cli();
        c.gpu_temp_stop = Some("80".into());
        let ok = resolve_config(&c, None, None, &env).unwrap();
        assert_eq!(ok.gpu_temp_start, Some(PerGpuSetting::Scalar(70)));

        // fan_min >= fan_max -> exit 1
        let mut c = base_cli();
        c.gpu_fan_min = Some("80".into());
        c.gpu_fan_max = Some("80".into());
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_ERROR
        );

        // --strict-thermals + --gpu-sensors-disable -> exit 1
        let mut c = base_cli();
        c.strict_thermals = Some(true);
        c.gpu_sensors_disable = Some(true);
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_ERROR
        );

        // Mixed device index + PCI -> exit 1
        let mut c = base_cli();
        c.devices = Some("0,01:00.0".into());
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_ERROR
        );

        // --dns-over-https strict rejects hostname --doh-url -> exit 1
        let mut c = base_cli();
        c.dns_over_https = Some("strict".into());
        c.doh_urls = Some(vec!["https://dns.google/resolve".into()]);
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_ERROR
        );

        // --dns-over-https strict rejects local pool host unless proxy-dns=remote or IP literal -> exit 1
        let mut c = base_cli();
        c.urls = Some(vec!["stratum+tcp://rig.local:3333".into()]);
        c.dns_over_https = Some("strict".into());
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_ERROR
        );

        // But with --proxy + --proxy-dns remote it is allowed.
        c.proxy = Some("socks5://127.0.0.1:1080".into());
        c.proxy_dns = Some("remote".into());
        assert!(resolve_config(&c, None, None, &env).is_ok());

        // Missing startup script -> exit 1
        let mut c = base_cli();
        c.startup_script = Some(PathBuf::from("/nonexistent/tominer-startup-hook.sh"));
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_ERROR
        );

        // --main-pool-reconnect 30s -> Tier 1 exit 2
        let mut c = base_cli();
        c.main_pool_reconnect = Some("30s".into());
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_CLI_ERROR
        );

        // --gpu-vddc-offset 50 -> Tier 1 exit 2
        let mut c = base_cli();
        c.gpu_vddc_offset = Some("50".into());
        assert_eq!(
            resolve_config(&c, None, None, &env).unwrap_err().exit_code(),
            EXIT_CLI_ERROR
        );
    }

    #[test]
    fn extended_config_defaults_validation_and_env_override() {
        let env = EnvConfig::default();
        let c = base_cli();
        let resolved = resolve_config(&c, None, None, &env).unwrap();
        assert_eq!(resolved.max_rejects, 5);
        assert_eq!(resolved.vram_budget_mib, None);
        assert_eq!(resolved.max_difficulty, None);
        assert_eq!(resolved.diff_factor, None);
        assert_eq!(resolved.watchdog_script, None);
        assert_eq!(resolved.devices_pci, None);
        assert!(!resolved.no_reset_on_exit);
        assert!(!resolved.iter_profile);
        assert!(!resolved.force_mclock_810);

        let mut vars = std::collections::BTreeMap::new();
        vars.insert("TOMINER_VRAM_BUDGET_MIB".into(), "4096".into());
        vars.insert("TOMINER_MAX_REJECTS".into(), "8".into());
        vars.insert("TOMINER_MAX_DIFFICULTY".into(), "1e6".into());
        vars.insert("TOMINER_DIFF_FACTOR".into(), "0.5".into());
        vars.insert("TOMINER_DEVICES_PCI".into(), "09:00.0,0000:0A:00.1".into());
        vars.insert("TOMINER_NO_RESET_ON_EXIT".into(), "true".into());
        vars.insert("TOMINER_ITER_PROFILE".into(), "1".into());
        vars.insert("TOMINER_FORCE_MCLOCK_810".into(), "yes".into());
        let env2 = EnvConfig::from_env_map(&vars).unwrap();

        let ext = ExtendedCliOverrides {
            max_rejects: Some(3),
            ..Default::default()
        };
        let resolved2 = resolve_config_with_ext(&c, Some(&ext), None, None, &env2).unwrap();
        assert_eq!(resolved2.vram_budget_mib, Some(4096));
        assert_eq!(resolved2.max_rejects, 3);
        assert_eq!(resolved2.max_difficulty, Some(1e6));
        assert_eq!(resolved2.diff_factor, Some(0.5));
        assert_eq!(
            resolved2.devices_pci,
            Some(vec!["0000:09:00.0".to_string(), "0000:0a:00.1".to_string()])
        );
        assert!(resolved2.no_reset_on_exit);
        assert!(resolved2.iter_profile);
        assert!(resolved2.force_mclock_810);

        let bad_ext = ExtendedCliOverrides {
            devices_pci: Some(vec!["not_a_pci".into()]),
            ..Default::default()
        };
        assert_eq!(
            resolve_config_with_ext(&c, Some(&bad_ext), None, None, &env)
                .unwrap_err()
                .exit_code(),
            EXIT_CLI_ERROR
        );
    }

    #[test]
    fn toml_gpu_overrides_are_validated_and_stored_on_resolved_config() {
        let env = EnvConfig::default();
        let cli = base_cli();
        let toml_cfg = TomlConfig {
            schema_version: 1,
            gpu: vec![
                TomlGpuConfig {
                    id: Some(0),
                    pci_bus_id: Some("01:00.0".into()),
                    oc_profile: Some("eco".into()),
                    lcore_mhz: Some(2100),
                    lmem_mhz: Some(405),
                    core_offset_mhz: Some(150),
                    mem_offset_mhz: Some(-500),
                    vddc_offset_mv: Some(-50),
                    power_limit: Some("75%".into()),
                    fan_pct: Some(65),
                    fan_target_c: Some(64),
                    fan_min_pct: Some(30),
                    fan_max_pct: Some(90),
                    temp_stop_c: Some(82),
                    temp_start_c: Some(70),
                    schedule: Some("08:00-23:00".into()),
                },
                TomlGpuConfig {
                    id: Some(1),
                    power_limit: Some("250W".into()),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        let resolved = resolve_config(&cli, None, Some(&toml_cfg), &env).unwrap();
        assert_eq!(resolved.gpu_overrides.len(), 2);

        let g0 = &resolved.gpu_overrides[0];
        let pci0 = PciBusId::parse("0000:01:00.0").unwrap();
        let pci1 = PciBusId::parse("0000:09:00.0").unwrap();
        assert_eq!(g0.id, Some(0));
        assert_eq!(g0.pci_bus_id, Some(pci0.clone()));
        assert_eq!(g0.oc_profile.as_deref(), Some("eco"));
        assert_eq!(g0.lcore_mhz, Some(2100));
        assert_eq!(g0.lmem_mhz, Some(405));
        assert_eq!(g0.core_offset_mhz, Some(150));
        assert_eq!(g0.mem_offset_mhz, Some(-500));
        assert_eq!(g0.vddc_offset_mv, Some(-50));
        assert_eq!(g0.power_limit, Some(PowerLimit::Percent(75)));
        assert_eq!(g0.fan_pct, Some(65));
        assert_eq!(g0.fan_target_c, Some(64));
        assert_eq!(g0.fan_min_pct, Some(30));
        assert_eq!(g0.fan_max_pct, Some(90));
        assert_eq!(g0.temp_stop_c, Some(82));
        assert_eq!(g0.temp_start_c, Some(70));
        assert!(g0.schedule.is_some());
        assert!(g0.matches_gpu(0, &pci0));
        assert!(!g0.matches_gpu(1, &pci0));
        assert!(!g0.matches_gpu(0, &pci1));

        let g1 = &resolved.gpu_overrides[1];
        assert_eq!(g1.power_limit, Some(PowerLimit::Watts(250)));
        assert!(g1.matches_gpu(1, &pci1));
        assert!(!g1.matches_gpu(0, &pci1));
    }

    #[test]
    fn toml_gpu_overrides_reject_all_out_of_range_and_semantic_errors() {
        let env = EnvConfig::default();
        let cli = base_cli();

        let bad_syntax_cases: Vec<TomlGpuConfig> = vec![
            TomlGpuConfig {
                pci_bus_id: Some("not-a-pci".into()),
                ..Default::default()
            },
            TomlGpuConfig {
                oc_profile: Some("   ".into()),
                ..Default::default()
            },
            TomlGpuConfig {
                lcore_mhz: Some(20_001),
                ..Default::default()
            },
            TomlGpuConfig {
                lmem_mhz: Some(30_001),
                ..Default::default()
            },
            TomlGpuConfig {
                core_offset_mhz: Some(4001),
                ..Default::default()
            },
            TomlGpuConfig {
                core_offset_mhz: Some(-4001),
                ..Default::default()
            },
            TomlGpuConfig {
                mem_offset_mhz: Some(30_001),
                ..Default::default()
            },
            TomlGpuConfig {
                vddc_offset_mv: Some(10),
                ..Default::default()
            },
            TomlGpuConfig {
                vddc_offset_mv: Some(-501),
                ..Default::default()
            },
            TomlGpuConfig {
                power_limit: Some("0W".into()),
                ..Default::default()
            },
            TomlGpuConfig {
                power_limit: Some("1001W".into()),
                ..Default::default()
            },
            TomlGpuConfig {
                power_limit: Some("25%".into()),
                ..Default::default()
            },
            TomlGpuConfig {
                fan_pct: Some(101),
                ..Default::default()
            },
            TomlGpuConfig {
                fan_target_c: Some(29),
                ..Default::default()
            },
            TomlGpuConfig {
                fan_target_c: Some(96),
                ..Default::default()
            },
            TomlGpuConfig {
                fan_min_pct: Some(101),
                ..Default::default()
            },
            TomlGpuConfig {
                fan_max_pct: Some(101),
                ..Default::default()
            },
            TomlGpuConfig {
                temp_stop_c: Some(39),
                ..Default::default()
            },
            TomlGpuConfig {
                temp_stop_c: Some(111),
                ..Default::default()
            },
            TomlGpuConfig {
                temp_start_c: Some(19),
                ..Default::default()
            },
            TomlGpuConfig {
                temp_start_c: Some(110),
                ..Default::default()
            },
            TomlGpuConfig {
                schedule: Some("bad-schedule".into()),
                ..Default::default()
            },
        ];

        for (idx, bad_gpu) in bad_syntax_cases.into_iter().enumerate() {
            let toml_cfg = TomlConfig {
                schema_version: 1,
                gpu: vec![bad_gpu],
                ..Default::default()
            };
            let err = resolve_config(&cli, None, Some(&toml_cfg), &env)
                .unwrap_err();
            assert_eq!(
                err.exit_code(),
                EXIT_CLI_ERROR,
                "case {idx} should fail with Tier 1 SyntaxOrRange (got {err:?})"
            );
        }

        // Semantic checks (exit 1): temp_start_c >= temp_stop_c, fan_min_pct >= fan_max_pct.
        for bad_sem in [
            TomlGpuConfig {
                id: Some(0),
                temp_stop_c: Some(80),
                temp_start_c: Some(80),
                ..Default::default()
            },
            TomlGpuConfig {
                id: Some(0),
                fan_min_pct: Some(80),
                fan_max_pct: Some(70),
                ..Default::default()
            },
        ] {
            let toml_cfg = TomlConfig {
                schema_version: 1,
                gpu: vec![bad_sem],
                ..Default::default()
            };
            let err = resolve_config(&cli, None, Some(&toml_cfg), &env).unwrap_err();
            assert_eq!(err.exit_code(), EXIT_ERROR);
        }
    }
}
