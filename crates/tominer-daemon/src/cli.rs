//! Fail-fast `clap` 4 CLI grammar and two-tier config resolution (`exit 2` vs `exit 1`).

use std::path::{Path, PathBuf};

use clap::{ArgAction, Args, Parser, Subcommand};
use tominer_core::config::{
    discover_config_toml, load_overlay, resolve_config_with_ext, CliOverrides, ConfigError,
    EnvConfig, ExtendedCliOverrides, ResolvedConfig,
};

/// Default maximum consecutive GPU fault/freeze restarts before exhausting budget.
pub const DEFAULT_MAX_GPU_RESTARTS: u32 = 5;

/// Default freeze watchdog timeout in seconds (`0` disables).
pub const DEFAULT_WATCHDOG_TIMEOUT_SECS: u64 = 120;

/// Default worker ramp-up stagger delay in seconds when `--enable-workers-ramp-up` is set.
pub const DEFAULT_RAMP_UP_DELAY_SECS: u64 = 2;

/// High-performance, 0% dev-fee PearlHash (PRL) GPU miner.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "tominer",
    version,
    about = "High-performance, 0% dev-fee PearlHash (PRL) GPU miner for NVIDIA (CUDA) and AMD (HIP)",
    subcommand_negates_reqs = true,
    args_conflicts_with_subcommands = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    #[command(flatten)]
    pub run: RunArgs,
}

/// Top-level `tominer` subcommands.
#[derive(Debug, Clone, Subcommand)]
pub enum Commands {
    /// Generate a commented, validated `config.toml` non-interactively (zero stdin prompts).
    InitConfig(InitConfigArgs),

    /// Run isolated single-GPU stabilized efficiency tuning sweep.
    Tune(TuneArgs),

    /// Run hardware detection, NVML/hwmon telemetry read, 3-tier self-test, and optional bounded VRAM/challenge checks.
    SelfTest(SelfTestArgs),
}

/// Arguments for `tominer self-test`.
#[derive(Debug, Clone, Args)]
pub struct SelfTestArgs {
    /// Explicit path to a SHA-256-verified `.prlkb` kernel bundle (default: auto-discover).
    #[arg(long, value_name = "PATH")]
    pub kernel_bundle: Option<PathBuf>,

    /// Exclude AMD GPUs.
    #[arg(long)]
    pub disable_gpu_amd: bool,

    /// Exclude NVIDIA GPUs.
    #[arg(long)]
    pub disable_gpu_nvidia: bool,

    /// Run a bounded 4-pass `vram_check` quarantine probe over N MiB (`0` skips).
    #[arg(long, default_value_t = 0, value_name = "MIB")]
    pub vram_check_mib: u64,

    /// Execute a GPU `pearl.challenge` (`difficulty = 16`) solve + CPU `blake3` verify.
    #[arg(long)]
    pub challenge: bool,

    /// Emit machine-readable JSON summary to stdout.
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `tominer init-config`.
#[derive(Debug, Clone, Args)]
pub struct InitConfigArgs {
    /// Destination path for generated `config.toml`.
    #[arg(long, default_value = "config.toml", value_name = "PATH")]
    pub output: PathBuf,

    /// Primary Stratum pool URL (`stratum+tcp://`, `stratum+ssl://`, `stratum+tls://`, `stratum+ssl-insecure://`).
    #[arg(long, value_name = "URL")]
    pub url: Option<String>,

    /// Verbatim pool wallet / user string.
    #[arg(long, value_name = "WALLET")]
    pub user: Option<String>,

    /// Worker name (no ASCII whitespace).
    #[arg(long, value_name = "NAME")]
    pub worker: Option<String>,

    /// Overwrite existing output file if present.
    #[arg(long)]
    pub force: bool,
}

/// Arguments for `tominer tune` isolated single-GPU efficiency sweep.
#[derive(Debug, Clone, Args)]
pub struct TuneArgs {
    /// Target GPU numeric index or PCI bus ID.
    #[arg(long, value_name = "ID_OR_PCI")]
    pub device: String,

    /// Optional path to `config.toml` for `[tuning]` defaults (`tune_loss_pct`, `oc_helper_socket`).
    #[arg(short = 'c', long = "config", value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Maximum tolerated hashrate loss percentage (`1.0..=25.0`, defaults to `TOMINER_TUNE_LOSS` / `config.toml` / `3.0`).
    #[arg(long, alias = "tune-loss", value_name = "PCT")]
    pub loss: Option<f64>,

    /// Measurement duration per step in seconds (`15..=120`).
    #[arg(long, default_value_t = 30, value_name = "SECS")]
    pub step_secs: u64,

    /// Thermal ceiling in Celsius (`50..=95`).
    #[arg(long, default_value_t = 80, value_name = "C")]
    pub temp_limit: u8,

    /// Optional state directory for tune checkpoints, OC baselines, and default tuned profiles.
    #[arg(long, value_name = "DIR")]
    pub state_dir: Option<PathBuf>,

    /// Optional output path for tuned TOML profile.
    #[arg(long, value_name = "PATH")]
    pub output: Option<PathBuf>,

    /// Optional `tominer-oc-helper` IPC socket path.
    #[arg(long, value_name = "PATH")]
    pub oc_helper_socket: Option<PathBuf>,

    /// Permit tuning even when power/temp telemetry is unavailable.
    #[arg(long)]
    pub allow_unmonitored: bool,

    /// Apply winning profile immediately after sweep.
    #[arg(long)]
    pub apply: bool,
}

/// Mining, device discovery, networking, API, telemetry, OC, and supervision CLI options.
#[derive(Debug, Clone, Default, Args)]
pub struct RunArgs {
    // ── Config & Pool ────────────────────────────────────────────────────────
    /// Explicit path to `config.toml` (missing or invalid file fails with exit 1).
    #[arg(short = 'c', long = "config", value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Pearl Stratum pool URI (repeatable for ordered failover).
    #[arg(short = 'o', long = "url", action = ArgAction::Append, value_name = "URL")]
    pub url: Vec<String>,

    /// Verbatim pool wallet / user string (never split on '.' or '/').
    #[arg(short = 'u', long = "user", value_name = "USER")]
    pub user: Option<String>,

    /// Verbatim pool password (default: "x").
    #[arg(short = 'p', long = "password", value_name = "PASS")]
    pub password: Option<String>,

    /// Worker name (no ASCII whitespace).
    #[arg(short = 'w', long = "worker", value_name = "WORKER")]
    pub worker: Option<String>,

    /// Force legacy Stratum V1 array `mining.authorize` upfront.
    #[arg(short = 'L', long = "legacy-auth")]
    pub legacy_auth: bool,

    /// Reconnect if no new job arrives within N seconds (0 disables; default 180).
    #[arg(short = 'j', long = "job-timeout", value_name = "SECS")]
    pub job_timeout: Option<u64>,

    /// Send `mining.ping` keepalive every 20 s (auto-disables if unsupported).
    #[arg(long = "keepalive")]
    pub keepalive: bool,

    /// Submit rotated-job stale shares instead of dropping locally.
    #[arg(long = "send-stales")]
    pub send_stales: bool,

    /// Failed connect attempts before rotating to next failover pool (0 = infinite).
    #[arg(long = "give-up-limit", value_name = "N")]
    pub give_up_limit: Option<u32>,

    /// Base reconnect backoff duration (`1s..=300s`, default `5s`).
    #[arg(long = "retry-time", value_name = "DUR")]
    pub retry_time: Option<String>,

    /// Primary pool probe interval while on failover (`0` disables, else `2m..=24h`, default `10m`).
    #[arg(long = "main-pool-reconnect", value_name = "DUR")]
    pub main_pool_reconnect: Option<String>,

    /// Opt-in periodic `mining.stats` push on user pool connection.
    #[arg(long = "report-stats")]
    pub report_stats: bool,

    /// Consecutive pool rejects before automatic failover (`0` disables; default `5`).
    #[arg(long = "max-rejects", value_name = "N")]
    pub max_rejects: Option<u32>,

    /// Disconnect/failover if pool difficulty exceeds this ceiling.
    #[arg(long = "max-difficulty", value_name = "DIFF")]
    pub max_difficulty: Option<f64>,

    /// Optional display/target multiplier for non-standard pool difficulty reporting.
    #[arg(long = "diff-factor", value_name = "FACTOR")]
    pub diff_factor: Option<f64>,

    // ── Devices & Topology ───────────────────────────────────────────────────
    /// GPU selector: `all`, numeric indices (`0,1`), or PCI bus IDs (`09:00.0`).
    #[arg(short = 'd', long = "devices", value_name = "FILTER")]
    pub devices: Option<String>,

    /// Explicit PCI BDF allowlist (comma-separated or repeatable, e.g. `01:00.0,09:00.0`).
    #[arg(long = "devices-pci", value_delimiter = ',', action = ArgAction::Append, value_name = "PCI_LIST")]
    pub devices_pci: Vec<String>,

    /// Optional per-GPU VRAM budget cap in MiB for `vram-guard` auto-geometry sizing.
    #[arg(long = "vram-budget-mib", alias = "vram-budget", value_name = "MIB")]
    pub vram_budget_mib: Option<u64>,

    /// Enumerate available AMD/NVIDIA GPUs to stdout and exit 0 (pipe-safe).
    #[arg(long = "list-devices")]
    pub list_devices: bool,

    /// Emit JSON (`schema_version: 1`) for `--list-devices`.
    #[arg(long = "json")]
    pub json: bool,

    /// Exclude AMD GPUs.
    #[arg(long = "disable-gpu-amd")]
    pub disable_gpu_amd: bool,

    /// Exclude NVIDIA GPUs.
    #[arg(long = "disable-gpu-nvidia")]
    pub disable_gpu_nvidia: bool,

    /// Spawn one isolated worker subprocess per GPU behind the supervisor broker.
    #[arg(long = "isolate-gpus")]
    pub isolate_gpus: bool,

    /// Stagger multi-GPU worker startup to reduce PSU inrush current.
    #[arg(long = "enable-workers-ramp-up")]
    pub enable_workers_ramp_up: bool,

    /// Delay in seconds between staggered GPU starts (`1..=60`, default `2`).
    #[arg(long = "ramp-up-delay", value_name = "SECS")]
    pub ramp_up_delay: Option<u64>,

    /// Mine and verify locally via CPU `pow_ref` without transmitting shares.
    #[arg(short = 'n', long = "dry-run")]
    pub dry_run: bool,

    /// Periodic console status table cadence in seconds (`0` disables, `5..=3600`).
    #[arg(short = 'i', long = "status-interval", value_name = "SECS")]
    pub status_interval: Option<u64>,

    /// Fixed UTC offset (`0`, `UTC`, `[+-]HH:MM` in `-14:00..=+14:00`; IANA names rejected).
    #[arg(long = "timezone", allow_hyphen_values = true, value_name = "OFFSET")]
    pub timezone: Option<String>,

    // ── Network Privacy (DoH & SOCKS5) ───────────────────────────────────────
    /// DNS-over-HTTPS mode (`off`, `on`, `strict`; bare `--dns-over-https` implies `on`).
    #[arg(
        long = "dns-over-https",
        num_args = 0..=1,
        default_missing_value = "on",
        value_name = "MODE"
    )]
    pub dns_over_https: Option<String>,

    /// Custom HTTPS DoH resolver endpoint URL (repeatable).
    #[arg(long = "doh-url", action = ArgAction::Append, value_name = "URL")]
    pub doh_url: Vec<String>,

    /// All-traffic SOCKS5 proxy (`socks5://[user:pass@]host:port` or `host:port`).
    #[arg(long = "proxy", value_name = "PROXY")]
    pub proxy: Option<String>,

    /// SOCKS5 proxy username override.
    #[arg(long = "proxy-user", value_name = "USER")]
    pub proxy_user: Option<String>,

    /// SOCKS5 proxy password override.
    #[arg(long = "proxy-pass", value_name = "PASS")]
    pub proxy_pass: Option<String>,

    /// SOCKS5 DNS resolution mode (`remote` | `local`).
    #[arg(long = "proxy-dns", value_name = "MODE")]
    pub proxy_dns: Option<String>,

    // ── Telemetry & Control API ──────────────────────────────────────────────
    /// HTTP API bind port or `host:port` (`0` disables; default `127.0.0.1:4068`).
    #[arg(short = 'a', long = "api-port", value_name = "BIND")]
    pub api_port: Option<String>,

    /// API authentication secret for `X-API-Key` / `Authorization: Bearer`.
    #[arg(long = "api-key", value_name = "KEY")]
    pub api_key: Option<String>,

    /// Comma-separated control capabilities (`pause,pool,config,oc` or `all`; requires `--api-key`).
    #[arg(long = "api-control", value_name = "LEVELS")]
    pub api_control: Option<String>,

    /// Enable opt-in static HTML dashboard at `GET /stats`.
    #[arg(long = "api-stats")]
    pub api_stats: bool,

    /// State directory for `0600` `config.overlay.json`, fault reports, and tuned profiles.
    #[arg(long = "state-dir", value_name = "PATH")]
    pub state_dir: Option<PathBuf>,

    // ── Logging & Console UX ─────────────────────────────────────────────────
    /// Log verbosity (`error`, `warn`, `info`, `debug`, `trace`).
    #[arg(short = 'l', long = "log-level", value_name = "LEVEL")]
    pub log_level: Option<String>,

    /// Log output format (`plain` | `json`).
    #[arg(long = "log-format", value_name = "FORMAT")]
    pub log_format: Option<String>,

    /// Plain/JSON non-ANSI rotating log file path.
    #[arg(short = 'f', long = "log-file", value_name = "PATH")]
    pub log_file: Option<PathBuf>,

    /// Append to `--log-file` instead of truncating on startup.
    #[arg(long = "log-append")]
    pub log_append: bool,

    /// Maximum log file size in MiB before rotation.
    #[arg(long = "log-max-size", value_name = "MIB")]
    pub log_max_size: Option<u32>,

    /// Maximum rotated log archive files to retain.
    #[arg(long = "log-max-files", value_name = "N")]
    pub log_max_files: Option<u32>,

    /// Log rotation policy (`size`, `daily`, `hourly`, `never`).
    #[arg(long = "log-rotation", value_name = "POLICY")]
    pub log_rotation: Option<String>,

    /// Suppress operator startup tips.
    #[arg(long = "no-tips")]
    pub no_tips: bool,

    /// Disable ANSI color escapes on stderr.
    #[arg(long = "no-color")]
    pub no_color: bool,

    // ── Per-GPU OC, Fan, Thermal & Schedule ──────────────────────────────────
    /// Per-GPU core clock offset in MHz (scalar or empty-slot comma list).
    #[arg(long = "gpu-core", allow_hyphen_values = true, value_name = "MHZ")]
    pub gpu_core: Option<String>,

    /// Delay in seconds before applying core OC after kernel warm-up (`0..=300`).
    #[arg(long = "gpu-core-delay", value_name = "SECS")]
    pub gpu_core_delay: Option<u64>,

    /// Per-GPU locked core clock in MHz.
    #[arg(long = "gpu-lcore", value_name = "MHZ")]
    pub gpu_lcore: Option<String>,

    /// Per-GPU memory clock offset in MHz.
    #[arg(long = "gpu-mem", allow_hyphen_values = true, value_name = "MHZ")]
    pub gpu_mem: Option<String>,

    /// Per-GPU locked memory clock in MHz (e.g. `405` or `810`).
    #[arg(long = "gpu-lmem", value_name = "MHZ")]
    pub gpu_lmem: Option<String>,

    /// Per-GPU power limit in Watts (`1..=1000`) or percent (`30%..=150%`).
    #[arg(long = "gpu-power", value_name = "LIMIT")]
    pub gpu_power: Option<String>,

    /// Per-GPU voltage offset in mV (`-500..=0`).
    #[arg(long = "gpu-vddc-offset", allow_hyphen_values = true, value_name = "MV")]
    pub gpu_vddc_offset: Option<String>,

    /// Per-GPU fixed fan speed percent (`0..=100`).
    #[arg(long = "gpu-fan", value_name = "PCT")]
    pub gpu_fan: Option<String>,

    /// Per-GPU closed-loop target temperature in Celsius (`0..=120`).
    #[arg(long = "gpu-fan-target", value_name = "C")]
    pub gpu_fan_target: Option<String>,

    /// Per-GPU minimum fan speed percent (`0..=100`, default `30`).
    #[arg(long = "gpu-fan-min", value_name = "PCT")]
    pub gpu_fan_min: Option<String>,

    /// Per-GPU maximum fan speed percent (`0..=100`, default `100`).
    #[arg(long = "gpu-fan-max", value_name = "PCT")]
    pub gpu_fan_max: Option<String>,

    /// Per-GPU thermal pause stop temperature in Celsius (`30..=120`).
    #[arg(long = "gpu-temp-stop", value_name = "C")]
    pub gpu_temp_stop: Option<String>,

    /// Per-GPU thermal resume start temperature in Celsius (`< stop`, default `stop - 10`).
    #[arg(long = "gpu-temp-start", value_name = "C")]
    pub gpu_temp_start: Option<String>,

    /// Pause GPU if thermal sensors become unavailable.
    #[arg(long = "strict-thermals")]
    pub strict_thermals: bool,

    /// Disable GPU sensor polling (incompatible with `--strict-thermals`).
    #[arg(long = "gpu-sensors-disable")]
    pub gpu_sensors_disable: bool,

    /// Critical OS/miner shutdown temperature in Celsius (`40..=125`).
    #[arg(long = "shutdown-temperature", value_name = "C")]
    pub shutdown_temperature: Option<u8>,

    /// Restore baseline GPU OC settings on exit.
    #[arg(long = "gpu-reset-oc")]
    pub gpu_reset_oc: bool,

    /// Per-GPU daily active schedule windows (`HH:MM-HH:MM[/...]`, supports midnight wrap).
    #[arg(long = "schedule", value_name = "WINDOWS")]
    pub schedule: Option<String>,

    /// Tier 1 local OC preset name (`eco`, `balanced`, `max`, or custom ID).
    #[arg(long = "oc-profile", value_name = "PROFILE")]
    pub oc_profile: Option<String>,

    /// Path to local `presets.toml` OC catalog.
    #[arg(long = "oc-config", value_name = "PATH")]
    pub oc_config: Option<PathBuf>,

    /// Log planned OC mutations without writing hardware registers.
    #[arg(long = "oc-dry-run")]
    pub oc_dry_run: bool,

    /// Path to optional `tominer-oc-helper` IPC socket / Named Pipe.
    #[arg(long = "oc-helper-socket", value_name = "PATH")]
    pub oc_helper_socket: Option<PathBuf>,

    /// Disable guarded internal NVML export-table 405/810 memory clock lock.
    #[arg(long = "no-internal-nvml")]
    pub no_internal_nvml: bool,

    /// Skip OC/fan rollback on clean `exit 0` (external OC managers; still rolls back on fault/thermal/freeze).
    #[arg(long = "no-reset-on-exit")]
    pub no_reset_on_exit: bool,

    /// Override Linux `405 MHz` memory clock policy to allow `810 MHz` NVML memory lock.
    #[arg(long = "force-mclock-810")]
    pub force_mclock_810: bool,

    /// Enable opt-in per-iteration GPU stage timing breakdown (`GET /stats`).
    #[arg(long = "iter-profile")]
    pub iter_profile: bool,

    // ── Lifecycle Hooks & Supervision ────────────────────────────────────────
    /// External script executed once by supervisor before worker spawn.
    #[arg(long = "startup-script", value_name = "PATH")]
    pub startup_script: Option<PathBuf>,

    /// External script executed when GPU restart budget is exhausted.
    #[arg(long = "reboot-script", value_name = "PATH")]
    pub reboot_script: Option<PathBuf>,

    /// External script executed after OC rollback when the freeze/hang watchdog triggers (`exit 74`).
    #[arg(long = "watchdog-script", value_name = "PATH")]
    pub watchdog_script: Option<PathBuf>,

    /// Abort with exit 1 if `--startup-script` exits non-zero.
    #[arg(long = "strict-hooks")]
    pub strict_hooks: bool,

    /// Maximum consecutive GPU fault/freeze restarts before retiring (`0..=100`, default `5`).
    #[arg(long = "max-gpu-restarts", value_name = "N")]
    pub max_gpu_restarts: Option<u32>,

    /// GPU thread freeze watchdog timeout in seconds (`0` disables, else `10..=3600`, default `120`).
    #[arg(long = "watchdog-timeout", value_name = "SECS")]
    pub watchdog_timeout: Option<u64>,

    /// Explicit path to a SHA-256-verified `.prlkb` kernel bundle (default: auto-discover).
    #[arg(long = "kernel-bundle", value_name = "PATH")]
    pub kernel_bundle: Option<PathBuf>,
}

/// Daemon-only supervision knobs extracted alongside [`ResolvedConfig`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonRuntimeOpts {
    pub ramp_up_delay_secs: u64,
    pub strict_hooks: bool,
    pub max_gpu_restarts: u32,
    pub watchdog_timeout_secs: u64,
    pub no_internal_nvml: bool,
    pub kernel_bundle: Option<PathBuf>,
}

impl RunArgs {
    /// Converts parsed CLI flags into [`CliOverrides`] for `tominer_core::config::resolve_config`.
    ///
    /// Boolean flags only populate `Some(true)` when explicitly set on the command line so
    /// lower-precedence layers (`config.toml`, `TOMINER_*`) remain intact when omitted.
    pub fn to_cli_overrides(&self) -> CliOverrides {
        CliOverrides {
            urls: (!self.url.is_empty()).then(|| self.url.clone()),
            user: self.user.clone(),
            worker: self.worker.clone(),
            password: self.password.clone(),
            legacy_auth: self.legacy_auth.then_some(true),
            job_timeout_secs: self.job_timeout,
            keepalive: self.keepalive.then_some(true),
            send_stales: self.send_stales.then_some(true),
            give_up_limit: self.give_up_limit,
            retry_time: self.retry_time.clone(),
            main_pool_reconnect: self.main_pool_reconnect.clone(),
            report_stats: self.report_stats.then_some(true),

            dns_over_https: self.dns_over_https.clone(),
            doh_urls: (!self.doh_url.is_empty()).then(|| self.doh_url.clone()),
            proxy: self.proxy.clone(),
            proxy_user: self.proxy_user.clone(),
            proxy_pass: self.proxy_pass.clone(),
            proxy_dns: self.proxy_dns.clone(),

            api_bind: self.api_port.clone(),
            api_key: self.api_key.clone(),
            api_control: self.api_control.clone(),
            api_stats_html: self.api_stats.then_some(true),
            state_dir: self.state_dir.clone(),

            devices: self.devices.clone(),
            disable_gpu_amd: self.disable_gpu_amd.then_some(true),
            disable_gpu_nvidia: self.disable_gpu_nvidia.then_some(true),
            isolate_gpus: self.isolate_gpus.then_some(true),
            enable_workers_ramp_up: self.enable_workers_ramp_up.then_some(true),
            dry_run: self.dry_run.then_some(true),
            status_interval_secs: self.status_interval,
            timezone: self.timezone.clone(),

            log_level: self.log_level.clone(),
            log_format: self.log_format.clone(),
            log_file: self.log_file.clone(),
            log_append: self.log_append.then_some(true),
            log_max_size_mb: self.log_max_size,
            log_max_files: self.log_max_files,
            log_rotation: self.log_rotation.clone(),
            no_tips: self.no_tips.then_some(true),
            no_color: self.no_color.then_some(true),

            gpu_core: self.gpu_core.clone(),
            gpu_core_delay_secs: self.gpu_core_delay,
            gpu_lcore: self.gpu_lcore.clone(),
            gpu_mem: self.gpu_mem.clone(),
            gpu_lmem: self.gpu_lmem.clone(),
            gpu_power: self.gpu_power.clone(),
            gpu_vddc_offset: self.gpu_vddc_offset.clone(),
            gpu_fan: self.gpu_fan.clone(),
            gpu_fan_target: self.gpu_fan_target.clone(),
            gpu_fan_min: self.gpu_fan_min.clone(),
            gpu_fan_max: self.gpu_fan_max.clone(),
            gpu_temp_stop: self.gpu_temp_stop.clone(),
            gpu_temp_start: self.gpu_temp_start.clone(),
            strict_thermals: self.strict_thermals.then_some(true),
            shutdown_temperature_c: self.shutdown_temperature,
            gpu_sensors_disable: self.gpu_sensors_disable.then_some(true),
            gpu_reset_oc: self.gpu_reset_oc.then_some(true),
            schedule: self.schedule.clone(),

            oc_profile: self.oc_profile.clone(),
            oc_config: self.oc_config.clone(),
            oc_dry_run: self.oc_dry_run.then_some(true),
            oc_helper_socket: self.oc_helper_socket.clone(),
            tune_loss_pct: None,

            startup_script: self.startup_script.clone(),
            reboot_script: self.reboot_script.clone(),
        }
    }

    /// Converts Wave-2 CLI flags into [`ExtendedCliOverrides`] for `resolve_config_with_ext`.
    pub fn to_extended_cli_overrides(&self) -> ExtendedCliOverrides {
        let devices_pci = (!self.devices_pci.is_empty()).then(|| {
            self.devices_pci
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        });
        ExtendedCliOverrides {
            vram_budget_mib: self.vram_budget_mib,
            max_rejects: self.max_rejects,
            max_difficulty: self.max_difficulty,
            diff_factor: self.diff_factor,
            watchdog_script: self.watchdog_script.clone(),
            devices_pci,
            no_reset_on_exit: self.no_reset_on_exit.then_some(true),
            iter_profile: self.iter_profile.then_some(true),
            force_mclock_810: self.force_mclock_810.then_some(true),
        }
    }

    /// Validates daemon-specific Tier 1 numeric ranges and returns [`DaemonRuntimeOpts`].
    pub fn validate_daemon_opts(&self) -> Result<DaemonRuntimeOpts, ConfigError> {
        let ramp_up_delay_secs = self.ramp_up_delay.unwrap_or(DEFAULT_RAMP_UP_DELAY_SECS);
        if !(1..=60).contains(&ramp_up_delay_secs) {
            return Err(ConfigError::SyntaxOrRange {
                field: "ramp_up_delay".to_string(),
                detail: format!("{ramp_up_delay_secs}s out of range (1..=60)"),
            });
        }

        let max_gpu_restarts = self.max_gpu_restarts.unwrap_or(DEFAULT_MAX_GPU_RESTARTS);
        if max_gpu_restarts > 100 {
            return Err(ConfigError::SyntaxOrRange {
                field: "max_gpu_restarts".to_string(),
                detail: format!("{max_gpu_restarts} exceeds max 100"),
            });
        }

        let watchdog_timeout_secs = self
            .watchdog_timeout
            .unwrap_or(DEFAULT_WATCHDOG_TIMEOUT_SECS);
        if watchdog_timeout_secs > 0 && !(10..=3600).contains(&watchdog_timeout_secs) {
            return Err(ConfigError::SyntaxOrRange {
                field: "watchdog_timeout".to_string(),
                detail: format!("{watchdog_timeout_secs}s must be 0 (disabled) or in 10..=3600"),
            });
        }

        Ok(DaemonRuntimeOpts {
            ramp_up_delay_secs,
            strict_hooks: self.strict_hooks,
            max_gpu_restarts,
            watchdog_timeout_secs,
            no_internal_nvml: self.no_internal_nvml,
            kernel_bundle: self.kernel_bundle.clone(),
        })
    }

    /// Resolves all 5 configuration layers (`CLI > overlay > config.toml > TOMINER_* > defaults`)
    /// relative to `cwd`.
    pub fn resolve_all(
        &self,
        cwd: &Path,
    ) -> Result<(ResolvedConfig, DaemonRuntimeOpts), ConfigError> {
        let daemon_opts = self.validate_daemon_opts()?;
        let env_cfg = EnvConfig::from_env()?;

        let explicit_toml = self.config.as_deref().or(env_cfg.config_path.as_deref());
        let toml_loaded = discover_config_toml(explicit_toml, cwd)?;
        let toml_ref = toml_loaded.as_ref().map(|(_, cfg)| cfg);

        // Determine state_dir before loading config.overlay.json.
        let effective_state_dir = self
            .state_dir
            .clone()
            .or_else(|| toml_ref.and_then(|t| t.api.state_dir.clone()))
            .or_else(|| env_cfg.state_dir.clone())
            .unwrap_or_else(|| PathBuf::from("."));

        let overlay = load_overlay(&effective_state_dir)?;
        let cli_overrides = self.to_cli_overrides();
        let ext_overrides = self.to_extended_cli_overrides();
        let resolved = resolve_config_with_ext(
            &cli_overrides,
            Some(&ext_overrides),
            overlay.as_ref(),
            toml_ref,
            &env_cfg,
        )?;
        Ok((resolved, daemon_opts))
    }
}
