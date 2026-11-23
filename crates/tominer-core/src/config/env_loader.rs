//! `TOMINER_*` environment variable loader for layer 4 of config precedence.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::config::ConfigError;

/// Parsed `TOMINER_*` environment configuration values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EnvConfig {
    pub pools: Option<Vec<String>>,
    pub user: Option<String>,
    pub password: Option<String>,
    pub worker: Option<String>,
    pub config_path: Option<PathBuf>,

    pub devices: Option<String>,
    pub disable_gpu_amd: Option<bool>,
    pub disable_gpu_nvidia: Option<bool>,
    pub isolate_gpus: Option<bool>,
    pub enable_workers_ramp_up: Option<bool>,
    pub status_interval_secs: Option<u64>,
    pub job_timeout_secs: Option<u64>,
    pub timezone: Option<String>,
    pub dry_run: Option<bool>,
    pub keepalive: Option<bool>,
    pub send_stales: Option<bool>,
    pub legacy_auth: Option<bool>,
    pub give_up_limit: Option<u32>,
    pub retry_time: Option<String>,
    pub main_pool_reconnect: Option<String>,
    pub report_stats: Option<bool>,
    pub max_rejects: Option<u32>,
    pub max_difficulty: Option<f64>,
    pub diff_factor: Option<f64>,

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

    pub log_level: Option<String>,
    pub log_format: Option<String>,
    pub log_file: Option<PathBuf>,
    pub log_append: Option<bool>,
    pub log_max_size_mb: Option<u32>,
    pub log_max_files: Option<u32>,
    pub log_rotation: Option<String>,
    pub no_tips: Option<bool>,
    pub no_color: Option<bool>,
    pub env_no_color: Option<String>,
    pub env_force_color: Option<String>,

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
    pub watchdog_script: Option<PathBuf>,
    pub vram_budget_mib: Option<u64>,
    pub devices_pci: Option<Vec<String>>,
    pub no_reset_on_exit: Option<bool>,
    pub iter_profile: Option<bool>,
    pub force_mclock_810: Option<bool>,
}

impl EnvConfig {
    /// Reads `TOMINER_*` (plus standard `NO_COLOR` / `FORCE_COLOR`) from the current process env.
    pub fn from_env() -> Result<Self, ConfigError> {
        let map: BTreeMap<String, String> = std::env::vars().collect();
        Self::from_env_map(&map)
    }

    /// Parses `TOMINER_*` variables from a caller-supplied map (deterministic for unit tests).
    pub fn from_env_map(vars: &BTreeMap<String, String>) -> Result<Self, ConfigError> {
        let mut cfg = Self {
            pools: get_csv(vars, "TOMINER_POOL"),
            user: get_non_empty(vars, "TOMINER_WALLET"),
            password: vars.get("TOMINER_PASSWORD").cloned(),
            worker: get_non_empty(vars, "TOMINER_WORKER"),
            config_path: get_non_empty(vars, "TOMINER_CONFIG").map(PathBuf::from),
            devices: get_non_empty(vars, "TOMINER_DEVICES"),
            disable_gpu_amd: parse_opt_bool(vars, "TOMINER_DISABLE_GPU_AMD")?,
            disable_gpu_nvidia: parse_opt_bool(vars, "TOMINER_DISABLE_GPU_NVIDIA")?,
            isolate_gpus: parse_opt_bool(vars, "TOMINER_ISOLATE_GPUS")?,
            enable_workers_ramp_up: parse_opt_bool(vars, "TOMINER_RAMP_UP")?,
            status_interval_secs: parse_opt_num(vars, "TOMINER_STATUS_INTERVAL")?,
            job_timeout_secs: parse_opt_num(vars, "TOMINER_JOB_TIMEOUT")?,
            timezone: get_non_empty(vars, "TOMINER_TIMEZONE"),
            dry_run: parse_opt_bool(vars, "TOMINER_DRY_RUN")?,
            keepalive: parse_opt_bool(vars, "TOMINER_KEEPALIVE")?,
            send_stales: parse_opt_bool(vars, "TOMINER_SEND_STALES")?,
            legacy_auth: parse_opt_bool(vars, "TOMINER_LEGACY_AUTH")?,
            give_up_limit: parse_opt_num(vars, "TOMINER_GIVE_UP_LIMIT")?,
            retry_time: get_non_empty(vars, "TOMINER_RETRY_TIME"),
            main_pool_reconnect: get_non_empty(vars, "TOMINER_MAIN_POOL_RECONNECT"),
            report_stats: parse_opt_bool(vars, "TOMINER_REPORT_STATS")?,
            max_rejects: parse_opt_num(vars, "TOMINER_MAX_REJECTS")?,
            max_difficulty: parse_opt_num(vars, "TOMINER_MAX_DIFFICULTY")?,
            diff_factor: parse_opt_num(vars, "TOMINER_DIFF_FACTOR")?,
            dns_over_https: get_non_empty(vars, "TOMINER_DNS_OVER_HTTPS"),
            doh_urls: get_csv(vars, "TOMINER_DOH_URL"),
            proxy: get_non_empty(vars, "TOMINER_PROXY"),
            proxy_user: get_non_empty(vars, "TOMINER_PROXY_USER"),
            proxy_pass: get_non_empty(vars, "TOMINER_PROXY_PASS"),
            proxy_dns: get_non_empty(vars, "TOMINER_PROXY_DNS"),
            api_bind: get_non_empty(vars, "TOMINER_API_PORT"),
            // Empty TOMINER_API_KEY="" is explicitly treated as unset.
            api_key: get_non_empty(vars, "TOMINER_API_KEY"),
            api_control: get_non_empty(vars, "TOMINER_API_CONTROL"),
            api_stats_html: parse_opt_bool(vars, "TOMINER_API_STATS_HTML")?,
            state_dir: get_non_empty(vars, "TOMINER_STATE_DIR").map(PathBuf::from),
            log_level: get_non_empty(vars, "TOMINER_LOG_LEVEL"),
            log_format: get_non_empty(vars, "TOMINER_LOG_FORMAT"),
            log_file: get_non_empty(vars, "TOMINER_LOG_FILE").map(PathBuf::from),
            log_append: parse_opt_bool(vars, "TOMINER_LOG_APPEND")?,
            log_max_size_mb: parse_opt_num(vars, "TOMINER_LOG_MAX_SIZE")?,
            log_max_files: parse_opt_num(vars, "TOMINER_LOG_MAX_FILES")?,
            log_rotation: get_non_empty(vars, "TOMINER_LOG_ROTATION"),
            no_tips: parse_opt_bool(vars, "TOMINER_NO_TIPS")?,
            no_color: parse_opt_bool(vars, "TOMINER_NO_COLOR")?,
            env_no_color: vars.get("NO_COLOR").cloned(),
            env_force_color: vars.get("FORCE_COLOR").cloned(),
            gpu_core: get_non_empty(vars, "TOMINER_GPU_CORE"),
            gpu_core_delay_secs: parse_opt_num(vars, "TOMINER_GPU_CORE_DELAY")?,
            gpu_lcore: get_non_empty(vars, "TOMINER_GPU_LCORE"),
            gpu_mem: get_non_empty(vars, "TOMINER_GPU_MEM"),
            gpu_lmem: get_non_empty(vars, "TOMINER_GPU_LMEM"),
            gpu_power: get_non_empty(vars, "TOMINER_GPU_POWER"),
            gpu_vddc_offset: get_non_empty(vars, "TOMINER_GPU_VDDC_OFFSET"),
            gpu_fan: get_non_empty(vars, "TOMINER_GPU_FAN"),
            gpu_fan_target: get_non_empty(vars, "TOMINER_GPU_FAN_TARGET"),
            gpu_fan_min: get_non_empty(vars, "TOMINER_GPU_FAN_MIN"),
            gpu_fan_max: get_non_empty(vars, "TOMINER_GPU_FAN_MAX"),
            gpu_temp_stop: get_non_empty(vars, "TOMINER_GPU_TEMP_STOP"),
            gpu_temp_start: get_non_empty(vars, "TOMINER_GPU_TEMP_START"),
            strict_thermals: parse_opt_bool(vars, "TOMINER_STRICT_THERMALS")?,
            shutdown_temperature_c: parse_opt_num(vars, "TOMINER_SHUTDOWN_TEMP")?,
            gpu_sensors_disable: parse_opt_bool(vars, "TOMINER_GPU_SENSORS_DISABLE")?,
            gpu_reset_oc: parse_opt_bool(vars, "TOMINER_GPU_RESET_OC")?,
            schedule: get_non_empty(vars, "TOMINER_SCHEDULE"),
            oc_profile: get_non_empty(vars, "TOMINER_OC_PROFILE"),
            oc_config: get_non_empty(vars, "TOMINER_OC_CONFIG").map(PathBuf::from),
            oc_dry_run: parse_opt_bool(vars, "TOMINER_OC_DRY_RUN")?,
            oc_helper_socket: get_non_empty(vars, "TOMINER_OC_HELPER_SOCKET").map(PathBuf::from),
            tune_loss_pct: parse_opt_num(vars, "TOMINER_TUNE_LOSS")?,
            startup_script: get_non_empty(vars, "TOMINER_STARTUP_SCRIPT").map(PathBuf::from),
            reboot_script: get_non_empty(vars, "TOMINER_REBOOT_SCRIPT").map(PathBuf::from),
            watchdog_script: get_non_empty(vars, "TOMINER_WATCHDOG_SCRIPT").map(PathBuf::from),
            vram_budget_mib: parse_opt_num(vars, "TOMINER_VRAM_BUDGET_MIB")?,
            devices_pci: get_csv(vars, "TOMINER_DEVICES_PCI"),
            no_reset_on_exit: parse_opt_bool(vars, "TOMINER_NO_RESET_ON_EXIT")?,
            iter_profile: parse_opt_bool(vars, "TOMINER_ITER_PROFILE")?,
            force_mclock_810: parse_opt_bool(vars, "TOMINER_FORCE_MCLOCK_810")?,
        };

        if let Some(ref nc) = cfg.env_no_color {
            if !nc.is_empty() && cfg.no_color.is_none() {
                cfg.no_color = Some(true);
            }
        }

        Ok(cfg)
    }
}

fn get_non_empty(vars: &BTreeMap<String, String>, key: &str) -> Option<String> {
    vars.get(key)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn get_csv(vars: &BTreeMap<String, String>, key: &str) -> Option<Vec<String>> {
    let raw = get_non_empty(vars, key)?;
    let items: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if items.is_empty() {
        None
    } else {
        Some(items)
    }
}

fn parse_opt_bool(vars: &BTreeMap<String, String>, key: &str) -> Result<Option<bool>, ConfigError> {
    let Some(raw) = get_non_empty(vars, key) else {
        return Ok(None);
    };
    match raw.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(Some(true)),
        "false" | "0" | "no" | "off" => Ok(Some(false)),
        _ => Err(ConfigError::SyntaxOrRange {
            field: key.to_string(),
            detail: format!("invalid boolean '{raw}': expected true/false/1/0"),
        }),
    }
}

fn parse_opt_num<T>(vars: &BTreeMap<String, String>, key: &str) -> Result<Option<T>, ConfigError>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let Some(raw) = get_non_empty(vars, key) else {
        return Ok(None);
    };
    let val = raw.parse::<T>().map_err(|e| ConfigError::SyntaxOrRange {
        field: key.to_string(),
        detail: format!("invalid value '{raw}': {e}"),
    })?;
    Ok(Some(val))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_loader_parses_tominer_vars_and_treats_empty_api_key_as_unset() {
        let mut vars = BTreeMap::new();
        vars.insert(
            "TOMINER_POOL".into(),
            "stratum+tcp://127.0.0.1:3333, stratum+ssl://prl.kryptex.network:8048".into(),
        );
        vars.insert("TOMINER_WALLET".into(), "prl1qtest".into());
        vars.insert("TOMINER_API_KEY".into(), "".into());
        vars.insert("TOMINER_ISOLATE_GPUS".into(), "1".into());
        vars.insert("TOMINER_JOB_TIMEOUT".into(), "240".into());

        let env = EnvConfig::from_env_map(&vars).unwrap();
        assert_eq!(env.pools.as_ref().unwrap().len(), 2);
        assert_eq!(env.user.as_deref(), Some("prl1qtest"));
        assert_eq!(env.api_key, None);
        assert_eq!(env.isolate_gpus, Some(true));
        assert_eq!(env.job_timeout_secs, Some(240));
    }

    #[test]
    fn env_loader_rejects_invalid_bool() {
        let mut vars = BTreeMap::new();
        vars.insert("TOMINER_DRY_RUN".into(), "maybe".into());
        let err = EnvConfig::from_env_map(&vars).unwrap_err();
        assert_eq!(err.exit_code(), crate::exit_codes::EXIT_CLI_ERROR);
    }
}
