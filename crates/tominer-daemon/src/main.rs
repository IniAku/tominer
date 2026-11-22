//! `tominer` daemon entry point: CLI dispatch, `init-config`, `--list-devices`,
//! supervisor, `--isolate-gpus` broker, and worker runtime.

mod broker;
mod cli;
mod gpu_runtime;
mod init_config;
mod list_devices;
mod supervisor;
mod worker;

use std::process;

use clap::error::ErrorKind;
use clap::Parser;
use tominer_core::exit_codes::{EXIT_CLI_ERROR, EXIT_OK};

use crate::cli::{Cli, Commands};
use crate::supervisor::ENV_INTERNAL_WORKER;

fn main() {
    let code = run();
    process::exit(code);
}

fn run() -> i32 {
    let cli = match Cli::try_parse() {
        Ok(parsed) => parsed,
        Err(err) => {
            let is_clean = matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            );
            let _ = err.print();
            return if is_clean { EXIT_OK } else { EXIT_CLI_ERROR };
        }
    };

    if let Some(subcmd) = cli.command {
        return match subcmd {
            Commands::InitConfig(args) => init_config::run_init_config(&args),
            Commands::Tune(args) => {
                if !args.loss.is_finite() || !(1.0..=25.0).contains(&args.loss) {
                    eprintln!(
                        "error: invalid --loss {}: must be in 1.0..=25.0",
                        args.loss
                    );
                    return EXIT_CLI_ERROR;
                }
                if !(15..=120).contains(&args.step_secs) {
                    eprintln!(
                        "error: invalid --step-secs {}: must be in 15..=120",
                        args.step_secs
                    );
                    return EXIT_CLI_ERROR;
                }
                if !(50..=95).contains(&args.temp_limit) {
                    eprintln!(
                        "error: invalid --temp-limit {}: must be in 50..=95",
                        args.temp_limit
                    );
                    return EXIT_CLI_ERROR;
                }
                eprintln!(
                    "tominer tune (device={}, loss={}%) is scheduled for Milestone M3 (Thermal/OC/Autotuner).",
                    args.device, args.loss
                );
                EXIT_OK
            }
        };
    }

    if cli.run.list_devices {
        return list_devices::run_list_devices(
            cli.run.json,
            cli.run.disable_gpu_amd,
            cli.run.disable_gpu_nvidia,
        );
    }

    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let (resolved, daemon_opts) = match cli.run.resolve_all(&cwd) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("error: {err}");
            return err.exit_code();
        }
    };

    if std::env::var(ENV_INTERNAL_WORKER).as_deref() == Ok("1") {
        return worker::run_worker(resolved, daemon_opts);
    }

    if resolved.isolate_gpus {
        broker::run_isolated_broker(&cli.run, resolved, daemon_opts, &cwd)
    } else {
        supervisor::run_shared_supervisor(&cli.run, resolved, daemon_opts, &cwd)
    }
}
