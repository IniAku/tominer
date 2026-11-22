//! Zero-prompt non-interactive `tominer init-config` generator.

use std::fs;

use tominer_core::config::render_default_config_toml;
use tominer_core::exit_codes::{EXIT_CLI_ERROR, EXIT_ERROR, EXIT_OK};
use tominer_core::protocol::{PoolIdentity, PoolUri};

use crate::cli::InitConfigArgs;

/// Validates optional `--url`, `--user`, `--worker` upfront and writes an annotated
/// `config.toml` without ever reading `stdin`.
pub fn run_init_config(args: &InitConfigArgs) -> i32 {
    if let Some(ref raw_url) = args.url {
        if let Err(err) = PoolUri::parse(raw_url) {
            eprintln!("error: invalid --url '{raw_url}': {err}");
            return EXIT_CLI_ERROR;
        }
    }

    if let Some(ref raw_user) = args.user {
        if let Err(err) = PoolIdentity::resolve(raw_user, args.worker.as_deref()) {
            eprintln!("error: invalid --user/--worker: {err}");
            return EXIT_CLI_ERROR;
        }
    } else if let Some(ref raw_worker) = args.worker {
        if raw_worker.bytes().any(|b| b.is_ascii_whitespace()) {
            eprintln!(
                "error: invalid --worker '{raw_worker}': worker must not contain ASCII whitespace"
            );
            return EXIT_CLI_ERROR;
        }
    }

    if args.output.exists() && !args.force {
        eprintln!(
            "error: output file '{}' already exists (pass --force to overwrite)",
            args.output.display()
        );
        return EXIT_ERROR;
    }

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(err) = fs::create_dir_all(parent) {
                eprintln!(
                    "error: failed to create parent directory '{}': {err}",
                    parent.display()
                );
                return EXIT_ERROR;
            }
        }
    }

    let rendered = render_default_config_toml(
        args.url.as_deref(),
        args.user.as_deref(),
        args.worker.as_deref(),
    );

    if let Err(err) = fs::write(&args.output, rendered) {
        eprintln!(
            "error: failed to write '{}': {err}",
            args.output.display()
        );
        return EXIT_ERROR;
    }

    println!("Wrote default tominer configuration to {}", args.output.display());
    EXIT_OK
}
