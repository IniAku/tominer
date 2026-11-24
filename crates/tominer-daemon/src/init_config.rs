//! Zero-prompt non-interactive `tominer init-config` generator.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use tominer_core::config::render_default_config_toml;
use tominer_core::exit_codes::{EXIT_CLI_ERROR, EXIT_ERROR, EXIT_OK};
use tominer_core::protocol::{PoolIdentity, PoolUri};

use crate::cli::InitConfigArgs;

fn write_config_restricted(path: &Path, contents: &str, force: bool) -> io::Result<()> {
    let mut opts = OpenOptions::new();
    opts.write(true);
    if force {
        opts.create(true).truncate(true);
    } else {
        opts.create_new(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }

    let mut file = opts.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(contents.as_bytes())?;
    file.sync_all()?;
    Ok(())
}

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

    if let Err(err) = write_config_restricted(&args.output, &rendered, args.force) {
        eprintln!(
            "error: failed to write '{}': {err}",
            args.output.display()
        );
        return EXIT_ERROR;
    }

    println!("Wrote default tominer configuration to {}", args.output.display());
    EXIT_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_config_writes_config_and_enforces_0600_on_unix() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("config.toml");

        let args = InitConfigArgs {
            output: out.clone(),
            force: false,
            url: Some("stratum+tcp://127.0.0.1:3333".into()),
            user: Some("prl1qtest".into()),
            worker: Some("rig0".into()),
        };
        assert_eq!(run_init_config(&args), EXIT_OK);
        assert!(out.is_file());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&out).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);

            // Widen permissions, then verify `--force` tightens back to `0o600`.
            fs::set_permissions(&out, fs::Permissions::from_mode(0o644)).unwrap();
        }

        let force_args = InitConfigArgs {
            force: true,
            ..args
        };
        assert_eq!(run_init_config(&force_args), EXIT_OK);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode_after = fs::metadata(&out).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode_after, 0o600);
        }
    }
}
