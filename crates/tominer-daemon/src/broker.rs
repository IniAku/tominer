//! `--isolate-gpus` multi-worker supervisor broker.
//!
//! Spawns one isolated worker subprocess per selected GPU (`TOMINER_INTERNAL_ISOLATE_GPU=<pci>`),
//! multiplexes `PRLI` IPC, restarts ONLY a faulted worker (`exit 72`/`74`) while healthy sibling
//! workers remain running uninterrupted, and exits `70` only when 0 healthy workers remain.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

use tominer_core::config::{DeviceFilter, ResolvedConfig};
use tominer_core::exit_codes::{
    classify_wait_status, ExitClassification, EXIT_ALL_GPUS_RETIRED, EXIT_CLI_ERROR, EXIT_ERROR,
    EXIT_OK,
};
use tominer_core::ipc::{read_frame, ShutdownReason, WorkerToSupervisor};
#[cfg(feature = "test-harness")]
use tominer_core::types::PciBusId;

use crate::cli::{DaemonRuntimeOpts, RunArgs};
use crate::list_devices::discover_devices;
use crate::supervisor::{
    effective_clean_run_secs, effective_max_reconfigs_per_hour, effective_stale_log_secs,
    install_signal_handlers, prune_reconfig_window, purge_stale_reports, read_fault_report_pci,
    read_freeze_report_pci, run_reboot_hook_if_configured, run_startup_hook_if_configured,
    shutdown_requested, spawn_worker_process, SpawnedWorker, WorkerSpawnSpec, SHUTDOWN_GRACE_SECS,
};

struct ManagedSlot {
    pci: String,
    worker: Option<SpawnedWorker>,
    spawned_at: Instant,
    fault_count: u32,
    freeze_count: u32,
    vram_quarantine_required: bool,
    retired: bool,
    cleanly_exited: bool,
    last_ipc_fault_pci: Option<String>,
    last_ipc_freeze_pci: Option<String>,
}

/// Resolves the list of PCI bus IDs to spawn isolated workers for.
fn resolve_target_pcis(cfg: &ResolvedConfig) -> Vec<String> {
    #[cfg(feature = "test-harness")]
    if let Ok(raw) = std::env::var("TOMINER_TEST_ISOLATE_DEVICES") {
        let synthetic: Vec<String> = raw
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| {
                PciBusId::parse(s)
                    .map(|p| p.as_str().to_string())
                    .unwrap_or_else(|_| s.to_string())
            })
            .collect();
        if !synthetic.is_empty() {
            return synthetic;
        }
    }

    let discovered = discover_devices(cfg.disable_gpu_amd, cfg.disable_gpu_nvidia);
    match &cfg.devices {
        DeviceFilter::All => discovered
            .into_iter()
            .map(|d| d.pci_bus_id.as_str().to_string())
            .collect(),
        DeviceFilter::Indices(indices) => discovered
            .into_iter()
            .filter(|d| indices.contains(&d.id))
            .map(|d| d.pci_bus_id.as_str().to_string())
            .collect(),
        DeviceFilter::PciIds(pcis) => {
            let matched: Vec<String> = discovered
                .into_iter()
                .filter(|d| pcis.contains(&d.pci_bus_id))
                .map(|d| d.pci_bus_id.as_str().to_string())
                .collect();
            if matched.is_empty() {
                pcis.iter().map(|p| p.as_str().to_string()).collect()
            } else {
                matched
            }
        }
    }
}

/// Runs the `--isolate-gpus` multi-worker supervisor broker loop.
pub fn run_isolated_broker(
    run_args: &RunArgs,
    initial_cfg: ResolvedConfig,
    daemon_opts: DaemonRuntimeOpts,
    cwd: &Path,
) -> i32 {
    install_signal_handlers();

    let mut cfg = initial_cfg;
    if let Err(code) = run_startup_hook_if_configured(&cfg, &daemon_opts) {
        return code;
    }

    let _ = fs::create_dir_all(&cfg.state_dir);
    let _ = purge_stale_reports(&cfg.state_dir, effective_stale_log_secs());

    let target_pcis = resolve_target_pcis(&cfg);
    if target_pcis.is_empty() {
        eprintln!("error: no usable GPUs found for --isolate-gpus");
        return EXIT_ALL_GPUS_RETIRED;
    }

    let mut slots: Vec<ManagedSlot> = target_pcis
        .into_iter()
        .map(|pci| ManagedSlot {
            pci,
            worker: None,
            spawned_at: Instant::now(),
            fault_count: 0,
            freeze_count: 0,
            vram_quarantine_required: false,
            retired: false,
            cleanly_exited: false,
            last_ipc_fault_pci: None,
            last_ipc_freeze_pci: None,
        })
        .collect();

    let mut reconfig_timestamps: Vec<Instant> = Vec::new();
    let mut spawn_seq: u32 = 0;

    // Initial spawn of all GPU workers (with optional PSU inrush ramp-up stagger).
    for (idx, slot) in slots.iter_mut().enumerate() {
        if idx > 0 && cfg.enable_workers_ramp_up {
            std::thread::sleep(Duration::from_secs(daemon_opts.ramp_up_delay_secs));
        }
        spawn_seq = spawn_seq.wrapping_add(1);
        if let Err(err) = spawn_slot(slot, &cfg, spawn_seq, &reconfig_timestamps) {
            eprintln!("error: failed to spawn isolated worker for {}: {err}", slot.pci);
            slot.retired = true;
        }
    }

    loop {
        if shutdown_requested() {
            terminate_all_slots(&mut slots, ShutdownReason::Signal);
            return EXIT_OK;
        }

        let mut reload_requested = false;

        for slot in &mut slots {
            let Some(ref mut worker) = slot.worker else {
                continue;
            };

            // Drain any pending IPC frames non-blockingly / short-timeout.
            #[cfg(unix)]
            {
                let _ = worker
                    .ipc
                    .set_read_timeout(Some(Duration::from_millis(5)));
                match read_frame::<_, WorkerToSupervisor>(&mut worker.ipc) {
                    Ok((_, env)) => match env.body {
                        WorkerToSupervisor::FaultReport { pci_bus_id, .. } => {
                            slot.last_ipc_fault_pci = Some(pci_bus_id);
                        }
                        WorkerToSupervisor::FreezeReport { pci_bus_id, .. } => {
                            slot.last_ipc_freeze_pci = Some(pci_bus_id);
                        }
                        _ => {}
                    },
                    Err(tominer_core::ipc::IpcError::Io(ref ioe))
                        if matches!(
                            ioe.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) => {}
                    Err(_) => {}
                }
            }

            let status = match worker.child.try_wait() {
                Ok(Some(st)) => st,
                Ok(None) => continue,
                Err(_) => {
                    slot.worker = None;
                    slot.retired = true;
                    continue;
                }
            };

            let fault_path = worker.fault_report_path.clone();
            let freeze_path = worker.freeze_report_path.clone();
            slot.worker = None;

            let elapsed_secs = slot.spawned_at.elapsed().as_secs();
            let classification = classify_wait_status(status);

            match classification {
                ExitClassification::Clean => {
                    slot.cleanly_exited = true;
                }
                ExitClassification::CliError => {
                    terminate_all_slots(&mut slots, ShutdownReason::SupervisorShutdown);
                    return EXIT_CLI_ERROR;
                }
                ExitClassification::Error | ExitClassification::AllGpusRetired => {
                    slot.retired = true;
                }
                ExitClassification::GpuFault | ExitClassification::Signal(_) => {
                    let _ = purge_stale_reports(&cfg.state_dir, effective_stale_log_secs());
                    let failed_pci = read_fault_report_pci(&fault_path)
                        .or_else(|| slot.last_ipc_fault_pci.take())
                        .unwrap_or_else(|| slot.pci.clone());

                    if elapsed_secs >= effective_clean_run_secs() {
                        slot.fault_count = 0;
                        slot.freeze_count = 0;
                    }
                    slot.fault_count += 1;
                    slot.vram_quarantine_required = true;

                    if slot.fault_count > daemon_opts.max_gpu_restarts {
                        run_reboot_hook_if_configured(&cfg, "fault", &failed_pci);
                        slot.retired = true;
                    } else {
                        spawn_seq = spawn_seq.wrapping_add(1);
                        if let Err(err) = spawn_slot(slot, &cfg, spawn_seq, &reconfig_timestamps) {
                            eprintln!(
                                "error: failed to respawn isolated worker for {}: {err}",
                                slot.pci
                            );
                            slot.retired = true;
                        }
                    }
                }
                ExitClassification::FreezeWatchdog => {
                    let _ = purge_stale_reports(&cfg.state_dir, effective_stale_log_secs());
                    let failed_pci = read_freeze_report_pci(&freeze_path)
                        .or_else(|| slot.last_ipc_freeze_pci.take())
                        .unwrap_or_else(|| slot.pci.clone());

                    if elapsed_secs >= effective_clean_run_secs() {
                        slot.fault_count = 0;
                        slot.freeze_count = 0;
                    }
                    slot.freeze_count += 1;
                    slot.vram_quarantine_required = false;

                    if slot.freeze_count > daemon_opts.max_gpu_restarts {
                        run_reboot_hook_if_configured(&cfg, "freeze", &failed_pci);
                        slot.retired = true;
                    } else {
                        spawn_seq = spawn_seq.wrapping_add(1);
                        if let Err(err) = spawn_slot(slot, &cfg, spawn_seq, &reconfig_timestamps) {
                            eprintln!(
                                "error: failed to respawn isolated worker for {}: {err}",
                                slot.pci
                            );
                            slot.retired = true;
                        }
                    }
                }
                ExitClassification::ConfigReload => {
                    reload_requested = true;
                }
                ExitClassification::UnknownAbnormal(_) => {
                    slot.retired = true;
                }
            }
        }

        if reload_requested {
            prune_reconfig_window(&mut reconfig_timestamps);
            if (reconfig_timestamps.len() as u32) >= effective_max_reconfigs_per_hour() {
                terminate_all_slots(&mut slots, ShutdownReason::SupervisorShutdown);
                return EXIT_ERROR;
            }
            reconfig_timestamps.push(Instant::now());
            terminate_all_slots(&mut slots, ShutdownReason::ApiConfigReload);

            match run_args.resolve_all(cwd) {
                Ok((new_cfg, _)) => cfg = new_cfg,
                Err(err) => {
                    eprintln!("error: failed to reload config after exit 73: {err}");
                    return err.exit_code();
                }
            }
            for slot in &mut slots {
                if !slot.retired {
                    slot.cleanly_exited = false;
                    slot.vram_quarantine_required = false;
                    spawn_seq = spawn_seq.wrapping_add(1);
                    if let Err(err) = spawn_slot(slot, &cfg, spawn_seq, &reconfig_timestamps) {
                        eprintln!(
                            "error: failed to respawn isolated worker for {}: {err}",
                            slot.pci
                        );
                        slot.retired = true;
                    }
                }
            }
        }

        let active_count = slots.iter().filter(|s| s.worker.is_some()).count();
        if active_count == 0 {
            if slots.iter().all(|s| s.cleanly_exited) {
                return EXIT_OK;
            }
            return EXIT_ALL_GPUS_RETIRED;
        }

        std::thread::sleep(Duration::from_millis(15));
    }
}

fn spawn_slot(
    slot: &mut ManagedSlot,
    cfg: &ResolvedConfig,
    spawn_seq: u32,
    reconfig_timestamps: &[Instant],
) -> io::Result<()> {
    let sup_pid = std::process::id();
    let safe_pci = slot.pci.replace([':', '.'], "_");
    let fault_report_path = cfg
        .state_dir
        .join(format!("tominer-fault-{sup_pid}-{safe_pci}-{spawn_seq}.json"));
    let freeze_report_path = cfg
        .state_dir
        .join(format!("tominer-freeze-{sup_pid}-{safe_pci}-{spawn_seq}.json"));

    let mut device_faults = BTreeMap::new();
    if slot.fault_count > 0 {
        device_faults.insert(slot.pci.clone(), slot.fault_count);
    }
    let mut freeze_counts = BTreeMap::new();
    if slot.freeze_count > 0 {
        freeze_counts.insert(slot.pci.clone(), slot.freeze_count);
    }

    let spec = WorkerSpawnSpec {
        worker_id: spawn_seq,
        assigned_pci: Some(slot.pci.clone()),
        fault_report_path,
        freeze_report_path,
        device_faults,
        freeze_counts,
        prior_fault_count: slot.fault_count,
        prior_freeze_count: slot.freeze_count,
        vram_quarantine_required: slot.vram_quarantine_required,
        reconfig_count: reconfig_timestamps.len() as u32,
        reconfig_last_ago_secs: reconfig_timestamps.last().map(|t| t.elapsed().as_secs()),
    };

    let worker = spawn_worker_process(&spec)?;
    slot.worker = Some(worker);
    slot.spawned_at = Instant::now();
    Ok(())
}

fn terminate_all_slots(slots: &mut [ManagedSlot], reason: ShutdownReason) {
    let grace = Duration::from_secs(SHUTDOWN_GRACE_SECS);
    for slot in slots.iter_mut() {
        if let Some(ref mut worker) = slot.worker {
            worker.graceful_terminate(reason, grace);
        }
        slot.worker = None;
    }
}
