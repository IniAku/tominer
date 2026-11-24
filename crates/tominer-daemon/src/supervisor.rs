//! Supervisor process lifecycle: OS child spawning (`fork`/`exec` + `PR_SET_PDEATHSIG`
//! on Linux, Job Object `0x2000` on Windows), `PRLI` `socketpair` IPC, stale fault-log
//! purging, and the canonical `0/1/2/70/72/73/74` exit-code FSM (strictly zero `71`).

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tominer_core::config::{overlay_path, ResolvedConfig};
use tominer_core::exit_codes::{
    classify_wait_status, ExitClassification, CLEAN_RUN_RESET_SECS, EXIT_ALL_GPUS_RETIRED,
    EXIT_CLI_ERROR, EXIT_ERROR, EXIT_OK, MAX_RECONFIGS_PER_HOUR, RECONFIG_WINDOW_SECS,
    STALE_FAULT_LOG_SECS,
};
use tominer_core::hooks::run_hook_script;
use tominer_core::ipc::{
    write_frame, IncrementalFrameReader, IpcEnvelope, ShutdownReason, SupervisorToWorker,
    WorkerToSupervisor, IPC_PROTOCOL_VERSION,
};

use crate::cli::{DaemonRuntimeOpts, RunArgs};

/// Internal env var switching `tominer` into worker mode.
pub const ENV_INTERNAL_WORKER: &str = "TOMINER_INTERNAL_WORKER";
/// Internal env var carrying supervisor PID.
pub const ENV_INTERNAL_SUPERVISOR_PID: &str = "TOMINER_INTERNAL_SUPERVISOR_PID";
/// Internal env var carrying inherited Unix `socketpair` FD.
#[cfg(unix)]
pub const ENV_INTERNAL_IPC_FD: &str = "TOMINER_INTERNAL_IPC_FD";
/// Internal env var pinning a worker to one PCI bus ID (`--isolate-gpus`).
pub const ENV_INTERNAL_ISOLATE_GPU: &str = "TOMINER_INTERNAL_ISOLATE_GPU";
/// Internal env var pointing to the worker's structured fault report JSON path.
pub const ENV_INTERNAL_FAULT_REPORT_PATH: &str = "TOMINER_INTERNAL_FAULT_REPORT_PATH";
/// Internal env var pointing to the worker's structured freeze report JSON path.
pub const ENV_INTERNAL_FREEZE_REPORT_PATH: &str = "TOMINER_INTERNAL_FREEZE_REPORT_PATH";
/// Internal env var carrying comma-separated `pci=count` fault counts.
pub const ENV_INTERNAL_DEVICE_FAULTS: &str = "TOMINER_INTERNAL_DEVICE_FAULTS";
/// Internal env var carrying comma-separated `pci=count` freeze counts.
pub const ENV_INTERNAL_FREEZE_COUNTS: &str = "TOMINER_INTERNAL_FREEZE_COUNTS";
/// Internal env var carrying rolling 1-hour `exit 73` reconfig count.
pub const ENV_INTERNAL_RECONFIG_COUNT: &str = "TOMINER_INTERNAL_RECONFIG_COUNT";
/// Internal env var carrying seconds since most recent `exit 73` reconfig.
pub const ENV_INTERNAL_RECONFIG_LAST_AGO: &str = "TOMINER_INTERNAL_RECONFIG_LAST_AGO";

/// Graceful shutdown wait timeout before escalating to `SIGTERM` -> `SIGKILL`.
pub const SHUTDOWN_GRACE_SECS: u64 = 5;

/// Structured JSON report written by a worker immediately prior to `exit 72`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaultReportFile {
    pub pci_bus_id: String,
    pub driver_code: i64,
    pub stage: String,
    pub detail: String,
    pub timestamp_unix: i64,
}

/// Structured JSON report written by a worker immediately prior to `exit 74`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreezeReportFile {
    pub device: String,
    pub pci: String,
    pub elapsed_secs: u64,
    pub timestamp_unix: i64,
}

/// Global signal flag set by async-signal-safe `SIGINT`/`SIGTERM` handler.
static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);
static IPC_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(unix)]
extern "C" fn handle_termination_signal(_sig: libc::c_int) {
    // Async-signal-safe: lock-free atomic store only.
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

#[cfg(windows)]
extern "system" fn handle_windows_console_ctrl(ctrl_type: u32) -> i32 {
    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;
    const CTRL_CLOSE_EVENT: u32 = 2;
    const CTRL_SHUTDOWN_EVENT: u32 = 6;
    match ctrl_type {
        CTRL_C_EVENT | CTRL_BREAK_EVENT | CTRL_CLOSE_EVENT | CTRL_SHUTDOWN_EVENT => {
            SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
            1
        }
        _ => 0,
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn SetConsoleCtrlHandler(
        handler: Option<extern "system" fn(u32) -> i32>,
        add: i32,
    ) -> i32;
}

/// Installs async-signal-safe `SIGINT`/`SIGTERM` (Unix) or `SetConsoleCtrlHandler` (Windows)
/// termination handlers for the supervisor process so shares drain and OC rolls back cleanly.
pub fn install_signal_handlers() {
    SHUTDOWN_REQUESTED.store(false, Ordering::SeqCst);
    #[cfg(unix)]
    {
        // SAFETY: `handle_termination_signal` only executes an async-signal-safe `AtomicBool::store`.
        // `sigaction` is initialized to zero and populated with a valid C function pointer.
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = handle_termination_signal as *const () as usize;
            sa.sa_flags = 0;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
            libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
        }
    }
    #[cfg(windows)]
    {
        // SAFETY: `handle_windows_console_ctrl` has `"system"` ABI and only performs a lock-free
        // atomic store to `SHUTDOWN_REQUESTED`. Registering it with `add = 1` is thread-safe.
        unsafe {
            let _ = SetConsoleCtrlHandler(Some(handle_windows_console_ctrl), 1);
        }
    }
}

/// Quarantines a broken `config.overlay.json` after a failed `exit 73` config reload by
/// renaming it to `config.overlay.json.rejected` (or removing it if rename fails) so the
/// supervisor can safely keep running on its previous valid configuration.
pub(crate) fn quarantine_broken_overlay(state_dir: &Path) {
    let path = overlay_path(state_dir);
    if !path.exists() {
        return;
    }
    let rejected = state_dir.join("config.overlay.json.rejected");
    if let Err(err) = fs::rename(&path, &rejected) {
        tracing::warn!(
            path = %path.display(),
            error = %err,
            "failed to rename bad config.overlay.json; attempting direct removal"
        );
        let _ = fs::remove_file(&path);
    }
}

/// Returns `true` if `SIGINT` or `SIGTERM` has been received by the supervisor.
pub fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::SeqCst)
}

/// Returns current UNIX epoch time in milliseconds.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Returns current UNIX epoch time in seconds.
pub fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Allocates the next monotonic `PRLI` IPC sequence number.
pub fn next_ipc_seq() -> u64 {
    IPC_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// Serializes a `pci -> count` map into `pci1=count1,pci2=count2`.
pub fn format_counter_map(map: &BTreeMap<String, u32>) -> String {
    map.iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Effective stale report log age in seconds (`3600 s`, overridable in `test-harness`).
pub fn effective_stale_log_secs() -> u64 {
    #[cfg(feature = "test-harness")]
    if let Ok(v) = std::env::var("TOMINER_TEST_STALE_LOG_SECS") {
        if let Ok(secs) = v.parse::<u64>() {
            return secs;
        }
    }
    STALE_FAULT_LOG_SECS
}

/// Effective clean-run reset interval in seconds (`1800 s`, overridable in `test-harness`).
pub fn effective_clean_run_secs() -> u64 {
    #[cfg(feature = "test-harness")]
    if let Ok(v) = std::env::var("TOMINER_TEST_CLEAN_RUN_SECS") {
        if let Ok(secs) = v.parse::<u64>() {
            return secs;
        }
    }
    CLEAN_RUN_RESET_SECS
}

/// Effective rolling 1-hour `exit 73` reconfig cap (`12`, overridable in `test-harness`).
pub fn effective_max_reconfigs_per_hour() -> u32 {
    #[cfg(feature = "test-harness")]
    if let Ok(v) = std::env::var("TOMINER_TEST_MAX_RECONFIGS_PER_HOUR") {
        if let Ok(cap) = v.parse::<u32>() {
            return cap;
        }
    }
    MAX_RECONFIGS_PER_HOUR
}

/// Purges stale `tominer-fault-*.json` and `tominer-freeze-*.json` files older than `max_age_secs`.
pub fn purge_stale_reports(state_dir: &Path, max_age_secs: u64) -> usize {
    let Ok(entries) = fs::read_dir(state_dir) else {
        return 0;
    };
    let now = SystemTime::now();
    let max_age = Duration::from_secs(max_age_secs);
    let mut removed = 0usize;

    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let is_report = (name_str.starts_with("tominer-fault-")
            || name_str.starts_with("tominer-freeze-"))
            && name_str.ends_with(".json");
        if !is_report {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let Ok(modified) = meta.modified() else {
            continue;
        };
        if let Ok(age) = now.duration_since(modified) {
            if age >= max_age && fs::remove_file(entry.path()).is_ok() {
                removed += 1;
            }
        }
    }

    removed
}

/// Executes `--startup-script` once before spawning workers.
pub fn run_startup_hook_if_configured(
    cfg: &ResolvedConfig,
    daemon_opts: &DaemonRuntimeOpts,
) -> Result<(), i32> {
    let Some(ref script) = cfg.startup_script else {
        return Ok(());
    };
    let state_dir_str = cfg.state_dir.to_string_lossy().into_owned();
    let devices_str = cfg.devices.to_string();
    let envs = [
        ("TOMINER_HOOK", "startup"),
        ("TOMINER_STATE_DIR", state_dir_str.as_str()),
        ("TOMINER_DEVICES", devices_str.as_str()),
    ];

    match run_hook_script(script, &envs, Duration::from_secs(60)) {
        Ok(out) if out.exit_code == Some(0) => Ok(()),
        Ok(out) => {
            eprintln!(
                "warn: startup script '{}' exited with code {:?}",
                script.display(),
                out.exit_code
            );
            if daemon_opts.strict_hooks {
                Err(EXIT_ERROR)
            } else {
                Ok(())
            }
        }
        Err(err) => {
            eprintln!("warn: startup script '{}' failed: {err}", script.display());
            if daemon_opts.strict_hooks {
                Err(EXIT_ERROR)
            } else {
                Ok(())
            }
        }
    }
}

/// Executes `--reboot-script` if configured when a GPU exhausts its restart budget.
pub fn run_reboot_hook_if_configured(cfg: &ResolvedConfig, reason: &str, failed_pci: &str) {
    let Some(ref script) = cfg.reboot_script else {
        return;
    };
    let state_dir_str = cfg.state_dir.to_string_lossy().into_owned();
    let envs = [
        ("TOMINER_HOOK", "reboot"),
        ("TOMINER_REASON", reason),
        ("TOMINER_FAILED_PCI", failed_pci),
        ("TOMINER_STATE_DIR", state_dir_str.as_str()),
    ];
    if let Err(err) = run_hook_script(script, &envs, Duration::from_secs(60)) {
        eprintln!("warn: reboot script '{}' failed: {err}", script.display());
    }
}

/// Executes `--watchdog-script` with a bounded timeout AFTER OC rollback when the GPU
/// freeze/hang watchdog triggers (`exit 74`).
pub fn run_watchdog_hook_if_configured(
    cfg: &ResolvedConfig,
    frozen_pci: &str,
    elapsed_secs: u64,
) {
    let Some(ref script) = cfg.watchdog_script else {
        return;
    };
    let state_dir_str = cfg.state_dir.to_string_lossy().into_owned();
    let elapsed_str = elapsed_secs.to_string();
    let envs = [
        ("TOMINER_HOOK", "watchdog"),
        ("TOMINER_FROZEN_PCI", frozen_pci),
        ("TOMINER_ELAPSED_SECS", elapsed_str.as_str()),
        ("TOMINER_STATE_DIR", state_dir_str.as_str()),
    ];
    if let Err(err) = run_hook_script(script, &envs, Duration::from_secs(60)) {
        eprintln!("warn: watchdog script '{}' failed: {err}", script.display());
    }
}

/// Parameters required to spawn one supervised worker child process.
#[derive(Debug, Clone)]
pub struct WorkerSpawnSpec {
    pub worker_id: u32,
    pub assigned_pci: Option<String>,
    pub fault_report_path: PathBuf,
    pub freeze_report_path: PathBuf,
    pub device_faults: BTreeMap<String, u32>,
    pub freeze_counts: BTreeMap<String, u32>,
    pub prior_fault_count: u32,
    pub prior_freeze_count: u32,
    pub vram_quarantine_required: bool,
    pub reconfig_count: u32,
    pub reconfig_last_ago_secs: Option<u64>,
    /// Per-child environment variables injected via `Command::env` (never mutating parent env).
    pub extra_env: Vec<(String, String)>,
}

/// Handle to a live supervised worker child process and its `PRLI` IPC stream.
pub struct SpawnedWorker {
    pub child: Child,
    #[cfg(unix)]
    pub ipc: std::os::unix::net::UnixStream,
    #[cfg(windows)]
    pub ipc: Option<std::net::TcpStream>,
    #[cfg(windows)]
    pub _job: windows_job::JobObjectGuard,
    pub fault_report_path: PathBuf,
    pub freeze_report_path: PathBuf,
}

impl SpawnedWorker {
    /// Sends a `SupervisorToWorker` `PRLI` frame to the child worker.
    pub fn send_frame(&mut self, body: SupervisorToWorker) -> io::Result<()> {
        let flags = body.wire_flags();
        let env = IpcEnvelope {
            seq: next_ipc_seq(),
            sent_at_ms: now_unix_ms(),
            body,
        };
        #[cfg(unix)]
        {
            write_frame(&mut self.ipc, &env, flags).map_err(|e| io::Error::other(e.to_string()))
        }
        #[cfg(windows)]
        {
            if let Some(ref mut ipc) = self.ipc {
                write_frame(ipc, &env, flags).map_err(|e| io::Error::other(e.to_string()))
            } else {
                Ok(())
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (flags, env);
            Ok(())
        }
    }

    /// Gracefully requests shutdown via `PRLI`, waits up to `grace`, then escalates `SIGTERM` -> `SIGKILL`.
    pub fn graceful_terminate(&mut self, reason: ShutdownReason, grace: Duration) {
        let _ = self.send_frame(SupervisorToWorker::RequestShutdown {
            reason,
            drain_timeout_secs: grace.as_secs().min(u16::MAX as u64) as u16,
        });

        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }

        #[cfg(unix)]
        {
            let pid = self.child.id() as libc::pid_t;
            // SAFETY: `pid` belongs to our unwaited child process.
            unsafe {
                libc::kill(pid, libc::SIGTERM);
            }
            let term_deadline = Instant::now() + Duration::from_secs(1);
            while Instant::now() < term_deadline {
                if let Ok(Some(_)) = self.child.try_wait() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }

        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Spawns a child worker process with OS-enforced parent-death binding and `PRLI` IPC.
#[cfg(unix)]
pub fn spawn_worker_process(spec: &WorkerSpawnSpec) -> io::Result<SpawnedWorker> {
    use std::os::unix::io::FromRawFd;
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    let mut fds = [-1i32; 2];
    // SAFETY: `fds` is a valid 2-element `i32` array; `socketpair` initializes both descriptors
    // with `SOCK_CLOEXEC` set so neither leaks across unrelated `exec` calls.
    let rc = unsafe {
        libc::socketpair(
            libc::AF_UNIX,
            libc::SOCK_STREAM | libc::SOCK_CLOEXEC,
            0,
            fds.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let parent_fd = fds[0];
    let child_fd = fds[1];

    let expected_parent_pid = std::process::id() as libc::pid_t;
    let exe_path = Path::new("/proc/self/exe");
    let mut cmd = if exe_path.exists() {
        Command::new(exe_path)
    } else {
        Command::new(std::env::current_exe()?)
    };
    cmd.args(std::env::args_os().skip(1));

    cmd.env(ENV_INTERNAL_WORKER, "1")
        .env(ENV_INTERNAL_SUPERVISOR_PID, expected_parent_pid.to_string())
        .env(ENV_INTERNAL_IPC_FD, child_fd.to_string())
        .env(ENV_INTERNAL_FAULT_REPORT_PATH, &spec.fault_report_path)
        .env(ENV_INTERNAL_FREEZE_REPORT_PATH, &spec.freeze_report_path)
        .env(
            ENV_INTERNAL_DEVICE_FAULTS,
            format_counter_map(&spec.device_faults),
        )
        .env(
            ENV_INTERNAL_FREEZE_COUNTS,
            format_counter_map(&spec.freeze_counts),
        )
        .env(
            ENV_INTERNAL_RECONFIG_COUNT,
            spec.reconfig_count.to_string(),
        );

    if let Some(ago) = spec.reconfig_last_ago_secs {
        cmd.env(ENV_INTERNAL_RECONFIG_LAST_AGO, ago.to_string());
    } else {
        cmd.env_remove(ENV_INTERNAL_RECONFIG_LAST_AGO);
    }

    if let Some(ref pci) = spec.assigned_pci {
        cmd.env(ENV_INTERNAL_ISOLATE_GPU, pci);
    } else {
        cmd.env_remove(ENV_INTERNAL_ISOLATE_GPU);
    }

    for (k, v) in &spec.extra_env {
        cmd.env(k, v);
    }

    // SAFETY: Inside `pre_exec` (post-fork, pre-exec), ONLY async-signal-safe libc functions
    // (`prctl`, `getppid`, `fcntl`, `_exit`) are called. Zero heap allocations, locks, or logging.
    unsafe {
        cmd.pre_exec(move || {
            #[cfg(target_os = "linux")]
            {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() != expected_parent_pid {
                    libc::_exit(0);
                }
            }
            if libc::fcntl(child_fd, libc::F_SETFD, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let spawn_res = cmd.spawn();

    // SAFETY: `child_fd` is a valid open descriptor owned by the parent; closing it immediately
    // after `spawn()` ensures the child holds the sole reference to the child end of the pair.
    unsafe {
        libc::close(child_fd);
    }

    let child = match spawn_res {
        Ok(c) => c,
        Err(e) => {
            // SAFETY: On spawn failure, close `parent_fd` so no descriptor is leaked.
            unsafe {
                libc::close(parent_fd);
            }
            return Err(e);
        }
    };

    // SAFETY: `parent_fd` is a valid open Unix stream socket exclusively owned by this parent.
    let ipc = unsafe { UnixStream::from_raw_fd(parent_fd) };
    let _ = ipc.set_read_timeout(Some(Duration::from_millis(50)));

    let mut spawned = SpawnedWorker {
        child,
        ipc,
        fault_report_path: spec.fault_report_path.clone(),
        freeze_report_path: spec.freeze_report_path.clone(),
    };

    spawned.send_frame(SupervisorToWorker::HelloAck {
        protocol_version: IPC_PROTOCOL_VERSION,
        worker_id: spec.worker_id,
        assigned_pci: spec.assigned_pci.clone(),
        prior_fault_count: spec.prior_fault_count,
        prior_freeze_count: spec.prior_freeze_count,
        vram_quarantine_required: spec.vram_quarantine_required,
    })?;

    Ok(spawned)
}

#[cfg(windows)]
mod windows_job {
    use std::ffi::c_void;
    use std::io;
    use std::mem::{size_of, zeroed};
    use std::os::windows::io::{AsRawHandle, RawHandle};
    use std::process::Child;
    use std::ptr;

    /// Win32 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` flag (`0x2000`).
    pub const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;

    #[repr(C)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const _: () = assert!(size_of::<JobObjectBasicLimitInformation>() == 64);
    const _: () = assert!(size_of::<JobObjectExtendedLimitInformation>() == 144);

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> RawHandle;
        fn SetInformationJobObject(
            h_job: RawHandle,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: RawHandle, h_process: RawHandle) -> i32;
        fn CloseHandle(h_object: RawHandle) -> i32;
    }

    /// Guard owning a Windows anonymous Job Object configured with `KILL_ON_JOB_CLOSE`.
    pub struct JobObjectGuard {
        handle: RawHandle,
    }

    // SAFETY: `JobObjectGuard` owns a kernel handle closed exclusively in `Drop`.
    unsafe impl Send for JobObjectGuard {}

    impl JobObjectGuard {
        pub fn create_kill_on_close() -> io::Result<Self> {
            // SAFETY: Creates an unnamed private Win32 Job Object with default security attributes.
            let handle = unsafe { CreateJobObjectW(ptr::null_mut(), ptr::null()) };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }

            // SAFETY: Zeroed `JobObjectExtendedLimitInformation` with exact Win64 SDK size (`144 B`)
            // and `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` set.
            let mut info: JobObjectExtendedLimitInformation = unsafe { zeroed() };
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            // SAFETY: `handle` is a valid Job Object handle and `info` is validly initialized.
            let ok = unsafe {
                SetInformationJobObject(
                    handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&info as *const JobObjectExtendedLimitInformation).cast(),
                    size_of::<JobObjectExtendedLimitInformation>() as u32,
                )
            };
            if ok == 0 {
                let err = io::Error::last_os_error();
                // SAFETY: Close valid job handle on configuration failure.
                unsafe {
                    CloseHandle(handle);
                }
                return Err(err);
            }

            Ok(Self { handle })
        }

        pub fn assign_child(&self, child: &Child) -> io::Result<()> {
            // SAFETY: `self.handle` is a valid Job Object handle and `child.as_raw_handle()` is
            // a live process handle owned by `child`.
            let ok = unsafe { AssignProcessToJobObject(self.handle, child.as_raw_handle()) };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    impl Drop for JobObjectGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` is uniquely owned by `JobObjectGuard` and closed once here.
                unsafe {
                    CloseHandle(self.handle);
                }
                self.handle = ptr::null_mut();
            }
        }
    }
}

#[cfg(windows)]
pub(crate) use windows_job::JobObjectGuard;

#[cfg(windows)]
pub fn spawn_worker_process(spec: &WorkerSpawnSpec) -> io::Result<SpawnedWorker> {
    use std::process::Command;

    let job = windows_job::JobObjectGuard::create_kill_on_close()?;
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.args(std::env::args_os().skip(1));
    cmd.env(ENV_INTERNAL_WORKER, "1")
        .env(ENV_INTERNAL_SUPERVISOR_PID, std::process::id().to_string())
        .env(ENV_INTERNAL_FAULT_REPORT_PATH, &spec.fault_report_path)
        .env(ENV_INTERNAL_FREEZE_REPORT_PATH, &spec.freeze_report_path)
        .env(
            ENV_INTERNAL_DEVICE_FAULTS,
            format_counter_map(&spec.device_faults),
        )
        .env(
            ENV_INTERNAL_FREEZE_COUNTS,
            format_counter_map(&spec.freeze_counts),
        )
        .env(
            ENV_INTERNAL_RECONFIG_COUNT,
            spec.reconfig_count.to_string(),
        );
    if let Some(ago) = spec.reconfig_last_ago_secs {
        cmd.env(ENV_INTERNAL_RECONFIG_LAST_AGO, ago.to_string());
    } else {
        cmd.env_remove(ENV_INTERNAL_RECONFIG_LAST_AGO);
    }

    // Shared supervisor mode (`assigned_pci.is_none()`) binds an authenticated loopback TCP `PRLI`
    // endpoint; `--isolate-gpus` (`assigned_pci.is_some()`) is orchestrated by `broker.rs`.
    let shared_listener = if let Some(ref pci) = spec.assigned_pci {
        cmd.env(ENV_INTERNAL_ISOLATE_GPU, pci);
        None
    } else {
        cmd.env_remove(ENV_INTERNAL_ISOLATE_GPU);
        let listener = crate::broker::ipc_transport::LoopbackTokenListener::bind()?;
        cmd.env(
            crate::broker::ipc_transport::ENV_INTERNAL_IPC_ADDR,
            listener.addr().to_string(),
        );
        cmd.env(
            crate::broker::ipc_transport::ENV_INTERNAL_IPC_TOKEN,
            listener.token(),
        );
        Some(listener)
    };

    for (k, v) in &spec.extra_env {
        cmd.env(k, v);
    }

    let mut child = cmd.spawn()?;
    if let Err(err) = job.assign_child(&child) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(err);
    }

    let ipc = if let Some(listener) = shared_listener {
        match listener.accept_authenticated_once(Duration::from_secs(10)) {
            Ok(mut stream) => {
                let hello = IpcEnvelope {
                    seq: next_ipc_seq(),
                    sent_at_ms: now_unix_ms(),
                    body: SupervisorToWorker::HelloAck {
                        protocol_version: IPC_PROTOCOL_VERSION,
                        worker_id: spec.worker_id,
                        assigned_pci: None,
                        prior_fault_count: spec.prior_fault_count,
                        prior_freeze_count: spec.prior_freeze_count,
                        vram_quarantine_required: spec.vram_quarantine_required,
                    },
                };
                if let Err(err) = write_frame(&mut stream, &hello, 0) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(io::Error::other(format!("failed sending HelloAck: {err}")));
                }
                let _ = stream.set_read_timeout(Some(Duration::from_millis(25)));
                Some(stream)
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(err);
            }
        }
    } else {
        None
    };

    Ok(SpawnedWorker {
        child,
        ipc,
        _job: job,
        fault_report_path: spec.fault_report_path.clone(),
        freeze_report_path: spec.freeze_report_path.clone(),
    })
}

fn poll_shared_worker_ipc_frame(
    frame_reader: &mut IncrementalFrameReader,
    stream: &mut impl io::Read,
    last_ipc_fault_pci: &mut Option<String>,
    last_ipc_freeze_pci: &mut Option<String>,
) {
    match frame_reader.read_frame::<_, WorkerToSupervisor>(stream) {
        Ok((_, env)) => match env.body {
            WorkerToSupervisor::FaultReport { pci_bus_id, .. } => {
                *last_ipc_fault_pci = Some(pci_bus_id);
            }
            WorkerToSupervisor::FreezeReport { pci_bus_id, .. } => {
                *last_ipc_freeze_pci = Some(pci_bus_id);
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

/// Runs the default 1-Supervisor + 1-Shared-Worker supervision loop.
pub fn run_shared_supervisor(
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

    let mut device_faults: BTreeMap<String, u32> = BTreeMap::new();
    let mut freeze_counts: BTreeMap<String, u32> = BTreeMap::new();
    let mut reconfig_timestamps: Vec<Instant> = Vec::new();
    let mut vram_quarantine_required = false;
    let mut spawn_seq: u32 = 0;

    loop {
        if shutdown_requested() {
            return EXIT_OK;
        }

        spawn_seq = spawn_seq.wrapping_add(1);
        let sup_pid = std::process::id();
        let fault_report_path = cfg
            .state_dir
            .join(format!("tominer-fault-{sup_pid}-{spawn_seq}.json"));
        let freeze_report_path = cfg
            .state_dir
            .join(format!("tominer-freeze-{sup_pid}-{spawn_seq}.json"));

        prune_reconfig_window(&mut reconfig_timestamps);
        let reconfig_count = reconfig_timestamps.len() as u32;
        let reconfig_last_ago_secs = reconfig_timestamps
            .last()
            .map(|t| t.elapsed().as_secs());

        let prior_fault_count = device_faults.values().copied().max().unwrap_or(0);
        let prior_freeze_count = freeze_counts.values().copied().max().unwrap_or(0);

        let spec = WorkerSpawnSpec {
            worker_id: spawn_seq,
            assigned_pci: None,
            fault_report_path: fault_report_path.clone(),
            freeze_report_path: freeze_report_path.clone(),
            device_faults: device_faults.clone(),
            freeze_counts: freeze_counts.clone(),
            prior_fault_count,
            prior_freeze_count,
            vram_quarantine_required,
            reconfig_count,
            reconfig_last_ago_secs,
            extra_env: Vec::new(),
        };

        let mut worker = match spawn_worker_process(&spec) {
            Ok(w) => w,
            Err(err) => {
                eprintln!("error: failed to spawn worker process: {err}");
                return EXIT_ERROR;
            }
        };

        let spawned_at = Instant::now();
        let mut last_ipc_fault_pci: Option<String> = None;
        let mut last_ipc_freeze_pci: Option<String> = None;
        let mut ipc_frame_reader = IncrementalFrameReader::new();

        let status = loop {
            if shutdown_requested() {
                worker.graceful_terminate(
                    ShutdownReason::Signal,
                    Duration::from_secs(SHUTDOWN_GRACE_SECS),
                );
                return EXIT_OK;
            }

            #[cfg(unix)]
            poll_shared_worker_ipc_frame(
                &mut ipc_frame_reader,
                &mut worker.ipc,
                &mut last_ipc_fault_pci,
                &mut last_ipc_freeze_pci,
            );
            #[cfg(windows)]
            let polled_ipc = if let Some(ref mut ipc) = worker.ipc {
                poll_shared_worker_ipc_frame(
                    &mut ipc_frame_reader,
                    ipc,
                    &mut last_ipc_fault_pci,
                    &mut last_ipc_freeze_pci,
                );
                true
            } else {
                false
            };

            match worker.child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => {
                    #[cfg(windows)]
                    if !polled_ipc {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    #[cfg(not(any(unix, windows)))]
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(err) => {
                    eprintln!("error: failed waiting for worker process: {err}");
                    return EXIT_ERROR;
                }
            }
        };

        let elapsed_secs = spawned_at.elapsed().as_secs();
        let classification = classify_wait_status(status);

        match classification {
            ExitClassification::Clean => return EXIT_OK,
            ExitClassification::Error => return EXIT_ERROR,
            ExitClassification::CliError => return EXIT_CLI_ERROR,
            ExitClassification::AllGpusRetired => return EXIT_ALL_GPUS_RETIRED,

            ExitClassification::GpuFault | ExitClassification::Signal(_) => {
                let _ = purge_stale_reports(&cfg.state_dir, effective_stale_log_secs());
                let fault_pci = read_fault_report_pci(&fault_report_path)
                    .or(last_ipc_fault_pci)
                    .unwrap_or_else(|| "shared".to_string());

                if elapsed_secs >= effective_clean_run_secs() {
                    device_faults.clear();
                    freeze_counts.clear();
                }

                let count = device_faults.entry(fault_pci.clone()).or_insert(0);
                *count += 1;
                vram_quarantine_required = true;

                if *count > daemon_opts.max_gpu_restarts {
                    run_reboot_hook_if_configured(&cfg, "fault", &fault_pci);
                    return EXIT_ALL_GPUS_RETIRED;
                }
            }

            ExitClassification::ConfigReload => {
                prune_reconfig_window(&mut reconfig_timestamps);
                if (reconfig_timestamps.len() as u32) >= effective_max_reconfigs_per_hour() {
                    eprintln!(
                        "error: hourly API config reload cap ({}/hr) exceeded; refusing further exit 73 reloads",
                        effective_max_reconfigs_per_hour()
                    );
                    return EXIT_ERROR;
                }
                reconfig_timestamps.push(Instant::now());
                vram_quarantine_required = false;

                match run_args.resolve_all(cwd) {
                    Ok((new_cfg, _)) => {
                        cfg = new_cfg;
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "config reload after exit 73 failed; quarantining bad config.overlay.json and keeping previous config"
                        );
                        eprintln!(
                            "warning: failed to reload configuration after exit 73 ({err}); reverting bad overlay and continuing with previous config"
                        );
                        quarantine_broken_overlay(&cfg.state_dir);
                    }
                }
            }

            ExitClassification::FreezeWatchdog => {
                let _ = purge_stale_reports(&cfg.state_dir, effective_stale_log_secs());
                let freeze_pci = read_freeze_report_pci(&freeze_report_path)
                    .or(last_ipc_freeze_pci)
                    .unwrap_or_else(|| "shared".to_string());

                // Worker has already executed OC rollback prior to exiting 74; invoke watchdog hook.
                run_watchdog_hook_if_configured(&cfg, &freeze_pci, elapsed_secs);

                if elapsed_secs >= effective_clean_run_secs() {
                    device_faults.clear();
                    freeze_counts.clear();
                }

                let count = freeze_counts.entry(freeze_pci.clone()).or_insert(0);
                *count += 1;
                vram_quarantine_required = false;

                if *count > daemon_opts.max_gpu_restarts {
                    run_reboot_hook_if_configured(&cfg, "freeze", &freeze_pci);
                    return EXIT_ALL_GPUS_RETIRED;
                }
            }

            ExitClassification::UnknownAbnormal(code) => {
                eprintln!("error: worker exited with unrecognized code {code}");
                return EXIT_ERROR;
            }
        }
    }
}

/// Removes reconfig timestamps older than `RECONFIG_WINDOW_SECS` (`3600 s`).
pub fn prune_reconfig_window(timestamps: &mut Vec<Instant>) {
    let window = Duration::from_secs(RECONFIG_WINDOW_SECS);
    timestamps.retain(|ts| ts.elapsed() < window);
}

/// Reads the `pci_bus_id` from a worker fault report JSON file if present.
pub fn read_fault_report_pci(path: &Path) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let report: FaultReportFile = serde_json::from_str(&raw).ok()?;
    Some(report.pci_bus_id)
}

/// Reads the `pci` from a worker freeze report JSON file if present.
pub fn read_freeze_report_pci(path: &Path) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let report: FreezeReportFile = serde_json::from_str(&raw).ok()?;
    Some(report.pci)
}
