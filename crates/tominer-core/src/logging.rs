//! Structured `tracing` logging setup with fixed-offset timestamps, ANSI auto-suppression,
//! and rotating non-ANSI file tee.

use std::fs::{self, File, OpenOptions};
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use thiserror::Error;
use time::format_description::well_known::Rfc3339;
use time::{OffsetDateTime, UtcOffset};
use tracing_subscriber::fmt::format::Writer;
use tracing_subscriber::fmt::time::FormatTime;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

use crate::config::{LogFormat, LogLevel, LogRotation};
use crate::schedule::TimezoneOffset;

/// Configuration for initializing `tominer` structured logging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogConfig {
    pub level: LogLevel,
    pub format: LogFormat,
    pub file: Option<PathBuf>,
    pub append: bool,
    pub max_size_mb: u32,
    pub max_files: u32,
    pub rotation: LogRotation,
    pub timezone: TimezoneOffset,
    pub no_color: bool,
    pub force_color: bool,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            level: LogLevel::Info,
            format: LogFormat::Plain,
            file: None,
            append: false,
            max_size_mb: 50,
            max_files: 5,
            rotation: LogRotation::Size,
            timezone: TimezoneOffset::UTC,
            no_color: false,
            force_color: false,
        }
    }
}

/// Errors returned when initializing logging or opening the log file.
#[derive(Debug, Error)]
pub enum LoggingError {
    #[error("failed to open log file '{path}': {source}")]
    FileOpen {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("failed to install global tracing subscriber: {0}")]
    SubscriberInit(String),
}

/// Custom `tracing_subscriber` timer formatting RFC 3339 timestamps with a fixed [`TimezoneOffset`].
#[derive(Debug, Clone, Copy)]
pub struct FixedOffsetTimer {
    offset: UtcOffset,
}

impl FixedOffsetTimer {
    pub fn new(tz: TimezoneOffset) -> Self {
        Self {
            offset: tz.to_utc_offset(),
        }
    }

    /// Formats a specific UTC `OffsetDateTime` in this timer's fixed offset.
    pub fn format_datetime(&self, dt: OffsetDateTime) -> String {
        dt.to_offset(self.offset)
            .format(&Rfc3339)
            .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string())
    }
}

impl FormatTime for FixedOffsetTimer {
    fn format_time(&self, w: &mut Writer<'_>) -> std::fmt::Result {
        let now = OffsetDateTime::now_utc().to_offset(self.offset);
        // Truncate sub-second precision for clean readable timestamps.
        let truncated = now.replace_nanosecond(0).unwrap_or(now);
        let formatted = truncated
            .format(&Rfc3339)
            .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string());
        w.write_str(&formatted)
    }
}

/// Pure ANSI color decision helper respecting TTY state, `--no-color`, `NO_COLOR`, and `FORCE_COLOR`.
pub fn should_use_ansi(
    stderr_is_tty: bool,
    no_color_flag: bool,
    env_no_color: Option<&str>,
    env_force_color: Option<&str>,
) -> bool {
    if no_color_flag || env_no_color.is_some_and(|v| !v.is_empty()) {
        return false;
    }
    if env_force_color.is_some_and(|v| !v.is_empty() && v != "0") {
        return true;
    }
    stderr_is_tty
}

/// Size- and time-rotating non-ANSI log file writer.
#[derive(Debug)]
pub struct RotatingFileWriter {
    path: PathBuf,
    max_bytes: u64,
    max_files: u32,
    rotation: LogRotation,
    offset: UtcOffset,
    file: Option<File>,
    current_bytes: u64,
    last_period_key: i64,
}

impl RotatingFileWriter {
    /// Opens or creates the log file according to `append`, `max_size_mb`, `max_files`, and `rotation`.
    pub fn open(
        path: PathBuf,
        append: bool,
        max_size_mb: u32,
        max_files: u32,
        rotation: LogRotation,
        tz: TimezoneOffset,
    ) -> Result<Self, LoggingError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|source| LoggingError::FileOpen {
                    path: path.clone(),
                    source,
                })?;
            }
        }

        let file = open_log_file(&path, append)?;
        let current_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
        let offset = tz.to_utc_offset();
        let last_period_key = current_period_key(rotation, offset);

        Ok(Self {
            path,
            max_bytes: u64::from(max_size_mb) * 1024 * 1024,
            max_files,
            rotation,
            offset,
            file: Some(file),
            current_bytes,
            last_period_key,
        })
    }

    /// Rotates if either size limit or time period boundary has been crossed.
    fn maybe_rotate(&mut self, incoming_len: usize) -> io::Result<()> {
        if self.rotation == LogRotation::Never {
            return Ok(());
        }

        let period_key = current_period_key(self.rotation, self.offset);
        let time_triggered =
            matches!(self.rotation, LogRotation::Daily | LogRotation::Hourly)
                && period_key != self.last_period_key;
        let size_triggered = self.max_bytes > 0
            && self.current_bytes > 0
            && self.current_bytes.saturating_add(incoming_len as u64) > self.max_bytes;

        if time_triggered || size_triggered {
            self.rotate_now(period_key)?;
        }
        Ok(())
    }

    fn rotate_now(&mut self, new_period_key: i64) -> io::Result<()> {
        // Flush and explicitly drop the open file handle BEFORE renaming `self.path` so Windows
        // does not fail `fs::rename` with `ERROR_SHARING_VIOLATION` and lose the rotated archive.
        if let Some(mut file) = self.file.take() {
            file.flush()?;
            drop(file);
        }

        if self.max_files > 0 {
            for idx in (1..self.max_files).rev() {
                let src = archive_path(&self.path, idx);
                let dst = archive_path(&self.path, idx + 1);
                if src.exists() {
                    let _ = fs::rename(&src, &dst);
                }
            }
            let first = archive_path(&self.path, 1);
            if self.path.exists() {
                let _ = fs::rename(&self.path, &first);
            }
        }

        let reopened = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.path)?;
        self.file = Some(reopened);
        self.current_bytes = 0;
        self.last_period_key = new_period_key;
        Ok(())
    }
}

fn open_log_file(path: &Path, append: bool) -> Result<File, LoggingError> {
    let mut opts = OpenOptions::new();
    opts.create(true).write(true);
    if append {
        opts.append(true);
    } else {
        opts.truncate(true);
    }
    opts.open(path).map_err(|source| LoggingError::FileOpen {
        path: path.to_path_buf(),
        source,
    })
}

fn archive_path(base: &Path, index: u32) -> PathBuf {
    let mut os = base.as_os_str().to_os_string();
    os.push(format!(".{index}"));
    PathBuf::from(os)
}

fn current_period_key(rotation: LogRotation, offset: UtcOffset) -> i64 {
    let now = OffsetDateTime::now_utc().to_offset(offset);
    let local_unix = now.unix_timestamp() + i64::from(offset.whole_seconds());
    match rotation {
        LogRotation::Daily => local_unix.div_euclid(86_400),
        LogRotation::Hourly => local_unix.div_euclid(3_600),
        LogRotation::Size | LogRotation::Never => 0,
    }
}

/// Thread-safe `MakeWriter` wrapper around [`RotatingFileWriter`].
#[derive(Debug, Clone)]
pub struct SharedRotatingFileWriter {
    inner: Arc<Mutex<RotatingFileWriter>>,
}

impl SharedRotatingFileWriter {
    pub fn new(writer: RotatingFileWriter) -> Self {
        Self {
            inner: Arc::new(Mutex::new(writer)),
        }
    }
}

/// Guard implementing [`Write`] for a single log record written to [`SharedRotatingFileWriter`].
pub struct RotatingFileGuard {
    inner: Arc<Mutex<RotatingFileWriter>>,
}

impl Write for RotatingFileGuard {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.maybe_rotate(buf.len())?;
        if guard.file.is_none() {
            let reopened = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&guard.path)?;
            guard.current_bytes = reopened.metadata().map(|m| m.len()).unwrap_or(0);
            guard.file = Some(reopened);
        }
        let file = guard
            .file
            .as_mut()
            .ok_or_else(|| io::Error::other("log file handle unavailable"))?;
        let written = file.write(buf)?;
        guard.current_bytes = guard.current_bytes.saturating_add(written as u64);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(ref mut file) = guard.file {
            file.flush()?;
        }
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for SharedRotatingFileWriter {
    type Writer = RotatingFileGuard;

    fn make_writer(&'a self) -> Self::Writer {
        RotatingFileGuard {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// Initializes the global dual-layer `tracing` subscriber (`stderr` + optional non-ANSI file tee).
pub fn init_logging(cfg: &LogConfig) -> Result<(), LoggingError> {
    let env_no_color = std::env::var("NO_COLOR").ok();
    let env_force_color = if cfg.force_color {
        Some("1".to_string())
    } else {
        std::env::var("FORCE_COLOR").ok()
    };
    let use_ansi = should_use_ansi(
        io::stderr().is_terminal(),
        cfg.no_color,
        env_no_color.as_deref(),
        env_force_color.as_deref(),
    );

    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(cfg.level.as_str()));
    let timer = FixedOffsetTimer::new(cfg.timezone);

    let stderr_layer = match cfg.format {
        LogFormat::Plain => tracing_subscriber::fmt::layer()
            .with_writer(io::stderr)
            .with_ansi(use_ansi)
            .with_timer(timer)
            .boxed(),
        LogFormat::Json => tracing_subscriber::fmt::layer()
            .json()
            .with_writer(io::stderr)
            .with_ansi(false)
            .with_timer(timer)
            .boxed(),
    };

    let file_layer = if let Some(ref path) = cfg.file {
        let writer = RotatingFileWriter::open(
            path.clone(),
            cfg.append,
            cfg.max_size_mb,
            cfg.max_files,
            cfg.rotation,
            cfg.timezone,
        )?;
        let shared = SharedRotatingFileWriter::new(writer);
        let layer = match cfg.format {
            LogFormat::Plain => tracing_subscriber::fmt::layer()
                .with_writer(shared)
                .with_ansi(false)
                .with_timer(timer)
                .boxed(),
            LogFormat::Json => tracing_subscriber::fmt::layer()
                .json()
                .with_writer(shared)
                .with_ansi(false)
                .with_timer(timer)
                .boxed(),
        };
        Some(layer)
    } else {
        None
    };

    tracing_subscriber::registry()
        .with(filter)
        .with(stderr_layer)
        .with(file_layer)
        .try_init()
        .map_err(|e| LoggingError::SubscriberInit(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ansi_suppression_matrix() {
        assert!(should_use_ansi(true, false, None, None));
        assert!(!should_use_ansi(false, false, None, None));
        assert!(!should_use_ansi(true, true, None, Some("1")));
        assert!(!should_use_ansi(true, false, Some("1"), Some("1")));
        assert!(should_use_ansi(false, false, None, Some("1")));
        assert!(!should_use_ansi(false, false, None, Some("0")));
    }

    #[test]
    fn fixed_offset_timer_formats_offset() {
        let tz = TimezoneOffset::parse("+02:00").unwrap();
        let timer = FixedOffsetTimer::new(tz);
        let dt = OffsetDateTime::from_unix_timestamp(0).unwrap();
        assert_eq!(timer.format_datetime(dt), "1970-01-01T02:00:00+02:00");
    }

    #[test]
    fn rotating_file_writer_rotates_on_size() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tominer.log");
        let mut writer = RotatingFileWriter::open(
            path.clone(),
            false,
            0,
            2,
            LogRotation::Size,
            TimezoneOffset::UTC,
        )
        .unwrap();
        // Override max_bytes for a tiny deterministic test.
        writer.max_bytes = 16;

        let shared = SharedRotatingFileWriter::new(writer);
        let mut g = shared.make_writer();
        g.write_all(b"0123456789abcdef").unwrap();
        g.write_all(b"next-line\n").unwrap();
        g.flush().unwrap();

        assert!(path.exists());
        assert!(dir.path().join("tominer.log.1").exists());
        assert_eq!(
            fs::read_to_string(dir.path().join("tominer.log.1")).unwrap(),
            "0123456789abcdef"
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "next-line\n");

        // Trigger a second rotation so `.1` shifts to `.2` and fresh active handle is reopened.
        g.write_all(b"third-generation!").unwrap();
        g.flush().unwrap();

        assert_eq!(
            fs::read_to_string(dir.path().join("tominer.log.2")).unwrap(),
            "0123456789abcdef"
        );
        assert_eq!(
            fs::read_to_string(dir.path().join("tominer.log.1")).unwrap(),
            "next-line\n"
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "third-generation!");

        // Verify recovery if `file` was transiently `None` (e.g., failed reopen).
        shared.inner.lock().unwrap().file = None;
        g.write_all(b"reopened").unwrap();
        g.flush().unwrap();
        assert!(shared.inner.lock().unwrap().file.is_some());
    }
}
