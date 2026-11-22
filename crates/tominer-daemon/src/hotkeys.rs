//! TTY-only non-blocking keyboard listener (`l`/`h` pool switching) with RAII termios restoration.

use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use tominer_stratum::PoolManagerHandle;
#[cfg(unix)]
use tominer_stratum::PoolSwitchCommand;

/// RAII handle for the background `tominer-tty-keys` listener thread.
///
/// Dropping this guard signals the listener thread to exit and joins it so
/// terminal attributes are restored before the process terminates.
pub struct TtyHotkeysGuard {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl TtyHotkeysGuard {
    /// Signals the hotkey thread to stop and waits for it to restore termios state.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for TtyHotkeysGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Spawns the `tominer-tty-keys` thread ONLY when `stdin.is_terminal() && pool_count > 1`.
///
/// When `!stdin.is_terminal()` (pipes, systemd, Docker, CI) or `pool_count <= 1`,
/// returns `None` immediately without reading `stdin` or modifying terminal attributes.
pub fn spawn_tty_hotkeys(
    pool_handle: PoolManagerHandle,
    pool_count: usize,
) -> Option<TtyHotkeysGuard> {
    if pool_count <= 1 || !std::io::stdin().is_terminal() {
        return None;
    }

    #[cfg(unix)]
    {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);

        let handle = std::thread::Builder::new()
            .name("tominer-tty-keys".to_string())
            .spawn(move || {
                run_unix_tty_loop(pool_handle, stop_clone);
            })
            .ok()?;

        Some(TtyHotkeysGuard {
            stop,
            handle: Some(handle),
        })
    }

    #[cfg(not(unix))]
    {
        let _ = pool_handle;
        None
    }
}

#[cfg(unix)]
struct TermiosGuard {
    fd: libc::c_int,
    orig: libc::termios,
}

#[cfg(unix)]
impl TermiosGuard {
    fn enter(fd: libc::c_int) -> std::io::Result<Self> {
        // SAFETY: `libc::termios` is a plain C struct; zero-initialization is valid
        // before passing `&mut orig` to `libc::tcgetattr`.
        let mut orig: libc::termios = unsafe { std::mem::zeroed() };
        // SAFETY: `fd` is `STDIN_FILENO` (verified as a terminal by `is_terminal()`),
        // and `orig` is a valid aligned `termios` buffer.
        if unsafe { libc::tcgetattr(fd, &mut orig) } != 0 {
            return Err(std::io::Error::last_os_error());
        }

        let mut raw = orig;
        raw.c_lflag &= !(libc::ICANON | libc::ECHO);
        raw.c_cc[libc::VMIN] = 0;
        raw.c_cc[libc::VTIME] = 1; // 100 ms read timeout so stop flag is checked promptly.

        // SAFETY: `fd` is an open terminal descriptor and `raw` is a valid `termios` struct
        // derived from `tcgetattr`.
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &raw) } != 0 {
            return Err(std::io::Error::last_os_error());
        }

        Ok(Self { fd, orig })
    }
}

#[cfg(unix)]
impl Drop for TermiosGuard {
    fn drop(&mut self) {
        // SAFETY: `self.fd` and `self.orig` were captured by `tcgetattr` in `enter`;
        // unconditionally restoring `self.orig` on drop returns canonical + echo mode.
        unsafe {
            let _ = libc::tcsetattr(self.fd, libc::TCSANOW, &self.orig);
        }
    }
}

#[cfg(unix)]
fn run_unix_tty_loop(pool_handle: PoolManagerHandle, stop: Arc<AtomicBool>) {
    let Ok(_termios) = TermiosGuard::enter(libc::STDIN_FILENO) else {
        return;
    };

    tracing::info!("interactive TTY hotkeys active: press 'l' (next pool) or 'h' (prev pool)");

    let mut byte = [0u8; 1];
    while !stop.load(Ordering::Acquire) {
        // SAFETY: `STDIN_FILENO` is an open file descriptor and `byte` is a valid
        // 1-byte writable buffer.
        let n = unsafe {
            libc::read(
                libc::STDIN_FILENO,
                byte.as_mut_ptr().cast::<libc::c_void>(),
                1,
            )
        };

        if n == 1 {
            match byte[0] {
                b'l' => {
                    tracing::info!("hotkey 'l': switching to next pool");
                    let _ = pool_handle.switch_pool(PoolSwitchCommand::Next);
                }
                b'h' => {
                    tracing::info!("hotkey 'h': switching to previous pool");
                    let _ = pool_handle.switch_pool(PoolSwitchCommand::Prev);
                }
                _ => {}
            }
        } else if n < 0 {
            let err = std::io::Error::last_os_error();
            if matches!(
                err.kind(),
                std::io::ErrorKind::Interrupted | std::io::ErrorKind::WouldBlock
            ) {
                continue;
            }
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tominer_core::protocol::{PoolIdentity, PoolUri};
    use tominer_stratum::{PoolManager, PoolManagerConfig};

    #[tokio::test]
    async fn non_tty_or_single_pool_returns_none() {
        let pool = PoolUri::parse("stratum+tcp://127.0.0.1:3333").expect("valid uri");
        let identity = PoolIdentity::resolve("prl1qtest", None).expect("valid id");
        let cfg = PoolManagerConfig::new(vec![pool], identity, "x");
        if let Ok((handle, _task)) = PoolManager::spawn(cfg) {
            assert!(
                spawn_tty_hotkeys(handle.clone(), 1).is_none(),
                "single-pool mode must never spawn hotkey thread"
            );
            if !std::io::stdin().is_terminal() {
                assert!(
                    spawn_tty_hotkeys(handle, 2).is_none(),
                    "non-TTY stdin must never spawn hotkey thread"
                );
            }
        }
    }
}
