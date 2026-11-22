//! Length-prefixed JSON IPC protocol over Unix domain socket (Linux/Unix) or Named Pipe
//! (`\\.\pipe\tominer-oc-helper`, Windows) between `tominer` and `tominer-oc-helper`,
//! with Linux `SO_PEERCRED` peer credential extraction.

use std::io::{self, Read, Write};
#[cfg(any(unix, windows))]
use std::path::PathBuf;
use std::path::Path;
#[cfg(any(unix, windows))]
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use tominer_core::types::PciBusId;

use crate::oc::rollback::GpuBaselineSnapshot;
#[cfg(any(unix, windows))]
use crate::oc::{DevicePin, GpuOcSpec, OcApplyResult, OcBackend, OcError};
#[cfg(not(any(unix, windows)))]
use crate::oc::{DevicePin, GpuOcSpec, OcApplyResult};

/// Protocol version spoken between `tominer` and `tominer-oc-helper`.
pub const HELPER_IPC_PROTOCOL_VERSION: u32 = 1;

/// Maximum serialized IPC message size (`1 MiB`).
pub const MAX_HELPER_FRAME_BYTES: usize = 1024 * 1024;

/// Default lease heartbeat interval (`15 s`) for dead-man baseline rollback.
pub const HELPER_LEASE_SECS: u64 = 15;

/// Default Windows Named Pipe path for `tominer-oc-helper`.
pub const DEFAULT_WINDOWS_PIPE_NAME: &str = r"\\.\pipe\tominer-oc-helper";

/// Normalizes a configured helper endpoint path to a Windows Named Pipe path.
///
/// Paths already beginning with `\\.\pipe\` (case-insensitive) are preserved verbatim;
/// empty paths or Unix-style paths (such as `/run/tominer-oc-helper/oc.sock`) map to
/// [`DEFAULT_WINDOWS_PIPE_NAME`].
pub fn normalize_windows_pipe_name(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.len() >= 9 && trimmed[..9].eq_ignore_ascii_case(r"\\.\pipe\") {
        trimmed.to_string()
    } else {
        DEFAULT_WINDOWS_PIPE_NAME.to_string()
    }
}

/// Client-to-helper IPC request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OcHelperRequest {
    Handshake {
        protocol_version: u32,
        miner_pid: u32,
        devices: Vec<DevicePin>,
    },
    Heartbeat,
    ApplyOc {
        pci_bus_id: PciBusId,
        uuid: Option<String>,
        spec: GpuOcSpec,
    },
    SetFanDuty {
        pci_bus_id: PciBusId,
        duty_pct: u8,
    },
    QuerySnapshot {
        pci_bus_id: PciBusId,
    },
    RollbackDevice {
        pci_bus_id: PciBusId,
    },
    RollbackAll,
}

/// Helper-to-client IPC response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum OcHelperResponse {
    HandshakeAck {
        protocol_version: u32,
        server_pid: u32,
    },
    HeartbeatAck,
    OcApplied {
        result: OcApplyResult,
    },
    FanSet,
    Snapshot {
        baseline: Option<Box<GpuBaselineSnapshot>>,
        current: Option<GpuOcSpec>,
    },
    RolledBack,
    Error {
        code: String,
        message: String,
    },
}

/// Authenticated Unix domain socket peer credentials extracted via `SO_PEERCRED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCredentials {
    pub pid: u32,
    pub uid: u32,
    pub gid: u32,
}

/// Extracts peer PID/UID/GID from a connected Unix stream socket via `SO_PEERCRED`.
#[cfg(target_os = "linux")]
pub fn extract_peer_credentials(
    stream: &std::os::unix::net::UnixStream,
) -> io::Result<PeerCredentials> {
    use std::os::fd::AsRawFd;

    let fd = stream.as_raw_fd();
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;

    let rc = unsafe {
        // SAFETY: `fd` is a valid connected Unix socket FD owned by `stream`; `cred` is properly
        // aligned writable `libc::ucred` storage and `len` is initialized to its exact byte size.
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(PeerCredentials {
        pid: u32::try_from(cred.pid).unwrap_or(0),
        uid: cred.uid,
        gid: cred.gid,
    })
}

/// Writes a 4-byte big-endian length-prefixed JSON frame to `writer`.
pub fn write_helper_frame<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> io::Result<()> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    if payload.len() > MAX_HELPER_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame exceeds {MAX_HELPER_FRAME_BYTES} B limit"),
        ));
    }
    let len_be = (payload.len() as u32).to_be_bytes();
    writer.write_all(&len_be)?;
    writer.write_all(&payload)?;
    writer.flush()
}

/// Reads a bounded 4-byte big-endian length-prefixed JSON frame from `reader`.
pub fn read_helper_frame<R: Read, T: for<'de> Deserialize<'de>>(reader: &mut R) -> io::Result<T> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf)?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > MAX_HELPER_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid helper IPC frame length {len}"),
        ));
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    serde_json::from_slice(&buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
}

#[cfg(unix)]
type HelperStream = std::os::unix::net::UnixStream;

#[cfg(windows)]
type HelperStream = std::fs::File;

#[cfg(unix)]
fn open_helper_stream(path: &Path) -> io::Result<(PathBuf, HelperStream)> {
    let resolved = path.to_path_buf();
    let stream = std::os::unix::net::UnixStream::connect(&resolved)?;
    Ok((resolved, stream))
}

#[cfg(windows)]
fn open_helper_stream(path: &Path) -> io::Result<(PathBuf, HelperStream)> {
    const ERROR_PIPE_BUSY: i32 = 231;

    #[link(name = "kernel32")]
    extern "system" {
        fn WaitNamedPipeW(lp_named_pipe_name: *const u16, n_time_out: u32) -> i32;
    }

    let pipe_name = normalize_windows_pipe_name(path);
    let open = || {
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&pipe_name)
    };

    let stream = match open() {
        Ok(f) => f,
        Err(e) if e.raw_os_error() == Some(ERROR_PIPE_BUSY) => {
            let mut wide: Vec<u16> = pipe_name.encode_utf16().collect();
            wide.push(0);
            let waited = unsafe {
                // SAFETY: `wide` is a NUL-terminated UTF-16 pipe name; `WaitNamedPipeW` only reads it.
                WaitNamedPipeW(wide.as_ptr(), 2_000)
            };
            if waited == 0 {
                return Err(io::Error::last_os_error());
            }
            open()?
        }
        Err(e) => return Err(e),
    };
    Ok((PathBuf::from(pipe_name), stream))
}

/// Synchronous IPC client speaking to `tominer-oc-helper` over Unix domain socket (Linux/Unix)
/// or Windows Named Pipe (`\\.\pipe\tominer-oc-helper`) and implementing [`OcBackend`].
#[cfg(any(unix, windows))]
pub struct OcHelperClient {
    socket_path: PathBuf,
    stream: Mutex<HelperStream>,
}

#[cfg(any(unix, windows))]
impl OcHelperClient {
    /// Connects to `socket_path` (or Named Pipe on Windows) and completes the protocol v1 `Handshake`.
    pub fn connect(socket_path: impl AsRef<Path>, devices: Vec<DevicePin>) -> Result<Self, OcError> {
        let (path, mut stream) = open_helper_stream(socket_path.as_ref()).map_err(|e| {
            OcError::Io(format!(
                "connect helper '{}': {e}",
                socket_path.as_ref().display()
            ))
        })?;

        let req = OcHelperRequest::Handshake {
            protocol_version: HELPER_IPC_PROTOCOL_VERSION,
            miner_pid: std::process::id(),
            devices,
        };
        write_helper_frame(&mut stream, &req)
            .map_err(|e| OcError::Io(format!("send handshake: {e}")))?;
        let resp: OcHelperResponse = read_helper_frame(&mut stream)
            .map_err(|e| OcError::Io(format!("read handshake ack: {e}")))?;
        match resp {
            OcHelperResponse::HandshakeAck {
                protocol_version: HELPER_IPC_PROTOCOL_VERSION,
                ..
            } => Ok(Self {
                socket_path: path,
                stream: Mutex::new(stream),
            }),
            OcHelperResponse::HandshakeAck {
                protocol_version, ..
            } => Err(OcError::Backend(format!(
                "helper protocol version mismatch: {protocol_version}"
            ))),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("helper handshake error [{code}]: {message}")))
            }
            other => Err(OcError::Backend(format!(
                "unexpected helper handshake response: {other:?}"
            ))),
        }
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Sends a lease heartbeat to reset the helper's dead-man rollback timer.
    pub fn send_heartbeat(&self) -> Result<(), OcError> {
        match self.roundtrip(&OcHelperRequest::Heartbeat)? {
            OcHelperResponse::HeartbeatAck => Ok(()),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!("unexpected heartbeat ack: {other:?}"))),
        }
    }

    /// Queries the helper's captured baseline and current OC spec for `pci`.
    pub fn query_snapshot(
        &self,
        pci: &PciBusId,
    ) -> Result<(Option<GpuBaselineSnapshot>, Option<GpuOcSpec>), OcError> {
        match self.roundtrip(&OcHelperRequest::QuerySnapshot {
            pci_bus_id: pci.clone(),
        })? {
            OcHelperResponse::Snapshot { baseline, current } => {
                Ok((baseline.map(|b| *b), current))
            }
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!("unexpected snapshot reply: {other:?}"))),
        }
    }

    /// Instructs the helper to roll back all GPUs.
    pub fn rollback_all_remote(&self) -> Result<(), OcError> {
        match self.roundtrip(&OcHelperRequest::RollbackAll)? {
            OcHelperResponse::RolledBack => Ok(()),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!("unexpected rollback reply: {other:?}"))),
        }
    }

    fn roundtrip(&self, req: &OcHelperRequest) -> Result<OcHelperResponse, OcError> {
        let mut guard = self
            .stream
            .lock()
            .map_err(|_| OcError::Io("helper IPC mutex poisoned".into()))?;
        write_helper_frame(&mut *guard, req)
            .map_err(|e| OcError::Io(format!("helper write: {e}")))?;
        read_helper_frame(&mut *guard).map_err(|e| OcError::Io(format!("helper read: {e}")))
    }
}

#[cfg(any(unix, windows))]
impl OcBackend for OcHelperClient {
    fn query_device_pin(&self, pci: &PciBusId) -> Result<DevicePin, OcError> {
        let (baseline, _) = self.query_snapshot(pci)?;
        if let Some(b) = baseline {
            Ok(b.pin)
        } else {
            Ok(DevicePin {
                pci_bus_id: pci.clone(),
                uuid: None,
            })
        }
    }

    fn capture_baseline(&self, pin: &DevicePin) -> Result<GpuBaselineSnapshot, OcError> {
        let (baseline, _) = self.query_snapshot(&pin.pci_bus_id)?;
        Ok(baseline.unwrap_or(GpuBaselineSnapshot {
            pin: pin.clone(),
            vendor: tominer_core::types::DeviceVendor::Amd,
            amd: None,
            nvml: None,
            adl2: None,
            nvapi: None,
        }))
    }

    fn apply_oc(
        &self,
        pin: &DevicePin,
        _baseline: &GpuBaselineSnapshot,
        spec: &GpuOcSpec,
    ) -> Result<OcApplyResult, OcError> {
        match self.roundtrip(&OcHelperRequest::ApplyOc {
            pci_bus_id: pin.pci_bus_id.clone(),
            uuid: pin.uuid.clone(),
            spec: spec.clone(),
        })? {
            OcHelperResponse::OcApplied { result } => Ok(result),
            OcHelperResponse::Error { code, message } => {
                if code == "identity_mismatch" {
                    Err(OcError::IdentityMismatch {
                        expected_pci: pin.pci_bus_id.to_string(),
                        actual_pci: pin.pci_bus_id.to_string(),
                        expected_uuid: pin.uuid.clone(),
                        actual_uuid: None,
                    })
                } else if code == "permission_denied" {
                    Err(OcError::PermissionDenied(message))
                } else {
                    Err(OcError::Backend(format!("[{code}] {message}")))
                }
            }
            other => Err(OcError::Backend(format!("unexpected apply reply: {other:?}"))),
        }
    }

    fn set_fan_duty(&self, pin: &DevicePin, duty_pct: u8) -> Result<(), OcError> {
        match self.roundtrip(&OcHelperRequest::SetFanDuty {
            pci_bus_id: pin.pci_bus_id.clone(),
            duty_pct,
        })? {
            OcHelperResponse::FanSet => Ok(()),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!("unexpected fan reply: {other:?}"))),
        }
    }

    fn rollback_device(&self, baseline: &GpuBaselineSnapshot) -> Result<(), OcError> {
        match self.roundtrip(&OcHelperRequest::RollbackDevice {
            pci_bus_id: baseline.pin.pci_bus_id.clone(),
        })? {
            OcHelperResponse::RolledBack => Ok(()),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!("unexpected rollback reply: {other:?}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::oc::OcApplyStatus;
    #[cfg(unix)]
    use std::os::unix::net::UnixListener;
    #[cfg(unix)]
    use std::thread;

    #[test]
    fn windows_pipe_name_normalization() {
        assert_eq!(
            normalize_windows_pipe_name(Path::new(r"\\.\pipe\tominer-oc-helper")),
            r"\\.\pipe\tominer-oc-helper"
        );
        assert_eq!(
            normalize_windows_pipe_name(Path::new(r"\\.\PIPE\custom-oc")),
            r"\\.\PIPE\custom-oc"
        );
        assert_eq!(
            normalize_windows_pipe_name(Path::new("/run/tominer-oc-helper/oc.sock")),
            DEFAULT_WINDOWS_PIPE_NAME
        );
        assert_eq!(
            normalize_windows_pipe_name(Path::new("")),
            DEFAULT_WINDOWS_PIPE_NAME
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_handshake_peercred_apply_and_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("oc-helper.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server_handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            #[cfg(target_os = "linux")]
            {
                let creds = extract_peer_credentials(&stream).unwrap();
                assert_eq!(creds.pid, std::process::id());
            }

            // 1. Handshake
            let req: OcHelperRequest = read_helper_frame(&mut stream).unwrap();
            assert!(matches!(req, OcHelperRequest::Handshake { protocol_version: 1, .. }));
            write_helper_frame(
                &mut stream,
                &OcHelperResponse::HandshakeAck {
                    protocol_version: 1,
                    server_pid: std::process::id(),
                },
            )
            .unwrap();

            // 2. Heartbeat
            let hb: OcHelperRequest = read_helper_frame(&mut stream).unwrap();
            assert_eq!(hb, OcHelperRequest::Heartbeat);
            write_helper_frame(&mut stream, &OcHelperResponse::HeartbeatAck).unwrap();

            // 3. ApplyOc
            let apply: OcHelperRequest = read_helper_frame(&mut stream).unwrap();
            assert!(matches!(apply, OcHelperRequest::ApplyOc { .. }));
            write_helper_frame(
                &mut stream,
                &OcHelperResponse::OcApplied {
                    result: OcApplyResult {
                        status: OcApplyStatus::Applied,
                        actual_mem_mhz: Some(405),
                        applied_lock_mhz: Some(405),
                        ..Default::default()
                    },
                },
            )
            .unwrap();

            // 4. RollbackAll
            let rb: OcHelperRequest = read_helper_frame(&mut stream).unwrap();
            assert_eq!(rb, OcHelperRequest::RollbackAll);
            write_helper_frame(&mut stream, &OcHelperResponse::RolledBack).unwrap();
        });

        let pci = PciBusId::parse("09:00.0").unwrap();
        let pin = DevicePin {
            pci_bus_id: pci.clone(),
            uuid: Some("AMD-UUID".into()),
        };
        let client = OcHelperClient::connect(&sock_path, vec![pin.clone()]).unwrap();
        client.send_heartbeat().unwrap();

        let base = GpuBaselineSnapshot {
            pin: pin.clone(),
            vendor: tominer_core::types::DeviceVendor::Amd,
            amd: None,
            nvml: None,
            adl2: None,
            nvapi: None,
        };
        let res = client
            .apply_oc(
                &pin,
                &base,
                &GpuOcSpec {
                    lmem_mhz: Some(405),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(res.status, OcApplyStatus::Applied);
        assert_eq!(res.applied_lock_mhz, Some(405));

        client.rollback_all_remote().unwrap();
        server_handle.join().unwrap();
    }
}
