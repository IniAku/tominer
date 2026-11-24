//! Versioned `PRLI` binary IPC framing between supervisor and worker processes.

use std::io::{self, ErrorKind, Read, Write};

use bincode::Options;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_big_array::BigArray;
use thiserror::Error;

use crate::protocol::ProofEncoding;
use crate::types::{GpuLifecycleState, WorkerDeviceDescriptor};

/// 4-byte little-endian magic `"PRLI"` (`0x5052_4C49`).
pub const IPC_MAGIC: u32 = 0x5052_4C49;

/// Binary IPC protocol version (`1`).
pub const IPC_PROTOCOL_VERSION: u16 = 1;

/// Flag bit indicating an urgent cancellation frame (`CancelJob` / `ChallengeCancel`).
pub const IPC_FLAG_URGENT: u16 = 0x0001;

/// Hard maximum IPC payload size (`4 MiB`).
pub const MAX_IPC_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Fixed little-endian binary frame header size in bytes (`magic + version + flags + payload_len`).
pub const IPC_HEADER_BYTES: usize = 12;

/// Decoded 12-byte `PRLI` frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpcFrameHeader {
    pub magic: u32,
    pub version: u16,
    pub flags: u16,
    pub payload_len: u32,
}

impl IpcFrameHeader {
    /// Returns `true` if the urgent cancellation flag bit is set.
    pub const fn is_urgent(self) -> bool {
        self.flags & IPC_FLAG_URGENT != 0
    }
}

/// Versioned envelope wrapping every IPC message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IpcEnvelope<T> {
    pub seq: u64,
    pub sent_at_ms: u64,
    pub body: T,
}

/// Reason supplied by supervisor when requesting graceful worker shutdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShutdownReason {
    Signal,
    ApiConfigReload,
    AllGpusRetired,
    GpuFault,
    FreezeWatchdog,
    SupervisorShutdown,
}

fn default_cert_version() -> u32 {
    3
}

/// Commands sent from supervisor (or `--isolate-gpus` broker) to a worker process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SupervisorToWorker {
    /// Initial handshake confirming protocol version, assigned PCI filter, and fault counters.
    HelloAck {
        protocol_version: u16,
        worker_id: u32,
        assigned_pci: Option<String>,
        prior_fault_count: u32,
        prior_freeze_count: u32,
        vram_quarantine_required: bool,
    },
    /// Broadcast a newly validated 76-byte Pearl job header + target + nonce partition.
    AssignJob {
        job_generation: u64,
        job_id: String,
        #[serde(with = "BigArray")]
        header_76b: [u8; 76],
        target_be: [u8; 32],
        clean_jobs: bool,
        #[serde(default = "default_cert_version")]
        cert_version: u32,
        nonce_start: u64,
        nonce_stride: u64,
    },
    /// Immediate cooperative cancellation (triggers `cuGraphConditionalHandle` / HIP cancel).
    CancelJob { superseded_generation: u64 },
    /// Updated `pearl.set_mining_params` geometry.
    UpdateMiningParams {
        m: u32,
        n: u32,
        k: u32,
        rank: u32,
        rows_pattern: String,
        cols_pattern: String,
    },
    /// Pool anti-bot `pearl.challenge` dispatched to GPU BLAKE3 solver.
    ChallengeRequest {
        challenge_id: u64,
        seed_hex: String,
        difficulty: u64,
    },
    /// Cancels an in-flight `pearl.challenge`.
    ChallengeCancel { challenge_id: u64 },
    /// Updates the worker's ORed pause bitmask (`bit0=thermal, bit1=schedule, bit2=api`).
    SetPauseMask { pci_bus_id: String, mask: u8 },
    /// Requests graceful shutdown with bounded found-share drain timeout.
    RequestShutdown {
        reason: ShutdownReason,
        drain_timeout_secs: u16,
    },
    /// Liveness probe from supervisor watchdog.
    Ping { nonce: u64 },
}

impl SupervisorToWorker {
    /// Returns the recommended wire flags (`IPC_FLAG_URGENT` for cancellations, `0` otherwise).
    pub const fn wire_flags(&self) -> u16 {
        match self {
            Self::CancelJob { .. } | Self::ChallengeCancel { .. } => IPC_FLAG_URGENT,
            _ => 0,
        }
    }
}

/// Events and verified shares sent from a worker process back to the supervisor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WorkerToSupervisor {
    /// Sent once devices pass init, optional `vram_check`, and mandatory dual-hit + Merkle self-test.
    WorkerReady {
        worker_pid: u32,
        devices: Vec<WorkerDeviceDescriptor>,
    },
    /// Periodic (1 s) telemetry heartbeat carrying hashrate, slice progress, and quarantine stats.
    TelemetryHeartbeat {
        pci_bus_id: String,
        state: GpuLifecycleState,
        hashrate_hs: f64,
        slices_completed: u64,
        last_slice_ms: u64,
        pow_ref_rejected_hits: u64,
        quarantined_vram_mib: u32,
        active_lane: String,
    },
    /// Candidate hit already verified by worker CPU `pow_ref` gate and compressed for Stratum submit.
    VerifiedShare {
        pci_bus_id: String,
        job_generation: u64,
        job_id: String,
        plain_proof_encoded: String,
        encoding: ProofEncoding,
        reported_hs: f64,
    },
    /// Completed `pearl.challenge_response` payload.
    ChallengeResponse {
        challenge_id: u64,
        solution_hex: String,
    },
    /// Explicit device state transition (never silent zero hashrate).
    GpuStateChanged {
        pci_bus_id: String,
        state: GpuLifecycleState,
        error: Option<String>,
    },
    /// Structured diagnostic report written immediately prior to `exit 72`.
    FaultReport {
        pci_bus_id: String,
        driver_code: i64,
        stage: String,
        detail: String,
    },
    /// Structured freeze report emitted prior to `exit 74`.
    FreezeReport {
        pci_bus_id: String,
        elapsed_secs: u64,
    },
    /// Confirms bounded share drain completed prior to clean exit.
    DrainComplete {
        drained_shares: u32,
        dropped_shares: u32,
    },
    /// Liveness response to [`SupervisorToWorker::Ping`].
    Pong { nonce: u64 },
}

/// Errors encountered while encoding, decoding, reading, or writing `PRLI` IPC frames.
#[derive(Debug, Error)]
pub enum IpcError {
    #[error("invalid IPC frame magic 0x{actual:08x} (expected 0x{IPC_MAGIC:08x})")]
    InvalidMagic { actual: u32 },

    #[error("unsupported IPC protocol version {actual} (expected {IPC_PROTOCOL_VERSION})")]
    UnsupportedVersion { actual: u16 },

    #[error("IPC frame payload length {len} exceeds maximum {MAX_IPC_FRAME_BYTES} bytes")]
    FrameTooLarge { len: usize },

    #[error("IPC encode error: {0}")]
    Encode(String),

    #[error("IPC decode error: {0}")]
    Decode(String),

    #[error("IPC I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Encodes an [`IpcEnvelope`] into a framed little-endian `PRLI` byte vector.
pub fn encode_frame<T: Serialize>(
    envelope: &IpcEnvelope<T>,
    flags: u16,
) -> Result<Vec<u8>, IpcError> {
    let payload = bincode::serialize(envelope).map_err(|e| IpcError::Encode(e.to_string()))?;
    if payload.len() > MAX_IPC_FRAME_BYTES {
        return Err(IpcError::FrameTooLarge { len: payload.len() });
    }
    let payload_len = payload.len() as u32;

    let mut frame = Vec::with_capacity(IPC_HEADER_BYTES + payload.len());
    frame.extend_from_slice(&IPC_MAGIC.to_le_bytes());
    frame.extend_from_slice(&IPC_PROTOCOL_VERSION.to_le_bytes());
    frame.extend_from_slice(&flags.to_le_bytes());
    frame.extend_from_slice(&payload_len.to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Validates and decodes a 12-byte little-endian `PRLI` frame header.
pub fn decode_frame_header(header: &[u8; IPC_HEADER_BYTES]) -> Result<IpcFrameHeader, IpcError> {
    let magic = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    if magic != IPC_MAGIC {
        return Err(IpcError::InvalidMagic { actual: magic });
    }
    let version = u16::from_le_bytes([header[4], header[5]]);
    if version != IPC_PROTOCOL_VERSION {
        return Err(IpcError::UnsupportedVersion { actual: version });
    }
    let flags = u16::from_le_bytes([header[6], header[7]]);
    let payload_len = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
    if (payload_len as usize) > MAX_IPC_FRAME_BYTES {
        return Err(IpcError::FrameTooLarge {
            len: payload_len as usize,
        });
    }
    Ok(IpcFrameHeader {
        magic,
        version,
        flags,
        payload_len,
    })
}

/// Decodes a `bincode`-serialized [`IpcEnvelope`] payload with a strict allocation limit.
pub fn decode_frame_payload<T: DeserializeOwned>(
    payload: &[u8],
) -> Result<IpcEnvelope<T>, IpcError> {
    if payload.len() > MAX_IPC_FRAME_BYTES {
        return Err(IpcError::FrameTooLarge { len: payload.len() });
    }
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .allow_trailing_bytes()
        .with_limit(MAX_IPC_FRAME_BYTES as u64)
        .deserialize(payload)
        .map_err(|e| IpcError::Decode(e.to_string()))
}

/// Writes a framed `PRLI` message to `writer` and flushes it.
pub fn write_frame<W: Write, T: Serialize>(
    writer: &mut W,
    envelope: &IpcEnvelope<T>,
    flags: u16,
) -> Result<(), IpcError> {
    let frame = encode_frame(envelope, flags)?;
    writer.write_all(&frame)?;
    writer.flush()?;
    Ok(())
}

/// Reads and decodes a single framed `PRLI` message from `reader`.
pub fn read_frame<R: Read, T: DeserializeOwned>(
    reader: &mut R,
) -> Result<(IpcFrameHeader, IpcEnvelope<T>), IpcError> {
    let mut header_buf = [0u8; IPC_HEADER_BYTES];
    reader.read_exact(&mut header_buf)?;
    let header = decode_frame_header(&header_buf)?;
    let mut payload = vec![0u8; header.payload_len as usize];
    reader.read_exact(&mut payload)?;
    let envelope = decode_frame_payload(&payload)?;
    Ok((header, envelope))
}

/// Persistent incremental `PRLI` frame reader that buffers partial header and payload reads across
/// `WouldBlock`, `TimedOut`, and `Interrupted` boundaries so prefix bytes are never lost and
/// framing never desynchronizes on short-timeout or non-blocking IPC streams.
#[derive(Debug, Default)]
pub struct IncrementalFrameReader {
    header_buf: [u8; IPC_HEADER_BYTES],
    header_read: usize,
    parsed_header: Option<IpcFrameHeader>,
    payload_buf: Vec<u8>,
    payload_read: usize,
}

impl IncrementalFrameReader {
    /// Creates an empty [`IncrementalFrameReader`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when prefix bytes of an incomplete frame are currently buffered.
    pub fn has_partial_frame(&self) -> bool {
        self.header_read > 0 || self.parsed_header.is_some()
    }

    /// Discards any buffered partial frame state.
    pub fn clear(&mut self) {
        self.header_read = 0;
        self.parsed_header = None;
        self.payload_buf.clear();
        self.payload_read = 0;
    }

    /// Attempts to read and decode the next framed `PRLI` message from `reader`.
    ///
    /// On `WouldBlock` or `TimedOut`, all bytes read so far are preserved internally and the
    /// `IpcError::Io` error is returned so the caller can poll again without losing framing sync.
    /// `Interrupted` errors are retried transparently.
    pub fn read_frame<R: Read, T: DeserializeOwned>(
        &mut self,
        reader: &mut R,
    ) -> Result<(IpcFrameHeader, IpcEnvelope<T>), IpcError> {
        if self.parsed_header.is_none() {
            while self.header_read < IPC_HEADER_BYTES {
                match reader.read(&mut self.header_buf[self.header_read..]) {
                    Ok(0) => {
                        return Err(IpcError::Io(io::Error::new(
                            ErrorKind::UnexpectedEof,
                            "EOF while reading PRLI frame header",
                        )));
                    }
                    Ok(n) => {
                        self.header_read += n;
                    }
                    Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => return Err(IpcError::Io(e)),
                }
            }

            let header = match decode_frame_header(&self.header_buf) {
                Ok(h) => h,
                Err(err) => {
                    self.clear();
                    return Err(err);
                }
            };
            self.parsed_header = Some(header);
            self.payload_buf = vec![0u8; header.payload_len as usize];
            self.payload_read = 0;
        }

        let header = self
            .parsed_header
            .expect("header parsed before payload read");

        while self.payload_read < self.payload_buf.len() {
            match reader.read(&mut self.payload_buf[self.payload_read..]) {
                Ok(0) => {
                    return Err(IpcError::Io(io::Error::new(
                        ErrorKind::UnexpectedEof,
                        "EOF while reading PRLI frame payload",
                    )));
                }
                Ok(n) => {
                    self.payload_read += n;
                }
                Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(IpcError::Io(e)),
            }
        }

        let payload = std::mem::take(&mut self.payload_buf);
        self.clear();
        let envelope = decode_frame_payload(&payload)?;
        Ok((header, envelope))
    }

    /// Convenience wrapper over [`Self::read_frame`] that converts `WouldBlock` and `TimedOut`
    /// into `Ok(None)` while preserving all buffered prefix bytes for the next call.
    pub fn try_read_frame<R: Read, T: DeserializeOwned>(
        &mut self,
        reader: &mut R,
    ) -> Result<Option<(IpcFrameHeader, IpcEnvelope<T>)>, IpcError> {
        match self.read_frame(reader) {
            Ok(frame) => Ok(Some(frame)),
            Err(IpcError::Io(ref e))
                if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) =>
            {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn roundtrip_assign_job_and_urgent_cancel() {
        let assign = IpcEnvelope {
            seq: 7,
            sent_at_ms: 1_700_000_000_000,
            body: SupervisorToWorker::AssignJob {
                job_generation: 3,
                job_id: "job-42".into(),
                header_76b: [0xab; 76],
                target_be: [0x01; 32],
                clean_jobs: true,
                cert_version: 3,
                nonce_start: 100,
                nonce_stride: 1,
            },
        };
        let cancel = IpcEnvelope {
            seq: 8,
            sent_at_ms: 1_700_000_000_050,
            body: SupervisorToWorker::CancelJob {
                superseded_generation: 3,
            },
        };

        let mut buf = Vec::new();
        write_frame(&mut buf, &assign, assign.body.wire_flags()).unwrap();
        write_frame(&mut buf, &cancel, cancel.body.wire_flags()).unwrap();

        let mut cursor = Cursor::new(buf);
        let (h1, m1): (_, IpcEnvelope<SupervisorToWorker>) = read_frame(&mut cursor).unwrap();
        assert!(!h1.is_urgent());
        assert_eq!(m1, assign);

        let (h2, m2): (_, IpcEnvelope<SupervisorToWorker>) = read_frame(&mut cursor).unwrap();
        assert!(h2.is_urgent());
        assert_eq!(m2, cancel);
    }

    #[test]
    fn header_rejects_bad_magic_version_and_oversized_frame() {
        let mut bad_magic = [0u8; IPC_HEADER_BYTES];
        bad_magic[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        assert!(matches!(
            decode_frame_header(&bad_magic),
            Err(IpcError::InvalidMagic { .. })
        ));

        let mut bad_ver = [0u8; IPC_HEADER_BYTES];
        bad_ver[0..4].copy_from_slice(&IPC_MAGIC.to_le_bytes());
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(matches!(
            decode_frame_header(&bad_ver),
            Err(IpcError::UnsupportedVersion { actual: 2 })
        ));

        let mut too_big = [0u8; IPC_HEADER_BYTES];
        too_big[0..4].copy_from_slice(&IPC_MAGIC.to_le_bytes());
        too_big[4..6].copy_from_slice(&IPC_PROTOCOL_VERSION.to_le_bytes());
        too_big[8..12].copy_from_slice(&((MAX_IPC_FRAME_BYTES as u32) + 1).to_le_bytes());
        assert!(matches!(
            decode_frame_header(&too_big),
            Err(IpcError::FrameTooLarge { .. })
        ));
    }

    #[test]
    fn payload_decoder_rejects_malicious_huge_length_prefix_without_oom() {
        // Craft a tiny payload claiming a multi-gigabyte string inside IpcEnvelope<SupervisorToWorker>.
        let mut crafted = Vec::new();
        crafted.extend_from_slice(&1u64.to_le_bytes()); // seq
        crafted.extend_from_slice(&2u64.to_le_bytes()); // sent_at_ms
        crafted.extend_from_slice(&1u32.to_le_bytes()); // AssignJob variant index
        crafted.extend_from_slice(&1u64.to_le_bytes()); // job_generation
        crafted.extend_from_slice(&(u64::MAX / 2).to_le_bytes()); // huge job_id String length
        let err = decode_frame_payload::<SupervisorToWorker>(&crafted).unwrap_err();
        assert!(matches!(err, IpcError::Decode(_)));
    }

    enum ReadStep {
        Bytes(usize),
        WouldBlock,
        TimedOut,
        Interrupted,
    }

    struct ScriptedReader {
        data: Vec<u8>,
        pos: usize,
        steps: std::collections::VecDeque<ReadStep>,
    }

    impl Read for ScriptedReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            match self.steps.pop_front() {
                Some(ReadStep::WouldBlock) => {
                    Err(io::Error::new(ErrorKind::WouldBlock, "simulated wouldblock"))
                }
                Some(ReadStep::TimedOut) => {
                    Err(io::Error::new(ErrorKind::TimedOut, "simulated timeout"))
                }
                Some(ReadStep::Interrupted) => {
                    Err(io::Error::new(ErrorKind::Interrupted, "simulated eintr"))
                }
                Some(ReadStep::Bytes(max_n)) => {
                    let avail = self.data.len().saturating_sub(self.pos);
                    let take = avail.min(max_n).min(buf.len());
                    buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
                    self.pos += take;
                    Ok(take)
                }
                None => {
                    let avail = self.data.len().saturating_sub(self.pos);
                    let take = avail.min(buf.len());
                    buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
                    self.pos += take;
                    Ok(take)
                }
            }
        }
    }

    #[test]
    fn incremental_frame_reader_survives_split_bytes_wouldblock_and_timedout() {
        let msg1 = IpcEnvelope {
            seq: 11,
            sent_at_ms: 1_700_000_000_111,
            body: SupervisorToWorker::AssignJob {
                job_generation: 9,
                job_id: "job-split".into(),
                header_76b: [0x5a; 76],
                target_be: [0x0f; 32],
                clean_jobs: true,
                cert_version: 3,
                nonce_start: 42,
                nonce_stride: 4,
            },
        };
        let msg2 = IpcEnvelope {
            seq: 12,
            sent_at_ms: 1_700_000_000_222,
            body: SupervisorToWorker::CancelJob {
                superseded_generation: 9,
            },
        };

        let mut wire = Vec::new();
        write_frame(&mut wire, &msg1, msg1.body.wire_flags()).unwrap();
        write_frame(&mut wire, &msg2, msg2.body.wire_flags()).unwrap();

        // Interleave 1-byte / partial-header / partial-payload reads with WouldBlock, TimedOut, and EINTR.
        let mut steps = std::collections::VecDeque::new();
        for i in 0..wire.len() {
            steps.push_back(ReadStep::Bytes(1));
            match i % 3 {
                0 => steps.push_back(ReadStep::WouldBlock),
                1 => steps.push_back(ReadStep::TimedOut),
                _ => steps.push_back(ReadStep::Interrupted),
            }
        }

        let mut scripted = ScriptedReader {
            data: wire,
            pos: 0,
            steps,
        };
        let mut reader = IncrementalFrameReader::new();
        assert!(!reader.has_partial_frame());

        let mut decoded = Vec::new();
        let mut polls = 0usize;
        while decoded.len() < 2 {
            polls += 1;
            assert!(polls < 10_000, "reader failed to make progress");
            if let Some(frame) = reader
                .try_read_frame::<_, SupervisorToWorker>(&mut scripted)
                .unwrap()
            {
                decoded.push(frame);
            } else {
                // While paused mid-frame on WouldBlock/TimedOut, partial bytes must be buffered.
                if scripted.pos > 0 && decoded.is_empty() {
                    assert!(reader.has_partial_frame());
                }
            }
        }

        assert!(!reader.has_partial_frame());
        assert_eq!(decoded[0].1, msg1);
        assert!(!decoded[0].0.is_urgent());
        assert_eq!(decoded[1].1, msg2);
        assert!(decoded[1].0.is_urgent());

        // Subsequent read at EOF (after draining any trailing simulated pause step) returns UnexpectedEof.
        scripted.steps.clear();
        let eof_err = reader
            .try_read_frame::<_, SupervisorToWorker>(&mut scripted)
            .unwrap_err();
        assert!(matches!(
            eof_err,
            IpcError::Io(ref e) if e.kind() == ErrorKind::UnexpectedEof
        ));
    }
}
