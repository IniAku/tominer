//! Clean-room Pearl Stratum `v2` & legacy V1 client, pure-Rust `rustls` TLS,
//! bootstrap-free IP-literal DoH, and all-traffic RFC 1928/1929 SOCKS5.

pub mod codec;
pub mod failover;
pub mod net;
pub mod session;
pub mod share_writer;

pub use codec::{
    decode_plain_proof, encode_plain_proof, BoundedLineReader, CodecError, DEFAULT_AGENT,
    MAX_CONSECUTIVE_JSON_ERRORS, MAX_INBOUND_LINE_BYTES, MAX_SUBMIT_BYTES,
};
pub use failover::{
    compute_jittered_backoff, PoolManager, PoolManagerConfig, PoolManagerError, PoolManagerHandle,
    PoolSwitchCommand,
};
pub use net::{Connector, ConnectorConfig, DohClient, DohConfig, DohEndpoint, NetError, NetStream};
pub use session::{
    authorize_stream, leading_zero_bits, run_authorized_session, run_session, AuthorizedStream,
    ChallengeDispatchMsg, ChallengeSolver, ChannelChallengeSolver, CpuBlake3ChallengeSolver,
    SessionConfig, SessionContext, SessionExitReason, SessionOutcome,
};
pub use share_writer::{
    spawn_share_writer, spawn_share_writer_with_outcomes, ShareOutcome, ShareOutcomeEvent,
    ShareWriterConfig, ShareWriterExit, ShareWriterHandle, StratumDialect, SubmitAck,
    DEFAULT_MAX_REJECTS,
};
