//! Core domain types, configuration resolution, IPC framing, hooks, and logging for `tominer`.

pub mod config;
pub mod exit_codes;
pub mod hooks;
pub mod ipc;
pub mod logging;
pub mod pause_mask;
pub mod protocol;
pub mod schedule;
pub mod share_lifecycle;
pub mod types;
