//! Transport layer: single outbound socket choke point combining
//! pure-Rust `rustls` TLS, bootstrap-free IP-literal DoH, and all-traffic SOCKS5.

pub mod connector;
pub mod doh;
pub mod socks5;
pub mod tls;

use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

use thiserror::Error;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;

pub use connector::{Connector, ConnectorConfig};
pub use doh::{DohClient, DohConfig, DohEndpoint};
pub use socks5::{connect_socks5, Socks5Target};
pub use tls::{build_tls_connector, server_name_for_host, TlsOptions};

/// Errors produced by the `tominer-stratum` transport layer.
#[derive(Debug, Error)]
pub enum NetError {
    #[error("SOCKS5 proxy error: {0}")]
    ProxyError(String),

    #[error("DoH resolution failed: {0}")]
    DohError(String),

    #[error("DoH strict mode refused single-label or local-only hostname '{host}' (no system-resolver fallback)")]
    DnsRefusedLocalName { host: String },

    #[error("DNS resolution returned no addresses for '{host}'")]
    DnsNoAddresses { host: String },

    #[error("invalid DoH URL '{url}': {reason}")]
    InvalidDohUrl { url: String, reason: String },

    #[error("TLS error: {0}")]
    TlsError(String),

    #[error("transport timeout: {0}")]
    Timeout(String),

    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Unified async stream for plain TCP (`stratum+tcp://`) and `rustls` TLS
/// (`stratum+ssl://`, `stratum+tls://`, `stratum+ssl-insecure://`).
pub enum NetStream {
    Tcp(TcpStream),
    Tls(Box<TlsStream<TcpStream>>),
}

impl NetStream {
    /// Sets `TCP_NODELAY` on the underlying socket to minimize Stratum submit latency.
    pub fn set_nodelay(&self, nodelay: bool) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.set_nodelay(nodelay),
            Self::Tls(s) => s.get_ref().0.set_nodelay(nodelay),
        }
    }
}

impl AsyncRead for NetStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tcp(s) => Pin::new(s).poll_read(cx, buf),
            Self::Tls(s) => Pin::new(s).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for NetStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Tcp(s) => Pin::new(s).poll_write(cx, buf),
            Self::Tls(s) => Pin::new(s).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tcp(s) => Pin::new(s).poll_flush(cx),
            Self::Tls(s) => Pin::new(s).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Tcp(s) => Pin::new(s).poll_shutdown(cx),
            Self::Tls(s) => Pin::new(s).poll_shutdown(cx),
        }
    }
}
