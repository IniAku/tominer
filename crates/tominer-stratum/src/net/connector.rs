//! Single outbound socket choke point combining SOCKS5, IP-literal DoH / OS DNS, and `rustls`.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use rustls_pki_types::CertificateDer;
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_rustls::client::TlsStream;
use tominer_core::config::{DnsOverHttpsMode, ProxyConfig, ProxyDnsMode};
use tominer_core::protocol::PoolUri;
use tracing::{debug, warn};

use super::doh::{DohClient, DohConfig, DohEndpoint};
use super::socks5::{connect_socks5, Socks5Target};
use super::tls::{build_tls_connector, server_name_for_host, TlsOptions};
use super::{NetError, NetStream};

/// Default TCP/TLS connect timeout.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Default per-endpoint DoH query timeout.
pub const DEFAULT_DOH_TIMEOUT: Duration = Duration::from_secs(3);

/// Configuration for [`Connector`].
#[derive(Debug, Clone)]
pub struct ConnectorConfig {
    pub proxy: Option<ProxyConfig>,
    pub doh_mode: DnsOverHttpsMode,
    pub doh_urls: Vec<String>,
    pub connect_timeout: Duration,
    pub doh_timeout: Duration,
    /// Optional additional root certificates (e.g., loopback IP-SAN certs in offline tests).
    pub extra_root_certs: Vec<CertificateDer<'static>>,
}

impl Default for ConnectorConfig {
    fn default() -> Self {
        Self {
            proxy: None,
            doh_mode: DnsOverHttpsMode::Off,
            doh_urls: Vec::new(),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            doh_timeout: DEFAULT_DOH_TIMEOUT,
            extra_root_certs: Vec::new(),
        }
    }
}

/// Single outbound socket choke point for all pool Stratum and DoH connections.
#[derive(Debug, Clone)]
pub struct Connector {
    config: ConnectorConfig,
    doh: DohClient,
}

impl Connector {
    /// Creates a new [`Connector`], validating configured DoH endpoint URLs upfront.
    pub fn new(config: ConnectorConfig) -> Result<Self, NetError> {
        let doh_cfg = DohConfig::from_urls(config.doh_mode, &config.doh_urls, config.doh_timeout)?;
        Ok(Self {
            config,
            doh: DohClient::new(doh_cfg),
        })
    }

    /// Returns `true` if SOCKS5 proxy is configured with `--proxy-dns remote`.
    pub fn uses_remote_proxy_dns(&self) -> bool {
        self.config
            .proxy
            .as_ref()
            .is_some_and(|p| p.dns_mode == ProxyDnsMode::Remote)
    }

    /// Resolves `host` via the configured DoH / OS DNS policy.
    pub async fn resolve_host(&self, host: &str) -> Result<Vec<IpAddr>, NetError> {
        self.doh.resolve(host, self).await
    }

    /// Connects to a Pearl Stratum pool URI through SOCKS5 (if configured), DoH/DNS, and `rustls`.
    pub async fn connect_pool(&self, uri: &PoolUri) -> Result<NetStream, NetError> {
        let tcp = self.connect_tcp(&uri.host, uri.port).await?;
        let _ = tcp.set_nodelay(true);

        if !uri.scheme.uses_tls() {
            return Ok(NetStream::Tcp(tcp));
        }

        let verify = uri.scheme.verify_tls();
        if !verify {
            warn!(
                host = %uri.host,
                port = uri.port,
                "TLS certificate verification disabled for {}",
                uri.host
            );
        }

        let tls_connector = build_tls_connector(&TlsOptions {
            verify,
            extra_root_certs: self.config.extra_root_certs.clone(),
        })?;
        let server_name = server_name_for_host(&uri.host)?;

        let tls_stream = timeout(
            self.config.connect_timeout,
            tls_connector.connect(server_name, tcp),
        )
        .await
        .map_err(|_| {
            NetError::Timeout(format!(
                "TLS handshake with {}:{} timed out",
                uri.host, uri.port
            ))
        })?
        .map_err(|e| NetError::TlsError(format!("TLS handshake failed for {}: {e}", uri.host)))?;

        Ok(NetStream::Tls(Box::new(tls_stream)))
    }

    /// Connects a verified TLS socket to a DoH endpoint, tunneling through SOCKS5 when `--proxy`
    /// is configured so zero direct IP leaks occur.
    pub(crate) async fn connect_doh_tls(
        &self,
        endpoint: &DohEndpoint,
    ) -> Result<TlsStream<TcpStream>, NetError> {
        let tcp = if let Some(proxy) = &self.config.proxy {
            let target = Socks5Target::from_host_port_remote(&endpoint.host, endpoint.port);
            connect_socks5(proxy, &target, self.config.connect_timeout).await?
        } else if let Ok(ip) = endpoint.host.parse::<IpAddr>() {
            timeout(
                self.config.connect_timeout,
                TcpStream::connect(SocketAddr::new(ip, endpoint.port)),
            )
            .await
            .map_err(|_| {
                NetError::Timeout(format!(
                    "DoH TCP connect to {}:{} timed out",
                    endpoint.host, endpoint.port
                ))
            })??
        } else {
            // Only reached when custom hostname DoH URL is used outside strict mode.
            timeout(
                self.config.connect_timeout,
                TcpStream::connect((endpoint.host.as_str(), endpoint.port)),
            )
            .await
            .map_err(|_| {
                NetError::Timeout(format!(
                    "DoH TCP connect to {}:{} timed out",
                    endpoint.host, endpoint.port
                ))
            })??
        };

        let _ = tcp.set_nodelay(true);

        let tls_connector = build_tls_connector(&TlsOptions {
            verify: true,
            extra_root_certs: self.config.extra_root_certs.clone(),
        })?;
        let server_name = server_name_for_host(&endpoint.host)?;

        timeout(
            self.config.connect_timeout,
            tls_connector.connect(server_name, tcp),
        )
        .await
        .map_err(|_| {
            NetError::Timeout(format!(
                "DoH TLS handshake with {}:{} timed out",
                endpoint.host, endpoint.port
            ))
        })?
        .map_err(|e| NetError::TlsError(format!("DoH TLS handshake failed: {e}")))
    }

    async fn connect_tcp(&self, host: &str, port: u16) -> Result<TcpStream, NetError> {
        if let Some(proxy) = &self.config.proxy {
            return match proxy.dns_mode {
                ProxyDnsMode::Remote => {
                    let target = Socks5Target::from_host_port_remote(host, port);
                    debug!(
                        proxy = %proxy.redacted_display(),
                        host,
                        port,
                        "connecting via SOCKS5 (remote DNS)"
                    );
                    connect_socks5(proxy, &target, self.config.connect_timeout).await
                }
                ProxyDnsMode::Local => {
                    let ips = self.doh.resolve(host, self).await?;
                    let mut last_err = None;
                    for ip in ips {
                        let target = Socks5Target::Ip(SocketAddr::new(ip, port));
                        debug!(
                            proxy = %proxy.redacted_display(),
                            %ip,
                            port,
                            "connecting via SOCKS5 (local DNS)"
                        );
                        match connect_socks5(proxy, &target, self.config.connect_timeout).await {
                            Ok(s) => return Ok(s),
                            Err(e) => last_err = Some(e),
                        }
                    }
                    Err(last_err.unwrap_or_else(|| NetError::DnsNoAddresses {
                        host: host.to_string(),
                    }))
                }
            };
        }

        // Direct connection (no proxy): resolve via DoH/OS DNS (or bypass for IP literals).
        let ips = self.doh.resolve(host, self).await?;
        let mut last_err = None;
        for ip in ips {
            let addr = SocketAddr::new(ip, port);
            match timeout(self.config.connect_timeout, TcpStream::connect(addr)).await {
                Ok(Ok(s)) => return Ok(s),
                Ok(Err(e)) => last_err = Some(NetError::Io(e)),
                Err(_) => {
                    last_err = Some(NetError::Timeout(format!(
                        "TCP connect to {addr} timed out"
                    )));
                }
            }
        }

        Err(last_err.unwrap_or_else(|| NetError::DnsNoAddresses {
            host: host.to_string(),
        }))
    }
}
