//! Pure in-process async RFC 1928 (SOCKS5 `CONNECT`) and RFC 1929 (`0x02` user/pass auth) client.
//!
//! Strictly fail-closed: any connection refusal, auth error, or non-zero SOCKS5 reply code
//! (e.g., `0x02` connection not allowed by ruleset) returns [`NetError::ProxyError`] immediately
//! with zero direct fallback.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::timeout;
use tominer_core::config::ProxyConfig;

use super::NetError;

const SOCKS5_VERSION: u8 = 0x05;
const AUTH_NONE: u8 = 0x00;
const AUTH_USERPASS: u8 = 0x02;
const AUTH_NO_ACCEPTABLE: u8 = 0xFF;
const USERPASS_VERSION: u8 = 0x01;

const CMD_CONNECT: u8 = 0x01;
const ATYP_IPV4: u8 = 0x01;
const ATYP_DOMAIN: u8 = 0x03;
const ATYP_IPV6: u8 = 0x04;

/// Target endpoint for a SOCKS5 `CONNECT` request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Socks5Target {
    /// Remote DNS resolution (`ATYP = 0x03`, `DOMAINNAME`).
    Domain(String, u16),
    /// Pre-resolved IPv4 (`ATYP = 0x01`) or IPv6 (`ATYP = 0x04`) target.
    Ip(SocketAddr),
}

impl Socks5Target {
    pub fn from_host_port_remote(host: &str, port: u16) -> Self {
        if let Ok(ip) = host.parse::<IpAddr>() {
            Self::Ip(SocketAddr::new(ip, port))
        } else {
            Self::Domain(host.to_string(), port)
        }
    }
}

/// Establishes a TCP tunnel to `target` through the configured SOCKS5 proxy.
///
/// Never falls back to a direct connection on error.
pub async fn connect_socks5(
    proxy: &ProxyConfig,
    target: &Socks5Target,
    connect_timeout: Duration,
) -> Result<TcpStream, NetError> {
    timeout(connect_timeout, connect_socks5_inner(proxy, target))
        .await
        .map_err(|_| {
            NetError::ProxyError(format!(
                "SOCKS5 connect to {} timed out after {}ms",
                proxy.redacted_display(),
                connect_timeout.as_millis()
            ))
        })?
}

async fn connect_socks5_inner(
    proxy: &ProxyConfig,
    target: &Socks5Target,
) -> Result<TcpStream, NetError> {
    let mut stream = if let Ok(ip) = proxy.host.parse::<IpAddr>() {
        TcpStream::connect(SocketAddr::new(ip, proxy.port))
            .await
            .map_err(|e| {
                NetError::ProxyError(format!(
                    "failed to connect to proxy {}: {e}",
                    proxy.redacted_display()
                ))
            })?
    } else {
        TcpStream::connect((proxy.host.as_str(), proxy.port))
            .await
            .map_err(|e| {
                NetError::ProxyError(format!(
                    "failed to connect to proxy {}: {e}",
                    proxy.redacted_display()
                ))
            })?
    };

    let _ = stream.set_nodelay(true);

    let has_creds = proxy.username.is_some() || proxy.password.is_some();

    // 1. Greeting & method selection (RFC 1928 §3).
    if has_creds {
        stream
            .write_all(&[SOCKS5_VERSION, 2, AUTH_USERPASS, AUTH_NONE])
            .await
            .map_err(|e| NetError::ProxyError(format!("SOCKS5 greeting write failed: {e}")))?;
    } else {
        stream
            .write_all(&[SOCKS5_VERSION, 1, AUTH_NONE])
            .await
            .map_err(|e| NetError::ProxyError(format!("SOCKS5 greeting write failed: {e}")))?;
    }
    stream
        .flush()
        .await
        .map_err(|e| NetError::ProxyError(format!("SOCKS5 greeting flush failed: {e}")))?;

    let mut method_resp = [0u8; 2];
    stream
        .read_exact(&mut method_resp)
        .await
        .map_err(|e| NetError::ProxyError(format!("SOCKS5 method response read failed: {e}")))?;

    if method_resp[0] != SOCKS5_VERSION {
        return Err(NetError::ProxyError(format!(
            "unexpected SOCKS version 0x{:02x}",
            method_resp[0]
        )));
    }

    match method_resp[1] {
        AUTH_NONE => {}
        AUTH_USERPASS => {
            if !has_creds {
                return Err(NetError::ProxyError(
                    "SOCKS5 proxy requested username/password auth but no credentials configured"
                        .to_string(),
                ));
            }
            let user = proxy.username.as_deref().unwrap_or("");
            let pass = proxy.password.as_deref().unwrap_or("");
            if user.len() > 255 || pass.len() > 255 {
                return Err(NetError::ProxyError(
                    "SOCKS5 username/password exceeds 255-byte RFC 1929 limit".to_string(),
                ));
            }

            let mut auth_buf = Vec::with_capacity(3 + user.len() + pass.len());
            auth_buf.push(USERPASS_VERSION);
            auth_buf.push(user.len() as u8);
            auth_buf.extend_from_slice(user.as_bytes());
            auth_buf.push(pass.len() as u8);
            auth_buf.extend_from_slice(pass.as_bytes());

            stream
                .write_all(&auth_buf)
                .await
                .map_err(|e| NetError::ProxyError(format!("SOCKS5 auth write failed: {e}")))?;
            stream
                .flush()
                .await
                .map_err(|e| NetError::ProxyError(format!("SOCKS5 auth flush failed: {e}")))?;

            let mut auth_resp = [0u8; 2];
            stream
                .read_exact(&mut auth_resp)
                .await
                .map_err(|e| NetError::ProxyError(format!("SOCKS5 auth response read failed: {e}")))?;
            if auth_resp[0] != USERPASS_VERSION || auth_resp[1] != 0x00 {
                return Err(NetError::ProxyError(format!(
                    "SOCKS5 username/password authentication rejected (ver=0x{:02x}, status=0x{:02x})",
                    auth_resp[0], auth_resp[1]
                )));
            }
        }
        AUTH_NO_ACCEPTABLE => {
            return Err(NetError::ProxyError(
                "SOCKS5 proxy reported no acceptable authentication method (0xFF)".to_string(),
            ));
        }
        other => {
            return Err(NetError::ProxyError(format!(
                "SOCKS5 proxy selected unsupported auth method 0x{other:02x}"
            )));
        }
    }

    // 2. CONNECT request (RFC 1928 §4).
    let mut req = Vec::with_capacity(64);
    req.extend_from_slice(&[SOCKS5_VERSION, CMD_CONNECT, 0x00]);
    match target {
        Socks5Target::Domain(host, port) => {
            let bytes = host.as_bytes();
            if bytes.is_empty() || bytes.len() > 255 {
                return Err(NetError::ProxyError(format!(
                    "invalid SOCKS5 target domain length {}",
                    bytes.len()
                )));
            }
            req.push(ATYP_DOMAIN);
            req.push(bytes.len() as u8);
            req.extend_from_slice(bytes);
            req.extend_from_slice(&port.to_be_bytes());
        }
        Socks5Target::Ip(SocketAddr::V4(v4)) => {
            req.push(ATYP_IPV4);
            req.extend_from_slice(&v4.ip().octets());
            req.extend_from_slice(&v4.port().to_be_bytes());
        }
        Socks5Target::Ip(SocketAddr::V6(v6)) => {
            req.push(ATYP_IPV6);
            req.extend_from_slice(&v6.ip().octets());
            req.extend_from_slice(&v6.port().to_be_bytes());
        }
    }

    stream
        .write_all(&req)
        .await
        .map_err(|e| NetError::ProxyError(format!("SOCKS5 CONNECT write failed: {e}")))?;
    stream
        .flush()
        .await
        .map_err(|e| NetError::ProxyError(format!("SOCKS5 CONNECT flush failed: {e}")))?;

    // 3. CONNECT reply (RFC 1928 §6).
    let mut reply_hdr = [0u8; 4];
    stream
        .read_exact(&mut reply_hdr)
        .await
        .map_err(|e| NetError::ProxyError(format!("SOCKS5 CONNECT reply read failed: {e}")))?;

    if reply_hdr[0] != SOCKS5_VERSION {
        return Err(NetError::ProxyError(format!(
            "unexpected SOCKS5 reply version 0x{:02x}",
            reply_hdr[0]
        )));
    }
    if reply_hdr[1] != 0x00 {
        return Err(NetError::ProxyError(format!(
            "SOCKS5 CONNECT rejected with code 0x{:02x} ({})",
            reply_hdr[1],
            reply_code_description(reply_hdr[1])
        )));
    }

    // Drain BND.ADDR + BND.PORT.
    match reply_hdr[3] {
        ATYP_IPV4 => {
            let mut bnd = [0u8; 4 + 2];
            stream.read_exact(&mut bnd).await.map_err(|e| {
                NetError::ProxyError(format!("SOCKS5 IPv4 bind address read failed: {e}"))
            })?;
        }
        ATYP_IPV6 => {
            let mut bnd = [0u8; 16 + 2];
            stream.read_exact(&mut bnd).await.map_err(|e| {
                NetError::ProxyError(format!("SOCKS5 IPv6 bind address read failed: {e}"))
            })?;
        }
        ATYP_DOMAIN => {
            let mut len_buf = [0u8; 1];
            stream.read_exact(&mut len_buf).await.map_err(|e| {
                NetError::ProxyError(format!("SOCKS5 domain bind length read failed: {e}"))
            })?;
            let mut bnd = vec![0u8; usize::from(len_buf[0]) + 2];
            stream.read_exact(&mut bnd).await.map_err(|e| {
                NetError::ProxyError(format!("SOCKS5 domain bind address read failed: {e}"))
            })?;
        }
        other => {
            return Err(NetError::ProxyError(format!(
                "SOCKS5 reply returned unknown ATYP 0x{other:02x}"
            )));
        }
    }

    Ok(stream)
}

fn reply_code_description(code: u8) -> &'static str {
    match code {
        0x01 => "general SOCKS server failure",
        0x02 => "connection not allowed by ruleset",
        0x03 => "network unreachable",
        0x04 => "host unreachable",
        0x05 => "connection refused",
        0x06 => "TTL expired",
        0x07 => "command not supported",
        0x08 => "address type not supported",
        _ => "unassigned error",
    }
}
