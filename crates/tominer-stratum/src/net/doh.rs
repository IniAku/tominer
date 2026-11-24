//! Bootstrap-free IP-literal DNS-over-HTTPS (RFC 8484 `application/dns-message` + Google DNS-JSON)
//! routed through [`super::Connector`] so DoH also traverses SOCKS5 when configured.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::time::Duration;

use bytes::Bytes;
use http::{Method, Request, StatusCode};
use http_body_util::{BodyExt, Full, Limited};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use tokio::time::timeout;
use tominer_core::config::{DnsOverHttpsMode, DEFAULT_DOH_URLS};
use tominer_core::protocol::is_single_label_or_local_host;
use tracing::{debug, warn};

use super::connector::Connector;
use super::NetError;

const DNS_TYPE_A: u16 = 1;
const DNS_TYPE_AAAA: u16 = 28;
const DNS_CLASS_IN: u16 = 1;

/// Maximum DoH HTTP response body size (`64 KiB`) to bound memory on malicious responses.
const MAX_DOH_RESPONSE_BYTES: usize = 64 * 1024;

/// Parsed HTTPS DoH resolver endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DohEndpoint {
    pub raw_url: String,
    pub host: String,
    pub port: u16,
    pub path: String,
    pub is_ip_literal: bool,
    pub prefer_json: bool,
}

impl DohEndpoint {
    /// Parses an `https://` DoH URL (IPv4, bracketed IPv6, or hostname).
    pub fn parse(url: &str) -> Result<Self, NetError> {
        let trimmed = url.trim();
        let Some(rest) = trimmed.strip_prefix("https://") else {
            return Err(NetError::InvalidDohUrl {
                url: url.to_string(),
                reason: "DoH URL must use https:// scheme".to_string(),
            });
        };

        let (authority, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/dns-query"),
        };

        if authority.is_empty() {
            return Err(NetError::InvalidDohUrl {
                url: url.to_string(),
                reason: "empty DoH host".to_string(),
            });
        }

        let (host, port) = if let Some(after_open) = authority.strip_prefix('[') {
            let Some((v6, after_close)) = after_open.split_once(']') else {
                return Err(NetError::InvalidDohUrl {
                    url: url.to_string(),
                    reason: "unclosed IPv6 bracket".to_string(),
                });
            };
            if v6.parse::<Ipv6Addr>().is_err() {
                return Err(NetError::InvalidDohUrl {
                    url: url.to_string(),
                    reason: "invalid IPv6 literal".to_string(),
                });
            }
            let port = if after_close.is_empty() {
                443
            } else if let Some(p_str) = after_close.strip_prefix(':') {
                p_str.parse::<u16>().map_err(|_| NetError::InvalidDohUrl {
                    url: url.to_string(),
                    reason: "invalid DoH port".to_string(),
                })?
            } else {
                return Err(NetError::InvalidDohUrl {
                    url: url.to_string(),
                    reason: "unexpected characters after IPv6 bracket".to_string(),
                });
            };
            (v6.to_ascii_lowercase(), port)
        } else if let Some((h, p_str)) = authority.rsplit_once(':') {
            let port = p_str.parse::<u16>().map_err(|_| NetError::InvalidDohUrl {
                url: url.to_string(),
                reason: "invalid DoH port".to_string(),
            })?;
            (h.to_ascii_lowercase(), port)
        } else {
            (authority.to_ascii_lowercase(), 443)
        };

        if host.is_empty() || port == 0 {
            return Err(NetError::InvalidDohUrl {
                url: url.to_string(),
                reason: "invalid DoH host or port".to_string(),
            });
        }

        let is_ip_literal = host.parse::<IpAddr>().is_ok();
        let path_only = path.split('?').next().unwrap_or(path);
        let prefer_json = path_only.ends_with("/resolve");

        Ok(Self {
            raw_url: trimmed.to_string(),
            host,
            port,
            path: path.to_string(),
            is_ip_literal,
            prefer_json,
        })
    }

    /// Formats the HTTP `Host` header value.
    pub fn host_header(&self) -> String {
        let host_part = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        if self.port == 443 {
            host_part
        } else {
            format!("{host_part}:{}", self.port)
        }
    }
}

/// Configuration for [`DohClient`].
#[derive(Debug, Clone)]
pub struct DohConfig {
    pub mode: DnsOverHttpsMode,
    pub endpoints: Vec<DohEndpoint>,
    pub timeout: Duration,
}

impl DohConfig {
    /// Builds a [`DohConfig`] from mode, optional custom URLs, and per-endpoint timeout.
    ///
    /// When `custom_urls` is empty, populates the 4 built-in bootstrap-free IP-literal endpoints.
    pub fn from_urls(
        mode: DnsOverHttpsMode,
        custom_urls: &[String],
        timeout: Duration,
    ) -> Result<Self, NetError> {
        let raw_list: Vec<&str> = if custom_urls.is_empty() {
            DEFAULT_DOH_URLS.to_vec()
        } else {
            custom_urls.iter().map(String::as_str).collect()
        };

        let mut endpoints = Vec::with_capacity(raw_list.len());
        for u in raw_list {
            endpoints.push(DohEndpoint::parse(u)?);
        }

        Ok(Self {
            mode,
            endpoints,
            timeout,
        })
    }
}

/// Async DNS-over-HTTPS client.
#[derive(Debug, Clone)]
pub struct DohClient {
    config: DohConfig,
}

impl DohClient {
    pub fn new(config: DohConfig) -> Self {
        Self { config }
    }

    pub fn mode(&self) -> DnsOverHttpsMode {
        self.config.mode
    }

    pub fn endpoints(&self) -> &[DohEndpoint] {
        &self.config.endpoints
    }

    /// Resolves `host` according to `DnsOverHttpsMode`:
    /// - Numeric IP literals bypass DNS immediately.
    /// - `Strict` refuses single-label/local names and never falls back to OS DNS.
    /// - `On` tries DoH endpoints in order, falling back to OS DNS with `WARN` if all fail.
    /// - `Off` uses OS DNS directly.
    pub async fn resolve(&self, host: &str, connector: &Connector) -> Result<Vec<IpAddr>, NetError> {
        if let Ok(ip) = host.parse::<IpAddr>() {
            return Ok(vec![ip]);
        }

        if self.config.mode == DnsOverHttpsMode::Off {
            return resolve_os_dns(host).await;
        }

        if self.config.mode == DnsOverHttpsMode::Strict && is_single_label_or_local_host(host) {
            return Err(NetError::DnsRefusedLocalName {
                host: host.to_string(),
            });
        }

        let mut last_err: Option<String> = None;
        for endpoint in &self.config.endpoints {
            if self.config.mode == DnsOverHttpsMode::Strict
                && !endpoint.is_ip_literal
                && !connector.uses_remote_proxy_dns()
            {
                return Err(NetError::DohError(format!(
                    "strict DoH refuses non-IP DoH endpoint '{}' without remote SOCKS5 DNS",
                    endpoint.raw_url
                )));
            }

            match timeout(
                self.config.timeout,
                self.query_endpoint(endpoint, host, connector),
            )
            .await
            {
                Ok(Ok(ips)) if !ips.is_empty() => {
                    debug!(host, endpoint = %endpoint.raw_url, count = ips.len(), "DoH resolved host");
                    return Ok(ips);
                }
                Ok(Ok(_)) => {
                    last_err = Some(format!("{} returned empty answer set", endpoint.raw_url));
                }
                Ok(Err(e)) => {
                    debug!(host, endpoint = %endpoint.raw_url, error = %e, "DoH endpoint query failed");
                    last_err = Some(format!("{}: {e}", endpoint.raw_url));
                }
                Err(_) => {
                    debug!(host, endpoint = %endpoint.raw_url, "DoH endpoint timed out");
                    last_err = Some(format!(
                        "{} timed out after {}ms",
                        endpoint.raw_url,
                        self.config.timeout.as_millis()
                    ));
                }
            }
        }

        let detail = last_err.unwrap_or_else(|| "no DoH endpoints configured".to_string());
        match self.config.mode {
            DnsOverHttpsMode::Strict => Err(NetError::DohError(format!(
                "strict: no system-resolver fallback; all DoH endpoints failed for '{host}': {detail}"
            ))),
            DnsOverHttpsMode::On => {
                warn!(
                    host,
                    error = %detail,
                    "all DoH endpoints failed; falling back to system OS resolver"
                );
                resolve_os_dns(host).await
            }
            DnsOverHttpsMode::Off => unreachable!(),
        }
    }

    async fn query_endpoint(
        &self,
        endpoint: &DohEndpoint,
        host: &str,
        connector: &Connector,
    ) -> Result<Vec<IpAddr>, NetError> {
        if endpoint.prefer_json {
            return self.query_dns_json(endpoint, host, connector).await;
        }

        match self.query_rfc8484(endpoint, host, connector).await {
            Ok(ips) => Ok(ips),
            Err(Rfc8484Failure::UnsupportedMediaType) => {
                debug!(endpoint = %endpoint.raw_url, "DoH endpoint returned 415; falling back to DNS-JSON");
                self.query_dns_json(endpoint, host, connector).await
            }
            Err(Rfc8484Failure::Other(e)) => Err(e),
        }
    }

    async fn query_rfc8484(
        &self,
        endpoint: &DohEndpoint,
        host: &str,
        connector: &Connector,
    ) -> Result<Vec<IpAddr>, Rfc8484Failure> {
        let mut results = Vec::new();
        for qtype in [DNS_TYPE_A, DNS_TYPE_AAAA] {
            let wire_query = encode_dns_query(host, qtype).map_err(Rfc8484Failure::Other)?;
            let (status, body) = send_http1_request(
                endpoint,
                connector,
                Method::POST,
                &endpoint.path,
                Some(("application/dns-message", wire_query)),
                "application/dns-message",
            )
            .await
            .map_err(Rfc8484Failure::Other)?;

            if status == StatusCode::UNSUPPORTED_MEDIA_TYPE {
                return Err(Rfc8484Failure::UnsupportedMediaType);
            }
            if !status.is_success() {
                return Err(Rfc8484Failure::Other(NetError::DohError(format!(
                    "HTTP {status} from {}",
                    endpoint.raw_url
                ))));
            }

            let ips = decode_dns_response(&body).map_err(Rfc8484Failure::Other)?;
            results.extend(ips);
            if !results.is_empty() {
                break;
            }
        }
        Ok(results)
    }

    async fn query_dns_json(
        &self,
        endpoint: &DohEndpoint,
        host: &str,
        connector: &Connector,
    ) -> Result<Vec<IpAddr>, NetError> {
        let mut results = Vec::new();
        for qtype in ["A", "AAAA"] {
            let sep = if endpoint.path.contains('?') { '&' } else { '?' };
            let uri = format!("{}{sep}name={host}&type={qtype}", endpoint.path);
            let (status, body) = send_http1_request(
                endpoint,
                connector,
                Method::GET,
                &uri,
                None,
                "application/dns-json",
            )
            .await?;

            if !status.is_success() {
                return Err(NetError::DohError(format!(
                    "DNS-JSON HTTP {status} from {}",
                    endpoint.raw_url
                )));
            }

            let parsed: DnsJsonResponse = serde_json::from_slice(&body).map_err(|e| {
                NetError::DohError(format!("invalid DNS-JSON from {}: {e}", endpoint.raw_url))
            })?;
            if parsed.status != 0 {
                continue;
            }
            if let Some(answers) = parsed.answer {
                for ans in answers {
                    if matches!(ans.rr_type, DNS_TYPE_A | DNS_TYPE_AAAA) {
                        if let Ok(ip) = ans.data.trim().parse::<IpAddr>() {
                            results.push(ip);
                        }
                    }
                }
            }
            if !results.is_empty() {
                break;
            }
        }
        Ok(results)
    }
}

enum Rfc8484Failure {
    UnsupportedMediaType,
    Other(NetError),
}

#[derive(Debug, Deserialize)]
struct DnsJsonResponse {
    #[serde(rename = "Status")]
    status: u16,
    #[serde(rename = "Answer")]
    answer: Option<Vec<DnsJsonAnswer>>,
}

#[derive(Debug, Deserialize)]
struct DnsJsonAnswer {
    #[serde(rename = "type")]
    rr_type: u16,
    data: String,
}

async fn send_http1_request(
    endpoint: &DohEndpoint,
    connector: &Connector,
    method: Method,
    path_and_query: &str,
    body_and_ct: Option<(&'static str, Vec<u8>)>,
    accept: &'static str,
) -> Result<(StatusCode, Bytes), NetError> {
    let tls_stream = connector.connect_doh_tls(endpoint).await?;
    let io = TokioIo::new(tls_stream);

    let (mut sender, conn) = http1::handshake(io)
        .await
        .map_err(|e| NetError::DohError(format!("HTTP/1.1 handshake failed: {e}")))?;

    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });

    let mut req_builder = Request::builder()
        .method(method)
        .uri(path_and_query)
        .header("host", endpoint.host_header())
        .header("accept", accept)
        .header("connection", "close");

    let body = if let Some((ct, bytes)) = body_and_ct {
        req_builder = req_builder
            .header("content-type", ct)
            .header("content-length", bytes.len());
        Full::new(Bytes::from(bytes))
    } else {
        Full::new(Bytes::new())
    };

    let req = req_builder
        .body(body)
        .map_err(|e| NetError::DohError(format!("failed to build DoH request: {e}")))?;

    let resp = sender
        .send_request(req)
        .await
        .map_err(|e| NetError::DohError(format!("DoH HTTP request failed: {e}")))?;

    let status = resp.status();
    let collected = Limited::new(resp.into_body(), MAX_DOH_RESPONSE_BYTES)
        .collect()
        .await
        .map_err(|e| {
            NetError::DohError(format!(
                "DoH response body read failed or exceeded {MAX_DOH_RESPONSE_BYTES} B limit: {e}"
            ))
        })?
        .to_bytes();

    conn_task.abort();
    Ok((status, collected))
}

async fn resolve_os_dns(host: &str) -> Result<Vec<IpAddr>, NetError> {
    let addrs = tokio::net::lookup_host((host, 0))
        .await
        .map_err(NetError::Io)?;
    let ips: Vec<IpAddr> = addrs.map(|sa| sa.ip()).collect();
    if ips.is_empty() {
        return Err(NetError::DnsNoAddresses {
            host: host.to_string(),
        });
    }
    Ok(ips)
}

/// Encodes a minimal RFC 1035 DNS query for `host` and `qtype` (`1` = A, `28` = AAAA).
pub fn encode_dns_query(host: &str, qtype: u16) -> Result<Vec<u8>, NetError> {
    let trimmed = host.trim().trim_end_matches('.');
    if trimmed.is_empty() || trimmed.len() > 253 {
        return Err(NetError::DohError(format!(
            "invalid DNS hostname '{host}'"
        )));
    }

    let mut buf = Vec::with_capacity(12 + trimmed.len() + 6);
    // Header: ID=0 (RFC 8484 §4.1 recommends 0 for cacheability), RD=1, QDCOUNT=1.
    buf.extend_from_slice(&[
        0x00, 0x00, // ID
        0x01, 0x00, // Flags: standard query, RD=1
        0x00, 0x01, // QDCOUNT = 1
        0x00, 0x00, // ANCOUNT = 0
        0x00, 0x00, // NSCOUNT = 0
        0x00, 0x00, // ARCOUNT = 0
    ]);

    for label in trimmed.split('.') {
        if label.is_empty() || label.len() > 63 {
            return Err(NetError::DohError(format!(
                "invalid DNS label '{label}' in '{host}'"
            )));
        }
        buf.push(label.len() as u8);
        buf.extend_from_slice(label.as_bytes());
    }
    buf.push(0x00); // root label
    buf.extend_from_slice(&qtype.to_be_bytes());
    buf.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());
    Ok(buf)
}

/// Decodes A (`1`) and AAAA (`28`) answer records from an RFC 1035 DNS wire response.
pub fn decode_dns_response(msg: &[u8]) -> Result<Vec<IpAddr>, NetError> {
    if msg.len() < 12 {
        return Err(NetError::DohError(format!(
            "truncated DNS response ({} bytes)",
            msg.len()
        )));
    }

    let flags = u16::from_be_bytes([msg[2], msg[3]]);
    let rcode = flags & 0x000f;
    if rcode != 0 {
        return Ok(Vec::new());
    }

    let qdcount = u16::from_be_bytes([msg[4], msg[5]]) as usize;
    let ancount = u16::from_be_bytes([msg[6], msg[7]]) as usize;

    let mut offset = 12usize;
    for _ in 0..qdcount {
        offset = skip_dns_name(msg, offset)?;
        if offset + 4 > msg.len() {
            return Err(NetError::DohError("truncated DNS question".to_string()));
        }
        offset += 4;
    }

    let mut ips = Vec::new();
    for _ in 0..ancount {
        offset = skip_dns_name(msg, offset)?;
        if offset + 10 > msg.len() {
            return Err(NetError::DohError("truncated DNS answer header".to_string()));
        }
        let rr_type = u16::from_be_bytes([msg[offset], msg[offset + 1]]);
        let rdlength = u16::from_be_bytes([msg[offset + 8], msg[offset + 9]]) as usize;
        offset += 10;

        if offset + rdlength > msg.len() {
            return Err(NetError::DohError("truncated DNS rdata".to_string()));
        }
        let rdata = &msg[offset..offset + rdlength];
        match (rr_type, rdlength) {
            (DNS_TYPE_A, 4) => {
                ips.push(IpAddr::V4(Ipv4Addr::new(
                    rdata[0], rdata[1], rdata[2], rdata[3],
                )));
            }
            (DNS_TYPE_AAAA, 16) => {
                let mut octets = [0u8; 16];
                octets.copy_from_slice(rdata);
                ips.push(IpAddr::V6(Ipv6Addr::from(octets)));
            }
            _ => {}
        }
        offset += rdlength;
    }

    Ok(ips)
}

fn skip_dns_name(msg: &[u8], mut offset: usize) -> Result<usize, NetError> {
    let mut steps = 0usize;
    loop {
        if offset >= msg.len() {
            return Err(NetError::DohError("DNS name out of bounds".to_string()));
        }
        steps += 1;
        if steps > 128 {
            return Err(NetError::DohError("DNS name pointer loop".to_string()));
        }
        let len = msg[offset];
        if len == 0 {
            return Ok(offset + 1);
        }
        if (len & 0xC0) == 0xC0 {
            if offset + 2 > msg.len() {
                return Err(NetError::DohError("truncated DNS compression pointer".to_string()));
            }
            return Ok(offset + 2);
        }
        if (len & 0xC0) != 0 {
            return Err(NetError::DohError("invalid DNS label header".to_string()));
        }
        offset += 1 + usize::from(len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doh_endpoint_parses_ipv4_ipv6_and_resolve() {
        let e1 = DohEndpoint::parse("https://1.1.1.1/dns-query").unwrap();
        assert_eq!(e1.host, "1.1.1.1");
        assert_eq!(e1.port, 443);
        assert_eq!(e1.path, "/dns-query");
        assert!(e1.is_ip_literal);
        assert!(!e1.prefer_json);

        let e2 = DohEndpoint::parse("https://8.8.8.8/resolve").unwrap();
        assert!(e2.prefer_json);
        assert!(e2.is_ip_literal);

        let e3 = DohEndpoint::parse("https://[::1]:18443/dns-query").unwrap();
        assert_eq!(e3.host, "::1");
        assert_eq!(e3.port, 18443);
        assert_eq!(e3.host_header(), "[::1]:18443");
        assert!(e3.is_ip_literal);

        assert!(DohEndpoint::parse("http://1.1.1.1/dns-query").is_err());
    }

    #[test]
    fn rfc1035_query_and_response_roundtrip() {
        let query = encode_dns_query("pool.example.test", DNS_TYPE_A).unwrap();
        assert_eq!(query[5], 1); // QDCOUNT=1

        // Build synthetic DNS response echoing question + 1 compressed A answer -> 127.0.0.1.
        let mut resp = query.clone();
        resp[2] = 0x81; // QR=1, RD=1
        resp[3] = 0x80; // RA=1, RCODE=0
        resp[7] = 0x01; // ANCOUNT=1
        resp.extend_from_slice(&[
            0xC0, 0x0C, // pointer to offset 12
            0x00, 0x01, // TYPE A
            0x00, 0x01, // CLASS IN
            0x00, 0x00, 0x00, 0x3C, // TTL 60
            0x00, 0x04, // RDLENGTH 4
            127, 0, 0, 1,
        ]);

        let ips = decode_dns_response(&resp).unwrap();
        assert_eq!(ips, vec![IpAddr::V4(Ipv4Addr::LOCALHOST)]);
    }
}
