//! Offline loopback integration tests for IP-literal DoH (`NET-01`), RFC 1928/1929 SOCKS5 trap
//! (`NET-02`), and `rustls` IP-SAN / `stratum+ssl-insecure` TLS verification.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::{Response, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use rcgen::{CertifiedKey, generate_simple_self_signed};
use rustls::crypto::ring::default_provider;
use rustls::ServerConfig;
use rustls_pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use serde_json::json;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;
use tokio_rustls::TlsAcceptor;
use tominer_core::config::{DnsOverHttpsMode, ProxyConfig, ProxyDnsMode};
use tominer_core::protocol::{PoolIdentity, PoolUri};
use tominer_stratum::{Connector, ConnectorConfig, NetError, PoolManager, PoolManagerConfig};

fn generate_loopback_cert() -> (CertificateDer<'static>, PrivateKeyDer<'static>) {
    let CertifiedKey { cert, signing_key } =
        generate_simple_self_signed(vec!["127.0.0.1".to_string()]).unwrap();
    let cert_der = cert.der().clone();
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(signing_key.serialize_der()));
    (cert_der, key_der)
}

fn make_tls_acceptor(
    cert: CertificateDer<'static>,
    key: PrivateKeyDer<'static>,
) -> TlsAcceptor {
    let server_cfg = ServerConfig::builder_with_provider(Arc::new(default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![cert], key)
        .unwrap();
    TlsAcceptor::from(Arc::new(server_cfg))
}

/// Spawns a mock IP-SAN HTTPS DoH server on `127.0.0.1:0` supporting:
/// - `POST /dns-query` (RFC 8484 `application/dns-message` -> `127.0.0.1` for `pool.pearl.example`)
/// - `GET /resolve` (Google DNS-JSON -> `127.0.0.1` for `pool.pearl.example`)
/// - `/fallback415` (returns `415` on POST, DNS-JSON on GET)
async fn spawn_mock_doh_server() -> (
    SocketAddr,
    CertificateDer<'static>,
    Arc<AtomicUsize>,
    tokio::task::JoinHandle<()>,
) {
    let (cert, key) = generate_loopback_cert();
    let acceptor = make_tls_acceptor(cert.clone(), key);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hit_count = Arc::new(AtomicUsize::new(0));
    let hc = Arc::clone(&hit_count);

    let task = tokio::spawn(async move {
        loop {
            let Ok((tcp, _)) = listener.accept().await else {
                break;
            };
            let acceptor = acceptor.clone();
            let hc = Arc::clone(&hc);
            tokio::spawn(async move {
                let Ok(tls) = acceptor.accept(tcp).await else {
                    return;
                };
                let io = TokioIo::new(tls);
                let svc = service_fn(move |req: hyper::Request<hyper::body::Incoming>| {
                    let hc = Arc::clone(&hc);
                    async move {
                        hc.fetch_add(1, Ordering::SeqCst);
                        let path = req.uri().path().to_string();
                        let query = req.uri().query().unwrap_or("").to_string();
                        let method = req.method().clone();

                        if path == "/fallback415" && method == http::Method::POST {
                            return Ok::<_, hyper::Error>(
                                Response::builder()
                                    .status(StatusCode::UNSUPPORTED_MEDIA_TYPE)
                                    .body(Full::new(Bytes::new()))
                                    .unwrap(),
                            );
                        }

                        if path == "/resolve" || path == "/fallback415" {
                            let body = if query.contains("name=pool.pearl.example") {
                                json!({"Status": 0, "Answer": [{"name": "pool.pearl.example", "type": 1, "TTL": 60, "data": "127.0.0.1"}]}).to_string()
                            } else {
                                json!({"Status": 3}).to_string()
                            };
                            return Ok(Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "application/dns-json")
                                .body(Full::new(Bytes::from(body)))
                                .unwrap());
                        }

                        // RFC 8484 POST /dns-query
                        let body_bytes = req.into_body().collect().await?.to_bytes();
                        let qname = extract_dns_qname(&body_bytes);
                        let resp_wire = if qname == "pool.pearl.example" {
                            build_a_response(&body_bytes, Ipv4Addr::LOCALHOST)
                        } else {
                            build_nxdomain_response(&body_bytes)
                        };
                        Ok(Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/dns-message")
                            .body(Full::new(Bytes::from(resp_wire)))
                            .unwrap())
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    (addr, cert, hit_count, task)
}

fn extract_dns_qname(msg: &[u8]) -> String {
    let mut off = 12usize;
    let mut labels = Vec::new();
    while off < msg.len() {
        let len = msg[off] as usize;
        if len == 0 {
            break;
        }
        off += 1;
        if off + len <= msg.len() {
            labels.push(String::from_utf8_lossy(&msg[off..off + len]).to_string());
        }
        off += len;
    }
    labels.join(".")
}

fn build_a_response(query: &[u8], ip: Ipv4Addr) -> Vec<u8> {
    let mut resp = query.to_vec();
    if resp.len() >= 12 {
        resp[2] = 0x81;
        resp[3] = 0x80;
        resp[7] = 0x01; // ANCOUNT=1
        resp.extend_from_slice(&[
            0xC0, 0x0C, // pointer to QNAME at offset 12
            0x00, 0x01, // A
            0x00, 0x01, // IN
            0x00, 0x00, 0x00, 0x3C, // TTL
            0x00, 0x04, // RDLENGTH
        ]);
        resp.extend_from_slice(&ip.octets());
    }
    resp
}

fn build_nxdomain_response(query: &[u8]) -> Vec<u8> {
    let mut resp = query.to_vec();
    if resp.len() >= 12 {
        resp[2] = 0x81;
        resp[3] = 0x83; // RCODE=3 (NXDOMAIN)
        resp[7] = 0x00;
    }
    resp
}

/// Recorded SOCKS5 CONNECT audit entry from our trap proxy.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Socks5Audit {
    username: Option<String>,
    password: Option<String>,
    atyp: u8,
    target_host: String,
    target_port: u16,
}

/// Spawns a mock RFC 1928/1929 SOCKS5 trap proxy that audits every CONNECT,
/// optionally rejects with `reply_code` (e.g. `0x02`), or tunnels to `forward_override` / target IP.
async fn spawn_mock_socks5_trap(
    expected_user: &'static str,
    expected_pass: &'static str,
    reply_code: u8,
    domain_forward_addr: Option<SocketAddr>,
) -> (
    SocketAddr,
    Arc<Mutex<Vec<Socks5Audit>>>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let audits = Arc::new(Mutex::new(Vec::new()));
    let audits_cl = Arc::clone(&audits);

    let task = tokio::spawn(async move {
        loop {
            let Ok((mut client, _)) = listener.accept().await else {
                break;
            };
            let audits_cl = Arc::clone(&audits_cl);
            tokio::spawn(async move {
                let mut hdr = [0u8; 2];
                if client.read_exact(&mut hdr).await.is_err() || hdr[0] != 0x05 {
                    return;
                }
                let mut methods = vec![0u8; usize::from(hdr[1])];
                if client.read_exact(&mut methods).await.is_err() {
                    return;
                }

                // Require RFC 1929 user/pass auth (0x02).
                if !methods.contains(&0x02) {
                    let _ = client.write_all(&[0x05, 0xFF]).await;
                    return;
                }
                let _ = client.write_all(&[0x05, 0x02]).await;

                let mut auth_hdr = [0u8; 2];
                if client.read_exact(&mut auth_hdr).await.is_err() || auth_hdr[0] != 0x01 {
                    return;
                }
                let mut ubuf = vec![0u8; usize::from(auth_hdr[1])];
                if client.read_exact(&mut ubuf).await.is_err() {
                    return;
                }
                let mut plen = [0u8; 1];
                if client.read_exact(&mut plen).await.is_err() {
                    return;
                }
                let mut pbuf = vec![0u8; usize::from(plen[0])];
                if client.read_exact(&mut pbuf).await.is_err() {
                    return;
                }

                let user = String::from_utf8_lossy(&ubuf).to_string();
                let pass = String::from_utf8_lossy(&pbuf).to_string();
                if user != expected_user || pass != expected_pass {
                    let _ = client.write_all(&[0x01, 0x01]).await;
                    return;
                }
                let _ = client.write_all(&[0x01, 0x00]).await;

                // Read CONNECT request.
                let mut req_hdr = [0u8; 4];
                if client.read_exact(&mut req_hdr).await.is_err() {
                    return;
                }
                let atyp = req_hdr[3];
                let (target_host, target_addr) = match atyp {
                    0x01 => {
                        let mut ip = [0u8; 4];
                        if client.read_exact(&mut ip).await.is_err() {
                            return;
                        }
                        let ipv4 = Ipv4Addr::from(ip);
                        let mut p = [0u8; 2];
                        if client.read_exact(&mut p).await.is_err() {
                            return;
                        }
                        let port = u16::from_be_bytes(p);
                        (ipv4.to_string(), Some(SocketAddr::new(IpAddr::V4(ipv4), port)))
                    }
                    0x03 => {
                        let mut dlen = [0u8; 1];
                        if client.read_exact(&mut dlen).await.is_err() {
                            return;
                        }
                        let mut dbuf = vec![0u8; usize::from(dlen[0])];
                        if client.read_exact(&mut dbuf).await.is_err() {
                            return;
                        }
                        let mut p = [0u8; 2];
                        if client.read_exact(&mut p).await.is_err() {
                            return;
                        }
                        let port = u16::from_be_bytes(p);
                        let host = String::from_utf8_lossy(&dbuf).to_string();
                        (
                            host,
                            domain_forward_addr.or_else(|| {
                                Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port))
                            }),
                        )
                    }
                    _ => return,
                };

                let target_port = target_addr.map(|a| a.port()).unwrap_or(0);
                audits_cl.lock().await.push(Socks5Audit {
                    username: Some(user),
                    password: Some(pass),
                    atyp,
                    target_host,
                    target_port,
                });

                if reply_code != 0x00 {
                    let _ = client
                        .write_all(&[0x05, reply_code, 0x00, 0x01, 0, 0, 0, 0, 0, 0])
                        .await;
                    return;
                }

                let Some(dest) = target_addr else {
                    let _ = client
                        .write_all(&[0x05, 0x04, 0x00, 0x01, 0, 0, 0, 0, 0, 0])
                        .await;
                    return;
                };
                let Ok(mut upstream) = TcpStream::connect(dest).await else {
                    let _ = client
                        .write_all(&[0x05, 0x05, 0x00, 0x01, 0, 0, 0, 0, 0, 0])
                        .await;
                    return;
                };

                let _ = client
                    .write_all(&[0x05, 0x00, 0x00, 0x01, 127, 0, 0, 1, 0, 0])
                    .await;
                let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
            });
        }
    });

    (addr, audits, task)
}

/// NET-01: IP-literal DoH `strict` mode (RFC 8484, `/resolve` DNS-JSON, HTTP 415 fallback,
/// refusal of `barehost`/`.local`, zero OS fallback, and direct IP-literal bypass).
#[tokio::test]
async fn net_01_ip_literal_doh_strict_and_local_refusal() {
    let (doh_addr, cert, hits, doh_task) = spawn_mock_doh_server().await;

    // 1. RFC 8484 `/dns-query`, `/resolve` DNS-JSON, and `/fallback415` all resolve `pool.pearl.example` -> 127.0.0.1.
    for path in ["/dns-query", "/resolve", "/fallback415"] {
        let doh_url = format!("https://127.0.0.1:{}{path}", doh_addr.port());
        let connector = Connector::new(ConnectorConfig {
            doh_mode: DnsOverHttpsMode::Strict,
            doh_urls: vec![doh_url],
            extra_root_certs: vec![cert.clone()],
            ..ConnectorConfig::default()
        })
        .unwrap();

        let ips = connector.resolve_host("pool.pearl.example").await.unwrap();
        assert_eq!(ips, vec![IpAddr::V4(Ipv4Addr::LOCALHOST)]);

        // Refuses single-label `barehost` and `.local` / `.internal` in strict mode.
        assert!(matches!(
            connector.resolve_host("barehost").await,
            Err(NetError::DnsRefusedLocalName { .. })
        ));
        assert!(matches!(
            connector.resolve_host("pool.local").await,
            Err(NetError::DnsRefusedLocalName { .. })
        ));

        // Zero OS fallback when DoH returns NXDOMAIN.
        let err = connector.resolve_host("nxdomain.pearl.example").await.unwrap_err();
        assert!(
            err.to_string().contains("strict: no system-resolver fallback"),
            "unexpected error: {err}"
        );

        // Numeric IP literal bypasses DNS completely.
        let before = hits.load(Ordering::SeqCst);
        let direct = connector.resolve_host("127.0.0.1").await.unwrap();
        assert_eq!(direct, vec![IpAddr::V4(Ipv4Addr::LOCALHOST)]);
        assert_eq!(hits.load(Ordering::SeqCst), before);
    }

    doh_task.abort();
}

/// NET-02: SOCKS5 trap proxy verifying RFC 1929 auth, `ATYP=0x03` (`remote`),
/// `ATYP=0x01` + DoH-over-SOCKS5 (`local`), 0 non-pool CONNECTs, and 0 direct bypasses on `0x02`.
#[tokio::test]
async fn net_02_socks5_trap_remote_local_doh_and_fail_closed() {
    // Mock Stratum pool on loopback.
    let pool_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool_addr = pool_listener.local_addr().unwrap();
    let pool_conns = Arc::new(AtomicUsize::new(0));
    let pc = Arc::clone(&pool_conns);

    let pool_task = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = pool_listener.accept().await else {
                break;
            };
            pc.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let (rh, mut wh) = sock.split();
                let mut reader = BufReader::new(rh);
                let mut line = String::new();
                if reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                    let _ = wh
                        .write_all(b"{\"id\":1,\"result\":true,\"error\":null}\n")
                        .await;
                    let hdr = "ff".repeat(76);
                    let notify = json!({
                        "id": null,
                        "method": "mining.notify",
                        "params": {"job_id": "s5_job", "header": hdr, "target": "ff".repeat(32), "clean_jobs": true}
                    });
                    let _ = wh.write_all(format!("{notify}\n").as_bytes()).await;
                    let _ = wh.flush().await;
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            });
        }
    });

    // Part A: `--proxy-dns remote` (`ATYP=0x03`), exact 1 CONNECT, 0 non-pool CONNECTs.
    let (s5_addr, audits, s5_task) =
        spawn_mock_socks5_trap("alice", "s3cr3t", 0x00, Some(pool_addr)).await;

    let uri = PoolUri::parse(&format!(
        "stratum+tcp://pool.example.invalid:{}",
        pool_addr.port()
    ))
    .unwrap();
    let mut cfg = PoolManagerConfig::new(vec![uri], PoolIdentity::resolve("w", None).unwrap(), "x");
    cfg.connector.proxy = Some(
        ProxyConfig::parse(
            &format!("socks5://alice:s3cr3t@127.0.0.1:{}", s5_addr.port()),
            None,
            None,
            ProxyDnsMode::Remote,
        )
        .unwrap(),
    );

    let (handle, mgr_task) = PoolManager::spawn(cfg).unwrap();
    let mut job_rx = handle.job_receiver();
    tokio::time::timeout(
        Duration::from_secs(3),
        job_rx.wait_for(|j| j.as_ref().is_some_and(|x| x.job_id == "s5_job")),
    )
    .await
    .unwrap()
    .unwrap();

    let recorded = audits.lock().await.clone();
    assert_eq!(recorded.len(), 1, "expected exact 1 pool CONNECT (0 call-homes)");
    assert_eq!(recorded[0].atyp, 0x03);
    assert_eq!(recorded[0].target_host, "pool.example.invalid");
    assert_eq!(recorded[0].username.as_deref(), Some("alice"));
    assert_eq!(recorded[0].password.as_deref(), Some("s3cr3t"));

    handle.shutdown(Duration::from_millis(50));
    let _ = tokio::time::timeout(Duration::from_secs(2), mgr_task).await;
    s5_task.abort();

    // Part B: `--proxy-dns local` + `DoH strict` -> BOTH DoH and pool CONNECT tunnel via SOCKS5 (`ATYP=0x01`)!
    let (doh_addr, cert, _doh_hits, doh_task) = spawn_mock_doh_server().await;
    let (s5_local_addr, local_audits, s5_local_task) =
        spawn_mock_socks5_trap("bob", "pw", 0x00, None).await;

    let local_connector = Connector::new(ConnectorConfig {
        proxy: Some(
            ProxyConfig::parse(
                &format!("socks5://bob:pw@127.0.0.1:{}", s5_local_addr.port()),
                None,
                None,
                ProxyDnsMode::Local,
            )
            .unwrap(),
        ),
        doh_mode: DnsOverHttpsMode::Strict,
        doh_urls: vec![format!("https://127.0.0.1:{}/dns-query", doh_addr.port())],
        extra_root_certs: vec![cert],
        ..ConnectorConfig::default()
    })
    .unwrap();

    let pool_uri_domain = PoolUri::parse(&format!(
        "stratum+tcp://pool.pearl.example:{}",
        pool_addr.port()
    ))
    .unwrap();
    let _stream = local_connector.connect_pool(&pool_uri_domain).await.unwrap();

    let rec_local = local_audits.lock().await.clone();
    assert_eq!(rec_local.len(), 2, "DoH + pool CONNECT must both traverse SOCKS5");
    assert_eq!(rec_local[0].atyp, 0x01);
    assert_eq!(rec_local[0].target_port, doh_addr.port());
    assert_eq!(rec_local[1].atyp, 0x01);
    assert_eq!(rec_local[1].target_port, pool_addr.port());

    s5_local_task.abort();
    doh_task.abort();

    // Part C: Fail-closed on SOCKS5 `0x02` (connection not allowed) -> 0 direct bypasses!
    let conns_before = pool_conns.load(Ordering::SeqCst);
    let (s5_deny_addr, _deny_audits, s5_deny_task) =
        spawn_mock_socks5_trap("alice", "s3cr3t", 0x02, Some(pool_addr)).await;

    let deny_connector = Connector::new(ConnectorConfig {
        proxy: Some(
            ProxyConfig::parse(
                &format!("socks5://alice:s3cr3t@127.0.0.1:{}", s5_deny_addr.port()),
                None,
                None,
                ProxyDnsMode::Remote,
            )
            .unwrap(),
        ),
        ..ConnectorConfig::default()
    })
    .unwrap();

    let direct_ip_uri =
        PoolUri::parse(&format!("stratum+tcp://127.0.0.1:{}", pool_addr.port())).unwrap();
    let err = deny_connector.connect_pool(&direct_ip_uri).await.err().unwrap();
    assert!(matches!(err, NetError::ProxyError(_)));
    assert!(err.to_string().contains("0x02"));
    assert_eq!(
        pool_conns.load(Ordering::SeqCst),
        conns_before,
        "0 direct fallback connections allowed when SOCKS5 rejects"
    );

    s5_deny_task.abort();
    pool_task.abort();
}

/// TLS: `stratum+ssl://` enforces strict IP-SAN verification; `stratum+ssl-insecure://` bypasses with WARN.
#[tokio::test]
async fn tls_strict_ip_san_and_insecure_scheme() {
    let (cert, key) = generate_loopback_cert();
    let acceptor = make_tls_acceptor(cert.clone(), key);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let tls_server = tokio::spawn(async move {
        loop {
            let Ok((tcp, _)) = listener.accept().await else {
                break;
            };
            let acc = acceptor.clone();
            tokio::spawn(async move {
                if let Ok(mut tls) = acc.accept(tcp).await {
                    let mut buf = [0u8; 64];
                    let _ = tls.read(&mut buf).await;
                }
            });
        }
    });

    // 1. Strict `stratum+ssl://` fails without extra root cert.
    let strict_uri = PoolUri::parse(&format!("stratum+ssl://127.0.0.1:{}", addr.port())).unwrap();
    let no_roots = Connector::new(ConnectorConfig::default()).unwrap();
    assert!(matches!(
        no_roots.connect_pool(&strict_uri).await,
        Err(NetError::TlsError(_))
    ));

    // 2. Strict `stratum+ssl://` succeeds with matching IP-SAN root cert.
    let with_roots = Connector::new(ConnectorConfig {
        extra_root_certs: vec![cert],
        ..ConnectorConfig::default()
    })
    .unwrap();
    assert!(with_roots.connect_pool(&strict_uri).await.is_ok());

    // 3. `stratum+ssl-insecure://` succeeds without extra root cert.
    let insecure_uri =
        PoolUri::parse(&format!("stratum+ssl-insecure://127.0.0.1:{}", addr.port())).unwrap();
    assert!(no_roots.connect_pool(&insecure_uri).await.is_ok());

    tls_server.abort();
}
