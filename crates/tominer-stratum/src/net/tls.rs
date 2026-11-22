//! Pure-Rust `rustls 0.23` TLS configuration with explicit `ring` CryptoProvider,
//! `webpki-roots` + OS native trust store, optional test roots, and `stratum+ssl-insecure://` support.

use std::net::IpAddr;
use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::ring::default_provider;
use rustls::crypto::{verify_tls12_signature, verify_tls13_signature, WebPkiSupportedAlgorithms};
use rustls::{ClientConfig, DigitallySignedStruct, Error as RustlsError, RootCertStore, SignatureScheme};
use rustls_pki_types::{CertificateDer, ServerName, UnixTime};
use tokio_rustls::TlsConnector;

use super::NetError;

/// Options controlling TLS certificate verification for a connection.
#[derive(Debug, Clone)]
pub struct TlsOptions {
    /// `true` for `stratum+ssl://`, `stratum+tls://`, and DoH; `false` for `stratum+ssl-insecure://`.
    pub verify: bool,
    /// Additional trusted root certificates (e.g., loopback IP-SAN `rcgen` certs in offline tests).
    pub extra_root_certs: Vec<CertificateDer<'static>>,
}

impl Default for TlsOptions {
    fn default() -> Self {
        Self {
            verify: true,
            extra_root_certs: Vec::new(),
        }
    }
}

/// Builds a [`TlsConnector`] using the explicit `ring` CryptoProvider (never panics on missing
/// process-global provider).
pub fn build_tls_connector(opts: &TlsOptions) -> Result<TlsConnector, NetError> {
    let provider = Arc::new(default_provider());
    let builder = ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| NetError::TlsError(format!("failed to configure TLS protocol versions: {e}")))?;

    let config = if opts.verify {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());

        let native = rustls_native_certs::load_native_certs();
        for cert in native.certs {
            let _ = roots.add(cert);
        }
        for cert in &opts.extra_root_certs {
            roots
                .add(cert.clone())
                .map_err(|e| NetError::TlsError(format!("invalid extra root certificate: {e}")))?;
        }

        builder.with_root_certificates(roots).with_no_client_auth()
    } else {
        builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(NoCertificateVerification {
                algs: provider.signature_verification_algorithms,
            }))
            .with_no_client_auth()
    };

    Ok(TlsConnector::from(Arc::new(config)))
}

/// Converts a pool or DoH host string into a `rustls` [`ServerName`] supporting both
/// DNS SNI and IPv4/IPv6 IP-SAN verification.
pub fn server_name_for_host(host: &str) -> Result<ServerName<'static>, NetError> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        Ok(ServerName::IpAddress(ip.into()))
    } else {
        ServerName::try_from(host.to_string())
            .map_err(|e| NetError::TlsError(format!("invalid TLS server name '{host}': {e}")))
    }
}

/// Danger verifier used exclusively for `stratum+ssl-insecure://`.
#[derive(Debug)]
struct NoCertificateVerification {
    algs: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for NoCertificateVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, RustlsError> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}
