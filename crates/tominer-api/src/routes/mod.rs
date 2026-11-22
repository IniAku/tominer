//! Axum HTTP route handlers and shared response/extractor helpers.

pub mod config;
pub mod control;
pub mod health;
pub mod metrics;
pub mod oc;
pub mod stats;
pub mod summary;

use std::convert::Infallible;
use std::net::SocketAddr;

use axum::extract::{ConnectInfo, FromRequestParts};
use axum::response::{IntoResponse, Response};
use axum::Json;
use http::request::Parts;
use http::{header, StatusCode};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub(crate) struct ErrorBody {
    pub error: String,
}

pub(crate) fn json_error(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(ErrorBody {
            error: message.into(),
        }),
    )
        .into_response()
}

pub(crate) fn too_many_requests(retry_after_secs: u64) -> Response {
    let body = serde_json::to_string(&ErrorBody {
        error: format!("try again in {retry_after_secs} s"),
    })
    .expect("serialize 429 error body");

    Response::builder()
        .status(StatusCode::TOO_MANY_REQUESTS)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::RETRY_AFTER, retry_after_secs.to_string())
        .body(axum::body::Body::from(body))
        .expect("valid 429 response")
}

/// Best-effort client IP extractor that works both under `into_make_service_with_connect_info`
/// and under `tower::ServiceExt::oneshot` in tests without `ConnectInfo`.
pub struct ClientIp(pub String);

impl<S> FromRequestParts<S> for ClientIp
where
    S: Send + Sync,
{
    type Rejection = Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        let ip = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|ci| ci.0.ip().to_string())
            .unwrap_or_else(|| "127.0.0.1".to_string());
        Ok(Self(ip))
    }
}
