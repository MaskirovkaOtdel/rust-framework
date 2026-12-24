use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::FromRequestParts;
use http::request::Parts;
use http::{HeaderMap, HeaderName, HeaderValue};

/// The header that carries a request ID, both on the request and on the response.
pub const HEADER: &str = "x-request-id";

/// [`HEADER`] as a header name, which looks the header up without parsing its name.
pub const HEADER_NAME: HeaderName = HeaderName::from_static(HEADER);

/// The ID of a request. Every log line written while handling the request carries the ID, and the
/// response returns it in the `X-Request-Id` header. A user who reports a failed request can give
/// you the ID, and you can use it to find the request's logs.
///
/// A request that arrives with an `X-Request-Id` header, such as one set by a load balancer, keeps
/// that ID, so the same ID follows the request through every service. The incoming ID must be 1 to
/// 128 ASCII letters, digits, `-`, `_`, `.`, or `:`. Otherwise, the request gets a new ID of 32 hex
/// digits. You may take a `RequestId` as a handler argument, or read the ID with
/// [`Request::id`](crate::http::Request::id).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RequestId(HeaderValue);

impl RequestId {
    #[doc(hidden)]
    pub fn of(headers: &HeaderMap) -> Self {
        if let Some(value) = headers.get(HEADER_NAME)
            && value.to_str().is_ok_and(is_reasonable)
        {
            return Self(value.clone());
        }
        Self::generate()
    }

    fn generate() -> Self {
        let mut bytes = [0_u8; 16];

        if getrandom::fill(&mut bytes).is_err() {
            // Weaker fallback guarantee: if the OS RNG fails, the ID is only
            // as unpredictable as the clock. Mixing in a process-wide counter
            // and the PID at least keeps IDs unique within the process (two
            // requests in the same clock tick no longer collide) and makes
            // them harder to guess than a bare timestamp.
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            bytes = fallback_bytes(
                nanos,
                FALLBACK_COUNTER.fetch_add(1, Ordering::Relaxed),
                std::process::id(),
            );
        }

        let mut hex = [0_u8; 32];
        hex::encode_to_slice(bytes, &mut hex).expect("32 hex digits encode 16 bytes");
        Self(HeaderValue::from_bytes(&hex).expect("hex digits are visible ASCII"))
    }

    /// The ID as a string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.to_str().expect("request IDs are ASCII")
    }
}

/// Framework-only accessors on [`RequestId`], kept off its public API.
pub trait RequestIdInternals {
    fn as_header_value(&self) -> HeaderValue;
    fn into_header_value(self) -> HeaderValue;
}

impl RequestIdInternals for RequestId {
    fn as_header_value(&self) -> HeaderValue {
        self.0.clone()
    }

    fn into_header_value(self) -> HeaderValue {
        self.0
    }
}

/// Counts fallback ID generations, so the RNG-failure path never repeats an ID.
static FALLBACK_COUNTER: AtomicU64 = AtomicU64::new(0);

/// The bytes of an ID generated without the OS RNG: the timestamp mixed with
/// a per-process counter and the PID, so same-tick generations still differ.
fn fallback_bytes(nanos: u128, counter: u64, pid: u32) -> [u8; 16] {
    let mixed = nanos ^ u128::from(counter).rotate_left(64) ^ u128::from(pid).rotate_left(32);
    mixed.to_be_bytes()
}

/// Whether a client's ID is safe to keep. The logs include the ID, so it's accepted only when it
/// can't forge a log line. It must be 1 to 128 characters long and use only ASCII letters, digits,
/// `-`, `_`, `.`, and `:`.
fn is_reasonable(id: &str) -> bool {
    (1..=128).contains(&id.len())
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<S: Send + Sync> FromRequestParts<S> for RequestId {
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        if let Some(id) = parts.extensions.get::<Self>() {
            return Ok(id.clone());
        }
        if let Some(id) = crate::context::Context::current()
            .and_then(|context| crate::context::Internals::request(&context)?.id_header())
        {
            return Ok(Self(id));
        }
        Ok(Self::of(&parts.headers))
    }
}

#[cfg(test)]
mod tests {
    use http::HeaderValue;

    use super::*;

    fn headers(id: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(HEADER, HeaderValue::from_str(id).unwrap());
        headers
    }

    #[test]
    fn new_ids_are_unique() {
        assert_ne!(RequestId::of(&HeaderMap::new()), RequestId::of(&HeaderMap::new()));
    }

    #[test]
    fn fallback_ids_differ_within_the_same_clock_tick() {
        let nanos = 1_700_000_000_000_000_000_u128;
        assert_ne!(fallback_bytes(nanos, 0, 42), fallback_bytes(nanos, 1, 42));
        assert_ne!(fallback_bytes(nanos, 0, 42), fallback_bytes(nanos, 0, 43));
        assert_ne!(fallback_bytes(nanos, 0, 42), fallback_bytes(nanos + 1, 0, 42));
    }

    #[test]
    fn ids_that_could_forge_log_lines_are_replaced() {
        assert_ne!(RequestId::of(&headers("1 INFO forged")).as_str(), "1 INFO forged");
    }
}
