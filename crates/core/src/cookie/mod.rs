//! Cookies as values: the [`Cookie`] an application builds, its `SameSite` attribute, which the
//! session configuration names, and the `Cookie` and `Set-Cookie` headers it's read from and
//! written to. The HTTP layer attaches cookies to responses and encrypts them.

mod builder;
pub mod same_site;

use http::{HeaderMap, HeaderValue, header};

pub use self::builder::{Cookie, Removal};
pub use self::same_site::SameSite;

/// Whether cookies are sent over HTTPS only, unless a cookie says otherwise.
pub fn secure(config: &crate::config::Config) -> bool {
    // Browsers reject `SameSite=None` without `Secure`, so that combination is never emitted:
    // a `None` session SameSite forces `Secure` on, whatever the other settings say.
    if config.session.same_site == crate::cookie::same_site::SameSite::None {
        return true;
    }
    config
        .session
        .secure
        .unwrap_or_else(|| config.app.url.starts_with("https://"))
}

/// Give a cookie the configured path, domain, and attributes it doesn't set itself.
pub fn apply_defaults(cookie: &mut ::cookie::Cookie<'_>, config: &crate::config::Config) {
    let session = &config.session;

    if cookie.path().is_none() {
        cookie.set_path(session.path.clone());
    }

    if cookie.domain().is_none()
        && let Some(domain) = &session.domain
    {
        cookie.set_domain(domain.clone());
    }

    if cookie.secure().is_none() {
        cookie.set_secure(secure(config));
    }

    if cookie.http_only().is_none() {
        cookie.set_http_only(true);
    }

    if cookie.same_site().is_none() {
        cookie.set_same_site(::cookie::SameSite::from(session.same_site));
    }

    if cookie.same_site() == Some(::cookie::SameSite::None) {
        cookie.set_secure(true);
    }
}

/// The cookie as a `Set-Cookie` header's value, or `None` when it isn't a valid one.
pub fn to_header(cookie: &::cookie::Cookie<'_>) -> Option<HeaderValue> {
    HeaderValue::try_from(cookie.encoded().to_string()).ok()
}

/// The cookie a `Set-Cookie` header's value sets.
pub fn parse_set_cookie(value: &HeaderValue) -> Option<::cookie::Cookie<'static>> {
    let value = std::str::from_utf8(value.as_bytes()).ok()?;

    ::cookie::Cookie::parse_encoded(value)
        .ok()
        .map(::cookie::Cookie::into_owned)
}

/// The cookies a request's `Cookie` headers hold.
pub fn parse(headers: &HeaderMap) -> impl Iterator<Item = ::cookie::Cookie<'static>> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|value| std::str::from_utf8(value.as_bytes()).ok())
        .flat_map(::cookie::Cookie::split_parse_encoded)
        .filter_map(Result::ok)
        .map(::cookie::Cookie::into_owned)
}
