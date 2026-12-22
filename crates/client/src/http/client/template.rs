use percent_encoding::{AsciiSet, CONTROLS, NON_ALPHANUMERIC, utf8_percent_encode};

const SEGMENT: &AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'.').remove(b'_').remove(b'~');

const RESERVED: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'"')
    .add(b'<')
    .add(b'>')
    .add(b'\\')
    .add(b'^')
    .add(b'`')
    .add(b'{')
    .add(b'|')
    .add(b'}')
    // Structural characters stay encoded even in `{+name}` values: a raw `#`
    // would truncate the URL into a fragment, `?` would inject query
    // parameters, `%` would smuggle pre-encoded sequences (such as
    // `%2e%2e%2f`) past parsing, and `@`/`:` would confuse the authority.
    // `/` stays raw so a whole base URL or multi-segment path still works.
    .add(b'#')
    .add(b'?')
    .add(b'%')
    .add(b'@')
    .add(b':');

pub(super) fn expand(url: &str, parameters: Option<&[(String, String)]>) -> Result<String, String> {
    let Some(parameters) = parameters else {
        return Ok(url.to_owned());
    };

    let mut expanded = String::with_capacity(url.len());
    let mut rest = url;
    while let Some(start) = rest.find('{') {
        let Some(length) = rest[start..].find('}') else {
            break;
        };
        expanded.push_str(&rest[..start]);

        let placeholder = &rest[start + 1..start + length];
        let (name, reserved) = match placeholder.strip_prefix('+') {
            Some(name) => (name, true),
            None => (placeholder, false),
        };
        let Some((_, value)) = parameters.iter().rev().find(|(key, _)| key == name) else {
            return Err(format!(
                "the HTTP request's URL has a `{{{placeholder}}}` placeholder without a value: give it one with \
                 `url_parameters`"
            ));
        };

        if reserved {
            expanded.extend(utf8_percent_encode(value, RESERVED));
        } else {
            // Parsing resolves `.` and `..` path segments, even encoded, and an empty one changes the path...
            if value == "." || value == ".." || value.is_empty() {
                return Err(format!("the URL parameter `{name}` can't be `{value}`"));
            }
            expanded.extend(utf8_percent_encode(value, SEGMENT));
        }

        rest = &rest[start + length + 1..];
    }
    expanded.push_str(rest);

    Ok(expanded)
}

#[cfg(test)]
mod tests {
    use super::expand;

    fn parameters(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[test]
    fn later_values_win_and_unknown_or_dot_values_fail() {
        let later = expand("/{a}", Some(parameters(&[("a", "1"), ("a", "2")]).as_slice()));
        assert_eq!(later.unwrap(), "/2");

        let missing = expand("/{a}/{b}", Some(parameters(&[("a", "1")]).as_slice())).unwrap_err();
        assert!(missing.contains("`{b}` placeholder without a value"), "{missing}");

        for value in [".", "..", ""] {
            let error = expand("/users/{login}", Some(parameters(&[("login", value)]).as_slice())).unwrap_err();
            assert!(error.contains("`login` can't be"), "{error}");
        }
    }

    #[test]
    fn reserved_expansion_encodes_url_structure_but_keeps_slashes() {
        let expanded = expand(
            "https://api.example.com/{+p}",
            Some(parameters(&[("p", "x?admin=1#frag")]).as_slice()),
        )
        .unwrap();
        assert_eq!(expanded, "https://api.example.com/x%3Fadmin=1%23frag");

        let expanded = expand(
            "https://{+host}/v1/{+path}",
            Some(parameters(&[("host", "api.example.com:8443"), ("path", "a/b%2e%2e")]).as_slice()),
        )
        .unwrap();
        assert_eq!(expanded, "https://api.example.com%3A8443/v1/a/b%252e%252e");
    }

    #[test]
    fn urls_are_left_alone_without_parameters() {
        assert_eq!(expand("/search/{literal}", None).unwrap(), "/search/{literal}");
        assert_eq!(
            expand("/unclosed/{a", Some(parameters(&[("a", "1")]).as_slice())).unwrap(),
            "/unclosed/{a"
        );
    }
}
