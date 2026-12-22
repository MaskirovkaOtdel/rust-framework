use std::io;
use std::path::Path;

/// Parses a `.env` file's contents into its assignments, in order.
///
/// # Errors
///
/// Returns an error for a syntax mistake. The error names the line number and the variable, but
/// never includes the line's text, which may hold secrets.
pub fn parse(contents: &str) -> Result<Vec<(String, String)>, String> {
    // dotenvy skips the byte order mark only when loading, not when iterating...
    let contents = contents.strip_prefix('\u{feff}').unwrap_or(contents);

    dotenvy::from_read_iter(contents.as_bytes())
        .collect::<Result<_, _>>()
        .map_err(|error| match error {
            dotenvy::Error::LineParse(text, _) => invalid_line(contents, &text),
            error => error.to_string(),
        })
}

fn invalid_line(contents: &str, text: &str) -> String {
    // The bad line is a logical line (a multi-line quoted value is one), so look it up among
    // the logical lines instead of taking the first place its text occurs anywhere in the
    // file: the same text can appear earlier inside a quoted value or as part of a longer
    // line, and the first-occurrence search then names the wrong line.
    let Some(at) = logical_lines(contents)
        .into_iter()
        .find(|(_, line)| line == text)
        .map(|(at, _)| at)
        .or_else(|| contents.find(text))
    else {
        return "a line is invalid".to_owned();
    };
    let start = contents[..at].rfind('\n').map_or(0, |newline| newline + 1);
    let number = contents[..start].matches('\n').count() + 1;
    let line = contents[start..].lines().next().unwrap_or_default().trim_start();
    let name = line.find('=').and_then(|equals| {
        let assignment = &line[..=equals];
        dotenvy::from_read_iter(assignment.as_bytes()).next()?.ok()
    });

    match name {
        Some((name, _)) => format!("line {number} (`{name}`) is invalid"),
        None => format!("line {number} is invalid"),
    }
}

/// Splits `contents` into logical lines the way dotenvy reads them: a quoted value may span
/// several physical lines, and a comment ends its line. Returns each logical line's byte
/// offset and text (without the trailing newline).
fn logical_lines(contents: &str) -> Vec<(usize, String)> {
    #[derive(Clone, Copy, PartialEq)]
    enum State {
        Complete,
        Escape,
        StrongOpen,
        StrongOpenEscape,
        WeakOpen,
        WeakOpenEscape,
        WhiteSpace,
        Comment,
    }

    fn eval_end_state(state: State, segment: &str) -> (usize, State) {
        let mut current = state;
        let mut position = 0;
        for (index, c) in segment.char_indices() {
            position = index;
            current = match current {
                State::WhiteSpace => match c {
                    '#' => return (position, State::Comment),
                    '\\' => State::Escape,
                    '"' => State::WeakOpen,
                    '\'' => State::StrongOpen,
                    _ => State::Complete,
                },
                State::Escape => State::Complete,
                State::Complete => match c {
                    c if c.is_whitespace() && c != '\n' && c != '\r' => State::WhiteSpace,
                    '\\' => State::Escape,
                    '"' => State::WeakOpen,
                    '\'' => State::StrongOpen,
                    _ => State::Complete,
                },
                State::WeakOpen => match c {
                    '\\' => State::WeakOpenEscape,
                    '"' => State::Complete,
                    _ => State::WeakOpen,
                },
                State::WeakOpenEscape => State::WeakOpen,
                State::StrongOpen => match c {
                    '\\' => State::StrongOpenEscape,
                    '\'' => State::Complete,
                    _ => State::StrongOpen,
                },
                State::StrongOpenEscape => State::StrongOpen,
                State::Comment => unreachable!("a comment returns from the whitespace arm"),
            };
        }
        (position, current)
    }

    let mut lines = Vec::new();
    let mut state = State::Complete;
    let mut buffer = String::new();
    let mut start = 0;
    let mut offset = 0;

    for chunk in contents.split_inclusive('\n') {
        if buffer.is_empty() {
            start = offset;
        }
        offset += chunk.len();
        let segment_start = buffer.len();
        buffer.push_str(chunk);

        // dotenvy returns a line that starts with `#` as an empty (comment) line at once.
        if buffer.trim_start().starts_with('#') {
            lines.push((start, String::new()));
            buffer.clear();
            state = State::Complete;
            continue;
        }

        let (position, next) = eval_end_state(state, chunk);
        state = next;
        match state {
            State::Complete => {
                let mut line = std::mem::take(&mut buffer);
                if line.ends_with('\n') {
                    line.pop();
                    if line.ends_with('\r') {
                        line.pop();
                    }
                }
                lines.push((start, line));
            }
            State::Comment => {
                buffer.truncate(segment_start + position);
                lines.push((start, std::mem::take(&mut buffer)));
                state = State::Complete;
            }
            _ => {}
        }
    }
    if !buffer.is_empty() {
        lines.push((start, buffer));
    }

    lines
}

pub fn value<'a>(vars: &'a [(String, String)], key: &str) -> Option<&'a str> {
    vars.iter()
        .find_map(|(name, value)| (name == key).then_some(value.as_str()))
}

pub fn assigns(line: &str, key: &str) -> bool {
    matches!(parse(line).as_deref(), Ok([(name, _)]) if name == key)
}

pub fn read(path: &Path) -> Result<Option<Vec<(String, String)>>, String> {
    let contents = match std::fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("`{}` can't be read: {error}", path.display())),
    };

    parse(&contents)
        .map(Some)
        .map_err(|error| format!("`{}`: {error}", path.display()))
}

/// Loads a `.env` file's variables into the process's environment, without replacing variables
/// that are already set. When the file assigns a variable more than once, the first assignment
/// wins, as it does when [`Env`](super::Env) reads `.env`.
///
/// # Safety
///
/// `set_var` is `unsafe` in Rust 2024 because C code on another thread may read the environment
/// without a lock. Call `export` only while no other thread can read or write the environment,
/// such as before the async runtime and the logging thread start.
pub unsafe fn export(vars: &[(String, String)]) {
    for (key, value) in vars {
        if std::env::var_os(key).is_none() {
            // SAFETY: the caller guarantees no other thread reads or writes the environment...
            unsafe { std::env::set_var(key, value) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_dotenvy_accepts() {
        let vars = parse("\u{feff}APP_NAME=Laravel\nexport APP_KEY=one\n  APP_KEY = two\n# APP_KEY=three\n").unwrap();

        assert_eq!(value(&vars, "APP_NAME"), Some("Laravel"));
        assert_eq!(value(&vars, "APP_KEY"), Some("one"));
    }

    #[test]
    fn lines_assign_variables_however_theyre_written() {
        for line in [
            "APP_KEY=",
            "export APP_KEY=base64:x",
            "APP_KEY = \"x\"",
            "\u{feff}APP_KEY=x",
        ] {
            assert!(assigns(line, "APP_KEY"), "{line}");
        }
        for line in ["# APP_KEY=x", "APP_KEYS=x", "APP_NAME=APP_KEY", ""] {
            assert!(!assigns(line, "APP_KEY"), "{line}");
        }
    }

    #[test]
    fn mistakes_name_the_line_and_variable_without_the_values() {
        for (contents, expected) in [
            (
                "APP_NAME=Laravel\nMAIL_PASSWORD=hunter2 secret\nAPP_KEY=base64:secret\n",
                "line 2 (`MAIL_PASSWORD`) is invalid",
            ),
            (
                "APP_NAME=Laravel\n\nexport APP_KEY=\"base64:secret\nDB_PASSWORD=secret\n",
                "line 3 (`APP_KEY`) is invalid",
            ),
        ] {
            let message = parse(contents).unwrap_err();

            assert!(message.contains(expected), "{message}");
            assert!(!message.contains("secret"), "{message}");
        }
    }

    #[test]
    fn a_bad_line_inside_an_earlier_quoted_value_still_names_its_own_line() {
        // The malformed line's text also occurs verbatim inside the multi-line quoted
        // value above it; the error must name line 4, not line 2.
        let contents = "KEY=\"first\nBAD LINE\nrest\"\nBAD LINE\n";

        assert_eq!(parse(contents).unwrap_err(), "line 4 is invalid");
    }

    #[test]
    fn malformed_assignments_do_not_print_the_line_as_a_variable_name() {
        for line in ["MAIL_PASSWORD sesame", "MAIL_PASSWORD sesame=tail"] {
            assert_eq!(parse(line).unwrap_err(), "line 1 is invalid");
        }
    }

    #[test]
    fn missing_files_are_fine() {
        assert!(matches!(read(Path::new("/nonexistent/.env")), Ok(None)));
    }
}
