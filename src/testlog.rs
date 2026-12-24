//! Test-runner output folding for the judge's `tool.admission.test-log` decision.
//!
//! Mechanism borrowed from mu's kyarn-judge (`admission/test-log.ts`, MIT), not its code:
//! split a runner log into information units, omit only what is redundant under fixed
//! rules (exact repeats of kept text, progress lines, repeated notices), keep every
//! other byte of the original, and refuse to apply when the omission markers would eat
//! the saving or the saving is below the floor.
//!
//! Phase 1 is the rules arm only: no model call, no goal/intent anchors. The caller
//! (`agent::tool_bash`) keeps the full output under `log/outputs/`; the rendered text
//! points at that file. Callers apply the result only in `active` mode (or just record
//! it in `shadow` mode, see `judge`).

use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

/// Minimum net characters saved before the fold is worth applying (mu's floor: 300).
pub const MIN_NET_CHARS: usize = 300;
/// Fraction of the original (1/10 = 10%) that the net saving must also exceed.
pub const MIN_NET_SHARE_DENOM: usize = 10;

const MIN_PASS_UNIT_LINES: usize = 3;
const MIN_DUPLICATE_LINES: usize = 6;
const MIN_DUPLICATE_CHARS: usize = 200;
const MAX_DUPLICATE_STARTS: usize = 16;
const SLOW_TEST_MS: f64 = 300.0;
const MIN_CANDIDATE_CHARS: usize = 120;

/// Outcome of planning a fold. `text` is `Some` only when the fold was applied
/// (passed the floor); `reason` says why nothing was folded otherwise.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub text: Option<String>,
    pub reason: Option<&'static str>,
    pub omitted_lines: usize,
    pub omitted_chars: usize,
    pub original_chars: usize,
    pub folded_chars: usize,
    pub net_saved_chars: i64,
}

fn untouched(original_chars: usize, reason: &'static str) -> Plan {
    Plan {
        text: None,
        reason: Some(reason),
        omitted_lines: 0,
        omitted_chars: 0,
        original_chars,
        folded_chars: original_chars,
        net_saved_chars: 0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Protected,
    Duplicate,
    Pass,
    Progress,
    Repeat,
    Output,
}

#[derive(Debug, Clone)]
struct Item {
    start: usize,
    end: usize,
    kind: Kind,
    label: String,
    /// For a duplicate: the kept lines of the full output it repeats, 1-based inclusive.
    source: Option<(usize, usize)>,
}

fn omittable(kind: Kind) -> bool {
    matches!(kind, Kind::Progress | Kind::Repeat | Kind::Duplicate)
}

/// A long run of passing-test lines is redundant under the kept summary
/// (which carries the counts) and the full-output pointer, so the rules arm
/// folds it without a model call; short pass lists stay, and goal/intent
/// anchors still protect a run that names a requested test. Slow tests are
/// already protected line by line in `segment`.
const MIN_PASS_RUN_LINES: usize = 20;

fn omittable_unit(unit: &Item) -> bool {
    omittable(unit.kind) || (unit.kind == Kind::Pass && unit.end - unit.start >= MIN_PASS_RUN_LINES)
}

/// `output` split like `[^\n]*\n|[^\n]+$`: each piece keeps its `\n` (and `\r`), and a
/// trailing empty piece after a final newline is not produced.
fn split_lines(output: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, b) in output.bytes().enumerate() {
        if b == b'\n' {
            out.push(&output[start..=i]);
            start = i + 1;
        }
    }
    if start < output.len() {
        out.push(&output[start..]);
    }
    out
}

/// Remove SGR/CSI sequences (`ESC [ ... final`), keeping everything else.
pub fn strip_ansi(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == 0x1b && i + 1 < b.len() && b[i + 1] == b'[' {
            let mut j = i + 2;
            while j < b.len() && (0x30..=0x3f).contains(&b[j]) {
                j += 1;
            }
            while j < b.len() && (0x20..=0x2f).contains(&b[j]) {
                j += 1;
            }
            if j < b.len() && (0x40..=0x7e).contains(&b[j]) {
                i = j + 1;
                continue;
            }
        }
        let ch = s[i..].chars().next().expect("i is a char boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// `word` appears in `text` bounded by non-word characters on both sides.
fn word_in(text: &str, word: &str) -> bool {
    let mut from = 0;
    while let Some(pos) = text[from..].find(word) {
        let start = from + pos;
        let end = start + word.len();
        let left = text[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_char(c));
        let right = text[end..].chars().next().is_none_or(|c| !is_word_char(c));
        if left && right {
            return true;
        }
        from = start + 1;
    }
    false
}

/// `text` starts with `word` and the next character (if any) is not a word character.
fn word_prefix(text: &str, word: &str) -> bool {
    match text.strip_prefix(word) {
        Some(r) => r.chars().next().is_none_or(|c| !is_word_char(c)),
        None => false,
    }
}

fn word_prefix_space(text: &str, word: &str) -> bool {
    text.strip_prefix(word)
        .is_some_and(|r| r.chars().next().is_some_and(|c| c.is_whitespace()))
}

// ---- runner / command recognition ------------------------------------------------------------------------------ //

fn basename(token: &str) -> String {
    let base = token
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(token)
        .to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_string()
}

const RUNNER_WORDS: [&str; 9] = [
    "vitest",
    "jest",
    "pytest",
    "mocha",
    "ava",
    "run_tests",
    "test.sh",
    "nextest",
    "cargo-nextest",
];

fn is_runner_token(token: &str) -> bool {
    let base = basename(token);
    RUNNER_WORDS.contains(&base.as_str())
}

fn test_word(token: &str) -> bool {
    token == "test"
        || token
            .strip_prefix("test")
            .and_then(|r| r.chars().next())
            .is_some_and(|c| !is_word_char(c))
}

/// Drop heredoc bodies: text fed to `cat > file <<'EOF' … EOF` or
/// `python3 - <<'PY' … PY` is data, not commands, even when it mentions a
/// test runner. The operator line itself is kept, and anything after the
/// terminator line is parsed normally.
fn strip_heredocs(command: &str) -> String {
    let mut out = String::with_capacity(command.len());
    let mut pending: Vec<String> = Vec::new();
    for line in command.split_inclusive('\n') {
        let trimmed = line.trim();
        if let Some(pos) = pending.iter().position(|d| d == trimmed) {
            pending.drain(..=pos);
            continue;
        }
        if !pending.is_empty() {
            continue;
        }
        out.push_str(line);
        // Collect heredoc delimiters on this line, outside quotes.
        let bytes = line.as_bytes();
        let mut quote: Option<u8> = None;
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            match quote {
                Some(q) => {
                    if b == q {
                        quote = None;
                    }
                }
                None => match b {
                    b'\'' | b'"' => quote = Some(b),
                    b'<' if bytes.get(i + 1) == Some(&b'<') && bytes.get(i + 2) != Some(&b'<') => {
                        let mut j = i + 2;
                        if bytes.get(j) == Some(&b'-') {
                            j += 1;
                        }
                        while bytes.get(j).is_some_and(|c| c.is_ascii_whitespace()) {
                            j += 1;
                        }
                        if matches!(bytes.get(j), Some(b'\'' | b'"')) {
                            j += 1;
                        }
                        let start = j;
                        while bytes
                            .get(j)
                            .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
                        {
                            j += 1;
                        }
                        if j > start && (bytes[start].is_ascii_alphabetic() || bytes[start] == b'_')
                        {
                            pending.push(line[start..j].to_string());
                        }
                        i = j;
                        continue;
                    }
                    _ => {}
                },
            }
            i += 1;
        }
    }
    out
}

/// Split a command line into pipeline/sequence segments. Separators inside
/// quotes do not split, so `grep -E 'cargo test|rustc'` stays one segment
/// whose head is `grep`.
fn command_segments(command: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = command.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) => {
                cur.push(c);
                if c == q {
                    quote = None;
                } else if c == '\\' && q == '"' {
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                }
            }
            None => match c {
                '\'' | '"' => {
                    quote = Some(c);
                    cur.push(c);
                }
                '\\' => {
                    cur.push(c);
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                }
                ';' | '|' | '&' | '\n' | '\r' | '(' | ')' | '`' => {
                    segments.push(std::mem::take(&mut cur));
                }
                _ => cur.push(c),
            },
        }
    }
    segments.push(cur);
    segments
}

/// Whitespace tokenisation that keeps quoted text as one token (quotes
/// stripped), so an argument mentioning a runner is never mistaken for the
/// command head.
fn segment_tokens(segment: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = segment.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                } else if c == '\\' && q == '"' {
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                } else {
                    cur.push(c);
                }
            }
            None => match c {
                '\'' | '"' => quote = Some(c),
                '\\' => {
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                }
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        tokens.push(std::mem::take(&mut cur));
                    }
                }
                _ => cur.push(c),
            },
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn is_env_assignment(token: &str) -> bool {
    let Some((name, _)) = token.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_redirect(token: &str) -> bool {
    let rest = token.trim_start_matches(|c: char| c.is_ascii_digit());
    rest.starts_with('>') || rest.starts_with('<')
}

/// Whether one pipeline segment actually executes a test runner: the runner
/// must be in command position, after any env assignments or wrappers
/// (`timeout`, `env`, `nohup`, …). Mentions in arguments (`grep 'cargo
/// test'`, `ps … | grep cargo`, `echo cargo test`) do not count.
fn segment_is_test_command(tokens: &[String]) -> bool {
    let mut i = 0;
    // Skip prefixes that wrap the real command.
    loop {
        let Some(token) = tokens.get(i) else {
            return false;
        };
        if is_env_assignment(token) || is_redirect(token) {
            i += 1;
            continue;
        }
        match basename(token).as_str() {
            "env" => {
                i += 1;
                while let Some(t) = tokens.get(i) {
                    if t == "-u" || t == "--unset" {
                        i += 2;
                    } else if t.starts_with('-') || is_env_assignment(t) {
                        i += 1;
                    } else {
                        break;
                    }
                }
            }
            "timeout" => {
                i += 1;
                while let Some(t) = tokens.get(i) {
                    if matches!(t.as_str(), "-k" | "--kill-after" | "-s" | "--signal") {
                        i += 2;
                    } else if t.starts_with('-') {
                        i += 1;
                    } else {
                        break;
                    }
                }
                // The duration operand.
                if tokens
                    .get(i)
                    .is_some_and(|t| t.chars().next().is_some_and(|c| c.is_ascii_digit()))
                {
                    i += 1;
                }
            }
            "nice" => {
                i += 1;
                if tokens.get(i).is_some_and(|t| t == "-n") {
                    i += 2;
                } else if tokens.get(i).is_some_and(|t| {
                    t.starts_with('-') && t[1..].chars().all(|c| c.is_ascii_digit())
                }) {
                    i += 1;
                }
            }
            "stdbuf" => {
                i += 1;
                while tokens.get(i).is_some_and(|t| t.starts_with('-')) {
                    // `-oL` is attached; a bare `-o` takes the next token.
                    i += if tokens[i].len() <= 2 { 2 } else { 1 };
                }
            }
            "sudo" => {
                i += 1;
                while let Some(t) = tokens.get(i) {
                    if matches!(t.as_str(), "-u" | "-g" | "-h" | "-p") {
                        i += 2;
                    } else if t.starts_with('-') || is_env_assignment(t) {
                        i += 1;
                    } else {
                        break;
                    }
                }
            }
            "nohup" | "time" | "command" | "builtin" | "exec" => i += 1,
            _ => break,
        }
    }
    let Some(head) = tokens.get(i) else {
        return false;
    };
    let base = basename(head);
    let rest = &tokens[i + 1..];
    if is_runner_token(head) {
        return true;
    }
    match base.as_str() {
        // `bash -c 'cargo test …'` really executes its argument.
        "bash" | "sh" | "zsh" | "dash" => {
            if let Some(pos) = rest
                .iter()
                .position(|t| t.starts_with('-') && !t.starts_with("--") && t[1..].contains('c'))
            {
                return rest.get(pos + 1).is_some_and(|cmd| is_test_command(cmd));
            }
            // `bash test.sh` / `sh run_tests`.
            rest.iter()
                .find(|t| !t.starts_with('-'))
                .is_some_and(|t| is_runner_token(t))
        }
        "npx" | "bunx" => rest
            .iter()
            .find(|t| !t.starts_with('-'))
            .is_some_and(|t| is_runner_token(t) || test_word(t)),
        "uv" | "poetry" | "pdm" => {
            if rest.first().is_some_and(|t| t == "run") {
                let mut j = 1;
                while let Some(t) = rest.get(j) {
                    if matches!(t.as_str(), "--with" | "--python" | "-p") {
                        j += 2;
                    } else if t.starts_with('-') {
                        j += 1;
                    } else {
                        break;
                    }
                }
                return segment_is_test_command(&rest[j..]);
            }
            false
        }
        "python" | "python3" | "py" => {
            rest.first().is_some_and(|t| t == "-m")
                && rest
                    .get(1)
                    .is_some_and(|t| matches!(basename(t).as_str(), "pytest" | "unittest"))
        }
        "node" => rest.iter().any(|t| {
            t.strip_prefix("--test")
                .is_some_and(|r| r.chars().next().is_none_or(|c| !is_word_char(c)))
        }),
        "npm" | "pnpm" | "yarn" | "bun" | "deno" | "cargo" | "go" => {
            let mut j = 0;
            // `cargo +stable test`, `pnpm --filter x test` style prefixes.
            while rest
                .get(j)
                .is_some_and(|t| t.starts_with('+') || t == "--color")
            {
                j += if rest[j] == "--color" { 2 } else { 1 };
            }
            if rest.get(j).is_some_and(|t| t == "run") {
                j += 1;
            }
            if rest.get(j).is_some_and(|t| t == "dlx") {
                return rest
                    .get(j + 1)
                    .is_some_and(|t| is_runner_token(t) || test_word(t));
            }
            if base == "cargo" && rest.get(j).is_some_and(|t| t == "nextest") {
                return true;
            }
            rest.get(j).is_some_and(|t| test_word(t))
        }
        "make" | "just" | "task" => rest
            .iter()
            .find(|t| !t.starts_with('-') && !is_env_assignment(t))
            .is_some_and(|t| test_word(t)),
        _ => false,
    }
}

/// Whether a shell command line looks like a test-runner invocation. Only a
/// runner in command position counts: heredoc bodies, quoted strings, and
/// mentions in `grep`/`ps`/`echo`-style arguments are not executions (they
/// previously flooded the shadow ledger with unsupported-log noise, and
/// would risk mis-folding if test-log ever goes active).
pub fn is_test_command(command: &str) -> bool {
    let stripped = strip_heredocs(command);
    command_segments(&stripped)
        .iter()
        .any(|segment| segment_is_test_command(&segment_tokens(segment)))
}

// ---- line grammar ------------------------------------------------------------------------------------------------- //

fn is_pytest_summary(l: &str) -> bool {
    if !(l.starts_with('=') && l.ends_with('=')) {
        return false;
    }
    let low = l.to_ascii_lowercase();
    let has_word = [
        "passed",
        "failed",
        "error",
        "errors",
        "skipped",
        "no tests ran",
    ]
    .iter()
    .any(|w| word_in(&low, w));
    if !has_word {
        return false;
    }
    if let Some(pos) = low.find(" in ") {
        let rest = &low[pos + 4..];
        let num: String = rest
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        if !num.is_empty() && rest[num.len()..].starts_with('s') {
            return true;
        }
    }
    false
}

fn is_go_summary(l: &str) -> bool {
    let mut it = l.split_whitespace();
    let first = it.next().unwrap_or("");
    if !matches!(first, "ok" | "FAIL" | "?") {
        return false;
    }
    let Some(pkg) = it.next() else {
        return false;
    };
    let after_first = l
        .trim_start()
        .strip_prefix(first)
        .unwrap_or("")
        .trim_start();
    let rest = after_first.strip_prefix(pkg).unwrap_or("").trim_start();
    if rest.starts_with("(cached)")
        || rest.starts_with("[no test files]")
        || rest.starts_with("[build failed]")
        || rest.starts_with("[setup failed]")
    {
        return true;
    }
    let num: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if !num.is_empty() && num.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        let tail = &rest[num.len()..];
        if tail.starts_with('s') && tail[1..].chars().next().is_none_or(|c| !is_word_char(c)) {
            return true;
        }
    }
    false
}

fn is_summary_line(l: &str) -> bool {
    for p in [
        "Test Files",
        "Tests",
        "Test Suites",
        "Snapshots",
        "Start at",
        "Duration",
        "Time",
        "Ran all test suites",
    ] {
        if let Some(rest) = l.strip_prefix(p) {
            if rest.chars().next().is_none_or(|c| !is_word_char(c)) {
                return true;
            }
        }
    }
    if let Some(rest) = l.strip_prefix("TAP version ") {
        if rest.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            return true;
        }
    }
    if let Some(rest) = l.strip_prefix("1..") {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            return true;
        }
    }
    let mut chars = l.chars();
    if let Some(first) = chars.next() {
        if first == '#' || first == 'ℹ' {
            if let Some(rest) = chars.as_str().strip_prefix(' ') {
                for p in [
                    "tests",
                    "suites",
                    "pass",
                    "fail",
                    "cancelled",
                    "skipped",
                    "todo",
                    "duration_ms",
                ] {
                    if let Some(r) = rest.strip_prefix(p).and_then(|r| r.strip_prefix(' ')) {
                        if r.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    l.starts_with("test result: ")
}

fn is_failure_section(l: &str) -> bool {
    if l.starts_with('⎯') {
        let rest = l.trim_start_matches('⎯').trim_start();
        for p in ["Failed Tests", "Failed Suites", "Unhandled Error"] {
            if rest
                .strip_prefix(p)
                .is_some_and(|r| r.chars().next().is_none_or(|c| !is_word_char(c)))
            {
                return true;
            }
        }
        return false;
    }
    if l.starts_with('=') && l.ends_with('=') {
        let core = l.trim_matches('=').trim();
        if core == "FAILURES" || core == "ERRORS" {
            return true;
        }
    }
    l.starts_with("✖ failing tests:")
        || l.starts_with("Summary of all failing tests")
        || l == "failures:"
}

fn is_failed_test_line(l: &str) -> bool {
    if l.chars()
        .next()
        .is_some_and(|c| matches!(c, '×' | '✗' | '✕' | '✖'))
    {
        return true;
    }
    if matches!(l.strip_prefix("FAILED"), Some(r) if r.starts_with(char::is_whitespace))
        || matches!(l.strip_prefix("FAIL"), Some(r) if r.starts_with(char::is_whitespace))
    {
        return true;
    }
    if let Some(r) = l.strip_prefix("not ok ") {
        if r.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            return true;
        }
    }
    l.starts_with("--- FAIL: ") || (l.starts_with("test ") && l.ends_with("FAILED"))
}

fn is_fail_line(l: &str) -> bool {
    if l.chars()
        .next()
        .is_some_and(|c| matches!(c, '×' | '✗' | '✕' | '✖' | '❯' | '→' | '●'))
    {
        return true;
    }
    if word_prefix_space(l, "FAIL")
        || word_prefix_space(l, "FAILED")
        || word_prefix_space(l, "not ok")
    {
        return true;
    }
    if l.starts_with("E  ") {
        return true;
    }
    if word_prefix(l, "Traceback") || word_prefix(l, "panicked at") || l.starts_with("--- FAIL: ") {
        return true;
    }
    if let Some(tok) = l
        .split(|c: char| c.is_whitespace() || c == ':')
        .next()
        .filter(|t| !t.is_empty())
    {
        let last = tok.rsplit('.').next().unwrap_or(tok);
        if last.ends_with("Error") || last.ends_with("Exception") {
            return true;
        }
    }
    false
}

fn is_pass_line(l: &str) -> bool {
    let mut chars = l.chars();
    if let Some(c) = chars.next() {
        if matches!(c, '✓' | '✔' | '√') {
            let rest = chars.as_str();
            if rest.chars().next().is_some_and(|c| c.is_whitespace()) && !rest.trim().is_empty() {
                return true;
            }
        }
    }
    if let Some(r) = l.strip_prefix("PASS ") {
        if r.chars().next().is_some_and(|c| !c.is_whitespace()) {
            return true;
        }
    }
    if l.contains("::") && l.contains(" PASSED") {
        if let Some((_, after)) = l.rsplit_once(" PASSED") {
            let t = after.trim();
            if t.is_empty() || (t.starts_with('[') && t.ends_with(']')) {
                return true;
            }
        }
    }
    if l.starts_with("[gw") && l.contains("%]") && l.contains(" PASSED ") {
        return true;
    }
    if l.ends_with(']')
        && l.contains("%]")
        && l.split_whitespace()
            .next()
            .is_some_and(|t| t.ends_with(".py"))
    {
        return true;
    }
    if let Some(r) = l.strip_prefix("--- PASS: ") {
        if let Some((name, tail)) = r.split_once(' ') {
            if !name.is_empty() && tail.starts_with('(') && l.ends_with('s') {
                return true;
            }
        }
    }
    l.starts_with("test ") && l.ends_with("... ok")
}

fn is_tap_ok(l: &str) -> bool {
    let low = l.to_ascii_lowercase();
    let Some(rest) = low.strip_prefix("ok ") else {
        return false;
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return false;
    }
    if rest[digits.len()..]
        .chars()
        .next()
        .is_some_and(is_word_char)
    {
        return false;
    }
    !(low.contains("# skip") || low.contains("# todo"))
}

fn is_progress_line(l: &str) -> bool {
    if let Some(r) = l.strip_prefix("Progress:") {
        let r = r.trim_start();
        let digits: String = r.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() && digits.len() <= 3 && r[digits.len()..].starts_with('%') {
            return true;
        }
    }
    if let Some(pos) = l.find("] Running") {
        if !l.starts_with('[') || pos == 0 {
            return false;
        }
        let inner = &l[1..pos];
        let after = &l[pos + "] Running".len()..];
        if let Some((a, b)) = inner.split_once('/') {
            if !a.is_empty()
                && !b.is_empty()
                && a.chars().all(|c| c.is_ascii_digit())
                && b.chars().all(|c| c.is_ascii_digit())
                && after.chars().next().is_none_or(|c| !is_word_char(c))
            {
                return true;
            }
        }
    }
    false
}

/// Cargo build-progress lines (`   Compiling foo v1.2.3`, `  Downloaded bar v0.4.0`,
/// ` Downloading crates ...`, `    Updating 'tuna' index`). In the 2026-12-23/24 shadow
/// ledger these were the bulk of recognized cargo logs (21,262 of 31,988 chars in one
/// would-fold row) yet stayed protected, and a compile killed before the test summary
/// (17,964 of 18,172 chars) was not recognized at all. The shape is kept tight — a
/// version token for crate lines — so test stdout merely mentioning "Compiling" stays.
/// `Finished` (build timing), `Running` (suite identity) and `Blocking` (lock
/// contention) carry signal and are deliberately not progress.
fn is_cargo_progress_line(l: &str) -> bool {
    for kw in [
        "Compiling",
        "Checking",
        "Documenting",
        "Fresh",
        "Downloaded",
    ] {
        if let Some(rest) = l.strip_prefix(kw).and_then(|r| r.strip_prefix(' ')) {
            let mut parts = rest.split_whitespace();
            let name_ok = parts
                .next()
                .is_some_and(|n| !n.is_empty() && n.chars().all(|c| is_word_char(c) || c == '-'));
            let version_ok = parts.next().is_some_and(|v| {
                v.strip_prefix('v')
                    .is_some_and(|d| d.chars().next().is_some_and(|c| c.is_ascii_digit()))
            });
            return name_ok && version_ok;
        }
    }
    if l == "Downloading crates ..." {
        return true;
    }
    if let Some(rest) = l.strip_prefix("Updating ") {
        return rest.ends_with(" index") || rest.starts_with("git repository ");
    }
    false
}

/// Cargo progress lines needed before a summary-less compile log counts as a test log
/// (a `cargo test` killed or timed out during the build). Below this the plan's
/// net-saving floor would refuse the fold anyway.
const MIN_CARGO_PROGRESS_LINES: usize = 10;

fn is_notice_line(l: &str) -> bool {
    let low = l.to_ascii_lowercase();
    word_prefix(&low, "npm warn")
        || low.starts_with("warning:")
        || word_prefix(&low, "warn")
        || low.starts_with("[deprecation]")
        || (low.starts_with("(node:")
            && low
                .strip_prefix("(node:")
                .and_then(|r| r.split_once(')'))
                .is_some_and(|(num, _)| !num.is_empty() && num.chars().all(|c| c.is_ascii_digit())))
}

fn has_signal(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    [
        "warn",
        "error",
        "fail",
        "exception",
        "deprecat",
        "fatal",
        "panic",
        "traceback",
        "denied",
        "refused",
        "timeout",
        "timed out",
        "timed  out",
    ]
    .iter()
    .any(|w| low.contains(w))
}

fn indent_of(line: &str) -> usize {
    line.chars().take_while(|c| c.is_whitespace()).count()
}

fn go_event_name(line: &str) -> Option<String> {
    for p in ["=== RUN", "=== PAUSE", "=== CONT", "=== NAME"] {
        if let Some(r) = line.strip_prefix(p) {
            if r.chars().next().is_some_and(|c| c.is_whitespace()) {
                if let Some(name) = r.split_whitespace().next() {
                    return Some(name.to_string());
                }
            }
            return None;
        }
    }
    if let Some(r) = line.strip_prefix("--- PASS:") {
        if r.chars().next().is_some_and(|c| c.is_whitespace()) {
            if let Some(name) = r.split_whitespace().next() {
                return Some(name.to_string());
            }
        }
    }
    None
}

fn go_passed_name(line: &str) -> Option<String> {
    let r = line.strip_prefix("--- PASS: ")?;
    let name = r.split_whitespace().next()?;
    if r[name.len()..].starts_with(" (") {
        Some(name.to_string())
    } else {
        None
    }
}

fn go_quiet_next(line: &str) -> bool {
    if line == "PASS" {
        return true;
    }
    if let Some(r) = line.strip_prefix("=== ") {
        let word: String = r.chars().take_while(|c| c.is_ascii_uppercase()).collect();
        if !word.is_empty()
            && r[word.len()..]
                .chars()
                .next()
                .is_some_and(|c| c.is_whitespace())
        {
            return true;
        }
    }
    line.starts_with("--- PASS: ")
        || line.starts_with("--- FAIL: ")
        || line.starts_with("--- SKIP: ")
        || line
            .strip_prefix("ok")
            .is_some_and(|r| r.chars().next().is_some_and(|c| c.is_whitespace()))
}

fn trailing_duration_start(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut i = b.len();
    if i > 0 && b[i - 1] == b')' {
        i -= 1;
    }
    if i >= 2 && &b[i - 2..i] == b"ms" {
        i -= 2;
    } else if i >= 1 && b[i - 1] == b's' {
        i -= 1;
    } else {
        return None;
    }
    while i > 0 && (b[i - 1] == b' ' || b[i - 1] == b'\t') {
        i -= 1;
    }
    let end = i;
    while i > 0 && (b[i - 1].is_ascii_digit() || b[i - 1] == b'.') {
        i -= 1;
    }
    if i == end {
        return None;
    }
    if i > 0 && (b[i - 1] == b' ' || b[i - 1] == b'\t') {
        let mut j = i;
        while j > 0 && (b[j - 1] == b' ' || b[j - 1] == b'\t') {
            j -= 1;
        }
        Some(j)
    } else {
        None
    }
}

fn duration_ms(line: &str) -> f64 {
    let s = line.trim_end_matches(')');
    let b = s.as_bytes();
    let (mut i, mult) = if s.ends_with("ms") {
        (b.len() - 2, 1.0)
    } else if s.ends_with('s') {
        (b.len() - 1, 1000.0)
    } else {
        return 0.0;
    };
    while i > 0 && (b[i - 1] == b' ' || b[i - 1] == b'\t') {
        i -= 1;
    }
    let end = i;
    while i > 0 && (b[i - 1].is_ascii_digit() || b[i - 1] == b'.') {
        i -= 1;
    }
    if i == end {
        return 0.0;
    }
    s[i..end].parse::<f64>().map(|v| v * mult).unwrap_or(0.0)
}

/// The test a status line names, without marker and duration.
fn test_path(line: &str) -> String {
    let mut rest = line.trim();
    if rest
        .chars()
        .next()
        .is_some_and(|c| matches!(c, '×' | '✗' | '✕' | '✖' | '✓' | '✔' | '√'))
    {
        rest = rest.trim_start_matches(|c: char| {
            matches!(c, '×' | '✗' | '✕' | '✖' | '✓' | '✔' | '√') || c.is_whitespace()
        });
    } else if let Some(r) = rest
        .strip_prefix("PASS ")
        .or_else(|| rest.strip_prefix("PASS"))
    {
        rest = r.trim_start();
    } else if let Some(r) = rest.strip_prefix("FAILED") {
        rest = r.trim_start();
    } else if let Some(r) = rest.strip_prefix("FAIL") {
        rest = r.trim_start();
    } else if let Some(r) = rest.strip_prefix("not ok") {
        let r = r.strip_prefix(' ').unwrap_or(r).trim_start();
        let digits: String = r.chars().take_while(|c| c.is_ascii_digit()).collect();
        let tail = &r[digits.len()..];
        rest = tail
            .strip_prefix('-')
            .or_else(|| tail.strip_prefix(' '))
            .unwrap_or(tail)
            .trim_start();
    } else if let Some(r) = rest.strip_prefix("ok") {
        let r = r.strip_prefix(' ').unwrap_or(r).trim_start();
        let digits: String = r.chars().take_while(|c| c.is_ascii_digit()).collect();
        let tail = &r[digits.len()..];
        rest = tail
            .strip_prefix('-')
            .or_else(|| tail.strip_prefix(' '))
            .unwrap_or(tail)
            .trim_start();
    }
    let trimmed = rest.trim_end();
    if let Some(pos) = trailing_duration_start(trimmed) {
        rest = trimmed[..pos].trim_end();
    }
    rest.trim().to_string()
}

fn strip_test_count(s: &str) -> &str {
    if let Some(pos) = s.rfind(" (") {
        let rest = &s[pos + 2..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        let after = &rest[digits.len()..];
        if !digits.is_empty() && after.starts_with(" test") {
            return s[..pos].trim_end();
        }
    }
    s
}

fn looks_like_test_file(s: &str) -> bool {
    if s.is_empty()
        || !s
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '/' | '-'))
    {
        return false;
    }
    match s.rfind('.') {
        Some(pos) if pos > 0 && pos + 1 < s.len() => s[pos + 1..]
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_'),
        _ => false,
    }
}

// ---- segmentation ------------------------------------------------------------------------------------------------- //

/// Runs of protected lines that repeat, byte for byte, an earlier run of kept protected
/// lines (the same diff, DOM dump or stack printed again for the next failing test).
fn duplicate_runs(raw: &[&str], protected: &[bool]) -> Vec<Item> {
    let mut windows: HashMap<String, Vec<usize>> = HashMap::new();
    let mut kept = vec![false; raw.len()];
    let mut found = Vec::new();
    let mut streak = 0usize;
    let mut line = 0usize;
    while line < raw.len() {
        if !protected[line] {
            streak = 0;
            line += 1;
            continue;
        }
        let mut best = 0usize;
        let mut source = 0usize;
        let key: Option<String> = if line + MIN_DUPLICATE_LINES <= raw.len() {
            Some(raw[line..line + MIN_DUPLICATE_LINES].concat())
        } else {
            None
        };
        if let Some(key) = &key {
            if let Some(starts) = windows.get(key) {
                for &start in starts.iter().rev().take(MAX_DUPLICATE_STARTS) {
                    let mut length = 0usize;
                    while start + length < line
                        && kept[start + length]
                        && line + length < raw.len()
                        && protected[line + length]
                        && raw[start + length] == raw[line + length]
                    {
                        length += 1;
                    }
                    if length > best {
                        best = length;
                        source = start;
                    }
                }
            }
        }
        if best >= MIN_DUPLICATE_LINES {
            let chars: usize = raw[line..line + best]
                .iter()
                .map(|l| l.chars().count())
                .sum();
            if chars >= MIN_DUPLICATE_CHARS {
                found.push(Item {
                    start: line,
                    end: line + best,
                    kind: Kind::Duplicate,
                    label: "lines identical to kept text".to_string(),
                    source: Some((source + 1, source + best)),
                });
                streak = 0;
                line += best;
                continue;
            }
        }
        kept[line] = true;
        streak += 1;
        if streak >= MIN_DUPLICATE_LINES {
            let start = line + 1 - MIN_DUPLICATE_LINES;
            let key = raw[start..=line].concat();
            windows.entry(key).or_default().push(start);
        }
        line += 1;
    }
    found
}

fn segment(output: &str) -> Vec<Item> {
    let raw = split_lines(output);
    let plain: Vec<String> = raw
        .iter()
        .map(|line| {
            let s = strip_ansi(line);
            s.trim_end_matches(['\r', '\n']).to_string()
        })
        .collect();
    let trimmed: Vec<&str> = plain.iter().map(|l| l.trim()).collect();

    let failed_tests: Vec<String> = trimmed
        .iter()
        .filter(|l| is_failed_test_line(l))
        .map(|l| test_path(l))
        .collect();
    let is_failed_test = |path: &str| {
        !path.is_empty()
            && failed_tests.iter().any(|name| {
                !name.is_empty() && (path == name || path.ends_with(&format!(" > {name}")))
            })
    };
    let mut go_passed: HashSet<String> = HashSet::new();
    for line in &trimmed {
        if let Some(name) = go_passed_name(line) {
            go_passed.insert(name);
        }
    }

    let mut items: Vec<Item> = Vec::new();
    let mut seen_notices: HashSet<String> = HashSet::new();
    let mut seen_bodies: HashSet<String> = HashSet::new();
    let mut fail_indent: Option<usize> = None;
    let mut index = 0usize;

    while index < plain.len() {
        let line = trimmed[index];
        let indent = indent_of(&plain[index]);

        let keep = |items: &mut Vec<Item>, start: usize, end: usize| {
            items.push(Item {
                start,
                end,
                kind: Kind::Protected,
                label: String::new(),
                source: None,
            });
        };

        if is_failure_section(line) {
            keep(&mut items, index, plain.len());
            break;
        }
        if let Some(fi) = fail_indent {
            let status = is_pass_line(line) || is_tap_ok(line) || is_fail_line(line);
            let ends = (status && indent <= fi)
                || (is_output_header(line) && indent == 0)
                || (line.starts_with("# Subtest:") && indent <= fi)
                || (go_event_name(line).is_some() && indent <= fi)
                || is_summary_line(line);
            if !ends {
                keep(&mut items, index, index + 1);
                index += 1;
                continue;
            }
            fail_indent = None;
        }
        if line.is_empty() || is_summary_line(line) {
            keep(&mut items, index, index + 1);
            index += 1;
            continue;
        }
        if is_fail_line(line) {
            fail_indent = Some(indent);
            keep(&mut items, index, index + 1);
            index += 1;
            continue;
        }

        if let Some(name) = output_header_name(line).filter(|_| indent == 0) {
            let mut end = index + 1;
            while end < plain.len() && !trimmed[end].is_empty() {
                end += 1;
            }
            let body = plain[index + 1..end].join("\n");
            if end < plain.len() {
                end += 1;
            }
            let stream = &line[..6];
            let repeated = !seen_bodies.insert(body.clone());
            if is_failed_test(name.trim()) {
                keep(&mut items, index, end);
            } else if repeated {
                items.push(Item {
                    start: index,
                    end,
                    kind: Kind::Repeat,
                    label: format!("{stream} repeating an earlier block"),
                    source: None,
                });
            } else if has_signal(&body) {
                keep(&mut items, index, end);
            } else {
                items.push(Item {
                    start: index,
                    end,
                    kind: Kind::Output,
                    label: format!("{stream} of passing tests"),
                    source: None,
                });
            }
            index = end;
            continue;
        }

        // TAP: a test point is its `# Subtest:` comment, the `ok` line and the diagnostics indented under it.
        let ok_at = if line.starts_with("# Subtest:") {
            index + 1
        } else {
            index
        };
        if ok_at < plain.len() && indent_of(&plain[ok_at]) == indent && is_tap_ok(trimmed[ok_at]) {
            let mut end = ok_at + 1;
            while end < plain.len() && !trimmed[end].is_empty() && indent_of(&plain[end]) > indent {
                end += 1;
            }
            items.push(Item {
                start: index,
                end,
                kind: Kind::Pass,
                label: "passing tests".to_string(),
                source: None,
            });
            index = end;
            continue;
        }

        if let Some(name) = go_event_name(line) {
            let next = plain.get(index + 1).map(|l| l.trim());
            // A go test event is plain noise only when the test passed and nothing
            // but the next go test event follows it (no captured output).
            if !go_passed.contains(&name) || next.is_some_and(|n| !go_quiet_next(n)) {
                keep(&mut items, index, index + 1);
                index += 1;
                continue;
            }
            if !line.starts_with("--- ") {
                items.push(Item {
                    start: index,
                    end: index + 1,
                    kind: Kind::Pass,
                    label: "passing tests".to_string(),
                    source: None,
                });
                index += 1;
                continue;
            }
        }

        if is_pass_line(line) {
            if duration_ms(line) >= SLOW_TEST_MS {
                keep(&mut items, index, index + 1);
                index += 1;
                continue;
            }
            let path = test_path(line);
            let file = strip_test_count(
                path.split(" > ")
                    .next()
                    .unwrap_or("")
                    .split("::")
                    .next()
                    .unwrap_or(""),
            )
            .trim();
            let label = if looks_like_test_file(file) {
                format!("passing tests ({file})")
            } else {
                "passing tests".to_string()
            };
            items.push(Item {
                start: index,
                end: index + 1,
                kind: Kind::Pass,
                label,
                source: None,
            });
            index += 1;
            continue;
        }
        if is_progress_line(line) {
            items.push(Item {
                start: index,
                end: index + 1,
                kind: Kind::Progress,
                label: "progress".to_string(),
                source: None,
            });
            index += 1;
            continue;
        }
        if is_cargo_progress_line(line) {
            items.push(Item {
                start: index,
                end: index + 1,
                kind: Kind::Progress,
                label: "cargo build progress".to_string(),
                source: None,
            });
            index += 1;
            continue;
        }
        if is_notice_line(line) {
            let repeated = !seen_notices.insert(line.to_string());
            if repeated {
                items.push(Item {
                    start: index,
                    end: index + 1,
                    kind: Kind::Repeat,
                    label: "repeated notices".to_string(),
                    source: None,
                });
            } else {
                keep(&mut items, index, index + 1);
            }
            index += 1;
            continue;
        }
        keep(&mut items, index, index + 1);
        index += 1;
    }

    let mut owner: Vec<usize> = vec![0; plain.len()];
    for (ii, item) in items.iter().enumerate() {
        for line in item.start..item.end {
            if line < owner.len() {
                owner[line] = ii;
            }
        }
    }
    let protected: Vec<bool> = (0..plain.len())
        .map(|line| items[owner[line]].kind == Kind::Protected)
        .collect();
    let found = duplicate_runs(&raw, &protected);
    let dup_base = items.len();
    for (di, run) in found.iter().enumerate() {
        for slot in &mut owner[run.start..run.end] {
            *slot = dup_base + di;
        }
    }
    items.extend(found);

    // Adjacent runs of one kind and label merge, so passing tests split per file.
    // Duplicates never merge: copies of one block are separate back-references.
    let mut runs: Vec<Item> = Vec::new();
    let mut prev_owner: Option<usize> = None;
    for (line, &ii) in owner.iter().enumerate() {
        let same_item = prev_owner == Some(ii);
        let item = &items[ii];
        let can_merge = same_item
            || (item.kind != Kind::Duplicate
                && runs.last().is_some_and(|last| {
                    last.kind == item.kind
                        && last.label == item.label
                        && last.kind != Kind::Duplicate
                }));
        if can_merge {
            if let Some(last) = runs.last_mut() {
                last.end = line + 1;
            }
        } else {
            runs.push(Item {
                start: line,
                end: line + 1,
                kind: item.kind,
                label: item.label.clone(),
                source: item.source,
            });
        }
        prev_owner = Some(ii);
    }

    // A file with too few passing lines to stand alone joins the passing run next to it.
    let mut merged: Vec<Item> = Vec::new();
    for run in runs {
        let mut absorbed = false;
        if let Some(last) = merged.last_mut() {
            if last.kind == Kind::Pass && run.kind == Kind::Pass {
                let last_tiny = last.end - last.start < MIN_PASS_UNIT_LINES;
                let run_tiny = run.end - run.start < MIN_PASS_UNIT_LINES;
                if last_tiny || run_tiny {
                    let label = if last_tiny && !run_tiny {
                        run.label.clone()
                    } else {
                        last.label.clone()
                    };
                    last.label = if label.ends_with(", …)") || !label.ends_with(')') {
                        label
                    } else {
                        format!("{}, …)", &label[..label.len() - 1])
                    };
                    last.end = run.end;
                    absorbed = true;
                }
            }
        }
        if !absorbed {
            merged.push(run);
        }
    }

    // Alone between protected text, a candidate smaller than an omission marker cannot save anything.
    let kinds: Vec<Kind> = merged.iter().map(|u| u.kind).collect();
    for at in 0..merged.len() {
        if merged[at].kind == Kind::Protected {
            continue;
        }
        let len: usize = raw[merged[at].start..merged[at].end]
            .iter()
            .map(|l| l.chars().count())
            .sum();
        if len >= MIN_CANDIDATE_CHARS {
            continue;
        }
        let beside = (at > 0 && kinds[at - 1] != Kind::Protected)
            || (at + 1 < kinds.len() && kinds[at + 1] != Kind::Protected);
        if !beside {
            merged[at].kind = Kind::Protected;
            merged[at].label.clear();
        }
    }
    merged
}

fn is_output_header(line: &str) -> bool {
    output_header_name(line).is_some()
}

fn output_header_name(line: &str) -> Option<&str> {
    let rest = line
        .strip_prefix("stdout | ")
        .or_else(|| line.strip_prefix("stderr | "))?;
    Some(rest)
}

// ---- rendering ---------------------------------------------------------------------------------------------------- //

fn flush_run(
    run: &mut Vec<&Item>,
    raw: &[&str],
    text: &mut String,
    eol: &str,
    omitted_lines: &mut usize,
    omitted_chars: &mut usize,
) {
    if run.is_empty() {
        return;
    }
    let mut labels: Vec<String> = Vec::new();
    for u in run.iter() {
        if u.source.is_none() && !labels.contains(&u.label) {
            labels.push(u.label.clone());
        }
    }
    let labels = if labels.len() > 3 {
        let mut l = labels[..3].to_vec();
        l.push("…".to_string());
        l
    } else {
        labels
    };
    let mut refs: Vec<(String, usize)> = Vec::new();
    for u in run.iter() {
        if let Some((a, b)) = u.source {
            let range = format!("{a}-{b}");
            if let Some(last) = refs.last_mut() {
                if last.0 == range {
                    last.1 += 1;
                    continue;
                }
            }
            refs.push((range, 1));
        }
    }
    let mut parts = labels;
    if !refs.is_empty() {
        let list = refs
            .iter()
            .map(|(r, t)| {
                if *t > 1 {
                    format!("{r} ×{t}")
                } else {
                    r.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        parts.push(format!(
            "identical to lines {list} of the full output, kept above"
        ));
    }
    let lines: usize = run.iter().map(|u| u.end - u.start).sum();
    let marker = format!(
        "[test-log: omitted {lines} lines: {}]{eol}",
        parts.join("; ")
    );
    let original: String = run
        .iter()
        .map(|u| raw[u.start..u.end].concat())
        .collect::<Vec<_>>()
        .join("");
    let original_chars = original.chars().count();
    if original_chars > marker.chars().count() {
        text.push_str(&marker);
        *omitted_lines += lines;
        *omitted_chars += original_chars;
    } else {
        text.push_str(&original);
    }
    run.clear();
}

fn render(
    units: &[Item],
    raw: &[&str],
    output: &str,
    full_output: &str,
    extra: &HashSet<usize>,
) -> (String, usize, usize) {
    let omit: HashSet<usize> = units
        .iter()
        .enumerate()
        .filter(|(i, u)| omittable_unit(u) || extra.contains(i))
        .map(|(i, _)| i)
        .collect();
    let eol = if output.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let mut text = String::new();
    let mut omitted_lines = 0usize;
    let mut omitted_chars = 0usize;
    let mut run: Vec<&Item> = Vec::new();
    for (idx, unit) in units.iter().enumerate() {
        if omit.contains(&idx) {
            run.push(unit);
        } else {
            flush_run(
                &mut run,
                raw,
                &mut text,
                eol,
                &mut omitted_lines,
                &mut omitted_chars,
            );
            text.push_str(&raw[unit.start..unit.end].concat());
        }
    }
    flush_run(
        &mut run,
        raw,
        &mut text,
        eol,
        &mut omitted_lines,
        &mut omitted_chars,
    );
    if omitted_lines == 0 {
        return (text, 0, 0);
    }
    if !text.ends_with('\n') {
        text.push_str(eol);
    }
    text.push_str(&format!(
        "[test-log: {omitted_lines} lines omitted above as not needed; full output: {full_output}]{eol}"
    ));
    (text, omitted_lines, omitted_chars)
}

/// Whether `command` + `output` is a recognized test-runner log. Anything else stays on
/// the existing path untouched.
pub fn is_test_log(command: &str, output: &str) -> bool {
    if !is_test_command(command) {
        return false;
    }
    let mut cargo_progress = 0usize;
    for raw in split_lines(output) {
        let plain = strip_ansi(raw);
        let l = plain.trim();
        if is_summary_line(l) || is_pytest_summary(l) || is_go_summary(l) {
            return true;
        }
        if is_cargo_progress_line(l) {
            cargo_progress += 1;
            if cargo_progress >= MIN_CARGO_PROGRESS_LINES {
                return true;
            }
        }
    }
    false
}

/// Plan the rules-only fold of a bash tool result. Never changes kept bytes; the folded
/// text is `Some` only when the log is recognized, something was omitted, and the net
/// saving clears the floor.
pub fn plan(command: &str, output: &str, full_output: &str) -> Plan {
    plan_with_extra(command, output, full_output, "", "", &HashSet::new())
}

/// Plan a fold that also omits the model-selected candidates named by `extra_omitted`
/// (`part_<index>` ids from [`candidates`]). Only pass/output units that the goal/intent
/// anchors do not protect can be omitted this way; anything else (protected text, failures,
/// summaries, duplicates, anchored units, unknown ids) is ignored. Kept bytes are still
/// rebuilt from the original and the same net-saving floor applies.
pub fn plan_with_extra(
    command: &str,
    output: &str,
    full_output: &str,
    goal: &str,
    intent: &str,
    extra_omitted: &HashSet<String>,
) -> Plan {
    let original_chars = output.chars().count();
    if !is_test_log(command, output) {
        return untouched(original_chars, "unsupported-log");
    }
    let raw = split_lines(output);
    let mut units = segment(output);
    let anchors = anchor_terms(goal, intent);
    apply_anchors(&mut units, &raw, &anchors);
    let mut extra: HashSet<usize> = HashSet::new();
    for id in extra_omitted {
        let Some(rest) = id.strip_prefix("part_") else {
            continue;
        };
        let Ok(index) = rest.parse::<usize>() else {
            continue;
        };
        if let Some(unit) = units.get(index) {
            if matches!(unit.kind, Kind::Pass | Kind::Output) {
                extra.insert(index);
            }
        }
    }
    if !units.iter().any(omittable_unit) && extra.is_empty() {
        return untouched(original_chars, "no-candidates");
    }
    let (text, omitted_lines, omitted_chars) = render(&units, &raw, output, full_output, &extra);
    if omitted_lines == 0 {
        return untouched(original_chars, "no-candidates");
    }
    let folded_chars = text.chars().count();
    let net_saved_chars = original_chars as i64 - folded_chars as i64;
    let floor = MIN_NET_CHARS.max(original_chars / MIN_NET_SHARE_DENOM);
    if net_saved_chars < floor as i64 {
        return Plan {
            text: None,
            reason: Some("below-floor"),
            omitted_lines,
            omitted_chars,
            original_chars,
            folded_chars,
            net_saved_chars,
        };
    }
    Plan {
        text: Some(text),
        reason: None,
        omitted_lines,
        omitted_chars,
        original_chars,
        folded_chars,
        net_saved_chars,
    }
}

// ---- model-assisted selection (goal-aware test-log admission) ----------------------------------------------------- //

/// A candidate unit the model may additionally omit: one passing-test or captured-output run.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Stable id (`part_<index>`), also used by [`plan_with_extra`].
    pub id: String,
    pub kind: &'static str,
    pub label: String,
    pub lines: usize,
    pub chars: usize,
    /// The clipped text the judge sees.
    pub view: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub candidates: Vec<Candidate>,
    /// Summary and failing-test lines that always stay in the output.
    pub run: String,
}

/// Most questions asked in one judge call (mu uses 24).
pub const MAX_TESTLOG_QUESTIONS: usize = 24;
/// A `not_needed` answer omits the candidate only at or above this probability (mu uses 0.9).
pub const TESTLOG_OMIT_PROBABILITY: f64 = 0.9;
/// Upper bound on the serialized judge state (mu uses 14,000 characters).
pub const TESTLOG_STATE_BUDGET_CHARS: usize = 14_000;

/// An untouched plan with a caller-supplied reason (e.g. the user asked for the full log).
pub fn keep_untouched(output: &str, reason: &'static str) -> Plan {
    untouched(output.chars().count(), reason)
}
const CANDIDATE_VIEW_CHARS: usize = 700;

/// Plan wording that asks for the untouched log: the model arm then leaves the output alone.
pub fn full_log_requested(goal: &str, intent: &str) -> bool {
    let text = format!("{goal}\n{intent}").to_lowercase();
    [
        "verbatim",
        "full log",
        "full output",
        "entire log",
        "entire output",
    ]
    .iter()
    .any(|p| text.contains(p))
        || ["完整日志", "完整输出", "原样"]
            .iter()
            .any(|p| text.contains(p))
}

/// Identifiers and quoted phrases from the goal and intent. A candidate line that mentions one
/// is kept without asking (lexical overlap is evidence no judge has to confirm).
pub fn anchor_terms(goal: &str, intent: &str) -> Vec<String> {
    let text = format!("{goal}\n{intent}");
    let mut terms: Vec<String> = Vec::new();
    let mut add = |raw: &str| {
        let term = raw.trim().to_lowercase();
        let len = term.chars().count();
        if (3..=80).contains(&len) && !terms.contains(&term) {
            terms.push(term);
        }
    };
    for (open, close) in [('`', '`'), ('"', '"'), ('“', '”'), ('‘', '’')] {
        let mut rest = text.as_str();
        while let Some(start) = rest.find(open) {
            let after = &rest[start + open.len_utf8()..];
            let Some(end) = after.find(close) else {
                break;
            };
            add(&after[..end]);
            rest = &after[end + close.len_utf8()..];
        }
    }
    let mut token = String::new();
    for ch in text.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '/' | '_' | '-') {
            token.push(ch);
        } else if !token.is_empty() {
            let t = std::mem::take(&mut token);
            if t.chars().count() >= 4 {
                let has_punct = t.contains('.') || t.contains('/') || t.contains('_');
                let has_digit = t.chars().any(|c| c.is_ascii_digit());
                let camel = t
                    .as_bytes()
                    .windows(2)
                    .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
                if has_punct || has_digit || camel {
                    add(&t);
                }
            }
        }
    }
    terms
}

fn apply_anchors(units: &mut [Item], raw: &[&str], anchors: &[String]) {
    if anchors.is_empty() {
        return;
    }
    let plain: Vec<String> = raw.iter().map(|l| strip_ansi(l).to_lowercase()).collect();
    for unit in units.iter_mut() {
        if matches!(unit.kind, Kind::Protected | Kind::Duplicate) {
            continue;
        }
        let text = plain[unit.start..unit.end].concat();
        if anchors.iter().any(|anchor| text.contains(anchor)) {
            unit.kind = Kind::Protected;
            unit.label.clear();
            unit.source = None;
        }
    }
}

fn summary_run(units: &[Item], raw: &[&str]) -> String {
    let mut lines: Vec<String> = Vec::new();
    for unit in units.iter().filter(|u| u.kind == Kind::Protected) {
        for line in &raw[unit.start..unit.end] {
            let plain = strip_ansi(line);
            let trimmed = plain.trim();
            if (is_summary_line(trimmed)
                || is_pytest_summary(trimmed)
                || is_go_summary(trimmed)
                || is_failed_test_line(trimmed))
                && !lines.iter().any(|l| l == trimmed)
            {
                lines.push(trimmed.to_string());
            }
        }
    }
    lines.truncate(16);
    lines.join("\n")
}

fn candidate_view(text: &str) -> String {
    let plain = strip_ansi(text);
    let chars: Vec<char> = plain.chars().collect();
    if chars.len() <= CANDIDATE_VIEW_CHARS {
        return plain;
    }
    let head_len = CANDIDATE_VIEW_CHARS * 65 / 100;
    let tail_len = CANDIDATE_VIEW_CHARS * 3 / 10;
    let mut head_end = head_len;
    if let Some(pos) = chars[..head_len].iter().rposition(|&c| c == '\n') {
        if pos + 1 >= head_len / 2 {
            head_end = pos + 1;
        }
    }
    let tail_min = chars.len() - tail_len;
    let mut tail_start = tail_min;
    if let Some(pos) = chars[tail_min..].iter().position(|&c| c == '\n') {
        let start = tail_min + pos + 1;
        if chars.len() - start >= tail_len / 2 {
            tail_start = start;
        }
    }
    let hidden = tail_start.saturating_sub(head_end);
    let head: String = chars[..head_end].iter().collect();
    let tail: String = chars[tail_start..].iter().collect();
    format!("{head}… [{hidden} chars not shown] …\n{tail}")
}

/// The state sent to the judge for test-log selection. `selection_state` is shared with
/// [`candidates`] so the budget check measures exactly what will be sent.
pub fn selection_state(
    command: &str,
    goal: &str,
    intent: &str,
    run: &str,
    candidates: &[Candidate],
) -> Value {
    let mut entries = serde_json::Map::new();
    for c in candidates {
        entries.insert(
            c.id.clone(),
            json!({
                "kind": c.kind,
                "label": c.label,
                "lines": c.lines,
                "text": c.view,
            }),
        );
    }
    json!({
        "call": command.chars().take(200).collect::<String>(),
        "goal": goal.chars().take(400).collect::<String>(),
        "intent": intent.chars().take(200).collect::<String>(),
        "run": run,
        "candidates": Value::Object(entries),
    })
}

/// Candidates the model judge may be asked about: passing-test and captured-output units that
/// no anchor from the goal/intent protects. Capped by question count and state budget, in
/// transcript order (the biggest units are kept first when the budget is tight).
pub fn candidates(command: &str, output: &str, goal: &str, intent: &str) -> Selection {
    let raw = split_lines(output);
    let mut units = segment(output);
    let anchors = anchor_terms(goal, intent);
    apply_anchors(&mut units, &raw, &anchors);
    let run = summary_run(&units, &raw);
    let mut all: Vec<(usize, Candidate)> = Vec::new();
    for (index, unit) in units.iter().enumerate() {
        if !matches!(unit.kind, Kind::Pass | Kind::Output) {
            continue;
        }
        let text = raw[unit.start..unit.end].concat();
        let chars = text.chars().count();
        all.push((
            index,
            Candidate {
                id: format!("part_{index}"),
                kind: if unit.kind == Kind::Pass {
                    "pass"
                } else {
                    "output"
                },
                label: unit.label.clone(),
                lines: unit.end - unit.start,
                chars,
                view: candidate_view(&text),
            },
        ));
    }
    if all.is_empty() {
        return Selection {
            candidates: Vec::new(),
            run,
        };
    }
    all.sort_by_key(|(_, candidate)| std::cmp::Reverse(candidate.chars));
    let mut chosen: Vec<(usize, Candidate)> = Vec::new();
    for (index, candidate) in all {
        if chosen.len() >= MAX_TESTLOG_QUESTIONS {
            break;
        }
        let mut trial: Vec<Candidate> = chosen.iter().map(|(_, c)| c.clone()).collect();
        trial.push(candidate.clone());
        let size = serde_json::to_string(&selection_state(command, goal, intent, &run, &trial))
            .map(|s| s.chars().count())
            .unwrap_or(usize::MAX);
        if size > TESTLOG_STATE_BUDGET_CHARS {
            continue;
        }
        chosen.push((index, candidate));
    }
    chosen.sort_by_key(|(index, _)| *index);
    Selection {
        candidates: chosen.into_iter().map(|(_, c)| c).collect(),
        run,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn progress_block(n: usize) -> String {
        (0..n)
            .map(|i| format!("Progress: {}%\n", (i * 5) % 100))
            .collect()
    }

    #[test]
    fn command_recognition_covers_common_runners_only() {
        assert!(is_test_command("cargo test"));
        assert!(is_test_command("cargo test --lib -- tests::foo"));
        assert!(is_test_command("npm test"));
        assert!(is_test_command("npm run test"));
        assert!(is_test_command("pnpm run test -- --watch=false"));
        assert!(is_test_command("npx vitest run"));
        assert!(is_test_command("python -m pytest -q"));
        assert!(is_test_command("./node_modules/.bin/jest"));
        assert!(is_test_command("go test ./..."));
        assert!(is_test_command("node --test test/"));
        assert!(is_test_command("bash test.sh"));
        assert!(!is_test_command("ls -la"));
        assert!(!is_test_command("cargo build"));
        assert!(!is_test_command("git commit -m test"));
        assert!(!is_test_command("cat test"));
    }

    #[test]
    fn command_recognition_requires_command_position() {
        // Real executions, in the shapes the ledger actually contains.
        assert!(is_test_command(
            "cd /home/hatch/workspace/freehand-rs && cargo test --release -j 1 2>&1 | tail -20"
        ));
        assert!(is_test_command(
            "export PATH=/home/hatch/.cargo/bin:$PATH; cd /root/workspace/orbien-latest && cargo --version && cargo test --workspace"
        ));
        assert!(is_test_command(
            "cd x && HOME=/home/hatch PATH=/home/hatch/.cargo/bin:$PATH cargo test --release 2>&1"
        ));
        assert!(is_test_command(
            "cd x && /home/hatch/.cargo/bin/cargo test --bin freehand fold::tests -j 1"
        ));
        assert!(is_test_command("timeout 600 cargo test --release"));
        assert!(is_test_command("timeout -k 5 600 cargo test"));
        assert!(is_test_command("env CARGO_TERM_COLOR=never cargo test"));
        assert!(is_test_command("nohup cargo test > /tmp/t.log 2>&1 &"));
        assert!(is_test_command("cargo +stable test"));
        assert!(is_test_command("cargo nextest run"));
        assert!(is_test_command("bash -c 'cargo test --release'"));
        assert!(is_test_command("uv run pytest -q"));
        assert!(is_test_command(
            "cargo test --release 2>&1 | grep -E '^test result'"
        ));

        // Mentions are not executions: heredoc bodies, quoted strings, and
        // grep/ps/echo arguments flooded the shadow ledger before this.
        assert!(!is_test_command(
            "cat > /tmp/run-checks.sh <<'EOF'\n#!/usr/bin/env bash\ncargo test --release\nEOF"
        ));
        assert!(!is_test_command(
            "cd x && python3 - <<'PY'\ns = open('review.md').read()\ns = s.replace('- `cargo test --workspace -j 2`', '- done')\nPY"
        ));
        assert!(!is_test_command(
            "ps -eo pid,args | grep -E 'cargo test|rustc --crate-name'"
        ));
        assert!(!is_test_command(
            "sleep 20; printf '%s\\n' '--- test process ---'; ps -p 98104 -o pid,cmd"
        ));
        assert!(!is_test_command(
            "cd orbien-review-latest; rg -n 'cargo|test|pnpm|clippy' .github/workflows/test-job.yml; cat tests/e2e/run_all.sh"
        ));
        assert!(!is_test_command("echo cargo test"));
        assert!(!is_test_command(": npm test"));
        assert!(!is_test_command("grep -rn \"cargo test\" review/"));
        assert!(!is_test_command("cargo --version && rustc --version"));
        assert!(!is_test_command(
            "cat > review.md <<'EOF'\n# Review\n- `cargo test --workspace -j 2` passed\nEOF"
        ));
        // A real run after a heredoc still counts.
        assert!(is_test_command(
            "cat > /tmp/notes.md <<'EOF'\ncargo test mentioned here\nEOF\ncargo test --release"
        ));
    }

    #[test]
    fn output_recognition_requires_a_runner_summary() {
        let cargo_ok = "running 2 tests\ntest result: ok. 2 passed; 0 failed; 0 ignored\n";
        assert!(is_test_log("cargo test", cargo_ok));
        assert!(is_test_log(
            "npm test",
            "PASS src/a.test.js\nTests:       2 passed, 2 total\n"
        ));
        assert!(is_test_log(
            "pytest -q",
            "....\n=== 4 passed in 0.12s ===\n"
        ));
        assert!(is_test_log(
            "go test ./...",
            "ok  \texample.com/pkg\t0.01s\n"
        ));
        assert!(!is_test_log("ls", cargo_ok));
        assert!(!is_test_log("cargo test", "hello world\n"));
        // ANSI codes around the summary still count.
        assert!(is_test_log(
            "cargo test",
            "\x1b[32mtest result: ok. 2 passed; 0 failed\x1b[0m\n"
        ));
    }

    #[test]
    fn full_cargo_run_folds_passing_tests_and_keeps_the_failure() {
        let mut output = String::from(
            "    Finished `release` profile [optimized] target(s) in 6.74s\n     Running unittests src/main.rs\n\nrunning 559 tests\n",
        );
        for i in 0..558 {
            output.push_str(&format!("test module::case_{i} ... ok\n"));
        }
        output.push_str("test module::broken ... FAILED\n\nfailures:\n\n---- module::broken stdout ----\nassertion failed: left == right\n\nfailures:\n    module::broken\n\ntest result: FAILED. 558 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 46.58s\n");
        let result = plan("cargo test --release", &output, "/tmp/out/t001_c1.txt");
        let folded = result
            .text
            .as_ref()
            .expect("a full cargo run should fold its passing tests");
        assert!(result.net_saved_chars > 10_000, "{result:?}");
        assert!(
            folded.contains("test module::broken ... FAILED"),
            "{folded}"
        );
        assert!(folded.contains("assertion failed: left == right"));
        assert!(folded.contains("test result: FAILED. 558 passed; 1 failed"));
        assert!(!folded.contains("case_100 ... ok"), "{folded}");
    }

    fn cargo_compile_block(n: usize) -> String {
        let mut s = String::from("    Updating `tuna` index\n Downloading crates ...\n");
        for i in 0..n {
            s.push_str(&format!("  Downloaded crate-{i} v1.0.{i}\n"));
            s.push_str(&format!("   Compiling crate-{i} v1.0.{i}\n"));
        }
        s
    }

    #[test]
    fn cargo_build_progress_folds_and_signal_lines_survive() {
        let mut output = cargo_compile_block(60);
        output.push_str("    Blocking waiting for file lock on build directory\n");
        output.push_str("    Finished `release` profile [optimized] target(s) in 1m 02s\n");
        output.push_str("     Running unittests src/main.rs (target/release/deps/freehand-abc)\n\nrunning 2 tests\ntest a::one ... ok\ntest a::two ... ok\n\ntest result: ok. 2 passed; 0 failed; 0 ignored; finished in 0.01s\n");
        let result = plan("cargo test --release", &output, "/tmp/out/t001_c1.txt");
        let folded = result
            .text
            .as_ref()
            .expect("cargo build progress should fold");
        assert!(result.net_saved_chars > 3_000, "{result:?}");
        assert!(
            folded.contains("[test-log: omitted 122 lines: cargo build progress]"),
            "{folded}"
        );
        assert!(!folded.contains("Compiling crate-30"), "{folded}");
        assert!(
            folded.contains("Blocking waiting for file lock"),
            "{folded}"
        );
        assert!(folded.contains("Finished `release` profile"), "{folded}");
        assert!(folded.contains("Running unittests src/main.rs"), "{folded}");
        assert!(folded.contains("test result: ok. 2 passed"), "{folded}");
    }

    #[test]
    fn summary_less_cargo_compile_log_is_recognized_and_folds() {
        // A cargo test killed during the build: no summary line ever arrives.
        let mut output = cargo_compile_block(80);
        output.push_str("error[E0308]: mismatched types\n  --> src/main.rs:10:5\nerror: could not compile `freehand` (bin \"freehand\") due to 1 previous error\n");
        assert!(is_test_log("cargo test --release", &output));
        let result = plan("cargo test --release", &output, "/tmp/out/t001_c1.txt");
        let folded = result
            .text
            .as_ref()
            .expect("compile progress should fold without a summary");
        assert!(
            folded.contains("error[E0308]: mismatched types"),
            "{folded}"
        );
        assert!(
            folded.contains("error: could not compile `freehand`"),
            "{folded}"
        );
        assert!(!folded.contains("Compiling crate-40"), "{folded}");
        // A handful of progress lines is not a log, and lookalikes never count.
        assert!(!is_test_log("cargo test", &cargo_compile_block(2)));
        assert!(!is_cargo_progress_line("Compiling the report now"));
        assert!(!is_cargo_progress_line("Downloaded the file v2"));
        assert!(!is_cargo_progress_line(
            "Finished `release` profile [optimized] target(s) in 6.74s"
        ));
        assert!(!is_cargo_progress_line(
            "Blocking waiting for file lock on build directory"
        ));
        assert!(is_cargo_progress_line(
            "Compiling freehand v0.1.6 (/home/x)"
        ));
        assert!(is_cargo_progress_line("Checking tokio-macros v2.7.2"));
        assert!(is_cargo_progress_line("Updating crates.io index"));
    }

    #[test]
    fn progress_and_repeated_notices_fold_while_summary_survives() {
        let output = format!(
            "{}{}warning: unused variable\nwarning: unused variable\nwarning: unused variable\nTests:       3 passed, 3 total\nTime:        1.2 s\n",
            progress_block(40),
            ""
        );
        let result = plan("npm test", &output, "/tmp/out/t001_c1.txt");
        let folded = result
            .text
            .as_ref()
            .expect("progress and repeated notices should fold");
        assert!(result.net_saved_chars >= 300, "{result:?}");
        assert!(folded.contains("[test-log: omitted"), "{folded}");
        assert!(folded.contains("Tests:       3 passed, 3 total"));
        assert!(folded.contains("Time:        1.2 s"));
        assert!(!folded.contains("partial"));
        assert!(folded.ends_with('\n'));
        assert!(folded.contains("full output: /tmp/out/t001_c1.txt"));
    }

    #[test]
    fn failure_section_and_failures_are_protected_to_the_end() {
        let mut output = String::from("PASS src/a.test.js\nTests: 1 failed, 1 passed\n");
        output.push_str("⎯⎯ Failed Tests 1 ⎯⎯\n");
        output.push_str("FAIL src/a.test.js > works\n");
        for i in 0..30 {
            output.push_str(&format!("Progress: {i}%\n"));
        }
        output.push_str("AssertionError: expected 1 to be 2\n");
        let plan = plan("npx jest", &output, "/tmp/o.txt");
        assert!(plan.text.is_none(), "{plan:?}");
        assert_eq!(plan.reason, Some("no-candidates"));
    }

    #[test]
    fn duplicate_protected_run_is_replaced_by_a_back_reference() {
        // A ten-line diff printed under two failing tests: the second copy is a duplicate.
        let diff: Vec<String> = (0..10)
            .map(|i| format!("  - expected line {i}\n"))
            .collect();
        let mut output = String::from("Tests: 2 failed, 0 passed\n");
        output.push_str("× fails one\n");
        output.extend(diff.iter().cloned());
        output.push_str("× fails two\n");
        output.extend(diff.iter().cloned());
        output.push_str("Test Suites: 1 failed\n");
        // pad with repeated progress so the net saving clears the floor
        output.push_str(&progress_block(40));
        let result = plan("npm test", &output, "/tmp/o.txt");
        let folded = result.text.as_ref().expect("duplicate run should fold");
        assert!(
            folded.contains("identical to lines 3-12 of the full output, kept above"),
            "{folded}"
        );
        // the kept copy is intact
        assert!(folded.contains("  - expected line 0\n  - expected line 1\n"));
        assert!(folded.contains("  - expected line 9\n"));
        // only one copy of the diff remains in the folded text
        assert_eq!(folded.matches("expected line 0").count(), 1);
        assert!(result.omitted_lines >= 10, "{result:?}");
    }

    #[test]
    fn kept_bytes_and_crlf_are_preserved() {
        let mut output = String::from("Tests: 2 passed, 2 total\r\n");
        for i in 0..40 {
            output.push_str(&format!("Progress: {i}%\r\n"));
        }
        output.push_str("PASS a.test.js\r\n");
        let result = plan("npm test", &output, "/tmp/o.txt");
        let folded = result.text.as_ref().expect("should fold");
        assert!(folded.contains("PASS a.test.js\r\n"), "{folded:?}");
        assert!(folded.contains("Tests: 2 passed, 2 total\r\n"));
        assert!(
            folded.contains("]\r\n"),
            "markers use the log's line ending"
        );
        assert!(!folded.contains("\n\n"));
    }

    #[test]
    fn small_logs_stay_untouched() {
        let output = "Progress: 10%\nTests: 1 passed\n";
        let result = plan("npm test", output, "/tmp/o.txt");
        assert!(result.text.is_none());
        let output = "Tests: 1 passed\n";
        assert_eq!(plan("npm test", output, "/tmp/o.txt").text, None);
        assert_eq!(
            plan("ls", output, "/tmp/o.txt").reason,
            Some("unsupported-log")
        );
    }

    #[test]
    fn slow_passing_tests_are_never_candidates() {
        let mut output = String::new();
        for i in 0..40 {
            output.push_str(&format!("✓ test {i} (412ms)\n"));
        }
        output.push_str("Tests: 40 passed\n");
        let result = plan("npx vitest run", &output, "/tmp/o.txt");
        // Passing lines are not omitted by the rules arm at all, and these are protected as slow.
        assert!(result.text.is_none(), "{result:?}");
    }

    #[test]
    fn full_log_requests_and_anchor_terms_are_recognized() {
        assert!(full_log_requested("Show me the full output", "run tests"));
        assert!(full_log_requested("请给我完整日志", "run tests"));
        assert!(full_log_requested("verbatim please", "run tests"));
        assert!(!full_log_requested("Fix the parser", "run tests"));
        let terms = anchor_terms(
            "Fix `parser.rs` handling of camelCase and v2.endpoint",
            "run `billing.test.js`",
        );
        assert!(terms.contains(&"parser.rs".to_string()), "{terms:?}");
        assert!(terms.contains(&"billing.test.js".to_string()), "{terms:?}");
        assert!(terms.contains(&"camelcase".to_string()), "{terms:?}");
        assert!(terms.contains(&"v2.endpoint".to_string()), "{terms:?}");
        assert!(
            !terms.contains(&"fix".to_string()),
            "plain words stay out: {terms:?}"
        );
    }

    #[test]
    fn model_candidates_skip_anchored_pass_lines_and_plan_with_extra_omits_only_chosen() {
        let mut output = String::new();
        for i in 0..12 {
            output.push_str(&format!("✓ renders layout case {i} in parser.rs (12ms)\n"));
        }
        // A blank line keeps the two passing runs from merging into one unit.
        output.push('\n');
        for i in 0..12 {
            output.push_str(&format!(
                "✓ renders unrelated panel case {i} elsewhere (15ms)\n"
            ));
        }
        output.push_str("Tests: 24 passed, 24 total\n");
        let selection = candidates(
            "npx vitest run",
            &output,
            "Fix `parser.rs` regression",
            "run the test suite",
        );
        assert!(!selection.candidates.is_empty(), "{selection:?}");
        assert!(
            selection
                .candidates
                .iter()
                .all(|c| c.kind == "pass" && !c.view.contains("parser.rs")),
            "anchored pass lines are protected: {:?}",
            selection.candidates
        );
        assert!(selection.run.contains("Tests: 24 passed, 24 total"));
        assert!(selection
            .candidates
            .iter()
            .all(|c| c.id.starts_with("part_")));

        // Protected, unknown and out-of-range ids are ignored by plan_with_extra.
        let bad: HashSet<String> = ["part_0", "part_999", "bogus"]
            .into_iter()
            .map(String::from)
            .collect();
        let no_extra = plan_with_extra(
            "npx vitest run",
            &output,
            "/tmp/o.txt",
            "Fix `parser.rs` regression",
            "run the test suite",
            &bad,
        );
        assert!(no_extra.text.is_none(), "{no_extra:?}");

        let omitted: HashSet<String> = selection.candidates.iter().map(|c| c.id.clone()).collect();
        let folded = plan_with_extra(
            "npx vitest run",
            &output,
            "/tmp/o.txt",
            "Fix `parser.rs` regression",
            "run the test suite",
            &omitted,
        );
        assert!(folded.text.is_some(), "{folded:?}");
        assert!(folded.net_saved_chars > 300, "{folded:?}");
        let text = folded.text.unwrap();
        assert!(!text.contains("unrelated panel case"), "{text}");
        assert!(
            text.contains("renders layout case"),
            "anchored lines stay: {text}"
        );
        assert!(text.contains("parser.rs"), "anchored lines stay: {text}");
        assert!(text.contains("Tests: 24 passed, 24 total"), "{text}");
        assert!(text.contains("[test-log: omitted"), "{text}");
    }
}
