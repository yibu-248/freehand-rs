//! MCP servers, reached from the command line: `freehand mcp tools <server>`,
//! `freehand mcp call <server> <tool>`. Parity port of `mcp.py`.
//!
//! Freehand gives the model one tool, bash, and that does not change here. A session whose
//! person has set up MCP servers is told their names and these two commands in its first
//! message; the model lists a server's tools when it wants them and calls one like any other
//! command. No tool schema is in the context until the model asks for it.
//!
//! Servers are named under "mcp_servers" in ~/.freehand/config.json. A server with "command"
//! is started for each call and spoken to over its standard input and output (or kept alive
//! behind a Unix socket when it opts into "persistent"); one with "url" is spoken to over
//! HTTP (the streamable HTTP transport: a POST per message, answered as JSON or as an event
//! stream). `${NAME}` in env and headers is taken from the environment, so no secret has to
//! be in the file. A repository cannot add servers: like every setting, they are the
//! person's own.
//!
//! This client asks for tools and nothing else: a server's own requests (sampling, roots,
//! elicitation) are answered "not supported".
//!
//! Like the original, this is a synchronous, thread-based client (the Python original is
//! stdlib threads + queues); the one async piece, the HTTP POST, runs on a small tokio
//! runtime owned by the transport, as reqwest has no blocking build here.

use std::collections::{HashSet, VecDeque};
#[cfg(unix)]
use std::io::Read;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio as ProcStdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::agent::VERSION;
use crate::auth;

pub const PROTOCOL: &str = "2025-06-18";
pub const TIMEOUT_S: f64 = 120.0;
pub const DAEMON_IDLE_S: f64 = 300.0;

/// What went wrong with a server, in words for whoever ran the command (mcp.McpError).
#[derive(Debug, Clone)]
pub struct McpError(pub String);

impl std::fmt::Display for McpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for McpError {}

pub type McpResult<T> = Result<T, McpError>;

fn err<T>(message: impl Into<String>) -> McpResult<T> {
    Err(McpError(message.into()))
}

/// Python truthiness for a JSON value.
pub(crate) fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// Python `str(value)` for the JSON shapes config files hold; a missing value is "None"
/// only where the caller wants that (see `py_str_or`).
pub(crate) fn py_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(Value::Number(n)) => n.to_string(),
        Some(other) => other.to_string(),
    }
}

/// Python `str(value or "")`: falsy becomes empty.
fn py_str_or_empty(v: Option<&Value>) -> String {
    if truthy(v) {
        py_str(v)
    } else {
        String::new()
    }
}

/// Python float formatting for the `%g` in timeout messages ("0.5", "120", "2").
pub(crate) fn fmt_g(x: f64) -> String {
    if x == x.trunc() && x.abs() < 1e16 {
        format!("{}", x as i64)
    } else {
        let s = format!("{x:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// `json.dumps(value)` with Python's default separators; `ensure_ascii` as in the original
/// call sites, keys optionally sorted (the socket-path signature).
pub(crate) fn py_json_dumps(v: &Value, ensure_ascii: bool, sort_keys: bool) -> String {
    let mut out = String::new();
    dump_into(v, ensure_ascii, sort_keys, None, 0, &mut out);
    out
}

/// `json.dumps(value, ensure_ascii=False, indent=1)`: one-space indent, Python separators.
pub fn json_pretty1(v: &Value) -> String {
    let mut out = String::new();
    dump_into(v, false, false, Some(1), 0, &mut out);
    out
}

fn dump_into(
    v: &Value,
    ensure_ascii: bool,
    sort_keys: bool,
    indent: Option<usize>,
    depth: usize,
    out: &mut String,
) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => dump_string(s, ensure_ascii, out),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Some(step) = indent {
                    out.push('\n');
                    out.push_str(&" ".repeat(step * (depth + 1)));
                } else if i > 0 {
                    out.push(' ');
                }
                dump_into(item, ensure_ascii, sort_keys, indent, depth + 1, out);
            }
            if let Some(step) = indent {
                out.push('\n');
                out.push_str(&" ".repeat(step * depth));
            }
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            if sort_keys {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (i, (k, value)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Some(step) = indent {
                    out.push('\n');
                    out.push_str(&" ".repeat(step * (depth + 1)));
                } else if i > 0 {
                    out.push(' ');
                }
                dump_string(k, ensure_ascii, out);
                out.push_str(": ");
                dump_into(value, ensure_ascii, sort_keys, indent, depth + 1, out);
            }
            if let Some(step) = indent {
                out.push('\n');
                out.push_str(&" ".repeat(step * depth));
            }
            out.push('}');
        }
    }
}

fn dump_string(s: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ensure_ascii && (c as u32) > 0x7e => {
                let n = c as u32;
                if n > 0xffff {
                    let v = n - 0x10000;
                    out.push_str(&format!(
                        "\\u{:04x}\\u{:04x}",
                        0xd800 + (v >> 10),
                        0xdc00 + (v & 0x3ff)
                    ));
                } else {
                    out.push_str(&format!("\\u{n:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `${NAME}` from the environment; a name that is not set becomes nothing.
pub fn expand(value: &Value) -> String {
    expand_str(&py_str(Some(value)))
}

fn expand_str(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < text.len() {
        if bytes[i] == b'$' && i + 1 < text.len() && bytes[i + 1] == b'{' {
            let start = i + 2;
            let mut j = start;
            while j < text.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            let name = &text[start..j];
            let valid = !name.is_empty()
                && (name.as_bytes()[0].is_ascii_alphabetic() || name.as_bytes()[0] == b'_')
                && j < text.len()
                && bytes[j] == b'}';
            if valid {
                out.push_str(&std::env::var(name).unwrap_or_default());
                i = j + 1;
                continue;
            }
        }
        let ch_len = text[i..].chars().next().map_or(1, |c| c.len_utf8());
        out.push_str(&text[i..i + ch_len]);
        i += ch_len;
    }
    out
}

/// The configured servers that name a command or a URL, in settings order.
pub fn servers(settings: &Map<String, Value>) -> Vec<(String, Map<String, Value>)> {
    match settings.get("mcp_servers").and_then(Value::as_object) {
        Some(found) => found
            .iter()
            .filter_map(|(name, spec)| {
                let spec = spec.as_object()?;
                if truthy(spec.get("command")) || truthy(spec.get("url")) {
                    Some((name.clone(), spec.clone()))
                } else {
                    None
                }
            })
            .collect(),
        None => Vec::new(),
    }
}

pub fn describe(spec: &Map<String, Value>) -> String {
    if truthy(spec.get("url")) {
        return py_str(spec.get("url"));
    }
    let mut parts = vec![py_str(spec.get("command"))];
    if let Some(args) = spec.get("args").and_then(Value::as_array) {
        parts.extend(args.iter().map(|a| py_str(Some(a))));
    }
    parts.join(" ")
}

/// What a session's first message says about the servers: their names, and how bash
/// reaches them.
pub fn note(names: &[String], command: &str) -> String {
    format!(
        "<mcp_servers>\nMCP servers the person has set up, reached from bash: \
         `{command} tools <server>` lists a server's tools, `{command} tools <server> <tool>` shows one with its \
         input schema, and `{command} call <server> <tool> '<JSON arguments>'` calls it.\n{}\n</mcp_servers>",
        names
            .iter()
            .map(|n| format!("- {n}"))
            .collect::<Vec<_>>()
            .join("\n")
    )
}

/// Context note for ACP sessions whose connected MCP servers are exposed as structured
/// provider functions. The regular shell-oriented note remains for CLI-only sessions.
pub fn native_note(names: &[String]) -> String {
    format!(
        "<mcp_servers>\nConnected MCP servers are available as structured tools. Use `mcp_tools` to list a server's tools, then `mcp_call` with a JSON arguments object; do not route MCP calls through bash.\n{}\n</mcp_servers>",
        names
            .iter()
            .map(|name| format!("- {name}"))
            .collect::<Vec<_>>()
            .join("\n")
    )
}

/// A tool's result as text: its text parts, and for anything else (an image, a resource)
/// where it was saved or what it is.
pub fn result_text(result: &Map<String, Value>, save_dir: Option<&Path>) -> String {
    let mut out: Vec<String> = Vec::new();
    if let Some(content) = result.get("content").and_then(Value::as_array) {
        for part in content {
            let Some(part) = part.as_object() else {
                continue;
            };
            let kind = part.get("type").and_then(Value::as_str);
            match kind {
                Some("text") => out.push(py_str_or_empty(
                    part.get("text").filter(|_| part.contains_key("text")),
                )),
                Some(kind @ ("image" | "audio")) if truthy(part.get("data")) => {
                    let mime = part
                        .get("mimeType")
                        .filter(|v| truthy(Some(v)))
                        .map(|v| py_str(Some(v)))
                        .unwrap_or_else(|| "application/octet-stream".to_string());
                    let subtype = mime.split_once('/').map_or(mime.as_str(), |(_, s)| s);
                    let raw_ext = subtype
                        .split('+')
                        .next()
                        .unwrap_or_default()
                        .split(';')
                        .next()
                        .unwrap_or_default()
                        .trim()
                        .to_lowercase();
                    let ext = if !raw_ext.is_empty()
                        && raw_ext.len() <= 10
                        && raw_ext
                            .bytes()
                            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
                    {
                        raw_ext
                    } else {
                        "bin".to_string()
                    };
                    let folder = match save_dir {
                        Some(dir) => dir.to_path_buf(),
                        None => mkdtemp("freehand-mcp-"),
                    };
                    let path = folder.join(format!("{kind}-{}.{ext}", out.len() + 1));
                    let data = py_str(part.get("data"));
                    let saved = base64::engine::general_purpose::STANDARD
                        .decode(data.trim())
                        .map_err(|e| e.to_string())
                        .and_then(|bytes| std::fs::write(&path, bytes).map_err(|e| e.to_string()));
                    match saved {
                        Ok(()) => {
                            out.push(format!("[{kind} ({mime}) saved to {}]", path.display()))
                        }
                        Err(e) => out.push(format!("[{kind} ({mime}) could not be saved: {e}]")),
                    }
                }
                Some("resource") if part.get("resource").is_some_and(Value::is_object) => {
                    let res = part["resource"].as_object().unwrap();
                    match res.get("text") {
                        Some(text) if !text.is_null() => out.push(py_str(Some(text))),
                        _ => out.push(format!("[resource {}]", py_str(res.get("uri")))),
                    }
                }
                Some("resource_link") => {
                    out.push(format!("[resource {}]", py_str(part.get("uri"))))
                }
                _ => out.push(py_json_dumps(&Value::Object(part.clone()), false, false)),
            }
        }
    }
    if out.is_empty() {
        if let Some(structured) = result.get("structuredContent") {
            if !structured.is_null() {
                out.push(json_pretty1(structured));
            }
        }
    }
    out.join("\n")
}

fn mkdtemp(prefix: &str) -> PathBuf {
    for n in 0..1000 {
        let path = std::env::temp_dir().join(format!(
            "{prefix}{}-{}-{n}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default()
        ));
        if std::fs::create_dir(&path).is_ok() {
            return path;
        }
    }
    std::env::temp_dir()
}

// ---- transports ------------------------------------------------------------------------------------------- //

pub trait Transport: Send {
    fn send(&mut self, message: &Map<String, Value>) -> McpResult<()>;
    fn receive(&mut self, timeout: f64) -> McpResult<Map<String, Value>>;
    fn close(&mut self);
    fn alive(&mut self) -> bool {
        true
    }
    /// Http only: the negotiated protocol version, sent on every later POST.
    fn set_version(&mut self, _version: String) {}
}

/// A server started as a process: one JSON message per line, in and out.
pub struct Stdio {
    proc: Mutex<Child>,
    stdin: Mutex<Option<ChildStdin>>,
    inbox: Receiver<Option<Map<String, Value>>>,
    errors: Arc<Mutex<VecDeque<String>>>,
    broken: Arc<AtomicBool>,
    eof: bool,
}

impl Stdio {
    pub fn new(spec: &Map<String, Value>) -> McpResult<Self> {
        let literal = truthy(spec.get("_literal"));
        let value = |v: &Value| {
            if literal {
                py_str(Some(v))
            } else {
                expand(v)
            }
        };
        let mut argv = vec![py_str(spec.get("command"))];
        if let Some(args) = spec.get("args").and_then(Value::as_array) {
            argv.extend(args.iter().map(|a| py_str(Some(a))));
        }
        // Windows starts only .exe files by bare name; npx/codex are .cmd files.
        let argv = crate::osutil::resolve_command(&argv);
        let mut command = Command::new(&argv[0]);
        crate::osutil::no_window(&mut command);
        command
            .args(&argv[1..])
            .stdin(ProcStdio::piped())
            .stdout(ProcStdio::piped())
            .stderr(ProcStdio::piped());
        if let Some(env) = spec.get("env").and_then(Value::as_object) {
            for (k, v) in env {
                command.env(k, value(v));
            }
        }
        if let Some(cwd) = spec.get("cwd").filter(|v| truthy(Some(v))) {
            command.current_dir(py_str(Some(cwd)));
        }
        let mut proc = command.spawn().map_err(|exc| {
            McpError(format!(
                "could not start `{}` ({})",
                argv.join(" "),
                os_error_text(&exc)
            ))
        })?;
        let stdin = proc.stdin.take();
        let stdout = proc.stdout.take().expect("piped stdout");
        let stderr = proc.stderr.take().expect("piped stderr");
        let errors: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
        let broken = Arc::new(AtomicBool::new(false));
        let (tx, inbox) = std::sync::mpsc::channel();
        {
            let errors = Arc::clone(&errors);
            let broken = Arc::clone(&broken);
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stdout);
                loop {
                    let mut raw = Vec::new();
                    match reader.read_until(b'\n', &mut raw) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                    let line = String::from_utf8_lossy(&raw).trim().to_string();
                    if line.is_empty() {
                        continue;
                    }
                    match serde_json::from_str::<Value>(&line) {
                        Ok(Value::Object(message)) => {
                            if tx.send(Some(message)).is_err() {
                                return;
                            }
                        }
                        // a server that prints something else on stdout: not a message
                        _ => push_error(&errors, line),
                    }
                }
                broken.store(true, Ordering::SeqCst);
                let _ = tx.send(None);
            });
        }
        {
            let errors = Arc::clone(&errors);
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stderr);
                loop {
                    let mut raw = Vec::new();
                    match reader.read_until(b'\n', &mut raw) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                    let line = String::from_utf8_lossy(&raw)
                        .trim_end_matches(['\r', '\n'])
                        .to_string();
                    push_error(&errors, line);
                }
            });
        }
        Ok(Stdio {
            proc: Mutex::new(proc),
            stdin: Mutex::new(stdin),
            inbox,
            errors,
            broken,
            eof: false,
        })
    }

    fn said(&self) -> String {
        let tail = self
            .errors
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        let tail = tail.trim();
        if tail.is_empty() {
            String::new()
        } else {
            let cut: String = tail
                .chars()
                .skip(tail.chars().count().saturating_sub(2000))
                .collect();
            format!("; it said:\n{cut}")
        }
    }

    fn poll(&self) -> Option<i32> {
        let mut proc = self.proc.lock().unwrap_or_else(|e| e.into_inner());
        match proc.try_wait() {
            Ok(Some(status)) => Some(exit_status_code(&status)),
            _ => None,
        }
    }
}

fn push_error(errors: &Arc<Mutex<VecDeque<String>>>, line: String) {
    let mut errors = errors.lock().unwrap_or_else(|e| e.into_inner());
    if errors.len() >= 40 {
        errors.pop_front();
    }
    errors.push_back(line);
}

#[cfg(unix)]
fn exit_status_code(status: &std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    status
        .code()
        .unwrap_or_else(|| -status.signal().unwrap_or(0))
}

#[cfg(not(unix))]
fn exit_status_code(status: &std::process::ExitStatus) -> i32 {
    status.code().unwrap_or(-1)
}

/// Python's `exc.strerror`: the OS message without Rust's " (os error N)" suffix.
pub(crate) fn os_error_text(exc: &std::io::Error) -> String {
    let text = exc.to_string();
    match text.rfind(" (os error ") {
        Some(at) if text.ends_with(')') => text[..at].to_string(),
        _ => text,
    }
}

impl Transport for Stdio {
    fn send(&mut self, message: &Map<String, Value>) -> McpResult<()> {
        let line = format!(
            "{}\n",
            py_json_dumps(&Value::Object(message.clone()), true, false)
        );
        let mut stdin = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
        let result = match stdin.as_mut() {
            Some(pipe) => pipe.write_all(line.as_bytes()).and_then(|()| pipe.flush()),
            None => Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "closed",
            )),
        };
        if result.is_err() {
            self.broken.store(true, Ordering::SeqCst);
            return err(format!("the server stopped{}", self.said()));
        }
        Ok(())
    }

    fn receive(&mut self, timeout: f64) -> McpResult<Map<String, Value>> {
        if !self.eof {
            match self
                .inbox
                .recv_timeout(Duration::from_secs_f64(timeout.max(0.0)))
            {
                Ok(Some(message)) => return Ok(message),
                Ok(None) => self.eof = true,
                Err(RecvTimeoutError::Timeout) => {
                    return err(format!(
                        "no answer from the server in {} seconds{}",
                        fmt_g(timeout),
                        self.said()
                    ));
                }
                Err(RecvTimeoutError::Disconnected) => self.eof = true,
            }
        }
        // The output closed: give the process a moment to be reaped so the message can
        // say how it ended; a process that lives on with its stdout closed is its own case.
        let deadline = Instant::now() + Duration::from_secs_f64(timeout.clamp(0.0, 0.1));
        loop {
            if let Some(code) = self.poll() {
                // stderr may still be draining; the original reads what has arrived.
                std::thread::sleep(Duration::from_millis(10));
                return err(format!(
                    "the server stopped (exit status {code}){}",
                    self.said()
                ));
            }
            if Instant::now() >= deadline {
                return err(format!(
                    "the server closed its output before replying{}",
                    self.said()
                ));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn close(&mut self) {
        {
            let mut stdin = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
            *stdin = None;
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if self.poll().is_some() {
                return;
            }
            if Instant::now() >= deadline {
                let mut proc = self.proc.lock().unwrap_or_else(|e| e.into_inner());
                crate::osutil::kill_tree(&mut proc, false);
                let _ = proc.wait();
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn alive(&mut self) -> bool {
        self.poll().is_none() && !self.broken.load(Ordering::SeqCst)
    }
}

/// A server at a URL: each message is a POST; its answer is one JSON message, or an event
/// stream of them.
pub struct Http {
    url: String,
    headers: Vec<(String, String)>,
    session: Option<String>,
    version: Option<String>,
    inbox: VecDeque<Map<String, Value>>,
    pub timeout: f64,
    runtime: tokio::runtime::Runtime,
}

impl Http {
    pub fn new(spec: &Map<String, Value>) -> Self {
        let literal = truthy(spec.get("_literal"));
        let headers = spec
            .get("headers")
            .and_then(Value::as_object)
            .map(|headers| {
                headers
                    .iter()
                    .map(|(k, v)| (k.clone(), if literal { py_str(Some(v)) } else { expand(v) }))
                    .collect()
            })
            .unwrap_or_default();
        Http {
            url: py_str(spec.get("url")),
            headers,
            session: None,
            version: None,
            inbox: VecDeque::new(),
            timeout: TIMEOUT_S,
            runtime: tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio runtime"),
        }
    }

    fn take(&mut self, text: &str) {
        let Ok(parsed) = serde_json::from_str::<Value>(text) else {
            return;
        };
        match parsed {
            Value::Array(items) => {
                for item in items {
                    if let Value::Object(message) = item {
                        self.inbox.push_back(message);
                    }
                }
            }
            Value::Object(message) => self.inbox.push_back(message),
            _ => {}
        }
    }
}

impl Transport for Http {
    fn send(&mut self, message: &Map<String, Value>) -> McpResult<()> {
        let mut headers: Vec<(String, String)> = vec![
            ("Content-Type".into(), "application/json".into()),
            (
                "Accept".into(),
                "application/json, text/event-stream".into(),
            ),
            ("User-Agent".into(), format!("freehand/{VERSION}")),
        ];
        headers.extend(self.headers.iter().cloned());
        if let Some(session) = &self.session {
            headers.push(("Mcp-Session-Id".into(), session.clone()));
        }
        if let Some(version) = &self.version {
            headers.push(("MCP-Protocol-Version".into(), version.clone()));
        }
        let wanted = if message.contains_key("method") {
            message.get("id").cloned()
        } else {
            None
        };
        let body = py_json_dumps(&Value::Object(message.clone()), true, false);
        let url = self.url.clone();
        let timeout = self.timeout;
        // The reply is gathered as (session header, [(kind, text)...]) events so the
        // borrow of self stays out of the async block; SSE events are cut as they arrive
        // and the stream is dropped once the wanted reply is in, exactly as the original
        // breaks out of its read loop.
        enum Gathered {
            Reply(Option<String>, Vec<String>),
            Redirect(u16, Option<String>),
            HttpError(u16, String),
            Failed(String),
        }
        let gathered = self.runtime.block_on(async {
            // Redirects are not followed: the configured headers are for this address only.
            let mut builder = reqwest::Client::builder()
                .user_agent(crate::auth::USER_AGENT)
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs_f64(timeout.max(0.001)));
            if is_loopback_url(&url) {
                // A local server never goes through a proxy (urllib honours NO_PROXY
                // for it; reqwest's env-proxy reading does not always).
                builder = builder.no_proxy();
            }
            let client = match builder.build() {
                Ok(client) => client,
                Err(e) => return Gathered::Failed(e.to_string()),
            };
            let mut request = client.post(&url).body(body);
            for (name, value) in &headers {
                request = request.header(name.as_str(), value.as_str());
            }
            let mut resp = match request.send().await {
                Ok(resp) => resp,
                Err(e) => return Gathered::Failed(reach_reason(&e)),
            };
            let session = resp
                .headers()
                .get("Mcp-Session-Id")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            if matches!(resp.status().as_u16(), 301 | 302 | 303 | 307 | 308) {
                let code = resp.status().as_u16();
                let location = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                return Gathered::Redirect(code, location);
            }
            if resp.status().is_client_error() || resp.status().is_server_error() {
                let code = resp.status().as_u16();
                let detail = resp.text().await.unwrap_or_default();
                return Gathered::HttpError(code, detail);
            }
            let kind = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .split(';')
                .next()
                .unwrap_or_default()
                .trim()
                .to_string();
            if kind != "text/event-stream" {
                return match resp.text().await {
                    Ok(text) if !text.trim().is_empty() => Gathered::Reply(session, vec![text]),
                    Ok(_) => Gathered::Reply(session, Vec::new()),
                    Err(e) => Gathered::Failed(reach_reason(&e)),
                };
            }
            let mut events: Vec<String> = Vec::new();
            let mut data: Vec<String> = Vec::new();
            let mut pending: Vec<u8> = Vec::new();
            let mut seen: Vec<Map<String, Value>> = Vec::new();
            'stream: loop {
                let chunk = match resp.chunk().await {
                    Ok(Some(chunk)) => chunk,
                    Ok(None) => break,
                    Err(e) => return Gathered::Failed(reach_reason(&e)),
                };
                pending.extend_from_slice(&chunk);
                while let Some(at) = pending.iter().position(|b| *b == b'\n') {
                    let raw: Vec<u8> = pending.drain(..=at).collect();
                    let line = String::from_utf8_lossy(&raw)
                        .trim_end_matches(['\r', '\n'])
                        .to_string();
                    if let Some(rest) = line.strip_prefix("data:") {
                        data.push(rest.trim_start().to_string());
                    } else if line.is_empty() && !data.is_empty() {
                        let text = data.join("\n");
                        data = Vec::new();
                        if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(&text) {
                            seen.push(m);
                        }
                        events.push(text);
                        if let Some(wanted) = &wanted {
                            if seen.iter().any(|m| {
                                m.get("id") == Some(wanted)
                                    && !m.contains_key("method")
                                    && (m.contains_key("result") || m.contains_key("error"))
                            }) {
                                break 'stream;
                            }
                        }
                    }
                }
            }
            if !data.is_empty() {
                events.push(data.join("\n"));
            }
            Gathered::Reply(session, events)
        });
        match gathered {
            Gathered::Reply(session, events) => {
                if session.is_some() {
                    self.session = session;
                }
                for text in &events {
                    self.take(text);
                }
                Ok(())
            }
            Gathered::Redirect(code, location) => err(format!(
                "the server redirected (HTTP {code}) to {}; redirects are not followed, \
                 because the configured headers are for this address only. Check the complete \
                 endpoint with the service provider before changing the server's url",
                location.as_deref().unwrap_or("another address")
            )),
            Gathered::HttpError(code, detail) => {
                let detail: String = detail.chars().take(500).collect();
                let detail = detail.trim();
                err(format!(
                    "the server answered HTTP {code}{}",
                    if detail.is_empty() {
                        String::new()
                    } else {
                        format!(": {detail}")
                    }
                ))
            }
            Gathered::Failed(reason) => err(format!("could not reach {} ({reason})", self.url)),
        }
    }

    fn receive(&mut self, _timeout: f64) -> McpResult<Map<String, Value>> {
        self.inbox.pop_front().ok_or_else(|| {
            McpError("the server's answer did not hold the reply that was asked for".into())
        })
    }

    fn close(&mut self) {}

    fn set_version(&mut self, version: String) {
        self.version = Some(version);
    }
}

fn is_loopback_url(url: &str) -> bool {
    let authority = url
        .split_once("://")
        .map(|(_, rest)| rest.split(['/', '?', '#']).next().unwrap_or_default())
        .unwrap_or_default();
    let host = authority
        .rsplit('@')
        .next()
        .unwrap_or_default()
        .trim_start_matches('[')
        .split([':', ']'])
        .next()
        .unwrap_or_default();
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// urllib's `exc.reason` in Rust terms: the innermost OS error where there is one.
fn reach_reason(e: &reqwest::Error) -> String {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(e);
    while let Some(current) = source {
        if let Some(io) = current.downcast_ref::<std::io::Error>() {
            return os_error_text(io);
        }
        source = current.source();
    }
    e.to_string()
}

// ---- client ------------------------------------------------------------------------------------------------------- //

pub struct Client {
    pub name: String,
    pub timeout: f64,
    n: i64,
    transport: Box<dyn Transport>,
    http: bool,
}

impl Client {
    pub fn new(name: &str, spec: &Map<String, Value>, timeout: f64) -> McpResult<Self> {
        if truthy(spec.get("url")) {
            let mut http = Http::new(spec);
            http.timeout = timeout;
            Ok(Client {
                name: name.to_string(),
                timeout,
                n: 0,
                transport: Box::new(http),
                http: true,
            })
        } else {
            Ok(Client {
                name: name.to_string(),
                timeout,
                n: 0,
                transport: Box::new(Stdio::new(spec)?),
                http: false,
            })
        }
    }

    #[cfg(test)]
    fn with_transport(name: &str, transport: Box<dyn Transport>, timeout: f64) -> Self {
        Client {
            name: name.to_string(),
            timeout,
            n: 0,
            transport,
            http: false,
        }
    }

    /// `__enter__`: the initialize handshake, then notifications/initialized.
    pub fn enter(&mut self) -> McpResult<()> {
        let hello = match self.request(
            "initialize",
            Some(
                json!({"protocolVersion": PROTOCOL, "capabilities": {},
                       "clientInfo": {"name": "freehand", "version": VERSION}})
                .as_object()
                .unwrap()
                .clone(),
            ),
        ) {
            Ok(hello) => hello,
            Err(e) => {
                self.transport.close();
                return Err(e);
            }
        };
        if self.http {
            // The negotiated version goes on every later POST (Http.version).
            self.transport.set_version(
                hello
                    .get("protocolVersion")
                    .filter(|v| truthy(Some(v)))
                    .map(|v| py_str(Some(v)))
                    .unwrap_or_else(|| PROTOCOL.to_string()),
            );
        }
        let initialized: Map<String, Value> =
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
                .as_object()
                .unwrap()
                .clone();
        if let Err(e) = self.transport.send(&initialized) {
            self.transport.close();
            return Err(e);
        }
        Ok(())
    }

    pub fn close(&mut self) {
        self.transport.close();
    }

    pub fn alive(&mut self) -> bool {
        self.transport.alive()
    }

    pub fn request(
        &mut self,
        method: &str,
        params: Option<Map<String, Value>>,
    ) -> McpResult<Map<String, Value>> {
        self.n += 1;
        let wanted = self.n;
        let mut message = Map::new();
        message.insert("jsonrpc".into(), json!("2.0"));
        message.insert("id".into(), json!(wanted));
        message.insert("method".into(), json!(method));
        if let Some(params) = params.filter(|p| !p.is_empty()) {
            message.insert("params".into(), Value::Object(params));
        }
        self.transport.send(&message)?;
        loop {
            let message = self.transport.receive(self.timeout)?;
            if message.contains_key("method") {
                // the server's own request or notification, not our answer
                if let Some(id) = message.get("id") {
                    let mut reply = Map::new();
                    reply.insert("jsonrpc".into(), json!("2.0"));
                    reply.insert("id".into(), id.clone());
                    if message.get("method").and_then(Value::as_str) == Some("ping") {
                        reply.insert("result".into(), json!({}));
                    } else {
                        reply.insert(
                            "error".into(),
                            json!({"code": -32601, "message": "not supported by this client"}),
                        );
                    }
                    self.transport.send(&reply)?;
                }
                continue;
            }
            if message.get("id") != Some(&json!(wanted)) {
                continue;
            }
            if truthy(message.get("error")) {
                let error = &message["error"];
                return err(match error.as_object() {
                    Some(error) => py_str(error.get("message")),
                    None => py_str(Some(error)),
                });
            }
            return Ok(match message.get("result") {
                Some(Value::Object(result)) => result.clone(),
                _ => Map::new(),
            });
        }
    }

    pub fn tools(&mut self) -> McpResult<Vec<Map<String, Value>>> {
        let mut found: Vec<Map<String, Value>> = Vec::new();
        let mut cursor: Option<Value> = None;
        let mut cursors: HashSet<String> = HashSet::new();
        for _ in 0..50 {
            // pages; no real server has this many
            let params = cursor.clone().filter(|c| truthy(Some(c))).map(|c| {
                let mut params = Map::new();
                params.insert("cursor".into(), c);
                params
            });
            let page = self.request("tools/list", params)?;
            if let Some(tools) = page.get("tools").and_then(Value::as_array) {
                for tool in tools {
                    if let Some(tool) = tool.as_object() {
                        if truthy(tool.get("name")) {
                            found.push(tool.clone());
                        }
                    }
                }
            }
            cursor = page.get("nextCursor").cloned();
            match &cursor {
                None => return Ok(found),
                Some(c) if !truthy(Some(c)) => return Ok(found),
                Some(Value::String(c)) if !cursors.contains(c) => {
                    cursors.insert(c.clone());
                }
                _ => return err("the server returned an invalid or repeated tools/list cursor"),
            }
        }
        err("the server's tool list exceeded 50 pages; the list is incomplete")
    }

    pub fn call(
        &mut self,
        tool: &str,
        arguments: &Map<String, Value>,
    ) -> McpResult<Map<String, Value>> {
        self.request(
            "tools/call",
            Some(
                json!({"name": tool, "arguments": arguments})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        )
    }
}

// ---- persistent stdio servers behind a Unix socket ------------------------------------------------------------- //

/// Stable Unix socket path for a persistent stdio server (changes when its command, args
/// or env change).
pub(crate) fn socket_path(name: &str, spec: &Map<String, Value>) -> PathBuf {
    socket_path_in(name, spec, &auth::home(), &std::env::temp_dir())
}

fn socket_path_in(name: &str, spec: &Map<String, Value>, home: &Path, tempdir: &Path) -> PathBuf {
    let env: Map<String, Value> = spec
        .get("env")
        .and_then(Value::as_object)
        .map(|env| {
            env.iter()
                .map(|(k, v)| (k.clone(), json!(expand(v))))
                .collect()
        })
        .unwrap_or_default();
    let signature = json!({
        "command": spec.get("command").cloned().unwrap_or(Value::Null),
        "args": spec.get("args").cloned().unwrap_or_else(|| json!([])),
        "cwd": spec.get("cwd").cloned().unwrap_or(Value::Null),
        "env": env,
    });
    let digest = Sha256::digest(py_json_dumps(&signature, true, true).as_bytes());
    let sig: String = digest.iter().take(6).map(|b| format!("{b:02x}")).collect();
    let root = home.join("mcp");
    if !root.exists() {
        let _ = std::fs::create_dir_all(&root);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700));
        }
    }
    // Unix socket paths are limited (~104 bytes on macOS), so keep the basename short.
    let short: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '_'
            }
        })
        .take(20)
        .collect();
    let path = root.join(format!("{short}-{sig}.sock"));
    if path.as_os_str().len() > 96 {
        #[cfg(unix)]
        let uid = unsafe { libc::getuid() };
        #[cfg(not(unix))]
        let uid = 0;
        return tempdir.join(format!("fh-mcp-{uid}-{sig}.sock"));
    }
    path
}

#[cfg(unix)]
pub(crate) fn sock_call(
    sock_path: &Path,
    payload: &Map<String, Value>,
    timeout: f64,
) -> McpResult<Map<String, Value>> {
    use std::os::unix::net::UnixStream;
    if !(timeout > 0.0 && timeout.is_finite()) {
        return err("timeout must be a positive finite number");
    }
    let body = format!(
        "{}\n",
        py_json_dumps(&Value::Object(payload.clone()), false, false)
    );
    let mut buf: Vec<u8> = Vec::new();
    let exchange = (|| -> std::io::Result<()> {
        let mut stream = UnixStream::connect(sock_path)?;
        let limit = Some(Duration::from_secs_f64(timeout));
        stream.set_read_timeout(limit)?;
        stream.set_write_timeout(limit)?;
        stream.write_all(body.as_bytes())?;
        stream.shutdown(std::net::Shutdown::Write)?;
        stream.read_to_end(&mut buf)?;
        Ok(())
    })();
    if let Err(exc) = exchange {
        if matches!(
            exc.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        ) {
            return err(format!(
                "no answer from the server in {} seconds",
                fmt_g(timeout)
            ));
        }
        return err(format!(
            "the persistent MCP proxy could not be reached ({})",
            os_error_text(&exc)
        ));
    }
    let raw = String::from_utf8_lossy(&buf).trim().to_string();
    if raw.is_empty() {
        return err("the persistent MCP proxy closed without answering");
    }
    let data = match serde_json::from_str::<Value>(&raw) {
        Ok(Value::Object(data)) => data,
        _ => return err("the persistent MCP proxy returned an invalid reply"),
    };
    if truthy(data.get("error")) {
        return err(py_str(data.get("error")));
    }
    Ok(data)
}

#[cfg(not(unix))]
pub(crate) fn sock_call(
    _sock_path: &Path,
    _payload: &Map<String, Value>,
    _timeout: f64,
) -> McpResult<Map<String, Value>> {
    err("the persistent MCP proxy could not be reached (no Unix sockets)")
}

#[cfg(unix)]
fn socket_id(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path).ok().map(|st| (st.dev(), st.ino()))
}

#[cfg(unix)]
fn unlink_socket(path: &Path, ident: Option<(u64, u64)>) {
    // Match device and inode so a dying daemon or racing client never removes a fresh
    // daemon's socket.
    if ident.is_some() && socket_id(path) == ident {
        let _ = std::fs::remove_file(path);
    }
}

/// Keep one stdio MCP server alive behind a 0600 Unix domain socket until idle for
/// *idle_s* seconds (`freehand mcp _daemon NAME`).
#[cfg(unix)]
pub fn serve_daemon(name: &str, spec: &Map<String, Value>, idle_s: f64) -> i32 {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;
    let sock_path = socket_path(name, spec);
    let _ = std::fs::remove_file(&sock_path);
    let old_umask = unsafe { libc::umask(0o177) };
    let listener = UnixListener::bind(&sock_path);
    unsafe { libc::umask(old_umask) };
    let listener = match listener {
        Ok(listener) => listener,
        Err(_) => return 1,
    };
    let sock_id = socket_id(&sock_path);
    let _ = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));
    if listener.set_nonblocking(true).is_err() {
        return 1;
    }
    let release = |listener: &UnixListener| {
        let _ = listener;
        unlink_socket(&sock_path, sock_id);
    };
    let mut direct = spec.clone();
    direct.insert("persistent".into(), json!(false));
    let mut client = match Client::new(name, &direct, TIMEOUT_S).and_then(|mut c| {
        c.enter()?;
        Ok(c)
    }) {
        Ok(client) => client,
        Err(_) => {
            release(&listener);
            return 1;
        }
    };
    let mut last_active = Instant::now();
    let mut stop = false;
    while !stop
        && last_active.elapsed() < Duration::from_secs_f64(idle_s.max(0.0))
        && client.alive()
    {
        let mut conn = match listener.accept() {
            Ok((conn, _)) => conn,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            Err(_) => break,
        };
        last_active = Instant::now();
        let _ = conn.set_read_timeout(Some(Duration::from_secs_f64(TIMEOUT_S)));
        let _ = conn.set_write_timeout(Some(Duration::from_secs_f64(TIMEOUT_S)));
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 65536];
        while !buf.ends_with(b"\n") {
            match conn.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        let req: Map<String, Value> =
            match serde_json::from_str::<Value>(&String::from_utf8_lossy(&buf)) {
                Ok(Value::Object(req)) => req,
                _ => Map::new(),
            };
        let op = req.get("op").and_then(Value::as_str).unwrap_or_default();
        let req_timeout = req.get("timeout").and_then(Value::as_f64);
        client.timeout = match req_timeout {
            Some(t) if t > 0.0 && t.is_finite() => t,
            _ => TIMEOUT_S,
        };
        let reply: Map<String, Value> = match op {
            "ping" => {
                if client.alive() {
                    json!({"ok": true}).as_object().unwrap().clone()
                } else {
                    json!({"error": "the server stopped"})
                        .as_object()
                        .unwrap()
                        .clone()
                }
            }
            "tools" => match client.tools() {
                Ok(tools) => json!({"tools": tools}).as_object().unwrap().clone(),
                Err(e) => json!({"error": e.0}).as_object().unwrap().clone(),
            },
            "call" => {
                let arguments = req
                    .get("arguments")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                match client.call(&py_str_or_empty(req.get("tool")), &arguments) {
                    Ok(result) => json!({"result": result}).as_object().unwrap().clone(),
                    Err(e) => json!({"error": e.0}).as_object().unwrap().clone(),
                }
            }
            "stop" => {
                release(&listener);
                let _ = conn.write_all(b"{\"ok\":true}\n");
                stop = true;
                continue;
            }
            other => json!({"error": format!("unknown op {}", py_repr_str(other))})
                .as_object()
                .unwrap()
                .clone(),
        };
        let dead = !client.alive();
        if dead {
            // Release the path before replying so the next call starts a fresh daemon
            // right away.
            release(&listener);
        }
        let line = format!("{}\n", py_json_dumps(&Value::Object(reply), false, false));
        let _ = conn.write_all(line.as_bytes());
        if dead {
            break;
        }
        last_active = Instant::now();
    }
    release(&listener);
    client.close();
    0
}

#[cfg(not(unix))]
pub fn serve_daemon(_name: &str, _spec: &Map<String, Value>, _idle_s: f64) -> i32 {
    1
}

/// Python `repr` of a string, for the daemon's unknown-op message.
fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Talks to a persistent stdio MCP daemon (starting it on demand); same interface as
/// Client.
pub struct PersistentClient {
    pub name: String,
    spec: Map<String, Value>,
    pub timeout: f64,
    sock: PathBuf,
}

impl PersistentClient {
    pub fn new(name: &str, spec: &Map<String, Value>, timeout: f64) -> Self {
        PersistentClient {
            name: name.to_string(),
            spec: spec.clone(),
            timeout,
            sock: socket_path(name, spec),
        }
    }

    fn ensure(&mut self) -> McpResult<()> {
        if self.sock.exists() {
            #[cfg(unix)]
            let ident = socket_id(&self.sock);
            let ping: Map<String, Value> = json!({"op": "ping"}).as_object().unwrap().clone();
            if sock_call(&self.sock, &ping, 2.0).is_ok() {
                return Ok(());
            }
            #[cfg(unix)]
            unlink_socket(&self.sock, ident);
        }
        // The Rust binary takes Freehand's arguments itself (no Python -m).
        let exe = std::env::current_exe().unwrap_or_default();
        let mut command = Command::new(&exe);
        command
            .args(["mcp", "_daemon", &self.name])
            .stdin(ProcStdio::null())
            .stdout(ProcStdio::null())
            .stderr(ProcStdio::null());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            unsafe {
                command.pre_exec(|| {
                    if libc::setsid() == -1 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        let _ = crate::osutil::spawn_detached(&mut command);
        let deadline = Instant::now() + Duration::from_secs_f64(15.0f64.min(self.timeout));
        let ping: Map<String, Value> = json!({"op": "ping"}).as_object().unwrap().clone();
        while Instant::now() < deadline {
            if self.sock.exists() && sock_call(&self.sock, &ping, 2.0).is_ok() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        err("the persistent server did not start in time")
    }

    pub fn enter(&mut self) -> McpResult<()> {
        self.ensure()
    }

    pub fn tools(&mut self) -> McpResult<Vec<Map<String, Value>>> {
        let payload: Map<String, Value> = json!({"op": "tools", "timeout": self.timeout})
            .as_object()
            .unwrap()
            .clone();
        let data = sock_call(&self.sock, &payload, self.timeout)?;
        Ok(match data.get("tools") {
            Some(Value::Array(tools)) => tools
                .iter()
                .filter_map(|t| t.as_object().cloned())
                .collect(),
            _ => Vec::new(),
        })
    }

    pub fn call(
        &mut self,
        tool: &str,
        arguments: &Map<String, Value>,
    ) -> McpResult<Map<String, Value>> {
        let payload: Map<String, Value> = json!({
            "op": "call", "tool": tool, "arguments": arguments, "timeout": self.timeout,
        })
        .as_object()
        .unwrap()
        .clone();
        let data = sock_call(&self.sock, &payload, self.timeout)?;
        Ok(match data.get("result") {
            Some(Value::Object(result)) => result.clone(),
            _ => Map::new(),
        })
    }
}

/// Whichever client `open_client` chose; one interface for the CLI.
pub enum AnyClient {
    Direct(Client),
    Persistent(PersistentClient),
    Remote(crate::acp_mcp::Remote),
}

impl AnyClient {
    pub fn enter(&mut self) -> McpResult<()> {
        match self {
            AnyClient::Direct(client) => client.enter(),
            AnyClient::Persistent(client) => client.enter(),
            AnyClient::Remote(client) => client.enter(),
        }
    }

    pub fn tools(&mut self) -> McpResult<Vec<Map<String, Value>>> {
        match self {
            AnyClient::Direct(client) => client.tools(),
            AnyClient::Persistent(client) => client.tools(),
            AnyClient::Remote(client) => client.tools(),
        }
    }

    pub fn call(
        &mut self,
        tool: &str,
        arguments: &Map<String, Value>,
    ) -> McpResult<Map<String, Value>> {
        match self {
            AnyClient::Direct(client) => client.call(tool, arguments),
            AnyClient::Persistent(client) => client.call(tool, arguments),
            AnyClient::Remote(client) => client.call(tool, arguments),
        }
    }

    pub fn close(&mut self) {
        if let AnyClient::Direct(client) = self {
            client.close();
        }
    }
}

/// Use PersistentClient when *spec* opts into persistent stdio mode on a POSIX host, else
/// a fresh Client; an ACP session server goes through its broker.
pub fn open_client(name: &str, spec: &Map<String, Value>, timeout: f64) -> McpResult<AnyClient> {
    if spec.contains_key("_acp_socket") {
        return Ok(AnyClient::Remote(crate::acp_mcp::Remote::new(
            name, spec, timeout,
        )));
    }
    if truthy(spec.get("persistent")) && !truthy(spec.get("url")) && cfg!(unix) {
        return Ok(AnyClient::Persistent(PersistentClient::new(
            name, spec, timeout,
        )));
    }
    Ok(AnyClient::Direct(Client::new(name, spec, timeout)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn temp_root(tag: &str) -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "freehand-mcp-test-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn obj(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    const STDIO_SERVER: &str = r#"
import json, os, sys

def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()

print("starting up", file=sys.stderr)
for line in sys.stdin:
    m = json.loads(line)
    method, params = m.get("method"), m.get("params") or {}
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": m["id"], "result": {"protocolVersion": params["protocolVersion"],
              "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}})
    elif method == "tools/list":
        if not params.get("cursor"):
            send({"jsonrpc": "2.0", "id": m["id"], "result": {"nextCursor": "page-2", "tools": [
                {"name": "echo", "description": "Say it back.\nSecond line.", "inputSchema": {
                    "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}]}})
        else:
            send({"jsonrpc": "2.0", "id": m["id"], "result": {"tools": [
                {"name": "fail", "description": "Always fails."}]}})
    elif method == "tools/call":
        send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "working"}})
        send({"jsonrpc": "2.0", "id": "srv-1", "method": "roots/list"})
        answer = json.loads(sys.stdin.readline())
        args = params.get("arguments") or {}
        if params["name"] == "echo":
            text = f"{args.get('text')} | roots: {answer['error']['code']} | token: {os.environ.get('FAKE_TOKEN')}"
            send({"jsonrpc": "2.0", "id": m["id"], "result": {"content": [{"type": "text", "text": text}]}})
        elif params["name"] == "fail":
            send({"jsonrpc": "2.0", "id": m["id"], "result": {"isError": True, "content": [
                {"type": "text", "text": "it broke"}]}})
        else:
            send({"jsonrpc": "2.0", "id": m["id"], "error": {
                "code": -32602, "message": "Unknown tool: " + params["name"]}})
"#;

    fn stdio_spec(root: &Path) -> Map<String, Value> {
        let script = root.join("fake_mcp.py");
        std::fs::write(&script, STDIO_SERVER).unwrap();
        obj(json!({
            "command": "python3",
            "args": [script.to_string_lossy()],
            "env": {"FAKE_TOKEN": "${FH_TEST_MCP_SECRET}"},
        }))
    }

    #[test]
    fn expand_servers_describe_and_note() {
        std::env::set_var("FH_TEST_MCP_SECRET", "secret-1");
        assert_eq!(
            expand(&json!("Bearer ${FH_TEST_MCP_SECRET}")),
            "Bearer secret-1"
        );
        assert_eq!(expand(&json!("${FH_TEST_MCP_MISSING_X}")), "");
        assert_eq!(expand(&json!("$FH_TEST_MCP_SECRET")), "$FH_TEST_MCP_SECRET");
        let settings = obj(json!({"mcp_servers": {
            "files": {"command": "x", "args": ["-y", "pkg"]},
            "docs": {"url": "http://y"},
            "broken": {},
            "nope": 3,
        }}));
        let found = servers(&settings);
        assert_eq!(
            found.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
            ["files", "docs"]
        );
        assert_eq!(describe(&found[0].1), "x -y pkg");
        assert_eq!(describe(&found[1].1), "http://y");
        let note = note(&["files".into(), "docs".into()], "freehand mcp");
        assert!(note.starts_with("<mcp_servers>\n"));
        assert!(note.contains("`freehand mcp call <server> <tool> '<JSON arguments>'`"));
        assert!(note.contains("\n- files\n- docs\n</mcp_servers>"));
    }

    #[test]
    fn result_text_saves_images_and_renders_the_rest() {
        let root = temp_root("result");
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
        let text = result_text(
            &obj(json!({"content": [
                {"type": "text", "text": "a chart"},
                {"type": "image", "data": png, "mimeType": "image/png"},
            ]})),
            Some(&root),
        );
        assert_eq!(
            text,
            format!(
                "a chart\n[image (image/png) saved to {}]",
                root.join("image-2.png").display()
            )
        );
        assert!(std::fs::read(root.join("image-2.png"))
            .unwrap()
            .starts_with(b"\x89PNG"));
        assert_eq!(
            result_text(
                &obj(json!({"content": [], "structuredContent": {"n": 1}})),
                None
            ),
            "{\n \"n\": 1\n}"
        );
        assert_eq!(
            result_text(
                &obj(json!({"content": [
                    {"type": "resource", "resource": {"uri": "file:///a", "text": "body"}},
                    {"type": "resource_link", "uri": "file:///b"},
                    {"type": "weird", "x": 1},
                ]})),
                None,
            ),
            "body\n[resource file:///b]\n{\"type\": \"weird\", \"x\": 1}"
        );
    }

    fn paged_client(pages: Vec<Value>) -> Client {
        // request ids start at 1; the fake answers id 0, so rewrite per call instead:
        struct IdTransport {
            pages: std::collections::VecDeque<Map<String, Value>>,
            wanted: i64,
        }
        impl Transport for IdTransport {
            fn send(&mut self, message: &Map<String, Value>) -> McpResult<()> {
                self.wanted = message.get("id").and_then(Value::as_i64).unwrap_or(0);
                Ok(())
            }
            fn receive(&mut self, _timeout: f64) -> McpResult<Map<String, Value>> {
                let page = self.pages.pop_front().unwrap_or_default();
                Ok(obj(
                    json!({"jsonrpc": "2.0", "id": self.wanted, "result": page}),
                ))
            }
            fn close(&mut self) {}
        }
        Client::with_transport(
            "pages",
            Box::new(IdTransport {
                pages: pages
                    .into_iter()
                    .map(|p| p.as_object().unwrap().clone())
                    .collect(),
                wanted: 0,
            }),
            1.0,
        )
    }

    #[test]
    fn pagination_rejects_repeated_cursors_and_page_overflow() {
        let page = json!({"tools": [{"name": "echo"}], "nextCursor": "same"});
        let mut client = paged_client(vec![page; 50]);
        assert!(client.tools().unwrap_err().0.contains("cursor"));

        let pages: Vec<Value> = (0..50)
            .map(|n| json!({"tools": [{"name": format!("tool-{n}")}], "nextCursor": n.to_string()}))
            .collect();
        let mut client = paged_client(pages);
        assert!(client.tools().unwrap_err().0.contains("page"));

        let mut pages: Vec<Value> = (0..49)
            .map(|n| json!({"tools": [{"name": format!("tool-{n}")}], "nextCursor": n.to_string()}))
            .collect();
        pages.push(json!({"tools": [{"name": "last"}]}));
        let mut client = paged_client(pages);
        assert_eq!(client.tools().unwrap().len(), 50);
    }

    #[test]
    fn socket_paths_fall_back_when_the_home_is_long_in_bytes() {
        let home = PathBuf::from(format!("/home/{}", "用".repeat(30)));
        let path = socket_path_in(
            "server",
            &obj(json!({"command": "fake"})),
            &home,
            Path::new("/tmp"),
        );
        assert_eq!(path.parent(), Some(Path::new("/tmp")));
        assert!(path.as_os_str().len() <= 96);
        let root = temp_root("sockpath");
        let home = root.join(".freehand");
        let path = socket_path_in(
            "server",
            &obj(json!({"command": "fake"})),
            &home,
            Path::new("/tmp"),
        );
        assert_eq!(path.parent(), Some(home.join("mcp").as_path()));
    }

    #[cfg(unix)]
    #[test]
    fn sock_call_wraps_socket_and_decode_errors() {
        use std::os::unix::net::UnixListener;
        let root = temp_root("sockcall");
        let missing = root.join("missing.sock");
        let ping = obj(json!({"op": "ping"}));
        assert!(sock_call(&missing, &ping, 0.5).is_err());
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(sock_call(&missing, &ping, bad)
                .unwrap_err()
                .0
                .contains("positive finite"));
        }
        for (idx, reply, pattern) in [
            (0, &b""[..], "closed without answering"),
            (1, &b"not-json\n"[..], "invalid reply"),
            (2, &b"[]\n"[..], "invalid reply"),
        ] {
            let sock = root.join(format!("bad-{idx}.sock"));
            let listener = UnixListener::bind(&sock).unwrap();
            let payload = reply.to_vec();
            let thread = std::thread::spawn(move || {
                let (mut conn, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                while conn.read(&mut buf).unwrap_or(0) > 0 {}
                if !payload.is_empty() {
                    let _ = conn.write_all(&payload);
                }
            });
            let error = sock_call(&sock, &ping, 1.0).unwrap_err();
            assert!(error.0.contains(pattern), "{} vs {pattern}", error.0);
            thread.join().unwrap();
        }
    }

    #[test]
    fn stdio_tools_and_call_with_pagination_and_declined_requests() {
        std::env::set_var("FH_TEST_MCP_SECRET", "secret-1");
        let root = temp_root("stdio");
        let mut client = Client::new("files", &stdio_spec(&root), 5.0).unwrap();
        client.enter().unwrap();
        let tools = client.tools().unwrap();
        assert_eq!(
            tools
                .iter()
                .map(|t| t["name"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["echo", "fail"]
        );
        let result = client.call("echo", &obj(json!({"text": "hi"}))).unwrap();
        assert_eq!(
            result_text(&result, None),
            "hi | roots: -32601 | token: secret-1"
        );
        let failed = client.call("fail", &Map::new()).unwrap();
        assert_eq!(failed.get("isError"), Some(&json!(true)));
        assert_eq!(result_text(&failed, None), "it broke");
        let error = client.call("nope", &Map::new()).unwrap_err();
        assert_eq!(error.0, "Unknown tool: nope");
        client.close();
    }

    #[test]
    fn stdio_server_that_dies_or_prints_diagnostics() {
        let root = temp_root("dies");
        let gone = obj(json!({"command": root.join("no-such-command").to_string_lossy()}));
        let error = Client::new("gone", &gone, 5.0).err().unwrap();
        assert!(error.0.contains("could not start"), "{}", error.0);

        let script = root.join("dies.py");
        std::fs::write(
            &script,
            "import sys\nprint('missing API key', file=sys.stderr)\nsys.exit(3)\n",
        )
        .unwrap();
        let mut client = Client::new(
            "dies",
            &obj(json!({"command": "python3", "args": [script.to_string_lossy()]})),
            5.0,
        )
        .unwrap();
        let error = client.enter().unwrap_err();
        assert!(error.0.contains("the server stopped"), "{}", error.0);
        assert!(error.0.contains("missing API key"), "{}", error.0);
        client.close();

        for diagnostic in ["null", "[]", "\"starting\"", "42", "true"] {
            let literal = serde_json::to_string(diagnostic).unwrap();
            let code = format!(
                "import json, sys\nprint({literal}, flush=True)\nfor line in sys.stdin:\n    request = json.loads(line)\n    if 'id' in request:\n        print(json.dumps({{'jsonrpc':'2.0','id':request['id'],'result':{{'ok':True}}}}), flush=True)\n"
            );
            let mut client = Client::new(
                "diagnostics",
                &obj(json!({"command": "python3", "args": ["-c", code]})),
                2.0,
            )
            .unwrap();
            client.enter().unwrap();
            assert_eq!(
                client.request("tools/list", None).unwrap().get("ok"),
                Some(&json!(true))
            );
            client.close();
        }
    }

    #[test]
    fn stdio_closed_stdout_reports_transport_error() {
        let mut transport = Stdio::new(&obj(json!({
            "command": "python3",
            "args": ["-c", "import os,time; os.close(1); time.sleep(15)"],
        })))
        .unwrap();
        let error = transport.receive(2.0).unwrap_err();
        assert!(error.0.contains("closed its output"), "{}", error.0);
        assert!(transport.poll().is_none());
        let started = Instant::now();
        let error = transport.receive(5.0).unwrap_err();
        assert!(error.0.contains("closed its output"), "{}", error.0);
        assert!(started.elapsed() < Duration::from_secs(1));
        transport.close();
    }

    type Seen = Arc<Mutex<Vec<(String, HashMap<String, String>)>>>;

    struct FakeHttp {
        url: String,
        seen: Seen,
    }

    fn fake_http<F>(handler: F) -> FakeHttp
    where
        F: Fn(
                &Map<String, Value>,
                &HashMap<String, String>,
            ) -> (u16, Vec<(String, String)>, Vec<u8>)
            + Send
            + Sync
            + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen: Seen = Arc::new(Mutex::new(Vec::new()));
        let handler = Arc::new(handler);
        {
            let seen = Arc::clone(&seen);
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(stream) = stream else { break };
                    let seen = Arc::clone(&seen);
                    let handler = Arc::clone(&handler);
                    std::thread::spawn(move || {
                        let mut reader = BufReader::new(stream);
                        let mut headers: HashMap<String, String> = HashMap::new();
                        let mut line = String::new();
                        let _ = reader.read_line(&mut line);
                        loop {
                            line.clear();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                                break;
                            }
                            if let Some((name, value)) = line.split_once(':') {
                                headers
                                    .insert(name.trim().to_lowercase(), value.trim().to_string());
                            }
                        }
                        let length: usize = headers
                            .get("content-length")
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(0);
                        let mut body = vec![0u8; length];
                        let _ = reader.read_exact(&mut body);
                        let message: Map<String, Value> = serde_json::from_slice::<Value>(&body)
                            .ok()
                            .and_then(|v| v.as_object().cloned())
                            .unwrap_or_default();
                        seen.lock().unwrap().push((
                            message
                                .get("method")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            headers.clone(),
                        ));
                        let (status, extra, body) = handler(&message, &headers);
                        let mut stream = reader.into_inner();
                        let mut head =
                            format!("HTTP/1.1 {status} X\r\nContent-Length: {}\r\n", body.len());
                        for (name, value) in extra {
                            head.push_str(&format!("{name}: {value}\r\n"));
                        }
                        head.push_str("\r\n");
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&body);
                    });
                }
            });
        }
        FakeHttp {
            url: format!("http://127.0.0.1:{port}/mcp"),
            seen,
        }
    }

    #[test]
    fn http_json_and_event_stream_with_session_and_version() {
        std::env::set_var("FH_TEST_DOCS_TOKEN", "tok-9");
        let server = fake_http(|message, headers| {
            if headers.get("authorization").map(String::as_str) != Some("Bearer tok-9") {
                return (
                    401,
                    vec![("Content-Type".into(), "application/json".into())],
                    br#"{"error": "no"}"#.to_vec(),
                );
            }
            let id = message.get("id").cloned().unwrap_or(Value::Null);
            match message.get("method").and_then(Value::as_str) {
                Some("initialize") => (
                    200,
                    vec![
                        ("Content-Type".into(), "application/json".into()),
                        ("Mcp-Session-Id".into(), "s-1".into()),
                    ],
                    json!({"jsonrpc": "2.0", "id": id, "result": {
                        "protocolVersion": "2025-03-26", "capabilities": {}}})
                    .to_string()
                    .into_bytes(),
                ),
                _ if !message.contains_key("id") => (202, Vec::new(), Vec::new()),
                Some("tools/list") => (
                    200,
                    vec![("Content-Type".into(), "application/json".into())],
                    json!({"jsonrpc": "2.0", "id": id, "result": {"tools": [
                        {"name": "search", "description": "Search the docs."}]}})
                    .to_string()
                    .into_bytes(),
                ),
                _ => {
                    let events = [
                        json!({"jsonrpc": "2.0", "method": "notifications/progress",
                               "params": {"progress": 1}}),
                        json!({"jsonrpc": "2.0", "id": id, "result": {"content": [
                            {"type": "text", "text": format!("found: {}",
                                message["params"]["arguments"]["q"].as_str().unwrap_or_default())}]}}),
                    ];
                    let body = events
                        .iter()
                        .map(|e| format!("event: message\ndata: {e}\n\n"))
                        .collect::<String>();
                    (
                        200,
                        vec![("Content-Type".into(), "text/event-stream".into())],
                        body.into_bytes(),
                    )
                }
            }
        });
        let spec = obj(json!({
            "url": server.url,
            "headers": {"Authorization": "Bearer ${FH_TEST_DOCS_TOKEN}"},
        }));
        let mut client = Client::new("docs", &spec, 5.0).unwrap();
        client.enter().unwrap();
        let tools = client.tools().unwrap();
        assert_eq!(tools[0]["name"], json!("search"));
        let result = client
            .call("search", &obj(json!({"q": "sandbox"})))
            .unwrap();
        assert_eq!(result_text(&result, None), "found: sandbox");
        client.close();
        let seen = server.seen.lock().unwrap();
        let (method, headers) = seen.last().unwrap();
        assert_eq!(method, "tools/call");
        assert_eq!(
            headers.get("mcp-session-id").map(String::as_str),
            Some("s-1")
        );
        assert_eq!(
            headers.get("mcp-protocol-version").map(String::as_str),
            Some("2025-03-26")
        );

        drop(seen);
        std::env::remove_var("FH_TEST_DOCS_TOKEN");
        let mut client = Client::new("docs", &spec, 5.0).unwrap();
        let error = client.enter().unwrap_err();
        assert!(
            error.0.contains("the server answered HTTP 401"),
            "{}",
            error.0
        );
    }

    #[test]
    fn http_redirects_are_not_followed() {
        for code in [301u16, 302, 303, 307, 308] {
            let server = fake_http(move |_, _| {
                (
                    code,
                    vec![("Location".into(), "/elsewhere".into())],
                    Vec::new(),
                )
            });
            let spec = obj(json!({"url": server.url}));
            let mut client = Client::new("docs", &spec, 5.0).unwrap();
            let error = client.enter().unwrap_err();
            assert_eq!(
                error.0,
                format!(
                    "the server redirected (HTTP {code}) to /elsewhere; redirects are not \
                     followed, because the configured headers are for this address only. Check \
                     the complete endpoint with the service provider before changing the \
                     server's url"
                )
            );
            assert_eq!(
                server.seen.lock().unwrap().len(),
                1,
                "second hop for {code}"
            );
        }
        // No Location header: the fallback wording.
        let server = fake_http(|_, _| (302, Vec::new(), Vec::new()));
        let spec = obj(json!({"url": server.url}));
        let mut client = Client::new("docs", &spec, 5.0).unwrap();
        assert!(client
            .enter()
            .unwrap_err()
            .0
            .contains("redirected (HTTP 302) to another address;"));
        assert_eq!(server.seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn http_sse_reply_returns_before_the_stream_closes() {
        for failed in [false, true] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let release = Arc::new(AtomicBool::new(false));
            {
                let release = Arc::clone(&release);
                std::thread::spawn(move || {
                    for stream in listener.incoming() {
                        let Ok(mut stream) = stream else { break };
                        let release = Arc::clone(&release);
                        std::thread::spawn(move || {
                            let mut reader = BufReader::new(stream.try_clone().unwrap());
                            let mut length = 0usize;
                            loop {
                                let mut line = String::new();
                                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                                    break;
                                }
                                if let Some((name, value)) = line.split_once(':') {
                                    if name.trim().eq_ignore_ascii_case("content-length") {
                                        length = value.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                            let mut body = vec![0u8; length];
                            let _ = reader.read_exact(&mut body);
                            let message: Value =
                                serde_json::from_slice(&body).unwrap_or(Value::Null);
                            let reply = if failed {
                                json!({"error": {"code": -32603, "message": "tool failed"}})
                            } else {
                                json!({"result": {"ok": true}})
                            };
                            let mut events = vec![
                                json!({"jsonrpc": "2.0", "method": "notifications/progress"}),
                                json!({"jsonrpc": "2.0", "id": 999, "result": {"wrong": true}}),
                            ];
                            let mut last = json!({"jsonrpc": "2.0", "id": message["id"]});
                            last.as_object_mut()
                                .unwrap()
                                .extend(reply.as_object().unwrap().clone());
                            events.push(last);
                            let _ = stream.write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                            );
                            for event in events {
                                let _ = stream.write_all(format!("data: {event}\n\n").as_bytes());
                            }
                            let _ = stream.flush();
                            while !release.load(Ordering::SeqCst) {
                                std::thread::sleep(Duration::from_millis(20));
                            }
                        });
                    }
                });
            }
            let mut client = Client::new(
                "stream",
                &obj(json!({"url": format!("http://127.0.0.1:{port}/mcp")})),
                0.25,
            )
            .unwrap();
            // No enter(): request directly, as the Python test does.
            if failed {
                assert_eq!(
                    client.request("tools/call", None).unwrap_err().0,
                    "tool failed"
                );
            } else {
                assert_eq!(
                    client.request("tools/call", None).unwrap().get("ok"),
                    Some(&json!(true))
                );
            }
            assert!(!release.load(Ordering::SeqCst));
            release.store(true, Ordering::SeqCst);
            client.close();
        }
    }

    #[cfg(unix)]
    #[test]
    fn daemon_serves_tools_call_timeout_and_stop() {
        let root = temp_root("daemon");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        std::env::set_var("FH_TEST_MCP_SECRET", "secret-1");
        let spec = stdio_spec(&root);
        let sock = socket_path("files", &spec);
        let daemon = {
            let spec = spec.clone();
            std::thread::spawn(move || serve_daemon("files", &spec, 30.0))
        };
        let ping = obj(json!({"op": "ping"}));
        let deadline = Instant::now() + Duration::from_secs(10);
        while sock_call(&sock, &ping, 1.0).is_err() {
            assert!(Instant::now() < deadline, "daemon did not start");
            std::thread::sleep(Duration::from_millis(50));
        }
        let tools = sock_call(&sock, &obj(json!({"op": "tools", "timeout": 5.0})), 5.0).unwrap();
        assert_eq!(tools["tools"][0]["name"], json!("echo"));
        let call = sock_call(
            &sock,
            &obj(json!({"op": "call", "tool": "echo",
                         "arguments": {"text": "via daemon"}, "timeout": 5.0})),
            5.0,
        )
        .unwrap();
        assert_eq!(
            result_text(call["result"].as_object().unwrap(), None),
            "via daemon | roots: -32601 | token: secret-1"
        );
        // A bool timeout in the payload is not a number: the daemon falls back to the
        // default instead of failing (the Python test's ping with timeout=True).
        assert_eq!(
            sock_call(&sock, &obj(json!({"op": "ping", "timeout": true})), 1.0).unwrap()["ok"],
            json!(true)
        );
        sock_call(&sock, &obj(json!({"op": "stop"})), 2.0).unwrap();
        assert_eq!(daemon.join().unwrap(), 0);
        assert!(!sock.exists());
    }

    #[cfg(unix)]
    #[test]
    fn daemon_timeout_reports_and_stays_alive() {
        let root = temp_root("daemon-slow");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        let script = root.join("slow_mcp.py");
        std::fs::write(
            &script,
            "import json, sys, time\n\
             for line in sys.stdin:\n\
             \x20   m = json.loads(line)\n\
             \x20   if m.get('method') == 'initialize':\n\
             \x20       print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': {'protocolVersion': '2025-06-18'}}), flush=True)\n\
             \x20   elif m.get('method') == 'tools/list':\n\
             \x20       print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': {'tools': [{'name': 'wait'}]}}), flush=True)\n\
             \x20   elif m.get('method') == 'tools/call':\n\
             \x20       time.sleep(5)\n\
             \x20       print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': {'content': [{'type': 'text', 'text': 'done'}]}}), flush=True)\n",
        )
        .unwrap();
        let spec = obj(json!({
            "command": "python3", "args": [script.to_string_lossy()], "persistent": true,
        }));
        let sock = socket_path("slow", &spec);
        let daemon = {
            let spec = spec.clone();
            std::thread::spawn(move || serve_daemon("slow", &spec, 30.0))
        };
        let ping = obj(json!({"op": "ping"}));
        let deadline = Instant::now() + Duration::from_secs(10);
        while sock_call(&sock, &ping, 1.0).is_err() {
            assert!(Instant::now() < deadline, "daemon did not start");
            std::thread::sleep(Duration::from_millis(50));
        }
        let error = sock_call(
            &sock,
            &obj(json!({"op": "call", "tool": "wait", "arguments": {}, "timeout": 0.5})),
            5.0,
        )
        .unwrap_err();
        assert!(
            error.0.contains("no answer from the server in 0.5 seconds"),
            "{}",
            error.0
        );
        assert_eq!(sock_call(&sock, &ping, 1.0).unwrap()["ok"], json!(true));
        sock_call(&sock, &obj(json!({"op": "stop"})), 2.0).unwrap();
        assert_eq!(daemon.join().unwrap(), 0);
    }
}
