//! Private, lifetime-bound MCP connections supplied by an ACP client. Parity port of
//! `acp_mcp.py`.
//!
//! Only names and a socket address are persisted. Connection details travel over private
//! pipes, never argv or config. A separate process group per server lets cancellation stop
//! HTTP requests as well as stdio server descendants. The worker subprocess is this same
//! binary under the hidden `__acp_mcp__` entry (the frozen desktop CLI's arrangement in
//! the original).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio as ProcStdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Map, Value};

use crate::mcp::{self, McpError, McpResult};
use crate::session;

#[cfg(windows)]
mod windows;

pub const MAX_BYTES: usize = 16 * 1024 * 1024;
pub const MARKER: &str = ".state/acp-mcp.json";

/// Server specs in order: (name, spec).
pub type Specs = Vec<(String, Map<String, Value>)>;

fn valid_name(name: &str) -> bool {
    // [A-Za-z0-9][A-Za-z0-9_.-]{0,127}
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 128
        && bytes[0].is_ascii_alphanumeric()
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn valid_header_name(name: &str) -> bool {
    // [!#$%&'*+.^_`|~0-9A-Za-z-]+
    !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                        | b'-'
                )
        })
}

/// urlsplit's checks as validate() applies them: HTTP(S), a host, no userinfo, no
/// fragment, no zero (or out-of-range) port.
fn valid_http_url(url: &str) -> bool {
    let Some((scheme, rest)) = url.split_once("://") else {
        return false;
    };
    if scheme != "http" && scheme != "https" {
        return false;
    }
    if rest.contains('#') {
        return false;
    }
    let authority = rest.split(['/', '?']).next().unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        match rest.split_once(']') {
            Some((host, tail)) => {
                let port = if tail.is_empty() {
                    None
                } else if let Some(port) = tail.strip_prefix(':') {
                    Some(port)
                } else {
                    return false;
                };
                (host, port)
            }
            None => return false,
        }
    } else {
        match authority.rsplit_once(':') {
            Some((host, port)) if !host.contains(':') => (host, Some(port)),
            _ => (authority, None),
        }
    };
    if host.is_empty() {
        return false;
    }
    match port {
        None => true,
        Some(port) => port
            .parse::<u32>()
            .is_ok_and(|port| port != 0 && port <= 65535),
    }
}

/// The ACP client's `mcpServers` list as specs, in order. Errors are Python's ValueError
/// messages; the ACP layer answers them without echoing the values.
pub fn validate(raw: Option<&Value>, cwd: &Path) -> Result<Specs, String> {
    let Some(raw) = raw.and_then(Value::as_array).filter(|raw| raw.len() <= 64) else {
        return Err("mcpServers must be a list of at most 64 servers.".into());
    };
    let mut out: Specs = Vec::new();
    let global_names: Vec<String> = mcp::servers(&session::load_settings())
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    for item in raw {
        let Some(item) = item.as_object() else {
            return Err("Each MCP server must be an object.".into());
        };
        let name = item.get("name").and_then(Value::as_str).unwrap_or_default();
        if !valid_name(name) {
            return Err("MCP names must use letters, digits, underscore, dot or hyphen.".into());
        }
        if out.iter().any(|(n, _)| n == name) || global_names.iter().any(|n| n == name) {
            return Err(
                "MCP server names must be unique and must not shadow global servers.".into(),
            );
        }
        let kind = item.get("type").and_then(Value::as_str).unwrap_or("stdio");
        let field = if kind == "http" { "headers" } else { "env" };
        let Some(pairs) = item.get(field).and_then(Value::as_array) else {
            return Err("MCP env/headers must be lists of name/value pairs.".into());
        };
        let mut values = Map::new();
        for pair in pairs {
            let pair = pair.as_object();
            let pair_name = pair.and_then(|p| p.get("name")).and_then(Value::as_str);
            let pair_value = pair.and_then(|p| p.get("value")).and_then(Value::as_str);
            let (Some(pair_name), Some(pair_value)) = (pair_name, pair_value) else {
                return Err("Invalid MCP env/header pair.".into());
            };
            if pair_name.is_empty()
                || values.contains_key(pair_name)
                || pair_name.contains('\0')
                || pair_value.contains('\0')
            {
                return Err("Invalid MCP env/header pair.".into());
            }
            if kind == "http"
                && (!valid_header_name(pair_name) || pair_value.contains(['\r', '\n']))
            {
                return Err("Invalid MCP HTTP header.".into());
            }
            values.insert(pair_name.to_string(), json!(pair_value));
        }
        let mut spec = Map::new();
        if kind == "http" {
            let Some(url) = item.get("url").and_then(Value::as_str) else {
                return Err("MCP HTTP servers require a URL.".into());
            };
            if !valid_http_url(url) {
                return Err("MCP URLs must use HTTP(S), without userinfo or fragments.".into());
            }
            spec.insert("url".into(), json!(url));
            spec.insert("headers".into(), Value::Object(values));
        } else if kind == "stdio" {
            let command = item.get("command").and_then(Value::as_str);
            let args = item.get("args").and_then(Value::as_array);
            let args_ok = args.is_some_and(|args| {
                args.iter()
                    .all(|a| a.as_str().is_some_and(|a| !a.contains('\0')))
            });
            if command.is_none_or(|c| c.is_empty() || c.contains('\0'))
                || !args_ok
                || values.keys().any(|key| key.contains('='))
            {
                return Err("MCP stdio servers require command, args and env.".into());
            }
            spec.insert("command".into(), json!(command.unwrap()));
            spec.insert("args".into(), Value::Array(args.unwrap().clone()));
            spec.insert("env".into(), Value::Object(values));
            spec.insert("cwd".into(), json!(cwd.to_string_lossy()));
        } else {
            return Err("Only MCP stdio and Streamable HTTP are supported, not legacy SSE.".into());
        }
        spec.insert("_literal".into(), json!(true));
        out.push((name.to_string(), spec));
    }
    Ok(out)
}

enum MetadataError {
    /// json.loads failed or the document is not an object (Python ValueError).
    Value,
    Io(std::io::Error),
}

fn metadata(directory: &Path) -> Result<Map<String, Value>, MetadataError> {
    match std::fs::read_to_string(directory.join("session.json")) {
        Ok(text) => match serde_json::from_str::<Value>(&text) {
            Ok(Value::Object(data)) => Ok(data),
            _ => Err(MetadataError::Value),
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
        Err(e) => Err(MetadataError::Io(e)),
    }
}

fn unreadable() -> McpError {
    McpError("The session MCP binding is unreadable; reconnect the ACP client.".into())
}

/// The persisted binding ({names, removed, socket}), or None when the session never had
/// ACP servers. Fails closed: a missing or unreadable marker for a session that once had
/// names is an error, never a silent fall back to global servers.
pub fn binding(directory: &Path, reconnect: bool) -> McpResult<Option<Map<String, Value>>> {
    let info = metadata(directory).map_err(|_| unreadable())?;
    let historic: Vec<Value> = match info.get("acp_mcp_names") {
        Some(Value::Array(names)) => names.clone(),
        _ => Vec::new(),
    };
    let mut data = match std::fs::read_to_string(directory.join(MARKER)) {
        Ok(text) => match serde_json::from_str::<Value>(&text) {
            Ok(Value::Object(data)) => data,
            _ => return Err(unreadable()),
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if !info.contains_key("acp_mcp_names") {
                return Ok(None);
            }
            if !reconnect {
                return Err(unreadable());
            }
            let mut data = Map::new();
            data.insert("names".into(), json!([]));
            data.insert("removed".into(), Value::Array(historic.clone()));
            data.insert("socket".into(), json!(""));
            data
        }
        Err(_) => return Err(unreadable()),
    };
    let names = data.get("names").and_then(Value::as_array).cloned();
    let socket_ok = data.get("socket").is_some_and(Value::is_string);
    let (Some(names), true) = (names, socket_ok) else {
        return Err(unreadable());
    };
    let removed = data
        .get("removed")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut all: Vec<String> = Vec::new();
    for name in names.iter().chain(removed.iter()).chain(historic.iter()) {
        match name.as_str() {
            Some(name) if valid_name(name) => all.push(name.to_string()),
            _ => return Err(unreadable()),
        }
    }
    let current: Vec<String> = names
        .iter()
        .filter_map(|n| n.as_str().map(str::to_string))
        .collect();
    let mut tombstones: Vec<String> = all
        .into_iter()
        .filter(|name| !current.contains(name))
        .collect();
    tombstones.sort();
    tombstones.dedup();
    data.insert(
        "removed".into(),
        Value::Array(tombstones.into_iter().map(Value::String).collect()),
    );
    Ok(Some(data))
}

/// Global servers overlaid with the session's ACP binding, in order. Tombstones prevent
/// removed client servers from silently becoming global servers on a later load.
pub fn servers(
    settings: &Map<String, Value>,
    directory: &Path,
) -> McpResult<Vec<(String, Map<String, Value>)>> {
    let mut known = mcp::servers(settings);
    if let Some(bound) = binding(directory, false)? {
        let names: Vec<String> = bound
            .get("names")
            .and_then(Value::as_array)
            .map(|names| {
                names
                    .iter()
                    .filter_map(|n| n.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let removed: Vec<String> = bound
            .get("removed")
            .and_then(Value::as_array)
            .map(|names| {
                names
                    .iter()
                    .filter_map(|n| n.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let socket = bound.get("socket").cloned().unwrap_or(Value::Null);
        for name in names.iter().chain(removed.iter()) {
            let mut spec = Map::new();
            spec.insert("_acp_socket".into(), socket.clone());
            spec.insert("_acp_removed".into(), json!(!names.contains(name)));
            match known.iter_mut().find(|(n, _)| n == name) {
                Some((_, existing)) => *existing = spec,
                None => known.push((name.clone(), spec)),
            }
        }
    }
    Ok(known)
}

/// The CLI side of a session server: each request is one line over the broker's socket.
pub struct Remote {
    pub name: String,
    spec: Map<String, Value>,
    pub timeout: f64,
}

impl Remote {
    pub fn new(name: &str, spec: &Map<String, Value>, timeout: f64) -> Self {
        Remote {
            name: name.to_string(),
            spec: spec.clone(),
            timeout,
        }
    }

    pub fn enter(&mut self) -> McpResult<()> {
        Ok(())
    }

    pub fn request(&mut self, method: &str, params: &Map<String, Value>) -> McpResult<Value> {
        if mcp::truthy(self.spec.get("_acp_removed")) {
            return Err(McpError(
                "This MCP server is no longer supplied by the ACP client.".into(),
            ));
        }
        let socket = self
            .spec
            .get("_acp_socket")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let mut payload = Map::new();
        payload.insert("name".into(), json!(self.name));
        payload.insert("method".into(), json!(method));
        payload.insert("timeout".into(), json!(self.timeout));
        for (k, v) in params {
            payload.insert(k.clone(), v.clone());
        }
        let failed = || {
            McpError("Session MCP request failed or disconnected; reconnect the ACP client.".into())
        };
        #[cfg(windows)]
        let data = windows::call(socket, &payload, self.timeout + 2.0).map_err(|_| failed())?;
        #[cfg(not(windows))]
        let data = mcp::sock_call(Path::new(socket), &payload, self.timeout + 2.0)
            .map_err(|_| failed())?;
        data.get("result").cloned().ok_or_else(failed)
    }

    pub fn tools(&mut self) -> McpResult<Vec<Map<String, Value>>> {
        match self.request("tools", &Map::new())? {
            Value::Array(tools) => Ok(tools
                .into_iter()
                .filter_map(|t| t.as_object().cloned())
                .collect()),
            _ => Ok(Vec::new()),
        }
    }

    pub fn call(
        &mut self,
        tool: &str,
        arguments: &Map<String, Value>,
    ) -> McpResult<Map<String, Value>> {
        let params: Map<String, Value> = json!({"tool": tool, "arguments": arguments})
            .as_object()
            .unwrap()
            .clone();
        match self.request("call", &params)? {
            Value::Object(result) => Ok(result),
            _ => Ok(Map::new()),
        }
    }
}

// ---- broker ------------------------------------------------------------------------------------------------------- //

struct SlotProc {
    proc: Option<Child>,
    stdin: Option<ChildStdin>,
    replies: Option<Receiver<Vec<u8>>>,
}

struct Slot {
    name: String,
    spec: Map<String, Value>,
    worker_cmd: Vec<String>,
    lock: Mutex<()>,
    guard: Mutex<SlotProc>,
    active: AtomicBool,
}

impl Slot {
    fn new(name: String, spec: Map<String, Value>, worker_cmd: Vec<String>) -> Self {
        Slot {
            name,
            spec,
            worker_cmd,
            lock: Mutex::new(()),
            guard: Mutex::new(SlotProc {
                proc: None,
                stdin: None,
                replies: None,
            }),
            active: AtomicBool::new(false),
        }
    }

    fn stop(&self) {
        let mut state = self.guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut proc) = state.proc.take() {
            // Killing the whole group also closes any browser/MCP descendants started by
            // the server.
            #[cfg(unix)]
            unsafe {
                libc::killpg(proc.id() as i32, libc::SIGKILL);
            }
            #[cfg(not(unix))]
            let _ = proc.kill();
            let _ = proc.wait();
        }
        state.stdin = None;
    }

    fn request(&self, msg: &Map<String, Value>, allowed: &dyn Fn() -> bool) -> McpResult<Value> {
        // Do not execute queued tool calls after their CLI process has timed out or its
        // turn was cancelled.
        let _held = match self.lock.try_lock() {
            Ok(held) => held,
            Err(_) => return Err(McpError("This session MCP server is busy.".into())),
        };
        let outcome = self.request_locked(msg, allowed);
        self.active.store(false, Ordering::SeqCst);
        if outcome.is_err() {
            self.stop();
        }
        outcome
    }

    fn request_locked(
        &self,
        msg: &Map<String, Value>,
        allowed: &dyn Fn() -> bool,
    ) -> McpResult<Value> {
        let replies = {
            let mut state = self.guard.lock().unwrap_or_else(|e| e.into_inner());
            if !allowed() {
                return Err(McpError("Session MCP request cancelled.".into()));
            }
            self.active.store(true, Ordering::SeqCst);
            if state.proc.is_none() {
                let mut command = Command::new(&self.worker_cmd[0]);
                command
                    .args(&self.worker_cmd[1..])
                    .stdin(ProcStdio::piped())
                    .stdout(ProcStdio::piped())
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
                let mut proc = command
                    .spawn()
                    .map_err(|e| McpError(format!("worker did not start: {e}")))?;
                let mut stdin = proc.stdin.take().expect("piped stdin");
                let stdout = proc.stdout.take().expect("piped stdout");
                let hello = json!({"name": self.name, "spec": self.spec});
                stdin
                    .write_all(format!("{}\n", mcp::py_json_dumps(&hello, true, false)).as_bytes())
                    .map_err(|e| McpError(e.to_string()))?;
                let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(1);
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stdout);
                    loop {
                        match read_line_capped(&mut reader, MAX_BYTES + 1) {
                            Ok(line) if !line.is_empty() => {
                                if tx.send(line).is_err() {
                                    return;
                                }
                            }
                            _ => break,
                        }
                    }
                    let _ = tx.try_send(Vec::new());
                });
                state.proc = Some(proc);
                state.stdin = Some(stdin);
                state.replies = Some(rx);
            }
            let line = format!(
                "{}\n",
                mcp::py_json_dumps(&Value::Object(msg.clone()), true, false)
            );
            let stdin = state.stdin.as_mut().expect("worker stdin");
            stdin
                .write_all(line.as_bytes())
                .and_then(|()| stdin.flush())
                .map_err(|e| McpError(e.to_string()))?;
            state.replies.take().expect("replies channel")
        };
        let timeout = msg
            .get("timeout")
            .and_then(Value::as_f64)
            .unwrap_or(120.0)
            .clamp(0.1, 120.0);
        let raw = match replies.recv_timeout(Duration::from_secs_f64(timeout)) {
            Ok(raw) => raw,
            Err(RecvTimeoutError::Timeout) => {
                // Put the channel back before the caller stops the worker, as the
                // original's queue stays with the slot.
                self.restore_replies(replies);
                return Err(McpError("Session MCP request timed out.".into()));
            }
            Err(RecvTimeoutError::Disconnected) => Vec::new(),
        };
        self.restore_replies(replies);
        let result: Value = serde_json::from_slice(&raw)
            .map_err(|_| McpError("Session MCP request failed.".into()))?;
        if result.get("error").is_some() {
            return Err(McpError("Session MCP request failed.".into()));
        }
        result
            .get("result")
            .cloned()
            .ok_or_else(|| McpError("Session MCP request failed.".into()))
    }

    fn restore_replies(&self, replies: Receiver<Vec<u8>>) {
        let mut state = self.guard.lock().unwrap_or_else(|e| e.into_inner());
        if state.proc.is_some() && state.replies.is_none() {
            state.replies = Some(replies);
        }
    }
}

/// One line, at most `cap` bytes kept (Python's `readline(MAX_BYTES + 1)`).
fn read_line_capped(reader: &mut impl BufRead, cap: usize) -> std::io::Result<Vec<u8>> {
    let mut line = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            break;
        }
        let take = available
            .iter()
            .position(|b| *b == b'\n')
            .map_or(available.len(), |at| at + 1);
        let room = cap.saturating_sub(line.len());
        line.extend_from_slice(&available[..take.min(room)]);
        reader.consume(take);
        if take <= room && line.ends_with(b"\n") {
            break;
        }
        if line.len() >= cap {
            break;
        }
    }
    Ok(line)
}

#[derive(Debug)]
pub enum BrokerError {
    /// Python ValueError: the ACP layer answers -32602 without echoing values.
    Value(String),
    Other(String),
}

impl std::fmt::Display for BrokerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BrokerError::Value(m) | BrokerError::Other(m) => write!(f, "{m}"),
        }
    }
}

/// The flocked `acp.lock` lease. Unlock explicitly on drop: closing the fd alone
/// does not release a flock while a duplicate fd exists, and any subprocess forked
/// while the broker is alive holds such a duplicate until it execs — without the
/// explicit unlock an immediate rebind can be refused as already connected.
struct Lease(std::fs::File);

impl Drop for Lease {
    fn drop(&mut self) {
        crate::osutil::unlock_file(&self.0);
    }
}

struct BrokerInner {
    slots: HashMap<String, Arc<Slot>>,
    closed: AtomicBool,
    epoch: AtomicU64,
    capacity: Mutex<usize>,
    lease: Mutex<Option<Lease>>,
    root: PathBuf,
}

pub struct Broker {
    inner: Arc<BrokerInner>,
    pub directory: PathBuf,
    pub path: PathBuf,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

fn worker_command() -> Vec<String> {
    // The Rust binary has no -m: its hidden entry runs the worker, as the frozen
    // desktop CLI's does in the original.
    vec![
        std::env::current_exe()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        "__acp_mcp__".to_string(),
    ]
}

/// Write the session's ACP binding (`session.json` name history plus the transient
/// marker with the endpoint). Used by Unix brokers and by the no-op non-Unix broker
/// when the client supplied no MCP servers, so tombstones stay consistent everywhere.
fn persist_binding(
    directory: &Path,
    specs: &[(String, Map<String, Value>)],
    socket: &str,
) -> Result<(), BrokerError> {
    let old = binding(directory, true)
        .map_err(|e| BrokerError::Other(e.0))?
        .unwrap_or_default();
    let old_names: Vec<String> = ["names", "removed"]
        .iter()
        .flat_map(|key| {
            old.get(*key)
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
        })
        .filter_map(|n| n.as_str().map(str::to_string))
        .collect();
    let mut removed: Vec<String> = old_names
        .into_iter()
        .filter(|name| !specs.iter().any(|(n, _)| n == name))
        .collect();
    removed.sort();
    removed.dedup();
    // Keep names outside transient state too: losing the socket marker must
    // not enable global fallback.
    let mut info = match metadata(directory) {
        Ok(info) => info,
        Err(MetadataError::Value) => {
            return Err(BrokerError::Value(
                "Invalid session or MCP configuration.".into(),
            ))
        }
        Err(MetadataError::Io(e)) => return Err(BrokerError::Other(e.to_string())),
    };
    let mut all_names: Vec<String> = removed
        .iter()
        .cloned()
        .chain(specs.iter().map(|(name, _)| name.clone()))
        .collect();
    all_names.sort();
    all_names.dedup();
    info.insert(
        "acp_mcp_names".into(),
        Value::Array(all_names.into_iter().map(Value::String).collect()),
    );
    session::_atomic_write_json(&directory.join("session.json"), &Value::Object(info))
        .map_err(|e| BrokerError::Other(e.to_string()))?;
    let marker = json!({
        "socket": socket,
        "names": specs.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>(),
        "removed": removed,
    });
    session::_atomic_write_json(&directory.join(MARKER), &marker)
        .map_err(|e| BrokerError::Other(e.to_string()))?;
    Ok(())
}

impl Broker {
    pub fn new(
        directory: &Path,
        specs: Vec<(String, Map<String, Value>)>,
    ) -> Result<Self, BrokerError> {
        #[cfg(windows)]
        {
            return windows::start(directory, specs, worker_command());
        }
        #[cfg(not(windows))]
        {
            Self::with_worker(directory, specs, worker_command())
        }
    }

    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.inner.slots.keys().cloned().collect();
        names.sort();
        names
    }

    fn slot_request(&self, server: &str, mut message: Map<String, Value>) -> McpResult<Value> {
        let slot = self
            .inner
            .slots
            .get(server)
            .cloned()
            .ok_or_else(|| McpError("Unknown session MCP server.".into()))?;
        message.insert("name".into(), json!(server));
        let inner = Arc::clone(&self.inner);
        let epoch = inner.epoch.load(Ordering::SeqCst);
        slot.request(&message, &|| {
            !inner.closed.load(Ordering::SeqCst) && inner.epoch.load(Ordering::SeqCst) == epoch
        })
    }

    /// List tools directly from one ACP-injected MCP server, without a shell/CLI hop.
    pub fn tools(&self, server: &str) -> McpResult<Vec<Map<String, Value>>> {
        let result = self.slot_request(
            server,
            json!({"method": "tools"})
                .as_object()
                .cloned()
                .unwrap_or_default(),
        )?;
        match result {
            Value::Array(rows) => Ok(rows
                .into_iter()
                .filter_map(|row| row.as_object().cloned())
                .collect()),
            _ => Ok(Vec::new()),
        }
    }

    /// Call one ACP-injected MCP tool with structured JSON arguments.
    pub fn call(
        &self,
        server: &str,
        tool: &str,
        arguments: &Map<String, Value>,
    ) -> McpResult<Map<String, Value>> {
        let result = self.slot_request(
            server,
            json!({"method": "call", "tool": tool, "arguments": arguments})
                .as_object()
                .cloned()
                .unwrap_or_default(),
        )?;
        match result {
            Value::Object(result) => Ok(result),
            _ => Ok(Map::new()),
        }
    }

    #[cfg(not(unix))]
    fn with_worker(
        directory: &Path,
        specs: Vec<(String, Map<String, Value>)>,
        _worker_cmd: Vec<String>,
    ) -> Result<Self, BrokerError> {
        // Native Windows has no Unix-socket broker yet. With no session MCP servers
        // the broker is a no-op that still records the empty binding/tombstones, so
        // `session/new` and `session/load` work for ordinary Mira sessions.
        if !specs.is_empty() {
            return Err(BrokerError::Other(
                "session MCP requires named pipes or loopback TCP on Windows (not implemented)"
                    .into(),
            ));
        }
        let state = directory.join(".state");
        std::fs::create_dir_all(&state).map_err(|e| BrokerError::Other(e.to_string()))?;
        persist_binding(directory, &specs, "")?;
        let inner = Arc::new(BrokerInner {
            slots: HashMap::new(),
            closed: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
            capacity: Mutex::new(32),
            lease: Mutex::new(None),
            root: PathBuf::new(),
        });
        Ok(Broker {
            inner,
            directory: directory.to_path_buf(),
            path: PathBuf::new(),
            thread: Mutex::new(None),
        })
    }

    #[cfg(unix)]
    fn with_worker(
        directory: &Path,
        specs: Vec<(String, Map<String, Value>)>,
        worker_cmd: Vec<String>,
    ) -> Result<Self, BrokerError> {
        let state = directory.join(".state");
        std::fs::create_dir_all(&state).map_err(|e| BrokerError::Other(e.to_string()))?;
        // read+write, not append: LockFileEx needs GENERIC_READ/WRITE on Windows.
        let lease = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .truncate(false)
            .create(true)
            .open(state.join("acp.lock"))
            .map_err(|e| BrokerError::Other(e.to_string()))?;
        if crate::osutil::lock_file(&lease, true, false).is_err() {
            return Err(BrokerError::Value(
                "This session is already connected to another ACP client.".into(),
            ));
        }
        let lease = Lease(lease);
        let slots: HashMap<String, Arc<Slot>> = specs
            .iter()
            .map(|(name, spec)| {
                (
                    name.clone(),
                    Arc::new(Slot::new(name.clone(), spec.clone(), worker_cmd.clone())),
                )
            })
            .collect();
        let setup =
            (|| -> Result<(PathBuf, PathBuf, std::os::unix::net::UnixListener), BrokerError> {
                let root =
                    mkdtemp_tmp("freehand-acp-").map_err(|e| BrokerError::Other(e.to_string()))?;
                let path = root.join("mcp.sock");
                let listener = match std::os::unix::net::UnixListener::bind(&path) {
                    Ok(listener) => listener,
                    Err(e) => {
                        let _ = std::fs::remove_dir_all(&root);
                        return Err(BrokerError::Other(e.to_string()));
                    }
                };
                if let Err(e) = persist_binding(directory, &specs, &path.to_string_lossy()) {
                    drop(listener);
                    let _ = std::fs::remove_dir_all(&root);
                    return Err(e);
                }
                Ok((root, path, listener))
            })();
        let (root, path, listener) = match setup {
            Ok(parts) => parts,
            Err(e) => {
                drop(lease);
                return Err(e);
            }
        };
        let inner = Arc::new(BrokerInner {
            slots,
            closed: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
            capacity: Mutex::new(32),
            lease: Mutex::new(Some(lease)),
            root: root.clone(),
        });
        let serve_inner = Arc::clone(&inner);
        let thread = std::thread::Builder::new()
            .name("freehand-acp-mcp".into())
            .spawn(move || serve(listener, serve_inner))
            .map_err(|e| BrokerError::Other(e.to_string()))?;
        Ok(Broker {
            inner,
            directory: directory.to_path_buf(),
            path,
            thread: Mutex::new(Some(thread)),
        })
    }

    pub fn cancel(&self) {
        self.inner.epoch.fetch_add(1, Ordering::SeqCst);
        for slot in self.inner.slots.values() {
            if slot.active.load(Ordering::SeqCst) {
                slot.stop();
            }
        }
    }

    pub fn close(&self) {
        self.inner.closed.store(true, Ordering::SeqCst);
        for slot in self.inner.slots.values() {
            slot.stop();
        }
        if let Some(thread) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = thread.join();
        }
        if !self.inner.root.as_os_str().is_empty() {
            let _ = std::fs::remove_dir_all(&self.inner.root);
        }
        let mut lease = self.inner.lease.lock().unwrap_or_else(|e| e.into_inner());
        *lease = None;
    }

    #[cfg(test)]
    fn root(&self) -> &Path {
        &self.inner.root
    }

    #[cfg(all(test, unix))]
    fn lease_fd(&self) -> std::os::unix::io::RawFd {
        use std::os::unix::io::AsRawFd;
        self.inner
            .lease
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .expect("lease held")
            .0
            .as_raw_fd()
    }

    #[cfg(test)]
    fn slot_proc_alive(&self, name: &str) -> bool {
        let Some(slot) = self.inner.slots.get(name) else {
            return false;
        };
        let mut state = slot.guard.lock().unwrap_or_else(|e| e.into_inner());
        match state.proc.as_mut() {
            Some(proc) => proc.try_wait().ok().flatten().is_none(),
            None => false,
        }
    }
}

fn mkdtemp_tmp(prefix: &str) -> std::io::Result<PathBuf> {
    // Python: tempfile.mkdtemp(prefix="freehand-acp-", dir="/tmp")
    for n in 0..1000 {
        let path = PathBuf::from(format!(
            "/tmp/{prefix}{}-{}-{n}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default()
        ));
        match std::fs::create_dir(&path) {
            Ok(()) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700));
                }
                return Ok(path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "no temp dir",
    ))
}

#[cfg(unix)]
fn serve(listener: std::os::unix::net::UnixListener, inner: Arc<BrokerInner>) {
    let _ = listener.set_nonblocking(true);
    while !inner.closed.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((conn, _)) => {
                {
                    let mut capacity = inner.capacity.lock().unwrap_or_else(|e| e.into_inner());
                    if *capacity == 0 {
                        drop(conn);
                        continue;
                    }
                    *capacity -= 1;
                }
                let epoch = inner.epoch.load(Ordering::SeqCst);
                let inner = Arc::clone(&inner);
                std::thread::spawn(move || {
                    handle(conn, epoch, &inner);
                    let mut capacity = inner.capacity.lock().unwrap_or_else(|e| e.into_inner());
                    *capacity += 1;
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => break,
        }
    }
}

#[cfg(unix)]
fn handle(mut conn: std::os::unix::net::UnixStream, epoch: u64, inner: &BrokerInner) {
    let _ = conn.set_read_timeout(Some(Duration::from_secs(5)));
    let answer = (|| -> Value {
        let Ok(clone) = conn.try_clone() else {
            return generic_error();
        };
        let mut reader = BufReader::new(clone);
        let Ok(line) = read_line_capped(&mut reader, MAX_BYTES + 1) else {
            return generic_error();
        };
        let msg: Map<String, Value> = match serde_json::from_slice::<Value>(&line) {
            Ok(Value::Object(msg)) => msg,
            _ => return generic_error(),
        };
        if inner.closed.load(Ordering::SeqCst) {
            return Value::Null;
        }
        let name = msg.get("name").and_then(Value::as_str).unwrap_or_default();
        let Some(slot) = inner.slots.get(name) else {
            return generic_error();
        };
        // Servers can put authorization headers or URLs in their errors. Never echo
        // those to the model.
        match slot.request(&msg, &|| {
            !inner.closed.load(Ordering::SeqCst) && inner.epoch.load(Ordering::SeqCst) == epoch
        }) {
            Ok(result) => json!({"result": result}),
            Err(_) => generic_error(),
        }
    })();
    if !answer.is_null() {
        let _ =
            conn.write_all(format!("{}\n", mcp::py_json_dumps(&answer, true, false)).as_bytes());
    }
}

fn generic_error() -> Value {
    json!({"error": "Session MCP request failed."})
}

/// The worker subprocess: one MCP client, requests as lines on stdin, replies on stdout.
/// Connection details arrive over this private pipe, never argv or config.
pub fn worker() -> i32 {
    let stdin = std::io::stdin();
    let mut input = BufReader::new(stdin.lock());
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    match worker_io(&mut input, &mut output) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}

fn worker_io(input: &mut impl BufRead, output: &mut impl Write) -> Result<(), String> {
    let hello_line = read_line_capped(input, MAX_BYTES + 1).map_err(|e| e.to_string())?;
    let hello: Map<String, Value> = match serde_json::from_slice::<Value>(&hello_line) {
        Ok(Value::Object(hello)) => hello,
        _ => return Err("bad hello".into()),
    };
    let name = hello
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let spec = hello
        .get("spec")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut client = mcp::Client::new(&name, &spec, mcp::TIMEOUT_S).map_err(|e| e.0)?;
    client.enter().map_err(|e| e.0)?;
    loop {
        let line = read_line_capped(input, MAX_BYTES + 1).map_err(|e| e.to_string())?;
        if line.is_empty() {
            break;
        }
        let reply = (|| -> Value {
            let msg: Map<String, Value> = match serde_json::from_slice::<Value>(&line) {
                Ok(Value::Object(msg)) => msg,
                _ => return generic_error(),
            };
            let result = match msg.get("method").and_then(Value::as_str) {
                Some("tools") => client.tools().map(|tools| json!(tools)).map_err(|e| e.0),
                _ => {
                    let tool = msg.get("tool").and_then(Value::as_str).unwrap_or_default();
                    let arguments = msg
                        .get("arguments")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    client
                        .call(tool, &arguments)
                        .map(|result| json!(result))
                        .map_err(|e| e.0)
                }
            };
            match result {
                Ok(result) => json!({"result": result}),
                Err(_) => generic_error(),
            }
        })();
        output
            .write_all(format!("{}\n", mcp::py_json_dumps(&reply, true, false)).as_bytes())
            .and_then(|()| output.flush())
            .map_err(|e| e.to_string())?;
    }
    client.close();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn temp_root(tag: &str) -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "freehand-acp-mcp-test-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn home_root(tag: &str) -> (PathBuf, crate::session::TestEnvGuard) {
        let root = temp_root(tag);
        let guard = crate::session::test_env_guard(&root.join("home"));
        (root, guard)
    }

    #[test]
    fn invalid_configs_are_rejected_without_echoing_values() {
        let (root, _guard) = home_root("invalid");
        for spec in [
            json!({"name": "bad name", "command": "x", "args": [], "env": []}),
            json!({"name": "host", "type": "sse", "url": "http://localhost", "headers": []}),
            json!({"name": "host", "type": "http", "url": "file:///etc/hosts", "headers": []}),
            json!({"name": "host", "type": "http",
                   "url": "http://user:pass@localhost", "headers": []}),
            json!({"name": "host", "command": "x", "args": [7], "env": []}),
            json!({"name": "host", "command": "x", "args": [],
                   "env": [{"name": "x=y", "value": "z"}]}),
            json!({"name": "host", "type": "http", "url": "http://localhost:0", "headers": []}),
            json!({"name": "host", "type": "http", "url": "http://localhost/#frag",
                   "headers": []}),
        ] {
            assert!(validate(Some(&json!([spec])), &root).is_err());
        }
        assert!(validate(None, &root).is_err());
        assert!(validate(Some(&json!({})), &root).is_err());
    }

    #[test]
    fn multiline_env_is_literal_but_header_injection_is_rejected() {
        let (root, _guard) = home_root("literal");
        let value = "line-one\n${LITERAL}\r\nline-three";
        let specs = validate(
            Some(&json!([{"name": "host", "command": "x", "args": [],
                          "env": [{"name": "MULTILINE", "value": value}]}])),
            &root,
        )
        .unwrap();
        assert_eq!(specs[0].1["env"]["MULTILINE"], json!(value));
        assert_eq!(specs[0].1["_literal"], json!(true));
        assert_eq!(specs[0].1["cwd"], json!(root.to_string_lossy()));
        for (name, value) in [
            ("Authorization", "one\r\nX-Injected: two"),
            ("Bad Name", "value"),
            ("Bad:Name", "x"),
        ] {
            let spec = json!({"name": "host", "type": "http", "url": "http://localhost",
                              "headers": [{"name": name, "value": value}]});
            assert!(validate(Some(&json!([spec])), &root).is_err());
        }
    }

    #[test]
    fn global_collisions_and_invalid_binding_fail_closed() {
        let (root, _guard) = home_root("collision");
        session::save_setting("mcp_servers", json!({"host": {"command": "x"}})).unwrap();
        let error = validate(
            Some(&json!([{"name": "host", "command": "x", "args": [], "env": []}])),
            &root,
        )
        .unwrap_err();
        assert!(error.contains("shadow"), "{error}");
        let marker = root.join(MARKER);
        std::fs::create_dir_all(marker.parent().unwrap()).unwrap();
        std::fs::write(&marker, "not JSON").unwrap();
        let error = servers(&session::load_settings(), &root).unwrap_err();
        assert!(error.0.contains("unreadable"), "{}", error.0);
    }

    /// A worker stand-in: speaks the broker's line protocol, answers from the spec it was
    /// handed (proving the spec travelled over the pipe), and can block on a call.
    const FAKE_WORKER: &str = r#"
import json, sys, time
hello = json.loads(sys.stdin.readline())
spec = hello["spec"]
label = (spec.get("env") or {}).get("LABEL") or (spec.get("headers") or {}).get("X-Label") or "?"
for line in sys.stdin:
    msg = json.loads(line)
    if msg["method"] == "tools":
        reply = {"result": [{"name": "echo", "inputSchema": {"type": "object"}}]}
    elif (msg.get("arguments") or {}).get("slow"):
        time.sleep(30)
        reply = {"result": {"content": [{"type": "text", "text": "late"}]}}
    elif (msg.get("arguments") or {}).get("fail"):
        reply = {"error": "Session MCP request failed."}
    else:
        reply = {"result": {"content": [{"type": "text", "text": label}]}}
    sys.stdout.write(json.dumps(reply) + "\n")
    sys.stdout.flush()
"#;

    fn broker_with_fake_worker(
        directory: &Path,
        specs: Vec<(String, Map<String, Value>)>,
    ) -> Broker {
        let script = directory.join("fake_worker.py");
        std::fs::write(&script, FAKE_WORKER).unwrap();
        Broker::with_worker(
            directory,
            specs,
            vec!["python3".into(), script.to_string_lossy().into_owned()],
        )
        .map_err(|e| e.to_string())
        .unwrap()
    }

    fn remote(directory: &Path, name: &str) -> Remote {
        let known = servers(&session::load_settings(), directory).unwrap();
        let spec = known
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, spec)| spec.clone())
            .unwrap();
        mcp::open_client(name, &spec, 3.0)
            .map(|client| match client {
                mcp::AnyClient::Remote(remote) => remote,
                _ => panic!("expected a remote client"),
            })
            .unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn two_sessions_same_name_are_isolated_and_stale_fails() {
        let (root, _guard) = home_root("isolated");
        let one = root.join("one");
        let two = root.join("two");
        std::fs::create_dir_all(&one).unwrap();
        std::fs::create_dir_all(&two).unwrap();
        let spec = |label: &str| {
            validate(
                Some(&json!([{"name": "host", "command": "x", "args": [],
                              "env": [{"name": "LABEL", "value": label}]}])),
                &root,
            )
            .unwrap()
        };
        let b1 = broker_with_fake_worker(&one, spec("one"));
        let b2 = broker_with_fake_worker(&two, spec("two"));
        assert_eq!(b1.names(), vec!["host"]);
        assert_eq!(b1.tools("host").unwrap()[0]["name"], json!("echo"));
        let structured = obj(json!({"text": "逗号, 分号; 引号\\\" 不经过 shell"}));
        assert_eq!(
            mcp::result_text(&b1.call("host", "echo", &structured).unwrap(), None),
            "one"
        );
        let mut c1 = remote(&one, "host");
        let mut c2 = remote(&two, "host");
        assert_eq!(c1.tools().unwrap()[0]["name"], json!("echo"));
        assert_eq!(c2.tools().unwrap()[0]["name"], json!("echo"));
        assert_eq!(
            mcp::result_text(&c1.call("echo", &Map::new()).unwrap(), None),
            "one"
        );
        assert_eq!(
            mcp::result_text(&c2.call("echo", &Map::new()).unwrap(), None),
            "two"
        );
        assert_eq!(
            mcp::result_text(&c1.call("echo", &Map::new()).unwrap(), None),
            "one"
        );
        // Nothing about the connection is persisted beyond names and the socket.
        for directory in [&one, &two] {
            let marker = std::fs::read_to_string(directory.join(MARKER)).unwrap();
            assert!(!marker.contains("LABEL"), "{marker}");
            let info = std::fs::read_to_string(directory.join("session.json")).unwrap();
            assert!(info.contains("acp_mcp_names"), "{info}");
        }
        assert!(!session::settings_path().exists());
        let root1 = b1.root().to_path_buf();
        let root2 = b2.root().to_path_buf();
        b1.close();
        b2.close();
        assert!(!root1.exists() && !root2.exists());
        let mut stale = remote(&one, "host");
        let error = stale.tools().unwrap_err();
        assert!(error.0.contains("reconnect"), "{}", error.0);
    }

    #[cfg(unix)]
    #[test]
    fn rebinding_changes_endpoint_and_removed_name_never_falls_back() {
        let (root, _guard) = home_root("rebind");
        let spec = |label: &str| {
            validate(
                Some(&json!([{"name": "host", "command": "x", "args": [],
                              "env": [{"name": "LABEL", "value": label}]}])),
                &root,
            )
            .unwrap()
        };
        let broker = broker_with_fake_worker(&root, spec("old"));
        assert_eq!(
            mcp::result_text(
                &remote(&root, "host").call("echo", &Map::new()).unwrap(),
                None
            ),
            "old"
        );
        broker.close();
        let broker = broker_with_fake_worker(&root, spec("new"));
        assert_eq!(
            mcp::result_text(
                &remote(&root, "host").call("echo", &Map::new()).unwrap(),
                None
            ),
            "new"
        );
        broker.close();
        let broker = broker_with_fake_worker(&root, Vec::new());
        session::save_setting(
            "mcp_servers",
            json!({"host": {"url": "http://127.0.0.1:9/mcp"}}),
        )
        .unwrap();
        let error = remote(&root, "host").tools().unwrap_err();
        assert!(error.0.contains("no longer"), "{}", error.0);
        broker.close();
    }

    /// A process forked while the broker holds its lease (any subprocess spawn in a
    /// parallel test, or the slot worker itself) keeps a duplicate of the lease fd
    /// until it execs. Closing the broker's own fd does not release the flock while
    /// that duplicate exists, so close must unlock explicitly or an immediate
    /// rebind is refused as "already connected".
    #[cfg(unix)]
    #[test]
    fn closing_broker_releases_lease_even_if_fd_was_duplicated() {
        let (root, _guard) = home_root("lease-dup");
        let broker = broker_with_fake_worker(&root, Vec::new());
        let dup = unsafe { libc::dup(broker.lease_fd()) };
        assert!(dup >= 0);
        broker.close();
        let broker = broker_with_fake_worker(&root, Vec::new());
        broker.close();
        unsafe { libc::close(dup) };
    }

    #[cfg(unix)]
    #[test]
    fn missing_binding_fails_closed_and_can_be_reconnected() {
        let (root, _guard) = home_root("missing");
        let specs = validate(
            Some(&json!([{"name": "host", "command": "python3", "args": [], "env": []}])),
            &root,
        )
        .unwrap();
        let broker = broker_with_fake_worker(&root, specs);
        broker.close();
        std::fs::remove_file(root.join(MARKER)).unwrap();
        session::save_setting("mcp_servers", json!({"host": {"command": "must-not-run"}})).unwrap();
        let error = servers(&session::load_settings(), &root).unwrap_err();
        assert!(error.0.contains("reconnect"), "{}", error.0);
        let broker = broker_with_fake_worker(&root, Vec::new());
        let error = remote(&root, "host").tools().unwrap_err();
        assert!(error.0.contains("no longer"), "{}", error.0);
        broker.close();
    }

    #[cfg(unix)]
    #[test]
    fn cancel_stops_a_blocked_request_before_returning() {
        let (root, _guard) = home_root("cancel");
        let specs = validate(
            Some(&json!([{"name": "host", "command": "x", "args": [], "env": []}])),
            &root,
        )
        .unwrap();
        let broker = Arc::new(broker_with_fake_worker(&root, specs));
        let directory = root.clone();
        let worker = std::thread::spawn(move || {
            let mut client = remote(&directory, "host");
            let arguments = json!({"slow": true}).as_object().unwrap().clone();
            client.call("echo", &arguments).map(|_| ()).map_err(|e| e.0)
        });
        // Wait until the worker process is up and the call is blocked in it.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !broker.slot_proc_alive("host") {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(20));
        }
        std::thread::sleep(Duration::from_millis(300));
        broker.cancel();
        assert!(!broker.slot_proc_alive("host"));
        let outcome = worker.join().unwrap();
        assert!(outcome.is_err(), "{outcome:?}");
        broker.close();
    }

    #[cfg(unix)]
    #[test]
    fn owner_cannot_be_stolen_and_processes_are_reaped() {
        let (root, _guard) = home_root("owner");
        let specs = validate(
            Some(&json!([{"name": "host", "command": "x", "args": [], "env": []}])),
            &root,
        )
        .unwrap();
        let broker = broker_with_fake_worker(&root, specs);
        assert_eq!(remote(&root, "host").tools().unwrap().len(), 1);
        assert!(broker.slot_proc_alive("host"));
        match Broker::with_worker(&root, Vec::new(), vec!["python3".into()]) {
            Err(BrokerError::Value(message)) => {
                assert!(message.contains("already connected"), "{message}")
            }
            _ => panic!("second broker must be refused"),
        }
        broker.close();
        assert!(!broker.slot_proc_alive("host"));
    }

    #[test]
    fn failed_broker_setup_releases_lease_and_socket() {
        let (root, _guard) = home_root("failed-setup");
        // session.json as a directory: metadata() fails after the socket is bound.
        std::fs::create_dir_all(root.join("session.json")).unwrap();
        assert!(Broker::with_worker(&root, Vec::new(), vec!["python3".into()]).is_err());
        std::fs::remove_dir_all(root.join("session.json")).unwrap();
        let broker = broker_with_fake_worker(&root, Vec::new());
        broker.close();
    }

    #[cfg(unix)]
    #[test]
    fn worker_io_serves_tools_and_call_over_the_pipe() {
        let (root, _guard) = home_root("worker");
        let script = root.join("fake_mcp.py");
        std::fs::write(
            &script,
            "import json, sys\n\
             for line in sys.stdin:\n\
             \x20   m = json.loads(line)\n\
             \x20   if m.get('method') == 'initialize':\n\
             \x20       result = {'protocolVersion': '2025-06-18', 'capabilities': {}}\n\
             \x20   elif m.get('method') == 'tools/list':\n\
             \x20       result = {'tools': [{'name': 'echo'}]}\n\
             \x20   elif m.get('method') == 'tools/call':\n\
             \x20       result = {'content': [{'type': 'text', 'text': m['params']['arguments']['text']}]}\n\
             \x20   else:\n\
             \x20       continue\n\
             \x20   print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': result}), flush=True)\n",
        )
        .unwrap();
        let hello = json!({"name": "host", "spec": {
            "command": "python3", "args": [script.to_string_lossy()], "env": {},
            "_literal": true,
        }});
        let input = format!(
            "{hello}\n{{\"method\": \"tools\", \"timeout\": 5}}\n\
             {{\"method\": \"call\", \"tool\": \"echo\", \"arguments\": {{\"text\": \"hi\"}}, \"timeout\": 5}}\n"
        );
        let mut output: Vec<u8> = Vec::new();
        worker_io(&mut std::io::Cursor::new(input.into_bytes()), &mut output).unwrap();
        let replies: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(replies[0]["result"][0]["name"], json!("echo"));
        assert_eq!(replies[1]["result"]["content"][0]["text"], json!("hi"));
    }

    #[cfg(not(unix))]
    #[test]
    fn non_unix_empty_binding_works_and_keeps_tombstones() {
        let (root, _guard) = home_root("non-unix");
        // A session that once bound a client MCP server: dropping it must stay a tombstone.
        std::fs::write(
            root.join("session.json"),
            json!({"id": "s", "acp_mcp_names": ["host"]}).to_string(),
        )
        .unwrap();
        let broker = Broker::new(&root, Vec::new()).unwrap();
        let marker: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(MARKER)).unwrap()).unwrap();
        assert_eq!(marker["socket"], json!(""));
        assert_eq!(marker["names"], json!([]));
        assert_eq!(marker["removed"], json!(["host"]));
        let info = session::load_settings();
        let known = servers(&info, &root).unwrap();
        let (_, spec) = known.iter().find(|(n, _)| n == "host").unwrap();
        assert_eq!(spec["_acp_removed"], json!(true));
        broker.close();

        let empty = temp_root("non-unix-empty");
        Broker::new(&empty, Vec::new()).unwrap().close();
        match Broker::new(&empty, vec![("host".into(), Map::new())]) {
            Err(error) => assert!(
                error
                    .to_string()
                    .contains("requires named pipes or loopback TCP"),
                "{error}"
            ),
            Ok(_) => panic!("session MCP specs must be rejected on non-Unix"),
        }
    }
}
