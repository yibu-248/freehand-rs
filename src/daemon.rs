//! The browser interface's server kept running in the background, for the desktop app.
//!
//! Quitting the app (or closing its window) leaves the server, and every turn running in it, going; opening the app
//! again finds the server through ~/.freehand/web.json and shows the same page. The server ends by itself once nothing
//! has run in it and no page has been open for `idle_s()`. A server of an older build is replaced when it is idle, and
//! kept (and used) while it is working, so an update never cuts a running turn.
//!
//! Port of `daemon.py`: [`serve`] runs the real server (server.rs) behind the
//! [`BackgroundServer`] trait in [`serve_with`].

use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read as _, Write as _};
use std::net::{TcpStream, ToSocketAddrs as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};

use crate::agent;
use crate::auth;

/// A server with nothing running and no page open this long ends (`FREEHAND_WEB_IDLE_S`: for tests).
///
/// Python reads the environment once at import; this reads it per call, which only differs for a process that
/// changes its own environment after starting.
pub fn idle_s() -> f64 {
    std::env::var("FREEHAND_WEB_IDLE_S")
        .ok()
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse().ok())
        .unwrap_or(600.0)
}

pub const START_TIMEOUT_S: f64 = 45.0;

pub fn state_path() -> PathBuf {
    auth::home().join("web.json")
}

/// What this installation's code is: changes with any file of the package, unlike the version number.
///
/// Python hashes every file of the package (and, when frozen, the executable first). The Rust binary is the whole
/// installation, so hashing the executable alone is the frozen branch and the whole story.
pub fn build_id() -> String {
    if let Ok(build) = std::env::var("FREEHAND_WEB_BUILD") {
        // for tests: two builds without two installations
        if !build.is_empty() {
            return build;
        }
    }
    let mut h = Sha256::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(mut binary) = std::fs::File::open(&exe) {
            let mut block = vec![0u8; 1_000_000];
            loop {
                match binary.read(&mut block) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => h.update(&block[..n]),
                }
            }
        }
    }
    format!("{:x}", h.finalize())[..16].to_string()
}

pub fn read_state() -> Option<Map<String, Value>> {
    read_state_at(&state_path())
}

fn read_state_at(path: &Path) -> Option<Map<String, Value>> {
    let text = crate::osutil::read_text(path).ok()?;
    let state: Value = serde_json::from_str(&text).ok()?;
    match state {
        Value::Object(map)
            if map.get("url").is_some_and(truthy) && map.get("token").is_some_and(truthy) =>
        {
            Some(map)
        }
        _ => None,
    }
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// What a call to the background server can fail with. `Http` is Python's `urllib.error.HTTPError` (a non-2xx
/// answer, carrying its status); the rest are the `OSError`/`ValueError`/`URLError`/`HTTPException` family that
/// `ping` and the shutdown path treat as "nothing answers there".
#[derive(Debug)]
pub enum DaemonError {
    Http { status: u16, message: String },
    Io(std::io::Error),
    Invalid(String),
}

impl fmt::Display for DaemonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DaemonError::Http { status, message } => write!(f, "HTTP Error {status}: {message}"),
            DaemonError::Io(e) => write!(f, "{e}"),
            DaemonError::Invalid(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for DaemonError {}

impl From<std::io::Error> for DaemonError {
    fn from(e: std::io::Error) -> Self {
        DaemonError::Io(e)
    }
}

fn invalid(message: impl Into<String>) -> DaemonError {
    DaemonError::Invalid(message.into())
}

/// One HTTP call to the running server, as `daemon._call`: GET with no body, POST with a JSON body, bearer token.
pub fn call(
    state: &Map<String, Value>,
    path: &str,
    body: Option<&Value>,
    timeout_s: f64,
) -> Result<Value, DaemonError> {
    let url = state
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("state has no url"))?;
    let token = state
        .get("token")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("state has no token"))?;
    let base = url.split("/?").next().unwrap_or(url);
    http_json(base, path, token, body, timeout_s)
}

fn http_json(
    base: &str,
    path: &str,
    token: &str,
    body: Option<&Value>,
    timeout_s: f64,
) -> Result<Value, DaemonError> {
    let rest = base
        .strip_prefix("http://")
        .ok_or_else(|| invalid(format!("unsupported background server address: {base}")))?;
    let (authority, _) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    let timeout = Duration::from_secs_f64(timeout_s.max(0.0));
    let addr = authority
        .to_socket_addrs()
        .map_err(DaemonError::Io)?
        .next()
        .ok_or_else(|| invalid(format!("cannot resolve {authority}")))?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    let payload = body.map(|b| serde_json::to_vec(b).unwrap_or_default());
    let method = if body.is_none() { "GET" } else { "POST" };
    let mut request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {authority}\r\nAuthorization: Bearer {token}\r\n\
         Content-Type: application/json\r\nConnection: close\r\n"
    );
    if let Some(payload) = &payload {
        request.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    request.push_str("\r\n");
    stream.write_all(request.as_bytes())?;
    if let Some(payload) = &payload {
        stream.write_all(payload)?;
    }
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    parse_response(&raw)
}

fn parse_response(raw: &[u8]) -> Result<Value, DaemonError> {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| invalid("incomplete response from the background server"))?;
    let head = String::from_utf8_lossy(&raw[..split]);
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or_default();
    let mut parts = status_line.splitn(3, ' ');
    let _version = parts.next();
    let status: u16 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| invalid(format!("bad status line: {status_line}")))?;
    let reason = parts.next().unwrap_or_default().to_string();
    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let mut body = &raw[split + 4..];
    let decoded;
    if headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    {
        decoded = decode_chunked(body)?;
        body = &decoded;
    } else if let Some(length) = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
    {
        if body.len() < length {
            // http.client.IncompleteRead: the server exited mid-answer.
            return Err(invalid("incomplete response from the background server"));
        }
        body = &body[..length];
    }
    if !(200..300).contains(&status) {
        return Err(DaemonError::Http {
            status,
            message: reason,
        });
    }
    if body.is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    serde_json::from_slice(body).map_err(|e| invalid(e.to_string()))
}

fn decode_chunked(mut body: &[u8]) -> Result<Vec<u8>, DaemonError> {
    let mut out = Vec::new();
    loop {
        let line_end = body
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| invalid("incomplete response from the background server"))?;
        let size_text = String::from_utf8_lossy(&body[..line_end]);
        let size = usize::from_str_radix(size_text.trim().split(';').next().unwrap_or(""), 16)
            .map_err(|_| invalid("bad chunk size from the background server"))?;
        body = &body[line_end + 2..];
        if size == 0 {
            return Ok(out);
        }
        if body.len() < size + 2 {
            return Err(invalid("incomplete response from the background server"));
        }
        out.extend_from_slice(&body[..size]);
        body = &body[size + 2..];
    }
}

/// The running server's answer (its build, whether it works), or `None` when nothing answers there.
pub fn ping(state: &Map<String, Value>) -> Option<Value> {
    call(state, "/api/ping", None, 3.0).ok()
}

/// The address of a background server of this build, started when there is none. `{"url", "version", "reused",
/// "stale"}`: stale when an older build is kept because something is running in it.
pub fn ensure(cwd: &Path) -> Result<Map<String, Value>, DaemonError> {
    let deps = EnsureDeps {
        build: build_id(),
        version: agent::VERSION.to_string(),
        read_state: &read_state,
        ping: &ping,
        call: &|state, path, body| call(state, path, body, 3.0),
        spawn: &spawn_daemon,
        start_timeout_s: START_TIMEOUT_S,
        lock_path: auth::home().join("web.lock"),
    };
    ensure_with(cwd, &deps)
}

type CallFn<'a> =
    dyn Fn(&Map<String, Value>, &str, Option<&Value>) -> Result<Value, DaemonError> + Sync + 'a;

struct EnsureDeps<'a> {
    build: String,
    version: String,
    read_state: &'a (dyn Fn() -> Option<Map<String, Value>> + Sync),
    ping: &'a (dyn Fn(&Map<String, Value>) -> Option<Value> + Sync),
    call: &'a CallFn<'a>,
    spawn: &'a (dyn Fn(&Path) -> Result<(), DaemonError> + Sync),
    start_timeout_s: f64,
    /// The single-instance lock file (`~/.freehand/web.lock`; a temp path in tests).
    lock_path: PathBuf,
}

/// The cross-process lock around [`ensure_with`]'s check-and-spawn (`web.lock`, flocked on
/// Unix and LockFileEx'd on Windows, as auth.rs/connections.rs lock theirs). Dropping
/// releases it.
struct EnsureLock {
    _file: std::fs::File,
}

fn acquire_ensure_lock(path: &Path) -> Result<EnsureLock, DaemonError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            create_private_dir(parent)?;
        }
    }
    // std opens files close-on-exec on Unix, so the daemon child spawn_daemon starts does
    // not inherit this fd and cannot keep the lock held after ensure returns.
    // read+write, not append: LockFileEx needs GENERIC_READ/WRITE on Windows.
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(path)?;
    // Blocking exclusive, as fcntl.flock(LOCK_EX) is; closing the file (dropping the
    // guard) releases it. A failure leaves the start unserialized, as in
    // auth.rs/connections.rs.
    let _ = crate::osutil::lock_file(&file, true, true);
    Ok(EnsureLock { _file: file })
}

fn ensure_with(cwd: &Path, deps: &EnsureDeps<'_>) -> Result<Map<String, Value>, DaemonError> {
    // One starter at a time across processes: without this, two clients could both find
    // nothing running and both spawn, leaving one daemon untracked by web.json. The lock
    // is held for the whole check/shutdown/spawn/wait, so the second starter re-reads the
    // state the first one left and reuses its server.
    let _lock = acquire_ensure_lock(&deps.lock_path)?;
    let build = &deps.build;
    let state = (deps.read_state)();
    let answer = state.as_ref().and_then(|s| (deps.ping)(s));
    if let (Some(state), Some(answer)) = (&state, &answer) {
        if answer.get("build").and_then(Value::as_str) == Some(build.as_str()) {
            return Ok(result(state, Some(&deps.version), true, false));
        }
        if answer.get("busy").is_some_and(truthy) {
            return Ok(result(
                state,
                answer.get("version").and_then(Value::as_str),
                true,
                true,
            ));
        }
        // Older servers can exit before the shutdown response finishes arriving.
        match (deps.call)(state, "/api/shutdown", Some(&Value::Object(Map::new()))) {
            Ok(_) => {}
            Err(DaemonError::Http { status: 409, .. }) => {
                // A task started after the ping: keep tracking this server rather than starting a second one.
                return Ok(result(
                    state,
                    answer.get("version").and_then(Value::as_str),
                    true,
                    true,
                ));
            }
            // Re-raise the refused shutdown, as Python does for any status but 409.
            Err(err @ DaemonError::Http { .. }) => return Err(err),
            Err(_) => {}
        }
        let end = Instant::now() + Duration::from_secs(10);
        while Instant::now() < end && (deps.ping)(state).is_some() {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    (deps.spawn)(cwd)?;
    let end = Instant::now() + Duration::from_secs_f64(deps.start_timeout_s);
    while Instant::now() < end {
        if let Some(state) = (deps.read_state)() {
            if state.get("build").and_then(Value::as_str) == Some(build.as_str())
                && (deps.ping)(&state).is_some()
            {
                return Ok(result(&state, Some(&deps.version), false, false));
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let log_path = auth::home().join("web.log");
    let mut detail = String::new();
    if let Ok(text) = std::fs::read_to_string(&log_path) {
        let tail: Vec<&str> = text.trim().lines().rev().take(5).collect();
        if !tail.is_empty() {
            detail = format!(
                ": {}",
                tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
            );
        }
    }
    Err(invalid(format!(
        "the background server did not start; see {}{detail}",
        log_path.display()
    )))
}

fn result(
    state: &Map<String, Value>,
    version: Option<&str>,
    reused: bool,
    stale: bool,
) -> Map<String, Value> {
    let mut out = Map::new();
    out.insert(
        "url".into(),
        state.get("url").cloned().unwrap_or(Value::Null),
    );
    out.insert(
        "version".into(),
        version.map_or(Value::Null, |v| Value::String(v.to_string())),
    );
    out.insert("reused".into(), Value::Bool(reused));
    out.insert("stale".into(), Value::Bool(stale));
    out
}

/// Start `freehand web --daemon` detached, logging to `~/.freehand/web.log` (rotated past 5 MB).
fn spawn_daemon(cwd: &Path) -> Result<(), DaemonError> {
    let home = auth::home();
    create_private_dir(&home)?;
    let log_path = home.join("web.log");
    if let Ok(meta) = std::fs::metadata(&log_path) {
        if meta.len() > 5_000_000 {
            let _ = crate::osutil::replace(&log_path, &home.join("web.log.1"));
        }
    }
    let log = open_private_append(&log_path)?;
    let log_err = log.try_clone()?;
    let exe = std::env::current_exe()?;
    let mut command = std::process::Command::new(exe);
    command
        .args(["web", "--daemon"])
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(log_err);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        // Its own session: it outlives the app.
        unsafe {
            command.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    crate::osutil::spawn_detached(&mut command)?;
    Ok(())
}

#[cfg(unix)]
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt as _;
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)
}

#[cfg(not(unix))]
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(path)
}

#[cfg(unix)]
fn open_private_append(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt as _;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)
}

#[cfg(not(unix))]
fn open_private_append(path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
}

/// The Phase 3 `server.py` surface `serve` needs: `server.make_server`/`server.address` and the hub's
/// token/idle/shutdown/controllers. TODO(Phase 3): implement this for the ported server and have [`serve`]
/// construct it, replacing the stub below.
pub trait BackgroundServer: Send + Sync {
    /// `server.address(httpd, hub)`: the page address, token included.
    fn address(&self) -> String;
    fn token(&self) -> String;
    /// Seconds since anything ran in it or a page was open (`hub.idle_for()`).
    fn idle_for(&self) -> f64;
    /// `httpd.serve_forever()`: block until [`shutdown`](Self::shutdown).
    fn serve_forever(&self);
    /// `httpd.shutdown()`: make `serve_forever` return; safe to call from another thread, more than once.
    fn shutdown(&self);
    /// Interrupt every controller so every transcript is left closed.
    fn interrupt_all(&self) {}
    /// Join controller workers, each up to `timeout_s`.
    fn join_workers(&self, _timeout_s: f64) {}
    /// `httpd.server_close()`: controllers closed, terminals and previews shut.
    fn close(&self) {}
}

/// Run as the background server: say where in web.json (readable by this account only), end when idle.
pub fn serve(cwd: &Path) -> Result<i32, DaemonError> {
    let server = crate::server::make_server(cwd, 0)
        .map_err(|exc| invalid(format!("could not listen on 127.0.0.1:0 ({exc})")))?;
    server.hub().set_build(build_id());
    let stopping = Arc::clone(&server);
    server.hub().set_on_shutdown(Arc::new(move || {
        // httpd.shutdown() from its own thread: it waits for serve_forever's loop.
        let stopping = Arc::clone(&stopping);
        let _ = std::thread::spawn(move || stopping.shutdown());
    }));
    serve_with(server)
}

pub fn serve_with(server: Arc<dyn BackgroundServer>) -> Result<i32, DaemonError> {
    serve_at(&auth::home(), server, idle_s())
}

fn serve_at(home: &Path, server: Arc<dyn BackgroundServer>, idle: f64) -> Result<i32, DaemonError> {
    let build = build_id();
    let mut state = Map::new();
    state.insert("url".into(), Value::String(server.address()));
    state.insert("token".into(), Value::String(server.token()));
    state.insert("pid".into(), Value::from(std::process::id()));
    state.insert("build".into(), Value::String(build));
    state.insert("version".into(), Value::String(agent::VERSION.to_string()));
    state.insert(
        "started".into(),
        serde_json::json!(SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)),
    );
    let path = home.join("web.json");
    write_state(&path, &state)?;

    let stopped = Arc::new(AtomicBool::new(false));
    let watcher = {
        let server = Arc::clone(&server);
        let stopped = Arc::clone(&stopped);
        std::thread::Builder::new()
            .name("freehand-idle".into())
            .spawn(move || loop {
                // Python's daemon thread sleeps in one go; sliced here so joining it after a shutdown is prompt.
                let nap = Duration::from_secs_f64((idle / 4.0).clamp(0.01, 30.0));
                let until = Instant::now() + nap;
                while Instant::now() < until {
                    if stopped.load(Ordering::SeqCst) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                if stopped.load(Ordering::SeqCst) {
                    return;
                }
                if server.idle_for() >= idle {
                    server.shutdown();
                    return;
                }
            })
            .ok()
    };
    install_sigterm(&server);
    server.serve_forever();
    stopped.store(true, Ordering::SeqCst);
    // Stop what is running so every transcript is left closed.
    server.interrupt_all();
    server.join_workers(15.0);
    server.close();
    remove_own_state(&path);
    if let Some(watcher) = watcher {
        let _ = watcher.join();
    }
    Ok(0)
}

/// Take our own web.json down. On Windows an open handle can leave a deleted name
/// inaccessible, so the published name is retired by rename before unlinking; if a
/// reader blocked the rename, ownership is rechecked before trying again.
fn remove_own_state(path: &Path) {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    for attempt in 0..40 {
        let Some(current) = read_state_at(path) else {
            return;
        };
        if current.get("pid").and_then(Value::as_u64) != Some(u64::from(std::process::id())) {
            return;
        }
        if !crate::osutil::WINDOWS {
            let _ = std::fs::remove_file(path);
            return;
        }
        match std::fs::rename(path, &tmp) {
            Ok(()) => {
                let _ = std::fs::remove_file(&tmp);
                return;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied && attempt < 39 => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(_) => return,
        }
    }
}

fn write_state(path: &Path, state: &Map<String, Value>) -> Result<(), DaemonError> {
    if let Some(parent) = path.parent() {
        create_private_dir(parent)?;
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    {
        let mut file = open_private_truncate(&tmp)?;
        file.write_all(serde_json::to_string(state).unwrap_or_default().as_bytes())?;
        file.sync_all()?;
    }
    crate::osutil::replace(&tmp, path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

#[cfg(unix)]
fn open_private_truncate(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt as _;
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
}

#[cfg(not(unix))]
fn open_private_truncate(path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
}

#[cfg(unix)]
static SIGTERM: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_sigterm(_signal: i32) {
    SIGTERM.store(true, Ordering::SeqCst);
}

/// Python points SIGTERM at `httpd.shutdown` on a fresh thread; here a flag the idle watcher would notice too
/// slowly, so a small thread polls it and shuts the server down. Installed once per `serve_with` call; the
/// polling thread ends when the flag fires or the process does.
#[cfg(unix)]
fn install_sigterm(server: &Arc<dyn BackgroundServer>) {
    unsafe {
        libc::signal(libc::SIGTERM, on_sigterm as extern "C" fn(i32) as usize);
    }
    let server = Arc::clone(server);
    let _ = std::thread::Builder::new()
        .name("freehand-sigterm".into())
        .spawn(move || loop {
            if SIGTERM.load(Ordering::SeqCst) {
                server.shutdown();
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        });
}

#[cfg(not(unix))]
fn install_sigterm(_server: &Arc<dyn BackgroundServer>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead as _;
    use std::net::TcpListener;
    use std::sync::Mutex;

    fn tempdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "freehand-daemon-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn state(url: &str) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert("url".into(), Value::String(url.into()));
        map.insert("token".into(), Value::String("t".into()));
        map
    }

    /// One canned HTTP answer on a loopback port; returns the state pointing at it and the request line seen.
    fn canned(response: &'static [u8]) -> (Map<String, Value>, Arc<Mutex<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(String::new()));
        let seen_thread = Arc::clone(&seen);
        std::thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                let _ = reader.read_line(&mut line);
                *seen_thread.lock().unwrap() = line;
                // Drain the rest of the request before answering: closing with unread
                // bytes queued sends a RST that can discard the response under load.
                let mut content_length = 0usize;
                loop {
                    let mut header = String::new();
                    match reader.read_line(&mut header) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            if header == "\r\n" || header == "\n" {
                                break;
                            }
                            if let Some((name, value)) = header.split_once(':') {
                                if name.trim().eq_ignore_ascii_case("content-length") {
                                    content_length = value.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if content_length > 0 {
                    let mut body = vec![0u8; content_length];
                    let _ = reader.read_exact(&mut body);
                }
                let mut sink = stream;
                let _ = sink.write_all(response);
            }
        });
        (state(&format!("http://127.0.0.1:{port}/?token=t")), seen)
    }

    #[test]
    fn read_state_needs_url_and_token() {
        let dir = tempdir("state");
        let path = dir.join("web.json");
        assert_eq!(read_state_at(&path), None);
        std::fs::write(&path, "not json").unwrap();
        assert_eq!(read_state_at(&path), None);
        std::fs::write(&path, r#"{"url": "http://127.0.0.1:1/"}"#).unwrap();
        assert_eq!(read_state_at(&path), None);
        std::fs::write(&path, r#"{"url": "http://127.0.0.1:1/", "token": ""}"#).unwrap();
        assert_eq!(read_state_at(&path), None);
        std::fs::write(&path, r#"[1, 2]"#).unwrap();
        assert_eq!(read_state_at(&path), None);
        let good = state("http://127.0.0.1:1/?token=t");
        write_state(&path, &good).unwrap();
        assert_eq!(read_state_at(&path), Some(good));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600); // it holds the token
        }
    }

    #[test]
    fn build_id_is_sixteen_hex_chars() {
        // FREEHAND_WEB_BUILD is not set by the test harness; the exe hash is stable within the process.
        let id = build_id();
        assert_eq!(id.len(), 16);
        assert!(id.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(id, build_id());
    }

    #[test]
    fn ping_answers_and_treats_an_incomplete_response_as_unavailable() {
        let (state, seen) = canned(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 29\r\n\r\n{\"build\": \"b\", \"busy\": false}",
        );
        let answer = ping(&state).unwrap();
        assert_eq!(answer["build"], "b");
        assert_eq!(answer["busy"], false);
        assert!(seen.lock().unwrap().starts_with("GET /api/ping "));
        // Truncated body: Content-Length promises more than arrives (IncompleteRead in Python).
        let (state, _) = canned(b"HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\n{}");
        assert_eq!(ping(&state), None);
        // Nothing listening at all.
        assert_eq!(ping(&state_dead()), None);
    }

    fn state_dead() -> Map<String, Value> {
        state("http://127.0.0.1:1/?token=t")
    }

    #[test]
    fn call_surfaces_the_http_status() {
        let (state, seen) = canned(b"HTTP/1.1 409 Conflict\r\nContent-Length: 2\r\n\r\n{}");
        let err = call(
            &state,
            "/api/shutdown",
            Some(&Value::Object(Map::new())),
            3.0,
        )
        .unwrap_err();
        assert!(matches!(err, DaemonError::Http { status: 409, .. }));
        assert!(seen.lock().unwrap().starts_with("POST /api/shutdown "));
    }

    fn deps<'a>(
        read_state: &'a (dyn Fn() -> Option<Map<String, Value>> + Sync),
        ping: &'a (dyn Fn(&Map<String, Value>) -> Option<Value> + Sync),
        call: &'a CallFn<'a>,
        spawn: &'a (dyn Fn(&Path) -> Result<(), DaemonError> + Sync),
    ) -> EnsureDeps<'a> {
        EnsureDeps {
            build: "build-b".into(),
            version: "0.1.5".into(),
            read_state,
            ping,
            call,
            spawn,
            start_timeout_s: 2.0,
            lock_path: tempdir("ensure-lock").join("web.lock"),
        }
    }

    #[test]
    fn ensure_reuses_a_server_of_this_build() {
        let current = state("http://127.0.0.1:9/?token=t");
        let read = || Some(current.clone());
        let ping =
            |_: &Map<String, Value>| Some(serde_json::json!({"build": "build-b", "busy": true}));
        let call = |_: &Map<String, Value>, _: &str, _: Option<&Value>| panic!("asked to stop");
        let spawn = |_: &Path| panic!("must not start a second server");
        let out = ensure_with(Path::new("."), &deps(&read, &ping, &call, &spawn)).unwrap();
        assert_eq!(out["reused"], true);
        assert_eq!(out["stale"], false);
        assert_eq!(out["version"], "0.1.5");
    }

    #[test]
    fn ensure_keeps_an_out_of_date_server_that_is_working() {
        let current = state("http://127.0.0.1:1/?token=t");
        let read = || Some(current.clone());
        let ping = |_: &Map<String, Value>| {
            Some(serde_json::json!({"build": "old", "busy": true, "version": "0.1"}))
        };
        let call = |_: &Map<String, Value>, _: &str, _: Option<&Value>| panic!("asked to stop");
        let spawn = |_: &Path| panic!("must not start a second server");
        let out = ensure_with(Path::new("."), &deps(&read, &ping, &call, &spawn)).unwrap();
        assert_eq!(out["url"], "http://127.0.0.1:1/?token=t");
        assert_eq!(out["version"], "0.1");
        assert_eq!(out["reused"], true);
        assert_eq!(out["stale"], true);
    }

    #[test]
    fn a_refused_shutdown_never_starts_a_second_server() {
        for status in [409u16, 403, 500] {
            let current = state("http://127.0.0.1:1/?token=t");
            let read = || Some(current.clone());
            let ping = |_: &Map<String, Value>| {
                Some(serde_json::json!({"build": "old", "busy": false, "version": "0.1"}))
            };
            let call = move |_: &Map<String, Value>, path: &str, _: Option<&Value>| {
                assert_eq!(path, "/api/shutdown");
                Err(DaemonError::Http {
                    status,
                    message: "Refused".into(),
                })
            };
            let spawn = |_: &Path| {
                panic!("must not start a second server when the old one refused to stop")
            };
            let out = ensure_with(Path::new("."), &deps(&read, &ping, &call, &spawn));
            if status == 409 {
                let out = out.unwrap();
                assert_eq!(out["version"], "0.1");
                assert_eq!(out["reused"], true);
                assert_eq!(out["stale"], true);
            } else {
                assert!(matches!(
                    out.unwrap_err(),
                    DaemonError::Http { status: s, .. } if s == status
                ));
            }
        }
    }

    #[test]
    fn ensure_replaces_an_idle_out_of_date_server() {
        // Old state answers until shutdown, then the spawned server's state takes over.
        let old = state("http://127.0.0.1:1/?token=t");
        let mut new = state("http://127.0.0.1:2/?token=u");
        new.insert("build".into(), Value::String("build-b".into()));
        let current = Arc::new(Mutex::new(old));
        let alive = Arc::new(AtomicBool::new(true));
        let read = {
            let current = Arc::clone(&current);
            move || Some(current.lock().unwrap().clone())
        };
        let ping = {
            let alive = Arc::clone(&alive);
            move |s: &Map<String, Value>| {
                if s["url"] == "http://127.0.0.1:2/?token=u" {
                    Some(serde_json::json!({"build": "build-b", "busy": false}))
                } else if alive.load(Ordering::SeqCst) {
                    Some(serde_json::json!({"build": "old", "busy": false, "version": "0.1"}))
                } else {
                    None
                }
            }
        };
        let call = {
            let alive = Arc::clone(&alive);
            move |_: &Map<String, Value>, path: &str, _: Option<&Value>| {
                assert_eq!(path, "/api/shutdown");
                alive.store(false, Ordering::SeqCst);
                // Older servers can exit before the shutdown response finishes arriving.
                Err(invalid("incomplete response"))
            }
        };
        let spawn = {
            let current = Arc::clone(&current);
            move |_: &Path| {
                *current.lock().unwrap() = new.clone();
                Ok(())
            }
        };
        let out = ensure_with(Path::new("."), &deps(&read, &ping, &call, &spawn)).unwrap();
        assert_eq!(out["url"], "http://127.0.0.1:2/?token=u");
        assert_eq!(out["reused"], false);
        assert_eq!(out["stale"], false);
    }

    #[test]
    fn ensure_reports_a_server_that_never_starts() {
        let read = || None;
        let ping = |_: &Map<String, Value>| None;
        let call = |_: &Map<String, Value>, _: &str, _: Option<&Value>| Ok(Value::Null);
        let spawn = |_: &Path| Ok(());
        let mut d = deps(&read, &ping, &call, &spawn);
        d.start_timeout_s = 0.25;
        let err = ensure_with(Path::new("."), &d).unwrap_err();
        assert!(err
            .to_string()
            .starts_with("the background server did not start; see "));
        assert!(err.to_string().contains("web.log"));
    }

    // flock/LockFileEx is the mechanism (osutil::lock_file).
    #[cfg(any(unix, windows))]
    #[test]
    fn concurrent_ensures_spawn_only_one_server() {
        // Nothing running at first; spawn publishes the new server's state after a pause
        // wide enough for the second ensure to race the first without the lock.
        let current: Arc<Mutex<Option<Map<String, Value>>>> = Arc::new(Mutex::new(None));
        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let read = {
            let current = Arc::clone(&current);
            move || current.lock().unwrap().clone()
        };
        let ping = |s: &Map<String, Value>| {
            (s.get("build").and_then(Value::as_str) == Some("build-b"))
                .then(|| serde_json::json!({"build": "build-b", "busy": false}))
        };
        let call = |_: &Map<String, Value>, _: &str, _: Option<&Value>| Ok(Value::Null);
        let spawn = {
            let current = Arc::clone(&current);
            let spawns = Arc::clone(&spawns);
            move |_: &Path| {
                spawns.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(150));
                let mut new = state("http://127.0.0.1:2/?token=<redacted>");
                new.insert("build".into(), Value::String("build-b".into()));
                *current.lock().unwrap() = Some(new);
                Ok(())
            }
        };
        let mut d = deps(&read, &ping, &call, &spawn);
        d.lock_path = tempdir("ensure-concurrent").join("web.lock");
        let (first, second) = std::thread::scope(|scope| {
            let a = scope.spawn(|| ensure_with(Path::new("."), &d));
            let b = scope.spawn(|| ensure_with(Path::new("."), &d));
            (a.join().unwrap(), b.join().unwrap())
        });
        let (first, second) = (first.unwrap(), second.unwrap());
        assert_eq!(spawns.load(Ordering::SeqCst), 1, "only one server started");
        // One starter spawned it; the other waited on the lock and reused it.
        let reused = [&first, &second]
            .iter()
            .filter(|out| out["reused"] == true)
            .count();
        assert_eq!(reused, 1);
        assert_eq!(first["url"], "http://127.0.0.1:2/?token=<redacted>");
        assert_eq!(second["url"], "http://127.0.0.1:2/?token=<redacted>");
    }

    struct FakeServer {
        idle: f64,
        down: AtomicBool,
        interrupted: AtomicBool,
    }

    impl BackgroundServer for FakeServer {
        fn address(&self) -> String {
            "http://127.0.0.1:9/?token=t".into()
        }
        fn token(&self) -> String {
            "t".into()
        }
        fn idle_for(&self) -> f64 {
            self.idle
        }
        fn serve_forever(&self) {
            while !self.down.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        fn shutdown(&self) {
            self.down.store(true, Ordering::SeqCst);
        }
        fn interrupt_all(&self) {
            self.interrupted.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn serve_with_writes_state_and_ends_when_idle() {
        let home = tempdir("serve");
        let server = Arc::new(FakeServer {
            idle: 10.0,
            down: AtomicBool::new(false),
            interrupted: AtomicBool::new(false),
        });
        let code = serve_at(&home, server.clone(), 1.0).unwrap();
        assert_eq!(code, 0);
        assert!(server.interrupted.load(Ordering::SeqCst));
        // The state file is gone again: an idle server ends and says so by removing web.json.
        assert_eq!(read_state_at(&home.join("web.json")), None);
    }

    #[test]
    fn serve_runs_the_real_server_until_shutdown() {
        // The full lifecycle against a temporary home: web.json appears with the
        // server's address, ping answers with the build, shutdown ends it and the
        // state file goes away. (serve_at with the real server, so the test does not
        // touch the real ~/.freehand.)
        let home = tempdir("serve-real");
        let _guard = crate::session::test_env_guard(&home);
        let server = crate::server::make_server(&home, 0).unwrap();
        server.hub().set_build(build_id());
        let stopping = Arc::clone(&server);
        server
            .hub()
            .set_on_shutdown(Arc::new(move || stopping.shutdown()));
        let serving = {
            let server = Arc::clone(&server);
            let home = home.clone();
            std::thread::spawn(move || serve_at(&home, server, 600.0))
        };
        let state = (0..600)
            .find_map(|_| {
                std::thread::sleep(Duration::from_millis(50));
                read_state_at(&home.join("web.json"))
            })
            .expect("web.json written");
        let url = state["url"].as_str().unwrap().to_string();
        let token = state["token"].as_str().unwrap().to_string();
        let base = url.split("/?").next().unwrap().to_string();
        let ping = http_json(&base, "/api/ping", &token, None, 5.0).expect("ping answers");
        assert_eq!(ping["build"], serde_json::json!(build_id()));
        assert_eq!(ping["busy"], serde_json::json!(false));
        let _ = http_json(
            &base,
            "/api/shutdown",
            &token,
            Some(&Value::Object(Map::new())),
            5.0,
        );
        assert_eq!(serving.join().unwrap().unwrap(), 0);
        assert_eq!(read_state_at(&home.join("web.json")), None);
    }
}
