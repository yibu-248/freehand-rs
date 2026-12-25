//! Sign in with ChatGPT and Google: where credentials live, how they are refreshed, and how a
//! caller tells "sign in again" from "retry" (parity port of `src/freehand/runtime/auth.py`).
//!
//! ChatGPT sign-in is OpenAI's documented self-serve flow for open-source, locally run apps:
//! the first sign-in registers this app with `client_id=dynamic_agent_client`; OpenAI returns
//! an issued client ID bound to the user and workspace, which every later sign-in and refresh
//! uses. The access token is a Bearer token for the normal `api.openai.com/v1/responses`
//! endpoint and draws on the user's ChatGPT plan usage.
//!
//! Credentials live in `$FREEHAND_HOME/auth.json` (default `~/.freehand`):
//! `{"active": <subject>, "accounts": {<subject>: record}}`, plus saved API keys under
//! `"api_keys"`, written atomically with mode 0600 in Python's `json.dumps(indent=1)` shape,
//! so the Python original and this port read each other's store. Tokens are never logged or
//! printed.
//!
//! Google (Vertex AI) credentials are Application Default Credentials read and refreshed here
//! directly — `authorized_user` (the `gcloud auth application-default login` file) and
//! `service_account` (RS256 JWT bearer) files, or the GCE metadata server when there is no
//! file — where Python delegates to Google's optional `google-auth` library. The observable
//! contract is the same (token, caching, NeedLogin vs retryable), with these deviations:
//! - [`google_installed`] is always true and [`GOOGLE_INSTALL`] is never reported: there is no
//!   optional library to be missing. `external_account` / `impersonated_service_account`
//!   credential files are not supported yet and report [`AuthError::Other`] naming the type.
//! - A corrupt `auth.json` (or one that is not a JSON object, or unreadable for a reason other
//!   than absence) makes [`Store::load`] return the empty default instead of raising
//!   `ValueError`/`OSError`; malformed field types are treated as absent rather than raising
//!   `TypeError`/`KeyError`. I/O failures Python raised as `OSError` surface as
//!   [`AuthError::Other`] (or `io::Result` where the signature says so).
//! - The refresh lock is `flock` on Unix and LockFileEx on Windows (upstream e0e19cf),
//!   serializing refreshes across processes on both.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

/// Some gateways refuse a library's own user agent (Cloudflare answers 403, error 1010).
pub const USER_AGENT: &str = concat!("freehand/", env!("CARGO_PKG_VERSION"));
pub const AGENT_NAME: &str = "Freehand";
pub const DYNAMIC_CLIENT_ID: &str = "dynamic_agent_client";
pub const RESOURCE: &str = "https://api.openai.com/v1";
pub const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";
pub const SCOPE: &str =
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
pub const CALLBACK_PATH: &str = "/auth/callback";
pub const DEFAULT_PORT: u16 = 1455;
pub const USAGE_URL: &str = "https://chatgpt.com/settings/usage";
pub const GOOGLE_INSTALL: &str =
    "Vertex AI needs Google's sign-in library: pip install 'freehand-ai[vertex]'";
pub const GOOGLE_LOGIN: &str =
    "Not signed in to Google Cloud. Run `gcloud auth application-default login`.";
pub const GOOGLE_SCOPES: &[&str] = &["https://www.googleapis.com/auth/cloud-platform"];

/// Refresh this close to expiry so no request starts with a token about to lapse.
const REFRESH_MARGIN_S: f64 = 300.0;
/// Refresh errors after which the token set is unusable: clear it and sign in again with the
/// issued client ID.
const TERMINAL_REFRESH_ERRORS: &[&str] = &[
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
];

/// A sign-in or refresh problem; temporary unless it is a [`AuthError::NeedLogin`], which means
/// no usable credentials: the user has to run `freehand login`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthError {
    NeedLogin(String),
    Other(String),
}

impl AuthError {
    pub fn is_need_login(&self) -> bool {
        matches!(self, AuthError::NeedLogin(_))
    }

    /// The message, as Python's `str(exc)` gives it.
    pub fn message(&self) -> &str {
        match self {
            AuthError::NeedLogin(m) | AuthError::Other(m) => m,
        }
    }
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for AuthError {}

static PRIVATE_HOMES: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();

/// `$FREEHAND_HOME` (default `~/.freehand`), kept private to its owner (0700) like `~/.ssh`.
///
/// Everything under it (sessions, transcripts, traces, snapshots, logs) is written with the
/// default umask, so the directory itself is what keeps other local accounts out. A home
/// created or left wider by an older version is tightened the first time this process uses it
/// (once per distinct path; failures are ignored, as in Python).
pub fn home() -> PathBuf {
    let path = match std::env::var_os("FREEHAND_HOME") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => home_dir().join(".freehand"),
    };
    let homes = PRIVATE_HOMES.get_or_init(|| Mutex::new(HashSet::new()));
    let mut homes = homes.lock().unwrap_or_else(|e| e.into_inner());
    if homes.insert(path.clone()) {
        make_private(&path);
    }
    path
}

/// The operating-system user home, independent of `FREEHAND_HOME`.
///
/// This is used only for read-only shared resources such as `~/.agents/skills`;
/// profile data continues to live under [`home`].
pub fn user_home() -> PathBuf {
    home_dir()
}

fn home_dir() -> PathBuf {
    // Path.home(): $HOME on Unix, %USERPROFILE% on Windows.
    for var in ["HOME", "USERPROFILE"] {
        if let Some(dir) = std::env::var_os(var) {
            if !dir.is_empty() {
                return PathBuf::from(dir);
            }
        }
    }
    PathBuf::new()
}

#[cfg(unix)]
fn make_private(path: &Path) {
    use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, PermissionsExt as _};
    let _ = std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path);
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.mode() & 0o077 != 0 {
            // Python chmods only a directory it owns; attempting it on someone else's fails
            // and is suppressed there, so the outcome is the same.
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
        }
    }
}

#[cfg(not(unix))]
fn make_private(path: &Path) {
    let _ = std::fs::create_dir_all(path);
}

/// The auth service base: `$FREEHAND_AUTH_BASE` or OpenAI's, without a trailing slash.
pub fn auth_base() -> String {
    std::env::var("FREEHAND_AUTH_BASE")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "https://auth.openai.com".to_string())
        .trim_end_matches('/')
        .to_string()
}

/// Base64url without padding, as PKCE and JWT use it.
pub fn b64url(data: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(data)
}

fn b64url_decode(text: &str) -> Result<Vec<u8>, String> {
    use base64::Engine as _;
    // Python's urlsafe_b64decode translates -_ back and tolerates the padding we add.
    let mut std_text: String = text
        .chars()
        .map(|c| match c {
            '-' => '+',
            '_' => '/',
            other => other,
        })
        .collect();
    while !std_text.len().is_multiple_of(4) {
        std_text.push('=');
    }
    base64::engine::general_purpose::STANDARD
        .decode(&std_text)
        .map_err(|e| e.to_string())
}

/// The claims of a JWT's payload, unverified (the caller decides what to trust).
pub fn jwt_claims(token: &str) -> Result<Map<String, Value>, AuthError> {
    let malformed = |detail: String| AuthError::Other(format!("malformed ID token ({detail})"));
    let payload = token
        .split('.')
        .nth(1)
        .ok_or_else(|| malformed("no payload segment".to_string()))?;
    let bytes = b64url_decode(payload).map_err(malformed)?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|e| malformed(e.to_string()))?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(malformed("payload is not a JSON object".to_string())),
    }
}

/// The machine-readable code in an OAuth error body: `error.code` (or `error.type`) of an
/// error object, a string `error`, or a top-level `code`. `None` when the body is not a JSON
/// object or the code is not a string.
pub fn error_code(body: &str) -> Option<String> {
    let data: Value = serde_json::from_str(body).ok()?;
    let data = data.as_object()?;
    match data.get("error") {
        Some(Value::Object(err)) => {
            // err.get("code") or err.get("type"): a falsy code falls through to the type.
            let code = err.get("code").filter(|v| truthy(Some(v)));
            code.or_else(|| err.get("type"))
                .and_then(Value::as_str)
                .map(str::to_string)
        }
        Some(Value::String(err)) => Some(err.clone()),
        _ => data.get("code").and_then(Value::as_str).map(str::to_string),
    }
}

/// Python truthiness of a JSON value.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) => true,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `str(value or "")`: falsy becomes "", strings pass through, the rest stringify.
fn py_str(v: Option<&Value>) -> String {
    if !truthy(v) {
        return String::new();
    }
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// `float(value or 0)`, forgivingly: a number, a numeric string, or 0.
fn py_float(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => s.trim().parse().unwrap_or(0.0),
        Some(Value::Bool(true)) => 1.0,
        _ => 0.0,
    }
}

fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// `time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())`.
fn utc_stamp(epoch_s: f64) -> String {
    let secs = epoch_s.floor() as i64;
    let days = secs.div_euclid(86_400);
    let day_secs = secs.rem_euclid(86_400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        day_secs / 3600,
        (day_secs % 3600) / 60,
        day_secs % 60
    )
}

fn random_bytes<const N: usize>() -> [u8; N] {
    use ring::rand::SecureRandom as _;
    let mut bytes = [0u8; N];
    // The system RNG failing is not recoverable here; Python's secrets module raises too.
    ring::rand::SystemRandom::new()
        .fill(&mut bytes)
        .expect("system RNG");
    bytes
}

/// `secrets.token_urlsafe(32)`.
fn token_urlsafe() -> String {
    b64url(&random_bytes::<32>())
}

/// `urn:uuid:<uuid4>`.
fn urn_uuid() -> String {
    let mut b = random_bytes::<16>();
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    format!(
        "urn:uuid:{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
        b[14], b[15]
    )
}

/// `urllib.parse.quote_plus`: letters, digits and `_.-~` pass, space is `+`, the rest %XX.
fn quote_plus(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => {
                out.push(byte as char)
            }
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

/// `urllib.parse.urlencode` over ordered fields.
fn urlencode(fields: &[(String, String)]) -> String {
    fields
        .iter()
        .map(|(k, v)| format!("{}={}", quote_plus(k), quote_plus(v)))
        .collect::<Vec<_>>()
        .join("&")
}

/// `urllib.parse.parse_qs` first values: `+` is a space, blank values are dropped.
fn parse_query(query: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        let value = unquote_plus(value);
        if value.is_empty() {
            continue;
        }
        out.entry(unquote_plus(key)).or_insert(value);
    }
    out
}

fn unquote_plus(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(byte) => {
                        out.push(byte);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(bytes[i]);
                        i += 1;
                    }
                }
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ---- HTTP helpers (urllib in Python, reqwest here) ---------------------------------------------------------- //

/// How an auth HTTP call failed, in Python's exception terms: an HTTP error status with its
/// body, or a transport/parse failure named by its Python exception class (`URLError`,
/// `TimeoutError`, `ValueError`), which is what the Python messages interpolate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HttpFail {
    Status(u16, String),
    Transport(&'static str),
}

impl HttpFail {
    fn class(&self) -> &'static str {
        match self {
            HttpFail::Status(..) => "HTTPError",
            HttpFail::Transport(class) => class,
        }
    }
}

fn http_client(timeout_s: f64) -> reqwest::Client {
    // Only the configured endpoint may receive an API request, headers and body included:
    // redirects are not followed.
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs_f64(timeout_s.max(0.0)))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

fn transport_class(e: &reqwest::Error) -> &'static str {
    if e.is_timeout() {
        "TimeoutError"
    } else {
        "URLError"
    }
}

async fn read_json(resp: reqwest::Response) -> Result<Value, HttpFail> {
    let status = resp.status().as_u16();
    let raw = resp
        .text()
        .await
        .map_err(|e| HttpFail::Transport(transport_class(&e)))?;
    if status >= 300 {
        return Err(HttpFail::Status(status, raw));
    }
    if raw.trim().is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(&raw).map_err(|_| HttpFail::Transport("ValueError"))
}

/// POST a form, return the JSON object ({} for an empty body). Python raised `HTTPError` for
/// an error status and `URLError`/`TimeoutError`/`ValueError` for the rest.
pub async fn post_form(
    url: &str,
    fields: &[(String, String)],
    timeout_s: f64,
) -> Result<Value, HttpFail> {
    let resp = http_client(timeout_s)
        .post(url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "application/json")
        .header("User-Agent", USER_AGENT)
        .body(urlencode(fields))
        .send()
        .await
        .map_err(|e| HttpFail::Transport(transport_class(&e)))?;
    read_json(resp).await
}

/// GET JSON, with a Bearer token when one is given.
pub async fn get_json(url: &str, token: Option<&str>, timeout_s: f64) -> Result<Value, HttpFail> {
    let mut req = http_client(timeout_s)
        .get(url)
        .header("Accept", "application/json")
        .header("User-Agent", USER_AGENT);
    if let Some(token) = token.filter(|t| !t.is_empty()) {
        req = req.header("Authorization", format!("Bearer {token}"));
    }
    let resp = req
        .send()
        .await
        .map_err(|e| HttpFail::Transport(transport_class(&e)))?;
    // Python's get_json parses the body unconditionally (no empty-body {}).
    let status = resp.status().as_u16();
    let raw = resp
        .text()
        .await
        .map_err(|e| HttpFail::Transport(transport_class(&e)))?;
    if status >= 300 {
        return Err(HttpFail::Status(status, raw));
    }
    serde_json::from_str(&raw).map_err(|_| HttpFail::Transport("ValueError"))
}

// ---- the store ---------------------------------------------------------------------------------------------- //

/// `json.dumps(data, indent=1)` (ensure_ascii, Python's default): one-space indent, `": "`
/// after keys, non-ASCII escaped, so the file is byte-shaped like the Python original's.
fn dumps_indent1(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, 0, &mut out);
    out
}

fn write_json(value: &Value, level: usize, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_json_string(s, out),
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
                out.push('\n');
                out.push_str(&" ".repeat(level + 1));
                write_json(item, level + 1, out);
            }
            out.push('\n');
            out.push_str(&" ".repeat(level));
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('\n');
                out.push_str(&" ".repeat(level + 1));
                write_json_string(key, out);
                out.push_str(": ");
                write_json(item, level + 1, out);
            }
            out.push('\n');
            out.push_str(&" ".repeat(level));
            out.push('}');
        }
    }
}

fn write_json_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if (c as u32) < 0x7f => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

/// The cross-process refresh lock (`auth.lock`, flocked on Unix, LockFileEx'd on
/// Windows): refresh tokens rotate, and a race invalidates one of them. Dropping
/// releases it.
struct FileLock {
    #[allow(dead_code)]
    file: std::fs::File,
}

fn flock(file: &std::fs::File, exclusive: bool) {
    // Blocking, as Python's flock(LOCK_EX) is; a failure leaves the refresh unserialized,
    // which Python would have raised on — there is nothing better to do with it here.
    if exclusive {
        let _ = crate::osutil::lock_file(file, true, true);
    } else {
        crate::osutil::unlock_file(file);
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        flock(&self.file, false);
    }
}

/// `auth.json`: `{"active": <subject>, "accounts": {<subject>: record}}`, plus a stable
/// per-install host ID.
pub struct Store {
    pub root: PathBuf,
    pub path: PathBuf,
}

impl Store {
    /// A store rooted at *root*, or at [`home`] when `None`.
    pub fn new(root: Option<PathBuf>) -> Self {
        let root = root.unwrap_or_else(home);
        let path = root.join("auth.json");
        Store { root, path }
    }

    /// The stored data, with `"active"` and `"accounts"` defaulted in. A missing file is the
    /// empty default; so is a corrupt one (Python raises there — see the module docs).
    pub fn load(&self) -> Map<String, Value> {
        let mut data = crate::osutil::read_text(&self.path)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|v| match v {
                Value::Object(map) => Some(map),
                _ => None,
            })
            .unwrap_or_default();
        data.entry("active".to_string()).or_insert(Value::Null);
        data.entry("accounts".to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        data
    }

    /// Write *path* atomically (temp file, fsync, rename) with mode 0600.
    fn write_private(&self, path: &Path, text: &str) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _, PermissionsExt as _};
            let _ = std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&self.root);
            let tmp = path.with_file_name(format!(
                ".{}.{}.tmp",
                path.file_name().unwrap_or_default().to_string_lossy(),
                std::process::id()
            ));
            {
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .mode(0o600)
                    .open(&tmp)?;
                file.write_all(text.as_bytes())?;
                file.sync_all()?;
            }
            crate::osutil::replace(&tmp, path)?;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
        }
        #[cfg(not(unix))]
        {
            std::fs::create_dir_all(&self.root)?;
            let tmp = path.with_file_name(format!(
                ".{}.{}.tmp",
                path.file_name().unwrap_or_default().to_string_lossy(),
                std::process::id()
            ));
            {
                let mut file = std::fs::File::create(&tmp)?;
                file.write_all(text.as_bytes())?;
                file.sync_all()?;
            }
            crate::osutil::replace(&tmp, path)
        }
    }

    /// Save the whole store, in the Python original's format.
    pub fn save(&self, data: &Map<String, Value>) -> std::io::Result<()> {
        self.write_private(
            &self.path,
            &(dumps_indent1(&Value::Object(data.clone())) + "\n"),
        )
    }

    /// Opaque, stable, per-install ID (urn:uuid form), created once before the first sign-in.
    pub fn host_id(&self) -> std::io::Result<String> {
        let path = self.root.join("host_id");
        if let Ok(value) = crate::osutil::read_text(&path) {
            let value = value.trim();
            if value.starts_with("urn:uuid:") {
                return Ok(value.to_string());
            }
        }
        let value = urn_uuid();
        self.write_private(&path, &(value.clone() + "\n"))?;
        Ok(value)
    }

    /// The active account's record, if there is one.
    pub fn active(&self) -> Option<Value> {
        let data = self.load();
        let subject = data.get("active").and_then(Value::as_str)?;
        if subject.is_empty() {
            return None;
        }
        data.get("accounts")?.as_object()?.get(subject).cloned()
    }

    /// Whether the active account holds a usable ChatGPT-plan sign-in.
    pub fn has_login(&self) -> bool {
        let Some(acct) = self.active() else {
            return false;
        };
        let Some(acct) = acct.as_object() else {
            return false;
        };
        truthy(acct.get("refresh_token")) && truthy(acct.get("plan_usage"))
    }

    /// API keys saved with `freehand login <provider>`, each under the name of the environment
    /// variable it stands in for (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...). Empty and
    /// non-string values are dropped.
    pub fn api_keys(&self) -> Map<String, Value> {
        let data = self.load();
        match data.get("api_keys").and_then(Value::as_object) {
            Some(keys) => keys
                .iter()
                .filter(|(_, v)| v.as_str().is_some_and(|s| !s.is_empty()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            None => Map::new(),
        }
    }

    /// [`Store::locked`] for async callers: flock blocks while another process refreshes,
    /// so acquiring it runs on a blocking thread and the guard is held across the refresh.
    async fn locked_async(&self) -> std::io::Result<FileLock> {
        let root = self.root.clone();
        tokio::task::spawn_blocking(move || Store::new(Some(root)).locked())
            .await
            .unwrap_or_else(|e| Err(std::io::Error::other(e.to_string())))
    }

    fn locked(&self) -> std::io::Result<FileLock> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt as _;
            let _ = std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&self.root);
        }
        #[cfg(not(unix))]
        std::fs::create_dir_all(&self.root)?;
        // read+write, not append: LockFileEx needs GENERIC_READ/WRITE on Windows.
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(self.root.join("auth.lock"))?;
        flock(&file, true);
        Ok(FileLock { file })
    }

    /// Save a key under *name*, or remove it with `None`. Returns whether anything changed.
    pub fn set_api_key(&self, name: &str, value: Option<&str>) -> std::io::Result<bool> {
        let _lock = self.locked()?;
        let mut data = self.load();
        let mut keys = data
            .get("api_keys")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        match value {
            None if !keys.contains_key(name) => return Ok(false),
            None => {
                keys.shift_remove(name);
            }
            Some(value) => {
                keys.insert(name.to_string(), json!(value));
            }
        }
        data.insert("api_keys".to_string(), Value::Object(keys));
        self.save(&data)?;
        Ok(true)
    }

    /// A valid access token for the active account, refreshing it when it is near expiry (or
    /// when *force_refresh*, because the service refused the last one).
    pub async fn access_token(&self, force_refresh: bool) -> Result<String, AuthError> {
        self.access_token_at(force_refresh, &auth_base(), 60.0)
            .await
    }

    async fn access_token_at(
        &self,
        force_refresh: bool,
        base: &str,
        timeout_s: f64,
    ) -> Result<String, AuthError> {
        let need_login =
            || AuthError::NeedLogin("not signed in with ChatGPT; run `freehand login`".into());
        let acct = self.active();
        let acct = acct.as_ref().and_then(Value::as_object);
        let Some(acct) = acct.filter(|a| truthy(a.get("refresh_token"))) else {
            return Err(need_login());
        };
        if !force_refresh && py_float(acct.get("expires_at")) - REFRESH_MARGIN_S > now_s() {
            if let Some(token) = acct.get("access_token").and_then(Value::as_str) {
                return Ok(token.to_string());
            }
        }
        let seen = acct
            .get("access_token")
            .and_then(Value::as_str)
            .map(str::to_string);
        // Serialize across processes: refresh tokens rotate, and a race invalidates one.
        let _lock = self
            .locked_async()
            .await
            .map_err(|e| AuthError::Other(format!("could not lock the sign-in store ({e})")))?;
        let mut data = self.load(); // another process may have refreshed while we waited
        let subject = data
            .get("active")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        // Snapshot what the refresh needs; the record is re-borrowed to write the result.
        let snapshot = subject.as_ref().and_then(|subject| {
            data.get("accounts")
                .and_then(Value::as_object)
                .and_then(|accounts| accounts.get(subject))
                .and_then(Value::as_object)
                .filter(|a| truthy(a.get("refresh_token")))
                .map(|a| {
                    (
                        py_str(a.get("client_id")),
                        py_str(a.get("refresh_token")),
                        a.get("access_token")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        py_float(a.get("expires_at")),
                    )
                })
        });
        let Some((client_id, refresh_token, current_access, expires_at)) = snapshot else {
            return Err(need_login());
        };
        let fresh = expires_at - REFRESH_MARGIN_S > now_s();
        if fresh && (!force_refresh || current_access.as_deref() != seen.as_deref()) {
            if let Some(token) = current_access {
                return Ok(token);
            }
        }
        let fields = vec![
            ("grant_type".to_string(), "refresh_token".to_string()),
            ("client_id".to_string(), client_id),
            ("refresh_token".to_string(), refresh_token),
            ("resource".to_string(), RESOURCE.to_string()),
        ]; // no scope: keep the grant
        let token = match post_form(
            &format!("{base}/api/accounts/oauth/token"),
            &fields,
            timeout_s,
        )
        .await
        {
            Ok(token) => token,
            Err(HttpFail::Status(status, body)) => {
                let code = error_code(&body);
                if code
                    .as_deref()
                    .is_some_and(|c| TERMINAL_REFRESH_ERRORS.contains(&c))
                {
                    let code = code.unwrap_or_default();
                    if let Some(acct) = account_mut(&mut data, subject.as_deref()) {
                        clear_tokens(acct);
                    }
                    let _ = self.save(&data);
                    return Err(AuthError::NeedLogin(format!(
                        "the ChatGPT sign-in is no longer valid ({code}); run `freehand login`"
                    )));
                }
                return Err(AuthError::Other(format!(
                    "token refresh failed (HTTP {status}, {})",
                    code.as_deref().unwrap_or("no error code")
                )));
            }
            Err(fail) => {
                return Err(AuthError::Other(format!(
                    "token refresh failed ({})",
                    fail.class()
                )));
            }
        };
        let access = {
            let acct = account_mut(&mut data, subject.as_deref()).ok_or_else(need_login)?;
            apply_token_response(acct, &token)?;
            py_str(acct.get("access_token"))
        };
        self.save(&data)
            .map_err(|e| AuthError::Other(format!("could not save the sign-in ({e})")))?;
        Ok(access)
    }
}

/// The named account's record, mutably, when it is there.
fn account_mut<'a>(
    data: &'a mut Map<String, Value>,
    subject: Option<&str>,
) -> Option<&'a mut Map<String, Value>> {
    data.get_mut("accounts")
        .and_then(Value::as_object_mut)
        .and_then(|accounts| accounts.get_mut(subject?))
        .and_then(Value::as_object_mut)
}

fn clear_tokens(acct: &mut Map<String, Value>) {
    for key in ["access_token", "refresh_token", "id_token", "expires_at"] {
        acct.shift_remove(key);
    }
}

/// Replace access token, expiry, scopes and (rotated) refresh token together.
fn apply_token_response(acct: &mut Map<String, Value>, token: &Value) -> Result<(), AuthError> {
    let token = token.as_object().cloned().unwrap_or_default();
    for field in ["access_token", "refresh_token", "expires_in"] {
        if !truthy(token.get(field)) {
            return Err(AuthError::Other(format!(
                "token response is missing {field}"
            )));
        }
    }
    let mut scopes: Vec<Value> = py_str(token.get("scope"))
        .split_whitespace()
        .map(|s| json!(s))
        .collect();
    if scopes.is_empty() {
        scopes = acct
            .get("scopes")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
    }
    let plan_usage = scopes.iter().any(|s| s.as_str() == Some(PLAN_SCOPE));
    acct.insert("access_token".into(), token["access_token"].clone());
    acct.insert("refresh_token".into(), token["refresh_token"].clone());
    acct.insert(
        "token_type".into(),
        if truthy(token.get("token_type")) {
            token["token_type"].clone()
        } else {
            json!("Bearer")
        },
    );
    acct.insert(
        "expires_at".into(),
        json!(now_s() + py_float(token.get("expires_in"))),
    );
    acct.insert("scopes".into(), Value::Array(scopes));
    acct.insert("plan_usage".into(), json!(plan_usage));
    acct.insert("saved_at".into(), json!(utc_stamp(now_s())));
    if truthy(token.get("id_token")) {
        acct.insert("id_token".into(), token["id_token"].clone());
    }
    Ok(())
}

// ---- browser sign-in ---------------------------------------------------------------------------------------- //

/// Loopback listener for the browser redirect. It is started before the browser opens.
struct Callback {
    port: u16,
    result: Arc<Mutex<Option<HashMap<String, String>>>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Callback {
    fn start(state: String, port: u16) -> std::io::Result<Callback> {
        let listener = match std::net::TcpListener::bind(("127.0.0.1", port)) {
            Ok(listener) => listener,
            Err(e) => {
                if port == 0 {
                    return Err(e);
                }
                // Only the port may vary.
                std::net::TcpListener::bind(("127.0.0.1", 0))?
            }
        };
        let port = listener.local_addr()?.port();
        let result: Arc<Mutex<Option<HashMap<String, String>>>> = Arc::new(Mutex::new(None));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thread = {
            let result = result.clone();
            let stop = stop.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    if stop.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let Ok(mut stream) = stream else { continue };
                    if handle_callback(&mut stream, &state, &result) {
                        return;
                    }
                }
            })
        };
        Ok(Callback {
            port,
            result,
            stop,
            thread: Some(thread),
        })
    }

    fn redirect_uri(&self) -> String {
        // 127.0.0.1, never localhost.
        format!("http://127.0.0.1:{}{CALLBACK_PATH}", self.port)
    }

    fn wait(&self, timeout_s: f64) -> Option<HashMap<String, String>> {
        let deadline = std::time::Instant::now() + Duration::from_secs_f64(timeout_s.max(0.0));
        loop {
            if let Some(result) = self.result.lock().unwrap().clone() {
                return Some(result);
            }
            if std::time::Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn close(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        // Wake the accept loop so the thread can see the stop flag.
        let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// One callback request; true when the sign-in is decided and the listener may stop.
fn handle_callback(
    stream: &mut std::net::TcpStream,
    state: &str,
    result: &Arc<Mutex<Option<HashMap<String, String>>>>,
) -> bool {
    // A request can arrive in pieces; read until the headers end (or a sane cap).
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(read) => {
                raw.extend_from_slice(&buf[..read]);
                if raw.windows(4).any(|w| w == b"\r\n\r\n") || raw.len() > 65_536 {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let request = String::from_utf8_lossy(&raw);
    let target = request
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("");
    let (path, query) = match target.split_once('?') {
        Some((path, query)) => (path, query),
        None => (target, ""),
    };
    let mut page = |status: u16, text: &str| {
        let body = format!(
            "<!doctype html><meta charset=utf-8><title>Freehand</title>\
             <body style='font-family:system-ui;padding:3em'><p>{text}</p></body>"
        );
        let reason = match status {
            200 => "OK",
            400 => "Bad Request",
            _ => "Not Found",
        };
        let _ = write!(
            stream,
            "HTTP/1.1 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.flush();
    };
    if path != CALLBACK_PATH {
        page(404, "Not found.");
        return false;
    }
    let mut query = parse_query(query);
    if query.get("state").map(String::as_str) != Some(state) {
        // Validate state before anything else; the real callback can still complete.
        page(
            400,
            "This sign-in link does not match the pending Freehand sign-in.",
        );
        return false;
    }
    if query.contains_key("error") {
        page(400, "ChatGPT was not connected. You can close this window.");
    } else if !query.contains_key("code") {
        page(400, "The callback did not contain an authorization code.");
        query = HashMap::from([("error".to_string(), "missing_code".to_string())]);
    } else {
        page(
            200,
            "Signed in. You can close this window and return to the terminal.",
        );
    }
    *result.lock().unwrap() = Some(query);
    true
}

/// Validate the ID token's claims. It comes straight from the token endpoint over TLS, which
/// OpenID Connect Core (3.1.3.7) accepts in place of checking the signature.
pub fn check_id_token(
    id_token: &str,
    client_id: &str,
    nonce: &str,
) -> Result<Map<String, Value>, AuthError> {
    check_id_token_at(id_token, client_id, nonce, &auth_base())
}

fn check_id_token_at(
    id_token: &str,
    client_id: &str,
    nonce: &str,
    base: &str,
) -> Result<Map<String, Value>, AuthError> {
    let claims = jwt_claims(id_token)?;
    if claims.get("iss").and_then(Value::as_str) != Some(base) {
        return Err(AuthError::Other("ID token issuer does not match".into()));
    }
    let aud_ok = match claims.get("aud") {
        Some(Value::Array(auds)) => auds.iter().any(|a| a.as_str() == Some(client_id)),
        other => other.and_then(Value::as_str) == Some(client_id),
    };
    if !aud_ok {
        return Err(AuthError::Other(
            "ID token audience does not match the issued client ID".into(),
        ));
    }
    if py_float(claims.get("exp")) < now_s() - 60.0 {
        return Err(AuthError::Other("ID token has expired".into()));
    }
    if claims.get("nonce").and_then(Value::as_str) != Some(nonce) {
        return Err(AuthError::Other(
            "ID token nonce does not match this sign-in".into(),
        ));
    }
    if !truthy(claims.get("sub")) {
        return Err(AuthError::Other("ID token has no subject".into()));
    }
    Ok(claims)
}

/// Opens the authorize URL in the person's browser.
pub type OpenBrowser = Box<dyn FnMut(&str) + Send>;
/// Tells the person what to do (the authorize URL, by default on stdout).
pub type Notify = Box<dyn FnMut(&str) + Send>;

/// How [`login`] runs: the browser opener and notifier are injectable, as in Python.
pub struct LoginOptions {
    pub new_account: bool,
    pub port: u16,
    pub open_browser: Option<OpenBrowser>,
    pub notify: Notify,
    pub timeout_s: f64,
    /// The auth service base; `None` reads [`auth_base`] (tests point it at a fake).
    pub base: Option<String>,
}

impl Default for LoginOptions {
    fn default() -> Self {
        LoginOptions {
            new_account: false,
            port: DEFAULT_PORT,
            open_browser: None,
            notify: Box::new(|text| println!("{text}")),
            timeout_s: 600.0,
            base: None,
        }
    }
}

fn open_in_browser(url: &str) {
    // webbrowser.open, minimally: the notify text already carries the URL to visit by hand.
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut cmd = std::process::Command::new("open");
        cmd.arg(url);
        cmd
    };
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut cmd = std::process::Command::new("cmd");
        cmd.args(["/C", "start", "", url]);
        cmd
    };
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let mut cmd = {
        let mut cmd = std::process::Command::new("xdg-open");
        cmd.arg(url);
        cmd
    };
    let _ = cmd
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

/// Run the browser sign-in. Returns (account record, first_sign_in).
pub async fn login(
    store: &Store,
    mut opts: LoginOptions,
) -> Result<(Map<String, Value>, bool), AuthError> {
    let base = opts.base.clone().unwrap_or_else(auth_base);
    let host_id = store
        .host_id()
        .map_err(|e| AuthError::Other(format!("could not write the host ID ({e})")))?;
    let existing = if opts.new_account {
        None
    } else {
        store.active().and_then(|v| v.as_object().cloned())
    };
    let reauth = existing
        .as_ref()
        .is_some_and(|acct| truthy(acct.get("client_id")));
    let client_id = if reauth {
        py_str(existing.as_ref().and_then(|a| a.get("client_id")))
    } else {
        DYNAMIC_CLIENT_ID.to_string()
    };
    let verifier = b64url(&random_bytes::<32>());
    let (state, nonce) = (token_urlsafe(), token_urlsafe());
    let cb = Callback::start(state.clone(), opts.port)
        .map_err(|e| AuthError::Other(format!("could not start the sign-in listener ({e})")))?;
    let redirect_uri = cb.redirect_uri();
    let result = {
        use sha2::Digest as _;
        let mut params: Vec<(String, String)> = vec![
            ("client_id".into(), client_id.clone()),
            ("response_type".into(), "code".into()),
            ("redirect_uri".into(), redirect_uri.clone()),
            ("scope".into(), SCOPE.into()),
            ("resource".into(), RESOURCE.into()),
            ("state".into(), state),
            ("nonce".into(), nonce.clone()),
            (
                "code_challenge".into(),
                b64url(&sha2::Sha256::digest(verifier.as_bytes())),
            ),
            ("code_challenge_method".into(), "S256".into()),
            ("ext_agent_host_id".into(), host_id.clone()),
        ];
        if reauth {
            if let Some(email) = existing
                .as_ref()
                .and_then(|a| a.get("email"))
                .filter(|v| truthy(Some(v)))
            {
                params.push(("login_hint".into(), py_str(Some(email))));
            }
        } else {
            // First registration only.
            params.push(("agent_name_hint".into(), AGENT_NAME.into()));
        }
        let url = format!("{base}/api/accounts/authorize?{}", urlencode(&params));
        (opts.notify)(&format!(
            "Continue with ChatGPT in your browser. If it does not open, visit:\n{url}"
        ));
        match opts.open_browser.as_mut() {
            Some(open) => open(&url),
            None => open_in_browser(&url),
        }
        // Waiting for the person is blocking; keep it off the async runtime's threads.
        let timeout_s = opts.timeout_s;
        tokio::task::spawn_blocking(move || {
            let mut cb = cb;
            let result = cb.wait(timeout_s);
            cb.close();
            result
        })
        .await
        .unwrap_or(None)
    };
    let Some(result) = result else {
        return Err(AuthError::Other(
            "timed out waiting for the browser sign-in".into(),
        ));
    };
    if let Some(error) = result.get("error") {
        return Err(AuthError::Other(format!(
            "ChatGPT sign-in was not completed ({error})"
        )));
    }
    let issued = result.get("client_id").cloned();
    let issued = if reauth {
        if issued.as_deref().is_some_and(|id| id != client_id) {
            return Err(AuthError::Other(
                "the callback returned a different client ID than this registration; not saved"
                    .into(),
            ));
        }
        client_id
    } else {
        match issued {
            Some(id) if id != DYNAMIC_CLIENT_ID => id,
            _ => {
                return Err(AuthError::Other(
                    "registration incomplete: the callback did not contain an issued client ID"
                        .into(),
                ))
            }
        }
    };
    let fields = vec![
        ("grant_type".into(), "authorization_code".into()),
        ("client_id".into(), issued.clone()),
        ("code".into(), result["code"].clone()),
        ("code_verifier".into(), verifier),
        ("redirect_uri".into(), redirect_uri),
        ("resource".into(), RESOURCE.into()),
    ];
    let token = match post_form(&format!("{base}/api/accounts/oauth/token"), &fields, 60.0).await {
        Ok(token) => token,
        Err(HttpFail::Status(status, body)) => {
            let code = error_code(&body);
            return Err(AuthError::Other(format!(
                "code exchange failed (HTTP {status}, {}); run `freehand login` again",
                code.as_deref().unwrap_or("no error code")
            )));
        }
        Err(fail) => {
            return Err(AuthError::Other(format!(
                "code exchange failed ({}); run `freehand login` again",
                fail.class()
            )));
        }
    };
    let Some(id_token) = token
        .get("id_token")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
    else {
        return Err(AuthError::Other(
            "token response did not contain an ID token".into(),
        ));
    };
    let claims = check_id_token_at(id_token, &issued, &nonce, &base)?;
    let subject = py_str(claims.get("sub"));
    if reauth {
        if let Some(previous) = existing
            .as_ref()
            .and_then(|a| a.get("subject"))
            .filter(|v| truthy(Some(v)))
        {
            if py_str(Some(previous)) != subject {
                return Err(AuthError::Other(
                    "signed in as a different account; use `freehand login --new-account` to add it"
                        .into(),
                ));
            }
        }
    }
    let mut data = store.load();
    let accounts = data
        .entry("accounts".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if !accounts.is_object() {
        *accounts = Value::Object(Map::new());
    }
    let accounts = accounts.as_object_mut().expect("object just ensured");
    let mut acct = accounts
        .get(&subject)
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let first = !truthy(acct.get("client_id"));
    acct.insert("subject".into(), json!(subject));
    acct.insert(
        "email".into(),
        claims.get("email").cloned().unwrap_or(Value::Null),
    );
    acct.insert(
        "issuer".into(),
        claims.get("iss").cloned().unwrap_or(Value::Null),
    );
    acct.insert("client_id".into(), json!(issued));
    acct.insert("ext_agent_host_id".into(), json!(host_id));
    apply_token_response(&mut acct, &token)?;
    accounts.insert(subject.clone(), Value::Object(acct.clone()));
    data.insert("active".into(), json!(subject));
    store
        .save(&data)
        .map_err(|e| AuthError::Other(format!("could not save the sign-in ({e})")))?;
    Ok((acct, first))
}

/// Revoke the refresh token, then clear the tokens. Keeps the issued client ID and the host
/// ID. Returns whether revocation was confirmed.
pub async fn logout(store: &Store) -> Result<bool, AuthError> {
    logout_at(store, &auth_base(), 1.0).await
}

async fn logout_at(store: &Store, base: &str, delay_scale: f64) -> Result<bool, AuthError> {
    let mut data = store.load();
    let subject = data
        .get("active")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let acct = subject.as_ref().and_then(|subject| {
        data.get_mut("accounts")
            .and_then(Value::as_object_mut)
            .and_then(|accounts| accounts.get_mut(subject))
            .and_then(Value::as_object_mut)
    });
    let Some(acct) = acct.filter(|a| truthy(a.get("refresh_token"))) else {
        return Ok(true);
    };
    let refresh_token = py_str(acct.get("refresh_token"));
    let client_id = py_str(acct.get("client_id"));
    let mut revoked = false;
    for attempt in 0..3 {
        let outcome = async {
            let discovery = get_json(
                &format!("{base}/.well-known/openid-configuration"),
                None,
                60.0,
            )
            .await?;
            let endpoint = discovery
                .get("revocation_endpoint")
                .and_then(Value::as_str)
                .ok_or(HttpFail::Transport("KeyError"))?;
            post_form(
                endpoint,
                &[
                    ("token".into(), refresh_token.clone()),
                    ("token_type_hint".into(), "refresh_token".into()),
                    ("client_id".into(), client_id.clone()),
                ],
                60.0,
            )
            .await
        }
        .await;
        match outcome {
            Ok(_) => {
                revoked = true;
                break;
            }
            Err(HttpFail::Status(status, _)) if status < 500 => break,
            Err(_) => {}
        }
        tokio::time::sleep(Duration::from_secs_f64(delay_scale * (attempt + 1) as f64)).await;
    }
    // Re-borrow: the account record is cleared and saved either way.
    if let Some(subject) = &subject {
        if let Some(acct) = data
            .get_mut("accounts")
            .and_then(Value::as_object_mut)
            .and_then(|accounts| accounts.get_mut(subject))
            .and_then(Value::as_object_mut)
        {
            clear_tokens(acct);
        }
    }
    store
        .save(&data)
        .map_err(|e| AuthError::Other(format!("could not save the sign-in ({e})")))?;
    Ok(revoked)
}

/// Models this credential may use, in the server's order, as `{"slug", "name"}` records.
/// Plan sign-in returns `{"models": [...]}` with slug, display_name and visibility (show only
/// "list"); an API key returns the standard `{"data": [{"id": ...}]}`.
pub async fn list_models(
    token: &str,
    api_base: &str,
    timeout_s: f64,
) -> Result<Vec<Map<String, Value>>, AuthError> {
    let data = get_json(
        &format!("{}/models", api_base.trim_end_matches('/')),
        Some(token),
        timeout_s,
    )
    .await
    .map_err(|fail| match fail {
        HttpFail::Status(status, _) => {
            AuthError::Other(format!("listing models failed (HTTP {status})"))
        }
        fail => AuthError::Other(format!("listing models failed ({})", fail.class())),
    })?;
    if let Some(models) = data.get("models").and_then(Value::as_array) {
        return Ok(models
            .iter()
            .filter(|m| {
                m.get("visibility")
                    .and_then(Value::as_str)
                    .unwrap_or("list")
                    == "list"
                    && truthy(m.get("slug"))
            })
            .map(|m| {
                let slug = m.get("slug").cloned().unwrap_or(Value::Null);
                let name = if truthy(m.get("display_name")) {
                    m["display_name"].clone()
                } else {
                    slug.clone()
                };
                Map::from_iter([("slug".to_string(), slug), ("name".to_string(), name)])
            })
            .collect());
    }
    Ok(data
        .get("data")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|m| truthy(m.get("id")))
                .map(|m| {
                    Map::from_iter([
                        ("slug".to_string(), m["id"].clone()),
                        ("name".to_string(), m["id"].clone()),
                    ])
                })
                .collect()
        })
        .unwrap_or_default())
}

// ---- Google Cloud (Vertex AI) ------------------------------------------------------------------------------- //
// Vertex AI takes no API key: requests carry an access token from the person's Google sign-in
// (Application Default Credentials: `gcloud auth application-default login`, a service
// account's file, or the metadata server of a Google machine). Python delegates reading and
// refreshing it to Google's optional library; this port does it directly (see module docs).

/// Where Application Default Credentials are kept on this machine, when they are; `None` on a
/// Google machine that has only its metadata server.
pub fn google_credentials_file() -> Option<PathBuf> {
    google_credentials_file_from(
        std::env::var("GOOGLE_APPLICATION_CREDENTIALS")
            .ok()
            .as_deref(),
        std::env::var("APPDATA").ok().as_deref(),
        std::env::var("CLOUDSDK_CONFIG").ok().as_deref(),
        &home_dir(),
        cfg!(windows),
    )
}

fn google_credentials_file_from(
    named: Option<&str>,
    appdata: Option<&str>,
    cloudsdk_config: Option<&str>,
    home: &Path,
    windows: bool,
) -> Option<PathBuf> {
    if let Some(named) = named.filter(|v| !v.is_empty()) {
        return Some(expand_user(named, home));
    }
    let root = if windows {
        appdata
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("AppData").join("Roaming"))
            .join("gcloud")
    } else {
        cloudsdk_config
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".config").join("gcloud"))
    };
    let found = root.join("application_default_credentials.json");
    found.is_file().then_some(found)
}

fn expand_user(path: &str, home: &Path) -> PathBuf {
    if path == "~" {
        return home.to_path_buf();
    }
    if let Some(rest) = path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")) {
        return home.join(rest);
    }
    PathBuf::from(path)
}

/// Whether Google sign-in support is there. Python checks for its optional library; this port
/// carries the implementation, so it is always installed.
pub fn google_installed() -> bool {
    true
}

/// Why there is no Google sign-in to use, in words for the person; `None` when there seems to
/// be one. Reads files only: whether the sign-in still works is learned when a token is asked
/// for.
pub fn google_problem() -> Option<String> {
    google_problem_from(
        std::env::var("GOOGLE_APPLICATION_CREDENTIALS")
            .ok()
            .as_deref(),
        google_credentials_file(),
    )
}

fn google_problem_from(named: Option<&str>, file: Option<PathBuf>) -> Option<String> {
    if named.is_some_and(|v| !v.is_empty()) {
        if let Some(path) = &file {
            if !path.is_file() {
                return Some(format!(
                    "GOOGLE_APPLICATION_CREDENTIALS names {}, which does not exist.",
                    path.display()
                ));
            }
        }
    }
    if file.is_none() {
        return Some(GOOGLE_LOGIN.to_string());
    }
    None
}

/// A cached Google token and the credential source it came from.
struct GoogleCache {
    source: String,
    token: String,
    expires_at: f64,
}

/// The Google credential cache (Python's `_google`): one sign-in, read once, refreshed when
/// it is about to expire (tokens last an hour) or when the service refused the last one.
#[derive(Default)]
struct GoogleCreds {
    cache: Option<GoogleCache>,
}

/// Refresh a Google token this close to expiry (google-auth's refresh threshold).
const GOOGLE_REFRESH_MARGIN_S: f64 = 225.0;

impl GoogleCreds {
    async fn token(
        &mut self,
        force_refresh: bool,
        file: Option<PathBuf>,
        metadata_host: &str,
    ) -> Result<String, AuthError> {
        let source = match &file {
            Some(path) => format!("file:{}", path.display()),
            None => format!("metadata:{metadata_host}"),
        };
        if let Some(cache) = &self.cache {
            if cache.source == source
                && !force_refresh
                && cache.expires_at - GOOGLE_REFRESH_MARGIN_S > now_s()
            {
                return Ok(cache.token.clone());
            }
        }
        let had_cache = self.cache.as_ref().is_some_and(|c| c.source == source);
        let (token, expires_in) = match &file {
            Some(path) => self.refresh_from_file(path).await?,
            None => match metadata_token(metadata_host).await {
                Ok(pair) => pair,
                Err(err) if !had_cache => {
                    // No file and no metadata server: there is no sign-in to use.
                    let _ = err;
                    return Err(AuthError::NeedLogin(GOOGLE_LOGIN.into()));
                }
                Err(err) => return Err(err),
            },
        };
        self.cache = Some(GoogleCache {
            source,
            token: token.clone(),
            expires_at: now_s() + expires_in,
        });
        Ok(token)
    }

    async fn refresh_from_file(&mut self, path: &Path) -> Result<(String, f64), AuthError> {
        let text =
            std::fs::read_to_string(path).map_err(|_| AuthError::NeedLogin(GOOGLE_LOGIN.into()))?;
        let creds: Value =
            serde_json::from_str(&text).map_err(|_| AuthError::NeedLogin(GOOGLE_LOGIN.into()))?;
        let creds = creds
            .as_object()
            .ok_or_else(|| AuthError::NeedLogin(GOOGLE_LOGIN.into()))?;
        let kind = creds.get("type").and_then(Value::as_str).unwrap_or("");
        let token_uri = creds
            .get("token_uri")
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
            .unwrap_or("https://oauth2.googleapis.com/token");
        let fields: Vec<(String, String)> = match kind {
            "authorized_user" => vec![
                ("grant_type".into(), "refresh_token".into()),
                ("client_id".into(), py_str(creds.get("client_id"))),
                ("client_secret".into(), py_str(creds.get("client_secret"))),
                ("refresh_token".into(), py_str(creds.get("refresh_token"))),
                ("scope".into(), GOOGLE_SCOPES.join(" ")),
            ],
            "service_account" => {
                let assertion = service_account_assertion(creds, token_uri).map_err(|detail| {
                    self.cache = None;
                    AuthError::NeedLogin(format!(
                        "The Google sign-in could not be refreshed ({detail}). Run \
                         `gcloud auth application-default login`."
                    ))
                })?;
                vec![
                    (
                        "grant_type".into(),
                        "urn:ietf:params:oauth:grant-type:jwt-bearer".into(),
                    ),
                    ("assertion".into(), assertion),
                ]
            }
            other => {
                return Err(AuthError::Other(format!(
                    "unsupported Google credential type {other:?}; use \
                     `gcloud auth application-default login` or a service account file"
                )));
            }
        };
        match post_form(token_uri, &fields, 60.0).await {
            Ok(data) => {
                let token = data
                    .get("access_token")
                    .and_then(Value::as_str)
                    .filter(|t| !t.is_empty())
                    .ok_or_else(|| {
                        self.cache = None;
                        AuthError::NeedLogin(
                            "The Google sign-in could not be refreshed (no access token in the \
                             response). Run `gcloud auth application-default login`."
                                .into(),
                        )
                    })?;
                Ok((token.to_string(), py_float(data.get("expires_in")).max(0.0)))
            }
            Err(HttpFail::Status(status, body)) => {
                // A revoked or expired sign-in: read it again once the person renews it.
                self.cache = None;
                let detail = error_code(&body).unwrap_or_else(|| format!("HTTP {status}"));
                Err(AuthError::NeedLogin(format!(
                    "The Google sign-in could not be refreshed ({detail}). Run \
                     `gcloud auth application-default login`."
                )))
            }
            Err(fail) => Err(AuthError::Other(format!(
                "Google's sign-in service could not be reached: {}",
                fail.class()
            ))),
        }
    }
}

/// The signed JWT a service account exchanges for a token (RS256, scope in the claims).
fn service_account_assertion(
    creds: &Map<String, Value>,
    token_uri: &str,
) -> Result<String, String> {
    let email = py_str(creds.get("client_email"));
    let pem = py_str(creds.get("private_key"));
    let der = pem_der(&pem).ok_or("the service account key is not a PEM private key")?;
    // Google writes PKCS#8 ("BEGIN PRIVATE KEY"); older files may be PKCS#1.
    let key = ring::signature::RsaKeyPair::from_pkcs8(&der)
        .or_else(|_| ring::signature::RsaKeyPair::from_der(&der))
        .map_err(|_| "the service account key could not be read".to_string())?;
    let mut header = Map::new();
    header.insert("alg".into(), json!("RS256"));
    header.insert("typ".into(), json!("JWT"));
    if let Some(kid) = creds
        .get("private_key_id")
        .and_then(Value::as_str)
        .filter(|v| !v.is_empty())
    {
        header.insert("kid".into(), json!(kid));
    }
    let iat = now_s() as i64;
    let claims = json!({
        "iss": email,
        "sub": email,
        "aud": token_uri,
        "iat": iat,
        "exp": iat + 3600,
        "scope": GOOGLE_SCOPES.join(" "),
    });
    let signing_input = format!(
        "{}.{}",
        b64url(
            serde_json::to_string(&Value::Object(header))
                .unwrap()
                .as_bytes()
        ),
        b64url(serde_json::to_string(&claims).unwrap().as_bytes())
    );
    let mut signature = vec![0u8; key.public().modulus_len()];
    key.sign(
        &ring::signature::RSA_PKCS1_SHA256,
        &ring::rand::SystemRandom::new(),
        signing_input.as_bytes(),
        &mut signature,
    )
    .map_err(|_| "the service account assertion could not be signed".to_string())?;
    Ok(format!("{signing_input}.{}", b64url(&signature)))
}

fn pem_der(pem: &str) -> Option<Vec<u8>> {
    use base64::Engine as _;
    let body: String = pem
        .lines()
        .filter(|line| !line.starts_with("-----"))
        .collect::<Vec<_>>()
        .join("");
    base64::engine::general_purpose::STANDARD
        .decode(body.trim())
        .ok()
}

/// A token from the GCE metadata server (a Google machine's own sign-in).
async fn metadata_token(host: &str) -> Result<(String, f64), AuthError> {
    let url = format!("http://{host}/computeMetadata/v1/instance/service-accounts/default/token");
    let resp = http_client(5.0)
        .get(&url)
        .header("Metadata-Flavor", "Google")
        .send()
        .await
        .map_err(|e| {
            AuthError::Other(format!(
                "Google's sign-in service could not be reached: {}",
                transport_class(&e)
            ))
        })?;
    let data = read_json(resp).await.map_err(|fail| match fail {
        HttpFail::Status(status, _) => AuthError::Other(format!(
            "Google's sign-in service could not be reached: HTTP {status}"
        )),
        fail => AuthError::Other(format!(
            "Google's sign-in service could not be reached: {}",
            fail.class()
        )),
    })?;
    let token = data
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
        .ok_or_else(|| AuthError::NeedLogin(GOOGLE_LOGIN.into()))?;
    Ok((token.to_string(), py_float(data.get("expires_in")).max(0.0)))
}

static GOOGLE: OnceLock<tokio::sync::Mutex<GoogleCreds>> = OnceLock::new();

/// An access token from the Google sign-in, refreshed when it is about to expire (they last
/// an hour) or when *force_refresh* (the service refused the last one). NeedLogin when there
/// is none to use; a retryable error when Google could not be reached.
pub async fn google_token(force_refresh: bool) -> Result<String, AuthError> {
    let host = std::env::var("GCE_METADATA_HOST")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "metadata.google.internal".to_string());
    let creds = GOOGLE.get_or_init(|| tokio::sync::Mutex::new(GoogleCreds::default()));
    creds
        .lock()
        .await
        .token(force_refresh, google_credentials_file(), &host)
        .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A fresh temporary directory (never the real home).
    fn temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "freehand-rs-auth-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A store rooted in a fresh temporary directory with *auth_json* written into it.
    fn store_with(auth_json: Option<&str>) -> (Store, PathBuf) {
        let dir = temp_dir("store");
        if let Some(text) = auth_json {
            std::fs::write(dir.join("auth.json"), text).unwrap();
        }
        (Store::new(Some(dir.clone())), dir)
    }

    const SIGNED_IN: &str = r#"{
        "active": "subject-1",
        "accounts": {"subject-1": {
            "refresh_token": "fake-refresh",
            "access_token": "fake-access",
            "plan_usage": true,
            "expires_at": 9999999999
        }},
        "api_keys": {"OPENAI_API_KEY": "fake-key", "EMPTY": "", "NUM": 3}
    }"#;

    #[test]
    fn constants_are_the_python_strings() {
        assert_eq!(USER_AGENT, concat!("freehand/", env!("CARGO_PKG_VERSION")));
        assert_eq!(AGENT_NAME, "Freehand");
        assert_eq!(DYNAMIC_CLIENT_ID, "dynamic_agent_client");
        assert_eq!(RESOURCE, "https://api.openai.com/v1");
        assert_eq!(
            SCOPE,
            "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
        );
        assert_eq!(CALLBACK_PATH, "/auth/callback");
        assert_eq!(DEFAULT_PORT, 1455);
        assert_eq!(USAGE_URL, "https://chatgpt.com/settings/usage");
        assert_eq!(
            GOOGLE_INSTALL,
            "Vertex AI needs Google's sign-in library: pip install 'freehand-ai[vertex]'"
        );
        assert_eq!(
            GOOGLE_LOGIN,
            "Not signed in to Google Cloud. Run `gcloud auth application-default login`."
        );
        assert_eq!(
            GOOGLE_SCOPES,
            ["https://www.googleapis.com/auth/cloud-platform"]
        );
        assert!(google_installed());
    }

    #[test]
    fn error_code_shapes() {
        assert_eq!(
            error_code(r#"{"error": {"code": "invalid_grant", "type": "oauth"}}"#).as_deref(),
            Some("invalid_grant")
        );
        assert_eq!(
            error_code(r#"{"error": {"code": null, "type": "oauth"}}"#).as_deref(),
            Some("oauth")
        );
        assert_eq!(
            error_code(r#"{"error": {"code": "", "type": "oauth"}}"#).as_deref(),
            Some("oauth")
        );
        assert_eq!(error_code(r#"{"error": {"message": "no"}}"#), None);
        assert_eq!(
            error_code(r#"{"error": {"code": 5, "type": "oauth"}}"#),
            None
        );
        assert_eq!(
            error_code(r#"{"error": "invalid_grant"}"#).as_deref(),
            Some("invalid_grant")
        );
        assert_eq!(
            error_code(r#"{"code": "invalid_grant"}"#).as_deref(),
            Some("invalid_grant")
        );
        assert_eq!(
            error_code(r#"{"error": 5, "code": "invalid_grant"}"#).as_deref(),
            Some("invalid_grant")
        );
        assert_eq!(error_code(r#"{"code": 5}"#), None);
        assert_eq!(error_code("{}"), None);
        assert_eq!(error_code("not json"), None);
        assert_eq!(error_code("[1, 2]"), None);
        assert_eq!(error_code(""), None);
    }

    #[test]
    fn encoding_helpers_match_python() {
        assert_eq!(b64url(&[251, 255]), "-_8");
        assert_eq!(b64url_decode("-_8").unwrap(), vec![251, 255]);
        assert_eq!(quote_plus("a b+c/d~e"), "a+b%2Bc%2Fd~e");
        let query = parse_query("a=1&a=2&b=&c=x+y%21&d");
        assert_eq!(query["a"], "1");
        assert!(!query.contains_key("b") && !query.contains_key("d"));
        assert_eq!(query["c"], "x y!");
        assert_eq!(utc_stamp(0.0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_stamp(1_767_225_600.0), "2026-01-01T00:00:00Z");
        assert!(urn_uuid().starts_with("urn:uuid:"));
        assert_eq!(token_urlsafe().len(), 43);
        let claims = jwt_claims(&fake_jwt(json!({"sub": "user-1"}))).unwrap();
        assert_eq!(claims["sub"], "user-1");
        assert!(jwt_claims("not-a-jwt")
            .unwrap_err()
            .to_string()
            .starts_with("malformed ID token"));
    }

    #[tokio::test]
    async fn missing_and_corrupt_files_are_signed_out() {
        let (store, dir) = store_with(None);
        let data = store.load();
        assert_eq!(data["active"], Value::Null);
        assert_eq!(data["accounts"], Value::Object(Map::new()));
        assert_eq!(store.active(), None);
        assert!(!store.has_login());
        assert!(store.api_keys().is_empty());
        let err = store
            .access_token_at(false, "http://127.0.0.1:1", 1.0)
            .await
            .unwrap_err();
        assert!(err.is_need_login());
        assert_eq!(
            err.to_string(),
            "not signed in with ChatGPT; run `freehand login`"
        );
        std::fs::remove_dir_all(&dir).unwrap();

        // Python raises ValueError here; the port returns the default (module docs).
        let (store, dir) = store_with(Some("{not json"));
        assert_eq!(store.load()["active"], Value::Null);
        assert!(!store.has_login());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn signed_in_store_and_api_keys() {
        let (store, dir) = store_with(Some(SIGNED_IN));
        assert!(store.has_login());
        assert!(store.active().is_some());
        let keys = store.api_keys();
        assert_eq!(keys.len(), 1);
        assert!(keys["OPENAI_API_KEY"].as_str() == Some("fake-key"));
        // Unexpired: the stored token comes back without a refresh (base unreachable).
        assert!(
            store
                .access_token_at(false, "http://127.0.0.1:1", 1.0)
                .await
                .as_deref()
                == Ok("fake-access")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn has_login_needs_refresh_token_and_plan_usage() {
        for (auth_json, need_login) in [
            (
                r#"{"active": "s", "accounts": {"s": {"refresh_token": "fake", "plan_usage": false}}}"#,
                false,
            ),
            (
                r#"{"active": "s", "accounts": {"s": {"plan_usage": true}}}"#,
                true,
            ),
            (
                r#"{"active": "s", "accounts": {"s": {"refresh_token": "", "plan_usage": true}}}"#,
                true,
            ),
            (
                r#"{"active": "gone", "accounts": {"s": {"refresh_token": "fake", "plan_usage": true}}}"#,
                true,
            ),
            (
                r#"{"active": null, "accounts": {"s": {"refresh_token": "fake", "plan_usage": true}}}"#,
                true,
            ),
        ] {
            let (store, dir) = store_with(Some(auth_json));
            assert!(!store.has_login(), "{auth_json}");
            assert_eq!(
                store
                    .access_token_at(false, "http://127.0.0.1:1", 1.0)
                    .await
                    .unwrap_err()
                    .is_need_login(),
                need_login,
                "{auth_json}"
            );
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn save_format_is_pythons_and_private() {
        let (store, dir) = store_with(None);
        let mut data = store.load();
        data.insert("active".into(), json!("user-1"));
        data.insert(
            "accounts".into(),
            json!({"user-1": {"email": "dev@example.com", "scopes": ["openid"], "plan_usage": true}}),
        );
        store.save(&data).unwrap();
        let text = std::fs::read_to_string(&store.path).unwrap();
        assert_eq!(
            text,
            "{\n \"active\": \"user-1\",\n \"accounts\": {\n  \"user-1\": {\n   \"email\": \
             \"dev@example.com\",\n   \"scopes\": [\n    \"openid\"\n   ],\n   \"plan_usage\": true\n  }\n }\n}\n"
        );
        // The Python original parses exactly what was written.
        assert_eq!(store.load()["active"], "user-1");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&store.path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        // set_api_key adds, reports no-change on removing an absent key, and removes.
        assert!(store
            .set_api_key("OPENAI_API_KEY", Some("fake-key"))
            .unwrap());
        assert_eq!(store.api_keys()["OPENAI_API_KEY"], "fake-key");
        assert!(!store.set_api_key("ANTHROPIC_API_KEY", None).unwrap());
        assert!(store.set_api_key("OPENAI_API_KEY", None).unwrap());
        assert!(store.api_keys().is_empty());
        // host_id is created once and stable.
        let host = store.host_id().unwrap();
        assert!(host.starts_with("urn:uuid:"));
        assert_eq!(store.host_id().unwrap(), host);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // ---- a fake auth server, mirroring tests/fakes.py FakeAuth ------------------------------------------- //

    struct Recorded {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        form: HashMap<String, String>,
    }

    /// A one-shot-per-connection HTTP fake on an ephemeral loopback port.
    fn fake_server<F>(handler: F) -> String
    where
        F: Fn(&Recorded) -> (u16, String) + Send + Sync + 'static,
    {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        let handler = Arc::new(handler);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let handler = handler.clone();
                std::thread::spawn(move || {
                    let mut raw = Vec::new();
                    let mut buf = [0u8; 4096];
                    let mut body_at = None;
                    loop {
                        let read = stream.read(&mut buf).unwrap_or(0);
                        if read == 0 {
                            break;
                        }
                        raw.extend_from_slice(&buf[..read]);
                        if body_at.is_none() {
                            body_at = raw.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4);
                        }
                        if let Some(at) = body_at {
                            let head = String::from_utf8_lossy(&raw[..at]).into_owned();
                            let length: usize = head
                                .lines()
                                .find_map(|line| {
                                    line.to_ascii_lowercase()
                                        .strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse().ok())
                                })
                                .unwrap_or(0);
                            if raw.len() >= at + length {
                                break;
                            }
                        }
                    }
                    let text = String::from_utf8_lossy(&raw).into_owned();
                    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
                    let mut lines = head.lines();
                    let request_line = lines.next().unwrap_or("");
                    let mut parts = request_line.split_whitespace();
                    let recorded = Recorded {
                        method: parts.next().unwrap_or("").to_string(),
                        path: parts.next().unwrap_or("").to_string(),
                        headers: lines
                            .filter_map(|line| line.split_once(':'))
                            .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
                            .collect(),
                        form: parse_query(body),
                    };
                    let (status, payload) = handler(&recorded);
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                        payload.len()
                    );
                    let _ = stream.flush();
                });
            }
        });
        url
    }

    fn fake_jwt(claims: Value) -> String {
        format!(
            "{}.{}.{}",
            b64url(br#"{"alg":"none"}"#),
            b64url(serde_json::to_string(&claims).unwrap().as_bytes()),
            b64url(b"sig")
        )
    }

    #[derive(Default)]
    struct FakeAuthState {
        scope: String,
        nonce: Option<String>,
        refresh_error: Option<String>,
        issued: usize,
        forms: Vec<HashMap<String, String>>,
        revoked: Vec<HashMap<String, String>>,
        revoke_failures: usize,
        refresh_delay_ms: u64,
        rotate: bool,
        valid_refresh: String,
    }

    /// OpenAI's sign-in endpoints as far as Freehand uses them; records every form.
    fn fake_auth(scope: &str) -> (String, Arc<Mutex<FakeAuthState>>) {
        let state = Arc::new(Mutex::new(FakeAuthState {
            scope: scope.to_string(),
            valid_refresh: "refresh-0".to_string(),
            ..FakeAuthState::default()
        }));
        let url = {
            let state = state.clone();
            fake_server(move |req| {
                // The URL is needed inside token claims; recover it from the Host header.
                let host = req
                    .headers
                    .iter()
                    .find(|(k, _)| k == "host")
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default();
                let base = format!("http://{host}");
                let mut state = state.lock().unwrap();
                match (req.method.as_str(), req.path.as_str()) {
                    ("GET", "/.well-known/openid-configuration") => (
                        200,
                        json!({"revocation_endpoint": format!("{base}/oauth/revoke")}).to_string(),
                    ),
                    ("GET", "/v1/models") => (
                        200,
                        json!({"models": [
                            {"slug": "gpt-6.1-sol", "display_name": "GPT-6.1 Sol", "visibility": "list"},
                            {"slug": "internal-x", "display_name": "X", "visibility": "hide"}
                        ]})
                        .to_string(),
                    ),
                    ("POST", "/oauth/revoke") => {
                        if state.revoke_failures > 0 {
                            state.revoke_failures -= 1;
                            return (500, json!({"error": "boom"}).to_string());
                        }
                        state.revoked.push(req.form.clone());
                        (200, String::new())
                    }
                    ("POST", "/api/accounts/oauth/token") => {
                        state.forms.push(req.form.clone());
                        if req.form.get("grant_type").map(String::as_str) == Some("refresh_token") {
                            if let Some(error) = &state.refresh_error {
                                return (400, json!({"error": error}).to_string());
                            }
                            if state.rotate
                                && req.form.get("refresh_token") != Some(&state.valid_refresh)
                            {
                                return (
                                    400,
                                    json!({"error": "refresh_token_reused"}).to_string(),
                                );
                            }
                            if state.refresh_delay_ms > 0 {
                                std::thread::sleep(Duration::from_millis(state.refresh_delay_ms));
                            }
                        }
                        state.issued += 1;
                        if state.rotate {
                            state.valid_refresh = format!("refresh-{}", state.issued);
                        }
                        let issued = state.issued;
                        (
                            200,
                            json!({
                                "access_token": format!("access-{issued}"),
                                "refresh_token": format!("refresh-{issued}"),
                                "id_token": fake_jwt(json!({
                                    "iss": base, "aud": "oaiapp_test", "sub": "user-1",
                                    "email": "dev@example.com", "nonce": state.nonce,
                                    "exp": now_s() + 3600.0
                                })),
                                "token_type": "Bearer",
                                "expires_in": 3600,
                                "scope": state.scope,
                            })
                            .to_string(),
                        )
                    }
                    _ => (404, json!({"error": "not found"}).to_string()),
                }
            })
        };
        (url, state)
    }

    const FULL_SCOPE: &str =
        "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";

    /// Plays the user's browser: records the authorize URL, then lands on the redirect URI.
    fn browser(
        state: Arc<Mutex<FakeAuthState>>,
        client_id: Option<&str>,
        forged_state: bool,
        seen: Arc<Mutex<HashMap<String, String>>>,
    ) -> Box<dyn FnMut(&str) + Send> {
        let client_id = client_id.map(str::to_string);
        Box::new(move |url: &str| {
            let query = parse_query(url.split_once('?').map(|(_, q)| q).unwrap_or(""));
            *seen.lock().unwrap() = query.clone();
            state.lock().unwrap().nonce = query.get("nonce").cloned();
            let mut params = vec![
                ("code".to_string(), "code-1".to_string()),
                (
                    "state".to_string(),
                    if forged_state {
                        "forged".to_string()
                    } else {
                        query["state"].clone()
                    },
                ),
                (
                    "scope".to_string(),
                    "chatgpt.tokens.use.direct email offline_access openid profile resource.invoke"
                        .to_string(),
                ),
            ];
            if let Some(client_id) = &client_id {
                params.push(("client_id".to_string(), client_id.clone()));
            }
            let redirect = format!("{}?{}", query["redirect_uri"], urlencode(&params));
            let authority = redirect
                .strip_prefix("http://")
                .and_then(|rest| rest.split('/').next())
                .unwrap_or("")
                .to_string();
            let path = redirect[redirect.find("/auth/callback").unwrap()..].to_string();
            if let Ok(mut stream) = std::net::TcpStream::connect(&authority) {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = write!(
                    stream,
                    "GET {path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n"
                );
                let mut response = String::new();
                let _ = stream.read_to_string(&mut response);
            }
        })
    }

    fn login_opts(base: &str, open_browser: Box<dyn FnMut(&str) + Send>) -> LoginOptions {
        LoginOptions {
            port: 0,
            open_browser: Some(open_browser),
            notify: Box::new(|_| {}),
            timeout_s: 10.0,
            base: Some(base.to_string()),
            ..LoginOptions::default()
        }
    }

    /// Write an auth.json for an already signed-in account (fakes.signed_in_store).
    fn signed_in_store(dir: &Path, expires_in: f64) -> Store {
        let record = json!({
            "subject": "user-1", "email": "dev@example.com", "client_id": "oaiapp_test",
            "access_token": "access-0", "refresh_token": "refresh-0",
            "expires_at": now_s() + expires_in, "plan_usage": true,
            "scopes": ["chatgpt.tokens.use.direct"]
        });
        std::fs::write(
            dir.join("auth.json"),
            json!({"active": "user-1", "accounts": {"user-1": record}}).to_string(),
        )
        .unwrap();
        Store::new(Some(dir.to_path_buf()))
    }

    #[tokio::test]
    async fn first_sign_in_registers_and_stores_credentials_privately() {
        let (base, state) = fake_auth(FULL_SCOPE);
        let dir = temp_dir("login");
        let store = Store::new(Some(dir.clone()));
        let seen = Arc::new(Mutex::new(HashMap::new()));
        let (acct, first) = login(
            &store,
            login_opts(
                &base,
                browser(state.clone(), Some("oaiapp_test"), false, seen.clone()),
            ),
        )
        .await
        .unwrap();
        assert!(first);
        assert_eq!(acct["client_id"], "oaiapp_test");
        assert_eq!(acct["email"], "dev@example.com");
        assert_eq!(acct["plan_usage"], true);
        assert!(store.has_login());
        let seen = seen.lock().unwrap();
        assert_eq!(seen["client_id"], "dynamic_agent_client");
        assert_eq!(seen["agent_name_hint"], "Freehand");
        assert!(seen["ext_agent_host_id"].starts_with("urn:uuid:"));
        assert_eq!(seen["ext_agent_host_id"], store.host_id().unwrap());
        assert_eq!(
            seen["scope"].split_whitespace().collect::<Vec<_>>(),
            [
                "openid",
                "profile",
                "email",
                "offline_access",
                "resource.invoke",
                "chatgpt.tokens.use.direct"
            ]
        );
        assert_eq!(seen["resource"], "https://api.openai.com/v1");
        assert_eq!(seen["code_challenge_method"], "S256");
        assert!(seen["redirect_uri"].starts_with("http://127.0.0.1:"));
        assert!(seen["redirect_uri"].ends_with("/auth/callback"));
        let form = state.lock().unwrap().forms[0].clone();
        assert_eq!(form["grant_type"], "authorization_code");
        assert_eq!(form["client_id"], "oaiapp_test");
        assert_eq!(form["redirect_uri"], seen["redirect_uri"]);
        assert_eq!(form["resource"], "https://api.openai.com/v1");
        use sha2::Digest as _;
        assert_eq!(
            b64url(&sha2::Sha256::digest(form["code_verifier"].as_bytes())),
            seen["code_challenge"]
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&store.path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(&store.path).unwrap()).unwrap();
        assert_eq!(saved["active"], "user-1");
        assert_eq!(saved["accounts"]["user-1"]["refresh_token"], "refresh-1");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn wrong_state_is_ignored_and_the_real_callback_still_completes() {
        let (base, state) = fake_auth(FULL_SCOPE);
        let dir = temp_dir("state");
        let store = Store::new(Some(dir.clone()));
        let seen = Arc::new(Mutex::new(HashMap::new()));
        let mut forged = browser(state.clone(), Some("oaiapp_test"), true, seen.clone());
        let mut real = browser(state.clone(), Some("oaiapp_test"), false, seen);
        let open: Box<dyn FnMut(&str) + Send> = Box::new(move |url| {
            forged(url); // rejected with 400, sign-in keeps waiting
            real(url);
        });
        let (acct, _) = login(&store, login_opts(&base, open)).await.unwrap();
        assert_eq!(acct["client_id"], "oaiapp_test");
        assert_eq!(state.lock().unwrap().forms.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn registration_without_issued_client_id_is_incomplete() {
        let (base, state) = fake_auth(FULL_SCOPE);
        let dir = temp_dir("incomplete");
        let store = Store::new(Some(dir.clone()));
        let seen = Arc::new(Mutex::new(HashMap::new()));
        let err = login(
            &store,
            login_opts(&base, browser(state.clone(), None, false, seen)),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("registration incomplete"), "{err}");
        assert!(state.lock().unwrap().forms.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn later_sign_in_reuses_the_issued_client_id() {
        let (base, state) = fake_auth(FULL_SCOPE);
        let dir = temp_dir("reauth");
        let store = Store::new(Some(dir.clone()));
        let seen = Arc::new(Mutex::new(HashMap::new()));
        login(
            &store,
            login_opts(
                &base,
                browser(state.clone(), Some("oaiapp_test"), false, seen.clone()),
            ),
        )
        .await
        .unwrap();
        assert!(logout_at(&store, &base, 0.0).await.unwrap());
        let (acct, first) = login(
            &store,
            login_opts(&base, browser(state.clone(), None, false, seen.clone())),
        )
        .await
        .unwrap();
        assert!(!first);
        assert_eq!(acct["client_id"], "oaiapp_test");
        let seen = seen.lock().unwrap();
        assert_eq!(seen["client_id"], "oaiapp_test");
        assert!(!seen.contains_key("agent_name_hint"));
        assert_eq!(seen["login_hint"], "dev@example.com");
        assert_eq!(seen["ext_agent_host_id"], store.host_id().unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn nonce_mismatch_and_missing_plan_scope() {
        // The ID token answers a different sign-in.
        let (base, state) = fake_auth(FULL_SCOPE);
        let dir = temp_dir("nonce");
        let store = Store::new(Some(dir.clone()));
        let seen = Arc::new(Mutex::new(HashMap::new()));
        let mut open = browser(state.clone(), Some("oaiapp_test"), false, seen);
        let tampering: Box<dyn FnMut(&str) + Send> = Box::new(move |url| {
            open(url);
            state.lock().unwrap().nonce = Some("another-sign-in".to_string());
        });
        let err = login(&store, login_opts(&base, tampering))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("nonce"), "{err}");
        assert!(store.active().is_none());
        std::fs::remove_dir_all(&dir).unwrap();

        let (base, state) = fake_auth("openid profile email offline_access");
        let dir = temp_dir("noscope");
        let store = Store::new(Some(dir.clone()));
        let seen = Arc::new(Mutex::new(HashMap::new()));
        let (acct, _) = login(
            &store,
            login_opts(&base, browser(state, Some("oaiapp_test"), false, seen)),
        )
        .await
        .unwrap();
        assert_eq!(acct["plan_usage"], false);
        assert!(!store.has_login());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn refresh_rotates_tokens_without_sending_scope() {
        let (base, state) = fake_auth(FULL_SCOPE);
        let dir = temp_dir("refresh");
        let store = signed_in_store(&dir, 10.0); // inside the refresh margin
        assert_eq!(
            store.access_token_at(false, &base, 5.0).await.unwrap(),
            "access-1"
        );
        let form = state.lock().unwrap().forms[0].clone();
        assert_eq!(
            form,
            HashMap::from([
                ("grant_type".to_string(), "refresh_token".to_string()),
                ("client_id".to_string(), "oaiapp_test".to_string()),
                ("refresh_token".to_string(), "refresh-0".to_string()),
                (
                    "resource".to_string(),
                    "https://api.openai.com/v1".to_string()
                ),
            ])
        );
        assert_eq!(store.active().unwrap()["refresh_token"], "refresh-1");
        // Still valid: no second refresh.
        assert_eq!(
            store.access_token_at(false, &base, 5.0).await.unwrap(),
            "access-1"
        );
        assert_eq!(state.lock().unwrap().forms.len(), 1);
        // Forced refresh rotates again.
        assert_eq!(
            store.access_token_at(true, &base, 5.0).await.unwrap(),
            "access-2"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn concurrent_refreshes_are_serialized() {
        let (base, state) = fake_auth(FULL_SCOPE);
        state.lock().unwrap().rotate = true;
        state.lock().unwrap().refresh_delay_ms = 200;
        let dir = temp_dir("race");
        let store = Arc::new(signed_in_store(&dir, 10.0));
        let first = {
            let store = store.clone();
            let base = base.clone();
            tokio::spawn(async move { store.access_token_at(false, &base, 5.0).await })
        };
        let second = {
            let store = store.clone();
            tokio::spawn(async move { store.access_token_at(false, &base, 5.0).await })
        };
        // The loser of the race sees the winner's fresh token instead of reusing the
        // rotated refresh token (which the fake would answer refresh_token_reused).
        assert_eq!(first.await.unwrap().unwrap(), "access-1");
        assert_eq!(second.await.unwrap().unwrap(), "access-1");
        assert_eq!(state.lock().unwrap().forms.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn terminal_refresh_error_clears_tokens_but_keeps_the_registration() {
        let (base, state) = fake_auth(FULL_SCOPE);
        state.lock().unwrap().refresh_error = Some("refresh_token_reused".to_string());
        let dir = temp_dir("terminal");
        let store = signed_in_store(&dir, 10.0);
        let err = store.access_token_at(false, &base, 5.0).await.unwrap_err();
        assert!(err.is_need_login(), "{err}");
        assert!(err.to_string().contains("refresh_token_reused"), "{err}");
        let acct = store.active().unwrap();
        assert!(acct.get("refresh_token").is_none());
        assert!(acct.get("access_token").is_none());
        assert_eq!(acct["client_id"], "oaiapp_test");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn refresh_failures_are_retryable_and_named() {
        let (base, state) = fake_auth(FULL_SCOPE);
        state.lock().unwrap().refresh_error = Some("server_busy".to_string());
        let dir = temp_dir("busy");
        let store = signed_in_store(&dir, 10.0);
        let err = store.access_token_at(false, &base, 5.0).await.unwrap_err();
        assert!(!err.is_need_login());
        assert_eq!(
            err.to_string(),
            "token refresh failed (HTTP 400, server_busy)"
        );
        // Tokens survive a retryable failure.
        assert_eq!(store.active().unwrap()["refresh_token"], "refresh-0");
        let err = store
            .access_token_at(false, "http://127.0.0.1:1", 1.0)
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), "token refresh failed (URLError)");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn logout_revokes_the_refresh_token() {
        let (base, state) = fake_auth(FULL_SCOPE);
        let dir = temp_dir("logout");
        let store = signed_in_store(&dir, 3600.0);
        let host = store.host_id().unwrap();
        assert!(logout_at(&store, &base, 0.0).await.unwrap());
        assert_eq!(
            state.lock().unwrap().revoked,
            vec![HashMap::from([
                ("token".to_string(), "refresh-0".to_string()),
                ("token_type_hint".to_string(), "refresh_token".to_string()),
                ("client_id".to_string(), "oaiapp_test".to_string()),
            ])]
        );
        let acct = store.active().unwrap();
        assert!(acct.get("refresh_token").is_none());
        assert_eq!(acct["client_id"], "oaiapp_test");
        assert_eq!(store.host_id().unwrap(), host);
        // Already signed out: nothing to revoke, still confirmed.
        assert!(logout_at(&store, &base, 0.0).await.unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn logout_retries_server_errors_then_clears_anyway() {
        let (base, state) = fake_auth(FULL_SCOPE);
        state.lock().unwrap().revoke_failures = 2;
        let dir = temp_dir("logout-retry");
        let store = signed_in_store(&dir, 3600.0);
        assert!(logout_at(&store, &base, 0.0).await.unwrap());
        assert_eq!(state.lock().unwrap().revoked.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();

        let (base, state) = fake_auth(FULL_SCOPE);
        state.lock().unwrap().revoke_failures = 99;
        let dir = temp_dir("logout-fail");
        let store = signed_in_store(&dir, 3600.0);
        assert!(!logout_at(&store, &base, 0.0).await.unwrap());
        assert!(store.active().unwrap().get("refresh_token").is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn list_models_shows_only_listed_plan_models_and_reads_api_key_lists() {
        let (base, _state) = fake_auth(FULL_SCOPE);
        let models = list_models("t", &format!("{base}/v1"), 5.0).await.unwrap();
        assert_eq!(
            models,
            vec![Map::from_iter([
                ("slug".to_string(), json!("gpt-6.1-sol")),
                ("name".to_string(), json!("GPT-6.1 Sol")),
            ])]
        );
        let base = fake_server(|_| {
            (
                200,
                json!({"data": [{"id": "gpt-x"}, {"object": "model"}]}).to_string(),
            )
        });
        let models = list_models("sk-test", &base, 5.0).await.unwrap();
        assert_eq!(
            models,
            vec![Map::from_iter([
                ("slug".to_string(), json!("gpt-x")),
                ("name".to_string(), json!("gpt-x")),
            ])]
        );
    }

    #[tokio::test]
    async fn api_redirect_status_is_an_error_not_a_reply() {
        // A 3xx is an HTTP error for both helpers (redirects are not followed, and the
        // status threshold is 300, not 400).
        let base = fake_server(|_| (307, json!({"data": []}).to_string()));
        assert_eq!(
            get_json(&format!("{base}/models"), Some("t"), 5.0).await,
            Err(HttpFail::Status(307, json!({"data": []}).to_string()))
        );
        assert_eq!(
            post_form(&format!("{base}/token"), &[], 5.0).await,
            Err(HttpFail::Status(307, json!({"data": []}).to_string()))
        );
    }

    #[test]
    fn check_id_token_rejects_each_bad_claim() {
        let base = "https://auth.example";
        let good = json!({"iss": base, "aud": "oaiapp_test", "sub": "user-1",
                          "nonce": "n-1", "exp": now_s() + 3600.0});
        assert!(check_id_token_at(&fake_jwt(good.clone()), "oaiapp_test", "n-1", base).is_ok());
        for (patch, words) in [
            (json!({"iss": "https://elsewhere.example"}), "issuer"),
            (json!({"aud": "another-app"}), "audience"),
            (json!({"exp": now_s() - 3600.0}), "expired"),
            (json!({"nonce": "another"}), "nonce"),
            (json!({"sub": null}), "subject"),
        ] {
            let mut claims = good.clone();
            claims
                .as_object_mut()
                .unwrap()
                .extend(patch.as_object().unwrap().clone());
            let err = check_id_token_at(&fake_jwt(claims), "oaiapp_test", "n-1", base).unwrap_err();
            assert!(err.to_string().contains(words), "{words}: {err}");
        }
        // An audience list containing the client ID is fine.
        let mut claims = good;
        claims["aud"] = json!(["other", "oaiapp_test"]);
        assert!(check_id_token_at(&fake_jwt(claims), "oaiapp_test", "n-1", base).is_ok());
    }

    // ---- Google ------------------------------------------------------------------------------------------ //

    #[test]
    fn google_credentials_file_and_problem() {
        let dir = temp_dir("google-home");
        // Named file wins, ~ expands.
        assert_eq!(
            google_credentials_file_from(Some("~/adc.json"), None, None, &dir, false),
            Some(dir.join("adc.json"))
        );
        // The gcloud default location, only when the file is there.
        assert_eq!(
            google_credentials_file_from(None, None, None, &dir, false),
            None
        );
        let gcloud = dir.join(".config").join("gcloud");
        std::fs::create_dir_all(&gcloud).unwrap();
        std::fs::write(gcloud.join("application_default_credentials.json"), "{}").unwrap();
        assert_eq!(
            google_credentials_file_from(None, None, None, &dir, false),
            Some(gcloud.join("application_default_credentials.json"))
        );
        // CLOUDSDK_CONFIG and the Windows layout.
        assert_eq!(
            google_credentials_file_from(None, None, Some("/elsewhere"), &dir, false),
            None
        );
        let roaming = dir.join("AppData").join("Roaming").join("gcloud");
        std::fs::create_dir_all(&roaming).unwrap();
        std::fs::write(roaming.join("application_default_credentials.json"), "{}").unwrap();
        assert_eq!(
            google_credentials_file_from(None, None, None, &dir, true),
            Some(roaming.join("application_default_credentials.json"))
        );
        // Problems: named-but-missing names the path; nothing at all is the login hint.
        let missing = dir.join("nope.json");
        assert_eq!(
            google_problem_from(Some("nope.json"), Some(missing.clone())),
            Some(format!(
                "GOOGLE_APPLICATION_CREDENTIALS names {}, which does not exist.",
                missing.display()
            ))
        );
        assert_eq!(google_problem_from(None, None), Some(GOOGLE_LOGIN.into()));
        assert_eq!(
            google_problem_from(
                None,
                Some(gcloud.join("application_default_credentials.json"))
            ),
            None
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn google_fake(
        fail: Arc<Mutex<Option<String>>>,
        forms: Arc<Mutex<Vec<HashMap<String, String>>>>,
    ) -> String {
        fake_server(move |req| {
            forms.lock().unwrap().push(req.form.clone());
            if let Some(error) = fail.lock().unwrap().clone() {
                return (400, json!({"error": error}).to_string());
            }
            (
                200,
                json!({"access_token": "google-access-1", "expires_in": 3600,
                       "token_type": "Bearer"})
                .to_string(),
            )
        })
    }

    #[tokio::test]
    async fn google_authorized_user_refreshes_and_caches() {
        let fail = Arc::new(Mutex::new(None));
        let forms = Arc::new(Mutex::new(Vec::new()));
        let base = google_fake(fail.clone(), forms.clone());
        let dir = temp_dir("google-user");
        let path = dir.join("application_default_credentials.json");
        std::fs::write(
            &path,
            json!({
                "type": "authorized_user", "client_id": "fake-client",
                "client_secret": "fake-secret", "refresh_token": "fake-refresh",
                "token_uri": format!("{base}/token")
            })
            .to_string(),
        )
        .unwrap();
        let mut creds = GoogleCreds::default();
        assert_eq!(
            creds
                .token(false, Some(path.clone()), "127.0.0.1:1")
                .await
                .unwrap(),
            "google-access-1"
        );
        let form = forms.lock().unwrap()[0].clone();
        assert_eq!(form["grant_type"], "refresh_token");
        assert_eq!(form["client_id"], "fake-client");
        assert_eq!(form["refresh_token"], "fake-refresh");
        assert_eq!(
            form["scope"],
            "https://www.googleapis.com/auth/cloud-platform"
        );
        // Cached: no second request until forced.
        creds
            .token(false, Some(path.clone()), "127.0.0.1:1")
            .await
            .unwrap();
        assert_eq!(forms.lock().unwrap().len(), 1);
        creds
            .token(true, Some(path.clone()), "127.0.0.1:1")
            .await
            .unwrap();
        assert_eq!(forms.lock().unwrap().len(), 2);
        // A terminal refresh error is NeedLogin and clears the cache.
        *fail.lock().unwrap() = Some("invalid_grant".to_string());
        let err = creds
            .token(true, Some(path.clone()), "127.0.0.1:1")
            .await
            .unwrap_err();
        assert!(err.is_need_login(), "{err}");
        assert!(err.to_string().contains("invalid_grant"), "{err}");
        assert!(err.to_string().contains("gcloud auth"), "{err}");
        assert!(creds.cache.is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn google_service_account_signs_a_jwt_bearer_assertion() {
        let fail = Arc::new(Mutex::new(None));
        let forms = Arc::new(Mutex::new(Vec::new()));
        let base = google_fake(fail, forms.clone());
        let dir = temp_dir("google-sa");
        let path = dir.join("sa.json");
        std::fs::write(
            &path,
            json!({
                "type": "service_account",
                "client_email": "fake@project.iam.gserviceaccount.com",
                "private_key_id": "fake-key-id",
                "private_key": TEST_SA_KEY,
                "token_uri": format!("{base}/token")
            })
            .to_string(),
        )
        .unwrap();
        let mut creds = GoogleCreds::default();
        assert_eq!(
            creds.token(false, Some(path), "127.0.0.1:1").await.unwrap(),
            "google-access-1"
        );
        let form = forms.lock().unwrap()[0].clone();
        assert_eq!(
            form["grant_type"],
            "urn:ietf:params:oauth:grant-type:jwt-bearer"
        );
        let assertion = &form["assertion"];
        let claims = jwt_claims(assertion).unwrap();
        assert_eq!(claims["iss"], "fake@project.iam.gserviceaccount.com");
        assert_eq!(claims["sub"], "fake@project.iam.gserviceaccount.com");
        assert_eq!(claims["aud"], format!("{base}/token"));
        assert_eq!(
            claims["scope"],
            "https://www.googleapis.com/auth/cloud-platform"
        );
        assert_eq!(
            claims["exp"].as_i64().unwrap() - claims["iat"].as_i64().unwrap(),
            3600
        );
        // RS256 signature over the signing input, 256 bytes for a 2048-bit key.
        let signature = assertion.rsplit('.').next().unwrap();
        assert_eq!(b64url_decode(signature).unwrap().len(), 256);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn google_metadata_server_and_no_sign_in() {
        let base = fake_server(|req| {
            assert_eq!(
                req.path,
                "/computeMetadata/v1/instance/service-accounts/default/token"
            );
            assert!(req
                .headers
                .iter()
                .any(|(k, v)| k == "metadata-flavor" && v == "Google"));
            (
                200,
                json!({"access_token": "metadata-access", "expires_in": 1800}).to_string(),
            )
        });
        let host = base.strip_prefix("http://").unwrap();
        let mut creds = GoogleCreds::default();
        assert_eq!(
            creds.token(false, None, host).await.unwrap(),
            "metadata-access"
        );
        // No file and no metadata server: NeedLogin, not a transport error.
        let mut creds = GoogleCreds::default();
        let err = creds.token(false, None, "127.0.0.1:1").await.unwrap_err();
        assert!(err.is_need_login());
        assert_eq!(err.to_string(), GOOGLE_LOGIN);
        // A named-but-missing file is the same.
        let err = creds
            .token(false, Some(PathBuf::from("/nonexistent/adc.json")), host)
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), GOOGLE_LOGIN);
        // Unsupported credential types say so instead of guessing.
        let dir = temp_dir("google-ext");
        let path = dir.join("ext.json");
        std::fs::write(&path, json!({"type": "external_account"}).to_string()).unwrap();
        let err = creds.token(false, Some(path), host).await.unwrap_err();
        assert!(!err.is_need_login());
        assert!(err.to_string().contains("external_account"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A throwaway RSA key generated for this test only; it signs nothing real.
    const TEST_SA_KEY: &str = r#"-----BEGIN PRIVATE KEY-----
MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQCk8ms4opx7DSAc
4X/qsx8YcEDq9LB/5eiX7hYpkNlNOhbFrx0A1t2DGxfTgzQMgqOBcC3mYfzXlzJM
vVeFrCBRdLXnH3KJfCw84pyZBNEsK3GQzVSr84Tkj2NjfqeeclF40JDAUvNm4SVR
rzG4geMO3qDoO2tbICC0t0czKmseUCNU3hMAg4zE1M+8zpO/5FdB+mYiMubkDTKA
xwmiBmH3vL9CVA9VDYjgl5rJq9RJ3yHyuuB3SDIZnk2p1wFRxuZ9TtyzjXE2n99Q
kLn8C51Rko0FlU3BgOUl2kf4jM2s0FHFRyoAk8WAEutitxjUjg+hy+Pr7yz5lCTT
+8gKme9FAgMBAAECggEAA8pWUGzcL6+zhzZfXCNVmZgqxbttuuKrn6Im/DmJ5M5q
64wEnJpTaMncmE2xioAOBdFwHJUv3DxrOXw4YKf97iFCdNcyKJqj4ZpLgvCrZdpx
t6QgR/tGmIH7BLRKYce6u43/ZYwCb+DInMHr4JOLhjHzfKKw6t0oIz768eANqhqf
1LtlyeVr2mF9ss6YsuXSh9KEWCxuTyRzinYKgxzDYXPjSauOKV5h1Zo3q0MfhQMS
+6r36EozfSEYvFay8l4yftcbc2gfluhqu2eBp/j4Uw1zYQb5GL3C04c8qSXwGJ7p
wTc9d0rm2UIHmam5bk7rxx3e39Y/PD11yGFvo2Wn2QKBgQDlfcbDigRLbtRIGs7/
054wfyM9ik4Y6u7xIobgBn5QHx19bjubM/u6LvmyNhe92Mvb4c5zk8KoDMBK92fb
De9qtxBCMcA/tsFvDqgWGcgooWUGYwwDf+MprLxOqEgaGTK7ZjBhbG5VUU+kxZCD
c6Ek9CnoLJmpP7+esIYmdQRytwKBgQC4AATdAwpY0+dbub8RHoBiURx8HAL67BHm
cK4mAwGyRuXYgwndBh6FmiZcmIsdjuRbssJXQa0DiNunVxPRbiTZxUrLCS7vtZVn
yduKeXH7UFfzAVQ7r58qbN4G2NX/or4pN9KsRTW7oS8906lJjxoeWQoES+R2C047
CA3vovaB4wKBgQDkvtXcGjnlpnbZ2D70KM7IsDFEKhNmKuY4XJ3rtw04d4tBdxra
vJnxHtmslNZdWTb52L2b3nBsaSlSkABpDB7UU9xU3pot59AvDoDkZpZoSVcVYqya
4GJhK9gW3w3fVbaHrHgU46umRwIHzxUYsayx1N3gmnQfi3dIidNtib4BSQKBgQCG
x8zIMB/2LVK9x/QDkDouyod5CfPM5fu+ty95vJ4TfweCb4pcEs1sxBvxm/PbdP4l
hW4CCKO5gRiVHZ3wvSPVOUWuME3nXTXRzvU4G/m4Q4QJByIyjlSi+RgyH8ex9/4f
pzp04kWX6Vv3iAHrVh2luUczGnyBU4q8hwveS5sSTQKBgAjn8/jivCJfnWZwE0DR
xA5658+UNXSRKAOqNVROovlGlZHJpBiAONlPq0ZAHZAz/p4I0IA65ekXew+6eSM5
Dc1/264qowWdMKNshR5yXCxlbYjE1uLjqG8P46tGk8O8qu48Clbjjy+wV+zqxzzN
aut3xDHrI95d3VivP85e4mgv
-----END PRIVATE KEY-----
"#;
}
