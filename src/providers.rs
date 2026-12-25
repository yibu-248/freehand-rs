//! Model providers: how the transcript is sent to an API and how the reply is added back to it.
//!
//! Parity port of `src/freehand/runtime/providers.py` (microsoft/FreeHand main a5e3ebe), Phase 1 slices 1-3:
//! SSE parsing, stream aggregation, reply checking, retry-after, image sniffing, the Responses / Chat /
//! Anthropic request-body builders (reasoning/effort/cache rules included), the Copilot config guard and
//! request body, the transcript format converters, `get` / `key_env` / `api_key`, and the network send layer
//! (`post`, the stall watch, `Responses::send` / `send_ws`, `Chat::send`, `Anthropic::send` over direct HTTPS
//! instead of the SDK). Transcript items stay `serde_json::Value` (preserve_order, so key order matches the
//! Python dicts), mirroring the Python dicts, so what the model edits in transcript.json is what is sent.
//!
//! Cancellation: Python tracked live sockets (`_SocketTracker`) so `Agent.cancel()` could shutdown() one
//! blocked in connect/handshake/recv, and `_check_cancel` raised `Cancelled` wherever the cut surfaced. Here
//! the agent owns a `tokio_util::sync::CancellationToken`; `cancel()` cancels it, every send future races it
//! (dropping the reqwest/tungstenite future cuts the socket the same way), and the outcome is
//! `ProviderError::Cancelled`. `SendCtx` carries the rest of the agent integration points as closures
//! (`_on_stream`, `_check_cancel`, `sending`, `fallback_http`, `account`, the steer registration).
//!
//! Redirects are not followed: no provider route is known to redirect, and
//! following one would resend the request body (and, same-host, the auth
//! headers) to wherever the 3xx points. A redirect surfaces as the HTTP
//! error it is instead.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};
use tokio_util::sync::CancellationToken;

use crate::agent::Agent;
use crate::auth::AuthError;
use crate::calltrace::mark_cache_points_in_place;
use crate::imagefiles;
use crate::wsclient::{self, WsError};

pub const COPILOT: &str = "copilot";
pub const RESPONSES: &str = "openai-responses";
pub const ANTHROPIC: &str = "anthropic";
pub const CHAT: &str = "openai-chat";

pub const IMAGE_REMOVED: &str =
    "[harness] an attached image was removed because the API rejected it as invalid image data]";

// ---- Python-value helpers --------------------------------------------------------------------------------------- //

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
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

fn get<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.as_object().and_then(|o| o.get(key))
}

fn get_str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    get(v, key).and_then(Value::as_str)
}

/// A call id as the pairing code sees it: a missing id is null.
fn id_key<'a>(v: Option<&'a Value>, null: &'a Value) -> &'a Value {
    v.unwrap_or(null)
}

/// `int(value)` with a fallback where Python would raise on a malformed stream field.
fn py_int(v: Option<&Value>, default: i64) -> i64 {
    match v {
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f as i64))
            .unwrap_or(default),
        Some(Value::Bool(b)) => i64::from(*b),
        Some(Value::String(s)) => s.trim().parse::<i64>().unwrap_or(default),
        _ => default,
    }
}

fn cfg_get<'a>(cfg: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    cfg.get(key)
}

/// `json.dumps` with Python's default separators and ensure_ascii, for error bodies that end up in messages.
fn py_json_dumps(v: &Value) -> String {
    let mut out = String::new();
    write_py_json(v, &mut out);
    out
}

fn write_py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_py_json_string(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, item)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json_string(k, out);
                out.push_str(": ");
                write_py_json(item, out);
            }
            out.push('}');
        }
    }
}

fn write_py_json_string(s: &str, out: &mut String) {
    out.reserve(s.len() + 2);
    out.push('"');
    // Plain ASCII runs (most of a request body) copy as slices, not char by char.
    let bytes = s.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if (0x20..0x7f).contains(&b) && b != b'"' && b != b'\\' {
            i += 1;
            continue;
        }
        out.push_str(&s[start..i]);
        let ch = s[i..].chars().next().unwrap();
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
            c if (c as u32) <= 0xffff => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => {
                let n = c as u32 - 0x10000;
                out.push_str(&format!(
                    "\\u{:04x}\\u{:04x}",
                    0xd800 + (n >> 10),
                    0xdc00 + (n & 0x3ff)
                ));
            }
        }
        i += ch.len_utf8();
        start = i;
    }
    out.push_str(&s[start..]);
    out.push('"');
}

fn truncate_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

// ---- errors ----------------------------------------------------------------------------------------------------- //

/// The stream reported a failure (`response.failed` or an `error` event) after the HTTP 200.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamFailure {
    pub code: Option<String>,
    pub body: String,
    pub retry_after: Option<f64>,
}

impl StreamFailure {
    pub fn new(code: Option<String>, body: String, retry_after: Option<f64>) -> Self {
        let retry_after = retry_after.or_else(|| {
            let data: Value = serde_json::from_str(&body).ok()?;
            let error = match get(&data, "error") {
                Some(e) if truthy(Some(e)) => e.clone(),
                _ => data.clone(),
            };
            let ms = get(&error, "retry_after_ms")?.as_f64()?;
            clamp_retry_after(ms / 1000.0)
        });
        Self {
            code,
            body,
            retry_after,
        }
    }
}

impl fmt::Display for StreamFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {}",
            self.code.as_deref().unwrap_or("error"),
            truncate_chars(&self.body, 2000)
        )
    }
}

/// An API answered with an error status. call_model turns it into a ModelError and decides on retries.
#[derive(Debug, Clone, PartialEq)]
pub struct HttpStatusError {
    pub status: u16,
    pub body: String,
    pub retry_after: Option<f64>,
}

impl fmt::Display for HttpStatusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HTTP {}", self.status)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ProviderError {
    StreamFailure(StreamFailure),
    /// The stream ended before its final event; the request did not succeed.
    StreamInterrupted(String),
    /// The connection stayed alive on keep-alives, but no part of the reply came within the idle
    /// limit. (Python: `StreamStalled(TimeoutError)`, so the retry layer treats it as a timeout.)
    StreamStalled(String),
    HttpStatus(HttpStatusError),
    /// The person stopped the turn (`agent.Cancelled`); never retried, never a fallback.
    Cancelled,
    /// A silent socket past the idle limit (`TimeoutError`): no bytes at all, keep-alives aside.
    Timeout(String),
    /// The connection itself failed (`OSError` / `URLError` / `ConnectionError`): refused, DNS,
    /// TLS, a reset before or between headers. `agent.response_started` says how far it got.
    Connection(String),
    /// A 200 body that is not JSON (`json.JSONDecodeError`).
    InvalidJson(String),
    /// Anything else Python raised as-is (a bad Vertex address, a bad session UUID, ...).
    Other(String),
}

impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StreamFailure(e) => write!(f, "{e}"),
            Self::StreamInterrupted(m)
            | Self::StreamStalled(m)
            | Self::Timeout(m)
            | Self::Connection(m)
            | Self::InvalidJson(m)
            | Self::Other(m) => write!(f, "{m}"),
            Self::HttpStatus(e) => write!(f, "{e}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for ProviderError {}

impl From<StreamFailure> for ProviderError {
    fn from(e: StreamFailure) -> Self {
        Self::StreamFailure(e)
    }
}

impl From<HttpStatusError> for ProviderError {
    fn from(e: HttpStatusError) -> Self {
        Self::HttpStatus(e)
    }
}

pub type Result<T> = std::result::Result<T, ProviderError>;

/// `agent._on_stream(kind, event)`.
pub type Listener<'a> = Option<&'a mut dyn FnMut(&str, &Value)>;

/// Reborrow a listener for one call, so the caller keeps it for the next event.
fn reborrow<'x, 'a>(listener: &'x mut Listener<'a>) -> Listener<'x> {
    match listener {
        Some(listener) => Some(&mut **listener),
        None => None,
    }
}

fn clamp_retry_after(seconds: f64) -> Option<f64> {
    if seconds.is_finite() {
        Some(seconds.max(0.0))
    } else {
        None
    }
}

/// `_retry_after(headers)`: seconds from a `Retry-After` header (delta-seconds or HTTP-date), clamped at 0.
pub fn retry_after(headers: &[(String, String)]) -> Option<f64> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    retry_after_at(headers, now)
}

pub fn retry_after_at(headers: &[(String, String)], now: f64) -> Option<f64> {
    let raw = headers
        .iter()
        .find(|(k, _)| k == "Retry-After")
        .or_else(|| headers.iter().find(|(k, _)| k == "retry-after"))
        .map(|(_, v)| v.as_str())?;
    let seconds = match raw.parse::<f64>() {
        Ok(s) => s,
        Err(_) => parse_http_date(raw)? as f64 - now,
    };
    clamp_retry_after(seconds)
}

/// `email.utils.parsedate_to_datetime(...).timestamp()` for the HTTP-date shapes (IMF-fixdate, RFC 850, asctime).
fn parse_http_date(raw: &str) -> Option<i64> {
    let months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let cleaned: String = raw
        .chars()
        .map(|c| if matches!(c, ',' | '-' | ':') { ' ' } else { c })
        .collect();
    let tokens: Vec<&str> = cleaned.split_whitespace().collect();
    let month = tokens.iter().position(|t| months.contains(t))?;
    let month_num = months.iter().position(|m| *m == tokens[month])? as i64 + 1;
    let nums: Vec<i64> = tokens
        .iter()
        .filter_map(|t| t.parse::<i64>().ok())
        .collect();
    // IMF/RFC850: day year hh mm ss; asctime: day hh mm ss year (the year is the last token).
    let (day, mut year, hh, mm, ss) = if tokens
        .last()
        .is_some_and(|t| t.parse::<i64>().is_ok_and(|y| y > 31))
    {
        (
            *nums.first()?,
            *nums.get(4)?,
            *nums.get(1)?,
            *nums.get(2)?,
            *nums.get(3)?,
        )
    } else {
        (
            *nums.first()?,
            *nums.get(1)?,
            *nums.get(2)?,
            *nums.get(3)?,
            *nums.get(4)?,
        )
    };
    if year < 100 {
        year += if year < 70 { 2000 } else { 1900 };
    }
    let days = days_from_civil(year, month_num, day);
    Some(days * 86400 + hh * 3600 + mm * 60 + ss)
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

// ---- SSE / stream assembly -------------------------------------------------------------------------------------- //

/// Incremental SSE decoder: feed lines as they arrive off the socket, get (event, data) pairs
/// out. `iter_sse` is this over a whole in-memory stream; the send layer feeds it line by line
/// so the listener sees events as they land and a stall/cancel can cut in between.
#[derive(Debug, Default)]
pub struct SseDecoder {
    event: Option<String>,
    data: Vec<String>,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed_line(&mut self, raw: &[u8]) -> Option<(Option<String>, String)> {
        let line = String::from_utf8_lossy(raw);
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            if !self.data.is_empty() {
                let data = std::mem::take(&mut self.data).join("\n");
                return Some((self.event.take(), data));
            }
            self.event = None;
            return None;
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => self.event = Some(value.to_string()),
            "data" => self.data.push(value.to_string()),
            _ => {}
        }
        None
    }

    /// End of stream: a pending event with data still counts (Python's generator yields it).
    pub fn finish(&mut self) -> Option<(Option<String>, String)> {
        if self.data.is_empty() {
            None
        } else {
            let data = std::mem::take(&mut self.data).join("\n");
            Some((self.event.take(), data))
        }
    }
}

/// (event, data) pairs from a server-sent-events byte stream.
pub fn iter_sse<'a, I: IntoIterator<Item = &'a [u8]>>(lines: I) -> Vec<(Option<String>, String)> {
    let mut decoder = SseDecoder::new();
    let mut out = Vec::new();
    for raw in lines {
        if let Some(pair) = decoder.feed_line(raw) {
            out.push(pair);
        }
    }
    if let Some(pair) = decoder.finish() {
        out.push(pair);
    }
    out
}

/// Assemble a streamed Responses API call into the response object a non-streamed call returns,
/// line by line. Output items come from `response.output_item.done`; the final
/// `response.completed` (or `response.incomplete`) supplies status and usage. Anything else is
/// a failure. `feed_line` returns Some once the call is decided (final event or failure);
/// `finish` is the end-of-stream verdict.
/// Output items of one response, keyed by (position, indexed) (upstream 738ecdf):
/// a replayed `response.output_item.done` replaces the item at its explicit
/// index instead of executing twice. A missing index gives arrival order, not
/// an identity that can replace an indexed item, so unindexed items are kept.
/// Insertion order breaks position ties, as Python's stable sort over the dict.
#[derive(Debug, Default)]
pub(crate) struct ResponseItems {
    items: Vec<((i64, bool), Value)>,
}

impl ResponseItems {
    pub(crate) fn add(&mut self, event: &Value) {
        let Some(item) = get(event, "item").filter(|i| i.is_object()) else {
            return;
        };
        let index = get(event, "output_index").filter(|v| !v.is_null());
        let position = match index {
            Some(_) => py_int(index, self.items.len() as i64),
            None => self.items.len() as i64,
        };
        let key = (position, index.is_some());
        if let Some(slot) = self.items.iter_mut().find(|(k, _)| *k == key) {
            slot.1 = item.clone();
        } else {
            self.items.push((key, item.clone()));
        }
    }

    /// The final response object: `response` from the completed/incomplete
    /// event, with `output` replaced by the collected items when there are any.
    pub(crate) fn finish(&mut self, event: &Value) -> Map<String, Value> {
        let mut final_ = match get(event, "response") {
            Some(Value::Object(o)) => o.clone(),
            _ => Map::new(),
        };
        if !self.items.is_empty() {
            let mut items = std::mem::take(&mut self.items);
            items.sort_by_key(|((position, _), _)| *position);
            final_.insert(
                "output".into(),
                Value::Array(items.into_iter().map(|(_, it)| it).collect()),
            );
        }
        final_
    }
}

#[derive(Debug, Default)]
pub struct ResponsesStream {
    decoder: SseDecoder,
    items: ResponseItems,
}

impl ResponsesStream {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed_line(&mut self, line: &[u8], listener: Listener<'_>) -> Option<Result<Value>> {
        let (event, data) = self.decoder.feed_line(line)?;
        self.event(event, data, listener)
    }

    pub fn finish(&mut self, listener: Listener<'_>) -> Result<Value> {
        if let Some((event, data)) = self.decoder.finish() {
            if let Some(result) = self.event(event, data, listener) {
                return result;
            }
        }
        Err(ProviderError::StreamInterrupted(
            "the stream ended before response.completed".into(),
        ))
    }

    fn event(
        &mut self,
        event: Option<String>,
        data: String,
        mut listener: Listener<'_>,
    ) -> Option<Result<Value>> {
        if data.trim() == "[DONE]" {
            return Some(Err(ProviderError::StreamInterrupted(
                "the stream ended before response.completed".into(),
            )));
        }
        let d = serde_json::from_str::<Value>(&data).ok()?;
        let kind = get_str(&d, "type")
            .map(str::to_string)
            .or(event)
            .unwrap_or_default();
        emit(&mut listener, &kind, d.clone());
        match kind.as_str() {
            "response.output_item.done" => {
                self.items.add(&d);
                None
            }
            "response.completed" | "response.incomplete" => {
                Some(Ok(Value::Object(self.items.finish(&d))))
            }
            "response.failed" => {
                let err = get(&d, "response")
                    .and_then(|r| get(r, "error"))
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let code = get_str(&err, "code").map(str::to_string);
                Some(Err(StreamFailure::new(
                    code,
                    py_json_dumps(&json!({"error": err})),
                    None,
                )
                .into()))
            }
            "error" => {
                let code = get_str(&d, "code")
                    .or_else(|| get(&d, "error").and_then(|e| get_str(e, "code")))
                    .map(str::to_string);
                Some(Err(StreamFailure::new(code, data, None).into()))
            }
            _ => None,
        }
    }
}

pub fn read_stream<'a, I: IntoIterator<Item = &'a [u8]>>(
    lines: I,
    mut listener: Listener<'_>,
) -> Result<Value> {
    let mut stream = ResponsesStream::new();
    for line in lines {
        if let Some(result) = stream.feed_line(line, reborrow(&mut listener)) {
            return result;
        }
    }
    stream.finish(listener)
}
/// A non-streamed reply that came with HTTP 200. Some services report failures in a 200 body, or a connection
/// cut short leaves a body that parses but is not a finished response: an "error" body is a StreamFailure,
/// anything *complete* does not accept a StreamInterrupted, so the call is retried rather than a partial
/// reply kept in the transcript.
pub fn check_json_reply(
    data: Value,
    complete: impl Fn(&Map<String, Value>) -> bool,
) -> Result<Value> {
    let Some(obj) = data.as_object() else {
        let name = match &data {
            Value::Null => "NoneType",
            Value::Bool(_) => "bool",
            Value::Number(n) if n.is_f64() => "float",
            Value::Number(_) => "int",
            Value::String(_) => "str",
            Value::Array(_) => "list",
            Value::Object(_) => "dict",
        };
        return Err(ProviderError::StreamInterrupted(format!(
            "the API returned {name} instead of a response object"
        )));
    };
    if truthy(obj.get("error")) {
        let err = match obj.get("error") {
            Some(Value::Object(_)) => obj["error"].clone(),
            other => json!({"message": py_str(other)}),
        };
        let code = get_str(&err, "code")
            .or_else(|| get_str(&err, "type"))
            .map(str::to_string);
        return Err(StreamFailure::new(code, py_json_dumps(&json!({"error": err})), None).into());
    }
    if !complete(obj) {
        return Err(ProviderError::StreamInterrupted(format!(
            "the API returned an unfinished response: {}",
            truncate_chars(&py_json_dumps(&data), 500)
        )));
    }
    Ok(data)
}

pub fn response_timeout(cfg: &Map<String, Value>) -> f64 {
    let value = cfg_get(cfg, "stream_idle_timeout_ms");
    let ms = match value {
        None => 300000.0,
        Some(v) => v.as_f64().unwrap_or(300000.0),
    };
    (ms / 1000.0).max(0.001)
}

// A model can be quiet for minutes while the service shows it is alive, so a connection with keep-alives gets
// several times the silent one's limit, enough for any reply, but not forever.
pub const KEEPALIVE_GRACE: f64 = 4.0;

/// Seconds a stream may carry keep-alives without any part of the reply.
pub fn stall_timeout(cfg: &Map<String, Value>) -> f64 {
    response_timeout(cfg) * KEEPALIVE_GRACE
}

pub use crate::imagefiles::image_mime;

/// (media type, base64 data) from a data: URL.
pub fn data_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (head, data) = rest.split_once(";base64,")?;
    Some((head, data))
}

/// Concatenated text/output_text parts (or the string itself).
pub fn text_parts(parts: Option<&Value>) -> String {
    match parts {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => a
            .iter()
            .filter(|p| matches!(get_str(p, "type"), Some("text" | "output_text")))
            .map(|p| get_str(p, "text").unwrap_or(""))
            .collect(),
        _ => String::new(),
    }
}

/// `_plain`: text/input_text/output_text parts joined (tool results sent as a string).
pub fn plain(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => a
            .iter()
            .filter(|p| {
                matches!(
                    get_str(p, "type"),
                    Some("text" | "input_text" | "output_text")
                )
            })
            .map(|p| py_str(get(p, "text")))
            .collect(),
        _ => String::new(),
    }
}

/// The Claude model name inside a gateway's (my-gateway-claude-opus-5-5 -> claude-opus-5-5).
pub fn claude_name(model: Option<&Value>) -> String {
    let name = py_str(model);
    match name.find("claude-") {
        Some(i) => name[i..].to_string(),
        None => name,
    }
}

/// The name a request carries for *model*. *accounts* maps a gateway prefix to one account behind it;
/// LiteLLM names that deployment <prefix without its dash>/<model>@<account>.
pub fn deployment(model: Option<&Value>, accounts: Option<&Value>) -> String {
    let name = py_str(model);
    if let Some(Value::Object(accounts)) = accounts {
        for (prefix, account) in accounts {
            if !prefix.is_empty()
                && truthy(Some(account))
                && name.starts_with(prefix.as_str())
                && name.len() > prefix.len()
            {
                return format!(
                    "{}/{}@{}",
                    prefix.trim_end_matches('-'),
                    &name[prefix.len()..],
                    py_str(Some(account))
                );
            }
        }
    }
    name
}

pub const SYSTEM_MESSAGES: &[&str] = &[
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-fable-5",
    "claude-mythos",
];

pub fn takes_system(model: &str) -> bool {
    let name = claude_name(Some(&Value::String(model.to_string()))).to_lowercase();
    if SYSTEM_MESSAGES.iter().any(|p| name.starts_with(p)) {
        return true;
    }
    // ^claude-(opus|sonnet|haiku|fable)-([6-9]|\d{2,})
    let Some(rest) = name.strip_prefix("claude-") else {
        return false;
    };
    for family in ["opus-", "sonnet-", "haiku-", "fable-"] {
        if let Some(version) = rest.strip_prefix(family) {
            let digits: String = version.chars().take_while(char::is_ascii_digit).collect();
            if digits.len() >= 2
                || digits
                    .chars()
                    .next()
                    .is_some_and(|c| ('6'..='9').contains(&c))
            {
                return true;
            }
        }
    }
    false
}

// ---- OpenAI Responses ------------------------------------------------------------------------------------------- //

/// OpenAI Responses API (also the ChatGPT sign-in route). The transcript is the `input` item list.
pub struct Responses;

impl Responses {
    pub const NAME: &'static str = RESPONSES;
    pub const API_BASE: &'static str = "https://api.openai.com/v1";
    pub const API_KEY_ENV: &'static str = "OPENAI_API_KEY";
    pub const IMAGE_PART: &'static str = "an input_image part";

    pub fn user(parts: Vec<Value>) -> Value {
        json!({"type": "message", "role": "user", "content": parts})
    }

    pub fn note(text: &str) -> Value {
        json!({"type": "message", "role": "developer",
               "content": [{"type": "input_text", "text": text}]})
    }

    pub fn add_note(agent: &mut Agent, text: &str) {
        agent.items.push(Self::note(text));
    }

    /// Each output goes after the run of calls and outputs its call belongs to.
    pub fn pair_calls(items: &mut Vec<Value>, text: &str) -> usize {
        // Borrowed scan first: a paired transcript (the normal resume)
        // is left untouched instead of deep-cloned item by item. The
        // scan is open_calls, the same predicate the rebuild uses.
        if Self::open_calls(items).is_empty() {
            return 0;
        }
        let have: HashSet<Value> = items
            .iter()
            .filter(|it| get_str(it, "type") == Some("function_call_output"))
            .filter_map(|it| get(it, "call_id").cloned())
            .collect();
        let mut out: Vec<Value> = Vec::with_capacity(items.len());
        let mut pending: Vec<Value> = Vec::new();
        let mut added = 0;
        for it in std::mem::take(items).into_iter().map(Some).chain([None]) {
            let kind = it.as_ref().and_then(|v| get_str(v, "type"));
            let in_run = matches!(kind, Some("function_call" | "function_call_output"));
            let is_call = kind == Some("function_call");
            if !pending.is_empty() && !in_run {
                added += pending.len();
                out.extend(pending.drain(..).map(
                    |c| json!({"type": "function_call_output", "call_id": c, "output": text}),
                ));
            }
            if let Some(it) = it {
                if is_call {
                    let call_id = get(&it, "call_id").cloned().unwrap_or(Value::Null);
                    if !have.contains(&call_id) {
                        pending.push(call_id);
                    }
                }
                out.push(it);
            }
        }
        *items = out;
        added
    }

    pub fn tool_result(call_id: &str, output: &str) -> Value {
        json!({"type": "function_call_output", "call_id": call_id, "output": output})
    }

    /// (items to append, tool calls, reply text) from a normalized response.
    pub fn digest(resp: &Value, keep_reasoning: bool) -> (Vec<Value>, Vec<Value>, String) {
        let output: &[Value] = match get(resp, "output") {
            Some(Value::Array(a)) => a,
            _ => &[],
        };
        let mut kept = Vec::new();
        let mut text = String::new();
        for it in output {
            match get_str(it, "type") {
                Some("reasoning") => {
                    if keep_reasoning && truthy(get(it, "encrypted_content")) {
                        kept.push(pick(
                            it,
                            &["type", "id", "summary", "encrypted_content", "content"],
                        ));
                    }
                }
                Some("message") if get_str(it, "role") == Some("user") => kept.push(it.clone()),
                Some("message") => {
                    let mut message = json!({
                        "type": "message",
                        "role": get(it, "role").cloned().unwrap_or_else(|| json!("assistant")),
                        "id": get(it, "id").cloned().unwrap_or(Value::Null),
                        "content": get(it, "content").cloned().unwrap_or_else(|| json!([])),
                    });
                    if let Some(phase) = get_str(it, "phase").filter(|s| !s.is_empty()) {
                        message["phase"] = json!(phase);
                    }
                    kept.push(message);
                    text.push_str(&text_parts(get(it, "content")));
                }
                Some("function_call") => {
                    kept.push(pick(it, &["type", "id", "call_id", "name", "arguments"]));
                }
                _ => kept.push(it.clone()),
            }
        }
        let calls = output
            .iter()
            .filter(|it| get_str(it, "type") == Some("function_call"))
            .map(|it| {
                json!({
                    "call_id": get(it, "call_id").cloned().unwrap_or(Value::Null),
                    "name": get(it, "name").cloned().unwrap_or(Value::Null),
                    "arguments": if truthy(get(it, "arguments")) {
                        get(it, "arguments").cloned().unwrap()
                    } else {
                        json!("{}")
                    },
                })
            })
            .collect();
        (kept, calls, text)
    }

    /// Only discard reasoning the server explicitly removed from its input.
    /// A new response can reuse an ID; never invalidate that output.
    pub fn removed_reasoning_ids<'a>(
        entries: &'a [Value],
        retained_output: &[Value],
    ) -> HashSet<&'a str> {
        let mut removed: HashSet<_> = entries
            .iter()
            .filter(|v| {
                get_str(v, "type") == Some("reasoning") && get_str(v, "action") == Some("removed")
            })
            .filter_map(|v| get_str(v, "id").filter(|id| !id.is_empty()))
            .collect();
        if !removed.is_empty() {
            for item in retained_output {
                if get_str(item, "type") == Some("reasoning") {
                    if let Some(id) = get_str(item, "id") {
                        removed.remove(id);
                    }
                }
            }
        }
        removed
    }

    pub fn prune_removed_reasoning(items: &mut Vec<Value>, removed: &HashSet<&str>) {
        if !removed.is_empty() {
            items.retain(|it| {
                get_str(it, "type") != Some("reasoning")
                    || !get_str(it, "id").is_some_and(|id| removed.contains(id))
            });
        }
    }

    pub fn open_calls(items: &[Value]) -> Vec<Value> {
        let null = Value::Null;
        let answered: HashSet<&Value> = items
            .iter()
            .filter(|i| get_str(i, "type") == Some("function_call_output"))
            .filter_map(|i| get(i, "call_id"))
            .collect();
        items
            .iter()
            .filter(|i| get_str(i, "type") == Some("function_call"))
            .map(|i| id_key(get(i, "call_id"), &null))
            .filter(|c| !answered.contains(c))
            .cloned()
            .collect()
    }

    pub fn strip_images(items: &mut [Value]) -> usize {
        let mut removed = 0;
        for it in items.iter_mut() {
            let Some(content) = get(it, "content").and_then(Value::as_array).cloned() else {
                continue;
            };
            let kept: Vec<Value> = content
                .into_iter()
                .map(|part| {
                    if get_str(&part, "type") == Some("input_image") {
                        removed += 1;
                        json!({"type": "input_text", "text": IMAGE_REMOVED})
                    } else {
                        part
                    }
                })
                .collect();
            if let Some(obj) = it.as_object_mut() {
                obj.insert("content".into(), Value::Array(kept));
            }
        }
        removed
    }

    pub fn strip_reasoning(items: &mut Vec<Value>) -> usize {
        let before = items.len();
        items.retain(|it| get_str(it, "type") != Some("reasoning"));
        before - items.len()
    }

    // Output items go back without their IDs: with store=false nothing refers to them, and an upstream that
    // pools connections rejects an ID minted on another connection.
    const UNSENT_ID: [&'static str; 3] = ["message", "reasoning", "function_call"];

    /// What of the transcript can go out. With store=false a reasoning item verifies only by its encrypted
    /// content, so one without it would fail every later request; it stays in the transcript.
    pub fn sendable(items: &[Value]) -> Vec<Value> {
        items
            .iter()
            .filter(|it| {
                !(get_str(it, "type") == Some("reasoning") && !truthy(get(it, "encrypted_content")))
            })
            .cloned()
            .collect()
    }

    pub fn body(agent: &Agent, plan: bool) -> Value {
        let cfg = &agent.cfg;
        let projected = agent.request_items();
        let items: Vec<Value> =
            Self::sendable(&imagefiles::outgoing(&projected, RESPONSES, &agent.h))
                .into_iter()
                .map(|it| {
                    if get_str(&it, "type").is_some_and(|t| Self::UNSENT_ID.contains(&t))
                        && it.as_object().is_some_and(|o| o.contains_key("id"))
                    {
                        let mut obj = it.as_object().unwrap().clone();
                        obj.remove("id");
                        Value::Object(obj)
                    } else {
                        it
                    }
                })
                .collect();
        let effort = if truthy(cfg_get(cfg, "reasoning_effort")) {
            cfg["reasoning_effort"].clone()
        } else {
            json!("medium")
        };
        let mut reasoning = Map::new();
        reasoning.insert("effort".into(), effort);
        if truthy(cfg_get(cfg, "reasoning_summary")) {
            reasoning.insert("summary".into(), cfg["reasoning_summary"].clone());
        }
        let mut body = Map::new();
        body.insert(
            "model".into(),
            json!(deployment(cfg_get(cfg, "model"), cfg_get(cfg, "accounts"))),
        );
        body.insert("instructions".into(), json!(agent.prompt));
        body.insert("input".into(), Value::Array(items));
        body.insert("tools".into(), Value::Array(agent.tools.clone()));
        body.insert(
            "parallel_tool_calls".into(),
            json!(match cfg_get(cfg, "parallel_tool_calls") {
                None => true,
                v => truthy(v),
            }),
        );
        body.insert("reasoning".into(), Value::Object(reasoning));
        body.insert("store".into(), json!(false));
        body.insert("include".into(), json!(["reasoning.encrypted_content"]));
        // A ChatGPT sign-in requires streaming.
        let stream = match cfg_get(cfg, "stream") {
            None => true,
            v => truthy(v),
        } || plan;
        body.insert("stream".into(), json!(stream));
        if let Some(tier) = cfg_get(cfg, "service_tier").filter(|v| !v.is_null()) {
            body.insert("service_tier".into(), tier.clone());
        }
        if cfg_get(cfg, "prompt_cache_key").is_none_or(|v| truthy(Some(v))) {
            body.insert(
                "prompt_cache_key".into(),
                agent.meta.get("session_id").cloned().unwrap_or(Value::Null),
            );
        }
        if truthy(cfg_get(cfg, "max_output_tokens")) && !plan {
            // Rejected with a ChatGPT sign-in.
            body.insert(
                "max_output_tokens".into(),
                json!(py_int(cfg_get(cfg, "max_output_tokens"), 0)),
            );
        }
        Value::Object(body)
    }

    /// Whether this call goes over the WebSocket mode. Only for an interface someone types into, and by
    /// default only where it exists: the GPT-6 family at OpenAI itself.
    /// `mid_turn_steering`: "auto", true or false. (The send itself is a later slice.)
    pub fn steerable(agent: &Agent) -> bool {
        let cfg = &agent.cfg;
        let setting = cfg_get(cfg, "mid_turn_steering");
        let off = matches!(setting, Some(Value::Bool(false)))
            || setting.and_then(Value::as_str) == Some("off");
        if off || !agent.steerable || agent.ws_off {
            return false;
        }
        if matches!(setting, Some(Value::Bool(true)))
            || setting.and_then(Value::as_str) == Some("on")
        {
            return true;
        }
        let host = hostname(&py_str(cfg_get(cfg, "api_base")));
        let model = py_str(cfg_get(cfg, "model"));
        let slug = model.rsplit('/').next().unwrap_or("").to_lowercase();
        host.as_deref() == Some("api.openai.com") && gpt6_slug(&slug)
    }
}

/// `gpt-(?:[6-9]|\d{2,})(?:[.\-]|$)` anchored at the start.
fn gpt6_slug(slug: &str) -> bool {
    let Some(rest) = slug.strip_prefix("gpt-") else {
        return false;
    };
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() {
        return false;
    }
    let after = &rest[digits.len()..];
    (digits.len() >= 2 || digits.as_bytes()[0] >= b'6')
        && (after.is_empty() || after.starts_with(['.', '-']))
}

/// `urllib.parse.urlparse(url).hostname`, lowercased, without port/userinfo.
fn hostname(url: &str) -> Option<String> {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = authority.rsplit('@').next().unwrap_or("");
    let host = if let Some(stripped) = hostport.strip_prefix('[') {
        stripped.split(']').next().unwrap_or("")
    } else {
        hostport.split(':').next().unwrap_or("")
    };
    if host.is_empty() {
        None
    } else {
        Some(host.to_lowercase())
    }
}

fn pick(it: &Value, keys: &[&str]) -> Value {
    let mut out = Map::new();
    if let Some(obj) = it.as_object() {
        for k in keys {
            if let Some(v) = obj.get(*k) {
                out.insert((*k).to_string(), v.clone());
            }
        }
    }
    Value::Object(out)
}

// ---- OpenAI-compatible Chat Completions ------------------------------------------------------------------------- //

const INTERLEAVED_HOSTS: &[&str] = &[
    "deepseek.com",
    "moonshot.ai",
    "moonshot.cn",
    "kimi.ai",
    "kimi.com",
    "bigmodel.cn",
    "z.ai",
    "minimax.io",
    "minimax.cn",
    "minimaxi.com",
    "aliyuncs.com",
    "qwencloud.com",
];
const MISTRAL_MODELS: &[&str] = &["mistral", "codestral", "devstral", "ministral", "pixtral"];

pub fn chat_target(api_base: Option<&Value>, model: Option<&Value>) -> (String, String, String) {
    let host = hostname(&py_str(api_base)).unwrap_or_default();
    let raw = py_str(model).to_lowercase();
    let slug = raw
        .rsplit('/')
        .next()
        .unwrap_or("")
        .split('@')
        .next()
        .unwrap_or("")
        .to_string();
    (host, raw, slug)
}

fn digit_at(s: &str, i: usize, range: std::ops::RangeInclusive<u8>) -> bool {
    s.as_bytes().get(i).is_some_and(|b| range.contains(b))
}

/// `_INTERLEAVED_RE` on an already-lowercased slug.
fn interleaved_slug(slug: &str) -> bool {
    if let Some(rest) = slug.strip_prefix("deepseek-") {
        if rest.starts_with("reasoner") || rest.starts_with("v3.2") || rest.starts_with("flash") {
            return true;
        }
        if (rest.starts_with('r') || rest.starts_with('v')) && digit_at(rest, 1, b'0'..=b'9') {
            // r\d, or v[4-9]
            return rest.starts_with('r') || digit_at(rest, 1, b'4'..=b'9');
        }
        return false;
    }
    if slug.starts_with("kimi-k") && digit_at(slug, 6, b'2'..=b'9') {
        return true;
    }
    if let Some(rest) = slug.strip_prefix("glm-") {
        return (rest.starts_with("4.") && digit_at(rest, 2, b'5'..=b'9'))
            || digit_at(rest, 0, b'5'..=b'9');
    }
    if slug.starts_with("minimax-m") && digit_at(slug, 9, b'2'..=b'9') {
        return true;
    }
    if slug.starts_with("qwen") && digit_at(slug, 4, b'3'..=b'9') {
        return true;
    }
    slug.starts_with("qwq")
}

/// `^(?:deepseek-(?:reasoner|r\d|v[4-9])|kimi-k[2-9]|glm-)` on a lowercased slug.
fn fill_empty_slug(slug: &str) -> bool {
    if let Some(rest) = slug.strip_prefix("deepseek-") {
        return rest.starts_with("reasoner")
            || (rest.starts_with('r') && digit_at(rest, 1, b'0'..=b'9'))
            || (rest.starts_with('v') && digit_at(rest, 1, b'4'..=b'9'));
    }
    (slug.starts_with("kimi-k") && digit_at(slug, 6, b'2'..=b'9')) || slug.starts_with("glm-")
}

fn setting_is(setting: Option<&Value>, words: &[&str]) -> bool {
    match setting {
        Some(Value::Bool(true)) => words.contains(&"true"),
        Some(Value::Bool(false)) => words.contains(&"false"),
        Some(Value::String(s)) => words.contains(&s.as_str()),
        _ => false,
    }
}

/// (send_reasoning, fill_empty_on_tool_calls). DeepSeek, Moonshot/Kimi, Z.ai/GLM, MiniMax and Qwen expect
/// earlier `reasoning_content` back during tool-call turns; OpenRouter verifies `reasoning_details`. Generic
/// compatible servers often reject unknown fields on assistant messages.
pub fn chat_sends_reasoning(
    setting: Option<&Value>,
    host: &str,
    slug: &str,
    items: &[Value],
) -> (bool, bool) {
    let interleaved = INTERLEAVED_HOSTS.iter().any(|h| host.ends_with(h))
        || interleaved_slug(slug)
        || items.iter().any(|i| truthy(get(i, "reasoning_details")));
    let fill_empty = [
        "deepseek.com",
        "moonshot.ai",
        "moonshot.cn",
        "kimi.ai",
        "kimi.com",
        "bigmodel.cn",
        "z.ai",
    ]
    .iter()
    .any(|h| host.ends_with(h))
        || fill_empty_slug(slug);
    if setting_is(setting, &["true", "on", "always"]) {
        return (true, fill_empty);
    }
    if setting_is(setting, &["false", "off", "never"]) {
        return (false, false);
    }
    (interleaved || host.contains("openrouter.ai"), fill_empty)
}

fn effort_obj(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect()
}

fn thinking(kind: &str) -> Value {
    json!({"type": kind})
}

/// Use the provider's field names without changing effort levels. `request_extra` overrides these fields.
pub fn chat_effort(effort: Option<&Value>, host: &str, slug: &str) -> Map<String, Value> {
    if !truthy(effort) {
        return Map::new();
    }
    let eff = py_str(effort);
    let off = matches!(eff.as_str(), "none" | "off");
    let ends = |suffixes: &[&str]| suffixes.iter().any(|s| host.ends_with(s));
    let starts = |prefixes: &[&str]| prefixes.iter().any(|p| slug.starts_with(p));

    if host.contains("openrouter.ai") {
        return effort_obj(&[(
            "reasoning",
            json!({"effort": if off { "none" } else { &eff }}),
        )]);
    }
    if host.ends_with(".mistral.ai") && slug.starts_with("deepseek-v4") {
        // Hosted DeepSeek takes Mistral's effort field, not the native DeepSeek thinking toggle.
        return effort_obj(&[("reasoning_effort", json!(if off { "none" } else { &eff }))]);
    }
    if host.ends_with("deepseek.com")
        || starts(&["deepseek-reasoner", "deepseek-v3.2", "deepseek-v4"])
    {
        if off {
            return effort_obj(&[("thinking", thinking("disabled"))]);
        }
        let mut out = effort_obj(&[("thinking", thinking("enabled"))]);
        if starts(&["deepseek-v4", "deepseek-flash"]) {
            out.insert("reasoning_effort".into(), json!(eff));
        }
        return out;
    }
    if ends(&["moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com"])
        || starts(&["kimi-k2", "kimi-k3"])
    {
        if slug.starts_with("kimi-k3") {
            return if off {
                Map::new()
            } else {
                effort_obj(&[("reasoning_effort", json!(eff))])
            };
        }
        if slug.starts_with("kimi-k2.7") {
            return effort_obj(&[("thinking", thinking("enabled"))]);
        }
        if starts(&["kimi-k2.5", "kimi-k2.6"]) {
            return effort_obj(&[(
                "thinking",
                thinking(if off { "disabled" } else { "enabled" }),
            )]);
        }
        return Map::new();
    }
    if ends(&["bigmodel.cn", "z.ai"]) || starts(&["glm-4.5", "glm-4.6", "glm-4.7", "glm-5"]) {
        // GLM-5.3 and later always think; disabled -> error.
        let always = slug.strip_prefix("glm-").is_some_and(|rest| {
            (rest.starts_with("5.") && digit_at(rest, 2, b'3'..=b'9'))
                || digit_at(rest, 0, b'6'..=b'9')
        });
        if always {
            return if off {
                effort_obj(&[("thinking", thinking("enabled"))])
            } else {
                effort_obj(&[
                    ("thinking", thinking("enabled")),
                    ("reasoning_effort", json!(eff)),
                ])
            };
        }
        if slug.starts_with("glm-5.2") && !off {
            return effort_obj(&[
                ("thinking", thinking("enabled")),
                ("reasoning_effort", json!(eff)),
            ]);
        }
        return effort_obj(&[(
            "thinking",
            thinking(if off { "disabled" } else { "enabled" }),
        )]);
    }
    if slug == "minimax-m4"
        && ["api.minimax.io", "api.minimax.cn", "api.minimaxi.com"].contains(&host)
    {
        // M4 always reasons adaptively; off/none are not valid effort values.
        return if ["low", "medium", "high", "xhigh", "max"].contains(&eff.as_str()) {
            effort_obj(&[("reasoning_effort", json!(eff))])
        } else {
            Map::new()
        };
    }
    if ends(&["minimax.io", "minimax.cn", "minimaxi.com"]) || starts(&["minimax-m2", "minimax-m3"])
    {
        if slug.starts_with("minimax-m3.1") {
            // Always thinks, low to max; disabled/none -> 400.
            return if off {
                Map::new()
            } else {
                effort_obj(&[("reasoning_effort", json!(eff))])
            };
        }
        if slug.starts_with("minimax-m3") {
            return effort_obj(&[(
                "thinking",
                thinking(if off { "disabled" } else { "adaptive" }),
            )]);
        }
        return Map::new(); // MiniMax-M2.x always thinks
    }
    if ends(&["aliyuncs.com", "qwencloud.com"]) {
        if off {
            return effort_obj(&[("enable_thinking", json!(false))]);
        }
        let mut out = effort_obj(&[("enable_thinking", json!(true))]);
        if starts(&["qwen3.8", "qwen4"]) {
            out.insert("reasoning_effort".into(), json!(eff));
        }
        return out;
    }
    if host.ends_with("mistral.ai")
        || starts(&["mistral-large-4", "mistral-medium-26", "mistral-medium-3"])
    {
        if slug.starts_with("mistral-large-4") {
            return if off {
                Map::new()
            } else {
                effort_obj(&[("reasoning_effort", json!(eff))])
            };
        }
        if starts(&["mistral-medium-26", "mistral-medium-3"]) {
            return effort_obj(&[("reasoning_effort", json!(if off { "none" } else { &eff }))]);
        }
        return Map::new();
    }
    if host.ends_with("groq.com") && starts(&["gpt-oss", "qwen3"]) {
        if off {
            return if slug.starts_with("qwen3") {
                effort_obj(&[("reasoning_effort", json!("none"))])
            } else {
                Map::new()
            };
        }
        return effort_obj(&[("reasoning_effort", json!(eff))]);
    }
    if host.contains("generativelanguage.googleapis.com")
        || starts(&[
            "gemini-2.5",
            "gemini-3",
            "gemini-4",
            "o1",
            "o3",
            "o4",
            "gpt-5",
            "gpt-6",
            "grok-3-mini",
            "grok-4",
            "qwen3",
            "qwen4",
        ])
    {
        if off && host.contains("generativelanguage.googleapis.com") {
            return Map::new();
        }
        return effort_obj(&[("reasoning_effort", json!(eff))]);
    }
    Map::new()
}

/// Mistral tool-call IDs: 9 alphanumeric chars, stable per original ID within one request.
pub fn mistral_id(raw: Option<&Value>, mapping: &mut HashMap<String, String>) -> String {
    let s = py_str(raw);
    if let Some(existing) = mapping.get(&s) {
        return existing.clone();
    }
    let clean: String = s.chars().filter(|c| c.is_alphanumeric()).collect();
    let digest = sha256_hex(s.as_bytes());
    let mut cand: String = if clean.chars().count() >= 9 {
        clean.chars().take(9).collect()
    } else {
        format!("{clean}{digest}").chars().take(9).collect()
    };
    if cand.is_empty() {
        cand = "call00001".to_string();
    }
    let used: HashSet<&String> = mapping.values().collect();
    while used.contains(&cand) {
        cand = sha256_hex(format!("{cand}x").as_bytes())[..9].to_string();
    }
    mapping.insert(s, cand.clone());
    cand
}

/// Accumulate streamed indexed dicts (such as OpenRouter `reasoning_details`).
pub fn merge_stream_list(acc: &mut Vec<Value>, incoming: Option<&Value>) {
    let Some(Value::Array(incoming)) = incoming else {
        return;
    };
    for item in incoming {
        let Some(item_obj) = item.as_object() else {
            continue;
        };
        let idx = get(item, "index");
        let merge_at = match idx {
            Some(Value::Number(n)) => n.as_i64().filter(|i| {
                *i >= 0
                    && (*i as usize) < acc.len()
                    && get(&acc[*i as usize], "type") == get(item, "type")
            }),
            _ => None,
        };
        if let Some(i) = merge_at {
            let cur = acc[i as usize]
                .as_object_mut()
                .expect("acc entries are objects");
            for (k, v) in item_obj {
                if ["text", "summary", "data", "signature"].contains(&k.as_str()) {
                    if let Some(piece) = v.as_str() {
                        let existing = cur.get(k).map(|e| py_str(Some(e))).unwrap_or_default();
                        cur.insert(k.clone(), json!(format!("{existing}{piece}")));
                    }
                } else if !v.is_null() {
                    cur.insert(k.clone(), v.clone());
                }
            }
        } else {
            acc.push(item.clone());
        }
    }
}

/// OpenRouter forwards Anthropic `cache_control` breakpoints on `anthropic/*` models.
pub fn chat_mark_anthropic_cache(mut messages: Vec<Value>) -> Vec<Value> {
    if messages.is_empty() {
        return messages;
    }
    let mut targets = vec![0usize];
    if messages.len() > 1 {
        targets.push(messages.len() - 1);
    }
    for idx in targets {
        let Some(obj) = messages[idx].as_object_mut() else {
            continue;
        };
        match obj.get_mut("content") {
            Some(Value::String(c)) if !c.is_empty() => {
                let c = std::mem::take(c);
                obj.insert(
                    "content".into(),
                    json!([{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]),
                );
            }
            Some(Value::Array(blocks)) if !blocks.is_empty() => {
                if let Some(last_obj) = blocks.last_mut().and_then(Value::as_object_mut) {
                    if !last_obj.contains_key("cache_control") {
                        last_obj.insert("cache_control".into(), json!({"type": "ephemeral"}));
                    }
                }
            }
            _ => {}
        }
    }
    messages
}

/// Check the image source schema, not the payload (Anthropic.valid_image_source; Chat.normalize_parts uses it).
pub fn valid_image_source(source: Option<&Value>) -> bool {
    let Some(source) = source.filter(|s| s.is_object()) else {
        return false;
    };
    if get_str(source, "type") == Some("url") {
        return get_str(source, "url").is_some_and(|u| !u.is_empty());
    }
    get_str(source, "type") == Some("base64")
        && matches!(
            get_str(source, "media_type"),
            Some("image/png" | "image/jpeg" | "image/gif" | "image/webp")
        )
        && get_str(source, "data").is_some_and(|d| !d.is_empty())
}

/// OpenAI-compatible Chat Completions. The transcript is the `messages` list without the system message,
/// which comes from prompt.md.
pub struct Chat;

impl Chat {
    pub const NAME: &'static str = CHAT;
    pub const API_BASE: &'static str = ""; // no default: set api_base for the service you use
    pub const API_KEY_ENV: &'static str = "OPENAI_API_KEY";
    pub const IMAGE_PART: &'static str = "an image_url part";

    pub fn user(parts: &[Value]) -> Value {
        if parts
            .iter()
            .all(|p| get_str(p, "type") == Some("input_text"))
        {
            let text: String = parts
                .iter()
                .map(|p| get_str(p, "text").unwrap_or(""))
                .collect();
            return json!({"role": "user", "content": text});
        }
        let content: Vec<Value> = parts
            .iter()
            .map(|p| {
                if get_str(p, "type") == Some("input_image") {
                    json!({"type": "image_url",
                           "image_url": {"url": get(p, "image_url").cloned().unwrap_or(Value::Null)}})
                } else {
                    json!({"type": "text", "text": get_str(p, "text").unwrap_or("")})
                }
            })
            .collect();
        json!({"role": "user", "content": content})
    }

    pub fn note(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }

    pub fn add_note(agent: &mut Agent, text: &str) {
        agent.items.push(Self::note(text));
    }

    pub fn tool_result(call_id: &str, output: &str) -> Value {
        json!({"role": "tool", "tool_call_id": call_id, "content": output})
    }

    /// Missing tool messages go right after their assistant message, which must be followed by tool messages.
    pub fn pair_calls(items: &mut Vec<Value>, text: &str) -> usize {
        let missing: HashSet<Value> = Self::open_calls(items).into_iter().collect();
        if missing.is_empty() {
            return 0;
        }
        let mut added = 0;
        let mut i = 0;
        while i < items.len() {
            let ids: Vec<Value> = if get_str(&items[i], "role") == Some("assistant") {
                match get(&items[i], "tool_calls") {
                    Some(Value::Array(calls)) => calls
                        .iter()
                        .map(|c| get(c, "id").cloned().unwrap_or(Value::Null))
                        .collect(),
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };
            let new: Vec<Value> = ids
                .into_iter()
                .filter(|c| missing.contains(c))
                .map(|c| json!({"role": "tool", "tool_call_id": c, "content": text}))
                .collect();
            added += new.len();
            let n = new.len();
            items.splice(i + 1..i + 1, new);
            i += 1 + n;
        }
        added
    }

    pub fn digest(resp: &Value, keep_reasoning: bool) -> (Vec<Value>, Vec<Value>, String) {
        let mut msg = match get(resp, "output") {
            Some(Value::Object(o)) if !o.is_empty() => Value::Object(o.clone()),
            _ => json!({"role": "assistant", "content": ""}),
        };
        if !keep_reasoning {
            if let Some(obj) = msg.as_object_mut() {
                for k in ["reasoning_content", "reasoning", "reasoning_details"] {
                    obj.remove(k);
                }
            }
        }
        let calls = match get(&msg, "tool_calls") {
            Some(Value::Array(calls)) => calls
                .iter()
                .map(|c| {
                    let function = get(c, "function").cloned().unwrap_or_else(|| json!({}));
                    json!({
                        "call_id": get(c, "id").cloned().unwrap_or(Value::Null),
                        "name": get(&function, "name").cloned().unwrap_or(Value::Null),
                        "arguments": if truthy(get(&function, "arguments")) {
                            get(&function, "arguments").cloned().unwrap()
                        } else {
                            json!("{}")
                        },
                    })
                })
                .collect(),
            _ => Vec::new(),
        };
        let text = text_parts(get(&msg, "content"));
        (vec![msg], calls, text)
    }

    pub fn open_calls(items: &[Value]) -> Vec<Value> {
        let null = Value::Null;
        let answered: HashSet<&Value> = items
            .iter()
            .filter(|i| get_str(i, "role") == Some("tool"))
            .filter_map(|i| get(i, "tool_call_id"))
            .collect();
        items
            .iter()
            .filter(|i| get_str(i, "role") == Some("assistant"))
            .filter_map(|i| match get(i, "tool_calls") {
                Some(Value::Array(calls)) => Some(calls),
                _ => None,
            })
            .flat_map(|calls| calls.iter())
            .map(|c| id_key(get(c, "id"), &null))
            .filter(|id| !answered.contains(id))
            .cloned()
            .collect()
    }

    pub fn strip_images(items: &mut [Value]) -> usize {
        let mut removed = 0;
        for it in items.iter_mut() {
            let Some(content) = get(it, "content").and_then(Value::as_array).cloned() else {
                continue;
            };
            let new: Vec<Value> = content
                .into_iter()
                .map(|part| {
                    if matches!(
                        get_str(&part, "type"),
                        Some("image_url" | "input_image" | "image")
                    ) {
                        removed += 1;
                        json!({"type": "text", "text": IMAGE_REMOVED})
                    } else {
                        part
                    }
                })
                .collect();
            if let Some(obj) = it.as_object_mut() {
                obj.insert("content".into(), Value::Array(new));
            }
        }
        removed
    }

    pub fn strip_reasoning(items: &mut [Value]) -> usize {
        let mut removed = 0;
        for it in items.iter_mut() {
            if let Some(obj) = it.as_object_mut() {
                for key in ["reasoning_content", "reasoning", "reasoning_details"] {
                    if obj.remove(key).is_some() {
                        removed += 1;
                    }
                }
            }
        }
        removed
    }

    pub fn tools(specs: &[Value]) -> Vec<Value> {
        specs
            .iter()
            .map(|t| {
                json!({"type": "function", "function": {
                    "name": get(t, "name").cloned().unwrap_or(Value::Null),
                    "description": get(t, "description").cloned().unwrap_or(Value::Null),
                    "parameters": get(t, "parameters").cloned().unwrap_or(Value::Null),
                }})
            })
            .collect()
    }

    /// Repair known content-part wrappers on send; the editable transcript keeps the original attachments
    /// and block names.
    pub fn normalize_parts(mut items: Vec<Value>) -> Vec<Value> {
        fn part(block: Value) -> Value {
            if !block.is_object() {
                return block;
            }
            let kind = get_str(&block, "type").map(str::to_string);
            // Decide before consuming: unchanged blocks move through untouched,
            // so their key order (cache_control included) is preserved.
            let transform = match kind.as_deref() {
                Some("input_text" | "output_text") => get_str(&block, "text").is_some(),
                Some("image_url") => !matches!(
                    get(&block, "image_url"),
                    Some(raw) if raw.is_object()
                        && get_str(raw, "url").is_some_and(|u| !u.is_empty())
                ),
                Some("input_image" | "image") => true,
                _ => false,
            };
            if !transform {
                return block;
            }
            let Value::Object(mut obj) = block else {
                unreachable!()
            };
            let cache = obj.remove("cache_control");
            let with_cache = |mut obj: Map<String, Value>| {
                if let Some(c) = cache {
                    obj.insert("cache_control".into(), c);
                }
                Value::Object(obj)
            };
            if matches!(kind.as_deref(), Some("input_text" | "output_text")) {
                let text = obj.remove("text").unwrap_or(Value::Null);
                return with_cache(effort_obj(&[("type", json!("text")), ("text", text)]));
            }
            let mut raw = obj.remove("image_url");
            let mut detail = obj.remove("detail");
            if kind.as_deref() == Some("image") {
                let source = obj.remove("source");
                raw = if valid_image_source(source.as_ref()) {
                    let source = source.unwrap();
                    Some(json!(if get_str(&source, "type") == Some("url") {
                        get_str(&source, "url").unwrap_or("").to_string()
                    } else {
                        format!(
                            "data:{};base64,{}",
                            get_str(&source, "media_type").unwrap_or(""),
                            get_str(&source, "data").unwrap_or("")
                        )
                    }))
                } else {
                    None
                };
            }
            // Models sometimes paste an entire image block into its own image_url field.
            while matches!(raw, Some(Value::Object(_))) {
                let Some(Value::Object(mut raw_obj)) = raw.take() else {
                    unreachable!()
                };
                if let Some(d) = raw_obj.remove("detail") {
                    detail = Some(d);
                }
                if raw_obj
                    .get("url")
                    .and_then(Value::as_str)
                    .is_some_and(|u| !u.is_empty())
                {
                    raw = raw_obj.remove("url");
                    break;
                }
                raw = raw_obj.remove("image_url");
            }
            if let Some(url) = raw.filter(|u| u.as_str().is_some_and(|u| !u.is_empty())) {
                let mut url_obj = effort_obj(&[("url", url)]);
                if let Some(d) = detail.filter(|d| {
                    d.as_str()
                        .is_some_and(|d| ["auto", "low", "high"].contains(&d))
                }) {
                    url_obj.insert("detail".into(), d);
                }
                return with_cache(effort_obj(&[
                    ("type", json!("image_url")),
                    ("image_url", Value::Object(url_obj)),
                ]));
            }
            with_cache(effort_obj(&[
                ("type", json!("text")),
                (
                    "text",
                    json!("[harness] image not sent: missing or invalid image URL or source."),
                ),
            ]))
        }

        for m in &mut items {
            if let Some(Value::Array(blocks)) = m.as_object_mut().and_then(|o| o.get_mut("content"))
            {
                for block in blocks.iter_mut() {
                    let old = std::mem::take(block);
                    *block = part(old);
                }
            }
        }
        items
    }

    pub fn body(agent: &Agent) -> Value {
        let cfg = &agent.cfg;
        let (host, raw, slug) = chat_target(cfg_get(cfg, "api_base"), cfg_get(cfg, "model"));
        let setting = cfg_get(cfg, "send_reasoning")
            .cloned()
            .unwrap_or_else(|| json!("auto"));
        let projected = agent.request_items();
        let (send_reasoning, fill_empty) =
            chat_sends_reasoning(Some(&setting), &host, &slug, &projected);
        let mistral =
            host.ends_with("mistral.ai") || MISTRAL_MODELS.iter().any(|p| slug.starts_with(p));
        let mut id_map: HashMap<String, String> = HashMap::new();
        let mut messages: Vec<Value> = vec![json!({"role": "system", "content": agent.prompt})];
        for it in
            Self::normalize_parts(imagefiles::outgoing(&projected, CHAT, &agent.h).into_owned())
        {
            let role = get_str(&it, "role").map(str::to_string);
            if role.as_deref() == Some("assistant") {
                let mut m = match it {
                    Value::Object(m) => m,
                    _ => Map::new(),
                };
                if !send_reasoning {
                    for key in ["reasoning_content", "reasoning", "reasoning_details"] {
                        m.remove(key);
                    }
                }
                let has_reasoning = ["reasoning_content", "reasoning", "reasoning_details"]
                    .iter()
                    .any(|k| truthy(m.get(*k)));
                if !truthy(m.get("content"))
                    && !truthy(m.get("tool_calls"))
                    && !(send_reasoning && has_reasoning)
                {
                    continue; // nothing to send (a cut-off reply); most APIs reject it
                }
                if m.get("content").is_some_and(Value::is_null) {
                    // Several OpenAI-compatible gateways reject null assistant content.
                    m.insert("content".into(), json!(""));
                }
                if send_reasoning
                    && fill_empty
                    && truthy(m.get("tool_calls"))
                    && !m.contains_key("reasoning_content")
                {
                    let fill = py_str(m.get("reasoning"));
                    m.insert("reasoning_content".into(), json!(fill));
                }
                if mistral && truthy(m.get("tool_calls")) {
                    if let Some(Value::Array(calls)) = m.get_mut("tool_calls") {
                        for tc in calls.iter_mut() {
                            let id = mistral_id(get(tc, "id"), &mut id_map);
                            match tc.as_object_mut() {
                                Some(obj) => {
                                    obj.insert("id".into(), json!(id));
                                }
                                None => *tc = json!({"id": id}),
                            }
                        }
                    }
                }
                messages.push(Value::Object(m));
            } else if role.as_deref() == Some("tool") && mistral {
                let mut obj = match it {
                    Value::Object(obj) => obj,
                    _ => Map::new(),
                };
                let id = mistral_id(obj.get("tool_call_id"), &mut id_map);
                obj.insert("tool_call_id".into(), json!(id));
                messages.push(Value::Object(obj));
            } else {
                if mistral
                    && role.as_deref() == Some("user")
                    && messages
                        .last()
                        .is_some_and(|m| get_str(m, "role") == Some("tool"))
                {
                    messages.push(json!({"role": "assistant", "content": "Done."}));
                }
                // A tool result the model wrote as content parts is refused by a gateway that wants a
                // string there; the transcript keeps what the model wrote.
                if role.as_deref() == Some("tool") {
                    let mut obj = match it {
                        Value::Object(obj) => obj,
                        _ => Map::new(),
                    };
                    let text = plain(obj.get("content"));
                    obj.insert("content".into(), json!(text));
                    messages.push(Value::Object(obj));
                } else {
                    messages.push(it);
                }
            }
        }
        if host.contains("openrouter.ai")
            && (raw.contains("anthropic/") || slug.starts_with("claude-"))
        {
            messages = chat_mark_anthropic_cache(messages);
        }
        let stream = match cfg_get(cfg, "stream") {
            None => true,
            v => truthy(v),
        };
        let mut body = Map::new();
        body.insert(
            "model".into(),
            json!(deployment(cfg_get(cfg, "model"), cfg_get(cfg, "accounts"))),
        );
        body.insert("messages".into(), Value::Array(messages));
        body.insert("tools".into(), Value::Array(Self::tools(&agent.tools)));
        body.insert("stream".into(), json!(stream));
        if stream && !agent.no_stream_options {
            body.insert("stream_options".into(), json!({"include_usage": true}));
        }
        if truthy(cfg_get(cfg, "max_output_tokens")) {
            let key = if ["o1", "o3", "o4", "gpt-5", "gpt-6"]
                .iter()
                .any(|p| slug.starts_with(p))
            {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            body.insert(
                key.into(),
                json!(py_int(cfg_get(cfg, "max_output_tokens"), 0)),
            );
        }
        for (k, v) in chat_effort(cfg_get(cfg, "reasoning_effort"), &host, &slug) {
            body.insert(k, v);
        }
        if let Some(Value::Object(extra)) = cfg_get(cfg, "request_extra") {
            for (k, v) in extra {
                body.insert(k.clone(), v.clone()); // explicit user fields always win
            }
        }
        Value::Object(body)
    }

    pub fn from_json(data: &Value) -> Value {
        let choice = match get(data, "choices") {
            Some(Value::Array(c)) if !c.is_empty() => c[0].clone(),
            _ => json!({}),
        };
        let msg = get(&choice, "message")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let mut out = Map::new();
        out.insert("role".into(), json!("assistant"));
        out.insert(
            "content".into(),
            if truthy(get(&msg, "content")) {
                get(&msg, "content").cloned().unwrap()
            } else {
                json!("")
            },
        );
        if truthy(get(&msg, "tool_calls")) {
            out.insert(
                "tool_calls".into(),
                get(&msg, "tool_calls").cloned().unwrap(),
            );
        }
        if truthy(get(&msg, "reasoning_content")) || truthy(get(&msg, "reasoning")) {
            let reasoning = if truthy(get(&msg, "reasoning_content")) {
                get(&msg, "reasoning_content").cloned().unwrap()
            } else {
                get(&msg, "reasoning").cloned().unwrap()
            };
            out.insert("reasoning_content".into(), reasoning);
        }
        if truthy(get(&msg, "reasoning_details")) {
            out.insert(
                "reasoning_details".into(),
                get(&msg, "reasoning_details").cloned().unwrap(),
            );
        }
        let finish = get_str(&choice, "finish_reason");
        json!({
            "output": Value::Object(out),
            "usage": Self::usage(get(data, "usage").unwrap_or(&Value::Null)),
            "model": get(data, "model").cloned().unwrap_or(Value::Null),
            "status": if finish == Some("length") { "incomplete" } else { "completed" },
            "refusal": if truthy(get(&msg, "refusal")) || finish == Some("content_filter") {
                json!({"type": "refusal"})
            } else {
                Value::Null
            },
            "incomplete_details": if finish == Some("length") {
                json!({"reason": "length"})
            } else {
                Value::Null
            },
        })
    }

    pub fn usage(u: &Value) -> Value {
        let details = get(u, "prompt_tokens_details")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let cached = py_int(
            if truthy(get(&details, "cached_tokens")) {
                get(&details, "cached_tokens")
            } else if truthy(get(u, "prompt_cache_hit_tokens")) {
                get(u, "prompt_cache_hit_tokens")
            } else {
                None
            },
            0,
        );
        let written = py_int(
            get(&details, "cache_write_tokens").filter(|v| truthy(Some(v))),
            0,
        );
        let completion_details = get(u, "completion_tokens_details")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let mut out = Map::new();
        out.insert(
            "input_tokens".into(),
            json!(py_int(
                get(u, "prompt_tokens").filter(|v| truthy(Some(v))),
                0
            )),
        );
        out.insert(
            "input_tokens_details".into(),
            json!({"cached_tokens": cached, "cache_write_tokens": written}),
        );
        out.insert(
            "output_tokens".into(),
            json!(py_int(
                get(u, "completion_tokens").filter(|v| truthy(Some(v))),
                0
            )),
        );
        out.insert(
            "output_tokens_details".into(),
            json!({"reasoning_tokens": py_int(
                get(&completion_details, "reasoning_tokens").filter(|v| truthy(Some(v))), 0)}),
        );
        if let Some(cost) = get(u, "cost") {
            let cost = match cost {
                Value::Number(n) => n.as_f64(),
                Value::Bool(b) => Some(f64::from(u8::from(*b))),
                _ => None,
            };
            if let Some(cost) = cost {
                out.insert("cost_usd".into(), json!(cost));
            }
        }
        Value::Object(out)
    }

    /// Assemble a streamed Chat Completions call; `listener` is `agent._on_stream`.
    pub fn read_stream<'a, I: IntoIterator<Item = &'a [u8]>>(
        lines: I,
        mut listener: Listener<'_>,
    ) -> Result<Value> {
        let mut stream = ChatStream::new();
        for line in lines {
            if let Some(result) = stream.feed_line(line, reborrow(&mut listener)) {
                return result.and_then(|()| stream.finish(listener));
            }
        }
        stream.finish(listener)
    }
}

// SHA-256 (FIPS 180-4), hand-rolled so this slice needs no new dependency; only Mistral ID hashing uses it.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (hi, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hi = hi.wrapping_add(v);
        }
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

// ---- Anthropic -------------------------------------------------------------------------------------------------- //

pub const MAX_TOKENS: i64 = 128000; // max_output_tokens null = the model's maximum
pub const CACHE_BREAKPOINTS: i64 = 4; // the API's limit per request, the top-level automatic breakpoint included

pub const NO_ADAPTIVE_THINKING: &[&str] = &[
    "claude-haiku-4-5",
    "claude-sonnet-4-5",
    "claude-opus-4-5",
    "claude-opus-4-1",
    "claude-opus-4-0",
    "claude-sonnet-4-0",
    "claude-3",
];

/// A Vertex AI address split the way `anthropic_client` needs it: (root, project, location), where root is
/// `https://<host>/v1`. None when *base_url* is not `.../v1/projects/<project>/locations/<location>[/]`.
pub fn vertex_address(base_url: &str) -> Option<(String, String, String)> {
    let (scheme, rest) = base_url.split_once("://")?;
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let (host, path) = rest.split_once('/')?;
    if host.is_empty() {
        return None;
    }
    let parts: Vec<&str> = path.split('/').collect();
    // v1/projects/<project>/locations/<location> with an optional trailing slash (empty last part).
    let parts = match parts.last() {
        Some(&"") => &parts[..parts.len() - 1],
        _ => &parts[..],
    };
    if parts.len() != 5
        || parts[0] != "v1"
        || parts[1] != "projects"
        || parts[2].is_empty()
        || parts[3] != "locations"
        || parts[4].is_empty()
    {
        return None;
    }
    Some((
        format!("{scheme}://{host}/v1"),
        parts[2].to_string(),
        parts[4].to_string(),
    ))
}

/// What `anthropic_client` decides before constructing the SDK client (the construction itself is the network
/// layer, TODO): the effective base URL, the Vertex project/location when *google*, and whether the address is
/// loopback (a local gateway or test double never goes through a proxy).
#[derive(Debug, Clone, PartialEq)]
pub struct AnthropicClientPlan {
    pub base_url: String,
    pub vertex: Option<(String, String)>,
    pub loopback_no_proxy: bool,
}

pub fn anthropic_client_plan(
    base_url: &str,
    google: bool,
) -> std::result::Result<AnthropicClientPlan, String> {
    let vertex = if google {
        vertex_address(base_url)
    } else {
        None
    };
    if google && vertex.is_none() {
        return Err(format!(
            "{base_url} is not a Vertex AI address like \
             https://aiplatform.googleapis.com/v1/projects/<project>/locations/global"
        ));
    }
    let loopback_no_proxy = matches!(
        hostname(base_url).as_deref(),
        Some("127.0.0.1" | "localhost" | "::1")
    );
    Ok(match vertex {
        Some((root, project, location)) => AnthropicClientPlan {
            base_url: root,
            vertex: Some((project, location)),
            loopback_no_proxy,
        },
        None => AnthropicClientPlan {
            base_url: base_url.to_string(),
            vertex: None,
            loopback_no_proxy,
        },
    })
}

/// Claude through the Messages API. The transcript is the `messages` list (assistant turns are kept exactly as
/// returned, thinking blocks and signatures included).
pub struct Anthropic;

impl Anthropic {
    pub const NAME: &'static str = ANTHROPIC;
    pub const API_BASE: &'static str = "https://api.anthropic.com";
    pub const API_KEY_ENV: &'static str = "ANTHROPIC_API_KEY";
    pub const IMAGE_PART: &'static str = "an image block";

    pub fn user(parts: &[Value]) -> Value {
        let content: Vec<Value> = parts
            .iter()
            .map(|p| {
                let url = py_str(get(p, "image_url"));
                if get_str(p, "type") == Some("input_image") {
                    if let Some((media, data)) = data_url(&url) {
                        return json!({"type": "image",
                                      "source": {"type": "base64", "media_type": media, "data": data}});
                    }
                }
                json!({"type": "text",
                       "text": get(p, "text").cloned().unwrap_or_else(|| json!(""))})
            })
            .collect();
        json!({"role": "user", "content": content})
    }

    pub fn note(text: &str) -> Value {
        // A text block after the tool results, earlier copies left in place: append-only, so later thinking
        // stays valid.
        json!({"role": "user", "content": [{"type": "text", "text": text}]})
    }

    /// A mid-conversation system message where the model takes one: only after a user message (one right after a
    /// system message is merged into it). Anywhere else the note is user text.
    pub fn add_note(agent: &mut Agent, text: &str) {
        let system = takes_system(&py_str(cfg_get(&agent.cfg, "model")));
        let last_role = agent
            .items
            .last()
            .and_then(|m| get_str(m, "role").map(str::to_string));
        if system && last_role.as_deref() == Some("system") {
            if let Some(Value::String(s)) = agent
                .items
                .last_mut()
                .and_then(|m| m.as_object_mut())
                .and_then(|o| o.get_mut("content"))
            {
                s.push('\n');
                s.push_str(text);
                return;
            }
            agent.items.push(Self::note(text));
        } else if system && last_role.as_deref() == Some("user") {
            agent.items.push(json!({"role": "system", "content": text}));
        } else {
            agent.items.push(Self::note(text));
        }
    }

    /// Missing results go in a user message right after their assistant message. On the wire it is joined with
    /// the results that follow (joined_results), and the API merges it with a user message after it, so the
    /// tool_result blocks come first, as they must.
    pub fn pair_calls(items: &mut Vec<Value>, text: &str) -> usize {
        let missing: HashSet<Value> = Self::open_calls(items).into_iter().collect();
        if missing.is_empty() {
            return 0;
        }
        let mut added = 0;
        let mut i = 0;
        while i < items.len() {
            let ids: Vec<Value> = if get_str(&items[i], "role") == Some("assistant") {
                match get(&items[i], "content") {
                    Some(Value::Array(blocks)) => blocks
                        .iter()
                        .filter(|b| get_str(b, "type") == Some("tool_use"))
                        .map(|b| get(b, "id").cloned().unwrap_or(Value::Null))
                        .collect(),
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };
            let blocks: Vec<Value> = ids
                .into_iter()
                .filter(|t| missing.contains(t))
                .map(|t| {
                    json!({"type": "tool_result", "tool_use_id": t, "content": text, "is_error": true})
                })
                .collect();
            if !blocks.is_empty() {
                added += blocks.len();
                items.insert(i + 1, json!({"role": "user", "content": blocks}));
                i += 1;
            }
            i += 1;
        }
        added
    }

    /// Messages that get an explicit prompt-cache breakpoint: where each of the last three requests ended.
    ///
    /// The top-level automatic breakpoint caches every request whole, but a read only finds an entry written at an
    /// earlier breakpoint within about 20 blocks. When the transcript is edited near its end (the model swapping
    /// images in and out through transcript.json), the last request's entry no longer matches and the edit is
    /// usually further back than that, so the whole prefix would be written again at the cache-write price. A
    /// breakpoint where each earlier request ended leaves an entry from before the edit. Breakpoints already in
    /// the transcript count against the API's limit.
    pub fn cache_points(ends: &[i64], messages: &[Value]) -> Vec<usize> {
        fn cacheable(m: &Value) -> bool {
            let Some(Value::Array(c)) = get(m, "content") else {
                return false;
            };
            if !matches!(get_str(m, "role"), Some("user" | "assistant")) || c.is_empty() {
                return false;
            }
            let last = &c[c.len() - 1];
            last.is_object()
                && !matches!(
                    get_str(last, "type"),
                    Some("thinking" | "redacted_thinking")
                )
                && !(get_str(last, "type") == Some("text") && !truthy(get(last, "text")))
                && get(last, "cache_control").is_none()
        }
        let used = messages
            .iter()
            .filter_map(|m| match get(m, "content") {
                Some(Value::Array(c)) => Some(c),
                _ => None,
            })
            .flat_map(|c| c.iter())
            .filter(|b| b.is_object() && get(b, "cache_control").is_some())
            .count() as i64;
        let mut sorted: Vec<i64> = ends.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut points: Vec<usize> = Vec::new();
        for end in sorted.into_iter().rev() {
            if points.len() as i64 >= CACHE_BREAKPOINTS - 1 - used {
                break;
            }
            // The final message has the automatic breakpoint.
            let mut i = (end - 1).min(messages.len() as i64 - 2);
            while i >= 0 && !cacheable(&messages[i as usize]) {
                i -= 1;
            }
            if i >= 0 && !points.contains(&(i as usize)) {
                points.push(i as usize);
            }
        }
        points.sort_unstable();
        points
    }

    pub fn tool_result(call_id: &str, output: &str) -> Value {
        json!({"role": "user",
               "content": [{"type": "tool_result", "tool_use_id": call_id, "content": output}]})
    }

    pub fn clean_block(block: &Value) -> Value {
        match block.as_object() {
            Some(o) => Value::Object(
                o.iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            ),
            None => block.clone(),
        }
    }

    pub fn digest(resp: &Value, keep_reasoning: bool) -> (Vec<Value>, Vec<Value>, String) {
        let blocks: Vec<Value> = match get(resp, "output") {
            Some(Value::Array(output)) => output
                .iter()
                .filter(|b| {
                    keep_reasoning
                        || !matches!(get_str(b, "type"), Some("thinking" | "redacted_thinking"))
                })
                .map(Self::clean_block)
                .collect(),
            _ => Vec::new(),
        };
        let text: String = blocks
            .iter()
            .filter(|b| get_str(b, "type") == Some("text"))
            .map(|b| get_str(b, "text").unwrap_or(""))
            .collect();
        let cut = matches!(get_str(resp, "stop_reason"), Some("max_tokens" | "refusal"));
        let calls: Vec<Value> = blocks
            .iter()
            .filter(|b| get_str(b, "type") == Some("tool_use"))
            .map(|b| {
                json!({
                    "call_id": get(b, "id").cloned().unwrap_or(Value::Null),
                    "name": get(b, "name").cloned().unwrap_or(Value::Null),
                    "arguments": py_json_dumps(get(b, "input").unwrap_or(&Value::Null)),
                    "invalid": if cut {
                        json!("the response was cut off before this call was complete; it was not run")
                    } else {
                        Value::Null
                    },
                })
            })
            .collect();
        let items = if blocks.is_empty() {
            Vec::new()
        } else {
            vec![json!({"role": "assistant", "content": blocks})]
        };
        (items, calls, text)
    }

    pub fn open_calls(items: &[Value]) -> Vec<Value> {
        let null = Value::Null;
        let answered: HashSet<&Value> = items
            .iter()
            .filter(|i| get_str(i, "role") == Some("user"))
            .filter_map(|i| match get(i, "content") {
                Some(Value::Array(c)) => Some(c),
                _ => None,
            })
            .flat_map(|c| c.iter())
            .filter(|b| get_str(b, "type") == Some("tool_result"))
            .map(|b| id_key(get(b, "tool_use_id"), &null))
            .collect();
        items
            .iter()
            .filter(|i| get_str(i, "role") == Some("assistant"))
            .filter_map(|i| match get(i, "content") {
                Some(Value::Array(c)) => Some(c),
                _ => None,
            })
            .flat_map(|c| c.iter())
            .filter(|b| get_str(b, "type") == Some("tool_use"))
            .map(|b| id_key(get(b, "id"), &null))
            .filter(|id| !answered.contains(id))
            .cloned()
            .collect()
    }

    pub fn strip_images(items: &mut [Value]) -> usize {
        fn clean(content: &[Value], removed: &mut usize) -> Vec<Value> {
            content
                .iter()
                .map(|b| {
                    if get_str(b, "type") == Some("image") {
                        *removed += 1;
                        json!({"type": "text", "text": IMAGE_REMOVED})
                    } else if get_str(b, "type") == Some("tool_result") {
                        match get(b, "content") {
                            Some(Value::Array(inner)) => {
                                let mut out = b.clone();
                                if let Some(o) = out.as_object_mut() {
                                    o.insert("content".into(), Value::Array(clean(inner, removed)));
                                }
                                out
                            }
                            _ => b.clone(),
                        }
                    } else {
                        b.clone()
                    }
                })
                .collect()
        }
        let mut removed = 0;
        for it in items.iter_mut() {
            if let Some(Value::Array(content)) = get(it, "content").cloned() {
                let cleaned = clean(&content, &mut removed);
                if let Some(o) = it.as_object_mut() {
                    o.insert("content".into(), Value::Array(cleaned));
                }
            }
        }
        removed
    }

    pub fn strip_reasoning(items: &mut [Value]) -> usize {
        let mut removed = 0;
        for it in items.iter_mut() {
            if get_str(it, "role") != Some("assistant") {
                continue;
            }
            if let Some(Value::Array(content)) = get(it, "content").cloned() {
                let kept: Vec<Value> = content
                    .iter()
                    .filter(|b| {
                        !(b.is_object()
                            && matches!(get_str(b, "type"), Some("thinking" | "redacted_thinking")))
                    })
                    .cloned()
                    .collect();
                removed += content.len() - kept.len();
                if let Some(o) = it.as_object_mut() {
                    o.insert("content".into(), Value::Array(kept));
                }
            }
        }
        removed
    }

    /// What of the transcript can go out; the transcript itself keeps everything. The API rejects a thinking
    /// block without its signature (a reply cut off mid-thinking), redacted thinking without data and an empty
    /// text block, and a message left with no content; any of them would fail every later request of the session.
    /// Consuming: the caller hands over the one owned copy of the transcript, and the
    /// rest of the Anthropic pipeline edits it in place instead of deep-cloning it
    /// once per stage.
    pub fn sendable(items: Vec<Value>) -> Vec<Value> {
        fn ok(b: &Value) -> bool {
            if !b.is_object() {
                return true;
            }
            match get_str(b, "type") {
                Some("thinking") => truthy(get(b, "signature")),
                Some("redacted_thinking") => truthy(get(b, "data")),
                Some("text") => truthy(get(b, "text")),
                _ => true,
            }
        }
        let mut out = Vec::with_capacity(items.len());
        for mut m in items {
            if matches!(get(&m, "content"), Some(Value::Array(_))) {
                if let Some(Value::Array(c)) = m.as_object_mut().and_then(|o| o.get_mut("content"))
                {
                    c.retain(ok);
                    if c.is_empty() {
                        continue;
                    }
                }
                out.push(m);
            } else if truthy(get(&m, "content")) {
                out.push(m);
            }
        }
        out
    }

    /// Consecutive user messages made only of tool results go out as one; the transcript keeps one per result.
    /// Anthropic's API joins them itself. An Anthropic-compatible endpoint that does not finds the later results
    /// of parallel calls missing from the message after the calls and refuses every request of the session.
    pub fn joined_results(messages: Vec<Value>) -> Vec<Value> {
        fn results(m: &Value) -> bool {
            get_str(m, "role") == Some("user")
                && matches!(get(m, "content"), Some(Value::Array(c)) if !c.is_empty()
                    && c.iter().all(|b| b.is_object() && get_str(b, "type") == Some("tool_result")))
        }
        let mut out: Vec<Value> = Vec::with_capacity(messages.len());
        for mut m in messages {
            if results(&m) && out.last().is_some_and(results) {
                // Move the blocks into the previous message; its other keys and
                // their order stay as they were.
                let extra = match m.as_object_mut().and_then(|o| o.remove("content")) {
                    Some(Value::Array(c)) => c,
                    _ => Vec::new(),
                };
                if let Some(Value::Array(c)) = out
                    .last_mut()
                    .and_then(|last| last.as_object_mut())
                    .and_then(|o| o.get_mut("content"))
                {
                    c.extend(extra);
                }
            } else {
                out.push(m);
            }
        }
        out
    }

    pub fn tools(specs: &[Value]) -> Vec<Value> {
        // Streamed requests: tool inputs (patches can be long) stream as generated; they are validated before
        // running.
        specs
            .iter()
            .map(|t| {
                json!({
                    "name": get(t, "name").cloned().unwrap_or(Value::Null),
                    "description": get(t, "description").cloned().unwrap_or(Value::Null),
                    "input_schema": get(t, "parameters").cloned().unwrap_or(Value::Null),
                    "eager_input_streaming": true,
                })
            })
            .collect()
    }

    /// Check the source schema, not the payload: existing API-native images must keep their bytes and URLs.
    pub fn valid_image_source(source: Option<&Value>) -> bool {
        valid_image_source(source)
    }

    /// Resolve local image blocks only on the wire, so a bad attachment cannot poison later turns.
    pub fn materialize_images(items: Vec<Value>, workdir: &str) -> Vec<Value> {
        fn image(mut block: Value, workdir: &str) -> Value {
            if Anthropic::valid_image_source(get(&block, "source")) {
                return block;
            }
            let cache = block
                .as_object_mut()
                .and_then(|o| o.remove("cache_control"));
            let unavailable = |reason: String| {
                let mut out =
                    json!({"type": "text", "text": format!("[harness] image not sent: {reason}")});
                if let (Some(c), Some(o)) = (cache.clone(), out.as_object_mut()) {
                    o.insert("cache_control".into(), c);
                }
                out
            };
            let raw = match get_str(&block, "path") {
                Some(p) if !p.is_empty() => p.to_string(),
                _ => {
                    return unavailable("missing or invalid source and no local image path.".into())
                }
            };
            let data = match imagefiles::local_data(
                &raw,
                std::path::Path::new(workdir),
                None,
                imagefiles::MAX_BYTES,
            ) {
                Ok(d) => d,
                Err(reason) => return unavailable(reason),
            };
            let mime = image_mime(&data);
            use base64::Engine;
            let mut out = json!({"type": "image",
                                 "source": {"type": "base64", "media_type": mime,
                                            "data": base64::engine::general_purpose::STANDARD.encode(&data)}});
            if let (Some(c), Some(o)) = (cache, out.as_object_mut()) {
                o.insert("cache_control".into(), c);
            }
            out
        }
        fn content(blocks: Vec<Value>, workdir: &str) -> Vec<Value> {
            blocks
                .into_iter()
                .map(|mut b| {
                    if get_str(&b, "type") == Some("image") {
                        image(b, workdir)
                    } else if get_str(&b, "type") == Some("tool_result") {
                        // In place, so the content key keeps its position.
                        if let Some(Value::Array(inner)) =
                            b.as_object_mut().and_then(|o| o.get_mut("content"))
                        {
                            let taken = std::mem::take(inner);
                            *inner = content(taken, workdir);
                        }
                        b
                    } else {
                        b
                    }
                })
                .collect()
        }
        items
            .into_iter()
            .map(|mut m| {
                if let Some(Value::Array(c)) = m.as_object_mut().and_then(|o| o.get_mut("content"))
                {
                    let taken = std::mem::take(c);
                    *c = content(taken, workdir);
                }
                m
            })
            .collect()
    }

    pub fn params(agent: &Agent) -> Value {
        let cfg = &agent.cfg;
        let model = cfg_get(cfg, "model");
        let old = NO_ADAPTIVE_THINKING
            .iter()
            .any(|p| claude_name(model).starts_with(p));
        let max_tokens = match cfg_get(cfg, "max_output_tokens").filter(|v| truthy(Some(v))) {
            Some(v) => py_int(Some(v), if old { 64000 } else { MAX_TOKENS }),
            None => {
                if old {
                    64000
                } else {
                    MAX_TOKENS
                }
            }
        };
        let workdir = match cfg_get(cfg, "workdir").filter(|v| truthy(Some(v))) {
            Some(v) => py_str(Some(v)),
            None => "/app".to_string(),
        };
        let projected = agent.request_items();
        // into_owned is the pipeline's one necessary owned copy when nothing
        // expanded; an expanded transcript moves through sendable/joined/
        // materialize with no further deep clone.
        let messages = Self::materialize_images(
            Self::joined_results(Self::sendable(
                imagefiles::outgoing(&projected, ANTHROPIC, &agent.h).into_owned(),
            )),
            &workdir,
        );
        let system = takes_system(&py_str(model));
        // A system message must precede an assistant message or end the list. One that does not (the person's
        // next message, or an item the model appended to its transcript, follows it), and every one on a model
        // that takes none, goes as user text on the wire; the transcript keeps it as it is.
        // The messages are already owned here, so renaming moves them instead of cloning
        // the whole list again; only the keep decision needs the next role up front.
        let keep: Vec<bool> = (0..messages.len())
            .map(|i| {
                system
                    && (i + 1 == messages.len()
                        || get_str(&messages[i + 1], "role") == Some("assistant"))
            })
            .collect();
        let messages: Vec<Value> = messages
            .into_iter()
            .zip(keep)
            .map(|(mut m, keep)| {
                if get_str(&m, "role") == Some("system") && !keep {
                    if let Some(o) = m.as_object_mut() {
                        o.insert("role".into(), json!("user"));
                    }
                }
                m
            })
            .collect();
        let mut params = Map::new();
        params.insert(
            "model".into(),
            json!(deployment(model, cfg_get(cfg, "accounts"))),
        );
        params.insert("max_tokens".into(), json!(max_tokens));
        params.insert("system".into(), json!(agent.prompt));
        params.insert("messages".into(), Value::Array(messages));
        params.insert("tools".into(), Value::Array(Self::tools(&agent.tools)));
        params.insert("cache_control".into(), json!({"type": "ephemeral"}));
        let effort = match cfg_get(cfg, "reasoning_effort").filter(|v| truthy(Some(v))) {
            Some(v) => py_str(Some(v)),
            None => "medium".to_string(),
        };
        if !old && (effort == "none" || effort == "off") {
            // Claude has no "none" effort: thinking is turned off instead.
            params.insert("thinking".into(), json!({"type": "disabled"}));
        } else if !old {
            let mut thinking = Map::new();
            thinking.insert("type".into(), json!("adaptive"));
            if truthy(cfg_get(cfg, "reasoning_summary")) {
                thinking.insert("display".into(), json!("summarized"));
            }
            params.insert("thinking".into(), Value::Object(thinking));
            params.insert("output_config".into(), json!({"effort": effort}));
        }
        let parallel = cfg_get(cfg, "parallel_tool_calls")
            .map(|v| truthy(Some(v)))
            .unwrap_or(true);
        if !parallel {
            params.insert(
                "tool_choice".into(),
                json!({"type": "auto", "disable_parallel_tool_use": true}),
            );
        }
        Value::Object(params)
    }

    /// The normalized response from the SDK's final message (the tail of `Anthropic.send`, minus the network):
    /// a message with no stop reason is a stream cut before message_delta/message_stop, not a reply.
    pub fn from_json(data: &Value) -> Result<Value> {
        if !truthy(get(data, "stop_reason")) {
            return Err(ProviderError::StreamInterrupted(
                "the stream ended before message_stop (no stop_reason)".into(),
            ));
        }
        let stop = get(data, "stop_reason").cloned().unwrap_or(Value::Null);
        let mut details = Map::new();
        details.insert("reason".into(), stop.clone());
        if truthy(get(data, "stop_details")) {
            details.insert(
                "stop_details".into(),
                get(data, "stop_details").cloned().unwrap(),
            );
        }
        let stop_str = get_str(data, "stop_reason");
        Ok(json!({
            "output": get(data, "content").cloned().filter(|c| truthy(Some(c)))
                .unwrap_or_else(|| json!([])),
            "model": get(data, "model").cloned().unwrap_or(Value::Null),
            "stop_reason": stop,
            "status": if matches!(stop_str, Some("max_tokens" | "model_context_window_exceeded")) {
                "incomplete"
            } else {
                "completed"
            },
            "incomplete_details": if matches!(
                stop_str,
                Some("max_tokens" | "refusal" | "model_context_window_exceeded")
            ) {
                Value::Object(details)
            } else {
                Value::Null
            },
            "refusal": if stop_str == Some("refusal") {
                get(data, "stop_details").cloned().filter(|d| truthy(Some(d)))
                    .unwrap_or_else(|| json!({"type": "refusal"}))
            } else {
                Value::Null
            },
            "input_transformations": get(data, "input_transformations")
                .cloned()
                .unwrap_or(Value::Null),
            "usage": Self::usage(data),
        }))
    }

    /// Anthropic usage in the common shape (`Anthropic.usage`, upstream 31462c9).
    pub fn usage(data: &Value) -> Value {
        let u = get(data, "usage").cloned().unwrap_or_else(|| json!({}));
        let int_or_0 = |v: Option<&Value>| py_int(v.filter(|x| truthy(Some(x))), 0);
        let read = int_or_0(get(&u, "cache_read_input_tokens"));
        let written = int_or_0(get(&u, "cache_creation_input_tokens"));
        json!({
            "input_tokens": int_or_0(get(&u, "input_tokens")) + read + written,
            "input_tokens_details": {"cached_tokens": read, "cache_write_tokens": written},
            "output_tokens": int_or_0(get(&u, "output_tokens")),
            "output_tokens_details": {"reasoning_tokens": 0},
        })
    }

    /// Pass streamed events on in the Responses event names the display understands. *event* is the SDK event as
    /// a dict; *listener* is `agent._on_stream`, *check_cancel* is `agent._check_cancel` (called for events the
    /// display does not consume, so a cancel still lands between blocks).
    pub fn relay(
        event: &Value,
        kinds: &mut HashMap<i64, String>,
        mut listener: Listener<'_>,
        check_cancel: &mut dyn FnMut(),
    ) {
        let emit = |listener: &mut Listener<'_>, kind: &str, payload: Value| {
            if let Some(l) = listener.as_deref_mut() {
                l(kind, &payload);
            }
        };
        match get_str(event, "type").unwrap_or("") {
            "content_block_start" => {
                let block_type = get(event, "content_block")
                    .and_then(|b| get_str(b, "type"))
                    .unwrap_or("")
                    .to_string();
                kinds.insert(py_int(get(event, "index"), 0), block_type.clone());
                if block_type == "thinking" {
                    emit(
                        &mut listener,
                        "response.reasoning_summary_part.added",
                        json!({}),
                    );
                }
            }
            "content_block_delta" => {
                let delta = get(event, "delta").cloned().unwrap_or_else(|| json!({}));
                match get_str(&delta, "type") {
                    Some("text_delta") => emit(
                        &mut listener,
                        "response.output_text.delta",
                        json!({"delta": get(&delta, "text").cloned().unwrap_or(Value::Null)}),
                    ),
                    Some("thinking_delta") => emit(
                        &mut listener,
                        "response.reasoning_summary_text.delta",
                        json!({"delta": get(&delta, "thinking").cloned().unwrap_or(Value::Null)}),
                    ),
                    _ => check_cancel(),
                }
            }
            "content_block_stop" => {
                let kind = kinds.get(&py_int(get(event, "index"), 0));
                emit(
                    &mut listener,
                    if kind.map(String::as_str) == Some("thinking") {
                        "response.reasoning_summary_part.done"
                    } else {
                        "response.output_item.done"
                    },
                    json!({}),
                );
            }
            "message_stop" => emit(&mut listener, "response.completed", json!({})),
            _ => check_cancel(),
        }
    }
}

// ---- Copilot ---------------------------------------------------------------------------------------------------- //

/// Official SDK inference, using Chat-shaped editable history and Freehand-owned tool execution. The transcript
/// helpers are Chat's (inherited in Python); `send`/`close` drive the bridge subprocess in `crate::copilot`.
pub struct Copilot;

impl Copilot {
    pub const NAME: &'static str = COPILOT;
    pub const API_BASE: &'static str = "https://api.githubcopilot.com";
    pub const API_KEY_ENV: &'static str = "COPILOT_GITHUB_TOKEN";
    pub const IMAGE_PART: &'static str = Chat::IMAGE_PART;

    // Chat-shaped transcript helpers, inherited unchanged.
    pub fn user(parts: &[Value]) -> Value {
        Chat::user(parts)
    }
    pub fn note(text: &str) -> Value {
        Chat::note(text)
    }
    pub fn add_note(agent: &mut Agent, text: &str) {
        Chat::add_note(agent, text)
    }
    pub fn tool_result(call_id: &str, output: &str) -> Value {
        Chat::tool_result(call_id, output)
    }
    pub fn pair_calls(items: &mut Vec<Value>, text: &str) -> usize {
        Chat::pair_calls(items, text)
    }
    pub fn digest(resp: &Value, keep_reasoning: bool) -> (Vec<Value>, Vec<Value>, String) {
        Chat::digest(resp, keep_reasoning)
    }
    pub fn open_calls(items: &[Value]) -> Vec<Value> {
        Chat::open_calls(items)
    }
    pub fn strip_images(items: &mut [Value]) -> usize {
        Chat::strip_images(items)
    }
    pub fn strip_reasoning(items: &mut [Value]) -> usize {
        Chat::strip_reasoning(items)
    }
    pub fn tools(specs: &[Value]) -> Vec<Value> {
        Chat::tools(specs)
    }
    pub fn normalize_parts(items: Vec<Value>) -> Vec<Value> {
        Chat::normalize_parts(items)
    }

    /// The config guard at the top of `Copilot.send`: the official SDK sign-in takes no custom routing.
    pub fn validate(cfg: &Map<String, Value>) -> std::result::Result<(), HttpStatusError> {
        let api_base = match cfg_get(cfg, "api_base").filter(|v| truthy(Some(v))) {
            Some(v) => py_str(Some(v)),
            None => Self::API_BASE.to_string(),
        };
        let auth_ok = match cfg_get(cfg, "auth") {
            None | Some(Value::Null) => true,
            Some(Value::String(s)) => s == "auto",
            _ => false,
        };
        if truthy(cfg_get(cfg, "gateway"))
            || api_base.trim_end_matches('/') != Self::API_BASE
            || !auth_ok
            || truthy(cfg_get(cfg, "request_extra"))
            || truthy(cfg_get(cfg, "max_output_tokens"))
        {
            return Err(HttpStatusError {
                status: 400,
                body: "Copilot uses the official SDK sign-in; custom endpoints, authentication \
                       modes, request_extra and max_output_tokens are not supported."
                    .to_string(),
                retry_after: None,
            });
        }
        Ok(())
    }

    /// The `call` body `Copilot.send` hands the bridge (and `agent.sending` records).
    pub fn request_body(agent: &Agent) -> Value {
        let projected = agent.request_items();
        json!({
            "model": cfg_get(&agent.cfg, "model").cloned().unwrap_or(Value::Null),
            "prompt": agent.prompt,
            "items": imagefiles::outgoing(&projected, COPILOT, &agent.h).into_owned(),
            "tools": agent.tools,
            "effort": cfg_get(&agent.cfg, "reasoning_effort").cloned().unwrap_or(Value::Null),
        })
    }

    /// A bridge notification as the (event, data) pair for `agent._on_stream`, or None when it carries no event.
    pub fn notify(message: &Value) -> Option<(String, Value)> {
        let event = get(message, "event").filter(|v| truthy(Some(v)))?;
        let data = get(message, "data")
            .cloned()
            .filter(|v| truthy(Some(v)))
            .unwrap_or_else(|| json!({}));
        Some((py_str(Some(event)), data))
    }

    /// Apply a measured Copilot prompt window from meta (`Copilot.apply_window`,
    /// upstream 25f2c75): `context_window` becomes the measured limit, capped by
    /// the configured ceiling. The ceiling is only re-read when (model, window)
    /// changes, so a previous measurement never becomes a permanent ceiling if
    /// the active tier later reports a larger window.
    pub fn apply_window(agent: &mut Agent) {
        let model = cfg_get(&agent.cfg, "model").cloned().unwrap_or(Value::Null);
        let Some(sample) = agent.meta.get("copilot_window").and_then(Value::as_object) else {
            return;
        };
        if sample.get("model") != Some(&model) {
            return;
        }
        let Some(limit) = sample
            .get("limit")
            .and_then(Value::as_i64)
            .filter(|v| *v > 0)
        else {
            return;
        };
        let current = cfg_get(&agent.cfg, "context_window").cloned();
        if agent.copilot_applied.as_ref() != Some(&(model.clone(), current.clone())) {
            agent.copilot_ceiling = match &current {
                // int(configured) unless bool; unparseable counts as no ceiling.
                Some(Value::Number(n)) => n
                    .as_i64()
                    .or_else(|| n.as_f64().map(|f| f as i64))
                    .unwrap_or(0),
                Some(Value::String(s)) => s.trim().parse::<i64>().unwrap_or(0),
                _ => 0,
            };
        }
        let window = if agent.copilot_ceiling > 0 {
            limit.min(agent.copilot_ceiling)
        } else {
            limit
        };
        agent.cfg.insert("context_window".into(), json!(window));
        agent.copilot_applied = Some((model, Some(json!(window))));
    }

    /// Close the SDK adapter subprocess, if one was started (`Copilot.close`).
    pub fn close(agent: &Agent) {
        if let Some(bridge) = &agent.copilot_bridge {
            bridge.close();
        }
    }

    /// One model call through the SDK adapter (`Copilot.send`): the editable transcript goes
    /// over as a `call` operation, notifications stream back as Responses events, and the
    /// result is the reply record. The bridge request itself is blocking stdio, so it runs
    /// on a blocking thread; notifications cross to this task over a channel, and the
    /// cancel token is the request's abort check, as `_check_cancel` was in Python.
    pub async fn send(
        agent: &mut Agent,
        ctx: &mut SendCtx<'_>,
        _token: Option<&str>,
        _kind: &str,
    ) -> Result<Value> {
        Self::validate(&agent.cfg)?;
        let body = Self::request_body(agent);
        ctx.sending(&body, "items", None);
        agent.last_transport = "copilot-sdk".to_string();
        let bridge = agent
            .copilot_bridge
            .get_or_insert_with(crate::copilot::Bridge::new)
            .clone();
        let timeout = response_timeout(&agent.cfg);
        let cancel = ctx.cancel.clone();
        let data = body.as_object().cloned().unwrap_or_default();
        let (notify_tx, mut notify_rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
        let request = tokio::task::spawn_blocking(move || {
            bridge.request(
                "call",
                Some(&data),
                timeout,
                &mut |message| {
                    let _ = notify_tx.send(message.clone());
                },
                &mut || {
                    if cancel.is_cancelled() {
                        Err(crate::copilot::BridgeError::Aborted)
                    } else {
                        Ok(())
                    }
                },
            )
        });
        tokio::pin!(request);
        let apply = |agent: &mut Agent, ctx: &mut SendCtx<'_>, message: &Value| {
            if let Some((event, data)) = Self::notify(message) {
                agent.response_started = true;
                if let Some(listener) = ctx.on_stream.as_deref_mut() {
                    listener(&event, &data);
                }
            }
        };
        let joined = loop {
            tokio::select! {
                biased;
                message = notify_rx.recv() => match message {
                    Some(message) => apply(agent, ctx, &message),
                    // The notify closure is gone, so the request has finished.
                    None => break request.await,
                },
                done = &mut request => break done,
            }
        };
        while let Ok(message) = notify_rx.try_recv() {
            apply(agent, ctx, &message);
        }
        match joined {
            Ok(Ok(result)) => {
                // The bridge reports the active prompt window (and, for
                // account(), the imported context size) alongside the reply;
                // only a positive int for the model still configured counts
                // as a measurement (upstream 25f2c75).
                if let Some(limit) = result
                    .get("_provider_context_window")
                    .and_then(Value::as_i64)
                    .filter(|v| *v > 0)
                {
                    let model = body.get("model").cloned().unwrap_or(Value::Null);
                    if cfg_get(&agent.cfg, "model").cloned().unwrap_or(Value::Null) == model {
                        agent.meta.insert(
                            "copilot_window".into(),
                            json!({"model": model, "limit": limit}),
                        );
                        Self::apply_window(agent);
                    }
                }
                Ok(result)
            }
            Ok(Err(crate::copilot::BridgeError::Aborted)) => Err(ProviderError::Cancelled),
            Ok(Err(crate::copilot::BridgeError::Copilot(e))) => {
                // Python re-checked cancellation before surfacing the adapter error.
                if ctx.cancel.is_cancelled() {
                    Err(ProviderError::Cancelled)
                } else {
                    Err(HttpStatusError {
                        status: e.status,
                        body: e.message,
                        retry_after: None,
                    }
                    .into())
                }
            }
            Err(join) => Err(ProviderError::Other(format!(
                "Copilot adapter task failed ({join})"
            ))),
        }
    }
}

// ---- switching APIs mid-session (/model across Responses, Anthropic Messages and Chat Completions) ------------- //

pub const FORMAT_NAMES: &[(&str, &str)] = &[
    (RESPONSES, "OpenAI Responses"),
    (ANTHROPIC, "Anthropic Messages"),
    (CHAT, "Chat Completions"),
];

pub fn format_name(name: &str) -> Option<&'static str> {
    FORMAT_NAMES
        .iter()
        .find(|(k, _)| *k == name)
        .map(|(_, v)| *v)
}

pub const OTHER_URL_IMAGE: &str =
    "[harness] an image that was not inline data was left out when the transcript changed format";

/// Anthropic rejects tool_use IDs outside `^[a-zA-Z0-9_-]{1,64}$` (Responses IDs may have `|` or >64 chars).
pub fn anthropic_id(raw: Option<&Value>, mapping: &mut HashMap<String, String>) -> String {
    use sha2::Digest;
    let s = py_str(raw);
    if let Some(mapped) = mapping.get(&s) {
        return mapped.clone();
    }
    let valid = !s.is_empty()
        && s.len() <= 64
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if valid && !mapping.values().any(|v| v == &s) {
        mapping.insert(s.clone(), s.clone());
        return s;
    }
    let stem: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let stem = stem.trim_matches('_');
    let stem = if stem.is_empty() { "call" } else { stem };
    let digest = format!("{:x}", sha2::Sha256::digest(s.as_bytes()));
    let cand: String = format!("{stem}_{}", &digest[..12])
        .chars()
        .take(64)
        .collect();
    mapping.insert(s, cand.clone());
    cand
}

pub fn anthropic_parts(content: Option<&Value>) -> Vec<Value> {
    match content {
        Some(Value::String(s)) => {
            if s.is_empty() {
                Vec::new()
            } else {
                vec![json!({"type": "text", "text": s})]
            }
        }
        Some(Value::Array(parts)) => {
            let mut out = Vec::new();
            for p in parts {
                match get_str(p, "type") {
                    Some("input_text" | "output_text" | "text") if truthy(get(p, "text")) => {
                        out.push(json!({"type": "text",
                                        "text": get(p, "text").cloned().unwrap()}));
                    }
                    Some("refusal") if truthy(get(p, "refusal")) => {
                        out.push(json!({"type": "text",
                                        "text": get(p, "refusal").cloned().unwrap()}));
                    }
                    Some("input_image" | "image_url") => {
                        let raw_url = get(p, "image_url");
                        let url = match raw_url {
                            Some(Value::Object(_)) => py_str(raw_url.and_then(|u| get(u, "url"))),
                            _ => py_str(raw_url),
                        };
                        if url.starts_with(imagefiles::PREFIX) {
                            out.push(json!({
                                "type": "image",
                                "source": {"type": "url", "url": url},
                            }));
                            continue;
                        }
                        out.push(match data_url(&url) {
                            Some((media, data)) => json!({
                                "type": "image",
                                "source": {"type": "base64", "media_type": media, "data": data},
                            }),
                            None => json!({"type": "text", "text": OTHER_URL_IMAGE}),
                        });
                    }
                    _ => {}
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

/// A Responses transcript as Messages API messages. Encrypted reasoning only works for the model that wrote it,
/// so it is left out; calls and their outputs become tool_use / tool_result blocks with valid IDs.
pub fn to_anthropic(items: &[Value]) -> Vec<Value> {
    fn push(out: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
        if blocks.is_empty() {
            return;
        }
        if role == "assistant"
            && out
                .last()
                .is_some_and(|m| get_str(m, "role") == Some("assistant"))
        {
            if let Some(Value::Array(content)) = out
                .last_mut()
                .and_then(|m| m.as_object_mut())
                .and_then(|o| o.get_mut("content"))
            {
                content.extend(blocks);
            }
        } else {
            out.push(json!({"role": role, "content": blocks}));
        }
    }
    let mut out: Vec<Value> = Vec::new();
    let mut id_map: HashMap<String, String> = HashMap::new();
    for it in items {
        match (get_str(it, "type"), get_str(it, "role")) {
            (Some("function_call"), _) => {
                let arguments = match get(it, "arguments").filter(|v| truthy(Some(v))) {
                    Some(Value::String(s)) => s.clone(),
                    Some(v) => py_str(Some(v)),
                    None => "{}".to_string(),
                };
                let input: Value = serde_json::from_str(&arguments).unwrap_or_else(|_| json!({}));
                push(
                    &mut out,
                    "assistant",
                    vec![json!({
                        "type": "tool_use",
                        "id": anthropic_id(get(it, "call_id"), &mut id_map),
                        "name": get(it, "name").cloned().unwrap_or(Value::Null),
                        "input": if input.is_object() { input } else { json!({}) },
                    })],
                );
            }
            (Some("function_call_output"), _) => {
                let content = match get(it, "output") {
                    Some(Value::String(s)) => json!(s),
                    other => {
                        let parts = anthropic_parts(other);
                        if parts.is_empty() {
                            json!("")
                        } else {
                            Value::Array(parts)
                        }
                    }
                };
                push(
                    &mut out,
                    "user",
                    vec![json!({
                        "type": "tool_result",
                        "tool_use_id": anthropic_id(get(it, "call_id"), &mut id_map),
                        "content": content,
                    })],
                );
            }
            (Some("reasoning"), _) => continue,
            (_, Some(role @ ("developer" | "system"))) => {
                let _ = role;
                out.push(json!({"role": "system", "content": plain(get(it, "content"))}));
            }
            (_, Some(role @ ("user" | "assistant"))) => {
                push(&mut out, role, anthropic_parts(get(it, "content")));
            }
            _ => {}
        }
    }
    out
}

pub fn responses_parts(blocks: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for b in blocks {
        match get_str(b, "type") {
            Some("text" | "input_text" | "output_text") if truthy(get(b, "text")) => {
                out.push(json!({"type": "input_text",
                                "text": get(b, "text").cloned().unwrap()}));
            }
            Some("image") => {
                let src = get(b, "source").cloned().unwrap_or_else(|| json!({}));
                if get_str(&src, "type") == Some("url")
                    && get_str(&src, "url").is_some_and(|u| u.starts_with(imagefiles::PREFIX))
                {
                    out.push(json!({
                        "type": "input_image",
                        "image_url": get(&src, "url").cloned().unwrap(),
                    }));
                } else if get_str(&src, "type") == Some("base64") {
                    out.push(json!({
                        "type": "input_image",
                        "image_url": format!(
                            "data:{};base64,{}",
                            py_str(get(&src, "media_type")),
                            py_str(get(&src, "data"))
                        ),
                    }));
                } else {
                    out.push(json!({"type": "input_text", "text": OTHER_URL_IMAGE}));
                }
            }
            Some("image_url") => {
                let raw_url = get(b, "image_url");
                let url = match raw_url {
                    Some(Value::Object(_)) => raw_url.and_then(|u| get(u, "url")).cloned(),
                    other => other.cloned(),
                };
                if truthy(url.as_ref()) {
                    out.push(json!({"type": "input_image",
                                    "image_url": py_str(url.as_ref())}));
                }
            }
            Some("input_image") if truthy(get(b, "image_url")) => {
                out.push(json!({"type": "input_image",
                                "image_url": py_str(get(b, "image_url"))}));
            }
            _ => {}
        }
    }
    out
}

/// A Messages API transcript as Responses items. Thinking blocks only verify for the model that wrote them, so
/// they are left out; an image inside a tool result follows the output as a user message.
pub fn to_responses(items: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for it in items {
        let (role, c) = (get_str(it, "role"), get(it, "content"));
        if role == Some("system") {
            out.push(json!({"type": "message", "role": "developer",
                            "content": [{"type": "input_text", "text": plain(c)}]}));
            continue;
        }
        let blocks: Vec<Value> = match c {
            Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
            Some(Value::Array(a)) => a.iter().filter(|b| b.is_object()).cloned().collect(),
            _ => Vec::new(),
        };
        match role {
            Some("assistant") => {
                let mut texts: Vec<Value> = Vec::new();
                for b in &blocks {
                    if get_str(b, "type") == Some("text") && truthy(get(b, "text")) {
                        texts.push(json!({"type": "output_text",
                                          "text": get(b, "text").cloned().unwrap()}));
                    } else if get_str(b, "type") == Some("tool_use") {
                        if !texts.is_empty() {
                            out.push(json!({"type": "message", "role": "assistant",
                                            "content": std::mem::take(&mut texts)}));
                        }
                        let input = get(b, "input")
                            .cloned()
                            .filter(|v| truthy(Some(v)))
                            .unwrap_or_else(|| json!({}));
                        out.push(json!({
                            "type": "function_call",
                            "call_id": get(b, "id").cloned().unwrap_or(Value::Null),
                            "name": get(b, "name").cloned().unwrap_or(Value::Null),
                            "arguments": py_json_dumps(&input),
                        }));
                    }
                }
                if !texts.is_empty() {
                    out.push(json!({"type": "message", "role": "assistant", "content": texts}));
                }
            }
            Some("user") => {
                let mut parts: Vec<Value> = Vec::new();
                for b in &blocks {
                    if get_str(b, "type") == Some("tool_result") {
                        let rc = get(b, "content");
                        let sub = match rc {
                            Some(Value::Array(a)) => responses_parts(a),
                            _ => Vec::new(),
                        };
                        let text = match rc {
                            Some(Value::Array(_)) => plain(rc),
                            _ => py_str(rc),
                        };
                        out.push(json!({
                            "type": "function_call_output",
                            "call_id": get(b, "tool_use_id").cloned().unwrap_or(Value::Null),
                            "output": text,
                        }));
                        let images: Vec<Value> = sub
                            .into_iter()
                            .filter(|p| get_str(p, "type") == Some("input_image"))
                            .collect();
                        if !images.is_empty() {
                            out.push(json!({"type": "message", "role": "user",
                                            "content": images}));
                        }
                    } else {
                        parts.extend(responses_parts(std::slice::from_ref(b)));
                    }
                }
                if !parts.is_empty() {
                    out.push(json!({"type": "message", "role": "user", "content": parts}));
                }
            }
            _ => {}
        }
    }
    out
}

/// A Responses transcript as Chat Completions messages. Encrypted reasoning is dropped.
pub fn responses_to_chat(items: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for it in items {
        match (get_str(it, "type"), get_str(it, "role")) {
            (Some("reasoning"), _) => continue,
            (Some("function_call"), _) => {
                let call = json!({
                    "id": get(it, "call_id").cloned().unwrap_or(Value::Null),
                    "type": "function",
                    "function": {
                        "name": get(it, "name").cloned()
                            .filter(|v| truthy(Some(v))).unwrap_or_else(|| json!("")),
                        "arguments": get(it, "arguments").cloned()
                            .filter(|v| truthy(Some(v))).unwrap_or_else(|| json!("{}")),
                    },
                });
                if out
                    .last()
                    .is_some_and(|m| get_str(m, "role") == Some("assistant"))
                {
                    let last = out.last_mut().unwrap();
                    if let Some(o) = last.as_object_mut() {
                        match o.get_mut("tool_calls") {
                            Some(Value::Array(calls)) => calls.push(call),
                            _ => {
                                o.insert("tool_calls".into(), Value::Array(vec![call]));
                            }
                        }
                    }
                } else {
                    out.push(json!({"role": "assistant", "content": "", "tool_calls": [call]}));
                }
            }
            (Some("function_call_output"), _) => {
                let content = match get(it, "output") {
                    Some(Value::String(s)) => json!(s),
                    other => json!(plain(other)),
                };
                out.push(json!({
                    "role": "tool",
                    "tool_call_id": get(it, "call_id").cloned().unwrap_or(Value::Null),
                    "content": content,
                }));
            }
            (_, Some("developer" | "system")) => {
                out.push(Chat::note(&plain(get(it, "content"))));
            }
            (_, Some("user")) => match get(it, "content") {
                Some(Value::String(s)) => out.push(json!({"role": "user", "content": s})),
                Some(Value::Array(c)) => out.push(Chat::user(&responses_parts(c))),
                _ => out.push(Chat::user(&responses_parts(&[]))),
            },
            (_, Some("assistant")) => {
                let text = plain(get(it, "content"));
                if !text.is_empty() {
                    let merge = out.last().is_some_and(|m| {
                        get_str(m, "role") == Some("assistant") && !truthy(get(m, "tool_calls"))
                    });
                    if merge {
                        let last = out.last_mut().unwrap();
                        let joined = format!("{}{}", py_str(get(last, "content")), text);
                        if let Some(o) = last.as_object_mut() {
                            o.insert("content".into(), json!(joined));
                        }
                    } else {
                        out.push(json!({"role": "assistant", "content": text}));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// A Chat Completions transcript as Responses items. Vendor-specific reasoning fields are left out.
pub fn chat_to_responses(items: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for it in items {
        let c = get(it, "content");
        match get_str(it, "role") {
            Some("system" | "developer") => {
                out.push(json!({"type": "message", "role": "developer",
                                "content": [{"type": "input_text", "text": plain(c)}]}));
            }
            Some("user") => {
                let parts = match c {
                    Some(Value::String(s)) => vec![json!({"type": "input_text", "text": s})],
                    Some(Value::Array(a)) => responses_parts(a),
                    _ => Vec::new(),
                };
                if !parts.is_empty() {
                    out.push(json!({"type": "message", "role": "user", "content": parts}));
                }
            }
            Some("assistant") => {
                let text = plain(c);
                if !text.is_empty() {
                    out.push(json!({"type": "message", "role": "assistant",
                                    "content": [{"type": "output_text", "text": text}]}));
                }
                if let Some(Value::Array(calls)) = get(it, "tool_calls") {
                    for tc in calls {
                        let function = get(tc, "function").cloned().unwrap_or_else(|| json!({}));
                        out.push(json!({
                            "type": "function_call",
                            "call_id": get(tc, "id").cloned().unwrap_or(Value::Null),
                            "name": get(&function, "name").cloned().unwrap_or(Value::Null),
                            "arguments": get(&function, "arguments").cloned()
                                .filter(|v| truthy(Some(v))).unwrap_or_else(|| json!("{}")),
                        }));
                    }
                }
            }
            Some("tool") => {
                let output = match c {
                    Some(Value::String(s)) => json!(s),
                    other => json!(plain(other)),
                };
                out.push(json!({
                    "type": "function_call_output",
                    "call_id": get(it, "tool_call_id").cloned().unwrap_or(Value::Null),
                    "output": output,
                }));
            }
            _ => {}
        }
    }
    out
}

/// *items* in the transcript format of *dst*, or None when *src* or *dst* is unknown.
pub fn convert(items: &[Value], src: &str, dst: &str) -> Option<Vec<Value>> {
    if src == dst && matches!(src, RESPONSES | CHAT | ANTHROPIC | COPILOT) {
        return Some(items.to_vec());
    }
    let to_resp: fn(&[Value]) -> Vec<Value> = match src {
        RESPONSES => |x| x.to_vec(),
        ANTHROPIC => to_responses,
        CHAT | COPILOT => chat_to_responses,
        _ => return None,
    };
    let from_resp: fn(&[Value]) -> Vec<Value> = match dst {
        RESPONSES => |x| x.to_vec(),
        ANTHROPIC => to_anthropic,
        CHAT | COPILOT => responses_to_chat,
        _ => return None,
    };
    Some(from_resp(&to_resp(items)))
}

// ---- network send layer ----------------------------------------------------------------------------------------- //
// `_post`, `_StallWatch` and the three `send` methods. Python's socket tracker existed so cancel() could cut a
// socket blocked in connect/handshake/recv; here the cancel token races every await and dropping the future
// cuts the socket, which is the same cut. The stall watch is a deadline in the read loop instead of a thread
// that aborts the socket: keep-alives reset the silent-socket (idle) deadline but not the reply-data one.

/// A steer into a running WebSocket response (`agent._steer`): true when the message was taken
/// (queued for the wire, or held until the response has an id), false when it stays in the inbox.
pub type SteerFn = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// The agent integration points a send needs, as closures the agent port supplies (agent.py):
/// `_on_stream` (every streamed event, in Responses event names), `_check_cancel` (raise
/// Cancelled if the turn was stopped; the token is checked too), `sending` (the call trace
/// records the request exactly as it goes out, with Claude cache points), `fallback_http`
/// (log/observe the WebSocket fallback; `agent.ws_off` is set by the send itself), `account`
/// (count an earlier response of a steered chain), and the `_steer` registration. A shared
/// reqwest client may be supplied for connection pooling; by default each call builds its own,
/// as Python built a fresh opener / SDK client per call.
pub type OnStream<'a> = &'a mut (dyn FnMut(&str, &Value) + Send);
pub type CheckCancel<'a> = &'a mut (dyn FnMut() -> Result<()> + Send);
pub type Sending<'a> = &'a mut (dyn FnMut(&Value, &str, Option<&[usize]>) + Send);
pub type FallbackHttp<'a> = &'a mut (dyn FnMut(&str) + Send);
pub type Account<'a> = &'a mut (dyn FnMut(&Value) + Send);
pub type SetSteer<'a> = &'a mut (dyn FnMut(Option<SteerFn>) + Send);

pub struct SendCtx<'a> {
    pub cancel: CancellationToken,
    pub on_stream: Option<OnStream<'a>>,
    pub check_cancel: Option<CheckCancel<'a>>,
    pub sending: Option<Sending<'a>>,
    pub fallback_http: Option<FallbackHttp<'a>>,
    pub account: Option<Account<'a>>,
    pub set_steer: Option<SetSteer<'a>>,
    pub client: Option<reqwest::Client>,
}

impl Default for SendCtx<'_> {
    fn default() -> Self {
        Self {
            cancel: CancellationToken::new(),
            on_stream: None,
            check_cancel: None,
            sending: None,
            fallback_http: None,
            account: None,
            set_steer: None,
            client: None,
        }
    }
}

impl SendCtx<'_> {
    fn listener(&mut self) -> Listener<'_> {
        match self.on_stream.as_deref_mut() {
            Some(listener) => Some(listener as &mut dyn FnMut(&str, &Value)),
            None => None,
        }
    }

    /// `agent._check_cancel()`: Cancelled when the turn was stopped.
    pub fn check(&mut self) -> Result<()> {
        if self.cancel.is_cancelled() {
            return Err(ProviderError::Cancelled);
        }
        match self.check_cancel.as_deref_mut() {
            Some(check) => check(),
            None => Ok(()),
        }
    }

    fn sending(&mut self, body: &Value, key: &str, cache_points: Option<&[usize]>) {
        if let Some(sending) = self.sending.as_deref_mut() {
            sending(body, key, cache_points);
        }
    }

    fn fallback_http(&mut self, detail: &str) {
        if let Some(fallback) = self.fallback_http.as_deref_mut() {
            fallback(detail);
        }
    }

    fn account(&mut self, resp: &Value) {
        if let Some(account) = self.account.as_deref_mut() {
            account(resp);
        }
    }

    fn set_steer(&mut self, steer: Option<SteerFn>) {
        if let Some(set_steer) = self.set_steer.as_deref_mut() {
            set_steer(steer);
        }
    }
}

/// Python `f"{value:g}"` for the stall message (1200, 1.2, 0.3).
fn py_g(value: f64) -> String {
    if value == value.trunc() && value.abs() < 1e16 {
        format!("{}", value as i64)
    } else {
        let text = format!("{value:.6}");
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn stalled(limit: f64) -> ProviderError {
    ProviderError::StreamStalled(format!(
        "only keep-alives and no reply data for {} s",
        py_g(limit)
    ))
}

/// Whether an SSE line counts as reply data for the stall watch: a `data:` line of anything but
/// a ping or keepalive event (`_KEEPALIVE_DATA`). Comments, `event:`/`retry:` lines and ping
/// data do not reset the watch.
pub fn is_reply_data(line: &[u8]) -> bool {
    let Some(rest) = line.strip_prefix(b"data:") else {
        return false;
    };
    let rest = trim_ascii_start(rest);
    let Some(rest) = rest.strip_prefix(b"{") else {
        return true;
    };
    let rest = trim_ascii_start(rest);
    let Some(rest) = rest.strip_prefix(b"\"type\"") else {
        return true;
    };
    let rest = trim_ascii_start(rest);
    let Some(rest) = rest.strip_prefix(b":") else {
        return true;
    };
    let rest = trim_ascii_start(rest);
    !rest.starts_with(b"\"ping\"") && !rest.starts_with(b"\"keepalive\"")
}

fn trim_ascii_start(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c))
        .unwrap_or(bytes.len());
    &bytes[start..]
}

/// A line-fed stream assembler for `post`: `feed` returns Some once the call is decided (final
/// event or a reported failure), `finish` is the end-of-stream verdict.
pub trait LineSink: Send {
    fn feed(&mut self, line: &[u8], ctx: &mut SendCtx<'_>) -> Option<Result<Value>>;
    fn finish(&mut self, ctx: &mut SendCtx<'_>) -> Result<Value>;
}

impl LineSink for ResponsesStream {
    fn feed(&mut self, line: &[u8], ctx: &mut SendCtx<'_>) -> Option<Result<Value>> {
        if ctx.cancel.is_cancelled() {
            return Some(Err(ProviderError::Cancelled));
        }
        self.feed_line(line, ctx.listener())
    }
    fn finish(&mut self, ctx: &mut SendCtx<'_>) -> Result<Value> {
        self.finish(ctx.listener())
    }
}

/// Assemble a streamed Chat Completions call, line by line (`Chat.read_stream` in Python).
#[derive(Debug, Default)]
pub struct ChatStream {
    decoder: SseDecoder,
    content: String,
    reasoning: String,
    model: Value,
    finish: Option<String>,
    reasoning_details: Vec<Value>,
    calls: BTreeMap<i64, Value>,
    usage: Value,
    done: bool,
    started_reasoning: bool,
    refused: bool,
}

impl ChatStream {
    pub fn new() -> Self {
        Self {
            model: Value::Null,
            usage: json!({}),
            ..Self::default()
        }
    }

    /// Some(Ok) when `[DONE]` ended the stream (call `finish` for the response), Some(Err) on a
    /// reported failure, None while more chunks may come.
    pub fn feed_line(&mut self, line: &[u8], listener: Listener<'_>) -> Option<Result<()>> {
        let (_event, data) = self.decoder.feed_line(line)?;
        self.event_data(&data, listener)
    }

    fn event_data(&mut self, data: &str, mut listener: Listener<'_>) -> Option<Result<()>> {
        if data.trim() == "[DONE]" {
            self.done = true;
            return Some(Ok(()));
        }
        let chunk = serde_json::from_str::<Value>(data).ok()?;
        if truthy(get(&chunk, "error")) {
            let err = match get(&chunk, "error") {
                Some(Value::Object(_)) => get(&chunk, "error").cloned().unwrap(),
                other => json!({"message": py_str(other)}),
            };
            let code = get_str(&err, "code")
                .or_else(|| get_str(&err, "type"))
                .map(str::to_string);
            return Some(Err(StreamFailure::new(
                code,
                py_json_dumps(&json!({"error": err})),
                None,
            )
            .into()));
        }
        if truthy(get(&chunk, "model")) {
            self.model = get(&chunk, "model").cloned().unwrap();
        }
        if truthy(get(&chunk, "usage")) {
            self.usage = get(&chunk, "usage").cloned().unwrap();
        }
        let choices = match get(&chunk, "choices") {
            Some(Value::Array(c)) => c.clone(),
            _ => Vec::new(),
        };
        for choice in &choices {
            let delta = get(choice, "delta").cloned().unwrap_or_else(|| json!({}));
            self.refused = self.refused || truthy(get(&delta, "refusal"));
            if truthy(get(&delta, "reasoning_details")) {
                merge_stream_list(
                    &mut self.reasoning_details,
                    get(&delta, "reasoning_details"),
                );
            }
            let piece = if truthy(get(&delta, "reasoning_content")) {
                get(&delta, "reasoning_content")
            } else {
                get(&delta, "reasoning")
            };
            if let Some(piece) = piece.and_then(Value::as_str).filter(|p| !p.is_empty()) {
                if !self.started_reasoning {
                    self.started_reasoning = true;
                    emit(
                        &mut listener,
                        "response.reasoning_summary_part.added",
                        json!({}),
                    );
                }
                self.reasoning.push_str(piece);
                emit(
                    &mut listener,
                    "response.reasoning_summary_text.delta",
                    json!({"delta": piece}),
                );
            }
            if let Some(piece) = get_str(&delta, "content").filter(|c| !c.is_empty()) {
                self.content.push_str(piece);
                emit(
                    &mut listener,
                    "response.output_text.delta",
                    json!({"delta": piece}),
                );
            }
            let tool_calls = match get(&delta, "tool_calls") {
                Some(Value::Array(t)) => t.clone(),
                _ => Vec::new(),
            };
            for tc in &tool_calls {
                let index = py_int(get(tc, "index"), self.calls.len() as i64);
                let slot = self.calls.entry(index).or_insert_with(|| {
                    json!({"id": null, "type": "function",
                           "function": {"name": "", "arguments": ""}})
                });
                if truthy(get(tc, "id")) {
                    slot["id"] = get(tc, "id").cloned().unwrap();
                }
                let function = get(tc, "function").cloned().unwrap_or_else(|| json!({}));
                for field in ["name", "arguments"] {
                    let add = get_str(&function, field).unwrap_or("");
                    let current = get(&slot["function"], field)
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    slot["function"][field] = json!(format!("{current}{add}"));
                }
                // Keep vendor tool-call fields (e.g. Gemini `extra_content.google.thought_signature`).
                if let Some(tc_obj) = tc.as_object() {
                    for (k, v) in tc_obj {
                        if ["index", "id", "type", "function"].contains(&k.as_str()) || v.is_null()
                        {
                            continue;
                        }
                        if v.is_object() && slot.get(k).is_some_and(Value::is_object) {
                            let mut merged = slot[k].as_object().unwrap().clone();
                            for (mk, mv) in v.as_object().unwrap() {
                                merged.insert(mk.clone(), mv.clone());
                            }
                            slot[k] = Value::Object(merged);
                        } else {
                            slot[k] = v.clone();
                        }
                    }
                }
            }
            if truthy(get(choice, "finish_reason")) {
                self.finish = get_str(choice, "finish_reason").map(str::to_string);
            }
        }
        None
    }

    pub fn finish(&mut self, mut listener: Listener<'_>) -> Result<Value> {
        if !self.done {
            // A pending event at end of stream still counts.
            if let Some((_event, data)) = self.decoder.finish() {
                if let Some(result) = self.event_data(&data, reborrow(&mut listener)) {
                    result?;
                }
            }
        }
        if !self.done && self.finish.is_none() {
            return Err(ProviderError::StreamInterrupted(
                "the stream ended before its final chunk".into(),
            ));
        }
        if self.started_reasoning {
            emit(
                &mut listener,
                "response.reasoning_summary_part.done",
                json!({}),
            );
        }
        emit(&mut listener, "response.output_item.done", json!({}));
        emit(&mut listener, "response.completed", json!({}));
        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        msg.insert(
            "content".into(),
            if !self.content.is_empty() {
                json!(self.content)
            } else if !self.calls.is_empty() {
                json!("")
            } else {
                Value::Null
            },
        );
        if !self.calls.is_empty() {
            let calls = std::mem::take(&mut self.calls);
            let tool_calls: Vec<Value> = calls
                .into_values()
                .enumerate()
                .map(|(n, mut c)| {
                    if !truthy(get(&c, "id")) {
                        c["id"] = json!(format!("call_{n}"));
                    }
                    c
                })
                .collect();
            msg.insert("tool_calls".into(), Value::Array(tool_calls));
        }
        if !self.reasoning.is_empty() {
            msg.insert("reasoning_content".into(), json!(self.reasoning));
        }
        if !self.reasoning_details.is_empty() {
            msg.insert(
                "reasoning_details".into(),
                Value::Array(std::mem::take(&mut self.reasoning_details)),
            );
        }
        let finish = self.finish.as_deref();
        Ok(json!({
            "output": Value::Object(msg),
            "usage": Chat::usage(&self.usage),
            "model": self.model,
            "status": if finish == Some("length") { "incomplete" } else { "completed" },
            "refusal": if self.refused || finish == Some("content_filter") {
                json!({"type": "refusal"})
            } else {
                Value::Null
            },
            "incomplete_details": if finish == Some("length") {
                json!({"reason": "length"})
            } else {
                Value::Null
            },
        }))
    }
}

fn emit(listener: &mut Listener<'_>, kind: &str, payload: Value) {
    if let Some(listener) = listener.as_deref_mut() {
        listener(kind, &payload);
    }
}

impl LineSink for ChatStream {
    fn feed(&mut self, line: &[u8], ctx: &mut SendCtx<'_>) -> Option<Result<Value>> {
        if ctx.cancel.is_cancelled() {
            return Some(Err(ProviderError::Cancelled));
        }
        match self.feed_line(line, ctx.listener()) {
            Some(Ok(())) => Some(self.finish(ctx.listener())),
            Some(Err(e)) => Some(Err(e)),
            None => None,
        }
    }
    fn finish(&mut self, ctx: &mut SendCtx<'_>) -> Result<Value> {
        self.finish(ctx.listener())
    }
}

/// Assemble a streamed Anthropic Messages call the way the SDK's stream accumulation did, line
/// by line, relaying each event to the listener in Responses event names. A message with no
/// stop reason at end of stream is not a reply (`Anthropic::from_json` says so).
#[derive(Debug, Default)]
pub struct AnthropicStream {
    decoder: SseDecoder,
    message: Map<String, Value>,
    blocks: Vec<Value>,
    partial_json: HashMap<i64, String>,
    kinds: HashMap<i64, String>,
}

impl AnthropicStream {
    pub fn new() -> Self {
        Self::default()
    }

    fn block_mut(&mut self, index: i64) -> &mut Value {
        let index = index.max(0) as usize;
        if self.blocks.len() <= index {
            self.blocks.resize(index + 1, json!({}));
        }
        &mut self.blocks[index]
    }

    fn event(&mut self, data: &str, ctx: &mut SendCtx<'_>) -> Option<Result<Value>> {
        let event = serde_json::from_str::<Value>(data).ok()?;
        // `_on_stream` checks the cancel for the events the display consumes and `relay` checks
        // it for the rest; checking once per event is the same point.
        if let Err(e) = ctx.check() {
            return Some(Err(e));
        }
        Anthropic::relay(&event, &mut self.kinds, ctx.listener(), &mut || {});
        match get_str(&event, "type").unwrap_or("") {
            "message_start" => {
                if let Some(Value::Object(message)) = get(&event, "message") {
                    self.message = message.clone();
                }
            }
            "content_block_start" => {
                let index = py_int(get(&event, "index"), 0);
                let block = get(&event, "content_block").cloned().unwrap_or(json!({}));
                *self.block_mut(index) = block;
            }
            "content_block_delta" => {
                let index = py_int(get(&event, "index"), 0);
                let delta = get(&event, "delta").cloned().unwrap_or(json!({}));
                match get_str(&delta, "type").unwrap_or("") {
                    "text_delta" => append_block_field(
                        self.block_mut(index),
                        "text",
                        get_str(&delta, "text").unwrap_or(""),
                    ),
                    "thinking_delta" => append_block_field(
                        self.block_mut(index),
                        "thinking",
                        get_str(&delta, "thinking").unwrap_or(""),
                    ),
                    "signature_delta" => append_block_field(
                        self.block_mut(index),
                        "signature",
                        get_str(&delta, "signature").unwrap_or(""),
                    ),
                    "input_json_delta" => {
                        self.partial_json
                            .entry(index)
                            .or_default()
                            .push_str(get_str(&delta, "partial_json").unwrap_or(""));
                    }
                    "citations_delta" => {
                        if let Some(citation) = get(&delta, "citation") {
                            let block = self.block_mut(index);
                            if let Some(obj) = block.as_object_mut() {
                                match obj.get_mut("citations") {
                                    Some(Value::Array(citations)) => {
                                        citations.push(citation.clone())
                                    }
                                    _ => {
                                        obj.insert(
                                            "citations".into(),
                                            Value::Array(vec![citation.clone()]),
                                        );
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                let index = py_int(get(&event, "index"), 0);
                if let Some(partial) = self.partial_json.remove(&index) {
                    let input = if partial.trim().is_empty() {
                        json!({})
                    } else {
                        match serde_json::from_str::<Value>(&partial) {
                            Ok(input) => input,
                            Err(e) => return Some(Err(ProviderError::InvalidJson(e.to_string()))),
                        }
                    };
                    if let Some(obj) = self.block_mut(index).as_object_mut() {
                        obj.insert("input".into(), input);
                    }
                }
            }
            "message_delta" => {
                if let Some(Value::Object(delta)) = get(&event, "delta") {
                    for (k, v) in delta {
                        self.message.insert(k.clone(), v.clone());
                    }
                }
                if let Some(Value::Object(usage)) = get(&event, "usage") {
                    let merged = match self.message.get_mut("usage") {
                        Some(Value::Object(existing)) => {
                            for (k, v) in usage {
                                existing.insert(k.clone(), v.clone());
                            }
                            None
                        }
                        _ => Some(Value::Object(usage.clone())),
                    };
                    if let Some(usage) = merged {
                        self.message.insert("usage".into(), usage);
                    }
                }
            }
            "error" => {
                // The SDK raised APIStatusError for a mid-stream error event; the status is the
                // one the error type maps to, the body the event as sent.
                let err = get(&event, "error").cloned().unwrap_or(json!({}));
                let status = match get_str(&err, "type").unwrap_or("") {
                    "invalid_request_error" => 400,
                    "authentication_error" => 401,
                    "permission_error" => 403,
                    "not_found_error" => 404,
                    "request_too_large" => 413,
                    "rate_limit_error" => 429,
                    "overloaded_error" => 529,
                    _ => 500,
                };
                return Some(Err(HttpStatusError {
                    status,
                    body: py_json_dumps(&event),
                    retry_after: None,
                }
                .into()));
            }
            _ => {}
        }
        None
    }
}

fn append_block_field(block: &mut Value, field: &str, piece: &str) {
    if let Some(obj) = block.as_object_mut() {
        let current = obj
            .get(field)
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        obj.insert(field.into(), json!(format!("{current}{piece}")));
    }
}

impl LineSink for AnthropicStream {
    fn feed(&mut self, line: &[u8], ctx: &mut SendCtx<'_>) -> Option<Result<Value>> {
        let (_event, data) = self.decoder.feed_line(line)?;
        self.event(&data, ctx)
    }
    fn finish(&mut self, ctx: &mut SendCtx<'_>) -> Result<Value> {
        if let Some((_event, data)) = self.decoder.finish() {
            if let Some(result) = self.event(&data, ctx) {
                return result;
            }
        }
        let mut data = self.message.clone();
        data.insert("content".into(), Value::Array(self.blocks.clone()));
        Anthropic::from_json(&Value::Object(data))
    }
}

/// What a 3xx from an API endpoint is reported as: configure the final address instead.
const REDIRECT_ERROR: &str =
    "The API returned a redirect. Configure the final API address instead.";

struct PostOptions {
    /// Always read the body as an event stream (Anthropic: the SDK streamed whatever came back).
    force_stream: bool,
    /// Statuses at or above this are an HttpStatusError (redirects included: no route
    /// follows one, so a 3xx is an error like any other).
    http_error_from: u16,
    /// Never go through a proxy (a loopback Anthropic address).
    no_proxy: bool,
}

impl Default for PostOptions {
    fn default() -> Self {
        Self {
            force_stream: false,
            http_error_from: 300,
            no_proxy: false,
        }
    }
}

fn build_client(
    ctx: &SendCtx<'_>,
    options: &PostOptions,
    connect_timeout: Duration,
) -> reqwest::Client {
    if let Some(client) = &ctx.client {
        return client.clone();
    }
    let mut builder = reqwest::Client::builder()
        .user_agent(crate::auth::USER_AGENT)
        .connect_timeout(connect_timeout)
        .redirect(reqwest::redirect::Policy::none());
    if options.no_proxy {
        builder = builder.no_proxy();
    }
    // A builder failure (no TLS backend) has no Python counterpart; fall back to the default.
    builder.build().unwrap_or_else(|_| reqwest::Client::new())
}

/// A reqwest failure as the Python exception it stands in for, with the cause chain kept (the
/// detail, e.g. "Connection refused", lives there) and any URL userinfo redacted.
fn reqwest_error(e: &reqwest::Error) -> ProviderError {
    let mut parts = vec![e.to_string()];
    let mut source = std::error::Error::source(e);
    while let Some(err) = source {
        parts.push(err.to_string());
        source = err.source();
    }
    let message = redact_userinfo(&parts.join(": "));
    if e.is_timeout() {
        ProviderError::Timeout(message)
    } else {
        ProviderError::Connection(message)
    }
}

fn redact_userinfo(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("://") {
        out.push_str(&rest[..i + 3]);
        rest = &rest[i + 3..];
        let end = rest
            .find(|c: char| c == '/' || c.is_whitespace() || c == ')' || c == '"')
            .unwrap_or(rest.len());
        let authority = &rest[..end];
        match authority.rfind('@') {
            Some(at) => {
                out.push_str("***@");
                out.push_str(&authority[at + 1..]);
            }
            None => out.push_str(authority),
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

fn header_pairs(headers: &reqwest::header::HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(name, value)| {
            (
                name.as_str().to_string(),
                value.to_str().unwrap_or("").to_string(),
            )
        })
        .collect()
}

/// POST a JSON body; read a stream when one was asked for, else JSON (`_post`). The stream is
/// fed line by line to *sink* as bytes arrive. A silent socket past `response_timeout` is a
/// Timeout; keep-alives without reply data past `stall_timeout` are StreamStalled; a reported
/// failure keeps its own error, with `retry_after` filled from the response headers when the
/// stream did not carry one. Cancelling the token at any point is Cancelled and cuts the socket.
pub async fn post(
    agent: &mut Agent,
    ctx: &mut SendCtx<'_>,
    url: &str,
    headers: &[(String, String)],
    body: &Value,
    sink: &mut dyn LineSink,
) -> Result<Value> {
    post_with(
        agent,
        ctx,
        url,
        headers,
        body,
        sink,
        &PostOptions::default(),
    )
    .await
}

async fn post_with(
    agent: &mut Agent,
    ctx: &mut SendCtx<'_>,
    url: &str,
    headers: &[(String, String)],
    body: &Value,
    sink: &mut dyn LineSink,
    options: &PostOptions,
) -> Result<Value> {
    ctx.check()?;
    let idle = Duration::from_secs_f64(response_timeout(&agent.cfg));
    let client = build_client(ctx, options, idle);
    let mut request = client.post(url).body(py_json_dumps(body));
    let mut has_user_agent = false;
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("user-agent") {
            has_user_agent = true;
        }
        request = request.header(name.as_str(), value.as_str());
    }
    if !has_user_agent {
        request = request.header("User-Agent", agent.user_agent());
    }
    let send = request.send();
    tokio::pin!(send);
    let mut response = tokio::select! {
        biased;
        _ = ctx.cancel.cancelled() => return Err(ProviderError::Cancelled),
        result = tokio::time::timeout(idle, &mut send) => match result {
            Ok(Ok(response)) => response,
            Ok(Err(e)) => return Err(reqwest_error(&e)),
            Err(_) => return Err(ProviderError::Timeout("timed out".into())),
        },
    };
    let status = response.status().as_u16();
    let response_headers = header_pairs(response.headers());
    if status >= options.http_error_from {
        let mut bytes: Vec<u8> = Vec::new();
        while let Some(chunk) = next_chunk(&mut response, &ctx.cancel, idle).await? {
            bytes.extend_from_slice(&chunk);
        }
        let redirect = (300..400).contains(&status);
        return Err(HttpStatusError {
            status,
            body: if redirect {
                REDIRECT_ERROR.to_string()
            } else {
                String::from_utf8_lossy(&bytes).into_owned()
            },
            retry_after: if redirect {
                None
            } else {
                retry_after(&response_headers)
            },
        }
        .into());
    }
    agent.response_started = true;
    let ctype = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let stream_requested = truthy(get(body, "stream"));
    if options.force_stream
        || ctype.contains("event-stream")
        || (stream_requested && !ctype.contains("json"))
    {
        read_sse(agent, ctx, &mut response, &response_headers, sink).await
    } else {
        let mut bytes: Vec<u8> = Vec::new();
        while let Some(chunk) = next_chunk(&mut response, &ctx.cancel, idle).await? {
            bytes.extend_from_slice(&chunk);
        }
        let text =
            String::from_utf8(bytes).map_err(|e| ProviderError::InvalidJson(e.to_string()))?;
        serde_json::from_str(&text).map_err(|e| ProviderError::InvalidJson(e.to_string()))
    }
}

/// The next body chunk, racing the cancel token and the silent-socket idle limit.
async fn next_chunk(
    response: &mut reqwest::Response,
    cancel: &CancellationToken,
    idle: Duration,
) -> Result<Option<Vec<u8>>> {
    let chunk = response.chunk();
    tokio::pin!(chunk);
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(ProviderError::Cancelled),
        result = tokio::time::timeout(idle, &mut chunk) => match result {
            Ok(Ok(chunk)) => Ok(chunk.map(|c| c.to_vec())),
            Ok(Err(e)) => Err(reqwest_error(&e)),
            Err(_) => Err(ProviderError::Timeout("timed out".into())),
        },
    }
}

async fn read_sse(
    agent: &Agent,
    ctx: &mut SendCtx<'_>,
    response: &mut reqwest::Response,
    response_headers: &[(String, String)],
    sink: &mut dyn LineSink,
) -> Result<Value> {
    let idle_limit = response_timeout(&agent.cfg);
    let stall_limit = stall_timeout(&agent.cfg);
    let mut idle_deadline = Instant::now() + Duration::from_secs_f64(idle_limit);
    let mut stall_deadline = Instant::now() + Duration::from_secs_f64(stall_limit);
    let mut buffer: Vec<u8> = Vec::new();
    let finish = |sink: &mut dyn LineSink, ctx: &mut SendCtx<'_>, stall_deadline: Instant| {
        let result = sink.finish(ctx);
        // `_StallWatch.__exit__`: a failure the service reported is kept; anything else after
        // the cut is the cut itself.
        if Instant::now() >= stall_deadline
            && !matches!(
                result,
                Err(ProviderError::StreamFailure(_) | ProviderError::HttpStatus(_))
            )
        {
            return Err(stalled(stall_limit));
        }
        result
    };
    loop {
        // Feed every complete line already buffered before waiting for more bytes.
        while let Some(newline) = buffer.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = buffer.drain(..=newline).collect();
            if is_reply_data(&line) {
                stall_deadline = Instant::now() + Duration::from_secs_f64(stall_limit);
            }
            if let Some(result) = sink.feed(&line, ctx) {
                return fill_retry_after(result, response_headers);
            }
        }
        let now = Instant::now();
        if now >= stall_deadline && stall_deadline <= idle_deadline {
            return Err(stalled(stall_limit));
        }
        if now >= idle_deadline {
            return Err(ProviderError::Timeout("timed out".into()));
        }
        let wake = idle_deadline.min(stall_deadline);
        let chunk = response.chunk();
        tokio::pin!(chunk);
        let chunk = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => return Err(ProviderError::Cancelled),
            _ = tokio::time::sleep(wake.saturating_duration_since(now)) => {
                // Re-check at the top: whichever deadline passed decides the error.
                continue;
            }
            result = &mut chunk => match result {
                Ok(chunk) => chunk,
                Err(e) => {
                    if Instant::now() >= stall_deadline {
                        return Err(stalled(stall_limit));
                    }
                    return Err(reqwest_error(&e));
                }
            },
        };
        match chunk {
            Some(chunk) => {
                idle_deadline = Instant::now() + Duration::from_secs_f64(idle_limit);
                buffer.extend_from_slice(&chunk);
            }
            None => {
                if !buffer.is_empty() {
                    let line = std::mem::take(&mut buffer);
                    if is_reply_data(&line) {
                        stall_deadline = Instant::now() + Duration::from_secs_f64(stall_limit);
                    }
                    if let Some(result) = sink.feed(&line, ctx) {
                        return fill_retry_after(result, response_headers);
                    }
                }
                return fill_retry_after(finish(sink, ctx, stall_deadline), response_headers);
            }
        }
    }
}

fn fill_retry_after(result: Result<Value>, headers: &[(String, String)]) -> Result<Value> {
    match result {
        Err(ProviderError::StreamFailure(mut failure)) if failure.retry_after.is_none() => {
            failure.retry_after = retry_after(headers);
            Err(ProviderError::StreamFailure(failure))
        }
        other => other,
    }
}

/// `str(uuid.UUID(agent.meta["session_id"]))`: the canonical hyphenated form.
fn session_uuid(agent: &Agent) -> Result<String> {
    let raw = match agent.meta.get("session_id") {
        Some(value) => py_str(Some(value)),
        None => return Err(ProviderError::Other("'session_id'".into())),
    };
    let hex: String = raw
        .trim()
        .strip_prefix("urn:uuid:")
        .unwrap_or(raw.trim())
        .trim_start_matches('{')
        .trim_end_matches('}')
        .chars()
        .filter(|c| *c != '-')
        .collect();
    if hex.len() != 32 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(ProviderError::Other(
            "badly formed hexadecimal UUID string".into(),
        ));
    }
    let hex = hex.to_ascii_lowercase();
    Ok(format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    ))
}

fn cfg_string(agent: &Agent, key: &str) -> Result<String> {
    match cfg_get(&agent.cfg, key) {
        Some(value) => Ok(py_str(Some(value))),
        None => Err(ProviderError::Other(format!("'{key}'"))),
    }
}

/// How a WebSocket attempt failed, split where `Responses.send` splits it: a refused upgrade
/// (the server's HTTP answer), a connection that never came up, or a failure once the response
/// was under way (which is the call's failure, not a reason to fall back).
enum WsPhaseError {
    Refused(wsclient::HandshakeError),
    ConnectFailed(WsError),
    Provider(ProviderError),
}

impl From<ProviderError> for WsPhaseError {
    fn from(e: ProviderError) -> Self {
        Self::Provider(e)
    }
}

impl From<StreamFailure> for WsPhaseError {
    fn from(e: StreamFailure) -> Self {
        Self::Provider(e.into())
    }
}

#[derive(Default)]
struct SteerState {
    current: Option<Value>,
    pending: Vec<String>,
    accepted: Vec<String>,
    early: Vec<String>,
    open: bool,
}

impl Responses {
    /// One model call (`Responses.send`): WebSocket mode when steerable, with the HTTP fallback
    /// for a refused upgrade or a connection that never came up; otherwise HTTP SSE (or JSON
    /// from a service that ignored "stream", which must still be a finished response).
    pub async fn send(
        agent: &mut Agent,
        ctx: &mut SendCtx<'_>,
        token: Option<&str>,
        kind: &str,
    ) -> Result<Value> {
        let body = Self::body(agent, kind == "chatgpt");
        let mut headers = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            // Also on the WebSocket handshake, which post_with never sees.
            ("User-Agent".to_string(), agent.user_agent()),
        ];
        if let Some(token) = token.filter(|t| !t.is_empty()) {
            headers.push(("Authorization".to_string(), format!("Bearer {token}")));
        }
        if cfg_get(&agent.cfg, "prompt_cache_key").is_none_or(|v| truthy(Some(v))) {
            // Session affinity (see the Python comment: 0 of 4 cache hits without it, 98% with).
            headers.push(("session_id".to_string(), session_uuid(agent)?));
        }
        let url = format!(
            "{}/responses",
            cfg_string(agent, "api_base")?.trim_end_matches('/')
        );
        ctx.sending(&body, "input", None);
        if Self::steerable(agent) {
            match Self::send_ws_inner(agent, ctx, &url, &headers, &body).await {
                Ok(out) => return Ok(out),
                Err(WsPhaseError::Refused(exc)) => {
                    if exc.status == 401 || exc.status == 429 || exc.status >= 500 {
                        return Err(HttpStatusError {
                            status: exc.status,
                            body: exc.body,
                            retry_after: retry_after(&exc.headers),
                        }
                        .into());
                    }
                    agent.ws_off = true;
                    ctx.fallback_http(&format!("WebSocket mode refused (HTTP {}).", exc.status));
                }
                Err(WsPhaseError::ConnectFailed(exc)) => {
                    ctx.check()?;
                    // Corporate proxies or firewalls often block WebSocket upgrades or direct
                    // TCP; fall back to HTTP SSE.
                    agent.ws_off = true;
                    ctx.fallback_http(&format!("WebSocket connection failed ({exc})."));
                }
                Err(WsPhaseError::Provider(e)) => return Err(e),
            }
        }
        agent.last_transport = "http".to_string();
        agent.response_started = false;
        let mut sink = ResponsesStream::new();
        let out = post(agent, ctx, &url, &headers, &body, &mut sink).await?;
        check_json_reply(out, |d| {
            matches!(
                d.get("status").and_then(Value::as_str),
                Some("completed" | "incomplete")
            ) && d.get("output").is_none_or(Value::is_array)
        })
    }

    /// One model call over a WebSocket, steerable while it runs (`Responses.send_ws`). A
    /// handshake refusal is an HttpStatusError here; `send` decides about the fallback.
    pub async fn send_ws(
        agent: &mut Agent,
        ctx: &mut SendCtx<'_>,
        url: &str,
        headers: &[(String, String)],
        body: &Value,
    ) -> Result<Value> {
        match Self::send_ws_inner(agent, ctx, url, headers, body).await {
            Ok(out) => Ok(out),
            Err(WsPhaseError::Refused(exc)) => Err(HttpStatusError {
                status: exc.status,
                body: exc.body,
                retry_after: retry_after(&exc.headers),
            }
            .into()),
            Err(WsPhaseError::ConnectFailed(exc)) => Err(match exc {
                WsError::Timeout(m) => ProviderError::Timeout(m),
                WsError::Closed(m) | WsError::Io(m) => ProviderError::Connection(m),
                WsError::Handshake(exc) => HttpStatusError {
                    status: exc.status,
                    body: exc.body,
                    retry_after: retry_after(&exc.headers),
                }
                .into(),
            }),
            Err(WsPhaseError::Provider(e)) => Err(e),
        }
    }

    async fn send_ws_inner(
        agent: &mut Agent,
        ctx: &mut SendCtx<'_>,
        url: &str,
        headers: &[(String, String)],
        body: &Value,
    ) -> std::result::Result<Value, WsPhaseError> {
        agent.last_transport = "websocket".to_string();
        let ws_url = match url.strip_prefix("http") {
            Some(rest) => format!("ws{rest}"),
            None => url.to_string(),
        };
        let connect = wsclient::WebSocket::connect(
            &ws_url,
            headers,
            Duration::from_secs_f64(response_timeout(&agent.cfg)),
        );
        tokio::pin!(connect);
        let mut ws = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => {
                return Err(ProviderError::Cancelled.into());
            }
            result = &mut connect => match result {
                Ok(ws) => ws,
                Err(WsError::Handshake(exc)) => return Err(WsPhaseError::Refused(exc)),
                Err(exc) => return Err(WsPhaseError::ConnectFailed(exc)),
            },
        };
        agent.response_started = true;
        let mut request = match body {
            Value::Object(obj) => Value::Object(
                obj.iter()
                    .filter(|(k, _)| k.as_str() != "stream" && k.as_str() != "background")
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            ),
            other => other.clone(),
        };
        if let Some(obj) = request.as_object_mut() {
            obj.insert("type".into(), json!("response.create"));
        }

        // Steers are sent from the interface's task while this one reads: they queue on a
        // channel a writer task drains in order (Python sent synchronously under a lock; the
        // pending/accepted bookkeeping is the same, a failed send drops its pending entry and
        // the message stays in the inbox for the next call).
        let state = Arc::new(Mutex::new(SteerState {
            open: true,
            ..SteerState::default()
        }));
        let (steer_tx, mut steer_rx) = tokio::sync::mpsc::unbounded_channel::<(String, Value)>();
        let sender = ws.sender();
        let writer_state = state.clone();
        let writer = tokio::spawn(async move {
            while let Some((text, current)) = steer_rx.recv().await {
                let message = json!({
                    "type": "response.steer",
                    "previous_response_id": current,
                    "input": text,
                });
                if sender.send_json(&message).await.is_err() {
                    let mut state = writer_state.lock().unwrap();
                    if let Some(i) = state.pending.iter().position(|p| *p == text) {
                        state.pending.remove(i);
                    }
                }
            }
        });
        let steer_state = state.clone();
        let steer_tx_fn = steer_tx.clone();
        let steer: SteerFn = Arc::new(move |text: &str| {
            let mut state = steer_state.lock().unwrap();
            if !state.open {
                return false;
            }
            if state.current.is_none() {
                // Before the response has an id: sent as soon as it has one.
                state.early.push(text.to_string());
                return true;
            }
            let current = state.current.clone().unwrap_or(Value::Null);
            if steer_tx_fn.send((text.to_string(), current)).is_err() {
                return false;
            }
            state.pending.push(text.to_string());
            true
        });

        let result =
            Self::send_ws_loop(agent, ctx, &mut ws, &request, &state, &steer_tx, steer).await;
        {
            let mut state = state.lock().unwrap();
            state.open = false;
        }
        ctx.set_steer(None);
        drop(steer_tx);
        writer.abort();
        let _ = tokio::time::timeout(Duration::from_secs(1), ws.close()).await;
        result
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_ws_loop(
        agent: &mut Agent,
        ctx: &mut SendCtx<'_>,
        ws: &mut wsclient::WebSocket,
        request: &Value,
        state: &Arc<Mutex<SteerState>>,
        steer_tx: &tokio::sync::mpsc::UnboundedSender<(String, Value)>,
        steer: SteerFn,
    ) -> std::result::Result<Value, WsPhaseError> {
        let stall_limit = stall_timeout(&agent.cfg);
        // Before the request: a message typed at once is not lost.
        ctx.set_steer(Some(steer));
        {
            let send = ws.send_json(request);
            tokio::pin!(send);
            tokio::select! {
                biased;
                _ = ctx.cancel.cancelled() => return Err(ProviderError::Cancelled.into()),
                result = &mut send => {
                    if let Err(exc) = result {
                        return Err(ProviderError::StreamInterrupted(format!(
                            "the WebSocket closed before the response finished ({exc})"
                        )).into());
                    }
                }
            }
        }
        let mut stall_deadline = Instant::now() + Duration::from_secs_f64(stall_limit);
        let mut output: Vec<Value> = Vec::new();
        let mut consumed: Vec<String> = Vec::new();
        let mut items = ResponseItems::default();
        let mut last: Option<Value> = None;
        let mut streaming = true; // a response of the chain is under way
        loop {
            let recv = ws.recv_json();
            tokio::pin!(recv);
            let received = tokio::select! {
                biased;
                _ = ctx.cancel.cancelled() => return Err(ProviderError::Cancelled.into()),
                _ = tokio::time::sleep(stall_deadline.saturating_duration_since(Instant::now())) => {
                    // Like a silent socket: a retry here, not the fallback to HTTP. The watch
                    // counts reply messages; pings are answered inside recv_json without
                    // returning, so they do not move this deadline.
                    return Err(ProviderError::StreamInterrupted(format!(
                        "the WebSocket stalled: {}",
                        stalled(stall_limit)
                    )).into());
                }
                result = &mut recv => result,
            };
            let d = match received {
                Ok(Some(d)) => d,
                Ok(None) => {
                    stall_deadline = Instant::now() + Duration::from_secs_f64(stall_limit);
                    continue;
                }
                Err(exc) => {
                    if Instant::now() >= stall_deadline {
                        return Err(ProviderError::StreamInterrupted(format!(
                            "the WebSocket stalled: {}",
                            stalled(stall_limit)
                        ))
                        .into());
                    }
                    return Err(ProviderError::StreamInterrupted(format!(
                        "the WebSocket closed before the response finished ({exc})"
                    ))
                    .into());
                }
            };
            stall_deadline = Instant::now() + Duration::from_secs_f64(stall_limit);
            if !d.is_object() {
                continue;
            }
            let kind = py_str(get(&d, "type"));
            let mut ended = false;
            match kind.as_str() {
                "response.steer.accepted" => {
                    let mut state = state.lock().unwrap();
                    if !state.pending.is_empty() {
                        let text = state.pending.remove(0);
                        state.accepted.push(text);
                    }
                }
                "response.steer.failed" => {
                    let mut state = state.lock().unwrap();
                    if !state.pending.is_empty() {
                        state.pending.remove(0);
                    }
                }
                _ => {
                    if kind == "response.created" {
                        let early: Vec<String>;
                        {
                            let mut state = state.lock().unwrap();
                            if state.current.is_some() {
                                // A continuation: it carries what was steered in.
                                let accepted = std::mem::take(&mut state.accepted);
                                for text in &accepted {
                                    output.push(Self::user(vec![
                                        json!({"type": "input_text", "text": text}),
                                    ]));
                                }
                                consumed.extend(accepted);
                            }
                            state.current = get(&d, "response").and_then(|r| get(r, "id")).cloned();
                            early = std::mem::take(&mut state.early);
                        }
                        for text in early {
                            let mut state = state.lock().unwrap();
                            let current = state.current.clone().unwrap_or(Value::Null);
                            if steer_tx.send((text.clone(), current)).is_ok() {
                                state.pending.push(text);
                            }
                        }
                        items = ResponseItems::default();
                        streaming = true;
                    }
                    if let Some(listener) = ctx.listener() {
                        listener(&kind, &d);
                    }
                    match kind.as_str() {
                        "response.output_item.done" => {
                            items.add(&d);
                        }
                        "response.completed" | "response.incomplete" => {
                            let final_ = items.finish(&d);
                            let final_value = Value::Object(final_);
                            if let Some(Value::Array(out)) = get(&final_value, "output") {
                                output.extend(out.iter().cloned());
                            }
                            if let Some(previous) = &last {
                                ctx.account(previous); // an earlier response of the chain
                            }
                            last = Some(final_value);
                            streaming = false;
                            ended = true;
                        }
                        "response.failed" => {
                            let err = get(&d, "response")
                                .and_then(|r| get(r, "error"))
                                .cloned()
                                .unwrap_or_else(|| json!({}));
                            let code = get_str(&err, "code").map(str::to_string);
                            return Err(StreamFailure::new(
                                code,
                                py_json_dumps(&json!({"error": err})),
                                None,
                            )
                            .into());
                        }
                        "error" => {
                            let code = get_str(&d, "code")
                                .or_else(|| get(&d, "error").and_then(|e| get_str(e, "code")))
                                .map(str::to_string);
                            return Err(StreamFailure::new(code, py_json_dumps(&d), None).into());
                        }
                        _ => {}
                    }
                }
            }
            if !streaming && (ended || kind.starts_with("response.steer.")) {
                let done = {
                    let mut state = state.lock().unwrap();
                    let calls = last
                        .as_ref()
                        .and_then(|last| get(last, "output"))
                        .and_then(Value::as_array)
                        .is_some_and(|out| {
                            out.iter()
                                .any(|it| get_str(it, "type") == Some("function_call"))
                        });
                    if calls || (state.pending.is_empty() && state.accepted.is_empty()) {
                        state.current = None;
                        state.open = false; // what is left waits in the inbox
                        true
                    } else {
                        // A steer is still to be answered, or its continuation is still to come.
                        false
                    }
                };
                if done {
                    break;
                }
            }
        }
        let mut result = match last {
            Some(Value::Object(obj)) => obj,
            _ => Map::new(),
        };
        result.insert("output".into(), Value::Array(output));
        result.insert("_steered".into(), json!(consumed));
        Ok(Value::Object(result))
    }
}

impl Chat {
    /// One model call (`Chat.send`), with the one retry a service that rejects `stream_options`
    /// gets: the field is dropped for the session and the call resent once.
    pub async fn send(
        agent: &mut Agent,
        ctx: &mut SendCtx<'_>,
        token: Option<&str>,
        _kind: &str,
    ) -> Result<Value> {
        if !truthy(cfg_get(&agent.cfg, "api_base")) {
            return Err(HttpStatusError {
                status: 400,
                body: py_json_dumps(&json!({"error": {"message":
                    "openai-chat needs api_base, e.g. https://openrouter.ai/api/v1"}})),
                retry_after: None,
            }
            .into());
        }
        let api_base = py_str(cfg_get(&agent.cfg, "api_base"));
        let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
        if let Some(token) = token.filter(|t| !t.is_empty()) {
            headers.push(("Authorization".to_string(), format!("Bearer {token}")));
        }
        if hostname(&api_base)
            .is_some_and(|host| host.to_ascii_lowercase().contains("openrouter.ai"))
        {
            headers.push(("x-session-id".to_string(), session_uuid(agent)?));
        }
        let url = format!("{}/chat/completions", api_base.trim_end_matches('/'));
        let mut body = Self::body(agent);
        ctx.sending(&body, "messages", None);
        let mut sink = ChatStream::new();
        let out = match post(agent, ctx, &url, &headers, &body, &mut sink).await {
            Ok(out) => out,
            Err(ProviderError::HttpStatus(exc))
                if exc.status == 400
                    && exc.body.contains("stream_options")
                    && truthy(get(&body, "stream_options")) =>
            {
                agent.no_stream_options = true;
                body = Self::body(agent);
                ctx.sending(&body, "messages", None);
                let mut sink = ChatStream::new();
                post(agent, ctx, &url, &headers, &body, &mut sink).await?
            }
            Err(e) => return Err(e),
        };
        if out.get("output").is_some() && out.get("usage").is_some() {
            return Ok(out); // assembled by the stream reader
        }
        // A service that ignored "stream" answers with one JSON response, which must be a
        // finished one.
        let checked = check_json_reply(out, |d| {
            let choices = d.get("choices").and_then(Value::as_array);
            truthy(d.get("choices"))
                && choices.and_then(|c| c.first()).is_some_and(|choice| {
                    get(choice, "message").is_some_and(Value::is_object)
                        && get(choice, "finish_reason").is_some_and(|f| !f.is_null())
                })
        })?;
        Ok(Self::from_json(&checked))
    }
}

impl Anthropic {
    /// One model call (`Anthropic.send`) over direct HTTPS instead of the SDK: the Messages API
    /// streamed, events relayed as they land, cache breakpoints marked on the wire copy only.
    /// Vertex addresses (auth "google") put the model in the path and the API version in the
    /// body, as the SDK's Vertex client did. No SDK also means no `anthropic-beta` /
    /// `X-Stainless-*` headers and a plain `freehand/<version>` user agent.
    pub async fn send(
        agent: &mut Agent,
        ctx: &mut SendCtx<'_>,
        token: Option<&str>,
        _kind: &str,
    ) -> Result<Value> {
        let Some(token) = token.filter(|t| !t.is_empty()) else {
            let env = key_env(&agent.cfg, Provider::Anthropic);
            let need = match env {
                Some(env) => format!("set {env}"),
                None => "name the variable that holds the key for this address (\"api_key_env\")"
                    .to_string(),
            };
            return Err(HttpStatusError {
                status: 401,
                body: py_json_dumps(
                    &json!({"error": {"type": "authentication_error", "message": need}}),
                ),
                retry_after: None,
            }
            .into());
        };
        let base_url = match cfg_get(&agent.cfg, "api_base").filter(|v| truthy(Some(v))) {
            Some(value) => py_str(Some(value)),
            None => Self::API_BASE.to_string(),
        };
        let google = cfg_get(&agent.cfg, "auth").and_then(Value::as_str) == Some("google");
        let plan = anthropic_client_plan(&base_url, google).map_err(ProviderError::Other)?;
        let params = Self::params(agent);
        let (points, messages_len) = match get(&params, "messages") {
            Some(Value::Array(messages)) => (
                Self::cache_points(&agent.request_ends, messages),
                messages.len(),
            ),
            _ => (Vec::new(), 0),
        };
        // The wire serialization may differ from the recorded params; the trace keeps the
        // params and the points beside them. The trace records synchronously, so once it
        // has seen the params the wire copy is the params themselves, marked in place —
        // no clone of the messages (or the system prompt and tools) per request.
        ctx.sending(&params, "messages", Some(&points));
        let mut wire = params;
        if let Some(obj) = wire.as_object_mut() {
            if !points.is_empty() {
                if let Some(Value::Array(messages)) = obj.get_mut("messages") {
                    mark_cache_points_in_place(messages, &points);
                }
            }
            obj.insert("stream".into(), json!(true));
        }
        let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
        let url = match &plan.vertex {
            Some((project, location)) => {
                headers.push(("Authorization".to_string(), format!("Bearer {token}")));
                if let Some(obj) = wire.as_object_mut() {
                    let model = obj.remove("model").unwrap_or(Value::Null);
                    obj.insert("anthropic_version".into(), json!("vertex-2023-10-16"));
                    format!(
                        "{}/projects/{project}/locations/{location}/publishers/anthropic/models/{}:streamRawPredict",
                        plan.base_url.trim_end_matches('/'),
                        py_str(Some(&model))
                    )
                } else {
                    unreachable!("params is an object")
                }
            }
            None => {
                headers.push(("x-api-key".to_string(), token.to_string()));
                headers.push(("anthropic-version".to_string(), "2023-06-01".to_string()));
                format!("{}/v1/messages", plan.base_url.trim_end_matches('/'))
            }
        };
        let options = PostOptions {
            force_stream: true,
            http_error_from: 300,
            no_proxy: plan.loopback_no_proxy,
        };
        let mut sink = AnthropicStream::new();
        let started = Instant::now(); // generation time counts against the cache lifetime
        let out = match post_with(agent, ctx, &url, &headers, &wire, &mut sink, &options).await {
            Ok(out) => out,
            Err(e) => {
                // The SDK handlers checked the cancel before re-raising anything but a status
                // error: a stream closed by cancel() surfaces as some transport error.
                if !matches!(e, ProviderError::HttpStatus(_)) {
                    ctx.check()?;
                }
                return Err(match e {
                    ProviderError::Timeout(_) => {
                        ProviderError::Timeout("the Anthropic API timed out".into())
                    }
                    ProviderError::Connection(message) => ProviderError::Connection(format!(
                        "Anthropic API connection failed: {message}"
                    )),
                    other => other,
                });
            }
        };
        agent.request_ends.push(messages_len as i64);
        let keep_from = agent.request_ends.len().saturating_sub(3);
        agent.request_ends.drain(..keep_from);
        // Keep the exact cached prefix for a zero-output refresh while the
        // tool runs (upstream 31462c9); the transcript can change after the
        // call, and a different prefix would pay for a new write.
        agent.last_wire = None;
        if get_str(&out, "stop_reason") == Some("tool_use")
            && truthy(cfg_get(&agent.cfg, "cache_keepalive_s"))
            && !agent.keepalive_off
        {
            let details = get(&out, "usage")
                .and_then(|u| get(u, "input_tokens_details"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            agent.last_cache_tokens = py_int(get(&details, "cached_tokens"), 0)
                + py_int(get(&details, "cache_write_tokens"), 0);
            if agent.last_cache_tokens > 0 {
                agent.last_wire = Some(wire.clone());
                agent.cache_t0 = Some(started);
            }
        }
        Ok(out)
    }

    /// One zero-output, non-streaming resend of the cached wire
    /// (`Anthropic.keepalive`, upstream 31462c9). Never falls back to
    /// generating a reply. Err carries the HTTP status when there was one.
    pub async fn keepalive(
        cfg: &Map<String, Value>,
        token: &str,
        wire: &Value,
        user_agent: &str,
    ) -> std::result::Result<Value, Option<u16>> {
        let base_url = match cfg_get(cfg, "api_base").filter(|v| truthy(Some(v))) {
            Some(value) => py_str(Some(value)),
            None => Self::API_BASE.to_string(),
        };
        let google = cfg_get(cfg, "auth").and_then(Value::as_str) == Some("google");
        let plan = anthropic_client_plan(&base_url, google).map_err(|_| None)?;
        let mut body = wire.clone();
        if let Some(obj) = body.as_object_mut() {
            obj.insert("max_tokens".into(), json!(0));
            obj.remove("stream");
        }
        let (url, headers): (String, Vec<(String, String)>) = match &plan.vertex {
            Some((project, location)) => {
                let model = deployment(cfg_get(cfg, "model"), cfg_get(cfg, "accounts"));
                (
                    format!(
                        "{}/projects/{project}/locations/{location}/publishers/anthropic/models/{model}:rawPredict",
                        plan.base_url.trim_end_matches('/')
                    ),
                    vec![("Authorization".into(), format!("Bearer {token}"))],
                )
            }
            None => (
                format!("{}/v1/messages", plan.base_url.trim_end_matches('/')),
                vec![
                    ("x-api-key".into(), token.to_string()),
                    ("anthropic-version".into(), "2023-06-01".into()),
                ],
            ),
        };
        let timeout = Duration::from_secs_f64(response_timeout(cfg).min(30.0));
        let mut builder = reqwest::Client::builder()
            .connect_timeout(timeout)
            .redirect(reqwest::redirect::Policy::none());
        if plan.loopback_no_proxy {
            builder = builder.no_proxy();
        }
        let client = builder.build().map_err(|_| None)?;
        let mut request = client
            .post(&url)
            .timeout(timeout)
            .header("Content-Type", "application/json")
            .header("User-Agent", user_agent)
            .body(py_json_dumps(&body));
        for (name, value) in &headers {
            request = request.header(name.as_str(), value.as_str());
        }
        let response = request.send().await.map_err(|_| None)?;
        let status = response.status().as_u16();
        if status >= 300 {
            return Err(Some(status));
        }
        let data: Value = response.json().await.map_err(|_| None)?;
        Ok(Self::usage(&data))
    }
}

// ---- provider lookup and keys ----------------------------------------------------------------------------------- //

/// One of the four providers (`PROVIDERS` in Python, whose values are the classes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Responses,
    Chat,
    Anthropic,
    Copilot,
}

impl Provider {
    pub fn name(self) -> &'static str {
        match self {
            Self::Responses => Responses::NAME,
            Self::Chat => Chat::NAME,
            Self::Anthropic => Anthropic::NAME,
            Self::Copilot => Copilot::NAME,
        }
    }
    pub fn api_base(self) -> &'static str {
        match self {
            Self::Responses => Responses::API_BASE,
            Self::Chat => Chat::API_BASE,
            Self::Anthropic => Anthropic::API_BASE,
            Self::Copilot => Copilot::API_BASE,
        }
    }
    pub fn api_key_env(self) -> &'static str {
        match self {
            Self::Responses => Responses::API_KEY_ENV,
            Self::Chat => Chat::API_KEY_ENV,
            Self::Anthropic => Anthropic::API_KEY_ENV,
            Self::Copilot => Copilot::API_KEY_ENV,
        }
    }
    pub fn image_part(self) -> &'static str {
        match self {
            Self::Responses => Responses::IMAGE_PART,
            Self::Chat => Chat::IMAGE_PART,
            Self::Anthropic => Anthropic::IMAGE_PART,
            Self::Copilot => Copilot::IMAGE_PART,
        }
    }
}

pub fn get_provider(name: Option<&str>) -> std::result::Result<Provider, String> {
    match name {
        None | Some("" | RESPONSES) => Ok(Provider::Responses),
        Some(CHAT) => Ok(Provider::Chat),
        Some(ANTHROPIC) => Ok(Provider::Anthropic),
        Some(COPILOT) => Ok(Provider::Copilot),
        Some(other) => Err(format!(
            "unknown provider '{}'; choose one of {RESPONSES}, {CHAT}, {ANTHROPIC}, {COPILOT}",
            other.replace('\\', "\\\\").replace('\'', "\\'")
        )),
    }
}

/// The variable that holds the API key of a session with this config. One the config names is used as named. The
/// provider's own (OPENAI_API_KEY, ANTHROPIC_API_KEY) stands in only at the provider's own address: that key is
/// that service's, and an address set for another service must name the key it is to be sent.
pub fn key_env(cfg: &Map<String, Value>, provider: Provider) -> Option<String> {
    if let Some(named) = cfg_get(cfg, "api_key_env").filter(|v| truthy(Some(v))) {
        return Some(py_str(Some(named)));
    }
    let own = provider.api_base().trim_end_matches('/');
    if own.is_empty() {
        return None;
    }
    let configured = match cfg_get(cfg, "api_base").filter(|v| truthy(Some(v))) {
        Some(v) => py_str(Some(v)),
        None => own.to_string(),
    };
    if configured.trim_end_matches('/') == own {
        Some(provider.api_key_env().to_string())
    } else {
        None
    }
}

/// API keys saved with `freehand login <provider>` in *auth_path* (`auth.json`), each under the name of the
/// environment variable it stands in for. Anything unreadable is no saved keys (a task container without a home
/// directory: there is nothing saved to find).
pub fn saved_api_keys(auth_path: &std::path::Path) -> Map<String, Value> {
    let Ok(text) = std::fs::read_to_string(auth_path) else {
        return Map::new();
    };
    let Ok(data) = serde_json::from_str::<Value>(&text) else {
        return Map::new();
    };
    match get(&data, "api_keys") {
        Some(Value::Object(keys)) => keys
            .iter()
            .filter(|(_, v)| matches!(v, Value::String(s) if !s.is_empty()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
        _ => Map::new(),
    }
}

/// `$FREEHAND_HOME/auth.json` (default `~/.freehand/auth.json`), as `auth.Store` resolves it.
pub fn auth_json_path() -> Option<std::path::PathBuf> {
    if let Some(home) = std::env::var_os("FREEHAND_HOME").filter(|h| !h.is_empty()) {
        return Some(std::path::PathBuf::from(home).join("auth.json"));
    }
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|home| {
            std::path::PathBuf::from(home)
                .join(".freehand")
                .join("auth.json")
        })
}

/// `api_key` with the environment value and auth file spelled out, so tests need neither.
pub fn api_key_with(
    env_name: Option<&str>,
    env_value: Option<String>,
    auth_path: Option<&std::path::Path>,
) -> Option<String> {
    let env_name = env_name.filter(|n| !n.is_empty())?;
    if let Some(value) = env_value.filter(|v| !v.is_empty()) {
        // Surrounding whitespace is trimmed; a value that is only whitespace stays
        // Some("") so request_key can tell "set but invalid" from "not set".
        return Some(value.trim().to_string());
    }
    let keys = saved_api_keys(auth_path?);
    keys.get(env_name)
        .and_then(Value::as_str)
        .map(|value| value.trim().to_string())
}

/// The key named *env_name*: from the environment, else the one saved under that name with
/// `freehand login <provider>` (auth.json).
pub fn api_key(env_name: Option<&str>) -> Option<String> {
    let env_value = env_name.and_then(|n| std::env::var(n).ok());
    api_key_with(env_name, env_value, auth_json_path().as_deref())
}

/// `request_key` with the environment value and auth file spelled out, so tests need neither.
pub fn request_key_with(
    env_name: Option<&str>,
    env_value: Option<String>,
    auth_path: Option<&std::path::Path>,
) -> std::result::Result<Option<String>, AuthError> {
    let key = api_key_with(env_name, env_value, auth_path);
    // HTTP header errors can include the entire value. Reject a malformed selected key
    // before handing it to the transport, naming only the variable, never the value.
    // (After trimming, an empty key means the value was set but held nothing usable;
    // an unset variable is None and is not an error here.)
    if let Some(key) = &key {
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(AuthError::NeedLogin(format!(
                "Invalid API key for {}; check the value for unexpected characters.",
                env_name.unwrap_or_default()
            )));
        }
    }
    Ok(key)
}

/// The selected key for a request: like `api_key`, but a set-but-malformed value (empty
/// after trimming, non-ASCII, or holding unprintable characters such as an inner space)
/// is a NeedLogin naming the variable. Validate only the selected key, not unrelated
/// settings checked while choosing a sign-in.
pub fn request_key(env_name: Option<&str>) -> std::result::Result<Option<String>, AuthError> {
    let env_value = env_name.and_then(|n| std::env::var(n).ok());
    request_key_with(env_name, env_value, auth_json_path().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    /// The Stub from test_vendor_request_fields_and_thinking_switches.
    fn vendor_stub(api_base: &str, model: &str, effort: &str) -> Agent {
        Agent {
            cfg: cfg(json!({"api_base": api_base, "model": model,
                            "reasoning_effort": effort, "send_reasoning": "auto"})),
            prompt: "sys".into(),
            tools: vec![],
            items: vec![
                json!({"role": "user", "content": "hi"}),
                json!({"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}),
                json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            ],
            ..Agent::default()
        }
    }

    fn lines(s: &str) -> Vec<&[u8]> {
        s.lines().map(str::as_bytes).collect()
    }

    #[test]
    fn vendor_request_fields_and_thinking_switches() {
        let ds = Chat::body(&vendor_stub(
            "https://api.deepseek.com/v1",
            "deepseek-v4-pro",
            "medium",
        ));
        assert_eq!(ds["thinking"], json!({"type": "enabled"}));
        assert_eq!(ds["reasoning_effort"], json!("medium"));
        assert_eq!(ds["messages"][2]["reasoning_content"], json!(""));

        let k3 = Chat::body(&vendor_stub(
            "https://api.moonshot.cn/v1",
            "kimi-k3.1-pro",
            "max",
        ));
        assert_eq!(k3["reasoning_effort"], json!("max"));
        assert!(k3.get("thinking").is_none());
        assert_eq!(k3["messages"][2]["reasoning_content"], json!(""));
        let k27 = Chat::body(&vendor_stub(
            "https://api.moonshot.ai/v1",
            "kimi-k2.7-code",
            "none",
        ));
        assert_eq!(k27["thinking"], json!({"type": "enabled"}));
        let k26 = Chat::body(&vendor_stub(
            "https://api.moonshot.ai/v1",
            "kimi-k2.6",
            "none",
        ));
        assert_eq!(k26["thinking"], json!({"type": "disabled"}));

        let mm3 = Chat::body(&vendor_stub(
            "https://api.minimax.cn/v1",
            "MiniMax-M3",
            "high",
        ));
        assert_eq!(mm3["thinking"], json!({"type": "adaptive"}));
        let mm3_off = Chat::body(&vendor_stub(
            "https://api.minimax.io/v1",
            "MiniMax-M3",
            "none",
        ));
        assert_eq!(mm3_off["thinking"], json!({"type": "disabled"}));
        let mm31 = Chat::body(&vendor_stub(
            "https://api.minimax.io/v1",
            "MiniMax-M3.1-Flash",
            "none",
        ));
        assert!(mm31.get("thinking").is_none() && mm31.get("reasoning_effort").is_none());

        let qw = Chat::body(&vendor_stub(
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "qwen3.8-max",
            "high",
        ));
        assert_eq!(qw["enable_thinking"], json!(true));
        assert_eq!(qw["reasoning_effort"], json!("high"));
        let qw_off = Chat::body(&vendor_stub(
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            "qwen3.8-max",
            "none",
        ));
        assert_eq!(qw_off["enable_thinking"], json!(false));
        assert!(qw_off.get("reasoning_effort").is_none());

        let glm53 = Chat::body(&vendor_stub(
            "https://open.bigmodel.cn/api/paas/v4",
            "glm-5.3",
            "low",
        ));
        assert_eq!(glm53["thinking"], json!({"type": "enabled"}));
        assert_eq!(glm53["reasoning_effort"], json!("low"));
        let glm5 = Chat::body(&vendor_stub(
            "https://api.z.ai/api/paas/v4",
            "glm-5",
            "none",
        ));
        assert_eq!(glm5["thinking"], json!({"type": "disabled"}));

        for model in ["gemini-4-neon", "gemini-4-carbon"] {
            let gem = Chat::body(&vendor_stub(
                "https://generativelanguage.googleapis.com/v1beta/openai",
                model,
                "xhigh",
            ));
            assert_eq!(gem["reasoning_effort"], json!("xhigh"));
        }
        let mis4 = Chat::body(&vendor_stub(
            "https://api.mistral.ai/v1",
            "mistral-large-4",
            "medium",
        ));
        assert_eq!(mis4["reasoning_effort"], json!("medium"));
        let groq = Chat::body(&vendor_stub(
            "https://api.groq.com/openai/v1",
            "openai/gpt-oss-120b",
            "low",
        ));
        assert_eq!(groq["reasoning_effort"], json!("low"));
        assert!(takes_system("claude-fable-5-2"));
    }

    #[test]
    fn glm_5_2_and_later_receive_the_reasoning_effort() {
        let body = |model: &str, effort: &str, host: &str| {
            let mut agent = vendor_stub(host, model, effort);
            agent.items = vec![json!({"role": "user", "content": "hi"})];
            Chat::body(&agent)
        };
        for model in ["glm-5.4", "glm-5.3-flash", "glm-5.3", "glm-6"] {
            let on = body(model, "high", "https://open.bigmodel.cn/api/paas/v4");
            assert_eq!(on["thinking"], json!({"type": "enabled"}));
            assert_eq!(on["reasoning_effort"], json!("high"));
            let off = body(model, "none", "https://api.z.ai/api/paas/v4");
            assert_eq!(off["thinking"], json!({"type": "enabled"}));
            assert!(off.get("reasoning_effort").is_none());
        }
        let glm52 = body("glm-5.2", "max", "https://api.z.ai/api/paas/v4");
        assert_eq!(glm52["thinking"], json!({"type": "enabled"}));
        assert_eq!(glm52["reasoning_effort"], json!("max"));
        let glm52_off = body("glm-5.2", "none", "https://api.z.ai/api/paas/v4");
        assert_eq!(glm52_off["thinking"], json!({"type": "disabled"}));
        assert!(glm52_off.get("reasoning_effort").is_none());
        for model in ["glm-5.1", "glm-5", "glm-4.7"] {
            let older = body(model, "high", "https://api.z.ai/api/paas/v4");
            assert_eq!(older["thinking"], json!({"type": "enabled"}));
            assert!(older.get("reasoning_effort").is_none());
        }
    }

    #[test]
    fn chat_transcript_helpers() {
        assert_eq!(
            Chat::user(&[json!({"type": "input_text", "text": "hi"})]),
            json!({"role": "user", "content": "hi"})
        );
        let img = Chat::user(&[
            json!({"type": "input_text", "text": "see"}),
            json!({"type": "input_image", "image_url": "data:image/png;base64,QQ=="}),
        ]);
        assert_eq!(
            img["content"][1],
            json!({"type": "image_url",
                                             "image_url": {"url": "data:image/png;base64,QQ=="}})
        );
        let mut items = vec![
            json!({"role": "assistant", "content": null, "reasoning_content": "r",
                   "tool_calls": [{"id": "a", "function": {}}, {"id": "b", "function": {}}]}),
            Chat::tool_result("a", "ok"),
            img,
        ];
        assert_eq!(Chat::open_calls(&items), vec![json!("b")]);
        assert_eq!(Chat::strip_images(&mut items), 1);
        assert_eq!(Chat::strip_reasoning(&mut items), 1);
    }

    #[test]
    fn responses_and_chat_repair_tool_calls_without_a_result() {
        let mut items = vec![
            json!({"type": "message", "role": "user", "content": []}),
            json!({"type": "function_call", "call_id": "a"}),
            json!({"type": "function_call", "call_id": "b"}),
            json!({"type": "function_call_output", "call_id": "a", "output": "ok"}),
            json!({"type": "message", "role": "developer", "content": []}),
        ];
        assert_eq!(Responses::pair_calls(&mut items, "none"), 1);
        assert_eq!(
            items[4],
            json!({"type": "function_call_output", "call_id": "b", "output": "none"})
        );
        assert!(Responses::open_calls(&items).is_empty());

        let mut msgs = vec![
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "a"}, {"id": "b"}]}),
            json!({"role": "tool", "tool_call_id": "a", "content": "ok"}),
            json!({"role": "user", "content": "next"}),
        ];
        assert_eq!(Chat::pair_calls(&mut msgs, "none"), 1);
        assert_eq!(
            msgs[1],
            json!({"role": "tool", "tool_call_id": "b", "content": "none"})
        );
        assert!(Chat::open_calls(&msgs).is_empty());
    }

    #[test]
    fn pair_calls_fast_path_and_repair_match_the_old_semantics() {
        // Paired transcripts are untouched; duplicates and missing/null
        // ids repair exactly as the rebuilding implementation did, and a
        // second repair is a no-op.
        let paired = vec![
            json!({"type": "function_call", "call_id": "a"}),
            json!({"type": "function_call_output", "call_id": "a", "output": "ok"}),
            json!({"type": "function_call"}),
            json!({"type": "function_call_output", "call_id": null, "output": "ok"}),
            json!("not an object"),
        ];
        let mut items = paired.clone();
        assert_eq!(Responses::pair_calls(&mut items, "none"), 0);
        assert_eq!(items, paired);

        let mut items = vec![
            json!({"type": "function_call", "call_id": "a"}),
            json!({"type": "function_call", "call_id": "a"}),
            json!({"type": "message", "role": "user", "content": []}),
        ];
        assert_eq!(Responses::pair_calls(&mut items, "none"), 2);
        assert_eq!(items[2]["call_id"], json!("a"));
        assert_eq!(items[3]["call_id"], json!("a"));
        assert_eq!(items[4]["type"], json!("message"));
        assert_eq!(Responses::pair_calls(&mut items, "none"), 0);

        let mut items = vec![
            json!({"type": "function_call"}),
            json!({"type": "function_call_output", "output": "ok"}),
        ];
        assert_eq!(Responses::pair_calls(&mut items, "none"), 1);
        assert_eq!(items[2]["call_id"], Value::Null);
        assert_eq!(Responses::pair_calls(&mut items, "none"), 0);

        let paired = vec![
            json!({"role": "assistant", "tool_calls": [{"id": "a"}, {}]}),
            json!({"role": "tool", "tool_call_id": "a", "content": "ok"}),
            json!({"role": "tool", "tool_call_id": null, "content": "ok"}),
        ];
        let mut items = paired.clone();
        assert_eq!(Chat::pair_calls(&mut items, "none"), 0);
        assert_eq!(items, paired);
        assert_eq!(Copilot::pair_calls(&mut items, "none"), 0);
        assert_eq!(items, paired);

        let mut items = vec![
            json!({"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "a"}, {}]}),
            json!({"role": "tool", "content": "ok"}),
        ];
        assert_eq!(Chat::pair_calls(&mut items, "none"), 3);
        assert_eq!(items[1]["tool_call_id"], json!("a"));
        assert_eq!(items[2]["tool_call_id"], json!("a"));
        assert_eq!(items[3]["tool_call_id"], Value::Null);
        assert_eq!(Chat::pair_calls(&mut items, "none"), 0);

        let paired = vec![
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "a"}, {"type": "tool_use"}]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a"},
                {"type": "tool_result"}]}),
        ];
        let mut items = paired.clone();
        assert_eq!(Anthropic::pair_calls(&mut items, "none"), 0);
        assert_eq!(items, paired);

        let mut items = vec![
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "a"}, {"type": "tool_use", "id": "a"}]}),
            json!({"role": "user", "content": "next"}),
        ];
        assert_eq!(Anthropic::pair_calls(&mut items, "none"), 2);
        assert_eq!(items[1]["content"].as_array().unwrap().len(), 2);
        assert_eq!(Anthropic::pair_calls(&mut items, "none"), 0);
    }

    #[test]
    fn tool_result_written_as_content_parts_goes_out_as_a_string() {
        let parts = json!([{"type": "input_text", "text": "README.md"},
                           {"type": "output_text", "text": " done"}]);
        let items = vec![
            json!({"role": "user", "content": [{"type": "input_text", "text": "list files"}]}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "call_1", "content": parts}),
            json!({"role": "user", "content": [{"type": "input_text", "text": "thanks"}]}),
        ];
        let agent = Agent {
            cfg: cfg(
                json!({"api_base": "https://gateway.example/v1", "model": "m",
                            "send_reasoning": "auto"}),
            ),
            prompt: "sys".into(),
            items: items.clone(),
            ..Agent::default()
        };
        let body = Chat::body(&agent);
        let sent: Vec<&Value> = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "tool")
            .collect();
        assert_eq!(
            sent,
            vec![&json!({"role": "tool", "tool_call_id": "call_1",
                                      "content": "README.md done"})]
        );
        assert_eq!(items[2]["content"], parts); // the transcript is not rewritten
    }

    #[test]
    fn tool_result_that_is_already_a_string_goes_out_unchanged() {
        let items = vec![json!({"role": "tool", "tool_call_id": "call_1", "content": "README.md"})];
        let agent = Agent {
            cfg: cfg(
                json!({"api_base": "https://gateway.example/v1", "model": "m",
                            "send_reasoning": "auto"}),
            ),
            prompt: "sys".into(),
            items: items.clone(),
            ..Agent::default()
        };
        let body = Chat::body(&agent);
        let sent: Vec<Value> = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "tool")
            .cloned()
            .collect();
        assert_eq!(sent, items);
    }

    #[test]
    fn iter_sse_parses_events_comments_and_multiline_data() {
        let raw: Vec<&[u8]> = vec![
            b": keepalive\r\n",
            b"event: response.created\r\n",
            b"data: {\"a\":\r\n",
            b"data: 1}\r\n",
            b"\r\n",
            b"data: [DONE]\n",
            b"\n",
            b"data: tail",
        ];
        assert_eq!(
            iter_sse(raw),
            vec![
                (
                    Some("response.created".to_string()),
                    "{\"a\":\n1}".to_string()
                ),
                (None, "[DONE]".to_string()),
                (None, "tail".to_string()),
            ]
        );
    }

    #[test]
    fn responses_read_stream_aggregates_items_in_output_index_order() {
        let stream = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\"}}\n\n",
            "data: not json\n\n",
            "data: {\"type\":\"response.output_item.done\",\"output_index\":1,",
            "\"item\":{\"type\":\"function_call\",\"call_id\":\"c1\"}}\n\n",
            "data: {\"type\":\"response.output_item.done\",\"output_index\":0,",
            "\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",",
            "\"usage\":{\"input_tokens\":3}}}\n\n",
        );
        let mut seen: Vec<String> = Vec::new();
        let mut listener = |kind: &str, _d: &Value| seen.push(kind.to_string());
        let out = read_stream(lines(stream), Some(&mut listener)).unwrap();
        assert_eq!(out["status"], json!("completed"));
        assert_eq!(out["output"][0]["type"], json!("message"));
        assert_eq!(out["output"][1]["call_id"], json!("c1"));
        assert_eq!(seen[0], "response.created");
    }

    #[test]
    fn responses_stream_replaces_indexed_items_but_preserves_unindexed() {
        // Upstream 738ecdf: a replayed done replaces its index; unindexed
        // items keep arrival order and are never replaced.
        let say = |text: &str| {
            json!({"type": "message", "role": "assistant",
                   "content": [{"type": "output_text", "text": text}]})
        };
        let done = |text: &str, index: Option<i64>| {
            let mut event = json!({"type": "response.output_item.done", "item": say(text)});
            if let Some(index) = index {
                event["output_index"] = json!(index);
            }
            format!("data: {event}\n\n")
        };
        let stream = [
            done("old", Some(1)),
            done("unindexed", None),
            done("first", Some(0)),
            done("updated", Some(1)),
            done("last", None),
            "data: {\"type\":\"response.incomplete\"}\n\n".to_string(),
        ]
        .concat();
        let out = read_stream(lines(&stream), None).unwrap();
        assert_eq!(
            out["output"],
            json!([say("first"), say("updated"), say("unindexed"), say("last")])
        );
        // A replayed function call is one item, so it executes once.
        let call = json!({"type": "function_call", "call_id": "c1", "name": "bash",
                          "arguments": "{\"command\":\"true\"}"});
        let event = json!({"type": "response.output_item.done", "output_index": 0, "item": call});
        let stream = format!(
            "data: {event}\n\ndata: {event}\n\ndata: {{\"type\":\"response.completed\",\"response\":{{}}}}\n\n"
        );
        let out = read_stream(lines(&stream), None).unwrap();
        assert_eq!(out["output"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn responses_read_stream_failures() {
        let failed =
            "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"rate_limit\",\
                      \"message\":\"slow down\"}}}\n\n";
        match read_stream(lines(failed), None) {
            Err(ProviderError::StreamFailure(e)) => {
                assert_eq!(e.code.as_deref(), Some("rate_limit"));
                assert!(e.body.contains("slow down"));
            }
            other => panic!("expected StreamFailure, got {other:?}"),
        }
        let err = "data: {\"type\":\"error\",\"error\":{\"code\":\"boom\"}}\n\n";
        assert!(matches!(
            read_stream(lines(err), None),
            Err(ProviderError::StreamFailure(_))
        ));
        let cut = "data: {\"type\":\"response.created\"}\n\n";
        assert!(matches!(
            read_stream(lines(cut), None),
            Err(ProviderError::StreamInterrupted(_))
        ));
    }

    #[test]
    fn check_json_reply_rejects_error_bodies_and_unfinished_replies() {
        let complete =
            |d: &Map<String, Value>| d.get("status").and_then(Value::as_str) == Some("completed");
        assert!(check_json_reply(json!({"status": "completed", "output": []}), complete).is_ok());
        match check_json_reply(json!({"error": {"code": "bad", "message": "no"}}), complete) {
            Err(ProviderError::StreamFailure(e)) => assert_eq!(e.code.as_deref(), Some("bad")),
            other => panic!("expected StreamFailure, got {other:?}"),
        }
        assert!(matches!(
            check_json_reply(json!({"error": "plain failure"}), complete),
            Err(ProviderError::StreamFailure(_))
        ));
        assert!(matches!(
            check_json_reply(json!({"status": "in_progress"}), complete),
            Err(ProviderError::StreamInterrupted(_))
        ));
        assert!(matches!(
            check_json_reply(json!([1, 2]), complete),
            Err(ProviderError::StreamInterrupted(_))
        ));
    }

    #[test]
    fn retry_after_delta_date_and_clamping() {
        let h = |v: &str| vec![("Retry-After".to_string(), v.to_string())];
        assert_eq!(retry_after_at(&h("2.5"), 0.0), Some(2.5));
        assert_eq!(retry_after_at(&h("-3"), 0.0), Some(0.0));
        assert_eq!(retry_after_at(&h("soon"), 0.0), None);
        assert_eq!(retry_after_at(&[], 0.0), None);
        // Wed, 21 Oct 2015 07:28:00 GMT == 1445412480
        assert_eq!(
            retry_after_at(&h("Wed, 21 Oct 2015 07:28:00 GMT"), 1445412400.0),
            Some(80.0)
        );
        assert_eq!(
            retry_after_at(&h("Wednesday, 21-Oct-15 07:28:00 GMT"), 1445412400.0),
            Some(80.0)
        );
        assert_eq!(
            retry_after_at(&h("Wed Oct 21 07:28:00 2015"), 1445412400.0),
            Some(80.0)
        );
        let lower = vec![("retry-after".to_string(), "7".to_string())];
        assert_eq!(retry_after_at(&lower, 0.0), Some(7.0));
    }

    #[test]
    fn stream_failure_reads_retry_after_ms_from_the_body() {
        let e = StreamFailure::new(
            Some("rate_limit".into()),
            "{\"error\":{\"retry_after_ms\":1500}}".into(),
            None,
        );
        assert_eq!(e.retry_after, Some(1.5));
        assert_eq!(
            e.to_string(),
            "rate_limit: {\"error\":{\"retry_after_ms\":1500}}"
        );
        let http = HttpStatusError {
            status: 429,
            body: "x".into(),
            retry_after: Some(1.0),
        };
        assert_eq!(http.to_string(), "HTTP 429");
    }

    #[test]
    fn image_mime_sniffs_magic_bytes() {
        assert_eq!(image_mime(b"\x89PNG\r\n\x1a\nrest"), "image/png");
        assert_eq!(image_mime(b"\xff\xd8\xff\xe0rest"), "image/jpeg");
        assert_eq!(image_mime(b"GIF89a..."), "image/gif");
        assert_eq!(image_mime(b"RIFF\x00\x00\x00\x00WEBP"), "image/webp");
        assert_eq!(image_mime(b"<html>not an image</html>"), "");
        assert_eq!(image_mime(b""), "");
        assert_eq!(
            data_url("data:image/png;base64,QUJD"),
            Some(("image/png", "QUJD"))
        );
        assert_eq!(data_url("https://example.com/x.png"), None);
    }

    #[test]
    fn responses_body_strips_ids_and_unverifiable_reasoning() {
        let agent = Agent {
            cfg: cfg(
                json!({"model": "gw-gpt-6-astra", "accounts": {"gw-": "team-a"},
                            "reasoning_effort": "high", "reasoning_summary": "auto",
                            "service_tier": "priority", "max_output_tokens": 1234}),
            ),
            prompt: "sys".into(),
            tools: vec![json!({"type": "function", "name": "bash"})],
            items: vec![
                json!({"type": "message", "role": "user", "id": "msg_1",
                       "content": [{"type": "input_text", "text": "hi"}]}),
                json!({"type": "reasoning", "id": "rs_1", "summary": []}),
                json!({"type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": "enc"}),
                json!({"type": "function_call", "id": "fc_1", "call_id": "c1",
                       "name": "bash", "arguments": "{}"}),
            ],
            meta: cfg(json!({"session_id": "sess-1"})),
            ..Agent::default()
        };
        let body = Responses::body(&agent, false);
        assert_eq!(body["model"], json!("gw/gpt-6-astra@team-a"));
        assert_eq!(
            body["reasoning"],
            json!({"effort": "high", "summary": "auto"})
        );
        assert_eq!(body["prompt_cache_key"], json!("sess-1"));
        assert_eq!(body["max_output_tokens"], json!(1234));
        assert_eq!(body["service_tier"], json!("priority"));
        assert_eq!(body["stream"], json!(true));
        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 3); // reasoning without encrypted_content stays behind
        assert!(input.iter().all(|it| it.get("id").is_none()));

        // A ChatGPT sign-in (plan) forces streaming and rejects max_output_tokens.
        let plan_body = Responses::body(&agent, true);
        assert_eq!(plan_body["stream"], json!(true));
        assert!(plan_body.get("max_output_tokens").is_none());
    }

    #[test]
    fn official_sync_responses_phase_and_removed_reasoning() {
        let resp = json!({"output": [
            {"type":"message", "phase":"commentary"},
            {"type":"message", "phase":"final_answer"},
            {"type":"message", "phase":""}, {"type":"message", "phase":null},
            {"type":"message", "phase":false},
            {"type":"reasoning", "id":"new", "encrypted_content":"fixture"}
        ]});
        let (kept, _, _) = Responses::digest(&resp, true);
        assert_eq!(kept[0]["phase"], "commentary");
        assert_eq!(kept[1]["phase"], "final_answer");
        assert!(kept[2..5].iter().all(|v| v.get("phase").is_none()));
        let entries = [
            json!({"type":"reasoning", "action":"removed", "id":"old"}),
            json!({"type":"reasoning", "action":"removed", "id":"new"}),
            json!({"type":"reasoning", "action":"kept", "id":"kept"}),
            json!({"type":"message", "action":"removed", "id":"other"}),
            json!({"type":"reasoning", "action":"removed", "id":""}),
            Value::Null,
        ];
        let removed = Responses::removed_reasoning_ids(&entries, &kept);
        assert_eq!(removed, HashSet::from(["old"]));
        let mut items = vec![
            json!({"type":"message", "id":"old"}),
            json!({"type":"reasoning", "id":"old"}),
        ];
        Responses::prune_removed_reasoning(&mut items, &removed);
        assert_eq!(items, vec![json!({"type":"message", "id":"old"})]);
    }

    #[test]
    fn responses_digest_open_calls_and_strips() {
        let resp = json!({"output": [
            {"type": "reasoning", "id": "rs", "summary": [], "encrypted_content": "enc", "junk": 1},
            {"type": "message", "role": "assistant", "id": "m",
             "content": [{"type": "output_text", "text": "Checking."}]},
            {"type": "function_call", "id": "fc", "call_id": "c1", "name": "bash", "arguments": "{}"},
        ]});
        let (kept, calls, text) = Responses::digest(&resp, true);
        assert_eq!(text, "Checking.");
        assert_eq!(
            calls,
            vec![json!({"call_id": "c1", "name": "bash", "arguments": "{}"})]
        );
        assert!(kept[0].get("junk").is_none());
        let (kept_no_reasoning, _, _) = Responses::digest(&resp, false);
        assert_eq!(kept_no_reasoning.len(), 2);

        let mut items = vec![
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_image", "image_url": "data:,"}]}),
            json!({"type": "reasoning", "encrypted_content": "enc"}),
            json!({"type": "function_call", "call_id": "c1"}),
        ];
        assert_eq!(Responses::open_calls(&items), vec![json!("c1")]);
        assert_eq!(Responses::strip_images(&mut items), 1);
        assert_eq!(items[0]["content"][0]["text"], json!(IMAGE_REMOVED));
        assert_eq!(Responses::strip_reasoning(&mut items), 1);
    }

    #[test]
    fn chat_body_openrouter_cache_reasoning_and_request_extra() {
        let mut agent = vendor_stub(
            "https://openrouter.ai/api/v1",
            "anthropic/claude-sonnet-5-5",
            "low",
        );
        agent.items[1]["reasoning_details"] =
            json!([{"type": "reasoning.encrypted", "data": "enc", "index": 0}]);
        agent.cfg.insert(
            "request_extra".into(),
            json!({"reasoning": {"effort": "high"}}),
        );
        agent.cfg.insert("max_output_tokens".into(), json!(999));
        let body = Chat::body(&agent);
        assert_eq!(body["stream_options"], json!({"include_usage": true}));
        assert_eq!(body["max_tokens"], json!(999));
        // request_extra wins over the effort mapping.
        assert_eq!(body["reasoning"], json!({"effort": "high"}));
        let messages = body["messages"].as_array().unwrap();
        // Cache breakpoints on the first and last message.
        assert_eq!(
            messages[0]["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert_eq!(
            messages.last().unwrap()["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        // OpenRouter keeps reasoning_details for verification.
        assert!(messages
            .iter()
            .any(|m| m.get("reasoning_details").is_some()));

        // A generic compatible server gets no reasoning fields back.
        let mut generic = vendor_stub("https://gateway.example/v1", "some/model", "low");
        generic.items[1]["reasoning_content"] = json!("secret");
        let body = Chat::body(&generic);
        assert!(body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .all(|m| m.get("reasoning_content").is_none()));
        assert!(body.get("reasoning_effort").is_none());
    }

    #[test]
    fn chat_read_stream_aggregates_reasoning_calls_and_usage() {
        let stream = concat!(
            "data: {\"model\":\"m1\",\"choices\":[{\"delta\":{\"reasoning_content\":\"let me \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"look\",\"content\":\"Checking.\",",
            "\"reasoning_details\":[{\"type\":\"reasoning.encrypted\",\"data\":\"en\",\"index\":0}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",",
            "\"function\":{\"name\":\"ba\",\"arguments\":\"{\\\"command\\\":\"},",
            "\"extra_content\":{\"google\":{\"thought_signature\":\"sig\"}}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,",
            "\"function\":{\"name\":\"sh\",\"arguments\":\"\\\"echo hi\\\"}\"}}]},",
            "\"finish_reason\":\"tool_calls\"}],",
            "\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"cost\":0.00125,",
            "\"prompt_tokens_details\":{\"cached_tokens\":40}}}\n\n",
            "data: [DONE]\n\n",
        );
        let mut kinds: Vec<String> = Vec::new();
        let mut listener = |kind: &str, _d: &Value| kinds.push(kind.to_string());
        let out = Chat::read_stream(lines(stream), Some(&mut listener)).unwrap();
        assert_eq!(out["status"], json!("completed"));
        assert_eq!(out["model"], json!("m1"));
        assert_eq!(out["output"]["content"], json!("Checking."));
        assert_eq!(out["output"]["reasoning_content"], json!("let me look"));
        assert_eq!(out["output"]["reasoning_details"][0]["data"], json!("en"));
        let call = &out["output"]["tool_calls"][0];
        assert_eq!(call["id"], json!("c1"));
        assert_eq!(call["function"]["name"], json!("bash"));
        assert_eq!(
            call["function"]["arguments"],
            json!("{\"command\":\"echo hi\"}")
        );
        assert_eq!(
            call["extra_content"]["google"]["thought_signature"],
            json!("sig")
        );
        assert_eq!(out["usage"]["input_tokens"], json!(100));
        assert_eq!(
            out["usage"]["input_tokens_details"]["cached_tokens"],
            json!(40)
        );
        assert_eq!(out["usage"]["cost_usd"], json!(0.00125));
        assert_eq!(
            kinds.first().map(String::as_str),
            Some("response.reasoning_summary_part.added")
        );
        assert_eq!(kinds.last().map(String::as_str), Some("response.completed"));

        let cut = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
        assert!(matches!(
            Chat::read_stream(lines(cut), None),
            Err(ProviderError::StreamInterrupted(_))
        ));
    }

    #[test]
    fn chat_from_json_and_usage_shapes() {
        let out = Chat::from_json(&json!({
            "model": "m", "choices": [{"message": {"content": "hi", "reasoning": "r"},
                                       "finish_reason": "length"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "prompt_cache_hit_tokens": 4,
                      "completion_tokens_details": {"reasoning_tokens": 2}},
        }));
        assert_eq!(out["status"], json!("incomplete"));
        assert_eq!(out["incomplete_details"], json!({"reason": "length"}));
        assert_eq!(out["output"]["reasoning_content"], json!("r"));
        assert_eq!(
            out["usage"]["input_tokens_details"]["cached_tokens"],
            json!(4)
        );
        assert_eq!(
            out["usage"]["output_tokens_details"]["reasoning_tokens"],
            json!(2)
        );
    }

    #[test]
    fn mistral_ids_are_nine_alphanumeric_and_stable() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut map = HashMap::new();
        assert_eq!(mistral_id(Some(&json!("call_1")), &mut map), "call17419");
        assert_eq!(mistral_id(Some(&json!("call_1")), &mut map), "call17419");
        assert_eq!(mistral_id(Some(&json!("a")), &mut map), "aca978112");
        assert_eq!(mistral_id(None, &mut map), "e3b0c4429");
    }

    #[test]
    fn deployment_and_reasoning_setting_rules() {
        assert_eq!(
            deployment(Some(&json!("gw-gpt-6")), Some(&json!({"gw-": "team-a"}))),
            "gw/gpt-6@team-a"
        );
        assert_eq!(
            deployment(Some(&json!("gpt-6")), Some(&json!({"gw-": "team-a"}))),
            "gpt-6"
        );
        assert_eq!(
            deployment(Some(&json!("gw-")), Some(&json!({"gw-": "team-a"}))),
            "gw-"
        );
        assert_eq!(
            chat_sends_reasoning(Some(&json!("off")), "api.deepseek.com", "deepseek-v4", &[]),
            (false, false)
        );
        assert_eq!(
            chat_sends_reasoning(Some(&json!("on")), "gateway.example", "some-model", &[]),
            (true, false)
        );
        assert_eq!(
            chat_sends_reasoning(Some(&json!("auto")), "openrouter.ai", "some-model", &[]),
            (true, false)
        );
        assert_eq!(
            chat_sends_reasoning(Some(&json!("auto")), "gateway.example", "qwen3-max", &[]),
            (true, false)
        );
    }

    #[test]
    fn normalize_parts_repairs_image_wrappers() {
        let items = vec![json!({"role": "user", "content": [
            {"type": "input_text", "text": "look"},
            {"type": "input_image", "image_url": {"image_url": {"url": "data:image/png;base64,QQ=="}},
             "detail": "high"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QQ=="}},
            {"type": "input_image", "image_url": ""},
        ]})];
        let out = Chat::normalize_parts(items);
        let content = out[0]["content"].as_array().unwrap();
        assert_eq!(content[0], json!({"type": "text", "text": "look"}));
        assert_eq!(
            content[1],
            json!({"type": "image_url", "image_url":
                                      {"url": "data:image/png;base64,QQ==", "detail": "high"}})
        );
        assert_eq!(
            content[2]["image_url"]["url"],
            json!("data:image/png;base64,QQ==")
        );
        assert_eq!(content[3]["type"], json!("text"));
    }

    /// The consuming Chat pipeline edits its one owned copy in place; the bytes
    /// must stay exactly what the cloning pipeline produced, key order included.
    #[test]
    fn chat_consuming_pipeline_is_byte_identical() {
        let items = vec![
            json!({"role": "user", "content": [
                {"cache_control": {"type": "ephemeral"}, "type": "text",
                 "text": "hi \" \\ \t \u{1f980}"},
                {"type": "input_text", "text": "look", "extra": 1,
                 "cache_control": {"type": "ephemeral"}},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,QQ==", "detail": "low"},
                 "cache_control": {"type": "ephemeral"}},
                {"type": "input_image", "image_url": "https://example.com/y.png",
                 "detail": "high"},
                {"type": "image", "source": {"type": "base64",
                 "media_type": "image/png", "data": "QQ=="}},
                {"type": "input_image", "image_url": "",
                 "cache_control": {"type": "ephemeral"}},
                "plain", 42], "x": 1}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash",
                 "arguments": "{\"command\":\"echo \u{1f980}\"}"}}],
                "reasoning_content": "r"}),
            json!({"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "output_text", "text": "done"}]}),
            json!({"role": "user", "content": []}),
            json!({"role": "user", "content": ""}),
        ];
        let expected = vec![
            json!({"role": "user", "content": [
                {"cache_control": {"type": "ephemeral"}, "type": "text",
                 "text": "hi \" \\ \t \u{1f980}"},
                {"type": "text", "text": "look",
                 "cache_control": {"type": "ephemeral"}},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,QQ==", "detail": "low"},
                 "cache_control": {"type": "ephemeral"}},
                {"type": "image_url",
                 "image_url": {"url": "https://example.com/y.png", "detail": "high"}},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,QQ=="}},
                {"type": "text",
                 "text": "[harness] image not sent: missing or invalid image URL or source.",
                 "cache_control": {"type": "ephemeral"}},
                "plain", 42], "x": 1}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash",
                 "arguments": "{\"command\":\"echo \u{1f980}\"}"}}],
                "reasoning_content": "r"}),
            json!({"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "text", "text": "done"}]}),
            json!({"role": "user", "content": []}),
            json!({"role": "user", "content": ""}),
        ];
        assert_eq!(
            serde_json::to_string(&Chat::normalize_parts(items)).unwrap(),
            serde_json::to_string(&expected).unwrap()
        );
        let marked = chat_mark_anthropic_cache(vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}),
        ]);
        assert_eq!(
            serde_json::to_string(&marked).unwrap(),
            serde_json::to_string(&vec![
                json!({"role": "system", "content": [
                    {"type": "text", "text": "sys",
                     "cache_control": {"type": "ephemeral"}}]}),
                json!({"role": "user", "content": [
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": "b",
                     "cache_control": {"type": "ephemeral"}}]}),
            ])
            .unwrap()
        );
        // Empty content is left alone.
        assert_eq!(
            chat_mark_anthropic_cache(vec![json!({"role": "user", "content": ""})]),
            vec![json!({"role": "user", "content": ""})]
        );
    }

    #[test]
    fn timeouts_follow_the_config() {
        assert_eq!(response_timeout(&cfg(json!({}))), 300.0);
        assert_eq!(
            response_timeout(&cfg(json!({"stream_idle_timeout_ms": 5000}))),
            5.0
        );
        assert_eq!(
            stall_timeout(&cfg(json!({"stream_idle_timeout_ms": 5000}))),
            20.0
        );
    }

    fn thinking_block(text: &str, signature: &str) -> Value {
        json!({"type": "thinking", "thinking": text, "signature": signature})
    }

    fn tool_use_block(name: &str, n: i64, input: Value) -> Value {
        json!({"type": "tool_use", "id": format!("toolu_{name}_{n}"), "name": name, "input": input})
    }

    fn anthropic_agent(model: &str, items: Vec<Value>) -> Agent {
        Agent {
            cfg: cfg(json!({"model": model, "reasoning_effort": "high"})),
            prompt: "p".into(),
            tools: vec![],
            items,
            ..Agent::default()
        }
    }

    /// test_anthropic_transcript_helpers.
    #[test]
    fn anthropic_transcript_helpers() {
        let msg = Anthropic::user(&[
            json!({"type": "input_text", "text": "look"}),
            json!({"type": "input_image", "image_url": "data:image/png;base64,QUJD"}),
        ]);
        assert_eq!(
            msg,
            json!({"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}]})
        );
        let mut items = vec![
            msg.clone(),
            json!({"role": "assistant", "content": [
                thinking_block("x", "s"),
                tool_use_block("bash", 1, json!({"command": "a"})),
                tool_use_block("bash", 2, json!({"command": "b"}))]}),
            Anthropic::tool_result("toolu_bash_1", "ok"),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "x", "content": [msg["content"][1].clone()]}]}),
        ];
        assert_eq!(Anthropic::open_calls(&items), vec![json!("toolu_bash_2")]);
        assert_eq!(Anthropic::strip_images(&mut items), 2);
        assert!(!serde_json::to_string(&items)
            .unwrap()
            .contains("\"type\":\"image\""));
        assert_eq!(Anthropic::strip_reasoning(&mut items), 1);
        assert!(items[1]["content"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b["type"] != "thinking"));

        let haiku = Anthropic::params(&anthropic_agent("claude-haiku-4-5", vec![]));
        assert!(
            haiku.get("thinking").is_none()
                && haiku.get("output_config").is_none()
                && haiku.get("betas").is_none()
                && haiku["max_tokens"] == json!(64000)
        );
        // Notes: a system message after a user message, merged into one that ends the list; user text where
        // not taken.
        let mut a = anthropic_agent(
            "claude-opus-5-5",
            vec![json!({"role": "user", "content": "hi"})],
        );
        Anthropic::add_note(&mut a, "one");
        Anthropic::add_note(&mut a, "two");
        assert_eq!(
            a.items[1..],
            [json!({"role": "system", "content": "one\ntwo"})]
        );
        let mut s5 = anthropic_agent(
            "claude-sonnet-5",
            vec![
                json!({"role": "user", "content": "hi"}),
                json!({"role": "system", "content": "old"}),
            ],
        );
        Anthropic::add_note(&mut s5, "three");
        assert_eq!(
            s5.items.last().unwrap(),
            &json!({"role": "user", "content": [{"type": "text", "text": "three"}]})
        );
        assert_eq!(
            Anthropic::params(&s5)["messages"][1],
            json!({"role": "user", "content": "old"}) // on the wire only
        );
        // A system message must precede an assistant message or end the list.
        let mut o = anthropic_agent(
            "claude-opus-5-5",
            vec![
                json!({"role": "user", "content": "hi"}),
                json!({"role": "system", "content": "status"}),
                json!({"role": "user", "content": "next"}),
                json!({"role": "system", "content": "last"}),
            ],
        );
        let sent = Anthropic::params(&o)["messages"].clone();
        let roles: Vec<&str> = sent
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["user", "user", "user", "system"]);
        assert_eq!(o.items[1]["role"], json!("system"));
        o.items
            .push(json!({"role": "assistant", "content": [{"type": "text", "text": "ok"}]}));
        assert_eq!(
            Anthropic::params(&o)["messages"][3]["role"],
            json!("system")
        );
        // A tool call left without a result gets an error result right after its assistant message.
        let mut calls = vec![
            json!({"role": "user", "content": "go"}),
            json!({"role": "assistant", "content": [tool_use_block("bash", 1, json!({"command": "a"}))]}),
            json!({"role": "system", "content": "status"}),
        ];
        assert_eq!(Anthropic::pair_calls(&mut calls, "none"), 1);
        assert_eq!(Anthropic::pair_calls(&mut calls, "none"), 0);
        assert_eq!(
            calls[2],
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_bash_1", "content": "none",
                 "is_error": true}]})
        );
        // Cache breakpoints: where earlier requests ended, never on the last message or a thinking block.
        let msgs = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "a"}]}),
            json!({"role": "assistant", "content": [thinking_block("t", "s")]}),
            json!({"role": "user", "content": [{"type": "text", "text": "b"}]}),
            json!({"role": "user", "content": [{"type": "text", "text": "c"}]}),
        ];
        assert_eq!(Anthropic::cache_points(&[2, 3, 4], &msgs), vec![0, 2]);
    }

    /// test_anthropic_joins_only_messages_made_of_tool_results, plus sendable/digest/tools.
    #[test]
    fn anthropic_joins_only_tool_result_messages_and_digest() {
        let result = |n: i64| {
            json!({"type": "tool_result", "tool_use_id": format!("toolu_bash_{n}"),
                   "content": n.to_string()})
        };
        let text = |t: &str| json!({"type": "text", "text": t});
        let items = vec![
            json!({"role": "user", "content": [text("task")]}),
            json!({"role": "user", "content": [text("more")]}),
            json!({"role": "assistant", "content": [
                tool_use_block("bash", 1, json!({"command": "x"})),
                tool_use_block("bash", 2, json!({"command": "x"})),
                tool_use_block("bash", 3, json!({"command": "x"}))]}),
            json!({"role": "user", "content": [result(1)]}),
            json!({"role": "user", "content": [result(2)]}),
            json!({"role": "user", "content": [result(3), text("a note next to its result")]}),
            json!({"role": "user", "content": [text("status")]}),
        ];
        let before = serde_json::to_string(&items).unwrap();
        let mut agent = anthropic_agent("claude-opus-5-5", items.clone());
        agent.cfg.insert("workdir".into(), json!("/tmp"));
        let sent = Anthropic::params(&agent)["messages"].clone();
        let lens: Vec<usize> = sent
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["content"].as_array().unwrap().len())
            .collect();
        assert_eq!(lens, [1, 1, 3, 2, 2, 1]);
        assert_eq!(sent[3]["content"], json!([result(1), result(2)]));
        assert_eq!(sent[4], items[5]);
        assert_eq!(serde_json::to_string(&items).unwrap(), before); // transcript not rewritten

        // sendable drops unsigned thinking / empty text / empty messages, keeps the rest verbatim.
        let messy = vec![
            json!({"role": "assistant", "content": [
                {"type": "thinking", "thinking": "cut"},
                {"type": "redacted_thinking"},
                text(""),
                text("kept")]}),
            json!({"role": "user", "content": []}),
            json!({"role": "user", "content": ""}),
            json!({"role": "system", "content": "note"}),
        ];
        assert_eq!(
            Anthropic::sendable(messy),
            vec![
                json!({"role": "assistant", "content": [text("kept")]}),
                json!({"role": "system", "content": "note"}),
            ]
        );

        let resp = json!({"stop_reason": "tool_use", "output": [
            thinking_block("hmm", "sig"),
            {"type": "text", "text": "Checking.", "citations": null},
            tool_use_block("bash", 1, json!({"command": "ls"}))]});
        let (appended, calls, reply) = Anthropic::digest(&resp, true);
        assert_eq!(reply, "Checking.");
        assert_eq!(appended[0]["content"][1], text("Checking.")); // null fields cleaned
        assert_eq!(
            calls,
            vec![json!({"call_id": "toolu_bash_1", "name": "bash",
                        "arguments": "{\"command\": \"ls\"}", "invalid": null})]
        );
        let (appended, _, _) = Anthropic::digest(&resp, false);
        assert_eq!(appended[0]["content"].as_array().unwrap().len(), 2);
        let cut = json!({"stop_reason": "max_tokens",
                         "output": [tool_use_block("bash", 1, json!({}))]});
        assert!(Anthropic::digest(&cut, true).1[0]["invalid"]
            .as_str()
            .unwrap()
            .contains("cut off"));

        assert_eq!(
            Anthropic::tools(&[json!({"name": "bash", "description": "run",
                                      "parameters": {"type": "object"}})]),
            vec![json!({"name": "bash", "description": "run",
                        "input_schema": {"type": "object"}, "eager_input_streaming": true})]
        );
    }

    /// The consuming pipeline edits its one owned copy in place; the bytes must
    /// stay exactly what the cloning pipeline produced, key order included.
    #[test]
    fn anthropic_consuming_pipeline_is_byte_identical() {
        let items = vec![
            json!({"role": "user", "content": [
                {"type": "text", "text": "quote \" backslash \\ tab\t emoji 🦀"},
                {"type": "image", "path": "freehand-missing-xyz.png",
                 "cache_control": {"type": "ephemeral"}}]}),
            json!({"role": "assistant", "content": [
                {"type": "thinking", "thinking": "cut"},
                {"type": "text", "text": ""},
                {"type": "text", "text": "kept"}]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "image",
                     "source": {"type": "url", "url": "https://example.com/a.png"},
                     "cache_control": {"type": "ephemeral"}}],
                 "is_error": false}], "x": 1}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t2", "content": "done"}]}),
            json!({"role": "system", "content": "note"}),
        ];
        let out = Anthropic::materialize_images(
            Anthropic::joined_results(Anthropic::sendable(items)),
            "/tmp",
        );
        let expected = vec![
            json!({"role": "user", "content": [
                {"type": "text", "text": "quote \" backslash \\ tab\t emoji 🦀"},
                {"type": "text",
                 "text": "[harness] image not sent: image does not exist or is not a regular file.",
                 "cache_control": {"type": "ephemeral"}}]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "kept"}]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "image",
                     "source": {"type": "url", "url": "https://example.com/a.png"},
                     "cache_control": {"type": "ephemeral"}}],
                 "is_error": false},
                {"type": "tool_result", "tool_use_id": "t2", "content": "done"}], "x": 1}),
            json!({"role": "system", "content": "note"}),
        ];
        assert_eq!(
            serde_json::to_string(&out).unwrap(),
            serde_json::to_string(&expected).unwrap()
        );
    }

    #[test]
    fn anthropic_params_thinking_effort_and_from_json() {
        let mut agent = anthropic_agent(
            "gw-claude-opus-5-5",
            vec![json!({"role": "user", "content": "hi"})],
        );
        agent
            .cfg
            .insert("accounts".into(), json!({"gw-": "team-a"}));
        agent.cfg.insert("reasoning_summary".into(), json!(true));
        agent.cfg.insert("parallel_tool_calls".into(), json!(false));
        let params = Anthropic::params(&agent);
        assert_eq!(params["model"], json!("gw/claude-opus-5-5@team-a"));
        assert_eq!(params["max_tokens"], json!(MAX_TOKENS));
        assert_eq!(params["system"], json!("p"));
        assert_eq!(params["cache_control"], json!({"type": "ephemeral"}));
        assert_eq!(
            params["thinking"],
            json!({"type": "adaptive", "display": "summarized"})
        );
        assert_eq!(params["output_config"], json!({"effort": "high"}));
        assert_eq!(
            params["tool_choice"],
            json!({"type": "auto", "disable_parallel_tool_use": true})
        );
        // Key order matches the Python dict (preserve_order).
        let keys: Vec<&str> = params
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            [
                "model",
                "max_tokens",
                "system",
                "messages",
                "tools",
                "cache_control",
                "thinking",
                "output_config",
                "tool_choice"
            ]
        );

        agent.cfg.insert("reasoning_effort".into(), json!("none"));
        agent.cfg.insert("max_output_tokens".into(), json!(4096));
        let params = Anthropic::params(&agent);
        assert_eq!(params["thinking"], json!({"type": "disabled"}));
        assert!(params.get("output_config").is_none());
        assert_eq!(params["max_tokens"], json!(4096));

        let done = Anthropic::from_json(&json!({
            "content": [{"type": "text", "text": "hi"}], "model": "claude-opus-5-5",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 3,
                      "cache_creation_input_tokens": 2, "output_tokens": 5}}))
        .unwrap();
        assert_eq!(done["status"], json!("completed"));
        assert_eq!(done["incomplete_details"], Value::Null);
        assert_eq!(done["usage"]["input_tokens"], json!(15));
        assert_eq!(
            done["usage"]["input_tokens_details"],
            json!({"cached_tokens": 3, "cache_write_tokens": 2})
        );
        let refused = Anthropic::from_json(&json!({
            "content": [], "stop_reason": "refusal",
            "stop_details": {"type": "refusal", "category": "x"}, "usage": {}}))
        .unwrap();
        assert_eq!(refused["refusal"]["category"], json!("x"));
        assert_eq!(refused["incomplete_details"]["reason"], json!("refusal"));
        // No stop_reason: a cut stream, not a reply.
        assert!(matches!(
            Anthropic::from_json(&json!({"content": []})),
            Err(ProviderError::StreamInterrupted(_))
        ));
    }

    #[test]
    fn anthropic_relay_and_materialize_images() {
        let mut kinds: HashMap<i64, String> = HashMap::new();
        let mut events: Vec<(String, Value)> = Vec::new();
        let mut cancels = 0;
        {
            let mut listener = |kind: &str, payload: &Value| {
                events.push((kind.to_string(), payload.clone()));
            };
            let mut check = || cancels += 1;
            for event in [
                json!({"type": "content_block_start", "index": 0,
                       "content_block": {"type": "thinking"}}),
                json!({"type": "content_block_delta", "index": 0,
                       "delta": {"type": "thinking_delta", "thinking": "hm"}}),
                json!({"type": "content_block_stop", "index": 0}),
                json!({"type": "content_block_start", "index": 1,
                       "content_block": {"type": "text"}}),
                json!({"type": "content_block_delta", "index": 1,
                       "delta": {"type": "text_delta", "text": "hi"}}),
                json!({"type": "content_block_delta", "index": 1,
                       "delta": {"type": "input_json_delta", "partial_json": "{"}}),
                json!({"type": "content_block_stop", "index": 1}),
                json!({"type": "message_stop"}),
            ] {
                Anthropic::relay(&event, &mut kinds, Some(&mut listener), &mut check);
            }
        }
        let names: Vec<&str> = events.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            names,
            [
                "response.reasoning_summary_part.added",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_part.done",
                "response.output_text.delta",
                "response.output_item.done",
                "response.completed",
            ]
        );
        assert_eq!(events[1].1, json!({"delta": "hm"}));
        assert_eq!(cancels, 1); // the input_json_delta only checks for cancel

        let dir = std::env::temp_dir().join(format!("freehand-rs-mat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        use base64::Engine as _;
        std::fs::write(
            dir.join("a.png"),
            base64::engine::general_purpose::STANDARD
                .decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII=")
                .unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("b.txt"), b"not an image").unwrap();
        let items = vec![json!({"role": "user", "content": [
            {"type": "image", "path": "a.png", "cache_control": {"type": "ephemeral"}},
            {"type": "image", "path": "b.txt"},
            {"type": "image", "path": "missing.png"},
            {"type": "image"},
            {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
            {"type": "tool_result", "tool_use_id": "t", "content": [
                {"type": "image", "path": "a.png"}]},
        ]})];
        let out = Anthropic::materialize_images(items.clone(), dir.to_str().unwrap());
        let content = out[0]["content"].as_array().unwrap();
        assert_eq!(content[0]["source"]["media_type"], json!("image/png"));
        assert_eq!(
            content[0]["source"]["data"],
            json!("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII=")
        );
        assert_eq!(content[0]["cache_control"], json!({"type": "ephemeral"}));
        assert!(content[1]["text"]
            .as_str()
            .unwrap()
            .contains("not a supported PNG"));
        assert!(content[2]["text"]
            .as_str()
            .unwrap()
            .contains("does not exist or is not a regular file"));
        assert!(content[3]["text"]
            .as_str()
            .unwrap()
            .contains("missing or invalid source"));
        assert_eq!(content[4], items[0]["content"][4]); // valid source kept verbatim
        assert_eq!(content[5]["content"][0]["type"], json!("image"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn anthropic_client_plan_vertex_and_loopback() {
        let plan = anthropic_client_plan(
            "https://aiplatform.googleapis.com/v1/projects/proj/locations/global",
            true,
        )
        .unwrap();
        assert_eq!(plan.base_url, "https://aiplatform.googleapis.com/v1");
        assert_eq!(
            plan.vertex,
            Some(("proj".to_string(), "global".to_string()))
        );
        assert!(!plan.loopback_no_proxy);
        assert!(anthropic_client_plan("https://api.anthropic.com", true).is_err());
        let local = anthropic_client_plan("http://127.0.0.1:4000", false).unwrap();
        assert!(local.loopback_no_proxy && local.vertex.is_none());
        assert_eq!(local.base_url, "http://127.0.0.1:4000");
    }

    /// test_transcripts_convert_between_responses_and_messages + the ID sanitizer test.
    #[test]
    fn transcripts_convert_between_formats() {
        let img = "data:image/png;base64,QUJD";
        let responses = vec![
            json!({"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": img}]}),
            json!({"type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": []}),
            json!({"type": "message", "role": "assistant", "id": "msg_1",
                   "content": [{"type": "output_text", "text": "Checking."}]}),
            json!({"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "bash",
                   "arguments": "{\"command\": \"ls\"}"}),
            json!({"type": "function_call_output", "call_id": "call_1",
                   "output": "a.txt\n[exit 0, 0.0s]"}),
            json!({"type": "message", "role": "developer",
                   "content": [{"type": "input_text", "text": "[harness] turn 1"}]}),
        ];
        let mut claude = convert(&responses, RESPONSES, ANTHROPIC).unwrap();
        assert_eq!(
            claude,
            vec![
                json!({"role": "user", "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                  "data": "QUJD"}}]}),
                json!({"role": "assistant", "content": [
                    {"type": "text", "text": "Checking."},
                    {"type": "tool_use", "id": "call_1", "name": "bash",
                     "input": {"command": "ls"}}]}),
                json!({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_1",
                     "content": "a.txt\n[exit 0, 0.0s]"}]}),
                json!({"role": "system", "content": "[harness] turn 1"}),
            ]
        );
        claude[1]["content"]
            .as_array_mut()
            .unwrap()
            .insert(0, thinking_block("hmm", "sig"));
        let back = convert(&claude, ANTHROPIC, RESPONSES).unwrap();
        assert_eq!(
            back,
            vec![
                json!({"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": img}]}),
                json!({"type": "message", "role": "assistant",
                       "content": [{"type": "output_text", "text": "Checking."}]}),
                json!({"type": "function_call", "call_id": "call_1", "name": "bash",
                       "arguments": "{\"command\": \"ls\"}"}),
                json!({"type": "function_call_output", "call_id": "call_1",
                       "output": "a.txt\n[exit 0, 0.0s]"}),
                json!({"type": "message", "role": "developer",
                       "content": [{"type": "input_text", "text": "[harness] turn 1"}]}),
            ]
        );
        let chat = convert(&back, RESPONSES, CHAT).unwrap();
        assert_eq!(
            chat,
            vec![
                json!({"role": "user", "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": img}}]}),
                json!({"role": "assistant", "content": "Checking.", "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}}]}),
                json!({"role": "tool", "tool_call_id": "call_1",
                       "content": "a.txt\n[exit 0, 0.0s]"}),
                json!({"role": "user", "content": "[harness] turn 1"}),
            ]
        );
        assert_eq!(
            convert(&chat, CHAT, ANTHROPIC).unwrap(),
            vec![
                json!({"role": "user", "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                  "data": "QUJD"}}]}),
                json!({"role": "assistant", "content": [
                    {"type": "text", "text": "Checking."},
                    {"type": "tool_use", "id": "call_1", "name": "bash",
                     "input": {"command": "ls"}}]}),
                json!({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_1",
                     "content": "a.txt\n[exit 0, 0.0s]"}]}),
                json!({"role": "user", "content": [{"type": "text", "text": "[harness] turn 1"}]}),
            ]
        );
        assert!(convert(&back, RESPONSES, "unknown").is_none());
        assert!(convert(&back, "unknown", RESPONSES).is_none());
        assert_eq!(convert(&back, RESPONSES, RESPONSES).unwrap(), back);

        // IDs outside the Messages pattern are sanitized, stably, and paired with their result.
        let bad_id = format!("call_abc|item_xyz_{}", "0".repeat(80));
        let items = vec![
            json!({"type": "function_call", "call_id": bad_id, "name": "bash",
                   "arguments": "{\"command\": \"pwd\"}"}),
            json!({"type": "function_call_output", "call_id": bad_id, "output": "/tmp"}),
        ];
        let claude = convert(&items, RESPONSES, ANTHROPIC).unwrap();
        let tid = claude[0]["content"][0]["id"].as_str().unwrap();
        assert!(tid.len() <= 64 && !tid.contains('|'));
        assert_eq!(claude[1]["content"][0]["tool_use_id"], json!(tid));
        let again = convert(&items, RESPONSES, ANTHROPIC).unwrap();
        assert_eq!(again[0]["content"][0]["id"], json!(tid)); // sha256-based: stable
    }

    /// test_copilot_transcripts_convert_to_other_providers + the send guard (test_invalid_copilot_settings...).
    #[test]
    fn copilot_guard_body_notify_and_convert() {
        let items = vec![json!({"role": "user", "content": "hello"})];
        for target in [CHAT, RESPONSES, ANTHROPIC] {
            let converted = convert(&items, COPILOT, target).unwrap();
            assert_eq!(convert(&converted, target, COPILOT).unwrap(), items);
        }
        assert!(Copilot::validate(&cfg(json!({}))).is_ok());
        assert!(Copilot::validate(&cfg(json!({"auth": "auto",
                                              "api_base": "https://api.githubcopilot.com/"})))
        .is_ok());
        for extra in [
            json!({"auth": "none"}),
            json!({"auth": "chatgpt"}),
            json!({"api_base": "https://example.com"}),
            json!({"request_extra": {"model": "bad"}}),
            json!({"gateway": {"api_base": "https://example.com"}}),
            json!({"max_output_tokens": 100}),
        ] {
            let err = Copilot::validate(&cfg(extra)).unwrap_err();
            assert_eq!(err.status, 400);
            assert!(err.body.contains("official SDK"));
        }
        let mut agent = anthropic_agent("gpt-6", items.clone());
        agent.tools = vec![json!({"name": "bash"})];
        assert_eq!(
            Copilot::request_body(&agent),
            json!({"model": "gpt-6", "prompt": "p", "items": items,
                   "tools": [{"name": "bash"}], "effort": "high"})
        );
        assert_eq!(
            Copilot::notify(&json!({"event": "response.output_text.delta",
                                    "data": {"delta": "hi"}})),
            Some((
                "response.output_text.delta".to_string(),
                json!({"delta": "hi"})
            ))
        );
        assert_eq!(Copilot::notify(&json!({"data": {}})), None);
        assert_eq!(Copilot::note("n"), Chat::note("n")); // inherited Chat shape
    }

    /// A fake SDK adapter for Copilot::send: records the call body, streams one delta,
    /// and returns a finished reply (or an error, when *script* says so).
    fn copilot_agent(script: &str) -> (Agent, std::path::PathBuf) {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "freehand-rs-copilot-send-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fake_bridge.py");
        std::fs::write(&path, script).unwrap();
        let mut agent = anthropic_agent("gpt-6", vec![json!({"role": "user", "content": "hello"})]);
        agent.copilot_bridge = Some(crate::copilot::Bridge::with_config(
            crate::copilot::BridgeConfig {
                command: vec![
                    "python3".into(),
                    "-u".into(),
                    path.to_string_lossy().into_owned(),
                ],
                home: dir.clone(),
                available: Some(true),
                ..crate::copilot::BridgeConfig::default()
            },
        ));
        (agent, dir)
    }

    #[tokio::test]
    async fn provider_client_does_not_follow_redirects() {
        let (base, requests) = serve(Arc::new(|index, _req, mut stream| {
            Box::pin(async move {
                let body = if index == 0 {
                    reply_with(307, "text/plain", "", &[("Location", "/elsewhere")])
                } else {
                    reply(200, "text/plain", "followed")
                };
                let _ = stream.write_all(&body).await;
            })
        }))
        .await;
        let ctx = SendCtx::default();
        let client = build_client(&ctx, &PostOptions::default(), Duration::from_secs(5));
        let response = client
            .post(format!("{base}/v1/messages"))
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 307);
        assert_eq!(requests.lock().unwrap().len(), 1, "redirect was followed");
    }

    #[tokio::test]
    async fn api_redirect_is_a_status_error_with_the_final_address_wording() {
        // Responses (default options) and Anthropic alike: a 3xx is not followed and
        // its body is replaced by the configure-the-final-address wording.
        let (url, requests) = serve(static_handler(vec![reply_with(
            307,
            "text/plain",
            "moved",
            &[("Location", "/elsewhere")],
        )]))
        .await;
        let mut agent = send_agent(&format!("{url}/v1"), json!({}));
        let err = Responses::send(&mut agent, &mut SendCtx::default(), Some("k"), "api_key")
            .await
            .unwrap_err();
        match err {
            ProviderError::HttpStatus(e) => {
                assert_eq!(e.status, 307);
                assert_eq!(e.body, REDIRECT_ERROR);
                assert_eq!(e.retry_after, None);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(requests.lock().unwrap().len(), 1, "redirect was followed");

        let (url, requests) = serve(static_handler(vec![reply_with(
            302,
            "text/plain",
            "moved",
            &[("Location", "/elsewhere")],
        )]))
        .await;
        let mut agent = anthropic_send_agent(&url);
        let err = Anthropic::send(&mut agent, &mut SendCtx::default(), Some("k"), "api_key")
            .await
            .unwrap_err();
        match err {
            ProviderError::HttpStatus(e) => {
                assert_eq!(e.status, 302);
                assert_eq!(e.body, REDIRECT_ERROR);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(requests.lock().unwrap().len(), 1, "redirect was followed");
    }

    #[tokio::test]
    async fn copilot_send_streams_notifications_and_returns_the_reply() {
        let (mut agent, dir) = copilot_agent(
            "import sys, json\n\
             for line in sys.stdin:\n\
             \x20   request = json.loads(line)\n\
             \x20   assert request['operation'] == 'call'\n\
             \x20   assert request['model'] == 'gpt-6' and request['items'][0]['content'] == 'hello'\n\
             \x20   print(json.dumps({'event': 'response.output_text.delta', 'data': {'delta': 'hi'}}), flush=True)\n\
             \x20   print(json.dumps({'result': {'output': {'role': 'assistant', 'content': 'hi'},\n\
             \x20       'usage': {'input_tokens': 3, 'output_tokens': 1}, 'model': 'gpt-6',\n\
             \x20       'status': 'completed'}}), flush=True)\n",
        );
        let mut events: Vec<(String, Value)> = Vec::new();
        let mut sent: Vec<(Value, String)> = Vec::new();
        let result = {
            let mut on_stream =
                |kind: &str, data: &Value| events.push((kind.to_string(), data.clone()));
            let mut sending = |body: &Value, key: &str, _: Option<&[usize]>| {
                sent.push((body.clone(), key.to_string()))
            };
            let mut ctx = SendCtx {
                on_stream: Some(&mut on_stream),
                sending: Some(&mut sending),
                ..SendCtx::default()
            };
            Copilot::send(&mut agent, &mut ctx, None, "copilot").await
        };
        let result = result.unwrap();
        assert_eq!(result["output"]["content"], "hi");
        assert_eq!(result["status"], "completed");
        assert_eq!(
            events,
            vec![(
                "response.output_text.delta".to_string(),
                json!({"delta": "hi"})
            )]
        );
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].1, "items");
        assert_eq!(sent[0].0["model"], "gpt-6");
        assert_eq!(agent.last_transport, "copilot-sdk");
        assert!(agent.response_started);
        // The subprocess is reused across sends, and close() stops it.
        let pid = agent.copilot_bridge.as_ref().unwrap().process_id();
        assert!(pid.is_some());
        Copilot::close(&agent);
        assert_eq!(agent.copilot_bridge.as_ref().unwrap().process_id(), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn copilot_send_maps_adapter_errors_and_never_starts_for_bad_settings() {
        let (mut agent, dir) = copilot_agent(
            "import sys, json\n\
             for line in sys.stdin:\n\
             \x20   print(json.dumps({'error': 'Not signed in with GitHub Copilot.', 'status': 401}), flush=True)\n",
        );
        let mut ctx = SendCtx::default();
        let err = Copilot::send(&mut agent, &mut ctx, None, "copilot")
            .await
            .unwrap_err();
        match err {
            ProviderError::HttpStatus(e) => {
                assert_eq!(e.status, 401);
                assert!(e.body.contains("Not signed in"), "{}", e.body);
            }
            other => panic!("expected HTTP status error, got {other:?}"),
        }
        std::fs::remove_dir_all(&dir).unwrap();

        // test_invalid_copilot_settings_never_start_the_adapter.
        let (mut agent, dir) = copilot_agent("import time\ntime.sleep(30)\n");
        agent
            .cfg
            .insert("api_base".into(), json!("https://example.com"));
        let mut ctx = SendCtx::default();
        let err = Copilot::send(&mut agent, &mut ctx, None, "copilot")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("HTTP 400"), "{err}");
        assert_eq!(
            agent.copilot_bridge.as_ref().unwrap().process_id(),
            None,
            "rejected before starting the SDK"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn copilot_send_cancellation_kills_the_adapter() {
        let (mut agent, dir) = copilot_agent("import time\ntime.sleep(30)\n");
        let cancel = CancellationToken::new();
        cancel.cancel();
        let mut ctx = SendCtx {
            cancel,
            ..SendCtx::default()
        };
        let err = Copilot::send(&mut agent, &mut ctx, None, "copilot")
            .await
            .unwrap_err();
        assert_eq!(err, ProviderError::Cancelled);
        assert_eq!(agent.copilot_bridge.as_ref().unwrap().process_id(), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn copilot_send_applies_measured_window_and_context_tokens() {
        // Upstream 25f2c75: the bridge's _provider_context_window is stored in
        // meta and capped by the configured ceiling; a later, larger limit is
        // not stuck behind the first measurement. _provider_context_tokens is
        // the imported context size account() reports, not billed input.
        let (mut agent, dir) = copilot_agent(
            "import sys, json\n\
             limits = iter([128000, 272000, '200000'])\n\
             for line in sys.stdin:\n\
             \x20   request = json.loads(line)\n\
             \x20   print(json.dumps({'result': {'output': {'role': 'assistant', 'content': 'ok'},\n\
             \x20       'usage': {'input_tokens': 6230, 'output_tokens': 3}, 'model': request['model'],\n\
             \x20       'status': 'completed', '_provider_context_window': next(limits),\n\
             \x20       '_provider_context_tokens': 198000}}), flush=True)\n",
        );
        agent.cfg.insert("provider".into(), json!(COPILOT));
        agent.provider = Provider::Copilot;
        agent.cfg.insert("context_window".into(), json!(1048576));
        let mut ctx = SendCtx::default();
        let result = Copilot::send(&mut agent, &mut ctx, None, "copilot")
            .await
            .unwrap();
        assert_eq!(
            agent.meta["copilot_window"],
            json!({"model": "gpt-6", "limit": 128000})
        );
        assert_eq!(agent.cfg["context_window"], json!(128000));
        agent.account(&result);
        assert_eq!(agent.meta["last_context_tokens"], json!(198000));
        assert_eq!(agent.meta["input_tokens"], json!(6230));
        assert!(
            agent
                .status_line()
                .contains("context 198,000 / 128,000 tokens"),
            "{}",
            agent.status_line()
        );
        // Tool output after the call raises the status estimate, unbilled.
        agent.context_est = Some(198000 + 1500);
        assert!(agent
            .status_line()
            .contains("context 199,500 / 128,000 tokens"));
        let mut ctx = SendCtx::default();
        Copilot::send(&mut agent, &mut ctx, None, "copilot")
            .await
            .unwrap();
        assert_eq!(agent.cfg["context_window"], json!(272000));
        // A non-int limit is not a measurement.
        let mut ctx = SendCtx::default();
        Copilot::send(&mut agent, &mut ctx, None, "copilot")
            .await
            .unwrap();
        assert_eq!(agent.cfg["context_window"], json!(272000));
        assert_eq!(agent.meta["copilot_window"]["limit"], json!(272000));
        Copilot::close(&agent);
        std::fs::remove_dir_all(&dir).unwrap();

        // Resume: apply_window restores the same-model measurement under the
        // configured ceiling (string ceilings parse, as Python int() did);
        // another model's sample does not apply.
        for (configured, expected) in [
            (json!(1048576), 200000),
            (Value::Null, 200000),
            (json!(80000), 80000),
            (json!("80000"), 80000),
        ] {
            let mut agent = anthropic_agent("test", vec![]);
            agent.cfg.insert("context_window".into(), configured);
            agent.meta.insert(
                "copilot_window".into(),
                json!({"model": "test", "limit": 200000}),
            );
            Copilot::apply_window(&mut agent);
            assert_eq!(agent.cfg["context_window"], json!(expected));
        }
        let mut agent = anthropic_agent("another", vec![]);
        agent.cfg.insert("context_window".into(), json!(500000));
        agent.meta.insert(
            "copilot_window".into(),
            json!({"model": "test", "limit": 200000}),
        );
        Copilot::apply_window(&mut agent);
        assert_eq!(agent.cfg["context_window"], json!(500000));
    }

    #[test]
    fn get_key_env_and_api_key() {
        assert_eq!(get_provider(None).unwrap(), Provider::Responses);
        assert_eq!(get_provider(Some("")).unwrap(), Provider::Responses);
        assert_eq!(get_provider(Some(CHAT)).unwrap(), Provider::Chat);
        assert_eq!(get_provider(Some(ANTHROPIC)).unwrap(), Provider::Anthropic);
        assert_eq!(get_provider(Some(COPILOT)).unwrap(), Provider::Copilot);
        assert_eq!(
            get_provider(Some("nope")).unwrap_err(),
            "unknown provider 'nope'; choose one of openai-responses, openai-chat, \
             anthropic, copilot"
        );
        assert_eq!(format_name(ANTHROPIC), Some("Anthropic Messages"));

        // A named variable is used as named, wherever the address points.
        assert_eq!(
            key_env(
                &cfg(json!({"api_key_env": "FH_KEY", "api_base": "https://example.com"})),
                Provider::Anthropic
            ),
            Some("FH_KEY".to_string())
        );
        // The provider's own stands in only at its own address.
        assert_eq!(
            key_env(&cfg(json!({})), Provider::Anthropic),
            Some("ANTHROPIC_API_KEY".to_string())
        );
        assert_eq!(
            key_env(
                &cfg(json!({"api_base": "https://api.anthropic.com/"})),
                Provider::Anthropic
            ),
            Some("ANTHROPIC_API_KEY".to_string())
        );
        assert_eq!(
            key_env(
                &cfg(json!({"api_base": "https://gateway.example.com"})),
                Provider::Anthropic
            ),
            None
        );
        // Chat has no default address, so no default key variable either.
        assert_eq!(key_env(&cfg(json!({})), Provider::Chat), None);
        assert_eq!(
            key_env(&cfg(json!({})), Provider::Copilot),
            Some("COPILOT_GITHUB_TOKEN".to_string())
        );

        // Environment wins; else the saved key under that name; empty/missing is None.
        let dir = std::env::temp_dir().join(format!("freehand-rs-auth-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let auth = dir.join("auth.json");
        std::fs::write(
            &auth,
            r#"{"api_keys": {"FH_KEY": "saved-value", "EMPTY": "", "NUM": 3}}"#,
        )
        .unwrap();
        assert_eq!(
            api_key_with(Some("FH_KEY"), Some("env-value".into()), Some(&auth)),
            Some("env-value".to_string())
        );
        assert_eq!(
            api_key_with(Some("FH_KEY"), Some(String::new()), Some(&auth)),
            Some("saved-value".to_string())
        );
        assert_eq!(api_key_with(Some("EMPTY"), None, Some(&auth)), None);
        assert_eq!(api_key_with(Some("NUM"), None, Some(&auth)), None);
        assert_eq!(api_key_with(None, Some("x".into()), Some(&auth)), None);
        assert_eq!(api_key_with(Some(""), None, Some(&auth)), None);
        assert_eq!(
            api_key_with(Some("FH_KEY"), None, Some(&dir.join("nope.json"))),
            None
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn request_key_trims_and_rejects_malformed_selected_keys() {
        let dir = std::env::temp_dir().join(format!("freehand-rs-reqkey-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let auth = dir.join("auth.json");
        std::fs::write(
            &auth,
            r#"{"api_keys": {"FH_KEY": "  saved-value\r\n", "BLANK": "   "}}"#,
        )
        .unwrap();
        // Surrounding whitespace is trimmed, from the environment and from saved keys.
        assert_eq!(
            request_key_with(Some("FH_KEY"), Some("  env-value\r\n".into()), Some(&auth)),
            Ok(Some("env-value".to_string()))
        );
        assert_eq!(
            request_key_with(Some("FH_KEY"), None, Some(&auth)),
            Ok(Some("saved-value".to_string()))
        );
        assert_eq!(
            api_key_with(Some("FH_KEY"), Some("  env-value  ".into()), Some(&auth)),
            Some("env-value".to_string())
        );
        // Not set is not an error; set-but-unusable is, naming only the variable.
        assert_eq!(
            request_key_with(Some("FH_MISSING"), None, Some(&auth)),
            Ok(None)
        );
        assert_eq!(
            request_key_with(None, Some("x".into()), Some(&auth)),
            Ok(None)
        );
        assert_eq!(request_key_with(Some(""), None, Some(&auth)), Ok(None));
        for bad in ["   ", "a b", "a\nb", "a\tb", "caf\u{e9}", "a\u{7f}b"] {
            let err = request_key_with(Some("FH_KEY"), Some(bad.into()), Some(&auth)).unwrap_err();
            assert!(err.is_need_login(), "{bad:?}: {err}");
            assert_eq!(
                err.to_string(),
                "Invalid API key for FH_KEY; check the value for unexpected characters."
            );
            assert!(
                bad.trim().len() < 3 || !err.to_string().contains(bad.trim()),
                "value echoed: {err}"
            );
        }
        // A saved blank value is likewise set-but-invalid, not missing.
        assert!(request_key_with(Some("BLANK"), None, Some(&auth)).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // ---- network send layer (local fake servers; no real API) ---------------------------------- //

    use std::future::Future;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant as StdInstant;

    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    use tokio::net::{TcpListener, TcpStream};

    #[derive(Debug, Clone)]
    struct Recorded {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        body: String,
    }

    impl Recorded {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
        }
        fn json(&self) -> Value {
            serde_json::from_str(&self.body).unwrap()
        }
    }

    type Handler = Arc<
        dyn Fn(usize, Recorded, TcpStream) -> Pin<Box<dyn Future<Output = ()> + Send>>
            + Send
            + Sync,
    >;

    /// A one-shot-per-connection HTTP server on loopback; the handler writes the raw reply.
    async fn serve(handler: Handler) -> (String, Arc<Mutex<Vec<Recorded>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests: Arc<Mutex<Vec<Recorded>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = requests.clone();
        tokio::spawn(async move {
            let counter = AtomicUsize::new(0);
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let index = counter.fetch_add(1, Ordering::SeqCst);
                let handler = handler.clone();
                let seen = seen.clone();
                tokio::spawn(async move {
                    let mut raw: Vec<u8> = Vec::new();
                    let mut buf = [0u8; 8192];
                    let head_end = loop {
                        if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            break i + 4;
                        }
                        match stream.read(&mut buf).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => raw.extend_from_slice(&buf[..n]),
                        }
                    };
                    let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
                    let mut lines = head.lines();
                    let first = lines.next().unwrap_or("").to_string();
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or("").to_string();
                    let path = parts.next().unwrap_or("").to_string();
                    let headers: Vec<(String, String)> = lines
                        .filter_map(|line| line.split_once(':'))
                        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                        .collect();
                    let content_length: usize = headers
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                        .and_then(|(_, v)| v.parse().ok())
                        .unwrap_or(0);
                    let mut body = raw[head_end..].to_vec();
                    while body.len() < content_length {
                        match stream.read(&mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => body.extend_from_slice(&buf[..n]),
                        }
                    }
                    let recorded = Recorded {
                        method,
                        path,
                        headers,
                        body: String::from_utf8_lossy(&body).into_owned(),
                    };
                    seen.lock().unwrap().push(recorded.clone());
                    handler(index, recorded, stream).await;
                });
            }
        });
        (format!("http://{addr}"), requests)
    }

    fn reply(status: u16, ctype: &str, body: &str) -> Vec<u8> {
        reply_with(status, ctype, body, &[])
    }

    fn reply_with(status: u16, ctype: &str, body: &str, extra: &[(&str, &str)]) -> Vec<u8> {
        let mut out = format!(
            "HTTP/1.1 {status} X\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        for (name, value) in extra {
            out.push_str(&format!("{name}: {value}\r\n"));
        }
        out.push_str("\r\n");
        out.push_str(body);
        out.into_bytes()
    }

    fn static_handler(replies: Vec<Vec<u8>>) -> Handler {
        Arc::new(move |index, _req, mut stream| {
            let bytes = replies
                .get(index)
                .cloned()
                .unwrap_or_else(|| reply(500, "text/plain", "script exhausted"));
            Box::pin(async move {
                let _ = stream.write_all(&bytes).await;
                let _ = stream.shutdown().await;
            })
        })
    }

    fn send_agent(api_base: &str, extra: Value) -> Agent {
        let mut cfg = json!({
            "api_base": api_base, "model": "gpt-6-astra", "reasoning_effort": "medium",
        })
        .as_object()
        .unwrap()
        .clone();
        if let Value::Object(extra) = extra {
            cfg.extend(extra);
        }
        Agent {
            cfg,
            prompt: "sys".into(),
            tools: vec![],
            items: vec![json!({"type": "message", "role": "user",
                               "content": [{"type": "input_text", "text": "hi"}]})],
            meta: json!({"session_id": "0123456789abcdef0123456789abcdef"})
                .as_object()
                .unwrap()
                .clone(),
            ..Agent::default()
        }
    }

    fn test_ctx<'a>() -> SendCtx<'a> {
        SendCtx {
            client: Some(reqwest::Client::builder().no_proxy().build().unwrap()),
            ..SendCtx::default()
        }
    }

    fn responses_sse(text: &str) -> String {
        let item = json!({"type": "message", "role": "assistant",
                          "content": [{"type": "output_text", "text": text}]});
        format!(
            "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_1\"}}}}\n\n\
             event: response.output_item.done\ndata: {}\n\n\
             event: response.completed\ndata: {}\n\n",
            json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
            json!({"type": "response.completed", "response": {
                "id": "resp_1", "status": "completed", "model": "fake",
                "usage": {"input_tokens": 10, "output_tokens": 1}}}),
        )
    }

    #[tokio::test]
    async fn responses_send_streams_and_records_the_request() {
        let (url, requests) = serve(static_handler(vec![reply(
            200,
            "text/event-stream",
            &responses_sse("done"),
        )]))
        .await;
        let mut agent = send_agent(&format!("{url}/v1"), json!({}));
        let kinds: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = kinds.clone();
        let mut on_stream = move |kind: &str, _event: &Value| {
            seen.lock().unwrap().push(kind.to_string());
        };
        let sent: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
        let sent_seen = sent.clone();
        let mut sending = move |body: &Value, key: &str, _points: Option<&[usize]>| {
            sent_seen
                .lock()
                .unwrap()
                .push((key.to_string(), body.clone()));
        };
        let mut ctx = test_ctx();
        ctx.on_stream = Some(&mut on_stream);
        ctx.sending = Some(&mut sending);
        let out = Responses::send(&mut agent, &mut ctx, Some("test-key"), "api_key")
            .await
            .unwrap();
        assert_eq!(out["status"], json!("completed"));
        assert_eq!(out["output"][0]["content"][0]["text"], json!("done"));
        assert_eq!(agent.last_transport, "http");
        assert!(agent.response_started);
        assert_eq!(
            *kinds.lock().unwrap(),
            vec![
                "response.created",
                "response.output_item.done",
                "response.completed"
            ]
        );
        let requests = requests.lock().unwrap();
        assert_eq!(requests[0].method, "POST");
        assert_eq!(requests[0].path, "/v1/responses");
        assert_eq!(requests[0].header("authorization"), Some("Bearer test-key"));
        assert_eq!(
            requests[0].header("session_id"),
            Some("01234567-89ab-cdef-0123-456789abcdef")
        );
        assert_eq!(
            requests[0].header("user-agent"),
            Some(format!("freehand/{}", env!("CARGO_PKG_VERSION")).as_str())
        );
        assert_eq!(sent.lock().unwrap()[0].0, "input");
        assert_eq!(sent.lock().unwrap()[0].1, requests[0].json());
    }

    #[tokio::test]
    async fn responses_send_accepts_a_json_reply_and_rejects_an_unfinished_one() {
        let finished = json!({"status": "completed", "output": [], "usage": {}}).to_string();
        let (url, _requests) = serve(static_handler(vec![reply(
            200,
            "application/json",
            &finished,
        )]))
        .await;
        let mut agent = send_agent(&url, json!({}));
        let out = Responses::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap();
        assert_eq!(out["status"], json!("completed"));

        let unfinished = json!({"status": "in_progress", "output": []}).to_string();
        let (url, _requests) = serve(static_handler(vec![reply(
            200,
            "application/json",
            &unfinished,
        )]))
        .await;
        let mut agent = send_agent(&url, json!({}));
        let err = Responses::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap_err();
        assert!(
            matches!(&err, ProviderError::StreamInterrupted(m) if m.contains("unfinished")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn http_error_status_carries_body_and_retry_after() {
        let (url, _requests) = serve(static_handler(vec![reply_with(
            429,
            "application/json",
            "{\"error\":{\"message\":\"slow down\"}}",
            &[("Retry-After", "7")],
        )]))
        .await;
        let mut agent = send_agent(&url, json!({}));
        let err = Responses::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap_err();
        match err {
            ProviderError::HttpStatus(e) => {
                assert_eq!(e.status, 429);
                assert!(e.body.contains("slow down"));
                assert_eq!(e.retry_after, Some(7.0));
            }
            other => panic!("{other:?}"),
        }
        assert!(!agent.response_started);
    }

    #[tokio::test]
    async fn stream_failure_takes_retry_after_from_the_headers() {
        let body = "event: error\ndata: {\"type\":\"error\",\"code\":\"overloaded\",\"message\":\"busy\"}\n\n";
        let (url, _requests) = serve(static_handler(vec![reply_with(
            200,
            "text/event-stream",
            body,
            &[("Retry-After", "3")],
        )]))
        .await;
        let mut agent = send_agent(&url, json!({}));
        let err = Responses::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap_err();
        match err {
            ProviderError::StreamFailure(e) => {
                assert_eq!(e.code.as_deref(), Some("overloaded"));
                assert_eq!(e.retry_after, Some(3.0));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn only_reply_data_resets_the_stall_watch() {
        // test_stream_stall.py::test_only_reply_data_resets_the_stall_watch
        let lines: Vec<&[u8]> = vec![
            b": keep-alive",
            b"event: ping",
            b"data: {\"type\": \"ping\"}",
            b"data: {\"type\":\"keepalive\",\"sequence_number\":1}",
            b"event: message",
            b"retry: 5",
            b"data: {\"type\": \"response.created\"}",
            b"data: [DONE]",
        ];
        assert_eq!(lines.iter().filter(|l| is_reply_data(l)).count(), 2);
    }

    #[tokio::test]
    async fn a_stream_of_only_keepalives_stalls() {
        let handler: Handler = Arc::new(|_index, _req, mut stream| {
            Box::pin(async move {
                let head = "HTTP/1.1 200 X\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                            event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r\"}}\n\n";
                if stream.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                for _ in 0..100 {
                    if stream.write_all(b": keep-alive\n\n").await.is_err() {
                        return;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                }
            })
        });
        let (url, _requests) = serve(handler).await;
        // Idle limit 0.1 s, stall limit 0.4 s: keep-alives hold off the first, not the second.
        let mut agent = send_agent(&url, json!({"stream_idle_timeout_ms": 100}));
        let began = StdInstant::now();
        let err = Responses::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap_err();
        assert!(began.elapsed() < std::time::Duration::from_secs(2));
        assert!(
            matches!(&err, ProviderError::StreamStalled(m)
                if m == "only keep-alives and no reply data for 0.4 s"),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn a_silent_stream_times_out() {
        let handler: Handler = Arc::new(|_index, _req, mut stream| {
            Box::pin(async move {
                let head = "HTTP/1.1 200 X\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                            event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r\"}}\n\n";
                let _ = stream.write_all(head.as_bytes()).await;
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            })
        });
        let (url, _requests) = serve(handler).await;
        let mut agent = send_agent(&url, json!({"stream_idle_timeout_ms": 100}));
        let began = StdInstant::now();
        let err = Responses::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap_err();
        assert!(began.elapsed() < std::time::Duration::from_secs(2));
        assert!(matches!(err, ProviderError::Timeout(_)), "{err:?}");
    }

    #[tokio::test]
    async fn cancel_cuts_a_call_before_and_after_headers() {
        for headers_first in [false, true] {
            let handler: Handler = Arc::new(move |_index, _req, mut stream| {
                Box::pin(async move {
                    if headers_first {
                        let head = "HTTP/1.1 200 X\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                                    event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r\"}}\n\n";
                        let _ = stream.write_all(head.as_bytes()).await;
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                })
            });
            let (url, requests) = serve(handler).await;
            let agent = send_agent(&url, json!({"stream_idle_timeout_ms": 30000}));
            let cancel = CancellationToken::new();
            let token = cancel.clone();
            let task = tokio::spawn(async move {
                let mut agent = agent;
                let mut ctx = test_ctx();
                ctx.cancel = token;
                let result = Responses::send(&mut agent, &mut ctx, None, "api_key").await;
                (agent, result)
            });
            while requests.lock().unwrap().is_empty() {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let began = StdInstant::now();
            cancel.cancel();
            let (agent, result) = task.await.unwrap();
            assert!(began.elapsed() < std::time::Duration::from_secs(2));
            assert_eq!(result.unwrap_err(), ProviderError::Cancelled);
            assert_eq!(agent.response_started, headers_first);
        }
    }

    #[tokio::test]
    async fn chat_send_streams_and_drops_stream_options_once() {
        let chunks = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2},\"model\":\"fake\"}\n\n",
            "data: [DONE]\n\n",
        );
        let (url, requests) = serve(static_handler(vec![
            reply(
                400,
                "application/json",
                "{\"error\":{\"message\":\"stream_options is not supported\"}}",
            ),
            reply(200, "text/event-stream", chunks),
        ]))
        .await;
        let mut agent = send_agent(&format!("{url}/v1"), json!({"model": "some/model"}));
        agent.items = vec![json!({"role": "user", "content": "hi"})];
        let out = Chat::send(&mut agent, &mut test_ctx(), Some("k"), "api_key")
            .await
            .unwrap();
        assert_eq!(out["output"]["content"], json!("done"));
        assert_eq!(out["output"]["reasoning_content"], json!("think "));
        assert_eq!(out["usage"]["input_tokens"], json!(10));
        assert!(agent.no_stream_options);
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].path, "/v1/chat/completions");
        assert!(requests[0].json().get("stream_options").is_some());
        assert!(requests[1].json().get("stream_options").is_none());
    }

    #[tokio::test]
    async fn chat_send_accepts_a_json_reply() {
        let body = json!({"model": "fake", "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                          "choices": [{"message": {"role": "assistant", "content": "hi"},
                                       "finish_reason": "stop"}]})
        .to_string();
        let (url, _requests) =
            serve(static_handler(vec![reply(200, "application/json", &body)])).await;
        let mut agent = send_agent(&url, json!({"model": "some/model", "stream": false}));
        agent.items = vec![json!({"role": "user", "content": "hi"})];
        let out = Chat::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap();
        assert_eq!(out["output"]["content"], json!("hi"));
        assert_eq!(out["status"], json!("completed"));
    }

    fn anthropic_send_agent(url: &str) -> Agent {
        let mut agent = send_agent(url, json!({"model": "claude-opus-5-5"}));
        agent.items = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "hi"}]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "hello"}]}),
            json!({"role": "user", "content": [{"type": "text", "text": "again"}]}),
        ];
        agent
    }

    fn anthropic_sse() -> String {
        let events: Vec<(&str, Value)> = vec![
            (
                "message_start",
                json!({"type": "message_start", "message": {
                "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": 100, "cache_creation_input_tokens": 50,
                          "cache_read_input_tokens": 850, "output_tokens": 1}}}),
            ),
            ("ping", json!({"type": "ping"})),
            (
                "content_block_start",
                json!({"type": "content_block_start", "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
            ),
            (
                "content_block_delta",
                json!({"type": "content_block_delta", "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "Check first."}}),
            ),
            (
                "content_block_delta",
                json!({"type": "content_block_delta", "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig-abc"}}),
            ),
            (
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 0}),
            ),
            (
                "content_block_start",
                json!({"type": "content_block_start", "index": 1,
                "content_block": {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {}}}),
            ),
            (
                "content_block_delta",
                json!({"type": "content_block_delta", "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": "{\"command\":"}}),
            ),
            (
                "content_block_delta",
                json!({"type": "content_block_delta", "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": " \"echo hi\"}"}}),
            ),
            (
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 1}),
            ),
            (
                "message_delta",
                json!({"type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": null},
                "usage": {"output_tokens": 40}}),
            ),
            ("message_stop", json!({"type": "message_stop"})),
        ];
        events
            .iter()
            .map(|(name, data)| format!("event: {name}\ndata: {data}\n\n"))
            .collect()
    }

    #[tokio::test]
    async fn anthropic_send_streams_directly_and_marks_cache_points() {
        let (url, requests) = serve(static_handler(vec![reply(
            200,
            "text/event-stream",
            &anthropic_sse(),
        )]))
        .await;
        let mut agent = anthropic_send_agent(&url);
        agent.request_ends = vec![1];
        let kinds: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = kinds.clone();
        let mut on_stream = move |kind: &str, _event: &Value| {
            seen.lock().unwrap().push(kind.to_string());
        };
        // No supplied client: the loopback plan must keep this off any proxy.
        let mut ctx = SendCtx {
            on_stream: Some(&mut on_stream),
            ..SendCtx::default()
        };
        let out = Anthropic::send(&mut agent, &mut ctx, Some("sk-ant-test"), "api_key")
            .await
            .unwrap();
        assert_eq!(out["stop_reason"], json!("tool_use"));
        assert_eq!(out["output"][0]["thinking"], json!("Check first."));
        assert_eq!(out["output"][0]["signature"], json!("sig-abc"));
        assert_eq!(out["output"][1]["input"], json!({"command": "echo hi"}));
        assert_eq!(out["usage"]["input_tokens"], json!(1000));
        assert_eq!(out["usage"]["output_tokens"], json!(40));
        assert_eq!(agent.request_ends, vec![1, 3]);
        assert!(kinds
            .lock()
            .unwrap()
            .contains(&"response.reasoning_summary_text.delta".to_string()));
        let requests = requests.lock().unwrap();
        assert_eq!(requests[0].path, "/v1/messages");
        assert_eq!(requests[0].header("x-api-key"), Some("sk-ant-test"));
        assert_eq!(requests[0].header("anthropic-version"), Some("2023-06-01"));
        assert!(requests[0].header("anthropic-beta").is_none());
        let body = requests[0].json();
        assert_eq!(body["stream"], json!(true));
        assert_eq!(body["cache_control"], json!({"type": "ephemeral"}));
        // A breakpoint where the last request ended; the transcript itself stays unmarked.
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert!(agent.items[0]["content"][0].get("cache_control").is_none());
    }

    #[tokio::test]
    async fn anthropic_send_vertex_puts_the_model_in_the_path() {
        let (url, requests) = serve(static_handler(vec![reply(
            200,
            "text/event-stream",
            &anthropic_sse(),
        )]))
        .await;
        let base = format!("{url}/v1/projects/proj-1/locations/global");
        let mut agent = anthropic_send_agent(&base);
        agent.cfg.insert("auth".into(), json!("google"));
        let out = Anthropic::send(&mut agent, &mut test_ctx(), Some("ya29.test"), "google")
            .await
            .unwrap();
        assert_eq!(out["status"], json!("completed"));
        let requests = requests.lock().unwrap();
        assert_eq!(
            requests[0].path,
            "/v1/projects/proj-1/locations/global/publishers/anthropic/models/claude-opus-5-5:streamRawPredict"
        );
        assert_eq!(
            requests[0].header("authorization"),
            Some("Bearer ya29.test")
        );
        let body = requests[0].json();
        assert!(body.get("model").is_none());
        assert_eq!(body["anthropic_version"], json!("vertex-2023-10-16"));
        assert_eq!(body["stream"], json!(true));
    }

    #[tokio::test]
    async fn anthropic_send_errors() {
        // No token: which variable to set.
        let mut agent = anthropic_send_agent("http://127.0.0.1:1");
        agent
            .cfg
            .insert("api_key_env".into(), json!("FH_ANTHROPIC_KEY"));
        let err = Anthropic::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap_err();
        match err {
            ProviderError::HttpStatus(e) => {
                assert_eq!(e.status, 401);
                assert!(e.body.contains("set FH_ANTHROPIC_KEY"), "{}", e.body);
            }
            other => panic!("{other:?}"),
        }
        // An error status with Retry-After.
        let (url, _requests) = serve(static_handler(vec![reply_with(
            529,
            "application/json",
            "{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}",
            &[("Retry-After", "2")],
        )]))
        .await;
        let mut agent = anthropic_send_agent(&url);
        let err = Anthropic::send(&mut agent, &mut test_ctx(), Some("k"), "api_key")
            .await
            .unwrap_err();
        match err {
            ProviderError::HttpStatus(e) => {
                assert_eq!(e.status, 529);
                assert_eq!(e.retry_after, Some(2.0));
            }
            other => panic!("{other:?}"),
        }
        // A stream cut before message_delta/message_stop is not a reply.
        let cut = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"model\":\"claude-opus-5-5\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"half\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        );
        let (url, _requests) =
            serve(static_handler(vec![reply(200, "text/event-stream", cut)])).await;
        let mut agent = anthropic_send_agent(&url);
        let err = Anthropic::send(&mut agent, &mut test_ctx(), Some("k"), "api_key")
            .await
            .unwrap_err();
        assert!(
            matches!(&err, ProviderError::StreamInterrupted(m) if m.contains("no stop_reason")),
            "{err:?}"
        );
        assert!(agent.request_ends.is_empty());
    }

    #[tokio::test]
    async fn anthropic_cache_keepalive_refreshes_during_a_long_command() {
        // Upstream 31462c9: a tool_use reply with cache tokens keeps its wire;
        // while bash runs, zero-output non-streaming resends refresh it and
        // are accounted without counting as model calls. A 400 refusal then
        // disables refreshing for the session.
        let usage = json!({"input_tokens": 5, "cache_creation_input_tokens": 0,
                           "cache_read_input_tokens": 995, "output_tokens": 0});
        let ok = json!({"id": "msg_ka", "type": "message", "role": "assistant",
                        "model": "claude-opus-5-5", "content": [],
                        "stop_reason": "max_tokens", "usage": usage})
        .to_string();
        let (url, requests) = serve(static_handler(vec![
            reply(200, "application/json", &ok);
            16
        ]))
        .await;
        let dir =
            std::env::temp_dir().join(format!("freehand-rs-keepalive-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("log/outputs")).unwrap();
        std::fs::create_dir_all(dir.join(".state")).unwrap();
        std::env::set_var("FH_KEEPALIVE_KEY_TEST", "sk-ant-test");
        let mut agent = anthropic_send_agent(&url);
        agent.h = dir.clone();
        agent.log_dir = dir.join("log");
        agent.out_dir = dir.join("log/outputs");
        agent.state_dir = dir.join(".state");
        agent.provider = Provider::Anthropic;
        for (k, v) in [
            ("provider", json!(ANTHROPIC)),
            ("auth", json!("api_key")),
            ("api_key_env", json!("FH_KEEPALIVE_KEY_TEST")),
            ("workdir", json!(dir.to_string_lossy())),
            ("cache_keepalive_s", json!(0.15)),
            (
                "pricing_per_token",
                json!({"input": 1e-5, "cached_input": 1e-6,
                       "cache_write": 1.25e-5, "output": 5e-5}),
            ),
        ] {
            agent.cfg.insert(k.into(), v);
        }
        agent.meta.insert("model_calls".into(), json!(0));
        agent.meta.insert("last_context_tokens".into(), json!(1000));
        agent.meta.insert("cost_usd".into(), json!(0.0));
        agent.last_wire = Some(json!({
            "model": "claude-opus-5-5", "max_tokens": 64000, "stream": true,
            "system": "sys",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi",
                "cache_control": {"type": "ephemeral"}}]}],
            "cache_control": {"type": "ephemeral"},
        }));
        agent.last_cache_tokens = 900;
        agent.cache_t0 = Some(Instant::now());
        let args = json!({"command": "sleep 1.1; echo ready", "timeout_s": 10})
            .as_object()
            .unwrap()
            .clone();
        let out = agent.tool_bash(&args, 1).await.unwrap();
        assert!(out.contains("ready"), "{out}");
        let sent = requests.lock().unwrap().len();
        assert!(sent >= 2, "only {sent} keepalives");
        for req in requests.lock().unwrap().iter() {
            let body = req.json();
            assert_eq!(body["max_tokens"], json!(0));
            assert!(body.get("stream").is_none());
            assert_eq!(body["messages"][0]["content"][0]["text"], json!("hi"));
            assert_eq!(req.header("x-api-key"), Some("sk-ant-test"));
        }
        assert_eq!(agent.meta["cache_keepalives"], json!(sent as i64));
        assert_eq!(agent.meta["model_calls"], json!(0));
        assert_eq!(agent.meta["cached_tokens"], json!(995 * sent as i64));
        let each = 5.0 * 1e-5 + 995.0 * 1e-6;
        let ka_cost = agent.meta["cache_keepalive_cost_usd"].as_f64().unwrap();
        assert!((ka_cost - sent as f64 * each).abs() < 1e-6, "{ka_cost}");
        let journal = std::fs::read_to_string(dir.join("log/journal.jsonl")).unwrap();
        assert!(
            journal.contains("\"kind\": \"cache_keepalive\"")
                || journal.contains("cache_keepalive"),
            "{journal}"
        );
        assert!(
            journal.contains("\"hit\": true") || journal.contains("\"hit\":true"),
            "{journal}"
        );
        drop(requests);

        // Refusal: one attempt, then disabled; the command still completes.
        let (url, requests) = serve(static_handler(vec![reply(
            400,
            "application/json",
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"no\"}}",
        )]))
        .await;
        agent.cfg.insert("api_base".into(), json!(url));
        agent.cache_t0 = Some(Instant::now());
        let args = json!({"command": "sleep 0.7; echo fine", "timeout_s": 10})
            .as_object()
            .unwrap()
            .clone();
        let out = agent.tool_bash(&args, 2).await.unwrap();
        assert!(out.contains("fine"), "{out}");
        assert_eq!(requests.lock().unwrap().len(), 1);
        assert!(agent.keepalive_off);
        assert!(agent.last_wire.is_none());
        let journal = std::fs::read_to_string(dir.join("log/journal.jsonl")).unwrap();
        assert!(journal.contains("400"), "{journal}");

        // Defaults and user settings (upstream 31462c9).
        let cfg = crate::agent::default_config();
        assert_eq!(cfg["cache_keepalive_s"], json!(240));
        assert_eq!(cfg["cache_keepalive_max"], Value::Null);
        assert!(crate::session::USER_SETTINGS.contains(&"cache_keepalive_s"));
        assert!(crate::session::USER_SETTINGS.contains(&"cache_keepalive_max"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn anthropic_send_keeps_the_cached_wire_for_tool_use() {
        // The wire capture itself is covered end-to-end above; here the
        // account() side: a miss stops refreshing, totals still count.
        let mut agent = anthropic_agent("claude-opus-5-5", vec![]);
        agent.cfg.insert(
            "pricing_per_token".into(),
            json!({"input": 1e-5, "cached_input": 1e-6,
                   "cache_write": 1.25e-5, "output": 5e-5}),
        );
        agent.last_wire = Some(json!({"model": "claude-opus-5-5"}));
        agent.last_cache_tokens = 900;
        agent.account_keepalive(&json!({
            "input_tokens": 1000, "output_tokens": 0,
            "input_tokens_details": {"cached_tokens": 510, "cache_write_tokens": 490},
            "output_tokens_details": {"reasoning_tokens": 0},
        }));
        assert!(agent.last_wire.is_none(), "partial rewrite is a miss");
        assert_eq!(agent.meta["cache_keepalives"], json!(1));
        assert_eq!(agent.meta["model_calls"], json!(0));
        assert_eq!(agent.meta["cached_tokens"], json!(510));
    }

    // ---- WebSocket mode ------------------------------------------------------------------------ //

    fn ws_agent(url: &str) -> Agent {
        let mut agent = send_agent(&format!("{url}/v1"), json!({"mid_turn_steering": true}));
        agent.steerable = true;
        agent
    }

    #[tokio::test]
    async fn websocket_steer_chain_comes_back_as_one_response() {
        use futures_util::{SinkExt as _, StreamExt as _};
        use tokio_tungstenite::tungstenite::Message;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let creates: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let steers: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let holding = Arc::new(tokio::sync::Notify::new());
        {
            let creates = creates.clone();
            let steers = steers.clone();
            let holding = holding.clone();
            tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
                let create = match ws.next().await {
                    Some(Ok(Message::Text(text))) => serde_json::from_str::<Value>(&text).unwrap(),
                    other => panic!("{other:?}"),
                };
                creates.lock().unwrap().push(create);
                let item = |text: &str| {
                    json!({"type": "message", "role": "assistant",
                           "content": [{"type": "output_text", "text": text}]})
                };
                async fn send(
                    ws: &mut tokio_tungstenite::WebSocketStream<TcpStream>,
                    event: Value,
                ) {
                    ws.send(Message::Text(event.to_string().into()))
                        .await
                        .unwrap();
                }
                send(
                    &mut ws,
                    json!({"type": "response.created",
                                     "response": {"id": "resp1"}}),
                )
                .await;
                send(
                    &mut ws,
                    json!({"type": "response.output_item.done", "output_index": 0,
                                     "item": item("Half a poem.")}),
                )
                .await;
                holding.notify_one();
                let steer = match ws.next().await {
                    Some(Ok(Message::Text(text))) => serde_json::from_str::<Value>(&text).unwrap(),
                    other => panic!("{other:?}"),
                };
                steers.lock().unwrap().push(steer);
                send(
                    &mut ws,
                    json!({"type": "response.steer.accepted",
                                     "steer": {"id": "steer1"}}),
                )
                .await;
                send(
                    &mut ws,
                    json!({"type": "response.completed", "response": {
                    "id": "resp1", "status": "completed", "model": "fake",
                    "output": [item("Half a poem.")],
                    "usage": {"input_tokens": 100, "output_tokens": 5}}}),
                )
                .await;
                send(
                    &mut ws,
                    json!({"type": "response.created",
                                     "response": {"id": "resp2"}}),
                )
                .await;
                send(
                    &mut ws,
                    json!({"type": "response.output_item.done", "output_index": 0,
                                     "item": item("Steered.")}),
                )
                .await;
                send(
                    &mut ws,
                    json!({"type": "response.completed", "response": {
                    "id": "resp2", "status": "completed", "model": "fake",
                    "output": [item("Steered.")],
                    "usage": {"input_tokens": 120, "output_tokens": 3}}}),
                )
                .await;
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            });
        }
        let mut agent = ws_agent(&format!("http://{addr}"));
        let steer_slot: Arc<Mutex<Option<SteerFn>>> = Arc::new(Mutex::new(None));
        let slot = steer_slot.clone();
        let mut set_steer = move |steer: Option<SteerFn>| {
            *slot.lock().unwrap() = steer;
        };
        let accounted: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let accounted_seen = accounted.clone();
        let mut account = move |resp: &Value| {
            accounted_seen.lock().unwrap().push(resp.clone());
        };
        let mut ctx = test_ctx();
        ctx.set_steer = Some(&mut set_steer);
        ctx.account = Some(&mut account);
        let out = {
            let call = Responses::send(&mut agent, &mut ctx, Some("k"), "api_key");
            tokio::pin!(call);
            // Wait until the response is under way, then steer it like the interface would.
            let steered = async {
                holding.notified().await;
                loop {
                    if let Some(steer) = steer_slot.lock().unwrap().clone() {
                        assert!(steer("also this"));
                        return;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
            };
            let (out, ()) = tokio::join!(call, steered);
            out.unwrap()
        };
        assert_eq!(agent.last_transport, "websocket");
        assert!(!agent.ws_off);
        let texts: Vec<String> = out["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["content"][0]["text"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(texts, vec!["Half a poem.", "also this", "Steered."]);
        assert_eq!(out["_steered"], json!(["also this"]));
        assert_eq!(out["usage"]["input_tokens"], json!(120));
        // The earlier response of the chain was counted through `account`.
        assert_eq!(accounted.lock().unwrap().len(), 1);
        assert_eq!(
            accounted.lock().unwrap()[0]["usage"]["input_tokens"],
            json!(100)
        );
        let creates = creates.lock().unwrap();
        assert_eq!(creates[0]["type"], json!("response.create"));
        assert!(creates[0].get("stream").is_none());
        let steers = steers.lock().unwrap();
        assert_eq!(steers[0]["type"], json!("response.steer"));
        assert_eq!(steers[0]["previous_response_id"], json!("resp1"));
        assert_eq!(steers[0]["input"], json!("also this"));
        // The steer registration is cleared when the call ends.
        assert!(steer_slot.lock().unwrap().is_none());
    }

    #[tokio::test]
    async fn websocket_refusal_falls_back_to_http() {
        let handler: Handler = Arc::new(|_index, req, mut stream| {
            Box::pin(async move {
                if req.method == "GET" {
                    let _ = stream.write_all(&reply(404, "text/plain", "no")).await;
                } else {
                    let _ = stream
                        .write_all(&reply(200, "text/event-stream", &responses_sse("via http")))
                        .await;
                }
                let _ = stream.shutdown().await;
            })
        });
        let (url, requests) = serve(handler).await;
        let mut agent = ws_agent(&url);
        let fallbacks: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = fallbacks.clone();
        let mut fallback = move |detail: &str| seen.lock().unwrap().push(detail.to_string());
        let mut ctx = test_ctx();
        ctx.fallback_http = Some(&mut fallback);
        let out = Responses::send(&mut agent, &mut ctx, None, "api_key")
            .await
            .unwrap();
        assert_eq!(out["output"][0]["content"][0]["text"], json!("via http"));
        assert!(agent.ws_off);
        assert_eq!(agent.last_transport, "http");
        assert_eq!(
            *fallbacks.lock().unwrap(),
            vec!["WebSocket mode refused (HTTP 404).".to_string()]
        );
        let methods: Vec<String> = requests
            .lock()
            .unwrap()
            .iter()
            .map(|r| r.method.clone())
            .collect();
        assert_eq!(methods, vec!["GET", "POST"]);
    }

    #[tokio::test]
    async fn websocket_handshake_429_is_not_a_fallback() {
        let handler: Handler = Arc::new(|_index, _req, mut stream| {
            Box::pin(async move {
                let _ = stream
                    .write_all(&reply_with(
                        429,
                        "application/json",
                        "{\"error\":{\"message\":\"slow down\"}}",
                        &[("Retry-After", "5")],
                    ))
                    .await;
                let _ = stream.shutdown().await;
            })
        });
        let (url, requests) = serve(handler).await;
        let mut agent = ws_agent(&url);
        let err = Responses::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap_err();
        match err {
            ProviderError::HttpStatus(e) => {
                assert_eq!(e.status, 429);
                assert_eq!(e.retry_after, Some(5.0));
            }
            other => panic!("{other:?}"),
        }
        assert!(!agent.ws_off);
        assert_eq!(requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn websocket_closed_handshake_falls_back_to_http() {
        let handler: Handler = Arc::new(|_index, req, mut stream| {
            Box::pin(async move {
                if req.method == "POST" {
                    let _ = stream
                        .write_all(&reply(200, "text/event-stream", &responses_sse("via http")))
                        .await;
                    let _ = stream.shutdown().await;
                }
                // GET: drop the socket mid-handshake, as a blocking proxy would.
            })
        });
        let (url, _requests) = serve(handler).await;
        let mut agent = ws_agent(&url);
        let out = Responses::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap();
        assert_eq!(out["output"][0]["content"][0]["text"], json!("via http"));
        assert!(agent.ws_off);
    }

    #[tokio::test]
    async fn a_websocket_that_only_pings_stalls() {
        use futures_util::{SinkExt as _, StreamExt as _};
        use tokio_tungstenite::tungstenite::Message;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            let _create = ws.next().await;
            let created = json!({"type": "response.created", "response": {"id": "resp0"}});
            let _ = ws.send(Message::Text(created.to_string().into())).await;
            for _ in 0..100 {
                if ws.send(Message::Ping(Vec::new().into())).await.is_err() {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        });
        let mut agent = ws_agent(&format!("http://{addr}"));
        agent
            .cfg
            .insert("stream_idle_timeout_ms".into(), json!(100));
        let began = StdInstant::now();
        let err = Responses::send(&mut agent, &mut test_ctx(), None, "api_key")
            .await
            .unwrap_err();
        assert!(began.elapsed() < std::time::Duration::from_secs(2));
        assert!(
            matches!(&err, ProviderError::StreamInterrupted(m)
                if m.contains("the WebSocket stalled: only keep-alives and no reply data for 0.4 s")),
            "{err:?}"
        );
        assert!(!agent.ws_off);
    }

    #[tokio::test]
    async fn cancel_cuts_websocket_during_handshake() {
        let handler: Handler = Arc::new(|_index, _req, stream| {
            Box::pin(async move {
                let _stream = stream; // hold the handshake open
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            })
        });
        let (url, requests) = serve(handler).await;
        let agent = ws_agent(&url);
        let cancel = CancellationToken::new();
        let token = cancel.clone();
        let task = tokio::spawn(async move {
            let mut agent = agent;
            let mut ctx = test_ctx();
            ctx.cancel = token;
            let result = Responses::send(&mut agent, &mut ctx, None, "api_key").await;
            (agent, result)
        });
        while requests.lock().unwrap().is_empty() {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let began = StdInstant::now();
        cancel.cancel();
        let (agent, result) = task.await.unwrap();
        assert!(began.elapsed() < std::time::Duration::from_secs(2));
        assert_eq!(result.unwrap_err(), ProviderError::Cancelled);
        assert!(!agent.ws_off);
    }
}
