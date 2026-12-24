//! A lossless record of what the model was sent and what came back, cheap enough to keep for
//! every call (parity port of `src/freehand/runtime/calltrace.py`).
//!
//! The trace lives outside every directory the model reads or edits ([`trace_dir`]): it holds
//! the context the model removed, so the model must not be able to look it up there. Two files:
//!
//! ```text
//! blobs.jsonl      every distinct JSON value once, keyed by the sha256 of its JSON: {"h": ..., "v": ...}
//! requests.jsonl   per attempt to call the model, a request line and then its outcome:
//!     {"n": 7, "kind": "request", "ts": ..., "turn": 5, "frame": h, "key": "input", "keep": 41, "add": [h, ...],
//!      "items": 43, "sha": ..., "bytes": ...}
//!     {"n": 7, "kind": "response", "ts": ..., "ok": true, "latency_s": ..., "output": [h, ...], "usage": {...}}
//!     {"n": 8, "kind": "response", "ts": ..., "ok": false, "status": 429, "error": "<the whole error body>"}
//!                  per context edit, the hashes it removed, added (what the model wrote) and the list after it:
//!     {"kind": "edit", "ts": ..., "turn": 9, "when": "mid-turn", "removed": [h, ...], "added": [h, ...], "after": [...]}
//!                  and notes about a request, such as a streamed reasoning summary:
//!     {"n": 7, "kind": "summary", "ts": ..., "text": "**Checking the tests** ..."}
//! A Claude request line may also carry "cache_points": [i, ...]: the items that were sent with a
//! prompt-cache breakpoint on their last block. The items are stored unmarked, so a breakpoint that moves from call
//! to call does not make an unchanged item look edited; body() puts the breakpoints back.
//! ```
//!
//! A request is its frame (everything but the item list: model, instructions, tools, settings)
//! with the item list put back under `key`; the list is the first `keep` items of the previous
//! request's list followed by `add`. Retries and the usual append-only growth therefore cost a
//! few hashes per call, and the transcript's items are stored once however often they are sent.
//! `sha` is the sha256 of `json.dumps(request)`, the bytes sent over HTTP, so a rebuilt request
//! can be checked ([`Reader::check`]).
//!
//! Nothing here is shown to the model; the record only grows (resumed sessions continue it).
//!
//! Deviations from the Python original: I/O errors (and records so malformed that Python would
//! raise `KeyError`/`TypeError` on them) panic with the path in the message instead of raising;
//! a crash-cut line is skipped exactly as in Python. [`Reader::body`] / [`Reader::output`]
//! return `None` where Python raises `KeyError`, and [`Reader::check`] returns `false`.

use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};
use sha2::{Digest as _, Sha256};

/// Where the item list sits in a stored frame.
pub const HOLE: &str = "<items>";

/// Where the trace of a run rooted at *root* goes: beside it, never inside. A Freehand session
/// (`$FREEHAND_HOME/sessions/<id>`) uses `$FREEHAND_HOME/trace/<id>`; anything else a hidden
/// sibling, `.<name>.trace`.
pub fn trace_dir(root: &Path) -> PathBuf {
    let name = root.file_name().map_or("", |n| n.to_str().unwrap_or(""));
    let parent = root.parent().unwrap_or(root);
    if parent.file_name().is_some_and(|n| n == "sessions") {
        // root.parent.parent in Python; an empty grandparent is "." there, which joins the same.
        return parent
            .parent()
            .unwrap_or(Path::new(""))
            .join("trace")
            .join(name);
    }
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    parent.join(format!(".{name}.trace"))
}

// ---- Python json.dumps, byte for byte ------------------------------------------------------- //
//
// Two spellings matter. `_json` (what is written to disk and hashed for blobs) is
// json.dumps(v, ensure_ascii=False, separators=(",", ":")): compact, non-ASCII raw, key order
// kept (serde_json's preserve_order), so a rebuilt request is exact. A request's `sha`/`bytes`
// and Reader::check use plain json.dumps(sent): ensure_ascii=True (non-ASCII as \uXXXX, astral
// characters as a surrogate pair) and separators (", ", ": "). Numbers follow Python too:
// integers as-is, floats by repr() (shortest round-trip, ".0" on integral values, exponent
// outside [1e-4, 1e16)).

trait JsonSink {
    fn push_str(&mut self, s: &str);
    fn push(&mut self, c: char);
}

impl JsonSink for String {
    fn push_str(&mut self, s: &str) {
        String::push_str(self, s);
    }
    fn push(&mut self, c: char) {
        String::push(self, c);
    }
}

/// Hashes and counts the serialized bytes without materializing them: a
/// request body can be megabytes, and its sha/bytes were computed from a
/// full clone plus a full serialization on every model call.
struct HashSink {
    hasher: Sha256,
    bytes: usize,
}

impl JsonSink for HashSink {
    fn push_str(&mut self, s: &str) {
        self.hasher.update(s.as_bytes());
        self.bytes += s.len();
    }
    fn push(&mut self, c: char) {
        let mut buf = [0u8; 4];
        self.push_str(c.encode_utf8(&mut buf));
    }
}

fn write_json_string(out: &mut impl JsonSink, s: &str, ensure_ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ensure_ascii && (c as u32) >= 0x7f => {
                let cp = c as u32;
                if cp <= 0xffff {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    // Astral: a UTF-16 surrogate pair, as Python's encoder emits.
                    let v = cp - 0x10000;
                    out.push_str(&format!(
                        "\\u{:04x}\\u{:04x}",
                        0xd800 + (v >> 10),
                        0xdc00 + (v & 0x3ff)
                    ));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python `repr(float)`: shortest digits (Rust's `{:e}` produces the same shortest digit
/// sequence), laid out fixed inside [1e-4, 1e16) and in exponent form outside it, always with a
/// decimal point or an exponent so it reads back as a float.
fn py_float(v: f64) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    // e.g. "-1.2345e16", "7e-1", "1e2": one digit before the point, shortest mantissa.
    let sci = format!("{v:e}");
    let (mantissa, exp) = sci
        .split_once('e')
        .expect("LowerExp always has an exponent");
    let exp: i32 = exp.parse().expect("LowerExp exponent is an integer");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let decpt = exp + 1; // decimal point sits after this many digits
    let mut out = String::from(sign);
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push_str(&format!("e{:+03}", decpt - 1));
    } else if decpt <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-decpt) as usize));
        out.push_str(&digits);
    } else if (decpt as usize) >= digits.len() {
        out.push_str(&digits);
        out.extend(std::iter::repeat_n('0', decpt as usize - digits.len()));
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

fn write_json(out: &mut impl JsonSink, v: &Value, ensure_ascii: bool, compact: bool) {
    let (item_sep, key_sep) = if compact { (",", ":") } else { (", ", ": ") };
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                out.push_str(&py_float(n.as_f64().expect("a JSON number is an f64")));
            }
        }
        Value::String(s) => write_json_string(out, s, ensure_ascii),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                write_json(out, item, ensure_ascii, compact);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                write_json_string(out, k, ensure_ascii);
                out.push_str(key_sep);
                write_json(out, val, ensure_ascii, compact);
            }
            out.push('}');
        }
    }
}

/// Python `_json`: `json.dumps(v, ensure_ascii=False, separators=(",", ":"))`, key order kept.
fn json_compact(v: &Value) -> String {
    let mut out = String::new();
    write_json(&mut out, v, false, true);
    out
}

/// Python `json.dumps(v)` with defaults: ensure_ascii, separators (", ", ": ").
fn json_default(v: &Value) -> String {
    let mut out = String::new();
    write_json(&mut out, v, true, false);
    out
}

/// (sha256 hex, byte length) of json_default(v), streamed.
fn json_default_hash(v: &Value) -> (String, usize) {
    let mut sink = HashSink {
        hasher: Sha256::new(),
        bytes: 0,
    };
    write_json(&mut sink, v, true, false);
    (format!("{:x}", sink.hasher.finalize()), sink.bytes)
}

fn sha256_hex(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

/// `round(time.time(), 3)` (Python rounds half to even).
fn ts() -> Value {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let rounded = (now * 1000.0).round_ties_even() / 1000.0;
    serde_json::Number::from_f64(rounded).map_or(Value::Null, Value::Number)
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

/// *items* with a prompt-cache breakpoint on the last content block of each item in *points*;
/// the items passed in are not changed. (Python indexes blindly: an out-of-range point or a
/// content list that is empty would raise there; the points `Anthropic::cache_points` returns
/// are always in range with a non-empty content list, so those are skipped here instead.)
pub fn mark_cache_points(items: &[Value], points: &[usize]) -> Vec<Value> {
    let mut out = items.to_vec();
    mark_cache_points_in_place(&mut out, points);
    out
}

/// The same marking on items the caller already owns (the Anthropic wire copy): only the
/// pointed items' last block gains `cache_control`, nothing is cloned. Key order matches
/// `mark_cache_points`: inserting into the existing block appends the key the same way, and
/// the item's `content` key keeps its position either way.
pub fn mark_cache_points_in_place(items: &mut [Value], points: &[usize]) {
    for &i in points {
        let Some(content) = items
            .get_mut(i)
            .and_then(|item| item.get_mut("content"))
            .and_then(Value::as_array_mut)
        else {
            continue;
        };
        if let Some(block) = content.last_mut().and_then(Value::as_object_mut) {
            block.insert("cache_control".into(), json!({"type": "ephemeral"}));
        }
    }
}

/// Serialize a request body map with one key substituted, without cloning
/// the body: `Hole` writes the trace frame placeholder, `Marked` writes the
/// item list with cache points marked (only pointed items are cloned).
enum BodySub<'a> {
    Hole(&'a str),
    Marked(&'a str, &'a [usize]),
}

fn write_body_map(
    out: &mut impl JsonSink,
    map: &Map<String, Value>,
    ensure_ascii: bool,
    compact: bool,
    sub: &BodySub,
) {
    let (item_sep, key_sep) = if compact { (",", ":") } else { (", ", ": ") };
    out.push('{');
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            out.push_str(item_sep);
        }
        write_json_string(out, k, ensure_ascii);
        out.push_str(key_sep);
        match sub {
            BodySub::Hole(key) if k == key => {
                write_json_string(out, HOLE, ensure_ascii);
            }
            BodySub::Marked(key, points) if k == key => {
                let items = v.as_array().map(Vec::as_slice).unwrap_or(&[]);
                out.push('[');
                for (j, item) in items.iter().enumerate() {
                    if j > 0 {
                        out.push_str(item_sep);
                    }
                    if points.contains(&j) {
                        let marked = mark_cache_points(std::slice::from_ref(item), &[0]);
                        write_json(out, &marked[0], ensure_ascii, compact);
                    } else {
                        write_json(out, item, ensure_ascii, compact);
                    }
                }
                out.push(']');
            }
            _ => write_json(out, v, ensure_ascii, compact),
        }
    }
    out.push('}');
}

/// The parsed records of a `.jsonl` file; a missing file is none, a line cut by a crash
/// mid-write is skipped.
fn lines(path: &Path) -> Vec<Value> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(e) => panic!("read trace file {}: {e}", path.display()),
    };
    text.lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

fn append_line(path: &Path, line: &str) {
    append_text(path, &format!("{line}\n"));
}

fn append_text(path: &Path, text: &str) {
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap_or_else(|e| panic!("open trace file {} for append: {e}", path.display()));
    f.write_all(text.as_bytes())
        .unwrap_or_else(|e| panic!("append to trace file {}: {e}", path.display()));
}

/// The writer side: appends blobs and request records, resuming a trace that already exists.
pub struct Trace {
    pub dir: PathBuf,
    pub blobs: PathBuf,
    pub requests: PathBuf,
    pub seen: HashSet<String>,
    /// New blob lines not yet appended; flushed in one append before the
    /// record that references them (write()).
    pending_blobs: Vec<String>,
    /// The last request's number and item hashes.
    pub n: i64,
    pub last: Vec<String>,
}

impl Trace {
    pub fn new(directory: &Path) -> Self {
        std::fs::create_dir_all(directory)
            .unwrap_or_else(|e| panic!("create trace dir {}: {e}", directory.display()));
        let blobs = directory.join("blobs.jsonl");
        let requests = directory.join("requests.jsonl");
        let mut seen = HashSet::new();
        if blobs.exists() {
            let text = std::fs::read_to_string(&blobs)
                .unwrap_or_else(|e| panic!("read trace file {}: {e}", blobs.display()));
            for line in text.lines() {
                if line.starts_with("{\"h\":\"") {
                    // line[6:70] in Python: the 64 hex digits of the hash.
                    let end = line.len().min(70);
                    if let Some(h) = line.get(6..end) {
                        seen.insert(h.to_string());
                    }
                }
            }
        }
        let (mut n, mut last) = (0i64, Vec::new());
        for rec in lines(&requests) {
            if rec.get("kind").and_then(Value::as_str) == Some("request") {
                n = rec["n"].as_i64().unwrap_or_else(|| {
                    panic!("request record without a number in {}", requests.display())
                });
                let keep = rec["keep"].as_u64().unwrap_or(0) as usize;
                last.truncate(keep);
                if let Some(add) = rec["add"].as_array() {
                    last.extend(add.iter().filter_map(|h| h.as_str().map(str::to_string)));
                }
            }
        }
        Trace {
            dir: directory.to_path_buf(),
            blobs,
            requests,
            seen,
            pending_blobs: Vec::new(),
            n,
            last,
        }
    }

    /// Store *value* once, keyed by the sha256 of its JSON; returns the hash.
    pub fn put(&mut self, value: &Value) -> String {
        let text = json_compact(value);
        let h = sha256_hex(text.as_bytes());
        if !self.seen.contains(&h) {
            self.pending_blobs
                .push(format!("{{\"h\":\"{h}\",\"v\":{text}}}"));
            self.seen.insert(h.clone());
        }
        h
    }

    /// Store the request frame (body with the item list holed out) once,
    /// hashed by streaming serialization: tools/system values are not
    /// cloned on every call, and the blob text is built only when new.
    fn put_frame(&mut self, body_map: &Map<String, Value>, key: &str) -> String {
        let mut sink = HashSink {
            hasher: Sha256::new(),
            bytes: 0,
        };
        write_body_map(&mut sink, body_map, false, true, &BodySub::Hole(key));
        let h = format!("{:x}", sink.hasher.finalize());
        if !self.seen.contains(&h) {
            let mut text = String::new();
            write_body_map(&mut text, body_map, false, true, &BodySub::Hole(key));
            self.pending_blobs
                .push(format!("{{\"h\":\"{h}\",\"v\":{text}}}"));
            self.seen.insert(h.clone());
        }
        h
    }

    /// Record a request about to be sent (its items unmarked, *cache_points* beside them);
    /// returns its number for [`Trace::response`].
    pub fn request(
        &mut self,
        body: &Value,
        key: &str,
        turn: i64,
        cache_points: Option<&[usize]>,
    ) -> i64 {
        let body_map = body
            .as_object()
            .expect("request body must be a JSON object");
        // body.get(key) or []: a missing or falsy item list is empty.
        let items: &[Value] = match body_map.get(key) {
            Some(Value::Array(items)) if !items.is_empty() => items,
            Some(v) if truthy(Some(v)) => {
                panic!("request item list under {key:?} must be a JSON array")
            }
            _ => &[],
        };
        let hs: Vec<String> = items.iter().map(|it| self.put(it)).collect();
        let mut keep = 0;
        while keep < hs.len().min(self.last.len()) && hs[keep] == self.last[keep] {
            keep += 1;
        }
        // An empty cache_points is falsy in Python: sent unmarked, and no field recorded.
        let points = cache_points.filter(|p| !p.is_empty());
        let (sent_sha, sent_bytes) = match points {
            Some(points) if body_map.contains_key(key) => {
                let mut sink = HashSink {
                    hasher: Sha256::new(),
                    bytes: 0,
                };
                write_body_map(
                    &mut sink,
                    body_map,
                    true,
                    false,
                    &BodySub::Marked(key, points),
                );
                (format!("{:x}", sink.hasher.finalize()), sink.bytes)
            }
            _ => json_default_hash(body),
        };
        self.n += 1;
        let frame = self.put_frame(body_map, key);
        let mut rec = Map::new();
        rec.insert("n".into(), json!(self.n));
        rec.insert("kind".into(), json!("request"));
        rec.insert("ts".into(), ts());
        rec.insert("turn".into(), json!(turn));
        rec.insert("frame".into(), json!(frame));
        rec.insert("key".into(), json!(key));
        rec.insert("keep".into(), json!(keep));
        rec.insert("add".into(), json!(hs[keep..]));
        rec.insert("items".into(), json!(hs.len()));
        rec.insert("sha".into(), json!(sent_sha));
        rec.insert("bytes".into(), json!(sent_bytes));
        if let Some(points) = points {
            rec.insert("cache_points".into(), json!(points));
        }
        self.write(&Value::Object(rec));
        self.last = hs;
        self.n
    }

    pub fn response(&mut self, n: i64, ok: bool, mut fields: Map<String, Value>) {
        if let Some(Value::Array(output)) = fields.get("output").cloned() {
            let hashes: Vec<Value> = output
                .iter()
                .map(|it| Value::String(self.put(it)))
                .collect();
            fields.insert("output".into(), Value::Array(hashes));
        }
        let mut rec = Map::new();
        rec.insert("n".into(), json!(n));
        rec.insert("kind".into(), json!("response"));
        rec.insert("ts".into(), ts());
        rec.insert("ok".into(), json!(ok));
        rec.extend(fields);
        self.write(&Value::Object(rec));
    }

    /// Something else about request *n*, e.g. a streamed reasoning summary ("summary",
    /// text=...). *n* is `None` for a note about no request in particular.
    pub fn note(&mut self, n: Option<i64>, kind: &str, fields: Map<String, Value>) {
        let mut rec = Map::new();
        rec.insert("n".into(), json!(n));
        rec.insert("kind".into(), json!(kind));
        rec.insert("ts".into(), ts());
        rec.extend(fields);
        self.write(&Value::Object(rec));
    }

    /// A context edit: the items before it (`old`, without this turn's tail) and after it
    /// (`new`).
    pub fn edit(&mut self, turn: i64, when: &str, old: &[Value], new: &[Value]) {
        let before: Vec<String> = old.iter().map(|it| self.put(it)).collect();
        let after: Vec<String> = new.iter().map(|it| self.put(it)).collect();
        let in_before: HashSet<&String> = before.iter().collect();
        let in_after: HashSet<&String> = after.iter().collect();
        let removed: Vec<&String> = before.iter().filter(|h| !in_after.contains(h)).collect();
        let added: Vec<&String> = after.iter().filter(|h| !in_before.contains(h)).collect();
        let mut rec = Map::new();
        rec.insert("kind".into(), json!("edit"));
        rec.insert("ts".into(), ts());
        rec.insert("turn".into(), json!(turn));
        rec.insert("when".into(), json!(when));
        rec.insert("removed".into(), json!(removed));
        rec.insert("added".into(), json!(added));
        rec.insert("after".into(), json!(after));
        self.write(&Value::Object(rec));
    }

    fn write(&mut self, rec: &Value) {
        if !self.pending_blobs.is_empty() {
            let mut text = self.pending_blobs.join("\n");
            text.push('\n');
            self.pending_blobs.clear();
            append_text(&self.blobs, &text);
        }
        append_line(&self.requests, &json_compact(rec));
    }
}

// ---- reading -------------------------------------------------------------------------------- //

/// Rebuilds what a run's model calls sent and received, and what its context edits did, from
/// its trace dir.
pub struct Reader {
    pub blobs: HashMap<String, Value>,
    /// Request records by number, each with its rebuilt item-hash "list" added.
    pub requests: HashMap<i64, Value>,
    pub responses: HashMap<i64, Vec<Value>>,
    pub edits: Vec<Value>,
    /// e.g. reasoning summaries.
    pub notes: Vec<Value>,
}

impl Reader {
    pub fn new(directory: &Path) -> Self {
        let mut blobs = HashMap::new();
        for rec in lines(&directory.join("blobs.jsonl")) {
            let h = rec["h"]
                .as_str()
                .unwrap_or_else(|| panic!("blob record without a hash in {}", directory.display()))
                .to_string();
            blobs.insert(h, rec["v"].clone());
        }
        let mut reader = Reader {
            blobs,
            requests: HashMap::new(),
            responses: HashMap::new(),
            edits: Vec::new(),
            notes: Vec::new(),
        };
        let mut last: Vec<Value> = Vec::new();
        for mut rec in lines(&directory.join("requests.jsonl")) {
            match rec.get("kind").and_then(Value::as_str) {
                Some("request") => {
                    let keep = rec["keep"].as_u64().unwrap_or(0) as usize;
                    last.truncate(keep);
                    if let Some(add) = rec["add"].as_array() {
                        last.extend(add.iter().cloned());
                    }
                    let n = rec["n"].as_i64().unwrap_or_else(|| {
                        panic!("request record without a number in {}", directory.display())
                    });
                    if let Some(obj) = rec.as_object_mut() {
                        obj.insert("list".into(), Value::Array(last.clone()));
                    }
                    reader.requests.insert(n, rec);
                }
                Some("edit") => reader.edits.push(rec),
                Some("response") => {
                    let n = rec["n"].as_i64().unwrap_or_else(|| {
                        panic!(
                            "response record without a number in {}",
                            directory.display()
                        )
                    });
                    reader.responses.entry(n).or_default().push(rec);
                }
                _ => reader.notes.push(rec),
            }
        }
        reader
    }

    /// Request *n* exactly as it was sent, cache breakpoints put back.
    pub fn body(&self, n: i64) -> Option<Value> {
        let rec = self.requests.get(&n)?;
        let frame = self.blobs.get(rec["frame"].as_str()?)?.as_object()?;
        let key = rec["key"].as_str()?;
        let mut items = Vec::new();
        for h in rec["list"].as_array()? {
            items.push(self.blobs.get(h.as_str()?)?.clone());
        }
        let points: Vec<usize> = rec
            .get("cache_points")
            .and_then(Value::as_array)
            .map(|pts| {
                pts.iter()
                    .filter_map(|p| p.as_u64().map(|p| p as usize))
                    .collect()
            })
            .unwrap_or_default();
        let mut frame = frame.clone();
        frame.insert(
            key.to_string(),
            Value::Array(mark_cache_points(&items, &points)),
        );
        Some(Value::Object(frame))
    }

    /// Whether request *n* rebuilds to the exact bytes that were sent.
    pub fn check(&self, n: i64) -> bool {
        let (Some(body), Some(rec)) = (self.body(n), self.requests.get(&n)) else {
            return false;
        };
        rec["sha"].as_str() == Some(sha256_hex(json_default(&body).as_bytes()).as_str())
    }

    /// The output items of request *n*'s first successful response, if it recorded any.
    pub fn output(&self, n: i64) -> Option<Vec<Value>> {
        for rec in self.responses.get(&n)? {
            if truthy(rec.get("ok")) {
                if let Some(hashes) = rec.get("output").and_then(Value::as_array) {
                    let mut out = Vec::new();
                    for h in hashes {
                        out.push(self.blobs.get(h.as_str()?)?.clone());
                    }
                    return Some(out);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "freehand-rs-calltrace-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn fields(pairs: Vec<(&str, Value)>) -> Map<String, Value> {
        pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
    }

    #[test]
    fn marks_last_block_without_touching_the_input() {
        let items = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "a"},
                                               {"type": "text", "text": "b"}]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "c"}]}),
        ];
        assert_eq!(mark_cache_points(&items, &[]), items);
        let marked = mark_cache_points(&items, &[0]);
        assert_eq!(
            marked[0]["content"][1]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert!(marked[0]["content"][0].get("cache_control").is_none());
        assert!(marked[1]["content"][0].get("cache_control").is_none());
        // The items passed in are not changed.
        assert!(items[0]["content"][1].get("cache_control").is_none());
    }

    #[test]
    fn marking_in_place_is_byte_identical_to_marking_a_clone() {
        // Escapes, unicode, a tool_result, an already-marked block, and the shapes both
        // forms skip: empty content, string content, a non-object last block, a point
        // past the end, and a repeated point.
        let items = vec![
            json!({"role": "user", "content": [
                {"type": "text", "text": "héllo 😀 \"q\" \\ \n"}]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1",
                 "content": [{"type": "text", "text": "résultat"}]}]}),
            json!({"role": "assistant", "content": [
                {"type": "text", "text": "c", "cache_control": {"type": "ephemeral"}}]}),
            json!({"role": "user", "content": []}),
            json!({"role": "user", "content": "plain"}),
            json!({"role": "user", "content": ["not-a-block"]}),
        ];
        for points in [&[][..], &[0][..], &[0, 1, 2, 3, 4, 5, 99, 0][..]] {
            let mut in_place = items.clone();
            mark_cache_points_in_place(&mut in_place, points);
            assert_eq!(
                json_compact(&Value::Array(in_place)),
                json_compact(&Value::Array(mark_cache_points(&items, points))),
                "points {points:?}"
            );
        }
    }

    #[test]
    fn trace_dir_sessions_and_sibling() {
        assert_eq!(
            trace_dir(Path::new("/home/u/.freehand/sessions/abc123")),
            PathBuf::from("/home/u/.freehand/trace/abc123")
        );
        assert_eq!(
            trace_dir(Path::new("/work/project/run1")),
            PathBuf::from("/work/project/.run1.trace")
        );
        // Only a parent literally named "sessions" gets the trace/ treatment.
        assert_eq!(
            trace_dir(Path::new("/work/sessions2/run1")),
            PathBuf::from("/work/sessions2/.run1.trace")
        );
    }

    #[test]
    fn python_json_spellings() {
        let v = json!({"s": "héllo 😀 \"q\" \\ \n \u{7f}", "n": [1, 1.0, 0.7, 1e16, 0.00001, 123456789.0]});
        // ensure_ascii=False, compact: non-ASCII (and DEL) raw.
        assert_eq!(
            json_compact(&v),
            "{\"s\":\"héllo 😀 \\\"q\\\" \\\\ \\n \u{7f}\",\"n\":[1,1.0,0.7,1e+16,1e-05,123456789.0]}"
        );
        // json.dumps defaults: \uXXXX with surrogate pairs, ", " / ": " separators, DEL escaped.
        assert_eq!(
            json_default(&v),
            "{\"s\": \"h\\u00e9llo \\ud83d\\ude00 \\\"q\\\" \\\\ \\n \\u007f\", \
             \"n\": [1, 1.0, 0.7, 1e+16, 1e-05, 123456789.0]}"
        );
        assert_eq!(py_float(0.0001), "0.0001");
        assert_eq!(py_float(1e15), "1000000000000000.0");
        assert_eq!(py_float(-0.0), "-0.0");
        assert_eq!(py_float(2.5), "2.5");
    }

    #[test]
    fn put_stores_each_distinct_value_once() {
        let dir = temp_dir("put");
        let mut trace = Trace::new(&dir);
        let a = trace.put(&json!({"x": 1}));
        assert_eq!(trace.put(&json!({"x": 1})), a);
        assert_ne!(trace.put(&json!({"x": 2})), a);
        assert_eq!(a.len(), 64);
        // Blobs append in one batch when the referencing record is written.
        trace.write(&json!({"kind": "note"}));
        let blobs = std::fs::read_to_string(dir.join("blobs.jsonl")).unwrap();
        assert_eq!(blobs.lines().count(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn request_response_edit_note_round_trip() {
        let dir = temp_dir("roundtrip");
        let item1 = json!({"role": "user",
                           "content": [{"type": "text", "text": "héllo 😀"}]});
        let item2 = json!({"role": "assistant",
                           "content": [{"type": "text", "text": "hi"}]});
        let body1 = json!({"model": "m", "messages": [item1.clone()], "temperature": 0.7});
        let body2 = json!({"model": "m", "messages": [item1.clone(), item2.clone()],
                           "temperature": 0.7});
        let mut trace = Trace::new(&dir);
        assert_eq!(trace.request(&body1, "messages", 1, Some(&[0])), 1);
        trace.note(
            Some(1),
            "summary",
            fields(vec![("text", json!("**Checking**"))]),
        );
        trace.response(
            1,
            true,
            fields(vec![
                ("latency_s", json!(1.25)),
                ("output", json!([{"type": "text", "text": "hi"}])),
                ("usage", json!({"input_tokens": 10, "output_tokens": 2})),
            ]),
        );
        // Append-only growth: keep the shared prefix, add the rest.
        assert_eq!(trace.request(&body2, "messages", 1, None), 2);
        trace.response(
            2,
            false,
            fields(vec![("status", json!(429)), ("error", json!("slow down"))]),
        );
        trace.edit(
            2,
            "mid-turn",
            &[item1.clone(), item2.clone()],
            std::slice::from_ref(&item2),
        );
        drop(trace);

        let reader = Reader::new(&dir);
        // body() puts the cache breakpoint back; the stored items are unmarked.
        let mut sent1 = body1.clone();
        sent1["messages"] = json!(mark_cache_points(std::slice::from_ref(&item1), &[0]));
        assert_eq!(reader.body(1), Some(sent1));
        assert_eq!(reader.body(2), Some(body2));
        assert!(reader.check(1));
        assert!(reader.check(2));
        assert_eq!(reader.requests[&2]["keep"], json!(1));
        assert_eq!(reader.requests[&2]["add"].as_array().unwrap().len(), 1);
        assert_eq!(reader.requests[&1]["cache_points"], json!([0]));
        assert!(reader.requests[&2].get("cache_points").is_none());
        assert_eq!(
            reader.output(1),
            Some(vec![json!({"type": "text", "text": "hi"})])
        );
        assert_eq!(reader.output(2), None); // failed, and recorded no output
        assert_eq!(reader.edits.len(), 1);
        assert_eq!(reader.edits[0]["turn"], json!(2));
        assert_eq!(reader.edits[0]["when"], json!("mid-turn"));
        assert_eq!(reader.edits[0]["removed"].as_array().unwrap().len(), 1);
        assert_eq!(reader.edits[0]["added"].as_array().unwrap().len(), 0);
        assert_eq!(reader.edits[0]["after"].as_array().unwrap().len(), 1);
        assert_eq!(reader.notes.len(), 1);
        assert_eq!(reader.notes[0]["kind"], json!("summary"));
        assert_eq!(reader.notes[0]["n"], json!(1));
        // Unknown numbers rebuild to nothing, not a panic.
        assert_eq!(reader.body(99), None);
        assert!(!reader.check(99));
        assert_eq!(reader.output(99), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn resumed_trace_recovers_number_and_last() {
        let dir = temp_dir("resume");
        let body = json!({"model": "m", "input": [{"role": "user", "content": "a"},
                                                  {"role": "assistant", "content": "b"}]});
        {
            let mut trace = Trace::new(&dir);
            assert_eq!(trace.request(&body, "input", 1, None), 1);
            trace.response(1, true, fields(vec![("output", json!([]))]));
        }
        // A resumed session continues the numbering and the keep/add chain: a retry of the
        // same request keeps every item and adds none, and no blob is stored twice.
        let blobs_before = std::fs::read_to_string(dir.join("blobs.jsonl")).unwrap();
        let mut trace = Trace::new(&dir);
        assert_eq!(trace.n, 1);
        assert_eq!(trace.last.len(), 2);
        assert_eq!(trace.request(&body, "input", 1, None), 2);
        drop(trace);
        assert_eq!(
            std::fs::read_to_string(dir.join("blobs.jsonl")).unwrap(),
            blobs_before
        );
        let reader = Reader::new(&dir);
        assert_eq!(reader.requests[&2]["keep"], json!(2));
        assert_eq!(reader.requests[&2]["add"], json!([]));
        assert_eq!(reader.body(2), Some(body));
        assert!(reader.check(2));
        assert_eq!(reader.output(1), Some(vec![]));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
