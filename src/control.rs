//! A session driven by a program instead of the terminal interface: the web and desktop
//! interface (server.py) and the ACP agent. Parity port of `control.py`.
//!
//! A Controller owns one session's Agent. It runs each turn in a thread, as the terminal
//! interface does (a snapshot of the files first, the environment and instructions in front
//! of the first message, messages typed meanwhile delivered at the model's next step), and
//! reports what happens as plain maps to whoever listens. What has happened before is read
//! back from the journal with `history()`, in the same shapes.
//!
//! The agent itself is behind a mutex the worker thread holds for a turn; everything
//! another thread needs mid-turn (cancel, queue, take pending) goes through the agent's
//! shared handle, as the Python original reaches the same state through attributes.

use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use crate::agent::{self, clip, Agent, AgentError, Shared};
use crate::mcp::truthy;

/// Python `str(value or "")`: a missing or null value is empty, as the original's
/// `str(cfg.get("api_base") or "")` reads it.
fn py_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(Value::Number(n)) => n.to_string(),
        Some(other) => other.to_string(),
    }
}
use crate::snapshots::{SnapshotEvent, Snapshots};
use crate::suggestions::Suggestions;
use crate::{
    attachments, compaction, export, hooks, inputs, judge, memory, providers, session, ui,
};

pub const OUTPUT_MAX: usize = 20000; // characters of a command's output sent to an interface; the whole is in the session
pub const TAIL_EVERY_S: f64 = 0.2; // how often a running command's output file is read for the interface
pub const WATCH_EVERY_S: f64 = 0.5; // how often the journal is looked at for what another Freehand process does
pub const IMAGES_MAX: usize = attachments::IMAGES_MAX;
const MANUAL_COMPACTION_KEEP_RECENT_TOKENS: i64 = 2_000;

/// Something the person has to know about before a turn can start; the message is for
/// them, *detail* (what a tool said) for a bug report.
#[derive(Debug, Clone)]
pub struct ControlError {
    pub message: String,
    pub detail: String,
}

impl ControlError {
    pub fn new(message: impl Into<String>) -> Self {
        ControlError {
            message: message.into(),
            detail: String::new(),
        }
    }
}

impl std::fmt::Display for ControlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ControlError {}

pub fn edit_event(data: &Map<String, Value>, you: bool) -> Map<String, Value> {
    if truthy(data.get("viewed")) {
        let viewed = data
            .get("viewed")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        return obj(json!({
            "type": "context_edit", "viewed": true,
            "note": ui::viewed_note(&viewed),
        }));
    }
    obj(json!({
        "type": "context_edit", "you": you,
        "note": ui::edit_note(data),
        "tokens_before": data.get("tokens_before").cloned().unwrap_or(Value::Null),
        "tokens_after": data.get("tokens_after_est").cloned().unwrap_or(Value::Null),
    }))
}

fn obj(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

fn py_int(v: Option<&Value>) -> i64 {
    match v {
        Some(Value::Number(n)) => n
            .as_i64()
            .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
        Some(Value::Bool(b)) => i64::from(*b),
        Some(Value::String(s)) => s.trim().parse().unwrap_or(0),
        _ => 0,
    }
}

fn py_float(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => s.trim().parse().unwrap_or(0.0),
        _ => 0.0,
    }
}

fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// The session so far as the events an interface shows, from its journal. "at" is when
/// each happened, where the journal says: how long a turn took is read from it.
pub fn history(d: &Path) -> Vec<Map<String, Value>> {
    let mut out: Vec<Map<String, Value>> = Vec::new();
    history_each(d, &mut |entry| out.push(entry));
    out
}

pub(crate) fn history_each(d: &Path, emit: &mut dyn FnMut(Map<String, Value>)) {
    history_each_records(d, None, 0, 0, emit);
}

/// `history_each` over one page of journal records (upstream 3a712af): `first`
/// is the turn number the page starts at and `image_offset` how many stored
/// images earlier messages already claimed. With no records, the whole journal.
fn history_each_records(
    d: &Path,
    records: Option<Vec<Value>>,
    first: i64,
    image_offset: i64,
    emit: &mut dyn FnMut(Map<String, Value>),
) {
    // One entry is held back: an interrupt marks the previous assistant
    // entry "cut", so it cannot be emitted before the next entry is known.
    let mut pending: Option<Map<String, Value>> = None;
    macro_rules! push {
        ($entry:expr) => {
            if let Some(prev) = pending.replace($entry) {
                emit(prev);
            }
        };
    }
    let mut asked = first;
    // the images sent with each message, stored in order: matched to the messages by when
    // they were sent (a rewound message keeps its images in the folder, so counting the
    // messages shown would go wrong after a rewind)
    let stored = export::stored_images(d);
    let mut pictures: Vec<(Value, Vec<String>)> = Vec::new();
    // One journal parse serves the image pairing and the timeline; with no
    // stored images every message's pictures are empty either way. The
    // known-calls index loads lazily, only for an old-format cut.
    let mut known = export::LazyKnown::new(d);
    let events = records.unwrap_or_else(|| export::journal(d));
    if !stored.is_empty() {
        let mut stored = stored.iter().skip(image_offset.max(0) as usize);
        for ev in &events {
            let Some(ev) = ev.as_object() else { continue };
            if ev.get("kind").and_then(Value::as_str) == Some("user")
                && py_int(ev.get("images")) != 0
            {
                let names: Vec<String> = (0..py_int(ev.get("images")))
                    .filter_map(|_| stored.next())
                    .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                    .collect();
                pictures.push((ev.get("ts").cloned().unwrap_or(Value::Null), names));
            }
        }
    }
    // Consuming iteration: timeline entries drop as they are transformed,
    // instead of staying resident beside the growing reply buffer.
    for e in export::timeline_events(events, &mut known, first) {
        let Some(e) = e.as_object() else { continue };
        let kind = e.get("kind").and_then(Value::as_str).unwrap_or_default();
        let get = |key: &str| e.get(key).cloned().unwrap_or(Value::Null);
        match kind {
            "user" => {
                let queued = truthy(e.get("queued"));
                let mut entry = obj(json!({
                    "type": "user", "text": get("text"), "queued": queued,
                    "images": e.get("images").cloned().unwrap_or(json!(0)),
                    "at": get("ts"),
                    "pictures": pictures.iter()
                        .find(|(ts, _)| *ts == get("ts"))
                        .map(|(_, names)| json!(names))
                        .unwrap_or_else(|| json!([])),
                }));
                if !queued {
                    entry.insert("n".into(), json!(asked)); // which of the person's messages this is: what a rewind names
                    asked += 1;
                }
                push!(entry);
            }
            "shared" => push!(obj(json!({
                "type": "shared",
                "text": clip(e.get("text").and_then(Value::as_str).unwrap_or_default(), OUTPUT_MAX),
            }))),
            "assistant" => push!(obj(json!({
                "type": "assistant", "text": get("text"), "at": get("ts"),
            }))),
            "reasoning" => push!(obj(json!({
                "type": "thought", "text": get("text"), "at": get("ts"),
            }))),
            "finish" => push!(obj(json!({
                "type": "finish", "summary": get("summary"), "at": get("ts"),
            }))),
            "edit" => {
                let mut data = Map::new();
                for key in [
                    "tokens_before",
                    "tokens_after_est",
                    "before",
                    "after",
                    "viewed",
                    "images_before",
                    "images_after",
                ] {
                    data.insert(key.into(), get(key));
                }
                push!(edit_event(&data, truthy(e.get("you"))));
            }
            "compaction" | "compaction_failed" => push!(obj(json!({
                "type": "compaction", "note": ui::compaction_note(e),
            }))),
            "interrupt" => {
                if let Some(last) = pending.as_mut() {
                    if last.get("type").and_then(Value::as_str) == Some("assistant") {
                        last.insert("cut".into(), json!(true)); // what the model was writing when it was stopped
                    }
                }
                push!(obj(json!({"type": "interrupt", "at": get("ts")})));
            }
            "refusal" => push!(obj(json!({
                "type": "turn_end", "status": "stopped_refusal", "summary": "",
            }))),
            "turn_end" => {
                // A refusal journals both "refusal" (shown as an empty-summary
                // turn_end for old sessions) and the turn_end with the summary;
                // keep only the one that says why.
                let refusal_placeholder = pending.as_ref().is_some_and(|prev| {
                    prev.get("type").and_then(Value::as_str) == Some("turn_end")
                        && prev.get("status").and_then(Value::as_str) == Some("stopped_refusal")
                        && prev.get("summary").and_then(Value::as_str) == Some("")
                });
                if refusal_placeholder
                    && e.get("status").and_then(Value::as_str) == Some("stopped_refusal")
                {
                    pending = None;
                }
                push!(obj(json!({
                    "type": "turn_end", "status": get("status"),
                    "summary": get("summary"), "at": get("ts"),
                })));
            }
            "changes" => push!(obj(json!({
                "type": "changes", "files": get("files"),
                "commit": get("commit"), "to": get("to"),
            }))),
            "bash" | "apply_patch" | "view_image" | "spawn_subagent" => {
                let result = e.get("result").and_then(Value::as_object);
                let args = e
                    .get("args")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                let args = if args.contains_key("_truncated") {
                    obj(json!({"command": args.get("_truncated").cloned().unwrap_or(Value::Null)}))
                } else {
                    args
                };
                let mut entry = obj(json!({
                    "type": "tool", "name": kind, "args": args,
                    "done": result.is_some_and(|r| !r.is_empty()),
                    "ok": true, "status": "",
                    "at": result.map(|r| r.get("ts").cloned().unwrap_or(Value::Null))
                        .unwrap_or(Value::Null),
                }));
                if kind == "bash" {
                    if let Some(result) = result.filter(|r| !r.is_empty()) {
                        let took = format!("{:.1}s", py_float(result.get("duration_s")));
                        let ok =
                            py_int(result.get("exit_code")) == 0 && !truthy(result.get("killed"));
                        // Bounded read, on demand: prefetching outputs in
                        // parallel batches measured slower on this CPU
                        // quota and raised the peak by ~22 MB, so each
                        // output is read where it is consumed.
                        let command = e
                            .get("args")
                            .and_then(Value::as_object)
                            .and_then(|a| a.get("command"))
                            .and_then(Value::as_str);
                        let path = export::py_str_always(result.get("output"), "None");
                        entry.insert(
                            "output".into(),
                            json!(agent::bash_output_clipped_at(
                                &path, command, 65_536, OUTPUT_MAX
                            )),
                        );
                        entry.insert("ok".into(), json!(ok));
                        entry.insert(
                            "status".into(),
                            json!(if truthy(result.get("killed")) {
                                format!("killed after {took}")
                            } else if ok {
                                took
                            } else {
                                format!("exit {} · {took}", py_str(result.get("exit_code")))
                            }),
                        );
                    }
                } else if kind == "spawn_subagent" {
                    if let Some(result) = result.filter(|r| !r.is_empty()) {
                        entry.insert(
                            "output".into(),
                            json!(clip(&py_str(result.get("output")), OUTPUT_MAX)),
                        );
                        entry.insert(
                            "status".into(),
                            json!(format!("{:.1}s", py_float(result.get("duration_s")))),
                        );
                    } else {
                        entry.insert("ok".into(), json!(false));
                        entry.insert(
                            "status".into(),
                            json!(if truthy(e.get("stopped")) {
                                "stopped"
                            } else {
                                "no result"
                            }),
                        );
                    }
                } else if result.is_none_or(|r| r.is_empty()) {
                    entry.insert("ok".into(), json!(false));
                    entry.insert(
                        "status".into(),
                        json!(if truthy(e.get("stopped")) {
                            "stopped"
                        } else {
                            "no result"
                        }),
                    );
                }
                push!(entry);
            }
            _ => {}
        }
    }
    if let Some(prev) = pending.take() {
        emit(prev);
    }
}

#[derive(Clone)]
struct TurnStart {
    offset: u64,
    line: i64,
    images: i64,
    preview: String,
    at: Value,
}

impl TurnStart {
    fn at(offset: u64, line: i64, images: i64) -> Self {
        TurnStart {
            offset,
            line,
            images,
            preview: String::new(),
            at: json!(0),
        }
    }
}

/// (device, inode, size, mtime nanos): whether the journal is the file the
/// index last read, and whether it only grew since.
type JournalStamp = (u64, u64, u64, i128);

fn journal_stamp(meta: &std::fs::Metadata) -> JournalStamp {
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i128)
        .unwrap_or(0);
    #[cfg(unix)]
    let (dev, ino) = {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino())
    };
    #[cfg(not(unix))]
    let (dev, ino) = (0, 0);
    (dev, ino, meta.len(), mtime)
}

struct HistoryIndexState {
    stamp: Option<JournalStamp>,
    turns: Vec<TurnStart>,
    tail: VecDeque<(u64, Value)>,
    lines: i64,
    images: i64,
}

/// Keep turn boundaries and a small parsed tail, never the (much larger)
/// command outputs (upstream 3a712af). Journal writes append, even a rewind.
/// Image files from withdrawn messages still occupy their original slots.
/// Older pages end at the next visible question, so a queued message and its
/// work always travel together.
pub struct HistoryIndex {
    state: Mutex<HistoryIndexState>,
}

impl Default for HistoryIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl HistoryIndex {
    pub const LINES: i64 = 420;
    pub const BYTES: u64 = 512 * 1024;
    pub const TURNS: usize = 32;

    pub fn new() -> Self {
        HistoryIndex {
            state: Mutex::new(HistoryIndexState {
                stamp: None,
                turns: Vec::new(),
                tail: VecDeque::new(),
                lines: 0,
                images: 0,
            }),
        }
    }

    /// Read whatever was appended since the last look (the whole journal the
    /// first time, or after it was replaced or shrank).
    fn extend(state: &mut HistoryIndexState, stream: &mut std::fs::File, stamp: JournalStamp) {
        use std::io::{BufRead, BufReader, Seek, SeekFrom};
        let mut start = 0u64;
        if let Some(prev) = state.stamp {
            if prev.0 == stamp.0 && prev.1 == stamp.1 {
                if prev.2 == stamp.2 && prev.3 == stamp.3 {
                    return;
                }
                if prev.2 < stamp.2 {
                    start = prev.2;
                }
            }
        }
        if start == 0 {
            state.turns.clear();
            state.tail.clear();
            state.lines = 0;
            state.images = 0;
        }
        state.stamp = None;
        if stream.seek(SeekFrom::Start(start)).is_err() {
            return;
        }
        let mut reader = BufReader::new(stream);
        let mut offset = start;
        let mut complete = true;
        while offset < stamp.2 {
            let mut raw = Vec::new();
            let read = {
                let mut limited = std::io::Read::take(&mut reader, stamp.2 - offset);
                limited.read_until(b'\n', &mut raw)
            };
            match read {
                Ok(0) | Err(_) => return,
                Ok(n) => offset += n as u64,
            }
            if !raw.ends_with(b"\n") {
                // A writer can still be finishing a record. Never cache that boundary.
                complete = false;
            }
            let Ok(ev) = serde_json::from_slice::<Value>(&raw) else {
                continue;
            };
            match ev.get("kind").and_then(Value::as_str) {
                Some("user") => {
                    if !truthy(ev.get("queued")) && !truthy(ev.get("context_only")) {
                        let text = match ev.get("text") {
                            None => String::new(),
                            Some(v) => export::py_str_always(Some(v), ""),
                        };
                        state.turns.push(TurnStart {
                            offset: offset - raw.len() as u64,
                            line: state.lines,
                            images: state.images,
                            preview: export::user_text(&text).chars().take(240).collect(),
                            at: ev
                                .get("ts")
                                .filter(|ts| truthy(Some(ts)))
                                .cloned()
                                .unwrap_or_else(|| json!(0)),
                        });
                    }
                    state.images += py_int(ev.get("images"));
                }
                Some("rewind") => {
                    let keep = py_int(ev.get("users")).max(0) as usize;
                    state.turns.truncate(keep);
                }
                _ => {}
            }
            state.lines += 1;
            state.tail.push_back((offset - raw.len() as u64, ev));
            while state.tail.len() as i64 > Self::LINES {
                state.tail.pop_front();
            }
            while state
                .tail
                .front()
                .is_some_and(|(pos, _)| offset - pos > Self::BYTES)
            {
                state.tail.pop_front();
            }
        }
        if complete {
            state.stamp = Some(stamp);
        }
    }

    /// One page of history: the newest turns, or the page ending where the
    /// `before` cursor (`"{turn}:{offset}"`) points. None when the cursor no
    /// longer names a turn (it was rewound, not merely followed by more).
    /// `sent_only` returns just the person's messages in the page, queued
    /// ones included, for the composer's input history.
    pub fn page(&self, d: &Path, before: &str, sent_only: bool) -> Option<Map<String, Value>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut stream = match std::fs::File::open(d.join("log").join("journal.jsonl")) {
            Ok(stream) => stream,
            Err(_) => {
                return if before.is_empty() {
                    Some(obj(json!({"history": [], "older": Value::Null})))
                } else {
                    None
                };
            }
        };
        let (records, first, start_images, previews, older) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let stamp = journal_stamp(&stream.metadata().ok()?);
            Self::extend(&mut state, &mut stream, stamp);
            let mut end = state.turns.len();
            let mut stop = TurnStart::at(stamp.2, state.lines, state.images);
            if !before.is_empty() {
                end = before.split(':').next()?.parse().ok()?;
                if end == 0
                    || end >= state.turns.len()
                    || before != format!("{end}:{}", state.turns[end].offset)
                {
                    return None;
                }
                stop = state.turns[end].clone();
            }
            let mut first = end.saturating_sub(1);
            while first > end.saturating_sub(Self::TURNS) {
                let prev = &state.turns[first - 1];
                if stop.line - prev.line > Self::LINES || stop.offset - prev.offset > Self::BYTES {
                    break;
                }
                first -= 1;
            }
            let start = if first > 0 {
                state.turns[first].clone()
            } else {
                TurnStart::at(0, 0, 0)
            };
            let previews: Vec<Value> = if before.is_empty() {
                state.turns[..first]
                    .iter()
                    .map(|turn| json!({"text": turn.preview, "at": turn.at}))
                    .collect()
            } else {
                Vec::new()
            };
            let records: Vec<Value> = if state
                .tail
                .front()
                .is_some_and(|(pos, _)| start.offset >= *pos)
            {
                state
                    .tail
                    .iter()
                    .filter(|(pos, _)| start.offset <= *pos && *pos < stop.offset)
                    .map(|(_, ev)| ev.clone())
                    .collect()
            } else {
                let mut raw = vec![0u8; (stop.offset - start.offset) as usize];
                if stream.seek(SeekFrom::Start(start.offset)).is_err()
                    || stream.read_exact(&mut raw).is_err()
                {
                    return None;
                }
                raw.split(|b| *b == b'\n')
                    .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
                    .collect()
            };
            let older = if first > 0 {
                json!(format!("{first}:{}", start.offset))
            } else {
                Value::Null
            };
            (records, first, start.images, previews, older)
        };
        if sent_only {
            // The composer needs full messages, including queued ones, but not the work between them.
            let inputs: Vec<Value> = records
                .into_iter()
                .filter(|ev| {
                    matches!(
                        ev.get("kind").and_then(Value::as_str),
                        Some("user") | Some("rewind")
                    )
                })
                .collect();
            let mut known = export::LazyKnown::new(d);
            let sent: Vec<Value> = export::timeline_events(inputs, &mut known, first as i64)
                .into_iter()
                .filter(|e| e.get("kind").and_then(Value::as_str) == Some("user"))
                .map(|e| e.get("text").cloned().unwrap_or(Value::Null))
                .collect();
            return Some(obj(json!({"sent": sent, "older": older})));
        }
        let mut shown: Vec<Map<String, Value>> = Vec::new();
        history_each_records(d, Some(records), first as i64, start_images, &mut |entry| {
            shown.push(entry)
        });
        Some(obj(json!({
            "history": shown,
            "previews": previews,
            "older": older,
        })))
    }
}

/// What a turn is at after *event*: thinking, writing, running a command (its first line)
/// or another tool, retrying, compacting; None once it ended. Events that say nothing new
/// keep *was*.
pub fn doing(
    event: &Map<String, Value>,
    was: Option<&Map<String, Value>>,
) -> Option<Map<String, Value>> {
    let kind = event
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let label: Vec<(String, Value)> = match was.and_then(|w| w.get("label")) {
        Some(label) if truthy(Some(label)) => vec![("label".into(), label.clone())],
        _ => Vec::new(),
    };
    let make = |kind: &str, extra: Vec<(String, Value)>| {
        let mut map = Map::new();
        map.insert("kind".into(), json!(kind));
        for (k, v) in extra.into_iter().chain(label.iter().cloned()) {
            map.insert(k, v);
        }
        Some(map)
    };
    match kind {
        "model_call" | "reasoning" | "tool_end" | "retry_end" => {
            if kind == "reasoning"
                && was.is_some_and(|w| w.get("kind").and_then(Value::as_str) == Some("thinking"))
            {
                was.cloned()
            } else {
                make("thinking", Vec::new())
            }
        }
        "text" => {
            if was.is_some_and(|w| w.get("kind").and_then(Value::as_str) == Some("writing")) {
                was.cloned()
            } else {
                make("writing", Vec::new())
            }
        }
        "tool_start" => {
            let args = event.get("args").and_then(Value::as_object);
            let description = args
                .and_then(|a| a.get("description"))
                .and_then(Value::as_str)
                .map(|d| {
                    d.split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .chars()
                        .take(120)
                        .collect::<String>()
                })
                .unwrap_or_default();
            let line = if !description.is_empty() {
                description.clone()
            } else {
                args.and_then(|a| a.get("command"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .lines()
                    .map(str::trim)
                    .find(|line| !line.is_empty())
                    .unwrap_or_default()
                    .to_string()
            };
            let mut map = Map::new();
            if event.get("name").and_then(Value::as_str) == Some("bash") {
                map.insert("kind".into(), json!("command"));
                map.insert(
                    "text".into(),
                    json!(line.chars().take(160).collect::<String>()),
                );
            } else {
                map.insert("kind".into(), json!("tool"));
                map.insert(
                    "text".into(),
                    json!(event
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()),
                );
            }
            if !description.is_empty() {
                map.insert("label".into(), json!(description));
            } else {
                for (k, v) in label {
                    map.insert(k, v);
                }
            }
            Some(map)
        }
        "retry" => make("retrying", Vec::new()),
        "compaction_start" => make("compacting", Vec::new()),
        "turn_end" | "idle" | "interrupt" => None,
        _ => was.cloned(),
    }
}

/// ui.bash_parts: a bash result as (output, succeeded, status such as "2.0s").
fn bash_parts(result: &str) -> (String, bool, String) {
    let (body, tail) = match result.rsplit_once('\n') {
        Some((body, tail)) if tail.starts_with('[') => (body.to_string(), tail.to_string()),
        _ => (result.to_string(), String::new()),
    };
    let ok = tail.starts_with("[exit 0");
    let parts: Vec<&str> = if tail.is_empty() {
        vec!["not run"]
    } else {
        tail.trim_matches(['[', ']']).split(", ").collect()
    };
    let status = if ok && parts.len() > 1 {
        parts[1..].join(" · ")
    } else {
        parts.join(" · ")
    };
    (body, ok, status)
}

/// ui.said_item: what the model had written of a reply when it was stopped, as an item of
/// its transcript in *provider*'s format.
fn said_item(provider: &str, text: &str) -> Option<Value> {
    match provider {
        providers::RESPONSES => Some(json!({
            "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        })),
        providers::CHAT => Some(json!({"role": "assistant", "content": text})),
        providers::ANTHROPIC => Some(json!({
            "role": "assistant", "content": [{"type": "text", "text": text}],
        })),
        _ => None,
    }
}

type Listener = Box<dyn Fn(&Map<String, Value>) + Send + Sync>;

/// Images as (name, bytes), as control.py passes them around.
pub type Images = Vec<(String, Vec<u8>)>;

struct State {
    busy: bool,
    compacting: bool,
    stopping: bool,
    closed: bool,
    fresh: bool,
    mcp_names: Option<Vec<String>>,
    mcp_refresh: Option<String>,
    mcp_native_tools: bool,
    queued: Vec<String>,
    waiting: Vec<Map<String, Value>>,
    deferred: Vec<(String, Images)>,
    pending: Map<String, Value>,
    tail: Option<Arc<AtomicBool>>,
    last_snap: Option<SnapshotEvent>,
    retry: Option<Map<String, Value>>,
    doing: Option<Map<String, Value>>,
    transport_notice: Option<Map<String, Value>>,
    seq: i64,
    buffer: VecDeque<Map<String, Value>>,
    titling: bool,
    asked_at: f64,
    said: String,
    said_at: i64,
    /// Journal offset before the current model call (upstream 4eab151).
    reply_start: u64,
    elsewhere: bool,
    elsewhere_since: Option<f64>,
    journal_size: u64,
    suggestion_turn: Option<String>,
    interrupted_event: Option<Map<String, Value>>,
    shell_proc: Option<Vec<inputs::ShellProcess>>,
    shell_cancel: Option<Arc<AtomicBool>>,
}

struct Inner {
    dir: PathBuf,
    cwd: PathBuf,
    agent: Mutex<Agent>,
    shared: Arc<Shared>,
    snaps: Snapshots,
    listeners: Mutex<Vec<(u64, Arc<Listener>)>>,
    self_weak: Mutex<Option<Weak<Inner>>>,
    next_listener: Mutex<u64>,
    state: Mutex<State>,
    suggestions: Suggestions,
    runtime: tokio::runtime::Runtime,
    history_index: HistoryIndex,
}

pub struct Controller {
    inner: Arc<Inner>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Inner {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn emit(&self, mut event: Map<String, Value>) {
        if event.get("type").and_then(Value::as_str) == Some("turn_end") {
            let status = event
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let turn = if matches!(status, "replied" | "done") {
                Some(uuid_hex())
            } else {
                None
            };
            self.state().suggestion_turn = turn.clone();
            // An optional inbox marker must not make an otherwise completed turn fail.
            let _ = session::_atomic_write_json(
                &self.dir.join(".state").join("workbench.json"),
                &json!({
                    "outcome": event.get("status").cloned().unwrap_or(Value::Null),
                    "time": now_s(),
                    "turn_id": turn,
                    "summary": event.get("summary").and_then(Value::as_str)
                        .unwrap_or_default().chars().take(300).collect::<String>(),
                }),
            );
        }
        let listeners: Vec<Arc<Listener>> = {
            let mut state = self.state();
            let kind = event
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            if kind == "retry" {
                state.retry = Some(event.clone());
            } else if matches!(
                kind.as_str(),
                "model_call"
                    | "text"
                    | "reasoning"
                    | "tool_start"
                    | "retry_end"
                    | "turn_end"
                    | "transport_fallback"
            ) {
                state.retry = None;
            }
            state.doing = doing(&event, state.doing.as_ref());
            if kind == "transport_fallback" {
                state.transport_notice = Some(event.clone());
            } else if matches!(kind.as_str(), "model_call" | "turn_end") {
                state.transport_notice = None;
            }
            if kind == "text" {
                // With its number, for a page that opens between two of them.
                if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                    state.said.push_str(delta);
                }
            } else if kind == "turn_end" {
                state.said = String::new();
            }
            state.seq += 1;
            event.insert("seq".into(), json!(state.seq));
            state.buffer.push_back(event.clone());
            while state.buffer.len() > 500 {
                state.buffer.pop_front();
            }
            self.listeners
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(_, listener)| Arc::clone(listener))
                .collect()
        };
        // Listeners are called outside the lock; one that went away must not stop the turn.
        for listener in listeners {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| listener(&event)));
        }
    }

    fn journal_size(&self) -> u64 {
        std::fs::metadata(self.dir.join("log").join("journal.jsonl"))
            .map(|m| m.len())
            .unwrap_or(0)
    }

    fn reply_written(&self, start: u64, size: u64) -> bool {
        // The agent appends to items before writing the assistant record.
        // Only the latter is visible to history.
        use std::io::{BufRead, BufReader, Seek, SeekFrom};
        if size <= start {
            return false;
        }
        let Ok(mut stream) = std::fs::File::open(self.dir.join("log").join("journal.jsonl")) else {
            return false;
        };
        if stream.seek(SeekFrom::Start(start)).is_err() {
            return false;
        }
        let mut reader = BufReader::new(stream);
        let mut offset = start;
        while offset < size {
            let mut raw = Vec::new();
            let read = {
                let mut limited = std::io::Read::take(&mut reader, size - offset);
                limited.read_until(b'\n', &mut raw)
            };
            match read {
                Ok(0) | Err(_) => break,
                Ok(n) => offset += n as u64,
            }
            // A partial record is not visible to history either.
            if let Ok(ev) = serde_json::from_slice::<Value>(&raw) {
                if ev.get("kind").and_then(Value::as_str) == Some("assistant") {
                    return true;
                }
            }
        }
        false
    }

    /// The (said, seq) to open with, once the journal stood still while the
    /// history was read: a reply that moved from the live buffer into the
    /// journal during the read is in the history, not repeated in `said`.
    fn opening_said(&self, size: u64) -> Option<(String, i64)> {
        let (mut said, start, seq) = {
            let state = self.state();
            (state.said.clone(), state.reply_start, state.seq)
        };
        if !said.is_empty() && self.reply_written(start, size) {
            said = String::new();
        }
        (size == self.journal_size()).then_some((said, seq))
    }

    /// Whether another Freehand process runs a turn of this session now: it holds the
    /// session's lock. Looked at with a shared lock let go at once, and only when there
    /// is reason to (see watch), since the other process could not take the lock in the
    /// moment this one holds it.
    fn locked_elsewhere(&self) -> bool {
        if self.state().busy || !crate::osutil::can_lock() {
            return false;
        }
        let Ok(file) = std::fs::File::open(session::session_lock_path(&self.dir)) else {
            return false;
        };
        if matches!(
            crate::osutil::lock_file(&file, false, false),
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock
        ) {
            return true;
        }
        crate::osutil::unlock_file(&file);
        false
    }

    fn mine(&self) {
        // What this process wrote to the journal is not another's work.
        self.state().journal_size = self.journal_size();
    }

    fn invalidate_suggestion(&self, persist: bool) {
        self.suggestions.cancel(None);
        self.state().suggestion_turn = None;
        if !persist {
            return;
        }
        let path = self.dir.join(".state").join("workbench.json");
        if let Ok(text) = crate::osutil::read_text(&path) {
            if let Ok(Value::Object(mut marker)) = serde_json::from_str::<Value>(&text) {
                marker.shift_remove("turn_id");
                let _ = session::_atomic_write_json(&path, &Value::Object(marker));
            }
        }
    }

    fn publish_suggestion(&self, result: Value) {
        let state = self.state();
        let turn = result.get("turn").and_then(Value::as_str);
        if !state.closed
            && !state.busy
            && turn.is_some()
            && turn == state.suggestion_turn.as_deref()
        {
            drop(state);
            let cfg = self.agent_cfg();
            if cfg.get("next_question") == Some(&Value::Bool(true)) {
                let mut event = obj(json!({"type": "suggestion"}));
                if let Value::Object(result) = result {
                    event.extend(result);
                }
                self.emit(event);
            }
        }
    }

    fn agent_cfg(&self) -> Map<String, Value> {
        // Mid-turn the worker holds the agent; the config does not change under it, so a
        // contended read falls back to the file the agent loaded.
        match self.agent.try_lock() {
            Ok(agent) => agent.cfg.clone(),
            Err(_) => crate::osutil::read_text(&self.dir.join("config.json"))
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default(),
        }
    }

    fn observe(&self, kind: &str, data: &Value) {
        let data = data.as_object().cloned().unwrap_or_default();
        match kind {
            "model_call" => {
                let start = self.journal_size();
                {
                    let mut state = self.state();
                    state.said = String::new();
                    state.said_at = py_int(data.get("items"));
                    state.reply_start = start;
                }
                self.emit(obj(json!({
                    "type": "model_call",
                    "turn": data.get("turn").cloned().unwrap_or(Value::Null),
                })));
            }
            "stream" => {
                if self.state().retry.is_some() {
                    self.emit(obj(json!({"type": "retry_end"})));
                }
                let event = data
                    .get("event")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let delta = data
                    .get("data")
                    .and_then(|d| d.get("delta"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                match event {
                    "response.output_text.delta" => {
                        self.emit(obj(json!({"type": "text", "delta": delta})));
                    }
                    "response.reasoning_summary_text.delta" => {
                        self.emit(obj(json!({"type": "reasoning", "delta": delta})));
                    }
                    "response.output_item.done"
                    | "response.completed"
                    | "response.reasoning_summary_part.done" => {
                        self.emit(obj(json!({"type": "block_end"})));
                    }
                    _ => {}
                }
            }
            "tool_start" => {
                let name = data.get("name").cloned().unwrap_or(Value::Null);
                self.emit(obj(json!({
                    "type": "tool_start", "name": name,
                    "args": data.get("args").cloned().unwrap_or(Value::Null),
                })));
                if data.get("name").and_then(Value::as_str) == Some("bash") {
                    self.follow_output();
                }
            }
            "tool_end" => {
                if let Some(tail) = self.state().tail.clone() {
                    tail.store(true, Ordering::SeqCst);
                }
                let result = py_str(data.get("result"));
                let (output, ok, status) =
                    if data.get("name").and_then(Value::as_str) == Some("bash") {
                        bash_parts(&result)
                    } else {
                        (result, true, String::new())
                    };
                self.emit(obj(json!({
                    "type": "tool_end",
                    "name": data.get("name").cloned().unwrap_or(Value::Null),
                    "output": clip(&output, OUTPUT_MAX), "ok": ok, "status": status,
                })));
            }
            "compaction_start" => self.emit(obj(json!({"type": "compaction_start"}))),
            "compaction" | "compaction_failed" => {
                let mut event = obj(json!({
                    "type": "compaction", "note": ui::compaction_note(&data),
                }));
                event.insert("state".into(), Value::Object(self.state_map()));
                self.emit(event);
            }
            "transcript_edit" => {
                let mut event = edit_event(
                    &data,
                    data.get("when").and_then(Value::as_str) == Some("between turns"),
                );
                event.insert("state".into(), Value::Object(self.state_map()));
                self.emit(event);
            }
            "delivered" => {
                let text = data
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let entry = self.forget_waiting(&text, "steer", false);
                let pictures: Vec<String> = data
                    .get("images")
                    .and_then(Value::as_array)
                    .map(|images| {
                        images
                            .iter()
                            .filter_map(|p| {
                                let url = p.get("image_url")?.as_str()?;
                                let encoded = url.split_once(',')?.1;
                                use base64::Engine;
                                let bytes = base64::engine::general_purpose::STANDARD
                                    .decode(encoded)
                                    .ok()?;
                                export::store_image(&self.dir, &bytes)
                                    .ok()?
                                    .file_name()
                                    .map(|n| n.to_string_lossy().into_owned())
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                self.emit(obj(json!({
                    "type": "user", "text": text, "queued": true,
                    "queue_id": entry.as_ref()
                        .and_then(|e| e.get("id").cloned()).unwrap_or(Value::Null),
                    "images": pictures.len(), "pictures": pictures,
                })));
            }
            "retry" => {
                self.state().said = String::new(); // the call streams the whole reply again
                let mut event = obj(json!({"type": "retry"}));
                event.extend(data);
                self.emit(event);
            }
            "transport_fallback" => {
                self.state().said = String::new();
                let mut event = obj(json!({"type": "transport_fallback"}));
                event.extend(data);
                self.emit(event);
            }
            _ => {}
        }
    }

    fn follow_output(&self) {
        // While a command runs, pass on what it prints. The runtime writes a command's
        // output to a file of its own as it comes; that file is read here, so the runtime
        // does not have to know anybody is watching.
        let out_dir = self.dir.join("log").join("outputs");
        let before: std::collections::HashSet<String> = match std::fs::read_dir(&out_dir) {
            Ok(entries) => entries
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect(),
            Err(_) => return,
        };
        let stop = Arc::new(AtomicBool::new(false));
        self.state().tail = Some(Arc::clone(&stop));
        let weak = self.weak();
        std::thread::Builder::new()
            .name("freehand-tail".into())
            .spawn(move || {
                let Some(inner) = weak.upgrade() else { return };
                let mut path: Option<PathBuf> = None;
                let mut sent = 0usize;
                let mut skipped = false;
                let mut pos = 0u64;
                let mut carry: Vec<u8> = Vec::new();
                while sent < OUTPUT_MAX {
                    let done = {
                        let deadline =
                            std::time::Instant::now() + Duration::from_secs_f64(TAIL_EVERY_S);
                        while !stop.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                        stop.load(Ordering::SeqCst)
                    };
                    if path.is_none() {
                        let mut new: Vec<String> = std::fs::read_dir(&out_dir)
                            .map(|entries| {
                                entries
                                    .flatten()
                                    .map(|e| e.file_name().to_string_lossy().into_owned())
                                    .filter(|name| !before.contains(name))
                                    .collect()
                            })
                            .unwrap_or_default();
                        new.sort();
                        path = new.last().map(|name| out_dir.join(name));
                    }
                    if let Some(path) = &path {
                        let mut raw = Vec::new();
                        if let Ok(mut file) = std::fs::File::open(path) {
                            use std::io::{Seek, SeekFrom};
                            let _ = file.seek(SeekFrom::Start(pos));
                            let _ = file
                                .by_ref()
                                .take((OUTPUT_MAX * 4) as u64)
                                .read_to_end(&mut raw);
                        }
                        pos += raw.len() as u64;
                        carry.extend_from_slice(&raw);
                        // Incremental UTF-8 with replacement, keeping a split sequence.
                        let valid = match std::str::from_utf8(&carry) {
                            Ok(_) => carry.len(),
                            Err(e) => e.valid_up_to(),
                        };
                        let mut text = String::from_utf8_lossy(&carry[..valid]).into_owned();
                        carry.drain(..valid);
                        if !skipped {
                            // the file's first line is the command itself
                            match text.find('\n') {
                                Some(at) => {
                                    text = text[at + 1..].to_string();
                                    skipped = true;
                                }
                                None => text = String::new(),
                            }
                        }
                        if !text.is_empty() && !done {
                            sent += text.chars().count();
                            inner.emit(obj(json!({"type": "tool_output", "delta": text})));
                        }
                    }
                    if done {
                        return;
                    }
                }
            })
            .ok();
    }

    fn weak(&self) -> Weak<Inner> {
        // Inner is always held through Arc<Inner> by Controller and its threads; the
        // observer/watch/tail threads capture a Weak made at construction. This helper
        // is only reached from those, via the stored weak below.
        self.self_weak
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .expect("controller weak set at construction")
    }

    fn forget_waiting(&self, text: &str, mode: &str, latest: bool) -> Option<Map<String, Value>> {
        let mut state = self.state();
        let indices: Vec<usize> = if latest {
            (0..state.waiting.len()).rev().collect()
        } else {
            (0..state.waiting.len()).collect()
        };
        for i in indices {
            let entry = &state.waiting[i];
            if entry.get("text").and_then(Value::as_str) == Some(text)
                && entry.get("mode").and_then(Value::as_str) == Some(mode)
            {
                return Some(state.waiting.remove(i));
            }
        }
        None
    }

    fn asked(&self) -> Vec<Map<String, Value>> {
        export::timeline(&self.dir)
            .into_iter()
            .filter_map(|e| e.as_object().cloned())
            .filter(|e| {
                e.get("kind").and_then(Value::as_str) == Some("user") && !truthy(e.get("queued"))
            })
            .collect()
    }

    /// How many messages the person sent as turns, without rebuilding the timeline.
    fn asked_count(&self) -> i64 {
        export::asked_count(&self.dir)
    }

    fn messages(&self) -> Vec<Value> {
        crate::osutil::read_text(&self.dir.join("messages.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default()
    }

    fn save_messages(&self, records: &[Value]) {
        let _ = session::_atomic_write_json(
            &self.dir.join("messages.json"),
            &Value::Array(records.to_vec()),
        );
    }

    fn report_changes(&self, commit: Option<&str>) {
        let Some(commit) = commit else { return };
        if self.snaps.disabled().is_some() {
            return;
        }
        let Ok(found) = self.snaps.diff(commit, None, 0, "", None) else {
            return;
        };
        let Some(to) = found.get("to").and_then(Value::as_str) else {
            return;
        };
        self.snaps.finish(commit, to);
        let files = found.get("files").cloned().unwrap_or(json!([]));
        if files.as_array().is_some_and(|f| !f.is_empty()) {
            let files: Vec<Value> = files
                .as_array()
                .map(|f| f.iter().take(200).cloned().collect())
                .unwrap_or_default();
            if let Ok(agent) = self.agent.try_lock() {
                let mut fields = Map::new();
                fields.insert("files".into(), json!(files));
                fields.insert("commit".into(), json!(commit));
                fields.insert("to".into(), json!(to));
                agent.journal("changes", fields);
            }
            self.emit(obj(json!({
                "type": "changes", "files": files, "commit": commit, "to": to,
            })));
        }
    }
}

fn uuid_hex() -> String {
    // uuid4 hex, as the original's uuid.uuid4().hex
    let mut bytes = [0u8; 16];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        let _ = file.read_exact(&mut bytes);
    } else {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default();
        bytes.copy_from_slice(&seed.to_le_bytes());
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    crate::osutil::hex_lower(&bytes)
}

impl Controller {
    pub fn new(session_dir: &Path, cwd: &Path) -> Result<Self, String> {
        Self::open(session_dir, cwd, false)
    }

    /// The web interface's open: the transcript is counted and hashed but
    /// not parsed until a message, rewind, context view or the like needs
    /// the items (P6). ACP and the terminal keep the eager `new`.
    pub fn new_lazy(session_dir: &Path, cwd: &Path) -> Result<Self, String> {
        Self::open(session_dir, cwd, true)
    }

    fn open(session_dir: &Path, cwd: &Path, lazy: bool) -> Result<Self, String> {
        let mut agent = Agent::new(session_dir.to_path_buf());
        agent.log_to_stderr = false;
        agent.steerable = true; // someone types here: a message can steer a running response
        hooks::attach(&mut agent, session_dir, cwd);
        let resumed = if lazy {
            agent.start_lazy()?
        } else {
            agent.start()?
        };
        let fresh = !resumed || agent.items_len() == 0;
        let workdir = agent
            .cfg
            .get("workdir")
            .and_then(Value::as_str)
            .filter(|w| !w.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| cwd.to_path_buf());
        let snaps = Snapshots::new(session_dir, &workdir);
        let shared = Arc::clone(&agent.shared);
        let marker: Map<String, Value> =
            crate::osutil::read_text(&session_dir.join(".state").join("workbench.json"))
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
        let suggestion_turn = if matches!(
            marker.get("outcome").and_then(Value::as_str),
            Some("replied" | "done")
        ) {
            marker
                .get("turn_id")
                .and_then(Value::as_str)
                .map(str::to_string)
        } else {
            None
        };
        // Suggestions publish through the controller; the weak is filled in below, once
        // the Inner exists.
        let publish_weak: Arc<Mutex<Option<Weak<Inner>>>> = Arc::new(Mutex::new(None));
        let suggestions = {
            let publish_weak = Arc::clone(&publish_weak);
            Suggestions::with_runner(
                session_dir.join(".state").join("suggestion.json"),
                move |result: Value| {
                    if let Some(inner) = publish_weak
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .and_then(Weak::upgrade)
                    {
                        inner.publish_suggestion(result);
                    }
                },
                Some(crate::suggestions::agent_runner()),
            )
        };
        let inner = Arc::new(Inner {
            dir: session_dir.to_path_buf(),
            cwd: cwd.to_path_buf(),
            agent: Mutex::new(agent),
            shared,
            snaps,
            listeners: Mutex::new(Vec::new()),
            next_listener: Mutex::new(0),
            self_weak: Mutex::new(None),
            state: Mutex::new(State {
                busy: false,
                compacting: false,
                stopping: false,
                closed: false,
                fresh,
                mcp_names: None,
                mcp_refresh: None,
                mcp_native_tools: false,
                queued: Vec::new(),
                waiting: Vec::new(),
                deferred: Vec::new(),
                pending: Map::new(),
                tail: None,
                last_snap: None,
                retry: None,
                doing: None,
                transport_notice: None,
                seq: 0,
                buffer: VecDeque::new(),
                titling: false,
                asked_at: 0.0,
                said: String::new(),
                said_at: -1,
                reply_start: 0,
                elsewhere: false,
                elsewhere_since: None,
                journal_size: 0,
                suggestion_turn,
                interrupted_event: None,
                shell_proc: None,
                shell_cancel: None,
            }),
            suggestions,
            history_index: HistoryIndex::new(),
            runtime: tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?,
        });
        *inner.self_weak.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(&inner));
        *publish_weak.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(&inner));
        {
            let weak = Arc::downgrade(&inner);
            inner
                .agent
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .set_observer(Some(Box::new(move |kind: &str, data: &Value| {
                    if let Some(inner) = weak.upgrade() {
                        inner.observe(kind, data);
                    }
                })));
        }
        // Another Freehand process (the terminal, a second server) may run a turn of this
        // session: it holds the session's lock, and what it does goes into the journal.
        // A watcher follows it for the page.
        let elsewhere = inner.locked_elsewhere();
        {
            let mut state = inner.state();
            state.elsewhere = elsewhere;
            state.journal_size = inner.journal_size();
        }
        {
            let weak = Arc::downgrade(&inner);
            std::thread::Builder::new()
                .name("freehand-watch".into())
                .spawn(move || watch(weak))
                .ok();
        }
        Ok(Controller {
            inner,
            worker: Mutex::new(None),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }

    pub fn agent_cfg(&self) -> Map<String, Value> {
        self.inner.agent_cfg()
    }

    /// Apply model/effort overrides for one resumed run without changing config.json.
    /// Provider switches are handled in-memory because the selected model may be
    /// routed to a different API by the configured gateway.
    pub fn apply_run_overrides(&self, overrides: &Map<String, Value>) -> Result<(), String> {
        let mut agent = self.inner.agent.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(model) = overrides
            .get("model")
            .and_then(Value::as_str)
            .filter(|model| !model.is_empty())
        {
            let cfg = agent.cfg.clone();
            if let Some(gateway) = cfg.get("gateway").and_then(Value::as_object) {
                let route = session::gateway_route(model, gateway);
                let provider = route
                    .get("provider")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                if !provider.is_empty() && provider != agent.provider.name() {
                    agent.switch_api(model, &provider, route)?;
                }
            }
            agent.cfg.insert("model".into(), json!(model));
            let changes = session::model_changes(&agent.cfg, model);
            agent.cfg.extend(changes);
        }
        for (key, value) in overrides {
            agent.cfg.insert(key.clone(), value.clone());
        }
        agent.load_prompt();
        Ok(())
    }

    pub fn fresh(&self) -> bool {
        self.inner.state().fresh
    }

    pub fn busy(&self) -> bool {
        self.inner.state().busy
    }

    pub fn set_mcp_names(&self, names: Vec<String>) {
        let mut state = self.inner.state();
        state.mcp_names = Some(names);
        state.mcp_native_tools = false;
    }

    /// Expose ACP-injected MCP servers as structured provider tools for this session.
    pub fn set_native_mcp(&self, names: Vec<String>, handler: agent::NativeMcpHandler) {
        let enabled = !names.is_empty();
        self.inner
            .agent
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_native_mcp(names.clone(), enabled.then_some(handler));
        let mut state = self.inner.state();
        state.mcp_names = Some(names);
        state.mcp_native_tools = enabled;
    }

    pub fn set_mcp_refresh(&self, refresh: String) {
        self.inner.state().mcp_refresh = Some(refresh);
    }

    pub fn set_closed(&self) {
        self.inner.state().closed = true;
    }

    pub fn suggestions_cancel(&self) {
        self.inner.suggestions.cancel(None);
    }

    pub fn stop_tail(&self) {
        if let Some(tail) = self.inner.state().tail.clone() {
            tail.store(true, Ordering::SeqCst);
        }
    }

    pub fn add_listener(&self, listener: Listener) -> u64 {
        let mut next = self
            .inner
            .next_listener
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *next += 1;
        let id = *next;
        self.inner
            .listeners
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((id, Arc::new(listener)));
        id
    }

    pub fn remove_listener(&self, id: u64) {
        self.inner
            .listeners
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|(existing, _)| *existing != id);
    }

    pub fn locked_elsewhere(&self) -> bool {
        self.inner.locked_elsewhere()
    }

    pub fn wait_snapshot(&self) {
        self.inner.wait_snapshot();
    }

    pub fn join_worker(&self, timeout: Duration) {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let done = match self
                .worker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
            {
                Some(worker) => worker.is_finished(),
                None => true,
            };
            if done || std::time::Instant::now() >= deadline {
                if done {
                    if let Some(worker) =
                        self.worker.lock().unwrap_or_else(|e| e.into_inner()).take()
                    {
                        let _ = worker.join();
                    }
                }
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Start a turn, steer the running one, or defer a separate turn until it finishes.
    /// Returns "started" or "queued". Raises ControlError when there is nothing to sign a
    /// request with.
    pub fn send(&self, text: &str, images: Vec<(String, Vec<u8>)>) -> Result<String, ControlError> {
        self.send_mode(text, images, "steer")
    }

    pub fn send_mode(
        &self,
        text: &str,
        images: Images,
        mode: &str,
    ) -> Result<String, ControlError> {
        if mode != "steer" && mode != "queue" {
            return Err(ControlError::new("Message mode must be steer or queue."));
        }
        let text = text.trim().to_string();
        if text.is_empty() && images.is_empty() {
            return Err(ControlError::new("The message is empty."));
        }
        let text = if text.is_empty() {
            "(see the image)".to_string()
        } else {
            text
        };
        {
            let mut state = self.inner.state();
            if state.compacting {
                return Err(ControlError::new(
                    "Context compaction is running; send again when it finishes.",
                ));
            }
            if state.busy {
                let parts: Vec<Value> = images
                    .iter()
                    .filter_map(|(_, data)| agent::image_part(data))
                    .collect();
                let attachments: Vec<Value> = images
                    .iter()
                    .map(|(name, data)| {
                        let picture =
                            export::store_image(&self.inner.dir.join(".state").join("queue"), data)
                                .ok()
                                .and_then(|p| {
                                    p.file_name().map(|n| n.to_string_lossy().into_owned())
                                })
                                .unwrap_or_default();
                        json!({"name": name, "picture": picture})
                    })
                    .collect();
                state.queued.push(text.clone());
                state.waiting.push(obj(json!({
                    "id": uuid_hex(), "text": text, "mode": mode,
                    "images": attachments,
                })));
                if mode == "queue" {
                    state.deferred.push((text, images));
                } else {
                    self.inner.shared.queue_message(&text, parts);
                }
                drop(state);
                let mut event = obj(json!({"type": "queue_changed"}));
                event.insert("state".into(), Value::Object(self.inner.state_map()));
                self.inner.emit(event);
                return Ok("queued".into());
            }
        }
        if self.inner.locked_elsewhere() {
            self.inner.state().elsewhere = true;
            return Err(ControlError::new(
                "The model is working on this session in another Freehand window or \
                 terminal. Your message stays in the input: send it once that turn is done.",
            ));
        }
        let problem = session::credentials_problem(&self.inner.agent_cfg())
            .ok()
            .flatten();
        if let Some(problem) = problem {
            return Err(ControlError::new(problem));
        }
        self.inner.invalidate_suggestion(true);
        self.inner.shared.reset_cancel();
        {
            let mut state = self.inner.state();
            state.stopping = false;
            state.busy = true;
            state.asked_at = now_s();
        }
        let images_len = images.len();
        self.inner.emit(obj(json!({
            "type": "user", "text": text, "images": images_len,
            "n": self.inner.asked_count(),
        })));
        let inner = Arc::clone(&self.inner);
        let worker = std::thread::Builder::new()
            .name("freehand-turn".into())
            .spawn(move || work(&inner, text, images))
            .map_err(|e| ControlError::new(e.to_string()))?;
        *self.worker.lock().unwrap_or_else(|e| e.into_inner()) = Some(worker);
        Ok("started".into())
    }

    /// Start a forced context compaction without adding a user prompt to the transcript.
    /// The returned receiver completes after the worker has restored the session to idle.
    pub fn start_compaction(
        &self,
    ) -> Result<std::sync::mpsc::Receiver<Result<bool, ControlError>>, ControlError> {
        let inner = Arc::clone(&self.inner);
        if inner.locked_elsewhere() {
            inner.state().elsewhere = true;
            return Err(ControlError::new(
                "The model is working on this session in another Freehand window or terminal.",
            ));
        }
        if let Some(problem) = session::credentials_problem(&inner.agent_cfg())
            .ok()
            .flatten()
        {
            return Err(ControlError::new(problem));
        }
        inner.invalidate_suggestion(true);
        inner.shared.reset_cancel();
        {
            let mut state = inner.state();
            if state.busy {
                return Err(ControlError::new("This waits until the model is done."));
            }
            state.compacting = true;
            state.stopping = false;
            state.busy = true;
            state.asked_at = now_s();
        }
        let (send, receive) = std::sync::mpsc::channel();
        let worker_inner = Arc::clone(&inner);
        let worker = match std::thread::Builder::new()
            .name("freehand-compaction".into())
            .spawn(move || {
                let result = {
                    let mut agent = worker_inner.agent.lock().unwrap_or_else(|e| e.into_inner());
                    let configured = agent.cfg.get("compaction").and_then(Value::as_object);
                    let provider = agent
                        .cfg
                        .get("provider")
                        .and_then(Value::as_str)
                        .unwrap_or("openai-responses");
                    let model = agent
                        .cfg
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let model_key = format!("{provider}/{model}");
                    let custom_keep_recent = configured.is_some_and(|settings| {
                        settings.contains_key("keep_recent_tokens")
                            || settings
                                .get("model_overrides")
                                .and_then(Value::as_object)
                                .and_then(|overrides| overrides.get(&model_key))
                                .and_then(Value::as_object)
                                .is_some_and(|override_| {
                                    override_.contains_key("keep_recent_tokens")
                                })
                    });
                    let original = if custom_keep_recent {
                        None
                    } else {
                        compaction::settings(&agent.cfg).ok().map(|mut settings| {
                            settings.insert(
                                "keep_recent_tokens".into(),
                                json!(MANUAL_COMPACTION_KEEP_RECENT_TOKENS),
                            );
                            agent
                                .cfg
                                .insert("compaction".into(), Value::Object(settings))
                        })
                    };
                    let result = worker_inner
                        .runtime
                        .block_on(agent.compact_context(true))
                        .map(|before| before.is_some())
                        .map_err(|exc| ControlError::new(exc.to_string()));
                    if let Some(original) = original {
                        if let Some(original) = original {
                            agent.cfg.insert("compaction".into(), original);
                        } else {
                            agent.cfg.remove("compaction");
                        }
                    }
                    result
                };
                let journal_size = worker_inner.journal_size();
                {
                    let mut state = worker_inner.state();
                    state.journal_size = journal_size;
                    state.busy = false;
                    state.compacting = false;
                    state.stopping = false;
                }
                worker_inner.emit(obj(json!({
                    "type": "idle", "state": worker_inner.state_map(),
                })));
                let _ = send.send(result);
            }) {
            Ok(worker) => worker,
            Err(exc) => {
                let mut state = inner.state();
                state.busy = false;
                state.compacting = false;
                state.stopping = false;
                return Err(ControlError::new(exc.to_string()));
            }
        };
        *self.worker.lock().unwrap_or_else(|e| e.into_inner()) = Some(worker);
        Ok(receive)
    }

    pub fn interrupt(&self) {
        {
            let (shell, cancel) = {
                let state = self.inner.state();
                (state.shell_proc.clone(), state.shell_cancel.clone())
            };
            if let Some(cancel) = &cancel {
                cancel.store(true, Ordering::SeqCst);
            }
            if let Some(shell) = shell {
                if let Some(proc) = shell.first() {
                    inputs::stop_shell(proc);
                }
                return;
            }
        }
        let first = {
            let mut state = self.inner.state();
            if !state.busy {
                return;
            }
            let first = !state.stopping;
            state.stopping = true;
            first
        };
        if first {
            self.inner.emit(obj(json!({"type": "stopping"})));
        }
        self.inner.shared.cancel();
    }

    /// An image the model shows in a reply (`![...](path)`): read for the page, but only
    /// an image (by its bytes), and only from the working directory, its Git worktrees,
    /// the session or the temp directories, so a reply cannot put an unrelated file of
    /// the machine on the page.
    pub fn image_file(&self, raw: &str) -> Result<(Vec<u8>, String), crate::server::ApiError> {
        const IMAGE_FILE_MAX: u64 = 20_000_000;
        let cfg = self.inner.agent_cfg();
        let workdir = cfg
            .get("workdir")
            .and_then(Value::as_str)
            .filter(|w| !w.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| self.inner.cwd.clone());
        let workdir = resolve(&expand_user(&workdir));
        let path = expand_user(Path::new(raw.strip_prefix("file://").unwrap_or(raw)));
        let path = resolve(&if path.is_absolute() {
            path
        } else {
            workdir.join(path)
        });
        let roots = [
            workdir,
            resolve(&self.inner.dir),
            resolve(&std::env::temp_dir()),
            resolve(Path::new("/tmp")),
        ];
        if !path.is_file()
            || (!roots.iter().any(|root| path.starts_with(root))
                && !crate::workbench::in_related_worktree(&roots[0], &path))
        {
            return Err(crate::server::ApiError::new(404, "No such image here."));
        }
        if std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) > IMAGE_FILE_MAX {
            return Err(crate::server::ApiError::new(
                413,
                "The image is too large to show.",
            ));
        }
        let data = std::fs::read(&path)
            .map_err(|_| crate::server::ApiError::new(404, "No such image here."))?;
        let kind = providers::image_mime(&data);
        if kind.is_empty() {
            return Err(crate::server::ApiError::new(404, "That is not an image."));
        }
        Ok((data, kind.to_string()))
    }
}

// ---- the web interface's surface (state/configure/undo/rewind/shell/context) -------------- //

/// One item of the transcript for the context view: what it is, how big, and how it starts.
/// The three APIs keep different shapes; this reads all of them.
pub fn item_summary(item: &Value) -> Map<String, Value> {
    // len(json.dumps(item, ensure_ascii=False))
    let size = py_json_len(item);
    let mut kind = "note";
    let mut texts: Vec<String> = Vec::new();
    if let Some(item) = item.as_object() {
        let role = item.get("role").and_then(Value::as_str).unwrap_or_default();
        let typ = item.get("type").and_then(Value::as_str).unwrap_or_default();
        let content = item.get("content");
        let blocks: Vec<&Map<String, Value>> = content
            .and_then(Value::as_array)
            .map(|blocks| blocks.iter().filter_map(Value::as_object).collect())
            .unwrap_or_default();
        let types: Vec<&str> = blocks
            .iter()
            .filter_map(|b| b.get("type").and_then(Value::as_str))
            .collect();
        if typ == "reasoning"
            || (types
                .iter()
                .any(|t| matches!(*t, "thinking" | "redacted_thinking"))
                && !types.iter().any(|t| matches!(*t, "text" | "tool_use")))
        {
            kind = "reasoning";
        } else if typ == "function_call"
            || (role == "assistant"
                && (truthy(item.get("tool_calls")) || types.contains(&"tool_use")))
        {
            kind = "call";
        } else if typ == "function_call_output" || role == "tool" || types.contains(&"tool_result")
        {
            kind = "result";
        } else if role == "user" {
            kind = "user";
        } else if role == "assistant" {
            kind = "assistant";
        }
        if let Some(Value::String(text)) = content {
            texts.push(text.clone());
        }
        for block in &blocks {
            let command = block
                .get("input")
                .and_then(Value::as_object)
                .and_then(|input| input.get("command"));
            let text = [block.get("text"), block.get("content"), command]
                .into_iter()
                .flatten()
                .find(|v| truthy(Some(v)));
            texts.push(py_str(text));
        }
        texts.push(py_str(item.get("output")));
        if let Some(summary) = item.get("summary").and_then(Value::as_array) {
            for part in summary.iter().filter_map(Value::as_object) {
                texts.push(py_str(part.get("text")));
            }
        }
        if typ == "function_call" {
            let arguments = py_str(item.get("arguments"));
            let arguments = if arguments.is_empty() {
                "{}".to_string()
            } else {
                arguments
            };
            match serde_json::from_str::<Value>(&arguments) {
                Ok(parsed) => {
                    let command = parsed
                        .as_object()
                        .and_then(|o| o.get("command"))
                        .filter(|v| truthy(Some(v)));
                    texts.push(match command {
                        Some(command) => py_str(Some(command)),
                        None => py_str(item.get("arguments")),
                    });
                }
                Err(_) => texts.push(py_str(item.get("arguments"))),
            }
        }
        if let Some(calls) = item.get("tool_calls").and_then(Value::as_array) {
            for call in calls.iter().filter_map(Value::as_object) {
                texts.push(py_str(
                    call.get("function")
                        .and_then(Value::as_object)
                        .and_then(|f| f.get("arguments")),
                ));
            }
        }
    }
    let dumped = item.to_string();
    let images = if size < 5_000_000 {
        dumped.matches("\"input_image\"").count() + dumped.matches("\"image\"").count()
    } else {
        0
    };
    let preview: String = texts
        .iter()
        .filter(|t| !t.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(160)
        .collect();
    if kind == "user" && preview.starts_with("[harness]") {
        kind = "note";
    }
    obj(json!({
        "kind": kind, "chars": size, "preview": preview, "images": images,
    }))
}

fn py_json_len(value: &Value) -> usize {
    // json.dumps(value, ensure_ascii=False) with default separators, counted in characters.
    match value {
        Value::Null => 4,
        Value::Bool(b) => b.to_string().len(),
        Value::Number(n) => n.to_string().len(),
        Value::String(s) => serde_json::to_string(s)
            .map(|text| text.chars().count())
            .unwrap_or(0),
        Value::Array(items) => {
            2 + items.iter().map(py_json_len).sum::<usize>() + items.len().saturating_sub(1) * 2
        }
        Value::Object(map) => {
            2 + map
                .iter()
                .map(|(k, v)| py_json_len(&Value::String(k.clone())) + 2 + py_json_len(v))
                .sum::<usize>()
                + map.len().saturating_sub(1) * 2
        }
    }
}

impl Inner {
    fn agent_meta(&self) -> Map<String, Value> {
        match self.agent.try_lock() {
            Ok(agent) => agent.meta.clone(),
            Err(_) => crate::osutil::read_text(&self.dir.join(".state").join("meta.json"))
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default(),
        }
    }

    fn items_len(&self) -> usize {
        match self.agent.try_lock() {
            Ok(agent) => agent.items_len(),
            // Busy: count by streaming instead of parsing the whole
            // transcript into a value tree on every state poll.
            Err(_) => session::transcript_items_len(&self.dir),
        }
    }

    /// What an interface shows around the conversation: the model, the context, the cost.
    fn state_map(&self) -> Map<String, Value> {
        let cfg = self.agent_cfg();
        let meta = self.agent_meta();
        let info = session::info(&self.dir);
        let (
            queued,
            waiting,
            busy,
            stopping,
            retry,
            transport_notice,
            elsewhere,
            asked_at,
            elsewhere_since,
            suggestion_turn,
            pending,
        ) = {
            let state = self.state();
            (
                state.queued.clone(),
                state.waiting.clone(),
                state.busy,
                state.stopping,
                state.retry.clone(),
                state.transport_notice.clone(),
                state.elsewhere,
                state.asked_at,
                state.elsewhere_since,
                state.suggestion_turn.clone(),
                state.pending.clone(),
            )
        };
        let provider = {
            let name = py_str(cfg.get("provider"));
            if name.is_empty() {
                providers::RESPONSES.to_string()
            } else {
                name
            }
        };
        let pending_model = pending
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string);
        obj(json!({
            "id": self.dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            "title": info.get("title").cloned().filter(|v| truthy(Some(v))).unwrap_or(json!("")),
            "cwd": self.cwd.to_string_lossy(),
            "busy": busy,
            "project": session::project_path(&info).unwrap_or(Value::Null),
            "stopping": stopping,
            "retry": retry.map(Value::Object).unwrap_or(Value::Null),
            "transport_notice": transport_notice.map(Value::Object).unwrap_or(Value::Null),
            "elsewhere": elsewhere && !busy,
            "pinned": truthy(info.get("pinned")),
            "archived": truthy(info.get("archived")),
            "image_max_bytes": attachments::budget(&cfg),
            "model": cfg.get("model").cloned().unwrap_or(Value::Null),
            "reasoning_effort": cfg.get("reasoning_effort").cloned().unwrap_or(Value::Null),
            "efforts": session::model_efforts(&cfg, pending_model.as_deref()
                .or_else(|| cfg.get("model").and_then(Value::as_str))),
            "compaction": cfg.get("compaction").cloned().unwrap_or(Value::Null),
            "judge": cfg.get("judge").cloned().unwrap_or(Value::Null),
            "memory": cfg.get("memory").cloned().unwrap_or(Value::Null),
            "progress_updates": cfg.get("progress_updates") == Some(&Value::Bool(true)),
            "next_question": cfg.get("next_question") == Some(&Value::Bool(true)),
            "suggestion_turn": suggestion_turn,
            "provider": provider,
            "models_scope": ui::models_scope(&cfg),
            // Which saved connection it runs on: the picker keeps recent and favorite
            // models per connection.
            "connection": cfg.get("connection_id").cloned()
                .filter(|v| truthy(Some(v))).unwrap_or(json!("current")),
            "account": self.account(&cfg, &meta),
            "service": ui::service_text(&cfg, &py_str(meta.get("auth"))),
            "context_tokens": meta.get("last_context_tokens").cloned()
                .filter(|v| truthy(Some(v))).unwrap_or(json!(0)),
            "context_window": cfg.get("context_window").cloned().unwrap_or(Value::Null),
            "context_share": ui::context_share(&cfg, &meta),
            "cost": ui::cost_text_meta(&meta, false),
            "model_calls": meta.get("model_calls").cloned().unwrap_or(json!(0)),
            "since": if busy { json!(asked_at) }
                else if elsewhere { elsewhere_since.map(|at| json!(at)).unwrap_or(Value::Null) }
                else { Value::Null },
            "steer": self.steerable(&cfg),
            "commands": meta.get("bash_calls").cloned().unwrap_or(json!(0)),
            "items": self.items_len(),
            "undo_off": self.snaps.disabled(),
            "queued": queued,
            "queued_messages": waiting,
            "pending": pending,
        }))
    }

    fn steerable(&self, cfg: &Map<String, Value>) -> bool {
        // providers.Responses.steerable(agent), from the config when the worker holds
        // the agent.
        if let Ok(agent) = self.agent.try_lock() {
            return providers::Responses::steerable(&agent);
        }
        let setting = cfg.get("mid_turn_steering");
        if setting == Some(&Value::Bool(false)) || setting.and_then(Value::as_str) == Some("off") {
            return false;
        }
        if setting == Some(&Value::Bool(true)) || setting.and_then(Value::as_str) == Some("on") {
            return true;
        }
        let base = py_str(cfg.get("api_base"));
        let host = base
            .split("://")
            .nth(1)
            .unwrap_or_default()
            .split(['/', ':'])
            .next()
            .unwrap_or_default();
        let model = py_str(cfg.get("model"));
        let slug = model.rsplit('/').next().unwrap_or_default().to_lowercase();
        host == "api.openai.com" && slug.starts_with("gpt-6")
    }

    /// How this session signs its requests, in the page's words: the terminal's commands
    /// are not where a person in the browser signs in, and a service of its own address
    /// that needs no key is not "not signed in".
    fn account(&self, cfg: &Map<String, Value>, meta: &Map<String, Value>) -> String {
        let text = ui::plan_text(cfg, meta);
        let problem = session::credentials_problem(cfg).ok().flatten();
        if problem.is_none()
            && (text.starts_with("Not signed in")
                || text.ends_with("no API key")
                || text.ends_with(ui::NAME_A_KEY))
        {
            let base = py_str(cfg.get("api_base"));
            return format!(
                "Using {}",
                if base.is_empty() {
                    "the configured service".to_string()
                } else {
                    base
                }
            );
        }
        text.replace("/login, or set", "sign in under Settings, or set")
            .replace(
                "no key: freehand login anthropic",
                "no key: add one under Settings",
            )
    }

    fn idle(&self) -> Result<(), ControlError> {
        if self.state().busy {
            return Err(ControlError::new("This waits until the model is done."));
        }
        Ok(())
    }

    fn wait_snapshot(&self) {
        if let Some(snap) = self.state().last_snap.clone() {
            snap.wait();
        }
    }

    fn snapshot_pending(&self) -> bool {
        self.state()
            .last_snap
            .as_ref()
            .is_some_and(|snap| !snap.is_set())
    }

    fn notes_push(&self, note: String) {
        if let Ok(mut agent) = self.agent.try_lock() {
            agent.notes.push(note);
        }
    }

    /// The model or effort chosen while the turn ran, set now that it is over (what could
    /// not be, said).
    fn apply_pending(&self) -> Option<String> {
        let pending = std::mem::take(&mut self.state().pending);
        let mut entries: Vec<(String, Value)> = pending.into_iter().collect();
        entries.sort_by_key(|(key, _)| key != "model"); // the effort is the model's
        for (key, mut value) in entries {
            if key == "reasoning_effort" {
                value =
                    session::fit_effort(&value, &session::model_efforts(&self.agent_cfg(), None));
            }
            if let Err(exc) = self.configure(&key, value) {
                return Some(exc.message);
            }
        }
        None
    }

    /// The model or the reasoning effort of this session (and, like /model, of new ones).
    /// Chosen while the model works, it is set when the turn is over: a turn does not
    /// change model halfway.
    fn configure(&self, key: &str, value: Value) -> Result<(), ControlError> {
        let mut value = value;
        if key == "reasoning_effort" {
            let model = self
                .state()
                .pending
                .get("model")
                .cloned()
                .filter(|v| truthy(Some(v)))
                .unwrap_or_else(|| {
                    self.agent_cfg()
                        .get("model")
                        .cloned()
                        .unwrap_or(Value::Null)
                });
            let offered = session::model_efforts(&self.agent_cfg(), model.as_str());
            if !offered.iter().any(|effort| json!(effort) == value) {
                return Err(ControlError::new(if offered.is_empty() {
                    format!(
                        "The reasoning effort of {} cannot be set.",
                        py_str(Some(&model))
                    )
                } else {
                    format!(
                        "{} takes the effort {}.",
                        py_str(Some(&model)),
                        ui::efforts_text(&offered)
                    )
                }));
            }
        }
        if matches!(key, "progress_updates" | "next_question") {
            if !value.is_boolean() {
                return Err(ControlError::new(format!("{key} must be true or false.")));
            }
        } else if key == "compaction" {
            value = Value::Object(compaction::validate(Some(&value)).map_err(ControlError::new)?);
        } else if key == "judge" {
            value = Value::Object(judge::validate(Some(&value)).map_err(ControlError::new)?);
        } else if key == "memory" {
            value = Value::Object(memory::validate(Some(&value)).map_err(ControlError::new)?);
        } else if !matches!(key, "model" | "reasoning_effort")
            || !value.as_str().is_some_and(|s| !s.is_empty())
        {
            return Err(ControlError::new(format!("{key} cannot be set here.")));
        }
        {
            let mut state = self.state();
            if state.busy {
                state.pending.insert(key.to_string(), value);
                return Ok(());
            }
        }
        self.suggestions.cancel(None);
        let mut changes = Map::new();
        changes.insert(key.to_string(), value.clone());
        if key == "model" {
            let model = value.as_str().unwrap_or_default().to_string();
            let cfg = self.agent_cfg();
            if let Some(gw) = cfg.get("gateway").and_then(Value::as_object) {
                let route = session::gateway_route(&model, gw);
                let route_provider = py_str(route.get("provider"));
                let current = self
                    .agent
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .provider
                    .name()
                    .to_string();
                if route_provider != current {
                    // E.g. GPT -> Claude through one gateway: another transcript format.
                    let mut agent = self.agent.lock().unwrap_or_else(|e| e.into_inner());
                    agent
                        .switch_api(&model, &route_provider, route.clone())
                        .map_err(ControlError::new)?;
                }
                changes.extend(route);
            }
            changes.extend(session::model_changes(&cfg, &model));
        }
        let mut cfg: Map<String, Value> = crate::osutil::read_text(&self.dir.join("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        cfg.extend(changes.clone());
        let _ = session::_atomic_write_json(&self.dir.join("config.json"), &Value::Object(cfg));
        {
            let mut agent = self.agent.lock().unwrap_or_else(|e| e.into_inner());
            agent.cfg.extend(changes);
            if key == "progress_updates" {
                agent.load_prompt();
            }
        }
        self.mine(); // a switch of API is journaled
        if matches!(key, "model" | "reasoning_effort") {
            let _ = session::save_session_setting(&self.agent_cfg(), key, value);
        } else {
            let _ = session::save_setting(key, value);
        }
        Ok(())
    }
}

impl Controller {
    pub fn dir_name(&self) -> String {
        self.inner
            .dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    pub fn cwd(&self) -> &Path {
        &self.inner.cwd
    }

    pub fn elsewhere(&self) -> bool {
        self.inner.state().elsewhere
    }

    /// How many messages the person sent as turns, without rebuilding the timeline.
    pub fn asked_count(&self) -> i64 {
        self.inner.asked_count()
    }

    /// One page of this session's history (see HistoryIndex::page).
    pub fn history_page(&self, before: &str, sent_only: bool) -> Option<Map<String, Value>> {
        self.inner
            .history_index
            .page(&self.inner.dir, before, sent_only)
    }

    pub fn asked_at(&self) -> f64 {
        self.inner.state().asked_at
    }

    pub fn elsewhere_since(&self) -> Option<f64> {
        self.inner.state().elsewhere_since
    }

    pub fn doing(&self) -> Option<Map<String, Value>> {
        self.inner.state().doing.clone()
    }

    pub fn agent_meta(&self) -> Map<String, Value> {
        self.inner.agent_meta()
    }

    pub fn listeners_count(&self) -> usize {
        self.inner
            .listeners
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub fn seq(&self) -> i64 {
        self.inner.state().seq
    }

    pub fn emit(&self, event: Map<String, Value>) {
        self.inner.emit(event);
    }

    /// Events emitted after *last_seq* when still in the ring buffer, or None if the gap
    /// is too old.
    /// The history a page opens with, plus the reply being streamed (`said`)
    /// and the event cursor (`seq`) it pairs with (upstream 4eab151). A reply
    /// can move from the live buffer to the journal while the page is being
    /// read; retry that handoff, not every text delta, and never hold the
    /// stream lock during disk I/O. None after three moving reads.
    pub fn opening_history(&self, recent: bool) -> Option<Map<String, Value>> {
        for _ in 0..3 {
            let size = self.inner.journal_size();
            let mut page = if recent {
                self.history_page("", false)?
            } else {
                obj(json!({"history": history(&self.inner.dir)}))
            };
            if let Some((said, seq)) = self.inner.opening_said(size) {
                page.insert("said".into(), json!(said));
                page.insert("seq".into(), json!(seq));
                return Some(page);
            }
        }
        None
    }

    /// `opening_history` for the streamed full-history reply: *write* renders
    /// the history (into the caller's buffer, which it truncates first on a
    /// retry) and the (said, seq) to append comes back.
    pub fn opening_streamed(&self, write: &mut dyn FnMut(&Path)) -> Option<(String, i64)> {
        for _ in 0..3 {
            let size = self.inner.journal_size();
            write(&self.inner.dir);
            if let Some(pair) = self.inner.opening_said(size) {
                return Some(pair);
            }
        }
        None
    }

    fn replay_locked(state: &State, last_seq: i64) -> Option<Vec<Map<String, Value>>> {
        if last_seq < 0 || last_seq > state.seq {
            return None;
        }
        if last_seq == state.seq {
            return Some(Vec::new());
        }
        if state
            .buffer
            .front()
            .is_none_or(|first| py_int(first.get("seq")) > last_seq + 1)
        {
            return None;
        }
        Some(
            state
                .buffer
                .iter()
                .filter(|event| py_int(event.get("seq")) > last_seq)
                .cloned()
                .collect(),
        )
    }

    pub fn replay_after(&self, last_seq: i64) -> Option<Vec<Map<String, Value>>> {
        Self::replay_locked(&self.inner.state(), last_seq)
    }

    /// Subscribe and replay atomically (upstream 4eab151): the missed events
    /// after *after*, the listener id, and the seq at subscription, with no
    /// event able to slip between the replay and the subscription.
    pub fn subscribe(
        &self,
        after: Option<i64>,
        listener: Listener,
    ) -> (u64, Option<Vec<Map<String, Value>>>, i64) {
        let state = self.inner.state();
        let missed = after.and_then(|after| Self::replay_locked(&state, after));
        let seq = state.seq;
        let mut next = self
            .inner
            .next_listener
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *next += 1;
        let id = *next;
        self.inner
            .listeners
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((id, Arc::new(listener)));
        (id, missed, seq)
    }

    pub fn state(&self) -> Map<String, Value> {
        self.inner.state_map()
    }

    pub fn idle(&self) -> Result<(), ControlError> {
        self.inner.idle()
    }

    pub fn suggest(&self, turn: &str, cancel: bool) -> Map<String, Value> {
        let inner = &self.inner;
        let (suggestion_turn, closed, busy, elsewhere) = {
            let state = inner.state();
            (
                state.suggestion_turn.clone(),
                state.closed,
                state.busy,
                state.elsewhere,
            )
        };
        if turn.is_empty() || suggestion_turn.as_deref() != Some(turn) {
            return obj(json!({"turn": turn, "status": "stale", "text": ""}));
        }
        if cancel {
            inner.suggestions.cancel(Some(turn));
            return obj(json!({"turn": turn, "status": "cancelled", "text": ""}));
        }
        if closed
            || busy
            || elsewhere
            || inner.agent_cfg().get("next_question") != Some(&Value::Bool(true))
        {
            return obj(json!({"turn": turn, "status": "disabled", "text": ""}));
        }
        let entries: Vec<Value> = history(&inner.dir).into_iter().map(Value::Object).collect();
        inner
            .suggestions
            .request(turn, &inner.agent_cfg(), &entries)
            .unwrap_or_else(|_| obj(json!({"turn": turn, "status": "failed", "text": ""})))
    }

    pub fn unqueue(&self, text: &str, queue_id: &str) -> Result<(), ControlError> {
        let inner = &self.inner;
        let mut text = text.to_string();
        let entry = {
            let state = inner.state();
            if queue_id.is_empty() {
                None
            } else {
                state
                    .waiting
                    .iter()
                    .find(|e| e.get("id").and_then(Value::as_str) == Some(queue_id))
                    .cloned()
            }
        };
        if !queue_id.is_empty() && entry.is_none() {
            return Err(ControlError::new("The model has read it already."));
        }
        if let Some(entry) = &entry {
            text = py_str(entry.get("text"));
        }
        if entry.is_none()
            || entry
                .as_ref()
                .is_some_and(|e| e.get("mode").and_then(Value::as_str) == Some("queue"))
        {
            let removed = {
                let mut state = inner.state();
                let deferred: Vec<Map<String, Value>> = state
                    .waiting
                    .iter()
                    .filter(|e| e.get("mode").and_then(Value::as_str) == Some("queue"))
                    .cloned()
                    .collect();
                let index = (0..state.deferred.len()).rev().find(|&i| {
                    if queue_id.is_empty() {
                        state.deferred[i].0 == text
                    } else {
                        deferred
                            .get(i)
                            .and_then(|e| e.get("id"))
                            .and_then(Value::as_str)
                            == Some(queue_id)
                    }
                });
                index.map(|index| {
                    state.deferred.remove(index);
                    let removed = deferred.get(index).cloned();
                    if let Some(removed) = &removed {
                        state.waiting.retain(|e| e != removed);
                    }
                    if let Some(at) = state.queued.iter().position(|q| q == &text) {
                        state.queued.remove(at);
                    }
                    removed
                })
            };
            if let Some(removed) = removed {
                let mut event = obj(json!({
                    "type": "unqueued", "text": text,
                    "queue_id": removed.as_ref()
                        .and_then(|e| e.get("id").cloned()).unwrap_or(Value::Null),
                }));
                event.insert("state".into(), Value::Object(inner.state_map()));
                inner.emit(event);
                return Ok(());
            }
        }
        if let Some(entry) = &entry {
            let matches: Vec<Map<String, Value>> = inner
                .state()
                .waiting
                .iter()
                .filter(|e| {
                    e.get("mode").and_then(Value::as_str) == Some("steer")
                        && e.get("text").and_then(Value::as_str) == Some(text.as_str())
                })
                .cloned()
                .collect();
            if matches.last() != Some(entry) {
                return Err(ControlError::new(
                    "Take back the newest matching message first.",
                ));
            }
        }
        if !inner.state().queued.contains(&text) || !inner.shared.unqueue(&text) {
            return Err(ControlError::new("The model has read it already."));
        }
        // Delivery and withdrawal must not consume an identical message queued in the
        // other mode: forget_waiting also drops it from `queued`.
        let removed = {
            let mut state = inner.state();
            let index = (0..state.waiting.len()).rev().find(|&i| {
                state.waiting[i].get("text").and_then(Value::as_str) == Some(text.as_str())
                    && state.waiting[i].get("mode").and_then(Value::as_str) == Some("steer")
            });
            let removed = index.map(|i| state.waiting.remove(i));
            if removed.is_some() {
                if let Some(at) = state.queued.iter().position(|q| q == &text) {
                    state.queued.remove(at);
                }
            }
            removed
        };
        let mut event = obj(json!({
            "type": "unqueued", "text": text,
            "queue_id": removed.as_ref()
                .and_then(|e| e.get("id").cloned()).unwrap_or(Value::Null),
        }));
        event.insert("state".into(), Value::Object(inner.state_map()));
        inner.emit(event);
        Ok(())
    }

    /// `!command`: run in the person's shell, in the working directory; the model gets the
    /// output with the next message unless *share* is off. The words the model reads are
    /// the terminal interface's.
    pub fn shell(&self, command: &str, share: bool) -> Result<Map<String, Value>, ControlError> {
        let inner = &self.inner;
        let command = command.trim().to_string();
        if command.is_empty() {
            return Err(ControlError::new("There is no command."));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let state = inner.state();
            if state.shell_proc.is_some() {
                return Err(ControlError::new(
                    "A shell command is already running. Stop it before starting another.",
                ));
            }
            drop(state);
            inner.invalidate_suggestion(true);
            let mut state = inner.state();
            state.shell_proc = Some(Vec::new());
            state.shell_cancel = Some(Arc::clone(&cancel));
        }
        let started = {
            let weak = inner.weak();
            let cancel = Arc::clone(&cancel);
            move |proc: inputs::ShellProcess| {
                if let Some(inner) = weak.upgrade() {
                    if let Some(box_) = inner.state().shell_proc.as_mut() {
                        box_.push(proc.clone());
                    }
                }
                if cancel.load(Ordering::SeqCst) {
                    inputs::stop_shell(&proc);
                }
            }
        };
        inner.emit(obj(json!({"type": "shell_start", "command": command})));
        let max_chars = {
            let value = py_int(inner.agent_cfg().get("tool_output_max_chars"));
            if value == 0 {
                40000
            } else {
                value.max(0) as usize
            }
        };
        let result = inputs::run_shell(&command, &inner.cwd, max_chars, Some(&started), None);
        let stopped = {
            let mut state = inner.state();
            let box_ = state.shell_proc.take().unwrap_or_default();
            state.shell_cancel = None;
            box_.iter().any(inputs::stopped)
        };
        let (rc, mut output) = result.map_err(|e| ControlError::new(e.to_string()))?;
        if stopped && (rc < 0 || crate::osutil::WINDOWS) {
            output.push_str("\n[stopped]");
        }
        let mut share = share;
        if share {
            let shared = format!(
                "I ran this command myself:\n$ {command}\n{}\n[exit {rc}]",
                output.trim_end()
            );
            if inner.state().busy {
                inner.shared.queue_message(&shared, Vec::new());
            } else {
                let mut agent = inner.agent.lock().unwrap_or_else(|e| e.into_inner());
                match agent.add_user_context(&shared) {
                    Ok(()) => {
                        drop(agent);
                        inner.mine();
                    }
                    Err(AgentError::SessionBusy(_)) => {
                        // Another window runs a turn of this session: its transcript is
                        // not this one's to write now.
                        share = false;
                        inner.state().elsewhere = true;
                    }
                    Err(exc) => return Err(ControlError::new(exc.to_string())),
                }
            }
        }
        let event = obj(json!({
            "type": "shell", "command": command, "rc": rc,
            "output": clip(output.trim_end_matches('\n'), OUTPUT_MAX), "shared": share,
        }));
        inner.emit(event.clone());
        Ok(event)
    }

    /// A diff of the working directory: between two checkpoints of a turn, or (with
    /// neither) since the person's last message, which is what undo() would put back.
    pub fn changes(
        &self,
        commit: Option<&str>,
        to: Option<&str>,
    ) -> Result<Map<String, Value>, ControlError> {
        let inner = &self.inner;
        inner.wait_snapshot();
        if let Some(disabled) = inner.snaps.disabled() {
            return Ok(obj(json!({
                "off": disabled, "files": [], "patch": "", "label": "",
            })));
        }
        let mut label = String::new();
        let commit = match commit {
            Some(commit) => commit.to_string(),
            None => {
                let entries = inner.snaps.entries();
                let Some(last) = entries.last() else {
                    return Ok(obj(json!({"files": [], "patch": "", "label": ""})));
                };
                label = py_str(last.get("label"));
                py_str(last.get("commit"))
            }
        };
        match inner.snaps.diff(&commit, to, 400_000, "", None) {
            Ok(mut found) => {
                found.insert("label".into(), json!(label));
                Ok(found)
            }
            Err(exc) => Err(ControlError {
                message: "The saved checkpoint for these changes could not be read, so they \
                          cannot be shown here. The Git panel still shows the folder's \
                          uncommitted changes."
                    .to_string(),
                detail: exc.to_string(),
            }),
        }
    }

    /// Put the files back as they were before the person's last message; the model is told
    /// with the next one.
    pub fn undo(&self) -> Result<Map<String, Value>, ControlError> {
        let inner = &self.inner;
        inner.idle()?;
        inner.invalidate_suggestion(true);
        inner.wait_snapshot();
        if let Some(disabled) = inner.snaps.disabled() {
            return Err(ControlError::new(disabled));
        }
        let entries = inner.snaps.entries();
        if entries.is_empty() {
            return Err(ControlError::new("Nothing to undo in this session."));
        }
        let (last, done) = match inner.snaps.undo(true, false) {
            Ok(Some(done)) => done,
            Ok(None) => (entries[entries.len() - 1].clone(), Vec::new()),
            Err(exc) => {
                return Err(ControlError::new(format!(
                    "The files could not be restored: {exc}"
                )))
            }
        };
        if !done.is_empty() {
            inner.notes_push(format!(
                "[harness] the user undid the file changes made since their message “{}”; \
                 these files are back to their earlier state: {}.",
                py_str(last.get("label")),
                listing(&done)
            ));
        }
        Ok(obj(json!({
            "label": last.get("label").cloned().unwrap_or(Value::Null),
            "files": done.iter().map(|(status, path)| json!({"status": status, "path": path}))
                .collect::<Vec<_>>(),
        })))
    }

    /// Put some of the files back as they were before the person's last message (a part of
    /// undo()); the model is told with the next message, in the words undo uses.
    pub fn revert_files(&self, paths: &[String]) -> Result<Map<String, Value>, ControlError> {
        let inner = &self.inner;
        inner.idle()?;
        inner.invalidate_suggestion(true);
        inner.wait_snapshot();
        if let Some(disabled) = inner.snaps.disabled() {
            return Err(ControlError::new(disabled));
        }
        let entries = inner.snaps.entries();
        if entries.is_empty() {
            return Err(ControlError::new(
                "There is no checkpoint to put these files back to.",
            ));
        }
        let last = entries[entries.len() - 1].clone();
        let done = inner
            .snaps
            .restore_paths(&py_str(last.get("commit")), paths)
            .map_err(|exc| ControlError::new(format!("The files could not be restored: {exc}")))?;
        if !done.is_empty() {
            inner.notes_push(format!(
                "[harness] the user undid the file changes made since their message “{}”; \
                 these files are back to their earlier state: {}.",
                py_str(last.get("label")),
                listing(&done)
            ));
        }
        Ok(obj(json!({
            "label": last.get("label").cloned().unwrap_or(Value::Null),
            "files": done.iter().map(|(status, path)| json!({"status": status, "path": path}))
                .collect::<Vec<_>>(),
        })))
    }

    fn cut_point(
        &self,
        record: Option<&Map<String, Value>>,
        text: &str,
        nth: usize,
    ) -> Option<usize> {
        // Where the transcript goes back to: before the message's item. None when a
        // context edit took it out.
        let items = {
            let mut agent = self.inner.agent.lock().unwrap_or_else(|e| e.into_inner());
            agent.ensure_items();
            agent.items.clone()
        };
        let snippet: String = text.trim().chars().take(200).collect();
        let found: Vec<usize> = items
            .iter()
            .enumerate()
            .filter(|(_, item)| !snippet.is_empty() && ui::user_item_text(item).contains(&snippet))
            .map(|(i, _)| i)
            .collect();
        if let Some(record) = record {
            let at = py_int(record.get("items")).max(0) as usize;
            if found.iter().any(|i| at <= *i && *i <= at + 2) {
                return Some(at);
            }
        }
        if found.is_empty() {
            None
        } else {
            Some(found[nth.min(found.len() - 1)])
        }
    }

    pub fn rewind_preview(&self, n: i64) -> Result<Map<String, Value>, ControlError> {
        let inner = &self.inner;
        inner.idle()?;
        let count = inner.asked_count();
        let records = inner.messages();
        if n < 0 || n >= count {
            return Err(ControlError::new("There is no such message to go back to."));
        }
        let at = n - (count - records.len() as i64);
        let record = if at >= 0 && (at as usize) < records.len() {
            records[at as usize].as_object().cloned()
        } else {
            None
        };
        if inner.snapshot_pending() {
            return Ok(obj(json!({
                "files": [],
                "off": "The file checkpoint is still being saved. Only the conversation will be undone.",
            })));
        }
        let commit = record
            .as_ref()
            .and_then(|r| r.get("commit"))
            .and_then(Value::as_str)
            .filter(|c| !c.is_empty() && inner.snaps.has_checkpoint(c));
        if inner.snaps.disabled().is_some() || commit.is_none() {
            return Ok(obj(json!({
                "files": [],
                "off": inner.snaps.disabled()
                    .unwrap_or_else(|| "No saved file checkpoint for this message.".to_string()),
            })));
        }
        match inner
            .snaps
            .preview_restore_to(commit.expect("checked above"))
        {
            Ok(files) => Ok(obj(json!({"files": files}))),
            Err(exc) => Ok(obj(json!({"files": [], "off": exc.to_string()}))),
        }
    }

    /// Back to before the person's message number *n*: the "conversation", the "code", or
    /// "both". Returns the message's text, for the input, and the files whose changes by
    /// someone else *force* overwrote (put_back() restores them).
    pub fn rewind(
        &self,
        n: i64,
        what: &str,
        force: bool,
    ) -> Result<Map<String, Value>, ControlError> {
        let inner = &self.inner;
        inner.idle()?;
        inner.invalidate_suggestion(true);
        inner.wait_snapshot();
        let shown = inner.asked();
        if n < 0 || n as usize >= shown.len() || !matches!(what, "conversation" | "code" | "both") {
            return Err(ControlError::new("There is no such message to go back to."));
        }
        let n = n as usize;
        let records = inner.messages();
        let offset = shown.len() as i64 - records.len() as i64; // records line up with the newest
        let record = {
            let at = n as i64 - offset;
            if at >= 0 && (at as usize) < records.len() {
                records[at as usize].as_object().cloned()
            } else {
                None
            }
        };
        let firsts: Vec<String> = shown
            .iter()
            .map(|e| {
                py_str(e.get("text"))
                    .trim()
                    .lines()
                    .next()
                    .unwrap_or_default()
                    .to_string()
            })
            .collect();
        let text = py_str(shown[n].get("text"));
        let nth = firsts[..n].iter().filter(|f| *f == &firsts[n]).count();
        let cut = self.cut_point(record.as_ref(), &text, nth);
        let mut changes: Vec<(String, String)> = Vec::new();
        if let Some(commit) = record
            .as_ref()
            .and_then(|r| r.get("commit"))
            .and_then(Value::as_str)
            .filter(|c| !c.is_empty())
        {
            if inner.snaps.disabled().is_none() && inner.snaps.has_checkpoint(commit) {
                changes = inner.snaps.changes_since(commit).unwrap_or_default();
            }
        }
        let (code, talk) = (
            matches!(what, "code" | "both"),
            matches!(what, "conversation" | "both"),
        );
        if talk && cut.is_none() {
            return Err(ControlError::new(
                "A context edit took this message out of the transcript; only the files can go back.",
            ));
        }
        if code && !talk && changes.is_empty() {
            return Err(ControlError::new(
                "The files have not changed since this message.",
            ));
        }
        let mut overwritten: Vec<String> = Vec::new();
        if code && record.is_some() && !changes.is_empty() {
            let commit = py_str(record.as_ref().and_then(|r| r.get("commit")));
            changes = inner
                .snaps
                .restore_to(&commit, true, force)
                .map_err(|exc| {
                    ControlError::new(format!("The files could not be restored: {exc}"))
                })?;
            overwritten = inner
                .snaps
                .overwritten()
                .map(|(_, paths)| paths)
                .unwrap_or_default();
        }
        if talk {
            if let Some(cut) = cut {
                {
                    let mut agent = inner.agent.lock().unwrap_or_else(|e| e.into_inner());
                    agent.items.truncate(cut);
                    agent.save_transcript(true);
                    let mut fields = Map::new();
                    fields.insert("users".into(), json!(n));
                    agent.journal("rewind", fields);
                    agent.save_meta();
                }
                inner.mine();
                let keep = (n as i64 - offset).max(0) as usize;
                inner.save_messages(&records[..keep.min(records.len())]);
                let mut state = inner.state();
                state.fresh = state.fresh || cut == 0;
                drop(state);
                if !code && !changes.is_empty() {
                    inner.notes_push(format!(
                        "[harness] the user rewound the conversation to before one of their \
                         messages; the files kept the changes made after it: {}.",
                        listing(&changes)
                    ));
                }
            }
        } else if code && !changes.is_empty() {
            inner.notes_push(format!(
                "[harness] the user put the files back as they were before their message \
                 “{}”: {}.",
                firsts[n].chars().take(80).collect::<String>(),
                listing(&changes)
            ));
        }
        Ok(obj(json!({
            "text": if talk { text } else { String::new() },
            "files": if code { changes.len() } else { 0 },
            "conversation": talk,
            "overwritten": overwritten,
        })))
    }

    /// Put back the person's own changes that a forced rewind overwrote; the model is told
    /// with the next message.
    pub fn put_back(&self) -> Result<Map<String, Value>, ControlError> {
        let inner = &self.inner;
        inner.idle()?;
        inner.invalidate_suggestion(true);
        inner.wait_snapshot();
        let Some((before, paths)) = inner.snaps.overwritten() else {
            return Err(ControlError::new(
                "There are no overwritten changes to put back.",
            ));
        };
        let done = inner
            .snaps
            .restore_paths(&before, &paths)
            .map_err(|exc| ControlError::new(format!("The files could not be restored: {exc}")))?;
        inner.snaps.clear_overwritten();
        if !done.is_empty() {
            inner.notes_push(format!(
                "[harness] the user put back their own changes to these files: {}.",
                listing(&done)
            ));
        }
        Ok(obj(json!({
            "files": done.iter().map(|(status, path)| json!({"status": status, "path": path}))
                .collect::<Vec<_>>(),
        })))
    }

    /// A new session holding this one up to the end of the turn the person's message
    /// number *n* started: the transcript, the journal it is shown from, the images and
    /// the file snapshots. This session is left as it is, and so are the files in the
    /// folder: both sessions work on them.
    pub fn branch(&self, n: i64) -> Result<PathBuf, ControlError> {
        let inner = &self.inner;
        if inner.state().busy {
            return Err(ControlError::new("This waits until the model is done."));
        }
        inner.wait_snapshot();
        let shown = inner.asked();
        if n < 0 || n as usize >= shown.len() {
            return Err(ControlError::new("There is no such reply to branch from."));
        }
        let n = n as usize;
        let records = inner.messages();
        let offset = shown.len() as i64 - records.len() as i64;
        let mut items = {
            let mut agent = inner.agent.lock().unwrap_or_else(|e| e.into_inner());
            agent.ensure_items();
            agent.items.clone()
        };
        let keep = (n as i64 + 1 - offset).max(0) as usize;
        let kept: Vec<Value> = records[..keep.min(records.len())].to_vec();
        if n + 1 < shown.len() {
            // A reply before the last: cut before the next message.
            let nxt = n + 1;
            let record = {
                let at = nxt as i64 - offset;
                if at >= 0 && (at as usize) < records.len() {
                    records[at as usize].as_object().cloned()
                } else {
                    None
                }
            };
            let firsts: Vec<String> = shown
                .iter()
                .map(|e| {
                    py_str(e.get("text"))
                        .trim()
                        .lines()
                        .next()
                        .unwrap_or_default()
                        .to_string()
                })
                .collect();
            let nth = firsts[..nxt].iter().filter(|f| *f == &firsts[nxt]).count();
            let cut = self
                .cut_point(record.as_ref(), &py_str(shown[nxt].get("text")), nth)
                .ok_or_else(|| {
                    ControlError::new(
                        "A context edit took the next message out of the transcript, so the \
                         conversation cannot be cut after this reply.",
                    )
                })?;
            items.truncate(cut);
        }
        let project =
            session::project_path(&session::info(&inner.dir)).is_some_and(|v| !v.is_null());
        let d = session::create(Some(&inner.cwd), true, None, project, None, false)
            .map_err(ControlError::new)?;
        for name in ["config.json", "prompt.md", "snapshots.json"] {
            if inner.dir.join(name).exists() {
                let _ = std::fs::copy(inner.dir.join(name), d.join(name));
            }
        }
        for name in ["images", crate::imagefiles::DIRECTORY, "snapshots.git"] {
            if inner.dir.join(name).is_dir() {
                copy_tree(&inner.dir.join(name), &d.join(name));
            }
        }
        let _ = std::fs::create_dir_all(d.join("log"));
        let journal = inner.dir.join("log").join("journal.jsonl");
        if journal.exists() {
            let _ = std::fs::copy(&journal, d.join("log").join("journal.jsonl"));
        }
        if n + 1 < shown.len() {
            // What came after, taken back as a rewind takes it back.
            use std::io::Write as _;
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(d.join("log").join("journal.jsonl"))
            {
                let turn = inner.agent_meta().get("turn").cloned().unwrap_or(json!(0));
                let _ = writeln!(
                    file,
                    "{}",
                    json!({
                        "ts": (now_s() * 1000.0).round() / 1000.0,
                        "turn": turn, "kind": "rewind", "users": n + 1,
                    })
                );
            }
        }
        let _ = session::_atomic_write_json(&d.join("messages.json"), &Value::Array(kept));
        let _ = std::fs::create_dir_all(d.join(".state"));
        let mut meta = inner.agent_meta();
        meta.insert("status".into(), json!("idle"));
        meta.insert("finish_summary".into(), Value::Null);
        let _ =
            session::_atomic_write_json(&d.join(".state").join("meta.json"), &Value::Object(meta));
        // Writes the transcript with its hash and last good copy.
        let mut copy = Agent::new(d.clone());
        copy.log_to_stderr = false;
        let _ = copy.start();
        copy.items = items;
        copy.save_transcript(true);
        copy.save_meta();
        let title = session::info(&inner.dir)
            .get("title")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .unwrap_or("Untitled")
            .to_string();
        let _ = session::set_title(
            &d,
            &if title.ends_with("(branch)") {
                title
            } else {
                format!("{title} (branch)")
            },
        );
        Ok(d)
    }

    /// The transcript the model edits, item by item, for looking at: nothing here changes
    /// it.
    pub fn context(&self) -> Map<String, Value> {
        let inner = &self.inner;
        let items = {
            let mut agent = inner.agent.lock().unwrap_or_else(|e| e.into_inner());
            agent.ensure_items();
            agent.items.clone()
        };
        let mut rows: Vec<Map<String, Value>> = items.iter().map(item_summary).collect();
        let total: i64 = rows
            .iter()
            .map(|r| py_int(r.get("chars")))
            .sum::<i64>()
            .max(1);
        let tokens = py_int(inner.agent_meta().get("last_context_tokens"));
        for row in &mut rows {
            // The API counts tokens for the whole; an item gets its share.
            let chars = py_int(row.get("chars"));
            let share = if tokens != 0 {
                (tokens as f64 * chars as f64 / total as f64).round() as i64
            } else {
                (chars as f64 / 4.0).round() as i64
            };
            row.insert("tokens".into(), json!(share));
        }
        obj(json!({
            "items": rows,
            "tokens": tokens,
            "window": inner.agent_cfg().get("context_window").cloned().unwrap_or(Value::Null),
            "path": inner.dir.join("transcript.json").to_string_lossy(),
        }))
    }

    pub fn configure(&self, key: &str, value: Value) -> Result<(), ControlError> {
        self.inner.configure(key, value)
    }
}

fn listing(changes: &[(String, String)]) -> String {
    let mut text = changes
        .iter()
        .take(20)
        .map(|(_, path)| path.clone())
        .collect::<Vec<_>>()
        .join(", ");
    if changes.len() > 20 {
        text.push_str(&format!(" and {} more", changes.len() - 20));
    }
    text
}

fn copy_tree(source: &Path, target: &Path) {
    let _ = std::fs::create_dir_all(target);
    if let Ok(entries) = std::fs::read_dir(source) {
        for entry in entries.flatten() {
            let from = entry.path();
            let to = target.join(entry.file_name());
            if from.is_dir() && !crate::osutil::is_link(&from) {
                copy_tree(&from, &to);
            } else {
                let _ = std::fs::copy(&from, &to);
            }
        }
    }
}

fn expand_user(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    path.to_path_buf()
}

fn resolve(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Follow another process's turn: when the journal grows while nothing runs here, the
/// page gets the session again as it now is ("external"), with whether that turn still
/// runs; once it ends, this agent takes up its transcript, so the next message here goes
/// on from it.
fn watch(weak: Weak<Inner>) {
    loop {
        std::thread::sleep(Duration::from_secs_f64(WATCH_EVERY_S));
        let Some(inner) = weak.upgrade() else { return };
        if inner.state().closed {
            return;
        }
        if inner.state().busy {
            continue;
        }
        let size = inner.journal_size();
        let (journal_size, elsewhere) = {
            let state = inner.state();
            (state.journal_size, state.elsewhere)
        };
        if size == journal_size && !elsewhere {
            continue;
        }
        let was = elsewhere;
        let now = inner.locked_elsewhere();
        if size == journal_size && now == was {
            continue;
        }
        {
            let state = inner.state();
            if state.busy || state.closed {
                continue;
            }
        }
        let shown = history(&inner.dir);
        inner.invalidate_suggestion(false);
        {
            let mut state = inner.state();
            state.journal_size = size;
            state.elsewhere = now;
        }
        if !now {
            if let Ok(mut agent) = inner.agent.try_lock() {
                agent.sync();
                let items_empty = agent.items_len() == 0;
                let mut state = inner.state();
                state.fresh = state.fresh && items_empty;
            }
        }
        let asks: Vec<&Map<String, Value>> = shown
            .iter()
            .filter(|e| {
                e.get("type").and_then(Value::as_str) == Some("user") && !truthy(e.get("queued"))
            })
            .collect();
        inner.state().elsewhere_since = if now {
            Some(
                asks.last()
                    .and_then(|e| e.get("at"))
                    .and_then(Value::as_f64)
                    .unwrap_or_else(now_s),
            )
        } else {
            None
        };
        let mut event = obj(json!({
            "type": "external", "history": shown, "done": was && !now,
        }));
        event.insert("state".into(), Value::Object(inner.state_map()));
        inner.emit(event);
    }
}

fn work(inner: &Arc<Inner>, text: String, images: Images) {
    let mut message = Some(text);
    let mut images = images;
    while let Some(current) = message.take() {
        if !turn(inner, &current, &images) {
            break;
        }
        let leftovers = inner.shared.take_pending(Some(1));
        let (next, parts) = match leftovers.into_iter().next() {
            Some((text, parts)) => (Some(text), parts),
            None => (None, Vec::new()),
        };
        let mut mode = "steer";
        images = parts
            .iter()
            .filter_map(|p| {
                use base64::Engine;
                let url = p.get("image_url")?.as_str()?;
                let encoded = url.split_once(',')?.1;
                base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .ok()
                    .map(|data| ("image".to_string(), data))
            })
            .collect();
        message = next;
        if message.is_none() {
            let deferred = {
                let mut state = inner.state();
                if state.deferred.is_empty() {
                    None
                } else {
                    Some(state.deferred.remove(0))
                }
            };
            if let Some((text, deferred_images)) = deferred {
                message = Some(text);
                images = deferred_images;
                mode = "queue";
            }
        }
        if let Some(text) = &message {
            let entry = inner.forget_waiting(text, mode, false);
            let pics: Vec<Value> = images
                .iter()
                .filter_map(|(_, data)| agent::image_part(data))
                .filter_map(|p| p.get("image_url").cloned())
                .collect();
            inner.emit(obj(json!({
                "type": "user", "text": text, "images": images.len(),
                "queue_id": entry.as_ref()
                    .and_then(|e| e.get("id").cloned()).unwrap_or(Value::Null),
                "pics": pics, "n": inner.asked_count(),
            })));
        }
    }
    if let Some(tail) = inner.state().tail.clone() {
        tail.store(true, Ordering::SeqCst);
    }
    let (deferred, interrupted) = {
        let mut state = inner.state();
        state.journal_size = inner.journal_size();
        state.busy = false;
        state.stopping = false;
        let deferred = std::mem::take(&mut state.deferred);
        state.queued.clear();
        state.waiting.clear();
        (deferred, state.interrupted_event.take())
    };
    if !deferred.is_empty() {
        // A failed turn must not silently discard the follow-ups it never started.
        inner.emit(obj(json!({
            "type": "returned",
            "texts": deferred.iter().map(|(text, _)| text.clone()).collect::<Vec<_>>(),
            "images": deferred.iter()
                .flat_map(|(_, images)| images.iter())
                .map(|(name, data)| {
                    use base64::Engine;
                    json!({
                        "name": name,
                        "data": base64::engine::general_purpose::STANDARD.encode(data),
                        "url": agent::image_part(data)
                            .and_then(|p| p.get("image_url").cloned())
                            .unwrap_or(Value::Null),
                    })
                })
                .collect::<Vec<_>>(),
        })));
    }
    let problem = inner.apply_pending();
    let state = inner.state_map();
    // A visible "Stopped" receipt must mean rewind is safe, not that cleanup is still busy.
    if let Some(mut stopped) = interrupted {
        stopped.insert("state".into(), Value::Object(state.clone()));
        inner.emit(stopped);
    }
    let mut idle = obj(json!({"type": "idle", "state": state}));
    if let Some(problem) = problem {
        idle.insert("problem".into(), json!(problem));
    }
    inner.emit(idle);
}

fn tools_used(inner: &Arc<Inner>, tools_before: i64) -> bool {
    let agent = inner.agent.lock().unwrap_or_else(|e| e.into_inner());
    py_int(agent.meta.get("tool_calls")) > tools_before
}

fn turn(inner: &Arc<Inner>, text: &str, images: &[(String, Vec<u8>)]) -> bool {
    let asked = text.to_string();
    let (at, tools_before, mut text) = {
        let mut agent = inner.agent.lock().unwrap_or_else(|e| e.into_inner());
        agent.ensure_items(); // first message: load and repair the transcript
        agent.sync(); // turns run meanwhile by another Freehand on this session come first
        (
            agent.items.len(),
            py_int(agent.meta.get("tool_calls")),
            text.to_string(),
        )
    };
    let sent = now_s();
    let entry = json!({
        "items": at, "commit": Value::Null,
        "text": asked.chars().take(4000).collect::<String>(),
        "time": sent,
    });
    // The checkpoint callback (record) and a text-only reply finishing first
    // (finish_text) race: whichever runs second fills in the placeholder the first
    // left, so message records stay in order without delaying the next model call.
    struct TurnSnap {
        commit: Option<Option<String>>,
        slot: Option<usize>,
    }
    let snap: Arc<Mutex<TurnSnap>> = Arc::new(Mutex::new(TurnSnap {
        commit: None,
        slot: None,
    }));
    let finish_text = {
        let snap = Arc::clone(&snap);
        let entry = entry.clone();
        let weak = inner.weak();
        move || {
            let commit = {
                let mut state = snap.lock().unwrap_or_else(|e| e.into_inner());
                if state.commit.is_none() {
                    // Session ordering and rewind need this message as soon as the
                    // reply goes idle.
                    if let Some(inner) = weak.upgrade() {
                        let mut records = inner.messages();
                        state.slot = Some(records.len());
                        records.push(entry.clone());
                        inner.save_messages(&records);
                    }
                }
                state.commit.clone().flatten()
            };
            // Whichever finishes last closes the checkpoint. No command ran, so later
            // edits are never this turn's.
            if let (Some(inner), Some(commit)) = (weak.upgrade(), commit) {
                inner.snaps.finish(&commit, &commit);
            }
        }
    };
    // the snapshot of the files is taken while the model is first called: commands wait
    // for it, the model does not. Consecutive replies may finish before their
    // checkpoints; `after` keeps the records in message order.
    let after = inner.state().last_snap.clone();
    let ready = {
        let snap = Arc::clone(&snap);
        let weak = inner.weak();
        match inner.snaps.checkpoint_async(
            &asked
                .lines()
                .next()
                .unwrap_or_default()
                .chars()
                .take(80)
                .collect::<String>(),
            move |commit| {
                {
                    let mut state = snap.lock().unwrap_or_else(|e| e.into_inner());
                    state.commit = Some(commit.clone());
                    if let Some(inner) = weak.upgrade() {
                        let mut records = inner.messages();
                        match state.slot {
                            None => {
                                let mut record = entry.clone();
                                record["commit"] = json!(commit);
                                records.push(record);
                                inner.save_messages(&records);
                            }
                            // The reply finished first. Only fill in its own
                            // placeholder, never a later message's.
                            Some(slot)
                                if commit.is_some()
                                    && slot < records.len()
                                    && records[slot] == entry =>
                            {
                                records[slot]["commit"] = json!(commit);
                                inner.save_messages(&records);
                            }
                            Some(_) => {}
                        }
                    }
                }
                if let (Some(inner), Some(commit)) = (weak.upgrade(), commit) {
                    inner.snaps.finish(&commit, &commit);
                }
            },
            None,
            after,
        ) {
            Ok(ready) => ready,
            Err(exc) => {
                inner.emit(obj(json!({
                    "type": "turn_end", "status": "error", "summary": exc,
                })));
                return false;
            }
        }
    };
    inner.state().last_snap = Some(ready.clone());
    let gate = Arc::new(AtomicBool::new(false));
    {
        let gate = Arc::clone(&gate);
        let ready = ready.clone();
        std::thread::spawn(move || {
            ready.wait();
            gate.store(true, Ordering::SeqCst);
        });
    }
    let mut parts: Vec<Value> = Vec::new();
    for (_, data) in images {
        let _ = export::store_image(&inner.dir, data);
        if let Some(part) = agent::image_part(data) {
            parts.push(part);
        }
    }
    {
        let mut state = inner.state();
        if state.fresh {
            let cfg = inner.agent_cfg();
            let trusted = cfg.get("project_instructions") != Some(&Value::Bool(false));
            let names = state.mcp_names.as_deref().unwrap_or_default();
            let context_names = if state.mcp_native_tools {
                Some(&[] as &[String])
            } else {
                state.mcp_names.as_deref()
            };
            let mut context = session::context_block(&inner.cwd, 40000, trusted, context_names);
            if state.mcp_native_tools {
                context.push_str(&crate::mcp::native_note(names));
            }
            text = format!("{context}{text}");
            state.fresh = false;
        } else if let Some(refresh) = state.mcp_refresh.take() {
            text = format!("{refresh}\n\n{text}");
        }
        state.mcp_refresh = None;
    }
    let t0 = std::time::Instant::now();
    let kept: Arc<Mutex<bool>> = Arc::new(Mutex::new(false));
    let outcome = {
        let mut agent = inner.agent.lock().unwrap_or_else(|e| e.into_inner());
        agent.tools_gate = Some(gate);
        let weak = inner.weak();
        let kept = Arc::clone(&kept);
        let mut on_cancel = move |agent: &mut Agent| {
            // Run by submit() while it still holds the session lock: saved after that,
            // this could replace the turn another window had started meanwhile.
            // The part of a reply on screen when it was stopped stays in the
            // conversation, for the model too: what the person read and answers is what
            // the model goes on from. A call that had ended put its own there.
            let (said, said_at) = match weak.upgrade() {
                Some(inner) => {
                    let state = inner.state();
                    (state.said.clone(), state.said_at)
                }
                None => (String::new(), -1),
            };
            let cut = if agent.items.len() as i64 == said_at {
                said.trim().to_string()
            } else {
                String::new()
            };
            let item = if cut.is_empty() {
                None
            } else {
                said_item(agent.provider.name(), &cut)
            };
            if item.is_some() {
                let mut fields = Map::new();
                fields.insert("text".into(), json!(cut));
                agent.journal("assistant", fields);
            }
            agent.interrupted();
            if let Some(item) = item {
                agent.items.push(item);
                agent.save_transcript(true);
                agent.save_meta();
                *kept.lock().unwrap_or_else(|e| e.into_inner()) = true;
            }
        };
        let result = inner.runtime.block_on(agent.submit_on_cancel(
            &text,
            parts,
            false,
            Some(&mut on_cancel),
            true,
        ));
        agent.tools_gate = None;
        result
    };
    match outcome {
        Err(AgentError::Cancelled) => {
            inner.state().said = String::new();
            let mut pending = inner.shared.take_pending(None);
            let deferred = {
                let mut state = inner.state();
                std::mem::take(&mut state.deferred)
            };
            for (text, deferred_images) in deferred {
                let parts: Vec<Value> = deferred_images
                    .iter()
                    .filter_map(|(_, data)| agent::image_part(data))
                    .collect();
                pending.push((text, parts));
            }
            let dropped: Vec<String> = pending.iter().map(|(text, _)| text.clone()).collect();
            let returned_images: Vec<Value> = pending
                .iter()
                .flat_map(|(_, parts)| parts.iter())
                .map(|p| {
                    let url = p
                        .get("image_url")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    json!({
                        "name": "image",
                        "data": url.split_once(',').map(|(_, d)| d).unwrap_or_default(),
                        "url": url,
                    })
                })
                .collect();
            // Never block stop on an unfinished initial snapshot, and skip diffing when
            // no tool ran in this turn.
            if ready.is_set() && tools_used(inner, tools_before) {
                let commit = snap
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .commit
                    .clone()
                    .flatten();
                inner.report_changes(commit.as_deref());
            } else {
                finish_text();
            }
            // the person's own messages as typed go back to the input (not_sent also
            // holds shared `!` output)
            let give_back = inner.state().queued.clone();
            inner.state().interrupted_event = Some(obj(json!({
                "type": "turn_end", "status": "interrupted", "summary": "",
                "not_sent": dropped, "give_back": give_back,
                "returned_images": returned_images,
                "kept": *kept.lock().unwrap_or_else(|e| e.into_inner()),
            })));
            false
        }
        Err(AgentError::SessionBusy(_)) => {
            ready.wait();
            // taken by another process just now: the message was not sent, and goes back
            // to the input
            inner.state().elsewhere = true;
            inner.emit(obj(json!({
                "type": "turn_end", "status": "error",
                "not_sent": [asked.clone()], "give_back": [asked],
                "summary": "The model is working on this session in another Freehand \
                            window or terminal; your message was not sent.",
            })));
            false
        }
        Err(exc) => {
            if tools_used(inner, tools_before) {
                ready.wait();
                let commit = snap
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .commit
                    .clone()
                    .flatten();
                inner.report_changes(commit.as_deref());
            } else {
                finish_text();
            }
            inner.emit(obj(json!({
                "type": "turn_end", "status": "error",
                "summary": format!("{exc:?}"),
            })));
            false
        }
        Ok((status, summary)) => {
            if tools_used(inner, tools_before) {
                ready.wait();
                let commit = snap
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .commit
                    .clone()
                    .flatten();
                inner.report_changes(commit.as_deref());
            } else {
                finish_text();
            }
            let elapsed_s = (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0;
            inner.emit(obj(json!({
                "type": "turn_end", "status": status,
                "summary": if status != "replied" { summary } else { String::new() },
                "elapsed_s": elapsed_s,
            })));
            hooks::run_event(
                "post_turn",
                &obj(json!({
                    "session": inner.dir.file_name()
                        .map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                    "cwd": inner.cwd.to_string_lossy(),
                    "status": status, "elapsed_s": elapsed_s,
                })),
                Some(&inner.cwd),
                false,
            );
            if matches!(status.as_str(), "replied" | "done")
                && !inner.state().titling
                && session::auto_titles()
            {
                inner.state().titling = true; // one try per session opened: a failed one is not repeated
                let weak = inner.weak();
                std::thread::Builder::new()
                    .name("freehand-title".into())
                    .spawn(move || {
                        if let Some(inner) = weak.upgrade() {
                            let title = inner.runtime.block_on(session::auto_title(&inner.dir));
                            if let Some(title) = title {
                                inner.emit(obj(json!({
                                    "type": "title", "title": title,
                                })));
                            }
                        }
                    })
                    .ok();
            }
            matches!(status.as_str(), "replied" | "done")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn temp_root(tag: &str) -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "freehand-control-test-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn clip_and_doing() {
        assert_eq!(clip("short", OUTPUT_MAX), "short");
        let long = "x".repeat(OUTPUT_MAX + 1234);
        let clipped = clip(&long, OUTPUT_MAX);
        assert!(clipped.contains("… 1,234 characters …"), "{clipped:.80}");
        assert_eq!(clipped.chars().count(), OUTPUT_MAX + 22);

        let thinking = doing(&obj(json!({"type": "model_call"})), None).unwrap();
        assert_eq!(thinking["kind"], json!("thinking"));
        let writing = doing(&obj(json!({"type": "text"})), Some(&thinking)).unwrap();
        assert_eq!(writing["kind"], json!("writing"));
        let command = doing(
            &obj(json!({
                "type": "tool_start", "name": "bash",
                "args": {"command": "ls -la\npwd", "description": "List  files"},
            })),
            Some(&writing),
        )
        .unwrap();
        assert_eq!(command["kind"], json!("command"));
        assert_eq!(command["text"], json!("List files"));
        assert_eq!(command["label"], json!("List files"));
        assert!(doing(&obj(json!({"type": "turn_end"})), Some(&command)).is_none());
        let retrying = doing(&obj(json!({"type": "retry"})), Some(&command)).unwrap();
        assert_eq!(retrying["kind"], json!("retrying"));
        assert_eq!(retrying["label"], json!("List files"));
    }

    #[test]
    fn clip_boundaries_and_bash_output_clipped_match_the_old_path() {
        assert_eq!(clip(&"é".repeat(10), 10), "é".repeat(10));
        assert_eq!(
            clip(&"é".repeat(11), 10),
            format!("{}\n… 1 characters …\n{}", "é".repeat(5), "é".repeat(5))
        );
        assert_eq!(clip("abcdefghij", 5), "ab\n… 5 characters …\nij");
        assert_eq!(clip("", 0), "");
        assert_eq!(clip("abc", 0), "\n… 3 characters …\n");
        assert_eq!(clip("abc", 2), "a\n… 1 characters …\nc");
        // The bounded reader must equal clip(trim(bash_output(entry))) at
        // every size threshold, streaming included (small = 0/7).
        let root = temp_root("bashclip");
        let file = root.join("out.txt");
        let path = file.to_string_lossy().into_owned();
        let mut random: Vec<u8> = Vec::new();
        let mut seed = 0x2545_u32;
        for _ in 0..70_000 {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            random.push(
                b"ab\n\xff\xc3\xa9\xe4\xb8\xad\xf0\x9f\x99\x82\xe2\x82"[(seed >> 16) as usize % 15],
            );
        }
        let cases: Vec<(Vec<u8>, Option<&str>)> = vec![
            (b"$ ls\nhello\nworld\n".to_vec(), Some("ls")),
            (b"first\nrest\n\n\n".to_vec(), None),
            (b"no newline at all".to_vec(), None),
            (b"no newline".to_vec(), Some("x")),
            (b"$ a\nb\nrest\n".to_vec(), Some("a\nb")),
            (b"$ a\nbX\nrest\n".to_vec(), Some("a\nb")),
            (b"$ a".to_vec(), Some("abc")),
            (b"$ abc\n".to_vec(), Some("abc")),
            (Vec::new(), Some("x")),
            (b"\n\n\n".to_vec(), None),
            (
                format!("$ c\n{}\n", "x".repeat(OUTPUT_MAX)).into_bytes(),
                Some("c"),
            ),
            (
                format!("$ c\n{}", "x".repeat(OUTPUT_MAX + 1)).into_bytes(),
                Some("c"),
            ),
            (
                format!(
                    "$ c\n{}{}{}",
                    "a".repeat(10_000),
                    "b".repeat(5_000),
                    "c".repeat(10_000)
                )
                .into_bytes(),
                Some("c"),
            ),
            (
                format!("$ c\n{}", "é".repeat(OUTPUT_MAX + 1)).into_bytes(),
                Some("c"),
            ),
            (
                format!("$ c\n{}{}", "中".repeat(10_000), "😀".repeat(10_001)).into_bytes(),
                Some("c"),
            ),
            (
                b"$ c\n\xff\xfe hello \xe2\x82 world \xf0\x9f\x99 end\n".to_vec(),
                Some("c"),
            ),
            (
                format!(
                    "$ c\n{}{}y{}",
                    "x".repeat(21_000),
                    "\n".repeat(5_000),
                    "\n".repeat(3_000)
                )
                .into_bytes(),
                Some("c"),
            ),
            ("z".repeat(30_000).into_bytes(), None),
            (format!("{}\nrest", "z".repeat(30_000)).into_bytes(), None),
            (random, Some("c")),
        ];
        for (bytes, command) in &cases {
            std::fs::write(&file, bytes).unwrap();
            let entry = json!({"args": {"command": command},
                               "result": {"output": path}});
            let expected = clip(
                export::bash_output(&entry).trim_end_matches('\n'),
                OUTPUT_MAX,
            );
            for small in [0, 7, 65_536] {
                assert_eq!(
                    agent::bash_output_clipped_at(&path, *command, small, OUTPUT_MAX),
                    expected,
                    "small={small} command={command:?} len={}",
                    bytes.len()
                );
            }
        }
        assert_eq!(
            agent::bash_output_clipped_at("/nonexistent/out.txt", Some("x"), 0, OUTPUT_MAX),
            ""
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    fn append_journal(root: &Path, events: &[Value]) {
        use std::io::Write;
        std::fs::create_dir_all(root.join("log")).unwrap();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(root.join("log").join("journal.jsonl"))
            .unwrap();
        for event in events {
            writeln!(file, "{event}").unwrap();
        }
    }

    #[test]
    fn history_pages_match_the_full_replay() {
        // Upstream 3a712af: paged windows agree with the unpaged journal,
        // including pictures after a rewind and queued messages.
        let root = temp_root("history-pages");
        std::fs::create_dir_all(root.join("images")).unwrap();
        for i in 1..=83 {
            std::fs::write(root.join("images").join(format!("{i:04}.png")), b"x").unwrap();
        }
        for i in 0..80 {
            append_journal(
                &root,
                &[
                    json!({"kind": "user", "ts": i, "text": format!("Question {i}"), "images": 1}),
                    json!({"kind": "user", "ts": i as f64 + 0.1, "text": "Also this", "queued": true}),
                    json!({"kind": "assistant", "text": "Answer"}),
                ],
            );
        }
        append_journal(
            &root,
            &[
                json!({"kind": "rewind", "users": 74}),
                json!({"kind": "user", "ts": 81, "text": "Replacement", "images": 1}),
            ],
        );
        let index = HistoryIndex::new();
        let expected = history(&root);
        let mut page = index.page(&root, "", false).unwrap();
        let shown = page["history"].as_array().unwrap();
        assert!(!shown.is_empty() && shown.len() < expected.len());
        assert_eq!(shown.last().unwrap()["pictures"], json!(["0081.png"]));
        assert_eq!(shown.last().unwrap()["n"], json!(74));
        assert_eq!(
            page["previews"].as_array().unwrap().len() as i64,
            shown[0]["n"].as_i64().unwrap()
        );
        assert_eq!(page["previews"][0]["text"], json!("Question 0"));
        let older = page["older"].as_str().unwrap().to_string();
        let mut combined: Vec<Value> = shown.clone();
        while let Some(cursor) = page["older"].as_str().map(str::to_string) {
            assert_eq!(page["history"][0]["type"], json!("user"));
            assert!(page["history"][0].get("n").is_some());
            page = index.page(&root, &cursor, false).unwrap();
            let sent: Vec<Value> = page["history"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|e| e["type"] == json!("user"))
                .map(|e| e["text"].clone())
                .collect();
            let sent_page = index.page(&root, &cursor, true).unwrap();
            assert_eq!(sent_page["sent"], Value::Array(sent));
            assert_eq!(sent_page["older"], page["older"]);
            let mut older_entries = page["history"].as_array().unwrap().clone();
            older_entries.extend(combined);
            combined = older_entries;
        }
        assert_eq!(
            Value::Array(combined),
            serde_json::to_value(&expected).unwrap()
        );
        // Appends extend the index; a rewind past the cursor invalidates it.
        append_journal(
            &root,
            &[json!({"kind": "assistant", "text": "Newest reply"})],
        );
        let page = index.page(&root, "", false).unwrap();
        assert_eq!(
            page["history"].as_array().unwrap().last().unwrap()["text"],
            json!("Newest reply")
        );
        append_journal(
            &root,
            &[
                json!({"kind": "rewind", "users": 1}),
                json!({"kind": "user", "text": "Again", "ts": 100, "images": 1}),
            ],
        );
        assert!(index.page(&root, &older, false).is_none());
        assert!(index.page(&root, &older, true).is_none());
        let page = index.page(&root, "", false).unwrap();
        assert_eq!(
            page["history"],
            serde_json::to_value(history(&root)).unwrap()
        );
        // A replaced journal is re-read from the start.
        std::fs::write(
            root.join("log").join("journal.jsonl"),
            "{\"kind\":\"user\",\"text\":\"New file\"}\n",
        )
        .unwrap();
        let page = index.page(&root, "", false).unwrap();
        assert_eq!(
            page["history"],
            serde_json::to_value(history(&root)).unwrap()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn history_page_keeps_an_oversized_turn_whole_and_retries_an_incomplete_line() {
        let root = temp_root("history-oversized");
        append_journal(
            &root,
            &[
                json!({"kind": "user", "text": "Earlier"}),
                json!({"kind": "assistant", "text": "First answer"}),
                json!({"kind": "user", "text": "Long task"}),
                json!({"kind": "assistant", "text": "x".repeat(HistoryIndex::BYTES as usize)}),
                json!({"kind": "tool_call", "tool": "bash", "args": "{}"}),
            ],
        );
        let result = json!({"kind": "tool_result", "tool": "bash", "exit_code": 0}).to_string();
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(root.join("log").join("journal.jsonl"))
            .unwrap();
        write!(file, "{}", &result[..12]).unwrap();
        drop(file);
        let index = HistoryIndex::new();
        let page = index.page(&root, "", false).unwrap();
        assert!(page["older"].is_string());
        assert_eq!(page["history"][0]["n"], json!(1));
        assert_eq!(
            page["history"].as_array().unwrap().last().unwrap()["done"],
            json!(false)
        );
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(root.join("log").join("journal.jsonl"))
            .unwrap();
        writeln!(file, "{}", &result[12..]).unwrap();
        drop(file);
        let page = index.page(&root, "", false).unwrap();
        assert_eq!(
            page["history"].as_array().unwrap().last().unwrap()["done"],
            json!(true)
        );
        let older = index
            .page(&root, page["older"].as_str().unwrap(), false)
            .unwrap();
        let mut combined = older["history"].as_array().unwrap().clone();
        combined.extend(page["history"].as_array().unwrap().iter().cloned());
        assert_eq!(
            Value::Array(combined),
            serde_json::to_value(history(&root)).unwrap()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn history_replays_the_journal_shapes() {
        let root = temp_root("history");
        let log = root.join("log");
        std::fs::create_dir_all(&log).unwrap();
        let lines = [
            json!({"kind": "user", "text": "hello", "ts": 1.0}),
            json!({"kind": "assistant", "text": "hi there", "ts": 2.0}),
            json!({"kind": "turn_end", "status": "replied", "summary": "", "ts": 3.0}),
            json!({"kind": "user", "text": "run it", "ts": 4.0}),
            json!({"kind": "bash", "args": "{\"command\": \"ls\"}", "ts": 5.0}),
            json!({"kind": "bash_result", "exit_code": 0, "duration_s": 0.5,
                   "output": log.join("out.txt").to_string_lossy(), "ts": 6.0}),
        ];
        std::fs::write(log.join("out.txt"), "$ ls\nfile.txt\n").unwrap();
        std::fs::write(
            log.join("journal.jsonl"),
            lines
                .iter()
                .map(|line| line.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        let shown = history(&root);
        let kinds: Vec<&str> = shown
            .iter()
            .map(|e| e["type"].as_str().unwrap_or_default())
            .collect();
        assert!(kinds.contains(&"user"), "{kinds:?}");
        assert!(kinds.contains(&"assistant"), "{kinds:?}");
        assert!(kinds.contains(&"turn_end"), "{kinds:?}");
        let users: Vec<&Map<String, Value>> = shown
            .iter()
            .filter(|e| e["type"] == json!("user"))
            .collect();
        assert_eq!(users[0]["n"], json!(0));
        assert_eq!(users[1]["n"], json!(1));
        if let Some(tool) = shown.iter().find(|e| e["type"] == json!("tool")) {
            assert_eq!(tool["name"], json!("bash"));
        }
    }

    #[test]
    fn history_keeps_one_refusal_turn_end_with_its_summary() {
        let root = temp_root("refusal");
        let log = root.join("log");
        std::fs::create_dir_all(&log).unwrap();
        let lines = [
            json!({"kind": "user", "text": "hi", "ts": 1.0}),
            json!({"kind": "refusal", "details": {"category": "x"}, "ts": 2.0}),
            json!({"kind": "turn_end", "status": "stopped_refusal",
                   "summary": "declined (x)", "ts": 3.0}),
            json!({"kind": "user", "text": "again", "ts": 4.0}),
            json!({"kind": "turn_end", "status": "stopped_usage_limit",
                   "summary": "Usage limit reached", "ts": 5.0}),
        ];
        std::fs::write(
            log.join("journal.jsonl"),
            lines
                .iter()
                .map(|line| line.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        let shown = history(&root);
        let ends: Vec<&Map<String, Value>> = shown
            .iter()
            .filter(|e| e["type"] == json!("turn_end"))
            .collect();
        assert_eq!(ends.len(), 2, "{shown:?}");
        assert_eq!(ends[0]["summary"], json!("declined (x)"));
        assert_eq!(ends[1]["status"], json!("stopped_usage_limit"));
        assert_eq!(ends[1]["summary"], json!("Usage limit reached"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn history_restores_old_format_truncated_args_byte_exact() {
        // Before 0.1 the journal kept only the first 3000 characters of a
        // tool call's args JSON; the whole call is restored from
        // transcript.json. The serialized history must not change.
        let root = temp_root("oldargs");
        let log = root.join("log");
        std::fs::create_dir_all(&log).unwrap();
        let command = format!("echo {}", "x".repeat(4000));
        let whole_args = format!("{{\"command\": \"{command}\"}}");
        let cut_args: String = whole_args.chars().take(3000).collect();
        std::fs::write(log.join("out.txt"), format!("$ {command}\ndone\n")).unwrap();
        let lines = [
            json!({"kind": "user", "text": "run it", "ts": 1.0}),
            json!({"kind": "tool_call", "tool": "bash", "args": cut_args, "ts": 2.0}),
            json!({"kind": "tool_result", "tool": "bash", "exit_code": 0,
                   "duration_s": 0.5, "output": log.join("out.txt").to_string_lossy(),
                   "ts": 3.0}),
            json!({"kind": "assistant", "text": "done", "ts": 4.0}),
        ];
        std::fs::write(
            log.join("journal.jsonl"),
            lines
                .iter()
                .map(|line| line.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        std::fs::write(
            root.join("transcript.json"),
            json!({"items": [
                {"type": "function_call", "call_id": "c1", "name": "bash",
                 "arguments": whole_args}
            ]})
            .to_string(),
        )
        .unwrap();
        let shown = serde_json::to_string(&history(&root)).unwrap();
        let expected = format!(
            "[{{\"type\":\"user\",\"text\":\"run it\",\"queued\":false,\"images\":0,\
             \"at\":1.0,\"pictures\":[],\"n\":0}},\
             {{\"type\":\"tool\",\"name\":\"bash\",\"args\":{{\"command\":\"{command}\"}},\
             \"done\":true,\"ok\":true,\"status\":\"0.5s\",\"at\":3.0,\"output\":\"done\"}},\
             {{\"type\":\"assistant\",\"text\":\"done\",\"at\":4.0}}]"
        );
        assert_eq!(shown, expected);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn history_pictures_and_field_defaults_byte_exact() {
        // Image pairing by ts (first match wins; 1 and 1.0 are different
        // timestamps) and the defaults for missing/odd fields, serialized
        // exactly as before.
        let root = temp_root("picdefaults");
        let log = root.join("log");
        let images = root.join("images");
        std::fs::create_dir_all(&log).unwrap();
        std::fs::create_dir_all(&images).unwrap();
        for name in ["0001.png", "0002.png", "0003.png"] {
            std::fs::write(images.join(name), b"x").unwrap();
        }
        std::fs::write(log.join("out.txt"), "$ ls\nfile\n").unwrap();
        let lines = [
            json!({"kind": "user", "text": "a", "ts": 1, "images": 1}),
            json!({"kind": "user", "text": "b", "ts": 1.0, "images": 1}),
            json!({"kind": "user", "text": "c", "ts": 1, "images": 1}),
            json!({"kind": "user", "text": "d", "ts": "s", "images": 5}),
            json!({"kind": "user", "text": "e", "images": 1}),
            json!({"kind": "assistant", "text": "hi", "ts": 2}),
            json!({"kind": "interrupt", "ts": 3}),
            json!({"kind": "tool_call", "tool": "bash",
                   "args": "{\"command\": \"ls\"}"}),
            json!({"kind": "tool_result", "tool": "bash", "exit_code": "0",
                   "duration_s": "1.26",
                   "output": log.join("out.txt").to_string_lossy(), "ts": 4}),
            json!({"kind": "tool_call", "tool": "bash",
                   "args": "{\"command\": \"ec"}),
            json!({"kind": "user", "text": "again", "ts": 5}),
            json!({"kind": "tool_call", "tool": "apply_patch", "args": "{}"}),
            json!({"kind": "assistant", "text": "ok", "ts": 6}),
            json!({"kind": "tool_call", "tool": "spawn_subagent", "args": "{}"}),
            json!({"kind": "tool_result", "tool": "spawn_subagent",
                   "output": "sub out", "duration_s": 2}),
            json!({"kind": "transcript_edit", "tokens_before": 10,
                   "tokens_after_est": 5, "items_before": 3, "items_after": 2}),
            json!({"kind": "compaction", "tokens_before": 1000,
                   "estimated_tokens_after": 10}),
            json!({"kind": "refusal"}),
            json!({"kind": "changes", "files": ["f.rs"], "commit": "abc"}),
            json!({"kind": "turn_end", "status": "ok"}),
        ];
        std::fs::write(
            log.join("journal.jsonl"),
            lines
                .iter()
                .map(|line| line.to_string())
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        let shown = serde_json::to_string(&history(&root)).unwrap();
        let expected = concat!(
            "[{\"type\":\"user\",\"text\":\"a\",\"queued\":false,\"images\":1,",
            "\"at\":1,\"pictures\":[\"0001.png\"],\"n\":0},",
            "{\"type\":\"user\",\"text\":\"b\",\"queued\":false,\"images\":1,",
            "\"at\":1.0,\"pictures\":[\"0002.png\"],\"n\":1},",
            "{\"type\":\"user\",\"text\":\"c\",\"queued\":false,\"images\":1,",
            "\"at\":1,\"pictures\":[\"0001.png\"],\"n\":2},",
            "{\"type\":\"user\",\"text\":\"d\",\"queued\":false,\"images\":5,",
            "\"at\":\"s\",\"pictures\":[],\"n\":3},",
            "{\"type\":\"user\",\"text\":\"e\",\"queued\":false,\"images\":1,",
            "\"at\":null,\"pictures\":[],\"n\":4},",
            "{\"type\":\"assistant\",\"text\":\"hi\",\"at\":2,\"cut\":true},",
            "{\"type\":\"interrupt\",\"at\":3},",
            "{\"type\":\"tool\",\"name\":\"bash\",\"args\":{\"command\":\"ls\"},",
            "\"done\":true,\"ok\":true,\"status\":\"1.3s\",\"at\":4,",
            "\"output\":\"file\"},",
            "{\"type\":\"tool\",\"name\":\"bash\",",
            "\"args\":{\"command\":\"ec\",\"_partial\":true},",
            "\"done\":false,\"ok\":true,\"status\":\"\",\"at\":null},",
            "{\"type\":\"user\",\"text\":\"again\",\"queued\":false,\"images\":0,",
            "\"at\":5,\"pictures\":[],\"n\":5},",
            "{\"type\":\"tool\",\"name\":\"apply_patch\",\"args\":{},",
            "\"done\":false,\"ok\":false,\"status\":\"no result\",\"at\":null},",
            "{\"type\":\"assistant\",\"text\":\"ok\",\"at\":6},",
            "{\"type\":\"tool\",\"name\":\"spawn_subagent\",\"args\":{},",
            "\"done\":true,\"ok\":true,\"status\":\"2.0s\",\"at\":null,",
            "\"output\":\"sub out\"},",
            "{\"type\":\"context_edit\",\"you\":false,",
            "\"note\":\"10 → ≈5 tokens (-50%)\",",
            "\"tokens_before\":10,\"tokens_after\":5},",
            "{\"type\":\"compaction\",",
            "\"note\":\"Context compacted: 1,000 → ~10 tokens; ",
            "original transcript archived\"},",
            "{\"type\":\"turn_end\",\"status\":\"stopped_refusal\",",
            "\"summary\":\"\"},",
            "{\"type\":\"changes\",\"files\":[\"f.rs\"],\"commit\":\"abc\",",
            "\"to\":null},",
            "{\"type\":\"turn_end\",\"status\":\"ok\",\"summary\":\"\",",
            "\"at\":null}]"
        );
        assert_eq!(shown, expected);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn opening_history_pairs_the_streamed_reply_with_its_cursor() {
        // Upstream 4eab151: a conversation opened while the model writes has
        // the reply so far, and what follows the cursor neither repeats nor
        // loses text; once the assistant record is journaled, said is empty.
        let root = temp_root("opening");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        let directory = session::create(Some(&root), true, None, true, None, false).unwrap();
        let ctl = Controller::new(&directory, &root).unwrap();
        let say = |text: &str| {
            ctl.inner.observe(
                "stream",
                &json!({"event": "response.output_text.delta", "data": {"delta": text}}),
            );
        };
        let opened = ctl.opening_history(false).unwrap();
        assert_eq!(opened["said"], json!(""));
        assert_eq!(opened["seq"], json!(ctl.seq()));
        ctl.inner.observe("model_call", &json!({"turn": 1}));
        say("Half of ");
        let opened = ctl.opening_history(true).unwrap();
        assert_eq!(opened["said"], json!("Half of "));
        let seq = opened["seq"].as_i64().unwrap();
        say("a reply");
        let replay = ctl.replay_after(seq).unwrap();
        let deltas: Vec<&str> = replay
            .iter()
            .filter(|e| e["type"] == json!("text"))
            .map(|e| e["delta"].as_str().unwrap())
            .collect();
        assert_eq!(deltas, ["a reply"]);
        assert_eq!(
            ctl.opening_history(false).unwrap()["said"],
            json!("Half of a reply")
        );
        // In memory only is not in history yet; journaled, it is history's.
        append_journal(
            &directory,
            &[json!({"kind": "assistant", "text": "Half of a reply"})],
        );
        let opened = ctl.opening_history(false).unwrap();
        assert_eq!(opened["said"], json!(""));
        assert!(opened["history"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["type"] == json!("assistant")));
        // A turn that ends in error is not a reply being written any more.
        ctl.inner.observe("model_call", &json!({"turn": 2}));
        say("Cut off");
        ctl.emit(obj(
            json!({"type": "turn_end", "status": "error", "summary": "no connection"}),
        ));
        assert_eq!(ctl.opening_history(true).unwrap()["said"], json!(""));
        ctl.set_closed();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn locked_elsewhere_sees_another_processs_lock() {
        let root = temp_root("lock");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        let directory = session::create(Some(&root), true, None, true, None, false).unwrap();
        let ctl = Controller::new(&directory, &root).unwrap();
        assert!(!ctl.locked_elsewhere());
        let lock_path = session::session_lock_path(&directory);
        std::fs::create_dir_all(lock_path.parent().unwrap()).unwrap();
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        crate::osutil::lock_file(&file, true, false).unwrap();
        assert!(ctl.locked_elsewhere());
        crate::osutil::unlock_file(&file);
        assert!(!ctl.locked_elsewhere());
        ctl.set_closed();
    }
}
