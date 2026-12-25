//! ACP v1 over newline-delimited JSON-RPC on stdio; no changes to the agent's tools or
//! loop. Parity port of `acp.py`.

use std::collections::{HashMap, HashSet};
#[cfg(any(not(unix), test))]
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine;
use serde_json::{json, Map, Value};

use crate::agent::{self, VERSION};
use crate::control::{self, Controller};
use crate::{acp_mcp, mcp, session};

pub const MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
}

impl RpcError {
    fn new(code: i64, message: impl Into<String>) -> Self {
        RpcError {
            code,
            message: message.into(),
        }
    }
}

fn string(obj: &Map<String, Value>, key: &str) -> Result<String, RpcError> {
    match obj.get(key).and_then(Value::as_str) {
        Some(value) if !value.is_empty() && !value.contains('\0') => Ok(value.to_string()),
        _ => Err(RpcError::new(
            -32602,
            format!("{key} must be a nonempty string."),
        )),
    }
}

/// Prompt content blocks as (text, images): text and resource_link become text, embedded
/// resources become text or an image, images are checked against their MIME type.
pub fn content(blocks: Option<&Value>) -> Result<(String, control::Images), RpcError> {
    let Some(blocks) = blocks.and_then(Value::as_array).filter(|b| !b.is_empty()) else {
        return Err(RpcError::new(
            -32602,
            "prompt must be a nonempty list of content blocks.",
        ));
    };
    let mut texts: Vec<String> = Vec::new();
    let mut images: control::Images = Vec::new();
    for block in blocks {
        let Some(block) = block.as_object() else {
            return Err(RpcError::new(-32602, "Content blocks must be objects."));
        };
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                let Some(text) = block.get("text").and_then(Value::as_str) else {
                    return Err(RpcError::new(-32602, "Text content must be a string."));
                };
                texts.push(text.to_string());
            }
            Some("resource_link") => {
                texts.push(format!(
                    "{}: {}",
                    string(block, "name")?,
                    string(block, "uri")?
                ));
            }
            Some(kind @ ("image" | "resource")) => {
                let resource = if kind == "image" {
                    Some(block)
                } else {
                    block.get("resource").and_then(Value::as_object)
                };
                let Some(resource) = resource else {
                    return Err(RpcError::new(-32602, "resource must be an object."));
                };
                let label = if kind == "image" {
                    "image".to_string()
                } else {
                    string(resource, "uri")?
                };
                if kind == "resource" {
                    if let Some(text) = resource.get("text").and_then(Value::as_str) {
                        texts.push(format!("{label}:\n{text}"));
                        continue;
                    }
                }
                let encoded = string(resource, if kind == "image" { "data" } else { "blob" })?;
                let data = base64::engine::general_purpose::STANDARD
                    .decode(&encoded)
                    .map_err(|_| RpcError::new(-32602, "Invalid base64 content."))?;
                let mime = resource
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if mime.starts_with("image/") {
                    let part = agent::image_part(&data);
                    let ok = part.as_ref().is_some_and(|part| {
                        part.get("image_url")
                            .and_then(Value::as_str)
                            .is_some_and(|url| url.starts_with(&format!("data:{mime};")))
                    });
                    if !ok {
                        return Err(RpcError::new(
                            -32602,
                            "Unsupported image format or mismatched MIME type.",
                        ));
                    }
                    images.push((label, data));
                } else if kind == "resource" {
                    match String::from_utf8(data) {
                        Ok(text) => texts.push(format!("{label}:\n{text}")),
                        Err(_) => {
                            return Err(RpcError::new(
                                -32602,
                                "Binary resources other than images are not supported.",
                            ))
                        }
                    }
                } else {
                    return Err(RpcError::new(
                        -32602,
                        "Image content requires a supported image MIME type.",
                    ));
                }
            }
            _ => return Err(RpcError::new(-32602, "Unsupported prompt content type.")),
        }
    }
    let text = texts.join("\n\n");
    if images.len() > control::IMAGES_MAX || (text.trim().is_empty() && images.is_empty()) {
        return Err(RpcError::new(
            -32602,
            "The prompt is empty or contains too many images (maximum 8).",
        ));
    }
    Ok((text, images))
}

type WriteFn = Arc<dyn Fn(&Map<String, Value>) + Send + Sync>;

// Some clients concatenate all chunks of a given kind. Preserve a paragraph
// boundary across tools without splitting a single streamed response.
#[derive(Default)]
struct Channel {
    seen: bool,
    pending: bool,
}
impl Channel {
    fn boundary(&mut self) {
        self.pending = self.seen;
    }
    fn prefix(&mut self, delta: &str) -> &'static str {
        if delta.is_empty() {
            return "";
        }
        self.seen = true;
        if std::mem::take(&mut self.pending) && !delta.starts_with("\n\n") {
            "\n\n"
        } else {
            ""
        }
    }
}

struct ConversationState {
    message: Channel,
    thought: Channel,
    active: bool,
    cancelled: bool,
    status: String,
    not_sent: bool, // the turn ended before the prompt was recorded
    tool: Option<String>,
    output: String,
    catalog: ModelCatalog,
    usage_before: UsageTotals,
}

#[derive(Clone, Copy, Default)]
struct UsageTotals {
    input: i64,
    output: i64,
    thought: i64,
    cached_read: i64,
    cached_write: i64,
}
impl UsageTotals {
    fn from_meta(meta: &Map<String, Value>) -> Self {
        let get = |key: &str| meta.get(key).and_then(Value::as_i64).unwrap_or(0).max(0);
        Self {
            input: get("input_tokens"),
            output: get("output_tokens"),
            thought: get("reasoning_tokens"),
            cached_read: get("cached_tokens"),
            cached_write: get("cache_write_tokens"),
        }
    }
    fn since(self, before: Self) -> Value {
        let input = self.input.saturating_sub(before.input);
        let output = self.output.saturating_sub(before.output);
        let thought = self.thought.saturating_sub(before.thought);
        let cached_read = self.cached_read.saturating_sub(before.cached_read);
        let cached_write = self.cached_write.saturating_sub(before.cached_write);
        json!({
            "totalTokens": input + output,
            "inputTokens": input,
            "outputTokens": output,
            "thoughtTokens": thought,
            "cachedReadTokens": cached_read,
            "cachedWriteTokens": cached_write,
        })
    }
}

pub struct Conversation {
    ctl: Arc<Controller>,
    broker: Arc<acp_mcp::Broker>,
    write: WriteFn,
    state: Mutex<ConversationState>,
    cancel_done: Mutex<bool>,
    cancel_cvar: std::sync::Condvar,
    listener: Mutex<Option<u64>>,
    finished: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Conversation {
    fn new(ctl: Arc<Controller>, broker: Arc<acp_mcp::Broker>, write: WriteFn) -> Arc<Self> {
        let conv = Arc::new(Conversation {
            ctl,
            broker,
            write,
            state: Mutex::new(ConversationState {
                message: Channel::default(),
                thought: Channel::default(),
                active: false,
                cancelled: false,
                status: "error".into(),
                not_sent: false,
                tool: None,
                output: String::new(),
                catalog: ModelCatalog::default(),
                usage_before: UsageTotals::default(),
            }),
            cancel_done: Mutex::new(true),
            cancel_cvar: std::sync::Condvar::new(),
            listener: Mutex::new(None),
            finished: Mutex::new(None),
        });
        let weak = Arc::downgrade(&conv);
        let id = conv.ctl.add_listener(Box::new(move |event| {
            if let Some(conv) = weak.upgrade() {
                conv.event(event);
            }
        }));
        *conv.listener.lock().unwrap_or_else(|e| e.into_inner()) = Some(id);
        conv
    }

    fn session_id(&self) -> String {
        self.ctl
            .dir()
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    fn update(&self, update: Map<String, Value>) {
        let mut message = Map::new();
        message.insert("jsonrpc".into(), json!("2.0"));
        message.insert("method".into(), json!("session/update"));
        message.insert(
            "params".into(),
            json!({"sessionId": self.session_id(), "update": update}),
        );
        (self.write)(&message);
    }

    fn text(&self, kind: &str, text: &str) {
        if !text.is_empty() {
            self.update(obj(json!({
                "sessionUpdate": kind,
                "content": {"type": "text", "text": text},
            })));
        }
    }

    fn refresh_models(&self) -> Map<String, Value> {
        // Discovery can block on a provider. Never hold the conversation lock during it.
        let catalog = models_for(&self.ctl.agent_cfg());
        let response = catalog.response.clone();
        self.state.lock().unwrap_or_else(|e| e.into_inner()).catalog = catalog;
        response
    }

    fn models_if_current(&self, selected: &str) -> Option<Map<String, Value>> {
        // Reapplying the model also writes settings and may reset a user's effort.
        let current = self
            .ctl
            .agent_cfg()
            .get("model")?
            .as_str()
            .and_then(base_model_id)?;
        if current != selected {
            return None;
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let response = &state.catalog.response;
        (response.get("models")?.get("currentModelId")?.as_str()? == selected)
            .then(|| response.clone())
    }

    fn supports_reasoning_effort(&self, effort: &str) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .catalog
            .reasoning_efforts
            .as_ref()
            .is_none_or(|efforts| efforts.iter().any(|value| value == effort))
    }

    fn publish_usage(&self) {
        let meta = self.ctl.agent_meta();
        let used = meta
            .get("last_context_tokens")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let size = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .catalog
            .context_window;
        let Some(size) = size.filter(|value| *value > 0) else {
            return;
        };
        if used <= 0 {
            return;
        }
        let mut update = obj(json!({
            "sessionUpdate": "usage_update",
            "used": used,
            "size": size,
        }));
        if meta.get("cost_known") != Some(&Value::Bool(false)) {
            if let Some(amount) = meta.get("cost_usd").and_then(Value::as_f64) {
                update.insert("cost".into(), json!({"amount": amount, "currency": "USD"}));
            }
        }
        self.update(update);
    }

    fn start_tool(&self, event: &Map<String, Value>) {
        let tool = next_tool_id();
        let args = event
            .get("args")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let name = event
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("tool")
            .to_string();
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.message.boundary();
            state.thought.boundary();
            state.tool = Some(tool.clone());
            state.output = String::new();
        }
        let title = args
            .get("description")
            .filter(|v| mcp::truthy(Some(v)))
            .map(|v| mcp::py_str(Some(v)))
            .unwrap_or_else(|| name.clone());
        self.update(obj(json!({
            "sessionUpdate": "tool_call", "toolCallId": tool, "title": title,
            "kind": if name == "bash" { "execute" } else { "other" },
            "status": "in_progress", "rawInput": args,
        })));
    }

    fn tool_update(&self, text: &str, status: &str) {
        let tool = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tool
            .clone();
        if let Some(tool) = tool {
            self.update(obj(json!({
                "sessionUpdate": "tool_call_update", "toolCallId": tool,
                "status": status,
                "content": [{"type": "content",
                             "content": {"type": "text", "text": text}}],
            })));
        }
    }

    fn event(&self, event: &Map<String, Value>) {
        let kind = event
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.active {
                return;
            }
        }
        match kind.as_str() {
            "text" | "reasoning" => {
                let delta = event
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let (channel, prefix) = {
                    let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if kind == "text" {
                        ("agent_message_chunk", state.message.prefix(delta))
                    } else {
                        ("agent_thought_chunk", state.thought.prefix(delta))
                    }
                };
                if prefix.is_empty() {
                    self.text(channel, delta);
                } else {
                    self.text(channel, &format!("{prefix}{delta}"));
                }
            }
            "usage" => self.publish_usage(),
            "retry" | "transport_fallback" => {
                // ACP chunks cannot be retracted; separate a restarted response from its
                // partial predecessor.
                self.text(
                    "agent_message_chunk",
                    "\n\n[Retrying the model request; partial output may repeat.]\n\n",
                );
            }
            "compaction_start" => {
                self.text("agent_message_chunk", "Compacting context...\n");
            }
            "compaction" => {
                self.publish_usage();
                if let Some(note) = event.get("note").and_then(Value::as_str) {
                    self.text("agent_message_chunk", &format!("\n{note}\n"));
                }
            }
            "tool_start" => self.start_tool(event),
            "tool_output" => {
                let output = {
                    let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if state.tool.is_none() {
                        return;
                    }
                    let delta = event
                        .get("delta")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    state.output = format!("{}{delta}", state.output)
                        .chars()
                        .take(control::OUTPUT_MAX)
                        .collect();
                    state.output.clone()
                };
                self.tool_update(&output, "in_progress");
            }
            "tool_end" => {
                self.tool_update(
                    event
                        .get("output")
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                    if mcp::truthy(event.get("ok")) {
                        "completed"
                    } else {
                        "failed"
                    },
                );
                self.state.lock().unwrap_or_else(|e| e.into_inner()).tool = None;
            }
            "turn_end" => {
                let status = event
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                {
                    let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    state.status = status.clone();
                    // only a session another process took first ends in an error with
                    // the message handed back
                    state.not_sent = status == "error" && mcp::truthy(event.get("not_sent"));
                }
                if !matches!(status.as_str(), "replied" | "interrupted" | "error") {
                    self.text(
                        "agent_message_chunk",
                        event
                            .get("summary")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                    );
                }
            }
            _ => {}
        }
    }

    fn prompt(
        self: &Arc<Self>,
        rid: Value,
        blocks: Option<&Value>,
        finish: Arc<dyn Fn(Value, Map<String, Value>) + Send + Sync>,
    ) -> Result<(), RpcError> {
        let (text, images) = content(blocks)?;
        let usage_before = UsageTotals::from_meta(&self.ctl.agent_meta());
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.active {
                return Err(RpcError::new(
                    -32000,
                    "A prompt is already running in this session.",
                ));
            }
            let problem = session::credentials_problem(&self.ctl.agent_cfg())
                .ok()
                .flatten();
            if problem.is_some() {
                return Err(RpcError::new(
                    -32000,
                    "Authentication required. Run `freehand login` in a terminal first.",
                ));
            }
            state.message = Channel::default();
            state.thought = Channel::default();
            state.usage_before = usage_before;
            state.active = true;
            state.cancelled = false;
            state.status = "error".into();
            state.not_sent = false;
        }
        if text.trim() == "/compact" && images.is_empty() {
            return self.compact_prompt(rid, finish);
        }
        if let Err(exc) = self.ctl.send(&text, images) {
            self.state.lock().unwrap_or_else(|e| e.into_inner()).active = false;
            // control.ControlError reaches the client as -32000 (Server.receive).
            return Err(RpcError::new(-32000, exc.message));
        }
        let conv = Arc::clone(self);
        let finished = std::thread::Builder::new()
            .name("freehand-acp-prompt".into())
            .spawn(move || {
                conv.ctl.join_worker(Duration::from_secs(86400));
                {
                    {
                        let mut done = conv.cancel_done.lock().unwrap_or_else(|e| e.into_inner());
                        while !*done {
                            done = conv
                                .cancel_cvar
                                .wait(done)
                                .unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    let usage_after = UsageTotals::from_meta(&conv.ctl.agent_meta());
                    conv.publish_usage();
                    let (reply, tool_output) = {
                        let mut state = conv.state.lock().unwrap_or_else(|e| e.into_inner());
                        let tool_output = if state.tool.is_some() {
                            Some(state.output.clone())
                        } else {
                            None
                        };
                        let reasons: HashMap<&str, &str> = [
                            ("replied", "end_turn"),
                            ("done", "end_turn"),
                            ("stopped_refusal", "refusal"),
                            ("stopped_max_turns", "max_turn_requests"),
                            ("context_full", "max_tokens"),
                        ]
                        .into_iter()
                        .collect();
                        let reply = if state.not_sent {
                            // -32000 as for the busy check in prompt(): nothing was
                            // recorded, so the client may resend
                            obj(json!({"error": {
                                "code": -32000,
                                "message": "Session is running in another Freehand \
                                            process; the prompt was not sent.",
                            }}))
                        } else if state.cancelled || state.status == "interrupted" {
                            obj(json!({"result": {"stopReason": "cancelled"}}))
                        } else if let Some(reason) = reasons.get(state.status.as_str()) {
                            obj(json!({"result": {
                                "stopReason": reason,
                                "usage": usage_after.since(state.usage_before),
                            }}))
                        } else {
                            obj(json!({"error": {
                                "code": -32603,
                                "message": "The Freehand turn failed or reached a \
                                            usage limit.",
                            }}))
                        };
                        state.active = false;
                        (reply, tool_output)
                    };
                    if let Some(output) = tool_output {
                        conv.tool_update(&output, "failed");
                        conv.state.lock().unwrap_or_else(|e| e.into_inner()).tool = None;
                    }
                    finish(rid, reply);
                }
            })
            .map_err(|e| RpcError::new(-32603, e.to_string()))?;
        *self.finished.lock().unwrap_or_else(|e| e.into_inner()) = Some(finished);
        Ok(())
    }

    fn compact_prompt(
        self: &Arc<Self>,
        rid: Value,
        finish: Arc<dyn Fn(Value, Map<String, Value>) + Send + Sync>,
    ) -> Result<(), RpcError> {
        let completed = match self.ctl.start_compaction() {
            Ok(completed) => completed,
            Err(exc) => {
                self.state.lock().unwrap_or_else(|e| e.into_inner()).active = false;
                return Err(RpcError::new(-32000, exc.message));
            }
        };
        let conv = Arc::clone(self);
        let finished = match std::thread::Builder::new()
            .name("freehand-acp-compact".into())
            .spawn(move || {
                conv.ctl.join_worker(Duration::from_secs(86400));
                {
                    let mut done = conv.cancel_done.lock().unwrap_or_else(|e| e.into_inner());
                    while !*done {
                        done = conv
                            .cancel_cvar
                            .wait(done)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                }
                let result = completed.recv().unwrap_or_else(|_| {
                    Err(control::ControlError::new(
                        "Compaction worker stopped unexpectedly.",
                    ))
                });
                let reply = {
                    let mut state = conv.state.lock().unwrap_or_else(|e| e.into_inner());
                    let reply = if state.cancelled {
                        obj(json!({"result": {"stopReason": "cancelled"}}))
                    } else {
                        match result {
                            Ok(true) => obj(json!({"result": {"stopReason": "end_turn"}})),
                            Ok(false) => {
                                conv.text(
                                    "agent_message_chunk",
                                    "No safe older turn was available to summarize; the transcript was left unchanged.\n",
                                );
                                obj(json!({"result": {"stopReason": "end_turn"}}))
                            }
                            Err(exc) => {
                                conv.text(
                                    "agent_message_chunk",
                                    &format!("Context compaction failed: {}\n", exc.message),
                                );
                                obj(json!({"error": {
                                    "code": -32603,
                                    "message": "Freehand could not compact this session.",
                                }}))
                            }
                        }
                    };
                    state.active = false;
                    reply
                };
                finish(rid, reply);
            }) {
            Ok(finished) => finished,
            Err(exc) => {
                self.ctl.interrupt();
                self.state.lock().unwrap_or_else(|e| e.into_inner()).active = false;
                return Err(RpcError::new(-32603, exc.to_string()));
            }
        };
        *self.finished.lock().unwrap_or_else(|e| e.into_inner()) = Some(finished);
        Ok(())
    }

    fn cancel(&self) {
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.active {
                return;
            }
            state.cancelled = true;
        }
        *self.cancel_done.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.ctl.interrupt();
        self.broker.cancel();
        *self.cancel_done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.cancel_cvar.notify_all();
    }

    fn replay(&self) {
        for event in control::history(self.ctl.dir()) {
            match event.get("type").and_then(Value::as_str) {
                Some(kind @ ("user" | "assistant" | "thought")) => {
                    self.text(
                        match kind {
                            "user" => "user_message_chunk",
                            "assistant" => "agent_message_chunk",
                            _ => "agent_thought_chunk",
                        },
                        event
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                    );
                    if let Some(pictures) = event.get("pictures").and_then(Value::as_array) {
                        for name in pictures {
                            let name = mcp::py_str(Some(name));
                            let path = self.ctl.dir().join("images").join(&name);
                            if let Ok((data, mime)) = self.ctl.image_file(&path.to_string_lossy()) {
                                self.update(obj(json!({
                                    "sessionUpdate": "user_message_chunk",
                                    "content": {
                                        "type": "image", "mimeType": mime,
                                        "data": base64::engine::general_purpose::STANDARD
                                            .encode(data),
                                    },
                                })));
                            }
                        }
                    }
                }
                Some("tool") => {
                    self.start_tool(&event);
                    self.tool_update(
                        event
                            .get("output")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                        if mcp::truthy(event.get("ok")) {
                            "completed"
                        } else {
                            "failed"
                        },
                    );
                    self.state.lock().unwrap_or_else(|e| e.into_inner()).tool = None;
                }
                _ => {}
            }
        }
    }

    fn active(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).active
    }

    fn close(&self) {
        self.cancel();
        self.ctl.set_closed();
        self.ctl.suggestions_cancel();
        self.ctl.stop_tail();
        if let Some(finished) = self
            .finished
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let deadline = Instant::now() + Duration::from_secs(10);
            while !finished.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            if finished.is_finished() {
                let _ = finished.join();
            }
        }
        self.broker.close();
        if let Some(id) = self
            .listener
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            self.ctl.remove_listener(id);
        }
    }
}

fn obj(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

/// Strip the `\\?\` verbatim prefix Windows canonicalize adds, so paths stored in
/// config.json and handed to cmd.exe/PowerShell stay ordinary drive/UNC paths.
fn normalize_windows_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path
}

/// ACP model IDs can carry an effort suffix, while the session config stores the base ID.
fn base_model_id(value: &str) -> Option<String> {
    if value.is_empty() || value.trim() != value || value.chars().any(char::is_control) {
        return None;
    }
    let model = if value.ends_with(']') {
        value
            .rsplit_once('[')
            .map(|(base, _)| base)
            .unwrap_or(value)
    } else {
        value
    };
    (!model.is_empty()).then(|| model.to_string())
}

fn model_context_window(item: &Map<String, Value>) -> Option<i64> {
    [
        "context_window",
        "contextWindow",
        "input_token_limit",
        "context_length",
    ]
    .into_iter()
    .find_map(|key| item.get(key).and_then(Value::as_i64).filter(|n| *n > 0))
    .or_else(|| {
        item.get("limit")
            .and_then(|v| v.get("context"))
            .and_then(Value::as_i64)
            .filter(|n| *n > 0)
    })
}

fn model_reasoning_efforts(item: &Map<String, Value>) -> Option<Vec<String>> {
    let levels = item
        .get("supported_reasoning_levels")
        .and_then(Value::as_array)
        .or_else(|| item.get("reasoning_levels").and_then(Value::as_array));
    if let Some(levels) = levels {
        let efforts: Vec<String> = levels
            .iter()
            .filter_map(|level| {
                level.as_str().map(str::to_string).or_else(|| {
                    level
                        .get("effort")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
            })
            .filter(|effort| crate::modelmetadata::LEVELS.contains(&effort.as_str()))
            .collect();
        return Some(efforts);
    }
    if item.get("reasoning") == Some(&Value::Bool(false)) {
        return Some(Vec::new());
    }
    None
}

fn effort_option(
    config: &Map<String, Value>,
    current: &str,
    advertised: Option<&[String]>,
) -> Option<Value> {
    let efforts: Vec<String> = advertised
        .map(|efforts| efforts.to_vec())
        .unwrap_or_else(|| session::model_efforts(config, Some(current)))
        .into_iter()
        .filter(|effort| effort != "none")
        .collect();
    if efforts.is_empty() {
        return None;
    }
    let configured = config
        .get("reasoning_effort")
        .filter(|value| value.is_string())
        .cloned()
        .unwrap_or_else(|| json!("high"));
    let current_effort = session::fit_effort(&configured, &efforts)
        .as_str()
        .map(str::to_string)?;
    let options: Vec<Value> = efforts
        .iter()
        .map(|effort| {
            let mut chars = effort.chars();
            let name = chars
                .next()
                .map(|first| first.to_uppercase().collect::<String>() + chars.as_str())
                .unwrap_or_default();
            json!({"value": effort, "name": name})
        })
        .collect();
    Some(json!({
        "id": "thinkingEffort",
        "name": "Thinking effort",
        "description": "Controls the reasoning effort used for this session.",
        "category": "thought_level",
        "type": "select",
        "currentValue": current_effort,
        "options": options,
    }))
}

/// Keep the public picker response and its private capabilities together per session.
#[derive(Default)]
struct ModelCatalog {
    response: Map<String, Value>,
    context_window: Option<i64>,
    reasoning_efforts: Option<Vec<String>>,
}

/// Discover selectable models from this session's configured provider, like ACP clients expect.
/// A broken or unavailable models endpoint must not prevent the configured model from appearing
/// or stop a session from opening.
fn models_for(config: &Map<String, Value>) -> ModelCatalog {
    let current = config
        .get("model")
        .and_then(Value::as_str)
        .and_then(base_model_id)
        .unwrap_or_default();
    let mut available: Vec<Map<String, Value>> = Vec::new();
    let mut seen = HashSet::new();
    let mut current_window = session::context_window(&current, None);
    let mut current_efforts = None;
    let base = config
        .get("api_base")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let provider = config
        .get("provider")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .and_then(|name| crate::providers::get_provider(Some(name)).ok());
    if let (Some(base), Some(provider)) = (base, provider) {
        if let Some(token) = crate::providers::key_env(config, provider)
            .and_then(|name| crate::providers::api_key(Some(&name)))
        {
            if let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                if let Ok(data) = runtime.block_on(crate::auth::get_json(
                    &format!("{}/models", base.trim_end_matches('/')),
                    Some(&token),
                    5.0,
                )) {
                    let rows = data
                        .get("models")
                        .and_then(Value::as_array)
                        .or_else(|| data.get("data").and_then(Value::as_array));
                    for item in rows.into_iter().flatten().filter_map(Value::as_object) {
                        if item.get("visibility").is_some_and(|visibility| {
                            !visibility.is_null() && visibility.as_str() != Some("list")
                        }) {
                            continue;
                        }
                        let slug = item
                            .get("slug")
                            .filter(|value| crate::mcp::truthy(Some(value)))
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .and_then(base_model_id);
                        let Some(slug) = slug else { continue };
                        if !seen.insert(slug.clone()) {
                            continue;
                        }
                        if slug == current {
                            current_window = model_context_window(item).or(current_window);
                            current_efforts = model_reasoning_efforts(item);
                        }
                        let name = item
                            .get("display_name")
                            .and_then(Value::as_str)
                            .filter(|value| !value.is_empty())
                            .or_else(|| {
                                item.get("name")
                                    .and_then(Value::as_str)
                                    .filter(|value| !value.is_empty())
                            })
                            .unwrap_or(&slug);
                        if name.contains("【隐藏】") {
                            seen.remove(&slug);
                            continue;
                        }
                        available.push(obj(json!({
                            "modelId": slug, "name": name, "description": slug,
                        })));
                    }
                }
            }
        }
    }
    if !current.is_empty() && seen.insert(current.clone()) {
        available.insert(
            0,
            obj(json!({
                "modelId": current, "name": current, "description": current,
            })),
        );
    }
    let options: Vec<Value> = available
        .iter()
        .map(|item| {
            json!({
                "value": item.get("modelId"),
                "name": item.get("name"),
                "description": item.get("description"),
            })
        })
        .collect();
    let models = json!({
        "availableModels": available,
        "currentModelId": current,
    });
    let mut config_options = Vec::new();
    if !current.is_empty() {
        config_options.push(json!({
            "id": "model",
            "name": "Model",
            "description": "Choose the model used for this session.",
            "category": "model",
            "type": "select",
            "currentValue": current,
            "options": options,
        }));
        if let Some(effort) = effort_option(config, &current, current_efforts.as_deref()) {
            config_options.push(effort);
        }
    }
    ModelCatalog {
        response: obj(json!({"models": models, "configOptions": config_options})),
        context_window: current_window,
        reasoning_efforts: current_efforts,
    }
}

fn canonicalize_path(path: &Path) -> PathBuf {
    normalize_windows_path(std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()))
}

// Tool IDs correlate updates, not credentials. A process-wide sequence also
// distinguishes concurrent sessions and tools started in the same clock tick.
fn next_tool_id() -> String {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let tick = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!(
        "tool-{}-{tick}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

pub struct Server {
    write: WriteFn,
    overrides: Map<String, Value>,
    state: Mutex<ServerState>,
}

struct ServerState {
    initialized: bool,
    sessions: HashMap<String, Arc<Conversation>>,
    pending: HashSet<String>,
}

impl Server {
    pub fn new(
        write: impl Fn(&Map<String, Value>) + Send + Sync + 'static,
        overrides: Map<String, Value>,
    ) -> Arc<Self> {
        Arc::new(Server {
            write: Arc::new(write),
            overrides,
            state: Mutex::new(ServerState {
                initialized: false,
                sessions: HashMap::new(),
                pending: HashSet::new(),
            }),
        })
    }

    fn finish(&self, rid: Value, reply: Map<String, Value>) {
        let mut message = Map::new();
        message.insert("jsonrpc".into(), json!("2.0"));
        message.insert("id".into(), rid.clone());
        message.extend(reply);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (self.write)(&message);
        state.pending.remove(&pending_key(&rid));
    }

    pub fn receive(self: &Arc<Self>, raw: &[u8]) {
        let msg: Map<String, Value> = match std::str::from_utf8(raw)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(text).ok())
        {
            Some(Value::Object(msg)) => msg,
            Some(_) => {
                self.write_error(Value::Null, -32600, "Invalid request");
                return;
            }
            None => {
                self.write_error(Value::Null, -32700, "Parse error");
                return;
            }
        };
        let id_ok = match msg.get("id") {
            None => true,
            Some(Value::Null) | Some(Value::String(_)) => true,
            Some(Value::Number(n)) => n.is_i64() || n.is_u64(),
            Some(_) => false,
        };
        if msg.get("jsonrpc").and_then(Value::as_str) != Some("2.0")
            || !msg.get("method").is_some_and(Value::is_string)
            || !id_ok
        {
            self.write_error(Value::Null, -32600, "Invalid request");
            return;
        }
        let method = msg["method"].as_str().unwrap_or_default().to_string();
        let notification = !msg.contains_key("id");
        let rid = msg.get("id").cloned().unwrap_or(Value::Null);
        if notification && method != "session/cancel" {
            return;
        }
        if !notification {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.pending.insert(pending_key(&rid)) {
                // Do not send a second response bearing the id of the still-running
                // request.
                drop(state);
                self.write_error(Value::Null, -32600, "Duplicate outstanding request id");
                return;
            }
        }
        let reply = (|| -> Map<String, Value> {
            let params = match msg.get("params") {
                None => Map::new(),
                Some(Value::Object(params)) => params.clone(),
                Some(_) => {
                    return error_reply(-32602, "params must be an object.");
                }
            };
            match self.dispatch(&method, &params, rid.clone()) {
                Ok(result) => obj(json!({"result": result})),
                Err(DispatchError::Rpc(exc)) => error_reply(exc.code, &exc.message),
                Err(DispatchError::Value) => {
                    error_reply(-32602, "Invalid session or MCP configuration.")
                }
                Err(DispatchError::Control) => {
                    error_reply(-32000, "Session is busy or unavailable.")
                }
                Err(DispatchError::Other) => {
                    // Client MCP values and provider errors may carry secrets. Protocol
                    // diagnostics must not echo them.
                    error_reply(-32603, "Freehand could not complete the request.")
                }
            }
        })();
        if method == "session/prompt" && reply.get("result").is_some() {
            // The prompt's reply comes from its finish thread.
            return;
        }
        if !notification {
            self.finish(rid, reply);
        }
    }

    fn write_error(&self, rid: Value, code: i64, message: &str) {
        let mut reply = Map::new();
        reply.insert("jsonrpc".into(), json!("2.0"));
        reply.insert("id".into(), rid);
        reply.insert("error".into(), json!({"code": code, "message": message}));
        (self.write)(&reply);
    }

    fn dispatch(
        self: &Arc<Self>,
        method: &str,
        params: &Map<String, Value>,
        rid: Value,
    ) -> Result<Map<String, Value>, DispatchError> {
        if method == "initialize" {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.initialized {
                return Err(RpcError::new(-32600, "Already initialized.").into());
            }
            let version_ok = params
                .get("protocolVersion")
                .and_then(Value::as_i64)
                .is_some_and(|v| v >= 1)
                && params
                    .get("protocolVersion")
                    .is_some_and(|v| v.is_i64() || v.is_u64());
            if !version_ok {
                return Err(
                    RpcError::new(-32602, "protocolVersion must be a positive integer.").into(),
                );
            }
            if let Some(capabilities) = params.get("clientCapabilities") {
                if !capabilities.is_object() {
                    return Err(
                        RpcError::new(-32602, "clientCapabilities must be an object.").into(),
                    );
                }
            }
            state.initialized = true;
            return Ok(obj(json!({
                "protocolVersion": 1,
                "agentInfo": {"name": "freehand", "version": VERSION},
                "agentCapabilities": {
                    "loadSession": true,
                    "promptCapabilities": {"image": true, "embeddedContext": true},
                    "mcpCapabilities": {"http": true, "sse": false},
                },
                "authMethods": [],
            })));
        }
        if !self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .initialized
        {
            return Err(RpcError::new(-32600, "Initialize the connection first.").into());
        }
        if method == "session/new" || method == "session/load" {
            return self.open(params, method == "session/load");
        }
        if method == "session/set_model" || method == "session/set_config_option" {
            let sid = string(params, "sessionId")?;
            let conv = self
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .sessions
                .get(&sid)
                .cloned()
                .ok_or_else(|| {
                    RpcError::new(
                        -32602,
                        "Unknown sessionId; create or load the session first.",
                    )
                })?;
            let (setting, selected_model, selected_effort) = if method == "session/set_model" {
                let selected = params
                    .get("modelId")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                    .or_else(|| params.get("model").and_then(Value::as_str))
                    .and_then(base_model_id)
                    .ok_or_else(|| RpcError::new(-32602, "A valid model id is required."))?;
                ("model", Some(selected), None)
            } else {
                let option = params
                    .get("configId")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                    .or_else(|| params.get("id").and_then(Value::as_str));
                let value = params
                    .get("value")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                    .ok_or_else(|| {
                        RpcError::new(-32602, "A non-empty configuration value is required.")
                    })?;
                match option {
                    Some("model") => (
                        "model",
                        Some(base_model_id(value).ok_or_else(|| {
                            RpcError::new(-32602, "A valid model id is required.")
                        })?),
                        None,
                    ),
                    Some("thinkingEffort" | "reasoning_effort" | "thought_level") => {
                        ("reasoning_effort", None, Some(value.to_string()))
                    }
                    _ => return Err(RpcError::new(-32602, "Unknown configuration option.").into()),
                }
            };
            if conv.active() || conv.ctl.busy() || conv.ctl.locked_elsewhere() {
                return Err(
                    RpcError::new(-32000, "Cannot switch models during an active turn.").into(),
                );
            }
            if let Some(effort) = selected_effort.as_deref() {
                if !conv.supports_reasoning_effort(effort) {
                    return Err(RpcError::new(
                        -32602,
                        "The selected model does not advertise this reasoning effort.",
                    )
                    .into());
                }
            }
            let cached = selected_model
                .as_deref()
                .and_then(|id| conv.models_if_current(id));
            let result = if let Some(response) = cached {
                response
            } else {
                // Explicit ACP clients may supply a model the optional discovery endpoint omits.
                let value = selected_model.or(selected_effort).ok_or_else(|| {
                    RpcError::new(-32602, "A valid configuration value is required.")
                })?;
                conv.ctl
                    .configure(setting, Value::String(value))
                    .map_err(|exc| RpcError::new(-32000, exc.message))?;
                conv.refresh_models()
            };
            if let Some(options) = result.get("configOptions") {
                conv.update(obj(json!({
                    "sessionUpdate": "config_option_update",
                    "configOptions": options,
                })));
            }
            return Ok(result);
        }
        if method != "session/prompt" && method != "session/cancel" {
            return Err(RpcError::new(-32601, "Method not found").into());
        }
        let sid = string(params, "sessionId")?;
        let conv = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sessions
            .get(&sid)
            .cloned();
        let Some(conv) = conv else {
            return Err(RpcError::new(
                -32602,
                "Unknown sessionId; create or load the session first.",
            )
            .into());
        };
        if method == "session/cancel" {
            conv.cancel();
        } else {
            let server = Arc::clone(self);
            let finish: Arc<dyn Fn(Value, Map<String, Value>) + Send + Sync> =
                Arc::new(move |rid, reply| server.finish(rid, reply));
            conv.prompt(rid, params.get("prompt"), finish)
                .map_err(|exc| {
                    if exc.code == -32000
                        && exc.message != "A prompt is already running in this session."
                        && !exc.message.starts_with("Authentication required")
                    {
                        DispatchError::Control
                    } else {
                        DispatchError::Rpc(exc)
                    }
                })?;
        }
        Ok(Map::new())
    }

    fn open(
        self: &Arc<Self>,
        params: &Map<String, Value>,
        load: bool,
    ) -> Result<Map<String, Value>, DispatchError> {
        {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let known = params
                .get("sessionId")
                .and_then(Value::as_str)
                .is_some_and(|sid| state.sessions.contains_key(sid));
            if state.sessions.len() >= 64 && (!load || !known) {
                return Err(RpcError::new(
                    -32001,
                    "Too many open sessions; start another ACP connection.",
                )
                .into());
            }
        }
        let cwd = PathBuf::from(string(params, "cwd")?);
        if !cwd.is_absolute() || !cwd.is_dir() {
            return Err(
                RpcError::new(-32602, "cwd must be an existing absolute directory.").into(),
            );
        }
        let cwd = canonicalize_path(&cwd);
        let specs =
            acp_mcp::validate(params.get("mcpServers"), &cwd).map_err(|_| DispatchError::Value)?;
        let directory = if load {
            let sid = string(params, "sessionId")?;
            if !valid_session_id(&sid) {
                return Err(RpcError::new(-32602, "Invalid sessionId.").into());
            }
            let directory = session::sessions_dir().join(&sid);
            if directory.is_symlink() || !directory.join("config.json").is_file() {
                return Err(RpcError::new(-32602, "Session not found.").into());
            }
            let config: Map<String, Value> = std::fs::read_to_string(directory.join("config.json"))
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .and_then(|v| v.as_object().cloned())
                .ok_or(DispatchError::Other)?;
            let workdir = config
                .get("workdir")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let workdir = canonicalize_path(Path::new(workdir));
            if workdir != cwd {
                return Err(RpcError::new(
                    -32602,
                    "cwd does not match the saved session directory.",
                )
                .into());
            }
            let old = self
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .sessions
                .get(&sid)
                .cloned();
            if let Some(old) = old {
                if old.active() {
                    return Err(RpcError::new(
                        -32000,
                        "Cannot load a session while a prompt is running.",
                    )
                    .into());
                }
                old.close();
                self.state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .sessions
                    .remove(&sid);
            }
            directory
        } else {
            let mut overrides = self.overrides.clone();
            if let Some(requested) = params
                .get("model")
                .and_then(Value::as_str)
                .filter(|model| !model.is_empty())
                .or_else(|| {
                    params
                        .get("modelId")
                        .and_then(Value::as_str)
                        .filter(|model| !model.is_empty())
                })
                .and_then(base_model_id)
            {
                overrides.insert("model".into(), json!(requested));
            }
            session::create(Some(&cwd), true, Some(&overrides), true, None, false)
                .map_err(|_| DispatchError::Other)?
        };
        let broker = Arc::new(
            acp_mcp::Broker::new(&directory, specs).map_err(|e| match e {
                acp_mcp::BrokerError::Value(_) => DispatchError::Value,
                acp_mcp::BrokerError::Other(_) => DispatchError::Other,
            })?,
        );
        let opened = (|| -> Result<Arc<Conversation>, DispatchError> {
            let ctl =
                Arc::new(Controller::new(&directory, &cwd).map_err(|_| DispatchError::Other)?);
            if load {
                let mut run_overrides = Map::new();
                for key in ["model", "modelId", "reasoning_effort", "thinkingEffort"] {
                    if let Some(value) = params.get(key).and_then(Value::as_str) {
                        let target = match key {
                            "modelId" => "model",
                            "thinkingEffort" => "reasoning_effort",
                            _ => key,
                        };
                        if !value.is_empty() {
                            run_overrides.insert(target.into(), json!(value));
                        }
                    }
                }
                if !run_overrides.is_empty() {
                    ctl.apply_run_overrides(&run_overrides)
                        .map_err(|_| DispatchError::Other)?;
                }
            }
            if ctl.locked_elsewhere() {
                ctl.set_closed();
                ctl.suggestions_cancel();
                return Err(RpcError::new(
                    -32000,
                    "Session is running in another Freehand process.",
                )
                .into());
            }
            let known = acp_mcp::servers(&session::load_settings(), &directory)
                .map_err(|_| DispatchError::Other)?;
            let _names: Vec<String> = known
                .iter()
                .filter(|(_, spec)| !mcp::truthy(spec.get("_acp_removed")))
                .map(|(name, _)| name.clone())
                .collect();
            let native_names = broker.names();
            let native_broker = Arc::clone(&broker);
            let handler: agent::NativeMcpHandler = Arc::new(move |method, args| {
                let server = args
                    .get("server")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "MCP server is required".to_string())?;
                match method {
                    "mcp_tools" => {
                        let tools = native_broker
                            .tools(server)
                            .map_err(|_| "MCP tools/list failed".to_string())?;
                        serde_json::to_string(&tools)
                            .map_err(|_| "MCP response encoding failed".to_string())
                    }
                    "mcp_call" => {
                        let tool = args
                            .get("tool")
                            .and_then(Value::as_str)
                            .ok_or_else(|| "MCP tool is required".to_string())?;
                        let arguments = args
                            .get("arguments")
                            .and_then(Value::as_object)
                            .ok_or_else(|| "MCP arguments must be an object".to_string())?;
                        let result = native_broker
                            .call(server, tool, arguments)
                            .map_err(|_| "MCP tool call failed".to_string())?;
                        let text = mcp::result_text(&result, None);
                        Ok(text.chars().take(24_000).collect())
                    }
                    _ => Err("Unknown native MCP operation".to_string()),
                }
            });
            ctl.set_native_mcp(native_names.clone(), handler);
            if load && !ctl.fresh() {
                ctl.set_mcp_refresh(format!(
                    "<context>\nMCP connections have been refreshed for this session. \
                     The current server list replaces the earlier list.\n{}\n</context>",
                    if native_names.is_empty() {
                        "No MCP servers.".to_string()
                    } else {
                        mcp::native_note(&native_names)
                    }
                ));
            }
            let conv = Conversation::new(ctl, Arc::clone(&broker), Arc::clone(&self.write));
            if load {
                conv.replay();
            }
            Ok(conv)
        })();
        let conv = match opened {
            Ok(conv) => conv,
            Err(e) => {
                broker.close();
                return Err(e);
            }
        };
        let sid = directory
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut result = conv.refresh_models();
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sessions
            .insert(sid.clone(), Arc::clone(&conv));
        if load {
            conv.publish_usage();
        }
        if !load {
            result.insert("sessionId".into(), json!(sid));
        }
        Ok(result)
    }

    pub fn close(&self) {
        let sessions: Vec<Arc<Conversation>> = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sessions
            .values()
            .cloned()
            .collect();
        for conv in &sessions {
            conv.cancel();
        }
        for conv in &sessions {
            conv.close();
        }
    }

    #[cfg(test)]
    fn session_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sessions
            .len()
    }
}

enum DispatchError {
    Rpc(RpcError),
    Value,
    Control,
    Other,
}

impl From<RpcError> for DispatchError {
    fn from(exc: RpcError) -> Self {
        DispatchError::Rpc(exc)
    }
}

fn error_reply(code: i64, message: &str) -> Map<String, Value> {
    obj(json!({"error": {"code": code, "message": message}}))
}

fn pending_key(rid: &Value) -> String {
    // Python set membership: 1 and "1" differ, 1 and True collide (bool ids are rejected
    // before this), null is its own.
    match rid {
        Value::Null => "null".into(),
        Value::String(s) => format!("s:{s}"),
        Value::Number(n) => format!("n:{n}"),
        other => format!("j:{other}"),
    }
}

fn valid_session_id(sid: &str) -> bool {
    let bytes = sid.as_bytes();
    !bytes.is_empty()
        && bytes[0].is_ascii_alphanumeric()
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// Bounded output: memory stays bounded however slowly the client reads, and a client
/// that stops reading holds up a sender (and with it a cancellation) for at most
/// STALL_S, after which it counts as gone.
pub struct Stdio {
    queue: std::sync::mpsc::SyncSender<Vec<u8>>,
    stopped: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Stdio {
    pub const STALL_S: f64 = 5.0; // how long the client may leave one message unread before it counts as gone

    pub fn new() -> Self {
        Self::with_stall(Self::STALL_S)
    }

    fn with_stall(stall_s: f64) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(128);
        let stopped = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let thread = {
            let stopped = Arc::clone(&stopped);
            let done = Arc::clone(&done);
            std::thread::Builder::new()
                .name("freehand-acp-stdout".into())
                .spawn(move || write_loop(rx, stopped, done, stall_s))
                .expect("spawn acp stdout writer")
        };
        Stdio {
            queue: tx,
            stopped,
            done,
            thread: Mutex::new(Some(thread)),
        }
    }

    pub fn send(&self, msg: &Map<String, Value>) {
        if self.stopped.load(Ordering::SeqCst) {
            return;
        }
        let data = format!(
            "{}\n",
            mcp::py_json_dumps(&Value::Object(msg.clone()), false, false)
        )
        .into_bytes();
        // A burst, such as the replay of a long session on session/load, outruns the
        // writer even while the client reads: wait for room. write_loop decides when the
        // client has stopped reading, and sets stopped then.
        let mut data = data;
        while !self.stopped.load(Ordering::SeqCst) {
            match self.queue.try_send(data) {
                Ok(()) => return,
                Err(std::sync::mpsc::TrySendError::Full(returned)) => {
                    data = returned;
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(std::sync::mpsc::TrySendError::Disconnected(_)) => return,
            }
        }
    }

    fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    fn finish(&self) {
        self.done.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let deadline = Instant::now() + Duration::from_secs(6);
            while !thread.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            if thread.is_finished() {
                let _ = thread.join();
            }
        }
    }
}

impl Default for Stdio {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(unix)]
fn write_loop(
    rx: std::sync::mpsc::Receiver<Vec<u8>>,
    stopped: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    stall_s: f64,
) {
    use std::os::unix::io::AsRawFd;
    let stdout = std::io::stdout();
    let fd = stdout.as_raw_fd();
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags >= 0 {
        unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
    }
    'outer: while !stopped.load(Ordering::SeqCst) {
        let data = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(data) => data,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if done.load(Ordering::SeqCst) {
                    break;
                }
                continue;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let mut rest: &[u8] = &data;
        let deadline = Instant::now() + Duration::from_secs_f64(stall_s);
        while !rest.is_empty() && !stopped.load(Ordering::SeqCst) {
            if Instant::now() > deadline {
                stopped.store(true, Ordering::SeqCst);
                break 'outer;
            }
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLOUT,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 100) };
            if ready > 0 && pfd.revents & libc::POLLOUT != 0 {
                let written =
                    unsafe { libc::write(fd, rest.as_ptr() as *const libc::c_void, rest.len()) };
                if written > 0 {
                    rest = &rest[written as usize..];
                } else if written < 0 {
                    let error = std::io::Error::last_os_error();
                    if error.kind() != std::io::ErrorKind::WouldBlock {
                        break 'outer;
                    }
                }
            } else if ready > 0 && pfd.revents & (libc::POLLERR | libc::POLLHUP) != 0 {
                break 'outer;
            }
        }
    }
    // however the writer ends, no sender is left waiting for room
    stopped.store(true, Ordering::SeqCst);
}

#[cfg(not(unix))]
fn write_loop(
    rx: std::sync::mpsc::Receiver<Vec<u8>>,
    stopped: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    _stall_s: f64,
) {
    use std::io::Write;
    let mut stdout = std::io::stdout().lock();
    while !stopped.load(Ordering::SeqCst) {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(data) => {
                if stdout
                    .write_all(&data)
                    .and_then(|()| stdout.flush())
                    .is_err()
                {
                    break;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if done.load(Ordering::SeqCst) {
                    break;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    stopped.store(true, Ordering::SeqCst);
}

pub fn run(overrides: Map<String, Value>) -> i32 {
    let wire = Arc::new(Stdio::new());
    let server = {
        let wire = Arc::clone(&wire);
        Server::new(move |msg| wire.send(msg), overrides)
    };
    let mut buffer: Vec<u8> = Vec::new();
    let mut failure: Option<RpcError> = None;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let stdin = std::io::stdin();
        let fd = stdin.as_raw_fd();
        let mut chunk = [0u8; 65536];
        'read: while !wire.stopped() {
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 100) };
            if ready <= 0 {
                continue;
            }
            let n = unsafe { libc::read(fd, chunk.as_mut_ptr() as *mut libc::c_void, chunk.len()) };
            if n <= 0 {
                break;
            }
            buffer.extend_from_slice(&chunk[..n as usize]);
            while let Some(at) = buffer.iter().position(|b| *b == b'\n') {
                let raw: Vec<u8> = buffer.drain(..=at).collect();
                let raw = &raw[..raw.len() - 1];
                if raw.len() > MAX_BYTES {
                    failure = Some(RpcError::new(-32600, "ACP message exceeds 16 MiB."));
                    break 'read;
                }
                server.receive(raw);
            }
            if buffer.len() > MAX_BYTES {
                failure = Some(RpcError::new(-32600, "ACP message exceeds 16 MiB."));
                break;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let stdin = std::io::stdin();
        let mut input = stdin.lock();
        let mut chunk = [0u8; 65536];
        'read: while !wire.stopped() {
            match input.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => buffer.extend_from_slice(&chunk[..n]),
            }
            while let Some(at) = buffer.iter().position(|b| *b == b'\n') {
                let raw: Vec<u8> = buffer.drain(..=at).collect();
                let raw = &raw[..raw.len() - 1];
                if raw.len() > MAX_BYTES {
                    failure = Some(RpcError::new(-32600, "ACP message exceeds 16 MiB."));
                    break 'read;
                }
                server.receive(raw);
            }
            if buffer.len() > MAX_BYTES {
                failure = Some(RpcError::new(-32600, "ACP message exceeds 16 MiB."));
                break;
            }
        }
    }
    if let Some(exc) = failure {
        let mut message = Map::new();
        message.insert("jsonrpc".into(), json!("2.0"));
        message.insert("id".into(), Value::Null);
        message.insert(
            "error".into(),
            json!({"code": exc.code, "message": exc.message}),
        );
        wire.send(&message);
    }
    server.close();
    drop(server);
    wire.finish();
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::path::Path;
    use std::sync::atomic::AtomicUsize;

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn temp_root(tag: &str) -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "freehand-acp-test-{}-{tag}-{n}",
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

    /// A scripted Responses API, as tests/fakes.py: each entry is the output items for
    /// one request, streamed as SSE with the reasoning item first.
    struct FakeResponses {
        url: String,
        requests: Arc<Mutex<Vec<Value>>>,
        model_requests: Arc<AtomicUsize>,
        model_status: Arc<AtomicUsize>,
    }

    fn say(text: &str) -> Value {
        json!({"type": "message", "id": "msg1", "role": "assistant",
               "status": "completed",
               "content": [{"type": "output_text", "text": text}]})
    }

    fn call(name: &str, k: i64, args: Value) -> Value {
        json!({"type": "function_call", "id": format!("fc_{name}_{k}"),
               "call_id": format!("call_{name}_{k}"), "name": name,
               "arguments": args.to_string()})
    }

    impl FakeResponses {
        fn new(script: Vec<Vec<Value>>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let requests: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
            let model_requests = Arc::new(AtomicUsize::new(0));
            let model_status = Arc::new(AtomicUsize::new(200));
            let script = Arc::new(Mutex::new(std::collections::VecDeque::from(script)));
            {
                let requests = Arc::clone(&requests);
                let model_requests = Arc::clone(&model_requests);
                let model_status = Arc::clone(&model_status);
                std::thread::spawn(move || {
                    for stream in listener.incoming() {
                        let Ok(mut stream) = stream else { break };
                        let requests = Arc::clone(&requests);
                        let model_requests = Arc::clone(&model_requests);
                        let model_status = Arc::clone(&model_status);
                        let script = Arc::clone(&script);
                        std::thread::spawn(move || {
                            let mut reader = BufReader::new(stream.try_clone().unwrap());
                            let mut request_line = String::new();
                            let _ = reader.read_line(&mut request_line);
                            let path = request_line.split_whitespace().nth(1).unwrap_or_default();
                            let mut length = 0usize;
                            let mut authorized = false;
                            loop {
                                let mut line = String::new();
                                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                                    break;
                                }
                                if let Some((name, value)) = line.split_once(':') {
                                    if name.trim().eq_ignore_ascii_case("content-length") {
                                        length = value.trim().parse().unwrap_or(0);
                                    }
                                    if name.trim().eq_ignore_ascii_case("authorization")
                                        && value.trim() == "Bearer offline-test"
                                    {
                                        authorized = true;
                                    }
                                }
                            }
                            if path.ends_with("/models") {
                                model_requests.fetch_add(1, Ordering::SeqCst);
                                let status = if authorized {
                                    model_status.load(Ordering::SeqCst)
                                } else {
                                    401
                                };
                                let payload = if status == 200 {
                                    json!({"data": [
                                        {"id": "fixture/current", "name": "fixture/current", "context_window": 150000},
                                        {"id": "fixture/two", "name": "Second"},
                                        {"id": "fixture/two[low]", "name": "Duplicate"},
                                        {"id": "fixture/hidden", "visibility": "hidden"},
                                        {"id": "fixture/hidden-label", "name": "【隐藏】hidden"},
                                        {"id": "fixture/one", "name": "First",
                                         "reasoning_levels": ["low", "medium", "high"]},
                                        {"id": "", "name": "Empty"},
                                        "not a model",
                                    ]})
                                } else {
                                    json!({"error": "synthetic provider failure"})
                                };
                                let body = payload.to_string();
                                let _ = write!(
                                    stream,
                                    "HTTP/1.1 {status} Fixture\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                    body.len(),
                                );
                                return;
                            }
                            let mut body = vec![0u8; length];
                            let _ = reader.read_exact(&mut body);
                            let request: Value =
                                serde_json::from_slice(&body).unwrap_or(Value::Null);
                            let k = {
                                let mut requests = requests.lock().unwrap();
                                requests.push(request);
                                requests.len() - 1
                            };
                            let output = script
                                .lock()
                                .unwrap()
                                .pop_front()
                                .unwrap_or_else(|| vec![say("script exhausted")]);
                            let mut items = vec![json!({
                                "type": "reasoning", "id": format!("rs{k}"),
                                "summary": [{"type": "summary_text", "text": format!("Synthetic public thought {k}.")}],
                                "encrypted_content": format!("enc{k}"),
                            })];
                            items.extend(output);
                            let resp = json!({
                                "id": format!("resp{k}"), "status": "completed",
                                "model": "fake", "output": items,
                                "usage": {"input_tokens": 1000 + k,
                                          "input_tokens_details": {"cached_tokens": 900},
                                          "output_tokens": 50,
                                          "output_tokens_details": {"reasoning_tokens": 20}},
                            });
                            let mut events = vec![json!({
                                "type": "response.created",
                                "response": {"id": resp["id"], "status": "in_progress",
                                             "output": []},
                            })];
                            for (i, item) in items.iter().enumerate() {
                                let mut added = item.clone();
                                added["status"] = json!("in_progress");
                                events.push(json!({
                                    "type": "response.output_item.added",
                                    "output_index": i, "item": added,
                                }));
                                if item["type"] == json!("message") {
                                    for part in item["content"].as_array().unwrap() {
                                        events.push(json!({
                                            "type": "response.output_text.delta",
                                            "output_index": i,
                                            "delta": part["text"],
                                        }));
                                    }
                                } else if item["type"] == json!("reasoning") {
                                    for part in item["summary"].as_array().unwrap() {
                                        events.push(json!({
                                            "type": "response.reasoning_summary_text.delta",
                                            "output_index": i,
                                            "summary_index": 0,
                                            "delta": part["text"],
                                        }));
                                        events.push(json!({
                                            "type": "response.reasoning_summary_part.done",
                                            "output_index": i,
                                            "summary_index": 0,
                                        }));
                                    }
                                }
                                events.push(json!({
                                    "type": "response.output_item.done",
                                    "output_index": i, "item": item,
                                }));
                            }
                            let mut completed = resp.clone();
                            completed["output"] = json!([]);
                            events.push(json!({
                                "type": "response.completed", "response": completed,
                            }));
                            let _ = stream.write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                            );
                            for event in events {
                                let _ = stream.write_all(
                                    format!(
                                        "event: {}\ndata: {event}\n\n",
                                        event["type"].as_str().unwrap_or_default()
                                    )
                                    .as_bytes(),
                                );
                            }
                            let _ = stream.flush();
                        });
                    }
                });
            }
            FakeResponses {
                url: format!("http://127.0.0.1:{port}"),
                requests,
                model_requests,
                model_status,
            }
        }

        fn configure_models(&self) {
            std::env::set_var("ACP_TEST_KEY", "offline-test");
            session::write_settings(
                &json!({
                    "api_base": format!("{}/v1", self.url), "provider": "openai-responses",
                    "api_key_env": "ACP_TEST_KEY", "model": "fixture/current",
                    "session_titles": "off",
                })
                .as_object()
                .unwrap()
                .clone(),
            )
            .unwrap();
        }

        fn configure(&self) {
            self.model_status.store(503, Ordering::SeqCst);
            std::env::set_var("ACP_TEST_KEY", "offline-test");
            session::write_settings(
                &json!({
                    "api_base": self.url, "provider": "openai-responses",
                    "api_key_env": "ACP_TEST_KEY", "model": "offline",
                    "session_titles": "off",
                })
                .as_object()
                .unwrap()
                .clone(),
            )
            .unwrap();
        }
    }

    struct Peer {
        server: Arc<Server>,
        out: Arc<Mutex<Vec<Map<String, Value>>>>,
        n: i64,
    }

    impl Peer {
        fn new() -> Self {
            let out: Arc<Mutex<Vec<Map<String, Value>>>> = Arc::new(Mutex::new(Vec::new()));
            let server = {
                let out = Arc::clone(&out);
                Server::new(move |msg| out.lock().unwrap().push(msg.clone()), Map::new())
            };
            Peer { server, out, n: 0 }
        }

        fn send(&mut self, method: &str, params: Value) -> i64 {
            self.n += 1;
            let msg = json!({"jsonrpc": "2.0", "id": self.n, "method": method,
                             "params": params});
            self.server.receive(msg.to_string().as_bytes());
            self.n
        }

        fn notify(&mut self, method: &str, params: Value) {
            let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
            self.server.receive(msg.to_string().as_bytes());
        }

        fn response(&self, rid: i64) -> Map<String, Value> {
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                if let Some(msg) = self
                    .out
                    .lock()
                    .unwrap()
                    .iter()
                    .find(|m| m.get("id") == Some(&json!(rid)))
                {
                    return msg.clone();
                }
                assert!(Instant::now() < deadline, "ACP response did not arrive");
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        fn request(&mut self, method: &str, params: Value) -> Value {
            let rid = self.send(method, params);
            let msg = self.response(rid);
            assert!(msg.get("error").is_none(), "{msg:?}");
            msg["result"].clone()
        }

        fn initialize(&mut self) -> Value {
            self.request(
                "initialize",
                json!({"protocolVersion": 1, "clientCapabilities": {}}),
            )
        }

        fn new_session(&mut self, cwd: &Path, servers: Value) -> String {
            self.request(
                "session/new",
                json!({"cwd": cwd.to_string_lossy(), "mcpServers": servers}),
            )["sessionId"]
                .as_str()
                .unwrap()
                .to_string()
        }

        fn prompt(&mut self, sid: &str, text: &str) -> i64 {
            self.send(
                "session/prompt",
                json!({"sessionId": sid,
                       "prompt": [{"type": "text", "text": text}]}),
            )
        }

        fn complete(&mut self, sid: &str, text: &str) -> Map<String, Value> {
            let rid = self.prompt(sid, text);
            self.response(rid)
        }

        fn attempt(&mut self, method: &str, params: Value) -> Map<String, Value> {
            let rid = self.send(method, params);
            self.response(rid)
        }

        fn updates(&self, kind: &str) -> Vec<Value> {
            self.out
                .lock()
                .unwrap()
                .iter()
                .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/update"))
                .map(|m| m["params"]["update"].clone())
                .filter(|u| u["sessionUpdate"] == json!(kind))
                .collect()
        }

        fn close(&self) {
            self.server.close();
        }
    }

    #[test]
    fn distinct_tool_ids_and_stream_boundaries() {
        let ids: HashSet<_> = (0..128).map(|_| next_tool_id()).collect();
        assert_eq!(ids.len(), 128);
        let mut channel = Channel::default();
        channel.boundary();
        assert_eq!(channel.prefix("A"), "");
        channel.boundary();
        channel.boundary();
        assert_eq!(channel.prefix(""), "");
        assert_eq!(channel.prefix("B"), "\n\n");
        assert_eq!(channel.prefix("C"), "");
    }

    #[test]
    fn initialize_validation_and_session_new() {
        let (root, _guard) = home_root("init");
        let mut peer = Peer::new();
        let early = {
            let rid = peer.send(
                "session/new",
                json!({"cwd": root.to_string_lossy(), "mcpServers": []}),
            );
            peer.response(rid)
        };
        assert_eq!(early["error"]["code"], json!(-32600));
        let hello = peer.initialize();
        assert_eq!(hello["protocolVersion"], json!(1));
        assert_eq!(hello["agentCapabilities"]["loadSession"], json!(true));
        assert_eq!(
            hello["agentCapabilities"]["mcpCapabilities"],
            json!({"http": true, "sse": false})
        );
        let unknown = {
            let rid = peer.send("not/a/method", json!({}));
            peer.response(rid)
        };
        assert_eq!(unknown["error"]["code"], json!(-32601));
        for params in [
            json!({"cwd": ".", "mcpServers": []}),
            json!({"cwd": root.to_string_lossy(), "mcpServers": [{}]}),
        ] {
            let reply = {
                let rid = peer.send("session/new", params);
                peer.response(rid)
            };
            assert_eq!(reply["error"]["code"], json!(-32602));
        }
        let sid = peer.new_session(&root, json!([]));
        let config: Value = serde_json::from_str(
            &std::fs::read_to_string(session::sessions_dir().join(&sid).join("config.json"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(config["project_instructions"], json!(false));
        peer.close();
    }

    #[test]
    fn prompt_bash_stream_and_reload() {
        let (root, _guard) = home_root("prompt");
        let command = if cfg!(windows) {
            "echo acp-demo > result.txt & type result.txt"
        } else {
            "printf acp-demo > result.txt; printf running"
        };
        let srv = FakeResponses::new(vec![
            vec![call("bash", 1, json!({"command": command}))],
            vec![say("Paragraph one.\n\nParagraph two.")],
            vec![say("Resumed")],
        ]);
        srv.configure();
        let mut peer = Peer::new();
        peer.initialize();
        let sid = peer.new_session(&root, json!([]));
        assert!(srv.model_requests.load(Ordering::SeqCst) > 0);
        let reply = {
            let rid = peer.prompt(&sid, "write a file");
            peer.response(rid)
        };
        assert_eq!(reply["result"]["stopReason"], json!("end_turn"));
        assert_eq!(
            std::fs::read_to_string(root.join("result.txt"))
                .unwrap()
                .trim(),
            "acp-demo"
        );
        let chunks: String = peer
            .updates("agent_message_chunk")
            .iter()
            .filter_map(|u| u["content"]["text"].as_str())
            .collect();
        assert!(
            chunks.contains("Paragraph one.\n\nParagraph two."),
            "ACP flattened distinct provider paragraphs: {chunks:?}"
        );
        let thoughts: String = peer
            .updates("agent_thought_chunk")
            .iter()
            .filter_map(|u| u["content"]["text"].as_str())
            .collect();
        assert!(
            thoughts.contains("Synthetic public thought 0."),
            "first model call thought missing: {thoughts:?}"
        );
        assert!(
            thoughts.contains("Synthetic public thought 1."),
            "post-tool model call thought missing: {thoughts:?}"
        );
        let starts = peer.updates("tool_call");
        let ends = peer.updates("tool_call_update");
        assert_eq!(starts[0]["kind"], json!("execute"));
        assert_eq!(ends.last().unwrap()["toolCallId"], starts[0]["toolCallId"]);
        assert_eq!(ends.last().unwrap()["status"], json!("completed"));
        peer.close();

        let mut resumed = Peer::new();
        resumed.initialize();
        resumed.request(
            "session/load",
            json!({"sessionId": sid, "cwd": root.to_string_lossy(), "mcpServers": []}),
        );
        assert!(!resumed.updates("user_message_chunk").is_empty());
        assert!(!resumed.updates("tool_call").is_empty());
        assert_eq!(srv.requests.lock().unwrap().len(), 2);
        let reply = {
            let rid = resumed.prompt(&sid, "continue");
            resumed.response(rid)
        };
        assert_eq!(reply["result"]["stopReason"], json!("end_turn"));
        assert_eq!(srv.requests.lock().unwrap().len(), 3);
        resumed.close();
    }

    #[cfg(unix)]
    #[test]
    fn cancel_running_command_and_continue() {
        let (root, _guard) = home_root("cancel");
        let command = "echo $$ > command.pid; printf started; sleep 20; touch should-not-exist";
        let srv = FakeResponses::new(vec![
            vec![call("bash", 1, json!({"command": command}))],
            vec![say("Again")],
        ]);
        srv.configure();
        let mut peer = Peer::new();
        peer.initialize();
        let sid = peer.new_session(&root, json!([]));
        let rid = peer.prompt(&sid, "wait");
        let deadline = Instant::now() + Duration::from_secs(15);
        while peer.updates("tool_call").is_empty() {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(20));
        }
        while !peer
            .updates("tool_call_update")
            .iter()
            .any(|u| u["content"][0]["content"]["text"] == json!("started"))
        {
            assert!(Instant::now() < deadline, "tool output did not arrive");
            std::thread::sleep(Duration::from_millis(20));
        }
        let pid: i32 = std::fs::read_to_string(root.join("command.pid"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert_eq!(unsafe { libc::kill(pid, 0) }, 0);
        let busy = {
            let rid = peer.prompt(&sid, "must not steer");
            peer.response(rid)
        };
        assert!(busy.get("error").is_some(), "{busy:?}");
        peer.notify("session/cancel", json!({"sessionId": sid}));
        let reply = peer.response(rid);
        assert_eq!(reply["result"], json!({"stopReason": "cancelled"}));
        assert_ne!(unsafe { libc::kill(pid, 0) }, 0);
        assert!(!root.join("should-not-exist").exists());
        let reply = {
            let rid = peer.prompt(&sid, "continue");
            peer.response(rid)
        };
        assert_eq!(reply["result"]["stopReason"], json!("end_turn"));
        peer.close();
    }

    #[cfg(windows)]
    #[test]
    fn cancel_running_cmd_on_windows_and_continue() {
        let (root, _guard) = home_root("cancel-win");
        let command = "echo started& ping -n 30 127.0.0.1 >nul & echo bad>should-not-exist.txt";
        let srv = FakeResponses::new(vec![
            vec![call("bash", 1, json!({"command": command}))],
            vec![say("Again")],
        ]);
        srv.configure();
        let mut peer = Peer::new();
        peer.initialize();
        let sid = peer.new_session(&root, json!([]));
        let rid = peer.prompt(&sid, "wait");
        let deadline = Instant::now() + Duration::from_secs(15);
        while !peer
            .updates("tool_call_update")
            .iter()
            .any(|u| u["content"][0]["content"]["text"].as_str().map(str::trim) == Some("started"))
        {
            assert!(Instant::now() < deadline, "tool output did not arrive");
            std::thread::sleep(Duration::from_millis(20));
        }
        peer.notify("session/cancel", json!({"sessionId": sid}));
        let reply = peer.response(rid);
        assert_eq!(reply["result"], json!({"stopReason": "cancelled"}));
        std::thread::sleep(Duration::from_millis(300));
        assert!(!root.join("should-not-exist.txt").exists());
        let reply = {
            let rid = peer.prompt(&sid, "continue");
            peer.response(rid)
        };
        assert_eq!(reply["result"]["stopReason"], json!("end_turn"));
        peer.close();
    }

    #[cfg(windows)]
    #[test]
    fn prompt_bash_windows_defaults_to_cmd() {
        let (root, _guard) = home_root("prompt-win");
        let srv = FakeResponses::new(vec![
            vec![call(
                "bash",
                1,
                json!({"command": "echo hello>hello.txt & type hello.txt"}),
            )],
            vec![say("Done")],
        ]);
        srv.configure();
        let mut peer = Peer::new();
        peer.initialize();
        let sid = peer.new_session(&root, json!([]));
        let reply = {
            let rid = peer.prompt(&sid, "write a file");
            peer.response(rid)
        };
        assert_eq!(reply["result"]["stopReason"], json!("end_turn"));
        assert_eq!(
            std::fs::read_to_string(root.join("hello.txt"))
                .unwrap()
                .trim(),
            "hello"
        );
        let ends = peer.updates("tool_call_update");
        assert_eq!(ends.last().unwrap()["status"], json!("completed"));
        peer.close();
    }

    #[test]
    fn image_and_embedded_context_survive_reload() {
        let (root, _guard) = home_root("image");
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
        let srv = FakeResponses::new(vec![vec![say("Saw context")]]);
        srv.configure();
        let mut peer = Peer::new();
        peer.initialize();
        let sid = peer.new_session(&root, json!([]));
        peer.request(
            "session/prompt",
            json!({"sessionId": sid, "prompt": [
                {"type": "image", "mimeType": "image/png", "data": png},
                {"type": "resource",
                 "resource": {"uri": "file:///demo.py", "text": "print('demo')"}},
                {"type": "resource_link", "uri": "file:///reference.md",
                 "name": "reference"},
            ]}),
        );
        {
            let requests = srv.requests.lock().unwrap();
            let parts = requests[0]["input"][0]["content"].as_array().unwrap();
            assert!(parts.iter().any(|p| p["type"] == json!("input_image")));
            let text = parts[0]["text"].as_str().unwrap();
            assert!(text.contains("print('demo')"), "{text}");
            assert!(text.contains("file:///reference.md"), "{text}");
        }
        peer.close();
        let mut peer = Peer::new();
        peer.initialize();
        peer.request(
            "session/load",
            json!({"sessionId": sid, "cwd": root.to_string_lossy(), "mcpServers": []}),
        );
        assert!(peer
            .updates("user_message_chunk")
            .iter()
            .any(|u| u["content"]["data"] == json!(png)));
        peer.close();
    }

    #[test]
    fn prompt_rejects_bad_content_and_load_rejects_traversal() {
        let (root, _guard) = home_root("bad");
        let mut peer = Peer::new();
        peer.initialize();
        let sid = peer.new_session(&root, json!([]));
        for blocks in [
            json!([]),
            json!([{"type": "audio", "data": "AA==", "mimeType": "audio/wav"}]),
            json!([{"type": "image", "data": "not base64", "mimeType": "image/png"}]),
            json!([{"type": "text", "text": 1}]),
            json!([{"type": "resource", "resource": {}}]),
        ] {
            let reply = {
                let rid = peer.send(
                    "session/prompt",
                    json!({"sessionId": sid, "prompt": blocks}),
                );
                peer.response(rid)
            };
            assert_eq!(reply["error"]["code"], json!(-32602), "{reply:?}");
        }
        for bad in ["../elsewhere", "..", "/tmp", "not-found"] {
            let reply = {
                let rid = peer.send(
                    "session/load",
                    json!({"sessionId": bad, "cwd": root.to_string_lossy(),
                       "mcpServers": []}),
                );
                peer.response(rid)
            };
            assert_eq!(reply["error"]["code"], json!(-32602), "{bad}");
        }
        let reply = {
            let rid = peer.send(
                "session/load",
                json!({"sessionId": sid, "cwd": "/tmp", "mcpServers": []}),
            );
            peer.response(rid)
        };
        assert_eq!(reply["error"]["code"], json!(-32602));
        let reply = {
            let rid = peer.prompt(&sid, "no credentials");
            peer.response(rid)
        };
        assert_eq!(reply["error"]["code"], json!(-32000));
        peer.close();
    }

    #[test]
    fn bad_json_notifications_and_duplicate_ids() {
        let (root, _guard) = home_root("frames");
        let _ = root;
        let mut peer = Peer::new();
        peer.server.receive(b"{bad json}");
        peer.server.receive(b"[]");
        {
            let out = peer.out.lock().unwrap();
            assert_eq!(out[0]["error"]["code"], json!(-32700));
            assert_eq!(out[0]["id"], Value::Null);
            assert_eq!(out[1]["error"]["code"], json!(-32600));
            assert_eq!(out[1]["id"], Value::Null);
        }
        peer.initialize();
        peer.notify("unknown/notification", json!({}));
        peer.notify("session/cancel", json!({"sessionId": "not-found"}));
        let before = peer.out.lock().unwrap().len();
        let reply = {
            let rid = peer.send("unknown/request", json!({}));
            peer.response(rid)
        };
        assert_eq!(reply["error"]["code"], json!(-32601));
        assert_eq!(peer.out.lock().unwrap().len(), before + 1);
        peer.close();
    }

    #[test]
    fn load_replays_a_long_history() {
        let (root, _guard) = home_root("replay");
        let mut peer = Peer::new();
        peer.initialize();
        let sid = peer.new_session(&root, json!([]));
        peer.close();
        let turns = 150;
        let journal = session::sessions_dir()
            .join(&sid)
            .join("log")
            .join("journal.jsonl");
        std::fs::create_dir_all(journal.parent().unwrap()).unwrap();
        let mut text = String::new();
        for n in 0..turns {
            text.push_str(&format!(
                "{{\"kind\": \"user\", \"text\": \"question {n}\"}}\n"
            ));
            text.push_str(&format!(
                "{{\"kind\": \"assistant\", \"text\": \"answer {n}\"}}\n"
            ));
        }
        std::fs::write(&journal, text).unwrap();
        let mut resumed = Peer::new();
        resumed.initialize();
        let result = resumed.request(
            "session/load",
            json!({"sessionId": sid, "cwd": root.to_string_lossy(), "mcpServers": []}),
        );
        assert_eq!(
            result["models"]["currentModelId"],
            json!(session::DEFAULT_MODEL)
        );
        assert_eq!(result["configOptions"][0]["id"], json!("model"));
        assert_eq!(result["configOptions"][1]["id"], json!("thinkingEffort"));
        let asked: Vec<String> = resumed
            .updates("user_message_chunk")
            .iter()
            .map(|u| u["content"]["text"].as_str().unwrap().to_string())
            .collect();
        let answered: Vec<String> = resumed
            .updates("agent_message_chunk")
            .iter()
            .map(|u| u["content"]["text"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            asked,
            (0..turns)
                .map(|n| format!("question {n}"))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            answered,
            (0..turns)
                .map(|n| format!("answer {n}"))
                .collect::<Vec<_>>()
        );
        resumed.close();
    }

    #[test]
    fn compact_slash_prompt_runs_native_compaction_without_becoming_user_text() {
        let (root, _guard) = home_root("compact-slash");
        let srv = FakeResponses::new(vec![
            vec![say("A concise summary of the earlier work.")],
            vec![say("This was an ordinary prompt, not a command.")],
        ]);
        srv.configure_models();
        let overrides = json!({
            "compaction": {"enabled": false}
        });
        let directory =
            session::create(Some(&root), true, overrides.as_object(), true, None, false).unwrap();
        let mut seed = agent::Agent::new(directory.clone());
        seed.start().unwrap();
        seed.items = vec![
            json!({"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "old task ".repeat(800)}
            ]}),
            json!({"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "old answer ".repeat(800)}
            ]}),
            json!({"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "recent question"}
            ]}),
        ];
        assert!(seed.save_transcript(true));
        drop(seed);

        let sid = directory
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let mut peer = Peer::new();
        peer.initialize();
        peer.request(
            "session/load",
            json!({"sessionId": sid, "cwd": root.to_string_lossy(), "mcpServers": []}),
        );
        let compacted = peer.complete(&sid, "/compact");
        assert_eq!(compacted["result"]["stopReason"], json!("end_turn"));
        let requests = srv.requests.lock().unwrap().clone();
        assert_eq!(
            requests.len(),
            1,
            "only the summarizer should call the provider"
        );
        assert_eq!(
            requests[0]["instructions"],
            json!(crate::compaction::SYSTEM)
        );
        let compact_updates = peer.updates("agent_message_chunk");
        assert!(
            compact_updates.iter().any(|update| {
                update["content"]["text"]
                    .as_str()
                    .is_some_and(|text| text.contains("compacted"))
            }),
            "{compact_updates:?}"
        );
        let archive = directory.join("log").join("outputs");
        assert!(std::fs::read_dir(archive)
            .unwrap()
            .filter_map(Result::ok)
            .any(|entry| entry
                .file_name()
                .to_string_lossy()
                .starts_with("compaction-")));

        let ordinary = peer.complete(&sid, "/compact please");
        assert_eq!(ordinary["result"]["stopReason"], json!("end_turn"));
        let requests = srv.requests.lock().unwrap();
        assert!(requests.len() >= 2);
        assert!(requests
            .iter()
            .any(|request| request["input"].to_string().contains("/compact please")));
        drop(requests);
        let transcript: Value =
            serde_json::from_slice(&std::fs::read(directory.join("transcript.json")).unwrap())
                .unwrap();
        assert!(!transcript.to_string().contains("\"/compact\""));
        assert!(transcript.to_string().contains("/compact please"));

        let short_sid = peer.new_session(&root, json!([]));
        let calls_before = srv.requests.lock().unwrap().len();
        let no_change = peer.complete(&short_sid, "/compact");
        assert_eq!(no_change["result"]["stopReason"], json!("end_turn"));
        assert_eq!(srv.requests.lock().unwrap().len(), calls_before);
        assert!(peer.updates("agent_message_chunk").iter().any(|update| {
            update["content"]["text"]
                .as_str()
                .is_some_and(|text| text.contains("No safe older turn was available"))
        }));
        peer.close();
    }

    #[test]
    fn model_picker_discovers_switches_reloads_and_falls_back() {
        let (root, _guard) = home_root("model-picker");
        let home = root.join("home");
        std::fs::create_dir_all(&home).unwrap();
        session::_atomic_write_json(
            &home.join("models.json"),
            &json!({"models": {
                "fixture/current": {"context_window": 120000},
                "fixture/two": {"context_window": 90000},
                "fixture/one": {"context_window": 60000},
            }}),
        )
        .unwrap();
        let srv = FakeResponses::new(vec![
            vec![say("Original")],
            vec![say("Switched with the legacy method")],
            vec![say("Switched with the config option")],
            vec![say("Configured effort")],
            vec![say("Independent session")],
            vec![say("Restored session")],
            vec![say("Catalog unavailable")],
        ]);
        srv.configure_models();

        let mut peer = Peer::new();
        peer.initialize();
        let created = peer.request(
            "session/new",
            json!({"cwd": root.to_string_lossy(), "mcpServers": []}),
        );
        let sid = created["sessionId"].as_str().unwrap().to_string();
        let expected_models = json!({
            "availableModels": [
                {"modelId": "fixture/current", "name": "fixture/current", "description": "fixture/current"},
                {"modelId": "fixture/two", "name": "Second", "description": "fixture/two"},
                {"modelId": "fixture/one", "name": "First", "description": "fixture/one"},
            ],
            "currentModelId": "fixture/current",
        });
        assert_eq!(created["models"], expected_models);
        let option = &created["configOptions"][0];
        assert_eq!(option["id"], json!("model"));
        assert_eq!(option["category"], json!("model"));
        assert_eq!(option["type"], json!("select"));
        assert_eq!(option["currentValue"], json!("fixture/current"));
        assert_eq!(option["options"][0]["name"], json!("fixture/current"));
        assert_eq!(option["options"][1]["name"], json!("Second"));
        let effort_option = &created["configOptions"][1];
        assert_eq!(effort_option["id"], json!("thinkingEffort"));
        assert_eq!(effort_option["category"], json!("thought_level"));
        assert!(effort_option["options"]
            .as_array()
            .unwrap()
            .iter()
            .any(|option| option["value"] == json!("medium")));

        let requests = || srv.model_requests.load(Ordering::SeqCst);
        assert_eq!(requests(), 1);
        let same = peer.request(
            "session/set_model",
            json!({"sessionId": sid, "modelId": "fixture/current[low]"}),
        );
        assert_eq!(same["models"], expected_models);
        assert_eq!(same["configOptions"], created["configOptions"]);
        assert_eq!(
            peer.updates("config_option_update").last().unwrap()["configOptions"],
            created["configOptions"]
        );
        assert_eq!(requests(), 1);

        let reply = peer.complete(&sid, "original model");
        assert_eq!(reply["result"]["stopReason"], json!("end_turn"));
        assert_eq!(
            reply["result"]["usage"],
            json!({
                "totalTokens": 1000 + 50,
                "inputTokens": 1000,
                "outputTokens": 50,
                "thoughtTokens": 20,
                "cachedReadTokens": 900,
                "cachedWriteTokens": 0,
            })
        );
        let usage = peer.updates("usage_update").last().unwrap().clone();
        assert_eq!(usage["used"], json!(1000));
        assert_eq!(usage["size"], json!(150000));
        let changed = peer.request(
            "session/set_model",
            json!({"sessionId": sid, "modelId": "fixture/two[low]"}),
        );
        assert_eq!(changed["models"]["currentModelId"], json!("fixture/two"));
        assert_eq!(requests(), 2);
        let updates = peer.updates("config_option_update");
        assert_eq!(
            updates.last().unwrap()["configOptions"][0]["currentValue"],
            json!("fixture/two")
        );
        let reply = peer.complete(&sid, "legacy method model");
        assert_eq!(reply["result"]["stopReason"], json!("end_turn"));
        let changed = peer.request(
            "session/set_config_option",
            json!({"sessionId": sid, "configId": "model", "value": "fixture/one[high]"}),
        );
        assert_eq!(changed["models"]["currentModelId"], json!("fixture/one"));
        assert_eq!(requests(), 3);
        assert_eq!(
            peer.updates("config_option_update").last().unwrap()["configOptions"][0]
                ["currentValue"],
            json!("fixture/one")
        );
        assert_eq!(
            peer.complete(&sid, "config option model")["result"]["stopReason"],
            json!("end_turn")
        );
        let effort = peer.request(
            "session/set_config_option",
            json!({"sessionId": sid, "configId": "thinkingEffort", "value": "medium"}),
        );
        assert_eq!(effort["configOptions"][1]["currentValue"], json!("medium"));
        let before = requests();
        let same = peer.request(
            "session/set_config_option",
            json!({"sessionId": sid, "configId": "model", "value": "fixture/one[high]"}),
        );
        assert_eq!(same, effort);
        assert_eq!(requests(), before);
        assert_eq!(
            peer.complete(&sid, "configured effort")["result"]["stopReason"],
            json!("end_turn")
        );
        let request = srv.requests.lock().unwrap().last().unwrap().clone();
        assert_eq!(request["reasoning"]["effort"], json!("medium"));
        let error = peer.attempt(
            "session/set_config_option",
            json!({"sessionId": sid, "configId": "thinkingEffort", "value": "xhigh"}),
        );
        assert_eq!(error["error"]["code"], json!(-32602));

        for invalid in [json!(""), json!(" fixture/two"), json!(4)] {
            let error = peer.attempt(
                "session/set_model",
                json!({"sessionId": sid, "modelId": invalid}),
            );
            assert_eq!(error["error"]["code"], json!(-32602), "{error:?}");
        }
        let error = peer.attempt(
            "session/set_config_option",
            json!({"sessionId": sid, "configId": "unsupported", "value": "fixture/two"}),
        );
        assert_eq!(error["error"]["code"], json!(-32602));
        let error = peer.attempt(
            "session/set_config_option",
            json!({"sessionId": sid, "configId": "thinkingEffort", "value": "impossible"}),
        );
        assert_eq!(error["error"]["code"], json!(-32602));
        let error = peer.attempt(
            "session/set_model",
            json!({"sessionId": "unknown", "modelId": "fixture/two"}),
        );
        assert_eq!(error["error"]["code"], json!(-32602));
        let conv = peer.server.state.lock().unwrap().sessions[&sid].clone();
        conv.state.lock().unwrap().active = true;
        let same = peer.attempt(
            "session/set_model",
            json!({"sessionId": sid, "modelId": "fixture/one"}),
        );
        assert_eq!(same["error"]["code"], json!(-32000));
        let error = peer.attempt(
            "session/set_model",
            json!({"sessionId": sid, "modelId": "fixture/two"}),
        );
        conv.state.lock().unwrap().active = false;
        assert_eq!(error["error"]["code"], json!(-32000));

        let second = peer.request(
            "session/new",
            json!({"cwd": root.to_string_lossy(), "mcpServers": [], "model": "fixture/two[low]"}),
        );
        let second_sid = second["sessionId"].as_str().unwrap().to_string();
        assert_eq!(second["models"]["currentModelId"], json!("fixture/two"));
        assert_eq!(
            peer.complete(&second_sid, "independent model")["result"]["stopReason"],
            json!("end_turn")
        );
        assert_eq!(
            srv.requests
                .lock()
                .unwrap()
                .iter()
                .map(|request| request["model"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "fixture/current",
                "fixture/two",
                "fixture/one",
                "fixture/one",
                "fixture/two"
            ]
        );
        peer.close();

        let mut resumed = Peer::new();
        resumed.initialize();
        let before_load = requests();
        let loaded = resumed.request(
            "session/load",
            json!({"sessionId": sid, "cwd": root.to_string_lossy(), "mcpServers": []}),
        );
        assert_eq!(loaded["models"]["currentModelId"], json!("fixture/one"));
        assert!(loaded.get("sessionId").is_none());
        assert!(!resumed.updates("user_message_chunk").is_empty());
        assert_eq!(
            resumed.complete(&sid, "after restart")["result"]["stopReason"],
            json!("end_turn")
        );
        resumed.close();
        assert_eq!(
            srv.requests.lock().unwrap().last().unwrap()["model"],
            json!("fixture/one")
        );
        assert_eq!(requests(), before_load + 1);

        srv.model_status.store(503, Ordering::SeqCst);
        let mut offline = Peer::new();
        offline.initialize();
        let failed = offline.request(
            "session/new",
            json!({"cwd": root.to_string_lossy(), "mcpServers": []}),
        );
        assert_eq!(
            failed["models"],
            json!({
                "availableModels": [{"modelId": "fixture/current", "name": "fixture/current", "description": "fixture/current"}],
                "currentModelId": "fixture/current",
            })
        );
        assert_eq!(
            failed["configOptions"][0]["currentValue"],
            json!("fixture/current")
        );
        let sid = failed["sessionId"].as_str().unwrap();
        let changed = offline.request(
            "session/set_model",
            json!({"sessionId": sid, "modelId": "fixture/two"}),
        );
        assert_eq!(changed["models"]["currentModelId"], json!("fixture/two"));
        assert_eq!(
            offline.complete(sid, "catalog offline")["result"]["stopReason"],
            json!("end_turn")
        );
        assert_eq!(
            srv.requests.lock().unwrap().last().unwrap()["model"],
            json!("fixture/two")
        );
        offline.close();
    }

    #[test]
    fn retry_notice_separates_repeated_partial_text() {
        let (root, _guard) = home_root("retry");
        let directory = session::create(Some(&root), true, None, true, None, false).unwrap();
        let ctl = Arc::new(Controller::new(&directory, &root).unwrap());
        let broker = Arc::new(acp_mcp::Broker::new(&directory, Vec::new()).unwrap());
        let out: Arc<Mutex<Vec<Map<String, Value>>>> = Arc::new(Mutex::new(Vec::new()));
        let conv = Conversation::new(ctl, broker, {
            let out = Arc::clone(&out);
            Arc::new(move |msg: &Map<String, Value>| out.lock().unwrap().push(msg.clone()))
        });
        conv.state.lock().unwrap().active = true;
        for event in ["retry", "transport_fallback"] {
            out.lock().unwrap().clear();
            conv.event(&obj(json!({"type": "text", "delta": "partial"})));
            conv.event(&obj(json!({
                "type": event,
                "error": "private-provider-credential",
                "message": "private-provider-credential",
            })));
            conv.event(&obj(json!({"type": "text", "delta": "replacement"})));
            let text: String = out
                .lock()
                .unwrap()
                .iter()
                .filter_map(|m| {
                    m["params"]["update"]["content"]["text"]
                        .as_str()
                        .map(str::to_string)
                })
                .collect();
            assert!(text.to_lowercase().contains("retry"), "{text}");
            assert!(!text.contains("private-provider-credential"), "{text}");
            assert!(text.starts_with("partial") && text.ends_with("replacement"));
        }
        conv.close();
    }
}
