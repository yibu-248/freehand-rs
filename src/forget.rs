//! Context forgetting (rules arm of `context.forget`).
//!
//! Old bash results in the outgoing request can be replaced by a one-line tombstone while the
//! session transcript and `log/outputs/` keep the complete text. The rule is deliberately
//! conservative: only after the context usage crosses `USAGE_THRESHOLD_PERCENT`, only bash
//! results at least `MIN_RESULT_CHARS` long, and only results at least `MIN_AGE_TURNS` real user
//! turns old. A blob is never forgotten because a model said so; this is the rules arm.
//!
//! Once a result has been forgotten in active mode its call id is remembered in session meta and
//! stays tombstoned on later requests even when usage drops below the threshold. That keeps the
//! outgoing prefix stable until the result leaves the transcript (compaction, edits).
//!
//! CCR entry storage (P1 of the billion-context borrow, clean-room; mechanism
//! inspiration only): a large result from any tool is stored under
//! `log/outputs/` at entry and projected as a deterministic placeholder with
//! a head excerpt, without waiting for age or a usage threshold. The
//! placeholder contains no timestamp or randomness, so the outgoing prefix
//! stays byte-stable; the original text is retrievable with bash `cat` on
//! the stored file, and the transcript itself is never modified. Storage
//! only happens in active mode (shadow ledgers would-save and writes
//! nothing), and a candidate whose archive write fails is not projected.

use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

/// Real user messages that must have arrived after a result before it may be newly forgotten.
pub const MIN_AGE_TURNS: i64 = 2;
/// Results shorter than this are not worth replacing: a tombstone could not save enough to offset
/// losing the text (and could even be longer than the result).
pub const MIN_RESULT_CHARS: usize = 6000;
/// Percentage of the model context window at which new candidates become eligible.
pub const USAGE_THRESHOLD_PERCENT: i64 = 75;
/// Percentage of the compaction threshold at which new candidates become eligible, when a
/// compaction threshold is configured. Compaction usually fires well below 75% of a large
/// window, so without this the forget gate would never trigger before compaction shrinks
/// the context; the effective trigger is whichever of the two is lower.
pub const COMPACTION_THRESHOLD_PERCENT: i64 = 70;
/// CCR entry-storage floor: results at least this long (about 2000 tokens)
/// are stored and placeholder-projected regardless of tool, age or usage.
pub const CCR_MIN_CHARS: usize = 8_000;
/// Head excerpt length carried in a CCR placeholder so the model can judge
/// whether retrieving the stored original is worthwhile.
pub const CCR_HEAD_CHARS: usize = 96;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub call_id: String,
    pub tool: String,
    pub item_index: usize,
    /// Set for an Anthropic tool_result block inside a user message.
    pub block_index: Option<usize>,
    pub original_chars: usize,
    pub tombstone_chars: usize,
    pub saved_chars: usize,
    pub age_turns: i64,
    /// True when this call was forgotten by an earlier active request (stickiness).
    pub remembered: bool,
    pub tombstone: String,
    /// True for a CCR entry-storage candidate (any tool, size-gated only);
    /// false for the older age/usage-gated bash tombstone.
    pub stored: bool,
    /// Session-relative archive path (`log/outputs/ccr-...txt`) for CCR
    /// candidates; the placeholder names it for bash retrieval.
    pub archive: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Analysis {
    pub usage_percent: Option<i64>,
    pub threshold_met: bool,
    /// Effective trigger in tokens: the lower of 75% of the window and 70% of the
    /// compaction threshold, for whichever of those is configured.
    pub threshold_tokens: Option<i64>,
    /// `"old-tool-results"` when candidates exist; otherwise the reason nothing was selected.
    pub reason: &'static str,
    pub candidates: Vec<Candidate>,
    pub original_chars: usize,
    pub saved_chars: usize,
}

struct ResultRef<'a> {
    item_index: usize,
    block_index: Option<usize>,
    call_id: String,
    content: &'a Value,
}

fn tombstone(original_chars: usize) -> String {
    format!("[output {original_chars} chars omitted, see log/outputs/]")
}

/// Call ids remembered in session meta after earlier active forgetting.
pub fn remembered_ids(meta: &Map<String, Value>) -> HashSet<String> {
    meta.get("forgotten")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .collect()
}

/// Call ids whose results were CCR-stored by earlier active requests; they
/// stay placeholder-projected even if the size floor later changes.
pub fn remembered_ccr_ids(meta: &Map<String, Value>) -> HashSet<String> {
    meta.get("ccr_stored")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .collect()
}

/// FNV-1a 64-bit: a stable content address across runs and platforms (the
/// std hasher is deliberately not stable). Collisions are caught at archive
/// time by comparing the existing file's content.
fn content_hash(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Session-relative archive path for a stored result. Deterministic in the
/// content: same text, same path, same placeholder bytes every request.
pub fn ccr_archive_path(text: &str, chars: usize) -> String {
    format!("log/outputs/ccr-{:016x}-{chars}.txt", content_hash(text))
}

/// The deterministic CCR placeholder: size, archive path and a one-line head
/// excerpt. No timestamp, no randomness — byte-stable across requests.
pub fn ccr_placeholder(text: &str, chars: usize, archive: &str) -> String {
    let head: String = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(CCR_HEAD_CHARS)
        .collect();
    format!("[output {chars} chars stored at {archive}; head: {head}]")
}

/// Flatten a tool-result content value to its text, for archiving.
fn content_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => {
            let texts: Vec<String> = parts.iter().filter_map(content_text).collect();
            if texts.is_empty() {
                None
            } else {
                Some(texts.join("\n"))
            }
        }
        Value::Object(obj) => obj
            .get("text")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| obj.get("content").and_then(content_text)),
        _ => None,
    }
}

fn collect_tool_names(items: &[Value]) -> HashMap<String, String> {
    let mut names = HashMap::new();
    for item in items {
        if item.get("type").and_then(Value::as_str) == Some("function_call") {
            if let (Some(id), Some(name)) = (
                item.get("call_id").and_then(Value::as_str),
                item.get("name").and_then(Value::as_str),
            ) {
                if !id.is_empty() {
                    names.insert(id.to_string(), name.to_string());
                }
            }
        }
        if item.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        if let Some(calls) = item.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                let id = call.get("id").and_then(Value::as_str);
                let name = call
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .or_else(|| call.get("name").and_then(Value::as_str));
                if let (Some(id), Some(name)) = (id, name) {
                    if !id.is_empty() {
                        names.insert(id.to_string(), name.to_string());
                    }
                }
            }
        }
        if let Some(blocks) = item.get("content").and_then(Value::as_array) {
            for block in blocks {
                if block.get("type").and_then(Value::as_str) != Some("tool_use") {
                    continue;
                }
                if let (Some(id), Some(name)) = (
                    block.get("id").and_then(Value::as_str),
                    block.get("name").and_then(Value::as_str),
                ) {
                    if !id.is_empty() {
                        names.insert(id.to_string(), name.to_string());
                    }
                }
            }
        }
    }
    names
}

fn collect_results<'a>(items: &'a [Value], out: &mut Vec<ResultRef<'a>>) {
    for (item_index, item) in items.iter().enumerate() {
        let item_type = item.get("type").and_then(Value::as_str);
        let role = item.get("role").and_then(Value::as_str);
        if item_type == Some("function_call_output") {
            if let (Some(call_id), Some(content)) = (
                item.get("call_id").and_then(Value::as_str),
                item.get("output"),
            ) {
                if !call_id.is_empty() {
                    out.push(ResultRef {
                        item_index,
                        block_index: None,
                        call_id: call_id.to_string(),
                        content,
                    });
                }
            }
        } else if role == Some("tool") {
            if let (Some(call_id), Some(content)) = (
                item.get("tool_call_id").and_then(Value::as_str),
                item.get("content"),
            ) {
                if !call_id.is_empty() {
                    out.push(ResultRef {
                        item_index,
                        block_index: None,
                        call_id: call_id.to_string(),
                        content,
                    });
                }
            }
        } else if role == Some("user") {
            if let Some(blocks) = item.get("content").and_then(Value::as_array) {
                for (block_index, block) in blocks.iter().enumerate() {
                    if block.get("type").and_then(Value::as_str) != Some("tool_result") {
                        continue;
                    }
                    if let (Some(call_id), Some(content)) = (
                        block.get("tool_use_id").and_then(Value::as_str),
                        block.get("content"),
                    ) {
                        if !call_id.is_empty() {
                            out.push(ResultRef {
                                item_index,
                                block_index: Some(block_index),
                                call_id: call_id.to_string(),
                                content,
                            });
                        }
                    }
                }
            }
        }
    }
}

/// A real user turn: a user message with some non-harness content, not a container that only
/// carries tool results. Tool results in Chat are role `tool` and in Responses a
/// `function_call_output` item, so both are excluded before this check.
fn is_real_user_turn(item: &Value) -> bool {
    if item.get("role").and_then(Value::as_str) != Some("user") {
        return false;
    }
    match item.get("content") {
        Some(Value::String(text)) => {
            let text = text.trim_start();
            !text.is_empty() && !text.starts_with("[harness]")
        }
        Some(Value::Array(parts)) => {
            if parts.is_empty() {
                return false;
            }
            let mut real_text = false;
            let mut image = false;
            let mut tool_result = false;
            let mut harness_text = false;
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("tool_result") => tool_result = true,
                    Some("text" | "input_text" | "output_text") => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            let text = text.trim_start();
                            if text.starts_with("[harness]") {
                                harness_text = true;
                            } else if !text.trim().is_empty() {
                                real_text = true;
                            }
                        }
                    }
                    Some("image" | "image_url" | "input_image") => image = true,
                    _ => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            let text = text.trim_start();
                            if text.starts_with("[harness]") {
                                harness_text = true;
                            } else if !text.trim().is_empty() {
                                real_text = true;
                            }
                        }
                    }
                }
            }
            real_text || image || (!tool_result && !harness_text)
        }
        _ => false,
    }
}

fn content_chars(value: &Value) -> usize {
    match value {
        Value::String(text) => text.chars().count(),
        Value::Array(parts) => parts.iter().map(content_chars).sum(),
        Value::Object(obj) => {
            if let Some(text) = obj.get("text").and_then(Value::as_str) {
                text.chars().count()
            } else if let Some(content) = obj.get("content") {
                content_chars(content)
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn first_text(value: &Value) -> Option<&str> {
    match value {
        Value::String(text) => Some(text.as_str()),
        Value::Array(parts) => parts.iter().find_map(first_text),
        Value::Object(obj) => obj
            .get("text")
            .and_then(Value::as_str)
            .or_else(|| obj.get("content").and_then(first_text)),
        _ => None,
    }
}

fn is_unarchived_error(content: &Value) -> bool {
    let first = first_text(content).unwrap_or("").trim_start();
    first.starts_with("bash: blocked by hook:")
        || first.starts_with("bash: the tool call failed")
        || first.starts_with("bash: arguments are not valid JSON")
        || first.starts_with("[harness]")
}

/// Analyse the transcript and select old bash results that can become tombstones.
///
/// `remembered` is the set of call ids forgotten by earlier active requests; those stay eligible
/// regardless of the current usage or age so the outgoing prefix does not flip back and forth.
pub fn analyze(
    items: &[Value],
    last_context_tokens: i64,
    context_window: Option<i64>,
    compaction_threshold: Option<i64>,
    remembered: &HashSet<String>,
) -> Analysis {
    let window = context_window.filter(|w| *w > 0);
    let tokens = last_context_tokens.max(0);
    let usage_percent = window.map(|w| ((tokens as i128 * 100) / w as i128) as i64);
    let threshold_tokens = [
        window.map(|w| w * USAGE_THRESHOLD_PERCENT / 100),
        compaction_threshold
            .filter(|t| *t > 0)
            .map(|t| t * COMPACTION_THRESHOLD_PERCENT / 100),
    ]
    .into_iter()
    .flatten()
    .min();
    let threshold_met = threshold_tokens.is_some_and(|t| tokens >= t);
    if !threshold_met && remembered.is_empty() {
        // Nothing can be selected below the threshold (remembered ids are
        // the only exception): skip scanning every item and tool result,
        // which shadow mode otherwise pays on every turn.
        return Analysis {
            usage_percent,
            threshold_met,
            threshold_tokens,
            reason: if threshold_tokens.is_none() {
                "no-context-window"
            } else {
                "below-usage-threshold"
            },
            candidates: Vec::new(),
            original_chars: 0,
            saved_chars: 0,
        };
    }
    let names = collect_tool_names(items);
    let user_positions: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, item)| is_real_user_turn(item))
        .map(|(index, _)| index)
        .collect();
    let mut refs = Vec::new();
    collect_results(items, &mut refs);
    let mut candidates = Vec::new();
    for found in refs {
        let Some(tool) = names.get(&found.call_id) else {
            continue;
        };
        if tool != "bash" {
            continue;
        }
        let original_chars = content_chars(found.content);
        if original_chars < MIN_RESULT_CHARS || is_unarchived_error(found.content) {
            continue;
        }
        let text = tombstone(original_chars);
        let tombstone_chars = text.chars().count();
        if tombstone_chars >= original_chars {
            continue;
        }
        let age_turns = (user_positions.len()
            - user_positions.partition_point(|&position| position <= found.item_index))
            as i64;
        let was_remembered = remembered.contains(&found.call_id);
        if !was_remembered && (!threshold_met || age_turns < MIN_AGE_TURNS) {
            continue;
        }
        candidates.push(Candidate {
            call_id: found.call_id,
            tool: tool.clone(),
            item_index: found.item_index,
            block_index: found.block_index,
            original_chars,
            tombstone_chars,
            saved_chars: original_chars - tombstone_chars,
            age_turns,
            remembered: was_remembered,
            tombstone: text,
            stored: false,
            archive: None,
        });
    }
    let original_chars = candidates.iter().map(|c| c.original_chars).sum();
    let saved_chars = candidates.iter().map(|c| c.saved_chars).sum();
    let reason = if !candidates.is_empty() {
        "old-tool-results"
    } else if threshold_tokens.is_none() {
        "no-context-window"
    } else if !threshold_met {
        "below-usage-threshold"
    } else {
        "no-candidates"
    };
    Analysis {
        usage_percent,
        threshold_met,
        threshold_tokens,
        reason,
        candidates,
        original_chars,
        saved_chars,
    }
}

/// Select CCR entry-storage candidates: results from any tool at least
/// `CCR_MIN_CHARS` long (or remembered from an earlier active request),
/// excluding unarchived tool errors. No age or usage gate: storing at entry
/// means the placeholder sits at the cache tail when it first appears, so
/// the prefix-cache disturbance is as small as it can be. Pure selection;
/// archiving is `archive_ccr`'s job and only happens in active mode.
pub fn analyze_ccr(items: &[Value], remembered: &HashSet<String>) -> Vec<Candidate> {
    let names = collect_tool_names(items);
    let user_positions: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, item)| is_real_user_turn(item))
        .map(|(index, _)| index)
        .collect();
    let mut refs = Vec::new();
    collect_results(items, &mut refs);
    let mut candidates = Vec::new();
    for found in refs {
        let was_remembered = remembered.contains(&found.call_id);
        let original_chars = content_chars(found.content);
        if (!was_remembered && original_chars < CCR_MIN_CHARS) || is_unarchived_error(found.content)
        {
            continue;
        }
        let Some(text) = content_text(found.content) else {
            continue;
        };
        let archive = ccr_archive_path(&text, original_chars);
        let placeholder = ccr_placeholder(&text, original_chars, &archive);
        let placeholder_chars = placeholder.chars().count();
        if placeholder_chars >= original_chars {
            continue;
        }
        let age_turns = (user_positions.len()
            - user_positions.partition_point(|&position| position <= found.item_index))
            as i64;
        candidates.push(Candidate {
            call_id: found.call_id.clone(),
            tool: names
                .get(&found.call_id)
                .cloned()
                .unwrap_or_else(|| "tool".to_string()),
            item_index: found.item_index,
            block_index: found.block_index,
            original_chars,
            tombstone_chars: placeholder_chars,
            saved_chars: original_chars - placeholder_chars,
            age_turns,
            remembered: was_remembered,
            tombstone: placeholder,
            stored: true,
            archive: Some(archive),
        });
    }
    candidates
}

/// Write CCR candidates' original text under `out_dir` (the session's
/// `log/outputs/`), returning only the candidates whose archive is in place
/// with the exact content. An existing file with different content (hash
/// collision) or a write failure drops that candidate: it stays unprojected
/// rather than pointing the model at wrong or missing text.
pub fn archive_ccr(
    items: &[Value],
    candidates: &[Candidate],
    out_dir: &std::path::Path,
) -> Vec<Candidate> {
    let mut refs = Vec::new();
    collect_results(items, &mut refs);
    let mut done = Vec::new();
    for candidate in candidates {
        let Some(archive) = &candidate.archive else {
            continue;
        };
        let Some(file_name) = archive.rsplit('/').next() else {
            continue;
        };
        let Some(text) = refs
            .iter()
            .find(|r| r.call_id == candidate.call_id)
            .and_then(|r| content_text(r.content))
        else {
            continue;
        };
        let path = out_dir.join(file_name);
        let ok = match std::fs::read_to_string(&path) {
            Ok(existing) => existing == text,
            Err(_) => {
                std::fs::create_dir_all(out_dir).is_ok()
                    && std::fs::write(&path, &text).is_ok()
                    && std::fs::read_to_string(&path).is_ok_and(|back| back == text)
            }
        };
        if ok {
            done.push(candidate.clone());
        }
    }
    done
}

/// Build the outgoing copy with the selected results replaced by their tombstones. The input items
/// are never modified; everything else in the transcript is cloned unchanged.
pub fn project(items: &[Value], candidates: &[Candidate]) -> Vec<Value> {
    let mut out = items.to_vec();
    for candidate in candidates {
        let Some(Value::Object(item)) = out.get_mut(candidate.item_index) else {
            continue;
        };
        if let Some(block_index) = candidate.block_index {
            let Some(Value::Array(blocks)) = item.get_mut("content") else {
                continue;
            };
            let Some(Value::Object(block)) = blocks.get_mut(block_index) else {
                continue;
            };
            if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                block.insert("content".into(), Value::String(candidate.tombstone.clone()));
            }
        } else if item.get("type").and_then(Value::as_str) == Some("function_call_output") {
            item.insert("output".into(), Value::String(candidate.tombstone.clone()));
        } else if item.get("role").and_then(Value::as_str) == Some("tool") {
            item.insert("content".into(), Value::String(candidate.tombstone.clone()));
        }
    }
    out
}

/// Replace the results of the given call ids with their tombstones in an outgoing copy.
/// CCR-selected results (any tool) get their stored placeholder, but only
/// when the archive file is actually in place under `out_dir`; other
/// selected bash results get the age/usage tombstone. A result is left
/// alone when it is an unarchived tool error or the replacement would not
/// be shorter than the result. The transcript itself is untouched.
pub fn project_selected(
    items: &[Value],
    selected: &HashSet<String>,
    remembered_ccr: &HashSet<String>,
    out_dir: &std::path::Path,
) -> Vec<Value> {
    if selected.is_empty() {
        return items.to_vec();
    }
    // CCR candidates first: a selected large result is placeholder-projected
    // (archive verified), never double-handled by the bash tombstone below.
    let all_ccr: Vec<Candidate> = analyze_ccr(items, remembered_ccr)
        .into_iter()
        .filter(|c| selected.contains(&c.call_id))
        .collect();
    // A CCR-selected result whose archive is missing stays original; it is
    // not downgraded to the generic bash tombstone.
    let ccr_ids: HashSet<String> = all_ccr.iter().map(|c| c.call_id.clone()).collect();
    let ccr: Vec<Candidate> = all_ccr
        .into_iter()
        .filter(|c| {
            c.archive
                .as_deref()
                .and_then(|a| a.rsplit('/').next())
                .is_some_and(|name| out_dir.join(name).is_file())
        })
        .collect();
    let mut out = project(items, &ccr);
    let names = collect_tool_names(items);
    let mut refs = Vec::new();
    collect_results(items, &mut refs);
    for found in refs {
        if !selected.contains(&found.call_id) || ccr_ids.contains(&found.call_id) {
            continue;
        }
        if names.get(&found.call_id).map(String::as_str) != Some("bash") {
            continue;
        }
        let original_chars = content_chars(found.content);
        if is_unarchived_error(found.content) {
            continue;
        }
        let text = tombstone(original_chars);
        if text.chars().count() >= original_chars {
            continue;
        }
        let Some(Value::Object(item)) = out.get_mut(found.item_index) else {
            continue;
        };
        if let Some(block_index) = found.block_index {
            let Some(Value::Array(blocks)) = item.get_mut("content") else {
                continue;
            };
            let Some(Value::Object(block)) = blocks.get_mut(block_index) else {
                continue;
            };
            if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                block.insert("content".into(), Value::String(text));
            }
        } else if item.get("type").and_then(Value::as_str) == Some("function_call_output") {
            item.insert("output".into(), Value::String(text));
        } else if item.get("role").and_then(Value::as_str) == Some("tool") {
            item.insert("content".into(), Value::String(text));
        }
    }
    out
}

fn text_of_item(item: &Value) -> String {
    match item.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some("text" | "input_text" | "output_text") =
                    part.get("type").and_then(Value::as_str)
                {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(text);
                    }
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn clip_chars(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

/// The goal (the first real user message) and the recent assistant messages, as the model judge
/// sees them for an old tool result. Clipped so a judge call stays small.
pub fn goal_and_since(items: &[Value]) -> (String, Vec<String>) {
    let goal = items
        .iter()
        .filter(|item| is_real_user_turn(item))
        .map(text_of_item)
        .map(|text| text.trim().to_string())
        .find(|text| !text.is_empty())
        .map(|text| clip_chars(&text, 400))
        .unwrap_or_default();
    let mut since: Vec<String> = items
        .iter()
        .filter(|item| item.get("role").and_then(Value::as_str) == Some("assistant"))
        .map(text_of_item)
        .map(|text| text.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|text| !text.is_empty())
        .map(|text| clip_chars(&text, 160))
        .collect();
    if since.len() > 4 {
        since = since.split_off(since.len() - 4);
    }
    (goal, since)
}

/// A short description of the tool call whose result is being considered: `bash: <command>` for
/// bash, and just the tool name otherwise. Matches every provider's call shape.
fn call_arguments(items: &[Value], call_id: &str) -> Option<(String, Value)> {
    for item in items {
        if item.get("type").and_then(Value::as_str) == Some("function_call")
            && item.get("call_id").and_then(Value::as_str) == Some(call_id)
        {
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_string();
            let arguments = item
                .get("arguments")
                .and_then(|a| match a {
                    Value::String(s) => serde_json::from_str::<Value>(s).ok(),
                    other => Some(other.clone()),
                })
                .unwrap_or(Value::Null);
            return Some((name, arguments));
        }
        if item.get("role").and_then(Value::as_str) == Some("assistant") {
            if let Some(calls) = item.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    if call.get("id").and_then(Value::as_str) == Some(call_id) {
                        let function = call.get("function");
                        let name = function
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .or_else(|| call.get("name").and_then(Value::as_str))
                            .unwrap_or("tool")
                            .to_string();
                        let arguments = function
                            .and_then(|f| f.get("arguments"))
                            .map(|a| match a {
                                Value::String(s) => serde_json::from_str::<Value>(s).ok(),
                                other => Some(other.clone()),
                            })
                            .unwrap_or(None)
                            .unwrap_or(Value::Null);
                        return Some((name, arguments));
                    }
                }
            }
            if let Some(blocks) = item.get("content").and_then(Value::as_array) {
                for block in blocks {
                    if block.get("type").and_then(Value::as_str) == Some("tool_use")
                        && block.get("id").and_then(Value::as_str) == Some(call_id)
                    {
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("tool")
                            .to_string();
                        let arguments = block.get("input").cloned().unwrap_or(Value::Null);
                        return Some((name, arguments));
                    }
                }
            }
        }
    }
    None
}

pub fn describe_call(items: &[Value], call_id: &str) -> String {
    let Some((name, arguments)) = call_arguments(items, call_id) else {
        return "tool".to_string();
    };
    if let Some(command) = arguments.get("command").and_then(Value::as_str) {
        let flat = command.split_whitespace().collect::<Vec<_>>().join(" ");
        return format!("{name}: {}", clip_chars(&flat, 200));
    }
    name
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn big(chars: usize) -> String {
        "x".repeat(chars)
    }

    fn empty_set() -> HashSet<String> {
        HashSet::new()
    }

    fn responses_items(output: &str, user_turns_after: usize) -> Vec<Value> {
        let mut items = vec![
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "Start"}]}),
            json!({"type": "function_call", "id": "f1", "call_id": "call_1",
                   "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "call_1", "output": output}),
            json!({"type": "message", "role": "assistant",
                   "content": [{"type": "output_text", "text": "ok"}]}),
        ];
        for n in 0..user_turns_after {
            items.push(json!({"type": "message", "role": "user",
                "content": [{"type": "input_text", "text": format!("next {n}")}]}));
            items.push(json!({"type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}]}));
        }
        items
    }

    #[test]
    fn compaction_threshold_lowers_the_trigger_below_the_window_share() {
        // Window 1M (75% = 750k) with compaction at 256k: forget must trigger at
        // 70% of the compaction threshold (179200), before compaction shrinks the
        // context, not wait for 750k that compaction would never let it reach.
        let items = responses_items(&big(6100), 2);
        let met = analyze(
            &items,
            200_000,
            Some(1_000_000),
            Some(256_000),
            &empty_set(),
        );
        assert_eq!(met.threshold_tokens, Some(179_200));
        assert!(met.threshold_met);
        assert_eq!(met.candidates.len(), 1);
        let below = analyze(
            &items,
            100_000,
            Some(1_000_000),
            Some(256_000),
            &empty_set(),
        );
        assert_eq!(below.reason, "below-usage-threshold");
        assert!(below.candidates.is_empty());
        // No window but a compaction threshold still gives a trigger.
        let no_window = analyze(&items, 200_000, None, Some(256_000), &empty_set());
        assert_eq!(no_window.candidates.len(), 1);
    }

    #[test]
    fn below_threshold_and_missing_window_select_nothing() {
        let items = responses_items(&big(6100), 2);
        let below = analyze(&items, 7499, Some(10000), None, &empty_set());
        assert_eq!(below.reason, "below-usage-threshold");
        assert_eq!(below.usage_percent, Some(74));
        assert!(!below.threshold_met);
        assert!(below.candidates.is_empty());
        let none = analyze(&items, 9000, None, None, &empty_set());
        assert_eq!(none.reason, "no-context-window");
        assert_eq!(none.usage_percent, None);
        assert!(none.candidates.is_empty());
    }

    #[test]
    fn old_large_bash_result_is_tombstoned_in_projection_only() {
        let output = big(6100);
        let items = responses_items(&output, 2);
        let analysis = analyze(&items, 7500, Some(10000), None, &empty_set());
        assert_eq!(analysis.reason, "old-tool-results");
        assert_eq!(analysis.usage_percent, Some(75));
        assert_eq!(analysis.candidates.len(), 1);
        assert_eq!(analysis.candidates[0].call_id, "call_1");
        assert_eq!(analysis.candidates[0].age_turns, 2);
        assert_eq!(analysis.candidates[0].original_chars, 6100);
        assert_eq!(analysis.original_chars, 6100);
        assert_eq!(analysis.saved_chars, analysis.candidates[0].saved_chars);
        let projected = project(&items, &analysis.candidates);
        assert_eq!(
            projected[2]["output"],
            json!("[output 6100 chars omitted, see log/outputs/]")
        );
        assert_eq!(projected[1], items[1]);
        assert_eq!(projected[3], items[3]);
        assert_eq!(items[2]["output"], json!(output));
    }

    #[test]
    fn age_minimum_and_harness_messages_are_respected() {
        let young = responses_items(&big(6100), 1);
        let analysis = analyze(&young, 9000, Some(10000), None, &empty_set());
        assert_eq!(analysis.reason, "no-candidates");
        assert!(analysis.candidates.is_empty());

        let mut harness = young;
        harness.push(json!({"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "[harness] turn 2"}]}));
        let analysis = analyze(&harness, 9000, Some(10000), None, &empty_set());
        assert!(
            analysis.candidates.is_empty(),
            "harness notes are not user turns"
        );
    }

    #[test]
    fn short_non_bash_and_unarchived_error_results_are_skipped() {
        let short = responses_items(&big(5999), 2);
        assert!(analyze(&short, 9000, Some(10000), None, &empty_set())
            .candidates
            .is_empty());

        let mut other = responses_items(&big(7000), 2);
        other[1]["name"] = json!("spawn_subagent");
        assert!(analyze(&other, 9000, Some(10000), None, &empty_set())
            .candidates
            .is_empty());

        let error = format!("bash: blocked by hook: {}", big(7000));
        let blocked = responses_items(&error, 2);
        assert!(analyze(&blocked, 9000, Some(10000), None, &empty_set())
            .candidates
            .is_empty());
    }

    #[test]
    fn remembered_ids_stay_tombstoned_below_threshold() {
        let items = responses_items(&big(6100), 0);
        let mut remembered = HashSet::new();
        remembered.insert("call_1".to_string());
        let analysis = analyze(&items, 10, Some(10000), None, &remembered);
        assert_eq!(analysis.reason, "old-tool-results");
        assert_eq!(analysis.candidates.len(), 1);
        assert!(analysis.candidates[0].remembered);
        assert_eq!(analysis.candidates[0].age_turns, 0);
        let projected = project(&items, &analysis.candidates);
        assert_eq!(
            projected[2]["output"],
            json!("[output 6100 chars omitted, see log/outputs/]")
        );
    }

    #[test]
    fn chat_tool_message_shape_is_projected() {
        let output = big(6500);
        let items = vec![
            json!({"role": "user", "content": "Start"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "bash", "arguments": "{}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "call_1", "content": output}),
            json!({"role": "user", "content": "one"}),
            json!({"role": "assistant", "content": "ok"}),
            json!({"role": "user", "content": [{"type": "text", "text": "two"}]}),
        ];
        let analysis = analyze(&items, 7500, Some(10000), None, &empty_set());
        assert_eq!(analysis.candidates.len(), 1);
        assert_eq!(analysis.candidates[0].age_turns, 2);
        let projected = project(&items, &analysis.candidates);
        assert_eq!(
            projected[2],
            json!({"role": "tool", "tool_call_id": "call_1",
                   "content": "[output 6500 chars omitted, see log/outputs/]"})
        );
        assert_eq!(items[2]["content"], json!(output));
    }

    #[test]
    fn anthropic_tool_result_block_shape_is_projected() {
        let output = big(6500);
        let items = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "Start"}]}),
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {}}
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": output}
            ]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "ok"}]}),
            json!({"role": "user", "content": [{"type": "text", "text": "one"}]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "ok"}]}),
            json!({"role": "user", "content": [{"type": "text", "text": "two"}]}),
        ];
        let analysis = analyze(&items, 9000, Some(10000), None, &empty_set());
        assert_eq!(analysis.candidates.len(), 1);
        let projected = project(&items, &analysis.candidates);
        assert_eq!(
            projected[2]["content"][0]["content"],
            json!("[output 6500 chars omitted, see log/outputs/]")
        );
        assert_eq!(projected[2]["content"][0]["tool_use_id"], json!("toolu_1"));
        assert_eq!(items[2]["content"][0]["content"], json!(output));
    }

    #[test]
    fn project_selected_only_touches_chosen_bash_results() {
        let big_output = big(6100);
        let items = responses_items(&big_output, 2);
        let selected: HashSet<String> = ["call_1".to_string()].into_iter().collect();
        let projected = project_selected(
            &items,
            &selected,
            &empty_set(),
            std::path::Path::new("/nonexistent"),
        );
        assert_eq!(
            projected[2]["output"],
            json!("[output 6100 chars omitted, see log/outputs/]")
        );
        assert_eq!(items[2]["output"], json!(big_output), "original untouched");
        let none: HashSet<String> = ["other".to_string()].into_iter().collect();
        assert_eq!(
            project_selected(
                &items,
                &none,
                &empty_set(),
                std::path::Path::new("/nonexistent")
            ),
            items
        );

        // A non-bash result is never tombstoned even when its id is selected.
        let mut other = items.clone();
        other[1]["name"] = json!("spawn_subagent");
        assert_eq!(
            project_selected(
                &other,
                &selected,
                &empty_set(),
                std::path::Path::new("/nonexistent")
            ),
            other
        );
    }

    #[test]
    fn goal_since_and_call_description_are_built_from_the_transcript() {
        let items = vec![
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "Fix the parser bug in src/parser.rs"}]}),
            json!({"type": "message", "role": "assistant",
                   "content": [{"type": "output_text", "text": "I will look at it."}]}),
            json!({"type": "function_call", "call_id": "call_1", "name": "bash",
                   "arguments": json!({"command": "cargo test parser 2>&1"}).to_string()}),
            json!({"type": "function_call_output", "call_id": "call_1", "output": big(6100)}),
            json!({"type": "message", "role": "assistant",
                   "content": [{"type": "output_text", "text": "All tests pass now."}]}),
        ];
        let (goal, since) = goal_and_since(&items);
        assert_eq!(goal, "Fix the parser bug in src/parser.rs");
        assert_eq!(since, vec!["I will look at it.", "All tests pass now."]);
        assert_eq!(
            describe_call(&items, "call_1"),
            "bash: cargo test parser 2>&1"
        );
        assert_eq!(describe_call(&items, "missing"), "tool");

        // Chat and Anthropic call shapes are described the same way.
        let chat = vec![json!({"role": "assistant", "tool_calls": [{
            "id": "c9", "function": {"name": "bash", "arguments": json!({"command": "npm test"}).to_string()}
        }]})];
        assert_eq!(describe_call(&chat, "c9"), "bash: npm test");
        let anthropic = vec![json!({"role": "assistant", "content": [{
            "type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"command": "pytest -q"}
        }]})];
        assert_eq!(describe_call(&anthropic, "toolu_1"), "bash: pytest -q");
    }

    #[test]
    fn ccr_selects_large_results_from_any_tool_at_entry() {
        // No age, no usage: a fresh spawn_subagent result is a candidate,
        // where the old bash tombstone would never select it.
        let output = format!("report head\n{}", big(CCR_MIN_CHARS));
        let mut items = responses_items(&output, 0);
        items[1]["name"] = json!("spawn_subagent");
        let candidates = analyze_ccr(&items, &empty_set());
        assert_eq!(candidates.len(), 1);
        let c = &candidates[0];
        assert!(c.stored);
        assert_eq!(c.tool, "spawn_subagent");
        assert!(c.tombstone.starts_with("[output "));
        assert!(c.tombstone.contains("stored at log/outputs/ccr-"));
        assert!(c.tombstone.contains("head: report head"));
        assert!(c.saved_chars > CCR_MIN_CHARS - 300);
        // Projection replaces only the result; transcript untouched.
        let projected = project(&items, &candidates);
        assert_eq!(projected[2]["output"], json!(c.tombstone));
        assert_eq!(items[2]["output"], json!(output));
    }

    #[test]
    fn ccr_threshold_boundary_and_error_exclusion() {
        let below = responses_items(&big(CCR_MIN_CHARS - 1), 0);
        assert!(analyze_ccr(&below, &empty_set()).is_empty());
        let at = responses_items(&big(CCR_MIN_CHARS), 0);
        assert_eq!(analyze_ccr(&at, &empty_set()).len(), 1);
        let error = format!("bash: the tool call failed {}", big(CCR_MIN_CHARS));
        let blocked = responses_items(&error, 0);
        assert!(analyze_ccr(&blocked, &empty_set()).is_empty());
    }

    #[test]
    fn ccr_placeholder_is_deterministic() {
        let output = format!("alpha\nbeta\t gamma\n{}", big(CCR_MIN_CHARS));
        let items = responses_items(&output, 0);
        let first = analyze_ccr(&items, &empty_set());
        let second = analyze_ccr(&items, &empty_set());
        assert_eq!(first, second, "same content, same placeholder bytes");
        assert!(first[0].tombstone.contains("head: alpha beta gamma"));
        // Remembered ids stay candidates even below the size floor.
        let small = responses_items(&big(7000), 0);
        let remembered: HashSet<String> = ["call_1".to_string()].into_iter().collect();
        let sticky = analyze_ccr(&small, &remembered);
        assert_eq!(sticky.len(), 1);
        assert!(sticky[0].remembered);
    }

    #[test]
    fn ccr_archive_round_trip_and_collision_guard() {
        let output = format!("full text here\n{}", big(CCR_MIN_CHARS));
        let items = responses_items(&output, 0);
        let candidates = analyze_ccr(&items, &empty_set());
        let dir = std::env::temp_dir().join(format!("freehand-ccr-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let archived = archive_ccr(&items, &candidates, &dir);
        assert_eq!(archived.len(), 1);
        let file = dir.join(
            archived[0]
                .archive
                .as_deref()
                .unwrap()
                .rsplit('/')
                .next()
                .unwrap(),
        );
        assert_eq!(std::fs::read_to_string(&file).unwrap(), output);
        // Idempotent: archiving again keeps the candidate.
        assert_eq!(archive_ccr(&items, &candidates, &dir).len(), 1);
        // project_selected projects only with the archive in place.
        let selected: HashSet<String> = ["call_1".to_string()].into_iter().collect();
        let projected = project_selected(&items, &selected, &empty_set(), &dir);
        assert_eq!(projected[2]["output"], json!(candidates[0].tombstone));
        let missing = project_selected(
            &items,
            &selected,
            &empty_set(),
            std::path::Path::new("/nonexistent"),
        );
        assert_eq!(missing[2]["output"], json!(output));
        // A colliding file with different content drops the candidate.
        std::fs::write(&file, "different").unwrap();
        assert!(archive_ccr(&items, &candidates, &dir).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
