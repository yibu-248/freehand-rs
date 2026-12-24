//! Experience library for the `memory.*` judge decisions (borrowed from mu's memory feature).
//!
//! Lessons are one-line rules the user corrected or stated ("correction" / "preference"), kept
//! in an append-only JSONL file with the latest snapshot per id. `memory.capture` judges a new
//! user message, `memory.recall` selects stored lessons whose trigger applies to the current
//! request, and `memory.applied` checks at the end of a turn whether the assistant followed the
//! lessons it was given. All three default to `off`; without a model judge backend the rules arm
//! is a no-op (capture skips, recall selects nothing, applied records nothing).

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// How long the kept trigger / lesson lines are (mu: 200 / 300 characters).
pub const TRIGGER_CHARS: usize = 200;
pub const LESSON_CHARS: usize = 300;
pub const DEFAULT_MAX_CANDIDATES: usize = 6;
pub const DEFAULT_MAX_INJECTED: usize = 3;

/// Instincts confidence model (ECC borrow P1, shadow first): a new lesson starts at
/// `CONFIDENCE_DEFAULT`, a repeated capture of the same trigger adds `CONFIDENCE_STEP_UP`,
/// an applied check that says it was not followed subtracts `CONFIDENCE_STEP_DOWN`, always
/// clamped to [`CONFIDENCE_MIN`, `CONFIDENCE_MAX`]. Recall would only inject lessons at or
/// above `CONFIDENCE_INJECT_THRESHOLD`; while shadow that is ledger-only
/// (`would-skip-low-confidence`), injection itself is unchanged.
pub const CONFIDENCE_DEFAULT: f64 = 0.5;
pub const CONFIDENCE_MIN: f64 = 0.3;
pub const CONFIDENCE_MAX: f64 = 0.9;
pub const CONFIDENCE_STEP_UP: f64 = 0.1;
pub const CONFIDENCE_STEP_DOWN: f64 = 0.2;
pub const CONFIDENCE_INJECT_THRESHOLD: f64 = 0.6;

pub fn clamp_confidence(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(CONFIDENCE_MIN, CONFIDENCE_MAX)
    } else {
        CONFIDENCE_DEFAULT
    }
}

/// The `memory` block of config.json: where the library lives and how many lessons one recall
/// call considers / injects. Absent means the defaults (default file, 6 candidates, 3 injected,
/// no retirement).
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub path: Option<PathBuf>,
    pub max_candidates: usize,
    pub max_injected: usize,
    pub retire_after: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            path: None,
            max_candidates: DEFAULT_MAX_CANDIDATES,
            max_injected: DEFAULT_MAX_INJECTED,
            retire_after: 0,
        }
    }
}

/// Whether the user explicitly asked for a standing rule to be kept ("记住：以后…",
/// "from now on …"). Such messages are captured deterministically: in the 2026-12-21 shadow
/// trial the LLM judge scored an explicit "记住：以后汇报…" preference at p=0.05, so an
/// unambiguous instruction from the user should not depend on the model arm. Markers are
/// kept narrow (an explicit remember/always/never/from-now-on phrasing) so ordinary task
/// requests still go through the judge.
pub fn explicit_standing_rule(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const MARKERS: &[&str] = &[
        "记住",
        "记下来",
        "以后都",
        "以后不要",
        "以后别",
        "今后都",
        "不要再",
        "别再",
        "from now on",
        "remember:",
        "remember that",
        "always ",
        "never ",
    ];
    MARKERS.iter().any(|m| lower.contains(m))
}

/// Validate a user-supplied `memory` value (only `path`, `max_candidates`, `max_injected`,
/// `retire_after`). Missing/null means defaults.
pub fn validate(value: Option<&Value>) -> Result<Map<String, Value>, String> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(Map::new());
    };
    let Some(obj) = value.as_object() else {
        return Err("memory must be a JSON object".into());
    };
    if let Some(key) = obj.keys().find(|k| {
        !matches!(
            k.as_str(),
            "path" | "max_candidates" | "max_injected" | "retire_after"
        )
    }) {
        return Err(format!("unknown memory setting {key}"));
    }
    if let Some(path) = obj.get("path") {
        if !path.as_str().is_some_and(|s| !s.trim().is_empty()) {
            return Err("memory.path must be a non-empty string".into());
        }
    }
    for (key, min, max) in [
        ("max_candidates", 1i64, 50i64),
        ("max_injected", 1, 20),
        ("retire_after", 0, 10_000),
    ] {
        if let Some(v) = obj.get(key) {
            let Some(n) = v.as_i64() else {
                return Err(format!("memory.{key} must be an integer"));
            };
            if !(min..=max).contains(&n) {
                return Err(format!("memory.{key} must be between {min} and {max}"));
            }
        }
    }
    Ok(obj.clone())
}

/// The settings in effect for a (validated) `memory` block; malformed values fall back to the
/// defaults defensively.
pub fn settings(value: Option<&Value>) -> Settings {
    let mut out = Settings::default();
    let Some(obj) = value.and_then(Value::as_object) else {
        return out;
    };
    if validate(value).is_err() {
        return out;
    }
    if let Some(path) = obj.get("path").and_then(Value::as_str) {
        out.path = Some(PathBuf::from(path));
    }
    if let Some(n) = obj.get("max_candidates").and_then(Value::as_i64) {
        out.max_candidates = n as usize;
    }
    if let Some(n) = obj.get("max_injected").and_then(Value::as_i64) {
        out.max_injected = n as usize;
    }
    if let Some(n) = obj.get("retire_after").and_then(Value::as_i64) {
        out.retire_after = n as u32;
    }
    out
}

pub fn default_path() -> PathBuf {
    crate::auth::home().join("memory").join("lessons.jsonl")
}

/// One stored lesson. `status` is `active` or `retired`; `recalled`/`applied` count the turns
/// that brought it into context and the turns the judge said it was followed. The Instincts
/// fields (`confidence`, `scope`, `project_id`, `source`, `domain`, `evidence`, `last_seen`)
/// are a backwards-compatible extension: old lines without them read with defaults.
/// `domain`/`evidence` stay empty until a writer model is approved; nothing fabricates them.
#[derive(Debug, Clone, PartialEq)]
pub struct Lesson {
    pub id: String,
    pub trigger: String,
    pub lesson: String,
    pub cwd: String,
    pub status: String,
    pub recalled: u32,
    pub applied: u32,
    pub created: f64,
    pub updated: f64,
    pub confidence: f64,
    /// `project` (bound to `project_id`) or `global` (applies everywhere).
    pub scope: String,
    /// Truncated sha256 of the git remote URL (or repo root path); never the raw remote.
    /// Empty means no project was identified, which reads as `global` scope.
    pub project_id: String,
    /// Capture source: `explicit-rule` (user said remember) or `judge` (model arm).
    pub source: String,
    pub domain: String,
    pub evidence: Vec<String>,
    pub last_seen: f64,
}

impl Lesson {
    pub fn to_value(&self) -> Value {
        json!({
            "id": self.id,
            "trigger": self.trigger,
            "lesson": self.lesson,
            "cwd": self.cwd,
            "status": self.status,
            "recalled": self.recalled,
            "applied": self.applied,
            "created": self.created,
            "updated": self.updated,
            "confidence": self.confidence,
            "scope": self.scope,
            "project_id": self.project_id,
            "source": self.source,
            "domain": self.domain,
            "evidence": self.evidence,
            "last_seen": self.last_seen,
        })
    }

    pub fn from_value(value: &Value) -> Option<Lesson> {
        let obj = value.as_object()?;
        let id = obj.get("id")?.as_str()?.to_string();
        let trigger = obj.get("trigger")?.as_str()?.to_string();
        let lesson = obj.get("lesson")?.as_str()?.to_string();
        if id.is_empty() || trigger.trim().is_empty() || lesson.trim().is_empty() {
            return None;
        }
        let created = obj.get("created").and_then(Value::as_f64).unwrap_or(0.0);
        let updated = obj.get("updated").and_then(Value::as_f64).unwrap_or(0.0);
        let project_id = obj
            .get("project_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let scope = match obj.get("scope").and_then(Value::as_str) {
            Some(scope @ ("project" | "global")) => scope.to_string(),
            _ if project_id.is_empty() => "global".to_string(),
            _ => "project".to_string(),
        };
        Some(Lesson {
            id,
            trigger,
            lesson,
            cwd: obj
                .get("cwd")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            status: obj
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("active")
                .to_string(),
            recalled: obj.get("recalled").and_then(Value::as_u64).unwrap_or(0) as u32,
            applied: obj.get("applied").and_then(Value::as_u64).unwrap_or(0) as u32,
            created,
            updated,
            confidence: clamp_confidence(
                obj.get("confidence")
                    .and_then(Value::as_f64)
                    .unwrap_or(CONFIDENCE_DEFAULT),
            ),
            scope,
            project_id,
            source: obj
                .get("source")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("judge")
                .to_string(),
            domain: obj
                .get("domain")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            evidence: obj
                .get("evidence")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default(),
            last_seen: obj
                .get("last_seen")
                .and_then(Value::as_f64)
                .unwrap_or(if updated > 0.0 { updated } else { created }),
        })
    }

    /// A repeated capture of the same trigger: confidence steps up, `last_seen` refreshes.
    pub fn reinforce(&mut self) {
        self.confidence = clamp_confidence(self.confidence + CONFIDENCE_STEP_UP);
        self.last_seen = now();
        self.updated = self.last_seen;
    }

    /// An applied check said the lesson was not followed: confidence steps down.
    pub fn penalize(&mut self) {
        self.confidence = clamp_confidence(self.confidence - CONFIDENCE_STEP_DOWN);
        self.last_seen = now();
        self.updated = self.last_seen;
    }
}

/// Append-only JSONL store: each line is a full lesson snapshot, and reading keeps the last
/// snapshot of each id (in first-seen order). A write failure is reported to the caller, never
/// fatal to the turn.
#[derive(Debug, Clone)]
pub struct Store {
    path: PathBuf,
}

impl Store {
    pub fn new(path: PathBuf) -> Self {
        Store { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn read(&self) -> Vec<Lesson> {
        let Ok(text) = std::fs::read_to_string(&self.path) else {
            return Vec::new();
        };
        let mut order: Vec<String> = Vec::new();
        let mut by_id: HashMap<String, Lesson> = HashMap::new();
        for line in text.lines() {
            let Ok(value) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let Some(lesson) = Lesson::from_value(&value) else {
                continue;
            };
            if !by_id.contains_key(&lesson.id) {
                order.push(lesson.id.clone());
            }
            by_id.insert(lesson.id.clone(), lesson);
        }
        order
            .into_iter()
            .filter_map(|id| by_id.remove(&id))
            .collect()
    }

    pub fn append(&self, lesson: &Lesson) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let line = serde_json::to_string(&lesson.to_value()).map_err(|e| e.to_string())?;
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| e.to_string())?;
        writeln!(file, "{line}").map_err(|e| e.to_string())
    }
}

/// Collapse whitespace and clip to `max_chars` characters (with an ellipsis when cut).
pub fn flatten(text: &str, max_chars: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        flat
    } else {
        let mut out: String = flat.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

/// A lesson's trigger and lesson text from the user's own words (mu's fallback when no writer
/// model is configured). Both are flattened and clipped to 200 / 300 characters.
pub fn lesson_text(words: &str) -> (String, String) {
    (flatten(words, TRIGGER_CHARS), flatten(words, LESSON_CHARS))
}

fn normalized(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Whether an active lesson already says the same thing (normalized lesson text).
pub fn duplicate_of<'a>(lessons: &'a [Lesson], words: &str) -> Option<&'a Lesson> {
    let wanted = normalized(words);
    if wanted.is_empty() {
        return None;
    }
    lessons
        .iter()
        .find(|l| l.status == "active" && normalized(&l.lesson) == wanted)
}

/// The normalized form triggers are compared in (whitespace collapsed, lowercased).
pub fn normalized_trigger(text: &str) -> String {
    normalized(text)
}

/// Whether an active lesson already carries the same normalized trigger.
pub fn same_trigger<'a>(lessons: &'a [Lesson], trigger: &str) -> Option<&'a Lesson> {
    let wanted = normalized(trigger);
    if wanted.is_empty() {
        return None;
    }
    lessons
        .iter()
        .find(|l| l.status == "active" && normalized(&l.trigger) == wanted)
}

/// Distinct non-empty project ids a normalized trigger has been captured under, plus
/// `current` when given. Two or more means the lesson is a promotion candidate
/// (`would-promote` in the ledger; scope itself is not changed while shadow).
pub fn trigger_projects(lessons: &[Lesson], trigger: &str, current: &str) -> Vec<String> {
    let wanted = normalized(trigger);
    let mut projects: Vec<String> = Vec::new();
    for lesson in lessons {
        if normalized(&lesson.trigger) == wanted
            && !lesson.project_id.is_empty()
            && !projects.contains(&lesson.project_id)
        {
            projects.push(lesson.project_id.clone());
        }
    }
    if !current.is_empty() && !projects.iter().any(|p| p == current) {
        projects.push(current.to_string());
    }
    projects
}

/// Cluster-evolution candidates: groups of >= 5 active lessons sharing a non-empty domain
/// whose triggers are pairwise similar (word-overlap coefficient >= 0.5, greedy clustering).
/// Domain is empty until a writer model fills it, so on real data this returns nothing yet;
/// it exists so the `would-evolve` ledger check and its test are ready when domains land.
pub fn evolve_candidates(lessons: &[Lesson]) -> Vec<(String, Vec<String>)> {
    let mut by_domain: HashMap<&str, Vec<&Lesson>> = HashMap::new();
    for lesson in lessons {
        if lesson.status == "active" && !lesson.domain.trim().is_empty() {
            by_domain
                .entry(lesson.domain.trim())
                .or_default()
                .push(lesson);
        }
    }
    let mut out = Vec::new();
    for (domain, group) in by_domain {
        let mut clusters: Vec<Vec<&Lesson>> = Vec::new();
        for lesson in group {
            let words = words_of(&lesson.trigger);
            let placed = clusters.iter_mut().find(|cluster| {
                let seed = words_of(&cluster[0].trigger);
                let overlap = words.intersection(&seed).count();
                let smaller = words.len().min(seed.len());
                smaller > 0 && overlap as f64 / smaller as f64 >= 0.5
            });
            match placed {
                Some(cluster) => cluster.push(lesson),
                None => clusters.push(vec![lesson]),
            }
        }
        for cluster in clusters {
            if cluster.len() >= 5 {
                out.push((
                    domain.to_string(),
                    cluster.iter().map(|l| l.id.clone()).collect(),
                ));
            }
        }
    }
    out.sort();
    out
}

/// The project identity for `cwd`: truncated sha256 of the git remote URL (same repo,
/// same id across machines), else of the repo root path, else empty (global). The raw
/// remote URL is never stored. Non-repo directories have no project identity.
pub fn project_id_for_cwd(cwd: &str) -> String {
    if cwd.trim().is_empty() {
        return String::new();
    }
    let mut dir = PathBuf::from(cwd);
    loop {
        let git = dir.join(".git");
        if git.exists() {
            if let Some(url) = git_remote_url(&git) {
                let normalized = url.trim().trim_end_matches('/').trim_end_matches(".git");
                if !normalized.is_empty() {
                    return hash_id(&format!("remote:{normalized}"));
                }
            }
            let root = std::fs::canonicalize(&dir).unwrap_or(dir);
            return hash_id(&format!("root:{}", root.to_string_lossy()));
        }
        if !dir.pop() {
            return String::new();
        }
    }
}

fn hash_id(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    crate::osutil::hex_lower(&digest[..8])
}

/// The first remote URL in a `.git` dir's config (origin preferred), following a
/// `gitdir:` pointer file for worktrees/submodules. Best-effort, read-only.
fn git_remote_url(git: &Path) -> Option<String> {
    let git_dir = if git.is_dir() {
        git.to_path_buf()
    } else {
        let text = std::fs::read_to_string(git).ok()?;
        let target = text.trim().strip_prefix("gitdir:")?.trim();
        let target = PathBuf::from(target);
        if target.is_absolute() {
            target
        } else {
            git.parent()?.join(target)
        }
    };
    let config = std::fs::read_to_string(git_dir.join("config")).ok()?;
    let mut first: Option<String> = None;
    let mut in_origin = false;
    let mut in_remote = false;
    for line in config.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_origin = line == "[remote \"origin\"]";
            in_remote = line.starts_with("[remote ");
            continue;
        }
        if in_remote {
            if let Some(url) = line.strip_prefix("url").and_then(|rest| {
                rest.trim_start()
                    .strip_prefix('=')
                    .map(|u| u.trim().to_string())
            }) {
                if in_origin {
                    return Some(url);
                }
                first.get_or_insert(url);
            }
        }
    }
    first
}

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

pub fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn new_id() -> String {
    let ms = (now() * 1000.0) as u64;
    let n = NEXT_ID.fetch_add(1, Ordering::SeqCst);
    format!("l{ms}-{}-{n}", std::process::id())
}

pub fn new_lesson(words: &str, cwd: &str) -> Lesson {
    new_lesson_with_source(words, cwd, "judge")
}

pub fn new_lesson_with_source(words: &str, cwd: &str, source: &str) -> Lesson {
    let (trigger, lesson) = lesson_text(words);
    let ts = now();
    let project_id = project_id_for_cwd(cwd);
    Lesson {
        id: new_id(),
        trigger,
        lesson,
        cwd: cwd.to_string(),
        status: "active".to_string(),
        recalled: 0,
        applied: 0,
        created: ts,
        updated: ts,
        confidence: CONFIDENCE_DEFAULT,
        scope: if project_id.is_empty() {
            "global".to_string()
        } else {
            "project".to_string()
        },
        project_id,
        source: source.to_string(),
        domain: String::new(),
        evidence: Vec::new(),
        last_seen: ts,
    }
}

/// Active lessons that belong to `cwd` (a lesson with no cwd applies everywhere).
pub fn active_for_cwd(lessons: &[Lesson], cwd: &str) -> Vec<Lesson> {
    lessons
        .iter()
        .filter(|l| l.status == "active" && (l.cwd.is_empty() || cwd.is_empty() || l.cwd == cwd))
        .cloned()
        .collect()
}

fn words_of(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '.')))
        .map(|w| w.trim_matches('.').to_string())
        .filter(|w| w.chars().count() >= 3)
        .collect()
}

/// Rules arm candidate ranking: lessons sharing at least one word (>= 3 characters) with the
/// user message, highest overlap first, then most-followed, then newest. The judge still decides
/// which candidates actually apply; with no model backend these are not injected.
pub fn rank_candidates(lessons: &[Lesson], query: &str, max: usize) -> Vec<Lesson> {
    let wanted = words_of(query);
    if wanted.is_empty() || max == 0 {
        return Vec::new();
    }
    let mut scored: Vec<(usize, i64, &Lesson)> = lessons
        .iter()
        .filter(|l| l.status == "active")
        .filter_map(|l| {
            let hay = format!("{} {}", l.trigger, l.lesson);
            let have = words_of(&hay);
            let score = wanted.intersection(&have).count();
            if score == 0 {
                return None;
            }
            let uses = l.applied as i64 * 2 + l.recalled as i64;
            Some((score, uses, l))
        })
        .collect();
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(
            b.2.created
                .partial_cmp(&a.2.created)
                .unwrap_or(std::cmp::Ordering::Equal),
        )
    });
    scored
        .into_iter()
        .take(max)
        .map(|(_, _, l)| l.clone())
        .collect()
}

pub fn lesson_field(index: usize) -> String {
    format!("lesson_{}", index + 1)
}

pub fn applied_field(index: usize) -> String {
    format!("applied_{}", index + 1)
}

/// How a lesson reads in a judge state: the situation, then what to do.
pub fn describe_lesson(lesson: &Lesson) -> String {
    format!(
        "When: {}\nDo: {}",
        flatten(&lesson.trigger, TRIGGER_CHARS),
        flatten(&lesson.lesson, LESSON_CHARS)
    )
}

/// The latest real user message and its item index (same rules as the turn gates: plain user
/// messages only, harness notes and tool results skipped).
pub fn last_user_turn(items: &[Value]) -> Option<(usize, String)> {
    for (index, item) in items.iter().enumerate().rev() {
        if let Some(text) = user_text(item) {
            return Some((index, text));
        }
    }
    None
}

fn user_text(item: &Value) -> Option<String> {
    let role = item.get("role").and_then(Value::as_str)?;
    if role != "user" {
        return None;
    }
    if let Some(kind) = item.get("type").and_then(Value::as_str) {
        if kind != "message" {
            return None;
        }
    }
    let text = match item.get("content")? {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = Vec::new();
            for part in parts {
                if part.get("type").and_then(Value::as_str) == Some("tool_result") {
                    return None;
                }
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    out.push(text.to_string());
                }
            }
            out.join("\n")
        }
        _ => return None,
    };
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.starts_with("[harness]") {
        return None;
    }
    Some(text)
}

fn assistant_text(item: &Value) -> Option<String> {
    if item.get("role").and_then(Value::as_str) != Some("assistant") {
        return None;
    }
    let text = match item.get("content")? {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| match part.get("type").and_then(Value::as_str) {
                Some("text" | "output_text") => {
                    part.get("text").and_then(Value::as_str).map(str::to_string)
                }
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => return None,
    };
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

/// The last assistant text before the user message at `before` (what the user is correcting).
pub fn previous_assistant_text(items: &[Value], before: usize) -> String {
    items[..before.min(items.len())]
        .iter()
        .rev()
        .find_map(assistant_text)
        .unwrap_or_default()
}

/// Whether an item is the harness note that brings recalled lessons into a turn.
pub fn is_lesson_note(item: &Value) -> bool {
    let text = match item.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    };
    text.trim_start()
        .starts_with("[harness] Lessons from earlier sessions that apply here:")
}

/// A compact digest of the turn for `memory.applied`: the request and the closing reply.
pub fn turn_digest(user: &str, reply: &str) -> String {
    format!(
        "User request:\n{}\n\nClosing reply:\n{}",
        flatten(user, 800),
        flatten(reply, 800)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_and_settings_read_only_known_fields() {
        assert!(validate(None).unwrap().is_empty());
        assert!(validate(Some(&json!({"max_candidates": 4, "retire_after": 3}))).is_ok());
        for bad in [
            json!("memory"),
            json!({"unknown": 1}),
            json!({"path": ""}),
            json!({"max_candidates": 0}),
            json!({"max_injected": 0}),
            json!({"retire_after": -1}),
            json!({"max_candidates": 1.5}),
        ] {
            assert!(validate(Some(&bad)).is_err(), "{bad}");
            assert_eq!(settings(Some(&bad)), Settings::default());
        }
        let s = settings(Some(&json!({
            "path": "C:/tmp/lessons.jsonl", "max_candidates": 4,
            "max_injected": 2, "retire_after": 3
        })));
        assert_eq!(s.path.unwrap().to_str().unwrap(), "C:/tmp/lessons.jsonl");
        assert_eq!(s.max_candidates, 4);
        assert_eq!(s.max_injected, 2);
        assert_eq!(s.retire_after, 3);
    }

    #[test]
    fn store_keeps_the_latest_snapshot_per_id() {
        let base = std::env::temp_dir().join(format!("fh-memory-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let store = Store::new(base.join("lessons.jsonl"));
        let mut lesson = new_lesson("Always run the tests after editing.", "C:/proj");
        store.append(&lesson).unwrap();
        lesson.recalled = 1;
        lesson.applied = 2;
        lesson.status = "retired".into();
        store.append(&lesson).unwrap();
        let read = store.read();
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].recalled, 1);
        assert_eq!(read[0].applied, 2);
        assert_eq!(read[0].status, "retired");
        assert_eq!(read[0].lesson, "Always run the tests after editing.");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn ranking_and_duplicates_use_normalized_words() {
        let mut a = new_lesson("Always run cargo test before claiming done", "C:/proj");
        a.id = "a".into();
        let mut b = new_lesson("Keep failure summaries when folding logs", "C:/proj");
        b.id = "b".into();
        let list = vec![a, b];
        let ranked = rank_candidates(&list, "please run the cargo test suite", 6);
        assert_eq!(ranked.len(), 1);
        assert!(ranked[0].lesson.contains("cargo test"));
        assert!(duplicate_of(&list, "always   RUN cargo test before claiming done").is_some());
        assert!(duplicate_of(&list, "something else").is_none());
        assert_eq!(active_for_cwd(&list, "C:/other").len(), 0);
        assert_eq!(active_for_cwd(&list, "C:/proj").len(), 2);
        assert_eq!(active_for_cwd(&list, "").len(), 2);
    }

    #[test]
    fn explicit_standing_rule_markers_are_narrow() {
        assert!(explicit_standing_rule(
            "记住：以后汇报测试结果只报失败数和总耗时"
        ));
        assert!(explicit_standing_rule("以后不要贴完整日志"));
        assert!(explicit_standing_rule("From now on, always run cargo test"));
        assert!(!explicit_standing_rule("汇报一下最近一次测试结果"));
        assert!(!explicit_standing_rule("Fix the bug in agent.rs"));
    }

    #[test]
    fn transcript_helpers_skip_harness_and_read_assistant_text() {
        let items = vec![
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "First"}]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "I did it"}]}),
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "Use tabs"}]}),
            json!({"role": "user", "content": "[harness] note"}),
        ];
        let (index, text) = last_user_turn(&items).unwrap();
        assert_eq!(index, 2);
        assert_eq!(text, "Use tabs");
        assert_eq!(previous_assistant_text(&items, index), "I did it");
        let (trigger, lesson) = lesson_text("  Use\ttabs  ");
        assert_eq!(trigger, "Use tabs");
        assert_eq!(lesson, "Use tabs");
    }
    #[test]
    fn old_lessons_without_instincts_fields_read_with_defaults() {
        let old = json!({
            "id": "l1", "trigger": "run tests", "lesson": "run tests",
            "cwd": "C:/proj", "status": "active", "recalled": 2, "applied": 1,
            "created": 100.0, "updated": 200.0
        });
        let lesson = Lesson::from_value(&old).unwrap();
        assert_eq!(lesson.confidence, CONFIDENCE_DEFAULT);
        assert_eq!(lesson.scope, "global");
        assert_eq!(lesson.project_id, "");
        assert_eq!(lesson.source, "judge");
        assert_eq!(lesson.domain, "");
        assert!(lesson.evidence.is_empty());
        assert_eq!(lesson.last_seen, 200.0);
        // Out-of-range confidence clamps; a valid scope survives the round trip.
        let mut value = lesson.to_value();
        value["confidence"] = json!(5.0);
        value["scope"] = json!("project");
        value["project_id"] = json!("abcd1234");
        let reread = Lesson::from_value(&value).unwrap();
        assert_eq!(reread.confidence, CONFIDENCE_MAX);
        assert_eq!(reread.scope, "project");
        assert_eq!(reread.project_id, "abcd1234");
    }

    #[test]
    fn confidence_evolution_steps_and_clamps() {
        let mut lesson = new_lesson("Always run cargo test", "");
        assert_eq!(lesson.confidence, 0.5);
        assert_eq!(lesson.scope, "global");
        lesson.reinforce();
        assert!((lesson.confidence - 0.6).abs() < 1e-9);
        for _ in 0..10 {
            lesson.reinforce();
        }
        assert_eq!(lesson.confidence, CONFIDENCE_MAX);
        lesson.penalize();
        assert!((lesson.confidence - 0.7).abs() < 1e-9);
        for _ in 0..10 {
            lesson.penalize();
        }
        assert_eq!(lesson.confidence, CONFIDENCE_MIN);
        assert!(lesson.last_seen >= lesson.created);
    }

    #[test]
    fn promotion_and_evolve_candidates_are_ledger_only_signals() {
        let mut a = new_lesson("Always run cargo test before done", "");
        a.id = "a".into();
        a.project_id = "proj-a".into();
        a.scope = "project".into();
        let projects = trigger_projects(
            std::slice::from_ref(&a),
            "always   RUN cargo test before done",
            "proj-b",
        );
        assert_eq!(projects.len(), 2);
        assert!(same_trigger(
            std::slice::from_ref(&a),
            "Always run cargo test before done"
        )
        .is_some());

        // Empty domain never evolves; five similar same-domain lessons do.
        assert!(evolve_candidates(std::slice::from_ref(&a)).is_empty());
        let group: Vec<Lesson> = (0..5)
            .map(|i| {
                let mut l = new_lesson("run cargo test before claiming done", "");
                l.id = format!("l{i}");
                l.domain = "testing".into();
                l
            })
            .collect();
        let candidates = evolve_candidates(&group);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].0, "testing");
        assert_eq!(candidates[0].1.len(), 5);
    }

    #[test]
    fn project_id_hashes_remote_without_storing_it() {
        let base = std::env::temp_dir().join(format!("fh-memory-proj-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let repo = base.join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::write(
            repo.join(".git").join("config"),
            "[remote \"origin\"]\n\turl = https://github.com/example/demo.git\n",
        )
        .unwrap();
        let sub = repo.join("src");
        std::fs::create_dir_all(&sub).unwrap();
        let id = project_id_for_cwd(sub.to_str().unwrap());
        assert_eq!(id.len(), 16);
        assert!(!id.contains("github"));
        assert_eq!(id, project_id_for_cwd(repo.to_str().unwrap()));
        // No remote: repo-root hash, still stable and non-empty.
        std::fs::write(repo.join(".git").join("config"), "[core]\n").unwrap();
        let root_id = project_id_for_cwd(repo.to_str().unwrap());
        assert_eq!(root_id.len(), 16);
        assert_ne!(root_id, id);
        // Outside any repo: global (empty).
        assert_eq!(project_id_for_cwd(base.to_str().unwrap()), "");
        assert_eq!(project_id_for_cwd(""), "");
        let _ = std::fs::remove_dir_all(&base);
    }
}
