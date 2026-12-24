//! Judge configuration and decisions.
//!
//! A decision point is an independent switch of three modes: `off` (do nothing),
//! `shadow` (compute and record what would happen, change nothing) and `active`
//! (apply when the decision's own safety and gain checks pass). Every decision
//! defaults to `off`; the config shape follows mu's kyarn-judge:
//!
//! ```json
//! "judge": {
//!   "modes": { "default": "off", "tool.admission.test-log": "shadow" },
//!   "thresholds": { "no": 0.2, "yes": 0.8 },
//!   "backend": { "type": "llm", "model": "cheap-judge", "timeout_ms": 4000 }
//! }
//! ```
//!
//! `modes` maps a decision name to off/shadow/active; `default` is the mode for
//! decision names not listed (off when absent). `backend` selects the model judge:
//! absent or `{"type": "rules"}` is the deterministic rules arm; `{"type": "llm"}`
//! asks the session's own provider (or its `model`) for JSON probabilities; `{"type":
//! "jev", "base_url": ..., "api_key_env": ...}` asks any System One server such as
//! TypeSafe's Jev. The model judge answers boolean questions under the `thresholds`
//! zones (no <= `no`, yes >= `yes`, otherwise unsure and the rules/default behavior
//! holds); a failed call falls back to the decision's safe default (the rules arm for
//! the turn gates; keeping the results for `context.forget`). An invalid `judge` block is
//! rejected as a whole, so the previous settings stay in effect (the same rule as
//! `compaction`).

use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::Path;

use crate::fold;
use crate::forget;
use crate::testlog;
use crate::turngate;

/// The decision that folds test-runner output shown to the model.
pub const TEST_LOG: &str = "tool.admission.test-log";
/// The decision that nudges a final reply claiming completion after an unverified edit.
pub const COMPLETION: &str = "turn.completion";
/// The decision that continues a final reply that promised a next step but did not take it.
pub const CONTINUE: &str = "turn.continue";
/// The decision that replaces old bash results with tombstones in the outgoing request.
pub const FORGET: &str = "context.forget";
/// The decision that suggests compacting at a logical boundary before the hard threshold.
pub const COMPACT_SUGGEST: &str = "compact.suggest";
/// The decision that accounts foldable old ranges (billion-context borrow P0).
/// Shadow-only for now: no fold tool exists yet (P2 needs a wording
/// exception), so `active` records the same would-nudge rows and applies
/// nothing. Absent from `defaults()` like `compact.suggest`, so it follows
/// the configured `default` mode.
pub const FOLD: &str = "context.fold";
/// The decision that keeps a user correction/standing preference as a reusable lesson.
pub const MEMORY_CAPTURE: &str = "memory.capture";
/// The decision that selects stored lessons to bring into the current turn.
pub const MEMORY_RECALL: &str = "memory.recall";
/// The decision that checks whether the assistant followed the lessons brought into a turn.
pub const MEMORY_APPLIED: &str = "memory.applied";

pub const DEFAULT_NO: f64 = 0.2;
pub const DEFAULT_YES: f64 = 0.8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off,
    Shadow,
    Active,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Shadow => "shadow",
            Mode::Active => "active",
        }
    }

    pub fn parse(value: &Value) -> Option<Mode> {
        match value.as_str()? {
            "off" => Some(Mode::Off),
            "shadow" => Some(Mode::Shadow),
            "active" => Some(Mode::Active),
            _ => None,
        }
    }
}

/// Defaults for the `judge` block of config.json: every decision off.
pub fn defaults() -> Map<String, Value> {
    let mut modes = Map::new();
    modes.insert("default".into(), Value::String("off".into()));
    modes.insert(TEST_LOG.into(), Value::String("off".into()));
    modes.insert(COMPLETION.into(), Value::String("off".into()));
    modes.insert(CONTINUE.into(), Value::String("off".into()));
    modes.insert(FORGET.into(), Value::String("off".into()));
    modes.insert(MEMORY_CAPTURE.into(), Value::String("off".into()));
    modes.insert(MEMORY_RECALL.into(), Value::String("off".into()));
    modes.insert(MEMORY_APPLIED.into(), Value::String("off".into()));
    let mut thresholds = Map::new();
    thresholds.insert("no".into(), serde_json::json!(DEFAULT_NO));
    thresholds.insert("yes".into(), serde_json::json!(DEFAULT_YES));
    let mut out = Map::new();
    out.insert("modes".into(), Value::Object(modes));
    out.insert("thresholds".into(), Value::Object(thresholds));
    out
}

/// Validate a user-supplied `judge` value. Missing/null means no overrides; any other
/// value must be an object with only `modes` (`decision name -> off|shadow|active`),
/// `thresholds` (`no`/`yes`, numbers in 0..=1 with no < yes) and `backend` (the model
/// judge that answers the questions; absent means the deterministic rules arm).
pub fn validate(value: Option<&Value>) -> Result<Map<String, Value>, String> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(Map::new());
    };
    let Some(obj) = value.as_object() else {
        return Err("judge must be a JSON object".into());
    };
    if let Some(key) = obj
        .keys()
        .find(|k| !matches!(k.as_str(), "modes" | "thresholds" | "backend"))
    {
        return Err(format!("unknown judge setting {key}"));
    }
    if let Some(modes) = obj.get("modes") {
        let Some(modes) = modes.as_object() else {
            return Err("judge.modes must be a JSON object".into());
        };
        for (decision, mode) in modes {
            if decision.is_empty()
                || decision.len() > 100
                || decision
                    .chars()
                    .any(|c| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_')))
            {
                return Err(format!(
                    "judge.modes has an invalid decision name {decision}"
                ));
            }
            if Mode::parse(mode).is_none() {
                return Err(format!(
                    "judge.modes.{decision} must be off, shadow or active"
                ));
            }
        }
    }
    if let Some(thresholds) = obj.get("thresholds") {
        let Some(thresholds) = thresholds.as_object() else {
            return Err("judge.thresholds must be a JSON object".into());
        };
        if let Some(key) = thresholds
            .keys()
            .find(|k| !matches!(k.as_str(), "no" | "yes"))
        {
            return Err(format!("unknown judge threshold {key}"));
        }
        let mut parsed: Option<(f64, f64)> = None;
        for name in ["no", "yes"] {
            let Some(v) = thresholds.get(name) else {
                continue;
            };
            // serde_json keeps JSON booleans distinct from numbers; only numbers pass.
            let Some(n) = v.as_f64().filter(|n| n.is_finite()) else {
                return Err(format!("judge.thresholds.{name} must be a number"));
            };
            if !(0.0..=1.0).contains(&n) {
                return Err(format!("judge.thresholds.{name} must be between 0 and 1"));
            }
            let (no, yes) = parsed.unwrap_or((DEFAULT_NO, DEFAULT_YES));
            if name == "no" {
                parsed = Some((n, yes));
            } else {
                parsed = Some((no, n));
            }
        }
        if let Some((no, yes)) = parsed {
            if no >= yes {
                return Err("judge.thresholds.no must be less than judge.thresholds.yes".into());
            }
        }
    }
    if let Some(backend) = obj.get("backend") {
        validate_backend(backend)?;
    }
    Ok(obj.clone())
}

/// The judge backends: the deterministic rules arm, a chat model prompted for JSON (`llm`),
/// or any System One server such as TypeSafe's Jev (`jev`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Rules,
    Llm,
    Jev,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BackendKind::Rules => "rules",
            BackendKind::Llm => "llm",
            BackendKind::Jev => "jev",
        }
    }

    pub fn parse(value: &str) -> Option<BackendKind> {
        match value {
            "rules" => Some(BackendKind::Rules),
            "llm" => Some(BackendKind::Llm),
            "jev" => Some(BackendKind::Jev),
            _ => None,
        }
    }
}

pub const TYPESAFE_BASE_URL: &str = "https://api.typesafe.ai/v1/systemone";
pub const JEV_DEFAULT_MODEL: &str = "jev-latest";
pub const DEFAULT_TIMEOUT_MS: i64 = 4000;
pub const MAX_TIMEOUT_MS: i64 = 60000;

#[derive(Debug, Clone)]
pub struct BackendConfig {
    pub kind: BackendKind,
    pub model: String,
    pub base_url: String,
    /// `None` means the default for the backend (TYPESAFE_API_KEY for jev, the session's
    /// provider key for llm). An explicit JSON null means no key at all (a local server).
    pub api_key_env: Option<String>,
    pub timeout_ms: i64,
}

impl Default for BackendConfig {
    fn default() -> Self {
        BackendConfig {
            kind: BackendKind::Rules,
            model: String::new(),
            base_url: String::new(),
            api_key_env: None,
            timeout_ms: DEFAULT_TIMEOUT_MS,
        }
    }
}

fn validate_backend(value: &Value) -> Result<(), String> {
    let Some(obj) = value.as_object() else {
        return Err("judge.backend must be a JSON object".into());
    };
    if let Some(key) = obj.keys().find(|k| {
        !matches!(
            k.as_str(),
            "type" | "model" | "base_url" | "api_key_env" | "timeout_ms"
        )
    }) {
        return Err(format!("unknown judge backend setting {key}"));
    }
    let Some(kind) = obj.get("type").and_then(Value::as_str) else {
        return Err("judge.backend.type must be rules, llm or jev".into());
    };
    if BackendKind::parse(kind).is_none() {
        return Err("judge.backend.type must be rules, llm or jev".into());
    }
    for key in ["model", "base_url", "api_key_env"] {
        let Some(v) = obj.get(key) else { continue };
        let optional_null = key == "api_key_env" && v.is_null();
        if !optional_null && !v.as_str().is_some_and(|s| !s.trim().is_empty()) {
            return Err(format!(
                "judge.backend.{key} must be a non-empty string{}",
                if key == "api_key_env" { " or null" } else { "" }
            ));
        }
    }
    if let Some(timeout) = obj.get("timeout_ms") {
        let Some(ms) = timeout.as_i64() else {
            return Err("judge.backend.timeout_ms must be an integer".into());
        };
        if !(1..=MAX_TIMEOUT_MS).contains(&ms) {
            return Err(format!(
                "judge.backend.timeout_ms must be between 1 and {MAX_TIMEOUT_MS}"
            ));
        }
    }
    Ok(())
}

/// The configured model judge backend. Missing or malformed values fall back to the rules
/// arm (validation rejects malformed settings on load; this is the defensive path).
pub fn backend_for(judge: Option<&Value>) -> BackendConfig {
    let Some(obj) = judge
        .and_then(|j| j.get("backend"))
        .and_then(Value::as_object)
    else {
        return BackendConfig::default();
    };
    if validate_backend(judge.and_then(|j| j.get("backend")).unwrap_or(&Value::Null)).is_err() {
        return BackendConfig::default();
    }
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .and_then(BackendKind::parse)
        .unwrap_or(BackendKind::Rules);
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| match kind {
            BackendKind::Jev => JEV_DEFAULT_MODEL.to_string(),
            _ => String::new(),
        });
    let base_url = obj
        .get("base_url")
        .and_then(Value::as_str)
        .map(|s| s.trim_end_matches('/').to_string())
        .unwrap_or_else(|| match kind {
            BackendKind::Jev => TYPESAFE_BASE_URL.to_string(),
            _ => String::new(),
        });
    let api_key_env = match obj.get("api_key_env") {
        Some(Value::Null) => Some(String::new()),
        Some(Value::String(s)) => Some(s.clone()),
        _ if kind == BackendKind::Jev => Some("TYPESAFE_API_KEY".to_string()),
        _ => None,
    };
    let timeout_ms = obj
        .get("timeout_ms")
        .and_then(Value::as_i64)
        .unwrap_or(DEFAULT_TIMEOUT_MS);
    BackendConfig {
        kind,
        model,
        base_url,
        api_key_env,
        timeout_ms,
    }
}

/// `True`/`False` cut-offs. Anything between them is `Unsure`: the caller does what it
/// would do without a verdict.
#[derive(Debug, Clone, Copy)]
pub struct Thresholds {
    pub no: f64,
    pub yes: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Thresholds {
            no: DEFAULT_NO,
            yes: DEFAULT_YES,
        }
    }
}

impl Thresholds {
    pub fn verdict(&self, probability: f64) -> Verdict {
        if probability >= self.yes {
            Verdict::Yes
        } else if probability <= self.no {
            Verdict::No
        } else {
            Verdict::Unsure
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Yes,
    No,
    Unsure,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Yes => "yes",
            Verdict::No => "no",
            Verdict::Unsure => "unsure",
        }
    }
}

/// The validated thresholds in a `judge` block (defaults 0.2/0.8 when absent).
pub fn thresholds_for(judge: Option<&Value>) -> Thresholds {
    let mut t = Thresholds::default();
    let Some(obj) = judge
        .and_then(|j| j.get("thresholds"))
        .and_then(Value::as_object)
    else {
        return t;
    };
    if let Some(no) = obj.get("no").and_then(Value::as_f64) {
        t.no = no;
    }
    if let Some(yes) = obj.get("yes").and_then(Value::as_f64) {
        t.yes = yes;
    }
    if t.no >= t.yes {
        return Thresholds::default();
    }
    t
}

/// The ledger name of a backend: `rules`, `llm:<model>` or `jev:<model>`.
pub fn backend_label(cfg: &BackendConfig, session_model: &str) -> String {
    match cfg.kind {
        BackendKind::Rules => "rules".to_string(),
        BackendKind::Llm => {
            let model = if cfg.model.is_empty() {
                session_model
            } else {
                &cfg.model
            };
            format!("llm:{model}")
        }
        BackendKind::Jev => format!("jev:{}", cfg.model),
    }
}
/// The mode in effect for `decision` under a merged `judge` value. Anything missing or
/// unrecognized is Off, the conservative fallback.
pub fn mode_for(judge: Option<&Value>, decision: &str) -> Mode {
    let Some(modes) = judge
        .and_then(|j| j.get("modes"))
        .and_then(Value::as_object)
    else {
        return Mode::Off;
    };
    modes
        .get(decision)
        .or_else(|| modes.get("default"))
        .and_then(Mode::parse)
        .unwrap_or(Mode::Off)
}

/// The outcome of the test-log decision for one tool result.
#[derive(Debug, Clone)]
pub struct TestLogDecision {
    pub mode: Mode,
    /// "applied" (active, fold used), "would-fold" (shadow, fold computed only), or the
    /// plan's refusal reason: "unsupported-log", "no-candidates", "below-floor".
    pub outcome: &'static str,
    pub applied: bool,
    pub plan: testlog::Plan,
}

/// Decide whether to fold a bash result. `off` does no work at all; `shadow` runs the
/// same planning as `active` so the ledger reflects what active would have done.
pub fn test_log(
    mode: Mode,
    command: &str,
    output: &str,
    full_output: &str,
) -> Option<TestLogDecision> {
    if mode == Mode::Off || !testlog::is_test_command(command) {
        // Not a test command: no decision to record. In the 2026-12-21 shadow trial
        // 94 of 95 test-log ledger rows were "unsupported-log" for ordinary commands
        // (ls/cat/python …), drowning the rows that carry signal. A test command whose
        // output is not recognized still records "unsupported-log" below.
        return None;
    }
    let plan = testlog::plan(command, output, full_output);
    test_log_plan(mode, plan)
}

/// Wrap an already planned test-log fold in the decision shape the caller records and applies.
pub fn test_log_plan(mode: Mode, plan: testlog::Plan) -> Option<TestLogDecision> {
    if mode == Mode::Off {
        return None;
    }
    let (outcome, applied) = match (&plan.text, plan.reason) {
        (Some(_), _) if mode == Mode::Active => ("applied", true),
        (Some(_), _) => ("would-fold", false),
        (None, Some(reason)) => (reason, false),
        (None, None) => ("no-candidates", false),
    };
    Some(TestLogDecision {
        mode,
        outcome,
        applied,
        plan,
    })
}

/// The outcome of the turn-completion gate for one normal end of a turn.
#[derive(Debug, Clone)]
pub struct CompletionGate {
    pub mode: Mode,
    /// "applied" (active nudge appended), "would-nudge" (shadow), or "done".
    pub outcome: &'static str,
    pub applied: bool,
    pub reason: &'static str,
    pub decision: turngate::CompletionDecision,
    pub edited: bool,
    pub ran_command_after_last_edit: bool,
}

/// Decide whether the end-of-turn completion gate would nudge. `off` does nothing; `shadow`
/// computes the same decision as `active` but never applies it. At most one completion nudge is
/// allowed per user message (`already_nudged`), and no nudge is applied (or reported as
/// actionable in shadow) when `can_continue` is false because the next model call would stop.
pub fn completion(
    mode: Mode,
    user_message: &str,
    final_message: &str,
    edited: bool,
    ran_command_after_last_edit: bool,
    already_nudged: bool,
    can_continue: bool,
) -> Option<CompletionGate> {
    if mode == Mode::Off {
        return None;
    }
    let decision = turngate::completion(
        user_message,
        final_message,
        edited,
        ran_command_after_last_edit,
    );
    let wants = decision.outcome == turngate::CompletionOutcome::Nudge && !already_nudged;
    let (outcome, applied, reason) = if wants && !can_continue {
        ("done", false, "budget-exhausted")
    } else if wants {
        if mode == Mode::Active {
            ("applied", true, decision.reason)
        } else {
            ("would-nudge", false, decision.reason)
        }
    } else {
        let reason = if decision.outcome == turngate::CompletionOutcome::Nudge {
            "already-nudged"
        } else {
            decision.reason
        };
        ("done", false, reason)
    };
    Some(CompletionGate {
        mode,
        outcome,
        applied,
        reason,
        decision,
        edited,
        ran_command_after_last_edit,
    })
}

/// The outcome of the turn-continuation gate for one normal end of a turn.
#[derive(Debug, Clone)]
pub struct ContinueGate {
    pub mode: Mode,
    /// "applied" (active continuation note appended), "would-continue" (shadow), or "end".
    pub outcome: &'static str,
    pub applied: bool,
    pub reason: &'static str,
    pub decision: turngate::ContinueDecision,
    pub continuations: u32,
    pub max_continuations: u32,
}

/// Decide whether the end-of-turn continuation gate would prompt the model to carry out the
/// step it just promised. The per-user-message continuation budget and the loop budget
/// (`can_continue`, false when the next model call would stop) are enforced for active and
/// reported in shadow; `off` does nothing.
pub fn continuation(
    mode: Mode,
    user_message: &str,
    final_message: &str,
    continuations: u32,
    max_continuations: u32,
    can_continue: bool,
) -> Option<ContinueGate> {
    if mode == Mode::Off {
        return None;
    }
    let decision = turngate::continuation(user_message, final_message);
    let wants = decision.outcome == turngate::ContinueOutcome::Promised;
    let allowed = wants && continuations < max_continuations;
    let (outcome, applied, reason) = if wants && !allowed {
        ("end", false, "max-continuations")
    } else if allowed && !can_continue {
        ("end", false, "budget-exhausted")
    } else if allowed {
        if mode == Mode::Active {
            ("applied", true, decision.reason)
        } else {
            ("would-continue", false, decision.reason)
        }
    } else {
        ("end", false, decision.reason)
    };
    Some(ContinueGate {
        mode,
        outcome,
        applied,
        reason,
        decision,
        continuations,
        max_continuations,
    })
}

/// The outcome of the context-forget decision for one outgoing request.
#[derive(Debug, Clone)]
pub struct ForgetGate {
    pub mode: Mode,
    /// "applied" (active tombstones in the wire copy), "would-forget" (shadow), or the reason
    /// no result was selected: "below-usage-threshold", "no-context-window", "no-candidates".
    pub outcome: &'static str,
    pub applied: bool,
    pub reason: &'static str,
    pub usage_percent: Option<i64>,
    pub candidates: Vec<forget::Candidate>,
    pub original_chars: usize,
    pub saved_chars: usize,
    /// CCR entry-storage candidates (any tool, size-gated), disjoint from
    /// `candidates`: a result selected for storage is not also tombstoned.
    pub ccr_candidates: Vec<forget::Candidate>,
    pub ccr_saved_chars: usize,
}

/// Decide which results to shrink in the outgoing request: old bash results
/// become tombstones (age/usage-gated) and large results from any tool
/// become CCR stored placeholders (size-gated at entry). `off` does nothing;
/// `shadow` runs the same rules as `active` and records what would happen
/// without changing the request or writing archives. `remembered` /
/// `remembered_ccr` are call ids already shrunk by earlier active requests;
/// they stay selected even when the rules thresholds no longer cross.
pub fn context_forget(
    mode: Mode,
    items: &[Value],
    last_context_tokens: i64,
    context_window: Option<i64>,
    compaction_threshold: Option<i64>,
    remembered: &HashSet<String>,
    remembered_ccr: &HashSet<String>,
) -> Option<ForgetGate> {
    if mode == Mode::Off {
        return None;
    }
    let ccr_candidates = forget::analyze_ccr(items, remembered_ccr);
    let ccr_ids: HashSet<&str> = ccr_candidates.iter().map(|c| c.call_id.as_str()).collect();
    let analysis = forget::analyze(
        items,
        last_context_tokens,
        context_window,
        compaction_threshold,
        remembered,
    );
    let candidates: Vec<forget::Candidate> = analysis
        .candidates
        .into_iter()
        .filter(|c| !ccr_ids.contains(c.call_id.as_str()))
        .collect();
    let original_chars = candidates.iter().map(|c| c.original_chars).sum();
    let saved_chars = candidates.iter().map(|c| c.saved_chars).sum();
    let ccr_saved_chars = ccr_candidates.iter().map(|c| c.saved_chars).sum();
    let (outcome, applied) = if candidates.is_empty() && ccr_candidates.is_empty() {
        (analysis.reason, false)
    } else if mode == Mode::Active {
        ("applied", true)
    } else {
        ("would-forget", false)
    };
    Some(ForgetGate {
        mode,
        outcome,
        applied,
        reason: analysis.reason,
        usage_percent: analysis.usage_percent,
        candidates,
        original_chars,
        saved_chars,
        ccr_candidates,
        ccr_saved_chars,
    })
}

/// `compact.suggest` triggers at this share of the compaction threshold (or, without
/// compaction configured, of the context window): late enough to matter, early enough
/// that a logical boundary can still be chosen before compaction fires mid-task.
pub const COMPACT_SUGGEST_PERCENT: i64 = 85;
/// Below-threshold rows are only ledgered once usage crosses this share, so the ledger
/// is not filled with a row per model call for most of a session's life.
pub const COMPACT_SUGGEST_LEDGER_PERCENT: i64 = 50;
/// Context growth required before suggesting again after a size-triggered suggestion.
pub const COMPACT_SUGGEST_REMIND_TOKENS: i64 = 60_000;
/// Tool-call signal: first suggestion at this many calls in the session, then every
/// `COMPACT_SUGGEST_TOOL_STEP` more.
pub const COMPACT_SUGGEST_TOOL_CALLS: i64 = 50;
pub const COMPACT_SUGGEST_TOOL_STEP: i64 = 25;

/// In-session reminder state for `compact.suggest`. Not persisted: a restart resets
/// the reminder spacing, which at worst repeats one suggestion.
#[derive(Debug, Clone, Default)]
pub struct CompactSuggestState {
    pub last_suggested_tokens: Option<i64>,
    pub last_suggested_tool_calls: Option<i64>,
}

/// The outcome of the compact-suggest decision for one outgoing request.
#[derive(Debug, Clone)]
pub struct CompactSuggestGate {
    pub mode: Mode,
    /// "applied" (active, note injected), "would-suggest" (shadow),
    /// "below-threshold", or "suppressed-reminder-interval".
    pub outcome: &'static str,
    pub applied: bool,
    /// Whether this evaluation should write a ledger row. Below-threshold rows are
    /// only recorded past `COMPACT_SUGGEST_LEDGER_PERCENT`; suppressed reminders
    /// are not recorded at all.
    pub record: bool,
    /// "size", "tool-count", "both", or "none".
    pub signal: &'static str,
    pub context_tokens: i64,
    /// The compaction threshold in effect, if compaction is configured.
    pub compaction_threshold: Option<i64>,
    /// The token count at which the size signal fires (85% of the compaction
    /// threshold, or of the context window without compaction).
    pub suggest_threshold: Option<i64>,
    /// Tokens left before the compaction threshold (or window); negative past it.
    pub headroom: Option<i64>,
    pub tool_calls: i64,
}

/// Decide whether to suggest compacting now. Deterministic, no model call: the size
/// signal fires at 85% of the compaction threshold (context window as fallback, no
/// base means no size signal), the tool-count signal at 50 calls then every 25 more.
/// Re-suggestions are spaced by 60k tokens of growth (size) or the tool step.
/// `shadow` records what would happen without injecting anything.
pub fn compact_suggest(
    mode: Mode,
    state: &mut CompactSuggestState,
    context_tokens: i64,
    compaction_threshold: Option<i64>,
    context_window: Option<i64>,
    tool_calls: i64,
) -> Option<CompactSuggestGate> {
    if mode == Mode::Off {
        return None;
    }
    let tokens = context_tokens.max(0);
    let calls = tool_calls.max(0);
    let base = compaction_threshold
        .filter(|t| *t > 0)
        .or_else(|| context_window.filter(|w| *w > 0));
    let suggest_threshold = base.map(|b| b * COMPACT_SUGGEST_PERCENT / 100);
    let size_hit = suggest_threshold.is_some_and(|t| tokens >= t);
    let size_fresh = size_hit
        && state
            .last_suggested_tokens
            .is_none_or(|last| tokens >= last + COMPACT_SUGGEST_REMIND_TOKENS);
    let tool_hit = calls >= COMPACT_SUGGEST_TOOL_CALLS
        && state
            .last_suggested_tool_calls
            .is_none_or(|last| calls >= last + COMPACT_SUGGEST_TOOL_STEP);
    let signal = match (size_fresh, tool_hit) {
        (true, true) => "both",
        (true, false) => "size",
        (false, true) => "tool-count",
        (false, false) => "none",
    };
    let (outcome, applied, record) = if signal != "none" {
        state.last_suggested_tokens = Some(tokens);
        if tool_hit {
            state.last_suggested_tool_calls = Some(calls);
        }
        if mode == Mode::Active {
            ("applied", true, true)
        } else {
            ("would-suggest", false, true)
        }
    } else if size_hit {
        // Past the suggest point but inside the reminder spacing: stay quiet.
        ("suppressed-reminder-interval", false, false)
    } else {
        let record = base.is_some_and(|b| tokens * 100 >= b * COMPACT_SUGGEST_LEDGER_PERCENT);
        ("below-threshold", false, record)
    };
    Some(CompactSuggestGate {
        mode,
        outcome,
        applied,
        record,
        signal,
        context_tokens: tokens,
        compaction_threshold: compaction_threshold.filter(|t| *t > 0),
        suggest_threshold,
        headroom: base.map(|b| b - tokens),
        tool_calls: calls,
    })
}

/// In-session accounting state for `context.fold`. Not persisted: a restart
/// resets the growth baseline, which at worst repeats one ledger row.
#[derive(Debug, Clone, Default)]
pub struct FoldState {
    pub last_recorded_tokens: Option<i64>,
}

/// The outcome of the context-fold accounting decision for one request.
#[derive(Debug, Clone)]
pub struct FoldGate {
    pub mode: Mode,
    /// "would-nudge" (a foldable range exists), "no-candidates", or
    /// "below-growth-step" (not enough growth since the last row).
    pub outcome: &'static str,
    /// Always false in P0: no fold tool is offered, nothing is injected.
    pub applied: bool,
    pub record: bool,
    pub context_tokens: i64,
    pub analysis: fold::Analysis,
}

/// Account what a model-driven fold could save, on a growth trigger: one row
/// per `fold::GROWTH_STEP_TOKENS` of context growth (the nudge cadence the
/// mechanism would use), never per model call. Deterministic, no model call,
/// no model-visible change in any mode.
pub fn context_fold(
    mode: Mode,
    state: &mut FoldState,
    items: &[Value],
    context_tokens: i64,
) -> Option<FoldGate> {
    if mode == Mode::Off {
        return None;
    }
    let tokens = context_tokens.max(0);
    let due = tokens >= fold::GROWTH_STEP_TOKENS
        && state
            .last_recorded_tokens
            .is_none_or(|last| tokens >= last + fold::GROWTH_STEP_TOKENS);
    if !due {
        return Some(FoldGate {
            mode,
            outcome: "below-growth-step",
            applied: false,
            record: false,
            context_tokens: tokens,
            analysis: fold::analyze(&[]),
        });
    }
    state.last_recorded_tokens = Some(tokens);
    let analysis = fold::analyze(items);
    let outcome = if analysis.would_save_tokens > 0 {
        "would-nudge"
    } else {
        "no-candidates"
    };
    Some(FoldGate {
        mode,
        outcome,
        applied: false,
        record: true,
        context_tokens: tokens,
        analysis,
    })
}

/// Append one decision to `<session>/log/judge.jsonl`. A write failure is ignored: the
/// ledger never changes what the model sees.
pub fn append(log_dir: &Path, record: &Value) {
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("judge.jsonl"))
    else {
        return;
    };
    // Streamed: no intermediate String for the record.
    if serde_json::to_writer(&mut file, record).is_err() {
        let _ = file.write_all(b"null");
    }
    let _ = file.write_all(b"\n");
}

/// One decision's ledger totals, for `freehand judge`.
#[derive(Debug, Default, PartialEq)]
pub struct DecisionSummary {
    pub total: usize,
    pub applied: usize,
    pub saved_chars: i64,
    pub outcomes: BTreeMap<String, usize>,
}

/// Aggregate judge ledger records (already parsed JSON lines). Records without a
/// string `decision` are skipped; `saved_chars` sums only positive values, so a
/// shadow `would-*` row counts what active mode would have saved.
pub fn summarize<'a>(
    records: impl Iterator<Item = &'a Value>,
) -> BTreeMap<String, DecisionSummary> {
    let mut out: BTreeMap<String, DecisionSummary> = BTreeMap::new();
    for record in records {
        let Some(decision) = record.get("decision").and_then(Value::as_str) else {
            continue;
        };
        let entry = out.entry(decision.to_string()).or_default();
        entry.total += 1;
        if record.get("applied").and_then(Value::as_bool) == Some(true) {
            entry.applied += 1;
        }
        if let Some(saved) = record.get("saved_chars").and_then(Value::as_i64) {
            if saved > 0 {
                entry.saved_chars += saved;
            }
        }
        let outcome = record
            .get("outcome")
            .and_then(Value::as_str)
            .unwrap_or("(none)");
        *entry.outcomes.entry(outcome.to_string()).or_insert(0) += 1;
    }
    out
}

/// Human-readable ledger summary lines, decisions in name order, outcomes by
/// count descending then name.
pub fn summary_lines(summary: &BTreeMap<String, DecisionSummary>) -> Vec<String> {
    let mut lines = Vec::new();
    for (decision, entry) in summary {
        let mut outcomes: Vec<(&String, &usize)> = entry.outcomes.iter().collect();
        outcomes.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        let parts: Vec<String> = outcomes
            .iter()
            .map(|(name, count)| format!("{name} {count}"))
            .collect();
        let mut line = format!("{decision}: {} ({})", entry.total, parts.join(", "));
        if entry.applied > 0 {
            line += &format!(", applied {}", entry.applied);
        }
        if entry.saved_chars > 0 {
            line += &format!(", saved_chars {}", entry.saved_chars);
        }
        lines.push(line);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_are_all_off() {
        let d = Value::Object(defaults());
        assert_eq!(mode_for(Some(&d), TEST_LOG), Mode::Off);
        assert_eq!(mode_for(Some(&d), COMPLETION), Mode::Off);
        assert_eq!(mode_for(Some(&d), CONTINUE), Mode::Off);
        assert_eq!(mode_for(Some(&d), FORGET), Mode::Off);
        assert_eq!(mode_for(Some(&d), COMPACT_SUGGEST), Mode::Off);
        assert_eq!(mode_for(Some(&d), "some.other"), Mode::Off);
        assert_eq!(mode_for(None, TEST_LOG), Mode::Off);
        assert_eq!(d["thresholds"]["no"], json!(0.2));
        assert_eq!(d["thresholds"]["yes"], json!(0.8));
    }

    #[test]
    fn mode_selection_prefers_the_decision_over_default() {
        let j = json!({"modes": {"default": "shadow", TEST_LOG: "active"}});
        assert_eq!(mode_for(Some(&j), TEST_LOG), Mode::Active);
        assert_eq!(mode_for(Some(&j), "other"), Mode::Shadow);
        let j = json!({"modes": {"default": "bogus", TEST_LOG: "shadow"}});
        assert_eq!(mode_for(Some(&j), TEST_LOG), Mode::Shadow);
        assert_eq!(mode_for(Some(&json!({})), TEST_LOG), Mode::Off);
    }

    #[test]
    fn validate_accepts_partial_blocks_and_rejects_bad_shapes() {
        assert!(validate(None).unwrap().is_empty());
        assert!(validate(Some(&Value::Null)).unwrap().is_empty());
        let ok = json!({"modes": {TEST_LOG: "shadow"}});
        assert_eq!(
            validate(Some(&ok)).unwrap(),
            ok.as_object().unwrap().clone()
        );
        let ok = json!({"modes": {"default": "off"}, "thresholds": {"no": 0.1, "yes": 0.9}});
        assert!(validate(Some(&ok)).is_ok());

        assert!(validate(Some(&json!("shadow"))).is_err());
        assert!(validate(Some(&json!({"unknown": 1}))).is_err());
        assert!(validate(Some(&json!({"modes": "shadow"}))).is_err());
        assert!(validate(Some(&json!({"modes": {TEST_LOG: "always"}}))).is_err());
        assert!(validate(Some(&json!({"modes": {"bad name": "off"}}))).is_err());
        assert!(validate(Some(&json!({"thresholds": {"no": "0.2"}}))).is_err());
        assert!(validate(Some(&json!({"thresholds": {"no": true}}))).is_err());
        assert!(validate(Some(&json!({"thresholds": {"no": -0.1}}))).is_err());
        assert!(validate(Some(&json!({"thresholds": {"yes": 1.5}}))).is_err());
        assert!(validate(Some(&json!({"thresholds": {"no": 0.8, "yes": 0.2}}))).is_err());
        assert!(validate(Some(&json!({"thresholds": {"no": 0.5, "yes": 0.5}}))).is_err());
        assert!(validate(Some(&json!({"thresholds": {"maybe": 0.5}}))).is_err());
    }

    #[test]
    fn backend_config_defaults_validate_and_thresholds() {
        let none: Option<&Value> = None;
        let b = backend_for(none);
        assert_eq!(b.kind, BackendKind::Rules);
        assert_eq!(backend_label(&b, "m1"), "rules");

        let llm = json!({"modes": {COMPLETION: "active"}, "backend": {"type": "llm", "model": "cheap-1"}});
        assert!(validate(Some(&llm)).is_ok());
        let b = backend_for(Some(&llm));
        assert_eq!(b.kind, BackendKind::Llm);
        assert_eq!(b.model, "cheap-1");
        assert_eq!(b.timeout_ms, DEFAULT_TIMEOUT_MS);
        assert_eq!(backend_label(&b, "m1"), "llm:cheap-1");
        let llm_default = json!({"backend": {"type": "llm"}});
        let b = backend_for(Some(&llm_default));
        assert_eq!(b.model, "");
        assert_eq!(backend_label(&b, "m1"), "llm:m1");

        let jev = json!({"backend": {"type": "jev", "base_url": "http://127.0.0.1:9/v1/systemone/", "timeout_ms": 1500}});
        assert!(validate(Some(&jev)).is_ok());
        let b = backend_for(Some(&jev));
        assert_eq!(b.kind, BackendKind::Jev);
        assert_eq!(b.model, "jev-latest");
        assert_eq!(b.base_url, "http://127.0.0.1:9/v1/systemone");
        assert_eq!(b.api_key_env.as_deref(), Some("TYPESAFE_API_KEY"));
        assert_eq!(b.timeout_ms, 1500);
        assert_eq!(backend_label(&b, "m1"), "jev:jev-latest");

        let keyless = json!({"backend": {"type": "jev", "api_key_env": null}});
        assert!(validate(Some(&keyless)).is_ok());
        assert_eq!(backend_for(Some(&keyless)).api_key_env.as_deref(), Some(""));

        for bad in [
            json!({"backend": "llm"}),
            json!({"backend": {}}),
            json!({"backend": {"type": "mude"}}),
            json!({"backend": {"type": "llm", "unknown": 1}}),
            json!({"backend": {"type": "llm", "model": ""}}),
            json!({"backend": {"type": "jev", "base_url": "  "}}),
            json!({"backend": {"type": "jev", "timeout_ms": 0}}),
            json!({"backend": {"type": "jev", "timeout_ms": 999999}}),
            json!({"backend": {"type": "jev", "timeout_ms": 1.5}}),
        ] {
            assert!(validate(Some(&bad)).is_err(), "{bad}");
            assert_eq!(backend_for(Some(&bad)).kind, BackendKind::Rules, "{bad}");
        }

        let t = thresholds_for(Some(&json!({"thresholds": {"no": 0.1, "yes": 0.9}})));
        assert_eq!(t.no, 0.1);
        assert_eq!(t.yes, 0.9);
        assert_eq!(t.verdict(0.1), Verdict::No);
        assert_eq!(t.verdict(0.5), Verdict::Unsure);
        assert_eq!(t.verdict(0.9), Verdict::Yes);
    }

    #[test]
    fn test_log_decision_modes() {
        let mut output = String::from("Tests: 2 passed, 2 total\n");
        for i in 0..40 {
            output.push_str(&format!("Progress: {i}%\n"));
        }
        assert!(test_log(Mode::Off, "npm test", &output, "/tmp/o.txt").is_none());

        let shadow = test_log(Mode::Shadow, "npm test", &output, "/tmp/o.txt").unwrap();
        assert_eq!(shadow.outcome, "would-fold");
        assert!(!shadow.applied);
        assert!(shadow.plan.text.is_some());

        let active = test_log(Mode::Active, "npm test", &output, "/tmp/o.txt").unwrap();
        assert_eq!(active.outcome, "applied");
        assert!(active.applied);
        assert!(active.plan.text.is_some());

        // A non-test command records no decision at all (ledger noise in shadow trial).
        assert!(test_log(Mode::Active, "ls", "Tests: 1 passed\n", "/tmp/o.txt").is_none());
        // A test command with unrecognized output still records unsupported-log.
        let none = test_log(Mode::Active, "npm test", "hello\n", "/tmp/o.txt").unwrap();
        assert_eq!(none.outcome, "unsupported-log");
        assert!(!none.applied);
        assert!(none.plan.text.is_none());
    }

    #[test]
    fn completion_gate_respects_mode_and_one_nudge_per_user_message() {
        assert!(completion(Mode::Off, "Fix it", "Fixed it.", true, false, false, true).is_none());

        let shadow = completion(
            Mode::Shadow,
            "Fix it",
            "Fixed it.",
            true,
            false,
            false,
            true,
        )
        .unwrap();
        assert_eq!(shadow.outcome, "would-nudge");
        assert!(!shadow.applied);
        assert_eq!(shadow.reason, "edited-unverified");

        let active = completion(
            Mode::Active,
            "Fix it",
            "Fixed it.",
            true,
            false,
            false,
            true,
        )
        .unwrap();
        assert_eq!(active.outcome, "applied");
        assert!(active.applied);
        assert!(active.edited && !active.ran_command_after_last_edit);

        let again =
            completion(Mode::Active, "Fix it", "Fixed it.", true, false, true, true).unwrap();
        assert_eq!(again.outcome, "done");
        assert_eq!(again.reason, "already-nudged");
        assert!(!again.applied);

        let checked =
            completion(Mode::Active, "Fix it", "Fixed it.", true, true, false, true).unwrap();
        assert_eq!(checked.outcome, "done");
        assert_eq!(checked.reason, "checked-after-edit");

        let exhausted = completion(
            Mode::Active,
            "Fix it",
            "Fixed it.",
            true,
            false,
            false,
            false,
        )
        .unwrap();
        assert_eq!(exhausted.outcome, "done");
        assert_eq!(exhausted.reason, "budget-exhausted");
        assert!(!exhausted.applied);
    }

    #[test]
    fn continue_gate_respects_mode_budget_and_safety() {
        let promise = "I fixed part of it. Let me run the tests next.";
        assert!(continuation(Mode::Off, "Fix it", promise, 0, 2, true).is_none());

        let shadow = continuation(Mode::Shadow, "Fix it", promise, 0, 2, true).unwrap();
        assert_eq!(shadow.outcome, "would-continue");
        assert!(!shadow.applied);
        assert_eq!(shadow.reason, "promised-next-step");

        let active = continuation(Mode::Active, "Fix it", promise, 1, 2, true).unwrap();
        assert_eq!(active.outcome, "applied");
        assert!(active.applied);

        let exhausted = continuation(Mode::Active, "Fix it", promise, 2, 2, true).unwrap();
        assert_eq!(exhausted.outcome, "end");
        assert_eq!(exhausted.reason, "max-continuations");
        assert!(!exhausted.applied);

        let budget = continuation(Mode::Active, "Fix it", promise, 0, 2, false).unwrap();
        assert_eq!(budget.outcome, "end");
        assert_eq!(budget.reason, "budget-exhausted");
        assert!(!budget.applied);

        let ending = continuation(
            Mode::Active,
            "Fix it",
            "Fixed it. I'll push the branch now.",
            0,
            2,
            true,
        )
        .unwrap();
        assert_eq!(ending.outcome, "end");
        assert_eq!(ending.reason, "irreversible");

        let asking = continuation(
            Mode::Active,
            "Fix it",
            "Should I run the tests now?",
            0,
            2,
            true,
        )
        .unwrap();
        assert_eq!(asking.outcome, "end");
        assert_eq!(asking.reason, "go-ahead-needs-model-judge");
    }

    #[test]
    fn context_forget_decision_respects_mode_and_threshold() {
        let output = "x".repeat(6100);
        let items = vec![
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "Start"}]}),
            json!({"type": "function_call", "call_id": "c1", "name": "bash"}),
            json!({"type": "function_call_output", "call_id": "c1", "output": output}),
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "one"}]}),
            json!({"type": "message", "role": "assistant",
                   "content": [{"type": "output_text", "text": "ok"}]}),
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "two"}]}),
        ];
        let remembered = HashSet::new();
        assert!(context_forget(
            Mode::Off,
            &items,
            7500,
            Some(10000),
            None,
            &remembered,
            &remembered
        )
        .is_none());

        let below = context_forget(
            Mode::Shadow,
            &items,
            7000,
            Some(10000),
            None,
            &remembered,
            &remembered,
        )
        .unwrap();
        assert_eq!(below.outcome, "below-usage-threshold");
        assert!(!below.applied);
        assert!(below.candidates.is_empty());

        let shadow = context_forget(
            Mode::Shadow,
            &items,
            7500,
            Some(10000),
            None,
            &remembered,
            &remembered,
        )
        .unwrap();
        assert_eq!(shadow.outcome, "would-forget");
        assert!(!shadow.applied);
        assert_eq!(shadow.reason, "old-tool-results");
        assert_eq!(shadow.usage_percent, Some(75));
        assert_eq!(shadow.candidates.len(), 1);
        assert_eq!(shadow.original_chars, 6100);
        assert!(shadow.saved_chars > 0);

        let active = context_forget(
            Mode::Active,
            &items,
            7500,
            Some(10000),
            None,
            &remembered,
            &remembered,
        )
        .unwrap();
        assert_eq!(active.outcome, "applied");
        assert!(active.applied);
    }

    #[test]
    fn context_forget_ccr_shadow_records_without_applying() {
        // A fresh large result: no age/usage gate for CCR, but shadow still
        // changes nothing and the candidate is disjoint from tombstones.
        let output = "y".repeat(forget::CCR_MIN_CHARS + 100);
        let items = vec![
            json!({"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "Start"}]}),
            json!({"type": "function_call", "call_id": "c1", "name": "spawn_subagent"}),
            json!({"type": "function_call_output", "call_id": "c1", "output": output}),
        ];
        let remembered = HashSet::new();
        let shadow = context_forget(
            Mode::Shadow,
            &items,
            10,
            Some(10000),
            None,
            &remembered,
            &remembered,
        )
        .unwrap();
        assert_eq!(shadow.outcome, "would-forget");
        assert!(!shadow.applied);
        assert!(shadow.candidates.is_empty());
        assert_eq!(shadow.ccr_candidates.len(), 1);
        assert!(shadow.ccr_saved_chars > 0);
    }

    #[test]
    fn compact_suggest_thresholds_and_fallbacks() {
        let mut state = CompactSuggestState::default();
        // Off does nothing.
        assert!(compact_suggest(Mode::Off, &mut state, 999_999, Some(256_000), None, 0).is_none());
        // 85% of the 256k compaction threshold is 217600.
        let below =
            compact_suggest(Mode::Shadow, &mut state, 200_000, Some(256_000), None, 0).unwrap();
        assert_eq!(below.outcome, "below-threshold");
        assert_eq!(below.suggest_threshold, Some(217_600));
        assert_eq!(below.headroom, Some(56_000));
        assert!(
            below.record,
            "past 50% of the threshold, below rows are ledgered"
        );
        let early =
            compact_suggest(Mode::Shadow, &mut state, 100_000, Some(256_000), None, 0).unwrap();
        assert_eq!(early.outcome, "below-threshold");
        assert!(
            !early.record,
            "before 50%, below rows stay out of the ledger"
        );
        let hit =
            compact_suggest(Mode::Shadow, &mut state, 217_600, Some(256_000), None, 0).unwrap();
        assert_eq!(hit.outcome, "would-suggest");
        assert_eq!(hit.signal, "size");
        assert!(!hit.applied);
        assert!(hit.record);
        // No compaction configured: 85% of the context window is the fallback base.
        let mut state = CompactSuggestState::default();
        let hit =
            compact_suggest(Mode::Active, &mut state, 850_000, None, Some(1_000_000), 0).unwrap();
        assert_eq!(hit.outcome, "applied");
        assert!(hit.applied);
        assert_eq!(hit.suggest_threshold, Some(850_000));
        assert_eq!(hit.compaction_threshold, None);
        // Neither configured: no size signal at any size.
        let mut state = CompactSuggestState::default();
        let none = compact_suggest(Mode::Shadow, &mut state, 10_000_000, None, None, 0).unwrap();
        assert_eq!(none.outcome, "below-threshold");
        assert_eq!(none.signal, "none");
        assert!(!none.record);
    }

    #[test]
    fn compact_suggest_reminder_spacing_and_tool_signal() {
        let mut state = CompactSuggestState::default();
        let first =
            compact_suggest(Mode::Shadow, &mut state, 220_000, Some(256_000), None, 0).unwrap();
        assert_eq!(first.outcome, "would-suggest");
        // Growth under 60k: suppressed and not ledgered.
        let again =
            compact_suggest(Mode::Shadow, &mut state, 250_000, Some(256_000), None, 0).unwrap();
        assert_eq!(again.outcome, "suppressed-reminder-interval");
        assert!(!again.record);
        // +60k of growth re-suggests.
        let later =
            compact_suggest(Mode::Shadow, &mut state, 280_000, Some(256_000), None, 0).unwrap();
        assert_eq!(later.outcome, "would-suggest");
        // Tool-count signal: 50, then every +25, independent of size.
        let mut state = CompactSuggestState::default();
        let below = compact_suggest(Mode::Shadow, &mut state, 0, None, None, 49).unwrap();
        assert_eq!(below.outcome, "below-threshold");
        let hit = compact_suggest(Mode::Shadow, &mut state, 0, None, None, 50).unwrap();
        assert_eq!(hit.outcome, "would-suggest");
        assert_eq!(hit.signal, "tool-count");
        let again = compact_suggest(Mode::Shadow, &mut state, 0, None, None, 74).unwrap();
        assert_eq!(again.outcome, "below-threshold");
        let later = compact_suggest(Mode::Shadow, &mut state, 0, None, None, 75).unwrap();
        assert_eq!(later.outcome, "would-suggest");
        assert_eq!(later.signal, "tool-count");
        // Both signals fresh at once.
        let mut state = CompactSuggestState::default();
        let both =
            compact_suggest(Mode::Shadow, &mut state, 220_000, Some(256_000), None, 50).unwrap();
        assert_eq!(both.signal, "both");
    }

    #[test]
    fn ledger_append_writes_one_json_line_per_record() {
        let base = std::env::temp_dir().join(format!("fh-judge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        append(
            &base,
            &json!({"decision": TEST_LOG, "outcome": "would-fold"}),
        );
        append(&base, &json!({"decision": TEST_LOG, "outcome": "applied"}));
        let text = std::fs::read_to_string(base.join("judge.jsonl")).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(
            serde_json::from_str::<Value>(lines[0]).unwrap()["outcome"],
            "would-fold"
        );
        let _ = std::fs::remove_dir_all(&base);
    }
    #[test]
    fn summarize_counts_outcomes_applied_and_saved_chars() {
        let records = [
            json!({"decision": TEST_LOG, "outcome": "would-trim", "applied": false, "saved_chars": 1200}),
            json!({"decision": TEST_LOG, "outcome": "trimmed", "applied": true, "saved_chars": 800}),
            json!({"decision": TEST_LOG, "outcome": "would-trim", "applied": false, "saved_chars": -5}),
            json!({"decision": CONTINUE, "outcome": "end", "applied": false}),
            json!({"outcome": "orphan"}),
        ];
        let summary = summarize(records.iter());
        assert_eq!(summary.len(), 2);
        let test_log = &summary[TEST_LOG];
        assert_eq!(test_log.total, 3);
        assert_eq!(test_log.applied, 1);
        assert_eq!(test_log.saved_chars, 2000);
        assert_eq!(test_log.outcomes["would-trim"], 2);
        let lines = summary_lines(&summary);
        assert_eq!(
            lines[0],
            "tool.admission.test-log: 3 (would-trim 2, trimmed 1), applied 1, saved_chars 2000"
        );
        assert_eq!(lines[1], "turn.continue: 1 (end 1)");
    }

    #[test]
    fn context_fold_accounts_on_growth_steps_and_never_applies() {
        let big = "x".repeat(40_000);
        let mut items = vec![json!({"role": "user", "content": "goal"})];
        for _ in 0..6 {
            items.push(json!({"role": "assistant", "content": big}));
            items.push(json!({"role": "user", "content": "next"}));
        }
        let mut state = FoldState::default();
        assert!(context_fold(Mode::Off, &mut state, &items, 200_000).is_none());
        // Below the first growth step: no row.
        let below = context_fold(Mode::Shadow, &mut state, &items, 49_999).unwrap();
        assert_eq!(below.outcome, "below-growth-step");
        assert!(!below.record);
        // First crossing records would-nudge with a saving estimate.
        let first = context_fold(Mode::Shadow, &mut state, &items, 60_000).unwrap();
        assert_eq!(first.outcome, "would-nudge");
        assert!(first.record);
        assert!(!first.applied);
        assert!(first.analysis.would_save_tokens > 0);
        // Growth under one step: suppressed.
        let again = context_fold(Mode::Shadow, &mut state, &items, 100_000).unwrap();
        assert_eq!(again.outcome, "below-growth-step");
        assert!(!again.record);
        // Active is accounting-only in P0 too (no fold tool yet).
        let active = context_fold(Mode::Active, &mut state, &items, 110_000).unwrap();
        assert_eq!(active.outcome, "would-nudge");
        assert!(!active.applied);
    }
}
