//! Interactive terminal session and the activity display shared with headless runs.
//!
//! Parity port of `src/freehand/ui.py` (microsoft/FreeHand main a5e3ebe). The display is an
//! observer on the runtime: it never changes what the model sees. What happened scrolls up
//! as items: your messages (`› …` on a band), the model's replies (rendered Markdown on the
//! thread), each tool call as a branch with its output under the thread, edits as coloured
//! diffs, and the model's context edits. Interactively the input area at the bottom
//! (tui.InputState, drawn with ratatui) shows what the model is doing right now; Esc or
//! Ctrl-C stops the turn and Ctrl-D quits. The web interface (server/control/workbench)
//! also speaks the service/plan/cost wording and the model-list cache in this module.
//!
//! Where rich/prompt_toolkit did the drawing, this port keeps every print as a deferred
//! block (`LogConsole`): a closure that renders its lines at the width and palette asked
//! for, so a resize, a theme change or ctrl+o draws the log again exactly as the original
//! redraws its Deferred renderables. Headless runs print each block once, to stderr, with
//! the spinner on a terminal.

use std::collections::{HashMap, HashSet};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::agent::{plan_signs, Agent, AgentError};
use crate::brand::{self, Style as BStyle, Text as BText};
use crate::connections::{self, DiscoveryError};
use crate::mcp::truthy;
use crate::meter::Palette;
use crate::snapshots::{SnapshotError, Snapshots};
use crate::tui::Fragments;
use crate::{
    attachments, cli, copilot, export, hooks, inputs, mcp, meter, style, term, tui, usercommands,
};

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
use crate::{auth, providers, session};

/// Offered for a model whose levels are not known.
pub const EFFORTS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];
/// Subscriptions: paid by the month, not by the token.
pub const PLAN_SERVICES: [&str; 2] = ["ChatGPT plan", "GitHub Copilot"];
/// Ends what plan_text says of another address that is sent no key.
pub const NAME_A_KEY: &str = "--api-key-env names one";

fn py_float(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => s.trim().parse().unwrap_or(0.0),
        _ => 0.0,
    }
}

fn kfmt(n: f64) -> String {
    if n >= 1e6 {
        format!("{:.1}M", n / 1e6)
    } else if n >= 1e3 {
        format!("{:.1}K", n / 1e3)
    } else {
        format!("{}", n as i64)
    }
}

pub fn compaction_note(data: &Map<String, Value>) -> String {
    if truthy(data.get("error")) {
        return format!("Context compaction skipped: {}", py_str(data.get("error")));
    }
    let head = if truthy(data.get("fallback")) {
        "Context nearly full, compacted as a fallback"
    } else {
        "Context compacted"
    };
    let thousands = |n: f64| {
        let digits = format!("{}", n as i64);
        let mut out = String::new();
        for (i, c) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i).is_multiple_of(3) {
                out.push(',');
            }
            out.push(c);
        }
        out
    };
    format!(
        "{head}: {} → ~{} tokens; original transcript archived",
        thousands(py_float(data.get("tokens_before"))),
        thousands(py_float(data.get("estimated_tokens_after"))),
    )
}

/// What a context edit did, in tokens: "48.2K → ≈9.6K tokens (-80%)"; in items when no
/// request has reported usage yet.
pub fn edit_note(data: &Map<String, Value>) -> String {
    let t0 = py_float(data.get("tokens_before")) as i64;
    let t1 = data.get("tokens_after_est").filter(|v| !v.is_null());
    let mut note = match t1 {
        Some(t1) if t0 != 0 => {
            let t1 = py_float(Some(t1));
            format!(
                "{} → ≈{} tokens ({:+.0}%)",
                kfmt(t0 as f64),
                kfmt(t1),
                100.0 * (t1 - t0 as f64) / t0 as f64
            )
        }
        _ => format!(
            "{} → {} items",
            py_str(data.get("before")),
            py_str(data.get("after"))
        ),
    };
    let images =
        py_float(data.get("images_after")) as i64 - py_float(data.get("images_before")) as i64;
    if images != 0 {
        note += &format!(
            " · {images:+} image{}",
            if images.abs() != 1 { "s" } else { "" }
        );
    }
    note
}

/// The images a model put into its context to view them: "2 images · 1400×954, 1400×954".
pub fn viewed_note(viewed: &[Value]) -> String {
    let sizes: Vec<String> = viewed
        .iter()
        .map(|v| {
            let v = v.as_object();
            match v.and_then(|v| v.get("w")).filter(|w| truthy(Some(w))) {
                Some(w) => format!("{}×{}", py_str(Some(w)), py_str(v.and_then(|v| v.get("h")))),
                None => format!("{} KB", py_float(v.and_then(|v| v.get("kb"))) as i64),
            }
        })
        .collect();
    let shown = sizes[..sizes.len().min(3)].join(", ")
        + &if sizes.len() > 3 {
            format!(", +{}", sizes.len() - 3)
        } else {
            String::new()
        };
    format!(
        "{} image{} · {shown}",
        viewed.len(),
        if viewed.len() != 1 { "s" } else { "" }
    )
}

pub fn cost_text(agent: &Agent, long: bool) -> String {
    cost_text_meta(&agent.meta, long)
}

pub fn cost_text_meta(meta: &Map<String, Value>, long: bool) -> String {
    if meta.get("cost_known") == Some(&Value::Bool(false))
        || py_float(meta.get("input_tokens")) == 0.0
    {
        return String::new();
    }
    let cost = py_float(meta.get("cost_usd"));
    if meta.get("auth").and_then(Value::as_str) == Some("chatgpt") {
        format!("≈${cost:.2}{}", if long { " at API prices" } else { "" })
    } else {
        format!("${cost:.2}")
    }
}

/// The share of the context window the last request used, or None before the first one.
pub fn context_share(cfg: &Map<String, Value>, meta: &Map<String, Value>) -> Option<f64> {
    let window = py_float(cfg.get("context_window"));
    let used = py_float(meta.get("last_context_tokens"));
    if window != 0.0 && used != 0.0 {
        Some((used / window).min(1.0))
    } else {
        None
    }
}

fn key_text(env: &str) -> String {
    // The key a session signs with, named as /status lists the credentials.
    if !env.is_empty() && std::env::var(env).is_ok_and(|v| !v.is_empty()) {
        format!("{env} in the environment")
    } else if !env.is_empty() && providers::api_key(Some(env)).is_some() {
        format!("{env} saved")
    } else {
        String::new()
    }
}

pub fn urlparse_host(api_base: &str) -> String {
    // urllib.parse.urlparse(...).netloc, or "the server".
    let rest = match api_base.split_once("://") {
        Some((_, rest)) => rest,
        None => api_base,
    };
    let netloc = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if netloc.is_empty() {
        "the server".to_string()
    } else {
        netloc.to_string()
    }
}

/// The service a session's requests go to, in a few words for the sidebar: whose plan or
/// key is being used. *kind* is the credential its last call was signed with, when it has
/// made one.
pub fn service_text(cfg: &Map<String, Value>, kind: &str) -> String {
    let provider = {
        let name = py_str(cfg.get("provider"));
        if name.is_empty() {
            providers::RESPONSES.to_string()
        } else {
            name
        }
    };
    let base = py_str(cfg.get("api_base"))
        .trim_end_matches('/')
        .to_string();
    let own = providers::get_provider(Some(&provider))
        .map(|p| p.api_base().trim_end_matches('/').to_string())
        .unwrap_or_default();
    if provider == providers::COPILOT {
        return "GitHub Copilot".to_string();
    }
    if !base.is_empty() && !own.is_empty() && base != own {
        // A server of the person's own is one service whichever API it is spoken to in.
        return urlparse_host(&base);
    }
    if provider == providers::ANTHROPIC {
        return "Anthropic API".to_string();
    }
    if provider == providers::CHAT {
        for (_, spec) in session::services() {
            let Some(spec) = spec.as_object() else {
                continue;
            };
            if spec.get("provider").and_then(Value::as_str) == Some(provider.as_str())
                && py_str(spec.get("api_base")).trim_end_matches('/') == base
            {
                return format!("{} API", py_str(spec.get("label")));
            }
        }
        return if base.is_empty() {
            "No service set".to_string()
        } else {
            urlparse_host(&base)
        };
    }
    if kind == "chatgpt" || (kind.is_empty() && plan_signs(cfg)) {
        return "ChatGPT plan".to_string();
    }
    "OpenAI API".to_string()
}

/// How this session signs its requests: which credential, and the service when it is not
/// the provider's own (a gateway).
pub fn plan_text(cfg: &Map<String, Value>, meta: &Map<String, Value>) -> String {
    let provider = {
        let name = py_str(cfg.get("provider"));
        if name.is_empty() {
            providers::RESPONSES.to_string()
        } else {
            name
        }
    };
    let env = py_str(cfg.get("api_key_env"));
    let base = py_str(cfg.get("api_base"))
        .trim_end_matches('/')
        .to_string();
    let own = providers::get_provider(Some(&provider))
        .map(|p| p.api_base().trim_end_matches('/').to_string())
        .unwrap_or_default();
    let via = if !base.is_empty() && !own.is_empty() && base != own {
        format!(" via {}", urlparse_host(&base))
    } else {
        String::new()
    };
    // The provider's own key is not sent to another address, so "set OPENAI_API_KEY"
    // would not help there.
    let unnamed = if !via.is_empty() && env.is_empty() {
        format!("no API key{via}: {NAME_A_KEY}")
    } else {
        String::new()
    };
    if provider == providers::ANTHROPIC {
        let key = key_text(&env);
        if !key.is_empty() {
            return format!("Anthropic API{via} · {key}");
        }
        if !unnamed.is_empty() {
            return format!("Anthropic API · {unnamed}");
        }
        return "Anthropic API · no key: freehand login anthropic".to_string();
    }
    if provider == providers::COPILOT {
        return "Using GitHub Copilot subscription (official SDK)".to_string();
    }
    if provider == providers::CHAT {
        let base = py_str(cfg.get("api_base"));
        let base = if base.is_empty() {
            "set api_base".to_string()
        } else {
            base
        };
        let key = key_text(&env);
        return format!(
            "{base} · {}",
            if key.is_empty() { "no API key" } else { &key }
        );
    }
    let kind = py_str(meta.get("auth"));
    if kind == "chatgpt" || (kind.is_empty() && plan_signs(cfg)) {
        return format!("Using ChatGPT plan · Manage usage: {}", auth::USAGE_URL);
    }
    let key = key_text(&env);
    if !key.is_empty() {
        return format!("Using {key}{via}");
    }
    if kind == "api_key" {
        return format!("Using an API key{via}");
    }
    if !unnamed.is_empty() {
        let mut chars = unnamed.chars();
        let first = chars.next().unwrap_or_default().to_uppercase().to_string();
        return format!("{first}{}", chars.collect::<String>());
    }
    "Not signed in: /login, or set OPENAI_API_KEY".to_string()
}

/// The text of a message the person sent (any provider's format); "" for other items.
pub fn user_item_text(item: &Value) -> String {
    let Some(item) = item.as_object() else {
        return String::new();
    };
    if item.get("role").and_then(Value::as_str) != Some("user") {
        return String::new();
    }
    match item.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|b| b.as_object())
            .map(|b| py_str(b.get("text")))
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

/// A bash result as (output, succeeded, status such as "2.0s" or "exit 1 · 2.0s").
pub fn bash_parts(result: &str) -> (String, bool, String) {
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

/// What the model had written of a reply when it was stopped, as an item of its transcript
/// in *provider*'s format (None for one this does not know).
pub fn said_item(provider: &str, text: &str) -> Option<Value> {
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

pub fn effort_label(effort: &str, offered: &[String]) -> String {
    // How a level is called: "none" is thinking off, and a model that only turns thinking
    // on or off has on/off.
    if effort == "none" {
        return "off".to_string();
    }
    if offered == ["none", "high"] && effort == "high" {
        "on".to_string()
    } else {
        effort.to_string()
    }
}

pub fn efforts_text(offered: &[String]) -> String {
    let names: Vec<String> = offered.iter().map(|e| effort_label(e, offered)).collect();
    if names.len() == 1 {
        names[0].clone()
    } else {
        format!(
            "{} or {}",
            names[..names.len() - 1].join(", "),
            names[names.len() - 1]
        )
    }
}

// ---- the model list behind the picker ---------------------------------------------------- //
// A gateway's model list takes seconds to fetch, and a picker that waits for it feels
// broken: what was fetched is kept for the process (per service, not per key value) and
// shown at once, and fetched again behind it when old.

pub const MODELS_FRESH_S: f64 = 600.0;
/// Off in tests: a fetch nobody asked for would reach fake servers.
pub static WARM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

type ModelsKey = Vec<String>;
type ModelsSeen = HashMap<ModelsKey, (f64, Vec<String>)>;
static MODELS_SEEN: Mutex<Option<ModelsSeen>> = Mutex::new(None);
static MODELS_WARMING: Mutex<Option<HashSet<ModelsKey>>> = Mutex::new(None);

fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn models_key(cfg: &Map<String, Value>) -> ModelsKey {
    if let Some(gw) = cfg.get("gateway").filter(|v| truthy(Some(v))) {
        let gw = gw.as_object().cloned().unwrap_or_default();
        // json.dumps(gw, sort_keys=True): the gateway as a whole, keys sorted.
        let sorted: Map<String, Value> = {
            let mut pairs: Vec<(String, Value)> = gw.clone().into_iter().collect();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            pairs.into_iter().collect()
        };
        return vec![
            "gateway".to_string(),
            py_str(gw.get("api_base")),
            py_str(gw.get("api_key_env")),
            Value::Object(sorted).to_string(),
        ];
    }
    vec![
        {
            let name = py_str(cfg.get("provider"));
            if name.is_empty() {
                providers::RESPONSES.to_string()
            } else {
                name
            }
        },
        py_str(cfg.get("api_base")),
        py_str(cfg.get("api_key_env")),
        {
            let auth = py_str(cfg.get("auth"));
            if auth.is_empty() {
                "auto".to_string()
            } else {
                auth
            }
        },
    ]
}

/// An opaque picker identity: connection edits invalidate lists without exposing
/// connection details.
pub fn models_scope(cfg: &Map<String, Value>) -> String {
    let connection = cfg
        .get("connection_id")
        .cloned()
        .unwrap_or_else(|| json!("current"));
    let identity = json!([connection, models_key(cfg)]);
    // json.dumps(identity) with default separators, as Python spells it.
    let text = identity.to_string().replace(',', ", ").replace(':', ": ");
    let digest = Sha256::digest(text.as_bytes());
    crate::osutil::hex_lower(&digest)
}

fn fetch_models(cfg: &Map<String, Value>) -> Result<Vec<String>, DiscoveryError> {
    // connections::list_models is ui._fetch_models (see its module docs).
    let cfg = cfg.clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|_| DiscoveryError::Unknown)?;
    runtime.block_on(connections::list_models(&cfg))
}

/// The models a session with this config can switch to, fetched now (and kept for
/// models_now).
pub fn list_models(cfg: &Map<String, Value>) -> Result<Vec<String>, DiscoveryError> {
    let got = fetch_models(cfg)?;
    MODELS_SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(models_key(cfg), (now_s(), got.clone()));
    Ok(got)
}

/// The list at once when it was fetched before (fetched again in the background when old),
/// else fetched now.
pub fn models_seen(cfg: &Map<String, Value>) -> bool {
    MODELS_SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|seen| seen.contains_key(&models_key(cfg)))
}

pub fn models_now(cfg: &Map<String, Value>) -> Result<Vec<String>, DiscoveryError> {
    let hit = MODELS_SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|seen| seen.get(&models_key(cfg)).cloned());
    match hit {
        None => list_models(cfg),
        Some((_, models)) => {
            warm_models(cfg);
            Ok(models)
        }
    }
}

/// The models a picker offers: the connection's saved list when it has one, else discovery
/// now.
pub fn offered_models(cfg: &Map<String, Value>) -> Result<Vec<String>, DiscoveryError> {
    match connections::saved_models(cfg) {
        Some(saved) => Ok(saved),
        None => models_now(cfg),
    }
}

/// Fetch the list in the background unless it is fresh or on its way, so a picker opens
/// without waiting.
pub fn warm_models(cfg: &Map<String, Value>) {
    let key = models_key(cfg);
    {
        let seen = MODELS_SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let fresh = seen
            .as_ref()
            .and_then(|seen| seen.get(&key))
            .is_some_and(|(at, _)| now_s() - at < MODELS_FRESH_S);
        let mut warming = MODELS_WARMING.lock().unwrap_or_else(|e| e.into_inner());
        let warming = warming.get_or_insert_with(HashSet::new);
        if !WARM.load(std::sync::atomic::Ordering::SeqCst) || warming.contains(&key) || fresh {
            return;
        }
        warming.insert(key.clone());
    }
    let cfg = cfg.clone();
    std::thread::Builder::new()
        .name("freehand-models".into())
        .spawn(move || {
            let _ = list_models(&cfg);
            if let Some(warming) = MODELS_WARMING
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
            {
                warming.remove(&key);
            }
        })
        .ok();
}

/// A model list for the browser (the connection's saved list when it has one), with the
/// reasoning efforts each listed model takes at this service.
pub fn models_reply(cfg: &Map<String, Value>) -> Result<Map<String, Value>, DiscoveryError> {
    let models = offered_models(cfg)?;
    let mut efforts = Map::new();
    for name in &models {
        efforts.insert(name.clone(), json!(session::model_efforts(cfg, Some(name))));
    }
    let mut out = Map::new();
    out.insert("models".into(), json!(models));
    out.insert(
        "current".into(),
        cfg.get("model").cloned().unwrap_or(Value::Null),
    );
    out.insert("models_scope".into(), json!(models_scope(cfg)));
    out.insert("efforts".into(), Value::Object(efforts));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn service_and_plan_wording() {
        assert_eq!(
            service_text(&cfg(json!({"provider": "copilot"})), ""),
            "GitHub Copilot"
        );
        assert_eq!(
            service_text(&cfg(json!({"provider": "anthropic"})), ""),
            "Anthropic API"
        );
        assert_eq!(
            service_text(
                &cfg(
                    json!({"provider": "openai-chat", "api_base": "https://openrouter.ai/api/v1"})
                ),
                ""
            ),
            "OpenRouter API"
        );
        assert_eq!(
            service_text(
                &cfg(
                    json!({"provider": "openai-responses", "api_base": "http://127.0.0.1:9999/v1"})
                ),
                ""
            ),
            "127.0.0.1:9999"
        );
        assert_eq!(service_text(&cfg(json!({})), "chatgpt"), "ChatGPT plan");
        assert_eq!(
            plan_text(&cfg(json!({"provider": "copilot"})), &Map::new()),
            "Using GitHub Copilot subscription (official SDK)"
        );
        assert_eq!(
            plan_text(
                &cfg(json!({"provider": "openai-chat", "api_base": "http://x/v1"})),
                &Map::new()
            ),
            "http://x/v1 · no API key"
        );
    }

    #[test]
    fn status_payload_has_the_twelve_keys() {
        let cfg_map = cfg(json!({
            "model": "gpt-6.1-sol", "provider": "openai-responses",
            "reasoning_effort": "high", "context_window": 400000,
        }));
        let meta = cfg(json!({
            "t0": 1000.0, "last_context_tokens": 1234, "input_tokens": 2000,
            "output_tokens": 300, "cost_usd": 0.25, "status": "idle",
        }));
        let payload = status_payload(
            Path::new("/sessions/abc123"),
            Path::new("/work/project"),
            &cfg_map,
            &meta,
            1061.26,
        );
        let keys: Vec<&str> = payload.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "session",
                "cwd",
                "model",
                "provider",
                "effort",
                "last_context_tokens",
                "context_window",
                "input_tokens",
                "output_tokens",
                "cost_usd",
                "elapsed_s",
                "status",
            ]
        );
        assert_eq!(payload["session"], json!("abc123"));
        assert_eq!(payload["cwd"], json!("/work/project"));
        assert_eq!(payload["model"], json!("gpt-6.1-sol"));
        assert_eq!(payload["provider"], json!("openai-responses"));
        assert_eq!(payload["effort"], json!("high"));
        assert_eq!(payload["last_context_tokens"], json!(1234));
        assert_eq!(payload["context_window"], json!(400000));
        assert_eq!(payload["elapsed_s"], json!(61.3));
        assert_eq!(payload["status"], json!("idle"));
        // Nothing known yet: counts and cost default, the rest is null, elapsed unknown.
        let payload = status_payload(
            Path::new("/s/x"),
            Path::new("/w"),
            &Map::new(),
            &Map::new(),
            5.0,
        );
        assert_eq!(payload["last_context_tokens"], json!(0));
        assert_eq!(payload["input_tokens"], json!(0));
        assert_eq!(payload["output_tokens"], json!(0));
        assert_eq!(payload["cost_usd"], json!(0.0));
        assert_eq!(payload["model"], Value::Null);
        assert_eq!(payload["elapsed_s"], Value::Null);
        assert_eq!(payload["status"], Value::Null);
    }

    #[test]
    fn efforts_and_scope() {
        assert_eq!(efforts_text(&["low".into(), "high".into()]), "low or high");
        assert_eq!(efforts_text(&["none".into(), "high".into()]), "off or on");
        let a = models_scope(&cfg(json!({"provider": "anthropic"})));
        let b = models_scope(&cfg(json!({"provider": "anthropic"})));
        assert_eq!(a, b);
        assert_eq!(a.len(), 64);
    }
}

// ---- commands and wording ---------------------------------------------------------------------------------------- //

/// The commands as /help groups them; the `/` menu lists them in this order.
pub const COMMAND_GROUPS: &[(&str, &[(&str, &str)])] = &[
    (
        "Conversation",
        &[
            ("/diff", "file changes since your last message (/diff all: since the first; /diff PATH: one file)"),
            ("/undo", "put the files back as they were before your last message"),
            ("/copy", "copy the model's last reply (/copy 2: the one before it; /copy code: a code block in it)"),
            ("/fork", "copy this conversation into a new session and go on there (also /branch)"),
            ("/context", "open the model's editable transcript in $EDITOR"),
            ("/thinking", "show the model's reasoning summaries (full) or leave them out"),
            ("/export", "save this session as a web page (or Markdown: /export notes.md)"),
        ],
    ),
    (
        "Session",
        &[
            ("/new", "start a new session in this directory"),
            ("/resume", "switch to an earlier session (ctrl+a: every folder's; ctrl+r renames, ctrl+d deletes)"),
            ("/rename", "give this session a title"),
            ("/status", "model, credentials, context and cost of this session"),
            ("/quit", "leave (Ctrl-D also works)"),
        ],
    ),
    (
        "Model",
        &[
            ("/model", "switch the model"),
            ("/effort", "reasoning effort, among those the model takes"),
            ("/usage", "this session's tokens and cost (and your ChatGPT plan's page)"),
        ],
    ),
    (
        "Setup",
        &[
            ("/login", "sign in with ChatGPT, or save an OpenAI or Anthropic API key"),
            ("/logout", "remove the ChatGPT sign-in or a saved API key"),
            ("/mcp", "your MCP servers and their tools"),
            ("/skills", "the skills a new session here is told about"),
            ("/theme", "dark or light colours, or auto (the terminal's)"),
            ("/vim", "vim keys in the input, or back to the usual ones"),
            ("/mouse", "turn mouse capture off (the terminal selects) or back on (wheel scrolls, drag copies)"),
            ("/help", "commands and keys"),
        ],
    ),
];

/// Every built-in command, in menu order.
pub fn commands() -> Vec<(String, String)> {
    COMMAND_GROUPS
        .iter()
        .flat_map(|(_, group)| group.iter().map(|(n, a)| (n.to_string(), a.to_string())))
        .collect()
}

pub fn command_names() -> Vec<&'static str> {
    COMMAND_GROUPS
        .iter()
        .flat_map(|(_, group)| group.iter().map(|(n, _)| *n))
        .collect()
}

pub const NEEDS_ARG: &[&str] = &["/rename"];
/// Of the conversation, written to the terminal on leaving the full screen.
pub const SCROLLBACK_LINES: usize = 5000;
/// The words other coding agents use for these; not in the menu.
pub const ALIASES: &[(&str, &str)] =
    &[("/exit", "/quit"), ("/clear", "/new"), ("/branch", "/fork")];
pub const GATEWAY_DOC: &str = "https://github.com/microsoft/FreeHand/blob/main/docs/gateway.md";
// The thread: a turn hangs off one vertical line; each step is a branch, the turn's receipt closes it.
pub const DOT: &str = "●";
pub const PIPE: &str = " │";
pub const BRANCH: &str = " ├─ ";
pub const CLOSE: &str = " ╰─ ";
pub const ELBOW: &str = " │    ";
pub const INDENT: &str = " │    ";
pub const FAILED_LINES: usize = 8;
pub const FAILED_SHOWN: usize = 3;
pub const TAIL_LINES: usize = 4;
pub const WAIT_NOTE_S: f64 = 5.0;
pub const MCP_TIMEOUT_S: f64 = 30.0;
pub const PERMISSION_KEYS: &[&str] = &["project_instructions"];
pub const DIFF_LINES: usize = 400;
pub const REPLAY_STEPS: usize = 40;
pub const STOPPED: &str = "[stopped]";

const IRREGULAR: &[(&str, &str)] = &[
    ("being", "was"),
    ("beginning", "began"),
    ("breaking", "broke"),
    ("bringing", "brought"),
    ("building", "built"),
    ("buying", "bought"),
    ("catching", "caught"),
    ("choosing", "chose"),
    ("coming", "came"),
    ("cutting", "cut"),
    ("dealing", "dealt"),
    ("digging", "dug"),
    ("doing", "did"),
    ("drawing", "drew"),
    ("feeling", "felt"),
    ("finding", "found"),
    ("getting", "got"),
    ("giving", "gave"),
    ("going", "went"),
    ("having", "had"),
    ("hitting", "hit"),
    ("holding", "held"),
    ("keeping", "kept"),
    ("knowing", "knew"),
    ("laying", "laid"),
    ("leading", "led"),
    ("leaving", "left"),
    ("letting", "let"),
    ("losing", "lost"),
    ("making", "made"),
    ("meaning", "meant"),
    ("meeting", "met"),
    ("paying", "paid"),
    ("putting", "put"),
    ("reading", "read"),
    ("running", "ran"),
    ("saying", "said"),
    ("seeing", "saw"),
    ("seeking", "sought"),
    ("selling", "sold"),
    ("sending", "sent"),
    ("setting", "set"),
    ("shooting", "shot"),
    ("showing", "showed"),
    ("sitting", "sat"),
    ("speaking", "spoke"),
    ("spending", "spent"),
    ("splitting", "split"),
    ("standing", "stood"),
    ("sticking", "stuck"),
    ("taking", "took"),
    ("teaching", "taught"),
    ("telling", "told"),
    ("thinking", "thought"),
    ("understanding", "understood"),
    ("winning", "won"),
    ("writing", "wrote"),
];
const NOT_VERBS: &[&str] = &[
    "anything",
    "billing",
    "ceiling",
    "evening",
    "everything",
    "morning",
    "nothing",
    "pricing",
    "something",
    "spring",
    "string",
    "thing",
    "things",
];

/// "Clarifying the task" -> "Clarified the task": a reasoning step's title once the step is
/// over. Only a leading -ing word changes (and one joined to it by "and" or "or").
pub fn past_tense(title: &str) -> String {
    fn past(word: &str) -> Option<String> {
        let low = word.to_lowercase();
        if !low.ends_with("ing")
            || low.len() < 5
            || !low.chars().all(|c| c.is_alphabetic())
            || NOT_VERBS.contains(&low.as_str())
        {
            return None;
        }
        let mut done: Option<String> = None;
        for prefix in ["", "re", "un", "over", "out", "mis", "under"] {
            if let Some(rest) = low.strip_prefix(prefix) {
                if let Some((_, irregular)) = IRREGULAR.iter().find(|(k, _)| *k == rest) {
                    done = Some(format!("{prefix}{irregular}"));
                    break;
                }
            }
        }
        let done = done.unwrap_or_else(|| {
            let stem = &low[..low.len() - 3];
            if stem.ends_with('y') && !stem[..stem.len() - 1].ends_with(['a', 'e', 'i', 'o', 'u']) {
                format!("{}ied", &stem[..stem.len() - 1])
            } else if stem.ends_with('e') {
                format!("{stem}d")
            } else {
                format!("{stem}ed")
            }
        });
        Some(if word.chars().next().is_some_and(|c| c.is_uppercase()) {
            let mut chars = done.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => done,
            }
        } else {
            done
        })
    }
    let mut words: Vec<String> = title.split(' ').map(str::to_string).collect();
    let Some(first) = words.first().and_then(|w| past(w)) else {
        return title.to_string();
    };
    words[0] = first;
    for i in 1..words.len().saturating_sub(1) {
        if words[i] == "and" || words[i] == "or" {
            if let Some(joined) = past(&words[i + 1].clone()) {
                words[i + 1] = joined;
            }
        }
    }
    words.join(" ")
}

/// A file's size as people read it: "512 bytes", "12 KB", "3.4 MB".
pub fn size_text(n: usize) -> String {
    if n < 1024 {
        format!("{n} bytes")
    } else if n < 1024 * 1024 {
        format!("{} KB", n / 1024)
    } else {
        format!("{:.1} MB", n as f64 / 1024.0 / 1024.0)
    }
}

pub fn status_text(agent: &Agent) -> String {
    status_text_of(&agent.cfg, &agent.meta)
}

pub fn status_text_of(cfg: &Map<String, Value>, meta: &Map<String, Value>) -> String {
    let input = py_float(meta.get("input_tokens"));
    let cached = if input != 0.0 {
        format!(
            " ({:.0}% cached)",
            100.0 * py_float(meta.get("cached_tokens")) / input
        )
    } else {
        String::new()
    };
    let cost = cost_text_meta(meta, true);
    let cost = if cost.is_empty() {
        String::new()
    } else {
        format!(" · {cost}")
    };
    let window = py_float(cfg.get("context_window"));
    let last = py_float(meta.get("last_context_tokens"));
    let used = if window != 0.0 {
        format!(
            "{}/{} ({:.0}%)",
            kfmt(last),
            kfmt(window),
            100.0 * last / window
        )
    } else {
        kfmt(last)
    };
    format!(
        "{} · {} · context {used} · session in {}{cached} out {}{cost}",
        py_str(cfg.get("model")),
        py_str(cfg.get("reasoning_effort")),
        kfmt(input),
        kfmt(py_float(meta.get("output_tokens")))
    )
}

/// The footer around its context bar: model and effort before it, cost after.
pub fn footer_parts(cfg: &Map<String, Value>, meta: &Map<String, Value>) -> (String, String) {
    let mut after: Vec<String> = Vec::new();
    let cost = cost_text_meta(meta, false);
    if !cost.is_empty() && py_float(meta.get("cost_usd")) >= 0.01 {
        after.push(cost);
    }
    (
        format!(
            "{} · {}",
            py_str(cfg.get("model")),
            py_str(cfg.get("reasoning_effort"))
        ),
        after.join(" · "),
    )
}

/// What the status-line command gets on stdin: what the session already knows about itself.
/// Close to the status-line input of Claude Code and Copilot CLI, so their status-line
/// commands work with a small adapter. *now* is seconds since the epoch, for `elapsed_s`
/// since the session's `t0`.
fn status_payload(
    dir: &Path,
    cwd: &Path,
    cfg: &Map<String, Value>,
    meta: &Map<String, Value>,
    now: f64,
) -> Map<String, Value> {
    let elapsed = match meta.get("t0").and_then(Value::as_f64) {
        // round(max(0.0, now - t0), 1), half-even as Python
        Some(t0) => json!(((now - t0).max(0.0) * 10.0).round_ties_even() / 10.0),
        None => Value::Null,
    };
    let mut payload = Map::new();
    payload.insert(
        "session".into(),
        json!(dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()),
    );
    payload.insert("cwd".into(), json!(cwd.to_string_lossy()));
    payload.insert(
        "model".into(),
        cfg.get("model").cloned().unwrap_or(Value::Null),
    );
    payload.insert(
        "provider".into(),
        cfg.get("provider").cloned().unwrap_or(Value::Null),
    );
    payload.insert(
        "effort".into(),
        cfg.get("reasoning_effort").cloned().unwrap_or(Value::Null),
    );
    payload.insert(
        "last_context_tokens".into(),
        meta.get("last_context_tokens").cloned().unwrap_or(json!(0)),
    );
    payload.insert(
        "context_window".into(),
        cfg.get("context_window").cloned().unwrap_or(Value::Null),
    );
    payload.insert(
        "input_tokens".into(),
        meta.get("input_tokens").cloned().unwrap_or(json!(0)),
    );
    payload.insert(
        "output_tokens".into(),
        meta.get("output_tokens").cloned().unwrap_or(json!(0)),
    );
    payload.insert(
        "cost_usd".into(),
        meta.get("cost_usd").cloned().unwrap_or(json!(0.0)),
    );
    payload.insert("elapsed_s".into(), elapsed);
    payload.insert(
        "status".into(),
        meta.get("status").cloned().unwrap_or(Value::Null),
    );
    payload
}

pub fn short_path(p: &Path) -> String {
    let home = auth::home();
    // auth::home is FREEHAND_HOME-aware; the original uses Path.home().
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or(home);
    let s = p.to_string_lossy().into_owned();
    let home_s = home.to_string_lossy().into_owned();
    if s == home_s {
        "~".to_string()
    } else if let Some(rest) = s.strip_prefix(&format!("{home_s}/")) {
        format!("~/{rest}")
    } else {
        s
    }
}

/// A line of a command's output as text to show in a cell grid: colours and other escapes
/// left out, tabs expanded.
pub fn plain_line(line: &str) -> String {
    clean(&expand_tabs(line, 4))
}

/// Text from the model or a command with terminal control sequences removed: written raw,
/// they act on the terminal instead of being read. Newlines and tabs stay.
pub fn clean(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == 0x1b && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'[' => {
                    // CSI: params/intermediates then a final byte.
                    let mut j = i + 2;
                    while j < bytes.len() && (0x30..=0x3f).contains(&bytes[j]) {
                        j += 1;
                    }
                    while j < bytes.len() && (0x20..=0x2f).contains(&bytes[j]) {
                        j += 1;
                    }
                    if j < bytes.len() && (0x40..=0x7e).contains(&bytes[j]) {
                        i = j + 1;
                        continue;
                    }
                }
                b']' => {
                    // OSC to BEL or ST.
                    let mut j = i + 2;
                    while j < bytes.len() {
                        if bytes[j] == 0x07 {
                            j += 1;
                            break;
                        }
                        if bytes[j] == 0x1b && bytes.get(j + 1) == Some(&b'\\') {
                            j += 2;
                            break;
                        }
                        j += 1;
                    }
                    i = j;
                    continue;
                }
                b'(' | b')' | b'*' | b'+' => {
                    i = (i + 3).min(bytes.len());
                    continue;
                }
                _ => {}
            }
        }
        if b < 0x20 && !matches!(b, b'\n' | b'\t') || b == 0x7f {
            i += 1;
            continue;
        }
        let ch_len = utf8_len(b);
        let end = (i + ch_len).min(bytes.len());
        out.push_str(&text[i..end]);
        i = end;
    }
    out
}

fn utf8_len(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first >> 5 == 0b110 {
        2
    } else if first >> 4 == 0b1110 {
        3
    } else if first >> 3 == 0b11110 {
        4
    } else {
        1
    }
}

pub fn expand_tabs(text: &str, tab_size: usize) -> String {
    let mut out = String::new();
    let mut col = 0usize;
    for ch in text.chars() {
        match ch {
            '\t' => {
                let spaces = tab_size - col % tab_size;
                out.push_str(&" ".repeat(spaces));
                col += spaces;
            }
            '\n' => {
                out.push(ch);
                col = 0;
            }
            _ => {
                out.push(ch);
                col += tui::cwidth(&ch.to_string());
            }
        }
    }
    out
}

/// Lines in pasted text as an editor counts them.
pub fn paste_lines(data: &str) -> usize {
    data.trim_end_matches('\n').matches('\n').count() + 1
}

// A run of shell commands is summed up by kind.
const KINDS: &[(&str, &str, &str, &str, &str)] = &[
    (
        "search",
        "Searching for",
        "Searched for",
        "pattern",
        "patterns",
    ),
    ("read", "Reading", "Read", "file", "files"),
    ("list", "Listing", "Listed", "directory", "directories"),
    ("run", "Running", "Ran", "shell command", "shell commands"),
];
const SEARCH_CMDS: &[&str] = &["grep", "rg", "ag", "ack", "find", "fd", "git grep"];
const READ_CMDS: &[&str] = &["cat", "head", "tail", "less", "more", "nl", "wc", "bat"];
const LIST_CMDS: &[&str] = &["ls", "tree", "du", "exa", "eza"];

fn writes_to_file(command: &str) -> bool {
    // WRITES = (?<![0-9&])>>?\s*(?!/dev/null\b|&)\S|\btee\b|\bsed\s+(?:-\w+\s+)*-i|\s-(?:delete|exec)\b
    let bytes = command.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'>' {
            let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_digit() || bytes[i - 1] == b'&');
            let mut j = i + 1;
            if j < bytes.len() && bytes[j] == b'>' {
                j += 1;
            }
            while j < bytes.len() && (bytes[j] as char).is_whitespace() {
                j += 1;
            }
            if prev_ok && j < bytes.len() {
                let rest = &command[j..];
                let dev_null = rest.starts_with("/dev/null")
                    && rest[9..]
                        .chars()
                        .next()
                        .is_none_or(|c| !c.is_alphanumeric() && c != '_');
                if !dev_null && !rest.starts_with('&') {
                    return true;
                }
            }
            i = j.max(i + 1);
            continue;
        }
        i += 1;
    }
    let word = |w: &str| {
        command
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .any(|part| part == w)
    };
    if word("tee") {
        return true;
    }
    // sed ... -i
    for seg in command.split([';', '|', '&', '\n']) {
        let words: Vec<&str> = seg.split_whitespace().collect();
        if words.first() == Some(&"sed")
            && words[1..]
                .iter()
                .take_while(|w| w.starts_with('-'))
                .any(|w| w.starts_with("-i") || *w == "-i")
        {
            return true;
        }
    }
    command.contains(" -delete") || command.contains(" -exec")
}

/// search, read, list or run, from the first command that is not a cd or an export. What
/// writes a file is run.
pub fn command_kind(command: &str) -> &'static str {
    if writes_to_file(command) {
        return "run";
    }
    for seg in split_shell(command.trim()) {
        let words: Vec<&str> = seg.split_whitespace().collect();
        if words.is_empty()
            || ["cd", "export", "set", "source", ".", "pushd", "popd"].contains(&words[0])
        {
            continue;
        }
        let first = if words.len() >= 2 && words[0] == "git" && words[1] == "grep" {
            "git grep"
        } else {
            words[0]
        };
        return if SEARCH_CMDS.contains(&first) {
            "search"
        } else if READ_CMDS.contains(&first) {
            "read"
        } else if LIST_CMDS.contains(&first) {
            "list"
        } else {
            "run"
        };
    }
    "run"
}

fn split_shell(command: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let bytes = command.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if command[i..].starts_with("&&") || command[i..].starts_with("||") {
            parts.push(std::mem::take(&mut cur));
            i += 2;
        } else if matches!(bytes[i], b';' | b'|' | b'\n') {
            parts.push(std::mem::take(&mut cur));
            i += 1;
        } else {
            let len = utf8_len(bytes[i]);
            cur.push_str(&command[i..(i + len).min(command.len())]);
            i += len;
        }
    }
    parts.push(cur);
    parts
}

/// "Read 2 files, ran 1 shell command", or while one runs "Reading 2 files, running 1
/// shell command…".
pub fn summary_text(commands: &[String], active: bool, palette: &Palette) -> BText {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for c in commands {
        *counts.entry(command_kind(c)).or_default() += 1;
    }
    let mut t = BText::new();
    let mut first = true;
    for (kind, doing, did, one, many) in KINDS {
        let Some(&n) = counts.get(kind) else { continue };
        let verb = if active { doing } else { did };
        let head = if first {
            format!("{verb} ")
        } else {
            let mut chars = verb.chars();
            let lower = chars
                .next()
                .map(|c| c.to_lowercase().collect::<String>())
                .unwrap_or_default();
            format!(", {lower}{} ", chars.as_str())
        };
        t.append(&head, None);
        t.append(&n.to_string(), Some(rstyle(palette, "bold")));
        t.append(&format!(" {}", if n == 1 { one } else { many }), None);
        first = false;
    }
    if active {
        t.append("…", None);
    }
    t
}

/// The last *limit* lines of a command's output, where a failure says why; what is left out
/// is counted first.
pub fn tail_lines(body: &str, limit: usize, hint: &str) -> Vec<String> {
    let lines: Vec<&str> = body.trim_end_matches('\n').lines().collect();
    if lines.len() <= limit {
        return lines.iter().map(|s| s.to_string()).collect();
    }
    let mut out = vec![format!(
        "… +{} earlier lines{hint}",
        lines.len() - limit + 1
    )];
    out.extend(
        lines[lines.len() - (limit - 1)..]
            .iter()
            .map(|s| s.to_string()),
    );
    out
}

/// *text* with a slow band of light running along it, in the accent's own hue.
pub fn shimmer(text: &str, now: f64, p: &Palette, theme: &str) -> Fragments {
    meter::shimmer(text.chars().count(), now, p, theme == "dark")
        .into_iter()
        .zip(text.chars())
        .map(|(c, ch)| (format!("fg:{c}"), ch.to_string()))
        .collect()
}

/// A rich style name ("dim italic", "accent.bold", "diff.add.sign", "band", a palette role)
/// as a brand Style in this palette (style.rich_theme's table).
pub fn rstyle(p: &Palette, spec: &str) -> BStyle {
    let mut out = BStyle::default();
    for part in spec.split_whitespace() {
        match part {
            "bold" => out.bold = true,
            "italic" => out.italic = true,
            "dim" if !p.contains_key("dim") => out.dim = true,
            "underline" => out.underline = true,
            "reverse" => out.reverse = true,
            "title" => out.bold = true,
            "band" => out.bg = p.get("band").cloned(),
            "accent.bold" => {
                out.color = p.get("accent").cloned();
                out.bold = true;
            }
            "shell.bold" => {
                out.color = p.get("shell").cloned();
                out.bold = true;
            }
            "diff.add" => out.bg = p.get("add_bg").cloned(),
            "diff.del" => out.bg = p.get("del_bg").cloned(),
            "diff.add.sign" => {
                out.color = p.get("add").cloned();
                out.bg = p.get("add_bg").cloned();
            }
            "diff.del.sign" => {
                out.color = p.get("del").cloned();
                out.bg = p.get("del_bg").cloned();
            }
            "diff.hunk" => out.color = p.get("accent").cloned(),
            "diff.file" => out.bold = true,
            "markdown.code" => out.color = p.get("code").cloned(),
            "markdown.code_block" => {}
            "markdown.h1" => {
                out.bold = true;
                out.italic = true;
                out.underline = true;
            }
            "markdown.h2" | "markdown.h3" | "markdown.h4" | "markdown.h5" | "markdown.h6" => {
                out.bold = true
            }
            "markdown.link" => {
                out.color = p.get("accent").cloned();
                out.underline = true;
            }
            "markdown.link_url" => out.color = p.get("dim").cloned(),
            "markdown.block_quote" => {
                out.italic = true;
                out.color = p.get("dim").cloned();
            }
            "markdown.hr" | "markdown.table.border" => out.color = p.get("rule").cloned(),
            "markdown.table.header" => out.bold = true,
            "markdown.item.bullet" | "markdown.item.number" | "none" => {}
            other => {
                if let Some(hex) = other.strip_prefix("fg:") {
                    out.color = Some(hex.to_string());
                } else if let Some(hex) = other.strip_prefix("bg:") {
                    out.bg = Some(hex.to_string());
                } else if other.starts_with('#') {
                    out.color = Some(other.to_string());
                } else if let Some(color) = p.get(other) {
                    out.color = Some(color.clone());
                }
            }
        }
    }
    out
}

/// A styled run of text in a palette role.
pub fn txt(p: &Palette, text: &str, spec: &str) -> BText {
    let mut t = BText::new();
    if spec.is_empty() {
        t.append(text, None);
    } else {
        t.append(text, Some(rstyle(p, spec)));
    }
    t
}

pub fn push(t: &mut BText, p: &Palette, text: &str, spec: &str) {
    if spec.is_empty() {
        t.append(text, None);
    } else {
        t.append(text, Some(rstyle(p, spec)));
    }
}

// ---- wrapping and the gutter ------------------------------------------------------------------------------------- //

/// Wrap one logical line (spans) to *width* cells the way rich does with style.py's CJK
/// words: break at spaces (and between CJK characters), fold a word longer than the line.
/// On the full screen a wrapped line ends with the mark a copy joins it by.
pub fn wrap_line(text: &BText, width: usize, marks: bool) -> Vec<BText> {
    let width = width.max(1);
    let plain = text.plain_text();
    if tui::cwidth(&plain) <= width {
        return vec![text.clone()];
    }
    // byte offset -> style, from the resolved spans
    let spans = text.resolved_spans();
    let mut style_at: Vec<(usize, usize, BStyle)> = Vec::new();
    let mut at = 0;
    for span in &spans {
        style_at.push((
            at,
            at + span.text.len(),
            span.style.clone().unwrap_or_default(),
        ));
        at += span.text.len();
    }
    let style_of = |byte: usize| -> BStyle {
        style_at
            .iter()
            .find(|(start, end, _)| byte >= *start && byte < *end)
            .map(|(_, _, s)| s.clone())
            .unwrap_or_default()
    };
    let build = |range: std::ops::Range<usize>| -> BText {
        let mut out = BText::new();
        let mut i = range.start;
        while i < range.end {
            let style = style_of(i);
            let mut j = i + 1;
            while j < range.end && style_of(j) == style {
                j += 1;
            }
            // never split a character
            while j < range.end && !plain.is_char_boundary(j) {
                j += 1;
            }
            out.append(&plain[i..j], Some(style));
            i = j;
        }
        out
    };

    let words = style::cjk_words(&plain);
    let mut lines: Vec<BText> = Vec::new();
    let mut line_start = 0usize;
    let mut line_end = 0usize; // byte end of the last word placed (without trailing space)
    let mut line_width = 0usize;
    let mut placed = false;
    let mut prev_end = 0usize;
    for (start, end) in words {
        let word = &plain[start..end];
        let trimmed_end = start + word.trim_end().len();
        let word_width = tui::cwidth(&plain[start..trimmed_end]);
        let gap = if placed {
            tui::cwidth(&plain[prev_end..start])
        } else {
            0
        };
        if placed && line_width + gap + word_width > width {
            // close the line; the mark says how a copy joins it to the next
            let mut line = build(line_start..line_end);
            if marks {
                let join = if prev_end == start {
                    tui::WRAP_JOIN
                } else {
                    tui::WRAP_SPACE
                };
                line.append(&join.to_string(), None);
            }
            lines.push(line);
            line_start = start;
            line_width = 0;
            placed = false;
        }
        if !placed {
            line_start = start;
        }
        // a word longer than the line folds where the line ends
        let mut rest_start = start;
        let mut rest_width = word_width;
        let room = width - line_width - if placed { gap } else { 0 };
        if rest_width > room && room > 0 {
            // fill this line with the head of the word, then fold the rest
            let mut head_end = rest_start;
            let mut used = 0usize;
            for ch in plain[rest_start..trimmed_end].chars() {
                let w = tui::cwidth(&ch.to_string());
                if used + w > room {
                    break;
                }
                used += w;
                head_end += ch.len_utf8();
            }
            if head_end > rest_start {
                let mut line = build(line_start..head_end);
                if marks {
                    line.append(&tui::WRAP_JOIN.to_string(), None);
                }
                lines.push(line);
                rest_start = head_end;
                rest_width -= used;
                line_start = rest_start;
                line_width = 0;
                placed = false;
            }
        }
        while rest_width > width {
            let mut head_end = rest_start;
            let mut used = 0usize;
            for ch in plain[rest_start..trimmed_end].chars() {
                let w = tui::cwidth(&ch.to_string());
                if used + w > width {
                    break;
                }
                used += w;
                head_end += ch.len_utf8();
            }
            if head_end == rest_start {
                break;
            }
            let mut line = build(rest_start..head_end);
            if marks {
                line.append(&tui::WRAP_JOIN.to_string(), None);
            }
            lines.push(line);
            rest_start = head_end;
            rest_width -= used;
            line_start = rest_start;
        }
        line_width = if placed {
            line_width + gap + rest_width
        } else {
            rest_width
        };
        line_end = trimmed_end;
        prev_end = end;
        placed = true;
    }
    if placed || lines.is_empty() {
        lines.push(build(line_start..line_end.max(line_start)));
    }
    lines
}

/// *body* rendered beside *mark* (before its first line) and *rest* (before the others),
/// without padding: no trailing spaces, no blank lines above or below.
pub fn gutter_lines(
    mark: &BText,
    body: Vec<BText>,
    rest: Option<&BText>,
    width: usize,
    screen: bool,
) -> Vec<BText> {
    let rest_owned;
    let rest = match rest {
        Some(rest) => rest,
        None => {
            rest_owned = BText::plain(&" ".repeat(mark.cell_len()));
            &rest_owned
        }
    };
    let inner = width.saturating_sub(mark.cell_len()).max(10);
    let mut rows: Vec<BText> = Vec::new();
    for line in body {
        for wrapped in wrap_line(&line, inner, screen) {
            rows.push(rstrip_text(&wrapped));
        }
    }
    while rows
        .first()
        .is_some_and(|r| r.plain_text().trim().is_empty())
    {
        rows.remove(0);
    }
    while rows
        .last()
        .is_some_and(|r| r.plain_text().trim().is_empty())
    {
        rows.pop();
    }
    let mut out = Vec::new();
    for (i, row) in rows.into_iter().enumerate() {
        let mut line = if i == 0 { mark.clone() } else { rest.clone() };
        if screen {
            line.append(&tui::TEXT_START.to_string(), None);
        }
        line.append_text(row);
        out.push(line);
    }
    out
}

/// Trim trailing whitespace spans, unless the line is shaded (a band or diff row keeps its
/// padding: the shading runs to the edge).
pub fn rstrip_text(text: &BText) -> BText {
    let spans = text.resolved_spans();
    if spans
        .iter()
        .any(|s| s.style.as_ref().is_some_and(|st| st.bg.is_some()))
    {
        return text.clone();
    }
    let mut out = BText::new();
    let mut pending: Vec<brand::Span> = Vec::new();
    for span in spans {
        if span.text.trim().is_empty() {
            pending.push(span);
        } else {
            for held in pending.drain(..) {
                out.append(&held.text, held.style);
            }
            out.append(span.text.trim_end(), span.style);
            if span.text.trim_end().len() < span.text.len() {
                pending.push(brand::Span {
                    text: span.text[span.text.trim_end().len()..].to_string(),
                    style: None,
                });
            }
        }
    }
    out
}

// ---- Markdown in the terminal ------------------------------------------------------------------------------------ //
// Headings bold (the first level also italic and underlined) without their #s; code blocks
// unindented and unboxed, syntax-coloured in the palette's few colours; "-" and "1." for
// list items; tables in full boxes; a rule is "---"; links as text and address. This is
// rich's Markdown with ui.py's element overrides, for the block shapes a reply uses;
// exotic CommonMark (setext headings, reference links, raw HTML) reads as plain text.

/// Render Markdown *text* to lines at most *width* cells wide (before the gutter).
pub fn render_md(text: &str, width: usize, p: &Palette) -> Vec<BText> {
    let text = clean(text);
    let lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<BText> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        // fenced code
        if let Some(fence) = fence_of(trimmed) {
            let lang = trimmed[fence.len()..].trim().to_string();
            let mut code: Vec<String> = Vec::new();
            i += 1;
            while i < lines.len() && !lines[i].trim().starts_with(fence) {
                code.push(lines[i].to_string());
                i += 1;
            }
            i += 1; // the closing fence, or past the end
            while code.last().is_some_and(|l| l.trim().is_empty()) {
                code.pop();
            }
            for code_line in &code {
                out.push(syntax_line(code_line, &lang, p));
            }
            continue;
        }
        // heading
        if let Some((level, head)) = heading_of(trimmed) {
            let spec = format!("markdown.h{level}");
            let mut t = BText::new();
            inline_into(&mut t, head, p, &rstyle(p, &spec));
            out.extend(wrap_line(&t, width, false));
            i += 1;
            continue;
        }
        // rule
        if is_rule(trimmed) {
            out.push(txt(p, "---", "markdown.hr"));
            i += 1;
            continue;
        }
        // table: a header row, a --- row, then body rows
        if trimmed.contains('|') && i + 1 < lines.len() && is_table_rule(lines[i + 1].trim()) {
            let header = table_cells(trimmed);
            let mut rows: Vec<Vec<String>> = Vec::new();
            i += 2;
            while i < lines.len() && lines[i].trim().contains('|') && !lines[i].trim().is_empty() {
                rows.push(table_cells(lines[i].trim()));
                i += 1;
            }
            out.extend(render_table(&header, &rows, width, p));
            continue;
        }
        // blockquote
        if trimmed.starts_with('>') {
            let mut quoted: Vec<String> = Vec::new();
            while i < lines.len() && lines[i].trim_start().starts_with('>') {
                quoted.push(
                    lines[i]
                        .trim_start()
                        .trim_start_matches('>')
                        .trim_start()
                        .to_string(),
                );
                i += 1;
            }
            let inner = render_md(&quoted.join("\n"), width.saturating_sub(2).max(10), p);
            for line in inner {
                let mut t = txt(p, "▌ ", "markdown.block_quote");
                // the quote's own style over the inner text where it has none of its own
                for span in line.resolved_spans() {
                    let style = span.style.unwrap_or_default();
                    let merged = if style.is_plain() {
                        rstyle(p, "markdown.block_quote")
                    } else {
                        style
                    };
                    t.append(&span.text, Some(merged));
                }
                out.push(t);
            }
            continue;
        }
        // list (possibly nested, possibly loose)
        if list_item(line).is_some() {
            let (items, next) = collect_list(&lines, i);
            out.extend(render_list(&items, width, p));
            i = next;
            continue;
        }
        // paragraph: until a blank line or another block starts
        let mut para: Vec<String> = Vec::new();
        while i < lines.len() {
            let l = lines[i];
            let t = l.trim();
            if t.is_empty()
                || fence_of(t).is_some()
                || heading_of(t).is_some()
                || is_rule(t)
                || t.starts_with('>')
                || list_item(l).is_some()
                || (t.contains('|') && i + 1 < lines.len() && is_table_rule(lines[i + 1].trim()))
            {
                break;
            }
            para.push(t.to_string());
            i += 1;
        }
        if para.is_empty() {
            para.push(trimmed.to_string());
            i += 1;
        }
        let mut t = BText::new();
        inline_into(&mut t, &para.join(" "), p, &BStyle::default());
        out.extend(wrap_line(&t, width, false));
    }
    out
}

fn fence_of(trimmed: &str) -> Option<&'static str> {
    if trimmed.starts_with("```") {
        Some("```")
    } else if trimmed.starts_with("~~~") {
        Some("~~~")
    } else {
        None
    }
}

fn heading_of(trimmed: &str) -> Option<(usize, &str)> {
    let hashes = trimmed.chars().take_while(|c| *c == '#').count();
    if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with([' ', '\t']) {
        Some((
            hashes,
            trimmed[hashes..].trim().trim_end_matches('#').trim(),
        ))
    } else {
        None
    }
}

fn is_rule(trimmed: &str) -> bool {
    let squashed: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    squashed.len() >= 3
        && (squashed.chars().all(|c| c == '-')
            || squashed.chars().all(|c| c == '*')
            || squashed.chars().all(|c| c == '_'))
}

fn is_table_rule(trimmed: &str) -> bool {
    trimmed.contains('-') && trimmed.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '))
}

fn table_cells(row: &str) -> Vec<String> {
    let row = row.trim().trim_start_matches('|').trim_end_matches('|');
    row.split('|').map(|c| c.trim().to_string()).collect()
}

fn render_table(header: &[String], rows: &[Vec<String>], width: usize, p: &Palette) -> Vec<BText> {
    let cols = header
        .len()
        .max(rows.iter().map(|r| r.len()).max().unwrap_or(0));
    if cols == 0 {
        return Vec::new();
    }
    // rich sizes columns to content, shrinking the widest to fit the width.
    let mut widths: Vec<usize> = (0..cols)
        .map(|c| {
            let mut w = tui::cwidth(header.get(c).map(String::as_str).unwrap_or(""));
            for row in rows {
                w = w.max(tui::cwidth(row.get(c).map(String::as_str).unwrap_or("")));
            }
            w.max(1)
        })
        .collect();
    let frame = cols * 3 + 1;
    while widths.iter().sum::<usize>() + frame > width {
        let Some((widest, _)) = widths.iter().enumerate().max_by_key(|(_, w)| **w) else {
            break;
        };
        if widths[widest] <= 1 {
            break;
        }
        widths[widest] -= 1;
    }
    let border = |left: &str, mid: &str, right: &str| -> BText {
        let mut t = BText::new();
        push(&mut t, p, left, "markdown.table.border");
        for (c, w) in widths.iter().enumerate() {
            if c > 0 {
                push(&mut t, p, mid, "markdown.table.border");
            }
            push(&mut t, p, &"─".repeat(w + 2), "markdown.table.border");
        }
        push(&mut t, p, right, "markdown.table.border");
        t
    };
    let row_line = |cells: &[String], header_row: bool| -> Vec<BText> {
        // wrap each cell to its column, then zip the wrapped lines
        let wrapped: Vec<Vec<BText>> = (0..cols)
            .map(|c| {
                let mut t = BText::new();
                let base = if header_row {
                    rstyle(p, "markdown.table.header")
                } else {
                    BStyle::default()
                };
                inline_into(
                    &mut t,
                    cells.get(c).map(String::as_str).unwrap_or(""),
                    p,
                    &base,
                );
                wrap_line(&t, widths[c], false)
            })
            .collect();
        let height = wrapped.iter().map(|w| w.len()).max().unwrap_or(1);
        let mut out = Vec::new();
        for r in 0..height {
            let mut t = BText::new();
            push(&mut t, p, "│", "markdown.table.border");
            for c in 0..cols {
                t.append(" ", None);
                let cell = wrapped[c].get(r).cloned().unwrap_or_default();
                let cell_w = cell.cell_len();
                let pad = widths[c].saturating_sub(cell_w);
                if header_row {
                    // centred, as rich centres the heading
                    t.append(&" ".repeat(pad / 2), None);
                    t.append_text(cell);
                    t.append(&" ".repeat(pad - pad / 2), None);
                } else {
                    t.append_text(cell);
                    t.append(&" ".repeat(pad), None);
                }
                t.append(" ", None);
                push(&mut t, p, "│", "markdown.table.border");
            }
            out.push(t);
        }
        out
    };
    let mut out = vec![border("┌", "┬", "┐")];
    out.extend(row_line(header, true));
    out.push(border("├", "┼", "┤"));
    for (n, row) in rows.iter().enumerate() {
        if n > 0 {
            out.push(border("├", "┼", "┤"));
        }
        out.extend(row_line(row, false));
    }
    out.push(border("└", "┴", "┘"));
    out
}

struct ListItemData {
    indent: usize,
    number: Option<usize>,
    text: String,
    children: Vec<ListItemData>,
}

fn list_item(line: &str) -> Option<(usize, Option<usize>, String)> {
    let indent = line.len() - line.trim_start().len();
    let rest = &line[indent..];
    for bullet in ["- ", "* ", "+ "] {
        if let Some(text) = rest.strip_prefix(bullet) {
            return Some((indent, None, text.trim().to_string()));
        }
    }
    // "1. text" or "1) text"
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if !digits.is_empty() && digits.len() <= 9 {
        let after = &rest[digits.len()..];
        if let Some(text) = after
            .strip_prefix(". ")
            .or_else(|| after.strip_prefix(") "))
        {
            return Some((indent, digits.parse().ok(), text.trim().to_string()));
        }
    }
    // a task item "- [ ] text" reads as a bullet with the box kept, as rich shows it
    None
}

fn collect_list(lines: &[&str], start: usize) -> (Vec<ListItemData>, usize) {
    let base_indent = list_item(lines[start]).map(|(i, _, _)| i).unwrap_or(0);
    let mut items: Vec<ListItemData> = Vec::new();
    let mut i = start;
    while i < lines.len() {
        let line = lines[i];
        if line.trim().is_empty() {
            // a loose list: continue if the next nonblank is an item at >= base indent
            let mut j = i + 1;
            while j < lines.len() && lines[j].trim().is_empty() {
                j += 1;
            }
            match lines.get(j).and_then(|l| list_item(l)) {
                Some((indent, _, _)) if indent >= base_indent => {
                    i = j;
                    continue;
                }
                _ => break,
            }
        }
        match list_item(line) {
            Some((indent, number, text)) if indent == base_indent => {
                items.push(ListItemData {
                    indent,
                    number,
                    text,
                    children: Vec::new(),
                });
                i += 1;
            }
            Some((indent, _, _)) if indent > base_indent => {
                let (children, next) = collect_list(lines, i);
                if let Some(last) = items.last_mut() {
                    last.children.extend(children);
                }
                i = next;
            }
            Some(_) => break,
            None => {
                // a continuation line of the last item
                let indent = line.len() - line.trim_start().len();
                if indent > base_indent {
                    if let Some(last) = items.last_mut() {
                        if !last.text.is_empty() {
                            last.text.push(' ');
                        }
                        last.text.push_str(line.trim());
                    }
                    i += 1;
                } else {
                    break;
                }
            }
        }
    }
    (items, i)
}

fn render_list(items: &[ListItemData], width: usize, p: &Palette) -> Vec<BText> {
    let mut out = Vec::new();
    let last_number = items.iter().filter_map(|i| i.number).max().unwrap_or(0);
    for item in items {
        let marker = match item.number {
            Some(n) => {
                let w = last_number.to_string().len() + 2;
                format!("{n}.{}", " ".repeat(w - n.to_string().len() - 1))
            }
            None => "- ".to_string(),
        };
        let marker_w = tui::cwidth(&marker);
        let mut body = BText::new();
        inline_into(&mut body, &item.text, p, &BStyle::default());
        let wrapped = wrap_line(&body, width.saturating_sub(marker_w).max(10), false);
        for (n, line) in wrapped.into_iter().enumerate() {
            let mut t = BText::new();
            if n == 0 {
                t.append(&marker, None);
            } else {
                t.append(&" ".repeat(marker_w), None);
            }
            t.append_text(line);
            out.push(t);
        }
        if !item.children.is_empty() {
            for line in render_list(&item.children, width.saturating_sub(2).max(10), p) {
                let mut t = BText::plain("  ");
                t.append_text(line);
                out.push(t);
            }
        }
    }
    out
}

/// Inline Markdown into *out*: `code`, **bold**, *italic*, ~~strike~~ (shown plain, as rich
/// has no strike in this theme), [text](url) as text and address, and backslash escapes.
pub fn inline_into(out: &mut BText, text: &str, p: &Palette, base: &BStyle) {
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    let mut plain = String::new();
    let flush = |out: &mut BText, plain: &mut String| {
        if !plain.is_empty() {
            out.append(plain, Some(base.clone()));
            plain.clear();
        }
    };
    while i < chars.len() {
        let rest: String = chars[i..].iter().collect();
        if chars[i] == '\\' && i + 1 < chars.len() && chars[i + 1].is_ascii_punctuation() {
            plain.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if chars[i] == '`' {
            let ticks = chars[i..].iter().take_while(|c| **c == '`').count();
            let marker: String = "`".repeat(ticks);
            if let Some(end) = rest[ticks..].find(&marker) {
                flush(out, &mut plain);
                let code = &rest[ticks..ticks + end];
                let mut style = rstyle(p, "markdown.code");
                style.bold = base.bold;
                out.append(code.trim(), Some(style));
                i += ticks + end + ticks;
                continue;
            }
        }
        if rest.starts_with("**") || rest.starts_with("__") {
            let marker = &rest[..2];
            if let Some(end) = rest[2..].find(marker) {
                flush(out, &mut plain);
                let mut style = base.clone();
                style.bold = true;
                inline_into(out, &rest[2..2 + end], p, &style);
                i += 2 + end + 2;
                continue;
            }
        }
        if rest.starts_with("~~") {
            if let Some(end) = rest.strip_prefix("~~").and_then(|r| r.find("~~")) {
                flush(out, &mut plain);
                inline_into(out, &rest[2..2 + end], p, base);
                i += 2 + end + 2;
                continue;
            }
        }
        if chars[i] == '*' || chars[i] == '_' {
            let marker = chars[i];
            // an intraword underscore is not emphasis
            let intraword = marker == '_'
                && i > 0
                && chars[i - 1].is_alphanumeric()
                && chars.get(i + 1).is_some_and(|c| c.is_alphanumeric());
            if !intraword {
                if let Some(end) = chars[i + 1..].iter().position(|c| *c == marker) {
                    if end > 0 {
                        flush(out, &mut plain);
                        let mut style = base.clone();
                        style.italic = true;
                        let inner: String = chars[i + 1..i + 1 + end].iter().collect();
                        inline_into(out, &inner, p, &style);
                        i += end + 2;
                        continue;
                    }
                }
            }
        }
        if chars[i] == '[' {
            if let Some(close) = rest.find("](") {
                if let Some(end) = rest[close + 2..].find(')') {
                    flush(out, &mut plain);
                    let label = &rest[1..close];
                    let url = rest[close + 2..close + 2 + end]
                        .split_whitespace()
                        .next()
                        .unwrap_or("");
                    let mut style = rstyle(p, "markdown.link");
                    style.bold = base.bold;
                    let mut label_text = BText::new();
                    inline_into(&mut label_text, label, p, &style);
                    out.append_text(label_text);
                    if !url.is_empty() && url != label {
                        push(out, p, &format!(" ({url})"), "markdown.link_url");
                    }
                    i += close + 2 + end + 1;
                    continue;
                }
            }
        }
        plain.push(chars[i]);
        i += 1;
    }
    flush(out, &mut plain);
}

/// One line of a code block, coloured in the palette's few colours (style.syntax_theme):
/// comments dim italic, strings green, numbers amber, keywords accent, calls and types
/// blue. A plain or unknown language reads in the code colour, as _CodeBlock does for
/// text. (pygments tokenises far more finely; the colours a glance takes are these.)
pub fn syntax_line(line: &str, lang: &str, p: &Palette) -> BText {
    let lang = lang.trim().to_lowercase();
    if matches!(lang.as_str(), "" | "text" | "default" | "plaintext") {
        return txt(p, line, "markdown.code");
    }
    let hash_comment = matches!(
        lang.as_str(),
        "python"
            | "py"
            | "sh"
            | "bash"
            | "shell"
            | "zsh"
            | "toml"
            | "yaml"
            | "yml"
            | "ruby"
            | "perl"
            | "r"
            | "make"
            | "makefile"
            | "dockerfile"
            | "ini"
            | "conf"
    );
    let mut out = BText::new();
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let rest: String = chars[i..].iter().collect();
        // comments
        if (hash_comment && chars[i] == '#')
            || rest.starts_with("//")
            || rest.starts_with("--") && matches!(lang.as_str(), "sql" | "lua" | "haskell" | "hs")
        {
            push(&mut out, p, &rest, "dim italic");
            break;
        }
        if rest.starts_with("/*") {
            let end = rest.find("*/").map(|e| e + 2).unwrap_or(rest.len());
            push(&mut out, p, &rest[..end], "dim italic");
            i += rest[..end].chars().count();
            continue;
        }
        // strings
        if matches!(chars[i], '"' | '\'' | '`') {
            let quote = chars[i];
            let mut j = i + 1;
            while j < chars.len() {
                if chars[j] == '\\' {
                    j += 2;
                    continue;
                }
                if chars[j] == quote {
                    j += 1;
                    break;
                }
                j += 1;
            }
            let s: String = chars[i..j.min(chars.len())].iter().collect();
            let style = BStyle {
                color: p.get("str").cloned(),
                ..Default::default()
            };
            out.append(&s, Some(style));
            i = j;
            continue;
        }
        // numbers
        if chars[i].is_ascii_digit()
            && (i == 0 || !chars[i - 1].is_alphanumeric() && chars[i - 1] != '_')
        {
            let mut j = i;
            while j < chars.len() && (chars[j].is_alphanumeric() || matches!(chars[j], '.' | '_')) {
                j += 1;
            }
            let s: String = chars[i..j].iter().collect();
            let style = BStyle {
                color: p.get("num").cloned(),
                ..Default::default()
            };
            out.append(&s, Some(style));
            i = j;
            continue;
        }
        // words
        if chars[i].is_alphabetic() || chars[i] == '_' {
            let mut j = i;
            while j < chars.len() && (chars[j].is_alphanumeric() || chars[j] == '_') {
                j += 1;
            }
            let word: String = chars[i..j].iter().collect();
            let next = chars[j..].iter().find(|c| !c.is_whitespace());
            let spec = if is_keyword(&word, &lang) {
                "accent"
            } else if matches!(
                word.as_str(),
                "true" | "false" | "null" | "None" | "True" | "False" | "nil" | "undefined"
            ) {
                "num"
            } else if next == Some(&'(') || word.chars().next().is_some_and(|c| c.is_uppercase()) {
                "code"
            } else {
                ""
            };
            push(&mut out, p, &word, spec);
            i = j;
            continue;
        }
        out.append(&chars[i].to_string(), None);
        i += 1;
    }
    out
}

fn is_keyword(word: &str, lang: &str) -> bool {
    const COMMON: &[&str] = &[
        "if",
        "else",
        "elif",
        "for",
        "while",
        "return",
        "break",
        "continue",
        "fn",
        "func",
        "function",
        "def",
        "class",
        "struct",
        "enum",
        "impl",
        "trait",
        "interface",
        "type",
        "let",
        "var",
        "const",
        "mut",
        "pub",
        "private",
        "public",
        "static",
        "async",
        "await",
        "import",
        "from",
        "export",
        "use",
        "using",
        "namespace",
        "package",
        "new",
        "delete",
        "try",
        "catch",
        "finally",
        "throw",
        "throws",
        "raise",
        "with",
        "as",
        "in",
        "of",
        "is",
        "not",
        "and",
        "or",
        "match",
        "switch",
        "case",
        "default",
        "do",
        "loop",
        "yield",
        "lambda",
        "where",
        "when",
        "then",
        "end",
        "begin",
        "rescue",
        "ensure",
        "module",
        "extends",
        "implements",
        "void",
        "int",
        "float",
        "double",
        "bool",
        "boolean",
        "char",
        "string",
        "str",
        "self",
        "this",
        "super",
        "ref",
        "move",
        "dyn",
        "unsafe",
        "extern",
        "go",
        "defer",
        "select",
        "chan",
        "map",
        "range",
        "echo",
        "fi",
        "done",
        "esac",
    ];
    let _ = lang;
    COMMON.contains(&word)
}

// ---- deferred printing ------------------------------------------------------------------------------------------- //

/// What a deferred block renders against: the console's width and height, the palette and
/// theme, whether ctrl+o has the whole of it open, whether the session is live (the full
/// screen: commands fold, marks for copying), and where file paths are relative to.
#[derive(Clone)]
pub struct RenderCtx {
    pub width: usize,
    pub height: usize,
    pub palette: Palette,
    pub theme: String,
    pub expanded: bool,
    pub live: bool,
    pub screen: bool,
    pub workdir: PathBuf,
}

impl RenderCtx {
    pub fn new(palette: Palette, theme: &str, live: bool, screen: bool, workdir: &Path) -> Self {
        RenderCtx {
            width: 100,
            height: 30,
            palette,
            theme: theme.to_string(),
            expanded: false,
            live,
            screen,
            workdir: workdir.to_path_buf(),
        }
    }
}

type BlockFn = Box<dyn Fn(&RenderCtx) -> Vec<BText> + Send>;

struct Block {
    tag: Option<&'static str>,
    build: BlockFn,
}

/// Every print, kept so the log can be drawn again: a resize, a theme change or ctrl+o
/// re-renders the blocks at the new width and palette into the ScreenLog (live), or the
/// block is printed once to stderr (headless). The console width is the terminal's, as
/// rich takes it.
pub struct LogConsole {
    pub log: tui::ScreenLog,
    blocks: Vec<Block>,
    starts: Vec<usize>,
    pub ctx: RenderCtx,
    sink: Sink,
    pub on_change: bool,
}

enum Sink {
    Screen,
    Stderr { color: bool },
    Collect(Arc<Mutex<Vec<String>>>),
}

impl LogConsole {
    pub fn screen(ctx: RenderCtx) -> Self {
        LogConsole {
            log: tui::ScreenLog::new(),
            blocks: Vec::new(),
            starts: Vec::new(),
            ctx,
            sink: Sink::Screen,
            on_change: false,
        }
    }

    pub fn stderr(ctx: RenderCtx, color: bool) -> Self {
        LogConsole {
            log: tui::ScreenLog::new(),
            blocks: Vec::new(),
            starts: Vec::new(),
            ctx,
            sink: Sink::Stderr { color },
            on_change: false,
        }
    }

    pub fn collect(ctx: RenderCtx) -> (Self, Arc<Mutex<Vec<String>>>) {
        let lines = Arc::new(Mutex::new(Vec::new()));
        (
            LogConsole {
                log: tui::ScreenLog::new(),
                blocks: Vec::new(),
                starts: Vec::new(),
                ctx,
                sink: Sink::Collect(lines.clone()),
                on_change: false,
            },
            lines,
        )
    }

    pub fn is_screen(&self) -> bool {
        matches!(self.sink, Sink::Screen)
    }

    pub fn print_block<F>(&mut self, build: F)
    where
        F: Fn(&RenderCtx) -> Vec<BText> + Send + 'static,
    {
        self.print_tagged(None, build);
    }

    pub fn print_tagged<F>(&mut self, tag: Option<&'static str>, build: F)
    where
        F: Fn(&RenderCtx) -> Vec<BText> + Send + 'static,
    {
        self.blocks.push(Block {
            tag,
            build: Box::new(build),
        });
        let at = self.blocks.len() - 1;
        self.emit(at);
        self.on_change = true;
    }

    /// Print a fixed set of lines (already styled in the current palette is *not* assumed:
    /// callers pass a builder when the palette matters).
    pub fn print_lines(&mut self, lines: Vec<BText>) {
        self.print_block(move |_| lines.clone());
    }

    pub fn print_text(&mut self, text: BText) {
        self.print_lines(vec![text]);
    }

    fn render(&self, at: usize) -> Vec<BText> {
        (self.blocks[at].build)(&self.ctx)
    }

    fn emit(&mut self, at: usize) {
        let lines = self.render(at);
        match &self.sink {
            Sink::Screen => {
                self.starts.push(self.log.mark());
                let text = lines
                    .iter()
                    .map(|l| l.ansi())
                    .collect::<Vec<_>>()
                    .join("\n")
                    + "\n";
                self.log.write(&text);
            }
            Sink::Stderr { color } => {
                let mut err = std::io::stderr().lock();
                for line in &lines {
                    let _ = writeln!(
                        err,
                        "{}",
                        if *color {
                            line.ansi()
                        } else {
                            line.plain_text()
                        }
                    );
                }
                let _ = err.flush();
            }
            Sink::Collect(lines_out) => {
                let mut out = lines_out.lock().unwrap();
                self.starts.push(out.len());
                out.extend(lines.iter().map(|l| l.plain_text()));
            }
        }
    }

    /// Draw the log again from block *at* on (a group grew, ctrl+o, a new theme or width:
    /// *whole* starts at the newest lines).
    pub fn redraw_from(&mut self, at: usize, whole: bool) {
        if let Sink::Collect(lines_out) = &self.sink {
            let start = self.starts.get(at).copied().unwrap_or(0);
            let mut out = lines_out.lock().unwrap();
            out.truncate(start);
            let mut starts = Vec::with_capacity(self.blocks.len());
            for (i, block) in self.blocks.iter().enumerate() {
                if i < at {
                    starts.push(self.starts[i]);
                    continue;
                }
                starts.push(out.len());
                out.extend((block.build)(&self.ctx).iter().map(|l| l.plain_text()));
            }
            self.starts = starts;
            self.on_change = true;
            return;
        }
        if !self.is_screen() {
            return;
        }
        let start = self.starts.get(at).copied().unwrap_or(0);
        let mut text = String::new();
        let mut starts = Vec::with_capacity(self.blocks.len());
        let mut line = start;
        for (i, block) in self.blocks.iter().enumerate() {
            if i < at {
                starts.push(self.starts[i]);
                continue;
            }
            starts.push(line);
            let lines = (block.build)(&self.ctx);
            line += lines.len();
            for l in &lines {
                text.push_str(&l.ansi());
                text.push('\n');
            }
        }
        self.starts = starts;
        self.log.splice(start, &text, whole);
        self.on_change = true;
    }

    pub fn redraw_all(&mut self) {
        self.redraw_from(0, true);
    }

    /// The block count, a mark to come back to (a retry drops what a failed attempt said).
    pub fn mark(&self) -> usize {
        self.blocks.len()
    }

    pub fn drop_from(&mut self, at: usize) {
        if at >= self.blocks.len() {
            return;
        }
        self.blocks.truncate(at);
        if let Sink::Collect(lines_out) = &self.sink {
            let start = self.starts.get(at).copied().unwrap_or(0);
            lines_out.lock().unwrap().truncate(start);
            self.starts.truncate(at);
        }
        if self.is_screen() {
            let start = self.starts.get(at).copied().unwrap_or(0);
            self.starts.truncate(at);
            self.log.splice(start, "", false);
        }
        self.on_change = true;
    }

    /// The lines your messages start on, for Alt-↑/↓.
    pub fn user_marks(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .zip(&self.starts)
            .filter(|(b, _)| b.tag == Some("user"))
            .map(|(_, start)| *start)
            .collect()
    }

    pub fn blocks_clear(&mut self) {
        self.blocks.clear();
        self.starts.clear();
        self.log = tui::ScreenLog::new();
        self.on_change = true;
    }

    pub fn plain(&mut self, n: usize) -> String {
        self.log.plain(n)
    }
}

// ---- the activity display ---------------------------------------------------------------------------------------- //

pub struct ToolCall {
    pub name: String,
    pub args: Map<String, Value>,
    pub result: Option<String>,
    pub started: Instant,
}

impl ToolCall {
    fn command(&self) -> String {
        py_str(self.args.get("command"))
    }
}

/// A tool call as a folded group renders it (the running one's output read from its file).
#[derive(Clone)]
pub struct ToolSnapshot {
    pub name: String,
    pub args: Map<String, Value>,
    pub result: Option<String>,
    pub running_body: String,
}

impl ToolSnapshot {
    fn command(&self) -> String {
        py_str(self.args.get("command"))
    }
}

/// Shows what the agent does. *live* (interactive): a tool call is printed once it ends,
/// with its outcome, while the input area shows it running; otherwise its header is printed
/// when it starts. Items hang off one thread; gaps between them are the thread continuing.
pub struct Renderer {
    pub console: Arc<Mutex<LogConsole>>,
    pub live: bool,
    pub thinking: String, // titles, full or off
    pub expanded: bool,
    pub stream_chars: usize,
    pub title: Option<String>,
    pub server: String,
    pub tool: Option<ToolCall>,
    pub phase: String, // thinking | writing | tool
    pub phase_t0: Instant,
    pub retrying: Option<String>,
    pub retry_until: f64,
    pub heard: bool,
    pub printed: bool,
    pub in_turn: bool,
    pub in_reply: bool,
    pub last_kind: Option<String>,
    pub changed: bool,
    open: Option<String>, // "text" or "reasoning" while streamed lines are in progress
    partial: String,
    md: Vec<String>,
    fence: bool,
    summary: String,
    summary_shown: usize,
    group: Option<usize>,
    group_calls: Vec<ToolSnapshot>,
    #[allow(clippy::type_complexity)]
    group_snapshot: Option<(Arc<Mutex<Vec<ToolSnapshot>>>, Arc<AtomicBool>)>,
    tool_file: Option<String>,
    last_output: Option<(Vec<BText>, String)>,
    call_state: Option<(usize, bool, Option<String>, bool, usize)>,
    spinner: Option<Arc<Spinner>>,
}

impl Renderer {
    pub fn new(console: Arc<Mutex<LogConsole>>, live: bool, thinking: &str) -> Self {
        Renderer {
            console,
            live,
            thinking: if ["titles", "full", "off"].contains(&thinking) {
                thinking.to_string()
            } else {
                "titles".to_string()
            },
            expanded: false,
            stream_chars: 0,
            title: None,
            server: "the server".to_string(),
            tool: None,
            phase: String::new(),
            phase_t0: Instant::now(),
            retrying: None,
            retry_until: 0.0,
            heard: false,
            printed: false,
            in_turn: false,
            in_reply: false,
            last_kind: None,
            changed: false,
            open: None,
            partial: String::new(),
            md: Vec::new(),
            fence: false,
            summary: String::new(),
            summary_shown: 0,
            group: None,
            group_calls: Vec::new(),
            group_snapshot: None,
            tool_file: None,
            last_output: None,
            call_state: None,
            spinner: None,
        }
    }

    fn palette(&self) -> Palette {
        self.console.lock().unwrap().ctx.palette.clone()
    }

    fn print<F>(&mut self, build: F)
    where
        F: Fn(&RenderCtx) -> Vec<BText> + Send + 'static,
    {
        self.console.lock().unwrap().print_block(build);
        self.changed = true;
    }

    pub fn set_expanded(&mut self, expanded: bool) {
        self.expanded = expanded;
        self.console.lock().unwrap().ctx.expanded = expanded;
        self.sync_group();
    }

    /// What the model is doing right now, for the activity line.
    pub fn doing(&self) -> String {
        if self.tool.as_ref().is_some_and(|t| t.name == "bash") {
            return "Running".to_string();
        }
        if let Some(retrying) = &self.retrying {
            let left = (self.retry_until - tui::now_secs()).ceil() as i64;
            return if left > 0 {
                format!("Retrying in {left}s · {retrying}")
            } else {
                format!("Retrying now · {retrying}")
            };
        }
        if self.phase == "thinking"
            && !self.heard
            && self.phase_t0.elapsed().as_secs_f64() > WAIT_NOTE_S
        {
            return format!("Waiting for {} to answer", self.server);
        }
        if let Some(title) = &self.title {
            return title.clone();
        }
        if self.phase == "writing" {
            "Writing".to_string()
        } else {
            "Thinking".to_string()
        }
    }

    /// The last lines the running command has written so far (from its output file).
    pub fn live_tail(&self, limit: usize) -> Vec<String> {
        let Some(path) = &self.tool_file else {
            return Vec::new();
        };
        if limit == 0 {
            return Vec::new();
        }
        let Ok(bytes) = std::fs::read(path) else {
            return Vec::new();
        };
        let start = bytes.len().saturating_sub(16384);
        let mut text = String::from_utf8_lossy(&bytes[start..]).into_owned();
        if start == 0 {
            if let Some(tool) = &self.tool {
                let prefix = format!("$ {}\n", tool.command());
                if let Some(rest) = text.strip_prefix(&prefix) {
                    text = rest.to_string();
                }
            }
        }
        if text.trim().is_empty() {
            return Vec::new();
        }
        let lines: Vec<String> = text
            .replace("\r\n", "\n")
            .trim_end_matches('\n')
            .lines()
            .map(|l| l.rsplit('\r').next().unwrap_or("").to_string())
            .filter(|l| !l.trim().is_empty())
            .collect();
        lines[lines.len().saturating_sub(limit)..].to_vec()
    }

    fn output_so_far(&self) -> String {
        let Some(path) = &self.tool_file else {
            return String::new();
        };
        let text = std::fs::read_to_string(path).unwrap_or_default();
        if text.starts_with("$ ") && text.contains('\n') {
            text.split_once('\n')
                .map(|(_, rest)| rest.to_string())
                .unwrap_or_default()
        } else {
            text
        }
    }

    // ---- layout -------------------------------------------------------------------------------------------------- //
    pub fn gap(&mut self, kind: &str, aside: bool) {
        // Something said aside leaves a running command's line to finish where it is.
        if !(aside && self.group.is_some() && self.group_calls.iter().any(|c| c.result.is_none())) {
            self.end_group();
        }
        if kind != "reply" {
            self.in_reply = false;
        }
        if self.printed {
            let in_turn = self.in_turn;
            self.print(move |ctx| {
                if in_turn {
                    vec![txt(&ctx.palette, PIPE, "rule")]
                } else {
                    vec![BText::plain("")]
                }
            });
        }
        self.printed = true;
        self.last_kind = Some(kind.to_string());
    }

    pub fn close_turn(&mut self, text: BText) {
        self.close_line();
        self.gap("done", false);
        self.print(move |ctx| {
            gutter_lines(
                &txt(&ctx.palette, CLOSE, "rule"),
                vec![text.clone()],
                None,
                ctx.width,
                ctx.screen,
            )
        });
        self.in_turn = false;
    }

    pub fn worked(&mut self, seconds: f64) {
        let p = self.palette();
        let mut text = BText::new();
        push(&mut text, &p, "✓ ", "ok");
        push(
            &mut text,
            &p,
            &format!("Worked for {}", tui::duration(seconds)),
            "dim",
        );
        self.close_turn(text);
    }

    fn lead(&self) -> (String, String) {
        if self.in_turn {
            (format!("{PIPE}  "), "rule".to_string())
        } else {
            ("  ".to_string(), String::new())
        }
    }

    pub fn threaded(&mut self, body: Vec<BText>, lead: Option<(String, String)>) {
        let (lead_text, lead_style) = lead.unwrap_or_else(|| self.lead());
        self.print(move |ctx| {
            let mark = txt(&ctx.palette, &lead_text, &lead_style);
            gutter_lines(&mark, body.clone(), Some(&mark), ctx.width, ctx.screen)
        });
    }

    pub fn info(&mut self, body: Vec<BText>) {
        self.close_line();
        let lead = self.lead();
        self.threaded(body, Some(lead));
        self.printed = true;
        self.last_kind = Some("info".to_string());
    }

    pub fn notice(&mut self, text: &str, style: &str) {
        self.close_line();
        self.gap("notice", true);
        let body = vec![txt(&self.palette(), &clean(text), style)];
        self.threaded(body, None);
    }

    pub fn note(&mut self, text: &str) {
        self.notice(text, "dim");
    }

    pub fn warn(&mut self, text: &str) {
        self.notice(text, "warn");
    }

    pub fn error(&mut self, text: &str) {
        self.notice(text, "err");
    }

    fn elbow(&mut self, lines: Vec<String>, style: &str, indent: &str) {
        let style = style.to_string();
        let indent = indent.to_string();
        self.print(move |ctx| {
            lines
                .iter()
                .map(|line| {
                    let mut t = txt(&ctx.palette, &indent, "rule");
                    if ctx.screen {
                        t.append(&tui::TEXT_START.to_string(), None);
                    }
                    let room = ctx.width.saturating_sub(indent.chars().count() + 1).max(20);
                    push(&mut t, &ctx.palette, &tui::fit(&clean(line), room), &style);
                    t
                })
                .collect()
        });
    }

    // ---- streamed text ------------------------------------------------------------------------------------------- //
    pub fn close_line(&mut self) {
        self.stop_spinner();
        if let Some(kind) = self.open.take() {
            if !self.partial.is_empty() {
                let partial = std::mem::take(&mut self.partial);
                self.emit(&partial, &kind);
            } else {
                self.partial.clear();
            }
        }
        self.flush_md();
    }

    fn flush_md(&mut self) {
        if self.md.is_empty() {
            return;
        }
        let text = self.md.join("\n");
        self.md.clear();
        self.fence = false;
        self.reply(&text, "");
    }

    pub fn reply(&mut self, text: &str, mark_style: &str) {
        let rest = (format!("{PIPE}  "), "rule".to_string());
        let (mark_text, mark_extra) = if self.in_reply {
            let p = self.palette();
            self.print(move |ctx| vec![txt(&ctx.palette, PIPE, "rule")]);
            let _ = p;
            (rest.0.clone(), String::new())
        } else {
            self.gap("reply", false);
            self.in_reply = true;
            (BRANCH.to_string(), mark_style.to_string())
        };
        let text = text.to_string();
        self.print(move |ctx| {
            let mut mark = txt(&ctx.palette, &mark_text, "rule");
            if !mark_extra.is_empty() {
                push(&mut mark, &ctx.palette, "✓ ", &mark_extra);
            }
            let inner = ctx.width.saturating_sub(mark.cell_len()).max(10);
            let body = render_md(&text, inner, &ctx.palette);
            let rest = txt(&ctx.palette, &format!("{PIPE}  "), "rule");
            gutter_lines(&mark, body, Some(&rest), ctx.width, ctx.screen)
        });
        self.last_kind = Some("reply".to_string());
    }

    fn write_stream(&mut self, text: &str, kind: &str) {
        if self.open.as_deref() != Some(kind) {
            self.close_line();
            self.open = Some(kind.to_string());
        }
        if kind == "text" {
            self.phase = "writing".to_string();
        }
        if self.live {
            self.stop_spinner();
        } else {
            self.start_spinner(if kind == "text" {
                "writing"
            } else {
                "thinking"
            });
        }
        self.partial.push_str(text);
        while let Some(at) = self.partial.find('\n') {
            let line: String = self.partial.drain(..=at).collect();
            self.emit(line.trim_end_matches('\n'), kind);
        }
    }

    fn emit(&mut self, line: &str, kind: &str) {
        if kind == "reasoning" {
            self.flush_md();
            if !line.trim().is_empty() {
                let body = vec![txt(&self.palette(), &clean(line), "dim italic")];
                self.threaded(body, Some((format!("{PIPE} "), "rule".to_string())));
            }
            return;
        }
        let stripped = line.trim();
        if stripped.starts_with("```") || stripped.starts_with("~~~") {
            self.md.push(line.to_string());
            self.fence = !self.fence;
            if !self.fence {
                self.flush_md();
            }
        } else if self.fence {
            self.md.push(line.to_string());
        } else if stripped.is_empty() {
            self.flush_md();
        } else {
            self.md.push(line.to_string());
        }
    }

    fn find_title(&mut self, final_: bool) {
        if self.title.is_some() {
            return;
        }
        let summary = self.summary.clone();
        let trimmed = summary.trim_start();
        let lead = summary.len() - trimmed.len();
        if let Some(rest) = trimmed.strip_prefix("**") {
            if let Some(end) = rest.find("**") {
                self.title = Some(rest[..end].trim().to_string());
                self.summary_shown = lead + 2 + end + 2;
                return;
            }
        }
        if final_ && !summary.trim().is_empty() {
            let first = summary.trim().lines().next().unwrap_or("").to_string();
            self.summary_shown = summary.find(&first).unwrap_or(0) + first.len();
            self.title = Some(first.chars().take(100).collect());
        }
    }

    /// A reasoning step has ended: titles mode leaves one line in the past tense, full mode
    /// adds the paragraph, off shows nothing. The interactive conversation leaves thinking
    /// out unless /thinking full is set.
    pub fn settle(&mut self, finished: bool) {
        self.find_title(true);
        let title = self.title.take();
        let body = self.summary[self.summary_shown.min(self.summary.len())..]
            .trim()
            .to_string();
        self.summary.clear();
        self.summary_shown = 0;
        let Some(title) = title else { return };
        if self.thinking == "off" || (self.live && self.thinking != "full") {
            return;
        }
        self.close_line();
        self.gap("reasoning", false);
        let shown = if finished { past_tense(&title) } else { title };
        self.print(move |_| vec![BText::plain(&format!(" ◇ {}", clean(&shown)))]);
        if self.thinking == "full" {
            for line in body.lines() {
                if !line.trim().is_empty() {
                    let body_line = vec![txt(&self.palette(), &clean(line), "dim italic")];
                    self.threaded(body_line, Some((format!("{PIPE} "), "rule".to_string())));
                }
            }
        }
        self.start_spinner("thinking");
    }

    fn retry(&mut self, data: &Map<String, Value>, fallback: bool) {
        self.stop_spinner();
        let mut streamed = !self.partial.is_empty() || !self.md.is_empty() || self.open.is_some();
        self.partial.clear();
        self.open = None;
        self.md.clear();
        self.fence = false;
        self.summary.clear();
        self.summary_shown = 0;
        self.title = None;
        if let Some((mark, printed, last_kind, in_reply, stream_chars)) = self.call_state.take() {
            self.printed = printed;
            self.last_kind = last_kind;
            self.in_reply = in_reply;
            self.stream_chars = stream_chars;
            if self.console.lock().unwrap().is_screen() {
                self.console.lock().unwrap().drop_from(mark);
                streamed = false;
            }
        }
        let reason = py_str(data.get("reason"));
        let status = if truthy(data.get("status")) {
            format!("HTTP {}", py_str(data.get("status")))
        } else if reason.contains("cut") {
            "connection cut".to_string()
        } else if reason.contains("refused") {
            "connection refused".to_string()
        } else if reason.contains("answer") || reason.contains("reach") {
            "no answer".to_string()
        } else if !reason.is_empty() {
            reason.clone()
        } else {
            "failed".to_string()
        };
        let mut detail = py_str(data.get("detail"));
        if reason.contains("refused") && !truthy(data.get("status")) {
            detail = format!("is the server running at {}?", self.server);
        }
        let mut retrying = if detail.is_empty() {
            status
        } else {
            format!("{status}: {detail}")
        };
        let attempt = py_float(data.get("attempt"));
        let attempt = if attempt == 0.0 { 1 } else { attempt as i64 };
        if truthy(data.get("waiting_for_network")) {
            retrying = format!("Waiting for network · {retrying}");
        }
        if !fallback {
            retrying += &match data.get("max_retries").filter(|v| !v.is_null()) {
                Some(max) => format!(
                    " · {} retry {attempt}/{}",
                    data.get("layer")
                        .and_then(Value::as_str)
                        .unwrap_or("stream"),
                    py_str(Some(max))
                ),
                None => format!(" · attempt {}", attempt + 1),
            };
        }
        self.retry_until = data
            .get("retry_at")
            .filter(|v| truthy(Some(v)))
            .map(|v| py_float(Some(v)))
            .unwrap_or_else(|| tui::now_secs() + py_float(data.get("wait_s")));
        self.retrying = Some(retrying.clone());
        if fallback {
            self.notice(&retrying, "warn");
        } else if !self.live {
            let said = if truthy(data.get("detail")) {
                format!(": {}", py_str(data.get("detail")))
            } else {
                String::new()
            };
            let count = match data.get("max_retries").filter(|v| !v.is_null()) {
                Some(max) => format!("retry {attempt}/{}", py_str(Some(max))),
                None => format!("attempt {}", attempt + 1),
            };
            self.notice(
                &format!(
                    "⚠ {reason}{said}; retrying in {:.1}s ({count})",
                    py_float(data.get("wait_s"))
                ),
                "warn",
            );
        }
        if streamed {
            self.notice("The reply was cut off; it starts again below.", "dim");
        }
        self.start_spinner("thinking");
        self.changed = true;
    }

    pub fn observe(&mut self, kind: &str, data: &Value) {
        let empty = Map::new();
        let data = data.as_object().unwrap_or(&empty);
        match kind {
            "model_call" => {
                self.settle(true);
                self.in_reply = false;
                self.retrying = None;
                self.heard = false;
                self.phase = "thinking".to_string();
                self.phase_t0 = Instant::now();
                self.call_state = Some((
                    self.console.lock().unwrap().mark(),
                    self.printed,
                    self.last_kind.clone(),
                    self.in_reply,
                    self.stream_chars,
                ));
                self.start_spinner("thinking");
            }
            "retry" => self.retry(data, false),
            "transport_fallback" => {
                let mut fallback = Map::new();
                fallback.insert("reason".to_string(), json!(py_str(data.get("message"))));
                fallback.insert("detail".to_string(), json!(py_str(data.get("detail"))));
                fallback.insert("wait_s".to_string(), json!(0));
                self.retry(&fallback, true);
            }
            "stream" => {
                self.retrying = None;
                self.heard = true;
                let event = py_str(data.get("event"));
                let d = data.get("data").and_then(Value::as_object);
                let delta = d.map(|d| py_str(d.get("delta"))).unwrap_or_default();
                match event.as_str() {
                    "response.output_text.delta" => {
                        self.settle(true);
                        self.stream_chars += delta.chars().count();
                        self.write_stream(&delta, "text");
                    }
                    "response.reasoning_summary_part.added" => self.settle(true),
                    "response.reasoning_summary_text.delta" => {
                        self.stream_chars += delta.chars().count();
                        self.summary.push_str(&delta);
                        self.find_title(false);
                    }
                    "response.reasoning_summary_part.done" => self.find_title(true),
                    "response.output_item.done" | "response.completed" => {
                        self.settle(true);
                        if self.open.is_some() {
                            self.close_line();
                            if event != "response.completed" {
                                self.start_spinner("thinking");
                            }
                        }
                    }
                    _ => {}
                }
            }
            "tool_start" => {
                self.settle(true);
                self.tool_file = data
                    .get("output")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let args = data
                    .get("args")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                self.tool_start(&py_str(data.get("name")), args);
            }
            "tool_end" => {
                let args = data
                    .get("args")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                self.tool_end(&py_str(data.get("name")), args, &py_str(data.get("result")));
            }
            "compaction_start" => self.start_spinner("compacting context"),
            "compaction" | "compaction_failed" => {
                let style = if truthy(data.get("error")) {
                    "warn"
                } else {
                    "dim"
                };
                self.notice(&compaction_note(data), style);
                self.start_spinner("thinking");
            }
            "transcript_edit" => {
                if truthy(data.get("viewed")) {
                    self.images_viewed(data);
                } else {
                    self.context_edit(data);
                }
            }
            "delivered" => self.user(&py_str(data.get("text")), &[]),
            _ => {}
        }
        self.changed = true;
    }

    // ---- people -------------------------------------------------------------------------------------------------- //
    pub fn user(&mut self, text: &str, labels: &[String]) {
        self.close_line();
        self.gap("user", false);
        let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
        if lines.is_empty() {
            lines.push(String::new());
        }
        if lines.len() > 12 {
            let hidden = lines.len() - 9;
            let mut kept: Vec<String> = lines[..6].to_vec();
            kept.push(format!("… {hidden} more lines"));
            kept.extend(lines[lines.len() - 3..].iter().cloned());
            lines = kept;
        }
        let labels = labels.to_vec();
        let build = move |ctx: &RenderCtx| -> Vec<BText> {
            let p = &ctx.palette;
            let mut body: Vec<BText> = lines
                .iter()
                .map(|line| txt(p, &clean(line), "bold"))
                .collect();
            for label in &labels {
                body.push(txt(p, &format!("⎿  {label}"), "dim"));
            }
            let rows = gutter_lines(
                &txt(p, " › ", "accent.bold"),
                body,
                None,
                ctx.width,
                ctx.screen,
            );
            rows.into_iter()
                .map(|line| {
                    let mut shaded = BText::new();
                    for span in line.resolved_spans() {
                        let mut style = span.style.unwrap_or_default();
                        if style.bg.is_none() {
                            style.bg = p.get("band").cloned();
                        }
                        shaded.append(&span.text, Some(style));
                    }
                    let used = shaded.cell_len();
                    if used < ctx.width {
                        let style = BStyle {
                            bg: p.get("band").cloned(),
                            ..Default::default()
                        };
                        shaded.append(&" ".repeat(ctx.width - used), Some(style));
                    }
                    shaded
                })
                .collect()
        };
        self.console
            .lock()
            .unwrap()
            .print_tagged(Some("user"), build);
        self.changed = true;
        self.in_turn = true;
    }

    pub fn command_line(&mut self, text: &str) {
        self.close_line();
        self.gap("command", true);
        let text = text.to_string();
        self.print(move |ctx| {
            gutter_lines(
                &txt(&ctx.palette, " › ", "accent.bold"),
                vec![BText::plain(&clean(&text))],
                None,
                ctx.width,
                ctx.screen,
            )
        });
    }

    pub fn shell(&mut self, command: &str, rc: i32, output: &str) {
        self.gap("shell", false);
        let command = command.to_string();
        self.print(move |ctx| {
            let mut head = txt(&ctx.palette, " ! ", "shell.bold");
            push(&mut head, &ctx.palette, &clean(&command), "shell");
            vec![head]
        });
        let height = self.console.lock().unwrap().ctx.height;
        let keep = if self.live {
            height.saturating_sub(12).max(20)
        } else {
            40
        };
        let indent = if self.in_turn {
            INDENT.to_string()
        } else {
            " ".repeat(INDENT.chars().count())
        };
        let status = if rc == 0 {
            String::new()
        } else {
            format!("exit {rc}")
        };
        self.output_lines(output, &status, &indent, keep);
        self.last_output = Some((Vec::new(), output.to_string()));
    }

    pub fn interrupted(&mut self) {
        if let Some(last) = self.group_calls.last_mut() {
            if last.result.is_none() {
                last.result = Some(STOPPED.to_string());
                self.sync_group();
            }
        }
        self.settle(false);
        let p = self.palette();
        let mut text = txt(&p, "Interrupted", "err");
        push(&mut text, &p, " · tell the model what to do instead", "dim");
        self.close_turn(text);
    }

    // ---- tools --------------------------------------------------------------------------------------------------- //
    pub fn tool_start(&mut self, name: &str, args: Map<String, Value>) {
        self.close_line();
        self.tool = Some(ToolCall {
            name: name.to_string(),
            args: args.clone(),
            result: None,
            started: Instant::now(),
        });
        self.phase = "tool".to_string();
        self.phase_t0 = Instant::now();
        if self.live && name == "bash" {
            if self.group.is_none() {
                self.gap("tool", false);
                let snapshot: Arc<Mutex<Vec<ToolSnapshot>>> = Arc::new(Mutex::new(Vec::new()));
                let expanded = Arc::new(AtomicBool::new(self.expanded));
                let (snap, flag) = (snapshot.clone(), expanded.clone());
                let at = self.console.lock().unwrap().mark();
                self.print(move |ctx| {
                    group_lines(
                        &snap.lock().unwrap(),
                        ctx,
                        flag.load(Ordering::Relaxed),
                        true,
                    )
                });
                self.group = Some(at);
                self.group_snapshot = Some((snapshot, expanded));
                self.group_calls.clear();
            }
            self.group_calls.push(ToolSnapshot {
                name: name.to_string(),
                args,
                result: None,
                running_body: String::new(),
            });
            self.sync_group();
            return;
        }
        if self.live {
            return;
        }
        self.gap("tool", false);
        let (name_owned, args_owned) = (name.to_string(), args);
        self.print(move |ctx| {
            vec![tool_header(
                &name_owned,
                &args_owned,
                None,
                None,
                BRANCH,
                ctx,
            )]
        });
        if name == "bash" {
            self.start_spinner("running");
        }
    }

    pub fn tool_end(&mut self, name: &str, args: Map<String, Value>, result: &str) {
        self.stop_spinner();
        self.tool = None;
        self.phase = "thinking".to_string();
        self.phase_t0 = Instant::now();
        self.tool_file = None;
        self.heard = true;
        if name == "bash" && self.live && self.group.is_some() {
            if let Some(running) = self.group_calls.iter_mut().find(|c| c.result.is_none()) {
                running.result = Some(result.to_string());
            }
            let (_, ok, status) = bash_parts(result);
            let head = {
                let (n, a) = (name.to_string(), args.clone());
                let ctx = self.console.lock().unwrap().ctx.clone();
                vec![tool_header(
                    &n,
                    &a,
                    Some((status, if ok { "dim" } else { "err" }.to_string())),
                    None,
                    BRANCH,
                    &ctx,
                )]
            };
            self.last_output = Some((head, result.to_string()));
            self.sync_group();
            return;
        }
        if name == "bash" {
            let (body, ok, status) = bash_parts(result);
            let head_lines = {
                let ctx = self.console.lock().unwrap().ctx.clone();
                vec![tool_header(
                    name,
                    &args,
                    Some((status.clone(), if ok { "dim" } else { "err" }.to_string())),
                    None,
                    BRANCH,
                    &ctx,
                )]
            };
            if self.live {
                self.gap("tool", false);
                let (n, a, s) = (name.to_string(), args.clone(), status.clone());
                self.print(move |ctx| {
                    vec![tool_header(
                        &n,
                        &a,
                        Some((s.clone(), if ok { "dim" } else { "err" }.to_string())),
                        None,
                        BRANCH,
                        ctx,
                    )]
                });
            }
            self.output_lines(&body, if self.live || ok { "" } else { &status }, INDENT, 6);
            self.last_output = Some((head_lines, result.to_string()));
        } else {
            let ok = !result.starts_with("error") && !result.contains("\"ok\": false");
            self.result(
                name,
                &args,
                ok,
                result.lines().take(3).map(str::to_string).collect(),
            );
        }
    }

    fn result(&mut self, name: &str, args: &Map<String, Value>, ok: bool, lines: Vec<String>) {
        if self.live {
            self.gap("tool", false);
            let (n, a) = (name.to_string(), args.clone());
            self.print(move |ctx| {
                vec![tool_header(
                    &n,
                    &a,
                    if ok {
                        None
                    } else {
                        Some(("failed".to_string(), "err".to_string()))
                    },
                    None,
                    BRANCH,
                    ctx,
                )]
            });
        }
        self.elbow(lines, if ok { "dim" } else { "err" }, INDENT);
    }

    pub fn output_lines(&mut self, body: &str, status: &str, indent: &str, keep: usize) {
        let mut lines: Vec<String> = body
            .trim_end_matches('\n')
            .lines()
            .map(str::to_string)
            .collect();
        if lines.len() > keep {
            let head = keep / 2;
            let tail = keep - head - 1;
            let more = format!(
                "… +{} lines{}",
                lines.len() - head - tail,
                if self.live {
                    " (ctrl+o for all of it)"
                } else {
                    ""
                }
            );
            let mut kept: Vec<String> = lines[..head].to_vec();
            kept.push(more);
            kept.extend(lines[lines.len() - tail..].iter().cloned());
            lines = kept;
        }
        if lines.is_empty() {
            lines.push("(no output)".to_string());
        }
        let status = status.to_string();
        let indent = indent.to_string();
        self.print(move |ctx| {
            let mut out: Vec<BText> = lines
                .iter()
                .map(|line| {
                    let mut t = txt(&ctx.palette, &indent, "rule");
                    if ctx.screen {
                        t.append(&tui::TEXT_START.to_string(), None);
                    }
                    let room = ctx.width.saturating_sub(indent.chars().count() + 1).max(20);
                    push(&mut t, &ctx.palette, &tui::fit(&clean(line), room), "dim");
                    t
                })
                .collect();
            if !status.is_empty() {
                let mut t = txt(&ctx.palette, &indent, "rule");
                push(&mut t, &ctx.palette, &clean(&status), "err");
                out.push(t);
            }
            out
        });
    }

    pub fn expand_last(&mut self) {
        let Some((head, text)) = self.last_output.clone() else {
            return;
        };
        self.close_line();
        self.gap("expand", false);
        if !head.is_empty() {
            self.print(move |_| head.clone());
        }
        let lines: Vec<String> = text
            .trim_end_matches('\n')
            .lines()
            .map(str::to_string)
            .collect();
        self.elbow(
            if lines.is_empty() {
                vec![String::new()]
            } else {
                lines
            },
            "dim",
            INDENT,
        );
    }

    pub fn end_group(&mut self) {
        if self.group.take().is_some() {
            self.sync_group();
            self.group_calls.clear();
            self.group_snapshot = None;
        }
    }

    /// Redraw the folded group (a command started or finished, ctrl+o, or the running
    /// one's output grew while expanded).
    pub fn sync_group(&mut self) {
        if let Some((snapshot, expanded)) = &self.group_snapshot {
            let mut calls = self.group_calls.clone();
            if let Some(last) = calls.last_mut() {
                if last.result.is_none() {
                    last.running_body = self.output_so_far();
                }
            }
            *snapshot.lock().unwrap() = calls;
            expanded.store(self.expanded, Ordering::Relaxed);
        }
        if let Some(at) = self.group {
            self.console.lock().unwrap().redraw_from(at, false);
            self.changed = true;
        }
    }

    pub fn context_edit(&mut self, data: &Map<String, Value>) {
        self.close_line();
        self.gap("edit", false);
        let text = if py_str(data.get("when")) == "between turns" {
            "You edited the context"
        } else {
            "The model edited its own context"
        };
        let note = edit_note(data);
        self.print(move |ctx| {
            let p = &ctx.palette;
            let mut t = BText::plain(" ◆ ");
            push(&mut t, p, text, "bold");
            push(&mut t, p, " · ", "dim");
            t.append(&note, None);
            vec![t]
        });
    }

    pub fn images_viewed(&mut self, data: &Map<String, Value>) {
        self.close_line();
        self.gap("tool", false);
        let viewed = data
            .get("viewed")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let t0 = py_float(data.get("tokens_before")) as i64;
        let t1 = data.get("tokens_after_est").filter(|v| !v.is_null());
        let meta = match t1 {
            Some(t1) if t0 != 0 => {
                let t1 = py_float(Some(t1)) as i64;
                Some((
                    format!(
                        "≈{}{} tokens",
                        if t1 >= t0 { "+" } else { "-" },
                        kfmt((t1 - t0).abs() as f64)
                    ),
                    "dim".to_string(),
                ))
            }
            _ => None,
        };
        let parts = vec![
            ("accent".to_string(), "◉ ".to_string()),
            (String::new(), format!("Viewed {}", viewed_note(&viewed))),
        ];
        self.print(move |ctx| {
            vec![tool_header(
                "view_image",
                &Map::new(),
                meta.clone(),
                Some(parts.clone()),
                BRANCH,
                ctx,
            )]
        });
    }

    // ---- replay -------------------------------------------------------------------------------------------------- //
    fn cut_note(&mut self) {
        let body = vec![txt(
            &self.palette(),
            "… the rest of this reply was not kept in the log (sessions before this version cut long replies)",
            "dim",
        )];
        self.threaded(body, Some((format!("{PIPE}  "), "rule".to_string())));
    }

    pub fn replay(&mut self, entry: &Value, dir: &Path) {
        let empty = Map::new();
        let e = entry.as_object().unwrap_or(&empty);
        match py_str(e.get("kind")).as_str() {
            "user" => {
                let n = py_float(e.get("images")) as usize;
                let labels = if n > 0 {
                    vec![format!("{n} image{}", if n != 1 { "s" } else { "" })]
                } else {
                    Vec::new()
                };
                self.user(&py_str(e.get("text")), &labels);
            }
            "assistant" => {
                self.close_line();
                self.in_reply = false;
                let text = format!("{}\n", py_str(e.get("text")));
                self.write_stream(&text, "text");
                self.close_line();
                if truthy(e.get("partial")) {
                    self.cut_note();
                }
            }
            "finish" => {
                self.in_reply = false;
                let summary = py_str(e.get("summary"));
                if !summary.trim().is_empty() {
                    self.reply(&summary, "ok");
                }
                if truthy(e.get("partial")) {
                    self.cut_note();
                }
            }
            "edit" => {
                let mut data = Map::new();
                data.insert(
                    "when".to_string(),
                    json!(if truthy(e.get("you")) {
                        "between turns"
                    } else {
                        ""
                    }),
                );
                for key in [
                    "before",
                    "after",
                    "tokens_before",
                    "tokens_after_est",
                    "images_before",
                    "images_after",
                    "viewed",
                ] {
                    if let Some(v) = e.get(key) {
                        data.insert(key.to_string(), v.clone());
                    }
                }
                if truthy(data.get("viewed")) {
                    self.images_viewed(&data);
                } else {
                    self.context_edit(&data);
                }
            }
            "compaction" | "compaction_failed" => {
                let style = if truthy(e.get("error")) {
                    "warn"
                } else {
                    "dim"
                };
                self.notice(&compaction_note(e), style);
            }
            "interrupt" => self.interrupted(),
            "turn_end" => {
                let status = py_str(e.get("status"));
                if !status.is_empty() && status != "replied" && status != "done" {
                    let text = format!("{status}: {}", py_str(e.get("summary")));
                    let text = text.trim_end_matches(": ").to_string();
                    self.close_turn(txt(&self.palette(), &text, "err"));
                }
            }
            "bash" => {
                let args = e
                    .get("args")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                let truncated = args.contains_key("_truncated");
                if truthy(e.get("stopped")) && !truthy(e.get("result")) && !truncated {
                    self.tool_start("bash", args.clone());
                    self.tool_end("bash", args, STOPPED);
                } else if truthy(e.get("result")) && !truncated {
                    let r = e.get("result").and_then(Value::as_object);
                    let tail = if r.is_some_and(|r| truthy(r.get("killed"))) {
                        format!(
                            "[killed after {}s timeout]",
                            py_str(r.and_then(|r| r.get("duration_s")))
                        )
                    } else {
                        format!(
                            "[exit {}, {:.1}s]",
                            py_str(r.and_then(|r| r.get("exit_code"))),
                            py_float(r.and_then(|r| r.get("duration_s")))
                        )
                    };
                    let out = export::bash_output(entry);
                    self.tool_start("bash", args.clone());
                    self.tool_end(
                        "bash",
                        args,
                        &format!("{}\n{tail}", out.trim_end_matches('\n')),
                    );
                } else {
                    self.replay_tool(e, "bash");
                }
            }
            kind @ ("apply_patch" | "view_image" | "spawn_subagent") => self.replay_tool(e, kind),
            _ => {}
        }
        let _ = dir;
    }

    fn replay_tool(&mut self, e: &Map<String, Value>, kind: &str) {
        let r = e.get("result").and_then(Value::as_object);
        let ok = if kind == "bash" {
            r.is_some_and(|r| py_float(r.get("exit_code")) == 0.0 && !truthy(r.get("killed")))
        } else {
            r.and_then(|r| r.get("ok")) != Some(&Value::Bool(false))
        };
        self.gap("tool", false);
        let args = e
            .get("args")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let args = if args.contains_key("_truncated") {
            let mut only = Map::new();
            only.insert("command".to_string(), args["_truncated"].clone());
            only
        } else {
            args
        };
        let kind = kind.to_string();
        let failed = !(ok && r.is_some());
        self.print(move |ctx| {
            vec![tool_header(
                &kind,
                &args,
                if failed {
                    Some(("failed".to_string(), "err".to_string()))
                } else {
                    None
                },
                None,
                BRANCH,
                ctx,
            )]
        });
    }

    fn start_spinner(&mut self, label: &str) {
        if self.live || !std::io::stderr().is_terminal() {
            return;
        }
        match &self.spinner {
            Some(spinner) => spinner.set_label(label),
            None => {
                self.spinner = Some(Arc::new(Spinner::start(label.to_string(), self.palette())));
            }
        }
    }

    fn stop_spinner(&mut self) {
        if let Some(spinner) = self.spinner.take() {
            spinner.stop();
        }
    }

    /// The turn is over: what is left of the reply prints, the spinner stops.
    pub fn finish_turn(&mut self) {
        self.close_line();
        self.stop_spinner();
        self.retrying = None;
    }
}

/// A tool call as (style, text) pieces that fit in *room* cells.
pub fn header_parts(name: &str, args: &Map<String, Value>, room: usize) -> Vec<(String, String)> {
    if name == "bash" {
        let command = clean(&py_str(args.get("command")));
        let lines: Vec<&str> = command.trim().lines().collect();
        let first = lines.first().copied().unwrap_or("");
        let mut notes: Vec<(String, String)> = Vec::new();
        if lines.len() > 1 {
            notes.push((
                "dim".to_string(),
                format!(
                    " +{} line{}",
                    lines.len() - 1,
                    if lines.len() > 2 { "s" } else { "" }
                ),
            ));
        }
        if truthy(args.get("timeout_s")) {
            notes.push((
                "dim".to_string(),
                format!(
                    " · timeout {}",
                    tui::duration(py_float(args.get("timeout_s")))
                ),
            ));
        }
        let room =
            room.saturating_sub(2 + notes.iter().map(|(_, t)| t.chars().count()).sum::<usize>());
        let mut parts = vec![
            ("shell".to_string(), "$ ".to_string()),
            (String::new(), tui::fit(first, room.max(12))),
        ];
        parts.extend(notes);
        return parts;
    }
    let shown = tui::fit(
        &clean(&serde_json::to_string(&Value::Object(args.clone())).unwrap_or_default()),
        room.saturating_sub(name.chars().count() + 2).max(12),
    );
    vec![
        ("bold".to_string(), name.to_string()),
        (String::new(), format!("({shown})")),
    ]
}

/// A branch of the thread: the tool call, and on its right what came of it. On a very wide
/// terminal the right edge is taken as column 110.
pub fn tool_header(
    name: &str,
    args: &Map<String, Value>,
    meta: Option<(String, String)>,
    parts: Option<Vec<(String, String)>>,
    lead: &str,
    ctx: &RenderCtx,
) -> BText {
    let p = &ctx.palette;
    let edge = ctx.width.min(110).saturating_sub(1);
    let mut t = txt(p, lead, "rule");
    if ctx.screen {
        t.append(&tui::TEXT_START.to_string(), None);
    }
    let meta_len = meta
        .as_ref()
        .map(|(text, _)| tui::cwidth(text) + 2)
        .unwrap_or(0);
    let room = edge
        .saturating_sub(lead.chars().count())
        .saturating_sub(meta_len);
    for (style, piece) in parts.unwrap_or_else(|| header_parts(name, args, room)) {
        push(&mut t, p, &piece, &style);
    }
    if let Some((text, style)) = meta {
        let spaces = edge
            .saturating_sub(t.cell_len())
            .saturating_sub(tui::cwidth(&text))
            .max(2);
        t.append(&" ".repeat(spaces), None);
        push(&mut t, p, &text, &style);
    }
    t
}

/// A run of bash commands live: one summary branch, the failures under it, or with ctrl+o
/// every command whole.
pub fn group_lines(
    tools: &[ToolSnapshot],
    ctx: &RenderCtx,
    expanded: bool,
    live: bool,
) -> Vec<BText> {
    let p = &ctx.palette;
    if tools.is_empty() {
        return Vec::new();
    }
    if expanded {
        let mut out: Vec<BText> = Vec::new();
        for (i, tool) in tools.iter().enumerate() {
            if i > 0 {
                out.push(txt(p, PIPE, "rule"));
            }
            let (body, ok, status) = match &tool.result {
                None => (tool.running_body.clone(), true, "running".to_string()),
                Some(result) => bash_parts(result),
            };
            let meta_style = if tool.result.is_none() {
                "accent"
            } else if ok {
                "dim"
            } else {
                "err"
            };
            out.push(tool_header(
                "bash",
                &tool.args,
                Some((status, meta_style.to_string())),
                None,
                BRANCH,
                ctx,
            ));
            for line in tool.command().trim().lines().skip(1) {
                let mut t = txt(p, &format!("{PIPE}  "), "rule");
                if ctx.screen {
                    t.append(&tui::TEXT_START.to_string(), None);
                }
                let room = ctx.width.saturating_sub(5).max(20);
                t.append(
                    &tui::fit(&clean(&format!("  {}", expand_tabs(line, 4))), room),
                    None,
                );
                out.push(t);
            }
            if tool.result.is_none() && body.trim().is_empty() {
                continue;
            }
            let mut lines: Vec<String> = body
                .trim_end_matches('\n')
                .lines()
                .map(str::to_string)
                .collect();
            if lines.is_empty() {
                lines.push("(no output)".to_string());
            }
            if lines.len() > 500 {
                let extra = lines.len() - 500;
                lines.truncate(500);
                lines.push(format!("… +{extra} lines"));
            }
            for line in lines {
                let mut t = txt(p, INDENT, "rule");
                if ctx.screen {
                    t.append(&tui::TEXT_START.to_string(), None);
                }
                let room = ctx.width.saturating_sub(INDENT.chars().count() + 1).max(20);
                push(&mut t, p, &tui::fit(&clean(&line), room), "dim");
                out.push(t);
            }
        }
        return out;
    }
    let commands: Vec<String> = tools.iter().map(|t| t.command()).collect();
    let running = tools.last().is_some_and(|t| t.result.is_none());
    let mut summary = summary_text(&commands, running, p);
    if !running {
        // the summary of a finished run reads dim, its numbers still bold
        let mut dimmed = BText::new();
        for span in summary.resolved_spans() {
            let mut style = span.style.unwrap_or_default();
            if style.color.is_none() {
                style.color = p.get("dim").cloned();
            }
            dimmed.append(&span.text, Some(style));
        }
        summary = dimmed;
    }
    let failed: Vec<&ToolSnapshot> = tools
        .iter()
        .filter(|t| match &t.result {
            Some(result) => result != STOPPED && !bash_parts(result).1,
            None => false,
        })
        .collect();
    if !failed.is_empty() {
        push(
            &mut summary,
            p,
            &format!(" · {} failed", failed.len()),
            "err",
        );
    }
    if tools.iter().any(|t| t.result.as_deref() == Some(STOPPED)) {
        push(&mut summary, p, " · stopped", "dim");
    }
    let mut out = gutter_lines(
        &txt(p, BRANCH, "rule"),
        vec![summary],
        Some(&txt(p, &format!("{PIPE}  "), "rule")),
        ctx.width,
        ctx.screen,
    );
    for tool in failed.iter().take(FAILED_SHOWN) {
        let result = tool.result.clone().unwrap_or_default();
        let (body, _, status) = bash_parts(&result);
        out.push(tool_header(
            "bash",
            &tool.args,
            Some((status, "err".to_string())),
            None,
            &format!("{PIPE}    "),
            ctx,
        ));
        let hint = if !live {
            ""
        } else if ctx.width >= 56 {
            " (ctrl+o for all of it)"
        } else {
            " (ctrl+o)"
        };
        for line in tail_lines(&body, FAILED_LINES, hint) {
            let mut t = txt(p, &format!("{PIPE}      "), "rule");
            if ctx.screen {
                t.append(&tui::TEXT_START.to_string(), None);
            }
            let room = ctx.width.saturating_sub(9).max(20);
            push(&mut t, p, &tui::fit(&clean(&line), room), "dim");
            out.push(t);
        }
    }
    if failed.len() > FAILED_SHOWN {
        let more = format!(
            "… and {} more failed{}",
            failed.len() - FAILED_SHOWN,
            if live {
                " (ctrl+o for every command)"
            } else {
                ""
            }
        );
        let lead = txt(p, &format!("{PIPE}    "), "rule");
        out.extend(gutter_lines(
            &lead,
            vec![txt(p, &more, "dim")],
            Some(&lead),
            ctx.width,
            ctx.screen,
        ));
    }
    out
}

/// A reasoning title: the first **bold** run, or the first line.
pub fn extract_title(text: &str) -> String {
    let text = text.trim();
    if let Some(rest) = text.strip_prefix("**") {
        if let Some(end) = rest.find("**") {
            return rest[..end].trim().to_string();
        }
    }
    text.lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(100)
        .collect()
}

/// The headless spinner: a pen going round beside what is being waited for, on stderr.
pub struct Spinner {
    stop: Arc<AtomicBool>,
    label: Arc<Mutex<String>>,
    handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Spinner {
    pub fn start(label: String, palette: Palette) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let label = Arc::new(Mutex::new(label));
        let (flag, words) = (stop.clone(), label.clone());
        let handle = std::thread::spawn(move || {
            let spin: Vec<char> = tui::SPIN.chars().collect();
            let mut at = 0usize;
            while !flag.load(Ordering::Relaxed) {
                let frame = txt(&palette, &spin[at % spin.len()].to_string(), "accent");
                let text = txt(&palette, &words.lock().unwrap().clone(), "dim");
                let _ = write!(std::io::stderr(), "\r{} {}", frame.ansi(), text.ansi());
                let _ = std::io::stderr().flush();
                at += 1;
                std::thread::sleep(Duration::from_millis(120));
            }
            let _ = write!(std::io::stderr(), "\r{}\r", " ".repeat(84));
            let _ = std::io::stderr().flush();
        });
        Spinner {
            stop,
            label,
            handle: Mutex::new(Some(handle)),
        }
    }

    pub fn set_label(&self, label: &str) {
        *self.label.lock().unwrap() = label.to_string();
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.lock().unwrap().take() {
            let _ = handle.join();
        }
    }
}

/// `-p --json`: one JSON object per line on stdout for what the agent does.
pub struct JsonEvents {
    pub said: String,
}

impl JsonEvents {
    pub fn new() -> Self {
        JsonEvents {
            said: String::new(),
        }
    }

    pub fn emit(&mut self, event: Value) {
        println!("{event}");
        let _ = std::io::stdout().flush();
    }

    pub fn observe(&mut self, kind: &str, data: &Value) {
        let empty = Map::new();
        let data = data.as_object().unwrap_or(&empty);
        match kind {
            "stream" => {
                let name = match py_str(data.get("event")).as_str() {
                    "response.output_text.delta" => Some("text"),
                    "response.reasoning_summary_text.delta" => Some("reasoning"),
                    _ => None,
                };
                if let Some(name) = name {
                    let delta = data
                        .get("data")
                        .and_then(Value::as_object)
                        .map(|d| py_str(d.get("delta")))
                        .unwrap_or_default();
                    if name == "text" {
                        self.said += &delta;
                    }
                    self.emit(json!({"type": name, "delta": delta}));
                }
            }
            "model_call" => self.emit(json!({"type": "model_call", "turn": data.get("turn")})),
            "tool_start" => self.emit(json!({
                "type": "tool_start",
                "name": data.get("name"),
                "args": data.get("args"),
            })),
            "tool_end" => self.emit(json!({
                "type": "tool_end",
                "name": data.get("name"),
                "result": py_str(data.get("result")),
            })),
            "transcript_edit" => {
                let mut event = Map::new();
                event.insert("type".to_string(), json!("context_edit"));
                for (k, v) in data {
                    event.insert(k.clone(), v.clone());
                }
                self.emit(Value::Object(event));
            }
            "retry" | "transport_fallback" | "compaction_start" | "compaction"
            | "compaction_failed" => {
                let mut event = Map::new();
                event.insert("type".to_string(), json!(kind));
                for (k, v) in data {
                    event.insert(k.clone(), v.clone());
                }
                self.emit(Value::Object(event));
            }
            _ => {}
        }
    }
}

impl Default for JsonEvents {
    fn default() -> Self {
        Self::new()
    }
}

// ---- the interactive session ------------------------------------------------------------------------------------- //

pub const BUSY_OK: &[&str] = &[
    "/help",
    "/status",
    "/usage",
    "/thinking",
    "/theme",
    "/skills",
    "/diff",
    "/copy",
    "/quit",
    "/vim",
    "/mouse",
];

pub fn runtime() -> Arc<tokio::runtime::Runtime> {
    static RUNTIME: std::sync::OnceLock<Arc<tokio::runtime::Runtime>> = std::sync::OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            Arc::new(
                tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .build()
                    .expect("tokio runtime"),
            )
        })
        .clone()
}

/// State the observer (on the working thread) and the screen (on this thread) share.
pub struct SharedUi {
    pub busy: AtomicBool,
    pub stopping: AtomicBool,
    pub queued: Mutex<Vec<String>>,
    pub sent_as: Mutex<HashMap<String, String>>,
    pub said: Mutex<(String, usize)>,
    #[allow(clippy::type_complexity)]
    pub snap: Mutex<(Map<String, Value>, Map<String, Value>, usize)>, // cfg, meta, items
    pub estimate: Mutex<Option<(f64, Value)>>,
    pub held: Mutex<Option<Vec<(String, Value)>>>,
    pub slam: Mutex<Option<meter::Slam>>,
    pub bar_origin: Mutex<(usize, usize)>,
    pub stage_done: (Mutex<bool>, std::sync::Condvar),
    pub prompt_ready: AtomicBool,
}

impl SharedUi {
    fn new() -> Self {
        SharedUi {
            busy: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            queued: Mutex::new(Vec::new()),
            sent_as: Mutex::new(HashMap::new()),
            said: Mutex::new((String::new(), 0)),
            snap: Mutex::new((Map::new(), Map::new(), 0)),
            estimate: Mutex::new(None),
            held: Mutex::new(None),
            slam: Mutex::new(None),
            bar_origin: Mutex::new((0, 12)),
            stage_done: (Mutex::new(true), std::sync::Condvar::new()),
            prompt_ready: AtomicBool::new(false),
        }
    }

    fn context_level(&self) -> Option<f64> {
        let (cfg, meta, _) = self.snap.lock().unwrap().clone();
        if let Some((level, was)) = self.estimate.lock().unwrap().clone() {
            if Some(&was) == meta.get("last_context_tokens") {
                return Some(level);
            }
        }
        context_share(&cfg, &meta)
    }
}

fn observe_event(
    shared: &Arc<SharedUi>,
    renderer: &Arc<Mutex<Renderer>>,
    kind: &str,
    data: &Value,
) {
    if kind == "delivered" {
        let mut queued = shared.queued.lock().unwrap();
        if !queued.is_empty() {
            queued.remove(0);
        }
    }
    {
        let mut said = shared.said.lock().unwrap();
        match kind {
            "model_call" => {
                let items = shared.snap.lock().unwrap().2;
                *said = (String::new(), items);
            }
            "stream"
                if data.get("event").and_then(Value::as_str)
                    == Some("response.output_text.delta") =>
            {
                let delta = data
                    .get("data")
                    .and_then(|d| d.get("delta"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                said.0.push_str(delta);
            }
            "retry" | "transport_fallback" | "compaction_start" | "compaction"
            | "compaction_failed" => {
                said.0.clear();
            }
            _ => {}
        }
    }
    if kind == "transcript_edit" {
        let empty = Map::new();
        let data_map = data.as_object().unwrap_or(&empty);
        let mut held = shared.held.lock().unwrap();
        if held.is_none() && context_edited(shared, renderer, data_map, true) {
            return;
        }
        if held.is_some() {
            // one stage at a time: a second edit just moves the bar
            context_edited(shared, renderer, data_map, false);
        }
        if let Some(held) = held.as_mut() {
            held.push((kind.to_string(), data.clone()));
            return;
        }
    } else if let Some(held) = shared.held.lock().unwrap().as_mut() {
        held.push((kind.to_string(), data.clone()));
        return;
    }
    renderer.lock().unwrap().observe(kind, data);
}

/// Until the next request reports real usage, the bar shows the runtime's token estimate
/// of the edited context. When the move is big enough to see it plays on the stage, and
/// the stage's last line goes to the scrollback when it closes, with whatever the model
/// printed meanwhile after it (true).
fn context_edited(
    shared: &Arc<SharedUi>,
    renderer: &Arc<Mutex<Renderer>>,
    data: &Map<String, Value>,
    play: bool,
) -> bool {
    let before = shared.context_level();
    let (cfg, meta, _) = shared.snap.lock().unwrap().clone();
    let window = py_float(cfg.get("context_window"));
    let Some(t1) = data.get("tokens_after_est").filter(|v| !v.is_null()) else {
        return false;
    };
    let Some(before) = before else { return false };
    if window == 0.0 {
        return false;
    }
    let after = (py_float(Some(t1)) / window).min(1.0);
    *shared.estimate.lock().unwrap() = Some((
        after,
        meta.get("last_context_tokens")
            .cloned()
            .unwrap_or(Value::Null),
    ));
    if !play
        || !shared.prompt_ready.load(Ordering::Relaxed)
        || truthy(data.get("viewed"))
        || (after - before).abs() <= 0.005
    {
        return false;
    }
    *shared.held.lock().unwrap() = Some(Vec::new());
    *shared.stage_done.0.lock().unwrap() = false;
    let by_model = py_str(data.get("when")) != "between turns";
    *shared.slam.lock().unwrap() = Some(meter::Slam::new(
        before,
        after,
        &edit_note(data),
        None,
        by_model,
    ));
    let (shared, renderer, data) = (shared.clone(), renderer.clone(), data.clone());
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs_f64(
            meter::TOTAL as f64 / meter::FPS as f64,
        ));
        release_stage(
            &shared,
            &renderer,
            Some(("transcript_edit".to_string(), Value::Object(data))),
        );
    });
    true
}

fn release_stage(
    shared: &Arc<SharedUi>,
    renderer: &Arc<Mutex<Renderer>>,
    first: Option<(String, Value)>,
) {
    let held = shared.held.lock().unwrap().take().unwrap_or_default();
    *shared.slam.lock().unwrap() = None;
    let mut renderer = renderer.lock().unwrap();
    for (kind, data) in first.into_iter().chain(held) {
        renderer.observe(&kind, &data);
    }
    drop(renderer);
    *shared.stage_done.0.lock().unwrap() = true;
    shared.stage_done.1.notify_all();
}

fn wait_stage(shared: &Arc<SharedUi>, renderer: &Arc<Mutex<Renderer>>, cut: bool) {
    if shared.held.lock().unwrap().is_none() {
        return;
    }
    if cut {
        release_stage(shared, renderer, None);
        return;
    }
    let (lock, cvar) = &shared.stage_done;
    let done = lock.lock().unwrap();
    let _ = cvar.wait_timeout(
        done,
        Duration::from_secs_f64(meter::TOTAL as f64 / meter::FPS as f64 + 1.0),
    );
}

/// What a picker came back with.
pub enum Pick {
    Row(usize),
    Typed(String),
    Action(String, Option<usize>),
}

/// The input stays at the bottom while the model works in a background thread. Enter while
/// it works sends a message for its next step; Esc or Ctrl-C stops the turn; Ctrl-D quits
/// when idle. In a terminal the session runs on one fixed full screen (ratatui): what it
/// prints goes to a log shown above the input.
pub struct Interactive {
    pub dir: PathBuf,
    pub cwd: PathBuf,
    pub overrides: Map<String, Value>,
    pub agent: Arc<Mutex<Agent>>,
    pub shared: Arc<crate::agent::Shared>,
    pub ui_shared: Arc<SharedUi>,
    pub renderer: Arc<Mutex<Renderer>>,
    pub console: Arc<Mutex<LogConsole>>,
    pub snaps: Snapshots,
    snap_lock: Arc<Mutex<()>>,
    last_snap: Option<crate::snapshots::SnapshotEvent>,
    pub hidden_steps: usize,
    pub quit_requested: bool,
    turns_started: usize,
    turn_t0: Instant,
    worker: Option<std::thread::JoinHandle<()>>,
    images: HashMap<usize, (String, Vec<u8>)>,
    image_paths: HashMap<usize, String>,
    pastes: HashMap<usize, String>,
    pub prefill: String,
    first: Option<String>,
    setup_due: bool,
    model_cache: HashMap<(String, String), Vec<String>>,
    pub resumed: bool,
    fresh: bool,
    snap_warned: bool,
    titling: bool,
    theme_setting: String,
    terminal_theme: crate::terminal_theme::TerminalTheme,
    mouse: bool,
    vim: bool,
    vim_normal: bool,
    vim_op: Option<char>,
    register: String,
    state: tui::InputState,
    files: inputs::FileIndex,
    history: inputs::ProjectHistory,
    hist: Vec<String>,
    hist_at: Option<usize>,
    hist_saved: String,
    commands_cache: Vec<(String, String)>,
    term: Option<term::TermGuard>,
    terminal: Option<ratatui::Terminal<ratatui::backend::CrosstermBackend<std::io::Stdout>>>,
    input_rx: Option<Arc<Mutex<std::sync::mpsc::Receiver<UiEvent>>>>,
    last_size: (u16, u16),
    asking: Option<String>,
    status_cmd: hooks::StatusLineCommand,
    // (session dir, cwd) as the status-line payload names them; open() and a move update it
    status_where: Arc<Mutex<(PathBuf, PathBuf)>>,
}

pub enum UiEvent {
    Input(term::Input),
    Report(crate::terminal_theme::Report),
}

impl Interactive {
    pub fn new(
        session_dir: &Path,
        cwd: &Path,
        first: Option<String>,
        overrides: Map<String, Value>,
    ) -> Result<Self, String> {
        let settings = session::load_settings();
        let theme_setting = {
            let theme = py_str(settings.get("theme"));
            if theme.is_empty() {
                "auto".to_string()
            } else {
                theme
            }
        };
        let theme = style::detect(Some(&theme_setting));
        let palette = style::palette(&theme);
        let mut ctx = RenderCtx::new(palette, &theme, true, true, cwd);
        if let Ok((w, h)) = crossterm::terminal::size() {
            ctx.width = w as usize;
            ctx.height = h as usize;
        }
        let console = Arc::new(Mutex::new(LogConsole::screen(ctx)));
        let thinking = {
            let value = py_str(settings.get("show_thinking"));
            if value.is_empty() {
                "titles".to_string()
            } else {
                value
            }
        };
        let renderer = Arc::new(Mutex::new(Renderer::new(console.clone(), true, &thinking)));
        let ui_shared = Arc::new(SharedUi::new());
        let status_where = Arc::new(Mutex::new((session_dir.to_path_buf(), cwd.to_path_buf())));
        let status_cmd = {
            let shared = ui_shared.clone();
            let where_ = status_where.clone();
            let busy = ui_shared.clone();
            hooks::StatusLineCommand::new(
                move || {
                    let (dir, cwd) = where_.lock().unwrap().clone();
                    let (cfg, meta) = {
                        let snap = shared.snap.lock().unwrap();
                        (snap.0.clone(), snap.1.clone())
                    };
                    let now = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs_f64())
                        .unwrap_or(0.0);
                    status_payload(&dir, &cwd, &cfg, &meta, now)
                },
                Some(cwd.to_path_buf()),
                // The input redraws every tick of its loop; a changed line shows then.
                || {},
                move || !busy.busy.load(Ordering::Relaxed),
            )
        };
        let mut app = Interactive {
            dir: session_dir.to_path_buf(),
            cwd: cwd.to_path_buf(),
            overrides,
            agent: Arc::new(Mutex::new(Agent::new(session_dir.to_path_buf()))),
            shared: Arc::new(crate::agent::Shared::new()),
            ui_shared,
            renderer,
            console,
            snaps: Snapshots::new(session_dir, cwd),
            snap_lock: Arc::new(Mutex::new(())),
            last_snap: None,
            hidden_steps: 0,
            quit_requested: false,
            turns_started: 0,
            turn_t0: Instant::now(),
            worker: None,
            images: HashMap::new(),
            image_paths: HashMap::new(),
            pastes: HashMap::new(),
            prefill: String::new(),
            first: None,
            setup_due: false,
            model_cache: HashMap::new(),
            resumed: false,
            fresh: true,
            snap_warned: false,
            titling: false,
            theme_setting,
            terminal_theme: crate::terminal_theme::TerminalTheme::new(),
            mouse: settings.get("mouse") != Some(&Value::Bool(false)),
            vim: py_str(settings.get("editor_mode")) == "vim",
            vim_normal: false,
            vim_op: None,
            register: String::new(),
            state: tui::InputState::new(),
            files: inputs::FileIndex::new(cwd.to_path_buf()),
            history: inputs::ProjectHistory::new(auth::home().join("history"), cwd),
            hist: Vec::new(),
            hist_at: None,
            hist_saved: String::new(),
            commands_cache: commands(),
            term: None,
            terminal: None,
            input_rx: None,
            last_size: (0, 0),
            asking: None,
            status_cmd,
            status_where,
        };
        let kind = py_str(settings.get("context_bar"));
        app.state.bar_kind = if meter::KINDS.contains(&kind.as_str()) {
            kind
        } else {
            "wide".to_string()
        };
        app.open(session_dir)?;
        app.setup_due = {
            let cfg = app.cfg();
            session::credentials_problem(&cfg).ok().flatten().is_some()
        };
        // `freehand "task"`: sent at once, or waiting in the input while the person signs in first
        if app.setup_due {
            if let Some(first) = first {
                app.prefill = first;
            }
        } else {
            app.first = first;
        }
        Ok(app)
    }

    pub fn open(&mut self, session_dir: &Path) -> Result<(), String> {
        self.dir = session_dir.to_path_buf();
        *self.status_where.lock().unwrap() = (self.dir.clone(), self.cwd.clone());
        let mut agent = Agent::new(session_dir.to_path_buf());
        agent.log_to_stderr = false;
        agent.login_hint = "/login".to_string();
        agent.steerable = true;
        hooks::attach(&mut agent, session_dir, &self.cwd);
        self.resumed = agent.start()?;
        if self.resumed {
            // CLI and ACP resumes use the requested model for this run only;
            // keep the session's saved defaults intact.
            session::apply_run_overrides(&mut agent.cfg, &self.overrides);
        }
        self.fresh = !self.resumed || agent.items.is_empty();
        let workdir = {
            let workdir = py_str(agent.cfg.get("workdir"));
            if workdir.is_empty() {
                self.cwd.clone()
            } else {
                PathBuf::from(workdir)
            }
        };
        {
            let mut console = self.console.lock().unwrap();
            console.ctx.workdir = workdir.clone();
        }
        self.renderer.lock().unwrap().server = urlparse_host(&py_str(agent.cfg.get("api_base")));
        self.snaps = Snapshots::new(session_dir, &workdir);
        self.snap_warned = false;
        self.shared = agent.shared.clone();
        let (shared, renderer) = (self.ui_shared.clone(), self.renderer.clone());
        agent.set_observer(Some(Box::new(move |kind: &str, data: &Value| {
            observe_event(&shared, &renderer, kind, data);
        })));
        self.agent = Arc::new(Mutex::new(agent));
        self.sync_snap();
        self.status_cmd.trigger();
        Ok(())
    }

    /// The latest line the user's status-line command printed, shown above the footer.
    pub fn status_line_text(&self) -> Option<String> {
        self.status_cmd.line()
    }

    fn sync_snap(&self) {
        if let Ok(agent) = self.agent.try_lock() {
            *self.ui_shared.snap.lock().unwrap() =
                (agent.cfg.clone(), agent.meta.clone(), agent.items.len());
        }
    }

    pub fn cfg(&self) -> Map<String, Value> {
        self.ui_shared.snap.lock().unwrap().0.clone()
    }

    pub fn meta(&self) -> Map<String, Value> {
        self.ui_shared.snap.lock().unwrap().1.clone()
    }

    pub fn busy(&self) -> bool {
        self.ui_shared.busy.load(Ordering::Relaxed)
    }

    fn palette(&self) -> Palette {
        self.console.lock().unwrap().ctx.palette.clone()
    }

    fn theme(&self) -> String {
        self.console.lock().unwrap().ctx.theme.clone()
    }

    fn apply_theme(&mut self, name: &str) {
        if name == self.theme() {
            return;
        }
        {
            let mut console = self.console.lock().unwrap();
            console.ctx.theme = name.to_string();
            console.ctx.palette = style::palette(name);
        }
        self.console.lock().unwrap().redraw_all();
    }

    fn terminal_appearance(&mut self, name: &str) {
        if !style::is_palette(&self.theme_setting) {
            style::note_asked(name);
            self.apply_theme(name);
        }
    }

    // ---- what the input area shows ------------------------------------------------------------------------------- //
    pub fn activity(&self) -> Fragments {
        let (width, palette, theme) = {
            let console = self.console.lock().unwrap();
            (
                console.ctx.width,
                console.ctx.palette.clone(),
                console.ctx.theme.clone(),
            )
        };
        let now = tui::now_secs();
        let pulse = 0.5 + 0.5 * (now * 2.0 * std::f64::consts::PI / meter::BREATH).sin();
        let mut out: Fragments = vec![(
            format!(
                "fg:{}",
                meter::tint(
                    palette.get("dim").map(String::as_str).unwrap_or("#888888"),
                    palette
                        .get("accent")
                        .map(String::as_str)
                        .unwrap_or("#ffffff"),
                    0.35 + 0.65 * pulse,
                    0.0
                )
            ),
            format!(" {DOT} "),
        )];
        let renderer = self.renderer.lock().unwrap();
        let mut parts = vec![tui::duration(self.turn_t0.elapsed().as_secs_f64())];
        let tokens = (renderer.stream_chars as f64 / 4.0).round() as i64;
        if tokens != 0 {
            parts.push(format!("↓ {} tokens", kfmt(tokens as f64).to_lowercase()));
        }
        let stopping = self.ui_shared.stopping.load(Ordering::Relaxed);
        if !stopping {
            parts.push("esc to interrupt".to_string());
        }
        let doing = if stopping {
            "Stopping".to_string()
        } else {
            renderer.doing()
        };
        while parts.len() > 1
            && tui::cwidth(&doing) + format!("  {}", parts.join(" · ")).len() + 5 > width
        {
            parts.pop();
        }
        let tail = format!("  {}", parts.join(" · "));
        let doing = tui::fit(&doing, width.saturating_sub(tail.len() + 6).max(12));
        out.extend(shimmer(
            &if doing.ends_with('…') {
                doing
            } else {
                format!("{doing}…")
            },
            now,
            &palette,
            &theme,
        ));
        out.push(("class:dim".to_string(), tail));
        if let Some(tool) = &renderer.tool {
            if tool.name == "bash" {
                let clock = format!(" · {}", tui::duration(tool.started.elapsed().as_secs_f64()));
                let first = tool
                    .command()
                    .trim()
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_string();
                out.push(("class:rule".to_string(), format!("\n{PIPE}  ")));
                out.push(("class:shell".to_string(), "$ ".to_string()));
                out.push((
                    String::new(),
                    tui::fit(&first, width.saturating_sub(8 + clock.len()).max(12)),
                ));
                out.push(("class:dim".to_string(), clock));
                let tail_lines = if renderer.expanded {
                    Vec::new()
                } else {
                    renderer.live_tail(TAIL_LINES)
                };
                for line in tail_lines {
                    out.push(("class:rule".to_string(), format!("\n{PIPE}    ")));
                    out.push((
                        "class:dim".to_string(),
                        tui::fit(&plain_line(&line), width.saturating_sub(8).max(12)),
                    ));
                }
            }
        }
        drop(renderer);
        let queued = self.ui_shared.queued.lock().unwrap().clone();
        for (n, text) in queued.iter().enumerate() {
            let first = text.lines().next().unwrap_or("");
            let mut note = " · at the next step".to_string();
            if n == queued.len() - 1 && tui::cwidth(first) + note.len() + 26 <= width {
                note += " · ↑ takes it back";
            }
            out.push(("class:rule".to_string(), format!("\n{PIPE}  ")));
            out.push(("class:accent".to_string(), "↳ ".to_string()));
            out.push((
                "class:dim".to_string(),
                tui::fit(first, width.saturating_sub(8 + note.len()).max(12)) + &note,
            ));
        }
        out
    }

    fn context_level(&self) -> Option<f64> {
        self.ui_shared.context_level()
    }

    fn interrupt(&mut self) {
        if self.busy() {
            self.ui_shared.stopping.store(true, Ordering::Relaxed);
            self.shared.cancel();
        }
    }

    fn wait_snapshot(&self) {
        if let Some(snap) = &self.last_snap {
            snap.wait();
        }
    }

    fn add_image(&mut self, data: Vec<u8>, label: &str) -> String {
        let data = match attachments::prepare(&data, attachments::budget(&self.cfg())) {
            Ok(data) => data,
            Err(exc) => {
                self.flash(&format!("{label} was not attached ({exc})"));
                return String::new();
            }
        };
        let n = self.images.len() + 1;
        self.images.insert(n, (label.to_string(), data));
        format!("[Image #{n}]")
    }

    fn expand_pastes(&self, text: &str) -> String {
        let mut text = text.to_string();
        for (n, body) in &self.pastes {
            text = text.replace(
                &format!("[Pasted text #{n} +{} lines]", paste_lines(body)),
                body,
            );
        }
        text
    }

    fn for_history(&self, text: &str) -> String {
        let mut text = self.expand_pastes(text);
        for (n, path) in &self.image_paths {
            text = text.replace(&format!("[Image #{n}]"), &shell_quote(path));
        }
        // a clipboard image, which nothing can bring back, is left out
        let mut out = String::new();
        let mut rest = text.as_str();
        while let Some(at) = rest.find("[Image #") {
            out.push_str(&rest[..at]);
            let tail = &rest[at + 8..];
            let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() && tail[digits.len()..].starts_with(']') {
                rest = &tail[digits.len() + 1..];
                rest = rest.strip_prefix(' ').unwrap_or(rest);
            } else {
                out.push_str("[Image #");
                rest = tail;
            }
        }
        out.push_str(rest);
        out
    }

    fn paste_image(&mut self) -> Option<String> {
        let Some(data) = inputs::clipboard_image() else {
            self.flash("No image on the clipboard (Cmd+V pastes text)");
            return None;
        };
        let token = self.add_image(data, "clipboard image");
        if token.is_empty() {
            None
        } else {
            Some(format!("{token} "))
        }
    }

    fn on_paste(&mut self, data: &str) -> String {
        if let Some(path) = inputs::image_path(data, &self.cwd) {
            let label = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let bytes = std::fs::read(&path).unwrap_or_default();
            let token = self.add_image(bytes, &label);
            if !token.is_empty() {
                self.image_paths
                    .insert(self.images.len(), path.to_string_lossy().into_owned());
                return format!("{token} ");
            }
        }
        let lines = paste_lines(data);
        if data.chars().count() > 1500 || lines > 20 {
            let n = self.pastes.len() + 1;
            self.pastes.insert(n, data.to_string());
            return format!("[Pasted text #{n} +{lines} lines] ");
        }
        data.to_string()
    }

    fn expand_last(&mut self) {
        let expanded = !self.renderer.lock().unwrap().expanded;
        self.renderer.lock().unwrap().set_expanded(expanded);
        if expanded && self.hidden_steps > 0 && !self.busy() {
            self.redraw_conversation(true);
            self.flash("Showing every step and command · ctrl+o to fold the commands");
            return;
        }
        self.console.lock().unwrap().redraw_all();
        self.flash(if expanded {
            "Showing every command and its output · ctrl+o to fold"
        } else {
            "Commands folded · ctrl+o to show them"
        });
    }

    pub fn flash(&mut self, text: &str) {
        self.state.flash(text, 2.0);
    }

    fn say(&mut self, text: &str, style: &str) {
        let body = vec![txt(&self.palette(), &clean(text), style)];
        self.renderer.lock().unwrap().info(body);
    }

    // ---- banner and replay --------------------------------------------------------------------------------------- //
    fn print_banner(&mut self) {
        let cfg = self.cfg();
        let meta = self.meta();
        let width = self.console.lock().unwrap().ctx.width;
        let plan = plan_text(&cfg, &meta);
        let plan = plan
            .split(" · Manage")
            .next()
            .unwrap_or("")
            .strip_prefix("Using ")
            .unwrap_or(plan.split(" · Manage").next().unwrap_or(""))
            .to_string();
        let provider = {
            let provider = py_str(cfg.get("provider"));
            if provider.is_empty() {
                "openai-responses".to_string()
            } else {
                provider
            }
        };
        let drawn = width >= brand::WIDTH + 24;
        let room = width
            .saturating_sub(if drawn { brand::WIDTH + 5 } else { 2 })
            .saturating_sub(1)
            .max(10);
        let parts = [
            py_str(cfg.get("model")),
            py_str(cfg.get("reasoning_effort")),
        ];
        let mut extra: Vec<String> = Vec::new();
        if provider != "openai-responses" {
            extra.push(provider);
        }
        extra.push(plan);
        while !extra.is_empty()
            && tui::cwidth(
                &parts
                    .iter()
                    .chain(&extra)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" · "),
            ) > room
        {
            extra.pop();
        }
        let about = parts
            .iter()
            .chain(&extra)
            .cloned()
            .collect::<Vec<_>>()
            .join(" · ");
        let mut where_ = short_path(&self.cwd);
        if tui::cwidth(&where_) > room {
            where_ = format!(
                "…{}",
                tui::cells(
                    &where_,
                    tui::cwidth(&where_) - room + 1,
                    tui::cwidth(&where_)
                )
            );
        }
        self.console.lock().unwrap().print_block(move |ctx| {
            let lines = vec![
                txt(&ctx.palette, &about, "dim"),
                txt(&ctx.palette, &where_, "dim"),
            ];
            brand::banner(&ctx.palette, crate::agent::VERSION, lines, drawn)
        });
        let mut renderer = self.renderer.lock().unwrap();
        renderer.printed = true;
        renderer.last_kind = Some("banner".to_string());
    }

    fn banner(&mut self) {
        self.console
            .lock()
            .unwrap()
            .print_block(|_| vec![BText::plain("")]);
        self.print_banner();
        if self.resumed && self.ui_shared.snap.lock().unwrap().2 > 0 {
            self.replay(true, false);
        }
    }

    fn replay(&mut self, resumed: bool, every: bool) {
        let mut entries: Vec<Value> = export::timeline(&self.dir)
            .into_iter()
            .filter(|e| {
                !matches!(
                    e.get("kind").and_then(Value::as_str),
                    Some("step" | "shared" | "refusal")
                )
            })
            .collect();
        self.hidden_steps = if every {
            0
        } else {
            entries.len().saturating_sub(REPLAY_STEPS)
        };
        if self.hidden_steps > 0 {
            self.renderer.lock().unwrap().notice(
                &format!(
                    "… {} earlier steps · ctrl+o shows them (/export the whole session)",
                    self.hidden_steps
                ),
                "dim",
            );
            entries = entries.split_off(entries.len() - REPLAY_STEPS);
            while entries
                .first()
                .is_some_and(|e| e.get("kind").and_then(Value::as_str) != Some("user"))
            {
                self.hidden_steps += 1;
                entries.remove(0);
            }
        }
        let mut started: Option<f64> = None;
        let mut last: Option<f64> = None;
        for entry in &entries {
            let kind = entry.get("kind").and_then(Value::as_str).unwrap_or("");
            if kind == "user" && !truthy(entry.get("queued")) {
                self.close_replay_turn(started, last);
                started = entry.get("ts").and_then(Value::as_f64);
            }
            self.renderer.lock().unwrap().replay(entry, &self.dir);
            last = entry
                .get("ts")
                .and_then(Value::as_f64)
                .or_else(|| {
                    entry
                        .get("result")
                        .and_then(|r| r.get("ts"))
                        .and_then(Value::as_f64)
                })
                .or(last);
        }
        self.renderer.lock().unwrap().end_group();
        self.close_replay_turn(started, last);
        if !resumed {
            return;
        }
        let (head, tail) = footer_parts(&self.cfg(), &self.meta());
        let share = context_share(&self.cfg(), &self.meta());
        let turns = py_float(self.meta().get("turn"));
        let mut note = format!("Resumed · {} model calls so far · {head}", turns as i64);
        if let Some(share) = share {
            if share != 0.0 {
                note += &format!(" · {:.0}% context", share * 100.0);
            }
        }
        if !tail.is_empty() {
            note += &format!(" · {tail}");
        }
        self.renderer.lock().unwrap().notice(&note, "dim");
    }

    fn close_replay_turn(&mut self, started: Option<f64>, last: Option<f64>) {
        let mut renderer = self.renderer.lock().unwrap();
        if renderer.in_turn {
            let took = match (started, last) {
                (Some(started), Some(last)) if last >= started => {
                    format!("Worked for {}", tui::duration(last - started))
                }
                _ => "Done".to_string(),
            };
            let p = self.palette();
            let mut text = BText::new();
            push(&mut text, &p, "✓ ", "ok");
            push(&mut text, &p, &took, "dim");
            renderer.close_turn(text);
        }
    }

    fn redraw_conversation(&mut self, every: bool) {
        {
            let mut console = self.console.lock().unwrap();
            console.blocks_clear();
        }
        {
            let mut renderer = self.renderer.lock().unwrap();
            renderer.printed = false;
            renderer.in_turn = false;
            renderer.in_reply = false;
            renderer.end_group();
            renderer.last_kind = None;
        }
        self.console
            .lock()
            .unwrap()
            .print_block(|_| vec![BText::plain("")]);
        self.print_banner();
        if self.ui_shared.snap.lock().unwrap().2 > 0 {
            self.replay(false, every);
        }
    }

    fn refresh_models_later(&self) {
        let (agent, dir) = (self.agent.clone(), self.dir.clone());
        std::thread::spawn(move || {
            if !session::models_stale() {
                return;
            }
            let store = auth::Store::new(None);
            if !store.has_login() {
                return;
            }
            let Ok(token) = runtime().block_on(store.access_token(false)) else {
                return;
            };
            let cfg = agent.lock().unwrap().cfg.clone();
            let api_base = py_str(cfg.get("api_base"));
            if runtime()
                .block_on(session::refresh_models(
                    &token,
                    &api_base,
                    "openai-responses",
                    30.0,
                ))
                .is_err()
            {
                return;
            }
            if let Some(window) = session::context_window(&py_str(cfg.get("model")), None) {
                if cfg.get("context_window").and_then(Value::as_i64) != Some(window) {
                    let path = dir.join("config.json");
                    if let Ok(text) = std::fs::read_to_string(&path) {
                        if let Ok(mut saved) = serde_json::from_str::<Value>(&text) {
                            if let Some(saved) = saved.as_object_mut() {
                                saved.insert("context_window".to_string(), json!(window));
                                let _ = std::fs::write(
                                    &path,
                                    serde_json::to_string_pretty(&saved).unwrap_or_default(),
                                );
                            }
                        }
                    }
                    agent
                        .lock()
                        .unwrap()
                        .cfg
                        .insert("context_window".to_string(), json!(window));
                }
            }
        });
    }

    fn goodbye(&self) -> String {
        let meta = self.meta();
        let mut parts = vec!["Session saved".to_string()];
        if py_float(meta.get("input_tokens")) != 0.0 {
            parts.push(format!(
                "{} in · {} out",
                kfmt(py_float(meta.get("input_tokens"))),
                kfmt(py_float(meta.get("output_tokens")))
            ));
        }
        let cost = cost_text_meta(&meta, false);
        if !cost.is_empty() {
            parts.push(cost);
        }
        parts.push(format!(
            "freehand -c resumes it here (or --resume {})",
            self.dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        ));
        parts.join(" · ")
    }

    // ---- sending ------------------------------------------------------------------------------------------------- //
    #[allow(clippy::type_complexity)]
    fn compose(&self, text: &str) -> (String, Vec<(String, Vec<u8>)>, Vec<String>, Vec<String>) {
        let text = self.expand_pastes(text);
        let mut images: Vec<(String, Vec<u8>)> = Vec::new();
        let mut labels: Vec<String> = Vec::new();
        let budget = attachments::budget(&self.cfg());
        let mut problems: Vec<String> = Vec::new();
        let mut seen: Vec<usize> = Vec::new();
        let mut rest = text.as_str();
        while let Some(at) = rest.find("[Image #") {
            let tail = &rest[at + 8..];
            let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() && tail[digits.len()..].starts_with(']') {
                if let Ok(n) = digits.parse::<usize>() {
                    if !seen.contains(&n) {
                        seen.push(n);
                    }
                }
                rest = &tail[digits.len() + 1..];
            } else {
                rest = tail;
            }
        }
        for n in seen {
            if let Some((label, data)) = self.images.get(&n) {
                if images.len() >= attachments::IMAGES_MAX {
                    problems.push(format!(
                        "Only {} images can be attached per message.",
                        attachments::IMAGES_MAX
                    ));
                    return (text, images, labels, problems);
                }
                match attachments::prepare(data, budget) {
                    Ok(data) => {
                        labels.push(format!("[Image #{n}] {label} · {}", size_text(data.len())));
                        images.push((label.clone(), data));
                    }
                    Err(exc) => problems.push(format!("{label} was not attached ({exc})")),
                }
            }
        }
        let (found, notes) = inputs::find_images(
            &text,
            &self.cwd,
            budget,
            attachments::IMAGES_MAX - images.len(),
        );
        problems.extend(notes);
        for (path, data) in found {
            labels.push(format!("{} · {}", short_path(&path), size_text(data.len())));
            images.push((
                path.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                data,
            ));
        }
        (text, images, labels, problems)
    }

    pub fn handle(&mut self, text: &str) -> Option<String> {
        let stripped = text.trim().to_string();
        let literal = text.chars().next().is_some_and(|c| c.is_whitespace());
        if !literal && stripped.starts_with('!') {
            self.shell(&stripped);
            return None;
        }
        let mut cmd = if !stripped.is_empty() && !literal {
            stripped.split_whitespace().next().unwrap_or("").to_string()
        } else {
            String::new()
        };
        let mut stripped = stripped;
        if let Some((_, alias)) = ALIASES.iter().find(|(name, _)| *name == cmd) {
            stripped = format!("{alias}{}", &stripped[cmd.len()..]);
            cmd = alias.to_string();
        }
        if stripped.starts_with('/') && command_names().contains(&cmd.as_str()) {
            self.renderer.lock().unwrap().command_line(&stripped);
            if self.busy() && !BUSY_OK.contains(&cmd.as_str()) {
                self.prefill = stripped.clone();
                let body = vec![txt(
                    &self.palette(),
                    &format!(
                        "{cmd} runs once the model is done; it is back in the input (esc stops the model)"
                    ),
                    "dim",
                )];
                self.renderer.lock().unwrap().info(body);
                return None;
            }
            return self.command(&stripped);
        }
        let mut model_text: Option<String> = None;
        if is_command_word(&cmd, true) {
            model_text =
                usercommands::expand(&self.cwd, &stripped, self.trusted(), &command_names());
        }
        if model_text.is_none() && is_command_word(&cmd, false) {
            let menu = self.menu_commands(None);
            let near = close_matches(
                &cmd,
                &menu.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
                1,
                0.6,
            );
            self.renderer.lock().unwrap().command_line(&stripped);
            let meant = if near.is_empty() {
                String::new()
            } else {
                format!(" Did you mean {}?", near[0])
            };
            self.say(
                &format!(
                    "No command {cmd}.{meant} /help lists them; a space first sends it to the model."
                ),
                "warn",
            );
            self.prefill = stripped;
            return None;
        }
        if !self.busy()
            && session::credentials_problem(&self.cfg())
                .ok()
                .flatten()
                .is_some()
        {
            self.prefill = text.to_string();
            if self.login() {
                self.say("Your message is back in the input: Enter sends it.", "dim");
            }
            return None;
        }
        if model_text.is_none() && !stripped.starts_with('/') {
            // a skill named in the middle of the message
            let inline =
                usercommands::expand_inline(&self.cwd, text, self.trusted(), &command_names());
            if inline != text {
                model_text = Some(inline);
            }
        }
        let (model_text, images, labels, problems) =
            self.compose(model_text.as_deref().unwrap_or(text));
        if self.busy() {
            if !images.is_empty() {
                self.renderer.lock().unwrap().notice(
                    "Images go with a new message once the model is done (esc stops it); your message is back in the input.",
                    "warn",
                );
                self.prefill = text.to_string();
                return None;
            }
            self.ui_shared.queued.lock().unwrap().push(text.to_string());
            self.ui_shared
                .sent_as
                .lock()
                .unwrap()
                .insert(text.to_string(), model_text.clone());
            self.shared.queue_message(&model_text, Vec::new());
            return None;
        }
        self.renderer.lock().unwrap().user(text.trim(), &labels);
        for note in &problems {
            let body = vec![txt(&self.palette(), note, "warn")];
            self.renderer.lock().unwrap().info(body);
        }
        self.start_turn(model_text, images);
        None
    }

    fn shell(&mut self, text: &str) {
        let share = !text.starts_with("!!");
        let command = if share {
            text[1..].trim().to_string()
        } else {
            text[2..].trim().to_string()
        };
        if command.is_empty() {
            return;
        }
        let limit = py_float(self.cfg().get("tool_output_max_chars")) as usize;
        let limit = if limit == 0 { 40000 } else { limit };
        let procs: Arc<Mutex<Vec<inputs::ShellProcess>>> = Arc::new(Mutex::new(Vec::new()));
        let chunks: inputs::ShellOutput = Arc::new(Mutex::new(Vec::new()));
        let (cmd, cwd, procs2, chunks2) = (
            command.clone(),
            self.cwd.clone(),
            procs.clone(),
            chunks.clone(),
        );
        let label = format!(
            "Running {}",
            command
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(48)
                .collect::<String>()
        );
        let tail_chunks = chunks.clone();
        let outcome = self.wait(
            &label,
            move || {
                let started = |proc: inputs::ShellProcess| {
                    procs2.lock().unwrap().push(proc);
                };
                inputs::run_shell(&cmd, &cwd, limit, Some(&started), Some(chunks2))
            },
            Some(Arc::new(move || {
                inputs::shown_so_far(&tail_chunks.lock().unwrap().clone(), 200_000)
            })),
        );
        let (rc, output) = match outcome {
            Ok((true, Some(got))) => got,
            Ok((false, _)) => {
                if let Some(proc) = procs.lock().unwrap().first() {
                    inputs::stop_shell(proc);
                }
                self.renderer.lock().unwrap().notice(
                    &format!(
                        "stopped: {}",
                        command
                            .lines()
                            .next()
                            .unwrap_or("")
                            .chars()
                            .take(60)
                            .collect::<String>()
                    ),
                    "warn",
                );
                return;
            }
            Ok((true, None)) => return,
            Err(exc) => {
                self.say(&format!("! failed, {exc}"), "err");
                return;
            }
        };
        self.renderer.lock().unwrap().shell(&command, rc, &output);
        if !share {
            return;
        }
        let shared = format!(
            "I ran this command myself:\n$ {command}\n{}\n[exit {rc}]",
            output.trim_end()
        );
        if self.busy() {
            self.shared.queue_message(&shared, Vec::new());
        } else {
            let result = {
                let mut agent = self.agent.lock().unwrap();
                agent.add_user_context(&shared)
            };
            if result.is_err() {
                self.renderer.lock().unwrap().notice(
                    "The model is working on this session in another Freehand window or terminal; this output was not shared.",
                    "warn",
                );
                return;
            }
            self.sync_snap();
        }
        let later = if self.busy() {
            "at its next step"
        } else {
            "with your next message"
        };
        let body = vec![txt(
            &self.palette(),
            &format!("The model will see this output {later} (!! runs without sharing)."),
            "dim",
        )];
        self.renderer.lock().unwrap().info(body);
    }

    fn trusted(&self) -> bool {
        self.cfg().get("project_instructions") != Some(&Value::Bool(false))
    }

    fn menu_commands(&self, mut skills: Option<&mut Vec<String>>) -> Vec<(String, String)> {
        let mut menu = commands();
        for entry in usercommands::available(&self.cwd, self.trusted(), &command_names()) {
            let name = format!("/{}", py_str(entry.get("name")));
            if py_str(entry.get("kind")) == "skill" {
                if let Some(skills) = skills.as_deref_mut() {
                    skills.push(name.clone());
                }
            }
            if menu.iter().any(|(n, _)| *n == name) {
                continue;
            }
            let mut about = py_str(entry.get("description"));
            if py_str(entry.get("kind")) == "skill" {
                about += " (skill)";
            }
            menu.push((name, about));
        }
        menu
    }

    fn start_turn(&mut self, text: String, images: Vec<(String, Vec<u8>)>) {
        self.shared.reset_cancel();
        self.ui_shared.busy.store(true, Ordering::Relaxed);
        self.ui_shared.stopping.store(false, Ordering::Relaxed);
        self.quit_requested = false;
        self.turns_started += 1;
        self.turn_t0 = Instant::now();
        self.renderer.lock().unwrap().stream_chars = 0;
        let app = TurnApp::capture(self);
        self.worker = Some(std::thread::spawn(move || {
            let mut message = Some(text);
            let mut attached = images;
            while let Some(text) = message.take() {
                if !app.send(&text, &attached) {
                    break;
                }
                attached = Vec::new();
                let leftovers = app.shared.take_pending(None);
                if !leftovers.is_empty() {
                    app.ui_shared.queued.lock().unwrap().clear();
                    let joined = leftovers
                        .iter()
                        .map(|(text, _)| text.clone())
                        .collect::<Vec<_>>()
                        .join("\n\n");
                    app.renderer.lock().unwrap().user(&joined, &[]);
                    message = Some(joined);
                }
            }
            app.return_pending();
            app.ui_shared.stopping.store(false, Ordering::Relaxed);
            app.renderer.lock().unwrap().close_line();
            app.ui_shared.busy.store(false, Ordering::Relaxed);
        }));
    }

    fn take_back(&mut self) -> Option<String> {
        let queued = self.ui_shared.queued.lock().unwrap().clone();
        let last = queued.last()?.clone();
        let sent = self
            .ui_shared
            .sent_as
            .lock()
            .unwrap()
            .get(&last)
            .cloned()
            .unwrap_or_else(|| last.clone());
        if !self.shared.unqueue(&sent) {
            return None;
        }
        self.ui_shared.queued.lock().unwrap().pop();
        Some(last)
    }

    fn search_history(&mut self) {
        let left = self.state.left.clone();
        let mut sent: Vec<String> = Vec::new();
        for entry in self.hist.iter().rev() {
            if !sent.contains(entry) {
                sent.push(entry.clone());
            }
        }
        if sent.is_empty() {
            self.state.flash("Nothing sent yet", 1.5);
            self.prefill = left;
            return;
        }
        let rows: Vec<(String, String)> = sent
            .iter()
            .map(|t| {
                (
                    t.lines().next().unwrap_or("").chars().take(200).collect(),
                    if t.contains('\n') {
                        format!("+{} lines", t.lines().count() - 1)
                    } else {
                        String::new()
                    },
                )
            })
            .collect();
        let pick = self.select(
            "Search what you sent",
            rows,
            0,
            "Type to filter · Enter puts it in the input",
            true,
            None,
            &[],
            "",
        );
        match pick {
            Some(Pick::Row(at)) => {
                if !left.trim().is_empty() && left != sent[at] {
                    let _ = self.history.store_string(&left);
                    self.hist.push(left);
                }
                self.prefill = sent[at].clone();
            }
            _ => self.prefill = left,
        }
    }

    fn notify(&self, elapsed: f64, status: &str) {
        let mode = {
            let mode = py_str(session::load_settings().get("notify"));
            if mode.is_empty() {
                "bell".to_string()
            } else {
                mode
            }
        };
        if elapsed < 30.0 || mode == "off" {
            return;
        }
        if mode == "system" && cfg!(target_os = "macos") {
            let message = if matches!(status, "replied" | "done") {
                "Turn finished".to_string()
            } else {
                format!("Turn ended: {status}")
            };
            let _ = std::process::Command::new("osascript")
                .args([
                    "-e",
                    &format!("display notification \"{message}\" with title \"Freehand\""),
                ])
                .output();
        } else {
            term::write_raw("\x07");
        }
    }

    fn messages(&self) -> Vec<Map<String, Value>> {
        std::fs::read_to_string(self.dir.join("messages.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|v| v.as_array().cloned())
            .map(|rows| {
                rows.into_iter()
                    .filter_map(|r| r.as_object().cloned())
                    .collect()
            })
            .unwrap_or_default()
    }

    fn save_messages(&self, records: &[Map<String, Value>]) {
        let _ = std::fs::write(
            self.dir.join("messages.json"),
            serde_json::to_string_pretty(&Value::Array(
                records.iter().cloned().map(Value::Object).collect(),
            ))
            .unwrap_or_default(),
        );
    }
}

/// What a turn's working thread needs of the session (the screen stays on this thread).
struct TurnApp {
    dir: PathBuf,
    cwd: PathBuf,
    agent: Arc<Mutex<Agent>>,
    shared: Arc<crate::agent::Shared>,
    ui_shared: Arc<SharedUi>,
    renderer: Arc<Mutex<Renderer>>,
    snaps: Snapshots,
    snap_lock: Arc<Mutex<()>>,
    fresh: Arc<AtomicBool>,
    trusted: bool,
    snap_warned: Arc<AtomicBool>,
    titling: Arc<AtomicBool>,
    status_cmd: hooks::StatusLineCommand,
}

impl TurnApp {
    fn capture(app: &mut Interactive) -> Self {
        TurnApp {
            dir: app.dir.clone(),
            cwd: app.cwd.clone(),
            agent: app.agent.clone(),
            shared: app.shared.clone(),
            ui_shared: app.ui_shared.clone(),
            renderer: app.renderer.clone(),
            snaps: app.snaps.clone(),
            snap_lock: app.snap_lock.clone(),
            fresh: Arc::new(AtomicBool::new(app.fresh)),
            trusted: app.trusted(),
            snap_warned: Arc::new(AtomicBool::new(app.snap_warned)),
            titling: Arc::new(AtomicBool::new(app.titling)),
            status_cmd: app.status_cmd.clone(),
        }
    }

    fn sync_snap(&self) {
        if let Ok(agent) = self.agent.try_lock() {
            *self.ui_shared.snap.lock().unwrap() =
                (agent.cfg.clone(), agent.meta.clone(), agent.items.len());
        }
    }

    fn return_pending(&self) {
        let pending = self.shared.take_pending(None);
        let mut queued = self.ui_shared.queued.lock().unwrap().clone();
        self.ui_shared.queued.lock().unwrap().clear();
        let sent_as = self.ui_shared.sent_as.lock().unwrap().clone();
        let mut restored: Vec<String> = Vec::new();
        for (message, _) in pending {
            match queued
                .iter()
                .position(|text| sent_as.get(text).unwrap_or(text) == &message)
            {
                Some(at) => restored.push(queued.remove(at)),
                None => restored.push(message),
            }
        }
        self.ui_shared.sent_as.lock().unwrap().clear();
        if !restored.is_empty() {
            let note = format!(
                "Not sent: {} · back in the input",
                restored
                    .iter()
                    .map(|t| t
                        .lines()
                        .next()
                        .unwrap_or("")
                        .chars()
                        .take(60)
                        .collect::<String>())
                    .collect::<Vec<_>>()
                    .join(" / ")
            );
            let palette = self
                .renderer
                .lock()
                .unwrap()
                .console
                .lock()
                .unwrap()
                .ctx
                .palette
                .clone();
            self.renderer
                .lock()
                .unwrap()
                .info(vec![txt(&palette, &note, "dim")]);
            // the screen puts it back in the input when it next draws idle
            self.ui_shared
                .queued
                .lock()
                .unwrap()
                .push(format!("\0give-back:{}", restored.join("\n\n")));
        }
    }

    fn finish_snapshot(&self) {
        if self.snaps.disabled().is_some() {
            return;
        }
        let entries = self.snaps.entries();
        if let Some(last) = entries.last() {
            if !truthy(last.get("end")) {
                let commit = py_str(last.get("commit"));
                if let Ok(found) = self.snaps.diff(&commit, None, 0, "", None) {
                    let to = py_str(found.get("to"));
                    self.snaps.finish(&commit, &to);
                }
            }
        }
    }

    /// Run one turn (in the working thread). False when interrupted or failed.
    fn send(&self, text: &str, images: &[(String, Vec<u8>)]) -> bool {
        let (asked, at) = {
            let mut agent = self.agent.lock().unwrap();
            agent.sync();
            (text.to_string(), agent.items.len())
        };
        self.sync_snap();
        let sent = tui::now_secs();
        let (dir, snap_lock) = (self.dir.clone(), self.snap_lock.clone());
        let record = move |commit: Option<String>| {
            let _guard = snap_lock.lock().unwrap();
            let mut records: Vec<Value> = std::fs::read_to_string(dir.join("messages.json"))
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default();
            records.push(json!({
                "items": at,
                "commit": commit,
                "text": asked.chars().take(4000).collect::<String>(),
                "time": sent,
            }));
            let _ = std::fs::write(
                dir.join("messages.json"),
                serde_json::to_string_pretty(&Value::Array(records)).unwrap_or_default(),
            );
        };
        let label = tui::fit(text.trim().lines().next().unwrap_or(""), 80);
        let ready =
            match self
                .snaps
                .checkpoint_async(&label, record, Some(self.snap_lock.clone()), None)
            {
                Ok(ready) => ready,
                Err(exc) => {
                    self.renderer.lock().unwrap().notice(&clean(&exc), "err");
                    return false;
                }
            };
        let gate = Arc::new(AtomicBool::new(false));
        {
            let gate = gate.clone();
            let ready2 = ready.clone();
            std::thread::spawn(move || {
                ready2.wait();
                gate.store(true, Ordering::Relaxed);
            });
        }
        let mut parts: Vec<Value> = Vec::new();
        for (_, data) in images {
            let _ = export::store_image(&self.dir, data);
            if let Some(part) = crate::agent::image_part(data) {
                parts.push(part);
            }
        }
        let mut text = text.to_string();
        if self.fresh.swap(false, Ordering::Relaxed) {
            text = session::context_block(&self.cwd, 40000, self.trusted, None) + &text;
        }
        let t0 = Instant::now();
        let ui_shared = self.ui_shared.clone();
        let outcome = {
            let mut agent = self.agent.lock().unwrap();
            agent.tools_gate = Some(gate);
            let mut on_cancel = move |agent: &mut Agent| {
                let (said, said_at) = ui_shared.said.lock().unwrap().clone();
                let cut = if agent.items.len() == said_at {
                    said.trim().to_string()
                } else {
                    String::new()
                };
                let kept = if cut.is_empty() {
                    None
                } else {
                    said_item(agent.provider.name(), &cut)
                };
                if kept.is_some() {
                    let mut fields = Map::new();
                    fields.insert("text".to_string(), json!(cut));
                    agent.journal("assistant", fields);
                }
                agent.interrupted();
                if let Some(kept) = kept {
                    agent.items.push(kept);
                    agent.save_transcript(true);
                    agent.save_meta();
                }
            };
            let result = runtime().block_on(agent.submit_on_cancel(
                &text,
                parts,
                false,
                Some(&mut on_cancel),
                true,
            ));
            agent.tools_gate = None;
            result
        };
        self.sync_snap();
        let (status, summary) = match outcome {
            Ok(pair) => pair,
            Err(AgentError::Cancelled) => {
                self.ui_shared.said.lock().unwrap().0.clear();
                wait_stage(&self.ui_shared, &self.renderer, true);
                self.renderer.lock().unwrap().interrupted();
                self.return_pending();
                return false;
            }
            Err(AgentError::SessionBusy(message)) => {
                ready.wait();
                wait_stage(&self.ui_shared, &self.renderer, true);
                let mut renderer = self.renderer.lock().unwrap();
                renderer.settle(false);
                let palette = renderer.console.lock().unwrap().ctx.palette.clone();
                renderer.close_turn(txt(&palette, &message, "err"));
                return false;
            }
            Err(exc) => {
                ready.wait();
                wait_stage(&self.ui_shared, &self.renderer, true);
                let mut renderer = self.renderer.lock().unwrap();
                renderer.settle(false);
                let palette = renderer.console.lock().unwrap().ctx.palette.clone();
                renderer.close_turn(txt(&palette, &format!("error: {exc}"), "err"));
                return false;
            }
        };
        ready.wait();
        self.finish_snapshot();
        if let Some(disabled) = self.snaps.disabled() {
            if !self.snap_warned.swap(true, Ordering::Relaxed) {
                self.renderer.lock().unwrap().notice(&disabled, "warn");
            }
        }
        wait_stage(&self.ui_shared, &self.renderer, false);
        {
            let mut renderer = self.renderer.lock().unwrap();
            renderer.settle(true);
            renderer.close_line();
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let mut payload = Map::new();
        payload.insert(
            "session".to_string(),
            json!(self
                .dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()),
        );
        payload.insert("cwd".to_string(), json!(self.cwd.to_string_lossy()));
        payload.insert("status".to_string(), json!(status));
        payload.insert(
            "elapsed_s".to_string(),
            json!((elapsed * 10.0).round() / 10.0),
        );
        hooks::run_event("post_turn", &payload, Some(&self.cwd), false);
        self.status_cmd.trigger();
        let palette = self
            .renderer
            .lock()
            .unwrap()
            .console
            .lock()
            .unwrap()
            .ctx
            .palette
            .clone();
        if status == "context_full" {
            self.renderer.lock().unwrap().close_turn(txt(
                &palette,
                &format!(
                    "The conversation no longer fits: {summary}. /context opens the transcript so you can cut it down (the model's own edits work the same way), /new starts a fresh session, /model can switch to a model with a larger window."
                ),
                "err",
            ));
        } else if status != "replied" && status != "done" {
            self.renderer.lock().unwrap().close_turn(txt(
                &palette,
                &format!("{status}: {summary}"),
                "err",
            ));
        } else {
            self.renderer.lock().unwrap().worked(elapsed);
            if !self.titling.swap(true, Ordering::Relaxed) && session::auto_titles() {
                let dir = self.dir.clone();
                std::thread::spawn(move || {
                    let _ = runtime().block_on(session::auto_title(&dir));
                });
            }
        }
        // notify + context-full warning, as the original
        let mode = {
            let mode = py_str(session::load_settings().get("notify"));
            if mode.is_empty() {
                "bell".to_string()
            } else {
                mode
            }
        };
        if elapsed >= 30.0 && mode != "off" {
            if mode == "system" && cfg!(target_os = "macos") {
                let message = if matches!(status.as_str(), "replied" | "done") {
                    "Turn finished".to_string()
                } else {
                    format!("Turn ended: {status}")
                };
                let _ = std::process::Command::new("osascript")
                    .args([
                        "-e",
                        &format!("display notification \"{message}\" with title \"Freehand\""),
                    ])
                    .output();
            } else {
                term::write_raw("\x07");
            }
        }
        let (cfg, meta, _) = self.ui_shared.snap.lock().unwrap().clone();
        let window = py_float(cfg.get("context_window"));
        let last = py_float(meta.get("last_context_tokens"));
        if window != 0.0 && last >= 0.85 * window && status != "context_full" {
            self.renderer.lock().unwrap().notice(
                &format!(
                    "The context is {:.0}% full. The model sees this too and can trim its transcript; /context lets you do it.",
                    100.0 * last / window
                ),
                "warn",
            );
        }
        matches!(status.as_str(), "replied" | "done")
    }
}

fn is_command_word(cmd: &str, with_dash: bool) -> bool {
    // /[a-z0-9][a-z0-9_-]* (expandable) or /[a-z0-9_-]+ (near-miss check)
    let Some(rest) = cmd.strip_prefix('/') else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    let mut chars = rest.chars();
    let first = chars.next().unwrap();
    if with_dash {
        if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
            return false;
        }
    } else if !(first.is_ascii_lowercase()
        || first.is_ascii_digit()
        || first == '_'
        || first == '-')
    {
        return false;
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// difflib.get_close_matches, near enough: SequenceMatcher ratio over the whole strings.
pub fn close_matches(word: &str, options: &[String], n: usize, cutoff: f64) -> Vec<String> {
    let mut scored: Vec<(f64, String)> = options
        .iter()
        .map(|option| (similarity(word, option), option.clone()))
        .filter(|(score, _)| *score >= cutoff)
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored
        .into_iter()
        .take(n)
        .map(|(_, option)| option)
        .collect()
}

fn similarity(a: &str, b: &str) -> f64 {
    // longest common subsequence ratio, difflib's measure in spirit
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let mut prev = vec![0usize; b.len() + 1];
    for ca in &a {
        let mut cur = vec![0usize; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = if ca == cb {
                prev[j] + 1
            } else {
                prev[j + 1].max(cur[j])
            };
        }
        prev = cur;
    }
    2.0 * prev[b.len()] as f64 / (a.len() + b.len()) as f64
}

pub fn shell_quote(path: &str) -> String {
    if !path.is_empty()
        && path
            .chars()
            .all(|c| c.is_alphanumeric() || "_@%+=:,./-".contains(c))
    {
        path.to_string()
    } else {
        format!("'{}'", path.replace('\'', "'\"'\"'"))
    }
}

impl Interactive {
    fn set_session_config(&mut self, key: &str, value: Value) {
        {
            let mut agent = self.agent.lock().unwrap();
            agent.cfg.insert(key.to_string(), value.clone());
        }
        let path = self.dir.join("config.json");
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(mut cfg) = serde_json::from_str::<Value>(&text) {
                if let Some(cfg) = cfg.as_object_mut() {
                    cfg.insert(key.to_string(), value);
                    let _ = std::fs::write(
                        &path,
                        serde_json::to_string_pretty(&Value::Object(cfg.clone()))
                            .unwrap_or_default(),
                    );
                }
            }
        }
        self.sync_snap();
    }

    fn set_config(&mut self, key: &str, value: Value) {
        self.set_session_config(key, value.clone());
        let cfg = self.cfg();
        let _ = session::save_session_setting(&cfg, key, value.clone());
        if self.overrides.contains_key(key) {
            self.overrides.insert(key.to_string(), value);
        }
    }

    fn permissions(&self) -> Map<String, Value> {
        let cfg = self.cfg();
        PERMISSION_KEYS
            .iter()
            .filter_map(|key| cfg.get(*key).map(|v| (key.to_string(), v.clone())))
            .collect()
    }

    fn credentials(&self) -> Vec<String> {
        let store = auth::Store::new(None);
        let acct = store.active();
        let cfg = self.cfg();
        let meta = self.meta();
        let mut found: Vec<String> = Vec::new();
        let chatgpt = py_str(meta.get("auth")) == "chatgpt" || plan_signs(&cfg);
        let env = py_str(cfg.get("api_key_env"));
        if let Some(acct) = acct.as_ref().and_then(Value::as_object) {
            if truthy(acct.get("refresh_token")) {
                let who = {
                    let email = py_str(acct.get("email"));
                    if email.is_empty() {
                        py_str(acct.get("subject"))
                    } else {
                        email
                    }
                };
                found.push(format!(
                    "ChatGPT sign-in ({who}){}{}",
                    if truthy(acct.get("plan_usage")) {
                        ""
                    } else {
                        ", plan usage not enabled"
                    },
                    if chatgpt { " (in use)" } else { "" }
                ));
            }
        }
        if copilot::ready() {
            found.push("GitHub Copilot (official runtime)".to_string());
        }
        let saved = store.api_keys();
        let mut names: Vec<String> = cli::KEY_SERVICES
            .iter()
            .map(|(_, _, _, var)| var.to_string())
            .chain(saved.keys().cloned())
            .collect();
        names.sort();
        names.dedup();
        for name in names {
            let used = if name == env && !chatgpt {
                " (in use)"
            } else {
                ""
            };
            if std::env::var(&name).is_ok_and(|v| !v.is_empty()) {
                found.push(format!("{name} in the environment{used}"));
            } else if saved.contains_key(&name) {
                found.push(format!("{name} saved{used}"));
            }
        }
        found
    }

    fn status(&mut self) {
        let cfg = self.cfg();
        let meta = self.meta();
        let window = py_float(cfg.get("context_window"));
        let used = py_float(meta.get("last_context_tokens")) as i64;
        let input = py_float(meta.get("input_tokens"));
        let cached = if input != 0.0 {
            format!(
                " ({:.0}% cached)",
                100.0 * py_float(meta.get("cached_tokens")) / input
            )
        } else {
            String::new()
        };
        let credentials = self.credentials();
        let servers = mcp::servers(&session::load_settings()).len();
        let skills = session::skills(&self.cwd, self.trusted()).len();
        let cost = cost_text_meta(&meta, true);
        let rows: Vec<(String, String, String)> = vec![
            (
                "Model".into(),
                format!(
                    "{} · {} · {}",
                    py_str(cfg.get("model")),
                    py_str(cfg.get("reasoning_effort")),
                    {
                        let provider = py_str(cfg.get("provider"));
                        if provider.is_empty() {
                            "openai-responses".to_string()
                        } else {
                            provider
                        }
                    }
                ),
                String::new(),
            ),
            ("Account".into(), plan_text(&cfg, &meta), String::new()),
            (
                "Credentials".into(),
                if credentials.is_empty() {
                    "none: /login".to_string()
                } else {
                    credentials.join(" · ")
                },
                if credentials.is_empty() {
                    "warn".to_string()
                } else {
                    String::new()
                },
            ),
            (
                "Context".into(),
                format!(
                    "{} tokens{}",
                    thousands(used),
                    if window != 0.0 {
                        format!(
                            " of {} ({:.0}%)",
                            thousands(window as i64),
                            100.0 * used as f64 / window
                        )
                    } else {
                        String::new()
                    }
                ),
                String::new(),
            ),
            (
                "This session".into(),
                format!(
                    "model calls {} · tool calls {} · context edits {}",
                    py_float(meta.get("model_calls")) as i64,
                    py_float(meta.get("tool_calls")) as i64,
                    py_float(meta.get("transcript_edits")) as i64
                ),
                String::new(),
            ),
            (
                "Tokens".into(),
                format!(
                    "in {}{cached} · out {}{}",
                    thousands(input as i64),
                    thousands(py_float(meta.get("output_tokens")) as i64),
                    if cost.is_empty() {
                        String::new()
                    } else {
                        format!(" · {cost}")
                    }
                ),
                String::new(),
            ),
            (
                "Extras".into(),
                format!(
                    "{servers} MCP server{} (/mcp) · {skills} skill{} (/skills)",
                    if servers != 1 { "s" } else { "" },
                    if skills != 1 { "s" } else { "" }
                ),
                String::new(),
            ),
            ("Session".into(), short_path(&self.dir), String::new()),
        ];
        let label_w = rows.iter().map(|(l, _, _)| l.len()).max().unwrap_or(0);
        let body: Vec<BText> = rows
            .into_iter()
            .map(|(label, value, style)| {
                let p = self.palette();
                let mut t = txt(&p, &format!("{label:<label_w$}   "), "dim");
                push(&mut t, &p, &value, &style);
                t
            })
            .collect();
        self.renderer.lock().unwrap().info(body);
    }

    fn help(&mut self) {
        self.renderer.lock().unwrap().info(Vec::new());
        // deferred: rebuilt at the width it is drawn at
        let at = self.console.lock().unwrap().mark() - 1;
        let _ = at;
        self.console.lock().unwrap().print_block(|ctx| {
            let p = &ctx.palette;
            let mut out: Vec<BText> = Vec::new();
            let name_w = COMMAND_GROUPS
                .iter()
                .flat_map(|(_, group)| group.iter().map(|(n, _)| n.len() + 2))
                .max()
                .unwrap_or(0);
            for (n, (title, group)) in COMMAND_GROUPS.iter().enumerate() {
                if n > 0 {
                    out.push(BText::plain(""));
                }
                out.push(txt(p, title, "title"));
                for (name, about) in *group {
                    let mut t = txt(
                        p,
                        &format!("  {name:<width$}", width = name_w - 2),
                        "accent",
                    );
                    t.append("  ", None);
                    let about_lines = wrap_line(
                        &txt(p, about, "dim"),
                        ctx.width.saturating_sub(name_w + 6).max(20),
                        ctx.screen,
                    );
                    for (i, line) in about_lines.into_iter().enumerate() {
                        if i == 0 {
                            let mut first = t.clone();
                            first.append_text(line);
                            out.push(first);
                        } else {
                            let mut rest = BText::plain(&" ".repeat(name_w + 2));
                            rest.append_text(line);
                            out.push(rest);
                        }
                    }
                }
            }
            out.push(BText::plain(""));
            out.push(txt(p, "Keys", "title"));
            let mut keys: Vec<(&str, &str)> = tui::SHORTCUTS.to_vec();
            keys.push(("\\ enter", "new line"));
            keys.push(("?", "these keys"));
            let key_w = keys.iter().map(|(k, _)| k.len()).max().unwrap_or(0);
            let what_w = keys.iter().map(|(_, w)| w.len()).max().unwrap_or(0);
            let room = ctx.width.saturating_sub(4);
            let cols = ((room + 2) / (key_w + what_w + 4)).clamp(1, 3);
            let rows = keys.len().div_ceil(cols);
            for r in 0..rows {
                let mut t = BText::plain("  ");
                for c in 0..cols {
                    let i = c * rows + r;
                    if i < keys.len() {
                        push(&mut t, p, &format!("{:<key_w$}", keys[i].0), "accent");
                        t.append("  ", None);
                        push(&mut t, p, &format!("{:<what_w$}", keys[i].1), "dim");
                        t.append("  ", None);
                    }
                }
                out.push(t);
            }
            // beside the thread, as info() draws it
            gutter_lines(
                &txt(p, &format!("{PIPE}  "), "rule"),
                out,
                Some(&txt(p, &format!("{PIPE}  "), "rule")),
                ctx.width,
                ctx.screen,
            )
        });
    }

    pub fn command(&mut self, text: &str) -> Option<String> {
        let (cmd, arg) = match text.split_once(' ') {
            Some((cmd, arg)) => (cmd, arg.trim()),
            None => (text, ""),
        };
        match cmd {
            "/quit" => return Some("quit".to_string()),
            "/undo" => self.undo(),
            "/help" => self.help(),
            "/model" => self.command_model(arg),
            "/effort" => self.command_effort(arg),
            "/thinking" => {
                let modes = ["titles", "full", "off"];
                let mut arg = arg.to_string();
                if arg.is_empty() {
                    let about = [
                        "not in the conversation (the default; -p prints one line per step)",
                        "each step's whole summary in the conversation",
                        "nothing anywhere",
                    ];
                    let current = self.renderer.lock().unwrap().thinking.clone();
                    let rows: Vec<(String, String)> = modes
                        .iter()
                        .zip(about)
                        .map(|(m, a)| (m.to_string(), a.to_string()))
                        .collect();
                    let pick = self.select(
                        "Reasoning summaries",
                        rows,
                        modes.iter().position(|m| *m == current).unwrap_or(0),
                        "",
                        false,
                        None,
                        &[],
                        "",
                    );
                    arg = match pick {
                        Some(Pick::Row(at)) => modes[at].to_string(),
                        _ => current,
                    };
                }
                if !modes.contains(&arg.as_str()) {
                    self.say(&format!("use one of: {}", modes.join(", ")), "err");
                    arg = self.renderer.lock().unwrap().thinking.clone();
                }
                self.renderer.lock().unwrap().thinking = arg.clone();
                let _ = session::save_setting("show_thinking", json!(arg));
                self.say(
                    &format!(
                        "Reasoning summaries: {arg} (the full text is always kept in the transcript)"
                    ),
                    "",
                );
            }
            "/theme" => {
                let names = style::THEMES;
                let current = if names.contains(&self.theme_setting.as_str()) {
                    self.theme_setting.clone()
                } else {
                    "auto".to_string()
                };
                let mut arg = arg.to_string();
                if arg.is_empty() {
                    let rows: Vec<(String, String)> = names
                        .iter()
                        .map(|name| {
                            let mut detail: Vec<String> = Vec::new();
                            if *name == current {
                                detail.push("current".to_string());
                            }
                            if *name == "auto" {
                                detail.push(
                                    "follow terminal appearance; /theme auto refreshes the background"
                                        .to_string(),
                                );
                            }
                            (name.to_string(), detail.join(" · "))
                        })
                        .collect();
                    let pick = self.select(
                        "Theme",
                        rows,
                        names.iter().position(|n| *n == current).unwrap_or(0),
                        "",
                        false,
                        None,
                        &[],
                        "",
                    );
                    arg = match pick {
                        Some(Pick::Row(at)) => names[at].to_string(),
                        _ => String::new(),
                    };
                }
                if names.contains(&arg.as_str()) {
                    self.theme_setting = arg.clone();
                    if style::is_palette(&arg) {
                        self.apply_theme(&arg);
                    }
                    let _ = session::save_setting("theme", json!(arg));
                    for line in self.terminal_theme.set_auto(arg == "auto") {
                        term::write_raw(&line);
                    }
                    if arg == "auto" {
                        term::write_raw(self.terminal_theme.refresh());
                    }
                } else if !arg.is_empty() {
                    self.say(&format!("/theme takes one of: {}", names.join(", ")), "err");
                }
                let shown = if names.contains(&self.theme_setting.as_str()) {
                    self.theme_setting.clone()
                } else {
                    "auto".to_string()
                };
                self.say(&format!("Theme: {shown}"), "");
            }
            "/vim" => {
                let on = match arg {
                    "on" => true,
                    "off" => false,
                    _ => !self.vim,
                };
                self.vim = on;
                self.vim_normal = false;
                let _ =
                    session::save_setting("editor_mode", json!(if on { "vim" } else { "emacs" }));
                self.say(
                    if on {
                        "Vim keys in the input: Esc for normal mode (Esc there stops the model), i to type again. /vim turns them off."
                    } else {
                        "The usual keys in the input again."
                    },
                    "dim",
                );
            }
            "/mouse" => {
                let on = match arg {
                    "on" => true,
                    "off" => false,
                    _ => !self.mouse,
                };
                self.mouse = on;
                if let Some(term) = &mut self.term {
                    term.set_mouse(on);
                }
                let _ = session::save_setting("mouse", json!(on));
                self.say(
                    if on {
                        "Mouse on: the wheel scrolls the conversation and a drag copies (Option-drag selects as the terminal does). /mouse turns it off."
                    } else {
                        "Mouse off: select and copy as the terminal does; PgUp and PgDn scroll. /mouse turns it on."
                    },
                    "dim",
                );
            }
            "/fork" => self.fork(),
            "/status" => self.status(),
            "/context" => self.context_editor(),
            "/skills" => {
                let found = session::skills(&self.cwd, self.trusted());
                if found.is_empty() {
                    let body = vec![txt(
                        &self.palette(),
                        "No skills: `freehand skills` says where they go.",
                        "dim",
                    )];
                    self.renderer.lock().unwrap().info(body);
                } else {
                    let name_w = found
                        .iter()
                        .map(|s| py_str(s.get("name")).len())
                        .max()
                        .unwrap_or(0);
                    let body: Vec<BText> = found
                        .iter()
                        .map(|s| {
                            let p = self.palette();
                            let mut t = txt(
                                &p,
                                &format!("{:<name_w$}  ", py_str(s.get("name"))),
                                "accent",
                            );
                            push(&mut t, &p, &py_str(s.get("description")), "dim");
                            t
                        })
                        .collect();
                    self.renderer.lock().unwrap().info(body);
                }
            }
            "/new" => {
                let mut overrides = self.overrides.clone();
                for (k, v) in self.permissions() {
                    overrides.insert(k, v);
                }
                match session::create(Some(&self.cwd), true, Some(&overrides), true, None, false) {
                    Ok(dir) => {
                        if let Err(exc) = self.open(&dir) {
                            self.say(&exc, "err");
                        } else {
                            self.forget_inputs();
                            self.start_over();
                            self.say(
                                &format!(
                                    "New session {}",
                                    dir.file_name()
                                        .map(|n| n.to_string_lossy().into_owned())
                                        .unwrap_or_default()
                                ),
                                "dim",
                            );
                        }
                    }
                    Err(exc) => self.say(&exc, "err"),
                }
            }
            "/resume" => self.resume(),
            "/rename" => {
                if !arg.is_empty() {
                    let _ = session::set_title(&self.dir, arg);
                    self.say(&format!("Renamed: {arg}"), "dim");
                } else {
                    self.say("Usage: /rename <title>", "dim");
                }
            }
            "/export" => {
                let target = if arg.is_empty() {
                    self.cwd.join(format!(
                        "freehand-{}.html",
                        self.dir
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default()
                    ))
                } else {
                    expand_user(arg)
                };
                let suffix = target
                    .extension()
                    .map(|e| e.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                let text = if suffix == "md" || suffix == "markdown" {
                    session::export_markdown(&self.dir, 60)
                } else {
                    export::export_html(&self.dir)
                };
                match std::fs::write(&target, text) {
                    Ok(()) => {
                        let p = self.palette();
                        let mut line = BText::plain("Saved ");
                        push(&mut line, &p, &short_path(&target), "accent");
                        self.renderer.lock().unwrap().info(vec![line]);
                    }
                    Err(exc) => self.say(&format!("/export failed, {exc}"), "err"),
                }
            }
            "/usage" => {
                let meta = self.meta();
                let input = py_float(meta.get("input_tokens"));
                let cached = if input != 0.0 {
                    format!(
                        " ({:.0}% cached)",
                        100.0 * py_float(meta.get("cached_tokens")) / input
                    )
                } else {
                    String::new()
                };
                let cost = cost_text_meta(&meta, true);
                let calls = py_float(meta.get("model_calls")) as i64;
                self.say(
                    &format!(
                        "This session: {calls} model call{} · in {}{cached} · out {}{}",
                        if calls != 1 { "s" } else { "" },
                        thousands(input as i64),
                        thousands(py_float(meta.get("output_tokens")) as i64),
                        if cost.is_empty() {
                            String::new()
                        } else {
                            format!(" · {cost}")
                        }
                    ),
                    "",
                );
                if py_str(meta.get("auth")) == "chatgpt" {
                    self.say(
                        &format!("Your ChatGPT plan's usage: {}", auth::USAGE_URL),
                        "dim",
                    );
                }
            }
            "/login" => {
                self.login();
            }
            "/logout" => self.logout(),
            "/mcp" => self.mcp_command(arg),
            "/diff" => self.diff(arg),
            "/copy" => self.copy(arg),
            _ => {}
        }
        None
    }

    fn command_model(&mut self, arg: &str) {
        let mut arg = arg.to_string();
        if arg.is_empty() {
            let models = self.models();
            let current = py_str(self.cfg().get("model"));
            if !models.is_empty() {
                let rows: Vec<(String, String)> = models
                    .iter()
                    .map(|m| {
                        (
                            m.clone(),
                            if *m == current {
                                "current".to_string()
                            } else {
                                String::new()
                            },
                        )
                    })
                    .collect();
                let pick = self.select(
                    "Model",
                    rows,
                    models.iter().position(|m| *m == current).unwrap_or(0),
                    "Used for this session and new ones · type a name the list does not have to use it",
                    true,
                    Some((
                        "Use “{}”".to_string(),
                        "a name the service did not list".to_string(),
                    )),
                    &[],
                    "",
                );
                arg = match pick {
                    Some(Pick::Typed(name)) => {
                        let key = (
                            py_str(self.cfg().get("provider")),
                            py_str(self.cfg().get("api_base")),
                        );
                        self.model_cache.entry(key).or_default().push(name.clone());
                        name
                    }
                    Some(Pick::Row(at)) => models[at].clone(),
                    _ => String::new(),
                };
            } else {
                self.say("/model NAME switches to another model.", "dim");
            }
        } else if arg != py_str(self.cfg().get("model")) {
            let known = self.models();
            if !known.is_empty() && !known.contains(&arg) {
                let close = close_matches(&arg, &known, 3, 0.4);
                let mut rows: Vec<(String, String)> =
                    close.iter().map(|m| (m.clone(), String::new())).collect();
                rows.push((
                    format!("Use {arg} anyway"),
                    "the service did not list it".to_string(),
                ));
                rows.push((
                    format!("Keep {}", py_str(self.cfg().get("model"))),
                    String::new(),
                ));
                let pick = self.select(
                    &format!("{arg} is not a model this service lists"),
                    rows,
                    0,
                    if close.is_empty() {
                        ""
                    } else {
                        "Did you mean one of these?"
                    },
                    true,
                    None,
                    &[],
                    "",
                );
                arg = match pick {
                    Some(Pick::Row(at)) if at < close.len() => close[at].clone(),
                    Some(Pick::Row(at)) if at == close.len() => arg,
                    _ => String::new(),
                };
            }
        }
        let gw = self
            .cfg()
            .get("gateway")
            .and_then(Value::as_object)
            .cloned();
        if !arg.is_empty() {
            if let Some(gw) = gw {
                let route = session::gateway_route(&arg, &gw);
                let provider = py_str(route.get("provider"));
                let current_provider = self.agent.lock().unwrap().provider.name();
                if !provider.is_empty() && provider != current_provider {
                    let had_items = self.ui_shared.snap.lock().unwrap().2 > 0;
                    let result = {
                        let mut agent = self.agent.lock().unwrap();
                        agent.switch_api(&arg, &provider, route.clone())
                    };
                    match result {
                        Ok(()) => {
                            for (k, v) in &route {
                                self.set_session_config(k, v.clone());
                            }
                            if had_items {
                                let format_name = crate::providers::FORMAT_NAMES
                                    .iter()
                                    .find(|(name, _)| *name == provider)
                                    .map(|(_, label)| *label)
                                    .unwrap_or(&provider);
                                self.say(
                                    &format!(
                                        "Switched to the {format_name} API; the transcript was converted and earlier reasoning left out."
                                    ),
                                    "dim",
                                );
                            }
                        }
                        Err(exc) => {
                            self.say(&exc, "err");
                            arg = String::new();
                        }
                    }
                }
            }
        }
        if !arg.is_empty() {
            let effort = py_str(self.cfg().get("reasoning_effort"));
            self.set_config("model", json!(arg));
            let cfg = self.cfg();
            for (key, value) in session::model_changes(&cfg, &arg) {
                self.set_session_config(&key, value);
            }
            self.renderer.lock().unwrap().server =
                urlparse_host(&py_str(self.cfg().get("api_base")));
            let window = self
                .cfg()
                .get("context_window")
                .cloned()
                .unwrap_or(Value::Null);
            self.set_session_config("context_window", window);
            let offered = session::model_efforts(&self.cfg(), None);
            let now_effort = py_str(self.cfg().get("reasoning_effort"));
            if now_effort != effort && !offered.is_empty() {
                self.say(
                    &format!(
                        "Reasoning effort: {} → {} ({arg} takes {})",
                        effort_label(&effort, &offered),
                        effort_label(&now_effort, &offered),
                        efforts_text(&offered)
                    ),
                    "dim",
                );
            }
        }
        self.say(&format!("Model: {}", py_str(self.cfg().get("model"))), "");
        self.status_cmd.trigger();
    }

    fn command_effort(&mut self, arg: &str) {
        let offered = session::model_efforts(&self.cfg(), None);
        let model = py_str(self.cfg().get("model"));
        if offered.is_empty() {
            self.say(
                &format!("The reasoning effort of {model} cannot be set."),
                "dim",
            );
            return;
        }
        let mut arg = arg.to_string();
        if arg == "off" || (arg == "on" && offered == ["none", "high"]) {
            arg = if arg == "off" { "none" } else { "high" }.to_string();
        }
        if arg.is_empty() {
            let current = py_str(self.cfg().get("reasoning_effort"));
            let rows: Vec<(String, String)> = offered
                .iter()
                .map(|e| {
                    (
                        effort_label(e, &offered),
                        if *e == current {
                            "current".to_string()
                        } else {
                            String::new()
                        },
                    )
                })
                .collect();
            let pick = self.select(
                "Reasoning effort",
                rows,
                offered.iter().position(|e| *e == current).unwrap_or(0),
                "",
                false,
                None,
                &[],
                "",
            );
            arg = match pick {
                Some(Pick::Row(at)) => offered[at].clone(),
                _ => String::new(),
            };
        }
        if offered.contains(&arg) {
            self.set_config("reasoning_effort", json!(arg));
        } else if !arg.is_empty() {
            self.say(
                &format!("{model} takes the effort {}", efforts_text(&offered)),
                "err",
            );
        }
        let current = py_str(self.cfg().get("reasoning_effort"));
        self.say(
            &format!("Reasoning effort: {}", effort_label(&current, &offered)),
            "",
        );
        self.status_cmd.trigger();
    }

    fn context_editor(&mut self) {
        let editor = std::env::var("VISUAL")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var("EDITOR").ok().filter(|v| !v.is_empty()))
            .unwrap_or_else(|| "vi".to_string());
        let path = self.dir.join("transcript.json");
        let before = std::fs::read(&path).unwrap_or_default();
        if let Some(term) = &mut self.term {
            term.suspend();
        }
        let parts = split_command(&editor);
        if let Some((program, args)) = parts.split_first() {
            let _ = std::process::Command::new(program)
                .args(args)
                .arg(&path)
                .status();
        }
        if let Some(term) = &mut self.term {
            term.resume();
        }
        if let Some(terminal) = &mut self.terminal {
            let _ = terminal.clear();
        }
        if std::fs::read(&path).unwrap_or_default() == before {
            self.say("The context is unchanged.", "dim");
        } else {
            self.say(
                "Your edits are sent with the next message (an invalid edit is reported and ignored).",
                "dim",
            );
        }
    }

    fn forget_inputs(&mut self) {
        self.images.clear();
        self.image_paths.clear();
        self.pastes.clear();
    }

    fn start_over(&mut self) {
        {
            let mut renderer = self.renderer.lock().unwrap();
            renderer.close_line();
            renderer.end_group();
            renderer.in_turn = false;
            renderer.in_reply = false;
        }
        *self.ui_shared.estimate.lock().unwrap() = None;
        self.console.lock().unwrap().blocks_clear();
        {
            let mut renderer = self.renderer.lock().unwrap();
            renderer.printed = false;
            renderer.last_kind = None;
        }
        self.console
            .lock()
            .unwrap()
            .print_block(|_| vec![BText::plain("")]);
        self.print_banner();
        if self.resumed && self.ui_shared.snap.lock().unwrap().2 > 0 {
            self.replay(true, false);
        }
    }

    fn fork(&mut self) {
        self.wait_snapshot();
        if self.ui_shared.snap.lock().unwrap().2 == 0 {
            self.say("Nothing to fork yet: send a message first.", "dim");
            return;
        }
        let before = self
            .dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let items = self.agent.lock().unwrap().items.clone();
        let messages = Value::Array(self.messages().into_iter().map(Value::Object).collect());
        match session::fork(&self.dir, Some(items), Some(messages), None) {
            Ok(dir) => {
                if let Err(exc) = self.open(&dir) {
                    self.say(&exc, "err");
                    return;
                }
                self.forget_inputs();
                self.start_over();
                self.say(
                    &format!(
                        "Forked into {}; the conversation goes on here. {before} is kept as it was: /resume or freehand --resume {before}.",
                        dir.file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default()
                    ),
                    "dim",
                );
            }
            Err(exc) => self.say(&exc, "err"),
        }
    }

    fn resume(&mut self) {
        let mut everywhere = false;
        loop {
            let found: Vec<Map<String, Value>> = if everywhere {
                session::all_sessions()
            } else {
                session::for_cwd(&self.cwd, true)
            }
            .into_iter()
            .filter(|s| py_str(s.get("path")) != self.dir.to_string_lossy())
            .collect();
            if found.is_empty()
                && !everywhere
                && session::all_sessions()
                    .iter()
                    .all(|s| py_str(s.get("path")) == self.dir.to_string_lossy())
            {
                self.say("No earlier sessions.", "dim");
                return;
            }
            let keys = format!(
                "{} · ctrl+r rename · ctrl+d delete",
                if everywhere {
                    "ctrl+a this folder"
                } else {
                    "ctrl+a every folder"
                }
            );
            let pick = self.select(
                if everywhere {
                    "Resume a session · every folder"
                } else {
                    "Resume a session"
                },
                session_rows(&found, everywhere),
                0,
                if found.is_empty() {
                    "None in this folder: ctrl+a shows every folder's."
                } else {
                    ""
                },
                true,
                None,
                &[
                    ("ctrl+a", "all"),
                    ("ctrl+r", "rename"),
                    ("ctrl+d", "delete"),
                ],
                &keys,
            );
            match pick {
                None => return,
                Some(Pick::Action(what, at)) => {
                    match what.as_str() {
                        "all" => everywhere = !everywhere,
                        "rename" => {
                            if let Some(at) = at {
                                let title = self.ask(
                                    "Rename the session",
                                    "",
                                    &py_str(found[at].get("title")),
                                );
                                if let Some(title) = title.filter(|t| !t.is_empty()) {
                                    let _ = session::set_title(
                                        Path::new(&py_str(found[at].get("path"))),
                                        &title,
                                    );
                                }
                            }
                        }
                        "delete" => {
                            if let Some(at) = at {
                                let title = {
                                    let title = py_str(found[at].get("title"));
                                    if title.is_empty() {
                                        Path::new(&py_str(found[at].get("path")))
                                            .file_name()
                                            .map(|n| n.to_string_lossy().into_owned())
                                            .unwrap_or_default()
                                    } else {
                                        title
                                    }
                                };
                                let trash = short_path(&auth::home().join("trash"));
                                let sure = self.select(
                                    &format!("Delete “{}”?", tui::fit(&title, 50)),
                                    vec![
                                        ("No, keep it".to_string(), String::new()),
                                        (
                                            "Yes, delete it".to_string(),
                                            format!(
                                                "moved to {trash}, from where it can come back"
                                            ),
                                        ),
                                    ],
                                    0,
                                    "",
                                    false,
                                    None,
                                    &[],
                                    "",
                                );
                                if matches!(sure, Some(Pick::Row(1))) {
                                    if let Err(exc) =
                                        session::trash(Path::new(&py_str(found[at].get("path"))))
                                    {
                                        self.say(&format!("Not deleted: {exc}"), "err");
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    continue;
                }
                Some(Pick::Row(at)) => {
                    let chosen = found[at].clone();
                    let path = PathBuf::from(py_str(chosen.get("path")));
                    if let Err(exc) = self.open(&path) {
                        self.say(&exc, "err");
                        return;
                    }
                    self.forget_inputs();
                    let where_ = {
                        let cwd = py_str(chosen.get("cwd"));
                        if cwd.is_empty() {
                            self.cwd.clone()
                        } else {
                            PathBuf::from(cwd)
                        }
                    };
                    let moved = where_ != self.cwd && where_.is_dir();
                    if moved {
                        self.cwd = where_.clone();
                        self.status_where.lock().unwrap().1 = where_.clone();
                        self.files = inputs::FileIndex::new(where_.clone());
                        self.history.cwd = where_.to_string_lossy().into_owned();
                    }
                    self.start_over();
                    if moved {
                        self.say(
                            &format!(
                                "This session works in {}: commands and @ files are from there now.",
                                short_path(&where_)
                            ),
                            "dim",
                        );
                    }
                    return;
                }
                Some(Pick::Typed(_)) => return,
            }
        }
    }

    fn models(&mut self) -> Vec<String> {
        let cfg = self.cfg();
        if let Some(saved) = connections::saved_models(&cfg) {
            return saved;
        }
        let key = (py_str(cfg.get("provider")), py_str(cfg.get("api_base")));
        if let Some(cached) = self.model_cache.get(&key) {
            if !cached.is_empty() {
                return cached.clone();
            }
        }
        if models_seen(&cfg) {
            let got = models_now(&cfg).unwrap_or_default();
            self.model_cache.insert(key, got.clone());
            return got;
        }
        let cfg2 = cfg.clone();
        match self.wait("Listing the models", move || list_models(&cfg2), None) {
            Ok((true, Some(got))) => {
                self.model_cache.insert(key, got.clone());
                got
            }
            Ok(_) => Vec::new(),
            Err(exc) => {
                let (_, message) = connections::discovery_error(&exc);
                self.say(&message, "err");
                Vec::new()
            }
        }
    }
}

pub fn thousands(n: i64) -> String {
    let sign = if n < 0 { "-" } else { "" };
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    format!("{sign}{out}")
}

pub fn expand_user(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(path)
}

pub fn split_command(command: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in command.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    parts.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

impl Interactive {
    // ---- signing in and out -------------------------------------------------------------------------------------- //
    pub fn login(&mut self) -> bool {
        let missing = session::credentials_problem(&self.cfg())
            .ok()
            .flatten()
            .is_some();
        let rows: Vec<(String, String)> = [
            (
                "Continue with ChatGPT",
                "your Plus or Pro plan; opens the browser",
            ),
            ("Paste an OpenAI API key", "kept in auth.json, never shown"),
            (
                "Paste an Anthropic API key",
                "for Claude models; kept the same way",
            ),
            (
                "Another service: OpenRouter, DeepSeek, Gemini…",
                "paste its API key; or a gateway or local server",
            ),
            (
                "Continue with GitHub Copilot",
                "your Copilot subscription; requires the optional official SDK",
            ),
        ]
        .iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
        let pick = self.select(
            if missing {
                "Set up Freehand"
            } else {
                "Sign in"
            },
            rows,
            0,
            &format!(
                "{}Pick how the model is reached; /login brings this list back.",
                if missing {
                    "Nothing to sign requests with yet. "
                } else {
                    ""
                }
            ),
            false,
            None,
            &[],
            "",
        );
        let Some(Pick::Row(pick)) = pick else {
            return !missing;
        };
        if pick == 3 {
            let other: Vec<&str> = cli::KEY_SERVICES
                .iter()
                .map(|(service, _, _, _)| *service)
                .chain(cli::GOOGLE_SERVICES.iter().map(|(service, _, _)| *service))
                .filter(|service| !matches!(*service, "openai" | "anthropic"))
                .collect();
            let services = session::services();
            let mut rows: Vec<(String, String)> = other
                .iter()
                .map(|service| {
                    let label = cli::KEY_SERVICES
                        .iter()
                        .find(|(s, _, _, _)| s == service)
                        .map(|(_, label, _, _)| *label)
                        .or_else(|| {
                            cli::GOOGLE_SERVICES
                                .iter()
                                .find(|(s, _, _)| s == service)
                                .map(|(_, label, _)| *label)
                        })
                        .unwrap_or(service);
                    let model = services
                        .get(*service)
                        .and_then(Value::as_object)
                        .map(|preset| py_str(preset.get("model")))
                        .unwrap_or_default();
                    (label.to_string(), model)
                })
                .collect();
            rows.push((
                "A gateway or a local server".to_string(),
                "LiteLLM, Ollama, vLLM: how to set one up".to_string(),
            ));
            let got = self.select(
                "Which service?",
                rows,
                0,
                "Its API key (for Vertex AI, the project) is asked for next; a key is kept in auth.json.",
                true,
                None,
                &[],
                "",
            );
            let Some(Pick::Row(got)) = got else {
                return !missing;
            };
            if got < other.len() {
                if cli::GOOGLE_SERVICES
                    .iter()
                    .any(|(s, _, _)| *s == other[got])
                {
                    self.login_google(other[got]);
                } else {
                    self.login_key(other[got], true);
                }
                return self.adopt_credentials();
            }
            self.say(
                &format!(
                    "A gateway (LiteLLM, OpenRouter) or a local server (Ollama, vLLM) is named in {}: \"api_base\" and \"provider\", or \"gateway\" for one that serves several model families. `freehand login --key-env NAME` saves its key.\nHow to: docs/gateway.md · {GATEWAY_DOC}",
                    short_path(&session::settings_path())
                ),
                "",
            );
            return !missing;
        }
        if pick == 4 {
            let sure = self.select(
                "Keep the GitHub sign-in in a file?",
                vec![
                    (
                        "Continue".to_string(),
                        "shows a GitHub device code next".to_string(),
                    ),
                    ("Cancel".to_string(), "nothing is saved".to_string()),
                ],
                0,
                &copilot::storage_notice(),
                false,
                None,
                &[],
                "",
            );
            if matches!(sure, Some(Pick::Row(0))) {
                self.login_copilot();
            } else {
                self.say("Copilot sign-in cancelled; nothing was saved.", "dim");
            }
        } else if pick == 0 {
            self.login_chatgpt();
        } else {
            self.login_key(["openai", "anthropic"][pick - 1], false);
        }
        let ready = self.adopt_credentials();
        if missing && !ready {
            self.say(
                "Nothing to sign requests with yet: /login brings the choices back.",
                "warn",
            );
        }
        ready
    }

    fn login_copilot(&mut self) {
        let mut data = Map::new();
        data.insert("allow_plaintext".to_string(), json!(true));
        let notices: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let notices2 = notices.clone();
        let outcome = self.wait(
            "Starting the official Copilot runtime (first use may download it)",
            move || {
                let mut notify = |message: &Value| {
                    if let Some(login) = message.get("login").and_then(Value::as_object) {
                        notices2.lock().unwrap().push(format!(
                            "Open {} and enter code {}.",
                            py_str(login.get("url")),
                            py_str(login.get("code"))
                        ));
                    }
                };
                copilot::invoke("login", Some(&data), &mut notify, 600.0)
            },
            None,
        );
        for notice in notices.lock().unwrap().iter() {
            self.say(notice, "");
        }
        match outcome {
            Ok((true, Some(result))) => {
                if truthy(result.get("authenticated")) {
                    let who = {
                        let login = py_str(result.get("login"));
                        if login.is_empty() {
                            "your GitHub account".to_string()
                        } else {
                            login
                        }
                    };
                    self.say(&format!("Signed in with GitHub Copilot as {who}."), "ok");
                    let _ = session::set_default_provider(crate::providers::COPILOT, None);
                } else {
                    self.say("GitHub Copilot sign-in was not completed.", "err");
                }
            }
            Ok(_) => self.say("Stopped waiting; nothing was changed.", "dim"),
            Err(exc) => self.say(&format!("Copilot sign-in failed: {exc}"), "err"),
        }
    }

    fn login_chatgpt(&mut self) {
        let store = auth::Store::new(None);
        let hint = cli::remote_sign_in(auth::DEFAULT_PORT);
        let notices: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let notices2 = notices.clone();
        let no_browser = hint.is_some();
        let outcome = self.wait(
            "Waiting for the sign-in in your browser",
            move || {
                let mut opts = auth::LoginOptions::default();
                if no_browser {
                    opts.open_browser = Some(Box::new(|_| {}));
                }
                opts.notify = Box::new(move |text: &str| {
                    notices2.lock().unwrap().push(text.to_string());
                });
                runtime().block_on(auth::login(&store, opts))
            },
            None,
        );
        for notice in notices.lock().unwrap().iter() {
            let (words, url) = match notice.split_once('\n') {
                Some((words, url)) => (words, url),
                None => (notice.as_str(), ""),
            };
            self.say(words, "");
            if !url.is_empty() {
                let p = self.palette();
                self.console.lock().unwrap().print_block({
                    let url = url.to_string();
                    move |ctx| vec![txt(&ctx.palette, &url, "accent")]
                });
                let _ = p;
                copy_to_clipboard(url);
                self.say("The link is on the clipboard too.", "dim");
            }
            if let Some(hint) = &hint {
                self.say(hint, "warn");
            }
        }
        match outcome {
            Ok((true, Some((acct, first)))) => {
                if !truthy(acct.get("plan_usage")) {
                    self.say(
                        "Plan usage was not granted, so Freehand cannot use your ChatGPT plan with this sign-in. /login again and allow it, or save an API key.",
                        "warn",
                    );
                    return;
                }
                let who = {
                    let email = py_str(acct.get("email"));
                    if email.is_empty() {
                        py_str(acct.get("subject"))
                    } else {
                        email
                    }
                };
                self.say(&format!("Signed in with ChatGPT as {who}."), "ok");
                if first {
                    self.say(
                        &format!(
                            "You're using your ChatGPT plan — Freehand's requests count toward your ChatGPT plan usage. Manage usage: {}",
                            auth::USAGE_URL
                        ),
                        "bold",
                    );
                }
            }
            Ok(_) => self.say(
                "Stopped waiting for the browser; nothing was changed.",
                "dim",
            ),
            Err(exc) => self.say(&format!("Sign-in failed: {exc}"), "err"),
        }
    }

    fn ask_places(&mut self, service: &str, label: &str) -> Option<Map<String, Value>> {
        let hints = [
            (
                "region",
                "Where its models are called, like us-east-1 or eu-west-1.",
            ),
            (
                "resource",
                "Your resource's name, as it appears in its endpoint address.",
            ),
            (
                "project",
                "Your Google Cloud project's ID, as `gcloud config get project` shows it.",
            ),
        ];
        let mut places = Map::new();
        for (place, offered) in session::service_places(service) {
            let hint = hints
                .iter()
                .find(|(name, _)| *name == place)
                .map(|(_, hint)| *hint)
                .unwrap_or("");
            let answer = self.ask(&format!("{label} {place}"), hint, &py_str(Some(&offered)))?;
            let answer = answer.trim().to_string();
            if let Some(problem) = session::place_problem(&place, &answer) {
                self.say(&format!("{problem} Nothing was saved."), "dim");
                return None;
            }
            places.insert(place, json!(answer));
        }
        Some(places)
    }

    fn login_google(&mut self, service: &str) {
        let Some((_, label, provider)) =
            cli::GOOGLE_SERVICES.iter().find(|(s, _, _)| *s == service)
        else {
            return;
        };
        let problem = auth::google_problem();
        if problem.as_deref() == Some(auth::GOOGLE_INSTALL) {
            self.say(auth::GOOGLE_INSTALL, "dim");
            return;
        }
        let Some(places) = self.ask_places(service, label) else {
            return;
        };
        let settings = session::service_settings(service, Some(&places), None).unwrap_or_default();
        match session::set_default_provider(provider, Some(&settings)) {
            Ok(dropped) => {
                let gone = if dropped.is_empty() {
                    String::new()
                } else {
                    format!(" (removed the previous provider's {})", dropped.join(", "))
                };
                self.say(
                    &format!(
                        "New sessions use {label} in the project {}{gone}.",
                        py_str(places.get("project"))
                    ),
                    "ok",
                );
            }
            Err(exc) => self.say(&exc, "err"),
        }
        if let Some(problem) = problem {
            self.say(&problem, "dim");
        }
    }

    fn login_key(&mut self, service: &str, default: bool) {
        let Some((_, label, provider, name)) =
            cli::KEY_SERVICES.iter().find(|(s, _, _, _)| *s == service)
        else {
            return;
        };
        let Some(places) = self.ask_places(service, label) else {
            return;
        };
        let preset = session::services()
            .get(service)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let mut model: Option<String> = None;
        if truthy(preset.get("deployment")) {
            let answer = self.ask(
                &format!("{label} deployment name"),
                "The name the model was given when it was deployed.",
                &py_str(preset.get("model")),
            );
            match answer.filter(|a| !a.trim().is_empty()) {
                Some(answer) => model = Some(answer.trim().to_string()),
                None => return,
            }
        }
        let where_ = short_path(&auth::Store::new(None).path);
        let key = self.secret(
            &format!("{label} API key"),
            &format!(
                "Paste or type it; it is not shown. It is saved in {where_}, which only your account can read."
            ),
        );
        let Some(key) = key.filter(|k| !k.is_empty()) else {
            self.say("No key given; nothing was saved.", "dim");
            return;
        };
        let outcome = cli::save_key(
            label,
            Some(provider),
            name,
            &key,
            default,
            Some(service),
            Some(&places),
            model.as_deref(),
        );
        drop(key);
        let (said, other_default) = match outcome {
            Ok(pair) => pair,
            Err(exc) => {
                self.say(&exc, "err");
                return;
            }
        };
        self.say(&format!("{label} API key saved in {where_}."), "ok");
        for line in said.iter().skip(1) {
            self.say(line, "dim");
        }
        if std::env::var(name).is_ok_and(|v| !v.is_empty()) {
            self.say(
                &format!(
                    "{name} is set in the environment and comes first; the saved key is used when it is not."
                ),
                "dim",
            );
        }
        if other_default {
            let pick = self.select(
                &format!("Use {label} for new sessions?"),
                vec![
                    (
                        "Yes".to_string(),
                        format!("new sessions use {label} and its models"),
                    ),
                    (
                        "No".to_string(),
                        format!(
                            "keep the provider you have; `freehand --provider {provider}` uses this key"
                        ),
                    ),
                ],
                0,
                "",
                false,
                None,
                &[],
                "",
            );
            if matches!(pick, Some(Pick::Row(0))) {
                let settings = session::service_settings(service, Some(&places), model.as_deref())
                    .unwrap_or_default();
                if let Ok(dropped) = session::set_default_provider(provider, Some(&settings)) {
                    let where_ = short_path(&session::settings_path());
                    let gone = if dropped.is_empty() {
                        String::new()
                    } else {
                        format!(
                            " (removed the previous provider's {} from {where_})",
                            dropped.join(", ")
                        )
                    };
                    self.say(&format!("New sessions use {label}{gone}."), "dim");
                }
            }
        }
    }

    fn adopt_credentials(&mut self) -> bool {
        if session::credentials_problem(&self.cfg())
            .ok()
            .flatten()
            .is_none()
        {
            return true;
        }
        if self.ui_shared.snap.lock().unwrap().2 > 0 || self.busy() {
            return false;
        }
        let before = self.dir.clone();
        let Ok(dir) = session::create(
            Some(&self.cwd),
            true,
            Some(&self.permissions()),
            true,
            None,
            false,
        ) else {
            return false;
        };
        let cfg: Map<String, Value> = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        let usable = session::credentials_problem(&cfg).ok().flatten().is_none();
        discard(if usable { &before } else { &dir });
        if usable && self.open(&dir).is_ok() {
            self.say(
                &format!(
                    "This session now uses {} ({}).",
                    py_str(cfg.get("model")),
                    py_str(cfg.get("provider"))
                ),
                "dim",
            );
        }
        usable
    }

    fn logout(&mut self) {
        let store = auth::Store::new(None);
        let acct = store.active();
        let mut found: Vec<(String, String, String)> = Vec::new();
        if let Some(acct) = acct.as_ref().and_then(Value::as_object) {
            if truthy(acct.get("refresh_token")) {
                found.push((
                    "chatgpt".to_string(),
                    "ChatGPT sign-in".to_string(),
                    py_str(acct.get("email")),
                ));
            }
        }
        let mut names: Vec<String> = store.api_keys().keys().cloned().collect();
        names.sort();
        for name in names {
            let service = cli::KEY_SERVICES
                .iter()
                .find(|(_, _, _, var)| *var == name)
                .map(|(_, label, _, _)| *label);
            found.push((
                name.clone(),
                match service {
                    Some(service) => format!("{service} API key"),
                    None => format!("API key {name}"),
                },
                format!("saved as {name}"),
            ));
        }
        if found.is_empty() {
            self.say(
                &format!(
                    "Nothing to remove: no ChatGPT sign-in and no saved API key.{}",
                    if self.credentials().is_empty() {
                        ""
                    } else {
                        " A key in the environment is not Freehand's to remove."
                    }
                ),
                "dim",
            );
            return;
        }
        let chosen: Vec<(String, String, String)> = if found.len() > 1 {
            let mut rows: Vec<(String, String)> = found
                .iter()
                .map(|(_, label, detail)| (label.clone(), detail.clone()))
                .collect();
            rows.push((
                "All of them".to_string(),
                "the sign-in and every saved key".to_string(),
            ));
            match self.select(
                "Remove which credential?",
                rows,
                0,
                "It is removed from auth.json; a key in the environment is not touched.",
                false,
                None,
                &[],
                "",
            ) {
                Some(Pick::Row(at)) if at == found.len() => found.clone(),
                Some(Pick::Row(at)) => vec![found[at].clone()],
                _ => return,
            }
        } else {
            found.clone()
        };
        for (what, label, _) in chosen {
            if what == "chatgpt" {
                let store2 = auth::Store::new(None);
                match self.wait(
                    "Revoking the ChatGPT sign-in",
                    move || runtime().block_on(auth::logout(&store2)),
                    None,
                ) {
                    Ok((true, Some(true))) => self.say("Signed out of ChatGPT.", ""),
                    Ok((true, _)) => self.say(
                        "Signed out of ChatGPT here; revocation was not confirmed.",
                        "",
                    ),
                    Ok(_) => self.say("Still revoking the ChatGPT sign-in in the background.", ""),
                    Err(exc) => self.say(&format!("Sign-out failed: {exc}"), "err"),
                }
            } else {
                let _ = store.set_api_key(&what, None);
                self.say(
                    &format!(
                        "Removed the saved {label}.{}",
                        if std::env::var(&what).is_ok_and(|v| !v.is_empty()) {
                            format!(" {what} is still set in the environment and stays in use.")
                        } else {
                            String::new()
                        }
                    ),
                    "",
                );
            }
        }
        if session::credentials_problem(&self.cfg())
            .ok()
            .flatten()
            .is_some()
        {
            self.say(
                "This session has nothing to sign requests with now: /login.",
                "warn",
            );
        }
    }

    // ---- /mcp, /diff, /copy -------------------------------------------------------------------------------------- //
    fn mcp_command(&mut self, arg: &str) {
        let known = mcp::servers(&session::load_settings());
        if known.is_empty() {
            self.say(
                "No MCP servers. Add one from a shell: `freehand mcp add NAME -- COMMAND [ARGS...]` or `freehand mcp add NAME --url URL`.",
                "dim",
            );
            return;
        }
        let names: Vec<String> = known.iter().map(|(name, _)| name.clone()).collect();
        let mut arg = arg.to_string();
        if !arg.is_empty() && !names.contains(&arg) {
            self.say(
                &format!(
                    "No MCP server is called {}; there are: {}.",
                    py_repr(&arg),
                    names.join(", ")
                ),
                "err",
            );
            return;
        }
        if arg.is_empty() {
            let rows: Vec<(String, String)> = known
                .iter()
                .map(|(name, spec)| (name.clone(), mcp::describe(spec)))
                .collect();
            match self.select(
                "MCP servers",
                rows,
                0,
                "Enter asks a server for its tools. The model reaches them from bash (freehand mcp tools, freehand mcp call).",
                true,
                None,
                &[],
                "",
            ) {
                Some(Pick::Row(at)) => arg = names[at].clone(),
                _ => return,
            }
        }
        let spec = known
            .iter()
            .find(|(name, _)| *name == arg)
            .map(|(_, spec)| spec.clone())
            .unwrap_or_default();
        let (name2, spec2) = (arg.clone(), spec.clone());
        let outcome = self.wait(
            &format!("Asking {arg} for its tools"),
            move || {
                let mut client = mcp::open_client(&name2, &spec2, MCP_TIMEOUT_S)?;
                client.tools()
            },
            None,
        );
        let tools = match outcome {
            Ok((true, Some(tools))) => tools,
            Ok(_) => return,
            Err(exc) => {
                self.say(&format!("{arg}: {exc}"), "err");
                return;
            }
        };
        let p = self.palette();
        let mut head = txt(&p, &arg, "title");
        push(
            &mut head,
            &p,
            &format!(
                " · {} · {} tool{}",
                mcp::describe(&spec),
                tools.len(),
                if tools.len() != 1 { "s" } else { "" }
            ),
            "dim",
        );
        let mut body = vec![head];
        let name_w = tools
            .iter()
            .map(|t| py_str(t.get("name")).len())
            .max()
            .unwrap_or(0);
        for tool in &tools {
            let mut line = txt(
                &p,
                &format!("{:<name_w$}  ", py_str(tool.get("name"))),
                "accent",
            );
            let about = py_str(tool.get("description"));
            push(
                &mut line,
                &p,
                about.trim().lines().next().unwrap_or(""),
                "dim",
            );
            body.push(line);
        }
        self.renderer.lock().unwrap().info(body);
    }

    fn diff(&mut self, arg: &str) {
        self.wait_snapshot();
        if let Some(disabled) = self.snaps.disabled() {
            self.say(
                &disabled.replace("undo is off", "there are no file checkpoints"),
                "warn",
            );
            return;
        }
        let entries = self.snaps.entries();
        if entries.is_empty() {
            self.say(
                "Nothing to compare with yet: the files are recorded when you send a message.",
                "dim",
            );
            return;
        }
        let every = arg == "all" || arg.starts_with("all ");
        let path = if every { arg[3..].trim() } else { arg }.to_string();
        let base = if every {
            entries[0].clone()
        } else {
            entries[entries.len() - 1].clone()
        };
        let found = {
            let _guard = self.snap_lock.lock().unwrap();
            file_changes(&self.snaps, &py_str(base.get("commit")), &path)
        };
        let (files, text) = match found {
            Ok(pair) => pair,
            Err(exc) => {
                self.say(&format!("Could not compare the files: {exc}"), "err");
                return;
            }
        };
        let which = if every && entries.len() > 1 {
            "your first message"
        } else {
            "your last message"
        };
        let mut since = format!("since {which}, “{}”", tui::fit(&label_text(&base), 50));
        if !every && entries.len() > 1 {
            since += " (/diff all: the whole session)";
        }
        if files.is_empty() {
            self.say(
                &format!(
                    "No file changes {since}{}",
                    if path.is_empty() {
                        ".".to_string()
                    } else {
                        format!(" in {path}.")
                    }
                ),
                "dim",
            );
            return;
        }
        self.renderer.lock().unwrap().info(Vec::new());
        self.console.lock().unwrap().print_block(move |ctx| {
            let body = diff_view(
                &files,
                &text,
                &since,
                ctx.width.saturating_sub(4),
                &ctx.palette,
            );
            gutter_lines(
                &txt(&ctx.palette, &format!("{PIPE}  "), "rule"),
                body,
                Some(&txt(&ctx.palette, &format!("{PIPE}  "), "rule")),
                ctx.width,
                ctx.screen,
            )
        });
    }

    fn replies(&self) -> Vec<String> {
        let mut out = Vec::new();
        for entry in export::timeline(&self.dir) {
            let said = match entry.get("kind").and_then(Value::as_str) {
                Some("assistant") => py_str(entry.get("text")),
                Some("finish") => py_str(entry.get("summary")),
                _ => String::new(),
            };
            if !said.trim().is_empty() {
                out.push(said);
            }
        }
        out
    }

    fn copy(&mut self, arg: &str) {
        let replies = self.replies();
        let (what, rest) = match arg.split_once(' ') {
            Some((what, rest)) => (what, rest.trim()),
            None => (arg, ""),
        };
        let code = what == "code";
        let nth = if code { rest } else { what };
        if !nth.is_empty() && !nth.chars().all(|c| c.is_ascii_digit()) {
            self.say(
                "Use /copy, /copy N (the Nth reply from the end) or /copy code.",
                "err",
            );
            return;
        }
        let n: usize = nth.parse().unwrap_or(1);
        if replies.is_empty() {
            self.say("No reply to copy yet.", "dim");
            return;
        }
        if n == 0 || n > replies.len() {
            self.say(
                &format!(
                    "There {} {} repl{} to copy from.",
                    if replies.len() == 1 { "is" } else { "are" },
                    replies.len(),
                    if replies.len() == 1 { "y" } else { "ies" }
                ),
                "dim",
            );
            return;
        }
        let mut text = replies[replies.len() - n].clone();
        let mut which = if n == 1 {
            "last reply".to_string()
        } else {
            format!("reply {n} from the end")
        };
        if code {
            let blocks = code_blocks(&text);
            if blocks.is_empty() {
                self.say(&format!("No code block in the model's {which}."), "dim");
                return;
            }
            let mut pick = 0;
            if blocks.len() > 1 {
                let rows: Vec<(String, String)> = blocks
                    .iter()
                    .map(|(lang, body)| {
                        (
                            tui::fit(body.trim().lines().next().unwrap_or(""), 70),
                            format!(
                                "{} · {} lines",
                                if lang.is_empty() { "text" } else { lang },
                                body.matches('\n').count() + 1
                            ),
                        )
                    })
                    .collect();
                match self.select(
                    "Copy which code block?",
                    rows,
                    0,
                    &format!("From the model's {which}"),
                    true,
                    None,
                    &[],
                    "",
                ) {
                    Some(Pick::Row(at)) => pick = at,
                    _ => return,
                }
            }
            text = blocks[pick].1.clone();
            which = format!("code block from the {which}");
        }
        copy_to_clipboard(&text);
        self.say(
            &format!(
                "Copied the model's {which} ({} characters).",
                thousands(text.chars().count() as i64)
            ),
            "ok",
        );
    }

    // ---- rewind and undo ----------------------------------------------------------------------------------------- //
    fn cut_point(
        &self,
        record: Option<&Map<String, Value>>,
        text: &str,
        nth: usize,
    ) -> Option<usize> {
        let items = self.agent.lock().unwrap().items.clone();
        let snippet: String = text.trim().chars().take(200).collect();
        let found: Vec<usize> = items
            .iter()
            .enumerate()
            .filter(|(_, item)| !snippet.is_empty() && user_item_text(item).contains(&snippet))
            .map(|(i, _)| i)
            .collect();
        if let Some(record) = record {
            let at = py_float(record.get("items")) as usize;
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

    fn rewind(&mut self) {
        self.wait_snapshot();
        let shown: Vec<Value> = export::timeline(&self.dir)
            .into_iter()
            .filter(|e| {
                e.get("kind").and_then(Value::as_str) == Some("user") && !truthy(e.get("queued"))
            })
            .collect();
        if shown.is_empty() {
            self.say("Nothing to rewind yet.", "dim");
            return;
        }
        let records = self.messages();
        let offset = shown.len() as i64 - records.len() as i64;
        let firsts: Vec<String> = shown
            .iter()
            .map(|e| {
                py_str(e.get("text"))
                    .trim()
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_string()
            })
            .collect();
        let rows: Vec<(String, String)> = firsts
            .iter()
            .enumerate()
            .map(|(i, first)| {
                let at = i as i64 - offset;
                let detail = if at >= 0 && (at as usize) < records.len() {
                    tui::ago(py_float(records[at as usize].get("time")), tui::now_secs())
                } else {
                    String::new()
                };
                (first.clone(), detail)
            })
            .collect();
        let pick = self.select(
            "Rewind",
            rows,
            firsts.len() - 1,
            "Go back to before one of your messages: the conversation, the files, or both",
            true,
            None,
            &[],
            "",
        );
        let Some(Pick::Row(pick)) = pick else { return };
        let record_at = pick as i64 - offset;
        let record = if record_at >= 0 && (record_at as usize) < records.len() {
            Some(records[record_at as usize].clone())
        } else {
            None
        };
        let text = py_str(shown[pick].get("text"));
        let nth = firsts[..pick]
            .iter()
            .filter(|f| *f == &firsts[pick])
            .count();
        let cut = self.cut_point(record.as_ref(), &text, nth);
        let mut changes: Vec<(String, String)> = Vec::new();
        if let Some(record) = &record {
            if truthy(record.get("commit"))
                && self.snaps.disabled().is_none()
                && self.snaps.has_checkpoint(&py_str(record.get("commit")))
            {
                changes = self
                    .snaps
                    .changes_since(&py_str(record.get("commit")))
                    .unwrap_or_default();
            }
        }
        let files = format!(
            "{} file{}",
            changes.len(),
            if changes.len() != 1 { "s" } else { "" }
        );
        let mut options: Vec<(String, String)> = Vec::new();
        if !changes.is_empty() && cut.is_some() {
            options.push((
                "Restore code and conversation".to_string(),
                format!("{files} and everything from this message on"),
            ));
        }
        if cut.is_some() {
            options.push((
                "Restore conversation".to_string(),
                "keep the files as they are".to_string(),
            ));
        }
        if !changes.is_empty() {
            options.push((
                "Restore code".to_string(),
                format!("{files}; keep the conversation"),
            ));
        }
        if options.is_empty() {
            self.say(
                "Nothing to restore: the files have not changed since, and a context edit took this message out of the transcript.",
                "dim",
            );
            return;
        }
        options.push(("Never mind".to_string(), String::new()));
        let choice = self.select(
            &format!("Rewind to before “{}”", tui::fit(&firsts[pick], 50)),
            options.clone(),
            0,
            "",
            false,
            None,
            &[],
            "",
        );
        let Some(Pick::Row(choice)) = choice else {
            return;
        };
        let what = options[choice].0.clone();
        if what == "Never mind" {
            return;
        }
        let listing = changes
            .iter()
            .take(20)
            .map(|(_, path)| path.clone())
            .collect::<Vec<_>>()
            .join(", ")
            + &if changes.len() > 20 {
                format!(" and {} more", changes.len() - 20)
            } else {
                String::new()
            };
        if what.contains("code") {
            if let Some(record) = &record {
                let commit = py_str(record.get("commit"));
                match self.snaps.restore_to(&commit, true, false) {
                    Ok(_) => {}
                    Err(exc) if exc.is_conflict() => {
                        if !self.overwrite_ok(&exc) {
                            return;
                        }
                        if let Err(exc) = self.snaps.restore_to(&commit, true, true) {
                            self.say(&format!("The files could not be restored: {exc}"), "err");
                            return;
                        }
                    }
                    Err(exc) => {
                        self.say(&format!("The files could not be restored: {exc}"), "err");
                        return;
                    }
                }
            }
        }
        if what.contains("conversation") {
            if let Some(cut) = cut {
                {
                    let mut agent = self.agent.lock().unwrap();
                    agent.items.truncate(cut);
                    agent.save_transcript(true);
                    let mut fields = Map::new();
                    fields.insert("users".to_string(), json!(pick));
                    agent.journal("rewind", fields);
                    agent.save_meta();
                }
                self.save_messages(&records[..record_at.max(0) as usize]);
                self.fresh = self.fresh || cut == 0;
                *self.ui_shared.estimate.lock().unwrap() = None;
                if !what.contains("code") && !changes.is_empty() {
                    self.agent.lock().unwrap().notes.push(format!(
                        "[harness] the user rewound the conversation to before one of their messages; the files kept the changes made after it: {listing}."
                    ));
                }
                self.prefill = text.clone();
                self.sync_snap();
                self.redraw_conversation(false);
            }
        } else if what.contains("code") {
            self.agent.lock().unwrap().notes.push(format!(
                "[harness] the user put the files back as they were before their message “{}”: {listing}.",
                firsts[pick].chars().take(80).collect::<String>()
            ));
        }
        let done = match what.as_str() {
            "Restore code and conversation" => format!("the conversation and {files}"),
            "Restore conversation" => "the conversation; the files stay as they are".to_string(),
            _ => format!("{files}; the conversation stays"),
        };
        self.say(
            &format!(
                "Rewound to before “{}”: {done}.",
                tui::fit(&firsts[pick], 60)
            ),
            "ok",
        );
    }

    fn overwrite_ok(&mut self, exc: &SnapshotError) -> bool {
        self.say(&exc.to_string(), "warn");
        // No first: Enter by habit must not overwrite the person's own work
        matches!(
            self.select(
                "Overwrite those changes too?",
                vec![
                    (
                        "No, keep my changes".to_string(),
                        "nothing is restored".to_string(),
                    ),
                    (
                        "Yes, overwrite them".to_string(),
                        "/undo right after puts them back".to_string(),
                    ),
                ],
                0,
                "",
                false,
                None,
                &[],
                "",
            ),
            Some(Pick::Row(1))
        )
    }

    fn put_back(&mut self) -> bool {
        let Some((before, paths)) = self.snaps.overwritten() else {
            return false;
        };
        self.snaps.clear_overwritten();
        if paths.is_empty() {
            return false;
        }
        let listing = paths
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
            + &if paths.len() > 20 {
                format!(" and {} more", paths.len() - 20)
            } else {
                String::new()
            };
        let pick = self.select(
            &format!(
                "Put back your changes to {} that the rewind replaced?",
                tui::fit(&listing, 60)
            ),
            vec![
                ("No, undo the last turn instead".to_string(), String::new()),
                ("Yes, put them back".to_string(), String::new()),
            ],
            0,
            "",
            false,
            None,
            &[],
            "",
        );
        if !matches!(pick, Some(Pick::Row(1))) {
            return false;
        }
        let done = match self.snaps.restore_paths(&before, &paths) {
            Ok(done) => done,
            Err(exc) => {
                self.say(&format!("The files could not be restored: {exc}"), "err");
                return true;
            }
        };
        if !done.is_empty() {
            let files = done
                .iter()
                .take(20)
                .map(|(_, path)| path.clone())
                .collect::<Vec<_>>()
                .join(", ")
                + &if done.len() > 20 {
                    format!(" and {} more", done.len() - 20)
                } else {
                    String::new()
                };
            self.agent.lock().unwrap().notes.push(format!(
                "[harness] the user put back their own changes to these files: {files}."
            ));
        }
        self.say(
            &format!(
                "Put back {} file{}.",
                done.len(),
                if done.len() != 1 { "s" } else { "" }
            ),
            "dim",
        );
        true
    }

    fn undo(&mut self) {
        self.wait_snapshot();
        if let Some(disabled) = self.snaps.disabled() {
            self.say(&disabled, "warn");
            return;
        }
        if self.snaps.overwritten().is_some() && self.put_back() {
            return;
        }
        let entries = self.snaps.entries();
        if entries.is_empty() {
            self.say("Nothing to undo in this session.", "dim");
            return;
        }
        let last = entries[entries.len() - 1].clone();
        let changes = match self.snaps.changes_since(&py_str(last.get("commit"))) {
            Ok(changes) => changes,
            Err(exc) => {
                self.say(&format!("The files could not be restored: {exc}"), "err");
                return;
            }
        };
        if changes.is_empty() {
            self.snaps.drop(&py_str(last.get("commit")));
            self.say(
                &format!(
                    "No file changes since before “{}”. /undo again to go further back.",
                    label_text(&last)
                ),
                "dim",
            );
            return;
        }
        let p = self.palette();
        let mut body = vec![BText::plain(&format!(
            "Restore the files to how they were before “{}”",
            label_text(&last)
        ))];
        // the original's line ends with a colon
        body[0].append(":", None);
        for (status, path) in changes.iter().take(30) {
            let name = match status.as_str() {
                "A" => "remove (added)",
                "M" => "restore",
                "D" => "restore (deleted)",
                other => other,
            };
            let mut line = txt(&p, &format!("  {name:<18}"), "dim");
            line.append(path, None);
            body.push(line);
        }
        if changes.len() > 30 {
            body.push(txt(&p, &format!("  … {} more", changes.len() - 30), "dim"));
        }
        self.renderer.lock().unwrap().info(body);
        let pick = self.select(
            "Undo these changes?",
            vec![
                ("No, keep them".to_string(), String::new()),
                ("Yes, restore these files".to_string(), String::new()),
            ],
            0,
            "",
            false,
            None,
            &[],
            "",
        );
        if !matches!(pick, Some(Pick::Row(1))) {
            self.say("Kept.", "dim");
            return;
        }
        let done = match self.snaps.undo(false, false) {
            Ok(done) => done,
            Err(exc) if exc.is_conflict() => {
                if !self.overwrite_ok(&exc) {
                    return;
                }
                match self.snaps.undo(false, true) {
                    Ok(done) => done,
                    Err(exc) => {
                        self.say(&format!("The files could not be restored: {exc}"), "err");
                        return;
                    }
                }
            }
            Err(exc) => {
                self.say(&format!("The files could not be restored: {exc}"), "err");
                return;
            }
        };
        let done = done.map(|(_, done)| done).unwrap_or_default();
        let files = done
            .iter()
            .take(20)
            .map(|(_, path)| path.clone())
            .collect::<Vec<_>>()
            .join(", ")
            + &if done.len() > 20 {
                format!(" and {} more", done.len() - 20)
            } else {
                String::new()
            };
        self.agent.lock().unwrap().notes.push(format!(
            "[harness] the user undid the file changes made since their message “{}”; these files are back to their earlier state: {files}.",
            py_str(last.get("label"))
        ));
        self.say(
            &format!(
                "Undone: {} file{} restored. The model will be told with your next message.",
                done.len(),
                if done.len() != 1 { "s" } else { "" }
            ),
            "ok",
        );
    }
}

/// A checkpoint's label, with … where it was cut.
pub fn label_text(entry: &Map<String, Value>) -> String {
    let label = py_str(entry.get("label"));
    if label.chars().count() >= 80 && !label.ends_with('…') {
        format!("{label}…")
    } else {
        label
    }
}

/// Remove a session that was never used, with its call trace.
pub fn discard(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
    let _ = std::fs::remove_dir_all(crate::calltrace::trace_dir(dir));
}

/// The files that differ between the checkpoint *commit* and now, and the unified diff.
#[allow(clippy::type_complexity)]
pub fn file_changes(
    snaps: &Snapshots,
    commit: &str,
    path: &str,
) -> Result<(Vec<(String, String, String, String)>, String), SnapshotError> {
    let found = snaps.diff(commit, None, 10_000_000, path, None)?;
    let files = found
        .get("files")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(|f| f.as_object())
        .map(|f| {
            let count = |key: &str| {
                if truthy(f.get("binary")) {
                    "-".to_string()
                } else {
                    py_str(f.get(key))
                }
            };
            (
                py_str(f.get("status")),
                py_str(f.get("path")),
                count("added"),
                count("deleted"),
            )
        })
        .collect();
    Ok((files, py_str(found.get("patch"))))
}

/// The answer to /diff: totals, a row per file, then the diff shaded.
pub fn diff_view(
    files: &[(String, String, String, String)],
    text: &str,
    since: &str,
    width: usize,
    p: &Palette,
) -> Vec<BText> {
    let count = |at: usize| -> i64 {
        files
            .iter()
            .filter_map(|f| match at {
                2 => f.2.parse::<i64>().ok(),
                _ => f.3.parse::<i64>().ok(),
            })
            .sum()
    };
    let mut head = txt(
        p,
        &format!(
            "{} file{} changed {since} · ",
            files.len(),
            if files.len() != 1 { "s" } else { "" }
        ),
        "dim",
    );
    push(&mut head, p, &format!("+{}", count(2)), "ok");
    head.append(" ", None);
    push(&mut head, p, &format!("−{}", count(3)), "err");
    let mut out = vec![head];
    let name_w = files
        .iter()
        .map(|f| tui::cwidth(&f.1))
        .max()
        .unwrap_or(0)
        .min(width.saturating_sub(22).max(20));
    for (status, name, added, removed) in files {
        let (mark, colour) = match status.as_str() {
            "A" => ("A", "ok"),
            "D" => ("D", "err"),
            other => (other, "warn"),
        };
        let binary = added.parse::<i64>().is_err();
        let mut line = txt(p, &format!("{mark}  "), colour);
        line.append(&format!("{:<name_w$}  ", tui::fit(name, name_w)), None);
        let add_text = if binary {
            "binary".to_string()
        } else if added != "0" {
            format!("+{added}")
        } else {
            String::new()
        };
        push(&mut line, p, &format!("{add_text:>6}"), "ok");
        let del_text = if binary || removed == "0" {
            String::new()
        } else {
            format!("−{removed}")
        };
        push(&mut line, p, &format!(" {del_text:>6}"), "err");
        out.push(line);
    }
    let lines: Vec<&str> = text.lines().collect();
    let mut shown = 0usize;
    for line in &lines {
        if line.starts_with("diff --git ") {
            out.push(BText::plain(""));
            out.push(txt(
                p,
                line.split_once(" b/").map(|(_, rest)| rest).unwrap_or(line),
                "diff.file",
            ));
            continue;
        }
        if line.starts_with("index ")
            || line.starts_with("--- ")
            || line.starts_with("+++ ")
            || line.starts_with("new file mode")
            || line.starts_with("deleted file mode")
            || line.starts_with("old mode")
            || line.starts_with("new mode")
            || line.starts_with("similarity index")
        {
            continue;
        }
        shown += 1;
        if shown > DIFF_LINES {
            let left = lines
                .iter()
                .filter(|rest| rest.starts_with(['+', '-', ' ', '@']))
                .count()
                .saturating_sub(DIFF_LINES);
            out.push(txt(
                p,
                &format!(
                    "… about {} more lines · /diff PATH shows one file or folder",
                    left.max(1)
                ),
                "dim",
            ));
            break;
        }
        let cut = tui::fit(&expand_tabs(line, 4), width.max(20));
        if line.starts_with("@@") {
            out.push(txt(p, &cut, "diff.hunk"));
        } else if line.starts_with('+') || line.starts_with('-') {
            let kind = if line.starts_with('+') {
                "diff.add"
            } else {
                "diff.del"
            };
            let mut row = BText::new();
            let mut chars = cut.chars();
            if let Some(sign) = chars.next() {
                push(&mut row, p, &sign.to_string(), &format!("{kind}.sign"));
            }
            push(&mut row, p, chars.as_str(), kind);
            let used = row.cell_len();
            if used < width {
                push(&mut row, p, &" ".repeat(width - used), kind);
            }
            out.push(row);
        } else {
            let style = if line.starts_with('\\') || line.starts_with("Binary") {
                "dim"
            } else {
                ""
            };
            out.push(txt(p, &cut, style));
        }
    }
    out
}

/// The fenced code blocks of a reply, as (language, code).
pub fn code_blocks(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        let indent = lines[i].len() - trimmed.len();
        if indent <= 3 && (trimmed.starts_with("```") || trimmed.starts_with("~~~")) {
            let fence = &trimmed[..3];
            let lang = trimmed[3..].trim().to_string();
            if !lang.contains('`') {
                let mut body: Vec<&str> = Vec::new();
                let mut j = i + 1;
                while j < lines.len() {
                    let close = lines[j].trim();
                    if close == fence {
                        break;
                    }
                    body.push(lines[j]);
                    j += 1;
                }
                if j < lines.len() {
                    out.push((lang, body.join("\n")));
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

pub fn session_rows(found: &[Map<String, Value>], folders: bool) -> Vec<(String, String)> {
    let now = tui::now_secs();
    found
        .iter()
        .map(|s| {
            let meta = s.get("meta").and_then(Value::as_object);
            let cost_usd = meta.map(|m| py_float(m.get("cost_usd"))).unwrap_or(0.0);
            let cost_known = meta
                .and_then(|m| m.get("cost_known"))
                .map(|v| *v != Value::Bool(false))
                .unwrap_or(true);
            let cost = if cost_known && cost_usd >= 0.01 {
                format!(
                    " · {}${cost_usd:.2}",
                    if meta.is_some_and(|m| py_str(m.get("auth")) == "chatgpt") {
                        "≈"
                    } else {
                        ""
                    }
                )
            } else {
                String::new()
            };
            let turns = py_float(s.get("turns")) as i64;
            let calls = format!("{turns} call{}", if turns != 1 { "s" } else { "" });
            let title = {
                let title = py_str(s.get("title"));
                if title.is_empty() {
                    "(no title)".to_string()
                } else {
                    title
                }
            };
            if folders {
                let cwd = py_str(s.get("cwd"));
                let where_ = short_path(Path::new(if cwd.is_empty() { "?" } else { &cwd }));
                let where_ = if where_.chars().count() <= 40 {
                    where_
                } else {
                    format!(
                        "…{}",
                        where_
                            .chars()
                            .skip(where_.chars().count() - 39)
                            .collect::<String>()
                    )
                };
                (
                    tui::fit(&title, 44),
                    format!(
                        "{where_} · {} · {calls}{cost}",
                        tui::ago(py_float(s.get("updated")), now)
                    ),
                )
            } else {
                (
                    title,
                    format!(
                        "{} · {calls}{cost}",
                        tui::ago(py_float(s.get("updated")), now)
                    ),
                )
            }
        })
        .collect()
}

/// Copy text: a local clipboard tool when there is one (not over SSH, where it would copy
/// on the wrong machine), else OSC 52 through the terminal.
pub fn copy_to_clipboard(text: &str) {
    let over_ssh =
        std::env::var_os("SSH_TTY").is_some() || std::env::var_os("SSH_CONNECTION").is_some();
    if !over_ssh {
        for (program, args) in [
            ("pbcopy", Vec::new()),
            ("wl-copy", Vec::new()),
            ("xclip", vec!["-selection", "clipboard"]),
            ("xsel", vec!["--clipboard", "--input"]),
        ] {
            if let Ok(mut child) = std::process::Command::new(program)
                .args(&args)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(text.as_bytes());
                }
                if child.wait().is_ok_and(|status| status.success()) {
                    return;
                }
            }
        }
    }
    term::write_raw(&tui::osc52_copy(text));
}

pub fn py_repr(text: &str) -> String {
    format!("'{text}'")
}

// ---- the screen: event loop, drawing, keys ----------------------------------------------------------------------- //

fn frag_lines(frags: &Fragments) -> Vec<Fragments> {
    let mut lines: Vec<Fragments> = vec![Vec::new()];
    for (style, text) in frags {
        for (i, part) in text.split('\n').enumerate() {
            if i > 0 {
                lines.push(Vec::new());
            }
            if !part.is_empty() {
                lines
                    .last_mut()
                    .unwrap()
                    .push((style.clone(), part.to_string()));
            }
        }
    }
    lines
}

impl Interactive {
    pub fn run(&mut self) -> i32 {
        let _ = std::fs::create_dir_all(auth::home());
        self.hist = self.history.load_history_strings();
        self.hist.reverse(); // oldest first, as prompt_toolkit's history
        let mut guard = match term::TermGuard::enter(self.mouse) {
            Ok(guard) => guard,
            Err(_) => {
                self.status_cmd.close();
                return 2;
            }
        };
        guard.set_mouse(self.mouse);
        self.term = Some(guard);
        self.terminal = Some(
            ratatui::Terminal::new(ratatui::backend::CrosstermBackend::new(std::io::stdout()))
                .expect("terminal"),
        );
        if let Some(terminal) = &mut self.terminal {
            let _ = terminal.clear();
        }
        self.input_rx = Some(spawn_input());
        for line in self
            .terminal_theme
            .set_auto(!style::is_palette(&self.theme_setting))
        {
            term::write_raw(&line);
        }
        self.banner();
        self.refresh_models_later();
        if connections::saved_models(&self.cfg()).is_none() {
            warm_models(&self.cfg());
        }
        self.ui_shared.prompt_ready.store(true, Ordering::Relaxed);
        let code = self.loop_();
        self.status_cmd.close();
        self.ui_shared.prompt_ready.store(false, Ordering::Relaxed);
        for line in self.terminal_theme.close() {
            term::write_raw(&line);
        }
        // leave the alternate screen; the conversation stays in the terminal's scrollback
        self.term = None;
        self.terminal = None;
        let plain = self.console.lock().unwrap().plain(SCROLLBACK_LINES);
        print!("{plain}");
        if !plain.is_empty() && !plain.ends_with('\n') {
            println!();
        }
        println!("{}", self.goodbye());
        code
    }

    fn loop_(&mut self) -> i32 {
        loop {
            if self.setup_due {
                self.setup_due = false;
                self.login();
                continue;
            }
            // a queued message given back by a failed turn
            let give_back: Vec<String> = {
                let mut queued = self.ui_shared.queued.lock().unwrap();
                let mut found = Vec::new();
                queued.retain(|text| {
                    if let Some(rest) = text.strip_prefix("\0give-back:") {
                        found.push(rest.to_string());
                        false
                    } else {
                        true
                    }
                });
                found
            };
            for text in give_back {
                self.state.give_back(&text);
            }
            let prefill = std::mem::take(&mut self.prefill);
            let mut skills = Vec::new();
            self.commands_cache = self.menu_commands(Some(&mut skills));
            self.state.skills = skills;
            let text = if let Some(first) = self.first.take() {
                Some(first)
            } else {
                self.read_input(&prefill)
            };
            let Some(text) = text else { break };
            if text == tui::REWIND {
                self.rewind();
                continue;
            }
            if text == tui::HISTORY {
                self.search_history();
                continue;
            }
            if text == tui::MODEL {
                self.prefill = self.state.left.clone();
                self.handle("/model");
                continue;
            }
            if text.trim().is_empty() {
                continue;
            }
            if self.handle(&text).as_deref() == Some("quit") {
                break;
            }
        }
        if self.busy() {
            self.interrupt();
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
        wait_stage(&self.ui_shared, &self.renderer, true);
        release_stage(&self.ui_shared, &self.renderer, None);
        0
    }

    /// One message read: the input at the bottom until Enter sends it (or a sentinel key
    /// asks for rewind/history/model, or Ctrl-D/Ctrl-C twice quits with None).
    fn read_input(&mut self, prefill: &str) -> Option<String> {
        self.state
            .reset_for_read(prefill, &self.commands_cache, &[]);
        self.refresh_suggest();
        self.state.finding = None;
        self.console.lock().unwrap().log.offset = 0;
        self.hist_at = None;
        if self.vim {
            self.vim_normal = false;
        }
        loop {
            self.draw_input();
            match self.next_event(Duration::from_millis(50)) {
                Some(UiEvent::Report(report)) => self.on_report(&report),
                Some(UiEvent::Input(input)) => {
                    if let Some(result) = self.on_input(input) {
                        return result;
                    }
                }
                None => {}
            }
            self.tick();
        }
    }

    fn tick(&mut self) {
        // expanded: the running command's whole output grows in the log
        if self.busy() && self.renderer.lock().unwrap().expanded {
            self.renderer.lock().unwrap().sync_group();
        }
        if !self.busy() {
            self.sync_snap();
        }
    }

    fn on_report(&mut self, report: &crate::terminal_theme::Report) {
        let (name, writes) = self.terminal_theme.report(report);
        for line in writes {
            term::write_raw(&line);
        }
        if let Some(name) = name {
            self.terminal_appearance(&name);
        }
    }

    fn next_event(&mut self, timeout: Duration) -> Option<UiEvent> {
        self.input_rx
            .as_ref()
            .and_then(|rx| rx.lock().unwrap().recv_timeout(timeout).ok())
    }

    fn refresh_suggest(&mut self) {
        let before = self.state.buffer.text_before_cursor();
        let matches = match tui::mention_query(&before) {
            Some(query) => self.files.matches(&query, 30),
            None => Vec::new(),
        };
        let commands = self.commands_cache.clone();
        self.state.suggest(&commands, &matches);
    }

    fn text_changed(&mut self) {
        self.hist_at = None;
        self.refresh_suggest();
    }

    fn submit(&mut self) -> Option<Option<String>> {
        let text = self.state.buffer.text().to_string();
        let kept = self.for_history(&text);
        let last = self.hist.last().cloned();
        let (text, append) = self.state.submit_text(Some(kept), last.as_deref());
        if let Some(append) = append {
            let _ = self.history.store_string(&append);
            self.hist.push(append);
        }
        Some(Some(text))
    }

    /// Handle one input event in the message input. Some(result) ends the read.
    fn on_input(&mut self, input: term::Input) -> Option<Option<String>> {
        use crossterm::event::{KeyCode, KeyModifiers};
        match input {
            term::Input::Eof => Some(None),
            term::Input::Paste(data) => {
                if self.state.finding.is_some() {
                    let data = data.replace('\n', " ");
                    self.state.find.insert_text(&data);
                    self.find_changed();
                } else if !self.vim_normal {
                    let data = data.replace("\r\n", "\n").replace('\r', "\n");
                    let inserted = self.on_paste(&data);
                    self.state.buffer.insert_text(&inserted);
                    self.text_changed();
                }
                None
            }
            term::Input::Mouse(mouse) => {
                self.on_mouse(mouse);
                None
            }
            term::Input::Key(key) => {
                let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
                let alt = key.modifiers.contains(KeyModifiers::ALT);
                let finding = self.state.finding.is_some();
                // Ctrl-F search keys first
                if finding {
                    return self.on_find_key(key);
                }
                if ctrl && key.code == KeyCode::Char('f') {
                    if self.state.start_find(true) {
                        self.find_changed();
                    }
                    return None;
                }
                if ctrl && key.code == KeyCode::Char('c') {
                    if self.busy() {
                        self.interrupt();
                    } else if !self.state.buffer.is_empty() {
                        self.clear_input();
                    } else if tui::now_secs() - self.state.last_ctrl_c < 1.5 {
                        return Some(None);
                    } else {
                        self.state.last_ctrl_c = tui::now_secs();
                        self.state.flash("Press Ctrl-C again to quit", 1.5);
                    }
                    return None;
                }
                if ctrl && key.code == KeyCode::Char('o') {
                    self.expand_last();
                    return None;
                }
                if ctrl && key.code == KeyCode::Char('l') {
                    if let Some(terminal) = &mut self.terminal {
                        let _ = terminal.clear();
                    }
                    self.console.lock().unwrap().redraw_all();
                    return None;
                }
                match key.code {
                    KeyCode::PageUp => {
                        if self.state.help {
                            self.state.help_page = self.state.help_page.saturating_sub(1);
                        } else {
                            let page = self.console.lock().unwrap().log.page;
                            self.console.lock().unwrap().log.scroll(page as i64);
                        }
                        return None;
                    }
                    KeyCode::PageDown => {
                        if self.state.help {
                            self.state.help_page += 1;
                        } else {
                            let page = self.console.lock().unwrap().log.page;
                            self.console.lock().unwrap().log.scroll(-(page as i64));
                        }
                        return None;
                    }
                    KeyCode::End if ctrl || self.console.lock().unwrap().log.offset > 0 => {
                        self.console.lock().unwrap().log.bottom();
                        return None;
                    }
                    KeyCode::Up if alt || ctrl => {
                        let mut console = self.console.lock().unwrap();
                        console.log.marks = console.user_marks();
                        if !console.log.to_mark(-1) {
                            drop(console);
                            self.state.flash("No earlier message of yours", 1.5);
                        }
                        return None;
                    }
                    KeyCode::Down if alt || ctrl => {
                        let mut console = self.console.lock().unwrap();
                        console.log.marks = console.user_marks();
                        console.log.to_mark(1);
                        return None;
                    }
                    _ => {}
                }
                if self.vim && self.vim_normal {
                    return self.on_vim_normal(key);
                }
                self.on_edit_key(key)
            }
        }
    }

    fn on_mouse(&mut self, mouse: crossterm::event::MouseEvent) {
        use crossterm::event::{MouseButton, MouseEventKind};
        if !self.mouse {
            return;
        }
        let (row, col) = (mouse.row as usize, mouse.column as usize);
        let mut console = self.console.lock().unwrap();
        match mouse.kind {
            MouseEventKind::ScrollUp => console.log.scroll(3),
            MouseEventKind::ScrollDown => console.log.scroll(-3),
            MouseEventKind::Down(MouseButton::Left) => console.log.press(row, col),
            MouseEventKind::Drag(MouseButton::Left) => console.log.drag(row, col),
            MouseEventKind::Up(MouseButton::Left) => {
                if let Some(text) = console.log.release() {
                    drop(console);
                    copy_to_clipboard(&text);
                    self.state
                        .flash(&format!("Copied {} characters", text.chars().count()), 2.0);
                }
            }
            _ => {}
        }
    }

    fn clear_input(&mut self) {
        let text = self.state.clear_input_text();
        if !text.is_empty() {
            let _ = self.history.store_string(&text);
            self.hist.push(text);
        }
        self.text_changed();
    }

    fn find_changed(&mut self) {
        let mut console = self.console.lock().unwrap();
        self.state.find_changed(&mut console.log);
    }

    fn on_find_key(&mut self, key: crossterm::event::KeyEvent) -> Option<Option<String>> {
        use crossterm::event::{KeyCode, KeyModifiers};
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let moving = self.state.finding.as_deref() == Some("moving");
        match key.code {
            KeyCode::Esc => {
                self.state.end_find();
                self.console.lock().unwrap().log.end_search();
            }
            KeyCode::Char('c') if ctrl => {
                self.state.end_find();
                self.console.lock().unwrap().log.end_search();
            }
            KeyCode::Enter | KeyCode::Up => self.step_find(-1),
            KeyCode::Down => self.step_find(1),
            KeyCode::Char('p') if ctrl => self.step_find(-1),
            KeyCode::Char('n') if ctrl => self.step_find(1),
            KeyCode::Char('f') if ctrl => self.step_find(-1),
            KeyCode::Char('n') if moving => self.step_find(-1),
            KeyCode::Char('N') if moving => self.step_find(1),
            KeyCode::Backspace => {
                self.state.find.delete_before_cursor(1);
                self.find_changed();
            }
            KeyCode::Char(ch) if !ctrl => {
                self.state.find.insert_text(&ch.to_string());
                self.find_changed();
            }
            _ => {}
        }
        None
    }

    fn step_find(&mut self, step: i64) {
        self.state.finding = Some("moving".to_string());
        let mut console = self.console.lock().unwrap();
        self.state.step_find(&mut console.log, step);
    }

    fn on_edit_key(&mut self, key: crossterm::event::KeyEvent) -> Option<Option<String>> {
        use crossterm::event::{KeyCode, KeyModifiers};
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let menu = self.state.menu_visible();
        match key.code {
            KeyCode::Enter if alt => {
                self.state.buffer.insert_text("\n");
                self.text_changed();
            }
            KeyCode::Enter => {
                if menu {
                    match self.state.accept_menu_enter(NEEDS_ARG) {
                        Some(tui::MenuEnter::Completed) => {
                            self.text_changed();
                            return None;
                        }
                        Some(tui::MenuEnter::Submit) => return self.submit(),
                        Some(tui::MenuEnter::Accepted(insert)) => {
                            if insert.ends_with('/') {
                                self.refresh_suggest();
                            }
                            return None;
                        }
                        None => {}
                    }
                }
                if self.state.buffer.text_before_cursor().ends_with('\\') {
                    self.state.buffer.delete_before_cursor(1);
                    self.state.buffer.insert_text("\n");
                    self.text_changed();
                    return None;
                }
                return self.submit();
            }
            KeyCode::Char('j') if ctrl => {
                self.state.buffer.insert_text("\n");
                self.text_changed();
            }
            KeyCode::Tab => {
                if menu {
                    self.accept_menu_refresh();
                }
            }
            KeyCode::Up | KeyCode::Char('p') if menu && (key.code == KeyCode::Up || ctrl) => {
                self.state.menu_move(-1);
            }
            KeyCode::Down | KeyCode::Char('n') if menu && (key.code == KeyCode::Down || ctrl) => {
                self.state.menu_move(1);
            }
            KeyCode::Up => {
                if self.state.help {
                    self.state.help_page = self.state.help_page.saturating_sub(1);
                } else if self.state.buffer.is_empty()
                    && self.busy()
                    && !self.ui_shared.queued.lock().unwrap().is_empty()
                {
                    match self.take_back() {
                        Some(text) => {
                            let at = text.chars().count();
                            self.state.buffer.restore_document(&text, at);
                            self.text_changed();
                        }
                        None => self.state.flash("The model has read it already", 2.0),
                    }
                } else {
                    self.history_move(-1);
                }
            }
            KeyCode::Down => {
                if self.state.help {
                    self.state.help_page += 1;
                } else {
                    self.history_move(1);
                }
            }
            KeyCode::Esc => {
                if self.vim {
                    self.vim_normal = true;
                    self.state.vim_normal = true;
                } else if menu {
                    self.state.menu_closed = true;
                } else if self.state.help {
                    self.state.help = false;
                } else if self.busy() {
                    self.interrupt();
                } else if tui::now_secs() - self.state.last_esc < 1.0 {
                    self.state.last_esc = 0.0;
                    if self.state.buffer.is_empty() {
                        return Some(Some(tui::REWIND.to_string()));
                    }
                    self.clear_input();
                } else {
                    self.state.last_esc = tui::now_secs();
                    self.state.flash(
                        if self.state.buffer.is_empty() {
                            "Esc again to rewind"
                        } else {
                            "Esc again to clear the input"
                        },
                        1.0,
                    );
                }
            }
            KeyCode::Char('r') if ctrl && !menu => {
                self.state.left = self.state.buffer.text().to_string();
                return Some(Some(tui::HISTORY.to_string()));
            }
            KeyCode::Char('p') | KeyCode::Char('P') if alt => {
                if self.busy() {
                    self.state.flash(
                        "Alt-P switches the model once it is done (esc stops it)",
                        2.0,
                    );
                } else {
                    self.state.left = self.state.buffer.text().to_string();
                    return Some(Some(tui::MODEL.to_string()));
                }
            }
            KeyCode::Char('d') if ctrl => {
                if !self.state.buffer.is_empty() {
                    if let Some((start, end)) = self.state.placeholder_span(false) {
                        self.delete_span(start, end);
                    } else {
                        self.state.buffer.delete(1);
                    }
                    self.text_changed();
                } else if self.busy() && tui::now_secs() - self.state.last_ctrl_d > 3.0 {
                    self.state.last_ctrl_d = tui::now_secs();
                    self.state.flash(
                        "The model is working: Esc stops the turn; Ctrl-D again stops it and quits",
                        3.0,
                    );
                } else {
                    return Some(None);
                }
            }
            KeyCode::Char('?') if self.state.buffer.is_empty() && !ctrl && !alt => {
                self.state.help = !self.state.help;
                self.state.help_page = 0;
            }
            KeyCode::Char('v') if ctrl => {
                if let Some(token) = self.paste_image() {
                    self.state.buffer.insert_text(&token);
                    self.text_changed();
                }
            }
            KeyCode::Char('g') if ctrl && !menu => self.edit_in_editor(),
            KeyCode::Char('x') if ctrl => {
                // Ctrl-X Ctrl-E, the other editor key: wait briefly for the second
                if let Some(UiEvent::Input(term::Input::Key(next))) =
                    self.next_event(Duration::from_millis(400))
                {
                    if next.code == KeyCode::Char('e')
                        && next.modifiers.contains(KeyModifiers::CONTROL)
                    {
                        self.edit_in_editor();
                    } else {
                        return self.on_input(term::Input::Key(next));
                    }
                }
            }
            KeyCode::Char('z') if ctrl => {
                #[cfg(unix)]
                {
                    if let Some(term) = &mut self.term {
                        term.suspend();
                    }
                    unsafe {
                        libc::raise(libc::SIGTSTP);
                    }
                    if let Some(term) = &mut self.term {
                        term.resume();
                    }
                    if let Some(terminal) = &mut self.terminal {
                        let _ = terminal.clear();
                    }
                }
            }
            KeyCode::Backspace => {
                if alt {
                    self.state.buffer.delete_word_before();
                } else if let Some((start, end)) = self.state.placeholder_span(true) {
                    self.delete_span(start, end);
                } else {
                    self.state.buffer.delete_before_cursor(1);
                }
                self.text_changed();
            }
            KeyCode::Delete => {
                if let Some((start, end)) = self.state.placeholder_span(false) {
                    self.delete_span(start, end);
                } else {
                    self.state.buffer.delete(1);
                }
                self.text_changed();
            }
            KeyCode::Left => {
                if alt || ctrl {
                    self.state.buffer.word_left();
                } else {
                    self.state.buffer.move_left(1);
                }
            }
            KeyCode::Right => {
                if alt || ctrl {
                    self.state.buffer.word_right();
                } else {
                    self.state.buffer.move_right(1);
                }
            }
            KeyCode::Home => self.state.buffer.move_home(),
            KeyCode::End => self.state.buffer.move_end(),
            KeyCode::Char(ch) if ctrl => {
                self.on_ctrl_char(ch);
            }
            KeyCode::Char(ch) if alt => match ch {
                'b' => self.state.buffer.word_left(),
                'f' => self.state.buffer.word_right(),
                'd' => {
                    self.state.buffer.delete_word_after();
                    self.text_changed();
                }
                _ => {}
            },
            KeyCode::Char(ch) => {
                self.state.buffer.insert_text(&ch.to_string());
                self.text_changed();
            }
            _ => {}
        }
        None
    }

    fn accept_menu_refresh(&mut self) {
        if let Some(insert) = self.state.accept_menu() {
            if insert.ends_with('/') {
                self.refresh_suggest();
            }
        }
    }

    fn delete_span(&mut self, start: usize, end: usize) {
        let text: Vec<char> = self.state.buffer.text().chars().collect();
        let kept: String = text[..start].iter().chain(&text[end..]).collect();
        self.state.buffer.restore_document(&kept, start);
    }

    fn on_ctrl_char(&mut self, ch: char) {
        match ch {
            'a' => self.state.buffer.move_home(),
            'e' => self.state.buffer.move_end(),
            'b' => self.state.buffer.move_left(1),
            'f' => self.state.buffer.move_right(1),
            'h' => {
                self.state.buffer.delete_before_cursor(1);
                self.text_changed();
            }
            'k' => {
                self.state.buffer.kill_line_after();
                self.text_changed();
            }
            'u' => {
                self.state.buffer.kill_line_before();
                self.text_changed();
            }
            'w' => {
                self.state.buffer.unix_word_rubout();
                self.text_changed();
            }
            'y' => {
                let register = self.register.clone();
                if !register.is_empty() {
                    self.state.buffer.yank(&register);
                    self.text_changed();
                }
            }
            't' => {
                // transpose the characters around the cursor, as emacs does
                let text: Vec<char> = self.state.buffer.text().chars().collect();
                let at = self.state.buffer.cursor();
                if text.len() >= 2 && at > 0 {
                    let at = at.min(text.len() - 1);
                    let mut swapped = text.clone();
                    swapped.swap(at - 1, at);
                    let joined: String = swapped.into_iter().collect();
                    self.state.buffer.restore_document(&joined, at + 1);
                    self.text_changed();
                }
            }
            '_' => {
                self.state.buffer.undo();
                self.text_changed();
            }
            _ => {}
        }
    }

    fn history_move(&mut self, step: i64) {
        // auto_up/auto_down: within a multi-line input first, then through history
        let text = self.state.buffer.text().to_string();
        let cursor = self.state.buffer.cursor();
        let before: String = text.chars().take(cursor).collect();
        let line_start = before.rfind('\n').map(|at| at + 1).unwrap_or(0);
        if step < 0 && line_start > 0 {
            let column = before[line_start..].chars().count();
            let prev_end = line_start - 1;
            let prev_start = text[..prev_end].rfind('\n').map(|at| at + 1).unwrap_or(0);
            let prev_len = text[prev_start..prev_end].chars().count();
            self.state
                .buffer
                .set_cursor(text[..prev_start].chars().count() + column.min(prev_len));
            return;
        }
        let after: String = text.chars().skip(cursor).collect();
        if step > 0 {
            if let Some(at) = after.find('\n') {
                let column = before[line_start..].chars().count();
                let next_start = cursor + at + 1;
                let next_line: String = text
                    .chars()
                    .skip(next_start)
                    .take_while(|c| *c != '\n')
                    .collect();
                self.state
                    .buffer
                    .set_cursor(next_start + column.min(next_line.chars().count()));
                return;
            }
        }
        if self.hist.is_empty() {
            return;
        }
        match (step, self.hist_at) {
            (-1, None) => {
                self.hist_saved = text;
                self.hist_at = Some(self.hist.len() - 1);
            }
            (-1, Some(at)) => {
                if at == 0 {
                    return;
                }
                self.hist_at = Some(at - 1);
            }
            (1, Some(at)) => {
                if at + 1 >= self.hist.len() {
                    self.hist_at = None;
                    let saved = std::mem::take(&mut self.hist_saved);
                    let at = saved.chars().count();
                    self.state.buffer.restore_document(&saved, at);
                    self.refresh_suggest();
                    return;
                }
                self.hist_at = Some(at + 1);
            }
            _ => return,
        }
        if let Some(at) = self.hist_at {
            let entry = self.hist[at].clone();
            let end = entry.chars().count();
            self.state.buffer.restore_document(&entry, end);
            self.refresh_suggest();
        }
    }

    fn on_vim_normal(&mut self, key: crossterm::event::KeyEvent) -> Option<Option<String>> {
        use crossterm::event::{KeyCode, KeyModifiers};
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if self.vim_op.is_some()
            && matches!(
                key.code,
                KeyCode::Char('w') | KeyCode::Char('b') | KeyCode::Char('$') | KeyCode::Char('0')
            )
        {
            let op = self.vim_op.take().unwrap();
            let start = self.state.buffer.cursor();
            match key.code {
                KeyCode::Char('w') => self.state.buffer.word_right(),
                KeyCode::Char('b') => self.state.buffer.word_left(),
                KeyCode::Char('$') => self.state.buffer.move_end(),
                _ => self.state.buffer.move_home(),
            }
            let end = self.state.buffer.cursor();
            let (start, end) = (start.min(end), start.max(end));
            let text: Vec<char> = self.state.buffer.text().chars().collect();
            self.register = text[start..end].iter().collect();
            if op != 'y' {
                let kept: String = text[..start].iter().chain(&text[end..]).collect();
                self.state.buffer.restore_document(&kept, start);
                self.text_changed();
            } else {
                self.state.buffer.set_cursor(start);
            }
            if op == 'c' {
                self.vim_normal = false;
                self.state.vim_normal = false;
            }
            return None;
        }
        match key.code {
            KeyCode::Esc => {
                // in normal mode Esc does what Esc does here
                self.vim_normal = false;
                self.state.vim_normal = false;
                return self.on_edit_key(key);
            }
            KeyCode::Enter => return self.submit(),
            KeyCode::Char('i') => {
                self.vim_normal = false;
                self.state.vim_normal = false;
            }
            KeyCode::Char('a') => {
                self.state.buffer.move_right(1);
                self.vim_normal = false;
                self.state.vim_normal = false;
            }
            KeyCode::Char('A') => {
                self.state.buffer.move_end();
                self.vim_normal = false;
                self.state.vim_normal = false;
            }
            KeyCode::Char('I') => {
                self.state.buffer.move_home();
                self.vim_normal = false;
                self.state.vim_normal = false;
            }
            KeyCode::Char('h') | KeyCode::Left => self.state.buffer.move_left(1),
            KeyCode::Char('l') | KeyCode::Right => self.state.buffer.move_right(1),
            KeyCode::Char('j') | KeyCode::Down => self.history_move(1),
            KeyCode::Char('k') | KeyCode::Up => self.history_move(-1),
            KeyCode::Char('w') => self.state.buffer.word_right(),
            KeyCode::Char('b') => self.state.buffer.word_left(),
            KeyCode::Char('0') => self.state.buffer.move_home(),
            KeyCode::Char('$') => self.state.buffer.move_end(),
            KeyCode::Char('x') => {
                if let Some((start, end)) = self.state.placeholder_span(false) {
                    self.delete_span(start, end);
                } else {
                    self.state.buffer.delete(1);
                }
                self.text_changed();
            }
            KeyCode::Char(op @ ('d' | 'c' | 'y')) => {
                if self.vim_op == Some(op) {
                    // dd/cc/yy: the whole line
                    self.vim_op = None;
                    let text = self.state.buffer.text().to_string();
                    let cursor = self.state.buffer.cursor();
                    let before: String = text.chars().take(cursor).collect();
                    let start = before.rfind('\n').map(|at| at + 1).unwrap_or(0);
                    let end = text[cursor..]
                        .find('\n')
                        .map(|at| cursor + at)
                        .unwrap_or(text.len());
                    let line: String = text.chars().skip(start).take(end - start).collect();
                    self.register = line;
                    if op != 'y' {
                        let kept: String = text
                            .chars()
                            .take(start)
                            .chain(text.chars().skip(end))
                            .collect();
                        self.state.buffer.restore_document(&kept, start);
                        self.text_changed();
                    }
                    if op == 'c' {
                        self.vim_normal = false;
                        self.state.vim_normal = false;
                    }
                } else {
                    self.vim_op = Some(op);
                }
            }
            KeyCode::Char('p') => {
                let register = self.register.clone();
                if !register.is_empty() {
                    self.state.buffer.yank(&register);
                    self.text_changed();
                }
            }
            KeyCode::Char('u') => {
                self.state.buffer.undo();
                self.text_changed();
            }
            KeyCode::Char('r') if ctrl => {
                self.state.buffer.redo();
                self.text_changed();
            }
            KeyCode::Char('?') if self.state.buffer.is_empty() => {
                self.state.help = !self.state.help;
                self.state.help_page = 0;
            }
            _ => {
                if let Some(op) = self.vim_op.take() {
                    // d/c/y with a motion: w and b for now, placeholder tokens whole
                    let start = self.state.buffer.cursor();
                    match key.code {
                        KeyCode::Char('w') => self.state.buffer.word_right(),
                        KeyCode::Char('b') => self.state.buffer.word_left(),
                        KeyCode::Char('$') => self.state.buffer.move_end(),
                        KeyCode::Char('0') => self.state.buffer.move_home(),
                        _ => return None,
                    }
                    let end = self.state.buffer.cursor();
                    let (start, end) = (start.min(end), start.max(end));
                    let text: Vec<char> = self.state.buffer.text().chars().collect();
                    self.register = text[start..end].iter().collect();
                    if op != 'y' {
                        let kept: String = text[..start].iter().chain(&text[end..]).collect();
                        self.state.buffer.restore_document(&kept, start);
                        self.text_changed();
                    } else {
                        self.state.buffer.set_cursor(start);
                    }
                    if op == 'c' {
                        self.vim_normal = false;
                        self.state.vim_normal = false;
                    }
                }
            }
        }
        None
    }

    fn edit_in_editor(&mut self) {
        let text = self.expand_pastes(self.state.buffer.text());
        let path = std::env::temp_dir().join(format!("freehand-{}.md", std::process::id()));
        if std::fs::write(&path, &text).is_err() {
            return;
        }
        let argv = tui::editor_command(&path.to_string_lossy(), &text);
        if let Some(term) = &mut self.term {
            term.suspend();
        }
        let outcome = argv
            .split_first()
            .map(|(program, args)| std::process::Command::new(program).args(args).status());
        if let Some(term) = &mut self.term {
            term.resume();
        }
        if let Some(terminal) = &mut self.terminal {
            let _ = terminal.clear();
        }
        match outcome {
            Some(Ok(status)) if status.success() => {
                if let Ok(new) = std::fs::read_to_string(&path) {
                    let new = new.strip_suffix('\n').unwrap_or(&new).to_string();
                    let at = new.chars().count();
                    self.state.buffer.restore_document(&new, at);
                    self.text_changed();
                }
            }
            Some(Err(_)) | None => {
                self.state.flash(
                    &format!(
                        "Could not start the editor {}: set $VISUAL or $EDITOR",
                        argv.first().cloned().unwrap_or_default()
                    ),
                    4.0,
                );
            }
            _ => {}
        }
        let _ = std::fs::remove_file(&path);
    }
}

/// The stdin thread: terminal theme reports are taken out of the byte stream, the rest is
/// keys. A lone Esc is delivered after a short wait (Esc-Enter still adds a line).
/// The one stdin reader for the process: a trust picker and then the session must not
/// race each other for bytes, so the channel is shared and only ever spawned once.
fn spawn_input() -> Arc<Mutex<std::sync::mpsc::Receiver<UiEvent>>> {
    static INPUT: std::sync::OnceLock<Arc<Mutex<std::sync::mpsc::Receiver<UiEvent>>>> =
        std::sync::OnceLock::new();
    if let Some(rx) = INPUT.get() {
        return rx.clone();
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let shared = Arc::new(Mutex::new(rx));
    let _ = INPUT.set(shared.clone());
    std::thread::spawn(move || {
        #[cfg(unix)]
        {
            use std::io::Read;
            let mut parser = crate::terminal_theme::ColorParser::new();
            let mut keys = term::KeyParser::new();
            let mut stdin = std::io::stdin().lock();
            let mut pending: Vec<u8> = Vec::new();
            loop {
                let mut poll = libc::pollfd {
                    fd: 0,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let ready = unsafe { libc::poll(&mut poll, 1, 40) };
                if ready > 0 {
                    let mut buf = [0u8; 8192];
                    match stdin.read(&mut buf) {
                        Ok(0) | Err(_) => {
                            let _ = tx.send(UiEvent::Input(term::Input::Eof));
                            return;
                        }
                        Ok(n) => {
                            pending.extend_from_slice(&buf[..n]);
                            // keep an incomplete UTF-8 tail for the next read
                            let (text, rest) = split_utf8(&pending);
                            pending = rest;
                            let (clean, reports) = parser.feed(&text);
                            for report in reports {
                                if tx.send(UiEvent::Report(report)).is_err() {
                                    return;
                                }
                            }
                            for input in keys.feed(clean.as_bytes()) {
                                if tx.send(UiEvent::Input(input)).is_err() {
                                    return;
                                }
                            }
                        }
                    }
                } else {
                    let (clean, reports) = parser.flush();
                    for report in reports {
                        if tx.send(UiEvent::Report(report)).is_err() {
                            return;
                        }
                    }
                    if !clean.is_empty() {
                        for input in keys.feed(clean.as_bytes()) {
                            if tx.send(UiEvent::Input(input)).is_err() {
                                return;
                            }
                        }
                    }
                    for input in keys.flush_expired(Duration::from_millis(40)) {
                        if tx.send(UiEvent::Input(input)).is_err() {
                            return;
                        }
                    }
                }
            }
        }
        #[cfg(not(unix))]
        {
            loop {
                match crossterm::event::read() {
                    Ok(crossterm::event::Event::Key(key)) => {
                        if tx.send(UiEvent::Input(term::Input::Key(key))).is_err() {
                            return;
                        }
                    }
                    Ok(crossterm::event::Event::Paste(data)) => {
                        if tx.send(UiEvent::Input(term::Input::Paste(data))).is_err() {
                            return;
                        }
                    }
                    Ok(crossterm::event::Event::Mouse(mouse)) => {
                        if tx.send(UiEvent::Input(term::Input::Mouse(mouse))).is_err() {
                            return;
                        }
                    }
                    Ok(_) => {}
                    Err(_) => {
                        let _ = tx.send(UiEvent::Input(term::Input::Eof));
                        return;
                    }
                }
            }
        }
    });
    shared
}

fn split_utf8(bytes: &[u8]) -> (String, Vec<u8>) {
    match std::str::from_utf8(bytes) {
        Ok(text) => (text.to_string(), Vec::new()),
        Err(error) => {
            let valid = error.valid_up_to();
            if error.error_len().is_none() && valid < bytes.len() {
                (
                    String::from_utf8_lossy(&bytes[..valid]).into_owned(),
                    bytes[valid..].to_vec(),
                )
            } else {
                (String::from_utf8_lossy(bytes).into_owned(), Vec::new())
            }
        }
    }
}

impl Interactive {
    fn draw_input(&mut self) {
        let (bottom, cursor) = self.input_bottom();
        self.draw(bottom, cursor);
    }

    /// The input area: activity or stage, rule, the input (or the search field), rule,
    /// then menu, help or footer.
    fn input_bottom(&mut self) -> (Vec<Fragments>, Option<(usize, usize)>) {
        let (width, height, palette) = {
            let console = self.console.lock().unwrap();
            (
                console.ctx.width,
                console.ctx.height,
                console.ctx.palette.clone(),
            )
        };
        self.state.slam = self.ui_shared.slam.lock().unwrap().clone();
        self.state.vim_normal = self.vim && self.vim_normal;
        let mut lines: Vec<Fragments> = Vec::new();
        if self.busy() {
            lines.push(vec![("class:rule".to_string(), " ┆".to_string())]);
        }
        if self.state.slam.is_some() {
            lines.extend(frag_lines(&self.state.stage_fragments(width, &palette)));
        } else if self.busy() {
            lines.extend(frag_lines(&self.activity()));
            lines.push(Vec::new());
        }
        let rule_style = if self.state.shell_mode() {
            "class:rule.shell"
        } else {
            "class:rule"
        };
        lines.push(vec![(rule_style.to_string(), "─".repeat(width))]);
        let input_at = lines.len();
        let (input_lines, cursor) = if self.state.finding.is_some() {
            let mut line: Fragments = vec![
                ("class:accent.bold".to_string(), "⌕ ".to_string()),
                ("class:dim".to_string(), "search: ".to_string()),
            ];
            let text = self.state.find.text().to_string();
            let cursor = 2 + 8 + tui::cwidth(&self.state.find.text_before_cursor());
            line.push((String::new(), text));
            (vec![line], Some((0, cursor)))
        } else {
            self.input_lines(width)
        };
        let cursor = cursor.map(|(row, col)| (input_at + row, col));
        lines.extend(input_lines);
        lines.push(vec![(rule_style.to_string(), "─".repeat(width))]);
        if self.state.menu_visible() {
            lines.extend(frag_lines(&self.state.menu_fragments(width)));
        } else if self.state.help {
            let rows = height
                .saturating_sub(5 + if self.busy() { 2 } else { 0 })
                .max(2);
            lines.extend(frag_lines(&self.state.help_fragments(
                width,
                rows,
                self.busy(),
            )));
        } else {
            // The user's status line, one row above the footer; the menu and help hide both.
            if let Some(line) = self.status_cmd.line().filter(|line| !line.is_empty()) {
                lines.push(tui::status_row_fragments(&line, width));
            }
            let (head, tail) = footer_parts(&self.cfg(), &self.meta());
            let level = self.context_level();
            let footer =
                self.state
                    .footer_fragments(width, &head, level, &tail, &palette, self.busy());
            *self.ui_shared.bar_origin.lock().unwrap() = self.state.bar_origin;
            lines.push(footer);
        }
        (lines, cursor)
    }

    /// The typed text, wrapped, with its prefix and placeholder; and where the cursor is.
    fn input_lines(&self, width: usize) -> (Vec<Fragments>, Option<(usize, usize)>) {
        let text = self.state.buffer.text().to_string();
        let cursor = self.state.buffer.cursor();
        let selection = self.state.buffer.selection();
        let inner = width.saturating_sub(2).max(10);
        let mut lines: Vec<Fragments> = Vec::new();
        let mut cursor_at: Option<(usize, usize)> = None;
        let mut char_at = 0usize;
        for (lineno, logical) in text.split('\n').enumerate() {
            let chars: Vec<char> = logical.chars().collect();
            // wrap this logical line by cells, placeholder tokens whole
            let mut rows: Vec<(usize, usize)> = Vec::new(); // char ranges
            let mut start = 0usize;
            let mut col = 0usize;
            let mut i = 0usize;
            while i < chars.len() {
                let w = tui::cwidth(&chars[i].to_string());
                if col + w > inner && i > start {
                    rows.push((start, i));
                    start = i;
                    col = 0;
                }
                col += w;
                i += 1;
            }
            rows.push((start, chars.len()));
            for (wrap, (from, to)) in rows.iter().enumerate() {
                let mut line = self.state.input_prefix(lineno, wrap);
                let prefix_w: usize = line.iter().map(|(_, t)| tui::cwidth(t)).sum();
                let segment: String = chars[*from..*to].iter().collect();
                line.extend(self.styled_input(&segment, char_at + from, selection));
                if lineno == 0 && wrap == 0 && text.is_empty() {
                    line.extend(self.state.input_placeholder(self.busy()));
                }
                if cursor_at.is_none() && cursor >= char_at + from && cursor <= char_at + to {
                    let before: String = chars[*from..cursor - char_at].iter().collect();
                    cursor_at = Some((lines.len(), prefix_w + tui::cwidth(&before)));
                }
                lines.push(line);
            }
            char_at += chars.len() + 1;
        }
        if lines.len() > 12 {
            // the input window shows at most 12 rows, the cursor's among them
            let cursor_row = cursor_at.map(|(row, _)| row).unwrap_or(0);
            let start = cursor_row.saturating_sub(11).min(lines.len() - 12);
            lines = lines[start..start + 12].to_vec();
            if let Some((row, col)) = cursor_at {
                cursor_at = Some((row - start, col));
            }
        }
        (lines, cursor_at)
    }

    fn styled_input(
        &self,
        segment: &str,
        char_offset: usize,
        selection: Option<(usize, usize)>,
    ) -> Fragments {
        // shell mark, placeholder tokens and the selection, as the original styles them
        let mut out: Fragments = Vec::new();
        let chars: Vec<char> = segment.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let at = char_offset + i;
            let style = if selection.is_some_and(|(a, b)| at >= a.min(b) && at < a.max(b)) {
                "class:selected"
            } else if at == 0 && chars[i] == '!' {
                "class:prompt.shell"
            } else {
                ""
            };
            let mut j = i + 1;
            while j < chars.len() {
                let at_j = char_offset + j;
                let style_j = if selection.is_some_and(|(a, b)| at_j >= a.min(b) && at_j < a.max(b))
                {
                    "class:selected"
                } else {
                    ""
                };
                if style_j != style {
                    break;
                }
                j += 1;
            }
            out.push((style.to_string(), chars[i..j].iter().collect()));
            i = j;
        }
        out
    }

    /// Draw the log above *bottom* (the input area or a question in its place).
    fn draw(&mut self, bottom: Vec<Fragments>, cursor: Option<(usize, usize)>) {
        let Ok((w, h)) = crossterm::terminal::size() else {
            return;
        };
        if (w, h) != self.last_size {
            self.last_size = (w, h);
            let changed = {
                let mut console = self.console.lock().unwrap();
                let changed = console.ctx.width != w as usize;
                console.ctx.width = w as usize;
                console.ctx.height = h as usize;
                changed
            };
            if changed {
                self.console.lock().unwrap().redraw_all();
            }
            if let Some(terminal) = &mut self.terminal {
                let _ = terminal.clear();
            }
        }
        let palette = self.palette();
        let bottom = frag_lines(&bottom.concat_frags());
        let log_height = (h as usize).saturating_sub(bottom.len());
        let mut lines: Vec<ratatui::text::Line<'static>> = Vec::new();
        {
            let mut console = self.console.lock().unwrap();
            console.log.marks = console.user_marks();
            let view = console.log.view(log_height);
            for _ in view.len()..log_height {
                lines.push(ratatui::text::Line::raw(""));
            }
            for frags in &view {
                lines.push(term::frags_line(frags, &palette));
            }
        }
        for frags in &bottom {
            lines.push(term::frags_line(frags, &palette));
        }
        let cursor_pos = cursor.map(|(row, col)| {
            (
                (col as u16).min(w.saturating_sub(1)),
                ((log_height + row) as u16).min(h.saturating_sub(1)),
            )
        });
        if let Some(terminal) = &mut self.terminal {
            let _ = terminal.draw(|frame| {
                let area = frame.area();
                frame.render_widget(ratatui::widgets::Paragraph::new(lines), area);
                if let Some((x, y)) = cursor_pos {
                    frame.set_cursor_position((x, y));
                }
            });
        }
    }

    // ---- questions in place of the input ------------------------------------------------------------------------- //
    #[allow(clippy::too_many_arguments)]
    pub fn select(
        &mut self,
        title: &str,
        rows: Vec<(String, String)>,
        initial: usize,
        subtitle: &str,
        filterable: bool,
        typed: Option<(String, String)>,
        actions: &[(&str, &str)],
        keys: &str,
    ) -> Option<Pick> {
        self.asking = Some(title.to_string());
        let result = self.select_inner(
            title, rows, initial, subtitle, filterable, typed, actions, keys,
        );
        self.asking = None;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn select_inner(
        &mut self,
        title: &str,
        rows: Vec<(String, String)>,
        initial: usize,
        subtitle: &str,
        filterable: bool,
        typed: Option<(String, String)>,
        actions: &[(&str, &str)],
        keys: &str,
    ) -> Option<Pick> {
        use crossterm::event::{KeyCode, KeyModifiers};
        let mut picker = tui::Picker::new(title, rows, subtitle, initial, filterable);
        picker.typed = typed;
        picker.keys = keys.to_string();
        loop {
            let (width, height) = {
                let console = self.console.lock().unwrap();
                (console.ctx.width, console.ctx.height)
            };
            let body = picker.body_fragments(width, Some(height.saturating_sub(2).max(4)));
            let mut bottom: Vec<Fragments> = Vec::new();
            if self.busy() {
                bottom.push(vec![("class:rule".to_string(), " ┆".to_string())]);
                bottom.extend(frag_lines(&self.activity()));
                bottom.push(Vec::new());
            }
            bottom.extend(frag_lines(&body));
            self.draw(bottom, None);
            match self.next_event(Duration::from_millis(50)) {
                Some(UiEvent::Report(report)) => self.on_report(&report),
                Some(UiEvent::Input(term::Input::Key(key))) => {
                    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
                    // extra keys (ctrl+a rename and the like in /resume)
                    if ctrl {
                        if let KeyCode::Char(ch) = key.code {
                            let name = format!("ctrl+{ch}");
                            if let Some((_, action)) =
                                actions.iter().find(|(key_name, _)| *key_name == name)
                            {
                                return Some(Pick::Action(action.to_string(), picker.selected()));
                            }
                        }
                    }
                    match key.code {
                        KeyCode::Enter => {
                            if let Some(typed) = picker.typed_pick() {
                                return Some(Pick::Typed(typed));
                            }
                            return picker.selected().map(Pick::Row);
                        }
                        KeyCode::Esc => return None,
                        KeyCode::Char('c') | KeyCode::Char('d') if ctrl => return None,
                        KeyCode::Up => picker.move_step(-1),
                        KeyCode::Down => picker.move_step(1),
                        KeyCode::Char('p') if ctrl => picker.move_step(-1),
                        KeyCode::Char('n') if ctrl => picker.move_step(1),
                        KeyCode::PageUp => picker.page(-1),
                        KeyCode::PageDown => picker.page(1),
                        KeyCode::Backspace => picker.backspace(),
                        KeyCode::Char(ch) if !ctrl => picker.type_char(ch),
                        _ => {}
                    }
                }
                Some(UiEvent::Input(term::Input::Paste(data))) => {
                    for ch in data.chars() {
                        picker.type_char(ch);
                    }
                }
                Some(UiEvent::Input(term::Input::Mouse(mouse))) => self.on_mouse(mouse),
                Some(UiEvent::Input(term::Input::Eof)) => return None,
                None => {}
            }
            self.tick();
        }
    }

    pub fn ask(&mut self, title: &str, subtitle: &str, default: &str) -> Option<String> {
        self.asking = Some(title.to_string());
        let result = self.ask_inner(title, subtitle, default, false);
        self.asking = None;
        result
    }

    pub fn secret(&mut self, title: &str, subtitle: &str) -> Option<String> {
        self.asking = Some(title.to_string());
        let result = self.ask_inner(title, subtitle, "", true);
        self.asking = None;
        result
    }

    fn ask_inner(
        &mut self,
        title: &str,
        subtitle: &str,
        default: &str,
        secret: bool,
    ) -> Option<String> {
        use crossterm::event::{KeyCode, KeyModifiers};
        let mut buffer = tui::InputBuffer::with_text(default, default.chars().count());
        loop {
            let width = self.console.lock().unwrap().ctx.width;
            let mut bottom: Vec<Fragments> = Vec::new();
            if self.busy() {
                bottom.push(vec![("class:rule".to_string(), " ┆".to_string())]);
                bottom.extend(frag_lines(&self.activity()));
                bottom.push(Vec::new());
            }
            bottom.extend(ask_fragments(
                title,
                subtitle,
                buffer.text(),
                buffer.cursor(),
                secret,
                width,
            ));
            let field_row = bottom.len() - 2;
            let shown = if secret {
                buffer.cursor()
            } else {
                tui::cwidth(&buffer.text_before_cursor())
            };
            self.draw(bottom, Some((field_row, 3 + shown)));
            match self.next_event(Duration::from_millis(50)) {
                Some(UiEvent::Report(report)) => self.on_report(&report),
                Some(UiEvent::Input(term::Input::Key(key))) => {
                    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
                    match key.code {
                        KeyCode::Enter => {
                            let text = buffer.text().to_string();
                            return Some(if secret { text.replace(' ', "") } else { text });
                        }
                        KeyCode::Esc => return None,
                        KeyCode::Char('c') | KeyCode::Char('d') if ctrl => return None,
                        KeyCode::Backspace => {
                            buffer.delete_before_cursor(1);
                        }
                        KeyCode::Delete => {
                            buffer.delete(1);
                        }
                        KeyCode::Left => buffer.move_left(1),
                        KeyCode::Right => buffer.move_right(1),
                        KeyCode::Home => buffer.move_home(),
                        KeyCode::End => buffer.move_end(),
                        KeyCode::Char('a') if ctrl => buffer.move_home(),
                        KeyCode::Char('e') if ctrl => buffer.move_end(),
                        KeyCode::Char('u') if ctrl => {
                            buffer.kill_line_before();
                        }
                        KeyCode::Char('w') if ctrl => {
                            buffer.unix_word_rubout();
                        }
                        KeyCode::Char(ch) if !ctrl && !(secret && ch == ' ') => {
                            buffer.insert_text(&ch.to_string());
                        }
                        _ => {}
                    }
                }
                Some(UiEvent::Input(term::Input::Paste(data))) => {
                    let data = if secret {
                        data.chars().filter(|c| !c.is_whitespace()).collect()
                    } else {
                        data.split_whitespace().collect::<Vec<_>>().join(" ")
                    };
                    buffer.insert_text(&data);
                }
                Some(UiEvent::Input(term::Input::Mouse(mouse))) => self.on_mouse(mouse),
                Some(UiEvent::Input(term::Input::Eof)) => return None,
                None => {}
            }
            self.tick();
        }
    }

    /// Run *work* while the screen says what is being waited for; Esc stops waiting (the
    /// work goes on in its thread, its result ignored). (done, result)
    pub fn wait<T, E>(
        &mut self,
        label: &str,
        work: impl FnOnce() -> Result<T, E> + Send + 'static,
        tail: Option<Arc<dyn Fn() -> String + Send + Sync>>,
    ) -> Result<(bool, Option<T>), E>
    where
        T: Send + 'static,
        E: Send + 'static,
    {
        use crossterm::event::{KeyCode, KeyModifiers};
        self.asking = Some(label.to_string());
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(work());
        });
        let started = Instant::now();
        let mut expanded = false;
        let result = loop {
            match rx.try_recv() {
                Ok(result) => break result.map(|value| (true, Some(value))),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    break Ok((true, None));
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
            let width = self.console.lock().unwrap().ctx.width;
            let mut bottom: Vec<Fragments> = Vec::new();
            if self.busy() {
                bottom.push(vec![("class:rule".to_string(), " ┆".to_string())]);
                bottom.extend(frag_lines(&self.activity()));
                bottom.push(Vec::new());
            }
            bottom.extend(wait_fragments(
                label,
                started.elapsed().as_secs_f64(),
                tail.as_ref().map(|tail| tail()),
                expanded,
                width,
            ));
            self.draw(bottom, None);
            match self.next_event(Duration::from_millis(50)) {
                Some(UiEvent::Report(report)) => self.on_report(&report),
                Some(UiEvent::Input(term::Input::Key(key))) => {
                    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
                    match key.code {
                        KeyCode::Esc => break Ok((false, None)),
                        KeyCode::Char('c') if ctrl => break Ok((false, None)),
                        KeyCode::Char('o') if ctrl => expanded = !expanded,
                        _ => {}
                    }
                }
                Some(UiEvent::Input(term::Input::Mouse(mouse))) => self.on_mouse(mouse),
                Some(UiEvent::Input(term::Input::Eof)) => break Ok((false, None)),
                _ => {}
            }
            self.tick();
        };
        self.asking = None;
        result
    }
}

trait ConcatFrags {
    fn concat_frags(&self) -> Fragments;
}

impl ConcatFrags for Vec<Fragments> {
    fn concat_frags(&self) -> Fragments {
        let mut out: Fragments = Vec::new();
        for (i, line) in self.iter().enumerate() {
            if i > 0 {
                out.push((String::new(), "\n".to_string()));
            }
            out.extend(line.iter().cloned());
        }
        out
    }
}

/// A question with a field: title, subtitle, the field, and the keys.
pub fn ask_fragments(
    title: &str,
    subtitle: &str,
    text: &str,
    _cursor: usize,
    secret: bool,
    width: usize,
) -> Vec<Fragments> {
    let mut lines: Vec<Fragments> = Vec::new();
    for line in tui::wrap(title, width.saturating_sub(2).max(10)) {
        lines.push(vec![("class:title".to_string(), format!(" {line}"))]);
    }
    if !subtitle.is_empty() {
        for line in tui::wrap(subtitle, width.saturating_sub(2).max(10)) {
            lines.push(vec![("class:dim".to_string(), format!(" {line}"))]);
        }
    }
    let shown = if secret {
        "•".repeat(text.chars().count())
    } else {
        text.to_string()
    };
    let mut field: Fragments = vec![("class:accent.bold".to_string(), " › ".to_string())];
    field.push((String::new(), shown));
    if secret && !text.is_empty() {
        field.push((
            "class:dim".to_string(),
            format!("  ({} characters)", text.chars().count()),
        ));
    }
    lines.push(field);
    lines.push(vec![(
        "class:dim".to_string(),
        if secret {
            " enter save · esc cancel".to_string()
        } else {
            " enter done · esc cancel".to_string()
        },
    )]);
    lines
}

/// What is being waited for: a pen going round, the label, how long, and the tail of a
/// command's output under it.
pub fn wait_fragments(
    label: &str,
    elapsed: f64,
    tail: Option<String>,
    expanded: bool,
    width: usize,
) -> Vec<Fragments> {
    let spin: Vec<char> = tui::SPIN.chars().collect();
    let at = (elapsed * 8.0) as usize % spin.len();
    let mut lines: Vec<Fragments> = vec![vec![
        ("class:accent".to_string(), format!(" {} ", spin[at])),
        (String::new(), label.to_string()),
        (
            "class:dim".to_string(),
            format!(" · {} · esc to stop waiting", tui::duration(elapsed)),
        ),
    ]];
    if let Some(tail) = tail {
        let all: Vec<&str> = tail.trim_end_matches('\n').lines().collect();
        let shown: &[&str] = if expanded {
            &all[all.len().saturating_sub(40)..]
        } else {
            &all[all.len().saturating_sub(tui::TAIL_LINES)..]
        };
        for line in shown {
            lines.push(vec![
                ("class:rule".to_string(), format!("{PIPE}    ")),
                (
                    "class:dim".to_string(),
                    tui::fit(&plain_line(line), width.saturating_sub(8).max(12)),
                ),
            ]);
        }
    }
    lines
}

/// The first time in a folder: whether the person trusts what is in it. None when they
/// backed out. (cli.py's ask_trust, on the same picker.)
pub fn ask_trust(cwd: &Path) -> Option<bool> {
    let rows = vec![
        (
            "Yes, I trust this folder".to_string(),
            "its AGENTS.md and project skills are loaded".to_string(),
        ),
        (
            "No".to_string(),
            "its AGENTS.md and project skills are left out".to_string(),
        ),
    ];
    let subtitle = format!(
        "{}\n Either way, commands run with your permissions: Freehand has no sandbox. Use a container for code you do not trust.",
        session::project_key(cwd)
    );
    let pick = standalone_select(
        "Do you trust the files in this folder?",
        rows,
        0,
        &subtitle,
        false,
    )?;
    let trusted = pick == 0;
    let _ = session::set_trust(cwd, trusted);
    Some(trusted)
}

/// Pick a session to resume, or None for a new one. (cli.py's pick_session.)
pub fn pick_session(cwd: &Path, wanted: Option<&str>, latest: bool) -> Option<PathBuf> {
    if let Some(wanted) = wanted.filter(|w| !w.is_empty()) {
        let root = session::sessions_dir();
        let mut matches: Vec<PathBuf> = std::fs::read_dir(&root)
            .map(|entries| {
                entries
                    .filter_map(|entry| entry.ok())
                    .map(|entry| entry.path())
                    .filter(|path| {
                        path.is_dir()
                            && path
                                .file_name()
                                .is_some_and(|name| name.to_string_lossy().starts_with(wanted))
                    })
                    .collect()
            })
            .unwrap_or_default();
        matches.sort();
        if matches.len() != 1 {
            if matches.is_empty() {
                eprintln!("No single session matches {}.", py_repr(wanted));
            } else {
                eprintln!("{} is ambiguous.", py_repr(wanted));
            }
            return None;
        }
        return matches.into_iter().next();
    }
    let found = session::for_cwd(cwd, true);
    if found.is_empty() {
        eprintln!("No earlier session in this directory; starting a new one.");
        return None;
    }
    if latest {
        return found.first().map(|s| PathBuf::from(py_str(s.get("path"))));
    }
    let pick = standalone_select(
        "Resume a session",
        session_rows(&found, false),
        0,
        "Esc starts a new session",
        true,
    )?;
    found
        .get(pick)
        .map(|s| PathBuf::from(py_str(s.get("path"))))
}

/// A picker before the session screen exists (trust, resume): the same body, drawn on the
/// alternate screen and taken away again.
fn standalone_select(
    title: &str,
    rows: Vec<(String, String)>,
    initial: usize,
    subtitle: &str,
    filterable: bool,
) -> Option<usize> {
    use crossterm::event::{KeyCode, KeyModifiers};
    let settings = session::load_settings();
    let theme = style::detect(Some(&py_str(settings.get("theme"))));
    let palette = style::palette(&theme);
    let mouse = settings.get("mouse") != Some(&Value::Bool(false));
    let _guard = term::TermGuard::enter(mouse).ok()?;
    let mut terminal =
        ratatui::Terminal::new(ratatui::backend::CrosstermBackend::new(std::io::stdout())).ok()?;
    let _ = terminal.clear();
    let rx = spawn_input();
    let mut picker = tui::Picker::new(title, rows, subtitle, initial, filterable);
    loop {
        let (w, h) = crossterm::terminal::size().unwrap_or((100, 30));
        let body = picker.body_fragments(w as usize, Some((h as usize).saturating_sub(1).max(4)));
        let lines: Vec<ratatui::text::Line<'static>> = frag_lines(&body)
            .iter()
            .map(|frags| term::frags_line(frags, &palette))
            .collect();
        let _ = terminal.draw(|frame| {
            frame.render_widget(ratatui::widgets::Paragraph::new(lines), frame.area());
        });
        match rx.lock().unwrap().recv_timeout(Duration::from_millis(100)) {
            Ok(UiEvent::Input(term::Input::Key(key))) => {
                let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
                match key.code {
                    KeyCode::Enter => return picker.selected(),
                    KeyCode::Esc => return None,
                    KeyCode::Char('c') | KeyCode::Char('d') if ctrl => return None,
                    KeyCode::Up => picker.move_step(-1),
                    KeyCode::Down => picker.move_step(1),
                    KeyCode::Char('p') if ctrl => picker.move_step(-1),
                    KeyCode::Char('n') if ctrl => picker.move_step(1),
                    KeyCode::PageUp => picker.page(-1),
                    KeyCode::PageDown => picker.page(1),
                    KeyCode::Backspace => picker.backspace(),
                    KeyCode::Char(ch) if !ctrl => picker.type_char(ch),
                    _ => {}
                }
            }
            Ok(UiEvent::Input(term::Input::Paste(data))) => {
                for ch in data.chars() {
                    picker.type_char(ch);
                }
            }
            Ok(UiEvent::Input(term::Input::Eof)) => return None,
            _ => {}
        }
    }
}

#[cfg(test)]
mod render_tests {
    use super::*;

    fn renderer(live: bool) -> (Renderer, Arc<Mutex<Vec<String>>>) {
        let ctx = RenderCtx::new(
            style::palette("dark"),
            "dark",
            live,
            live,
            Path::new("/tmp"),
        );
        let (console, lines) = LogConsole::collect(ctx);
        (
            Renderer::new(Arc::new(Mutex::new(console)), live, "full"),
            lines,
        )
    }

    fn text(lines: &Arc<Mutex<Vec<String>>>) -> String {
        lines
            .lock()
            .unwrap()
            .join("\n")
            .chars()
            .filter(|c| ![tui::TEXT_START, tui::WRAP_SPACE, tui::WRAP_JOIN].contains(c))
            .collect()
    }

    fn stream(r: &mut Renderer, event: &str, delta: &str) {
        r.observe("stream", &json!({"event": event, "data": {"delta": delta}}));
    }

    #[test]
    fn a_reply_streams_as_markdown_on_the_thread() {
        let (mut r, lines) = renderer(true);
        r.user("fix it", &[]);
        r.observe("model_call", &json!({}));
        stream(
            &mut r,
            "response.reasoning_summary_text.delta",
            "**Checking the tests**\n\nlooking",
        );
        stream(&mut r, "response.reasoning_summary_part.done", "");
        stream(
            &mut r,
            "response.output_text.delta",
            "# Plan\n\n- one\n- two\n\nUse `pytest -q` and **bold**.\n",
        );
        stream(&mut r, "response.completed", "");
        r.settle(true);
        r.close_line();
        let out = text(&lines);
        assert!(out.contains(" › fix it"), "{out}");
        assert!(out.contains("◇ Checked the tests"), "{out}");
        assert!(out.contains("Plan") && !out.contains("# Plan"), "{out}");
        assert!(out.contains("- one"), "{out}");
        assert!(out.contains("pytest -q") && !out.contains('`'), "{out}");
        assert!(out.contains("bold") && !out.contains("**"), "{out}");
    }

    #[test]
    fn bash_calls_fold_live_and_show_their_tail_headless() {
        let output: String = (0..20).map(|i| format!("line {i}\n")).collect();
        let (mut r, lines) = renderer(false);
        r.observe(
            "tool_start",
            &json!({"name": "bash", "args": {"command": "pytest -q", "timeout_s": 600}}),
        );
        r.observe(
            "tool_end",
            &json!({"name": "bash", "args": {"command": "pytest -q"}, "result": format!("{output}exit 1 · 2.0s")}),
        );
        let out = text(&lines);
        assert!(out.contains("$ pytest -q"), "{out}");
        assert!(out.contains("timeout 10m 00s"), "{out}");
        assert!(out.contains("line 0"), "{out}");
        assert!(out.contains("line 19"), "{out}");
        assert!(out.contains("exit 1 · 2.0s"), "{out}");

        let (mut r, lines) = renderer(true);
        for (name, args) in [
            ("bash", json!({"command": "cat a.py"})),
            ("bash", json!({"command": "ls src"})),
            ("bash", json!({"command": "pytest -q"})),
        ] {
            r.observe("tool_start", &json!({"name": name, "args": args}));
            r.observe(
                "tool_end",
                &json!({"name": name, "args": args, "result": "boom\nexit 1 · 1.0s"}),
            );
        }
        r.settle(true);
        let out = text(&lines);
        assert!(
            out.contains("Read 1 file, listed 1 directory, ran 1 shell command"),
            "{out}"
        );
    }

    #[test]
    fn context_edits_and_retries_say_what_happened() {
        let (mut r, lines) = renderer(true);
        r.observe(
            "transcript_edit",
            &json!({"before": 40, "after": 12, "by_model": true}),
        );
        let (mut headless, headless_lines) = renderer(false);
        headless.observe(
            "retry",
            &json!({"reason": "HTTP 503", "status": 503, "wait_s": 2, "attempt": 1}),
        );
        assert!(
            text(&headless_lines).contains("503"),
            "{}",
            text(&headless_lines)
        );
        let out = text(&lines);
        assert!(
            out.contains("◆ The model edited its own context · 40 → 12 items"),
            "{out}"
        );
    }

    #[test]
    fn markdown_tables_and_code_fences_render_plain() {
        let lines = render_md(
            "| a | b |\n|---|---|\n| 1 | 2 |\n\n```rust\nfn main() {}\n```\n",
            100,
            &style::palette("dark"),
        );
        let out: Vec<String> = lines.iter().map(|l| l.plain_text()).collect();
        let joined = out.join("\n");
        assert!(joined.contains("│ a │ b │"), "{joined}");
        assert!(joined.contains("fn main() {}"), "{joined}");
        assert!(!joined.contains("```"), "{joined}");
    }

    #[test]
    fn command_kinds_and_past_tense_match_the_original() {
        assert_eq!(command_kind("grep -rn foo src"), "search");
        assert_eq!(command_kind("cat a.py"), "read");
        assert_eq!(command_kind("ls -la"), "list");
        assert_eq!(command_kind("echo x > a.py"), "run");
        assert_eq!(command_kind("cd src && grep foo bar"), "search");
        assert_eq!(past_tense("Checking the tests"), "Checked the tests");
        assert_eq!(past_tense("Reading files"), "Read files");
    }

    #[test]
    fn a_long_user_message_is_cut_in_the_middle() {
        let (mut r, lines) = renderer(true);
        let msg: Vec<String> = (0..20).map(|i| format!("line {i}")).collect();
        r.user(&msg.join("\n"), &[]);
        let out = text(&lines);
        assert!(out.contains("… 11 more lines"), "{out}");
        assert!(out.contains("line 19"), "{out}");
    }

    #[test]
    fn json_events_keep_their_schema() {
        let mut events = JsonEvents::new();
        events.observe(
            "stream",
            &json!({"event": "response.output_text.delta", "data": {"delta": "hi"}}),
        );
        assert_eq!(events.said, "hi");
    }
}
