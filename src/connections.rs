//! Named, human-managed model connections. Flat settings remain the active connection for CLI
//! compatibility. Parity port of `connections.py`.
//!
//! Python dicts stay `serde_json::Map` (insertion-ordered); error wording and statuses are the
//! original `require()` / `WorkbenchError` ones. The pieces this module takes from
//! workbench.py (`endpoint`, `validate_advanced`, `WorkbenchError`/`require`) live in the
//! workbench module. Likewise `list_models` reproduces `ui.list_models`' fetch
//! (`ui._fetch_models`) without ui's in-memory cache (that is in the ui module).

use std::path::Path;

use serde_json::{json, Map, Value};

use crate::agent::plan_signs;
pub use crate::workbench::WorkbenchError;
use crate::workbench::{endpoint, require, require_status, validate_advanced};
use crate::{auth, copilot, providers, session};

pub type Result<T> = std::result::Result<T, WorkbenchError>;

// ---- Python-value helpers (each module carries its own, as in session.rs) ----------------------- //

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

/// `str(value or "")`.
fn py_str(v: Option<&Value>) -> String {
    if !truthy(v) {
        return String::new();
    }
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(_)) => "True".to_string(),
        Some(Value::Number(n)) => py_number(n),
        Some(other) => py_repr(other),
        None => String::new(),
    }
}

/// `str(value)` where None stays "None" (f-string interpolation).
fn py_str_always(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(Value::Number(n)) => py_number(n),
        Some(other) => py_repr(other),
    }
}

fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Number(n) => py_number(n),
        Value::String(s) => format!("'{s}'"),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(py_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, item)| format!("'{k}': {}", py_repr(item)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn py_number(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    py_float_repr(n.as_f64().unwrap_or(0.0))
}

/// Python `repr(float)`, near enough for the lengths and messages that interpolate one.
fn py_float_repr(f: f64) -> String {
    if f == f.trunc() && f.abs() < 1e16 {
        return format!("{f:.1}"); // Python writes 2.0, not 2
    }
    if f != 0.0 && !(1e-4..1e16).contains(&f.abs()) {
        // Python switches to exponent form outside [1e-4, 1e16): 1e+20, 1.5e-05.
        let text = format!("{f:e}");
        if let Some((mantissa, exponent)) = text.split_once('e') {
            let exponent: i64 = exponent.parse().unwrap_or(0);
            return format!("{mantissa}e{exponent:+03}");
        }
    }
    format!("{f}")
}

/// `len(json.dumps(value))`: default separators and ensure_ascii, as Python spells them.
fn py_json_len(value: &Value) -> usize {
    py_json_dumps(value).chars().count()
}

fn py_json_dumps(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => py_number(n),
        Value::String(s) => py_json_string(s),
        Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(py_json_dumps)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, item)| format!("{}: {}", py_json_string(k), py_json_dumps(item)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn py_json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) == 0x7f => {
                out.push_str(&format!("\\u{:04x}", c as u32))
            }
            c if (c as u32) < 0x80 => out.push(c),
            c if (c as u32) <= 0xffff => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => {
                // ensure_ascii writes astral characters as a surrogate pair.
                let v = c as u32 - 0x10000;
                out.push_str(&format!(
                    "\\u{:04x}\\u{:04x}",
                    0xd800 + (v >> 10),
                    0xdc00 + (v & 0x3ff)
                ));
            }
        }
    }
    out.push('"');
    out
}

/// `uuid.uuid4().hex[:12]`, with session.rs's xorshift standing in for uuid4.
fn uuid_hex12() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let mut seed = now.to_bits() ^ (std::process::id() as u64) << 32;
    let mut out = String::with_capacity(12);
    for _ in 0..2 {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        out.push_str(&format!(
            "{:08x}",
            (seed.wrapping_mul(0x2545F4914F6CDD1D) >> 32) as u32
        ));
    }
    out.truncate(12);
    out
}

/// `re.fullmatch(r"[A-Za-z0-9_-]{1,80}", cid)`.
fn valid_cid(cid: &str) -> bool {
    (1..=80).contains(&cid.chars().count())
        && cid
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// `re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)`.
fn valid_env_name(value: &str) -> bool {
    let mut bytes = value.bytes();
    match bytes.next() {
        Some(b) if b.is_ascii_alphabetic() || b == b'_' => {}
        _ => return false,
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Python `type(value) is int` (bool is not int here): a JSON integer, not 1.0.
fn py_is_int(value: &Value) -> bool {
    value.as_i64().is_some() || value.as_u64().is_some()
}

fn default_model(provider: &str) -> Option<&'static str> {
    session::DEFAULT_MODELS
        .iter()
        .find(|(name, _)| *name == provider)
        .and_then(|(_, model)| *model)
}

// ---- connections.py ----------------------------------------------------------------------------- //

pub fn config_of(settings: &Map<String, Value>) -> Map<String, Value> {
    session::CONNECTION_SETTINGS
        .iter()
        .filter_map(|k| settings.get(*k).map(|v| (k.to_string(), v.clone())))
        .collect()
}

pub fn label(config: &Map<String, Value>) -> Result<String> {
    if config.get("provider").and_then(Value::as_str) == Some(providers::COPILOT) {
        return Ok("GitHub Copilot".to_string());
    }
    if truthy(config.get("gateway")) {
        return Ok("Gateway".to_string());
    }
    let (name, base, env, _, _) = identity(config)?;
    if let Some(found) = session::service_of(&name, &base) {
        let spec = session::services()
            .get(&found)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        if identity(&spec)?.2 == env {
            return Ok(py_str(spec.get("label")));
        }
    }
    Ok("Current connection".to_string())
}

/// What makes two configs the same connection: (provider, api_base, key variable, auth, gateway).
pub type Identity = (String, String, String, String, Value);

pub fn identity(config: &Map<String, Value>) -> Result<Identity> {
    let name = {
        let name = py_str(config.get("provider"));
        if name.is_empty() {
            providers::RESPONSES.to_string()
        } else {
            name
        }
    };
    let prov = providers::get_provider(Some(&name)).map_err(WorkbenchError::new)?;
    let base = match config.get("api_base").filter(|v| truthy(Some(v))) {
        Some(v) => py_str(Some(v)),
        None => prov.api_base().to_string(),
    }
    .trim_end_matches('/')
    .to_string();
    let mut mode = {
        let mode = py_str(config.get("auth"));
        if mode.is_empty() {
            "auto".to_string()
        } else {
            mode
        }
    };
    if mode == "auto"
        && (name != providers::RESPONSES || base != prov.api_base().trim_end_matches('/'))
    {
        mode = "api_key".to_string();
    }
    Ok((
        name,
        base,
        providers::key_env(config, prov).unwrap_or_default(),
        mode,
        config.get("gateway").cloned().unwrap_or(Value::Null),
    ))
}

/// Migration happens only on an explicit write; merely opening Settings changes no files.
pub fn materialize(settings: &Map<String, Value>) -> Result<Map<String, Value>> {
    let mut data = settings.clone();
    data.entry("connections".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let profiles = match data.get("connections") {
        Some(Value::Object(profiles)) => profiles.clone(),
        _ => return Err(WorkbenchError::new("Invalid connection profiles.")),
    };
    require(profiles.len() <= 100, "Invalid connection profiles.")?;
    require(
        profiles.values().all(|profile| {
            profile.as_object().is_some_and(|p| {
                p.get("name").is_some_and(Value::is_string)
                    && p.get("config").is_some_and(Value::is_object)
            })
        }),
        "Each saved connection needs an ID, a name and a configuration object.",
    )?;
    let cid = data.get("active_connection").cloned();
    let known = match &cid {
        Some(Value::String(cid)) => profiles.contains_key(cid),
        _ => false,
    };
    if !truthy(cid.as_ref()) || !known {
        require(
            profiles.len() < 100,
            "Choose an active connection in config.json before adding another.",
        )?;
        let cid = if !profiles.contains_key("current") {
            "current".to_string()
        } else {
            uuid_hex12()
        };
        let config = config_of(&data);
        let mut profile = Map::new();
        profile.insert("name".into(), json!(label(&config)?));
        profile.insert("config".into(), Value::Object(config));
        if let Some(Value::Object(profiles)) = data.get_mut("connections") {
            profiles.insert(cid.clone(), Value::Object(profile));
        }
        data.insert("active_connection".into(), json!(cid));
    }
    session::sync_connection(&mut data);
    Ok(data)
}

pub fn activate(data: &mut Map<String, Value>, cid: &str) -> Result<()> {
    let profile_config = data
        .get("connections")
        .and_then(Value::as_object)
        .and_then(|profiles| profiles.get(cid))
        .and_then(Value::as_object)
        .and_then(|profile| profile.get("config"))
        .and_then(Value::as_object)
        .cloned();
    let Some(profile_config) = profile_config else {
        return Err(WorkbenchError::with_status("Connection not found.", 404));
    };
    // Only the outgoing active connection's profile is brought in step with the flat settings; the
    // incoming one already was (materialize), and copying the flat settings over it would drop a
    // model mutate just wrote.
    if data.get("active_connection").and_then(Value::as_str) != Some(cid) {
        session::sync_connection(data);
    }
    for key in session::CONNECTION_SETTINGS {
        data.shift_remove(key);
    }
    for (k, v) in profile_config {
        data.insert(k, v);
    }
    data.entry("provider".to_string())
        .or_insert(json!(providers::RESPONSES));
    data.insert("active_connection".into(), json!(cid));
    Ok(())
}

pub fn switch_provider(
    settings: Map<String, Value>,
    name: &str,
    extra: &Map<String, Value>,
) -> Result<(Map<String, Value>, Vec<String>)> {
    let mut data = materialize(&settings)?;
    let mut config = Map::new();
    config.insert("provider".into(), json!(name));
    for (k, v) in extra {
        if !v.is_null() {
            config.insert(k.clone(), v.clone());
        }
    }
    let changed = identity(&config)? != identity(&config_of(&data))?;
    let dropped: Vec<String> = if changed {
        session::PROVIDER_SETTINGS
            .iter()
            .filter(|k| data.contains_key(**k) && !extra.contains_key(**k))
            .map(|k| k.to_string())
            .collect()
    } else {
        Vec::new()
    };
    let wanted = identity(&config)?;
    let mut found = None;
    if let Some(profiles) = data.get("connections").and_then(Value::as_object) {
        for (cid, profile) in profiles {
            let profile_config = profile
                .as_object()
                .and_then(|p| p.get("config"))
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            if identity(&profile_config)? == wanted {
                found = Some(cid.clone());
                break;
            }
        }
    }
    match found {
        Some(cid) => activate(&mut data, &cid)?,
        None => {
            let cid = uuid_hex12();
            let mut profile = Map::new();
            profile.insert("name".into(), json!(label(&config)?));
            profile.insert("config".into(), Value::Object(config));
            if let Some(Value::Object(profiles)) = data.get_mut("connections") {
                profiles.insert(cid.clone(), Value::Object(profile));
            }
            activate(&mut data, &cid)?;
        }
    }
    Ok((data, dropped))
}

pub fn credential(config: &Map<String, Value>) -> Result<Map<String, Value>> {
    let prov = providers::get_provider(Some(
        &py_str(config.get("provider")).if_empty(providers::RESPONSES),
    ))
    .map_err(WorkbenchError::new)?;
    let mut out = Map::new();
    if prov.name() == providers::COPILOT {
        let ready = copilot::ready();
        out.insert("source".into(), json!(if ready { "sign-in" } else { "" }));
        out.insert("variable".into(), json!("COPILOT_GITHUB_TOKEN"));
        out.insert("ready".into(), json!(ready));
        out.insert("saved".into(), json!(false));
        return Ok(out);
    }
    let mode = py_str(config.get("auth")).if_empty("auto");
    if mode == "google" {
        // Vertex AI: the Google Cloud sign-in, never a saved key
        let ready = auth::google_problem().is_none();
        out.insert("source".into(), json!(if ready { "sign-in" } else { "" }));
        out.insert("variable".into(), json!(""));
        out.insert("ready".into(), json!(ready));
        out.insert("saved".into(), json!(false));
        return Ok(out);
    }
    let gateway_env = config
        .get("gateway")
        .and_then(Value::as_object)
        .and_then(|gw| gw.get("api_key_env"))
        .filter(|v| truthy(Some(v)))
        .map(|v| py_str(Some(v)));
    let env = gateway_env
        .or_else(|| providers::key_env(config, prov))
        .unwrap_or_default();
    let saved = truthy(auth::Store::new(None).api_keys().get(&env));
    let source = if mode == "none" {
        "none"
    } else if plan_signs(config) {
        if auth::Store::new(None).has_login() {
            "sign-in"
        } else {
            ""
        }
    } else if std::env::var(&env).is_ok_and(|value| !value.is_empty()) {
        "environment"
    } else if saved {
        "saved"
    } else {
        ""
    };
    out.insert("source".into(), json!(source));
    out.insert("variable".into(), json!(env));
    out.insert("ready".into(), json!(!source.is_empty()));
    out.insert("saved".into(), json!(saved));
    Ok(out)
}

trait IfEmpty {
    fn if_empty(self, fallback: &str) -> String;
}

impl IfEmpty for String {
    fn if_empty(self, fallback: &str) -> String {
        if self.is_empty() {
            fallback.to_string()
        } else {
            self
        }
    }
}

/// A built-in service as the page offers it. An address that leaves places open ("{region}") comes
/// with them, their patterns and the template, filled in with what is known so far; the page asks
/// for the rest and fills the template itself (validate() refuses an address left open).
pub fn service_preset(name: &str, spec: &Map<String, Value>) -> Map<String, Value> {
    let mut config: Map<String, Value> = spec
        .iter()
        .filter(|(k, _)| !matches!(k.as_str(), "label" | "region" | "deployment"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    // An Azure resource: only the person knows its name, so service_settings refuses and the
    // template's places are offered as they are.
    if let Ok(settings) = session::service_settings(name, None, None) {
        for (k, v) in settings {
            config.insert(k, v);
        }
    }
    let mut places = Map::new();
    for (place, value) in session::service_places(name) {
        let (_, pattern, what) = session::PLACES
            .iter()
            .find(|(place_name, _, _)| *place_name == place)
            .copied()
            .unwrap_or(("", "", ""));
        let mut entry = Map::new();
        entry.insert("value".into(), value);
        entry.insert("pattern".into(), json!(pattern));
        entry.insert("what".into(), json!(what));
        places.insert(place, Value::Object(entry));
    }
    config.insert(
        "auth".into(),
        spec.get("auth").cloned().unwrap_or(json!("api_key")),
    );
    let mut out = Map::new();
    out.insert("id".into(), json!(name));
    out.insert(
        "name".into(),
        spec.get("label").cloned().unwrap_or(Value::Null),
    );
    out.insert("config".into(), Value::Object(config));
    if !places.is_empty() {
        out.insert("places".into(), Value::Object(places));
        out.insert(
            "address".into(),
            spec.get("api_base").cloned().unwrap_or(Value::Null),
        );
    }
    if truthy(spec.get("deployment")) {
        out.insert("deployment".into(), json!(true));
    }
    if spec.get("auth").and_then(Value::as_str) == Some("google") {
        out.insert(
            "signin".into(),
            json!(auth::google_problem().unwrap_or_default()),
        );
    }
    out
}

pub fn overview() -> Result<Map<String, Value>> {
    let settings = session::read_settings().map_err(|e| WorkbenchError::new(e.0))?;
    let data = materialize(&settings)?;
    let mut presets: Vec<Value> = session::services()
        .iter()
        .filter_map(|(name, spec)| {
            spec.as_object()
                .map(|spec| Value::Object(service_preset(name, spec)))
        })
        .collect();
    let mut items = Vec::new();
    if let Some(profiles) = data.get("connections").and_then(Value::as_object) {
        for (cid, profile) in profiles {
            let profile = profile.as_object().cloned().unwrap_or_default();
            let config = profile
                .get("config")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let provider = py_str(config.get("provider")).if_empty(providers::RESPONSES);
            let mut item = Map::new();
            item.insert("id".into(), json!(cid));
            item.insert(
                "name".into(),
                profile.get("name").cloned().unwrap_or(Value::Null),
            );
            item.insert("config".into(), Value::Object(config.clone()));
            item.insert("credential".into(), Value::Object(credential(&config)?));
            item.insert(
                "default_model".into(),
                default_model(&provider)
                    .map(|m| json!(m))
                    .unwrap_or(Value::Null),
            );
            item.insert(
                "models".into(),
                match profile.get("models") {
                    Some(models @ Value::Array(_)) => models.clone(),
                    _ => Value::Null,
                },
            );
            items.push(Value::Object(item));
        }
    }
    let front = [
        (
            "custom",
            "Custom compatible service",
            json!({"provider": providers::CHAT, "auth": "api_key"}),
        ),
        (
            "copilot",
            "GitHub Copilot",
            json!({"provider": providers::COPILOT, "auth": "auto"}),
        ),
        (
            "chatgpt",
            "ChatGPT sign-in",
            json!({"provider": providers::RESPONSES, "auth": "chatgpt"}),
        ),
        (
            "ollama",
            "Ollama (local)",
            json!({"provider": providers::CHAT, "api_base": "http://localhost:11434/v1",
                   "auth": "none"}),
        ),
        (
            "lmstudio",
            "LM Studio (local)",
            json!({"provider": providers::CHAT, "api_base": "http://localhost:1234/v1",
                   "auth": "none"}),
        ),
    ];
    let front: Vec<Value> = front
        .into_iter()
        .map(|(id, name, config)| json!({"id": id, "name": name, "config": config}))
        .collect();
    presets.splice(0..0, front);
    let mut out = Map::new();
    out.insert(
        "active".into(),
        data.get("active_connection")
            .cloned()
            .unwrap_or(Value::Null),
    );
    out.insert("items".into(), Value::Array(items));
    out.insert("presets".into(), Value::Array(presets));
    Ok(out)
}

pub fn validate(config: &Value) -> Result<Map<String, Value>> {
    let config_map = config.as_object();
    require(
        config_map.is_some_and(|config| {
            config
                .keys()
                .all(|k| session::CONNECTION_SETTINGS.contains(&k.as_str()))
        }),
        "Unknown connection setting.",
    )?;
    require(py_json_len(config) <= 100_000, "Connection is too large.")?;
    let config_map = config_map.expect("checked above");
    validate_advanced(config_map)?;
    let mut config: Map<String, Value> = config_map
        .iter()
        .filter(|(_, v)| !v.is_null())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    config
        .entry("provider".to_string())
        .or_insert(json!(providers::RESPONSES));
    let provider = py_str(config.get("provider"));
    require(
        config.get("auth").and_then(Value::as_str) != Some("none")
            || provider != providers::ANTHROPIC,
        "Anthropic Messages currently requires an API key; use an API-key connection.",
    )?;
    if provider == providers::COPILOT {
        let base = config
            .get("api_base")
            .filter(|v| truthy(Some(v)))
            .map(|v| py_str(Some(v)))
            .unwrap_or_else(|| providers::Copilot::API_BASE.to_string());
        require(
            matches!(
                config.get("auth").and_then(Value::as_str),
                None | Some("auto")
            ) && !truthy(config.get("gateway"))
                && !truthy(config.get("request_extra"))
                && !truthy(config.get("max_output_tokens"))
                && base.trim_end_matches('/') == providers::Copilot::API_BASE,
            "Copilot uses the official SDK sign-in, not a custom API.",
        )?;
    }
    if config.get("auth").and_then(Value::as_str) == Some("google") {
        require(
            (provider == providers::CHAT || provider == providers::ANTHROPIC)
                && !truthy(config.get("gateway")),
            "The Google Cloud sign-in is for Vertex AI's Chat Completions or Claude.",
        )?;
        require(
            provider != providers::ANTHROPIC
                || providers::vertex_address(&py_str_always(config.get("api_base"))).is_some(),
            "Claude on Vertex AI is reached at https://aiplatform.googleapis.com/v1/projects/<project>/locations/<location>.",
        )?;
    }
    if config.get("auth").and_then(Value::as_str) == Some("chatgpt") {
        let base = config
            .get("api_base")
            .filter(|v| truthy(Some(v)))
            .map(|v| py_str(Some(v)))
            .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
        require(
            provider == providers::RESPONSES
                && !truthy(config.get("gateway"))
                && base.trim_end_matches('/') == "https://api.openai.com/v1",
            "ChatGPT sign-in requires the official OpenAI Responses endpoint.",
        )?;
    }
    if truthy(config.get("api_base")) {
        require(
            !py_str(config.get("api_base")).contains('{'),
            "Fill in the region, resource or project in the service's address.",
        )?;
        let normalized = endpoint(config.get("api_base").expect("truthy above"))?;
        config.insert("api_base".into(), json!(normalized));
    }
    Ok(config)
}

/// The model list a connection saves: nonempty IDs without control characters, de-duplicated in
/// order, within the same bounds as the rest of a connection. The error names the limit and the
/// offending count.
pub fn clean_models(models: &Value) -> Result<Vec<String>> {
    let Some(models) = models.as_array() else {
        return Err(WorkbenchError::new("models is a list of model IDs."));
    };
    let mut clean: Vec<String> = Vec::new();
    for name in models {
        let Some(name) = name.as_str() else {
            return Err(WorkbenchError::new("models is a list of model IDs."));
        };
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        require(
            name.chars().count() <= 1000,
            &format!(
                "Each model ID is 1-1000 characters (got {}).",
                name.chars().count()
            ),
        )?;
        require(
            !name.chars().any(|c| (c as u32) < 32 || (c as u32) == 127),
            "Each model ID must be a single line without control characters.",
        )?;
        if !clean.iter().any(|seen| seen == name) {
            clean.push(name.to_string());
        }
    }
    require(
        clean.len() <= 1000,
        &format!(
            "models is a list of up to 1000 model IDs (got {}).",
            clean.len()
        ),
    )?;
    let json_len = py_json_len(&Value::Array(
        clean.iter().map(|name| json!(name)).collect(),
    ));
    require(
        json_len <= 100_000,
        &format!("models is a list whose JSON is up to 100000 characters (got {json_len})."),
    )?;
    Ok(clean)
}

/// The model list saved for the connection a config names, when the profile still describes the
/// same service: an old session whose profile's endpoint was edited keeps discovering, as does a
/// config without a connection or with a gateway that changed.
pub fn saved_models(cfg: &Map<String, Value>) -> Option<Vec<String>> {
    let settings = session::load_settings();
    let profiles = settings.get("connections").and_then(Value::as_object)?;
    let profile = profiles
        .get(cfg.get("connection_id").and_then(Value::as_str)?)?
        .as_object()?;
    let models = profile.get("models").and_then(Value::as_array)?;
    if models.is_empty()
        || !models
            .iter()
            .all(|m| m.as_str().is_some_and(|m| !m.is_empty()))
    {
        return None;
    }
    let config = profile.get("config").and_then(Value::as_object)?;
    let gateway_of = |map: &Map<String, Value>| map.get("gateway").cloned().unwrap_or(Value::Null);
    if gateway_of(cfg) != gateway_of(config) {
        return None;
    }
    if !truthy(cfg.get("gateway")) && identity(cfg).ok()? != identity(config).ok()? {
        return None;
    }
    Some(
        models
            .iter()
            .filter_map(|m| m.as_str().map(str::to_string))
            .collect(),
    )
}

/// session._settings_lock: serialize config.json read-modify-write across processes. Reproduced
/// here (same config.lock file) until session.rs makes its lock public.
struct SettingsLock {
    _file: std::fs::File,
}

fn settings_lock() -> std::io::Result<SettingsLock> {
    let home = auth::home();
    std::fs::create_dir_all(&home)?;
    // read+write, not append: LockFileEx needs GENERIC_READ/WRITE on Windows.
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(home.join("config.lock"))?;
    // Closing the file (dropping the guard) releases it, as leaving the Python `with` does.
    let _ = crate::osutil::lock_file(&file, true, true);
    Ok(SettingsLock { _file: file })
}

pub fn mutate(request: &Map<String, Value>) -> Result<Map<String, Value>> {
    let operation = match request.get("operation") {
        None => "save".to_string(),
        Some(Value::String(operation)) => operation.clone(),
        Some(_) => String::new(),
    };
    require(
        matches!(
            operation.as_str(),
            "save" | "activate" | "delete" | "models"
        ),
        "Unknown connection operation.",
    )?;
    for flag in ["default", "remove_key", "confirm"] {
        require(
            request.get(flag).is_none_or(Value::is_boolean),
            &format!("{flag} must be true or false."),
        )?;
    }
    let cid = match request.get("id") {
        None | Some(Value::Null) => None,
        Some(Value::String(cid)) if valid_cid(cid) => Some(cid.clone()),
        Some(_) => return Err(WorkbenchError::new("Invalid connection ID.")),
    };
    let mut config = if operation == "save" {
        Some(validate(request.get("config").unwrap_or(&Value::Null))?)
    } else {
        None
    };
    let mut name = String::new();
    let mut key: Option<String> = None;
    if operation == "save" {
        let config = config.as_ref().expect("save validates a config");
        require(
            request
                .get("name")
                .and_then(Value::as_str)
                .is_some_and(|name| (1..=80).contains(&name.trim().chars().count())),
            "Name the connection (1–80 characters).",
        )?;
        name = request
            .get("name")
            .and_then(Value::as_str)
            .expect("checked above")
            .trim()
            .to_string();
        require(
            match request.get("key") {
                None | Some(Value::Null) => true,
                Some(Value::String(key)) => (1..=20000).contains(&key.trim().chars().count()),
                Some(_) => false,
            },
            "Invalid API key.",
        )?;
        key = request
            .get("key")
            .and_then(Value::as_str)
            .map(str::to_string);
        require(
            !(key.is_some() || request.get("remove_key") == Some(&json!(true)))
                || py_str(config.get("provider")) != providers::COPILOT,
            "Use GitHub Copilot sign-in instead of saving an API key.",
        )?;
        require(
            !(key.is_some() && request.get("remove_key") == Some(&json!(true))),
            "Choose either replacing or removing the key.",
        )?;
    }
    let models = if operation == "models" {
        Some(clean_models(request.get("models").unwrap_or(&Value::Null))?)
    } else {
        None
    };
    if operation == "models" {
        require(cid.is_some(), "Choose a connection.")?;
    }
    let mut check_required = false;
    let cid = {
        let _lock = settings_lock().map_err(|e| WorkbenchError::with_status(e.to_string(), 500))?;
        let mut data =
            materialize(&session::read_settings().map_err(|e| WorkbenchError::new(e.0))?)?;
        let profiles_len = data
            .get("connections")
            .and_then(Value::as_object)
            .map_or(0, |profiles| profiles.len());
        if let Some(cid) = &cid {
            require_status(
                data.get("connections")
                    .and_then(Value::as_object)
                    .is_some_and(|profiles| profiles.contains_key(cid)),
                "Connection not found.",
                404,
            )?;
        }
        let active = data
            .get("active_connection")
            .and_then(Value::as_str)
            .map(str::to_string);
        let cid = match operation.as_str() {
            "save" => {
                let config = config.as_mut().expect("save validates a config");
                if cid == active || request.get("default") == Some(&json!(true)) {
                    require(
                        truthy(config.get("model"))
                            || default_model(&py_str(config.get("provider"))).is_some(),
                        "Choose a default model before using this connection for new conversations.",
                    )?;
                }
                require(
                    cid.is_some() || profiles_len < 100,
                    "At most 100 connections may be saved.",
                )?;
                let cid = cid.unwrap_or_else(uuid_hex12);
                // Custom connections get isolated credentials unless the person explicitly shares
                // a variable (and those signed by a sign-in, Copilot's or Google's, take none).
                if !truthy(config.get("api_key_env"))
                    && !truthy(config.get("gateway"))
                    && cid != "current"
                    && py_str(config.get("provider")) != providers::COPILOT
                    && config.get("auth").and_then(Value::as_str) != Some("google")
                {
                    config.insert(
                        "api_key_env".into(),
                        json!(format!(
                            "FREEHAND_CONNECTION_{}_API_KEY",
                            cid.to_uppercase()
                        )),
                    );
                }
                let previous = data
                    .get("connections")
                    .and_then(Value::as_object)
                    .and_then(|profiles| profiles.get(&cid))
                    .and_then(Value::as_object)
                    .cloned();
                check_required = match &previous {
                    None => true,
                    Some(previous) => {
                        let previous_config = previous
                            .get("config")
                            .and_then(Value::as_object)
                            .cloned()
                            .unwrap_or_default();
                        identity(&previous_config)? != identity(config)?
                    }
                } || key.is_some()
                    || request.get("remove_key") == Some(&json!(true));
                if key.is_some() || request.get("remove_key") == Some(&json!(true)) {
                    let env = config
                        .get("gateway")
                        .and_then(Value::as_object)
                        .and_then(|gw| gw.get("api_key_env"))
                        .filter(|v| truthy(Some(v)))
                        .map(|v| py_str(Some(v)))
                        .or_else(|| {
                            providers::get_provider(Some(&py_str(config.get("provider"))))
                                .ok()
                                .and_then(|prov| providers::key_env(config, prov))
                        })
                        .unwrap_or_default();
                    // never under the provider's own name for another address: that would replace
                    // the provider's key
                    require(
                        !env.is_empty(),
                        "Name the environment variable that holds the key for this address.",
                    )?;
                    auth::Store::new(None)
                        .set_api_key(&env, key.as_deref().map(str::trim))
                        .map_err(|e| WorkbenchError::with_status(e.to_string(), 500))?;
                }
                if Some(&cid) == active.as_ref() {
                    for setting in session::CONNECTION_SETTINGS {
                        data.shift_remove(setting);
                    }
                    for (k, v) in config.clone() {
                        data.insert(k, v);
                    }
                }
                let mut profile = Map::new();
                profile.insert("name".into(), json!(name));
                profile.insert("config".into(), Value::Object(config.clone()));
                // a rename or model save keeps a saved list; any other hand-edited value is
                // dropped here
                if let Some(models) = previous
                    .as_ref()
                    .and_then(|previous| previous.get("models"))
                    .and_then(Value::as_array)
                    .filter(|models| !models.is_empty())
                {
                    profile.insert("models".into(), Value::Array(models.clone()));
                }
                if let Some(Value::Object(profiles)) = data.get_mut("connections") {
                    profiles.insert(cid.clone(), Value::Object(profile));
                }
                if request.get("default") == Some(&json!(true)) {
                    activate(&mut data, &cid)?;
                }
                cid
            }
            "activate" => {
                require(cid.is_some(), "Choose a connection.")?;
                let cid = cid.expect("checked above");
                let mut config = data
                    .get("connections")
                    .and_then(Value::as_object)
                    .and_then(|profiles| profiles.get(&cid))
                    .and_then(Value::as_object)
                    .and_then(|profile| profile.get("config"))
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                if let Some(model) = request.get("model").filter(|m| !m.is_null()) {
                    // A pick from the grouped picker for a connection without a default model:
                    // only the model is set on the stored profile, never a config snapshot from
                    // the client (edits made elsewhere survive).
                    require(
                        model
                            .as_str()
                            .is_some_and(|m| (1..=200).contains(&m.trim().chars().count())),
                        "Choose a model (1–200 characters).",
                    )?;
                    config.insert(
                        "model".into(),
                        json!(model.as_str().expect("checked above").trim()),
                    );
                    if let Some(profile) = data
                        .get_mut("connections")
                        .and_then(Value::as_object_mut)
                        .and_then(|profiles| profiles.get_mut(&cid))
                        .and_then(Value::as_object_mut)
                    {
                        profile.insert("config".into(), Value::Object(config.clone()));
                    }
                }
                require(
                    truthy(config.get("model"))
                        || default_model(
                            &py_str(config.get("provider")).if_empty(providers::RESPONSES),
                        )
                        .is_some(),
                    "Choose a default model before using this connection for new conversations.",
                )?;
                activate(&mut data, &cid)?;
                cid
            }
            "models" => {
                let cid = cid.expect("models requires a connection");
                let models = models.expect("models cleans its list");
                if let Some(profile) = data
                    .get_mut("connections")
                    .and_then(Value::as_object_mut)
                    .and_then(|profiles| profiles.get_mut(&cid))
                    .and_then(Value::as_object_mut)
                {
                    // Saving none removes the key: with a list and without one are the only two
                    // states.
                    if models.is_empty() {
                        profile.shift_remove("models");
                    } else {
                        profile.insert(
                            "models".into(),
                            Value::Array(models.iter().map(|m| json!(m)).collect()),
                        );
                    }
                }
                cid
            }
            _ => {
                require_status(
                    cid.is_some() && cid != active,
                    "Choose another default connection before deleting this one.",
                    409,
                )?;
                require(
                    request.get("confirm") == Some(&json!(true)),
                    "Confirm connection removal.",
                )?;
                let cid = cid.expect("checked above");
                if let Some(Value::Object(profiles)) = data.get_mut("connections") {
                    profiles.shift_remove(&cid);
                }
                cid
            }
        };
        // Removing a connection never removes a shared key or changes existing sessions.
        session::write_settings(&data).map_err(|_| {
            WorkbenchError::with_status(
                "Could not save the connection. A submitted credential change may already be saved; check disk permissions and try again.",
                500,
            )
        })?;
        cid
    };
    let mut out = Map::new();
    out.insert("id".into(), json!(cid));
    out.insert("ok".into(), json!(true));
    out.insert("check_required".into(), json!(check_required));
    Ok(out)
}

/// The config a new session would get were *cid* active: the models route answers what a saved
/// connection's picker shows without activating it. The active connection's gateway and overrides
/// must not leak into it.
pub fn picker_config(cid: Option<&str>, cwd: &Path) -> Result<Map<String, Value>> {
    let data = materialize(&session::read_settings().map_err(|e| WorkbenchError::new(e.0))?)?;
    let config = cid.and_then(|cid| {
        data.get("connections")
            .and_then(Value::as_object)
            .and_then(|profiles| profiles.get(cid))
            .and_then(Value::as_object)
            .and_then(|profile| profile.get("config"))
            .and_then(Value::as_object)
            .cloned()
    });
    let (Some(cid), Some(config)) = (cid, config) else {
        return Err(WorkbenchError::with_status("Connection not found.", 404));
    };
    let mut overrides = Map::new();
    overrides.insert(
        "provider".into(),
        json!(py_str(config.get("provider")).if_empty(providers::RESPONSES)),
    );
    let mut cfg = session::new_config(cwd, true, Some(&overrides)).map_err(WorkbenchError::new)?;
    // Do not let the active connection's gateway or model overrides leak into the selected
    // connection.
    for key in session::CONNECTION_SETTINGS.iter().copied().chain([
        "accounts",
        "model_defaults",
        "connection_id",
    ]) {
        cfg.shift_remove(key);
    }
    let prov = providers::get_provider(Some(
        &py_str(config.get("provider")).if_empty(providers::RESPONSES),
    ))
    .map_err(WorkbenchError::new)?;
    cfg.insert("provider".into(), json!(prov.name()));
    cfg.insert("api_base".into(), json!(prov.api_base()));
    cfg.insert("api_key_env".into(), Value::Null);
    cfg.insert("auth".into(), json!("auto"));
    cfg.insert("gateway".into(), Value::Null);
    for (k, v) in &config {
        cfg.insert(k.clone(), v.clone());
    }
    // the provider's own key only at the provider's own address
    cfg.insert(
        "api_key_env".into(),
        providers::key_env(&cfg, prov)
            .map(|env| json!(env))
            .unwrap_or(Value::Null),
    );
    // A profile without an explicit model runs the provider's default (new_config sets it);
    // current answers it.
    cfg.entry("model".to_string()).or_insert_with(|| {
        default_model(prov.name())
            .map(|m| json!(m))
            .unwrap_or(Value::Null)
    });
    if let Some(gateway) = config.get("gateway").and_then(Value::as_object) {
        let model = py_str(config.get("model")).if_empty(session::DEFAULT_MODEL);
        for (k, v) in session::gateway_route(&model, gateway) {
            cfg.insert(k, v);
        }
    }
    cfg.insert("connection_id".into(), json!(cid));
    Ok(cfg)
}

/// Freehand's own model-discovery advice, rather than an untrusted service error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveryGuidance(pub String);

impl std::fmt::Display for DiscoveryGuidance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DiscoveryGuidance {}

/// How model discovery failed, in the categories discovery_error() answers with. The Python
/// original reads these off the exception (HTTPError.code / status_code, TimeoutError,
/// NeedLogin, AuthError, URLError); third-party text never rides along.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiscoveryError {
    Guidance(String),
    Http(i64),
    Timeout,
    Credentials,
    Signin,
    Network,
    Unknown,
}

impl From<DiscoveryGuidance> for DiscoveryError {
    fn from(guidance: DiscoveryGuidance) -> Self {
        DiscoveryError::Guidance(guidance.0)
    }
}

pub fn discovery_error(exc: &DiscoveryError) -> (String, String) {
    // Only known categories and numeric status codes leave the server: third-party text can
    // contain credentials.
    let (code, message) = match exc {
        DiscoveryError::Guidance(message) => ("credentials", message.clone()),
        DiscoveryError::Http(401) => (
            "unauthorized",
            "Authentication failed (HTTP 401). Check the API key or sign in again.".to_string(),
        ),
        DiscoveryError::Http(403) => (
            "forbidden",
            "Access denied (HTTP 403). Check this credential's permissions.".to_string(),
        ),
        DiscoveryError::Http(status @ (404 | 405)) => (
            "unsupported",
            format!(
                "Model list endpoint not found or unsupported (HTTP {status}). Check the address; a model ID can still be entered manually."
            ),
        ),
        DiscoveryError::Http(408 | 504) => {
            ("timeout", "Connection check timed out. Try again later.".to_string())
        }
        DiscoveryError::Http(status) => (
            "http",
            format!("The service could not list models (HTTP {status}). Try again later."),
        ),
        DiscoveryError::Timeout => {
            ("timeout", "Connection check timed out. Try again later.".to_string())
        }
        DiscoveryError::Credentials => (
            "credentials",
            "Credentials are unavailable. Check the key variable or sign in again.".to_string(),
        ),
        DiscoveryError::Signin => (
            "signin",
            "Could not refresh the sign-in. Check the network or sign in again.".to_string(),
        ),
        DiscoveryError::Network => (
            "network",
            "Could not reach the service. Check the address, network and TLS certificates."
                .to_string(),
        ),
        DiscoveryError::Unknown => (
            "unknown",
            "Could not load models. This service may not support model discovery; a model ID can still be entered manually."
                .to_string(),
        ),
    };
    (code.to_string(), message)
}

/// The category of a "listing models failed (...)" string from auth::list_models /
/// session::refresh_models, whose errors are plain strings: only the anchored status or
/// transport class is read, never the body that may follow it.
fn listing_error(message: &str) -> DiscoveryError {
    let rest = message
        .strip_prefix("listing models failed (")
        .unwrap_or("");
    let status = rest
        .strip_prefix("HTTP ")
        .or_else(|| rest.strip_prefix("Status("))
        .and_then(|digits| {
            let digits: String = digits.chars().take_while(char::is_ascii_digit).collect();
            digits.parse::<i64>().ok()
        });
    if let Some(status) = status {
        return DiscoveryError::Http(status);
    }
    if rest.starts_with("Transport(\"TimeoutError\")") {
        DiscoveryError::Timeout
    } else if rest.starts_with("Transport(\"URLError\")") {
        DiscoveryError::Network
    } else {
        DiscoveryError::Unknown
    }
}

/// ui.list_models without ui's cache: the models a session with this config can switch to,
/// fetched now. Raises guidance (a LookupError in Python) without a key.
pub async fn list_models(
    cfg: &Map<String, Value>,
) -> std::result::Result<Vec<String>, DiscoveryError> {
    let provider = py_str(cfg.get("provider")).if_empty(providers::RESPONSES);
    if provider == providers::COPILOT {
        let result =
            tokio::task::spawn_blocking(|| copilot::invoke("models", None, &mut |_| {}, 300.0))
                .await
                .map_err(|_| DiscoveryError::Unknown)?
                // A CopilotError carries .status, not .status_code, so discovery_error answers unknown.
                .map_err(|_| DiscoveryError::Unknown)?;
        if let Some(status) = result.get("status") {
            copilot::remember(status);
        }
        return result
            .get("models")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .map(|model| py_str(model.get("slug")))
                    .collect()
            })
            .ok_or(DiscoveryError::Unknown);
    }
    if let Some(gateway) = cfg
        .get("gateway")
        .filter(|gw| truthy(Some(gw)))
        .and_then(Value::as_object)
    {
        // every model the gateway serves, whichever API it takes
        let key = providers::request_key(Some(&py_str(gateway.get("api_key_env"))))
            .map_err(|_| DiscoveryError::Credentials)?
            .unwrap_or_default();
        let models = auth::list_models(&key, &py_str(gateway.get("api_base")), 5.0)
            .await
            .map_err(|e| listing_error(e.message()))?;
        return Ok(models.iter().map(|m| py_str(m.get("slug"))).collect());
    }
    if cfg.get("auth").and_then(Value::as_str) == Some("google") {
        // Vertex AI lists no models for its Chat or Claude routes
        return Err(DiscoveryGuidance(auth::google_problem().unwrap_or_else(|| {
            "Vertex AI does not list its models here; enter a model ID, like google/gemini-4-neon or claude-opus-5-5."
                .to_string()
        }))
        .into());
    }
    let official =
        py_str(cfg.get("api_base")).trim_end_matches('/') == providers::Responses::API_BASE;
    if provider == providers::RESPONSES && official && plan_signs(cfg) {
        // Not shortened: the server rotates the refresh token before it answers, so a refresh cut
        // off at 5 s leaves a retired token behind and the next refresh signs the person out.
        let token = auth::Store::new(None)
            .access_token(false)
            .await
            .map_err(|e| match e {
                auth::AuthError::NeedLogin(_) => DiscoveryError::Credentials,
                auth::AuthError::Other(_) => DiscoveryError::Signin,
            })?;
        let models = session::refresh_models(
            &token,
            &py_str(cfg.get("api_base")),
            providers::RESPONSES,
            5.0,
        )
        .await
        .map_err(|e| listing_error(&e))?;
        return Ok(models
            .iter()
            .filter(|m| {
                m.get("visibility")
                    .and_then(Value::as_str)
                    .unwrap_or("list")
                    == "list"
                    && truthy(m.get("slug"))
            })
            .map(|m| py_str(m.get("slug")))
            .collect());
    }
    let key = if cfg.get("auth").and_then(Value::as_str) == Some("none") {
        None
    } else {
        providers::request_key(Some(&py_str(cfg.get("api_key_env"))))
            .map_err(|_| DiscoveryError::Credentials)?
    };
    if provider == providers::ANTHROPIC {
        let Some(key) = key else {
            return Err(DiscoveryGuidance(format!(
                "No Anthropic API key: `freehand login anthropic` saves one (or set ${}).",
                py_str_always(cfg.get("api_key_env"))
            ))
            .into());
        };
        let models = session::refresh_models(
            &key,
            &py_str(cfg.get("api_base")),
            providers::ANTHROPIC,
            5.0,
        )
        .await
        .map_err(|e| listing_error(&e))?;
        return Ok(models.iter().map(|m| py_str(m.get("slug"))).collect());
    }
    let can_list = key.is_some()
        || provider == providers::CHAT
        || cfg.get("auth").and_then(Value::as_str) == Some("none");
    if !can_list {
        return Ok(Vec::new());
    }
    let models = auth::list_models(
        key.as_deref().unwrap_or_default(),
        &py_str(cfg.get("api_base")),
        5.0,
    )
    .await
    .map_err(|e| listing_error(e.message()))?;
    Ok(models.iter().map(|m| py_str(m.get("slug"))).collect())
}

pub async fn models(request: &Map<String, Value>, cwd: &Path) -> Result<Map<String, Value>> {
    let cfg = picker_config(request.get("id").and_then(Value::as_str), cwd)?;
    match list_models(&cfg).await {
        Ok(names) => {
            let cache = session::models_cache();
            let known = cache.get("models").and_then(Value::as_object);
            let mut metadata = Map::new();
            for name in &names {
                metadata.insert(
                    name.clone(),
                    Value::Object(session::model_metadata(name, known)),
                );
            }
            let mut out = Map::new();
            out.insert(
                "models".into(),
                Value::Array(names.iter().map(|name| json!(name)).collect()),
            );
            out.insert(
                "current".into(),
                cfg.get("model").cloned().unwrap_or(Value::Null),
            );
            out.insert("metadata".into(), Value::Object(metadata));
            Ok(out)
        }
        Err(exc) => {
            let (code, message) = discovery_error(&exc);
            Err(WorkbenchError {
                message,
                status: 502,
                code: format!("discovery_{code}"),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read as _, Write as _};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn temp_root(tag: &str) -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "freehand-connections-test-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn map(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    fn add(name: &str, config: Value) -> String {
        let result = mutate(&map(json!({"name": name, "config": config}))).unwrap();
        result["id"].as_str().unwrap().to_string()
    }

    #[test]
    fn config_of_keeps_only_connection_settings() {
        let settings = map(
            json!({"provider": "openai-chat", "model": "m", "unknown": "keep",
                                  "bash_timeout_s": 39}),
        );
        assert_eq!(
            config_of(&settings),
            map(json!({"provider": "openai-chat", "model": "m"}))
        );
    }

    #[test]
    fn identity_resolves_defaults_and_auto_auth() {
        assert_eq!(
            identity(&map(json!({}))).unwrap(),
            (
                "openai-responses".to_string(),
                "https://api.openai.com/v1".to_string(),
                "OPENAI_API_KEY".to_string(),
                "auto".to_string(),
                Value::Null
            )
        );
        // A custom address turns auto into api_key and drops the provider's own key variable.
        let custom = identity(&map(json!({"provider": "openai-chat",
                                          "api_base": "https://work.example/v1/"})))
        .unwrap();
        assert_eq!(custom.1, "https://work.example/v1");
        assert_eq!(custom.2, "");
        assert_eq!(custom.3, "api_key");
        assert!(identity(&map(json!({"provider": "typo"}))).is_err());
    }

    #[test]
    fn label_names_copilot_gateway_services_and_the_rest() {
        assert_eq!(
            label(&map(json!({"provider": "copilot"}))).unwrap(),
            "GitHub Copilot"
        );
        assert_eq!(
            label(&map(
                json!({"gateway": {"api_base": "https://gw.example/v1"}})
            ))
            .unwrap(),
            "Gateway"
        );
        assert_eq!(
            label(&map(json!({"provider": "openai-chat",
                              "api_base": "https://api.deepseek.com/v1",
                              "api_key_env": "DEEPSEEK_API_KEY"})))
            .unwrap(),
            "DeepSeek"
        );
        // Same address under another key variable is not the built-in service.
        assert_eq!(
            label(&map(json!({"provider": "openai-chat",
                              "api_base": "https://api.deepseek.com/v1",
                              "api_key_env": "OTHER_KEY"})))
            .unwrap(),
            "Current connection"
        );
        assert_eq!(label(&map(json!({}))).unwrap(), "OpenAI");
    }

    #[test]
    fn materialize_migrates_legacy_settings_without_touching_the_rest() {
        let settings = map(
            json!({"provider": "openai-chat", "model": "legacy", "auth": "none",
                                  "api_base": "http://localhost:9000/v1", "bash_timeout_s": 39,
                                  "unknown": "keep"}),
        );
        let data = materialize(&settings).unwrap();
        assert_eq!(data["active_connection"], json!("current"));
        assert_eq!(data["unknown"], json!("keep"));
        assert_eq!(
            data["connections"]["current"]["config"]["model"],
            json!("legacy")
        );
        assert_eq!(
            data["connections"]["current"]["name"],
            json!("Current connection")
        );
        // Materializing again is a no-op for the profile.
        assert_eq!(materialize(&data).unwrap(), data);
    }

    #[test]
    fn materialize_refuses_invalid_or_full_profiles() {
        assert_eq!(
            materialize(&map(json!({"connections": []})))
                .unwrap_err()
                .message,
            "Invalid connection profiles."
        );
        assert_eq!(
            materialize(&map(json!({"connections": {"c1": {"name": "x"}}})))
                .unwrap_err()
                .message,
            "Each saved connection needs an ID, a name and a configuration object."
        );
        let full: Map<String, Value> = (0..100)
            .map(|i| {
                (
                    format!("c{i}"),
                    json!({"name": "x", "config": {"provider": "openai-chat"}}),
                )
            })
            .collect();
        let mut settings = Map::new();
        settings.insert("connections".into(), Value::Object(full));
        assert_eq!(
            materialize(&settings).unwrap_err().message,
            "Choose an active connection in config.json before adding another."
        );
        // "current" taken and no active connection: a fresh id is minted.
        let settings = map(json!({"connections": {"current": {"name": "x", "config": {}}}}));
        let data = materialize(&settings).unwrap();
        assert_ne!(data["active_connection"], json!("current"));
        assert_eq!(data["connections"].as_object().unwrap().len(), 2);
    }

    #[test]
    fn activate_syncs_the_outgoing_profile_and_keeps_the_incoming_model() {
        let mut data =
            materialize(&map(json!({"provider": "openai-chat", "model": "legacy"}))).unwrap();
        if let Some(profiles) = data.get_mut("connections").and_then(Value::as_object_mut) {
            profiles.insert(
                "work".into(),
                json!({"name": "Work", "config": {"provider": "openai-chat", "model": "custom"}}),
            );
        }
        data.insert("model".into(), json!("edited"));
        activate(&mut data, "work").unwrap();
        assert_eq!(data["model"], json!("custom"));
        assert_eq!(
            data["connections"]["current"]["config"]["model"],
            json!("edited")
        );
        // Activating the active connection does not copy the flat settings over its profile.
        data.insert("model".into(), json!("flat-only"));
        activate(&mut data, "work").unwrap();
        assert_eq!(data["model"], json!("custom"));
        let err = activate(&mut data, "nope").unwrap_err();
        assert_eq!(
            (err.message.as_str(), err.status),
            ("Connection not found.", 404)
        );
    }

    #[test]
    fn switch_provider_reuses_a_saved_connection_and_reports_dropped() {
        let settings = map(json!({"provider": "openai-chat",
                                  "api_base": "https://api.deepseek.com/v1",
                                  "api_key_env": "DEEPSEEK_API_KEY", "model": "my-deepseek",
                                  "request_extra": {"temperature": 0.4}}));
        let (data, dropped) = switch_provider(
            settings,
            providers::ANTHROPIC,
            &map(json!({"api_key_env": "ANTHROPIC_API_KEY"})),
        )
        .unwrap();
        assert!(dropped.contains(&"model".to_string()));
        assert!(dropped.contains(&"request_extra".to_string()));
        assert_eq!(data["provider"], json!("anthropic"));
        assert!(data.get("request_extra").is_none());
        let (data, dropped) = switch_provider(
            data,
            providers::CHAT,
            &map(json!({"api_base": "https://api.deepseek.com/v1",
                        "api_key_env": "DEEPSEEK_API_KEY"})),
        )
        .unwrap();
        assert_eq!(data["model"], json!("my-deepseek"));
        assert_eq!(data["request_extra"], json!({"temperature": 0.4}));
        // The anthropic flat settings held nothing the deepseek switch did not name.
        assert!(dropped.is_empty());
    }

    #[test]
    fn validate_refuses_the_invalid_profiles() {
        for config in [
            json!({"provider": "typo"}),
            json!({"api_base": "http://remote.example/v1"}),
            json!({"auth": "chatgpt", "api_base": "https://proxy.example/v1"}),
            json!({"provider": "openai-chat", "auth": "chatgpt"}),
            json!({"api_key_env": "BAD NAME"}),
            json!({"context_window": true}),
            json!({"max_output_tokens": 0}),
            json!({"model_options": {"private": {"headers": {"secret": "not-supported"}}}}),
            json!({"model_options": {"private": {"context_window": -1}}}),
            json!({"image_max_bytes": 4_000_001}),
            json!({"model_options": {"private": {"image_max_bytes": false}}}),
            json!({"unknown_setting": 1}),
            json!({"provider": "anthropic", "auth": "none"}),
            json!({"provider": "copilot", "api_base": "https://proxy.example/v1"}),
            json!({"provider": "copilot", "auth": "api_key"}),
            json!({"provider": "openai-responses", "auth": "google"}),
            json!({"provider": "anthropic", "auth": "google",
                   "api_base": "https://api.anthropic.com"}),
            json!({"provider": "openai-chat", "auth": "google",
                   "gateway": {"api_base": "https://gw.example/v1"}}),
            json!({"provider": "openai-chat",
                   "api_base": "https://bedrock-runtime.{region}.amazonaws.com/openai/v1"}),
            json!({"gateway": {"api_base": "https://gw.example/v1", "extra": 1}}),
            json!({"service_tier": "has space"}),
            json!("not an object"),
        ] {
            assert!(validate(&config).is_err(), "{config}");
        }
    }

    #[test]
    fn validate_normalizes_and_strips_nulls() {
        let config = validate(&json!({"provider": "openai-chat", "model": null,
                                      "api_base": "https://work.example/v1/"}))
        .unwrap();
        assert_eq!(config["api_base"], json!("https://work.example/v1"));
        assert!(!config.contains_key("model"));
        assert_eq!(
            validate(&json!({})).unwrap()["provider"],
            json!("openai-responses")
        );
        let vertex = validate(&json!({"provider": "anthropic", "auth": "google",
                                      "api_base": "https://aiplatform.googleapis.com/v1/projects/p/locations/global"}))
        .unwrap();
        assert_eq!(vertex["auth"], json!("google"));
    }

    #[test]
    fn endpoint_rules() {
        assert_eq!(
            endpoint(&json!("http://localhost:11434/v1/")).unwrap(),
            "http://localhost:11434/v1"
        );
        assert_eq!(
            endpoint(&json!("https://work.example/v1")).unwrap(),
            "https://work.example/v1"
        );
        for bad in [
            json!("http://remote.example/v1"),
            json!("https://user:pass@work.example/v1"),
            json!("https://work.example/v1?x=1"),
            json!("https://work.example/v1#frag"),
            json!("ftp://work.example/v1"),
            json!("work.example/v1"),
            json!(42),
        ] {
            assert!(endpoint(&bad).is_err(), "{bad}");
        }
        assert_eq!(
            endpoint(&json!("https://[::1")).unwrap_err().message,
            "Invalid endpoint URL."
        );
    }

    #[test]
    fn clean_models_bounds_and_dedupes() {
        assert_eq!(
            clean_models(&json!([" a ", "", "b", "a", "  "])).unwrap(),
            vec!["a".to_string(), "b".to_string()]
        );
        assert_eq!(
            clean_models(&json!("a")).unwrap_err().message,
            "models is a list of model IDs."
        );
        assert!(clean_models(&json!([1])).is_err());
        assert_eq!(
            clean_models(&json!(["a\nb"])).unwrap_err().message,
            "Each model ID must be a single line without control characters."
        );
        let long = "x".repeat(1001);
        assert_eq!(
            clean_models(&json!([long])).unwrap_err().message,
            "Each model ID is 1-1000 characters (got 1001)."
        );
        let many: Vec<Value> = (0..1001).map(|i| json!(format!("m{i}"))).collect();
        assert_eq!(
            clean_models(&Value::Array(many)).unwrap_err().message,
            "models is a list of up to 1000 model IDs (got 1001)."
        );
    }

    #[test]
    fn service_presets_offer_places_deployment_and_signin() {
        let services = session::services();
        let deepseek = service_preset("deepseek", services["deepseek"].as_object().unwrap());
        assert_eq!(deepseek["name"], json!("DeepSeek"));
        assert_eq!(deepseek["config"]["auth"], json!("api_key"));
        assert_eq!(
            deepseek["config"]["api_base"],
            json!("https://api.deepseek.com/v1")
        );
        assert!(deepseek.get("places").is_none());

        let bedrock = service_preset("bedrock", services["bedrock"].as_object().unwrap());
        assert_eq!(
            bedrock["address"],
            json!("https://bedrock-runtime.{region}.amazonaws.com/anthropic")
        );
        assert_eq!(
            bedrock["places"]["region"]["pattern"],
            json!(r"[a-z]{2}(?:-[a-z]+)+-\d{1,2}")
        );
        assert!(!bedrock["places"]["region"]["value"]
            .as_str()
            .unwrap()
            .is_empty());

        let azure = service_preset("azure", services["azure"].as_object().unwrap());
        assert_eq!(azure["deployment"], json!(true));
        assert_eq!(azure["places"]["resource"]["value"], json!(""));

        let vertex = service_preset("vertex", services["vertex"].as_object().unwrap());
        assert_eq!(vertex["config"]["auth"], json!("google"));
        assert!(vertex.get("signin").is_some());
    }

    #[test]
    fn discovery_error_categories_never_echo_third_party_text() {
        for (exc, code, detail) in [
            (DiscoveryError::Http(401), "unauthorized", "401"),
            (DiscoveryError::Http(403), "forbidden", "403"),
            (DiscoveryError::Http(404), "unsupported", "manually"),
            (DiscoveryError::Http(405), "unsupported", "manually"),
            (DiscoveryError::Http(429), "http", "429"),
            (DiscoveryError::Http(503), "http", "503"),
            (DiscoveryError::Http(408), "timeout", "timed out"),
            (DiscoveryError::Http(504), "timeout", "timed out"),
            (DiscoveryError::Timeout, "timeout", "timed out"),
            (DiscoveryError::Network, "network", "network"),
            (DiscoveryError::Credentials, "credentials", "sign in"),
            (DiscoveryError::Signin, "signin", "refresh"),
            (DiscoveryError::Unknown, "unknown", "manually"),
        ] {
            let (got, message) = discovery_error(&exc);
            assert_eq!(got, code);
            assert!(message.contains(detail), "{message}");
            assert!(!message.contains("fixture-private"));
        }
        let (code, message) =
            discovery_error(&DiscoveryGuidance("enter a model ID".to_string()).into());
        assert_eq!(
            (code.as_str(), message.as_str()),
            ("credentials", "enter a model ID")
        );
        // Listing-error strings classify by their anchored status/class only.
        assert_eq!(
            listing_error("listing models failed (HTTP 401): Bearer fixture-private"),
            DiscoveryError::Http(401)
        );
        assert_eq!(
            listing_error("listing models failed (Status(403, \"fixture-private\"))"),
            DiscoveryError::Http(403)
        );
        assert_eq!(
            listing_error("listing models failed (Transport(\"TimeoutError\"))"),
            DiscoveryError::Timeout
        );
        assert_eq!(
            listing_error("listing models failed (Transport(\"URLError\"))"),
            DiscoveryError::Network
        );
        assert_eq!(
            listing_error("something else entirely"),
            DiscoveryError::Unknown
        );
    }

    #[test]
    fn credential_sources_environment_precedes_saved() {
        let root = temp_root("credential");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        std::env::set_var("PROFILE_TEST_KEY", "fake-env");
        let config = map(
            json!({"provider": "openai-chat", "api_key_env": "PROFILE_TEST_KEY",
                                "api_base": "https://work.example/v1"}),
        );
        auth::Store::new(None)
            .set_api_key("PROFILE_TEST_KEY", Some("fake-saved"))
            .unwrap();
        let cred = credential(&config).unwrap();
        assert_eq!(cred["source"], json!("environment"));
        assert_eq!(cred["saved"], json!(true));
        std::env::remove_var("PROFILE_TEST_KEY");
        assert_eq!(credential(&config).unwrap()["source"], json!("saved"));
        auth::Store::new(None)
            .set_api_key("PROFILE_TEST_KEY", None)
            .unwrap();
        let cred = credential(&config).unwrap();
        assert_eq!(cred["source"], json!(""));
        assert_eq!(cred["ready"], json!(false));

        let none = credential(&map(json!({"provider": "openai-chat", "auth": "none",
                                          "api_base": "http://localhost:9000/v1"})))
        .unwrap();
        assert_eq!(none["source"], json!("none"));
        assert_eq!(none["ready"], json!(true));

        let copilot = credential(&map(json!({"provider": "copilot"}))).unwrap();
        assert_eq!(copilot["variable"], json!("COPILOT_GITHUB_TOKEN"));
        assert_eq!(copilot["saved"], json!(false));
    }

    #[test]
    fn mutate_save_activate_delete_and_check_required() {
        let root = temp_root("mutate");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        session::write_settings(&map(json!({"provider": "openai-chat", "model": "legacy",
                                            "auth": "none",
                                            "api_base": "http://localhost:9000/v1",
                                            "unknown": "keep"})))
        .unwrap();
        // Merely opening the overview changes no files.
        let before = std::fs::read(session::settings_path()).unwrap();
        let state = overview().unwrap();
        assert_eq!(state["active"], json!("current"));
        assert_eq!(state["items"].as_array().unwrap().len(), 1);
        assert_eq!(std::fs::read(session::settings_path()).unwrap(), before);
        assert_eq!(state["presets"][0]["id"], json!("custom"));
        assert_eq!(state["presets"][4]["id"], json!("lmstudio"));

        let mut config = json!({"provider": "openai-chat",
                                "api_base": "https://work.example/v1", "auth": "api_key",
                                "api_key_env": "FIXTURE_CHECK_KEY", "model": "custom"});
        let made = mutate(&map(json!({"name": "Work", "config": config}))).unwrap();
        assert_eq!(made["check_required"], json!(true));
        let cid = made["id"].as_str().unwrap().to_string();
        for change in [
            json!({}),
            json!({"model": "other"}),
            json!({"reasoning_effort": "low"}),
            json!({"api_base": "https://work.example/v1/"}),
        ] {
            for (k, v) in change.as_object().unwrap() {
                config[k] = v.clone();
            }
            let saved = mutate(&map(
                json!({"id": cid, "name": "Renamed", "config": config}),
            ))
            .unwrap();
            assert_eq!(saved["check_required"], json!(false), "{change}");
        }
        config["api_base"] = json!("https://other.example/v1");
        let saved = mutate(&map(json!({"id": cid, "name": "Work", "config": config}))).unwrap();
        assert_eq!(saved["check_required"], json!(true));

        // The legacy profile and unknown settings survive; activation swaps the flat settings.
        let settings = session::read_settings().unwrap();
        assert_eq!(settings["model"], json!("legacy"));
        assert_eq!(settings["unknown"], json!("keep"));
        mutate(&map(json!({"operation": "activate", "id": cid}))).unwrap();
        assert_eq!(session::read_settings().unwrap()["model"], json!("other"));
        // Deleting the active connection is refused; after switching away it works.
        let err = mutate(&map(
            json!({"operation": "delete", "id": cid, "confirm": true}),
        ))
        .unwrap_err();
        assert_eq!(err.status, 409);
        mutate(&map(json!({"operation": "activate", "id": "current"}))).unwrap();
        assert_eq!(
            mutate(&map(json!({"operation": "delete", "id": cid})))
                .unwrap_err()
                .status,
            400
        );
        mutate(&map(
            json!({"operation": "delete", "id": cid, "confirm": true}),
        ))
        .unwrap();
        assert!(!session::read_settings().unwrap()["connections"]
            .as_object()
            .unwrap()
            .contains_key(&cid));
    }

    #[test]
    fn mutate_isolates_keys_and_never_writes_them_to_settings() {
        let root = temp_root("keys");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        let a = mutate(&map(json!({"name": "A", "key": "fake-a",
                                   "config": {"provider": "openai-chat",
                                              "api_base": "https://a.example/v1",
                                              "model": "shared"}})))
        .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let b = mutate(&map(json!({"name": "B", "key": "fake-b",
                                   "config": {"provider": "openai-chat",
                                              "api_base": "https://b.example/v1",
                                              "model": "shared"}})))
        .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let state = overview().unwrap();
        let rows: std::collections::HashMap<&str, &Value> = state["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| (row["id"].as_str().unwrap(), row))
            .collect();
        assert_ne!(
            rows[a.as_str()]["config"]["api_key_env"],
            rows[b.as_str()]["config"]["api_key_env"]
        );
        assert_eq!(rows[a.as_str()]["credential"]["source"], json!("saved"));
        let settings_text = std::fs::read_to_string(session::settings_path()).unwrap();
        assert!(!settings_text.contains("fake-a") && !settings_text.contains("fake-b"));
        assert!(!serde_json::to_string(&state).unwrap().contains("fake-a"));
    }

    #[test]
    fn mutate_models_operation_and_saved_models() {
        let root = temp_root("saved-models");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        let cid = add(
            "Work",
            json!({"provider": "openai-chat", "api_base": "https://work.example/v1",
                   "model": "custom"}),
        );
        mutate(&map(json!({"operation": "models", "id": cid,
                           "models": ["custom", "other", "custom"]})))
        .unwrap();
        let mut cfg = map(json!({"provider": "openai-chat",
                                 "api_base": "https://work.example/v1", "connection_id": cid}));
        // The saved profile carries the isolated key variable identity() compares.
        let profile_config =
            session::read_settings().unwrap()["connections"][&cid]["config"].clone();
        cfg.insert("api_key_env".into(), profile_config["api_key_env"].clone());
        assert_eq!(
            saved_models(&cfg),
            Some(vec!["custom".to_string(), "other".to_string()])
        );
        // An edited endpoint keeps discovering instead of answering the saved list.
        cfg.insert("api_base".into(), json!("https://elsewhere.example/v1"));
        assert_eq!(saved_models(&cfg), None);
        // A rename keeps the saved list; saving none removes it.
        mutate(&map(json!({"id": cid, "name": "Renamed",
                           "config": {"provider": "openai-chat",
                                      "api_base": "https://work.example/v1",
                                      "model": "custom"}})))
        .unwrap();
        assert!(overview().unwrap()["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["id"] == json!(cid) && row["models"] == json!(["custom", "other"])));
        mutate(&map(
            json!({"operation": "models", "id": cid, "models": []}),
        ))
        .unwrap();
        cfg.insert("api_base".into(), json!("https://work.example/v1"));
        assert_eq!(saved_models(&cfg), None);
        assert!(mutate(&map(json!({"operation": "models", "models": []}))).is_err());
    }

    #[test]
    fn mutate_activate_with_a_model_sets_only_the_model() {
        let root = temp_root("activate-model");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        let cid = add(
            "D",
            json!({"provider": "openai-chat", "api_base": "https://d.example/v1",
                   "auth": "none"}),
        );
        // No default model yet: plain activation is refused.
        assert_eq!(
            mutate(&map(json!({"operation": "activate", "id": cid})))
                .unwrap_err()
                .status,
            400
        );
        mutate(&map(json!({"id": cid, "name": "D moved",
                           "config": {"provider": "openai-chat",
                                      "api_base": "https://d2.example/v1", "auth": "none",
                                      "service_tier": "flex"}})))
        .unwrap();
        mutate(&map(
            json!({"operation": "activate", "id": cid, "model": "d-two"}),
        ))
        .unwrap();
        let settings = session::read_settings().unwrap();
        assert_eq!(settings["active_connection"], json!(cid));
        assert_eq!(settings["model"], json!("d-two"));
        assert_eq!(settings["api_base"], json!("https://d2.example/v1"));
        assert_eq!(settings["service_tier"], json!("flex"));
        // Activating the already-active connection with a model lands in profile and flat alike.
        mutate(&map(
            json!({"operation": "activate", "id": cid, "model": "d-three"}),
        ))
        .unwrap();
        let settings = session::read_settings().unwrap();
        assert_eq!(settings["model"], json!("d-three"));
        assert_eq!(
            settings["connections"][&cid]["config"]["model"],
            json!("d-three")
        );
        assert_eq!(
            mutate(&map(
                json!({"operation": "activate", "id": "no-such", "model": "x"})
            ))
            .unwrap_err()
            .status,
            404
        );
    }

    #[test]
    fn mutate_refuses_bad_requests_without_modifying_settings() {
        let root = temp_root("bad-requests");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        let before = session::read_settings().unwrap();
        for request in [
            json!({"operation": "explode"}),
            json!({"id": "bad id!", "name": "x", "config": {}}),
            json!({"name": "  ", "config": {}}),
            json!({"name": "x", "config": {"provider": "typo"}, "key": "fake-key"}),
            json!({"name": "x", "config": {"provider": "copilot"}, "key": "fake-key"}),
            json!({"name": "x", "config": {}, "key": "fake-key", "remove_key": true}),
            json!({"name": "x", "config": {}, "default": "yes"}),
            json!({"operation": "activate"}),
            json!({"operation": "delete", "confirm": true}),
        ] {
            assert!(mutate(&map(request.clone())).is_err(), "{request}");
        }
        assert_eq!(session::read_settings().unwrap(), before);
        assert!(!auth::Store::new(None)
            .api_keys()
            .values()
            .any(|v| v == &json!("fake-key")));
    }

    #[test]
    fn picker_config_does_not_leak_the_active_gateway() {
        let root = temp_root("picker");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        session::write_settings(&map(
            json!({"gateway": {"api_base": "https://gateway.example/v1",
                                                        "api_key_env": "GW_KEY"},
                                            "model_options": {"x": {"context_window": 999}}}),
        ))
        .unwrap();
        let cid = add(
            "Local",
            json!({"provider": "openai-chat", "api_base": "http://localhost:9000/v1",
                   "auth": "none", "model": "local"}),
        );
        let cfg = picker_config(Some(&cid), &root).unwrap();
        assert_eq!(cfg["api_base"], json!("http://localhost:9000/v1"));
        assert_eq!(cfg["gateway"], Value::Null);
        assert_eq!(cfg["auth"], json!("none"));
        assert_eq!(cfg["connection_id"], json!(cid));
        assert!(!cfg.contains_key("accounts"));
        assert!(!cfg.contains_key("model_defaults"));
        assert!(!cfg.contains_key("model_options"));
        assert_ne!(cfg["api_key_env"], json!("GW_KEY"));
        // The gateway setting itself is untouched.
        assert_eq!(
            session::read_settings().unwrap()["gateway"]["api_key_env"],
            json!("GW_KEY")
        );
        let err = picker_config(Some("no-such"), &root).unwrap_err();
        assert_eq!(
            (err.message.as_str(), err.status),
            ("Connection not found.", 404)
        );
        // A profile without a model answers the provider's default as current.
        let cid = add("P", json!({"provider": "anthropic"}));
        let cfg = picker_config(Some(&cid), &root).unwrap();
        assert_eq!(cfg["model"], json!("claude-opus-5-5"));
        // mutate gave the saved connection its isolated key variable, and the picker keeps it.
        assert!(cfg["api_key_env"]
            .as_str()
            .unwrap()
            .starts_with("FREEHAND_CONNECTION_"));
    }

    /// A one-shot HTTP server answering the model list, as session.rs's tests use.
    fn models_server(body: &'static str) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let mut requests = Vec::new();
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buffer = [0u8; 4096];
                let read = stream.read(&mut buffer).unwrap_or(0);
                requests.push(String::from_utf8_lossy(&buffer[..read]).into_owned());
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(response.as_bytes());
            }
            requests
        });
        (format!("http://127.0.0.1:{port}/v1"), handle)
    }

    #[tokio::test]
    async fn models_discovers_through_the_selected_connection() {
        let root = temp_root("models");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        let (base, server) = models_server(r#"{"data": [{"id": "fixture-model"}]}"#);
        let cid = add(
            "Local",
            json!({"provider": "openai-chat", "api_base": base, "auth": "none",
                   "model": "local"}),
        );
        let got = models(&map(json!({"id": cid})), &root).await.unwrap();
        assert_eq!(got["models"], json!(["fixture-model"]));
        assert_eq!(got["current"], json!("local"));
        assert!(got["metadata"]
            .as_object()
            .unwrap()
            .contains_key("fixture-model"));
        let requests = server.join().unwrap();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].starts_with("GET /v1/models"), "{}", requests[0]);
    }

    #[tokio::test]
    async fn models_empty_list_and_guidance_are_not_auth_failures() {
        let root = temp_root("models-empty");
        let _guard = crate::session::test_env_guard(&root.join("home"));
        // A keyless Responses connection at a custom address lists nothing, successfully.
        let cid = add(
            "Work",
            json!({"provider": "openai-responses", "api_base": "https://work.example/v1",
                   "auth": "api_key", "api_key_env": "FIXTURE_MISSING_KEY", "model": "custom"}),
        );
        let got = models(&map(json!({"id": cid})), &root).await.unwrap();
        assert_eq!(
            got,
            map(json!({"models": [], "current": "custom", "metadata": {}}))
        );
        // Anthropic without a key answers guidance, categorized as credentials.
        std::env::remove_var("ANTHROPIC_API_KEY");
        let cid = add(
            "Claude",
            json!({"provider": "anthropic", "auth": "api_key"}),
        );
        let err = models(&map(json!({"id": cid})), &root).await.unwrap_err();
        assert_eq!(err.status, 502);
        assert_eq!(err.code, "discovery_credentials");
        assert!(
            err.message.contains("No Anthropic API key"),
            "{}",
            err.message
        );
        // Vertex guidance likewise.
        let cid = add(
            "Vertex",
            json!({"provider": "openai-chat", "auth": "google",
                   "api_base": "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
                   "model": "google/gemini-4-neon"}),
        );
        let err = models(&map(json!({"id": cid})), &root).await.unwrap_err();
        assert_eq!(err.code, "discovery_credentials");
        // Unknown connection is a 404 before any discovery.
        let err = models(&map(json!({"id": "no-such"})), &root)
            .await
            .unwrap_err();
        assert_eq!(err.status, 404);
    }
}
