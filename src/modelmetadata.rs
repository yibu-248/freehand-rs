//! Small, offline model capabilities shared by catalog sync and the connection editor.
//!
//! Parity port of `src/freehand/modelmetadata.py` (microsoft/FreeHand main a5e3ebe). The bundled
//! snapshot (`model-metadata.json`, copied next to this file) is embedded with `include_str!` and
//! parsed once into a `OnceLock`, mirroring Python's `lru_cache(maxsize=1)` readers: a missing or
//! malformed snapshot reads as empty rather than failing. Python dicts stay `serde_json::Map`
//! (insertion-ordered, like Python), and values that Python typed as `Any` stay `Value`.
//!
//! Public function names match the Python originals so `session` can call them by the same name.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde_json::{Map, Value};

pub const LIMITS: [&str; 2] = ["context_window", "max_output_tokens"];
/// Freehand's reasoning effort levels, in order; "none" turns thinking off where a model allows that.
pub const LEVELS: [&str; 6] = ["none", "low", "medium", "high", "xhigh", "max"];
/// What a model without published levels is offered.
pub const DEFAULT_EFFORTS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];
// A service decides which levels a model takes, so they are kept per service: by the host of its API
// address, or by the catalog's provider name where the catalog gives no address. Several names may
// serve one host, tried in order.
pub const HOST_PROVIDERS: [(&str, &str); 13] = [
    ("api.openai.com", "openai"),
    ("chatgpt.com", "openai"),
    ("api.anthropic.com", "anthropic"),
    ("generativelanguage.googleapis.com", "google"),
    ("api.x.ai", "xai"),
    ("api.groq.com", "groq"),
    ("api.mistral.ai", "mistral"),
    ("amazonaws.com", "amazon-bedrock"),
    ("openai.azure.com", "azure"),
    ("services.ai.azure.com", "azure-cognitive-services"),
    ("services.ai.azure.com", "azure"),
    ("aiplatform.googleapis.com", "google-vertex"),
    ("aiplatform.googleapis.com", "google-vertex-anthropic"),
];

const BUNDLED_JSON: &str = include_str!("model-metadata.json");

/// Python truthiness for JSON-shaped values (`value or ""`, `table.get(service) or {}`).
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

/// `str(value or "")` for the JSON-shaped values an `api_base` can hold.
fn py_str_or_empty(v: Option<&Value>) -> String {
    if !truthy(v) {
        return String::new();
    }
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(Value::Number(n)) => match n.as_i64() {
            Some(i) => i.to_string(),
            None => n.to_string(),
        },
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// `urllib.parse.urlparse(url).hostname`: the lowercased host of an absolute or scheme-relative
/// URL, `None` when there is no authority (a bare `host/path` is a path, not a host). Python
/// raises `ValueError` for a malformed bracketed host; that reads as no host here.
fn hostname(url: &str) -> Option<String> {
    // urlsplit strips ASCII tab/newline anywhere and leading C0 controls/spaces.
    let cleaned: String = url
        .chars()
        .filter(|c| !matches!(c, '\t' | '\r' | '\n'))
        .collect();
    let url = cleaned.trim_start_matches(|c: char| c <= ' ');
    let rest = if let Some(rest) = url.strip_prefix("//") {
        rest
    } else {
        // scheme ":" — [a-zA-Z][a-zA-Z0-9+.-]* then ':' before any '/', '?' or '#'.
        let bytes = url.as_bytes();
        if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
            return None;
        }
        let mut i = 1;
        while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'+' | b'-' | b'.'))
        {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b':' {
            return None;
        }
        url[i + 1..].strip_prefix("//")?
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let hostport = match authority.rfind('@') {
        Some(at) => &authority[at + 1..],
        None => authority,
    };
    let host = if let Some(bracketed) = hostport.strip_prefix('[') {
        bracketed
            .split(']')
            .next()
            .filter(|_| bracketed.contains(']'))?
    } else {
        hostport.split(':').next().unwrap_or_default()
    };
    if host.is_empty() {
        None
    } else {
        Some(host.to_lowercase())
    }
}

/// Only public, well-formed capability fields may reach the connection editor.
pub fn clean(value: Option<&Value>) -> Map<String, Value> {
    match value {
        Some(Value::Object(map)) => clean_map(map),
        _ => Map::new(),
    }
}

/// [`clean`] for a value already known to be a dict (Python's `clean(metadata)` after an update).
pub fn clean_map(value: &Map<String, Value>) -> Map<String, Value> {
    let mut result = Map::new();
    for key in LIMITS {
        // `type(value.get(k)) is int`: bools and floats (even integral ones) do not count.
        let valid = value
            .get(key)
            .and_then(Value::as_i64)
            .filter(|n| (1..=100_000_000).contains(n));
        if let Some(n) = valid {
            result.insert(key.to_string(), Value::from(n));
        }
    }
    if let Some(Value::Array(modalities)) = value.get("input_modalities") {
        if !modalities.is_empty()
            && modalities
                .iter()
                .all(|m| m.as_str().is_some_and(|s| !s.is_empty()))
        {
            let mut sorted: Vec<&str> = modalities.iter().filter_map(Value::as_str).collect();
            sorted.sort_unstable();
            sorted.dedup();
            result.insert(
                "input_modalities".to_string(),
                Value::Array(
                    sorted
                        .into_iter()
                        .map(|s| Value::String(s.to_string()))
                        .collect(),
                ),
            );
        }
    }
    if let Some(Value::Bool(reasoning)) = value.get("reasoning") {
        result.insert("reasoning".to_string(), Value::Bool(*reasoning));
    }
    result
}

pub fn capabilities(info: &Map<String, Value>) -> Map<String, Value> {
    let limits = info.get("limit").and_then(Value::as_object);
    let modalities = info.get("modalities").and_then(Value::as_object);
    let mut raw = Map::new();
    raw.insert(
        "context_window".to_string(),
        limits
            .and_then(|m| m.get("context"))
            .cloned()
            .unwrap_or(Value::Null),
    );
    raw.insert(
        "max_output_tokens".to_string(),
        limits
            .and_then(|m| m.get("output"))
            .cloned()
            .unwrap_or(Value::Null),
    );
    raw.insert(
        "input_modalities".to_string(),
        modalities
            .and_then(|m| m.get("input"))
            .cloned()
            .unwrap_or(Value::Null),
    );
    raw.insert(
        "reasoning".to_string(),
        info.get("reasoning").cloned().unwrap_or(Value::Null),
    );
    clean_map(&raw)
}

/// Keep exact IDs; add bare aliases only when they cannot shadow an exact ID.
///
/// Different hosts publish different limits for the same ID. Use the smallest reported limit rather
/// than let catalog iteration order pick a host's larger allowance. These remain editable
/// suggestions, not service facts.
pub fn build(catalog: &Map<String, Value>) -> Map<String, Value> {
    let mut groups: BTreeMap<String, Vec<Map<String, Value>>> = BTreeMap::new();
    for provider in catalog.values() {
        let Some(models) = provider
            .as_object()
            .and_then(|p| p.get("models"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        for (name, info) in models {
            if name.is_empty() {
                continue;
            }
            if let Some(info) = info.as_object() {
                let entry = capabilities(info);
                if !entry.is_empty() {
                    groups.entry(name.clone()).or_default().push(entry);
                }
            }
        }
    }
    let mut aliases: BTreeMap<String, Vec<Map<String, Value>>> = BTreeMap::new();
    for (name, entries) in &groups {
        let bare = name.rsplit('/').next().unwrap_or_default();
        if !bare.is_empty() && !groups.contains_key(bare) {
            aliases
                .entry(bare.to_string())
                .or_default()
                .extend(entries.iter().cloned());
        }
    }
    // `sorted({**groups, **aliases}.items())`; the merge below (min, intersection, all) does not
    // depend on entry order, so BTreeMap iteration matches Python's sorted result exactly.
    let mut merged_groups = groups;
    merged_groups.extend(aliases);
    let mut result = Map::new();
    for (name, entries) in merged_groups {
        let mut merged = Map::new();
        for key in LIMITS {
            let values: Vec<i64> = entries
                .iter()
                .filter_map(|e| e.get(key).and_then(Value::as_i64))
                .collect();
            if let Some(min) = values.into_iter().min() {
                merged.insert(key.to_string(), Value::from(min));
            }
        }
        let inputs: Vec<Vec<&str>> = entries
            .iter()
            .filter_map(|e| e.get("input_modalities").and_then(Value::as_array))
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .collect();
        if !inputs.is_empty() {
            let mut common: Vec<&str> = inputs[0]
                .iter()
                .copied()
                .filter(|m| inputs[1..].iter().all(|set| set.contains(m)))
                .collect();
            common.sort_unstable();
            common.dedup();
            merged.insert(
                "input_modalities".to_string(),
                Value::Array(
                    common
                        .into_iter()
                        .map(|s| Value::String(s.to_string()))
                        .collect(),
                ),
            );
        }
        let reasoning: Vec<bool> = entries
            .iter()
            .filter_map(|e| e.get("reasoning").and_then(Value::as_bool))
            .collect();
        if !reasoning.is_empty() {
            merged.insert(
                "reasoning".to_string(),
                Value::Bool(reasoning.iter().all(|r| *r)),
            );
        }
        result.insert(name, Value::Object(clean_map(&merged)));
    }
    result
}

/// A model's levels as one string ("low high max"); "" when its reasoning cannot be set, `None`
/// when unknown. A model that can only turn thinking on or off gets "none high": off, and on at
/// the default level.
pub fn effort_levels(options: Option<&Value>) -> Option<String> {
    let options = options.and_then(Value::as_array)?;
    if options.is_empty() {
        return Some(String::new());
    }
    let mut levels: Vec<&str> = Vec::new();
    let (mut toggle, mut known) = (false, false);
    for option in options {
        let Some(option) = option.as_object() else {
            continue;
        };
        let kind = option.get("type").and_then(Value::as_str);
        if kind == Some("effort") {
            if let Some(values) = option.get("values").and_then(Value::as_array) {
                known = true;
                for v in values {
                    if let Some(v) = v.as_str().filter(|v| LEVELS.contains(v)) {
                        if !levels.contains(&v) {
                            levels.push(v);
                        }
                    }
                }
                continue;
            }
        }
        if kind == Some("toggle") {
            known = true;
            toggle = true;
        }
    }
    if !known {
        // A token budget only: Freehand has no setting for it.
        return None;
    }
    if toggle {
        if !levels.contains(&"none") {
            levels.push("none");
        }
        if levels == ["none"] {
            levels.push("high");
        }
    }
    Some(
        LEVELS
            .iter()
            .filter(|level| levels.contains(level))
            .copied()
            .collect::<Vec<_>>()
            .join(" "),
    )
}

fn valid_effort_levels(levels: &str) -> bool {
    levels
        .split_whitespace()
        .all(|level| LEVELS.contains(&level))
}

pub fn clean_efforts(value: Option<&Value>) -> Map<String, Value> {
    let Some(value) = value.and_then(Value::as_object) else {
        return Map::new();
    };
    let mut result = Map::new();
    for (service, models) in value {
        let Some(models) = models.as_object() else {
            continue;
        };
        let mut kept = Map::new();
        for (name, levels) in models {
            if let Some(levels) = levels.as_str() {
                if valid_effort_levels(levels) {
                    kept.insert(name.clone(), Value::String(levels.to_string()));
                }
            }
        }
        result.insert(service.clone(), Value::Object(kept));
    }
    result
}

/// `{service: {model: levels}}`, the service being an API host or, without an address, the
/// provider's name.
pub fn build_efforts(catalog: &Map<String, Value>) -> Map<String, Value> {
    let mut result = Map::new();
    // `sorted(catalog.items())` by provider name.
    let mut providers: Vec<(&String, &Value)> = catalog.iter().collect();
    providers.sort_by(|a, b| a.0.cmp(b.0));
    for (name, provider) in providers {
        let Some(provider) = provider.as_object() else {
            continue;
        };
        let Some(models) = provider.get("models").and_then(Value::as_object) else {
            continue;
        };
        let host = provider
            .get("api")
            .and_then(Value::as_str)
            .and_then(hostname);
        let service_name = host.unwrap_or_else(|| name.clone());
        let service = result
            .entry(service_name)
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
            .expect("service table is an object");
        for (model, info) in models {
            let levels = info
                .as_object()
                .and_then(|info| effort_levels(info.get("reasoning_options")));
            if let Some(mut levels) = levels {
                if let Some(existing) = service.get(model).and_then(Value::as_str) {
                    // Two providers on one host: only the levels both accept.
                    let accepted: Vec<&str> = levels.split_whitespace().collect();
                    levels = existing
                        .split_whitespace()
                        .filter(|v| accepted.contains(v))
                        .collect::<Vec<_>>()
                        .join(" ");
                }
                service.insert(model.clone(), Value::String(levels));
            }
        }
    }
    result.retain(|_, models| models.as_object().is_some_and(|m| !m.is_empty()));
    result
}

/// The levels the service at `api_base` publishes for `model`: `Some([])` when they cannot be
/// set, `None` when unknown.
pub fn efforts(
    tables: &[&Map<String, Value>],
    api_base: Option<&Value>,
    model: &str,
) -> Option<Vec<String>> {
    let host = hostname(&py_str_or_empty(api_base))
        .unwrap_or_default()
        .to_lowercase();
    if host.is_empty() || model.is_empty() {
        return None;
    }
    let mut services: Vec<&str> = HOST_PROVIDERS
        .iter()
        .filter(|(suffix, _)| {
            host == *suffix
                || host
                    .strip_suffix(*suffix)
                    .is_some_and(|prefix| prefix.ends_with('.'))
        })
        .map(|(_, name)| *name)
        .collect();
    services.push(&host);
    let plain = model.split('@').next().unwrap_or_default();
    let bare = plain.rsplit('/').next().unwrap_or_default();
    let at_default = format!("{plain}@default");
    let mut names: Vec<&str> = Vec::new();
    for name in [model, plain, bare, at_default.as_str()] {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    for table in tables {
        for service in &services {
            let found = table
                .get(*service)
                .filter(|v| truthy(Some(v)))
                .and_then(Value::as_object);
            let Some(found) = found else {
                continue;
            };
            for name in &names {
                if let Some(levels) = found
                    .get(*name)
                    .and_then(Value::as_str)
                    .filter(|levels| valid_effort_levels(levels))
                {
                    return Some(levels.split_whitespace().map(str::to_string).collect());
                }
            }
        }
    }
    None
}

fn bundled_data() -> Option<&'static Map<String, Value>> {
    static DATA: OnceLock<Option<Map<String, Value>>> = OnceLock::new();
    DATA.get_or_init(|| {
        serde_json::from_str::<Value>(BUNDLED_JSON)
            .ok()
            .and_then(|v| v.as_object().cloned())
    })
    .as_ref()
}

pub fn bundled_efforts() -> &'static Map<String, Value> {
    static EFFORTS: OnceLock<Map<String, Value>> = OnceLock::new();
    EFFORTS.get_or_init(|| clean_efforts(bundled_data().and_then(|d| d.get("efforts"))))
}

pub fn bundled() -> &'static Map<String, Value> {
    // No refresh here: installing, building and using Freehand must not depend on the catalog
    // service being up.
    static MODELS: OnceLock<Map<String, Value>> = OnceLock::new();
    MODELS.get_or_init(|| {
        let mut result = Map::new();
        if let Some(models) = bundled_data()
            .and_then(|d| d.get("models"))
            .and_then(Value::as_object)
        {
            for (name, info) in models {
                result.insert(name.clone(), Value::Object(clean(Some(info))));
            }
        }
        result
    })
}

pub fn lookup(model: &str) -> Map<String, Value> {
    clean(bundled().get(model))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn catalog_entry(context: i64, output: i64) -> Value {
        json!({"limit": {"context": context, "output": output},
               "modalities": {"input": ["text", "image"]}, "reasoning": true})
    }

    fn as_map(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap()
    }

    #[test]
    fn catalog_conflicts_are_conservative_deterministic_and_exact_ids_win() {
        let mut b_same = catalog_entry(48000, 16000);
        b_same["reasoning"] = json!(false);
        b_same["modalities"] = json!({"input": ["text"]});
        let catalog = as_map(json!({
            "a": {"models": {"same": catalog_entry(96000, 12000),
                             "maker/same": catalog_entry(64000, 8000),
                             "maker/other": catalog_entry(72000, 9000)}},
            "b": {"models": {"same": b_same}},
        }));
        let reversed: Map<String, Value> = catalog
            .iter()
            .rev()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let result = build(&catalog);
        assert_eq!(result, build(&reversed));
        assert_eq!(
            result["same"],
            json!({"context_window": 48000, "max_output_tokens": 12000,
                   "input_modalities": ["text"], "reasoning": false})
        );
        assert_eq!(result["maker/same"]["context_window"], json!(64000));
        assert_eq!(result["other"], result["maker/other"]);
        // Sorted by name, like Python's sorted(...items()).
        let keys: Vec<&String> = result.keys().collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(keys, sorted);
    }

    #[test]
    fn invalid_limits_are_not_suggested() {
        for bad in [
            Value::Null,
            json!("unknown"),
            json!(true),
            json!(0),
            json!(-1),
            json!(1.5),
            json!(100_000_001),
            json!(96000.0),
        ] {
            let catalog =
                as_map(json!({"p": {"models": {"m": {"limit": {"context": bad, "output": bad}}}}}));
            assert!(build(&catalog).is_empty(), "bad={bad}");
            assert!(clean(Some(
                &json!({"context_window": bad, "max_output_tokens": bad})
            ))
            .is_empty());
        }
        assert!(clean(None).is_empty());
        assert!(clean(Some(&json!("nope"))).is_empty());
        // The boundary itself is kept.
        assert_eq!(
            clean(Some(&json!({"context_window": 100_000_000})))["context_window"],
            json!(100_000_000)
        );
    }

    #[test]
    fn malformed_catalog_fields_and_private_fields_do_not_escape() {
        let mut good = catalog_entry(96000, 12000);
        good["api_key"] = json!("not-metadata");
        good["pricing"] = json!({"input": 42});
        let catalog = as_map(json!({
            "broken": null, "no-models": {"models": []},
            "p": {"models": {"invalid": "bad",
                             "empty": {"limit": [], "modalities": [], "reasoning": "true"},
                             "good": good}},
        }));
        let result = build(&catalog);
        assert_eq!(result.keys().collect::<Vec<_>>(), ["good"]);
        let keys: Vec<&String> = result["good"].as_object().unwrap().keys().collect();
        assert_eq!(
            keys,
            [
                "context_window",
                "max_output_tokens",
                "input_modalities",
                "reasoning"
            ]
        );
    }

    #[test]
    fn clean_modalities_are_sorted_deduped_and_must_be_well_formed() {
        let cleaned = clean(Some(
            &json!({"input_modalities": ["text", "image", "text"]}),
        ));
        assert_eq!(cleaned["input_modalities"], json!(["image", "text"]));
        for bad in [json!([]), json!([""]), json!(["text", 3]), json!("text")] {
            assert!(clean(Some(&json!({"input_modalities": bad}))).is_empty());
        }
        assert_eq!(
            clean(Some(&json!({"reasoning": false})))["reasoning"],
            json!(false)
        );
        assert!(clean(Some(&json!({"reasoning": 1}))).is_empty());
    }

    #[test]
    fn disjoint_modalities_merge_to_no_modalities_but_keep_the_name() {
        // Intersection is empty, so clean() drops it; the (now empty) entry stays, as in Python.
        let catalog = as_map(json!({
            "a": {"models": {"m": {"modalities": {"input": ["text"]}}}},
            "b": {"models": {"m": {"modalities": {"input": ["image"]}}}},
        }));
        assert_eq!(build(&catalog)["m"], json!({}));
    }

    #[test]
    fn bundled_snapshot_is_valid_and_lookup_copies() {
        let models = bundled();
        assert!(models.len() > 3900, "bundled models: {}", models.len());
        for value in models.values() {
            assert_eq!(Value::Object(clean(Some(value))), *value);
        }
        assert!(lookup("not-a-real-model-123").is_empty());
        let known = lookup("claude-opus-4-5");
        assert_eq!(known["context_window"], json!(198000));
        assert_eq!(known["input_modalities"], json!(["image", "text"]));
        // Mutating a lookup result cannot reach the cached snapshot.
        let mut first = lookup("claude-opus-4-5");
        first["input_modalities"]
            .as_array_mut()
            .unwrap()
            .push(json!("audio"));
        assert_eq!(
            lookup("claude-opus-4-5")["input_modalities"],
            json!(["image", "text"])
        );
    }

    #[test]
    fn catalog_reasoning_options_become_freehand_levels() {
        let cases: Vec<(Value, Option<&str>)> = vec![
            (
                json!([{"type": "effort", "values": ["low", "high", "max"]}]),
                Some("low high max"),
            ),
            (json!([{"type": "toggle"}]), Some("none high")),
            (
                json!([{"type": "toggle"}, {"type": "effort", "values": ["max", "minimal", "high"]}]),
                Some("none high max"),
            ),
            (
                json!([{"type": "effort", "values": ["max", "none", "low"]}]),
                Some("none low max"),
            ),
            (json!([]), Some("")),
            (json!([{"type": "budget_tokens", "min": 1024}]), None),
            (Value::Null, None),
            (json!("toggle"), None),
            (json!([{"type": "effort", "values": "low"}]), None),
            // Known, but no usable level: "" (cannot be set), not unknown.
            (json!([{"type": "effort", "values": ["minimal"]}]), Some("")),
        ];
        for (options, levels) in cases {
            assert_eq!(
                effort_levels(Some(&options)).as_deref(),
                levels,
                "options={options}"
            );
        }
        assert_eq!(effort_levels(None), None);
    }

    #[test]
    fn levels_are_kept_per_service_and_looked_up_by_the_api_host() {
        let entry = |options: Value| json!({"reasoning_options": options});
        let effort = |values: Value| json!({"type": "effort", "values": values});
        let catalog = as_map(json!({
            "moonshotai": {"api": "https://api.moonshot.ai/v1",
                           "models": {"kimi-k3": entry(json!([effort(json!(["low", "high", "max"]))]))}},
            "resale": {"api": "https://resale.example/v1",
                       "models": {"kimi-k3": entry(json!([{"type": "toggle"}]))}},
            "anthropic": {"models": {"claude-x": entry(json!([effort(json!(["low", "max"]))]))}},
            "google-vertex": {"models": {"claude-x@default": entry(json!([]))}},
            "twins-a": {"api": "https://twins.example/a",
                        "models": {"m": entry(json!([effort(json!(["low", "high"]))]))}},
            "twins-b": {"api": "https://twins.example/b",
                        "models": {"m": entry(json!([effort(json!(["high", "max"]))]))}},
            "budget": {"api": "https://budget.example",
                       "models": {"m": entry(json!([{"type": "budget_tokens"}]))}},
            "broken": null,
        }));
        let table = build_efforts(&catalog);
        assert_eq!(
            Value::Object(table.clone()),
            json!({"api.moonshot.ai": {"kimi-k3": "low high max"},
                   "resale.example": {"kimi-k3": "none high"},
                   "anthropic": {"claude-x": "low max"},
                   "google-vertex": {"claude-x@default": ""},
                   "twins.example": {"m": "high"}})
        );
        let look = |base: &str, model: &str| efforts(&[&table], Some(&json!(base)), model);
        assert_eq!(
            look("https://api.moonshot.ai/v1", "kimi-k3").unwrap(),
            ["low", "high", "max"]
        );
        assert_eq!(
            look("https://resale.example/v1", "moonshotai/kimi-k3").unwrap(),
            ["none", "high"]
        );
        assert_eq!(
            look("https://api.anthropic.com", "claude-x").unwrap(),
            ["low", "max"]
        );
        assert_eq!(
            look(
                "https://aiplatform.googleapis.com/v1/projects/p/locations/global",
                "claude-x"
            )
            .unwrap(),
            Vec::<String>::new()
        );
        assert_eq!(look("http://127.0.0.1:4000/v1", "kimi-k3"), None);
        assert_eq!(look("", "kimi-k3"), None);
        assert_eq!(look("https://api.moonshot.ai/v1", ""), None);
        // Subdomains of a known host, and "@version" model names, resolve the same way.
        assert_eq!(
            look("https://eu.api.anthropic.com", "claude-x@20260101").unwrap(),
            ["low", "max"]
        );
        assert_eq!(
            Value::Object(clean_efforts(Some(
                &json!({"h": {"m": "low max", "bad": "loud", "n": 3}, "x": []})
            ))),
            json!({"h": {"m": "low max"}})
        );
        assert!(clean_efforts(None).is_empty());
        assert!(clean_efforts(Some(&json!([]))).is_empty());
    }

    #[test]
    fn bundled_snapshot_has_the_levels_the_services_document() {
        let look =
            |base: &str, model: &str| efforts(&[bundled_efforts()], Some(&json!(base)), model);
        assert_eq!(
            look("https://api.moonshot.ai/v1", "kimi-k3.1-pro").unwrap(),
            ["low", "high", "max"]
        );
        assert_eq!(
            look("https://open.bigmodel.cn/api/paas/v4", "glm-5.2").unwrap(),
            ["none", "high", "max"]
        );
        assert_eq!(
            look("https://api.minimax.io/v1", "MiniMax-M3").unwrap(),
            ["none", "high"]
        );
        assert_eq!(
            look("https://api.minimax.cn/v1", "MiniMax-M4").unwrap(),
            ["low", "medium", "high", "xhigh", "max"]
        );
    }

    #[test]
    fn hostname_matches_urlparse() {
        assert_eq!(
            hostname("https://api.moonshot.ai/v1").as_deref(),
            Some("api.moonshot.ai")
        );
        assert_eq!(hostname("api.moonshot.ai/v1"), None);
        assert_eq!(hostname("//Host.COM/p").as_deref(), Some("host.com"));
        assert_eq!(
            hostname("http://user@Host.COM:80/p").as_deref(),
            Some("host.com")
        );
        assert_eq!(hostname("https://[::1]:8080/").as_deref(), Some("::1"));
        assert_eq!(hostname("https:///x"), None);
        assert_eq!(hostname("localhost:4000"), None);
        assert_eq!(hostname(""), None);
    }

    #[test]
    fn lazy_effort_lookup_matches_pre_cleaned_catalog() {
        let table = json!({
            "api.moonshot.ai": {
                "kimi-k3": "low bogus",
                "kimi-k3:valid": "low high",
                "m": "medium",
                "bare": "low  high",
                "empty": ""
            },
            "other.example": null
        });
        let table_value = table;
        let table = table_value.as_object().unwrap();
        let cleaned = clean_efforts(Some(&table_value));
        for model in ["kimi-k3", "kimi-k3:valid", "m", "bare", "empty", "missing"] {
            for base in [
                "https://api.moonshot.ai/v1",
                "https://sub.api.moonshot.ai/v1",
                "https://evil-moonshot.ai/v1",
            ] {
                assert_eq!(
                    efforts(&[table], Some(&json!(base)), model),
                    efforts(&[&cleaned], Some(&json!(base)), model),
                    "{base} {model}"
                );
            }
        }
        // Invalid per-model entry must fall through to the bundled table.
        let openai_raw = json!({"api.openai.com": {"gpt-5.2": "low not-a-level"}});
        let openai_raw_value = openai_raw;
        let openai_raw = openai_raw_value.as_object().unwrap();
        let openai_clean = clean_efforts(Some(&openai_raw_value));
        for base in [
            "https://api.openai.com/v1",
            "https://api.openai.com.evil/v1",
        ] {
            assert_eq!(
                efforts(
                    &[openai_raw, bundled_efforts()],
                    Some(&json!(base)),
                    "gpt-5.2"
                ),
                efforts(
                    &[&openai_clean, bundled_efforts()],
                    Some(&json!(base)),
                    "gpt-5.2"
                )
            );
        }
    }
}
