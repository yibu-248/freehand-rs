//! Sessions on disk, user settings, and the context the first message carries (environment,
//! AGENTS.md). Parity port of `session.py`.
//!
//! A session is a runtime directory under $FREEHAND_HOME/sessions/<id>/ with the runtime's usual
//! layout (prompt.md, config.json, transcript.json, log/, .state/) plus session.json (cwd,
//! created, mode). Python dicts stay `serde_json::Map` (insertion-ordered); file writes reproduce
//! each `json.dumps` call's indent/ensure_ascii choice byte for byte.
//!

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use crate::agent::{base_model, default_config, Agent};
use crate::{auth, connections, mcp, modelmetadata, osutil, providers, safepath, ui};

pub const DEFAULT_MODEL: &str = "gpt-6.1-sol";
pub const DEFAULT_CATALOG_URL: &str = "https://models.dev/api.json";
pub const TRASHED_AT: &str = ".trashed-at";
/// Appended to the system prompt in web and desktop sessions only, the interfaces that render
/// Markdown images; the terminal interface and headless runs keep prompt.md as the paper gives it.
pub const DISPLAY_NOTE: &str = "\n## Displaying images\n\n\
    In the web and desktop interfaces, show a local image in your reply with \
    `![description](path/to/image.png)`.\n\
    Paths can be absolute or relative to the working directory. Images must be in the working \
    directory, session directory,\n\
    or system temporary directory. Adding an image to your transcript lets you inspect it; it \
    does not display it in your\nreply.\n";
/// Appended to the system prompt in interactive sessions only; headless runs use prompt.md
/// unchanged.
pub const INTERACTIVE_NOTE: &str = "\nThis is an interactive session with a person. A reply \
    without a tool call ends your turn and is shown to them; their next message continues the \
    session.\n";
pub const USER_SETTINGS: [&str; 31] = [
    "model",
    "reasoning_effort",
    "api_base",
    "auth",
    "api_key_env",
    "bash_timeout_s",
    "request_extra",
    "shell_environment_policy",
    "retry_budget_s",
    "request_max_retries",
    "stream_max_retries",
    "unbounded_connection_retries",
    "stream_idle_timeout_ms",
    "compaction",
    "judge",
    "memory",
    "progress_updates",
    "next_question",
    "send_reasoning",
    "image_max_bytes",
    "context_window",
    "max_output_tokens",
    "model_options",
    "service_tier",
    "user_agent",
    "subagents_enabled",
    "subagent_max_total",
    "subagent_max_concurrent",
    "subagent_model",
    "cache_keepalive_s",
    "cache_keepalive_max",
];
pub const RETRY_BUDGET_S: Option<f64> = None;
pub const PROVIDER_SETTINGS: [&str; 11] = [
    "model",
    "api_base",
    "auth",
    "api_key_env",
    "request_extra",
    "context_window",
    "max_output_tokens",
    "image_max_bytes",
    "model_options",
    "service_tier",
    "user_agent",
];
pub const CONNECTION_SETTINGS: [&str; 14] = [
    "provider",
    "gateway",
    "reasoning_effort",
    "model",
    "api_base",
    "auth",
    "api_key_env",
    "request_extra",
    "context_window",
    "max_output_tokens",
    "image_max_bytes",
    "model_options",
    "service_tier",
    "user_agent",
];
/// Setting `instruction_fallbacks`: read when a directory has no AGENTS.md.
pub const INSTRUCTION_FALLBACKS: [&str; 1] = ["CLAUDE.md"];
pub const MODELS_TTL_S: f64 = 24.0 * 3600.0;
/// `DEFAULT_MODELS`: provider -> the model a new session starts on.
pub const DEFAULT_MODELS: [(&str, Option<&str>); 4] = [
    (providers::RESPONSES, Some(DEFAULT_MODEL)),
    (providers::ANTHROPIC, Some("claude-opus-5-5")),
    (providers::CHAT, None),
    (providers::COPILOT, Some("auto")),
];
/// What a preset's address leaves open ("{region}"), filled in at sign-in: the pattern a value
/// must match, so that no value can move the address to another host, and how one is described.
pub const PLACES: [(&str, &str, &str); 3] = [
    (
        "region",
        r"[a-z]{2}(?:-[a-z]+)+-\d{1,2}",
        "a region name like us-east-1",
    ),
    (
        "resource",
        r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?",
        "a resource name like my-resource",
    ),
    (
        "project",
        r"[a-z][a-z0-9-]{4,28}[a-z0-9]",
        "a Google Cloud project ID like my-project",
    ),
];
/// Context windows reported by GET /v1/models on the ChatGPT plan, 2026-10-11; the cache in
/// models.json is preferred. Anthropic documented windows, 2026-11, and mainstream third-party
/// models when GET /models omits a context window, follow in the same table.
pub const CONTEXT_WINDOWS: &[(&str, i64)] = &[
    ("gpt-6.2-astra", 1050000),
    ("gpt-6.2-sol", 1050000),
    ("gpt-6.1-terra", 1050000),
    ("gpt-6.1-sol", 500000),
    ("gpt-6-astra", 272000),
    ("gpt-6-sol", 272000),
    ("gpt-6-luna", 272000),
    ("gpt-5.6-sol", 272000),
    ("gpt-5.6-terra", 272000),
    ("gpt-5.6-luna", 272000),
    ("claude-fable-5-2", 1000000),
    ("claude-fable-5-1", 1000000),
    ("claude-fable-5", 1000000),
    ("claude-opus-5-5", 1000000),
    ("claude-opus-5", 1000000),
    ("claude-opus-4-8", 1000000),
    ("claude-opus-4-7", 1000000),
    ("claude-opus-4-6", 1000000),
    ("claude-sonnet-4-6", 1000000),
    ("claude-sonnet-5-5", 1000000),
    ("claude-sonnet-5", 1000000),
    ("claude-haiku-5-5", 1000000),
    ("claude-haiku-4-5", 200000),
    ("claude-sonnet-4-5", 200000),
    ("claude-opus-4-5", 200000),
    ("gemini-4-neon", 1048576),
    ("gemini-4-hydrogen", 1048576),
    ("gemini-4-carbon", 1048576),
    ("gemini-4-argon", 1048576),
    ("gemini-3.8-flash", 1048576),
    ("gemini-3.1-pro-preview", 1048576),
    ("gemini-2.5-pro", 1048576),
    ("gemini-2.5-flash", 1048576),
    ("deepseek-v4-pro", 1048576),
    ("deepseek-v4.1-flash", 1048576),
    ("deepseek-v4-flash", 1048576),
    ("deepseek-chat", 128000),
    ("deepseek-reasoner", 128000),
    ("kimi-k3.1-pro", 1048576),
    ("kimi-k3", 1048576),
    ("kimi-k2.7-code", 262144),
    ("kimi-k2.6", 262144),
    ("qwen4-max", 1000000),
    ("qwen3.8-max", 1000000),
    ("qwen3.8-flash", 1000000),
    ("glm-5.3", 1048576),
    ("glm-5.3-flash", 1048576),
    ("glm-5", 200000),
    ("glm-4.7", 200000),
    ("MiniMax-M3", 1000000),
    ("MiniMax-M3.1-Flash", 1048576),
    ("minimax-m3", 1000000),
    ("minimax-m3.1-flash", 1048576),
    ("mistral-large-4", 1048576),
    ("mistral-large-4-0", 1048576),
    ("devstral-2512", 262144),
    ("gpt-oss-120b", 131072),
    ("grok-4.7", 500000),
    ("grok-4.6", 500000),
    ("grok-4.5", 500000),
    ("grok-4", 256000),
];

/// Built-in service presets for `freehand login <service>` (label, provider, api_key_env,
/// api_base, default_model), in the Python dict's order.
pub fn services() -> Map<String, Value> {
    let spec = |pairs: &[(&str, Value)]| -> Value {
        Value::Object(
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        )
    };
    let s = |v: &str| Value::String(v.to_string());
    let entries: Vec<(&str, Value)> = vec![
        (
            "openai",
            spec(&[
                ("label", s("OpenAI")),
                ("provider", s(providers::RESPONSES)),
                ("api_key_env", s("OPENAI_API_KEY")),
            ]),
        ),
        (
            "anthropic",
            spec(&[
                ("label", s("Anthropic")),
                ("provider", s(providers::ANTHROPIC)),
                ("api_key_env", s("ANTHROPIC_API_KEY")),
            ]),
        ),
        (
            "openrouter",
            spec(&[
                ("label", s("OpenRouter")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("OPENROUTER_API_KEY")),
                ("api_base", s("https://openrouter.ai/api/v1")),
                ("model", s("anthropic/claude-opus-5.5")),
            ]),
        ),
        (
            "aimlapi",
            spec(&[
                ("label", s("AI/ML API")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("AIMLAPI_API_KEY")),
                ("api_base", s("https://api.aimlapi.com/v1")),
                ("model", s("anthropic/claude-opus-5.5")),
            ]),
        ),
        (
            "gemini",
            spec(&[
                ("label", s("Google Gemini")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("GEMINI_API_KEY")),
                (
                    "api_base",
                    s("https://generativelanguage.googleapis.com/v1beta/openai"),
                ),
                ("model", s("gemini-4-neon")),
            ]),
        ),
        (
            "deepseek",
            spec(&[
                ("label", s("DeepSeek")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("DEEPSEEK_API_KEY")),
                ("api_base", s("https://api.deepseek.com/v1")),
                ("model", s("deepseek-v4-pro")),
            ]),
        ),
        (
            "kimi",
            spec(&[
                ("label", s("Moonshot Kimi")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("MOONSHOT_API_KEY")),
                ("api_base", s("https://api.moonshot.ai/v1")),
                ("model", s("kimi-k3.1-pro")),
            ]),
        ),
        (
            "kimi-cn",
            spec(&[
                ("label", s("Moonshot Kimi (CN)")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("MOONSHOT_API_KEY")),
                ("api_base", s("https://api.moonshot.cn/v1")),
                ("model", s("kimi-k3.1-pro")),
            ]),
        ),
        (
            "qwen",
            spec(&[
                ("label", s("Alibaba Qwen")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("DASHSCOPE_API_KEY")),
                (
                    "api_base",
                    s("https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
                ),
                ("model", s("qwen3.8-max")),
            ]),
        ),
        (
            "qwen-cn",
            spec(&[
                ("label", s("Alibaba Qwen (CN)")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("DASHSCOPE_API_KEY")),
                (
                    "api_base",
                    s("https://dashscope.aliyuncs.com/compatible-mode/v1"),
                ),
                ("model", s("qwen3.8-max")),
            ]),
        ),
        (
            "zai",
            spec(&[
                ("label", s("Z.ai GLM")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("ZAI_API_KEY")),
                ("api_base", s("https://api.z.ai/api/paas/v4")),
                ("model", s("glm-5.3")),
            ]),
        ),
        (
            "zhipu",
            spec(&[
                ("label", s("Zhipu GLM (CN)")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("ZHIPU_API_KEY")),
                ("api_base", s("https://open.bigmodel.cn/api/paas/v4")),
                ("model", s("glm-5.3")),
            ]),
        ),
        (
            "minimax",
            spec(&[
                ("label", s("MiniMax")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("MINIMAX_API_KEY")),
                ("api_base", s("https://api.minimax.io/v1")),
                ("model", s("MiniMax-M3")),
            ]),
        ),
        (
            "minimax-cn",
            spec(&[
                ("label", s("MiniMax (CN)")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("MINIMAX_API_KEY")),
                ("api_base", s("https://api.minimax.cn/v1")),
                ("model", s("MiniMax-M3")),
            ]),
        ),
        (
            "xai",
            spec(&[
                ("label", s("xAI")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("XAI_API_KEY")),
                ("api_base", s("https://api.x.ai/v1")),
                ("model", s("grok-4.7")),
            ]),
        ),
        (
            "groq",
            spec(&[
                ("label", s("Groq")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("GROQ_API_KEY")),
                ("api_base", s("https://api.groq.com/openai/v1")),
                ("model", s("openai/gpt-oss-120b")),
            ]),
        ),
        (
            "mistral",
            spec(&[
                ("label", s("Mistral")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("MISTRAL_API_KEY")),
                ("api_base", s("https://api.mistral.ai/v1")),
                ("model", s("mistral-large-4")),
            ]),
        ),
        // A Bedrock API key is sent as the Anthropic SDK's key or a bearer token; both routes
        // have no GET /models, and which models an account may call depends on the account and
        // its region, so the model is only a starting point.
        (
            "bedrock",
            spec(&[
                ("label", s("Amazon Bedrock")),
                ("provider", s(providers::ANTHROPIC)),
                ("api_key_env", s("AWS_BEARER_TOKEN_BEDROCK")),
                (
                    "api_base",
                    s("https://bedrock-runtime.{region}.amazonaws.com/anthropic"),
                ),
                ("region", s("us-east-1")),
                ("model", s("global.anthropic.claude-opus-5-5")),
            ]),
        ),
        (
            "bedrock-openai",
            spec(&[
                ("label", s("Bedrock (OpenAI API)")),
                ("provider", s(providers::CHAT)),
                ("api_key_env", s("AWS_BEARER_TOKEN_BEDROCK")),
                (
                    "api_base",
                    s("https://bedrock-runtime.{region}.amazonaws.com/openai/v1"),
                ),
                ("region", s("us-east-1")),
                ("model", s("openai.gpt-oss-120b-1:0")),
            ]),
        ),
        // Azure names a model by the deployment the person made of it, so the model is asked for
        // ("deployment") and the preset's is only the name offered first. Each key variable is
        // the one its vendor's own SDK reads.
        (
            "azure",
            spec(&[
                ("label", s("Azure OpenAI")),
                ("provider", s(providers::RESPONSES)),
                ("api_key_env", s("AZURE_OPENAI_API_KEY")),
                (
                    "api_base",
                    s("https://{resource}.openai.azure.com/openai/v1"),
                ),
                ("model", s(DEFAULT_MODEL)),
                ("deployment", json!(true)),
            ]),
        ),
        (
            "azure-claude",
            spec(&[
                ("label", s("Azure Foundry Claude")),
                ("provider", s(providers::ANTHROPIC)),
                ("api_key_env", s("ANTHROPIC_FOUNDRY_API_KEY")),
                (
                    "api_base",
                    s("https://{resource}.services.ai.azure.com/anthropic"),
                ),
                ("model", s("claude-opus-5-5")),
                ("deployment", json!(true)),
            ]),
        ),
        // Vertex AI signs requests with the person's Google Cloud sign-in instead of a key
        // (auth "google"), in their project; the global location, which Google recommends for
        // its newest models, so the project is all that is asked.
        (
            "vertex",
            spec(&[
                ("label", s("Google Vertex AI")),
                ("provider", s(providers::CHAT)),
                ("auth", s("google")),
                (
                    "api_base",
                    s("https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi"),
                ),
                ("model", s("google/gemini-4-neon")),
            ]),
        ),
        (
            "vertex-claude",
            spec(&[
                ("label", s("Vertex AI Claude")),
                ("provider", s(providers::ANTHROPIC)),
                ("auth", s("google")),
                (
                    "api_base",
                    s("https://aiplatform.googleapis.com/v1/projects/{project}/locations/global"),
                ),
                ("model", s("claude-opus-5-5")),
            ]),
        ),
    ];
    entries
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
}

pub fn sessions_dir() -> PathBuf {
    auth::home().join("sessions")
}

/// config.json is there but cannot be used; the message says where and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsError(pub String);

impl std::fmt::Display for SettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for SettingsError {}

// ---- Python-value helpers (each module carries its own, as in agent.rs) -------------------------- //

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
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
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

/// Python `repr` of a JSON-shaped value, for the messages that interpolate one.
fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Number(n) => py_number(n),
        Value::String(s) => py_repr_str(s),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(py_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, item)| format!("{}: {}", py_repr_str(k), py_repr(item)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || (c as u32) == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn py_number(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    let f = n.as_f64().unwrap_or(0.0);
    if f == f.trunc() && f.abs() < 1e16 {
        format!("{f:.1}") // Python writes 2.0, not 2
    } else {
        format!("{f}")
    }
}

fn py_float(v: Option<&Value>, default: f64) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        Some(Value::Bool(b)) => f64::from(*b),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(default),
        _ => default,
    }
}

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

/// Python `f"{value:,}"` for integers.
fn py_commas(value: i64) -> String {
    let sign = if value < 0 { "-" } else { "" };
    let digits = value.unsigned_abs().to_string();
    let mut out = String::from(sign);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn uuid_hex() -> String {
    let mut seed = now().to_bits() ^ (std::process::id() as u64) << 32;
    let mut out = String::with_capacity(32);
    for _ in 0..4 {
        // xorshift64*: enough for a session id, as uuid4 was.
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        out.push_str(&format!(
            "{:08x}",
            (seed.wrapping_mul(0x2545F4914F6CDD1D) >> 32) as u32
        ));
    }
    out
}

/// Local broken-down time (time.localtime / strftime), via libc where available.
struct LocalTime {
    year: i64,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
    utc_offset_s: i64,
}

#[cfg(unix)]
fn local_time() -> LocalTime {
    // SAFETY: localtime_r writes into the caller-provided tm; tzset is implicit.
    unsafe {
        let t: i64 = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&t as *const i64 as *const _, &mut tm).is_null() {
            return utc_time();
        }
        LocalTime {
            year: i64::from(tm.tm_year) + 1900,
            month: (tm.tm_mon + 1) as u32,
            day: tm.tm_mday as u32,
            hour: tm.tm_hour as u32,
            minute: tm.tm_min as u32,
            second: tm.tm_sec as u32,
            utc_offset_s: tm.tm_gmtoff as i64,
        }
    }
}
#[cfg(not(unix))]
fn local_time() -> LocalTime {
    utc_time()
}

fn utc_time() -> LocalTime {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    LocalTime {
        year: if month <= 2 { y + 1 } else { y },
        month,
        day,
        hour: (rem / 3600) as u32,
        minute: ((rem % 3600) / 60) as u32,
        second: (rem % 60) as u32,
        utc_offset_s: 0,
    }
}

fn strftime_id(t: &LocalTime) -> String {
    format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        t.year, t.month, t.day, t.hour, t.minute, t.second
    )
}

fn strftime_created(t: &LocalTime) -> String {
    let sign = if t.utc_offset_s < 0 { '-' } else { '+' };
    let offset = t.utc_offset_s.abs();
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{}{:02}{:02}",
        t.year,
        t.month,
        t.day,
        t.hour,
        t.minute,
        t.second,
        sign,
        offset / 3600,
        (offset % 3600) / 60
    )
}

/// `json.dumps` in the shapes session.py writes: indent=1 or default separators, ensure_ascii or
/// not, exactly as each call site spells it.
fn json_dumps(v: &Value, indent1: bool, ensure_ascii: bool) -> String {
    let mut out = String::new();
    write_json_py(v, ensure_ascii, indent1.then_some(1), 0, &mut out);
    out
}

fn write_json_py(
    v: &Value,
    ensure_ascii: bool,
    indent: Option<usize>,
    level: usize,
    out: &mut String,
) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&py_number(n)),
        Value::String(s) => write_json_string_py(s, ensure_ascii, out),
        Value::Array(a) => {
            if a.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    out.push_str(&" ".repeat(ind * (level + 1)));
                } else if i > 0 {
                    out.push(' ');
                }
                write_json_py(item, ensure_ascii, indent, level + 1, out);
            }
            if let Some(ind) = indent {
                out.push('\n');
                out.push_str(&" ".repeat(ind * level));
            }
            out.push(']');
        }
        Value::Object(o) => {
            if o.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, item)) in o.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    out.push_str(&" ".repeat(ind * (level + 1)));
                } else if i > 0 {
                    out.push(' ');
                }
                write_json_string_py(k, ensure_ascii, out);
                out.push_str(": ");
                write_json_py(item, ensure_ascii, indent, level + 1, out);
            }
            if let Some(ind) = indent {
                out.push('\n');
                out.push_str(&" ".repeat(ind * level));
            }
            out.push('}');
        }
    }
}

fn write_json_string_py(s: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if !ensure_ascii || (c as u32) < 0x7f => out.push(c),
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
    }
    out.push('"');
}

fn resolve(path: &Path) -> PathBuf {
    crate::snapshots::resolve(path)
}

// ---- settings ----------------------------------------------------------------------------------- //

pub fn settings_path() -> PathBuf {
    auth::home().join("config.json")
}

/// The person's settings; {} when there is no file. A file that is not a JSON object raises
/// SettingsError, so that nothing goes on as if the settings were the defaults (and nothing
/// writes over what is in the file).
pub fn read_settings() -> Result<Map<String, Value>, SettingsError> {
    let path = settings_path();
    let text =
        match crate::osutil::read_bytes(&path) {
            Ok(bytes) => match String::from_utf8(bytes) {
                Ok(text) => text,
                Err(exc) => {
                    return Err(SettingsError(format!(
                    "{} cannot be read ('utf-8' codec can't decode byte 0x{:02x} in position {}: \
                     invalid start byte).",
                    path.display(),
                    exc.as_bytes().get(exc.utf8_error().valid_up_to()).copied().unwrap_or(0),
                    exc.utf8_error().valid_up_to()
                )))
                }
            },
            Err(exc) if exc.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
            Err(exc) => {
                return Err(SettingsError(format!(
                    "{} cannot be read ([Errno {}] {}: '{}').",
                    path.display(),
                    exc.raw_os_error().unwrap_or(0),
                    exc,
                    path.display()
                )))
            }
        };
    let data: Value = match serde_json::from_str(&text) {
        Ok(data) => data,
        Err(exc) => {
            return Err(SettingsError(format!(
                "{} is not valid JSON (line {}, column {}: {}). Fix it, or move the file away to \
                 start from the defaults.",
                path.display(),
                exc.line(),
                exc.column(),
                json_error_msg(&exc.to_string())
            )))
        }
    };
    let Value::Object(data) = data else {
        let kind = match &data {
            Value::Null => "NoneType",
            Value::Bool(_) => "bool",
            Value::Number(n) if n.is_f64() && !n.is_i64() && !n.is_u64() => "float",
            Value::Number(_) => "int",
            Value::String(_) => "str",
            Value::Array(_) => "list",
            Value::Object(_) => "dict",
        };
        return Err(SettingsError(format!(
            "{} must hold a JSON object ({{...}}), not {kind}. Fix it, or move the file away to \
             start from the defaults.",
            path.display()
        )));
    };
    if let Err(exc) = crate::compaction::validate(data.get("compaction")) {
        return Err(SettingsError(format!("{}: {exc}", path.display())));
    }
    if let Err(exc) = crate::judge::validate(data.get("judge")) {
        return Err(SettingsError(format!("{}: {exc}", path.display())));
    }
    if let Err(exc) = crate::memory::validate(data.get("memory")) {
        return Err(SettingsError(format!("{}: {exc}", path.display())));
    }
    Ok(data)
}

/// Python's `json.JSONDecodeError.msg` for the shapes serde_json reports.
fn json_error_msg(serde_msg: &str) -> String {
    let msg = serde_msg
        .split(" at line ")
        .next()
        .unwrap_or(serde_msg)
        .trim();
    match msg {
        "expected value" => "Expecting value".to_string(),
        "expected `,` or `}`" | "expected `,` or `]`" | "trailing comma" => {
            "Expecting ',' delimiter".to_string()
        }
        "expected `:`" => "Expecting ':' delimiter".to_string(),
        "key must be a string" => "Expecting property name enclosed in double quotes".to_string(),
        "trailing characters" => "Extra data".to_string(),
        "EOF while parsing a string" => "Unterminated string starting at".to_string(),
        "control character (\\u0000-\\u001F) found while parsing a string" => {
            "Invalid control character at".to_string()
        }
        other => other.to_string(),
    }
}

/// The settings, or {} when the file cannot be used: the command line refuses to start with such
/// a file (cli.main), so this only happens when it breaks while a session is open.
pub fn load_settings() -> Map<String, Value> {
    // Overview/state polls load settings several times a second; the file
    // changes rarely. Cache keyed by (path, len, mtime): any write (ours or
    // an external edit) misses and re-reads. Errors are never cached, so a
    // broken file keeps reporting through read_settings callers.
    use std::sync::Mutex;
    type Cached = (PathBuf, u64, i128, Map<String, Value>);
    static CACHE: Mutex<Option<Cached>> = Mutex::new(None);
    let path = settings_path();
    let stat = std::fs::metadata(&path).ok().and_then(|m| {
        m.modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| (m.len(), d.as_nanos() as i128))
    });
    if let Some((len, nanos)) = stat {
        if let Ok(cache) = CACHE.lock() {
            if let Some((cached_path, cached_len, cached_nanos, settings)) = &*cache {
                if *cached_path == path && *cached_len == len && *cached_nanos == nanos {
                    return settings.clone();
                }
            }
        }
    }
    let settings = read_settings().unwrap_or_default();
    if let Some((len, nanos)) = stat {
        if let Ok(mut cache) = CACHE.lock() {
            *cache = Some((path, len, nanos, settings.clone()));
        }
    }
    settings
}

/// The "gateway" setting: one service that serves GPT through the Responses API and Claude
/// through the Messages API with one key (such as LiteLLM), e.g. {"api_base":
/// "http://127.0.0.1:4000/v1", "api_key_env": "..."}. With it, the model's name picks the API,
/// for new sessions and for /model.
pub fn gateway() -> Option<Map<String, Value>> {
    let settings = load_settings();
    match settings.get("gateway") {
        Some(Value::Object(gw)) if truthy(gw.get("api_base")) => Some(gw.clone()),
        _ => None,
    }
}

/// Provider settings for *model* through the gateway: Claude models (a name containing "claude-")
/// take the Messages API at the base without /v1 (the SDK adds it), or at
/// gw["anthropic_api_base"]; Gemini models (a name containing "gemini-") Chat Completions at the
/// base, since some gateways serve them only there; the rest the Responses API. gw["accounts"]
/// (prefix -> account) goes along: the runtime pins those models to that account.
pub fn gateway_route(model: &str, gw: &Map<String, Value>) -> Map<String, Value> {
    let base = py_str(gw.get("api_base")).trim_end_matches('/').to_string();
    let route: Vec<(&str, Value)> = vec![
        (
            "api_key_env",
            gw.get("api_key_env").cloned().unwrap_or(Value::Null),
        ),
        ("auth", json!("api_key")),
        (
            "accounts",
            gw.get("accounts").cloned().unwrap_or(Value::Null),
        ),
    ];
    let mut out = Map::new();
    if model.contains("claude-") {
        out.insert("provider".into(), json!(providers::ANTHROPIC));
        for (k, v) in route {
            out.insert(k.into(), v);
        }
        let api_base = match gw.get("anthropic_api_base").filter(|v| truthy(Some(v))) {
            Some(v) => v.clone(),
            None => json!(base.strip_suffix("/v1").unwrap_or(&base)),
        };
        out.insert("api_base".into(), api_base);
    } else if model.contains("gemini-") {
        out.insert("provider".into(), json!(providers::CHAT));
        out.insert("api_base".into(), json!(base));
        for (k, v) in route {
            out.insert(k.into(), v);
        }
    } else {
        out.insert("provider".into(), json!(providers::RESPONSES));
        out.insert("api_base".into(), json!(base));
        for (k, v) in route {
            out.insert(k.into(), v);
        }
    }
    out
}

struct SettingsLock {
    _file: std::fs::File,
}

/// Serialize config.json / models.json read-modify-write across concurrent CLI and Web processes.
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
    let _ = osutil::lock_file(&file, true, true);
    Ok(SettingsLock { _file: file })
}

pub fn _atomic_write_json(path: &Path, data: &Value) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = path.with_file_name(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        &uuid_hex()[..6]
    ));
    std::fs::write(&tmp, format!("{}\n", json_dumps(data, true, false)))?;
    osutil::replace(&tmp, path)
}

/// `with session._settings_lock(): settings = read_settings(); ...; write_settings(settings)`
/// for writers outside this module (the workbench's advanced settings).
pub fn update_settings(change: impl FnOnce(&mut Map<String, Value>)) -> Result<(), String> {
    let _lock = settings_lock().map_err(|e| e.to_string())?;
    let mut data = read_settings().map_err(|e| e.0)?;
    change(&mut data);
    write_settings(&data).map_err(|e| e.to_string())
}

/// Through a temporary file, so that an interrupted write leaves the old settings.
pub fn write_settings(data: &Map<String, Value>) -> std::io::Result<()> {
    _atomic_write_json(&settings_path(), &Value::Object(data.clone()))
}

/// Keep the active profile in step with older CLI and Advanced settings writers.
pub fn sync_connection(data: &mut Map<String, Value>) {
    let Some(cid) = data.get("active_connection").filter(|v| truthy(Some(v))) else {
        return;
    };
    let cid = match cid {
        Value::String(s) => s.clone(),
        other => py_str(Some(other)),
    };
    let config: Map<String, Value> = CONNECTION_SETTINGS
        .iter()
        .filter_map(|k| data.get(*k).map(|v| (k.to_string(), v.clone())))
        .collect();
    if let Some(Value::Object(profiles)) = data.get_mut("connections") {
        if let Some(Value::Object(profile)) = profiles.get_mut(&cid) {
            profile.insert("config".into(), Value::Object(config));
        }
    }
}

/// The reasoning efforts to offer for *model* (default: the config's) at the config's service:
/// those the service publishes, [] when it cannot be set, and every level but "none" when
/// nothing is known (a gateway, say).
pub fn model_efforts(config: &Map<String, Value>, model: Option<&str>) -> Vec<String> {
    let default_name;
    let name = match model {
        Some(model) => model,
        None => {
            default_name = py_str(config.get("model"));
            default_name.as_str()
        }
    };
    // Validate candidate strings lazily during lookup instead of deep-cleaning
    // and allocating the entire cached effort catalog for every model row.
    let cache = models_cache();
    let found = match cache.get("efforts").and_then(Value::as_object) {
        Some(cached) => modelmetadata::efforts(
            &[cached, modelmetadata::bundled_efforts()],
            config.get("api_base"),
            name,
        ),
        None => modelmetadata::efforts(
            &[modelmetadata::bundled_efforts()],
            config.get("api_base"),
            name,
        ),
    };
    match found {
        None => modelmetadata::DEFAULT_EFFORTS
            .iter()
            .map(|s| s.to_string())
            .collect(),
        Some(found) => found,
    }
}

/// The offered level nearest to *effort*, a higher one on a tie; thinking is never turned off in
/// its place.
pub fn fit_effort(effort: &Value, efforts: &[String]) -> Value {
    if efforts.is_empty()
        || effort
            .as_str()
            .is_some_and(|e| efforts.iter().any(|x| x == e))
    {
        return effort.clone();
    }
    let levels = modelmetadata::LEVELS;
    let at = effort
        .as_str()
        .and_then(|e| levels.iter().position(|l| *l == e))
        .unwrap_or_else(|| {
            let default = default_config()
                .get("reasoning_effort")
                .and_then(Value::as_str)
                .unwrap_or("high")
                .to_string();
            levels.iter().position(|l| *l == default).unwrap_or(3)
        }) as i64;
    let choices: Vec<&String> = {
        let non_none: Vec<&String> = efforts.iter().filter(|e| *e != "none").collect();
        if non_none.is_empty() {
            efforts.iter().collect()
        } else {
            non_none
        }
    };
    let index = |e: &str| levels.iter().position(|l| *l == e).unwrap_or(0) as i64;
    choices
        .into_iter()
        .min_by_key(|e| ((index(e) - at).abs(), -index(e)))
        .map(|e| json!(e))
        .unwrap_or_else(|| effort.clone())
}

/// Only explicitly configured per-model options override connection defaults. An effort the model
/// does not take becomes the nearest one it does.
pub fn model_changes(config: &Map<String, Value>, model: &str) -> Map<String, Value> {
    // Copilot auto is a router, not the unrelated model named "auto" in a
    // shared catalog (upstream 25f2c75): no catalog window without an
    // explicit configuration.
    let routed = config.get("provider").and_then(Value::as_str) == Some(providers::COPILOT)
        && model == "auto";
    let options = config.get("model_options").filter(|v| truthy(Some(v)));
    let defaults = config
        .get("model_defaults")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut changed = Map::new();
    match options.and_then(Value::as_object) {
        None => {
            let window = match defaults.get("context_window").filter(|v| truthy(Some(v))) {
                Some(window) => window.clone(),
                None if routed => Value::Null,
                None => context_window(model, None)
                    .map(|w| json!(w))
                    .unwrap_or(Value::Null),
            };
            changed.insert("context_window".into(), window);
        }
        Some(options) => {
            for key in [
                "context_window",
                "max_output_tokens",
                "image_max_bytes",
                "request_extra",
                "service_tier",
            ] {
                changed.insert(
                    key.into(),
                    defaults.get(key).cloned().unwrap_or(Value::Null),
                );
            }
            changed.insert(
                "reasoning_effort".into(),
                defaults
                    .get("reasoning_effort")
                    .cloned()
                    .unwrap_or_else(|| {
                        default_config()
                            .get("reasoning_effort")
                            .cloned()
                            .unwrap_or(Value::Null)
                    }),
            );
            if let Some(per_model) = options.get(model).and_then(Value::as_object) {
                for (k, v) in per_model {
                    if !v.is_null() {
                        changed.insert(k.clone(), v.clone());
                    }
                }
            }
            if !routed && !truthy(changed.get("context_window")) {
                changed.insert(
                    "context_window".into(),
                    context_window(model, None)
                        .map(|w| json!(w))
                        .unwrap_or(Value::Null),
                );
            }
        }
    }
    let effort = changed.get("reasoning_effort").cloned().unwrap_or_else(|| {
        config
            .get("reasoning_effort")
            .cloned()
            .unwrap_or(Value::Null)
    });
    let mut merged = config.clone();
    for (k, v) in &changed {
        merged.insert(k.clone(), v.clone());
    }
    let fitted = fit_effort(&effort, &model_efforts(&merged, Some(model)));
    if fitted != effort {
        changed.insert("reasoning_effort".into(), fitted);
    }
    changed
}

/// Set one key. Raises SettingsError rather than replace a file it could not read.
pub fn save_setting(key: &str, value: Value) -> Result<(), String> {
    let _lock = settings_lock().map_err(|e| e.to_string())?;
    let mut data = read_settings().map_err(|e| e.0)?;
    data.insert(key.to_string(), value);
    sync_connection(&mut data);
    write_settings(&data).map_err(|e| e.to_string())
}

/// A model selected in an older connection must not overwrite a different new-session default.
pub fn save_session_setting(
    config: &Map<String, Value>,
    key: &str,
    value: Value,
) -> Result<(), String> {
    let _lock = settings_lock().map_err(|e| e.to_string())?;
    let mut data = read_settings().map_err(|e| e.0)?;
    if truthy(data.get("active_connection"))
        && config.get("connection_id") != data.get("active_connection")
    {
        return Ok(());
    }
    if config.get("gateway") != data.get("gateway") {
        return Ok(());
    }
    if !truthy(config.get("gateway"))
        && connections::identity(config).map_err(|e| e.to_string())?
            != connections::identity(&data).map_err(|e| e.to_string())?
    {
        return Ok(());
    }
    data.insert(key.to_string(), value);
    sync_connection(&mut data);
    write_settings(&data).map_err(|e| e.to_string())
}

fn place_valid(place: &str, value: &str) -> bool {
    match place {
        // [a-z]{2}(?:-[a-z]+)+-\d{1,2}
        "region" => {
            let parts: Vec<&str> = value.split('-').collect();
            parts.len() >= 3
                && parts[0].len() == 2
                && parts[0].bytes().all(|b| b.is_ascii_lowercase())
                && parts[1..parts.len() - 1]
                    .iter()
                    .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_lowercase()))
                && (1..=2).contains(&parts[parts.len() - 1].len())
                && parts[parts.len() - 1].bytes().all(|b| b.is_ascii_digit())
        }
        // [a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?
        "resource" => {
            let bytes = value.as_bytes();
            !bytes.is_empty()
                && bytes.len() <= 64
                && bytes[0].is_ascii_lowercase_or_digit()
                && (bytes.len() == 1 || bytes[bytes.len() - 1].is_ascii_lowercase_or_digit())
                && bytes
                    .iter()
                    .all(|b| b.is_ascii_lowercase_or_digit() || *b == b'-')
        }
        // [a-z][a-z0-9-]{4,28}[a-z0-9]
        "project" => {
            let bytes = value.as_bytes();
            (6..=30).contains(&bytes.len())
                && bytes[0].is_ascii_lowercase()
                && bytes[bytes.len() - 1].is_ascii_lowercase_or_digit()
                && bytes[1..bytes.len() - 1]
                    .iter()
                    .all(|b| b.is_ascii_lowercase_or_digit() || *b == b'-')
        }
        _ => false,
    }
}

trait AsciiLowerDigit {
    fn is_ascii_lowercase_or_digit(&self) -> bool;
}
impl AsciiLowerDigit for u8 {
    fn is_ascii_lowercase_or_digit(&self) -> bool {
        self.is_ascii_lowercase() || self.is_ascii_digit()
    }
}

/// The `{place}` names in an address template, in order (`re.findall(r"\{(\w+)\}", ...)`).
fn template_places(template: &str) -> Vec<String> {
    let mut places = Vec::new();
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j > start && j < bytes.len() && bytes[j] == b'}' {
                places.push(template[start..j].to_string());
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    places
}

/// What *service*'s address leaves open, each with the value offered first: a region or a project
/// from the setting the vendor's own tools read, else the preset's; nothing for a resource, whose
/// name only the person knows.
pub fn service_places(service: &str) -> Map<String, Value> {
    let preset = services()
        .get(service)
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut places = Map::new();
    for place in template_places(&py_str(preset.get("api_base"))) {
        let names: &[&str] = match place.as_str() {
            "region" => &["AWS_REGION", "AWS_DEFAULT_REGION"],
            "project" => &[
                "GOOGLE_CLOUD_PROJECT",
                "CLOUDSDK_CORE_PROJECT",
                "GCLOUD_PROJECT",
            ],
            _ => &[],
        };
        let value = names
            .iter()
            .map(|name| std::env::var(name).unwrap_or_default().trim().to_string())
            .find(|value| place_valid(&place, value))
            .unwrap_or_default();
        let offered = if value.is_empty() {
            py_str(preset.get(&place))
        } else {
            value
        };
        places.insert(place, json!(offered));
    }
    places
}

/// What is wrong with *value* for an address's *place*, in words for the person; None when
/// nothing is.
pub fn place_problem(place: &str, value: &str) -> Option<String> {
    let what = PLACES
        .iter()
        .find(|(name, _, _)| *name == place)
        .map(|(_, _, what)| *what)
        .expect("place is one of PLACES");
    if value.is_empty() {
        return Some(format!("Enter {what}."));
    }
    if place_valid(place, value) {
        None
    } else {
        Some(format!("{} is not {what}.", py_repr_str(value)))
    }
}

/// What a key service sets besides its provider: its address (with *places* filled in), the
/// variable its key is saved under and its model (*model*, an Azure deployment's name, else the
/// preset's). Nothing for the two whose provider is the service. An error when a place is
/// missing or malformed.
pub fn service_settings(
    service: &str,
    places: Option<&Map<String, Value>>,
    model: Option<&str>,
) -> Result<Map<String, Value>, String> {
    let preset = services()
        .get(service)
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if !truthy(preset.get("api_base")) {
        return Ok(Map::new());
    }
    let mut base = py_str(preset.get("api_base"));
    for (place, offered) in service_places(service) {
        let value = places
            .and_then(|p| p.get(&place))
            .filter(|v| truthy(Some(v)))
            .map(|v| py_str(Some(v)))
            .unwrap_or_else(|| py_str(Some(&offered)))
            .trim()
            .to_string();
        if let Some(problem) = place_problem(&place, &value) {
            return Err(problem);
        }
        base = base.replace(&format!("{{{place}}}"), &value);
    }
    let mut out = Map::new();
    out.insert("api_base".into(), json!(base));
    for key in ["api_key_env", "model", "auth"] {
        if let Some(value) = preset.get(key) {
            out.insert(key.into(), value.clone());
        }
    }
    if let Some(model) = model.filter(|m| !m.is_empty()) {
        out.insert("model".into(), json!(model));
    }
    Ok(out)
}

/// The preset an address belongs to, in whichever region it names; None for an address of the
/// person's own.
pub fn service_of(provider: &str, api_base: &str) -> Option<String> {
    let base = api_base.trim_end_matches('/');
    for (name, spec) in services() {
        let spec = spec.as_object()?;
        if spec.get("provider").and_then(Value::as_str) != Some(provider) {
            continue;
        }
        let own = match spec.get("api_base").filter(|v| truthy(Some(v))) {
            Some(v) => py_str(Some(v)),
            None => providers::get_provider(Some(provider))
                .map(|p| p.api_base().to_string())
                .unwrap_or_default(),
        };
        if template_matches(own.trim_end_matches('/'), base) {
            return Some(name);
        }
    }
    None
}

/// `re.fullmatch` of a template whose `{place}` holes take the place's pattern.
fn template_matches(template: &str, value: &str) -> bool {
    fn go(template: &str, value: &str) -> bool {
        let Some(open) = template.find('{') else {
            return template == value;
        };
        let Some(close) = template[open..].find('}') else {
            return template == value;
        };
        let place = &template[open + 1..open + close];
        if !PLACES.iter().any(|(name, _, _)| *name == place) {
            return template == value;
        }
        let (head, rest) = (&template[..open], &template[open + close + 1..]);
        let Some(after_head) = value.strip_prefix(head) else {
            return false;
        };
        // The hole takes as much as its pattern allows while the rest still matches.
        for end in 0..=after_head.len() {
            if !after_head.is_char_boundary(end) {
                continue;
            }
            if place_valid(place, &after_head[..end]) && go(rest, &after_head[end..]) {
                return true;
            }
        }
        false
    }
    go(template, value)
}

/// Make *name* the provider of new sessions (with optional preset keys like api_base /
/// api_key_env / model). Prior connections are retained as profiles; removed active keys are
/// returned for the CLI notice.
pub fn set_default_provider(
    name: &str,
    extra: Option<&Map<String, Value>>,
) -> Result<Vec<String>, String> {
    let _lock = settings_lock().map_err(|e| e.to_string())?;
    let data = read_settings().map_err(|e| e.0)?;
    let empty = Map::new();
    let (updated, dropped) = connections::switch_provider(data, name, extra.unwrap_or(&empty))
        .map_err(|e| e.to_string())?;
    write_settings(&updated).map_err(|e| e.to_string())?;
    Ok(dropped)
}

/// Why a session with this config has nothing to sign its requests with, in words for the person.
/// None when it has, and for any service but the two public ones: a gateway or a local server
/// may need no key at all.
pub fn credentials_problem(cfg: &Map<String, Value>) -> Result<Option<String>, String> {
    let name = {
        let name = py_str(cfg.get("provider"));
        if name.is_empty() {
            providers::RESPONSES.to_string()
        } else {
            name
        }
    };
    let prov = providers::get_provider(Some(&name))?;
    if name == providers::COPILOT {
        if !crate::copilot::available() {
            return Ok(Some(crate::copilot::INSTALL.to_string()));
        }
        return Ok(if crate::copilot::ready() {
            None
        } else {
            Some("Not signed in with GitHub Copilot. Run `freehand login copilot`.".to_string())
        });
    }
    let mode = {
        let mode = py_str(cfg.get("auth"));
        if mode.is_empty() {
            "auto".to_string()
        } else {
            mode
        }
    };
    let env = providers::key_env(cfg, prov).unwrap_or_default();
    if mode == "google" {
        return Ok(auth::google_problem());
    }
    if mode == "none" || name == providers::CHAT {
        return Ok(None);
    }
    let configured = match cfg.get("api_base").filter(|v| truthy(Some(v))) {
        Some(v) => py_str(Some(v)),
        None => prov.api_base().to_string(),
    };
    if configured.trim_end_matches('/') != prov.api_base().trim_end_matches('/') {
        return Ok(None);
    }
    if name == providers::RESPONSES
        && (mode == "auto" || mode == "chatgpt")
        && auth::Store::new(None).has_login()
    {
        return Ok(None); // (only OpenAI's own address gets the sign-in: agent.plan_signs)
    }
    if (mode == "auto" || mode == "api_key") && providers::api_key(Some(&env)).is_some() {
        return Ok(None);
    }
    if name == providers::ANTHROPIC {
        return Ok(Some(format!(
            "No Anthropic API key. Save one with `freehand login anthropic`, or set {env}.\n\
             (Claude subscriptions cannot be used; Claude models need an API key.)"
        )));
    }
    if mode == "chatgpt" {
        return Ok(Some(
            "Not signed in with ChatGPT. Run `freehand login`.".to_string(),
        ));
    }
    Ok(Some(format!(
        "Not signed in. One of these sets Freehand up:\n  \
         freehand login             sign in with ChatGPT (uses your Plus or Pro plan)\n  \
         freehand login openai      save an OpenAI API key (or set {env})\n  \
         freehand login anthropic   save an Anthropic API key and use Claude models"
    )))
}

pub fn models_cache() -> std::sync::Arc<Map<String, Value>> {
    // Read on every state poll (model_efforts); cache by file stat. Sharing the
    // parsed map with Arc avoids deep-cloning every model row per caller.
    use std::sync::{Arc, Mutex};
    type Cached = (PathBuf, u64, i128, Arc<Map<String, Value>>);
    static CACHE: Mutex<Option<Cached>> = Mutex::new(None);
    let path = auth::home().join("models.json");
    let stat = std::fs::metadata(&path).ok().and_then(|m| {
        m.modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|t| (m.len(), t.as_nanos() as i128))
    });
    if let Some((len, nanos)) = stat {
        if let Ok(cache) = CACHE.lock() {
            if let Some((cached_path, cached_len, cached_nanos, map)) = &*cache {
                if *cached_path == path && *cached_len == len && *cached_nanos == nanos {
                    return Arc::clone(map);
                }
            }
        }
    }
    let map = Arc::new(
        match crate::osutil::read_text(&path)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        {
            Some(Value::Object(map)) => map,
            _ => Map::new(),
        },
    );
    if let Some((len, nanos)) = stat {
        if let Ok(mut cache) = CACHE.lock() {
            *cache = Some((path, len, nanos, Arc::clone(&map)));
        }
    }
    map
}

/// Fetch the model list with its metadata (context windows) and cache it in
/// $FREEHAND_HOME/models.json. (Async: the HTTP fetch; Python blocked on urllib/the SDK.)
pub async fn refresh_models(
    token: &str,
    api_base: &str,
    provider: &str,
    timeout: f64,
) -> Result<Vec<Map<String, Value>>, String> {
    let models: Vec<Map<String, Value>> = if provider == providers::ANTHROPIC {
        anthropic_models(token, api_base, timeout).await?
    } else {
        let data = auth::get_json(
            &format!("{}/models", api_base.trim_end_matches('/')),
            Some(token),
            timeout,
        )
        .await
        .map_err(|fail| format!("listing models failed ({fail:?})"))?;
        let data = data.as_object().cloned().unwrap_or_default();
        match data.get("models").filter(|v| truthy(Some(v))) {
            Some(Value::Array(models)) => models
                .iter()
                .filter_map(Value::as_object)
                .cloned()
                .collect(),
            _ => data
                .get("data")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(Value::as_object)
                        .map(|m| {
                            let mut model = Map::new();
                            model
                                .insert("slug".into(), m.get("id").cloned().unwrap_or(Value::Null));
                            model.insert(
                                "display_name".into(),
                                m.get("name")
                                    .filter(|v| truthy(Some(v)))
                                    .or_else(|| m.get("display_name"))
                                    .cloned()
                                    .unwrap_or(Value::Null),
                            );
                            let window = [
                                "context_window",
                                "context_length",
                                "max_model_len",
                                "input_token_limit",
                            ]
                            .iter()
                            .find_map(|k| m.get(*k).filter(|v| truthy(Some(v))))
                            .cloned()
                            .or_else(|| {
                                m.get("top_provider")
                                    .and_then(Value::as_object)
                                    .and_then(|t| t.get("context_length"))
                                    .cloned()
                            })
                            .unwrap_or(Value::Null);
                            model.insert("context_window".into(), window);
                            model
                        })
                        .collect()
                })
                .unwrap_or_default(),
        }
    };
    let _lock = settings_lock().map_err(|e| e.to_string())?;
    let previous = models_cache();
    // one cache for every provider: keep the others' entries
    let mut known = previous
        .get("models")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    for model in &models {
        let Some(slug) = model.get("slug").filter(|v| truthy(Some(v))) else {
            continue;
        };
        let slug = py_str(Some(slug));
        let mut merged = known
            .get(&slug)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for key in [
            "display_name",
            "context_window",
            "visibility",
            "input_modalities",
        ] {
            if let Some(value) = model.get(key).filter(|v| !v.is_null()) {
                merged.insert(key.into(), value.clone());
            }
        }
        known.insert(slug, Value::Object(merged));
    }
    let mut cache = Map::new();
    cache.insert("fetched".into(), json!(now()));
    cache.insert("models".into(), Value::Object(known));
    if truthy(previous.get("efforts")) {
        // synced from the catalog, which a service's list does not carry
        cache.insert("efforts".into(), previous["efforts"].clone());
    }
    _atomic_write_json(&auth::home().join("models.json"), &Value::Object(cache))
        .map_err(|e| e.to_string())?;
    Ok(models)
}

/// The Anthropic SDK's `models.list(limit=1000)` page, spelled out: one page is enough for
/// discovery; iterating the SDK pager can issue unbounded requests. (providers.rs has no
/// anthropic_client equivalent to call; the request shape is the SDK's.)
async fn anthropic_models(
    token: &str,
    api_base: &str,
    timeout: f64,
) -> Result<Vec<Map<String, Value>>, String> {
    let url = format!("{}/v1/models?limit=1000", api_base.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .user_agent(auth::USER_AGENT)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs_f64(timeout.max(0.0)))
        .build()
        .map_err(|e| e.to_string())?;
    let resp = client
        .get(&url)
        .header("x-api-key", token)
        .header("anthropic-version", "2023-06-01")
        .header("Accept", "application/json")
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let text = resp.text().await.map_err(|e| e.to_string())?;
    if status >= 300 {
        return Err(format!("listing models failed (HTTP {status}): {text}"));
    }
    let data: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    Ok(data
        .get("data")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_object)
                .map(|m| {
                    let mut model = Map::new();
                    model.insert("slug".into(), m.get("id").cloned().unwrap_or(Value::Null));
                    model.insert(
                        "display_name".into(),
                        m.get("display_name").cloned().unwrap_or(Value::Null),
                    );
                    model.insert(
                        "context_window".into(),
                        m.get("max_input_tokens").cloned().unwrap_or(Value::Null),
                    );
                    model.insert("visibility".into(), json!("list"));
                    model
                })
                .collect()
        })
        .unwrap_or_default())
}

/// Sync model context windows and per-token pricing from an external JSON catalog (default:
/// models.dev/api.json) into models.json, including output limits and capabilities. Returns the
/// number of updated model entries; returns 0 if catalog sync is disabled. (Async: the fetch.)
pub async fn sync_catalog(url: Option<&str>, timeout: f64) -> Result<usize, String> {
    let settings = load_settings();
    let target: Value = match url {
        Some(url) => json!(url),
        None => settings
            .get("model_catalog_url")
            .cloned()
            .unwrap_or_else(|| json!(DEFAULT_CATALOG_URL)),
    };
    if !truthy(Some(&target)) {
        return Ok(0);
    }
    let raw = auth::get_json(&py_str(Some(&target)), None, timeout)
        .await
        .map_err(|fail| format!("catalog sync failed ({fail:?})"))?;
    let Some(raw) = raw.as_object() else {
        return Ok(0);
    };
    let mut updates = modelmetadata::build(raw);
    let efforts = modelmetadata::build_efforts(raw);
    for prov in raw.values() {
        let Some(models) = prov
            .as_object()
            .and_then(|p| p.get("models"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        for (slug, info) in models {
            let Some(info) = info.as_object() else {
                continue;
            };
            let mut entry = Map::new();
            if truthy(info.get("name")) {
                entry.insert("display_name".into(), json!(py_str(info.get("name"))));
            }
            if let Some(cost) = info.get("cost").and_then(Value::as_object) {
                let number = |v: Option<&Value>| match v {
                    Some(Value::Number(n)) => n.as_f64(),
                    _ => None,
                };
                if let (Some(input), Some(output)) =
                    (number(cost.get("input")), number(cost.get("output")))
                {
                    let inp = input / 1e6;
                    let out = output / 1e6;
                    let cr = number(cost.get("cache_read")).unwrap_or(0.0) / 1e6;
                    let cw = number(cost.get("cache_write"))
                        .map(|v| v / 1e6)
                        .unwrap_or(inp);
                    let mut pricing = Map::new();
                    pricing.insert("input".into(), json!(inp));
                    pricing.insert("cached_input".into(), json!(cr));
                    pricing.insert("cache_write".into(), json!(cw));
                    pricing.insert("output".into(), json!(out));
                    entry.insert("pricing".into(), Value::Object(pricing));
                }
            }
            if !entry.is_empty() {
                let bare = slug.rsplit('/').next().unwrap_or(slug);
                for key in [slug.as_str(), bare] {
                    let slot = updates
                        .entry(key.to_string())
                        .or_insert_with(|| Value::Object(Map::new()));
                    if let Value::Object(slot) = slot {
                        for (k, v) in &entry {
                            slot.insert(k.clone(), v.clone());
                        }
                    }
                    if key == bare {
                        break;
                    }
                }
            }
        }
    }
    if updates.is_empty() {
        return Ok(0);
    }
    let count = updates.len();
    let _lock = settings_lock().map_err(|e| e.to_string())?;
    let cache = models_cache();
    let mut known = cache
        .get("models")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    for (slug, entry) in updates {
        let mut merged = known
            .get(&slug)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        if let Value::Object(entry) = entry {
            for (k, v) in entry {
                merged.insert(k, v);
            }
        }
        known.insert(slug, Value::Object(merged));
    }
    let efforts_value = if !efforts.is_empty() {
        Value::Object(efforts)
    } else if truthy(cache.get("efforts")) {
        cache["efforts"].clone()
    } else {
        Value::Object(Map::new())
    };
    let mut out = Map::new();
    out.insert("fetched".into(), json!(now()));
    out.insert("catalog_synced".into(), json!(now()));
    out.insert("models".into(), Value::Object(known));
    out.insert("efforts".into(), efforts_value);
    _atomic_write_json(&auth::home().join("models.json"), &Value::Object(out))
        .map_err(|e| e.to_string())?;
    Ok(count)
}

pub fn models_stale() -> bool {
    let cache = models_cache();
    let fetched = cache.get("fetched").filter(|v| truthy(Some(v)));
    now() - py_float(fetched, 0.0) > MODELS_TTL_S
}

pub fn context_window(model: &str, cache: Option<&Map<String, Value>>) -> Option<i64> {
    let owned_cache;
    let known = match cache {
        Some(cache) => Some(cache),
        None => {
            owned_cache = models_cache();
            owned_cache.get("models").and_then(Value::as_object)
        }
    };
    context_window_in(model, known)
}

fn context_window_in(model: &str, known: Option<&Map<String, Value>>) -> Option<i64> {
    let cached = modelmetadata::clean(known.and_then(|models| models.get(model)));
    let bm = base_model(Some(&json!(model)));
    let table = |name: &str| {
        CONTEXT_WINDOWS
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| *v)
    };
    cached
        .get("context_window")
        .and_then(Value::as_i64)
        .filter(|w| *w != 0)
        .or_else(|| table(model))
        .or_else(|| table(&bm))
        .or_else(|| table(&bm.to_lowercase()))
        .or_else(|| {
            modelmetadata::lookup(model)
                .get("context_window")
                .and_then(Value::as_i64)
        })
        .or_else(|| {
            modelmetadata::lookup(&bm)
                .get("context_window")
                .and_then(Value::as_i64)
        })
}

pub fn model_metadata(model: &str, cache: Option<&Map<String, Value>>) -> Map<String, Value> {
    let owned_cache;
    let known = match cache {
        Some(cache) => Some(cache),
        None => {
            owned_cache = models_cache();
            owned_cache.get("models").and_then(Value::as_object)
        }
    };
    let mut metadata = modelmetadata::lookup(model);
    if metadata.is_empty() {
        metadata = modelmetadata::lookup(&base_model(Some(&json!(model))));
    }
    for (k, v) in modelmetadata::clean(known.and_then(|models| models.get(model))) {
        metadata.insert(k, v);
    }
    if let Some(window) = context_window_in(model, known) {
        metadata.insert("context_window".into(), json!(window));
    }
    modelmetadata::clean_map(&metadata)
}

/// Apply model/effort overrides for one resumed run without writing config.json.
///
/// A saved context window is usually an inferred value for the old model.
/// `model_changes` keeps an explicitly configured window, but otherwise derives
/// the window and supported effort from the model selected for this run.
pub fn apply_run_overrides(config: &mut Map<String, Value>, overrides: &Map<String, Value>) {
    if let Some(model) = overrides
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| !model.is_empty())
    {
        config.insert("model".into(), json!(model));
        let changes = model_changes(config, model);
        config.extend(changes);
    }
    for (key, value) in overrides {
        config.insert(key.clone(), value.clone());
    }
}

/// The config.json a session started in *cwd* now would get: the settings, the gateway's route,
/// the overrides.
pub fn new_config(
    cwd: &Path,
    interactive: bool,
    overrides: Option<&Map<String, Value>>,
) -> Result<Map<String, Value>, String> {
    let settings = load_settings();
    let mut gw = match settings.get("gateway") {
        Some(Value::Object(gw)) if truthy(gw.get("api_base")) => Some(gw.clone()),
        _ => None,
    };
    if overrides.is_some_and(|o| truthy(o.get("provider"))) {
        gw = None;
    }
    let route = gw.as_ref().map(|gw| {
        let model = overrides
            .and_then(|o| o.get("model"))
            .filter(|v| truthy(Some(v)))
            .map(|v| py_str(Some(v)))
            .or_else(|| {
                settings
                    .get("model")
                    .filter(|v| truthy(Some(v)))
                    .map(|v| py_str(Some(v)))
            })
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());
        let mut route = Map::new();
        route.insert("model".into(), json!(model.clone()));
        for (k, v) in gateway_route(&model, gw) {
            route.insert(k, v);
        }
        route
    });
    let name = route
        .as_ref()
        .and_then(|r| r.get("provider"))
        .filter(|v| truthy(Some(v)))
        .map(|v| py_str(Some(v)))
        .or_else(|| {
            overrides
                .and_then(|o| o.get("provider"))
                .filter(|v| truthy(Some(v)))
                .map(|v| py_str(Some(v)))
        })
        .or_else(|| {
            settings
                .get("provider")
                .filter(|v| truthy(Some(v)))
                .map(|v| py_str(Some(v)))
        })
        .unwrap_or_else(|| providers::RESPONSES.to_string());
    let prov = providers::get_provider(Some(&name))?;
    let default_model = DEFAULT_MODELS
        .iter()
        .find(|(k, _)| *k == name)
        .and_then(|(_, v)| *v);
    let mut config = Map::new();
    config.insert("provider".into(), json!(name.clone()));
    config.insert(
        "model".into(),
        default_model.map(|m| json!(m)).unwrap_or(Value::Null),
    );
    config.insert(
        "reasoning_effort".into(),
        default_config()
            .get("reasoning_effort")
            .cloned()
            .unwrap_or(Value::Null),
    );
    config.insert("workdir".into(), json!(cwd.to_string_lossy()));
    config.insert("auth".into(), json!("auto"));
    config.insert("api_key_env".into(), Value::Null);
    config.insert("retry_budget_s".into(), Value::Null);
    if !prov.api_base().is_empty() {
        config.insert("api_base".into(), json!(prov.api_base()));
    }
    let same = route.is_some()
        || settings
            .get("provider")
            .filter(|v| truthy(Some(v)))
            .map(|v| py_str(Some(v)))
            .unwrap_or_else(|| providers::RESPONSES.to_string())
            == name;
    for (k, v) in &settings {
        if USER_SETTINGS.contains(&k.as_str()) && (same || !PROVIDER_SETTINGS.contains(&k.as_str()))
        {
            config.insert(k.clone(), v.clone());
        }
    }
    if let Some(route) = &route {
        for (k, v) in route {
            config.insert(k.clone(), v.clone());
        }
    }
    if interactive {
        // no turn cap: the person can interrupt any time
        config.insert("max_turns".into(), Value::Null);
        config.insert("reasoning_summary".into(), json!("auto"));
        // Someone is watching: tell them what is happening unless they said no. Headless runs
        // keep the runtime's off.
        config
            .entry("progress_updates".to_string())
            .or_insert(json!(true));
    }
    config.insert(
        "gateway".into(),
        gw.clone().map(Value::Object).unwrap_or(Value::Null),
    );
    config.insert(
        "connection_id".into(),
        settings
            .get("active_connection")
            .filter(|v| truthy(Some(v)))
            .cloned()
            .unwrap_or_else(|| json!("current")),
    );
    let mut model_defaults = Map::new();
    for key in [
        "reasoning_effort",
        "context_window",
        "max_output_tokens",
        "image_max_bytes",
        "request_extra",
        "service_tier",
    ] {
        let value = match overrides.and_then(|o| o.get(key)) {
            Some(value) => value.clone(),
            None => config.get(key).cloned().unwrap_or(Value::Null),
        };
        model_defaults.insert(key.into(), value);
    }
    config.insert("model_defaults".into(), Value::Object(model_defaults));
    let model = overrides
        .and_then(|o| o.get("model"))
        .filter(|v| truthy(Some(v)))
        .map(|v| py_str(Some(v)))
        .or_else(|| {
            config
                .get("model")
                .filter(|v| truthy(Some(v)))
                .map(|v| py_str(Some(v)))
        })
        .unwrap_or_default();
    for (k, v) in model_changes(&config, &model) {
        config.insert(k, v);
    }
    if let Some(overrides) = overrides {
        for (k, v) in overrides {
            config.insert(k.clone(), v.clone());
        }
    }
    if !config.contains_key("context_window") {
        let window = match config.get("model").filter(|v| truthy(Some(v))) {
            Some(model) => context_window(&py_str(Some(model)), None)
                .map(|w| json!(w))
                .unwrap_or(Value::Null),
            None => Value::Null,
        };
        config.insert("context_window".into(), window);
    }
    let effort = config
        .get("reasoning_effort")
        .cloned()
        .unwrap_or(Value::Null);
    let fitted = fit_effort(&effort, &model_efforts(&config, None));
    config.insert("reasoning_effort".into(), fitted);
    // Last, once the address is settled: the provider's own key only goes to the provider's own
    // address.
    let provider_name = config
        .get("provider")
        .and_then(Value::as_str)
        .map(|s| s.to_string());
    let prov = providers::get_provider(provider_name.as_deref())?;
    config.insert(
        "api_key_env".into(),
        providers::key_env(&config, prov)
            .map(|env| json!(env))
            .unwrap_or(Value::Null),
    );
    Ok(config)
}

// ---- sessions on disk --------------------------------------------------------------------------- //

pub fn create(
    cwd: Option<&Path>,
    interactive: bool,
    overrides: Option<&Map<String, Value>>,
    project: bool,
    worktree: Option<&Map<String, Value>>,
    web: bool,
) -> Result<PathBuf, String> {
    let sid = format!("{}-{}", strftime_id(&local_time()), &uuid_hex()[..6]);
    let d = sessions_dir().join(&sid);
    std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
    let (cwd, project) = match cwd {
        Some(cwd) => (cwd.to_path_buf(), project),
        None => {
            // Outside the session: trashing its conversation must not remove files a branch
            // still works on.
            let cwd = resolve(&auth::home().join("workspaces").join(&sid));
            std::fs::create_dir_all(&cwd).map_err(|e| e.to_string())?;
            (cwd, false)
        }
    };
    let mut prompt = crate::agent::PROMPT_MD.to_string();
    if web {
        prompt.push_str(DISPLAY_NOTE);
    }
    if interactive {
        prompt.push_str(INTERACTIVE_NOTE);
    }
    std::fs::write(d.join("prompt.md"), prompt).map_err(|e| e.to_string())?;
    let mut config = new_config(&cwd, interactive, overrides)?;
    // Decided once, when the session starts: a folder the person has not said they trust keeps
    // its AGENTS.md and project skills out of the context, wherever the session was started from.
    // A worktree of a project (its own branch and folder) is trusted as the project's main
    // folder is.
    let trusted_in = match worktree.and_then(|w| w.get("project")) {
        Some(project) => PathBuf::from(py_str(Some(project))),
        None => cwd.clone(),
    };
    config
        .entry("project_instructions".to_string())
        .or_insert(json!(project && trust(&trusted_in) == Some(true)));
    if !project {
        config.insert("workdir".into(), json!(cwd.to_string_lossy()));
        config.insert("project_instructions".into(), json!(false));
    }
    std::fs::write(
        d.join("config.json"),
        format!("{}\n", json_dumps(&Value::Object(config), true, true)),
    )
    .map_err(|e| e.to_string())?;
    let mut info = Map::new();
    info.insert("id".into(), json!(sid));
    info.insert("cwd".into(), json!(cwd.to_string_lossy()));
    info.insert(
        "project".into(),
        if project {
            json!(cwd.to_string_lossy())
        } else {
            Value::Null
        },
    );
    info.insert("created".into(), json!(strftime_created(&local_time())));
    info.insert("interactive".into(), json!(interactive));
    if let (Some(worktree), true) = (worktree, project) {
        info.insert(
            "project".into(),
            worktree.get("project").cloned().unwrap_or(Value::Null),
        );
        let mut wt = Map::new();
        for key in ["branch", "base"] {
            wt.insert(key.into(), json!(py_str(worktree.get(key))));
        }
        info.insert("worktree".into(), Value::Object(wt));
    }
    std::fs::write(
        d.join("session.json"),
        format!("{}\n", json_dumps(&Value::Object(info), true, true)),
    )
    .map_err(|e| e.to_string())?;
    Ok(d)
}

/// The selected folder, not the working directory; older sessions were always started in a
/// project.
pub fn project_path(info: &Map<String, Value>) -> Option<Value> {
    match info.get("project") {
        Some(value) => Some(value.clone()),
        None => info.get("cwd").cloned(),
    }
}

/// (last record's time, any records) from messages.json, streamed: only the
/// last record's `time` is kept, so listing sessions does not build a value
/// tree of every message ever sent. A malformed last `time` reads as no
/// messages, as the Python float() failure did.
fn last_message_time(d: &Path) -> (f64, bool) {
    use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};

    struct RecordSeed;
    impl<'de> DeserializeSeed<'de> for RecordSeed {
        type Value = Option<Value>;
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<Option<Value>, D::Error> {
            struct RecordVisitor;
            impl<'de> Visitor<'de> for RecordVisitor {
                type Value = Option<Value>;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("a message record")
                }
                fn visit_map<A: MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> Result<Option<Value>, A::Error> {
                    let mut time = None;
                    while let Some(key) = map.next_key::<String>()? {
                        if key == "time" {
                            time = Some(map.next_value::<Value>()?);
                        } else {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                    Ok(time)
                }
                fn visit_seq<A: SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> Result<Option<Value>, A::Error> {
                    while seq.next_element::<IgnoredAny>()?.is_some() {}
                    Ok(None)
                }
                fn visit_bool<E>(self, _v: bool) -> Result<Option<Value>, E> {
                    Ok(None)
                }
                fn visit_i64<E>(self, _v: i64) -> Result<Option<Value>, E> {
                    Ok(None)
                }
                fn visit_u64<E>(self, _v: u64) -> Result<Option<Value>, E> {
                    Ok(None)
                }
                fn visit_f64<E>(self, _v: f64) -> Result<Option<Value>, E> {
                    Ok(None)
                }
                fn visit_str<E>(self, _v: &str) -> Result<Option<Value>, E> {
                    Ok(None)
                }
                fn visit_unit<E>(self) -> Result<Option<Value>, E> {
                    Ok(None)
                }
            }
            d.deserialize_any(RecordVisitor)
        }
    }

    struct RecordsSeed;
    impl<'de> DeserializeSeed<'de> for RecordsSeed {
        type Value = (Option<Value>, bool);
        fn deserialize<D: serde::Deserializer<'de>>(
            self,
            d: D,
        ) -> Result<(Option<Value>, bool), D::Error> {
            struct RecordsVisitor;
            impl<'de> Visitor<'de> for RecordsVisitor {
                type Value = (Option<Value>, bool);
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("a messages array")
                }
                fn visit_seq<A: SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> Result<(Option<Value>, bool), A::Error> {
                    let mut last = None;
                    let mut any = false;
                    while let Some(time) = seq.next_element_seed(RecordSeed)? {
                        any = true;
                        last = time;
                    }
                    Ok((last, any))
                }
            }
            d.deserialize_seq(RecordsVisitor)
        }
    }

    let Ok(file) = std::fs::File::open(d.join("messages.json")) else {
        return (0.0, false);
    };
    let mut de = serde_json::Deserializer::from_reader(std::io::BufReader::new(file));
    let Ok((time, any)) = RecordsSeed.deserialize(&mut de) else {
        return (0.0, false);
    };
    if !any {
        return (0.0, false);
    }
    match time {
        Some(t) if t.is_number() => (t.as_f64().unwrap_or(0.0), true),
        Some(Value::String(text)) if text.parse::<f64>().is_ok() => {
            // as_f64 on a string is None in the old code: asked stays 0.
            (0.0, true)
        }
        _ => (0.0, false),
    }
}

/// Session info, cached by the stats of the files it reads
/// (session.json, .state/meta.json, messages.json, transcript.json):
/// state polls and overview listings call this constantly, and any write
/// to those files changes (len, mtime) and misses.
pub fn info(d: &Path) -> Map<String, Value> {
    use std::sync::Mutex;
    type Stat = Option<(u64, i128)>;
    type Entry = ((Stat, Stat, Stat, Stat), Map<String, Value>);
    static CACHE: Mutex<Option<std::collections::HashMap<PathBuf, Entry>>> = Mutex::new(None);
    let stat = |path: &Path| -> Stat {
        std::fs::metadata(path).ok().and_then(|m| {
            m.modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|t| (m.len(), t.as_nanos() as i128))
        })
    };
    let key = (
        stat(&d.join("session.json")),
        stat(&d.join(".state").join("meta.json")),
        stat(&d.join("messages.json")),
        stat(&d.join("transcript.json")),
    );
    if let Ok(cache) = CACHE.lock() {
        if let Some((cached_key, data)) = cache.as_ref().and_then(|c| c.get(d)) {
            if *cached_key == key {
                return data.clone();
            }
        }
    }
    let data = info_uncached(d);
    if let Ok(mut cache) = CACHE.lock() {
        let cache = cache.get_or_insert_with(std::collections::HashMap::new);
        if cache.len() > 512 {
            cache.clear();
        }
        cache.insert(d.to_path_buf(), (key, data.clone()));
    }
    data
}

fn info_uncached(d: &Path) -> Map<String, Value> {
    let mut data = match crate::osutil::read_text(&d.join("session.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    {
        Some(Value::Object(map)) => map,
        _ => return Map::new(),
    };
    let meta = match crate::osutil::read_text(&d.join(".state").join("meta.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    };
    data.insert(
        "turns".into(),
        meta.get("turn").cloned().unwrap_or_else(|| json!(0)),
    );
    let mtime = |path: &Path| -> f64 {
        std::fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    };
    let updated = if !meta.is_empty() {
        mtime(&d.join(".state").join("meta.json"))
    } else {
        mtime(&d.join("session.json"))
    };
    data.insert("updated".into(), json!(updated));
    // when the person last sent a message: what lists are ordered by, so a session does not move
    // while it works
    let (asked, has_messages) = last_message_time(d);
    data.insert(
        "asked".into(),
        json!(if asked != 0.0 { asked } else { updated }),
    );
    data.insert("has_messages".into(), json!(has_messages));
    if !truthy(data.get("title")) {
        data.insert("title".into(), json!(first_user_text(d)));
    }
    data.insert("path".into(), json!(d.to_string_lossy()));
    data.insert("meta".into(), Value::Object(meta));
    data
}

/// Count a transcript's items without materializing them: the same
/// validation `load_state` uses (`{"items": [{...}, ...]}` or a bare
/// list of objects), with each item skipped, so duplicate "items" keys,
/// non-object items and invalid JSON agree with it exactly. Returns the
/// count (None when load_state would fall back to last_good) and the
/// sha256 of the bytes read.
pub(crate) fn transcript_scan(path: &Path) -> (Option<usize>, String) {
    transcript_scan_bytes(&std::fs::read(path).unwrap_or_default())
}

pub(crate) fn transcript_scan_bytes(raw: &[u8]) -> (Option<usize>, String) {
    let count = serde_json::from_slice::<ItemsCount>(raw)
        .ok()
        .and_then(|c| c.0);
    (count, crate::agent::sha_hex(raw))
}

struct ItemsCount(Option<usize>);

impl<'de> serde::Deserialize<'de> for ItemsCount {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Root;
        impl<'de> serde::de::Visitor<'de> for Root {
            type Value = ItemsCount;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a transcript object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<ItemsCount, A::Error> {
                let mut items = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "items" {
                        items = map.next_value::<ItemsValue>()?.0;
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(ItemsCount(items))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<ItemsCount, A::Error> {
                let mut n = 0;
                let mut valid = true;
                while let Some(item) = seq.next_element::<DictItem>()? {
                    valid &= item.0;
                    n += 1;
                }
                Ok(ItemsCount(valid.then_some(n)))
            }
        }
        d.deserialize_any(Root)
    }
}

struct ItemsValue(Option<usize>);

impl<'de> serde::Deserialize<'de> for ItemsValue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Value;
        impl<'de> serde::de::Visitor<'de> for Value {
            type Value = ItemsValue;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an items array")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<ItemsValue, A::Error> {
                let mut n = 0;
                let mut valid = true;
                while let Some(item) = seq.next_element::<DictItem>()? {
                    valid &= item.0;
                    n += 1;
                }
                Ok(ItemsValue(valid.then_some(n)))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<ItemsValue, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(ItemsValue(None))
            }
            fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<ItemsValue, E> {
                Ok(ItemsValue(None))
            }
            fn visit_string<E: serde::de::Error>(self, _: String) -> Result<ItemsValue, E> {
                Ok(ItemsValue(None))
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<ItemsValue, E> {
                Ok(ItemsValue(None))
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<ItemsValue, E> {
                Ok(ItemsValue(None))
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<ItemsValue, E> {
                Ok(ItemsValue(None))
            }
            fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<ItemsValue, E> {
                Ok(ItemsValue(None))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<ItemsValue, E> {
                Ok(ItemsValue(None))
            }
        }
        d.deserialize_any(Value)
    }
}

/// One transcript item, skipped: true only when it is an object.
struct DictItem(bool);

impl<'de> serde::Deserialize<'de> for DictItem {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Item;
        impl<'de> serde::de::Visitor<'de> for Item {
            type Value = DictItem;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a transcript item")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<DictItem, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(DictItem(true))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<DictItem, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(DictItem(false))
            }
            fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<DictItem, E> {
                Ok(DictItem(false))
            }
            fn visit_string<E: serde::de::Error>(self, _: String) -> Result<DictItem, E> {
                Ok(DictItem(false))
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<DictItem, E> {
                Ok(DictItem(false))
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<DictItem, E> {
                Ok(DictItem(false))
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<DictItem, E> {
                Ok(DictItem(false))
            }
            fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<DictItem, E> {
                Ok(DictItem(false))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<DictItem, E> {
                Ok(DictItem(false))
            }
        }
        d.deserialize_any(Item)
    }
}

/// Mark an agent's transcript deferred: count and hash it (from *raw*
/// when the caller already read it, else from disk), remember the count
/// as `saved_len`, and leave `items` empty. A corrupt transcript counts
/// its last_good copy and keeps an empty `transcript_sha`, as load_state
/// leaves it. When neither copy validates, nothing is deferred and the
/// error is returned: the history must not be treated as fresh.
pub(crate) fn defer_transcript(agent: &mut Agent, raw: Option<&[u8]>) -> Result<(), String> {
    let (count, sha) = match raw {
        Some(raw) => transcript_scan_bytes(raw),
        None => transcript_scan(&agent.h.join("transcript.json")),
    };
    let (saved_len, transcript_sha) = match count {
        Some(n) => (n, sha.clone()),
        None => match transcript_scan(&agent.state_dir.join("transcript.last_good.json")).0 {
            Some(n) => (n, String::new()),
            None => {
                return Err(
                    "transcript.json could not be loaded and transcript.last_good.json \
                     could not be loaded either; refusing to overwrite the existing history"
                        .to_string(),
                )
            }
        },
    };
    agent.deferred = true;
    agent.deferred_sha = sha;
    agent.transcript_sha = transcript_sha;
    agent.saved_len = saved_len;
    agent.transcript_load_error = None;
    Ok(())
}

/// Materialize a web-opened agent's deferred transcript at first real
/// use. Unchanged since open: load and repair exactly as the eager open
/// did, only later. Changed by another Freehand process (its meta names
/// the new sha): take it up as sync() does. Edited by hand: load it as
/// load_transcript_if_edited would have, note and journal included —
/// except the token estimate, which needs the never-loaded old items,
/// and the open-time repair, whose items the edit replaced.
pub(crate) fn ensure_items(agent: &mut Agent) {
    if !agent.deferred {
        return;
    }
    agent.deferred = false;
    let raw = std::fs::read(agent.h.join("transcript.json")).unwrap_or_default();
    let sha = crate::agent::sha_hex(&raw);
    if sha == agent.deferred_sha {
        if agent.load_transcript_raw(&raw).is_ok() {
            agent.repair_tool_pairs();
        }
        return;
    }
    let theirs = crate::agent::read_json(&agent.state_dir.join("meta.json"), Value::Null)
        .get("transcript_sha")
        .and_then(Value::as_str)
        .map(str::to_string);
    if theirs.as_deref() == Some(sha.as_str()) {
        let _ = agent.load_state();
        agent.context_est = None;
        return;
    }
    let before = agent.saved_len;
    let parsed = crate::agent::transcript_items(&raw);
    match parsed {
        Ok(items) => {
            let new_len = items.len();
            let (_, _, images_after) = crate::agent::estimate_tokens(0, &[], &items);
            agent.items = items;
            agent.transcript_sha = sha;
            agent.transcript_load_error = None;
            agent.edited_pending = true;
            agent.meta_inc("transcript_edits", 1);
            agent.notes.push(format!(
                "[harness] loaded your edited transcript.json ({before} -> {new_len} items)."
            ));
            agent.context_est = None;
            let t0 = agent.meta.get("last_context_tokens").cloned();
            let fields = json!({
                "when": "between turns", "items_before": before, "items_after": new_len,
                "tail": 0, "bytes_before": agent.saved_bytes, "bytes_after": raw.len(),
                "tokens_before": t0.filter(|v| truthy(Some(v))).unwrap_or(Value::Null),
                "tokens_after_est": Value::Null, "images_before": 0,
                "images_after": images_after, "viewed": Value::Null
            });
            if let Value::Object(fields) = fields.clone() {
                agent.journal("transcript_edit", fields);
            }
            agent.observe("transcript_edit", fields);
        }
        Err(exc) => {
            agent.notes.push(format!(
                "[harness] transcript.json was edited but could not be loaded ({exc}); the previous transcript is used."
            ));
            // The previous items were never loaded; last_good is the kept
            // copy. If it cannot load either, the error is recorded and
            // saves refuse to overwrite the edited file.
            let _ = agent.load_transcript_raw(&raw);
            agent.transcript_sha = sha;
        }
    }
}

/// Read transcript.json whether wrapped in {"items": [...]} or edited as a bare list.
fn transcript_items(d: &Path) -> Vec<Map<String, Value>> {
    let Ok(text) = crate::osutil::read_text(&d.join("transcript.json")) else {
        return Vec::new();
    };
    let Ok(data) = serde_json::from_str::<Value>(&text) else {
        return Vec::new();
    };
    // Consume the parsed tree instead of cloning the items array out of it:
    // on a large transcript the clone doubles peak memory for nothing.
    let items = match data {
        Value::Object(mut map) => map.remove("items").unwrap_or(Value::Null),
        other => other,
    };
    match items {
        Value::Array(items) => items
            .into_iter()
            .filter_map(|item| match item {
                Value::Object(map) => Some(map),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// How many items transcript.json holds, counted by streaming: callers that
/// only need the count (a busy session's state) must not build the whole
/// item tree of a large transcript.
pub fn transcript_items_len(d: &Path) -> usize {
    use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};

    fn count_seq<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<usize, A::Error> {
        let mut n = 0;
        while seq.next_element::<IgnoredAny>()?.is_some() {
            n += 1;
        }
        Ok(n)
    }

    struct CountSeed;
    impl<'de> DeserializeSeed<'de> for CountSeed {
        type Value = usize;
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<usize, D::Error> {
            struct CountVisitor;
            impl<'de> Visitor<'de> for CountVisitor {
                type Value = usize;
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("an items array")
                }
                fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<usize, A::Error> {
                    count_seq(seq)
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<usize, A::Error> {
                    let mut n = 0;
                    while let Some(key) = map.next_key::<String>()? {
                        if key == "items" {
                            n = map.next_value_seed(CountSeed)?;
                        } else {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                    Ok(n)
                }
            }
            d.deserialize_any(CountVisitor)
        }
    }

    let Ok(file) = std::fs::File::open(d.join("transcript.json")) else {
        return 0;
    };
    let mut de = serde_json::Deserializer::from_reader(std::io::BufReader::new(file));
    CountSeed.deserialize(&mut de).unwrap_or(0)
}

/// The person's first words in the session, without the context block that precedes them.
/// Streams the transcript and stops at the first user item: listing sessions
/// must not parse a whole large transcript just for an untitled one's title.
pub fn first_user_text(d: &Path) -> String {
    let Some(item) = first_user_item(d) else {
        return String::new();
    };
    let text = match item.get("content") {
        // Chat Completions keeps a message without images as a bare string, the other
        // APIs as a list of parts.
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| {
                part.as_object()
                    .and_then(|p| p.get("text"))
                    .and_then(Value::as_str)
            })
            .collect::<String>(),
        _ => String::new(),
    };
    let text = text.rsplit("</context>").next().unwrap_or("").trim();
    if text.is_empty() {
        String::new()
    } else {
        clip_title(text.lines().next().unwrap_or(""), 80)
    }
}

/// The first `role: "user"` item of transcript.json (wrapped in
/// `{"items": [...]}` or a bare list), parsed incrementally: items after it
/// are never read, so a corrupt tail past the first user message no longer
/// hides the title.
fn first_user_item(d: &Path) -> Option<Map<String, Value>> {
    use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
    use std::cell::RefCell;
    use std::rc::Rc;

    type Found = Rc<RefCell<Option<Map<String, Value>>>>;

    fn scan_seq<'de, A: SeqAccess<'de>>(found: &Found, mut seq: A) -> Result<(), A::Error> {
        while let Some(item) = seq.next_element::<Value>()? {
            if let Value::Object(map) = item {
                if map.get("role").and_then(Value::as_str) == Some("user") {
                    *found.borrow_mut() = Some(map);
                    // Abort the parse: nothing after the first user item
                    // matters for the title.
                    return Err(serde::de::Error::custom("first user item found"));
                }
            }
        }
        Ok(())
    }

    struct ItemsSeed(Found);
    impl<'de> DeserializeSeed<'de> for ItemsSeed {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            struct ItemsVisitor(Found);
            impl<'de> Visitor<'de> for ItemsVisitor {
                type Value = ();
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("an items array")
                }
                fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<(), A::Error> {
                    scan_seq(&self.0, seq)
                }
            }
            // A non-array "items" is no items, as the full parse had it.
            match d.deserialize_any(ItemsVisitor(self.0)) {
                Ok(()) => Ok(()),
                Err(e) if e.to_string().contains("first user item found") => Err(e),
                Err(_) => Ok(()),
            }
        }
    }

    struct RootSeed(Found);
    impl<'de> DeserializeSeed<'de> for RootSeed {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            struct RootVisitor(Found);
            impl<'de> Visitor<'de> for RootVisitor {
                type Value = ();
                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("a transcript")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
                    while let Some(key) = map.next_key::<String>()? {
                        if key == "items" {
                            map.next_value_seed(ItemsSeed(self.0.clone()))?;
                        } else {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                    Ok(())
                }
                fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<(), A::Error> {
                    scan_seq(&self.0, seq)
                }
            }
            d.deserialize_any(RootVisitor(self.0))
        }
    }

    let file = std::fs::File::open(d.join("transcript.json")).ok()?;
    let found: Found = Rc::new(RefCell::new(None));
    let mut de = serde_json::Deserializer::from_reader(std::io::BufReader::new(file));
    let _ = RootSeed(found.clone()).deserialize(&mut de);
    let item = found.borrow_mut().take();
    item
}

/// A first line too long to be a title, ended at a word with an ellipsis: cut mid-word, it reads
/// as a fault.
pub fn clip_title(line: &str, limit: usize) -> String {
    if line.bytes().filter(|b| b & 0xC0 != 0x80).count() <= limit {
        return line.to_string();
    }
    let end = line
        .char_indices()
        .nth(limit - 1)
        .map_or(line.len(), |(i, _)| i);
    let mut cut = line[..end].to_string();
    if let Some(space) = cut.rfind(' ') {
        // text without spaces (Chinese, a path) is cut where it is
        if cut[..space].chars().count() > limit / 2 {
            cut.truncate(space);
        }
    }
    format!("{}…", cut.trim_end_matches([' ', ',', ';', ':', '-']))
}

/// Every session the person has sent a message in, or that has run a model call; the one they
/// wrote to last first.
pub fn all_sessions() -> Vec<Map<String, Value>> {
    let root = sessions_dir();
    if !root.is_dir() {
        return Vec::new();
    }
    let mut found: Vec<Map<String, Value>> = read_dirs(&root)
        .into_iter()
        .filter(|d| d.join("session.json").exists())
        .map(|d| info(&d))
        .filter(|s| truthy(s.get("turns")) || truthy(s.get("has_messages")))
        .collect();
    found.sort_by(|a, b| {
        py_float(b.get("asked"), 0.0)
            .partial_cmp(&py_float(a.get("asked"), 0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    found
}

fn read_dirs(root: &Path) -> Vec<PathBuf> {
    match std::fs::read_dir(root) {
        Ok(read) => read
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect(),
        Err(_) => Vec::new(),
    }
}

pub fn find(prefix: &str) -> Option<PathBuf> {
    let root = sessions_dir();
    if !root.is_dir() {
        return None;
    }
    let matches: Vec<PathBuf> = read_dirs(&root)
        .into_iter()
        .filter(|d| {
            d.file_name()
                .map(|n| n.to_string_lossy().starts_with(prefix))
                .unwrap_or(false)
        })
        .collect();
    if matches.len() == 1 {
        matches.into_iter().next()
    } else {
        None
    }
}

/// A new session in *d*'s folder holding its conversation: the transcript (or *items*, the part
/// of it kept), the journal it is shown from (with a rewind of every message from number
/// *rewind_users* on), the message records (or *messages*), the images and the file snapshots;
/// titled "… (branch)". *d* is left as it is, and so are the files in the folder: both sessions
/// work on them. (/fork in the terminal, `--resume ID --fork`.)
pub fn fork(
    d: &Path,
    items: Option<Vec<Value>>,
    messages: Option<Value>,
    rewind_users: Option<i64>,
) -> Result<PathBuf, String> {
    let items =
        items.unwrap_or_else(|| transcript_items(d).into_iter().map(Value::Object).collect());
    let src = info(d);
    let cwd = match src.get("cwd").filter(|v| truthy(Some(v))) {
        Some(cwd) => PathBuf::from(py_str(Some(cwd))),
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")),
    };
    let new = create(
        Some(&cwd),
        src.get("interactive")
            .map(|v| truthy(Some(v)))
            .unwrap_or(true),
        None,
        project_path(&src).is_some_and(|p| truthy(Some(&p))),
        None,
        false,
    )?;
    for name in ["config.json", "prompt.md", "snapshots.json"] {
        if d.join(name).exists() {
            copy2(&d.join(name), &new.join(name)).map_err(|e| e.to_string())?;
        }
    }
    for name in ["images", crate::imagefiles::DIRECTORY, "snapshots.git"] {
        if d.join(name).is_dir() {
            copy_tree(&d.join(name), &new.join(name)).map_err(|e| e.to_string())?;
        }
    }
    std::fs::create_dir_all(new.join("log")).map_err(|e| e.to_string())?;
    if d.join("log").join("journal.jsonl").exists() {
        copy2(
            &d.join("log").join("journal.jsonl"),
            &new.join("log").join("journal.jsonl"),
        )
        .map_err(|e| e.to_string())?;
    }
    let mut meta = match crate::osutil::read_text(&d.join(".state").join("meta.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    };
    if let Some(rewind_users) = rewind_users {
        // what came after, taken back as a rewind takes it back
        use std::io::Write as _;
        let mut record = Map::new();
        record.insert("ts".into(), json!((now() * 1000.0).round() / 1000.0));
        record.insert(
            "turn".into(),
            meta.get("turn").cloned().unwrap_or_else(|| json!(0)),
        );
        record.insert("kind".into(), json!("rewind"));
        record.insert("users".into(), json!(rewind_users));
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(new.join("log").join("journal.jsonl"))
            .map_err(|e| e.to_string())?;
        writeln!(file, "{}", json_dumps(&Value::Object(record), false, true))
            .map_err(|e| e.to_string())?;
    }
    let messages = messages.unwrap_or_else(|| {
        crate::osutil::read_text(&d.join("messages.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .unwrap_or_else(|| json!([]))
    });
    _atomic_write_json(&new.join("messages.json"), &messages).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(new.join(".state")).map_err(|e| e.to_string())?;
    meta.insert("status".into(), json!("idle"));
    meta.insert("finish_summary".into(), Value::Null);
    _atomic_write_json(&new.join(".state").join("meta.json"), &Value::Object(meta))
        .map_err(|e| e.to_string())?;
    let mut copy = Agent::new(new.clone()); // writes the transcript with its hash and last good copy
    copy.log_to_stderr = false;
    copy.start()?;
    copy.items = items;
    copy.save_transcript(true);
    copy.save_meta();
    let title = src
        .get("title")
        .filter(|v| truthy(Some(v)))
        .map(|v| py_str(Some(v)))
        .unwrap_or_else(|| "Untitled".to_string());
    let branch_title = if title.ends_with("(branch)") {
        title.clone()
    } else {
        format!("{title} (branch)")
    };
    set_title(&new, &branch_title)?;
    Ok(new)
}

fn copy2(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::copy(from, to)?;
    if let Ok(meta) = std::fs::metadata(from) {
        let _ = std::fs::set_permissions(to, meta.permissions());
    }
    Ok(())
}

fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for item in std::fs::read_dir(from)? {
        let item = item?;
        let (src, dst) = (item.path(), to.join(item.file_name()));
        let kind = item.file_type()?;
        if kind.is_dir() && !osutil::is_link(&src) {
            copy_tree(&src, &dst)?;
        } else if kind.is_symlink() || osutil::is_link(&src) {
            #[cfg(unix)]
            {
                // Propagated, not ignored: move_path removes the source once the copy
                // reports success, so a link that could not be recreated must fail the
                // copy while the source is still there.
                let target = std::fs::read_link(&src)?;
                std::os::unix::fs::symlink(&target, &dst)?;
            }
            #[cfg(not(unix))]
            copy2(&src, &dst)?;
        } else {
            copy2(&src, &dst)?;
        }
    }
    Ok(())
}

/// Held session locks; dropping the guard releases them.
pub struct SessionLock {
    _files: Vec<std::fs::File>,
}

/// The file a turn in session *d* holds locked while it runs (see osutil::session_lock_path).
pub fn session_lock_path(d: &Path) -> PathBuf {
    osutil::session_lock_path(d, &auth::home())
}

fn file_lock(d: &Path, name: &str, shared: bool) -> Result<std::fs::File, String> {
    // Validate the session itself even when Windows keeps the locks outside the
    // directory being moved. A session that never ran has no locks yet.
    let mut lock = safepath::check_within(&sessions_dir(), &d.join(".state").join(name))
        .map_err(|e| e.to_string())?;
    if osutil::WINDOWS {
        lock = session_lock_path(d);
        if name == "checkpoint.lock" {
            lock = lock.with_extension("checkpoint.lock");
        }
        lock = safepath::check_within(&auth::home(), &lock).map_err(|e| e.to_string())?;
        if osutil::is_link(&lock) {
            return Err(format!("{} is a link", lock.display()));
        }
    }
    if let Some(parent) = lock.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let file = options.open(&lock).map_err(|e| e.to_string())?;
    if osutil::lock_file(&file, !shared, false).is_err() {
        return Err(if name == "checkpoint.lock" {
            "A file checkpoint or deletion is in progress. Try again shortly.".to_string()
        } else {
            "the model is working in that session in another Freehand; stop it there first"
                .to_string()
        });
    }
    Ok(file)
}

/// Reserve a background checkpoint: several text turns can finish before their
/// checkpoints, so this is shared and does not block the next model call.
pub fn checkpointing(d: &Path) -> Result<SessionLock, String> {
    Ok(SessionLock {
        _files: vec![file_lock(d, "checkpoint.lock", true)?],
    })
}

/// Keep the session idle, including checkpoint callbacks still writing after a text
/// reply, until its directory has moved or been removed.
pub fn locked(d: &Path) -> Result<SessionLock, String> {
    let session = file_lock(d, "session.lock", false)?;
    let checkpoint = file_lock(d, "checkpoint.lock", false)?;
    Ok(SessionLock {
        _files: vec![session, checkpoint],
    })
}

/// Take a session out of every list by moving it to trash/ under Freehand's home (as the web's
/// delete does): not deleted, so a mistake can be undone by moving it back. Refused while a turn
/// runs in it elsewhere.
pub fn trash(d: &Path) -> Result<PathBuf, String> {
    let _guard = locked(d)?;
    move_to_trash(d)
}

fn move_to_trash(d: &Path) -> Result<PathBuf, String> {
    let name = d
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut target = auth::home().join("trash").join(&name);
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    if target.exists() {
        target = target.with_file_name(format!("{name}-{}", now() as i64));
    }
    // Write the timestamp before the session becomes visible to gc.
    std::fs::File::create(d.join(TRASHED_AT)).map_err(|e| e.to_string())?;
    move_path(d, &target).map_err(|e| e.to_string())?;
    Ok(target)
}

fn move_path(from: &Path, to: &Path) -> std::io::Result<()> {
    match std::fs::rename(from, to) {
        Ok(()) => Ok(()),
        Err(_) => {
            // shutil.move across file systems: copy, then remove.
            if from.is_dir() {
                copy_tree(from, to)?;
                std::fs::remove_dir_all(from)
            } else {
                copy2(from, to)?;
                std::fs::remove_file(from)
            }
        }
    }
}

pub fn set_title(d: &Path, title: &str) -> Result<(), String> {
    let path = d.join("session.json");
    let text = crate::osutil::read_text(&path).map_err(|e| e.to_string())?;
    let mut data: Map<String, Value> = match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(map)) => map,
        Ok(_) => return Err("session.json is not a JSON object".to_string()),
        Err(e) => return Err(e.to_string()),
    };
    data.insert("title".into(), json!(title));
    _atomic_write_json(&path, &Value::Object(data)).map_err(|e| e.to_string())
}

pub const TITLE_PROMPT: &str = "You name conversations. Given the start of one, reply with a \
    title for it and nothing else: at most six words, in the language the person writes in, \
    without quotes, Markdown or a full stop. Do not call a tool.";

pub fn auto_titles() -> bool {
    load_settings()
        .get("session_titles")
        .map(|v| py_str(Some(v)))
        .unwrap_or_else(|| "auto".to_string())
        != "off"
}

/// Name a session after its first exchange, with one small call to its own model, and keep the
/// name. Nothing is done when the person named it already, or when the call fails: the first line
/// of their message stays the name. The model of the session never sees this call, and its tokens
/// are not in the session's cost. (Async: the model call.)
pub async fn auto_title(d: &Path) -> Option<String> {
    let titled = |d: &Path| -> bool {
        crate::osutil::read_text(&d.join("session.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .is_some_and(|data| truthy(data.get("title")))
    };
    if titled(d) {
        return None;
    }
    let entries: Vec<Map<String, Value>> = crate::export::timeline(d)
        .into_iter()
        .filter_map(|e| e.as_object().cloned())
        .collect();
    let asked = entries
        .iter()
        .find(|e| e.get("kind").and_then(Value::as_str) == Some("user") && !truthy(e.get("queued")))
        .map(|e| py_str(e.get("text")).trim().to_string())
        .unwrap_or_default();
    let said = entries
        .iter()
        .find(|e| e.get("kind").and_then(Value::as_str) == Some("assistant"))
        .map(|e| py_str(e.get("text")).trim().to_string())
        .unwrap_or_default();
    if asked.is_empty() {
        return None;
    }
    let mut cfg = match crate::osutil::read_text(&d.join("config.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    {
        Some(Value::Object(map)) => map,
        _ => return None,
    };
    let td = temp_dir("freehand-title-");
    let h = td.join("title");
    let outcome = async {
        std::fs::create_dir_all(&h).ok()?;
        cfg.insert("workdir".into(), json!(td.to_string_lossy()));
        cfg.insert("reasoning_effort".into(), json!("low"));
        cfg.insert("max_turns".into(), json!(1));
        cfg.insert("status_line".into(), json!(false));
        cfg.insert("progress_updates".into(), json!(false));
        std::fs::write(
            h.join("config.json"),
            json_dumps(&Value::Object(cfg), false, true),
        )
        .ok()?;
        std::fs::write(h.join("prompt.md"), TITLE_PROMPT).ok()?;
        let mut agent = Agent::new(h.clone());
        agent.log_to_stderr = false;
        agent.start().ok()?;
        let text = format!(
            "The person wrote:\n{}",
            asked.chars().take(2000).collect::<String>()
        ) + &if said.is_empty() {
            String::new()
        } else {
            format!(
                "\n\nThe reply began:\n{}",
                said.chars().take(1000).collect::<String>()
            )
        };
        agent.items = vec![provider_user(
            agent.provider,
            vec![json!({"type": "input_text", "text": text})],
        )];
        let resp = agent.call_model().await.ok()?;
        let (_, calls, reply) = provider_digest(agent.provider, &resp, false);
        Some((calls, reply))
    }
    .await;
    let _ = std::fs::remove_dir_all(&td);
    let (calls, reply) = outcome?;
    let title = clean_title(&reply);
    if title.is_empty() || !calls.is_empty() || titled(d) {
        return None; // named by the person meanwhile: theirs stays
    }
    set_title(d, &title).ok()?;
    Some(title)
}

fn provider_user(provider: providers::Provider, parts: Vec<Value>) -> Value {
    match provider {
        providers::Provider::Responses => providers::Responses::user(parts),
        providers::Provider::Chat => providers::Chat::user(&parts),
        providers::Provider::Anthropic => providers::Anthropic::user(&parts),
        providers::Provider::Copilot => providers::Copilot::user(&parts),
    }
}

fn provider_digest(
    provider: providers::Provider,
    resp: &Value,
    keep_reasoning: bool,
) -> (Vec<Value>, Vec<Value>, String) {
    match provider {
        providers::Provider::Responses => providers::Responses::digest(resp, keep_reasoning),
        providers::Provider::Chat => providers::Chat::digest(resp, keep_reasoning),
        providers::Provider::Anthropic => providers::Anthropic::digest(resp, keep_reasoning),
        providers::Provider::Copilot => providers::Copilot::digest(resp, keep_reasoning),
    }
}

fn temp_dir(prefix: &str) -> PathBuf {
    let mut seed = now().to_bits() ^ (std::process::id() as u64) << 32;
    loop {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        let dir = std::env::temp_dir().join(format!(
            "{prefix}{:08x}",
            (seed.wrapping_mul(0x2545F4914F6CDD1D) >> 32) as u32
        ));
        if std::fs::create_dir(&dir).is_ok() {
            return dir;
        }
    }
}

pub fn clean_title(reply: &str) -> String {
    let mut line = reply
        .trim()
        .lines()
        .find(|x| !x.trim().is_empty())
        .unwrap_or("")
        .to_string();
    for _ in 0..2 {
        // **Title: "x"**: the wrapping, the label, the wrapping again
        line = line
            .trim()
            .trim_start_matches('#')
            .trim()
            .trim_matches([
                '*', '_', '`', '"', '\'', '“', '”', '‘', '’', '「', '」', '『', '』',
            ])
            .trim()
            .to_string();
        line = strip_title_label(&line);
    }
    line.trim_end_matches(['.', '。', '!', '！'])
        .trim()
        .chars()
        .take(80)
        .collect()
}

/// `re.sub(r"^(title|标题)\s*[:：]\s*", "", line, flags=re.I)`.
fn strip_title_label(line: &str) -> String {
    let lower = line.to_lowercase();
    for label in ["title", "标题"] {
        if lower.starts_with(label) {
            let rest = &line[label.len()..];
            let rest = rest.trim_start();
            if let Some(rest) = rest.strip_prefix(':').or_else(|| rest.strip_prefix('：')) {
                return rest.trim_start().to_string();
            }
        }
    }
    line.to_string()
}

/// The whole session as Markdown, from its journal: every message, command, output, patch and
/// context edit, including what the model later removed from its own context.
pub fn export_markdown(d: &Path, max_output_lines: usize) -> String {
    let s = info(d);
    let meta = s
        .get("meta")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let cfg = match crate::osutil::read_text(&d.join("config.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    };
    let name = d
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut out: Vec<String> = vec![
        format!(
            "# {}",
            s.get("title")
                .filter(|v| truthy(Some(v)))
                .map(|v| py_str(Some(v)))
                .unwrap_or_else(|| name.clone())
        ),
        String::new(),
        format!(
            "Freehand session `{name}` · {} · {} {} · started {}",
            py_str_always(s.get("cwd")),
            cfg.get("provider")
                .map(|v| py_str_always(Some(v)))
                .unwrap_or_else(|| "openai-responses".to_string()),
            py_str_always(cfg.get("model")),
            py_str_always(s.get("created"))
        ),
        String::new(),
    ];
    let fence = "````";
    let mut open_console = false;
    let mut known = crate::export::LazyKnown::new(d);
    let lines: Vec<String> = std::fs::read_to_string(d.join("log").join("journal.jsonl"))
        .map(|text| text.lines().map(|l| l.to_string()).collect())
        .unwrap_or_default();
    for raw in lines {
        let Ok(ev) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let Some(ev) = ev.as_object() else {
            continue;
        };
        let kind = ev.get("kind").and_then(Value::as_str).unwrap_or("");
        if open_console
            && [
                "user",
                "assistant",
                "tool_call",
                "transcript_edit",
                "interrupt",
            ]
            .contains(&kind)
        {
            out.push(fence.to_string());
            out.push(String::new());
            open_console = false;
        }
        match kind {
            "user" if !truthy(ev.get("context_only")) => {
                let text = crate::export::user_text(&py_str(ev.get("text")));
                out.push(
                    "## You".to_string()
                        + if truthy(ev.get("queued")) {
                            " (queued while the model worked)"
                        } else {
                            ""
                        },
                );
                out.push(String::new());
                out.push(text);
                out.push(String::new());
            }
            "user" => {
                out.push("## You (shared)".to_string());
                out.push(String::new());
                out.push(format!("{fence}text"));
                out.push(py_str(ev.get("text")));
                out.push(fence.to_string());
                out.push(String::new());
            }
            "assistant" if truthy(ev.get("text")) => {
                out.push("## Model".to_string());
                out.push(String::new());
                out.push(py_str(ev.get("text")));
                out.push(String::new());
            }
            "tool_call" => {
                let args = crate::export::args_lazy(&py_str(ev.get("args")), &mut known);
                match ev.get("tool").and_then(Value::as_str) {
                    Some("bash") => {
                        out.push(format!("{fence}console"));
                        out.push(format!("$ {}", py_str(args.get("command"))));
                        open_console = true;
                    }
                    Some("apply_patch") => {
                        out.push(format!("{fence}diff"));
                        out.push(py_str(args.get("patch")).trim().to_string());
                        out.push(fence.to_string());
                        out.push(String::new());
                    }
                    Some("finish") => {
                        out.push(format!("**Finished:** {}", py_str(args.get("summary"))));
                        out.push(String::new());
                    }
                    _ => {
                        out.push(format!(
                            "`{}` {}",
                            py_str_always(ev.get("tool")),
                            json_dumps(&Value::Object(args), false, true)
                        ));
                        out.push(String::new());
                    }
                }
            }
            "tool_result" if ev.get("tool").and_then(Value::as_str) == Some("bash") => {
                if !open_console {
                    out.push(format!("{fence}console"));
                }
                let text = std::fs::read(
                    ev.get("output")
                        .map(|v| py_str_always(Some(v)))
                        .unwrap_or_default(),
                )
                .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                .unwrap_or_default();
                let text = text
                    .split_once('\n')
                    .map(|(_, rest)| rest)
                    .unwrap_or("")
                    .to_string();
                let mut body: Vec<String> = text
                    .trim_end_matches('\n')
                    .lines()
                    .map(|l| l.to_string())
                    .collect();
                if body.len() > max_output_lines {
                    let half = max_output_lines / 2;
                    let elided = body.len() - max_output_lines;
                    let tail: Vec<String> = body[body.len() - half..].to_vec();
                    body.truncate(half);
                    body.push(format!("… {elided} lines …"));
                    body.extend(tail);
                }
                let status = if truthy(ev.get("killed")) {
                    "killed (timeout)".to_string()
                } else {
                    format!("exit {}", py_str_always(ev.get("exit_code")))
                };
                out.extend(body);
                out.push(format!(
                    "[{status}, {}s]",
                    py_str_always(ev.get("duration_s"))
                ));
                out.push(fence.to_string());
                out.push(String::new());
                open_console = false;
            }
            "transcript_edit" if truthy(ev.get("viewed")) => {
                let viewed = ev
                    .get("viewed")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                out.push(format!("> ◉ The model viewed {}", ui::viewed_note(&viewed)));
                out.push(String::new());
            }
            "transcript_edit" => {
                let who = if ev.get("when").and_then(Value::as_str) == Some("between turns") {
                    "You edited"
                } else {
                    "The model edited"
                };
                let mut note_data = ev.clone();
                note_data.insert(
                    "before".into(),
                    ev.get("items_before").cloned().unwrap_or(Value::Null),
                );
                note_data.insert(
                    "after".into(),
                    ev.get("items_after").cloned().unwrap_or(Value::Null),
                );
                out.push(format!(
                    "> ↺ {who} the context: {}",
                    ui::edit_note(&note_data)
                ));
                out.push(String::new());
            }
            "interrupt" => {
                out.push("> ⏹ interrupted".to_string());
                out.push(String::new());
            }
            _ => {}
        }
    }
    if open_console {
        out.push(fence.to_string());
        out.push(String::new());
    }
    if !meta.is_empty() {
        let input = py_int(meta.get("input_tokens"), 0);
        let cached = if input != 0 {
            100.0 * py_int(meta.get("cached_tokens"), 0) as f64 / input as f64
        } else {
            0.0
        };
        let cost = if meta
            .get("cost_known")
            .map(|v| truthy(Some(v)))
            .unwrap_or(true)
        {
            format!("${:.2} at API prices", py_float(meta.get("cost_usd"), 0.0))
        } else {
            "cost unknown".to_string()
        };
        out.push("---".to_string());
        out.push(String::new());
        out.push(format!(
            "{} model calls · {} tool calls · input {} tokens ({cached:.0}% cached) · output {} · {cost}",
            py_int(meta.get("model_calls"), 0),
            py_int(meta.get("tool_calls"), 0),
            py_commas(input),
            py_commas(py_int(meta.get("output_tokens"), 0))
        ));
        out.push(String::new());
    }
    out.join("\n")
}

/// Sessions started in *cwd* (the interactive ones, unless told otherwise), most recently used
/// first.
pub fn for_cwd(cwd: &Path, interactive_only: bool) -> Vec<Map<String, Value>> {
    let root = sessions_dir();
    if !root.is_dir() {
        return Vec::new();
    }
    let mut found: Vec<Map<String, Value>> = read_dirs(&root)
        .into_iter()
        .map(|d| info(&d))
        .filter(|s| {
            s.get("cwd").and_then(Value::as_str) == Some(cwd.to_string_lossy().as_ref())
                && (truthy(s.get("turns")) || truthy(s.get("has_messages")))
                && (truthy(s.get("interactive")) || !interactive_only)
        })
        .collect();
    found.sort_by(|a, b| {
        py_float(b.get("asked"), 0.0)
            .partial_cmp(&py_float(a.get("asked"), 0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    found
}

// ---- context for the first message -------------------------------------------------------------- //
// Git run by Freehand itself in a folder nobody has looked at yet: a repository's own .git/config
// can name a command (core.fsmonitor) that `git ls-files` or `git status` would run, so opening a
// folder would run code from it.
pub const GIT: [&str; 3] = ["git", "-c", "core.fsmonitor=false"];

pub fn git_root(cwd: &Path) -> Option<PathBuf> {
    let out = Command::new(GIT[0])
        .args(&GIT[1..])
        .args(["rev-parse", "--show-toplevel"])
        .current_dir(cwd)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if out.status.success() && !text.is_empty() {
        Some(PathBuf::from(text))
    } else {
        None
    }
}

/// What a trust decision is recorded for: the repository a folder is in, or the folder itself.
pub fn project_key(cwd: &Path) -> String {
    git_root(&resolve(cwd))
        .unwrap_or_else(|| resolve(cwd))
        .to_string_lossy()
        .into_owned()
}

/// True or False once the person has said whether they trust this folder (`projects` in
/// config.json), else None.
pub fn trust(cwd: &Path) -> Option<bool> {
    let settings = load_settings();
    let level = settings
        .get("projects")
        .and_then(Value::as_object)
        .and_then(|projects| projects.get(&project_key(cwd)));
    // a value edited by hand into something else is asked about again, rather than stopping every
    // session
    match level.and_then(Value::as_str) {
        Some("trusted") => Some(true),
        Some("untrusted") => Some(false),
        _ => None,
    }
}

pub fn set_trust(cwd: &Path, trusted: bool) -> Result<(), String> {
    let _lock = settings_lock().map_err(|e| e.to_string())?;
    let mut data = read_settings().map_err(|e| e.0)?;
    let mut projects = data
        .get("projects")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    projects.insert(
        project_key(cwd),
        json!(if trusted { "trusted" } else { "untrusted" }),
    );
    data.insert("projects".into(), Value::Object(projects));
    write_settings(&data).map_err(|e| e.to_string())
}

/// The instruction file names to look for in each directory, AGENTS.md first: the
/// global `instruction_fallbacks` setting in order after it. A missing setting (or a
/// value that is not a list) falls back to the default; an empty list turns fallbacks
/// off. Only plain, visible file names are accepted: no separators, `.`/`..`, hidden
/// names, backslashes, or duplicates (AGENTS.md included).
pub fn instruction_names(setting: Option<&Value>) -> Vec<String> {
    let fallbacks: Vec<Value> = match setting {
        None => INSTRUCTION_FALLBACKS
            .iter()
            .map(|name| Value::String(name.to_string()))
            .collect(),
        Some(Value::Array(items)) => items.clone(),
        Some(_) => INSTRUCTION_FALLBACKS
            .iter()
            .map(|name| Value::String(name.to_string()))
            .collect(),
    };
    let mut names = vec!["AGENTS.md".to_string()];
    for item in &fallbacks {
        let Some(name) = item.as_str() else { continue };
        if name.is_empty()
            || name.starts_with('.')
            || name.contains('\\')
            || Path::new(name).file_name().is_none_or(|file| file != name)
            || names.iter().any(|seen| seen == name)
        {
            continue;
        }
        names.push(name.to_string());
    }
    names
}

/// AGENTS.md (or the first configured fallback that exists) from the repository root
/// down to cwd, outermost first; per directory, the first that exists, never both.
pub fn project_files(cwd: &Path) -> Vec<PathBuf> {
    let cwd = resolve(cwd);
    let root = git_root(&cwd).unwrap_or_else(|| cwd.clone());
    let mut dirs = vec![cwd.clone()];
    let mut parent = cwd.parent().map(|p| p.to_path_buf());
    while let Some(dir) = parent {
        if root == dir || dir.starts_with(&root) {
            dirs.push(dir.clone());
        }
        parent = dir.parent().map(|p| p.to_path_buf());
    }
    let settings = load_settings();
    let names = instruction_names(settings.get("instruction_fallbacks"));
    let mut found = Vec::new();
    for dir in dirs.iter().rev() {
        for name in &names {
            if dir.join(name).is_file() {
                found.push(dir.join(name));
                break;
            }
        }
    }
    found
}

pub fn environment(cwd: &Path) -> String {
    let os_name = platform_os_name();
    let shell_line = if cfg!(windows) {
        let shell_path = std::env::var("COMSPEC").unwrap_or_else(|_| "cmd.exe".to_string());
        let shell = Path::new(&shell_path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "cmd.exe".to_string());
        format!(
            "shell: {shell} (commands run via {shell} /D /S /C unless config.json shell overrides)"
        )
    } else {
        let shell = Path::new(&std::env::var("SHELL").unwrap_or_else(|_| "sh".to_string()))
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "sh".to_string());
        format!("shell: {shell} (commands run in bash -lc)")
    };
    let t = local_time();
    let mut lines = vec![
        format!("cwd: {}", cwd.display()),
        format!("os: {os_name} ({})", platform_machine()),
        shell_line,
        format!("date: {:04}-{:02}-{:02}", t.year, t.month, t.day),
    ];
    if let Some(root) = git_root(cwd) {
        lines.push(format!("git repository: {}", root.display()));
    }
    lines.join("\n")
}

/// `platform.system()` / `platform.release()` / `platform.mac_ver()` as the first message spells
/// them.
fn platform_os_name() -> String {
    #[cfg(target_os = "macos")]
    {
        // platform.mac_ver()[0], from SystemVersion.plist.
        let version = std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist")
            .ok()
            .and_then(|text| {
                let key = text.find("ProductVersion")?;
                let rest = &text[key..];
                let start = rest.find("<string>")? + "<string>".len();
                let end = rest[start..].find("</string>")?;
                Some(rest[start..start + end].to_string())
            })
            .unwrap_or_default();
        format!("macOS {version}")
    }
    #[cfg(target_os = "linux")]
    {
        let release = std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .map(|text| text.trim().to_string())
            .unwrap_or_default();
        format!("Linux {release}")
    }
    #[cfg(target_os = "windows")]
    {
        "Windows ".to_string()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        format!("{} ", std::env::consts::OS)
    }
}

/// `platform.machine()`.
fn platform_machine() -> &'static str {
    match std::env::consts::ARCH {
        "x86_64" => "x86_64",
        "x86" => "i386",
        #[cfg(target_os = "macos")]
        "aarch64" => "arm64",
        "aarch64" => "aarch64",
        "arm" => "armv7l",
        other => other,
    }
}

/// The person's own instructions for every session: AGENTS.md in $FREEHAND_HOME.
pub fn user_file() -> Option<PathBuf> {
    let file = auth::home().join("AGENTS.md");
    if file.is_file() {
        Some(file)
    } else {
        None
    }
}

/// The `key: value` lines between the two `---` lines that open a SKILL.md; a value may be
/// quoted, or run over indented lines after `>` or `|`. Nothing else of YAML is read: a skill
/// needs its name and description only.
pub fn front_matter(text: &str) -> Map<String, Value> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() || lines[0].trim() != "---" {
        return Map::new();
    }
    let mut out = Map::new();
    let mut key: Option<String> = None;
    for line in &lines[1..] {
        if line.trim() == "---" {
            break;
        }
        if let Some(key) = &key {
            if line.starts_with(' ') || line.starts_with('\t') {
                let current = py_str(out.get(key));
                out.insert(
                    key.clone(),
                    json!(format!("{current} {}", line.trim()).trim()),
                );
                continue;
            }
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().is_empty() || name.trim_start().starts_with('#') {
            continue;
        }
        let name = name.trim().to_string();
        let value = value.trim();
        let value = if [">", "|", ">-", "|-"].contains(&value) {
            String::new()
        } else {
            value.trim_matches(['"', '\'']).to_string()
        };
        out.insert(name.clone(), json!(value));
        key = Some(name);
    }
    out
}

/// Shared personal skills are read-only and visible only in the default profile.
/// Custom `FREEHAND_HOME` profiles stay isolated from the user's other profile data.
fn shared_personal_skill_dir(profile: &Path, user_home: &Path) -> Option<PathBuf> {
    if resolve(profile) == resolve(&user_home.join(".freehand")) {
        Some(user_home.join(".agents").join("skills"))
    } else {
        None
    }
}

/// Where skills are looked for: the profile's own, optional shared personal skills, then (in a
/// folder they trust) the repository's and cwd's. Shared directories are never written by the
/// harness.
pub fn skill_dirs(cwd: &Path, project: bool) -> Vec<PathBuf> {
    let profile = auth::home();
    let mut dirs = vec![profile.join("skills")];
    if let Some(shared) = shared_personal_skill_dir(&profile, &auth::user_home()) {
        if !dirs.iter().any(|dir| resolve(dir) == resolve(&shared)) {
            dirs.push(shared);
        }
    }
    if project {
        let cwd = resolve(cwd);
        let root = git_root(&cwd).unwrap_or_else(|| cwd.clone());
        let mut bases = vec![root];
        if bases[0] != cwd {
            bases.push(cwd);
        }
        for base in bases {
            dirs.push(base.join(".agents").join("skills"));
            dirs.push(base.join(".freehand").join("skills"));
        }
    }
    dirs
}

/// Skills as the Agent Skills format has them: a directory with a SKILL.md that opens with a name
/// and a description. One entry per name; a later directory (the project's) replaces an earlier
/// one (the person's).
pub fn skills(cwd: &Path, project: bool) -> Vec<Map<String, Value>> {
    let mut found: Vec<(String, Map<String, Value>)> = Vec::new();
    for root in skill_dirs(cwd, project) {
        if !root.is_dir() {
            continue;
        }
        let mut files: Vec<PathBuf> = read_dirs(&root)
            .into_iter()
            .map(|dir| dir.join("SKILL.md"))
            .filter(|f| f.is_file())
            .collect();
        files.sort();
        for file in files {
            let Ok(bytes) = std::fs::read(&file) else {
                continue;
            };
            let text: String = String::from_utf8_lossy(&bytes).chars().take(8000).collect();
            let meta = front_matter(&text);
            let name = match meta.get("name").filter(|v| truthy(Some(v))) {
                Some(name) => py_str(Some(name)),
                None => file
                    .parent()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            };
            let description: String = py_str(meta.get("description"))
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(500)
                .collect();
            let mut entry = Map::new();
            entry.insert("name".into(), json!(name.clone()));
            entry.insert("description".into(), json!(description));
            entry.insert("path".into(), json!(file.to_string_lossy()));
            entry.insert(
                "model_invocation".into(),
                json!(model_invocation(
                    meta.get("disable-model-invocation").and_then(Value::as_str)
                )),
            );
            match found.iter_mut().find(|(n, _)| *n == name) {
                Some(slot) => slot.1 = entry,
                None => found.push((name, entry)),
            }
        }
    }
    found.into_iter().map(|(_, entry)| entry).collect()
}

/// Whether a skill may be offered to the model. `disable-model-invocation: true` (or yes) in a
/// SKILL.md's frontmatter keeps it out of the model's context while leaving it available to the
/// person as a slash command.
fn model_invocation(value: Option<&str>) -> bool {
    !["true", "yes", "1"].contains(&value.unwrap_or("").trim().to_lowercase().as_str())
}

/// Environment and instructions, sent once at the start of a session as part of the first
/// message: the person's own AGENTS.md, the project's, where the skills are, and which MCP
/// servers there are. *project* is False in a folder the person does not trust, whose AGENTS.md
/// and skills are then left out. Nothing is added for what is not there, so a session without
/// these files starts as it always did.
pub fn context_block(
    cwd: &Path,
    max_chars: usize,
    project: bool,
    mcp_names: Option<&[String]>,
) -> String {
    let mut parts = vec![format!(
        "<environment>\n{}\n</environment>",
        environment(cwd)
    )];
    let mut files: Vec<(PathBuf, &str)> = Vec::new();
    if let Some(mine) = user_file() {
        files.push((mine, "user_instructions"));
    }
    if project {
        for file in project_files(cwd) {
            files.push((file, "project_instructions"));
        }
    }
    for (file, tag) in files {
        let bytes = std::fs::read(&file).unwrap_or_default();
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if text.chars().count() > max_chars {
            text = format!(
                "{}\n…[truncated; full file: {}]",
                text.chars().take(max_chars).collect::<String>(),
                file.display()
            );
        }
        parts.push(format!(
            "<{tag} path=\"{}\">\n{}\n</{tag}>",
            file.display(),
            text.trim()
        ));
    }
    let listed: Vec<Map<String, Value>> = skills(cwd, project)
        .into_iter()
        .filter(|s| truthy(s.get("model_invocation")))
        .collect();
    if !listed.is_empty() {
        let rows: Vec<String> = listed
            .iter()
            .map(|s| {
                format!(
                    "- {}: {} ({})",
                    py_str(s.get("name")),
                    py_str(s.get("description")),
                    py_str(s.get("path"))
                )
            })
            .collect();
        parts.push(format!(
            "<skills>\nInstructions the person keeps for particular kinds of task, one file \
             each. Read a file when your task matches its description.\n{}\n</skills>",
            rows.join("\n")
        ));
    }
    let names: Vec<String> = match mcp_names {
        Some(names) => names.to_vec(),
        None => mcp::servers(&load_settings())
            .into_iter()
            .map(|(name, _)| name)
            .collect(),
    };
    if !names.is_empty() {
        parts.push(mcp::note(&names, &format!("{} mcp", own_command())));
    }
    format!("<context>\n{}\n</context>\n\n", parts.join("\n"))
}

/// How a command the model runs reaches this Freehand: `freehand` when that name on PATH is this
/// installation, else this program itself (the Rust binary takes no `-m`; the desktop app's
/// bundled CLI is likewise the program itself).
pub fn own_command() -> String {
    let exe = std::env::current_exe().unwrap_or_default();
    if let Some(found) = which("freehand") {
        if resolve(&found).parent() == resolve(&exe).parent() {
            return "freehand".to_string();
        }
    }
    shlex_quote(&exe.to_string_lossy())
}

fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let candidate = dir.join(format!("{name}.exe"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// `shlex.quote`.
fn shlex_quote(text: &str) -> String {
    if !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"@%_+=:,./-".contains(&b))
    {
        return text.to_string();
    }
    format!("'{}'", text.replace('\'', "'\"'\"'"))
}

/// Serializes the tests that point FREEHAND_HOME at a temp directory (this module's and
/// snapshots'), so parallel tests never see each other's home or the real ~/.freehand.
#[cfg(test)]
pub(crate) struct TestEnvGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    previous: Option<std::ffi::OsString>,
}

/// The one lock every test that mutates process env (FREEHAND_HOME above all) must hold,
/// whichever module it lives in: env is process-wide, per-module locks do not exclude
/// each other.
#[cfg(test)]
pub(crate) fn test_env_lock() -> std::sync::MutexGuard<'static, ()> {
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) fn test_env_guard(home: &Path) -> TestEnvGuard {
    let lock = test_env_lock();
    let previous = std::env::var_os("FREEHAND_HOME");
    std::env::set_var("FREEHAND_HOME", home);
    TestEnvGuard {
        _lock: lock,
        previous,
    }
}

#[cfg(test)]
impl Drop for TestEnvGuard {
    fn drop(&mut self) {
        match &self.previous {
            Some(value) => std::env::set_var("FREEHAND_HOME", value),
            None => std::env::remove_var("FREEHAND_HOME"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn temp_root(tag: &str) -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "freehand-session-test-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A test root with FREEHAND_HOME pointed at root/home for the guard's lifetime.
    fn home_root(tag: &str) -> (PathBuf, TestEnvGuard) {
        let root = temp_root(tag);
        let guard = test_env_guard(&root.join("home"));
        (root, guard)
    }

    fn saved_session(cwd: &Path, content: Value) -> PathBuf {
        let saved = create(Some(cwd), true, None, true, None, false).unwrap();
        std::fs::write(
            saved.join("messages.json"),
            "[{\"time\": 1, \"text\": \"hello\"}]",
        )
        .unwrap();
        std::fs::write(
            saved.join("transcript.json"),
            json_dumps(
                &json!({"items": [{"role": "user", "content": content}]}),
                false,
                true,
            ),
        )
        .unwrap();
        saved
    }

    #[test]
    fn copilot_auto_gets_no_catalog_window() {
        // Upstream 25f2c75: explicit limits survive, the catalog's "auto"
        // does not apply to the Copilot router, other providers keep it.
        let cfg = |v: Value| v.as_object().unwrap().clone();
        let explicit = cfg(json!({"provider": "copilot",
                                  "model_defaults": {"context_window": 4096}}));
        assert_eq!(
            model_changes(&explicit, "auto")["context_window"],
            json!(4096)
        );
        let bare = cfg(json!({"provider": "copilot"}));
        assert_eq!(model_changes(&bare, "auto")["context_window"], Value::Null);
        let with_options = cfg(json!({"provider": "copilot",
                                      "model_options": {"other": {"context_window": 1}}}));
        assert_eq!(
            model_changes(&with_options, "auto")["context_window"],
            Value::Null
        );
        let explicit_opt = cfg(json!({"provider": "copilot",
                                      "model_options": {"auto": {"context_window": 8192}}}));
        assert_eq!(
            model_changes(&explicit_opt, "auto")["context_window"],
            json!(8192)
        );
    }

    #[test]
    fn non_string_text_parts_are_ignored() {
        let (root, _guard) = home_root("title-parts");
        for bad in [json!(null), json!(42), json!(false), json!([]), json!({})] {
            for with_valid in [false, true] {
                let content = if with_valid {
                    json!([{"type": "text", "text": "Hello "},
                           {"type": "text", "text": bad},
                           {"type": "text", "text": "world\nNext line"}])
                } else {
                    json!([{"type": "text", "text": bad}])
                };
                let saved = saved_session(&root, content);
                let before = std::fs::read(saved.join("transcript.json")).unwrap();
                assert_eq!(
                    first_user_text(&saved),
                    if with_valid { "Hello world" } else { "" }
                );
                assert_eq!(
                    std::fs::read(saved.join("transcript.json")).unwrap(),
                    before
                );
            }
        }
    }

    #[test]
    fn context_only_first_message_has_no_title_and_readable_titles_are_unchanged() {
        let (root, _guard) = home_root("title-context");
        for content in [
            json!("<context>demo</context>"),
            json!("<context>demo</context> \n\t"),
            json!([{"type": "input_text", "text": "<context>demo</context>"}]),
            json!([{"type": "text", "text": "<context>demo</context>\n"},
                   {"type": "image_url", "image_url": {"url": "https://example.invalid/demo.png"}}]),
        ] {
            assert_eq!(first_user_text(&saved_session(&root, content)), "");
        }
        for (content, expected) in [
            (json!("First line\nSecond line"), "First line"),
            (
                json!("<context>demo</context>\n  你好\nSecond line"),
                "你好",
            ),
            (
                json!([{"text": "<context>demo</context>\nHello "}, null, 7, {}, {"text": "world"}]),
                "Hello world",
            ),
            (json!(" \n\t"), ""),
            (json!([]), ""),
        ] {
            assert_eq!(first_user_text(&saved_session(&root, content)), expected);
        }
    }

    #[test]
    fn edge_case_title_keeps_other_projects_listed_and_forks() {
        let (root, _guard) = home_root("title-edge");
        for (content, expected) in [
            (json!([{"text": null}]), ""),
            (
                json!([{"text": 42}, {"text": "Readable title"}]),
                "Readable title",
            ),
            (json!("<context>demo</context>"), ""),
            (json!([{"text": "<context>demo</context>\n"}]), ""),
        ] {
            let healthy_project =
                root.join(format!("healthy-{}", NEXT.fetch_add(1, Ordering::SeqCst)));
            let other_project = root.join(format!("other-{}", NEXT.fetch_add(1, Ordering::SeqCst)));
            std::fs::create_dir_all(&healthy_project).unwrap();
            std::fs::create_dir_all(&other_project).unwrap();
            let healthy = saved_session(&healthy_project, json!("Healthy"));
            let saved = saved_session(&other_project, content);
            let before = std::fs::read(saved.join("transcript.json")).unwrap();
            let rows: HashMap<String, Map<String, Value>> = all_sessions()
                .into_iter()
                .filter(|row| {
                    [healthy.file_name(), saved.file_name()]
                        .iter()
                        .any(|name| row["id"].as_str() == name.map(|n| n.to_str()).flatten())
                })
                .map(|row| (row["id"].as_str().unwrap().to_string(), row))
                .collect();
            assert_eq!(rows.len(), 2);
            assert_eq!(
                rows[healthy.file_name().unwrap().to_str().unwrap()]["title"],
                json!("Healthy")
            );
            assert_eq!(
                rows[saved.file_name().unwrap().to_str().unwrap()]["title"],
                json!(expected)
            );
            let branch = fork(&saved, None, None, None).unwrap();
            assert_ne!(branch, saved);
            assert_eq!(
                info(&branch)["title"],
                json!(format!(
                    "{} (branch)",
                    if expected.is_empty() {
                        "Untitled"
                    } else {
                        expected
                    }
                ))
            );
            assert_eq!(
                serde_json::from_str::<Value>(
                    &std::fs::read_to_string(branch.join("transcript.json")).unwrap()
                )
                .unwrap(),
                serde_json::from_slice::<Value>(&before).unwrap()
            );
            assert_eq!(
                std::fs::read(saved.join("transcript.json")).unwrap(),
                before
            );
        }
    }

    #[test]
    fn invalid_session_record_is_skipped_without_hiding_healthy_sessions() {
        let (root, _guard) = home_root("invalid-record");
        for bad in [json!(null), json!([]), json!("broken"), json!(42)] {
            let healthy = create(Some(&root), true, None, true, None, false).unwrap();
            set_title(&healthy, "Healthy").unwrap();
            std::fs::write(
                healthy.join("messages.json"),
                "[{\"time\": 1, \"text\": \"hello\"}]",
            )
            .unwrap();
            let broken =
                sessions_dir().join(format!("broken-{}", NEXT.fetch_add(1, Ordering::SeqCst)));
            std::fs::create_dir_all(&broken).unwrap();
            std::fs::write(broken.join("session.json"), json_dumps(&bad, false, true)).unwrap();
            let ids: Vec<String> = all_sessions()
                .iter()
                .filter(|item| {
                    item["id"] == json!(healthy.file_name().unwrap().to_str().unwrap())
                        || item["id"] == json!(broken.file_name().unwrap().to_str().unwrap())
                })
                .map(|item| item["id"].as_str().unwrap().to_string())
                .collect();
            assert_eq!(ids, vec![healthy.file_name().unwrap().to_str().unwrap()]);
        }
    }

    #[test]
    fn invalid_runtime_metadata_keeps_the_session_available() {
        let (root, _guard) = home_root("invalid-meta");
        for bad in [json!(null), json!([]), json!("broken"), json!(42)] {
            let saved = create(Some(&root), true, None, true, None, false).unwrap();
            set_title(&saved, "Saved").unwrap();
            std::fs::write(
                saved.join("messages.json"),
                "[{\"time\": 1, \"text\": \"hello\"}]",
            )
            .unwrap();
            std::fs::create_dir_all(saved.join(".state")).unwrap();
            std::fs::write(
                saved.join(".state").join("meta.json"),
                json_dumps(&bad, false, true),
            )
            .unwrap();
            let item = info(&saved);
            assert_eq!(item["title"], json!("Saved"));
            assert_eq!(item["meta"], json!({}));
            assert_eq!(item["has_messages"], json!(true));
        }
    }

    #[test]
    fn last_message_time_streams_and_matches_old_shapes() {
        let root = temp_root("messages-time");
        let write = |text: &str| std::fs::write(root.join("messages.json"), text).unwrap();
        write(r#"[{"time":1.5,"text":"a"},{"time":2.5,"text":"b"}]"#);
        assert_eq!(last_message_time(&root), (2.5, true));
        write(r#"[{"time":"3.5"}]"#);
        assert_eq!(last_message_time(&root), (0.0, true));
        write(r#"[{"time":"soon"}]"#);
        assert_eq!(last_message_time(&root), (0.0, false));
        write(r#"[42,{"time":4.0}]"#);
        assert_eq!(last_message_time(&root), (4.0, true));
        write("[]");
        assert_eq!(last_message_time(&root), (0.0, false));
        write("not json");
        assert_eq!(last_message_time(&root), (0.0, false));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn transcript_items_len_counts_wrapped_bare_and_broken() {
        let root = temp_root("items-len");
        std::fs::write(
            root.join("transcript.json"),
            r#"{"items":[{"role":"user"},{"role":"assistant"},3]}"#,
        )
        .unwrap();
        assert_eq!(transcript_items_len(&root), 3);
        std::fs::write(root.join("transcript.json"), r#"[{"a":1},{"b":2}]"#).unwrap();
        assert_eq!(transcript_items_len(&root), 2);
        std::fs::write(root.join("transcript.json"), "not json").unwrap();
        assert_eq!(transcript_items_len(&root), 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn first_user_text_stops_before_a_corrupt_or_huge_tail() {
        let (root, _guard) = home_root("title-stream");
        let saved = create(Some(&root), true, None, true, None, false).unwrap();
        // Valid first user item, then garbage: the streaming scan never reads it.
        std::fs::write(
            saved.join("transcript.json"),
            "{\"items\": [{\"role\": \"assistant\", \"content\": \"x\"}, \
             {\"role\": \"user\", \"content\": \"early title\"},{broken",
        )
        .unwrap();
        assert_eq!(first_user_text(&saved), "early title");
        // Bare list, non-object items skipped, first user wins even when empty.
        std::fs::write(
            saved.join("transcript.json"),
            "[1, {\"role\": \"user\", \"content\": \"<context>c</context>\"}, \
             {\"role\": \"user\", \"content\": \"later\"}]",
        )
        .unwrap();
        assert_eq!(first_user_text(&saved), "");
    }

    #[test]
    fn bare_list_and_malformed_transcripts_do_not_crash_listing_or_fork() {
        let (root, _guard) = home_root("bare-list");
        let saved = create(Some(&root), true, None, true, None, false).unwrap();
        std::fs::write(
            saved.join("messages.json"),
            "[{\"time\": 1, \"text\": \"hello\"}]",
        )
        .unwrap();
        std::fs::write(
            saved.join("transcript.json"),
            json_dumps(
                &json!([{"role": "user", "content": "hello from a bare list"}]),
                false,
                true,
            ),
        )
        .unwrap();
        assert_eq!(first_user_text(&saved), "hello from a bare list");
        let branch = fork(&saved, None, None, None).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(
                &std::fs::read_to_string(branch.join("transcript.json")).unwrap()
            )
            .unwrap(),
            json!({"items": [{"role": "user", "content": "hello from a bare list"}]})
        );
        for bad in [
            json!(null),
            json!({"items": 5}),
            json!({"items": [1]}),
            json!([{"role": "user", "content": 123}]),
        ] {
            let saved = create(Some(&root), true, None, true, None, false).unwrap();
            std::fs::write(
                saved.join("messages.json"),
                "[{\"time\": 1, \"text\": \"hello\"}]",
            )
            .unwrap();
            std::fs::write(saved.join("transcript.json"), json_dumps(&bad, false, true)).unwrap();
            assert_eq!(first_user_text(&saved), "");
            assert_eq!(info(&saved)["title"], json!(""));
            let branch = fork(&saved, None, None, None).unwrap();
            let expected = if bad.is_array() {
                json!({"items": [{"role": "user", "content": 123}]})
            } else {
                json!({"items": []})
            };
            assert_eq!(
                serde_json::from_str::<Value>(
                    &std::fs::read_to_string(branch.join("transcript.json")).unwrap()
                )
                .unwrap(),
                expected
            );
        }
    }

    #[test]
    fn settings_round_trip_and_errors() {
        let (root, _guard) = home_root("settings");
        assert_eq!(read_settings().unwrap(), Map::new());
        save_setting("model", json!("gpt-6.1-sol")).unwrap();
        save_setting("note", json!("标题")).unwrap();
        // _atomic_write_json: indent=1, ensure_ascii=False.
        assert_eq!(
            std::fs::read_to_string(settings_path()).unwrap(),
            "{\n \"model\": \"gpt-6.1-sol\",\n \"note\": \"标题\"\n}\n"
        );
        assert_eq!(load_settings()["model"], json!("gpt-6.1-sol"));
        std::fs::write(settings_path(), "[1, 2]").unwrap();
        let error = read_settings().unwrap_err();
        assert!(
            error
                .0
                .contains("must hold a JSON object ({...}), not list"),
            "{error}"
        );
        assert_eq!(load_settings(), Map::new());
        assert!(save_setting("model", json!("x")).is_err());
        std::fs::write(settings_path(), "{oops").unwrap();
        let error = read_settings().unwrap_err();
        assert!(
            error.0.contains("is not valid JSON (line 1, column 2:"),
            "{error}"
        );
        let _ = root;
    }

    #[test]
    fn sync_connection_keeps_the_active_profile_in_step() {
        let mut data: Map<String, Value> = serde_json::from_value(json!({
            "active_connection": "c1", "provider": "openai-chat", "model": "m",
            "connections": {"c1": {"name": "x", "config": {"provider": "old"}}}
        }))
        .unwrap();
        sync_connection(&mut data);
        assert_eq!(
            data["connections"]["c1"]["config"],
            json!({"provider": "openai-chat", "model": "m"})
        );
    }

    #[test]
    fn gateway_route_picks_the_api_by_model_name() {
        let gw: Map<String, Value> = serde_json::from_value(json!({
            "api_base": "http://127.0.0.1:4000/v1/", "api_key_env": "GW_KEY",
            "accounts": {"gpt-": "acct"}
        }))
        .unwrap();
        let claude = gateway_route("claude-opus-5-5", &gw);
        assert_eq!(claude["provider"], json!("anthropic"));
        assert_eq!(claude["api_base"], json!("http://127.0.0.1:4000"));
        assert_eq!(
            claude.keys().collect::<Vec<_>>(),
            ["provider", "api_key_env", "auth", "accounts", "api_base"]
        );
        let gemini = gateway_route("gemini-4-neon", &gw);
        assert_eq!(gemini["provider"], json!("openai-chat"));
        assert_eq!(gemini["api_base"], json!("http://127.0.0.1:4000/v1"));
        let gpt = gateway_route("gpt-6.1-sol", &gw);
        assert_eq!(gpt["provider"], json!("openai-responses"));
        assert_eq!(
            gpt.keys().collect::<Vec<_>>(),
            ["provider", "api_base", "api_key_env", "auth", "accounts"]
        );
    }

    #[test]
    fn service_places_settings_and_lookup() {
        let (_root, _guard) = home_root("services");
        assert_eq!(service_settings("openai", None, None).unwrap(), Map::new());
        let bedrock = service_settings("bedrock", None, None).unwrap();
        assert_eq!(
            bedrock["api_base"],
            json!("https://bedrock-runtime.us-east-1.amazonaws.com/anthropic")
        );
        let places: Map<String, Value> =
            serde_json::from_value(json!({"region": "eu-west-1"})).unwrap();
        assert_eq!(
            service_settings("bedrock", Some(&places), None).unwrap()["api_base"],
            json!("https://bedrock-runtime.eu-west-1.amazonaws.com/anthropic")
        );
        assert_eq!(
            service_settings("azure", None, None).unwrap_err(),
            "Enter a resource name like my-resource."
        );
        let places: Map<String, Value> =
            serde_json::from_value(json!({"resource": "my-resource"})).unwrap();
        let azure = service_settings("azure", Some(&places), Some("my-deployment")).unwrap();
        assert_eq!(
            azure["api_base"],
            json!("https://my-resource.openai.azure.com/openai/v1")
        );
        assert_eq!(azure["model"], json!("my-deployment"));
        assert_eq!(
            place_problem("region", "US EAST").unwrap(),
            "'US EAST' is not a region name like us-east-1."
        );
        assert_eq!(
            service_of(
                "anthropic",
                "https://bedrock-runtime.eu-west-1.amazonaws.com/anthropic"
            )
            .as_deref(),
            Some("bedrock")
        );
        assert_eq!(
            service_of("openai-responses", "https://api.openai.com/v1").as_deref(),
            Some("openai")
        );
        assert_eq!(
            service_of("openai-chat", "https://example.invalid/v1"),
            None
        );
        assert_eq!(services().len(), 23);
        // aimlapi sits right after openrouter, with its preset values.
        let services = services();
        let names: Vec<&str> = services.keys().map(String::as_str).collect();
        let at = names.iter().position(|name| *name == "openrouter").unwrap();
        assert_eq!(names[at + 1], "aimlapi");
        assert_eq!(services["aimlapi"]["label"], json!("AI/ML API"));
        assert_eq!(services["aimlapi"]["provider"], json!(providers::CHAT));
        assert_eq!(services["aimlapi"]["api_key_env"], json!("AIMLAPI_API_KEY"));
        assert_eq!(
            services["aimlapi"]["api_base"],
            json!("https://api.aimlapi.com/v1")
        );
        assert_eq!(
            services["aimlapi"]["model"],
            json!("anthropic/claude-opus-5.5")
        );
    }

    #[test]
    fn new_config_defaults_match_the_python_fixture_shape() {
        let (root, _guard) = home_root("new-config");
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        let config = new_config(&work, true, None).unwrap();
        assert_eq!(
            config.keys().collect::<Vec<_>>(),
            [
                "provider",
                "model",
                "reasoning_effort",
                "workdir",
                "auth",
                "api_key_env",
                "retry_budget_s",
                "api_base",
                "max_turns",
                "reasoning_summary",
                "progress_updates",
                "gateway",
                "connection_id",
                "model_defaults",
                "context_window"
            ]
        );
        assert_eq!(config["provider"], json!("openai-responses"));
        assert_eq!(config["model"], json!("gpt-6.1-sol"));
        assert_eq!(config["api_key_env"], json!("OPENAI_API_KEY"));
        assert_eq!(config["context_window"], json!(500000));
        // A provider override drops the gateway and takes that provider's defaults.
        save_setting(
            "gateway",
            json!({"api_base": "http://127.0.0.1:4000/v1", "api_key_env": "GW"}),
        )
        .unwrap();
        let routed = new_config(&work, true, None).unwrap();
        assert_eq!(routed["api_base"], json!("http://127.0.0.1:4000/v1"));
        assert_eq!(routed["api_key_env"], json!("GW"));
        let overrides: Map<String, Value> =
            serde_json::from_value(json!({"provider": "anthropic"})).unwrap();
        let anthropic = new_config(&work, false, Some(&overrides)).unwrap();
        assert_eq!(anthropic["model"], json!("claude-opus-5-5"));
        assert_eq!(anthropic["api_base"], json!("https://api.anthropic.com"));
        assert_eq!(anthropic["api_key_env"], json!("ANTHROPIC_API_KEY"));
        assert_eq!(anthropic["gateway"], Value::Null);
    }

    #[test]
    fn efforts_fit_and_context_windows() {
        let config: Map<String, Value> = serde_json::from_value(json!({
            "api_base": "https://api.moonshot.ai/v1", "model": "kimi-k3.1-pro"
        }))
        .unwrap();
        assert_eq!(model_efforts(&config, None), ["low", "high", "max"]);
        assert_eq!(
            fit_effort(&json!("xhigh"), &model_efforts(&config, None)),
            json!("max")
        );
        assert_eq!(
            fit_effort(&json!("none"), &["none".to_string(), "high".to_string()]),
            json!("none")
        );
        assert_eq!(fit_effort(&json!("high"), &[]), json!("high"));
        let gateway_config: Map<String, Value> =
            serde_json::from_value(json!({"api_base": "http://127.0.0.1:4000/v1", "model": "x"}))
                .unwrap();
        assert_eq!(
            model_efforts(&gateway_config, None),
            ["low", "medium", "high", "xhigh", "max"]
        );
        let cache: Map<String, Value> =
            serde_json::from_value(json!({"m": {"context_window": 12345}})).unwrap();
        assert_eq!(context_window("m", Some(&cache)), Some(12345));
        assert_eq!(
            context_window("gpt-6.1-sol", Some(&Map::new())),
            Some(500000)
        );
        assert_eq!(context_window("no-such-model-xyz", Some(&Map::new())), None);
        let metadata = model_metadata("claude-opus-4-5", Some(&Map::new()));
        assert_eq!(metadata["context_window"], json!(200000));
    }

    #[test]
    fn credentials_problem_words() {
        let (_root, _guard) = home_root("credentials");
        let cfg = |v: Value| v.as_object().cloned().unwrap();
        assert_eq!(
            credentials_problem(&cfg(json!({"provider": "openai-chat"}))).unwrap(),
            None
        );
        assert_eq!(
            credentials_problem(&cfg(json!({
                "provider": "openai-responses", "api_base": "http://127.0.0.1:4000/v1"
            })))
            .unwrap(),
            None
        );
        std::env::remove_var("ANTHROPIC_API_KEY");
        let problem = credentials_problem(&cfg(json!({"provider": "anthropic"})))
            .unwrap()
            .unwrap();
        assert!(problem.starts_with("No Anthropic API key."), "{problem}");
        let problem = credentials_problem(&cfg(json!({
            "provider": "openai-responses", "auth": "chatgpt"
        })))
        .unwrap()
        .unwrap();
        assert_eq!(problem, "Not signed in with ChatGPT. Run `freehand login`.");
    }

    #[test]
    fn create_info_find_trash_and_titles() {
        let (root, _guard) = home_root("create");
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        let d = create(Some(&work), true, None, true, None, true).unwrap();
        let prompt = std::fs::read_to_string(d.join("prompt.md")).unwrap();
        assert!(prompt.starts_with(crate::agent::PROMPT_MD));
        assert!(prompt.contains("## Displaying images"));
        assert!(prompt.ends_with(INTERACTIVE_NOTE));
        let item = info(&d);
        assert_eq!(item["cwd"], json!(work.to_string_lossy()));
        assert_eq!(item["project"], json!(work.to_string_lossy()));
        assert_eq!(project_path(&item), Some(json!(work.to_string_lossy())));
        assert_eq!(
            find(&d.file_name().unwrap().to_string_lossy()),
            Some(d.clone())
        );
        assert_eq!(find("no-such-prefix"), None);
        set_title(&d, "标题 test").unwrap();
        assert_eq!(info(&d)["title"], json!("标题 test"));
        assert!(auto_titles());
        save_setting("session_titles", json!("off")).unwrap();
        assert!(!auto_titles());
        let trashed = trash(&d).unwrap();
        assert!(!d.exists() && trashed.exists());
        assert!(trashed.join(TRASHED_AT).exists());
        // A session with no folder gets its own workspace outside the session dir.
        let own = create(None, false, None, true, None, false).unwrap();
        let item = info(&own);
        assert_eq!(item["project"], Value::Null);
        assert!(item["cwd"].as_str().unwrap().contains("workspaces"));
        assert!(Path::new(item["cwd"].as_str().unwrap()).is_dir());
    }

    #[test]
    fn clean_and_clip_titles() {
        assert_eq!(clean_title("**Title: \"Fix the bug\"**"), "Fix the bug");
        assert_eq!(clean_title("标题：修复问题。"), "修复问题");
        assert_eq!(clean_title("# Hello world!"), "Hello world");
        assert_eq!(clean_title(""), "");
        assert_eq!(clip_title("short", 80), "short");
        let long = format!("{} {}", "word ".repeat(30), "end");
        let clipped = clip_title(long.trim(), 80);
        assert!(clipped.ends_with('…') && clipped.chars().count() <= 80);
        assert_eq!(clip_title(&"你".repeat(100), 80).chars().count(), 80);
    }

    #[test]
    fn instruction_names_defaults_order_and_filtering() {
        // Missing or non-list settings fall back to the default; [] turns it off.
        assert_eq!(instruction_names(None), ["AGENTS.md", "CLAUDE.md"]);
        assert_eq!(
            instruction_names(Some(&json!("RULES.md"))),
            ["AGENTS.md", "CLAUDE.md"]
        );
        assert_eq!(instruction_names(Some(&json!([]))), ["AGENTS.md"]);
        // Fallbacks keep their order after AGENTS.md.
        assert_eq!(
            instruction_names(Some(&json!(["RULES.md", "CLAUDE.md"]))),
            ["AGENTS.md", "RULES.md", "CLAUDE.md"]
        );
        // Only plain, visible file names: no separators, ./.., hidden names,
        // backslashes, non-strings, empties, or duplicates.
        assert_eq!(
            instruction_names(Some(&json!([
                "../OUTSIDE.md",
                "sub/RULES.md",
                "/abs/OUTSIDE.md",
                "..",
                ".",
                ".hidden.md",
                "a\\b.md",
                3,
                "",
                "AGENTS.md",
                "RULES.md",
                "RULES.md"
            ]))),
            ["AGENTS.md", "RULES.md"]
        );
    }

    #[test]
    fn instruction_fallbacks_setting_turns_claude_md_off() {
        let (root, _guard) = home_root("fallbacks");
        let work = root.join("repo");
        std::fs::create_dir_all(work.join("sub")).unwrap();
        std::fs::write(work.join("CLAUDE.md"), "claude rules").unwrap();
        assert_eq!(project_files(&work), vec![work.join("CLAUDE.md")]);
        save_setting("instruction_fallbacks", json!([])).unwrap();
        assert_eq!(project_files(&work), Vec::<PathBuf>::new());
        save_setting("instruction_fallbacks", json!(["RULES.md"])).unwrap();
        std::fs::write(work.join("RULES.md"), "r").unwrap();
        assert_eq!(project_files(&work), vec![work.join("RULES.md")]);
        // AGENTS.md always wins over a fallback in the same directory.
        std::fs::write(work.join("AGENTS.md"), "a").unwrap();
        assert_eq!(project_files(&work), vec![work.join("AGENTS.md")]);
        // A bad list reaches nothing outside the directory.
        std::fs::write(root.join("OUTSIDE.md"), "x").unwrap();
        std::fs::write(work.join("sub").join(".hidden.md"), "x").unwrap();
        save_setting(
            "instruction_fallbacks",
            json!(["../OUTSIDE.md", ".hidden.md", "sub/RULES.md"]),
        )
        .unwrap();
        assert_eq!(project_files(&work.join("sub")), Vec::<PathBuf>::new());
    }

    #[test]
    fn trust_project_files_skills_and_context_block() {
        let (root, _guard) = home_root("context");
        let work = root.join("repo");
        std::fs::create_dir_all(work.join("sub")).unwrap();
        Command::new("git")
            .args(["init", "-q"])
            .current_dir(&work)
            .output()
            .unwrap();
        std::fs::write(work.join("AGENTS.md"), "Root rules.\n").unwrap();
        std::fs::write(work.join("sub").join("CLAUDE.md"), "Sub rules.\n").unwrap();
        assert_eq!(
            project_files(&work.join("sub")),
            vec![work.join("AGENTS.md"), work.join("sub").join("CLAUDE.md")]
        );
        assert_eq!(trust(&work), None);
        set_trust(&work, true).unwrap();
        assert_eq!(trust(&work.join("sub")), Some(true));
        let skill = work.join(".agents").join("skills").join("demo");
        std::fs::create_dir_all(&skill).unwrap();
        std::fs::write(
            skill.join("SKILL.md"),
            "---\nname: demo\ndescription: >\n  Does a demo\n  thing.\n---\nBody.\n",
        )
        .unwrap();
        let hidden = work.join(".freehand").join("skills").join("hidden");
        std::fs::create_dir_all(&hidden).unwrap();
        std::fs::write(
            hidden.join("SKILL.md"),
            "---\nname: hidden\ndescription: Person only.\ndisable-model-invocation: true\n---\n",
        )
        .unwrap();
        std::fs::create_dir_all(auth::home()).unwrap();
        std::fs::write(auth::home().join("AGENTS.md"), "My rules.\n").unwrap();
        let block = context_block(&work.join("sub"), 40000, true, Some(&["files".to_string()]));
        assert!(
            block.starts_with("<context>\n<environment>\ncwd: "),
            "{block}"
        );
        assert!(block.contains("<user_instructions path=\""), "{block}");
        assert!(block.contains("My rules."));
        assert!(block.contains("Root rules.") && block.contains("Sub rules."));
        assert!(block.contains("- demo: Does a demo thing. ("), "{block}");
        assert!(!block.contains("hidden"), "{block}");
        assert!(block.contains("<mcp_servers>") && block.contains("- files"));
        assert!(block.ends_with("</context>\n\n"));
        let untrusted = context_block(&work.join("sub"), 40000, false, Some(&[]));
        assert!(!untrusted.contains("Root rules."));
        assert!(untrusted.contains("My rules."));
        let truncated = context_block(&work, 5, true, Some(&[]));
        assert!(
            truncated.contains("…[truncated; full file: "),
            "{truncated}"
        );
        assert_eq!(
            front_matter("---\nname: 'x'\ndescription: \"y\"\n---\n")["name"],
            json!("x")
        );
        assert!(front_matter("no front matter").is_empty());
    }

    #[test]
    fn export_markdown_from_the_journal() {
        let (root, _guard) = home_root("export");
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        let d = create(Some(&work), true, None, true, None, false).unwrap();
        set_title(&d, "Demo").unwrap();
        std::fs::create_dir_all(d.join("log")).unwrap();
        let output = d.join("log").join("out.txt");
        std::fs::write(&output, "$ ls\nfile.txt\n").unwrap();
        let journal = [
            json!({"kind": "user", "text": "<context>x</context>\nList files"}),
            json!({"kind": "assistant", "text": "Listing."}),
            json!({"kind": "tool_call", "tool": "bash", "args": "{\"command\": \"ls\"}"}),
            json!({"kind": "tool_result", "tool": "bash", "output": output.to_string_lossy(),
                   "exit_code": 0, "duration_s": 0.5}),
            json!({"kind": "interrupt"}),
        ];
        std::fs::write(
            d.join("log").join("journal.jsonl"),
            journal
                .iter()
                .map(|ev| json_dumps(ev, false, true))
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();
        std::fs::create_dir_all(d.join(".state")).unwrap();
        std::fs::write(
            d.join(".state").join("meta.json"),
            json_dumps(
                &json!({"turn": 1, "model_calls": 2, "tool_calls": 1, "input_tokens": 1000,
                        "cached_tokens": 250, "output_tokens": 50, "cost_usd": 0.01}),
                false,
                true,
            ),
        )
        .unwrap();
        let md = export_markdown(&d, 60);
        assert!(md.starts_with("# Demo\n"), "{md}");
        assert!(md.contains("## You\n\nList files"), "{md}");
        assert!(md.contains("## Model\n\nListing."), "{md}");
        assert!(
            md.contains("````console\n$ ls\nfile.txt\n[exit 0, 0.5s]\n````"),
            "{md}"
        );
        assert!(md.contains("> ⏹ interrupted"), "{md}");
        assert!(
            md.contains("2 model calls · 1 tool calls · input 1,000 tokens (25% cached) · output 50 · $0.01 at API prices"),
            "{md}"
        );
    }

    #[test]
    fn fork_with_rewind_records_the_rewind() {
        let (root, _guard) = home_root("fork-rewind");
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        let saved = saved_session(&work, json!("hello"));
        std::fs::create_dir_all(saved.join("log")).unwrap();
        std::fs::write(
            saved.join("log").join("journal.jsonl"),
            "{\"kind\": \"user\", \"text\": \"hello\"}\n",
        )
        .unwrap();
        std::fs::create_dir_all(saved.join("image-blobs")).unwrap();
        std::fs::write(saved.join("image-blobs").join("abc"), b"blob").unwrap();
        let branch = fork(&saved, None, None, Some(0)).unwrap();
        assert_eq!(
            std::fs::read(branch.join("image-blobs").join("abc")).unwrap(),
            b"blob"
        );
        let journal = std::fs::read_to_string(branch.join("log").join("journal.jsonl")).unwrap();
        assert!(
            journal.contains("\"kind\": \"rewind\", \"users\": 0"),
            "{journal}"
        );
        assert_eq!(info(&branch)["title"], json!("hello (branch)"));
        assert_eq!(
            serde_json::from_str::<Value>(
                &std::fs::read_to_string(branch.join("messages.json")).unwrap()
            )
            .unwrap(),
            json!([{"time": 1, "text": "hello"}])
        );
    }

    #[test]
    fn python_written_session_files_are_read_and_rewritten_identically() {
        // Generated by the original session.py in a temp FREEHAND_HOME (create + set_title):
        // session.json is json.dumps(info, indent=1) (ensure_ascii), then set_title rewrites it
        // through _atomic_write_json (indent=1, ensure_ascii=False).
        let fixture =
            "{\n \"id\": \"20261215-090608-ff1238\",\n \"cwd\": \"/tmp/fh-fixture/work\",\n \
                       \"project\": \"/tmp/fh-fixture/work\",\n \
                       \"created\": \"2026-12-15T09:06:08+0000\",\n \"interactive\": true,\n \
                       \"title\": \"标题 test\"\n}\n";
        let root = temp_root("py-fixture");
        let d = root.join("20261215-090608-ff1238");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("session.json"), fixture).unwrap();
        let item = info(&d);
        assert_eq!(item["title"], json!("标题 test"));
        assert_eq!(item["cwd"], json!("/tmp/fh-fixture/work"));
        set_title(&d, "标题 test").unwrap();
        assert_eq!(
            std::fs::read_to_string(d.join("session.json")).unwrap(),
            fixture
        );
        // The config.json Python wrote for that session (field order and values).
        let config_fixture = "{\n \"provider\": \"openai-responses\",\n \"model\": \"gpt-6.1-sol\",\n \
            \"reasoning_effort\": \"high\",\n \"workdir\": \"/tmp/fh-fixture/work\",\n \
            \"auth\": \"auto\",\n \"api_key_env\": \"OPENAI_API_KEY\",\n \"retry_budget_s\": null,\n \
            \"api_base\": \"https://api.openai.com/v1\",\n \"max_turns\": null,\n \
            \"reasoning_summary\": \"auto\",\n \"progress_updates\": true,\n \"gateway\": null,\n \
            \"connection_id\": \"current\",\n \"model_defaults\": {\n  \"reasoning_effort\": \"high\",\n  \
            \"context_window\": null,\n  \"max_output_tokens\": null,\n  \"image_max_bytes\": null,\n  \
            \"request_extra\": null,\n  \"service_tier\": null\n },\n \"context_window\": 500000,\n \
            \"project_instructions\": false\n}\n";
        let parsed: Value = serde_json::from_str(config_fixture).unwrap();
        assert_eq!(
            format!("{}\n", json_dumps(&parsed, true, true)),
            config_fixture
        );
    }

    /// A one-shot HTTP server for refresh_models / sync_catalog.
    fn serve_once(body: String) -> String {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                    .as_bytes(),
                );
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn refresh_models_caches_what_the_service_lists() {
        let (_root, _guard) = home_root("refresh");
        let base = serve_once(
            json!({"data": [{"id": "m1", "name": "Model One", "context_length": 999},
                            {"id": "m2"}]})
            .to_string(),
        );
        let models = refresh_models("token", &format!("{base}/v1"), providers::RESPONSES, 5.0)
            .await
            .unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0]["slug"], json!("m1"));
        assert_eq!(models[0]["context_window"], json!(999));
        let cache = models_cache();
        assert_eq!(cache["models"]["m1"]["display_name"], json!("Model One"));
        assert!(!models_stale());
    }

    #[tokio::test]
    async fn anthropic_models_redirect_is_an_error() {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        {
            let seen = seen.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { break };
                    seen.fetch_add(1, Ordering::SeqCst);
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf);
                    let _ = stream.write_all(
                        b"HTTP/1.1 307 X\r\nLocation: /elsewhere\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            });
        }
        let err = anthropic_models("k", &format!("http://{addr}"), 5.0)
            .await
            .unwrap_err();
        assert!(err.contains("HTTP 307"), "{err}");
        assert_eq!(seen.load(Ordering::SeqCst), 1, "redirect was followed");
    }

    #[tokio::test]
    async fn sync_catalog_merges_pricing_and_efforts() {
        let (_root, _guard) = home_root("catalog");
        let catalog = json!({
            "acme": {"api": "https://api.acme.example/v1", "models": {
                "acme/m1": {"name": "M One",
                            "limit": {"context": 1000, "output": 100},
                            "cost": {"input": 2.0, "output": 4.0},
                            "reasoning_options": [{"type": "effort", "values": ["low", "high"]}]}
            }}
        });
        let base = serve_once(catalog.to_string());
        let count = sync_catalog(Some(&format!("{base}/api.json")), 5.0)
            .await
            .unwrap();
        assert!(count >= 1);
        let cache = models_cache();
        assert_eq!(cache["models"]["m1"]["context_window"], json!(1000));
        assert_eq!(cache["models"]["m1"]["display_name"], json!("M One"));
        assert_eq!(cache["models"]["m1"]["pricing"]["input"], json!(0.000002));
        assert_eq!(
            cache["efforts"]["api.acme.example"]["acme/m1"],
            json!("low high")
        );
        assert_eq!(sync_catalog(Some(""), 5.0).await.unwrap(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn copy_tree_fails_when_a_symlink_cannot_be_recreated() {
        let root = temp_root("copy-tree-symlink");
        let (from, to) = (root.join("from"), root.join("to"));
        std::fs::create_dir_all(&from).unwrap();
        std::fs::write(from.join("real.txt"), "real").unwrap();
        std::os::unix::fs::symlink("real.txt", from.join("link.txt")).unwrap();
        // A same-named file already at the destination makes symlink(2) fail.
        std::fs::create_dir_all(&to).unwrap();
        std::fs::write(to.join("link.txt"), "already here").unwrap();
        assert!(copy_tree(&from, &to).is_err());
        // The source is untouched, so move_path's remove-after-copy never runs on a
        // copy that lost the link.
        assert_eq!(
            std::fs::read_link(from.join("link.txt")).unwrap(),
            Path::new("real.txt")
        );
    }

    #[test]
    fn shared_skills_are_default_profile_only() {
        let user = PathBuf::from(r"C:\Users\tester");
        assert_eq!(
            shared_personal_skill_dir(&user.join(".freehand"), &user),
            Some(user.join(".agents").join("skills"))
        );
        assert_eq!(
            shared_personal_skill_dir(&user.join(".freehand-work"), &user),
            None
        );
    }

    #[test]
    fn resumed_model_override_uses_its_window_but_keeps_explicit_effort() {
        let mut config = Map::new();
        config.insert("provider".into(), json!("openai-responses"));
        config.insert("model".into(), json!("large"));
        config.insert("reasoning_effort".into(), json!("medium"));
        config.insert(
            "model_defaults".into(),
            json!({"context_window": null, "reasoning_effort": "medium"}),
        );
        config.insert(
            "model_options".into(),
            json!({"small": {"context_window": 272000}}),
        );
        let mut overrides = Map::new();
        overrides.insert("model".into(), json!("small"));
        apply_run_overrides(&mut config, &overrides);
        assert_eq!(config.get("model"), Some(&json!("small")));
        assert_eq!(config.get("context_window"), Some(&json!(272000)));

        overrides.insert("reasoning_effort".into(), json!("high"));
        apply_run_overrides(&mut config, &overrides);
        assert_eq!(config.get("reasoning_effort"), Some(&json!("high")));
    }

    #[test]
    fn models_cache_shares_unchanged_map_and_refreshes_on_file_change() {
        let (_root, _guard) = home_root("models-arc-cache");
        std::fs::create_dir_all(auth::home()).unwrap();
        let path = auth::home().join("models.json");
        std::fs::write(
            &path,
            r#"{"fetched": 10, "models": {"m": {"context_window": 100}}}"#,
        )
        .unwrap();
        let first = models_cache();
        let second = models_cache();
        assert!(std::sync::Arc::ptr_eq(&first, &second));
        assert_eq!(context_window("m", None), Some(100));
        std::fs::write(
            &path,
            r#"{"fetched": 11, "models": {"m": {"context_window": 200}}}"#,
        )
        .unwrap();
        let third = models_cache();
        assert!(!std::sync::Arc::ptr_eq(&first, &third));
        assert_eq!(context_window("m", None), Some(200));
    }
}
