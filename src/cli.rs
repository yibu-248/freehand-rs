//! Command line entry point: the interactive session, headless runs and the subcommands.
//! Parity port of `cli.py`.
//!
//! The original parses with argparse, so this is a small argparse-shaped parser (hand-written,
//! not clap) that reproduces its usage/help layout, error messages and exit codes: `--help`
//! and `--version` exit 0, parse errors print usage plus `freehand: error: ...` to stderr and
//! exit 2, long options may be abbreviated to a unique prefix, and subcommand defaults
//! override the top-level namespace exactly as argparse's do (including the `check`
//! subcommand's suppressed `--provider`/`--api-base`/`--api-key-env` defaults, which keep a
//! top-level value).
//!
//! Not yet ported, and stubbed with an explicit error instead of a silent no-op: the
//! interactive TUI (Phase 4) and `web` (Phase 3 server; `web --background` still asks a
//! running daemon first). The
//! headless activity renderer is a plain stderr version of ui.py's rich `Renderer` (the
//! `--json` event stream is exact); the full renderer lands with the TUI.

use std::collections::BTreeSet;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use crate::agent::{self, Agent};
use crate::{
    acp, acp_mcp, auth, connections, copilot, export, hooks, judge, mcp, memory, providers,
    safepath, scan, session, stats, style, ui, usercommands,
};

pub const DIST: &str = "freehand-ai"; // the distribution name; the command and the package are called freehand
pub const SOURCE: &str = "git+https://github.com/microsoft/FreeHand"; // where install.sh builds it from; not on PyPI yet
pub const CHECK_MODEL: &str = "gpt-6.1-sol"; // live checks use this model by default, not the benchmark model (gpt-6-astra)

/// `freehand login <service>` saves an API key under the variable the provider reads it from:
/// (service, label, provider, variable name).
pub const KEY_SERVICES: &[(&str, &str, &str, &str)] = &[
    ("openai", "OpenAI", providers::RESPONSES, "OPENAI_API_KEY"),
    (
        "anthropic",
        "Anthropic",
        providers::ANTHROPIC,
        "ANTHROPIC_API_KEY",
    ),
    (
        "openrouter",
        "OpenRouter",
        providers::CHAT,
        "OPENROUTER_API_KEY",
    ),
    ("aimlapi", "AI/ML API", providers::CHAT, "AIMLAPI_API_KEY"),
    ("gemini", "Google Gemini", providers::CHAT, "GEMINI_API_KEY"),
    ("deepseek", "DeepSeek", providers::CHAT, "DEEPSEEK_API_KEY"),
    ("kimi", "Moonshot Kimi", providers::CHAT, "MOONSHOT_API_KEY"),
    (
        "kimi-cn",
        "Moonshot Kimi (CN)",
        providers::CHAT,
        "MOONSHOT_API_KEY",
    ),
    ("qwen", "Alibaba Qwen", providers::CHAT, "DASHSCOPE_API_KEY"),
    (
        "qwen-cn",
        "Alibaba Qwen (CN)",
        providers::CHAT,
        "DASHSCOPE_API_KEY",
    ),
    ("zai", "Z.ai GLM", providers::CHAT, "ZAI_API_KEY"),
    ("zhipu", "Zhipu GLM (CN)", providers::CHAT, "ZHIPU_API_KEY"),
    ("minimax", "MiniMax", providers::CHAT, "MINIMAX_API_KEY"),
    (
        "minimax-cn",
        "MiniMax (CN)",
        providers::CHAT,
        "MINIMAX_API_KEY",
    ),
    ("xai", "xAI", providers::CHAT, "XAI_API_KEY"),
    ("groq", "Groq", providers::CHAT, "GROQ_API_KEY"),
    ("mistral", "Mistral", providers::CHAT, "MISTRAL_API_KEY"),
    (
        "bedrock",
        "Amazon Bedrock",
        providers::ANTHROPIC,
        "AWS_BEARER_TOKEN_BEDROCK",
    ),
    (
        "bedrock-openai",
        "Bedrock (OpenAI API)",
        providers::CHAT,
        "AWS_BEARER_TOKEN_BEDROCK",
    ),
    (
        "azure",
        "Azure OpenAI",
        providers::RESPONSES,
        "AZURE_OPENAI_API_KEY",
    ),
    (
        "azure-claude",
        "Azure Foundry Claude",
        providers::ANTHROPIC,
        "ANTHROPIC_FOUNDRY_API_KEY",
    ),
];

/// Services that take the person's Google Cloud sign-in instead of a key: `login` only names
/// the project. (service, label, provider)
pub const GOOGLE_SERVICES: &[(&str, &str, &str)] = &[
    ("vertex", "Google Vertex AI", providers::CHAT),
    ("vertex-claude", "Vertex AI Claude", providers::ANTHROPIC),
];

pub const UNTRUSTED_HEADLESS: &str =
    "This folder is not trusted, so its AGENTS.md and project skills are left out. To load them, \
    run `freehand` here once and trust the folder.";
const CHECK_TASK: &str =
    "This is a connectivity check of the Freehand harness. Call the bash tool with command \
    'echo freehand-check && cat check_token.txt' right now, then reply with its output.";

const PROVIDER_CHOICES: &[&str] = &[
    providers::RESPONSES,
    providers::CHAT,
    providers::ANTHROPIC,
    providers::COPILOT,
];

// ---- small Python-value helpers --------------------------------------------------------------------------------- //

fn py_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(other) => other.to_string(),
    }
}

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

/// Python `repr` of a string, as error messages use it (`'bogus'`).
fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `f"{n:,}"` for integers.
fn commas(n: i64) -> String {
    let neg = n < 0;
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if neg {
        format!("-{out}")
    } else {
        out
    }
}

/// Python `f"{x:g}"` for the day counts `stats`/`gc` print.
fn py_g(x: f64) -> String {
    if x == x.trunc() && x.abs() < 1e16 {
        format!("{}", x as i64)
    } else {
        let s = format!("{x:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn block_on<F: std::future::Future>(future: F) -> F::Output {
    static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("tokio runtime")
        })
        .block_on(future)
}

// ---- the argparse-shaped parser --------------------------------------------------------------------------------- //

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Flag,
    Value,
    Append,
    Int,
    Float,
    /// `--resume [SESSION]`: an optional value, `const` when none is given.
    OptionalValue(&'static str),
    Version,
}

#[derive(Clone)]
struct Opt {
    dest: &'static str,
    short: Option<char>,
    long: &'static str,
    metavar: Option<&'static str>,
    help: &'static str,
    choices: &'static [&'static str],
    kind: Kind,
    default: Value,
    /// argparse `default=SUPPRESS`: entering the parser does not overwrite an existing value.
    suppress_default: bool,
    /// argparse `help=SUPPRESS`: not in usage or help (web's `--daemon`).
    hidden: bool,
    /// A second long name for the same action (`--fork, --fork-session`).
    alias: Option<&'static str>,
}

impl Opt {
    fn flag(dest: &'static str, long: &'static str, help: &'static str) -> Self {
        Opt {
            dest,
            short: None,
            long,
            metavar: None,
            help,
            choices: &[],
            kind: Kind::Flag,
            default: Value::Bool(false),
            suppress_default: false,
            hidden: false,
            alias: None,
        }
    }
    fn value(
        dest: &'static str,
        long: &'static str,
        metavar: &'static str,
        help: &'static str,
    ) -> Self {
        Opt {
            kind: Kind::Value,
            metavar: Some(metavar),
            default: Value::Null,
            ..Opt::flag(dest, long, help)
        }
    }
    fn short(mut self, short: char) -> Self {
        self.short = Some(short);
        self
    }
    fn choices(mut self, choices: &'static [&'static str]) -> Self {
        self.choices = choices;
        self
    }
    fn kind(mut self, kind: Kind) -> Self {
        self.kind = kind;
        self
    }
    fn default(mut self, default: Value) -> Self {
        self.default = default;
        self
    }
    fn suppress_default(mut self) -> Self {
        self.suppress_default = true;
        self
    }
    fn hidden(mut self) -> Self {
        self.hidden = true;
        self
    }
    fn alias(mut self, alias: &'static str) -> Self {
        self.alias = Some(alias);
        self
    }
    /// The value placeholder in usage/help: the metavar, or `{a,b,c}` for choices.
    fn placeholder(&self) -> String {
        if !self.choices.is_empty() {
            format!("{{{}}}", self.choices.join(","))
        } else {
            self.metavar.unwrap_or("VALUE").to_string()
        }
    }
    fn usage_part(&self) -> String {
        // argparse's usage names an option by its shortest form.
        let name = match self.short {
            Some(short) => format!("-{short}"),
            None => format!("--{}", self.long),
        };
        match self.kind {
            Kind::Flag | Kind::Version => format!("[{name}]"),
            Kind::OptionalValue(_) => format!("[{name} [{}]]", self.placeholder()),
            _ => format!("[{name} {}]", self.placeholder()),
        }
    }
    fn invocation(&self) -> String {
        let mut parts = Vec::new();
        if let Some(short) = self.short {
            parts.push(match self.kind {
                Kind::Flag | Kind::Version => format!("-{short}"),
                Kind::OptionalValue(_) => format!("-{short} [{}]", self.placeholder()),
                _ => format!("-{short} {}", self.placeholder()),
            });
        }
        parts.push(match self.kind {
            Kind::Flag | Kind::Version => format!("--{}", self.long),
            Kind::OptionalValue(_) => format!("--{} [{}]", self.long, self.placeholder()),
            _ => format!("--{} {}", self.long, self.placeholder()),
        });
        if let Some(alias) = self.alias {
            parts.push(format!("--{alias}"));
        }
        parts.join(", ")
    }
    /// How errors name it: `-p/--print`, or `--effort`.
    fn error_name(&self) -> String {
        match self.short {
            Some(short) => format!("-{short}/--{}", self.long),
            None => format!("--{}", self.long),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Nargs {
    One,
    Optional,
    Star,
}

#[derive(Clone)]
struct Pos {
    dest: &'static str,
    metavar: &'static str,
    help: &'static str,
    choices: &'static [&'static str],
    nargs: Nargs,
    default: Value,
}

impl Pos {
    fn placeholder(&self) -> String {
        if !self.choices.is_empty() {
            format!("{{{}}}", self.choices.join(","))
        } else {
            self.metavar.to_string()
        }
    }
    fn usage_part(&self) -> String {
        match self.nargs {
            Nargs::One => self.placeholder(),
            Nargs::Optional => format!("[{}]", self.placeholder()),
            Nargs::Star => format!("[{} ...]", self.placeholder()),
        }
    }
}

struct Sub {
    name: &'static str,
    help: &'static str,
    parser: Parser,
}

struct Parser {
    prog: String,
    description: &'static str,
    opts: Vec<Opt>,
    pos: Vec<Pos>,
    /// (dest, subcommands) when this parser has subparsers.
    subs: Option<(&'static str, Vec<Sub>)>,
}

fn help_opt() -> Opt {
    Opt::flag("help", "help", "show this help message and exit").short('h')
}

fn term_width() -> usize {
    std::env::var("COLUMNS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|w| *w > 0)
        .unwrap_or(80)
}

/// textwrap.wrap with break_long_words=False, as argparse's HelpFormatter does.
fn wrap_text(text: &str, width: usize) -> Vec<String> {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split(' ') {
        if line.is_empty() {
            line = word.to_string();
        } else if line.chars().count() + 1 + word.chars().count() <= width {
            line.push(' ');
            line.push_str(word);
        } else {
            lines.push(std::mem::take(&mut line));
            line = word.to_string();
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

impl Parser {
    fn usage(&self) -> String {
        let width = term_width().saturating_sub(2);
        let mut opt_parts = vec!["[-h]".to_string()];
        for opt in &self.opts {
            if !opt.hidden {
                opt_parts.push(opt.usage_part());
            }
        }
        let mut pos_parts: Vec<String> = Vec::new();
        if let Some((_, subs)) = &self.subs {
            let names: Vec<&str> = subs.iter().map(|s| s.name).collect();
            pos_parts.push(format!("{{{}}}", names.join(",")));
            pos_parts.push("...".to_string());
        }
        for pos in &self.pos {
            pos_parts.push(pos.usage_part());
        }
        let prefix = format!("usage: {}", self.prog);
        let all: Vec<&str> = std::iter::once(prefix.as_str())
            .chain(opt_parts.iter().map(|s| s.as_str()))
            .chain(pos_parts.iter().map(|s| s.as_str()))
            .collect();
        if all.join(" ").chars().count() <= width {
            return all.join(" ");
        }
        // argparse wraps the optionals and the positionals separately once the line is long:
        // the positionals start on their own line even when they would fit after the options.
        let indent = " ".repeat("usage: ".len() + self.prog.len() + 1);
        let mut lines: Vec<String> = Vec::new();
        let mut line = prefix;
        for part in &opt_parts {
            if line.chars().count() + 1 + part.chars().count() <= width {
                line.push(' ');
                line.push_str(part);
            } else {
                lines.push(std::mem::take(&mut line));
                line = format!("{indent}{part}");
            }
        }
        lines.push(line);
        let mut line = indent.clone();
        for part in &pos_parts {
            if line.trim().is_empty() {
                line = format!("{indent}{part}");
            } else if line.chars().count() + 1 + part.chars().count() <= width {
                line.push(' ');
                line.push_str(part);
            } else {
                lines.push(std::mem::take(&mut line));
                line = format!("{indent}{part}");
            }
        }
        if !line.trim().is_empty() {
            lines.push(line);
        }
        lines.join("\n")
    }

    fn help(&self) -> String {
        let width = term_width().saturating_sub(2);
        // (indent, invocation, help) rows per section, argparse's layout.
        let mut positional_rows: Vec<(usize, String, &'static str)> = Vec::new();
        if let Some((_, subs)) = &self.subs {
            let names: Vec<&str> = subs.iter().map(|s| s.name).collect();
            positional_rows.push((2, format!("{{{}}}", names.join(",")), ""));
            for sub in subs {
                positional_rows.push((4, sub.name.to_string(), sub.help));
            }
        }
        for pos in &self.pos {
            positional_rows.push((2, pos.placeholder(), pos.help));
        }
        let mut option_rows: Vec<(usize, String, &'static str)> =
            vec![(2, help_opt().invocation(), help_opt().help)];
        for opt in &self.opts {
            if !opt.hidden {
                option_rows.push((2, opt.invocation(), opt.help));
            }
        }
        let max_action = positional_rows
            .iter()
            .chain(option_rows.iter())
            .map(|(indent, invocation, _)| indent + invocation.chars().count())
            .max()
            .unwrap_or(0);
        let help_position = (max_action + 2).min(24);
        let render = |rows: &[(usize, String, &'static str)]| -> Vec<String> {
            let mut out = Vec::new();
            for (indent, invocation, help) in rows {
                let header = format!("{}{}", " ".repeat(*indent), invocation);
                if help.is_empty() {
                    out.push(header);
                    continue;
                }
                let wrapped = wrap_text(help, width.saturating_sub(help_position));
                if header.chars().count() <= help_position.saturating_sub(2) {
                    out.push(format!(
                        "{header}{}{}",
                        " ".repeat(help_position - header.chars().count()),
                        wrapped[0]
                    ));
                    for line in &wrapped[1..] {
                        out.push(format!("{}{line}", " ".repeat(help_position)));
                    }
                } else {
                    out.push(header);
                    for line in &wrapped {
                        out.push(format!("{}{line}", " ".repeat(help_position)));
                    }
                }
            }
            out
        };
        let mut out = vec![self.usage(), String::new()];
        if !self.description.is_empty() {
            out.extend(wrap_text(self.description, width));
            out.push(String::new());
        }
        if !positional_rows.is_empty() {
            out.push("positional arguments:".to_string());
            out.extend(render(&positional_rows));
            out.push(String::new());
        }
        out.push("options:".to_string());
        out.extend(render(&option_rows));
        out.join("\n") + "\n"
    }

    fn error(&self, message: &str) -> ParseExit {
        eprintln!("{}", self.usage());
        eprintln!("{}: error: {message}", self.prog);
        ParseExit(2)
    }
}

/// Parsing stopped early: help/version printed (0) or an error reported (2).
struct ParseExit(i32);

type Namespace = Map<String, Value>;

fn ns_str<'a>(ns: &'a Namespace, key: &str) -> Option<&'a str> {
    ns.get(key).and_then(Value::as_str)
}
fn ns_bool(ns: &Namespace, key: &str) -> bool {
    ns.get(key).and_then(Value::as_bool).unwrap_or(false)
}
fn ns_f64(ns: &Namespace, key: &str) -> f64 {
    ns.get(key).and_then(Value::as_f64).unwrap_or(0.0)
}
fn ns_i64(ns: &Namespace, key: &str) -> i64 {
    ns.get(key).and_then(Value::as_i64).unwrap_or(0)
}

fn choices_error(name: &str, value: &str, choices: &[&str]) -> String {
    let listed: Vec<String> = choices.iter().map(|c| py_repr(c)).collect();
    format!(
        "argument {name}: invalid choice: {} (choose from {})",
        py_repr(value),
        listed.join(", ")
    )
}

/// Convert and store one option value, validating choices and numeric types as argparse does.
fn store_opt(parser: &Parser, opt: &Opt, raw: &str, ns: &mut Namespace) -> Result<(), ParseExit> {
    if !opt.choices.is_empty() && !opt.choices.contains(&raw) {
        return Err(parser.error(&choices_error(&opt.error_name(), raw, opt.choices)));
    }
    let value = match opt.kind {
        Kind::Int => match raw.parse::<i64>() {
            Ok(n) => json!(n),
            Err(_) => {
                return Err(parser.error(&format!(
                    "argument {}: invalid int value: {}",
                    opt.error_name(),
                    py_repr(raw)
                )))
            }
        },
        Kind::Float => match raw.parse::<f64>() {
            Ok(n) => json!(n),
            Err(_) => {
                return Err(parser.error(&format!(
                    "argument {}: invalid float value: {}",
                    opt.error_name(),
                    py_repr(raw)
                )))
            }
        },
        Kind::Append => {
            let mut items = ns
                .get(opt.dest)
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            items.push(json!(raw));
            Value::Array(items)
        }
        _ => json!(raw),
    };
    ns.insert(opt.dest.to_string(), value);
    Ok(())
}

fn looks_like_option(arg: &str) -> bool {
    arg.len() > 1
        && arg.starts_with('-')
        && arg[1..].chars().next().is_some_and(|c| !c.is_ascii_digit())
}

/// Parse *args* against *parser* into *ns* (argparse's shared namespace: entering a parser
/// applies its defaults, subcommand defaults overriding what came before unless suppressed).
fn parse_into(parser: &Parser, args: &[String], ns: &mut Namespace) -> Result<(), ParseExit> {
    for opt in &parser.opts {
        if opt.suppress_default && ns.contains_key(opt.dest) {
            continue;
        }
        ns.insert(opt.dest.to_string(), opt.default.clone());
    }
    for pos in &parser.pos {
        ns.insert(pos.dest.to_string(), pos.default.clone());
    }
    if let Some((dest, _)) = &parser.subs {
        ns.insert(dest.to_string(), Value::Null);
    }

    let mut positionals: Vec<String> = Vec::new();
    let mut extras: Vec<String> = Vec::new();
    let mut only_positional = false;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        i += 1;
        if only_positional {
            positionals.push(arg.clone());
            continue;
        }
        if arg == "--" {
            only_positional = true;
            continue;
        }
        if let Some(long) = arg.strip_prefix("--").filter(|s| !s.is_empty()) {
            let (name, inline) = match long.split_once('=') {
                Some((name, value)) => (name, Some(value.to_string())),
                None => (long, None),
            };
            if name == "help" {
                print!("{}", parser.help());
                return Err(ParseExit(0));
            }
            let exact = parser
                .opts
                .iter()
                .find(|o| o.long == name || o.alias == Some(name));
            let opt = match exact {
                Some(opt) => Some(opt),
                None => {
                    let matches: Vec<&Opt> = parser
                        .opts
                        .iter()
                        .filter(|o| o.long.starts_with(name))
                        .collect();
                    match matches.len() {
                        1 => Some(matches[0]),
                        0 => None,
                        _ => {
                            let listed: Vec<String> =
                                matches.iter().map(|o| format!("--{}", o.long)).collect();
                            return Err(parser.error(&format!(
                                "ambiguous option: --{name} could match {}",
                                listed.join(", ")
                            )));
                        }
                    }
                }
            };
            let Some(opt) = opt else {
                extras.push(arg.clone());
                continue;
            };
            match opt.kind {
                Kind::Flag => {
                    if inline.is_some() {
                        return Err(parser.error(&format!(
                            "argument --{}: ignored explicit argument {}",
                            opt.long,
                            py_repr(inline.as_deref().unwrap_or_default())
                        )));
                    }
                    ns.insert(opt.dest.to_string(), Value::Bool(true));
                }
                Kind::Version => {
                    println!("freehand {}", agent::VERSION);
                    return Err(ParseExit(0));
                }
                Kind::OptionalValue(constant) => {
                    let value = match inline {
                        Some(value) => value,
                        None => match args.get(i) {
                            Some(next) if !looks_like_option(next) => {
                                i += 1;
                                next.clone()
                            }
                            _ => constant.to_string(),
                        },
                    };
                    store_opt(parser, opt, &value, ns)?;
                }
                _ => {
                    let value = match inline {
                        Some(value) => value,
                        None => match args.get(i) {
                            Some(next) if !looks_like_option(next) => {
                                i += 1;
                                next.clone()
                            }
                            _ => {
                                return Err(parser.error(&format!(
                                    "argument {}: expected one argument",
                                    opt.error_name()
                                )))
                            }
                        },
                    };
                    store_opt(parser, opt, &value, ns)?;
                }
            }
            continue;
        }
        if arg.len() > 1 && arg.starts_with('-') && arg != "-" {
            // A short cluster: flags may combine, a value option takes the rest or the next arg.
            let chars: Vec<char> = arg[1..].chars().collect();
            let mut j = 0;
            let mut consumed = true;
            while j < chars.len() {
                let short = chars[j];
                if short == 'h' {
                    print!("{}", parser.help());
                    return Err(ParseExit(0));
                }
                let Some(opt) = parser.opts.iter().find(|o| o.short == Some(short)) else {
                    extras.push(format!("-{short}"));
                    consumed = false;
                    break;
                };
                match opt.kind {
                    Kind::Flag => {
                        ns.insert(opt.dest.to_string(), Value::Bool(true));
                        j += 1;
                    }
                    Kind::Version => {
                        println!("freehand {}", agent::VERSION);
                        return Err(ParseExit(0));
                    }
                    _ => {
                        let rest: String = chars[j + 1..].iter().collect();
                        let value = if !rest.is_empty() {
                            rest.strip_prefix('=').unwrap_or(&rest).to_string()
                        } else {
                            match args.get(i) {
                                Some(next) if !looks_like_option(next) => {
                                    i += 1;
                                    next.clone()
                                }
                                _ => {
                                    return Err(parser.error(&format!(
                                        "argument {}: expected one argument",
                                        opt.error_name()
                                    )))
                                }
                            }
                        };
                        store_opt(parser, opt, &value, ns)?;
                        j = chars.len();
                    }
                }
            }
            let _ = consumed;
            continue;
        }
        // A positional: a subcommand name delegates the rest of the line.
        if let Some((dest, subs)) = &parser.subs {
            if positionals.is_empty() {
                match subs.iter().find(|s| s.name == arg.as_str()) {
                    Some(sub) => {
                        ns.insert(dest.to_string(), json!(sub.name));
                        return parse_into(&sub.parser, &args[i..], ns);
                    }
                    None => {
                        let choices: Vec<&str> = subs.iter().map(|s| s.name).collect();
                        return Err(parser.error(&choices_error(dest, arg, &choices)));
                    }
                }
            }
        }
        positionals.push(arg.clone());
    }

    // Assign positionals to their specs, in order; a Star spec takes the rest.
    let mut rest = positionals.into_iter();
    let mut missing: Vec<&str> = Vec::new();
    for pos in &parser.pos {
        match pos.nargs {
            Nargs::One => match rest.next() {
                Some(value) => {
                    if !pos.choices.is_empty() && !pos.choices.contains(&value.as_str()) {
                        return Err(parser.error(&choices_error(pos.dest, &value, pos.choices)));
                    }
                    ns.insert(pos.dest.to_string(), json!(value));
                }
                None => missing.push(pos.metavar),
            },
            Nargs::Optional => {
                if let Some(value) = rest.next() {
                    if !pos.choices.is_empty() && !pos.choices.contains(&value.as_str()) {
                        return Err(parser.error(&choices_error(pos.dest, &value, pos.choices)));
                    }
                    ns.insert(pos.dest.to_string(), json!(value));
                }
            }
            Nargs::Star => {
                let values: Vec<Value> = rest.by_ref().map(|v| json!(v)).collect();
                ns.insert(pos.dest.to_string(), Value::Array(values));
            }
        }
    }
    extras.extend(rest);
    if !missing.is_empty() {
        return Err(parser.error(&format!(
            "the following arguments are required: {}",
            missing.join(", ")
        )));
    }
    if !extras.is_empty() {
        return Err(parser.error(&format!("unrecognized arguments: {}", extras.join(" "))));
    }
    Ok(())
}

// ---- the parser tree (cli.py main's argparse definitions) ------------------------------------------------------- //

fn key_service_choices() -> Vec<&'static str> {
    KEY_SERVICES.iter().map(|(name, _, _, _)| *name).collect()
}

fn build_parser() -> Parser {
    let login_choices: Vec<&'static str> = {
        let mut v = vec!["chatgpt", "copilot"];
        v.extend(key_service_choices());
        v.extend(GOOGLE_SERVICES.iter().map(|(name, _, _)| *name));
        v
    };
    let logout_choices: Vec<&'static str> = {
        let mut v = vec!["chatgpt", "copilot"];
        v.extend(key_service_choices());
        v
    };
    // Choices are &'static in the spec structs; the service lists are built once here.
    let login_choices: &'static [&'static str] = Box::leak(login_choices.into_boxed_slice());
    let logout_choices: &'static [&'static str] = Box::leak(logout_choices.into_boxed_slice());
    let check_choices: &'static [&'static str] =
        Box::leak(key_service_choices().into_boxed_slice());

    let sub = |name: &'static str, help: &'static str, opts: Vec<Opt>, pos: Vec<Pos>| Sub {
        name,
        help,
        parser: Parser {
            prog: format!("freehand {name}"),
            description: "",
            opts,
            pos,
            subs: None,
        },
    };
    let service_pos = |choices: &'static [&'static str], help: &'static str| Pos {
        dest: "service",
        metavar: "service",
        help,
        choices,
        nargs: Nargs::Optional,
        default: json!("chatgpt"),
    };

    let mcp_subs = vec![
        Sub {
            name: "list",
            help: "the servers in config.json",
            parser: Parser {
                prog: "freehand mcp list".into(),
                description: "",
                opts: vec![],
                pos: vec![],
                subs: None,
            },
        },
        Sub {
            name: "add",
            help: "add a server: `add NAME -- COMMAND [ARGS...]` or `add NAME --url URL`",
            parser: Parser {
                prog: "freehand mcp add".into(),
                description: "",
                opts: vec![
                    Opt::value("url", "url", "URL", "a server reached over HTTP"),
                    Opt::value(
                        "header",
                        "header",
                        "NAME=VALUE",
                        "a header for --url; ${VAR} is taken from the environment at each call",
                    )
                    .kind(Kind::Append)
                    .default(json!([])),
                    Opt::value(
                        "env",
                        "env",
                        "NAME=VALUE",
                        "a variable for the server's process; ${VAR} is taken from the environment at each call",
                    )
                    .kind(Kind::Append)
                    .default(json!([])),
                    Opt::flag(
                        "persistent",
                        "persistent",
                        "keep a stdio server running in the background across calls (idle timeout 5 min)",
                    ),
                ],
                pos: vec![
                    Pos {
                        dest: "server",
                        metavar: "NAME",
                        help: "",
                        choices: &[],
                        nargs: Nargs::One,
                        default: Value::Null,
                    },
                    Pos {
                        dest: "argv",
                        metavar: "COMMAND",
                        help: "after `--`: the command that starts the server",
                        choices: &[],
                        nargs: Nargs::Star,
                        default: json!([]),
                    },
                ],
                subs: None,
            },
        },
        Sub {
            name: "remove",
            help: "remove a server",
            parser: Parser {
                prog: "freehand mcp remove".into(),
                description: "",
                opts: vec![],
                pos: vec![Pos {
                    dest: "server",
                    metavar: "NAME",
                    help: "",
                    choices: &[],
                    nargs: Nargs::One,
                    default: Value::Null,
                }],
                subs: None,
            },
        },
        Sub {
            name: "_daemon",
            // argparse.SUPPRESS as a subparser help renders literally in the original.
            help: "==SUPPRESS==",
            parser: Parser {
                prog: "freehand mcp _daemon".into(),
                description: "",
                opts: vec![],
                pos: vec![Pos {
                    dest: "server",
                    metavar: "NAME",
                    help: "",
                    choices: &[],
                    nargs: Nargs::One,
                    default: Value::Null,
                }],
                subs: None,
            },
        },
        Sub {
            name: "tools",
            help: "a server's tools; with a tool's name, its description and input schema",
            parser: Parser {
                prog: "freehand mcp tools".into(),
                description: "",
                opts: vec![
                    Opt::flag("json", "json", "every tool with its schema, as JSON"),
                    Opt::value(
                        "timeout",
                        "timeout",
                        "TIMEOUT",
                        "seconds to wait for the server (default 120)",
                    )
                    .kind(Kind::Float)
                    .default(json!(120.0)),
                ],
                pos: vec![
                    Pos {
                        dest: "server",
                        metavar: "NAME",
                        help: "",
                        choices: &[],
                        nargs: Nargs::One,
                        default: Value::Null,
                    },
                    Pos {
                        dest: "tool",
                        metavar: "tool",
                        help: "",
                        choices: &[],
                        nargs: Nargs::Optional,
                        default: Value::Null,
                    },
                ],
                subs: None,
            },
        },
        Sub {
            name: "call",
            help: "call a tool: `call NAME TOOL '{\"key\": \"value\"}'` (`-` reads the JSON from stdin)",
            parser: Parser {
                prog: "freehand mcp call".into(),
                description: "",
                opts: vec![Opt::value(
                    "timeout",
                    "timeout",
                    "TIMEOUT",
                    "seconds to wait for the server (default 120)",
                )
                .kind(Kind::Float)
                .default(json!(120.0))],
                pos: vec![
                    Pos {
                        dest: "server",
                        metavar: "NAME",
                        help: "",
                        choices: &[],
                        nargs: Nargs::One,
                        default: Value::Null,
                    },
                    Pos {
                        dest: "tool",
                        metavar: "tool",
                        help: "",
                        choices: &[],
                        nargs: Nargs::One,
                        default: Value::Null,
                    },
                    Pos {
                        dest: "arguments",
                        metavar: "arguments",
                        help: "",
                        choices: &[],
                        nargs: Nargs::Optional,
                        default: json!("{}"),
                    },
                ],
                subs: None,
            },
        },
    ];

    let subs = vec![
        sub(
            "login",
            "Continue with ChatGPT (your ChatGPT plan), or save an API key: `login openai`, \
             `login anthropic`, or sign in with `login copilot`",
            vec![
                Opt::value(
                    "key_env",
                    "key-env",
                    "NAME",
                    "save a key under this variable's name instead, for a gateway or another \
                     service that config.json names with \"api_key_env\"",
                ),
                Opt::flag("default", "default", "make this the provider of new sessions"),
                Opt::value(
                    "region",
                    "region",
                    "REGION",
                    "the region of a regional service (bedrock: default AWS_REGION or us-east-1)",
                ),
                Opt::value(
                    "resource",
                    "resource",
                    "RESOURCE",
                    "the resource name in an Azure service's address (azure, azure-claude)",
                ),
                Opt::value(
                    "deployment",
                    "deployment",
                    "DEPLOYMENT",
                    "the deployment name an Azure service calls the model by",
                ),
                Opt::value(
                    "project",
                    "project",
                    "PROJECT",
                    "the Google Cloud project of a Vertex AI service (default GOOGLE_CLOUD_PROJECT)",
                ),
                Opt::flag("new_account", "new-account", "register another ChatGPT account"),
                Opt::value("port", "port", "PORT", "local callback port (default 1455)")
                    .kind(Kind::Int)
                    .default(json!(auth::DEFAULT_PORT)),
                Opt::flag(
                    "no_browser",
                    "no-browser",
                    "print the sign-in link instead of opening a browser",
                ),
                Opt::flag(
                    "allow_plaintext",
                    "allow-plaintext",
                    "copilot: agree, without being asked, that the GitHub sign-in is kept in a \
                     file under Freehand's home instead of the system keychain",
                ),
            ],
            vec![service_pos(
                login_choices,
                "chatgpt (the default) signs in through the browser; openai and anthropic ask \
                 for an API key; vertex and vertex-claude use the Google Cloud sign-in",
            )],
        ),
        sub(
            "logout",
            "revoke and remove the ChatGPT sign-in, or remove a saved API key",
            vec![Opt::value(
                "key_env",
                "key-env",
                "NAME",
                "remove the key saved under this variable's name",
            )],
            vec![service_pos(logout_choices, "")],
        ),
        sub(
            "status",
            "show the sign-in and which API keys are there",
            vec![],
            vec![],
        ),
        sub(
            "models",
            "list the models you can use, or sync pricing/context windows",
            vec![
                Opt::value("provider", "provider", "PROVIDER", "default: the provider of new sessions")
                    .choices(PROVIDER_CHOICES),
                Opt::flag(
                    "sync",
                    "sync",
                    "refresh models.json context windows and pricing from the model catalog (models.dev)",
                ),
                Opt::value(
                    "catalog_url",
                    "catalog-url",
                    "CATALOG_URL",
                    "override the catalog JSON URL for --sync",
                ),
            ],
            vec![],
        ),
        sub(
            "sessions",
            "list, export or delete sessions",
            vec![
                Opt::flag("all", "all", "list sessions from every directory"),
                Opt::value("limit", "limit", "LIMIT", "")
                    .kind(Kind::Int)
                    .default(json!(30)),
                Opt::value(
                    "output",
                    "output",
                    "OUTPUT",
                    "export: write to this file instead of stdout (.html for a web page)",
                )
                .short('o'),
                Opt::flag(
                    "html",
                    "html",
                    "export: a self-contained web page instead of Markdown",
                ),
                Opt::flag("yes", "yes", "rm: do not ask").short('y'),
            ],
            vec![
                Pos {
                    dest: "action",
                    metavar: "action",
                    help: "",
                    choices: &["list", "export", "rm"],
                    nargs: Nargs::Optional,
                    default: json!("list"),
                },
                Pos {
                    dest: "id",
                    metavar: "id",
                    help: "session ID (a unique prefix is enough)",
                    choices: &[],
                    nargs: Nargs::Optional,
                    default: Value::Null,
                },
            ],
        ),
        sub(
            "trace",
            "what each model call of a session was sent and got back",
            vec![
                Opt::value(
                    "request",
                    "request",
                    "REQUEST",
                    "print request N exactly as it was sent (JSON)",
                )
                .kind(Kind::Int),
                Opt::flag(
                    "verify",
                    "verify",
                    "rebuild every request and check it against its hash",
                ),
                Opt::value(
                    "output",
                    "output",
                    "OUTPUT",
                    "--request: write to this file instead of stdout",
                )
                .short('o'),
            ],
            vec![Pos {
                dest: "id",
                metavar: "id",
                help: "session ID (a unique prefix; default: the latest session here)",
                choices: &[],
                nargs: Nargs::Optional,
                default: Value::Null,
            }],
        ),
        sub(
            "skills",
            "list the skills a session here is told about",
            vec![],
            vec![],
        ),
        Sub {
            name: "mcp",
            help: "MCP servers: list, add, remove; `tools` and `call` reach one from a command",
            parser: Parser {
                prog: "freehand mcp".into(),
                description: "",
                opts: vec![],
                pos: vec![],
                subs: Some(("action", mcp_subs)),
            },
        },
        sub(
            "acp",
            "ACP v1 agent over stdio for editors and other clients",
            vec![],
            vec![],
        ),
        sub(
            "web",
            "the interface in a browser window, served to this machine only",
            vec![
                Opt::value("port", "port", "PORT", "port on 127.0.0.1 (default: any free one)")
                    .kind(Kind::Int)
                    .default(json!(0)),
                // Container deployment binds 0.0.0.0 behind a reverse proxy; hidden
                // so `web --help` stays byte-identical to upstream.
                Opt::value("host", "host", "HOST", "")
                    .default(json!("127.0.0.1"))
                    .hidden(),
                Opt::flag(
                    "no_open",
                    "no-open",
                    "print the address instead of opening a browser",
                ),
                Opt::flag(
                    "background",
                    "background",
                    "for the desktop app: use the server running in the background, or start one \
                     that outlives the app, and print its address as one JSON line",
                ),
                Opt::flag("daemon", "daemon", "").hidden(),
                Opt::flag(
                    "json",
                    "json",
                    "print the address as one JSON line and open nothing (what the desktop app uses)",
                ),
            ],
            vec![],
        ),
        sub(
            "stats",
            "token use: Freehand, and Codex and Claude Code from their local logs",
            vec![
                Opt::value("days", "days", "DAYS", "period in days (default 7)")
                    .kind(Kind::Float)
                    .default(json!(7.0)),
                Opt::flag("by_model", "by-model", "one row per tool and model"),
            ],
            vec![],
        ),
        sub(
            "judge",
            "judge ledger summary: decisions, outcomes and saved chars per session",
            vec![
                Opt::value(
                    "days",
                    "days",
                    "DAYS",
                    "only records from the last N days (default: all)",
                )
                .kind(Kind::Float)
                .default(json!(0.0)),
                Opt::flag("json", "json", "print the summary as one JSON object"),
            ],
            vec![Pos {
                dest: "id",
                metavar: "id",
                help: "session ID (a unique prefix; default: every session), or 'lessons' to list stored memory lessons",
                choices: &[],
                nargs: Nargs::Optional,
                default: Value::Null,
            }],
        ),
        sub(
            "scan",
            "scan local config, hooks, MCP servers and AGENTS.md for plaintext secrets and risky settings",
            vec![Opt::flag(
                "json",
                "json",
                "print findings as one JSON object",
            )],
            vec![],
        ),
        sub(
            "hooks",
            "hook profile, built-in hook registry and external script hooks",
            vec![],
            vec![Pos {
                dest: "action",
                metavar: "action",
                help: "'list' (the default) shows the profile and every hook",
                choices: &[],
                nargs: Nargs::Optional,
                default: Value::Null,
            }],
        ),
        sub(
            "doctor",
            "offline environment and security self-check (no API calls)",
            vec![],
            vec![],
        ),
        sub(
            "gc",
            "reclaim disk space under ~/.freehand (old trash, orphan traces, snapshots)",
            vec![
                Opt::value(
                    "days",
                    "days",
                    "DAYS",
                    "clean trash and outputs older than this many days (default 30)",
                )
                .kind(Kind::Float)
                .default(json!(30.0)),
                Opt::flag(
                    "dry_run",
                    "dry-run",
                    "show what would be removed without deleting anything",
                ),
            ],
            vec![],
        ),
        sub(
            "update",
            "upgrade Freehand with the tool that installed it (uv, pipx or pip)",
            vec![],
            vec![],
        ),
        sub(
            "check",
            "live check of a provider or sign-in with a tiny agent run",
            vec![
                Opt::value("provider", "provider", "PROVIDER", "")
                    .choices(PROVIDER_CHOICES)
                    .suppress_default(),
                Opt::value("api_base", "api-base", "API_BASE", "API base URL").suppress_default(),
                Opt::value(
                    "api_key_env",
                    "api-key-env",
                    "API_KEY_ENV",
                    "environment variable holding the API key",
                )
                .suppress_default(),
                Opt::value(
                    "model",
                    "model",
                    "MODEL",
                    "model slug (default: preset model, or gpt-6.1-sol on ChatGPT)",
                ),
                Opt::value("effort", "effort", "EFFORT", "reasoning effort (default low)")
                    .choices(&["low", "medium", "high"])
                    .default(json!("low")),
            ],
            vec![Pos {
                dest: "service",
                metavar: "service",
                help: "service preset (e.g. gemini, deepseek)",
                choices: check_choices,
                nargs: Nargs::Optional,
                default: Value::Null,
            }],
        ),
    ];

    Parser {
        prog: "freehand".into(),
        description: "An agent harness that leaves the decisions to the model. Run without a \
                      command for an interactive session in the current directory.",
        opts: vec![
            Opt::flag("version", "version", "show program's version number and exit")
                .kind(Kind::Version),
            Opt::value(
                "task",
                "print",
                "TASK",
                "run TASK without the interactive UI; activity goes to stderr, the final summary \
                 to stdout. `-p -` reads TASK from standard input",
            )
            .short('p'),
            Opt::flag(
                "json",
                "json",
                "with -p: print one JSON event per line on stdout (text, tool_start, tool_end, \
                 context_edit, ..., then result)",
            ),
            Opt::flag(
                "cont",
                "continue",
                "continue the most recent session in this directory (with -p: TASK is its next message)",
            )
            .short('c'),
            Opt::value(
                "resume",
                "resume",
                "SESSION",
                "resume a session by ID (prefix), or pick one from this directory",
            )
            .kind(Kind::OptionalValue("")),
            Opt::flag(
                "fork",
                "fork",
                "with --resume or -c: go on in a copy of the session, leaving it as it was",
            )
            .alias("fork-session"),
            Opt::value("session_model", "model", "SESSION_MODEL", "model for this session"),
            Opt::value(
                "session_effort",
                "effort",
                "EFFORT",
                "reasoning effort for this session, among those the model takes (none: thinking off)",
            )
            .choices(&["none", "low", "medium", "high", "xhigh", "max"]),
            Opt::value(
                "provider",
                "provider",
                "PROVIDER",
                "the model API: OpenAI Responses (default; ChatGPT sign-in or OPENAI_API_KEY), \
                 Anthropic (ANTHROPIC_API_KEY), Copilot (official SDK), or OpenAI-compatible \
                 Chat Completions (--api-base)",
            )
            .choices(PROVIDER_CHOICES),
            Opt::value(
                "api_base",
                "api-base",
                "API_BASE",
                "API base URL, e.g. https://openrouter.ai/api/v1 for --provider openai-chat",
            ),
            Opt::value(
                "api_key_env",
                "api-key-env",
                "API_KEY_ENV",
                "environment variable that holds the API key",
            ),
        ],
        pos: vec![],
        subs: Some(("command", subs)),
    }
}

const COMMANDS: &[&str] = &[
    "login", "logout", "status", "models", "sessions", "trace", "skills", "mcp", "acp", "web",
    "stats", "judge", "scan", "hooks", "doctor", "gc", "update", "check",
];

const VALUE_OPTIONS: &[&str] = &[
    "-p",
    "--print",
    "--model",
    "--effort",
    "--provider",
    "--api-base",
    "--api-key-env",
];

/// `freehand "fix the failing test"`: a first word that is not a subcommand is treated as the
/// session's first message. Returns the arguments without it, and the message.
pub fn first_message(argv: &[String]) -> (Vec<String>, Option<String>) {
    let mut i = 0;
    while i < argv.len() {
        let arg = &argv[i];
        if arg == "--" {
            return (argv.to_vec(), None);
        }
        if arg.starts_with('-') {
            i += if VALUE_OPTIONS.contains(&arg.as_str()) {
                2
            } else {
                1
            };
            if arg == "--resume"
                && i < argv.len()
                && !argv[i].starts_with('-')
                && !COMMANDS.contains(&argv[i].as_str())
            {
                i += 1; // its optional session ID
            }
            continue;
        }
        if COMMANDS.contains(&arg.as_str()) {
            return (argv.to_vec(), None);
        }
        let mut rest = argv[..i].to_vec();
        rest.extend_from_slice(&argv[i + 1..]);
        return (rest, Some(arg.clone()));
    }
    (argv.to_vec(), None)
}

/// `mcp add NAME -- COMMAND ...`: the server's command is taken off first and handed over as
/// it is (argparse before Python 3.12 rejected what follows `--` once options came before it).
fn parse_cli(parser: &Parser, argv: &[String]) -> Result<Namespace, ParseExit> {
    // `--fork-session` aliases `--fork` (one argparse action with two long names).
    let argv: Vec<String> = argv
        .iter()
        .map(|a| {
            if a == "--fork-session" {
                "--fork".to_string()
            } else {
                a.clone()
            }
        })
        .collect();
    let mut ns = Namespace::new();
    if let Some(cut) = argv.iter().position(|a| a == "--") {
        if cut > 0 && argv[..cut].iter().any(|a| a == "mcp") {
            parse_into(parser, &argv[..cut], &mut ns)?;
            if ns_str(&ns, "action") == Some("add") {
                let server_argv: Vec<Value> = argv[cut + 1..].iter().map(|a| json!(a)).collect();
                ns.insert("argv".to_string(), Value::Array(server_argv));
                return Ok(ns);
            }
            // Not `add`: argparse parses the whole line, `--` included.
            let mut ns = Namespace::new();
            parse_into(parser, &argv, &mut ns)?;
            return Ok(ns);
        }
    }
    parse_into(parser, &argv, &mut ns)?;
    Ok(ns)
}

// ---- login / logout / status / models --------------------------------------------------------------------------- //

pub fn plan_line() -> String {
    format!("Using ChatGPT plan · Manage usage: {}", auth::USAGE_URL)
}

/// A key typed without echo, or the first line of a pipe; never an argument, which the shell
/// would record. `None` on EOF/Ctrl-C, as Python's EOFError/KeyboardInterrupt.
fn read_secret(prompt: &str) -> Option<String> {
    if std::io::stdin().is_terminal() {
        eprint!("{prompt}");
        let _ = std::io::stderr().flush();
        #[cfg(unix)]
        let restore = unsafe {
            let mut termios: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(0, &mut termios) == 0 {
                let original = termios;
                termios.c_lflag &= !libc::ECHO;
                libc::tcsetattr(0, libc::TCSANOW, &termios);
                Some(original)
            } else {
                None
            }
        };
        let mut line = String::new();
        let read = std::io::stdin().read_line(&mut line);
        #[cfg(unix)]
        if let Some(original) = restore {
            unsafe { libc::tcsetattr(0, libc::TCSANOW, &original) };
            eprintln!();
        }
        match read {
            Ok(0) | Err(_) => None,
            Ok(_) => Some(line.trim().to_string()),
        }
    } else {
        let mut line = String::new();
        match std::io::stdin().read_line(&mut line) {
            Ok(0) | Err(_) => Some(String::new()),
            Ok(_) => Some(line.trim().to_string()),
        }
    }
}

/// What `login`/`logout` act on when it is an API key: (label, provider or None, variable name).
fn key_target(ns: &Namespace) -> Option<(String, Option<&'static str>, String)> {
    if let Some(name) = ns_str(ns, "key_env").filter(|s| !s.is_empty()) {
        return Some((name.to_string(), None, name.to_string()));
    }
    let service = ns_str(ns, "service").unwrap_or_default();
    KEY_SERVICES
        .iter()
        .find(|(name, _, _, _)| *name == service)
        .map(|(_, label, provider, var)| (label.to_string(), Some(*provider), var.to_string()))
}

/// Save an API key under *name* in auth.json (nowhere else) and, when it is the only credential
/// there is or *default* is set, make its provider (and service preset) the one new sessions
/// use. Returns what to tell the person, and whether another provider/service is still the
/// default.
#[allow(clippy::too_many_arguments)]
pub(crate) fn save_key(
    label: &str,
    provider: Option<&str>,
    name: &str,
    key: &str,
    default: bool,
    service: Option<&str>,
    places: Option<&Map<String, Value>>,
    model: Option<&str>,
) -> Result<(Vec<String>, bool), String> {
    let store = auth::Store::new(None);
    let others = store.has_login()
        || copilot::ready()
        || KEY_SERVICES
            .iter()
            .any(|(_, _, _, var)| providers::api_key(Some(var)).is_some());
    store
        .set_api_key(name, Some(key))
        .map_err(|e| e.to_string())?;
    let mut said = vec![format!(
        "Saved in {} (only your account can read it). It is used when {name} is not set in the environment.",
        store.path.display()
    )];
    let Some(provider) = provider else {
        said.push(format!(
            "Name it in the settings that use it: \"api_key_env\": \"{name}\"."
        ));
        return Ok((said, false));
    };
    let extra = session::service_settings(service.unwrap_or_default(), places, model)?;
    let settings = session::load_settings();
    let current = ns_str(&settings, "provider").unwrap_or(providers::RESPONSES);
    let same_service = current == provider
        && extra
            .iter()
            .filter(|(k, _)| k.as_str() != "model")
            .all(|(k, v)| settings.get(k) == Some(v));
    if default || (!same_service && !others) {
        // the only credential there is: use it
        let dropped = session::set_default_provider(provider, Some(&extra))?;
        said.push(format!(
            "New sessions use {label}{}",
            if dropped.is_empty() {
                ".".to_string()
            } else {
                format!(
                    " (removed the previous provider's {} from {}).",
                    dropped.join(", "),
                    session::settings_path().display()
                )
            }
        ));
        return Ok((said, false));
    }
    Ok((said, !same_service))
}

/// A line typed at a terminal, or *offered* when nothing is typed or nobody is there to type it.
fn read_line(prompt: &str, offered: &str) -> String {
    if !std::io::stdin().is_terminal() {
        return offered.to_string();
    }
    if offered.is_empty() {
        print!("{prompt}: ");
    } else {
        print!("{prompt} [{offered}]: ");
    }
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    match std::io::stdin().read_line(&mut line) {
        Ok(_) => {
            let typed = line.trim();
            if typed.is_empty() {
                offered.to_string()
            } else {
                typed.to_string()
            }
        }
        Err(_) => offered.to_string(),
    }
}

/// The places the service's address leaves open, from the flags or typed at a terminal; None
/// (said why) when one is missing or malformed.
fn ask_places(ns: &Namespace, label: &str) -> Option<Map<String, Value>> {
    let mut places = Map::new();
    let offered = if ns_str(ns, "key_env").is_some_and(|s| !s.is_empty()) {
        Map::new()
    } else {
        session::service_places(ns_str(ns, "service").unwrap_or_default())
    };
    for (place, offered) in &offered {
        let offered = py_str(Some(offered));
        let value = ns_str(ns, place)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| read_line(&format!("{label} {place}"), &offered));
        let value = value.trim().to_string();
        if let Some(problem) = session::place_problem(place, &value) {
            eprintln!(
                "{problem}{}",
                if value.is_empty() {
                    format!(" Pass --{place}.")
                } else {
                    String::new()
                }
            );
            return None;
        }
        places.insert(place.clone(), json!(value));
    }
    Some(places)
}

/// Point new sessions at a Vertex AI service in the person's project. Nothing is saved but
/// that: requests are signed with their Google Cloud sign-in, which Google's own tools keep.
fn login_google(ns: &Namespace) -> i32 {
    let service = ns_str(ns, "service").unwrap_or_default();
    let (_, label, provider) = GOOGLE_SERVICES
        .iter()
        .find(|(name, _, _)| *name == service)
        .copied()
        .unwrap_or(("", "", ""));
    let problem = auth::google_problem();
    if problem.as_deref() == Some(auth::GOOGLE_INSTALL) {
        eprintln!("{}", problem.unwrap_or_default());
        return 1;
    }
    let Some(places) = ask_places(ns, label) else {
        return 1;
    };
    let extra = match session::service_settings(service, Some(&places), None) {
        Ok(extra) => extra,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let dropped = match session::set_default_provider(provider, Some(&extra)) {
        Ok(dropped) => dropped,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    println!(
        "New sessions use {label} in the project {}{}",
        py_str(places.get("project")),
        if dropped.is_empty() {
            ".".to_string()
        } else {
            format!(
                " (removed the previous provider's {} from {}).",
                dropped.join(", "),
                session::settings_path().display()
            )
        }
    );
    if let Some(problem) = problem {
        eprintln!("{problem}");
    }
    0
}

fn login_key(ns: &Namespace, label: &str, provider: Option<&str>, name: &str) -> i32 {
    let service = ns_str(ns, "service").unwrap_or_default();
    let preset = if ns_str(ns, "key_env").is_some_and(|s| !s.is_empty()) {
        Map::new()
    } else {
        session::services()
            .get(service)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default()
    };
    let Some(places) = ask_places(ns, label) else {
        return 1;
    };
    let model = if truthy(preset.get("deployment")) {
        let offered = py_str(preset.get("model"));
        let typed = ns_str(ns, "deployment")
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| read_line(&format!("{label} deployment name"), &offered));
        Some(typed.trim().to_string())
    } else {
        None
    };
    let Some(key) = read_secret(&format!("{label} API key (not shown): ")) else {
        println!();
        return 1;
    };
    if key.is_empty() {
        eprintln!("No key given; nothing was saved.");
        return 1;
    }
    let (said, other_default) = match save_key(
        label,
        provider,
        name,
        &key,
        ns_bool(ns, "default"),
        Some(service),
        Some(&places),
        model.as_deref(),
    ) {
        Ok(result) => result,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    println!("{}", said.join("\n"));
    if other_default {
        let extra =
            session::service_settings(service, Some(&places), model.as_deref()).unwrap_or_default();
        let mut flags = format!("--provider {}", provider.unwrap_or_default());
        if truthy(extra.get("api_base")) {
            flags.push_str(&format!(
                " --api-base {} --api-key-env {name}",
                py_str(extra.get("api_base"))
            ));
        }
        if truthy(preset.get("deployment")) {
            flags.push_str(&format!(" --model {}", py_str(extra.get("model"))));
        }
        println!(
            "Use it with `freehand {flags}`, or make it the default: `freehand login {service} --default`."
        );
    }
    0
}

/// On a machine reached over SSH, or in a container, the browser that signs in is on another
/// computer, and the sign-in ends at 127.0.0.1 on this one, which that browser cannot reach.
/// What to do about it, or None here.
pub fn remote_sign_in(port: u16) -> Option<String> {
    if std::env::var_os("SSH_CONNECTION").is_some() || std::env::var_os("SSH_TTY").is_some() {
        return Some(format!(
            "This is a remote machine: the sign-in ends at 127.0.0.1:{port} here. Forward that port from \
             your own computer first (ssh -L {port}:127.0.0.1:{port} <this host>), then open the link there."
        ));
    }
    if Path::new("/.dockerenv").exists() || Path::new("/run/.containerenv").exists() {
        return Some(format!(
            "This is a container: the sign-in ends at 127.0.0.1:{port} inside it, which your browser cannot \
             reach. Sign in on your own machine instead (see docs/container.md), or publish the port."
        ));
    }
    None
}

fn open_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut cmd = std::process::Command::new("open");
        cmd.arg(url);
        cmd
    };
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut cmd = std::process::Command::new("cmd");
        cmd.args(["/C", "start", "", url]);
        cmd
    };
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let mut cmd = {
        let mut cmd = std::process::Command::new("xdg-open");
        cmd.arg(url);
        cmd
    };
    let _ = cmd
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

fn login_copilot(ns: &Namespace) -> i32 {
    if !ns_bool(ns, "allow_plaintext") {
        // Asked before the device code, so that an authorization on GitHub is never thrown
        // away by a later "no".
        println!("{}", copilot::storage_notice());
        if !std::io::stdin().is_terminal() {
            eprintln!(
                "Copilot sign-in needs your agreement to that: pass --allow-plaintext, or use a supported \
                 environment token; see docs/copilot.md."
            );
            return 1;
        }
        print!("Keep the sign-in in that file? [y/N] ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        let agreed = std::io::stdin().read_line(&mut line).is_ok()
            && matches!(line.trim().to_lowercase().as_str(), "y" | "yes");
        if !agreed {
            println!("Nothing was saved.");
            return 1;
        }
    }
    let no_browser = ns_bool(ns, "no_browser");
    let mut notify = |message: &Value| {
        if let Some(data) = message.get("login").and_then(Value::as_object) {
            let url = py_str(data.get("url"));
            println!("Open {url} and enter code {}.", py_str(data.get("code")));
            let _ = std::io::stdout().flush();
            if !no_browser {
                open_browser(&url);
            }
        }
    };
    println!("Starting the official Copilot runtime (first use may download it).");
    let _ = std::io::stdout().flush();
    let mut data = Map::new();
    data.insert("allow_plaintext".to_string(), json!(true));
    let result = match copilot::invoke("login", Some(&data), &mut notify, 600.0) {
        Ok(result) => result,
        Err(exc) => {
            eprintln!("Copilot sign-in failed: {exc}");
            return 1;
        }
    };
    if !truthy(result.get("authenticated")) {
        eprintln!("GitHub Copilot sign-in was not completed.");
        return 1;
    }
    println!(
        "Signed in with GitHub Copilot as {}.",
        result
            .get("login")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("your GitHub account")
    );
    println!(
        "Requests use your Copilot subscription and are subject to its usage limits and billing."
    );
    if ns_bool(ns, "default") {
        let _ = session::set_default_provider(providers::COPILOT, None);
    } else {
        println!("Use `freehand --provider copilot`, or sign in with --default for new sessions.");
    }
    0
}

fn cmd_login(ns: &Namespace) -> i32 {
    let service = ns_str(ns, "service").unwrap_or_default();
    let key_env = ns_str(ns, "key_env").is_some_and(|s| !s.is_empty());
    if service == "copilot" && !key_env {
        return login_copilot(ns);
    }
    if GOOGLE_SERVICES.iter().any(|(name, _, _)| *name == service) && !key_env {
        return login_google(ns);
    }
    if let Some((label, provider, name)) = key_target(ns) {
        return login_key(ns, &label, provider, &name);
    }
    let store = auth::Store::new(None);
    let port = ns_i64(ns, "port") as u16;
    let hint = remote_sign_in(port);
    if let Some(hint) = &hint {
        eprintln!("{hint}");
    }
    let mut opts = auth::LoginOptions {
        new_account: ns_bool(ns, "new_account"),
        port,
        ..auth::LoginOptions::default()
    };
    if ns_bool(ns, "no_browser") || hint.is_some() {
        opts.open_browser = Some(Box::new(|_| {}));
    }
    let (acct, first) = match block_on(auth::login(&store, opts)) {
        Ok(result) => result,
        Err(exc) => {
            eprintln!("Sign-in failed: {exc}");
            return 1;
        }
    };
    println!(
        "Signed in with ChatGPT as {}.",
        acct.get("email")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| acct
                .get("subject")
                .and_then(Value::as_str)
                .unwrap_or_default())
    );
    if !truthy(acct.get("plan_usage")) {
        println!(
            "Plan usage was not granted, so Freehand cannot use your ChatGPT plan with this sign-in. Run \
             `freehand login` again and allow it, or use your own API key (`freehand login openai`)."
        );
        return 1;
    }
    if first {
        println!(
            "\nYou're using your ChatGPT plan\n\
             Freehand's requests count toward your ChatGPT plan usage. You can cap Freehand's weekly share or check \
             your usage at {}\n",
            auth::USAGE_URL
        );
    }
    println!("{}", plan_line());
    if ns_bool(ns, "default") {
        let _ = session::set_default_provider(providers::RESPONSES, None);
    }
    0
}

fn cmd_logout(ns: &Namespace) -> i32 {
    let service = ns_str(ns, "service").unwrap_or_default();
    let key_env = ns_str(ns, "key_env").is_some_and(|s| !s.is_empty());
    if service == "copilot" && !key_env {
        let mut notify = |_: &Value| {};
        let result = match copilot::invoke("logout", None, &mut notify, 120.0) {
            Ok(result) => result,
            Err(exc) => {
                eprintln!("Copilot sign-out failed: {exc}");
                return 1;
            }
        };
        println!("Removed the active Copilot-managed sign-in. Credentials are managed by the official SDK runtime.");
        if truthy(result.get("authenticated")) {
            println!("Another credential source remains active; check COPILOT_GITHUB_TOKEN, GH_TOKEN and gh auth.");
        }
        println!(
            "To revoke authorization, use GitHub Settings > Applications > Authorized OAuth Apps."
        );
        return 0;
    }
    let store = auth::Store::new(None);
    if let Some((label, _, name)) = key_target(ns) {
        match store.set_api_key(&name, None) {
            Ok(true) => println!("Removed the saved {label} API key."),
            _ => println!("No {label} API key is saved."),
        }
        return 0;
    }
    let active = store.active();
    let signed_in = active
        .as_ref()
        .and_then(Value::as_object)
        .is_some_and(|acct| truthy(acct.get("refresh_token")));
    if !signed_in {
        println!("Not signed in.");
        return 0;
    }
    match block_on(auth::logout(&store)) {
        Ok(true) => println!("Signed out; the refresh token was revoked."),
        _ => println!(
            "Signed out locally, but revocation could not be confirmed. To be sure, disconnect Freehand in ChatGPT \
             Settings > Security and login > Sign in with ChatGPT."
        ),
    }
    0
}

/// Every credential Freehand could use, without showing any of them.
fn cmd_status(_ns: &Namespace) -> i32 {
    let store = auth::Store::new(None);
    let acct = store.active();
    let acct = acct.as_ref().and_then(Value::as_object);
    let signed_in = acct.is_some_and(|a| truthy(a.get("refresh_token")));
    if signed_in {
        let acct = acct.unwrap();
        println!(
            "Signed in with ChatGPT as {}",
            acct.get("email")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| acct
                    .get("subject")
                    .and_then(Value::as_str)
                    .unwrap_or_default())
        );
        if truthy(acct.get("plan_usage")) {
            println!("{}", plan_line());
        } else {
            println!("Plan usage is not enabled for this sign-in; run `freehand login` again and allow it.");
        }
        let left = acct
            .get("expires_at")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            - now_s();
        println!(
            "Access token: {} (refreshed automatically)",
            if left > 0.0 {
                format!("valid for {} min", (left / 60.0).floor() as i64)
            } else {
                "expired".to_string()
            }
        );
    } else {
        println!("Not signed in with ChatGPT (`freehand login`).");
    }
    let saved = store.api_keys();
    let mut names: BTreeSet<String> = KEY_SERVICES
        .iter()
        .map(|(_, _, _, var)| var.to_string())
        .collect();
    names.extend(saved.keys().cloned());
    let found: Vec<(String, &'static str)> = names
        .into_iter()
        .filter_map(|name| {
            if std::env::var_os(&name).is_some_and(|v| !v.is_empty()) {
                Some((name, "environment"))
            } else if saved.contains_key(&name) {
                Some((name, "saved"))
            } else {
                None
            }
        })
        .collect();
    for (name, where_) in &found {
        println!("API key {name}: {where_}");
    }
    if found.is_empty() {
        println!("No API keys (`freehand login openai`, `freehand login anthropic`, or the environment).");
    }
    let copilot_ready = copilot::ready();
    if copilot_ready {
        println!("GitHub Copilot: configured (official runtime verifies credentials when used).");
    }
    let settings = session::load_settings();
    println!(
        "Provider of new sessions: {}{}",
        ns_str(&settings, "provider").unwrap_or(providers::RESPONSES),
        if session::gateway().is_some() {
            " (through the gateway in config.json)"
        } else {
            ""
        }
    );
    println!("Credentials: {}", store.path.display());
    if signed_in || !found.is_empty() || copilot_ready {
        0
    } else {
        1
    }
}

/// The discovery category of a "listing models failed (...)" string from auth::list_models /
/// session::refresh_models (connections' own classifier is private to its models()).
fn listing_error(message: &str) -> connections::DiscoveryError {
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
        return connections::DiscoveryError::Http(status);
    }
    if rest.starts_with("Transport(\"TimeoutError\"") {
        connections::DiscoveryError::Timeout
    } else if rest.starts_with("Transport(\"URLError\"") {
        connections::DiscoveryError::Network
    } else {
        connections::DiscoveryError::Unknown
    }
}

/// The models of the provider new sessions use (or --provider), with whatever credential a
/// session would.
fn cmd_models(ns: &Namespace) -> i32 {
    if ns_bool(ns, "sync") {
        return match block_on(session::sync_catalog(ns_str(ns, "catalog_url"), 15.0)) {
            Ok(count) if count > 0 => {
                println!(
                    "Synced {count} model entries into {}.",
                    auth::home().join("models.json").display()
                );
                0
            }
            Ok(_) => {
                println!(
                    "Catalog sync is disabled (`model_catalog_url` is empty/null) or returned no entries."
                );
                0
            }
            Err(exc) => {
                eprintln!("Could not sync model catalog: {exc}");
                1
            }
        };
    }
    let settings = session::load_settings();
    let gw = if ns_str(ns, "provider").is_some() {
        None
    } else {
        session::gateway()
    };
    let name = ns_str(ns, "provider")
        .or_else(|| ns_str(&settings, "provider"))
        .unwrap_or(providers::RESPONSES)
        .to_string();
    if name == providers::COPILOT {
        let mut notify = |_: &Value| {};
        let result = match copilot::invoke("models", None, &mut notify, 120.0) {
            Ok(result) => result,
            Err(exc) => {
                eprintln!("Could not list Copilot models: {exc}");
                return 1;
            }
        };
        if let Some(status) = result.get("status") {
            copilot::remember(status);
        }
        if let Some(models) = result.get("models").and_then(Value::as_array) {
            for model in models {
                println!("{}", py_str(model.get("slug")));
            }
        }
        return 0;
    }
    let prov = match providers::get_provider(Some(&name)) {
        Ok(prov) => prov,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    // api_base and the key variable are its own
    let mine = ns_str(&settings, "provider").unwrap_or(providers::RESPONSES) == name;
    let base = gw
        .as_ref()
        .and_then(|g| g.get("api_base"))
        .filter(|v| truthy(Some(v)))
        .map(|v| py_str(Some(v)))
        .or_else(|| {
            if mine {
                settings
                    .get("api_base")
                    .filter(|v| truthy(Some(v)))
                    .map(|v| py_str(Some(v)))
            } else {
                None
            }
        })
        .unwrap_or_else(|| prov.api_base().to_string());
    let mut key_cfg = Map::new();
    key_cfg.insert("api_base".to_string(), json!(base));
    if let Some(env) = gw
        .as_ref()
        .and_then(|g| g.get("api_key_env"))
        .filter(|v| truthy(Some(v)))
        .cloned()
        .or_else(|| {
            if mine {
                settings.get("api_key_env").cloned()
            } else {
                None
            }
        })
    {
        key_cfg.insert("api_key_env".to_string(), env);
    }
    let env = providers::key_env(&key_cfg, prov).unwrap_or_default();
    if base.is_empty() {
        eprintln!("This provider has no address of its own: set \"api_base\" in config.json.");
        return 1;
    }
    let plan = name == providers::RESPONSES && gw.is_none() && auth::Store::new(None).has_login();
    if !plan
        && providers::api_key(Some(&env)).is_none()
        && base.trim_end_matches('/') == prov.api_base().trim_end_matches('/')
    {
        let mut cfg = Map::new();
        cfg.insert("provider".to_string(), json!(name));
        eprintln!(
            "{}",
            session::credentials_problem(&cfg)
                .ok()
                .flatten()
                .unwrap_or_else(|| format!("Set {env}."))
        );
        return 1;
    }
    // Validate only the selected key: an invalid unused key must not block a plan
    // sign-in, and a malformed one is reported by variable name, never by value.
    let key = if plan {
        None
    } else {
        match providers::request_key(Some(&env)) {
            Ok(key) => key,
            Err(exc) => {
                eprintln!("{exc}");
                return 1;
            }
        }
    };
    if name == providers::ANTHROPIC && key.is_none() {
        // No selected key for this address: never send a request that could pick up
        // ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN from the environment instead.
        if env.is_empty() {
            eprintln!(
                "Name the variable that holds the key for this address (\"api_key_env\" in config.json)."
            );
        } else {
            eprintln!("Set {env}.");
        }
        return 1;
    }
    let models: Result<Vec<Map<String, Value>>, String> = block_on(async {
        if plan {
            // Not shortened: the server rotates the refresh token before it answers, so a
            // refresh cut off at 5 s leaves a retired token behind and the next refresh signs
            // the person out.
            let token = auth::Store::new(None)
                .access_token(false)
                .await
                .map_err(|e| e.to_string())?;
            let models = auth::list_models(&token, &base, 5.0)
                .await
                .map_err(|e| e.to_string())?;
            let _ = session::refresh_models(&token, &base, providers::RESPONSES, 5.0).await;
            Ok(models)
        } else {
            if name == providers::ANTHROPIC {
                let listed =
                    session::refresh_models(key.as_deref().unwrap_or_default(), &base, &name, 5.0)
                        .await?;
                Ok(listed
                    .into_iter()
                    .map(|m| {
                        let slug = py_str(m.get("slug"));
                        let mut out = Map::new();
                        out.insert(
                            "name".to_string(),
                            json!(m
                                .get("display_name")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .unwrap_or(&slug)),
                        );
                        out.insert("slug".to_string(), json!(slug));
                        out
                    })
                    .collect())
            } else {
                auth::list_models(key.as_deref().unwrap_or_default(), &base, 5.0)
                    .await
                    .map_err(|e| e.to_string())
            }
        }
    });
    let models = match models {
        Ok(models) => models,
        Err(exc) => {
            let (_, message) = connections::discovery_error(&listing_error(&exc));
            eprintln!("{message}");
            return 1;
        }
    };
    for m in &models {
        let slug = py_str(m.get("slug"));
        let name = py_str(m.get("name"));
        if name == slug {
            println!("{slug}");
        } else {
            println!("{slug}  ({name})");
        }
    }
    0
}

// ---- check ------------------------------------------------------------------------------------------------------ //

/// Two direct calls: one that needs some reasoning, then one that sends its encrypted
/// reasoning back.
async fn reasoning_round_trip(
    token: &str,
    model: &str,
    api_base: &str,
) -> Result<(bool, String), String> {
    async fn call(
        token: &str,
        model: &str,
        api_base: &str,
        items: Vec<Value>,
    ) -> Result<Value, String> {
        let body = json!({
            "model": model,
            "instructions": "You are a careful assistant.",
            "store": false,
            "stream": true,
            "reasoning": {"effort": "high"},
            "include": ["reasoning.encrypted_content"],
            "input": items,
        });
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .map_err(|e| e.to_string())?;
        let resp = client
            .post(format!("{}/responses", api_base.trim_end_matches('/')))
            .header("Content-Type", "application/json")
            .header("Authorization", format!("Bearer {token}"))
            .header("User-Agent", format!("freehand/{}", agent::VERSION))
            .body(body.to_string())
            .send()
            .await
            .map_err(|e| e.to_string())?;
        let text = resp.text().await.map_err(|e| e.to_string())?;
        let lines: Vec<&[u8]> = text.as_bytes().split(|b| *b == b'\n').collect();
        providers::read_stream(lines, None).map_err(|e| e.to_string())
    }
    fn user(text: &str) -> Value {
        json!({"type": "message", "role": "user",
               "content": [{"type": "input_text", "text": text}]})
    }
    let items = vec![user(
        "A train leaves at 09:47 and arrives at 14:12; a second leg takes 2h55m after a 38-minute wait. \
         At what time does the trip end? Answer with the time only.",
    )];
    let first = call(token, model, api_base, items.clone()).await?;
    let output = first
        .get("output")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let kept: Vec<Value> = output
        .iter()
        .filter(|it| {
            it.get("type").and_then(Value::as_str) == Some("reasoning")
                && truthy(it.get("encrypted_content"))
        })
        .map(|it| {
            let mut kept = Map::new();
            for key in ["type", "id", "summary", "encrypted_content"] {
                if let Some(v) = it.get(key) {
                    kept.insert(key.to_string(), v.clone());
                }
            }
            Value::Object(kept)
        })
        .collect();
    if kept.is_empty() {
        return Ok((
            false,
            "no encrypted reasoning item was returned".to_string(),
        ));
    }
    let answer: Vec<Value> = output
        .iter()
        .filter(|it| it.get("type").and_then(Value::as_str) == Some("message"))
        .map(|it| {
            json!({"type": "message", "role": "assistant",
                   "content": it.get("content").cloned().unwrap_or(json!([]))})
        })
        .collect();
    let mut second_items = items;
    second_items.extend(kept.iter().cloned());
    second_items.extend(answer);
    second_items.push(user("Add 1 hour 5 minutes to that. Time only."));
    let second = call(token, model, api_base, second_items).await?;
    Ok((
        second.get("status").and_then(Value::as_str) == Some("completed"),
        format!(
            "{} item(s) returned and accepted on the next request",
            kept.len()
        ),
    ))
}

fn tool_outputs(items: &[Value], prov_name: &str) -> Vec<String> {
    if prov_name == providers::RESPONSES {
        items
            .iter()
            .filter(|i| i.get("type").and_then(Value::as_str) == Some("function_call_output"))
            .map(|i| py_str(i.get("output")))
            .collect()
    } else if prov_name == providers::ANTHROPIC {
        items
            .iter()
            .filter(|i| i.get("role").and_then(Value::as_str) == Some("user"))
            .filter_map(|i| i.get("content").and_then(Value::as_array))
            .flat_map(|blocks| blocks.iter())
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
            .map(|b| py_str(b.get("content")))
            .collect()
    } else {
        items
            .iter()
            .filter(|i| i.get("role").and_then(Value::as_str) == Some("tool"))
            .map(|i| py_str(i.get("content")))
            .collect()
    }
}

/// Live check of a provider or the ChatGPT sign-in: model list, then a tiny agent run that
/// streams, calls bash, carries reasoning and harness status messages across requests, and
/// finishes.
fn cmd_check(ns: &Namespace) -> i32 {
    let mut ok = true;
    let report = |passed: bool, text: &str, ok: &mut bool| {
        *ok = *ok && passed;
        println!("  {} {text}", if passed { "✓" } else { "✗" });
    };
    let service = ns_str(ns, "service").unwrap_or_default();
    let preset_result = (|| -> Result<Map<String, Value>, String> {
        let mut preset = session::services()
            .get(service)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for (k, v) in session::service_settings(service, None, None)? {
            preset.insert(k, v);
        }
        Ok(preset)
    })();
    let preset = match preset_result {
        Ok(preset) => preset,
        Err(exc) => {
            // an Azure resource: only the person can name it
            if ns_str(ns, "api_base").is_none() {
                eprintln!("{exc} Pass --api-base with the service's address.");
                return 2;
            }
            let mut preset = session::services()
                .get(service)
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            preset.shift_remove("api_base");
            preset
        }
    };
    let model_arg = ns_str(ns, "model").or_else(|| ns_str(ns, "session_model"));
    let mut overrides = Map::new();
    for (key, value) in [
        (
            "provider",
            ns_str(ns, "provider").map(str::to_string).or_else(|| {
                preset
                    .get("provider")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            }),
        ),
        (
            "api_base",
            ns_str(ns, "api_base").map(str::to_string).or_else(|| {
                preset
                    .get("api_base")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            }),
        ),
        (
            "api_key_env",
            ns_str(ns, "api_key_env").map(str::to_string).or_else(|| {
                preset
                    .get("api_key_env")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            }),
        ),
        (
            "model",
            model_arg.map(str::to_string).or_else(|| {
                preset
                    .get("model")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            }),
        ),
    ] {
        if let Some(value) = value.filter(|v| !v.is_empty()) {
            overrides.insert(key.to_string(), json!(value));
        }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let cfg = match session::new_config(&cwd, false, Some(&overrides)) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let prov_name = ns_str(&cfg, "provider")
        .unwrap_or(providers::RESPONSES)
        .to_string();
    let default_base = agent::default_config()
        .get("api_base")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let store = auth::Store::new(None);
    let acct = store.active();
    let acct_map = acct.as_ref().and_then(Value::as_object);
    let use_chatgpt = prov_name == providers::RESPONSES
        && ns_str(&cfg, "api_base")
            .unwrap_or_default()
            .trim_end_matches('/')
            == default_base.trim_end_matches('/')
        && acct_map.is_some_and(|a| truthy(a.get("refresh_token")))
        && !overrides.contains_key("api_key_env");
    let effort = ns_str(ns, "effort").unwrap_or("low");
    let (model, run_cfg) = if use_chatgpt {
        let acct = acct_map.unwrap();
        println!(
            "Freehand {} check: Sign in with ChatGPT as {}",
            agent::VERSION,
            acct.get("email")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| acct
                    .get("subject")
                    .and_then(Value::as_str)
                    .unwrap_or_default())
        );
        println!("  {}", plan_line());
        println!("  This sends a few small requests on your ChatGPT plan.");
        let models = block_on(async {
            let token = store.access_token(false).await.map_err(|e| e.to_string())?;
            auth::list_models(&token, &default_base, 5.0)
                .await
                .map_err(|e| e.to_string())
        });
        let models = match models {
            Ok(models) => models,
            Err(exc) => {
                report(false, &format!("listing models failed: {exc}"), &mut ok);
                return 1;
            }
        };
        let slugs: Vec<String> = models.iter().map(|m| py_str(m.get("slug"))).collect();
        report(
            !slugs.is_empty(),
            &format!(
                "{} models available: {}",
                slugs.len(),
                if slugs.is_empty() {
                    "none".to_string()
                } else {
                    slugs[..slugs.len().min(12)].join(", ")
                }
            ),
            &mut ok,
        );
        let model = model_arg.map(str::to_string).or_else(|| {
            if slugs.iter().any(|s| s == CHECK_MODEL) {
                Some(CHECK_MODEL.to_string())
            } else {
                slugs.first().cloned()
            }
        });
        let Some(model) = model else {
            return 1;
        };
        let run_cfg = json!({"model": model, "reasoning_effort": effort,
                             "auth": "chatgpt", "max_turns": 6});
        (model, run_cfg.as_object().unwrap().clone())
    } else {
        match session::credentials_problem(&cfg) {
            Ok(Some(problem)) => {
                eprintln!("{problem}");
                return 1;
            }
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
            Ok(None) => {}
        }
        let base = ns_str(&cfg, "api_base").unwrap_or_default().to_string();
        let env = ns_str(&cfg, "api_key_env").unwrap_or_default().to_string();
        let key = match providers::request_key(Some(&env)) {
            Ok(key) => key,
            Err(exc) => {
                eprintln!("{exc}");
                return 1;
            }
        };
        println!("Freehand {} check: {prov_name} at {base}", agent::VERSION);
        let listed: Result<Vec<Map<String, Value>>, String> = if prov_name == providers::COPILOT {
            let mut notify = |_: &Value| {};
            match copilot::invoke("models", None, &mut notify, 120.0) {
                Ok(result) => {
                    if let Some(status) = result.get("status") {
                        copilot::remember(status);
                    }
                    Ok(result
                        .get("models")
                        .and_then(Value::as_array)
                        .map(|models| {
                            models
                                .iter()
                                .filter_map(|m| m.as_object().cloned())
                                .collect()
                        })
                        .unwrap_or_default())
                }
                Err(exc) => Err(exc.to_string()),
            }
        } else {
            block_on(session::refresh_models(
                key.as_deref().unwrap_or_default(),
                &base,
                &prov_name,
                60.0,
            ))
        };
        let mut slugs: Vec<String> = Vec::new();
        match listed {
            Ok(listed) => {
                slugs = listed
                    .iter()
                    .map(|m| py_str(m.get("slug")))
                    .filter(|s| !s.is_empty())
                    .collect();
                report(
                    !slugs.is_empty(),
                    &format!(
                        "{} models listed (sample: {})",
                        slugs.len(),
                        if slugs.is_empty() {
                            "none".to_string()
                        } else {
                            slugs[..slugs.len().min(6)].join(", ")
                        }
                    ),
                    &mut ok,
                );
            }
            Err(exc) => println!("  · model list skipped ({exc})"),
        }
        let model = ns_str(&cfg, "model")
            .map(str::to_string)
            .or_else(|| slugs.first().cloned())
            .unwrap_or_default();
        if model.is_empty() {
            eprintln!("Pass --model MODEL (none configured and model list returned none).");
            return 1;
        }
        let mut run_cfg = cfg.clone();
        run_cfg.insert("model".to_string(), json!(model));
        run_cfg.insert("reasoning_effort".to_string(), json!(effort));
        run_cfg.insert("max_turns".to_string(), json!(6));
        (model, run_cfg)
    };

    println!("  model for the run: {model} (reasoning effort {effort})");
    let events = std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::<
        String,
        usize,
    >::new()));
    let td = std::env::temp_dir().join(format!(
        "freehand-check-{}-{}",
        std::process::id(),
        (now_s() * 1000.0) as u64
    ));
    let sdir = td.join("session");
    let work = td.join("work");
    let _ = std::fs::create_dir_all(&sdir);
    let _ = std::fs::create_dir_all(&work);
    let _ = std::fs::write(work.join("check_token.txt"), "ok\n");
    let _ = std::fs::write(sdir.join("prompt.md"), agent::PROMPT_MD);
    let _ = std::fs::write(
        sdir.join("task.md"),
        format!(
            "{}{CHECK_TASK}\n",
            session::context_block(&work, 40000, false, None)
        ),
    );
    let mut run_cfg = run_cfg;
    run_cfg.insert(
        "workdir".to_string(),
        json!(work.to_string_lossy().into_owned()),
    );
    let _ = std::fs::write(sdir.join("config.json"), Value::Object(run_cfg).to_string());
    let mut check_agent = Agent::new(sdir.clone());
    check_agent.log_to_stderr = false;
    {
        let events = events.clone();
        check_agent.set_stream_listener(Some(Box::new(move |kind: &str, _data: &Value| {
            *events.lock().unwrap().entry(kind.to_string()).or_insert(0) += 1;
        })));
    }
    let rc = block_on(check_agent.run()).unwrap_or(1);
    let meta: Map<String, Value> = crate::osutil::read_text(&sdir.join(".state").join("meta.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    let items: Vec<Value> = crate::osutil::read_text(&sdir.join("transcript.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("items").and_then(Value::as_array).cloned())
        .unwrap_or_default();
    let _ = std::fs::remove_dir_all(&td);

    let status = py_str(meta.get("status"));
    let model_calls = meta.get("model_calls").and_then(Value::as_i64).unwrap_or(0);
    let done = status == "done";
    report(
        done,
        &format!(
            "agent run: status {status} after {model_calls} model calls{}",
            if done {
                String::new()
            } else {
                format!(
                    " — {}",
                    py_str(meta.get("finish_summary"))
                        .chars()
                        .take(600)
                        .collect::<String>()
                )
            }
        ),
        &mut ok,
    );
    let events = events.lock().unwrap();
    let completed = events.get("response.completed").copied().unwrap_or(0);
    let item_done = events
        .get("response.output_item.done")
        .copied()
        .unwrap_or(0);
    let total_events: usize = events.values().sum();
    drop(events);
    report(
        completed >= 1 && item_done >= 1,
        &format!("streaming: {completed} completed responses, {total_events} events"),
        &mut ok,
    );
    let outputs = tool_outputs(&items, &prov_name);
    report(
        outputs.iter().any(|o| o.contains("freehand-check")),
        "function tool call (bash) accepted and executed",
        &mut ok,
    );
    if use_chatgpt {
        let (passed, detail) = match block_on(async {
            let token = store.access_token(false).await.map_err(|e| e.to_string())?;
            reasoning_round_trip(&token, &model, &default_base).await
        }) {
            Ok(result) => result,
            Err(exc) => (false, format!("failed: {exc}")),
        };
        report(
            passed,
            &format!("encrypted reasoning round trip: {detail}"),
            &mut ok,
        );
        let developer = items
            .iter()
            .filter(|i| i.get("role").and_then(Value::as_str) == Some("developer"))
            .count();
        report(
            developer > 0 && done && model_calls >= 2,
            &format!("developer-role status messages accepted ({developer} in the transcript)"),
            &mut ok,
        );
    } else {
        report(
            done && model_calls >= 2,
            &format!("multi-turn tool + status round trip accepted ({model_calls} model calls)"),
            &mut ok,
        );
    }
    println!(
        "  tokens: input {} (cached {}), output {}",
        commas(
            meta.get("input_tokens")
                .and_then(Value::as_i64)
                .unwrap_or(0)
        ),
        commas(
            meta.get("cached_tokens")
                .and_then(Value::as_i64)
                .unwrap_or(0)
        ),
        commas(
            meta.get("output_tokens")
                .and_then(Value::as_i64)
                .unwrap_or(0)
        )
    );
    println!(
        "{}",
        if ok && rc == 0 {
            "All checks passed."
        } else {
            "Some checks failed."
        }
    );
    if ok && rc == 0 {
        0
    } else {
        1
    }
}

// ---- headless runs (ui.run_headless) ---------------------------------------------------------------------------- //

const JSON_SCHEMA: i64 = 1; // of the events `-p --json` prints; raised when an event changes its meaning or loses a field

fn emit_json(obj: &Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{}", obj);
    let _ = out.flush();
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

fn cost_text(agent: &Agent, long: bool) -> String {
    let m = &agent.meta;
    if m.get("cost_known") == Some(&Value::Bool(false))
        || m.get("input_tokens").and_then(Value::as_i64).unwrap_or(0) == 0
    {
        return String::new();
    }
    let cost = m.get("cost_usd").and_then(Value::as_f64).unwrap_or(0.0);
    if m.get("auth").and_then(Value::as_str) == Some("chatgpt") {
        format!("≈${cost:.2}{}", if long { " at API prices" } else { "" })
    } else {
        format!("${cost:.2}")
    }
}

fn status_text(agent: &Agent) -> String {
    let (m, cfg) = (&agent.meta, &agent.cfg);
    let input = m.get("input_tokens").and_then(Value::as_f64).unwrap_or(0.0);
    let cached = m
        .get("cached_tokens")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let cached = if input > 0.0 {
        format!(" ({:.0}% cached)", 100.0 * cached / input)
    } else {
        String::new()
    };
    let cost = cost_text(agent, true);
    let cost = if cost.is_empty() {
        String::new()
    } else {
        format!(" · {cost}")
    };
    let last = m
        .get("last_context_tokens")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let used = match cfg.get("context_window").and_then(Value::as_f64) {
        Some(window) if window > 0.0 => {
            format!(
                "{}/{} ({:.0}%)",
                kfmt(last),
                kfmt(window),
                100.0 * last / window
            )
        }
        _ => kfmt(last),
    };
    format!(
        "{} · {} · context {used} · session in {}{cached} out {}{cost}",
        py_str(cfg.get("model")),
        py_str(cfg.get("reasoning_effort")),
        kfmt(input),
        kfmt(
            m.get("output_tokens")
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
        )
    )
}

/// Run a session without the interface. A new one works on its task.md; with *message* an
/// earlier one gets that as its next message (*overrides*: the model and effort for this run)
/// and ends when the model replies.
fn run_headless(
    session_dir: &Path,
    as_json: bool,
    message: Option<String>,
    overrides: &Map<String, Value>,
) -> (i32, String) {
    let mut agent = Agent::new(session_dir.to_path_buf());
    agent.log_to_stderr = false;
    // Agent.__init__ keeps DEFAULT_CONFIG["workdir"] ("/app") until start()/run() reads config.json.
    let saved_cfg: Map<String, Value> = crate::osutil::read_text(&session_dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    let workdir = saved_cfg
        .get("workdir")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    hooks::attach(&mut agent, session_dir, &workdir);
    if as_json {
        agent.set_observer(Some(Box::new(|kind: &str, data: &Value| {
            // ui.JsonEvents, exactly.
            match kind {
                "stream" => {
                    let name = match data.get("event").and_then(Value::as_str) {
                        Some("response.output_text.delta") => Some("text"),
                        Some("response.reasoning_summary_text.delta") => Some("reasoning"),
                        _ => None,
                    };
                    if let Some(name) = name {
                        emit_json(&json!({
                            "type": name,
                            "delta": data.get("data").and_then(|d| d.get("delta")).cloned().unwrap_or(json!("")),
                        }));
                    }
                }
                "model_call" => emit_json(&json!({
                    "type": "model_call",
                    "turn": data.get("turn").cloned().unwrap_or(Value::Null),
                })),
                "tool_start" => emit_json(&json!({
                    "type": "tool_start",
                    "name": data.get("name").cloned().unwrap_or(Value::Null),
                    "args": data.get("args").cloned().unwrap_or(Value::Null),
                })),
                "tool_end" => emit_json(&json!({
                    "type": "tool_end",
                    "name": data.get("name").cloned().unwrap_or(Value::Null),
                    "result": py_str(data.get("result")),
                })),
                "transcript_edit" => {
                    let mut obj = Map::new();
                    obj.insert("type".to_string(), json!("context_edit"));
                    if let Some(data) = data.as_object() {
                        for (k, v) in data {
                            obj.insert(k.clone(), v.clone());
                        }
                    }
                    emit_json(&Value::Object(obj));
                }
                "retry" | "transport_fallback" | "compaction_start" | "compaction"
                | "compaction_failed" => {
                    let mut obj = Map::new();
                    obj.insert("type".to_string(), json!(kind));
                    if let Some(data) = data.as_object() {
                        for (k, v) in data {
                            obj.insert(k.clone(), v.clone());
                        }
                    }
                    emit_json(&Value::Object(obj));
                }
                _ => {}
            }
        })));
        emit_json(&json!({
            "type": "session",
            "schema": JSON_SCHEMA,
            "id": session_dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            "path": session_dir.to_string_lossy(),
            "version": agent::VERSION,
            "resumed": message.is_some(),
        }));
    }
    let renderer = if as_json {
        None
    } else {
        // ui.Renderer on stderr: the thread, Markdown replies, tool branches, spinner.
        let settings = session::load_settings();
        let theme = style::detect(Some(&py_str(settings.get("theme"))));
        let mut ctx = ui::RenderCtx::new(style::palette(&theme), &theme, false, false, &workdir);
        if let Ok((w, h)) = crossterm::terminal::size() {
            ctx.width = w as usize;
            ctx.height = h as usize;
        }
        let color = std::io::IsTerminal::is_terminal(&std::io::stderr());
        let console =
            std::sync::Arc::new(std::sync::Mutex::new(ui::LogConsole::stderr(ctx, color)));
        let thinking = {
            let value = py_str(settings.get("show_thinking"));
            if value.is_empty() {
                "titles".to_string()
            } else {
                value
            }
        };
        let renderer = std::sync::Arc::new(std::sync::Mutex::new(ui::Renderer::new(
            console, false, &thinking,
        )));
        renderer.lock().unwrap().server = ui::urlparse_host(&py_str(saved_cfg.get("api_base")));
        let observer_renderer = renderer.clone();
        agent.set_observer(Some(Box::new(move |kind: &str, data: &Value| {
            observer_renderer.lock().unwrap().observe(kind, data);
        })));
        Some(renderer)
    };

    let token = agent.cancel_token();
    let outcome = block_on(async {
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            token.cancel();
        });
        match message {
            None => match agent.run().await {
                Ok(rc) => Ok((
                    rc,
                    py_str(agent.meta.get("status")),
                    agent
                        .meta
                        .get("finish_summary")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                )),
                Err(e) => Err(e),
            },
            Some(message) => {
                if let Err(e) = agent.start() {
                    return Ok((2, "error".to_string(), Some(e)));
                }
                // A resumed run may select another model. Recompute its inferred
                // context window without changing the saved session defaults.
                session::apply_run_overrides(&mut agent.cfg, overrides);
                let problem = session::credentials_problem(&agent.cfg).ok().flatten();
                if let Some(problem) = problem {
                    eprintln!("{problem}");
                    if as_json {
                        emit_json(&json!({
                            "type": "result",
                            "status": "error",
                            "summary": problem,
                            "session": session_dir.to_string_lossy(),
                        }));
                    }
                    return Ok((2, String::new(), None));
                }
                // a slash command that is a message is sent as the text it stands for, as the
                // terminal sends it
                let trusted = agent.cfg.get("project_instructions") != Some(&Value::Bool(false));
                let message =
                    usercommands::expand(&workdir, &message, trusted, &ui::command_names())
                        .unwrap_or(message);
                // leaves the session idle, for the next message
                match agent.submit(&message, Vec::new(), true, false).await {
                    Ok((status, summary)) => {
                        let rc = if matches!(status.as_str(), "error" | "stopped_usage_limit") {
                            1
                        } else {
                            0
                        };
                        Ok((rc, status, Some(summary)))
                    }
                    Err(e) => Err(e),
                }
            }
        }
    });
    let (rc, status, summary) = match outcome {
        Ok(result) => result,
        Err(agent::AgentError::Cancelled) => {
            if let Some(renderer) = &renderer {
                let mut renderer = renderer.lock().unwrap();
                renderer.settle(false);
                renderer.close_line();
            }
            agent.interrupted();
            agent.finish("interrupted", "interrupted by the user");
            return (130, String::new());
        }
        Err(e) => {
            eprintln!("{e}");
            return (1, String::new());
        }
    };
    if status.is_empty() {
        return (rc, String::new());
    }
    if as_json {
        let usage: Map<String, Value> = [
            "model_calls",
            "tool_calls",
            "input_tokens",
            "cached_tokens",
            "cache_write_tokens",
            "output_tokens",
            "cost_usd",
        ]
        .iter()
        .map(|k| {
            (
                k.to_string(),
                agent.meta.get(*k).cloned().unwrap_or(Value::Null),
            )
        })
        .collect();
        emit_json(&json!({
            "type": "result",
            "status": status,
            "summary": summary,
            "session": session_dir.to_string_lossy(),
            "model": agent.cfg.get("model").cloned().unwrap_or(Value::Null),
            "usage": usage,
        }));
        return (rc, String::new());
    }
    if let Some(renderer) = &renderer {
        let mut renderer = renderer.lock().unwrap();
        renderer.settle(true);
        renderer.close_line();
        renderer.gap("done", false);
    }
    eprintln!(
        "{} · {status} · session {}",
        status_text(&agent),
        session_dir.display()
    );
    (rc, summary.unwrap_or_default())
}

/// Headless: one task, activity on stderr, the model's final reply on stdout. With *cont* or
/// *resume* the task is the next message of an earlier session; `-` reads the task from
/// standard input.
fn run_print(
    task: &str,
    cwd: &Path,
    overrides: &Map<String, Value>,
    as_json: bool,
    cont: bool,
    resume: Option<&str>,
) -> i32 {
    let mut task = task.to_string();
    if task.trim() == "-" {
        task = String::new();
        let _ = std::io::stdin().read_to_string(&mut task);
    }
    if task.trim().is_empty() {
        eprintln!("No task: give it after -p, or use `-p -` and write it to standard input.");
        return 2;
    }
    let mut dir: Option<PathBuf> = None;
    if let Some(resume) = resume.filter(|r| !r.is_empty()) {
        match session::find(resume) {
            Some(found) => dir = Some(found),
            None => {
                eprintln!(
                    "No single session matches {} (see `freehand sessions --all`).",
                    py_repr(resume)
                );
                return 2;
            }
        }
    } else if cont || resume.is_some() {
        let found = session::for_cwd(cwd, false);
        if let Some(first) = found.first() {
            dir = first.get("path").and_then(Value::as_str).map(PathBuf::from);
        } else {
            eprintln!("No earlier session in this directory; starting a new one.");
        }
    }
    let (rc, summary) = if let Some(dir) = dir {
        let bound: Vec<&str> = ["provider", "api_base", "api_key_env"]
            .into_iter()
            .filter(|k| overrides.contains_key(*k))
            .collect();
        if !bound.is_empty() {
            // a session keeps the API it was started with
            let flags: Vec<String> = bound
                .iter()
                .map(|k| format!("--{}", k.replace('_', "-")))
                .collect();
            eprintln!("Ignored for a resumed session: {}.", flags.join(", "));
        }
        let kept: Map<String, Value> = overrides
            .iter()
            .filter(|(k, _)| !bound.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        run_headless(&dir, as_json, Some(task.trim().to_string()), &kept)
    } else {
        let trusted = session::trust(cwd) == Some(true);
        if !trusted
            && (!session::project_files(cwd).is_empty()
                || session::skills(cwd, true) != session::skills(cwd, false))
        {
            // Nobody is asked here, so without this line the project's instructions would just
            // quietly be missing.
            eprintln!("{UNTRUSTED_HEADLESS}");
        }
        let dir = match session::create(Some(cwd), false, Some(overrides), true, None, false) {
            Ok(dir) => dir,
            Err(e) => {
                eprintln!("{e}");
                return 2;
            }
        };
        let mut probe = Agent::new(dir.clone());
        probe.load_config();
        let problem = session::credentials_problem(&probe.cfg).ok().flatten();
        if let Some(problem) = problem {
            // before any request: the service would only answer 401
            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(crate::calltrace::trace_dir(&dir));
            eprintln!("{problem}");
            if as_json {
                // a script reading the events still gets its result line
                emit_json(&json!({"type": "result", "status": "error", "summary": problem}));
            }
            return 2;
        }
        // a slash command that is a message (yours, a trusted project's, a skill, /init,
        // /review) is sent as the text it stands for, as the terminal sends it
        let task = usercommands::expand(cwd, task.trim(), trusted, &ui::command_names())
            .unwrap_or_else(|| task.trim().to_string());
        let _ = std::fs::write(
            dir.join("task.md"),
            format!(
                "{}{task}\n",
                session::context_block(cwd, 40000, trusted, None)
            ),
        );
        run_headless(&dir, as_json, None, &Map::new())
    };
    if !summary.is_empty() {
        // the answer is what stdout is for: `x=$(freehand -p ...)` must not take an error for one
        if rc == 0 {
            println!("{summary}");
        } else {
            eprintln!("{summary}");
        }
    }
    rc
}

fn run_interactive(cwd: &Path, ns: &Namespace, overrides: &Map<String, Value>) -> i32 {
    if !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        eprintln!(
            "The interactive session needs a terminal; use `freehand -p \"<task>\"` for scripts."
        );
        return 2;
    }
    let resume = ns.get("resume").and_then(Value::as_str);
    let mut dir = if ns_bool(ns, "cont") || resume.is_some() {
        ui::pick_session(cwd, resume.filter(|r| !r.is_empty()), ns_bool(ns, "cont"))
    } else {
        None
    };
    let resumed = dir.is_some();
    if let Some(found) = &dir {
        if ns_bool(ns, "fork") {
            // --fork: go on in a copy; the session picked stays as it was
            let before = found
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            match session::fork(found, None, None, None) {
                Ok(forked) => {
                    eprintln!(
                        "Forked {before} into {}.",
                        forked
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default()
                    );
                    dir = Some(forked);
                }
                Err(exc) => {
                    eprintln!("{exc}");
                    return 1;
                }
            }
        }
    }
    let dir = match dir {
        Some(dir) => dir,
        None => {
            if session::trust(cwd).is_none() && ui::ask_trust(cwd).is_none() {
                return 0;
            }
            match session::create(Some(cwd), true, Some(overrides), true, None, false) {
                Ok(dir) => dir,
                Err(exc) => {
                    eprintln!("{exc}");
                    return 1;
                }
            }
        }
    };
    let first = ns_str(ns, "first").map(str::to_string);
    let mut app = match ui::Interactive::new(&dir, cwd, first, overrides.clone()) {
        Ok(app) => app,
        Err(exc) => {
            eprintln!("{exc}");
            return 1;
        }
    };
    if resumed {
        let bound: Vec<&str> = ["provider", "api_base", "api_key_env"]
            .into_iter()
            .filter(|k| overrides.contains_key(*k))
            .collect();
        if !bound.is_empty() {
            // the transcript is in the session's provider format
            eprintln!(
                "Ignored for a resumed session: {}.",
                bound
                    .iter()
                    .map(|k| format!("--{}", k.replace('_', "-")))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        for (key, value) in overrides {
            if !bound.contains(&key.as_str()) {
                app.agent
                    .lock()
                    .unwrap()
                    .cfg
                    .insert(key.clone(), value.clone());
            }
        }
    }
    app.run()
}

// ---- sessions / trace / skills ---------------------------------------------------------------------------------- //

fn local_ymd_hm(epoch_s: f64) -> String {
    #[cfg(unix)]
    unsafe {
        let t: i64 = epoch_s as i64;
        let mut tm: libc::tm = std::mem::zeroed();
        if !libc::localtime_r(&t as *const i64 as *const _, &mut tm).is_null() {
            return format!(
                "{:04}-{:02}-{:02} {:02}:{:02}",
                tm.tm_year + 1900,
                tm.tm_mon + 1,
                tm.tm_mday,
                tm.tm_hour,
                tm.tm_min
            );
        }
    }
    #[cfg(not(unix))]
    let _ = epoch_s;
    String::new()
}

fn cmd_sessions(ns: &Namespace) -> i32 {
    let action = ns_str(ns, "action").unwrap_or("list");
    if action == "rm" || action == "export" {
        let id = ns_str(ns, "id");
        let dir = id.and_then(session::find);
        let Some(dir) = dir else {
            eprintln!(
                "No single session matches {} (see `freehand sessions`).",
                py_repr(id.unwrap_or_default())
            );
            return 1;
        };
        if action == "export" {
            let output = ns_str(ns, "output");
            let html = ns_bool(ns, "html")
                || output.is_some_and(|o| {
                    let lower = o.to_lowercase();
                    lower.ends_with(".html") || lower.ends_with(".htm")
                });
            let text = if html {
                export::export_html(&dir)
            } else {
                session::export_markdown(&dir, 60)
            };
            if let Some(output) = output {
                if std::fs::write(output, &text).is_err() {
                    eprintln!("Could not write {output}.");
                    return 1;
                }
                println!("Exported to {output}");
            } else {
                println!("{text}");
            }
            return 0;
        }
        if !ns_bool(ns, "yes") {
            let title = session::info(&dir)
                .get("title")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("untitled")
                .to_string();
            print!(
                "Delete session {} ({title})? [y/N] ",
                dir.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            );
            let _ = std::io::stdout().flush();
            let mut line = String::new();
            match std::io::stdin().read_line(&mut line) {
                Ok(0) | Err(_) => {
                    eprintln!("No answer; nothing was deleted (use -y).");
                    return 1;
                }
                Ok(_) => {}
            }
            if line.trim().to_lowercase() != "y" {
                return 1;
            }
        }
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let _guard = match session::locked(&dir) {
            Ok(guard) => guard,
            Err(exc) => {
                eprintln!("{exc}");
                return 1;
            }
        };
        if let Err(exc) = safepath::remove(&session::sessions_dir(), &dir) {
            eprintln!("{exc}");
            return 1;
        }
        let trace = crate::calltrace::trace_dir(&dir);
        if let Some(parent) = trace.parent() {
            let _ = safepath::remove(parent, &trace);
        }
        println!("Deleted {name}");
        return 0;
    }
    let mut rows = session::all_sessions();
    if !ns_bool(ns, "all") {
        let cwd = std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        rows.retain(|r| r.get("cwd").and_then(Value::as_str) == Some(cwd.as_str()));
    }
    let limit = ns_i64(ns, "limit").max(0) as usize;
    for row in rows.iter().take(limit) {
        let meta = row.get("meta").and_then(Value::as_object);
        let when = local_ymd_hm(row.get("updated").and_then(Value::as_f64).unwrap_or(0.0));
        let where_ = if ns_bool(ns, "all") {
            format!("  {}", py_str(row.get("cwd")))
        } else {
            String::new()
        };
        let title = row
            .get("title")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("(untitled)");
        println!(
            "{}  {when}  {:>4} calls  {:>6.2}M in  {}{where_}",
            py_str(row.get("id")),
            meta.and_then(|m| m.get("model_calls"))
                .and_then(Value::as_i64)
                .unwrap_or(0),
            meta.and_then(|m| m.get("input_tokens"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
                / 1e6,
            title.chars().take(60).collect::<String>()
        );
    }
    if rows.is_empty() {
        println!(
            "{}",
            if ns_bool(ns, "all") {
                "No sessions yet."
            } else {
                "No sessions here yet."
            }
        );
    }
    0
}

/// What every model call of a session was sent and got back, from its log/trace (see
/// runtime/calltrace.py).
fn cmd_trace(ns: &Namespace) -> i32 {
    let id = ns_str(ns, "id");
    let dir = match id {
        Some(id) => session::find(id),
        None => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            session::for_cwd(&cwd, false)
                .first()
                .and_then(|r| r.get("path").and_then(Value::as_str).map(PathBuf::from))
        }
    };
    let Some(dir) = dir else {
        eprintln!(
            "{}",
            match id {
                Some(id) => format!(
                    "No single session matches {} (see `freehand sessions`).",
                    py_repr(id)
                ),
                None => "No session here yet (pass a session ID).".to_string(),
            }
        );
        return 1;
    };
    let name = dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let trace_dir = crate::calltrace::trace_dir(&dir);
    let reader = crate::calltrace::Reader::new(&trace_dir);
    if reader.requests.is_empty() {
        eprintln!(
            "{name} has no call trace: sessions record one from this version of Freehand on."
        );
        return 1;
    }
    if let Some(request) = ns.get("request").and_then(Value::as_i64) {
        if !reader.requests.contains_key(&request) {
            eprintln!(
                "No request {request}; this session has 1 to {}.",
                reader.requests.keys().max().copied().unwrap_or(0)
            );
            return 1;
        }
        let body = reader.body(request).unwrap_or(Value::Null);
        let text = format!("{}\n", json_indent1(&body));
        if let Some(output) = ns_str(ns, "output") {
            let _ = std::fs::write(output, &text);
            println!(
                "Request {request} written to {output}{}",
                if reader.check(request) {
                    ""
                } else {
                    " (it does NOT match the recorded hash)"
                }
            );
        } else {
            print!("{text}");
        }
        return 0;
    }
    if ns_bool(ns, "verify") {
        let mut numbers: Vec<i64> = reader.requests.keys().copied().collect();
        numbers.sort();
        let bad: Vec<i64> = numbers
            .iter()
            .copied()
            .filter(|n| !reader.check(*n))
            .collect();
        println!(
            "{} of {} requests rebuild exactly as sent{}",
            numbers.len() - bad.len(),
            numbers.len(),
            if bad.is_empty() {
                String::new()
            } else {
                format!(
                    "; these do not: {}",
                    bad.iter()
                        .map(|n| n.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
        );
        return if bad.is_empty() { 0 } else { 1 };
    }
    let mut edits: std::collections::HashMap<i64, Vec<&Value>> = std::collections::HashMap::new();
    for edit in &reader.edits {
        if let Some(turn) = edit.get("turn").and_then(Value::as_i64) {
            edits.entry(turn).or_default().push(edit);
        }
    }
    let size: u64 = std::fs::read_dir(&trace_dir)
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0);
    let failed = reader
        .responses
        .values()
        .flat_map(|rs| rs.iter())
        .filter(|x| x.get("ok") != Some(&Value::Bool(true)))
        .count();
    let edit_count: usize = edits.values().map(|v| v.len()).sum();
    println!(
        "{name} · {} requests ({failed} failed) · {edit_count} context edits · trace {:.1} MB",
        reader.requests.len(),
        size as f64 / 1e6
    );
    println!(
        "{:>4}  {:>4}  {:>5}  {:>4}  outcome",
        "#", "turn", "items", "new"
    );
    let mut numbers: Vec<i64> = reader.requests.keys().copied().collect();
    numbers.sort();
    for n in numbers {
        let rec = &reader.requests[&n];
        let turn = rec.get("turn").and_then(Value::as_i64).unwrap_or(0);
        if let Some(turn_edits) = edits.remove(&(turn - 1)) {
            for edit in turn_edits {
                // an edit recorded in turn t is first sent with turn t + 1
                println!(
                    "      edit ({}): {} items removed, {} written, {} in the transcript after it",
                    py_str(edit.get("when")),
                    edit.get("removed")
                        .and_then(Value::as_array)
                        .map(|a| a.len())
                        .unwrap_or(0),
                    edit.get("added")
                        .and_then(Value::as_array)
                        .map(|a| a.len())
                        .unwrap_or(0),
                    edit.get("after")
                        .and_then(Value::as_array)
                        .map(|a| a.len())
                        .unwrap_or(0)
                );
            }
        }
        let outcome = reader
            .responses
            .get(&n)
            .and_then(|rs| rs.last())
            .cloned()
            .unwrap_or_else(|| json!({}));
        let usage = outcome.get("usage").cloned().unwrap_or(json!({}));
        let what = if outcome.get("ok") == Some(&Value::Bool(true)) {
            format!(
                "ok · {} in, {} out",
                commas(
                    usage
                        .get("input_tokens")
                        .and_then(Value::as_i64)
                        .unwrap_or(0)
                ),
                commas(
                    usage
                        .get("output_tokens")
                        .and_then(Value::as_i64)
                        .unwrap_or(0)
                )
            )
        } else if outcome.as_object().is_some_and(|o| !o.is_empty()) {
            format!(
                "failed: {}",
                outcome
                    .get("status")
                    .filter(|v| truthy(Some(v)))
                    .map(|v| py_str(Some(v)))
                    .or_else(|| outcome
                        .get("error_type")
                        .filter(|v| truthy(Some(v)))
                        .map(|v| py_str(Some(v))))
                    .unwrap_or_else(|| "no answer".to_string())
            )
        } else {
            "no outcome (cut short)".to_string()
        };
        println!(
            "{n:>4}  {turn:>4}  {:>5}  {:>4}  {what}",
            rec.get("items").and_then(Value::as_i64).unwrap_or(0),
            rec.get("add")
                .and_then(Value::as_array)
                .map(|a| a.len())
                .unwrap_or(0)
        );
    }
    println!(
        "freehand trace ID --request N prints a request exactly as sent; --verify checks them all."
    );
    0
}

/// json.dumps(value, indent=1, ensure_ascii=False).
fn json_indent1(value: &Value) -> String {
    fn write(value: &Value, depth: usize, out: &mut String) {
        match value {
            Value::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                let mut first = true;
                for (k, v) in map {
                    if !first {
                        out.push_str(",\n");
                    }
                    first = false;
                    out.push_str(&" ".repeat(depth + 1));
                    out.push_str(&serde_json::to_string(k).unwrap_or_default());
                    out.push_str(": ");
                    write(v, depth + 1, out);
                }
                out.push('\n');
                out.push_str(&" ".repeat(depth));
                out.push('}');
            }
            Value::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                let mut first = true;
                for item in items {
                    if !first {
                        out.push_str(",\n");
                    }
                    first = false;
                    out.push_str(&" ".repeat(depth + 1));
                    write(item, depth + 1, out);
                }
                out.push('\n');
                out.push_str(&" ".repeat(depth));
                out.push(']');
            }
            other => out.push_str(&other.to_string()),
        }
    }
    let mut out = String::new();
    write(value, 0, &mut out);
    out
}

/// The skills a session started here would be told about, and where they are looked for.
fn cmd_skills(_ns: &Namespace) -> i32 {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let trusted = session::trust(&cwd) == Some(true);
    let found = session::skills(&cwd, trusted);
    for skill in &found {
        println!(
            "{}  {}\n    {}",
            py_str(skill.get("name")),
            py_str(skill.get("description"))
                .chars()
                .take(100)
                .collect::<String>(),
            py_str(skill.get("path"))
        );
    }
    if found.is_empty() {
        println!(
            "No skills. A skill is a directory with a SKILL.md that opens with `name:` and `description:`, in:"
        );
        for dir in session::skill_dirs(&cwd, trusted) {
            println!("  {}", dir.display());
        }
    }
    if !trusted {
        println!("This folder is not trusted, so its own skills are left out.");
    }
    0
}

// ---- mcp / acp / web -------------------------------------------------------------------------------------- //

/// The person's MCP servers: list, add, remove; and what the model runs from bash: tools, call.
fn cmd_mcp(ns: &Namespace) -> i32 {
    let settings = match session::read_settings() {
        Ok(settings) => settings,
        Err(e) => {
            eprintln!("{}", e.0);
            return 2;
        }
    };
    let raw = settings
        .get("mcp_servers")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut known = mcp::servers(&settings);
    let action = ns_str(ns, "action").unwrap_or("list");
    if matches!(action, "list" | "tools" | "call") {
        if let Some(session_dir) =
            std::env::var_os("FREEHAND_SESSION").filter(|dir| !dir.is_empty())
        {
            match acp_mcp::servers(&settings, Path::new(&session_dir)) {
                Ok(overlaid) => known = overlaid,
                Err(exc) => {
                    eprintln!("{exc}");
                    return 1;
                }
            }
        }
    }
    if action == "list" {
        for (name, spec) in &known {
            let tag = if truthy(spec.get("persistent")) {
                " (persistent)"
            } else {
                ""
            };
            let label = if spec.contains_key("_acp_socket") {
                "ACP session server".to_string()
            } else {
                mcp::describe(spec)
            };
            println!("{name}  {label}{tag}");
        }
        if known.is_empty() {
            println!(
                "No MCP servers. Add one with `freehand mcp add NAME -- COMMAND [ARGS...]` or \
                 `freehand mcp add NAME --url URL`."
            );
        }
        return 0;
    }
    if action == "add" {
        let mut pairs: std::collections::HashMap<&str, Map<String, Value>> =
            std::collections::HashMap::new();
        for (kind, dest) in [("env", "env"), ("headers", "header")] {
            let items: Vec<String> = ns
                .get(dest)
                .and_then(Value::as_array)
                .map(|a| a.iter().map(|v| py_str(Some(v))).collect())
                .unwrap_or_default();
            if let Some(bad) = items.iter().find(|i| !i.contains('=')) {
                eprintln!("{} is not NAME=VALUE.", py_repr(bad));
                return 2;
            }
            let map: Map<String, Value> = items
                .iter()
                .filter_map(|i| i.split_once('='))
                .map(|(k, v)| (k.to_string(), json!(v)))
                .collect();
            pairs.insert(kind, map);
        }
        let server = ns_str(ns, "server").unwrap_or_default();
        let name_ok = !server.is_empty()
            && server
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric())
            && server
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
        if !name_ok {
            eprintln!("A server's name is letters, digits, `_`, `.` and `-`.");
            return 2;
        }
        let argv: Vec<String> = ns
            .get("argv")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| py_str(Some(v))).collect())
            .unwrap_or_default();
        let url = ns_str(ns, "url").filter(|s| !s.is_empty());
        if url.is_some() == !argv.is_empty() {
            eprintln!("Give either --url URL or, after `--`, the command that starts the server.");
            return 2;
        }
        let mut spec = Map::new();
        if let Some(url) = url {
            spec.insert("url".to_string(), json!(url));
            if let Some(headers) = pairs.get("headers").filter(|h| !h.is_empty()) {
                spec.insert("headers".to_string(), Value::Object(headers.clone()));
            }
        } else {
            spec.insert("command".to_string(), json!(argv[0]));
            spec.insert(
                "args".to_string(),
                Value::Array(argv[1..].iter().map(|a| json!(a)).collect()),
            );
            if let Some(env) = pairs.get("env").filter(|e| !e.is_empty()) {
                spec.insert("env".to_string(), Value::Object(env.clone()));
            }
            if ns_bool(ns, "persistent") {
                spec.insert("persistent".to_string(), json!(true));
            }
        }
        let mut updated = raw.clone();
        updated.insert(server.to_string(), Value::Object(spec.clone()));
        if let Err(e) = session::save_setting("mcp_servers", Value::Object(updated)) {
            eprintln!("{e}");
            return 1;
        }
        println!(
            "Added {server}: {}\nNew sessions are told about it; `freehand mcp tools {server}` checks that it answers.",
            mcp::describe(&spec)
        );
        return 0;
    }
    if action == "remove" {
        let server = ns_str(ns, "server").unwrap_or_default();
        if !raw.contains_key(server) {
            eprintln!("No MCP server is called {}.", py_repr(server));
            return 1;
        }
        let updated: Map<String, Value> = raw.into_iter().filter(|(k, _)| k != server).collect();
        if let Err(e) = session::save_setting("mcp_servers", Value::Object(updated)) {
            eprintln!("{e}");
            return 1;
        }
        println!("Removed {server}.");
        return 0;
    }
    let server = ns_str(ns, "server").unwrap_or_default();
    let Some((_, spec)) = known.iter().find(|(name, _)| name == server) else {
        eprintln!(
            "No MCP server is called {}{}",
            py_repr(server),
            if known.is_empty() {
                "; none is set up (`freehand mcp add`).".to_string()
            } else {
                format!(
                    "; there are: {}.",
                    known
                        .iter()
                        .map(|(name, _)| name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
        );
        return 2;
    };
    let spec = spec.clone();
    if action == "_daemon" {
        return mcp::serve_daemon(server, &spec, mcp::DAEMON_IDLE_S);
    }
    let arguments = if action == "call" {
        let text = if ns_str(ns, "arguments") == Some("-") {
            let mut text = String::new();
            let _ = std::io::stdin().read_to_string(&mut text);
            text
        } else {
            ns_str(ns, "arguments").unwrap_or("{}").to_string()
        };
        let parsed: Result<Value, _> =
            serde_json::from_str(if text.is_empty() { "{}" } else { &text });
        match parsed {
            Ok(Value::Object(arguments)) => arguments,
            Ok(_) => {
                eprintln!(
                    "The arguments must be a JSON object, e.g. '{{\"path\": \"README.md\"}}'."
                );
                return 2;
            }
            Err(exc) => {
                eprintln!("The arguments are not valid JSON ({exc}).");
                return 2;
            }
        }
    } else {
        Map::new()
    };
    let outcome = (|| -> Result<i32, mcp::McpError> {
        let mut client = mcp::open_client(server, &spec, ns_f64(ns, "timeout"))?;
        client.enter()?;
        let result = if action == "call" {
            let tool = ns_str(ns, "tool").unwrap_or_default();
            match client.call(tool, &arguments) {
                Ok(result) => {
                    println!("{}", mcp::result_text(&result, None));
                    Ok(i32::from(truthy(result.get("isError"))))
                }
                Err(exc) => Err(exc),
            }
        } else {
            match client.tools() {
                Ok(tools) => Ok(print_mcp_tools(server, ns, &tools)),
                Err(exc) => Err(exc),
            }
        };
        client.close();
        result
    })();
    match outcome {
        Ok(code) => code,
        Err(exc) => {
            eprintln!("{server}: {exc}");
            1
        }
    }
}

fn print_mcp_tools(server: &str, ns: &Namespace, tools: &[Map<String, Value>]) -> i32 {
    if ns_bool(ns, "json") {
        println!(
            "{}",
            mcp::json_pretty1(&Value::Array(
                tools.iter().cloned().map(Value::Object).collect()
            ))
        );
    } else if let Some(wanted) = ns_str(ns, "tool").filter(|tool| !tool.is_empty()) {
        let Some(tool) = tools
            .iter()
            .find(|tool| tool.get("name").and_then(Value::as_str) == Some(wanted))
        else {
            eprintln!(
                "{server} has no tool {}; it has: {}.",
                py_repr(wanted),
                tools
                    .iter()
                    .map(|tool| py_str(tool.get("name")))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            return 1;
        };
        println!(
            "{}\n{}\n\nInput schema:\n{}",
            py_str(tool.get("name")),
            py_str(tool.get("description")).trim(),
            mcp::json_pretty1(
                tool.get("inputSchema")
                    .filter(|schema| truthy(Some(schema)))
                    .unwrap_or(&json!({}))
            )
        );
    } else {
        for tool in tools {
            let first = py_str(tool.get("description"))
                .trim()
                .lines()
                .next()
                .unwrap_or_default()
                .chars()
                .take(160)
                .collect::<String>();
            println!("{}  {first}", py_str(tool.get("name")));
        }
        if tools.is_empty() {
            println!("{server} offers no tools.");
        }
    }
    0
}

fn cmd_acp(ns: &Namespace) -> i32 {
    let mut overrides = Map::new();
    for (key, dest) in [
        ("model", "session_model"),
        ("reasoning_effort", "session_effort"),
        ("provider", "provider"),
        ("api_base", "api_base"),
        ("api_key_env", "api_key_env"),
    ] {
        if let Some(value) = ns_str(ns, dest).filter(|value| !value.is_empty()) {
            overrides.insert(key.to_string(), json!(value));
        }
    }
    acp::run(overrides)
}

/// The interface in a browser window (or, with --json, for the desktop app that starts this).
fn cmd_web(ns: &Namespace) -> i32 {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if ns_bool(ns, "daemon") {
        return match crate::daemon::serve(&cwd) {
            Ok(code) => code,
            Err(exc) => {
                eprintln!("{exc}");
                1
            }
        };
    }
    if ns_bool(ns, "background") {
        return match crate::daemon::ensure(&cwd) {
            Ok(state) => {
                println!("{}", Value::Object(state));
                0
            }
            Err(exc) => {
                eprintln!("{exc}");
                1
            }
        };
    }
    let port = ns_i64(ns, "port").clamp(0, 65535) as u16;
    let host = ns_str(ns, "host").unwrap_or("127.0.0.1");
    let server = match crate::server::make_server_on(&cwd, host, port) {
        Ok(server) => server,
        Err(exc) => {
            eprintln!("Could not listen on {host}:{port} ({exc}).");
            return 1;
        }
    };
    let url = server.address();
    if ns_bool(ns, "json") {
        // One line for the program that started us.
        println!(
            "{}",
            serde_json::json!({"url": url, "version": crate::agent::VERSION})
        );
    } else {
        println!(
            "Freehand {} is at {url}\nIt answers this machine only, and only someone with \
             this address. Ctrl-C stops it.",
            crate::agent::VERSION
        );
        if !ns_bool(ns, "no_open") {
            open_browser(&url);
        }
    }
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    install_sigint(&server);
    server.serve_forever();
    // Stop what is running so every transcript is left closed.
    server.interrupt_all();
    server.join_workers(15.0);
    server.close();
    0
}

#[cfg(unix)]
fn install_sigint(server: &std::sync::Arc<crate::server::Server>) {
    static SIGINT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    extern "C" fn on_sigint(_signal: i32) {
        SIGINT.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    unsafe {
        libc::signal(libc::SIGINT, on_sigint as extern "C" fn(i32) as usize);
    }
    let server = std::sync::Arc::clone(server);
    let _ = std::thread::Builder::new()
        .name("freehand-sigint".into())
        .spawn(move || loop {
            if SIGINT.load(std::sync::atomic::Ordering::SeqCst) {
                server.shutdown();
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        });
}

#[cfg(not(unix))]
fn install_sigint(_server: &std::sync::Arc<crate::server::Server>) {}

// ---- doctor / gc / stats / update ------------------------------------------------------------------------------- //

fn dir_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    let mut total = 0;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            total += dir_bytes(&entry.path());
        }
    }
    total
}

fn fmt_bytes(n: u64) -> String {
    let mut n = n as f64;
    for unit in ["B", "KB", "MB", "GB"] {
        if n < 1024.0 || unit == "GB" {
            return if unit == "B" {
                format!("{} B", n as u64)
            } else {
                format!("{n:.1} {unit}")
            };
        }
        n /= 1024.0;
    }
    format!("{} B", n as u64)
}

/// Remove user information from a proxy URL before it is shown in a support diagnostic.
pub fn proxy_display(value: &str) -> String {
    let start = value
        .find("://")
        .filter(|i| {
            value[..*i]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
                && value[..*i]
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-'))
        })
        .map(|i| i + 3)
        .unwrap_or(0);
    // Up to the last "@", as urllib reads a proxy: a password may hold "#", "?", "/" or "@"
    // without being encoded, and such a setting works. Nothing is parsed, so a malformed value
    // is shown rather than stopping the check.
    match value.rfind('@') {
        Some(at) if at >= start => format!("{}***{}", &value[..start], &value[at..]),
        _ => value.to_string(),
    }
}

fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let names = which_names(name);
    for dir in std::env::split_paths(&path) {
        for candidate_name in &names {
            let candidate = dir.join(candidate_name);
            let found = {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    std::fs::metadata(&candidate)
                        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
                }
                #[cfg(not(unix))]
                {
                    candidate.is_file()
                }
            };
            if found {
                return Some(candidate);
            }
        }
    }
    None
}

// Windows executables carry an extension (`bash.exe`, `git.cmd`); PATH lookups have to
// try PATHEXT entries for a bare name, the way CreateProcess/where.exe do.
#[cfg(windows)]
fn which_names(name: &str) -> Vec<String> {
    let mut names = vec![name.to_string()];
    if std::path::Path::new(name).extension().is_none() {
        let pathext = std::env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into());
        for ext in pathext.split(';').map(str::trim).filter(|e| !e.is_empty()) {
            names.push(format!("{name}{ext}"));
        }
    }
    names
}

#[cfg(not(windows))]
fn which_names(name: &str) -> Vec<String> {
    vec![name.to_string()]
}

/// `freehand judge [id] [--days N] [--json]`: read-only summary of the judge
/// ledgers (`<session>/log/judge.jsonl`) so shadow data can be reviewed before
/// a decision is switched to active.
fn cmd_judge(ns: &Namespace) -> i32 {
    if ns_str(ns, "id") == Some("lessons") {
        return cmd_judge_lessons(ns);
    }
    let days = ns_f64(ns, "days");
    let cutoff = if days > 0.0 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64() - days * 86400.0)
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let wanted = ns_str(ns, "id");
    let mut records: Vec<Value> = Vec::new();
    let mut sessions = 0usize;
    let mut matched = wanted.is_none();
    if let Ok(entries) = std::fs::read_dir(session::sessions_dir()) {
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        for dir in dirs {
            let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(prefix) = wanted {
                if !name.starts_with(prefix) {
                    continue;
                }
                matched = true;
            }
            let Ok(text) = std::fs::read_to_string(dir.join("log").join("judge.jsonl")) else {
                continue;
            };
            sessions += 1;
            for line in text.lines() {
                let Ok(record) = serde_json::from_str::<Value>(line) else {
                    continue;
                };
                if cutoff > 0.0 && record.get("ts").and_then(Value::as_f64).unwrap_or(0.0) < cutoff
                {
                    continue;
                }
                records.push(record);
            }
        }
    }
    if !matched {
        eprintln!("no session matching {}", wanted.unwrap_or_default());
        return 2;
    }
    let summary = judge::summarize(records.iter());
    if ns_bool(ns, "json") {
        let decisions: Map<String, Value> = summary
            .iter()
            .map(|(name, entry)| {
                (
                    name.clone(),
                    json!({
                        "total": entry.total,
                        "applied": entry.applied,
                        "saved_chars": entry.saved_chars,
                        "outcomes": entry.outcomes,
                    }),
                )
            })
            .collect();
        println!(
            "{}",
            json!({"sessions": sessions, "records": records.len(), "decisions": decisions})
        );
        return 0;
    }
    if records.is_empty() {
        println!("No judge ledger records yet (judge modes are off or no session has run).");
        return 0;
    }
    println!(
        "Judge ledger: {} records from {} session(s){}",
        records.len(),
        sessions,
        if days > 0.0 {
            format!(", last {} days", py_g(days))
        } else {
            String::new()
        }
    );
    for line in judge::summary_lines(&summary) {
        println!("{line}");
    }
    0
}

/// `freehand scan [--json]`: report-only scan of the local configuration
/// surface (config.json, hook scripts, mcp_servers, project AGENTS.md).
/// Exit 1 when a critical/high finding exists.
fn cmd_scan(ns: &Namespace) -> i32 {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let findings = scan::scan(&auth::home(), &cwd);
    if ns_bool(ns, "json") {
        let items: Vec<Value> = findings
            .iter()
            .map(|f| {
                json!({
                    "severity": f.severity.as_str(),
                    "rule": f.rule,
                    "file": f.file.to_string_lossy(),
                    "line": f.line,
                    "message": f.message,
                })
            })
            .collect();
        println!("{}", json!({"findings": items}));
    } else if findings.is_empty() {
        println!("scan: no findings");
    } else {
        for f in &findings {
            println!(
                "{} {} {}:{} {}",
                f.severity.as_str(),
                f.rule,
                f.file.display(),
                f.line,
                f.message
            );
        }
        println!("scan: {} finding(s)", findings.len());
    }
    scan::exit_code(&findings)
}

/// `freehand hooks list`: the hook profile, the built-in registry with enabled
/// state, and the external script hooks (which run under every profile).
fn cmd_hooks(ns: &Namespace) -> i32 {
    match ns_str(ns, "action") {
        None | Some("list") => {
            for line in hooks::list_lines(&session::load_settings()) {
                println!("{line}");
            }
            0
        }
        Some(other) => {
            eprintln!("freehand hooks: unknown action {other:?} (only 'list')");
            2
        }
    }
}

/// Offline environment and security self-check: zero API calls, zero cost.
/// `freehand judge lessons [--json]`: the stored memory lessons with their Instincts
/// fields (confidence, scope, project), read-only.
fn cmd_judge_lessons(ns: &Namespace) -> i32 {
    let settings = memory::settings(session::load_settings().get("memory"));
    let path = settings.path.clone().unwrap_or_else(memory::default_path);
    let lessons = memory::Store::new(path.clone()).read();
    if ns_bool(ns, "json") {
        println!(
            "{}",
            json!({
                "path": path.to_string_lossy(),
                "lessons": lessons.iter().map(|l| l.to_value()).collect::<Vec<_>>(),
            })
        );
        return 0;
    }
    if lessons.is_empty() {
        println!(
            "No memory lessons stored yet ({} does not exist or is empty; capture is shadow or off).",
            path.display()
        );
        return 0;
    }
    println!("Memory lessons: {} ({})", lessons.len(), path.display());
    for lesson in &lessons {
        let project = if lesson.project_id.is_empty() {
            "-".to_string()
        } else {
            lesson.project_id.chars().take(8).collect()
        };
        println!(
            "{}  conf {:.2}  {}/{}  recalled {} applied {}  {}  {}",
            lesson.id,
            lesson.confidence,
            lesson.scope,
            project,
            lesson.recalled,
            lesson.applied,
            lesson.status,
            memory::flatten(&lesson.trigger, 80),
        );
    }
    0
}

fn cmd_doctor(_ns: &Namespace) -> i32 {
    let mut ok = true;
    let row = |passed: Option<bool>, label: &str, detail: &str, ok: &mut bool| {
        if passed == Some(false) {
            *ok = false;
        }
        let mark = match passed {
            Some(true) => "✓",
            None => "!",
            Some(false) => "✗",
        };
        println!("  {mark} {label:<16} {detail}");
    };
    let platform = if cfg!(target_os = "macos") {
        "darwin"
    } else if cfg!(target_os = "windows") {
        "win32"
    } else {
        "linux"
    };
    println!(
        "Freehand {} doctor ({platform}, Rust rewrite)",
        agent::VERSION
    );
    // 1. Git (needed for /undo snapshots and @file indexing)
    match which("git") {
        Some(git_bin) => {
            let ver = std::process::Command::new(&git_bin)
                .arg("--version")
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default();
            row(Some(true), "git", &ver, &mut ok);
        }
        None => row(None, "git", "not found (/undo snapshots disabled)", &mut ok),
    }
    // 2. Shell
    #[cfg(windows)]
    let shell_bin = std::env::var_os("COMSPEC")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| which("cmd"));
    #[cfg(not(windows))]
    let shell_bin = which("bash").or_else(|| which("sh"));
    row(
        Some(shell_bin.is_some()),
        "shell",
        shell_bin
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .as_deref()
            .unwrap_or(if cfg!(windows) {
                "cmd.exe not found on PATH"
            } else {
                "neither bash nor sh found on PATH"
            }),
        &mut ok,
    );
    // 3. Credentials & private file permissions
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let cfg = session::new_config(&cwd, true, None).unwrap_or_default();
    let prob = session::credentials_problem(&cfg).ok().flatten();
    row(
        Some(prob.is_none()),
        "credentials",
        if prob.is_none() {
            "configured"
        } else {
            "not configured — run `freehand login` or set an API key"
        },
        &mut ok,
    );
    let home = auth::home();
    for fname in ["auth.json", "web.json"] {
        let fp = home.join(fname);
        if fp.exists() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mode = std::fs::metadata(&fp)
                    .map(|m| m.permissions().mode() & 0o7777)
                    .unwrap_or(0);
                let safe = mode & 0o077 == 0;
                row(
                    Some(safe),
                    fname,
                    &format!(
                        "mode {mode:#o}{}",
                        if safe {
                            String::new()
                        } else {
                            format!(" (too open; run `chmod 600 {}`)", fp.display())
                        }
                    ),
                    &mut ok,
                );
            }
        }
    }
    // 4. Proxy & tools
    let proxies: Vec<String> = ["HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY"]
        .iter()
        .filter_map(|k| {
            std::env::var(k)
                .ok()
                .filter(|v| !v.is_empty())
                .map(|v| format!("{k}={}", proxy_display(&v)))
        })
        .collect();
    let proxy_detail = if proxies.is_empty() {
        "none".to_string()
    } else {
        proxies.join(", ")
    };
    row(Some(true), "proxy", &proxy_detail, &mut ok);
    let editor = std::env::var("VISUAL")
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var("EDITOR").ok().filter(|v| !v.is_empty()))
        .unwrap_or_else(|| "unset".to_string());
    let clip = if cfg!(target_os = "macos") {
        "osascript".to_string()
    } else {
        which("wl-paste")
            .or_else(|| which("xclip"))
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "none".to_string())
    };
    row(
        Some(true),
        "tools",
        &format!(
            "editor={editor}, clipboard={clip}, node={}",
            if which("node").is_some() { "yes" } else { "no" }
        ),
        &mut ok,
    );
    // 5. Disk usage under ~/.freehand
    let sizes: Vec<(&str, u64)> = ["sessions", "trace", "snapshots", "trash", "web.log"]
        .iter()
        .map(|name| (*name, dir_bytes(&home.join(name))))
        .collect();
    let total: u64 = sizes.iter().map(|(_, n)| n).sum();
    let parts: Vec<String> = sizes
        .iter()
        .filter(|(_, n)| *n > 0)
        .map(|(k, v)| format!("{k} {}", fmt_bytes(*v)))
        .collect();
    let detail = if parts.is_empty() {
        "0 B (empty)".to_string()
    } else {
        format!("{} ({})", fmt_bytes(total), parts.join(", "))
    };
    row(
        if total > 1_000_000_000 {
            None
        } else {
            Some(true)
        },
        "disk",
        &format!(
            "{detail}{}",
            if total > 1_000_000_000 {
                " — run `freehand gc`"
            } else {
                ""
            }
        ),
        &mut ok,
    );
    if ok {
        0
    } else {
        1
    }
}

/// Reclaim disk space under ~/.freehand (old trash, orphan traces, stale snapshots, rotated
/// logs, old outputs).
fn cmd_gc(ns: &Namespace) -> i32 {
    let home = auth::home();
    let days = ns_f64(ns, "days");
    let cutoff = now_s() - days.max(0.0) * 86400.0;
    let dry = ns_bool(ns, "dry_run");
    let mut freed: u64 = 0;
    let mut actions: Vec<String> = Vec::new();
    // Remove *path*, which must be inside Freehand's home through real folders only: a
    // link on the way (a session's log/ pointing elsewhere, say) is never followed, and
    // a link itself is removed, not its target.
    let remove = |path: &Path, label: &str, freed: &mut u64, actions: &mut Vec<String>| {
        if safepath::check_within(&home, path).is_err() {
            actions.push(format!(
                "  skipped {label}: it is reached through a link or is not under {}",
                home.display()
            ));
            return;
        }
        let size = if path.is_symlink() {
            0
        } else {
            dir_bytes(path)
        };
        *freed += size;
        actions.push(format!(
            "  {} {label} ({})",
            if dry { "would remove" } else { "removed" },
            fmt_bytes(size)
        ));
        if !dry {
            if let Err(exc) = safepath::remove(&home, path) {
                actions.push(format!("  could not remove {label}: {exc}"));
            }
        }
    };
    let mtime = |path: &Path| -> Option<f64> {
        std::fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
    };
    let sorted_entries = |dir: &Path| -> Vec<PathBuf> {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
            .map(|read| read.flatten().map(|e| e.path()).collect())
            .unwrap_or_default();
        entries.sort();
        entries
    };
    // 1. Trash entries older than --days
    let trash = home.join("trash");
    let mut trashed_ids: BTreeSet<String> = BTreeSet::new();
    if trash.is_dir() {
        for entry in sorted_entries(&trash) {
            let trashed_at = mtime(&entry.join(session::TRASHED_AT)).or_else(|| mtime(&entry));
            let Some(trashed_at) = trashed_at else {
                continue;
            };
            if trashed_at < cutoff {
                let label = format!(
                    "trash/{}",
                    entry
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default()
                );
                remove(&entry, &label, &mut freed, &mut actions);
            } else {
                // A session in the trash can still be moved back, so its trace stays with it.
                // A name clash in the trash adds "-<unix time>" to the session's name.
                let name = entry
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                trashed_ids.insert(name.clone());
                if let Some((head, tail)) = name.rsplit_once('-') {
                    if !head.is_empty()
                        && tail.len() == 10
                        && tail.chars().all(|c| c.is_ascii_digit())
                    {
                        trashed_ids.insert(head.to_string());
                    }
                }
            }
        }
    }
    // 2. Orphaned traces (session deleted)
    let sess_dir = session::sessions_dir();
    let mut known_ids: BTreeSet<String> = if sess_dir.is_dir() {
        sorted_entries(&sess_dir)
            .iter()
            .filter(|d| d.is_dir())
            .filter_map(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect()
    } else {
        BTreeSet::new()
    };
    known_ids.extend(trashed_ids);
    let trace_root = home.join("trace");
    if trace_root.is_dir() {
        for entry in sorted_entries(&trace_root) {
            let name = entry
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            if entry.is_dir() && !known_ids.contains(&name) {
                remove(
                    &entry,
                    &format!("trace/{name} (orphaned)"),
                    &mut freed,
                    &mut actions,
                );
            }
        }
    }
    // 3. Large tool outputs in sessions older than --days
    if sess_dir.is_dir() {
        for entry in sorted_entries(&sess_dir) {
            let out_dir = entry.join("log").join("outputs");
            if !out_dir.is_dir() {
                continue;
            }
            let meta = entry.join(".state").join("meta.json");
            let Some(mtime) = (if meta.exists() {
                mtime(&meta)
            } else {
                mtime(&entry)
            }) else {
                continue;
            };
            let has_outputs = std::fs::read_dir(&out_dir)
                .map(|mut read| read.next().is_some())
                .unwrap_or(false);
            if mtime < cutoff && has_outputs {
                let label = format!(
                    "sessions/{}/log/outputs",
                    entry
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default()
                );
                remove(&out_dir, &label, &mut freed, &mut actions);
            }
        }
    }
    // 4. Stale snapshot repos (workdir gone) + git gc --auto on active ones
    let snaps = home.join("snapshots");
    if snaps.is_dir() && !crate::osutil::is_link(&snaps) {
        for repo in sorted_entries(&snaps) {
            if crate::osutil::is_link(&repo) || !repo.is_dir() {
                // a snapshot repository is a real folder Freehand made
                continue;
            }
            let wf = repo.join("workdir");
            if wf.is_file() && !crate::osutil::is_link(&wf) {
                let target = std::fs::read_to_string(&wf)
                    .map(|t| PathBuf::from(t.trim()))
                    .unwrap_or_default();
                // An unmounted drive looks like a deleted project, so the repo also has to be old.
                if !target.exists() && mtime(&repo).is_some_and(|t| t < cutoff) {
                    let label = format!(
                        "snapshots/{} (missing workdir)",
                        repo.file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default()
                    );
                    remove(&repo, &label, &mut freed, &mut actions);
                    continue;
                }
            }
            if !dry && which("git").is_some() && repo.join("HEAD").exists() {
                let _ = std::process::Command::new("git")
                    .arg(format!("--git-dir={}", repo.display()))
                    .args(["gc", "--auto", "--quiet"])
                    .output();
            }
        }
    }
    // 5. Rotated web.log.*
    for old_log in sorted_entries(&home) {
        let name = old_log
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if name.starts_with("web.log.") {
            remove(&old_log, &name, &mut freed, &mut actions);
        }
    }

    if actions.is_empty() {
        println!("Nothing to clean (threshold: {} days).", py_g(days));
    } else {
        println!("{}", actions.join("\n"));
        println!(
            "{} {}.",
            if dry { "Would free" } else { "Freed" },
            fmt_bytes(freed)
        );
    }
    0
}

fn cmd_stats(ns: &Namespace) -> i32 {
    let days = ns_f64(ns, "days");
    let by = stats::collect(days);
    println!(
        "Token use in the last {} days (Freehand sessions; Codex and Claude Code from their local logs)",
        py_g(days)
    );
    for line in stats::report(&by, ns_bool(ns, "by_model")) {
        println!("{line}");
    }
    if by.is_empty() {
        println!("Nothing recorded in this period.");
    }
    0
}

/// How to upgrade this installation, judged by what installed it; None for a source checkout.
pub fn update_command(prefix: &Path, package_file: &Path) -> Option<Vec<String>> {
    let resolved =
        std::fs::canonicalize(package_file).unwrap_or_else(|_| package_file.to_path_buf());
    if !resolved
        .components()
        .any(|c| c.as_os_str() == "site-packages")
    {
        return None;
    }
    if prefix.join("uv-receipt.toml").exists() {
        return Some(vec![
            "uv".into(),
            "tool".into(),
            "upgrade".into(),
            DIST.into(),
        ]);
    }
    if prefix.join("pipx_metadata.json").exists() {
        return Some(vec!["pipx".into(), "upgrade".into(), DIST.into()]);
    }
    // pip keeps an installation from a Git URL whose version has not changed, which is most
    // new commits
    Some(vec![
        std::env::current_exe()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "python".to_string()),
        "-m".into(),
        "pip".into(),
        "install".into(),
        "--upgrade".into(),
        "--force-reinstall".into(),
        SOURCE.into(),
    ])
}

fn cmd_update(_ns: &Namespace) -> i32 {
    // The Rust binary is not a pip installation: it reports the source-checkout path, as the
    // original does outside site-packages.
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("freehand"));
    let prefix = exe.parent().unwrap_or(Path::new(".")).to_path_buf();
    match update_command(&prefix, &exe) {
        None => {
            let root = exe
                .ancestors()
                .nth(2)
                .map(|p| p.to_path_buf())
                .unwrap_or_else(|| exe.clone());
            println!(
                "Freehand {} runs from a source checkout at {}; update it with git pull.",
                agent::VERSION,
                root.display()
            );
            0
        }
        Some(cmd) => {
            if which(&cmd[0]).is_none() && !Path::new(&cmd[0]).is_absolute() {
                eprintln!(
                    "Freehand was installed with {}, which is not on PATH. Run: {}",
                    cmd[0],
                    cmd.join(" ")
                );
                return 1;
            }
            println!("Freehand {}: {}", agent::VERSION, cmd.join(" "));
            std::process::Command::new(&cmd[0])
                .args(&cmd[1..])
                .status()
                .map(|s| s.code().unwrap_or(1))
                .unwrap_or(1)
        }
    }
}

// ---- main ------------------------------------------------------------------------------------------------------- //

pub fn main(argv: Vec<String>) -> i32 {
    // The ACP MCP worker subprocess (acp_mcp.Slot): connection details arrive over its
    // stdin pipe, never argv. The frozen desktop CLI takes the same hidden entry.
    if argv.first().map(String::as_str) == Some("__acp_mcp__") {
        return acp_mcp::worker();
    }
    let parser = build_parser();
    let (rest, first) = first_message(&argv);
    let mut ns = match parse_cli(&parser, &rest) {
        Ok(ns) => ns,
        Err(ParseExit(code)) => return code,
    };
    if let Some(first) = &first {
        if ns.get("task").is_some_and(|t| !t.is_null()) {
            let exit = parser.error(&format!(
                "give the task once: after -p, or as {} without -p",
                py_repr(first)
            ));
            return exit.0;
        }
        ns.insert("first".to_string(), json!(first));
    }
    if ns_str(&ns, "command") != Some("web") {
        // The browser's recovery panel must open even with a broken config.
        if let Err(exc) = session::read_settings() {
            eprintln!("{}", exc.0);
            return 2;
        }
    }
    match ns_str(&ns, "command") {
        Some("login") => return cmd_login(&ns),
        Some("logout") => return cmd_logout(&ns),
        Some("status") => return cmd_status(&ns),
        Some("models") => return cmd_models(&ns),
        Some("sessions") => return cmd_sessions(&ns),
        Some("trace") => return cmd_trace(&ns),
        Some("skills") => return cmd_skills(&ns),
        Some("mcp") => return cmd_mcp(&ns),
        Some("acp") => return cmd_acp(&ns),
        Some("web") => return cmd_web(&ns),
        Some("stats") => return cmd_stats(&ns),
        Some("judge") => return cmd_judge(&ns),
        Some("scan") => return cmd_scan(&ns),
        Some("hooks") => return cmd_hooks(&ns),
        Some("doctor") => return cmd_doctor(&ns),
        Some("gc") => return cmd_gc(&ns),
        Some("update") => return cmd_update(&ns),
        Some("check") => return cmd_check(&ns),
        _ => {}
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut overrides = Map::new();
    for (key, dest) in [
        ("model", "session_model"),
        ("reasoning_effort", "session_effort"),
        ("provider", "provider"),
        ("api_base", "api_base"),
        ("api_key_env", "api_key_env"),
    ] {
        if let Some(value) = ns.get(dest).filter(|v| truthy(Some(v))) {
            overrides.insert(key.to_string(), value.clone());
        }
    }
    if ns_str(&ns, "provider") == Some("openai-chat")
        && !(ns_str(&ns, "api_base").is_some() && ns_str(&ns, "session_model").is_some())
    {
        eprintln!(
            "--provider openai-chat needs --api-base and --model (for example --api-base https://openrouter.ai/api/v1 \
             --model <model id> --api-key-env OPENROUTER_API_KEY)."
        );
        return 2;
    }
    if let Some(effort) = ns_str(&ns, "session_effort") {
        if !ns_bool(&ns, "cont") && ns.get("resume").is_none_or(|v| v.is_null()) {
            let mut probe_overrides = overrides.clone();
            probe_overrides.shift_remove("reasoning_effort");
            let probe =
                session::new_config(&cwd, false, Some(&probe_overrides)).unwrap_or_default();
            let offered = session::model_efforts(&probe, None);
            if !offered.iter().any(|e| e == effort) {
                eprintln!(
                    "{}",
                    if offered.is_empty() {
                        format!(
                            "The reasoning effort of {} cannot be set.",
                            py_str(probe.get("model"))
                        )
                    } else {
                        format!(
                            "{} takes the reasoning effort {}.",
                            py_str(probe.get("model")),
                            offered.join(", ")
                        )
                    }
                );
                return 2;
            }
        }
    }
    if let Some(task) = ns_str(&ns, "task") {
        let task = task.to_string();
        return run_print(
            &task,
            &cwd,
            &overrides,
            ns_bool(&ns, "json"),
            ns_bool(&ns, "cont"),
            ns.get("resume").and_then(Value::as_str),
        );
    }
    run_interactive(&cwd, &ns, &overrides)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Namespace, i32> {
        let parser = build_parser();
        let argv: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        let (rest, first) = first_message(&argv);
        let mut ns = parse_cli(&parser, &rest).map_err(|e| e.0)?;
        if let Some(first) = first {
            ns.insert("first".to_string(), json!(first));
        }
        Ok(ns)
    }

    #[test]
    fn first_message_extraction_matches_cli_py() {
        let cases: &[(&[&str], Option<&str>)] = &[
            (&["fix the test"], Some("fix the test")),
            (&["login"], None),
            (&["--model", "m", "hello"], Some("hello")),
            (&["-p", "task"], None),
            (&["--resume", "abc123"], None),
            (&["--resume", "login"], None),
            (&["--", "hello"], None),
            (&["-c", "again"], Some("again")),
            (&[], None),
        ];
        for (argv, want) in cases {
            let argv: Vec<String> = argv.iter().map(|a| a.to_string()).collect();
            let (_, first) = first_message(&argv);
            assert_eq!(first.as_deref(), *want, "{argv:?}");
        }
    }

    #[test]
    fn top_level_options_and_defaults() {
        let ns = parse(&[
            "-p", "hi", "--json", "-c", "--model", "m", "--effort", "low",
        ])
        .unwrap();
        assert_eq!(ns_str(&ns, "task"), Some("hi"));
        assert!(ns_bool(&ns, "json"));
        assert!(ns_bool(&ns, "cont"));
        assert_eq!(ns_str(&ns, "session_model"), Some("m"));
        assert_eq!(ns_str(&ns, "session_effort"), Some("low"));
        assert_eq!(ns.get("command"), Some(&Value::Null));
        assert_eq!(ns.get("resume"), Some(&Value::Null));

        let ns = parse(&["--resume"]).unwrap();
        assert_eq!(ns_str(&ns, "resume"), Some(""));
        let ns = parse(&["--resume", "abc", "--fork-session"]).unwrap();
        assert_eq!(ns_str(&ns, "resume"), Some("abc"));
        assert!(ns_bool(&ns, "fork"));

        // Long options abbreviate to a unique prefix, as argparse allows.
        let ns = parse(&["--mod=m", "-p", "x"]).unwrap();
        assert_eq!(ns_str(&ns, "session_model"), Some("m"));
        // Short clusters and attached values.
        let ns = parse(&["-c", "-p", "x"]).unwrap();
        assert!(ns_bool(&ns, "cont"));
        assert_eq!(ns_str(&ns, "task"), Some("x"));
        let ns = parse(&["-phi"]).unwrap();
        assert_eq!(ns_str(&ns, "task"), Some("hi"));
    }

    #[test]
    fn subcommand_defaults_override_like_argparse() {
        // web's --json default False replaces a top-level --json.
        let ns = parse(&["--json", "web"]).unwrap();
        assert!(!ns_bool(&ns, "json"));
        assert_eq!(ns_i64(&ns, "port"), 0);
        // check's suppressed defaults keep top-level provider/api-base/api-key-env.
        let ns = parse(&[
            "--provider",
            "anthropic",
            "--api-base",
            "https://x",
            "check",
            "--model",
            "m",
        ])
        .unwrap();
        assert_eq!(ns_str(&ns, "provider"), Some("anthropic"));
        assert_eq!(ns_str(&ns, "api_base"), Some("https://x"));
        assert_eq!(ns_str(&ns, "model"), Some("m"));
        assert_eq!(ns_str(&ns, "effort"), Some("low"));
        // models' --provider default None replaces the top-level one.
        let ns = parse(&["--provider", "anthropic", "models"]).unwrap();
        assert_eq!(ns.get("provider"), Some(&Value::Null));
        // login defaults.
        let ns = parse(&["login"]).unwrap();
        assert_eq!(ns_str(&ns, "service"), Some("chatgpt"));
        assert_eq!(ns_i64(&ns, "port"), 1455);
        let ns = parse(&["login", "openai", "--default"]).unwrap();
        assert_eq!(ns_str(&ns, "service"), Some("openai"));
        assert!(ns_bool(&ns, "default"));
    }

    #[test]
    fn mcp_add_command_after_double_dash() {
        let ns = parse(&[
            "mcp", "add", "srv", "--env", "A=1", "--", "npx", "-y", "pkg",
        ])
        .unwrap();
        assert_eq!(ns_str(&ns, "action"), Some("add"));
        assert_eq!(ns_str(&ns, "server"), Some("srv"));
        assert_eq!(ns.get("env"), Some(&json!(["A=1"])));
        assert_eq!(ns.get("argv"), Some(&json!(["npx", "-y", "pkg"])));
        let ns = parse(&["mcp"]).unwrap();
        assert_eq!(ns.get("action"), Some(&Value::Null));
        let ns = parse(&["mcp", "tools", "srv", "--timeout", "5"]).unwrap();
        assert_eq!(ns_f64(&ns, "timeout"), 5.0);
    }

    #[test]
    fn parse_errors_exit_2_and_help_exits_0() {
        for args in [
            &["--bogus"][..],
            &["login", "bogus"][..],
            &["--effort", "bogus"][..],
            &["-p"][..],
            &["-p", "--json"][..],
            &["mcp", "bogus"][..],
            &["mcp", "tools"][..],
            &["login", "--port", "x"][..],
            &["stats", "--days", "x"][..],
            &["sessions", "bogus"][..],
        ] {
            assert_eq!(parse(args).err(), Some(2), "{args:?}");
        }
        assert_eq!(parse(&["--help"]).err(), Some(0));
        assert_eq!(parse(&["--version"]).err(), Some(0));
        assert_eq!(parse(&["login", "--help"]).err(), Some(0));
        assert_eq!(parse(&["--bogus", "--help"]).err(), Some(0));
    }

    #[test]
    fn help_layout_matches_argparse_at_80_columns() {
        std::env::set_var("COLUMNS", "80");
        let parser = build_parser();
        let help = parser.help();
        assert!(help.starts_with(
            "usage: freehand [-h] [--version] [-p TASK] [--json] [-c] [--resume [SESSION]]\n"
        ));
        assert!(help.contains(
            "                {login,logout,status,models,sessions,trace,skills,mcp,acp,web,stats,judge,scan,hooks,doctor,gc,update,check}\n"
        ));
        assert!(help.contains("  -h, --help            show this help message and exit\n"));
        assert!(help.contains("  --fork, --fork-session\n"));
        assert!(help.contains(
            "    login               Continue with ChatGPT (your ChatGPT plan), or save an\n"
        ));
        // Subcommand help positions follow the longest invocation, capped at 24.
        let status = parser
            .subs
            .as_ref()
            .unwrap()
            .1
            .iter()
            .find(|s| s.name == "status")
            .unwrap();
        assert_eq!(
            status.parser.help(),
            "usage: freehand status [-h]\n\noptions:\n  -h, --help  show this help message and exit\n"
        );
    }

    #[test]
    fn proxy_display_hides_userinfo() {
        assert_eq!(
            proxy_display("http://user:pass@proxy:8080"),
            "http://***@proxy:8080"
        );
        assert_eq!(proxy_display("http://proxy:8080"), "http://proxy:8080");
        assert_eq!(proxy_display("user:pass@proxy"), "***@proxy");
        // A password holding "@" unencoded: up to the last one.
        assert_eq!(
            proxy_display("socks5://u:p@ss@host:1080"),
            "socks5://***@host:1080"
        );
    }

    #[test]
    fn update_command_judges_the_installer() {
        let td = std::env::temp_dir().join(format!("freehand-cli-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(td.join("lib/site-packages/freehand"));
        let package = td.join("lib/site-packages/freehand/cli.py");
        let _ = std::fs::write(&package, "");
        assert_eq!(
            update_command(&td, &package).unwrap()[1..],
            [
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--force-reinstall",
                SOURCE
            ]
        );
        let _ = std::fs::write(td.join("uv-receipt.toml"), "");
        assert_eq!(
            update_command(&td, &package).unwrap(),
            ["uv", "tool", "upgrade", DIST]
        );
        assert!(update_command(&td, &td.join("src/freehand/cli.py")).is_none());
        let _ = std::fs::remove_dir_all(&td);
    }

    #[test]
    fn cmd_models_anthropic_without_selected_key_sends_no_request() {
        use std::io::{Read as _, Write as _};
        use std::sync::atomic::{AtomicUsize, Ordering};
        let root =
            std::env::temp_dir().join(format!("freehand-cli-models-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("home")).unwrap();
        let _guard = crate::session::test_env_guard(&root.join("home"));
        let seen = std::sync::Arc::new(AtomicUsize::new(0));
        let keys = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        {
            let seen = seen.clone();
            let keys = keys.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { break };
                    seen.fetch_add(1, Ordering::SeqCst);
                    let mut raw = Vec::new();
                    let mut buf = [0u8; 4096];
                    loop {
                        match stream.read(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                raw.extend_from_slice(&buf[..n]);
                                if raw.windows(4).any(|w| w == b"\r\n\r\n") {
                                    break;
                                }
                            }
                        }
                    }
                    let head = String::from_utf8_lossy(&raw).into_owned();
                    for line in head.lines() {
                        if let Some((name, value)) = line.split_once(':') {
                            if name.trim().eq_ignore_ascii_case("x-api-key") {
                                keys.lock().unwrap().push(value.trim().to_string());
                            }
                        }
                    }
                    let body = r#"{"data": [{"id": "gw-claude", "display_name": "GW Claude"}]}"#;
                    let _ = stream.write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        )
                        .as_bytes(),
                    );
                }
            });
        }
        session::save_setting("provider", json!(providers::ANTHROPIC)).unwrap();
        session::save_setting("api_base", json!(format!("http://127.0.0.1:{port}"))).unwrap();
        // A key in the environment under Anthropic's own name is not selected for
        // this address: no request may be sent with it (or at all).
        std::env::set_var("ANTHROPIC_API_KEY", "sk-ant-from-env");
        std::env::remove_var("FH_TEST_MODELS_KEY");
        let ns = parse(&["models"]).unwrap();
        assert_eq!(cmd_models(&ns), 1);
        assert_eq!(
            seen.load(Ordering::SeqCst),
            0,
            "request sent without a selected key"
        );
        // Naming a variable that is not set likewise sends nothing.
        session::save_setting("api_key_env", json!("FH_TEST_MODELS_KEY")).unwrap();
        assert_eq!(cmd_models(&ns), 1);
        assert_eq!(
            seen.load(Ordering::SeqCst),
            0,
            "request sent without a selected key"
        );
        // With the named variable set, the listing goes out with that key only.
        std::env::set_var("FH_TEST_MODELS_KEY", "other-key");
        assert_eq!(cmd_models(&ns), 0);
        assert_eq!(seen.load(Ordering::SeqCst), 1);
        assert_eq!(keys.lock().unwrap().as_slice(), ["other-key"]);
        std::env::remove_var("ANTHROPIC_API_KEY");
        std::env::remove_var("FH_TEST_MODELS_KEY");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn key_services_cover_the_login_choices() {
        assert_eq!(KEY_SERVICES.len(), 21);
        // aimlapi sits right after openrouter, in both preset lists.
        let names: Vec<&str> = KEY_SERVICES.iter().map(|(name, _, _, _)| *name).collect();
        let at = names.iter().position(|name| *name == "openrouter").unwrap();
        assert_eq!(names[at + 1], "aimlapi");
        assert_eq!(
            KEY_SERVICES[at + 1],
            ("aimlapi", "AI/ML API", providers::CHAT, "AIMLAPI_API_KEY")
        );
        assert_eq!(GOOGLE_SERVICES.len(), 2);
        let ns = parse(&["login", "--key-env", "MY_KEY"]).unwrap();
        let (label, provider, name) = key_target(&ns).unwrap();
        assert_eq!(
            (label.as_str(), provider, name.as_str()),
            ("MY_KEY", None, "MY_KEY")
        );
        let ns = parse(&["logout", "anthropic"]).unwrap();
        let (label, provider, name) = key_target(&ns).unwrap();
        assert_eq!(label, "Anthropic");
        assert_eq!(provider, Some(providers::ANTHROPIC));
        assert_eq!(name, "ANTHROPIC_API_KEY");
    }

    #[test]
    fn fmt_bytes_and_commas_match_python() {
        assert_eq!(fmt_bytes(0), "0 B");
        assert_eq!(fmt_bytes(512), "512 B");
        assert_eq!(fmt_bytes(1536), "1.5 KB");
        assert_eq!(fmt_bytes(5 * 1024 * 1024), "5.0 MB");
        assert_eq!(commas(1234567), "1,234,567");
        assert_eq!(commas(-42), "-42");
        assert_eq!(py_g(7.0), "7");
        assert_eq!(py_g(0.5), "0.5");
    }
}
