//! Per-turn snapshots of the working directory, for /undo (parity port of `snapshots.py`).
//!
//! Every folder worked in has one private git repository under ~/.freehand/snapshots/, shared by
//! all its sessions: its work tree is the folder, and before every turn the current files are
//! committed there; /undo compares that checkpoint with the files now and restores what the turn
//! changed. A session only keeps the list of its own checkpoints (snapshots.json), so a second
//! session in a folder adds what changed, not another copy of everything. In a git repository the
//! private one borrows the project's object store (objects/info/alternates): files the project has
//! committed are already there and are not stored again. Nothing is ever written to the project's
//! own repository, index or branches. Files the project's .gitignore excludes are not snapshotted
//! (and so not restored). Sessions from before this keep their own <session>/snapshots.git.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use crate::safepath;
use sha2::{Digest as _, Sha256};

pub const TIMEOUT_S: u64 = 30;
/// Left out of snapshots: a file larger than this (data, media, archives: rarely what a turn
/// edits, and copying them into every session cost seconds before the first model call and
/// hundreds of megabytes per session), and what can be made again. A file once left out stays out
/// for the session, so undo never mistakes it for a new file.
pub const MAX_FILE_BYTES: u64 = 1024 * 1024;
pub const ALWAYS_LEFT_OUT: [&str; 10] = [
    "node_modules/",
    ".venv/",
    "venv/",
    "__pycache__/",
    "*.pyc",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".tox/",
    ".DS_Store",
];
/// The project's own .git/config is read by rev-parse here, and core.fsmonitor there would run a
/// command it names. Paths as they are: 说明.md, not "\350…".
pub const GIT: [&str; 5] = [
    "git",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.quotePath=false",
];
pub const IDENTITY: [&str; 6] = [
    "-c",
    "user.name=freehand",
    "-c",
    "user.email=freehand@localhost",
    "-c",
    "commit.gpgsign=false",
];

/// `SnapshotError` and its subclasses `SnapshotTimeout` / `SnapshotConflict`; the message is the
/// Python exception's text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    Error(String),
    Timeout(String),
    /// Someone changed the same lines a turn changed. Nothing was restored; force overwrites them.
    Conflict {
        paths: Vec<String>,
        message: String,
    },
}

impl SnapshotError {
    pub fn message(&self) -> &str {
        match self {
            SnapshotError::Error(m) | SnapshotError::Timeout(m) => m,
            SnapshotError::Conflict { message, .. } => message,
        }
    }
    pub fn is_timeout(&self) -> bool {
        matches!(self, SnapshotError::Timeout(_))
    }
    pub fn is_conflict(&self) -> bool {
        matches!(self, SnapshotError::Conflict { .. })
    }
    pub fn paths(&self) -> Option<&[String]> {
        match self {
            SnapshotError::Conflict { paths, .. } => Some(paths),
            _ => None,
        }
    }
    fn conflict(paths: Vec<String>) -> Self {
        let shown = paths[..paths.len().min(10)].join(", ")
            + &if paths.len() > 10 {
                format!(" and {} more", paths.len() - 10)
            } else {
                String::new()
            };
        let message = format!(
            "{shown} changed after the agent edited {}, in the same places. Nothing was restored, \
             so those changes are kept.",
            if paths.len() > 1 { "them" } else { "it" }
        );
        SnapshotError::Conflict { paths, message }
    }
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}
impl std::error::Error for SnapshotError {}

pub type Result<T> = std::result::Result<T, SnapshotError>;

fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(SnapshotError::Error(message.into()))
}

/// The folder's snapshot repository, shared by every session that works in it.
pub fn store_for(workdir: &Path) -> PathBuf {
    let root = crate::auth::home();
    let resolved = resolve(workdir);
    let digest = Sha256::digest(resolved.to_string_lossy().as_bytes());
    let key = crate::osutil::hex_lower(&digest[..8]);
    let name = resolved
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "root".to_string());
    root.join("snapshots").join(format!("{name}-{key}"))
}

/// `Path.resolve()`: absolute, symlinks resolved as far as the path exists.
pub(crate) fn resolve(path: &Path) -> PathBuf {
    if let Ok(p) = std::fs::canonicalize(path) {
        return p;
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("/"))
            .join(path)
    };
    // Resolve the longest existing prefix, then append the rest normalized.
    let mut prefix = abs.as_path();
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(p) = std::fs::canonicalize(prefix) {
            let mut out = p;
            for part in rest.iter().rev() {
                out.push(part);
            }
            return normalize(&out);
        }
        match (prefix.parent(), prefix.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                prefix = parent;
            }
            _ => return normalize(&abs),
        }
    }
}

fn normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        out.push("/");
    }
    out
}

/// Whether names in *folder* ignore case, as on a Windows drive in WSL. An entry with a letter in
/// its name tells (the same file under the name with its case swapped); the folder's own name
/// speaks for its parent, as a fallback.
pub fn ignores_case(folder: &Path) -> bool {
    let entries: Vec<PathBuf> = match std::fs::read_dir(folder) {
        Ok(read) => read
            .take(200)
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect(),
        Err(_) => return false,
    };
    for path in entries.iter().chain(std::iter::once(&folder.to_path_buf())) {
        let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        let swapped: String = name
            .chars()
            .flat_map(|c| {
                if c.is_uppercase() {
                    c.to_lowercase().collect::<Vec<_>>()
                } else if c.is_lowercase() {
                    c.to_uppercase().collect::<Vec<_>>()
                } else {
                    vec![c]
                }
            })
            .collect();
        if swapped == name {
            continue;
        }
        if let Some(same) = same_file(path, &path.with_file_name(&swapped)) {
            return same;
        }
    }
    false
}

#[cfg(unix)]
fn same_file(path: &Path, swapped: &Path) -> Option<bool> {
    use std::os::unix::fs::MetadataExt as _;
    let a = std::fs::symlink_metadata(path).ok()?;
    Some(std::fs::symlink_metadata(swapped).is_ok_and(|b| (a.dev(), a.ino()) == (b.dev(), b.ino())))
}

#[cfg(windows)]
fn same_file(path: &Path, swapped: &Path) -> Option<bool> {
    // Windows canonicalization returns the on-disk spelling. Don't follow links or
    // junctions: different entries could point at the same target.
    if crate::osutil::is_link(path) || crate::osutil::is_link(swapped) {
        return None;
    }
    let actual = std::fs::canonicalize(path).ok()?;
    Some(std::fs::canonicalize(swapped).is_ok_and(|other| other == actual))
}

#[cfg(not(any(unix, windows)))]
fn same_file(_path: &Path, _swapped: &Path) -> Option<bool> {
    Some(false)
}

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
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

fn py_float(v: Option<&Value>, default: f64) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        Some(Value::Bool(b)) => f64::from(*b),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(default),
        _ => default,
    }
}

/// Python `json.dumps(value, indent=1)` (ensure_ascii, the default) plus the trailing newline
/// `_save` writes.
fn dumps_indent1_ascii(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, 0, &mut out);
    out
}

fn write_json(value: &Value, level: usize, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&py_number(n)),
        Value::String(s) => write_json_string(s, out),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('\n');
                out.push_str(&" ".repeat(level + 1));
                write_json(item, level + 1, out);
            }
            out.push('\n');
            out.push_str(&" ".repeat(level));
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('\n');
                out.push_str(&" ".repeat(level + 1));
                write_json_string(key, out);
                out.push_str(": ");
                write_json(item, level + 1, out);
            }
            out.push('\n');
            out.push_str(&" ".repeat(level));
            out.push('}');
        }
    }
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
        format!("{f:.1}") // Python json writes 2.0, not 2
    } else {
        format!("{f}")
    }
}

fn write_json_string(s: &str, out: &mut String) {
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
            c if (c as u32) < 0x7f => out.push(c),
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

// ---- subprocess with a timeout (subprocess.run(timeout=...)) ------------------------------------ //

enum RunFail {
    NotFound,
    Timeout,
    Io(String),
}

struct RunOut {
    code: i32,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

fn run_timeout(
    argv: &[String],
    cwd: Option<&Path>,
    env: Option<&[(String, String)]>,
    timeout_s: u64,
) -> std::result::Result<RunOut, RunFail> {
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    if let Some(vars) = env {
        cmd.env_clear().envs(vars.iter().cloned());
    }
    let mut child: Child = cmd.spawn().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            RunFail::NotFound
        } else {
            RunFail::Io(e.to_string())
        }
    })?;
    let mut out_pipe = child.stdout.take().expect("piped stdout");
    let mut err_pipe = child.stderr.take().expect("piped stderr");
    let out_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out_pipe.read_to_end(&mut buf);
        buf
    });
    let err_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err_pipe.read_to_end(&mut buf);
        buf
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(timeout_s);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_thread.join();
                    let _ = err_thread.join();
                    return Err(RunFail::Timeout);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(RunFail::Io(e.to_string())),
        }
    };
    Ok(RunOut {
        code: status.code().unwrap_or(-1),
        stdout: out_thread.join().unwrap_or_default(),
        stderr: err_thread.join().unwrap_or_default(),
    })
}

fn clean_env() -> Vec<(String, String)> {
    std::env::vars_os()
        .filter(|(k, _)| !k.to_string_lossy().starts_with("GIT_"))
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect()
}

// ---- the reentrant lock (threading.RLock + flock) ------------------------------------------------ //

struct LockState {
    owner: Option<ThreadId>,
    depth: usize,
    flock_file: Option<std::fs::File>,
    flocked: bool,
}

struct State {
    disabled: Option<String>,
    permanent_disabled: bool,
    consecutive_timeouts: u32,
    overwritten: Option<(String, Vec<String>)>,
    left_out: usize,
    ignore_case: Option<bool>,
    /// Test hooks (the monkeypatched `MAX_FILE_BYTES` / subprocess in the Python tests).
    max_file_bytes: u64,
    timeout_s: u64,
    fail_next_add: bool,
}

/// One completion signal for synchronous checkpoint ordering and async tool calls.
#[derive(Clone, Default)]
pub struct SnapshotEvent(Arc<SnapshotSignal>);

#[derive(Default)]
struct SnapshotSignal {
    done: Mutex<bool>,
    condvar: Condvar,
    notify: tokio::sync::Notify,
}

impl SnapshotEvent {
    fn set(&self) {
        *self.0.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.0.condvar.notify_all();
        self.0.notify.notify_waiters();
    }
    pub fn is_set(&self) -> bool {
        *self.0.done.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub async fn wait_async(&self) {
        // Subscribe before checking the latch: notify_waiters can race the first poll,
        // and a subagent may start waiting after the snapshot has already finished.
        let ready = self.0.notify.notified();
        if !self.is_set() {
            ready.await;
        }
    }
    pub fn wait(&self) {
        let mut done = self.0.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.0.condvar.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        let done = self.0.done.lock().unwrap_or_else(|e| e.into_inner());
        let (done, _) = self
            .0
            .condvar
            .wait_timeout_while(done, timeout, |d| !*d)
            .unwrap_or_else(|e| e.into_inner());
        *done
    }
}

/// What `plan` would put at a path: nothing, a (mode, object) from a commit, or merged bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanResult {
    Absent,
    Version(String, String),
    Bytes(Vec<u8>),
}

/// `plan()`'s steps: (path, how, result, source) per file.
pub type PlanStep = (String, String, PlanResult, String);
/// `undo()`'s return: the checkpoint taken back and the changes made.
pub type Undone = (Map<String, Value>, Vec<(String, String)>);

#[derive(Clone)]
pub struct Snapshots {
    pub git_dir: PathBuf,
    pub index: PathBuf,
    pub workdir: PathBuf,
    state: Arc<Mutex<State>>,
    lock: Arc<(Mutex<LockState>, Condvar)>,
}

struct LockedGuard {
    lock: Arc<(Mutex<LockState>, Condvar)>,
}

impl Drop for LockedGuard {
    fn drop(&mut self) {
        let (mutex, cvar) = &*self.lock;
        let mut state = mutex.lock().unwrap_or_else(|e| e.into_inner());
        state.depth = state.depth.saturating_sub(1);
        if state.depth == 0 {
            state.owner = None;
            state.flocked = false;
            // Unlock explicitly: closing alone does not release a flock while
            // a duplicate fd exists (a forked child that inherited it), which
            // would leave other processes blocked on a lock nobody holds.
            if let Some(file) = state.flock_file.take() {
                flock_unlock(&file);
            }
            cvar.notify_all();
        }
    }
}

/// A filesystem root (`/`, `C:\\`): undo is off there, as in the home directory.
fn at_root(folder: &Path) -> bool {
    folder.is_absolute() && folder.parent().is_none()
}

impl Snapshots {
    pub fn new(session_dir: &Path, workdir: &Path) -> Self {
        let own = session_dir.join("snapshots.git"); // a session from before the shared store
        let git_dir = if own.join("HEAD").exists() {
            own
        } else {
            store_for(workdir)
        };
        let mut state = State {
            disabled: None,
            permanent_disabled: false,
            consecutive_timeouts: 0,
            overwritten: None,
            left_out: 0,
            ignore_case: None,
            max_file_bytes: MAX_FILE_BYTES,
            timeout_s: TIMEOUT_S,
            fail_next_add: false,
        };
        let home = resolve(&home_dir());
        if resolve(workdir) == home || at_root(&resolve(workdir)) {
            state.disabled = Some(format!(
                "undo is off when working directly in {}",
                workdir.display()
            ));
            state.permanent_disabled = true;
        }
        Snapshots {
            git_dir,
            index: session_dir.join("snapshots.json"),
            workdir: workdir.to_path_buf(),
            state: Arc::new(Mutex::new(state)),
            lock: Arc::new((
                Mutex::new(LockState {
                    owner: None,
                    depth: 0,
                    flock_file: None,
                    flocked: false,
                }),
                Condvar::new(),
            )),
        }
    }

    pub fn disabled(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .disabled
            .clone()
    }

    /// (commit of the files before, paths) after a forced restore.
    pub fn clear_overwritten(&self) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .overwritten = None;
    }

    pub fn overwritten(&self) -> Option<(String, Vec<String>)> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .overwritten
            .clone()
    }

    pub fn left_out(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .left_out
    }

    fn clear_stale_index_lock(&self) {
        let _ = std::fs::remove_file(self.git_dir.join("index.lock"));
    }

    /// One git at a time in the repository: across threads (the lock) and across processes (a
    /// file lock, as the terminal and the browser may work in the same folder at once).
    fn locked(&self) -> LockedGuard {
        let me = std::thread::current().id();
        let (mutex, cvar) = &*self.lock;
        let mut state = mutex.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match state.owner {
                None => break,
                Some(owner) if owner == me => {
                    state.depth += 1;
                    return LockedGuard {
                        lock: self.lock.clone(),
                    };
                }
                Some(_) => {
                    state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        state.owner = Some(me);
        state.depth = 1;
        let _ = std::fs::create_dir_all(&self.git_dir);
        let mut flocked = false;
        let mut file = None;
        let mut options = std::fs::OpenOptions::new();
        // read+write, not append: LockFileEx needs GENERIC_READ/WRITE on Windows.
        options.create(true).read(true).write(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            // Git/bash children must not inherit the lock fd.
            options.custom_flags(libc::O_CLOEXEC);
        }
        if let Ok(f) = options.open(self.git_dir.join("freehand.lock")) {
            flocked = flock_exclusive(&f);
            file = Some(f);
        }
        state.flocked = flocked;
        state.flock_file = file;
        if flocked {
            self.clear_stale_index_lock();
        }
        LockedGuard {
            lock: self.lock.clone(),
        }
    }

    fn flocked(&self) -> bool {
        self.lock
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .flocked
    }

    /// The full git argv for *args*: snapshot blobs must keep the original bytes, not
    /// Git for Windows' global checkout preferences (`core.autocrlf=false`).
    fn git_command(&self, args: &[String]) -> Vec<String> {
        let ignore_case = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.ignore_case.is_none() {
                state.ignore_case = Some(ignores_case(&self.workdir));
            }
            state.ignore_case.unwrap_or(false)
        };
        let mut argv: Vec<String> = GIT.iter().map(|s| s.to_string()).collect();
        if ignore_case {
            argv.push("-c".into());
            argv.push("core.ignorecase=true".into());
        }
        argv.push("-c".into());
        argv.push("core.autocrlf=false".into());
        argv.push(format!("--git-dir={}", self.git_dir.display()));
        argv.push(format!("--work-tree={}", self.workdir.display()));
        argv.extend(IDENTITY.iter().map(|s| s.to_string()));
        argv.extend(args.iter().cloned());
        argv
    }

    /// *command* with each batch of *paths* appended: at most 200 paths, and on
    /// Windows short enough for CreateProcessW beside the full prefix.
    fn batches(&self, command: &[String], paths: &[String]) -> Result<Vec<Vec<String>>> {
        let groups = crate::osutil::git_batches(&self.git_command(command), paths)
            .map_err(SnapshotError::Error)?;
        Ok(groups
            .into_iter()
            .map(|group| {
                let mut args = command.to_vec();
                args.extend(group);
                args
            })
            .collect())
    }

    /// Validate every checkout batch before the first deletion, including the longer
    /// `:(literal)` form. Returns (git args, plain paths) per batch.
    fn checkout_plan(
        &self,
        sources: &[(String, Vec<String>)],
    ) -> Result<Vec<(Vec<String>, Vec<String>)>> {
        let mut plan = Vec::new();
        for (source, paths) in sources {
            let literal: Vec<String> = paths.iter().map(|p| format!(":(literal){p}")).collect();
            let command = vec!["checkout".to_string(), source.clone(), "--".to_string()];
            let groups = crate::osutil::git_batches(&self.git_command(&command), &literal)
                .map_err(SnapshotError::Error)?;
            let mut at = 0;
            for group in groups {
                let plain = paths[at..at + group.len()].to_vec();
                at += group.len();
                let mut args = command.clone();
                args.extend(group);
                plan.push((args, plain));
            }
        }
        Ok(plan)
    }

    fn git(&self, args: &[&str], check: bool) -> Result<String> {
        let env = clean_env();
        // The repository sits on FREEHAND_HOME's file system. Where the work tree's ignores case
        // and that one does not (a Windows drive in WSL), git must compare names as the work tree
        // does: otherwise a case-only rename looks like a new file beside the old one, and undo
        // deletes the only copy. Given on every call, so repositories made before this are
        // covered too.
        let timeout_s = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .timeout_s;
        let argv = self.git_command(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let out = {
            let _guard = self.locked();
            // Test hook: one `add` that times out (and leaves a stale index.lock), as the
            // monkeypatched subprocess.run in test_snapshot_stale_lock.py.
            let fail = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let fail = state.fail_next_add && args.first() == Some(&"add");
                if fail {
                    state.fail_next_add = false;
                }
                fail
            };
            if fail {
                let _ = std::fs::write(self.git_dir.join("index.lock"), "");
                if self.flocked() {
                    self.clear_stale_index_lock();
                }
                return Err(SnapshotError::Timeout(format!(
                    "snapshot took longer than {timeout_s}s (too many files?)"
                )));
            }
            match run_timeout(&argv, Some(&self.workdir), Some(&env), timeout_s) {
                Ok(out) => out,
                Err(RunFail::NotFound) => {
                    self.state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .permanent_disabled = true;
                    return err("git is not installed");
                }
                Err(RunFail::Timeout) => {
                    if self.flocked() {
                        self.clear_stale_index_lock();
                    }
                    return Err(SnapshotError::Timeout(format!(
                        "snapshot took longer than {timeout_s}s (too many files?)"
                    )));
                }
                Err(RunFail::Io(message)) => return err(message),
            }
        };
        if check && out.code != 0 {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            let text = if stderr.is_empty() { stdout } else { stderr };
            return err(text.trim().chars().take(500).collect::<String>());
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    pub fn entries(&self) -> Vec<Map<String, Value>> {
        let Ok(text) = crate::osutil::read_text(&self.index) else {
            return Vec::new();
        };
        match serde_json::from_str::<Value>(&text) {
            Ok(Value::Array(items)) => items
                .into_iter()
                .filter_map(|item| match item {
                    Value::Object(map) => Some(map),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Whether *commit* is still one of this session's checkpoints (an undo drops it).
    pub fn has_checkpoint(&self, commit: &str) -> bool {
        self.entries()
            .iter()
            .any(|entry| entry.get("commit").and_then(Value::as_str) == Some(commit))
    }

    // The message record can outlive the checkpoint after an undo. Treating an unknown
    // commit as "restore everything since it" would bypass the conflict check and
    // overwrite later edits.
    fn checkpoint_index(&self, commit: &str, entries: &[Map<String, Value>]) -> Result<usize> {
        entries
            .iter()
            .position(|entry| entry.get("commit").and_then(Value::as_str) == Some(commit))
            .ok_or_else(|| {
                SnapshotError::Error(
                    "That file checkpoint is no longer in this session; only the conversation can go back."
                        .to_string(),
                )
            })
    }

    /// ui.py's `snaps._save`: the index as given (undo drops a checkpoint with no changes).
    pub fn save_entries(&self, entries: &[Map<String, Value>]) {
        self.save(entries);
    }

    fn save(&self, entries: &[Map<String, Value>]) {
        let value = Value::Array(entries.iter().cloned().map(Value::Object).collect());
        // Through a temporary file in the same directory, renamed over the index: truncating
        // the index in place would leave a half-written file (and no undo entries) if the
        // process dies or the write fails partway.
        if let Err(e) = self.save_atomic(&format!("{}\n", dumps_indent1_ascii(&value))) {
            eprintln!(
                "freehand: could not save the snapshot index {}: {e}",
                self.index.display()
            );
        }
    }

    fn save_atomic(&self, text: &str) -> std::io::Result<()> {
        use std::io::Write as _;
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = self
            .index
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let tmp = self.index.with_file_name(format!(
            ".{name}.{}.{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        let written = (|| {
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(text.as_bytes())?;
            file.sync_all()?;
            crate::osutil::replace(&tmp, &self.index)
        })();
        if written.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        written
    }

    fn commit(&self, message: &str) -> Result<String> {
        let _guard = self.locked();
        if !self.git_dir.join("HEAD").exists() {
            self.git(&["init", "-q"], true)?;
            let _ = std::fs::create_dir_all(self.git_dir.join("info"));
            append_file(
                &self.git_dir.join("info").join("exclude"),
                &(ALWAYS_LEFT_OUT.join("\n") + "\n"),
            );
            let _ = std::fs::write(
                self.git_dir.join("workdir"),
                format!("{}\n", resolve(&self.workdir).display()),
            );
            self.borrow_objects();
        }
        // A nested repository with no commit yet cannot be a gitlink, and `add -A` fails on it
        // (which turned undo off). It is skipped only until it has a commit, so the restore check
        // still sees it then.
        let unborn: Vec<String> = self
            .leave_out_large()?
            .into_iter()
            .filter(|p| !self.has_commit(p))
            .collect();
        let mut args: Vec<String> = vec!["add".into(), "-A".into(), "--".into(), ".".into()];
        args.extend(
            unborn
                .iter()
                .map(|p| format!(":(exclude,literal){}", p.trim_end_matches('/'))),
        );
        self.git(&args.iter().map(|s| s.as_str()).collect::<Vec<_>>(), true)?;
        self.git(
            &[
                "commit",
                "-q",
                "--allow-empty",
                "--no-verify",
                "-m",
                message,
            ],
            true,
        )?;
        Ok(self.git(&["rev-parse", "HEAD"], true)?.trim().to_string())
    }

    /// In a git repository: read the project's objects instead of storing a copy (never written to).
    fn borrow_objects(&self) {
        let env = clean_env();
        let argv: Vec<String> = GIT
            .iter()
            .map(|s| s.to_string())
            .chain(["rev-parse".to_string(), "--git-common-dir".to_string()])
            .collect();
        let timeout_s = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .timeout_s;
        let Ok(out) = run_timeout(&argv, Some(&self.workdir), Some(&env), timeout_s) else {
            return;
        };
        let common = if out.code == 0 {
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        } else {
            String::new()
        };
        if common.is_empty() {
            return;
        }
        let objects = resolve(&self.workdir.join(&common)).join("objects");
        if objects.is_dir() && resolve(&objects) != resolve(&self.git_dir.join("objects")) {
            let _ = std::fs::create_dir_all(self.git_dir.join("objects").join("info"));
            let _ = std::fs::write(
                self.git_dir.join("objects").join("info").join("alternates"),
                format!("{}\n", objects.display()),
            );
        }
    }

    fn has_commit(&self, path: &str) -> bool {
        let env = clean_env();
        let argv: Vec<String> = GIT
            .iter()
            .map(|s| s.to_string())
            .chain(
                ["rev-parse", "--verify", "-q", "HEAD"]
                    .iter()
                    .map(|s| s.to_string()),
            )
            .collect();
        let timeout_s = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .timeout_s;
        matches!(
            run_timeout(&argv, Some(&self.workdir.join(path)), Some(&env), timeout_s),
            Ok(out) if out.code == 0
        )
    }

    /// Files not in the snapshots yet that are larger than MAX_FILE_BYTES: excluded for good (see
    /// above). Returns the nested git repositories not in the snapshots yet (listed as "name/").
    fn leave_out_large(&self) -> Result<Vec<String>> {
        let max = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .max_file_bytes;
        let mut big: Vec<String> = Vec::new();
        let mut nested: Vec<String> = Vec::new();
        for path in self
            .git(&["ls-files", "--others", "--exclude-standard", "-z"], true)?
            .split('\0')
        {
            if path.ends_with('/') {
                nested.push(path.to_string());
                continue;
            }
            if !path.is_empty() {
                if let Ok(meta) = std::fs::metadata(self.workdir.join(path)) {
                    if meta.len() > max {
                        big.push(path.to_string());
                    }
                }
            }
        }
        if !big.is_empty() {
            let text: String = big.iter().map(|p| format!("/{}\n", literal(p))).collect();
            append_file(&self.git_dir.join("info").join("exclude"), &text);
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .left_out += big.len();
        Ok(nested)
    }

    /// `checkpoint()` in a thread of its own, so a turn's first model call does not wait for it;
    /// *then* gets the commit. The event is set once both are done: the agent runs no command
    /// before (Agent.tools_gate).
    pub fn checkpoint_async<F>(
        &self,
        label: &str,
        then: F,
        lock: Option<Arc<Mutex<()>>>,
        after: Option<SnapshotEvent>,
    ) -> std::result::Result<SnapshotEvent, String>
    where
        F: FnOnce(Option<String>) + Send + 'static,
    {
        // Reserve before scheduling: a reply can finish even before the worker gets
        // its first timeslice. The shared lock is held through the final callback, so
        // deletion meanwhile is refused.
        let session_dir = self
            .index
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_default();
        let guard = crate::session::checkpointing(&session_dir)?;
        let done = SnapshotEvent::default();
        let snaps = self.clone();
        let label = label.to_string();
        let event = done.clone();
        std::thread::Builder::new()
            .name("freehand-snapshot".to_string())
            .spawn(move || {
                if let Some(after) = after {
                    after.wait();
                }
                let commit = match &lock {
                    Some(lock) => {
                        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                        snaps.checkpoint(&label)
                    }
                    None => snaps.checkpoint(&label),
                };
                then(commit);
                drop(guard);
                event.set();
            })
            .map_err(|e| e.to_string())?;
        Ok(done)
    }

    /// Record the files as they are before a turn. Returns the commit, or None when undo is
    /// unavailable.
    pub fn checkpoint(&self, label: &str) -> Option<String> {
        {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.permanent_disabled {
                return None;
            }
        }
        let short: String = label.chars().take(200).collect();
        let commit = match self.commit(&format!("before: {short}")) {
            Ok(commit) => commit,
            Err(exc) if exc.is_timeout() => {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                state.consecutive_timeouts += 1;
                if state.consecutive_timeouts >= 2 {
                    state.permanent_disabled = true;
                    state.disabled = Some(format!("undo is off for this session: {exc}"));
                } else {
                    state.disabled = Some(format!(
                        "undo is off until the next checkpoint succeeds: {exc}"
                    ));
                }
                return None;
            }
            Err(exc) => {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                state.consecutive_timeouts = 0;
                let reason = if state.permanent_disabled {
                    "for this session"
                } else {
                    "until the next checkpoint succeeds"
                };
                state.disabled = Some(format!("undo is off {reason}: {exc}"));
                return None;
            }
        };
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.consecutive_timeouts = 0;
            state.disabled = None;
        }
        // Read, append and write as one step across processes, under the snapshot lock.
        let _guard = self.locked();
        let mut entries = self.entries();
        let mut entry = Map::new();
        entry.insert("commit".into(), json!(commit));
        entry.insert("label".into(), json!(short));
        entry.insert("time".into(), json!(now()));
        entry.insert(
            "owner".into(),
            json!(self
                .index
                .parent()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()),
        );
        entries.push(entry);
        self.save(&entries);
        Some(commit)
    }

    /// Forget one checkpoint, under the lock so a checkpoint another process adds
    /// meanwhile is not lost.
    pub fn drop(&self, commit: &str) -> bool {
        let _guard = self.locked();
        let entries = self.entries();
        let kept: Vec<Map<String, Value>> = entries
            .iter()
            .filter(|entry| entry.get("commit").and_then(Value::as_str) != Some(commit))
            .cloned()
            .collect();
        if kept.len() == entries.len() {
            return false;
        }
        self.save(&kept);
        true
    }

    /// Record the end of a turn, so undo cannot claim later edits as that turn's work.
    pub fn finish(&self, commit: &str, end: &str) {
        let _guard = self.locked();
        let mut entries = self.entries();
        for entry in entries.iter_mut() {
            if entry.get("commit").and_then(Value::as_str) == Some(commit) {
                entry.insert("end".into(), json!(end));
                entry.insert("end_time".into(), json!(now()));
            }
        }
        self.save(&entries);
    }

    /// What going back before *entries* (oldest first) does to each file they changed, as (path,
    /// how, result, source). The turns' own edits are taken back newest first, as `git revert`
    /// would, so what changed between and after them stays. *how*: "restore" (no one else touched
    /// it), "kept" (taken back around someone else's change), "conflict" (someone changed the
    /// same lines; *result* is then the file before the first turn). Also returns the commit of
    /// the files now. None for older checkpoints without an end boundary.
    pub fn plan(&self, entries: &[Map<String, Value>]) -> Result<Option<(String, Vec<PlanStep>)>> {
        if entries.is_empty() || !entries.iter().all(|e| truthy(e.get("end"))) {
            return Ok(None); // Older snapshots have no end boundary; their original semantics are retained.
        }
        let (first, last) = (&entries[0], &entries[entries.len() - 1]);
        // Checkpoints can overlap across processes. A whole-folder snapshot cannot establish
        // authorship then.
        if let Some(root) = self.index.parent().and_then(|p| p.parent()) {
            let mine: HashSet<&str> = entries
                .iter()
                .filter_map(|e| e.get("commit").and_then(Value::as_str))
                .collect();
            if let Ok(read) = std::fs::read_dir(root) {
                for item in read.flatten() {
                    let index = item.path().join("snapshots.json");
                    if index == self.index || !index.is_file() {
                        continue;
                    }
                    let Ok(others_text) = crate::osutil::read_text(&index) else {
                        continue;
                    };
                    let Ok(cfg_text) = crate::osutil::read_text(&item.path().join("config.json"))
                    else {
                        continue;
                    };
                    let (Ok(Value::Array(others)), Ok(cfg)) = (
                        serde_json::from_str::<Value>(&others_text),
                        serde_json::from_str::<Value>(&cfg_text),
                    ) else {
                        continue;
                    };
                    let workdir = cfg.get("workdir").and_then(Value::as_str).unwrap_or("/");
                    if resolve(Path::new(workdir)) != resolve(&self.workdir) {
                        continue;
                    }
                    let owner = item.file_name().to_string_lossy().into_owned();
                    for other in others.iter().filter_map(Value::as_object) {
                        if other.get("owner").and_then(Value::as_str) != Some(owner.as_str())
                            || other
                                .get("commit")
                                .and_then(Value::as_str)
                                .is_some_and(|c| mine.contains(c))
                        {
                            continue;
                        }
                        if py_float(other.get("time"), 0.0) < py_float(last.get("end_time"), 0.0)
                            && py_float(other.get("end_time"), f64::INFINITY)
                                > py_float(first.get("time"), 0.0)
                        {
                            return err(
                                "Another session overlapped this turn in the same folder. \
                                 Authorship is ambiguous; review the diff and restore individual \
                                 changes in Git, or use separate worktrees for parallel work.",
                            );
                        }
                    }
                }
            }
        }
        let now_commit = self.commit("before safe restore")?;
        let mut owned_set: BTreeSet<String> = BTreeSet::new();
        for entry in entries {
            let (from, to) = (
                entry.get("commit").and_then(Value::as_str).unwrap_or(""),
                entry.get("end").and_then(Value::as_str).unwrap_or(""),
            );
            let out = self.git(
                &["diff", "--name-status", "--no-renames", "-z", from, to],
                true,
            )?;
            for (_, path) in Self::pairs(&out) {
                owned_set.insert(path);
            }
        }
        let owned: Vec<String> = owned_set.into_iter().collect();
        let mut commits: Vec<String> = vec![now_commit.clone()];
        for entry in entries {
            for key in ["commit", "end"] {
                if let Some(c) = entry.get(key).and_then(Value::as_str) {
                    if !commits.iter().any(|x| x == c) {
                        commits.push(c.to_string());
                    }
                }
            }
        }
        let mut trees: HashMap<String, HashMap<String, (String, String)>> = HashMap::new();
        for commit in &commits {
            trees.insert(commit.clone(), self.tree(commit, &owned)?);
        }
        let version = |trees: &HashMap<String, HashMap<String, (String, String)>>,
                       commit: &str,
                       path: &str|
         -> PlanResult {
            match trees.get(commit).and_then(|t| t.get(path)) {
                Some((mode, oid)) => PlanResult::Version(mode.clone(), oid.clone()),
                None => PlanResult::Absent,
            }
        };
        let mut out = Vec::new();
        for path in &owned {
            let mut result = version(&trees, &now_commit, path);
            let (mut how, mut source) = ("restore".to_string(), now_commit.clone());
            for entry in entries.iter().rev() {
                let entry_commit = entry.get("commit").and_then(Value::as_str).unwrap_or("");
                let entry_end = entry.get("end").and_then(Value::as_str).unwrap_or("");
                let before = version(&trees, entry_commit, path);
                let after = version(&trees, entry_end, path);
                if before == after {
                    continue;
                }
                if result == after {
                    result = before;
                    source = entry_commit.to_string();
                    continue;
                }
                match self.merge(&result, &after, &before)? {
                    None => {
                        how = "conflict".to_string();
                        source = first
                            .get("commit")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        result = version(&trees, &source, path);
                        break;
                    }
                    Some(merged) => {
                        result = PlanResult::Bytes(merged);
                        how = "kept".to_string();
                    }
                }
            }
            let now_version = version(&trees, &now_commit, path);
            let unchanged = result == now_version
                || match &result {
                    PlanResult::Bytes(bytes) => {
                        self.text(&now_version)?.as_deref() == Some(bytes.as_slice())
                    }
                    _ => false,
                };
            if !unchanged {
                out.push((path.clone(), how, result, source));
            }
        }
        Ok(Some((now_commit, out)))
    }

    /// path -> (mode, object id) in *commit*, for those of *paths* it has.
    fn tree(&self, commit: &str, paths: &[String]) -> Result<HashMap<String, (String, String)>> {
        let wanted: HashSet<&str> = paths.iter().map(|p| p.as_str()).collect();
        let mut found = HashMap::new();
        let command: Vec<String> = ["ls-tree", "-r", "-z", "--full-tree", commit, "--"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        for args in self.batches(&command, paths)? {
            for row in self
                .git(&args.iter().map(|s| s.as_str()).collect::<Vec<_>>(), true)?
                .split('\0')
            {
                let Some((meta, path)) = row.split_once('\t') else {
                    continue;
                };
                if wanted.contains(path) {
                    let mut parts = meta.split(' ');
                    let mode = parts.next().unwrap_or("");
                    let _kind = parts.next();
                    let oid = parts.next().unwrap_or("");
                    found.insert(path.to_string(), (mode.to_string(), oid.to_string()));
                }
            }
        }
        Ok(found)
    }

    fn blob(&self, oid: &str) -> Result<Vec<u8>> {
        let env = clean_env();
        let argv: Vec<String> = GIT
            .iter()
            .map(|s| s.to_string())
            .chain([
                format!("--git-dir={}", self.git_dir.display()),
                "cat-file".to_string(),
                "blob".to_string(),
                oid.to_string(),
            ])
            .collect();
        let timeout_s = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .timeout_s;
        match run_timeout(&argv, None, Some(&env), timeout_s) {
            Ok(out) if out.code == 0 => Ok(out.stdout),
            Ok(out) => err(String::from_utf8_lossy(&out.stderr)
                .trim()
                .chars()
                .take(500)
                .collect::<String>()),
            Err(RunFail::Timeout) => Err(SnapshotError::Timeout(format!(
                "snapshot took longer than {timeout_s}s (too many files?)"
            ))),
            Err(RunFail::NotFound) => err("git is not installed"),
            Err(RunFail::Io(message)) => err(message),
        }
    }

    /// A version's bytes when lines can be merged: not absent, binary, a link or a nested
    /// repository.
    fn text(&self, version: &PlanResult) -> Result<Option<Vec<u8>>> {
        let bytes = match version {
            PlanResult::Version(mode, oid) if mode == "100644" || mode == "100755" => {
                Some(self.blob(oid)?)
            }
            PlanResult::Bytes(bytes) => Some(bytes.clone()),
            _ => None,
        };
        Ok(bytes.filter(|b| !b.contains(&0)))
    }

    /// *ours* with the change from *base* to *theirs* applied, or None when they overlap.
    fn merge(
        &self,
        ours: &PlanResult,
        base: &PlanResult,
        theirs: &PlanResult,
    ) -> Result<Option<Vec<u8>>> {
        let texts = [self.text(ours)?, self.text(base)?, self.text(theirs)?];
        if texts.iter().any(|t| t.is_none()) {
            return Ok(None);
        }
        let tmp = temp_dir("freehand-merge-");
        let mut names: Vec<String> = Vec::new();
        for (name, data) in ["current", "turn-end", "turn-start"]
            .iter()
            .zip(texts.iter())
        {
            let path = tmp.join(name);
            if std::fs::write(&path, data.as_deref().unwrap_or_default()).is_err() {
                let _ = std::fs::remove_dir_all(&tmp);
                return Ok(None);
            }
            names.push(path.to_string_lossy().into_owned());
        }
        let mut argv: Vec<String> = GIT.iter().map(|s| s.to_string()).collect();
        argv.push("merge-file".into());
        argv.push("-p".into());
        argv.extend(names);
        let timeout_s = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .timeout_s;
        let out = run_timeout(&argv, None, None, timeout_s);
        let _ = std::fs::remove_dir_all(&tmp);
        Ok(match out {
            Ok(out) if out.code == 0 => Some(out.stdout),
            _ => None,
        })
    }

    /// (status, path) for every file that differs between *commit* and the files now: A added, M
    /// modified, D deleted since the checkpoint.
    pub fn changes_since(&self, commit: &str) -> Result<Vec<(String, String)>> {
        let now_commit = self.commit("now")?;
        let out = self.git(
            &[
                "diff",
                "--name-status",
                "--no-renames",
                "-z",
                commit,
                &now_commit,
            ],
            true,
        )?;
        Ok(Self::pairs(&out))
    }

    /// What changed between *commit* and *to* (the files now when None): each file with its status
    /// and line counts, and the unified diff (cut at *max_chars*). *path* narrows it to a file or
    /// a folder.
    pub fn diff(
        &self,
        commit: &str,
        to: Option<&str>,
        max_chars: usize,
        path: &str,
        paths: Option<&[String]>,
    ) -> Result<Map<String, Value>> {
        let spec: Vec<String> = if !path.is_empty() {
            vec!["--".to_string(), path.to_string()]
        } else if let Some(paths) = paths.filter(|p| !p.is_empty()) {
            let mut spec = vec!["--".to_string()];
            spec.extend(paths.iter().map(|p| format!(":(literal){p}")));
            spec
        } else {
            Vec::new()
        };
        let _guard = self.locked();
        let to = match to {
            Some(to) => to.to_string(),
            None => self.commit("now")?,
        };
        let mut args: Vec<&str> = vec!["diff", "--name-status", "--no-renames", "-z", commit, &to];
        args.extend(spec.iter().map(|s| s.as_str()));
        let status: HashMap<String, String> = Self::pairs(&self.git(&args, true)?)
            .into_iter()
            .map(|(status, path)| (path, status))
            .collect();
        let mut files: Vec<Value> = Vec::new();
        let mut args: Vec<&str> = vec!["diff", "--numstat", "--no-renames", "-z", commit, &to];
        args.extend(spec.iter().map(|s| s.as_str()));
        for row in self.git(&args, true)?.split('\0') {
            let Some((added, rest)) = row.split_once('\t') else {
                continue;
            };
            let Some((deleted, path)) = rest.split_once('\t') else {
                continue;
            };
            if !path.is_empty() {
                let mut file = Map::new();
                file.insert("path".into(), json!(path));
                file.insert(
                    "status".into(),
                    json!(status.get(path).map(|s| s.as_str()).unwrap_or("M")),
                );
                file.insert("binary".into(), json!(added == "-"));
                file.insert(
                    "added".into(),
                    json!(
                        if !added.is_empty() && added.bytes().all(|b| b.is_ascii_digit()) {
                            added.parse::<i64>().unwrap_or(0)
                        } else {
                            0
                        }
                    ),
                );
                file.insert(
                    "deleted".into(),
                    json!(
                        if !deleted.is_empty() && deleted.bytes().all(|b| b.is_ascii_digit()) {
                            deleted.parse::<i64>().unwrap_or(0)
                        } else {
                            0
                        }
                    ),
                );
                files.push(Value::Object(file));
            }
        }
        let patch = if max_chars > 0 {
            let mut args: Vec<&str> = vec![
                "diff",
                "--no-renames",
                "--no-color",
                "--no-ext-diff",
                "--unified=3",
                commit,
                &to,
            ];
            args.extend(spec.iter().map(|s| s.as_str()));
            self.git(&args, true)?
        } else {
            String::new()
        };
        let cut = patch.chars().count() > max_chars;
        let patch: String = patch.chars().take(max_chars).collect();
        let mut out = Map::new();
        out.insert("commit".into(), json!(commit));
        out.insert("to".into(), json!(to));
        out.insert("files".into(), Value::Array(files));
        out.insert("patch".into(), json!(patch));
        out.insert("cut".into(), json!(cut));
        Ok(out)
    }

    fn pairs(out: &str) -> Vec<(String, String)> {
        let parts: Vec<&str> = out.split('\0').filter(|p| !p.is_empty()).collect();
        parts
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0].to_string(), pair[1].to_string()))
            .collect()
    }

    /// Take back the last turn's edits and drop its checkpoint. Returns (checkpoint, changes), or
    /// None.
    pub fn undo(&self, require_end: bool, force: bool) -> Result<Option<Undone>> {
        let _guard = self.locked();
        let entries = self.entries();
        let Some(last) = entries.last().cloned() else {
            return Ok(None);
        };
        let planned = self.plan(std::slice::from_ref(&last))?;
        if require_end && planned.is_none() {
            return err(
                "This checkpoint has no recorded turn end. Its authorship cannot be established; \
                 inspect the diff and restore individual files in Git instead.",
            );
        }
        let changes = match planned {
            None => self.restore_inner(
                last.get("commit").and_then(Value::as_str).unwrap_or(""),
                None,
            )?,
            Some((now_commit, steps)) => self.apply(&now_commit, &steps, force)?,
        };
        self.save(&entries[..entries.len() - 1]);
        Ok(Some((last, changes)))
    }

    /// What rewinding to *commit* would do to each file, without doing it: its status and line
    /// counts, and whether someone else's change in it is "kept" or in "conflict" with the turns'
    /// own edits.
    pub fn preview_restore_to(&self, commit: &str) -> Result<Vec<Map<String, Value>>> {
        let _guard = self.locked();
        let entries = self.entries();
        let at = self.checkpoint_index(commit, &entries)?;
        let Some((now_commit, steps)) = self.plan(&entries[at..])? else {
            return err(
                "These checkpoints have no recorded turn end. Use Git to restore reviewed files.",
            );
        };
        let step_paths: Vec<String> = steps.iter().map(|(p, _, _, _)| p.clone()).collect();
        let current = self.tree(&now_commit, &step_paths)?;
        let current_version = |path: &str| match current.get(path) {
            Some((mode, oid)) => PlanResult::Version(mode.clone(), oid.clone()),
            None => PlanResult::Absent,
        };
        let changes: Vec<(String, String)> = steps
            .iter()
            .map(|(path, _, result, _)| {
                (
                    status_of(&current_version(path), result).to_string(),
                    path.clone(),
                )
            })
            .collect();
        self.check_restore(&changes)?;
        let mut stats: HashMap<String, Map<String, Value>> = HashMap::new();
        let sources: BTreeSet<&str> = steps
            .iter()
            .filter(|(_, _, result, _)| !matches!(result, PlanResult::Bytes(_)))
            .map(|(_, _, _, source)| source.as_str())
            .collect();
        for source in sources {
            let paths: Vec<String> = steps
                .iter()
                .filter(|(_, _, result, s)| s == source && !matches!(result, PlanResult::Bytes(_)))
                .map(|(path, _, _, _)| path.clone())
                .collect();
            let diff = self.diff(&now_commit, Some(source), 0, "", Some(&paths))?;
            if let Some(files) = diff.get("files").and_then(Value::as_array) {
                for file in files.iter().filter_map(Value::as_object) {
                    if let Some(path) = file.get("path").and_then(Value::as_str) {
                        stats.insert(path.to_string(), file.clone());
                    }
                }
            }
        }
        let mut files = Vec::new();
        for (path, how, result, _) in &steps {
            let mut row = Map::new();
            row.insert("path".into(), json!(path));
            row.insert(
                "status".into(),
                json!(status_of(&current_version(path), result)),
            );
            row.insert("kept".into(), json!(how == "kept"));
            row.insert("conflict".into(), json!(how == "conflict"));
            row.insert("binary".into(), json!(false));
            row.insert("added".into(), json!(0));
            row.insert("deleted".into(), json!(0));
            if let PlanResult::Bytes(bytes) = result {
                let old = self.text(&current_version(path))?.unwrap_or_default();
                let (added, deleted) = counts(&old, bytes);
                row.insert("added".into(), json!(added));
                row.insert("deleted".into(), json!(deleted));
            } else if let Some(stat) = stats.get(path) {
                for key in ["binary", "added", "deleted"] {
                    if let Some(value) = stat.get(key) {
                        row.insert(key.into(), value.clone());
                    }
                }
            }
            files.push(row);
        }
        Ok(files)
    }

    /// Rewind: take back the edits of the turns from *commit* on, which and the later checkpoints
    /// are dropped. A change someone else made to the same lines stops it (SnapshotConflict)
    /// unless *force*; the files as they were are then in `overwritten` for restore_paths().
    pub fn restore_to(
        &self,
        commit: &str,
        require_end: bool,
        force: bool,
    ) -> Result<Vec<(String, String)>> {
        let _guard = self.locked();
        let entries = self.entries();
        let at = self.checkpoint_index(commit, &entries)?;
        let planned = self.plan(&entries[at..])?;
        if require_end && planned.is_none() {
            return err(
                "These checkpoints have no recorded turn end. Use Git to restore reviewed files.",
            );
        }
        let changes = match planned {
            None => self.restore_inner(commit, None)?,
            Some((now_commit, steps)) => self.apply(&now_commit, &steps, force)?,
        };
        self.save(&entries[..at]);
        Ok(changes)
    }

    fn apply(
        &self,
        now_commit: &str,
        steps: &[PlanStep],
        force: bool,
    ) -> Result<Vec<(String, String)>> {
        let conflicts: Vec<String> = steps
            .iter()
            .filter(|(_, how, _, _)| how == "conflict")
            .map(|(path, _, _, _)| path.clone())
            .collect();
        if !conflicts.is_empty() && !force {
            return Err(SnapshotError::conflict(conflicts));
        }
        let step_paths: Vec<String> = steps.iter().map(|(p, _, _, _)| p.clone()).collect();
        let current = self.tree(now_commit, &step_paths)?;
        let changes: Vec<(String, String)> = steps
            .iter()
            .map(|(path, _, result, _)| {
                let now_version = match current.get(path) {
                    Some((mode, oid)) => PlanResult::Version(mode.clone(), oid.clone()),
                    None => PlanResult::Absent,
                };
                (status_of(&now_version, result).to_string(), path.clone())
            })
            .collect();
        self.check_restore(&changes)?;
        let mut by_source: Vec<(String, Vec<String>)> = Vec::new();
        for (path, _, result, source) in steps {
            if matches!(result, PlanResult::Version(_, _)) {
                match by_source.iter_mut().find(|(s, _)| s == source) {
                    Some((_, paths)) => paths.push(path.clone()),
                    None => by_source.push((source.clone(), vec![path.clone()])),
                }
            }
        }
        let plan = self.checkout_plan(&by_source)?;
        for (path, _, result, source) in steps {
            // Per-path re-check right before touching it (TOCTOU, as in
            // restore_inner).
            self.check_restore(&[("M".to_string(), path.clone())])?;
            match result {
                PlanResult::Absent => self.remove(path),
                PlanResult::Bytes(bytes) => {
                    self.clear_dir(path);
                    // A link in the file's place is replaced, never written through.
                    safepath::write_bytes(&self.workdir, &self.workdir.join(path), bytes)
                        .map_err(|e| SnapshotError::Error(e.to_string()))?;
                }
                PlanResult::Version(_, _) => {
                    let _ = source;
                    self.clear_dir(path);
                }
            }
        }
        for (args, plain) in &plan {
            let chunk_changes: Vec<(String, String)> =
                plain.iter().map(|p| ("M".to_string(), p.clone())).collect();
            self.check_restore(&chunk_changes)?;
            self.git(&args.iter().map(|s| s.as_str()).collect::<Vec<_>>(), true)?;
        }
        // The files as they were, should the person want back what the overwrite replaced.
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .overwritten = if conflicts.is_empty() {
            None
        } else {
            Some((now_commit.to_string(), conflicts))
        };
        Ok(changes)
    }

    /// Put back only *paths*, of the files that changed since *commit*; the checkpoint stays.
    pub fn restore_paths(&self, commit: &str, paths: &[String]) -> Result<Vec<(String, String)>> {
        let wanted: HashSet<&str> = paths.iter().map(|p| p.as_str()).collect();
        let _guard = self.locked();
        let changes: Vec<(String, String)> = self
            .changes_since(commit)?
            .into_iter()
            .filter(|(_, path)| wanted.contains(path.as_str()))
            .collect();
        self.restore_inner(commit, Some(changes))
    }

    /// Put back every file that changed since *commit*. Returns those changes.
    pub fn restore(&self, commit: &str) -> Result<Vec<(String, String)>> {
        let _guard = self.locked();
        self.restore_inner(commit, None)
    }

    /// Gitlinks save commit IDs, not the repositories that a directory replacement would erase.
    fn check_restore(&self, changes: &[(String, String)]) -> Result<()> {
        let check = |directory: &Path| -> Result<()> {
            if std::fs::symlink_metadata(directory.join(".git")).is_err() {
                return Ok(());
            }
            let path = directory
                .strip_prefix(&self.workdir)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| directory.display().to_string());
            err(format!(
                "Cannot restore files: nested Git repository at {path}. The checkpoint does not \
                 contain its files or history. No files were changed; checkpoints were kept. \
                 Restore other files individually or use Git for this repository."
            ))
        };
        let mut checked: HashSet<PathBuf> = HashSet::new();
        for (_, path) in changes {
            // A symlinked ancestor below the workdir would send the restore (write, checkout
            // or removal alike) outside it. The workdir itself may be a link; only the
            // components under it are checked.
            let mut ancestor = self.workdir.clone();
            let mut components = Path::new(path).components().peekable();
            while let Some(component) = components.next() {
                if components.peek().is_none() {
                    break; // the file itself, not an ancestor
                }
                ancestor.push(component.as_os_str());
                if crate::osutil::is_link(&ancestor) {
                    let shown = ancestor
                        .strip_prefix(&self.workdir)
                        .map(|p| p.to_string_lossy().replace('\\', "/"))
                        .unwrap_or_else(|_| ancestor.display().to_string());
                    return err(format!(
                        "Cannot restore files: {shown} is a symbolic link, so restoring \
                         {path} would write outside the working directory. No files were \
                         changed; checkpoints were kept."
                    ));
                }
            }
            let target = self.workdir.join(path);
            // Old file paths can now be inside a repository, even when that repository is
            // not selected.
            let mut parent = target.parent().map(|p| p.to_path_buf());
            while let Some(dir) = parent {
                if dir == self.workdir || checked.contains(&dir) {
                    break;
                }
                check(&dir)?;
                parent = dir.parent().map(|p| p.to_path_buf());
                checked.insert(dir);
            }
            let is_dir = std::fs::symlink_metadata(&target)
                .map(|m| m.is_dir())
                .unwrap_or(false);
            if is_dir && !crate::osutil::is_link(&target) {
                // Do not follow links: removing a link does not remove the repository it
                // points to.
                walk_dirs(&target, &mut |directory| check(directory))?;
            }
        }
        Ok(())
    }

    fn remove(&self, path: &str) {
        let target = self.workdir.join(path);
        let _ = safepath::remove(&self.workdir, &target);
        let mut parent = target.parent().map(|p| p.to_path_buf());
        while let Some(dir) = parent {
            // Empty-parent cleanup never follows a link: neither the folder itself nor
            // any folder between it and the workdir may be one.
            if dir == self.workdir
                || crate::osutil::is_link(&dir)
                || !dir.is_dir()
                || safepath::check_within(&self.workdir, &dir).is_err()
            {
                break;
            }
            let empty = std::fs::read_dir(&dir)
                .map(|mut read| read.next().is_none())
                .unwrap_or(false);
            if !empty || std::fs::remove_dir(&dir).is_err() {
                break;
            }
            parent = dir.parent().map(|p| p.to_path_buf());
        }
    }

    fn clear_dir(&self, path: &str) {
        let target = self.workdir.join(path);
        let is_dir = std::fs::symlink_metadata(&target)
            .map(|m| m.is_dir())
            .unwrap_or(false);
        if is_dir {
            let _ = safepath::remove(&self.workdir, &target);
        }
    }

    fn restore_inner(
        &self,
        commit: &str,
        changes: Option<Vec<(String, String)>>,
    ) -> Result<Vec<(String, String)>> {
        let selected = changes.is_some();
        let changes = match changes {
            Some(changes) => changes,
            None => self.changes_since(commit)?,
        };
        self.check_restore(&changes)?;
        // A selective restore never owns a folder's children or an untracked
        // replacement for a missing file. Check the whole batch before writing.
        if selected {
            for (status, path) in &changes {
                match std::fs::symlink_metadata(self.workdir.join(path)) {
                    Ok(meta)
                        if meta.is_dir() && !crate::osutil::is_link(&self.workdir.join(path)) =>
                    {
                        return err(format!(
                            "Cannot restore {path}: a folder is in the way. No files were changed."
                        ));
                    }
                    Ok(_) if status == "D" => {
                        return err(format!(
                            "Cannot restore {path}: the current file is not in the snapshot."
                        ));
                    }
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                        return err(format!("Cannot inspect {path} before restore: {e}"));
                    }
                    _ => {}
                }
            }
        }
        let plan = self.checkout_plan(&[(
            commit.to_string(),
            changes
                .iter()
                .filter(|(status, _)| status != "A")
                .map(|(_, path)| path.clone())
                .collect(),
        )])?;
        let mut to_checkout: Vec<String> = Vec::new();
        for (status, path) in &changes {
            // Re-check each path right before touching it: an ancestor
            // swapped for a symlink after the bulk check would otherwise
            // send the removal/write outside the workdir (TOCTOU).
            self.check_restore(std::slice::from_ref(&(status.clone(), path.clone())))?;
            if status == "A" {
                self.remove(path);
            } else if !selected {
                self.clear_dir(path);
                to_checkout.push(path.clone());
            }
        }
        let _ = to_checkout;
        for (args, plain) in &plan {
            let chunk_changes: Vec<(String, String)> =
                plain.iter().map(|p| ("M".to_string(), p.clone())).collect();
            self.check_restore(&chunk_changes)?;
            self.git(&args.iter().map(|s| s.as_str()).collect::<Vec<_>>(), true)?;
        }
        Ok(changes)
    }
}

fn home_dir() -> PathBuf {
    for var in ["HOME", "USERPROFILE"] {
        if let Some(dir) = std::env::var_os(var) {
            if !dir.is_empty() {
                return PathBuf::from(dir);
            }
        }
    }
    PathBuf::new()
}

fn append_file(path: &Path, text: &str) {
    use std::io::Write as _;
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = file.write_all(text.as_bytes());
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

/// `os.walk(top, onerror=..., followlinks=False)` over directories only: an unreadable directory
/// is the Python `onerror` raising, wrapped as "Cannot check restore paths".
fn walk_dirs<F: FnMut(&Path) -> Result<()>>(top: &Path, visit: &mut F) -> Result<()> {
    let mut stack = vec![top.to_path_buf()];
    while let Some(dir) = stack.pop() {
        visit(&dir)?;
        let read = std::fs::read_dir(&dir).map_err(|e| {
            SnapshotError::Error(format!(
                "Cannot check restore paths: [Errno {}] {}: '{}'. No files were changed; \
                 checkpoints were kept.",
                e.raw_os_error().unwrap_or(0),
                e,
                dir.display()
            ))
        })?;
        for item in read.flatten() {
            let path = item.path();
            let is_dir = std::fs::symlink_metadata(&path)
                .map(|m| m.is_dir())
                .unwrap_or(false);
            // Junctions are not descended into, as os.walk does not follow them.
            if is_dir && !crate::osutil::is_link(&path) {
                stack.push(path);
            }
        }
    }
    Ok(())
}

fn flock_exclusive(file: &std::fs::File) -> bool {
    // Blocking exclusive (flock on Unix, LockFileEx on Windows); where neither exists
    // the thread lock still holds, and `can_lock` says so.
    crate::osutil::can_lock() && crate::osutil::lock_file(file, true, true).is_ok()
}

fn flock_unlock(file: &std::fs::File) {
    crate::osutil::unlock_file(file);
}

/// As changes_since() says it: A (the file is there now, and goes), D (it is not, and comes back), M.
fn status_of(now: &PlanResult, result: &PlanResult) -> &'static str {
    if matches!(now, PlanResult::Absent) {
        "D"
    } else if matches!(result, PlanResult::Absent) {
        "A"
    } else {
        "M"
    }
}

/// `difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False)` opcode
/// counts: (added, deleted).
fn counts(old: &[u8], new: &[u8]) -> (usize, usize) {
    let a = split_lines(old);
    let b = split_lines(new);
    let mut added = 0;
    let mut deleted = 0;
    let mut ai = 0;
    let mut bi = 0;
    for (i, j, size) in matching_blocks(&a, &b) {
        deleted += i.saturating_sub(ai);
        added += j.saturating_sub(bi);
        ai = i + size;
        bi = j + size;
    }
    (added, deleted)
}

/// Python `bytes.splitlines()` (the common boundaries; no trailing empty line).
fn split_lines(data: &[u8]) -> Vec<&[u8]> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < data.len() {
        match data[i] {
            b'\n' => {
                lines.push(&data[start..i]);
                i += 1;
                start = i;
            }
            b'\r' => {
                lines.push(&data[start..i]);
                i += if data.get(i + 1) == Some(&b'\n') {
                    2
                } else {
                    1
                };
                start = i;
            }
            0x0b | 0x0c | 0x1c | 0x1d | 0x1e | 0x85 => {
                lines.push(&data[start..i]);
                i += 1;
                start = i;
            }
            _ => i += 1,
        }
    }
    if start < data.len() {
        lines.push(&data[start..]);
    }
    lines
}

/// difflib's matching blocks (autojunk off): longest contiguous match, recursed on both sides,
/// adjacent blocks merged, with the terminating (len(a), len(b), 0).
fn matching_blocks(a: &[&[u8]], b: &[&[u8]]) -> Vec<(usize, usize, usize)> {
    fn longest(
        a: &[&[u8]],
        _b: &[&[u8]],
        alo: usize,
        ahi: usize,
        blo: usize,
        bhi: usize,
        b2j: &HashMap<&[u8], Vec<usize>>,
    ) -> (usize, usize, usize) {
        let (mut best_i, mut best_j, mut best_size) = (alo, blo, 0);
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for (i, line) in a.iter().enumerate().take(ahi).skip(alo) {
            let mut new_j2len: HashMap<usize, usize> = HashMap::new();
            if let Some(js) = b2j.get(line) {
                for &j in js {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let k = j2len.get(&j.wrapping_sub(1)).copied().unwrap_or(0) + 1;
                    new_j2len.insert(j, k);
                    if k > best_size {
                        best_i = i + 1 - k;
                        best_j = j + 1 - k;
                        best_size = k;
                    }
                }
            }
            j2len = new_j2len;
        }
        (best_i, best_j, best_size)
    }
    #[allow(clippy::too_many_arguments)]
    fn recurse(
        a: &[&[u8]],
        b: &[&[u8]],
        alo: usize,
        ahi: usize,
        blo: usize,
        bhi: usize,
        b2j: &HashMap<&[u8], Vec<usize>>,
        out: &mut Vec<(usize, usize, usize)>,
    ) {
        let (i, j, k) = longest(a, b, alo, ahi, blo, bhi, b2j);
        if k == 0 {
            return;
        }
        if alo < i && blo < j {
            recurse(a, b, alo, i, blo, j, b2j, out);
        }
        out.push((i, j, k));
        if i + k < ahi && j + k < bhi {
            recurse(a, b, i + k, ahi, j + k, bhi, b2j, out);
        }
    }
    let mut b2j: HashMap<&[u8], Vec<usize>> = HashMap::new();
    for (j, line) in b.iter().enumerate() {
        b2j.entry(line).or_default().push(j);
    }
    let mut blocks = Vec::new();
    recurse(a, b, 0, a.len(), 0, b.len(), &b2j, &mut blocks);
    // Merge adjacent blocks, as get_matching_blocks does.
    let mut merged: Vec<(usize, usize, usize)> = Vec::new();
    let (mut i1, mut j1, mut k1) = (0, 0, 0);
    for (i, j, k) in blocks {
        if i1 + k1 == i && j1 + k1 == j {
            k1 += k;
        } else {
            if k1 > 0 {
                merged.push((i1, j1, k1));
            }
            i1 = i;
            j1 = j;
            k1 = k;
        }
    }
    if k1 > 0 {
        merged.push((i1, j1, k1));
    }
    merged.push((a.len(), b.len(), 0));
    merged
}

/// A path as a gitignore pattern that matches only itself.
fn literal(path: &str) -> String {
    let mut out = String::new();
    for ch in path.chars() {
        if "*?[]\\!#".contains(ch) {
            out.push('\\');
        }
        out.push(ch);
    }
    if out.ends_with(' ') {
        out.pop();
        out.push_str("\\ ");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn temp_root(tag: &str) -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "freehand-snapshots-test-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// (root, work, snaps, env guard): FREEHAND_HOME points inside the test root, so the shared
    /// store never touches the real ~/.freehand.
    fn setup(tag: &str) -> (PathBuf, PathBuf, Snapshots, crate::session::TestEnvGuard) {
        let root = temp_root(tag);
        let guard = crate::session::test_env_guard(&root.join("home"));
        let (work, sess) = (
            root.join("work"),
            root.join("home").join("sessions").join("session"),
        );
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(&sess).unwrap();
        let snaps = Snapshots::new(&sess, &work);
        (root, work, snaps, guard)
    }

    #[cfg(unix)]
    #[test]
    fn releasing_the_lock_unlocks_even_if_the_fd_was_duplicated() {
        use std::os::unix::io::AsRawFd as _;
        let (root, _work, snaps, _guard) = setup("flock-dup");
        let guard = snaps.locked();
        assert!(snaps.flocked());
        // A duplicate fd, as a forked child would hold: closing the lock's
        // own fd alone would not release the flock while this exists.
        let dup = {
            let state = snaps.lock.0.lock().unwrap();
            let fd = state.flock_file.as_ref().unwrap().as_raw_fd();
            // SAFETY: dup of a live fd.
            unsafe { libc::dup(fd) }
        };
        assert!(dup >= 0);
        drop(guard);
        // Another open of the same file can take the lock at once.
        let other = std::fs::OpenOptions::new()
            .append(true)
            .open(snaps.git_dir.join("freehand.lock"))
            .unwrap();
        // SAFETY: flock on a live fd.
        let took = unsafe { libc::flock(other.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0 };
        // SAFETY: closing our dup.
        unsafe { libc::close(dup) };
        assert!(took, "flock still held after guard drop");
        let _ = std::fs::remove_dir_all(&root);
    }

    fn git(cwd: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .args(args)
            .current_dir(cwd)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn repository(path: &Path) {
        std::fs::create_dir_all(path).unwrap();
        git(path, &["init", "-q"]);
        std::fs::write(path.join("tracked.txt"), "original\n").unwrap();
        git(path, &["add", "tracked.txt"]);
        git(
            path,
            &[
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@localhost",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "initial",
            ],
        );
    }

    fn advance(path: &Path) {
        std::fs::write(path.join("tracked.txt"), "local commit\n").unwrap();
        git(path, &["add", "tracked.txt"]);
        git(
            path,
            &[
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@localhost",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "local-only commit",
            ],
        );
        std::fs::write(path.join("tracked.txt"), "uncommitted edit\n").unwrap();
        std::fs::write(path.join("draft.txt"), "untracked draft\n").unwrap();
    }

    fn contents(path: &Path) -> Vec<(String, Vec<u8>)> {
        fn walk(dir: &Path, root: &Path, out: &mut Vec<(String, Vec<u8>)>) {
            let Ok(read) = std::fs::read_dir(dir) else {
                return;
            };
            for item in read.flatten() {
                let p = item.path();
                if p.is_dir() {
                    walk(&p, root, out);
                } else if p.is_file() {
                    out.push((
                        p.strip_prefix(root).unwrap().to_string_lossy().into_owned(),
                        std::fs::read(&p).unwrap_or_default(),
                    ));
                }
            }
        }
        let mut out = Vec::new();
        walk(path, path, &mut out);
        out.sort();
        out
    }

    fn finish(snaps: &Snapshots, commit: &str) {
        let end = snaps.diff(commit, None, 0, "", None).unwrap()["to"]
            .as_str()
            .unwrap()
            .to_string();
        snaps.finish(commit, &end);
    }

    #[test]
    fn ignores_case_matches_the_file_system() {
        let root = temp_root("case");
        std::fs::write(root.join("Foo.txt"), "x").unwrap();
        assert_eq!(ignores_case(&root), root.join("fOO.TXT").exists());
        std::fs::remove_file(root.join("Foo.txt")).unwrap();
        let swapped = root.parent().unwrap().join(
            root.file_name()
                .unwrap()
                .to_string_lossy()
                .chars()
                .map(|c| {
                    if c.is_uppercase() {
                        c.to_lowercase().collect::<String>()
                    } else {
                        c.to_uppercase().collect()
                    }
                })
                .collect::<String>(),
        );
        assert_eq!(ignores_case(&root), swapped.exists());
        assert!(!ignores_case(&root.join("missing")));
    }

    #[test]
    fn undo_restores_modified_deleted_and_removes_added_files() {
        let (_root, work, snaps, _env) = setup("undo");
        std::fs::write(work.join("a.txt"), "a1").unwrap();
        std::fs::write(work.join("b.txt"), "b1").unwrap();
        assert!(snaps.checkpoint("edit things").is_some());
        std::fs::write(work.join("a.txt"), "a2").unwrap();
        std::fs::remove_file(work.join("b.txt")).unwrap();
        std::fs::create_dir_all(work.join("new/deep")).unwrap();
        std::fs::write(work.join("new/deep/c.txt"), "c").unwrap();
        let commit = snaps.entries().last().unwrap()["commit"]
            .as_str()
            .unwrap()
            .to_string();
        let mut changes = snaps.changes_since(&commit).unwrap();
        changes.sort();
        assert_eq!(
            changes,
            vec![
                ("A".to_string(), "new/deep/c.txt".to_string()),
                ("D".to_string(), "b.txt".to_string()),
                ("M".to_string(), "a.txt".to_string()),
            ]
        );
        let (last, done) = snaps.undo(false, false).unwrap().unwrap();
        assert_eq!(last["label"], json!("edit things"));
        assert_eq!(done.len(), 3);
        assert_eq!(std::fs::read_to_string(work.join("a.txt")).unwrap(), "a1");
        assert_eq!(std::fs::read_to_string(work.join("b.txt")).unwrap(), "b1");
        assert!(!work.join("new").exists());
        assert!(snaps.entries().is_empty());
    }

    #[test]
    fn a_diff_names_a_file_with_chinese_in_its_name_as_it_is() {
        let (_root, work, snaps, _env) = setup("chinese");
        std::fs::create_dir_all(work.join("docs")).unwrap();
        assert!(snaps.checkpoint("write docs").is_some());
        std::fs::write(work.join("docs/说明.md"), "这个文件\n").unwrap();
        let commit = snaps.entries().last().unwrap()["commit"]
            .as_str()
            .unwrap()
            .to_string();
        let diff = snaps.diff(&commit, None, 400_000, "", None).unwrap();
        let files = diff["files"].as_array().unwrap();
        assert_eq!(files[0]["path"], json!("docs/说明.md"));
        let patch = diff["patch"].as_str().unwrap();
        assert!(patch.contains("b/docs/说明.md") && !patch.contains("\\350"));
    }

    #[test]
    fn snapshots_never_touch_the_projects_own_repository() {
        let (_root, work, snaps, _env) = setup("own-repo");
        git(&work, &["init", "-q"]);
        std::fs::write(work.join(".gitignore"), "build/\n").unwrap();
        std::fs::write(work.join("a.txt"), "a1").unwrap();
        git(&work, &["add", "-A"]);
        git(
            &work,
            &[
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-qm",
                "init",
            ],
        );
        std::fs::write(work.join("staged.txt"), "s").unwrap();
        git(&work, &["add", "staged.txt"]);
        let head = git(&work, &["rev-parse", "HEAD"]);
        let status = git(&work, &["status", "--porcelain"]);
        snaps.checkpoint("turn 1");
        std::fs::create_dir_all(work.join("build")).unwrap();
        std::fs::write(work.join("build/out.bin"), "ignored output").unwrap();
        std::fs::write(work.join("a.txt"), "a2").unwrap();
        snaps.undo(false, false).unwrap();
        assert_eq!(std::fs::read_to_string(work.join("a.txt")).unwrap(), "a1");
        assert_eq!(
            std::fs::read_to_string(work.join("build/out.bin")).unwrap(),
            "ignored output"
        );
        assert_eq!(git(&work, &["rev-parse", "HEAD"]), head);
        assert_eq!(git(&work, &["status", "--porcelain"]), status);
    }

    #[test]
    fn two_undos_go_back_two_turns() {
        let (_root, work, snaps, _env) = setup("two-undos");
        std::fs::write(work.join("f.txt"), "v1").unwrap();
        snaps.checkpoint("one");
        std::fs::write(work.join("f.txt"), "v2").unwrap();
        snaps.checkpoint("two");
        std::fs::write(work.join("f.txt"), "v3").unwrap();
        snaps.undo(false, false).unwrap();
        assert_eq!(std::fs::read_to_string(work.join("f.txt")).unwrap(), "v2");
        snaps.undo(false, false).unwrap();
        assert_eq!(std::fs::read_to_string(work.join("f.txt")).unwrap(), "v1");
        assert!(snaps.undo(false, false).unwrap().is_none());
    }

    #[test]
    fn undo_is_off_in_the_home_directory() {
        let root = temp_root("home-off");
        let _env = crate::session::test_env_guard(&root.join("home"));
        let snaps = Snapshots::new(&root, &home_dir());
        assert!(snaps.disabled().is_some());
        assert!(snaps.checkpoint("x").is_none());
    }

    #[test]
    fn large_files_and_what_can_be_made_again_are_left_out_and_stay_out() {
        let (_root, work, snaps, _env) = setup("large");
        snaps.state.lock().unwrap().max_file_bytes = 1000;
        std::fs::create_dir_all(work.join("node_modules/x")).unwrap();
        std::fs::write(work.join("node_modules/x/index.js"), "module").unwrap();
        std::fs::write(work.join("data [1].bin"), vec![b'x'; 5000]).unwrap();
        std::fs::write(work.join("code.py"), "print(1)").unwrap();
        let commit = snaps.checkpoint("first").unwrap();
        let tracked = git(
            &work,
            &[
                &format!("--git-dir={}", snaps.git_dir.display()),
                "ls-tree",
                "-r",
                "--name-only",
                &commit,
            ],
        );
        assert_eq!(
            tracked.split_whitespace().collect::<Vec<_>>(),
            vec!["code.py"]
        );
        std::fs::write(work.join("data [1].bin"), "small now").unwrap();
        std::fs::write(work.join("code.py"), "print(2)").unwrap();
        assert_eq!(
            snaps.changes_since(&commit).unwrap(),
            vec![("M".to_string(), "code.py".to_string())]
        );
        snaps.undo(false, false).unwrap();
        assert_eq!(
            std::fs::read(work.join("data [1].bin")).unwrap(),
            b"small now"
        );
        assert_eq!(
            std::fs::read_to_string(work.join("code.py")).unwrap(),
            "print(1)"
        );
    }

    #[test]
    fn a_nested_repository_with_no_commit_yet_is_left_out_and_undo_stays_on() {
        let (_root, work, snaps, _env) = setup("nested-unborn");
        std::fs::create_dir_all(work.join("docs")).unwrap();
        git(&work.join("docs"), &["init", "-q"]);
        std::fs::write(work.join("docs/notes.md"), "draft").unwrap();
        std::fs::create_dir_all(work.join("lib")).unwrap();
        git(&work.join("lib"), &["init", "-q"]);
        std::fs::write(work.join("lib/a.txt"), "a").unwrap();
        git(&work.join("lib"), &["add", "a.txt"]);
        git(
            &work.join("lib"),
            &[
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-q",
                "-m",
                "one",
            ],
        );
        std::fs::write(work.join("code.py"), "print(1)").unwrap();
        let commit = snaps.checkpoint("first").unwrap();
        assert!(snaps.disabled().is_none());
        let tracked = git(
            &work,
            &[
                &format!("--git-dir={}", snaps.git_dir.display()),
                "ls-tree",
                "-r",
                "--name-only",
                &commit,
            ],
        );
        assert_eq!(
            tracked.split_whitespace().collect::<Vec<_>>(),
            vec!["code.py", "lib"]
        );
        std::fs::write(work.join("code.py"), "print(2)").unwrap();
        std::fs::write(work.join("docs/notes.md"), "edited").unwrap();
        std::fs::create_dir_all(work.join("fresh")).unwrap();
        git(&work.join("fresh"), &["init", "-q"]);
        std::fs::write(work.join("fresh/f.txt"), "f").unwrap();
        assert_eq!(
            snaps.changes_since(&commit).unwrap(),
            vec![("M".to_string(), "code.py".to_string())]
        );
        assert!(snaps.checkpoint("second").is_some() && snaps.disabled().is_none());
        snaps.undo(false, false).unwrap();
        snaps.undo(false, false).unwrap();
        assert_eq!(
            std::fs::read_to_string(work.join("code.py")).unwrap(),
            "print(1)"
        );
        assert_eq!(
            std::fs::read_to_string(work.join("docs/notes.md")).unwrap(),
            "edited"
        );
        assert_eq!(
            std::fs::read_to_string(work.join("lib/a.txt")).unwrap(),
            "a"
        );
        assert_eq!(
            std::fs::read_to_string(work.join("fresh/f.txt")).unwrap(),
            "f"
        );
    }

    fn turns(
        tag: &str,
        files: &[(&str, &str)],
    ) -> (PathBuf, PathBuf, Snapshots, crate::session::TestEnvGuard) {
        let root = temp_root(tag);
        let guard = crate::session::test_env_guard(&root.join("fh-home"));
        let work = root.join("work");
        let sess = root.join("home/sessions/s1");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(&sess).unwrap();
        for (path, text) in files {
            std::fs::write(work.join(path), text).unwrap();
        }
        let snaps = Snapshots::new(&sess, &work);
        (root, work, snaps, guard)
    }

    fn turn(snaps: &Snapshots, work: &Path, label: &str, edits: &[(&str, Option<&str>)]) -> String {
        let commit = snaps.checkpoint(label).unwrap();
        for (path, text) in edits {
            match text {
                None => {
                    let _ = std::fs::remove_file(work.join(path));
                }
                Some(text) => std::fs::write(work.join(path), text).unwrap(),
            }
        }
        finish(snaps, &commit);
        commit
    }

    const LINES: &str = "line 1\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\nline 8\n";

    #[test]
    fn rewind_takes_back_only_the_turns_lines_and_keeps_edits_made_between_them() {
        let (_root, work, snaps, _env) =
            turns("rewind-keeps", &[("a.txt", LINES), ("b.txt", "b0\n")]);
        let c1 = turn(
            &snaps,
            &work,
            "turn 1",
            &[("a.txt", Some(&LINES.replace("line 1\n", "agent 1\n")))],
        );
        let text = std::fs::read_to_string(work.join("a.txt")).unwrap();
        std::fs::write(work.join("a.txt"), text.replace("line 8\n", "mine 8\n")).unwrap();
        turn(&snaps, &work, "turn 2", &[("b.txt", Some("b1\n"))]);
        let text = std::fs::read_to_string(work.join("a.txt")).unwrap();
        std::fs::write(work.join("a.txt"), text.replace("line 5\n", "mine 5\n")).unwrap();
        let preview: HashMap<String, Map<String, Value>> = snaps
            .preview_restore_to(&c1)
            .unwrap()
            .into_iter()
            .map(|f| (f["path"].as_str().unwrap().to_string(), f))
            .collect();
        assert_eq!(preview["a.txt"]["kept"], json!(true));
        assert_eq!(preview["a.txt"]["conflict"], json!(false));
        assert_eq!(
            (
                preview["a.txt"]["added"].clone(),
                preview["a.txt"]["deleted"].clone()
            ),
            (json!(1), json!(1))
        );
        assert_eq!(preview["b.txt"]["kept"], json!(false));
        snaps.restore_to(&c1, true, false).unwrap();
        assert_eq!(
            std::fs::read_to_string(work.join("a.txt")).unwrap(),
            LINES
                .replace("line 8", "mine 8")
                .replace("line 5", "mine 5")
        );
        assert_eq!(std::fs::read_to_string(work.join("b.txt")).unwrap(), "b0\n");
        assert!(snaps.entries().is_empty() && snaps.overwritten().is_none());
    }

    #[test]
    fn rewind_keeps_edits_to_other_files_when_the_turn_touched_a_glob_name() {
        let root = temp_root("rewind-glob");
        let _env = crate::session::test_env_guard(&root.join("fh-home"));
        let work = root.join("work");
        let sess = root.join("home/sessions/s1");
        std::fs::create_dir_all(work.join("sub")).unwrap();
        std::fs::create_dir_all(&sess).unwrap();
        // A Windows filename cannot contain '*'. The bracket glob would also match b.txt
        // if Git interpreted it as a pattern instead of the one literal path to restore.
        let glob = if cfg!(windows) { "[ab].txt" } else { "*.txt" };
        std::fs::write(work.join("b.txt"), "b0\n").unwrap();
        std::fs::write(work.join(glob), "star0\n").unwrap();
        std::fs::write(work.join("sub/b.txt"), "b0\n").unwrap();
        let snaps = Snapshots::new(&sess, &work);
        let c1 = snaps.checkpoint("turn 1").unwrap();
        std::fs::write(work.join(glob), "star-agent\n").unwrap();
        finish(&snaps, &c1);
        std::fs::write(work.join("sub/b.txt"), "b-human\n").unwrap();
        std::fs::write(work.join("b.txt"), "other-human\n").unwrap();
        snaps.restore_to(&c1, true, false).unwrap();
        assert_eq!(
            std::fs::read_to_string(work.join("b.txt")).unwrap(),
            "other-human\n"
        );
        assert_eq!(std::fs::read_to_string(work.join(glob)).unwrap(), "star0\n");
        assert_eq!(
            std::fs::read_to_string(work.join("sub/b.txt")).unwrap(),
            "b-human\n"
        );
    }

    #[test]
    fn the_same_lines_changed_between_turns_stop_the_rewind_until_forced() {
        let (_root, work, snaps, _env) = turns(
            "rewind-conflict",
            &[("a.txt", "a0\n"), ("b.txt", "b0\n"), ("notes.txt", "n0\n")],
        );
        let c1 = turn(&snaps, &work, "turn 1", &[("a.txt", Some("a1-agent\n"))]);
        std::fs::write(work.join("a.txt"), "a1-human\n").unwrap();
        std::fs::write(work.join("notes.txt"), "n1-human\n").unwrap();
        turn(&snaps, &work, "turn 2", &[("b.txt", Some("b1-agent\n"))]);
        let preview: HashMap<String, Value> = snaps
            .preview_restore_to(&c1)
            .unwrap()
            .into_iter()
            .map(|f| {
                (
                    f["path"].as_str().unwrap().to_string(),
                    f["conflict"].clone(),
                )
            })
            .collect();
        assert_eq!(
            preview,
            HashMap::from([
                ("a.txt".to_string(), json!(true)),
                ("b.txt".to_string(), json!(false))
            ])
        );
        let stopped = snaps.restore_to(&c1, true, false).unwrap_err();
        assert!(stopped.is_conflict());
        assert_eq!(stopped.paths(), Some(&["a.txt".to_string()][..]));
        assert!(stopped
            .message()
            .contains("a.txt changed after the agent edited it"));
        assert_eq!(
            std::fs::read_to_string(work.join("a.txt")).unwrap(),
            "a1-human\n"
        );
        assert_eq!(
            std::fs::read_to_string(work.join("b.txt")).unwrap(),
            "b1-agent\n"
        );
        assert_eq!(snaps.entries().len(), 2);
        snaps.restore_to(&c1, true, true).unwrap();
        assert_eq!(std::fs::read_to_string(work.join("a.txt")).unwrap(), "a0\n");
        assert_eq!(std::fs::read_to_string(work.join("b.txt")).unwrap(), "b0\n");
        assert_eq!(
            std::fs::read_to_string(work.join("notes.txt")).unwrap(),
            "n1-human\n"
        );
        let (before, paths) = snaps.overwritten().unwrap();
        assert_eq!(paths, vec!["a.txt".to_string()]);
        snaps.restore_paths(&before, &paths).unwrap();
        assert_eq!(
            std::fs::read_to_string(work.join("a.txt")).unwrap(),
            "a1-human\n"
        );
        assert_eq!(std::fs::read_to_string(work.join("b.txt")).unwrap(), "b0\n");
    }

    #[test]
    fn undo_keeps_a_later_edit_elsewhere_in_the_file() {
        let (_root, work, snaps, _env) = turns("undo-keeps", &[("a.txt", LINES)]);
        turn(
            &snaps,
            &work,
            "turn 1",
            &[("a.txt", Some(&LINES.replace("line 2\n", "agent 2\n")))],
        );
        let text = std::fs::read_to_string(work.join("a.txt")).unwrap();
        std::fs::write(work.join("a.txt"), text.replace("line 7\n", "mine 7\n")).unwrap();
        snaps.undo(true, false).unwrap();
        assert_eq!(
            std::fs::read_to_string(work.join("a.txt")).unwrap(),
            LINES.replace("line 7", "mine 7")
        );
    }

    #[test]
    fn files_whose_lines_cannot_be_merged_are_conflicts() {
        let (_root, work, snaps, _env) = turns("binary-conflict", &[("keep.txt", "k\n")]);
        std::fs::write(work.join("pic.bin"), b"\0one").unwrap();
        let c1 = snaps.checkpoint("turn 1").unwrap();
        std::fs::write(work.join("pic.bin"), b"\0two").unwrap();
        std::fs::write(work.join("new.txt"), "agent\n").unwrap();
        finish(&snaps, &c1);
        std::fs::write(work.join("pic.bin"), b"\0three").unwrap();
        std::fs::write(work.join("new.txt"), "agent\nmine\n").unwrap();
        let stopped = snaps.restore_to(&c1, true, false).unwrap_err();
        assert_eq!(
            stopped.paths(),
            Some(&["new.txt".to_string(), "pic.bin".to_string()][..])
        );
        snaps.restore_to(&c1, true, true).unwrap();
        assert_eq!(std::fs::read(work.join("pic.bin")).unwrap(), b"\0one");
        assert!(!work.join("new.txt").exists());
    }

    #[test]
    fn a_file_the_person_already_put_back_is_left_alone() {
        let (_root, work, snaps, _env) = turns("already-back", &[("a.txt", "a0\n")]);
        let c1 = turn(&snaps, &work, "turn 1", &[("a.txt", Some("a1\n"))]);
        std::fs::write(work.join("a.txt"), "a0\n").unwrap();
        assert!(snaps.preview_restore_to(&c1).unwrap().is_empty());
        assert!(snaps.restore_to(&c1, true, false).unwrap().is_empty());
    }

    #[test]
    fn stale_index_lock_is_cleaned_before_checkpoint_diff_and_undo() {
        let (_root, work, snaps, _env) = setup("stale-lock");
        std::fs::write(work.join("a.txt"), "v1\n").unwrap();
        let commit = snaps.checkpoint("first").unwrap();
        std::fs::write(snaps.git_dir.join("index.lock"), "").unwrap();
        let other = snaps.git_dir.join("refs/heads/gc-other.lock");
        std::fs::create_dir_all(other.parent().unwrap()).unwrap();
        std::fs::write(&other, "").unwrap();
        std::fs::write(work.join("a.txt"), "v2\n").unwrap();
        assert!(snaps.checkpoint("second").is_some());
        assert!(snaps.disabled().is_none());
        assert!(!snaps.git_dir.join("index.lock").exists());
        assert!(other.exists());
        std::fs::write(work.join("a.txt"), "v3\n").unwrap();
        snaps.undo(false, false).unwrap();
        assert_eq!(std::fs::read_to_string(work.join("a.txt")).unwrap(), "v2\n");
        std::fs::write(work.join("a.txt"), "v9\n").unwrap();
        std::fs::write(snaps.git_dir.join("index.lock"), "").unwrap();
        let diff = snaps.diff(&commit, None, 400_000, "", None).unwrap();
        assert_eq!(diff["files"].as_array().unwrap()[0]["path"], json!("a.txt"));
        assert!(!snaps.git_dir.join("index.lock").exists());
    }

    #[test]
    fn timeout_cleans_up_lock_and_recovers_and_repeated_timeouts_disable() {
        let (_root, work, snaps, _env) = setup("timeout");
        std::fs::write(work.join("a.txt"), "v1\n").unwrap();
        assert!(snaps.checkpoint("initial").is_some());
        snaps.state.lock().unwrap().fail_next_add = true;
        std::fs::write(work.join("a.txt"), "v2\n").unwrap();
        assert!(snaps.checkpoint("timed out").is_none());
        assert!(snaps
            .disabled()
            .unwrap()
            .contains("until the next checkpoint succeeds"));
        assert!(!snaps.git_dir.join("index.lock").exists());
        std::fs::write(work.join("a.txt"), "v3\n").unwrap();
        assert!(snaps.checkpoint("recovered").is_some());
        assert!(snaps.disabled().is_none());
        snaps.state.lock().unwrap().fail_next_add = true;
        assert!(snaps.checkpoint("slow 1").is_none());
        assert!(snaps
            .disabled()
            .unwrap()
            .contains("until the next checkpoint succeeds"));
        snaps.state.lock().unwrap().fail_next_add = true;
        assert!(snaps.checkpoint("slow 2").is_none());
        assert!(snaps.disabled().unwrap().contains("for this session"));
        snaps.state.lock().unwrap().fail_next_add = true;
        assert!(snaps.checkpoint("slow 3").is_none());
        assert!(
            snaps.state.lock().unwrap().fail_next_add,
            "the third checkpoint must not reach git"
        );
    }

    #[test]
    fn undo_checks_the_whole_plan_before_touching_any_files() {
        for change in ["advanced", "added"] {
            let (_root, work, snaps, _env) = setup(&format!("plan-{change}"));
            std::fs::write(work.join("a.txt"), "before\n").unwrap();
            let inner = work.join("inner");
            if change != "added" {
                repository(&inner);
            }
            let commit = snaps
                .checkpoint("edit the project and inner repository")
                .unwrap();
            std::fs::write(work.join("a.txt"), "changed\n").unwrap();
            std::fs::write(work.join("added.txt"), "new outer file\n").unwrap();
            if change == "added" {
                repository(&inner);
            }
            advance(&inner);
            finish(&snaps, &commit);
            let before = contents(&work);
            let entries = snaps.entries();
            let head = git(&inner, &["rev-parse", "HEAD"]);
            let stopped = snaps.undo(true, false).unwrap_err();
            assert!(
                stopped.message().contains("nested Git repository at inner"),
                "{}",
                stopped.message()
            );
            assert_eq!(contents(&work), before);
            assert_eq!(git(&inner, &["rev-parse", "HEAD"]), head);
            assert_eq!(snaps.entries(), entries);
        }
    }

    #[test]
    fn every_restore_entry_point_protects_the_repository() {
        for operation in ["restore", "restore_paths", "restore_to", "preview"] {
            let (_root, work, snaps, _env) = setup(&format!("protect-{operation}"));
            std::fs::write(work.join("a.txt"), "before\n").unwrap();
            repository(&work.join("inner"));
            let commit = snaps.checkpoint("change both").unwrap();
            std::fs::write(work.join("a.txt"), "changed\n").unwrap();
            advance(&work.join("inner"));
            finish(&snaps, &commit);
            let before = contents(&work);
            let entries = snaps.entries();
            let outcome = match operation {
                "restore" => snaps.restore(&commit).map(|_| ()),
                "restore_paths" => snaps
                    .restore_paths(&commit, &["a.txt".to_string(), "inner".to_string()])
                    .map(|_| ()),
                "restore_to" => snaps.restore_to(&commit, false, false).map(|_| ()),
                _ => snaps.preview_restore_to(&commit).map(|_| ()),
            };
            let stopped = outcome.unwrap_err();
            assert!(
                stopped.message().contains("nested Git repository at inner"),
                "{operation}: {}",
                stopped.message()
            );
            assert_eq!(contents(&work), before, "{operation}");
            assert_eq!(snaps.entries(), entries, "{operation}");
        }
    }

    #[test]
    fn official_sync_selected_restore_leaves_replacement_folders_and_files_alone() {
        let (_root, work, snaps, _env) = setup("restore-selected-obstacle");
        let first = work.join("a.txt");
        let second = work.join("b.txt");
        std::fs::write(&first, "original").unwrap();
        std::fs::write(&second, "original").unwrap();
        let commit = snaps.checkpoint("before replacement").unwrap();
        std::fs::write(&first, "changed").unwrap();
        std::fs::remove_file(&second).unwrap();
        std::fs::create_dir(&second).unwrap();
        std::fs::write(second.join("child"), "must survive").unwrap();
        let result = snaps.restore_paths(&commit, &["a.txt".into(), "b.txt".into()]);
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("folder is in the way"));
        assert_eq!(std::fs::read_to_string(&first).unwrap(), "changed");
        assert_eq!(
            std::fs::read_to_string(second.join("child")).unwrap(),
            "must survive"
        );
        let changes = vec![("D".to_string(), "a.txt".to_string())];
        let result = snaps.restore_inner(&commit, Some(changes));
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("not in the snapshot"));
        assert_eq!(std::fs::read_to_string(&first).unwrap(), "changed");
        snaps.restore_paths(&commit, &["a.txt".into()]).unwrap();
        assert_eq!(std::fs::read_to_string(&first).unwrap(), "original");
    }

    #[test]
    fn ordinary_file_restore_does_not_block_an_unaffected_repository() {
        for selective in [false, true] {
            let (_root, work, snaps, _env) = setup(&format!("unaffected-{selective}"));
            std::fs::write(work.join("a.txt"), "before\n").unwrap();
            git(&work, &["init", "-q"]);
            let inner = work.join("inner");
            repository(&inner);
            let commit = snaps.checkpoint("change ordinary files").unwrap();
            std::fs::write(work.join("a.txt"), "changed\n").unwrap();
            if selective {
                advance(&inner);
            } else {
                std::fs::write(inner.join("tracked.txt"), "uncommitted edit\n").unwrap();
                std::fs::write(inner.join("draft.txt"), "untracked draft\n").unwrap();
            }
            finish(&snaps, &commit);
            let before = contents(&inner);
            let entries = snaps.entries();
            if selective {
                assert_eq!(
                    snaps
                        .restore_paths(&commit, &["a.txt".to_string()])
                        .unwrap(),
                    vec![("M".to_string(), "a.txt".to_string())]
                );
                assert_eq!(snaps.entries(), entries);
            } else {
                assert_eq!(
                    snaps.undo(true, false).unwrap().unwrap().1,
                    vec![("M".to_string(), "a.txt".to_string())]
                );
                assert!(snaps.entries().is_empty());
            }
            assert_eq!(
                std::fs::read_to_string(work.join("a.txt")).unwrap(),
                "before\n"
            );
            assert_eq!(contents(&inner), before);
        }
    }

    #[test]
    fn restoring_old_child_paths_does_not_write_into_a_new_repository() {
        let (_root, work, snaps, _env) = setup("old-child");
        std::fs::write(work.join("a.txt"), "before\n").unwrap();
        let inner = work.join("inner");
        std::fs::create_dir_all(&inner).unwrap();
        std::fs::write(inner.join("old.txt"), "old content\n").unwrap();
        let commit = snaps
            .checkpoint("replace a directory with a repository")
            .unwrap();
        std::fs::remove_file(inner.join("old.txt")).unwrap();
        repository(&inner);
        let before = contents(&work);
        let stopped = snaps
            .restore_paths(&commit, &["inner/old.txt".to_string()])
            .unwrap_err();
        assert!(stopped.message().contains("nested Git repository at inner"));
        assert_eq!(contents(&work), before);
    }

    #[test]
    fn a_session_from_before_the_shared_store_keeps_its_own() {
        let root = temp_root("old-style");
        let _env = crate::session::test_env_guard(&root.join("home"));
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::write(work.join("a.txt"), "a1").unwrap();
        let old = root.join("old");
        std::fs::create_dir_all(old.join("snapshots.git")).unwrap();
        git(
            &root,
            &[
                &format!("--git-dir={}", old.join("snapshots.git").display()),
                "init",
                "-q",
            ],
        );
        let snaps = Snapshots::new(&old, &work);
        assert_eq!(snaps.git_dir, old.join("snapshots.git"));
        assert!(snaps.checkpoint("old style").is_some());
        std::fs::write(work.join("a.txt"), "a2").unwrap();
        snaps.undo(false, false).unwrap();
        assert_eq!(std::fs::read_to_string(work.join("a.txt")).unwrap(), "a1");
    }

    #[tokio::test]
    async fn checkpoint_event_releases_all_waiters_and_stays_ready() {
        use futures_util::poll;
        let event = SnapshotEvent::default();
        let child = event.clone();
        let parent_wait = event.wait_async();
        let child_wait = child.wait_async();
        tokio::pin!(parent_wait, child_wait);
        assert!(poll!(&mut parent_wait).is_pending());
        assert!(poll!(&mut child_wait).is_pending());
        event.set();
        assert!(poll!(&mut parent_wait).is_ready());
        assert!(poll!(&mut child_wait).is_ready());
        assert!(poll!(std::pin::pin!(event.wait_async())).is_ready());
        assert!(event.wait_timeout(Duration::ZERO));
    }

    #[test]
    fn checkpoint_async_runs_then_and_sets_the_event() {
        let (_root, work, snaps, _env) = setup("async");
        std::fs::write(work.join("a.txt"), "a1").unwrap();
        let got: Arc<Mutex<Option<Option<String>>>> = Arc::new(Mutex::new(None));
        let sink = got.clone();
        let done = snaps
            .checkpoint_async(
                "async turn",
                move |commit| *sink.lock().unwrap() = Some(commit),
                None,
                None,
            )
            .unwrap();
        done.wait();
        assert!(done.is_set());
        assert!(got.lock().unwrap().as_ref().unwrap().is_some());
        assert_eq!(snaps.entries().len(), 1);
    }

    #[test]
    fn python_written_snapshots_json_is_read_back() {
        // Generated by the original snapshots.py (checkpoint "第一轮 edit" in a session dir named
        // 20261215-090608-ff1238): json.dumps(entries, indent=1), ensure_ascii escaping.
        let fixture = "[\n {\n  \"commit\": \"d345ccbdd5b9d881dafbf7c01c250eb91f371e78\",\n  \
                       \"label\": \"\\u7b2c\\u4e00\\u8f6e edit\",\n  \"time\": 1797325568.4098585,\n  \
                       \"owner\": \"20261215-090608-ff1238\"\n }\n]\n";
        let root = temp_root("py-fixture");
        let _env = crate::session::test_env_guard(&root.join("home"));
        let sess = root.join("20261215-090608-ff1238");
        let work = root.join("work");
        std::fs::create_dir_all(&sess).unwrap();
        std::fs::create_dir_all(&work).unwrap();
        std::fs::write(sess.join("snapshots.json"), fixture).unwrap();
        let snaps = Snapshots::new(&sess, &work);
        let entries = snaps.entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(
            entries[0]["commit"],
            json!("d345ccbdd5b9d881dafbf7c01c250eb91f371e78")
        );
        assert_eq!(entries[0]["label"], json!("第一轮 edit"));
        assert_eq!(entries[0]["owner"], json!("20261215-090608-ff1238"));
        // Re-saving is byte-identical to what Python wrote.
        snaps.save(&entries);
        assert_eq!(
            std::fs::read_to_string(sess.join("snapshots.json")).unwrap(),
            fixture
        );
    }

    #[cfg(unix)]
    #[test]
    fn restore_refuses_a_symlinked_ancestor() {
        let (root, work, snaps, _env) = setup("symlink-ancestor");
        std::fs::create_dir_all(work.join("link")).unwrap();
        std::fs::write(work.join("link/file.txt"), "checkpointed\n").unwrap();
        let commit = snaps.checkpoint("before the link").unwrap();
        // The directory becomes a link out of the workdir, holding a same-named file.
        std::fs::remove_dir_all(work.join("link")).unwrap();
        let outside = root.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("file.txt"), "outside\n").unwrap();
        std::os::unix::fs::symlink(&outside, work.join("link")).unwrap();
        // Every restore shape goes through check_restore: writing the file back, and
        // removing an added one under the link, are both refused.
        for status in ["M", "D", "A"] {
            let refused = snaps
                .check_restore(&[(status.to_string(), "link/file.txt".to_string())])
                .unwrap_err();
            assert!(
                refused.message().contains("link is a symbolic link"),
                "{status}: {}",
                refused.message()
            );
        }
        let refused = snaps.restore(&commit).unwrap_err();
        assert!(refused.message().contains("symbolic link"));
        assert_eq!(
            std::fs::read_to_string(outside.join("file.txt")).unwrap(),
            "outside\n",
            "the file outside the workdir was not written"
        );
        assert_eq!(snaps.entries().len(), 1, "the checkpoint is kept");
    }

    #[test]
    fn saving_the_index_replaces_it_without_leaving_a_temporary_file() {
        let (_root, _work, snaps, _env) = setup("save-atomic");
        let entry = |commit: &str| {
            let mut map = Map::new();
            map.insert("commit".into(), json!(commit));
            map.insert("label".into(), json!("turn"));
            map
        };
        snaps.save_entries(&[entry("aaa")]);
        assert_eq!(snaps.entries(), vec![entry("aaa")]);
        // A second save replaces the first whole, as the rename does.
        snaps.save_entries(&[entry("aaa"), entry("bbb")]);
        assert_eq!(snaps.entries(), vec![entry("aaa"), entry("bbb")]);
        let left: Vec<String> = std::fs::read_dir(snaps.index.parent().unwrap())
            .unwrap()
            .flatten()
            .map(|item| item.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(left, vec!["snapshots.json".to_string()]);
    }

    #[test]
    fn counts_match_difflib_opcodes() {
        assert_eq!(counts(b"a\nb\nc\n", b"a\nx\nc\nd\n"), (2, 1));
        assert_eq!(counts(b"", b"a\nb\n"), (2, 0));
        assert_eq!(counts(b"a\nb\n", b""), (0, 2));
        assert_eq!(counts(b"same\n", b"same\n"), (0, 0));
        assert_eq!(literal("data [1].bin"), "data \\[1\\].bin");
        assert_eq!(literal("trail "), "trail\\ ");
    }
}
