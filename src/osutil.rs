//! Where Windows and POSIX differ for Freehand: advisory file locks, replacing/reading a
//! file another process may have open, link (junction) detection, command-line splitting
//! and resolution, stopping a process tree, and Git argument batching.
//!
//! Port of upstream `runtime/osutil.py` + `gitpaths.py` (e0e19cf), minus the forced
//! Git Bash parts: this port keeps its configurable shell with a `cmd` default on
//! Windows (see agent.rs), so there is no `find_bash`/`bash_argv` here. On POSIX every
//! function does what the code it replaced did.

use std::path::{Path, PathBuf};
use std::time::Duration;

/// Lowercase hexadecimal in one allocation (no per-byte `format!` strings).
pub(crate) fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

pub const WINDOWS: bool = cfg!(windows);
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;

// ---- advisory locks ---------------------------------------------------------------------------------------- //

/// Whether advisory file locks exist on this platform (flock on Unix, LockFileEx on Windows).
pub fn can_lock() -> bool {
    cfg!(any(unix, windows))
}

/// Lock an open file as flock does: for the whole file, between processes and between
/// separately opened handles, released by [`unlock_file`] or when the file is closed.
/// A non-blocking lock that someone else holds fails with `WouldBlock`. Does nothing
/// where no lock is available.
pub fn lock_file(file: &std::fs::File, exclusive: bool, blocking: bool) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd as _;
        let operation = (if exclusive {
            libc::LOCK_EX
        } else {
            libc::LOCK_SH
        }) | if blocking { 0 } else { libc::LOCK_NB };
        loop {
            // SAFETY: flock on a live fd.
            if unsafe { libc::flock(file.as_raw_fd(), operation) } == 0 {
                return Ok(());
            }
            let err = std::io::Error::last_os_error();
            if blocking && err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
    #[cfg(windows)]
    {
        windows_lock(file, exclusive, blocking)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, exclusive, blocking);
        Ok(())
    }
}

pub fn unlock_file(file: &std::fs::File) {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd as _;
        // SAFETY: flock on a live fd.
        unsafe {
            libc::flock(file.as_raw_fd(), libc::LOCK_UN);
        }
    }
    #[cfg(windows)]
    {
        windows_unlock(file);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
    }
}

#[cfg(windows)]
#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    event: *mut std::ffi::c_void,
}

#[cfg(windows)]
fn overlapped() -> Overlapped {
    // One byte far past the end of any lock file: Windows range locks are mandatory,
    // and this keeps the lock away from whatever is read or written in the file itself.
    Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 0,
        offset_high: 0x7fff_ffff,
        event: std::ptr::null_mut(),
    }
}

#[cfg(windows)]
mod kernel32 {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn LockFileEx(
            handle: *mut c_void,
            flags: u32,
            reserved: u32,
            bytes_low: u32,
            bytes_high: u32,
            overlapped: *mut super::Overlapped,
        ) -> i32;
        pub fn UnlockFileEx(
            handle: *mut c_void,
            reserved: u32,
            bytes_low: u32,
            bytes_high: u32,
            overlapped: *mut super::Overlapped,
        ) -> i32;
        pub fn GetLastError() -> u32;
    }
}

#[cfg(windows)]
fn windows_lock(file: &std::fs::File, exclusive: bool, blocking: bool) -> std::io::Result<()> {
    use std::os::windows::io::AsRawHandle as _;
    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x1;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x2;
    const ERROR_LOCK_VIOLATION: u32 = 33;
    const ERROR_IO_PENDING: u32 = 997;
    let flags = LOCKFILE_FAIL_IMMEDIATELY
        | if exclusive {
            LOCKFILE_EXCLUSIVE_LOCK
        } else {
            0
        };
    loop {
        let mut overlapped = overlapped();
        // SAFETY: the handle is live while `file` is borrowed; the overlapped struct
        // outlives the call (the lock is taken synchronously or not at all, since
        // FAIL_IMMEDIATELY is always set and we poll instead of waiting in the kernel).
        let ok =
            unsafe { kernel32::LockFileEx(file.as_raw_handle(), flags, 0, 1, 0, &mut overlapped) };
        if ok != 0 {
            return Ok(());
        }
        // SAFETY: plain Win32 call.
        let error = unsafe { kernel32::GetLastError() };
        if error != ERROR_LOCK_VIOLATION && error != ERROR_IO_PENDING {
            return Err(std::io::Error::from_raw_os_error(error as i32));
        }
        if !blocking {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                format!("the file is locked by another process (Windows error {error})"),
            ));
        }
        // Polled rather than waited for in the kernel, so Ctrl-C still gets through.
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(windows)]
fn windows_unlock(file: &std::fs::File) {
    use std::os::windows::io::AsRawHandle as _;
    let mut overlapped = overlapped();
    // SAFETY: the handle is live while `file` is borrowed.
    unsafe {
        kernel32::UnlockFileEx(file.as_raw_handle(), 0, 1, 0, &mut overlapped);
    }
}

/// The lock file of a session. POSIX: inside the session, where it has always been.
/// Windows cannot move a folder while a file in it is open, and a session is moved to
/// the trash under its lock, so there the lock lives under `locks/` in Freehand's
/// home, named after the session and where it is.
pub fn session_lock_path(session_dir: &Path, home: &Path) -> PathBuf {
    if WINDOWS {
        windows_session_lock_path(session_dir, home)
    } else {
        session_dir.join(".state").join("session.lock")
    }
}

/// The Windows form of [`session_lock_path`], computed the same way on every platform
/// (so it can be tested off Windows): `home/locks/{name}-{sha256(normcase(abspath))[:12]}.lock`.
pub fn windows_session_lock_path(session_dir: &Path, home: &Path) -> PathBuf {
    use sha2::{Digest as _, Sha256};
    let where_ = normcase_abspath(session_dir);
    let digest = Sha256::digest(where_.as_bytes());
    let hex = hex_lower(&digest);
    let name = session_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    home.join("locks")
        .join(format!("{name}-{}.lock", &hex[..12]))
}

/// `os.path.normcase(os.path.abspath(path))` with Windows rules: absolute, `.`/`..`
/// folded lexically, separators as `\`, lowercased.
fn normcase_abspath(path: &Path) -> String {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut parts: Vec<String> = Vec::new();
    for component in absolute.components() {
        use std::path::Component;
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                // Never pop the root/prefix.
                if parts.len() > 1 {
                    parts.pop();
                }
            }
            Component::RootDir => parts.push(String::new()),
            Component::Prefix(prefix) => {
                parts.push(prefix.as_os_str().to_string_lossy().into_owned())
            }
            Component::Normal(part) => parts.push(part.to_string_lossy().into_owned()),
        }
    }
    parts.join("\\").replace('/', "\\").to_lowercase()
}

// ---- files ------------------------------------------------------------------------------------------------- //

/// Whether *path* is a link: a symlink, or on Windows any reparse point (a directory
/// junction is one, and `is_symlink` misses it).
#[allow(clippy::needless_bool)]
pub fn is_link(path: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    false
}

/// `os.replace`. On Windows the destination cannot be replaced in the instant another
/// process (or a virus scanner) has it open, so that is retried for a short while
/// (40 × 25 ms) instead of failing a save.
pub fn replace(src: &Path, dst: &Path) -> std::io::Result<()> {
    for attempt in 0..40 {
        match std::fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) => {
                if !WINDOWS || err.kind() != std::io::ErrorKind::PermissionDenied || attempt == 39 {
                    return Err(err);
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    }
    unreachable!()
}

/// Read a state file. Windows can briefly deny reads while a state file is replaced;
/// that is retried (40 attempts, 5 ms then 20 ms) rather than treated as missing or
/// corrupt.
pub fn read_bytes(path: &Path) -> std::io::Result<Vec<u8>> {
    for attempt in 0..40 {
        match std::fs::read(path) {
            Ok(bytes) => return Ok(bytes),
            Err(err) => {
                if !WINDOWS || err.kind() != std::io::ErrorKind::PermissionDenied || attempt == 39 {
                    return Err(err);
                }
                std::thread::sleep(Duration::from_millis(if attempt < 20 { 5 } else { 20 }));
            }
        }
    }
    unreachable!()
}

pub fn read_text(path: &Path) -> std::io::Result<String> {
    let bytes = read_bytes(path)?;
    String::from_utf8(bytes)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err.utf8_error()))
}

// ---- command lines ----------------------------------------------------------------------------------------- //

/// A command line a person wrote ($EDITOR, an MCP server) as arguments. POSIX rules
/// eat the backslashes of a Windows path, so there the words are split on spaces
/// outside double quotes and the quotes dropped; a backslash is literal.
pub fn split_command(raw: &str) -> Result<Vec<String>, String> {
    if WINDOWS {
        split_command_windows(raw)
    } else {
        split_command_posix(raw)
    }
}

/// The Windows form of [`split_command`], on every platform (for tests): POSIX
/// grouping (including `NAME="two words"` and empty arguments), but only double
/// quotes group and a backslash is literal.
pub fn split_command_windows(raw: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    let mut current: Option<String> = None;
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        match c {
            c if c.is_whitespace() => {
                if let Some(done) = current.take() {
                    out.push(done);
                }
            }
            '"' => {
                let token = current.get_or_insert_with(String::new);
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some(next) => token.push(next),
                        None => return Err("No closing quotation".to_string()),
                    }
                }
            }
            other => current.get_or_insert_with(String::new).push(other),
        }
    }
    if let Some(done) = current.take() {
        out.push(done);
    }
    Ok(out)
}

/// POSIX `shlex.split`: quotes and backslash escapes; an unterminated quote is the
/// ValueError the original reports.
pub fn split_command_posix(raw: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    let mut current: Option<String> = None;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            c if c.is_whitespace() => {
                if let Some(done) = current.take() {
                    out.push(done);
                }
            }
            '\\' => {
                let token = current.get_or_insert_with(String::new);
                match chars.next() {
                    Some(next) => token.push(next),
                    None => return Err("No escaped character".to_string()),
                }
            }
            '\'' => {
                let token = current.get_or_insert_with(String::new);
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(next) => token.push(next),
                        None => return Err("No closing quotation".to_string()),
                    }
                }
            }
            '"' => {
                let token = current.get_or_insert_with(String::new);
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => match chars.next() {
                            Some(next @ ('"' | '\\' | '$' | '`')) => token.push(next),
                            Some(next) => {
                                token.push('\\');
                                token.push(next);
                            }
                            None => return Err("No closing quotation".to_string()),
                        },
                        Some(next) => token.push(next),
                        None => return Err("No closing quotation".to_string()),
                    }
                }
            }
            other => current.get_or_insert_with(String::new).push(other),
        }
    }
    if let Some(done) = current.take() {
        out.push(done);
    }
    Ok(out)
}

/// `shutil.which`: the program found on PATH. On Windows a bare name is tried with
/// each PATHEXT extension (`.cmd` included even when PATHEXT omits it: what npm
/// installs — npx, codex — are .cmd files).
pub fn which(program: &str) -> Option<PathBuf> {
    let path = Path::new(program);
    if path.parent().is_some_and(|p| !p.as_os_str().is_empty()) {
        return is_executable(path).then(|| path.to_path_buf());
    }
    let names = program_names(program);
    let search = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&search) {
        for name in &names {
            let candidate = dir.join(name);
            if is_executable(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

fn program_names(program: &str) -> Vec<String> {
    if !WINDOWS || Path::new(program).extension().is_some() {
        return vec![program.to_string()];
    }
    let mut extensions: Vec<String> = std::env::var("PATHEXT")
        .unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".to_string())
        .split(';')
        .map(|ext| ext.trim().to_string())
        .filter(|ext| !ext.is_empty())
        .collect();
    for ext in [".EXE", ".CMD", ".BAT", ".COM"] {
        if !extensions.iter().any(|e| e.eq_ignore_ascii_case(ext)) {
            extensions.push(ext.to_string());
        }
    }
    // The bare name first only when it already carries an extension (handled above);
    // otherwise PATHEXT order decides, as in shutil.which.
    extensions
        .iter()
        .map(|ext| format!("{program}{ext}"))
        .collect()
}

fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::metadata(path)
            .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

/// argv with its program resolved the way a shell would. Windows starts only .exe
/// files by bare name, and what npm installs (npx, codex) are .cmd files, so there
/// the program is looked up on PATH with its extensions.
pub fn resolve_command(argv: &[String]) -> Vec<String> {
    if WINDOWS {
        if let Some(program) = argv.first() {
            if Path::new(program)
                .parent()
                .is_none_or(|p| p.as_os_str().is_empty())
            {
                if let Some(found) = which(program) {
                    let mut out = vec![found.to_string_lossy().into_owned()];
                    out.extend_from_slice(&argv[1..]);
                    return out;
                }
            }
        }
    }
    argv.to_vec()
}

/// The editor to fall back to when neither $VISUAL nor $EDITOR is set.
pub fn default_editor() -> &'static str {
    if WINDOWS {
        "notepad"
    } else if which("nano").is_some() {
        "nano"
    } else {
        "vi"
    }
}

// ---- processes --------------------------------------------------------------------------------------------- //

/// Run *command* without a console window of its own on Windows (CREATE_NO_WINDOW);
/// a no-op elsewhere.
pub fn no_window(command: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = command;
    }
}

/// Start a process that outlives this one and its terminal (the background server, an
/// MCP daemon). POSIX callers set up their own session before calling; on Windows it
/// gets a hidden console of its own (so closing the terminal or Ctrl-C there does not
/// reach it and the programs it runs open no window), outside the job of whatever
/// started Freehand where that job allows it.
pub fn spawn_detached(command: &mut std::process::Command) -> std::io::Result<std::process::Child> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        let flags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP;
        command.creation_flags(flags | CREATE_BREAKAWAY_FROM_JOB);
        match command.spawn() {
            Ok(child) => Ok(child),
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                // The job does not let its processes leave.
                command.creation_flags(flags);
                command.spawn()
            }
            Err(err) => Err(err),
        }
    }
    #[cfg(not(windows))]
    {
        command.spawn()
    }
}

/// End a process and everything it started. `polite` is the POSIX SIGTERM (SIGKILL
/// when false); Windows has no polite request for a process without a window, so
/// there the tree is always terminated (`taskkill /T /F`). Nothing is raised when
/// the process is already gone.
pub fn kill_tree_pid(pid: u32, polite: bool) {
    if pid <= 1 {
        return;
    }
    #[cfg(unix)]
    {
        let signal = if polite { libc::SIGTERM } else { libc::SIGKILL };
        // SAFETY: killpg on a pid the caller spawned as a group leader.
        unsafe {
            libc::killpg(pid as libc::pid_t, signal);
        }
    }
    #[cfg(windows)]
    {
        let _ = polite;
        let mut command = std::process::Command::new("taskkill");
        command
            .args(["/T", "/F", "/PID", &pid.to_string()])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        no_window(&mut command);
        if let Ok(mut child) = command.spawn() {
            let deadline = std::time::Instant::now() + Duration::from_secs(15);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) | Err(_) => break,
                    Ok(None) => {
                        if std::time::Instant::now() >= deadline {
                            let _ = child.kill();
                            let _ = child.wait();
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                }
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (pid, polite);
    }
}

pub fn kill_tree(child: &mut std::process::Child, polite: bool) {
    if child.try_wait().ok().flatten().is_some() {
        return;
    }
    kill_tree_pid(child.id(), polite);
    if child.try_wait().ok().flatten().is_none() && WINDOWS {
        let _ = child.kill();
    }
}

// ---- Git argument batches (gitpaths.py) -------------------------------------------------------------------- //

/// Git path arguments must fit CreateProcessW (32767 UTF-16 units) even after quoting
/// and adding literal pathspecs. Groups of at most 200 paths, each group fitting
/// beside *prefix*; a single path that cannot fit is an error naming the remedy.
pub fn git_batches(prefix: &[String], paths: &[String]) -> Result<Vec<Vec<String>>, String> {
    git_batches_with_limit(prefix, paths, if WINDOWS { Some(32767) } else { None })
}

pub fn git_batches_with_limit(
    prefix: &[String],
    paths: &[String],
    limit: Option<usize>,
) -> Result<Vec<Vec<String>>, String> {
    let Some(limit) = limit else {
        return Ok(paths.chunks(200).map(|group| group.to_vec()).collect());
    };
    let available = limit.saturating_sub(cmdline_units(prefix));
    let mut groups: Vec<Vec<String>> = Vec::new();
    let mut room = 0usize;
    for path in paths {
        let size = cmdline_units(std::slice::from_ref(path));
        if size > available {
            return Err(
                "A path is too long for Git on Windows. Shorten the working or session folder path."
                    .to_string(),
            );
        }
        if groups.is_empty() || size > room || groups.last().is_some_and(|g| g.len() >= 200) {
            groups.push(Vec::new());
            room = available;
        }
        groups
            .last_mut()
            .expect("a group was just pushed")
            .push(path.clone());
        room -= size;
    }
    Ok(groups)
}

/// UTF-16 units of `subprocess.list2cmdline(argv)`, plus one: the trailing NUL for
/// the full command, or the separator before one more argument.
fn cmdline_units(argv: &[String]) -> usize {
    let mut units = 1usize;
    for (index, arg) in argv.iter().enumerate() {
        if index > 0 {
            units += 1; // the joining space
        }
        units += list2cmdline_arg(arg).encode_utf16().count();
    }
    units
}

/// One argument as `subprocess.list2cmdline` quotes it.
fn list2cmdline_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
        return arg.to_string();
    }
    let mut out = String::from("\"");
    let mut backslashes = 0usize;
    for c in arg.chars() {
        match c {
            '\\' => backslashes += 1,
            '"' => {
                out.extend(std::iter::repeat_n('\\', backslashes * 2 + 1));
                out.push('"');
                backslashes = 0;
            }
            _ => {
                out.extend(std::iter::repeat_n('\\', backslashes));
                backslashes = 0;
                out.push(c);
            }
        }
    }
    out.extend(std::iter::repeat_n('\\', backslashes * 2));
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "freehand-osutil-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn hex_lower_encodes_bytes_without_losing_leading_zeroes() {
        let bytes: Vec<u8> = (0..=255).collect();
        let expected: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex_lower(&bytes), expected);
        assert!(hex_lower(&[]).is_empty());
    }

    #[test]
    fn lock_is_exclusive_between_handles_and_released_by_unlock() {
        let dir = tempdir("lock");
        let path = dir.join("x.lock");
        let first = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let second = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        lock_file(&first, true, false).unwrap();
        // A shared try fails while the exclusive lock is held (on Windows the range
        // lock conflicts the same way; this test runs where the suite runs).
        assert_eq!(
            lock_file(&second, false, false).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        unlock_file(&first);
        lock_file(&second, false, false).unwrap();
        unlock_file(&second);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn windows_session_lock_path_shape() {
        let home = Path::new("/home/u/.freehand");
        let path = windows_session_lock_path(Path::new("/home/u/.freehand/sessions/abc"), home);
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(path.parent().unwrap(), home.join("locks"));
        assert!(
            name.starts_with("abc-") && name.ends_with(".lock"),
            "{name}"
        );
        assert_eq!(name.len(), "abc-".len() + 12 + ".lock".len());
        // Case and separator spelling do not change the name (normcase).
        let other = windows_session_lock_path(Path::new("/HOME/U/.FREEHAND/SESSIONS/ABC"), home);
        assert_eq!(
            other.file_name().unwrap().to_string_lossy().to_lowercase(),
            name.to_lowercase()
        );
    }

    #[test]
    fn replace_and_read_round_trip() {
        let dir = tempdir("replace");
        let dst = dir.join("state.json");
        std::fs::write(&dst, "old").unwrap();
        let src = dir.join(".tmp");
        std::fs::write(&src, "new").unwrap();
        replace(&src, &dst).unwrap();
        assert_eq!(read_text(&dst).unwrap(), "new");
        assert_eq!(read_bytes(&dst).unwrap(), b"new");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_command_windows_keeps_backslashes() {
        assert_eq!(
            split_command_windows(
                r#"C:\Program Files\editor.exe --flag "two words" NAME="a b" "" 'x'"#
            )
            .unwrap(),
            [
                r"C:\Program",
                r"Files\editor.exe",
                "--flag",
                "two words",
                "NAME=a b",
                "",
                "'x'"
            ]
        );
        assert_eq!(
            split_command_windows(r#""C:\Program Files\editor.exe" C:\a\b.txt"#).unwrap(),
            [r"C:\Program Files\editor.exe", r"C:\a\b.txt"]
        );
        assert!(split_command_windows("\"open").is_err());
    }

    #[test]
    fn split_command_posix_unchanged() {
        assert_eq!(
            split_command_posix(r#"code --wait 'my editor' "a\"b" c\ d"#).unwrap(),
            ["code", "--wait", "my editor", "a\"b", "c d"]
        );
        assert!(split_command_posix("'open").is_err());
    }

    #[test]
    fn git_batches_caps_count_and_length() {
        let paths: Vec<String> = (0..450).map(|i| format!("f{i}.txt")).collect();
        let groups = git_batches(&["git".into()], &paths).unwrap();
        assert_eq!(
            groups.iter().map(|g| g.len()).collect::<Vec<_>>(),
            [200, 200, 50]
        );
        // With a Windows-sized limit, long paths split earlier than 200.
        let long: Vec<String> = (0..10)
            .map(|i| format!("{}/{i}", "x".repeat(100)))
            .collect();
        let groups = git_batches_with_limit(&["git".into()], &long, Some(350)).unwrap();
        assert!(groups.len() > 1);
        for group in &groups {
            assert!(
                cmdline_units(&["git".to_string()])
                    + group
                        .iter()
                        .map(|p| cmdline_units(std::slice::from_ref(p)))
                        .sum::<usize>()
                    <= 350 + 1
            );
        }
        let too_long = vec!["x".repeat(400)];
        assert!(git_batches_with_limit(&["git".into()], &too_long, Some(350)).is_err());
    }

    #[test]
    fn is_link_sees_symlinks_not_files() {
        let dir = tempdir("link");
        let file = dir.join("f.txt");
        std::fs::write(&file, "x").unwrap();
        assert!(!is_link(&file));
        assert!(!is_link(&dir.join("missing")));
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&file, dir.join("link")).unwrap();
            assert!(is_link(&dir.join("link")));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
