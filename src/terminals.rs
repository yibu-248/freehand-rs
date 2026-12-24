//! User-operated PTYs. They do not send commands or output to the agent.
//! Parity port of `terminals.py` (+ `terminal_child.py`, whose job — acquiring the PTY as
//! controlling terminal in a fresh process — portable-pty does when it spawns the shell).

use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn uuid_hex() -> String {
    let mut bytes = [0u8; 16];
    #[cfg(unix)]
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        use std::io::Read as _;
        let _ = file.read_exact(&mut bytes);
    }
    if bytes == [0u8; 16] {
        // Windows has no /dev/urandom: time, pid and a counter are unique enough for an id.
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
            ^ (u64::from(std::process::id()) << 32)
            ^ COUNTER.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
        let mut state = seed;
        for byte in &mut bytes {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    crate::osutil::hex_lower(&bytes)
}

struct Buffer {
    output: String,
    offset: usize,
}

#[cfg(any(unix, windows))]
struct Pty {
    master: Mutex<Box<dyn portable_pty::MasterPty + Send>>,
    child: Mutex<Box<dyn portable_pty::Child + Send + Sync>>,
    exit: Mutex<Option<i32>>,
    #[cfg(unix)]
    fd: i32,
    #[cfg(windows)]
    writer: Mutex<Box<dyn std::io::Write + Send>>,
}

/// The shell of a terminal the person opens on Windows: $SHELL when it names a program
/// (Git Bash sets it for what is started from it), else PowerShell as the system's own
/// terminal starts it, else cmd.
#[cfg(any(windows, test))]
fn windows_shell() -> Vec<String> {
    let named = std::env::var("SHELL").ok().filter(|s| !s.is_empty());
    let named_is_file = named.as_deref().is_some_and(|s| Path::new(s).is_file());
    windows_shell_choice(
        named.as_deref(),
        named_is_file,
        crate::osutil::which("pwsh").map(|p| p.to_string_lossy().into_owned()),
        crate::osutil::which("powershell").map(|p| p.to_string_lossy().into_owned()),
        std::env::var("COMSPEC").ok().filter(|s| !s.is_empty()),
    )
}

#[cfg(any(windows, test))]
fn windows_shell_choice(
    named: Option<&str>,
    named_is_file: bool,
    pwsh: Option<String>,
    powershell: Option<String>,
    comspec: Option<String>,
) -> Vec<String> {
    if let (Some(named), true) = (named, named_is_file) {
        let base = named.rsplit(['/', '\\']).next().unwrap_or(named);
        let stem = base
            .rsplit_once('.')
            .map(|(stem, _)| stem)
            .unwrap_or(base)
            .to_lowercase();
        return if ["bash", "zsh", "sh"].contains(&stem.as_str()) {
            vec![named.to_string(), "--login".into(), "-i".into()]
        } else {
            vec![named.to_string()]
        };
    }
    if let Some(found) = pwsh.or(powershell) {
        return vec![found, "-NoLogo".into()];
    }
    vec![comspec.unwrap_or_else(|| "cmd.exe".to_string())]
}

pub struct Terminal {
    pub id: String,
    pub owner: String,
    pub cwd: String,
    pub name: Mutex<String>,
    started: f64,
    buffer: std::sync::Arc<Mutex<Buffer>>,
    /// Serializes whole writes: a large paste can write partially and then wait
    /// for the PTY to drain, and a concurrent write must not interleave into it.
    write_lock: Mutex<()>,
    #[cfg(any(unix, windows))]
    pty: Pty,
}

impl Terminal {
    pub fn new(cwd: &Path, owner: &str) -> Result<Self, String> {
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (cwd, owner);
            Err("Integrated terminals require macOS, Linux or Windows.".to_string())
        }
        #[cfg(any(unix, windows))]
        {
            use portable_pty::{CommandBuilder, NativePtySystem, PtySize, PtySystem as _};
            let pair = NativePtySystem::default()
                .openpty(PtySize {
                    rows: 30,
                    cols: 100,
                    pixel_width: 0,
                    pixel_height: 0,
                })
                .map_err(|e| e.to_string())?;
            #[cfg(unix)]
            let argv: Vec<String> = vec![
                std::env::var("SHELL")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "/bin/bash".to_string()),
                "-i".to_string(),
            ];
            #[cfg(windows)]
            let argv: Vec<String> = windows_shell();
            let mut cmd = CommandBuilder::new(&argv[0]);
            cmd.args(&argv[1..]);
            cmd.cwd(cwd);
            cmd.env("TERM", "xterm-256color");
            cmd.env("COLORTERM", "truecolor");
            #[cfg(windows)]
            // Git Bash's login profile otherwise changes directory to the user's home.
            cmd.env("CHERE_INVOKING", "1");
            let child = pair.slave.spawn_command(cmd).map_err(|e| e.to_string())?;
            drop(pair.slave);
            #[cfg(unix)]
            let fd = pair.master.as_raw_fd().unwrap_or(-1);
            // The master is non-blocking, as in the original: writes are deadline-bound
            // and the reader selects before reading.
            #[cfg(unix)]
            if fd >= 0 {
                unsafe {
                    let flags = libc::fcntl(fd, libc::F_GETFL);
                    libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
                }
            }
            #[cfg(windows)]
            let writer = pair.master.take_writer().map_err(|e| e.to_string())?;
            #[cfg(windows)]
            let reader = pair.master.try_clone_reader().map_err(|e| e.to_string())?;
            let buffer = std::sync::Arc::new(Mutex::new(Buffer {
                output: String::new(),
                offset: 0,
            }));
            {
                let buffer = std::sync::Arc::clone(&buffer);
                #[cfg(unix)]
                std::thread::Builder::new()
                    .name("freehand-terminal".into())
                    .spawn(move || read_loop(fd, buffer))
                    .ok();
                #[cfg(windows)]
                std::thread::Builder::new()
                    .name("freehand-terminal".into())
                    .spawn(move || read_loop_windows(reader, buffer))
                    .ok();
            }
            Ok(Terminal {
                id: uuid_hex(),
                owner: owner.to_string(),
                cwd: cwd.to_string_lossy().into_owned(),
                name: Mutex::new(String::new()),
                started: now_s(),
                buffer,
                write_lock: Mutex::new(()),
                pty: Pty {
                    master: Mutex::new(pair.master),
                    child: Mutex::new(child),
                    exit: Mutex::new(None),
                    #[cfg(unix)]
                    fd,
                    #[cfg(windows)]
                    writer: Mutex::new(writer),
                },
            })
        }
    }

    /// `process.poll()`: the exit code (negative for a signal), or None while running.
    pub fn poll(&self) -> Option<i32> {
        #[cfg(not(any(unix, windows)))]
        {
            None
        }
        #[cfg(any(unix, windows))]
        {
            if let Some(code) = *self.pty.exit.lock().unwrap_or_else(|e| e.into_inner()) {
                return Some(code);
            }
            let mut child = self.pty.child.lock().unwrap_or_else(|e| e.into_inner());
            match child.try_wait() {
                Ok(Some(status)) => {
                    let code = exit_code(&status);
                    *self.pty.exit.lock().unwrap_or_else(|e| e.into_inner()) = Some(code);
                    Some(code)
                }
                _ => None,
            }
        }
    }

    fn pid(&self) -> Option<u32> {
        #[cfg(not(any(unix, windows)))]
        {
            None
        }
        #[cfg(any(unix, windows))]
        {
            self.pty
                .child
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .process_id()
        }
    }

    pub fn read(&self, after: i64) -> Map<String, Value> {
        let buffer = self.buffer.lock().unwrap_or_else(|e| e.into_inner());
        let after = after.max(0) as usize;
        let start = after.saturating_sub(buffer.offset);
        let output: String = buffer.output.chars().skip(start).collect();
        let mut out = Map::new();
        out.insert("id".into(), json!(self.id));
        out.insert("cwd".into(), json!(self.cwd));
        out.insert("owner".into(), json!(self.owner));
        out.insert("started".into(), json!(self.started));
        out.insert(
            "name".into(),
            json!(self.name.lock().unwrap_or_else(|e| e.into_inner()).clone()),
        );
        out.insert("output".into(), json!(output));
        out.insert("reset".into(), json!(after < buffer.offset));
        out.insert(
            "cursor".into(),
            json!(buffer.offset + buffer.output.chars().count()),
        );
        drop(buffer);
        out.insert(
            "exit".into(),
            self.poll().map(|code| json!(code)).unwrap_or(Value::Null),
        );
        out
    }

    pub fn write(&self, text: &str) -> Result<(), String> {
        // Held for the whole write, including any wait for the PTY to drain, so
        // concurrent writes land one after another instead of interleaving. The
        // 2s deadline below starts only once the lock is held, so a queued write
        // still gets its full budget. Nothing else takes this lock, and poll()
        // under it only takes the child/exit locks, so there is no lock cycle.
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.poll().is_some() {
            return Err("This terminal has exited. Start a new terminal.".to_string());
        }
        let data = text.as_bytes();
        if data.len() > 65536 {
            return Err("Terminal input is limited to 64 KB.".to_string());
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = data;
            Err("This terminal has closed.".to_string())
        }
        #[cfg(windows)]
        {
            use std::io::Write as _;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let mut writer = self.pty.writer.lock().unwrap_or_else(|e| e.into_inner());
            let mut rest = data;
            while !rest.is_empty() {
                if std::time::Instant::now() >= deadline {
                    return Err(
                        "Terminal input is blocked; only part of the paste may have been accepted."
                            .to_string(),
                    );
                }
                match writer.write(rest) {
                    Ok(0) => std::thread::sleep(std::time::Duration::from_millis(10)),
                    Ok(written) => rest = &rest[written..],
                    Err(_) => return Err("This terminal has closed.".to_string()),
                }
            }
            let _ = writer.flush();
            Ok(())
        }
        #[cfg(unix)]
        {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let mut rest = data;
            while !rest.is_empty() {
                if std::time::Instant::now() >= deadline {
                    return Err(
                        "Terminal input is blocked; only part of the paste may have been accepted."
                            .to_string(),
                    );
                }
                let written = unsafe {
                    libc::write(
                        self.pty.fd,
                        rest.as_ptr() as *const libc::c_void,
                        rest.len(),
                    )
                };
                if written > 0 {
                    rest = &rest[written as usize..];
                } else if written < 0
                    && std::io::Error::last_os_error().kind() == std::io::ErrorKind::WouldBlock
                {
                    // select([], [fd], [], 0.1)
                    unsafe {
                        let mut set: libc::fd_set = std::mem::zeroed();
                        libc::FD_SET(self.pty.fd, &mut set);
                        let mut timeout = libc::timeval {
                            tv_sec: 0,
                            tv_usec: 100_000,
                        };
                        libc::select(
                            self.pty.fd + 1,
                            std::ptr::null_mut(),
                            &mut set,
                            std::ptr::null_mut(),
                            &mut timeout,
                        );
                    }
                } else {
                    return Err("This terminal has closed.".to_string());
                }
            }
            Ok(())
        }
    }

    pub fn resize(&self, rows: i64, cols: i64) {
        #[cfg(any(unix, windows))]
        {
            if self.poll().is_none() {
                let _ = self
                    .pty
                    .master
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .resize(portable_pty::PtySize {
                        rows: rows.clamp(2, 200) as u16,
                        cols: cols.clamp(10, 500) as u16,
                        pixel_width: 0,
                        pixel_height: 0,
                    });
                #[cfg(unix)]
                if let Some(pid) = self.pid() {
                    unsafe {
                        libc::killpg(pid as libc::pid_t, libc::SIGWINCH);
                    }
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (rows, cols);
        }
    }

    pub fn close(&self) {
        #[cfg(windows)]
        {
            if self.poll().is_some() {
                return;
            }
            // Closing the pseudo console ends the shell; kill is the backstop.
            let _ = self
                .pty
                .child
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .kill();
            self.wait_for(std::time::Duration::from_secs(2));
        }
        #[cfg(unix)]
        {
            if self.poll().is_some() {
                return;
            }
            let Some(pid) = self.pid() else { return };
            unsafe {
                libc::killpg(pid as libc::pid_t, libc::SIGHUP);
            }
            if !self.wait_for(std::time::Duration::from_secs(2)) {
                unsafe {
                    libc::killpg(pid as libc::pid_t, libc::SIGKILL);
                }
                self.wait_for(std::time::Duration::from_secs(2));
            }
        }
    }

    #[cfg(any(unix, windows))]
    fn wait_for(&self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if self.poll().is_some() {
                return true;
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}

#[cfg(any(unix, windows))]
fn exit_code(status: &portable_pty::ExitStatus) -> i32 {
    // Python's poll() is -signal for a signalled process; portable-pty keeps the name.
    match status.signal() {
        None => status.exit_code() as i32,
        #[cfg(unix)]
        Some(name) => -signal_number(name),
        #[cfg(not(unix))]
        Some(_) => 1,
    }
}

#[cfg(unix)]
fn signal_number(name: &str) -> i32 {
    // strsignal() names on Linux/macOS for the signals a shell can die of here.
    let table: [(&str, i32); 12] = [
        ("Hangup", libc::SIGHUP),
        ("Interrupt", libc::SIGINT),
        ("Quit", libc::SIGQUIT),
        ("Aborted", libc::SIGABRT),
        ("Killed", libc::SIGKILL),
        ("Terminated", libc::SIGTERM),
        ("Segmentation fault", libc::SIGSEGV),
        ("Broken pipe", libc::SIGPIPE),
        ("Alarm clock", libc::SIGALRM),
        ("User defined signal 1", libc::SIGUSR1),
        ("User defined signal 2", libc::SIGUSR2),
        ("Window changed", libc::SIGWINCH),
    ];
    table
        .iter()
        .find(|(label, _)| *label == name)
        .map(|(_, number)| *number)
        .unwrap_or(1)
}

/// Append one chunk to the buffer, decoding UTF-8 incrementally (a split sequence
/// waits in `carry`; a genuinely invalid byte becomes U+FFFD).
fn append_chunk(buffer: &Mutex<Buffer>, carry: &mut Vec<u8>, chunk: &[u8]) {
    carry.extend_from_slice(chunk);
    let valid = match std::str::from_utf8(carry) {
        Ok(_) => carry.len(),
        Err(e) => e.valid_up_to(),
    };
    let text = match std::str::from_utf8(carry) {
        Ok(text) => text.to_string(),
        Err(e) if e.error_len().is_none() => String::from_utf8_lossy(&carry[..valid]).into_owned(),
        Err(_) => String::from_utf8_lossy(carry).into_owned(),
    };
    let consumed = if std::str::from_utf8(carry)
        .err()
        .is_some_and(|e| e.error_len().is_none())
    {
        valid
    } else {
        carry.len()
    };
    carry.drain(..consumed);
    let mut buffer = buffer.lock().unwrap_or_else(|e| e.into_inner());
    buffer.output.push_str(&text);
    let count = buffer.output.chars().count();
    let cut = count.saturating_sub(1_000_000);
    if cut > 0 {
        buffer.output = buffer.output.chars().skip(cut).collect();
        buffer.offset += cut;
    }
}

#[cfg(windows)]
fn read_loop_windows(
    mut reader: Box<dyn std::io::Read + Send>,
    buffer: std::sync::Arc<Mutex<Buffer>>,
) {
    use std::io::Read as _;
    let mut carry: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 16384];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(read) => append_chunk(&buffer, &mut carry, &chunk[..read]),
        }
    }
}

#[cfg(unix)]
fn read_loop(fd: i32, buffer: std::sync::Arc<Mutex<Buffer>>) {
    // codecs.getincrementaldecoder("utf-8")("replace"): keep a split sequence whole.
    let mut carry: Vec<u8> = Vec::new();
    loop {
        unsafe {
            let mut set: libc::fd_set = std::mem::zeroed();
            libc::FD_SET(fd, &mut set);
            if libc::select(
                fd + 1,
                &mut set,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ) < 0
            {
                break;
            }
        }
        let mut chunk = [0u8; 16384];
        let read = unsafe { libc::read(fd, chunk.as_mut_ptr() as *mut libc::c_void, chunk.len()) };
        if read < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::WouldBlock {
                continue;
            }
            break;
        }
        if read == 0 {
            break;
        }
        append_chunk(&buffer, &mut carry, &chunk[..read as usize]);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn terminal_runs_a_shell_and_closes() {
        let term = Terminal::new(&std::env::temp_dir(), "owner-1").unwrap();
        term.write("echo freehand-pty-marker\r").unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let read = term.read(0);
            if read["output"]
                .as_str()
                .unwrap_or_default()
                .contains("freehand-pty-marker")
            {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "no shell output");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert_eq!(term.read(0)["owner"], json!("owner-1"));
        term.resize(40, 120);
        term.close();
        assert!(term.poll().is_some());
        assert!(term.write("x").is_err());
    }

    #[test]
    fn concurrent_writes_do_not_interleave() {
        // Raw mode + cat: whatever is written to the PTY comes back verbatim,
        // with no echo or line discipline in between. The marker is computed by
        // the shell so it cannot match the echo of the command line itself;
        // seeing it means stty has already run.
        let term = std::sync::Arc::new(Terminal::new(&std::env::temp_dir(), "owner-2").unwrap());
        term.write("stty raw -echo; echo freehand-raw-$((40+2))-ready; cat\r")
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let cursor = loop {
            let read = term.read(0);
            if read["output"]
                .as_str()
                .unwrap_or_default()
                .contains("freehand-raw-42-ready")
            {
                break read["cursor"].as_i64().unwrap();
            }
            assert!(
                std::time::Instant::now() < deadline,
                "shell did not reach cat"
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        };
        // Let cat become the reader; input written before that would still
        // queue in the tty, so this is belt and braces, not load-bearing.
        std::thread::sleep(std::time::Duration::from_millis(200));
        let cursor = term.read(0)["cursor"].as_i64().unwrap().max(cursor);

        // Each chunk is near the 64 KB write limit and far past the PTY buffer,
        // so an unserialized write would partial-write, wait for drain, and let
        // the other writer interleave into it.
        let chunk = 60_000usize;
        let mut writers = Vec::new();
        for fill in ['A', 'B'] {
            let term = std::sync::Arc::clone(&term);
            writers.push(std::thread::spawn(move || {
                term.write(&fill.to_string().repeat(chunk))
            }));
        }
        for writer in writers {
            writer.join().unwrap().unwrap();
        }

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let output = loop {
            let output: String = term.read(cursor)["output"]
                .as_str()
                .unwrap_or_default()
                .chars()
                .filter(|ch| *ch == 'A' || *ch == 'B')
                .collect();
            if output.len() >= chunk * 2 {
                break output;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "cat output incomplete: {} of {}",
                output.len(),
                chunk * 2
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        };
        let a_then_b = format!("{}{}", "A".repeat(chunk), "B".repeat(chunk));
        let b_then_a = format!("{}{}", "B".repeat(chunk), "A".repeat(chunk));
        assert!(
            output == a_then_b || output == b_then_a,
            "writes interleaved"
        );
        term.close();
    }
}

#[cfg(test)]
mod windows_shell_tests {
    use super::*;

    #[test]
    fn windows_shell_choice_order() {
        assert_eq!(
            windows_shell_choice(
                Some(r"C:\Program Files\Git\bin\bash.exe"),
                true,
                Some("pwsh.exe".into()),
                None,
                None
            ),
            [r"C:\Program Files\Git\bin\bash.exe", "--login", "-i"]
        );
        assert_eq!(
            windows_shell_choice(Some("nu.exe"), true, None, None, None),
            ["nu.exe"]
        );
        assert_eq!(
            windows_shell_choice(Some("bash.exe"), false, Some("pwsh.exe".into()), None, None),
            ["pwsh.exe", "-NoLogo"]
        );
        assert_eq!(
            windows_shell_choice(None, false, None, Some("powershell.exe".into()), None),
            ["powershell.exe", "-NoLogo"]
        );
        assert_eq!(
            windows_shell_choice(None, false, None, None, Some(r"C:\Windows\cmd.exe".into())),
            [r"C:\Windows\cmd.exe"]
        );
        assert_eq!(
            windows_shell_choice(None, false, None, None, None),
            ["cmd.exe"]
        );
    }
}
