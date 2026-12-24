//! PTY smoke: the real binary in a terminal, a fake Responses provider on loopback, a
//! temporary FREEHAND_HOME. No real API, never the real ~/.freehand.
#![cfg(unix)]

use std::io::{Read, Write};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use portable_pty::{native_pty_system, CommandBuilder, PtySize};
use unicode_width::UnicodeWidthChar;

fn fake_provider() -> (u16, Arc<Mutex<Vec<String>>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&requests);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let recorded = Arc::clone(&recorded);
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 8192];
                // read headers, then the body by content-length
                let mut need = None;
                loop {
                    let n = stream.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    let text = String::from_utf8_lossy(&buf);
                    if need.is_none() {
                        if let Some(at) = text.find("\r\n\r\n") {
                            let len: usize = text[..at]
                                .lines()
                                .find_map(|l| {
                                    l.to_lowercase()
                                        .strip_prefix("content-length:")
                                        .map(|v| v.trim().parse().unwrap_or(0))
                                })
                                .unwrap_or(0);
                            need = Some(at + 4 + len);
                        }
                    }
                    if need.is_some_and(|need| buf.len() >= need) {
                        break;
                    }
                }
                let text = String::from_utf8_lossy(&buf);
                if let Some(head_end) = text.find("\r\n\r\n") {
                    recorded
                        .lock()
                        .unwrap()
                        .push(text[head_end + 4..].to_string());
                }
                let body = concat!(
                    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\"}}\n\n",
                    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello from the fake provider.\\n\"}\n\n",
                    "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hello from the fake provider.\"}]}}\n\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15}}}\n\n",
                );
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}"
                );
            });
        }
    });
    (port, requests)
}

/// Minimal VT100 screen model for the test's fixed-size PTY. Differential TUI
/// redraws move the cursor and only write changed cells; concatenating ANSI-
/// stripped byte strings loses those spaces (the old false-negative failure).
struct Screen {
    cells: Vec<Vec<char>>,
    row: usize,
    col: usize,
    saved: (usize, usize),
    pending: Vec<u8>,
}

impl Screen {
    fn new(rows: usize, cols: usize) -> Self {
        Self {
            cells: vec![vec![' '; cols]; rows],
            row: 0,
            col: 0,
            saved: (0, 0),
            pending: Vec::new(),
        }
    }

    fn feed(&mut self, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
        let mut pos = 0;
        while pos < self.pending.len() {
            let b = self.pending[pos];
            if b == 0x1b {
                if pos + 1 >= self.pending.len() {
                    break;
                }
                match self.pending[pos + 1] {
                    b'[' => {
                        let mut end = pos + 2;
                        while end < self.pending.len()
                            && !(0x40..=0x7e).contains(&self.pending[end])
                        {
                            end += 1;
                        }
                        if end >= self.pending.len() {
                            break;
                        }
                        let params = std::str::from_utf8(&self.pending[pos + 2..end])
                            .unwrap_or("")
                            .to_owned();
                        self.csi(&params, self.pending[end] as char);
                        pos = end + 1;
                    }
                    b']' => {
                        // OSC: terminated by BEL or ESC \.
                        let mut cursor = pos + 2;
                        let mut found = None;
                        while cursor < self.pending.len() {
                            if self.pending[cursor] == 7 {
                                found = Some(cursor + 1);
                                break;
                            }
                            if cursor + 1 < self.pending.len()
                                && self.pending[cursor] == 0x1b
                                && self.pending[cursor + 1] == b'\\'
                            {
                                found = Some(cursor + 2);
                                break;
                            }
                            cursor += 1;
                        }
                        match found {
                            Some(end) => pos = end,
                            None => break,
                        }
                    }
                    b'7' => {
                        self.saved = (self.row, self.col);
                        pos += 2;
                    }
                    b'8' => {
                        (self.row, self.col) = self.saved;
                        pos += 2;
                    }
                    b'(' | b')' | b'*' | b'+' => {
                        if pos + 3 > self.pending.len() {
                            break;
                        }
                        pos += 3;
                    }
                    _ => pos += 2,
                }
                continue;
            }
            match b {
                b'\r' => {
                    self.col = 0;
                    pos += 1;
                }
                b'\n' => {
                    self.newline();
                    pos += 1;
                }
                b'\t' => {
                    self.col = ((self.col / 8 + 1) * 8).min(self.cells[0].len() - 1);
                    pos += 1;
                }
                8 => {
                    self.col = self.col.saturating_sub(1);
                    pos += 1;
                }
                0..=0x1f | 0x7f => pos += 1,
                _ => match std::str::from_utf8(&self.pending[pos..]) {
                    Ok(s) => {
                        let ch = s.chars().next().unwrap();
                        self.put(ch);
                        pos += ch.len_utf8();
                    }
                    Err(e) if e.error_len().is_none() => break,
                    Err(e) => pos += e.error_len().unwrap_or(1),
                },
            }
        }
        self.pending.drain(..pos);
    }

    fn newline(&mut self) {
        if self.row + 1 >= self.cells.len() {
            self.cells.remove(0);
            let cols = self.cells.last().map_or(80, Vec::len);
            self.cells.push(vec![' '; cols]);
        } else {
            self.row += 1;
        }
    }

    fn put(&mut self, ch: char) {
        let cols = self.cells[0].len();
        let width = UnicodeWidthChar::width(ch).unwrap_or(0);
        if width == 0 {
            return;
        }
        if self.col + width > cols {
            self.col = 0;
            self.newline();
        }
        self.cells[self.row][self.col] = ch;
        if width == 2 && self.col + 1 < cols {
            self.cells[self.row][self.col + 1] = '\0';
        }
        self.col = (self.col + width).min(cols - 1);
    }

    fn csi(&mut self, raw_params: &str, command: char) {
        let params = raw_params.strip_prefix('?').unwrap_or(raw_params);
        let param = |index: usize, default: usize| -> usize {
            params
                .split(';')
                .nth(index)
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|n| *n > 0)
                .unwrap_or(default)
        };
        let rows = self.cells.len();
        let cols = self.cells[0].len();
        match command {
            'H' | 'f' => {
                self.row = param(0, 1).min(rows) - 1;
                self.col = param(1, 1).min(cols) - 1;
            }
            'A' => self.row = self.row.saturating_sub(param(0, 1)),
            'B' => self.row = (self.row + param(0, 1)).min(rows - 1),
            'C' => self.col = (self.col + param(0, 1)).min(cols - 1),
            'D' => self.col = self.col.saturating_sub(param(0, 1)),
            'G' => self.col = param(0, 1).min(cols) - 1,
            'J' if params == "2" || params == "3" => {
                for row in &mut self.cells {
                    row.fill(' ');
                }
            }
            'K' => {
                for cell in &mut self.cells[self.row][self.col..] {
                    *cell = ' ';
                }
            }
            's' => self.saved = (self.row, self.col),
            'u' => (self.row, self.col) = self.saved,
            _ => {} // SGR, private modes, cursor visibility, etc.
        }
    }

    fn plain(&self) -> String {
        self.cells
            .iter()
            .map(|row| row.iter().filter(|&&c| c != '\0').collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[test]
fn screen_reconstructs_cursor_addressed_text_across_chunk_boundaries() {
    let mut screen = Screen::new(4, 40);
    screen.feed(b"\x1b[2J\x1b[1;1HHello");
    screen.feed(b"\x1b[");
    screen.feed(b"1;7Hfrom\x1b[1;12Hthere");
    assert!(
        screen.plain().contains("Hello from there"),
        "{}",
        screen.plain()
    );
}

#[test]
fn interactive_session_in_a_pty() {
    let (port, requests) = fake_provider();
    let root = std::env::temp_dir().join(format!("freehand-pty-{}", std::process::id()));
    let home = root.join("home");
    let work = root.join("work");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&work).unwrap();

    let pair = native_pty_system()
        .openpty(PtySize {
            rows: 30,
            cols: 100,
            pixel_width: 0,
            pixel_height: 0,
        })
        .unwrap();
    let mut cmd = CommandBuilder::new(env!("CARGO_BIN_EXE_freehand"));
    cmd.cwd(&work);
    cmd.env("FREEHAND_HOME", &home);
    cmd.env("TERM", "xterm-256color");
    cmd.env("FAKE_API_KEY", "fake");
    for var in [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
    ] {
        cmd.env_remove(var);
    }
    cmd.args([
        "--provider",
        "openai-responses",
        "--api-base",
        &format!("http://127.0.0.1:{port}/v1"),
        "--api-key-env",
        "FAKE_API_KEY",
        "--model",
        "fake-model",
    ]);
    let mut child = pair.slave.spawn_command(cmd).unwrap();
    pair.master
        .resize(PtySize {
            rows: 30,
            cols: 100,
            pixel_width: 0,
            pixel_height: 0,
        })
        .unwrap();
    drop(pair.slave);
    let mut reader = pair.master.try_clone_reader().unwrap();
    let screen = Arc::new(Mutex::new(Screen::new(30, 100)));
    let sink = Arc::clone(&screen);
    std::thread::spawn(move || {
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => sink.lock().unwrap().feed(&chunk[..n]),
            }
        }
    });
    let mut writer = pair.master.take_writer().unwrap();
    let wait_for = |needle: &str, secs: u64| -> String {
        let deadline = Instant::now() + Duration::from_secs(secs);
        loop {
            let plain = screen.lock().unwrap().plain();
            if plain.contains(needle) {
                return plain;
            }
            assert!(
                Instant::now() < deadline,
                "never saw {needle:?}; screen so far:\n{plain}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    };

    // the trust picker first, then the banner and the input
    let plain = wait_for("trust", 20);
    assert!(
        plain.contains("Freehand") || plain.contains("trust"),
        "{plain}"
    );
    writer.write_all(b"\r").unwrap();
    let plain = wait_for("fake-model", 20);
    assert!(plain.contains("›"), "{plain}");

    // /status through the slash menu path, typed whole
    writer.write_all(b"/status\r").unwrap();
    let plain = wait_for("fake-model", 20);
    assert!(
        plain.contains("status") || plain.contains("model"),
        "{plain}"
    );

    // a message to the fake provider, streamed back onto the thread
    writer.write_all(b"say hello\r").unwrap();
    wait_for("Hello from the fake provider.", 30);
    assert!(
        requests
            .lock()
            .unwrap()
            .iter()
            .any(|body| body.contains("say hello")),
        "fake provider did not receive the user message"
    );

    // Ctrl-D leaves; the scrollback and goodbye print on the way out
    std::thread::sleep(Duration::from_secs(2));
    writer.write_all(&[4]).unwrap();
    std::thread::sleep(Duration::from_millis(500));
    let _ = writer.write_all(&[4]);
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            assert!(status.success(), "exit {status:?}");
            break;
        }
        assert!(Instant::now() < deadline, "did not exit on Ctrl-D");
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = std::fs::remove_dir_all(&root);
}
