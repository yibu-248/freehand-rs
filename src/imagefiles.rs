//! Freeze local transcript images once and expand their session-relative references only for requests.
//! Port of upstream `src/freehand/runtime/imagefiles.py` (70464c2).

use std::collections::HashMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use serde_json::{json, Map, Value};
use sha2::{Digest as _, Sha256};

pub const PREFIX: &str = "freehand-image:";
pub const DIRECTORY: &str = "image-blobs";
pub const MAX_BYTES: usize = 20_000_000;

/// Identify the format by its signature, not whether the file finished writing.
pub fn image_mime(data: &[u8]) -> &'static str {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if data.starts_with(b"\xff\xd8\xff") {
        "image/jpeg"
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        "image/gif"
    } else if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        "image/webp"
    } else {
        ""
    }
}

const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xedb88320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc = CRC_TABLE[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffff_ffff
}

fn complete_png(data: &[u8]) -> bool {
    // Check chunk boundaries and checksums without decompressing untrusted pixel data.
    if data.len() < 16 || &data[8..16] != b"\x00\x00\x00\x0dIHDR" {
        return false;
    }
    let mut pos = 8usize;
    let mut has_pixels = false;
    while pos + 12 <= data.len() {
        let size = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &data[pos + 4..pos + 8];
        let end = pos + 8 + size;
        if end + 4 > data.len()
            || crc32(&data[pos + 4..end])
                != u32::from_be_bytes(data[end..end + 4].try_into().unwrap())
        {
            return false;
        }
        if kind == b"IDAT" && size > 0 {
            has_pixels = true;
        }
        if kind == b"IEND" {
            return has_pixels && size == 0;
        }
        pos = end + 4;
    }
    false
}

fn find_from(data: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from >= data.len() {
        return None;
    }
    data[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|i| from + i)
}

/// A screenshot can have a valid signature while still being written. Check framing, not pixel decoding.
fn looks_complete(data: &[u8]) -> bool {
    match image_mime(data) {
        "image/png" => complete_png(data),
        "image/jpeg" => match find_from(data, b"\xff\xda", 0) {
            Some(scan) => find_from(data, b"\xff\xd9", scan + 8).is_some(),
            None => false,
        },
        "image/gif" => match find_from(data, b"\x2c", 13) {
            Some(frame) => find_from(data, b"\x00;", frame + 11).is_some(),
            None => false,
        },
        "image/webp" => {
            if data.len() < 16 {
                return false;
            }
            let end = 8 + u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
            20 < end && end <= data.len() && matches!(&data[12..16], b"VP8 " | b"VP8L" | b"VP8X")
        }
        _ => false,
    }
}

/// Python `OSError.strerror`: the bare message, without Rust's " (os error N)" tail.
fn io_reason(e: &std::io::Error) -> String {
    let text = e.to_string();
    match e.raw_os_error() {
        Some(n) => text
            .strip_suffix(&format!(" (os error {n})"))
            .unwrap_or(&text)
            .to_string(),
        None => text,
    }
}

fn read_image(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    // Pipes and devices can block a model call indefinitely; only regular files are attachments.
    if !path.is_file() {
        return Err("image does not exist or is not a regular file.".to_string());
    }
    let mut file = std::fs::File::open(path).map_err(|e| io_reason(&e))?;
    let mut data = Vec::new();
    file.by_ref()
        .take(limit as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|e| io_reason(&e))?;
    if data.len() > limit {
        return Err("image is too large.".to_string());
    }
    if !looks_complete(&data) {
        return Err("not a supported PNG, JPEG, GIF or WEBP image.".to_string());
    }
    Ok(data)
}

/// `Path(raw).expanduser()` for the common `~` / `~/...` forms (`~user` is left as-is).
fn expand_user(raw: &str) -> PathBuf {
    if raw == "~" || raw.starts_with("~/") {
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            let mut path = PathBuf::from(home);
            if raw.len() > 1 {
                path.push(&raw[2..]);
            }
            return path;
        }
    }
    PathBuf::from(raw)
}

/// Python `Path.resolve()` (non-strict): symlinks of the existing prefix are resolved and the
/// rest is normalized lexically, so a not-yet-existing path still lands where it would live.
fn resolve(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("/"))
            .join(path)
    };
    let mut existing = absolute.as_path();
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    let base = loop {
        if let Ok(canon) = existing.canonicalize() {
            break canon;
        }
        match existing.parent() {
            Some(parent) => {
                if let Some(name) = existing.file_name() {
                    rest.push(name.to_os_string());
                }
                existing = parent;
            }
            None => break PathBuf::from("/"),
        }
    };
    let mut out = base;
    for name in rest.iter().rev() {
        // `..` in the unresolved tail was already a component of `absolute`; canonicalize
        // failed on it only because an earlier component is missing, so fold it lexically.
        if name == ".." {
            out.pop();
        } else if name != "." {
            out.push(name);
        }
    }
    out
}

/// Percent-decode a file URL path, strict UTF-8 like `urllib.parse.unquote(errors="strict")`.
fn unquote(raw: &str) -> Result<String, String> {
    let bytes = raw.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && (bytes[i + 1] as char).is_ascii_hexdigit()
            && (bytes[i + 2] as char).is_ascii_hexdigit()
        {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap();
            out.push(u8::from_str_radix(hex, 16).unwrap());
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|e| {
        let at = e.utf8_error().valid_up_to();
        let byte = e.as_bytes().get(at).copied().unwrap_or(0);
        format!("'utf-8' codec can't decode byte 0x{byte:02x} in position {at}: invalid start byte")
    })
}

/// The bytes of an explicit local image attachment, restricted to the working, attachment
/// and temporary directories. Errors carry no path.
pub fn local_data(
    raw: &str,
    workdir: &Path,
    home: Option<&Path>,
    limit: usize,
) -> Result<Vec<u8>, String> {
    let mut raw = raw.to_string();
    if raw.len() >= 5 && raw[..5].eq_ignore_ascii_case("file:") {
        // urllib.parse.urlsplit: scheme, then //authority when present, path up to ? or #.
        let rest = &raw[5..];
        let (netloc, path) = match rest.strip_prefix("//") {
            Some(after) => {
                let end = after.find(['/', '?', '#']).unwrap_or(after.len());
                let (authority, tail) = after.split_at(end);
                (authority, tail)
            }
            None => ("", rest),
        };
        let path = path.split(['?', '#']).next().unwrap_or("");
        if !(netloc.is_empty() || netloc.eq_ignore_ascii_case("localhost"))
            || !path.starts_with('/')
        {
            return Err("not a local file URL.".to_string());
        }
        raw = unquote(path)?;
    }
    if raw.contains('\0') {
        return Err("local image path contains a NUL byte.".to_string());
    }
    let expanded = expand_user(&raw);
    let joined = if expanded.is_absolute() {
        expanded
    } else {
        workdir.join(expanded)
    };
    let path = resolve(&joined);
    let mut roots = vec![
        workdir.to_path_buf(),
        std::env::temp_dir(),
        PathBuf::from("/tmp"),
    ];
    if let Some(home) = home {
        let images = home.join("images");
        if !images.is_symlink() {
            roots.push(images);
        }
    }
    // `root.resolve() in path.parents`: strictly under a root, never the root itself.
    if !roots.iter().any(|root| {
        let root = resolve(root);
        path != root && path.starts_with(&root)
    }) {
        return Err(
            "image is outside the working, attachment and temporary directories.".to_string(),
        );
    }
    read_image(&path, limit)
}

fn store(home: &Path, data: &[u8]) -> Result<String, String> {
    let folder = home.join(DIRECTORY);
    // mkdir(mode=0o700, exist_ok=True), then refuse a symlinked storage directory.
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        match std::fs::DirBuilder::new().mode(0o700).create(&folder) {
            Ok(()) => {}
            Err(e) if folder.is_dir() => {
                let _ = e;
            }
            Err(e) => return Err(io_reason(&e)),
        }
    }
    #[cfg(not(unix))]
    match std::fs::create_dir(&folder) {
        Ok(()) => {}
        Err(e) if folder.is_dir() => {
            let _ = e;
        }
        Err(e) => return Err(io_reason(&e)),
    }
    if folder.is_symlink() {
        return Err("invalid image storage directory.".to_string());
    }
    let digest = format!("{:x}", Sha256::digest(data));
    let target = folder.join(&digest);
    if !target.exists() {
        // Publish a complete snapshot even if a different process opens the conversation during the write.
        let tmp = folder.join(format!(
            ".tmp-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let write = std::fs::write(&tmp, data)
            .and_then(|()| crate::osutil::replace(&tmp, &target))
            .map_err(|e| io_reason(&e));
        let _ = std::fs::remove_file(&tmp);
        write?;
    }
    Ok(format!("{PREFIX}{digest}"))
}

fn get<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.as_object().and_then(|o| o.get(key))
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

/// The attachment reference a block carries, if it is an image block at all.
fn block_url(block: &Value) -> Option<Value> {
    match get(block, "type").and_then(Value::as_str) {
        Some("image") => {
            if let Some(source) = get(block, "source").filter(|s| s.is_object()) {
                if get(source, "type").and_then(Value::as_str) == Some("base64")
                    && truthy(get(source, "data"))
                {
                    return None;
                }
                if get(source, "type").and_then(Value::as_str) == Some("url")
                    && truthy(get(source, "url"))
                {
                    return get(source, "url").cloned();
                }
            }
            get(block, "path").cloned()
        }
        Some("image_url" | "input_image") => {
            let mut raw = get(block, "image_url").cloned();
            while let Some(obj) = raw.clone().filter(|r| r.is_object()) {
                raw = match get(&obj, "url").filter(|u| truthy(Some(u))) {
                    Some(u) => Some(u.clone()),
                    None => get(&obj, "image_url").cloned(),
                };
            }
            match raw.filter(|r| truthy(Some(r))) {
                Some(r) => Some(r),
                None => get(block, "path").cloned(),
            }
        }
        _ => None,
    }
}

/// Rewrite explicit image attachments in user messages (and nested tool results) through
/// *convert*; `None` when nothing changed, so callers can tell a frozen transcript apart.
fn replace(
    items: &[Value],
    provider: &str,
    convert: &mut dyn FnMut(&str) -> Result<Option<String>, String>,
) -> Option<Vec<Value>> {
    fn part(
        block: &Value,
        provider: &str,
        convert: &mut dyn FnMut(&str) -> Result<Option<String>, String>,
    ) -> Option<Value> {
        if !block.is_object() {
            return None;
        }
        if get(block, "type").and_then(Value::as_str) == Some("tool_result") {
            if let Some(Value::Array(content)) = get(block, "content") {
                return message(block, content, provider, convert);
            }
        }
        let url = block_url(block)?;
        let url = url.as_str().filter(|u| !u.is_empty())?;
        let cache = get(block, "cache_control").cloned();
        let with_cache = |mut obj: Map<String, Value>| {
            if let Some(c) = &cache {
                obj.insert("cache_control".into(), c.clone());
            }
            Value::Object(obj)
        };
        let value = match convert(url) {
            Ok(Some(value)) => value,
            Ok(None) => return None,
            Err(reason) => {
                let kind = if provider == "openai-responses" {
                    "input_text"
                } else {
                    "text"
                };
                let mut obj = Map::new();
                obj.insert("type".into(), json!(kind));
                obj.insert(
                    "text".into(),
                    json!(format!("[harness] image not sent: {reason}")),
                );
                return Some(with_cache(obj));
            }
        };
        let mut detail = get(block, "detail").cloned();
        if let Some(raw) = get(block, "image_url").filter(|r| r.is_object()) {
            if let Some(d) = get(raw, "detail") {
                detail = Some(d.clone());
            }
        }
        let detail = detail
            .as_ref()
            .and_then(Value::as_str)
            .filter(|d| matches!(*d, "auto" | "low" | "high"))
            .map(str::to_string);
        if provider == "anthropic" {
            let source = if value.starts_with(PREFIX) {
                json!({"type": "url", "url": value})
            } else {
                let (mime, data) = value[5..]
                    .split_once(";base64,")
                    .expect("outgoing expansion is a data URL");
                json!({"type": "base64", "media_type": mime, "data": data})
            };
            let mut obj = Map::new();
            obj.insert("type".into(), json!("image"));
            obj.insert("source".into(), source);
            return Some(with_cache(obj));
        }
        if provider == "openai-responses" {
            let mut obj = Map::new();
            obj.insert("type".into(), json!("input_image"));
            obj.insert("image_url".into(), json!(value));
            if let Some(d) = detail {
                obj.insert("detail".into(), json!(d));
            }
            return Some(Value::Object(obj));
        }
        let mut url_obj = Map::new();
        url_obj.insert("url".into(), json!(value));
        if let Some(d) = detail {
            url_obj.insert("detail".into(), json!(d));
        }
        let mut obj = Map::new();
        obj.insert("type".into(), json!("image_url"));
        obj.insert("image_url".into(), Value::Object(url_obj));
        Some(with_cache(obj))
    }

    fn message(
        item: &Value,
        content: &[Value],
        provider: &str,
        convert: &mut dyn FnMut(&str) -> Result<Option<String>, String>,
    ) -> Option<Value> {
        // Collect replacements only; unchanged blocks are cloned solely when a
        // sibling changed, so an untouched message costs no deep clone.
        let replaced: Vec<Option<Value>> =
            content.iter().map(|b| part(b, provider, convert)).collect();
        if replaced.iter().all(Option::is_none) {
            return None;
        }
        let new: Vec<Value> = content
            .iter()
            .zip(replaced)
            .map(|(b, v)| v.unwrap_or_else(|| b.clone()))
            .collect();
        let mut obj = item.as_object().cloned().unwrap_or_default();
        obj.insert("content".into(), Value::Array(new));
        Some(Value::Object(obj))
    }

    // Never interpret a path in free text, an assistant response, or a tool's arguments as an attachment.
    // Replacements only: the common no-image request must not deep-clone the
    // whole transcript just to discover nothing changed.
    let replaced: Vec<Option<Value>> = items
        .iter()
        .map(|m| {
            let user_list = get(m, "role").and_then(Value::as_str) == Some("user")
                && matches!(get(m, "content"), Some(Value::Array(_)));
            if !user_list {
                return None;
            }
            let Some(Value::Array(content)) = get(m, "content") else {
                return None;
            };
            message(m, content, provider, convert)
        })
        .collect();
    if replaced.iter().all(Option::is_none) {
        return None;
    }
    Some(
        items
            .iter()
            .zip(replaced)
            .map(|(m, v)| v.unwrap_or_else(|| m.clone()))
            .collect(),
    )
}

/// Freeze local attachments into `<session>/image-blobs/`, leaving `freehand-image:<digest>`
/// in the transcript. `None` when nothing needed freezing.
pub fn capture(
    items: &[Value],
    provider: &str,
    cfg: &Map<String, Value>,
    home: &Path,
) -> Option<Vec<Value>> {
    let workdir = cfg
        .get("workdir")
        .and_then(Value::as_str)
        .filter(|w| !w.is_empty())
        .unwrap_or("/app")
        .to_string();
    let limit = match cfg.get("image_max_bytes") {
        // type(cap) is int and cap > 0: a float or bool cap does not count.
        Some(Value::Number(n)) if n.is_i64() || n.is_u64() => {
            let cap = n.as_u64().unwrap_or(0);
            if cap > 0 {
                (cap.min(MAX_BYTES as u64)) as usize
            } else {
                MAX_BYTES
            }
        }
        _ => MAX_BYTES,
    };
    let mut freeze = |url: &str| -> Result<Option<String>, String> {
        let is_file = url.len() >= 5 && url[..5].eq_ignore_ascii_case("file:");
        if !is_file && has_scheme(url) {
            return Ok(None);
        }
        let data = local_data(url, Path::new(&workdir), Some(home), limit)?;
        store(home, &data).map(Some)
    };
    replace(items, provider, &mut freeze)
}

/// `^[a-zA-Z][a-zA-Z0-9+.-]*:` — any scheme but file: (http, data, freehand-image, C:) is left alone.
fn has_scheme(url: &str) -> bool {
    let mut chars = url.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    for c in chars {
        if c == ':' {
            return true;
        }
        if !(c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-')) {
            return false;
        }
    }
    false
}

/// Expand `freehand-image:` references to data URLs for one request; the transcript keeps
/// the short reference. A damaged or missing snapshot becomes a text note, not a failure.
/// Borrowed when nothing expands, so a text-only request reuses the transcript
/// slice instead of deep-cloning it into the body builders.
pub fn outgoing<'a>(
    items: &'a [Value],
    provider: &str,
    home: &Path,
) -> std::borrow::Cow<'a, [Value]> {
    let mut encoded: HashMap<String, String> = HashMap::new();
    let mut expand = |url: &str| -> Result<Option<String>, String> {
        if !url.starts_with(PREFIX) {
            return Ok(None);
        }
        if let Some(hit) = encoded.get(url) {
            return Ok(Some(hit.clone()));
        }
        let digest = &url[PREFIX.len()..];
        let folder = home.join(DIRECTORY);
        let valid_digest =
            digest.len() == 64 && digest.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f'));
        if !valid_digest || folder.is_symlink() || folder.join(digest).is_symlink() {
            return Err("invalid image snapshot.".to_string());
        }
        let data = read_image(&folder.join(digest), MAX_BYTES)?;
        if format!("{:x}", Sha256::digest(&data)) != digest {
            return Err("image snapshot has changed.".to_string());
        }
        let value = format!(
            "data:{};base64,{}",
            image_mime(&data),
            base64::engine::general_purpose::STANDARD.encode(&data)
        );
        encoded.insert(url.to_string(), value.clone());
        Ok(Some(value))
    };
    match replace(items, provider, &mut expand) {
        Some(expanded) => std::borrow::Cow::Owned(expanded),
        None => std::borrow::Cow::Borrowed(items),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn png() -> Vec<u8> {
        base64::engine::general_purpose::STANDARD
            .decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII=")
            .unwrap()
    }

    fn dirs(tag: &str) -> (PathBuf, PathBuf) {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let base = std::env::temp_dir().join(format!(
            "freehand-imagefiles-test-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let home = base.join("session");
        let work = base.join("work");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&work).unwrap();
        (home, work)
    }

    fn cfg(work: &Path) -> Map<String, Value> {
        let mut cfg = Map::new();
        cfg.insert("workdir".into(), json!(work.to_string_lossy()));
        cfg
    }

    fn picture(url: &str) -> Value {
        json!({"type": "image_url", "image_url": {"url": url, "detail": "low"}})
    }

    fn user(parts: Vec<Value>) -> Vec<Value> {
        vec![json!({"role": "user", "content": parts})]
    }

    fn urls(items: &[Value]) -> Vec<Value> {
        items[0]["content"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["image_url"].clone())
            .collect()
    }

    #[test]
    fn snapshot_is_stable_across_edits_restarts_and_same_name_reuse() {
        let (home, work) = dirs("stable");
        let path = work.join("screen shot.png");
        std::fs::write(&path, png()).unwrap();
        let uri = format!("file://{}", path.to_string_lossy().replace(' ', "%20"));
        let items = user(vec![
            json!({"type": "text", "text": "inspect"}),
            picture(&uri),
            picture("screen shot.png"),
        ]);
        let frozen = capture(&items, "openai-chat", &cfg(&work), &home).unwrap();
        let first = urls(&frozen);
        assert_eq!(first[1], first[2]);
        assert!(first[1]["url"]
            .as_str()
            .unwrap()
            .starts_with("freehand-image:"));
        assert_eq!(first[1]["detail"], json!("low"));
        assert_eq!(std::fs::read_dir(home.join(DIRECTORY)).unwrap().count(), 1);
        assert!(!serde_json::to_string(&frozen).unwrap().contains("base64"));
        let wire = outgoing(&frozen, "openai-chat", &home);
        let sent = urls(&wire);
        assert_eq!(
            sent[1],
            json!({"url": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png())), "detail": "low"})
        );
        assert_eq!(sent[1], sent[2]);

        // The same name now holds a newer screenshot: only the new attachment sees it.
        let mut newer = png();
        newer.extend_from_slice(b"second");
        std::fs::write(&path, &newer).unwrap();
        let mut items2 = frozen.clone();
        items2.push(json!({"role": "user", "content": [picture(&path.to_string_lossy())]}));
        let frozen2 = capture(&items2, "openai-chat", &cfg(&work), &home).unwrap();
        assert_eq!(urls(&frozen2), first);
        assert_ne!(frozen2[1]["content"][0]["image_url"], first[1]);

        // Restart with the original deleted: the snapshot still replays, capture is a no-op.
        std::fs::remove_file(&path).unwrap();
        assert!(capture(&frozen2, "openai-chat", &cfg(&work), &home).is_none());
        let wire2 = outgoing(&frozen2, "openai-chat", &home);
        assert_eq!(urls(&wire2), sent);
    }

    #[test]
    fn missing_or_invalid_image_does_not_remove_valid_neighbors() {
        let (home, work) = dirs("neighbors");
        std::fs::write(work.join("a.png"), png()).unwrap();
        std::fs::write(work.join("b.png"), b"not an image").unwrap();
        let items = vec![json!({"role": "user", "content": [
            {"type": "input_image", "image_url": "a.png"},
            {"type": "input_image", "image_url": "./b.png"},
            {"type": "input_image", "image_url": "file:///nonexistent/image.png"},
            {"type": "input_image", "image_url": "https://example.test/ok.png"},
        ]})];
        let frozen = capture(&items, "openai-responses", &cfg(&work), &home).unwrap();
        let wire = outgoing(&frozen, "openai-responses", &home);
        let parts = wire[0]["content"].as_array().unwrap();
        let kinds: Vec<&str> = parts.iter().map(|p| p["type"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            ["input_image", "input_text", "input_text", "input_image"]
        );
        assert!(parts[0]["image_url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));
        assert!(parts[1]["text"]
            .as_str()
            .unwrap()
            .contains("image not sent"));
        assert_eq!(parts[3]["image_url"], json!("https://example.test/ok.png"));
    }

    #[test]
    fn provider_switch_replays_the_same_snapshot() {
        let (home, work) = dirs("switch");
        let path = work.join("plot.png");
        std::fs::write(&path, png()).unwrap();
        let items = user(vec![picture(&format!("file://{}", path.display()))]);
        let mut items = capture(&items, "openai-chat", &cfg(&work), &home).unwrap();
        std::fs::remove_file(&path).unwrap();
        let digest_ref = items[0]["content"][0]["image_url"]["url"].clone();
        let encoded = base64::engine::general_purpose::STANDARD.encode(png());
        for target in ["openai-responses", "anthropic", "openai-chat", "copilot"] {
            items = crate::providers::convert(&items, "openai-chat", target).unwrap();
            // Converted transcript keeps only the reference, in the target's shape.
            let text = serde_json::to_string(&items).unwrap();
            assert!(
                text.contains(digest_ref.as_str().unwrap()),
                "{target}: {text}"
            );
            assert!(!text.contains("base64"), "{target}: {text}");
            if target == "anthropic" {
                assert_eq!(
                    items[0]["content"][0]["source"],
                    json!({"type": "url", "url": digest_ref})
                );
            }
            let wire = outgoing(&items, target, &home);
            assert!(
                serde_json::to_string(&wire).unwrap().contains(&encoded),
                "{target}"
            );
            // Convert back to chat shape for the next leg.
            items = crate::providers::convert(&items, target, "openai-chat").unwrap();
        }
    }

    #[test]
    fn only_explicit_local_user_attachments_are_read() {
        for bad in [
            "file://other-host/shot.png",
            "file:///etc/shot.png",
            "freehand-image:invalid",
        ] {
            let (home, work) = dirs("explicit");
            let items = vec![
                json!({"role": "user", "content": [
                    picture(bad),
                    {"type": "text", "text": "file:///tmp/text.png"},
                ]}),
                json!({"role": "assistant", "content": [picture("file:///tmp/text.png")]}),
            ];
            let frozen =
                capture(&items, "openai-chat", &cfg(&work), &home).unwrap_or_else(|| items.clone());
            let wire = outgoing(&frozen, "openai-chat", &home);
            let sent = wire[0]["content"].as_array().unwrap();
            assert_eq!(sent[0]["type"], json!("text"), "{bad}");
            assert!(sent[0]["text"].as_str().unwrap().contains("image not sent"));
            assert_eq!(sent[1]["text"], json!("file:///tmp/text.png"));
            assert_eq!(wire[1], items[1], "assistant parts are never read");
            assert!(!home.join(DIRECTORY).exists(), "{bad}");
        }
    }

    #[test]
    fn oversize_and_damaged_snapshots_are_not_sent() {
        let (home, work) = dirs("oversize");
        std::fs::write(work.join("small.png"), png()).unwrap();
        let mut large = png();
        large.extend_from_slice(b"oversize");
        std::fs::write(work.join("large.png"), &large).unwrap();
        let mut cfg = cfg(&work);
        cfg.insert("image_max_bytes".into(), json!(png().len()));
        let items = user(vec![picture("small.png"), picture("large.png")]);
        let frozen = capture(&items, "openai-chat", &cfg, &home).unwrap();
        let wire = outgoing(&frozen, "openai-chat", &home);
        let sent: Vec<&Value> = wire[0]["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["type"] == "image_url")
            .collect();
        assert_eq!(sent.len(), 1);
        assert!(wire[0]["content"][1]["text"]
            .as_str()
            .unwrap()
            .contains("image is too large"));

        // A snapshot whose bytes changed under its digest is skipped, not sent.
        let blob = std::fs::read_dir(home.join(DIRECTORY))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let mut changed = png();
        changed.extend_from_slice(b"changed");
        std::fs::write(&blob, &changed).unwrap();
        let wire = outgoing(&frozen, "openai-chat", &home);
        assert!(wire[0]["content"]
            .as_array()
            .unwrap()
            .iter()
            .all(|p| p["type"] != "image_url"));
        assert!(wire[0]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("image snapshot has changed"));
    }

    #[test]
    fn legacy_history_resolves_localhost_uri_before_first_request() {
        let (home, work) = dirs("localhost");
        let path = work.join("plot #1.png");
        std::fs::write(&path, png()).unwrap();
        let uri = format!(
            "FILE://localhost{}",
            path.to_string_lossy()
                .replace(' ', "%20")
                .replace('#', "%23")
        );
        let items = user(vec![picture(&uri)]);
        let frozen = capture(&items, "openai-chat", &cfg(&work), &home).unwrap();
        assert!(serde_json::to_string(&frozen)
            .unwrap()
            .contains("freehand-image:"));
        let wire = outgoing(&frozen, "openai-chat", &home);
        assert!(urls(&wire)[0]["url"]
            .as_str()
            .unwrap()
            .ends_with(&base64::engine::general_purpose::STANDARD.encode(png())));
    }

    #[test]
    fn anthropic_path_and_nested_tool_result_are_frozen() {
        let (home, work) = dirs("anthropic");
        std::fs::write(work.join("a.png"), png()).unwrap();
        let items = vec![json!({"role": "user", "content": [
            {"type": "image", "path": "a.png", "cache_control": {"type": "ephemeral"}},
            {"type": "tool_result", "tool_use_id": "t", "content": [
                {"type": "image", "path": "a.png"}]},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
        ]})];
        let frozen = capture(&items, "anthropic", &cfg(&work), &home).unwrap();
        let content = frozen[0]["content"].as_array().unwrap();
        assert_eq!(content[0]["source"]["type"], json!("url"));
        assert!(content[0]["source"]["url"]
            .as_str()
            .unwrap()
            .starts_with(PREFIX));
        assert_eq!(content[0]["cache_control"], json!({"type": "ephemeral"}));
        assert_eq!(content[1]["content"][0]["source"]["type"], json!("url"));
        assert_eq!(content[2], items[0]["content"][2], "inline data untouched");
        let wire = outgoing(&frozen, "anthropic", &home);
        assert_eq!(
            wire[0]["content"][0]["source"]["media_type"],
            json!("image/png")
        );
        assert_eq!(
            wire[0]["content"][1]["content"][0]["source"]["type"],
            json!("base64")
        );
    }

    fn jpeg() -> Vec<u8> {
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00\xfb\xd2\xff\xd9"
            .to_vec()
    }

    fn gif() -> Vec<u8> {
        b"GIF89a\x01\x00\x01\x00\x00\x00\x00\x2c\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00;"
            .to_vec()
    }

    fn webp() -> Vec<u8> {
        base64::engine::general_purpose::STANDARD
            .decode("UklGRjwAAABXRUJQVlA4IDAAAADQAQCdASoEAAQAAUAmJaACdLoB+AADsAD+8ut//NgVzXPv9//S4P0uD9Lg/9KQAAA=")
            .unwrap()
    }

    #[test]
    fn damaged_local_image_is_not_frozen_or_sent_beside_a_valid_image() {
        let full = png();
        let mut crc = full.clone();
        let at = crc.len() - 13;
        crc[at] ^= 1;
        let damaged: Vec<Vec<u8>> = vec![
            full[..8].to_vec(),
            full[..full.len() - 1].to_vec(),
            crc,
            jpeg()[..jpeg().len() - 2].to_vec(),
            gif()[..gif().len() - 1].to_vec(),
            webp()[..webp().len() - 1].to_vec(),
        ];
        for (i, bytes) in damaged.iter().enumerate() {
            assert!(!looks_complete(bytes), "case {i}");
            let (home, work) = dirs("damaged");
            std::fs::write(work.join("good.png"), png()).unwrap();
            std::fs::write(work.join("partial"), bytes).unwrap();
            let items = user(vec![picture("partial"), picture("good.png")]);
            let frozen = capture(&items, "openai-chat", &cfg(&work), &home).unwrap();
            for _ in 0..2 {
                let wire = outgoing(&frozen, "openai-chat", &home);
                let sent: Vec<&Value> = wire[0]["content"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|p| p["type"] == "image_url")
                    .collect();
                assert_eq!(sent.len(), 1, "case {i}");
                assert!(wire[0]["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains("image not sent"));
            }
            let blobs: Vec<Vec<u8>> = std::fs::read_dir(home.join(DIRECTORY))
                .unwrap()
                .map(|e| std::fs::read(e.unwrap().path()).unwrap())
                .collect();
            assert_eq!(blobs, vec![png()], "case {i}");
        }
        // The complete forms all pass framing.
        for bytes in [png(), jpeg(), gif(), webp()] {
            assert!(looks_complete(&bytes));
        }
    }

    #[test]
    fn old_snapshot_of_an_incomplete_png_is_skipped_on_resume() {
        let (home, work) = dirs("old-snapshot");
        // A previous version froze the incomplete image, so its digest still matches the file.
        let damaged = png()[..8].to_vec();
        let digest = format!("{:x}", Sha256::digest(&damaged));
        std::fs::create_dir_all(home.join(DIRECTORY)).unwrap();
        std::fs::write(home.join(DIRECTORY).join(&digest), &damaged).unwrap();
        let items = user(vec![picture(&format!("{PREFIX}{digest}"))]);
        assert!(capture(&items, "openai-chat", &cfg(&work), &home).is_none());
        for _ in 0..2 {
            let wire = outgoing(&items, "openai-chat", &home);
            assert!(wire[0]["content"]
                .as_array()
                .unwrap()
                .iter()
                .all(|p| p["type"] != "image_url"));
            assert!(wire[0]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("image not sent"));
        }
    }

    #[test]
    fn outgoing_borrows_a_text_only_transcript_byte_for_byte() {
        let (home, _work) = dirs("borrowed");
        // Escapes, unicode, a nested tool result and cache_control: the wire
        // bytes must be exactly the transcript's, with no clone in between.
        let items = vec![
            json!({"role": "user", "content": [
                {"type": "text", "text": "quote \" backslash \\ newline\n tab\t 中文 🎉",
                 "cache_control": {"type": "ephemeral"}},
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "text", "text": "nested \"result\" \\ / "}]},
            ]}),
            json!({"role": "assistant", "content": "plain string content"}),
            json!({"role": "tool", "content": "x".repeat(4096)}),
        ];
        for provider in ["openai-chat", "openai-responses", "anthropic", "copilot"] {
            let wire = outgoing(&items, provider, &home);
            assert!(
                matches!(wire, std::borrow::Cow::Borrowed(_)),
                "{provider} cloned a text-only transcript"
            );
            assert_eq!(
                serde_json::to_string(&wire).unwrap(),
                serde_json::to_string(&items).unwrap(),
                "{provider} wire bytes differ"
            );
        }
        // A damaged snapshot reference still expands (owned) to the note,
        // leaving sibling items identical.
        let damaged = user(vec![
            json!({"type": "text", "text": "keep \"me\""}),
            picture(&format!("{PREFIX}{}", "0".repeat(64))),
        ]);
        let wire = outgoing(&damaged, "openai-chat", &home);
        assert!(matches!(wire, std::borrow::Cow::Owned(_)));
        assert_eq!(wire[0]["content"][0], damaged[0]["content"][0]);
        assert!(wire[0]["content"][1]["text"]
            .as_str()
            .unwrap()
            .contains("image not sent"));
    }
}
