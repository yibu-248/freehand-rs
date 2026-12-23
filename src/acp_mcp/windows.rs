//! Windows transport for Freehand's existing per-session Slot/worker protocol.
//! A local-only, owner-only named pipe is a rendezvous point, not a credential store.
use super::*;
use ring::rand::{SecureRandom, SystemRandom};
use std::io;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::windows::named_pipe::{ClientOptions, NamedPipeServer, ServerOptions};
use tokio::time::timeout;

const PREFIX: &str = r"\\.\pipe\freehand-acp-";
const IO_LIMIT: Duration = Duration::from_secs(5);

fn listen(name: &str, first: bool) -> io::Result<NamedPipeServer> {
    let mut options = ServerOptions::new();
    options
        .first_pipe_instance(first)
        .reject_remote_clients(true)
        .create(name)
}
fn runtime() -> io::Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
}

async fn line(input: &mut (impl AsyncRead + Unpin)) -> io::Result<Map<String, Value>> {
    let mut bytes = Vec::new();
    tokio::io::BufReader::new(input.take((MAX_BYTES + 1) as u64))
        .read_until(b'\n', &mut bytes)
        .await?;
    if bytes.last() != Some(&b'\n') {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}

pub(super) fn call(
    name: &str,
    payload: &Map<String, Value>,
    seconds: f64,
) -> io::Result<Map<String, Value>> {
    // Never open an arbitrary path or a network share from a session marker.
    if !name
        .strip_prefix(PREFIX)
        .is_some_and(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
        || !seconds.is_finite()
    {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let mut msg = serde_json::to_vec(payload)?;
    if msg.len() > MAX_BYTES {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    msg.push(b'\n');
    runtime()?.block_on(async {
        timeout(Duration::from_secs_f64(seconds.clamp(0.1, 122.0)), async {
            let mut pipe = loop {
                match ClientOptions::new().security_qos_flags(0).open(name) {
                    Ok(pipe) => break pipe,
                    Err(e) if e.raw_os_error() == Some(231) => {
                        tokio::time::sleep(Duration::from_millis(10)).await
                    }
                    Err(e) => return Err(e),
                }
            };
            pipe.write_all(&msg).await?;
            let reply = line(&mut pipe).await?;
            let _ = pipe.write_all(b"\n").await;
            Ok(reply)
        })
        .await
        .map_err(|_| io::ErrorKind::TimedOut)?
    })
}

async fn handle(mut pipe: NamedPipeServer, inner: Arc<BrokerInner>, epoch: u64) {
    let Ok(Ok(msg)) = timeout(IO_LIMIT, line(&mut pipe)).await else {
        return;
    };
    let Some(slot) = msg
        .get("name")
        .and_then(Value::as_str)
        .and_then(|n| inner.slots.get(n))
        .cloned()
    else {
        return;
    };
    if !matches!(
        msg.get("method").and_then(Value::as_str),
        Some("tools" | "call")
    ) {
        return;
    }
    let result = tokio::task::spawn_blocking(move || {
        slot.request(&msg, &|| {
            !inner.closed.load(Ordering::SeqCst) && inner.epoch.load(Ordering::SeqCst) == epoch
        })
    })
    .await;
    let reply = match result {
        Ok(Ok(v)) => json!({"result":v}),
        _ => generic_error(),
    };
    let Ok(mut bytes) = serde_json::to_vec(&reply) else {
        return;
    };
    if bytes.len() > MAX_BYTES {
        return;
    }
    bytes.push(b'\n');
    let _ = timeout(IO_LIMIT, async {
        pipe.write_all(&bytes).await?;
        // Do not disconnect while a large reply is still in the pipe buffer.
        pipe.read_u8().await
    })
    .await;
}

async fn serve(mut pipe: NamedPipeServer, name: String, inner: Arc<BrokerInner>) {
    let capacity = Arc::new(tokio::sync::Semaphore::new(32));
    while !inner.closed.load(Ordering::SeqCst) {
        match timeout(Duration::from_millis(50), pipe.connect()).await {
            Err(_) => continue,
            Ok(Err(_)) => break,
            Ok(Ok(())) => {}
        }
        // Create the next instance before releasing the connected instance.
        let Ok(next) = listen(&name, false) else {
            break;
        };
        let connected = std::mem::replace(&mut pipe, next);
        if let Ok(permit) = capacity.clone().try_acquire_owned() {
            let child = inner.clone();
            let epoch = child.epoch.load(Ordering::SeqCst);
            tokio::spawn(async move {
                let _permit = permit;
                handle(connected, child, epoch).await;
            });
        }
    }
}

pub(super) fn start(
    directory: &Path,
    specs: Specs,
    worker_cmd: Vec<String>,
) -> Result<Broker, BrokerError> {
    let err = |e: io::Error| BrokerError::Other(e.to_string());
    let state = directory.join(".state");
    std::fs::create_dir_all(&state).map_err(err)?;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(state.join("acp.lock"))
        .map_err(err)?;
    crate::osutil::lock_file(&file, true, false).map_err(|_| {
        BrokerError::Value("This session is already connected to another ACP client.".into())
    })?;
    let slots = specs
        .iter()
        .map(|(name, spec)| {
            (
                name.clone(),
                Arc::new(Slot::new(name.clone(), spec.clone(), worker_cmd.clone())),
            )
        })
        .collect();
    let inner = Arc::new(BrokerInner {
        slots,
        closed: AtomicBool::new(false),
        epoch: AtomicU64::new(0),
        capacity: Mutex::new(32),
        lease: Mutex::new(Some(Lease(file))),
        root: PathBuf::new(),
    });
    let mut broker = Broker {
        inner: inner.clone(),
        directory: directory.to_path_buf(),
        path: PathBuf::new(),
        thread: Mutex::new(None),
    };
    if specs.is_empty() {
        persist_binding(directory, &specs, "")?;
        return Ok(broker);
    }
    let mut random = [0u8; 16];
    SystemRandom::new()
        .fill(&mut random)
        .map_err(|_| BrokerError::Other("No random pipe id".into()))?;
    let name = format!("{PREFIX}{:032x}", u128::from_le_bytes(random));
    let rt = runtime().map_err(err)?;
    let listener = {
        let _guard = rt.enter();
        listen(&name, true).map_err(err)?
    };
    broker.path = PathBuf::from(&name);
    let endpoint = name.clone();
    let thread = std::thread::Builder::new()
        .name("freehand-acp-mcp".into())
        .spawn(move || {
            rt.block_on(serve(listener, endpoint, inner));
        })
        .map_err(err)?;
    broker.thread = Mutex::new(Some(thread));
    if let Err(e) = persist_binding(directory, &specs, &name) {
        broker.close();
        return Err(e);
    }
    Ok(broker)
}
