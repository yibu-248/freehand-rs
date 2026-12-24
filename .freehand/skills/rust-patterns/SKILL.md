---
name: rust-patterns
description: Idiomatic Rust for this codebase — ownership and borrowing, error boundaries, concurrency without holding locks across await, clone elimination and streaming serialization, and clippy -D warnings discipline. Use when writing or reviewing Rust code.
---

# Rust Patterns (freehand)

Adapted in spirit from ECC's rust-patterns (MIT); rewritten for freehand's
tool surface (one bash tool, spawn_subagent, MCP via `freehand mcp call`)
and this repository's conventions.

## Ownership and borrowing

- Prefer borrowing over cloning. A `.clone()` on a large value (transcript,
  request body, session info) in a hot path is a bug until measured otherwise.
- Reach for `Cow<'_, str>` / `Cow<'_, [T]>` when a value is usually borrowed
  and only sometimes owned; reach for `&[T]` / `&str` parameters over
  `&Vec<T>` / `&String`.
- Consume instead of clone when you own the container: `map.remove("items")`
  beats `map["items"].clone()` when the map is discarded right after.
- Newtypes for ids and units that must not mix (session id vs project id,
  chars vs bytes vs tokens). The compiler catching a unit mix-up is free.

## Error handling

- Library-style modules return typed errors (`thiserror`); the binary edge
  (cli, server handlers) may collapse to strings/`anyhow`-style context.
- No `unwrap()`/`expect()` on paths reachable from user input, disk state,
  or the network. In tests, `unwrap()` is fine and preferred for clarity.
- A write that can fail must say so: returning `bool`/logging beats silently
  ignoring a failed save. Silent failure in persistence code is a defect.
- Propagate with `?` and add context at the boundary where a human reads it,
  not at every layer.

## Enums and matching

- Model states as enums, not boolean soup or string tags, when the set is
  closed. Match exhaustively; a catch-all `_` arm on business logic hides
  the next variant someone adds.
- `Option` combinators (`map`, `and_then`, `unwrap_or_else`) over nested
  `if let` pyramids — but stop when the chain needs a comment to read.

## Concurrency

- Never hold a `MutexGuard` (std or tokio) across `.await`. Scope the lock,
  clone or compute what you need, drop the guard, then await. Clippy's
  `await_holding_lock` is a hard error here, not a suggestion.
- `Arc<Mutex<T>>` for shared mutable state with short critical sections;
  channels when ownership should move. Prefer the one that makes the
  invariant local.
- Every spawned thread/task needs an owner and a stop path. A background
  loop without cancellation outlives its session and leaks.
- Locks on files: release explicitly (`LOCK_UN`), do not rely on closing
  the fd — a forked child holding a dup of the fd keeps the lock alive.

## Performance habits that matter here

- Stream serialization instead of building a `String`/`Value` tree just to
  hash, count, or write it. If you only need length or a hash, write into a
  counting/hashing sink.
- Count characters in place; do not `collect::<Vec<char>>()` a large string
  to slice it. Use byte scans for ASCII and `char_indices` for boundaries.
- Stat-cache before re-reading config/session files in poll loops:
  key on (path, len, mtime), never cache errors.
- Measure before optimizing, and keep the measurement in the commit
  message. A change under ~10% that adds complexity gets reverted.

## Clippy and format discipline

- `cargo fmt` clean and `cargo clippy --all-targets -- -D warnings` clean
  before every commit. Fix the code, not the lint, unless the lint is
  wrong for a documented reason — then a scoped `#[allow]` with a comment.
- Run cargo with `-j 2` on this machine; parallel full builds starve the
  running freehand instance.

## Repository conventions

- Behavior parity with upstream is the default; model-visible wording
  (prompt.md, tool specs, status lines) does not change without an
  explicit decision.
- Deliberate deviations (subagents, judge/memory, no splash) are kept
  across upstream syncs; check REWRITE.md before "fixing" one back.
