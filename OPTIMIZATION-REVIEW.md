# Repository Review and Optimization Report

- Date: 2026-12-24
- Checkout: `/home/hatch/workspace/freehand-rs-review`
- Upstream: `https://github.com/hubbyhh6523/freehand-rs`
- Base commit: `8cc7b66` (`feat(judge): CCR entry storage for large tool results (billion-context borrow P1, clean-room)`)
- Platform tested: Linux x86_64, Rust 1.100.0 (Cargo 1.100.0)
- Scope of changes: internal CPU/allocation/memory efficiency and a broken PTY test oracle. No model-visible prompt, tool wording, wire format, or dependency change. Not committed or pushed.

## Summary

The highest-value opportunities in the reviewed Rust paths were avoidable materialization and catalog-wide work, not algorithmic rewrites of the agent loop:

1. Context checkpoint accounting serialized an entire transcript prefix into a large `String` and deep-cloned the prompt and tools to compute hashes. Every string/key also allocated a temporary `String`, and hex digests allocated a `String` per byte. When request settings changed, it still hashed the entire transcript prefix before rejecting the checkpoint.
2. Model-effort lookups deep-cloned the whole `models.json` map and deep-cleaned the entire effort catalog **for each model row**. A model picker response with many models therefore did quadratic-scale allocation/copy work relative to the catalog size.
3. Model metadata and window lookups deep-cloned the full cached `"models"` map just to read one model, even though the parsed cache was already stat-cached.
4. The PTY smoke test failed reproducibly on unmodified `HEAD` because its ANSI stripper concatenated cursor-addressed redraw fragments instead of reconstructing the screen. Fixing the test oracle made the real end-to-end PTY journey pass without weakening its assertions.

All model-visible behavior and checkpoint hash bytes are preserved. Equivalence tests and standalone fuzz comparisons were used because fingerprints and effort validation must remain compatible with persisted sessions.

## Findings and changes

### P1 — Context hashing materialized whole transcripts and did full-prefix work after request mismatches

**Evidence (before):**

- `src/compaction.rs` built `dumps(...)` into one unbounded `String` and hashed it only afterward.
- `request_fingerprint` cloned `cfg.model`, copied `provider_name` and `prompt` into new `Value::String`s, and called `tools.to_vec()` (a deep clone of the tool definitions).
- `serde_json::to_string` was called for every string and key, allocating a fresh `String` each time.
- `context_tokens` computed both `prefix` and `request` hashes even when `request` already mismatched (for example after changing model or prompt).
- Fallback estimation called `estimate(&Value::String(prompt.into()))`, copying the prompt to count characters.
- `src/agent.rs` compaction paths constructed temporary `Value::Array(replacement.clone())`, `Value::Array(original.clone())`, and `Value::Array(self.items.clone())` only to call `estimate`, cloning potentially large message arrays.

**Change:**

- `src/compaction.rs:223-364`: canonical JSON now writes directly into a `Sha256` through `CanonicalSink`/`Sha256Sink`. Punctuation uses static byte slices; string values and keys use `serde_json::to_writer` (the same serializer and escaping as `serde_json::to_string`) into one reused scratch `Vec<u8>` per hash.
- `request_fingerprint` writes the four canonical array elements directly, with zero deep-cloning of prompt/tools.
- `context_tokens` checks the request hash first and only hashes the retained transcript prefix when request settings/tools match.
- Added `compaction::estimate_text(&str)` and used existing `estimate_slice(&[Value])` (exact same `(chars + 3) / 4` formula) for string prompts, compaction replacements, and summary-request items in `src/agent.rs:4017` and `src/agent.rs:4113`.

**Compatibility:** Canonical separator spacing (`", "` and `": "`), key sorting, string escaping, and checkpoint field layout are unchanged. The existing known-answer hash test still passes.

### P1 — Model effort lookups scaled with the whole catalog on every model row

**Evidence (before):**

- `session::models_cache()` returned an owned `Map<String, Value>` and cloned the entire parsed map on every cache hit (`src/session.rs`). On a miss it cloned the map again to store it.
- `session::model_efforts` then called `modelmetadata::clean_efforts(...)` on every invocation, deep-copying all services, model names, and effort strings. It also allocated a `String` for an explicitly supplied model name.
- `ui::models_reply` calls `session::model_efforts` in a loop over every offered model (`src/ui.rs:591`), so opening/rendering a model list repeated a whole-catalog deep clean for each row.
- `context_window` and `model_metadata` cloned the entire nested `"models"` map whenever called with `cache = None`; `connections::models` also cloned that map before looping over model names.

**Change:**

- `src/session.rs:1614`: `models_cache()` now returns `Arc<Map<String, Value>>`. Cache hits are one atomic `Arc` increment; misses store and return one shared `Arc` without cloning the map. The existing `(path, len, mtime_ns)` stat cache policy and lock scoping are unchanged.
- `src/modelmetadata.rs:421`: `modelmetadata::efforts` validates each candidate effort string lazily with the same rule as `clean_efforts` (`valid_effort_levels`). Invalid entries are skipped so lookup falls through to later candidate model names/tables exactly as if they had been removed by `clean_efforts` beforehand. Callers can pass the raw cached effort object by reference.
- `session::model_efforts` borrows the cached effort map through `Arc` and borrows the caller's model name when given `Some(...)`.
- Host suffix matching uses `strip_suffix` + `ends_with('.')` instead of allocating `format!(".{suffix}")` for each of the 13 provider suffixes.
- `context_window`, a shared `context_window_in` helper, `model_metadata`, and `connections::models` borrow the nested models map directly instead of deep-cloning it.

### P1 — PTY smoke test oracle rejected valid cursor-addressed output (and failed on baseline)

**Evidence (baseline, before any source edits):**

- `cargo test -j 2` passed all **669/669** unit tests in 143.40 s, then failed `tests/pty.rs::interactive_session_in_a_pty` after 36.71 s.
- The failure text claimed the response was missing, while the dumped text contained `Hellofromthefakeprovider.` (spaces lost).
- Root cause: `strip_ansi` simply deleted CSI/OSC escape sequences from the accumulated raw byte stream. The TUI uses cursor addressing to redraw only changed cells; concatenating fragments after deleting cursor positions does not represent the visible screen. Whether spaces survive depended on redraw chunking/timing.

**Change (`tests/pty.rs`):**

- Replaced `strip_ansi` assertions on live output with a small fixed-size VT100-style `Screen` model handling cursor-position/movement commands, line/display erase, carriage return, newline/scroll, save/restore, OSC, SGR, UTF-8 boundaries, wide characters, and escape sequences split across read chunks.
- Added deterministic unit regression `screen_reconstructs_cursor_addressed_text_across_chunk_boundaries`, which fails with simple string concatenation.
- Kept the strict visible-screen expectation `"Hello from the fake provider."` and strengthened message-submission verification by recording fake-provider HTTP request bodies and asserting that `"say hello"` actually reached the provider (rather than assuming old input text remains visible in a 30-row viewport).
- No sleeps were added to hide a race and no expected string was loosened. After this fix, the live PTY journey passed in **9.60 s (debug)** and **9.22 s (release full-suite run)**.

### P2 — Per-byte `format!` hex encoding across 10 modules

**Change:**

- Added `osutil::hex_lower(&[u8]) -> String` (`src/osutil.rs:14`) using a 16-byte lookup table and one preallocated output `String` (instead of one formatted heap `String` per byte, plus iterator concatenation).
- Reused it for SHA digests/UUID bytes/short IDs in `compaction`, `agent`, `acp`, `control`, `mcp`, `memory`, `osutil`, `snapshots`, `terminals`, and `ui`.
- Added exhaustive byte-value test `hex_lower_encodes_bytes_without_losing_leading_zeroes` (all values `0x00..=0xff` plus empty input). Existing session IDs, socket names, project IDs, and store keys keep byte-identical spelling.

## Measured performance and allocation results

### Method

A standalone Rust release benchmark compiled the **exact old functions from `HEAD` and new functions side by side** (`serde_json`/`sha2` only) and ran interleaved on one pinned CPU on this shared host. A thread-local tracking `GlobalAlloc` recorded bytes allocated, allocation call count, and peak live bytes allocated *during the measured calls* (prebuilt fixtures were allocated before counter reset; peak numbers below are **not process RSS**). Host CPU contention was significant (another local inference/privacy-filter process was consuming substantial CPU), so allocation counts/bytes and peak live bytes are the strongest signals; timings are reported with that caveat.

| Benchmark fixture | Old median / time | New median / time | Old alloc bytes per op | New alloc bytes per op | Peak tracked live alloc old → new |
| --- | ---: | ---: | ---: | ---: | ---: |
| `context_tokens` valid checkpoint hit (1,400 retained items, ~4.8 MB text + tools/prompt) | 79.75 ms | 69.80 ms | 57,245.8 KiB | 275.1 KiB | 15,658.1 KiB → 32.2 KiB |
| `context_tokens` request changed (prompt changed; must fall back) | 90.94 ms (20 iters) | 4.72 ms (20 iters) | 57,275.3 KiB | 84.1 KiB | 15,658.1 KiB → 32.2 KiB |
| 50 model-effort rows over synthetic 30,000-entry effort map (100 services × 300 models) | 1,090.77 ms | 0.066 ms | 543,193.9 KiB | 19.9 KiB | 5,884.6 KiB → 0.3 KiB |

Additional context:

- Context-hit timings across four interleaved pairs (old ms / new ms): `(86.37/73.99)`, `(73.13/73.47)`, `(97.56/66.13)`, `(66.26/64.76)` — the new median was ~12.5% lower and never materially regressed; peak live hashing allocation dropped by **99.79%** and allocation calls per hit fell from **27,029 to 3,145** (~88.4% fewer).
- On request mismatch, checking request hash first avoided hashing the large prefix: **~19.3×** lower elapsed time in that fixture and **~99.85%** fewer allocated bytes.
- The 30,000-entry effort benchmark is a stress fixture designed to show algorithmic scaling (eliminating the per-row whole-catalog clean), not a claim that a 30,000-model catalog is typical. Small catalogs still avoid deep-clean allocations on every row.

## Correctness and regression tests added

Four unit tests were added to the main binary (total unit tests went from 669 to 673), plus one integration-test unit test in `tests/pty.rs` (PTY target went from 1 to 2 tests):

1. `compaction::tests::streaming_fingerprints_match_legacy_serializer_across_edge_values` — retains the original serializer in test code as an oracle; checks exact JSON strings and SHA-256 hex across empty/nested arrays/objects, all C0 control characters, quotes/backslashes, Unicode/emoji, floats/`-0.0`, long strings, request fingerprints, and valid/malformed/out-of-range/changed-request checkpoints. Also checks `estimate_text` against `estimate(Value::String)`.
2. `modelmetadata::tests::lazy_effort_lookup_matches_pre_cleaned_catalog` — compares lazy raw-table lookup with `clean_efforts`-then-lookup across invalid/valid/whitespace/empty levels, candidate names, subdomains, evil-suffix lookalike domains, and bundled-table fallback.
3. `session::tests::models_cache_shares_unchanged_map_and_refreshes_on_file_change` — verifies `Arc::ptr_eq` on stat-cache hits and a fresh shared map with updated `context_window` after `models.json` changes.
4. `osutil::tests::hex_lower_encodes_bytes_without_losing_leading_zeroes` — exact equivalence with `{:02x}` for all byte values.
5. `tests/pty.rs::screen_reconstructs_cursor_addressed_text_across_chunk_boundaries` — proves cursor addressing and split CSI parsing reconstruct `"Hello from there"` rather than `"Hellofromthere"`.

The standalone A/B harness also compared **5,000 randomized nested JSON values** for exact fingerprint equality and **3,000 randomized effort catalogs** (including invalid level tokens, empty levels, alternate hosts, and bundled fallback) against the original eager-clean lookup behavior; all matched.

## Verification record

Environment hygiene: `FREEHAND_WEB_TOKEN` and `FREEHAND_PUBLIC_ORIGIN` were unset for test runs, Cargo runs used `-j 2`, and leaked `/tmp/freehand-*-test-*` fixtures were cleaned before/after suite runs. The existing user service (PID 3132 on port 18090) was never stopped or restarted.

| Check | Result |
| --- | --- |
| Baseline `cargo fmt --check` | Passed (exit 0) |
| Baseline `cargo test -j 2 --no-run` | Passed (exit 0) |
| Baseline `cargo test -j 2` (unmodified `HEAD`) | Unit: **669 passed, 0 failed** (143.40 s). PTY integration: **0 passed, 1 failed** (`interactive_session_in_a_pty`, 36.71 s), caused by ANSI-stripping oracle described above. |
| Targeted post-change tests (`compaction::`, `modelmetadata::`, `models_cache`, `hex_lower`, `session::tests::model`) | All passed: 18, 11, 2, 1, and 1 tests respectively (33 test executions total), 0 failed. |
| Post-optimization debug `cargo test -j 2` (before PTY oracle fix) | Unit: **673 passed, 0 failed** (167.59 s). Original PTY test still failed in 36.64 s with the same baseline oracle defect. |
| `cargo build --release -j 2` | Passed (exit 0; first local-crate release build 7m 13s). |
| Final `cargo fmt --check` | Passed (exit 0). |
| Final `cargo clippy --all-targets -j 2 -- -D warnings` | Passed (exit 0, no warnings). |
| `cargo test -j 2 --test pty` after PTY oracle fix | **2 passed, 0 failed** (9.60 s). |
| Initial release `cargo test --release -j 2` (before PTY oracle fix) | Unit: **673 passed, 0 failed** (78.86 s). Original PTY test failed (36.43 s), same baseline oracle defect. |
| Final release `cargo test --release -j 2` | **Exit 0.** Unit: **673 passed, 0 failed, 0 ignored** (228.20 s). PTY integration: **2 passed, 0 failed, 0 ignored** (9.22 s). Total **675 passed, 0 failed**. |
| `git diff --check` | Clean (exit 0). |
| Real built binary smoke (`release/freehand`) on isolated `FREEHAND_HOME` and loopback port | `--version` printed `freehand 0.1.6`; `/api/ping` returned HTTP 200 with `busy:false`; authenticated `/api/state?cwd=...` returned HTTP 200 with the seeded `models.json` effort result `["low","max"]` and `model:"my-model"`; `/` returned HTTP 200, 7,114 bytes, containing `<title>Freehand</title>`. |

### Transient unrelated failure observed and rerun

One intermediate full release test run (after the PTY oracle fix, run without other source changes) failed one previously passing test, `hooks::tests::status_line_takes_the_first_line_and_clears_on_error_or_timeout` (**672 passed, 1 failed**, 83.71 s). It panicked at its `"timed out waiting for initial status line"` 15-second waiter after spawning an external `python3` status command configured with `timeout_s: 0.2`. No compiler or other heavy build was running on the final rerun, and the identical source passed all 673 unit tests. This is consistent with cold-start Python exceeding the 0.2 s command budget under the heavy CPU contention present on this host (the single triggered run is not retried by the worker). The production hook code and timeout budget were not changed to mask it.

## Remaining findings, risks, and unverified scope

- **Prior dated safety findings are mostly resolved in this checkout.** I verified present connection/header byte caps, socket read and write timeouts, transcript-save failure reporting, compaction archive safety, snapshot symlink checks and per-path restore rechecks, cross-platform daemon locking via `osutil::lock_file` (`flock`/`LockFileEx`), and serialized PTY writes. I did not duplicate `REVIEW-FIX-2026-12-16.md` or re-report already-fixed residuals.
- **Residual flaky-test risk (P2, not changed):** the hooks status-line test uses a real Python subprocess with a 0.2 s deadline and only one initial trigger. It failed once under heavy host CPU contention and passed in both release runs with unchanged `hooks.rs` (before the test-only PTY edit and in the final rerun). A future focused test-only change could avoid external Python cold-start cost while keeping the 0.2 s timeout strict; I left production/test timeout semantics untouched in this pass.
- **Debug full-suite single command not rerun after PTY test-only edit:** after the PTY oracle fix I ran debug `cargo test --test pty` (2/2 passed), while the final green 675/675 single-command run was `cargo test --release -j 2`. Before that edit, debug unit tests had already passed 673/673 on the same Rust sources.
- **Platform and cross-build coverage not run:** changes use portable `std`/`serde` APIs, and `.github/workflows/windows.yml` was reviewed (Windows `cargo test -j 2` plus Ubuntu `x86_64-pc-windows-gnu` cross-build). I did not run Windows runtime tests, musl cross-builds, desktop/Electron tests, or `bench/` Python benchmarks in this environment.
- **External integrations not exercised:** the smoke test used local loopback HTTP and seeded files only. No real model provider, OAuth flow, MCP remote server, or network catalog fetch was called. No production deployment, push, or restart was performed.
- **Test emulator scope:** `Screen` in `tests/pty.rs` implements the control sequences needed by this fixed 30×100 crossterm smoke test, not full terminal emulation (for example scroll regions or sixel graphics). It is test-only code and leaves product terminal behavior untouched.

## Release-readiness assessment

For Linux x86_64 on this commit, the optimized tree builds in release, passes strict formatting/Clippy checks, passes **675/675 release tests** (unit + real PTY), and passes an isolated real-server HTTP smoke test including the optimized effort-lookup path. Cross-platform release readiness is not claimed until the repository's Windows CI and any target cross-builds run on these changes.
