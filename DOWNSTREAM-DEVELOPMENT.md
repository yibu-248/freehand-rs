# FreeHand-RS downstream development and preservation guide

> This is the maintenance record for the `yibu-248/freehand-rs` Windows ACP
> integration branch. It records the features, commits, tests, and merge rules
> that belong to our downstream work. Its purpose is to prevent an official
> FreeHand or Rust-rewrite update from silently removing a downstream feature.
>
> Last full review: 2026-12-25. Use `scripts/check_upstream_sources.py` for
> current release and commit counts. Commit IDs in this document locate history;
> they do not replace a live Git diff.

## 1. Lineage and branch roles

This is a three-layer project, not a repository where an arbitrary `git pull`
can safely update the working branch:

| Layer | Repository | Role |
|---|---|---|
| Official | `microsoft/FreeHand` | Python reference implementation and first source for behavior changes |
| Rust rewrite | `hubbyhh6523/freehand-rs` | Independent Rust rewrite; not a Microsoft Rust branch |
| Our fork | `yibu-248/freehand-rs` | Windows ACP integration and downstream fixes |

Git conventions:

- `upstream` is the Rust author's repository; `origin` is our Fork.
- `main` remains the Rust upstream baseline and is not the long-lived Windows
  integration branch.
- `integration/windows-acp` is the maintained downstream branch. Use
  `git log -1` for its current head; the source and update-monitor state
  immediately before this guide was `486b63d3eafcff7a29e054cad1567b8ffaf7b784`.
- The initial Rust baseline was `25e99b6`. All 17 commits up to `2fbec8d`
  are ancestors of the integration branch via `b1e1a49`. The current merged
  source pin is in `scripts/upstream-sources.json`.
- The official Python reference is `v0.1.6`, reference commit
  `e8dfbed8698628f766c4ee719cbe7df94e4cf20e`. Its `reviewed_commit` is
  a separate comparison cursor, not a claim of feature parity.

**Important:** Python commits from Microsoft cannot be merged into Rust as if
they were Rust source. Review the behavior, map it to the Rust implementation,
and port only the needed behavior. Rust-author commits need a separate review
because they can overlap the Windows ACP work.

## 2. Downstream feature inventory

The following features are downstream-owned. An upstream update touching the
same file is not a reason to discard them.

### 2.1 Windows session locking

- **Purpose:** make Windows lock handles satisfy the native lock API and avoid
  first-turn ACP failures caused by a denied lock file.
- **Implementation:** `src/agent.rs`, `SessionLock::acquire`, opens the lock
  handle with read access on Windows while retaining Unix behavior.
- **Commit:** `5d2657d fix(windows): allow native session locking`.
- **Overlap warning:** Rust upstream later added `826edd9`, which broadens the
  same class of fix to several lock files and uses read/write handles. It is
  functionally related but must not be blindly stacked on our patch. Compare
  every lock path and test Windows locking before replacing or retaining either
  implementation.

### 2.2 Windows ACP session MCP transport

- **Purpose:** allow ACP `session/new` and `session/load` to receive non-empty
  `mcpServers` on Windows instead of rejecting the session because Unix sockets
  are unavailable.
- **Implementation:**
  - `src/acp_mcp.rs` selects the Windows transport;
  - `src/acp_mcp/windows.rs` uses a local named pipe for the broker/worker;
  - remote clients are rejected; the pipe is a local rendezvous, not a
    credential store;
  - requests have size, timeout, concurrency, and session-epoch limits;
  - `.state/acp-mcp.json` records the session binding for recovery/reconnect.
- **Commit:** `ea7a444 feat(mcp): support ACP session brokers on Windows named pipes`.
- **Test entry:** `acp_mcp::tests::worker_io_serves_tools_and_call_over_the_pipe`,
  plus ACP creation, recovery, and reconnect coverage.
- **Boundary:** Unix keeps the existing socket path. The optional Copilot Python
  bridge remains a separate external subprocess and is not a full Rust port.

### 2.3 Structured MCP tools in ACP

- **Purpose:** let the model call session MCP through structured
  `mcp_tools` / `mcp_call` functions instead of putting JSON into a Windows
  `cmd.exe` command line.
- **Implementation:**
  - `src/agent.rs` injects restricted `mcp_tools` and `mcp_call` function schemas;
  - `src/control.rs` enables native MCP tools for the ACP session;
  - `src/acp.rs` connects the ACP handler;
  - `src/mcp.rs` provides the native MCP system note;
  - `src/acp_mcp.rs` performs the server tools/call request.
- **Commit:** `688304a feat(acp): expose session MCP tools through structured native calls`.
- **Safety boundary:** arguments are JSON objects, server names come from the
  validated session list, and session MCP should not be routed through bash.

### 2.4 ACP model discovery and session model switching

- **Purpose:** expose the gateway's currently discoverable models to ClawBench
  and allow a session to switch models without a permanently hard-coded backend
  catalog.
- **Implementation:** `src/acp.rs::models_for` reads the configured provider's
  model catalog, keeps the configured model as a fallback when discovery fails,
  and `session/set_model` persists the selected model. `session/load` restores it.
- **Commit:** `a895a9a feat(acp): add session model selection and native manual compaction`.
- **Upstream PR:** Rust upstream PR #3, `Expose model selection through ACP
  session config options`, remains open at the time of review.
- **Boundary:** this makes ACP discovery follow the provider catalog; the
  gateway still controls which models exist, and existing sessions do not
  retroactively rewrite their historical model.

### 2.5 Thinking effort / reasoning effort configuration

- **Purpose:** expose model-supported reasoning levels as a session option rather
  than forcing a fixed medium level or requiring a backend-default edit.
- **Implementation:**
  - reads `supported_reasoning_levels` / `reasoning_levels` metadata;
  - generates a dynamic `thinkingEffort` option;
  - shows only levels advertised by the selected model and rejects unsupported
    settings;
  - passes the choice as provider `reasoning_effort` on the next request.
- **Commit:** `b8c0d03 feat(acp): publish context usage and configure thinking effort`.
- **Coverage:** supported/unsupported levels, config round trips, and level
  changes after a model switch are covered in `src/acp.rs` tests.
- **Boundary:** this session option is not an independent per-subagent effort
  policy. Subagent model and effort inheritance remain a separate concern.

### 2.6 Context window and token usage reporting

- **Purpose:** let ACP clients display the active context window and per-turn
  usage so the user can decide when to compact a session.
- **Implementation in `src/acp.rs`:**
  - reads the selected model's context window;
  - publishes `usage_update`;
  - returns `inputTokens`, `outputTokens`, `thoughtTokens`,
    `cachedReadTokens`, `cachedWriteTokens`, and `totalTokens` in the end result;
  - republishes model window information after session recovery.
- **Commit:** `b8c0d03`.
- **Accounting:** the implementation's `totalTokens` is input plus output for the
  turn. Thought and cache fields are separate; a provider that omits a field
  should not be interpreted as an exact billing report.

### 2.7 Native manual `/compact`

- **Purpose:** compact ACP context without sending `/compact` as a normal user
  message to the model.
- **Implementation:**
  - intercepts exactly `/compact` with no images;
  - `src/control.rs` starts a separate compaction worker and emits progress,
    completion, failure, and idle state;
  - without an explicit retention policy it temporarily keeps the most recent
    2,000 tokens; existing global/model overrides win;
  - restores the idle state after the worker finishes.
- **Commit:** `a895a9a`.
- **Test entry:** `acp::tests::compact_slash_prompt_runs_native_compaction_without_becoming_user_text`.
- **Boundary:** `/compact please` and natural-language requests remain normal
  prompts. A short session may safely have nothing old enough to compact.

### 2.8 ACP thought, text, and tool-call stream boundaries

- **Purpose:** prevent the client from receiving all thoughts as one undifferentiated
  block or mixing tool calls with assistant text, while preserving paragraph breaks.
- **Implementation:**
  - `src/acp.rs` distinguishes `agent_thought_chunk`,
    `agent_message_chunk`, and `tool_call` / `tool_call_update`;
  - tool calls receive distinct IDs instead of reusing one ID;
  - blank lines and paragraph boundaries in streamed text are retained;
  - retry/transport-fallback repeated fragments are handled separately.
- **Commits:**
  - `cc53608 test(acp): preserve streamed thoughts and paragraph breaks`;
  - `931b1dd fix(acp): distinguish tool calls and preserve streamed paragraph boundaries`.
- **Test entries:** `acp::tests::distinct_tool_ids_and_stream_boundaries`,
  `retry_notice_separates_repeated_partial_text`, and fake-provider ACP streaming
  regressions.
- **Boundary:** a protocol stream can still be merged by a client into one visual
  bubble. These tests verify that FreeHand-RS did not discard the event types or
  newlines.

### 2.9 Windows CMD quoting and OEM output

- **Purpose:** stop `&`, quotes, and JSON arguments from being re-parsed by
  `cmd /S /C`, and improve Chinese output from redirected Windows commands.
- **Implementation in `src/agent.rs`:**
  - passes the complete shell script as a Windows raw argument;
  - does not incorrectly use raw arguments for individual values;
  - preserves valid UTF-8;
  - decodes invalid UTF-8 redirected CMD output through the OEM code page;
  - removes the command header without losing subsequent output.
- **Commit:** `cd354f3 fix(windows): preserve cmd script quoting and decode OEM command output`.
- **Test entries:** `agent::tests::cmd_preserves_quoted_metacharacters` and
  `agent::tests::windows_shell_defaults_to_cmd_and_honours_override`.
- **Boundary:** this does not turn Windows shell into Bash. Callers still need
  the syntax of the selected shell; complex nested commands should use a clear
  script or explicit PowerShell invocation.

**CMD execution compatibility (downstream):** For the shell tool, if an inherited
PATH points at a local Git for Windows cmd or bin directory, the child can use
the installation's usr/bin tools (e.g. cut and sed) at the end of PATH. This
exposes the entire bundled directory, not just those examples. Disable with
`{"shell_environment_policy": {"windows_git_tools": false}}`. An explicitly set
or filtered-out PATH is left alone. No command rewrites, installation, probes
by subprocess, retries or changes to model prompts/tool definitions. No change
to PowerShell, Bash, the host PATH or exit status handling. This is not a source
of ripgrep. Mixed CMD output now preserves UTF-8 lines and falls back to the OEM
code page only for invalid lines (CR/LF delimiters); raw logs remain unchanged.
Separate encodings within the same line are not inferred. Coverage:
shellenv::tests::git_tools_only_extend_an_inherited_child_path_once and
`agent::tests::windows_shell_*` (mixed capture and real nonzero exit).

### 2.10 Windows deployment and temporary-directory rules

These are deployment rules, not machine settings that belong in Git:

- `b026641` records profile-scoped `TEMP` / `TMP` / `TMPDIR` handling and rollback;
- `c58f9e7` distinguishes ACP working directory, temporary directory, and
  executable integrity label;
- `39a1213` records the explicitly authorized High-integrity deployment boundary;
- detailed validation, revocation, and no-directory/no-drive-label rules remain
  in `MAINTAINING.md`.

These commits contain procedures and safety boundaries only. They do not contain
credentials, user transcripts, gateway keys, or the installed executable.

### 2.11 Upstream update monitor

- **Purpose:** monitor the official Python FreeHand and the Rust rewrite
  independently, so we do not have to wait for the Rust author to forward every
  official behavior change and do not miss main-branch changes that have no new
  release tag.
- **Files:**
  - `scripts/upstream-sources.json`: the two reference baselines;
  - `scripts/check_upstream_sources.py`: read-only checker;
  - `.github/workflows/upstream-check.yml`: manual, branch-push, and scheduled checks;
  - `tests/test_upstream_sources.py`: offline logic tests.
- **Commit:** `486b63d ci: monitor official and Rust upstream changes`.
- **Behavior:** reports release and main-branch differences only. It never
  automatically merges, rebases, builds, installs, or replaces a running binary.
  A source baseline is advanced only after the relevant behavior is reviewed,
  ported, and tested. A review cursor can advance after triage only if the
  outstanding work is recorded in section 5. The Fork's default branch is
  `main`, so the schedule on the integration branch alone does not run weekly.

## 3. Complete downstream commit inventory

From Rust upstream baseline `25e99b6` to the source/update-monitor state before
this guide, preserve the following 13 feature and maintenance commits. Do not
inspect only the final diff:

| Order | Commit | Type | Purpose |
|---:|---|---|---|
| 1 | `5d2657d` | fix | Windows session lock access |
| 2 | `ea7a444` | feat | Windows named-pipe ACP MCP broker |
| 3 | `a895a9a` | feat | ACP model selection and native `/compact` |
| 4 | `5a13d26` | docs | Downstream maintenance notes and ignored local state |
| 5 | `cc53608` | test/fix | Thought and text stream-boundary regression |
| 6 | `688304a` | feat | Structured `mcp_tools` / `mcp_call` |
| 7 | `931b1dd` | fix | Tool-call IDs and text paragraph boundaries |
| 8 | `cd354f3` | fix | CMD quoting and OEM output decoding |
| 9 | `b026641` | docs | Temporary-directory policy and rollback |
| 10 | `c58f9e7` | docs | Integrity, working-directory, and temp boundaries |
| 11 | `39a1213` | docs | Explicit High-integrity deployment procedure |
| 12 | `b8c0d03` | feat | Context usage and thinking effort |
| 13 | `486b63d` | ci | Two-upstream update monitor |

The integration branch is already pushed to our Fork and was clean after this
review. The documentation commit containing this file is intentionally not
hard-coded in the inventory; use `git log -1` to identify the current HEAD.

## 4. Safe upstream-update workflow

### 4.1 Save our version first

Before any merge, rebase, cherry-pick, or broad port:

```powershell
git status --short --branch
git fetch upstream main
$base = (Get-Content -Raw scripts/upstream-sources.json | ConvertFrom-Json).rust_rewrite.source_commit
git merge-base --is-ancestor $base integration/windows-acp
if ($LASTEXITCODE -ne 0) { throw 'Review the Rust merge history first' }
git log --reverse --oneline "$base..integration/windows-acp"
git push origin integration/windows-acp
```

If the current integration branch has not first been pushed to `origin`, stop.
Do not run an unattended `git pull --rebase` on the long-lived integration branch.

### 4.2 Compare before merging

```powershell
git diff --name-status "$base..integration/windows-acp"
git diff --name-status "$base..upstream/main"
git diff --stat upstream/main...integration/windows-acp
git log --oneline "$base..upstream/main"
git log --oneline "$base..integration/windows-acp"
```

If both sides changed `src/acp.rs`, `src/acp_mcp.rs`, `src/agent.rs`,
`src/control.rs`, or `src/mcp.rs`, review by feature. Conflict resolution must
not simply choose all `ours` or all `theirs`.

### 4.3 Handling official Python updates

1. Run `python scripts/check_upstream_sources.py` and record both the release and
   main-branch signal.
2. Read the official diff and find the corresponding Rust subsystem; do not copy
   Python files into Rust.
3. Add an isolated regression test for every behavior selected for porting.
4. Compare the result with section 2 to ensure Windows ACP, MCP, model options,
   and stream behavior remain intact.
5. Revisit the open work in section 5 even when the checker reports no *new*
   commits. Record any deferrals before advancing `reviewed_commit`. Advance
   `source_commit` only after the applicable ports are integrated and tested.

### 4.4 Handling Rust-rewrite updates

1. Review from a temporary branch based on `integration/windows-acp`.
2. Integrate independent, non-overlapping commits before overlapping files.
3. For a commit such as `826edd9` that overlaps our lock fix, compare its exact
   coverage and keep only one correct implementation per lock path.
4. Keep each logical unit in its own commit. Do not mix unrelated judge,
   memory, or skills changes into a Windows ACP fix.
5. Push the tested integration result to our Fork. If a change is suitable for
   the Rust author, create a separate minimal PR branch from a clean base.

### 4.5 Removing a downstream duplicate after upstream adoption

When the upstream author merges an equivalent PR or adds an equivalent fix:

- do not delete our commit first;
- merge the upstream change in a temporary review branch;
- compare source, tests, and behavior to confirm Windows coverage is equivalent;
- remove only the completely duplicated code and retain any ACP/MCP-specific
  part still needed downstream;
- rerun focused tests and save the result with a normal commit or `git revert`;
- never force-push the published integration branch and never delete our code
  merely because a PR was rejected.

## 5. Validation record and current limitations

### Official Python review through `d1b0e38`

The Microsoft source was reviewed through `microsoft/FreeHand` main at
`d1b0e38f9e0e845c2477b9b0dd7a5a069dd87184` (33 commits after the recorded
`e8dfbed` source pin). The following behaviors have a direct Rust equivalent and
were ported without copying Python files:

- resumed runs now apply a requested model's inferred context window and keep
  the saved session defaults unchanged; explicit per-model windows and explicit
  reasoning-effort overrides still win;
- the default profile discovers `~/.agents/skills` as a read-only shared skill
  directory, while a custom `FREEHAND_HOME` remains isolated (`7726683`);
- `ad29ae4` ports Responses message phase replay (`b551535`), image-only
  append ordering during a tool turn (`083f37e`), and handling of explicit
  server removal of reasoning inputs on retries and completed turns (`c692cea`).
  Newly returned IDs are protected. This does not alter ACP streaming or
  the Chat, Anthropic and Copilot providers' input removal policies;
- `fc3b193` ports the selected-file restore guard from `c6dd14f`: check the
  whole selection before writing, refuse replacement folders and unexpected
  files, and never clear a directory for a selected-file checkout. This is
  **not** the full preview/recovery UI or expected-tree comparison.

Open work from the reviewed range (not covered by a zero new-commit count):

- Rewound-message and attachment filtering in exports (`b38991d`), terminal
  hook pairing and folder selection (`3081418`), and the remaining recovery
  and stale-preview semantics of `c6dd14f` need separate lifecycle tests.
- Additional folder completion (`c735295`), interactive questions (`a7c857e`),
  pending input/attachment recovery and Copilot overflow behavior (`09a407e`)
  require interface- or adapter-specific handling. Web/Desktop presentation
  changes have not been copied into the ACP backend.
- Keep `official.source_commit` at `e8dfbed` and use `d1b0e38` only for
  detecting changes outside this reviewed range.

### Windows validation on 2026-12-25

The integration branch merged Rust upstream `2fbec8d` in `b1e1a49` and ported
the resume and shared-skill changes in `7726683`. The initial MSVC host build
was blocked by missing `link.exe`. Using the Windows GNU host toolchain with
LLVM-MinGW allowed compilation to proceed. `bfbea33` fixed the borrow in
`src/control.rs` by owning the provider name before `agent.switch_api`.

Results for the source at `bfbea33`:

- `cargo test --bin freehand --no-run` linked successfully. The full binary
  test run **failed: 611 passed, 47 failed, 0 ignored**. All 12 `acp::tests`
  passed within that run. Failures included Copilot adapter, Git, shell,
  process timeout, path and skill-discovery cases. Their causes have not all
  been isolated; the full suite is not green.
- The focused `control::tests` run passed **10/10**. The formatting check on
  `src/control.rs` and `git diff --check` passed. The earlier upstream monitor
  check passed **3/3** offline.
- `cargo build --release --bin freehand` succeeded. The release executable
  reported `freehand 0.1.6` and listed `acp` in `--help`.
- The release executable passed a stdio smoke test with a temporary
  `FREEHAND_HOME`: ACP v1 `initialize` and `session/new` succeeded. A single
  loopback `GET /v1/models` returned a synthetic catalog. The model list and
  selector agreed on the current model and three visible, distinct entries;
  `thinkingEffort` was present. The process exited with code 0. No prompt was
  sent and no live provider was tested.

**Follow-up validation:** the previously blocked deployment of `bfbea33` was
completed after releasing the old test session. Both installed ACP checks
passed with a temporary profile and a loopback-only provider. A tool call
without an explicit model selected the configured child model and returned
its result to the parent. No real model endpoint or private profile was used.

For `fc3b193` the Windows GNU release-mode focused tests passed **35/35**
plus **7/7** distinct checks. These cover the four new regressions, all 12
ACP and 10 control tests, model defaults, CMD quoting, MCP HTTP transport,
locking and selective/full restores. This is **not** a new full-suite result.
All 13 commits in section 3 remain ancestors of the branch. The named-pipe
transport source is unchanged from before the merge. The monitor passed 5/5
offline tests and a live comparison against the two recorded upstream heads.

The `fc3b193` GNU release build also passed a loopback smoke before deployment.
The installed executable matched the new release SHA-256 and retained its
existing High integrity label and access controls. Three isolated checks on
that installed path passed: ACP handshake and model catalog; default child
routing and Responses replay; and the same turn with a synthetic stdio MCP
server handling `tools/list` and `tools/call`. No live provider, actual
workbench MCP service or production launcher token was tested.

### Local-only state that Git will not preserve

These paths are intentionally ignored and will not be protected by a source
merge:

- `bin/`: locally installed executables;
- `.cb-profile/`: private ACP settings, model selection, temp settings, and sessions;
- `.local/`: local fixtures and diagnostics;
- `target/` and `toolchain/`: build outputs and toolchains.

A source merge not deleting a feature is different from the local machine still
running an old executable or old profile. After source validation, rebuild,
verify the binary deliberately, and deploy it deliberately. Running ACP processes
keep the executable that they already loaded.

## 6. Maintainer checklist

Before every upstream follow-up:

- [ ] Push the current `integration/windows-acp` commit to our Fork first.
- [ ] Run the upstream checker and save the official/Rust difference summary.
- [ ] Check overlap in `src/acp.rs`, `src/acp_mcp.rs`, `src/agent.rs`,
      `src/control.rs`, and `src/mcp.rs`.
- [ ] Review every feature in section 2; never replace a whole overlapping file.
- [ ] Add regression tests for new behavior and mark historical vs fresh results.
- [ ] Pass formatting, whitespace, and static checks; record actual failures.
- [ ] Commit and push to our Fork before deciding whether to open an upstream PR.
- [ ] Verify that profiles, credentials, sessions, binaries, and toolchains are
      not in Git.
- [ ] Rebuild and redeploy the local executable only after source/tests stabilize.
