# Maintaining the Windows ACP integration

This downstream source checkpoint keeps usable improvements independently of
whether upstream accepts their pull requests. It is not a new upstream release
or a claim of complete cross-platform validation.

## Repository layout

- `upstream`: the original project, used for fetching changes and PR bases.
- `origin`: the account-owned fork, the default destination for our pushes.
- `main`: the upstream baseline; this checkpoint does not rewrite it.
- `integration/windows-acp`: the maintained downstream integration branch.
- Existing focused PR branches remain separate and are not rewritten.

The initial integration baseline is
`25e99b66b38f34ae8125d4a954db9ae1b402ebf8`.

## Included source changes

1. Windows session lock access: grant the read access required by the existing
   lock operation while retaining append semantics.
2. Windows session MCP transport: use local named pipes for the existing
   per-session broker/worker protocol rather than disabling nonempty session
   MCP configurations on Windows.
3. ACP session model selection: expose discovered models and configuration
   options, handle model changes, preserve the selection on reload and fall
   back to the configured model if discovery is unavailable.
4. Native manual compaction: intercept an exact `/compact` text prompt, invoke
   the controller compaction path without adding a normal user message, and
   report progress or a safe no-op. Without an explicit retention setting,
   manual compaction temporarily retains a 2,000-token recent window. Explicit
   global/model-specific retention settings are respected.

`/compact please` and natural-language requests remain ordinary prompts. A very
short session can legitimately have no safe older turn to summarize. This
checkpoint does not claim to fix general Windows shell quoting or multiline
script handling.

## What is deliberately not in Git

Local installations and binaries (`bin/`), developer fixtures/caches (`.local/`)
and private agent profiles (`.cb-profile/`) are excluded. Do not commit provider
credentials, user transcripts, session state, toolchains or Cargo build targets.
A source checkout does not recreate private provider settings or user sessions.

## Windows deployment integrity

The session working directory is not a filesystem allowlist. An executable
installed under a Low-labelled build tree can itself inherit Low integrity,
even if the launcher is running at a higher level. Changing the temporary
folder or approving a tool in the client does not change that process token.

For the local standalone Windows install, verify the release hash and check
**the deployed image** after each replacement. Keep the trusted executable
at Medium integrity, not High. Scope the installation setting to that file,
not its parent, the workspace or a drive. Do not change the DACL, the
launcher token or an intentional sandbox. A Medium label is not a restricted
account: the launching account and its grants still matter. To roll back,
restore the previous image label and restart only the affected ACP process.

Verify in a fresh shell launched by the agent, not in the installer shell.
Check the shell integrity, cwd and temp directory separately. An existing
directory handle with add-file access does not prove that a complete write
and delete cycle will work. Only test with a unique, exclusively created,
delete-on-close file in a location explicitly approved for testing.

## Windows shell temporary files

When the process cannot write the user temp folder, create `tmp` inside the
private agent profile. In that profile's `config.json`, merge the absolute
path into `shell_environment_policy.set` under `TEMP`, `TMP` and `TMPDIR`.
Preserve existing settings and do not commit machine paths. Start a new
session to pick up the change. To roll back, restore the previous values.

This only changes where shell children create temporary files. The ACP
session cwd remains the project directory; absolute paths still use normal
Windows access checks. Do not change drive ACLs or elevate the launcher.

## Validation and building

The explicit publication allowlist is scanned for accidental credentials and
private paths, and all tracked changes pass whitespace and Rust formatting
checks. The focused Windows x64 GNU offline release suite passed **11/11 ACP
tests** using a local fake Responses endpoint; it includes a thought update
before and after a fake shell tool plus exact preservation of a blank line
between paragraphs. No real model provider or external network service was
called. This is not a full crate test suite, a cross-platform validation, or a
binary release.

The ACP tests in `src/acp.rs` include local fake-provider regressions for model
selection, native manual compaction, streamed public reasoning and message text.
Run them with isolated HOME/TEMP directories:

```text
cargo test --release --locked --bin freehand acp::tests:: -- --test-threads=1
```

Reuse an existing trusted toolchain and dependency cache. Build only one target
at a time, disable incremental/debug artifacts when disk space is limited, and
retain at least 3 GiB free before starting a fresh build. Do not delete files
used by running processes or unrelated development tasks.

## Ongoing changes and rollback

- Keep each logical change in a separate commit and push it to the owned fork.
- Fetch upstream updates explicitly and review before integrating; do not use
  an unattended pull/rebase to rewrite this maintained branch.
- A PR is a separate review request. Rejection or non-merge does not remove
  changes from this integration branch.
- On this published branch prefer `git revert <commit>` followed by a normal
  push, rather than a history-rewriting reset or force push.
- Reverting source does not replace an already installed executable. Rebuild
  and deploy deliberately; running ACP processes keep their loaded executable
  until they exit. Saving source must not restart active sessions.
