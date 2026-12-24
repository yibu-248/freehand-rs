---
name: verification-loop
description: Verify every change before claiming it works — build, targeted and full tests, lint, run the real thing and read back the result, check shadow ledgers, and never report unverified success. Use after implementing a feature or fix, before committing or handing work back.
---

# Verification Loop (freehand)

Adapted in spirit from ECC's verification-loop (MIT); rewritten around
freehand's services, judge ledger, and deployment shape.

## The loop

For every change, in order, and stop at the first failure:

1. **Build** — `cargo build --release -j 2` succeeds. A change that does
   not compile has no other properties.
2. **Targeted tests** — the touched module's tests pass.
3. **Lint/format** — `cargo fmt --check`,
   `cargo clippy --all-targets -- -D warnings` clean.
4. **Full suite** — `cargo test --release -j 2`, exact counts recorded,
   failures named and compared to the known-failure list.
5. **Run it for real** — start or restart the actual service and exercise
   the changed path end to end. For the local instance: check
   `/api/ping` shows `busy:false` before restarting, restart, then
   confirm HTTP 200 and the new behavior from the outside (curl, CLI
   output, page), not from the code you just wrote.
6. **Read back** — re-read the file, config, ledger, or response the
   change produced. What landed on disk is the truth; what you meant to
   write is not.

## Shadow features

Judge decisions run in shadow first: they judge and ledger, they do not
act. Verify a shadow change in the ledger, not in behavior:

- `freehand judge [--days N]` for outcome counts and saved chars.
- `freehand judge lessons` for captured memory and confidence.
- A would-* outcome with sane fields is success; absence of the record
  means the path never ran, which is a finding, not a pass.

Cutting a decision to active is a separate, explicit step after shadow
data supports it — never bundled into the change that adds it.

## When something fails

- Localize before editing: reproduce, narrow to the smallest failing
  case, read the actual error. Do not stack speculative fixes.
- Distinguish defect from environment (load starvation, tmpfs full,
  leaked env vars, VM restart mid-run). Evidence first: check load,
  disk, and whether the diff already landed before re-running anything.
- A backgrounded command that was interrupted has an unknown outcome.
  Check the landed state (git diff, process, output file) before
  repeating it; never blindly re-run a non-idempotent step.
- Fix, then re-run the whole loop from the step that failed — and the
  full suite if the fix touched shared code.

## Claims discipline

- Report verified and unverified separately. "Implemented, targeted
  tests pass, full suite running" is honest; "done" is not.
- Numbers over adjectives: test counts, milliseconds, bytes, status
  codes. Estimates are labeled as estimates.
- Deployed is not usable: check the address, token, version string, and
  the user's actual view (phone, project filter) before declaring a
  service up.
- If a check could not run (platform, permissions, missing runner), say
  exactly that and what would close the gap. Silence reads as success.

## Before handing back

- `git status` clean except intended files; commit message states what
  changed and the verification numbers.
- Push, merge, restart, and release are separate approvals. Finishing
  the loop earns a report and a choice, not an automatic next step.
