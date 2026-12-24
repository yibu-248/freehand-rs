---
name: rust-testing
description: How tests are written and run in this repository — targeted tests first, full suite with -j 2, deterministic regression tests, flaky-test handling without sleeps or weakened assertions, and environment-pollution guards. Use when writing or running Rust tests.
---

# Rust Testing (freehand)

Adapted in spirit from ECC's rust-testing (MIT); rewritten for this
repository's workflow and the machine it runs on.

## Run order

1. Targeted tests for the module you touched:
   `cargo test --release -j 2 -- <filter>`
2. `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`
3. Full suite: `cargo test --release -j 2`

Always `-j 2` here: unbounded parallel builds have starved the running
freehand instance (load 40+, HTTP timeouts). A full run can take minutes
and may be backgrounded; wait for its result instead of re-running.

## Environment hygiene

- Unset `FREEHAND_WEB_TOKEN` and `FREEHAND_PUBLIC_ORIGIN` before testing.
  The server reads them by design, so a service environment makes two
  test servers share a token and fails an unrelated assertion.
- Clean `/tmp/freehand-*-test-*` before and after runs; `/tmp` is a small
  tmpfs and leaked test dirs cause mass false failures.
- Do not override `TMPDIR` to work around that — it breaks a socket-path
  test. Clean up instead.
- Tests must not depend on the developer's config, home directory, or
  network. Build fixtures in a temp dir and point the code at them.

## Writing tests

- Unit tests live in the module (`#[cfg(test)]`), named for the behavior:
  `closing_broker_releases_lease_even_if_fd_was_duplicated`, not
  `test_broker_2`. The name should state the regression it guards.
- Every bug fix lands with a regression test that fails before the fix.
  Verify that claim by checking the test against the old behavior when
  practical (stash the fix, run, restore).
- Equivalence tests for rewrites: when replacing an algorithm (streaming
  counter, borrowed serializer), assert byte/value equality against the
  old implementation across edge cases — empty, nested, escapes, unicode,
  non-integer floats.
- Assert on outcomes, not implementation echoes. A test that restates the
  code's own formula proves nothing.
- `unwrap()`/`expect()` are fine in tests; panics should say what was
  expected.

## Flaky tests

- A flaky test is a bug report, not noise. Find the race; do not add
  sleeps, retries, or wider tolerances to make it pass, and never weaken
  the assertion to match the flaky outcome.
- Prefer deterministic reproduction: dup the fd, inject the clock, seed
  the interleaving. If it cannot be made deterministic, say so in the
  commit and keep the strict assertion.
- Environment-caused failures (missing UDP, no display, load) get named
  as such with evidence, and compared against the known-failure list —
  zero *new* failures is the bar, not a green board by deletion.

## Async and concurrency tests

- Test cancellation and cleanup, not just the happy path: dropped
  receivers, closed channels, half-closed connections.
- No test may hang the suite: bound waits with timeouts in the test
  harness, and make the timeout failure message say what never arrived.

## Reporting results

- Report exact counts (passed/failed, and which names failed), the
  command used, and anything skipped or environment-blocked. "Tests
  pass" without numbers is not a report.
- Shadow-mode features (judge decisions) are verified against the ledger
  (`freehand judge`), not by asserting the feature "should" have fired.
