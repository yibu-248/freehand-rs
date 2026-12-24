# freehand-rs

A full Rust rewrite of [microsoft/FreeHand](https://github.com/microsoft/FreeHand)
(v0.1.6, main `e8dfbed`, synced 2026-12-22), behavior-compatible with the Python original:
same CLI, TUI, web UI, MCP/ACP, session/auth/snapshot file formats
(interoperable with the original in the same `FREEHAND_HOME`).

- Single binary, ~16 MB; web assets embedded, no Python runtime needed
  (except the optional Copilot bridge, still an external Python subprocess).
- See [REWRITE.md](REWRITE.md) for the subsystem mapping and known deviations,
  and [DOWNSTREAM-DEVELOPMENT.md](DOWNSTREAM-DEVELOPMENT.md) for the Windows ACP
  integration, preserved downstream features, and upstream-update procedure.

## Build

```bash
cargo build --release
./target/release/freehand --help
```

On Windows (native, no WSL2) build with the GNU toolchain
(`x86_64-pc-windows-gnu`) and run `freehand.exe`. `freehand acp` speaks ACP v1
over stdio so it can be added as a custom ACP agent (start command `freehand acp`).
The shell tool defaults to `cmd.exe /D /S /C`; set `shell` in config.json (or
`FREEHAND_SHELL`) to `bash` (Git Bash/MSYS2), `powershell` or `cmd` to override.
Integrated terminals run on ConPTY (PowerShell, or `$SHELL` when set); file locks,
process-tree stops and junction handling follow upstream's Windows support
(e0e19cf). ACP session MCP servers are supported on Windows through local named
pipes; the optional Copilot Python bridge remains an external subprocess and is
not a full Rust port. Builds on Windows; cross builds verified:
`x86_64-unknown-linux-musl` (static), `x86_64-pc-windows-gnu`,
`aarch64-unknown-linux-musl`. Desktop (Electron shell) bundles the Rust binary
via `desktop/scripts/bundle-cli.js`.

## License

MIT, same as upstream. See [LICENSE](LICENSE).
