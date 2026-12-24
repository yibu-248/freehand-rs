//! FreeHand Rust rewrite (parity port of microsoft/FreeHand, see REWRITE.md).
//! The CLI entry point is `cli::main` (a hand-written argparse-shaped parser, matching the
//! original's help text, error messages and exit codes); the interactive TUI is ratatui + crossterm (ui/tui/term).
#![recursion_limit = "256"]

#[allow(dead_code)]
mod acp;
#[allow(dead_code)]
mod acp_mcp;
#[allow(dead_code)]
mod agent;
#[allow(dead_code)]
mod attachments;
#[allow(dead_code)]
mod auth;
#[allow(dead_code)]
mod brand;
#[allow(dead_code)]
mod calltrace;
#[allow(dead_code)]
mod cli;
#[allow(dead_code)]
mod compaction;
#[allow(dead_code)]
mod connections;
#[allow(dead_code)]
mod control;
#[allow(dead_code)]
mod copilot;
#[allow(dead_code)]
mod daemon;
#[allow(dead_code)]
mod export;
#[allow(dead_code)]
mod fold;
#[allow(dead_code)]
mod forget;
#[allow(dead_code)]
mod gitflow;
#[allow(dead_code)]
mod harbor;
#[allow(dead_code)]
mod hooks;
#[allow(dead_code)]
mod html_preview;
#[allow(dead_code)]
mod imagefiles;
#[allow(dead_code)]
mod inputs;
#[allow(dead_code)]
mod judge;
#[allow(dead_code)]
mod judgebackend;
#[allow(dead_code)]
mod limits;
#[allow(dead_code)]
mod mcp;
#[allow(dead_code)]
mod memory;
#[allow(dead_code)]
mod meter;
#[allow(dead_code)]
mod modelicons;
#[allow(dead_code)]
mod modelmetadata;
#[allow(dead_code)]
mod osutil;
#[allow(dead_code)]
mod progress;
#[allow(dead_code)]
mod providers;
#[allow(dead_code)]
mod safepath;
#[allow(dead_code)]
mod scan;
#[allow(dead_code)]
mod server;
#[allow(dead_code)]
mod session;
#[allow(dead_code)]
mod shellenv;
#[allow(dead_code)]
mod snapshots;
#[allow(dead_code)]
mod stats;
#[allow(dead_code)]
mod style;
#[allow(dead_code)]
mod suggestions;
#[allow(dead_code)]
mod term;
#[allow(dead_code)]
mod terminal_theme;
#[allow(dead_code)]
mod terminals;
#[allow(dead_code)]
mod testlog;
#[allow(dead_code)]
mod tui;
#[allow(dead_code)]
mod turngate;
#[allow(dead_code)]
mod ui;
#[allow(dead_code)]
mod usercommands;
#[allow(dead_code)]
mod workbench;
#[allow(dead_code)]
mod workbench_state;
#[allow(dead_code)]
mod wsclient;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(cli::main(argv));
}
