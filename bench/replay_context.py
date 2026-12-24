#!/usr/bin/env python3
"""Offline replay for context-governance sizing (billion-context borrow, P0).

Read-only: scans real session transcripts and estimates, per session,
  * how large the context actually grew (chars, and tokens at chars/4),
  * what CCR-style entry storage of large tool results would have saved
    (placeholder instead of the full result, resent on every later call),
  * what model-driven range folding could have folded (everything before a
    keep-recent window, first user message pinned), and the one-time prefix
    cache repay a fold would cost (cached tokens after the anchor).
Numbers derived from chars are estimates; transcript/meta counts are measured.
Nothing is written anywhere; results print to stdout as JSON.

Usage: replay_context.py [sessions_dir]   (default: local freehand sessions)
"""
import json
import os
import sys
from pathlib import Path

CCR_MIN_CHARS = 16_000          # ~4000 tokens, aligned with the design doc
PLACEHOLDER_CHARS = 220         # deterministic placeholder + head excerpt
KEEP_RECENT_TOKENS = 20_000     # compaction keep_recent_tokens
COMPACTION_THRESHOLD = 256_000
FORGET_THRESHOLD = int(COMPACTION_THRESHOLD * 0.70)
SUMMARY_RATIO = 0.05            # assumed summary size vs folded original


def text_chars(value):
    if isinstance(value, str):
        return len(value)
    if isinstance(value, list):
        return sum(text_chars(v) for v in value)
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return len(value["text"])
        if "content" in value:
            return text_chars(value["content"])
        if isinstance(value.get("output"), str):
            return len(value["output"])
        if isinstance(value.get("arguments"), str):
            return len(value["arguments"])
    return 0


def item_kind(item):
    t = item.get("type")
    role = item.get("role")
    if t == "function_call_output" or role == "tool":
        return "tool_result"
    if role == "user" and isinstance(item.get("content"), list) and any(
        isinstance(b, dict) and b.get("type") == "tool_result" for b in item["content"]
    ):
        return "tool_result"
    if t == "function_call" or (role == "assistant" and item.get("tool_calls")):
        return "tool_call"
    return role or t or "other"


def tool_result_chars(item):
    if item.get("type") == "function_call_output":
        return text_chars(item.get("output"))
    if item.get("role") == "tool":
        return text_chars(item.get("content"))
    if isinstance(item.get("content"), list):
        return sum(
            text_chars(b.get("content"))
            for b in item["content"]
            if isinstance(b, dict) and b.get("type") == "tool_result"
        )
    return 0


def replay_session(path):
    try:
        items = json.loads((path / "transcript.json").read_text())
        if isinstance(items, dict):
            items = items.get("items")
    except Exception:
        return None
    if not isinstance(items, list) or not items:
        return None
    meta = {}
    meta_path = path / ".state" / "meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            meta = {}

    sizes = [text_chars(it) for it in items]
    kinds = [item_kind(it) for it in items]
    total_chars = sum(sizes)
    tool_chars = sum(tool_result_chars(it) for it in items)
    # Model calls after each item: assistant items are a proxy for calls made.
    assistant_after = [0] * len(items)
    seen = 0
    for i in range(len(items) - 1, -1, -1):
        assistant_after[i] = seen
        if kinds[i] == "assistant":
            seen += 1

    ccr_results = 0
    ccr_saved_chars = 0          # one copy
    ccr_saved_resent = 0         # saved on every later model call
    big_result_chars = 0
    for i, it in enumerate(items):
        rc = tool_result_chars(it)
        if rc >= CCR_MIN_CHARS:
            ccr_results += 1
            big_result_chars += rc
            saved = rc - PLACEHOLDER_CHARS
            ccr_saved_chars += saved
            ccr_saved_resent += saved * max(assistant_after[i], 1)

    # Foldable: everything before the keep-recent window, first user pinned.
    keep_chars = KEEP_RECENT_TOKENS * 4
    tail = 0
    cut = len(items)
    while cut > 0 and tail < keep_chars:
        cut -= 1
        tail += sizes[cut]
    first_user = next((i for i, k in enumerate(kinds) if k == "user"), None)
    foldable_chars = sum(
        sizes[i] for i in range(cut) if i != first_user
    )
    fold_saved_chars = int(foldable_chars * (1 - SUMMARY_RATIO))

    est_tokens = total_chars // 4
    input_tokens = meta.get("input_tokens") or 0
    cached_tokens = meta.get("cached_tokens") or 0
    cache_ratio = (cached_tokens / input_tokens) if input_tokens else None
    # One fold anchored at the oldest foldable point repays the cached share
    # of everything after the anchor, once. Anchor ~ start of history here.
    repay_est = int(est_tokens * cache_ratio) if cache_ratio else None

    return {
        "session": path.name,
        "items": len(items),
        "total_chars": total_chars,
        "est_tokens": est_tokens,
        "tool_result_chars": tool_chars,
        "tool_share": round(tool_chars / total_chars, 3) if total_chars else 0,
        "ccr_results_ge_16k": ccr_results,
        "ccr_saved_chars_once": ccr_saved_chars,
        "ccr_saved_chars_resent": ccr_saved_resent,
        "foldable_chars": foldable_chars,
        "fold_saved_chars_est": fold_saved_chars,
        "last_context_tokens": meta.get("last_context_tokens"),
        "input_tokens": input_tokens or None,
        "cached_tokens": cached_tokens or None,
        "cache_ratio": round(cache_ratio, 3) if cache_ratio else None,
        "fold_cache_repay_tokens_est": repay_est,
        "over_forget_threshold_est": est_tokens >= FORGET_THRESHOLD,
        "over_compaction_threshold_est": est_tokens >= COMPACTION_THRESHOLD,
    }


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "workspace/freehand-local/home/sessions"
    rows = [r for d in sorted(root.iterdir()) if d.is_dir()
            for r in [replay_session(d)] if r]
    rows.sort(key=lambda r: -r["total_chars"])
    n = len(rows)
    agg = {
        "sessions": n,
        "sessions_over_forget_threshold_est": sum(r["over_forget_threshold_est"] for r in rows),
        "sessions_over_compaction_threshold_est": sum(r["over_compaction_threshold_est"] for r in rows),
        "sessions_over_forget_threshold_measured": sum(
            (r["last_context_tokens"] or 0) >= FORGET_THRESHOLD for r in rows),
        "sessions_over_compaction_threshold_measured": sum(
            (r["last_context_tokens"] or 0) >= COMPACTION_THRESHOLD for r in rows),
        "max_last_context_tokens_measured": max(
            (r["last_context_tokens"] or 0) for r in rows) if rows else 0,
        "total_chars": sum(r["total_chars"] for r in rows),
        "tool_result_chars": sum(r["tool_result_chars"] for r in rows),
        "ccr_results_ge_16k": sum(r["ccr_results_ge_16k"] for r in rows),
        "ccr_saved_chars_once": sum(r["ccr_saved_chars_once"] for r in rows),
        "ccr_saved_chars_resent": sum(r["ccr_saved_chars_resent"] for r in rows),
        "input_tokens_measured": sum(r["input_tokens"] or 0 for r in rows),
        "cached_tokens_measured": sum(r["cached_tokens"] or 0 for r in rows),
    }
    if agg["total_chars"]:
        agg["tool_share"] = round(agg["tool_result_chars"] / agg["total_chars"], 3)
        agg["ccr_saved_share_of_chars"] = round(agg["ccr_saved_chars_once"] / agg["total_chars"], 3)
    if agg["input_tokens_measured"]:
        agg["cache_ratio_measured"] = round(
            agg["cached_tokens_measured"] / agg["input_tokens_measured"], 3)
        # Resent saved chars -> tokens at chars/4, vs measured input tokens.
        agg["ccr_saved_input_share_est"] = round(
            agg["ccr_saved_chars_resent"] / 4 / agg["input_tokens_measured"], 3)
    print(json.dumps({"aggregate": agg, "largest_sessions": rows[:10]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
