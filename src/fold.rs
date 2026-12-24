//! Fold candidate accounting (P0 of the billion-context borrow, clean-room).
//!
//! Mechanism borrowed from ranxianglei/billion-context (inspiration only; no
//! code or wording copied): instead of truncating history, a model-driven
//! fold would replace an old item range with a summary in the outgoing
//! projection, leaving the transcript intact. P0 only measures: which range
//! could be folded, how much it would save, and where the anchor sits. No
//! tool is offered and nothing model-visible changes; the judge ledger
//! (`context.fold`, shadow) accumulates the data that decides whether the
//! fold tool (P2) is worth its prompt/tool wording exception.
//!
//! Discipline carried over from the design doc: the first real user message
//! is pinned verbatim (cache head anchor), a keep-recent window is never
//! foldable, and a tool call/result pair is never split by the range edge.

use serde_json::Value;

use crate::compaction;

/// Tokens kept verbatim at the tail; aligned with compaction keep_recent.
pub const KEEP_RECENT_TOKENS: i64 = 20_000;
/// Context growth between fold reminders/accounting rows (design: +50K).
pub const GROWTH_STEP_TOKENS: i64 = 50_000;
/// A fold range smaller than this is not worth a summary or a cache repay.
pub const MIN_FOLD_TOKENS: i64 = 5_000;
/// Assumed summary size as a share of the folded original, for would-save
/// estimates only. Ledger rows label the result an estimate.
pub const SUMMARY_RATIO_PERCENT: i64 = 5;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Analysis {
    /// First foldable item index (after pinned head items).
    pub range_start: usize,
    /// End of the foldable range (start of the keep-recent window).
    pub range_end: usize,
    /// Items inside the range.
    pub range_items: usize,
    /// Estimated tokens in the range (chars/4 estimator; an estimate).
    pub foldable_tokens: i64,
    /// Estimated tokens saved if the range became a summary (estimate).
    pub would_save_tokens: i64,
    /// Estimated tokens before the anchor (pinned head); a fold repays the
    /// cached share of everything after the anchor, once.
    pub anchor_tokens: i64,
    /// Estimated tokens in the whole transcript.
    pub total_tokens: i64,
}

fn is_tool_result(item: &Value) -> bool {
    if item.get("type").and_then(Value::as_str) == Some("function_call_output")
        || item.get("role").and_then(Value::as_str) == Some("tool")
    {
        return true;
    }
    item.get("role").and_then(Value::as_str) == Some("user")
        && item
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks
                    .iter()
                    .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
            })
}

fn is_pinned_head(item: &Value) -> bool {
    // System/developer items and the first real user message form the cache
    // head anchor; they are never part of a fold range.
    matches!(
        item.get("role").and_then(Value::as_str),
        Some("system" | "developer")
    )
}

/// Analyse which old range a fold could replace. Pure accounting: the input
/// is never modified and no projection is built.
pub fn analyze(items: &[Value]) -> Analysis {
    let sizes: Vec<i64> = items.iter().map(compaction::estimate).collect();
    let total_tokens: i64 = sizes.iter().sum();

    // Pinned head: leading system/developer items plus the first user item.
    let mut start = 0;
    while start < items.len() && is_pinned_head(&items[start]) {
        start += 1;
    }
    if let Some(first_user) = items
        .iter()
        .position(|it| it.get("role").and_then(Value::as_str) == Some("user"))
    {
        start = start.max(first_user + 1);
    }

    // Keep-recent window from the tail.
    let mut tail: i64 = 0;
    let mut end = items.len();
    while end > start && tail < KEEP_RECENT_TOKENS {
        end -= 1;
        tail += sizes[end];
    }
    // Never split a tool call/result pair: if the window would start with a
    // result, pull its call into the window too.
    while end > start && is_tool_result(&items[end]) {
        end -= 1;
    }
    if end < start {
        end = start;
    }

    let foldable_tokens: i64 = sizes[start..end].iter().sum();
    let would_save_tokens = if foldable_tokens >= MIN_FOLD_TOKENS {
        foldable_tokens * (100 - SUMMARY_RATIO_PERCENT) / 100
    } else {
        0
    };
    Analysis {
        range_start: start,
        range_end: end,
        range_items: end - start,
        foldable_tokens,
        would_save_tokens,
        anchor_tokens: sizes[..start].iter().sum(),
        total_tokens,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn user(text: &str) -> Value {
        json!({"type": "message", "role": "user",
               "content": [{"type": "input_text", "text": text}]})
    }
    fn assistant(text: &str) -> Value {
        json!({"type": "message", "role": "assistant",
               "content": [{"type": "output_text", "text": text}]})
    }

    #[test]
    fn first_user_is_pinned_and_recent_window_is_kept() {
        let big = "x".repeat(40_000); // ~10k tokens each
        let mut items = vec![user("goal")];
        for _ in 0..6 {
            items.push(assistant(&big));
            items.push(user("next"));
        }
        let a = analyze(&items);
        assert_eq!(a.range_start, 1, "first user message pinned");
        assert!(a.range_end < items.len(), "keep-recent window excluded");
        assert!(a.foldable_tokens >= MIN_FOLD_TOKENS);
        assert_eq!(
            a.would_save_tokens,
            a.foldable_tokens * (100 - SUMMARY_RATIO_PERCENT) / 100
        );
        assert!(a.anchor_tokens < 100);
    }

    #[test]
    fn small_transcript_has_nothing_worth_folding() {
        let items = vec![user("hi"), assistant("hello"), user("again")];
        let a = analyze(&items);
        assert_eq!(a.would_save_tokens, 0);
        assert!(a.foldable_tokens < MIN_FOLD_TOKENS);
    }

    #[test]
    fn tool_pair_is_not_split_at_the_window_edge() {
        let big = "y".repeat(40_000);
        let mut items = vec![user("goal")];
        for n in 0..4 {
            items.push(json!({"type": "function_call", "call_id": format!("c{n}"),
                              "name": "bash", "arguments": "{}"}));
            items.push(json!({"type": "function_call_output",
                              "call_id": format!("c{n}"), "output": big}));
        }
        items.push(assistant(&big));
        items.push(user("tail"));
        let a = analyze(&items);
        // The keep window must not begin with a bare tool result.
        if a.range_end < items.len() {
            assert!(!is_tool_result(&items[a.range_end]));
        }
    }
}
