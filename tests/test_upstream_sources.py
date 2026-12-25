"""Offline tests for the read-only two-upstream monitor."""
from __future__ import annotations

import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("upstream_sources", ROOT / "scripts" / "check_upstream_sources.py")
assert spec and spec.loader
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


class UpstreamSourcesTests(unittest.TestCase):
    def test_review_cursor_is_not_a_port_and_unchanged_heads_do_not_alert(self):
        cfg = json.loads(monitor.CONFIG.read_text(encoding="utf-8"))
        cfg["official"].update(source_commit="a" * 40, reviewed_commit="b" * 40)
        with patch.object(monitor, "CONFIG") as config, patch.object(monitor, "request_json") as api:
            config.read_text.return_value = json.dumps(cfg)
            api.side_effect = [[], {"status": "identical"}, {"status": "identical"}]
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(monitor.check(), 0)
            self.assertIn("/compare/" + "b" * 40 + "...main", api.call_args_list[1].args[0])
            self.assertIn("/compare/" + cfg["rust_rewrite"]["source_commit"] + "...main", api.call_args_list[2].args[0])
            self.assertIn("port baseline aaaaaaaaaa; reviewed through bbbbbbbbbb", output.getvalue())
            self.assertNotIn("::notice", output.getvalue())

    def test_changed_ancestry_is_not_an_up_to_date_result(self):
        for status in ("diverged", "behind"):
            lines = monitor.comparison_lines("Rust", {"status": status, "ahead_by": 0}, "a" * 40, "review")
            self.assertIn("review ancestry", lines[0])

    def test_release_tags_are_compared_numerically_and_drafts_are_ignored(self):
        releases = [
            {"tag_name": "v0.1.6", "prerelease": True},
            {"tag_name": "v0.1.7", "prerelease": True},
            {"tag_name": "v0.2.0", "draft": True},
            {"tag_name": "v0.1.8-rc.1"},
            {"tag_name": "v0.1.5"},
        ]
        self.assertEqual(
            [r["tag_name"] for r in monitor.newer_releases(releases, "v0.1.6")],
            ["v0.1.7"],
        )

    def test_invalid_release_pin_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "Invalid pinned official release"):
            monitor.newer_releases([], "main")

    def test_comparison_summaries_limit_the_number_of_commit_details(self):
        commits = [
            {"sha": f"{index:040x}", "commit": {"message": f"change {index}\nbody"}}
            for index in range(12)
        ]
        lines = monitor.comparison_lines("Rust rewrite", {"ahead_by": 12, "commits": commits}, "a" * 40, "review")
        self.assertEqual(len(lines), 12)
        self.assertIn("  - ? and 2 more commit(s)", lines[-1])


if __name__ == "__main__":
    unittest.main()
