"""Offline tests for the read-only two-upstream monitor."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("upstream_sources", ROOT / "scripts" / "check_upstream_sources.py")
assert spec and spec.loader
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


class UpstreamSourcesTests(unittest.TestCase):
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
