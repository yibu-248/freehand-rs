"""Report newer official FreeHand and Rust-rewrite upstream changes; never merge or deploy."""
from __future__ import annotations

import json
from pathlib import Path
import re
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "scripts" / "upstream-sources.json"
API = "https://api.github.com/repos"
USER_AGENT = "FreeHand-RS-upstream-check/1"


def version_key(tag: str) -> tuple[int, int, int] | None:
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", tag)
    return tuple(map(int, match.groups())) if match else None


def newer_releases(releases: list[dict], pinned: str) -> list[dict]:
    baseline = version_key(pinned)
    if baseline is None:
        raise ValueError(f"Invalid pinned official release: {pinned!r}")
    candidates = [
        release for release in releases
        if isinstance(release, dict)
        and not release.get("draft", False)
        and (key := version_key(str(release.get("tag_name", "")))) is not None
        and key > baseline
    ]
    return sorted(candidates, key=lambda item: version_key(item["tag_name"]) or (0, 0, 0))


def request_json(url: str) -> object:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def compare(repo: str, pinned_commit: str) -> dict:
    data = request_json(f"{API}/{repo}/compare/{pinned_commit}...main")
    if not isinstance(data, dict):
        raise ValueError(f"Unexpected compare response for {repo}")
    return data


def comparison_lines(label: str, data: dict, pinned_commit: str, guidance: str) -> list[str]:
    ahead = data.get("ahead_by", "?")
    lines = [f"{label}: {ahead} commit(s) ahead of {pinned_commit[:10]} ({guidance})."]
    commits = data.get("commits", [])
    for item in commits[:10]:
        commit = item.get("commit", {})
        message = str(commit.get("message", "")).splitlines()[0]
        lines.append(f"  - {item.get('sha', '')[:10]} {message}")
    if len(commits) > 10:
        lines.append(f"  - ? and {len(commits) - 10} more commit(s)")
    return lines


def inspect() -> list[str]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    official, rewrite = config["official"], config["rust_rewrite"]
    releases = request_json(f"{API}/{official['repository']}/releases?per_page=100")
    if not isinstance(releases, list):
        raise ValueError("GitHub returned an unexpected official release list")
    newer = newer_releases(releases, official["release_tag"])
    official_cmp = compare(official["repository"], official["source_commit"])
    rewrite_cmp = compare(rewrite["repository"], rewrite["source_commit"])
    release_line = (
        "Microsoft published newer release(s): " + ", ".join(r["tag_name"] for r in newer)
        if newer
        else f"Microsoft release pin {official['release_tag']}: no newer semver release found."
    )
    return [
        "Upstream update check (report only; no source, binary, or config changes):",
        release_line,
        *comparison_lines(
            "Microsoft source", official_cmp, official["source_commit"], "review/port separately into Rust"
        ),
        *comparison_lines(
            "Rust rewrite", rewrite_cmp, rewrite["source_commit"], "review for merge/cherry-pick conflicts"
        ),
        "A newer upstream is a review signal, not an automatic update.",
    ]


def check() -> int:
    try:
        lines = inspect()
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        message = f"Upstream check unavailable ({type(exc).__name__}); no changes were made."
        print(f"::warning title=FreeHand upstream check::{message}")
        print(message)
        return 0
    for line in lines:
        print(line)
        if "newer release(s)" in line or "commit(s) ahead" in line:
            print("::notice title=Upstream review needed::" + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(check())
