"""Identify unsigned/unverified commits via the GitHub API.

Used by CI. Needs no private signing key and no secret beyond the
workflow's built-in read-only GITHUB_TOKEN (the repository is public,
so it also works unauthenticated, subject to rate limits).

Behaviour:
  - Prints one line per commit: VERIFIED or UNVERIFIED (+ GitHub's
    verification reason, e.g. "unsigned").
  - Emits a GitHub Actions ::warning:: for each unverified commit and
    appends a summary to $GITHUB_STEP_SUMMARY when available.
  - Exit code 0 by default (identification mode, so the transition to
    signed commits does not break CI). With --require or
    REQUIRE_VERIFIED_COMMITS=1, exits 1 if any checked commit is
    unverified. API/network errors always exit 2 (fail closed: an
    uncheckable commit is never reported as verified).

Usage:
  GITHUB_REPOSITORY=owner/repo python scripts/check_commit_signatures.py [SHA ...]
  With no SHA arguments, uses $HEAD_SHA or $GITHUB_SHA.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def parse_verification(payload: dict) -> tuple[bool, str]:
    """Extract (verified, reason) from a GitHub commit API payload."""
    verification = (payload.get("commit") or {}).get("verification") or {}
    verified = verification.get("verified") is True
    reason = str(verification.get("reason") or "unknown")
    return verified, reason


def fetch_commit(repo: str, sha: str, token: str | None) -> dict:
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/commits/{sha}",
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main(argv: list[str]) -> int:
    require = "--require" in argv or os.environ.get(
        "REQUIRE_VERIFIED_COMMITS") == "1"
    shas = [a for a in argv if not a.startswith("--")]
    if not shas:
        head = os.environ.get("HEAD_SHA") or os.environ.get("GITHUB_SHA")
        if head:
            shas = [head]
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    if not repo or not shas:
        print("error: set GITHUB_REPOSITORY and pass SHAs or HEAD_SHA",
              file=sys.stderr)
        return 2
    token = os.environ.get("GITHUB_TOKEN") or None

    lines: list[str] = []
    unverified = 0
    for sha in shas:
        try:
            payload = fetch_commit(repo, sha, token)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"error: could not check {sha}: {exc}", file=sys.stderr)
            return 2
        verified, reason = parse_verification(payload)
        status = "VERIFIED" if verified else "UNVERIFIED"
        line = f"{status} {sha} ({reason})"
        print(line)
        lines.append(line)
        if not verified:
            unverified += 1
            print(f"::warning title=Unverified commit::{sha} is not "
                  f"GitHub-verified (reason: {reason}). See "
                  f"docs/COMMIT_SIGNING.md")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write("### Commit signature check\n\n")
            fh.write("\n".join(f"- `{line}`" for line in lines) + "\n")

    if unverified and require:
        print(f"error: {unverified} unverified commit(s) and "
              f"REQUIRE_VERIFIED_COMMITS is on", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
