"""Unit tests for scripts/check_commit_signatures.py (no network)."""
import importlib.util
import os
import sys

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts",
                     "check_commit_signatures.py")
_spec = importlib.util.spec_from_file_location("check_commit_signatures",
                                               _PATH)
mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mod
_spec.loader.exec_module(mod)


def _payload(verified, reason):
    return {"commit": {"verification": {"verified": verified,
                                         "reason": reason}}}


def test_parse_verified():
    assert mod.parse_verification(_payload(True, "valid")) == (True, "valid")


def test_parse_unsigned():
    assert mod.parse_verification(
        _payload(False, "unsigned")) == (False, "unsigned")


def test_parse_missing_verification_is_unverified():
    assert mod.parse_verification({})[0] is False
    assert mod.parse_verification({"commit": {}})[0] is False
    # Truthy non-bool must not count as verified.
    assert mod.parse_verification(_payload("true", "valid"))[0] is False


def _run(monkeypatch, payload, require=False):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    if require:
        monkeypatch.setenv("REQUIRE_VERIFIED_COMMITS", "1")
    else:
        monkeypatch.delenv("REQUIRE_VERIFIED_COMMITS", raising=False)
    monkeypatch.setattr(mod, "fetch_commit",
                        lambda repo, sha, token: payload)
    return mod.main(["abc123"])


def test_unverified_warns_but_passes_by_default(monkeypatch, capsys):
    assert _run(monkeypatch, _payload(False, "unsigned")) == 0
    out = capsys.readouterr().out
    assert "UNVERIFIED abc123 (unsigned)" in out
    assert "::warning" in out


def test_unverified_fails_when_required(monkeypatch):
    assert _run(monkeypatch, _payload(False, "unsigned"),
                require=True) == 1


def test_verified_passes_when_required(monkeypatch, capsys):
    assert _run(monkeypatch, _payload(True, "valid"), require=True) == 0
    assert "VERIFIED abc123 (valid)" in capsys.readouterr().out


def test_api_failure_fails_closed(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")

    import urllib.error
    monkeypatch.setattr(
        mod, "fetch_commit",
        lambda repo, sha, token: (_ for _ in ()).throw(
            urllib.error.URLError("down")))
    assert mod.main(["abc123"]) == 2
