"""Tenant authorization: API key -> principal -> project membership.

Principals are configured (hashed keys only) via
LLM_COST_TRACKER_PRINCIPALS_JSON, e.g.
[{"id":"alice","role":"user","projects":["hr-rag"],
  "key_sha256":"<hex sha256 of the API key>"},
 {"id":"ops","role":"admin","projects":["*"],"key_sha256":"..."}]

Legacy LLM_COST_TRACKER_API_KEY maps to a single user principal
(id LLM_COST_TRACKER_USER_ID, default "default"; projects
LLM_COST_TRACKER_USER_PROJECTS comma-list, default "default" only —
not all projects). Legacy admin key maps to admin, all projects.
"""
import hashlib, hmac, json, os, re
from dataclasses import dataclass
from functools import lru_cache

@dataclass(frozen=True)
class Principal:
    id: str
    role: str  # user | admin | disabled (explicit local dev only) | unconfigured
    projects: tuple = ()
    def can_project(self, project_id):
        # Global access is a property of the admin role (or the explicit
        # local-dev bypass), never of a "*" entry in a user principal's
        # project list — wildcard membership for users is rejected at
        # config load, and ignored here as defence in depth.
        return self.role in ("admin", "disabled") or project_id in self.projects
    def can_user(self, user_id):
        return self.role in ("admin", "disabled") or user_id == self.id

def _hash(key): return hashlib.sha256(key.encode()).hexdigest()

class AuthConfigError(ValueError):
    """Invalid principal configuration; fail closed, never grant access."""

def _principals():
    return _principals_cached(os.getenv("LLM_COST_TRACKER_PRINCIPALS_JSON") or "")

@lru_cache(maxsize=8)
def _principals_cached(raw):
    # Cached by config text (contains key hashes only, never plaintext
    # keys) so validation/parsing is not repeated on every request.
    if not raw:
        return []
    try:
        entries = json.loads(raw)
    except Exception:
        raise AuthConfigError("LLM_COST_TRACKER_PRINCIPALS_JSON is not valid JSON")
    if not isinstance(entries, list) or not entries:
        raise AuthConfigError("principals config must be a non-empty JSON list")
    out, ids, hashes = [], set(), set()
    for e in entries:
        if not isinstance(e, dict) or set(e) - {"id", "role", "projects", "key_sha256"}:
            raise AuthConfigError("each principal must be an object with id/role/projects/key_sha256 only")
        pid, role = e.get("id"), e.get("role")
        projects, digest = e.get("projects"), e.get("key_sha256")
        if not isinstance(pid, str) or not pid.strip():
            raise AuthConfigError("principal id must be a non-empty string")
        if role not in ("user", "admin"):
            raise AuthConfigError(f"principal {pid!r} has invalid role; must be 'user' or 'admin'")
        if (not isinstance(projects, list)
                or any(not isinstance(x, str) or not x.strip() for x in projects)
                or len(set(projects)) != len(projects)):
            raise AuthConfigError(f"principal {pid!r} projects must be a list of unique non-empty strings")
        if role == "user" and "*" in projects:
            raise AuthConfigError(
                f"principal {pid!r} is a user: wildcard project '*' is not "
                "allowed; list explicit projects (global access is admin-only)")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise AuthConfigError(f"principal {pid!r} key_sha256 must be 64 hex characters")
        digest = digest.lower()
        if pid in ids:
            raise AuthConfigError(f"duplicate principal id {pid!r}")
        if digest in hashes:
            raise AuthConfigError("duplicate principal key hash")
        ids.add(pid); hashes.add(digest)
        out.append((digest, Principal(pid, role, tuple(projects))))
    return out

def configured():
    return bool(os.getenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
                or os.getenv("LLM_COST_TRACKER_API_KEY")
                or os.getenv("LLM_COST_TRACKER_ADMIN_API_KEY"))

def auth_disabled():
    return os.getenv("LLM_COST_TRACKER_AUTH_DISABLED", "").strip().lower() in ("1", "true", "yes")

def _legacy_user_projects():
    projects = tuple(p.strip() for p in os.getenv(
        "LLM_COST_TRACKER_USER_PROJECTS", "default").split(",") if p.strip())
    if "*" in projects:
        raise AuthConfigError(
            "LLM_COST_TRACKER_USER_PROJECTS must list explicit projects; "
            "wildcard '*' would grant the legacy user key global access")
    return projects

def validate_auth_config():
    """Validate auth configuration; return the mode or raise
    AuthConfigError. Used at startup and by the readiness endpoint so
    invalid config is detected before protected traffic is served.
    Error messages never contain keys or hashes."""
    if not configured():
        if auth_disabled():
            return "development-disabled"
        raise AuthConfigError(
            "API auth is not configured: set principals/API keys "
            "(or, local dev only, LLM_COST_TRACKER_AUTH_DISABLED=true)")
    _principals()            # strict principal validation (cached)
    _legacy_user_projects()  # legacy user key must not be wildcard-scoped
    return "configured"

def principal_for_key(key):
    if not configured():
        return Principal("dev", "disabled", ("*",)) if auth_disabled() else Principal("", "unconfigured")
    principals = _principals()  # validate config even for missing key / legacy keys: fail closed
    _legacy_user_projects()
    if not key:
        return None
    digest = _hash(key)
    for stored, principal in principals:
        if hmac.compare_digest(digest, stored):
            return principal
    admin = os.getenv("LLM_COST_TRACKER_ADMIN_API_KEY")
    if admin and hmac.compare_digest(key, admin):
        return Principal("admin", "admin", ("*",))
    user = os.getenv("LLM_COST_TRACKER_API_KEY")
    if user and hmac.compare_digest(key, user):
        return Principal(os.getenv("LLM_COST_TRACKER_USER_ID", "default"),
                         "user", _legacy_user_projects())
    return None
