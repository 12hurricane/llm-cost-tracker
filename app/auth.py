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
import hashlib, hmac, json, os
from dataclasses import dataclass

@dataclass(frozen=True)
class Principal:
    id: str
    role: str  # user | admin | disabled | unconfigured
    projects: tuple = ()
    def can_project(self, project_id):
        return self.role in ("admin", "disabled") or "*" in self.projects or project_id in self.projects
    def can_user(self, user_id):
        return self.role in ("admin", "disabled") or user_id == self.id

def _hash(key): return hashlib.sha256(key.encode()).hexdigest()

def _principals():
    raw = os.getenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
    out = []
    if raw:
        for e in json.loads(raw):
            out.append((e["key_sha256"].lower(), Principal(
                str(e["id"]), e.get("role", "user"), tuple(e.get("projects", [])))))
    return out

def configured():
    return bool(os.getenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
                or os.getenv("LLM_COST_TRACKER_API_KEY")
                or os.getenv("LLM_COST_TRACKER_ADMIN_API_KEY"))

def principal_for_key(key):
    if not configured():
        disabled = os.getenv("LLM_COST_TRACKER_AUTH_DISABLED", "").strip().lower() in ("1", "true", "yes")
        return Principal("dev", "disabled", ("*",)) if disabled else Principal("", "unconfigured")
    if not key:
        return None
    digest = _hash(key)
    for stored, principal in _principals():
        if hmac.compare_digest(digest, stored):
            return principal
    admin = os.getenv("LLM_COST_TRACKER_ADMIN_API_KEY")
    if admin and hmac.compare_digest(key, admin):
        return Principal("admin", "admin", ("*",))
    user = os.getenv("LLM_COST_TRACKER_API_KEY")
    if user and hmac.compare_digest(key, user):
        projects = tuple(p.strip() for p in os.getenv(
            "LLM_COST_TRACKER_USER_PROJECTS", "default").split(",") if p.strip())
        return Principal(os.getenv("LLM_COST_TRACKER_USER_ID", "default"), "user", projects)
    return None
