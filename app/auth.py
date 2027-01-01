"""Tenant authorization: API key -> principal -> project membership.

Principals are configured (hashed keys only) via
LLM_COST_TRACKER_PRINCIPALS_JSON, e.g.
[{"id":"alice","role":"user","tenant_id":"acme","projects":["hr-rag"],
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
    role: str  # user | admin | unconfigured (no credentials configured)
    projects: tuple = ()
    # Tenant namespace (v0.5): a user belongs to exactly one tenant and
    # can only ever touch that tenant's rows, even if another tenant
    # reuses the same project_id/user_id. Admin is global ("*").
    # Principals without tenant_id default to the "default" tenant
    # (pre-v0.5 configs / migrated rows).
    tenant_id: str = "default"
    def can_tenant(self, tenant_id):
        # Normalise before comparing, and a user whose stored tenant is
        # "*" (e.g. a pre-fix " * " row) never matches any tenant:
        # wildcard is admin-role only, never a tenant name.
        if self.role == "admin":
            return True
        own = self.tenant_id.strip() if isinstance(self.tenant_id, str) else ""
        return bool(own) and own != "*" and isinstance(tenant_id, str) \
            and tenant_id.strip() == own
    def can_project(self, project_id):
        # Global access is a property of the admin role only, never of
        # a "*" entry in a user principal's project list — wildcard
        # membership for users is rejected at config load, and ignored
        # here as defence in depth. There is no unauthenticated bypass.
        if self.role == "admin":
            return True
        if not isinstance(project_id, str):
            return False
        pid = project_id.strip()
        return pid != "*" and pid in {x.strip() for x in self.projects
                                       if isinstance(x, str)}
    def can_user(self, user_id):
        if self.role == "admin":
            return True
        return isinstance(user_id, str) and isinstance(self.id, str) \
            and user_id.strip() == self.id.strip() and bool(self.id.strip())

def _hash(key): return hashlib.sha256(key.encode()).hexdigest()

# Safe identity format for principal/tenant/project ids. These values
# are stored verbatim in audit rows and returned by admin endpoints,
# so they must never be able to carry a credential or header value.
# A character allowlist alone is NOT enough: a raw URL-safe secret
# (secrets.token_urlsafe(32) = 43 chars of [A-Za-z0-9_-]) passes it.
# Policy, therefore: max 64 chars; no spaces/colons/slashes or other
# header punctuation; no embedded credential markers (lct_, bearer,
# authorization) anywhere in the value; no 32+ hex run (hash/key
# material embedded in a longer string); and no long opaque
# high-entropy value (token-shaped: >=24 chars, many distinct chars,
# mixed character classes, few vowels — unlike word-like ids, emails,
# UUIDs or long hyphenated names, which stay valid). This is a
# bounded identifier policy, not generic secret detection: a short
# low-entropy secret is indistinguishable from an identifier.
# A single "*" is allowed only where the caller explicitly permits
# wildcard (admin scope); it is never a valid named identity.
IDENTITY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@+-]{0,63}$")
def _token_shaped(v):
    low = v.lower()
    if "lct_" in low or "bearer" in low or "authorization" in low:
        return True
    if re.search(r"[0-9a-f]{32,}", low):
        return True
    if len(v) < 24:
        return False
    letters = [c for c in v if c.isalpha()]
    vowels = (sum(c.lower() in "aeiou" for c in letters) / len(letters)
              if letters else 0)
    classes = sum(bool(re.search(p, v)) for p in
                  (r"[a-z]", r"[A-Z]", r"[0-9]"))
    distinct = len(set(v))
    if classes >= 3 and distinct >= 16 and vowels < 0.30:
        return True
    # Long opaque value even without mixed case (e.g. lower+digit).
    return len(v) >= 32 and distinct >= 20 and vowels < 0.25
def valid_identity(value, allow_wildcard=False):
    if not isinstance(value, str):
        return False
    v = value.strip()
    if allow_wildcard and v == "*":
        return True
    return bool(IDENTITY_RE.match(v)) and not _token_shaped(v)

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
        if not isinstance(e, dict) or set(e) - {"id", "role", "projects", "key_sha256", "tenant_id"}:
            raise AuthConfigError("each principal must be an object with id/role/projects/key_sha256[/tenant_id] only")
        pid, role = e.get("id"), e.get("role")
        projects, digest = e.get("projects"), e.get("key_sha256")
        if not isinstance(pid, str) or not pid.strip():
            raise AuthConfigError("principal id must be a non-empty string")
        pid = pid.strip()  # normalise BEFORE duplicate/wildcard checks
        if not valid_identity(pid):
            raise AuthConfigError("principal id must be a safe identifier "
                                  "(letters/digits/._@+-, max 64 chars)")
        if role not in ("user", "admin"):
            raise AuthConfigError(f"principal {pid!r} has invalid role; must be 'user' or 'admin'")
        if (not isinstance(projects, list)
                or any(not isinstance(x, str) or not x.strip() for x in projects)):
            raise AuthConfigError(f"principal {pid!r} projects must be a list of unique non-empty strings")
        projects = [x.strip() for x in projects]  # " * " -> "*" before checks
        if any(not valid_identity(x, allow_wildcard=True) for x in projects):
            raise AuthConfigError(f"principal {pid!r} projects must be safe identifiers")
        if len(set(projects)) != len(projects):
            raise AuthConfigError(f"principal {pid!r} projects must be a list of unique non-empty strings")
        tenant = e.get("tenant_id", "default")
        if not isinstance(tenant, str) or not tenant.strip():
            raise AuthConfigError(f"principal {pid!r} tenant_id must be a non-empty string")
        tenant = tenant.strip()  # " * " -> "*" before wildcard checks
        if not valid_identity(tenant, allow_wildcard=True):
            raise AuthConfigError(f"principal {pid!r} tenant_id must be a safe identifier")
        if role == "user" and tenant == "*":
            raise AuthConfigError(
                f"principal {pid!r} is a user: wildcard tenant '*' is not "
                "allowed; global access is admin-only")
        if role == "admin" and "tenant_id" in e and tenant != "*":
            raise AuthConfigError(
                f"principal {pid!r} is an admin: admins are global, so "
                "tenant_id must be '*' or omitted (tenant-scoped admin "
                "is not supported; a named tenant would be ignored)")
        if role == "admin" and projects not in ([], ["*"]):
            raise AuthConfigError(
                f"principal {pid!r} is an admin: admins are global, so "
                "projects must be [] or ['*'] (project-scoped admin is "
                "not supported; explicit projects would be ignored)")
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
        out.append((digest, Principal(pid, role, tuple(projects),
                                      "*" if role == "admin" else tenant)))
    return out

def configured():
    return bool(os.getenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
                or os.getenv("LLM_COST_TRACKER_API_KEY")
                or os.getenv("LLM_COST_TRACKER_ADMIN_API_KEY"))

def _legacy_tenant():
    tenant = os.getenv("LLM_COST_TRACKER_TENANT_ID", "default").strip()
    if not tenant or tenant == "*" or not valid_identity(tenant):
        raise AuthConfigError(
            "LLM_COST_TRACKER_TENANT_ID must be a named tenant with a "
            "safe identifier format; wildcard '*' would grant the "
            "legacy user key global access")
    return tenant

def _legacy_user_id():
    uid = os.getenv("LLM_COST_TRACKER_USER_ID", "default").strip()
    if not uid or not valid_identity(uid):
        raise AuthConfigError("LLM_COST_TRACKER_USER_ID must be a safe identifier")
    return uid

def _legacy_user_projects():
    projects = tuple(p.strip() for p in os.getenv(
        "LLM_COST_TRACKER_USER_PROJECTS", "default").split(",") if p.strip())
    if "*" in projects or any(not valid_identity(p) for p in projects):
        raise AuthConfigError(
            "LLM_COST_TRACKER_USER_PROJECTS must list explicit projects "
            "with safe identifier formats; wildcard '*' would grant the "
            "legacy user key global access")
    return projects

def _validate_credential_uniqueness(principals):
    """Reject any credential configured for more than one identity.

    In particular identical legacy user/admin keys must never resolve
    to admin merely because the admin comparison runs first. A legacy
    key also may not reuse a principal key. Fail closed (503 via
    AuthConfigError) without leaking key material."""
    user = os.getenv("LLM_COST_TRACKER_API_KEY")
    admin = os.getenv("LLM_COST_TRACKER_ADMIN_API_KEY")
    if user and admin and hmac.compare_digest(user, admin):
        raise AuthConfigError(
            "legacy user and admin API keys must be different; "
            "identical credentials would collapse user/admin separation")
    principal_hashes = {digest for digest, _ in principals}
    for label, key in (("user", user), ("admin", admin)):
        if key and _hash(key) in principal_hashes:
            raise AuthConfigError(
                f"legacy {label} API key duplicates a configured "
                "principal key; each credential must map to one identity")

def validate_auth_config():
    """Validate auth configuration; return the mode or raise
    AuthConfigError. Used at startup and by the readiness endpoint so
    invalid config is detected before protected traffic is served.
    Error messages never contain keys or hashes."""
    if not configured():
        raise AuthConfigError(
            "API auth is not configured: set principals/API keys "
            "(local development uses an ordinary user API key with "
            "explicit project membership; there is no auth bypass)")
    _validate_credential_uniqueness(_principals())
    _legacy_user_projects()  # legacy user key must not be wildcard-scoped
    _legacy_tenant(); _legacy_user_id()
    return "configured"

def principal_for_key(key):
    if not configured():
        return Principal("", "unconfigured")
    principals = _principals()  # validate config even for missing key / legacy keys: fail closed
    _validate_credential_uniqueness(principals)
    _legacy_user_projects(); _legacy_tenant(); _legacy_user_id()
    if not key:
        return None
    digest = _hash(key)
    for stored, principal in principals:
        if hmac.compare_digest(digest, stored):
            return principal
    admin = os.getenv("LLM_COST_TRACKER_ADMIN_API_KEY")
    if admin and hmac.compare_digest(key, admin):
        return Principal("admin", "admin", ("*",), "*")
    user = os.getenv("LLM_COST_TRACKER_API_KEY")
    if user and hmac.compare_digest(key, user):
        return Principal(_legacy_user_id(), "user",
                         _legacy_user_projects(), _legacy_tenant())
    return None
