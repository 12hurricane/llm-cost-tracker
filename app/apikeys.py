"""API-key lifecycle (v0.6): create/list/revoke/rotate/expire.

Secrets are 256-bit random (secrets.token_urlsafe(32)); for such
high-entropy values a plain SHA-256 hash is appropriate (unlike
passwords, they cannot be brute-forced/dictionaried), and lookup by
the public key_id + hmac.compare_digest avoids timing oracles.
Revocation/rotation are single conditional UPDATEs, so concurrent
operations cannot both succeed and a revoked key fails on the very
next request (no auth cache)."""
import hashlib, hmac, json, os, re, secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update
from sqlalchemy.exc import OperationalError
import time

from .auth import Principal, valid_identity
from .store import (AUDIT_GENESIS_HASH, ApiKey, ApiKeyAuditEvent,
                    AuditChainHead, audit_event_hash)

PREFIX = "lct_"

class ApiKeyNotFound(LookupError): pass
class ApiKeyConflict(RuntimeError): pass

def _now(): return datetime.now(timezone.utc)
def _aware(dt):
    return dt if dt is None or dt.tzinfo else dt.replace(tzinfo=timezone.utc)
def _hash(secret): return hashlib.sha256(secret.encode()).hexdigest()

# v0.9.4: DB admin keys are global root credentials, so they are
# short-lived by construction. Creation/rotation always sets an
# expiry (default 30 days) and rejects anything beyond the cap
# (default 90 days). Existing pre-v0.9.4 admin keys are NOT
# silently invalidated: they keep working until revoked/expired,
# but rotating one reissues it under the cap. Env-configured admin
# credentials are the documented break-glass recovery path and are
# unaffected (operator-controlled, removed after recovery).
def _admin_expiry_policy():
    try:
        default = int(os.getenv(
            "LLM_COST_TRACKER_ADMIN_KEY_DEFAULT_DAYS", "30"))
        maximum = int(os.getenv(
            "LLM_COST_TRACKER_ADMIN_KEY_MAX_DAYS", "90"))
    except ValueError:
        raise ValueError("admin key expiry policy must be whole days")
    if default < 1 or maximum < 1 or default > maximum:
        raise ValueError(
            "admin key expiry policy invalid: require "
            "1 <= default days <= max days")
    return default, maximum

def _admin_expires_at(expires_at):
    default, maximum = _admin_expiry_policy()
    now = _now()
    if expires_at is None:
        return now + timedelta(days=default)
    expires_at = _aware(expires_at)
    if expires_at > now + timedelta(days=maximum):
        raise ValueError(
            f"admin keys expire within {maximum} days at most; "
            "rotate instead of issuing a long-lived root key")
    return expires_at

def _validate(tenant_id, principal_id, role, projects, expires_at):
    if role not in ("user", "admin"):
        raise ValueError("role must be 'user' or 'admin'")
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id must be a non-empty string")
    if not isinstance(principal_id, str) or not principal_id.strip():
        raise ValueError("principal_id must be a non-empty string")
    # Normalise every identifier BEFORE any wildcard/duplicate check:
    # " * " must be seen as "*", never stored as a wildcard tenant.
    tenant_id, principal_id = tenant_id.strip(), principal_id.strip()
    projects = list(projects or [])
    if any(not isinstance(x, str) or not x.strip() for x in projects):
        raise ValueError("projects must be unique non-empty strings")
    projects = [x.strip() for x in projects]
    if len(set(projects)) != len(projects):
        raise ValueError("projects must be unique non-empty strings")
    # Identity fields are stored verbatim (incl. audit rows): only a
    # safe identifier format may enter, so a header/credential value
    # such as "Authorization: Basic ..." can never be persisted.
    if not valid_identity(tenant_id, allow_wildcard=True):
        raise ValueError("tenant_id must be a safe identifier "
                         "(letters/digits/._@+-, max 64 chars)")
    if not valid_identity(principal_id):
        raise ValueError("principal_id must be a safe identifier "
                         "(letters/digits/._@+-, max 64 chars)")
    if any(not valid_identity(x, allow_wildcard=True) for x in projects):
        raise ValueError("projects must be safe identifiers "
                         "(letters/digits/._@+-, max 64 chars)")
    if role == "user":
        if tenant_id == "*":
            raise ValueError("user keys cannot have wildcard tenant '*'")
        if "*" in projects:
            raise ValueError("user keys cannot have wildcard project '*'; list explicit projects")
    else:
        # Admin keys are GLOBAL by design (there is no tenant-scoped
        # admin). Reject a named tenant / explicit project list rather
        # than silently ignoring restrictions the creator may believe
        # apply: global scope must be stated explicitly.
        if tenant_id != "*":
            raise ValueError(
                "admin keys are global: tenant_id must be '*' "
                "(tenant-scoped admin keys are not supported)")
        if projects not in ([], ["*"]):
            raise ValueError(
                "admin keys are global: projects must be [] or ['*'] "
                "(project-scoped admin keys are not supported)")
        projects = ["*"]
    if expires_at is not None:
        expires_at = _aware(expires_at)
        if expires_at <= _now():
            raise ValueError("expires_at must be in the future")
    if role == "admin":
        expires_at = _admin_expires_at(expires_at)
    return tenant_id, principal_id, projects, expires_at

_AUDIT_EVENT_TYPES = ("created", "revoked", "rotated",
                      "auth_succeeded", "auth_failed")
# Strict per-event metadata allowlist. Key-name filtering is NOT
# enough: a secret can hide under a harmless name ({"reason":
# "lct_..."}), so only these fields, with these value shapes, may
# ever enter the append-only trail. "key_id" values must be the
# public 16-hex id; "reason" must be one of the fixed enums below.
# Anything else — unknown fields, nested objects, wrong types,
# secret/hash/header-shaped values — is rejected outright, never
# truncated or partially sanitised.
# Every key_id value returned or stored in audit metadata must be
# EXACTLY the generated public format (secrets.token_hex(8) = 16
# lowercase hex chars). Arbitrary strings such as "secretvalue" or a
# 32-char URL-safe token are not proven public ids: a historical or
# corrupted row carrying one is withheld, never echoed.
_KEY_ID_RE = re.compile(r"[0-9a-f]{16}")  # always fullmatch()

def _safe_key_id(value):
    # No stripping/normalisation: only the exact generated
    # representation is accepted, so a whitespace-padded historical
    # value (" 0123456789abcdef ") is withheld, not echoed cleaned.
    return value if isinstance(value, str) \
        and _KEY_ID_RE.fullmatch(value) else "[withheld]"
_AUTH_FAIL_REASONS = ("wrong_secret", "revoked", "expired",
                      "invalid_role", "invalid_scope")
_DETAIL_SCHEMA = {
    "created": {"rotated_from": "key_id"},      # optional
    "revoked": {},
    "rotated": {"rotated_to": "key_id"},        # required
    "auth_succeeded": {},
    "auth_failed": {"reason": "reason"},        # required
}
_DETAIL_REQUIRED = {"rotated": ("rotated_to",),
                    "auth_failed": ("reason",)}

def _validate_detail(event_type, detail):
    """Return the validated detail dict or raise ValueError."""
    if detail is None:
        detail = {}
    if not isinstance(detail, dict):
        raise ValueError("audit detail must be an object")
    schema = _DETAIL_SCHEMA[event_type]
    for k, v in detail.items():
        if k not in schema:
            raise ValueError(
                f"audit detail must not contain {k!r}: "
                f"not allowed for {event_type} events")
        if not isinstance(v, str):
            raise ValueError(f"audit detail {k!r} must be a string")
        if schema[k] == "key_id" and not _KEY_ID_RE.fullmatch(v):
            raise ValueError(
                f"audit detail {k!r} must be a public key_id")
        if schema[k] == "reason" and v not in _AUTH_FAIL_REASONS:
            raise ValueError(
                f"audit detail {k!r} must be a known failure reason")
    for k in _DETAIL_REQUIRED.get(event_type, ()):
        if k not in detail:
            raise ValueError(
                f"audit detail for {event_type} requires {k!r}")
    return dict(detail)

def _reject_secret_shaped(name, value, allow_wildcard=False):
    """Identity fields (actor/tenant/principal) are stored verbatim,
    so only the safe identifier format may enter the audit trail:
    header-shaped values ("Authorization: Basic ...", "Bearer ..."),
    credentials and hashes all fail the format check."""
    if not valid_identity(value, allow_wildcard=allow_wildcard):
        raise ValueError(f"audit {name} must be a safe identifier")

def _audit(s, event_type, row, actor_id, detail=None):
    """Append one audit event in the caller's transaction (v0.8).
    Detail is allowlisted metadata only — never the secret, its
    hash, or an authorization header, under any field name."""
    if event_type not in _AUDIT_EVENT_TYPES:
        raise ValueError(f"unknown audit event_type {event_type!r}")
    if row.role not in ("user", "admin"):
        raise ValueError("audit row role must be 'user' or 'admin'")
    actor = actor_id.strip() if isinstance(actor_id, str) else ""
    detail = _validate_detail(event_type, detail)
    _reject_secret_shaped("actor_id", actor or "admin")
    # New keys are validated at creation, so row identities are safe.
    # A pre-validation row could still carry an unsafe value: never
    # copy it into the trail (store "[withheld]"), but do not block
    # revocation/auth-failure auditing for such a row.
    def stored(value, allow_wildcard=False):
        v = value.strip() if isinstance(value, str) else ""
        return v if valid_identity(v, allow_wildcard=allow_wildcard) \
            else "[withheld]"
    # v0.9.5 hash chain: lock the singleton head row BEFORE assigning
    # the sequence, in the caller's transaction — concurrent appends
    # serialise on PostgreSQL (row lock) / SQLite (write lock +
    # bounded retry), so the chain can never fork or reuse a
    # sequence, and a rollback (e.g. audit insert failure) rolls the
    # head advance back with the recorded operation.
    head = s.scalar(select(AuditChainHead).where(AuditChainHead.id == 1)
                    .with_for_update()
                    .execution_options(populate_existing=True))
    if head is None:
        if s.scalar(select(ApiKeyAuditEvent.id).limit(1)) is not None:
            raise RuntimeError(
                "audit chain head missing but events exist; "
                "refusing to append (possible tampering)")
        head = AuditChainHead(id=1, last_sequence=0,
                              last_hash=AUDIT_GENESIS_HASH)
        s.add(head); s.flush()
    fields = dict(
        event_type=event_type,
        key_id=_safe_key_id(row.key_id),
        tenant_id=stored(row.tenant_id, allow_wildcard=True),
        principal_id=stored(row.principal_id), role=row.role,
        actor_id=actor or "admin", detail=json.dumps(detail),
        created_at=_now())
    sequence, prev_hash = head.last_sequence + 1, head.last_hash
    digest = audit_event_hash(
        sequence, prev_hash, fields["event_type"], fields["key_id"],
        fields["tenant_id"], fields["principal_id"], fields["role"],
        fields["actor_id"], detail, fields["created_at"])
    s.add(ApiKeyAuditEvent(sequence=sequence, prev_hash=prev_hash,
                           event_hash=digest, **fields))
    head.last_sequence, head.last_hash = sequence, digest
    s.flush()  # surface insert failures inside the caller's txn/savepoint


def _safe_meta_identity(value, allow_wildcard=False):
    """Historical rows predate identity validation: never return a
    stored token/header/hash-shaped identity from key metadata
    (same policy as the audit read path). Valid values unchanged."""
    return value if isinstance(value, str) and \
        valid_identity(value, allow_wildcard=allow_wildcard) \
        else "[withheld]"

def _meta(row):
    try:
        projects = json.loads(row.projects or "[]")
    except Exception:
        projects = []
    if not isinstance(projects, list):
        projects = []
    return {"key_id": _safe_key_id(row.key_id),
            "tenant_id": _safe_meta_identity(row.tenant_id, True),
            "principal_id": _safe_meta_identity(row.principal_id),
            "role": row.role,
            "projects": [_safe_meta_identity(x, True) for x in projects],
            "created_at": _aware(row.created_at).isoformat() if row.created_at else None,
            "expires_at": _aware(row.expires_at).isoformat() if row.expires_at else None,
            "revoked_at": _aware(row.revoked_at).isoformat() if row.revoked_at else None,
            "last_used_at": _aware(row.last_used_at).isoformat() if row.last_used_at else None,
            "created_by": _safe_meta_identity(row.created_by),
            "scope": "global" if row.role == "admin" else "tenant",
            "active": row.revoked_at is None and (row.expires_at is None or _aware(row.expires_at) > _now())}

def _new_row(tenant_id, principal_id, role, projects, expires_at, created_by):
    created_by = created_by.strip() if isinstance(created_by, str) else ""
    if not valid_identity(created_by or "admin"):
        raise ValueError("created_by must be a safe identifier")
    key_id = secrets.token_hex(8)
    secret = secrets.token_urlsafe(32)
    row = ApiKey(key_id=key_id, key_hash=_hash(secret), tenant_id=tenant_id,
                 principal_id=principal_id, role=role,
                 projects=json.dumps(projects), expires_at=expires_at,
                 created_by=created_by or "admin")
    return row, f"{PREFIX}{key_id}.{secret}"

def _create_api_key_once(sessions, tenant_id, principal_id, role="user",
                         projects=(), expires_at=None, created_by="admin"):
    tenant_id, principal_id, projects, expires_at = _validate(
        tenant_id, principal_id, role, projects, expires_at)
    row, plaintext = _new_row(tenant_id, principal_id, role, projects,
                              expires_at, created_by)
    with sessions() as s:
        s.add(row)
        _audit(s, "created", row, created_by)
        s.commit(); s.refresh(row)
        out = _meta(row)
    out["api_key"] = plaintext  # shown exactly once, never stored
    return out

def list_api_keys(sessions, tenant_id=None):
    with sessions() as s:
        q = select(ApiKey).order_by(ApiKey.id)
        if tenant_id and tenant_id.strip():
            q = q.where(ApiKey.tenant_id == tenant_id.strip())
        return [_meta(r) for r in s.scalars(q)]

def _revoke_once(sessions, key_id, actor_id="admin"):
    """Idempotent: revoking an already-revoked key returns its metadata
    (and records no second audit event — only the transition does)."""
    with sessions() as s:
        row = s.scalar(select(ApiKey).where(ApiKey.key_id == key_id))
        if row is None: raise ApiKeyNotFound(key_id)
        claimed = s.execute(update(ApiKey).where(
            ApiKey.key_id == key_id, ApiKey.revoked_at.is_(None))
            .values(revoked_at=_now())).rowcount
        if claimed == 1:
            _audit(s, "revoked", row, actor_id)
        s.commit(); s.refresh(row)
        return _meta(row)

def _rotate_once(sessions, key_id, created_by="admin"):
    """Atomically revoke old + issue replacement (same tenant/principal/
    role/projects/expiry). The conditional UPDATE is the claim: a
    concurrent rotation/revocation makes rowcount 0 -> conflict, and
    any failure rolls the revocation back. No overlap window."""
    with sessions() as s:
        old = s.scalar(select(ApiKey).where(ApiKey.key_id == key_id))
        if old is None: raise ApiKeyNotFound(key_id)
        if old.expires_at is not None and _aware(old.expires_at) <= _now():
            raise ApiKeyConflict("cannot rotate an expired key; create a new key")
        claimed = s.execute(update(ApiKey).where(
            ApiKey.key_id == key_id, ApiKey.revoked_at.is_(None))
            .values(revoked_at=_now())).rowcount
        if claimed != 1:
            s.rollback()
            raise ApiKeyConflict("key is already revoked (or was just rotated/revoked)")
        # Pre-v0.6.1 admin rows may carry a named tenant/projects that
        # were never enforced; rotation reissues them as explicit
        # global instead of perpetuating the misleading scope.
        tenant = "*" if old.role == "admin" else old.tenant_id
        projects = ["*"] if old.role == "admin" else json.loads(old.projects or "[]")
        # Role/scope are copied from the stored row only — rotation
        # can never escalate a user key to admin or widen scope.
        # Admin rotation starts a fresh capped lifetime (legacy
        # no-expiry/long-lived admin keys come under the cap);
        # user rotation preserves the original expiry.
        new_expiry = None if old.role == "admin" \
            else _aware(old.expires_at)
        try:  # never perpetuate a pre-fix wildcard user row
            tenant, principal_id, projects, new_expiry = _validate(
                tenant, old.principal_id, old.role, projects, new_expiry)
        except ValueError as e:
            s.rollback()
            raise ApiKeyConflict(f"cannot rotate key with invalid scope: {e}")
        row, plaintext = _new_row(tenant, principal_id, old.role, projects,
                                  new_expiry, created_by)
        s.add(row)
        _audit(s, "rotated", old, created_by, {"rotated_to": row.key_id})
        # rotated_from is optional and must be exact-format; a
        # pre-existing nonconforming id is omitted rather than
        # recorded (the rotated event on the old row keeps the chain).
        _audit(s, "created", row, created_by,
               {"rotated_from": key_id} if _KEY_ID_RE.fullmatch(key_id) else {})
        s.commit(); s.refresh(row)
        out = _meta(row)
    out["api_key"] = plaintext
    out["rotated_from"] = key_id if _KEY_ID_RE.fullmatch(key_id) \
        else "[withheld]"
    return out

def has_active_api_key(sessions):
    with sessions() as s:
        rows = s.scalars(select(ApiKey).where(ApiKey.revoked_at.is_(None))).all()
        return any(r.expires_at is None or _aware(r.expires_at) > _now() for r in rows)

def _audit_auth(s, row, event_type, reason=None):
    """Sampled auth audit (v0.8): at most one event per key+type per
    60s, so unauthenticated traffic cannot flood the trail, and only
    for a KNOWN key_id (unknown/malformed ids record nothing).
    Best-effort: an audit write failure never changes the auth
    outcome. Caller commits. v0.8.2: the write runs in a SAVEPOINT
    so its failure rolls back only the audit row, not the caller's
    pending writes (e.g. the throttled last_used_at update)."""
    try:
        last = s.scalar(select(ApiKeyAuditEvent.created_at).where(
            ApiKeyAuditEvent.key_id == row.key_id,
            ApiKeyAuditEvent.event_type == event_type)
            .order_by(ApiKeyAuditEvent.id.desc()).limit(1))
        if last is not None and (_now() - _aware(last)).total_seconds() <= 60:
            return
        with s.begin_nested():
            _audit(s, event_type, row,
                   row.principal_id if event_type == "auth_succeeded"
                   else "unauthenticated",
                   {"reason": reason} if reason else {})
            s.flush()
    except Exception:
        pass  # savepoint already rolled the audit row back


def principal_for_db_key(sessions, presented):
    """Principal for a presented DB key, None if it is not a DB key at
    all (caller falls back to env keys), False if it looks like a DB
    key but is unknown/revoked/expired/wrong-secret (fail, no fallback)."""
    if not presented or not presented.startswith(PREFIX):
        return None
    key_id, dot, secret = presented[len(PREFIX):].partition(".")
    if not dot or not key_id or not secret:
        return False
    with sessions() as s:
        row = s.scalar(select(ApiKey).where(ApiKey.key_id == key_id))
        if row is None:
            return False  # unknown key_id: nothing to audit against
        def fail(reason):
            _audit_auth(s, row, "auth_failed", reason)
            try: s.commit()
            except Exception: s.rollback()
            return False
        if not hmac.compare_digest(_hash(secret), row.key_hash):
            return fail("wrong_secret")
        if row.revoked_at is not None:
            return fail("revoked")
        if row.expires_at is not None and _aware(row.expires_at) <= _now():
            return fail("expired")
        if row.role not in ("user", "admin"):  # defence in depth vs CHECK
            return fail("invalid_role")
        # Defence in depth vs pre-fix rows: normalise stored ids and
        # fail closed if a user row carries a wildcard tenant/project.
        tenant = row.tenant_id.strip() if isinstance(row.tenant_id, str) else ""
        projects = tuple(x.strip() for x in json.loads(row.projects or "[]")
                         if isinstance(x, str) and x.strip())
        principal_id = row.principal_id.strip() \
            if isinstance(row.principal_id, str) else ""
        if not principal_id or not valid_identity(principal_id) \
                or not valid_identity(tenant, allow_wildcard=True) \
                or any(not valid_identity(x, allow_wildcard=True)
                       for x in projects):
            return fail("invalid_scope")
        if row.role == "user" and (not tenant or tenant == "*" or "*" in projects):
            return fail("invalid_scope")
        now = _now()
        if row.last_used_at is None or (now - _aware(row.last_used_at)).total_seconds() > 60:
            # Sampled success audit rides the throttled last_used
            # write: at most one auth_succeeded per key per minute.
            s.execute(update(ApiKey).where(ApiKey.id == row.id)
                      .values(last_used_at=now))
            _audit_auth(s, row, "auth_succeeded")
            try: s.commit()
            except Exception: s.rollback()
        return Principal(principal_id, row.role, projects,
                         "*" if row.role == "admin" else tenant)


def _retry_locked(fn):
    """SQLite serialises writers; a concurrent claim may surface as
    'database is locked' instead of rowcount 0. Bounded retry lets the
    conditional UPDATE decide the winner deterministically."""
    for attempt in range(10):
        try:
            return fn()
        except OperationalError as e:
            if "locked" not in str(e).lower() or attempt == 9:
                raise
            time.sleep(0.02 * (attempt + 1))

def _emergency_revoke_admins_once(sessions, actor_id="admin"):
    """Revoke every active DB admin key in one transaction, auditing
    each transition. Env break-glass credentials are untouched, so
    documented recovery (env admin -> create fresh capped DB admin
    -> remove env credential) still works. Conditional UPDATEs mean
    concurrent emergency calls/rotations claim each key once."""
    with sessions() as s:
        rows = s.scalars(select(ApiKey).where(
            ApiKey.role == "admin",
            ApiKey.revoked_at.is_(None))).all()
        revoked = []
        for row in rows:
            claimed = s.execute(update(ApiKey).where(
                ApiKey.id == row.id, ApiKey.revoked_at.is_(None))
                .values(revoked_at=_now())).rowcount
            if claimed == 1:
                _audit(s, "revoked", row, actor_id)
                revoked.append(_safe_key_id(row.key_id))
        s.commit()
        return {"revoked_admin_keys": len(revoked),
                "key_ids": revoked}

def emergency_revoke_admin_keys(sessions, actor_id="admin"):
    return _retry_locked(
        lambda: _emergency_revoke_admins_once(sessions, actor_id))

def create_api_key(sessions, tenant_id, principal_id, role="user",
                   projects=(), expires_at=None, created_by="admin"):
    # Bounded retry on SQLite writer-lock contention (chain head):
    # a fresh row/secret is generated per attempt, and a failed
    # attempt committed nothing, so retry cannot duplicate a key.
    return _retry_locked(lambda: _create_api_key_once(
        sessions, tenant_id, principal_id, role, projects,
        expires_at, created_by))


def verify_audit_chain(sessions):
    """Recompute the whole chain and compare against the head pin.

    Detects modified, deleted, reordered and inserted events and
    truncation (head mismatch). LIMIT: an operator who rewrites
    every event AND the head can forge a self-consistent chain —
    anchor `head_hash` outside the DB to detect that (README)."""
    with sessions() as s:
        rows = s.scalars(select(ApiKeyAuditEvent)
                         .order_by(ApiKeyAuditEvent.sequence)).all()
        head = s.get(AuditChainHead, 1)
        prev, expect = AUDIT_GENESIS_HASH, 1
        error = None
        for e in rows:
            if e.sequence != expect:
                error = (f"sequence gap/reorder at {e.sequence}, "
                         f"expected {expect}")
                break
            if e.prev_hash != prev:
                error = f"prev_hash mismatch at sequence {e.sequence}"
                break
            digest = audit_event_hash(
                e.sequence, e.prev_hash, e.event_type, e.key_id,
                e.tenant_id, e.principal_id, e.role, e.actor_id,
                e.detail, e.created_at)
            if digest != e.event_hash:
                error = f"event_hash mismatch at sequence {e.sequence}"
                break
            prev, expect = digest, expect + 1
        tip_seq = expect - 1
        if error is None:
            if head is None:
                if rows:
                    error = "audit chain head missing but events exist"
            elif head.last_sequence != tip_seq or head.last_hash != prev:
                error = ("audit chain head mismatch: head pins "
                         f"sequence {head.last_sequence}, events tip "
                         f"at {tip_seq} (possible truncation)")
        return {"valid": error is None, "events": len(rows),
                "last_sequence": tip_seq, "head_hash": prev,
                "error": error}


def list_audit_events(sessions, tenant_id=None, key_id=None,
                      event_type=None, limit=100):
    """Newest first, metadata only (detail never holds secrets)."""
    if event_type and event_type.strip() \
            and event_type.strip() not in _AUDIT_EVENT_TYPES:
        raise ValueError(f"unknown audit event_type {event_type!r}")
    limit = max(1, min(int(limit or 100), 500))
    with sessions() as s:
        q = select(ApiKeyAuditEvent).order_by(ApiKeyAuditEvent.id.desc())
        if tenant_id and tenant_id.strip():
            q = q.where(ApiKeyAuditEvent.tenant_id == tenant_id.strip())
        if key_id and key_id.strip():
            q = q.where(ApiKeyAuditEvent.key_id == key_id.strip())
        if event_type and event_type.strip():
            q = q.where(ApiKeyAuditEvent.event_type == event_type.strip())
        def safe_detail(e):
            # Defence in depth for rows written before the allowlist:
            # never return stored metadata that fails today's schema.
            try:
                return _validate_detail(
                    e.event_type, json.loads(e.detail or "{}"))
            except Exception:
                return {}
        def safe_identity(value, allow_wildcard=False):
            # Rows written before identity validation must not return
            # a stored header/credential-shaped value either.
            v = value.strip() if isinstance(value, str) else ""
            return v if valid_identity(v, allow_wildcard=allow_wildcard) \
                else "[withheld]"
        return [{"id": e.id, "sequence": e.sequence,
                 "prev_hash": e.prev_hash, "event_hash": e.event_hash,
                 "event_type": e.event_type,
                 "key_id": _safe_key_id(e.key_id),
                 "tenant_id": safe_identity(e.tenant_id, allow_wildcard=True),
                 "principal_id": safe_identity(e.principal_id),
                 "role": e.role, "actor_id": safe_identity(e.actor_id),
                 "detail": safe_detail(e),
                 "created_at": _aware(e.created_at).isoformat()
                 if e.created_at else None}
                for e in s.scalars(q.limit(limit))]


def revoke_api_key(sessions, key_id, actor_id="admin"):
    return _retry_locked(lambda: _revoke_once(sessions, key_id, actor_id))

def rotate_api_key(sessions, key_id, created_by="admin"):
    return _retry_locked(lambda: _rotate_once(sessions, key_id, created_by))
