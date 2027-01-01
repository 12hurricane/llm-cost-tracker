"""DB-backed rate limiting (v0.9, expanded v0.9.3): auth failures,
admin key/write/read ops, usage ingestion and expensive queries.

State lives in the shared database (PostgreSQL in production), NOT in
process memory, so every worker/instance enforces the same limit.
Each hit is ONE atomic upsert (INSERT ... ON CONFLICT DO UPDATE ...
RETURNING) against a fixed-window bucket, so concurrent requests
cannot race past the limit: the database serialises the increment
and every caller sees a distinct count.

Subjects (client IP, admin principal) are stored only as SHA-256
hashes; no API key, hash of a key, or auth header is ever recorded.
Fixed windows: at most `limit` hits per `window` seconds per
scope+subject; the window resets on the epoch-aligned boundary and
Retry-After is the seconds until that boundary.

Fail closed: invalid limiter configuration or an unavailable
limiter backend raises instead of silently disabling limiting —
callers turn that into HTTP 503 for the protected operation.
"""
import hashlib
import os
import time

from sqlalchemy import text
from sqlalchemy.exc import OperationalError

# scope -> (max env var, default max, window env var, default window s)
_SCOPES = {
    "auth_fail": ("LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_MAX", 20,
                  "LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_WINDOW_SECONDS", 300),
    "admin_key_ops": ("LLM_COST_TRACKER_RATE_LIMIT_ADMIN_MAX", 30,
                      "LLM_COST_TRACKER_RATE_LIMIT_ADMIN_WINDOW_SECONDS", 300),
    # v0.9.3 coverage expansion. Subjects are per tenant+principal
    # (usage/query) or per admin principal+client (admin read/write),
    # so one tenant/principal cannot exhaust another's quota.
    "admin_write": ("LLM_COST_TRACKER_RATE_LIMIT_ADMIN_WRITE_MAX", 60,
                    "LLM_COST_TRACKER_RATE_LIMIT_ADMIN_WRITE_WINDOW_SECONDS", 300),
    "admin_read": ("LLM_COST_TRACKER_RATE_LIMIT_ADMIN_READ_MAX", 120,
                   "LLM_COST_TRACKER_RATE_LIMIT_ADMIN_READ_WINDOW_SECONDS", 300),
    "usage_ingest": ("LLM_COST_TRACKER_RATE_LIMIT_USAGE_INGEST_MAX", 600,
                     "LLM_COST_TRACKER_RATE_LIMIT_USAGE_INGEST_WINDOW_SECONDS", 60),
    "query": ("LLM_COST_TRACKER_RATE_LIMIT_QUERY_MAX", 300,
              "LLM_COST_TRACKER_RATE_LIMIT_QUERY_WINDOW_SECONDS", 300),
}


class RateLimitConfigError(RuntimeError):
    pass


class RateLimitUnavailable(RuntimeError):
    pass


def _positive_int(env_name, default):
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise RateLimitConfigError(f"{env_name} must be a positive integer")
    if value <= 0:
        raise RateLimitConfigError(f"{env_name} must be a positive integer")
    return value


def limits(scope):
    """(max_hits, window_seconds) for a scope, from env or defaults."""
    if scope not in _SCOPES:
        raise RateLimitConfigError(f"unknown rate-limit scope {scope!r}")
    max_env, max_default, win_env, win_default = _SCOPES[scope]
    return (_positive_int(max_env, max_default),
            _positive_int(win_env, win_default))


def trusted_proxy():
    """Only honour X-Forwarded-For when explicitly configured: an
    arbitrary client must not be able to spoof its bucket."""
    return os.getenv("LLM_COST_TRACKER_TRUSTED_PROXY", "").strip().lower() \
        in ("1", "true", "yes")


def _hit_once(sessions, scope, subject, limit, window, now):
    window_start = int(now // window) * window
    subject_hash = hashlib.sha256(subject.encode()).hexdigest()
    with sessions() as s:
        # Opportunistic cleanup of expired buckets (same transaction),
        # scoped to THIS scope only: scopes may have different window
        # durations, so this scope's cutoff must never delete another
        # scope's still-active bucket and reset its limit early. Each
        # scope cleans up its own expired buckets on its own hits.
        s.execute(text(
            "DELETE FROM rate_limit_buckets"
            " WHERE scope = :scope AND window_start < :cutoff"),
            {"scope": scope, "cutoff": window_start - window})
        count = s.execute(text(
            "INSERT INTO rate_limit_buckets (scope, subject, window_start, hits)"
            " VALUES (:scope, :subject, :ws, 1)"
            " ON CONFLICT (scope, subject, window_start)"
            " DO UPDATE SET hits = rate_limit_buckets.hits + 1"
            " RETURNING hits"),
            {"scope": scope, "subject": subject_hash,
             "ws": window_start}).scalar_one()
        s.commit()
    retry_after = max(1, int(window_start + window - now + 0.999))
    return count, retry_after


def hit(sessions, scope, subject, now=None):
    """Record one hit; return (count, limit, retry_after_seconds).
    count > limit means the caller must reject with 429. Raises
    RateLimitConfigError / RateLimitUnavailable (fail closed)."""
    limit, window = limits(scope)
    now = time.time() if now is None else now
    for attempt in range(10):  # SQLite writer-lock contention only
        try:
            count, retry_after = _hit_once(
                sessions, scope, str(subject), limit, window, now)
            return count, limit, retry_after
        except OperationalError as e:
            if "locked" not in str(e).lower() or attempt == 9:
                raise RateLimitUnavailable(
                    "rate limiter backend unavailable") from e
            time.sleep(0.02 * (attempt + 1))
        except Exception as e:
            raise RateLimitUnavailable(
                "rate limiter backend unavailable") from e
