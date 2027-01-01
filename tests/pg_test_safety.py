"""Safety guard for destructive PostgreSQL integration tests.

These tests DROP all tables. They must never run against a real
database by accident, so before any destructive SQL we require:
1. Explicit opt-in: ALLOW_DESTRUCTIVE_PG_TESTS=1
2. A PostgreSQL URL whose database name clearly marks it as a test
   database (contains 'test' as a separate token, e.g. *_test, test_*,
   *_testing) and contains no production-like token.
Unsafe configuration raises before any connection/drop is attempted.
"""
import os
import re
from urllib.parse import urlparse, unquote

OPT_IN_ENV = "ALLOW_DESTRUCTIVE_PG_TESTS"
_FORBIDDEN = {"prod", "production", "live", "main", "primary", "master",
              "real", "customer", "customers", "billing"}
_TEST_TOKENS = {"test", "tests", "testing", "testdb", "ci"}


class UnsafeTestDatabaseError(RuntimeError):
    pass


def validate_test_database_url(url, environ=None):
    """Return db name if safe; raise UnsafeTestDatabaseError otherwise."""
    environ = os.environ if environ is None else environ
    if environ.get(OPT_IN_ENV) != "1":
        raise UnsafeTestDatabaseError(
            f"Destructive PostgreSQL tests require explicit opt-in: "
            f"set {OPT_IN_ENV}=1 (only for a disposable test database).")
    if not url:
        raise UnsafeTestDatabaseError("TEST_DATABASE_URL is not set.")
    parsed = urlparse(url)
    if not parsed.scheme.startswith("postgres"):
        raise UnsafeTestDatabaseError(
            f"TEST_DATABASE_URL scheme {parsed.scheme!r} is not PostgreSQL.")
    db = unquote(parsed.path.lstrip("/")).strip()
    if not db or "/" in db:
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL must name exactly one database.")
    tokens = [t for t in re.split(r"[^a-z0-9]+", db.lower()) if t]
    bad = _FORBIDDEN.intersection(tokens)
    if bad:
        raise UnsafeTestDatabaseError(
            f"Refusing destructive tests on production-like database "
            f"{db!r} (token {sorted(bad)[0]!r}). Use a disposable *_test database.")
    if not _TEST_TOKENS.intersection(tokens):
        raise UnsafeTestDatabaseError(
            f"Refusing destructive tests on database {db!r}: name must "
            f"clearly mark it as a test database (e.g. llm_cost_tracker_test).")
    return db
