"""Safety guard for destructive PostgreSQL integration tests.

These tests DROP all tables. A test-like database name does not prove
the server is disposable, so before any destructive SQL we require
ALL of:

1. Explicit opt-in: ALLOW_DESTRUCTIVE_PG_TESTS=1
2. A strict host allowlist: loopback (localhost / 127.0.0.1 / ::1),
   a local Unix socket under /tmp, or an exact host the operator
   listed in PG_TEST_ALLOWED_HOSTS (comma-separated, no wildcards).
   Unknown, private-network and known managed/cloud hosts are
   rejected by default; known cloud suffixes are rejected even if
   allowlisted. Hostnames are canonicalised (lowercase, one
   trailing DNS dot stripped) before every comparison, so
   "db.x.rds.amazonaws.com." cannot evade the cloud check.
   Query parameters that could override the target
   (hostaddr, dbname, user, service, options, ...) are rejected,
   as are duplicate query parameters (which different parsers
   could resolve differently).
3. A clearly test-named database (test token, no production token).
4. A non-privileged login name, verified again against the live
   server (verify_connection_safety): the connected role must not
   be superuser / CREATEDB / CREATEROLE / REPLICATION / BYPASSRLS,
   must not hold pg_read_all_data / pg_write_all_data, and must not
   own the database or be a member of the database-owner role
   (membership alone allows SET ROLE to the owner, verified
   against real PostgreSQL). CI provisions such a least-privilege role in
   its disposable postgres service container.

Unsafe configuration raises before any DROP is attempted; URL
validation raises before a connection is even opened.
"""
import os
import re
from urllib.parse import parse_qsl, unquote, urlparse

OPT_IN_ENV = "ALLOW_DESTRUCTIVE_PG_TESTS"
ALLOWED_HOSTS_ENV = "PG_TEST_ALLOWED_HOSTS"
_FORBIDDEN = {"prod", "production", "live", "main", "primary", "master",
              "real", "customer", "customers", "billing"}
_TEST_TOKENS = {"test", "tests", "testing", "testdb", "ci"}
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_PRIVILEGED_USERS = {"postgres", "root", "admin", "administrator",
                     "superuser", "rdsadmin", "azure_pg_admin",
                     "cloudsqladmin", "cloudsqlsuperuser", "pgadmin"}
_CLOUD_SUFFIXES = (".rds.amazonaws.com", ".postgres.database.azure.com",
                   ".database.azure.com", ".cloudsql.goog", ".neon.tech",
                   ".supabase.co", ".supabase.com", ".render.com",
                   ".railway.app", ".herokuapp.com", ".aivencloud.com",
                   ".elephantsql.com", ".cockroachlabs.cloud")
_SCHEMES = {"postgresql", "postgresql+psycopg"}


class UnsafeTestDatabaseError(RuntimeError):
    pass


def _canonical_host(host):
    """Canonical DNS form: lowercase, one trailing dot stripped.

    "example.com." and "example.com" are the same host; comparing
    uncanonicalised forms would let a trailing dot evade the
    cloud-suffix check or miss an exact allowlist entry. Malformed
    names (empty labels, repeated trailing dots) are rejected.
    IP literals (containing ":") pass through lowercased.
    """
    host = (host or "").strip().lower()
    if ":" in host:
        return host
    if host.endswith("."):
        host = host[:-1]
    if host and (host.startswith(".") or host.endswith(".")
                 or ".." in host):
        raise UnsafeTestDatabaseError(
            f"Malformed hostname {host!r} in test database URL.")
    return host


def _allowed_extra_hosts(environ):
    raw = environ.get(ALLOWED_HOSTS_ENV, "")
    hosts = set()
    for entry in raw.split(","):
        host = entry.strip().lower()
        if not host:
            continue
        if ("*" in host or "/" in host or ":" in host or "@" in host
                or " " in host):
            raise UnsafeTestDatabaseError(
                f"{ALLOWED_HOSTS_ENV} entry {entry!r} is not an exact "
                "hostname (wildcards/ports/paths are not allowed).")
        hosts.add(_canonical_host(host))
    return hosts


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
    if parsed.scheme not in _SCHEMES:
        raise UnsafeTestDatabaseError(
            f"TEST_DATABASE_URL scheme {parsed.scheme!r} is not PostgreSQL.")
    if parsed.fragment:
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL must not have a fragment.")
    try:
        port = parsed.port
    except ValueError:
        raise UnsafeTestDatabaseError("TEST_DATABASE_URL has an invalid port.")
    if port is not None and not (1 <= port <= 65535):
        raise UnsafeTestDatabaseError("TEST_DATABASE_URL has an invalid port.")
    if "," in parsed.netloc:
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL must name exactly one host (no failover list).")
    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    keys = [k.lower() for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL must not repeat query parameters "
            f"(got {sorted(keys)}); parsers disagree on which "
            "value wins, so the target would be ambiguous.")
    query = dict(pairs)
    socket_dir = None
    if query:
        if set(query) != {"host"}:
            raise UnsafeTestDatabaseError(
                "TEST_DATABASE_URL query parameters are not allowed "
                f"(got {sorted(query)}); they can override the target.")
        socket_dir = query["host"]
        if not (socket_dir.startswith("/tmp/")
                or socket_dir == "/var/run/postgresql"):
            raise UnsafeTestDatabaseError(
                "Unix-socket test databases must live under /tmp "
                f"(got {socket_dir!r}).")
    username = unquote(parsed.username or "").strip()
    if not username:
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL must name an explicit least-privilege user.")
    if username.lower() in _PRIVILEGED_USERS:
        raise UnsafeTestDatabaseError(
            f"Refusing destructive tests as privileged user {username!r}; "
            "provision a least-privilege test role (see README/CI).")
    host = _canonical_host(parsed.hostname or "")
    if socket_dir:
        if host:
            raise UnsafeTestDatabaseError(
                "TEST_DATABASE_URL must not mix a TCP host and a socket host.")
    elif host in _LOOPBACK_HOSTS:
        pass
    elif host and any(host == s[1:] or host.endswith(s)
                      for s in _CLOUD_SUFFIXES):
        raise UnsafeTestDatabaseError(
            f"Refusing destructive tests on cloud/managed host {host!r}.")
    elif host and host in _allowed_extra_hosts(environ):
        pass
    else:
        raise UnsafeTestDatabaseError(
            f"Refusing destructive tests on host {host or '(none)'!r}: "
            "only loopback, a /tmp Unix socket, or an exact host in "
            f"{ALLOWED_HOSTS_ENV} is allowed.")
    db = unquote(parsed.path.lstrip("/")).strip()
    if not db or "/" in db:
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL must name exactly one database.")
    tokens = [t for t in re.split(r"[^a-z0-9]+", db.lower()) if t]
    bad = _FORBIDDEN.intersection(tokens)
    if bad:
        raise UnsafeTestDatabaseError(
            f"Refusing destructive tests on production-like database "
            f"{db!r} (token {sorted(bad)[0]!r}). "
            "Use a disposable *_test database.")
    if not _TEST_TOKENS.intersection(tokens):
        raise UnsafeTestDatabaseError(
            f"Refusing destructive tests on database {db!r}: name must "
            "clearly mark it as a test database "
            "(e.g. llm_cost_tracker_test).")
    return db


_VERIFY_SQL = """
SELECT current_database(), current_user,
       r.rolsuper, r.rolcreatedb, r.rolcreaterole,
       r.rolreplication, r.rolbypassrls,
       pg_has_role(current_user, 'pg_write_all_data', 'MEMBER'),
       pg_has_role(current_user, 'pg_read_all_data', 'MEMBER'),
       (SELECT pg_has_role(current_user, datdba, 'MEMBER')
          FROM pg_database WHERE datname = current_database())
  FROM pg_roles r WHERE r.rolname = current_user
"""


def verify_connection_safety(connection, expected_db):
    """Check the live role is least-privilege; raise before any DROP."""
    from sqlalchemy import text
    row = connection.execute(text(_VERIFY_SQL)).fetchone()
    if row is None:
        raise UnsafeTestDatabaseError(
            "Could not verify test role privileges.")
    (db, user, superuser, createdb, createrole, replication,
     bypassrls, write_all, read_all, owns_db) = row
    if db != expected_db:
        raise UnsafeTestDatabaseError(
            f"Connected database {db!r} != validated {expected_db!r}; "
            "refusing destructive tests.")
    problems = [name for name, flag in (
        ("superuser", superuser), ("CREATEDB", createdb),
        ("CREATEROLE", createrole), ("REPLICATION", replication),
        ("BYPASSRLS", bypassrls), ("pg_write_all_data", write_all),
        ("pg_read_all_data", read_all),
        ("database owner/member of owner role", owns_db),
    ) if flag]
    if problems:
        raise UnsafeTestDatabaseError(
            f"Test role {user!r} is not least-privilege "
            f"({', '.join(problems)}); provision a restricted test "
            "role in a disposable instance (see README/CI).")
    return db, user


def verified_engine(url, create_engine_fn, environ=None):
    """Validate URL, connect, verify privileges; return the engine.

    Raises before creating an engine for unsafe URLs, and before
    returning (so before any DROP) for privileged live roles.
    """
    db = validate_test_database_url(url, environ=environ)
    engine = create_engine_fn(url)
    try:
        with engine.connect() as conn:
            verify_connection_safety(conn, db)
    except Exception:
        engine.dispose()
        raise
    return engine


def best_effort_cleanup(engine, statements, body_error=None,
                        label="cleanup"):
    """Attempt every cleanup statement; always dispose ``engine``.

    Each statement runs on its OWN connection in its OWN
    transaction (``engine.begin()`` per statement). This matters on
    PostgreSQL: a failed statement aborts the current transaction,
    and every later statement on that connection then fails with
    "current transaction is aborted" until rollback — catching the
    exception does not restore the transaction. (Verified against
    real PostgreSQL; an AUTOCOMMIT engine happens not to poison,
    but this helper must not rely on the caller's isolation level.)
    With a fresh transaction per statement, a failed DROP rolls
    back alone and the next statement starts clean; a failed
    connection attempt likewise only loses that one statement.

    Cleanup failures are surfaced, never silently lost: with no
    primary error they raise ``AssertionError`` listing every
    failure; with a primary ``body_error`` they are attached to it
    via ``add_note`` so the original exception is preserved
    unchanged. Disposal runs even if every statement fails.
    """
    from sqlalchemy import text
    cleanup_errors = []
    try:
        for stmt in statements:
            try:
                with engine.begin() as conn:
                    conn.execute(text(stmt))
            except Exception as exc:
                cleanup_errors.append(f"{stmt}: {exc!r}")
    finally:
        try:
            engine.dispose()
        except Exception as exc:
            cleanup_errors.append(f"bootstrap dispose: {exc!r}")
    if cleanup_errors:
        detail = f"{label} failed: " + "; ".join(cleanup_errors)
        if body_error is None:
            raise AssertionError(detail)
        body_error.add_note(detail)
