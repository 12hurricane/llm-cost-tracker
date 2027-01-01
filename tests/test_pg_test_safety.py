"""Unit tests for the destructive-Postgres-test safety guard (no DB).

Covers host allowlist, cloud rejection, query-override tricks,
privileged usernames, live-role verification, and proof that no
engine/DROP is attempted after validation failure.
"""
import pytest

from pg_test_safety import (UnsafeTestDatabaseError, verified_engine,
                            validate_test_database_url,
                            verify_connection_safety)

OK = {"ALLOW_DESTRUCTIVE_PG_TESTS": "1"}
GOOD = "postgresql+psycopg://lct_test:p@localhost:5432/llm_cost_tracker_test"


def test_missing_opt_in_rejected():
    with pytest.raises(UnsafeTestDatabaseError, match="opt-in"):
        validate_test_database_url(GOOD, environ={})
    with pytest.raises(UnsafeTestDatabaseError):
        validate_test_database_url(
            GOOD, environ={"ALLOW_DESTRUCTIVE_PG_TESTS": "yes"})


def test_valid_isolated_test_database_accepted():
    assert validate_test_database_url(GOOD, environ=OK) \
        == "llm_cost_tracker_test"
    for url in (
            "postgresql://lct_test:p@127.0.0.1:5432/testdb",
            "postgresql://lct_test:p@[::1]:5432/ci_testing",
            "postgresql+psycopg://lct_test@/llm_cost_tracker_test"
            "?host=/tmp/lct-pg-abc",
    ):
        assert validate_test_database_url(url, environ=OK)


def test_explicit_exact_host_allowlist():
    env = dict(OK, PG_TEST_ALLOWED_HOSTS="pg-disposable.internal")
    assert validate_test_database_url(
        "postgresql://lct_test:p@pg-disposable.internal/app_test",
        environ=env) == "app_test"
    # Wildcards are not an allowlist.
    with pytest.raises(UnsafeTestDatabaseError):
        validate_test_database_url(
            "postgresql://lct_test:p@anything.internal/app_test",
            environ=dict(OK, PG_TEST_ALLOWED_HOSTS="*.internal"))


@pytest.mark.parametrize("url", [
    # database-name rules (even on loopback)
    "postgresql://lct_test:p@localhost/llm_cost_tracker",
    "postgresql://lct_test:p@localhost/production_test",
    "postgresql://lct_test:p@localhost/live_test",
    "postgresql://lct_test:p@localhost/postgres",
    "sqlite:///llm_cost_tracker_test.db",
    "postgresql://lct_test:p@localhost/",
    "postgresql://lct_test:p@localhost/a/b",
    "",
    # host allowlist: unknown / private / cloud, test name or not
    "postgresql://lct_test:p@db.example.com/app_test",
    "postgresql://lct_test:p@192.168.1.10/app_test",
    "postgresql://lct_test:p@10.0.0.5/app_test",
    "postgresql://lct_test:p@172.16.0.9/app_test",
    "postgresql://lct_test:p@0.0.0.0/app_test",
    "postgresql://lct_test:p@db.abc123.us-east-1.rds.amazonaws.com/app_test",
    "postgresql://lct_test:p@srv.postgres.database.azure.com/app_test",
    "postgresql://lct_test:p@ep-x.neon.tech/app_test",
    "postgresql://lct_test:p@db.supabase.co/app_test",
    # privileged / missing user
    "postgresql://postgres:p@localhost/app_test",
    "postgresql://admin:p@localhost/app_test",
    "postgresql://rdsadmin:p@localhost/app_test",
    "postgresql://localhost/app_test",
    # retargeting tricks
    "postgresql://lct_test:p@localhost/app_test?hostaddr=203.0.113.9",
    "postgresql://lct_test:p@localhost/app_test?dbname=production",
    "postgresql://lct_test:p@localhost/app_test?user=postgres",
    "postgresql://lct_test:p@localhost/app_test?service=prod",
    "postgresql://lct_test:p@localhost/app_test?options=-csearch_path=x",
    "postgresql://lct_test:p@localhost,evil.example.com/app_test",
    "postgresql://lct_test:p@localhost/app_test?host=/etc",
    "postgresql://lct_test:p@localhost/app_test#fragment",
    "postgres://lct_test:p@localhost/app_test",
])
def test_unsafe_urls_rejected(url):
    with pytest.raises(UnsafeTestDatabaseError):
        validate_test_database_url(url, environ=OK)


def test_cloud_host_rejected_even_if_allowlisted():
    env = dict(OK, PG_TEST_ALLOWED_HOSTS="db.x.rds.amazonaws.com")
    with pytest.raises(UnsafeTestDatabaseError, match="cloud"):
        validate_test_database_url(
            "postgresql://lct_test:p@db.x.rds.amazonaws.com/app_test",
            environ=env)


@pytest.mark.parametrize("url", [
    # duplicate query parameters: same value, conflicting values,
    # and case variants must all fail before dict conversion
    "postgresql+psycopg://lct_test@/app_test"
    "?host=/tmp/a&host=/tmp/a",
    "postgresql+psycopg://lct_test@/app_test"
    "?host=/tmp/a&host=/tmp/b",
    "postgresql+psycopg://lct_test@/app_test"
    "?host=/tmp/a&HOST=/tmp/b",
    "postgresql://lct_test:p@localhost/app_test"
    "?host=/tmp/a&host=/etc",
    # trailing-dot cloud hostnames are the same host
    "postgresql://lct_test:p@db.x.rds.amazonaws.com./app_test",
    "postgresql://lct_test:p@ep-x.neon.tech./app_test",
    "postgresql://lct_test:p@DB.X.RDS.AMAZONAWS.COM./app_test",
    # malformed hostnames
    "postgresql://lct_test:p@localhost../app_test",
    "postgresql://lct_test:p@.localhost/app_test",
])
def test_duplicate_params_and_trailing_dot_cloud_rejected(url):
    with pytest.raises(UnsafeTestDatabaseError):
        validate_test_database_url(url, environ=OK)


def test_trailing_dot_cloud_rejected_even_if_allowlisted():
    for allow in ("db.x.rds.amazonaws.com",
                  "db.x.rds.amazonaws.com."):
        env = dict(OK, PG_TEST_ALLOWED_HOSTS=allow)
        with pytest.raises(UnsafeTestDatabaseError, match="cloud"):
            validate_test_database_url(
                "postgresql://lct_test:p@db.x.rds.amazonaws.com."
                "/app_test", environ=env)


def test_trailing_dot_canonicalised_for_loopback_and_allowlist():
    assert validate_test_database_url(
        "postgresql://lct_test:p@localhost./app_test",
        environ=OK) == "app_test"
    # Allowlist entry and URL host match in either dotted form.
    for allow, host in (("pg-disposable.internal",
                         "pg-disposable.internal."),
                        ("pg-disposable.internal.",
                         "pg-disposable.internal")):
        env = dict(OK, PG_TEST_ALLOWED_HOSTS=allow)
        assert validate_test_database_url(
            f"postgresql://lct_test:p@{host}/app_test",
            environ=env) == "app_test"


class _FakeResult:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class _FakeConn:
    def __init__(self, row):
        self.row = row
        self.statements = []

    def execute(self, stmt):
        self.statements.append(str(stmt))
        return _FakeResult(self.row)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeEngine:
    def __init__(self, row):
        self.conn = _FakeConn(row)
        self.disposed = False

    def connect(self):
        return self.conn

    def dispose(self):
        self.disposed = True


_SAFE_ROW = ("app_test", "lct_test", False, False, False, False,
             False, False, False, False)


def test_verify_connection_safety_accepts_least_privilege():
    conn = _FakeConn(_SAFE_ROW)
    assert verify_connection_safety(conn, "app_test") \
        == ("app_test", "lct_test")
    assert not any("DROP" in s.upper() for s in conn.statements)


@pytest.mark.parametrize("idx", range(2, 10))
def test_verify_connection_safety_rejects_privileged_role(idx):
    row = list(_SAFE_ROW)
    row[idx] = True  # superuser/createdb/.../owner, one at a time
    with pytest.raises(UnsafeTestDatabaseError, match="least-privilege"):
        verify_connection_safety(_FakeConn(tuple(row)), "app_test")


def test_verify_connection_safety_rejects_wrong_database():
    with pytest.raises(UnsafeTestDatabaseError, match="!="):
        verify_connection_safety(_FakeConn(_SAFE_ROW), "other_test")


def test_verify_sql_checks_owner_role_membership_not_just_owner():
    # Membership in the owner role allows SET ROLE to the owner
    # (verified on real PostgreSQL), so the live check must use
    # pg_has_role(..., datdba, 'MEMBER'), which also covers being
    # the owner directly. A datdba = current_user check misses it.
    conn = _FakeConn(_SAFE_ROW)
    verify_connection_safety(conn, "app_test")
    sql = conn.statements[0]
    assert "pg_has_role(current_user, datdba, 'MEMBER')" in sql
    row = list(_SAFE_ROW)
    row[9] = True  # member of owner role, not the owner itself
    with pytest.raises(UnsafeTestDatabaseError,
                       match="member of owner role"):
        verify_connection_safety(_FakeConn(tuple(row)), "app_test")


@pytest.mark.parametrize("url", [
    "postgresql://lct_test:p@db.example.com/app_test",
    "postgresql+psycopg://lct_test@/app_test?host=/tmp/a&host=/tmp/b",
    "postgresql://lct_test:p@db.x.rds.amazonaws.com./app_test",
])
def test_no_engine_created_after_url_validation_failure(url):
    calls = []

    def factory(url):
        calls.append(url)
        return _FakeEngine(_SAFE_ROW)

    with pytest.raises(UnsafeTestDatabaseError):
        verified_engine(url, factory, environ=OK)
    assert calls == []  # no connection, so no destructive SQL possible


def test_privileged_live_role_rejected_before_any_drop():
    row = list(_SAFE_ROW)
    row[2] = True  # rolsuper
    engine = _FakeEngine(tuple(row))
    with pytest.raises(UnsafeTestDatabaseError, match="superuser"):
        verified_engine(
            "postgresql://lct_test:p@localhost/app_test",
            lambda url: engine, environ=OK)
    assert engine.disposed
    assert not any("DROP" in s.upper()
                   for s in engine.conn.statements)


def test_verified_engine_returns_safe_engine():
    engine = _FakeEngine(_SAFE_ROW)
    assert verified_engine(
        "postgresql://lct_test:p@localhost/app_test",
        lambda url: engine, environ=OK) is engine
