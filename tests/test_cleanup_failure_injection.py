"""Failure-injection tests for best-effort PG test cleanup.

Mocked engine/connection only: no database is contacted and no
destructive SQL executes. Covers the owner-membership test cleanup
path (tests/pg_test_safety.best_effort_cleanup): a failed DROP must
not strand later DROPs, disposal must always run, and cleanup
diagnostics must never mask or silently replace the primary error.
"""
import pytest

from pg_test_safety import best_effort_cleanup

STMTS = ('DROP DATABASE IF EXISTS "member_db" WITH (FORCE)',
         'DROP ROLE IF EXISTS "member"',
         'DROP ROLE IF EXISTS "owner"')


class FakeConn:
    def __init__(self, fail_on=()):
        self.attempted = []
        self.fail_on = fail_on  # substrings that raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, stmt):
        sql = str(stmt)
        self.attempted.append(sql)
        if any(s in sql for s in self.fail_on):
            raise RuntimeError(f"injected failure: {sql}")


class FakeEngine:
    def __init__(self, conn=None, connect_error=None,
                 dispose_error=None):
        self.conn = conn or FakeConn()
        self.connect_error = connect_error
        self.dispose_error = dispose_error
        self.disposed = False

    def connect(self):
        if self.connect_error:
            raise self.connect_error
        return self.conn

    def dispose(self):
        self.disposed = True
        if self.dispose_error:
            raise self.dispose_error


def test_failed_drop_still_attempts_rest_and_disposes():
    eng = FakeEngine(FakeConn(fail_on=("DROP DATABASE",)))
    with pytest.raises(AssertionError) as ei:
        best_effort_cleanup(eng, STMTS, label="owner cleanup")
    # Every statement attempted, in order, despite the first failing.
    assert eng.conn.attempted == list(STMTS)
    assert eng.disposed
    # Diagnostics surfaced, naming the failed statement.
    assert "owner cleanup failed" in str(ei.value)
    assert "DROP DATABASE" in str(ei.value)
    assert "injected failure" in str(ei.value)


def test_body_error_preserved_with_cleanup_note():
    eng = FakeEngine(FakeConn(fail_on=("DROP ROLE",)))
    body = ValueError("primary test failure")
    # Must not raise/replace: returns normally, note attached.
    best_effort_cleanup(eng, STMTS, body_error=body,
                        label="owner cleanup")
    assert eng.conn.attempted == list(STMTS)
    assert eng.disposed
    notes = getattr(body, "__notes__", [])
    assert len(notes) == 1
    assert "owner cleanup failed" in notes[0]
    assert "DROP ROLE" in notes[0]


def test_cleanup_connection_failure_still_disposes():
    eng = FakeEngine(connect_error=RuntimeError("connect boom"))
    with pytest.raises(AssertionError, match="cleanup connection"):
        best_effort_cleanup(eng, STMTS)
    assert eng.disposed


def test_dispose_failure_is_collected_not_lost():
    eng = FakeEngine(dispose_error=RuntimeError("dispose boom"))
    with pytest.raises(AssertionError, match="bootstrap dispose"):
        best_effort_cleanup(eng, STMTS)
    assert eng.conn.attempted == list(STMTS)
    assert eng.disposed


def test_clean_cleanup_raises_nothing():
    eng = FakeEngine()
    best_effort_cleanup(eng, STMTS)
    assert eng.conn.attempted == list(STMTS)
    assert eng.disposed
