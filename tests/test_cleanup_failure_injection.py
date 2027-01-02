"""Failure-injection tests for best-effort PG test cleanup.

Mocked engine/connection only: no database is contacted and no
destructive SQL executes. The fakes model PostgreSQL's
aborted-transaction behaviour (verified against a real server):
once a statement fails, its transaction is poisoned and every
later statement on that connection raises "current transaction is
aborted" until rollback or connection replacement. So these tests
only pass if best_effort_cleanup genuinely isolates statements
(fresh connection/transaction each) instead of catching the error
and reusing the poisoned connection. The live counterpart is
test_pg_cleanup_failed_drop_does_not_poison_later_drops in
tests/test_postgres_integration.py.
"""
import pytest

from pg_test_safety import best_effort_cleanup

STMTS = ('DROP DATABASE IF EXISTS "member_db" WITH (FORCE)',
         'DROP ROLE IF EXISTS "member"',
         'DROP ROLE IF EXISTS "owner"')


class FakeConn:
    """One connection/transaction with PG aborted-state semantics."""

    def __init__(self, engine):
        self.engine = engine
        self.attempted = []
        self.succeeded = []
        self.poisoned = False
        self.rolled_back = False
        self.committed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        # engine.begin() semantics: rollback on error, else commit.
        if exc_type is not None:
            self.rollback()
        else:
            self.committed = True
            self.poisoned = False
        return False

    def rollback(self):
        self.rolled_back = True
        self.poisoned = False

    def execute(self, stmt):
        sql = str(stmt)
        self.attempted.append(sql)
        if self.poisoned:
            raise RuntimeError(
                "current transaction is aborted, commands ignored "
                "until end of transaction block")
        if any(s in sql for s in self.engine.fail_on):
            self.poisoned = True
            raise RuntimeError(f"injected failure: {sql}")
        self.succeeded.append(sql)


class FakeEngine:
    def __init__(self, fail_on=(), connect_error=None,
                 fail_connect_times=0, dispose_error=None):
        self.fail_on = fail_on  # substrings that raise (and poison)
        self.connect_error = connect_error
        self.fail_connect_times = fail_connect_times
        self.dispose_error = dispose_error
        self.connections = []
        self.connect_calls = 0
        self.disposed = False

    def begin(self):
        self.connect_calls += 1
        if self.connect_error is not None:
            raise self.connect_error
        if self.connect_calls <= self.fail_connect_times:
            raise RuntimeError("injected connect failure")
        conn = FakeConn(self)
        self.connections.append(conn)
        return conn

    @property
    def attempted(self):
        return [s for c in self.connections for s in c.attempted]

    @property
    def succeeded(self):
        return [s for c in self.connections for s in c.succeeded]

    def dispose(self):
        self.disposed = True
        if self.dispose_error:
            raise self.dispose_error


def test_fake_models_pg_transaction_poisoning():
    # Sanity: the fake really poisons, so the tests below cannot
    # pass by reusing one connection and merely catching errors.
    eng = FakeEngine(fail_on=("DROP DATABASE",))
    with eng.begin() as conn:
        with pytest.raises(RuntimeError, match="injected failure"):
            conn.execute(STMTS[0])
        with pytest.raises(RuntimeError, match="transaction is aborted"):
            conn.execute(STMTS[1])
        conn.rollback()
        conn.execute(STMTS[1])  # clean again after rollback
    assert conn.succeeded == [STMTS[1]]


def test_failed_drop_does_not_poison_later_drops():
    eng = FakeEngine(fail_on=("DROP DATABASE",))
    with pytest.raises(AssertionError) as ei:
        best_effort_cleanup(eng, STMTS, label="owner cleanup")
    # Every statement attempted in order; the later DROPs actually
    # SUCCEEDED (not just attempted on a poisoned connection).
    assert eng.attempted == list(STMTS)
    assert eng.succeeded == list(STMTS[1:])
    # Independent connection/transaction per statement.
    assert len(eng.connections) == len(STMTS)
    assert eng.connections[0].rolled_back
    assert all(c.committed for c in eng.connections[1:])
    assert eng.disposed
    # Diagnostics surfaced, naming the failed statement.
    assert "owner cleanup failed" in str(ei.value)
    assert "DROP DATABASE" in str(ei.value)
    assert "injected failure" in str(ei.value)
    assert "transaction is aborted" not in str(ei.value)


def test_multiple_cleanup_failures_all_reported():
    eng = FakeEngine(fail_on=("DROP DATABASE", '"owner"'))
    with pytest.raises(AssertionError) as ei:
        best_effort_cleanup(eng, STMTS, label="owner cleanup")
    assert eng.succeeded == [STMTS[1]]  # middle DROP still ran
    msg = str(ei.value)
    assert "DROP DATABASE" in msg and '"owner"' in msg
    assert msg.count("injected failure") == 2
    assert eng.disposed


def test_body_error_preserved_with_cleanup_note():
    eng = FakeEngine(fail_on=("DROP DATABASE",))
    body = ValueError("primary test failure")
    # Must not raise/replace: returns normally, note attached.
    best_effort_cleanup(eng, STMTS, body_error=body,
                        label="owner cleanup")
    assert eng.succeeded == list(STMTS[1:])
    assert eng.disposed
    notes = getattr(body, "__notes__", [])
    assert len(notes) == 1
    assert "owner cleanup failed" in notes[0]
    assert "DROP DATABASE" in notes[0]


def test_transient_connect_failure_loses_only_one_statement():
    eng = FakeEngine(fail_connect_times=1)
    with pytest.raises(AssertionError, match="connect failure"):
        best_effort_cleanup(eng, STMTS)
    assert eng.connect_calls == len(STMTS)
    assert eng.succeeded == list(STMTS[1:])
    assert eng.disposed


def test_persistent_connect_failure_still_attempts_each_and_disposes():
    eng = FakeEngine(connect_error=RuntimeError("connect boom"))
    with pytest.raises(AssertionError) as ei:
        best_effort_cleanup(eng, STMTS)
    assert eng.connect_calls == len(STMTS)  # each statement tried
    assert str(ei.value).count("connect boom") == len(STMTS)
    assert eng.disposed


def test_dispose_failure_is_collected_not_lost():
    eng = FakeEngine(dispose_error=RuntimeError("dispose boom"))
    with pytest.raises(AssertionError, match="bootstrap dispose"):
        best_effort_cleanup(eng, STMTS)
    assert eng.succeeded == list(STMTS)
    assert eng.disposed


def test_clean_cleanup_raises_nothing():
    eng = FakeEngine()
    best_effort_cleanup(eng, STMTS)
    assert eng.succeeded == list(STMTS)
    assert len(eng.connections) == len(STMTS)
    assert eng.disposed
