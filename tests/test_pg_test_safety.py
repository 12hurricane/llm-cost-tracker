"""Unit tests for the destructive-Postgres-test safety guard (no DB)."""
import pytest

from pg_test_safety import (UnsafeTestDatabaseError,
                                  validate_test_database_url)

OK = {"ALLOW_DESTRUCTIVE_PG_TESTS": "1"}
GOOD = "postgresql+psycopg://u:p@localhost:5432/llm_cost_tracker_test"


def test_missing_opt_in_rejected():
    with pytest.raises(UnsafeTestDatabaseError, match="opt-in"):
        validate_test_database_url(GOOD, environ={})
    with pytest.raises(UnsafeTestDatabaseError):
        validate_test_database_url(GOOD, environ={"ALLOW_DESTRUCTIVE_PG_TESTS": "yes"})


def test_valid_isolated_test_database_accepted():
    assert validate_test_database_url(GOOD, environ=OK) == "llm_cost_tracker_test"
    assert validate_test_database_url(
        "postgresql://u:p@localhost/testdb", environ=OK) == "testdb"
    assert validate_test_database_url(
        "postgresql://u:p@localhost/ci_testing", environ=OK) == "ci_testing"


@pytest.mark.parametrize("url", [
    "postgresql://u:p@db.example.com/llm_cost_tracker",          # no test token
    "postgresql://u:p@db.example.com/production_test",           # prod token wins
    "postgresql://u:p@db.example.com/prod",
    "postgresql://u:p@db.example.com/live_test",
    "postgresql://u:p@db.example.com/main",
    "sqlite:///llm_cost_tracker_test.db",                        # not postgres
    "postgresql://u:p@localhost/",                               # no db
    "postgresql://u:p@localhost/a/b",                            # not one db
    "",
])
def test_unsafe_urls_rejected(url):
    with pytest.raises(UnsafeTestDatabaseError):
        validate_test_database_url(url, environ=OK)
