"""v0.5.3: SQLite FK-safe table-rebuild migration.

Reproduced defect: with PRAGMA foreign_keys=ON, rebuilding the parent
`budgets` table (DROP TABLE budgets) fires ON DELETE CASCADE from
alerts.budget_id and silently deletes alert rows;
PRAGMA defer_foreign_keys=ON does not prevent the cascade, and
PRAGMA foreign_keys cannot be toggled inside a transaction. The
migration must therefore disable FK enforcement before BEGIN,
verify with foreign_key_check, and restore it after COMMIT.
App SQLite connections must also actually enable FK enforcement.
"""
import sqlite3

import pytest
from sqlalchemy import text

from app.store import make_session_factory
from tests.test_v052_migration_hardening import _predecessor_db


def test_parent_child_survive_rebuild_with_fk_enforcement(tmp_path):
    db = tmp_path / "v053.db"
    _predecessor_db(db)  # alerts.budget_id -> budgets(id) ON DELETE CASCADE
    url = f"sqlite:///{db}"
    factory = make_session_factory(url)
    make_session_factory(url)  # idempotent rerun

    # App connections enforce foreign keys.
    with factory() as s:
        assert s.execute(text("PRAGMA foreign_keys")).scalar() == 1

    con = sqlite3.connect(db)
    con.execute("PRAGMA foreign_keys=ON")
    # Parent and child both survived the budgets/alerts rebuilds.
    assert con.execute("SELECT tenant_id FROM budgets WHERE id=1"
                       ).fetchone() == ("acme",)
    assert con.execute("SELECT budget_id, tenant_id FROM alerts WHERE id=1"
                       ).fetchone() == (1, "acme")
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    # FK still defined, enforced, and cascading after migration.
    fks = con.execute("PRAGMA foreign_key_list(alerts)").fetchall()
    # v0.8: composite tenant FK, still cascading.
    assert [(f[2], f[3], f[6]) for f in fks] == [
        ("budgets", "tenant_id", "CASCADE"),
        ("budgets", "budget_id", "CASCADE")]
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO alerts (tenant_id,budget_id,period_start,"
                    "threshold_pct,spent_usd) VALUES ('acme',999,'2027-02-01',50,0.5)")
    con.rollback()
    con.execute("DELETE FROM budgets WHERE id=1")
    assert con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 0
    con.close()


def test_rebuild_refuses_when_fk_enforcement_on(tmp_path):
    """Direct rebuild callers must not be able to cascade-delete:
    _sqlite_rebuild_table fails closed if FK enforcement is on."""
    from sqlalchemy import create_engine
    from app.store import _sqlite_rebuild_table
    engine = create_engine(f"sqlite:///{tmp_path/'direct.db'}")
    with engine.connect() as conn:
        conn.execute(text("PRAGMA foreign_keys=ON"))
        conn.commit()
        with conn.begin():
            conn.execute(text("CREATE TABLE budgets (id INTEGER PRIMARY KEY)"))
            with pytest.raises(RuntimeError, match="foreign_keys"):
                _sqlite_rebuild_table(
                    conn, "budgets",
                    "CREATE TABLE budgets_new (id INTEGER PRIMARY KEY)")
