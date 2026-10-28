"""Engine adapters against the real Docker databases (spec 6.4). Skipped when they are not reachable."""
import os
import socket
import sqlite3
import time
from urllib.parse import urlparse

import pytest

from querypal.contracts import User
from querypal.safety import adapters
from querypal.safety.adapters import _run, execute

FINANCE = User(id="f", role="finance")
ENGINES = ["mysql", "postgres", "redshift"]


def _up(engine: str) -> bool:
    u = urlparse(adapters._url(engine))
    try:
        socket.create_connection((u.hostname, u.port), timeout=1).close()
        return True
    except OSError:
        return False


@pytest.fixture(autouse=True)
def audit_path(tmp_path, monkeypatch):
    p = tmp_path / "audit.db"
    monkeypatch.setenv("QUERYPAL_AUDIT_PATH", str(p))
    return p


def need(engine):
    if not _up(engine):
        pytest.skip(f"{engine} database not reachable; start it with docker compose up")


def audit_rows(p):
    with sqlite3.connect(p) as con:
        return con.execute("SELECT user_id, engine, sql, row_count FROM audit ORDER BY id").fetchall()


WRITES = {
    "mysql": "INSERT INTO organizations (id, name, type, region, country, created_at, is_active) "
             "VALUES (999999, 'x', 'school', 'NA', 'US', '2026-01-01', 1)",
    "postgres": "INSERT INTO plans (id, name, segment, price_per_seat) VALUES (999999, 'x', 'x', 1)",
    "redshift": "INSERT INTO dim_date (date_key, date, year, quarter, month, month_name, day_of_month, "
                "day_of_week, day_name, is_weekend, fiscal_year, fiscal_quarter) "
                "VALUES (99999999, '2099-01-01', 2099, 1, 1, 'Jan', 1, 1, 'Mon', false, 2098, 4)",
}


@pytest.mark.parametrize("engine", ENGINES)
def test_db_blocks_write_without_guard(engine):
    need(engine)
    r = _run(engine, WRITES[engine], 10.0, 100)
    assert r.error and r.rows == []
    low = r.error.lower()
    assert "read" in low or "denied" in low or "permission" in low


ADMIN = {"mysql": ("MYSQL_RO_URL", "MYSQL_URL", "mysql://root:querypal@127.0.0.1:3306/querypal"),
         "postgres": ("PG_RO_URL", "PG_URL", "postgresql://postgres:querypal@127.0.0.1:5432/querypal"),
         "redshift": ("RS_RO_URL", "RS_URL", "postgresql://postgres:querypal@127.0.0.1:5433/querypal")}


@pytest.mark.parametrize("engine", ENGINES)
def test_read_only_session_blocks_write_even_with_write_grant(engine, monkeypatch):
    # Layer 3 alone: point the adapter at the admin role (it may write); the session still refuses.
    need(engine)
    ro_env, admin_env, default = ADMIN[engine]
    monkeypatch.setenv(ro_env, os.environ.get(admin_env, default))
    r = _run(engine, WRITES[engine], 10.0, 100)
    assert r.error and "read" in r.error.lower() and "only" in r.error.lower()


@pytest.mark.parametrize("engine", ENGINES)
def test_db_blocks_ddl_without_guard(engine):
    need(engine)
    r = _run(engine, "DROP TABLE " + {"mysql": "responses", "postgres": "payments", "redshift": "fact_response"}[engine], 10.0, 100)
    assert r.error


@pytest.mark.parametrize("engine,sql", [
    ("mysql", "SELECT SLEEP(5)"),
    ("postgres", "SELECT pg_sleep(5)"),
    ("redshift", "SELECT pg_sleep(5)"),
])
def test_timeout(engine, sql):
    need(engine)
    t = time.monotonic()
    r = _run(engine, sql, 1.0, 100)
    assert time.monotonic() - t < 3
    assert r.error and "timeout" in r.error.lower()
    assert r.rows == []


@pytest.mark.parametrize("engine,sql", [
    ("mysql", "SELECT id FROM responses LIMIT 20000"),
    ("postgres", "SELECT g FROM generate_series(1, 20000) g"),
    ("redshift", "SELECT g FROM generate_series(1, 20000) g"),
])
def test_row_cap(engine, sql):
    need(engine)
    r = _run(engine, sql, 10.0, 100)
    assert r.row_count == 100 and len(r.rows) == 100
    assert r.error and "truncated" in r.error.lower()


def test_under_cap_not_truncated():
    need("postgres")
    r = _run("postgres", "SELECT g FROM generate_series(1, 100) g", 10.0, 100)
    assert r.error is None and r.row_count == 100


def test_redshift_transpile():
    need("redshift")
    sql = ("SELECT DATEADD(day, 7, d.date) AS next_week, GETDATE() AS now FROM dim_date AS d "
           "WHERE d.date_key = 20261001")
    r = execute("redshift", sql, FINANCE)
    assert r.error is None, r.error
    assert r.row_count == 1 and r.columns == ["next_week", "now"]
    assert str(r.rows[0][0]).startswith("2026-10-08")


def test_db_down(monkeypatch):
    monkeypatch.setenv("PG_RO_URL", "postgresql://ro:ro@127.0.0.1:1/querypal")
    monkeypatch.setenv("MYSQL_RO_URL", "mysql://ro:ro@127.0.0.1:1/querypal")
    for engine, sql in [("postgres", "SELECT id FROM plans"), ("mysql", "SELECT id FROM organizations")]:
        r = execute(engine, sql, FINANCE)
        assert r.error and r.rows == [] and r.engine == engine
        assert "Traceback" not in r.error and 'File "' not in r.error
        assert "unavailable" in r.error.lower()


def test_audit_written(audit_path):
    need("postgres")
    execute("postgres", "SELECT id FROM plans", FINANCE, question="list plans")
    execute("postgres", "DELETE FROM plans", FINANCE, question="bad")
    rows = audit_rows(audit_path)
    assert len(rows) == 2
    assert rows[0][0] == "f" and rows[0][1] == "postgres" and rows[0][3] > 0
    assert rows[1][3] == 0
    assert adapters.AuditLog(str(audit_path)).verify()


def test_guard_rejection_no_db_call(monkeypatch, audit_path):
    def boom(*a, **k):
        raise AssertionError("database must not be called")
    monkeypatch.setattr(adapters, "_run", boom)
    r = execute("postgres", "DROP TABLE plans", FINANCE)
    assert r.error and "only select" in r.error.lower()
    assert len(audit_rows(audit_path)) == 1


def test_cross_engine_table_rejected(monkeypatch):
    monkeypatch.setattr(adapters, "_run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no db")))
    r = execute("postgres", "SELECT id FROM organizations", FINANCE)  # MySQL table
    assert r.error and "table not allowed" in r.error


def test_csm_sees_only_own_orgs():
    need("mysql")
    csm = User(id="c", role="csm", org_scope=[1])
    sql = ("SELECT a.organization_id, o.id, u.organization_id FROM attempts a "
           "JOIN users u ON u.id = a.user_id JOIN organizations o ON o.id = a.organization_id "
           "WHERE a.organization_id <> 1 OR 1 = 1 LIMIT 500")
    r = execute("mysql", sql, csm)
    assert r.error is None, r.error
    assert r.row_count > 0
    assert {v for row in r.rows for v in row} == {1}
    whole = execute("mysql", "SELECT COUNT(DISTINCT organization_id) FROM attempts", FINANCE)
    assert whole.rows[0][0] > 1


def test_csm_zero_scope_zero_rows():
    need("redshift")
    r = execute("redshift", "SELECT organization_id FROM fact_attempt", User(id="c", role="csm"))
    assert r.error is None and r.row_count == 0


def test_scoped_role_cannot_read_unscoped_tenant_table():
    # responses has no organization column, so a csm could read every org's responses.
    r = execute("mysql", "SELECT id FROM responses", User(id="c", role="csm", org_scope=[1]))
    assert r.error and "responses" in r.error


def test_content_denied_invoices():
    r = execute("postgres", "SELECT amount FROM invoices", User(id="k", role="content"))
    assert r.error and "invoices" in r.error and r.rows == []


def test_never_raises_on_garbage():
    r = execute("oracle", None, FINANCE)  # type: ignore[arg-type]
    assert r.error
