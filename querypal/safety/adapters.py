"""Engine adapters (spec 6.4). One entry point, `execute`, that never raises.

Order: guard -> row-level filter -> transpile (Redshift to PostgreSQL) -> read-only session on the
`ro` role -> run with statement timeout -> row cap -> audit. Every call writes one audit row.
"""
import os
import time
from urllib.parse import urlparse

import psycopg
import pymysql
import pymysql.cursors
import sqlglot

from querypal.contracts import Engine, ExecResult, User
from querypal.data.generate import ENGINE_TABLES
from querypal.safety.audit import AuditLog
from querypal.safety.guard import check_sql
from querypal.safety.rls import _real_tables, apply_rls

# Read-only URLs only. The admin URLs never reach this module.
RO_URLS = {
    "mysql": ("MYSQL_RO_URL", "mysql://ro:ro@127.0.0.1:3306/querypal"),
    "postgres": ("PG_RO_URL", "postgresql://ro:ro@127.0.0.1:5432/querypal"),
    "redshift": ("RS_RO_URL", "postgresql://ro:ro@127.0.0.1:5433/querypal"),
}
CONNECT_TIMEOUT_S = 3

# Table -> organization column, read from the DDL files (table names are unique across engines).
# Not listed, on purpose: questions, test_questions, plans, dim_date (shared catalog, no tenant data).
# `tests.organization_id` is NULL for library tests, so a scoped role does not see library tests.
TENANT_COLS = {
    # MySQL
    "organizations": "id", "users": "organization_id", "classes": "organization_id",
    "tests": "organization_id", "test_assignments": "organization_id", "attempts": "organization_id",
    # PostgreSQL
    "contracts": "organization_id", "invoices": "organization_id", "payments": "organization_id",
    "support_tickets": "organization_id", "crm_accounts": "organization_id",
    "content_licenses": "organization_id",
    # Redshift stand-in
    "fact_attempt": "organization_id", "fact_response": "organization_id",
    "daily_org_usage": "organization_id", "proctoring_events": "organization_id",
    "candidate_funnel": "organization_id",
}
# Tenant data with no organization column: the row filter cannot scope it, so scoped roles may not
# read it at all (fail closed). Use fact_response (warehouse) for per-org response questions.
UNSCOPABLE = {"responses"}
SCOPED_ROLES = ("csm", "regional_manager")


def _url(engine: str) -> str:
    env, default = RO_URLS[engine]
    return os.environ.get(env, default)


def _msg(e: BaseException) -> str:
    """One line, no traceback."""
    lines = str(e).strip().splitlines()
    return f"{type(e).__name__}: {lines[0][:300] if lines else ''}"


def _fail(engine, error: str, elapsed_ms: int = 0) -> ExecResult:
    kw = dict(columns=[], rows=[], row_count=0, elapsed_ms=elapsed_ms, engine=engine, error=error)
    try:
        return ExecResult(**kw)
    except Exception:  # unknown engine name: keep the never-raise promise
        return ExecResult.model_construct(**kw)


def _connect(engine: str, timeout_s: float):
    """Connection on the `ro` role, session already read-only with a statement timeout."""
    u = urlparse(_url(engine))
    ms = max(1, int(timeout_s * 1000))
    if engine == "mysql":
        con = pymysql.connect(
            host=u.hostname, port=u.port or 3306, user=u.username, password=u.password,
            database=u.path.lstrip("/"), connect_timeout=CONNECT_TIMEOUT_S,
            read_timeout=timeout_s + 2, write_timeout=timeout_s + 2,  # socket backstop
            autocommit=True, cursorclass=pymysql.cursors.SSCursor,  # stream rows, do not buffer all
        )
        with con.cursor() as cur:
            cur.execute("SET SESSION TRANSACTION READ ONLY")
            cur.execute(f"SET SESSION max_execution_time = {ms}")
        return con
    con = psycopg.connect(_url(engine), connect_timeout=CONNECT_TIMEOUT_S, autocommit=True)
    con.execute("SET default_transaction_read_only = on")
    con.execute(f"SET statement_timeout = {ms}")
    return con


def _is_timeout(e: Exception) -> bool:
    if isinstance(e, psycopg.errors.QueryCanceled):
        return True
    # 3024: max_execution_time exceeded. 2013: socket read timeout (backstop).
    return isinstance(e, pymysql.err.OperationalError) and e.args and e.args[0] in (3024, 2013)


def _run(engine: Engine, sql: str, timeout_s: float, row_cap: int) -> ExecResult:
    """Run raw SQL on the read-only connection. No guard, no row filter: tests and `execute` only."""
    try:
        con = _connect(engine, timeout_s)
    except Exception as e:
        return _fail(engine, f"database unavailable ({engine}): {_msg(e)}")
    t0 = time.monotonic()
    try:
        if engine == "mysql":
            cur = con.cursor()
            cur.execute(sql)
            columns = [d[0] for d in cur.description or []]
            rows = [list(r) for r in cur.fetchmany(row_cap + 1)] if cur.description else []
        else:
            with con.transaction():  # new transaction, so default_transaction_read_only applies
                cur = con.cursor()
                columns, rows = [], []
                for row in cur.stream(sql):  # single-row mode: stop after row_cap + 1
                    columns = columns or [d.name for d in cur.description]
                    rows.append(list(row))
                    if len(rows) > row_cap:
                        break
                columns = columns or [d.name for d in cur.description or []]
                raise _Done  # roll back: nothing a read can leave behind is kept
    except _Done:
        pass
    except Exception as e:
        elapsed = int((time.monotonic() - t0) * 1000)
        if _is_timeout(e):
            return _fail(engine, f"timeout: query ran longer than {timeout_s:g} s", elapsed)
        return _fail(engine, f"database error ({engine}): {_msg(e)}", elapsed)
    finally:
        try:
            # pymysql would read every unread row on cleanup; closing the socket drops them instead.
            if getattr(con, "_result", None) is not None:
                con._result.unbuffered_active = False
            con.close()
        except Exception:
            pass
    elapsed_s = time.monotonic() - t0
    # MySQL ends an interrupted SLEEP() without an error, so a query that used up the whole
    # budget may hold a partial answer. Fail closed.
    if elapsed_s >= timeout_s:
        return _fail(engine, f"timeout: query ran longer than {timeout_s:g} s", int(elapsed_s * 1000))
    error = None
    if len(rows) > row_cap:
        rows = rows[:row_cap]
        error = f"truncated: result has more than {row_cap} rows, only the first {row_cap} are returned"
    return ExecResult(columns=columns, rows=rows, row_count=len(rows),
                      elapsed_ms=int(elapsed_s * 1000), engine=engine, error=error)


class _Done(Exception):
    pass


def _prepare(engine: Engine, sql: str, user: User) -> tuple[str | None, str | None]:
    """Return (sql to run, None) or (None, reason)."""
    if engine not in ENGINE_TABLES:
        return None, f"unknown engine {engine!r}"
    # Only this engine's tables: a table of another engine is rejected (cross-engine goes via 6.6).
    verdict = check_sql(sql, engine, set(ENGINE_TABLES[engine]))
    if not verdict.ok:
        return None, f"rejected by guard: {verdict.reason}"
    if user.role in SCOPED_ROLES:
        tree = sqlglot.parse_one(sql, read="redshift" if engine == "redshift" else engine)
        bad = sorted({t.name.lower() for t in _real_tables(tree)} & UNSCOPABLE)
        if bad:
            return None, f"access denied: role {user.role} may not read {', '.join(bad)} (no organization column)"
    try:
        final = apply_rls(sql, engine, user, TENANT_COLS)
    except ValueError as e:
        return None, f"access denied: {e}"
    if engine == "redshift":
        # ponytail: the stand-in is PostgreSQL, so Redshift-only runtime errors (unsupported
        # functions, type rules) are not caught here. Swap in a real Redshift connection to catch them.
        final = sqlglot.transpile(final, read="redshift", write="postgres")[0]
    return final, None


def execute(engine: Engine, sql: str, user: User, question: str = "",
            timeout_s: float = 10.0, row_cap: int = 10_000) -> ExecResult:
    final = None
    try:
        final, reason = _prepare(engine, sql, user)
        res = _fail(engine, reason) if reason else _run(engine, final, timeout_s, row_cap)
    except Exception as e:
        res = _fail(engine, f"execution error: {_msg(e)}")
    try:
        AuditLog(os.environ.get("QUERYPAL_AUDIT_PATH", "data/audit.db")).append(
            user, question, str(final if final is not None else sql), str(engine), res.row_count)
    except Exception as e:
        # No audit row, no answer.
        return _fail(engine, f"audit failed, result withheld: {_msg(e)}", res.elapsed_ms)
    return res
