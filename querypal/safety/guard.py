"""Static SQL guardrail (spec 6.4 step 1). Allowlist on the sqlglot AST, never a keyword scan.

Accepts exactly one SELECT / set operation (UNION, INTERSECT, EXCEPT), optionally with a leading
WITH, reading only tables in `allowed_tables`. Everything else is rejected. Never raises.
"""
import sqlglot
from sqlglot import exp

from querypal.contracts import Engine, Verdict

DIALECTS = {"mysql": "mysql", "postgres": "postgres", "redshift": "redshift"}
MAX_LEN = 20_000

# Any node of these types anywhere in the tree rejects the query.
# exp.Into: SELECT ... INTO table/@var/OUTFILE. exp.Lock: FOR UPDATE / FOR SHARE / LOCK IN SHARE MODE.
FORBIDDEN_NODES = (
    exp.DML, exp.DDL, exp.Command, exp.Into, exp.Lock, exp.Copy, exp.Set, exp.Pragma,
    exp.Transaction, exp.Commit, exp.Rollback, exp.Use, exp.Merge, exp.Describe,
    exp.SessionParameter, exp.Parameter,  # @@version, @var, $1: server config and session state
)
# Names are matched on the source name (unknown functions) and on sqlglot's canonical name
# (known functions: VERSION() -> current_version, DATABASE() -> current_schema).
DENY_FUNCS = {
    "current_version", "current_schema", "current_database", "current_catalog",
    "sleep", "benchmark", "load_file", "get_lock", "release_lock", "release_all_locks",
    "master_pos_wait", "source_pos_wait", "wait_for_executed_gtid_set", "sys_exec", "sys_eval",
    "current_setting", "set_config", "nextval", "setval", "currval", "lastval", "txid_current",
    "version", "user", "current_user", "session_user", "system_user", "database", "schema",
}
# pg_* covers pg_sleep, pg_read_file, pg_ls_dir, pg_terminate_backend, pg_advisory_lock, ...
# *_to_xml* covers query_to_xml & co, which run arbitrary SQL text past this guard.
DENY_FUNC_PREFIXES = ("pg_", "lo_", "dblink", "xp_", "sp_")
DENY_FUNC_PARTS = ("_to_xml",)
SYSTEM_SCHEMAS = {"information_schema", "pg_catalog", "mysql", "performance_schema", "sys", "pg_toast"}
SYSTEM_TABLE_PREFIXES = ("pg_", "stl_", "stv_", "svl_", "svv_", "sys_")


def _no(reason: str) -> Verdict:
    return Verdict(ok=False, reason=reason, confidence=1.0)


def _func_name(f: exp.Func) -> str:
    return (f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower()


def _is_cte_ref(table: exp.Table) -> bool:
    """True if this bare table name points at a CTE visible from where it is used."""
    name = table.name.lower()
    node = table
    while node.parent is not None:
        parent = node.parent
        if isinstance(parent, exp.With):
            # Inside CTE k: only earlier CTEs are visible, plus itself when RECURSIVE.
            ctes = parent.expressions
            k = next(i for i, c in enumerate(ctes) if c is node)
            visible = ctes[: k + 1] if parent.args.get("recursive") else ctes[:k]
            if any(c.alias_or_name.lower() == name for c in visible):
                return True
        elif isinstance(parent.args.get("with_"), exp.With) and node is not parent.args["with_"]:
            if any(c.alias_or_name.lower() == name for c in parent.args["with_"].expressions):
                return True
        node = parent
    return False


def check_sql(sql: str, engine: Engine, allowed_tables: set[str]) -> Verdict:
    try:
        return _check(sql, engine, allowed_tables)
    except sqlglot.errors.SqlglotError as e:  # ParseError, TokenError
        return _no(f"SQL does not parse in {engine!r}: {str(e)[:200]}")
    except Exception as e:  # RecursionError on deep nesting, odd input types, sqlglot bugs.
        return _no(f"guard error: {type(e).__name__}")


def _check(sql: str, engine: Engine, allowed_tables: set[str]) -> Verdict:
    if not isinstance(sql, str) or not sql.strip():
        return _no("empty or non-text SQL")
    if len(sql) > MAX_LEN:
        return _no(f"SQL longer than {MAX_LEN} characters")
    if engine not in DIALECTS:
        return _no(f"unknown engine {engine!r}")
    if any(ord(c) < 32 and c not in "\t\n\r" for c in sql):
        return _no("control character in SQL")
    dialect = DIALECTS[engine]

    tokens = sqlglot.Dialect.get_or_raise(dialect).tokenize(sql)
    if any(t.comments for t in tokens):
        return _no("comments are not allowed")

    statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    if len(statements) != 1:
        return _no("exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        return _no(f"only SELECT is allowed, got {tree.key.upper()}")

    allowed = {t.lower() for t in allowed_tables}
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            return _no(f"forbidden clause: {node.key.upper()}")
        if isinstance(node, exp.Func):
            name = _func_name(node)
            if (
                name in DENY_FUNCS
                or name.startswith(DENY_FUNC_PREFIXES)
                or any(p in name for p in DENY_FUNC_PARTS)
            ):
                return _no(f"function not allowed: {name}")
        if isinstance(node, exp.Table):
            if not isinstance(node.this, exp.Identifier):
                return _no("table functions are not allowed")
            parts = [p.name.lower() for p in node.parts]
            full = ".".join(parts)
            if any(p in SYSTEM_SCHEMAS for p in parts[:-1]) or parts[-1].startswith(SYSTEM_TABLE_PREFIXES):
                return _no(f"system table not allowed: {full}")
            if len(parts) == 1 and _is_cte_ref(node):
                continue
            if full not in allowed:
                return _no(f"table not allowed: {full}")
    return Verdict(ok=True, reason="single read-only SELECT", confidence=1.0)


if __name__ == "__main__":
    t = {"users"}
    assert check_sql("SELECT 'a;b' FROM users", "postgres", t).ok
    assert not check_sql("SELECT 1; DROP TABLE users", "postgres", t).ok
    assert not check_sql("WITH d AS (DELETE FROM users RETURNING *) SELECT * FROM d", "postgres", t).ok
    print("guard self-check ok")
