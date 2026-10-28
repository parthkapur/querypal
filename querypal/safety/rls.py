"""Row-level access (spec 6.5). Rewrites the AST so every tenant table is read through a filter.

Each real reference to a tenant table `t` becomes `(SELECT * FROM t WHERE <col> IN (<scope>)) AS <alias>`.
The filter sits inside the table scope, so no outer WHERE, OR, join or UNION can widen it.
Run this after the guard: the guard has already rejected everything that is not one SELECT.

Roles:
- finance: all rows, SQL returned unchanged.
- csm: rows of user.org_scope only.
- regional_manager: rows of user.org_scope only. The caller must resolve user.region to its
  organization ids and put them in org_scope. No resolved ids -> zero rows (fail closed).
- content: no financial tables (ValueError lists them). Other tables are not row-filtered,
  because content staff work on item statistics across all customers (spec 6.5).
"""
import sqlglot
from sqlglot import exp

from querypal.contracts import Engine, User
from querypal.safety.guard import DIALECTS, _is_cte_ref

FINANCIAL_TABLES = {"invoices", "payments", "contracts", "plans", "crm_accounts"}
# Tables where a NULL tenant column means shared EduTest content (tests.organization_id for library tests).
# Scoped users keep those rows; hiding them would silently drop rows from joins.
SHARED_NULL_TABLES = {"tests"}


def _real_tables(tree: exp.Expression) -> list[exp.Table]:
    return [t for t in tree.find_all(exp.Table) if not (len(t.parts) == 1 and _is_cte_ref(t))]


def apply_rls(sql: str, engine: Engine, user: User, tenant_cols: dict[str, str]) -> str:
    if user.role == "finance":
        return sql
    if user.role not in ("csm", "regional_manager", "content"):
        raise ValueError(f"unknown role {user.role!r}")
    dialect = DIALECTS[engine]
    statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    if len(statements) != 1:
        raise ValueError("row-level filter needs exactly one statement")
    tree = statements[0]
    tables = _real_tables(tree)

    if user.role == "content":
        denied = sorted({t.name.lower() for t in tables} & FINANCIAL_TABLES)
        if denied:
            raise ValueError(f"role content may not read financial tables: {', '.join(denied)}")
        return tree.sql(dialect=dialect)

    cols = {k.lower(): v for k, v in tenant_cols.items()}
    scope = sorted(set(user.org_scope))
    for t in tables:
        col = cols.get(t.name.lower())
        if col is None:
            continue
        shared = exp.column(col).is_(exp.null())
        if scope:
            cond = exp.column(col).isin(*(exp.Literal.number(int(o)) for o in scope))
            if t.name.lower() in SHARED_NULL_TABLES:
                cond = exp.Paren(this=exp.or_(cond, shared))
        elif t.name.lower() in SHARED_NULL_TABLES:
            cond = shared
        else:
            cond = exp.EQ(this=exp.Literal.number(1), expression=exp.Literal.number(0))
        alias = t.args.get("alias") or exp.TableAlias(this=exp.to_identifier(t.name))
        bare = t.copy()
        bare.set("alias", None)
        t.replace(exp.Subquery(this=exp.select("*").from_(bare).where(cond), alias=alias.copy()))
    return tree.sql(dialect=dialect)
