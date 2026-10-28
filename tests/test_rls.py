import duckdb
import pytest

from querypal.contracts import User
from querypal.safety.rls import apply_rls

TENANT = {"organizations": "id", "users": "organization_id", "invoices": "organization_id"}


@pytest.fixture
def db():
    con = duckdb.connect()
    con.execute("CREATE TABLE organizations (id INT, name TEXT)")
    con.execute("INSERT INTO organizations VALUES (1,'a'),(2,'b'),(3,'c'),(4,'d')")
    con.execute("CREATE TABLE users (id INT, organization_id INT, name TEXT)")
    con.execute("INSERT INTO users VALUES (10,1,'u1'),(20,2,'u2'),(30,3,'u3'),(40,4,'u4')")
    con.execute("CREATE TABLE invoices (id INT, organization_id INT, amount INT)")
    con.execute("INSERT INTO invoices VALUES (100,1,5),(200,2,6),(300,3,7),(400,4,8)")
    con.execute("CREATE TABLE tests (id INT, title TEXT)")  # not a tenant table
    con.execute("INSERT INTO tests VALUES (1,'t')")
    return con


CSM = User(id="c", role="csm", org_scope=[1, 2])


def orgs(db, sql, user=CSM):
    rows = db.execute(apply_rls(sql, "postgres", user, TENANT)).fetchall()
    return {r[0] for r in rows}


def test_csm_scope(db):
    assert orgs(db, "SELECT organization_id FROM users") == {1, 2}
    assert orgs(db, "SELECT id FROM organizations") == {1, 2}


def test_filter_in_join_cte_subquery(db):
    join = "SELECT o.id FROM users u JOIN organizations o ON o.id = u.organization_id"
    assert orgs(db, join) == {1, 2}
    # Right side of a LEFT JOIN is filtered too: foreign orgs show as NULL, never as data.
    left = "SELECT i.organization_id FROM tests t LEFT JOIN invoices i ON 1=1"
    assert orgs(db, left) == {1, 2}
    cte = "WITH x AS (SELECT * FROM invoices) SELECT organization_id FROM x"
    assert orgs(db, cte) == {1, 2}
    sub = "SELECT organization_id FROM (SELECT * FROM users) s"
    assert orgs(db, sub) == {1, 2}
    where_sub = "SELECT id FROM tests WHERE EXISTS (SELECT 1 FROM users WHERE organization_id = 3)"
    assert orgs(db, where_sub) == set()
    scalar = "SELECT (SELECT SUM(amount) FROM invoices) FROM tests"
    assert orgs(db, scalar) == {11}
    union = "SELECT organization_id FROM users UNION SELECT organization_id FROM invoices"
    assert orgs(db, union) == {1, 2}


def test_or_one_equals_one(db):
    assert orgs(db, "SELECT organization_id FROM users WHERE 1=1 OR organization_id = 3") == {1, 2}
    assert orgs(db, "SELECT organization_id FROM users WHERE organization_id IN (3, 4) OR TRUE") == {1, 2}


def test_alias_qualified_and_quoted_names(db):
    assert orgs(db, "SELECT u.organization_id FROM users AS u WHERE u.id > 0") == {1, 2}
    assert orgs(db, "SELECT users.organization_id FROM users") == {1, 2}
    assert orgs(db, 'SELECT organization_id FROM "users"') == {1, 2}
    assert orgs(db, "SELECT organization_id FROM main.users") == {1, 2}
    assert orgs(db, "SELECT organization_id FROM USERS") == {1, 2}


def test_cte_named_like_tenant_table_still_filtered(db):
    # The CTE named "users" reads the real invoices table, which is filtered.
    sql = "WITH users AS (SELECT organization_id FROM invoices) SELECT organization_id FROM users"
    assert orgs(db, sql) == {1, 2}


def test_empty_scope(db):
    user = User(id="c", role="csm", org_scope=[])
    assert db.execute(apply_rls("SELECT * FROM users", "postgres", user, TENANT)).fetchall() == []


def test_finance_unchanged():
    sql = "SELECT * FROM invoices WHERE 1=1"
    assert apply_rls(sql, "mysql", User(id="f", role="finance"), TENANT) == sql


def test_non_tenant_table_not_filtered(db):
    assert orgs(db, "SELECT id FROM tests") == {1}


def test_regional_manager_uses_resolved_org_scope(db):
    rm = User(id="r", role="regional_manager", region="EU", org_scope=[3])
    assert orgs(db, "SELECT organization_id FROM users", rm) == {3}
    # Region not resolved to organizations yet: fail closed, zero rows.
    rm_empty = User(id="r", role="regional_manager", region="EU")
    assert orgs(db, "SELECT organization_id FROM users", rm_empty) == set()


def test_content_denied_financial_tables():
    content = User(id="x", role="content")
    with pytest.raises(ValueError, match="invoices"):
        apply_rls("SELECT o.id FROM organizations o JOIN invoices i ON i.organization_id = o.id", "postgres", content, TENANT)
    with pytest.raises(ValueError, match="payments"):
        apply_rls("SELECT 1 FROM tests WHERE id IN (SELECT id FROM payments)", "postgres", content, TENANT)
    with pytest.raises(ValueError, match="crm_accounts"):
        apply_rls("WITH c AS (SELECT * FROM public.crm_accounts) SELECT * FROM c", "postgres", content, TENANT)


def test_content_sees_non_financial_tables(db):
    content = User(id="x", role="content")
    assert orgs(db, "SELECT organization_id FROM users", content) == {1, 2, 3, 4}


@pytest.mark.parametrize("engine", ["mysql", "postgres", "redshift"])
def test_each_dialect_rewrites(engine):
    out = apply_rls("SELECT * FROM users u", engine, CSM, TENANT)
    assert "IN (1, 2)" in out and "u" in out


def test_unparseable_sql_raises():
    with pytest.raises(Exception):
        apply_rls("SELECT 1; SELECT 2", "postgres", CSM, TENANT)


def test_shared_rows_with_null_tenant_stay_visible():
    # tests.organization_id is NULL for EduTest library tests. A scoped join must not lose them.
    con = duckdb.connect()
    con.execute("CREATE TABLE tests (id INT, organization_id INT)")
    con.execute("INSERT INTO tests VALUES (1,1),(2,3),(3,NULL)")
    sql = apply_rls("SELECT id FROM tests", "mysql", CSM, {"tests": "organization_id"})
    assert {r[0] for r in con.execute(sql).fetchall()} == {1, 3}  # org 1 and the shared NULL row; org 3 hidden
