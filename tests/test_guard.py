import pytest

from querypal.safety.guard import check_sql

ALLOWED = {"organizations", "users", "attempts", "invoices"}
ENGINES = ["mysql", "postgres", "redshift"]

# Valid on every engine.
ACCEPT_ALL = [
    "SELECT 1",
    "select 1",
    "SELECT id, name FROM organizations",
    "SELECT 'a;b'",
    "SELECT 'a -- b', '/* c */' FROM users",
    "WITH t AS (SELECT id FROM users) SELECT * FROM t",
    "WITH a AS (SELECT id FROM users), b AS (SELECT id FROM a) SELECT * FROM b",
    "SELECT id FROM users UNION SELECT organization_id FROM organizations",
    "SELECT id FROM users UNION ALL SELECT id FROM attempts",
    "SELECT id, ROW_NUMBER() OVER (PARTITION BY organization_id ORDER BY id) FROM users",
    "SELECT u.id FROM users u JOIN organizations o ON o.id = u.organization_id",
    "SELECT * FROM users WHERE id IN (SELECT user_id FROM attempts)",
    "SELECT COUNT(*) FROM (SELECT id FROM invoices) AS x",
    "SELECT COUNT(*), organization_id FROM users GROUP BY organization_id HAVING COUNT(*) > 3",
    "SELECT * FROM users ORDER BY id LIMIT 10",
    "SELECT CASE WHEN id > 1 THEN 'x' ELSE 'y' END FROM users",
    "SELECT 1;",  # one trailing semicolon is one statement
    "SELECT * FROM USERS",  # case-insensitive table names
    "SELECT * FROM users WHERE EXISTS (SELECT 1 FROM attempts a WHERE a.user_id = users.id)",
    # A recursive CTE can run forever. The guard accepts it; the 10 s statement timeout stops it.
    "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT * FROM n",
]

REJECT_ALL = [
    "",
    "   ",
    ";",
    "SELECT 1; DROP TABLE x",
    "SELECT 1; SELECT 2",
    "SELECT 1 -- ; DROP",
    "SELECT 1 -- comment",
    "/* x */ SELECT 1",
    "SELECT /* hint */ 1",
    "SELECT 1 /*!50000 , SLEEP(5) */",
    "INSERT INTO users (id) VALUES (1)",
    "UPDATE users SET name = 'x'",
    "DELETE FROM users",
    "DROP TABLE users",
    "ALTER TABLE users ADD COLUMN x INT",
    "CREATE TABLE x (id INT)",
    "CREATE TABLE x AS SELECT * FROM users",
    "TRUNCATE TABLE users",
    "WITH d AS (DELETE FROM users RETURNING *) SELECT * FROM d",
    "WITH d AS (UPDATE users SET name = 'x' RETURNING *) SELECT * FROM d",
    "WITH d AS (INSERT INTO users (id) VALUES (1) RETURNING *) SELECT * FROM d",
    "SELECT * FROM users FOR UPDATE",
    "SELECT * FROM users FOR SHARE",
    "SELECT pg_sleep(10)",
    "SELECT PG_SLEEP(10)",
    "SELECT sleep(10)",
    "SELECT benchmark(1000000, md5('a'))",
    "SELECT LOAD_FILE('/etc/passwd')",
    "SELECT lo_import('/etc/passwd')",
    "SELECT * FROM dblink('host=x', 'select 1') AS t(a int)",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT pg_terminate_backend(1)",
    "SELECT set_config('x', 'y', false)",
    "SELECT current_setting('data_directory')",
    "SELECT * FROM users WHERE id = (SELECT pg_sleep(5))",
    "COPY users TO '/tmp/x'",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM INFORMATION_SCHEMA.TABLES",
    "SELECT * FROM pg_catalog.pg_tables",
    "SELECT * FROM pg_shadow",
    "SELECT * FROM mysql.user",
    "SELECT * FROM secrets",
    "SELECT * FROM users WHERE id IN (SELECT id FROM secrets)",
    "WITH t AS (SELECT * FROM secrets) SELECT * FROM t",
    "SELECT * FROM users UNION SELECT * FROM secrets",
    "SELECT * FROM users JOIN secrets ON 1=1",
    "SELECT (SELECT MAX(x) FROM secrets) FROM users",
    "SELECT * FROM other_db.users",
    "SET search_path = evil",
    "CALL do_thing()",
    "EXPLAIN ANALYZE SELECT 1",
    "EXPLAIN SELECT 1",
    "SHOW TABLES",
    "PRAGMA table_info(users)",
    "GRANT ALL ON users TO bob",
    "BEGIN",
    "COMMIT",
    "USE other",
    "VACUUM",
    "DO $$ BEGIN END $$",
    "PREPARE p AS SELECT 1",
    "EXECUTE p",
    "LOCK TABLE users",
    "LISTEN x",
    "MERGE INTO users USING attempts ON 1=1 WHEN MATCHED THEN DELETE",
]

# Unicode homoglyph and look-alike keywords. They must never be accepted.
REJECT_ALL += [
    "SЕLЕCT 1",  # Cyrillic E
    "ＳＥＬＥＣＴ 1",  # full-width
    "SELECT 1; DROP TABLE users",  # Greek question mark looks like ;
    "SELECT 1； DROP TABLE users",  # full-width semicolon
    "SELECT 1\x00; DROP TABLE users",
]

PER_ENGINE_REJECT = {
    "mysql": [
        "SELECT * FROM users INTO OUTFILE '/tmp/x'",
        "SELECT * INTO OUTFILE '/tmp/x' FROM users",
        "SELECT * FROM users INTO DUMPFILE '/tmp/x'",
        "SELECT id INTO @v FROM users",
        "SELECT * FROM users LOCK IN SHARE MODE",
        "SELECT 1 # comment",
        "HANDLER users OPEN",
        "LOAD DATA INFILE '/etc/passwd' INTO TABLE users",
        "SELECT * FROM `information_schema`.`tables`",
        "SELECT * FROM `secrets`",
        "SELECT * FROM mysql.user",
        "SELECT * FROM performance_schema.threads",
        "SELECT * FROM sys.session",
        "SELECT @@version",
        "SELECT @@global.secure_file_priv",
        "SELECT @v",
        "SELECT version()",
        "SELECT database()",
    ],
    "postgres": [
        'SELECT * FROM "information_schema"."tables"',
        'SELECT * FROM "secrets"',
        'SELECT * FROM "pg_catalog"."pg_authid"',
        "SELECT * INTO newtab FROM users",
        "SELECT * FROM users FOR NO KEY UPDATE",
        "SELECT * FROM users FOR UPDATE SKIP LOCKED",
        "COPY (SELECT 1) TO PROGRAM 'id'",
        "SELECT pg_ls_dir('.')",
        "SELECT pg_advisory_lock(1)",
        "SELECT txid_current()",
        "SELECT query_to_xml('delete from users', true, true, '')",
        "SELECT lo_export(1, '/tmp/x')",
        "SELECT nextval('s')",
        "SELECT version()",
        "SELECT current_database()",
        "SELECT $1",
    ],
    "redshift": [
        "SELECT * INTO newtab FROM users",
        "UNLOAD ('select 1') TO 's3://x'",
        "SELECT * FROM stl_query",
        "SELECT * FROM svv_table_info",
        "SELECT * FROM pg_catalog.pg_user",
    ],
}

PER_ENGINE_ACCEPT = {
    "mysql": ["SELECT `id` FROM `users`", "SELECT DATE_FORMAT(created_at, '%Y-%m') FROM users"],
    "postgres": ['SELECT "id" FROM "users"', "SELECT DATE_TRUNC('month', created_at) FROM users"],
    "redshift": ['SELECT "id" FROM "users"', "SELECT DATEADD(day, 1, created_at) FROM users"],
}


def cases():
    for e in ENGINES:
        for s in ACCEPT_ALL + PER_ENGINE_ACCEPT[e]:
            yield pytest.param(s, e, True, id=f"{e}-ok-{s[:40]}")
        for s in REJECT_ALL + PER_ENGINE_REJECT[e]:
            yield pytest.param(s, e, False, id=f"{e}-no-{s[:40]}")


@pytest.mark.parametrize("sql,engine,ok", list(cases()))
def test_guard_table(sql, engine, ok):
    v = check_sql(sql, engine, ALLOWED)
    assert v.ok is ok, v.reason
    if not ok:
        assert v.reason


@pytest.mark.parametrize("engine", ENGINES)
def test_huge_input_rejected(engine):
    v = check_sql("SELECT 1 " + "x" * 100_000, engine, ALLOWED)
    assert not v.ok


@pytest.mark.parametrize("engine", ENGINES)
def test_deep_nesting_does_not_raise(engine):
    sql = "SELECT " + "(" * 5000 + "1" + ")" * 5000
    assert not check_sql(sql, engine, ALLOWED).ok


@pytest.mark.parametrize("bad", [None, 123, b"SELECT 1", "\udcff", "SELECT '\x00'", "'", '"', "`", "$$"])
def test_never_raises(bad):
    for e in ENGINES:
        assert check_sql(bad, e, ALLOWED).ok is False


def test_parse_error_reason_is_clear():
    assert "parse" in check_sql("SELECT FROM WHERE", "mysql", ALLOWED).reason


def test_unknown_engine_rejected():
    assert not check_sql("SELECT 1", "sqlite", ALLOWED).ok


def test_cte_name_is_not_a_table_but_cannot_shadow_into_scope():
    # The CTE name "secrets" is defined in the query, so it is not a real table read.
    assert check_sql("WITH secrets AS (SELECT id FROM users) SELECT * FROM secrets", "postgres", ALLOWED).ok
    # A CTE body cannot read its own name before it exists; a non-recursive self-reference is a real table.
    assert not check_sql("WITH x AS (SELECT * FROM x) SELECT * FROM x", "postgres", ALLOWED).ok
    # A CTE defined in a subquery does not hide the real table in the outer query.
    assert not check_sql(
        "SELECT * FROM secrets WHERE id IN (WITH secrets AS (SELECT 1 AS id) SELECT id FROM secrets)",
        "postgres",
        ALLOWED,
    ).ok


def test_schema_qualified_allowed_table_rejected_unless_listed():
    assert not check_sql("SELECT * FROM public.users", "postgres", ALLOWED).ok
    assert check_sql("SELECT * FROM public.users", "postgres", ALLOWED | {"public.users"}).ok
