"""Catalog: real tables and columns read from the live databases (read-only users) + checked-in descriptions.

`python -m querypal.catalog.profile` rebuilds querypal/catalog/catalog.json.
"""
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import yaml

from querypal.contracts import Column, Engine, Table

HERE = Path(__file__).parent
# Same values as .env.example. The copilot only ever uses the read-only users.
URLS = {
    "mysql": ("MYSQL_RO_URL", "mysql://ro:ro@127.0.0.1:3306/querypal"),
    "postgres": ("PG_RO_URL", "postgresql://ro:ro@127.0.0.1:5432/querypal"),
    "redshift": ("RS_RO_URL", "postgresql://ro:ro@127.0.0.1:5433/querypal"),
}
SAMPLE_TYPES = ("varchar", "char", "text", "tinyint", "bool", "int", "smallint", "integer")
MAX_SAMPLES = 15


def connect(engine: Engine):
    """Open a read-only DB-API connection. Raises OSError (connection refused) or a driver error if the DB is down."""
    env, default = URLS[engine]
    url = os.environ.get(env, default)
    if engine == "mysql":
        import pymysql

        u = urlparse(url)
        try:
            return pymysql.connect(host=u.hostname, port=u.port or 3306, user=u.username, password=u.password,
                                   database=u.path.lstrip("/"), connect_timeout=5)
        except pymysql.err.OperationalError as e:
            raise OSError(str(e)) from e
    import psycopg

    try:
        return psycopg.connect(url, connect_timeout=5)
    except psycopg.OperationalError as e:  # one exception type for callers: "database not reachable"
        raise OSError(str(e)) from e


def _columns(engine: Engine, cur) -> dict[str, list[tuple[str, str]]]:
    if engine == "mysql":
        cur.execute("SELECT table_name, column_name, column_type FROM information_schema.columns "
                    "WHERE table_schema = DATABASE() ORDER BY table_name, ordinal_position")
    else:
        cur.execute("SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
                    "JOIN pg_class c ON c.oid = a.attrelid JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = 'public' AND c.relkind = 'r' AND a.attnum > 0 AND NOT a.attisdropped "
                    "ORDER BY c.relname, a.attnum")
    out: dict[str, list[tuple[str, str]]] = {}
    for t, c, ty in cur.fetchall():
        out.setdefault(t, []).append((c, ty.replace("timestamp without time zone", "timestamp")))
    return out


def _samples(engine: Engine, cur, table: str, col: str, ty: str) -> list[str]:
    """Distinct values of a low-cardinality column. Never for keys or email (PII); more than MAX_SAMPLES values = no samples."""
    if not ty.startswith(SAMPLE_TYPES) or col == "id" or col.endswith(("_id", "_key")) or col == "email":
        return []
    q = '`' if engine == "mysql" else '"'
    cur.execute(f"SELECT DISTINCT {q}{col}{q} FROM {q}{table}{q} WHERE {q}{col}{q} IS NOT NULL LIMIT {MAX_SAMPLES + 1}")
    vals = [str(r[0]) for r in cur.fetchall()]
    return sorted(vals) if len(vals) <= MAX_SAMPLES else []


def build_catalog(out: str | None = None) -> list[Table]:
    """Read every table from the three live databases, sample values, add descriptions.yaml text, write catalog.json."""
    desc = yaml.safe_load((HERE / "descriptions.yaml").read_text())
    found: dict[str, Table] = {}
    for engine in URLS:
        con = connect(engine)
        try:
            cur = con.cursor()
            for table, cols in _columns(engine, cur).items():
                d = desc.get(table)
                if d is None:
                    raise KeyError(f"{engine}.{table} has no entry in descriptions.yaml")
                missing = [c for c, _ in cols if c not in d["columns"]] + [c for c in d["columns"] if c not in dict(cols)]
                if missing:
                    raise KeyError(f"{table}: columns out of sync with descriptions.yaml: {missing}")
                found[table] = Table(
                    name=table, engine=engine, description=" ".join(d["description"].split()),
                    freshness="daily" if engine == "redshift" else "live",  # warehouse is loaded nightly
                    columns=[Column(name=c, type=ty, description=d["columns"][c], samples=_samples(engine, cur, table, c, ty))
                             for c, ty in cols])
        finally:
            con.close()
    gone = set(desc) - set(found)
    if gone:
        raise KeyError(f"descriptions.yaml names tables that are not in any database: {sorted(gone)}")
    tables = [found[t] for t in desc]  # order of descriptions.yaml
    Path(out or HERE / "catalog.json").write_text(json.dumps([t.model_dump() for t in tables], indent=1) + "\n")
    return tables


def load_catalog(path: str = "querypal/catalog/catalog.json") -> list[Table]:
    p = Path(path)
    if not p.exists() and not p.is_absolute():
        p = HERE.parent.parent / path  # run from any folder
    return [Table(**t) for t in json.loads(p.read_text())]


if __name__ == "__main__":
    print(f"wrote {len(build_catalog())} tables")
