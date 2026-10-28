"""Load the CSVs into the 3 engines and create the read-only role `ro`/`ro` on each.

CLI: python -m querypal.data.load --scale 1.0 --seed 7 [--out data/csv]
Uses the admin URLs (MYSQL_URL, PG_URL, RS_URL), defaults from .env.example. Re-running drops and rebuilds all tables.
"""
import argparse
import os
import re
from pathlib import Path
from urllib.parse import urlparse

import psycopg
import pymysql

from querypal.data.generate import ENGINE_TABLES, generate

HERE = Path(__file__).parent
URLS = {"mysql": ("MYSQL_URL", "mysql://root:querypal@127.0.0.1:3306/querypal"),
        "postgres": ("PG_URL", "postgresql://postgres:querypal@127.0.0.1:5432/querypal"),
        "redshift": ("RS_URL", "postgresql://postgres:querypal@127.0.0.1:5433/querypal")}


def _stmts(engine: str) -> list[str]:
    sql = re.sub(r"--[^\n]*", "", (HERE / f"ddl_{engine}.sql").read_text())
    return [s.strip() for s in sql.split(";") if s.strip()]


def _cols(csv_path: Path) -> str:
    return csv_path.open().readline().strip()


def _load_mysql(out: Path, url: str) -> dict[str, int]:
    u = urlparse(url)
    db = u.path[1:]
    con = pymysql.connect(host=u.hostname, port=u.port, user=u.username, password=u.password, database=db,
                          local_infile=True, autocommit=True)
    cur = con.cursor()
    cur.execute("SET FOREIGN_KEY_CHECKS=0")  # users and classes point at each other
    cur.execute("SET UNIQUE_CHECKS=0")
    for s in _stmts("mysql"):
        cur.execute(s)
    for t in ENGINE_TABLES["mysql"]:
        p = out / f"{t}.csv"
        cur.execute(f"LOAD DATA LOCAL INFILE '{p}' INTO TABLE {t} CHARACTER SET utf8mb4 FIELDS TERMINATED BY ',' "
                    f"OPTIONALLY ENCLOSED BY '\"' LINES TERMINATED BY '\\n' IGNORE 1 LINES ({_cols(p)})")
    cur.execute("CREATE USER IF NOT EXISTS 'ro'@'%' IDENTIFIED BY 'ro'")
    cur.execute(f"GRANT SELECT ON `{db}`.* TO 'ro'@'%'")
    cur.execute("SET FOREIGN_KEY_CHECKS=1")
    res = {}
    for t in ENGINE_TABLES["mysql"]:
        cur.execute(f"SELECT COUNT(*) FROM {t}")
        res[t] = cur.fetchone()[0]
    return res


def _load_pg(out: Path, url: str, engine: str) -> dict[str, int]:
    db = urlparse(url).path[1:]
    with psycopg.connect(url, autocommit=True) as con:
        for s in _stmts(engine):
            con.execute(s)
        for t in ENGINE_TABLES[engine]:
            p = out / f"{t}.csv"
            with con.cursor().copy(f"COPY {t} ({_cols(p)}) FROM STDIN WITH (FORMAT csv, HEADER true, NULL '\\N')") as cp, open(p, "rb") as f:
                while chunk := f.read(1 << 20):
                    cp.write(chunk)
        con.execute("DO $$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='ro') "
                    "THEN CREATE ROLE ro LOGIN PASSWORD 'ro'; END IF; END $$")
        con.execute(f'GRANT CONNECT ON DATABASE "{db}" TO ro')
        con.execute("GRANT USAGE ON SCHEMA public TO ro")
        con.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO ro")
        for t in ENGINE_TABLES[engine]:
            con.execute("ANALYZE " + t)
        return {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ENGINE_TABLES[engine]}


def load(out_dir: Path) -> None:
    out = Path(out_dir).resolve()
    for engine, (env, default) in URLS.items():
        url = os.environ.get(env, default)
        got = _load_mysql(out, url) if engine == "mysql" else _load_pg(out, url, engine)
        for t, n in got.items():
            want = sum(1 for _ in (out / f"{t}.csv").open()) - 1
            if n != want:  # catches silent truncation by LOAD DATA
                raise RuntimeError(f"{engine}.{t}: loaded {n} rows, CSV has {want}")
            print(f"{engine:9s} {t:20s} {n:>10,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data/csv"))
    a = ap.parse_args()
    generate(a.scale, a.seed, a.out)
    load(a.out)
