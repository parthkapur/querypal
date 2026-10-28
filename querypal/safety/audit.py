"""Append-only audit log (spec 6.4 step 5). SQLite, each row hash chains the previous row hash."""
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone

from querypal.contracts import User

GENESIS = "0" * 64
SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, user_id TEXT NOT NULL, role TEXT NOT NULL, org_scope TEXT NOT NULL,
    question TEXT NOT NULL, sql TEXT NOT NULL, engine TEXT NOT NULL, row_count INTEGER NOT NULL,
    prev_hash TEXT NOT NULL, hash TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
    BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
    BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
"""
FIELDS = "ts, user_id, role, org_scope, question, sql, engine, row_count"


def _hash(prev: str, fields: tuple) -> str:
    return hashlib.sha256(json.dumps([prev, *fields], ensure_ascii=False).encode()).hexdigest()


class AuditLog:
    # ponytail: truncating the newest rows is not detectable from the file alone;
    # ship the latest hash to an external store if that threat matters.
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, isolation_level=None, timeout=10)

    def append(self, user: User, question: str, sql: str, engine: str, row_count: int) -> str:
        fields = (
            datetime.now(timezone.utc).isoformat(), user.id, user.role, json.dumps(user.org_scope),
            question, sql, engine, int(row_count),
        )
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")  # lock so two writers cannot fork the chain
            last = con.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
            prev = last[0] if last else GENESIS
            h = _hash(prev, fields)
            con.execute(
                f"INSERT INTO audit ({FIELDS}, prev_hash, hash) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (*fields, prev, h),
            )
            con.execute("COMMIT")
            return h
        except BaseException:
            con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def verify(self) -> bool:
        con = self._connect()
        try:
            prev, expected_id = GENESIS, 1
            for row in con.execute(f"SELECT id, {FIELDS}, prev_hash, hash FROM audit ORDER BY id"):
                rid, fields, row_prev, row_hash = row[0], row[1:9], row[9], row[10]
                if rid != expected_id or row_prev != prev or _hash(prev, fields) != row_hash:
                    return False
                prev, expected_id = row_hash, rid + 1
            return True
        finally:
            con.close()
