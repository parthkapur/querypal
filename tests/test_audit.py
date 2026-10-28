import sqlite3

import pytest

from querypal.contracts import User
from querypal.safety.audit import AuditLog

U = User(id="u1", role="csm", org_scope=[1])


def filled(tmp_path, n=5):
    log = AuditLog(str(tmp_path / "audit.db"))
    hashes = [log.append(U, f"q{i}", f"SELECT {i}", "mysql", i) for i in range(n)]
    return log, hashes


def test_chain_verifies(tmp_path):
    log, hashes = filled(tmp_path)
    assert len(set(hashes)) == 5 and all(len(h) == 64 for h in hashes)
    assert log.verify()


def test_empty_log_verifies(tmp_path):
    assert AuditLog(str(tmp_path / "a.db")).verify()


def test_reopen_continues_chain(tmp_path):
    filled(tmp_path)
    log = AuditLog(str(tmp_path / "audit.db"))
    log.append(U, "q", "SELECT 9", "postgres", 0)
    assert log.verify()


def test_update_and_delete_blocked(tmp_path):
    filled(tmp_path)
    con = sqlite3.connect(tmp_path / "audit.db")
    with pytest.raises(sqlite3.DatabaseError):
        con.execute("UPDATE audit SET row_count = 99 WHERE id = 2")
    with pytest.raises(sqlite3.DatabaseError):
        con.execute("DELETE FROM audit WHERE id = 2")


@pytest.mark.parametrize(
    "tamper",
    [
        "UPDATE audit SET row_count = 99 WHERE id = 3",
        "UPDATE audit SET sql = 'SELECT 42' WHERE id = 1",
        "DELETE FROM audit WHERE id = 2",
        "UPDATE audit SET hash = 'x' WHERE id = 5",
    ],
)
def test_tamper_detected(tmp_path, tamper):
    log, _ = filled(tmp_path)
    con = sqlite3.connect(tmp_path / "audit.db")
    con.execute("DROP TRIGGER audit_no_update")  # an attacker with file access can do this
    con.execute("DROP TRIGGER audit_no_delete")
    con.execute(tamper)
    con.commit()
    con.close()
    assert log.verify() is False


def test_creates_missing_parent_folder(tmp_path):
    log = AuditLog(str(tmp_path / "new" / "dir" / "audit.db"))
    assert log.verify()
