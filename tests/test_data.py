"""Task 1 checks. Pure CSV, no database: `generate` is tested here, `load` is checked by running it."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

import pytest

from querypal.data.generate import ENGINE_TABLES, generate

SCALE, SEED = 0.02, 7


def rows(d: Path, name: str) -> list[dict]:
    with open(d / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def digests(d: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob("*.csv"))}


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    d = tmp_path_factory.mktemp("edu")
    generate(SCALE, SEED, d)
    return d


def test_table_names_and_counts(out, tmp_path):
    counts = generate(SCALE, SEED, tmp_path)
    want = {t for ts in ENGINE_TABLES.values() for t in ts}
    assert want == {
        "organizations", "users", "classes", "tests", "questions", "test_questions", "test_assignments",
        "attempts", "responses", "plans", "contracts", "invoices", "payments", "support_tickets",
        "crm_accounts", "content_licenses", "dim_date", "fact_attempt", "fact_response",
        "daily_org_usage", "proctoring_events", "candidate_funnel",
    }
    assert set(counts) == want
    for t, n in counts.items():
        assert n > 0 and len(rows(tmp_path, t)) == n, t


def test_deterministic(out, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(SCALE, SEED, a)
    generate(SCALE, SEED, b)
    assert digests(a) == digests(b)
    c = tmp_path / "c"
    generate(SCALE, SEED + 1, c)
    assert digests(a)["attempts.csv"] != digests(c)["attempts.csv"]


def test_fk_integrity(out):
    users = {r["id"] for r in rows(out, "users")}
    orgs = {r["id"] for r in rows(out, "organizations")}
    attempts = rows(out, "attempts")
    assert all(r["user_id"] in users for r in attempts)
    assert all(r["organization_id"] in orgs for r in rows(out, "invoices"))
    att_ids = {r["id"] for r in attempts}
    assert all(r["attempt_id"] in att_ids for r in rows(out, "responses"))


def test_irt_signal(out):
    theta = {r["user_id"]: float(r["theta"]) for r in rows(out, "_truth_user_ability")}
    by_user: dict[str, list[float]] = {}
    for r in rows(out, "attempts"):
        if r["status"] == "completed":
            by_user.setdefault(r["user_id"], []).append(float(r["score"]))
    ranked = sorted(by_user, key=lambda u: theta[u])
    k = len(ranked) // 10
    mean = lambda us: sum(sum(by_user[u]) / len(by_user[u]) for u in us) / len(us)
    assert mean(ranked[-k:]) - mean(ranked[:k]) >= 25


def test_seasonality(out):
    typ = {r["id"]: r["type"] for r in rows(out, "organizations")}
    n = Counter((typ[r["organization_id"]], int(r["started_at"][5:7])) for r in rows(out, "attempts"))
    assert n["school", 3] > n["school", 6]
    assert n["employer", 1] > n["employer", 6]


def test_warehouse_copy(out):
    done = {r["id"] for r in rows(out, "attempts") if r["status"] == "completed" and r["completed_at"][:10] <= "2026-10-27"}
    assert len(done) == len(rows(out, "fact_attempt")) > 0
    assert {r["attempt_id"] for r in rows(out, "fact_attempt")} == done
    assert len(rows(out, "fact_response")) == sum(r["attempt_id"] in done for r in rows(out, "responses"))
    # the live copy has completed attempts that the warehouse has not loaded yet
    assert any(r["status"] == "completed" and r["completed_at"][:10] == "2026-10-28" for r in rows(out, "attempts"))


def test_segments(out):
    assert {r["type"] for r in rows(out, "organizations")} == {"school", "university", "employer"}


def test_window_is_24_months_ending_2026_10_28(out):
    starts = [r["started_at"][:10] for r in rows(out, "attempts")]
    assert min(starts) >= "2024-10-29" and max(starts) == "2026-10-28"
    d = [r["date"] for r in rows(out, "dim_date")]
    assert "2024-10-29" in d and "2026-10-28" in d and "2027-03-31" in d
