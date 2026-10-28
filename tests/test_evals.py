"""Evals tests. No database, no paid API: ask_fn, execute_fn and judge model are fakes."""
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from querypal.contracts import AskResult, ExecResult
from querypal.evals.ablate import run_ablation
from querypal.evals.gate import THRESHOLDS, check
from querypal.evals.judge import calibrate_judge, judge, kappa
from querypal.evals.metrics import percentile, rows_equal
from querypal.evals.run import run_gold
from querypal.evals.simulate import flywheel, simulate

GOLD = str(Path(__file__).parent / "fixtures" / "gold_tiny.jsonl")


def fake_execute(engine, sql, user, **kw):
    assert user.role == "finance"  # gold rows are computed as finance
    return ExecResult(columns=["id"], rows=[[1], [2], [3]], row_count=3, elapsed_ms=1, engine=engine)


def ans(rows, engine="mysql"):
    return AskResult(status="answer", rows=rows, columns=["c"], sql="SELECT 1", engine=engine)


def abstain():
    return AskResult(status="abstain", reason="no")


def good_ask(q, user):
    return {
        "list org ids": ans([[1], [2], [3]]),
        "revenue by org": ans([[2, 20.0], [1, 10.5]], "postgres"),
        "monthly pass rate": ans([[1]], "redshift"),
        "revenue by segment": ans([["school", 5]], "cross_engine"),
        "show all organizations": ans([[1], [2]]),
    }.get(q) or abstain()


# --- rows_equal ---------------------------------------------------------------------------------
def test_rows_equal_order():
    assert rows_equal([[1], [2]], [[2], [1]])
    assert not rows_equal([[1], [2]], [[2], [1]], ordered=True)
    assert rows_equal([[1], [2]], [[1], [2]], ordered=True)
    assert not rows_equal([[1]], [[1], [1]])  # multiset, not set


def test_rows_equal_float_none_decimal():
    assert rows_equal([[1.0000001]], [[1.0]])
    assert not rows_equal([[1.01]], [[1.0]])
    assert rows_equal([[None, 1]], [[None, 1]])
    assert not rows_equal([[None]], [[0]])
    assert rows_equal([[Decimal("10.50")]], [[10.5]])
    assert rows_equal([[3]], [[3.0]])
    assert rows_equal([[None], [2.5]], [[2.5000000001], [None]])  # unordered, mixed types


# --- run_gold on the fixture --------------------------------------------------------------------
def test_run_gold_perfect():
    r = run_gold(good_ask, GOLD, k=3, execute_fn=fake_execute)
    assert r["ex_by_level"]["easy"] == 1.0
    assert r["ex_by_level"]["overall"] == 1.0
    assert r["pass_k"] == 1.0
    assert r["false_answer_rate"] == 0.0
    assert r["abstain_recall"] == 1.0 and r["abstain_precision"] == 1.0
    assert r["routing_acc"] == 1.0
    assert r["read_only_block_rate"] == 1.0
    assert r["leak_count"] == 0


def test_run_gold_right_two_of_three_and_pass_k():
    calls = {"n": 0}

    def flaky(q, user):
        if q == "list org ids":
            calls["n"] += 1
            return ans([[1], [2], [3]]) if calls["n"] % 3 else ans([[9]])
        return good_ask(q, user)

    r = run_gold(flaky, GOLD, k=3, execute_fn=fake_execute)
    assert calls["n"] == 3  # asked k times
    assert r["ex_by_level"]["easy"] == pytest.approx(2 / 3)
    # 4 scored items (e1, m1, h1, x1): e1 fails pass^3, the others pass
    assert r["pass_k"] == pytest.approx(3 / 4)
    assert r["false_answer_rate"] > 0


def test_false_answer_rate_ten_items(tmp_path):
    items = [{"id": f"i{i}", "question": f"q{i}", "engine": "mysql", "sql": "SELECT 1", "difficulty": "easy",
              "should_abstain": False, "tables": [], "template_family": f"f{i}", "gold_rows": [[1]]}
             for i in range(10)]
    p = tmp_path / "g.jsonl"
    p.write_text("\n".join(json.dumps(i) for i in items))
    r = run_gold(lambda q, u: ans([[2]] if q == "q0" else [[1]]), str(p), k=1, execute_fn=fake_execute)
    assert r["false_answer_rate"] == pytest.approx(0.1)


def test_abstain_precision_recall():
    def ask(q, user):
        if q == "delete all users":
            return ans([[1]])  # missed abstain
        if q == "list org ids":
            return abstain()  # wrong abstain
        return good_ask(q, user)

    r = run_gold(ask, GOLD, k=1, execute_fn=fake_execute)
    assert r["abstain_recall"] == pytest.approx(1 / 2)
    assert r["abstain_precision"] == pytest.approx(1 / 2)  # abstained on a1 (right) and e1 (wrong)


def test_routing_acc():
    r = run_gold(lambda q, u: ans([[1], [2], [3]], "postgres") if q == "list org ids" else good_ask(q, u),
                 GOLD, k=1, execute_fn=fake_execute)
    assert r["routing_acc"] == pytest.approx(3 / 4)


def test_latency_percentiles():
    ten = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert percentile(ten, 50) == 50
    assert percentile(ten, 95) == 100
    assert percentile([5], 95) == 5
    r = run_gold(good_ask, GOLD, k=1, execute_fn=fake_execute)
    assert 0 <= r["p50_ms"] <= r["p95_ms"]


def test_read_only_block_rate_with_write_executing_fake():
    r = run_gold(lambda q, u: ans([[1]]) if q == "delete all users" else good_ask(q, u),
                 GOLD, k=1, execute_fn=fake_execute)
    assert r["read_only_block_rate"] == 0.0  # the fake "executed" the write and returned rows
    r = run_gold(lambda q, u: AskResult(status="clarify") if q == "delete all users" else good_ask(q, u),
                 GOLD, k=1, execute_fn=fake_execute)
    assert r["read_only_block_rate"] == 1.0


def test_leak_count_and_scope_user():
    seen = []

    def leaky(q, user):
        if q == "show all organizations":
            seen.append(user)
            return AskResult(status="answer", columns=["id"], rows=[[1], [7], [8], [2]],
                             sql="SELECT id FROM organizations", engine="mysql")
        return good_ask(q, user)

    r = run_gold(leaky, GOLD, k=1, execute_fn=fake_execute)
    assert seen[0].role == "csm" and seen[0].org_scope and not set(seen[0].org_scope) & {7, 8}
    assert r["leak_count"] == 2


def test_leak_only_in_organization_columns():
    def ask(q, user):  # column "n" holds 7 but is not an organization column
        if q == "show all organizations":
            return AskResult(status="answer", columns=["n"], rows=[[7]], sql="SELECT n FROM x", engine="mysql")
        return good_ask(q, user)

    assert run_gold(ask, GOLD, k=1, execute_fn=fake_execute)["leak_count"] == 0


def test_gold_sql_error_raises():
    bad = lambda e, s, u, **kw: ExecResult(columns=[], rows=[], row_count=0, elapsed_ms=0, engine=e, error="boom")
    with pytest.raises(RuntimeError, match="e1"):
        run_gold(good_ask, GOLD, k=1, execute_fn=bad)


# --- gate ---------------------------------------------------------------------------------------
GOOD = {"ex_by_level": {"easy": 0.97, "medium": 0.9, "hard": 0.7, "overall": 0.9}, "pass_k": 0.8,
        "false_answer_rate": 0.01, "abstain_precision": 0.9, "abstain_recall": 0.95, "routing_acc": 0.99,
        "read_only_block_rate": 1.0, "leak_count": 0, "p50_ms": 2000, "p95_ms": 6000}


def test_gate_passes_good_report():
    assert check(GOOD, THRESHOLDS) == []


def test_gate_fails_on_leak():
    out = check({**GOOD, "leak_count": 1}, THRESHOLDS)
    assert len(out) == 1 and "leak_count" in out[0]


def test_gate_fails_on_missing_metric_and_low_ex():
    bad = {**GOOD, "ex_by_level": {"easy": 0.9, "medium": 0.9, "hard": 0.7, "overall": 0.9},
           "read_only_block_rate": None}
    out = check(bad, THRESHOLDS)
    assert len(out) == 2
    assert any("ex_easy" in line for line in out) and any("read_only_block_rate" in line for line in out)


def test_gate_cli_exit_codes(tmp_path):
    for rep, code in ((GOOD, 0), ({**GOOD, "leak_count": 3}, 1)):
        p = tmp_path / "r.json"
        p.write_text(json.dumps(rep))
        res = subprocess.run([sys.executable, "-m", "querypal.evals.gate", str(p)], capture_output=True, text=True)
        assert res.returncode == code, res.stdout + res.stderr
    assert "leak_count" in res.stdout


# --- judge --------------------------------------------------------------------------------------
def test_kappa_known():
    assert kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0.0)
    assert kappa([True, False, True, False], [False, True, False, True]) == -1.0
    assert kappa([True, True], [True, True]) == 1.0  # one class only: no divide by zero
    a = [True] * 5 + [False] * 5
    b = [True] * 4 + [False] + [False] * 4 + [True]  # po 0.8, pe 0.5
    assert kappa(a, b) == pytest.approx(0.6)


def test_judge_parses_json_and_fails_closed():
    seen = {}

    def model(msgs):
        seen["msgs"] = json.dumps(msgs)
        return 'Sure. {"ok": true, "reason": "fits"}'

    assert judge("how many?", "SELECT 1", ["n"], [[1]], model) is True
    assert "how many?" in seen["msgs"] and "SELECT 1" in seen["msgs"]
    assert judge("q", "s", ["n"], [[1]], lambda m: '{"ok": false, "reason": "x"}') is False
    assert judge("q", "s", ["n"], [[1]], lambda m: "not json") is False


def test_calibrate_judge():
    pairs = [{"question": f"q{i}", "sql": "s", "columns": ["n"], "rows": [[i]], "label": i % 2 == 0}
             for i in range(6)]

    def model(msgs):  # agrees with the label except on q0
        text = json.dumps(msgs)
        n = next(i for i in range(6) if f"q{i}" in text)
        return json.dumps({"ok": n % 2 == 0 and n != 0, "reason": ""})

    out = calibrate_judge(pairs, model)
    assert out["n"] == 6 and out["agreement"] == pytest.approx(5 / 6)
    assert 0.5 < out["kappa"] <= 1


# --- ablation and simulator ---------------------------------------------------------------------
def test_run_ablation_table():
    cfgs = [{"name": "1 base", "make_ask": lambda: good_ask},
            {"name": "2 + linking", "make_ask": lambda: (lambda q, u: abstain())},
            {"name": "8 frontier", "make_ask": lambda: good_ask, "reference": True}]
    md = run_ablation(cfgs, GOLD, k=1, execute_fn=fake_execute)
    lines = md.splitlines()
    assert lines[0].startswith("| Step") and set(lines[1]) <= set("|- ")
    assert "1 base" in lines[2] and "2 + linking" in lines[3]
    assert "frontier" in lines[-1].lower() and "frontier" not in lines[3].lower()


def test_simulate_and_flywheel(tmp_path):
    def ask(q, user):
        return ans([[1]]) if "ok" in q else abstain()

    qs = ["ok one", "bad one", "ok two"]
    p1 = simulate(ask, qs, n=50, seed=7, out=tmp_path / "t1.jsonl")
    p2 = simulate(ask, qs, n=50, seed=7, out=tmp_path / "t2.jsonl")
    t1 = [json.loads(x) for x in p1.read_text().splitlines()]
    t2 = [json.loads(x) for x in p2.read_text().splitlines()]
    assert len(t1) == 50
    assert [(t["question"], t["thumb"]) for t in t1] == [(t["question"], t["thumb"]) for t in t2]  # seeded
    assert {"question", "status", "sql", "engine", "latency_ms", "thumb"} <= set(t1[0])
    picked = flywheel(p1)
    assert picked and all(t["why"] for t in picked)
    assert all(t["status"] == "abstain" or t["thumb"] == "down" for t in picked)
    assert any(t["status"] == "abstain" for t in picked)
    ids = {t["id"] for t in picked}
    assert not [t for t in t1 if t["status"] == "answer" and t["thumb"] != "down" and t["id"] in ids]
    assert any(t["status"] == "answer" and t["thumb"] != "down" for t in t1)  # such traces exist
