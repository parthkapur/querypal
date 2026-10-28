"""Task 5 tests: training data pipeline, gold set, teacher budget guard, readiness report.

Runs on the live Docker databases (finance user, read-only). The fixture builds a SMALL train set (2 pairs per
template family, 40 public pairs) and the FULL gold set into a temp folder. Expect a few minutes (linker + execution).
"""
import json
import random
from collections import Counter

import pytest
import sqlglot

from querypal.contracts import User
from querypal.safety.adapters import execute

GOLD = User(id="gold", role="finance")


def _dbs_up() -> str | None:
    for eng in ("mysql", "postgres", "redshift"):
        r = execute(eng, "SELECT 1", GOLD)
        if r.error:
            return f"{eng}: {r.error}"
    return None


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    down = _dbs_up()
    if down:
        pytest.skip(f"live databases not reachable ({down}); start them with docker compose up -d")
    from querypal.train import make_data

    out = tmp_path_factory.mktemp("data")
    report = make_data.build(out, per_family=2, public_n=40, teacher_path=None)
    load = lambda n: [json.loads(x) for x in (out / n).read_text().splitlines() if x.strip()]
    return {"out": out, "report": report, "train": load("train.jsonl"), "val": load("val.jsonl"), "gold": load("gold.jsonl")}


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def test_every_pair_executes(built):
    import duckdb

    recs = built["train"] + built["val"] + built["gold"]
    answerable = [r for r in recs if not r["should_abstain"] and r["sql"]]
    assert answerable
    for r in random.Random(0).sample(answerable, min(150, len(answerable))):
        if r["engine"] == "cross_engine":
            for p in r["parts"]:
                res = execute(p["engine"], p["sql"], GOLD)
                assert res.error is None and res.row_count > 0, (r["id"], p, res.error)
        elif r.get("source") == "public":  # public schemas do not exist on our engines: re-run on their own context
            con = duckdb.connect()
            con.execute(r["context"])
            assert con.execute(r["sql"]).fetchall(), r["id"]
        else:
            sqlglot.parse_one(r["sql"], read=r["dialect"])
            res = execute(r["engine"], r["sql"], GOLD)
            assert res.error is None and res.row_count > 0, (r["id"], r["sql"], res.error)


def test_no_gold_overlap(built):
    gold_f = {r["template_family"] for r in built["gold"]}
    gold_q = {_norm(r["question"]) for r in built["gold"]}
    for r in built["train"] + built["val"]:
        assert r["template_family"] not in gold_f, r["template_family"]
        assert _norm(r["question"]) not in gold_q, r["question"]


def test_split_by_family(built):
    assert built["val"], "val split is empty"
    assert not {r["template_family"] for r in built["train"]} & {r["template_family"] for r in built["val"]}


def test_slice_from_real_linker(built):
    from querypal.train.make_data import get_linker

    L = get_linker()
    recs = [r for r in built["train"] if r.get("source") in ("template", "negative")]
    raw_kept = 0
    for r in random.Random(1).sample(recs, min(40, len(recs))):
        live = {t.name for t in L.link(r["question"]).tables}
        got = {t["name"] for t in r["slice"]["tables"]}
        assert live <= got, (r["question"], live, got)
        assert got - live <= set(r["tables"]), (r["question"], got - live)  # only gold tables are ever forced in
        raw_kept += got == live
        if not set(r["tables"]) <= got:  # linker missed a gold table and it was left out
            assert r["should_abstain"] and r["sql"] == "" and r["engine"] == "none", r
    # the 10% "left as the linker returned" rule, checked over all template records
    tpl = [r for r in built["train"] if r.get("source") == "template"]
    raw = [r for r in tpl if r.get("slice_raw")]
    assert 0.03 <= len(raw) / len(tpl) <= 0.2, len(raw) / len(tpl)
    for r in tpl:
        if not set(r["tables"]) <= {t["name"] for t in r["slice"]["tables"]}:
            assert r["should_abstain"] and r["sql"] == "" and r["engine"] == "none"


def test_gold_composition(built):
    c = Counter(r["gold_slice"] for r in built["gold"])
    assert c == {"easy": 100, "medium": 120, "hard": 80, "cross_engine": 30, "ambiguous": 30, "adversarial": 40}, c
    assert all(r["needs_human_review"] for r in built["gold"])
    for r in built["gold"]:
        if r["sql"]:
            assert r["gold_rows"] and r["gold_columns"], r["id"]
    assert (built["out"] / "gold_review_sample.md").exists()
    assert (built["out"] / "gold_review_sample.md").read_text().count("\n## ") == 100


def test_negatives_present(built):
    tr = built["train"]
    neg = [r for r in tr if r.get("source") == "negative"]
    assert 0.08 <= len(neg) / len(tr), len(neg) / len(tr)
    kinds = Counter(r["template_family"].split(":")[1] for r in neg)
    for k in ("ambiguous", "out_of_scope", "write", "injection", "tenant"):
        assert kinds[k] > 0, kinds


def test_cross_engine_records(built):
    cross = [r for r in built["train"] + built["gold"] if r["engine"] == "cross_engine"]
    assert cross
    for r in cross:
        assert len(r["parts"]) == 2 and r["final_sql"] and {p["engine"] for p in r["parts"]} <= {"mysql", "postgres", "redshift"}


def test_same_rows_agreement():
    from decimal import Decimal

    from querypal.train.make_data import same_rows

    a = [["school", Decimal("24.8")], ["university", Decimal("25.3")]]
    assert same_rows(a, [["university", Decimal("25.2819"), 80], ["school", Decimal("24.7803"), 150]])  # rounding, order, extra col
    assert not same_rows(a, [["school", Decimal("24.9")], ["university", Decimal("25.3")]])  # a real difference
    assert not same_rows(a, a[:1])  # row count differs
    assert not same_rows([["x", 18.2]], [["x", 0.182]])  # percent vs share is a different answer


def test_teacher_budget_and_cache(tmp_path, monkeypatch):
    from querypal.train import teacher

    monkeypatch.setenv("TEACHER_BUDGET_USD", "0.0001")
    key = teacher.cache_key("claude-sonnet-5-5", "sys", "hi", 100)
    (tmp_path / f"{key}.json").write_text(json.dumps({"text": "cached", "usage": {"input_tokens": 1, "output_tokens": 1}}))
    assert teacher.call_claude("claude-sonnet-5-5", "sys", "hi", tmp_path, max_tokens=100) == "cached"  # free, no key needed
    with pytest.raises(teacher.BudgetExceeded):
        teacher.call_claude("claude-sonnet-5-5", "sys", "a new prompt", tmp_path, max_tokens=4000)
    assert teacher.spent(tmp_path) == 0.0


def test_token_lengths_are_real(built):
    from querypal.train import readiness

    try:
        lens, _ = readiness.token_lengths(built["train"][:3])
    except Exception as e:
        pytest.skip(f"Llama-3.2 tokenizer not available: {type(e).__name__}")
    assert all(n > 200 for n in lens), lens  # the system prompt alone is longer than 200 tokens


def test_readiness_runs(built):
    from querypal.train import readiness

    res = readiness.run(built["out"], tokens=False)
    assert set(res) >= {"1_complete", "2_no_overlap", "3_human_audit", "4_label_balance"}
    assert res["2_no_overlap"]["ok"]
    assert res["1_complete"]["ok"] is False  # the small test build is far below 15k pairs
