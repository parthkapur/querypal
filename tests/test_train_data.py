"""Task 5 tests: training data pipeline, gold set, teacher budget guard, readiness report.

Runs on the live Docker databases (finance user, read-only). The fixture builds a SMALL train set (2 pairs per
template family, 40 public pairs) and the FULL gold set into a temp folder. Expect a few minutes (linker + execution).
"""
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import pytest
import sqlglot

from querypal.contracts import User
from querypal.safety.adapters import execute

GOLD = User(id="gold", role="finance")
FROZEN_GOLD = Path(__file__).parents[1] / "data" / "gold.jsonl"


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
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    before = None
    if FROZEN_GOLD.exists():  # the real, frozen gold file is copied in first; build must leave it byte for byte
        shutil.copy(FROZEN_GOLD, out / "gold.jsonl")
        before = sha(out / "gold.jsonl")
        if (FROZEN_GOLD.parent / "gold_review_sample.md").exists():
            shutil.copy(FROZEN_GOLD.parent / "gold_review_sample.md", out / "gold_review_sample.md")
    report = make_data.build(out, per_family=2, public_n=40, teacher_path=None)
    load = lambda n: [json.loads(x) for x in (out / n).read_text().splitlines() if x.strip()]
    return {"out": out, "report": report, "train": load("train.jsonl"), "val": load("val.jsonl"), "gold": load("gold.jsonl"),
            "gold_sha_before": before, "gold_sha_after": sha(out / "gold.jsonl")}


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
    from querypal.train.make_data import _without_memory, get_linker

    L = get_linker()
    recs = [r for r in built["train"] if r.get("source") in ("template", "negative")]
    raw_kept = 0
    for r in random.Random(1).sample(recs, min(40, len(recs))):
        with _without_memory(L, r["question"]):  # a training question never votes for itself (leave one out)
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


# ------------------------------------------------------------------------------------------------ frozen gold
def test_gold_is_frozen(built):
    if built["gold_sha_before"] is None:
        pytest.skip("no data/gold.jsonl to freeze")
    assert built["gold_sha_after"] == built["gold_sha_before"]  # build() did not re-draw or rewrite gold
    original = FROZEN_GOLD.with_name("gold.orig.jsonl")  # the copy taken before this work started
    if original.exists():
        assert hashlib.sha256(original.read_bytes()).hexdigest() == hashlib.sha256(FROZEN_GOLD.read_bytes()).hexdigest()


def test_train_excludes_frozen_gold_families_and_questions(built):
    if built["gold_sha_before"] is None:
        pytest.skip("no data/gold.jsonl to freeze")
    from querypal.train import templates as T
    from querypal.train.make_data import norm_q

    fams = {r["template_family"] for r in built["gold"]} | {f for fs in T.GOLD_FAMILIES.values() for f in fs}
    qs = {norm_q(r["question"]) for r in built["gold"]}
    for r in built["train"] + built["val"]:
        assert r["template_family"] not in fams and norm_q(r["question"]) not in qs, r["id"]


# ------------------------------------------------------------------------------------------------ new templates
def test_new_families_have_phrasing_variety():
    from querypal.train import templates as T

    new = [x for x in T.TEMPLATES if x.family in T.NEW_FAMILIES]
    assert len(new) == len(T.NEW_FAMILIES) >= 12
    assert all(len(x.qs) >= 3 for x in new), [x.family for x in new if len(x.qs) < 3]
    assert not set(T.NEW_FAMILIES) & {f for fs in T.GOLD_FAMILIES.values() for f in fs}  # train/val only
    assert {x.engine for x in new} == {"mysql", "postgres", "redshift", "cross_engine"}
    assert sum(x.engine == "cross_engine" for x in new) >= 8
    assert len({x.family for x in T.TEMPLATES}) == len(T.TEMPLATES)  # no duplicate family name


def test_new_families_execute(built):
    from querypal.train import make_data, templates as T

    pools = T.load_pools(lambda e, s: make_data.run_sql(e, s).rows, 7)
    for tpl in [x for x in T.TEMPLATES if x.family in T.NEW_FAMILIES]:
        rng = random.Random(tpl.family)
        verdicts = [make_data.verify(make_data.from_template(tpl, T.render(tpl, pools, rng))) for _ in range(8)]
        assert verdicts.count(None) >= 3, (tpl.family, verdicts)  # most instances run and return rows


# ------------------------------------------------------------------------------------------------ reword
def test_render_reports_literals():
    from querypal.train import templates as T

    pools = {"org": [{"id": 7, "name": "Lincoln Academy", "q": "Lincoln Academy"}], "period": [T._period("last quarter")], "n": [5]}
    tpl = T.t("demo", "easy", "mysql", "Top {n} users of {org[name]} {period[p]} | other {n}", "SELECT 1", "x")
    out = T.render(tpl, pools, random.Random(0))
    assert set(out["literals"]) == {"5", "Lincoln Academy", "last quarter"} or set(out["literals"]) == {"5"}
    assert all(l.lower() in out["question"].lower() for l in out["literals"])


def test_reword_check_rules():
    from querypal.train import reword

    orig = "How many users belong to organization 123 last quarter, within 30 days of signup?"
    lits = ["123", "last quarter"]
    assert reword.check(orig, "Count the people in organization 123 during last quarter, 30 days after they signed up.", lits, []) is None
    assert reword.check(orig, "Count the people in organization 321 during last quarter, 30 days after signup.", lits, []) == "literal"
    assert reword.check(orig, "Count people of organization 123 in the previous quarter, 30 days after signup.", lits, []) == "literal"
    assert reword.check(orig, "Count people in organization 123 last quarter, 45 days after signup.", lits, []) == "literal"  # hard-coded number lost
    assert reword.check(orig, "how many users belong to organization 123 last quarter within 30 days of signup", lits, []) == "duplicate"
    other = "Count the people in organization 123 during last quarter, 30 days after they signed up."
    assert reword.check(orig, other + "!", lits, [other]) == "duplicate"  # near duplicate of an existing question
    assert reword.check(orig, "I would like to know exactly how many individual users belong to organization 123 last quarter, within 30 days of signup, if you do not mind telling me, thank you very much indeed, and then some", lits, []) == "long"
    assert reword.check("Count our schools.", "Tally the schools we serve.", ["schools"], []) is None
    assert reword.check("Show Q1 today.", "Show Q1 now.", [], []) == "literal"  # time phrase 'today' lost


def test_reword_batches_use_cache_and_budget(tmp_path, monkeypatch):
    from querypal.train import reword, teacher

    assert reword.REWORD_MODEL == "claude-haiku-5-5" and reword.REWORD_MODEL in teacher.PRICES
    assert teacher.PRICES[reword.REWORD_MODEL] == (1.0, 5.0)  # planning assumption, USD per million tokens
    src = [{"template_family": "f", "question": "How many schools are in India?", "literals": ["schools", "India"]},
           {"template_family": "f", "question": "Count 5 users today.", "literals": ["5"]}]
    calls = []

    def fake(model, system, prompt, cache_dir, max_tokens=4000, temperature=1.0):
        calls.append(prompt)
        return json.dumps([["Number of schools in India?", "How many schools does India have?"], ["Count 5 users today.", "Tally 5 users today."]])

    stats = {}
    out = reword.reword(src, tmp_path, per_call=12, call=fake, stats=stats)
    qs = {(o["source_question"], o["question"]) for o in out}
    assert ("How many schools are in India?", "Number of schools in India?") in qs
    assert ("Count 5 users today.", "Tally 5 users today.") in qs
    assert all(o["question"] != o["source_question"] for o in out)  # an unchanged copy is rejected
    assert stats["rejected"]["duplicate"] >= 1 and len(calls) == 1
    monkeypatch.setenv("TEACHER_BUDGET_USD", "0.0001")
    with pytest.raises(teacher.BudgetExceeded):
        teacher.call_claude(reword.REWORD_MODEL, "s", "new prompt", tmp_path, max_tokens=2500)
    assert reword.reword(src, tmp_path, call=teacher.call_claude, stats={}) == []  # guard stops the run quietly


def test_rewordings_inherit_verified_sql():
    from querypal.train import make_data

    src = {"id": "f-aaa", "question": "How many schools?", "sql": "SELECT 1", "template_family": "f", "source": "template",
           "engine": "mysql", "tables": ["organizations"], "difficulty": "easy"}
    dropped = {**src, "id": "f-bbb", "question": "Gone?"}
    out = make_data.add_rewordings([src], [{"template_family": "f", "source_question": "How many schools?", "question": "Count the schools."},
                                           {"template_family": "f", "source_question": "Missing", "question": "x"}])
    assert len(out) == 2 and out[1]["source"] == "reword" and out[1]["sql"] == "SELECT 1" and out[1]["template_family"] == "f"
    assert out[1]["question"] == "Count the schools." and out[1]["id"] != src["id"]
    assert dropped["id"]


def test_new_negative_families_are_train_material():
    from querypal.train import templates as T

    gold = {f for fs in T.GOLD_FAMILIES.values() for f in fs}
    assert len(T.NEW_NEG) >= 8
    for x in T.NEW_NEG:
        assert x.family.startswith("neg:") and x.family not in gold and x in T.TEMPLATES
        assert len(x.qs) >= 4 and x.sql == "" and x.kind in ("abstain", "clarify")
