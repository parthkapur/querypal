"""Task 3 tests: catalog, semantic layer, linker, router. Needs the Docker databases for the live checks."""
import json
import os
from datetime import date
from pathlib import Path

import pytest
import yaml

from querypal.catalog.link import Linker, metric_sql, resolve_time
from querypal.catalog.profile import build_catalog, connect, load_catalog
from querypal.catalog.route import route
from querypal.contracts import Exemplar, SchemaSlice

CAT = Path(__file__).resolve().parents[1] / "querypal" / "catalog"
TODAY = date(2026, 10, 28)


@pytest.fixture(scope="module")
def catalog():
    return load_catalog(str(CAT / "catalog.json"))


@pytest.fixture(scope="module")
def semantic():
    return yaml.safe_load((CAT / "semantic.yaml").read_text())


@pytest.fixture(scope="module")
def dev():
    return [json.loads(l) for l in (CAT / "dev_link.jsonl").read_text().splitlines() if l.strip()]


@pytest.fixture(scope="module")
def linker(catalog, semantic):
    return Linker(catalog, semantic)


@pytest.fixture(scope="module")
def slices(linker, dev):
    return {d["question"]: linker.link(d["question"]) for d in dev}


# ---- time terms --------------------------------------------------------------------------------------------
def test_last_quarter():
    assert resolve_time("last quarter", TODAY) == (date(2026, 7, 1), date(2026, 9, 30))


def test_this_fiscal_year():
    assert resolve_time("this fiscal year", TODAY) == (date(2026, 4, 1), date(2027, 3, 31))


def test_fiscal_naming_and_other_terms():
    assert resolve_time("FY2026", TODAY) == (date(2026, 4, 1), date(2027, 3, 31))
    assert resolve_time("fy2026 q1", TODAY) == (date(2026, 4, 1), date(2026, 6, 30))  # fiscal Q1 = Apr-Jun
    assert resolve_time("last fiscal year", TODAY) == (date(2025, 4, 1), date(2026, 3, 31))
    assert resolve_time("last month", TODAY) == (date(2026, 9, 1), date(2026, 9, 30))
    assert resolve_time("last month", date(2026, 1, 15)) == (date(2025, 12, 1), date(2025, 12, 31))
    assert resolve_time("last 30 days", TODAY) == (date(2026, 9, 29), TODAY)
    assert resolve_time("this quarter", TODAY) == (date(2026, 10, 1), date(2026, 12, 31))
    assert resolve_time("last year", TODAY) == (date(2025, 1, 1), date(2025, 12, 31))
    assert resolve_time("yesterday", TODAY) == (date(2026, 10, 27), date(2026, 10, 27))
    assert resolve_time("last quarter", date(2026, 1, 10)) == (date(2025, 10, 1), date(2025, 12, 31))
    with pytest.raises(ValueError):
        resolve_time("someday", TODAY)


# ---- catalog -----------------------------------------------------------------------------------------------
def test_catalog_names_match_real_ddl(catalog):
    names = {t.name: t.engine for t in catalog}
    assert names["attempts"] == "mysql" and names["invoices"] == "postgres" and names["fact_attempt"] == "redshift"
    assert len(names) == 22 and all("." not in n for n in names)  # no schema prefix


def test_every_table_and_column_described(catalog):
    for t in catalog:
        assert t.description, t.name
        assert all(c.description for c in t.columns), t.name


def test_library_tests_note_in_description(catalog):
    t = next(t for t in catalog if t.name == "tests")
    assert "organization_id" in t.description and "NULL" in t.description and "content_licenses" in t.description


def test_freshness_flags(catalog):
    by = {t.name: t for t in catalog}
    assert by["attempts"].freshness == "live" and by["fact_attempt"].freshness == "daily"
    assert "live" in by["attempts"].description.lower() and "one day" in by["fact_attempt"].description.lower()
    assert all(t.freshness == "daily" for t in catalog if t.engine == "redshift")


def test_build_catalog_live_matches_checked_in(tmp_path, catalog):
    try:
        built = build_catalog(out=str(tmp_path / "c.json"))
    except OSError as e:  # database not running
        pytest.skip(f"databases not reachable: {e}")
    assert [t.model_dump() for t in built] == [t.model_dump() for t in catalog]
    by = {t.name: t for t in built}
    assert "refund" in next(c for c in by["payments"].columns if c.name == "kind").samples
    assert "Calculus" in next(c for c in by["tests"].columns if c.name == "subject").samples
    assert next(c for c in by["users"].columns if c.name == "email").samples == []  # PII is never sampled


# ---- semantic layer: every metric formula runs on the live database -------------------------------------------
def test_metric_fields(semantic):
    assert set(semantic["metrics"]) >= {"revenue", "mrr", "active_test_taker", "completion_rate", "pass_rate", "avg_score",
                                        "churned_account", "time_to_hire_assessment", "proctoring_flag_rate"}
    for name, m in semantic["metrics"].items():
        assert {"formula", "from", "engine", "grain", "owner", "tables", "synonyms"} <= set(m), name


def test_metric_formulas_run_on_live_databases(semantic):
    for name, m in semantic["metrics"].items():
        try:
            con = connect(m["engine"])
        except OSError as e:
            pytest.skip(f"databases not reachable: {e}")
        cur = con.cursor()
        cur.execute(metric_sql(m, TODAY))
        rows = cur.fetchall()
        con.close()
        assert len(rows) == 1 and rows[0][0] is not None, f"{name} returned {rows}"
        if name in ("pass_rate", "completion_rate", "proctoring_flag_rate"):
            assert 0 <= float(rows[0][0]) <= 1, name


def test_revenue_is_payments_minus_refunds(semantic):
    try:
        con = connect("postgres")
    except OSError as e:
        pytest.skip(f"databases not reachable: {e}")
    cur = con.cursor()
    cur.execute("SELECT (SELECT SUM(amount) FROM payments WHERE kind = 'payment') - (SELECT SUM(amount) FROM payments WHERE kind = 'refund')")
    expected = cur.fetchone()[0]
    cur.execute(metric_sql(semantic["metrics"]["revenue"], TODAY))
    got = cur.fetchone()[0]
    con.close()
    assert got == expected


# ---- dev set sanity ------------------------------------------------------------------------------------------
def test_dev_set_shape_and_names_exist(dev, catalog):
    assert len(dev) == 100
    cols = {(t.name, c.name) for t in catalog for c in t.columns}
    eng = {t.name: t.engine for t in catalog}
    assert sum(d["engine"] == "cross_engine" for d in dev) == 15
    assert sum(d["tables"] == [] for d in dev) == 10
    for d in dev:
        assert set(d) == {"question", "tables", "columns", "engine"}
        for t in d["tables"]:
            assert t in eng, d
        for c in d["columns"]:
            t, col = c.split(".")
            assert (t, col) in cols, c
            assert t in d["tables"], d
        engines = {eng[t] for t in d["tables"]}
        want = "unclear" if not engines else "cross_engine" if len(engines) > 1 else engines.pop()
        assert d["engine"] == want, d


# ---- linker --------------------------------------------------------------------------------------------------
def evaluate(dev, slices):
    t_hit = t_gold = c_hit = c_gold = 0
    per_item = []
    for d in dev:
        if not d["tables"]:
            continue
        s = slices[d["question"]]
        got_t = {t.name for t in s.tables}
        got_c = {f"{t.name}.{c.name}" for t in s.tables for c in t.columns}
        th, ch = len(got_t & set(d["tables"])), len(got_c & set(d["columns"]))
        t_hit, t_gold, c_hit, c_gold = t_hit + th, t_gold + len(d["tables"]), c_hit + ch, c_gold + len(d["columns"])
        per_item.append((th / len(d["tables"]), ch / len(d["columns"]), d))
    n = len(per_item)
    return {"table_recall_macro": sum(p[0] for p in per_item) / n, "table_recall_micro": t_hit / t_gold,
            "column_recall_macro": sum(p[1] for p in per_item) / n, "column_recall_micro": c_hit / c_gold,
            "all_tables_found": sum(p[0] == 1 for p in per_item) / n, "items": n,
            "avg_tables_per_slice": sum(len(slices[d["question"]].tables) for d in dev if d["tables"]) / n, "misses": per_item}


def test_link_recall(dev, slices, capsys):
    r = evaluate(dev, slices)
    with capsys.disabled():
        print("\nDEV link results:", {k: round(v, 4) for k, v in r.items() if k != "misses"})
        for th, ch, d in r["misses"]:
            if th < 1:
                print(f"  table miss {th:.2f}: {d['question']} want={d['tables']} got={[t.name for t in slices[d['question']].tables]}")
    # The scorer is fitted on data/train.jsonl only, so dev is out of sample now (0.95 was in sample: fitted on dev).
    # Floor = measured 0.909 minus 0.02.
    assert r["table_recall_macro"] >= 0.89


def test_slice_size(slices):
    assert all(len(s.tables) <= 8 for s in slices.values())


def test_out_of_scope_questions_link_nothing(dev, slices):
    for d in dev:
        if not d["tables"]:
            assert slices[d["question"]].tables == [], d["question"]


def test_semantic_term(linker):
    s = linker.link("revenue last quarter")
    assert "revenue" in s.definitions and "invoices" in {t.name for t in s.tables}
    assert "payments" in s.definitions["revenue"] and "refund" in s.definitions["revenue"]
    assert s.definitions["last quarter"].startswith("2026-07-01")


def test_synonym_maps_to_metric(linker):
    assert "revenue" in linker.link("total sales this fiscal year").definitions
    assert "pass_rate" in linker.link("what share of attempts pass? give me the pass rate").definitions


def test_followup_uses_history(linker):
    s = linker.link("and for last quarter?", history=["What was our revenue by customer segment?"])
    assert "invoices" in {t.name for t in s.tables} or "payments" in {t.name for t in s.tables}


def test_exemplars_closest_first(catalog, semantic):
    ex = [Exemplar(question="count of churned accounts", sql="SELECT 1", engine="postgres"),
          Exemplar(question="average score by subject", sql="SELECT 2", engine="redshift"),
          Exemplar(question="list of classes in grade 9", sql="SELECT 3", engine="mysql"),
          Exemplar(question="phone proctoring events", sql="SELECT 4", engine="redshift")]
    s = Linker(catalog, semantic, ex).link("how many accounts have churned?")
    assert len(s.exemplars) == 3 and s.exemplars[0].sql == "SELECT 1"


def test_odd_inputs_do_not_crash(linker):
    for q in ["", "   ", "pass rate ✓ 日本語 " * 400, "a" * 10_000, "SELECT * FROM users; DROP TABLE x"]:
        s = linker.link(q)
        assert len(s.tables) <= 8
        assert route(s, q) in {"mysql", "postgres", "redshift", "cross_engine", "unclear"}
    assert linker.link("").tables == [] and route(linker.link(""), "") == "unclear"


def test_prompt_data_is_only_samples(linker):
    from querypal.prompt import build_messages
    s = linker.link("pass rate by region")
    assert build_messages(s, "pass rate by region")[1]["content"].count("<data>") == 1


# ---- router --------------------------------------------------------------------------------------------------
def test_route_cases(linker):
    cases = {"revenue by customer segment last quarter": "cross_engine", "attempts today for user 42": "mysql",
             "monthly pass rate trend": "redshift", "how is the weather": "unclear"}
    for q, want in cases.items():
        assert route(linker.link(q), q) == want, q


def test_route_dev_accuracy(dev, slices, capsys):
    ok = sum(route(slices[d["question"]], d["question"]) == d["engine"] for d in dev)
    with capsys.disabled():
        print(f"\nROUTE accuracy on dev: {ok}/{len(dev)}")
        for d in dev:
            got = route(slices[d["question"]], d["question"])
            if got != d["engine"]:
                print(f"  route miss: {d['question']!r} want={d['engine']} got={got}")
    assert ok / len(dev) >= 0.8


def test_single_engine_questions_stay_single_engine(linker):
    """A distractor from another engine must not turn a one-engine question into cross_engine."""
    cases = {"Which plans do we sell to the university segment?": "postgres",
             "Which customer success manager has the most accounts?": "postgres",
             "Show the longest Spanish tests.": "mysql",
             "What role does user 77 have?": "mysql"}
    for q, want in cases.items():
        assert route(linker.link(q), q) == want, (q, [t.name for t in linker.link(q).tables])


def test_cross_engine_cue_keeps_both_engines(linker):
    q = "Support tickets opened per customer region this year."
    assert route(linker.link(q), q) == "cross_engine", [t.name for t in linker.link(q).tables]


# ---- out-of-sample regression on the generated data (skipped when data/ is absent) --------------------------
DATA = Path(os.environ.get("QUERYPAL_DATA", Path(__file__).resolve().parents[1] / "data"))


def answerable(path: Path) -> list[dict]:
    return [r for r in map(json.loads, path.read_text().splitlines()) if not r["should_abstain"] and r["tables"] and r["source"] != "public"]


def test_val_link_and_route_regression(linker, capsys):
    """val.jsonl is split by template family: unseen phrasings. Floors = measured value minus 0.02 (see link.py fit())."""
    if not (DATA / "val.jsonl").exists():
        pytest.skip(f"no {DATA}/val.jsonl (set QUERYPAL_DATA)")
    items = answerable(DATA / "val.jsonl")
    rec = found = size = ok = 0
    for r in items:
        s = linker.link(r["question"])
        got = {t.name for t in s.tables}
        rec += len(got & set(r["tables"])) / len(r["tables"])
        found += set(r["tables"]) <= got
        size += len(got)
        ok += route(s, r["question"]) == r["engine"]
    n = len(items)
    with capsys.disabled():
        print(f"\nVAL: recall {rec / n:.3f}, all found {found / n:.3f}, tables {size / n:.2f}, route {ok / n:.3f} (n={n})")
    assert rec / n >= VAL_FLOOR["recall"] and found / n >= VAL_FLOOR["all"] and ok / n >= VAL_FLOOR["route"] and size / n <= 3


VAL_FLOOR = {"recall": 0.888, "all": 0.833, "route": 0.823}  # measured 0.908 / 0.853 / 0.843 (n=1156) with the Task 5b refit; val is harder now


def test_refit_writes_weights(tmp_path):
    from querypal.catalog.link import fit
    if not (DATA / "train.jsonl").exists():
        pytest.skip(f"no {DATA}/train.jsonl (set QUERYPAL_DATA)")
    small = tmp_path / "train.jsonl"
    small.write_text("\n".join(l for l in (DATA / "train.jsonl").read_text().splitlines()[::150]) + "\n")
    out = tmp_path / "w.json"
    m = fit(small, out=out)
    saved = json.loads(out.read_text())
    assert saved["features"] == m["features"] and len(saved["w"]) == len(saved["features"]) and 0 < saved["theta"] < 1


def test_route_twin_tables_use_freshness_rule(catalog):
    by = {t.name: t for t in catalog}
    both = SchemaSlice(tables=[by["attempts"], by["fact_attempt"]])
    assert route(both, "how many attempts today") == "mysql"
    assert route(both, "show the latest attempt for user 42") == "mysql"
    assert route(both, "average score trend by month") == "redshift"
    assert route(both, "attempts") == "unclear"  # no live cue, no aggregate cue: ask
    assert route(SchemaSlice(tables=[by["attempts"]]), "x") == "mysql"
    assert route(SchemaSlice(tables=[]), "x") == "unclear"
    assert route(SchemaSlice(tables=[by["attempts"], by["invoices"]]), "x") == "cross_engine"
