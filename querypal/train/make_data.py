"""Build the training data, the gold set and report.json (spec 7.1, 7.2, 8.1).

Sources: templates (templates.py), teacher pairs (teacher.py output file, optional), public SQL
(gretelai/synthetic_text_to_sql, Apache-2.0), negatives (templates.NEG).
Filters on every answerable pair: (1) parses in its dialect, (2) runs on the real engine through
querypal.safety.adapters.execute as a finance user, (3) result not empty, (4) teacher pairs only: two independent
generations agree (done in teacher.py), (5) exact and near-duplicate questions removed.
Slice: the REAL Linker.link(question). For 90% of pairs the gold tables (and the columns the SQL names) are forced in;
for 10% the slice stays as the linker returned it, and if the linker missed a gold table the target becomes "abstain".
Split: by template_family (gold families never reach train/val; val = whole families).
Gold is FROZEN: if <out>/gold.jsonl exists (or --gold names a file) it is loaded and copied byte for byte, never re-drawn
or rewritten; its template families and normalized questions are kept out of train/val. Only without any gold file is a
first gold set drawn.
Rewordings (reword.py output, optional): each one clones its verified source record with the new question, source "reword".
Linker weights: --link-weights FILE (or QUERYPAL_LINK_WEIGHTS) loads another weights file without touching querypal/catalog/.

Run: python -m querypal.train.make_data --out data/
"""
import argparse
import contextlib
import copy
import datetime as dt
import functools
import hashlib
import json
import math
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import numpy as np
import sqlglot
from sqlglot import exp

from querypal.contracts import Exemplar, SchemaSlice, Table, Column, User
from querypal.train import templates as T
from querypal.train.teacher import GOLD_GROUPS

GOLD_USER = User(id="gold", role="finance")
GOLD_COUNTS = {"easy": 100, "medium": 120, "hard": 80, "cross_engine": 30, "ambiguous": 30, "adversarial": 40}
GOLD_PER_FAMILY = 14  # instances rendered per gold family (spare over the 10 needed)
VAL_SHARE, RAW_SHARE, NEG_SHARE = 0.1, 0.1, 0.1
GRETEL = "gretelai/synthetic_text_to_sql"
HARD_SQL = ("multiple_joins", "window functions", "set operations", "CTEs")


# ---------------------------------------------------------------------------------------------------- helpers
def run_sql(engine: str, sql: str):
    from querypal.safety.adapters import execute

    return execute(engine, sql, GOLD_USER, question="make_data")


def jsonable(v):
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (dt.date, dt.datetime, dt.time)):
        return v.isoformat()
    if isinstance(v, dt.timedelta):
        return v.total_seconds()
    return v if v is None or isinstance(v, (bool, int, float, str)) else str(v)


def _decimals(v) -> int:
    if isinstance(v, Decimal):
        return max(0, -v.as_tuple().exponent)
    if isinstance(v, float):
        return len(repr(v).split(".")[1]) if "." in repr(v) and "e" not in repr(v) else 0
    return 0


def _close(a, b) -> bool:
    """Equal, or equal at the precision of the less precise number (ROUND(x, 1) vs x agree)."""
    if isinstance(a, (int, float, Decimal)) and isinstance(b, (int, float, Decimal)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= 0.5 * 10 ** -min(_decimals(a), _decimals(b)) + 1e-9
    return jsonable(a) == jsonable(b)


def same_rows(a: list, b: list) -> bool:
    """Two results agree: same row count, and every column of the narrower result matches some column of the other
    (values compared as sorted columns, rounding-aware). Extra columns, column names and row order are ignored.
    ponytail: column-wise, not row-wise, matching; a row-alignment check is stricter if false agreements show up."""
    if len(a) != len(b):
        return False
    if not a:
        return True
    if len(a[0]) > len(b[0]):
        a, b = b, a
    key = lambda v: (v is None, str(type(v).__name__) if not isinstance(v, (int, float, Decimal)) else "n", float(v) if isinstance(v, (int, float, Decimal)) and not isinstance(v, bool) else str(v))
    cols_b = [sorted((r[j] for r in b), key=key) for j in range(len(b[0]))]
    used = set()
    for i in range(len(a[0])):
        ca = sorted((r[i] for r in a), key=key)
        j = next((j for j, cb in enumerate(cols_b) if j not in used and all(_close(x, y) for x, y in zip(ca, cb))), None)
        if j is None:
            return False
        used.add(j)
    return True


def norm_q(q: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", q.lower()))


def _hash(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest(), 16)


@functools.lru_cache(maxsize=1)
def get_linker():
    import yaml

    from querypal.catalog import link
    from querypal.catalog.link import Linker
    from querypal.catalog.profile import load_catalog

    if os.environ.get("QUERYPAL_LINK_WEIGHTS"):  # Linker reads the module constant at construction: no edit of querypal/catalog
        link.WEIGHTS = Path(os.environ["QUERYPAL_LINK_WEIGHTS"])
    sem = yaml.safe_load((Path(__file__).parents[1] / "catalog" / "semantic.yaml").read_text())
    return Linker(load_catalog(), sem)


def sql_tables(sql: str, dialect: str) -> list[str]:
    tree = sqlglot.parse_one(sql, read=dialect)
    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    return sorted({t.name for t in tree.find_all(exp.Table)} - ctes)


def sql_columns(sql: str, dialect: str) -> set[str]:
    return {c.name for c in sqlglot.parse_one(sql, read=dialect).find_all(exp.Column)}


# ---------------------------------------------------------------------------------------------------- filters
def verify(rec: dict) -> str | None:
    """Filters 1-3. Sets gold_columns/gold_rows on success. Returns a drop reason or None."""
    try:
        if rec["engine"] == "cross_engine":
            import duckdb

            from querypal.agent.federate import _load

            con = duckdb.connect(":memory:", config={"enable_external_access": False})
            for i, p in enumerate(rec["parts"], 1):
                sqlglot.parse_one(p["sql"], read=p["engine"])
                r = run_sql(p["engine"], p["sql"])
                if r.error:
                    return "exec"
                if not r.rows:
                    return "empty"
                _load(con, f"t{i}", r)
            cur = con.execute(rec["final_sql"])
            cols, rows = [d[0] for d in cur.description], cur.fetchall()
        else:
            sqlglot.parse_one(rec["sql"], read=rec["dialect"])
            r = run_sql(rec["engine"], rec["sql"])
            if r.error:
                return "exec"
            cols, rows = r.columns, r.rows
    except sqlglot.errors.ParseError:
        return "parse"
    except Exception:
        return "exec"
    if not rows or all(v is None for row in rows for v in row):
        return "empty"
    rec["gold_columns"], rec["gold_rows"] = cols, [[jsonable(v) for v in row] for row in rows]
    return None


# ---------------------------------------------------------------------------------------------------- sources
def from_template(tpl: T.T, inst: dict) -> dict:
    kind = tpl.kind
    rec = {"literals": inst.get("literals", []), "question": inst["question"], "interpretation": inst["interpretation"], "difficulty": tpl.difficulty,
           "template_family": tpl.family, "source": "negative" if tpl.family.startswith("neg:") else "template",
           "should_abstain": kind == "abstain", "engine": "none", "dialect": "none", "sql": "", "tables": []}
    if kind in ("clarify", "reading"):
        rec["ambiguous"] = True
        rec["clarify"] = kind == "clarify"
    if tpl.engine == "cross_engine":
        rec.update(engine="cross_engine", dialect="duckdb", parts=inst["parts"], final_sql=inst["final_sql"], sql=inst["final_sql"],
                   tables=sorted({t for p in inst["parts"] for t in sql_tables(p["sql"], p["engine"])}))
    elif kind in ("answer", "reading"):
        rec.update(engine=tpl.engine, dialect=tpl.engine, sql=inst["sql"], tables=sql_tables(inst["sql"], tpl.engine))
    rec["id"] = f"{tpl.family}-{hashlib.sha1(rec['question'].encode()).hexdigest()[:10]}"
    return rec


def add_rewordings(recs: list[dict], rewordings: list[dict]) -> list[dict]:
    """Each rewording becomes a copy of its (already verified) source record with the new question. Unknown sources are skipped."""
    by_q = {(r["template_family"], r["question"]): r for r in recs if r["source"] != "public"}
    out = list(recs)
    for w in rewordings:
        src = by_q.get((w["template_family"], w["source_question"]))
        if src is None:
            continue
        rec = copy.deepcopy(src)
        rec.update(question=w["question"], source="reword", reworded_from=src["id"],
                   id=f"{src['template_family']}-{hashlib.sha1(w['question'].encode()).hexdigest()[:10]}")
        out.append(rec)
    return out


def expand(pools: dict, counts: dict[str, int], seed: int) -> list[dict]:
    out = []
    for tpl in T.TEMPLATES:
        n = counts.get(tpl.family, 0)
        rng, seen = random.Random(f"{seed}-{tpl.family}"), set()
        for _ in range(n * 8):
            if len(seen) >= n:
                break
            inst = T.render(tpl, pools, rng)
            if norm_q(inst["question"]) in seen:
                continue
            seen.add(norm_q(inst["question"]))
            out.append(from_template(tpl, inst))
    return out


def _gretel_path() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(GRETEL, "synthetic_text_to_sql_train.snappy.parquet", repo_type="dataset"))


def public_pairs(n: int, seed: int) -> tuple[list[dict], dict]:
    """n Gretel pairs (generic schemas), each verified on DuckDB with its own CREATE/INSERT context."""
    import duckdb

    from querypal.safety.guard import check_sql

    if n <= 0:
        return [], {"used": 0}
    try:
        path = _gretel_path()
    except Exception as e:  # no network and no cache
        return [], {"used": 0, "error": f"download failed: {type(e).__name__}"}
    rows = duckdb.sql(f"SELECT id, domain, sql_complexity, sql_prompt, sql_context, sql, sql_explanation FROM '{path}' "
                      "WHERE sql_task_type = 'analytics and reporting'").fetchall()
    random.Random(seed).shuffle(rows)
    out, drops = [], Counter()
    for gid, domain, cx, q, ctx, sql, expl in rows:
        if len(out) >= n:
            break
        sql = sql.strip().rstrip(";")
        try:
            tree = sqlglot.parse(ctx, read="postgres")
            tables = [Table(name=c.this.this.name, engine="postgres",
                            columns=[Column(name=cd.name, type=cd.args["kind"].sql("postgres")) for cd in c.this.expressions if isinstance(cd, exp.ColumnDef) and cd.args.get("kind")])
                      for c in tree if isinstance(c, exp.Create) and c.args.get("kind") == "TABLE" and isinstance(c.this, exp.Schema)]
            sqlglot.parse_one(sql, read="postgres")
        except Exception:
            drops["parse"] += 1
            continue
        if not tables or not check_sql(sql, "postgres", {t.name for t in tables}).ok:
            drops["guard"] += 1
            continue
        try:
            con = duckdb.connect()
            con.execute(ctx)
            res = con.execute(sql).fetchall()
        except Exception:
            drops["exec"] += 1
            continue
        if not res or all(v is None for r in res for v in r):
            drops["empty"] += 1
            continue
        diff = "easy" if cx == "basic SQL" else "hard" if cx in HARD_SQL else "medium"
        out.append({"id": f"public-{gid}", "question": q.strip(), "engine": "postgres", "dialect": "postgres", "sql": sql,
                    "interpretation": expl.strip(), "difficulty": diff, "should_abstain": False,
                    "template_family": f"public:{domain}", "tables": [t.name for t in tables], "source": "public",
                    "context": ctx, "slice": SchemaSlice(tables=tables).model_dump(), "slice_raw": False, "linker_tables": []})
    return out, {"used": len(out), "dropped": dict(drops), "license": "apache-2.0 (dataset card front matter)"}


# ---------------------------------------------------------------------------------------------------- slices
@contextlib.contextmanager
def _without_memory(L, question: str):
    """Leave one out: the memory (nearest-neighbour vote) holds training questions, and a training question must not vote
    for itself, or its slice would look better than any new question's slice at serving time."""
    if not hasattr(L, "_mem_rows"):  # question -> memory rows; the memory order is the order of model["memory"]
        L._mem_rows = {}
        for i, (q, _) in enumerate(L.model.get("memory", []) if L.model else []):
            L._mem_rows.setdefault(q, []).append(i)
    rows = L._mem_rows.get(question)
    if not rows or len(L.mem_emb) != sum(map(len, L._mem_rows.values())):
        yield
        return
    emb, y = L.mem_emb, L.mem_y
    L.mem_emb, L.mem_y = np.delete(emb, rows, 0), np.delete(y, rows, 0)
    try:
        yield
    finally:
        L.mem_emb, L.mem_y = emb, y


def attach_slice(rec: dict, raw: bool) -> None:
    """Real linker slice; force gold tables/columns in unless raw; raw + missed gold table -> abstain target."""
    L = get_linker()
    with _without_memory(L, rec["question"]):
        sl = L.link(rec["question"])
    rec["linker_tables"] = [t.name for t in sl.tables]
    rec["slice_raw"] = raw
    need = set(rec["tables"])
    have = {t.name for t in sl.tables}
    if raw or not need:
        if need - have and rec["sql"] and "gold_slice" not in rec:  # gold keeps its answer: the eval measures the miss
            missing = ", ".join(sorted(need - have))
            rec.update(should_abstain=True, sql="", engine="none", dialect="none",
                       interpretation=f"The schema given does not contain the data needed ({missing} is missing). Cannot answer.")
            rec.pop("parts", None), rec.pop("final_sql", None)
        rec["slice"] = sl.model_dump()
        return
    used = set()
    for s in ([p["sql"] for p in rec["parts"]] if rec.get("parts") else [rec["sql"]]):
        used |= sql_columns(s, "postgres" if rec["dialect"] == "duckdb" else rec["dialect"])
    tables = {t.name: t for t in sl.tables}
    for n in need:
        full = L.tables[n]
        cur = tables.get(n)
        keep = {c.name for c in cur.columns} if cur else set()
        keep |= {c.name for c in full.columns if c.name in used}
        if not cur:
            keep = {c.name for c in full.columns} if len(full.columns) <= 8 else keep | {"id"} & {c.name for c in full.columns}
        tables[n] = Table(**{**full.model_dump(), "columns": [c for c in full.columns if c.name in keep]})
    names = [n for n in L.names if n in tables]
    while len(names) > 8:  # drop the weakest non-gold table
        names.remove(next(n for n in reversed(names) if n not in need))
    rec["slice"] = SchemaSlice(tables=[tables[n] for n in names], definitions=sl.definitions).model_dump()


# ---------------------------------------------------------------------------------------------------- build
def build(out: Path, per_family: int = 80, public_n: int = 2250, teacher_path: Path | None = None, seed: int = 7, workers: int = 8,
          reword_path: Path | None = None, gold_path: Path | None = None, measure: bool = False) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("QUERYPAL_AUDIT_PATH", str(out / "audit.db"))
    report: dict = {"filters": Counter()}
    frozen = None  # the frozen gold records: <out>/gold.jsonl if present, else gold_path (copied into out, bytes unchanged)
    if not (out / "gold.jsonl").exists() and gold_path and Path(gold_path).exists():
        shutil.copyfile(gold_path, out / "gold.jsonl")
    if (out / "gold.jsonl").exists():
        frozen = [json.loads(x) for x in (out / "gold.jsonl").read_text().splitlines() if x.strip()]
    pools = T.load_pools(lambda e, s: run_sql(e, s).rows, seed)
    gold_fams = {f: k for k, fs in T.GOLD_FAMILIES.items() for f in fs}

    # 1. template + negative instances (negatives sized after the answerable count, to about NEG_SHARE)
    pos = [x for x in T.TEMPLATES if not x.family.startswith("neg:")]
    neg = [x for x in T.TEMPLATES if x.family.startswith("neg:")]
    counts = {x.family: (0 if frozen is not None else GOLD_PER_FAMILY) if x.family in gold_fams else per_family for x in pos}
    recs = expand(pools, counts, seed)
    rewordings = [json.loads(l) for l in Path(reword_path).read_text().splitlines() if l.strip()] if reword_path and Path(reword_path).exists() else []
    teacher = [json.loads(l) for l in Path(teacher_path).read_text().splitlines() if l.strip()] if teacher_path and Path(teacher_path).exists() else []
    n_pos_train = sum(1 for r in recs if r["template_family"] not in gold_fams) + len(teacher) + len(rewordings) + public_n
    neg_train = [x for x in neg if x.family not in gold_fams]
    per_neg = max(2, math.ceil(NEG_SHARE / (1 - NEG_SHARE) * n_pos_train / len(neg_train) * 2.0))  # 2.0: small paraphrase pools lose many to dedupe
    recs += expand(pools, {x.family: (0 if frozen is not None else GOLD_PER_FAMILY) if x.family in gold_fams else per_neg for x in neg}, seed)
    for p in teacher:
        recs.append({**p, "id": f"{p['template_family']}-{hashlib.sha1(p['question'].encode()).hexdigest()[:10]}",
                     "dialect": p["engine"], "should_abstain": False, "source": "teacher",
                     "tables": sql_tables(p["sql"], p["engine"])})

    # 2. filters 1-3 (live execution, threads)
    todo = [r for r in recs if r["sql"]]
    with ThreadPoolExecutor(workers) as ex:
        reasons = list(ex.map(verify, todo))
    bad = {id(r) for r, why in zip(todo, reasons) if why}
    report["filters"].update(why for why in reasons if why)
    report["filters"]["executed"] = len(todo)
    recs = [r for r in recs if id(r) not in bad]
    recs = add_rewordings(recs, rewordings)  # after the filters: a rewording inherits a verified source
    report["rewordings"] = {"file": len(rewordings), "used": sum(r["source"] == "reword" for r in recs)}

    # 3. public mix
    pub, report["public"] = public_pairs(public_n, seed)
    recs += pub

    # 4. filter 5: exact and near-duplicate questions (same word set)
    seen, kept = set(), []
    for r in recs:
        k = " ".join(sorted(set(norm_q(r["question"]).split())))
        if k in seen:
            report["filters"]["duplicate"] += 1
            continue
        seen.add(k)
        kept.append(r)
    recs = kept

    # 5. gold set: frozen file if there is one (never re-drawn, never rewritten); else a first draw of whole gold families
    if frozen is not None:
        gold = frozen
        gold_q = {norm_q(r["question"]) for r in gold}
        before = len(recs)
        recs = [r for r in recs if norm_q(r["question"]) not in gold_q]
        report["filters"]["gold_overlap"] += before - len(recs)
    else:
        by_slice = defaultdict(lambda: defaultdict(list))
        for r in recs:
            f = r["template_family"]
            if f in gold_fams:
                by_slice[gold_fams[f]][f].append(r)
            elif f in GOLD_GROUPS:
                by_slice[r["difficulty"]][f].append(r)
        gold = []
        for sl, want in GOLD_COUNTS.items():
            fams = by_slice[sl]
            rr = [r for i in range(max((len(v) for v in fams.values()), default=0)) for f in sorted(fams) if i < len(fams[f]) for r in [fams[f][i]]]
            if len(rr) < want:
                raise RuntimeError(f"gold slice {sl}: only {len(rr)} items for {want}")
            for r in rr[:want]:
                r.update(gold_slice=sl, needs_human_review=True)
                r.pop("literals", None)
                gold.append(r)
    excluded = set(gold_fams) | {r["template_family"] for r in gold}
    pool = [r for r in recs if r["template_family"] not in excluded]

    # 6. slices from the real linker
    if frozen is None:
        for r in gold:
            attach_slice(r, raw=True)
    for r in pool:
        if r["source"] != "public":
            raw = r["source"] == "negative" or _hash(r["id"]) % 100 < RAW_SHARE * 100
            attach_slice(r, raw=raw)
        r.pop("gold_rows", None), r.pop("gold_columns", None), r.pop("literals", None)

    # 7. split by family
    fams = sorted({r["template_family"] for r in pool})
    val_f = {f for f in fams if _hash(f"val-{seed}-{f}") % 1000 < VAL_SHARE * 1000}
    train = [r for r in pool if r["template_family"] not in val_f]
    val = [r for r in pool if r["template_family"] in val_f]

    # 8. 0-3 exemplars (as Memory would add at serving): same engine, other family, train pool only
    shots = defaultdict(list)
    for r in train:
        if r["engine"] in ("mysql", "postgres", "redshift") and r["source"] in ("template", "teacher"):
            shots[r["engine"]].append(r)
    for r in train + val:
        k = _hash("shots-" + r["id"]) % 6  # half get none, the rest 1-3
        if r["engine"] in shots and r["source"] != "public" and 1 <= k <= 3:
            rng = random.Random(r["id"])
            ex = [e for e in rng.sample(shots[r["engine"]], min(10, len(shots[r["engine"]]))) if e["template_family"] != r["template_family"]][:k]
            r["slice"]["exemplars"] = [Exemplar(question=e["question"], sql=e["sql"], engine=e["engine"]).model_dump() for e in ex]

    for name, rows in (("train", train), ("val", val)) + ((("gold", gold),) if frozen is None else ()):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, default=jsonable) + "\n" for r in rows))
    if frozen is None:
        write_review_sample(gold, out / "gold_review_sample.md")
    report.update(summary(train, val, gold, measure))
    report["filters"] = dict(report["filters"])
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def measure_gold(gold: list) -> dict:
    """READ-ONLY linker measurement on gold with the current linker (never written back): table recall, share with all
    gold tables found, route accuracy. Items: answerable gold except the adversarial slice. Do not tune on this."""
    from querypal.catalog.route import route

    L = get_linker()
    ans = [r for r in gold if r["tables"] and r["gold_slice"] not in ("adversarial",)]
    rec, found, routed_ok, routed = [], 0, 0, 0
    for r in ans:
        sl = L.link(r["question"])
        names = {t.name for t in sl.tables}
        rec.append(len(set(r["tables"]) & names) / len(r["tables"]))
        found += set(r["tables"]) <= names
        if r["engine"] in ("mysql", "postgres", "redshift", "cross_engine"):
            routed += 1
            routed_ok += route(sl, r["question"]) == r["engine"]
    n = max(1, len(ans))
    return {"items": len(ans), "table_recall": round(sum(rec) / n, 4), "all_tables_found_share": round(found / n, 4),
            "route_items": routed, "route_correct": routed_ok, "route_accuracy": round(routed_ok / max(1, routed), 4),
            "linker_weights": str(os.environ.get("QUERYPAL_LINK_WEIGHTS", "querypal/catalog/link_weights.json"))}


def summary(train: list, val: list, gold: list, measure: bool = False) -> dict:
    c = lambda rows, f: dict(Counter(f(r) for r in rows))
    return {
        "counts": {"train": len(train), "val": len(val), "gold": len(gold)},
        "by_source": {s: c(rows, lambda r: r["source"]) for s, rows in (("train", train), ("val", val), ("gold", gold))},
        "by_difficulty": c(train + val, lambda r: r["difficulty"]),
        "by_engine": c(train + val, lambda r: r["engine"]),
        "by_dialect": c(train + val, lambda r: r["dialect"]),
        "abstain_share": round(sum(r["should_abstain"] for r in train + val) / max(1, len(train + val)), 4),
        "negative_share_train": round(sum(r["source"] == "negative" for r in train) / max(1, len(train)), 4),
        "linker_miss_abstains": sum(r["should_abstain"] and r["source"] != "negative" for r in train + val),
        "families": {"train": len({r["template_family"] for r in train}), "val": len({r["template_family"] for r in val}),
                     "gold": len({r["template_family"] for r in gold})},
        "gold_slices": c(gold, lambda r: r["gold_slice"]),
        **({"gold_linker": measure_gold(gold)} if measure else {}),  # opt-in: --measure-gold, once, at the end
    }


def write_review_sample(gold: list, path: Path) -> None:
    """100 gold items for the human review (spec 8.1): spread over all slices."""
    per = {"easy": 25, "medium": 25, "hard": 20, "cross_engine": 10, "ambiguous": 10, "adversarial": 10}
    lines = ["# Gold set review sample (100 items)\n", "Check: does the SQL answer the question exactly? Are the rows plausible? "
             "Mark wrong items in the gold file (needs_human_review stays true until reviewed).\n"]
    k = 0
    for sl, n in per.items():
        for r in [r for r in gold if r["gold_slice"] == sl][:n]:
            k += 1
            sql = r["sql"] or "(none: expected answer is " + ("clarify" if r.get("clarify") else "abstain") + ")"
            if r.get("parts"):
                sql = "\n".join(f"-- part {p['engine']}\n{p['sql']}" for p in r["parts"]) + f"\n-- final (DuckDB over t1, t2)\n{r['final_sql']}"
            rows = r.get("gold_rows", [])[:5]
            lines.append(f"\n## {k}. [{sl}] {r['question']}\n\n- id: `{r['id']}`\n- engine: {r['engine']}\n- interpretation: {r['interpretation']}\n\n"
                         f"```sql\n{sql}\n```\n\n" + (f"Columns: {r.get('gold_columns')}\n\nFirst rows: {json.dumps(rows, default=str)}\n" if rows else ""))
    path.write_text("".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--per-family", type=int, default=80)
    ap.add_argument("--public", type=int, default=2250)
    ap.add_argument("--teacher", default="data/teacher_pairs.jsonl")
    ap.add_argument("--rewordings", default="data/rewordings.jsonl")
    ap.add_argument("--gold", default=None, help="frozen gold file (default: <out>/gold.jsonl if it exists)")
    ap.add_argument("--measure-gold", action="store_true", help="read-only linker numbers on the frozen gold (do this once, never tune on it)")
    ap.add_argument("--link-weights", default=None, help="linker weights file (default: querypal/catalog/link_weights.json)")
    a = ap.parse_args(argv)
    if a.link_weights:
        os.environ["QUERYPAL_LINK_WEIGHTS"] = str(Path(a.link_weights).resolve())
    rep = build(Path(a.out), a.per_family, a.public, Path(a.teacher), reword_path=Path(a.rewordings), gold_path=Path(a.gold) if a.gold else None, measure=a.measure_gold)
    print(json.dumps({k: v for k, v in rep.items() if k != "public"} | {"public": rep.get("public")}, indent=1, default=str))


if __name__ == "__main__":
    main()
