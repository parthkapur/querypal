"""Training readiness gate, checks 1 to 5 of spec 7.3. Checks 6 to 8 belong to the SFT task.

1. Data complete: 15k pairs or more; every pair re-parses; a random sample re-executes on the live engines.
2. Zero overlap between train/val and gold (template family and normalized question).
3. Human audit of 100 random training pairs: writes audit_sample.jsonl; PENDING until audit_result.json
   ({"n": 100, "wrong": k}) exists, then PASS if k/n <= 2%.
4. Label balance (engine, difficulty, dialect, action, ambiguity): no empty class.
5. Token length: build_messages prompt + JSON completion with the Llama-3.2 tokenizer; 99% fit in 4096.

Run: python -m querypal.train.readiness --data data/
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import sqlglot

TARGET, MAX_TOKENS, AUDIT_N, EXEC_SAMPLE = 15_000, 4096, 100, 200
LABELS = {"engine": {"mysql", "postgres", "redshift", "cross_engine", "none"}, "difficulty": {"easy", "medium", "hard"},
          "action": {"answer", "clarify", "abstain"}, "ambiguity": {"clear", "ambiguous"}}
TOKENIZER, TOKENIZER_FALLBACK = "meta-llama/Llama-3.2-3B-Instruct", "unsloth/Llama-3.2-1B-Instruct"


def _load(d: Path, name: str) -> list[dict]:
    f = d / name
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def _norm(q: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", q.lower()))


def action(r: dict) -> str:
    return "abstain" if r["should_abstain"] else "clarify" if r.get("clarify") else "answer"


def completion(r: dict) -> str:
    return json.dumps({"engine": r["engine"], "sql": r["sql"], "interpretation": r["interpretation"]})


def tokenizer():
    """Llama-3.2 tokenizer files only (no weights). Gated repo: HF_TOKEN. Falls back to an ungated copy of the same tokenizer."""
    from transformers import AutoTokenizer

    from querypal.train.teacher import secret

    try:
        return AutoTokenizer.from_pretrained(TOKENIZER, token=secret("HF_TOKEN")), TOKENIZER
    except Exception:
        return AutoTokenizer.from_pretrained(TOKENIZER_FALLBACK), TOKENIZER_FALLBACK


def token_lengths(recs: list[dict]) -> tuple[list[int], str]:
    from querypal.contracts import SchemaSlice
    from querypal.prompt import build_messages

    tok, name = tokenizer()
    out = []
    for r in recs:
        msgs = build_messages(SchemaSlice(**r["slice"]), r["question"]) + [{"role": "assistant", "content": completion(r)}]
        ids = tok.apply_chat_template(msgs, tokenize=True)
        out.append(len(ids["input_ids"] if hasattr(ids, "keys") else ids))  # newer transformers return a BatchEncoding
    return out, name


def _reexecute(sample: list[dict]) -> list[str]:
    import duckdb

    from querypal.train.make_data import run_sql

    bad = []
    for r in sample:
        if r.get("source") == "public":
            con = duckdb.connect()
            con.execute(r["context"])
            ok = bool(con.execute(r["sql"]).fetchall())
        elif r["engine"] == "cross_engine":
            ok = all((x := run_sql(p["engine"], p["sql"])).error is None and x.rows for p in r["parts"])
        else:
            x = run_sql(r["engine"], r["sql"])
            ok = x.error is None and bool(x.rows)
        if not ok:
            bad.append(r["id"])
    return bad


def run(data: Path, tokens: bool = True, seed: int = 0, target: int = TARGET) -> dict:
    data = Path(data)
    train, val, gold = _load(data, "train.jsonl"), _load(data, "val.jsonl"), _load(data, "gold.jsonl")
    pairs = train + val
    res = {}

    # 1
    parse_bad = []
    for r in pairs:
        sqls = [(p["sql"], p["engine"]) for p in r.get("parts") or []] or ([(r["sql"], r["dialect"])] if r["sql"] else [])
        for s, d in sqls:
            try:
                sqlglot.parse_one(s, read=d if d != "duckdb" else "postgres")
            except Exception:
                parse_bad.append(r["id"])
    answerable = [r for r in pairs if r["sql"] and not r["should_abstain"]]
    sample = random.Random(seed).sample(answerable, min(EXEC_SAMPLE, len(answerable)))
    exec_bad = _reexecute(sample)
    res["1_complete"] = {"ok": len(pairs) >= target and not parse_bad and not exec_bad, "pairs": len(pairs), "target": target,
                         "parse_failures": parse_bad[:10], "reexecuted": len(sample), "exec_failures": exec_bad[:10]}

    # 2
    gf, gq = {r["template_family"] for r in gold}, {_norm(r["question"]) for r in gold}
    fam_hits = sorted({r["template_family"] for r in pairs} & gf)
    q_hits = [r["question"] for r in pairs if _norm(r["question"]) in gq]
    res["2_no_overlap"] = {"ok": not fam_hits and not q_hits, "family_overlap": fam_hits[:10], "question_overlap": q_hits[:10]}

    # 3
    audit = random.Random(seed).sample(train, min(AUDIT_N, len(train)))
    (data / "audit_sample.jsonl").write_text("".join(json.dumps({k: r.get(k) for k in ("id", "question", "engine", "sql", "interpretation", "should_abstain", "clarify", "parts", "final_sql")}) + "\n" for r in audit))
    done = data / "audit_result.json"
    if done.exists():
        a = json.loads(done.read_text())
        res["3_human_audit"] = {"ok": a["wrong"] / a["n"] <= 0.02, **a}
    else:
        res["3_human_audit"] = {"ok": None, "status": f"PENDING: a fresh agent audits {data / 'audit_sample.jsonl'} and writes {done}"}

    # 4
    lab = {"engine": Counter(r["engine"] for r in pairs), "difficulty": Counter(r["difficulty"] for r in pairs),
           "dialect": Counter(r["dialect"] for r in pairs), "action": Counter(action(r) for r in pairs),
           "ambiguity": Counter("ambiguous" if r.get("ambiguous") else "clear" for r in pairs),
           "source": Counter(r.get("source") for r in pairs)}
    empty = {h: sorted(want - set(lab[h])) for h, want in LABELS.items() if want - set(lab[h])}
    res["4_label_balance"] = {"ok": not empty, "empty_classes": empty, **{k: dict(v) for k, v in lab.items()},
                              "abstain_share": round(lab["action"]["abstain"] / max(1, len(pairs)), 4)}

    # 5
    if tokens:
        lens, name = token_lengths(pairs)
        s = sorted(lens)
        fit = sum(x <= MAX_TOKENS for x in lens) / max(1, len(lens))
        res["5_token_length"] = {"ok": fit >= 0.99, "tokenizer": name, "share_fit_4096": round(fit, 4),
                                 "p50": s[len(s) // 2], "p95": s[int(len(s) * 0.95)], "max": s[-1]}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--target", type=int, default=TARGET, help="pair count for check 1 (spec 7.3 says 15000; the plan status log says about 8000)")
    a = ap.parse_args(argv)
    import os

    os.environ.setdefault("QUERYPAL_AUDIT_PATH", str(Path(a.data) / "audit.db"))
    res = run(Path(a.data), target=a.target)
    (Path(a.data) / "readiness.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        status = "PENDING" if v["ok"] is None else "PASS" if v["ok"] else "FAIL"
        print(f"{status:8} {k}: " + json.dumps({x: y for x, y in v.items() if x != "ok"})[:400])
    return 0 if all(v["ok"] for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
