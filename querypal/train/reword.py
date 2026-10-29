"""Reword augmentation (cheap model): more phrasing for the template questions, same verified SQL.

For a stratified sample of template questions (every family, up to PER_FAMILY questions), Claude Haiku writes 2 rewordings
each. A rewording is kept only if it (1) keeps every literal the template put in the question (names, ids, numbers, time
phrases), every number and time word of the original, (2) is not a near-duplicate of the original or of another question
of the family (word-set overlap), (3) is at most 2x as long. A kept rewording inherits the SQL, the tables and the family
of its source question (make_data.add_rewordings), so no new SQL needs checking.

Cost: every call goes through teacher.call_claude (disk cache, budget guard TEACHER_BUDGET_USD on the shared ledger).
Planning price ASSUMPTION for Haiku 5.5 (teacher.PRICES): input 1 USD, output 5 USD per million tokens.

Run: TEACHER_BUDGET_USD=<ledger + allowed extra> python -m querypal.train.reword --out data/rewordings.jsonl --cache teacher_cache
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from querypal.train.teacher import BudgetExceeded, PRICES, _json, _ledger, call_claude, spent

REWORD_MODEL = "claude-haiku-5-5"
PER_FAMILY, PER_CALL, N_REWORDS, MAX_GROWTH, NEAR_DUP = 12, 12, 2, 2.0, 0.85
SYSTEM = "You rewrite business questions for a text-to-SQL training set. Answer with JSON only."
# time words the SQL depends on; a rewording must keep the ones the original has
TIME_RE = re.compile(r"\b(?:today|yesterday|right now|currently|at the moment|so far|year to date|(?:this|last|past|next) "
                     r"(?:\d+ )?(?:fiscal year|quarter|month|year|week|days?)|fy ?\d{4}|fiscal q\d|q[1-4])\b", re.I)


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _has(text: str, lit: str) -> bool:
    t, l = text.lower(), lit.lower()
    if l in t:
        return True
    return lit.isalpha() and lit.islower() and len(lit) >= 4 and lit.endswith("s") and l[:-1] in t  # schools -> school


def check(orig: str, new: str, literals: list[str], existing: list[str]) -> str | None:
    """None if the rewording is acceptable, else the reason: empty | long | literal | duplicate."""
    new = new.strip()
    if not new:
        return "empty"
    if len(new) > MAX_GROWTH * len(orig):
        return "long"
    numbers = re.findall(r"(?<![\d.])\d+(?:\.\d+)?", orig)
    if (any(not _has(new, l) for l in literals)
            or any(not re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", new) for n in numbers)
            or any(not _has(new, m) for m in TIME_RE.findall(orig))):
        return "literal"
    tn = _tokens(new)
    for other in [orig, *existing]:
        to = _tokens(other)
        if len(tn & to) / max(1, len(tn | to)) >= NEAR_DUP:
            return "duplicate"
    return None


def _prompt(questions: list[str]) -> str:
    qs = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    return f"""Rewrite each business question {N_REWORDS} times. Rules, all strict:
- Keep the meaning exactly. Do not add, drop or change any filter, measure, grouping or time range.
- Keep every literal value exactly as written, character for character: organization names, titles, ids, numbers,
  quoted text, and time phrases such as "last quarter", "FY2025", "March 2026", "today", "the past 30 days".
- Change the wording and the sentence structure (for example: a direct question, an imperative, a short noun phrase,
  a casual phrasing, a formal phrasing). The {N_REWORDS} rewordings must differ from each other and from the original.
- Plain business words. Never mention tables, columns or SQL. Each rewording is one sentence and at most twice as long
  as the original.

Questions:
{qs}

Answer with a JSON array of {len(questions)} arrays, in order; each inner array holds exactly {N_REWORDS} strings."""


def reword(sources: list[dict], cache_dir: Path, per_call: int = PER_CALL, call=call_claude, stats: dict | None = None) -> list[dict]:
    """sources: dicts with template_family, question, literals. Returns accepted rewordings
    [{template_family, source_question, question}]. Stops quietly (stats['budget_stop']) when the budget guard refuses."""
    stats = stats if stats is not None else {}
    rej = stats.setdefault("rejected", Counter())
    seen = defaultdict(list)  # family -> questions already in the family (sources and accepted rewordings)
    for s in sources:
        seen[s["template_family"]].append(s["question"])
    out = []
    ordered = sorted(sources, key=lambda s: s["template_family"])  # stable: a batch holds neighbouring families
    for i in range(0, len(ordered), per_call):
        batch = ordered[i:i + per_call]
        try:
            text = call(REWORD_MODEL, SYSTEM, _prompt([s["question"] for s in batch]), cache_dir, max_tokens=2500, temperature=1.0)
        except BudgetExceeded as e:
            stats["budget_stop"] = str(e)
            break
        stats["calls"] = stats.get("calls", 0) + 1
        try:
            answers = _json(text)
        except json.JSONDecodeError:
            answers = None
        if not isinstance(answers, list) or len(answers) != len(batch):
            stats["misaligned_batches"] = stats.get("misaligned_batches", 0) + 1
            continue
        for s, alts in zip(batch, answers):
            for new in (alts if isinstance(alts, list) else [])[:N_REWORDS]:
                if not isinstance(new, str):
                    continue
                fam = s["template_family"]
                why = check(s["question"], new, s.get("literals", []), seen[fam])
                if why:
                    rej[why] += 1
                    continue
                seen[fam].append(new.strip())
                out.append({"template_family": fam, "source_question": s["question"], "question": new.strip()})
    stats["accepted"] = len(out)
    return out


def sample_sources(recs: list[dict], per_family: int = PER_FAMILY) -> list[dict]:
    """Stratified: up to per_family questions of every family. Skips pure refusals (write, injection, tenant, out of scope)."""
    by = defaultdict(list)
    for r in recs:
        if not r["should_abstain"]:
            by[r["template_family"]].append(r)
    return [r for f in sorted(by) for r in random.Random(f"reword-{f}").sample(by[f], min(per_family, len(by[f])))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rewordings.jsonl")
    ap.add_argument("--cache", default="teacher_cache")
    ap.add_argument("--per-family", type=int, default=PER_FAMILY)
    ap.add_argument("--build-per-family", type=int, default=80, help="must equal make_data --per-family (same question pool)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    os.environ.setdefault("QUERYPAL_AUDIT_PATH", str(Path(a.out).parent / "audit.db"))
    from querypal.train import make_data, templates as T

    pools = T.load_pools(lambda e, s: make_data.run_sql(e, s).rows, a.seed)
    gold_fams = {f for fs in T.GOLD_FAMILIES.values() for f in fs}
    counts = {x.family: a.build_per_family for x in T.TEMPLATES if x.family not in gold_fams}
    recs = make_data.expand(pools, counts, a.seed)
    sources = sample_sources(recs, a.per_family)
    before, stats = spent(Path(a.cache)), {}
    print(f"{len(sources)} source questions from {len({s['template_family'] for s in sources})} families; "
          f"budget {os.environ.get('TEACHER_BUDGET_USD', '3.0')} USD, spent so far {before:.4f}", file=sys.stderr)
    done = reword(sources, Path(a.cache), stats=stats)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(d) + "\n" for d in done))
    led = _ledger(Path(a.cache))
    report = {**{k: (dict(v) if isinstance(v, Counter) else v) for k, v in stats.items()}, "sources": len(sources),
              "spent_before_usd": round(before, 4), "spent_total_usd": round(led["usd"], 4), "spent_this_run_usd": round(led["usd"] - before, 4),
              "ledger": led, "price_assumption_usd_per_mtok": PRICES[REWORD_MODEL]}
    Path(a.out).with_name("reword_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
