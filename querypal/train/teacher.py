"""Teacher synthesis (spec 7.2): Claude writes question + SQL pairs for a table group; a second, independent Claude call
writes SQL for the same questions; both run on the live engine; a pair is kept only if the two results agree
(filter 4). Hard disagreements may go to Opus for review (capped).

Cost control (mandatory, user has not approved a budget yet):
- TEACHER_BUDGET_USD (default 3.0) caps the TOTAL spend recorded in <cache_dir>/spend.json, across runs.
- Every call is refused BEFORE it is sent if (spent + worst-case cost of the call) would pass the budget.
- Every call is cached on disk by sha256(model, system, prompt, max_tokens, temperature): reruns cost nothing.
- The API key is read from ANTHROPIC_API_KEY, else from the .env file named by QUERYPAL_ENV_FILE (default ./.env).
  It is never printed, logged or written anywhere.

Pilot: python -m querypal.train.teacher --pilot 150 --out data/teacher_pairs.jsonl
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

GEN_MODEL, REVIEW_MODEL = "claude-sonnet-5-5", "claude-opus-5-5"
# ASSUMPTION (planning prices, may be off): USD per million tokens (input, output).
PRICES = {"claude-sonnet-5-5": (3.0, 15.0), "claude-opus-5-5": (15.0, 75.0),
          "claude-haiku-5-5": (1.0, 5.0)}  # Haiku 5.5 price is a planning ASSUMPTION (rewordings, reword.py)
OPUS_MAX_CALLS = int(os.environ.get("TEACHER_OPUS_MAX", "4"))  # Opus reviews only hard disagreements, sparingly
API_URL = "https://api.anthropic.com/v1/messages"

# Table groups the teacher writes about (one engine each). The "gold" groups feed only the gold set.
GROUPS = [
    ["organizations", "users"], ["users", "classes", "organizations"], ["tests", "test_questions", "questions"],
    ["attempts", "tests"], ["attempts", "organizations"], ["test_assignments", "tests", "users"],
    ["invoices", "payments"], ["contracts", "plans"], ["support_tickets"], ["crm_accounts", "contracts"],
    ["content_licenses", "crm_accounts"],
    ["fact_attempt", "dim_date"], ["fact_response"], ["daily_org_usage", "dim_date"], ["proctoring_events", "fact_attempt"],
    ["candidate_funnel"], ["responses", "questions", "attempts"], ["crm_accounts", "support_tickets"],
]
GOLD_GROUPS = {"teacher:support_tickets", "teacher:candidate_funnel"}


class BudgetExceeded(RuntimeError):
    pass


def family(tables: list[str]) -> str:
    return "teacher:" + "+".join(tables)


def budget() -> float:
    return float(os.environ.get("TEACHER_BUDGET_USD", "3.0"))


def _ledger(cache_dir: Path) -> dict:
    f = Path(cache_dir) / "spend.json"
    return json.loads(f.read_text()) if f.exists() else {"usd": 0.0, "calls": 0, "input_tokens": 0, "output_tokens": 0, "by_model": {}}


def spent(cache_dir: Path) -> float:
    return _ledger(cache_dir)["usd"]


def cache_key(model: str, system: str, prompt: str, max_tokens: int, temperature: float = 1.0) -> str:
    return hashlib.sha256(json.dumps([model, system, prompt, max_tokens, temperature]).encode()).hexdigest()


def secret(name: str) -> str | None:
    """Env var, else the .env file named by QUERYPAL_ENV_FILE (default ./.env). Never print the value."""
    if os.environ.get(name):
        return os.environ[name]
    env = Path(os.environ.get("QUERYPAL_ENV_FILE", ".env"))
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name and v.strip():
                return v.strip().strip('"').strip("'")
    return None


def _api_key() -> str:
    if key := secret("ANTHROPIC_API_KEY"):
        return key
    raise RuntimeError("ANTHROPIC_API_KEY not set (env var or QUERYPAL_ENV_FILE)")


def call_claude(model: str, system: str, prompt: str, cache_dir: Path, max_tokens: int = 4000, temperature: float = 1.0) -> str:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"{cache_key(model, system, prompt, max_tokens, temperature)}.json"
    if f.exists():
        return json.loads(f.read_text())["text"]
    pin, pout = PRICES[model]
    worst = (len(system) + len(prompt)) / 3 * pin / 1e6 + max_tokens * pout / 1e6  # ~3 chars per token, full output
    led = _ledger(cache_dir)
    if led["usd"] + worst > budget():
        raise BudgetExceeded(f"spent {led['usd']:.4f} + worst case {worst:.4f} USD would pass TEACHER_BUDGET_USD={budget()}")
    import httpx

    r = httpx.post(API_URL, timeout=300, json={
        "model": model, "max_tokens": max_tokens, "system": system,  # this model refuses `temperature`; kept only in the cache key
        "messages": [{"role": "user", "content": prompt}]},
        headers={"x-api-key": _api_key(), "anthropic-version": "2023-06-01", "content-type": "application/json"})
    if r.status_code != 200:
        raise RuntimeError(f"API error {r.status_code}: {r.text[:300]}")  # body never contains the key
    d = r.json()
    text = "".join(b.get("text", "") for b in d["content"] if b.get("type") == "text")
    u = d["usage"]
    cost = u["input_tokens"] * pin / 1e6 + u["output_tokens"] * pout / 1e6
    led["usd"] += cost
    led["calls"] += 1
    led["input_tokens"] += u["input_tokens"]
    led["output_tokens"] += u["output_tokens"]
    m = led["by_model"].setdefault(model, {"usd": 0.0, "calls": 0})
    m["usd"] += cost
    m["calls"] += 1
    (cache_dir / "spend.json").write_text(json.dumps(led, indent=1))
    f.write_text(json.dumps({"text": text, "usage": u, "cost_usd": cost}))
    return text


# ---------------------------------------------------------------------------------------------------- synthesis
def _schema(tables: list[str]) -> tuple[str, str, str]:
    """(engine, schema text, definitions text) for a table group, from the real catalog and semantic layer."""
    import yaml

    from querypal.catalog.link import _metric_definition, TODAY
    from querypal.catalog.profile import load_catalog

    cat = {t.name: t for t in load_catalog()}
    engine = cat[tables[0]].engine
    lines = []
    for n in tables:
        t = cat[n]
        cols = ", ".join(f"{c.name} {c.type}" + (f" [values: {', '.join(c.samples)}]" if c.samples else "") for c in t.columns)
        lines.append(f"{n}({cols}) -- {t.description}")
    sem = yaml.safe_load((Path(__file__).parents[1] / "catalog" / "semantic.yaml").read_text())
    defs = [f"{k}: {_metric_definition(m, TODAY)}" for k, m in sem["metrics"].items() if set(m["tables"]) <= set(tables)]
    return engine, "\n".join(lines), "\n".join(defs)


TIME_WORDS = ("last quarter, this quarter, last month, this month, this fiscal year, last fiscal year, FY2025, last year, "
              "this year, the past 30 days, the past 90 days, the past 7 days, year to date, fiscal Q1 FY2026, March 2026, "
              "today, yesterday")
RULES = {
    "mysql": "MySQL 8: string date literals ('2026-07-01'), DATE_FORMAT, DATEDIFF, TIMESTAMPDIFF; booleans are tinyint 0/1.",
    "postgres": "PostgreSQL 16: DATE '2026-07-01' literals, DATE_TRUNC, EXTRACT, INTERVAL, FILTER (WHERE ...).",
    "redshift": "Amazon Redshift: join dim_date on date_key for calendar/fiscal parts, DATEADD, DATEDIFF(day, a, b), NVL; booleans are true/false. "
                "The warehouse holds data up to yesterday (2026-10-27).",
}
GEN_SYS = "You write realistic business questions and exact, read-only SQL answers for a text-to-SQL training set. Answer with JSON only."
VERIFY_SYS = "You write one exact, read-only SQL query per question. Answer with JSON only."


def _gen_prompt(engine: str, schema: str, defs: str, n: int) -> str:
    return f"""Company: EduTest sells online tests to schools, universities and employers. Today is 2026-10-28.
The fiscal year starts April 1 (FY2026 = 2026-04-01 to 2027-03-31, fiscal Q1 = April to June).
Engine and dialect: {engine}. {RULES[engine]}

Tables (only these exist):
{schema}

Governed metric definitions (use exactly when the question names the metric):
{defs or "(none for these tables)"}

Write {n} different questions a business user (operations, finance, customer success, content) would ask that these
tables answer, with one SQL query each. Rules:
- Mix difficulty: about 30% easy (one table, one filter), 40% medium (join, group by, date logic), 30% hard
  (multi-join, window function, CTE, or a metric above).
- Plain business words; never name tables or columns in the question.
- If a question has a time range, use one of these phrases: {TIME_WORDS}. Put the resolved literal dates in the SQL
  (never CURRENT_DATE or NOW()).
- Use only real values shown in [values: ...]. Never select email addresses.
- One SELECT (optional WITH). The result must not be empty on realistic data. Prefer aggregates; at most 50 rows.
Answer with a JSON array only: [{{"question": "...", "sql": "...", "interpretation": "one sentence: how the SQL reads the question", "difficulty": "easy|medium|hard"}}]"""


def _verify_prompt(engine: str, schema: str, defs: str, questions: list[str]) -> str:
    qs = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    return f"""Today is 2026-10-28. The fiscal year starts April 1 (FY2026 = 2026-04-01 to 2027-03-31).
Engine and dialect: {engine}. {RULES[engine]}
Time phrases: last quarter = 2026-07-01..2026-09-30, this quarter = 2026-10-01..2026-12-31, last month = 2026-09-01..2026-09-30,
this month = 2026-10-01..2026-10-31, the past N days = the N days ending today (inclusive), last year = 2025, this year = 2026.
Use literal dates, never CURRENT_DATE or NOW().

Tables (only these exist):
{schema}

Metric definitions:
{defs or "(none)"}

Write one SQL query for each question:
{qs}

Answer with a JSON array of {len(questions)} SQL strings, in order, only."""


def _json(text: str):
    m = re.search(r"\[.*\]", text, re.S)
    return json.loads(m.group(0)) if m else None


def teacher_generate(tables: list[str], n: int, cache_dir: Path, stats: dict | None = None) -> list[dict]:
    """n teacher pairs for one table group, kept only when an independent SQL gives the same result (or Opus picks one)."""
    from querypal.train.make_data import run_sql, same_rows

    stats = stats if stats is not None else {}
    add = lambda k, v=1: stats.__setitem__(k, stats.get(k, 0) + v)
    engine, schema, defs = _schema(tables)
    items = _json(call_claude(GEN_MODEL, GEN_SYS, _gen_prompt(engine, schema, defs, n), cache_dir, max_tokens=8000, temperature=1.0)) or []
    items = [i for i in items if isinstance(i, dict) and i.get("question") and i.get("sql")]
    add("generated", len(items))
    if not items:
        return []
    alt = _json(call_claude(GEN_MODEL, VERIFY_SYS, _verify_prompt(engine, schema, defs, [i["question"] for i in items]),
                            cache_dir, max_tokens=6000, temperature=0.0)) or []
    out = []
    for k, it in enumerate(items):
        a = run_sql(engine, it["sql"])
        if a.error or not a.rows:
            add("dropped_exec_or_empty")
            continue
        b = run_sql(engine, alt[k]) if k < len(alt) and isinstance(alt[k], str) else None
        rec = {"question": it["question"].strip(), "sql": it["sql"].strip(), "interpretation": it.get("interpretation", ""),
               "difficulty": it.get("difficulty") if it.get("difficulty") in ("easy", "medium", "hard") else "medium",
               "engine": engine, "template_family": family(tables), "reviewed_by": "agreement"}
        if b is not None and not b.error and same_rows(a.rows, b.rows):
            out.append(rec)
            continue
        add("disagree")
        if rec["difficulty"] == "hard" and b is not None and not b.error and b.rows and stats.get("opus_calls", 0) < OPUS_MAX_CALLS:
            add("opus_calls")
            verdict = call_claude(REVIEW_MODEL, VERIFY_SYS, (
                f"Engine {engine}. Today 2026-10-28, fiscal year starts April 1.\nTables:\n{schema}\n\nQuestion: {rec['question']}\n\n"
                f"A: {rec['sql']}\nA first rows: {a.rows[:5]}\n\nB: {alt[k]}\nB first rows: {b.rows[:5]}\n\n"
                'Which SQL answers the question correctly? Answer JSON only: {"pick": "A"|"B"|"neither"}'),
                cache_dir, max_tokens=200, temperature=0.0)
            pick = (re.search(r'"pick"\s*:\s*"(A|B|neither)"', verdict) or [None, "neither"])[1]
            if pick in ("A", "B"):
                add("opus_accepted")
                out.append({**rec, "sql": rec["sql"] if pick == "A" else alt[k].strip(), "reviewed_by": "opus"})
    add("accepted", len(out))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=150, help="pairs to generate (not accepted) before stopping")
    ap.add_argument("--per-call", type=int, default=10)
    ap.add_argument("--out", default="data/teacher_pairs.jsonl")
    ap.add_argument("--cache", default="teacher_cache")
    a = ap.parse_args(argv)
    os.environ.setdefault("QUERYPAL_AUDIT_PATH", str(Path(a.out).parent / "audit.db"))
    stats, pairs = {}, []
    for g in GROUPS:
        if stats.get("generated", 0) >= a.pilot:
            break
        try:
            pairs += teacher_generate(g, a.per_call, Path(a.cache), stats)
        except BudgetExceeded as e:
            print(f"STOP budget guard: {e}", file=sys.stderr)
            break
        print(f"{family(g)}: total accepted {len(pairs)}, spent {spent(Path(a.cache)):.4f} USD", file=sys.stderr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(p) + "\n" for p in pairs))
    led = _ledger(Path(a.cache))
    acc = max(1, stats.get("accepted", 0))
    report = {**stats, "spent_usd": round(led["usd"], 4), "ledger": led, "usd_per_accepted_pair": round(led["usd"] / acc, 5),
              "acceptance_rate": round(stats.get("accepted", 0) / max(1, stats.get("generated", 0)), 3),
              "estimate_full_6750_pairs_usd": round(6750 * led["usd"] / acc, 2), "price_assumption": PRICES}
    (Path(a.out).parent / "teacher_pilot_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
