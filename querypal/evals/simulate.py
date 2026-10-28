"""Traffic simulator and flywheel selector for the monitoring loop (spec 9)."""
import json
import random
import time
from pathlib import Path
from typing import Callable

from querypal.contracts import AskResult, User

SIM_USER = User(id="sim", role="finance")


def simulate(ask_fn: Callable[[str, User], AskResult], questions: list[str], n: int = 500, seed: int = 7,
             out: str | Path = "data/traces.jsonl",
             corrected_fn: Callable[[AskResult], bool] = lambda r: False) -> Path:
    """Send n questions (drawn with replacement, seeded) and write one JSON trace per line.

    The thumb is simulated with seeded noise: an answer gets thumbs-up 85% of the time and thumbs-down
    otherwise; an abstain or clarify gets thumbs-down 30% of the time and no thumb otherwise.
    `corrected_fn(result)` says whether the answer needed self-correction. AskResult carries no such
    field, so the lead wires it to the graph's guardrail events; the default is False.
    """
    rng = random.Random(seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for i in range(n):
            q = rng.choice(questions)
            t0 = time.perf_counter()
            r = ask_fn(q, SIM_USER)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            if r.status == "answer":
                thumb = "up" if rng.random() < 0.85 else "down"
            else:
                thumb = "down" if rng.random() < 0.3 else None
            f.write(json.dumps({"id": i, "trace_id": r.trace_id, "question": q, "status": r.status, "sql": r.sql,
                                "engine": r.engine, "reason": r.reason, "latency_ms": ms, "thumb": thumb,
                                "self_corrected": corrected_fn(r)}) + "\n")
    return out


def flywheel(trace_path: str | Path) -> list[dict]:
    """Traces for human review: thumbs-down, abstentions and clarifications, self-corrected answers.
    Each returned trace has a `why` list naming the reasons."""
    picked = []
    for line in Path(trace_path).read_text().splitlines():
        t = json.loads(line)
        why = [w for w, hit in (("thumbs_down", t["thumb"] == "down"),
                                ("abstain", t["status"] in ("abstain", "clarify")),
                                ("self_corrected", t.get("self_corrected"))) if hit]
        if why:
            picked.append({**t, "why": why})
    return picked
