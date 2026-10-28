"""Ablation table (spec 8.4). The lead supplies configs; this module wires no model.

A config is {"name": str, "make_ask": callable returning ask_fn(question, user) -> AskResult,
optional "kwargs": dict passed to make_ask, optional "reference": True for the frontier line}.
Expected steps: 1 base zero-shot, 2 + linking, 3 + semantic layer and few-shot, 4 + QLoRA,
5 + self-correction, 6 + self-consistency and abstention, 8 frontier (reference).
"""
from querypal.evals.run import run_gold

COLS = [("EX easy", lambda r: r["ex_by_level"].get("easy")), ("EX medium", lambda r: r["ex_by_level"].get("medium")),
        ("EX hard", lambda r: r["ex_by_level"].get("hard")), ("EX overall", lambda r: r["ex_by_level"].get("overall")),
        ("pass^k", lambda r: r["pass_k"]), ("False-answer", lambda r: r["false_answer_rate"]),
        ("Abstain recall", lambda r: r["abstain_recall"]), ("Routing", lambda r: r["routing_acc"]),
        ("p50 ms", lambda r: r["p50_ms"])]


def _fmt(name, v) -> str:
    return "n/a" if v is None else f"{v:.0f}" if name.endswith("ms") else f"{v:.1%}"


def run_ablation(configs: list[dict], gold_path: str, k: int = 3, execute_fn=None) -> str:
    rows, ref = [], []
    for cfg in configs:
        report = run_gold(cfg["make_ask"](**cfg.get("kwargs", {})), gold_path, k=k, execute_fn=execute_fn)
        line = "| " + " | ".join([cfg["name"]] + [_fmt(n, f(report)) for n, f in COLS]) + " |"
        (ref if cfg.get("reference") else rows).append(line)
    head = ["| Step | " + " | ".join(n for n, _ in COLS) + " |", "|" + "---|" * (len(COLS) + 1)]
    return "\n".join(head + rows + ref)  # the frontier reference line goes last, same columns
