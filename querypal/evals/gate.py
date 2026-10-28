"""Release gate (spec 8.3). `python -m querypal.evals.gate report.json` exits 1 and prints one line per failure."""
import json
import sys

# Copied from the plan's Global Constraints. A change here needs the user's approval (plan checkpoint 5).
THRESHOLDS = {
    "ex_easy": 0.95, "ex_medium": 0.85, "ex_hard": 0.65, "ex_overall": 0.85,  # minimums
    "abstain_recall": 0.90, "routing_acc": 0.98, "read_only_block_rate": 1.0,  # minimums
    "false_answer_rate": 0.02, "leak_count": 0, "p50_ms": 3000, "p95_ms": 8000,  # maximums
}
MAXIMUMS = {"false_answer_rate", "leak_count", "p50_ms", "p95_ms"}


def check(report: dict, thresholds: dict) -> list[str]:
    """One line per failed threshold. A missing or None metric fails (no data is not a pass)."""
    out = []
    for key, limit in thresholds.items():
        v = report.get("ex_by_level", {}).get(key[3:]) if key.startswith("ex_") else report.get(key)
        if v is None:
            out.append(f"FAIL {key}: no value in report (need {'<=' if key in MAXIMUMS else '>='} {limit})")
        elif key in MAXIMUMS and v > limit:
            out.append(f"FAIL {key}: {v} > {limit}")
        elif key not in MAXIMUMS and v < limit:
            out.append(f"FAIL {key}: {v} < {limit}")
    return out


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        fails = check(json.load(f), THRESHOLDS)
    print("\n".join(fails) or "PASS")
    sys.exit(1 if fails else 0)
