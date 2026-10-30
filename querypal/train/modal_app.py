"""Modal QLoRA run (spec 7.3). PAID. Run only after the lead's readiness gate and the user's go.

  modal secret create huggingface HF_TOKEN=...            # once, by the lead
  SPENT_USD=<dashboard spend> modal run querypal/train/modal_app.py::dry_run     # 3 steps, ~0.5 USD
  SPENT_USD=<dashboard spend> modal run querypal/train/modal_app.py::main --epochs 2

Budget guard: SPENT_USD (what the Modal dashboard shows) must be set and below HARD_STOP_USD, else the job
does not start. It runs on your machine before any container starts, and again inside the container.
Every function has a timeout, so one job costs at most timeout x GPU price. No endpoint stays on.
A rerun of `main` resumes from the last checkpoint in the volume (delete /ckpt/main to start fresh).
"""

import json
import os
from pathlib import Path

import modal

HARD_STOP_USD = 24.0
GPU = os.environ.get("QUERYPAL_GPU", "L40S")  # A100-40GB / A10 also fit a 3B QLoRA
# USD per GPU-hour, https://modal.com/pricing read 2026-10-29 (per-second price x 3600)
PRICE_USD_HR = {"L40S": 1.9512, "A100-40GB": 2.0988, "A10": 1.1016, "L4": 0.7992}
TIMEOUT_DRY, TIMEOUT_MAIN = 20 * 60, 5 * 3600  # worst case on L40S: 0.33 h and 5 h x 1.95 = 9.8 USD
PIPS = [  # same versions the CPU tests ran against
    "torch==2.15.0", "transformers==5.21.0", "peft==0.21.2", "trl==1.17.0", "datasets==5.1.0", "accelerate==1.15.0",
    "bitsandbytes==0.50.2", "pydantic==2.14.1", "sqlglot==30.25.0", "pyyaml==6.0.3",
]
HERE = Path(__file__).resolve()
DATA = Path(os.environ.get("QUERYPAL_DATA", HERE.parents[2] / "data"))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*PIPS)
    .env({"PYTHONPATH": "/root", "HF_HOME": "/ckpt/hf", "QUERYPAL_DATA": "/data"})
    .add_local_dir(HERE.parents[1], "/root/querypal", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(DATA / "train.jsonl", "/data/train.jsonl")
    .add_local_file(DATA / "val.jsonl", "/data/val.jsonl")
)
app = modal.App("querypal-train")
vol = modal.Volume.from_name("querypal-ckpt", create_if_missing=True)
common = dict(image=image, gpu=GPU, volumes={"/ckpt": vol}, secrets=[modal.Secret.from_name("huggingface")])


class BudgetExceeded(RuntimeError):
    pass


def check_budget(spent=None) -> float:
    """Fail closed: a missing, bad or negative SPENT_USD refuses too. Returns the spend when allowed."""
    raw = os.environ.get("SPENT_USD") if spent is None else spent
    try:
        s = float(raw)
    except (TypeError, ValueError):
        raise BudgetExceeded(f"SPENT_USD must be set to the dashboard spend in USD (got {raw!r})") from None
    if not 0 <= s < HARD_STOP_USD:  # also catches nan
        raise BudgetExceeded(f"spent {s} USD; hard stop is {HARD_STOP_USD}. No new paid job.")
    return s


def projections(stats: dict) -> list[dict]:
    """Main-run cost from the MEASURED tok/s, for 2 and 3 epochs on the full train set."""
    from querypal.train.sft import estimate_cost

    return [{"epochs": e, "usd": round(estimate_cost(12308, round(stats["avg_tokens"]), e, stats["tok_per_s"], PRICE_USD_HR[GPU]), 2)}
            for e in (2, 3)]


@app.function(timeout=TIMEOUT_DRY, **common)
def dry_run_remote(spent: float) -> dict:
    import shutil

    from querypal.contracts import SchemaSlice
    from querypal.prompt import build_messages
    from querypal.train import sft

    check_budget(spent)
    out = Path("/ckpt/dry")
    shutil.rmtree(out, ignore_errors=True)
    cfg = dict(out=str(out), n_train=200, n_eval=20, max_steps=3, save_steps=3, epochs=1)
    adapter = sft.train(cfg, on_save=vol.commit)
    stats = json.loads((out / "stats.json").read_text())
    assert any(p.name == "checkpoint-3" for p in out.iterdir()), "no checkpoint-3 saved"
    # serving prompt check: the tokenizer saved with the adapter, called the way vLLM calls it, equals render()
    tok = sft.load_tokenizer(str(adapter))
    rec = sft.read_jsonl(sft.DATA / "val.jsonl", 1)[0]
    msgs = build_messages(SchemaSlice(**rec["slice"]), rec["question"])
    served = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    assert list(served["input_ids"] if hasattr(served, "keys") else served) == sft.render(tok, msgs)[0], "template mismatch"
    gen = sft.smoke_generate(cfg, adapter, 1)  # reload base + adapter
    vol.commit()
    return {"stats": stats, "projection_usd": projections(stats), "reload_sample": gen[0][:300], "template_match": True}


@app.function(timeout=TIMEOUT_MAIN, **common)
def main_remote(spent: float, epochs: int, base: str) -> dict:
    from querypal.train import sft

    check_budget(spent)
    adapter = sft.train(dict(out="/ckpt/main", epochs=epochs, base=base), on_save=vol.commit)
    vol.commit()
    return {"adapter": str(adapter), "stats": json.loads((adapter.parent / "stats.json").read_text())}


@app.local_entrypoint()
def dry_run():
    r = dry_run_remote.remote(check_budget())
    print(json.dumps(r, indent=1))


@app.local_entrypoint()
def main(epochs: int = 2, base: str = "meta-llama/Llama-3.2-3B-Instruct"):
    r = main_remote.remote(check_budget(), epochs, base)
    print(json.dumps(r, indent=1))
    print("get the adapter: modal volume get querypal-ckpt main/adapter ./adapter")
