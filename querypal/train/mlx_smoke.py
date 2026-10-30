"""Free local smoke run of the SFT pipeline on the Mac (readiness check 6, spec 7.3).

    python -m querypal.train.mlx_smoke

MLX-LM LoRA on 4-bit Llama-3.2-3B, 300 train examples, 100 steps. The token ids come from
`sft.render`, the same function the Modal run and the server use, so this also checks the prompt format.
Prints: val loss before/after, train loss, `valid N/20` (generated SQL parses with sqlglot), adapter reload.
Measured on the 16 GB M2 Pro (about 25 min): val loss 1.554 -> 0.521, valid 17/20 after (needs 18). Batch 4 died
(out of memory, no traceback); a constant lr 2e-4 gave valid 5/20, hence the warmup + cosine schedule below.
MLX quantises the base itself (not NF4) and uses `scale` where PEFT uses alpha: scale = alpha / r = 2.
"""
import argparse
import json
import random
from pathlib import Path

import sqlglot

from querypal.contracts import SchemaSlice
from querypal.prompt import build_messages, parse_completion
from querypal.train import sft

MLX_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
DIALECT = {"mysql": "mysql", "postgres": "postgres", "redshift": "redshift"}


class Rows:
    """mlx-lm dataset of (token ids, prompt length). Loss is on tokens at index >= prompt length."""

    def __init__(self, tok, recs):
        self.items = []
        for r in recs:
            ids, labels = sft.encode(tok, r)
            if len(ids) <= 2048:
                self.items.append((ids, sum(x == -100 for x in labels)))

    def __getitem__(self, i):
        return self.items[i]

    def __len__(self):
        return len(self.items)


def valid_sql(model, mtok, tok, recs) -> int:
    from mlx_lm import generate

    ok = 0
    for r in recs:
        ids, _ = sft.render(tok, build_messages(SchemaSlice(**r["slice"]), r["question"]))
        out = generate(model, mtok, prompt=ids, max_tokens=400).split(sft.EOT)[0]
        c = parse_completion(out)
        try:
            ok += bool(c.sql) and c.engine in DIALECT and sqlglot.parse_one(c.sql, dialect=DIALECT[c.engine]) is not None
        except sqlglot.errors.SqlglotError:
            pass
    return ok


def main(n_train=300, iters=100, n_check=20, out="out/mlx_adapter", model_name=MLX_MODEL, seed=7, skip_before=False):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx_lm import load
    from mlx_lm.tuner.trainer import TrainingArgs, TrainingCallback, evaluate, train
    from mlx_lm.tuner.utils import linear_to_lora_layers

    rng = random.Random(seed)
    tok = sft.load_tokenizer(sft.BASE)
    train_recs = rng.sample(sft.read_jsonl(sft.DATA / "train.jsonl"), n_train)
    val = sft.read_jsonl(sft.DATA / "val.jsonl")
    check = rng.sample([r for r in val if not r["should_abstain"] and r["engine"] in DIALECT], n_check)
    loss_recs = rng.sample(val, 40)
    train_set, loss_set = Rows(tok, train_recs), Rows(tok, loss_recs)

    mx.random.seed(seed)
    model, mtok = load(model_name)
    val_loss = lambda: evaluate(model, loss_set, batch_size=2, num_batches=-1, max_seq_length=2048)
    before = float(val_loss())
    v0 = None if skip_before else valid_sql(model, mtok, tok, check)
    print(f"BEFORE: val loss {before:.3f}  valid {v0}/{n_check}", flush=True)

    r, alpha = sft.DEFAULTS["r"], sft.DEFAULTS["alpha"]
    lora = {"rank": r, "scale": alpha / r, "dropout": sft.DEFAULTS["dropout"]}  # keys=None: every linear layer
    model.freeze()
    linear_to_lora_layers(model, len(model.layers), lora)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora", "num_layers": len(model.layers), "lora_parameters": lora}))

    losses = []

    class CB(TrainingCallback):
        def on_train_loss_report(self, info):
            losses.append(info["train_loss"])
            print(f"  step {info['iteration']}: train loss {info['train_loss']:.3f}", flush=True)

    args = TrainingArgs(batch_size=2, iters=iters, val_batches=-1, steps_per_report=10, steps_per_eval=10**6,
                        steps_per_save=iters, adapter_file=out / "adapters.safetensors", max_seq_length=2048, grad_checkpoint=True)
    # same shape as the Modal recipe: short linear warmup, cosine decay to 0 (a constant 2e-4 with batch 2 left noisy weights; run 1)
    lr = optim.join_schedules([optim.linear_schedule(0, sft.DEFAULTS["lr"], 10), optim.cosine_decay(sft.DEFAULTS["lr"], iters - 10)], [10])
    train(model, optim.AdamW(learning_rate=lr), train_set, None, args, training_callback=CB())
    after = float(val_loss())

    model, mtok = load(model_name, adapter_path=str(out))  # fresh model + adapter: proves the saved adapter loads
    reload_loss = float(evaluate(model, loss_set, batch_size=2, num_batches=-1, max_seq_length=2048))
    v1 = valid_sql(model, mtok, tok, check)
    print(f"AFTER: val loss {after:.3f} (reloaded adapter {reload_loss:.3f})  train loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    print(f"valid {v1}/{n_check}")
    return dict(before=before, after=after, reload=reload_loss, valid_before=v0, valid_after=v1, train_losses=losses)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--n-check", type=int, default=20)
    ap.add_argument("--out", default="out/mlx_adapter")
    ap.add_argument("--skip-before", action="store_true", help="skip the slow pre-training generation check")
    a = ap.parse_args()
    print(json.dumps(main(a.n_train, a.iters, a.n_check, a.out, skip_before=a.skip_before)))
