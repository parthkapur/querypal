"""QLoRA SFT (spec 7.3). `render` is the ONE place that turns messages (+ completion) into token ids.
Training and serving both call it, so the prompt tokens cannot drift apart.

Known trap: the Llama-3.x chat template writes today's date into the system header
(`strftime_now`). Training on one day and serving on another would shift every prompt. `render`
pins the date. `fix_template` pins the same date inside the tokenizer that is shipped with the
merged model, so vLLM / llama.cpp (which call the template themselves) render the same text.

Heavy imports (torch, peft, trl) are lazy: importing this module and `render` needs only a tokenizer.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

DATA = Path(os.environ.get("QUERYPAL_DATA", Path(__file__).resolve().parents[2] / "data"))
EOT = "<|eot_id|>"
DATE = "26 Jul 2024"  # the template's own fallback date; any fixed string works
BASE = "meta-llama/Llama-3.2-3B-Instruct"  # one switch: "meta-llama/Llama-3.1-8B-Instruct" (needs the 3.1 license)

DEFAULTS = dict(
    base=BASE, tokenizer=None, data=str(DATA / "train.jsonl"), val=str(DATA / "val.jsonl"), out="out/sft",
    r=32, alpha=64, dropout=0.05, lr=2e-4, epochs=2, max_len=4096,
    batch=4, grad_accum=4, warmup=0.03, quant=True, max_steps=-1, n_train=None, n_eval=100, save_steps=None, seed=7,
)


def _ids(x):
    return x["input_ids"] if hasattr(x, "keys") else x  # transformers 5 returns a BatchEncoding


def render(tokenizer, messages: list[dict], completion: str | None = None) -> tuple[list[int], list[int]]:
    """(input_ids, labels). Labels are -100 on the prompt. completion=None renders the serving prompt."""
    prompt = _ids(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, date_string=DATE))
    if completion is None:
        return list(prompt), [-100] * len(prompt)
    comp = tokenizer(completion + EOT, add_special_tokens=False)["input_ids"]  # EOT is in the loss: the model learns to stop
    return list(prompt) + comp, [-100] * len(prompt) + comp


def fix_template(tokenizer):
    """Pin the date in the chat template so serving engines match `render`. Idempotent."""
    tokenizer.chat_template = tokenizer.chat_template.replace('strftime_now("%d %b %Y")', f'"{DATE}"')
    return tokenizer


def load_tokenizer(name: str, token: str | None = None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, token=token)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token
    return fix_template(tok)


def estimate_cost(n_examples: int, avg_tokens: int, epochs: int, tok_per_s: float, usd_per_hr: float) -> float:
    """USD for the training tokens only. tok_per_s is an assumption until the dry run measures it."""
    return n_examples * avg_tokens * epochs / tok_per_s / 3600 * usd_per_hr


def lora_config(cfg: dict):
    from peft import LoraConfig

    return LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"], target_modules="all-linear",
                      task_type="CAUSAL_LM")


def bnb_config():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16)


def read_jsonl(path, n=None) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if n and len(out) >= n:
                    break
    return out


def encode(tok, rec: dict) -> tuple[list[int], list[int]]:
    from querypal.contracts import SchemaSlice
    from querypal.prompt import build_messages
    from querypal.train.readiness import completion

    return render(tok, build_messages(SchemaSlice(**rec["slice"]), rec["question"]), completion(rec))


def dataset(tok, path, n, max_len):
    from datasets import Dataset

    rows, dropped = [], 0
    for rec in read_jsonl(path, n):
        ids, labels = encode(tok, rec)
        if len(ids) > max_len:  # drop, never truncate: a cut completion teaches broken SQL
            dropped += 1
            continue
        rows.append({"input_ids": ids, "labels": labels})
    print(f"dataset {path}: {len(rows)} kept, {dropped} over {max_len} tokens dropped", flush=True)
    return Dataset.from_list(rows)


def train(cfg: dict, on_save=None) -> Path:
    """QLoRA SFT. Returns the adapter dir. Resumes from the last checkpoint in cfg['out'] if there is one.
    Checkpoints (and eval loss) every half epoch. on_save() runs after each checkpoint (Modal: volume commit)."""
    cfg = {**DEFAULTS, **cfg}
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    from querypal.train.teacher import secret

    out = Path(cfg["out"])
    hf = secret("HF_TOKEN")
    tok = load_tokenizer(cfg["tokenizer"] or cfg["base"], hf)
    ds = dataset(tok, cfg["data"], cfg["n_train"], cfg["max_len"])
    ev = dataset(tok, cfg["val"], cfg["n_eval"], cfg["max_len"]) if cfg["n_eval"] and Path(cfg["val"]).exists() else None

    kw = dict(token=hf, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    if cfg["quant"]:
        kw |= dict(quantization_config=bnb_config(), device_map={"": 0})
    model = AutoModelForCausalLM.from_pretrained(cfg["base"], **kw)
    if cfg["quant"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    steps_per_epoch = math.ceil(len(ds) / (cfg["batch"] * cfg["grad_accum"]))
    save = cfg["save_steps"] or max(1, steps_per_epoch // 2)  # half epoch
    args = SFTConfig(
        output_dir=str(out), per_device_train_batch_size=cfg["batch"], per_device_eval_batch_size=cfg["batch"],
        gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["lr"], num_train_epochs=cfg["epochs"],
        max_steps=cfg["max_steps"], lr_scheduler_type="cosine", warmup_steps=cfg["warmup"], max_length=cfg["max_len"],
        packing=False, bf16=torch.cuda.is_available(), gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if cfg["quant"] else "adamw_torch", logging_steps=10,
        save_strategy="steps", save_steps=save, save_total_limit=3,
        eval_strategy="steps" if ev is not None else "no", eval_steps=save, report_to="none", seed=cfg["seed"],
    )

    class Hook(TrainerCallback):
        def on_save(self, *a, **k):
            if on_save:
                on_save()

    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, eval_dataset=ev, processing_class=tok,
                         peft_config=lora_config(cfg), callbacks=[Hook()])
    res = trainer.train(resume_from_checkpoint=get_last_checkpoint(str(out)) if out.exists() else None)
    adapter = out / "adapter"
    trainer.save_model(str(adapter))
    tok.save_pretrained(str(adapter))
    (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    avg = sum(len(x) for x in ds["input_ids"]) / len(ds)
    steps = args.max_steps if args.max_steps > 0 else trainer.state.global_step
    # ponytail: tokens seen = steps x batch x avg length (padding and a resumed run make it approximate); the dry run uses it to measure tok/s
    secs = res.metrics["train_runtime"]
    (out / "stats.json").write_text(json.dumps(dict(n=len(ds), avg_tokens=avg, steps=steps, train_runtime=secs,
                                                    tok_per_s=avg * cfg["batch"] * cfg["grad_accum"] * steps / secs)))
    if on_save:
        on_save()
    return adapter


def smoke_generate(cfg: dict, adapter: Path, n: int = 1) -> list[str]:
    """Reload base + adapter and answer n val questions. Proves checkpoint save/reload and serving-prompt render."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from querypal.contracts import SchemaSlice
    from querypal.prompt import build_messages
    from querypal.train.teacher import secret

    cfg = {**DEFAULTS, **cfg}
    tok = load_tokenizer(str(adapter))
    kw = dict(token=secret("HF_TOKEN"), dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    if cfg["quant"]:
        kw |= dict(quantization_config=bnb_config(), device_map={"": 0})
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(cfg["base"], **kw), str(adapter)).eval()
    outs = []
    for rec in read_jsonl(cfg["val"], n):
        ids, _ = render(tok, build_messages(SchemaSlice(**rec["slice"]), rec["question"]))
        x = torch.tensor([ids]).to(model.device)
        with torch.no_grad():
            y = model.generate(x, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
        outs.append(tok.decode(y[0, len(ids):], skip_special_tokens=True))
    return outs


if __name__ == "__main__":
    # python -m querypal.train.sft [key=value ...]   (CUDA machine only)
    import ast
    import sys

    c = {k: ast.literal_eval(v) if v[:1] in "0123456789-[{TFN" else v for k, v in (a.split("=", 1) for a in sys.argv[1:])}
    print(train(c))
