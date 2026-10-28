"""System 1 decision model (spec 6.8): one forward pass, four calibrated probability heads.

Model: base LLM (default Llama-3.2-1B-Instruct) + LoRA adapter (QLoRA when CUDA exists) + four
linear heads on the hidden state of the LAST prompt token. The prompt is `build_messages(slice,
question)` from querypal.prompt, the same render the SQL model sees.

Training-record labels (record schema from plan Task 5):
  engine     = record["engine"] if it is mysql/postgres/redshift/cross_engine; otherwise (for example
               "none") the engines of the slice tables: one engine -> it, several -> cross_engine,
               zero -> unlabeled (ignored in loss and metrics).
  action     = "abstain" if record["should_abstain"], else "clarify" if record.get("clarify"),
               else "answer".
  difficulty = record["difficulty"] (easy|medium|hard).
  ambiguity  = "ambiguous" if record.get("ambiguous") else "clear".

Held-out data is split by template_family: 15% test, 15% calibration (temperature scaling per
head), the rest train. Real training was never run in CI; tests use a tiny random Llama.
"""
from __future__ import annotations

import json
import math
import random
import re
import zlib
from pathlib import Path

import numpy as np

from querypal.contracts import Decisions, SchemaSlice
from querypal.prompt import build_messages

LABELS = {
    "engine": ["mysql", "postgres", "redshift", "cross_engine"],
    "action": ["answer", "clarify", "abstain"],
    "difficulty": ["easy", "medium", "hard"],
    "ambiguity": ["clear", "ambiguous"],
}
HEADS = list(LABELS)
DEFAULT_BASE = "meta-llama/Llama-3.2-1B-Instruct"


# ---------- heuristic stand-in (also the fallback when no adapter exists) ----------


def _dist(labels: list[str], top: str, p: float) -> dict[str, float]:
    rest = (1 - p) / (len(labels) - 1)
    return {k: (p if k == top else rest) for k in labels}


_JOIN_WORDS = ("join", "per ", "each", "across", "compare", "together", "along with", "and their", "with their")
_VAGUE = {"top", "best", "worst", "active", "popular", "biggest"}


class HeuristicDecider:
    def decide(self, question: str, slice: SchemaSlice) -> Decisions:
        engines = {t.engine for t in slice.tables}
        n = len(slice.tables)
        q = question.lower()
        if not engines:
            engine = {k: 1 / 4 for k in LABELS["engine"]}
        else:
            engine = _dist(LABELS["engine"], next(iter(engines)) if len(engines) == 1 else "cross_engine", 0.9)
        action = _dist(LABELS["action"], "abstain", 0.9) if n == 0 else _dist(LABELS["action"], "answer", 0.8)
        if n > 3:
            diff = "hard"
        elif n == 1 and not any(w in q for w in _JOIN_WORDS):
            diff = "easy"
        else:
            diff = "medium"
        defined = " ".join(slice.definitions).lower()
        vague = any(w in _VAGUE and w not in defined for w in re.findall(r"[a-z]+", q))
        return Decisions(
            engine=engine,
            action=action,
            difficulty=_dist(LABELS["difficulty"], diff, 0.8),
            ambiguity=_dist(LABELS["ambiguity"], "ambiguous" if vague else "clear", 0.6 if vague else 0.9),
        )


# ---------- calibration ----------


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def calibrate(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature T > 0 minimizing NLL of softmax(logits / T). Golden-section on log T."""
    logits, labels = np.asarray(logits, float), np.asarray(labels, int)

    def nll(log_t: float) -> float:
        z = logits / math.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float(np.mean(lse - z[np.arange(len(labels)), labels]))

    lo, hi, g = -4.0, 4.0, (math.sqrt(5) - 1) / 2
    for _ in range(60):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if nll(a) < nll(b):
            hi = b
        else:
            lo = a
    return math.exp((lo + hi) / 2)


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error on the top-label confidence."""
    probs, labels = np.asarray(probs, float), np.asarray(labels, int)
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == labels[m]).mean() - conf[m].mean())
    return float(total)


# ---------- data ----------


def split_by_family(records: list[dict], frac: float = 0.15, seed: int = 7) -> tuple[list[dict], list[dict]]:
    """(rest, held). Whole template families go to one side, so no family appears in both."""
    fams = sorted({r["template_family"] for r in records})
    random.Random(seed).shuffle(fams)
    held_f = set(fams[: max(1, round(frac * len(fams)))]) if len(fams) > 1 else set()
    return ([r for r in records if r["template_family"] not in held_f], [r for r in records if r["template_family"] in held_f])


def labels_of(rec: dict) -> dict[str, int]:
    """Label index per head; -1 means unlabeled."""
    eng = rec.get("engine")
    if eng not in LABELS["engine"]:
        es = {t["engine"] for t in rec["slice"]["tables"]}
        eng = "cross_engine" if len(es) > 1 else (next(iter(es)) if es else None)
    action = "abstain" if rec.get("should_abstain") else "clarify" if rec.get("clarify") else "answer"
    names = {
        "engine": eng,
        "action": action,
        "difficulty": rec["difficulty"],
        "ambiguity": "ambiguous" if rec.get("ambiguous") else "clear",
    }
    return {h: (LABELS[h].index(v) if v in LABELS[h] else -1) for h, v in names.items()}


# ---------- model plumbing ----------


class _ToyTokenizer:
    """Hash word-level tokenizer, CPU tests only (no downloads). id 0 is padding."""

    vocab = 512
    truncation_side = "left"

    def __call__(self, texts, max_length=512):
        import torch

        ids = [[2 + zlib.crc32(w.encode()) % (self.vocab - 2) for w in t.split()][-max_length:] or [1] for t in texts]
        n = max(map(len, ids))
        x = torch.tensor([i + [0] * (n - len(i)) for i in ids])
        return {"input_ids": x, "attention_mask": (x != 0).long()}


def _load_tokenizer(base: str, tiny: bool):
    if tiny:
        return _ToyTokenizer()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base, truncation_side="left")  # question sits at the end; keep it
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def _render(tok, slice: SchemaSlice, question: str) -> str:
    msgs = build_messages(slice, question)
    if hasattr(tok, "apply_chat_template"):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return "\n".join(m["content"] for m in msgs)


def _encode(tok, texts: list[str], max_length: int):
    if isinstance(tok, _ToyTokenizer):
        return tok(texts, max_length=max_length)
    # chat template already has special tokens, so do not add again
    return tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length, add_special_tokens=False)


def _make_heads(hidden: int):
    import torch

    return torch.nn.ModuleDict({h: torch.nn.Linear(hidden, len(LABELS[h])) for h in HEADS})


def _last_hidden(model, enc, device):
    import torch

    enc = {k: v.to(device) for k, v in enc.items()}
    h = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
    idx = enc["attention_mask"].sum(1) - 1  # right padding: last real token
    return h[torch.arange(h.shape[0]), idx].float()


def _logits(model, heads, tok, texts, max_length, device, bs=8) -> dict[str, np.ndarray]:
    import torch

    out = {h: [] for h in HEADS}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            last = _last_hidden(model, _encode(tok, texts[i : i + bs], max_length), device)
            for h in HEADS:
                out[h].append(heads[h](last).cpu().numpy())
    return {h: np.concatenate(v) for h, v in out.items()}


def _tiny_base(path: Path):
    import torch
    from transformers import LlamaConfig, LlamaModel

    torch.manual_seed(0)
    m = LlamaModel(
        LlamaConfig(
            vocab_size=_ToyTokenizer.vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=1024,
        )
    )
    m.save_pretrained(path)  # the adapter is useless without these exact random weights
    return m


def _load_base(base: str):
    import torch
    from transformers import AutoModel

    if torch.cuda.is_available():
        return AutoModel.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="auto")
    return AutoModel.from_pretrained(base, torch_dtype=torch.float32)


def train_system1(data_path: str, out_dir: str, base_model: str = DEFAULT_BASE, **kw) -> dict:
    """Train adapter + 4 heads, calibrate per-head temperature, save artifacts, return metrics.

    kw: tiny (CPU test with random 2-layer model), max_steps, epochs=2, lr=2e-4, batch_size=8,
    max_length=2048, r=32, alpha=64, dropout=0.05, seed=7.
    """
    import torch
    from peft import LoraConfig, get_peft_model

    tiny, max_steps = kw.get("tiny", False), kw.get("max_steps")
    epochs, lr, bs = kw.get("epochs", 2), kw.get("lr", 2e-4), kw.get("batch_size", 8)
    max_length, seed = kw.get("max_length", 2048), kw.get("seed", 7)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    records = [json.loads(line) for line in Path(data_path).read_text().splitlines() if line.strip()]
    rest, test = split_by_family(records, 0.15, seed)
    train, calib = split_by_family(rest, 0.15 / 0.85, seed + 1)
    if not (train and calib and test):
        raise ValueError("need at least 3 template families for train/calibration/test splits")

    tok = _load_tokenizer(base_model, tiny)
    if tiny:
        base, base_model = _tiny_base(out / "base"), str(out / "base")
    elif torch.cuda.is_available():  # QLoRA: NF4, double quant, bf16 compute
        from peft import prepare_model_for_kbit_training
        from transformers import AutoModel, BitsAndBytesConfig

        base = prepare_model_for_kbit_training(
            AutoModel.from_pretrained(
                base_model,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                ),
                device_map="auto",
            )
        )
    else:  # ponytail: CPU fallback is plain LoRA in fp32; bf16 on CPU is slow and only a dev convenience
        base = _load_base(base_model)
    model = get_peft_model(
        base,
        LoraConfig(r=kw.get("r", 32), lora_alpha=kw.get("alpha", 64), lora_dropout=kw.get("dropout", 0.05),
                   target_modules="all-linear"),
    )
    device = next(model.parameters()).device
    heads = _make_heads(base.config.hidden_size).to(device)

    texts = lambda rs: [_render(tok, SchemaSlice.model_validate(r["slice"]), r["question"]) for r in rs]
    lab = lambda rs: {h: np.array([labels_of(r)[h] for r in rs]) for h in HEADS}
    x_tr, y_tr = texts(train), lab(train)
    params = [p for p in model.parameters() if p.requires_grad] + list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=lr)

    steps, rng = 0, random.Random(seed)
    order = list(range(len(train)))
    model.train()
    done = False
    for _ in range(epochs):
        rng.shuffle(order)
        for i in range(0, len(order), bs):
            idx = order[i : i + bs]
            last = _last_hidden(model, _encode(tok, [x_tr[j] for j in idx], max_length), device)
            loss = sum(
                torch.nn.functional.cross_entropy(
                    heads[h](last), torch.tensor(y_tr[h][idx], device=device), ignore_index=-1
                ).nan_to_num()  # a batch with no labels for a head gives nan
                for h in HEADS
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
            if max_steps is not None and steps >= max_steps:
                done = True
                break
        if done:
            break

    lc = _logits(model, heads, tok, texts(calib), max_length, device)
    lt = _logits(model, heads, tok, texts(test), max_length, device)
    yc, yt = lab(calib), lab(test)
    temps, result = {}, {"steps": steps, "n_train": len(train), "n_calib": len(calib), "n_test": len(test)}
    for h in HEADS:
        mc, mt = yc[h] >= 0, yt[h] >= 0
        temps[h] = calibrate(lc[h][mc], yc[h][mc]) if mc.any() else 1.0
        p = _softmax(lt[h][mt] / temps[h]) if mt.any() else np.zeros((0, len(LABELS[h])))
        result[h] = {
            "accuracy": float((p.argmax(1) == yt[h][mt]).mean()) if mt.any() else 0.0,
            "ece": ece(p, yt[h][mt]) if mt.any() else 0.0,
            "ece_raw": ece(_softmax(lt[h][mt]), yt[h][mt]) if mt.any() else 0.0,
            "temperature": temps[h],
            "n": int(mt.sum()),
        }

    model.save_pretrained(out / "adapter")
    torch.save(heads.state_dict(), out / "heads.pt")
    (out / "meta.json").write_text(
        json.dumps({"base_model": base_model, "tiny": tiny, "max_length": max_length, "temperatures": temps, "labels": LABELS})
    )
    return result


# ---------- serving ----------


class Decider(HeuristicDecider):
    """adapter_path=None -> rule-based heuristics. Otherwise load saved artifacts, one forward pass."""

    def __init__(self, adapter_path: str | None = None):
        self._model = None
        if adapter_path is None:
            return
        import torch
        from peft import PeftModel

        p = Path(adapter_path)
        self._meta = json.loads((p / "meta.json").read_text())
        self._tok = _load_tokenizer(self._meta["base_model"], self._meta["tiny"])
        if self._meta["tiny"]:
            from transformers import LlamaModel

            base = LlamaModel.from_pretrained(self._meta["base_model"])
        else:
            base = _load_base(self._meta["base_model"])
        self._model = PeftModel.from_pretrained(base, p / "adapter").eval()
        self._device = next(self._model.parameters()).device
        self._heads = _make_heads(base.config.hidden_size).to(self._device)
        self._heads.load_state_dict(torch.load(p / "heads.pt", map_location=self._device))

    def decide(self, question: str, slice: SchemaSlice) -> Decisions:
        if self._model is None:
            return super().decide(question, slice)
        lg = _logits(self._model, self._heads, self._tok, [_render(self._tok, slice, question)],
                     self._meta["max_length"], self._device)
        probs = {h: _softmax(lg[h] / self._meta["temperatures"][h])[0] for h in HEADS}
        return Decisions(**{h: dict(zip(LABELS[h], map(float, probs[h]))) for h in HEADS})
