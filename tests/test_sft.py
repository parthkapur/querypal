"""Task 6 tests. No GPU, no network (the Llama-3.2 tokenizer must be in the HF cache; else those tests skip)."""
import json
import os

import pytest

from querypal.contracts import Column, SchemaSlice, Table
from querypal.prompt import build_messages
from querypal.train import modal_app, sft

SLICE = SchemaSlice(tables=[Table(name="orgs", engine="mysql", columns=[Column(name="id", type="int")])])
MSGS = build_messages(SLICE, "How many orgs?")
COMP = json.dumps({"engine": "mysql", "sql": "SELECT COUNT(*) FROM orgs", "interpretation": "Counts orgs."})


@pytest.fixture(scope="module")
def tok():
    from querypal.train import readiness

    try:
        t, _ = readiness.tokenizer()
    except Exception as e:
        pytest.skip(f"Llama-3.2 tokenizer not available: {type(e).__name__}")
    return sft.fix_template(t)


def test_label_mask(tok):
    ids, labels = sft.render(tok, MSGS, COMP)
    n = len(sft.render(tok, MSGS, None)[0])
    assert len(ids) == len(labels)
    assert all(x == -100 for x in labels[:n])  # prompt
    assert labels[n:] == ids[n:] and -100 not in labels[n:]  # completion (incl. the end token)
    assert tok.decode(labels[n:-1]) == COMP and tok.decode(labels[-1:]) == sft.EOT


def test_template_match(tok):
    prompt, _ = sft.render(tok, MSGS, None)
    full, _ = sft.render(tok, MSGS, COMP)
    assert full[: len(prompt)] == prompt  # serving prompt == prefix of training render
    # what vLLM / llama.cpp do with the shipped tokenizer (no date_string given) gives the same ids
    served = tok.apply_chat_template(MSGS, add_generation_prompt=True, tokenize=True)
    assert list(served["input_ids"] if hasattr(served, "keys") else served) == prompt
    # the same text the stock template gives for the whole conversation (no boundary-tokenization drift)
    whole = tok.apply_chat_template(MSGS + [{"role": "assistant", "content": COMP}], tokenize=True, date_string=sft.DATE)
    assert list(whole["input_ids"] if hasattr(whole, "keys") else whole) == full


def test_template_match_real_rows(tok):
    p = sft.DATA / "train.jsonl"
    if not p.exists():
        pytest.skip(f"no {p} (set QUERYPAL_DATA)")
    for rec in sft.read_jsonl(p, 150):
        ids, labels = sft.encode(tok, rec)
        msgs = build_messages(SchemaSlice(**rec["slice"]), rec["question"])
        assert ids[: len(sft.render(tok, msgs)[0])] == sft.render(tok, msgs)[0]
        assert tok.decode([t for t in labels if t != -100]).endswith(sft.EOT)


def test_date_is_pinned(tok):
    raw = tok.apply_chat_template(MSGS, add_generation_prompt=True, tokenize=False, date_string="1 Jan 2030")
    assert "1 Jan 2030" in raw  # the stock template honours date_string, so render() must always pass one
    assert sft.DATE in tok.decode(sft.render(tok, MSGS)[0])


def test_estimate_cost():
    assert sft.estimate_cost(1000, 500, 2, 1000, 3.6) == pytest.approx(1.0)
    assert sft.estimate_cost(12308, 560, 3, 4000, 1.9512) == pytest.approx(2.80, abs=0.01)


def test_config_defaults():
    d = sft.DEFAULTS
    assert (d["r"], d["alpha"], d["lr"], d["dropout"], d["epochs"], d["max_len"]) == (32, 64, 2e-4, 0.05, 2, 4096)
    assert d["base"] == "meta-llama/Llama-3.2-3B-Instruct" and d["quant"] is True
    lc = sft.lora_config(d)
    assert (lc.r, lc.lora_alpha, lc.lora_dropout) == (32, 64, 0.05) and lc.target_modules == "all-linear"
    b = sft.bnb_config()
    assert b.bnb_4bit_quant_type == "nf4" and b.bnb_4bit_use_double_quant and b.load_in_4bit


def test_budget_guard_refuses_at_24(monkeypatch):
    monkeypatch.setenv("SPENT_USD", "24")
    with pytest.raises(modal_app.BudgetExceeded):
        modal_app.check_budget()
    monkeypatch.setenv("SPENT_USD", "24.5")
    with pytest.raises(modal_app.BudgetExceeded):
        modal_app.check_budget()
    monkeypatch.setenv("SPENT_USD", "23.99")
    assert modal_app.check_budget() == 23.99
    monkeypatch.setenv("SPENT_USD", "0")
    assert modal_app.check_budget() == 0.0


@pytest.mark.parametrize("bad", [None, "", "abc", "-1", "nan"])
def test_budget_guard_fails_closed(monkeypatch, bad):
    monkeypatch.delenv("SPENT_USD", raising=False)
    if bad is not None:
        monkeypatch.setenv("SPENT_USD", bad)
    with pytest.raises(modal_app.BudgetExceeded):
        modal_app.check_budget()


def test_modal_functions_have_timeouts_and_pins():
    src = open(modal_app.__file__).read()
    assert src.count("@app.function(") == src.count("@app.function(timeout=") == 2  # every remote function sets a timeout
    assert modal_app.TIMEOUT_DRY <= 30 * 60 and modal_app.TIMEOUT_MAIN <= 6 * 3600
    assert all("==" in p for p in modal_app.PIPS)  # every pip package pinned


def test_tiny_pipeline_cpu(tok, tmp_path):
    """train() end to end on a random 2-layer Llama on CPU: 2 steps, a checkpoint, an adapter, a merge."""
    pytest.importorskip("trl")
    from transformers import LlamaConfig, LlamaForCausalLM

    base = tmp_path / "base"
    LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                 num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=4096)).save_pretrained(base)
    tok.save_pretrained(base)
    rec = {"slice": SLICE.model_dump(), "question": "How many orgs?", "engine": "mysql", "sql": "SELECT COUNT(*) FROM orgs",
           "interpretation": "Counts orgs."}
    data = tmp_path / "t.jsonl"
    data.write_text("".join(json.dumps(rec) + "\n" for _ in range(8)))
    saved = []
    adapter = sft.train(dict(base=str(base), data=str(data), val=str(data), n_eval=2, out=str(tmp_path / "o"), quant=False,
                             max_steps=2, save_steps=2, batch=2, grad_accum=1, max_len=2048), on_save=lambda: saved.append(1))
    assert (adapter / "adapter_config.json").exists() and saved
    assert any(p.name.startswith("checkpoint-") for p in (tmp_path / "o").iterdir())
    from serve.merge_export import merge

    merged = merge(str(adapter), str(tmp_path / "m"), base=str(base))
    assert (merged / "config.json").exists()
    from transformers import AutoTokenizer

    assert "strftime_now(" not in AutoTokenizer.from_pretrained(merged).chat_template  # shipped template has the date pinned
