"""Merge the LoRA adapter into the 16-bit base model, then export GGUF Q4 for local serving (spec 7.3 outputs).

  python -m serve.merge_export ./adapter ./merged                          # merge, print the GGUF steps
  python -m serve.merge_export ./adapter ./merged --llama-cpp ~/llama.cpp  # merge + GGUF f16 + Q4_K_M

Merge into the bf16 base, NOT the 4-bit one (merging into NF4 weights loses precision). A 3B bf16 model is
about 6.5 GB of RAM, fine on the 16 GB Mac. The tokenizer saved with the model has the chat-template date
pinned (sft.fix_template), so vLLM and llama.cpp render the exact prompt `sft.render` trained on.
"""
import argparse
import json
import subprocess
from pathlib import Path


def merge(adapter: str, out: str, base: str | None = None) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from querypal.train.sft import load_tokenizer
    from querypal.train.teacher import secret

    adapter = Path(adapter)
    base = base or json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, token=secret("HF_TOKEN"))
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    load_tokenizer(str(adapter)).save_pretrained(out)
    return Path(out)


def gguf_cmds(merged: Path, llama_cpp: str) -> list[list[str]]:
    f16, q4 = merged / "querypal-f16.gguf", merged / "querypal-Q4_K_M.gguf"
    return [
        ["python", f"{llama_cpp}/convert_hf_to_gguf.py", str(merged), "--outfile", str(f16), "--outtype", "f16"],
        [f"{llama_cpp}/build/bin/llama-quantize", str(f16), str(q4), "Q4_K_M"],
    ]  # then: llama-server -m <q4> -c 4096 --jinja --port 8000   (--jinja uses the template stored in the GGUF)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--base")
    ap.add_argument("--llama-cpp", help="llama.cpp checkout built with cmake; omit to only print the steps")
    a = ap.parse_args()
    m = merge(a.adapter, a.out, a.base)
    for cmd in gguf_cmds(m, a.llama_cpp or "<llama.cpp>"):
        print(" ".join(cmd))
        if a.llama_cpp:
            subprocess.run(cmd, check=True)
