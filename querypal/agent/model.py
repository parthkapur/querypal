"""Model clients. The rest of the agent sees only ModelFn: complete(messages) -> text (spec 6.1)."""
import httpx

from querypal.contracts import ModelFn

NO_STUB = '{"engine": "none", "sql": "", "interpretation": "no stub answer for this question"}'


def openai_compat(base_url: str, model: str, api_key: str = "", temperature: float = 0.0,
                  timeout_s: float = 60.0) -> ModelFn:
    """POST {base_url}/v1/chat/completions (base_url may already end in /v1). Works with vLLM, llama.cpp, MLX-LM."""
    base = base_url.rstrip("/")
    url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def complete(messages: list[dict]) -> str:
        r = httpx.post(url, headers=headers, timeout=timeout_s,
                       json={"model": model, "messages": messages, "temperature": temperature})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    return complete


def stub_model(table: dict[str, str]) -> ModelFn:
    """First key (in dict order) that is a substring of the last user message wins. "" matches anything."""
    def complete(messages: list[dict]) -> str:
        last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        return next((v for k, v in table.items() if k in last), NO_STUB)

    return complete
