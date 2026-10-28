# QueryPal

Text-to-SQL copilot for a fictional EdTech company.

## Run

Set up the environment (Python 3.12):

    python3 -m venv .venv
    .venv/bin/pip install -e '.[core,dev]' opentelemetry-sdk opentelemetry-exporter-otlp-proto-http openinference-instrumentation sse-starlette

Demo server with a fake agent (answers one canned question, abstains on the rest). Use it to check the UI:

    .venv/bin/python -m querypal.api.app        # http://localhost:8000

Ask: "How many tests were completed last month?"

Real service: call `create_app(ask_fn)` from `querypal.api.app`. `ask_fn(question, user, session_id, on_stage) -> AskResult`.

Endpoints:

- `POST /ask` with `{question, session_id}`. Header `X-User-Role` is `finance`, `csm`, `regional_manager` or `content`. A missing or unknown role means `content` (least privilege). The reply is Server-Sent Events: `stage` events, then one `result` event.
- `POST /feedback` with `{trace_id, thumb: "up"|"down", comment}`. Stored in SQLite. Path: env `QUERYPAL_FEEDBACK_PATH`, default `data/feedback.db`.
- `GET /` serves the UI.

The role header is not authenticated. Put real auth in front of the service before any real use.

MCP server (tool `ask_data(question)`; role from env `QUERYPAL_MCP_ROLE`, default `content`):

    .venv/bin/python -m querypal.api.mcp_server

Tracing: run Arize Phoenix on port 6006 and call `querypal.api.tracing.setup_tracing()` at start-up. Without Phoenix, nothing breaks.

Tests: `.venv/bin/python -m pytest`

## Ablation results

<!-- ABLATION-TABLE-PLACEHOLDER: Task 11 fills this table (output of querypal/evals/ablate.py). -->

_Not run yet._
