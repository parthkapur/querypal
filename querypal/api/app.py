"""FastAPI service (spec 10). The agent is injected: create_app(ask_fn).

ask_fn(question, user, session_id, on_stage) -> AskResult. on_stage(name) runs before each stage.
Run a demo server with a fake agent: python -m querypal.api.app
"""
import json
import logging
import os
import queue
import sqlite3
import threading
import uuid
from contextlib import closing
from pathlib import Path
from typing import Callable, Literal

from fastapi import FastAPI, Header
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from querypal.contracts import AskResult, User

log = logging.getLogger("querypal.api")
AskFn = Callable[[str, User, str, Callable[[str], None]], AskResult]
ROLES = ("finance", "csm", "regional_manager", "content")
UI = Path(__file__).with_name("ui.html")
CSP = "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
CANNED_QUESTION = "How many tests were completed last month?"
GENERIC_FAIL = "Something went wrong on our side. Please try again, or send this to an analyst."


def user_for(role: str | None) -> User:
    """Unknown or missing role -> content, the least privilege.

    ponytail: the role header is trusted as sent. Fine for a demo; put real auth in front before any real use.
    org_scope stays empty, so csm and regional_manager see zero rows until auth supplies their orgs (fails closed).
    """
    role = (role or "").strip().lower()
    role = role if role in ROLES else "content"
    return User(id=f"api-{role}", role=role)


def safe_ask(ask_fn: AskFn, question: str, user: User, session_id: str, on_stage) -> AskResult:
    """Never raises and never leaks the exception text."""
    try:
        return ask_fn(question, user, session_id, on_stage)
    except Exception:
        log.exception("ask_fn failed")
        return AskResult(status="abstain", reason=GENERIC_FAIL, trace_id=uuid.uuid4().hex)


class AskBody(BaseModel):
    question: str = Field(max_length=50_000)
    session_id: str = Field(default="", max_length=200)


class FeedbackBody(BaseModel):
    trace_id: str = Field(max_length=200)
    thumb: Literal["up", "down"]
    comment: str = Field(default="", max_length=2000)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(ask_fn: AskFn) -> FastAPI:
    app = FastAPI(title="QueryPal")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse(UI.read_text(encoding="utf-8"), headers={"Content-Security-Policy": CSP})

    @app.post("/ask")
    def ask(body: AskBody, x_user_role: str | None = Header(default=None)):
        user = user_for(x_user_role)
        q: queue.Queue = queue.Queue()

        def work():
            res = safe_ask(ask_fn, body.question, user, body.session_id, lambda s: q.put(("stage", {"stage": str(s)})))
            q.put(("result", res.model_dump()))
            q.put(None)

        threading.Thread(target=work, daemon=True).start()

        def stream():
            while (item := q.get()) is not None:
                yield sse(*item)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.post("/feedback")
    def feedback(body: FeedbackBody):
        path = Path(os.environ.get("QUERYPAL_FEEDBACK_PATH", "data/feedback.db"))
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS feedback (ts TEXT DEFAULT CURRENT_TIMESTAMP, trace_id TEXT, thumb TEXT, comment TEXT)")
            db.execute("INSERT INTO feedback (trace_id, thumb, comment) VALUES (?, ?, ?)", (body.trace_id, body.thumb, body.comment))
        return {"ok": True}

    return app


def demo_ask(question: str, user: User, session_id: str, on_stage) -> AskResult:
    """Fake agent for checking the UI without the real one."""
    for stage in ("input_guard", "link", "generate", "execute", "validate"):
        on_stage(stage)
    if question.strip().lower() == CANNED_QUESTION.lower():
        return AskResult(
            status="answer", columns=["month", "tests_completed"], rows=[["2026-09", 18423]],
            sql="SELECT DATE_FORMAT(completed_at, '%Y-%m') AS month, COUNT(*) AS tests_completed\n"
                "FROM attempts\nWHERE completed_at >= '2026-09-01' AND completed_at < '2026-10-01'\nGROUP BY 1",
            interpretation="Counted finished test attempts whose completion date is in September 2026 (the last full month).",
            engine="mysql", trace_id=uuid.uuid4().hex)
    return AskResult(
        status="abstain", sql="SELECT NULL -- demo: no query generated",
        reason=f"Demo mode only answers: \"{CANNED_QUESTION}\"", trace_id=uuid.uuid4().hex)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(demo_ask), host="127.0.0.1", port=8000)
