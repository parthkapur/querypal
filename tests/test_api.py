import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from querypal.api.app import CANNED_QUESTION, create_app, demo_ask
from querypal.api.mcp_server import create_mcp_server
from querypal.api.tracing import setup_tracing
from querypal.contracts import AskResult

UI = Path(__file__).resolve().parents[1] / "querypal" / "api" / "ui.html"


def make_ask(result=None, seen=None):
    def ask_fn(question, user, session_id, on_stage):
        if seen is not None:
            seen.append((question, user, session_id))
        on_stage("link")
        on_stage("generate")
        return result or AskResult(
            status="answer", columns=["n"], rows=[[42]], sql="SELECT 42 AS n",
            interpretation="count", engine="mysql", trace_id="t1")
    return ask_fn


def events(text):
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


@pytest.fixture(autouse=True)
def feedback_db(tmp_path, monkeypatch):
    p = tmp_path / "feedback.db"
    monkeypatch.setenv("QUERYPAL_FEEDBACK_PATH", str(p))
    return p


def ask(client, q="hi", role=None, session="s1"):
    h = {"X-User-Role": role} if role is not None else {}
    return client.post("/ask", json={"question": q, "session_id": session}, headers=h)


def test_ask_streams_stage_then_result():
    r = ask(TestClient(create_app(make_ask())))
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    ev = events(r.text)
    assert [e for e, _ in ev] == ["stage", "stage", "result"]
    assert [d["stage"] for e, d in ev[:2]] == ["link", "generate"]
    assert ev[2][1]["rows"] == [[42]] and ev[2][1]["status"] == "answer"


def test_feedback_stored(feedback_db):
    c = TestClient(create_app(make_ask()))
    r = c.post("/feedback", json={"trace_id": "t1", "thumb": "down", "comment": "analyst requested"})
    assert r.status_code == 200
    rows = sqlite3.connect(feedback_db).execute("SELECT trace_id, thumb, comment FROM feedback").fetchall()
    assert rows == [("t1", "down", "analyst requested")]


def test_feedback_rejects_bad_thumb():
    c = TestClient(create_app(make_ask()))
    assert c.post("/feedback", json={"trace_id": "t1", "thumb": "sideways"}).status_code == 422


def test_missing_role_defaults_to_least_privilege():
    seen = []
    ask(TestClient(create_app(make_ask(seen=seen))))
    assert seen[0][1].role == "content"


def test_known_role_is_used():
    seen = []
    ask(TestClient(create_app(make_ask(seen=seen))), role="finance")
    assert seen[0][1].role == "finance"


@pytest.mark.parametrize("role", ["admin", "", "FINANCE'; DROP", "x" * 5000, "финанс"])
def test_unknown_role_does_not_crash(role):
    seen = []
    try:
        r = ask(TestClient(create_app(make_ask(seen=seen))), role=role)
    except UnicodeEncodeError:  # client cannot even send this header; nothing to test
        return
    assert r.status_code == 200
    assert seen[0][1].role == "content"


def test_abstain_shows_reason_and_failed_sql():
    res = AskResult(status="abstain", sql="SELECT bad", reason="I could not answer this.", trace_id="t2")
    ev = events(ask(TestClient(create_app(make_ask(res)))).text)
    assert ev[-1][0] == "result"
    assert ev[-1][1]["status"] == "abstain"
    assert ev[-1][1]["reason"] == "I could not answer this."
    assert ev[-1][1]["sql"] == "SELECT bad"


def test_long_and_unicode_questions_do_not_crash():
    seen = []
    c = TestClient(create_app(make_ask(seen=seen)))
    for q in ["x" * 10_000, "日本語の質問 ‮ 🎓 ñ \x00 end"]:
        assert ask(c, q).status_code == 200
        assert seen[-1][0] == q


def test_absurdly_long_question_is_rejected_cleanly():
    assert ask(TestClient(create_app(make_ask())), "x" * 1_000_000).status_code == 422


def test_ask_fn_exception_gives_generic_abstain():
    def boom(question, user, session_id, on_stage):
        on_stage("link")
        raise RuntimeError("secret table creds Traceback")
    r = ask(TestClient(create_app(boom)))
    ev = events(r.text)
    assert ev[-1][0] == "result" and ev[-1][1]["status"] == "abstain"
    assert ev[-1][1]["reason"]
    assert ev[-1][1]["trace_id"]  # so feedback can still point at it
    assert "secret" not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text


def test_script_text_survives_as_data_and_ui_never_uses_innerhtml():
    evil = "<script>alert(1)</script><img src=x onerror=alert(2)>"
    res = AskResult(status="answer", columns=[evil], rows=[[evil]], sql=evil, interpretation=evil, engine=evil)
    ev = events(ask(TestClient(create_app(make_ask(res)))).text)
    assert ev[-1][1]["sql"] == evil  # transported as JSON data, escaping is the UI's job
    html = UI.read_text()
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert banned not in html


def test_ui_served_with_csp():
    r = TestClient(create_app(make_ask())).get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "viewport" in r.text and "prefers-color-scheme" in r.text
    assert "default-src" in r.headers["content-security-policy"]


def test_demo_answers_canned_and_abstains_otherwise():
    from querypal.contracts import User
    u = User(id="u", role="content")
    assert demo_ask(CANNED_QUESTION, u, "s", lambda s: None).status == "answer"
    other = demo_ask("what is the meaning of life", u, "s", lambda s: None)
    assert other.status == "abstain" and other.reason


def test_mcp_ask_data_tool():
    seen = []
    server = create_mcp_server(make_ask(seen=seen))
    out = asyncio.run(server.call_tool("ask_data", {"question": "how many?"}))
    assert "42" in str(out) and "SELECT 42" in str(out)
    assert seen[0][1].role == "content"


def test_mcp_tool_hides_exceptions():
    def boom(question, user, session_id, on_stage):
        raise RuntimeError("secret")
    out = asyncio.run(create_mcp_server(boom).call_tool("ask_data", {"question": "q"}))
    assert "secret" not in str(out)


def test_setup_tracing_survives_dead_collector():
    setup_tracing("http://127.0.0.1:9/v1/traces")  # nothing listens on port 9
    setup_tracing("not a url")
