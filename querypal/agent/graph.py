"""Agent graph (spec 5, Chapter 4): input guard, link, decide, route, generate, guard, execute
(self-correct, max 2 retries), validate, output guard, answer or abstain/clarify.

Safety order is fixed: the static guard runs before every `run` call, and every failure path ends
in abstain or clarify with a one-line reason. No exception text or traceback reaches the user.

Guardrail events (engine mismatch, guard block) are kept per call in a small module-level store,
read with `last_events(trace_id)`, and also logged. AskResult has no field for them (contracts are
fixed), and spans are a no-op without a tracer, so this is the simplest place a caller can read them.
"""
import logging
import math
import threading
import unicodedata
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Protocol, TypedDict

from langgraph.graph import END, StateGraph

from querypal.agent.memory import Memory
from querypal.contracts import AskResult, Decisions, Engine, ExecResult, ModelFn, SchemaSlice, SQLCandidate, User
from querypal.prompt import build_messages, parse_completion
from querypal.safety.guard import check_sql

log = logging.getLogger("querypal.agent")

ENGINES = ("mysql", "postgres", "redshift")
MAX_QUESTION = 4_000
MAX_RETRIES = 2
ROW_CAP = 10_000
STOP_P = 0.85  # P(abstain) or P(clarify) at or above this stops before the SQL model (spec 6.8)
HARD_P = 0.5
SAMPLES = 3
FOLLOWUP = ("and ", "what about", "same for")
GENERIC = "Something failed while answering. The question goes to an analyst."
MODEL_DOWN = "The SQL model did not respond. The question goes to an analyst."
DB_DOWN = "The database call failed. The question goes to an analyst."
NOTE_CUT = f"Only the first {MAX_QUESTION:,} characters of the question were used. "


class Linker(Protocol):
    def link(self, question: str, history: list[str] = ...) -> SchemaSlice: ...


class Decider(Protocol):
    def decide(self, question: str, slice: SchemaSlice) -> Decisions: ...


@dataclass
class Deps:
    model: ModelFn  # temperature 0
    linker: Linker
    decider: Decider
    run: Callable[[Engine, str, User, str], ExecResult]  # engine, sql, user, question (adapters.execute)
    memory: Memory
    allowed_tables: set[str]
    route: Callable[[SchemaSlice, str], str]  # Engine | "cross_engine" | "unclear"
    frontier: ModelFn | None = None  # federation critic; deps.model is used when None
    sampler: ModelFn | None = None  # same model at temperature 0.7, for self-consistency on hard questions


# --- tracing and guardrail events ---------------------------------------------------------------

def _tracer():
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    if isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):  # nobody called set_tracer_provider
        return None
    return trace.get_tracer("querypal.agent")


@contextmanager
def span(name: str, **attrs):
    """OpenInference CHAIN span. No-op unless opentelemetry is installed and a tracer provider is set."""
    tracer = _tracer()
    if tracer is None:
        yield None
        return
    with tracer.start_as_current_span(name, attributes={"openinference.span.kind": "CHAIN", **attrs}) as s:
        yield s


_EVENTS: OrderedDict[str, list[dict]] = OrderedDict()
_EVENTS_LOCK = threading.Lock()
EVENTS_KEPT = 1_000  # ponytail: last 1,000 calls in memory only; persist with the audit log if evals need older ones


def _register(trace_id: str) -> list[dict]:
    events: list[dict] = []
    with _EVENTS_LOCK:
        _EVENTS[trace_id] = events
        while len(_EVENTS) > EVENTS_KEPT:
            _EVENTS.popitem(last=False)
    return events


def last_events(trace_id: str) -> list[dict]:
    with _EVENTS_LOCK:
        return list(_EVENTS.get(trace_id, []))


def _event(s: dict, **ev) -> None:
    s["ctx"]["events"].append(ev)
    log.warning("guardrail event trace=%s %s", s["ctx"]["trace_id"], ev)


# --- state and helpers --------------------------------------------------------------------------

class State(TypedDict, total=False):
    ctx: dict  # deps, user, session_id, on_stage, trace_id, events
    asked: str  # question as received
    question: str  # cleaned question (audit, memory)
    prompt_q: str  # question plus session context, for the model
    note: str
    slice: SchemaSlice
    decisions: Decisions | None
    engine: str
    messages: list[dict]
    raw: str
    cand: SQLCandidate
    error: str
    retries: int
    result: ExecResult | None
    reason: str
    stop: dict  # {"status": "abstain"|"clarify", "reason": str}
    final: AskResult


def _stop(status: str, reason: str) -> dict:
    return {"stop": {"status": status, "reason": reason}}


def _line(err: str) -> str:
    """One line of a DB error, never a traceback."""
    line = (str(err).strip().splitlines() or [""])[0][:300]
    return DB_DOWN if not line or "Traceback" in line else line


def _top(probs: dict[str, float]) -> tuple[str, float]:
    k = max(probs, key=probs.get)
    return k, probs[k]


def _candidate(s: dict, raw) -> SQLCandidate | dict:
    """Parse a completion. Router wins over the model's engine field (spec 6.3)."""
    cand = parse_completion(raw)
    if cand.engine == "none" or not cand.sql.strip():
        return _stop("abstain", cand.interpretation.strip()[:500] or "The model did not return a usable SQL query.")
    if cand.engine != s["engine"]:
        _event(s, type="engine_mismatch", model=cand.engine, router=s["engine"])
        cand = cand.model_copy(update={"engine": s["engine"]})
    return cand


def _num(v) -> bool:
    return isinstance(v, (int, float, Decimal)) and not isinstance(v, bool)


def _eq(u, v) -> bool:
    if _num(u) and _num(v):
        return math.isclose(float(u), float(v), rel_tol=1e-6, abs_tol=1e-9)
    return u == v


def _sorted(rows: list[list]) -> list[list]:
    # ponytail: sort key rounds floats to 6 places; two rows that straddle a rounding edge can sort apart.
    return sorted(rows, key=lambda r: repr(tuple(round(float(v), 6) if _num(v) else v for v in r)))


def same_result(a: ExecResult, b: ExecResult) -> bool:
    """Order-insensitive row compare with float tolerance. Column names are ignored (aliases differ)."""
    if len(a.rows) != len(b.rows):
        return False
    return all(len(x) == len(y) and all(_eq(u, v) for u, v in zip(x, y))
               for x, y in zip(_sorted(a.rows), _sorted(b.rows)))


# --- nodes --------------------------------------------------------------------------------------

def input_guard(s: State) -> dict:
    q = unicodedata.normalize("NFC", str(s.get("asked") or ""))
    q = "".join(c for c in q if c in "\n\t" or unicodedata.category(c)[0] != "C").strip()  # control, format, lone surrogates
    if not q:
        return _stop("abstain", "The question is empty.")
    note = ""
    if len(q) > MAX_QUESTION:
        q, note = q[:MAX_QUESTION], NOTE_CUT
    turns = s["ctx"]["deps"].memory.turns(s["ctx"]["session_id"])
    if not turns and q.lower().startswith(FOLLOWUP):
        return {"note": note, **_stop("clarify", "This looks like a follow-up, but this session has no earlier "
                                                 "question. Please ask the full question.")}
    prompt_q = q
    if turns:
        earlier = "\n".join(f"Q: {pq[:500]}\nSQL: {psql}" for pq, psql in turns[-3:])
        prompt_q = f"Earlier in this session:\n{earlier}\n\nFollow-up question: {q}"
    return {"question": q, "prompt_q": prompt_q, "note": note, "retries": 0}


def link(s: State) -> dict:
    deps, sid = s["ctx"]["deps"], s["ctx"]["session_id"]
    sl = deps.linker.link(s["question"], deps.memory.history(sid))
    extra = [e for e in deps.memory.exemplars(s["question"], k=3) if e not in sl.exemplars]
    return {"slice": sl.model_copy(update={"exemplars": sl.exemplars + extra})}


def decide(s: State) -> dict:
    try:
        d = s["ctx"]["deps"].decider.decide(s["question"], s["slice"])
    except Exception:
        log.warning("decider failed, continuing without System 1", exc_info=True)
        return {"decisions": None}
    if d.action.get("abstain", 0.0) >= STOP_P:
        return {"decisions": d, **_stop("abstain", "This question does not look answerable from the data. "
                                                   "It goes to an analyst.")}
    if d.action.get("clarify", 0.0) >= STOP_P:
        return {"decisions": d, **_stop("clarify", "The question is unclear. Please say which metric, "
                                                   "time range, or group you mean.")}
    return {"decisions": d}


def route(s: State) -> dict:
    r = s["ctx"]["deps"].route(s["slice"], s["question"])
    d = s.get("decisions")
    if r == "unclear" and d:
        top, p = _top(d.engine)
        if p >= STOP_P:  # System 1 replaces the hand rules when it is confident (spec 6.8)
            r = top
    if r == "cross_engine":
        return {"engine": r}
    if r not in ENGINES:
        return _stop("clarify", "I could not tell which data this question is about. "
                                "Please name the data you mean, for example tests, invoices, or usage.")
    sl = s["slice"]
    tables = [t for t in sl.tables if t.engine == r] or sl.tables
    exemplars = [e for e in sl.exemplars if e.engine == r]
    return {"engine": r, "slice": sl.model_copy(update={"tables": tables, "exemplars": exemplars})}


def generate(s: State) -> dict:
    if s.get("retries", 0) == 0:
        msgs = build_messages(s["slice"], s["prompt_q"])
    else:
        # The exact DB error goes back as a user message. It may quote warehouse values, so it is
        # wrapped in <data>, which the system message marks as untrusted.
        msgs = s["messages"] + [
            {"role": "assistant", "content": s["raw"]},
            {"role": "user", "content": f"The database returned this error:\n<data>\n{s['error'][:2000]}\n</data>\n"
                                        "Write a corrected query. Answer with JSON only."},
        ]
    try:
        raw = s["ctx"]["deps"].model(msgs)
    except Exception:
        log.warning("model call failed", exc_info=True)
        return {"messages": msgs, **_stop("abstain", MODEL_DOWN)}
    cand = _candidate(s, raw)
    if isinstance(cand, dict):
        return {"messages": msgs, "raw": str(raw), **cand}
    return {"messages": msgs, "raw": str(raw), "cand": cand}


def guard(s: State) -> dict:
    v = check_sql(s["cand"].sql, s["engine"], s["ctx"]["deps"].allowed_tables)
    if v.ok:
        return {}
    _event(s, type="guard_block", reason=v.reason)
    return _stop("abstain", f"The generated SQL was blocked by the safety guard ({v.reason}). It goes to an analyst.")


def execute(s: State) -> dict:
    ctx = s["ctx"]
    try:
        res = ctx["deps"].run(s["engine"], s["cand"].sql, ctx["user"], s["question"])
    except Exception:
        log.warning("run failed", exc_info=True)
        return _stop("abstain", DB_DOWN)
    if res.error:
        if s.get("retries", 0) < MAX_RETRIES:
            return {"result": None, "error": res.error, "retries": s.get("retries", 0) + 1}
        return {"result": None, **_stop("abstain", f"The query failed after {MAX_RETRIES + 1} tries: {_line(res.error)}")}
    return {"result": res}


def self_consistency(s: State) -> dict:
    """Hard question: 3 samples at temperature 0.7, run each, keep a result at least 2 agree on."""
    ctx = s["ctx"]
    deps = ctx["deps"]
    msgs = build_messages(s["slice"], s["prompt_q"])
    done: list[tuple[SQLCandidate, ExecResult]] = []
    last = None
    for _ in range(SAMPLES):
        try:
            cand = _candidate(s, deps.sampler(msgs))
        except Exception:
            log.warning("sampler call failed", exc_info=True)
            continue
        if isinstance(cand, dict):
            continue
        last = cand
        v = check_sql(cand.sql, s["engine"], deps.allowed_tables)
        if not v.ok:
            _event(s, type="guard_block", reason=v.reason)
            continue
        try:
            res = deps.run(s["engine"], cand.sql, ctx["user"], s["question"])
        except Exception:
            log.warning("run failed", exc_info=True)
            continue
        if not res.error:
            done.append((cand, res))
    for cand, res in done:
        if sum(same_result(res, other) for _, other in done) >= 2:
            return {"messages": msgs, "cand": cand, "result": res}
    out = {"messages": msgs, **_stop("abstain", f"{SAMPLES} samples of the query did not agree on one result, "
                                                "so no answer is trusted. It goes to an analyst.")}
    return {**out, "cand": last} if last else out


def validate(s: State) -> dict:
    # ponytail: code checks only (empty result). Plausible-range and LLM-judge checks come with Task 9's judge.
    res = s["result"]
    return {"reason": "no matching rows" if not res.rows else ""}


def output_guard(s: State) -> dict:
    res = s["result"]
    if len(res.rows) > ROW_CAP:
        return _stop("abstain", "The result is larger than the row limit. It goes to an analyst.")
    return {}


def answer(s: State) -> dict:
    ctx, cand, res = s["ctx"], s["cand"], s["result"]
    if res.rows and len(res.rows) < ROW_CAP:
        # ponytail: "validated" = guarded, executed, non-empty, not truncated. Add a thumbs-up gate if bad pairs leak into few-shot.
        ctx["deps"].memory.add_validated(s["question"], cand.sql, s["engine"])
    return {"final": AskResult(
        status="answer", columns=res.columns, rows=res.rows, sql=cand.sql, engine=s["engine"],
        interpretation=s.get("note", "") + cand.interpretation, reason=s.get("reason", ""),
        trace_id=ctx["trace_id"])}


def abstain(s: State) -> dict:
    """Ends both abstain and clarify. The failed query, if any, stays attached for the analyst."""
    stop, cand = s["stop"], s.get("cand")
    return {"final": AskResult(
        status=stop["status"], sql=cand.sql if cand else "", engine=s.get("engine", ""),
        interpretation=s.get("note", "") + (cand.interpretation if cand else ""), reason=stop["reason"],
        trace_id=s["ctx"]["trace_id"])}


def federate_node(s: State) -> dict:
    from querypal.agent.federate import run_federation  # federate.py imports this module

    res = run_federation(s["ctx"], s["question"], s["prompt_q"], s["slice"])
    return {"final": res.model_copy(update={
        "trace_id": s["ctx"]["trace_id"], "interpretation": s.get("note", "") + res.interpretation})}


# --- graphs -------------------------------------------------------------------------------------

def _wrap(name: str, fn):
    def node(s: State) -> dict:
        try:
            s["ctx"]["on_stage"](name)
        except Exception:
            log.warning("on_stage callback failed", exc_info=True)
        with span(name, **{"querypal.trace_id": s["ctx"]["trace_id"]}):
            return fn(s)
    return node


def _or_stop(nxt: str, stop_to: str = "abstain"):
    return lambda s: stop_to if "stop" in s else nxt


def _after_route(s: State) -> str:
    if "stop" in s:
        return "abstain"
    if s["engine"] == "cross_engine":
        return "federate"
    d, deps = s.get("decisions"), s["ctx"]["deps"]
    hard = d is not None and (_top(d.difficulty)[0] == "hard" or d.difficulty.get("hard", 0.0) >= HARD_P)
    if hard and deps.sampler is None:
        log.info("hard question but no sampler configured: single sample")
    return "self_consistency" if hard and deps.sampler is not None else "generate"


def _after_execute(stop_to: str, ok_to: str):
    return lambda s: stop_to if "stop" in s else ("generate" if s.get("result") is None else ok_to)


def _add_solver(g: StateGraph, stop_to: str, ok_to: str) -> None:
    """generate -> guard -> execute, with execute -> generate on a DB error (bounded by MAX_RETRIES)."""
    for name, fn in (("generate", generate), ("guard", guard), ("execute", execute)):
        g.add_node(name, _wrap(name, fn))
    g.add_conditional_edges("generate", _or_stop("guard", stop_to))
    g.add_conditional_edges("guard", _or_stop("execute", stop_to))
    g.add_conditional_edges("execute", _after_execute(stop_to, ok_to))


def _main_graph():
    g = StateGraph(State)
    for name, fn in (("input_guard", input_guard), ("link", link), ("decide", decide), ("route", route),
                     ("self_consistency", self_consistency), ("validate", validate),
                     ("output_guard", output_guard), ("answer", answer), ("abstain", abstain),
                     ("federate", federate_node)):
        g.add_node(name, _wrap(name, fn))
    _add_solver(g, "abstain", "validate")
    g.set_entry_point("input_guard")
    g.add_conditional_edges("input_guard", _or_stop("link"))
    g.add_edge("link", "decide")
    g.add_conditional_edges("decide", _or_stop("route"))
    g.add_conditional_edges("route", _after_route)
    g.add_conditional_edges("self_consistency", _or_stop("validate"))
    g.add_edge("validate", "output_guard")
    g.add_conditional_edges("output_guard", _or_stop("answer"))
    for name in ("answer", "abstain", "federate"):
        g.add_edge(name, END)
    return g.compile()


def _solver_graph():
    """Single-engine path alone, for federation sub-queries. Ends with `result` set or `stop` set."""
    g = StateGraph(State)
    _add_solver(g, END, END)
    g.set_entry_point("generate")
    return g.compile()


MAIN = _main_graph()
SOLVER = _solver_graph()


def new_ctx(deps: Deps, user: User, session_id: str, on_stage: Callable[[str], None]) -> dict:
    trace_id = uuid.uuid4().hex
    return dict(deps=deps, user=user, session_id=session_id, on_stage=on_stage,
                trace_id=trace_id, events=_register(trace_id))


def ask(deps: Deps, question: str, user: User, session_id: str,
        on_stage: Callable[[str], None] = lambda s: None) -> AskResult:
    ctx = new_ctx(deps, user, session_id, on_stage)
    try:
        with span("ask", **{"querypal.trace_id": ctx["trace_id"]}):
            out = MAIN.invoke({"ctx": ctx, "asked": question})
        final = out["final"]
    except Exception:
        log.exception("agent failed trace=%s", ctx["trace_id"])
        return AskResult(status="abstain", reason=GENERIC, trace_id=ctx["trace_id"])
    if final.status == "answer":
        try:
            deps.memory.add_turn(session_id, out["question"], final.sql)
        except Exception:
            log.warning("memory add_turn failed", exc_info=True)
    return final
