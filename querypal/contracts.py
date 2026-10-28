"""Shared types. All modules import from here. Only the lead edits this file."""
from typing import Callable, Literal

from pydantic import BaseModel

Engine = Literal["mysql", "postgres", "redshift"]
ModelFn = Callable[[list[dict]], str]  # complete(messages) -> text


class Column(BaseModel):
    name: str
    type: str
    description: str = ""
    samples: list[str] = []


class Table(BaseModel):
    name: str
    engine: Engine
    columns: list[Column]
    description: str = ""
    freshness: Literal["live", "daily"] = "live"


class Exemplar(BaseModel):
    question: str
    sql: str
    engine: Engine


class SchemaSlice(BaseModel):
    tables: list[Table]
    definitions: dict[str, str] = {}
    exemplars: list[Exemplar] = []


class SQLCandidate(BaseModel):
    engine: Engine | Literal["cross_engine", "none"]
    sql: str
    interpretation: str = ""
    logprob: float | None = None


class Verdict(BaseModel):
    ok: bool
    reason: str = ""
    confidence: float = 1.0


class ExecResult(BaseModel):
    columns: list[str]
    rows: list[list]
    row_count: int
    elapsed_ms: int
    engine: Engine
    error: str | None = None


class User(BaseModel):
    id: str
    role: Literal["finance", "csm", "regional_manager", "content"]
    org_scope: list[int] = []
    region: str | None = None


class Decisions(BaseModel):
    engine: dict[str, float]
    action: dict[str, float]
    difficulty: dict[str, float]
    ambiguity: dict[str, float]


class AskResult(BaseModel):
    status: Literal["answer", "clarify", "abstain"]
    columns: list[str] = []
    rows: list[list] = []
    sql: str = ""
    interpretation: str = ""
    engine: str = ""
    reason: str = ""
    trace_id: str = ""
