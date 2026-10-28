"""Engine routing (spec 6.3). Rules in order: one engine -> it; duplicated table -> freshness rule; many engines -> cross_engine;
nothing linked or no clear freshness cue -> unclear (the agent then asks a clarifying question)."""
import re
from typing import Literal

from querypal.contracts import Engine, SchemaSlice

# Same events in two engines: live OLTP table -> nightly warehouse copy (one day old).
TWINS = {"attempts": "fact_attempt", "responses": "fact_response"}

# ponytail: keyword cues, English only. Upgrade path: the System 1 engine head (spec 6.8) once it beats these rules.
LIVE = re.compile(r"\b(today|now|currently|current|latest|most recent|in[- ]progress|running|still|abandon\w*|unfinished|incomplete)\b"
                  r"|\b(user|attempt|candidate|student|learner|org|organization|test)\s*#?\d+\b", re.I)
AGG = re.compile(r"\b(how many|count|number of|average|avg|mean|median|total|sum|rates?|share|percent\w*|trend|distribution|per|by|each|"
                 r"top|most|least|highest|lowest|monthly|weekly|daily|quarterly|yearly|over time|compare\w*|ratio)\b", re.I)


def freshness_side(question: str) -> Literal["live", "warehouse"] | None:
    """Spec 6.3 rule 2: today/now/single-record -> live copy; aggregates/trends/funnels -> warehouse copy; else None."""
    if LIVE.search(question):
        return "live"
    return "warehouse" if AGG.search(question) else None


def route(slice: SchemaSlice, question: str) -> Engine | Literal["cross_engine", "unclear"]:
    tables = {t.name: t for t in slice.tables}
    if not tables:
        return "unclear"
    for live, warehouse in TWINS.items():
        if live in tables and warehouse in tables:
            side = freshness_side(question)
            if side is None:
                return "unclear"
            del tables[warehouse if side == "live" else live]
    engines = {t.engine for t in tables.values()}
    return engines.pop() if len(engines) == 1 else "cross_engine"
