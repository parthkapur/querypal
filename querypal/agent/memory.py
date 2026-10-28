"""Session turns (short-term) and validated question-to-SQL pairs (long-term), spec Layer 2 Memory."""
import re
from collections import defaultdict

from querypal.contracts import Engine, Exemplar


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class Memory:
    # ponytail: in-process dicts, lost on restart and not shared between workers. Move to SQLite when the API runs >1 worker.
    def __init__(self):
        self._turns: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self._validated: dict[str, Exemplar] = {}

    def add_turn(self, session_id: str, question: str, sql: str) -> None:
        self._turns[session_id].append((question, sql))

    def turns(self, session_id: str) -> list[tuple[str, str]]:
        return list(self._turns.get(session_id, []))

    def history(self, session_id: str) -> list[str]:
        return [q for q, _ in self.turns(session_id)]

    def add_validated(self, question: str, sql: str, engine: Engine) -> None:
        self._validated[question.strip().lower()] = Exemplar(question=question, sql=sql, engine=engine)

    def exemplars(self, question: str, k: int = 3) -> list[Exemplar]:
        # ponytail: Jaccard token overlap, O(n) scan, no embedding model. Swap for bge-small vectors when the store grows past a few thousand pairs or recall drops.
        q = _tokens(question)

        def score(e: Exemplar) -> float:
            t = _tokens(e.question)
            return len(q & t) / (len(q | t) or 1)

        ranked = sorted(self._validated.values(), key=score, reverse=True)
        return [e for e in ranked[:k] if score(e) > 0]
