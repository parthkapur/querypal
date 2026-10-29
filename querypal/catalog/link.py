"""Schema linking (spec 6.2): question -> SchemaSlice (at most 8 tables).

Signals per table: BM25 and dense (bge-small) over table documents and over column documents, a cross encoder
(bge-reranker-base) on the top 12 of their Reciprocal Rank Fusion (k=60), and a vote of the 10 nearest training questions
(link_weights.json "memory": question -> gold tables, from data/train.jsonl). A logistic regression (same file) turns
the signals, word-coverage features and a per-table prior into one probability per table.
Selection: the best table fixes the engine; a table of another engine is kept only if its own probability is high
(engine pruning: a weak distractor must not turn a one-engine question into cross_engine). Tables named by the semantic
layer are always kept; the live/warehouse twin rule (route.py) picks the copy of a duplicated table. Then column pruning.
Also resolves business time words (resolve_time).

Refit (about 20 minutes on CPU, the cross encoder runs once per training question):
    python -m querypal.catalog.link --refit [--train data/train.jsonl] [--val data/val.jsonl]
It fits on --train only; --val (split by template family) picks the thresholds. Never pass the gold set.
"""
import calendar
import functools
import json
import re
from pathlib import Path
from datetime import date, timedelta

import numpy as np

from querypal.contracts import Exemplar, SchemaSlice, Table
from querypal.catalog.route import TWINS, freshness_side

TODAY = date(2026, 10, 28)  # the demo "today" (data ends here)
MAX_TABLES, RERANK_TOP, RRF_K = 8, 12, 60
KNN, KNN_TEMP = 10, 0.05  # nearest training questions that vote, softmax temperature on their cosine
SIGNALS = ["bm", "dense", "cbm", "cdense", "rr"]
BASE_FEATURES = SIGNALS + ["blend_gap", "rank", "forced", "same_engine", "col_hits", "sample_hits", "name_hit", "new_cover",
                           "new_cover_other_engine", "knn", "knn_x_sim", "knn_sim"]
GENERIC = {"id", "name", "created", "date", "key", "type"}  # column-name words that say nothing about the topic
# Out of scope when no word matches the catalog, or when the nearest training question and the best column are both far
# (sum of cosines). Chosen so all 10 off-topic dev items link nothing while val questions do not.
OOS_SUM = 1.25
WEIGHTS = Path(__file__).with_name("link_weights.json")
DATA = Path(__file__).resolve().parents[2] / "data"
MAX_COLS = 8
EMBED_MODEL, RERANK_MODEL = "BAAI/bge-small-en-v1.5", "BAAI/bge-reranker-base"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
STOP = set("the a an of in on for to by is are was were be do does did we our us you your i me my what which who how many much "
           "and or with from at as it its this that there their show list give tell get all any each per".split())


# ---------------------------------------------------------------------------------------------------- time terms
def _add_months(d: date, n: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + n, 12)
    return date(y, m + 1, 1)


def _span(start: date, months: int) -> tuple[date, date]:
    return start, _add_months(start, months) - timedelta(1)


def _fy_start(d: date) -> date:
    return date(d.year if d.month >= 4 else d.year - 1, 4, 1)


MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_N = {"this": 0, "last": -1}
# (regex, fn(today, match) -> (start, end)). Fiscal year starts April 1; FY2026 = 2026-04-01..2027-03-31; fiscal Q1 = Apr-Jun.
# Fiscal quarters line up with calendar quarters, so "last quarter" is the same dates either way.
TIME_RULES = [
    (r"fiscal q([1-4])(?: of| in)? fy ?(\d{4})", lambda t, m: _span(_add_months(date(int(m[2]), 4, 1), 3 * (int(m[1]) - 1)), 3)),
    (r"fy ?(\d{4}) ?q([1-4])", lambda t, m: _span(_add_months(date(int(m[1]), 4, 1), 3 * (int(m[2]) - 1)), 3)),
    (r"fy ?(\d{4})", lambda t, m: _span(date(int(m[1]), 4, 1), 12)),
    (r"(this|last) fiscal year", lambda t, m: _span(_add_months(_fy_start(t), 12 * _N[m[1]]), 12)),
    (r"(this|last) quarter", lambda t, m: _span(_add_months(date(t.year, 3 * ((t.month - 1) // 3) + 1, 1), 3 * _N[m[1]]), 3)),
    (r"(this|last) month", lambda t, m: _span(_add_months(t.replace(day=1), _N[m[1]]), 1)),
    (r"(this|last) year", lambda t, m: _span(date(t.year + _N[m[1]], 1, 1), 12)),
    (r"(this|last) week", lambda t, m: (t - timedelta(t.weekday() - 7 * _N[m[1]]), t - timedelta(t.weekday() - 7 * _N[m[1]]) + timedelta(6))),
    (r"(?:the )?(?:past|last) (\d+) days?", lambda t, m: (t - timedelta(int(m[1]) - 1), t)),
    (r"(?:the )?(?:past|last) (\d+) weeks?", lambda t, m: (t - timedelta(7 * int(m[1]) - 1), t)),
    (r"(?:the )?(?:past|last) (\d+) months?", lambda t, m: (t - timedelta(30 * int(m[1]) - 1), t)),  # ponytail: month = 30 days
    (r"year to date|ytd", lambda t, m: (date(t.year, 1, 1), t)),
    (r"today", lambda t, m: (t, t)),
    (r"yesterday", lambda t, m: (t - timedelta(1), t - timedelta(1))),
    (r"(" + "|".join(MONTHS) + r") (\d{4})", lambda t, m: _span(date(int(m[2]), MONTHS[m[1]], 1), 1)),
]
TIME_RULES = [(re.compile(p), f) for p, f in TIME_RULES]


def resolve_time(term: str, today: date) -> tuple[date, date]:
    """Inclusive (start, end) dates of a business time word like 'last quarter' or 'FY2026'. ValueError if unknown."""
    term = " ".join(term.lower().split())
    for pat, fn in TIME_RULES:
        if m := pat.fullmatch(term):
            return fn(today, m)
    raise ValueError(f"unknown time term: {term!r}")


# ---------------------------------------------------------------------------------------------------- semantic layer
def metric_sql(m: dict, today: date = TODAY) -> str:
    """The metric as one runnable SELECT (no date range). tests/test_catalog.py runs every one on the live databases."""
    sql = f"SELECT {m['formula']} FROM {m['from']}" + (f" WHERE {m['where']}" if m.get("where") else "")
    return sql.replace("{d30}", str(today - timedelta(30)))


def _metric_definition(m: dict, today: date) -> str:
    return (f"{m['description']} SQL: {metric_sql(m, today)}"
            + (f" (filter a date range on {m['time_column']})" if m.get("time_column") else "")
            + f". Engine: {m['engine']}. Allowed grain: {', '.join(m['grain'])}. Owner: {m['owner']}.")


def _words(text: str) -> list[str]:
    return [re.sub(r"(?<=.{3})(ies|es|s)$", lambda m: "y" if m[1] == "ies" else "", w) for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in STOP]


def _synonym_re(words: list[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b", re.I)


@functools.lru_cache(maxsize=1)
def _models():
    """Load once. Local cache first, so tests run offline after the first download; download only if missing."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    try:
        return (SentenceTransformer(EMBED_MODEL, device="cpu", local_files_only=True),
                CrossEncoder(RERANK_MODEL, device="cpu", local_files_only=True))
    except OSError:
        return SentenceTransformer(EMBED_MODEL, device="cpu"), CrossEncoder(RERANK_MODEL, device="cpu")


@functools.lru_cache(maxsize=2)
def _encode(model, questions: tuple[str, ...]) -> np.ndarray:
    """Memory embeddings, once per process (about 10 s for 4,000 questions on CPU)."""
    return model.encode(list(questions), normalize_embeddings=True, batch_size=64)


def _load_model(path: Path) -> dict:
    return {k: np.array(v) if k in ("mean", "std", "w") else v for k, v in json.loads(path.read_text()).items()}


def _singular(name: str) -> set[str]:
    return {name[:-1], name[:-2]} | ({name[:-3] + "y"} if name.endswith("ies") else set())


class Linker:
    def __init__(self, catalog: list[Table], semantic: dict, exemplars: list[Exemplar] | None = None, today: date = TODAY):
        from rank_bm25 import BM25Okapi

        self.tables, self.semantic, self.today = {t.name: t for t in catalog}, semantic, today
        self.names = list(self.tables)
        self.emb, self.rerank = _models()
        self.docs = [f"{t.name.replace('_', ' ')}. {t.description} Columns: {', '.join(c.name for c in t.columns)}." for t in catalog]
        lex = [d + " " + " ".join(s for c in t.columns for s in c.samples) for d, t in zip(self.docs, catalog)]
        self.bm25 = BM25Okapi([_words(d) for d in lex])
        self.doc_emb = self.emb.encode(self.docs, normalize_embeddings=True)
        self.col_keys = [(t.name, c.name) for t in catalog for c in t.columns]
        col_text = [f"{t.name.replace('_', ' ')} {c.name.replace('_', ' ')}: {c.description} {' '.join(c.samples)}" for t in catalog for c in t.columns]
        self.col_emb = self.emb.encode(col_text, normalize_embeddings=True)
        self.col_words = [set(_words(x)) for x in col_text]
        self.col_bm25 = BM25Okapi([_words(x) for x in col_text])
        self.table_cols = [[i for i, (t, _) in enumerate(self.col_keys) if t == n] for n in self.names]
        self.engine = np.array([t.engine for t in catalog])
        # words a table can explain: its name, column names, sample values, and (synonyms) in its description
        self.vocab = {t.name: {w for c in t.columns for w in _words(c.name.replace("_", " ")) if w not in GENERIC}
                      | {w for c in t.columns for s in c.samples if len(s) >= 3 for w in _words(s.replace("_", " "))}
                      | set(_words(t.name.replace("_", " ")))
                      | {w for alias in re.findall(r"\(([^)]*)\)", t.description) for w in _words(alias)} for t in catalog}
        self.model = _load_model(WEIGHTS) if WEIGHTS.exists() else None
        self.set_memory(self.model.get("memory", []) if self.model else [])
        self.exemplars = exemplars or []
        self.ex_emb = self.emb.encode([e.question for e in self.exemplars], normalize_embeddings=True) if self.exemplars else None
        self.metric_re = {n: _synonym_re(m["synonyms"]) for n, m in semantic["metrics"].items()}
        self.term_re = {n: _synonym_re(t["synonyms"]) for n, t in semantic["terms"].items()}

    # -- helpers -----------------------------------------------------------------------------------------------
    def set_memory(self, memory: list) -> None:
        """Labelled questions [(question, [tables])] that vote for tables (nearest neighbours)."""
        self.mem_y = np.array([[n in t for n in self.names] for _, t in memory], float).reshape(len(memory), len(self.names))
        self.mem_emb = _encode(self.emb, tuple(q for q, _ in memory)) if memory else np.zeros((0, 384))

    def _vote(self, qe: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """Similarity-weighted share of the KNN nearest memory questions that use each table; and the best cosine."""
        s = self.mem_emb @ qe
        if mask is not None:
            s = np.where(mask, s, -1.0)
        if len(s) == 0 or s.max() <= -1:
            return np.zeros(len(self.names)), 0.0
        top = np.argsort(-s, kind="stable")[:KNN]
        w = np.exp((s[top] - s[top].max()) / KNN_TEMP)
        return (w @ self.mem_y[top]) / w.sum(), float(s[top].max())

    @staticmethod
    def _query(question: str, history: list[str]) -> str:
        """A short follow-up ('and for last quarter?') inherits the earlier question."""
        follow = len(question.split()) <= 5 or re.match(r"(and|also|what about|how about|same|now|then|those|them|what if)\b", question.lower())
        return " ".join(history[-2:] + [question]) if history and follow else question

    @staticmethod
    def _strip_time(q: str) -> str:
        """Time words ('last quarter', 'FY2026') are resolved to dates, not searched: they would pull in dim_date."""
        for pat, _ in TIME_RULES:
            q = pat.sub(" ", q.lower())
        return " ".join(q.split())

    def _semantic(self, q: str):
        """Matched metrics, terms and time words -> (definitions, forced table names, columns the formulas name)."""
        defs, forced, cols = {}, [], set()
        for n, m in self.semantic["metrics"].items():
            if self.metric_re[n].search(q):
                defs[n] = _metric_definition(m, self.today)
                forced += m["tables"]
                cols |= set(re.findall(r"\b([a-z_]+\.[a-z_]+)\b", metric_sql(m, self.today) + " " + m.get("time_column", "")))
        for n, t in self.semantic["terms"].items():
            if self.term_re[n].search(q):
                defs[n] = " ".join(t["definition"].split())
                forced += t["tables"] if t.get("force") else []
                cols |= set(re.findall(r"\b([a-z_]+\.[a-z_]+)\b", t["definition"]))
        for pat, fn in TIME_RULES:
            if m := pat.search(q.lower()):
                s, e = fn(self.today, m)
                defs.setdefault(m[0], f"{s} to {e} (inclusive)")
        return defs, list(dict.fromkeys(forced)), {tuple(c.split(".")) for c in cols if c.split(".")[0] in self.tables}

    def _features(self, q: str) -> dict:
        """Five table-level signals: table BM25, table dense, best-column BM25, best-column dense, cross encoder.
        BM25/dense/RRF run on every table; the cross encoder reranks only the RRF top RERANK_TOP (the rest get the lowest score)."""
        w = _words(q)
        qe = self.emb.encode(QUERY_PREFIX + q, normalize_embeddings=True)
        col_bm, col_dense = self.col_bm25.get_scores(w), self.col_emb @ qe
        f = {"bm": self.bm25.get_scores(w), "dense": self.doc_emb @ qe,
             "cbm": np.array([col_bm[ix].max() for ix in self.table_cols]),
             "cdense": np.array([col_dense[ix].max() for ix in self.table_cols])}
        rrf = np.zeros(len(self.names))
        for s in f.values():
            for rank, i in enumerate(np.argsort(-s, kind="stable")):
                rrf[i] += 1 / (RRF_K + rank + 1)
        top = [int(i) for i in np.argsort(-rrf, kind="stable")[:RERANK_TOP]]
        p = np.clip(self.rerank.predict([(q, self.docs[i]) for i in top], convert_to_numpy=True), 1e-6, 1 - 1e-6)
        rr = np.full(len(self.names), np.log(p / (1 - p)).min())
        rr[top] = np.log(p / (1 - p))
        f["rr"] = rr
        return f

    def features(self) -> list[str]:
        return BASE_FEATURES + [f"is_{n}" for n in self.names]  # is_<table>: a learned per-table prior

    def _matrix(self, f: dict, forced: list[str], question: str, q: str, vote: np.ndarray, sim: float) -> tuple[np.ndarray, np.ndarray]:
        """One row of features() per table (plus a mask: tables the freshness rule rules out are not eligible)."""
        z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
        Z = {k: z(f[k]) for k in SIGNALS}
        blend = sum(Z.values()) / len(Z)
        elig = np.array([not (freshness_side(question) == "live" and self.tables[n].freshness == "daily" and n not in forced) for n in self.names])
        order = np.argsort(-np.where(elig, blend, -1e9), kind="stable")
        rank = np.empty(len(order))
        rank[order] = np.arange(len(order))
        top_engine = self.tables[self.names[order[0]]].engine
        qw = set(_words(q))
        top_vocab = self.vocab[self.names[order[0]]] & qw
        rows = []
        for i, n in enumerate(self.names):
            t = self.tables[n]
            col_hits = len({w for c in t.columns for w in _words(c.name.replace("_", " ")) if w not in GENERIC} & qw)
            sample_hits = len({s for c in t.columns for s in c.samples if len(s) >= 3 and (sw := set(_words(s.replace("_", " ")))) and sw <= qw})
            new = len((self.vocab[n] & qw) - top_vocab)  # words the best table cannot explain but this one can
            same = float(t.engine == top_engine)
            rows.append([*(Z[k][i] for k in SIGNALS), blend[i] - blend[order[0]], 1 / (1 + rank[i]), float(n in forced),
                         same, col_hits, sample_hits, float(set(_words(n.replace("_", " "))) <= qw), new, new * (1 - same),
                         vote[i], vote[i] * sim, sim])
        return np.hstack([np.array(rows), np.eye(len(self.names))]), elig

    def _select(self, X: np.ndarray, elig: np.ndarray, forced: list[str], question: str, model: dict | None = None) -> list[str]:
        """Learned table scorer (see fit()). The best table fixes the engine; another engine joins only when one of its
        tables has p >= theta_engine, or p >= theta_cover and it explains a question word (column, sample value, alias)
        that no kept table explains, e.g. 'country' for invoices -> organizations (engine pruning). Keep tables with
        p >= theta on the chosen engines."""
        m = model or self.model
        p = np.where(elig, 1 / (1 + np.exp(-(((X - m["mean"]) / m["std"]) @ m["w"] + m["b"]))), 0.0)
        p[[self.names.index(t) for t in forced]] = 2.0  # semantic layer names it: keep it, ahead of the rest
        order = [int(j) for j in np.argsort(-p, kind="stable")]
        engines = {self.engine[order[0]]} | {self.engine[j] for j in order if p[j] >= m["theta_engine"]}
        keep = [self.names[j] for j in order if p[j] >= m["theta"] and self.engine[j] in engines] or [self.names[order[0]]]
        qw = set(_words(self._strip_time(question)))
        covered = set().union(*(self.vocab[t] & qw for t in keep))
        for j in order:
            if p[j] >= m["theta_cover"] and self.engine[j] not in engines and (new := (self.vocab[self.names[j]] & qw) - covered):
                keep.append(self.names[j])
                covered |= new
        # live/warehouse twins (spec 6.3 rule 2): the freshness rule picks the copy, unless a metric pinned one
        side = freshness_side(question)
        for live, wh in TWINS.items():
            if side and live in keep and wh in keep and live not in forced and wh not in forced:
                keep.remove(wh if side == "live" else live)
        return keep[:MAX_TABLES]

    def _oos(self, f: dict, forced: list[str], sim: float) -> bool:
        """Out of scope: no word in common with the catalog, or the nearest training question and the best column are far."""
        if forced:
            return False
        return (f["bm"].max() == 0 and f["cbm"].max() == 0) or sim + f["cdense"].max() < OOS_SUM

    def _pick_columns(self, tables: list[str], q: str, must: set[tuple[str, str]]) -> dict[str, set[str]]:
        qe = self.emb.encode(QUERY_PREFIX + q, normalize_embeddings=True)
        sim = self.col_emb @ qe
        qw, ql = set(_words(q)), q.lower()
        out: dict[str, set[str]] = {}
        for tname in tables:
            idx = [i for i, (t, _) in enumerate(self.col_keys) if t == tname]
            if len(idx) <= MAX_COLS:
                out[tname] = {self.col_keys[i][1] for i in idx}
                continue

            def score(i):
                t, c = self.col_keys[i]
                col = next(x for x in self.tables[t].columns if x.name == c)
                hit = any(len(s) >= 3 and re.search(rf"\b{re.escape(s.lower())}\b", ql) for s in col.samples)
                return sim[i] + 0.05 * len(qw & self.col_words[i]) + (0.3 if hit else 0) + (1 if (t, c) in must else 0)

            out[tname] = {self.col_keys[i][1] for i in sorted(idx, key=score, reverse=True)[:MAX_COLS]}
        for a in tables:  # join keys between two linked tables stay
            for b in tables:
                if a == b:
                    continue
                for s in _singular(b):
                    if f"{s}_id" in {c.name for c in self.tables[a].columns}:
                        out[a].add(f"{s}_id"), out[b].add("id")
                shared = {c.name for c in self.tables[a].columns} & {c.name for c in self.tables[b].columns}
                for k in shared & {"organization_id", "user_id", "test_id", "attempt_id"}:
                    out[a].add(k), out[b].add(k)
        return out

    def _tables(self, q: str, question: str, forced: list[str]) -> list[str]:
        f = self._features(self._strip_time(q))
        vote, sim = self._vote(self.emb.encode(q, normalize_embeddings=True))
        if self._oos(f, forced, sim):
            return []
        return self._select(*self._matrix(f, forced, question, self._strip_time(q), vote, sim), forced, question)

    # -- public ------------------------------------------------------------------------------------------------
    def link(self, question: str, history: list[str] | None = None) -> SchemaSlice:
        q = self._query(question, history or [])
        defs, forced, must = self._semantic(q)
        names = self._tables(q, question, forced)
        cols = self._pick_columns(names, q, must)
        tables = [Table(**{**self.tables[n].model_dump(), "columns": [c for c in self.tables[n].columns if c.name in cols[n]]})
                  for n in self.names if n in names]  # catalog order: stable prompts
        shots: list[Exemplar] = []
        if self.exemplars:
            sims = self.ex_emb @ self.emb.encode(QUERY_PREFIX + q, normalize_embeddings=True)
            shots = [self.exemplars[i] for i in np.argsort(-sims, kind="stable")[:3]]
        return SchemaSlice(tables=tables, definitions=defs, exemplars=shots)


# ---------------------------------------------------------------------------------------------------- fitting
def _fit_lr(X: np.ndarray, y: np.ndarray, l2: float = 0.05, pos_w: float = 2.0, steps: int = 3000, lr: float = 0.5):
    """Plain L2 logistic regression by gradient descent (positives weigh more: a missed table costs more than an extra one)."""
    w, b, sw = np.zeros(X.shape[1]), 0.0, np.where(y > 0, pos_w, 1.0)
    for _ in range(steps):
        g = sw * (1 / (1 + np.exp(-(X @ w + b))) - y)
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b


def answerable(path: Path) -> list[dict]:
    """EduTest records with gold tables (abstentions and public-schema records left out)."""
    return [r for r in map(json.loads, filter(str.strip, Path(path).read_text().splitlines()))
            if not r.get("should_abstain") and r.get("tables") and r.get("source") != "public"]


def score_slices(L: "Linker", items: list[dict], model: dict, rows: list) -> dict:
    """Table recall (macro), share with all gold tables found, mean slice size, route accuracy."""
    from querypal.catalog.route import route

    rec = found = size = ok = 0
    for r, (oos, forced, X, elig) in zip(items, rows):
        names = [] if oos else L._select(X, elig, forced, r["question"], model)
        g = set(r["tables"])
        rec, found, size = rec + len(g & set(names)) / len(g), found + (g <= set(names)), size + len(names)
        ok += route(SchemaSlice(tables=[L.tables[t] for t in names]), r["question"]) == r["engine"]
    n = max(len(items), 1)
    return {"recall": rec / n, "all": found / n, "size": size / n, "route": ok / n}


def link_rows(L: "Linker", items: list[dict], sig) -> list:
    """(out of scope?, forced tables, feature matrix, eligible mask) per item, voting with the whole memory."""
    rows = []
    for r in items:
        q = r["question"]
        f, forced = sig(q), L._semantic(q)[1]
        vote, sim = L._vote(L.emb.encode(q, normalize_embeddings=True))
        rows.append((L._oos(f, forced, sim), forced, *L._matrix(f, forced, q, L._strip_time(q), vote, sim)))
    return rows


def fit(train: Path = DATA / "train.jsonl", val: Path | None = None, out: Path = WEIGHTS, signals: dict | None = None) -> dict:
    """Fit the table scorer on `train` only and write `out`. The memory is every training question with its gold tables.
    Each training row votes with its neighbours minus itself; for half the rows (fixed seed) also minus its own template
    family, so the scorer learns how far to trust the vote for a phrasing it has never seen. `val` (optional) picks the
    thresholds; without it the defaults below are kept. `signals` (question -> Linker._features output) is an optional
    cache: the cross encoder makes a full refit slow."""
    import yaml

    from querypal.catalog.profile import load_catalog

    L = Linker(load_catalog(), yaml.safe_load(Path(__file__).with_name("semantic.yaml").read_text()))
    sig = lambda q: signals[q] if signals and q in signals else L._features(L._strip_time(q))
    items = list({r["question"]: r for r in answerable(train)}.values())
    L.set_memory([(r["question"], r["tables"]) for r in items])
    fam = np.array([r.get("template_family", "") for r in items])
    own_family_hidden = np.random.default_rng(0).random(len(items)) < 0.5
    X, y = [], []
    for i, r in enumerate(items):
        mask = np.ones(len(items), bool)
        mask[i] = False
        if own_family_hidden[i]:
            mask &= fam != fam[i]
        vote, sim = L._vote(L.mem_emb[i], mask)
        q = r["question"]
        X.append(L._matrix(sig(q), L._semantic(q)[1], q, L._strip_time(q), vote, sim)[0])
        y.append([n in r["tables"] for n in L.names])
    X, y = np.vstack(X), np.concatenate(y).astype(float)
    mean, std = X.mean(0), X.std(0) + 1e-9
    w, b = _fit_lr((X - mean) / std, y)
    model = {"features": L.features(), "mean": mean, "std": std, "w": w, "b": float(b), "theta": 0.3, "theta_engine": 0.85,
             "theta_cover": 0.3}
    if val:
        vitems = answerable(val)
        rows = link_rows(L, vitems, sig)
        # most items fully linked and routed right, slices of at most 3 tables on average; ties -> smaller slices
        grid = [{"theta": t, "theta_engine": te, "theta_cover": tc} for t in np.arange(0.1, 0.61, 0.05)
                for te in np.arange(0.5, 1.0, 0.05) for tc in [*np.arange(0.1, 0.61, 0.1), 2.0]]  # 2.0 = rule off
        scored = [(score_slices(L, vitems, {**model, **g}, rows), g) for g in grid]
        s, g = max((x for x in scored if x[0]["size"] <= 3), key=lambda x: (round(x[0]["all"] + x[0]["route"], 3), -x[0]["size"]))
        model.update(g)
        print(f"val: recall {s['recall']:.3f}, all found {s['all']:.3f}, {s['size']:.2f} tables, route {s['route']:.3f}; "
              + ", ".join(f"{k} {v:.2f}" for k, v in g.items()))
    model = {k: v.tolist() if isinstance(v, np.ndarray) else float(v) if isinstance(v, np.floating) else v for k, v in model.items()}
    model["memory"] = [[r["question"], sorted(r["tables"])] for r in items]
    Path(out).write_text(json.dumps(model) + "\n")
    return model


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Refit the table scorer (link_weights.json) from the training data.")
    ap.add_argument("--refit", action="store_true", help="fit on --train, pick thresholds on --val, write --out")
    ap.add_argument("--train", type=Path, default=DATA / "train.jsonl", help="training records (default: data/train.jsonl)")
    ap.add_argument("--val", type=Path, default=DATA / "val.jsonl", help="threshold selection records (default: data/val.jsonl)")
    ap.add_argument("--out", type=Path, default=WEIGHTS, help="weights file (default: querypal/catalog/link_weights.json)")
    a = ap.parse_args()
    if not a.refit:
        ap.error("nothing to do: pass --refit")
    fit(a.train, a.val if a.val.exists() else None, a.out)


