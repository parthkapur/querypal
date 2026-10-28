"""Schema linking (spec 6.2): question -> SchemaSlice (at most 8 tables).

Signals per table: BM25 and dense (bge-small) over table documents and over column documents, and a cross encoder
(bge-reranker-base) on the top 12 of their Reciprocal Rank Fusion (k=60). A small logistic regression (link_weights.json,
fitted by `python -m querypal.catalog.link`) turns the signals plus word-coverage features into one probability per table.
Tables named by the semantic layer are always kept; the live/warehouse twin rule (route.py) picks the copy of a duplicated
table. Then column pruning. Also resolves business time words (resolve_time).
"""
import calendar
import functools
import itertools
import json
import re
from pathlib import Path
from datetime import date, timedelta

import numpy as np

from querypal.contracts import Exemplar, SchemaSlice, Table
from querypal.catalog.route import TWINS, freshness_side

TODAY = date(2026, 10, 28)  # the demo "today" (data ends here)
MAX_TABLES, RERANK_TOP, RRF_K = 8, 12, 60
# Selection knobs, chosen on the dev items whose index is not a multiple of 3 (see tests/test_catalog.py HOLDOUT).
SIGNALS = ["bm", "dense", "cbm", "cdense", "rr"]
FEATURES = SIGNALS + ["blend_gap", "rank", "forced", "same_engine", "col_hits", "sample_hits", "name_hit", "new_cover", "new_cover_other_engine"]
GENERIC = {"id", "name", "created", "date", "key", "type"}  # column-name words that say nothing about the topic
FLOOR = {"dense": 0.54, "rr": -5.5}  # below both: no table resembles the question
WEIGHTS = Path(__file__).with_name("link_weights.json")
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
        self.model = {k: np.array(v) if isinstance(v, list) else v for k, v in json.loads(WEIGHTS.read_text()).items()} if WEIGHTS.exists() else None
        self.exemplars = exemplars or []
        self.ex_emb = self.emb.encode([e.question for e in self.exemplars], normalize_embeddings=True) if self.exemplars else None
        self.metric_re = {n: _synonym_re(m["synonyms"]) for n, m in semantic["metrics"].items()}
        self.term_re = {n: _synonym_re(t["synonyms"]) for n, t in semantic["terms"].items()}

    # -- helpers -----------------------------------------------------------------------------------------------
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

    def _matrix(self, f: dict, forced: list[str], question: str, q: str) -> tuple[np.ndarray, np.ndarray]:
        """One row of FEATURES per table (plus a mask: tables the freshness rule rules out are not eligible)."""
        z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
        Z = {k: z(f[k]) for k in SIGNALS}
        blend = sum(Z.values()) / len(Z)
        elig = np.array([not (freshness_side(question) == "live" and self.tables[n].freshness == "daily" and n not in forced) for n in self.names])
        order = np.argsort(-np.where(elig, blend, -1e9), kind="stable")
        rank = np.empty(len(order))
        rank[order] = np.arange(len(order))
        top_engine = self.tables[self.names[order[0]]].engine
        qw = set(_words(q))
        def vocab(t: Table) -> set[str]:  # question words this table can explain by its own name, column names, sample values
            return ({w for c in t.columns for w in _words(c.name.replace("_", " ")) if w not in GENERIC}
                    | {w for c in t.columns for s in c.samples if len(s) >= 3 for w in _words(s.replace("_", " "))}
                    | set(_words(t.name.replace("_", " ")))
                    | {w for alias in re.findall(r"\(([^)]*)\)", t.description) for w in _words(alias)}) & qw  # (synonyms) in the description

        top_vocab = vocab(self.tables[self.names[order[0]]])
        rows = []
        for i, n in enumerate(self.names):
            t = self.tables[n]
            col_hits = len({w for c in t.columns for w in _words(c.name.replace("_", " ")) if w not in GENERIC} & qw)
            sample_hits = len({s for c in t.columns for s in c.samples if len(s) >= 3 and (sw := set(_words(s.replace("_", " ")))) and sw <= qw})
            new = len(vocab(t) - top_vocab)  # words the best table cannot explain but this one can
            same = float(t.engine == top_engine)
            rows.append([*(Z[k][i] for k in SIGNALS), blend[i] - blend[order[0]], 1 / (1 + rank[i]), float(n in forced),
                         same, col_hits, sample_hits, float(set(_words(n.replace("_", " "))) <= qw), new, new * (1 - same)])
        return np.array(rows), elig

    def _select(self, X: np.ndarray, elig: np.ndarray, forced: list[str], question: str, model: dict | None = None) -> list[str]:
        """Learned table scorer (logistic regression on the signals, see fit()); keep tables with p >= theta, best one always."""
        m = model or self.model
        p = 1 / (1 + np.exp(-(((X - m["mean"]) / m["std"]) @ m["w"] + m["b"])))
        p = np.where(elig, p, 0.0)
        order = [int(j) for j in np.argsort(-p, kind="stable")]
        # core: confident tables, they decide the engine; extras: weaker matches, only on engines the core already uses,
        # so a distractor can never change the route
        tc = max(m["theta_core"], m["theta_forced"]) if forced else m["theta_core"]  # a named metric already says where the data lives
        core = [self.names[j] for j in order if p[j] >= tc] or [self.names[order[0]]]
        engines = {self.tables[t].engine for t in core + forced}
        keep = core + [self.names[j] for j in order if p[j] >= m["theta"] and self.tables[self.names[j]].engine in engines]
        score = {self.names[j]: p[j] for j in order}
        for t in forced:  # semantic layer names it: keep it, ahead of the rest
            score[t] = 2.0
            keep = list(dict.fromkeys(keep + [t]))
        # live/warehouse twins (spec 6.3 rule 2): the freshness rule picks the copy, unless a metric pinned one
        side = freshness_side(question)
        for live, wh in TWINS.items():
            if side and (live in keep or wh in keep) and live not in forced and wh not in forced:
                keep = [t for t in keep if t not in (live, wh)] + [live if side == "live" else wh]
                score[keep[-1]] = max(score[live], score[wh])
        return sorted(keep, key=lambda t: -score[t])[:MAX_TABLES]

    def _oos(self, f: dict, forced: list[str]) -> bool:
        """Out of scope: no word in common with the catalog, or raw cosine and cross-encoder logit both low."""
        if forced:
            return False
        return (f["bm"].max() == 0 and f["cbm"].max() == 0) or (f["dense"].max() < FLOOR["dense"] and f["rr"].max() < FLOOR["rr"])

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
        if self._oos(f, forced):
            return []
        return self._select(*self._matrix(f, forced, question, self._strip_time(q)), forced, question)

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


def fit(holdout_every: int = 3, target_recall: float = 0.975, folds: int = 5, out: Path = WEIGHTS) -> dict:
    """Fit the table scorer on the dev items whose index is NOT a multiple of `holdout_every` (those stay unseen), pick the
    keep-threshold by cross-validation (largest theta with recall >= target), write link_weights.json.
    Run: python -m querypal.catalog.link"""
    import yaml

    from querypal.catalog.profile import load_catalog

    here = Path(__file__).parent
    L = Linker(load_catalog(), yaml.safe_load((here / "semantic.yaml").read_text()))
    dev = [json.loads(x) for x in (here / "dev_link.jsonl").read_text().splitlines() if x.strip()]
    items = []
    for i, d in enumerate(dev):
        if d["tables"] and i % holdout_every:
            q = d["question"]
            _, forced, _ = L._semantic(q)
            sq = L._strip_time(q)
            X, elig = L._matrix(L._features(sq), forced, q, sq)
            items.append((d, forced, X, elig, np.array([n in d["tables"] for n in L.names], float)))
    X, y = np.vstack([it[2] for it in items]), np.concatenate([it[4] for it in items])
    mean, std = X.mean(0), X.std(0) + 1e-9
    fit_w = lambda idx: _fit_lr((np.vstack([items[i][2] for i in idx]) - mean) / std, np.concatenate([items[i][4] for i in idx]))
    fold_of = np.arange(len(items)) % folds
    models = {f: fit_w([i for i in range(len(items)) if fold_of[i] != f]) for f in range(folds)}
    from querypal.catalog.route import route

    best = None  # (route accuracy, -tables, theta_core, theta)
    preds = [(items[i], models[fold_of[i]]) for i in range(len(items))]
    for tc, tf in itertools.product(np.arange(0.9, 0.05, -0.05), [0.7, 0.9, 1.01]):
        for theta in np.arange(0.5, 0.01, -0.02):
            if theta > tc:
                continue
            rec, ok, n = [], 0, 0
            for (d, forced, Xi, elig, _), (w, b) in preds:
                names = L._select(Xi, elig, forced, d["question"], {"mean": mean, "std": std, "w": w, "b": b, "theta": theta, "theta_core": tc, "theta_forced": tf})
                rec.append(len(set(names) & set(d["tables"])) / len(d["tables"]))
                ok += route(SchemaSlice(tables=[L.tables[t] for t in names]), d["question"]) == d["engine"]
                n += len(names)
            if np.mean(rec) >= target_recall and (best is None or (ok, -n) > best[:2]):
                best = (ok, -n, float(tc), float(theta), float(np.mean(rec)), float(tf))
    print(f"cross-validated: recall {best[4]:.3f}, route {best[0]}/{len(items)}, {-best[1] / len(items):.1f} tables per question, theta_core {best[2]:.2f}, theta_forced {best[5]:.2f}, theta {best[3]:.2f}")
    w, b = fit_w(range(len(items)))
    model = {"features": FEATURES, "mean": mean.tolist(), "std": std.tolist(), "w": w.tolist(), "b": b, "theta": best[3], "theta_core": best[2], "theta_forced": best[5]}
    out.write_text(json.dumps(model, indent=1) + "\n")
    return model


if __name__ == "__main__":
    fit()
