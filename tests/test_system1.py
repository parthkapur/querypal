import json
import random

import numpy as np
import pytest

from querypal.contracts import Column, Decisions, SchemaSlice, Table
from querypal.train.system1 import (
    HEADS,
    Decider,
    HeuristicDecider,
    calibrate,
    ece,
    split_by_family,
    train_system1,
)


def _slice(engines, definitions=None):
    return SchemaSlice(
        tables=[Table(name=f"t{i}", engine=e, columns=[Column(name="id", type="int")]) for i, e in enumerate(engines)],
        definitions=definitions or {},
    )


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def test_ece_perfect():
    rng = np.random.default_rng(0)
    n = 20000
    conf = rng.uniform(0.5, 1.0, n)
    right = rng.random(n) < conf
    probs = np.stack([conf, 1 - conf], axis=1)
    labels = np.where(right, 0, 1)
    assert ece(probs, labels) < 0.02


def test_calibrate_reduces_ece():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(5000, 3)) * 2
    p = _softmax(z)
    labels = np.array([rng.choice(3, p=row) for row in p])
    over = z * 3  # overconfident
    t = calibrate(over, labels)
    assert t > 1.5
    assert ece(_softmax(over / t), labels) < ece(_softmax(over), labels)


def test_heads_sum_to_one():
    for engines in ([], ["mysql"], ["mysql", "postgres"], ["redshift"] * 5):
        d = HeuristicDecider().decide("top customers per region", _slice(engines))
        for head in HEADS:
            assert sum(getattr(d, head).values()) == pytest.approx(1.0)


def test_heuristic_decider_types():
    d = Decider(None).decide("how many users", _slice(["mysql"]))
    assert isinstance(d, Decisions)
    assert max(d.engine, key=d.engine.get) == "mysql" and d.engine["mysql"] == pytest.approx(0.9)
    assert d.action["answer"] == pytest.approx(0.8)
    assert max(d.difficulty, key=d.difficulty.get) == "easy"
    assert d.ambiguity["clear"] == pytest.approx(0.9)
    mixed = Decider().decide("x", _slice(["mysql", "postgres"]))
    assert mixed.engine["cross_engine"] == pytest.approx(0.9)
    assert Decider().decide("x", _slice([])).action["abstain"] == pytest.approx(0.9)
    assert max(Decider().decide("x", _slice(["mysql"] * 4)).difficulty.items(), key=lambda kv: kv[1])[0] == "hard"
    assert max(Decider().decide("x", _slice(["mysql"] * 2)).difficulty.items(), key=lambda kv: kv[1])[0] == "medium"


def test_heuristic_ambiguity_uses_definitions():
    q = "who are our top active customers"
    assert Decider().decide(q, _slice(["mysql"])).ambiguity["ambiguous"] == pytest.approx(0.6)
    defined = _slice(["mysql"], {"top": "by revenue", "active": "login in 30 days"})
    assert Decider().decide(q, defined).ambiguity["clear"] == pytest.approx(0.9)


def _records(n=40, families=10):
    rng = random.Random(0)
    out = []
    for i in range(n):
        engines = rng.choice([["mysql"], ["postgres"], ["redshift"], ["mysql", "postgres"]])
        out.append(
            {
                "id": f"r{i}",
                "question": f"question number {i} about students",
                "engine": "cross_engine" if len(engines) > 1 else engines[0],
                "dialect": engines[0],
                "sql": "SELECT 1",
                "interpretation": "x",
                "slice": _slice(engines).model_dump(),
                "difficulty": rng.choice(["easy", "medium", "hard"]),
                "should_abstain": i % 7 == 0,
                "template_family": f"fam{i % families}",
                "tables": ["t0"],
                "ambiguous": i % 5 == 0,
                "clarify": i % 11 == 0,
            }
        )
    return out


def test_split_by_family_no_overlap():
    rest, held = split_by_family(_records(), 0.15)
    fr, fh = {r["template_family"] for r in rest}, {r["template_family"] for r in held}
    assert fh and fr and not (fr & fh)
    assert len(rest) + len(held) == 40


def test_train_tiny_cpu_roundtrip(tmp_path):
    data = tmp_path / "pairs.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in _records()))
    out = tmp_path / "s1"
    res = train_system1(str(data), str(out), tiny=True, max_steps=2, batch_size=8, max_length=512)
    for head in HEADS:
        assert 0.0 <= res[head]["accuracy"] <= 1.0
        assert 0.0 <= res[head]["ece"] <= 1.0
        assert res[head]["temperature"] > 0
    assert res["steps"] == 2
    for name in ("adapter", "heads.pt", "meta.json"):
        assert (out / name).exists()
    meta = json.loads((out / "meta.json").read_text())
    assert set(meta["temperatures"]) == set(HEADS)

    d = Decider(str(out)).decide("how many students enrolled", _slice(["mysql"]))
    assert isinstance(d, Decisions)
    for head in HEADS:
        assert sum(getattr(d, head).values()) == pytest.approx(1.0, abs=1e-5)
    assert set(d.engine) == {"mysql", "postgres", "redshift", "cross_engine"}
    assert set(d.action) == {"answer", "clarify", "abstain"}
