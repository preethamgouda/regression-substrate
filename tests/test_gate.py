"""Core contract tests for the offline gate. Run: pytest"""
import numpy as np
import pytest
from regression_substrate import gate, load_from_jsonl, Judge, assemble_records


def _make(n, da, db, k=3, seed=0):
    rng = np.random.default_rng(seed)
    a = [np.clip(rng.normal(da, 0.04, k), 0, 1) for _ in range(n)]
    b = [np.clip(rng.normal(db, 0.04, k), 0, 1) for _ in range(n)]
    return a, b, np.zeros(n, int)


def test_judge_inadmissible_short_circuits():
    a, b, c = _make(40, 0.6, 0.4)
    d = gate(a, b, c, kappa=0.2, rng=np.random.default_rng(1))
    assert d.verdict == "JUDGE_INADMISSIBLE"


def test_normal_path_detects_regression():
    a, b, c = _make(40, 0.6, 0.45)
    d = gate(a, b, c, kappa=0.9, rng=np.random.default_rng(1))
    assert d.verdict == "REGRESSION"


def test_normal_path_ships_improvement():
    a, b, c = _make(40, 0.45, 0.65)
    d = gate(a, b, c, kappa=0.9, rng=np.random.default_rng(1))
    assert d.verdict in ("SHIP", "SHIP_WITH_FLAGS")


def test_small_n_catastrophic_regression_is_caught():
    a, b, c = _make(8, 0.9, 0.1)
    d = gate(a, b, c, kappa=0.9, rng=np.random.default_rng(1))
    assert d.verdict == "REGRESSION"


def test_small_n_improvement_is_held_not_shipped():
    a, b, c = _make(8, 0.5, 0.7)
    d = gate(a, b, c, kappa=0.9, rng=np.random.default_rng(1))
    assert d.verdict == "HOLD"  # external validity: tiny sample can't certify a ship


def test_tiny_n_below_permutation_floor_holds():
    a, b, c = _make(4, 0.9, 0.1)
    d = gate(a, b, c, kappa=0.9, rng=np.random.default_rng(1))
    assert d.verdict == "HOLD"  # 1/2^4 = 0.0625 > alpha, cannot certify


def test_ingest_round_trip(tmp_path):
    recs = []
    for q, ver, score in [("q1", "v1", 0.9), ("q1", "v2", 0.2),
                          ("q2", "v1", 0.9), ("q2", "v2", 0.2)]:
        for rep in range(3):
            recs.append({"input": q, "version": ver, "replicate": rep,
                         "cluster": "c", "score": score})
    p = tmp_path / "e.jsonl"
    p.write_text("\n".join(__import__("json").dumps(r) for r in recs))
    sa, sb, cids, meta = load_from_jsonl(str(p), "v1", "v2")
    assert meta["n_inputs"] == 2
    assert len(sa) == 2 and len(sb) == 2


def test_judge_calibration_reports_kappa_and_error_sd():
    import warnings
    judge = Judge(lambda i, r: min(len(r.split()) / 10, 1.0))
    gold = [{"input": "q", "response": "a complete and helpful answer here please", "human": 0.9},
            {"input": "q", "response": "no", "human": 0.1}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # guard fires on n=2; tested in test_v030
        cal = judge.calibrate(gold)
    assert "kappa" in cal and "error_sd" in cal
