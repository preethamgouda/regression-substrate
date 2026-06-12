"""v0.3.0 contract tests: calibration guard, scorers, reference pass-through, report."""
import warnings
import numpy as np
from regression_substrate import Judge
from regression_substrate.scorers import exact_match, jaccard, token_f1, set_overlap, json_overlap


def test_guard_fires_on_circular_calibration():
    rule = lambda i, r: 1.0 if r.strip() else 0.0
    gold = [{"input": "q", "response": "x", "human": 1.0},
            {"input": "q", "response": "", "human": 0.0}] * 5
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cal = Judge(rule).calibrate(gold)
    assert cal["warning"] == "suspicious_calibration"
    assert any("independent" in str(x.message) for x in w)


def test_guard_silent_on_honest_imperfect_calibration():
    judge = lambda i, r: min(len(r.split()) / 10, 1.0)
    gold = [{"input": "q", "response": "a decent answer with several words here", "human": 0.8},
            {"input": "q", "response": "short", "human": 0.3},
            {"input": "q", "response": "a long but completely wrong reply text here", "human": 0.2},
            {"input": "q", "response": "ok", "human": 0.4}] * 3
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cal = Judge(judge).calibrate(gold)
    assert "warning" not in cal
    assert not w


def test_guard_silent_on_large_gold_set():
    rng = np.random.default_rng(0)
    judge = lambda i, r: float(r)                     # judge reads the encoded score
    gold = [{"input": "q", "response": str(round(x, 3)), "human": round(x, 3)}
            for x in rng.random(60)]                  # perfect but n>=50: allowed
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cal = Judge(judge).calibrate(gold)
    assert "warning" not in cal


def test_reference_passes_through_to_three_arg_scorer():
    scorer = lambda q, a, ref: 1.0 if a == ref else 0.0
    j = Judge(scorer)
    assert j.score("q", "x", reference="x") == 1.0
    assert j.score("q", "x", reference="y") == 0.0


def test_two_arg_scorer_still_works_with_reference_present():
    scorer = lambda q, a: 0.5
    assert Judge(scorer).score("q", "x", reference="ignored") == 0.5


def test_scorers_basic_contracts():
    assert exact_match("SELECT a FROM t", "select  a  from  t") == 1.0
    assert exact_match("a", "b") == 0.0
    assert jaccard("a b c", "a b d") == 0.5
    assert token_f1("the cat", "the cat sat") > 0.5
    assert set_overlap({"t1", "c1"}, {"t1", "c2"}) == round(1 / 3, 3)
    assert json_overlap('{"a": 1}', '{"a": 1}') == 1.0
    assert json_overlap("not json", '{"a": 1}') == 0.0
    for fn in (exact_match, jaccard, token_f1):
        assert fn("", "") == 1.0 and fn("x", "") == 0.0


def test_cli_report_contains_flagged_questions(tmp_path):
    import csv as _csv, json as _json
    from regression_substrate.cli import run
    data = tmp_path / "d.csv"
    with open(data, "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["input", "version", "replicate", "cluster", "response"])
        w.writeheader()
        for q, bad in [("refund please help", "contact billing"),
                       ("reset link please", "use the reset link")]:
            for rep in range(2):
                w.writerow({"input": q, "version": "v1", "replicate": rep,
                            "cluster": "c", "response": "happy to help with the refund reset link settings"})
                w.writerow({"input": q, "version": "v2", "replicate": rep,
                            "cluster": "c", "response": bad})
    gold = tmp_path / "g.jsonl"
    gold.write_text(_json.dumps({"input": "q", "response": "happy to help refund", "human": 0.9})
                    + "\n" + _json.dumps({"input": "q", "response": "no", "human": 0.1}))
    run(str(data), str(gold), "v1", "v2", str(tmp_path / "out"), 0.05, 30)
    rep = _json.loads((tmp_path / "out" / "gate_report.json").read_text())
    assert "flagged_questions" in rep
    assert all("delta" in d for d in rep["flagged_questions"])
