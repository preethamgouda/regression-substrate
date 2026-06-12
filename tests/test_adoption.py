"""Tests for the adoption helpers: LLMJudge and the template scaffolder."""
from regression_substrate import LLMJudge, Judge, write_template


def test_llm_judge_parses_0_to_1():
    j = LLMJudge(lambda p: "0.82")
    assert j("q", "a") == 0.82


def test_llm_judge_normalizes_0_to_5_scale():
    j = LLMJudge(lambda p: "4 out of 5")
    assert j("q", "a") == 0.8


def test_llm_judge_normalizes_0_to_100_scale():
    j = LLMJudge(lambda p: "85")
    assert j("q", "a") == 0.85


def test_llm_judge_raises_on_unparseable():
    j = LLMJudge(lambda p: "I cannot score this")
    try:
        j("q", "a")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_llm_judge_plugs_into_calibration():
    import warnings
    j = LLMJudge(lambda p: "0.9" if "good" in p else "0.1")
    gold = [{"input": "q", "response": "good answer", "human": 0.9},
            {"input": "q", "response": "bad", "human": 0.1}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # guard fires on n=2; tested in test_v030
        cal = Judge(j).calibrate(gold)
    assert 0.0 <= cal["error_sd"] <= 1.0


def test_write_template(tmp_path):
    p = tmp_path / "eval_template.py"
    write_template(str(p))
    text = p.read_text()
    assert "BLANK 1" in text and "BLANK 2" in text and "BLANK 3" in text
    compile(text, str(p), "exec")   # the generated file is valid Python
