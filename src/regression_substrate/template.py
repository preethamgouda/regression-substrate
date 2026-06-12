"""
template.py — scaffold a copy-and-fill evaluation script.

    python -m regression_substrate.template            # writes ./eval_template.py
    python -m regression_substrate.template my_eval.py  # custom path

or from code:  from regression_substrate import write_template; write_template()

The generated file has exactly three blanks to fill: your app function, your
judge, and your test questions. Everything else (the loop, the CSV, calibration,
the gate call) is done for you.
"""

from __future__ import annotations

TEMPLATE = '''"""
eval_template.py — fill in the 3 blanks, then run:  python eval_template.py

It runs your app on your test questions under two versions, scores each answer,
writes evals.csv, and prints the gate verdict (SHIP / HOLD / REGRESSION).
"""
import csv
import json
from regression_substrate import gate, Judge, assemble_records

VERSION_A, VERSION_B = "v1", "v2"


# ===== BLANK 1: your app =====================================================
# Return your assistant's answer for a question under a given version
# (e.g. call your endpoint, or run your prompt). `version` is "v1" or "v2".
def run_app(question: str, version: str) -> str:
    raise NotImplementedError("plug in your app here")


# ===== BLANK 2: your judge ===================================================
# Return a quality score in [0, 1]. The `reference` argument is your ground-truth
# answer when the question has one (see BLANK 3), else None.
#
# Prose chatbot -- use the built-in LLM judge:
#     from regression_substrate import LLMJudge
#     import openai
#     _llm = LLMJudge.from_openai(openai.OpenAI())
#     def score(question, answer, reference=None): return _llm(question, answer)
#
# Structured output (SQL, code, JSON) -- build on the reference scorers:
#     from regression_substrate.scorers import jaccard
#     def score(question, answer, reference=None):
#         return jaccard(answer, reference) if reference else 0.0
#
# WARNING: lexical scorers (jaccard, exact_match, token_f1) are weak proxies for
# quality. Calibrate against independent human labels (GOLD below) before you
# trust a verdict gated on them.
def score(question: str, answer: str, reference: str | None = None) -> float:
    raise NotImplementedError("plug in your judge here")


# ===== BLANK 3: your test questions =========================================
# IMPORTANT: use 30+ questions for a confident verdict. Below 30 the gate only
# certifies a clear REGRESSION (exact permutation test) and otherwise HOLDs --
# it will never SHIP on an underpowered sample.
#
# Each item is {"question": ..., "reference": ...}; reference (your ground-truth
# answer, e.g. gold SQL) is optional -- omit it if you have no ground truth.
QUESTIONS = [
    {"question": "How do I reset my password?", "reference": None},
    {"question": "What are your support hours?", "reference": None},
    # ...
]

# GOLD: ~20-50 INDEPENDENT human-labeled examples to calibrate the judge.
# Label these BY HAND. If the `human` scores are produced by the same rule as
# your judge, calibration is circular (kappa=1.0, error_sd=0) and meaningless --
# the library will warn you if it sees that pattern.
# Each: {"input": ..., "response": ..., "human": <your 0-1 score>, "reference": <optional>}
GOLD: list[dict] = [
    # {"input": "...", "response": "...", "human": 0.9},
]
# ============================================================================


def main():
    records = []
    for item in QUESTIONS:
        q, ref = item["question"], item.get("reference")
        for ver in (VERSION_A, VERSION_B):
            ans = run_app(q, ver)
            records.append({"input": q, "version": ver, "score": score(q, ans, ref)})

    with open("evals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["input", "version", "score"])
        w.writeheader()
        w.writerows(records)

    if GOLD:
        cal = Judge(score).calibrate(GOLD)
        kappa, error_sd = cal["kappa"], cal["error_sd"]
        print("judge calibration:", cal)
    else:
        kappa, error_sd = 0.8, 0.05   # placeholder; calibrate for real before trusting it
        print("WARNING: no GOLD set -- using placeholder judge reliability. Label ~20 examples.")

    sa, sb, cids, meta = assemble_records(records, VERSION_A, VERSION_B)
    dec = gate(sa, sb, cids, judge_error_sd=error_sd, kappa=kappa)
    print(f"\\nverdict: {dec.verdict}")
    print(f"95% CI : {tuple(round(x, 3) for x in dec.delta_ci)}")
    print(f"note   : {dec.note}")


if __name__ == "__main__":
    main()
'''


def write_template(path: str = "eval_template.py") -> str:
    with open(path, "w") as f:
        f.write(TEMPLATE)
    return path


if __name__ == "__main__":
    import sys
    out = write_template(sys.argv[1] if len(sys.argv) > 1 else "eval_template.py")
    print(f"wrote {out} — fill in the 3 blanks and run it.")
