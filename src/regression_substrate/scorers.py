"""
scorers.py — reference-based scoring building blocks: (answer, reference) -> [0, 1].

  !! READ THIS BEFORE GATING ON ANY OF THESE !!
  Every scorer here is a LEXICAL PROXY for quality, not quality itself. Exact
  match calls a correct paraphrase wrong; token overlap calls fluent nonsense
  half-right; a SQL identifier overlap scores non-executing SQL above an
  equivalent rewrite. They are useful building blocks precisely because they
  are cheap and deterministic -- but a cheap deterministic number is exactly
  how you end up spending rigorous statistics certifying a meaningless signal.

  The discipline: before you gate a deploy on one of these, calibrate it
  against INDEPENDENT human labels (Judge.calibrate). If kappa < 0.4 the gate
  will refuse the judge -- that refusal is protecting you, not obstructing you.

These compose with the Judge/template pattern:

    from regression_substrate.scorers import jaccard
    def score(question, answer, reference=None):
        return jaccard(answer, reference) if reference else 0.0
"""

from __future__ import annotations
import json
import re


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+", str(text).lower())


def exact_match(answer: str, reference: str) -> float:
    """1.0 iff the normalized strings are identical. The bluntest proxy: any
    paraphrase, reordering, or formatting difference scores 0."""
    return 1.0 if " ".join(_tokens(answer)) == " ".join(_tokens(reference)) else 0.0


def jaccard(answer: str, reference: str) -> float:
    """Jaccard similarity of token SETS. Order-insensitive; repeated tokens
    collapse. Good for bag-of-identifiers comparisons (e.g. SQL tables/columns),
    weak for prose meaning."""
    a, r = set(_tokens(answer)), set(_tokens(reference))
    if not a and not r:
        return 1.0
    if not a or not r:
        return 0.0
    return round(len(a & r) / len(a | r), 3)


def token_f1(answer: str, reference: str) -> float:
    """Token-level F1 (precision/recall harmonic mean), SQuAD-style. Less harsh
    than exact match, still purely lexical: fluent wrong answers that share
    vocabulary with the reference score well."""
    a, r = _tokens(answer), _tokens(reference)
    if not a and not r:
        return 1.0
    if not a or not r:
        return 0.0
    common = {}
    for t in a:
        common[t] = common.get(t, 0)
    overlap = 0
    rcounts = {}
    for t in r:
        rcounts[t] = rcounts.get(t, 0) + 1
    acounts = {}
    for t in a:
        acounts[t] = acounts.get(t, 0) + 1
    for t, c in acounts.items():
        overlap += min(c, rcounts.get(t, 0))
    if overlap == 0:
        return 0.0
    precision = overlap / len(a)
    recall = overlap / len(r)
    return round(2 * precision * recall / (precision + recall), 3)


def set_overlap(answer_items, reference_items) -> float:
    """Jaccard over two iterables of already-extracted items (identifiers, API
    names, entities). Use this when YOU control the extraction -- it pushes the
    domain knowledge to you, where it belongs."""
    a, r = set(answer_items), set(reference_items)
    if not a and not r:
        return 1.0
    if not a or not r:
        return 0.0
    return round(len(a & r) / len(a | r), 3)


def json_overlap(answer: str, reference: str) -> float:
    """Jaccard over flattened (path, value) pairs of two JSON objects. Scores
    structural agreement of structured outputs; unparseable answer scores 0."""
    def flatten(obj, prefix=""):
        out = set()
        if isinstance(obj, dict):
            for k, v in obj.items():
                out |= flatten(v, f"{prefix}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                out |= flatten(v, f"{prefix}[{i}]")
        else:
            out.add((prefix, str(obj)))
        return out
    try:
        a = flatten(json.loads(answer))
        r = flatten(json.loads(reference))
    except (json.JSONDecodeError, TypeError):
        return 0.0
    if not a and not r:
        return 1.0
    if not a or not r:
        return 0.0
    return round(len(a & r) / len(a | r), 3)


if __name__ == "__main__":
    print("exact_match :", exact_match("SELECT a FROM t", "select  a  from  t"))
    print("jaccard     :", jaccard("SELECT a, b FROM t", "SELECT a FROM t WHERE x"))
    print("token_f1    :", token_f1("the cat sat", "the cat sat on the mat"))
    print("set_overlap :", set_overlap({"t1", "c1", "c2"}, {"t1", "c1", "c3"}))
    print("json_overlap:", json_overlap('{"a": 1, "b": 2}', '{"a": 1, "b": 3}'))
