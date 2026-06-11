"""
gold.py — keep the judge's calibration honest as the world drifts.

A static gold set silently lies once user behavior moves: the judge's measured
kappa and error_sd were estimated on Month-1 queries and no longer describe
Month-6 queries, so the bootstrap interval projects false confidence. This
module (1) rolls the gold set over time, (2) forces a random sample of live
traffic into a human-labeling queue, and (3) flags when the judge's agreement
degrades, so recalibration is triggered by evidence rather than a calendar.
"""

from __future__ import annotations
from collections import deque
import numpy as np
from .ingest import Judge  # noqa: F401  (re-exported for convenience)


class RollingGoldSet:
    """FIFO gold set: newest labels in, oldest roll out past `max_size`."""

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self._items: deque = deque(maxlen=max_size)

    def add(self, input: str, response: str, human: float, ts=None) -> None:
        self._items.append({"input": input, "response": response,
                            "human": float(human), "ts": ts})

    def extend(self, items: list[dict]) -> None:
        for it in items:
            self.add(it["input"], it["response"], it["human"], it.get("ts"))

    def as_list(self) -> list[dict]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)


def sample_for_labeling(records: list[dict], rate: float = 0.001,
                        rng: np.random.Generator | None = None) -> list[dict]:
    """Randomly route a fraction of production records to the labeling queue.
    Random (not heuristic) sampling keeps the gold set representative of the
    live distribution -- which is the whole point."""
    rng = rng or np.random.default_rng()
    mask = rng.random(len(records)) < rate
    return [r for r, m in zip(records, mask) if m]


def recalibrate(judge: Judge, gold: RollingGoldSet, threshold: float | None = None) -> dict:
    """Recompute kappa and error_sd against the current rolling gold set."""
    return judge.calibrate(gold.as_list(), threshold=threshold)


def drift_report(judge: Judge, gold: RollingGoldSet, min_kappa: float = 0.4,
                 drop_threshold: float = 0.15, threshold: float = 0.5) -> dict:
    """Compare judge agreement on the older half vs the most-recent half of the
    gold set, at a FIXED pass/fail threshold (a per-half median would adapt to
    the drift and hide it). Also reports error_sd per half -- the residual
    spread is the signal that moves first when a judge silently breaks. Recent
    kappa below min_kappa means the judge is no longer admissible."""
    items = gold.as_list()
    if len(items) < 8:
        return {"status": "insufficient_gold", "n": len(items)}
    mid = len(items) // 2
    old = judge.calibrate(items[:mid], threshold=threshold)
    recent = judge.calibrate(items[mid:], threshold=threshold)
    drop = old["kappa"] - recent["kappa"]
    status = "ok"
    if recent["kappa"] < min_kappa:
        status = "judge_inadmissible"
    elif drop > drop_threshold or recent["error_sd"] > 2 * old["error_sd"] + 0.05:
        status = "drift_warning"
    return {"status": status,
            "kappa_old": old["kappa"], "kappa_recent": recent["kappa"],
            "kappa_drop": round(drop, 3),
            "error_sd_old": old["error_sd"], "error_sd_recent": recent["error_sd"],
            "n": len(items)}


# --------------------------------------------------------------------------- #
# Demo: a judge that quietly stops working as the query distribution shifts.
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    # A length-based judge: fine while length tracks quality...
    def length_judge(inp, resp):
        return min(len(resp.split()) / 10.0, 1.0)

    judge = Judge(length_judge, name="length")
    gold = RollingGoldSet(max_size=100)

    # Older half: length and human quality agree.
    for _ in range(10):
        gold.add("q", "a reasonably complete and helpful answer for the user here", 0.9)
        gold.add("q", "short", 0.2)
    # Recent half: a new query type where long answers are confidently WRONG --
    # the judge keeps scoring them high; humans rate them low. Drift.
    for _ in range(10):
        gold.add("q", "a long confident but completely hallucinated and wrong reply here", 0.2)
        gold.add("q", "no", 0.1)

    print("DRIFT CHECK")
    print(" ", drift_report(judge, gold))

    prod = [{"input": f"q{i}", "version": "v2", "score": 0.5} for i in range(5000)]
    queue = sample_for_labeling(prod, rate=0.01, rng=np.random.default_rng(0))
    print(f"\nFORCED SAMPLING: routed {len(queue)} of {len(prod)} records to labeling (~1%)")
