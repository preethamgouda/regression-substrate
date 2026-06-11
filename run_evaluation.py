#!/usr/bin/env python3
"""
run_evaluation.py — the real-project entry point.

It reads your eval data, scores it with a judge, calibrates that judge against a
human gold set, runs the offline gate, and writes inspectable reports to out/
that you can review by hand afterward.

    python3 run_evaluation.py

TO USE YOUR OWN DATA, change the two places marked  >>> SWAP:
  1. data/responses.csv  -> your real inputs / responses / version labels
  2. judge_fn(...)        -> your real LLM-as-judge API call

The bundled sample is a customer-support assistant where a "be more concise"
candidate (v2) quietly regresses on billing while staying fine on general
questions, so a first run produces a meaningful REGRESSION you can inspect.
"""

import csv
import json
import os
from collections import defaultdict
import numpy as np

from regression_substrate.ingest import Judge, validate_records, assemble_records, auto_cluster
from regression_substrate.diff_engine import gate, variance_components

VERSION_A = "v1"          # >>> SWAP: your current / baseline version label
VERSION_B = "v2"          # >>> SWAP: your candidate version label
DATA_CSV = "data/responses.csv"
GOLD_JSONL = "data/gold.jsonl"
OUT_DIR = "out"
ALPHA = 0.05
MIN_N = 30                # production power floor: below this, the gate won't SHIP/REGRESS


# --------------------------------------------------------------------------- #
# >>> SWAP: replace this rubric with your real judge. It must take
# (question, answer) and return a quality score in [0, 1]. A real version would
# call an LLM with a rubric prompt; this self-contained rubric lets the project
# run with no API key so you can see the whole pipeline first.
# --------------------------------------------------------------------------- #
ACTION_TERMS = {"refund", "reset", "update", "settings", "24/7", "link"}
COURTESY = {"sorry", "happy", "please", "help", "glad", "sure"}

def judge_fn(question: str, answer: str) -> float:
    t = answer.lower()
    specificity = 1.0 if any(term in t for term in ACTION_TERMS) else 0.0
    completeness = min(len(answer.split()) / 12.0, 1.0)
    courtesy = 1.0 if any(w in t for w in COURTESY) else 0.7
    return round(0.55 * specificity + 0.35 * completeness + 0.10 * courtesy, 3)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Read responses and score every one with the judge.
    records = []
    with open(DATA_CSV, newline="") as f:
        for row in csv.DictReader(f):
            row["score"] = judge_fn(row["input"], row["response"])
            if str(row.get("replicate", "")).strip().isdigit():
                row["replicate"] = int(row["replicate"])
            else:
                row.pop("replicate", None)
            records.append(row)

    problems = validate_records(records)
    if problems:
        raise SystemExit("Data problems:\n  " + "\n  ".join(problems))

    with open(f"{OUT_DIR}/records.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in records))

    # 2. Calibrate the judge against the human gold set.
    gold = [json.loads(l) for l in open(GOLD_JSONL) if l.strip()]
    judge = Judge(judge_fn, name="rubric")
    cal = judge.calibrate(gold)
    with open(f"{OUT_DIR}/calibration.json", "w") as f:
        json.dump(cal, f, indent=2)

    # 3. Fill clusters automatically if the data didn't carry them.
    if any(not r.get("cluster") for r in records):
        uniq = sorted({r["input"] for r in records})
        labels = auto_cluster(uniq, n_clusters=2)
        cmap = dict(zip(uniq, labels))
        for r in records:
            r.setdefault("cluster", int(cmap[r["input"]]))

    # 4. Assemble and gate, using the CALIBRATED judge numbers.
    sa, sb, cids, meta = assemble_records(records, VERSION_A, VERSION_B)
    n_inputs = meta["n_inputs"]
    underpowered = n_inputs < MIN_N
    # Keep the production floor. At small N the gate uses its exact permutation
    # fallback: it certifies a clear REGRESSION but never an underpowered SHIP.
    dec = gate(sa, sb, cids, judge_error_sd=cal["error_sd"], kappa=cal["kappa"],
               alpha=ALPHA, min_n=MIN_N)
    comp = variance_components(sa, sb)

    # 5. Per-input and per-cluster breakdowns for the report.
    groups = defaultdict(lambda: defaultdict(list))
    cluster_of = {}
    for r in records:
        groups[r["input"]][r["version"]].append(r["score"])
        cluster_of[r["input"]] = r.get("cluster")
    shared = sorted(i for i in groups if VERSION_A in groups[i] and VERSION_B in groups[i])

    per_input = []
    per_cluster = defaultdict(list)
    for i in shared:
        a = float(np.mean(groups[i][VERSION_A]))
        b = float(np.mean(groups[i][VERSION_B]))
        per_input.append((i, cluster_of[i], a, b, b - a))
        per_cluster[cluster_of[i]].append(b - a)

    # 6. Write the human-readable report we will review together.
    write_report(dec, cal, comp, meta, per_input, per_cluster, n_inputs, underpowered)

    if underpowered:
        print(f"NOTE: N={n_inputs} < production floor MIN_N={MIN_N}; using the exact "
              f"permutation fallback (certifies a clear REGRESSION, never an underpowered SHIP).")
    print(f"verdict: {dec.verdict}   CI: {tuple(round(x,3) for x in dec.delta_ci)}   "
          f"judge kappa={cal['kappa']}  error_sd={cal['error_sd']}")
    print(f"reports written to {OUT_DIR}/ : gate_report.md, calibration.json, records.jsonl")


def write_report(dec, cal, comp, meta, per_input, per_cluster, n_inputs, underpowered):
    lines = []
    lines.append(f"# Gate report: {VERSION_A} vs {VERSION_B}\n")
    lines.append(f"**Verdict: {dec.verdict}**  \n")
    if underpowered:
        lines.append(f"> **Small sample (N={n_inputs} < {MIN_N}):** the gate is using its "
                     f"exact permutation fallback — it certifies a clear REGRESSION but never "
                     f"an underpowered SHIP. Collect more paired inputs to enable the full "
                     f"bootstrap verdict and cluster localization.\n")
    lines.append(f"Weighted delta (B - A): {comp.delta_hat:+.4f}  ")
    lines.append(f"95% CI: ({dec.delta_ci[0]:+.4f}, {dec.delta_ci[1]:+.4f})  ")
    lines.append(f"Flagged clusters: {dec.flagged_clusters or 'none'}\n")

    lines.append("## Judge calibration\n")
    lines.append(f"- Cohen's kappa: **{cal['kappa']}**  (admissible if >= 0.40)")
    lines.append(f"- Judge error SD: {cal['error_sd']}  (fed into the interval)")
    lines.append(f"- Gold-set size: {cal['n_gold']}  (production target: 50-100)\n")

    lines.append("## Per-cluster delta\n")
    lines.append("| cluster | n | mean delta |")
    lines.append("|---|---|---|")
    for c in sorted(per_cluster):
        d = per_cluster[c]
        lines.append(f"| {c} | {len(d)} | {np.mean(d):+.3f} |")
    lines.append("")

    lines.append("## Per-input delta\n")
    lines.append("| input | cluster | A | B | delta |")
    lines.append("|---|---|---|---|---|")
    for i, c, a, b, d in sorted(per_input, key=lambda x: x[4]):
        lines.append(f"| {i} | {c} | {a:.3f} | {b:.3f} | {d:+.3f} |")
    lines.append("")

    lines.append("## Read this by hand\n")
    lines.append(f"1. **Is the judge trustworthy?** kappa={cal['kappa']}. "
                 "Below ~0.4 the gate refuses to decide; near 1.0 on a tiny gold "
                 "set may mean the gold set is too easy. Spot-check records.jsonl.")
    lines.append("2. **Is the verdict conclusive?** A wide CI straddling 0 means "
                 "HOLD — you need more inputs, not a different model.")
    lines.append("3. **Does the cluster pattern match intuition?** The cluster with "
                 "the worst delta is where B actually broke.")
    lines.append("4. **Do any per-input scores look wrong?** If the judge scored "
                 "something obviously good as bad, fix the judge before trusting the gate.")
    if not dec.flagged_clusters:
        lines.append("\n_Note: with only a few inputs per cluster, the formal "
                     "localized-regression flag may stay empty even when one cluster "
                     "is clearly worse. Add ~5+ inputs per cluster to enable it._")

    with open(f"{OUT_DIR}/gate_report.md", "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()