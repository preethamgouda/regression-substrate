"""
regression_substrate.cli — the `regsub` command. Reads scored eval data, calibrates
a judge against a gold set, runs the offline gate, and writes reports. Designed to
drop into a CI step:

    regsub --data evals.csv --gold gold.jsonl --version-a v1 --version-b v2 --out out/
    # exit code 0 = SHIP / SHIP_WITH_FLAGS ; 1 = REGRESSION / HOLD ; 2 = JUDGE_INADMISSIBLE

By default the rubric judge below is used so the command runs with no API key. In
production, import the package and pass your own judge:

    from regression_substrate import Judge, load_from_csv, gate
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
import numpy as np

from .ingest import Judge, validate_records, assemble_records, auto_cluster
from .diff_engine import gate, variance_components

# A self-contained rubric judge so the CLI runs offline. Replace in production.
_ACTION = {"refund", "reset", "update", "settings", "24/7", "link"}
_COURTESY = {"sorry", "happy", "please", "help", "glad", "sure"}

def default_judge(question: str, answer: str) -> float:
    t = answer.lower()
    spec = 1.0 if any(x in t for x in _ACTION) else 0.0
    completeness = min(len(answer.split()) / 12.0, 1.0)
    courtesy = 1.0 if any(w in t for w in _COURTESY) else 0.7
    return round(0.55 * spec + 0.35 * completeness + 0.10 * courtesy, 3)


_EXIT = {"SHIP": 0, "SHIP_WITH_FLAGS": 0, "REGRESSION": 1, "HOLD": 1, "JUDGE_INADMISSIBLE": 2}


def run(data, gold, version_a, version_b, out_dir, alpha, min_n, score_fn=default_judge):
    os.makedirs(out_dir, exist_ok=True)

    records = []
    with open(data, newline="") as f:
        for row in csv.DictReader(f):
            row["score"] = score_fn(row.get("input", ""), row.get("response", ""))
            if str(row.get("replicate", "")).strip().isdigit():
                row["replicate"] = int(row["replicate"])
            else:
                row.pop("replicate", None)
            records.append(row)
    problems = validate_records(records)
    if problems:
        sys.exit("Data problems:\n  " + "\n  ".join(problems))
    with open(f"{out_dir}/records.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in records))

    judge = Judge(score_fn)
    cal = judge.calibrate([json.loads(l) for l in open(gold) if l.strip()])
    with open(f"{out_dir}/calibration.json", "w") as f:
        json.dump(cal, f, indent=2)

    if any(not r.get("cluster") for r in records):
        uniq = sorted({r["input"] for r in records})
        cmap = dict(zip(uniq, auto_cluster(uniq, n_clusters=2)))
        for r in records:
            r.setdefault("cluster", int(cmap[r["input"]]))

    sa, sb, cids, meta = assemble_records(records, version_a, version_b)
    dec = gate(sa, sb, cids, judge_error_sd=cal["error_sd"], kappa=cal["kappa"],
               alpha=alpha, min_n=min_n)
    comp = variance_components(sa, sb)

    # Per-question drill-down: biggest score drops from A to B, always included.
    per_q = defaultdict(lambda: defaultdict(list))
    for r in records:
        per_q[r["input"]][r["version"]].append(r["score"])
    drops = []
    for q, vers in per_q.items():
        if version_a in vers and version_b in vers:
            a_m = float(np.mean(vers[version_a]))
            b_m = float(np.mean(vers[version_b]))
            drops.append({"input": q, version_a: round(a_m, 3),
                          version_b: round(b_m, 3), "delta": round(b_m - a_m, 3)})
    flagged = sorted([d for d in drops if d["delta"] < 0],
                     key=lambda d: d["delta"])[:10]

    report = {
        "verdict": dec.verdict,
        "delta_ci": [round(x, 4) for x in dec.delta_ci],
        "weighted_delta": round(comp.delta_hat, 4),
        "flagged_clusters": dec.flagged_clusters,
        "flagged_questions": flagged,
        "judge": cal,
        "n_inputs": meta["n_inputs"],
        "note": dec.note,
    }
    with open(f"{out_dir}/gate_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    return dec.verdict


def main(argv=None):
    p = argparse.ArgumentParser(prog="regsub", description="Offline AI regression gate.")
    p.add_argument("--data", required=True, help="CSV of scored responses (input,version,replicate,cluster,response)")
    p.add_argument("--gold", required=True, help="JSONL gold set (input,response,human)")
    p.add_argument("--version-a", default="v1", help="baseline version label")
    p.add_argument("--version-b", default="v2", help="candidate version label")
    p.add_argument("--out", default="out", help="output directory")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-n", type=int, default=30, help="power floor")
    args = p.parse_args(argv)
    verdict = run(args.data, args.gold, args.version_a, args.version_b,
                  args.out, args.alpha, args.min_n)
    sys.exit(_EXIT.get(verdict, 1))


if __name__ == "__main__":
    main()
