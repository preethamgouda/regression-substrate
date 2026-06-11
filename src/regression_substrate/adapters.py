"""
adapters.py — pull from vendor observability platforms into the 7-field schema.

HONESTY NOTE — READ THIS:
  * The FLATTENING logic below is tested (see __main__) against a synthetic
    fixture shaped like a vendor's documented run/feedback model. That transform
    is proven.
  * The LIVE FETCH (`load_from_langsmith`) is SDK- and auth-dependent and is NOT
    exercised here. Vendor schemas drift, so the field paths in the presets are
    best-effort and MUST be verified against the platform's current docs before
    you trust them in production.

Design: don't hardwire any one vendor. A `TraceMap` says where each field lives
inside one run record; `flatten_runs` collapses (possibly nested, multi-step)
runs + feedback into flat 7-field records that ingest.assemble_records consumes.
A vendor is then just a TraceMap preset plus a thin fetch wrapper.
"""

from __future__ import annotations
from dataclasses import dataclass
import json


def _dig(obj, path: str, default=None):
    """Read a nested field by dotted path, e.g. 'extra.metadata.version'."""
    cur = obj
    for key in path.split("."):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


def _canon(x) -> str:
    """Canonicalize an input/output payload to a stable string. The `input`
    string is what groups replicates and pairs versions, so it must be stable."""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        for k in ("input", "question", "query", "text", "prompt",
                  "output", "answer", "result", "response"):
            if isinstance(x.get(k), str):
                return x[k]
        return json.dumps(x, sort_keys=True)
    return str(x)


@dataclass
class TraceMap:
    """Where the fields live inside one vendor run record."""
    input_path: str
    output_path: str
    version_path: str            # MUST have been logged by the team; no version => unpairable
    score_key: str               # which feedback key carries the quality score
    run_type_path: str = "run_type"
    parent_path: str = "parent_run_id"
    id_path: str = "id"
    cluster_path: str | None = None
    score_scale: tuple = (0.0, 1.0)


# Best-effort preset. VERIFY these paths against current LangSmith docs.
LANGSMITH = TraceMap(
    input_path="inputs",
    output_path="outputs",
    version_path="extra.metadata.version",
    score_key="quality",
    run_type_path="run_type",
    parent_path="parent_run_id",
    id_path="id",
    cluster_path="extra.metadata.cluster",
    score_scale=(0.0, 1.0),
)


def flatten_runs(runs: list[dict], feedback: list[dict], tmap: TraceMap,
                 unit: str = "root") -> list[dict]:
    """Collapse runs + feedback into flat 7-field records.

    unit="root"  -> evaluate whole trajectories (input=root input, response=root
                    output). Child LLM/tool runs are diagnostic and dropped.
    unit=<type>  -> evaluate a component instead (e.g. "retriever", "llm").
    """
    by_run: dict[str, dict] = {}
    for f in feedback:
        by_run.setdefault(f["run_id"], {})[f["key"]] = f.get("score")

    lo, hi = tmap.score_scale
    skipped_no_version = skipped_no_score = 0
    records = []
    for r in runs:
        is_root = _dig(r, tmap.parent_path) is None
        if unit == "root":
            if not is_root:
                continue
        elif _dig(r, tmap.run_type_path) != unit:
            continue

        raw = (by_run.get(_dig(r, tmap.id_path)) or {}).get(tmap.score_key)
        if raw is None:
            skipped_no_score += 1
            continue
        version = _dig(r, tmap.version_path)
        if version is None:
            skipped_no_version += 1
            continue

        score = (float(raw) - lo) / (hi - lo) if hi != lo else float(raw)
        rec = {
            "input": _canon(_dig(r, tmap.input_path)),
            "version": str(version),
            "response": _canon(_dig(r, tmap.output_path)),
            "score": max(0.0, min(1.0, score)),
        }
        if tmap.cluster_path:
            c = _dig(r, tmap.cluster_path)
            if c is not None:
                rec["cluster"] = c
        records.append(rec)

    if skipped_no_version:
        print(f"  [adapter] WARNING: skipped {skipped_no_version} runs with no "
              f"version tag at '{tmap.version_path}' -- they cannot be paired.")
    if skipped_no_score:
        print(f"  [adapter] note: skipped {skipped_no_score} runs with no "
              f"'{tmap.score_key}' feedback.")
    return records


def load_from_langsmith(project: str, version_a: str, version_b: str,
                        tmap: TraceMap = LANGSMITH, unit: str = "root"):
    """LIVE fetch + flatten + assemble. NOT exercised in this repo -- requires
    the `langsmith` SDK and LANGSMITH_API_KEY, and the SDK call signatures and
    schema below must be verified against current LangSmith docs."""
    from langsmith import Client                      # raises if not installed
    from .ingest import assemble_records

    client = Client()
    runs = [r.dict() for r in client.list_runs(project_name=project)]
    run_ids = [r["id"] for r in runs]
    feedback = [f.dict() for f in client.list_feedback(run_ids=run_ids)]
    records = flatten_runs(runs, feedback, tmap, unit=unit)
    return assemble_records(records, version_a, version_b)


# --------------------------------------------------------------------------- #
# Demo: flatten a SYNTHETIC LangSmith-shaped fixture -> gate(). Proves the
# transform (nested trajectory collapse, version extraction, score scaling,
# replicate derivation) without touching the live API.
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import numpy as np
    from .ingest import assemble_records, validate_records
    from .diff_engine import gate

    rng = np.random.default_rng(0)
    inputs = ([("billing", f"billing question {i}") for i in range(3)] +
              [("general", f"general question {i}") for i in range(3)])

    runs, feedback, rid = [], [], 0
    for cluster, q in inputs:
        for ver, base in [("v1", 0.90), ("v2", 0.20 if cluster == "billing" else 0.78)]:
            for _rep in range(2):                      # two replicates per (input, version)
                root = f"run-{rid}"; rid += 1
                runs.append({"id": root, "run_type": "chain", "parent_run_id": None,
                             "inputs": {"question": q}, "outputs": {"answer": "..."},
                             "extra": {"metadata": {"version": ver, "cluster": cluster}}})
                child = f"run-{rid}"; rid += 1          # a nested LLM step (must be dropped)
                runs.append({"id": child, "run_type": "llm", "parent_run_id": root,
                             "inputs": {}, "outputs": {}, "extra": {"metadata": {"version": ver}}})
                score = float(np.clip(base + rng.normal(0, 0.03), 0, 1))
                feedback.append({"run_id": root, "key": "quality", "score": round(score, 3)})

    records = flatten_runs(runs, feedback, LANGSMITH, unit="root")
    print(f"FLATTEN: {len(runs)} raw runs -> {len(records)} flat records "
          f"(child runs dropped under unit='root')")
    print("  sample:", records[0])
    print("  validation problems:", validate_records(records) or "none")

    sa, sb, cids, meta = assemble_records(records, "v1", "v2")
    print("  assembled:", meta)
    dec = gate(sa, sb, cids, judge_error_sd=0.05, kappa=0.78, alpha=0.05)
    print("  verdict:", dec.verdict, "| CI:", tuple(round(x, 3) for x in dec.delta_ci))
