"""
otel_exporter.py — exporter contract for the regression substrate.

Implements the OTel-aligned span model from otel_spec.md and the round-trip that
turns linked spans back into the exact array shapes diff_engine.gate() consumes.

Two span kinds:
  * production span  -- synchronous, immutable, carries version + grouping keys
  * evaluation span  -- async, separate trace, links back via a Span Link

A collector resolves the links into a join keyed by (input_group_id, fingerprint)
and materializes scores_a, scores_b (N, k) and cluster_ids (N,).
"""

from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import json
import uuid
import numpy as np


def _sha(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Span model (a thin stand-in for OTLP spans)
# --------------------------------------------------------------------------- #

@dataclass
class Link:
    trace_id: str
    span_id: str
    attributes: dict = field(default_factory=dict)


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    attributes: dict = field(default_factory=dict)
    links: list[Link] = field(default_factory=list)


@dataclass
class Version:
    model: str
    temperature: float
    top_p: float
    prompt_hash: str
    system_prompt_hash: str
    tools_hash: str
    config_hash: str = ""

    @property
    def fingerprint(self) -> str:
        return _sha([
            self.model, self.temperature, self.top_p,
            self.prompt_hash, self.system_prompt_hash,
            self.tools_hash, self.config_hash,
        ])


# --------------------------------------------------------------------------- #
# Emitters
# --------------------------------------------------------------------------- #

def emit_production_span(
    input_messages: list,
    version: Version,
    replicate_index: int,
    replicate_count: int,
    input_group_id: str | None = None,   # explicit for offline experiments
) -> Span:
    """Synchronous, immutable. No scores/signals -- they do not exist yet."""
    group = input_group_id or _sha(input_messages)   # version-INDEPENDENT
    return Span(
        name="gen_ai.inference",
        trace_id=uuid.uuid4().hex,
        span_id=uuid.uuid4().hex[:16],
        attributes={
            "gen_ai.request.model": version.model,            # reuse official keys
            "gen_ai.request.temperature": version.temperature,
            "gen_ai.request.top_p": version.top_p,
            "eval.version.prompt_hash": version.prompt_hash,
            "eval.version.system_prompt_hash": version.system_prompt_hash,
            "eval.version.tools_hash": version.tools_hash,
            "eval.version.config_hash": version.config_hash,
            "eval.version.fingerprint": version.fingerprint,
            "eval.input_group_id": group,
            "eval.replicate.index": replicate_index,
            "eval.replicate.count": replicate_count,
        },
    )


def emit_evaluation_span(
    production: Span,
    score: float,
    judge_model: str,
    judge_kappa: float,
    judge_error_sd: float,
    cluster_id: int | None = None,
    signals: dict | None = None,
) -> Span:
    """Async, separate trace, links back to the production span it evaluated.
    Multiple evaluation spans may link to the same production span."""
    attrs = {
        "eval.score": float(score),
        "eval.judge.model": judge_model,
        "eval.judge.kappa": float(judge_kappa),
        "eval.judge.error_sd": float(judge_error_sd),
        "eval.ts": "backfilled",
    }
    if cluster_id is not None:
        attrs["eval.cluster_id"] = int(cluster_id)
    for k, v in (signals or {}).items():
        attrs[f"eval.signal.{k}"] = v
    return Span(
        name="eval.evaluation",
        trace_id=uuid.uuid4().hex,                 # its OWN trace
        span_id=uuid.uuid4().hex[:16],
        attributes=attrs,
        links=[Link(production.trace_id, production.span_id,
                    {"eval.link.type": "evaluates"})],
    )


# --------------------------------------------------------------------------- #
# Materialize: linked spans -> arrays gate() consumes
# --------------------------------------------------------------------------- #

def materialize_for_gate(
    production_spans: list[Span],
    evaluation_spans: list[Span],
    fingerprint_a: str,
    fingerprint_b: str,
):
    """Resolve links into a join keyed by (input_group_id, fingerprint) and
    return RAGGED scores_a, scores_b (list of 1D arrays, one per input, length
    k_i) plus cluster_ids (N,) over the inputs both versions share. No
    truncation: every replicate is preserved and the engine weights by k_i."""
    prod_by_span = {s.span_id: s for s in production_spans}

    cell: dict[tuple[str, str], list[tuple[int, float]]] = {}
    cluster_of: dict[str, int] = {}
    for ev in evaluation_spans:
        link = ev.links[0]
        p = prod_by_span.get(link.span_id)
        if p is None:
            continue
        group = p.attributes["eval.input_group_id"]
        fp = p.attributes["eval.version.fingerprint"]
        cell.setdefault((group, fp), []).append(
            (p.attributes["eval.replicate.index"], ev.attributes["eval.score"]))
        if "eval.cluster_id" in ev.attributes:
            cluster_of[group] = ev.attributes["eval.cluster_id"]

    groups_a = {g for (g, fp) in cell if fp == fingerprint_a}
    groups_b = {g for (g, fp) in cell if fp == fingerprint_b}
    shared = sorted(groups_a & groups_b)
    if not shared:
        raise ValueError("no shared inputs between the two fingerprints")

    def ragged(fp):
        return [np.array([s for _, s in sorted(cell[(g, fp)])]) for g in shared]

    scores_a = ragged(fingerprint_a)
    scores_b = ragged(fingerprint_b)
    cluster_ids = np.array([cluster_of.get(g, 0) for g in shared])
    ks = [len(x) for x in scores_a] + [len(x) for x in scores_b]
    report = {"n_inputs": len(shared), "k_min": min(ks), "k_max": max(ks),
              "replicates_kept": int(sum(ks)), "truncated": 0}
    return scores_a, scores_b, cluster_ids, report


# --------------------------------------------------------------------------- #
# Round-trip demo: spans -> materialize -> gate()
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    from .diff_engine import gate

    rng = np.random.default_rng(5)
    va = Version("claude-x", 0.7, 1.0, "p_v1", "sys_v1", "tools_v1")
    vb = Version("claude-x", 0.7, 1.0, "p_v2", "sys_v1", "tools_v1")  # new prompt

    n_clusters, k = 6, 5
    prod_spans, eval_spans = [], []

    for i in range(360):
        cluster = int(rng.integers(0, n_clusters))
        base = float(np.clip(rng.normal(0.62, 0.13), 0.05, 0.95))
        delta = -0.09 if cluster == 0 else 0.03      # cluster 0 regresses
        msg = [{"role": "user", "content": f"input-{i}"}]
        group = _sha(msg)
        # unbalanced replicates: A gets k, B sometimes gets k-1 (real-world skew)
        for ver, mu in ((va, base), (vb, base + delta)):
            kk = k if not (ver is vb and i % 7 == 0) else k - 1
            for r in range(kk):
                p = emit_production_span(msg, ver, r, kk, input_group_id=group)
                prod_spans.append(p)
                score = float(np.clip(mu + rng.normal(0, 0.06), 0, 1))
                eval_spans.append(emit_evaluation_span(
                    p, score, "judge-v3", 0.78, 0.04, cluster_id=cluster,
                    signals={"retried": r > 0}))

    sa, sb, cids, rep = materialize_for_gate(
        prod_spans, eval_spans, va.fingerprint, vb.fingerprint)
    print("materialize report:", rep)

    d = gate(sa, sb, cids, judge_error_sd=0.04, kappa=0.78, rng=rng)
    print("verdict          :", d.verdict)
    print("delta 95% CI     :", tuple(round(x, 4) for x in d.delta_ci))
    print("flagged clusters :", d.flagged_clusters)
    print("note             :", d.note)
