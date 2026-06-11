"""
regression_substrate — a statistically rigorous gate for deciding whether a new
prompt/model version is better, worse, or inconclusive versus the current one.

Public API:

    from regression_substrate import gate, Judge, load_from_jsonl

Offline gate (Day-1):  gate, GateDecision, variance_components
Ingestion:             load_from_jsonl, load_from_csv, assemble_records,
                       validate_records, Judge, auto_cluster
Streaming (Day-2):     SequentialGate, Backend
Drift (Day-2):         RollingGoldSet, drift_report, sample_for_labeling
Vendor adapters:       flatten_runs, load_from_langsmith
"""

from .diff_engine import gate, GateDecision, variance_components
from .ingest import (
    load_from_jsonl, load_from_csv, assemble_records, validate_records,
    Judge, cohen_kappa, auto_cluster, tfidf_embedder, sentence_transformer_embedder,
)
from .sequential_gate import SequentialGate, Backend, MartingaleState
from .gold import RollingGoldSet, drift_report, sample_for_labeling
from .adapters import flatten_runs, load_from_langsmith, TraceMap, LANGSMITH

__version__ = "0.1.0"

__all__ = [
    "gate", "GateDecision", "variance_components",
    "load_from_jsonl", "load_from_csv", "assemble_records", "validate_records",
    "Judge", "cohen_kappa", "auto_cluster", "tfidf_embedder", "sentence_transformer_embedder",
    "SequentialGate", "Backend", "MartingaleState",
    "RollingGoldSet", "drift_report", "sample_for_labeling",
    "flatten_runs", "load_from_langsmith", "TraceMap", "LANGSMITH",
    "__version__",
]
