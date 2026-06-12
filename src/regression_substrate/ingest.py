"""
ingest.py — the on-ramp. Turns data you already have into what gate() consumes.

The engine wants ragged `scores_a`, `scores_b`, `cluster_ids`, plus a judge's
`kappa` and `error_sd`. Nobody stores data in that shape. This module is the
missing layer between "what you log" and "what the gate reads".

WHAT TO LOG  (one flat JSON object per scored response -- a JSONL line):

    {"input": "How do I get a refund?",   # logical input: groups replicates AND pairs versions
     "version": "v2",                       # which prompt/model version produced this
     "response": "...",                     # the model output (optional if score is present)
     "score": 0.85,                         # judge score in [0,1]
     "cluster": "billing",                  # optional; auto_cluster() can fill this
     "replicate": 0,                        # optional; index of this sample of the input
     "judge": "gpt-4o"}                     # optional; which judge produced the score

That is the entire contract. Log those fields and the loaders below do the rest:
group by input, pair the two versions, and hand the engine ragged arrays.
"""

from __future__ import annotations
from collections import defaultdict
import csv
import json
import numpy as np

REQUIRED_FIELDS = {"input", "version", "score"}


# --------------------------------------------------------------------------- #
# Validation -- tell the user exactly what's wrong, don't fail cryptically.
# --------------------------------------------------------------------------- #

def validate_records(records: list[dict]) -> list[str]:
    """Return a list of human-readable problems (empty list == valid)."""
    problems: list[str] = []
    for i, r in enumerate(records):
        missing = REQUIRED_FIELDS - set(r)
        if missing:
            problems.append(f"record {i}: missing required field(s) {sorted(missing)}")
        if "score" in r:
            try:
                s = float(r["score"])
                if not (0.0 <= s <= 1.0):
                    problems.append(f"record {i}: score {s} is outside [0, 1]")
            except (TypeError, ValueError):
                problems.append(f"record {i}: score {r['score']!r} is not a number")
    return problems


# --------------------------------------------------------------------------- #
# Assembly -- flat records -> ragged arrays for two versions over shared inputs.
# --------------------------------------------------------------------------- #

def assemble_records(records: list[dict], version_a: str, version_b: str):
    """Core transform. Returns (scores_a, scores_b, cluster_ids, meta)."""
    problems = validate_records(records)
    if problems:
        raise ValueError("invalid records:\n  " + "\n  ".join(problems[:10]) +
                         (f"\n  ... and {len(problems) - 10} more" if len(problems) > 10 else ""))

    groups: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    cluster_of: dict[str, object] = {}
    for r in records:
        inp, ver = r["input"], r["version"]
        rep = r.get("replicate", len(groups[inp][ver]))
        groups[inp][ver].append((rep, float(r["score"])))
        if r.get("cluster") is not None:
            cluster_of[inp] = r["cluster"]

    shared = sorted(inp for inp in groups
                    if version_a in groups[inp] and version_b in groups[inp])
    if not shared:
        present = sorted({v for g in groups.values() for v in g})
        raise ValueError(
            f"no inputs have BOTH versions '{version_a}' and '{version_b}'. "
            f"versions present in the data: {present}. "
            f"(the gate is paired: each input must be scored under both versions.)")

    def arr(inp, ver):
        return np.array([s for _, s in sorted(groups[inp][ver])])

    scores_a = [arr(inp, version_a) for inp in shared]
    scores_b = [arr(inp, version_b) for inp in shared]

    labels = [cluster_of.get(inp, 0) for inp in shared]
    code = {c: i for i, c in enumerate(sorted(set(labels), key=str))}
    cluster_ids = np.array([code[c] for c in labels])

    ks = [len(x) for x in scores_a + scores_b]
    meta = {
        "n_inputs": len(shared),
        "versions": [version_a, version_b],
        "k_min": min(ks), "k_max": max(ks),
        "n_clusters": len(code),
        "cluster_codes": {str(c): i for c, i in code.items()},
        "missing_pairs": sum(1 for inp in groups
                             if (version_a in groups[inp]) ^ (version_b in groups[inp])),
    }
    return scores_a, scores_b, cluster_ids, meta


def load_from_jsonl(path: str, version_a: str, version_b: str):
    with open(path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    return assemble_records(records, version_a, version_b)


def load_from_csv(path: str, version_a: str, version_b: str,
                  input_col="input", version_col="version", score_col="score",
                  cluster_col="cluster", replicate_col="replicate"):
    records = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rec = {"input": row[input_col], "version": row[version_col],
                   "score": row[score_col]}
            if row.get(cluster_col): rec["cluster"] = row[cluster_col]
            if row.get(replicate_col) not in (None, ""):
                rec["replicate"] = int(row[replicate_col])
            records.append(rec)
    return assemble_records(records, version_a, version_b)


# --------------------------------------------------------------------------- #
# Judge harness -- pluggable scorer that calibrates itself against a gold set.
# --------------------------------------------------------------------------- #
# Wrap ANY scoring function `score_fn(input, response) -> float in [0,1]`:
# an LLM-as-judge API call, a rubric, a regex check. calibrate() then computes
# the kappa and error_sd the gate needs from a small human-labeled gold set.

def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = float(np.mean(a == b))
    p1, q1 = float(np.mean(a)), float(np.mean(b))
    pe = p1 * q1 + (1 - p1) * (1 - q1)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


class Judge:
    def __init__(self, score_fn, name: str = "judge"):
        self.score_fn = score_fn
        self.name = name
        self.kappa: float | None = None
        self.error_sd: float | None = None

    def score(self, input_text: str, response: str, reference: str | None = None) -> float:
        """Score a response. If the score_fn accepts a `reference` argument and one
        is provided (ground truth / gold answer), it is passed through."""
        if reference is not None:
            try:
                return float(self.score_fn(input_text, response, reference))
            except TypeError:
                pass                                   # score_fn is (input, response) only
        return float(self.score_fn(input_text, response))

    def calibrate(self, gold: list[dict], threshold: float | None = None,
                  warn: bool = True) -> dict:
        """gold: records with `input`, `response`, a human `human` score in [0,1],
        and optionally `reference`. error_sd = SD of judge-minus-human residuals;
        kappa = agreement on a pass/fail dichotomy at `threshold` (default: the
        gold median).

        THE GOLD SET MUST BE INDEPENDENT HUMAN JUDGMENT. If the `human` labels
        were produced by the same rule as the judge, kappa and error_sd are
        circular and meaningless -- the guard below tries to catch that."""
        j = np.array([self.score(g["input"], g["response"], g.get("reference"))
                      for g in gold])
        h = np.array([float(g["human"]) for g in gold])
        self.error_sd = float(np.std(j - h, ddof=1))
        thr = float(np.median(h)) if threshold is None else threshold
        self.kappa = cohen_kappa(j >= thr, h >= thr)

        result = {"kappa": round(self.kappa, 3),
                  "error_sd": round(self.error_sd, 3),
                  "n_gold": len(gold), "threshold": round(thr, 3)}

        # Independence guard: perfect agreement on a small gold set is far more
        # often circularity (gold derived from the judge's own logic) than a
        # genuinely perfect judge. Catch the mistake at the moment it's made.
        if warn and len(gold) < 50 and (self.error_sd == 0.0 or self.kappa >= 1.0):
            import warnings
            msg = (f"suspiciously perfect calibration (kappa={self.kappa:.2f}, "
                   f"error_sd={self.error_sd:.3f} on only n_gold={len(gold)}): "
                   "is your gold set independent of your judge? If the human labels "
                   "were produced by the same rule the judge applies, this "
                   "calibration is circular and the gate's judge-noise handling is "
                   "disabled in practice. Label the gold set by hand, independently.")
            warnings.warn(msg, UserWarning, stacklevel=2)
            result["warning"] = "suspicious_calibration"
        return result


# --------------------------------------------------------------------------- #
# Clustering -- assign cluster_ids when you don't already have them.
# --------------------------------------------------------------------------- #

def tfidf_embedder(texts: list[str]):
    """Default, dependency-light, fully offline. Fine when failure modes are
    lexically distinct (billing vs general); too weak when they aren't."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(stop_words="english").fit_transform(texts)


def sentence_transformer_embedder(model: str = "all-MiniLM-L6-v2"):
    """Production-grade embedder for semantically-close failure modes (e.g. a
    correct multi-step extraction vs a hallucinated one, where lexical overlap
    is near total). Returns a callable. Requires `sentence-transformers` and a
    one-time model download (~50MB); runs locally, no API calls.

    NOTE: not exercised in the offline build environment (the model fetch needs
    network access to the model hub). Verified path is tfidf_embedder."""
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(model)
    return lambda texts: st.encode(list(texts), normalize_embeddings=True)


def auto_cluster(texts: list[str], n_clusters: int = 5, random_state: int = 0,
                 embedder=tfidf_embedder) -> np.ndarray:
    """Embed inputs and k-means them into semantic clusters. Swap `embedder`
    for `sentence_transformer_embedder()` when failure modes aren't lexically
    separable -- the FDR-controlled regression scan is only as good as these
    clusters."""
    from sklearn.cluster import KMeans
    n_clusters = max(1, min(n_clusters, len(set(texts))))
    X = embedder(texts)
    return KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state).fit(X).labels_


# --------------------------------------------------------------------------- #
# Demo: the whole on-ramp, end to end.
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    from .diff_engine import gate

    # 1) Pretend this is what your serving + judge already logged: a JSONL file.
    rng = np.random.default_rng(0)
    questions = [
        ("billing", "How do I get a refund for a double charge?"),
        ("billing", "Why was I billed twice this month?"),
        ("billing", "I was overcharged, what now?"),
        ("general", "What are your support hours?"),
        ("general", "How do I reset my password?"),
        ("general", "Where do I update my email?"),
    ]
    records = []
    for cluster, q in questions:
        for ver, base in [("v1", 0.92), ("v2", 0.20 if cluster == "billing" else 0.80)]:
            for rep in range(3):
                score = float(np.clip(base + rng.normal(0, 0.03), 0, 1))
                records.append({"input": q, "version": ver, "cluster": cluster,
                                "replicate": rep, "score": round(score, 3),
                                "response": "...", "judge": "rubric-v1"})
    with open("/tmp/evals.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in records))

    # 2) One call turns those log lines into the gate's inputs.
    sa, sb, cids, meta = load_from_jsonl("/tmp/evals.jsonl", version_a="v1", version_b="v2")
    print("LOADED FROM JSONL")
    print(" ", meta)
    dec = gate(sa, sb, cids, judge_error_sd=0.05, kappa=0.78, alpha=0.05)
    print("  verdict:", dec.verdict, "| CI:", tuple(round(x, 3) for x in dec.delta_ci))

    # 3) Judge harness calibrating itself on a tiny gold set.
    def length_judge(inp, resp):           # a stand-in scorer; swap for an LLM call
        return min(len(resp.split()) / 10, 1.0)
    gold = [{"input": "q", "response": "this is a fairly complete helpful answer here", "human": 0.9},
            {"input": "q", "response": "short", "human": 0.2},
            {"input": "q", "response": "a medium length response that mostly works", "human": 0.7},
            {"input": "q", "response": "no", "human": 0.1}]
    judge = Judge(length_judge, name="length")
    print("\nJUDGE CALIBRATION")
    print(" ", judge.calibrate(gold))

    # 4) Auto-clustering raw inputs.
    labels = auto_cluster([q for _, q in questions], n_clusters=2)
    print("\nAUTO-CLUSTER")
    for (true_c, q), lab in zip(questions, labels):
        print(f"  cluster {lab}  [{true_c:7s}]  {q}")

    # 5) Validation surfaces problems instead of crashing.
    print("\nVALIDATION")
    print(" ", validate_records([{"input": "q", "version": "v1"},          # no score
                                 {"input": "q", "version": "v1", "score": 1.7}]))  # out of range
