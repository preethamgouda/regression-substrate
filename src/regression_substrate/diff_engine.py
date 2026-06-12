"""
diff_engine.py — reference implementation of the statistical diff engine.

This is the core gate for a regression substrate for probabilistic software:
given evaluation scores for a current version A and a candidate version B over
the SAME captured inputs (paired design), decide whether B can ship, must be
held, or is an outright regression — accounting for input difficulty, judge
measurement noise, and within-version (token) sampling variance — and localize
regressions to semantic clusters under FDR control.

Data model
----------
scores_a, scores_b : np.ndarray of shape (N, k)
    Judge quality scores in [0, 1]. N inputs, k replicate samples per input per
    version (k > 1 is what lets us separate token noise from real difference).
cluster_ids : np.ndarray of shape (N,)
    Integer semantic-cluster label per input.
judge_error_sd : float
    Std-dev of the judge's measurement error, ESTIMATED FROM A HUMAN GOLD SET
    (not assumed). Propagated through the bootstrap so an unreliable judge
    widens the interval instead of silently passing the gate.
kappa : float
    Judge–human agreement (Cohen's kappa) on the gold set. Used only as an
    admissibility diagnostic: below kappa_min the judge cannot gate at all.

All statistics are deliberately explicit rather than delegated to a black-box
fitter, so each variance component is auditable.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
# 1. Variance components (mixed-effects view of the paired delta)
# --------------------------------------------------------------------------- #
# Model:  score[v, i, r] = mu + tau_v + u_i + (tau*u)_{v,i} + e_{v,i,r}
#   tau_v        fixed version effect (the thing we want: tau_B - tau_A)
#   u_i          random input effect    ~ N(0, sigma_input^2)
#   (tau*u)_{vi} version x input interaction (where regressions live)
#   e_{v,i,r}    residual token noise    ~ N(0, sigma_resid^2)
#
# In a PAIRED design the per-input delta cancels u_i and mu, leaving the
# interaction plus averaged residuals. That is the estimator we actually gate
# on; the residual variance is estimated separately so we can report the
# signal-to-noise ratio explicitly ("variance-components filtering").

@dataclass
class VarianceComponents:
    delta_hat: float          # estimated tau_B - tau_A (mean paired delta)
    se_delta: float           # standard error of delta_hat
    sigma_resid2: float       # within-(version,input) token-noise variance
    interaction_var: float    # structural version x input variance (>=0)
    snr: float                # |delta_hat| / sqrt(interaction_var + tiny)


def _as_ragged(scores) -> list[np.ndarray]:
    """Accept either a balanced (N, k) array or a list of variable-length 1D
    arrays (one per input, length k_i) and normalize to a list of 1D arrays."""
    if isinstance(scores, np.ndarray) and scores.ndim == 2:
        return [scores[i] for i in range(scores.shape[0])]
    return [np.asarray(s, dtype=float) for s in scores]


def _pooled_residual_var(cells: list[np.ndarray]) -> tuple[float, float]:
    """Token-noise variance pooled across cells, weighted by df = k_i - 1.
    Cells with k=1 contribute zero df (no internal info) but are not dropped
    elsewhere. Returns (sigma_resid2, total_df)."""
    num = den = 0.0
    for arr in cells:
        if len(arr) >= 2:
            num += (len(arr) - 1) * arr.var(ddof=1)
            den += (len(arr) - 1)
    return (num / den if den > 0 else 0.0), den


def variance_components(scores_a, scores_b) -> VarianceComponents:
    A, B = _as_ragged(scores_a), _as_ragged(scores_b)
    N = len(A)
    kA = np.array([len(a) for a in A], dtype=float)
    kB = np.array([len(b) for b in B], dtype=float)
    mA = np.array([a.mean() for a in A])
    mB = np.array([b.mean() for b in B])
    d = mB - mA                                        # per-input paired delta

    # (1) df-weighted pooled token-noise variance across all cells of A and B.
    sigma_resid2, total_df = _pooled_residual_var([*A, *B])

    # (2) per-input measurement variance of d_i from token noise.
    v = sigma_resid2 * (1.0 / kA + 1.0 / kB)           # (N,)

    if total_df == 0:                                  # no replicate info anywhere
        delta_hat = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(N))
        tau2 = float(max(0.0, d.var(ddof=1)))
        return VarianceComponents(delta_hat, se, sigma_resid2, tau2,
                                  abs(delta_hat) / np.sqrt(tau2 + 1e-12))

    # (3) DerSimonian-Laird estimate of between-input (interaction) variance.
    w0 = 1.0 / np.maximum(v, 1e-12)                    # fixed-effect weights
    delta_fe = np.sum(w0 * d) / np.sum(w0)
    Q = np.sum(w0 * (d - delta_fe) ** 2)               # Cochran's Q
    C = np.sum(w0) - np.sum(w0 ** 2) / np.sum(w0)
    tau2 = max(0.0, (Q - (N - 1)) / C) if C > 0 else 0.0

    # (4) random-effects inverse-variance weights: keep low-k inputs, trust
    #     them proportionally to their precision (never truncate).
    w = 1.0 / (tau2 + v)
    delta_hat = float(np.sum(w * d) / np.sum(w))
    se_delta = float(np.sqrt(1.0 / np.sum(w)))
    snr = abs(delta_hat) / np.sqrt(tau2 + 1e-12)
    return VarianceComponents(delta_hat, se_delta, sigma_resid2, float(tau2), snr)


# --------------------------------------------------------------------------- #
# 2. Bootstrap CI that wraps judge resampling
# --------------------------------------------------------------------------- #
# Cluster (input-level) bootstrap so the CI reflects input sampling, AND inject
# judge measurement noise on every scored output so the CI also reflects judge
# unreliability. An unreliable judge (large judge_error_sd) widens the interval
# and prevents a confident ship — by construction, not by a hand-tuned fudge.

def bootstrap_delta_ci(
    scores_a,
    scores_b,
    judge_error_sd: float,
    alpha: float = 0.05,
    n_boot: int = 5000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, np.ndarray]:
    rng = rng or np.random.default_rng(0)
    A, B = _as_ragged(scores_a), _as_ragged(scores_b)
    N = len(A)
    kA = np.array([len(a) for a in A], dtype=float)
    kB = np.array([len(b) for b in B], dtype=float)
    mA = np.array([a.mean() for a in A])
    mB = np.array([b.mean() for b in B])

    # Random-effects weights from the full-data fit (held fixed across boots).
    comp = variance_components(A, B)
    v = comp.sigma_resid2 * (1.0 / kA + 1.0 / kB)
    w = 1.0 / (comp.interaction_var + v + 1e-12)

    # Judge noise on a CELL MEAN is Gaussian with variance sd^2 / k_i, so we
    # perturb means directly instead of every score: same distribution, fully
    # vectorizable, and low-k cells correctly carry MORE judge uncertainty.
    idx = rng.integers(0, N, size=(n_boot, N))
    seA = judge_error_sd / np.sqrt(kA[idx])
    seB = judge_error_sd / np.sqrt(kB[idx])
    da = mA[idx] + rng.normal(0, 1, idx.shape) * seA
    db = mB[idx] + rng.normal(0, 1, idx.shape) * seB
    dd = db - da
    ww = w[idx]
    boot = np.sum(ww * dd, axis=1) / np.sum(ww, axis=1)

    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), boot


# --------------------------------------------------------------------------- #
# 3. Multiplicity control across clusters: BH (fixed-n) and e-BH (sequential)
# --------------------------------------------------------------------------- #

def benjamini_hochberg(pvalues: np.ndarray, alpha: float) -> np.ndarray:
    """Return boolean mask of rejected hypotheses. FDR <= alpha under
    independence / positive dependence (PRDS)."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    thresh = alpha * (np.arange(1, m + 1) / m)
    passed = ranked <= thresh
    reject = np.zeros(m, dtype=bool)
    if passed.any():
        kmax = np.max(np.where(passed)[0])           # largest rank that passes
        reject[order[: kmax + 1]] = True
    return reject


def p_to_e(p: np.ndarray, kappa: float = 0.5) -> np.ndarray:
    """Calibrate p-values to e-values with the kappa-calibrator
    e = kappa * p**(kappa - 1), valid for any p (integrates to 1 under H0)."""
    return kappa * np.power(np.clip(p, 1e-12, 1.0), kappa - 1.0)


def e_bh(evalues: np.ndarray, alpha: float) -> np.ndarray:
    """e-BH (Wang & Ramdas 2022). FDR <= alpha under ARBITRARY dependence and
    valid under optional stopping — the version to use when the gate is hit
    repeatedly over many deploys."""
    m = len(evalues)
    order = np.argsort(-evalues)                      # decreasing
    ranked = evalues[order]
    crit = m / (alpha * np.arange(1, m + 1))          # threshold per rank
    passed = ranked >= crit
    reject = np.zeros(m, dtype=bool)
    if passed.any():
        kmax = np.max(np.where(passed)[0])
        reject[order[: kmax + 1]] = True
    return reject


# --------------------------------------------------------------------------- #
# 4. Cluster regression scan
# --------------------------------------------------------------------------- #
# For each cluster, one-sided test of H0: delta >= 0 (B not worse) vs
# H1: delta < 0 (regression). Small p = strong regression evidence. Then apply
# BH (fixed-n) or e-BH (sequential) across clusters to control false flags.

def paired_permutation_p(
    d: np.ndarray, n_perm: int = 10000, rng: np.random.Generator | None = None
) -> float:
    """One-sided sign-flip permutation p-value for H1: mean(d) < 0 (regression).
    Under H0 the paired delta is symmetric about 0, so each sign is exchangeable.
    Distribution-free -- the correct test for small clusters where the normal
    approximation throws false positives. (+1 correction keeps it valid.)"""
    rng = rng or np.random.default_rng(0)
    obs = d.mean()
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(d)))
    perm_means = (signs * d).mean(axis=1)
    return float((1 + np.sum(perm_means <= obs)) / (1 + n_perm))


@dataclass
class ClusterResult:
    cluster_id: int
    n: int
    delta: float
    p_value: float
    e_value: float
    flagged_regression: bool = False


def cluster_scan(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    cluster_ids: np.ndarray,
    alpha: float = 0.10,
    mode: str = "fixed",          # "fixed" -> BH ; "sequential" -> e-BH
    e_kappa: float = 0.5,
    small_n: int = 30,            # below this, use the permutation test
    n_perm: int = 10000,
    rng: np.random.Generator | None = None,
) -> list[ClusterResult]:
    rng = rng or np.random.default_rng(0)
    A, B = _as_ragged(scores_a), _as_ragged(scores_b)
    d_i = np.array([b.mean() - a.mean() for a, b in zip(A, B)])
    results: list[ClusterResult] = []

    for c in np.unique(cluster_ids):
        d = d_i[cluster_ids == c]
        n = len(d)
        if n < 3:                                     # too small to test at all
            results.append(ClusterResult(int(c), n, float(d.mean()) if n else 0.0,
                                         1.0, p_to_e(np.array([1.0]), e_kappa)[0]))
            continue
        if n < small_n:                               # distribution-free fallback
            p = paired_permutation_p(d, n_perm=n_perm, rng=rng)
        else:                                         # normal approximation
            se = d.std(ddof=1) / np.sqrt(n)
            p = 0.0 if (se == 0 and d.mean() < 0) else (
                1.0 if se == 0 else float(stats.norm.cdf(d.mean() / se)))
        results.append(ClusterResult(int(c), n, float(d.mean()), p,
                                     float(p_to_e(np.array([p]), e_kappa)[0])))

    pvals = np.array([r.p_value for r in results])
    if mode == "sequential":
        reject = e_bh(np.array([r.e_value for r in results]), alpha)
    else:
        reject = benjamini_hochberg(pvals, alpha)
    for r, rej in zip(results, reject):
        r.flagged_regression = bool(rej)
    return results


# --------------------------------------------------------------------------- #
# 5. Top-level gate
# --------------------------------------------------------------------------- #

@dataclass
class GateDecision:
    verdict: str                              # SHIP | HOLD | REGRESSION | JUDGE_INADMISSIBLE
    delta_ci: tuple[float, float]
    components: VarianceComponents | None
    flagged_clusters: list[int] = field(default_factory=list)
    note: str = ""


def gate(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    cluster_ids: np.ndarray,
    judge_error_sd: float = 0.0,
    kappa: float = 1.0,
    alpha: float = 0.05,
    margin: float = 0.0,            # superiority margin on the delta
    kappa_min: float = 0.4,
    min_n: int = 30,                # below this, no SHIP/REGRESSION -- insufficient power
    mode: str = "fixed",
    rng: np.random.Generator | None = None,
) -> GateDecision:
    # (a) Judge must be admissible before it is allowed to gate anything.
    if kappa < kappa_min:
        return GateDecision("JUDGE_INADMISSIBLE", (float("nan"), float("nan")), None,
                            note=f"kappa={kappa:.2f} < kappa_min={kappa_min}; recalibrate judge.")

    # (b) Power floor, handled ASYMMETRICALLY. At small N the bootstrap
    #     underestimates variance, so we never trust it to SHIP. But the danger
    #     is one-sided: a consistent, large negative delta is a real catastrophe
    #     even at small N, and the EXACT sign-flip permutation test (which does
    #     not depend on the bootstrap) can certify it. A significant *improvement*
    #     at small N is NOT shippable -- a tiny sample can't represent the input
    #     distribution (an external-validity failure, not a power failure). So:
    #     regression -> flag it; everything else -> HOLD. (Below ~N=5 the
    #     permutation p floor of 1/2^N exceeds alpha, so this correctly falls
    #     through to HOLD on its own.)
    n_inputs = len(_as_ragged(scores_a))
    if n_inputs < min_n:
        comp = variance_components(scores_a, scores_b)
        lo, hi, _ = bootstrap_delta_ci(scores_a, scores_b, judge_error_sd, alpha, rng=rng)
        A, B = _as_ragged(scores_a), _as_ragged(scores_b)
        d = np.array([b.mean() - a.mean() for a, b in zip(A, B)])
        p_reg = paired_permutation_p(d, rng=rng)        # H1: mean(d) < 0
        if d.mean() < 0 and p_reg < alpha:
            return GateDecision("REGRESSION", (lo, hi), comp,
                                note=f"small-N catastrophic regression caught by exact "
                                     f"permutation test: N={n_inputs}, p={p_reg:.3f} < alpha={alpha}.")
        return GateDecision("HOLD", (lo, hi), comp,
                            note=f"insufficient power: N={n_inputs}; need {min_n - n_inputs} more "
                                 f"paired inputs to reach the power floor (min_n={min_n}). "
                                 f"Permutation p={p_reg:.3f} is not a clear regression, and a "
                                 f"small sample cannot certify a ship.")

    comp = variance_components(scores_a, scores_b)
    lo, hi, _ = bootstrap_delta_ci(scores_a, scores_b, judge_error_sd, alpha, rng=rng)

    if lo > margin:
        verdict = "SHIP"
    elif hi < 0:
        verdict = "REGRESSION"
    else:
        verdict = "HOLD"

    # (b) Localized regressions are reported even when the overall verdict ships.
    clusters = cluster_scan(scores_a, scores_b, cluster_ids, alpha=2 * alpha, mode=mode, rng=rng)
    flagged = [r.cluster_id for r in clusters if r.flagged_regression]
    if flagged and verdict == "SHIP":
        verdict = "SHIP_WITH_FLAGS"

    return GateDecision(verdict, (lo, hi), comp, flagged,
                        note=f"snr={comp.snr:.2f}, token-noise var={comp.sigma_resid2:.4f}")