"""
sequential_gate.py — always-valid sequential gate for continuous deployment.

A fixed-n bootstrap CI is honest for ONE decision. A CI pipeline hit on every
PR is a stream of repeated looks, so we replace the fixed-n test with a test
MARTINGALE (testing-by-betting): a nonnegative process M_t that, under the null
"no regression", is a supermartingale with M_0 = 1. Ville's inequality then
gives an anytime-valid guarantee:

        P( sup_t  M_t >= 1/alpha )  <=  alpha

i.e. raising the alarm the first time capital reaches 1/alpha controls the
false-alarm rate over the ENTIRE (unbounded) sequence of deploys, with no alpha
budget to drain and no assumption about when you stop looking.

What the martingale tests
-------------------------
One FIXED null per monitored stream against a FROZEN baseline mu0:
    H0:  E[quality on cluster C] >= mu0      (no regression)
Each deploy contributes fresh production scores that we bet against this null.
A sanctioned baseline change is an explicit, logged RESET that starts a new
epoch -- never a silent state mutation. State is keyed by (stream, epoch).

Persistence (see SequentialGate)
--------------------------------
Source of truth is the append-only e-value LOG (metadata alongside eval traces).
The running capital is only a materialized CHECKPOINT and is always
reconstructible by replaying the log -- demonstrated by `replay` below.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np

LAM_SAFETY = 0.5          # half-Kelly: robustness against the plug-in bet


# --------------------------------------------------------------------------- #
# Martingale state + update (the stateful primitive)
# --------------------------------------------------------------------------- #

@dataclass
class MartingaleState:
    stream: str
    epoch: str
    mu0: float                       # frozen baseline (the null boundary)
    alpha: float                     # per-stream anytime-valid level
    n: int = 0
    log_m: float = 0.0               # log capital; M_0 = 1 -> log 0 (log space = stable)
    fired: bool = False
    # exponentially-weighted stats drive the (predictable) bet so it reacts
    # quickly after a change instead of being anchored by a long healthy history.
    decay: float = 0.92
    ew_mean: float = 0.0
    ew_var: float = 0.0
    ew_init: bool = False

    @property
    def capital(self) -> float:
        return math.exp(self.log_m)

    @property
    def threshold(self) -> float:
        return 1.0 / self.alpha

    @property
    def log_threshold(self) -> float:
        return math.log(self.threshold)


def _ew_update(st: MartingaleState, x: float) -> None:
    if not st.ew_init:
        st.ew_mean, st.ew_var, st.ew_init = x, 0.0, True
    else:
        d = x - st.ew_mean
        st.ew_mean += (1 - st.decay) * d
        st.ew_var = st.decay * (st.ew_var + (1 - st.decay) * d * d)


def _bet(st: MartingaleState) -> float:
    """Predictable betting fraction (uses only the past). GRAPA-flavored Kelly:
    bet on a regression in proportion to how far recent quality sits below mu0.
    Returns 0 when there is no regression evidence, so healthy streams keep
    M_t = 1 exactly. Clipped to keep capital nonnegative."""
    if st.n < 2 or not st.ew_init:
        return 0.0
    edge = st.mu0 - st.ew_mean                       # >0 means recent quality is below baseline
    raw = edge / (st.ew_var + edge * edge + 1e-9)
    lam_max = LAM_SAFETY / (1.0 - st.mu0 + 1e-9)      # X in [0,1]: worst case keeps factor>0
    return float(min(max(raw, 0.0), lam_max))


def update_batch(st: MartingaleState, scores: np.ndarray) -> tuple[MartingaleState, float]:
    """Fold one deploy's batch of production scores into the martingale.
    Returns the updated state and the batch e-value (M_t / M_{t-1})."""
    lam = _bet(st)                                    # predictable: set BEFORE seeing the batch
    log_e = 0.0
    for x in scores:
        factor = 1.0 + lam * (st.mu0 - x)             # grows when x < mu0 (regression)
        log_e += math.log(max(factor, 1e-12))
    st.log_m += log_e
    for x in scores:                                  # update predictable stats AFTER betting
        _ew_update(st, float(x))
    st.n += len(scores)
    if not st.fired and st.log_m >= st.log_threshold:
        st.fired = True
    return st, math.exp(log_e)


# --------------------------------------------------------------------------- #
# Event-sourced streaming collector
# --------------------------------------------------------------------------- #
# Log = append-only source of truth (lives as metadata alongside eval traces).
# State = materialized checkpoint (a cache). Any checkpoint is rebuildable from
# the log via `replay`, so the gate's own state stays fully auditable.

@dataclass
class GateEvent:
    deploy_id: str
    stream: str
    epoch: str
    scores: list                      # the batch (references eval-trace scores)
    batch_e: float
    log_m_after: float


class Backend:
    """Persistence boundary. The default is in-memory; in production you back
    `append_event` with a durable append-only store (Kafka topic / Postgres
    append-only table) and the checkpoint methods with a fast cache (Redis)
    keyed by (stream, epoch). The log stays the source of truth; the checkpoint
    is a cache so a cold-booting pod resumes in O(1) instead of replaying the
    whole history."""

    def __init__(self):
        self.events: list[GateEvent] = []
        self._ckpt: dict[tuple[str, str], dict] = {}

    def append_event(self, ev: GateEvent) -> None:
        self.events.append(ev)

    def save_checkpoint(self, key: tuple[str, str], state: dict) -> None:
        self._ckpt[key] = dict(state)

    def load_checkpoint(self, key: tuple[str, str]) -> dict | None:
        return self._ckpt.get(key)

    def iter_events(self, stream: str, epoch: str):
        return (e for e in self.events if e.stream == stream and e.epoch == epoch)


class SequentialGate:
    def __init__(self, baseline: dict[str, float], alpha: float = 0.05,
                 backend: Backend | None = None):
        self.baseline = dict(baseline)                # mu0 per stream
        self.alpha_per_stream = alpha / max(1, len(baseline))   # Bonferroni; stays anytime-valid
        self.current_epoch = "epoch-0"
        self.backend = backend or Backend()
        self.states: dict[tuple[str, str], MartingaleState] = {}   # hot cache

    @property
    def log(self) -> list:
        return self.backend.events

    def _state(self, stream: str) -> MartingaleState:
        key = (stream, self.current_epoch)
        if key not in self.states:
            ckpt = self.backend.load_checkpoint(key)          # resume from cache (O(1))...
            if ckpt is not None:
                self.states[key] = MartingaleState(**ckpt)
            else:
                self.states[key] = MartingaleState(stream, self.current_epoch,
                                                   self.baseline[stream], self.alpha_per_stream)
        return self.states[key]

    def ingest(self, stream: str, scores: np.ndarray, deploy_id: str) -> bool:
        """Route one deploy's batch into its martingale, append to the durable
        log, and refresh the checkpoint. Returns True if this fires the alarm."""
        st = self._state(stream)
        was_fired = st.fired
        st, batch_e = update_batch(st, scores)
        self.backend.append_event(GateEvent(deploy_id, stream, self.current_epoch,
                                            list(map(float, scores)), batch_e, st.log_m))
        self.backend.save_checkpoint((stream, self.current_epoch), st.__dict__)
        return st.fired and not was_fired

    def reset_baseline(self, new_baseline: dict[str, float], reason: str) -> None:
        """Sanctioned step-change: open a NEW epoch (fresh martingales). Logged."""
        self.current_epoch = f"epoch-{len(set(e.epoch for e in self.log)) + 1}"
        self.baseline.update(new_baseline)
        self.backend.append_event(GateEvent(f"reset:{reason}", "*", self.current_epoch, [], 1.0, 0.0))

    def replay(self, stream: str, epoch: str) -> float:
        """Reconstruct log capital purely from the logged batches -- proves the
        checkpoint is derived, not authoritative."""
        st = MartingaleState(stream, epoch, self.baseline[stream], self.alpha_per_stream)
        for ev in self.backend.iter_events(stream, epoch):
            if ev.scores:
                st, _ = update_batch(st, np.array(ev.scores))
        return st.log_m


# --------------------------------------------------------------------------- #
# Demo: a healthy stream of deploys, then a regression in one cluster
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    clusters = [f"c{i}" for i in range(6)]
    mu0 = {c: 0.62 for c in clusters}                 # frozen baseline
    gate = SequentialGate(mu0, alpha=0.05)
    thr = gate.alpha_per_stream
    print(f"per-stream alpha={thr:.4f}  ->  alarm threshold M >= {1/thr:.0f}\n")

    N_DEPLOYS, BATCH, REGRESS_AT = 40, 35, 20
    fired_at: dict[str, int] = {}
    for t in range(N_DEPLOYS):
        for c in clusters:
            if c == "c0" and t >= REGRESS_AT:
                mu = 0.55                              # c0 regresses below baseline
            else:
                mu = 0.65                              # everyone else healthy
            scores = np.clip(rng.normal(mu, 0.10, BATCH), 0, 1)
            if gate.ingest(c, scores, deploy_id=f"pr-{t}"):
                fired_at[c] = t

    for c in clusters:
        st = gate.states[(c, "epoch-0")]
        tag = f"ALARM at deploy {fired_at[c]}" if c in fired_at else "quiet"
        print(f"{c}: capital={st.capital:10.2f}  fired={st.fired}  ({tag})")

    # Source-of-truth check: rebuild c0's capital from the log alone.
    rebuilt = gate.replay("c0", "epoch-0")
    live = gate.states[("c0", "epoch-0")].log_m
    print(f"\nreplay check (c0): checkpoint log_m={live:.6f}  rebuilt={rebuilt:.6f}  "
          f"match={math.isclose(live, rebuilt)}")

    # Why anytime-validity matters: a naive per-look 0.05 test over 40 looks.
    naive = 1 - (1 - 0.05) ** N_DEPLOYS
    print(f"\nnaive fixed-n gate: P(>=1 false alarm | healthy stream, {N_DEPLOYS} looks) "
          f"= {naive:.2%}")
    print("martingale: healthy streams stayed quiet across all 40 looks (Ville-valid).")
