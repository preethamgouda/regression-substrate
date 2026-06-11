# Changes — closing the deployment gaps

Four loopholes were raised for moving from a local runnable ZIP to a live
deployment. Here is what changed and what is verified.

## 1. Ephemeral martingale state → persistence boundary  (sequential_gate.py)
`SequentialGate` now takes a pluggable `Backend`. The default is in-memory; in
production you back `append_event` with a durable append-only store (Kafka /
Postgres) and `save_checkpoint`/`load_checkpoint` with a fast cache (Redis)
keyed by `(stream, epoch)`. A cold-booting pod resumes from the checkpoint in
O(1) instead of replaying the whole log, while the log stays the audit source of
truth. **Verified:** a fresh gate sharing a backend resumes a stream's capital
exactly, and `replay()` matches the checkpoint. **Not done here:** the actual
Redis/Postgres `Backend` subclass — it's a drop-in against the documented
interface, but needs your infra to test.

## 2. Gold-set concept drift → rolling gold + drift detection  (gold.py, new)
`RollingGoldSet` (FIFO, oldest labels roll out), `sample_for_labeling` (routes a
random fraction of live traffic to a human queue so the gold set tracks the live
distribution), and `drift_report` (compares judge agreement and error_sd on the
older vs most-recent half at a fixed threshold; flags `drift_warning` or
`judge_inadmissible`). **Verified:** a judge that silently breaks on a new query
type is caught (kappa 1.0 → 0.0, error_sd 0.10 → 0.41). **Not done here:** wiring
the sample queue to a real labeling tool.

## 3. TF-IDF too brittle → pluggable embedder  (ingest.py)
`auto_cluster` now takes an `embedder`. Default `tfidf_embedder` stays offline;
`sentence_transformer_embedder("all-MiniLM-L6-v2")` is a one-line swap for
semantically-close failure modes. **Verified:** the TF-IDF path. **Not done
here:** the sentence-transformer path — the model download needs network access
to the model hub, which this build environment blocks; verified the interface,
not the weights.

## 4. Small-N bootstrap instability → power floor  (diff_engine.py)
`gate()` gained `min_n` (default 30). Below it the gate returns `HOLD`
(insufficient power) instead of risking a `SHIP`/`REGRESSION` on a bootstrap
that underestimates variance. **Verified:** N=8 → HOLD, N=40 → REGRESSION on the
same effect size. The bundled sample (N=6) now reports `underpowered` and relaxes
the floor for illustration only; real data keeps the default 30.
