# Trace standard for the regression substrate (OTel-aligned)

This spec maps the diff engine's data contract onto OpenTelemetry, reusing the
official `gen_ai.*` semantic conventions where they exist and adding a dedicated
`eval.*` extension namespace for what they lack. The goal is a vendor-neutral
trace format that round-trips losslessly into the array shapes `gate()` consumes.

## Design principle: reuse, then extend in a separate namespace

The `gen_ai.*` namespace is governed by the OpenTelemetry semantic-conventions
working group and will gain official keys over time. Colonizing it (e.g.
`gen_ai.system.prompt_hash`) risks a future collision and is discouraged by OTel
itself — `gen_ai.system` already denotes the provider ("anthropic", "openai").
We therefore reference official keys and put every new key under `eval.*`, a root
we own. If OTel later standardizes prompt hashing, our keys remain unaffected and
migration is a rename, not a semantic clash.

## Span taxonomy

There are two span kinds. They are emitted at different times by different
processes and bound by a link, never merged.

### 1. Production inference span (synchronous, immutable)

Emitted at request time, one trace per execution. A multi-agent or multi-tool
execution is one trace with multiple child spans — `trace_id` scopes *that
execution*, nothing else. This span carries the input, the version fingerprint,
and the grouping keys, but **never** carries scores or outcome signals: those do
not exist yet and the span is immutable once exported.

Reused official attributes: `gen_ai.request.model`, `gen_ai.request.temperature`,
`gen_ai.request.top_p`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`.

Extension attributes:

| Key | Type | Meaning |
|---|---|---|
| `eval.version.prompt_hash` | string | sha256 of the rendered prompt template |
| `eval.version.system_prompt_hash` | string | sha256 of the system prompt |
| `eval.version.tools_hash` | string | sha256 of the tool/function definitions |
| `eval.version.config_hash` | string | sha256 of decoding config not covered by `gen_ai.request.*` |
| `eval.version.fingerprint` | string | composite sha256 over model + the four hashes + reused `gen_ai.request.*` values; **the partition key a diff runs over** |
| `eval.input_group_id` | string | sha256 of the canonicalized input; **version-independent** so A and B pair on it |
| `eval.replicate.index` | int | 0-based replicate index within this (input_group, fingerprint) cell |
| `eval.replicate.count` | int | k_i for this cell, captured honestly (production k is unbalanced) |

### 2. Evaluation span (asynchronous, separate trace, linked)

Emitted whenever an evaluation arrives — minutes to days later — as its own
short trace. It carries the score and/or outcome signal as attributes and binds
to the production span via a **Span Link**. Multiple evaluation spans may link to
the same production span (LLM judge, human relabel, delayed conversion); each is
independently versioned and queryable.

Span Link target: the production span's `(trace_id, span_id)`.

| Key | Type | Meaning |
|---|---|---|
| `eval.link.type` | string | relationship of the link; always `"evaluates"` |
| `eval.score` | double | judge quality score in [0, 1] |
| `eval.judge.model` | string | judge identity (needed for the κ-admissibility gate) |
| `eval.judge.kappa` | double | judge–human agreement on the current gold set |
| `eval.judge.error_sd` | double | judge measurement-error SD; fed into the bootstrap |
| `eval.signal.user_feedback` | string | e.g. `thumbs_up` / `thumbs_down` |
| `eval.signal.retried` | bool | did the user regenerate (a frustration replicate) |
| `eval.signal.outcome` | string | downstream business outcome, e.g. `converted` |
| `eval.cluster_id` | int | semantic cluster, an offline enrichment keyed by input_group |
| `eval.ts` | string | when this evaluation was produced (provenance) |

## Why Span Links and not Span Events for async data

A Span Event is an annotation within a span's lifetime; the span is immutable
after export, so an event cannot be appended to a production span that has
already closed. Delayed evaluations must therefore live on new spans, bound back
by links. Beyond that hard constraint, links let a single production span
accumulate N independently-versioned evaluations over time, each with its own
judge provenance — which the κ-admissibility check in the engine requires.

## Replicate grouping without conflating agent steps

`trace_id` scopes one execution and may contain many spans (planner → tool →
synthesizer). Two genuine replicates of the same logical input are two *separate*
executions and therefore two *separate* traces. They are bound not by `trace_id`
but by a shared `eval.input_group_id`. The id is a content hash of the
canonicalized input and is deliberately independent of the version fingerprint,
so the same logical input evaluated under version A and version B lands in the
same group and the two versions pair correctly. For deliberate offline replicate
runs the id may instead be assigned explicitly by the experiment harness.

## Outcome signals over time

Signals (`eval.signal.*`) are themselves evaluation spans — a conversion that
lands a week later is just another linked span. This means the substrate captures
the *full timeline* of how an interaction was judged, not a single snapshot, and
the engine can choose which signal tier to gate on per the trust ordering
(programmatic check > production outcome > judge score).

## Round-trip into the engine

A collector resolves the links into a join keyed by `eval.input_group_id` and
`eval.version.fingerprint`, producing, for any two fingerprints A and B over their
shared inputs: `scores_a` and `scores_b` of shape (N, k), and `cluster_ids` of
shape (N,). Because production `k_i` is unbalanced, the materializer reports the
imbalance and (for now) balances to a common k; the principled fix is the
inverse-variance weighting tracked as engine debt. The exporter contract in
`otel_exporter.py` implements exactly this transformation and feeds it to
`gate()`.