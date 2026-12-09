# Public normal-reference construction (P1-B)

Install the wheel built from this revision (`pip install <wheel>`). This adds a
public construction path; it does not assign a commercial license or a new
release version. The package metadata version remains `0.1.1`; record the source
commit and dependency versions with deployment artifacts.

## Public API

`lambda3_detector.model_builder` exports:

- `ReferenceFitConfig`: immutable fitting settings, including K, percentiles,
  floor holdout, minimum regime support and random seed.
- `fit_frozen_reference(X_ref, *, feature_names, config=None)` →
  `FrozenReferenceBundle`: Gate 1 (`Gate1Reference`), CUSUM and spatial diagnostic
  models, ordered feature names, fitting settings, shared Gate 2 location/scale,
  and separate Gate 1 / Gate 2 history coordinates with aligned regime IDs.
- `FrozenReferenceBundle.create_engine(seed_lookback=True, **settings)` → a fresh
  `NSADStreamingEngine`. Feature order, standardization and history cannot be
  overridden through settings. `seed_lookback=False` starts without reference
  history. Operational settings retain the frozen engine defaults; set the
  actual sampling interval explicitly.
- `fit_context_reference(X_ref, tags_ref, *, feature_names, config=None,
  min_context_ref_frames=200, scale_floor_ratio=0.05)` → `ContextReferenceBundle`,
  a subclass of the existing `ContextConditionedFitBundle` with construction
  metadata. It calls the existing `fit_context_conditioned_bundle` and is
  accepted directly by the unchanged `ContextConditionedNSADEngine`.
- `save_reference(bundle, path)` / `load_reference(path,
  expected_feature_names=...)`: static reference persistence using standard
  pickle. Load only trusted artifacts from a controlled deployment store.
  Expected feature names/order come from the independent deployment manifest.
  These functions do not save mutable Phase 2 engine state or provide its F11
  checkpoint protocol; that remains separate work.

```python
from lambda3_detector.model_builder import (
    fit_frozen_reference, fit_context_reference, save_reference, load_reference,
)
from context_conditioned_nsad.engine import ContextConditionedNSADEngine

names = ("temperature", "bytes_sent")
# X_ref is already in instantaneous/rate units, finite and chronological.
reference = fit_frozen_reference(X_ref, feature_names=names)
engine = reference.create_engine(expected_sampling_interval=10.0)
assert engine.reference_sufficient, engine.reference_hold_reason
save_reference(reference, "reference.pkl")
restored = load_reference("reference.pkl", expected_feature_names=names)

conditional = fit_context_reference(X_ref, causal_tags_ref, feature_names=names)
context_engine = ContextConditionedNSADEngine(
    conditional, expected_sampling_interval=10.0,
)
assert context_engine.reference_sufficient
```

### Reference input and mathematical compatibility

Inputs are float64-compatible two-dimensional arrays with at least 120 rows;
feature names must be distinct nonempty strings matching the column count.
Conditional tags are nonempty strings with one tag per row. Finite contiguous
normal reference data is required. The caller supplies its chronological normal
period and fixed physical units; the API cannot infer temporal continuity from
an array. Do not remove internal missing rows and join disconnected periods.
Select an appropriate contiguous normal period, excluding the leading rate
warmup row; gap-containing/disjoint reference blocks need a separately defined
block calibration contract. Reference sufficiency is also checked by the
engine and is not a guarantee that normal operating modes are covered.

The frozen builder reproduces the V5.2.3 contiguous M0/M1
`build_frozen_unconditioned_engine` arithmetic, including holdout settings,
dead-channel handling, 2,000-frame CUSUM blocks and 512/64-frame history limits.
It does **not** substitute the distinct QA `BlockNSAD.fit_blocks` calibration.
The conditional wrapper retains the existing Phase 2 fitting algorithm. Only
factory metadata is replaced with pickleable public-class constructors; fitted
scorers, thresholds and calibration values are unchanged. Do not mutate fitted
bundles after construction or between streams.

## Name-based causal rates

```python
from lambda3_detector.preprocessing import CausalRateTransformer

rates = CausalRateTransformer(
    feature_kinds={"temperature": "instantaneous", "bytes_sent": "counter"},
    expected_sampling_interval=10.0,
    comm_loss_gap_multiplier=3.5,
    rate_time_unit=1.0,  # timestamps in seconds => bytes per second
)
chunk = rates.process_chunk(
    X_raw, feature_names=names, timestamps=source_times, frame_ids=source_ids,
)
# Persist chunk.comm_loss_events before sending NaN-bearing recovery rows.
# Keep input rows, IDs and timestamps; do not filter out unobservable rows.
result = engine.process_chunk(
    chunk.values, frame_ids=chunk.frame_ids, timestamps=chunk.timestamps,
)
state = rates.get_state()  # detached, bounded, pickleable preprocessing state
# An identically configured new transformer may call rates.set_state(state).
```

Every column must be explicitly classified. No counter inference or positional
column constants are used. A chunk may permute its columns if it supplies the
matching names; the result preserves that order. Before engine ingestion,
ensure it matches the fitted model order (the engine receives unnamed arrays).
The rate unit and classifications must be the same during reference building
and live ingestion and belong in the deployment manifest.

Rates use only the previous received counter sample and actual elapsed time:
`delta / (elapsed / rate_time_unit)`. Irregular sampling is supported. The first
counter row, negative differences (reset/wrap), nonfinite counter endpoints and
nonfinite rates become NaN. A reset becomes the new baseline, so the next finite
nonnegative increment can be observed. Nonfinite gauges invalidate their own
row without discarding other counters' valid baselines. Nonfinite timestamps
invalidate the entire row and the next counter baseline; they do not erase the
last finite timestamp used for gap detection.

Timestamp gaps above `interval * multiplier`, or ID gaps above
`max(3, round(multiplier))`, produce independent `COMM_LOSS_GAP` events **before**
recovery-row NaN conversion. The entire recovery row is unobservable, even for
an instantaneous-only schema. The recovery sample establishes the next rate
baseline. `notify_comm_loss(timestamp, reason=...)` returns an immediate event
for a receiver timeout and invalidates the next received row; a recovery event
may describe the same incident. Deduplicate incident counts in the audit layer.
Keep preprocessing events even on engine versions that also emit gap events.
In a preprocessing event, `timestamp` is a finite number when the row time is
known or `None` (JSON `null`) when an ID gap or a pending timeout produces an
event on a row with NaN, +Inf or −Inf time. `previous_timestamp` retains the last
finite row time, or `None` if no finite time has arrived. The transformer
preserves the row ID, event order and reason. Use
`json.dumps(chunk.comm_loss_events, allow_nan=False)` for the event records.
Ordinary missing rows remain unobservable. Count communication-loss incidents
using the event correlation rules, which pair immediate timeout and recovery
records for the same incident.

Finite timestamps and integer nonnegative IDs must increase strictly. Invalid
shape/schema/order rejects the whole chunk without state mutation. Omitting IDs
uses a continuous local sequence; original source IDs are needed to detect
source-ID gaps. Empty chunks leave state unchanged. Transfer preprocessing state
at the same committed input boundary as engine state and external audit logs;
record the last frame ID and time alongside both snapshots and the audit-log
position. A receiver timeout can be pending across the boundary. Persist its
immediate event, restore the pending preprocessing state, and submit the
recovery row once with the original ID and timestamp.

The core uses checkpoint format `nsad_stateful_streaming_v3`. Select the same
execution path and numerical environment for restore. An engine checkpoint can
carry the fitted models, or `load_checkpoint(fitted_models=...)` can receive
`(reference.gate1, reference.cusum_model, reference.spatial_diag)` again. The
frozen fingerprint checks those models, configuration and feature order. See
the [V5.2.3 operating contract](product_specification_ja.md#11-v523-の演算経路と保存契約).

## Distribution and acceptance

Runtime dependencies follow V5.2.3, including NumPy, Numba, SciPy, scikit-learn,
pandas, PyWavelets, joblib and threadpoolctl. Plotting remains `[viz]`; GPU
remains `[gpu]`. The wheel
includes `context_conditioned_nsad` but excludes its tests and experiments.
The repository URL is corrected; licensing and version declarations are unchanged.

Run:

```sh
python -m pip install -e '.[dev]'
python -m pytest tests/public_api -q
```

The distribution test needs access to the configured package index. It builds
an sdist, builds a wheel from that sdist, installs only that wheel and its core
dependencies into a fresh virtual environment, then uses two isolated Python
processes outside the checkout. It blocks QA/experiment imports, verifies static
model serialization, frozen engine checkpoint continuation, feature mismatch
rejection, conditional HOLD, and preservation of gap/unobservable states. The
cold consumer restores both snapshots at the same frame ID and timestamp, then
compares all continuation outputs and flush records with uninterrupted engines.
Reference tests load the two engine sources independently from the official
V5.2.3 commit and compare numerical calibration, fingerprints and live output
bytes including dead-channel coordinates. The same tests exercise name
permutations, every chunk split, future-suffix perturbations, resets, missing
data and time/ID gaps. In a qualified environment, rerun the acceptance suite
with `NSAD_GATE1_PATH=Optimized` and verify actual route selection.
