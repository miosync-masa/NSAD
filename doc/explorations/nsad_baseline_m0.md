# M0 — the NSAD baseline frozen before Adaptive Two-Stage Gate development

**Purpose.** Stage 0 of the two-stage gate development plan requires that the NSAD *as it stands
before any gate work* be fixed as the comparison arm, with its provenance recorded, so that every
later claim of the form "the two-stage gate improves X" has a definite thing it improves on. This
document is that record. It is **M0** in the Stage 6 comparison table.

It records what was run, on what, with which code and settings, what the outputs are and where, how
to reproduce them, what was *not* kept, and what is unresolved. It adds no result and no
interpretation: those are in `m100_phase2_results.md`.

**Nothing in M0 may be modified by gate development.** The frozen core, the two frozen plans, the
result documents, the published CSV/JSON outputs and the test suites below are the baseline. Gate
work is an independent extension; where it needs different behaviour it adds a path, it does not
edit M0.

---

## 1. Code: the frozen engine and the commits that fix it

**Frozen core.** `tests/smd/nsad_wrapper.FROZEN_CONFIG`, reached through
`tests/smd/phase2a/block_nsad.BlockNSAD`:

```python
FROZEN_CONFIG = dict(
    K='auto', K_max=5, mask_margin=50, margin_adaptive=False,
    margin_max=300, margin_max_exclusion_ratio=0.4,
    margin_recovery_window=30, margin_variance_ratio=2.0,
    percentile=99.0, threshold_method='trimmed_percentile',
    iqr_k=3.0, mad_k=2.5, trim_fraction=0.01, cap_ratio=5.0,
    cap_quantile=90.0, cap_min_regime_size=300,
    normalize=True, random_state=0, min_frames_per_regime=50,
    unknown_ll_percentile=0.5, calibrate_combined=True,
    floor_holdout_fraction=None, floor_reduce_dims=None,
)
```

**Six scorers, in the frozen bit order** (`tests/m100/phase1/cofire.BITS`): `jump`, `gradual`,
`drift`, `recon`, `kernel`, `struct` — bits 0 … 5. Bit 6 of the 128-state view is `unknown`.

**The combined score** is `combined[i] = max_s (raw_s / thr_s[k]) / tau[k]`, so a scorer's
`ratio_norm ≥ 1` is exactly the statement that it could have raised the alarm on its own. The
published per-frame `state` is **ternary** — `np.where(unknown, 2, binary)`, i.e. 0 normal, 1 alarm,
2 unknown — and is **not** a bitmask. Reading it as one was the error recorded as D1 of the Phase 2
plan; two tests now pin the encoding.

**Commits.** The baseline is the repository at **`11aecd5`** (merge of pull request #14 into `main`).
The commits that produced it, newest last:

| commit | what it fixed into the baseline |
|---|---|
| `880cedd` | the Phase 2 package and the frozen Rack 30 plan |
| `31bae15` | condition P2-A, the D12 gate, deviations D1 and D2 |
| `f51559c` | the two-stage gate exploration document (no implementation) |
| `6d19d5c` | the inventory correction: `features/` and `Lambda3ZeroShotDetector` |
| `3ab78b1` | Addendum A — re-integration, the gauge and identity verifications, the audit plan |
| `973dd3a` | condition P2-I, the D12 gate on it, deviation D3 |

A later commit adds deviation D4 and the consistency corrections of §1 of the development
instruction; it changes documents and one test, no engine code and no result file.

**Environment.** Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, scikit-learn 1.9.1,
numba 0.68.1, pyarrow 26.0.1. CPU only; no GPU path was exercised in Phase 2.

---

## 2. Settings: the split, the rules and the budgets

All of these are literals in `tests/m100/phase2/data_p2.py` and are asserted by tests, not
recomputed at run time.

| | value | where |
|---|---|---|
| rack | 30, nodes 601–604 and 606–619 (18) | `RACK`, `NODES` |
| grid | 15 min, 89,608–89,610 windows per node | `STEP` |
| features | the 20 core features of Phase 1, imported as the same objects | `FEATS` |
| `B_CAL` | 2021-12-12 00:00 UTC | `B_CAL` |
| `B_EVAL` | 2022-05-02 00:00 UTC | `B_EVAL` |
| guard | 7 days each side of both boundaries | `GUARD` |
| normal-candidate buffer | 6 h from any absent/anomalous/unlabelled/incomplete frame | `NORMAL_BUFFER` |
| normal-candidate minimum run | 24 h | `NORMAL_MIN_LEN` |
| block length / minimum | 384 frames / 96 frames | `BLOCK`, `MIN_BLOCK` |
| sampler strata, seed | 10, `SEED_BLOCKS` | `N_STRATA`, `SEED_BLOCKS` |
| minimum evaluation run | 8 frames | `nsad_rack30.MIN_RUN` |

The split was derived by the frozen rule — 60 % and 80 % quantiles of pooled normal-candidate frame
times, floored to 00:00 UTC, with the 7-day guard — from 1,151,318 pooled normal candidates, and a
test re-derives both constants from the raw files and asserts the literals.

**Budgets**, keeping the two counts apart as deviation D4 requires:

| | node 615 | the other 17 | total |
|---|---|---|---|
| reference-period normal candidates | 14,187 | 35,253 – 42,760 | 677,512 |
| of those, frames a fit consumes | 14,062 | 34,767 – 42,276 | **669,102** |

`compact` (P2-A) draws an equal quota of **2,128 frames per node**, 41,176 in total, as whole blocks
through the 10-stratum sampler at the frozen seed. `all` (P2-I) is the 669,102 above.

---

## 3. Calibration values: what was kept, and what was not

**This is a gap in the baseline and is recorded as one rather than closed.**

What is persisted per frame is the **normalised** scorer output — `ratio_<class> = raw_s / thr_s[k] /
tau[k]` in `cache/nsad_scorers_<cond>.parquet` — together with the ternary `state`, `binary` and
`unknown` in `cache/nsad_eval_<cond>.parquet`. That is enough to reconstruct every firing pattern,
every co-firing count and the whole D12 gate, and it is what the published results rest on.

What is **not** persisted for Phase 2 is the fitted model itself: the per-regime thresholds
`thr_s[k]`, the combined scales `tau[k]`, the regime assignment and the GMM parameters. Phase 1 wrote
models to `results/m100_phase1/models/` (gitignored); Phase 2's `nsad_rack30.py` does not write
models at all. The absolute thresholds are therefore **not recoverable from the kept artefacts**.

They are reproducible, because the configuration, the data, the split, the budgets and
`random_state=0` are all fixed — but reproducing them requires a refit (380 s for P2-A, 5,764 s for
P2-I). The development instruction excludes new fits from the Rack 30 completion condition, so **no
refit was run to close this gap**, and it is carried into gate development as an open item: any
Stage 6 comparison that needs absolute thresholds rather than ratios must refit M0 first, and must
say so.

---

## 4. Results: the published outputs and their hashes

In `results/m100_phase2/`, tracked in git at `11aecd5`:

| file | rows | sha256 (first 16) |
|---|---|---|
| `nsad_summary_P2-A.json` | — | `63e2bd52b6daa8b8…` |
| `nsad_summary_P2-I.json` | — | `06cb35a7b15529eb…` |
| `nsad_profile_P2-A.csv` | 37 | `a2afc67f99528817…` |
| `nsad_profile_P2-I.csv` | 37 | `8bf193e892da7983…` |
| `firing_state_retention_P2-A.csv` | 2,070 | `f5de10cdfe218954…` |
| `firing_state_retention_P2-I.csv` | 2,070 | `0613ca0f92bc3deb…` |
| `firing_state_flux_bias_pairs_P2-A.csv` | 414 | `b7c12eb81b585dc7…` |
| `firing_state_flux_bias_pairs_P2-I.csv` | 414 | `726e9904379689e5…` |
| `eval_grid_census_P2-A.csv` | 18 | `7dd93d157d4871f3…` |
| `eval_grid_census_P2-I.csv` | 18 | `7dd93d157d4871f3…` |

The two census files are byte-identical, which is itself a recorded fact: **the two conditions scored
the same 239,320 of 246,962 evaluation frames**, with the same hole census (0 absent, 7,624
feature-incomplete, 18 in a run shorter than `MIN_RUN`). The comparison arms share an evaluation
frame set exactly.

**Headline numbers of the baseline**, for M0 in the Stage 6 table:

| | P2-A (shared) | P2-I (per node) |
|---|---|---|
| reference frames | 41,176 | 669,102 |
| `K` | 5 | 5, except node 612 `K=4` |
| fit / inference / total | 380 s / 888 s / 1,273 s | 5,764 s / 857 s / 6,627 s |
| peak RSS | 2,275 MB | 2,429 MB |
| frames scored | 239,320 / 246,962 (0.9691) | identical |
| binary rate | 0.04496 | 0.03244 |
| unknown rate | 0.019672 | 0.012059 |
| distinct 6-bit firing patterns | 17 | 16 |
| co-firing frames (≥ 2 bits) | 194 | 406 |
| `drift` firings | **0** | **0** |

---

## 5. Caches: provenance of the regenerable artefacts

`results/m100_phase2/cache/` is gitignored, as the standing constraint requires. It is **not** part
of the baseline's tracked state, but its provenance is recorded so that a later run can be told apart
from this one:

| file | bytes | built | sha256 (first 16) |
|---|---|---|---|
| `node601 … node619.parquet` (18) | 3.35 – 4.91 MB | 2026-12-06 09:46 UTC | see `nsad_baseline_m0_cache_sha256.txt` |
| `nsad_eval_P2-A.parquet` | 7,143,042 | 2026-12-06 10:08 UTC | `c09f998323011f8d…` |
| `nsad_scorers_P2-A.parquet` | 28,925,960 | 2026-12-06 10:08 UTC | `dfe25d71662596ed…` |
| `nsad_eval_P2-I.parquet` | 7,141,484 | 2026-12-06 12:01 UTC | `ed2973fa48f17d8a…` |
| `nsad_scorers_P2-I.parquet` | 28,929,632 | 2026-12-06 12:01 UTC | `91eeeca9404fd00c…` |

The per-node caches are a deterministic function of the raw rack-30 files and `data_p2.build_node`;
the four scored caches are a function of those, the frozen config and the budgets. The raw files
under `M100/` are gitignored and are not reproduced by this repository.

Node 615's cache is the smallest at 3.35 MB against 4.42 – 4.91 MB, which is the same
data-availability fact as everywhere else in this baseline: 49,291 of 89,610 grid rows present.

---

## 6. Reproduction

From the repository root, with the rack-30 raw files under `M100/anomaly_7541722/rack30/`:

```bash
PYTHONPATH=. python -m tests.m100.phase2.data_p2 --freeze
```

```bash
PYTHONPATH=. python -m tests.m100.phase2.nsad_rack30 P2-A
```

```bash
PYTHONPATH=. python -m tests.m100.phase2.retention_firing P2-A
```

```bash
PYTHONPATH=. python -m tests.m100.phase2.nsad_rack30 P2-I
```

```bash
PYTHONPATH=. python -m tests.m100.phase2.retention_firing P2-I
```

The `--freeze` call re-derives `B_CAL` and `B_EVAL` and prints them; it writes no result and is the
pre-registration check, not a step the inference needs. Total wall time for the two conditions on
this container was 7,900 s plus the gate runs.

---

## 7. Permanent tests that hold the baseline

| suite | tests |
|---|---|
| `tests/m100/phase2/test_phase2.py` | 14 |
| `tests/m100/phase2_prep/test_phase2_prep.py` | 9 |
| `tests/core/test_gate2_candidate_identities.py` | 9 |
| `tests/m100/phase0/test_m100_phase0.py`, `tests/m100/phase1/test_m100_phase1.py`, `tests/m100/phase1/test_scorer_identities.py` | the Phase 0/1 surface |
| `tests/core/` — `test_combined_calibration`, `test_commissioning`, `test_cycle_phase`, `test_floor_guardrails`, `test_scorer_statelessness`, `test_unknown_regime`, `test_vibration_adapter` | the frozen engine's own invariants |

`PYTHONPATH=. python -m pytest tests/core tests/m100 -q` at `11aecd5` plus the D4 corrections:
**101 passed in 378 s**. That is the baseline's green state; a gate-development change that turns any
of them red has moved M0 and must be reverted, not accommodated.

What the Phase 2 suite pins, beyond arithmetic: that Phase 1's definitions are imported as the *same
objects* rather than copied; that no module in `tests/m100/phase2/` reads
`results/m100_phase1/`; that no evaluation frame enters any estimated quantity; that the guard is at
least the lookback; that `published_state` is ternary and not a bitmask; that `firing_pattern` is the
six ratios in the frozen bit order; that the split is reproduced by the frozen rule from labels and
availability alone; and that node 615's reference deficit is a property of the raw files, with both
counts of D4 pinned.

---

## 8. Unresolved, carried into gate development

These are preserved as open, not closed by further exploration. §1 of the development instruction
requires that the completion condition not move to accommodate them.

1. **Node 615 — reference insufficiency versus equipment deviation.** 343 of P2-I's 406 co-firing
   frames are on the one node whose fit input is a third of its peers'. The two explanations are not
   separable from the two frozen conditions. The reference-subsample control is named, is not in the
   frozen plan, and was not run; it would vary reference *volume* only and on its own settles
   neither presence nor absence of a deviation. **No conclusion about node 615's equipment state is
   recorded anywhere in the baseline, and none is to be added.**
2. **The recovery-order question is not answerable on Rack 30 at 15-min resolution.** Rack 0's field
   gave 1,271 composite `recon ∧ struct` runs; Rack 30 gives 16 under P2-A and 23 under P2-I, 17 of
   the 23 on node 615. The limit is count, and on the 17 common nodes the co-firing count *falls*
   under per-node modelling, 189 → 63.
3. **The D12 verdict is scoped.** It covers the three state views, the six lags, the one estimator
   pair, this split and these two conditions. It does not remove the uncertainty on states below the
   200-frame floor: "count-limited, not bias-limited" means the data cannot decide, not that the bias
   is small.
4. **Q4-C**, the mechanism study of the scorer response-characteristic proposal, is unexecuted and is
   not merged with any Rack 30 observation.
5. **Absolute calibration values are not persisted** (§3).
6. Three Phase 1 items remain flagged and unacted: `plots_p1.fig14_cost` guards on a `model_bytes`
   column the profile does not carry (it records `bytes_per_node`), leaving a panel blank (Phase 1
   D14); the §12 single-event node-2 timeline; and `subsystem_individual_vs_shared.csv` and
   `power_off_recovery.csv`, both published and unread.
7. The 7,624 feature-incomplete evaluation frames are not characterised by cause here.

---

## 9. What M0 does not claim

SOTA; physical fault diagnosis; causality; online acquisition of normality; production readiness. No
confirmed diagnosis of any fault. No detection metric against Nagios labels. The two-stage gate's
improvement of false positives or false negatives is a **hypothesis**, and M0 exists so that it can
be tested rather than assumed.
