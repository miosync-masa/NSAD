# tests/smd — SMD Phase 1 (exploratory domain transfer)

Plan: `doc/explorations/experiment_plan_smd_phase1.md` · Results:
`doc/explorations/smd_phase1_results.md` · Additional audit:
`doc/explorations/smd_label_disagreement_audit.md`.

Data: clone github.com/NetManAIOps/OmniAnomaly (commit `7fb0e0a`) and copy
`ServerMachineDataset/*` to `<repo>/SMD/` (gitignored). File hashes:
`results/smd_phase1/smd_file_sha256.txt`.

| module | role |
|---|---|
| `smd_datasets.py` | loaders (train/test label-free; labels only for evaluation) |
| `audit.py` | data audit → `dataset_audit.csv`, `channel_audit.csv` |
| `nsad_wrapper.py` | strict Train/Test wrapper around the unmodified `RegimeAwareDetector`; frozen config; equivalent chunked kernel |
| `test_smd_leakage.py` | leakage / equivalence tests |
| `run_benchmark.py` | label-free prediction generation (one process per machine) |
| `metrics.py`, `evaluate.py` | E1/E2/E4 evaluation |
| `pre_onset.py` | E3 pre-label-onset analysis |
| `baselines.py` | robust Z, Hotelling T², PCA-SPE, Isolation Forest, GMM-only, S1 |
| `label_disagreement.py` | additional label disagreement audit |
| `plots.py` | figures → `doc/figures/smd/` |
| `manifest.py` | `run_manifest.json` |

```bash
python -m tests.smd.audit
python -m pytest tests/smd/test_smd_leakage.py -q
python -m tests.smd.run_benchmark --smoke --workers 1
python -m tests.smd.run_benchmark --workers 4      # ~70 min on 4 cores, ~1 GB/worker
python -m tests.smd.evaluate
python -m tests.smd.pre_onset                       # ~40 min (bootstrap)
python -m tests.smd.baselines
python -m tests.smd.label_disagreement
python -m tests.smd.plots
python -m tests.smd.manifest
```

## Phase 2A — normal structure coverage (exploratory, retrospective label use)

Plan: `doc/explorations/experiment_plan_smd_phase2a.md` · Results:
`doc/explorations/smd_phase2a_results.md`. **Not** the official Train/Test
benchmark: official test labels select label-0 reference blocks and define
the evaluation region. The detector is the Phase 1 frozen configuration;
only the normal reference set changes.

| module | role |
|---|---|
| `phase2a/blocks.py` | chunking, evaluation/guard roles, condition selection (A0/A1/A2/ladder) |
| `phase2a/block_nsad.py` | block-aware fit (no lookback across block boundaries) |
| `phase2a/test_phase2a_integrity.py` | split / leakage / block-equivalence tests |
| `phase2a/make_manifests.py` | block manifest, split audit |
| `phase2a/run_phase2a.py` | per-machine, per-condition fit + prediction |
| `phase2a/evaluate_phase2a.py` | metrics, paired bootstrap, H1–H5, absorption audit, ladder |
| `phase2a/baselines_phase2a.py` | Phase 1 baselines on each reference set |
| `phase2a/plots_phase2a.py`, `phase2a/manifest_phase2a.py` | figures, run manifest |

```bash
python -m pytest tests/smd/phase2a -q
python -m tests.smd.phase2a.make_manifests
python -m tests.smd.phase2a.run_phase2a --smoke
python -m tests.smd.phase2a.run_phase2a --conditions A1 A2 --workers 4             # ~4 h on 4 cores
python -m tests.smd.phase2a.run_phase2a --conditions L10 L25 L50 L75 --workers 4
python -m tests.smd.phase2a.evaluate_phase2a
python -m tests.smd.phase2a.baselines_phase2a
python -m tests.smd.phase2a.plots_phase2a
python -m tests.smd.phase2a.manifest_phase2a
```
