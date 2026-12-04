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
