"""Output locations for SMD Phase 1."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / 'results' / 'smd_phase1'
PER_MACHINE = RESULTS / 'per_machine'      # gitignored bulky arrays
LOGS = RESULTS / 'logs'
FIGURES = REPO_ROOT / 'doc' / 'figures' / 'smd'
for _p in (RESULTS, PER_MACHINE, LOGS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)
