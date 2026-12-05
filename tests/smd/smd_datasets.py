"""SMD (Server Machine Dataset) loader and data audit.

Source: github.com/NetManAIOps/OmniAnomaly, folder ``ServerMachineDataset``
(MIT License, NetManAIOps-SMD). Expected location: ``<repo>/SMD/`` with
``train/ test/ test_label/ interpretation_label/`` (gitignored).

Label access discipline (doc/explorations/experiment_plan_smd_phase1.md §5):
``load_train`` / ``load_test`` never touch labels. Labels are reachable only
through ``load_labels`` / ``load_interpretation`` and are imported by the
evaluation stage only (``tests.smd.evaluate``, ``tests.smd.pre_onset``,
``tests.smd.audit``). The benchmark runner does not import them.

Channel semantics: the official repository publishes no names or units for
the 38 dimensions, so channels are referred to as ``ch00`` … ``ch37`` only.
The values are distributed already scaled (observed range ⊂ [0, 1]); the
scaling procedure is not documented by the source.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SMD_ROOT = REPO_ROOT / 'SMD'
SOURCE_REPO = 'https://github.com/NetManAIOps/OmniAnomaly'
SOURCE_COMMIT = '7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4'
N_DIMS = 38


def machine_ids() -> List[str]:
    """All 28 machine ids in natural (group, index) order."""
    names = [p.stem for p in (SMD_ROOT / 'train').glob('machine-*.txt')]

    def key(s: str) -> Tuple[int, int]:
        _, g, i = s.split('-')
        return int(g), int(i)
    return sorted(names, key=key)


def _load_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=',', dtype=np.float64, ndmin=2)


def load_train(machine: str) -> np.ndarray:
    return _load_matrix(SMD_ROOT / 'train' / f'{machine}.txt')


def load_test(machine: str) -> np.ndarray:
    return _load_matrix(SMD_ROOT / 'test' / f'{machine}.txt')


def load_labels(machine: str) -> np.ndarray:
    """(n_test,) int 0/1 point labels. EVALUATION STAGE ONLY."""
    return np.loadtxt(SMD_ROOT / 'test_label' / f'{machine}.txt',
                      dtype=np.int64).ravel()


def load_interpretation(machine: str) -> List[Tuple[int, int, List[int]]]:
    """[(start, end, [dims 1-based])] as published. EVALUATION STAGE ONLY.

    The published ranges are 1-based? — not documented; returned verbatim.
    """
    out = []
    for line in (SMD_ROOT / 'interpretation_label' / f'{machine}.txt'
                 ).read_text().split():
        rng, dims = line.split(':')
        s, e = rng.split('-')
        out.append((int(s), int(e), [int(d) for d in dims.split(',')]))
    return out


def label_events(labels: np.ndarray) -> List[Tuple[int, int]]:
    """Contiguous label==1 runs as half-open [start, end) index pairs."""
    lab = np.asarray(labels).astype(np.int8)
    d = np.diff(np.concatenate([[0], lab, [0]]))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def channel_names() -> List[str]:
    return [f'ch{i:02d}' for i in range(N_DIMS)]


def group_of(machine: str) -> int:
    return int(machine.split('-')[1])


def load_all_shapes() -> Dict[str, Tuple[int, int]]:
    return {m: (len(load_train(m)), len(load_test(m))) for m in machine_ids()}
