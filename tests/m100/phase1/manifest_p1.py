"""M100 Phase 1 — computational profile and run manifest.

Usage::  python -m tests.m100.phase1.manifest_p1
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp
from tests.smd.nsad_wrapper import FROZEN_CONFIG

LOGS = dp.RES / 'logs'


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def profile() -> pd.DataFrame:
    """Timings from the run logs, plus model and calibration-record sizes."""
    rows = []
    for p in sorted(LOGS.glob('nsad_profile_*.csv')):
        d = pd.read_csv(p)
        cond = p.stem.replace('nsad_profile_', '')
        rows.append(dict(stage='nsad_full', condition=cond,
                         fit_seconds=float(d[d.stage == 'fit'].seconds.sum()),
                         inference_seconds=float(d[d.stage == 'inference'].seconds.sum()),
                         models=int((d.stage == 'fit').sum())))
    for p in sorted(dp.RES.glob('nsad_profile_*.csv')):
        d = pd.read_csv(p)
        cond = p.stem.replace('nsad_profile_', '')
        rows.append(dict(stage='nsad_full', condition=cond,
                         fit_seconds=float(d[d.stage == 'fit'].seconds.sum()),
                         inference_seconds=float(d[d.stage == 'inference'].seconds.sum()),
                         models=int((d.stage == 'fit').sum()),
                         eval_frames=float(d.eval_frames_scored.sum()),
                         peak_rss_mb=float(d.peak_rss_mb.max())))
    # GMM-only stage timings, parsed from the logs
    for name, pat in (('gmm_diag', r'^(\S+)/(\S+) fitted\s+(\d+)s'),
                      ('lono', r'^fold node (\d+) done (\d+)s')):
        f = LOGS / f'{name}.log'
        if not f.exists():
            continue
        t = f.read_text().splitlines()
        if name == 'gmm_diag':
            last = 0
            for ln in t:
                m = re.match(pat, ln)
                if m:
                    rows.append(dict(stage='gmm_fit', condition=f'{m.group(1)}/{m.group(2)}',
                                     fit_seconds=float(m.group(3)) - last, models=1))
                    last = float(m.group(3))
        else:
            tot = [float(m.group(2)) for ln in t if (m := re.match(pat, ln))]
            if tot:
                rows.append(dict(stage='lono', condition='M1-B+M1-C2 x 16 folds',
                                 fit_seconds=max(tot), models=32))
    # size of what has to be stored and shipped per node
    cal = pd.read_csv(dp.RES / 'node_calibration_parameters.csv')
    rows.append(dict(stage='storage', condition='per-node calibration record',
                     bytes_per_node=float(cal.groupby('node').size().mean() * 4 * 8),
                     models=len(dp.NODES)))
    return pd.DataFrame(rows)


def main():
    D = dp.load_all()
    prof = profile()
    prof.to_csv(dp.RES / 'computational_profile.csv', index=False)
    files = {}
    for p in sorted(dp.RES.rglob('*')):
        if p.is_file() and p.parent.name != 'cache' and 'cache' not in p.parts:
            files[str(p.relative_to(dp.RES))] = dict(bytes=p.stat().st_size, sha256=sha(p))
    # the glob is already repository-relative; Path.relative_to('.') raises on such a path
    code = {p.as_posix(): sha(p) for p in sorted(Path('tests/m100/phase1').glob('*.py'))}
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True).stdout.strip()
    man = dict(
        phase='NSAD M100 ExaData Phase 1 — shared relational normality on rack 0',
        plan='doc/explorations/experiment_plan_m100_phase1.md',
        plan_frozen_commit='f3db6ee',
        provenance=dict(phase0='0a803e6', phase1_pre_implementation='290595d', phase0b='00dde43',
                        rack30_prep_and_draft_archive='8eaea07'),
        head_at_manifest=head, working_tree_dirty=bool(dirty),
        frozen_nsad_config={k: (v if not isinstance(v, (np.integer, np.floating)) else float(v))
                            for k, v in FROZEN_CONFIG.items()},
        split=dict(boundary_cal=str(dp.B_CAL), boundary_eval=str(dp.B_EVAL), guard=str(dp.GUARD)),
        budgets=dict(block_frames=dp.BLOCK, min_block_frames=dp.MIN_BLOCK,
                     strata=dp.N_STRATA, seed=dp.SEED_BLOCKS),
        conditions=list(C.CONDITIONS), features=list(dp.FEATS),
        relations=[dict(name=a, target=b, predictors=c) for a, b, c in dp.RELATIONS],
        nodes=list(dp.NODES),
        frames_per_node={int(n): int(len(D[n])) for n in dp.NODES},
        software=dict(python=platform.python_version(), numpy=np.__version__,
                      pandas=pd.__version__, sklearn=sklearn.__version__,
                      platform=platform.platform(), cpu_count=__import__('os').cpu_count()),
        generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        result_files=files, code_sha256=code,
        note='Raw data and the feature cache are gitignored; results/m100_phase1/cache is not listed.')
    (dp.RES / 'run_manifest.json').write_text(json.dumps(man, indent=1, default=str))
    print(prof.to_string())
    print(f'{len(files)} result files, {len(code)} code files recorded')


if __name__ == '__main__':
    main()
