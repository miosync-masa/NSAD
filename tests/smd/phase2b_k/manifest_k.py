"""Phase 2B-K run manifest.

Usage::  python -m tests.smd.phase2b_k.manifest_k
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess

import numpy as np
import sklearn

from tests.smd.paths import REPO_ROOT

OUT = REPO_ROOT / 'results' / 'smd_phase2b_k'


def main():
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                          cwd=REPO_ROOT).stdout.strip()
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(OUT.glob('*.csv')) + sorted(OUT.glob('*.json')) if p.name != 'run_manifest.json'}
    gmm = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((OUT / 'gmm').glob('*.pkl'))}
    man = dict(phase='SMD Phase 2B-K GMM capacity diagnostic (exploratory, retrospective label use)',
               parent_head='eee382f', plan_and_code_freeze='b4e1b40', head_at_manifest=head,
               reference='B2 pieces + stored B2 clean_mu/clean_sd', K_grid='1..60', K_max=[5, 10, 20, 40, 60],
               gmm=dict(covariance_type='full', random_state=0, reg_covar=1e-6, max_iter=200, min_frames=50),
               bootstrap_seed=20261211, bootstrap_B=2000,
               python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
               platform=platform.platform(), output_sha256=files, gmm_pickle_sha256=gmm)
    (OUT / 'run_manifest.json').write_text(json.dumps(man, indent=1))
    print(len(files), 'outputs,', len(gmm), 'gmm pickles')


if __name__ == '__main__':
    main()
