"""Write results/smd_phase1/run_manifest.json (environment + provenance).

Usage::  python -m tests.smd.manifest
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_info

from tests.smd.nsad_wrapper import FROZEN_CONFIG, KERNEL_BLOCK, LOOKBACK
from tests.smd.paths import REPO_ROOT, RESULTS
from tests.smd.smd_datasets import SOURCE_COMMIT, SOURCE_REPO


def _git(*a):
    return subprocess.check_output(['git', *a], cwd=REPO_ROOT, text=True).strip()


def _sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def main():
    cpu = ''
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip()
                break
    except OSError:
        pass
    mem_kb = 0
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemTotal'):
                mem_kb = int(line.split()[1])
    except OSError:
        pass
    man = dict(
        experiment='SMD Phase 1 (exploratory domain transfer)',
        plan='doc/explorations/experiment_plan_smd_phase1.md',
        base_commit_before_work='2de26499b53097f115d6891f7212692f025e60c9',
        plan_harness_freeze_commit='d3b153a91ee20c89a8cc3404dd60970f9aa0f31a',
        amendment_commit='1167880',
        evaluation_code_freeze_commit='5a928f695546807502f87b7d71a41e448e76e273',
        head_at_manifest=_git('rev-parse', 'HEAD'),
        branch=_git('rev-parse', '--abbrev-ref', 'HEAD'),
        data=dict(source=SOURCE_REPO, commit=SOURCE_COMMIT,
                  file_hashes='results/smd_phase1/smd_file_sha256.txt'),
        detector='lambda3_detector.regime.RegimeAwareDetector (unmodified)',
        frozen_config=FROZEN_CONFIG,
        scorers=['jump(5,20,50,200)', 'gradual(50,200,500)', 'drift(200)',
                 'recon(k=5,W=20)', 'kernel(poly,deg=3,c=1; chunked Gram mean)',
                 'struct(W=20)'],
        implementation_notes=dict(kernel_block=KERNEL_BLOCK, test_lookback=LOOKBACK),
        code_sha256={f: _sha(REPO_ROOT / 'tests' / 'smd' / f) for f in sorted(
            os.listdir(REPO_ROOT / 'tests' / 'smd')) if f.endswith('.py')},
        environment=dict(
            cpu=cpu, logical_cpus=os.cpu_count(), mem_total_gib=mem_kb / 2 ** 20,
            os=platform.platform(), python=platform.python_version(),
            numpy=np.__version__, scipy=scipy.__version__,
            sklearn=sklearn.__version__,
            blas=[dict(api=i.get('internal_api'), version=i.get('version'),
                       threads=i.get('num_threads')) for i in threadpool_info()],
            run_threads='4 worker processes x 1 BLAS thread '
                        '(OMP/OPENBLAS/MKL_NUM_THREADS=1); existing pytest '
                        'regression suite ran concurrently with the smoke run '
                        '(machine-1-1), not with the full 28-machine run'),
    )
    (RESULTS / 'run_manifest.json').write_text(json.dumps(man, indent=1))
    print(json.dumps(man['environment'], indent=1))


if __name__ == '__main__':
    main()
