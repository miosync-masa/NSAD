"""results/smd_phase2a/run_manifest.json.  Usage: python -m tests.smd.phase2a.manifest_phase2a"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess

import numpy as np
import scipy
import sklearn

from tests.smd.nsad_wrapper import FROZEN_CONFIG, KERNEL_BLOCK, LOOKBACK
from tests.smd.paths import REPO_ROOT
from tests.smd.phase2a import blocks as bk

OUT = REPO_ROOT / 'results' / 'smd_phase2a'


def main():
    git = lambda *a: subprocess.check_output(['git', *a], cwd=REPO_ROOT, text=True).strip()
    d = REPO_ROOT / 'tests' / 'smd' / 'phase2a'
    man = dict(
        experiment='SMD Phase 2A — retrospective normal-reference coverage experiment '
                   '(not the official Train/Test benchmark; test labels used to select '
                   'reference candidates and the evaluation region)',
        plan='doc/explorations/experiment_plan_smd_phase2a.md',
        start_head='7ff12ad3a82e5381aaa92afa09ed903532fff7a5',
        plan_freeze_commit='04a0dde1db1a90fb88036faf0c2606357c4597f4',
        head_at_manifest=git('rev-parse', 'HEAD'),
        frozen_detector_config=FROZEN_CONFIG, kernel_block=KERNEL_BLOCK,
        test_lookback=LOOKBACK,
        split=dict(chunk=bk.CHUNK, margin=bk.MARGIN, guard=bk.GUARD, stratum=bk.STRATUM,
                   seed_split=bk.SEED_SPLIT, seed_order=bk.SEED_ORDER),
        realised_native_binary_design_rate='~2% (trimmed_percentile p99 after dropping top 1%)',
        code_sha256={f: hashlib.sha256((d / f).read_bytes()).hexdigest()
                     for f in sorted(os.listdir(d)) if f.endswith('.py')},
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__, sklearn=sklearn.__version__,
                         os=platform.platform(), cpus=os.cpu_count(),
                         threads='4 worker processes x 1 BLAS thread'))
    (OUT / 'run_manifest.json').write_text(json.dumps(man, indent=1))


if __name__ == '__main__':
    main()
