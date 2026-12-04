"""Phase 2B manifests: group_model_manifest.json and run_manifest.json.

Usage::  python -m tests.smd.phase2b.manifest_phase2b
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess

import numpy as np
import sklearn

from tests.smd.nsad_wrapper import FROZEN_CONFIG
from tests.smd.paths import REPO_ROOT
from tests.smd.phase2b import groups as gr

OUT = REPO_ROOT / 'results' / 'smd_phase2b'


def main():
    gm = {}
    for cond in gr.CONDITIONS:
        for g in gr.GROUPS:
            f = OUT / 'per_group' / f'g{g}_{cond}.json'
            if not f.exists():
                gm[f'g{g}_{cond}'] = dict(status='not completed')
                continue
            j = json.loads(f.read_text())
            per = [json.loads((OUT / 'per_machine' / f'{m}_{cond}_nsad.json').read_text())
                   for m in gr.group_machines(g)
                   if (OUT / 'per_machine' / f'{m}_{cond}_nsad.json').exists()]
            gm[f'g{g}_{cond}'] = dict(
                status='ok', group=g, condition=cond, machines=j['machines'],
                n_ref_frames=j['n_ref_frames'], n_blocks=j['n_blocks'], K_eff=j['K_eff'],
                bic_per_K=j['bic_per_K'], ll_floor=j['ll_floor'], ll_clean_iqr=j['ll_clean_iqr'],
                gmm_weights=j['gmm_weights'], model_sha256=j['model_sha256'],
                model_fingerprint=j['model_fingerprint'], model_bytes=j['model_bytes'],
                implementation=j['implementation'],
                machines_inferred=len(per),
                all_machines_same_fingerprint=all(p['model_fingerprint'] == j['model_fingerprint'] for p in per),
                all_models_unchanged_by_inference=all(p['model_unchanged'] for p in per))
    (OUT / 'group_model_manifest.json').write_text(json.dumps(gm, indent=1))
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                          cwd=REPO_ROOT).stdout.strip()
    files = {}
    for p in sorted(OUT.glob('*.csv')) + sorted(OUT.glob('*.json')):
        if p.name != 'run_manifest.json':
            files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    man = dict(phase='SMD Phase 2B (exploratory, retrospective label use)',
               start_head='dfc44e15d7fd9faa12fd3903ba4175ec64c757a1', plan_freeze='6080905',
               evaluation_code_freeze='f4283aa', head_at_manifest=head,
               frozen_config=FROZEN_CONFIG, b2_seed=gr.SEED_B2, bootstrap_seed=20261210,
               python=platform.python_version(), numpy=np.__version__,
               sklearn=sklearn.__version__, platform=platform.platform(),
               output_sha256=files)
    (OUT / 'run_manifest.json').write_text(json.dumps(man, indent=1, default=str))
    print(json.dumps({k: v.get('status') for k, v in gm.items()}))


if __name__ == '__main__':
    main()
