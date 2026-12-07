"""Section 7.4: which of the seven axes carries each family's deviation.

Descriptive. No comparison, no threshold or axis changed on what comes out.
Uses build() from the primary experiment, so the data is the same world.

Run:  PYTHONPATH=. python tests/gate2/experiments/synthetic_axis_attribution.py
Writes: tests/gate2/experiments/synthetic_axis_attribution.json
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2 import DirectStructuralDiagnosis  # noqa: E402
from lambda3_detector.gate2.direct_structural import DEVIATION  # noqa: E402
from tests.gate2.experiments.synthetic_complementarity import (  # noqa: E402
    MAX_REF_WINDOWS, MIN_AXES, MIN_REF_WINDOWS, W, Z_THRESHOLD, build,
)

#: §19.1 proved these five invariant to a row permutation to 1e-14.
INVARIANT = ('gram_fro', 'sv_top_share', 'eff_rank', 'cos_mean', 'cos_std')
#: These two read np.diff and see time order.
DYNAMIC = ('step_mean', 'step_max')

OUT = pathlib.Path(__file__).resolve().parent / 'synthetic_axis_attribution.json'


def main() -> dict:
    t0 = time.time()
    train, test, fam, _, _ = build()

    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd <= 1e-12, 1.0, sd)
    Ztr = (train - mu) / sd
    refs = [Ztr[a:a + W] for a in range(0, len(Ztr) - W + 1, W)][:MAX_REF_WINDOWS]
    diag = DirectStructuralDiagnosis(min_reference_windows=MIN_REF_WINDOWS,
                                     z_threshold=Z_THRESHOLD,
                                     min_axes_for_decision=MIN_AXES).fit(refs)
    Zte = (test - mu) / sd

    per_family = {0: {}, 1: {}, 2: {}}
    n_dev = {0: 0, 1: 0, 2: 0}
    carried_by = {1: {'dynamic_only': 0, 'invariant_only': 0, 'both': 0},
                  2: {'dynamic_only': 0, 'invariant_only': 0, 'both': 0}}

    for t in range(W - 1, len(test)):
        v = diag.diagnose(Zte[t + 1 - W:t + 1])
        if v.outcome != DEVIATION:
            continue
        f = int(fam[t])
        n_dev[f] += 1
        exceeded = {k for k, z in v.z_scores.items() if abs(z) >= Z_THRESHOLD}
        for k in exceeded:
            per_family[f][k] = per_family[f].get(k, 0) + 1
        if f in (1, 2):
            d = bool(exceeded & set(DYNAMIC))
            i = bool(exceeded & set(INVARIANT))
            key = 'both' if (d and i) else ('dynamic_only' if d else
                                            'invariant_only' if i else 'both')
            carried_by[f][key] += 1

    names = {0: 'base_no_deformation', 1: 'D_dyn_time_order',
             2: 'D_str_structural'}
    summary = {
        'pre_registration': 'gate2_stage2_preregistration.md section 7.4',
        'invariant_axes': list(INVARIANT), 'dynamic_axes': list(DYNAMIC),
        'z_threshold': Z_THRESHOLD,
        'deviation_frames': {names[f]: n_dev[f] for f in n_dev},
        'axis_exceedance_counts': {names[f]: per_family[f] for f in per_family},
        'carried_by': {names[f]: carried_by[f] for f in carried_by},
        'elapsed_s': round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    print(json.dumps(main(), indent=2))
