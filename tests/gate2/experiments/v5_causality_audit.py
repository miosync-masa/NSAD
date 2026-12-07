"""Finding F1, measured: which v5 configurations are prefix-equivalent.

A configuration is prefix-equivalent when running it on `X[:T]` reproduces, for
every frame outside the forward horizon, exactly what running it on all of `X`
produced. A disagreement is use of a frame that had not happened yet.

The forward horizon excluded from comparison is
`cooldown_frames + warmup_frames + scout_block_frames + 1`: a trigger near the
cut legitimately opens a span that the prefix run has no frames to fill.

Run:  PYTHONPATH=. python tests/gate2/experiments/v5_causality_audit.py
Writes: tests/gate2/experiments/v5_causality_audit.json
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2.ortho_cusum import TwoStageOrthoCUSUM  # noqa: E402
from lambda3_detector.gate2.spatial_moment import RegimeMoments  # noqa: E402

SEED = 20261207
D = 20
N = 1000
CUTS = (300, 500, 650, 700, 900)
FIELDS = ('stage1_ratio', 'stage2_ratio', 'ratio', 'flagged', 'stage2_flagged',
          'stage2_evaluated_mask', 'frozen_cumulative_ledger',
          'audit_only_evaluated_mask')
CONFIGS = (
    ('A_fixed', 0.0),
    ('B_ewma', 0.0),
    ('C_ewma_plus_frozen_accum', 0.0),
    ('D_budgeted_audit', 0.0),
    ('D_budgeted_audit', 0.05),
    ('E_adaptive_allocator', 0.0),
    ('E_adaptive_allocator', 0.02),          # the v5 spec value
    ('E_adaptive_allocator', 0.05),
)

OUT = pathlib.Path(__file__).resolve().parent / 'v5_causality_audit.json'


def main() -> dict:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cov = np.eye(D)
    cov[0, 1] = cov[1, 0] = 0.96
    L = np.linalg.cholesky(cov)
    moments = RegimeMoments.from_means_covs(np.zeros((1, D)), cov[None, :, :])
    refs = [rng.standard_normal((800, D)) @ L.T for _ in range(6)]
    ts = TwoStageOrthoCUSUM().fit(refs, moments=moments)

    X = rng.standard_normal((N, D)) @ L.T
    X[50:, 6] += 0.80                 # static plateau
    X[520:600, 0] += 0.15             # sub-slack correlated drift
    X[520:600, 1] -= 0.15
    X[800:830, 2] += 3.0              # a loud LATER event

    horizon = ts.cooldown_frames + ts.warmup_frames + ts.scout_block_frames + 1
    rows = []
    for wm, extra in CONFIGS:
        full = ts.score_series(X, wakeup_mode=wm, extra_silent_audit_budget=extra)
        diffs = {}
        for T in CUTS:
            pre = ts.score_series(X[:T], wakeup_mode=wm,
                                  extra_silent_audit_budget=extra)
            cut = max(0, T - horizon)
            for f in FIELDS:
                a = np.asarray(getattr(pre, f))[:cut]
                b = np.asarray(getattr(full, f))[:cut]
                nd = (int(np.sum(a != b)) if a.dtype == bool
                      else int(np.sum(~np.isclose(a, b, rtol=1e-9, atol=1e-9))))
                if nd:
                    diffs.setdefault(f, []).append({'T': T, 'n_differing': nd,
                                                    'n_compared': cut})
        rows.append({
            'wakeup_mode': wm, 'extra_silent_audit_budget': extra,
            'prefix_equivalent': not diffs,
            'divergences': diffs,
            'equivalent_od2_compute_fraction': round(
                full.equivalent_od2_compute_fraction, 4),
            'stage2_active_fraction': round(full.stage2_active_fraction, 4),
            'silent_audit_fraction': round(float(full.audit_only_evaluated_mask.mean()), 4),
        })

    summary = {
        'finding': 'F1',
        'what_is_tested': ('prefix equivalence of TwoStageOrthoCUSUM.score_series; '
                           'a disagreement outside the forward horizon is use of a '
                           'future frame'),
        'forward_horizon_frames': int(horizon),
        'params': {'seed': SEED, 'd': D, 'n': N, 'cuts': list(CUTS)},
        'configs': rows,
        'causal_configs': [f'{r["wakeup_mode"]}@{r["extra_silent_audit_budget"]}'
                           for r in rows if r['prefix_equivalent']],
        'non_causal_configs': [f'{r["wakeup_mode"]}@{r["extra_silent_audit_budget"]}'
                               for r in rows if not r['prefix_equivalent']],
        'elapsed_s': round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    s = main()
    print(json.dumps({k: v for k, v in s.items() if k != 'configs'}, indent=2))
    for r in s['configs']:
        print(f"  {r['wakeup_mode']:<28} extra={r['extra_silent_audit_budget']:<5} "
              f"prefix_equivalent={r['prefix_equivalent']}")
