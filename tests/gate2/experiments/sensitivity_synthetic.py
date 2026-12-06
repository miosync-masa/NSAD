"""Stage 3: the pre-registered sensitivity measurement, synthetic arm.

Runs the sweep specified in doc/explorations/gate2_stage1_audit.md §11 on one
synthetic set with a known jump structure. The decision rule was fixed before
this file existed; this script only produces the spreads it is applied to.

Not a tuning study. No configuration is preferred, reported as better, or
carried forward. Every cell is reported, including those that fail to converge.
"""

import itertools
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, '/home/user/NSAD')

from lambda3_detector.analysis.structure_tensor import _initialize_with_jump_structure
from lambda3_detector.analysis.structure_tensor_sparse import compute_significant_pairs
from lambda3_detector.core.inverse_problem_jit import (
    inverse_problem_objective_jit,
    inverse_problem_topo_objective_jit,
)
from lambda3_detector.core.inverse_problem_sparse_jit import (
    inverse_problem_objective_sparse_jit,
    inverse_problem_topo_objective_sparse_jit,
)
from lambda3_detector.core.jumps_jit import compute_jump_consistency_term
from lambda3_detector.core.jump_penalty_smooth_jit import jump_penalty_smooth_jit
from lambda3_detector.core.pulsation_jit import compute_pulsation_energy_from_path
from lambda3_detector.core.topology_jit import (
    compute_charge_segments_closed_jit,
    compute_topological_charge_closed_jit,
    compute_winding_quality_jit,
)

N_EVENTS, N_DIM, N_PATHS = 80, 5, 3
ALPHA0, BETA0, TOPO0 = 0.01, 0.01, 0.1


def synthetic():
    """A known jump structure: three regime shifts, otherwise smooth."""
    rng = np.random.default_rng(0)
    base = np.cumsum(rng.standard_normal((N_EVENTS, N_DIM)) * 0.05, axis=0)
    for t, amp in ((20, 1.5), (45, -2.0), (63, 1.0)):
        base[t:] += amp * rng.standard_normal(N_DIM)
    mask = np.zeros(N_EVENTS, np.int64)
    mask[[20, 45, 63]] = 1
    weights = np.zeros(N_EVENTS)
    weights[[20, 45, 63]] = 1.0
    return np.ascontiguousarray(base), mask, weights


def gauge_invariants(L):
    """Quantities invariant under Lambda -> U Lambda, so the data should fix them."""
    G = L.T @ L
    sv = np.linalg.svd(L, compute_uv=False)
    steps = np.linalg.norm(np.diff(L, axis=1), axis=0)
    return {
        'gram_fro': float(np.linalg.norm(G)),
        'sv_1': float(sv[0]),
        'sv_last': float(sv[-1]),
        'step_norm_mean': float(steps.mean()),
        'step_norm_max': float(steps.max()),
    }


def per_path(L):
    """The quantities Gate 2 would read off a path -- the ones at risk."""
    charges, rates, pulses, qual = [], [], [], []
    for p in range(L.shape[0]):
        path = np.ascontiguousarray(L[p])
        Q, _ = compute_topological_charge_closed_jit(path)
        _, _, rate = compute_charge_segments_closed_jit(path, 10)
        ji, asym, power = compute_pulsation_energy_from_path(path)
        _, seg_d, dphi = compute_winding_quality_jit(path)
        charges.append(Q)
        rates.append(rate)
        pulses.append(power)
        qual.append((seg_d, dphi))
    return {
        'charge_mean': float(np.mean(charges)),
        'charge_absmax': float(np.max(np.abs(charges))),
        'seg_rate_mean': float(np.mean(rates)),
        'pulse_power_mean': float(np.mean(pulses)),
        'min_seg_distance': float(min(q[0] for q in qual)),
        'max_dphi': float(max(q[1] for q in qual)),
    }


def run_cell(events, mask, weights, cfg):
    G = np.ascontiguousarray(events @ events.T)
    pairs, _ = compute_significant_pairs(events, {
        'integrated': {'unified_jumps': mask, 'jump_importance': weights}})

    if cfg['init'] == 'jump':
        L0 = _initialize_with_jump_structure(events, mask, weights, N_PATHS)
    elif cfg['init'] == 'eig':
        _, V = np.linalg.eigh(G)
        L0 = V[:, -N_PATHS:].T
    else:
        L0 = np.random.default_rng(cfg['seed']).standard_normal((N_PATHS, N_EVENTS)) * 0.1

    a, b, tw = cfg['alpha'], cfg['beta'], cfg['topo']

    def objective(flat):
        L = np.ascontiguousarray(flat.reshape(N_PATHS, N_EVENTS))
        if cfg['pairs'] == 'full':
            f = (inverse_problem_topo_objective_jit(L, G, a, b, 0.0, tw) if tw > 0
                 else inverse_problem_objective_jit(L, G, a, b, 0.0))
        else:
            pa = pairs if cfg['pairs'] == 'shipped' else anchor_pairs(N_EVENTS, N_PATHS)
            f = (inverse_problem_topo_objective_sparse_jit(L, events, pa, a, b, 0.0, tw) if tw > 0
                 else inverse_problem_objective_sparse_jit(L, events, pa, a, b, 0.0))
        if cfg['penalty'] == 'indicator':
            for p in range(N_PATHS):
                d = np.abs(np.diff(L[p]))
                th = d.mean() + 2.5 * d.std() if cfg['thresh'] == 'adaptive' else 1.0
                f += 0.5 * d[d > th].sum()
        else:
            sq = cfg['penalty'] == 'sq_hinge'
            ft = -1.0 if cfg['thresh'] == 'adaptive' else 1.0
            f += jump_penalty_smooth_jit(L, 0.5, 2.5, sq, ft)[0]
        return f + compute_jump_consistency_term(L, mask, weights)

    t0 = time.time()
    res = minimize(objective, L0.flatten(), method='L-BFGS-B', options={'maxiter': 1000})
    L = np.ascontiguousarray(res.x.reshape(N_PATHS, N_EVENTS))
    data_fit = float(((G - L.T @ L) ** 2).sum())

    row = dict(cfg)
    row.update(converged=bool(res.success), status=int(res.status), nit=int(res.nit),
               seconds=round(time.time() - t0, 2), data_fit=data_fit)
    row.update(gauge_invariants(L))
    row.update(per_path(L))
    return row


def anchor_pairs(n, r):
    """§9.3's anchor selection: every column against r anchors, plus the anchor block."""
    A = np.linspace(0, n - 1, r, dtype=np.int64)
    s = {(int(i), int(i)) for i in range(n)}
    for aa in A:
        for i in range(n):
            s.add((int(aa), int(i)))
            s.add((int(i), int(aa)))
    return np.array(sorted(s), dtype=np.int64)


def main():
    events, mask, weights = synthetic()
    cells = []

    # one factor at a time off the shipped point
    base = dict(alpha=ALPHA0, beta=BETA0, topo=TOPO0, penalty='indicator',
                thresh='adaptive', init='jump', seed=0, pairs='shipped')
    cells.append(dict(base, label='shipped'))
    for m in (0.1, 10.0):
        cells.append(dict(base, alpha=ALPHA0 * m, label=f'alpha_x{m}'))
        cells.append(dict(base, beta=BETA0 * m, label=f'beta_x{m}'))
    for tw in (0.0, TOPO0 * 10):
        cells.append(dict(base, topo=tw, label=f'topo_{tw}'))
    for pen in ('hinge', 'sq_hinge'):
        cells.append(dict(base, penalty=pen, label=f'penalty_{pen}'))
    cells.append(dict(base, thresh='fixed', label='thresh_fixed'))
    for init in ('eig',):
        cells.append(dict(base, init=init, label=f'init_{init}'))
    for sd in range(5):
        cells.append(dict(base, init='rand', seed=sd, label=f'init_rand{sd}'))
    for pr in ('anchor', 'full'):
        cells.append(dict(base, pairs=pr, label=f'pairs_{pr}'))

    # a small factorial on the three weights
    for a_m, b_m, tw in itertools.product((0.1, 10.0), (0.1, 10.0), (0.0, TOPO0 * 10)):
        cells.append(dict(base, alpha=ALPHA0 * a_m, beta=BETA0 * b_m, topo=tw,
                          label=f'fact_a{a_m}_b{b_m}_t{tw}'))

    rows = []
    for i, cfg in enumerate(cells, 1):
        try:
            rows.append(run_cell(events, mask, weights, cfg))
        except Exception as exc:                        # a failing cell is a result
            rows.append(dict(cfg, converged=False, status=-1, error=repr(exc)[:200]))
        print(f'  [{i}/{len(cells)}] {cfg["label"]:24s} '
              f'conv={rows[-1].get("converged")} fit={rows[-1].get("data_fit", float("nan")):.4e}',
              flush=True)

    out = '/home/user/NSAD/tests/gate2/experiments/sensitivity_synthetic.json'
    with open(out, 'w') as fh:
        json.dump(rows, fh, indent=1)
    print(f'\nwrote {out}  ({len(rows)} cells)')


if __name__ == '__main__':
    main()
