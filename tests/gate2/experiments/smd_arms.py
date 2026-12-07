"""SMD arm: detection performance across M0-M4, as pre-registered.

Pre-registration: doc/explorations/gate2_stage2_preregistration.md section 5.
Written before this ran. Each machine is its own source; sources are not pooled.

Run:  PYTHONPATH=. python tests/gate2/experiments/smd_arms.py
Writes: tests/gate2/experiments/smd_arms.json
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from lambda3_detector.gate2 import (  # noqa: E402
    ARMS, AlarmRecord, DirectStructuralDiagnosis, run_all_arms,
)
from lambda3_detector.gate2.arms import M0  # noqa: E402
from lambda3_detector.gate2.direct_structural import (  # noqa: E402
    CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE,
)
from lambda3_detector.gate2.power import (  # noqa: E402
    check_resolution, independent_episodes,
)
from tests.smd import smd_datasets as data  # noqa: E402
from tests.smd.nsad_wrapper import FrozenNSAD  # noqa: E402

# ----------------------------------------------- section 5, fixed before running
W = 32
MAX_REF_WINDOWS = 200
Z_THRESHOLD = 4.0
MIN_REF_WINDOWS = 30
MIN_AXES = 4
SEVERE_Q = 0.90          # quantile of severity_margin on the TRAIN replay
EPISODE_GAP = 0          # SMD labels are per-frame; no merging

OUT = pathlib.Path(__file__).resolve().parent / 'smd_arms.json'
#: Per-machine checkpoints. A container restart loses only the machine in
#: flight, not the run: 28 machines at several minutes each is long enough that
#: an all-or-nothing run would be thrown away by any interruption.
CKPT = (pathlib.Path(__file__).resolve().parents[3]
        / 'results' / 'gate2_stage2' / 'smd_arms_per_machine')
CKPT.mkdir(parents=True, exist_ok=True)


def run_machine(m: str) -> dict:
    tr, te = data.load_train(m), data.load_test(m)
    lab = np.asarray(data.load_labels(m), dtype=float)

    g1 = FrozenNSAD().fit(tr)
    pred = g1.predict(te)
    state = np.asarray(pred['state'])
    score = np.asarray(pred['score'], dtype=float)
    sev_cut = float(np.nanquantile(
        np.asarray(g1.train_out['severity_margin'], dtype=float), SEVERE_Q))
    sev = np.asarray(pred['severity_margin'], dtype=float) >= sev_cut

    mu, sd = tr.mean(axis=0), tr.std(axis=0)
    sd = np.where(sd <= 1e-12, 1.0, sd)
    Ztr = (tr - mu) / sd
    refs = [Ztr[a:a + W] for a in range(0, len(Ztr) - W + 1, W)][:MAX_REF_WINDOWS]
    if len(refs) < MIN_REF_WINDOWS:
        return {'machine': m, 'skipped': 'train split shorter than '
                f'{W * MIN_REF_WINDOWS} frames', 'n_train': int(len(tr))}
    diag = DirectStructuralDiagnosis(min_reference_windows=MIN_REF_WINDOWS,
                                     z_threshold=Z_THRESHOLD,
                                     min_axes_for_decision=MIN_AXES).fit(refs)
    Zte = (te - mu) / sd

    n = len(te)
    records, outcomes = [], []
    for t in range(n):
        o = UNCOMPUTABLE if t + 1 < W else diag.diagnose(Zte[t + 1 - W:t + 1]).outcome
        outcomes.append(o)
        records.append(AlarmRecord(
            key=t, gate1_fired=bool(state[t] == 1), gate2a_outcome=o,
            gate1_severe=bool(state[t] == 1 and sev[t]),
            gate1_score=float(score[t]), axes_evaluated=7))

    arms = run_all_arms(records)

    # ---- labels enter only here
    eps, ep_stats = independent_episodes(lab, gap_tolerance=EPISODE_GAP)

    def capture(keys):
        ks = set(keys)
        return sum(1 for a, b in eps if any(k in ks for k in range(a, b + 1)))

    row = {
        'machine': m, 'n_test': n, 'n_train': int(len(tr)),
        'n_episodes': len(eps), 'severity_cut': sev_cut,
        'n_reference_windows': len(refs),
        'gate1_n_fired': int((state == 1).sum()),
        'gate1_n_unknown': int((state == 2).sum()),
        'outcome_counts': {k: int(outcomes.count(k))
                           for k in (CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE)},
        'capture_gate1_full': capture([t for t in range(n) if state[t] == 1]),
        'arms': {},
    }
    for a in ARMS:
        r = arms[a]
        # equal-budget control: Gate 1 truncated to this arm's own count
        k = r.n_notified
        top = set(np.argsort(-score)[:k].tolist()) if k else set()
        row['arms'][a] = {
            **r.budgets, 'n_suppressed': len(r.suppressed),
            'capture': capture(r.notified),
            'capture_gate1_equal_budget': capture(top),
            'quadrants': r.quadrant_counts,
        }
    row['episode_stats'] = {k: int(v) for k, v in ep_stats.items()
                            if isinstance(v, (int, np.integer))}
    return row


def main() -> dict:
    t0 = time.time()
    machines = data.machine_ids()
    per = []
    for m in machines:
        ck = CKPT / f'{m}.json'
        if ck.exists():
            per.append(json.loads(ck.read_text()))
            print(f'  {m}: from checkpoint', flush=True)
            continue
        row = run_machine(m)
        ck.write_text(json.dumps(row, indent=2))
        per.append(row)
        print(f'  {m}: done ({round(time.time() - t0, 1)}s elapsed)', flush=True)

    ran = [r for r in per if 'skipped' not in r]
    res = check_resolution({r['machine']: r['n_episodes'] for r in ran})

    def tot(a, k):
        return int(sum(r['arms'][a][k] for r in ran))

    summary = {
        'pre_registration': 'gate2_stage2_preregistration.md section 5',
        'params': {'W': W, 'z_threshold': Z_THRESHOLD,
                   'min_reference_windows': MIN_REF_WINDOWS,
                   'min_axes_for_decision': MIN_AXES,
                   'severe_quantile': SEVERE_Q, 'max_ref_windows': MAX_REF_WINDOWS,
                   'episode_gap': EPISODE_GAP, 'sources_pooled': False},
        'resolution': {'decision': res.decision, 'reason': res.reason},
        'machines_run': len(ran),
        'machines_skipped': [r for r in per if 'skipped' in r],
        'totals': {
            'n_episodes': int(sum(r['n_episodes'] for r in ran)),
            'capture_gate1_full': int(sum(r['capture_gate1_full'] for r in ran)),
            **{a: {k: tot(a, k) for k in
                   ('notifications', 'diagnostic_invocations', 'axis_evaluations',
                    'n_suppressed', 'capture', 'capture_gate1_equal_budget')}
               for a in ARMS},
        },
        'per_machine': per,
        'elapsed_s': round(time.time() - t0, 1),
    }
    # the paired comparison M1 vs M0, per machine, on captured episodes
    disc = [(r['machine'], r['arms']['M1_gate2a_strict']['capture'],
             r['arms'][M0]['capture']) for r in ran]
    summary['m1_vs_m0_per_machine'] = {
        'worse': sum(1 for _, a, b in disc if a < b),
        'equal': sum(1 for _, a, b in disc if a == b),
        'better': sum(1 for _, a, b in disc if a > b),
    }
    OUT.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    # With machine names as arguments, run only those and write their
    # checkpoints -- the shard worker. The windows and scorers here are small
    # enough that BLAS threading is pure overhead, so shards run
    # single-threaded (OMP_NUM_THREADS=1) and the parallelism is across
    # machines, which are independent by construction.
    if len(sys.argv) > 1:
        t0 = time.time()
        for _m in sys.argv[1:]:
            _ck = CKPT / f'{_m}.json'
            if _ck.exists():
                print(f'  {_m}: from checkpoint', flush=True)
                continue
            _ck.write_text(json.dumps(run_machine(_m), indent=2))
            print(f'  {_m}: done ({round(time.time() - t0, 1)}s)', flush=True)
        raise SystemExit(0)

    s = main()
    print(json.dumps({'resolution': s['resolution']['decision'],
                      'totals': s['totals'],
                      'm1_vs_m0': s['m1_vs_m0_per_machine'],
                      'skipped': s['machines_skipped'],
                      'elapsed_s': s['elapsed_s']}, indent=2))
