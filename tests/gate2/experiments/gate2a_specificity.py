"""Why the section 17 comparison came out as it did: three DEVIATION rates, measured.

Not part of the pre-registered comparison and it does not revise it. It asks a
separate question the comparison's result raises: is Gate 2a mis-calibrated, or
is it measuring something real that simply does not filter?

Three rates per node, all at the pre-registered settings:

* **held-out reference** -- fit on half the reference windows, judge the other
  half. An honest instrument reads near its false-positive rate here.
* **eval, non-alarm** (`state == 0`) -- the eval-period drift base rate.
* **eval, Gate-1 alarm** (`state == 1`) -- what the comparison fed it.

Run:  PYTHONPATH=. python tests/gate2/experiments/gate2a_specificity.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))

import gate1_vs_gate2a as E  # noqa: E402

from lambda3_detector.gate2 import DirectStructuralDiagnosis  # noqa: E402
from lambda3_detector.gate2.direct_structural import DEVIATION  # noqa: E402

SAMPLE = 250
SEED = 0
OUT = HERE / 'gate2a_specificity.json'


def main() -> dict:
    ev = pd.read_parquet(E.CACHE / 'nsad_eval_P2-A.parquet')
    ev['timestamp'] = pd.to_datetime(ev['timestamp'], utc=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for node in sorted(ev['node'].unique()):
        node = int(node)
        e = ev[ev['node'] == node].sort_values('timestamp').set_index('timestamp')
        df = E.node_frame(node)
        mu, sd, _ = E.reference_standardiser(df)
        if mu is None:
            continue
        refs = E.reference_windows(df, mu, sd)

        def fitted(windows):
            return DirectStructuralDiagnosis(
                min_reference_windows=E.MIN_REF_WINDOWS,
                z_threshold=E.Z_THRESHOLD,
                min_axes_for_decision=E.MIN_AXES).fit(windows)

        diag = fitted(refs)

        def rate(idx):
            if len(idx) == 0:
                return None, 0
            pick = rng.choice(len(idx), size=min(SAMPLE, len(idx)), replace=False)
            outs = []
            for ts in idx[pick]:
                Zw = E.window_at(df, ts, mu, sd)
                if Zw is not None:
                    outs.append(diag.diagnose(Zw).outcome)
            if not outs:
                return None, 0
            return sum(o == DEVIATION for o in outs) / len(outs), len(outs)

        half = len(refs) // 2
        held = fitted(refs[:half])
        n_held = len(refs) - half
        r_held = (sum(held.diagnose(w).outcome == DEVIATION for w in refs[half:]) / n_held
                  if n_held else None)
        r0, n0 = rate(e[e['state'] == 0].index)
        r1, n1 = rate(e[e['state'] == 1].index)
        rows.append({'node': node, 'dev_heldout_reference': r_held, 'n_heldout': n_held,
                     'dev_eval_nonalarm': r0, 'n_nonalarm': n0,
                     'dev_eval_alarm': r1, 'n_alarm': n1})

    d = pd.DataFrame(rows)
    out = {
        'params': {'sample_per_cell': SAMPLE, 'seed': SEED, 'W': E.W,
                   'z_threshold': E.Z_THRESHOLD, 'note': 'settings as pre-registered; not tuned'},
        'medians': {k: float(d[k].median()) for k in
                    ('dev_heldout_reference', 'dev_eval_nonalarm', 'dev_eval_alarm')},
        'ranges': {k: [float(d[k].min()), float(d[k].max())] for k in
                   ('dev_heldout_reference', 'dev_eval_nonalarm', 'dev_eval_alarm')},
        'alarm_exceeds_nonalarm_on_n_nodes': int((d.dev_eval_alarm > d.dev_eval_nonalarm).sum()),
        'n_nodes': len(d),
        'per_node': rows,
    }
    OUT.write_text(json.dumps(out, indent=2))
    return out


if __name__ == '__main__':
    o = main()
    print(json.dumps({k: o[k] for k in
                      ('medians', 'ranges', 'alarm_exceeds_nonalarm_on_n_nodes', 'n_nodes')},
                     indent=2))
