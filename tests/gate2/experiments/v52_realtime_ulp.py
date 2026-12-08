"""Follow-up measurement for section 2: the magnitude of the one real-time field
that is not bit-identical across chunk schedules.

v52_equivalence_audit.py compared the real-time channel against the 1-frame run
at rtol=0, atol=0 (bit equality), which is stricter than the pre-registered
tolerance (atol=rtol=1e-9). It reported `gate1_severity_margin` differing in 108
frames for every multi-frame schedule. This script measures how large those
differences are, so the record states the magnitude rather than only the count.

Does not overwrite v52_equivalence_audit.json; writes v52_realtime_ulp.json.
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402

from tests.gate2.experiments._v52_fixture import (  # noqa: E402
    FLOAT_ATOL, RT_FIELDS_ALL, assert_pinned, cat, chunk_schedule, fit_models,
    make_world, run_streaming,
)

OUT = pathlib.Path(__file__).resolve().parent / 'v52_realtime_ulp.json'
SCHEDULES = ('fixed7', 'fixed13', 'fixed16', 'fixed64', 'fixed97', 'fixed112',
             'fixed128', 'fixed333', 'fixed900', 'random1', 'random3',
             'boundary_in_every_anomaly')


def main() -> dict:
    tr, te, truth = make_world(20261207 + 0, n_test=900)
    M = fit_models(tr)
    _, ref, _ = run_streaming(M, te, chunk_schedule('one', len(te)))
    rows = []
    for s in SCHEDULES:
        _, outs, _ = run_streaming(M, te, chunk_schedule(s, len(te), truth))
        fields = {}
        for f in RT_FIELDS_ALL:
            a, b = cat(ref, f), cat(outs, f)
            if a.dtype == bool or np.issubdtype(a.dtype, np.integer):
                n = int((a != b).sum())
                mx = 0.0
            else:
                ne = ~np.isclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)
                n = int(ne.sum())
                mx = float(np.nanmax(np.abs(a - b))) if n else 0.0
            if n:
                fields[f] = {'n_frames_not_bit_identical': n,
                             'max_abs_difference': mx,
                             'within_prereg_tolerance': bool(mx <= FLOAT_ATOL)}
        rows.append({'schedule': s, 'fields': fields})
    res = {'pinned': assert_pinned(),
           'pre_registration': 'doc/explorations/v52_final_qa.md section 2',
           'reference': '1-frame streaming run, same data and models',
           'prereg_float_tolerance': FLOAT_ATOL,
           'rows': rows}
    allm = [d['max_abs_difference'] for r in rows for d in r['fields'].values()]
    res['summary'] = {
        'fields_ever_not_bit_identical': sorted(
            {f for r in rows for f in r['fields']}),
        'max_abs_difference_over_all_schedules': max(allm) if allm else 0.0,
        'all_within_prereg_tolerance': all(
            d['within_prereg_tolerance'] for r in rows for d in r['fields'].values()),
    }
    OUT.write_text(json.dumps(res, indent=2) + '\n')
    return res


if __name__ == '__main__':
    print(json.dumps(main()['summary'], indent=2))
