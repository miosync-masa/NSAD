"""Phase 2B computational / operational profile (plan §5 H5). Descriptive.

Individual models: Phase 2A A1/A2 run logs (fit + inference in one process)
and the B0 size probe (measured A2 artifact sizes). Shared models: Phase 2B
fit and inference logs. A1 artifact sizes are DERIVED from a linear
size-vs-reference-frames fit over all measured artifacts (labelled).

Usage::  python -m tests.smd.phase2b.profile_phase2b
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.smd.paths import REPO_ROOT
from tests.smd.phase2b import groups as gr
from tests.smd.smd_datasets import machine_ids

OUT = REPO_ROOT / 'results' / 'smd_phase2b'
P2A = REPO_ROOT / 'results' / 'smd_phase2a'


def main():
    rows = []
    probe = pd.read_csv(OUT / 'b0_size_probe.csv').set_index('machine')
    shared_fit = {}
    for f in sorted((OUT / 'logs').glob('fit_g*_B*.log')):
        try:
            r = json.loads(f.read_text())
            shared_fit[(r['group'], r['condition'])] = r
        except Exception:
            pass
    # linear size model over every measured artifact
    xs = list(probe.n_ref_frames) + [r['n_ref_frames'] for r in shared_fit.values()]
    ys = list(probe.model_bytes) + [r['model_bytes'] for r in shared_fit.values()]
    slope, icpt = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)
    for m in machine_ids():
        for cond in ('A1', 'A2'):
            r = json.loads((P2A / 'logs' / f'{m}_{cond}.log').read_text())
            measured = cond == 'A2' and m in probe.index
            rows.append(dict(kind='individual', condition=cond, model_id=f'{m}_{cond}',
                             machine=m, group=gr.group_of(m), n_ref_frames=r['n_ref_frames'],
                             fit_s=r['fit_s'], fit_cpu_s=r.get('fit_cpu_s'),
                             inference_s=r['inference_s'], test_fps=r['test_fps'],
                             peak_rss_fit_plus_infer_mb=r['peak_rss_mb'],
                             model_bytes=float(probe.loc[m, 'model_bytes']) if measured
                             else float(slope * r['n_ref_frames'] + icpt),
                             model_bytes_source='measured (size probe)' if measured else 'derived (linear fit)'))
    for (g, cond), r in shared_fit.items():
        rows.append(dict(kind='shared_fit', condition=cond, model_id=f'g{g}_{cond}', group=g,
                         n_ref_frames=r['n_ref_frames'], fit_s=r['fit_s'], fit_cpu_s=r['fit_cpu_s'],
                         peak_rss_fit_mb=r['peak_rss_mb'], model_bytes=r['model_bytes'],
                         model_bytes_source='measured', K_selected=r['K_selected']))
    for f in sorted((OUT / 'logs').glob('infer_*_B*.log')):
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        rows.append(dict(kind='shared_infer', condition=r['condition'], model_id=f"g{r['group']}_{r['condition']}",
                         machine=r['machine'], group=r['group'], inference_s=r['inference_s'],
                         inference_cpu_s=r['inference_cpu_s'], test_fps=r['test_fps'],
                         rss_after_load_mb=r['rss_after_load_mb'],
                         rss_before_load_mb=r['rss_before_load_mb'],
                         peak_rss_infer_mb=r['peak_rss_mb'],
                         runtime_state_bytes=r['runtime_state_bytes'],
                         model_unchanged=r['model_unchanged']))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'computational_profile.csv', index=False)
    summ = []
    for cond in ('A1', 'A2'):
        s = df[(df.kind == 'individual') & (df.condition == cond)]
        summ.append(dict(condition=cond, n_models=len(s), total_ref_frames=int(s.n_ref_frames.sum()),
                         total_fit_h=s.fit_s.sum() / 3600, fit_s_per_model_median=s.fit_s.median(),
                         total_inference_h=s.inference_s.sum() / 3600,
                         test_fps_median=s.test_fps.median(),
                         total_model_mb_deployed=s.model_bytes.sum() / 1e6,
                         model_mb_per_machine_median=s.model_bytes.median() / 1e6,
                         peak_rss_mb_max=s.peak_rss_fit_plus_infer_mb.max(),
                         size_source=s.model_bytes_source.iloc[0]))
    for cond in ('B1', 'B2'):
        fi = df[(df.kind == 'shared_fit') & (df.condition == cond)]
        inf = df[(df.kind == 'shared_infer') & (df.condition == cond)]
        if fi.empty:
            continue
        per_machine_bytes = sum(fi.set_index('group').model_bytes.get(gr.group_of(m), np.nan)
                                for m in machine_ids())
        summ.append(dict(condition=cond, n_models=len(fi), total_ref_frames=int(fi.n_ref_frames.sum()),
                         total_fit_h=fi.fit_s.sum() / 3600, fit_s_per_model_median=fi.fit_s.median(),
                         total_inference_h=inf.inference_s.sum() / 3600 if len(inf) else np.nan,
                         test_fps_median=inf.test_fps.median() if len(inf) else np.nan,
                         total_model_mb_deployed=fi.model_bytes.sum() / 1e6,
                         total_model_mb_if_replicated=per_machine_bytes / 1e6,
                         peak_rss_mb_max=fi.peak_rss_fit_mb.max(),
                         peak_rss_infer_mb_max=inf.peak_rss_infer_mb.max() if len(inf) else np.nan,
                         rss_after_load_mb_median=inf.rss_after_load_mb.median() if len(inf) else np.nan,
                         runtime_state_bytes=int(inf.runtime_state_bytes.median()) if len(inf) else np.nan,
                         all_models_unchanged=bool(inf.model_unchanged.all()) if len(inf) else None,
                         n_machines_inferred=len(inf), size_source='measured'))
    s = pd.DataFrame(summ)
    s.to_csv(OUT / 'computational_summary.csv', index=False)
    (OUT / 'size_model.json').write_text(json.dumps(dict(bytes_per_ref_frame=slope, intercept_bytes=icpt,
                                                         n_points=len(xs))))
    print(s.round(3).to_string())
    print('size model: bytes = %.1f * frames + %.0f' % (slope, icpt))


if __name__ == '__main__':
    main()
