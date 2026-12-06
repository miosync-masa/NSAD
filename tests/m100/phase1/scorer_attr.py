"""M100 Phase 1 — §13.3 which scorer reacted in the scorer-only quadrant.

Needs a `--scorers` run of `nsad_full` (`cache/nsad_scorers_<cond>.parquet`). It first checks that
the pass-2 run reproduces pass 1 exactly on the channels that matter (binary, unknown, state,
score); if it does not, nothing is reported for that condition and the mismatch is printed, because
the attribution would then belong to a different model.

For each condition it then answers, for the Q01 (unknown = 0, native binary = 1) frames and episodes:

  - which scorer carried the combined score, and how often more than one scorer was over its
    own regime threshold;
  - how the carrying scorer relates to the deviating physical subsystem of §11;
  - whether the carrying scorer predicts whether an unknown state follows within 24 h;
  - the same for Q11, so that the scorers of the scorer-only quadrant can be told from the
    scorers that fire together with an unknown state.

Descriptive only.

Usage::  python -m tests.m100.phase1.scorer_attr
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.nsad_report import CONDS
from tests.m100.phase1.quadrant import LEAD_H, SUBSYS_COLS, _subsys

CHANNELS = ('binary', 'unknown', 'regime')

# Two axes of the frozen six, read off the scorers themselves, not assigned by preference.
#   temporal: StreamingKernelScorer.score uses X[t] alone, so it is instantaneous; the other five
#             each hold a window (jump 5/20/50/200, gradual a causal Gaussian window,
#             drift local_window 200, struct and recon delay_window 20).
#   input:    nsad_wrapper._SIGNAL_SCORERS (jump, gradual, drift) are fed the scalar
#             buf.mean(axis=1); recon, struct and kernel are fed the full feature buffer.
TEMPORAL = {'StreamingKernelScorer': 'static_instantaneous'}
INPUT_AXIS = {'StreamingJumpScorer': 'scalar_signal_mean',
              'StreamingGradualScorer': 'scalar_signal_mean',
              'StreamingStructuralDriftScorer': 'scalar_signal_mean',
              'StreamingReconstructionScorer': 'multivariate_buffer',
              'StreamingStructuralScorer': 'multivariate_buffer',
              'StreamingKernelScorer': 'multivariate_buffer'}


def temporal_class(name: str) -> str:
    return TEMPORAL.get(name, 'dynamic_window')


def identity_check(cond: str) -> dict:
    p1 = dp.CACHE / f'nsad_eval_{cond}.parquet'
    p2 = dp.CACHE / f'nsad_eval_{cond}_pass2.parquet'
    if not p1.exists() or not p2.exists():
        return dict(condition=cond, status='missing',
                    detail=f'pass1={p1.exists()} pass2={p2.exists()}')
    A = pd.read_parquet(p1).sort_values(['node', 'timestamp']).reset_index(drop=True)
    B = pd.read_parquet(p2).sort_values(['node', 'timestamp']).reset_index(drop=True)
    d = dict(condition=cond, frames_pass1=len(A), frames_pass2=len(B))
    if len(A) != len(B):
        return dict(d, status='frame_count_differs')
    bad = {}
    for c in ('binary', 'unknown', 'state', 'regime'):
        bad[c] = int((A[c].values != B[c].values).sum())
    for c in ('score', 'log_likelihood', 'severity_margin'):
        bad[c] = int((~np.isclose(A[c].values, B[c].values, rtol=0, atol=1e-12,
                                  equal_nan=True)).sum())
    d.update({f'mismatch_{k}': v for k, v in bad.items()})
    d['status'] = 'identical' if max(bad.values()) == 0 else 'MISMATCH'
    return d


def load(cond: str) -> pd.DataFrame | None:
    p = dp.CACHE / f'nsad_scorers_{cond}.parquet'
    if not p.exists():
        return None
    S = pd.read_parquet(p)
    E = pd.read_parquet(dp.CACHE / f'nsad_eval_{cond}_pass2.parquet')[
        ['node', 'timestamp', 'severity_margin', 'log_likelihood', 'label', 'nc']]
    return S.merge(E, on=['node', 'timestamp'], how='left')


def frame_table(cond: str, S: pd.DataFrame) -> pd.DataFrame:
    u = S.unknown.values.astype(bool)
    b = S.binary.values.astype(bool)
    q = np.where(u & b, 'Q11', np.where(~u & b, 'Q01', np.where(u & ~b, 'Q10', 'Q00')))
    S = S.assign(quadrant=q)
    rows = []
    for (qd, sc), g in S[S.binary == 1].groupby(['quadrant', 'top_scorer']):
        rows.append(dict(condition=cond, quadrant=qd, top_scorer=sc, frames=len(g),
                         top_ratio_median=float(g.top_ratio.median()),
                         n_scorers_over_1_median=float(g.n_scorers_over_1.median()),
                         single_scorer_share=float((g.n_scorers_over_1 <= 1).mean()),
                         severity_median=float(np.nanmedian(g.severity_margin.values))))
    T = pd.DataFrame(rows)
    if len(T):
        T['share_within_quadrant'] = T.frames / T.groupby(['condition', 'quadrant']
                                                          ).frames.transform('sum')
    return T


def episode_table(cond: str, S: pd.DataFrame, SS: dict) -> pd.DataFrame:
    """Q01 episodes again, this time carrying the scorer that fired most often inside them."""
    lead = int(LEAD_H * 4)
    rows = []
    for n, g in S.groupby('node'):
        g = g.sort_values('timestamp').reset_index(drop=True)
        u = g.unknown.values.astype(bool)
        b = g.binary.values.astype(bool)
        t = pd.DatetimeIndex(g.timestamp)
        sub = SS.get(n)
        for a, z in dp.runs((~u) & b):
            w = g.iloc[a:z]
            vc = w.top_scorer.value_counts()
            after = u[z:z + lead]
            d = dict(condition=cond, node=int(n), start=t[a], end=t[z - 1], frames=int(z - a),
                     hours=(z - a) * .25,
                     dominant_scorer=str(vc.index[0]),
                     dominant_share=float(vc.iloc[0] / len(w)),
                     distinct_scorers=int(w.top_scorer.nunique()),
                     top_ratio_max=float(w.top_ratio.max()),
                     n_scorers_over_1_max=int(w.n_scorers_over_1.max()),
                     precedes_unknown=bool(after.any()),
                     # NOTE: row-counted, so it is not wall-clock time across a gap. Kept only as
                     # a diagnostic; the wall-clock, matched, censored version is in lead_matched.
                     lead_rows_h=float(np.argmax(after)) * .25 if after.any() else np.nan,
                     all_nc=bool(w.nc.fillna(False).all()))
            if sub is not None:
                sw = sub.reindex(t[a:z])
                if len(sw) and sw.notna().any().any():
                    mx = sw.abs().max(axis=0)
                    d['top_subsystem'] = str(mx.idxmax())
                    d['top_subsystem_score'] = float(mx.max())
                    d['n_subsystems_over_3sigma'] = int((mx > 3).sum())
            rows.append(d)
    return pd.DataFrame(rows)


def main():
    SS = _subsys()
    checks, F, E, missing = [], [], [], []
    for cond in CONDS:
        c = identity_check(cond)
        checks.append(c)
        if c['status'] == 'missing':
            missing.append(cond)
            continue
        if c['status'] != 'identical':
            print(f'!! {cond}: pass 2 does not reproduce pass 1 ({c}); not reported')
            continue
        S = load(cond)
        if S is None:
            missing.append(cond)
            continue
        F.append(frame_table(cond, S))
        E.append(episode_table(cond, S, SS))
    C = pd.DataFrame(checks)
    C.to_csv(dp.RES / 'nsad_pass2_identity_check.csv', index=False)
    pd.set_option('display.width', 250)
    print('=== pass 2 reproduces pass 1? ===')
    print(C.to_string(index=False))
    if missing:
        print('\nNO SCORER RUN YET:', ', '.join(missing))
    if not F:
        print('nothing to report')
        return
    Fd = pd.concat(F, ignore_index=True); Fd.to_csv(dp.RES / 'nsad_scorer_frames.csv', index=False)
    Ed = pd.concat(E, ignore_index=True); Ed.to_csv(dp.RES / 'nsad_scorer_episodes.csv', index=False)

    print('\n=== which scorer carried the alarm, by quadrant (share of that quadrant) ===')
    print(Fd.pivot_table(index=['condition', 'top_scorer'], columns='quadrant',
                         values='share_within_quadrant').round(4).to_string())

    print('\n=== static (instantaneous) against dynamic (windowed) scorers ===')
    print('The GMM likelihood channel is itself a function of the current frame alone, so a static')
    print('scorer is measuring much the same object; a dynamic scorer is not.')
    Fd2 = Fd.assign(temporal=Fd.top_scorer.map(temporal_class),
                    input_axis=Fd.top_scorer.map(INPUT_AXIS))
    for ax in ('temporal', 'input_axis'):
        g = Fd2.groupby(['condition', 'quadrant', ax]).frames.sum().reset_index()
        g['share'] = g.frames / g.groupby(['condition', 'quadrant']).frames.transform('sum')
        print(f'\n[{ax}]')
        print(g.pivot_table(index=['condition', ax], columns='quadrant',
                            values='share').round(4).to_string())
    print('\n=== how often was more than one scorer over its own threshold? ===')
    print(Fd.groupby(['condition', 'quadrant']).apply(
        lambda g: pd.Series({'frames': int(g.frames.sum()),
                             'single_scorer_share': round(float(
                                 (g.single_scorer_share * g.frames).sum() / g.frames.sum()), 4)}),
        include_groups=False).to_string())

    print('\n=== Q01 episodes: does the carrying scorer predict a following unknown state? ===')
    r = Ed.groupby(['condition', 'dominant_scorer']).agg(
        episodes=('frames', 'size'), h_median=('hours', 'median'),
        precedes=('precedes_unknown', 'sum'),
        dominant_share_median=('dominant_share', 'median'))
    r['precedes_rate'] = (r.precedes / r.episodes).round(4)
    print(r.round(3).to_string())

    if 'top_subsystem' in Ed:
        print('\n=== carrying scorer against the deviating subsystem (Q01 episodes) ===')
        print(pd.crosstab(Ed.dominant_scorer, Ed.top_subsystem).to_string())
        print('\n=== Q01 episodes with no subsystem over 3 sigma, by scorer ===')
        q = Ed[Ed.n_subsystems_over_3sigma == 0]
        rr = q.groupby('dominant_scorer').agg(episodes=('frames', 'size'),
                                              precedes=('precedes_unknown', 'sum'))
        rr['precedes_rate'] = (rr.precedes / rr.episodes).round(4)
        print(rr.round(3).to_string())


if __name__ == '__main__':
    main()
