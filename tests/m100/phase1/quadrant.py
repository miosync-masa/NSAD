"""M100 Phase 1 — §13.2 the GMM x NSAD quadrant.

The engineering question of §13 is not whether NSAD beats the GMM likelihood channel as a detector.
§13.1 shows the two unknown channels are the same object by construction. The question is whether
the scorer channel carries observation information the likelihood channel does not.

The cross-tabulation uses the **native** scorer binary, i.e. the value before the unknown mask
overwrites it in `state = where(unknown, 2, binary)`:

                     | binary = 0                   | binary = 1
  ------------------ | ---------------------------- | ---------------------------------------
  unknown = 0        | Q00 known-normal, no scorer   | Q01 **scorer-only**: inside the known
                     |     deviation                 |     normal region, scorer deviation
  unknown = 1        | Q10 unknown state, no scorer  | Q11 compound: unknown and scorer
                     |     deviation                 |     deviation together

Q01 is the only quadrant that cannot be reached from the likelihood channel at all, so it is where
the engineering value of the scorer channel has to show up. For each Q01 episode this module records
duration, severity margin, the physical subsystem that deviated (the §11 standardised subsystem
scores, same frames), whether it is followed by an unknown frame within a lead window, and whether
it instead returns to Q00.

Two unknown channels are reported, because §9 defines two thresholds:
  `native`  the NSAD run's own unknown mask (the in-sample floor T0; identical to the GMM T0 channel)
  `T1`      the independent-calibration floor, which is the primary threshold of §14

Descriptive only. No threshold is tuned here, no scorer is removed, and no fault is diagnosed:
a scorer-only episode can be a real structural departure, a control action, or a sensor artefact,
and these data cannot separate them.

Usage::  python -m tests.m100.phase1.quadrant
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.nsad_report import CONDS

LEAD_H = 24               # a Q01 episode "precedes" an unknown frame if one follows within this
SUBSYS_COLS = ['Node Power', 'CPU Power', 'Memory Power', 'PSU', 'CPU Thermal', 'GPU Thermal',
               'Memory Thermal', 'Cooling', 'PCIe Thermal', 'Relational']


def _subsys() -> dict:
    out = {}
    for n in dp.NODES:
        p = dp.CACHE / f'subsystem_scores_node{n}.parquet'
        if p.exists():
            out[n] = pd.read_parquet(p)[SUBSYS_COLS]
    return out


def _unknown_t1(cond: str) -> pd.DataFrame | None:
    bud = 'all' if cond == 'M1-I' else 'compact'
    p = dp.CACHE / f'gmm_eval_{cond}_{bud}.parquet'
    if not p.exists():
        return None
    G = pd.read_parquet(p)[['node', 'timestamp', 'unknown_T1']]
    G['unknown_T1'] = pd.to_numeric(G.unknown_T1, errors='coerce')
    return G


def quadrant_counts(F: pd.DataFrame, cond: str, channel: str) -> pd.DataFrame:
    rows = []
    for n, g in F.groupby('node'):
        u = g['_u'].values
        b = g.binary.values.astype(bool)
        m = np.isfinite(u.astype(float)) if u.dtype != bool else np.ones(len(u), bool)
        u = u[m].astype(bool); b = b[m]
        nc = g.nc.values.astype(bool)[m]
        tot = max(len(u), 1)
        rows.append(dict(condition=cond, unknown_channel=channel, node=int(n), frames=int(len(u)),
                         q00=int((~u & ~b).sum()), q01=int((~u & b).sum()),
                         q10=int((u & ~b).sum()), q11=int((u & b).sum()),
                         q01_rate=float((~u & b).sum() / tot),
                         q10_rate=float((u & ~b).sum() / tot),
                         q11_rate=float((u & b).sum() / tot),
                         q01_rate_nc=float((~u & b)[nc].mean()) if nc.any() else np.nan))
    return pd.DataFrame(rows)


def q01_episodes(F: pd.DataFrame, cond: str, channel: str, SS: dict) -> pd.DataFrame:
    """One row per maximal run of Q01 frames."""
    lead = int(LEAD_H * 4)
    rows = []
    for n, g in F.groupby('node'):
        g = g.sort_values('timestamp').reset_index(drop=True)
        u = g['_u'].values
        if u.dtype != bool:
            keep = np.isfinite(u.astype(float))
            g = g[keep].reset_index(drop=True)
            u = g['_u'].values.astype(bool)
        else:
            u = u.astype(bool)
        b = g.binary.values.astype(bool)
        q01 = (~u) & b
        t = pd.DatetimeIndex(g.timestamp)      # keep the UTC tz: the subsystem cache is tz-aware
        S = SS.get(n)
        for a, z in dp.runs(q01):
            sev = g.severity_margin.values[a:z]
            sc = g.score.values[a:z]
            after = u[z:z + lead]
            # terminal classification: what the node does next
            nxt = 'end_of_record'
            if z < len(g):
                nxt = 'unknown' if u[z] else 'q00_recovery'
            d = dict(condition=cond, unknown_channel=channel, node=int(n),
                     start=t[a], end=t[z - 1], frames=int(z - a), hours=(z - a) * .25,
                     persistent=bool((z - a) >= 4),
                     score_max=float(np.nanmax(sc)) if len(sc) else np.nan,
                     score_median=float(np.nanmedian(sc)) if len(sc) else np.nan,
                     severity_median=float(np.nanmedian(sev)) if len(sev) else np.nan,
                     severity_max=float(np.nanmax(sev)) if len(sev) else np.nan,
                     ll_median=float(np.nanmedian(g.log_likelihood.values[a:z])),
                     regimes=','.join(str(int(r)) for r in sorted(set(g.regime.values[a:z]))),
                     next_frame=nxt,
                     precedes_unknown=bool(after.any()),
                     lead_frames_to_unknown=int(np.argmax(after)) if after.any() else -1,
                     all_nc=bool(g.nc.values[a:z].all()),
                     any_label_critical=bool((g.label.values[a:z] == 2).any()),
                     any_power_off=bool(g.power_off_like.values[a:z].any()))
            if S is not None:
                w = S.reindex(t[a:z])
                if len(w) and w.notna().any().any():
                    mx = w.abs().max(axis=0)
                    d['top_subsystem'] = str(mx.idxmax())
                    d['top_subsystem_score'] = float(mx.max())
                    d['n_subsystems_over_3sigma'] = int((mx > 3).sum())
                    for c in SUBSYS_COLS:
                        d[f'sub_{c}'] = float(mx.get(c, np.nan))
            rows.append(d)
    return pd.DataFrame(rows)


def lead_baserate(F: pd.DataFrame, cond: str, channel: str) -> pd.DataFrame:
    """Control for `precedes_unknown`: the unconditional chance that an unknown frame occurs
    within LEAD_H, measured at every frame, and at Q00 frames only. Without it the conditional
    rate at the end of a Q01 episode cannot be read as a lead indicator."""
    lead = int(LEAD_H * 4)
    rows = []
    for n, g in F.groupby('node'):
        g = g.sort_values('timestamp')
        u = g['_u'].values
        if u.dtype != bool:
            keep = np.isfinite(u.astype(float))
            g = g[keep]
            u = g['_u'].values.astype(bool)
        else:
            u = u.astype(bool)
        b = g.binary.values.astype(bool)
        # forward-looking window: does an unknown frame occur in (t, t+LEAD_H] ?
        nxt = np.zeros(len(u), bool)
        c = np.concatenate([np.cumsum(u.astype(int)), [0]])
        for i in range(len(u)):
            j = min(i + 1 + lead, len(u))
            nxt[i] = (c[j - 1] - (c[i - 1] if i > 0 else 0)) > 0 if j > i else False
        q00 = (~u) & (~b)
        rows.append(dict(condition=cond, unknown_channel=channel, node=int(n), frames=int(len(u)),
                         any_frame_lead_rate=float(nxt.mean()),
                         q00_frame_lead_rate=float(nxt[q00].mean()) if q00.any() else np.nan,
                         unknown_frame_rate=float(u.mean())))
    return pd.DataFrame(rows)


def main():
    SS = _subsys()
    counts, eps, base, missing = [], [], [], []
    for cond in CONDS:
        p = dp.CACHE / f'nsad_eval_{cond}.parquet'
        if not p.exists():
            missing.append(cond)
            continue
        F = pd.read_parquet(p).sort_values(['node', 'timestamp'])
        # channel 1: the run's own unknown mask (= GMM T0)
        F1 = F.copy(); F1['_u'] = F1.unknown.values.astype(bool)
        counts.append(quadrant_counts(F1, cond, 'native_T0'))
        eps.append(q01_episodes(F1, cond, 'native_T0', SS))
        base.append(lead_baserate(F1, cond, 'native_T0'))
        # channel 2: the independent-calibration floor T1
        G = _unknown_t1(cond)
        if G is not None:
            F2 = F.merge(G, on=['node', 'timestamp'], how='inner')
            F2['_u'] = F2.unknown_T1.values
            counts.append(quadrant_counts(F2, cond, 'T1'))
            eps.append(q01_episodes(F2, cond, 'T1', SS))
            base.append(lead_baserate(F2, cond, 'T1'))
    if missing:
        print('NOT RUN (no NSAD cache):', ', '.join(missing))
    if not counts:
        print('no NSAD output; nothing written')
        return
    Cd = pd.concat(counts, ignore_index=True)
    Ed = pd.concat(eps, ignore_index=True)
    Bd = pd.concat(base, ignore_index=True)
    Bd.to_csv(dp.RES / 'nsad_lead_baserate.csv', index=False)
    Cd.to_csv(dp.RES / 'nsad_quadrant_counts.csv', index=False)
    Ed.to_csv(dp.RES / 'nsad_q01_episodes.csv', index=False)
    pd.set_option('display.width', 250)

    print('\n=== quadrant occupancy, frame-pooled over nodes (%) ===')
    agg = Cd.groupby(['condition', 'unknown_channel'])[['q00', 'q01', 'q10', 'q11']].sum()
    print((100 * agg.div(agg.sum(axis=1), axis=0)).round(3).to_string())
    print('\n=== Q01 rate per node: median / worst ===')
    print(Cd.groupby(['condition', 'unknown_channel']).q01_rate.agg(['median', 'max']).round(4).to_string())

    print('\n=== Q01 episodes ===')
    print(Ed.groupby(['condition', 'unknown_channel']).agg(
        episodes=('frames', 'size'), persistent=('persistent', 'sum'),
        h_median=('hours', 'median'), h_max=('hours', 'max'),
        sev_median=('severity_median', 'median'), sev_max=('severity_max', 'max'),
        precedes_unknown=('precedes_unknown', 'sum'),
        recovers_to_q00=('next_frame', lambda s: int((s == 'q00_recovery').sum())),
        into_unknown=('next_frame', lambda s: int((s == 'unknown').sum()))).round(3).to_string())

    print('\n=== lead-indicator control: P(unknown within 24 h) ===')
    print(Bd.groupby(['condition', 'unknown_channel'])[
        ['any_frame_lead_rate', 'q00_frame_lead_rate', 'unknown_frame_rate']]
        .median().round(4).to_string())
    print('(compare with precedes_unknown / episodes above; a Q01 episode is a lead indicator only '
          'if its conditional rate exceeds the q00_frame_lead_rate control)')

    if 'top_subsystem' in Ed:
        print('\n=== Q01 episodes by deviating subsystem (native_T0) ===')
        E0 = Ed[Ed.unknown_channel == 'native_T0']
        print(E0.groupby(['condition', 'top_subsystem']).agg(
            episodes=('frames', 'size'), h_median=('hours', 'median'),
            top_score_median=('top_subsystem_score', 'median'),
            precedes_unknown=('precedes_unknown', 'sum')).round(2).to_string())
        print('\n=== how many Q01 episodes have NO subsystem above 3 sigma ===')
        print(E0.groupby('condition').n_subsystems_over_3sigma.apply(
            lambda s: f'{int((s == 0).sum())} of {len(s)}').to_string())

        print('\n=== the decisive split: does the scorer channel carry information BEYOND '
              'per-subsystem amplitude? ===')
        print('If the episodes with no subsystem above 3 sigma still precede unknown states more '
              'often than the Q00 control, the scorer channel is reacting to something the '
              'subsystem amplitude scores do not represent.')
        for ch in ('native_T0', 'T1'):
            E = Ed[Ed.unknown_channel == ch]
            if not len(E) or 'n_subsystems_over_3sigma' not in E:
                continue
            B = Bd[Bd.unknown_channel == ch]
            r = E.assign(amp=np.where(E.n_subsystems_over_3sigma > 0, 'subsystem>3sigma',
                                      'no subsystem>3sigma')).groupby(['condition', 'amp']).agg(
                episodes=('frames', 'size'), precedes=('precedes_unknown', 'sum'),
                h_median=('hours', 'median'),
                lead_h_median=('lead_frames_to_unknown',
                               lambda s: float(np.median(s[s >= 0])) * .25 if (s >= 0).any() else np.nan))
            r['precedes_rate'] = (r.precedes / r.episodes).round(4)
            ctrl = B.groupby('condition').q00_frame_lead_rate.median()
            r = r.join(ctrl.rename('q00_control'), on='condition')
            r['enrichment_x'] = (r.precedes_rate / r.q00_control).round(2)
            print(f'\n[{ch}]')
            print(r.round(4).to_string())

        print('\n=== per-node robustness: is the enrichment carried by one node? ===')
        ctrl = Bd[Bd.unknown_channel == 'native_T0'].set_index(['condition', 'node']).q00_frame_lead_rate
        E = Ed[Ed.unknown_channel == 'native_T0']
        pn = E.groupby(['condition', 'node']).agg(episodes=('frames', 'size'),
                                                  precedes=('precedes_unknown', 'sum'))
        pn['rate'] = pn.precedes / pn.episodes
        pn['control'] = ctrl.reindex(pn.index).values
        pn['enrichment_x'] = (pn.rate / pn.control.replace(0, np.nan)).round(2)
        print(pn.groupby('condition').apply(lambda g: pd.Series({
            'nodes': len(g), 'nodes_enriched_gt_1x': int((g.enrichment_x > 1).sum()),
            'enrichment_median': round(float(g.enrichment_x.median()), 2),
            'enrichment_min': round(float(g.enrichment_x.min()), 2),
            'enrichment_max': round(float(g.enrichment_x.max()), 2)}),
            include_groups=False).to_string())
        pn.reset_index().to_csv(dp.RES / 'nsad_q01_lead_per_node.csv', index=False)


if __name__ == '__main__':
    main()
