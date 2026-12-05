"""SMD Phase 1 — E3 pre-label-onset structural change (exploratory).

Protocol: doc/explorations/experiment_plan_smd_phase1.md §6.3 (frozen).
Uses saved detector outputs only (no new detector). Unit of analysis = event.

Outputs: pre_onset_windows.csv (every pre/control window), pre_onset_exclusions.csv,
pre_onset_analysis.csv (per W × observable summary with hierarchical
bootstrap CIs), pre_onset_h4_h5.json, pre_onset_trajectories.npz.

Usage::  python -m tests.smd.pre_onset
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from tests.smd.metrics import runs
from tests.smd.paths import PER_MACHINE, RESULTS
from tests.smd.smd_datasets import label_events, load_labels, machine_ids

WINDOWS = (5, 15, 30, 60, 120)
GUARD = 120
RADIUS = 1440
N_CTRL = 5
SEED = 20261204
N_BOOT = 2000
TRAJ = (120, 60)                       # frames before / after onset

DRIFT, GRAD, RECON = ('raw_StreamingStructuralDriftScorer',
                      'raw_StreamingGradualScorer',
                      'raw_StreamingReconstructionScorer')
SLOPE_SERIES = {'margin': 'severity_margin', 'score': 'score',
                'drift': DRIFT, 'gradual': GRAD, 'recon': RECON,
                'conf': 'regime_confidence'}
OBS = (['margin_mean', 'margin_slope', 'margin_p90', 'll_mean',
        'score_mean', 'score_slope', 'drift_mean', 'drift_slope',
        'gradual_mean', 'gradual_slope', 'recon_mean', 'recon_slope',
        'conf_mean', 'conf_min', 'conf_slope', 'transition_rate',
        'regime_entropy', 'dominant_share', 'state1_occ', 'state2_occ',
        'alarm_any'])


def _slope(v: np.ndarray) -> float:
    if len(v) < 2:
        return 0.0
    x = np.arange(len(v), dtype=float)
    x -= x.mean()
    return float(np.dot(x, v - v.mean()) / np.dot(x, x))


def _finite(v):
    v = np.asarray(v, dtype=np.float64)
    big = np.finfo(np.float64).max / 1e6
    return np.clip(np.nan_to_num(v, nan=0.0, posinf=big, neginf=-big), -big, big)


def window_features(p: dict, s: int, e: int) -> dict:
    f = {}
    for name, key in SLOPE_SERIES.items():
        v = _finite(p[f'test_{key}'][s:e])
        f[f'{name}_mean'] = float(np.mean(v))
        f[f'{name}_slope'] = _slope(v)
    f['margin_p90'] = float(np.percentile(_finite(p['test_severity_margin'][s:e]), 90))
    f['ll_mean'] = float(np.mean(_finite(p['test_log_likelihood'][s:e])))
    f['conf_min'] = float(np.min(p['test_regime_confidence'][s:e]))
    reg = p['test_regimes'][s:e]
    f['transition_rate'] = float((reg[1:] != reg[:-1]).sum()) / (e - s)
    cnt = np.bincount(reg)
    q = cnt[cnt > 0] / cnt.sum()
    f['regime_entropy'] = float(-(q * np.log(q)).sum())
    f['dominant_share'] = float(cnt.max() / cnt.sum())
    st = p['test_state'][s:e]
    f['state1_occ'] = float((st == 1).mean())
    f['state2_occ'] = float((st == 2).mean())
    f['alarm_any'] = float((st != 0).any())
    f['dominant_regime'] = int(cnt.argmax())
    return f


def control_candidates(y: np.ndarray, W: int) -> np.ndarray:
    """Control end c valid iff [c-W-GUARD, c+GUARD) is entirely label-0."""
    n = len(y)
    bad = np.concatenate([[0], np.cumsum(y.astype(int))])
    c = np.arange(W + GUARD, n - GUARD + 1)
    ok = (bad[c + GUARD] - bad[c - W - GUARD]) == 0
    return c[ok]


def lead_run(state: np.ndarray, t: int) -> int:
    """Length of the State!=0 run ending at t-1 (0 if state[t-1]==0)."""
    k = 0
    while t - 1 - k >= 0 and state[t - 1 - k] != 0:
        k += 1
    return k


def hier_boot(values: pd.DataFrame, stat, rng, n=N_BOOT):
    """Two-stage bootstrap: machines, then events within machine."""
    groups = [g for _, g in values.groupby('machine')]
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        parts = []
        for i in pick:
            g = groups[i]
            parts.append(g.iloc[rng.integers(0, len(g), len(g))])
        out.append(stat(pd.concat(parts)))
    out = np.asarray(out, dtype=float)
    return np.nanpercentile(out, [2.5, 97.5])


def _auroc(pre, ctl):
    y = np.r_[np.ones(len(pre)), np.zeros(len(ctl))]
    s = np.r_[pre, ctl]
    if len(pre) == 0 or len(ctl) == 0 or np.all(s == s[0]):
        return 0.5
    return float(roc_auc_score(y, s))


def main():
    rows, excl = [], []
    traj = {k: [] for k in ('margin', 'score', 'conf', 'state2')}
    traj_ctl = {k: [] for k in traj}
    h4 = []
    for mi, m in enumerate(machine_ids()):
        p = dict(np.load(PER_MACHINE / f'{m}_nsad.npz'))
        y = load_labels(m)
        n = len(y)
        ev = label_events(y)
        st = p['test_state']
        for ei, (t0, t1) in enumerate(ev):
            rng = np.random.default_rng(SEED + 1000 * mi + ei)
            # H4: first State-2 vs first binary in [t0-120, end)
            lo = max(0, t0 - 120)
            u = np.flatnonzero(p['test_unknown_mask'][lo:t1])
            b = np.flatnonzero(p['test_binary'][lo:t1])
            h4.append(dict(machine=m, event_index=ei,
                           first_unknown=(lo + u[0] - t0) if len(u) else np.nan,
                           first_binary=(lo + b[0] - t0) if len(b) else np.nan))
            # trajectories (NaN outside test range)
            for k, key in (('margin', 'test_severity_margin'),
                           ('score', 'test_score'),
                           ('conf', 'test_regime_confidence')):
                seg = np.full(sum(TRAJ), np.nan)
                a, z = t0 - TRAJ[0], t0 + TRAJ[1]
                src = _finite(p[key])
                seg[max(0, -a):sum(TRAJ) - max(0, z - n)] = src[max(0, a):min(n, z)]
                traj[k].append(seg)
            seg = np.full(sum(TRAJ), np.nan)
            a, z = t0 - TRAJ[0], t0 + TRAJ[1]
            seg[max(0, -a):sum(TRAJ) - max(0, z - n)] = (st[max(0, a):min(n, z)] == 2)
            traj['state2'].append(seg)
            for W in WINDOWS:
                base = dict(machine=m, event_index=ei, onset=t0, W=W)
                if t0 - W < 0:
                    excl.append(dict(base, reason='insufficient_test_history'))
                    continue
                if y[t0 - W:t0].any():
                    excl.append(dict(base, reason='overlaps_other_event'))
                    continue
                f = window_features(p, t0 - W, t0)
                f['lead_run'] = lead_run(st, t0)
                rows.append(dict(base, kind='pre', ctrl_index=-1, **f))
                cand = control_candidates(y, W)
                near = cand[np.abs(cand - t0) <= RADIUS]
                if len(near) >= N_CTRL:
                    pick = rng.choice(near, N_CTRL, replace=False)
                else:
                    rest = np.setdiff1d(cand, near)
                    rest = rest[np.argsort(np.abs(rest - t0), kind='stable')]
                    pick = np.r_[near, rest[:N_CTRL - len(near)]].astype(int)
                if len(pick) == 0:
                    excl.append(dict(base, reason='no_control_candidates'))
                    rows.pop()
                    continue
                for ci, c in enumerate(pick):
                    fc = window_features(p, int(c) - W, int(c))
                    fc['lead_run'] = lead_run(st, int(c))
                    rows.append(dict(base, kind='control', ctrl_index=ci,
                                     ctrl_end=int(c), **fc))
                    if W == 120 and ci == 0:
                        a, z = int(c) - TRAJ[0], int(c) + TRAJ[1]
                        if a >= 0 and z <= n:
                            traj_ctl['margin'].append(_finite(p['test_severity_margin'][a:z]))
                            traj_ctl['score'].append(_finite(p['test_score'][a:z]))
                            traj_ctl['conf'].append(p['test_regime_confidence'][a:z])
                            traj_ctl['state2'].append((st[a:z] == 2).astype(float))
        print(m, 'done', flush=True)

    win = pd.DataFrame(rows)
    win.to_csv(RESULTS / 'pre_onset_windows.csv', index=False)
    pd.DataFrame(excl).to_csv(RESULTS / 'pre_onset_exclusions.csv', index=False)
    np.savez_compressed(
        RESULTS / 'pre_onset_trajectories.npz',
        **{f'event_{k}': np.asarray(v) for k, v in traj.items()},
        **{f'control_{k}': np.asarray(v) for k, v in traj_ctl.items()},
        offsets=np.arange(-TRAJ[0], TRAJ[1]))

    rng = np.random.default_rng(SEED)
    summ = []
    obs = OBS + ['lead_run']
    for W in WINDOWS:
        w = win[win.W == W]
        pre = w[w.kind == 'pre'].set_index(['machine', 'event_index'])
        ctl = w[w.kind == 'control'].groupby(['machine', 'event_index'])[obs].mean()
        paired = pre[obs].join(ctl, rsuffix='_ctl').reset_index()
        allctl = w[w.kind == 'control']
        for o in obs:
            d = paired[o] - paired[f'{o}_ctl']
            pp = paired.assign(d=d)
            auc = _auroc(pre[o].values, allctl[o].values)
            ci_d = hier_boot(pp, lambda x: np.median(x['d']), rng, n=N_BOOT)

            def auc_stat(x, o=o):
                # pre values of resampled events vs their own controls
                keys = set(zip(x.machine, x.event_index))
                cc = allctl[[k in keys for k in zip(allctl.machine, allctl.event_index)]]
                return _auroc(x[o].values, cc[o].values)
            ci_a = hier_boot(pp, auc_stat, rng, n=400)
            summ.append(dict(
                W=W, observable=o, n_events=len(paired),
                n_machines=paired.machine.nunique(),
                pre_median=float(pre[o].median()),
                pre_q25=float(pre[o].quantile(.25)), pre_q75=float(pre[o].quantile(.75)),
                ctl_median=float(allctl[o].median()),
                ctl_q25=float(allctl[o].quantile(.25)), ctl_q75=float(allctl[o].quantile(.75)),
                paired_diff_median=float(np.median(d)),
                paired_diff_ci_lo=float(ci_d[0]), paired_diff_ci_hi=float(ci_d[1]),
                cliffs_delta=2 * auc - 1, auroc=auc,
                auroc_ci_lo=float(ci_a[0]), auroc_ci_hi=float(ci_a[1]),
                ci_excludes_zero=bool(ci_d[0] > 0 or ci_d[1] < 0)))
        print('W', W, 'summarized', flush=True)
    sm = pd.DataFrame(summ)
    sm.to_csv(RESULTS / 'pre_onset_analysis.csv', index=False)

    # ---- H4 -------------------------------------------------------------
    h4d = pd.DataFrame(h4)
    both = h4d.dropna()
    k = int((both.first_unknown < both.first_binary).sum())
    tie = int((both.first_unknown == both.first_binary).sum())
    nb = len(both)

    def wilson(k, n, z=1.96):
        if n == 0:
            return (np.nan, np.nan)
        ph = k / n
        den = 1 + z * z / n
        c = (ph + z * z / (2 * n)) / den
        h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        return (c - h, c + h)
    res = dict(h4=dict(
        n_events=len(h4d), n_both_channels=nb, unknown_first=k, ties=tie,
        binary_first=nb - k - tie, frac_unknown_first=k / nb if nb else np.nan,
        wilson95=wilson(k, nb),
        unknown_only=int((h4d.first_unknown.notna() & h4d.first_binary.isna()).sum()),
        binary_only=int((h4d.first_unknown.isna() & h4d.first_binary.notna()).sum()),
        unknown_first_before_onset=int((both.first_unknown < 0).sum()),
        binary_first_before_onset=int((both.first_binary < 0).sum())))
    h4d.to_csv(RESULTS / 'pre_onset_h4_events.csv', index=False)

    # ---- H5: LOMO logistic regression vs a-priori single feature ------------
    h5 = {}
    for W in WINDOWS:
        w = win[win.W == W].copy()
        w['y'] = (w.kind == 'pre').astype(int)
        X = w[OBS].values.astype(float)
        X = np.sign(X) * np.log1p(np.abs(X))         # fixed compressive transform
        prob = np.full(len(w), np.nan)
        for m in w.machine.unique():
            te = (w.machine == m).values
            tr = ~te
            if w.y[tr].nunique() < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), w.y[tr])
            prob[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        ok = ~np.isnan(prob)
        w = w[ok].assign(prob=prob[ok])
        auc_multi = float(roc_auc_score(w.y, w.prob))
        auc_single = float(roc_auc_score(w.y, w.margin_mean))
        # bootstrap over machines (cluster)
        ms = w.machine.unique()
        bm, bs = [], []
        for _ in range(1000):
            pick = rng.choice(ms, len(ms))
            ww = pd.concat([w[w.machine == mm] for mm in pick])
            if ww.y.nunique() < 2:
                continue
            bm.append(roc_auc_score(ww.y, ww.prob))
            bs.append(roc_auc_score(ww.y, ww.margin_mean))
        diff = np.asarray(bm) - np.asarray(bs)
        h5[W] = dict(auroc_multi_lomo=auc_multi,
                     auroc_multi_ci=np.percentile(bm, [2.5, 97.5]).tolist(),
                     auroc_margin_mean=auc_single,
                     auroc_margin_ci=np.percentile(bs, [2.5, 97.5]).tolist(),
                     diff_ci=np.percentile(diff, [2.5, 97.5]).tolist(),
                     n_windows=int(len(w)))
    res['h5'] = h5

    # ---- false pre-onset warnings and lead -----------------------------------
    warn = {}
    for W in WINDOWS:
        w = win[win.W == W]
        warn[W] = dict(
            pre_alarm_any=float(w[w.kind == 'pre'].alarm_any.mean()),
            control_alarm_any=float(w[w.kind == 'control'].alarm_any.mean()),
            pre_state2_any=float((w[w.kind == 'pre'].state2_occ > 0).mean()),
            control_state2_any=float((w[w.kind == 'control'].state2_occ > 0).mean()))
    w = win[win.W == 120]
    res['warnings'] = warn
    res['lead_run'] = dict(
        pre=w[w.kind == 'pre'].lead_run.describe().to_dict(),
        control=w[w.kind == 'control'].lead_run.describe().to_dict(),
        pre_frac_positive=float((w[w.kind == 'pre'].lead_run > 0).mean()),
        control_frac_positive=float((w[w.kind == 'control'].lead_run > 0).mean()))
    # regime composition diagnostic (pre vs control)
    res['regime_composition'] = {
        int(W): dict(
            pre_dominant_share=float(win[(win.W == W) & (win.kind == 'pre')].dominant_share.mean()),
            ctl_dominant_share=float(win[(win.W == W) & (win.kind == 'control')].dominant_share.mean()))
        for W in WINDOWS}
    (RESULTS / 'pre_onset_h4_h5.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    print(sm[sm.ci_excludes_zero].to_string())


if __name__ == '__main__':
    main()
