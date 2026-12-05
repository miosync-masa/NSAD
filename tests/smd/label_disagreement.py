"""SMD Phase 1 — additional exploratory Label Disagreement Audit.

Independent of the frozen Phase 1 evaluation: official labels and the
official FP definition are NOT changed, and no alarm is re-classified as a
true positive. Protocol: doc/explorations/smd_label_disagreement_audit.md
§1 (written and committed before this module was run on the full results).

Channels audited: C (State != 0, primary), A (native binary), B (State 2).
FP frame = alarm on a label-0 frame.

Outputs -> results/smd_phase1/label_disagreement/

Usage::  python -m tests.smd.label_disagreement
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.smd.metrics import runs
from tests.smd.paths import PER_MACHINE, RESULTS
from tests.smd.smd_datasets import (label_events, load_interpretation,
                                    load_labels, load_test, load_train,
                                    machine_ids)

OUT = RESULTS / 'label_disagreement'
OUT.mkdir(parents=True, exist_ok=True)
WINDOWS = (5, 15, 30, 60, 120, 360)
FAR_GAP = 360                 # "far from any event" (both sides)
PERSIST = 120                 # persistent-shift duration rule
Z_MARGINAL = 3.0              # transient_marginal rule (robust |z|)
REF_W = 120                   # reference window before an episode
N_SHIFT = 1000
MIN_SHIFT = 1000
SEED = 20261205
CHS = {'C': lambda p: p['test_state'] != 0,
       'A': lambda p: p['test_binary'].astype(bool),
       'B': lambda p: p['test_unknown_mask'].astype(bool)}
SCORER_KEYS = ['StreamingJumpScorer', 'StreamingGradualScorer',
               'StreamingStructuralDriftScorer', 'StreamingReconstructionScorer',
               'StreamingKernelScorer', 'StreamingStructuralScorer']


# ----------------------------------------------------------------- helpers
def dist_arrays(n, events):
    """frames since previous event end (t - last_end_frame), frames until next
    event start (s - t); NaN where no such event. Defined for every frame."""
    since = np.full(n, np.nan)
    until = np.full(n, np.nan)
    last_end = None
    ei = 0
    starts = [s for s, _ in events]
    ends = [e for _, e in events]
    # since previous end
    j = 0
    for t in range(n):
        while j < len(ends) and ends[j] <= t:
            last_end = ends[j] - 1
            j += 1
        if last_end is not None:
            since[t] = t - last_end
    k = len(starts) - 1
    nxt = None
    for t in range(n - 1, -1, -1):
        while k >= 0 and starts[k] > t:
            nxt = starts[k]
            k -= 1
        if nxt is not None:
            until[t] = nxt - t
    return since, until


def window_masks(n, events, y):
    """Boolean label-0 masks for pre-onset (1..W before s) and post-end
    (1..W after last event frame) windows."""
    pre, post = {}, {}
    since, until = dist_arrays(n, events)
    norm = ~y
    for W in WINDOWS:
        pre[W] = norm & (until >= 1) & (until <= W)
        post[W] = norm & (since >= 1) & (since <= W)
    return pre, post, since, until


def episode_table(alarm, y, events):
    """Classify maximal alarm runs relative to label events."""
    rows = []
    starts = np.array([s for s, _ in events]) if events else np.array([], int)
    ends = np.array([e for _, e in events]) if events else np.array([], int)
    for a, b in runs(alarm):
        ov = [(s, e) for s, e in events if s < b and e > a]
        r = dict(ep_start=a, ep_end=b, duration=b - a,
                 n_fp_frames=int((~y[a:b]).sum()))
        if not ov:
            r['kind'] = 'isolated'
            before = ends[ends <= a]
            after = starts[starts >= b]
            r['gap_to_prev_end'] = int(a - (before.max() - 1)) if len(before) else np.nan
            r['gap_to_next_start'] = int(after.min() - (b - 1)) if len(after) else np.nan
            r['lead'] = 0
            r['event_start'] = -1
        else:
            s0, e0 = ov[0]
            r['event_start'], r['event_end'] = s0, e0
            if a < s0:
                r['kind'] = 'pre_connected'       # starts in label-0, runs into event
                r['lead'] = int(s0 - a)
            else:
                r['kind'] = 'inside_or_trailing'
                r['lead'] = 0
            r['trail'] = int(max(0, b - ov[-1][1]))
            r['gap_to_prev_end'] = np.nan
            r['gap_to_next_start'] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def robust_stats(tr):
    med = np.median(tr, axis=0)
    scale = 1.4826 * np.median(np.abs(tr - med), axis=0)
    sd = tr.std(axis=0)
    scale = np.where(scale > 0, scale, np.where(sd > 0, sd, np.nan))
    return med, scale


def scorer_ratios(p, summ):
    """Per-frame per-scorer ratio raw/(thr_{regime,scorer}*tau_regime)."""
    reg = p['test_regimes']
    thr = summ['thresholds_per_regime']
    tau = summ['combined_tau']
    R = np.zeros((len(SCORER_KEYS), len(reg)))
    for j, k in enumerate(SCORER_KEYS):
        raw = p[f'test_raw_{k}']
        th = np.array([thr[str(r)][k] for r in range(len(thr))])
        ta = np.array([tau[str(r)] for r in range(len(tau))])
        t = th[reg]
        R[j] = np.where(np.isfinite(t) & (t > 0), raw / (t + 1e-12), 0.0) / ta[reg]
    return R


def interp_for_event(interp, s, e):
    best, ov_best = None, 0
    for a, b, d in interp:
        ov = min(b, e) - max(a, s)
        if ov > ov_best:
            best, ov_best = d, ov
    return best


# ------------------------------------------------------------- per machine
def audit_machine(mi, m, flooded):
    p = dict(np.load(PER_MACHINE / f'{m}_nsad.npz'))
    summ = json.loads((PER_MACHINE / f'{m}_nsad.json').read_text())
    yv = load_labels(m).astype(bool)
    n = len(yv)
    ev = label_events(yv.astype(int))
    pre, post, since, until = window_masks(n, ev, yv)
    norm = ~yv
    res = dict(machine=m, flooded=flooded)
    fp_rows, ep_all, shift_rows = [], [], []
    etC = pd.DataFrame()
    rng = np.random.default_rng(SEED + mi)
    shifts = rng.integers(MIN_SHIFT, max(MIN_SHIFT + 1, n - MIN_SHIFT), N_SHIFT)
    for ch, f in CHS.items():
        al = f(p)
        fp = al & norm
        n_fp = int(fp.sum())
        res[f'{ch}_n_fp'] = n_fp
        res[f'{ch}_fp_rate_normal'] = n_fp / max(norm.sum(), 1)
        # (1) distances of every FP frame
        if ch == 'C':
            idx = np.flatnonzero(fp)
            fp_rows.append(pd.DataFrame(dict(
                machine=m, t=idx, since_prev_end=since[idx],
                until_next_start=until[idx], state=p['test_state'][idx])))
        # (2)(3) fractions + enrichment vs machine FP rate on normal frames
        base = n_fp / max(norm.sum(), 1)
        for W in WINDOWS:
            for side, msk in (('pre', pre[W]), ('post', post[W])):
                k = int((fp & msk).sum())
                nm = int(msk.sum())
                res[f'{ch}_{side}{W}_fp_frac_of_fp'] = k / n_fp if n_fp else np.nan
                res[f'{ch}_{side}{W}_alarm_rate'] = k / nm if nm else np.nan
                res[f'{ch}_{side}{W}_enrichment'] = (k / nm) / base if nm and base else np.nan
                res[f'{ch}_{side}{W}_normal_frames'] = nm
        # (4)(5) episodes
        et = episode_table(al, yv, ev)
        if ch == 'C':
            etC = et
        if len(et):
            et.insert(0, 'channel', ch)
            et.insert(0, 'machine', m)
            ep_all.append(et)
        pc = et[et.kind == 'pre_connected'] if len(et) else et
        res[f'{ch}_n_episodes'] = len(et)
        res[f'{ch}_n_pre_connected'] = len(pc)
        res[f'{ch}_events_with_pre_connected'] = (pc.event_start.nunique()
                                                  if len(pc) else 0)
        res[f'{ch}_lead_median'] = float(pc.lead.median()) if len(pc) else np.nan
        # (9) circular-shift null: preserves alarm run structure & occupancy
        obs_pc = sum(1 for s, _ in ev if s >= 1 and al[s - 1] and al[s])
        obs_pre = int((fp & pre[30]).sum())
        null_pc, null_pre = [], []
        for sh in shifts:
            a2 = np.roll(al, int(sh))
            null_pre.append(int((a2 & pre[30]).sum()))
            # events whose frame s-1 and s are both alarmed (pre-connected)
            null_pc.append(sum(1 for s, _ in ev if s >= 1 and a2[s - 1] and a2[s]))
        null_pc, null_pre = np.array(null_pc), np.array(null_pre)
        res[f'{ch}_obs_pre30_fp'] = obs_pre
        res[f'{ch}_null_pre30_fp_mean'] = float(null_pre.mean())
        res[f'{ch}_p_pre30'] = float((1 + (null_pre >= obs_pre).sum()) / (1 + N_SHIFT))
        res[f'{ch}_obs_pre_connected_events'] = obs_pc
        res[f'{ch}_null_pre_connected_mean'] = float(null_pc.mean())
        res[f'{ch}_p_pre_connected'] = float((1 + (null_pc >= obs_pc).sum()) / (1 + N_SHIFT))
        shift_rows.append(dict(machine=m, channel=ch, null_pc=null_pc, null_pre=null_pre,
                               obs_pc=obs_pc, obs_pre=obs_pre))

    # ---- (6) channel agreement for C pre-connected episodes ---------------
    tr, te = load_train(m), load_test(m)
    med, scale = robust_stats(tr)
    const = np.flatnonzero(tr.std(axis=0) == 0)
    valid = np.isfinite(scale)
    rz = np.abs(te - med) / np.where(valid, scale, 1.0)
    rz[:, ~valid] = 0.0
    interp = load_interpretation(m)
    agree = []
    if len(etC):
        for _, r in etC[etC.kind == 'pre_connected'].iterrows():
            s, e = int(r.event_start), int(r.event_end)
            dims = interp_for_event(interp, s, e)
            if not dims:
                continue
            truth = set(d - 1 for d in dims)
            a = int(r.ep_start)
            lead_win = rz[a:s]
            ref = rz[max(0, a - REF_W):a]
            if len(ref) == 0:
                continue
            delta = lead_win.mean(axis=0) - ref.mean(axis=0)
            delta[~valid] = -np.inf
            k = len(truth)
            top = set(np.argsort(-delta, kind='stable')[:k].tolist())
            in_win = rz[s:min(e, s + 60)].mean(axis=0) - ref.mean(axis=0)
            in_win[~valid] = -np.inf
            top_in = set(np.argsort(-in_win, kind='stable')[:k].tolist())
            n_cand = int(valid.sum())
            agree.append(dict(
                machine=m, event_start=s, lead=int(r.lead), k=k,
                n_candidate_channels=n_cand,
                overlap_lead=len(top & truth), overlap_in_event=len(top_in & truth),
                expected_overlap_random=k * k / n_cand,
                jaccard_lead=len(top & truth) / len(top | truth),
                lead_top_channels=';'.join(f'ch{c:02d}' for c in sorted(top)),
                interpretation_channels=';'.join(f'ch{c:02d}' for c in sorted(truth))))

    # ---- (7)(8) far-from-event FP episodes (channel C) ----------------------
    far_rows = []
    if len(etC):
        R = scorer_ratios(p, summ)
        iso = etC[etC.kind == 'isolated']
        for _, r in iso.iterrows():
            g1 = r.gap_to_prev_end if np.isfinite(r.gap_to_prev_end) else np.inf
            g2 = r.gap_to_next_start if np.isfinite(r.gap_to_next_start) else np.inf
            if min(g1, g2) <= FAR_GAP:
                continue
            a, b = int(r.ep_start), int(r.ep_end)
            st = p['test_state'][a:b]
            seg_rz = rz[a:b][:, valid & (tr.std(axis=0) > 0)]
            const_dep = bool(len(const) and (te[a:b][:, const] != tr[0, const]).any())
            max_rz = float(seg_rz.max()) if seg_rz.size else 0.0
            lead_sc = R[:, a:b].max(axis=1)
            dur = b - a
            if const_dep:
                cat = 'const_channel'
            elif dur >= PERSIST:
                cat = 'persistent_shift'
            elif max_rz > Z_MARGINAL:
                cat = 'transient_marginal'
            else:
                cat = 'unexplained'
            ch_top = np.argsort(-rz[a:b].mean(axis=0))[:3]
            far_rows.append(dict(
                machine=m, ep_start=a, ep_end=b, duration=dur, category=cat,
                frac_state2=float((st == 2).mean()), frac_state1=float((st == 1).mean()),
                margin_median=float(np.median(p['test_severity_margin'][a:b])),
                margin_max=float(np.max(p['test_severity_margin'][a:b])),
                ll_median=float(np.median(p['test_log_likelihood'][a:b])),
                regimes=';'.join(map(str, np.unique(p['test_regimes'][a:b]))),
                conf_median=float(np.median(p['test_regime_confidence'][a:b])),
                max_robust_z_nonconst=max_rz,
                top_channels=';'.join(f'ch{c:02d}' for c in ch_top),
                dominant_scorer=SCORER_KEYS[int(np.argmax(lead_sc))],
                **{f'max_ratio_{k.replace("Streaming", "").replace("Scorer", "")}': float(v)
                   for k, v in zip(SCORER_KEYS, lead_sc)}))
    return (res, pd.concat(fp_rows) if fp_rows else pd.DataFrame(),
            pd.concat(ep_all) if ep_all else pd.DataFrame(),
            pd.DataFrame(agree), pd.DataFrame(far_rows), shift_rows)


def main():
    rs = pd.read_csv(RESULTS / 'regime_statistics.csv').set_index('machine')
    R, FP, EP, AG, FAR, SH = [], [], [], [], [], []
    for mi, m in enumerate(machine_ids()):
        res, fp, ep, ag, far, sh = audit_machine(
            mi, m, bool(rs.loc[m, 'unknown_flooded']))
        R.append(res); FP.append(fp); EP.append(ep); AG.append(ag); FAR.append(far)
        SH.extend(sh)
        print(m, 'audited', flush=True)
    summ = pd.DataFrame(R)
    summ.to_csv(OUT / 'machine_summary.csv', index=False)
    fp = pd.concat(FP)
    fp.to_csv(OUT / 'fp_frames_channelC.csv.gz', index=False, compression='gzip')
    ep = pd.concat(EP)
    ep.to_csv(OUT / 'alarm_episodes.csv', index=False)
    ep[ep.kind == 'pre_connected'].to_csv(OUT / 'pre_connected_cases.csv', index=False)
    ag = pd.concat(AG)
    ag.to_csv(OUT / 'channel_agreement.csv', index=False)
    far = pd.concat(FAR)
    far.to_csv(OUT / 'far_fp_episodes.csv', index=False)

    # pooled null (sum over machines of each shift draw), by stratum
    pooled = {}
    for ch in CHS:
        for stratum in ('all', 'flooded', 'not_flooded'):
            sel = [s for s in SH if s['channel'] == ch and (
                stratum == 'all' or (stratum == 'flooded') == bool(
                    rs.loc[s['machine'], 'unknown_flooded']))]
            if not sel:
                continue
            obs_pc = sum(s['obs_pc'] for s in sel)
            obs_pre = sum(s['obs_pre'] for s in sel)
            npc = np.sum([s['null_pc'] for s in sel], axis=0)
            npre = np.sum([s['null_pre'] for s in sel], axis=0)
            pooled[f'{ch}_{stratum}'] = dict(
                machines=len(sel),
                obs_pre_connected_events=int(obs_pc),
                null_pre_connected_mean=float(npc.mean()),
                null_pre_connected_95=float(np.percentile(npc, 95)),
                p_pre_connected=float((1 + (npc >= obs_pc).sum()) / (1 + N_SHIFT)),
                obs_pre30_fp_frames=int(obs_pre),
                null_pre30_fp_mean=float(npre.mean()),
                p_pre30=float((1 + (npre >= obs_pre).sum()) / (1 + N_SHIFT)))
    # FP fractions pooled
    agg = {}
    for ch in CHS:
        for W in WINDOWS:
            for side in ('pre', 'post'):
                k = sum(r[f'{ch}_{side}{W}_fp_frac_of_fp'] * r[f'{ch}_n_fp']
                        for r in R if r[f'{ch}_n_fp'])
                tot = sum(r[f'{ch}_n_fp'] for r in R)
                nm = sum(r[f'{ch}_{side}{W}_normal_frames'] for r in R)
                al = sum((r[f'{ch}_{side}{W}_alarm_rate'] or 0) * r[f'{ch}_{side}{W}_normal_frames']
                         for r in R if r[f'{ch}_{side}{W}_normal_frames'])
                agg[f'{ch}_{side}{W}'] = dict(
                    frac_of_all_fp=k / tot, window_normal_frames=nm,
                    alarm_rate_in_window=al / nm if nm else None,
                    median_machine_enrichment=float(summ[f'{ch}_{side}{W}_enrichment'].median()))
    far_cat = far.groupby('category').agg(
        episodes=('duration', 'size'), frames=('duration', 'sum'),
        machines=('machine', 'nunique'),
        median_duration=('duration', 'median'),
        frac_state2_mean=('frac_state2', 'mean')).reset_index().to_dict('records')
    agree_sum = dict(
        n_cases=len(ag),
        overlap_lead_sum=int(ag.overlap_lead.sum()) if len(ag) else 0,
        overlap_in_event_sum=int(ag.overlap_in_event.sum()) if len(ag) else 0,
        expected_random_sum=float(ag.expected_overlap_random.sum()) if len(ag) else 0,
        k_sum=int(ag.k.sum()) if len(ag) else 0,
        lead_ge5_cases=int((ag.lead >= 5).sum()) if len(ag) else 0,
        overlap_lead_ge5=int(ag[ag.lead >= 5].overlap_lead.sum()) if len(ag) else 0,
        expected_random_ge5=float(ag[ag.lead >= 5].expected_overlap_random.sum()) if len(ag) else 0)
    out = dict(pooled_null=pooled, fp_window_fractions=agg,
               far_fp_categories=far_cat, channel_agreement=agree_sum,
               pre_connected_lead=ep[ep.kind == 'pre_connected'].groupby('channel')
               .lead.describe().to_dict('index'))
    (OUT / 'audit_summary.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
