"""M100 — pulse response of the frozen scorers (response-matrix plan, item 3 / §A3).

A bench test, not a field measurement. A known deformation is applied to a real undeformed
M100 reference series, held, and released **exactly**, and each scorer's response is recorded
against the same series without the deformation. The purpose is the one §A3 states: to find out
how much of the §13.7 recovery ordering a known, completely released deformation reproduces by
itself, so that whatever it reproduces becomes instrument specification and whatever it does not
becomes the next question. Nothing here fits, calibrates or changes anything in the frozen core,
and no §13 result is touched.

Pre-registered in §A2/§A3 before any run
----------------------------------------
* **Memory length.** With the deformation last present at frame T, the last frame whose score it
  can change is T+W-1 for reconstruction and T+W for structural. A response after that bound
  would mean the implementation holds state it is not supposed to hold. Checked per run.
* **Shapes.** impulse, rectangular, ramp, damped oscillation, time-reversed pulse.
* **Durations** shorter than, comparable to and longer than W; **several strengths**; directions
  **inside and outside** the retained subspace range(V_r).
* **The rectangle is the discriminating case.** In the flat interior of an additive rectangular
  pulse the one-step displacement is unchanged, so the structural measurand returns to its
  undeformed value while the reconstruction residual stays displaced; the two edges inject a
  displacement that stays in the structural window for W frames.
* **Termination, fixed in advance.** A scorer is *off* at the first frame whose ratio is below 1
  and which is followed by W consecutive frames all below 1; the off time is that first frame. A
  run not satisfied by T+4W is **censored** and contributes to no rate. A scorer that re-crosses
  after being declared off opens a new episode and the original off time stands.
* **Signed structural z is recorded**, not only its absolute value, because §A1.1 makes a
  below-mean structural tail an instrument artefact and an above-mean tail not one.

Choices made here, none of them pre-registered
----------------------------------------------
* The reference series is node 2 under M1-B, reference-period normal-candidate frames, the same
  construction `test_scorer_identities.py` uses; calibration is the first 800 frames and the
  deformation starts at frame 900, so no scorer window straddles the calibration boundary.
* `ratio = score / scorer.threshold`, each scorer against **its own** 99th-percentile calibration
  threshold. This rig has no GMM, so there are no per-regime thresholds and no `combined_tau`:
  the six-bit state here is *not* the production state of §13.6, only the same six scorers and the
  same bit order driven by one known input.
* Durations {1, 5, 20, 60} frames. Strengths {4, 8, 16, 32, 64, 128} in normalized feature
  units, which is **not** the grid first written down. §A3 fixed "several strengths" and not their
  values, and the first grid, {0.5 … 8}, was chosen before any run and turned out to leave the
  structural scorer silent in every cell (peak ratio 0.23 at amplitude 8 against a threshold of
  |z| = 4.47), so no ordering could be observed at all. The grid was widened after a response
  probe, whose numbers are in `pulse_amplitude_probe.csv`. This is a change to the experiment's
  operating point, made so that both scorers cross their thresholds; no prediction of §A1-§A3 was
  altered after seeing a run, and the probe is published rather than discarded.
* `reversed` is the time reverse of `damped`.
* **The observed co-firing run duration is recorded too**, on exactly the definition
  `dt_rec_field.py` uses in the field (the maximal interval in which both ratios are at or above
  1). The input duration L and the observed co-firing duration are *not the same quantity*: L is
  what is injected, the co-firing duration is what the instrument shows. Only the latter exists
  on both sides, so it is the one the two sides are stratified on; L/W stays as the design knob.
* **A threshold sensitivity pass.** This rig has one global threshold per scorer while production
  has one per regime. Because `ratio = score / threshold` and nothing else in the rule depends on
  the threshold, a production threshold is applied exactly by rescaling the bench ratio by
  `bench_threshold / production_threshold`; the off rule and the ordering are then recomputed.
  The production values are the ones `dt_rec_production_thresholds.csv` recovers from the pass 2
  caches as `raw / ratio`. No score is recomputed and no scorer is recalibrated.
* The two directions are derived, not chosen: an additive offset along u held over the whole
  window perturbs the delay vector by d(u) = 1_W (x) u, so
  ||P_r d(u)||^2 / ||d(u)||^2 = u'Mu / (W u'u) with M = sum_j (sum_w V_j[w,:])(sum_w V_j[w,:])',
  and the extreme directions are the top and bottom eigenvectors of M.

Usage::  python -m tests.m100.phase1.pulse_test
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lambda3_detector.streaming.drift_streaming import StreamingStructuralDriftScorer
from lambda3_detector.streaming.gradual_streaming import StreamingGradualScorer
from lambda3_detector.streaming.jump_streaming import StreamingJumpScorer
from lambda3_detector.streaming.kernel_streaming import StreamingKernelScorer
from lambda3_detector.streaming.reconstruction_streaming import StreamingReconstructionScorer
from lambda3_detector.streaming.structural_streaming import StreamingStructuralScorer
from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp

W = 20                      # delay window, frozen
PCT = 99.0                  # frozen percentile
N_FRAMES = 1600
CAL = 800                   # calibration = the first CAL frames of the undeformed series
T_ON = 900                  # first frame carrying the deformation
AMPS = (4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
DURS = (1, 5, 20, 60)       # < W, < W, = W, > W
SHAPES = ('impulse', 'rect', 'ramp', 'damped', 'reversed')
NAMES = ['jump', 'gradual', 'drift', 'recon', 'kernel', 'struct']
SIGNAL = {'jump', 'gradual', 'drift'}       # fed the row mean, as in nsad_wrapper


def reference_series() -> np.ndarray:
    D = dp.load_all([2])
    res, cal, rel = C.fit_adapters(D, [2])
    M = C.matrix('M1-B', C.ref_normal(D, [2])[2].iloc[:N_FRAMES], 2, cal, rel)
    return (M - M.mean(axis=0)) / (M.std(axis=0) + 1e-12)


def make_scorers():
    return {'jump': StreamingJumpScorer(percentile=PCT),
            'gradual': StreamingGradualScorer(percentile=PCT),
            'drift': StreamingStructuralDriftScorer(percentile=PCT),
            'recon': StreamingReconstructionScorer(delay_window=W, percentile=PCT),
            'kernel': StreamingKernelScorer(kernel='polynomial', degree=3, coef0=1.0,
                                            percentile=PCT),
            'struct': StreamingStructuralScorer(delay_window=W, percentile=PCT)}


def directions(recon: StreamingReconstructionScorer, d: int):
    """Top and bottom eigenvector of M; see the module docstring for the derivation."""
    V = recon._V.reshape(recon._V.shape[0], W, d)        # (k, W, d)
    S = V.sum(axis=1)                                    # (k, d) = sum over window blocks
    M = S.T @ S
    w, U = np.linalg.eigh(M)
    frac = w / W                                         # ||P_r d||^2 / ||d||^2 for that u
    return {'in_subspace': (U[:, -1], float(frac[-1])),
            'out_subspace': (U[:, 0], float(frac[0]))}


def deform(shape: str, L: int, amp: float, u: np.ndarray, n: int) -> np.ndarray:
    """Additive deformation, present on frames T_ON .. T_ON+L-1 and exactly zero after."""
    g = np.zeros(n)
    i = np.arange(L)
    if shape == 'impulse':
        L, i = 1, np.arange(1)
        g[T_ON] = 1.0
    elif shape == 'rect':
        g[T_ON:T_ON + L] = 1.0
    elif shape == 'ramp':
        g[T_ON:T_ON + L] = (i + 1) / L
    elif shape == 'damped':
        g[T_ON:T_ON + L] = np.exp(-3 * i / max(L, 1)) * np.cos(2 * np.pi * 3 * i / max(L, 1))
    elif shape == 'reversed':
        e = np.exp(-3 * i / max(L, 1)) * np.cos(2 * np.pi * 3 * i / max(L, 1))
        g[T_ON:T_ON + L] = e[::-1]
    else:
        raise ValueError(shape)
    return amp * np.outer(g, u)


def off_frame(ratio: dict, start: int, stop: int, hold: int = W):
    """The pre-registered rule: first t in [start, stop] with ratio<1 for `hold` frames running."""
    for t in range(start, stop + 1):
        if all(ratio.get(s, np.inf) < 1.0 for s in range(t, t + hold)):
            return t
    return None


def cofire_runs(rec_ratio: dict, str_ratio: dict, frames) -> list:
    """Maximal intervals in which BOTH ratios are >= 1 -- the field's composite-run definition."""
    out, cur = [], []
    for t in frames:
        if rec_ratio.get(t, 0.0) >= 1.0 and str_ratio.get(t, 0.0) >= 1.0:
            cur = cur + [t] if (cur and t == cur[-1] + 1) else [t]
        else:
            if cur:
                out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def cofire_bucket(k: int) -> str:
    """The same buckets dt_rec_field.py stratifies the field on."""
    return '1' if k <= 1 else '2-5' if k <= 5 else '6-20' if k <= 20 else '>20'


def pair_outcome(rr: dict, ss: dict, frames, T: int) -> dict:
    """fired / off / delta_t / order for one (recon, struct) ratio pair under the A3 rule."""
    out = {}
    for nm, v in (('recon', rr), ('struct', ss)):
        fired = any(v.get(t, 0.0) >= 1.0 for t in frames if t >= T_ON)
        off = off_frame(v, T_ON, T + 4 * W) if fired else None
        out[f'{nm}_fired'], out[f'{nm}_off'] = fired, off
        out[f'{nm}_censored'] = fired and off is None
    both = out['recon_fired'] and out['struct_fired']
    ro, so = out['recon_off'], out['struct_off']
    ok = both and ro is not None and so is not None
    out['pair_censored'] = both and not ok
    out['delta_t_rec_frames'] = (so - ro) if ok else None
    out['order'] = (None if not ok else 'together' if so == ro
                    else 'struct_last' if so > ro else 'recon_last')
    cr = cofire_runs(rr, ss, [t for t in frames if t >= T_ON])
    out['cofire_runs'] = len(cr)
    out['cofire_frames'] = len(cr[0]) if cr else 0
    out['cofire_frames_total'] = sum(len(c) for c in cr)
    return out


def production_thresholds():
    """The per-regime production thresholds, recovered from the pass 2 caches as raw/ratio."""
    f = dp.RES / 'dt_rec_production_thresholds.csv'
    if not f.exists():
        return []
    T = pd.read_csv(f)
    w = T.pivot_table(index=['condition', 'regime'], columns='scorer',
                      values='threshold_median')
    return [(c, int(r), float(row['recon']), float(row['struct']))
            for (c, r), row in w.iterrows()
            if np.isfinite(row.get('recon', np.nan)) and np.isfinite(row.get('struct', np.nan))]


def score_all(sc: dict, Y: np.ndarray, frames: range) -> dict:
    """ratio per scorer per frame, plus the signed structural z of its own measurand."""
    sig = Y.mean(axis=1)
    out = {n: {} for n in NAMES}
    out['struct_signed_z'] = {}
    for t in frames:
        for n in NAMES:
            s = sc[n]
            raw = s.score(sig if n in SIGNAL else Y, t)
            thr = s.threshold
            out[n][t] = float(raw) / float(thr) if thr else np.nan
        d = sc['struct']._step_distance(Y, t)
        out['struct_signed_z'][t] = float((d - sc['struct']._cal_mean) / sc['struct']._cal_std)
    return out


def net_flux_of(states: list) -> float:
    """Exit-eligible net flux (D12). No frame is missing in a bench run, so the two forms agree."""
    u = sorted(set(states))
    ix = {s: i for i, s in enumerate(u)}
    C_ = np.zeros((len(u), len(u)))
    for a, b in zip(states[:-1], states[1:]):
        C_[ix[a], ix[b]] += 1
    return float(np.abs((C_ - C_.T) / C_.sum()).sum() / 2) if C_.sum() else 0.0


def amplitude_probe(X, sc, dirs) -> pd.DataFrame:
    """The response probe that set the operating point; published, not discarded."""
    n, rows = len(X), []
    for sh, L in (('impulse', 1), ('rect', 60)):
        for dn, (u, _) in dirs.items():
            for amp in (8, 16, 32, 64, 128):
                T = T_ON + L - 1
                fr = range(T_ON - 2 * W, T + 5 * W + 1)
                c = score_all(sc, X + deform(sh, L, amp, u, n), fr)
                rows.append(dict(shape=sh, duration_frames=L, direction=dn, amplitude=amp,
                                 **{f'{nm}_peak_ratio': max(c[nm].values()) for nm in NAMES}))
    return pd.DataFrame(rows)


def main() -> None:
    X = reference_series()
    n, d = X.shape
    sc = make_scorers()
    sig0 = X.mean(axis=1)
    for name, s in sc.items():
        s.calibrate(sig0[:CAL] if name in SIGNAL else X[:CAL])
    dirs = directions(sc['recon'], d)

    bench_thr = {n: float(sc[n].threshold) for n in NAMES}
    prod_thr = production_thresholds()
    print(f'production threshold pairs loaded: {len(prod_thr)}')

    probe = amplitude_probe(X, sc, dirs)
    runs, frames_out, rect_rows, paths, sens_rows = [], [], [], [], []
    base_frames = range(T_ON - 2 * W, T_ON + max(DURS) + 4 * W + W + 1)
    base = score_all(sc, X, base_frames)

    plan = [(sh, L, a, dn) for sh in SHAPES
            for L in ((1,) if sh == 'impulse' else DURS)
            for a in AMPS for dn in dirs]
    for sh, L, amp, dn in plan:
        u, frac = dirs[dn]
        Y = X + deform(sh, L, amp, u, n)
        T = T_ON + L - 1                                   # last frame carrying it
        fr = range(T_ON - 2 * W, T + 4 * W + W + 1)
        cur = score_all(sc, Y, fr)

        rec = dict(shape=sh, duration_frames=L, amplitude=amp, direction=dn,
                   in_subspace_energy_fraction=frac, T_last_deformed=T,
                   duration_vs_W='shorter' if L < W else 'equal' if L == W else 'longer')
        # memory bound, pre-registered: nothing may respond past T+W-1 (recon) / T+W (struct)
        for nm, bound in (('recon', T + W - 1), ('struct', T + W)):
            after = [abs(cur[nm][t] - base[nm][t]) for t in fr if t > bound]
            rec[f'{nm}_max_abs_change_after_bound'] = max(after) if after else 0.0
            rec[f'{nm}_memory_bound_respected'] = (max(after) if after else 0.0) < 1e-9
        for nm in NAMES:
            fired = [t for t in fr if cur[nm][t] >= 1.0 and t >= T_ON]
            rec[f'{nm}_fired'] = bool(fired)
            rec[f'{nm}_first_fire'] = fired[0] if fired else None
            rec[f'{nm}_peak_ratio'] = max(cur[nm][t] for t in fr)
            rec[f'{nm}_peak_ratio_control'] = max(base[nm][t] for t in fr)
            off = off_frame(cur[nm], T_ON, T + 4 * W) if fired else None
            rec[f'{nm}_off'] = off
            rec[f'{nm}_censored'] = bool(fired) and off is None
            rec[f'{nm}_recovery_frames'] = (off - T) if off is not None else None
        # the quantity of interest
        ro, so = rec['recon_off'], rec['struct_off']
        both = rec['recon_fired'] and rec['struct_fired']
        rec['pair_censored'] = both and (ro is None or so is None)
        rec['delta_t_rec_frames'] = (so - ro) if (both and ro is not None and so is not None) else None
        rec['order'] = (None if not both or rec['pair_censored'] else
                        'together' if so == ro else 'struct_last' if so > ro else 'recon_last')
        # what the instrument SHOWS, on the field's own definition, as opposed to what was injected
        cr = cofire_runs(cur['recon'], cur['struct'], [t for t in fr if t >= T_ON])
        rec['cofire_runs'] = len(cr)
        rec['cofire_frames'] = len(cr[0]) if cr else 0
        rec['cofire_frames_total'] = sum(len(c) for c in cr)
        rec['cofire_bucket'] = cofire_bucket(rec['cofire_frames'])
        rec['L_over_W'] = L / W
        # sensitivity: the same run read against each production per-regime threshold pair
        for cond, regime, pr, ps in prod_thr:
            kr, ks = bench_thr['recon'] / pr, bench_thr['struct'] / ps
            o = pair_outcome({t: v * kr for t, v in cur['recon'].items()},
                             {t: v * ks for t, v in cur['struct'].items()}, fr, T)
            sens_rows.append(dict(threshold_set=f'{cond}/r{regime}', condition=cond,
                                  regime=regime, recon_threshold=pr, struct_threshold=ps,
                                  recon_over_struct_threshold=pr / ps,
                                  shape=sh, duration_frames=L, amplitude=amp, direction=dn,
                                  **o))
        sens_rows.append(dict(threshold_set='bench', condition='bench', regime=-1,
                              recon_threshold=bench_thr['recon'],
                              struct_threshold=bench_thr['struct'],
                              recon_over_struct_threshold=bench_thr['recon'] / bench_thr['struct'],
                              shape=sh, duration_frames=L, amplitude=amp, direction=dn,
                              recon_fired=rec['recon_fired'], recon_off=ro,
                              recon_censored=rec['recon_censored'],
                              struct_fired=rec['struct_fired'], struct_off=so,
                              struct_censored=rec['struct_censored'],
                              pair_censored=rec['pair_censored'],
                              delta_t_rec_frames=rec['delta_t_rec_frames'], order=rec['order'],
                              cofire_runs=rec['cofire_runs'], cofire_frames=rec['cofire_frames'],
                              cofire_frames_total=rec['cofire_frames_total']))
        # signed structural z while it is still firing after release
        tail = [cur['struct_signed_z'][t] for t in fr if t > T and cur['struct'][t] >= 1.0]
        rec['struct_tail_frames'] = len(tail)
        rec['struct_tail_signed_z_mean'] = float(np.mean(tail)) if tail else None
        rec['struct_tail_below_mean_fraction'] = float(np.mean([z < 0 for z in tail])) if tail else None
        # six-bit state path and its flux
        st = [sum((cur[nm][t] >= 1.0) << i for i, nm in enumerate(NAMES)) for t in fr]
        rec['distinct_states'] = len(set(st))
        rec['net_flux'] = net_flux_of(st)
        runs.append(rec)
        paths.append(dict(shape=sh, duration_frames=L, amplitude=amp, direction=dn,
                          path='>'.join(str(s) for s in dict.fromkeys(st))))

        # the rectangle decomposition: edges vs flat interior
        if sh == 'rect' and L >= 3:
            for part, ts in (('onset_edge', range(T_ON, min(T_ON + W, T + 1))),
                             ('flat_interior', range(T_ON + W, T + 1)),
                             ('release_edge', range(T + 1, T + 1 + W))):
                ts = [t for t in ts if t in cur['recon']]
                if not ts:
                    continue
                rect_rows.append(dict(
                    duration_frames=L, amplitude=amp, direction=dn, part=part, n_frames=len(ts),
                    recon_mean_ratio=float(np.mean([cur['recon'][t] for t in ts])),
                    struct_mean_ratio=float(np.mean([cur['struct'][t] for t in ts])),
                    struct_mean_signed_z=float(np.mean([cur['struct_signed_z'][t] for t in ts])),
                    recon_mean_ratio_control=float(np.mean([base['recon'][t] for t in ts])),
                    struct_mean_ratio_control=float(np.mean([base['struct'][t] for t in ts]))))
        if amp in (8.0, 128.0) and L in (1, 20, 60):
            for t in fr:
                frames_out.append(dict(shape=sh, duration_frames=L, amplitude=amp, direction=dn,
                                       frame=t, offset_from_T=t - T,
                                       **{f'{nm}_ratio': cur[nm][t] for nm in NAMES},
                                       struct_signed_z=cur['struct_signed_z'][t],
                                       recon_ratio_control=base['recon'][t],
                                       struct_ratio_control=base['struct'][t]))

    R = pd.DataFrame(runs)
    det = R[R.order.notna()]
    rates = (det.groupby(['shape', 'direction', 'duration_vs_W']).order
             .value_counts().unstack(fill_value=0).reset_index())
    S = pd.DataFrame(sens_rows)
    det_s = S[S.order.notna()]
    sens = (det_s.groupby(['threshold_set', 'recon_over_struct_threshold'])
            .apply(lambda g: pd.Series({
                'n_determined': len(g),
                'struct_last': float((g.order == 'struct_last').mean()),
                'together': float((g.order == 'together').mean()),
                'recon_last': float((g.order == 'recon_last').mean()),
                'at_plus_1': float((g.delta_t_rec_frames == 1).mean()),
                'median_delta_t': float(g.delta_t_rec_frames.median()),
                'mean_cofire_frames': float(g.cofire_frames.mean())}), include_groups=False)
            .reset_index().sort_values('recon_over_struct_threshold'))
    byco = (det.groupby('cofire_bucket')
            .apply(lambda g: pd.Series({
                'runs': len(g),
                'at_plus_1': float((g.delta_t_rec_frames == 1).mean()),
                'median': float(g.delta_t_rec_frames.median()),
                'struct_last': float((g.order == 'struct_last').mean()),
                'recon_last': float((g.order == 'recon_last').mean())}), include_groups=False)
            .reset_index())
    out = {'pulse_runs': R,
           'pulse_order_rates': rates,
           'pulse_threshold_sensitivity': S,
           'pulse_threshold_sensitivity_summary': sens,
           'pulse_by_cofire_duration': byco,
           'pulse_rect_decomposition': pd.DataFrame(rect_rows),
           'pulse_frames': pd.DataFrame(frames_out),
           'pulse_state_paths': pd.DataFrame(paths),
           'pulse_amplitude_probe': probe,
           'pulse_directions': pd.DataFrame(
               [dict(direction=k, in_subspace_energy_fraction=v[1],
                     l2_norm=float(np.linalg.norm(v[0]))) for k, v in dirs.items()])}
    dp.RES.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        v.to_csv(dp.RES / f'{k}.csv', index=False)
        print(f'{k+".csv":36s} {len(v):6d} rows')
    print()
    print('memory bound respected in every run:',
          bool(R.recon_memory_bound_respected.all() and R.struct_memory_bound_respected.all()))
    print('runs:', len(R), ' both scorers fired and uncensored:', len(det))
    if len(det):
        print(det.order.value_counts().to_string())
        print()
        print('--- bench, stratified on the OBSERVED co-firing run duration ---')
        print(byco.to_string(index=False))
        print()
        print('--- threshold sensitivity (bench row = the thresholds this rig used) ---')
        print(sens.to_string(index=False))


if __name__ == '__main__':
    main()
