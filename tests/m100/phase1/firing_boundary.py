"""M100 — analytic firing boundaries in the deformation amplitude (response-matrix plan, Q4-A/Q4-B).

A bench study, not a field measurement, and **not** an amplitude sweep. Nothing here fits,
calibrates or changes anything in the frozen core, no §13 or Phase 1 result is touched, no existing
cache is read or written, and nothing here is used to select anything on Rack 30.

Q4-A. The derivation
--------------------
Put the deformed series at ``x'_t = x_t + a h_t`` with ``h`` a fixed shape times a fixed unit
direction, and hold the normalization, the projection basis ``V``, the calibration constants and
the thresholds fixed. Then **both** delay-embedded measurands are exactly quadratic in ``a``.

*Structural.* ``D_S(t)^2 = sum_{s=t-W+1}^{t} ||x_s - x_{s-1}||^2`` (the identity verified in
``test_scorer_identities.py``). With ``d_s = x_s - x_{s-1}`` and ``e_s = h_s - h_{s-1}``,

    D_S(t;a)^2 = A_t a^2 + 2 B_t a + C_t,
    A_t = sum_s ||e_s||^2,  B_t = sum_s <d_s, e_s>,  C_t = D_S(t;0)^2.

*Reconstruction.* ``D_R(t) = ||(I-P)(z_t - mu)||`` with ``P = V^T V``. With ``eta_t`` the delay
vector of ``h`` at ``t``, ``g_t = (I-P) eta_t`` and ``w_t = (I-P)(z_t - mu)``,

    D_R(t;a)^2 = P_t a^2 + 2 Q_t a + R_t,
    P_t = ||g_t||^2,  Q_t = <w_t, g_t>,  R_t = D_R(t;0)^2.

``A_t >= 0`` and ``P_t >= 0``, so both parabolas open upwards (or degenerate to a line).

*The two firing rules are not the same shape, and this is read off the shipped code.*
``StreamingReconstructionScorer.score`` returns ``D_R`` itself, uncentred, so it is **one-sided**:
it fires iff ``D_R >= thr_R``. ``StreamingStructuralScorer.score`` returns
``|(D_S - m)/s|`` against a threshold calibrated on ``|z|``, so it is **two-sided**: it fires iff
``D_S >= U := m + s*thr_S`` **or** ``D_S <= L := m - s*thr_S``.

*Squaring introduces no extra solutions, and the reason has to be checked, not assumed.*
``D_S >= U <=> D_S^2 >= U^2`` holds because ``D_S >= 0`` and ``U > 0``; ``D_S <= L <=> D_S^2 <= L^2``
holds because ``D_S >= 0`` and only when ``L >= 0``. **When ``L < 0`` the lower branch is empty for
every amplitude** -- equivalently, when ``m/s < thr_S`` no frame can ever fire below the calibration
mean, which is the exact criterion §A3.2 reports. The code tests ``L`` and does not solve a
quadratic whose solutions would not be solutions of the original inequality.

So per frame the firing set in ``a`` is, with ``A_t > 0``:

* reconstruction fires **outside** the roots of ``P_t a^2 + 2 Q_t a + (R_t - thr_R^2)``;
* structural fires **outside** the roots of ``A_t a^2 + 2 B_t a + (C_t - U^2)`` (upper branch)
* and **between** the roots of ``A_t a^2 + 2 B_t a + (C_t - L^2)`` (lower branch, only if L >= 0).

Negative ``a`` is kept throughout: ``-a h`` is as physical an input as ``+a h`` -- it is the same
shape applied in the opposite direction -- so a negative critical amplitude is a real boundary and
not an artefact to be discarded.

The union of every critical amplitude over every frame in the horizon partitions the ``a``-axis into
open intervals **on which each scorer's firing bit at each frame is constant**, hence on which the
whole (reconstruction, structural) bit sequence is constant. That makes the amplitude axis
enumerable instead of searchable: there is no grid and no sweep.

The partition is exact for these two scorers only. The other four are not quadratic in ``a`` (three
are fed the row mean, the kernel scorer is a degree-3 polynomial), and they are not needed: the
co-firing run of Q4 is defined by exactly these two bits.

*Direction and amplitude separate, and not symmetrically.* For a unit direction ``u`` and a scalar
shape ``g``, ``e_s = (g_s - g_{s-1}) u``, so ``A_t = ||u||^2 sum_s (g_s - g_{s-1})^2`` is **the same
for every unit direction**: the structural boundary does not depend on the direction at all.
``P_t = ||(I-P) eta_t||^2`` does. A direction with little energy inside the retained subspace
therefore raises the reconstruction residual at the same amplitude and leaves structural untouched,
which is why the two have to be chosen as separate knobs when the aim is to put reconstruction near
its threshold.

Q4-B. What is asked of the enumeration
--------------------------------------
Whether a co-firing run of 1-5 frames is constructible at all, in a fixed regime with a single
pulse; **not** whether such amplitudes explain the field histogram, and **nothing here is fitted to
that histogram**. Per amplitude interval the module records the achievable co-firing run durations,
the interval that produces each firing pattern, the interval's width as a stability measure, the
signed structural z, each scorer's firing duration, the return-time difference, re-firing, and the
state cycle.

Usage::  python -m tests.m100.phase1.firing_boundary
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.pulse_test import (CAL, DURS, SHAPES, T_ON, W, deform, directions,
                                          make_scorers, off_frame, reference_series)

EPS = 1e-12
VERIFY_OTHER = 24            # representative points checked numerically outside the Q4-B target


# --------------------------------------------------------------------------- the quadratics

def struct_quadratic(X: np.ndarray, H: np.ndarray, frames) -> dict:
    """A_t, B_t, C_t with D_S(t;a)^2 = A a^2 + 2 B a + C."""
    d = np.diff(X, axis=0)                       # d_s = x_s - x_{s-1}, row s-1
    e = np.diff(H, axis=0)
    aa = np.einsum('ij,ij->i', e, e)
    bb = np.einsum('ij,ij->i', d, e)
    cc = np.einsum('ij,ij->i', d, d)
    out = {}
    for t in frames:
        sl = slice(t - W, t)                     # s = t-W+1 .. t  ->  diff rows t-W .. t-1
        out[t] = (float(aa[sl].sum()), float(bb[sl].sum()), float(cc[sl].sum()))
    return out


def recon_quadratic(rec, X: np.ndarray, H: np.ndarray, frames) -> dict:
    """P_t, Q_t, R_t with D_R(t;a)^2 = P a^2 + 2 Q a + R."""
    V, mu = rec._V, rec._mean
    out = {}
    for t in frames:
        z = X[t - W + 1:t + 1].reshape(-1)
        eta = H[t - W + 1:t + 1].reshape(-1)
        zc = z - mu
        w = zc - (zc @ V.T) @ V                  # (I - P)(z - mu)
        g = eta - (eta @ V.T) @ V                # (I - P) eta
        out[t] = (float(g @ g), float(w @ g), float(w @ w))
    return out


def roots(A: float, B: float, C: float):
    """Real roots of A a^2 + 2 B a + C, as a sorted list. A >= 0."""
    if abs(A) <= EPS:
        return [] if abs(B) <= EPS else [-C / (2 * B)]
    disc = B * B - A * C
    if disc < 0:
        return []
    r = np.sqrt(disc)
    return sorted(((-B - r) / A, (-B + r) / A))


def fires_recon(P, Q, R, thr2, a):
    return P * a * a + 2 * Q * a + R >= thr2


def fires_struct(A, B, C, U, L, a):
    v = A * a * a + 2 * B * a + C
    return (v >= U * U) or (L >= 0.0 and v <= L * L)


# --------------------------------------------------------------------------- the partition

def critical_amplitudes(sq_s: dict, sq_r: dict, thr_r: float, U: float, L: float) -> np.ndarray:
    out = []
    for t, (A, B, C) in sq_s.items():
        out += roots(A, B, C - U * U)
        if L >= 0.0:
            out += roots(A, B, C - L * L)
    for t, (P, Q, R) in sq_r.items():
        out += roots(P, Q, R - thr_r * thr_r)
    a = np.array(sorted(set(np.round(out, 12))), float)
    return a[np.isfinite(a)]


def bits_at(sq_s, sq_r, thr_r, U, L, frames, a):
    """(recon_bit, struct_bit) per frame at amplitude a, from the closed forms alone."""
    t2 = thr_r * thr_r
    return [(fires_recon(*sq_r[t], t2, a), fires_struct(*sq_s[t], U, L, a)) for t in frames]


# --------------------------------------------------------------------------- run-level readout

def episodes(flags: list) -> list:
    """Maximal runs of True, as (start_index, length)."""
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j + 1 < n and flags[j + 1]:
                j += 1
            out.append((i, j - i + 1))
            i = j + 1
        else:
            i += 1
    return out


def readout(frames, bits, T: int, signed_z=None) -> dict:
    """Everything Q4-B asks of one amplitude interval."""
    rb = [b[0] for b in bits]
    sb = [b[1] for b in bits]
    co = [x and y for x, y in zip(rb, sb)]
    idx = {t: i for i, t in enumerate(frames)}
    rr = {t: (1.0 if rb[idx[t]] else 0.0) for t in frames}
    ss = {t: (1.0 if sb[idx[t]] else 0.0) for t in frames}
    on = [t for t in frames if t >= T_ON]
    ro = off_frame(rr, T_ON, T + 4 * W) if any(rb[idx[t]] for t in on) else None
    so = off_frame(ss, T_ON, T + 4 * W) if any(sb[idx[t]] for t in on) else None
    ce = [(frames[i], k) for i, k in episodes(co)]
    ce_on = [(f, k) for f, k in ce if f >= T_ON]
    re_ = [(frames[i], k) for i, k in episodes(rb) if frames[i] >= T_ON]
    se = [(frames[i], k) for i, k in episodes(sb) if frames[i] >= T_ON]
    st = [(2 if b[1] else 0) + (1 if b[0] else 0) for b in bits]
    path = [s for s in dict.fromkeys(st)]
    tail = ([signed_z[t] for t in frames if t > T and sb[idx[t]]] if signed_z else [])
    return dict(
        recon_fired=any(rb[idx[t]] for t in on), struct_fired=any(sb[idx[t]] for t in on),
        recon_off=ro, struct_off=so,
        delta_t_rec_frames=(so - ro) if (ro is not None and so is not None) else None,
        order=(None if ro is None or so is None else
               'together' if so == ro else 'struct_last' if so > ro else 'recon_last'),
        recon_fire_frames=sum(k for _, k in re_), struct_fire_frames=sum(k for _, k in se),
        recon_episodes=len(re_), struct_episodes=len(se),
        recon_refires=max(len(re_) - 1, 0), struct_refires=max(len(se) - 1, 0),
        cofire_runs=len(ce_on), cofire_frames=(ce_on[0][1] if ce_on else 0),
        cofire_all_durations='|'.join(str(k) for _, k in ce_on),
        cofire_frames_total=sum(k for _, k in ce_on),
        n_states=len(set(st)), state_path='>'.join(str(s) for s in path),
        is_cycle=len(path) > 2 and path[0] == st[-1],
        struct_tail_frames=len(tail),
        struct_tail_signed_z_mean=(float(np.mean(tail)) if tail else None),
        struct_tail_below_mean_fraction=(float(np.mean([z < 0 for z in tail])) if tail else None))


# --------------------------------------------------------------------------- main

def main() -> None:
    X = reference_series()
    n, d = X.shape
    sc = make_scorers()
    sig0 = X.mean(axis=1)
    for name, s in sc.items():
        s.calibrate(sig0[:CAL] if name in ('jump', 'gradual', 'drift') else X[:CAL])
    rec, stc = sc['recon'], sc['struct']
    dirs = directions(rec, d)
    thr_r = float(rec.threshold)
    m, sd, thr_s = float(stc._cal_mean), float(stc._cal_std), float(stc.threshold)
    U, L = m + sd * thr_s, m - sd * thr_s
    print(f'recon: one-sided, threshold {thr_r:.4f}')
    print(f'struct: two-sided, m {m:.4f}  s {sd:.4f}  thr(|z|) {thr_s:.4f}')
    print(f'        upper U = m + s*thr = {U:.4f};  lower L = m - s*thr = {L:.4f}')
    print(f'        m/s = {m / sd:.4f} {"<" if m / sd < thr_s else ">="} thr  -> lower branch '
          f'{"EMPTY for every amplitude" if L < 0 else "reachable"}\n')

    ident, ivals, pats = [], [], []
    plan = [(sh, Lp, dn) for sh in SHAPES for Lp in ((1,) if sh == 'impulse' else DURS)
            for dn in dirs]
    rng = np.random.default_rng(20261206)

    for sh, Lp, dn in plan:
        u, frac = dirs[dn]
        T = T_ON + Lp - 1
        frames = list(range(T_ON - 2 * W, T + 4 * W + W + 1))
        frames = [t for t in frames if W <= t < n]
        H = deform(sh, Lp, 1.0, u, n)                     # unit amplitude; a scales it
        sq_s = struct_quadratic(X, H, frames)
        sq_r = recon_quadratic(rec, X, H, frames)

        # --- Q4-A step 1: the identities against the implementation, at machine precision
        for a in (-7.0, -0.5, 0.0, 3.0, 29.0):
            Y = X + a * H
            for t in (T_ON, T, T + W - 1, T + W, frames[-1]):
                if t not in sq_s:
                    continue
                A, B, C = sq_s[t]
                P, Q, R = sq_r[t]
                got_s = stc._step_distance(Y, t) ** 2
                got_r = rec._residual(rec._delay_vec(Y, t)) ** 2
                ident.append(dict(shape=sh, duration_frames=Lp, direction=dn, amplitude=a, frame=t,
                                  struct_sq_closed_form=A * a * a + 2 * B * a + C,
                                  struct_sq_measured=got_s,
                                  recon_sq_closed_form=P * a * a + 2 * Q * a + R,
                                  recon_sq_measured=got_r))

        # --- Q4-A step 2: the exact partition of the amplitude axis
        cr = critical_amplitudes(sq_s, sq_r, thr_r, U, L)
        cr = cr[np.abs(cr) <= 512.0]                      # keep a declared, finite span
        edges = np.concatenate(([-512.0], cr, [512.0]))
        edges = np.unique(np.round(edges, 10))
        for i in range(len(edges) - 1):
            lo, hi = float(edges[i]), float(edges[i + 1])
            if hi - lo < 1e-9:
                continue
            a = 0.5 * (lo + hi)
            bits = bits_at(sq_s, sq_r, thr_r, U, L, frames, a)
            r = readout(frames, bits, T)
            ivals.append(dict(shape=sh, duration_frames=Lp, direction=dn,
                              in_subspace_energy_fraction=frac, L_over_W=Lp / W,
                              a_lo=lo, a_hi=hi, a_mid=a, width=hi - lo,
                              rel_width=(hi - lo) / max(abs(a), 1e-9), **r))

    I = pd.DataFrame(ivals)
    D = pd.DataFrame(ident)
    D['struct_rel_err'] = (D.struct_sq_closed_form - D.struct_sq_measured).abs() / \
                          D.struct_sq_measured.abs().clip(lower=1e-30)
    D['recon_rel_err'] = (D.recon_sq_closed_form - D.recon_sq_measured).abs() / \
                         D.recon_sq_measured.abs().clip(lower=1e-30)
    print('=== Q4-A: the closed forms against the shipped implementation ===')
    print(f'{len(D)} (shape, duration, direction, amplitude, frame) checks')
    print(f'  structural    max relative error {D.struct_rel_err.max():.3e}')
    print(f'  reconstruction max relative error {D.recon_rel_err.max():.3e}\n')

    fired = I[I.recon_fired & I.struct_fired & I.cofire_runs.gt(0)]
    print('=== Q4-B: which co-firing run durations are constructible at all ===')
    print(f'{len(I)} amplitude intervals over {len(plan)} (shape, duration, direction) cells; '
          f'{len(fired)} have a co-firing run')
    h = (fired.groupby('cofire_frames')
         .agg(intervals=('width', 'size'), total_width=('width', 'sum'),
              max_width=('width', 'max'), median_width=('width', 'median'),
              cells=('shape', 'nunique')).reset_index())
    print(h.to_string(index=False))
    short = fired[fired.cofire_frames.between(1, 5)]
    print(f'\nSHORT co-firing runs (1-5 frames): {len(short)} intervals, '
          f'{short.cofire_frames.nunique()} distinct durations '
          f'{sorted(short.cofire_frames.unique()) if len(short) else []}')
    if len(short):
        print(short.groupby(['direction', 'cofire_frames'])
              .agg(intervals=('width', 'size'), total_width=('width', 'sum'),
                   max_width=('width', 'max'),
                   median_rel_width=('rel_width', 'median')).to_string())

    # --- Q4-A step 3: numerical verification at representative points
    ver = []
    pick = pd.concat([short, fired.sample(min(VERIFY_OTHER, len(fired)), random_state=7)]) \
        if len(short) else fired.sample(min(VERIFY_OTHER, len(fired)), random_state=7)
    for _, row in pick.drop_duplicates(['shape', 'duration_frames', 'direction', 'a_mid']).iterrows():
        sh, Lp, dn, a = row['shape'], int(row['duration_frames']), row['direction'], float(row['a_mid'])
        u, _ = dirs[dn]
        T = T_ON + Lp - 1
        frames = [t for t in range(T_ON - 2 * W, T + 5 * W + 1) if W <= t < n]
        Y = X + a * deform(sh, Lp, 1.0, u, n)
        rr = {t: rec.score(Y, t) / thr_r for t in frames}
        ss = {t: stc.score(Y, t) / thr_s for t in frames}
        sz = {t: (stc._step_distance(Y, t) - m) / sd for t in frames}
        meas = [(rr[t] >= 1.0, ss[t] >= 1.0) for t in frames]
        H = deform(sh, Lp, 1.0, u, n)
        pred = bits_at(struct_quadratic(X, H, frames), recon_quadratic(rec, X, H, frames),
                       thr_r, U, L, frames, a)
        mr = readout(frames, meas, T, sz)
        ver.append(dict(shape=sh, duration_frames=Lp, direction=dn, amplitude=a,
                        bits_identical=bool(pred == meas),
                        n_frames=len(frames),
                        n_bit_mismatches=sum(1 for p, q in zip(pred, meas) if p != q),
                        predicted_cofire_frames=int(row.cofire_frames),
                        measured_cofire_frames=mr['cofire_frames'],
                        measured_cofire_all=mr['cofire_all_durations'],
                        measured_delta_t=mr['delta_t_rec_frames'], measured_order=mr['order'],
                        measured_recon_fire_frames=mr['recon_fire_frames'],
                        measured_struct_fire_frames=mr['struct_fire_frames'],
                        measured_recon_refires=mr['recon_refires'],
                        measured_struct_refires=mr['struct_refires'],
                        measured_state_path=mr['state_path'], measured_is_cycle=mr['is_cycle'],
                        struct_tail_frames=mr['struct_tail_frames'],
                        struct_tail_signed_z_mean=mr['struct_tail_signed_z_mean'],
                        struct_tail_below_mean_fraction=mr['struct_tail_below_mean_fraction']))
    V = pd.DataFrame(ver)
    print(f'\n=== Q4-A step 3: {len(V)} representative points verified numerically ===')
    print(f'  bit sequence identical to the closed-form prediction: '
          f'{int(V.bits_identical.sum())}/{len(V)}; total bit mismatches '
          f'{int(V.n_bit_mismatches.sum())}')
    print(f'  predicted == measured co-firing duration: '
          f'{int((V.predicted_cofire_frames == V.measured_cofire_frames).sum())}/{len(V)}')
    if len(V):
        sg = V[V.struct_tail_frames > 0]
        if len(sg):
            print(f'  structural tails: {len(sg)} points, below-mean fraction '
                  f'{sg.struct_tail_below_mean_fraction.min():.3f}-'
                  f'{sg.struct_tail_below_mean_fraction.max():.3f}, '
                  f'signed z mean {sg.struct_tail_signed_z_mean.min():+.2f} to '
                  f'{sg.struct_tail_signed_z_mean.max():+.2f}')

    B = pd.DataFrame([dict(scorer='recon', sided='one', threshold=thr_r,
                           cal_mean=None, cal_std=None, upper=thr_r, lower=None,
                           lower_branch_reachable=True),
                      dict(scorer='struct', sided='two', threshold=thr_s,
                           cal_mean=m, cal_std=sd, upper=U, lower=L,
                           lower_branch_reachable=bool(L >= 0))])
    out = {'firing_boundary_identities': D, 'firing_boundary_intervals': I,
           'firing_boundary_duration_census': h, 'firing_boundary_verification': V,
           'firing_boundary_constants': B}
    dp.RES.mkdir(parents=True, exist_ok=True)
    print()
    for k, v in out.items():
        v.to_csv(dp.RES / f'{k}.csv', index=False)
        print(f'{k + ".csv":42s} {len(v):7d} rows')


if __name__ == '__main__':
    main()
