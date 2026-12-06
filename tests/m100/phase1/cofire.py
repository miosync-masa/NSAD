"""M100 Phase 1 — §13.6 co-firing and transition structure of the six scorers.

Exploratory, post-freeze (deviation D10). It reads only the `--scorers` pass 2 caches; the frozen
NSAD core, the fitted models and every threshold are untouched, and nothing here enters the H1-H6
decisions of §14.

The purpose is specification, not prediction: what the six scorers' threshold crossings overlap in,
what they compose into, and how those compositions move in time.

Bit order is frozen to the canonical `SCORER_NAMES` order, so a state integer means the same thing
in every output file::

    bit 0 jump   bit 1 gradual   bit 2 drift   bit 3 recon   bit 4 kernel   bit 5 struct

and, for the 128-state auxiliary view, bit 6 = unknown.

Three rules are applied throughout.

* **Real time, never row order.** Every node is put back on its own 15-min grid; a frame absent
  from the cache is a hole. A lag-L transition is counted only when both ends are present and
  exactly L grid steps apart, so no transition is ever manufactured across a gap, across a period
  boundary or across a node boundary.
* **Denominators travel with every number.** Each row of every matrix carries the counts it was
  computed from. A conditional probability out of a state never observed is written as NaN and is
  not imputed.
* **Q01 and Q11 are selected populations.** They are selected *on firing*, so a lift computed
  inside them is not a statement about independence over all frames. The population is a column in
  every table and the three are never pooled.

Usage::  python -m tests.m100.phase1.cofire [--conditions M1-B,M1-C1]
"""

from __future__ import annotations

import itertools
import sys
from collections import Counter

import numpy as np
import pandas as pd

from tests.m100.phase1 import data_p1 as dp
from tests.m100.phase1.nsad_report import CONDS

# canonical bit order; the cache column is ratio_<class name>
BITS = [('jump', 'StreamingJumpScorer'),
        ('gradual', 'StreamingGradualScorer'),
        ('drift', 'StreamingStructuralDriftScorer'),
        ('recon', 'StreamingReconstructionScorer'),
        ('kernel', 'StreamingKernelScorer'),
        ('struct', 'StreamingStructuralScorer')]
NAMES = [b[0] for b in BITS]
LAGS_H = (0.25, 0.5, 1, 3, 6, 12)
REVISIT_H = 24
MIN_PATH = 20          # a 2- or 3-step path is listed only with at least this many observations


def state_label(s: int, bits: int = 6) -> str:
    if s == 0:
        return 'none'
    return '+'.join(NAMES[i] for i in range(min(bits, 6)) if s >> i & 1) + \
           ('+unknown' if bits > 6 and s >> 6 & 1 else '')


def load(cond: str, channel: str) -> pd.DataFrame | None:
    p = dp.CACHE / f'nsad_scorers_{cond}.parquet'
    if not p.exists():
        return None
    S = pd.read_parquet(p)
    if channel == 'T1':
        bud = 'all' if cond == 'M1-I' else 'compact'
        gp = dp.CACHE / f'gmm_eval_{cond}_{bud}.parquet'
        if not gp.exists():
            return None
        G = pd.read_parquet(gp)[['node', 'timestamp', 'unknown_T1']]
        G['unknown_T1'] = pd.to_numeric(G.unknown_T1, errors='coerce')
        S = S.merge(G, on=['node', 'timestamp'], how='inner')
        S = S[np.isfinite(S.unknown_T1.values.astype(float))].copy()
        S['u'] = S.unknown_T1.values.astype(bool)
    else:
        S['u'] = S.unknown.values.astype(bool)
    F = np.column_stack([S[f'ratio_{c}'].to_numpy(float) >= 1.0 for _, c in BITS])
    S['state'] = (F * (1 << np.arange(6))).sum(axis=1).astype(int)
    S['state7'] = S.state.values + 64 * S.u.values.astype(int)
    S['nfire'] = F.sum(axis=1).astype(int)
    for i, n in enumerate(NAMES):
        S[f'f_{n}'] = F[:, i]
    S['population'] = np.where(S.u.values & S.binary.values.astype(bool), 'Q11',
                       np.where(~S.u.values & S.binary.values.astype(bool), 'Q01',
                        np.where(S.u.values, 'Q10', 'Q00')))
    return S


# ---------------------------------------------------------------- A. co-firing

def cofire(S: pd.DataFrame, cond: str, channel: str, node=None) -> tuple:
    pop_rows, pair_rows, cnt_rows, pat_rows = [], [], [], []
    groups = {'all_frames': np.ones(len(S), bool),
              'Q01': (S.population == 'Q01').values,
              'Q11': (S.population == 'Q11').values}
    for pop, m in groups.items():
        N = int(m.sum())
        if N == 0:
            continue
        Fm = np.column_stack([S[f'f_{n}'].values[m] for n in NAMES])
        base = Fm.mean(axis=0)
        for i, n in enumerate(NAMES):
            pop_rows.append(dict(condition=cond, channel=channel, node=node, population=pop,
                                 scorer=n, n_frames=N, n_fire=int(Fm[:, i].sum()),
                                 base_rate=float(base[i])))
        for i, j in itertools.product(range(6), repeat=2):
            nij = int((Fm[:, i] & Fm[:, j]).sum())
            ni, nj = int(Fm[:, i].sum()), int(Fm[:, j].sum())
            uni = int((Fm[:, i] | Fm[:, j]).sum())
            pair_rows.append(dict(
                condition=cond, channel=channel, node=node, population=pop,
                scorer_i=NAMES[i], scorer_j=NAMES[j], n_frames=N,
                n_i=ni, n_j=nj, n_both=nij, n_union=uni,
                p_i=ni / N, p_j=nj / N, p_both=nij / N,
                # conditional co-firing C_ij = P(j | i); undefined when i never fires
                cond_j_given_i=(nij / ni) if ni else np.nan,
                lift=(nij / N) / ((ni / N) * (nj / N)) if ni and nj else np.nan,
                jaccard=(nij / uni) if uni else np.nan))
        k = Fm.sum(axis=1)
        for v in range(7):
            cnt_rows.append(dict(condition=cond, channel=channel, node=node, population=pop,
                                 n_simultaneous=v, n_frames=N, count=int((k == v).sum()),
                                 share=float((k == v).mean())))
        st = S.state.values[m]
        vc = pd.Series(st).value_counts()
        for s in range(64):
            c = int(vc.get(s, 0))
            pat_rows.append(dict(condition=cond, channel=channel, node=node, population=pop,
                                 state=s, label=state_label(s), n_bits=bin(s).count('1'),
                                 n_frames=N, count=c, share=c / N))
    return (pd.DataFrame(pop_rows), pd.DataFrame(pair_rows),
            pd.DataFrame(cnt_rows), pd.DataFrame(pat_rows))


# ---------------------------------------------------------------- grids

def grids(S: pd.DataFrame, col: str = 'state') -> dict:
    """One integer array per node on its own 15-min grid; -1 marks an absent frame."""
    out = {}
    for n, g in S.groupby('node'):
        g = g.sort_values('timestamp')
        t = pd.DatetimeIndex(g.timestamp)
        idx = pd.date_range(t.min(), t.max(), freq=dp.STEP)
        a = np.full(len(idx), -1, dtype=int)
        a[idx.get_indexer(t)] = g[col].values
        out[n] = (idx, a)
    return out


# ---------------------------------------------------------------- B. transitions

def transitions(G: dict, cond: str, channel: str, n_states: int, tag: str) -> pd.DataFrame:
    rows = []
    for h in LAGS_H:
        L = int(round(h * 4))
        C = np.zeros((n_states, n_states), dtype=np.int64)
        for n, (idx, a) in G.items():
            if len(a) <= L:
                continue
            x, y = a[:-L], a[L:]
            ok = (x >= 0) & (y >= 0)
            np.add.at(C, (x[ok], y[ok]), 1)
        tot = C.sum(axis=1)
        src, dst = np.nonzero(C)
        for s, d in zip(src, dst):
            rows.append(dict(condition=cond, channel=channel, view=tag, lag_h=h,
                             from_state=int(s), to_state=int(d),
                             from_label=state_label(int(s), 7 if n_states > 64 else 6),
                             to_label=state_label(int(d), 7 if n_states > 64 else 6),
                             count=int(C[s, d]), n_from=int(tot[s]),
                             p_to_given_from=float(C[s, d] / tot[s]) if tot[s] else np.nan,
                             self_transition=bool(s == d)))
    return pd.DataFrame(rows)


def runs_of(idx, a):
    """(state, start_pos, end_pos) runs of equal state, never spanning an absent frame."""
    out, i, n = [], 0, len(a)
    while i < n:
        if a[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and a[j + 1] == a[i]:
            j += 1
        out.append((int(a[i]), i, j + 1))
        i = j + 1
    return out


def dwell_and_paths(G: dict, cond: str, channel: str) -> tuple:
    dwell, ev, paths2, paths3, excur = [], [], Counter(), Counter(), []
    rev = int(REVISIT_H * 4)
    for n, (idx, a) in G.items():
        rr = runs_of(idx, a)
        for s, i, j in rr:
            dwell.append(dict(condition=cond, channel=channel, node=int(n), state=s,
                              label=state_label(s), frames=j - i, hours=(j - i) * .25))
        # event transitions: consecutive runs that are adjacent in time (no hole between)
        for k in range(len(rr) - 1):
            s, i, j = rr[k]
            s2, i2, j2 = rr[k + 1]
            if i2 == j:                       # adjacent on the grid
                ev.append(dict(condition=cond, channel=channel, node=int(n),
                               from_state=s, to_state=s2, dwell_frames=j - i))
        # 2- and 3-step paths along uninterrupted event chains
        chain, last_end = [], None
        for s, i, j in rr:
            if last_end is not None and i != last_end:
                chain = []
            chain.append(s)
            last_end = j
            if len(chain) >= 3:
                paths2[tuple(chain[-3:-1])] += 1
                paths3[tuple(chain[-3:])] += 1
            elif len(chain) == 2:
                paths2[tuple(chain[-2:])] += 1
        # Excursions away from the no-firing state. An excursion that a gap or the end of the
        # node's record cut short is CENSORED, not a return: counting only the ones that reached
        # state 0 would make the return rate 1.0 by construction.
        def _emit(chain, returned):
            if chain:
                excur.append(dict(condition=cond, channel=channel, node=int(n),
                                  steps=len(chain), frames=sum(c[1] for c in chain),
                                  hours=sum(c[1] for c in chain) * .25,
                                  path='>'.join(state_label(c[0]) for c in chain[:4]),
                                  first_state=chain[0][0], last_state=chain[-1][0],
                                  returned=returned))
        chain, last_end = [], None
        for s, i, j in rr:
            if last_end is not None and i != last_end:
                _emit(chain, False)          # a hole in the grid ended it; outcome unknown
                chain = []
            last_end = j
            if s == 0:
                _emit(chain, True)
                chain = []
            else:
                chain.append((s, j - i))
        _emit(chain, False)                  # still firing at the end of the record
        # revisit: does the state recur within REVISIT_H of leaving it?
        for k, (s, i, j) in enumerate(rr):
            w = a[j:j + rev]
            dwell[-len(rr) + k]['revisited_within_24h'] = bool((w == s).any())
    D = pd.DataFrame(dwell)
    E = pd.DataFrame(ev)
    def pathframe(c, k):
        r = [dict(condition=cond, channel=channel, steps=k, count=v,
                  path='>'.join(state_label(s) for s in p),
                  states='-'.join(str(s) for s in p))
             for p, v in c.items() if v >= MIN_PATH]
        return pd.DataFrame(r).sort_values('count', ascending=False) if r else pd.DataFrame()
    return D, E, pathframe(paths2, 2), pathframe(paths3, 3), pd.DataFrame(excur)


# ---------------------------------------------------------------- C. net flux and controls

def collapse_test(S: pd.DataFrame, cond: str, channel: str, drop: str, keep: str) -> pd.DataFrame:
    """Is a co-firing-redundant scorer also redundant in the description of the sequence?

    Removing `drop` from the alphabet is exactly what a deployment would do on the strength of a
    high Jaccard. The test asks what the state sequence loses: how many distinct states and
    distinct observed transitions survive, and how much of the net flux survives. A pair that is
    redundant per frame can still carry the sequence, because the two bits can clear in a
    different order from the one in which they set.
    """
    rows = []
    d = NAMES.index(drop)
    for tag, col in (('full', 'state'), (f'without_{drop}', 'collapsed')):
        T = S.copy()
        if col == 'collapsed':
            F = np.column_stack([T[f'f_{x}'].values for x in NAMES])
            F[:, d] = False                           # the scorer is simply not there
            T['collapsed'] = (F * (1 << np.arange(6))).sum(axis=1)
        G = grids(T, col)
        f = net_flux(G, cond, channel, 64, 0.25, tag)
        occ = pd.concat([pd.Series(a[a >= 0]) for _, a in G.values()])
        tr = transitions(G, cond, channel, 64, tag)
        tr = tr[(tr.lag_h == 0.25) & (~tr.self_transition)]
        rows.append(dict(condition=cond, channel=channel, alphabet=tag, dropped=drop, kept=keep,
                         distinct_states=int(occ.nunique()),
                         distinct_firing_states=int((occ[occ > 0]).nunique()),
                         distinct_transitions=int(len(tr)),
                         sum_abs_J=float(f.J_ab.abs().sum()),
                         n_pairs=int(len(f))))
    a, b = rows
    for r in rows:
        r['states_retained'] = b['distinct_states'] / a['distinct_states']
        r['transitions_retained'] = b['distinct_transitions'] / a['distinct_transitions']
        r['flux_retained'] = b['sum_abs_J'] / a['sum_abs_J'] if a['sum_abs_J'] else np.nan
    return pd.DataFrame(rows)


def set_clear_order(S: pd.DataFrame, cond: str, channel: str, a_name: str, b_name: str,
                    view: str = 'observed'):
    """In a run where both bits are up, which one sets first and which clears first?

    Entry and exit are read from the time-adjacent run on the grid, so a run bounded by a gap or
    by the record's end contributes nothing: `censored` counts those rather than guessing.
    """
    ia, ib = NAMES.index(a_name), NAMES.index(b_name)
    both = (1 << ia) | (1 << ib)
    rows = []
    for n, (idx, arr) in grids(S, 'state').items():
        rr = runs_of(idx, arr)
        for k, (st, i, j) in enumerate(rr):
            if st & both != both:
                continue
            prev = rr[k - 1] if k > 0 and rr[k - 1][2] == i else None
            nxt = rr[k + 1] if k + 1 < len(rr) and rr[k + 1][1] == j else None
            def who(s, up):
                if s is None:
                    return 'censored'
                v = s[0]
                pa, pb = bool(v >> ia & 1), bool(v >> ib & 1)
                if pa == pb:
                    return 'together' if up else 'together'
                # entering: the bit already up before the run is the one that set first
                # leaving:  the bit still up after the run is the one that cleared last
                return (a_name if pa else b_name)
            rows.append(dict(condition=cond, channel=channel, view=view, node=int(n),
                             state=int(st), hours=(j - i) * .25,
                             set_first=who(prev, True), cleared_last=who(nxt, False)))
    return pd.DataFrame(rows)


def net_flux(G: dict, cond: str, channel: str, n_states: int, lag_h: float, tag: str) -> pd.DataFrame:
    L = int(round(lag_h * 4))
    C = np.zeros((n_states, n_states), dtype=np.int64)
    occ = np.zeros(n_states, dtype=np.int64)
    for n, (idx, a) in G.items():
        v = a[a >= 0]
        np.add.at(occ, v, 1)
        if len(a) <= L:
            continue
        x, y = a[:-L], a[L:]
        ok = (x >= 0) & (y >= 0)
        np.add.at(C, (x[ok], y[ok]), 1)
    tot = C.sum(axis=1)
    pi = occ / max(occ.sum(), 1)
    T = np.divide(C, tot[:, None], out=np.full(C.shape, np.nan), where=tot[:, None] > 0)
    J = pi[:, None] * T - (pi[None, :] * T.T)
    rows = []
    for s, d in zip(*np.nonzero(np.nan_to_num(J))):
        if s >= d:
            continue
        rows.append(dict(condition=cond, channel=channel, view=tag, lag_h=lag_h,
                         state_a=int(s), state_b=int(d),
                         label_a=state_label(int(s), 7 if n_states > 64 else 6),
                         label_b=state_label(int(d), 7 if n_states > 64 else 6),
                         pi_a=float(pi[s]), pi_b=float(pi[d]),
                         n_a=int(occ[s]), n_b=int(occ[d]),
                         n_ab=int(C[s, d]), n_ba=int(C[d, s]),
                         n_from_a=int(tot[s]), n_from_b=int(tot[d]),
                         J_ab=float(J[s, d])))
    return pd.DataFrame(rows)


N_SURR = 20            # surrogate draws per control, so the null has a spread and not one point


def flux_per_node(S: pd.DataFrame, cond: str, channel: str, pairs, lag_h=0.25) -> pd.DataFrame:
    """D: does each pooled net-flux direction hold up node by node?

    A node is counted only where it observed the pair in at least one direction; a node that saw
    neither transition is `undetermined` and is excluded from the agreement denominator rather than
    scored as agreeing.
    """
    rows = []
    per = {}
    for n, g in S.groupby('node'):
        f = net_flux(grids(g, 'state'), cond, channel, 64, lag_h, 'state6')
        per[int(n)] = f.set_index(['state_a', 'state_b'])
    for a, b in pairs:
        agree = dis = und = 0
        for n, f in per.items():
            if (a, b) not in f.index:
                und += 1
                continue
            r = f.loc[(a, b)]
            if r.n_ab == 0 and r.n_ba == 0:
                und += 1
            elif np.sign(r.J_ab) == 0:
                und += 1
            else:
                agree += int(np.sign(r.J_ab) == np.sign(pairs[(a, b)]))
                dis += int(np.sign(r.J_ab) != np.sign(pairs[(a, b)]))
        rows.append(dict(condition=cond, channel=channel, lag_h=lag_h,
                         state_a=a, state_b=b,
                         label_a=state_label(a), label_b=state_label(b),
                         pooled_J=pairs[(a, b)], nodes_total=len(per),
                         nodes_determined=agree + dis, nodes_agree=agree, nodes_disagree=dis,
                         nodes_undetermined=und,
                         agreement=(agree / (agree + dis)) if agree + dis else np.nan))
    return pd.DataFrame(rows)


def controls(S: pd.DataFrame, cond: str, channel: str, rng=None) -> dict:
    """Two surrogates, each breaking one thing and keeping the rest exactly.

    `time_permuted`   : the state sequence of each node is permuted in time. Keeps the state
                        occupancy and every scorer's base rate and co-firing composition exactly;
                        destroys all temporal order, so dwell times, transitions and net flux.
    `scorer_shifted`  : each scorer's own firing series is circularly shifted by its own random
                        offset within the node. Keeps each scorer's base rate and autocorrelation,
                        and so its dwell-time statistics; destroys the alignment between scorers,
                        so co-firing and every composite state.
    """
    rng = rng if rng is not None else np.random.default_rng(dp.SEED_BLOCKS)
    out = {}
    P = S.copy()
    st = []
    for n, g in P.groupby('node'):
        v = g.state.values.copy()
        rng.shuffle(v)
        st.append(pd.Series(v, index=g.index))
    P['state'] = pd.concat(st).reindex(P.index).values
    out['time_permuted'] = P
    Q = S.copy()
    for n, g in Q.groupby('node'):
        F = np.column_stack([g[f'f_{x}'].values for x in NAMES])
        for i in range(6):
            F[:, i] = np.roll(F[:, i], int(rng.integers(1, max(len(g) - 1, 2))))
        Q.loc[g.index, 'state'] = (F * (1 << np.arange(6))).sum(axis=1)
        for i, x in enumerate(NAMES):
            Q.loc[g.index, f'f_{x}'] = F[:, i]
    out['scorer_shifted'] = Q
    return out


# ---------------------------------------------------------------- driver

def figures(conds) -> None:
    """D: the six §13.6 figures. Every panel is annotated with the denominator it came from."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def save(fig, name):
        dp.FIG.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(dp.FIG / name, dpi=120)
        plt.close(fig)
        print(name, flush=True)

    PR = pd.read_csv(dp.RES / 'cofire_pair_matrix.csv')
    OC = pd.read_csv(dp.RES / 'cofire_state_occupancy.csv')
    TR = pd.read_csv(dp.RES / 'state_transition_matrix.csv')
    DW = pd.read_csv(dp.RES / 'state_dwell_times.csv')
    FX = pd.read_csv(dp.RES / 'state_net_flux.csv')
    FN = pd.read_csv(dp.RES / 'state_net_flux_null.csv')
    SC = pd.read_csv(dp.RES / 'cofire_simultaneous_counts.csv')
    pops = ('all_frames', 'Q01', 'Q11')

    # 1. lift, three populations x the conditions
    for ch in ('native_T0', 'T1'):
        cc = [c for c in conds if ((PR.condition == c) & (PR.channel == ch)).any()]
        if not cc:
            continue
        fig, axes = plt.subplots(len(cc), 3, figsize=(13, 3.6 * len(cc)), squeeze=False)
        for r, c in enumerate(cc):
            for k, pop in enumerate(pops):
                ax = axes[r][k]
                q = PR[(PR.condition == c) & (PR.channel == ch) & (PR.node.isna())
                       & (PR.population == pop)]
                if not len(q):
                    ax.axis('off'); continue
                M = q.pivot_table(index='scorer_i', columns='scorer_j', values='lift')
                M = M.reindex(index=NAMES, columns=NAMES)
                V = np.log10(M.values.astype(float))
                im = ax.imshow(V, cmap='RdBu_r', vmin=-1, vmax=1)
                for i in range(6):
                    for j in range(6):
                        v = M.values[i, j]
                        ax.text(j, i, 'n/a' if not np.isfinite(v) else f'{v:.3g}',
                                ha='center', va='center', fontsize=6)
                ax.set_xticks(range(6), NAMES, rotation=90, fontsize=7)
                ax.set_yticks(range(6), NAMES, fontsize=7)
                ax.set_title(f'{c} {ch}\n{pop}  n={int(q.n_frames.iloc[0])}', fontsize=8)
                if k == 2:
                    plt.colorbar(im, ax=ax, label='log10 lift', fraction=.046)
        fig.suptitle('Co-firing lift. Diagonal is 1/P(i) by construction. Q01 and Q11 are '
                     'selected ON firing: a lift inside them is not independence over all frames.',
                     fontsize=9)
        save(fig, f'fig15_cofire_lift_{ch}.png')

    # 2. bit-pattern occupancy
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for k, pop in enumerate(pops):
        ax = axes[k]
        for c in conds:
            q = OC[(OC.condition == c) & (OC.channel == 'native_T0') & (OC.node.isna())
                   & (OC.population == pop) & (OC['count'] > 0)]
            if not len(q):
                continue
            q = q.nlargest(10, 'share').sort_values('share')
            ax.barh(q.label + f' ', q.share, alpha=.6, label=f'{c} (n={int(q.n_frames.iloc[0])})')
        ax.set_xscale('log'); ax.set_title(pop, fontsize=9)
        ax.set_xlabel('share of population'); ax.legend(fontsize=6); ax.tick_params(labelsize=6)
    fig.suptitle('Occupancy of the 64 firing bit patterns, native T0 (top 10 per condition)',
                 fontsize=10)
    save(fig, 'fig16_cofire_state_occupancy.png')

    # 3. simultaneous firing count
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for pop in pops:
        for c in conds:
            q = SC[(SC.condition == c) & (SC.channel == 'native_T0') & (SC.node.isna())
                   & (SC.population == pop)]
            if len(q):
                ax.plot(q.n_simultaneous, q.share.clip(lower=1e-6), marker='o', ms=3,
                        label=f'{c} {pop}', lw=1)
    ax.set_yscale('log'); ax.set_xlabel('scorers over threshold in the same frame')
    ax.set_ylabel('share'); ax.legend(fontsize=6, ncol=3)
    ax.set_title('Distribution of simultaneous firing count, native T0', fontsize=10)
    save(fig, 'fig17_cofire_simultaneous.png')

    # 4. transition probability matrix on the observed states
    for c in conds:
        t = TR[(TR.condition == c) & (TR.channel == 'native_T0') & (TR.view == 'state6')]
        if not len(t):
            continue
        occ = OC[(OC.condition == c) & (OC.channel == 'native_T0') & (OC.node.isna())
                 & (OC.population == 'all_frames') & (OC['count'] > 0)]
        order = list(occ.nlargest(14, 'count').state)
        lags = sorted(t.lag_h.unique())
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        for ax, h in zip(axes.ravel(), lags):
            q = t[t.lag_h == h]
            M = np.full((len(order), len(order)), np.nan)
            for _, r in q.iterrows():
                if r.from_state in order and r.to_state in order:
                    M[order.index(r.from_state), order.index(r.to_state)] = r.p_to_given_from
            im = ax.imshow(np.log10(M), cmap='viridis', vmin=-4, vmax=0)
            ax.set_xticks(range(len(order)), [state_label(s) for s in order],
                          rotation=90, fontsize=6)
            ax.set_yticks(range(len(order)), [state_label(s) for s in order], fontsize=6)
            ax.set_title(f'lag {h} h', fontsize=9)
            plt.colorbar(im, ax=ax, label='log10 P(to|from)', fraction=.046)
        fig.suptitle(f'{c} native T0: conditional transition probability, real-time lags. '
                     'Blank = pair never observed; a row out of a never-occupied state is '
                     'undefined and is not drawn.', fontsize=10)
        save(fig, f'fig18_state_transitions_{c}.png')

    # 5. net flux, observed against the two surrogates
    fig, axes = plt.subplots(1, len(conds), figsize=(5.2 * len(conds), 5), squeeze=False)
    for k, c in enumerate(conds):
        ax = axes[0][k]
        o = FX[(FX.condition == c) & (FX.channel == 'native_T0') & (FX.view == 'state6')
               & (FX.lag_h == 0.25)]
        if not len(o):
            ax.axis('off'); continue
        tot = o.J_ab.abs().sum()
        o = o.assign(a=o.J_ab.abs()).nlargest(12, 'a').sort_values('J_ab')
        lab = [f'{r.label_a} -> {r.label_b}' for _, r in o.iterrows()]
        ax.barh(range(len(o)), o.J_ab, color=np.where(o.J_ab > 0, '#377eb8', '#e41a1c'))
        ax.set_yticks(range(len(o)), lab, fontsize=6)
        ax.axvline(0, color='k', lw=.6)
        sub = [f'observed sum|J| over all pairs {tot:.2e}']
        for _, r in FN[(FN.condition == c) & (FN.channel == 'native_T0')].iterrows():
            sub.append(f'{r.control}: null mean {r.null_mean:.2e} +- {r.null_sd:.1e}, '
                       f'max of {int(r.n_draws)} draws {r.null_max:.2e}  '
                       f'({r.ratio_observed_to_null_mean:.1f}x)')
        ax.set_title(f'{c}  (bars: the 12 largest pairs)\n' + '\n'.join(sub), fontsize=6)
        ax.set_xlabel('J_ab = pi_a T_ab - pi_b T_ba   (lag 15 min)')
    fig.suptitle('Net transition flux. An asymmetric observed transition is a property of the '
                 'measurement sequence, not evidence of physical causality or irreversibility.',
                 fontsize=9)
    save(fig, 'fig19_state_net_flux.png')

    # 6. dwell time
    fig, axes = plt.subplots(1, len(conds), figsize=(5.2 * len(conds), 4.6), squeeze=False)
    for k, c in enumerate(conds):
        ax = axes[0][k]
        d = DW[(DW.condition == c) & (DW.channel == 'native_T0') & (DW.state > 0)]
        if not len(d):
            ax.axis('off'); continue
        top = d.label.value_counts().head(8).index[::-1]
        ax.boxplot([d.hours[d.label == s].values for s in top], vert=False, widths=.6,
                   flierprops=dict(ms=1.5))
        ax.set_yticks(range(1, len(top) + 1),
                      [f'{s} (n={int((d.label == s).sum())})' for s in top], fontsize=6)
        ax.set_xscale('log'); ax.set_xlabel('dwell, hours'); ax.set_title(c, fontsize=9)
    fig.suptitle('Dwell time per firing state, native T0. A run never spans a missing frame, '
                 'a period boundary or a node boundary.', fontsize=9)
    save(fig, 'fig20_state_dwell.png')


def main():
    conds = list(CONDS)
    for i, a in enumerate(sys.argv):
        if a == '--conditions':
            conds = sys.argv[i + 1].split(',')
    R = {k: [] for k in ('base', 'pair', 'count', 'pattern', 'trans', 'dwell', 'event',
                         'path2', 'path3', 'excursion', 'flux', 'flux_control',
                         'trans_control', 'pair_control', 'pattern_control', 'flux_null', 'flux_node', 'collapse', 'order')}
    missing = []
    for cond in conds:
        for channel in ('native_T0', 'T1'):
            S = load(cond, channel)
            if S is None:
                missing.append(f'{cond}/{channel}')
                continue
            b, pr, c, pat = cofire(S, cond, channel)
            R['base'].append(b); R['pair'].append(pr)
            R['count'].append(c); R['pattern'].append(pat)
            for n, g in S.groupby('node'):      # per-node reproducibility, summary tables only
                bn, prn, cn, _ = cofire(g, cond, channel, node=int(n))
                R['base'].append(bn); R['pair'].append(prn); R['count'].append(cn)
            G6 = grids(S, 'state')
            G7 = grids(S, 'state7')
            R['trans'].append(transitions(G6, cond, channel, 64, 'state6'))
            R['trans'].append(transitions(G7, cond, channel, 128, 'state7_with_unknown'))
            D, E, p2, p3, ex = dwell_and_paths(G6, cond, channel)
            R['dwell'].append(D); R['event'].append(E)
            R['path2'].append(p2); R['path3'].append(p3); R['excursion'].append(ex)
            obs = net_flux(G6, cond, channel, 64, 0.25, 'state6')
            R['flux'].append(obs)
            for lag in (0.25, 1, 6):
                if lag != 0.25:
                    R['flux'].append(net_flux(G6, cond, channel, 64, lag, 'state6'))
                R['flux'].append(net_flux(G7, cond, channel, 128, lag, 'state7_with_unknown'))
            null = {}
            rng = np.random.default_rng(dp.SEED_BLOCKS)
            for draw in range(N_SURR):
                for name, Sx in controls(S, cond, channel, rng).items():
                    f = net_flux(grids(Sx, 'state'), cond, channel, 64, 0.25, f'control_{name}')
                    f['draw'] = draw
                    R['flux_control'].append(f)
                    null.setdefault(name, []).append(float(f.J_ab.abs().sum()))
                    if draw == 0:          # one representative draw for the matrices
                        R['trans_control'].append(
                            transitions(grids(Sx, 'state'), cond, channel, 64, f'control_{name}'))
                        _, prx, _, patx = cofire(Sx, cond, channel)
                        prx['view'] = patx['view'] = f'control_{name}'
                        R['pair_control'].append(prx)
                        R['pattern_control'].append(patx)
            top = obs.assign(a=obs.J_ab.abs()).nlargest(10, 'a')
            R['flux_node'].append(flux_per_node(
                S, cond, channel,
                {(int(r.state_a), int(r.state_b)): float(r.J_ab) for _, r in top.iterrows()}))
            R['collapse'].append(collapse_test(S, cond, channel, 'recon', 'struct'))
            R['collapse'].append(collapse_test(S, cond, channel, 'struct', 'recon'))
            R['order'].append(set_clear_order(S, cond, channel, 'recon', 'struct'))
            # The clear-order asymmetry has an obvious alternative explanation: struct simply
            # fires more often, so it is likelier to be the one still up. The circular shift
            # preserves each scorer's base rate and its own autocorrelation exactly and destroys
            # only the alignment between them, so it is the control that separates the two.
            rngo = np.random.default_rng(dp.SEED_BLOCKS + 1)
            for draw in range(N_SURR):
                Sx = controls(S, cond, channel, rngo)['scorer_shifted']
                o = set_clear_order(Sx, cond, channel, 'recon', 'struct',
                                    view=f'control_scorer_shifted')
                o['draw'] = draw
                R['order'].append(o)
            obs_sum = float(obs.J_ab.abs().sum())
            for name, v in null.items():
                v = np.array(v)
                R['flux_null'].append(pd.DataFrame([dict(
                    condition=cond, channel=channel, control=name, lag_h=0.25,
                    n_draws=len(v), observed_sum_abs_J=obs_sum,
                    null_mean=float(v.mean()), null_sd=float(v.std(ddof=1)),
                    null_min=float(v.min()), null_max=float(v.max()),
                    null_q95=float(np.quantile(v, .95)),
                    ratio_observed_to_null_mean=obs_sum / v.mean() if v.mean() else np.nan,
                    # one-sided empirical p: draws whose |J| total reaches the observed one
                    p_one_sided=float(((v >= obs_sum).sum() + 1) / (len(v) + 1)))]))
            print(f'{cond}/{channel}: {len(S)} frames, '
                  f'{S.state.nunique()} of 64 states seen, '
                  f'{S.state7.nunique()} of 128 with unknown', flush=True)
    if missing:
        print('NO SCORER CACHE:', ', '.join(missing))
    if not R['base']:
        print('nothing to do')
        return
    files = dict(base='cofire_base_rates.csv', pair='cofire_pair_matrix.csv',
                 count='cofire_simultaneous_counts.csv', pattern='cofire_state_occupancy.csv',
                 trans='state_transition_matrix.csv', dwell='state_dwell_times.csv',
                 event='state_event_transitions.csv', path2='state_paths_2step.csv',
                 path3='state_paths_3step.csv', excursion='state_excursions_from_none.csv',
                 flux='state_net_flux.csv', flux_control='state_net_flux_controls.csv',
                 trans_control='state_transition_matrix_controls.csv',
                 pair_control='cofire_pair_matrix_controls.csv',
                 pattern_control='cofire_state_occupancy_controls.csv',
                 flux_null='state_net_flux_null.csv',
                 flux_node='state_net_flux_per_node.csv',
                 collapse='state_alphabet_collapse.csv',
                 order='state_recon_struct_order.csv')
    for k, fn in files.items():
        parts = [x for x in R[k] if len(x)]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(dp.RES / fn, index=False)
    print('\nwrote', ', '.join(files.values()))
    figures([c for c in conds if (dp.CACHE / f'nsad_scorers_{c}.parquet').exists()])


if __name__ == '__main__':
    main()
