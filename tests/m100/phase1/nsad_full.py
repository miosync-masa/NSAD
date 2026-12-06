"""M100 Phase 1 — §13 full NSAD validation on the fixed M1 conditions.

The frozen six-scorer NSAD is used unchanged (`tests/smd/nsad_wrapper.FROZEN_CONFIG`, the
mathematically equivalent chunked kernel, block-aware calibration from
`tests/smd/phase2a/block_nsad.BlockNSAD`). No scorer is removed, no threshold is optimised.

Inference is causal and never crosses a gap or a period boundary: each maximal run of contiguous
scorable frames inside the evaluation period is scored as its own series from a cold start, so no
lookback is taken from another run, from the guard window or from the reference period.

With `--scorers` the run additionally records, per frame, each scorer's raw value, its
ratio to that regime's own threshold, and which scorer carried the combined score. This is pure
post-processing of what `FrozenNSAD._infer` already returns (`per_scorer`, `regimes`) together with
the fitted `thresholds_per_regime` and `combined_tau`; no scorer, threshold or arithmetic of the
frozen core is touched, and the binary/state/unknown output is bit-identical to a run without the
flag. It is written to a separate file so that no first-pass output is overwritten.

Usage::  python -m tests.m100.phase1.nsad_full <condition> [--nodes 2,3] [--timing-only] [--scorers]
"""

from __future__ import annotations

import json
import resource
import sys
import time

import numpy as np
import pandas as pd

from tests.m100.phase1 import conditions as C
from tests.m100.phase1 import data_p1 as dp
from tests.smd.phase2a.block_nsad import BlockNSAD

MIN_RUN = 8                      # frames; shorter runs are recorded as unscorable


def eval_runs(d: pd.DataFrame) -> list:
    m = (d.period.values == 'eval') & d.core_ok.values
    return [(a, b) for a, b in dp.runs(m) if b - a >= MIN_RUN]


def fit(cond: str, D: dict, sel: dict, cal, rel, nodes) -> BlockNSAD:
    blocks = C.frames(D, {n: sel[n] for n in nodes}, cond, cal, rel, nodes=nodes)
    m = BlockNSAD()
    return m.fit_blocks(blocks, blocks[-1])


def scorer_ratios(M, o: dict) -> pd.DataFrame:
    """Per-frame ratio of each scorer to its own regime threshold, and the argmax scorer.

    `combined[i] = max_s (raw_s / thr_s[k]) / tau[k]`, so a scorer reaching ratio_norm >= 1 is
    exactly a scorer that could have raised the binary alarm on its own.
    """
    det = M.det
    reg = np.asarray(o['regimes'], dtype=int)
    tau = np.array([det.combined_tau[int(k)] for k in reg], dtype=float)
    names = sorted(o['per_scorer'])
    raw = np.column_stack([np.asarray(o['per_scorer'][s], dtype=float) for s in names])
    thr = np.column_stack([
        np.array([det.thresholds_per_regime[int(k)].get(s, np.inf) for k in reg], dtype=float)
        for s in names])
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = raw / (thr + 1e-12)
    ratio[~np.isfinite(ratio)] = 0.0
    ratio_norm = ratio / tau[:, None]
    top = np.argmax(ratio_norm, axis=1)
    out = {f'raw_{s}': raw[:, i] for i, s in enumerate(names)}
    out.update({f'ratio_{s}': ratio_norm[:, i] for i, s in enumerate(names)})
    out['top_scorer'] = [names[i] for i in top]
    out['top_ratio'] = ratio_norm[np.arange(len(top)), top]
    out['n_scorers_over_1'] = (ratio_norm >= 1.0).sum(axis=1)
    return pd.DataFrame(out)


def run(cond: str, nodes=None, timing_only=False, scorers=False) -> pd.DataFrame:
    t0 = time.time()
    D = dp.load_all()
    nodes = list(nodes or dp.NODES)
    res, cal, rel = C.fit_adapters(D)
    sel = C.budget(D, 'all' if cond == 'M1-I' else 'compact')
    rows, frames, sframes = [], [], []
    if cond == 'M1-I':
        models = {}
        for n in nodes:
            t = time.time()
            models[n] = fit(cond, D, sel, cal, rel, [n])
            rows.append(dict(condition=cond, node=n, stage='fit', seconds=time.time() - t,
                             ref_frames=sum(b - a for a, b in sel[n]),
                             K=int(models[n].det.K_eff)))
            print(f'{cond} node {n} fit {time.time()-t:.0f}s K={models[n].det.K_eff}', flush=True)
            if timing_only:
                break
    else:
        t = time.time()
        M = fit(cond, D, sel, cal, rel, nodes)
        models = {n: M for n in nodes}
        rows.append(dict(condition=cond, node=-1, stage='fit', seconds=time.time() - t,
                         ref_frames=sum(sum(b - a for a, b in sel[n]) for n in nodes),
                         K=int(M.det.K_eff)))
        print(f'{cond} shared fit {time.time()-t:.0f}s K={M.det.K_eff}', flush=True)
    if timing_only:
        return pd.DataFrame(rows)

    for n in nodes:
        M = models[n]
        d = D[n]
        t = time.time()
        got = 0
        for a, b in eval_runs(d):
            X = C.matrix(cond, d.iloc[a:b][dp.FEATS], n, cal, rel)
            buf = (X - M.det.clean_mu) / M.det.clean_sd
            o = M._infer(buf, 0)
            frames.append(pd.DataFrame(dict(
                node=n, timestamp=d.index[a:b], state=o['state'], binary=o['binary'],
                unknown=o['unknown_mask'].astype(int), score=o['score'],
                log_likelihood=o['log_likelihood'], severity_margin=o['severity_margin'],
                regime=o['regimes'], label=d.label.values[a:b],
                power_off_like=d.power_off_like.values[a:b], nc=d.nc.values[a:b])))
            if scorers:
                s = scorer_ratios(M, o)
                s.insert(0, 'timestamp', d.index[a:b])
                s.insert(0, 'node', n)
                s['binary'] = o['binary']
                s['unknown'] = o['unknown_mask'].astype(int)
                s['regime'] = o['regimes']
                sframes.append(s)
            got += b - a
        rows.append(dict(condition=cond, node=n, stage='inference', seconds=time.time() - t,
                         eval_frames_scored=got,
                         eval_frames_total=int((d.period.values == 'eval').sum()),
                         peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
        print(f'{cond} node {n} inference {time.time()-t:.0f}s frames={got}', flush=True)
    F = pd.concat(frames, ignore_index=True)
    if scorers:
        pd.concat(sframes, ignore_index=True).to_parquet(dp.CACHE / f'nsad_scorers_{cond}.parquet')
        F.to_parquet(dp.CACHE / f'nsad_eval_{cond}_pass2.parquet')   # never overwrite pass 1
    else:
        F.to_parquet(dp.CACHE / f'nsad_eval_{cond}.parquet')
    prof = pd.DataFrame(rows)
    prof.to_csv(dp.RES / f'nsad_profile_{cond}{"_pass2_scorers" if scorers else ""}.csv',
                index=False)
    summ = dict(condition=cond, total_seconds=time.time() - t0,
                fit_seconds=float(prof[prof.stage == 'fit'].seconds.sum()),
                inference_seconds=float(prof[prof.stage == 'inference'].seconds.sum()),
                frames_scored=int(len(F)),
                peak_rss_mb=float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                K=sorted(set(int(k) for k in prof.K.dropna())))
    tag = '_pass2_scorers' if scorers else ''
    (dp.RES / f'nsad_summary_{cond}{tag}.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)
    return prof


def main():
    cond = sys.argv[1]
    nodes = None
    timing = '--timing-only' in sys.argv
    scorers = '--scorers' in sys.argv
    for i, a in enumerate(sys.argv):
        if a == '--nodes':
            nodes = [int(x) for x in sys.argv[i + 1].split(',')]
    run(cond, nodes, timing, scorers)


if __name__ == '__main__':
    main()
