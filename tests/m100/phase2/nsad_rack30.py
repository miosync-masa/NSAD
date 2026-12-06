"""M100 Phase 2 (Rack 30) — the frozen six-scorer NSAD on the pre-registered conditions.

Plan: ``doc/explorations/experiment_plan_m100_phase2.md`` §8.

The frozen NSAD is used unchanged (``tests/smd/nsad_wrapper.FROZEN_CONFIG`` via
``tests/smd/phase2a/block_nsad.BlockNSAD``). No scorer is removed, no threshold is optimised, no
production default is touched, and no Rack 0 Phase 1 result is read.

Inference is causal and never crosses a gap or a period boundary: each maximal run of contiguous
scorable frames inside the evaluation period is scored as its own series from a cold start, so no
lookback is taken from another run, from the guard window or from the reference period.

Unlike Phase 1 — where ``--scorers`` was a second full inference pass added after the freeze
(D8) — the per-frame scorer record is written by the **same** pass here, because it was
pre-registered. It is pure post-processing of what ``FrozenNSAD._infer`` already returns
(``per_scorer``, ``regimes``) together with the fitted ``thresholds_per_regime`` and
``combined_tau``; the binary/state/unknown output is unaffected by writing it.

Usage::  PYTHONPATH=. python -m tests.m100.phase2.nsad_rack30 <P2-A|P2-I> [--nodes 601,602]
                                                              [--timing-only] [--no-scorers]
"""

from __future__ import annotations

import json
import resource
import sys
import time

import numpy as np
import pandas as pd

from tests.m100.phase1.nsad_full import scorer_ratios            # identical post-processing
from tests.m100.phase2 import conditions_p2 as C
from tests.m100.phase2 import data_p2 as dp
from tests.smd.phase2a.block_nsad import BlockNSAD

MIN_RUN = 8                      # frames; shorter runs are recorded as unscorable


def eval_runs(d: pd.DataFrame) -> list:
    m = (d.period.values == 'eval') & d.core_ok.values
    return [(a, b) for a, b in dp.runs(m) if b - a >= MIN_RUN]


def fit(cond: str, D: dict, sel: dict, cal, rel, nodes) -> BlockNSAD:
    blocks = C.frames(D, {n: sel[n] for n in nodes}, cond, cal, rel, nodes=nodes)
    m = BlockNSAD()
    return m.fit_blocks(blocks, blocks[-1])


def run(cond: str, nodes=None, timing_only=False, scorers=True) -> pd.DataFrame:
    t0 = time.time()
    D = dp.load_all()
    nodes = list(nodes or dp.NODES)
    res, cal, rel = C.fit_adapters(D)
    sel = C.budget(D, 'all' if cond == 'P2-I' else 'compact')
    rows, frames, sframes = [], [], []
    if cond == 'P2-I':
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
    dp.RES.mkdir(parents=True, exist_ok=True)
    F = pd.concat(frames, ignore_index=True)
    F.to_parquet(dp.CACHE / f'nsad_eval_{cond}.parquet')
    if scorers:
        pd.concat(sframes, ignore_index=True).to_parquet(dp.CACHE / f'nsad_scorers_{cond}.parquet')
    prof = pd.DataFrame(rows)
    prof.to_csv(dp.RES / f'nsad_profile_{cond}.csv', index=False)
    summ = dict(condition=cond, total_seconds=time.time() - t0,
                fit_seconds=float(prof[prof.stage == 'fit'].seconds.sum()),
                inference_seconds=float(prof[prof.stage == 'inference'].seconds.sum()),
                frames_scored=int(len(F)), nodes=len(nodes), scorer_record=bool(scorers),
                peak_rss_mb=float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                K=sorted(set(int(k) for k in prof.K.dropna())))
    (dp.RES / f'nsad_summary_{cond}.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)
    return prof


def main():
    cond = sys.argv[1]
    nodes = None
    for i, a in enumerate(sys.argv):
        if a == '--nodes':
            nodes = [int(x) for x in sys.argv[i + 1].split(',')]
    run(cond, nodes, '--timing-only' in sys.argv, '--no-scorers' not in sys.argv)


if __name__ == '__main__':
    main()
