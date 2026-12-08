"""Section 2 of the V5.2.1 pre-registration: F10, chunk independence of the
retrospective re-analysis channel.

Four things are measured, and they are not the same thing:

  A. every PR #33 counter-example re-run against the V5.1 batch oracle (2.1);
  B. chunk lengths either side of RETRO_MATURATION_LAG = 56 and
     RETRO_CAP = 128, and far beyond both (2.2);
  C. the maturation clock measured DIRECTLY (2.3), because equivalence alone
     would also hold for a wrong-but-consistent lag. Two criteria:
       * NOT EARLY: an item covering frames [a, b] is never released by a
         chunk whose last ingested valid frame is below `b + RETRO_MATURATION_LAG`.
       * CHUNK GRANULARITY ONLY: the 1-frame schedule gives each item's exact
         release valid-frame, because its chunk granularity is 1. Under every
         other schedule the item must be released by the FIRST chunk that
         reaches that same frame, and not before. An item the reference run
         itself released at flush() -- its maturation frame lies beyond the end
         of the stream -- must be released at flush() under every schedule, and
         conversely: for those items the comparison is on the release CHANNEL,
         because a flush release has no chunk whose granularity to compare.
     The second criterion replaces a first draft of this harness which required
     release in the first chunk reaching `b + lag`. That was wrong: the episode
     lifecycle legitimately needs frames beyond maturation to close an episode
     and form its decision, and the 1-frame schedule -- which PR #33 measured as
     always equivalent to the batch oracle, so it is the reference for correct
     behaviour -- shows the same few-frame offset. The maturation lag bounds how
     far back evidence is committed; it does not claim when an episode is
     announced. Flagging that offset as lateness would have reported the
     reference implementation as defective.
  D. that the raise which replaced V5.2's silent `0.0` ring fallback never
     fires in legitimate operation (2.4) -- a crash instead of a wrong answer
     is still a release blocker.

It also keeps the three comparisons of 2.6 distinct: fixed-vs-oracle,
random-vs-oracle, and fixed-vs-random, which is chunk invariance proper and
does not involve the oracle at all.

Writes v521_f10_audit.json beside this file. Overwrites nothing from PR #33.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402

from tests.gate2.experiments._v521_fixture import (  # noqa: E402
    ALL_RANDOM, LARGE_SCHEDULES, PR33_PREVIOUSLY_DIVERGENT, PR33_SCHEDULES,
    RETRO_CAP, RETRO_LAG, THRESHOLD_SCHEDULES, V521_COMMIT, V521_TAG,
    assert_v521_pinned, cat, compare_arrays, fit_models, make_world,
    run_tracked, v51_oracle, wide_schedule,
)

OUT = pathlib.Path(__file__).resolve().parent / 'v521_f10_audit.json'
SEED = 20261207
N_TEST = 900


def _oracle_sets(ora) -> tuple:
    eps = sorted(f'{int(r.start_frame)}|{int(r.end_frame)}|{r.primary_mechanism}'
                 for r in ora['records'])
    decs = sorted(f'{int(d.start_frame)}|{int(d.end_frame)}|{d.action}|'
                  f'{int(bool(d.emits_notification))}|{d.notification_frame}'
                  for d in ora['life']['decisions'])
    return eps, decs


def _cum_valid(tracked) -> list:
    """Cumulative valid-frame count after each chunk, from the engine's own
    counter as recorded per release; recomputed here from the outputs."""
    run = []
    tot = 0
    for o in tracked['outs']:
        tot += int(np.asarray(o.observable_mask).sum())
        run.append(tot)
    return run


def one_schedule(M, te, truth, name: str, ora, oracle_eps, oracle_decs,
                 ref_clock=None, ref_released_by=None) -> dict:
    lengths = wide_schedule(name, len(te), truth)
    t0 = time.perf_counter()
    try:
        tr = run_tracked(M, te, lengths)
    except Exception as exc:                       # 2.4 condition 2
        return {'schedule': name, 'n_chunks': len(lengths),
                'max_chunk': int(max(lengths)),
                'RAISED': f'{type(exc).__name__}: {exc}',
                'traceback': traceback.format_exc()[-1200:],
                'equivalent_to_oracle': False}
    wall = time.perf_counter() - t0
    st_eps = sorted(tr['episodes'].keys())
    st_decs = sorted(tr['decisions'].keys())

    # 2.3: not early -- an item covering [a,b] cannot be decided before b+lag
    early = []
    for kind in ('episodes', 'decisions'):
        for key, info in tr[kind].items():
            need = int(info['end_frame']) + RETRO_LAG
            last_idx = int(info['valid_at_release']) - 1
            if info['released_by'] != 'flush' and last_idx < need:
                early.append({'kind': kind, 'key': key,
                              'last_valid_index_at_release': last_idx,
                              'earliest_legitimate': need})
    # 2.3: chunk granularity only -- measured against the 1-frame reference clock
    cum = _cum_valid(tr)
    late = []
    ref_released_by = ref_released_by or {}
    if ref_clock is not None:
        for kind in ('episodes', 'decisions'):
            for key, info in tr[kind].items():
                exact = ref_clock.get(kind, {}).get(key)
                if exact is None:
                    late.append({'kind': kind, 'key': key,
                                 'reason': 'item has no counterpart in the '
                                           '1-frame reference run'})
                    continue
                ref_by = ref_released_by.get(kind, {}).get(key)
                if ref_by == 'flush' or info['released_by'] == 'flush':
                    # maturation frame beyond the end of the stream: compare the
                    # release channel, not a chunk index
                    if info['released_by'] != ref_by:
                        late.append({'kind': kind, 'key': key,
                                     'reason': 'release channel differs from the '
                                               '1-frame reference run',
                                     'reference_released_by': ref_by,
                                     'released_by': info['released_by']})
                    continue
                first_ci = next((ci for ci, c in enumerate(cum) if c >= exact), None)
                if first_ci is None:
                    late.append({'kind': kind, 'key': key,
                                 'reason': 'released before any chunk reached the '
                                           'reference frame',
                                 'reference_valid_frame': exact})
                elif int(info['chunk_index']) != first_ci:
                    late.append({'kind': kind, 'key': key,
                                 'released_in_chunk': int(info['chunk_index']),
                                 'first_chunk_reaching_reference': first_ci,
                                 'reference_valid_frame': exact})
    return {
        'schedule': name, 'n_chunks': len(lengths), 'max_chunk': int(max(lengths)),
        'RAISED': None,
        'n_episodes_streaming': len(st_eps), 'n_episodes_oracle': len(oracle_eps),
        'episodes_only_streaming': sorted(set(st_eps) - set(oracle_eps))[:12],
        'episodes_only_oracle': sorted(set(oracle_eps) - set(st_eps))[:12],
        'n_decisions_streaming': len(st_decs), 'n_decisions_oracle': len(oracle_decs),
        'decisions_only_streaming': sorted(set(st_decs) - set(oracle_decs))[:12],
        'decisions_only_oracle': sorted(set(oracle_decs) - set(st_decs))[:12],
        'equivalent_to_oracle': (st_eps == oracle_eps and st_decs == oracle_decs),
        'released_before_maturation': early,
        'release_outside_chunk_granularity': late,
        'lag_exact': not early and not late,
        'released_by_item': {
            'episodes': {k: v['released_by']
                         for k, v in sorted(tr['episodes'].items())},
            'decisions': {k: v['released_by']
                          for k, v in sorted(tr['decisions'].items())}},
        'release_clock': {
            'episodes': {k: int(v['valid_at_release'])
                         for k, v in sorted(tr['episodes'].items())},
            'decisions': {k: int(v['valid_at_release'])
                          for k, v in sorted(tr['decisions'].items())}},
        'n_realtime_notifications': len(tr['realtime_notifications']),
        'n_valid_frames': tr['n_valid_frames'],
        'wall_s': round(wall, 2),
    }


def main() -> dict:
    pinned = assert_v521_pinned()
    tr_, te, truth = make_world(SEED, n_test=N_TEST)
    M = fit_models(tr_)
    ora = v51_oracle(M, te)
    oracle_eps, oracle_decs = _oracle_sets(ora)

    # the 1-frame run first: its chunk granularity is 1, so it gives each
    # item's exact release valid-frame, and it is the reference clock
    ref_row = one_schedule(M, te, truth, 'one', ora, oracle_eps, oracle_decs)
    ref_clock = ref_row['release_clock']
    ref_released_by = ref_row['released_by_item']

    schedules = ([s for s in PR33_SCHEDULES if s != 'one']
                 + [s for s in THRESHOLD_SCHEDULES if s not in PR33_SCHEDULES]
                 + list(LARGE_SCHEDULES) + list(ALL_RANDOM))
    rows = [ref_row] + [one_schedule(M, te, truth, s, ora, oracle_eps, oracle_decs,
                                     ref_clock=ref_clock,
                                     ref_released_by=ref_released_by)
                        for s in schedules]
    by = {r['schedule']: r for r in rows}

    # chunk invariance proper: schedule against schedule, no oracle involved.
    # Compared against the 1-frame run, which is the reference implementation.
    cross = []
    ref_eps = set(ref_row['release_clock']['episodes'])
    ref_decs = set(ref_row['release_clock']['decisions'])
    for r in rows:
        if r['RAISED'] or r['schedule'] == 'one':
            continue
        eps = set(r['release_clock']['episodes'])
        decs = set(r['release_clock']['decisions'])
        cross.append({
            'schedule': r['schedule'],
            'same_episode_set_as_1frame': eps == ref_eps,
            'same_decision_set_as_1frame': decs == ref_decs,
            'episodes_symmetric_difference': sorted(eps ^ ref_eps)[:8],
            'decisions_symmetric_difference': sorted(decs ^ ref_decs)[:8],
            'release_within_chunk_granularity':
                not r['release_outside_chunk_granularity'],
        })

    res = {
        'pinned': pinned,
        'under_test': {'tag': V521_TAG, 'commit': V521_COMMIT},
        'pre_registration': 'doc/explorations/v521_release_qa.md section 2.1-2.4',
        'retro_maturation_lag': RETRO_LAG, 'retro_cap': RETRO_CAP,
        'world': {'seed': SEED, 'n_test': N_TEST,
                  'truth_episodes': [[int(t[0]), int(t[1])] for t in truth]},
        'oracle': {'n_episodes': len(oracle_eps), 'n_decisions': len(oracle_decs)},
        'pr33_previously_divergent': list(PR33_PREVIOUSLY_DIVERGENT),
        'rows': rows,
        'chunk_invariance_vs_fixed64': cross,
    }
    res['summary'] = {
        'n_schedules': len(rows),
        'n_raised': sum(1 for r in rows if r['RAISED']),
        'schedules_that_raised': [r['schedule'] for r in rows if r['RAISED']],
        'n_equivalent_to_oracle': sum(1 for r in rows if r['equivalent_to_oracle']),
        'schedules_not_equivalent': [r['schedule'] for r in rows
                                     if not r['equivalent_to_oracle']],
        'pr33_counterexamples_now_equivalent': all(
            by[s]['equivalent_to_oracle'] for s in PR33_PREVIOUSLY_DIVERGENT),
        'n_with_early_release': sum(1 for r in rows
                                    if r.get('released_before_maturation')),
        'n_with_release_outside_chunk_granularity': sum(
            1 for r in rows if r.get('release_outside_chunk_granularity')),
        'schedules_with_release_outside_chunk_granularity': [
            r['schedule'] for r in rows if r.get('release_outside_chunk_granularity')],
        'lag_exact_all': all(r.get('lag_exact') for r in rows),
        'item_sets_identical_to_1frame_all': all(
            c['same_episode_set_as_1frame'] and c['same_decision_set_as_1frame']
            for c in cross),
        'max_chunk_exercised': max(r['max_chunk'] for r in rows),
    }
    OUT.write_text(json.dumps(res, indent=2, default=str) + '\n')
    return res


if __name__ == '__main__':
    r = main()
    print(json.dumps(r['summary'], indent=2))
