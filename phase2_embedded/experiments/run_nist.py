"""NIST UR5 での再現実験 — パッケージ API のみを使う。

出力される数値は README に記載したものと一致するはず。
すべて人工注入に対する結果であり、実機の故障ではない。

    python experiments/run_nist.py --data-dir ~/work/data/nist_ur5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from phase2.adapters import nist_ur5
from phase2.baseline import fit_baseline
from phase2.detect import apply_persistence, calibrate_threshold, judge_statistical
from phase2.series import STATISTICAL_SERIES
from phase2.tags import Tag, waypoint_key

from . import injections as inj


def collect(files, data_dir, injector=None, alpha=0.0):
    """全ファイルを区間に分解し、系列ごとの特徴量とタグを返す。"""
    feats = {s.name: [] for s in STATISTICAL_SERIES}
    keys, is_cal, group = [], [], []
    for gi, f in enumerate(files):
        run = nist_ur5.load_run(f, data_dir)
        meta = nist_ur5.RunMeta(f.name)
        if injector is not None:
            run = injector(run, alpha)
        for arrive, sl in nist_ur5.segments(run):
            tag = Tag(waypoint_key(arrive), meta.speed, meta.payload)
            for s in STATISTICAL_SERIES:
                feats[s.name].append(s.extract(run, sl))
            keys.append(tag.key())
            is_cal.append(meta.run in (1, 2))    # run 1,2 較正 / run 3 評価
            group.append(gi)
    return ({k: np.array(v) for k, v in feats.items()},
            keys, np.array(is_cal), np.array(group))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--false-alarm-rate", type=float, default=0.05)
    args = ap.parse_args()

    files = sorted(args.data_dir.glob("UR5_*.csv"))
    if not files:
        raise SystemExit(f"CSV が見つからない: {args.data_dir}")

    F0, keys, is_cal, group = collect(files, args.data_dir)
    n_eval = int((~is_cal).sum())
    print(f"{len(files)} ファイル / 移動区間 {len(keys)} "
          f"(較正 {int(is_cal.sum())} / 評価 {n_eval})\n")

    cal_keys = [k for k, c in zip(keys, is_cal) if c]
    ev_idx = np.where(~is_cal)[0]

    models = {}
    for s in STATISTICAL_SERIES:
        X = F0[s.name]
        b = fit_baseline(X[is_cal], cal_keys)
        thr = calibrate_threshold(b, X[is_cal], cal_keys,
                                  args.false_alarm_rate)
        models[s.name] = (b, thr)
        if len(b.degenerate_channels):
            print(f"  ! {s.name}: 定数チャネル {b.degenerate_channels} を検出")

    def fire(name, X):
        b, thr = models[name]
        out = np.zeros(len(ev_idx), bool)
        for j, i in enumerate(ev_idx):
            out[j] = judge_statistical(b, X[i], keys[i], thr, name).fired
        return out

    print("=== 系列ごとの検出率（α=0.4、偽陽性 "
          f"{args.false_alarm_rate:.0%} に較正）===")
    hdr = f"{'系列':<18}{'健全':>9}" + "".join(f"{k:>16}" for k in inj.INJECTIONS)
    print(hdr); print("-" * len(hdr))

    fired_by_inj = {}
    for s in STATISTICAL_SERIES:
        row = f"{fire(s.name, F0[s.name]).mean():>9.3f}"
        for iname, fn in inj.INJECTIONS.items():
            Fa, _, _, _ = collect(files, args.data_dir, fn, 0.4)
            f = fire(s.name, Fa[s.name])
            fired_by_inj.setdefault(iname, {})[s.name] = f.mean()
            row += f"{f.mean():>16.3f}"
        print(f"{s.name:<18}{row}")

    print("\n=== 故障ごとに鳴る系列（検出率 0.5 超）===")
    for iname in inj.INJECTIONS:
        hit = [k for k, v in fired_by_inj[iname].items() if v > 0.5]
        print(f"  {iname:<16} -> {', '.join(hit) if hit else '（鳴らない）'}")

    print("\n=== 持続性の効果（摩擦 +2%、current 系列）===")
    Fa, _, _, _ = collect(files, args.data_dir, inj.friction, 0.02)
    g_ev = group[ev_idx]
    f0, fa = fire("current", F0["current"]), fire("current", Fa["current"])
    print(f"{'k 連続':<8}{'偽陽性':>10}{'検出率':>10}")
    print("-" * 28)
    for k in (1, 2, 3):
        print(f"{k:<8}{apply_persistence(f0, g_ev, k).mean():>10.3f}"
              f"{apply_persistence(fa, g_ev, k).mean():>10.3f}")

    print("\n注意: すべて人工注入に対する数値であり、実機の故障ではない。")


if __name__ == "__main__":
    main()
