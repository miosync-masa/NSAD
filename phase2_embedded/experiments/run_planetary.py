"""Ferrara 三段遊星歯車での検証 — 実際の破断データ。

これまでの検証（NIST）は人工注入だった。ここでは第3段サンギアが 1006 時間で
実際に破断するまでの全過程を使う。指令チャネルは無いので乖離は作れないが、
タグによるレジーム条件付けは正解ラベル付きで採点できる。

語彙は NSAD の vibration アダプタ（d=20、事前登録で検証済み）をそのまま使う。
タグは OP コード（速度×トルク。指令なので劣化に汚染されない）。

    python experiments/run_planetary.py --data-dir ~/work/data/ferrara_planetary
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from phase2.adapters import ferrara_planetary as fp
from phase2.baseline import fit_baseline
from phase2.detect import apply_persistence

CAL_END = 150       # 1〜150 時間で正常値を作る（健全コミッショニング）
VAL_END = 300       # 151〜300 時間で閾値を較正し偽陽性を測る
K_PERSIST = 3
FP_TARGET = 0.05
EOL = 1006


def _vibration_features():
    """NSAD の検証済み語彙を借りる。"""
    try:
        from lambda3_detector.adapters.vibration import vibration_features
        return vibration_features
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "NSAD の lambda3_detector が import できません。\n"
            "リポジトリのルートを PYTHONPATH に加えるか、\n"
            "NSAD/ 内でこのスクリプトを実行してください。") from e


_VF = None


def extract(path: Path) -> dict | None:
    global _VF
    if _VF is None:
        _VF = _vibration_features()
    try:
        c = fp.load_hour(path, seconds=60.0)
    except Exception:
        return None
    f = np.asarray(_VF(c.signal, c.fs), dtype=np.float64).ravel()
    rec = {f"v{i:02d}": float(v) for i, v in enumerate(f)}
    rec["hour"] = c.hour
    rec["op"] = c.op
    y = c.signal
    rec["kurtosis"] = float(((y - y.mean()) ** 4).mean() / (y.var() ** 2 + 1e-30))
    return rec


def detect(cal: pd.DataFrame, val: pd.DataFrame, ev: pd.DataFrame,
           feats: list[str], use_tag: bool) -> tuple[int | None, float, float]:
    """タグ有無を切り替えて初回警告時刻を返す。"""
    keys_cal = [f"OP{o}" for o in cal.op] if use_tag else ["ALL"] * len(cal)
    base = fit_baseline(cal[feats].to_numpy(float), keys_cal)

    def score(df: pd.DataFrame) -> np.ndarray:
        keys = [f"OP{o}" for o in df.op] if use_tag else ["ALL"] * len(df)
        out = []
        for x, k in zip(df[feats].to_numpy(float), keys):
            d = base.deviation(k, x)
            out.append(np.nan if d is None else float(np.max(d)))
        return np.array(out)

    zv, ze = score(val), score(ev)
    thr = float(np.nanquantile(zv, 1 - FP_TARGET))
    fp_rate = float(apply_persistence(np.nan_to_num(zv) > thr,
                                      np.zeros(len(zv), int), K_PERSIST).mean())
    fired = apply_persistence(np.nan_to_num(ze) > thr,
                              np.zeros(len(ze), int), K_PERSIST)
    hours = ev.hour.to_numpy()
    first = int(hours[fired][0]) if fired.any() else None
    return first, thr, fp_rate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cache", type=Path,
                    default=Path.home() / "work" / "planet_features.csv")
    args = ap.parse_args()

    if args.cache.exists():
        T = pd.read_csv(args.cache)
        print(f"キャッシュを使用: {args.cache}")
    else:
        files = fp.list_hours(args.data_dir)
        if not files:
            raise SystemExit(f".mat が見つかりません: {args.data_dir}")
        print(f"特徴量抽出: {len(files)} ファイル")
        with ProcessPoolExecutor(max_workers=6) as ex:
            rows = [r for r in ex.map(extract, files, chunksize=4) if r]
        T = pd.DataFrame(rows).sort_values("hour").reset_index(drop=True)
        T.to_csv(args.cache, index=False)

    vc = [c for c in T.columns if c.startswith("v")]
    print(f"{len(T)} 時間 / 語彙 {len(vc)} 次元\n")

    # ---- OP タグによる分散削減（健全区間のみ）----
    hz = T[T.hour <= VAL_END]
    X = hz[vc].to_numpy(float)
    total = X.var(axis=0, ddof=1)
    ss, dof = np.zeros(X.shape[1]), 0
    for op in sorted(hz.op.unique()):
        m = (hz.op == op).to_numpy()
        if m.sum() < 3:
            continue
        ss += (m.sum() - 1) * X[m].var(axis=0, ddof=1)
        dof += m.sum() - 1
    within = ss / max(dof, 1)
    print("=== OP タグによる正常値の絞り込み（健全 1〜300h）===")
    print(f"  タグ無し sd    {np.sqrt(total.mean()):.4f}")
    print(f"  OP 条件付き sd {np.sqrt(within.mean()):.4f}")
    print(f"  分散削減率     {1 - np.sqrt(within.mean())/np.sqrt(total.mean()):.3f}")

    # ---- 早期警告 ----
    cal = T[T.hour <= CAL_END]
    val = T[(T.hour > CAL_END) & (T.hour <= VAL_END)]
    ev = T[T.hour > VAL_END]

    print(f"\n=== 初回警告（偽陽性目標 {FP_TARGET:.0%}, {K_PERSIST} 連続）===")
    print(f"{'方式':<22}{'閾値':>8}{'偽陽性':>8}{'初回警告':>10}"
          f"{'寿命比':>9}{'残り':>8}")
    print("-" * 66)
    for label, feats, tag in (("尖度のみ", ["kurtosis"], False),
                              ("尖度 + OPタグ", ["kurtosis"], True),
                              ("振動語彙", vc, False),
                              ("振動語彙 + OPタグ", vc, True)):
        h, thr, fpr = detect(cal, val, ev, feats, tag)
        if h is None:
            print(f"{label:<22}{thr:>8.2f}{fpr:>8.3f}{'—':>10}")
        else:
            print(f"{label:<22}{thr:>8.2f}{fpr:>8.3f}{h:>10}"
                  f"{h/EOL:>9.1%}{EOL-h:>8}")

    print("\n  残り = 初回警告から実際の破断までの時間")


if __name__ == "__main__":
    main()
