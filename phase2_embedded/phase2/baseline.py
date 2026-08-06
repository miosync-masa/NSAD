"""タグ単位の正常値。

較正には健全データのみを使う（異常はレジーム構築に入れない）。

スケール床が load-bearing である理由（実測で2度事故を起こした）:

  1. 温度をこの枠組みに入れたとき、タグ内 MAD が退化して z が
     2.5e11 に発散し、マージンの寄与率 100% を占めた。電流・力は
     z=4 前後と正常だったが寄与率 0.0% まで押し潰された。

  2. タイミング特徴量が整数値で、タグ内で定数になり MAD=0 となった。
     同じ発散が別チャネルで再発した。

いずれも「スケールの異なる特徴量を生の z で比較した」ことが原因。
床は全体スケールの一定割合として与え、定数チャネルを無限感度にしない。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Baseline", "fit_baseline", "MIN_SAMPLES_PER_TAG",
           "SCALE_FLOOR_RATIO", "LEVEL_FLOOR_RATIO"]

MIN_SAMPLES_PER_TAG = 3
SCALE_FLOOR_RATIO = 0.05
# ばらつきがデータ全体でゼロのチャネル（定数チャネル）を無限感度にしないため、
# 値の大きさにも紐づけた床を併用する。ばらつき基準だけでは、全体 MAD が 0 の
# ときに床が数値イプシロンまで落ちて z が発散する。
LEVEL_FLOOR_RATIO = 0.01


@dataclass(frozen=True)
class Baseline:
    """1系列ぶんの、タグごとの正常値。

    degenerate_channels は全体でばらつきを持たないチャネルの位置。
    情報を持たないため、呼び出し側で落とすことを推奨する。
    """
    location: dict[str, np.ndarray]
    scale: dict[str, np.ndarray]
    global_scale: np.ndarray
    degenerate_channels: np.ndarray

    def deviation(self, tag_key: str, x: np.ndarray) -> np.ndarray | None:
        """タグ内の正常値からの逸脱（チャネルごと、非飽和）。

        未知のタグでは None を返す。較正で見ていない運転点を
        評価してはならない（外挿は正常値の保証外）。
        """
        if tag_key not in self.location:
            return None
        return np.abs((x - self.location[tag_key]) / self.scale[tag_key])


def fit_baseline(X: np.ndarray, tag_keys: list[str],
                 min_samples: int = MIN_SAMPLES_PER_TAG,
                 floor_ratio: float = SCALE_FLOOR_RATIO,
                 level_ratio: float = LEVEL_FLOOR_RATIO) -> Baseline:
    """健全データからタグごとの (中央値, MAD) を推定する。

    Args:
        X: (n_segments, n_channels) の特徴量。健全データのみ。
        tag_keys: 各行のタグ識別子。
        floor_ratio: 全体ばらつきに対する床の割合。
        level_ratio: 値の大きさに対する床の割合。全体ばらつきが 0 の
            定数チャネルを無限感度にしないために必要。
    """
    X = np.asarray(X, float)
    if X.ndim != 2:
        raise ValueError(f"X は 2 次元である必要がある: {X.shape}")
    if len(tag_keys) != len(X):
        raise ValueError("tag_keys と X の行数が一致しない")

    center = np.median(X, axis=0)
    gs = np.median(np.abs(X - center), axis=0) * 1.4826
    degenerate = gs <= 1e-12

    # 床は「ばらつき基準」と「値の大きさ基準」の大きい方。
    # 後者が無いと、定数チャネルで床が数値イプシロンまで落ちて z が発散する
    # （実測でタイミング特徴量がこれに該当し、検出率を全域で 0 にした）。
    floor = np.maximum(floor_ratio * gs, level_ratio * np.abs(center))
    floor = np.maximum(floor, 1e-9)

    loc: dict[str, np.ndarray] = {}
    scl: dict[str, np.ndarray] = {}
    order: dict[str, list[int]] = {}
    for i, k in enumerate(tag_keys):
        order.setdefault(k, []).append(i)

    for k, idx in order.items():
        if len(idx) < min_samples:
            continue
        sub = X[np.asarray(idx)]
        med = np.median(sub, axis=0)
        mad = np.median(np.abs(sub - med), axis=0) * 1.4826
        loc[k] = med
        scl[k] = np.maximum(mad, floor)

    return Baseline(loc, scl, gs, np.where(degenerate)[0])
