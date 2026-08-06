"""判定 — 系列ごと、そして時間方向の持続性。

三層:
  第1層  どの系列が逸脱したか      区間単位。統計的逸脱 or 絶対閾値
  第2層  どの系列が同時に鳴ったか  帰属＝故障の型
  第3層  逸脱が持続しているか      単発はノイズ、連続が劣化

第3層の実測（摩擦 +2%、電流系列）:

    k 連続   偽陽性    検出率
      1      0.056     0.976
      2      0.008     0.928
      3      0.000     0.880

偽陽性が消えるのに検出率は 1 割しか落ちない。

注意: 第3層は速い量にしか効かない。「温度が下がらない」のような
緩慢な現象は数時間の観測窓を要し、区間単位では判定できない
（NIST は 1 ファイル約 1 分で、過渡と持続を分離できなかった）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .baseline import Baseline

__all__ = ["SeriesVerdict", "Verdict", "calibrate_threshold",
           "judge_statistical", "judge_absolute", "apply_persistence"]


@dataclass
class SeriesVerdict:
    name: str
    fired: bool
    score: float
    threshold: float
    evaluable: bool = True


@dataclass
class Verdict:
    """1区間ぶんの判定。統合しない — 鳴った系列をそのまま持つ。"""
    tag_key: str
    series: dict[str, SeriesVerdict] = field(default_factory=dict)

    @property
    def fired(self) -> list[str]:
        return [n for n, v in self.series.items() if v.fired]

    @property
    def any_fired(self) -> bool:
        return bool(self.fired)


def calibrate_threshold(baseline: Baseline, X_healthy: np.ndarray,
                        tag_keys: list[str], false_alarm_rate: float = 0.05
                        ) -> float:
    """健全データ上で目標偽陽性率となる閾値を求める。

    故障データを一切参照しない（適格法 第3要件）。
    """
    scores = []
    for x, k in zip(X_healthy, tag_keys):
        d = baseline.deviation(k, x)
        if d is not None:
            scores.append(float(np.max(d)))
    if len(scores) < 20:
        raise ValueError(f"較正可能な区間が不足: {len(scores)}")
    return float(np.quantile(scores, 1.0 - false_alarm_rate))


def judge_statistical(baseline: Baseline, x: np.ndarray, tag_key: str,
                      threshold: float, name: str) -> SeriesVerdict:
    d = baseline.deviation(tag_key, x)
    if d is None:
        return SeriesVerdict(name, False, float("nan"), threshold,
                             evaluable=False)
    s = float(np.max(d))
    return SeriesVerdict(name, s > threshold, s, threshold)


def judge_absolute(x: np.ndarray, limit: float, name: str) -> SeriesVerdict:
    """仕様書由来の絶対閾値による判定。

    NIST での実測（代用閾値、ピーク上昇に対する検出率）:
        +5℃ 0.024 / +10℃ 0.648 / +20℃ 1.000、偽陽性 0.000
    統計的 z（健全時 0.057 発火）より偽陽性が低い。
    """
    s = float(np.max(x))
    return SeriesVerdict(name, s > limit, s, limit)


def apply_persistence(flags: np.ndarray, groups: np.ndarray, k: int
                      ) -> np.ndarray:
    """k 連続の逸脱を要求する。

    Args:
        flags: 時系列順に並んだ区間ごとの発火フラグ。
        groups: 連続性を切る単位（機体・稼働セッション等）。
                境界をまたいで連続とみなさない。
        k: 要求する連続数。
    """
    flags = np.asarray(flags, bool)
    groups = np.asarray(groups)
    if len(flags) != len(groups):
        raise ValueError("flags と groups の長さが一致しない")
    if k < 1:
        raise ValueError("k は 1 以上")

    out = np.zeros(len(flags), bool)
    run = 0
    for i in range(len(flags)):
        if i > 0 and groups[i] != groups[i - 1]:
            run = 0
        run = run + 1 if flags[i] else 0
        if run >= k:
            out[i] = True
    return out
