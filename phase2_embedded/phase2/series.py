"""系列 — 判定の単位。

統合しない。「指示Aの正常レジームに対し、どこに逸脱があったか」を
系列ごとに出す。統合すると帰属が消え、故障の型が判別できなくなる。

実測された帰属（人工注入 α=0.4、偽陽性 5%）:

    系列          摩擦増大  トルク欠損  速度遅れ  温度滞留
    電流           1.000     0.057     0.066     0.057
    制御電流       1.000     0.057     0.066     0.057
    力             0.057     0.057     0.057     0.057   <- 全域で無反応
    速度乖離       0.057     1.000     1.000     0.057
    位置乖離       0.057     0.057     1.000     0.057
    タイミング     0.057     0.057     0.074     0.057   <- 全域で無反応
    温度           0.057     0.057     0.057     0.311   <- 別系統へ

鳴る系列の組み合わせが故障の型を示す:
    電流 ∧ 制御電流   -> 摩擦増大
    速度乖離 のみ     -> トルク欠損
    速度乖離 ∧ 位置乖離 -> タイミング

力とタイミングは全域で無反応のため既定から外した。タイミングは
正規化相互相関の重心として実装したが 80ms 遅延でも 0.074 にとどまり、
定式化自体の見直しが必要（位置乖離が同じ故障を 1.000 で捉えるため実害はない）。
"""
from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ["SeriesSpec", "STATISTICAL_SERIES", "ABSOLUTE_SERIES", "DROPPED"]

Extractor = Callable[[dict, slice], np.ndarray]


class SeriesSpec:
    """1系列の抽出方法と判定方式。

    judgement:
      'statistical' — タグ内の正常分布からの逸脱で判定する
      'absolute'    — 仕様書由来の絶対閾値で判定する
                      （適格法 第2要件が許す "fixed physical definitions"）
    """

    def __init__(self, name: str, extract: Extractor, judgement: str,
                 note: str = ""):
        if judgement not in ("statistical", "absolute"):
            raise ValueError(judgement)
        self.name = name
        self.extract = extract
        self.judgement = judgement
        self.note = note

    def __repr__(self) -> str:
        return f"SeriesSpec({self.name!r}, {self.judgement!r})"


def _rms(a: np.ndarray) -> np.ndarray:
    return np.sqrt((a ** 2).mean(axis=0))


STATISTICAL_SERIES = [
    SeriesSpec("current", lambda R, s: _rms(R["cur"][s]), "statistical",
               "検出限界: 電流 +1%"),
    SeriesSpec("control_current", lambda R, s: _rms(R["ctl"][s]), "statistical",
               "電流と同時に鳴る。制御ループ内部の状態"),
    SeriesSpec("velocity_gap", lambda R, s: _rms((R["v_act"] - R["v_cmd"])[s]),
               "statistical", "検出限界: 速度 -5%。トルク欠損の唯一の検出系列"),
    SeriesSpec("position_gap", lambda R, s: _rms((R["p_act"] - R["p_cmd"])[s]),
               "statistical", "検出限界: 応答遅れ 8ms。タイミング故障に最も鋭い"),
]

ABSOLUTE_SERIES = [
    SeriesSpec("temperature", lambda R, s: R["tmp"][s].mean(axis=0), "absolute",
               "仕様書の許容値で判定する。統計的 z より偽陽性が低い"),
]

# 全域で無反応だったため既定から外した系列（再検討の記録として残す）
DROPPED = {
    "force": "全4故障で 0.057（偽陽性率と同値）。積載の識別には有用だが検出には寄与せず",
    "timing": "正規化相互相関の重心。80ms 遅延でも 0.074。定式化の見直しが必要",
}
