"""Phase 2 — 指令レジームによる組み込み系の初期診断。

NSAD が部品単位を振動語彙で見るのに対し、本レイヤは完成物単位を
制御ログで見る。語彙は「指令 − 実測」の乖離のみで、装置固有の
故障モデルを必要としない。
"""
from .baseline import Baseline, fit_baseline
from .detect import (SeriesVerdict, Verdict, apply_persistence,
                     calibrate_threshold, judge_absolute, judge_statistical)
from .series import ABSOLUTE_SERIES, DROPPED, STATISTICAL_SERIES, SeriesSpec
from .tags import Tag, infer_payload_class, waypoint_key

__version__ = "0.1.0"

__all__ = [
    "Tag", "waypoint_key", "infer_payload_class",
    "SeriesSpec", "STATISTICAL_SERIES", "ABSOLUTE_SERIES", "DROPPED",
    "Baseline", "fit_baseline",
    "SeriesVerdict", "Verdict", "calibrate_threshold",
    "judge_statistical", "judge_absolute", "apply_persistence",
]
