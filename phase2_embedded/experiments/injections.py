"""人工故障注入 — 検証用。

重要: これらはすべて仮定された劣化モデルであり、実機の故障ではない。
得られる検出率は「この形で劣化すれば、この感度で見える」という
必要条件を示すにすぎない。実劣化は複数チャネルに結合して現れ、
緩やかに進行し、運転条件の変化と絡む。

実データでの検証には、指令チャネルと劣化正解が同一データセットに
揃ったものが必要。NIST は全区間健全（正解が「全て正常」）のため
偽陽性しか測れず、検出感度・検知遅れは原理的に測定できない。
"""
from __future__ import annotations

import numpy as np

__all__ = ["none", "friction", "torque_deficit", "response_lag",
           "temperature_offset", "temperature_profile", "INJECTIONS"]


def none(run: dict[str, np.ndarray], alpha: float) -> dict[str, np.ndarray]:
    return run


def friction(run: dict[str, np.ndarray], alpha: float) -> dict[str, np.ndarray]:
    """摩擦増大: 同じトルク指令に余分な電流を要する。

    検出限界（実測）: alpha=0.01 で検出率 0.549、0.02 で 1.000。
    """
    out = {k: v.copy() for k, v in run.items()}
    extra = alpha * np.abs(run["tq"])
    out["cur"] += extra
    out["ctl"] += extra
    return out


def torque_deficit(run: dict[str, np.ndarray], alpha: float
                   ) -> dict[str, np.ndarray]:
    """トルク欠損: 指令どおりの速度が出ない。

    検出限界（実測）: alpha=0.05 で 0.754、0.10 で 0.992。
    速度乖離が唯一の検出系列であり、冗長性がない。
    """
    out = {k: v.copy() for k, v in run.items()}
    out["v_act"] = out["v_act"] * (1.0 - alpha)
    return out


def response_lag(run: dict[str, np.ndarray], alpha: float,
                 samples_per_unit: int = 25) -> dict[str, np.ndarray]:
    """純タイミング故障: 応答が遅れるだけで振幅は変わらない。

    architecture.md §13.2 第4要件が「振幅表現では原理的に観測不能」と
    述べる型。ただし実測では乖離（引き算）が 8ms から 1.000 で検出した。
    引き算がタイミング故障を振幅故障に翻訳している。
    """
    out = {k: v.copy() for k, v in run.items()}
    shift = int(round(alpha * samples_per_unit))
    if shift <= 0:
        return out
    for k in ("v_act", "p_act", "cur", "ctl"):
        head = np.repeat(run[k][:1], shift, axis=0)
        out[k] = np.vstack([head, run[k][:-shift]])
    return out


def temperature_offset(run: dict[str, np.ndarray], celsius: float
                       ) -> dict[str, np.ndarray]:
    """温度の一律上乗せ。

    注意: +4℃ 程度は正常範囲であり、鳴らないのが正しい挙動。
    軸受の焼き付きなら数十℃上がる。実測での絶対閾値判定は
    +5℃ 0.024 / +10℃ 0.648 / +20℃ 1.000、偽陽性 0.000。
    """
    out = {k: v.copy() for k, v in run.items()}
    out["tmp"] = out["tmp"] + celsius
    return out


def temperature_profile(run: dict[str, np.ndarray], peak: float,
                        mode: str, fs: float = 125.0,
                        tau_min: float = 0.6) -> dict[str, np.ndarray]:
    """過渡（上がって戻る＝正常）と持続（戻らない＝異常）を作り分ける。

    「一時的な上昇は起こりうるが下がる」が正常動作であり、
    下がらないことが異常、という区別を検証するための注入。

    既知の限界: NIST は 1 ファイル約 1 分しかなく、過渡の減衰を
    観測しきれないため両者を分離できなかった。この判定には
    数時間の観測窓が要る。
    """
    if mode not in ("transient", "sustained"):
        raise ValueError(mode)
    out = {k: v.copy() for k, v in run.items()}
    n = len(run["tmp"])
    t = np.arange(n) / fs / 60.0
    t0 = t[-1] * 0.35
    rise = np.clip((t - t0) / 0.15, 0.0, 1.0)
    if mode == "transient":
        decay = np.exp(-np.clip(t - t0 - 0.15, 0.0, None) / tau_min)
        profile = peak * rise * decay
    else:
        profile = peak * rise
    out["tmp"] = out["tmp"] + profile[:, None]
    return out


INJECTIONS = {
    "friction": friction,
    "torque_deficit": torque_deficit,
    "response_lag": response_lag,
}
