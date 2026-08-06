"""指令タグ — レジームの定義。

設計判断（実測に基づく）:

  * 指令はクラスタリングしない。既知の離散的な識別子であり、
    連続特徴量として GMM に与えるのは「与えられているものを発見し直す」
    無駄な操作になる。実測では指令30次元に温度6次元を足すと BIC 採択 K が
    11 -> 9 に減り、情報を持たない次元がクラスタ解像度を食った。

  * タグは指令の同時配置である。「夏」が気温だけで定義できないのと同じで、
    単一変数では運転点が決まらない。実測での分散削減率:

        タグ定義              電流RMS   位置誤差
        WP のみ                0.567     0.158
        WP × 速度              0.577     0.349
        WP × 積載              0.866     0.206
        WP × 速度 × 積載        0.928     0.454

    電流は積載が、位置誤差は速度が支配する。同じデータから異なる支配因子が
    分離される。

  * 積載は指令チャネルに現れないが、TCP_FORCE(z) から Cohen's d = 2.01 で
    識別できる。外部からのタグ付けが得られない現場でも自己識別が可能。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Tag", "waypoint_key", "infer_payload_class"]


@dataclass(frozen=True)
class Tag:
    """1つの動作指示を識別するメタタグ。

    特徴量ではない。レジームの同一性を表す識別子として扱う。
    """
    waypoint: tuple[int, ...]
    speed: str
    payload: str

    def key(self) -> str:
        return f"{self.waypoint}|{self.speed}|{self.payload}"


def waypoint_key(target_position: np.ndarray, resolution: float = 0.1
                 ) -> tuple[int, ...]:
    """指令位置を丸めてウェイポイント識別子にする。

    NIST UR5 では 350 停止イベントが 14 個のタグに収束し、丸め幅を
    1.0 度から 0.01 度へ 100 倍細かくしてもタグ数は 12 -> 14 でほぼ不変。
    軌道は再現性をもって指令されている。
    """
    return tuple(np.round(np.asarray(target_position, float) / resolution
                          ).astype(np.int64))


def infer_payload_class(tcp_force_z: np.ndarray, boundary: float = 2.0) -> str:
    """TCP 力の重力軸成分から積載クラスを推定する。

    ラベルが与えられない現場向け。NIST では 1.6lb / 4.5lb の平均が
    +11.64 / -7.47 と符号が反転するほど分離しており d = 2.01。

    boundary はデータではなく設置姿勢から決める物理定数であり、
    故障ラベルからの逆算ではない（適格法 第2要件）。
    """
    return "heavy" if float(np.mean(tcp_force_z)) < boundary else "light"
