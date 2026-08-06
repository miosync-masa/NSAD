"""NIST UR5 ロボットアーム位置精度劣化データセットのアダプタ。

出典: https://www.nist.gov/el/intelligent-systems-division-73500/
      degradation-measurement-robot-arm-position-accuracy

73 チャネルの分離（実測で全チャネルが非定数であることを確認済み）:

  指令側 30ch   TARGET_{POSITIONS, VELOCITIES, ACCELERATIONS, TORQUES, CURRENT}
                制御器が与える。劣化に汚染されない
  応答側 30ch   ACTUAL_{POSITIONS, VELOCITIES, CURRENT},
                JOINT_CONTROL_CURRENT, TCP_FORCE
  状態量  6ch   JOINT_TEMP。履歴が蓄積する。レジーム定義側
  派生量  6ch   CARTESIAN_COORD_TOOL。順運動学 = ACTUAL_POSITIONS の従属
                （独立情報を持たない）

指令と応答が対になるのは 3 種 x 6 関節 = 18ch。ここから乖離が作れる。

CSV の注意点:
  * ヘッダ行を持たない。列名は UR5TestResult_header.xlsx の並び順から与える。
  * 値が Python の repr 形式で、括弧が混入している: ([t], [j1..j6], ...)
    そのまま read_csv すると 1 行目がヘッダとして消費される。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["load_run", "segments", "RunMeta", "CHANNEL_GROUPS"]

JOINTS = [f"J{j}" for j in range(1, 7)]
CART = ["x", "y", "z", "rx", "ry", "rz"]

CHANNEL_GROUPS = {
    "command": ["ROBOT_TARGET_JOINT_POSITIONS", "ROBOT_TARGET_JOINT_VELOCITIES",
                "ROBOT_TARGET_JOINT_ACCELERATIONS", "ROBOT_TARGET_JOINT_TORQUES",
                "ROBOT_TARGET_JOITN_CURRENT"],   # 原典の綴りママ
    "response": ["ROBOT_ACTUAL_JOINT_POSITIONS", "ROBOT_ACTUAL_JOINT_VELOCITIES",
                 "ROBOT_ACTUAL_JOINT_CURRENT", "ROBOT_JOINT_CONTROL_CURRENT",
                 "ROBOT_TCP_FORCE"],
    "state": ["ROBOT_JOINT_TEMP"],
    "derived": ["ROBOT_CARTESIAN_COORD_TOOL"],
}

_HEADER_CACHE: list[str] | None = None


class RunMeta:
    """ファイル名から得られる実験条件。"""

    def __init__(self, filename: str):
        m = re.search(r"_(\d)\.csv$", filename)
        self.speed = "Full" if "FullSpeed" in filename else "Half"
        self.payload = "4.5" if "4.5lb" in filename else "1.6"
        self.cold_start = "coldStart" in filename
        self.run = int(m.group(1)) if m else 1
        self.filename = filename

    def __repr__(self) -> str:
        return (f"RunMeta({self.speed}, {self.payload}lb, "
                f"cold={self.cold_start}, run={self.run})")


def _header(data_dir: Path) -> list[str]:
    global _HEADER_CACHE
    if _HEADER_CACHE is None:
        h = pd.read_excel(data_dir / "UR5TestResult_header.xlsx", header=None)
        _HEADER_CACHE = [str(v).strip() for v in h.iloc[0].tolist()
                         if str(v) != "nan"]
    return _HEADER_CACHE


def load_run(path: Path, data_dir: Path | None = None) -> dict[str, np.ndarray]:
    """1 ファイルを読み、チャネル群ごとの配列にまとめる。"""
    path = Path(path)
    data_dir = data_dir or path.parent
    names = _header(data_dir)

    df = pd.read_csv(path, header=None, dtype=str)
    if df.shape[1] != len(names):
        raise ValueError(f"列数が一致しない: csv={df.shape[1]} header={len(names)}")
    df.columns = names
    for c in df.columns:
        df[c] = pd.to_numeric(
            df[c].str.strip().str.strip("()[]").str.strip(), errors="coerce")

    def block(base: str, suffixes: list[str]) -> np.ndarray:
        return np.column_stack([df[f"{base} ({s})"].to_numpy(float)
                                for s in suffixes])

    return dict(
        v_cmd=block("ROBOT_TARGET_JOINT_VELOCITIES", JOINTS),
        v_act=block("ROBOT_ACTUAL_JOINT_VELOCITIES", JOINTS),
        p_cmd=block("ROBOT_TARGET_JOINT_POSITIONS", JOINTS),
        p_act=block("ROBOT_ACTUAL_JOINT_POSITIONS", JOINTS),
        tq=block("ROBOT_TARGET_JOINT_TORQUES", JOINTS),
        cur=block("ROBOT_ACTUAL_JOINT_CURRENT", JOINTS),
        ctl=block("ROBOT_JOINT_CONTROL_CURRENT", JOINTS),
        frc=block("ROBOT_TCP_FORCE", CART),
        tmp=block("ROBOT_JOINT_TEMP", JOINTS),
    )


def segments(run: dict[str, np.ndarray], min_length: int = 30
             ) -> list[tuple[np.ndarray, slice]]:
    """移動区間（指令速度が非零の連続区間）と、その到達点を返す。

    単位を「停止」ではなく「移動」に置くのは、摩擦もトルクも
    動いている間に効くため。実測では停止位置誤差の分散削減率が
    0.454 だったのに対し、移動区間の電流は 0.928 に達した。
    """
    moving = np.linalg.norm(run["v_cmd"], axis=1) > 1e-9
    out: list[tuple[np.ndarray, slice]] = []
    start: int | None = None
    p_cmd = run["p_cmd"]
    for i, m in enumerate(moving):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start >= min_length:
                arrive = p_cmd[min(i + 5, len(p_cmd) - 1)]
                out.append((arrive, slice(start, i)))
            start = None
    return out
