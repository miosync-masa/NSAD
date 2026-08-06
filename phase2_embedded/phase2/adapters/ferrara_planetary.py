"""Ferrara 三段遊星歯車 run-to-failure データセットのアダプタ。

出典: University of Ferrara, Department of Engineering (2025)
      Run-to-failure vibration dataset of a three-stages planetary gearbox
      DOI 10.17632/3n94byb6fk (PART 1), w76ff4r2jh (PART 2), 4kbmt4ht46 (PART 3)
      CC BY 4.0

第3段サンギアが 1006 時間で完全破断するまでの全過程。
1時間ごとに 5 分間、20 kHz、単軸加速度計をハウジングに装着。

各 .mat の内容:
    y   加速度 [g]  6,000,000 サンプル
    Fs  20000.0
    OP  運転条件コード 1〜5

運転条件（OP は 1,2,3,4,5 の順に 1 時間ごと巡回する）:
    OP1  15.0 Hz / 18 Nm      OP2  12.5 Hz / 22 Nm
    OP3  15.0 Hz / 22 Nm      OP4  17.5 Hz / 18 Nm
    OP5  12.5 Hz / 24 Nm

このデータセットが重要な理由:
  * 劣化がソフトウェア注入ではなく実際の機械的破断
  * 1006 時間すべて記録され、欠落ゼロ
  * OP コードが指令タグの正解ラベルとして全ファイルに付与されている

指令チャネル（目標位置・速度）は無いため、指令と実測の乖離は作れない。
検証できるのはタグによるレジーム条件付けと持続性の層のみ。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["OP_CONDITIONS", "Cycle", "hour_of", "list_hours", "load_hour"]

# OP コード -> (回転数 Hz, トルク Nm)
OP_CONDITIONS = {
    1: (15.0, 18),
    2: (12.5, 22),
    3: (15.0, 22),
    4: (17.5, 18),
    5: (12.5, 24),
}

PART_DIRS = ("Acc_1to336", "Acc_337to671", "Acc_672to1006")
_PATTERN = re.compile(r"Acc_(\d+)\.mat$")


@dataclass(frozen=True)
class Cycle:
    """1 時間ぶんの取得。"""
    hour: int
    op: int
    fs: float
    signal: np.ndarray

    @property
    def speed_hz(self) -> float:
        return OP_CONDITIONS[self.op][0]

    @property
    def torque_nm(self) -> int:
        return OP_CONDITIONS[self.op][1]

    def tag_key(self) -> str:
        """レジーム識別子。指令であり、劣化に汚染されない。"""
        return f"OP{self.op}"


def hour_of(path: Path) -> int:
    m = _PATTERN.search(Path(path).name)
    if not m:
        raise ValueError(f"時間番号を含まないファイル名: {path}")
    return int(m.group(1))


def list_hours(root: Path) -> list[Path]:
    """3 パート分を時間順に並べて返す。"""
    root = Path(root)
    files: list[Path] = []
    for part in PART_DIRS:
        d = root / part
        if d.is_dir():
            files += list(d.glob("Acc_*.mat"))
    if not files:
        files = list(root.rglob("Acc_*.mat"))
    return sorted(files, key=hour_of)


def load_hour(path: Path, seconds: float | None = 60.0) -> Cycle:
    """1 ファイルを読む。

    Args:
        path: Acc_<hour>.mat
        seconds: 先頭から使う秒数。None で全 300 秒。
            全長は 600 万サンプルあり 1006 ファイルで 25 GB になるため、
            既定では先頭 60 秒に絞る。語彙はサンプル数非依存なので
            この切り出しで統計量は安定する。
    """
    from scipy.io import loadmat

    d = loadmat(Path(path), simplify_cells=True)
    y = np.asarray(d["y"], dtype=np.float64).ravel()
    fs = float(np.asarray(d["Fs"]).ravel()[0])
    op = int(np.asarray(d["OP"]).ravel()[0])
    if seconds is not None:
        n = int(seconds * fs)
        if len(y) > n:
            y = y[:n]
    return Cycle(hour=hour_of(path), op=op, fs=fs, signal=y)
