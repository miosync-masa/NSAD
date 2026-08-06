"""コア機能の回帰テスト。

スケール床と持続性は実測で事故を起こした箇所なので、必ず守る。
"""
from __future__ import annotations

import numpy as np
import pytest

from phase2.baseline import SCALE_FLOOR_RATIO, fit_baseline
from phase2.detect import apply_persistence, calibrate_threshold, judge_statistical
from phase2.tags import Tag, infer_payload_class, waypoint_key


# ---------------- タグ ----------------
def test_waypoint_key_quantizes():
    a = waypoint_key(np.array([1.03, -2.07, 0.0, 0.0, 0.0, 0.0]), 0.1)
    b = waypoint_key(np.array([1.04, -2.06, 0.0, 0.0, 0.0, 0.0]), 0.1)
    assert a == b, "同一ウェイポイントは同じキーに落ちる必要がある"


def test_waypoint_key_separates():
    a = waypoint_key(np.array([1.0, 0, 0, 0, 0, 0]), 0.1)
    b = waypoint_key(np.array([5.0, 0, 0, 0, 0, 0]), 0.1)
    assert a != b


def test_tag_key_includes_conditions():
    wp = waypoint_key(np.zeros(6))
    assert Tag(wp, "Half", "1.6").key() != Tag(wp, "Half", "4.5").key()
    assert Tag(wp, "Half", "1.6").key() != Tag(wp, "Full", "1.6").key()


def test_infer_payload_from_force():
    # NIST 実測: 1.6lb は +11.64、4.5lb は -7.47
    assert infer_payload_class(np.full(10, 11.64)) == "light"
    assert infer_payload_class(np.full(10, -7.47)) == "heavy"


# ---------------- スケール床（回帰テスト）----------------
def test_scale_floor_prevents_divergence():
    """定数チャネルで z が発散しないこと。

    実測でこの防御が無いとき、温度の z が 2.5e11 に達し
    マージンの寄与率 100% を占めて他系列を潰した。
    """
    rng = np.random.default_rng(0)
    n = 60
    X = np.column_stack([
        rng.normal(0, 1.0, n),      # 通常のチャネル
        np.full(n, 5.0),            # タグ内で完全に定数 -> MAD = 0
    ])
    keys = ["A"] * n
    b = fit_baseline(X, keys)

    assert b.scale["A"][1] > 0, "床が効いておらず scale が 0"
    d = b.deviation("A", np.array([0.0, 5.001]))
    assert np.isfinite(d).all()
    assert d[1] < 1e3, f"定数チャネルの z が発散している: {d[1]}"


def test_scale_floor_ratio_is_relative_to_global():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(0, 100.0, 80), rng.normal(0, 0.01, 80)])
    b = fit_baseline(X, ["A"] * 80)
    # 床はチャネルごとの全体スケールに比例する（絶対値ではない）
    assert b.scale["A"][0] > b.scale["A"][1] * 100


def test_unknown_tag_returns_none():
    """較正で見ていない運転点は評価してはならない。"""
    X = np.random.default_rng(2).normal(size=(30, 3))
    b = fit_baseline(X, ["A"] * 30)
    assert b.deviation("UNSEEN", np.zeros(3)) is None


def test_tag_below_min_samples_is_skipped():
    X = np.random.default_rng(3).normal(size=(10, 2))
    keys = ["A"] * 8 + ["B"] * 2          # B は 2 個 < min 3
    b = fit_baseline(X, keys)
    assert "A" in b.location
    assert "B" not in b.location


# ---------------- 閾値較正 ----------------
def test_threshold_achieves_target_false_alarm_rate():
    rng = np.random.default_rng(4)
    n = 400
    X = rng.normal(size=(n, 4))
    keys = ["A"] * n
    b = fit_baseline(X, keys)
    thr = calibrate_threshold(b, X, keys, false_alarm_rate=0.05)

    fired = sum(judge_statistical(b, x, "A", thr, "s").fired for x in X)
    assert 0.02 <= fired / n <= 0.08, f"偽陽性率が設計から外れた: {fired/n}"


def test_calibrate_raises_on_insufficient_data():
    X = np.random.default_rng(5).normal(size=(5, 2))
    b = fit_baseline(X, ["A"] * 5)
    with pytest.raises(ValueError):
        calibrate_threshold(b, X, ["A"] * 5)


# ---------------- 持続性 ----------------
def test_persistence_requires_consecutive():
    f = np.array([1, 0, 1, 0, 1, 1, 1, 0], bool)
    g = np.zeros(8, int)
    assert not apply_persistence(f, g, 3)[:5].any()
    assert apply_persistence(f, g, 3)[6]


def test_persistence_resets_across_groups():
    """機体やセッションの境界をまたいで連続とみなさない。"""
    f = np.ones(6, bool)
    g = np.array([0, 0, 1, 1, 2, 2])
    assert not apply_persistence(f, g, 3).any()


def test_persistence_k1_is_identity():
    rng = np.random.default_rng(6)
    f = rng.random(50) > 0.5
    g = np.zeros(50, int)
    assert (apply_persistence(f, g, 1) == f).all()


def test_persistence_reduces_isolated_noise():
    """単発の発火は落ち、連続する発火は残る。"""
    rng = np.random.default_rng(7)
    noise = rng.random(300) < 0.05          # 散発的な偽陽性
    g = np.zeros(300, int)
    assert apply_persistence(noise, g, 3).mean() < noise.mean() / 5

def test_degenerate_channels_are_reported():
    """全体で定数のチャネルは情報を持たないので、呼び出し側に知らせる。"""
    rng = np.random.default_rng(8)
    X = np.column_stack([rng.normal(0, 1.0, 40), np.full(40, 3.0)])
    b = fit_baseline(X, ["A"] * 40)
    assert 1 in b.degenerate_channels
    assert 0 not in b.degenerate_channels


def test_level_floor_handles_zero_valued_constant():
    """値も分散も 0 のチャネルでも発散しないこと。"""
    rng = np.random.default_rng(9)
    X = np.column_stack([rng.normal(0, 1.0, 40), np.zeros(40)])
    b = fit_baseline(X, ["A"] * 40)
    d = b.deviation("A", np.array([0.0, 1e-6]))
    assert np.isfinite(d).all()
