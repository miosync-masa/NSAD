import json
from pathlib import Path
import numpy as np
import pytest
from context_conditioned_nsad import engine as current
from tests.gate2.experiments._v52_fixture import make_world, fit_models, new_engine
from .support import baselines, snapshot, schedule, random_schedule, assert_numeric_tree


@pytest.fixture(scope="module")
def legacy():
    return baselines()


def data(d):
    rng = np.random.default_rng(681)
    n = 4000 if d == 38 else 1000
    X = rng.normal(size=(n, d))
    q = n // 4
    X[q : 2 * q] += 3
    X[2 * q : 3 * q] += 6
    X[3 * q :] += 9
    live = rng.normal(size=(420, d))
    live[80:180] += 3
    live[180:300] += 6
    live[44] = np.nan
    return X, live, tuple(f"x{i}" for i in range(d))


@pytest.mark.parametrize("d", [12, 38])
@pytest.mark.parametrize("K", [1, 2])
def test_core_matches_old_single_and_partitions(legacy, d, K):
    _, old = legacy
    X, live, names = data(d)
    old_engine, _ = old.build_frozen_unconditioned_engine(
        X, K=K, feature_names=names, expected_sampling_interval=1
    )
    fresh, meta = current.build_frozen_unconditioned_engine(
        X, K=K, feature_names=names, expected_sampling_interval=1
    )
    assert fresh.gate1.n_regimes == K
    assert_numeric_tree(old_engine._raw_models, fresh._raw_models)
    ref = snapshot(old_engine, live, [1] * len(live))
    for lengths in (
        [1] * len(live),
        schedule(len(live), 16),
        schedule(len(live), 128),
        [len(live)],
        [0, len(live), 0],
        random_schedule(len(live), 1),
        random_schedule(len(live), 2),
    ):
        assert snapshot(meta["factory"](), live, lengths) == ref


@pytest.mark.parametrize("d", [12, 38])
@pytest.mark.parametrize("K", [1, "auto"])
def test_context_calibration_hold_switch_and_partitions(legacy, d, K):
    _, old = legacy
    X, live, names = data(d)
    tags = ["A"] * (len(X) // 2) + ["B"] * (len(X) // 2)
    kw = dict(arm_name="M2" if K == 1 else "M3", K_per_context=K, feature_names=names)
    before = old.fit_context_conditioned_bundle(X, tags, **kw)
    after = current.fit_context_conditioned_bundle(X, tags, **kw)
    assert_numeric_tree(before, after)
    if K == "auto":
        assert max(m.k_eff for m in after.supported_contexts.values()) > 1
    lt = ["A" if i % 37 < 18 else "B" for i in range(len(live))]
    lt[55:62] = ["UNSEEN"] * 7
    ref = snapshot(
        old.ContextConditionedNSADEngine(before, expected_sampling_interval=1),
        live,
        [1] * len(live),
        lt,
    )
    assert "CONTEXT_UNSEEN_OR_THIN_HOLD" in ref["statuses"]
    for lengths in (
        [1] * len(live),
        schedule(len(live), 16),
        schedule(len(live), 128),
        [len(live)],
        [0, len(live), 0],
        random_schedule(len(live), 3),
        random_schedule(len(live), 4),
    ):
        assert (
            snapshot(
                current.ContextConditionedNSADEngine(
                    after, expected_sampling_interval=1
                ),
                live,
                lengths,
                lt,
            )
            == ref
        )


def test_pr55_threshold_counterexample_resolved(legacy):
    core, _ = legacy
    tr, _, _ = make_world(521, d=12, n_train=2500, n_test=900)
    M = fit_models(tr)
    raw = (
        Path(__file__).resolve().parents[2]
        / "validation/canonical_row/pr55_boundary.json"
    ).read_text()
    x = np.array([float.fromhex(v) for v in json.loads(raw)["example"]["input_hex"]])
    X = np.tile(x, (16, 1))
    old = core.NSADStreamingEngine(
        M["g1"],
        M["ts"],
        M["sp"],
        gate2_mu=M["mu"],
        gate2_sd=M["sd"],
        cusum_lookback_X=M["Ztr"][-64:],
        cusum_lookback_regimes=M["tr_reg"][-64:],
        ring_lookback_X=M["Ztr"][-512:],
        ring_lookback_regimes=M["tr_reg"][-512:],
    )
    ref = snapshot(old, X, [1] * 16)
    for cut in range(17):
        assert snapshot(new_engine(M), X, [cut, 16 - cut]) == ref


def test_fallback_gmm_path_matches_old_single(legacy):
    _, old = legacy
    X, live, names = data(12)
    old_eng, _ = old.build_frozen_unconditioned_engine(X, K=2, feature_names=names)
    _, meta = current.build_frozen_unconditioned_engine(X, K=2, feature_names=names)
    old_eng.gate1._fast_gmm_ok = False
    ref = snapshot(old_eng, live[:32], [1] * 32)
    for k in (1, 7, 32):
        new = meta["factory"]()
        new.gate1._fast_gmm_ok = False
        assert snapshot(new, live[:32], schedule(32, k)) == ref


@pytest.mark.parametrize("mode", ["core", "M3"])
def test_shared_reference_concurrent_engines_are_independent(mode):
    from concurrent.futures import ThreadPoolExecutor

    X, live, names = data(12)
    tags = None
    if mode == "core":
        _, meta = current.build_frozen_unconditioned_engine(
            X, K=2, feature_names=names, expected_sampling_interval=1
        )
        factory = meta["factory"]
    else:
        bundle = current.fit_context_conditioned_bundle(
            X,
            ["A"] * 500 + ["B"] * 500,
            arm_name="M3",
            K_per_context="auto",
            feature_names=names,
        )
        tags = [
            "UNSEEN" if 55 <= i < 62 else ("A" if i % 37 < 18 else "B")
            for i in range(len(live))
        ]

        def factory():
            return current.ContextConditionedNSADEngine(
                bundle, expected_sampling_interval=1
            )

    reference = snapshot(factory(), live, [1] * len(live), tags)
    engines = [factory() for _ in range(4)]

    def execute(i):
        return snapshot(engines[i], live, random_schedule(len(live), 100 + i), tags)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for actual in pool.map(execute, range(4)):
            assert actual == reference
