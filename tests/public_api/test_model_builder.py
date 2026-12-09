import dataclasses
import io
import os
import pickle
import numpy as np
import pytest
from lambda3_detector.model_builder import (
    fit_frozen_reference,
    fit_context_reference,
    ReferenceFitConfig,
    save_reference,
    load_reference,
)
from context_conditioned_nsad.engine import (
    ContextConditionedNSADEngine,
)
from tests.numerical_contract import support


@pytest.fixture(scope="module")
def reference():
    x = np.random.default_rng(42).normal(size=(600, 3))
    x[:, 2] = 7.0  # distinct Gate 1 / Gate 2 scales are essential on dead channels
    return x


@pytest.fixture(scope="module")
def frozen_source():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(support, "BASE", "e00697c0b26bf0e66d32d7fd9341b113a2f557b3")
        return support.baselines()[1]


def compare_results(a, b):
    assert support.canonical(a) == support.canonical(b)


@pytest.mark.parametrize("K", [1, 2, "auto"])
@pytest.mark.parametrize("seed", [False, True])
def test_frozen_path_exact_nonregression(reference, frozen_source, K, seed, tmp_path):
    bundle = fit_frozen_reference(
        reference, feature_names=["a", "b", "dead"], config=ReferenceFitConfig(K=K)
    )
    old, _ = frozen_source.build_frozen_unconditioned_engine(
        reference,
        K=K,
        feature_names=bundle.feature_names,
        seed_lookback=seed,
        expected_sampling_interval=1,
    )
    new = bundle.create_engine(seed_lookback=seed)
    assert new.execution_info["path"] == os.environ.get("NSAD_GATE1_PATH", "Standard")
    assert new.get_identity_fingerprint() == old.get_identity_fingerprint()
    assert new.reference_sufficient
    assert bundle.gate2_sd[2] == 1.0
    assert bundle.gate1.det.clean_sd[2] == 1e-10
    np.testing.assert_array_equal(
        bundle.gate1_history,
        (reference - bundle.gate1.det.clean_mu)[-512:] / bundle.gate1.det.clean_sd,
    )
    np.testing.assert_array_equal(
        bundle.gate2_history, (reference - bundle.gate2_mu)[-512:] / bundle.gate2_sd
    )
    live = reference[:70].copy()
    live[20:30, 0] += 5
    compare_results(new.process_chunk(live), old.process_chunk(live))
    # The old committed code writes the v3 state, the new public bundle supplies
    # all three models at restore, and the frozen fingerprint verifies them.
    old.save_checkpoint(tmp_path / "state.pkl", include_fitted_models=False)
    restored = type(new).load_checkpoint(
        tmp_path / "state.pkl",
        fitted_models=(bundle.gate1, bundle.cusum_model, bundle.spatial_diag),
        expected_feature_names=bundle.feature_names,
    )
    assert restored.get_state_dict()["format_version"] == "nsad_stateful_streaming_v3"
    compare_results(new.process_chunk(live), restored.process_chunk(live))


@pytest.mark.parametrize("K", [1, 2, "auto"])
@pytest.mark.parametrize("multi", [False, True])
def test_context_path_exact_nonregression_and_public_pickle(
    reference, frozen_source, multi, K, tmp_path
):
    tags = ["A"] * 300 + (["B"] * 300 if multi else ["A"] * 300)
    bundle = fit_context_reference(
        reference,
        tags,
        feature_names=["a", "b", "dead"],
        config=ReferenceFitConfig(K=K),
    )
    old = frozen_source.fit_context_conditioned_bundle(
        reference,
        tags,
        arm_name="M2" if K == 1 else "M3",
        K_per_context=K,
        feature_names=bundle.feature_names,
    )
    for field in dataclasses.fields(old):
        support.assert_numeric_tree(
            getattr(old, field.name), getattr(bundle, field.name), field.name
        )
    save_reference(bundle, tmp_path / "ref.pkl")
    bundle = load_reference(
        tmp_path / "ref.pkl", expected_feature_names=["a", "b", "dead"]
    )
    live_tags = ["A"] * 20 + ["unseen"] * 10 + ["B" if multi else "A"] * 40
    engine = ContextConditionedNSADEngine(bundle)
    assert engine.execution_info["path"] == os.environ.get(
        "NSAD_GATE1_PATH", "Standard"
    )
    a = engine.process_chunk(reference[:70], live_tags)
    b = frozen_source.ContextConditionedNSADEngine(old).process_chunk(
        reference[:70], live_tags
    )
    compare_results(a, b)
    assert a.hold_mask[20:30].all()

    class AuditUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            assert not any(
                p in module.split(".")
                for p in ("tests", "experiments", "independent_verification")
            )
            return super().find_class(module, name)

    AuditUnpickler(io.BytesIO(pickle.dumps(bundle))).load()


@pytest.mark.parametrize(
    "names", [["a", "a", "c"], ["a", "b"], ["a", "b", ""], [1, 2, 3]]
)
def test_names_contract(reference, names):
    with pytest.raises(ValueError):
        fit_frozen_reference(reference, feature_names=names)


def test_invalid_reference_and_config(reference):
    reference = reference.copy()
    reference[4, 0] = np.nan
    with pytest.raises(ValueError):
        fit_frozen_reference(reference, feature_names=["a", "b", "c"])
    for kw in [
        dict(K=0),
        dict(percentile=100),
        dict(min_frames_per_regime=0),
        dict(floor_holdout_fraction=np.nan),
    ]:
        with pytest.raises(ValueError):
            ReferenceFitConfig(**kw)


def test_feature_override_and_restore_rejection(reference, tmp_path):
    b = fit_frozen_reference(reference, feature_names=["a", "b", "dead"])
    with pytest.raises(ValueError):
        b.create_engine(gate2_sd=np.ones(3))
    save_reference(b, tmp_path / "ref.pkl")
    with pytest.raises(ValueError):
        load_reference(tmp_path / "ref.pkl", expected_feature_names=["b", "a", "dead"])


def test_cusum_multiblock_nonregression(frozen_source, monkeypatch):
    from lambda3_detector.gate2 import TwoStageOrthoCUSUM

    reference = np.random.default_rng(551).normal(size=(2500, 3))
    names = ("a", "b", "c")
    calls = []
    fit = TwoStageOrthoCUSUM.fit

    def observe(self, blocks, *, reference_regimes, **kwargs):
        calls.append((tuple(map(len, blocks)), tuple(map(len, reference_regimes))))
        return fit(self, blocks, reference_regimes=reference_regimes, **kwargs)

    monkeypatch.setattr(TwoStageOrthoCUSUM, "fit", observe)
    old, _ = frozen_source.build_frozen_unconditioned_engine(
        reference, K=1, feature_names=names, expected_sampling_interval=1
    )
    new = fit_frozen_reference(reference, feature_names=names).create_engine()
    assert calls == [((2000, 500), (2000, 500))] * 2
    assert new.get_identity_fingerprint() == old.get_identity_fingerprint()


def test_poly3_default_percentile_nonregression(frozen_source):
    from context_conditioned_nsad.engine import poly3_fast_scorer_factories

    reference = np.random.default_rng(552).normal(size=(768, 6))

    def calibrated(factory_list):
        scorers = [make() for make in factory_list]
        for scorer in scorers:
            scorer.calibrate(reference)
        return scorers

    frozen = calibrated(frozen_source.poly3_fast_scorer_factories())
    default = calibrated(poly3_fast_scorer_factories())
    override = calibrated(poly3_fast_scorer_factories(percentile=98.9))
    support.assert_numeric_tree(frozen, default)
    # The direct-call default reaches an actual fitted kernel threshold.
    (frozen_kernel,) = [
        sc for sc in frozen if type(sc).__name__ == "Poly3FastKernelScorer"
    ]
    (override_kernel,) = [
        sc for sc in override if type(sc).__name__ == "Poly3FastKernelScorer"
    ]
    assert np.isfinite(frozen_kernel._threshold)
    assert frozen_kernel._threshold != override_kernel._threshold
