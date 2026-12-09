import io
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
    build_frozen_unconditioned_engine,
    fit_context_conditioned_bundle,
    ContextConditionedNSADEngine,
)


@pytest.fixture(scope="module")
def reference():
    x = np.random.default_rng(42).normal(size=(600, 3))
    x[:, 2] = 7.0  # distinct Gate 1 / Gate 2 scales are essential on dead channels
    return x


def compare_results(a, b):
    for name in vars(a):
        left, right = getattr(a, name), getattr(b, name)
        if isinstance(left, np.ndarray):
            if left.dtype.kind in "fciub":
                np.testing.assert_allclose(
                    left, right, rtol=0, atol=0, equal_nan=True, err_msg=name
                )
            else:
                np.testing.assert_array_equal(left, right)
        elif name == "operational_status":
            assert left == right


@pytest.mark.parametrize("K", [1, "auto"])
@pytest.mark.parametrize("seed", [False, True])
def test_frozen_path_exact_nonregression(reference, K, seed, tmp_path):
    bundle = fit_frozen_reference(
        reference, feature_names=["a", "b", "dead"], config=ReferenceFitConfig(K=K)
    )
    old, _ = build_frozen_unconditioned_engine(
        reference,
        K=K,
        feature_names=bundle.feature_names,
        seed_lookback=seed,
        expected_sampling_interval=1,
    )
    new = bundle.create_engine(seed_lookback=seed)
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
    new.save_checkpoint(tmp_path / "state.pkl")
    restored = type(new).load_checkpoint(
        tmp_path / "state.pkl", expected_feature_names=bundle.feature_names
    )
    compare_results(new.process_chunk(live), restored.process_chunk(live))


@pytest.mark.parametrize("K", [1, "auto"])
@pytest.mark.parametrize("multi", [False, True])
def test_context_path_exact_nonregression_and_public_pickle(
    reference, multi, K, tmp_path
):
    tags = ["A"] * 300 + (["B"] * 300 if multi else ["A"] * 300)
    bundle = fit_context_reference(
        reference,
        tags,
        feature_names=["a", "b", "dead"],
        config=ReferenceFitConfig(K=K),
    )
    old = fit_context_conditioned_bundle(
        reference,
        tags,
        arm_name="M2",
        K_per_context=K,
        feature_names=bundle.feature_names,
    )
    np.testing.assert_array_equal(bundle.thr_matrix, old.thr_matrix)
    np.testing.assert_array_equal(bundle.combined_tau, old.combined_tau)
    save_reference(bundle, tmp_path / "ref.pkl")
    bundle = load_reference(
        tmp_path / "ref.pkl", expected_feature_names=["a", "b", "dead"]
    )
    live_tags = ["A"] * 20 + ["unseen"] * 10 + ["B" if multi else "A"] * 40
    a = ContextConditionedNSADEngine(bundle).process_chunk(reference[:70], live_tags)
    b = ContextConditionedNSADEngine(old).process_chunk(reference[:70], live_tags)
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
