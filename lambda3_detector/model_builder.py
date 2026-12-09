"""Public normal-reference construction. Frozen fitting arithmetic is unchanged.

References are fitted on a finite, chronological, contiguous normal series.
Missing rows must not be silently removed (that would manufacture adjacency).
Pickle files are trusted deployment artifacts, never untrusted input.
"""

from dataclasses import dataclass
from functools import partial
import pickle
import os
import tempfile
from pathlib import Path

import numpy as np
from lambda3_detector.regime import RegimeAwareDetector
from lambda3_detector.gate2 import (
    NSADStreamingEngine,
    RegimeMoments,
    SpatialMomentDiagnosis,
    TwoStageOrthoCUSUM,
)
from context_conditioned_nsad import engine as context
from .preprocessing import validate_feature_names


def public_scorer_factories(percentile=99.0):
    """Pickleable constructors for the existing exact fast scorer implementations."""
    return [
        partial(
            context.FastJumpScorer, window_sizes=[5, 20, 50, 200], percentile=percentile
        ),
        partial(
            context.FastGradualScorer,
            window_sizes=[50, 200, 500],
            percentile=percentile,
        ),
        partial(context.FastDriftScorer, local_window=200, percentile=percentile),
        partial(
            context.FastReconScorer,
            n_components=5,
            delay_window=20,
            percentile=percentile,
        ),
        partial(
            context.Poly3FastKernelScorer,
            kernel="polynomial",
            degree=3,
            coef0=1.0,
            percentile=percentile,
        ),
        partial(context.FastStructuralScorer, delay_window=20, percentile=percentile),
    ]


@dataclass(frozen=True)
class ReferenceFitConfig:
    K: object = 1
    percentile: float = 99.0
    unknown_ll_percentile: float = 0.5
    min_frames_per_regime: int = 50
    floor_holdout_fraction: object = 0.25
    random_state: int = 0

    def __post_init__(self):
        if self.K != "auto" and (type(self.K) is not int or self.K < 1):
            raise ValueError("K must be a positive integer or 'auto'")
        for value in (self.percentile, self.unknown_ll_percentile):
            if not np.isfinite(value) or not 0 < value < 100:
                raise ValueError("percentiles must lie strictly between 0 and 100")
        if (
            type(self.min_frames_per_regime) is not int
            or self.min_frames_per_regime < 1
        ):
            raise ValueError("min_frames_per_regime must be a positive integer")
        if (
            self.floor_holdout_fraction is not None
            and not 0 < self.floor_holdout_fraction < 1
        ):
            raise ValueError("floor_holdout_fraction must be None or between 0 and 1")
        if type(self.random_state) is not int or not 0 <= self.random_state < 2**32:
            raise ValueError("random_state must be a uint32 integer")


@dataclass
class Gate1Reference:
    det: RegimeAwareDetector
    ll_clean_iqr: float
    train_norm: object
    feature_names: tuple


@dataclass
class FrozenReferenceBundle:
    gate1: Gate1Reference
    cusum_model: TwoStageOrthoCUSUM
    spatial_diag: SpatialMomentDiagnosis
    gate2_mu: np.ndarray
    gate2_sd: np.ndarray
    gate1_history: np.ndarray
    gate2_history: np.ndarray
    history_regimes: np.ndarray
    feature_names: tuple
    fit_config: ReferenceFitConfig

    def create_engine(self, *, seed_lookback=True, **settings):
        """Create fresh state; coordinate/feature/history overrides are forbidden."""
        forbidden = {
            "gate2_mu",
            "gate2_sd",
            "feature_names",
            "gate1_lookback_norm",
            "cusum_lookback_X",
            "cusum_lookback_regimes",
            "ring_lookback_X",
            "ring_lookback_regimes",
        }
        if forbidden.intersection(settings):
            raise ValueError(
                "Model coordinates and feature order are fixed by the bundle"
            )
        return NSADStreamingEngine(
            self.gate1,
            self.cusum_model,
            self.spatial_diag,
            gate2_mu=self.gate2_mu,
            gate2_sd=self.gate2_sd,
            feature_names=self.feature_names,
            gate1_lookback_norm=self.gate1_history if seed_lookback else None,
            cusum_lookback_X=self.gate2_history[-64:] if seed_lookback else None,
            cusum_lookback_regimes=(
                self.history_regimes[-64:] if seed_lookback else None
            ),
            ring_lookback_X=self.gate2_history if seed_lookback else None,
            ring_lookback_regimes=self.history_regimes if seed_lookback else None,
            **settings,
        )


def _reference_input(X_ref, feature_names):
    names = validate_feature_names(feature_names)
    X = np.array(X_ref, dtype=np.float64, copy=True)
    if X.ndim != 2 or X.shape[1] != len(names) or len(X) < 120:
        raise ValueError("X_ref must have shape (N >= 120, len(feature_names))")
    if not np.isfinite(X).all():
        raise ValueError(
            "Reference must be finite and contiguous; do not drop internal missing rows"
        )
    return X, names


def fit_frozen_reference(X_ref, *, feature_names, config=None):
    """Fit Gate 1, CUSUM and spatial diagnostics in consistent coordinates.

    This is the contiguous-reference M0/M1 fitting path. Block-aware QA fitting
    is a different calibration contract and is not silently substituted.
    """
    X_clean, fn_tuple = _reference_input(X_ref, feature_names)
    config = ReferenceFitConfig() if config is None else config
    if not isinstance(config, ReferenceFitConfig):
        raise TypeError("config must be a ReferenceFitConfig")
    K = config.K
    percentile = config.percentile
    unknown_ll_percentile = config.unknown_ll_percentile
    min_frames_per_regime = config.min_frames_per_regime
    floor_holdout_fraction = config.floor_holdout_fraction
    random_state = config.random_state
    d = X_clean.shape[1]
    seed_lookback = False
    det = RegimeAwareDetector(
        K=K,
        calibrate_combined=True,
        percentile=percentile,
        threshold_method="trimmed_percentile",
        unknown_ll_percentile=unknown_ll_percentile,
        min_frames_per_regime=min_frames_per_regime,
        floor_holdout_fraction=floor_holdout_fraction,
        scorer_factories=public_scorer_factories(percentile),
        random_state=random_state,
    )
    ref_out = det.fit_predict(X_clean, np.zeros(len(X_clean), dtype=bool))
    ll_ref = ref_out["log_likelihood"]
    q75, q25 = np.percentile(ll_ref, [75.0, 25.0])
    ll_clean_iqr = float(abs(q75 - q25)) + 1e-12
    Z_ref_g1 = (X_clean - det.clean_mu) / det.clean_sd

    g1_ref = Gate1Reference(
        det=det,
        ll_clean_iqr=ll_clean_iqr,
        train_norm=(Z_ref_g1 if seed_lookback else None),
        feature_names=fn_tuple,
    )

    raw_sd = X_clean.std(axis=0)
    dead = raw_sd <= 1e-8
    safe_sd = np.where(dead, 1.0, det.clean_sd)
    Z_ref_g2 = (X_clean - det.clean_mu) / safe_sd
    ref_regimes = det.gmm.predict(Z_ref_g1).astype(np.int32)

    scale_fix = np.where(dead, det.clean_sd / safe_sd, 1.0)
    covs = np.asarray(det.gmm.covariances_, dtype=np.float64).copy()
    if np.any(dead):
        covs = covs * (scale_fix[None, :, None] * scale_fix[None, None, :])
    moments = RegimeMoments.from_means_covs(
        np.asarray(det.gmm.means_, dtype=np.float64) * scale_fix[None, :],
        covs,
        np.asarray(det.gmm.weights_, dtype=np.float64),
        reg_lambda=1e-3,
    )

    spatial_diag = SpatialMomentDiagnosis(
        moments=moments,
        min_reference_windows=30,
        z_threshold=4.0,
        estimator_mode="E_regime_ring_multiresolution",
        base_window_size=32,
        long_window_size=max(64, 2 * d),
        ring_saddle_frames=2,
    ).fit([Z_ref_g2], reference_regimes=[ref_regimes])

    cusum_blocks = [Z_ref_g2[i : i + 2000] for i in range(0, len(Z_ref_g2), 2000)]
    regime_blocks = [
        ref_regimes[i : i + 2000] for i in range(0, len(ref_regimes), 2000)
    ]
    cusum_model = TwoStageOrthoCUSUM().fit(
        cusum_blocks, moments=moments, reference_regimes=regime_blocks
    )

    return FrozenReferenceBundle(
        g1_ref,
        cusum_model,
        spatial_diag,
        det.clean_mu.copy(),
        safe_sd.copy(),
        Z_ref_g1[-512:].copy(),
        Z_ref_g2[-512:].copy(),
        ref_regimes[-512:].copy(),
        fn_tuple,
        config,
    )


@dataclass
class ContextReferenceBundle(context.ContextConditionedFitBundle):
    """Existing Phase 2 bundle plus the construction settings used to fit it."""

    fit_config: ReferenceFitConfig
    scale_floor_ratio: float


def fit_context_reference(
    X_ref,
    tags_ref,
    *,
    feature_names,
    config=None,
    min_context_ref_frames=200,
    scale_floor_ratio=0.05,
):
    """Validated, pickleable Phase 2 construction using the existing fitter.

    Returns the existing ContextConditionedFitBundle, accepted unchanged by
    ContextConditionedNSADEngine. Does not persist mutable engine state.
    """
    X, names = _reference_input(X_ref, feature_names)
    tags = tuple(tags_ref)
    if len(tags) != len(X) or any(not isinstance(t, str) or not t for t in tags):
        raise ValueError("tags_ref must contain one nonempty string per reference row")
    if type(min_context_ref_frames) is not int or min_context_ref_frames < 1:
        raise ValueError("min_context_ref_frames must be positive")
    if not np.isfinite(scale_floor_ratio) or scale_floor_ratio <= 0:
        raise ValueError("scale_floor_ratio must be finite and positive")
    config = ReferenceFitConfig() if config is None else config
    if not isinstance(config, ReferenceFitConfig):
        raise TypeError("config must be a ReferenceFitConfig")
    bundle = context.fit_context_conditioned_bundle(
        X,
        tags,
        arm_name="M2" if config.K == 1 else "M3",
        K_per_context=config.K,
        feature_names=names,
        min_context_ref_frames=min_context_ref_frames,
        scale_floor_ratio=scale_floor_ratio,
        floor_holdout_fraction=config.floor_holdout_fraction,
        percentile=config.percentile,
        unknown_ll_percentile=config.unknown_ll_percentile,
        min_frames_per_regime=config.min_frames_per_regime,
        random_state=config.random_state,
    )
    # Only construction metadata changes: fitted scorers/thresholds remain intact.
    for det in [bundle.scorer_carrier_g1_ref.det] + [
        m.det for m in bundle.supported_contexts.values()
    ]:
        det.scorer_factories = (
            public_scorer_factories(config.percentile)
            if len(det.scorers) == 6
            else [partial(context.FastJumpScorer, percentile=config.percentile)]
        )
    carrier = bundle.scorer_carrier_g1_ref
    bundle.scorer_carrier_g1_ref = Gate1Reference(
        carrier.det, carrier.ll_clean_iqr, carrier.train_norm, names
    )
    return ContextReferenceBundle(
        **vars(bundle), fit_config=config, scale_floor_ratio=scale_floor_ratio
    )


def save_reference(bundle, path):
    """Save a fitted reference (not mutable engine state) to a trusted path."""
    if not isinstance(
        bundle, (FrozenReferenceBundle, context.ContextConditionedFitBundle)
    ):
        raise TypeError("Expected a public fitted reference bundle")
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".", delete=False
        ) as f:
            temporary = Path(f.name)
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_reference(path, *, expected_feature_names):
    """Load a TRUSTED pickle and check the deployment's independent feature order."""
    names = validate_feature_names(expected_feature_names)
    with Path(path).open("rb") as f:
        bundle = pickle.load(f)
    if not isinstance(
        bundle, (FrozenReferenceBundle, context.ContextConditionedFitBundle)
    ):
        raise TypeError("Expected a public fitted reference bundle")
    if bundle.feature_names != names:
        raise ValueError("Feature names/order mismatch")
    return bundle
