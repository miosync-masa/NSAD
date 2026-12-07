"""Spatial Second-Moment Diagnosis (Hypothesis 2) — Dual-Path A & B.

Why this exists:
Gate 2a (`direct_structural.py`) builds all 7 axes from the temporal Gram
`G = X @ X.T` (W x W) and 1-step Euclidean frame norms `||x_t - x_{t-1}||_2`.
Because `(X Q)(X Q)^T = X X^T` and `||(x_t - x_{t-1}) Q||_2 = ||x_t - x_{t-1}||_2`
for every orthogonal matrix `Q in O(d)`, Gate 2a is **identically blind** to any
orthogonal rotation or permutation of sensor coordinates.

This module observes the spatial second moment (d x d) against a regime-conditioned
normal reference, keeping the three physical degrees of freedom strictly separate
(never fused into a single scalar score):

  1. Location (mean position change)
  2. Variance (per-sensor dispersion change)
  3. Coupling (cross-sensor correlation / covariance change)

Two complementary paths are evaluated side by side:

  * **Path A — Regime-conditioned ZCA whitening**:
      `u_t = (Sigma_{k_t} + reg * I)^{-1/2} (x_t - mu_{k_t})`
    Measures joint structural departure from the normal regime ellipsoid.
    High sensitivity to joint coupling violations, but because full whitening
    mixes sensor coordinates, off-diagonal entries of `Cov(U)` must NOT be read
    directly as physical sensor pairs.

  * **Path B — Sensor-coordinate standardized covariance & correlation difference**:
      `v_{t,j} = (x_{t,j} - mu_{k_t,j}) / sqrt(Sigma_{k_t,jj} + reg)`
    Strictly preserves physical sensor coordinate `j` (zero cross-sensor mixing).
    Compares centered window covariance `Cov(V)` and correlation `Corr(V)` against
    the regime-matched baseline `R_W = mean_t R_{k_t}` to localize which physical
    sensors shifted in mean/variance and which physical sensor pairs `(i, j)`
    changed coupling.

All statistics are calibrated empirically (median and 1.4826 * MAD) on actual
normal reference windows rather than compared solely against theoretical `I_d`,
accounting for finite window `W`, temporal autocorrelation, regularization, and
regime assignment effects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .direct_structural import CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE

_EPS = 1e-9


def _robust_loc_scale(values: np.ndarray) -> Tuple[float, float]:
    """Median and 1.4826 * MAD along axis 0 (scalar)."""
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return med, 1.4826 * mad


def _robust_loc_scale_array(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Elementwise median and 1.4826 * MAD along axis 0."""
    med = np.median(values, axis=0)
    mad = np.median(np.abs(values - med), axis=0)
    return med, 1.4826 * mad


@dataclass(frozen=True)
class RegimeMoments:
    """Normal-reference spatial moments for K regimes in standardized coordinates.

    Can be extracted directly from a fitted `GaussianMixture` (without importing
    sklearn here) via `RegimeMoments.from_means_covs(gmm.means_, gmm.covariances_,
    gmm.weights_)`, or built from a single unimodal reference (`K = 1`).
    """

    means: np.ndarray               # (K, d)
    covariances: np.ndarray         # (K, d, d)
    weights: np.ndarray             # (K,)
    reg_lambda: float = 1e-3

    # Precomputed per-regime operators
    zca_whiten: np.ndarray = field(repr=False, default=None)   # (K, d, d)
    logdet: np.ndarray = field(repr=False, default=None)       # (K,)
    diag_std: np.ndarray = field(repr=False, default=None)     # (K, d)
    ref_corr: np.ndarray = field(repr=False, default=None)     # (K, d, d)

    @classmethod
    def from_means_covs(
        cls,
        means: np.ndarray,
        covariances: np.ndarray,
        weights: Optional[np.ndarray] = None,
        reg_lambda: float = 1e-3,
    ) -> 'RegimeMoments':
        mu = np.asarray(means, dtype=np.float64)
        if mu.ndim == 1:
            mu = mu[None, :]
        K, d = mu.shape
        cov = np.asarray(covariances, dtype=np.float64)
        if cov.ndim == 2:
            cov = cov[None, :, :]
        if cov.shape != (K, d, d):
            raise ValueError(f'expected covariances shape {(K, d, d)}, got {cov.shape}')
        if weights is None:
            w = np.full(K, 1.0 / K, dtype=np.float64)
        else:
            w = np.asarray(weights, dtype=np.float64)
            w = w / np.maximum(w.sum(), _EPS)

        zca = np.empty((K, d, d), dtype=np.float64)
        logdet = np.empty(K, dtype=np.float64)
        diag_std = np.empty((K, d), dtype=np.float64)
        ref_corr = np.empty((K, d, d), dtype=np.float64)

        for k in range(K):
            sym = 0.5 * (cov[k] + cov[k].T)
            eigvals, eigvecs = np.linalg.eigh(sym)
            reg_vals = np.maximum(eigvals, 0.0) + reg_lambda
            inv_sqrt = 1.0 / np.sqrt(reg_vals)
            zca[k] = (eigvecs * inv_sqrt) @ eigvecs.T
            logdet[k] = float(np.sum(np.log(reg_vals)))

            sd_k = np.sqrt(np.maximum(np.diag(sym), 0.0) + reg_lambda)
            diag_std[k] = sd_k
            denom = np.outer(sd_k, sd_k)
            ref_corr[k] = sym / denom

        return cls(
            means=mu,
            covariances=cov,
            weights=w,
            reg_lambda=float(reg_lambda),
            zca_whiten=zca,
            logdet=logdet,
            diag_std=diag_std,
            ref_corr=ref_corr,
        )

    @classmethod
    def from_reference_windows(
        cls,
        windows: Sequence[np.ndarray],
        reg_lambda: float = 1e-3,
    ) -> 'RegimeMoments':
        """Single-regime (`K = 1`) fallback when no multi-regime GMM is supplied."""
        X = np.vstack([np.asarray(w, dtype=np.float64) for w in windows])
        mu = X.mean(axis=0, keepdims=True)
        cov = np.cov(X, rowvar=False, ddof=1)[None, :, :]
        return cls.from_means_covs(mu, cov, reg_lambda=reg_lambda)

    @property
    def n_regimes(self) -> int:
        return int(self.means.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.means.shape[1])

    def assign_regimes(self, X: np.ndarray) -> np.ndarray:
        """MAP regime assignment under regularized Gaussian mixture."""
        X = np.asarray(X, dtype=np.float64)
        K = self.n_regimes
        if K == 1:
            return np.zeros(X.shape[0], dtype=np.int32)
        scores = np.empty((X.shape[0], K), dtype=np.float64)
        log_w = np.log(np.maximum(self.weights, 1e-300))
        for k in range(K):
            u = (X - self.means[k]) @ self.zca_whiten[k].T
            maha2 = np.sum(u * u, axis=1)
            scores[:, k] = log_w[k] - 0.5 * (self.logdet[k] + maha2)
        return np.argmax(scores, axis=1).astype(np.int32)


@dataclass
class SpatialMomentVerdict:
    """Dual-path spatial second-moment diagnosis.

    Location, variance, and coupling remain separate channels in both Path A
    and Path B; attempting to read `.score` or `float(verdict)` raises `TypeError`.
    """

    outcome: str
    # Path A: regime-conditioned whitened structural deviation (summary z-scores)
    path_a_raw: Dict[str, float] = field(default_factory=dict)
    path_a_z: Dict[str, float] = field(default_factory=dict)
    # Path B: sensor-coordinate standardized difference (summary + localization)
    path_b_raw: Dict[str, float] = field(default_factory=dict)
    path_b_z: Dict[str, float] = field(default_factory=dict)

    # Explicit 3-component flags (never collapsed into one scalar)
    deviated_components_a: List[str] = field(default_factory=list)   # subset of ['location', 'variance', 'coupling']
    deviated_components_b: List[str] = field(default_factory=list)   # subset of ['location', 'variance', 'coupling']

    # Sensor-coordinate localization from Path B ONLY (never from mixed Path A!)
    sensor_location_z: Optional[np.ndarray] = None                   # (d,)
    sensor_variance_z: Optional[np.ndarray] = None                   # (d,)
    pair_covariance_z: Optional[np.ndarray] = None                   # (d, d)
    pair_correlation_z: Optional[np.ndarray] = None                  # (d, d)
    top_location_sensors: List[Tuple[int, float]] = field(default_factory=list)
    top_variance_sensors: List[Tuple[int, float]] = field(default_factory=list)
    top_coupling_pairs: List[Tuple[int, int, float]] = field(default_factory=list)
    common_mode_energy_ratio: float = 0.0

    # Regime context inside window
    regime_counts: Dict[int, int] = field(default_factory=dict)
    is_mixed_regime_window: bool = False

    reasons: List[str] = field(default_factory=list)
    reference_n: int = 0
    window_n: int = 0

    def __post_init__(self) -> None:
        if self.outcome not in (CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE):
            raise ValueError(f'unknown outcome {self.outcome!r}')

    @property
    def decided(self) -> bool:
        return self.outcome in (CONSISTENT, DEVIATION)

    @property
    def score(self):
        raise TypeError(
            'SpatialMomentVerdict keeps location, variance, and coupling separate '
            'and refuses to collapse them into a single scalar score.'
        )

    def __float__(self):
        return self.score


def _compute_dual_raw(
    X: np.ndarray,
    moments: RegimeMoments,
    regimes: Optional[np.ndarray] = None,
) -> Optional[Dict[str, object]]:
    """Compute raw Path A and Path B quantities on one `(W, d)` window."""
    if X.ndim != 2:
        return None
    W, d = X.shape
    if W < 4 or d < 2:
        return None
    if not np.all(np.isfinite(X)):
        return None
    if moments.n_features != d:
        return None

    k_seq = (
        moments.assign_regimes(X)
        if regimes is None
        else np.asarray(regimes, dtype=np.int32)
    )
    if k_seq.shape != (W,):
        return None

    # --- Path A: regime-conditioned ZCA whitening ---
    U = np.empty((W, d), dtype=np.float64)
    # --- Path B: sensor-coordinate diagonal standardization ---
    V = np.empty((W, d), dtype=np.float64)
    R_bar = np.zeros((d, d), dtype=np.float64)

    uniq_k, counts = np.unique(k_seq, return_counts=True)
    for k, cnt in zip(uniq_k, counts):
        mask = k_seq == k
        diff = X[mask] - moments.means[k]
        U[mask] = diff @ moments.zca_whiten[k].T
        V[mask] = diff / moments.diag_std[k]
        R_bar += (float(cnt) / float(W)) * moments.ref_corr[k]

    if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
        return None

    # Path A decomposition: location / variance / coupling
    u_mean = U.mean(axis=0)
    U_c = U - u_mean
    C_A = (U_c.T @ U_c) / float(W - 1)
    diag_A = np.diag(C_A)
    if np.all(diag_A <= 1e-15):
        return None
    log_diag_A = np.log(np.maximum(diag_A, _EPS))
    off_mask = ~np.eye(d, dtype=bool)
    off_A = C_A[off_mask]

    path_a = {
        'location_norm': float(np.linalg.norm(u_mean) / np.sqrt(d)),
        'variance_frob': float(np.linalg.norm(log_diag_A) / np.sqrt(d)),
        'variance_max': float(np.max(np.abs(log_diag_A))),
        'coupling_frob': float(np.linalg.norm(off_A) / np.sqrt(d * (d - 1))),
        'coupling_max': float(np.max(np.abs(off_A))),
    }

    # Path B decomposition in TRUE sensor coordinates
    v_mean = V.mean(axis=0)
    v_norm2 = float(np.dot(v_mean, v_mean))
    cm_proj = float(np.sum(v_mean)) / np.sqrt(d)
    cm_ratio = (cm_proj * cm_proj) / (v_norm2 + 1e-12)

    V_c = V - v_mean
    R_hat = (V_c.T @ V_c) / float(W - 1)
    diag_hat = np.maximum(np.diag(R_hat), _EPS)
    diag_ref = np.maximum(np.diag(R_bar), _EPS)

    # Sensor-wise variance shift (log-ratio symmetrizes inflation & collapse)
    var_log_diff = np.log(diag_hat / diag_ref)

    # Pairwise standardized covariance difference AND scale-decoupled correlation difference
    delta_cov = R_hat - R_bar
    sd_hat = np.sqrt(diag_hat)
    sd_ref = np.sqrt(diag_ref)
    corr_hat = R_hat / np.outer(sd_hat, sd_hat)
    corr_ref = R_bar / np.outer(sd_ref, sd_ref)
    delta_corr = corr_hat - corr_ref
    np.fill_diagonal(delta_cov, 0.0)
    np.fill_diagonal(delta_corr, 0.0)

    off_cov = delta_cov[off_mask]
    off_corr = delta_corr[off_mask]

    path_b = {
        'location_norm': float(np.sqrt(v_norm2 / d)),
        'location_max': float(np.max(np.abs(v_mean))),
        'variance_frob': float(np.linalg.norm(var_log_diff) / np.sqrt(d)),
        'variance_max': float(np.max(np.abs(var_log_diff))),
        'coupling_cov_frob': float(np.linalg.norm(off_cov) / np.sqrt(d * (d - 1))),
        'coupling_corr_frob': float(np.linalg.norm(off_corr) / np.sqrt(d * (d - 1))),
        'coupling_corr_max': float(np.max(np.abs(off_corr))),
    }

    return {
        'path_a': path_a,
        'path_b': path_b,
        'v_mean': v_mean,
        'var_log_diff': var_log_diff,
        'delta_cov': delta_cov,
        'delta_corr': delta_corr,
        'cm_ratio': float(np.clip(cm_ratio, 0.0, 1.0)),
        'regime_counts': {int(k): int(c) for k, c in zip(uniq_k, counts)},
    }


@dataclass
class SpatialMomentDiagnosis:
    """Empirical reference-calibrated Dual-Path Spatial Second-Moment diagnostic."""

    moments: Optional[RegimeMoments] = None
    min_reference_windows: int = 30
    z_threshold: float = 4.0
    reg_lambda: float = 1e-3
    top_k: int = 3

    _n_ref: int = 0
    _a_loc: Dict[str, float] = field(default_factory=dict, repr=False)
    _a_scale: Dict[str, float] = field(default_factory=dict, repr=False)
    _b_loc: Dict[str, float] = field(default_factory=dict, repr=False)
    _b_scale: Dict[str, float] = field(default_factory=dict, repr=False)

    # Elementwise empirical calibration in sensor space (Path B)
    _vmean_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _vmean_scale: Optional[np.ndarray] = field(default=None, repr=False)
    _var_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _var_scale: Optional[np.ndarray] = field(default=None, repr=False)
    _cov_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _cov_scale: Optional[np.ndarray] = field(default=None, repr=False)
    _corr_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _corr_scale: Optional[np.ndarray] = field(default=None, repr=False)

    def fit(
        self,
        reference_windows: Sequence[np.ndarray],
        reference_regimes: Optional[Sequence[np.ndarray]] = None,
    ) -> 'SpatialMomentDiagnosis':
        """Calibrate both Path A and Path B against actual normal reference windows."""
        if not reference_windows:
            self._n_ref = 0
            return self

        if self.moments is None:
            valid_ws = [
                np.asarray(w, dtype=np.float64)
                for w in reference_windows
                if np.asarray(w).ndim == 2
                and np.asarray(w).shape[0] >= 4
                and np.all(np.isfinite(w))
            ]
            if not valid_ws:
                self._n_ref = 0
                return self
            self.moments = RegimeMoments.from_reference_windows(
                valid_ws, reg_lambda=self.reg_lambda
            )

        rows = []
        for idx, w in enumerate(reference_windows):
            regs = None if reference_regimes is None else reference_regimes[idx]
            raw = _compute_dual_raw(
                np.asarray(w, dtype=np.float64), self.moments, regimes=regs
            )
            if raw is not None:
                rows.append(raw)

        self._n_ref = len(rows)
        if not rows:
            return self

        for k in sorted(rows[0]['path_a']):
            vals = np.array([r['path_a'][k] for r in rows], dtype=np.float64)
            loc, sc = _robust_loc_scale(vals)
            self._a_loc[k], self._a_scale[k] = loc, sc

        for k in sorted(rows[0]['path_b']):
            vals = np.array([r['path_b'][k] for r in rows], dtype=np.float64)
            loc, sc = _robust_loc_scale(vals)
            self._b_loc[k], self._b_scale[k] = loc, sc

        self._vmean_loc, self._vmean_scale = _robust_loc_scale_array(
            np.stack([r['v_mean'] for r in rows], axis=0)
        )
        self._var_loc, self._var_scale = _robust_loc_scale_array(
            np.stack([r['var_log_diff'] for r in rows], axis=0)
        )
        self._cov_loc, self._cov_scale = _robust_loc_scale_array(
            np.stack([r['delta_cov'] for r in rows], axis=0)
        )
        self._corr_loc, self._corr_scale = _robust_loc_scale_array(
            np.stack([r['delta_corr'] for r in rows], axis=0)
        )
        return self

    def diagnose(
        self,
        window: np.ndarray,
        regimes: Optional[np.ndarray] = None,
    ) -> SpatialMomentVerdict:
        X = np.asarray(window, dtype=np.float64)
        win_n = int(X.shape[0]) if X.ndim >= 1 else 0

        if self.moments is None:
            if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 2 or not np.all(np.isfinite(X)):
                return SpatialMomentVerdict(
                    UNCOMPUTABLE,
                    reasons=['window cannot support spatial second-moment estimation'],
                    reference_n=self._n_ref,
                    window_n=win_n,
                )
            return SpatialMomentVerdict(
                HOLD,
                reasons=['no usable normal reference'],
                reference_n=self._n_ref,
                window_n=win_n,
            )

        raw = _compute_dual_raw(X, self.moments, regimes=regimes)
        if raw is None:
            return SpatialMomentVerdict(
                UNCOMPUTABLE,
                reasons=['window cannot support spatial second-moment estimation'],
                reference_n=self._n_ref,
                window_n=win_n,
            )

        if self._n_ref == 0 or not self._a_loc:
            return SpatialMomentVerdict(
                HOLD,
                path_a_raw=raw['path_a'],
                path_b_raw=raw['path_b'],
                reasons=['no usable normal reference'],
                reference_n=self._n_ref,
                window_n=win_n,
            )

        z_a: Dict[str, float] = {}
        for k, val in raw['path_a'].items():
            sc = self._a_scale.get(k, 0.0)
            if sc > 1e-12:
                z_a[k] = float((val - self._a_loc[k]) / sc)

        z_b: Dict[str, float] = {}
        for k, val in raw['path_b'].items():
            sc = self._b_scale.get(k, 0.0)
            if sc > 1e-12:
                z_b[k] = float((val - self._b_loc[k]) / sc)

        # Elementwise sensor-coordinate z-scores (Path B localization)
        z_loc_vec = (raw['v_mean'] - self._vmean_loc) / np.maximum(self._vmean_scale, 1e-6)
        z_var_vec = (raw['var_log_diff'] - self._var_loc) / np.maximum(self._var_scale, 1e-6)
        z_cov_mat = (raw['delta_cov'] - self._cov_loc) / np.maximum(self._cov_scale, 1e-6)
        z_corr_mat = (raw['delta_corr'] - self._corr_loc) / np.maximum(self._corr_scale, 1e-6)
        np.fill_diagonal(z_cov_mat, 0.0)
        np.fill_diagonal(z_corr_mat, 0.0)

        d = X.shape[1]
        loc_order = np.argsort(-np.abs(z_loc_vec))[: self.top_k]
        var_order = np.argsort(-np.abs(z_var_vec))[: self.top_k]
        top_loc = [(int(j), float(z_loc_vec[j])) for j in loc_order]
        top_var = [(int(j), float(z_var_vec[j])) for j in var_order]

        iu, ju = np.triu_indices(d, k=1)
        pair_scores = z_corr_mat[iu, ju]
        pair_order = np.argsort(-np.abs(pair_scores))[: self.top_k]
        top_pairs = [
            (int(iu[idx]), int(ju[idx]), float(pair_scores[idx]))
            for idx in pair_order
        ]

        reasons: List[str] = []
        reg_counts = raw['regime_counts']
        mixed = len(reg_counts) > 1

        if self._n_ref < self.min_reference_windows:
            reasons.append(
                f'reference has {self._n_ref} windows, below required {self.min_reference_windows}'
            )
            return SpatialMomentVerdict(
                HOLD,
                path_a_raw=raw['path_a'],
                path_a_z=z_a,
                path_b_raw=raw['path_b'],
                path_b_z=z_b,
                sensor_location_z=z_loc_vec,
                sensor_variance_z=z_var_vec,
                pair_covariance_z=z_cov_mat,
                pair_correlation_z=z_corr_mat,
                top_location_sensors=top_loc,
                top_variance_sensors=top_var,
                top_coupling_pairs=top_pairs,
                common_mode_energy_ratio=raw['cm_ratio'],
                regime_counts=reg_counts,
                is_mixed_regime_window=mixed,
                reasons=reasons,
                reference_n=self._n_ref,
                window_n=win_n,
            )

        # Component-wise exceedance (one-sided upper exceedance on distance norms,
        # plus per-coordinate / per-pair peak check in Path B)
        thr = self.z_threshold
        dev_a: List[str] = []
        if z_a.get('location_norm', 0.0) > thr:
            dev_a.append('location')
        if max(z_a.get('variance_frob', 0.0), z_a.get('variance_max', 0.0)) > thr:
            dev_a.append('variance')
        if max(z_a.get('coupling_frob', 0.0), z_a.get('coupling_max', 0.0)) > thr:
            dev_a.append('coupling')

        dev_b: List[str] = []
        if max(z_b.get('location_norm', 0.0), z_b.get('location_max', 0.0)) > thr:
            dev_b.append('location')
        if max(z_b.get('variance_frob', 0.0), z_b.get('variance_max', 0.0)) > thr:
            dev_b.append('variance')
        if max(
            z_b.get('coupling_corr_frob', 0.0),
            z_b.get('coupling_corr_max', 0.0),
            z_b.get('coupling_cov_frob', 0.0),
        ) > thr:
            dev_b.append('coupling')

        if dev_a or dev_b:
            if dev_a:
                reasons.append(f'Path A (whitened) deviation on: {", ".join(dev_a)}')
            if dev_b:
                reasons.append(f'Path B (sensor-coord) deviation on: {", ".join(dev_b)}')
            outcome = DEVIATION
        else:
            outcome = CONSISTENT

        return SpatialMomentVerdict(
            outcome=outcome,
            path_a_raw=raw['path_a'],
            path_a_z=z_a,
            path_b_raw=raw['path_b'],
            path_b_z=z_b,
            deviated_components_a=dev_a,
            deviated_components_b=dev_b,
            sensor_location_z=z_loc_vec,
            sensor_variance_z=z_var_vec,
            pair_covariance_z=z_cov_mat,
            pair_correlation_z=z_corr_mat,
            top_location_sensors=top_loc,
            top_variance_sensors=top_var,
            top_coupling_pairs=top_pairs,
            common_mode_energy_ratio=raw['cm_ratio'],
            regime_counts=reg_counts,
            is_mixed_regime_window=mixed,
            reasons=reasons,
            reference_n=self._n_ref,
            window_n=win_n,
        )
