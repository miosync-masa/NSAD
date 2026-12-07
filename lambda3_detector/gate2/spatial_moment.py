"""Spatial Second-Moment Diagnosis (Hypothesis 2, Cycle 2 Redesign) — Dual-Path A & B.

Why this exists:
Gate 2a (`direct_structural.py`) builds all 7 axes from the temporal Gram
`G = X @ X.T` (W x W) and 1-step Euclidean frame norms `||x_t - x_{t-1}||_2`.
Because `(X Q)(X Q)^T = X X^T` and `||(x_t - x_{t-1}) Q||_2 = ||x_t - x_{t-1}||_2`
for every orthogonal matrix `Q in O(d)`, Gate 2a is **identically blind** to any
orthogonal rotation or permutation of sensor coordinates.

Cycle 2 (`v2`) mathematical refinements discovered via Cycle 1 (`v1`) experiments:
  1. **Translation-Invariant Covariance Regime Matching (`k_cov*`)**:
     In `v1`, a large common-mode location shift `x_t = x_t^{(0)} + c * 1_d`
     pushed frames across the GMM Voronoi boundary into a different regime `k = 1`
     whose normal covariance `Sigma_1 != Sigma_0` ("anomalous regime hijacking"),
     creating phantom coupling alarms on a pure location shift.
     In `v2`, centered second moments (variance & coupling) are additionally
     tested against the translation-invariant Wishart-KL-closest regime:
         `k_cov* = argmin_k [ log|Sigma_{k,reg}| + tr(Sigma_{k,reg}^{-1} Cov(X)) ]`
     while location deviation is evaluated against the closest normal regime mean
     `min_k ||W_k (mean(X) - mu_k)||_2`. A pure mean shift into ghost space now
     keeps `variance` and `coupling` quiet (`k_cov* = 0` matches `Cov(X) ≈ Sigma_0`)
     while `location` fires cleanly and `regime_hijack_detected` records the
     mismatch (`k_map != k_cov*`). Conversely, a genuine coupling rotation matches
     NO regime covariance `Sigma_k`, so `coupling` fires under both `k_t` and `k_cov*`.

  2. **Fisher-z Variance Stabilization & Strict Scale-Correlation Decoupling (Path B)**:
     In `v1`, including raw covariance difference `Delta R_{ij}` in Path B's
     coupling decision confounded single-sensor variance inflation with coupling
     change, while raw correlation difference `Delta rho_{ij}` suffered from
     `(1 - rho^2)^2 / W` heteroscedasticity across high- vs zero-correlation pairs.
     In `v2`, Path B decides `coupling` strictly from scale-invariant Fisher-z
     transformed correlation differences `arctanh(rho_hat) - arctanh(rho_ref)`,
     including the empirically calibrated window-max pair statistic.

All three channels — `location`, `variance`, `coupling` — remain strictly separate
and are never collapsed into a single scalar score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .direct_structural import CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE

_EPS = 1e-9
_RHO_CLIP = 0.995


def _robust_loc_scale(values: np.ndarray, min_scale: float = 0.0) -> Tuple[float, float]:
    """Median and 1.4826 * MAD along axis 0, with std fallback on zero-inflated data."""
    med = float(np.median(values))
    mad_sc = 1.4826 * float(np.median(np.abs(values - med)))
    if mad_sc <= max(1e-9, 0.1 * min_scale):
        std_sc = float(np.std(values))
        mad_sc = max(mad_sc, std_sc)
    return med, max(mad_sc, min_scale)


def _robust_loc_scale_array(
    values: np.ndarray, min_scale: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Elementwise median and 1.4826 * MAD along axis 0, safe on sparse/dead channels."""
    med = np.median(values, axis=0)
    mad_sc = 1.4826 * np.median(np.abs(values - med), axis=0)
    deg = mad_sc <= max(1e-9, 0.1 * min_scale)
    if np.any(deg):
        std_sc = np.std(values, axis=0)
        mad_sc = np.where(deg, np.maximum(mad_sc, std_sc), mad_sc)
    return med, np.maximum(mad_sc, min_scale)


def _fisher_z(corr: np.ndarray) -> np.ndarray:
    return np.arctanh(np.clip(corr, -_RHO_CLIP, _RHO_CLIP))


@dataclass(frozen=True)
class RegimeMoments:
    """Normal-reference spatial moments for K regimes in standardized coordinates."""

    means: np.ndarray               # (K, d)
    covariances: np.ndarray         # (K, d, d)
    weights: np.ndarray             # (K,)
    reg_lambda: float = 1e-3

    zca_whiten: np.ndarray = field(repr=False, default=None)   # (K, d, d)
    precision: np.ndarray = field(repr=False, default=None)    # (K, d, d)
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
        prec = np.empty((K, d, d), dtype=np.float64)
        logdet = np.empty(K, dtype=np.float64)
        diag_std = np.empty((K, d), dtype=np.float64)
        ref_corr = np.empty((K, d, d), dtype=np.float64)

        for k in range(K):
            sym = 0.5 * (cov[k] + cov[k].T)
            eigvals, eigvecs = np.linalg.eigh(sym)
            reg_vals = np.maximum(eigvals, 0.0) + reg_lambda
            inv_sqrt = 1.0 / np.sqrt(reg_vals)
            inv_vals = 1.0 / reg_vals
            zca[k] = (eigvecs * inv_sqrt) @ eigvecs.T
            prec[k] = (eigvecs * inv_vals) @ eigvecs.T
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
            precision=prec,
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
        """Pointwise MAP regime assignment under regularized Gaussian mixture."""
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

    def match_covariance_regime(self, X: np.ndarray) -> int:
        """Translation-invariant Wishart-KL regime match on centered window covariance."""
        K = self.n_regimes
        if K == 1:
            return 0
        Xc = X - X.mean(axis=0, keepdims=True)
        S = (Xc.T @ Xc) / float(max(X.shape[0] - 1, 1))
        best_k = 0
        best_loss = float('inf')
        for k in range(K):
            loss = float(self.logdet[k] + np.sum(self.precision[k] * S))
            if loss < best_loss:
                best_loss = loss
                best_k = k
        return best_k


@dataclass
class SpatialMomentVerdict:
    """Dual-path spatial & 1-lag second-moment diagnosis (channels kept separate)."""

    outcome: str
    path_a_raw: Dict[str, float] = field(default_factory=dict)
    path_a_z: Dict[str, float] = field(default_factory=dict)
    path_b_raw: Dict[str, float] = field(default_factory=dict)
    path_b_z: Dict[str, float] = field(default_factory=dict)

    deviated_components_a: List[str] = field(default_factory=list)
    deviated_components_b: List[str] = field(default_factory=list)

    # Sensor-coordinate localization from Path B ONLY
    sensor_location_z: Optional[np.ndarray] = None
    sensor_variance_z: Optional[np.ndarray] = None
    pair_covariance_z: Optional[np.ndarray] = None
    pair_correlation_z: Optional[np.ndarray] = None
    sensor_temporal_z: Optional[np.ndarray] = None
    pair_lag1_asymmetry_z: Optional[np.ndarray] = None
    top_location_sensors: List[Tuple[int, float]] = field(default_factory=list)
    top_variance_sensors: List[Tuple[int, float]] = field(default_factory=list)
    top_coupling_pairs: List[Tuple[int, int, float]] = field(default_factory=list)
    top_temporal_sensors: List[Tuple[int, float]] = field(default_factory=list)
    top_temporal_pairs: List[Tuple[int, int, float]] = field(default_factory=list)
    common_mode_energy_ratio: float = 0.0

    regime_counts: Dict[int, int] = field(default_factory=dict)
    covariance_matched_regime: int = 0
    regime_hijack_detected: bool = False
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
            'SpatialMomentVerdict keeps location, variance, coupling, and temporal '
            'separate and refuses to collapse them into a single scalar score.'
        )

    def __float__(self):
        return self.score


def _raw_for_regime_seq(
    X: np.ndarray,
    moments: RegimeMoments,
    k_seq: np.ndarray,
) -> Optional[Dict[str, object]]:
    """Evaluate Path A & Path B 0-lag and 1-lag raw observables under `k_seq`."""
    W, d = X.shape
    U = np.empty((W, d), dtype=np.float64)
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

    off_mask = ~np.eye(d, dtype=bool)

    # Path A: whitened structural decomposition
    u_mean = U.mean(axis=0)
    U_c = U - u_mean
    C_A = (U_c.T @ U_c) / float(W - 1)
    diag_A = np.diag(C_A)
    if np.all(diag_A <= 1e-15):
        return None
    log_diag_A = np.log(np.maximum(diag_A, _EPS))
    off_A = C_A[off_mask]

    path_a = {
        'location_norm': float(np.linalg.norm(u_mean) / np.sqrt(d)),
        'variance_frob': float(np.linalg.norm(log_diag_A) / np.sqrt(d)),
        'variance_max': float(np.max(np.abs(log_diag_A))),
        'coupling_frob': float(np.linalg.norm(off_A) / np.sqrt(d * (d - 1))),
        'coupling_max': float(np.max(np.abs(off_A))),
    }

    # Path B: true sensor-coordinate decomposition
    v_mean = V.mean(axis=0)
    v_norm2 = float(np.dot(v_mean, v_mean))
    cm_proj = float(np.sum(v_mean)) / np.sqrt(d)
    cm_ratio = (cm_proj * cm_proj) / (v_norm2 + 1e-12)

    V_c = V - v_mean
    R_hat = (V_c.T @ V_c) / float(W - 1)
    raw_diag_V = np.diag(R_hat)
    diag_hat = np.maximum(raw_diag_V, _EPS)
    diag_ref = np.maximum(np.diag(R_bar), _EPS)
    var_log_diff = np.log(diag_hat / diag_ref)

    delta_cov = R_hat - R_bar
    sd_hat = np.sqrt(diag_hat)
    sd_ref = np.sqrt(diag_ref)
    corr_hat = R_hat / np.outer(sd_hat, sd_hat)
    corr_ref = R_bar / np.outer(sd_ref, sd_ref)

    # Fisher-z variance-stabilized correlation difference
    delta_fisher = _fisher_z(corr_hat) - _fisher_z(corr_ref)
    np.fill_diagonal(delta_cov, 0.0)
    np.fill_diagonal(delta_fisher, 0.0)

    off_cov = delta_cov[off_mask]
    off_fisher = delta_fisher[off_mask]

    path_b = {
        'location_norm': float(np.sqrt(v_norm2 / d)),
        'location_max': float(np.max(np.abs(v_mean))),
        'variance_frob': float(np.linalg.norm(var_log_diff) / np.sqrt(d)),
        'variance_max': float(np.max(np.abs(var_log_diff))),
        'coupling_cov_frob': float(np.linalg.norm(off_cov) / np.sqrt(d * (d - 1))),
        'coupling_fisher_frob': float(np.linalg.norm(off_fisher) / np.sqrt(d * (d - 1))),
        'coupling_fisher_max': float(np.max(np.abs(off_fisher))),
    }

    # Cycle 3 (Proposal 1): 1-lag / first-difference spatial dynamics (decoupled from
    # 0-lag marginal variance via von Neumann ratio eta = E[(dX)^2] / Var(X), plus
    # directional skew-symmetric lag-1 Fisher-z cross-correlation).
    same_reg = k_seq[1:] == k_seq[:-1]
    n_adj = int(np.sum(same_reg))
    if n_adj >= 3:
        dU = U_c[1:][same_reg] - U_c[:-1][same_reg]
        active_a = diag_A > 1e-6
        eta_a = np.where(
            active_a, np.mean(dU * dU, axis=0) / np.maximum(diag_A, 1e-6), 1.0
        )
        log_eta_a = np.log(np.maximum(eta_a, _EPS))

        dV = V_c[1:][same_reg] - V_c[:-1][same_reg]
        active_b = raw_diag_V > 1e-6
        eta_b = np.where(
            active_b, np.mean(dV * dV, axis=0) / np.maximum(raw_diag_V, 1e-6), 1.0
        )
        log_eta_b = np.log(np.maximum(eta_b, _EPS))

        V_curr = V_c[1:][same_reg] - V_c[1:][same_reg].mean(axis=0)
        V_prev = V_c[:-1][same_reg] - V_c[:-1][same_reg].mean(axis=0)
        denom_curr = np.sqrt(np.maximum(np.sum(V_curr * V_curr, axis=0), _EPS))
        denom_prev = np.sqrt(np.maximum(np.sum(V_prev * V_prev, axis=0), _EPS))
        C1 = (V_curr.T @ V_prev) / np.outer(denom_curr, denom_prev)
        # Mask inactive/flat sensors so dead channels produce 0 lag-1 cross-corr
        active_pair = np.outer(active_b, active_b)
        C1 = np.where(active_pair, C1, 0.0)
        Z1 = _fisher_z(C1)
        skew_lag1 = 0.5 * (Z1 - Z1.T)
        np.fill_diagonal(skew_lag1, 0.0)
    else:
        log_eta_a = np.zeros(d, dtype=np.float64)
        log_eta_b = np.zeros(d, dtype=np.float64)
        skew_lag1 = np.zeros((d, d), dtype=np.float64)

    return {
        'path_a': path_a,
        'path_b': path_b,
        'v_mean': v_mean,
        'var_log_diff': var_log_diff,
        'delta_cov': delta_cov,
        'delta_fisher': delta_fisher,
        'log_eta_a': log_eta_a,
        'log_eta_b': log_eta_b,
        'skew_lag1': skew_lag1,
        'cm_ratio': float(np.clip(cm_ratio, 0.0, 1.0)),
        'regime_counts': {int(k): int(c) for k, c in zip(uniq_k, counts)},
    }


def _compute_dual_raw(
    X: np.ndarray,
    moments: RegimeMoments,
    regimes: Optional[np.ndarray] = None,
) -> Optional[Dict[str, object]]:
    """Compute dual-path raw quantities with translation-invariant covariance safeguard."""
    if X.ndim != 2:
        return None
    W, d = X.shape
    if W < 4 or d < 2 or not np.all(np.isfinite(X)) or moments.n_features != d:
        return None

    k_map = (
        moments.assign_regimes(X)
        if regimes is None
        else np.asarray(regimes, dtype=np.int32)
    )
    if k_map.shape != (W,):
        return None

    raw_map = _raw_for_regime_seq(X, moments, k_map)
    if raw_map is None:
        return None

    k_cov = moments.match_covariance_regime(X)
    has_disagreement = moments.n_regimes > 1 and not bool(np.all(k_map == k_cov))

    hijack = False
    chosen = raw_map
    if has_disagreement:
        k_cov_seq = np.full(W, k_cov, dtype=np.int32)
        raw_cov = _raw_for_regime_seq(X, moments, k_cov_seq)
        if raw_cov is not None and (
            raw_cov['path_a']['coupling_frob'] < 0.75 * raw_map['path_a']['coupling_frob']
            and raw_cov['path_b']['coupling_fisher_frob']
            < 0.75 * raw_map['path_b']['coupling_fisher_frob']
        ):
            hijack = True
            chosen = dict(raw_cov)
            chosen['regime_counts'] = raw_map['regime_counts']

    chosen['k_cov'] = int(k_cov)
    chosen['hijack'] = bool(hijack)
    return chosen


@dataclass
class SpatialMomentDiagnosis:
    """Empirical reference-calibrated Dual-Path Spatial & 1-Lag Second-Moment diagnostic (`v3`)."""

    moments: Optional[RegimeMoments] = None
    min_reference_windows: int = 30
    z_threshold: float = 4.0
    reg_lambda: float = 1e-3
    top_k: int = 3
    enable_temporal_lag1: bool = True

    _n_ref: int = 0
    _a_loc: Dict[str, float] = field(default_factory=dict, repr=False)
    _a_scale: Dict[str, float] = field(default_factory=dict, repr=False)
    _b_loc: Dict[str, float] = field(default_factory=dict, repr=False)
    _b_scale: Dict[str, float] = field(default_factory=dict, repr=False)

    _vmean_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _vmean_scale: Optional[np.ndarray] = field(default=None, repr=False)
    _var_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _var_scale: Optional[np.ndarray] = field(default=None, repr=False)
    _cov_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _cov_scale: Optional[np.ndarray] = field(default=None, repr=False)
    _fisher_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _fisher_scale: Optional[np.ndarray] = field(default=None, repr=False)
    _eta_a_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _eta_a_scale: Optional[np.ndarray] = field(default=None, repr=False)
    _eta_b_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _eta_b_scale: Optional[np.ndarray] = field(default=None, repr=False)
    _skew1_loc: Optional[np.ndarray] = field(default=None, repr=False)
    _skew1_scale: Optional[np.ndarray] = field(default=None, repr=False)

    # Empirical reference distribution of elementwise peak |z| order statistics
    _peak_pair_loc: float = 0.0
    _peak_pair_scale: float = 1.0
    _peak_var_loc: float = 0.0
    _peak_var_scale: float = 1.0
    _temp_a_frob_loc: float = 0.0
    _temp_a_frob_scale: float = 1.0
    _temp_a_peak_loc: float = 0.0
    _temp_a_peak_scale: float = 1.0
    _temp_b_frob_loc: float = 0.0
    _temp_b_frob_scale: float = 1.0
    _temp_b_peak_loc: float = 0.0
    _temp_b_peak_scale: float = 1.0
    _lag1_pair_peak_loc: float = 0.0
    _lag1_pair_peak_scale: float = 1.0

    def fit(
        self,
        reference_windows: Sequence[np.ndarray],
        reference_regimes: Optional[Sequence[np.ndarray]] = None,
    ) -> 'SpatialMomentDiagnosis':
        """Calibrate Path A & Path B (0-lag and 1-lag) on normal reference windows."""
        if not reference_windows:
            self._n_ref = 0
            return self

        valid_ws = [
            np.asarray(w, dtype=np.float64)
            for w in reference_windows
            if np.asarray(w).ndim == 2
            and np.asarray(w).shape[0] >= 4
            and np.all(np.isfinite(w))
        ]
        if self.moments is None:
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

        W_med = float(np.median([np.asarray(w).shape[0] for w in valid_ws])) if valid_ws else 32.0
        se_loc_floor = 0.25 / np.sqrt(max(W_med, 4.0))
        se_var_floor = 0.25 * np.sqrt(2.0 / max(W_med - 1.0, 3.0))
        se_fish_floor = 0.25 / np.sqrt(max(W_med - 3.0, 2.0))

        for k in sorted(rows[0]['path_a']):
            vals = np.array([r['path_a'][k] for r in rows], dtype=np.float64)
            self._a_loc[k], self._a_scale[k] = _robust_loc_scale(vals, min_scale=1e-4)

        for k in sorted(rows[0]['path_b']):
            vals = np.array([r['path_b'][k] for r in rows], dtype=np.float64)
            self._b_loc[k], self._b_scale[k] = _robust_loc_scale(vals, min_scale=1e-4)

        vmeans = np.stack([r['v_mean'] for r in rows], axis=0)
        vars_arr = np.stack([r['var_log_diff'] for r in rows], axis=0)
        covs_arr = np.stack([r['delta_cov'] for r in rows], axis=0)
        fish_arr = np.stack([r['delta_fisher'] for r in rows], axis=0)
        eta_a_arr = np.stack([r['log_eta_a'] for r in rows], axis=0)
        eta_b_arr = np.stack([r['log_eta_b'] for r in rows], axis=0)
        skew1_arr = np.stack([r['skew_lag1'] for r in rows], axis=0)

        self._vmean_loc, self._vmean_scale = _robust_loc_scale_array(vmeans, min_scale=se_loc_floor)
        self._var_loc, self._var_scale = _robust_loc_scale_array(vars_arr, min_scale=se_var_floor)
        self._cov_loc, self._cov_scale = _robust_loc_scale_array(covs_arr, min_scale=se_fish_floor)
        self._fisher_loc, self._fisher_scale = _robust_loc_scale_array(fish_arr, min_scale=se_fish_floor)
        self._eta_a_loc, self._eta_a_scale = _robust_loc_scale_array(eta_a_arr, min_scale=se_var_floor)
        self._eta_b_loc, self._eta_b_scale = _robust_loc_scale_array(eta_b_arr, min_scale=se_var_floor)
        self._skew1_loc, self._skew1_scale = _robust_loc_scale_array(skew1_arr, min_scale=se_fish_floor)

        # Calibrate familywise max-|z| across d sensors and d(d-1)/2 pairs on reference windows
        ref_var_z = np.abs((vars_arr - self._var_loc) / self._var_scale)
        self._peak_var_loc, self._peak_var_scale = _robust_loc_scale(
            ref_var_z.max(axis=1), min_scale=0.05
        )

        d = fish_arr.shape[1]
        iu, ju = np.triu_indices(d, k=1)
        ref_pair_z = np.abs(
            (fish_arr[:, iu, ju] - self._fisher_loc[iu, ju]) / self._fisher_scale[iu, ju]
        )
        self._peak_pair_loc, self._peak_pair_scale = _robust_loc_scale(
            ref_pair_z.max(axis=1), min_scale=0.05
        )

        # Calibrate 1-lag temporal reference statistics (after centering signed log_eta & skew_lag1)
        ref_eta_a_z = (eta_a_arr - self._eta_a_loc) / self._eta_a_scale
        ref_ta_frob = np.linalg.norm(ref_eta_a_z, axis=1) / np.sqrt(d)
        ref_ta_peak = np.max(np.abs(ref_eta_a_z), axis=1)
        self._temp_a_frob_loc, self._temp_a_frob_scale = _robust_loc_scale(ref_ta_frob, min_scale=0.05)
        self._temp_a_peak_loc, self._temp_a_peak_scale = _robust_loc_scale(ref_ta_peak, min_scale=0.05)

        ref_eta_b_z = (eta_b_arr - self._eta_b_loc) / self._eta_b_scale
        ref_tb_frob = np.linalg.norm(ref_eta_b_z, axis=1) / np.sqrt(d)
        ref_tb_peak = np.max(np.abs(ref_eta_b_z), axis=1)
        self._temp_b_frob_loc, self._temp_b_frob_scale = _robust_loc_scale(ref_tb_frob, min_scale=0.05)
        self._temp_b_peak_loc, self._temp_b_peak_scale = _robust_loc_scale(ref_tb_peak, min_scale=0.05)

        ref_skew_z = np.abs(
            (skew1_arr[:, iu, ju] - self._skew1_loc[iu, ju]) / self._skew1_scale[iu, ju]
        )
        self._lag1_pair_peak_loc, self._lag1_pair_peak_scale = _robust_loc_scale(
            ref_skew_z.max(axis=1), min_scale=0.05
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

        p_a_raw = dict(raw['path_a'])
        p_b_raw = dict(raw['path_b'])

        z_a: Dict[str, float] = {}
        for k, val in p_a_raw.items():
            sc = self._a_scale.get(k, 0.0)
            if sc > 1e-12:
                z_a[k] = float((val - self._a_loc[k]) / sc)

        z_b: Dict[str, float] = {}
        for k, val in p_b_raw.items():
            sc = self._b_scale.get(k, 0.0)
            if sc > 1e-12:
                z_b[k] = float((val - self._b_loc[k]) / sc)

        z_loc_vec = (raw['v_mean'] - self._vmean_loc) / self._vmean_scale
        z_var_vec = (raw['var_log_diff'] - self._var_loc) / self._var_scale
        z_cov_mat = (raw['delta_cov'] - self._cov_loc) / self._cov_scale
        z_fish_mat = (raw['delta_fisher'] - self._fisher_loc) / self._fisher_scale
        z_temp_a_vec = (raw['log_eta_a'] - self._eta_a_loc) / self._eta_a_scale
        z_temp_b_vec = (raw['log_eta_b'] - self._eta_b_loc) / self._eta_b_scale
        z_skew1_mat = (raw['skew_lag1'] - self._skew1_loc) / self._skew1_scale
        np.fill_diagonal(z_cov_mat, 0.0)
        np.fill_diagonal(z_fish_mat, 0.0)
        np.fill_diagonal(z_skew1_mat, 0.0)

        d = X.shape[1]
        iu, ju = np.triu_indices(d, k=1)
        pair_scores = z_fish_mat[iu, ju]
        lag1_pair_scores = z_skew1_mat[iu, ju]

        raw_peak_var = float(np.max(np.abs(z_var_vec)))
        z_b['variance_element_peak'] = (raw_peak_var - self._peak_var_loc) / self._peak_var_scale
        raw_peak_pair = float(np.max(np.abs(pair_scores))) if pair_scores.size else 0.0
        z_b['coupling_pair_peak'] = (raw_peak_pair - self._peak_pair_loc) / self._peak_pair_scale

        # 1-lag temporal z-statistics (calibrated on centered signed roughness & skew lag-1)
        ta_frob = float(np.linalg.norm(z_temp_a_vec) / np.sqrt(d))
        ta_peak = float(np.max(np.abs(z_temp_a_vec)))
        p_a_raw['temporal_roughness_frob'] = ta_frob
        p_a_raw['temporal_roughness_peak'] = ta_peak
        z_a['temporal_frob'] = (ta_frob - self._temp_a_frob_loc) / self._temp_a_frob_scale
        z_a['temporal_peak'] = (ta_peak - self._temp_a_peak_loc) / self._temp_a_peak_scale

        tb_frob = float(np.linalg.norm(z_temp_b_vec) / np.sqrt(d))
        tb_peak = float(np.max(np.abs(z_temp_b_vec)))
        raw_lag1_peak = float(np.max(np.abs(lag1_pair_scores))) if lag1_pair_scores.size else 0.0
        p_b_raw['temporal_roughness_frob'] = tb_frob
        p_b_raw['temporal_roughness_peak'] = tb_peak
        p_b_raw['temporal_lag1_asym_peak'] = raw_lag1_peak
        z_b['temporal_roughness_frob'] = (tb_frob - self._temp_b_frob_loc) / self._temp_b_frob_scale
        z_b['temporal_roughness_peak'] = (tb_peak - self._temp_b_peak_loc) / self._temp_b_peak_scale
        z_b['temporal_lag1_asym_peak'] = (
            (raw_lag1_peak - self._lag1_pair_peak_loc) / self._lag1_pair_peak_scale
        )

        loc_order = np.argsort(-np.abs(z_loc_vec))[: self.top_k]
        var_order = np.argsort(-np.abs(z_var_vec))[: self.top_k]
        temp_order = np.argsort(-np.abs(z_temp_b_vec))[: self.top_k]
        top_loc = [(int(j), float(z_loc_vec[j])) for j in loc_order]
        top_var = [(int(j), float(z_var_vec[j])) for j in var_order]
        top_temp_sensors = [(int(j), float(z_temp_b_vec[j])) for j in temp_order]

        pair_order = np.argsort(-np.abs(pair_scores))[: self.top_k]
        top_pairs = [
            (int(iu[idx]), int(ju[idx]), float(pair_scores[idx]))
            for idx in pair_order
        ]
        tpair_order = np.argsort(-np.abs(lag1_pair_scores))[: self.top_k]
        top_temp_pairs = [
            (int(iu[idx]), int(ju[idx]), float(lag1_pair_scores[idx]))
            for idx in tpair_order
        ]

        reasons: List[str] = []
        reg_counts = raw['regime_counts']
        mixed = len(reg_counts) > 1
        k_cov = raw['k_cov']
        hijack = raw['hijack']

        if self._n_ref < self.min_reference_windows:
            reasons.append(
                f'reference has {self._n_ref} windows, below required {self.min_reference_windows}'
            )
            return SpatialMomentVerdict(
                HOLD,
                path_a_raw=p_a_raw,
                path_a_z=z_a,
                path_b_raw=p_b_raw,
                path_b_z=z_b,
                sensor_location_z=z_loc_vec,
                sensor_variance_z=z_var_vec,
                pair_covariance_z=z_cov_mat,
                pair_correlation_z=z_fish_mat,
                sensor_temporal_z=z_temp_b_vec,
                pair_lag1_asymmetry_z=z_skew1_mat,
                top_location_sensors=top_loc,
                top_variance_sensors=top_var,
                top_coupling_pairs=top_pairs,
                top_temporal_sensors=top_temp_sensors,
                top_temporal_pairs=top_temp_pairs,
                common_mode_energy_ratio=raw['cm_ratio'],
                regime_counts=reg_counts,
                covariance_matched_regime=k_cov,
                regime_hijack_detected=hijack,
                is_mixed_regime_window=mixed,
                reasons=reasons,
                reference_n=self._n_ref,
                window_n=win_n,
            )

        thr = self.z_threshold
        dev_a: List[str] = []
        if z_a.get('location_norm', 0.0) > thr:
            dev_a.append('location')
        if max(z_a.get('variance_frob', 0.0), z_a.get('variance_max', 0.0)) > thr:
            dev_a.append('variance')
        if max(z_a.get('coupling_frob', 0.0), z_a.get('coupling_max', 0.0)) > thr:
            dev_a.append('coupling')
        if self.enable_temporal_lag1 and max(
            z_a.get('temporal_frob', 0.0), z_a.get('temporal_peak', 0.0)
        ) > thr:
            dev_a.append('temporal')

        dev_b: List[str] = []
        if max(z_b.get('location_norm', 0.0), z_b.get('location_max', 0.0)) > thr:
            dev_b.append('location')
        if max(
            z_b.get('variance_frob', 0.0),
            z_b.get('variance_max', 0.0),
            z_b.get('variance_element_peak', 0.0),
        ) > thr:
            dev_b.append('variance')
        if max(
            z_b.get('coupling_fisher_frob', 0.0),
            z_b.get('coupling_fisher_max', 0.0),
            z_b.get('coupling_pair_peak', 0.0),
        ) > thr:
            dev_b.append('coupling')
        if self.enable_temporal_lag1 and max(
            z_b.get('temporal_roughness_frob', 0.0),
            z_b.get('temporal_roughness_peak', 0.0),
            z_b.get('temporal_lag1_asym_peak', 0.0),
        ) > thr:
            dev_b.append('temporal')

        if hijack:
            reasons.append(
                f'regime-hijack safeguard active: MAP regimes {reg_counts} vs '
                f'covariance-matched regime {k_cov}'
            )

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
            path_a_raw=p_a_raw,
            path_a_z=z_a,
            path_b_raw=p_b_raw,
            path_b_z=z_b,
            deviated_components_a=dev_a,
            deviated_components_b=dev_b,
            sensor_location_z=z_loc_vec,
            sensor_variance_z=z_var_vec,
            pair_covariance_z=z_cov_mat,
            pair_correlation_z=z_fish_mat,
            sensor_temporal_z=z_temp_b_vec,
            pair_lag1_asymmetry_z=z_skew1_mat,
            top_location_sensors=top_loc,
            top_variance_sensors=top_var,
            top_coupling_pairs=top_pairs,
            top_temporal_sensors=top_temp_sensors,
            top_temporal_pairs=top_temp_pairs,
            common_mode_energy_ratio=raw['cm_ratio'],
            regime_counts=reg_counts,
            covariance_matched_regime=k_cov,
            regime_hijack_detected=hijack,
            is_mixed_regime_window=mixed,
            reasons=reasons,
            reference_n=self._n_ref,
            window_n=win_n,
        )
