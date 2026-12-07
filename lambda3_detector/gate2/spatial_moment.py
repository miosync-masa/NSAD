"""Spatial & 1-Lag Second-Moment Diagnosis (Cycle 5 / v5 — Causal Regime Ring Buffer & Multi-Scale).

Capabilities across Cycles 1–5 (`v4` modes preserved intact):
  * **4 Orthogonal Diagnostic Channels (Never Collapsed to a Scalar)**:
      1. `location`  — 1st spatial moment shift (+ common-mode energy ratio)
      2. `variance`  — 0-lag per-sensor marginal log-variance departure
      3. `coupling`  — 0-lag cross-sensor correlation structure (Path A ZCA whitened
                       vs Path B scale-invariant Fisher-z physical sensor pairs)
      4. `temporal`  — 1-lag variance-decoupled von Neumann roughness `E[(dX)^2]/Var(X)`
                       + directional lag-1 skew Fisher-z lead-lag asymmetry
  * **High-Dimensional & Multi-Regime Estimators (`estimator_mode`)**:
      - `'A_fixed'` (alias `'fixed'`): Fixed window `W`, sample covariance/correlation.
      - `'B_shrinkage'`: Closed-form O(W*d + d^2) Ledoit-Wolf / Schafer-Strimmer
        analytical linear shrinkage toward identity (matched reference shrinkage).
      - `'C_adaptive_window'`: Adaptive contiguous window `W_eff = max(base_window, 2 * d)`.
      - `'D_multiresolution'`: Dual contiguous window — short window `W_short` for acute
        O(d) channels + long contiguous window `W_long = max(64, 2 * d)` for `coupling`.
      - `'E_regime_ring_multiresolution'` (Cycle 5 / v5): Two-tier causal regime-conditioned
        ring buffer (`CausalRegimeRingBuffer`). Eliminates `transition_mixed` multi-regime
        covariance mixing in short-dwell plants without future lookahead, avoids splice
        lag jumps via exact adjacency mask `t_{i+1} - t_i == 1`, prevents acute-burst
        dilution (`W_short` active-first window), and prevents post-fault afterglow
        poisoning via settled clean-background prefixing.
  * **Multi-Reference Disagreement Ledger (`RegimeDisagreement`)**:
      Independently retains `gmm_regime`, `cov_regime`, `prev_stable_regime`, and
      per-regime deviation profiles without overwriting raw GMM deviations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .direct_structural import CONSISTENT, DEVIATION, HOLD, UNCOMPUTABLE

_EPS = 1e-9
_RHO_CLIP = 0.995

ESTIMATOR_MODES = (
    'fixed',
    'A_fixed',
    'B_shrinkage',
    'C_adaptive_window',
    'D_multiresolution',
    'E_regime_ring_multiresolution',
)


def _normalize_estimator_mode(mode: str) -> str:
    if mode == 'fixed':
        return 'A_fixed'
    if mode not in ESTIMATOR_MODES:
        raise ValueError(f'unknown estimator_mode {mode!r}; expected one of {ESTIMATOR_MODES}')
    return mode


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


def _ledoit_wolf_cov_isotropic(Y_c: np.ndarray) -> Tuple[np.ndarray, float]:
    """Exact O(W*d + d^2) Ledoit-Wolf shrinkage of centered `(W, d)` data toward `mu * I_d`."""
    W, d = Y_c.shape
    S_unbiased = (Y_c.T @ Y_c) / float(max(W - 1, 1))
    S_n = (Y_c.T @ Y_c) / float(W)
    mu = float(np.trace(S_n)) / float(d)
    target_n = mu * np.eye(d, dtype=np.float64)
    delta2 = float(np.sum((S_n - target_n) ** 2))
    if delta2 <= 1e-18:
        return S_unbiased, 0.0
    row_norm2 = np.sum(Y_c * Y_c, axis=1)
    s_frob2 = float(np.sum(S_n * S_n))
    b2_raw = (float(np.mean(row_norm2 * row_norm2)) - s_frob2) / float(W)
    b2 = min(delta2, max(0.0, b2_raw))
    alpha = float(np.clip(b2 / delta2, 0.0, 1.0))
    mu_unb = float(np.trace(S_unbiased)) / float(d)
    S_shrunk = (1.0 - alpha) * S_unbiased + alpha * mu_unb * np.eye(d, dtype=np.float64)
    return S_shrunk, alpha


def _schafer_strimmer_corr_shrinkage(
    V_c: np.ndarray, raw_diag_V: np.ndarray, corr_hat: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Exact O(W*d + d^2) analytical linear shrinkage of off-diagonal correlations toward `I_d`."""
    W, d = V_c.shape
    active = raw_diag_V > 1e-9
    if int(active.sum()) < 2:
        return corr_hat, 0.0
    Z = np.zeros_like(V_c)
    # Standardize active columns by 1/sqrt(W) norm so (Z.T @ Z) has unit diagonal
    col_ss = np.sum(V_c[:, active] ** 2, axis=0)
    Z[:, active] = V_c[:, active] / np.sqrt(np.maximum(col_ss / float(W), _EPS))
    R_n = (Z.T @ Z) / float(W)
    off_mask = ~np.eye(d, dtype=bool)
    delta2 = float(np.sum(R_n[off_mask] ** 2))
    if delta2 <= 1e-18:
        return corr_hat, 0.0
    row_s2 = np.sum(Z * Z, axis=1)
    row_s4 = np.sum((Z * Z) ** 2, axis=1)
    # Exact off-diagonal sum_{i!=j} (z_{ti} z_{tj})^2 = (sum_i z_{ti}^2)^2 - sum_i z_{ti}^4
    mean_off_prod2 = float(np.mean(row_s2 * row_s2 - row_s4))
    b2_raw = (mean_off_prod2 - delta2) / float(W)
    b2 = min(delta2, max(0.0, b2_raw))
    alpha = float(np.clip(b2 / delta2, 0.0, 1.0))
    corr_shrunk = (1.0 - alpha) * corr_hat + alpha * np.eye(d, dtype=np.float64)
    return corr_shrunk, alpha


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
class RegimeDisagreement:
    """Multi-reference ledger preserving GMM, covariance, and prior-stable views intact."""

    gmm_regime: int = 0
    cov_regime: int = 0
    prev_stable_regime: Optional[int] = None
    active_reference_source: str = 'gmm_assigned'
    has_disagreement: bool = False
    disagreement_type: str = 'none'
    any_single_regime_consistent: bool = True
    gmm_uncorrected_deviated_a: List[str] = field(default_factory=list)
    gmm_uncorrected_deviated_b: List[str] = field(default_factory=list)
    gmm_uncorrected_path_b_z: Dict[str, float] = field(default_factory=dict)
    per_regime_deviations: Dict[int, Dict[str, object]] = field(default_factory=dict)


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
    regime_disagreement: Optional[RegimeDisagreement] = None

    estimator_mode: str = 'A_fixed'
    shrinkage_alpha_a: float = 0.0
    shrinkage_alpha_b: float = 0.0
    coupling_window_n: int = 0
    ring_buffer_used: bool = False
    ring_target_regime: Optional[int] = None
    ring_active_frames_n: int = 0
    ring_background_frames_n: int = 0
    ring_adjacent_lag1_pairs: int = 0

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
    use_shrinkage: bool = False,
    frame_indices: Optional[np.ndarray] = None,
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
    if len(uniq_k) > 1:
        U_c = np.empty_like(U)
        for k, cnt in zip(uniq_k, counts):
            mk = k_seq == k
            U_c[mk] = (U[mk] - U[mk].mean(axis=0)) if cnt >= 3 else (U[mk] - u_mean)
    else:
        U_c = U - u_mean
    dof = float(max(W - int(np.sum(counts >= 3)), 1))
    C_A_unshrunk = (U_c.T @ U_c) / dof
    raw_diag_A = np.diag(C_A_unshrunk)
    if np.all(raw_diag_A <= 1e-15):
        return None

    if use_shrinkage:
        C_A, alpha_a = _ledoit_wolf_cov_isotropic(U_c)
    else:
        C_A, alpha_a = C_A_unshrunk, 0.0

    diag_A = np.diag(C_A)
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

    if len(uniq_k) > 1:
        V_c = np.empty_like(V)
        for k, cnt in zip(uniq_k, counts):
            mk = k_seq == k
            V_c[mk] = (V[mk] - V[mk].mean(axis=0)) if cnt >= 3 else (V[mk] - v_mean)
    else:
        V_c = V - v_mean
    R_hat = (V_c.T @ V_c) / dof
    raw_diag_V = np.diag(R_hat)
    diag_hat = np.maximum(raw_diag_V, _EPS)
    diag_ref = np.maximum(np.diag(R_bar), _EPS)
    var_log_diff = np.log(diag_hat / diag_ref)

    delta_cov = R_hat - R_bar
    sd_hat = np.sqrt(diag_hat)
    sd_ref = np.sqrt(diag_ref)
    corr_hat_raw = R_hat / np.outer(sd_hat, sd_hat)
    corr_ref_raw = R_bar / np.outer(sd_ref, sd_ref)

    if use_shrinkage:
        corr_hat, alpha_b = _schafer_strimmer_corr_shrinkage(V_c, raw_diag_V, corr_hat_raw)
        # Matched reference shrinkage toward I_d keeps every normal regime unbiased!
        corr_ref = (1.0 - alpha_b) * corr_ref_raw + alpha_b * np.eye(d, dtype=np.float64)
    else:
        corr_hat, alpha_b = corr_hat_raw, 0.0
        corr_ref = corr_ref_raw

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

    # 1-lag / first-difference spatial dynamics (splice-safe when `frame_indices` is given)
    same_reg = k_seq[1:] == k_seq[:-1]
    if frame_indices is not None:
        f_idx = np.asarray(frame_indices, dtype=np.int64)
        if f_idx.shape == (W,):
            same_reg = same_reg & ((f_idx[1:] - f_idx[:-1]) == 1)
    n_adj = int(np.sum(same_reg))
    if n_adj >= 3:
        dU = U_c[1:][same_reg] - U_c[:-1][same_reg]
        active_a = raw_diag_A > 1e-6
        eta_a = np.where(
            active_a, np.mean(dU * dU, axis=0) / np.maximum(raw_diag_A, 1e-6), 1.0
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
        active_pair = np.outer(active_b, active_b)
        C1 = np.where(active_pair, C1, 0.0)
        if use_shrinkage and alpha_b > 0.0:
            C1 = (1.0 - alpha_b) * C1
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
        'alpha_a': float(alpha_a),
        'alpha_b': float(alpha_b),
        'n_adjacent_lag1_pairs': n_adj,
    }


def _synthesize_long_windows(
    windows: Sequence[np.ndarray],
    regimes: Optional[Sequence[np.ndarray]],
    moments: RegimeMoments,
    target_w: int,
    max_out: int = 200,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Build homogeneous or contiguous `target_w` reference windows from shorter ones."""
    valid_w: List[np.ndarray] = []
    valid_r: List[np.ndarray] = []
    for idx, w in enumerate(windows):
        arr = np.asarray(w, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] >= 4 and np.all(np.isfinite(arr)):
            valid_w.append(arr)
            if regimes is not None and idx < len(regimes) and regimes[idx] is not None:
                valid_r.append(np.asarray(regimes[idx], dtype=np.int32))
            else:
                valid_r.append(moments.assign_regimes(arr))
    if not valid_w:
        return [], []
    X_cat = np.vstack(valid_w)
    r_cat = np.concatenate(valid_r)
    if len(X_cat) < target_w:
        return valid_w, valid_r

    out_w: List[np.ndarray] = []
    out_r: List[np.ndarray] = []
    # Prefer homogeneous-regime windows first so reference coupling isn't transition-mixed
    stride = max(target_w // 2, len(X_cat) // max_out, 1)
    for s in range(0, len(X_cat) - target_w + 1, stride):
        rw = r_cat[s : s + target_w]
        if len(np.unique(rw)) == 1:
            out_w.append(X_cat[s : s + target_w])
            out_r.append(rw)
            if len(out_w) >= max_out:
                break
    # Fallback to contiguous slices if multi-regime transitions were very frequent
    if len(out_w) < 30:
        out_w, out_r = [], []
        stride2 = max(target_w // 2, (len(X_cat) - target_w) // max(max_out, 1), 1)
        for s in range(0, len(X_cat) - target_w + 1, stride2):
            out_w.append(X_cat[s : s + target_w])
            out_r.append(r_cat[s : s + target_w])
            if len(out_w) >= max_out:
                break
    return out_w, out_r


@dataclass
class CausalRegimeRingQuery:
    """Result of a strictly causal two-tier regime ring-buffer query at `eval_t`."""

    target_regime: int
    short_window: np.ndarray
    short_regimes: np.ndarray
    short_indices: np.ndarray
    long_window: np.ndarray
    long_regimes: np.ndarray
    long_indices: np.ndarray
    n_active_frames: int
    n_background_frames: int
    used_ring_buffer: bool


def _compute_regime_run_ages(regimes: np.ndarray, saddle_frames: int) -> np.ndarray:
    """Causal consecutive run age per frame (`run_age[0] = saddle_frames`)."""
    n = len(regimes)
    ages = np.zeros(n, dtype=np.int32)
    if n == 0:
        return ages
    ages[0] = max(saddle_frames, 0)
    age = ages[0]
    for t in range(1, n):
        if regimes[t] == regimes[t - 1]:
            age += 1
        else:
            age = 0
        ages[t] = age
    return ages


class CausalRegimeRingBuffer:
    """Strictly causal O(d)-update two-tier per-regime FIFO ring buffer (`v5`).

    Maintains per-regime circular histories of:
      1. Settled clean background frames (`_clean_times[k]`, `_clean_frames[k]`) —
         excludes boundary transition-chord saddle frames and flagged episode bursts,
         preventing post-fault afterglow poisoning.
      2. Settled all-frame history (`_settled_times[k]`, `_settled_frames[k]`) and
         unconditional raw regime history (`_raw_times[k]`, `_raw_frames[k]`) so active
         anomalous visits are always observed at full power without starvation.
    """

    def __init__(
        self,
        n_regimes: int,
        n_features: int,
        short_capacity: int = 32,
        long_capacity: Optional[int] = None,
        saddle_frames: int = 2,
    ) -> None:
        if n_regimes < 1 or n_features < 2:
            raise ValueError('n_regimes >= 1 and n_features >= 2 required')
        self.n_regimes = int(n_regimes)
        self.n_features = int(n_features)
        self.short_capacity = int(short_capacity)
        self.long_capacity = int(
            long_capacity if long_capacity is not None else max(64, 2 * n_features)
        )
        self.saddle_frames = max(0, int(saddle_frames))
        self._buf_limit = max(2 * self.long_capacity + self.short_capacity, 128)
        self.reset()

    def reset(self) -> None:
        self._prev_regime: Optional[int] = None
        self._run_age: int = 0
        self._last_t: int = -1
        self._clean_frames: Dict[int, List[np.ndarray]] = {
            k: [] for k in range(self.n_regimes)
        }
        self._clean_times: Dict[int, List[int]] = {k: [] for k in range(self.n_regimes)}
        self._settled_frames: Dict[int, List[np.ndarray]] = {
            k: [] for k in range(self.n_regimes)
        }
        self._settled_times: Dict[int, List[int]] = {k: [] for k in range(self.n_regimes)}
        self._raw_frames: Dict[int, List[np.ndarray]] = {
            k: [] for k in range(self.n_regimes)
        }
        self._raw_times: Dict[int, List[int]] = {k: [] for k in range(self.n_regimes)}

    def update(
        self,
        t: int,
        x_t: np.ndarray,
        regime: int,
        is_clean_background: bool = True,
    ) -> None:
        """Ingest one causal frame `(t, x_t, regime)` in O(d) time."""
        ti = int(t)
        if ti <= self._last_t:
            raise ValueError(f'timestamps must increase strictly ({ti} <= {self._last_t})')
        k = int(regime)
        arr = np.asarray(x_t, dtype=np.float64)
        if self._prev_regime is None:
            self._run_age = self.saddle_frames
        elif k == self._prev_regime and ti == self._last_t + 1:
            self._run_age += 1
        else:
            self._run_age = 0
        self._prev_regime = k
        self._last_t = ti

        lim = self._buf_limit
        rf, rt = self._raw_frames[k], self._raw_times[k]
        rf.append(arr)
        rt.append(ti)
        if len(rt) > lim:
            del rf[0]
            del rt[0]

        if self._run_age >= self.saddle_frames:
            sf, st = self._settled_frames[k], self._settled_times[k]
            sf.append(arr)
            st.append(ti)
            if len(st) > lim:
                del sf[0]
                del st[0]
            if is_clean_background:
                cf, ct = self._clean_frames[k], self._clean_times[k]
                cf.append(arr)
                ct.append(ti)
                if len(ct) > lim:
                    del cf[0]
                    del ct[0]

    def query(
        self,
        target_regime: int,
        eval_t: Optional[int] = None,
        episode_start: Optional[int] = None,
        moments: Optional[RegimeMoments] = None,
    ) -> Optional[CausalRegimeRingQuery]:
        """Assemble causal `w_short` and `w_long` pure-regime windows at `<= eval_t`."""
        k = int(target_regime)
        t_cap = self._last_t if eval_t is None else int(eval_t)
        if k not in self._raw_times or not self._raw_times[k]:
            return None

        w_s, w_l = self.short_capacity, self.long_capacity
        ep_s = (t_cap - w_s + 1) if episode_start is None else int(episode_start)

        st_arr = np.asarray(self._settled_times[k], dtype=np.int64)
        rt_arr = np.asarray(self._raw_times[k], dtype=np.int64)
        ct_arr = np.asarray(self._clean_times[k], dtype=np.int64)

        act_mask_s = (st_arr >= ep_s) & (st_arr <= t_cap)
        if int(act_mask_s.sum()) >= 4:
            act_pos = np.flatnonzero(act_mask_s)
            act_times = st_arr[act_pos]
            act_X = np.stack([self._settled_frames[k][i] for i in act_pos], axis=0)
        else:
            act_mask_r = (rt_arr >= ep_s) & (rt_arr <= t_cap)
            act_pos = np.flatnonzero(act_mask_r)
            act_times = rt_arr[act_pos]
            act_X = (
                np.stack([self._raw_frames[k][i] for i in act_pos], axis=0)
                if act_pos.size > 0
                else np.empty((0, self.n_features), dtype=np.float64)
            )

        bg_pos_c = np.flatnonzero(ct_arr < ep_s)
        bg_times_list = [int(ct_arr[i]) for i in bg_pos_c[-w_l:]]
        bg_frames_map: Dict[int, np.ndarray] = {
            int(ct_arr[i]): self._clean_frames[k][i] for i in bg_pos_c[-w_l:]
        }
        if len(bg_times_list) + len(act_times) < w_l:
            need = w_l - (len(bg_times_list) + len(act_times))
            st_pre = np.flatnonzero(st_arr < ep_s)
            extra_t = [
                int(st_arr[i]) for i in st_pre if int(st_arr[i]) not in bg_frames_map
            ][-need:]
            for idx_i in st_pre:
                ti_val = int(st_arr[idx_i])
                if ti_val in extra_t and ti_val not in bg_frames_map:
                    bg_frames_map[ti_val] = self._settled_frames[k][idx_i]
            bg_times_list = sorted(bg_frames_map.keys())[-w_l:]

        if len(bg_times_list) + len(act_times) < 8:
            # Final fallback to raw regime frames <= t_cap if regime visits were ultra-short
            r_pos = np.flatnonzero(rt_arr <= t_cap)[-w_l:]
            if r_pos.size < 8:
                return None
            X_all = np.stack([self._raw_frames[k][i] for i in r_pos], axis=0)
            t_all = rt_arr[r_pos]
            X_s = X_all[-w_s:]
            t_s = t_all[-w_s:]
            return CausalRegimeRingQuery(
                target_regime=k,
                short_window=X_s,
                short_regimes=np.full(len(X_s), k, dtype=np.int32),
                short_indices=t_s,
                long_window=X_all,
                long_regimes=np.full(len(X_all), k, dtype=np.int32),
                long_indices=t_all,
                n_active_frames=int(len(act_times)),
                n_background_frames=max(0, len(X_all) - len(act_times)),
                used_ring_buffer=True,
            )

        bg_times = np.asarray(bg_times_list, dtype=np.int64)
        bg_X = (
            np.stack([bg_frames_map[int(ti)] for ti in bg_times], axis=0)
            if bg_times.size > 0
            else np.empty((0, self.n_features), dtype=np.float64)
        )

        # Anti-blurring guard for active covariance hijack/mutation
        disallow_short_pad = False
        if (
            moments is not None
            and moments.n_regimes > 1
            and len(act_X) >= 12
            and moments.match_covariance_regime(act_X[-w_s:]) != k
        ):
            disallow_short_pad = True

        act_s_X = act_X[-w_s:]
        act_s_t = act_times[-w_s:]
        if disallow_short_pad or len(act_s_X) >= w_s or len(bg_X) == 0:
            X_s = act_s_X if len(act_s_X) >= 8 else np.vstack([bg_X[-(8 - len(act_s_X)) :], act_s_X])
            t_s = (
                act_s_t
                if len(act_s_t) >= 8
                else np.concatenate([bg_times[-(8 - len(act_s_t)) :], act_s_t])
            )
        else:
            pad_s = w_s - len(act_s_X)
            X_s = np.vstack([bg_X[-pad_s:], act_s_X])
            t_s = np.concatenate([bg_times[-pad_s:], act_s_t])

        act_l_X = act_X[-w_l:]
        act_l_t = act_times[-w_l:]
        if disallow_short_pad and len(act_l_X) >= 16:
            X_l = act_l_X
            t_l = act_l_t
            n_bg_used = 0
        elif len(act_l_X) >= w_l or len(bg_X) == 0:
            X_l = act_l_X
            t_l = act_l_t
            n_bg_used = 0
        else:
            pad_l = w_l - len(act_l_X)
            bg_used_X = bg_X[-pad_l:]
            bg_used_t = bg_times[-pad_l:]
            X_l = np.vstack([bg_used_X, act_l_X])
            t_l = np.concatenate([bg_used_t, act_l_t])
            n_bg_used = int(len(bg_used_t))

        return CausalRegimeRingQuery(
            target_regime=k,
            short_window=X_s,
            short_regimes=np.full(len(X_s), k, dtype=np.int32),
            short_indices=t_s,
            long_window=X_l,
            long_regimes=np.full(len(X_l), k, dtype=np.int32),
            long_indices=t_l,
            n_active_frames=int(len(act_l_t)),
            n_background_frames=n_bg_used,
            used_ring_buffer=True,
        )


class CausalRegimeStreamIndex:
    """O(1)-lookup causal index equivalent to streaming `CausalRegimeRingBuffer` up to `eval_t`."""

    def __init__(
        self,
        X: np.ndarray,
        regimes: np.ndarray,
        n_regimes: int,
        short_capacity: int = 32,
        long_capacity: Optional[int] = None,
        clean_background_mask: Optional[np.ndarray] = None,
        saddle_frames: int = 2,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        self.regimes = np.asarray(regimes, dtype=np.int32)
        n, d = self.X.shape
        self.n_regimes = int(n_regimes)
        self.n_features = int(d)
        self.short_capacity = int(short_capacity)
        self.long_capacity = int(long_capacity if long_capacity is not None else max(64, 2 * d))
        self.saddle_frames = max(0, int(saddle_frames))

        ages = _compute_regime_run_ages(self.regimes, self.saddle_frames)
        settled_mask = ages >= self.saddle_frames
        clean_mask = (
            np.ones(n, dtype=bool)
            if clean_background_mask is None
            else np.asarray(clean_background_mask, dtype=bool)
        )

        self._raw_idx: Dict[int, np.ndarray] = {}
        self._settled_idx: Dict[int, np.ndarray] = {}
        self._clean_idx: Dict[int, np.ndarray] = {}
        for k in range(self.n_regimes):
            mk = self.regimes == k
            self._raw_idx[k] = np.flatnonzero(mk).astype(np.int64)
            self._settled_idx[k] = np.flatnonzero(mk & settled_mask).astype(np.int64)
            self._clean_idx[k] = np.flatnonzero(mk & settled_mask & clean_mask).astype(np.int64)

    def query_at(
        self,
        target_regime: int,
        eval_t: int,
        episode_start: Optional[int] = None,
        moments: Optional[RegimeMoments] = None,
    ) -> Optional[CausalRegimeRingQuery]:
        """Exact O(log N + M*d) causal equivalent of `CausalRegimeRingBuffer.query` at `eval_t`."""
        k = int(target_regime)
        t_cap = min(int(eval_t), len(self.X) - 1)
        if k not in self._raw_idx or self._raw_idx[k].size == 0 or t_cap < 0:
            return None

        w_s, w_l = self.short_capacity, self.long_capacity
        ep_s = (t_cap - w_s + 1) if episode_start is None else int(episode_start)

        st_arr = self._settled_idx[k]
        rt_arr = self._raw_idx[k]
        ct_arr = self._clean_idx[k]

        s_lo = int(np.searchsorted(st_arr, ep_s, side='left'))
        s_hi = int(np.searchsorted(st_arr, t_cap, side='right'))
        if s_hi - s_lo >= 4:
            act_times = st_arr[s_lo:s_hi]
        else:
            r_lo = int(np.searchsorted(rt_arr, ep_s, side='left'))
            r_hi = int(np.searchsorted(rt_arr, t_cap, side='right'))
            act_times = rt_arr[r_lo:r_hi]

        c_hi = int(np.searchsorted(ct_arr, ep_s, side='left'))
        bg_c = ct_arr[max(0, c_hi - w_l) : c_hi]
        if len(bg_c) + len(act_times) < w_l:
            need = w_l - (len(bg_c) + len(act_times))
            st_pre_hi = int(np.searchsorted(st_arr, ep_s, side='left'))
            st_cand = st_arr[max(0, st_pre_hi - 2 * w_l) : st_pre_hi]
            bg_set = set(int(v) for v in bg_c)
            extra = [int(v) for v in st_cand if int(v) not in bg_set][-need:]
            bg_times = np.asarray(sorted(list(bg_set) + extra)[-w_l:], dtype=np.int64)
        else:
            bg_times = bg_c

        if len(bg_times) + len(act_times) < 8:
            r_cap_hi = int(np.searchsorted(rt_arr, t_cap, side='right'))
            t_all = rt_arr[max(0, r_cap_hi - w_l) : r_cap_hi]
            if t_all.size < 8:
                return None
            X_all = self.X[t_all]
            t_s = t_all[-w_s:]
            X_s = self.X[t_s]
            return CausalRegimeRingQuery(
                target_regime=k,
                short_window=X_s,
                short_regimes=np.full(len(X_s), k, dtype=np.int32),
                short_indices=t_s,
                long_window=X_all,
                long_regimes=np.full(len(X_all), k, dtype=np.int32),
                long_indices=t_all,
                n_active_frames=int(len(act_times)),
                n_background_frames=max(0, len(X_all) - len(act_times)),
                used_ring_buffer=True,
            )

        act_X = self.X[act_times] if act_times.size > 0 else np.empty((0, self.n_features))
        bg_X = self.X[bg_times] if bg_times.size > 0 else np.empty((0, self.n_features))

        disallow_short_pad = False
        if (
            moments is not None
            and moments.n_regimes > 1
            and len(act_X) >= 12
            and moments.match_covariance_regime(act_X[-w_s:]) != k
        ):
            disallow_short_pad = True

        act_s_t = act_times[-w_s:]
        act_s_X = self.X[act_s_t] if act_s_t.size > 0 else np.empty((0, self.n_features))
        if disallow_short_pad or len(act_s_t) >= w_s or len(bg_times) == 0:
            if len(act_s_t) >= 8 or len(bg_times) == 0:
                t_s, X_s = act_s_t, act_s_X
            else:
                need_s = 8 - len(act_s_t)
                t_s = np.concatenate([bg_times[-need_s:], act_s_t])
                X_s = self.X[t_s]
        else:
            pad_s = w_s - len(act_s_t)
            t_s = np.concatenate([bg_times[-pad_s:], act_s_t])
            X_s = self.X[t_s]

        act_l_t = act_times[-w_l:]
        if disallow_short_pad and len(act_l_t) >= 16:
            t_l = act_l_t
            n_bg_used = 0
        elif len(act_l_t) >= w_l or len(bg_times) == 0:
            t_l = act_l_t
            n_bg_used = 0
        else:
            pad_l = w_l - len(act_l_t)
            bg_used_t = bg_times[-pad_l:]
            t_l = np.concatenate([bg_used_t, act_l_t])
            n_bg_used = int(len(bg_used_t))
        X_l = self.X[t_l]

        return CausalRegimeRingQuery(
            target_regime=k,
            short_window=X_s,
            short_regimes=np.full(len(X_s), k, dtype=np.int32),
            short_indices=t_s,
            long_window=X_l,
            long_regimes=np.full(len(X_l), k, dtype=np.int32),
            long_indices=t_l,
            n_active_frames=int(len(act_l_t)),
            n_background_frames=n_bg_used,
            used_ring_buffer=True,
        )


def _synthesize_regime_ring_snapshots(
    windows: Sequence[np.ndarray],
    regimes: Optional[Sequence[np.ndarray]],
    moments: RegimeMoments,
    w_short: int,
    w_long: int,
    saddle_frames: int = 2,
    max_out: int = 200,
) -> Tuple[
    List[np.ndarray],
    List[np.ndarray],
    List[np.ndarray],
    List[np.ndarray],
    List[np.ndarray],
    List[np.ndarray],
]:
    """Extract causal per-regime short & long ring snapshots (with splice-safe indices) from train."""
    valid_w: List[np.ndarray] = []
    valid_r: List[np.ndarray] = []
    offset = 0
    time_blocks: List[np.ndarray] = []
    for idx, w in enumerate(windows):
        arr = np.asarray(w, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] >= 4 and np.all(np.isfinite(arr)):
            valid_w.append(arr)
            if regimes is not None and idx < len(regimes) and regimes[idx] is not None:
                valid_r.append(np.asarray(regimes[idx], dtype=np.int32))
            else:
                valid_r.append(moments.assign_regimes(arr))
            # Leave a 2-step timestamp gap between disjoint windows if not full stream
            time_blocks.append(np.arange(offset, offset + len(arr), dtype=np.int64))
            offset += len(arr) + 2

    if not valid_w:
        return [], [], [], [], [], []

    X_cat = np.vstack(valid_w)
    r_cat = np.concatenate(valid_r)
    t_cat = np.concatenate(time_blocks)

    ring = CausalRegimeRingBuffer(
        n_regimes=moments.n_regimes,
        n_features=moments.n_features,
        short_capacity=w_short,
        long_capacity=w_long,
        saddle_frames=saddle_frames,
    )
    short_ws: List[np.ndarray] = []
    short_rs: List[np.ndarray] = []
    short_ts: List[np.ndarray] = []
    long_ws: List[np.ndarray] = []
    long_rs: List[np.ndarray] = []
    long_ts: List[np.ndarray] = []

    stride = max(w_short // 2, len(X_cat) // max(max_out, 1), 1)
    next_sample = w_short - 1
    for i in range(len(X_cat)):
        ring.update(int(t_cat[i]), X_cat[i], int(r_cat[i]), is_clean_background=True)
        if i >= next_sample:
            k_cur = int(r_cat[i])
            q = ring.query(k_cur, eval_t=int(t_cat[i]))
            if q is not None and len(q.short_window) >= max(16, w_short // 2):
                short_ws.append(q.short_window)
                short_rs.append(q.short_regimes)
                short_ts.append(q.short_indices)
                if len(q.long_window) >= max(w_short, w_long // 2):
                    long_ws.append(q.long_window)
                    long_rs.append(q.long_regimes)
                    long_ts.append(q.long_indices)
                next_sample = i + stride
                if len(short_ws) >= max_out:
                    break

    return short_ws, short_rs, short_ts, long_ws, long_rs, long_ts


@dataclass
class SpatialMomentDiagnosis:
    """Empirical reference-calibrated Dual-Path Spatial & 1-Lag Diagnostic (`v4`)."""

    moments: Optional[RegimeMoments] = None
    min_reference_windows: int = 30
    z_threshold: float = 4.0
    reg_lambda: float = 1e-3
    top_k: int = 3
    enable_temporal_lag1: bool = True
    estimator_mode: str = 'A_fixed'
    base_window_size: int = 32
    long_window_size: Optional[int] = None
    ring_saddle_frames: int = 2

    _n_ref: int = 0
    _effective_window_size: int = 32
    _long_coupling_diag: Optional['SpatialMomentDiagnosis'] = field(default=None, repr=False)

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

    def __post_init__(self) -> None:
        self.estimator_mode = _normalize_estimator_mode(self.estimator_mode)

    @property
    def _use_shrinkage(self) -> bool:
        return self.estimator_mode in (
            'B_shrinkage',
            'D_multiresolution',
            'E_regime_ring_multiresolution',
        )

    def recommended_window_sizes(self, d: int) -> Tuple[int, int]:
        """Return `(short_or_primary_W, long_coupling_W)` for feature dimension `d`."""
        if self.estimator_mode == 'C_adaptive_window':
            w = max(self.base_window_size, 2 * d)
            return w, w
        if self.estimator_mode in ('D_multiresolution', 'E_regime_ring_multiresolution'):
            w_s = self.base_window_size
            w_l = self.long_window_size if self.long_window_size is not None else max(64, 2 * d)
            return w_s, w_l
        return self.base_window_size, self.base_window_size

    def fit(
        self,
        reference_windows: Sequence[np.ndarray],
        reference_regimes: Optional[Sequence[np.ndarray]] = None,
        long_reference_windows: Optional[Sequence[np.ndarray]] = None,
        long_reference_regimes: Optional[Sequence[np.ndarray]] = None,
        reference_indices: Optional[Sequence[np.ndarray]] = None,
        long_reference_indices: Optional[Sequence[np.ndarray]] = None,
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
        if not valid_ws:
            self._n_ref = 0
            return self

        d = int(valid_ws[0].shape[1])
        if self.moments is None:
            self.moments = RegimeMoments.from_reference_windows(
                valid_ws, reg_lambda=self.reg_lambda
            )

        w_primary, w_long = self.recommended_window_sizes(d)
        self._effective_window_size = w_primary

        cal_ws: Sequence[np.ndarray] = reference_windows
        cal_rs: Optional[Sequence[np.ndarray]] = reference_regimes
        cal_ts: Optional[Sequence[np.ndarray]] = reference_indices
        ring_long_ws: Optional[List[np.ndarray]] = None
        ring_long_rs: Optional[List[np.ndarray]] = None
        ring_long_ts: Optional[List[np.ndarray]] = None

        if (
            self.estimator_mode == 'C_adaptive_window'
            and int(np.median([w.shape[0] for w in valid_ws])) < w_primary
        ):
            syn_w, syn_r = _synthesize_long_windows(
                reference_windows, reference_regimes, self.moments, w_primary
            )
            if len(syn_w) >= self.min_reference_windows:
                cal_ws, cal_rs = syn_w, syn_r
        elif self.estimator_mode == 'E_regime_ring_multiresolution':
            if reference_indices is None:
                sw, sr, st, lw_syn, lr_syn, lt_syn = _synthesize_regime_ring_snapshots(
                    reference_windows,
                    reference_regimes,
                    self.moments,
                    w_short=w_primary,
                    w_long=w_long,
                    saddle_frames=self.ring_saddle_frames,
                )
                if len(sw) >= self.min_reference_windows:
                    cal_ws, cal_rs, cal_ts = sw, sr, st
                if len(lw_syn) >= self.min_reference_windows:
                    ring_long_ws, ring_long_rs, ring_long_ts = lw_syn, lr_syn, lt_syn

        rows = []
        for idx, w in enumerate(cal_ws):
            arr = np.asarray(w, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] != d or not np.all(np.isfinite(arr)):
                continue
            k_seq = (
                self.moments.assign_regimes(arr)
                if (cal_rs is None or idx >= len(cal_rs) or cal_rs[idx] is None)
                else np.asarray(cal_rs[idx], dtype=np.int32)
            )
            if k_seq.shape != (arr.shape[0],):
                continue
            f_idx = (
                None
                if (cal_ts is None or idx >= len(cal_ts) or cal_ts[idx] is None)
                else np.asarray(cal_ts[idx], dtype=np.int64)
            )
            raw = _raw_for_regime_seq(
                arr,
                self.moments,
                k_seq,
                use_shrinkage=self._use_shrinkage,
                frame_indices=f_idx,
            )
            if raw is not None:
                rows.append(raw)

        self._n_ref = len(rows)
        if not rows:
            return self

        W_med = float(np.median([np.asarray(w).shape[0] for w in cal_ws if np.asarray(w).ndim == 2]))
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

        ref_var_z = np.abs((vars_arr - self._var_loc) / self._var_scale)
        self._peak_var_loc, self._peak_var_scale = _robust_loc_scale(
            ref_var_z.max(axis=1), min_scale=0.05
        )

        iu, ju = np.triu_indices(d, k=1)
        ref_pair_z = np.abs(
            (fish_arr[:, iu, ju] - self._fisher_loc[iu, ju]) / self._fisher_scale[iu, ju]
        )
        self._peak_pair_loc, self._peak_pair_scale = _robust_loc_scale(
            ref_pair_z.max(axis=1), min_scale=0.05
        )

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

        # Modes D (`D_multiresolution`) and E (`E_regime_ring_multiresolution`):
        # calibrate long-window shrunk coupling model (homogeneous ring-pure in Mode E!)
        if self.estimator_mode in ('D_multiresolution', 'E_regime_ring_multiresolution'):
            lw_idx: Optional[Sequence[np.ndarray]] = long_reference_indices
            if long_reference_windows is not None:
                lw = list(long_reference_windows)
                lr = list(long_reference_regimes) if long_reference_regimes is not None else None
            elif self.estimator_mode == 'E_regime_ring_multiresolution' and ring_long_ws is not None:
                lw, lr, lw_idx = ring_long_ws, ring_long_rs, ring_long_ts
            else:
                lw, lr = _synthesize_long_windows(
                    reference_windows, reference_regimes, self.moments, w_long
                )
            if len(lw) >= self.min_reference_windows:
                self._long_coupling_diag = SpatialMomentDiagnosis(
                    moments=self.moments,
                    min_reference_windows=self.min_reference_windows,
                    z_threshold=self.z_threshold,
                    reg_lambda=self.reg_lambda,
                    top_k=self.top_k,
                    enable_temporal_lag1=False,
                    estimator_mode='B_shrinkage',
                    base_window_size=w_long,
                ).fit(lw, reference_regimes=lr, reference_indices=lw_idx)
            else:
                self._long_coupling_diag = None

        return self

    def _score_raw_dict(self, raw: Dict[str, object], d: int) -> Dict[str, object]:
        """Convert one `_raw_for_regime_seq` output into calibrated z-scores and components."""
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
        has_lag1 = int(raw.get('n_adjacent_lag1_pairs', 3)) >= 3
        if has_lag1:
            z_temp_a_vec = (raw['log_eta_a'] - self._eta_a_loc) / self._eta_a_scale
            z_temp_b_vec = (raw['log_eta_b'] - self._eta_b_loc) / self._eta_b_scale
            z_skew1_mat = (raw['skew_lag1'] - self._skew1_loc) / self._skew1_scale
        else:
            z_temp_a_vec = np.zeros(d, dtype=np.float64)
            z_temp_b_vec = np.zeros(d, dtype=np.float64)
            z_skew1_mat = np.zeros((d, d), dtype=np.float64)
        np.fill_diagonal(z_cov_mat, 0.0)
        np.fill_diagonal(z_fish_mat, 0.0)
        np.fill_diagonal(z_skew1_mat, 0.0)

        iu, ju = np.triu_indices(d, k=1)
        pair_scores = z_fish_mat[iu, ju]
        lag1_pair_scores = z_skew1_mat[iu, ju]

        raw_peak_var = float(np.max(np.abs(z_var_vec)))
        z_b['variance_element_peak'] = (raw_peak_var - self._peak_var_loc) / self._peak_var_scale
        raw_peak_pair = float(np.max(np.abs(pair_scores))) if pair_scores.size else 0.0
        z_b['coupling_pair_peak'] = (raw_peak_pair - self._peak_pair_loc) / self._peak_pair_scale

        ta_frob = float(np.linalg.norm(z_temp_a_vec) / np.sqrt(d))
        ta_peak = float(np.max(np.abs(z_temp_a_vec)))
        p_a_raw['temporal_roughness_frob'] = ta_frob
        p_a_raw['temporal_roughness_peak'] = ta_peak
        z_a['temporal_frob'] = (
            (ta_frob - self._temp_a_frob_loc) / self._temp_a_frob_scale if has_lag1 else 0.0
        )
        z_a['temporal_peak'] = (
            (ta_peak - self._temp_a_peak_loc) / self._temp_a_peak_scale if has_lag1 else 0.0
        )

        tb_frob = float(np.linalg.norm(z_temp_b_vec) / np.sqrt(d))
        tb_peak = float(np.max(np.abs(z_temp_b_vec)))
        raw_lag1_peak = float(np.max(np.abs(lag1_pair_scores))) if lag1_pair_scores.size else 0.0
        p_b_raw['temporal_roughness_frob'] = tb_frob
        p_b_raw['temporal_roughness_peak'] = tb_peak
        p_b_raw['temporal_lag1_asym_peak'] = raw_lag1_peak
        z_b['temporal_roughness_frob'] = (
            (tb_frob - self._temp_b_frob_loc) / self._temp_b_frob_scale if has_lag1 else 0.0
        )
        z_b['temporal_roughness_peak'] = (
            (tb_peak - self._temp_b_peak_loc) / self._temp_b_peak_scale if has_lag1 else 0.0
        )
        z_b['temporal_lag1_asym_peak'] = (
            (raw_lag1_peak - self._lag1_pair_peak_loc) / self._lag1_pair_peak_scale
            if has_lag1
            else 0.0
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

        return {
            'raw': raw,
            'p_a_raw': p_a_raw,
            'p_b_raw': p_b_raw,
            'z_a': z_a,
            'z_b': z_b,
            'dev_a': dev_a,
            'dev_b': dev_b,
            'z_loc_vec': z_loc_vec,
            'z_var_vec': z_var_vec,
            'z_cov_mat': z_cov_mat,
            'z_fish_mat': z_fish_mat,
            'z_temp_b_vec': z_temp_b_vec,
            'z_skew1_mat': z_skew1_mat,
            'pair_scores': pair_scores,
            'lag1_pair_scores': lag1_pair_scores,
        }

    def diagnose(
        self,
        window: np.ndarray,
        regimes: Optional[np.ndarray] = None,
        *,
        long_window: Optional[np.ndarray] = None,
        long_regimes: Optional[np.ndarray] = None,
        window_indices: Optional[np.ndarray] = None,
        long_window_indices: Optional[np.ndarray] = None,
        ring_query: Optional[CausalRegimeRingQuery] = None,
        prev_stable_regime: Optional[int] = None,
    ) -> SpatialMomentVerdict:
        ring_used = False
        ring_target_k: Optional[int] = None
        ring_act_n = 0
        ring_bg_n = 0

        if (
            self.estimator_mode == 'E_regime_ring_multiresolution'
            and ring_query is not None
            and ring_query.used_ring_buffer
        ):
            X = np.asarray(ring_query.short_window, dtype=np.float64)
            regimes = ring_query.short_regimes
            window_indices = ring_query.short_indices
            long_window = ring_query.long_window
            long_regimes = ring_query.long_regimes
            long_window_indices = ring_query.long_indices
            ring_used = True
            ring_target_k = int(ring_query.target_regime)
            ring_act_n = int(ring_query.n_active_frames)
            ring_bg_n = int(ring_query.n_background_frames)
        else:
            X = np.asarray(window, dtype=np.float64)

        win_n = int(X.shape[0]) if X.ndim >= 1 else 0

        if self.moments is None:
            if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 2 or not np.all(np.isfinite(X)):
                return SpatialMomentVerdict(
                    UNCOMPUTABLE,
                    estimator_mode=self.estimator_mode,
                    reasons=['window cannot support spatial second-moment estimation'],
                    reference_n=self._n_ref,
                    window_n=win_n,
                )
            return SpatialMomentVerdict(
                HOLD,
                estimator_mode=self.estimator_mode,
                reasons=['no usable normal reference'],
                reference_n=self._n_ref,
                window_n=win_n,
            )

        if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 2 or not np.all(np.isfinite(X)):
            return SpatialMomentVerdict(
                UNCOMPUTABLE,
                estimator_mode=self.estimator_mode,
                reasons=['window cannot support spatial second-moment estimation'],
                reference_n=self._n_ref,
                window_n=win_n,
            )
        W, d = X.shape
        if self.moments.n_features != d:
            return SpatialMomentVerdict(
                UNCOMPUTABLE,
                estimator_mode=self.estimator_mode,
                reasons=['feature dimension mismatch against RegimeMoments'],
                reference_n=self._n_ref,
                window_n=win_n,
            )

        k_map = (
            self.moments.assign_regimes(X)
            if regimes is None
            else np.asarray(regimes, dtype=np.int32)
        )
        if k_map.shape != (W,):
            return SpatialMomentVerdict(
                UNCOMPUTABLE,
                estimator_mode=self.estimator_mode,
                reasons=['regimes shape mismatch'],
                reference_n=self._n_ref,
                window_n=win_n,
            )

        raw_gmm = _raw_for_regime_seq(
            X,
            self.moments,
            k_map,
            use_shrinkage=self._use_shrinkage,
            frame_indices=window_indices,
        )
        if raw_gmm is None:
            return SpatialMomentVerdict(
                UNCOMPUTABLE,
                estimator_mode=self.estimator_mode,
                reasons=['window cannot support spatial second-moment estimation'],
                reference_n=self._n_ref,
                window_n=win_n,
            )

        if self._n_ref == 0 or not self._a_loc:
            return SpatialMomentVerdict(
                HOLD,
                path_a_raw=raw_gmm['path_a'],
                path_b_raw=raw_gmm['path_b'],
                estimator_mode=self.estimator_mode,
                reasons=['no usable normal reference'],
                reference_n=self._n_ref,
                window_n=win_n,
            )

        # Evaluate original GMM view FIRST (never overwritten)
        ev_gmm = self._score_raw_dict(raw_gmm, d)
        uniq_k, counts = np.unique(k_map, return_counts=True)
        dom_gmm_k = int(uniq_k[int(np.argmax(counts))])
        mixed = len(uniq_k) > 1
        k_cov = int(self.moments.match_covariance_regime(X))

        # Build Multi-Reference Disagreement Ledger across candidate regimes
        K = self.moments.n_regimes
        per_reg_eval: Dict[int, Dict[str, object]] = {}
        per_reg_summary: Dict[int, Dict[str, object]] = {}
        if K == 1:
            per_reg_eval[0] = ev_gmm
        else:
            cand_ks = list(range(K)) if K <= 12 else sorted(
                {dom_gmm_k, k_cov} | ({int(prev_stable_regime)} if prev_stable_regime is not None else set())
            )
            for k in cand_ks:
                if not mixed and k == dom_gmm_k:
                    ev_k = ev_gmm
                else:
                    rk = _raw_for_regime_seq(
                        X,
                        self.moments,
                        np.full(W, k, dtype=np.int32),
                        use_shrinkage=self._use_shrinkage,
                        frame_indices=window_indices,
                    )
                    ev_k = self._score_raw_dict(rk, d) if rk is not None else ev_gmm
                per_reg_eval[k] = ev_k

        for k, ev_k in per_reg_eval.items():
            zb = ev_k['z_b']
            per_reg_summary[k] = {
                'deviated_a': list(ev_k['dev_a']),
                'deviated_b': list(ev_k['dev_b']),
                'location_z_b': round(
                    float(max(zb.get('location_norm', 0.0), zb.get('location_max', 0.0))), 3
                ),
                'variance_z_b': round(
                    float(
                        max(
                            zb.get('variance_frob', 0.0),
                            zb.get('variance_max', 0.0),
                            zb.get('variance_element_peak', 0.0),
                        )
                    ),
                    3,
                ),
                'coupling_z_b': round(
                    float(
                        max(
                            zb.get('coupling_fisher_frob', 0.0),
                            zb.get('coupling_fisher_max', 0.0),
                            zb.get('coupling_pair_peak', 0.0),
                        )
                    ),
                    3,
                ),
            }

        any_single_consistent = any(
            (not ev_k['dev_a'] and not ev_k['dev_b']) for ev_k in per_reg_eval.values()
        ) or (mixed and not ev_gmm['dev_a'] and not ev_gmm['dev_b'])

        has_disagree = K > 1 and not bool(np.all(k_map == k_cov))
        hijack = False
        disagree_type = 'none'
        active_source = 'gmm_assigned'
        chosen_ev = ev_gmm

        if has_disagree and k_cov in per_reg_eval:
            ev_cov = per_reg_eval[k_cov]
            raw_cov = ev_cov['raw']
            cov_improves_coupling = (
                raw_cov['path_a']['coupling_frob'] < 0.75 * raw_gmm['path_a']['coupling_frob']
                and raw_cov['path_b']['coupling_fisher_frob']
                < 0.75 * raw_gmm['path_b']['coupling_fisher_frob']
            )
            gmm_loc_deviates = ('location' in ev_gmm['dev_a']) or ('location' in ev_gmm['dev_b'])
            cov_loc_deviates = ('location' in ev_cov['dev_a']) or ('location' in ev_cov['dev_b'])

            if cov_improves_coupling:
                # Reverse problem check: mean stayed anchored in `dom_gmm_k` (== prev_stable
                # or unshifted) while covariance mutated toward another regime `k_cov`!
                if (
                    prev_stable_regime is not None
                    and dom_gmm_k == int(prev_stable_regime)
                    and k_cov != int(prev_stable_regime)
                    and not gmm_loc_deviates
                ):
                    disagree_type = 'cross_regime_covariance_mutation'
                    active_source = 'gmm_assigned'
                    chosen_ev = ev_gmm
                    hijack = False
                elif prev_stable_regime is None and not gmm_loc_deviates and cov_loc_deviates:
                    # Chimera state (mean matches dom_gmm_k, covariance matches k_cov):
                    # NEVER absorb into CONSISTENT; keep dom_gmm_k coupling view!
                    disagree_type = 'chimera_mismatch'
                    active_source = 'gmm_assigned'
                    chosen_ev = ev_gmm
                    hijack = False
                elif cov_loc_deviates and (
                    prev_stable_regime == k_cov
                    or (prev_stable_regime is None and gmm_loc_deviates)
                    or (prev_stable_regime is not None and dom_gmm_k != int(prev_stable_regime))
                ):
                    # True forward location hijack: covariance stayed in `k_cov`, mean shifted!
                    disagree_type = 'location_hijack'
                    active_source = 'cov_matched'
                    chosen_ev = ev_cov
                    hijack = True
                else:
                    disagree_type = 'chimera_mismatch'
            elif mixed:
                disagree_type = 'transition_mixed'
            elif dom_gmm_k != k_cov and not any_single_consistent:
                disagree_type = 'chimera_mismatch'

        ledger = RegimeDisagreement(
            gmm_regime=dom_gmm_k,
            cov_regime=k_cov,
            prev_stable_regime=prev_stable_regime,
            active_reference_source=active_source,
            has_disagreement=bool(dom_gmm_k != k_cov or has_disagree),
            disagreement_type=disagree_type,
            any_single_regime_consistent=bool(any_single_consistent),
            gmm_uncorrected_deviated_a=list(ev_gmm['dev_a']),
            gmm_uncorrected_deviated_b=list(ev_gmm['dev_b']),
            gmm_uncorrected_path_b_z={k: round(v, 3) for k, v in ev_gmm['z_b'].items()},
            per_regime_deviations=per_reg_summary,
        )

        p_a_raw = dict(chosen_ev['p_a_raw'])
        p_b_raw = dict(chosen_ev['p_b_raw'])
        z_a = dict(chosen_ev['z_a'])
        z_b = dict(chosen_ev['z_b'])
        dev_a = list(chosen_ev['dev_a'])
        dev_b = list(chosen_ev['dev_b'])
        z_loc_vec = chosen_ev['z_loc_vec']
        z_var_vec = chosen_ev['z_var_vec']
        z_cov_mat = chosen_ev['z_cov_mat']
        z_fish_mat = chosen_ev['z_fish_mat']
        z_temp_b_vec = chosen_ev['z_temp_b_vec']
        z_skew1_mat = chosen_ev['z_skew1_mat']
        pair_scores = chosen_ev['pair_scores']
        lag1_pair_scores = chosen_ev['lag1_pair_scores']
        coupling_win_n = win_n
        adj_pairs_n = int(chosen_ev['raw'].get('n_adjacent_lag1_pairs', 0))

        # Modes D (`D_multiresolution`) and E (`E_regime_ring_multiresolution`):
        # use long window for persistent `coupling` while keeping `location`, `variance`,
        # and `temporal` on the acute short window!
        if (
            self.estimator_mode in ('D_multiresolution', 'E_regime_ring_multiresolution')
            and self._long_coupling_diag is not None
            and long_window is not None
        ):
            Xl = np.asarray(long_window, dtype=np.float64)
            if Xl.ndim == 2 and Xl.shape[0] > win_n and Xl.shape[1] == d and np.all(np.isfinite(Xl)):
                lv = self._long_coupling_diag.diagnose(
                    Xl,
                    regimes=long_regimes,
                    window_indices=long_window_indices,
                    prev_stable_regime=prev_stable_regime,
                )
                if lv.decided:
                    short_acute_coup = z_b.get('coupling_pair_peak', 0.0) > (self.z_threshold + 2.0)
                    long_coup_a = 'coupling' in lv.deviated_components_a
                    long_coup_b = 'coupling' in lv.deviated_components_b

                    dev_a = [c for c in dev_a if c != 'coupling']
                    if long_coup_a:
                        dev_a.append('coupling')

                    dev_b = [c for c in dev_b if c != 'coupling']
                    if long_coup_b or short_acute_coup:
                        dev_b.append('coupling')

                    if not short_acute_coup or long_coup_b:
                        for ck in ('coupling_frob', 'coupling_max'):
                            if ck in lv.path_a_z:
                                z_a[ck] = lv.path_a_z[ck]
                                p_a_raw[ck] = lv.path_a_raw[ck]
                        for ck in (
                            'coupling_cov_frob',
                            'coupling_fisher_frob',
                            'coupling_fisher_max',
                            'coupling_pair_peak',
                        ):
                            if ck in lv.path_b_z:
                                z_b[ck] = lv.path_b_z[ck]
                            if ck in lv.path_b_raw:
                                p_b_raw[ck] = lv.path_b_raw[ck]
                        if lv.pair_correlation_z is not None:
                            z_fish_mat = lv.pair_correlation_z
                            iu_l, ju_l = np.triu_indices(d, k=1)
                            pair_scores = z_fish_mat[iu_l, ju_l]
                        if lv.pair_covariance_z is not None:
                            z_cov_mat = lv.pair_covariance_z
                        coupling_win_n = lv.window_n

        iu, ju = np.triu_indices(d, k=1)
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
        reg_counts = raw_gmm['regime_counts']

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
                common_mode_energy_ratio=chosen_ev['raw']['cm_ratio'],
                regime_counts=reg_counts,
                covariance_matched_regime=k_cov,
                regime_hijack_detected=hijack,
                is_mixed_regime_window=mixed,
                regime_disagreement=ledger,
                estimator_mode=self.estimator_mode,
                shrinkage_alpha_a=chosen_ev['raw']['alpha_a'],
                shrinkage_alpha_b=chosen_ev['raw']['alpha_b'],
                coupling_window_n=coupling_win_n,
                ring_buffer_used=ring_used,
                ring_target_regime=ring_target_k,
                ring_active_frames_n=ring_act_n,
                ring_background_frames_n=ring_bg_n,
                ring_adjacent_lag1_pairs=adj_pairs_n,
                reasons=reasons,
                reference_n=self._n_ref,
                window_n=win_n,
            )

        if hijack:
            reasons.append(
                f'regime-hijack safeguard active ({disagree_type}): MAP regimes {reg_counts} vs '
                f'covariance-matched regime {k_cov}'
            )
        elif disagree_type in ('cross_regime_covariance_mutation', 'chimera_mismatch'):
            reasons.append(
                f'regime disagreement ({disagree_type}): GMM regime {dom_gmm_k} vs '
                f'covariance regime {k_cov} (prev_stable={prev_stable_regime})'
            )

        chimera_anomaly = (
            disagree_type in ('cross_regime_covariance_mutation', 'chimera_mismatch')
            and not any_single_consistent
        )
        if dev_a or dev_b or chimera_anomaly:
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
            common_mode_energy_ratio=chosen_ev['raw']['cm_ratio'],
            regime_counts=reg_counts,
            covariance_matched_regime=k_cov,
            regime_hijack_detected=hijack,
            is_mixed_regime_window=mixed,
            regime_disagreement=ledger,
            estimator_mode=self.estimator_mode,
            shrinkage_alpha_a=chosen_ev['raw']['alpha_a'],
            shrinkage_alpha_b=chosen_ev['raw']['alpha_b'],
            coupling_window_n=coupling_win_n,
            ring_buffer_used=ring_used,
            ring_target_regime=ring_target_k,
            ring_active_frames_n=ring_act_n,
            ring_background_frames_n=ring_bg_n,
            ring_adjacent_lag1_pairs=adj_pairs_n,
            reasons=reasons,
            reference_n=self._n_ref,
            window_n=win_n,
        )
