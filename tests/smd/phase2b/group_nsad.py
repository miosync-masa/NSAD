"""Phase 2B — group-shared NSAD model (fit once per group, infer per machine).

Two implementation-only, mathematically equivalent reformulations make the
group-pooled FULL reference (B1, up to 501k frames) computable on a 15 GB
host. They are used for B1 only; B2 uses the unmodified Phase 2A path
(``BlockNSAD.fit_blocks`` + ``FrozenNSAD._infer``). Equivalence is tested in
``test_phase2b_integrity.py`` (relative tolerance 1e-9 on every fitted
threshold and on inference outputs).

1. ``BatchedKernelScorer`` — the kernel scorer's per-frame distance
   ``sqrt(k(x,x) - 2 mean_j k(x, c_j) + mean K)`` is evaluated for many
   frames at once with blocked matrix products (identical element-wise
   kernel expression ``(x·c + coef0) ** degree``; only the summation order
   differs). The calibration distances of the reference frames are reused
   as their per-frame clean scores (the original computes the same quantity
   twice: in ``calibrate`` and again through ``score``).
   Original cost at n = 501k: ≈ 33 ms per frame, ≈ 3 × 4.6 h per group fit.

2. Blockwise reconstruction calibration — the original builds the full
   delay-embedded matrix Z (n × W·d = n × 760) and its SVD (≈ 3 GB per copy
   at n = 501k, several copies). Only the mean and the top-k right singular
   subspace are used, and the residual depends on that subspace only. They
   are obtained from the accumulated covariance Zcᵀ Zc (760 × 760) by
   ``eigh`` (same subspace; eigenvectors of Zcᵀ Zc are the right singular
   vectors of Zc), and residuals are computed in row chunks. Delay windows
   never cross a block boundary (as in Phase 2A).

Inference: per machine, the shared fitted model is read-only; the dynamic
state is the machine's own causal buffer (its last LOOKBACK official-train
frames normalized with the SHARED statistics, then its test frames).
"""

from __future__ import annotations

import hashlib
import pickle
from typing import List

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from lambda3_detector.regime import RegimeAwareDetector
from lambda3_detector.regime.regime_detector import SCORER_FACTORIES, SCORER_NAMES, compute_robust_threshold
from lambda3_detector.streaming import StreamingReconstructionScorer

from tests.smd.nsad_wrapper import LOOKBACK, ChunkedKernelScorer, _SIGNAL_SCORERS
from tests.smd.phase2a.block_nsad import BlockNSAD, block_calibrate, block_scores

QB, CB = 512, 32768          # query / reference block sizes for the kernel


class BatchedKernelScorer(ChunkedKernelScorer):
    """ChunkedKernelScorer + batched distances (identical per-frame math)."""

    def distances_normalized(self, Q: np.ndarray) -> np.ndarray:
        C = self._events_cal
        n = C.shape[0]
        out = np.empty(len(Q), dtype=np.float64)
        for i in range(0, len(Q), QB):
            A = Q[i:i + QB]
            acc = np.zeros(len(A))
            for j in range(0, n, CB):
                if self._kernel == 'polynomial':
                    K = (A @ C[j:j + CB].T + self._coef0) ** self._degree
                else:
                    raise ValueError('only the frozen polynomial kernel is supported')
                acc += K.sum(axis=1)
            kxx = (np.einsum('ij,ij->i', A, A) + self._coef0) ** self._degree
            d2 = kxx - 2.0 * (acc / n) + self._mean_term
            out[i:i + QB] = np.sqrt(np.maximum(d2, 0.0))
        return out

    def _gram_mean(self, Xn: np.ndarray) -> float:
        """mean_{i,j} K(x_i, x_j) using K's symmetry: upper-triangular blocks,
        off-diagonal blocks counted twice (summation order only differs)."""
        n = Xn.shape[0]
        B = CB // 4
        total = 0.0
        for i in range(0, n, B):
            A = Xn[i:i + B]
            for j in range(i, n, B):
                K = (A @ Xn[j:j + B].T + self._coef0) ** self._degree
                total += (1.0 if i == j else 2.0) * float(K.sum())
        return total / float(n * n)

    def distances_raw(self, X: np.ndarray) -> np.ndarray:
        return self.distances_normalized((np.asarray(X, dtype=np.float64)
                                          - self._mean_feat) / self._std_feat)

    def calibrate(self, events_cal: np.ndarray) -> None:
        X = np.asarray(events_cal, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n_cal, d = X.shape
        if n_cal < 5 or d < 1:
            self._threshold = float('inf')
            self._cal_done = True
            return
        self._mean_feat = X.mean(axis=0)
        self._std_feat = X.std(axis=0) + 1e-10
        Xn = (X - self._mean_feat) / self._std_feat
        self._events_cal = Xn
        self._mean_term = self._gram_mean(Xn)
        distances = self.distances_normalized(Xn)
        self._cal_distances = distances          # reused as clean scores (same values)
        positive = distances[distances > 1e-12]
        self._threshold = (float(np.percentile(positive, self._percentile))
                           if len(positive) > 5 else float('inf'))
        self._cal_done = True


def batched_factories(percentile: float = 99.0):
    out = []
    for name in SCORER_NAMES:
        if name == 'kernel':
            out.append(lambda: BatchedKernelScorer(kernel='polynomial', degree=3,
                                                   coef0=1.0, percentile=percentile))
        else:
            out.append(SCORER_FACTORIES[name](percentile))
    return out


def _delay_rows(B: np.ndarray, W: int) -> np.ndarray:
    """Delay vectors for t = W-1 .. len(B)-1 as a strided VIEW (no copy)."""
    if len(B) < W:
        return np.empty((0, W * B.shape[1]))
    v = sliding_window_view(B, (W, B.shape[1]))[:, 0]          # (n-W+1, W, d)
    return v.reshape(v.shape[0], -1) if v.flags['C_CONTIGUOUS'] else _Rows(v)


class _Rows:
    """Row-chunk access to a non-contiguous delay view without copying it all."""

    def __init__(self, v):
        self.v = v
        self.shape = (v.shape[0], v.shape[1] * v.shape[2])

    def __getitem__(self, sl):
        return self.v[sl].reshape(-1, self.shape[1])

    def __len__(self):
        return self.shape[0]


def _cal_recon_blockwise(s: StreamingReconstructionScorer, blocks: List[np.ndarray],
                         chunk: int = 8192):
    W = s._W
    n_cal = sum(len(b) for b in blocks)
    if n_cal < W + 2:
        s._V, s._threshold, s._cal_done = None, float('inf'), True
        return
    views = [_delay_rows(B, W) for B in blocks]
    N = sum(len(v) for v in views)
    if N < 2:
        s._V, s._threshold, s._cal_done = None, float('inf'), True
        return
    D = views[0].shape[1]
    tot = np.zeros(D)
    for v in views:
        for i in range(0, len(v), chunk):
            tot += v[i:i + chunk].sum(axis=0)
    s._mean = tot / N
    C = np.zeros((D, D))
    for v in views:
        for i in range(0, len(v), chunk):
            Zc = v[i:i + chunk] - s._mean
            C += Zc.T @ Zc
    w, U = np.linalg.eigh(C)                 # ascending
    n_sv = min(N, D)                          # = Vt.shape[0] of the thin SVD
    k = max(1, min(s._n_components, n_sv - 1))
    s._V = U[:, ::-1][:, :k].T.copy()         # (k, W*d), descending order
    res = []
    for v in views:
        for i in range(0, len(v), chunk):
            Zc = v[i:i + chunk] - s._mean
            R = Zc - (Zc @ s._V.T) @ s._V
            res.append(np.sqrt(np.einsum('ij,ij->i', R, R)))
    residuals = np.concatenate(res)
    positive = residuals[residuals > 1e-12]
    s._threshold = (float(np.percentile(positive, s._percentile))
                    if len(positive) > 5 else float('inf'))
    s._cal_done = True


class GroupNSAD(BlockNSAD):
    """BlockNSAD.fit_blocks (copied, steps 2–7) with the two equivalent
    reformulations above. Only differences are marked ``# [B1]``."""

    def fit_group(self, blocks: List[np.ndarray]):
        cfg = self.config
        det = RegimeAwareDetector(**cfg, scorer_factories=batched_factories(cfg['percentile']))  # [B1]
        raw = [np.asarray(b, dtype=np.float64) for b in blocks]
        X = np.vstack(raw)
        det.clean_mu = X.mean(axis=0)
        det.clean_sd = X.std(axis=0) + 1e-10
        nb = [(b - det.clean_mu) / det.clean_sd for b in raw]
        del X, raw
        clean = np.vstack(nb)
        det.cal_clean_frames = len(clean)
        det.gmm, K_eff, det.bic_per_K = det._fit_gmm_adaptive(clean)
        det.K_eff = K_eff
        labels = det.gmm.predict(clean)
        det.scorers = [f() for f in det.scorer_factories]
        cs = {}
        for s in det.scorers:
            if isinstance(s, StreamingReconstructionScorer):
                _cal_recon_blockwise(s, nb)                       # [B1]
            else:
                block_calibrate(s, nb)
            if isinstance(s, BatchedKernelScorer):
                cs[s.name] = s._cal_distances                     # [B1] same values as block_scores
                del s._cal_distances
            else:
                cs[s.name] = block_scores(s, nb)
        det.thresholds_per_regime = {k: {} for k in range(K_eff)}
        for k in range(K_eff):
            mk = labels == k
            n_k = int(mk.sum())
            if n_k < det.min_frames_per_regime:
                for s in det.scorers:
                    det.thresholds_per_regime[k][s.name] = float('inf')
                continue
            cap_k = det.cap_ratio if n_k >= det.cap_min_regime_size else float('inf')
            for s in det.scorers:
                sk = cs[s.name][mk]
                det.thresholds_per_regime[k][s.name] = compute_robust_threshold(
                    sk[sk > 1e-12], method=det.threshold_method,
                    percentile=det.percentile, iqr_k=det.iqr_k, mad_k=det.mad_k,
                    trim_fraction=det.trim_fraction, cap_ratio=cap_k,
                    cap_quantile=det.cap_quantile)
        det.combined_tau = {k: 1.0 for k in range(K_eff)}
        if det.calibrate_combined:
            ratio = np.zeros((len(det.scorers), len(clean)))
            for j, s in enumerate(det.scorers):
                thr = np.array([det.thresholds_per_regime[int(k)].get(s.name, float('inf'))
                                for k in labels])
                ok = np.isfinite(thr) & (thr > 0)
                ratio[j] = np.where(ok, cs[s.name] / (thr + 1e-12), 0.0)
            comb = ratio.max(axis=0)
            for k in range(K_eff):
                sel = comb[labels == k]
                tau = compute_robust_threshold(
                    sel[sel > 1e-12], method=det.threshold_method,
                    percentile=det.percentile, iqr_k=det.iqr_k, mad_k=det.mad_k,
                    trim_fraction=det.trim_fraction, cap_ratio=det.cap_ratio,
                    cap_quantile=det.cap_quantile)
                if np.isfinite(tau) and tau > 0:
                    det.combined_tau[k] = float(tau)
        det.floor_dims = clean.shape[1]
        det.floor_gmm, det.floor_pca = det.gmm, None
        ll = det.gmm.score_samples(clean)
        det.ll_floor = float(np.percentile(ll, det.unknown_ll_percentile))
        self.det = det
        q75, q25 = np.percentile(ll, [75, 25])
        self.ll_clean_iqr = float(abs(q75 - q25)) + 1e-12
        self.train_norm = None
        self.ref_ll, self.ref_labels, self.ref_clean_scores = ll, labels, cs
        return self

    def _infer(self, buf: np.ndarray, start: int) -> dict:
        """FrozenNSAD._infer with the kernel raw scores precomputed in batch
        (score(buf, t) uses buf[t] only). Everything else copied."""
        det = self.det
        n_all = len(buf)
        idx = np.arange(start, n_all)
        Xq = buf[start:]
        regimes = det.gmm.predict(Xq).astype(np.int32)
        sig = buf.mean(axis=1)
        kern = {s.name: s.distances_raw(Xq) for s in det.scorers
                if isinstance(s, BatchedKernelScorer) and s._cal_done
                and s._events_cal is not None}                     # [B1]
        combined = np.zeros(len(idx), dtype=np.float64)
        per_scorer = {s.name: np.zeros(len(idx)) for s in det.scorers}
        for i, t in enumerate(idx):
            k = int(regimes[i])
            best_ratio = 0.0
            for s in det.scorers:
                if s.name in kern:
                    raw = float(kern[s.name][i])                   # [B1]
                else:
                    src = sig if isinstance(s, _SIGNAL_SCORERS) else buf
                    raw = float(s.score(src, int(t)))
                per_scorer[s.name][i] = raw
                thr = det.thresholds_per_regime[k].get(s.name, float('inf'))
                if thr > 0 and np.isfinite(thr):
                    ratio = raw / (thr + 1e-12)
                    if ratio > best_ratio:
                        best_ratio = ratio
            combined[i] = best_ratio / det.combined_tau[k]
        binary = (combined >= 1.0).astype(np.int32)
        ll = det.floor_gmm.score_samples(Xq)
        unknown = ll < det.ll_floor
        proba = det.gmm.predict_proba(Xq)
        state = np.where(unknown, 2, binary).astype(np.int32)
        return dict(score=combined, binary=binary, log_likelihood=ll,
                    unknown_mask=unknown, regime_confidence=proba.max(axis=1),
                    regime_proba=proba, state=state, per_scorer=per_scorer,
                    regimes=regimes, severity_margin=self.margin(ll))


# ------------------------------------------------------------ shared use
def predict_machine(model: BlockNSAD, train: np.ndarray, test: np.ndarray,
                    lookback: int = LOOKBACK) -> dict:
    """Per-machine inference with the shared, read-only model. The machine's
    dynamic state is its own buffer; nothing in ``model`` is written."""
    det = model.det
    hist = (np.asarray(train[len(train) - min(lookback, len(train)):], dtype=np.float64)
            - det.clean_mu) / det.clean_sd
    Xt = (np.asarray(test, dtype=np.float64) - det.clean_mu) / det.clean_sd
    return model._infer(np.vstack([hist, Xt]), len(hist))


def model_artifact(model: BlockNSAD) -> BlockNSAD:
    """Deployable static part: the fitted detector + severity scale only."""
    det = model.det
    det.scorer_factories = None              # lambdas; not used after fit
    art = type(model).__new__(type(model))
    art.config, art.chunked_kernel, art.lookback = model.config, model.chunked_kernel, model.lookback
    art.det, art.ll_clean_iqr = det, model.ll_clean_iqr
    art.train_norm, art.train_out = None, None
    return art


def dumps(obj) -> bytes:
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fingerprint(obj) -> str:
    """Canonical hash of every fitted parameter reachable from ``obj``
    (arrays by dtype/shape/bytes, scalars by repr, objects by class + sorted
    attributes). Pickle bytes are not stable across a load/dump round trip;
    this is."""
    h = hashlib.sha256()
    seen = set()

    def walk(o):
        if isinstance(o, np.ndarray):
            h.update(f'nd{o.dtype}{o.shape}'.encode())
            h.update(np.ascontiguousarray(o).tobytes())
        elif isinstance(o, (bool, int, float, str, type(None), np.generic)):
            h.update(repr(o).encode())
        elif isinstance(o, dict):
            h.update(b'{')
            for k in sorted(o, key=repr):
                walk(k)
                walk(o[k])
            h.update(b'}')
        elif isinstance(o, (list, tuple)):
            h.update(b'[')
            for x in o:
                walk(x)
            h.update(b']')
        elif callable(o) and not hasattr(o, '__dict__'):
            h.update(b'callable')
        elif hasattr(o, '__dict__'):
            if id(o) in seen:
                h.update(b'cycle')
                return
            seen.add(id(o))
            h.update(type(o).__name__.encode())
            walk({k: v for k, v in vars(o).items() if not callable(v) or hasattr(v, '__dict__')})
        else:
            h.update(repr(type(o)).encode())
    walk(obj)
    return h.hexdigest()
