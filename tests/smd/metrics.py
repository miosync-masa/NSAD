"""Metric primitives for SMD Phase 1 (raw point-wise, ranking, event-level)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Maximal True runs as half-open [s, e)."""
    m = np.asarray(mask).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def confusion(alarm: np.ndarray, y: np.ndarray) -> Dict[str, int]:
    a = np.asarray(alarm).astype(bool)
    y = np.asarray(y).astype(bool)
    return dict(tp=int((a & y).sum()), fp=int((a & ~y).sum()),
                fn=int((~a & y).sum()), tn=int((~a & ~y).sum()))


def prf_mcc(c: Dict[str, int]) -> Dict[str, float]:
    tp, fp, fn, tn = c['tp'], c['fp'], c['fn'], c['tn']
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    far = 1e4 * fp / (fp + tn) if fp + tn else float('nan')
    return dict(precision=p, recall=r, f1=f1, mcc=float(mcc),
                fa_per_10k_normal=far)


def ranking(score: Optional[np.ndarray], y: np.ndarray) -> Dict[str, float]:
    if score is None:
        return dict(auroc=float('nan'), auprc=float('nan'))
    s = np.asarray(score, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        # rank-preserving: map +inf/-inf/nan to extremes (logged by caller)
        s = np.nan_to_num(s, nan=np.nanmin(s[np.isfinite(s)]) if np.isfinite(s).any() else 0.0,
                          posinf=np.finfo(np.float64).max,
                          neginf=-np.finfo(np.float64).max)
    if y.min() == y.max():
        return dict(auroc=float('nan'), auprc=float('nan'))
    return dict(auroc=float(roc_auc_score(y, s)),
                auprc=float(average_precision_score(y, s)))


def event_detection(alarm: np.ndarray, events: List[Tuple[int, int]]):
    """Per event: detected flag, first alarm index (abs) and delay (frames)."""
    a = np.asarray(alarm).astype(bool)
    out = []
    for s, e in events:
        idx = np.flatnonzero(a[s:e])
        if len(idx):
            out.append(dict(detected=True, first_alarm=int(s + idx[0]),
                            delay=int(idx[0])))
        else:
            out.append(dict(detected=False, first_alarm=-1, delay=np.nan))
    return out


def false_alarm_episodes(alarm: np.ndarray, y: np.ndarray) -> int:
    """Alarm runs with no overlap with any label-1 frame."""
    y = np.asarray(y).astype(bool)
    return int(sum(1 for s, e in runs(alarm) if not y[s:e].any()))


def point_adjust(alarm: np.ndarray, events) -> np.ndarray:
    """Reference-only PA: whole event counted if any frame flagged."""
    a = np.asarray(alarm).astype(bool).copy()
    for s, e in events:
        if a[s:e].any():
            a[s:e] = True
    return a


def channel_metrics(alarm, score, y, events) -> Dict[str, float]:
    c = confusion(alarm, y)
    out = dict(c)
    out.update(prf_mcc(c))
    out.update(ranking(score, y))
    det = event_detection(alarm, events)
    n_ev = len(events)
    out['n_events'] = n_ev
    out['events_detected'] = int(sum(d['detected'] for d in det))
    out['event_detection_rate'] = out['events_detected'] / n_ev if n_ev else np.nan
    delays = [d['delay'] for d in det if d['detected']]
    out['delay_median'] = float(np.median(delays)) if delays else np.nan
    out['delay_mean'] = float(np.mean(delays)) if delays else np.nan
    n_norm = int((~np.asarray(y).astype(bool)).sum())
    fae = false_alarm_episodes(alarm, y)
    out['fa_episodes'] = fae
    out['fa_episodes_per_10k_normal'] = 1e4 * fae / n_norm if n_norm else np.nan
    pa = prf_mcc(confusion(point_adjust(alarm, events), y))
    out['pa_f1_reference_only'] = pa['f1']
    return out
