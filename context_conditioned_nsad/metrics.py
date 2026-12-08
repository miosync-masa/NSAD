"""Stage 3 Dispersion & Structural Conditioning Metrics — Distinguishing Variance vs. SD Reduction.

Explicitly separates:
  - **Variance Reduction Ratio (VRR)**:
      `VRR = 1 - Var_within / Var_total`
  - **RMS Standard-Deviation Reduction Ratio (SDR)**:
      `SDR = 1 - sqrt(Var_within) / sqrt(Var_total) = 1 - sqrt(1 - VRR)`

Audit note on `phase2_embedded`:
  In `phase2_embedded/experiments/run_planetary.py` (line 128), Ferrara planetary gearbox
  reported `sd_uncond = 0.5977`, `sd_cond = 0.1270`, and printed
  `1 - np.sqrt(within.mean()) / np.sqrt(total.mean()) = 0.7875` under the label "分散削減率",
  which is algebraically the RMS standard-deviation reduction ratio (`SDR`), whereas its true
  variance reduction ratio is `VRR = 1 - (0.1270 / 0.5977)^2 = 0.9548`.
  All reports in this study present BOTH `VRR` and `SDR` side-by-side without ambiguity.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def compute_conditioning_dispersion_metrics(
    X: np.ndarray,
    tags: Sequence[str],
    *,
    min_group_samples: int = 2,
) -> Dict[str, object]:
    """Compute per-channel and trace-aggregated `VRR` and `SDR` under discrete conditioning `tags`."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if len(arr) != len(tags):
        raise ValueError(f"X length ({len(arr)}) != tags length ({len(tags)})")

    finite = np.all(np.isfinite(arr), axis=1)
    Xf = arr[finite]
    tf = [str(tags[i]) for i in range(len(tags)) if bool(finite[i])]
    n, d = Xf.shape
    if n < 4:
        return {
            "n_valid_frames": int(n),
            "n_supported_groups": 0,
            "trace_vrr": float("nan"),
            "trace_sdr": float("nan"),
            "mean_channel_vrr": float("nan"),
            "mean_channel_sdr": float("nan"),
            "per_channel_vrr": [float("nan")] * d,
            "per_channel_sdr": [float("nan")] * d,
        }

    total_var_vec = np.var(Xf, axis=0)
    groups: Dict[str, list[int]] = {}
    for idx, g in enumerate(tf):
        groups.setdefault(g, []).append(idx)

    weighted_var_num = np.zeros(d, dtype=np.float64)
    total_w = 0
    n_groups_used = 0
    for idxs in groups.values():
        if len(idxs) < min_group_samples:
            continue
        sub = Xf[np.asarray(idxs, dtype=np.int64)]
        weighted_var_num += float(len(idxs)) * np.var(sub, axis=0)
        total_w += len(idxs)
        n_groups_used += 1

    if total_w == 0:
        within_var_vec = total_var_vec.copy()
    else:
        within_var_vec = weighted_var_num / float(total_w)

    active = total_var_vec > 1e-12
    per_ch_vrr = np.where(active, 1.0 - within_var_vec / np.where(active, total_var_vec, 1.0), 0.0)
    per_ch_sdr = np.where(
        active,
        1.0 - np.sqrt(np.maximum(within_var_vec, 0.0)) / np.sqrt(np.where(active, total_var_vec, 1.0)),
        0.0,
    )

    tot_trace = float(np.sum(total_var_vec[active])) if np.any(active) else 0.0
    w_trace = float(np.sum(within_var_vec[active])) if np.any(active) else 0.0
    trace_vrr = (1.0 - w_trace / tot_trace) if tot_trace > 0.0 else 0.0
    trace_sdr = (1.0 - np.sqrt(max(w_trace, 0.0)) / np.sqrt(tot_trace)) if tot_trace > 0.0 else 0.0

    # Standardized-coordinate trace (equal weight per active channel, immune to raw unit dominance)
    mean_ch_vrr = float(np.mean(per_ch_vrr[active])) if np.any(active) else 0.0
    mean_ch_sdr = float(np.mean(per_ch_sdr[active])) if np.any(active) else 0.0

    return {
        "n_valid_frames": int(n),
        "n_supported_groups": int(n_groups_used),
        "supported_frame_fraction": float(total_w / max(1, n)),
        "uncond_sd_per_channel": [float(x) for x in np.sqrt(total_var_vec)],
        "cond_rms_sd_per_channel": [float(x) for x in np.sqrt(within_var_vec)],
        "per_channel_vrr": [float(x) for x in per_ch_vrr],
        "per_channel_sdr": [float(x) for x in per_ch_sdr],
        "trace_vrr": float(trace_vrr),
        "trace_sdr": float(trace_sdr),
        "mean_channel_vrr": float(mean_ch_vrr),
        "mean_channel_sdr": float(mean_ch_sdr),
    }
