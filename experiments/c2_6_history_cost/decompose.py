"""Descriptive checks based on existing counters. No extra fitted model."""

import pandas as pd
import numpy as np
from collect import out, save


def main():
    x = pd.read_csv(out / "points.csv")
    tr = pd.read_csv(out / "trials.csv", dtype={"family": str})
    keys = ["id", "arm", "case", "group", "rep", "core", "family", "H", "M", "N", "L"]
    x = x.merge(tr[keys], on="id", validate="m:1")
    assert x["id"].nunique() == tr.logged.sum()
    x["outer_B"] = np.where(x.arm == "A2", 105 + 80 * (x.j + 1), 0)
    x["receipt_position_B"] = np.where(x.arm == "B", 128, 0)
    assert (
        x["logical_B"]
        == x.payload_B + x.outer_B + x.receipt_position_B + x.changed_bytes
    ).all()
    # 17 B is a reference accounting unit for one new 12-byte string,
    # SHORT_BINUNICODE, MEMOIZE and a small BININT1. The residual is retained.
    x["reference_B"] = np.where(x.arm == "A2", 17 * x.K, 0)
    x["remainder_B"] = x.payload_B - x.reference_B
    x["pause_gap_ms"] = (x.pause_ns - x.pause_cpu_ns) / 1e6
    x["pause_ms"] = x.pause_ns / 1e6
    x["pause_cpu_ms"] = x.pause_cpu_ns / 1e6
    x["n_buffers"] = (x.K == 1).astype(int)
    bcols = [
        "outer_B",
        "receipt_position_B",
        "changed_bytes",
        "reference_B",
        "remainder_B",
        "payload_B",
        "logical_B",
    ]
    by = x.groupby(["id", "case", "arm"])[bcols + ["n_buffers"]].sum().reset_index()
    by = by.rename(columns={"n_buffers": "cuts_at_K1"})
    save("bytes", by)
    x = x[x.group == "I"].copy()
    x["decile"] = 1 + (x.j - 1) // 10
    p = (
        x.groupby(["arm", "family", "decile", "rep"])
        .agg(
            K_mean=("K", "mean"),
            D_mean=("D", "mean"),
            bytes_sum=("logical_B", "sum"),
            residual_B=("remainder_B", "sum"),
            pause_ms=("pause_ms", "mean"),
            cpu_ms=("pause_cpu_ms", "mean"),
            gap_ms=("pause_gap_ms", "mean"),
        )
        .reset_index()
    )
    dec = (
        p.groupby(["arm", "family", "decile"])
        .median()
        .drop(columns="rep")
        .reset_index()
    )
    save("ten_cut_profile", dec)
    print("Measured point logs", len(by), "of", len(tr), "arms")


if __name__ == "__main__":
    main()
