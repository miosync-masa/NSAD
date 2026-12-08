"""Stage 0 — Streaming full-table audit of Alibaba Cluster Trace v2018 `machine_usage.csv`.

Reads `machine_usage.csv` line-by-line from `stdin` (e.g. `tar -xzO -f machine_usage.tar.gz`)
without writing the 9.0 GB uncompressed file to disk, and records:
  - exact row count, unique machine count, and timestamp span
  - per-machine chronological order check (duplicates, out-of-order timestamps, dt distribution)
  - per-channel missingness, invalid sentinel counts (-1, 101, <0, >100), and valid value bounds
  - per-machine row density and valid-frame counts for deterministic Stage-0 cohort qualification.

No NSAD model or anomaly detector is fitted or executed in Stage 0.
"""
from __future__ import annotations

from collections import Counter
import json
import pathlib
import sys

COL_NAMES = (
    "cpu_util_percent",
    "mem_util_percent",
    "mem_gps",
    "mkpi",
    "net_in",
    "net_out",
    "disk_io_percent",
)


def main() -> None:
    out_path = pathlib.Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "/home/antigravity/miosync-masa/NSAD/ALIBABA/v2018/machine_usage_audit.json"
    )
    rows = 0
    empty_cnt = [0] * 7
    neg1_cnt = [0] * 7
    eq101_cnt = [0] * 7
    lt0_other_cnt = [0] * 7
    gt100_cnt = [0] * 7
    min_val = [1e18] * 7
    max_val = [-1e18] * 7

    m_row_cnt: Counter[str] = Counter()
    m_min_ts: dict[str, int] = {}
    m_max_ts: dict[str, int] = {}
    m_last_ts: dict[str, int] = {}
    m_dup_ts = 0
    m_ooo_ts = 0
    dt_counter: Counter[int] = Counter()
    m_bad_disk_rows: Counter[str] = Counter()
    m_any_missing_rows: Counter[str] = Counter()
    malformed_rows = 0

    for line in sys.stdin:
        sline = line.rstrip("\r\n")
        if not sline:
            continue
        parts = sline.split(",")
        if len(parts) != 9:
            malformed_rows += 1
            continue
        rows += 1
        mid = parts[0]
        ts = int(parts[1])
        m_row_cnt[mid] += 1
        if mid not in m_min_ts or ts < m_min_ts[mid]:
            m_min_ts[mid] = ts
        if mid not in m_max_ts or ts > m_max_ts[mid]:
            m_max_ts[mid] = ts
        if mid in m_last_ts:
            dt = ts - m_last_ts[mid]
            if dt == 0:
                m_dup_ts += 1
            elif dt < 0:
                m_ooo_ts += 1
            else:
                dt_counter[dt] += 1
        m_last_ts[mid] = ts

        any_miss = False
        for j in range(7):
            s = parts[j + 2]
            if s == "":
                empty_cnt[j] += 1
                any_miss = True
                continue
            v = float(s)
            if v == -1.0:
                neg1_cnt[j] += 1
                any_miss = True
                if j == 6:
                    m_bad_disk_rows[mid] += 1
                continue
            # All channels except mkpi (j == 3) are normalized to [0, 100] per schema.txt
            if j != 3 and v == 101.0:
                eq101_cnt[j] += 1
                any_miss = True
                if j == 6:
                    m_bad_disk_rows[mid] += 1
                continue
            if v < 0.0:
                lt0_other_cnt[j] += 1
                any_miss = True
                continue
            if j != 3 and v > 100.0:
                gt100_cnt[j] += 1
                any_miss = True
                continue
            if v < min_val[j]:
                min_val[j] = v
            if v > max_val[j]:
                max_val[j] = v
        if any_miss:
            m_any_missing_rows[mid] += 1

    sorted_cnts = sorted(m_row_cnt.values())
    n_m = len(sorted_cnts)
    summary = {
        "total_rows": rows,
        "malformed_rows": malformed_rows,
        "unique_machines": n_m,
        "global_ts_min": min(m_min_ts.values()) if m_min_ts else None,
        "global_ts_max": max(m_max_ts.values()) if m_max_ts else None,
        "in_stream_dup_ts": m_dup_ts,
        "in_stream_ooo_ts": m_ooo_ts,
        "top_25_dt_in_file_order": dt_counter.most_common(25),
        "per_column": {
            COL_NAMES[j]: {
                "empty": empty_cnt[j],
                "eq_neg1": neg1_cnt[j],
                "eq_101": eq101_cnt[j],
                "lt0_other": lt0_other_cnt[j],
                "gt100_other": gt100_cnt[j],
                "valid_min": min_val[j] if min_val[j] < 1e17 else None,
                "valid_max": max_val[j] if max_val[j] > -1e17 else None,
            }
            for j in range(7)
        },
        "rows_per_machine_quantiles": (
            {
                "min": sorted_cnts[0],
                "p05": sorted_cnts[int(0.05 * (n_m - 1))],
                "p10": sorted_cnts[int(0.10 * (n_m - 1))],
                "p25": sorted_cnts[int(0.25 * (n_m - 1))],
                "p50": sorted_cnts[int(0.50 * (n_m - 1))],
                "p75": sorted_cnts[int(0.75 * (n_m - 1))],
                "p90": sorted_cnts[int(0.90 * (n_m - 1))],
                "p95": sorted_cnts[int(0.95 * (n_m - 1))],
                "max": sorted_cnts[-1],
            }
            if n_m > 0
            else {}
        ),
        "machines_with_any_invalid_or_empty": len(m_any_missing_rows),
        "machines_with_zero_invalid_or_empty": n_m - len(m_any_missing_rows),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        json.dump(
            {
                "summary": summary,
                "per_machine": {
                    mid: {
                        "rows": m_row_cnt[mid],
                        "valid_7d_rows": m_row_cnt[mid] - m_any_missing_rows[mid],
                        "min_ts": m_min_ts[mid],
                        "max_ts": m_max_ts[mid],
                        "any_missing_rows": m_any_missing_rows[mid],
                        "bad_disk_rows": m_bad_disk_rows[mid],
                    }
                    for mid in sorted(m_row_cnt)
                },
            },
            out,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
