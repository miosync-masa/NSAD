"""Independent Stage 0 reproduction: eligibility, strata, and the pre-registered new cohort.

Written from the official `cluster-trace-v2018/schema.txt` column order, not from the Stage 0
auditors under test. It does two things:

  1. Reproduces the EXISTING 48-machine cohort (12 exploratory + 36 confirmation) from the raw
     archives and checks it against the committed manifest. A mismatch would mean the frozen
     cohort is not what the manifest says it is.
  2. Derives the NEW 36-machine confirmation cohort pre-registered in
     `doc/preregistrations/nsad_v521_phase2_independent_verification.md`: the same eligibility
     rule, the same 2x2 strata and the same SHA256 ordering, taking per-stratum ranks [12:21].

Definitions reproduced verbatim from the official schema and from the pre-registered rule:
  * machine_meta  (machine_id, time_stamp, failure_domain_1, failure_domain_2, cpu_num,
                   mem_size, status) -- a machine is excluded if ANY of its rows has
                   status != 'USING'.
  * machine_usage (machine_id, time_stamp, cpu_util_percent, mem_util_percent, mem_gps, mkpi,
                   net_in, net_out, disk_io_percent) -- `rows` counts every well-formed 9-field
                   row; `min_ts` / `max_ts` are the plain min / max of time_stamp.
  * container_meta(container_id, machine_id, time_stamp, app_du, status, cpu_request, cpu_limit,
                   mem_size) -- replay placement causally: at each distinct timestamp apply all
                   events ('started' adds, anything else removes), then
                   `peak_cpu_request` = max over timestamps of the sum of active cpu_request
                   (rounded to 2 dp), and `post_t0_placement_changes` counts timestamps with
                   ts > 0 at which the signature (n_active, round(sum_cpu_request, 2)) changed,
                   starting from (0, 0.0).
  * Eligibility: status USING throughout AND present in machine_usage AND min_ts <= 7200 AND
                 max_ts >= 684000 AND rows >= int(0.85 * median(rows over all machines)).
  * Strata: (peak_cpu_request > median over eligible) x (post_t0_placement_changes > 0).
  * Order within a stratum: SHA256("NSAD-V5.2.1-Stage0-Cohort:" + machine_id) hex, ascending.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import statistics
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from typing import Dict, Iterator, List, Tuple

RAW = pathlib.Path("/home/user/alibaba_raw/v2018")
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "independent_verification" / "stage0_independent_cohort.json"

MIN_TS_MAX = 7200
MAX_TS_MIN = 684000
ROW_DENSITY_FRACTION = 0.85
RANK_SEED = "NSAD-V5.2.1-Stage0-Cohort:"
STRATA_NAMES = (
    "S1_std_commit_static_containers",
    "S2_std_commit_dynamic_containers",
    "S3_overcommit_static_containers",
    "S4_overcommit_dynamic_containers",
)
EXISTING_EXPLORATORY = slice(0, 3)
EXISTING_CONFIRMATION = slice(3, 12)
NEW_CONFIRMATION = slice(12, 21)


def rank_key(mid: str) -> str:
    return hashlib.sha256(f"{RANK_SEED}{mid}".encode("utf-8")).hexdigest()


def stream_csv(archive: str, member_hint: str) -> Iterator[str]:
    """Yield decoded lines from the single CSV inside `archive` without extracting it."""
    path = RAW / archive
    # Stream mode ("r|gz"): never list members, never extract to disk. Listing members on a
    # multi-gigabyte archive would decompress the whole thing once just to build the index.
    found = False
    with tarfile.open(path, "r|gz") as tf:
        for member in tf:
            if not (member.isfile() and member_hint in member.name):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            found = True
            for raw in fh:
                yield raw.decode("utf-8", "replace").rstrip("\r\n")
            break
    if not found:
        raise FileNotFoundError(f"no member matching {member_hint!r} in {archive}")


def audit_machine_meta() -> Tuple[set, int, int]:
    non_using: set = set()
    rows = 0
    machines: set = set()
    status_counts: Counter = Counter()
    seen_bad: Dict[str, bool] = {}
    for line in stream_csv("machine_meta.tar.gz", "machine_meta"):
        if not line:
            continue
        p = line.split(",")
        if len(p) != 7:
            continue
        rows += 1
        mid, st = p[0], p[6]
        machines.add(mid)
        status_counts[st] += 1
        if st != "USING":
            seen_bad[mid] = True
    non_using = set(seen_bad.keys())
    print(
        f"  machine_meta: rows={rows} machines={len(machines)} "
        f"non_using={len(non_using)} statuses={dict(status_counts)}",
        flush=True,
    )
    return non_using, rows, len(machines)


def audit_container_meta(all_machines: List[str]) -> Dict[str, Dict[str, float]]:
    evs_by_m: Dict[str, List[Tuple[int, str, str, float]]] = defaultdict(list)
    rows = 0
    for line in stream_csv("container_meta.tar.gz", "container_meta"):
        if not line:
            continue
        p = line.split(",")
        if len(p) != 8:
            continue
        rows += 1
        # container_id, machine_id, time_stamp, app_du, status, cpu_request, cpu_limit, mem_size
        evs_by_m[p[1]].append((int(p[2]), p[0], p[4], float(p[5])))
    profile: Dict[str, Dict[str, float]] = {}
    for mid in all_machines:
        evs = sorted(evs_by_m.get(mid, []), key=lambda x: x[0])
        active: Dict[str, float] = {}
        n_changes = 0
        prev_sig: Tuple[int, float] = (0, 0.0)
        peak_creq = 0.0
        peak_n = 0
        i = 0
        while i < len(evs):
            cur_ts = evs[i][0]
            while i < len(evs) and evs[i][0] == cur_ts:
                _ts, cid, st, creq = evs[i]
                if st == "started":
                    active[cid] = creq
                else:
                    active.pop(cid, None)
                i += 1
            cur_n = len(active)
            cur_creq = sum(active.values())
            sig = (cur_n, round(cur_creq, 2))
            if cur_ts > 0 and sig != prev_sig:
                n_changes += 1
            prev_sig = sig
            peak_n = max(peak_n, cur_n)
            peak_creq = max(peak_creq, cur_creq)
        profile[mid] = {
            "event_rows": len(evs),
            "post_t0_placement_changes": n_changes,
            "peak_started_containers": peak_n,
            "peak_cpu_request": round(peak_creq, 2),
        }
    print(f"  container_meta: rows={rows} machines_profiled={len(profile)}", flush=True)
    return profile


def audit_machine_usage() -> Dict[str, Dict[str, int]]:
    cnt: Counter = Counter()
    mn: Dict[str, int] = {}
    mx: Dict[str, int] = {}
    rows = 0
    malformed = 0
    t0 = time.perf_counter()
    for line in stream_csv("machine_usage.tar.gz", "machine_usage"):
        if not line:
            continue
        p = line.split(",")
        if len(p) != 9:
            malformed += 1
            continue
        rows += 1
        mid = p[0]
        ts = int(p[1])
        cnt[mid] += 1
        if mid not in mn or ts < mn[mid]:
            mn[mid] = ts
        if mid not in mx or ts > mx[mid]:
            mx[mid] = ts
        if rows % 25_000_000 == 0:
            print(
                f"    machine_usage: {rows:,} rows ({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )
    out = {
        mid: {"rows": int(cnt[mid]), "min_ts": mn[mid], "max_ts": mx[mid]} for mid in cnt
    }
    print(
        f"  machine_usage: rows={rows:,} malformed={malformed} machines={len(out)} "
        f"({time.perf_counter() - t0:.0f}s)",
        flush=True,
    )
    return out


def main() -> None:
    t_start = time.perf_counter()
    print("[1/4] machine_meta", flush=True)
    non_using, mm_rows, mm_machines = audit_machine_meta()

    print("[2/4] machine_usage (this is the long one)", flush=True)
    mu = audit_machine_usage()

    all_mids = [f"m_{i}" for i in range(1, mm_machines + 1)]
    print("[3/4] container_meta", flush=True)
    prof = audit_container_meta(all_mids)

    print("[4/4] eligibility, strata, cohorts", flush=True)
    med_rows = statistics.median([v["rows"] for v in mu.values()])
    min_required_rows = int(ROW_DENSITY_FRACTION * med_rows)

    excluded = {
        "non_using_status": 0,
        "absent_from_machine_usage": 0,
        "incomplete_time_span": 0,
        "low_row_density": 0,
    }
    eligible: List[str] = []
    for mid in all_mids:
        if mid in non_using:
            excluded["non_using_status"] += 1
            continue
        if mid not in mu:
            excluded["absent_from_machine_usage"] += 1
            continue
        info = mu[mid]
        if info["min_ts"] > MIN_TS_MAX or info["max_ts"] < MAX_TS_MIN:
            excluded["incomplete_time_span"] += 1
            continue
        if info["rows"] < min_required_rows:
            excluded["low_row_density"] += 1
            continue
        eligible.append(mid)

    med_creq = statistics.median([prof[mid]["peak_cpu_request"] for mid in eligible])
    strata: Dict[str, List[str]] = {k: [] for k in STRATA_NAMES}
    for mid in eligible:
        over = prof[mid]["peak_cpu_request"] > med_creq
        dyn = prof[mid]["post_t0_placement_changes"] > 0
        if not over and not dyn:
            strata[STRATA_NAMES[0]].append(mid)
        elif not over and dyn:
            strata[STRATA_NAMES[1]].append(mid)
        elif over and not dyn:
            strata[STRATA_NAMES[2]].append(mid)
        else:
            strata[STRATA_NAMES[3]].append(mid)

    repro_exploratory: List[str] = []
    repro_confirmation: List[str] = []
    new_confirmation: List[str] = []
    breakdown: Dict[str, Dict[str, object]] = {}
    for sname in STRATA_NAMES:
        ranked = sorted(strata[sname], key=rank_key)
        e_m = ranked[EXISTING_EXPLORATORY]
        c_m = ranked[EXISTING_CONFIRMATION]
        n_m = ranked[NEW_CONFIRMATION]
        repro_exploratory.extend(e_m)
        repro_confirmation.extend(c_m)
        new_confirmation.extend(n_m)
        breakdown[sname] = {
            "eligible_in_stratum": len(ranked),
            "reproduced_exploratory_3": e_m,
            "reproduced_confirmation_9": c_m,
            "new_confirmation_9_ranks_12_to_20": n_m,
            "new_cohort_short_of_9": max(0, 9 - len(n_m)),
        }

    # Cross-check against the committed manifest
    man_path = REPO_ROOT / "results" / "alibaba_stage0" / "v2018_cohort_manifest.json"
    with man_path.open("r", encoding="utf-8") as f:
        man = json.load(f)
    man_exp = list(man["exploratory_machines"])
    man_conf = list(man["confirmation_machines"])
    checks = {
        "committed_eligible_machines": man["eligible_machines"],
        "reproduced_eligible_machines": len(eligible),
        "eligible_count_matches": len(eligible) == man["eligible_machines"],
        "committed_median_rows_threshold_85pct": man["median_rows_threshold_85pct"],
        "reproduced_median_rows_threshold_85pct": min_required_rows,
        "row_threshold_matches": min_required_rows == man["median_rows_threshold_85pct"],
        "committed_median_peak_cpu_request_split": man["median_peak_cpu_request_split"],
        "reproduced_median_peak_cpu_request_split": med_creq,
        "cpu_split_matches": float(med_creq) == float(man["median_peak_cpu_request_split"]),
        "exploratory_matches": sorted(repro_exploratory) == sorted(man_exp),
        "confirmation_matches": sorted(repro_confirmation) == sorted(man_conf),
        "committed_excluded_reasons": man["excluded_reasons"],
        "reproduced_excluded_reasons": excluded,
        "excluded_reasons_match": excluded == man["excluded_reasons"],
    }
    existing48 = set(man_exp) | set(man_conf)
    checks["new_cohort_size"] = len(new_confirmation)
    checks["new_cohort_disjoint_from_existing_48"] = len(
        existing48 & set(new_confirmation)
    ) == 0
    checks["new_cohort_overlap_count"] = len(existing48 & set(new_confirmation))
    checks["new_cohort_all_eligible"] = all(m in set(eligible) for m in new_confirmation)

    archive_hashes = {}
    for a in sorted(p.name for p in RAW.glob("*.tar.gz")):
        h = hashlib.sha256()
        with (RAW / a).open("rb") as fh:
            for blk in iter(lambda: fh.read(1 << 22), b""):
                h.update(blk)
        archive_hashes[a] = {"sha256": h.hexdigest(), "bytes": (RAW / a).stat().st_size}

    out = {
        "governance_label": "INDEPENDENT_STAGE0_REPRODUCTION_AND_NEW_COHORT",
        "pre_registered_rule": {
            "eligibility": {
                "status_using_throughout": True,
                "min_ts_max": MIN_TS_MAX,
                "max_ts_min": MAX_TS_MIN,
                "row_density_fraction_of_median": ROW_DENSITY_FRACTION,
            },
            "rank_seed": f"{RANK_SEED}<machine_id>",
            "new_cohort_ranks_per_stratum": "[12:21]",
        },
        "archives_verified_here": archive_hashes,
        "machine_meta": {
            "rows": mm_rows,
            "machines": mm_machines,
            "non_using_machines": len(non_using),
        },
        "machine_usage_machines": len(mu),
        "median_rows": med_rows,
        "min_required_rows": min_required_rows,
        "eligible_machines": len(eligible),
        "excluded_reasons": excluded,
        "median_peak_cpu_request_split": med_creq,
        "strata_breakdown": breakdown,
        "reproduction_checks": checks,
        "new_confirmation_cohort_36": new_confirmation,
        "wall_clock_seconds": round(time.perf_counter() - t_start, 1),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(checks, indent=2))
    print(f"new cohort ({len(new_confirmation)}): {new_confirmation}")


if __name__ == "__main__":
    main()
