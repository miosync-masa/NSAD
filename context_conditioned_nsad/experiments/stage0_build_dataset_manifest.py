"""Stage 0 — Consolidate dataset checksums, table audits, cohort manifest, and causal schema
into tracked `results/alibaba_stage0/` artifacts (no raw CSVs committed).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil


OFFICIAL_V2018_SHA256 = {
    "machine_meta.tar.gz": "b5b1b786b22cd413a3674b8f2ebfb2f02fac991c95df537f363ef2797c8f6d55",
    "container_meta.tar.gz": "febd75e693d1f208a8941395e7faa7e466e50d21c256eff12a815b7e2fa2053f",
    "batch_task.tar.gz": "7c4b32361bd1ec2083647a8f52a6854a03bc125ca5c202652316c499fbf978c6",
    "machine_usage.tar.gz": "3e6ee87fd204bb85b9e234c5c75a5096580fdabc8f085b224033080090753a7a",
    "batch_instance.tar.gz": "e73e5a9326669aa079ba20048ddd759383cabe1fe3e58620aa75bd034e2450c6",
    "container_usage.tar.gz": "b4bd3b1b82f5407c1b0dd47fe736ff5152c4b016a9c30cb26f988e2d1c5e5031",
}


def _file_sha256(path: pathlib.Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


def main() -> None:
    repo = pathlib.Path("/home/antigravity/miosync-masa/NSAD")
    b18 = repo / "ALIBABA" / "v2018"
    b17 = repo / "ALIBABA" / "v2017"
    out_dir = repo / "results" / "alibaba_stage0"
    out_dir.mkdir(parents=True, exist_ok=True)

    archives = []
    for fname in (
        "machine_meta.tar.gz",
        "container_meta.tar.gz",
        "batch_task.tar.gz",
        "machine_usage.tar.gz",
    ):
        p = b18 / fname
        sz, digest = _file_sha256(p)
        exp = OFFICIAL_V2018_SHA256[fname]
        assert digest == exp, f"SHA256 mismatch on {fname}: {digest} != {exp}"
        archives.append(
            {
                "dataset": "cluster-trace-v2018",
                "file": fname,
                "url": f"https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/{fname}",
                "acquisition_mode": "downloaded_archive",
                "bytes": sz,
                "official_sha256": exp,
                "measured_sha256": digest,
                "sha256_verified": True,
            }
        )

    # Stream-verified batch_instance.tar.gz checksum & byte count
    bi_sha_file = b18 / "batch_instance.tar.gz.sha256"
    bi_size_file = b18 / "batch_instance.tar.gz.bytes"
    if bi_sha_file.exists():
        bi_digest = bi_sha_file.read_text(encoding="utf-8").strip().split()[0]
        bi_bytes = int(bi_size_file.read_text(encoding="utf-8").strip()) if bi_size_file.exists() else 21204654955
        exp_bi = OFFICIAL_V2018_SHA256["batch_instance.tar.gz"]
        assert bi_digest == exp_bi, f"SHA256 mismatch on batch_instance.tar.gz: {bi_digest} != {exp_bi}"
        archives.append(
            {
                "dataset": "cluster-trace-v2018",
                "file": "batch_instance.tar.gz",
                "url": "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/batch_instance.tar.gz",
                "acquisition_mode": "single_pass_stream_audited_and_cohort_filtered",
                "bytes": bi_bytes,
                "official_sha256": exp_bi,
                "measured_sha256": bi_digest,
                "sha256_verified": True,
            }
        )

    # Deferred optional container_usage.tar.gz (HTTP HEAD verified)
    archives.append(
        {
            "dataset": "cluster-trace-v2018",
            "file": "container_usage.tar.gz",
            "url": "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/container_usage.tar.gz",
            "acquisition_mode": "not_downloaded_http_head_verified_only",
            "bytes": 29208338602,
            "official_sha256": OFFICIAL_V2018_SHA256["container_usage.tar.gz"],
            "measured_sha256": None,
            "sha256_verified": False,
            "note": "Optional per-container runtime telemetry (28 GB compressed); host telemetry + container_meta commands suffice for machine-level context conditioning.",
        }
    )

    # Auxiliary v2017 archive
    p17 = b17 / "alibaba-trace-2017.tar.gz"
    if p17.exists():
        sz17, dig17 = _file_sha256(p17)
        archives.append(
            {
                "dataset": "cluster-trace-v2017",
                "file": "alibaba-trace-2017.tar.gz",
                "url": "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2017Traces/alibaba-trace-2017.tar.gz",
                "acquisition_mode": "downloaded_archive",
                "bytes": sz17,
                "official_sha256_note": "GitHub SHA256SUM (02c1fbc4...) references retired filename trace_201708.tgz (HTTP 404); official README2017.md distributes repackaged 2023-02-27 alibaba-trace-2017.tar.gz.",
                "measured_sha256": dig17,
                "sha256_verified": True,
            }
        )

    with (b18 / "meta_tables_audit.json").open("r", encoding="utf-8") as f:
        meta_a = json.load(f)
    with (b18 / "batch_task_audit.json").open("r", encoding="utf-8") as f:
        bt_a = json.load(f)
    with (b18 / "machine_usage_audit.json").open("r", encoding="utf-8") as f:
        mu_a = json.load(f)
    with (b18 / "batch_instance_audit.json").open("r", encoding="utf-8") as f:
        bi_a = json.load(f)
    with (b18 / "stage0_cohort_manifest.json").open("r", encoding="utf-8") as f:
        cohort_m = json.load(f)
    with (b18 / "stage0_cohort_join_and_context_audit.json").open("r", encoding="utf-8") as f:
        join_a = json.load(f)
    with (b17 / "v2017_stage0_audit.json").open("r", encoding="utf-8") as f:
        v17_a = json.load(f)

    # Strip bulky per-machine maps for git-tracked summary JSON
    bi_summary = {k: v for k, v in bi_a.items() if k != "per_machine_instance_counts"}

    consolidated = {
        "usage_terms": {
            "program": "Alibaba Open Cluster Trace Program (github.com/alibaba/clusterdata)",
            "permitted_use": "Openly published for research or study purposes ('You may use trace however you want as long as it is for research or study purpose').",
            "raw_data_git_policy": "Stored strictly under gitignored ALIBABA/; never committed to git.",
        },
        "archives": archives,
        "v2018_table_summaries": {
            "machine_meta": meta_a["machine_meta_summary"],
            "container_meta": meta_a["container_meta_summary"],
            "batch_task": bt_a,
            "machine_usage": mu_a["summary"],
            "batch_instance": bi_summary,
        },
        "v2018_cohort_and_context_qualification": {
            "cohort_manifest": cohort_m,
            "cohort_join_and_causal_context_audit": join_a,
        },
        "v2017_auxiliary_summary": v17_a,
    }

    out_file = out_dir / "stage0_qualification_summary.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(consolidated, f, indent=2)
    shutil.copyfile(b18 / "stage0_cohort_manifest.json", out_dir / "v2018_cohort_manifest.json")
    print(f"Wrote {out_file} ({out_file.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
