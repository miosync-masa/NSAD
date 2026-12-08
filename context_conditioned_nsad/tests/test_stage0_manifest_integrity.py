"""Stage 0 dataset manifest & pre-registered cohort governance tests."""
from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
STAGE0_JSON = REPO_ROOT / "results" / "alibaba_stage0" / "stage0_qualification_summary.json"
COHORT_JSON = REPO_ROOT / "results" / "alibaba_stage0" / "v2018_cohort_manifest.json"


def test_stage0_archives_sha256_and_disjoint_cohorts():
    if not STAGE0_JSON.exists():
        pytest.skip("Stage 0 summary JSON not yet generated")

    with STAGE0_JSON.open("r", encoding="utf-8") as f:
        s0 = json.load(f)
    with COHORT_JSON.open("r", encoding="utf-8") as f:
        cm = json.load(f)

    verified_v18 = {
        a["file"]: a
        for a in s0["archives"]
        if a["dataset"] == "cluster-trace-v2018" and a["sha256_verified"]
    }
    for req in (
        "machine_meta.tar.gz",
        "container_meta.tar.gz",
        "batch_task.tar.gz",
        "machine_usage.tar.gz",
        "batch_instance.tar.gz",
    ):
        assert req in verified_v18, f"Missing SHA256 verification for {req}"
        assert verified_v18[req]["measured_sha256"] == verified_v18[req]["official_sha256"]

    exp_m = set(cm["exploratory_machines"])
    conf_m = set(cm["confirmation_machines"])
    assert len(exp_m) == 12
    assert len(conf_m) == 36
    assert exp_m.isdisjoint(conf_m), "Exploratory and confirmation cohorts must be strictly disjoint!"
    assert "m_2739" not in exp_m and "m_2739" not in conf_m, "IMPORT_INSTALLING machine must be excluded"
