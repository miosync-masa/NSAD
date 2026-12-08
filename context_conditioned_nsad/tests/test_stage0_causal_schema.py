"""Stage 0 regression tests for causal schema governance and frozen V5.2.1 immutability."""
from __future__ import annotations

import pathlib
import subprocess

import numpy as np
import pytest

from context_conditioned_nsad.causal_schema import (
    CAUSAL_COMMAND_AT_T,
    CAUSAL_COMPLETION_EDGE_AT_T,
    EX_POST_FORBIDDEN,
    TELEMETRY_OBSERVABLE_AT_T,
    V2018_COLUMN_SPECS,
    VALID_AVAILABILITY_CLASSES,
    assert_column_causal_admissible,
    sanitize_v2018_telemetry_row,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_frozen_v521_core_is_completely_untouched():
    """Verify `v5.2.1` tag immutability and zero diff on all mathematical observer modules."""
    import ast

    tag_rev = subprocess.run(
        ["git", "rev-parse", "v5.2.1^{commit}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert tag_rev.stdout.strip() == "24d47b395d2add8e4791f4c248a885f44d0684e7"

    res_py = subprocess.run(
        [
            "git",
            "diff",
            "v5.2.1",
            "--",
            ":(glob)lambda3_detector/**/*.py",
            ":(exclude)lambda3_detector/gate2/streaming_engine.py",
            "phase2_embedded",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_py.stdout == "", f"Frozen v5.2.1 mathematical core modified:\n{res_py.stdout}"

    # Inside streaming_engine.py, every top-level definition except NSADStreamingEngine
    # (and every method on NSADStreamingEngine except process_chunk) must match v5.2.1 verbatim.
    frozen_src = subprocess.run(
        ["git", "show", "v5.2.1:lambda3_detector/gate2/streaming_engine.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    live_src = (REPO_ROOT / "lambda3_detector/gate2/streaming_engine.py").read_text(encoding="utf-8")
    frozen_lines = frozen_src.splitlines()
    live_lines = live_src.splitlines()
    frozen_ast = ast.parse(frozen_src)
    live_ast = ast.parse(live_src)

    def _slice_node(lines: list[str], node: ast.AST) -> str:
        start = getattr(node, "decorator_list", [])
        s_line = start[0].lineno if start else node.lineno
        return "\n".join(lines[s_line - 1 : node.end_lineno])

    frozen_top = {getattr(n, "name", f"#{idx}"): n for idx, n in enumerate(frozen_ast.body)}
    live_top = {getattr(n, "name", f"#{idx}"): n for idx, n in enumerate(live_ast.body)}
    assert list(frozen_top.keys()) == list(live_top.keys())
    for name, f_node in frozen_top.items():
        l_node = live_top[name]
        if name != "NSADStreamingEngine":
            assert _slice_node(frozen_lines, f_node) == _slice_node(live_lines, l_node), (
                f"Mathematical/stateful component {name} modified in streaming_engine.py"
            )
        else:
            f_methods = {getattr(m, "name", f"#{i}"): m for i, m in enumerate(f_node.body)}
            l_methods = {getattr(m, "name", f"#{i}"): m for i, m in enumerate(l_node.body)}
            assert list(f_methods.keys()) == list(l_methods.keys())
            for m_name, fm in f_methods.items():
                if m_name != "process_chunk":
                    assert _slice_node(frozen_lines, fm) == _slice_node(live_lines, l_methods[m_name]), (
                        f"NSADStreamingEngine.{m_name} modified"
                    )

    res_main = subprocess.run(
        [
            "git",
            "diff",
            "origin/main",
            "--",
            "phase2_embedded",
            "results",
            ":(exclude)results/alibaba_stage0",
            ":(exclude)results/alibaba_context",
            ":(exclude)results/independent_verification",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_main.stdout == "", f"Frozen baseline directories modified vs origin/main:\n{res_main.stdout}"


def test_every_v2018_column_has_valid_causal_classification():
    expected_counts = {
        "v2018.machine_meta": 7,
        "v2018.machine_usage": 9,
        "v2018.container_meta": 8,
        "v2018.batch_task": 9,
        "v2018.batch_instance": 14,
    }
    by_table: dict[str, list[int]] = {k: [] for k in expected_counts}
    for spec in V2018_COLUMN_SPECS:
        assert spec.availability in VALID_AVAILABILITY_CLASSES
        by_table[spec.table].append(spec.index)

    for tbl, cnt in expected_counts.items():
        assert sorted(by_table[tbl]) == list(range(cnt)), f"Incomplete schema coverage for {tbl}"


def test_ex_post_columns_are_strictly_rejected():
    forbidden = [
        ("v2018.batch_task", "status"),
        ("v2018.batch_task", "end_time"),
        ("v2018.batch_instance", "status"),
        ("v2018.batch_instance", "total_seq_no"),
        ("v2018.batch_instance", "cpu_avg"),
        ("v2018.batch_instance", "cpu_max"),
        ("v2018.batch_instance", "mem_avg"),
        ("v2018.batch_instance", "mem_max"),
    ]
    for tbl, col in forbidden:
        with pytest.raises(PermissionError, match="EX_POST_FORBIDDEN"):
            assert_column_causal_admissible(tbl, col)

    # Admissible causal columns must pass
    admissible = [
        ("v2018.batch_task", "plan_cpu"),
        ("v2018.batch_task", "plan_mem"),
        ("v2018.batch_task", "task_type"),
        ("v2018.batch_task", "instance_num"),
        ("v2018.batch_instance", "start_time"),
        ("v2018.batch_instance", "seq_no"),
        ("v2018.container_meta", "cpu_request"),
        ("v2018.container_meta", "status"),
    ]
    for tbl, col in admissible:
        assert_column_causal_admissible(tbl, col)


def test_batch_instance_end_time_is_completion_edge_not_a_priori():
    lookup = {(s.table, s.column): s for s in V2018_COLUMN_SPECS}
    spec = lookup[("v2018.batch_instance", "end_time")]
    assert spec.availability == CAUSAL_COMPLETION_EDGE_AT_T
    assert lookup[("v2018.batch_instance", "start_time")].availability == CAUSAL_COMMAND_AT_T
    assert lookup[("v2018.machine_usage", "cpu_util_percent")].availability == TELEMETRY_OBSERVABLE_AT_T


def test_sentinel_values_map_to_nan_never_numeric():
    # Raw row with empty mem_gps/mkpi and invalid disk_io_percent=-1 or 101
    r_neg1 = ("41", "92", "", "", "43.04", "33.08", "-1")
    x5 = sanitize_v2018_telemetry_row(r_neg1, use_all_7=False)
    assert x5.shape == (5,)
    assert np.all(np.isfinite(x5[:4]))
    assert np.isnan(x5[4]), "-1 sentinel on disk_io_percent must map to NaN"

    r_101 = ("41", "92", "12.5", "350", "43.04", "33.08", "101")
    x7 = sanitize_v2018_telemetry_row(r_101, use_all_7=True)
    assert x7.shape == (7,)
    assert x7[3] == 350.0, "mkpi > 100 is physically valid (cache misses per 1k instructions)"
    assert np.isnan(x7[6]), "101 sentinel on disk_io_percent must map to NaN"
