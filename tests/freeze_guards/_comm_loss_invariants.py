"""Structural invariants of the communication-outage handling (V5.2.2).

These express what the V5.2.2 patch established, rather than pinning the bytes
that happen to express it:

  I1  the outage predicate is exactly the frozen decision;
  I2  the outage block and the watermark update both run BEFORE the non-finite
      feature early-return, and AFTER the non-finite timestamp guard;
  I3  (behavioural, see `test_comm_loss_invariants.py`) a post-outage NaN
      recovery row records both statuses, and an interval exactly equal to the
      threshold does not fire.

Stating them structurally is what lets a new feature append to `process_chunk`
without tripping the guard, while a reverted or re-tuned outage decision still
fails. A byte pin cannot tell those two apart; a diff cannot either.
"""
from __future__ import annotations

import ast
from typing import Dict, List, Optional

PASS1_MARKERS = ("_last_frame_id", "_last_timestamp", "comm_loss_dt_threshold")


def _method(src: str, class_name: str, method_name: str) -> ast.AST:
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == method_name:
                    return member
    raise AssertionError(f"{class_name}.{method_name} not found")


def find_pass1_loop(method: ast.AST) -> ast.For:
    """The per-row operational validation loop inside `process_chunk`."""
    candidates = [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.For)
        and all(marker in ast.unparse(node) for marker in PASS1_MARKERS)
    ]
    if not candidates:
        raise AssertionError("no per-row loop mentioning the outage watermark was found")
    # The innermost such loop is the row loop; an enclosing loop would contain it.
    candidates.sort(key=lambda n: n.end_lineno - n.lineno)
    return candidates[0]


def statement_roles(loop: ast.For) -> Dict[str, Optional[int]]:
    """Index, within the loop body, of each statement the invariants refer to.

    `None` means the statement was not found, which the test reports as a
    failure rather than passing vacuously.
    """
    roles: Dict[str, Optional[int]] = {
        "nonfinite_timestamp_guard": None,
        "duplicate_or_out_of_order_guard": None,
        "comm_loss_block": None,
        "watermark_frame_id": None,
        "watermark_timestamp": None,
        "nonfinite_feature_early_return": None,
    }
    for index, stmt in enumerate(loop.body):
        text = ast.unparse(stmt)
        if isinstance(stmt, ast.If):
            test = ast.unparse(stmt.test)
            if "isfinite" in test and "comm_loss_dt_threshold" not in text and roles["nonfinite_timestamp_guard"] is None:
                roles["nonfinite_timestamp_guard"] = index
                continue
            if "comm_loss_dt_threshold" in text and roles["comm_loss_block"] is None:
                roles["comm_loss_block"] = index
                continue
            if ("REJECTED_DUPLICATE" in text or "REJECTED_OUT_OF_ORDER" in text) and roles[
                "duplicate_or_out_of_order_guard"
            ] is None:
                roles["duplicate_or_out_of_order_guard"] = index
                continue
            if (
                "UNOBSERVABLE_MISSING" in text
                and "finite_rows" in test
                and roles["nonfinite_feature_early_return"] is None
            ):
                roles["nonfinite_feature_early_return"] = index
                continue
        if isinstance(stmt, ast.Assign):
            target = ast.unparse(stmt.targets[0])
            if target.endswith("_last_frame_id") and roles["watermark_frame_id"] is None:
                roles["watermark_frame_id"] = index
            elif target.endswith("_last_timestamp") and roles["watermark_timestamp"] is None:
                roles["watermark_timestamp"] = index
    return roles


def comm_loss_predicates(src: str) -> List[str]:
    """Every `if` test in the file that mentions the outage threshold."""
    return [
        ast.unparse(node.test)
        for node in ast.walk(ast.parse(src))
        if isinstance(node, ast.If) and "comm_loss_dt_threshold" in ast.unparse(node.test)
    ]


def analyse(src: str, class_name: str) -> Dict[str, object]:
    method = _method(src, class_name, "process_chunk")
    loop = find_pass1_loop(method)
    roles = statement_roles(loop)
    return {
        "class": class_name,
        "loop_lineno": loop.lineno,
        "n_loop_statements": len(loop.body),
        "roles": roles,
        "predicates": comm_loss_predicates(src),
    }
