"""AST segment extraction and comparison.

A *segment* is one top-level definition, one method of a top-level class, or
one non-definition statement in a class body, identified by its qualified name
and carried as its verbatim source slice (decorators included).

Segment-level comparison exists so that a file which must accept new features
can still refuse changes to what is frozen. Byte comparison of a whole file
cannot express that; a diff of the file cannot either, because a diff treats an
added method and an edited method alike.
"""
from __future__ import annotations

import ast
import hashlib
from typing import Dict, List, Tuple

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _slice(lines: List[str], node: ast.AST) -> str:
    decorators = getattr(node, "decorator_list", []) or []
    start = decorators[0].lineno if decorators else node.lineno
    return "\n".join(lines[start - 1 : node.end_lineno])


def segments(src: str) -> Tuple[Dict[str, str], Tuple[str, ...]]:
    """Return ({qualified_name: source_slice}, module_level_statement_slices).

    Class-body statements that are not definitions (docstrings, dataclass field
    declarations, class constants) are keyed by their ordinal within the class,
    so that losing one is detected even though it has no name.
    """
    lines = src.splitlines()
    tree = ast.parse(src)
    segs: Dict[str, str] = {}
    module_level: List[str] = []
    for node in tree.body:
        if not isinstance(node, _DEFS):
            module_level.append(_slice(lines, node))
            continue
        segs[node.name] = _slice(lines, node)
        if isinstance(node, ast.ClassDef):
            for ordinal, member in enumerate(node.body):
                if isinstance(member, _DEFS):
                    segs[f"{node.name}.{member.name}"] = _slice(lines, member)
                else:
                    segs[f"{node.name}::stmt[{ordinal}]"] = _slice(lines, member)
    return segs, tuple(module_level)


def digests(src: str) -> Dict[str, str]:
    segs, _ = segments(src)
    return {k: hashlib.sha256(v.encode("utf-8")).hexdigest()[:16] for k, v in segs.items()}


def compare(base_src: str, live_src: str) -> Dict[str, object]:
    """Frozen-segment comparison of `live_src` against `base_src`.

    `additive_only` is True exactly when no segment that existed at the baseline
    was modified or removed and no module-level statement was lost. Added
    segments and added module-level statements never make it False -- that is
    the whole point of the rule.
    """
    base_segs, base_mod = segments(base_src)
    live_segs, live_mod = segments(live_src)
    live_mod_set = set(live_mod)
    base_mod_set = set(base_mod)
    modified = sorted(n for n, s in base_segs.items() if n in live_segs and live_segs[n] != s)
    removed = sorted(n for n in base_segs if n not in live_segs)
    added = sorted(n for n in live_segs if n not in base_segs)
    lost_statements = [s for s in base_mod if s not in live_mod_set]
    return {
        "n_frozen_segments": len(base_segs),
        "modified_frozen_segments": modified,
        "removed_frozen_segments": removed,
        "added_segments": added,
        "module_level_statements_lost": lost_statements,
        "module_level_statements_added": [s for s in live_mod if s not in base_mod_set],
        "additive_only": not (modified or removed or lost_statements),
    }
