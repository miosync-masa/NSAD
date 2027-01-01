"""On-demand measurements for a quiescent context-conditioned engine."""

import sys

from context_conditioned_nsad.engine import ContextConditionedNSADEngine


def unseen_tag_memory(engine: ContextConditionedNSADEngine) -> dict[str, int]:
    """Estimate the Python bytes reachable from this engine's unseen/thin tag counts.

    Call between updates with exclusive access. One pass over K tags uses scratch
    space proportional to the number of distinct count objects. Sharing is
    accounted for within this dictionary only. The result includes its shallow
    size even when empty and does not measure incremental RSS or ownership.
    """
    counts = engine.unseen_tag_counts
    dict_bytes = sys.getsizeof(counts)
    key_bytes = value_bytes = repeated_value_bytes = 0
    seen_values: set[int] = set()
    for tag, count in counts.items():
        # str keys are unique and cannot alias int values. Equal counts can
        # be distinct objects. The dictionary keeps them alive for this scan.
        key_bytes += sys.getsizeof(tag)
        size = sys.getsizeof(count)
        identity = id(count)
        if identity in seen_values:
            repeated_value_bytes += size
        else:
            seen_values.add(identity)
            value_bytes += size

    return {
        "tag_count": len(counts),
        "dict_bytes": dict_bytes,
        "key_bytes": key_bytes,
        "value_bytes": value_bytes,
        "unique_value_objects": len(seen_values),
        "repeated_value_refs": len(counts) - len(seen_values),
        "repeated_value_bytes": repeated_value_bytes,
        "total_bytes": dict_bytes + key_bytes + value_bytes,
    }
