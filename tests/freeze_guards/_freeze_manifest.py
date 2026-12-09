"""Single source of truth for every frozen identity this repository claims.

Every digest below is a sha256 prefix of a file **as committed at the pinned
commit**, not of the working tree. `test_release_provenance.py` verifies each
one against git, so a constant here cannot drift away from the release it
names, and a later release cannot silently inherit an earlier release's label.

Nothing here is a production default or a mathematical definition.
"""
from __future__ import annotations

from typing import Dict, Tuple

CORE_ENGINE = "lambda3_detector/gate2/streaming_engine.py"
CONTEXT_ENGINE = "context_conditioned_nsad/engine.py"

# --------------------------------------------------------------- releases
# name -> (commit, {path: sha256[:16]})
RELEASES: Dict[str, Tuple[str, Dict[str, str]]] = {
    "v5.2": (
        "44ad3bfb4120e32b92b086f3521504468e12f8dc",
        {CORE_ENGINE: "8e0d1b51f7434a15"},
    ),
    "v5.2.1": (
        "24d47b395d2add8e4791f4c248a885f44d0684e7",
        {CORE_ENGINE: "bb128468f909ccb8"},
    ),
    # The V5.2.2 freeze candidate: PR #46's communication-outage event ordering
    # patch, merged into main as ae1edc1. `context_conditioned_nsad/` does not
    # exist at v5.2.1, so this commit -- not the v5.2.1 tag -- is the freeze
    # baseline for the Phase 2 engine.
    "v5.2.2-candidate": (
        "ae1edc16d8b7238677fcf6f7ea28aaeb8de83288",
        {CORE_ENGINE: "43c954344de063f6", CONTEXT_ENGINE: "67503ad32ead72f9"},
    ),
}

#: Tags that must keep pointing at the commit their release was cut from.
PINNED_TAGS: Dict[str, str] = {
    "v5.2-frozen": "44ad3bfb4120e32b92b086f3521504468e12f8dc",
    "v5.2.1": "24d47b395d2add8e4791f4c248a885f44d0684e7",
}

#: Modules that must be byte-identical to `v5.1-frozen` for the V5.1 batch
#: oracle used by the V5.2/V5.2.1 QA suites to remain a valid oracle.
V51_FROZEN_MODULES: Dict[str, str] = {
    "lambda3_detector/gate2/ortho_cusum.py": "73502639a52be83b",
    "lambda3_detector/gate2/spatial_moment.py": "b64de7e6e1837b4b",
    "lambda3_detector/gate2/episode_triage.py": "30dfb58c25acedd6",
    "lambda3_detector/gate2/direct_structural.py": "142df04c078189f0",
}
V51_FROZEN_COMMIT = "23565560c13d93a836f803e616cac51e12c644ab"  # v5.1-frozen

# ------------------------------------------------------- frozen tree rules
#: Working-tree byte-freeze baseline for the V5.2.2 freeze target.
#: Compared over the file set that existed at the baseline: a baseline file may
#: not be modified or deleted; a NEW module may be added and is reported.
V522_TREE_BASELINE = "ae1edc16d8b7238677fcf6f7ea28aaeb8de83288"
V522_TREE_PREFIXES: Tuple[str, ...] = ("lambda3_detector", "phase2_embedded")

#: Working-tree byte-freeze baseline for the V5.2.1 lineage. Identical rules,
#: with one declared carve-out: the core engine, whose V5.2.1 lineage is checked
#: per AST segment instead (see SEGMENT_FROZEN) because PR #46 deliberately
#: changed `NSADStreamingEngine.process_chunk`.
V521_TREE_BASELINE = "24d47b395d2add8e4791f4c248a885f44d0684e7"
V521_TREE_PREFIXES: Tuple[str, ...] = ("lambda3_detector", "phase2_embedded")
V521_TREE_CARVE_OUTS: Tuple[str, ...] = (CORE_ENGINE,)

# ---------------------------------------------------- segment freeze rules
#: path -> (baseline commit, segments allowed to differ from that baseline)
#:
#: A segment not listed as allowed must be byte-identical to the baseline.
#: Segments may be ADDED freely -- that is how a new feature lands without
#: being mistaken for a change to a frozen target.
SEGMENT_FROZEN: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    # V5.2.1 lineage of the core engine. PR #46 changed exactly one method.
    CORE_ENGINE: (
        "24d47b395d2add8e4791f4c248a885f44d0684e7",
        ("NSADStreamingEngine", "NSADStreamingEngine.process_chunk"),
    ),
    # INTEGRATION BRANCH ONLY -- NOT FOR MERGE.
    #
    # On the V5.2.2 candidate this is pinned to ae1edc16d8b72386, which is the
    # correct freeze baseline for the outage patch. P1-A (PR #51) deliberately
    # edits three segments of this file, so on an integrated tree that pin is
    # red for a declared reason -- and a guard that is red for a declared reason
    # can no longer tell a declared edit from an undeclared one. Re-pinning to
    # the integration merge restores that discrimination, and is the action the
    # owning team must take explicitly when P1-A is accepted.
    CONTEXT_ENGINE: (
        "fd034cba7a5569badd2673801eb09da9c82b6a3d",
        (),
    ),
}

# ------------------------------------------- communication-outage invariants
#: The outage predicate, as `ast.unparse` renders it. Checked in BOTH engines.
#: This survives unrelated additive edits to `process_chunk` while refusing any
#: change to the decision itself -- including a comparison operator swap.
COMM_LOSS_PREDICATE = (
    "dt > self.comm_loss_dt_threshold or id_gap > "
    "max(3, int(round(self.comm_loss_dt_threshold / self.expected_dt)))"
)

#: Engines carrying the Pass-1 operational validation loop.
ENGINES_WITH_COMM_LOSS: Tuple[str, ...] = (CORE_ENGINE, CONTEXT_ENGINE)

# ----------------------------------------------------- P1b baseline (C2)
#: The P1b verification baseline. Pinned by commit id, never by branch name:
#: `exp/carbon-context-conditioned-nsad` was deleted, which turned the guard
#: that depended on it into a guard that always failed and therefore never
#: guarded anything.
P1B_BASELINE_COMMIT = "5a09063bd9e329dfe5decdfc31455202e160e850"
P1B_BASELINE_SHORT = "5a09063"
P1B_BASELINE_PATHS: Tuple[str, ...] = (
    "lambda3_detector",
    "phase2_embedded",
    "context_conditioned_nsad/experiments/run_stage2_response_sensitivity.py",
    "results/alibaba_context/stage2_response_probes.json",
    "results/alibaba_context/v2018_confirmation_summary.json",
    "results/alibaba_context/v2018_exploratory_pilot.json",
    "results/alibaba_context/v2017_fault_evaluation.json",
    "results/alibaba_context/v2018_rate_space_diagnostic.json",
    "doc/explorations/alibaba_context_conditioned_nsad_results.md",
    "doc/explorations/alibaba_stage0_data_qualification.md",
)
#: Paths under P1B_BASELINE_PATHS whose V5.2.2 change is intended.
P1B_CARVE_OUTS: Tuple[str, ...] = (CORE_ENGINE,)

# -------------------------------- cross-checks against the legacy fixtures
#: (module, attribute, expected value, what the value actually means)
#:
#: The legacy fixtures keep their constant names for backward compatibility.
#: These rows pin what each name currently holds, so that the V5.2.1 digest and
#: the V5.2.2 digest can never again be confused for one another unnoticed.
LEGACY_FIXTURE_PINS = (
    (
        "tests.gate2.experiments._v52_fixture",
        "V52_FROZEN_STREAMING_DIGEST",
        "8e0d1b51f7434a15",
        "core engine at v5.2-frozen",
    ),
    (
        "tests.gate2.experiments._v52_fixture",
        "V521_FROZEN_STREAMING_DIGEST",
        "bb128468f909ccb8",
        "core engine at v5.2.1 (retained for provenance; asserted here)",
    ),
    (
        "tests.gate2.experiments._v521_fixture",
        "V521_FROZEN_STREAMING_DIGEST",
        "bb128468f909ccb8",
        "core engine at v5.2.1 (retained for provenance; asserted here)",
    ),
    (
        "tests.gate2.experiments._v521_fixture",
        "V521_STREAMING_DIGEST",
        "43c954344de063f6",
        "core engine at the V5.2.2 candidate -- MISNAMED: despite the V521 "
        "prefix this is the V5.2.2 byte pin, so assert_v521_pinned() certifies "
        "V5.2.2 bytes. Use V522_STREAMING_DIGEST in new work.",
    ),
)
