"""Gate 2 — the second-stage diagnostic, developed as an independent extension.

The frozen NSAD engine is not imported from here and is not affected by anything
in this package. Nothing in this package is wired into the streaming scorers.

Three channels, reported side by side and never fused into a severity:

* **A Equipment Health** -- `direct_structural`: is the equipment deviating?
* **B Reference Health** -- `reference_health`: is the reference sufficient to judge it?
* **C Diagnostic Health** -- did the computation itself succeed and mean what it says?
  Its first registered case and fix are the analysis cache keyed on input shape
  alone (`gate2_stage1_audit.md` sections 9.7 and 10.2).

A and B carry separate hold states on purpose. `direct_structural.HOLD`
means Gate 2a's own axis reference is thin; `ReferenceHealthReport.holds_channel_a`
means the upstream reference budget of a node is inadequate. They must not
collapse into one label.
"""

from .arms import (
    ARMS,
    M0,
    M1,
    M2,
    M3,
    M4,
    SUPPRESSING_ARMS,
    AlarmRecord,
    ArmResult,
    run_all_arms,
    run_arm,
)
from .combined import (
    CHANNEL_A,
    CHANNEL_B,
    CHANNEL_C,
    CHANNELS,
    HOLD_AXIS_REFERENCE_THIN,
    HOLD_DIAGNOSTIC_FAILED,
    HOLD_NODE_REFERENCE_BUDGET,
    REMEDY,
    CombinedFinding,
    combine,
)
from .direct_structural import (
    DirectStructuralDiagnosis,
    DirectStructuralVerdict,
    diagnose_direct,
)
from .power import (
    GO,
    MIN_DISCORDANT_FOR_ALPHA_05,
    MISSING_IS_EVENT,
    MISSING_IS_NOT_EVENT,
    MISSING_IS_UNKNOWN,
    STOP_NO_EPISODES,
    STOP_UNDERPOWERED,
    ResolutionCheck,
    check_resolution,
    independent_episodes,
    minimum_discordant,
    sign_test_two_sided,
)
from .quadrants import (
    NON_QUADRANT,
    Q00,
    Q01,
    Q10,
    Q11,
    QUADRANTS,
    UNDECIDED,
    QuadrantTally,
    classify,
    tally,
)
from .episode_triage import (
    COMMON_MODE_LOCATION_SHIFT,
    COUPLING_CHANGE,
    DIFFERENTIAL_DRIFT,
    ISOLATED_SPIKE,
    REGIME_DISAGREEMENT_CHIMERA,
    SENSOR_VARIANCE_OR_SHIFT,
    TEMPORAL_DYNAMICS_CHANGE,
    TRANSITION_ECHO,
    TRANSITION_PLUS_DEVIATION,
    UNCLASSIFIED_ALARM,
    EpisodeDiagnosisRecord,
    EpisodeLifecycleDecision,
    diagnose_episodes,
    extract_candidate_episodes,
    simulate_episode_management,
)
from .ortho_cusum import (
    MODES as ORTHO_CUSUM_MODES,
    WAKEUP_MODES,
    OrthoCUSUMResult,
    OrthogonalComplementCUSUM,
    TwoStageOrthoCUSUM,
    TwoStageOrthoCUSUMResult,
    compute_budget_capture_curve,
    helmert_basis,
    measure_episode_notification_latency,
)
from .reference_health import (
    INSUFFICIENT,
    NOT_ASSESSED,
    QUANTITIES,
    SUFFICIENT,
    Assessment,
    ReferenceBudget,
    ReferenceHealthReport,
    Thresholds,
    assess_reference_health,
)
from .spatial_moment import (
    ESTIMATOR_MODES,
    CausalRegimeRingBuffer,
    CausalRegimeRingQuery,
    CausalRegimeStreamIndex,
    RegimeDisagreement,
    RegimeMoments,
    SpatialMomentDiagnosis,
    SpatialMomentVerdict,
)
from .streaming_engine import (
    CHECKPOINT_FORMAT_VERSION,
    IDENTITY_SCHEMA_VERSION,
    OP_COMM_LOSS_GAP,
    OP_OBSERVED_ALARM,
    OP_OBSERVED_NORMAL,
    OP_OBSERVED_UNKNOWN_REGIME,
    OP_REFERENCE_INSUFFICIENT_HOLD,
    OP_REJECTED_DUPLICATE,
    OP_REJECTED_OUT_OF_ORDER,
    OP_UNOBSERVABLE_MISSING,
    OPERATIONAL_STATUSES,
    UNOBSERVABLE_OR_HOLD_STATUSES,
    CheckpointIdentityError,
    NSADStreamingEngine,
    RetrospectiveSpanUpdate,
    StatefulEpisodeLifecycleManager,
    StatefulGate1Engine,
    StatefulTwoStageCUSUM,
    StreamingEngineChunkResult,
    StreamingObserverChunkResult,
)

__all__ = [
    'ARMS', 'M0', 'M1', 'M2', 'M3', 'M4', 'SUPPRESSING_ARMS',
    'AlarmRecord', 'ArmResult', 'run_arm', 'run_all_arms',
    'DirectStructuralDiagnosis', 'DirectStructuralVerdict', 'diagnose_direct',
    'Assessment', 'ReferenceBudget', 'ReferenceHealthReport', 'Thresholds',
    'assess_reference_health', 'QUANTITIES',
    'SUFFICIENT', 'INSUFFICIENT', 'NOT_ASSESSED',
    'QuadrantTally', 'classify', 'tally', 'QUADRANTS', 'NON_QUADRANT',
    'Q00', 'Q01', 'Q10', 'Q11', 'UNDECIDED',
    'ResolutionCheck', 'check_resolution', 'independent_episodes',
    'minimum_discordant', 'sign_test_two_sided', 'MIN_DISCORDANT_FOR_ALPHA_05',
    'GO', 'STOP_UNDERPOWERED', 'STOP_NO_EPISODES',
    'MISSING_IS_NOT_EVENT', 'MISSING_IS_UNKNOWN', 'MISSING_IS_EVENT',
    'CombinedFinding', 'combine', 'CHANNELS', 'CHANNEL_A', 'CHANNEL_B', 'CHANNEL_C',
    'HOLD_AXIS_REFERENCE_THIN', 'HOLD_NODE_REFERENCE_BUDGET',
    'HOLD_DIAGNOSTIC_FAILED', 'REMEDY',
    'ESTIMATOR_MODES', 'RegimeDisagreement',
    'CausalRegimeRingBuffer', 'CausalRegimeRingQuery', 'CausalRegimeStreamIndex',
    'RegimeMoments', 'SpatialMomentDiagnosis', 'SpatialMomentVerdict',
    'OrthogonalComplementCUSUM', 'OrthoCUSUMResult',
    'TwoStageOrthoCUSUM', 'TwoStageOrthoCUSUMResult',
    'WAKEUP_MODES', 'compute_budget_capture_curve', 'measure_episode_notification_latency',
    'ORTHO_CUSUM_MODES', 'helmert_basis',
    'EpisodeDiagnosisRecord', 'EpisodeLifecycleDecision',
    'extract_candidate_episodes', 'diagnose_episodes', 'simulate_episode_management',
    'TRANSITION_ECHO', 'TRANSITION_PLUS_DEVIATION', 'ISOLATED_SPIKE',
    'COMMON_MODE_LOCATION_SHIFT', 'SENSOR_VARIANCE_OR_SHIFT',
    'COUPLING_CHANGE', 'TEMPORAL_DYNAMICS_CHANGE', 'DIFFERENTIAL_DRIFT',
    'REGIME_DISAGREEMENT_CHIMERA', 'UNCLASSIFIED_ALARM',
    'CHECKPOINT_FORMAT_VERSION', 'IDENTITY_SCHEMA_VERSION', 'CheckpointIdentityError',
    'OPERATIONAL_STATUSES', 'UNOBSERVABLE_OR_HOLD_STATUSES',
    'OP_OBSERVED_NORMAL', 'OP_OBSERVED_ALARM', 'OP_OBSERVED_UNKNOWN_REGIME',
    'OP_REFERENCE_INSUFFICIENT_HOLD', 'OP_UNOBSERVABLE_MISSING', 'OP_COMM_LOSS_GAP',
    'OP_REJECTED_DUPLICATE', 'OP_REJECTED_OUT_OF_ORDER',
    'NSADStreamingEngine', 'StatefulGate1Engine', 'StatefulTwoStageCUSUM',
    'StatefulEpisodeLifecycleManager', 'RetrospectiveSpanUpdate',
    'StreamingObserverChunkResult', 'StreamingEngineChunkResult',
]
