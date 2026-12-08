"""External Context-Conditioned Reference Selection & Command-Response Layer for NSAD V5.2.1.

Isolated experimental package (`exp/carbon-context-conditioned-nsad`):
  - Wraps the officially frozen `lambda3_detector` (`v5.2.1` / `24d47b3`) without modifying
    any core mathematical operator, threshold formula, or existing evaluation artifact.
  - Separates known a priori causal operating commands (`c_t`) from telemetry responses (`x_t`),
    implementing the Phase 2 (`phase2_embedded/`) conditioning principle `p_N(x_t | c_t)`
    for production server clusters (Alibaba Cluster Trace v2018 primary, v2017 auxiliary).
"""
