"""Independent verification harness for NSAD V5.2.1 x Phase 2 (context-conditioned normality).

Written from scratch for the independent verification recorded in
`doc/preregistrations/nsad_v521_phase2_independent_verification.md`.

Governance:
  * Does NOT import, call or reuse any module under `context_conditioned_nsad/experiments/`.
  * Does NOT modify the frozen `v5.2.1` math core, the frozen tag, or any committed result.
  * Uses only the public surface of `context_conditioned_nsad.engine`, exactly as a third-party
    integrator would, plus independently generated synthetic streams.
"""
