"""Gate 2 — the second-stage diagnostic, developed as an independent extension.

The frozen NSAD engine is not imported from here and is not affected by anything
in this package. Nothing in this package is wired into the streaming scorers.
"""

from .direct_structural import (
    DirectStructuralDiagnosis,
    DirectStructuralVerdict,
    diagnose_direct,
)

__all__ = ['DirectStructuralDiagnosis', 'DirectStructuralVerdict', 'diagnose_direct']
