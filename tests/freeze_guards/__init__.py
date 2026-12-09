"""Freeze-guard audit infrastructure.

These modules are audit infrastructure, not product code. They contain no
mathematical definition and no production default: they only answer the
question "is the frozen surface still the frozen surface?".

Design rules, chosen so that a new feature is never mistaken for a change to a
frozen target (and vice versa):

1.  Provenance is read from git objects at pinned commits, never from the
    working tree, so a release's recorded identity stays verifiable after new
    work lands (`test_release_provenance.py`).
2.  A frozen tree is compared over the *file set that existed at the baseline*.
    Modifying or deleting one of those files fails; adding a new module is
    allowed and reported. This is sound because a frozen module cannot import
    a module that did not exist when its bytes were fixed, and every package
    `__init__.py` on the frozen path is itself byte-compared
    (`test_frozen_tree.py`).
3.  Inside a file that is deliberately not byte-frozen, protection is applied
    per AST segment: every top-level definition and every method that existed
    at the baseline must be byte-identical, while new definitions and methods
    may be added. Module-level statements are compared as a multiset, so an
    added import passes and a changed constant fails
    (`test_frozen_segments.py`).
"""
