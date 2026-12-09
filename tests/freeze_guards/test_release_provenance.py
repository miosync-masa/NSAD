"""C3: V5.2 / V5.2.1 / V5.2.2 digest verification, kept separate per release.

Provenance is read from git objects at the pinned commits. The working tree is
irrelevant here, which is what makes these assertions survive later feature
work: the question "what were the V5.2.1 bytes?" has one answer forever.

Before this module existed, the true V5.2.1 engine digest was carried in two
fixtures as a named constant that no test asserted, while the constant actually
asserted against the working tree had a `V521_` prefix and held the V5.2.2
bytes. The V5.2.1 label was therefore being applied to V5.2.2 bytes with no
test able to notice.
"""
from __future__ import annotations

import importlib

import pytest

from tests.freeze_guards import _git
from tests.freeze_guards._freeze_manifest import (
    CORE_ENGINE,
    LEGACY_FIXTURE_PINS,
    PINNED_TAGS,
    RELEASES,
    V51_FROZEN_COMMIT,
    V51_FROZEN_MODULES,
    V523_ANNOTATED_TAG,
    V523_APPROVED_PRODUCT_COMMIT,
)


@pytest.mark.parametrize("release", sorted(RELEASES))
def test_release_digests_match_the_committed_bytes(release: str) -> None:
    commit, expected = RELEASES[release]
    resolved = _git.assert_reachable(commit, why=f"release {release} provenance")
    assert resolved == commit, f"{release}: {commit} resolved to {resolved}"
    for path, want in expected.items():
        got = _git.blob_digest(commit, path)
        assert got == want, (
            f"{release} ({commit[:8]}): {path} digest is {got}, recorded as {want}. "
            f"Either the manifest is wrong or the commit is not the release it claims."
        )


def test_historical_candidates_have_distinct_core_engines() -> None:
    """Historical releases and candidates designate different core-engine bytes.

    If two releases ever share a core-engine digest, a digest pin can no longer
    say which release the working tree is, and a label can be applied to the
    wrong bytes without any test failing. That is the exact failure this
    repository already had.
    """
    historical = set(RELEASES) - {"v5.2.3"}
    seen: dict[str, str] = {}
    for release in sorted(historical):
        _, expected = RELEASES[release]
        digest = expected[CORE_ENGINE]
        assert digest not in seen, (
            f"{release} and {seen[digest]} both record core-engine digest {digest}"
        )
        seen[digest] = release
    assert len(seen) == len(historical)


def test_release_commits_are_ordered_and_reachable() -> None:
    """Each release must be an ancestor of the next."""
    order = ["v5.2", "v5.2.1", "v5.2.2-candidate", "v5.2.3-candidate", "pr57-candidate", "v5.2.3"]
    for earlier, later in zip(order, order[1:]):
        c_earlier = RELEASES[earlier][0]
        c_later = RELEASES[later][0]
        assert _git.is_ancestor(c_earlier, c_later), (
            f"{earlier} ({c_earlier[:8]}) is not an ancestor of {later} ({c_later[:8]})"
        )


def test_v523_promotes_approved_product_bytes() -> None:
    """The official release promotes the complete approved product tree."""
    commit, _ = RELEASES["v5.2.3"]
    assert _git.is_ancestor(V523_APPROVED_PRODUCT_COMMIT, commit)
    paths = ["lambda3_detector", "context_conditioned_nsad", "phase2_embedded", "pyproject.toml"]
    for path in paths:
        assert _git.object_id(f"{commit}:{path}") == _git.object_id(
            f"{V523_APPROVED_PRODUCT_COMMIT}:{path}"
        )
    assert _git.object_id("refs/tags/v5.2.3^{tag}") == V523_ANNOTATED_TAG


@pytest.mark.parametrize("tag,commit", sorted(PINNED_TAGS.items()))
def test_pinned_tags_have_not_moved(tag: str, commit: str) -> None:
    assert _git.object_exists(tag), f"frozen tag {tag} is missing from this clone"
    assert _git.rev_parse(tag) == commit, (
        f"frozen tag {tag} now points at {_git.rev_parse(tag)}, not {commit}"
    )


@pytest.mark.parametrize("path,want", sorted(V51_FROZEN_MODULES.items()))
def test_v51_oracle_modules_are_unchanged_since_v51_frozen(path: str, want: str) -> None:
    """The V5.1 batch oracle is only an oracle while these bytes hold.

    Checked three ways: at `v5.1-frozen`, at the V5.2.2 candidate, and in the
    working tree. The first two are history and cannot change; the third is what
    a run would actually use.
    """
    assert _git.blob_digest(V51_FROZEN_COMMIT, path) == want, f"{path} differs at v5.1-frozen"
    v522 = RELEASES["v5.2.2-candidate"][0]
    assert _git.blob_digest(v522, path) == want, f"{path} differs at the V5.2.2 candidate"
    assert _git.worktree_digest(path) == want, f"{path} differs in the working tree"


@pytest.mark.parametrize(
    "module,attribute,expected,meaning",
    [(m, a, e, w) for m, a, e, w in LEGACY_FIXTURE_PINS],
    ids=[f"{m.rsplit('.', 1)[-1]}.{a}" for m, a, _e, _w in LEGACY_FIXTURE_PINS],
)
def test_legacy_fixture_constants_still_mean_what_the_manifest_says(
    module: str, attribute: str, expected: str, meaning: str
) -> None:
    """Pin what each legacy fixture constant holds, misnomers included.

    The legacy names are kept for backward compatibility. This test is what
    makes the misnaming harmless: if a constant is re-pointed at a different
    release, the mismatch is reported here together with what the name means.
    """
    mod = importlib.import_module(module)
    got = getattr(mod, attribute)
    assert got == expected, (
        f"{module}.{attribute} is {got}, manifest records {expected} ({meaning})"
    )
