from __future__ import annotations

import pytest

from agentdesk.retrieval.rrf import rrf_fuse


def test_scores_follow_formula_with_k60() -> None:
    fused = dict(rrf_fuse([["a", "b"], ["b", "c"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_item_in_both_lists_beats_item_top_of_one() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["c", "b", "d"]])
    ids = [k for k, _ in fused]
    assert ids.index("b") < ids.index("d")
    assert ids.index("c") < ids.index("d")


def test_ties_are_deterministic_by_first_appearance() -> None:
    assert [k for k, _ in rrf_fuse([["x"], ["y"]])] == ["x", "y"]


def test_empty_inputs() -> None:
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []
