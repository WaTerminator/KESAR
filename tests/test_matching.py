"""ABM is checked against enumeration of legal matching sets, not another DP."""

from dataclasses import replace
from itertools import combinations, product

import pytest

from kesar.data.characters import recognition_coverage
from kesar.reasoning.matching import abductive_match, anchor_preserving_match
from kesar.training.recipes import Recipe, recipe_plan
from kesar.types import Box, CharacterAnnotation, PseudoLine, PseudoPage


def legal_matching(p: str, g: str, pairs: tuple[tuple[int, int], ...], limit: int) -> bool:
    anchors = ((-1, -1),) + tuple((i, j) for i, j in pairs if p[i] == g[j])
    pair_set = set(pairs)
    for i, j in pairs:
        if p[i] == g[j]:
            continue
        supported = False
        for left_i, left_j in anchors:
            for right_i, right_j in anchors[1:]:
                distance = right_i - left_i
                if not (left_i < i < right_i and left_j < j < right_j):
                    continue
                if distance != right_j - left_j or distance > limit:
                    continue
                if all((left_i + k, left_j + k) in pair_set for k in range(1, distance + 1)):
                    supported = True
        if not supported:
            return False
    return True


def reference_optima(p: str, g: str, limit: int) -> set[tuple[tuple[int, int], ...]]:
    for size in range(min(len(p), len(g)), -1, -1):
        results = {
            tuple(zip(indices_p, indices_g))
            for indices_p in combinations(range(len(p)), size)
            for indices_g in combinations(range(len(g)), size)
            if legal_matching(p, g, tuple(zip(indices_p, indices_g)), limit)
        }
        if results:
            return results
    raise AssertionError("The empty matching is always legal")


@pytest.mark.parametrize("limit", [1, 2, 3, 4])
def test_matches_all_small_legal_optima(limit: int) -> None:
    strings = ["".join(tokens) for length in range(5) for tokens in product("甲乙", repeat=length)]
    for p, g in product(strings, repeat=2):
        result = abductive_match(tuple(p), tuple(g), limit)
        pairs = tuple((match.prediction, match.target) for match in result.matches)
        assert pairs in reference_optima(p, g, limit), (p, g, limit, result)
        assert result == abductive_match(tuple(p), tuple(g), limit)
        assert all(
            match.direct == (p[match.prediction] == g[match.target]) for match in result.matches
        )


def test_start_bounded_propagation_and_no_end() -> None:
    assert abductive_match(tuple("错甲"), tuple("乙甲"), 2).score == 2
    assert abductive_match(tuple("错甲"), tuple("乙甲"), 1).score == 1
    assert abductive_match(tuple("甲错"), tuple("甲乙"), 4).score == 1
    assert abductive_match(tuple("错错"), tuple("甲乙"), 4).score == 0
    assert abductive_match(tuple("𠀀|#"), tuple("𠀀|#"), 2).score == 3


def test_invalid_distance() -> None:
    with pytest.raises(ValueError, match="positive"):
        abductive_match(("甲",), ("甲",), 0)


@pytest.mark.parametrize("limit", [1, 2, 4])
def test_anchor_preserving_objective_against_legal_sets(limit: int) -> None:
    strings = ["".join(tokens) for length in range(4) for tokens in product("甲乙", repeat=length)]
    for p, g in product(strings, repeat=2):
        legal = [
            tuple(zip(indices_p, indices_g))
            for size in range(min(len(p), len(g)) + 1)
            for indices_p in combinations(range(len(p)), size)
            for indices_g in combinations(range(len(g)), size)
            if legal_matching(p, g, tuple(zip(indices_p, indices_g)), limit)
        ]
        optimum = max((sum(p[i] == g[j] for i, j in pairs), len(pairs)) for pairs in legal)
        result = anchor_preserving_match(tuple(p), tuple(g), limit)
        pairs = tuple((match.prediction, match.target) for match in result.matches)
        assert pairs in legal
        assert (sum(match.direct for match in result.matches), result.score) == optimum
        assert result == anchor_preserving_match(tuple(p), tuple(g), limit)
        assert (
            sum(match.direct for match in result.matches)
            == abductive_match(tuple(p), tuple(g), 1).score
        )


def test_anchor_preserving_real_shift_and_unseen_bridge() -> None:
    predicted, target = "徧切法善善", "徧一切法善"
    original = abductive_match(tuple(predicted), tuple(target), 4)
    protected = anchor_preserving_match(tuple(predicted), tuple(target), 4)
    assert original.score == 5 and sum(match.direct for match in original.matches) == 2
    assert protected.score == 4 and all(match.direct for match in protected.matches)
    assert all(predicted[match.prediction] == target[match.target] for match in protected.matches)
    bridge = anchor_preserving_match(tuple("甲错乙"), tuple("甲新乙"), 4)
    assert bridge.score == 3
    assert not bridge.matches[1].direct and bridge.matches[1].target == 1
    assert anchor_preserving_match(tuple("错甲"), tuple("新甲"), 2).score == 2
    assert anchor_preserving_match(tuple("甲错"), tuple("甲新"), 4).score == 1


def test_abm_supplies_unseen_positive_labels_without_prediction_agreement() -> None:
    predicted, target = "甲错乙", "甲新乙"
    boxes = tuple(Box(0.0, float(i * 10), 10.0, float(i * 10 + 10)) for i in range(3))
    for recipe, distance, expected_new in ((Recipe.B1, 1, 0), (Recipe.B2, 4, 1)):
        matches = abductive_match(tuple(predicted), tuple(target), distance).matches
        characters = tuple(
            CharacterAnnotation(boxes[match.prediction], target[match.target]) for match in matches
        )
        line = PseudoLine(
            "line",
            ((0.0, 0.0), (10.0, 0.0), (10.0, 30.0), (0.0, 30.0)),
            boxes,
            characters,
            "accepted",
            "",
            predicted,
            sum(match.direct for match in matches),
            sum(not match.direct for match in matches),
        )
        page = PseudoPage("page", recipe_plan(recipe).recognition_stage, (line,))
        coverage = recognition_coverage((page,), frozenset("甲乙错"))
        assert coverage.source_unseen_classes == expected_new
        assert coverage.source_unseen_characters == expected_new
        assert coverage.propagated_characters == expected_new
        assert coverage.characters == 2 + expected_new
        if expected_new:
            assert coverage.propagated_source_unseen_characters is None
            traced = replace(page, lines=(replace(line, propagated_indices=(1,)),))
            # A propagated seen label and a direct unseen label do not intersect.
            separate = recognition_coverage((traced,), frozenset("甲新"))
            assert separate.propagated_characters == separate.source_unseen_characters == 1
            assert separate.propagated_source_unseen_characters == 0
