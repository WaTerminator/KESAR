"""OSR is checked against every legal contiguous partition of small inputs."""

import random
from itertools import combinations, product
from math import isclose

import numpy as np
import pytest

from kesar.reasoning.recombination import (
    CandidateScores,
    Recombination,
    candidate_intervals,
    solve_probability_matrix,
    solve_recombination,
)
from kesar.types import Rejected, RejectReason


def test_exhaustive_partitions_and_repeated_targets() -> None:
    rng = random.Random(31)
    for fragments, limit, length in product(range(1, 9), range(1, 5), range(1, 6)):
        targets = tuple(rng.randrange(3) for _ in range(length))
        candidates = []
        for start, stop in candidate_intervals(fragments, limit):
            values = [rng.random() for _ in range(3)]
            probabilities = tuple(value / sum(values) for value in values)
            candidates.append(CandidateScores(start, stop, probabilities))
        lookup = {
            (candidate.start, candidate.stop): candidate.probabilities for candidate in candidates
        }
        alternatives: list[float] = []
        for cuts in combinations(range(1, fragments), length - 1):
            endpoints = (0, *cuts, fragments)
            intervals = list(zip(endpoints, endpoints[1:]))
            if all(stop - start <= limit for start, stop in intervals):
                alternatives.append(
                    sum(lookup[interval][target] for interval, target in zip(intervals, targets))
                )
        result = solve_recombination(fragments, targets, tuple(candidates), limit)
        if not alternatives:
            assert isinstance(result, Rejected)
            continue
        assert isinstance(result, Recombination)
        assert isclose(result.score, max(alternatives), abs_tol=1e-12)
        assert result.segments[0].start == 0
        assert result.segments[-1].stop == fragments
        assert all(a.stop == b.start for a, b in zip(result.segments, result.segments[1:]))
        assert len(result.segments) == length


def test_zero_probabilities_ties_and_empty_inputs() -> None:
    candidates = tuple(
        CandidateScores(start, stop, (0.0, 1.0)) for start, stop in candidate_intervals(4, 3)
    )
    result = solve_recombination(4, (0, 0), candidates, 3)
    assert isinstance(result, Recombination) and result.score == 0.0
    assert result == solve_recombination(4, (0, 0), candidates, 3)
    assert result.segments[-1].stop - result.segments[-1].start == 1
    assert solve_recombination(0, (), (), 3) == Recombination((), 0.0)
    assert isinstance(solve_recombination(4, (), candidates, 3), Rejected)
    assert solve_recombination(4, (2, 0), candidates, 3).reason == RejectReason.UNKNOWN_TOKEN


def test_probability_contract_and_missing_interval() -> None:
    with pytest.raises(ValueError, match="normalized"):
        solve_recombination(1, (0,), (CandidateScores(0, 1, (0.5, 0.2)),), 1)
    with pytest.raises(ValueError, match="Duplicate"):
        solve_recombination(1, (0,), (CandidateScores(0, 1, (1.0,)),) * 2, 1)
    result = solve_recombination(2, (0,), (CandidateScores(0, 1, (1.0,)),), 2)
    assert isinstance(result, Rejected)


def test_matrix_normalizes_over_the_whole_vocabulary_and_keeps_repeated_targets() -> None:
    intervals = ((0, 1), (1, 4), (0, 2), (2, 4))
    # Normalizing over just the target would tie both partitions.
    scores = np.asarray(
        ((0.1, 0.2, 0.7), (0.0, 0.75, 0.25), (0.1, 0.4, 0.5), (0.2, 0.7, 0.1)), dtype=np.float32
    )
    result = solve_probability_matrix(4, (1, 1), intervals, scores, 3)
    assert isinstance(result, Recombination)
    assert [s.stop for s in result.segments] == [2, 4]
    assert result.score == float(scores[2, 1]) + float(scores[3, 1])
    scores[0, 2] = 0.0
    with pytest.raises(ValueError, match="normalized"):
        solve_probability_matrix(4, (1, 1), intervals, scores, 3)
