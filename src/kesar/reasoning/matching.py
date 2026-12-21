"""Bounded ABM with separate prefix-optimal and anchor-ending states."""

from dataclasses import dataclass
from enum import StrEnum


class MatchingObjective(StrEnum):
    COVERAGE = "maximum_coverage"
    ANCHORS = "anchors_then_coverage_v1"


@dataclass(frozen=True)
class Match:
    prediction: int
    target: int
    direct: bool


@dataclass(frozen=True)
class Propagation:
    """Inclusive anchors; -1 denotes the virtual START anchor."""

    left_prediction: int
    left_target: int
    right_prediction: int
    right_target: int


@dataclass(frozen=True)
class Alignment:
    matches: tuple[Match, ...]
    propagations: tuple[Propagation, ...]

    @property
    def score(self) -> int:
        return len(self.matches)


def abductive_match(
    predicted: tuple[str, ...], target: tuple[str, ...], max_anchor_distance: int
) -> Alignment:
    """Maximize paired positions with START, bounded propagation, and no END.

    Ties prefer a current anchor, then skipping a prediction, then skipping a
    target. At anchors, a single direct match precedes equal-score propagation;
    propagation distances are visited in ascending order.
    """
    return _abductive_match(predicted, target, max_anchor_distance, 0)


def anchor_preserving_match(
    predicted: tuple[str, ...], target: tuple[str, ...], max_anchor_distance: int
) -> Alignment:
    """Maximize direct evidence first, then bounded ABM coverage.

    This explicit extension retains the paper's legal matching sets, START
    anchor, distance bound and absence of END. Its lexicographic objective
    prevents additional propagated positions from displacing more direct
    matches. It neither needs source-class membership nor forbids relabeling
    a known prediction, so previously unseen characters can still propagate.
    """
    return _abductive_match(
        predicted, target, max_anchor_distance, min(len(predicted), len(target)) + 1
    )


def lcs_anchors(predicted: tuple[int, ...], target: tuple[int, ...]) -> tuple[Match, ...]:
    """Match vocabulary indices using the ABM tie order without any propagation."""
    if any(index < 0 for index in predicted + target):
        raise ValueError("LCS requires nonnegative vocabulary indices")
    return _abductive_match(predicted, target, 1, 0).matches


def _abductive_match(
    predicted: tuple[str | int, ...],
    target: tuple[str | int, ...],
    max_anchor_distance: int,
    direct_weight: int,
) -> Alignment:
    if max_anchor_distance < 1:
        raise ValueError("max_anchor_distance must be positive")
    if any(token == "" for token in predicted + target):
        raise ValueError("ABM tokens must be nonempty strings")
    n, m = len(predicted), len(target)
    prefix = [[0] * (m + 1) for _ in range(n + 1)]
    anchored = [[-1] * (m + 1) for _ in range(n + 1)]
    prefix_trace = [[0] * (m + 1) for _ in range(n + 1)]
    anchor_distance = [[0] * (m + 1) for _ in range(n + 1)]
    anchored[0][0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if predicted[i - 1] == target[j - 1]:
                anchored[i][j] = prefix[i - 1][j - 1] + 1 + direct_weight
                direct_count = 0
                for distance in range(1, min(i, j, max_anchor_distance) + 1):
                    direct_count += predicted[i - distance] == target[j - distance]
                    previous = anchored[i - distance][j - distance]
                    candidate = previous + distance + direct_weight * direct_count
                    if previous >= 0 and candidate > anchored[i][j]:
                        anchored[i][j] = candidate
                        anchor_distance[i][j] = distance
            # Strict comparisons preserve the documented tie priority.
            value, transition = anchored[i][j], 0
            if prefix[i - 1][j] > value:
                value, transition = prefix[i - 1][j], 1
            if prefix[i][j - 1] > value:
                value, transition = prefix[i][j - 1], 2
            prefix[i][j], prefix_trace[i][j] = value, transition

    matches: list[Match] = []
    spans: list[Propagation] = []
    i, j, at_anchor = n, m, False
    while i > 0 and j > 0:
        if not at_anchor:
            transition = prefix_trace[i][j]
            if transition == 1:
                i -= 1
                continue
            if transition == 2:
                j -= 1
                continue
        distance = anchor_distance[i][j]
        if distance == 0:
            matches.append(Match(i - 1, j - 1, True))
            i, j, at_anchor = i - 1, j - 1, False
        else:
            left_i, left_j = i - distance, j - distance
            spans.append(Propagation(left_i - 1, left_j - 1, i - 1, j - 1))
            for offset in range(distance, 0, -1):
                p, t = left_i + offset - 1, left_j + offset - 1
                matches.append(Match(p, t, predicted[p] == target[t]))
            i, j, at_anchor = left_i, left_j, True
    result = Alignment(tuple(reversed(matches)), tuple(reversed(spans)))
    if result.score + direct_weight * sum(match.direct for match in result.matches) != prefix[n][m]:
        raise RuntimeError("ABM traceback disagrees with its objective")
    return result
