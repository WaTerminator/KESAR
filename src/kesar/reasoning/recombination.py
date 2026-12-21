"""Full-coverage OSR over precomputed full-vocabulary probabilities."""

from dataclasses import dataclass
from enum import StrEnum
from math import inf, isfinite

import numpy as np
from numpy.typing import NDArray

from kesar.types import Box, Rejected, RejectReason, TextDirection


class OSRScope(StrEnum):
    ALL_LINES = "all_lines_v1"
    COUNT_MISMATCH = "count_mismatch_v1"
    LCS_LOCAL = "lcs_local_v1"


@dataclass(frozen=True)
class CandidateScores:
    start: int
    stop: int
    probabilities: tuple[float, ...]


@dataclass(frozen=True)
class Segment:
    start: int
    stop: int
    target_index: int
    score: float


@dataclass(frozen=True)
class Recombination:
    segments: tuple[Segment, ...]
    score: float


def split_boxes(
    boxes: tuple[Box, ...], direction: TextDirection = TextDirection.VERTICAL
) -> tuple[Box, ...]:
    """Bisect along the reading axis, including horizontal rectified training lines."""
    fragments: list[Box] = []
    for box in boxes:
        if direction == TextDirection.VERTICAL:
            middle = (box.y0 + box.y1) / 2
            fragments.extend(
                (Box(box.x0, box.y0, box.x1, middle), Box(box.x0, middle, box.x1, box.y1))
            )
        elif direction == TextDirection.HORIZONTAL:
            middle = (box.x0 + box.x1) / 2
            fragments.extend(
                (Box(box.x0, box.y0, middle, box.y1), Box(middle, box.y0, box.x1, box.y1))
            )
        else:
            raise ValueError(f"Unsupported OSR reading axis: {direction}")
    return tuple(fragments)


def candidate_intervals(fragment_count: int, max_fragments: int) -> tuple[tuple[int, int], ...]:
    if fragment_count < 0 or max_fragments < 1:
        raise ValueError("fragment_count must be nonnegative and max_fragments positive")
    return tuple(
        (start, stop)
        for stop in range(1, fragment_count + 1)
        for start in range(max(0, stop - max_fragments), stop)
    )


def solve_recombination(
    fragment_count: int,
    targets: tuple[int, ...],
    candidates: tuple[CandidateScores, ...],
    max_fragments: int,
) -> Recombination | Rejected:
    """Maximize sum of target probabilities, consuming every fragment exactly once.

    Equal scores prefer a shorter final segment. A valid zero probability is
    reachable, unlike negative infinity. Missing candidate intervals are allowed
    to represent geometrically rejected crops, but never create implicit scores.
    """
    if len({len(item.probabilities) for item in candidates}) > 1:
        raise ValueError("OSR candidate vocabulary sizes differ")
    return solve_probability_matrix(
        fragment_count,
        targets,
        tuple((item.start, item.stop) for item in candidates),
        np.asarray([item.probabilities for item in candidates], dtype=np.float64)
        if candidates
        else np.empty((0, 0), dtype=np.float64),
        max_fragments,
    )


def solve_probability_matrix(
    fragment_count: int,
    targets: tuple[int, ...],
    intervals: tuple[tuple[int, int], ...],
    probabilities: NDArray[np.float32] | NDArray[np.float64],
    max_fragments: int,
) -> Recombination | Rejected:
    """Validate the full softmax, then retain only transcript columns in the DP.

    One row is one interval. This avoids allocating a Python float for each of
    the thousands of unrelated classes at every merge in a training line.
    """
    if fragment_count < 0 or max_fragments < 1:
        raise ValueError("fragment_count must be nonnegative and max_fragments positive")
    if probabilities.ndim != 2 or probabilities.shape[0] != len(intervals):
        raise ValueError("OSR requires one probability row per candidate interval")
    if intervals and (
        probabilities.shape[1] == 0
        or not np.isfinite(probabilities).all()
        or probabilities.min() < 0
        or probabilities.max() > 1
    ):
        raise ValueError("OSR probabilities must be finite and within [0, 1]")
    if not np.allclose(probabilities.sum(axis=1, dtype=np.float64), 1.0, atol=1e-5, rtol=0):
        raise ValueError("OSR candidates must contain full-vocabulary normalized probabilities")
    if intervals and any(index < 0 or index >= probabilities.shape[1] for index in targets):
        return Rejected(RejectReason.UNKNOWN_TOKEN, "Target is outside the candidate vocabulary")
    columns = probabilities[:, targets] if intervals else np.empty((0, len(targets)))
    return solve_target_columns(fragment_count, intervals, columns, max_fragments)


def solve_target_columns(
    fragment_count: int,
    intervals: tuple[tuple[int, int], ...],
    probabilities: NDArray[np.float32] | NDArray[np.float64],
    max_fragments: int,
) -> Recombination | Rejected:
    """Run the same DP on a full-softmax projection, one column per transcript position."""
    if fragment_count < 0 or max_fragments < 1:
        raise ValueError("fragment_count must be nonnegative and max_fragments positive")
    if probabilities.ndim != 2 or probabilities.shape[0] != len(intervals):
        raise ValueError("OSR requires one target score row per candidate interval")
    if probabilities.size and (
        not np.isfinite(probabilities).all() or probabilities.min() < 0 or probabilities.max() > 1
    ):
        raise ValueError("OSR target scores must be finite and within [0, 1]")
    target_count = probabilities.shape[1]
    lookup: dict[tuple[int, int], int] = {}
    for row, (start, stop) in enumerate(intervals):
        if not 0 <= start < stop <= fragment_count or stop - start > max_fragments:
            raise ValueError(f"Invalid OSR candidate interval: [{start}, {stop})")
        if (start, stop) in lookup:
            raise ValueError(f"Duplicate OSR candidate interval: [{start}, {stop})")
        lookup[start, stop] = row
    if fragment_count == 0 and not target_count:
        return Recombination((), 0.0)
    if not target_count <= fragment_count <= target_count * max_fragments:
        return Rejected(
            RejectReason.NO_FEASIBLE_PARTITION, "Target count cannot cover all fragments"
        )
    if not intervals:
        return Rejected(RejectReason.NO_FEASIBLE_PARTITION, "No valid candidate crops")
    columns: list[list[float]] = probabilities.tolist()
    scores = [[-inf] * (target_count + 1) for _ in range(fragment_count + 1)]
    trace = [[0] * (target_count + 1) for _ in range(fragment_count + 1)]
    scores[0][0] = 0.0
    for stop in range(1, fragment_count + 1):
        # Both the prefix and the suffix must spend 1..max_fragments per character.
        remaining = fragment_count - stop
        first = max((stop + max_fragments - 1) // max_fragments, target_count - remaining)
        last = min(stop, target_count - (remaining + max_fragments - 1) // max_fragments)
        for matched in range(first, last + 1):
            for length in range(1, min(max_fragments, stop) + 1):
                start = stop - length
                index = lookup.get((start, stop))
                if index is None:
                    continue
                value = scores[start][matched - 1] + columns[index][matched - 1]
                if value > scores[stop][matched]:
                    scores[stop][matched] = value
                    trace[stop][matched] = length
    score = scores[fragment_count][target_count]
    if not isfinite(score):
        return Rejected(
            RejectReason.NO_FEASIBLE_PARTITION, "Valid crops do not form a complete partition"
        )
    segments: list[Segment] = []
    stop, matched = fragment_count, target_count
    while matched:
        start = stop - trace[stop][matched]
        probability = columns[lookup[start, stop]][matched - 1]
        segments.append(Segment(start, stop, matched - 1, probability))
        stop, matched = start, matched - 1
    if stop != 0:
        raise RuntimeError("OSR traceback failed full coverage")
    return Recombination(tuple(reversed(segments)), score)
