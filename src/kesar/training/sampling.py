"""Deterministic global batches with explicit source/target composition."""

from dataclasses import dataclass
from math import ceil

import numpy as np


@dataclass(frozen=True)
class EpochBatches:
    indices: tuple[tuple[int, ...], ...]
    source_draws: int
    target_draws: int
    padded_samples: int


def _permuted_stream(count: int, draws: int, seed: int) -> tuple[int, ...]:
    if count < 1 or draws < 1:
        raise ValueError("Sampling requires positive pool and draw counts")
    rng = np.random.default_rng(seed)
    values = np.concatenate([rng.permutation(count) for _ in range(ceil(draws / count))])[:draws]
    return tuple(int(index) for index in values)


def supervised_batches(count: int, global_batch: int, seed: int) -> EpochBatches:
    """Visit every sample, then pad the final training batch with a new shuffle."""
    if count < 1 or global_batch < 1:
        raise ValueError("A supervised epoch needs positive sample and batch counts")
    draws = ceil(count / global_batch) * global_batch
    stream = _permuted_stream(count, draws, seed)
    return EpochBatches(
        tuple(stream[start : start + global_batch] for start in range(0, draws, global_batch)),
        draws,
        0,
        draws - count,
    )


def refresh_batches(
    source_count: int,
    accepted_count: int,
    transcript_count: int,
    global_batch: int,
    seed: int,
) -> EpochBatches:
    """Fix T6 updates across arms without pretending that unmatched labels are crops.

    Visit the source pool once. Target slots are budgeted from transcripts and
    filled by successive permutations of actual ABM pairs. Slot order is
    independent of each arm's coverage, including the final batch padding.
    """
    if min(source_count, accepted_count, global_batch) < 1 or accepted_count > transcript_count:
        raise ValueError("T6 requires a source pool and one or fewer matches per target position")
    draws = ceil((source_count + transcript_count) / global_batch) * global_batch
    target_draws = draws - source_count
    targets = _permuted_stream(accepted_count, target_draws, seed + 1)
    order = np.random.default_rng(seed).permutation(draws)
    stream = tuple(
        int(i) if i < source_count else source_count + targets[i - source_count] for i in order
    )
    return EpochBatches(
        tuple(stream[start : start + global_batch] for start in range(0, draws, global_batch)),
        source_count,
        target_draws,
        target_draws - accepted_count,
    )


def adaptation_batches(
    source_count: int, target_count: int, source_batch: int, target_batch: int, seed: int
) -> EpochBatches:
    """Visit the entire target pool, with an exact source/target mix per batch."""
    if min(source_count, target_count, source_batch, target_batch) < 1:
        raise ValueError(
            "Adaptation requires nonempty source/target pools and positive mixture counts"
        )
    steps = ceil(target_count / target_batch)
    sources = _permuted_stream(source_count, steps * source_batch, seed)
    targets = _permuted_stream(target_count, steps * target_batch, seed + 1)
    batches = tuple(
        sources[step * source_batch : (step + 1) * source_batch]
        + tuple(
            source_count + index
            for index in targets[step * target_batch : (step + 1) * target_batch]
        )
        for step in range(steps)
    )
    return EpochBatches(batches, len(sources), len(targets), len(targets) - target_count)
