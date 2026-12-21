import pytest
import torch

from kesar.runtime.distributed import DistributedContext, batch_indices, shard_indices


def test_evaluation_shards_cover_small_and_uneven_datasets_without_duplicates() -> None:
    for size in (0, 1, 3, 17, 153):
        for world in (1, 2, 4):
            parts = [
                shard_indices(size, DistributedContext(rank, world, torch.device("cpu")))
                for rank in range(world)
            ]
            merged = [index for part in parts for index in part]
            assert sorted(merged) == list(range(size))
            assert len(merged) == len(set(merged))


def test_reference_global_batches_preserve_exact_source_target_mixture() -> None:
    for world in (1, 2, 4):
        parts = [
            batch_indices(24, DistributedContext(rank, world, torch.device("cpu")))
            for rank in range(world)
        ]
        assert sorted(index for part in parts for index in part) == list(range(24))
        for part in parts:
            assert sum(index < 4 for index in part) == 4 // world
            assert sum(index >= 4 for index in part) == 20 // world
    with pytest.raises(ValueError, match="divisible"):
        batch_indices(32, DistributedContext(0, 3, torch.device("cpu")))
