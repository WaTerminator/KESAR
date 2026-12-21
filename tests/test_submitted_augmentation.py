"""Protect interpolation semantics and independent augmentation RNG streams."""

import random

import numpy as np
import torch

from kesar.data.augmentation import CropWindow, SegmentationAugmentation
from kesar.data.submitted_augmentation import (
    PhotometricTransform,
    SubmittedTransform,
    apply_submitted_transform,
    augment_submitted_segmentation,
)


def test_submitted_targets_keep_overshoot_and_scaled_fractional_confidence() -> None:
    image = np.full((128, 80, 3), 170, dtype=np.uint8)
    maps = np.zeros((2, 128, 80), dtype=np.float32)
    maps[0, 31:95, 19:59] = 1
    maps[1, 45:83, 33:47] = 1
    weights = np.ones((128, 80), dtype=np.float32)
    weights[:, :21] = 0
    original = tuple(value.copy() for value in (image, maps, weights))
    transform = SubmittedTransform(
        128,
        80,
        0.5,
        0,
        CropWindow(0, 0, 64, 40),
        PhotometricTransform((0, 1, 2, 3), 1, 1, 1, 0),
    )
    _, targets, confidence = apply_submitted_transform(image, maps, weights, 64, transform)
    assert targets.min() < 0 and targets.max() > 1
    assert torch.any(confidence == 0.5)
    assert not torch.equal(targets[0], targets[1])
    for before, after in zip(original, (image, maps, weights)):
        np.testing.assert_array_equal(before, after)


def test_submitted_sample_seed_replays_without_advancing_training_rng() -> None:
    image = np.full((97, 65, 3), 170, dtype=np.uint8)
    maps = np.zeros((2, 97, 65), dtype=np.float32)
    weights = np.ones((97, 65), dtype=np.float32)
    python_rng, torch_rng = random.getstate(), torch.get_rng_state()
    for policy in (
        SegmentationAugmentation.SOURCE_ADAPTATION,
        SegmentationAugmentation.TARGET_ADAPTATION,
    ):
        first = augment_submitted_segmentation(image, maps, weights, 64, policy, 71)
        second = augment_submitted_segmentation(image, maps, weights, 64, policy, 71)
        assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert random.getstate() == python_rng and torch.equal(torch.get_rng_state(), torch_rng)
