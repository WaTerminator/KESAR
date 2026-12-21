import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from kesar.data.augmentation import (
    CharacterAugmentation,
    SegmentationAugmentation,
    augment_character,
    augment_segmentation,
    character_transform,
)
from kesar.data.datasets import CharacterCache, CharacterDataset
from kesar.data.targets import render_reference_targets
from kesar.geometry import box_polygon
from kesar.inference.config import INITIAL_DECODE, CharacterDecoder, decode_record, read_profile
from kesar.inference.lines import decode_lines
from kesar.inference.scores import PageScores
from kesar.training.config import read_reference_config
from kesar.training.losses import adaptation_segmentation_loss, supervised_segmentation_loss
from kesar.training.sampling import adaptation_batches, refresh_batches, supervised_batches
from kesar.types import Box


def test_reference_target_centers_affinity_and_ignore_mask() -> None:
    first, second = Box(20, 20, 60, 60), Box(28, 80, 68, 120)
    maps, valid = render_reference_targets(
        100, 140, ((first, second),), (box_polygon(Box(0, 0, 10, 140)),)
    )
    assert maps.shape == (2, 140, 100)
    assert maps[0, 40, 40] > 0.99 and maps[0, 100, 48] > 0.99
    assert maps[1, 70, 44] > 0.95
    assert maps[0, 40, 17] > 0  # Expanded beyond the original character box.
    assert not valid[:, :11].any() and np.all(valid[:, 11:] == 1)
    assert maps.max() <= 1 and maps.min() >= 0
    boundary, _ = render_reference_targets(100, 140, ((replace(first, x0=0),),), ())
    assert np.isfinite(boundary).all()


def test_reference_losses_bound_small_batches_and_ignore_unknown_regions() -> None:
    for loss_function in (
        supervised_segmentation_loss,
        lambda p, t, v: adaptation_segmentation_loss(p, t, v, 1),
    ):
        prediction = torch.ones(2, 2, 8, 8, requires_grad=True)
        truth, valid = torch.zeros_like(prediction), torch.ones_like(prediction)
        truth[:, :, :2, :2] = 1
        valid[:, :, 4:, :] = 0
        result = loss_function(prediction, truth, valid)
        result.backward()
        assert torch.isfinite(result)
        assert prediction.grad is not None and prediction.grad[:, :, 4:, :].count_nonzero() == 0
        assert prediction.grad[:, :, :4, :].count_nonzero() > 0
        assert loss_function(prediction, truth, torch.zeros_like(valid)) == 0
        # Two summed channel losses on pure background, not their mean.
        torch.testing.assert_close(
            loss_function(prediction, torch.zeros_like(truth), torch.ones_like(valid)),
            torch.tensor(2.0),
        )


def test_refresh_budget_fixes_source_slots_and_visits_only_real_targets() -> None:
    first = refresh_batches(7, 5, 11, 4, 37)
    second = refresh_batches(7, 11, 11, 4, 37)
    assert len(first.indices) == len(second.indices) == 5
    layouts = []
    for accepted, plan in ((5, first), (11, second)):
        draws = [i for batch in plan.indices for i in batch]
        assert sorted(i for i in draws if i < 7) == list(range(7))
        assert set(i for i in draws if i >= 7) == set(range(7, 7 + accepted))
        assert plan.target_draws == 13 and plan.padded_samples == 13 - accepted
        layouts.append([i if i < 7 else -1 for i in draws])
    assert layouts[0] == layouts[1]
    with pytest.raises(ValueError, match="per target position"):
        refresh_batches(7, 12, 11, 4, 37)


def test_epoch_sampling_visits_every_target_and_preserves_batch_mixture() -> None:
    plan = adaptation_batches(7, 43, 4, 20, 19)
    assert len(plan.indices) == 3 and plan.padded_samples == 17
    assert plan.source_draws == 12 and plan.target_draws == 60
    targets = []
    for batch in plan.indices:
        assert len(batch) == 24 and all(index < 7 for index in batch[:4])
        assert all(index >= 7 for index in batch[4:])
        targets.extend(index - 7 for index in batch[4:])
    assert set(targets[:43]) == set(range(43))
    assert plan == adaptation_batches(7, 43, 4, 20, 19)
    assert plan != adaptation_batches(7, 43, 4, 20, 20)
    source = supervised_batches(67, 32, 19)
    assert set(index for batch in source.indices for index in batch) == set(range(67))
    assert source.padded_samples == 29


def test_augmentation_preserves_masks_inputs_and_deterministic_sample_seeds() -> None:
    image = np.full((96, 64, 3), 170, dtype=np.uint8)
    groups = ((Box(12, 12, 40, 40), Box(12, 52, 40, 80)),)
    maps, valid = render_reference_targets(64, 96, groups, (box_polygon(Box(0, 0, 10, 96)),))
    originals = tuple(value.copy() for value in (image, maps, valid))
    for policy in SegmentationAugmentation:
        first = augment_segmentation(image, maps, valid, 64, policy, 43)
        second = augment_segmentation(image, maps, valid, 64, policy, 43)
        assert first[0].shape == (3, 64, 64) and first[1].shape == (2, 32, 32)
        assert set(first[2].unique().tolist()) <= {0.0, 1.0}
        for left, right in zip(first, second):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
            assert torch.isfinite(left).all()
    for actual, original in zip((image, maps, valid), originals):
        np.testing.assert_array_equal(actual, original)
    for policy in CharacterAugmentation:
        transform = character_transform(policy)
        crop = (
            torch.arange(96 * 96, dtype=torch.int64)
            .remainder(256)
            .to(torch.uint8)
            .reshape(1, 96, 96)
        )
        state = torch.get_rng_state()
        first = augment_character(crop, transform, 79)
        torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)
        torch.testing.assert_close(first, augment_character(crop, transform, 79), rtol=0, atol=0)
        assert first.shape == (1, 96, 96) and 0 <= first.min() <= first.max() <= 1


def test_reference_configs_keep_paper_budgets_and_valid_global_mixtures() -> None:
    root = Path(__file__).resolve().parents[1]
    for task, epochs, joint_lr in (("mth", 180, 3e-4), ("gbachd", 63, 1e-4)):
        config = read_reference_config(root / "configs" / f"{task}.json")
        assert config.segmentation.epochs == 320 and config.segmentation.global_batch == 32
        assert config.structure.epochs == epochs and config.structure.global_batch == 24
        assert (
            config.structure.source_batch == 4
            and config.joint_segmentation.learning_rate == joint_lr
        )
        assert config.recognition.epochs == 25 and config.recognition.global_batch == 1024
        for world in (1, 2, 4):
            config.validate_world_size(world)


def test_character_dataset_identity_tracks_content_and_policy_not_cache_location() -> None:
    cache = CharacterCache(Path("first"), 32, CharacterAugmentation.SOURCE, "same-crops-and-labels")
    original = CharacterDataset((cache,))
    moved = CharacterDataset((replace(cache, path=Path("second")),))
    changed = CharacterDataset((replace(cache, digest="different-labels"),))
    assert original.digest == moved.digest and original.digest != changed.digest


def test_native_decoder_scale_preserves_geometry_without_changing_component_filtering() -> None:
    maps, _ = render_reference_targets(
        96, 128, ((Box(20, 10, 50, 40), Box(20, 50, 50, 80), Box(20, 90, 50, 120)),), ()
    )
    original = decode_lines(maps, INITIAL_DECODE)
    scaled = decode_lines(PageScores(maps, 384, 512, 4.0), INITIAL_DECODE)
    assert len(original) == len(scaled) == 1
    np.testing.assert_allclose(np.asarray(scaled[0].polygon), np.asarray(original[0].polygon) * 4)
    assert scaled[0].boxes[0] == Box(
        *(
            value * 4
            for value in (
                original[0].boxes[0].x0,
                original[0].boxes[0].y0,
                original[0].boxes[0].x1,
                original[0].boxes[0].y1,
            )
        )
    )
    tiny = np.zeros((2, 16, 16), dtype=np.float32)
    tiny[0, 4:6, 4:6] = 1
    assert decode_lines(PageScores(tiny, 160, 160, 10.0), INITIAL_DECODE) == ()


def test_dataset_inference_profiles_preserve_the_baseline_and_reject_wrong_tasks(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1] / "configs/inference"
    assert read_profile(root / "gbachd.json", "gbachd").decode == replace(
        INITIAL_DECODE, short_side=960
    )
    assert read_profile(root / "mth.json", "mth").decode == INITIAL_DECODE
    with pytest.raises(ValueError, match="schema/task"):
        read_profile(root / "gbachd.json", "mth")
    document = json.loads((root / "gbachd.json").read_text())
    document["decode"]["short_side"] = True
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="numeric type/value"):
        read_profile(invalid, "gbachd")


def test_versioned_character_profiles_preserve_legacy_records_and_bind_new_policy(
    tmp_path: Path,
) -> None:
    document = json.loads(Path("configs/inference/gbachd.json").read_text())
    baseline = read_profile(Path("configs/inference/gbachd.json"), "gbachd").decode
    assert decode_record(baseline) == document["decode"]
    document["schema"] = "segmentation-inference-v2"
    document["decode"]["character_decoder"] = CharacterDecoder.SEEDED.value
    profile = tmp_path / "seeded.json"
    profile.write_text(json.dumps(document))
    seeded = read_profile(profile, "gbachd").decode
    assert seeded == replace(baseline, character_decoder=CharacterDecoder.SEEDED)
    assert decode_record(seeded) == document["decode"]
    document["decode"]["character_decoder"] = "unrecognized_decoder"
    profile.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Unknown character decoder"):
        read_profile(profile, "gbachd")


def test_character_policy_changes_crops_without_changing_line_geometry() -> None:
    maps = np.zeros((2, 64, 48), dtype=np.float32)
    maps[0, 5:17, 12:24] = 0.9
    maps[0, 23:35, 12:24] = 0.9
    maps[0, 16:24, 17:19] = 0.5
    maps[1, 14:26, 16:20] = 0.7
    baseline = decode_lines(maps, INITIAL_DECODE)
    seeded = decode_lines(maps, replace(INITIAL_DECODE, character_decoder=CharacterDecoder.SEEDED))
    assert len(baseline) == len(seeded) == 1
    assert baseline[0].polygon == seeded[0].polygon
    assert len(baseline[0].boxes) == 1 and len(seeded[0].boxes) == 2
