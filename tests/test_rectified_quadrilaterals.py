"""Regression at the geometry/artifact/training-target consumption boundaries."""

import json
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from kesar.artifacts.pseudo import pseudo_record, read_pseudo
from kesar.character_geometry import CharacterGeometry, Quadrilateral, TextDirection
from kesar.data.adapters import read_gbachd_page
from kesar.data.augmentation import SegmentationAugmentation
from kesar.data.datasets import SampleKey, SegmentationDataset, target_records
from kesar.data.quadrilateral_records import quadrilateral_record
from kesar.data.quadrilateral_targets import (
    ConfidenceRegion,
    render_confidence_mask,
    render_quadrilateral_targets,
)
from kesar.data.submitted_augmentation import augment_submitted_segmentation
from kesar.data.targets import render_reference_targets
from kesar.data.vocabulary import build_vocabulary
from kesar.inference.config import INITIAL_DECODE
from kesar.inference.scores import PageScores
from kesar.inference.structure_regions import StructureProcedure
from kesar.inference.submitted_structure import rectify_annotated_line, rectify_submitted_line
from kesar.reasoning.structure import INITIAL_STRUCTURE
from kesar.training.pseudo import generate_structure_pseudo
from kesar.training.submitted_loss import submitted_adaptation_segmentation_loss
from kesar.types import Box


def test_quad_snapshot_drives_targets_dataset_and_loss(tmp_path: Path) -> None:
    pixels = np.full((128, 80, 3), 255, dtype=np.uint8)
    pixels[28:38, 38:47] = 0
    pixels[77:88, 26:35] = 0
    path = tmp_path / "line.png"
    Image.fromarray(pixels).save(path)
    polygon = ((35, 10), (65, 20), (35, 115), (5, 105))
    page = read_gbachd_page(
        path,
        [
            {
                "points": [v for p in polygon for v in p],
                "transcription": "甲𠀀",
            }
        ],
        "train",
    )
    scores = PageScores(np.zeros((2, 64, 40), dtype=np.float32), 80, 128, 2.0)
    pseudo = generate_structure_pseudo(
        page,
        scores,
        "ske",
        build_vocabulary((page,)),
        INITIAL_DECODE,
        INITIAL_STRUCTURE,
        procedure=StructureProcedure.RECTIFIED_QUADS,
        image=pixels,
    )
    line = pseudo.lines[0]
    assert line.geometry is not None and len(line.geometry.quadrilaterals) == 2
    assert line.supervision_weight == 0.5 and not line.characters
    cache = tmp_path / "pseudo.jsonl"
    cache.write_text(json.dumps(pseudo_record(pseudo), ensure_ascii=False) + "\n")
    assert read_pseudo(cache) == (pseudo,)
    record = quadrilateral_record(page, pseudo)
    maps, valid = render_quadrilateral_targets(80, 128, record.groups, record.confidence)
    axis_maps, _ = render_reference_targets(80, 128, pseudo.groups, ())
    assert not np.array_equal(maps[0], axis_maps[0])
    assert not np.array_equal(maps[1], axis_maps[1])
    # Larger rectangular crop envelopes cannot alter canonical supervision.
    loose = replace(line, boxes=tuple(Box(0, 0, 80, 128) for _ in line.boxes))
    assert quadrilateral_record(page, replace(pseudo, lines=(loose,))) == record
    records = target_records((page,), read_pseudo(cache))
    actual = SegmentationDataset(records, 128)[SampleKey(0, 31)]
    expected = augment_submitted_segmentation(
        pixels, maps, valid, 128, SegmentationAugmentation.TARGET_ADAPTATION, 31
    )
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    prediction = torch.zeros_like(actual[1]).unsqueeze(0).requires_grad_()
    loss = submitted_adaptation_segmentation_loss(prediction, actual[1][None], actual[2][None], 0)
    loss.backward()
    assert prediction.grad is not None
    assert torch.any(prediction.grad[:, 0] < 0) and torch.any(prediction.grad[:, 1] < 0)
    assert torch.all(prediction.grad[actual[2][None] == 0] == 0)


def test_four_point_dispatch_preserves_direct_warp() -> None:
    image = np.zeros((128, 80, 3), dtype=np.uint8)
    polygon = ((35.0, 10.0), (65.0, 20.0), (35.0, 115.0), (5.0, 105.0))
    direct = rectify_annotated_line(image, image, polygon)
    enclosed = rectify_submitted_line(image, image, polygon)
    assert direct.mask is None and enclosed.mask is not None
    assert not np.array_equal(direct.transform, enclosed.transform)


def test_empty_ink_branch_retains_explicit_confidence(tmp_path: Path) -> None:
    image = np.full((96, 64, 3), 255, dtype=np.uint8)
    path = tmp_path / "blank.png"
    Image.fromarray(image).save(path)
    page = read_gbachd_page(
        path,
        [
            {
                "points": [10, 10, 50, 10, 50, 86, 10, 86],
                "transcription": "甲乙",
            }
        ],
        "train",
    )
    pseudo = generate_structure_pseudo(
        page,
        PageScores(np.zeros((2, 48, 32), dtype=np.float32), 64, 96, 2.0),
        "ske",
        build_vocabulary((page,)),
        INITIAL_DECODE,
        INITIAL_STRUCTURE,
        procedure=StructureProcedure.RECTIFIED_QUADS,
        image=image,
    )
    assert pseudo.lines[0].status == "empty_after_ink_filter"
    record = quadrilateral_record(page, pseudo)
    maps, weights = render_quadrilateral_targets(64, 96, record.groups, record.confidence)
    assert not maps.any() and weights[40, 30] == 0.5 and weights[0, 0] == 1
    with pytest.raises(ValueError, match="no character geometry"):
        target_records((page,), (pseudo,))


def test_ignored_confidence_cannot_be_reopened() -> None:
    ignored = ConfidenceRegion(((0, 0), (20, 0), (20, 20), (0, 20)), 0.0)
    accepted = ConfidenceRegion(((10, 10), (30, 10), (30, 30), (10, 30)), 0.7)
    mask = render_confidence_mask(40, 40, (ignored, accepted))
    assert mask[15, 15] == 0 and mask[25, 25] == np.float32(0.7)


def test_invalid_character_geometry_is_not_silently_dropped() -> None:
    with pytest.raises(ValueError, match="Degenerate"):
        Quadrilateral(((0, 0), (10, 0), (10, 0), (0, 0)))
    quad = Quadrilateral(((2, 2), (18, 4), (16, 20), (1, 18)))
    group = CharacterGeometry((quad,), TextDirection.VERTICAL)
    maps, _ = render_quadrilateral_targets(32, 32, (group,), ())
    assert maps[0].max() > 0.9 and not maps[1].any()


@pytest.mark.parametrize("scale", (1, 3))
def test_rotated_zero_area_link_preserves_character_supervision(scale: int) -> None:
    # Two valid overlapping boxes share an axial center. Their collinear link
    # has a nonzero AABB in both dimensions, so the old size guard misses it.
    first = Quadrilateral(
        (
            (20 * scale, 10 * scale),
            (40 * scale, 30 * scale),
            (20 * scale, 50 * scale),
            (0, 30 * scale),
        )
    )
    second = Quadrilateral(
        (
            (30 * scale, 20 * scale),
            (50 * scale, 40 * scale),
            (30 * scale, 60 * scale),
            (10 * scale, 40 * scale),
        )
    )
    group = CharacterGeometry((first, second), TextDirection.VERTICAL)
    with pytest.warns(RuntimeWarning, match="zero-area derived affinity"):
        maps, weights = render_quadrilateral_targets(240, 240, (group,), ())
    singletons = tuple(CharacterGeometry((q,), TextDirection.VERTICAL) for q in (first, second))
    separate, separate_weights = render_quadrilateral_targets(240, 240, singletons, ())
    np.testing.assert_array_equal(maps[0], separate[0])
    np.testing.assert_array_equal(weights, separate_weights)
    assert not maps[1].any() and maps[0].max() > 0.9


def test_finite_thin_rotated_link_is_not_removed() -> None:
    first = Quadrilateral(((60, 30), (120, 90), (60, 150), (0, 90)))
    # A real subpixel axial separation is far above coordinate roundoff.
    second = Quadrilateral(
        ((89.875, 60.125), (149.875, 120.125), (89.875, 180.125), (29.875, 120.125))
    )
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        maps, _ = render_quadrilateral_targets(
            240, 240, (CharacterGeometry((first, second), TextDirection.VERTICAL),), ()
        )
    assert not captured and maps[1].max() > 0.9


def test_integer_collapsed_affinity_preserves_other_supervision() -> None:
    # Actual epoch11 image_791 pair: a finite link becomes zero-area when
    # the submitted expansion rounds two distinct vertices to (370, 165).
    first = Quadrilateral(
        (
            (352.5032043457031, 156.25828552246094),
            (373.1624755859375, 154.12112426757812),
            (375.3162536621094, 176.66616821289062),
            (354.63671875, 178.78335571289062),
        )
    )
    second = Quadrilateral(
        (
            (366.2716064453125, 154.83396911621094),
            (384.0, 153.0),
            (386.0702209472656, 174.5740203857422),
            (368.3251953125, 176.3916015625),
        )
    )
    third = Quadrilateral(((370, 190), (390, 190), (390, 210), (370, 210)))
    group = CharacterGeometry((first, second, third), TextDirection.VERTICAL)
    confidence = (ConfidenceRegion(((340, 140), (400, 140), (400, 220), (340, 220)), 0.7),)
    with pytest.warns(RuntimeWarning, match="affinity collapsed by integer expansion"):
        maps, weights = render_quadrilateral_targets(420, 240, (group,), confidence)
    disconnected = (
        CharacterGeometry((first,), TextDirection.VERTICAL),
        CharacterGeometry((second, third), TextDirection.VERTICAL),
    )
    expected, expected_weights = render_quadrilateral_targets(420, 240, disconnected, confidence)
    np.testing.assert_array_equal(maps, expected)
    np.testing.assert_array_equal(weights, expected_weights)
    assert maps[0].max() > 0.9 and maps[1].max() > 0.9


def test_integer_collapsed_character_still_raises() -> None:
    # A subpixel annotation is valid in floating coordinates but has no area
    # after integer expansion; the affinity exception must not hide it.
    quad = Quadrilateral(((10.1, 10.1), (10.2, 10.1), (10.2, 10.2), (10.1, 10.2)))
    with pytest.raises(ValueError, match="Invalid target: group=0, channel=0, index=0"):
        render_quadrilateral_targets(
            32, 32, (CharacterGeometry((quad,), TextDirection.VERTICAL),), ()
        )
