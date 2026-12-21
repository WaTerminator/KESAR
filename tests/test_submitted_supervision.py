"""Integration boundaries for submitted geometry and weighted SKE supervision."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from kesar.artifacts.pseudo import pseudo_record, read_pseudo
from kesar.data.adapters import read_gbachd_page
from kesar.data.augmentation import SegmentationAugmentation, augment_segmentation
from kesar.data.datasets import SampleKey, SegmentationDataset, target_records
from kesar.data.images import read_rgb
from kesar.data.supervision import WeightedPolygon
from kesar.data.targets import render_reference_targets
from kesar.data.vocabulary import build_vocabulary
from kesar.geometry import box_polygon, polygon_mask
from kesar.inference.config import INITIAL_DECODE
from kesar.inference.scores import PageScores
from kesar.inference.structure_regions import StructureProcedure
from kesar.reasoning.structure import INITIAL_STRUCTURE
from kesar.training.config import read_reference_config
from kesar.training.losses import adaptation_segmentation_loss
from kesar.training.pseudo import generate_structure_pseudo
from kesar.training.segmentation import run_identity
from kesar.training.validation import require_matching_smoke
from kesar.types import Box, PageRecord, PseudoLine, PseudoPage


def weighted_fixture(tmp_path: Path) -> tuple[PageRecord, PseudoPage]:
    path = tmp_path / "page.png"
    pixels = np.full((120, 64, 3), 255, dtype=np.uint8)
    for center in (35, 85):
        pixels[center - 6 : center + 7, 30:34] = 0
        pixels[center - 2 : center + 2, 24:41] = 0
    Image.fromarray(pixels).save(path)
    polygon = box_polygon(Box(20, 10, 44, 110))
    page = read_gbachd_page(
        path, [{"points": [v for p in polygon for v in p], "transcription": "甲𠀀"}], "train"
    )
    scores = PageScores(np.zeros((2, 60, 32), dtype=np.float32), 64, 120, 2.0)
    quad_pseudo = generate_structure_pseudo(
        page,
        scores,
        "ske",
        build_vocabulary((page,)),
        INITIAL_DECODE,
        INITIAL_STRUCTURE,
        procedure=StructureProcedure.RECTIFIED_QUADS,
        image=pixels,
    )
    line = quad_pseudo.lines[0]
    rectangular_line = replace(line, geometry=None)
    pseudo = PseudoPage(page.page_id, "ske", (rectangular_line,))
    return page, pseudo


def test_weighted_pseudo_roundtrip_preserves_old_records_and_unicode(tmp_path: Path) -> None:
    page, pseudo = weighted_fixture(tmp_path)
    assert page.characters == () and page.lines[0].text == "甲𠀀"
    line = pseudo.lines[0]
    assert line.status == "accepted" and len(line.boxes) == 2
    assert line.supervision_weight == 0.5 and not line.characters
    path = tmp_path / "pseudo.jsonl"
    path.write_text(json.dumps(pseudo_record(pseudo), ensure_ascii=False) + "\n")
    assert read_pseudo(path) == (pseudo,)

    old_line = PseudoLine("0", (), (), (), "no_foreground", "old record", "", 0, 0)
    old_page = PseudoPage("old", "ske", (old_line,))
    historical = {
        "page_id": "old",
        "stage": "ske",
        "lines": [
            {
                "line_id": "0",
                "polygon": [],
                "boxes": [],
                "characters": [],
                "status": "no_foreground",
                "detail": "old record",
                "predicted_text": "",
                "direct_matches": 0,
                "propagated_matches": 0,
            }
        ],
    }
    assert json.dumps(pseudo_record(old_page), ensure_ascii=False) == json.dumps(
        historical, ensure_ascii=False
    )
    path.write_text(json.dumps(historical) + "\n")
    assert read_pseudo(path) == (old_page,)
    with pytest.raises(ValueError, match="SKE stage"):
        pseudo_record(replace(pseudo, stage="abm"))
    with pytest.raises(ValueError, match="finite"):
        replace(line, supervision_weight=float("nan"))


def test_confidence_survives_actual_augmentation_without_changing_targets(tmp_path: Path) -> None:
    page, pseudo = weighted_fixture(tmp_path)
    ordinary = replace(pseudo, lines=(replace(pseudo.lines[0], supervision_weight=1.0),))
    plain_dataset = SegmentationDataset(target_records((page,), (ordinary,)), 64)
    weighted_dataset = SegmentationDataset(target_records((page,), (pseudo,)), 64)
    pixels = read_rgb(page.image_path)
    targets, valid = render_reference_targets(64, 120, pseudo.groups, pseudo.ignored)
    expected = valid.copy()
    expected[polygon_mask(page.lines[0].polygon, 64, 120)] = 0.5
    changed_pixels = 0
    for seed in (19, 43, 93):
        plain = plain_dataset[SampleKey(0, seed)]
        weighted = weighted_dataset[SampleKey(0, seed)]
        independent = augment_segmentation(
            pixels, targets, expected, 64, SegmentationAugmentation.TARGET_ADAPTATION, seed
        )
        for actual, reference in zip(weighted, independent, strict=True):
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        torch.testing.assert_close(weighted[0], plain[0], atol=0, rtol=0)
        torch.testing.assert_close(weighted[1], plain[1], atol=0, rtol=0)
        torch.testing.assert_close(weighted[2][0], weighted[2][1], atol=0, rtol=0)
        assert torch.all(weighted[2] <= plain[2])
        changed_pixels += int((weighted[2] < plain[2]).sum())
    assert changed_pixels > 0

    overlap = box_polygon(Box(30, 20, 60, 90))
    ignored = box_polygon(Box(35, 30, 40, 40))
    maps, weights = render_reference_targets(
        64,
        120,
        pseudo.groups,
        (ignored,),
        weights=(WeightedPolygon(page.lines[0].polygon, 0.5), WeightedPolygon(overlap, 0.75)),
    )
    np.testing.assert_array_equal(maps, targets)
    assert weights[25, 32] == 0.5 and weights[25, 50] == 0.75
    assert weights[35, 37] == 0 and weights[0, 0] == 1


def test_confidence_weights_precede_hard_negative_selection() -> None:
    predictions = torch.zeros((1, 2, 200, 400), dtype=torch.float32)
    predictions[0, 0, :100] = 0.8
    predictions[0, 0, 100:] = 0.65
    target = torch.zeros_like(predictions)
    valid = torch.ones_like(predictions)
    valid[:, :, :100] = 0.5
    weighted = predictions.clone().requires_grad_(True)
    plain = predictions.clone().requires_grad_(True)
    weighted_loss = adaptation_segmentation_loss(weighted, target, valid, 0)
    plain_loss = adaptation_segmentation_loss(plain, target, torch.ones_like(valid), 0)
    weighted_loss.backward()
    plain_loss.backward()
    assert weighted.grad is not None and plain.grad is not None
    assert int(weighted.grad[0, 0, :100].count_nonzero()) == 10000
    assert int(weighted.grad[0, 0, 100:].count_nonzero()) == 40000
    assert int(plain.grad[0, 0, :100].count_nonzero()) == 40000
    assert int(plain.grad[0, 0, 100:].count_nonzero()) == 10000
    assert float(weighted_loss.detach()) == pytest.approx(
        (40000 * 0.65**2 + 10000 * 0.5 * 0.8**2) / 50000
    )
    assert float(plain_loss.detach()) == pytest.approx((40000 * 0.8**2 + 10000 * 0.65**2) / 50000)


def test_submitted_procedure_requires_matching_scope_and_smoke(tmp_path: Path) -> None:
    config = read_reference_config(Path(__file__).parents[1] / "configs/gbachd.json")
    with pytest.raises(ValueError, match="The submitted SKE recipe requires"):
        replace(config, ske_procedure=StructureProcedure.RESPONSE_SUPPORTED)
    formal = run_identity(tmp_path / "gbachd", config, 1)
    smoke = run_identity(
        tmp_path / "gbachd", read_reference_config(Path("configs/gbachd-smoke.json")), 1
    )
    require_matching_smoke(smoke, formal)
    del smoke["config"]["structure"]["target_region_minimum_negatives"]
    with pytest.raises(ValueError, match="complete resolved"):
        require_matching_smoke(smoke, formal)
    page, _ = weighted_fixture(tmp_path)
    scores = PageScores(np.zeros((2, 60, 32), dtype=np.float32), 64, 120, 2.0)
    with pytest.raises(ValueError, match="original page pixels"):
        generate_structure_pseudo(
            page,
            scores,
            "ske",
            build_vocabulary((page,)),
            INITIAL_DECODE,
            INITIAL_STRUCTURE,
            procedure=StructureProcedure.RECTIFIED_QUADS,
        )
    with pytest.raises(ValueError, match="requires the SKE stage"):
        generate_structure_pseudo(
            page,
            scores,
            "raw",
            build_vocabulary((page,)),
            INITIAL_DECODE,
            INITIAL_STRUCTURE,
            procedure=StructureProcedure.RECTIFIED_QUADS,
            image=read_rgb(page.image_path),
        )
