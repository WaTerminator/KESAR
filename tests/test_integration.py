import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from kesar.artifacts.checkpoints import checkpoint_identity
from kesar.data.adapters import read_gbachd_page, read_primary_page
from kesar.data.datasets import SampleKey, SegmentationDataset, target_records
from kesar.data.manifests import read_pages, write_pages
from kesar.data.prepare import verified_duplicate_exclusions
from kesar.data.targets import render_reference_targets
from kesar.data.vocabulary import Vocabulary, build_vocabulary
from kesar.evaluation import associate_lines, edit_distance, evaluate_pages
from kesar.geometry import box_polygon
from kesar.inference.config import INITIAL_DECODE
from kesar.inference.lines import decode_lines
from kesar.runtime.distributed import (
    DistributedContext,
    Precision,
    gradient_scaler,
    restore_distributed_checkpoint,
    save_distributed_checkpoint,
)
from kesar.types import Box, LinePrediction, PagePrediction, PseudoLine, PseudoPage


def test_real_target_representation_decodes_separate_characters_and_affinity() -> None:
    boxes = (Box(10, 10, 30, 30), Box(10, 40, 30, 60), Box(10, 70, 30, 90))
    maps, valid = render_reference_targets(64, 100, (boxes,), ())
    lines = decode_lines(maps, replace(INITIAL_DECODE, minimum_component_area=2))
    assert len(lines) == 1 and len(lines[0].boxes) == 3
    assert np.all(valid == 1)
    _, ignored = render_reference_targets(64, 100, (boxes,), (box_polygon(Box(0, 0, 64, 100)),))
    assert not ignored.any()


def test_target_adapter_does_not_load_character_truth(tmp_path: Path) -> None:
    (tmp_path / "img").mkdir()
    (tmp_path / "label_textline").mkdir()
    (tmp_path / "label_char").mkdir()
    image_path = tmp_path / "img/page.png"
    Image.new("RGB", (64, 64), "white").save(image_path)
    (tmp_path / "label_textline/page.txt").write_text("漢|#○𠀀,1,1,20,1,20,60,1,60\n")
    (tmp_path / "label_char/page.txt").write_text("must never be parsed by target loader")
    page = read_primary_page(image_path, "MTH", "train")
    assert page.characters == ()
    assert page.lines[0].text == "漢|#○𠀀"
    vocabulary = build_vocabulary((page,))
    assert len(vocabulary.encode(page.lines[0].text)) == 5
    path = tmp_path / "manifest.jsonl"
    write_pages(path, (page,))
    assert read_pages(path) == (page,)
    with pytest.raises(ValueError, match="training data"):
        build_vocabulary((replace(page, split="val"),))


def test_target_dataset_keeps_rejected_pages_masked_after_resize_and_augmentation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "page.png"
    Image.new("RGB", (64, 96), "white").save(path)
    page = read_gbachd_page(path, [], "train")
    rejected = replace(page, page_id="rejected")
    line = PseudoLine(
        "line",
        box_polygon(Box(0, 0, 64, 96)),
        (Box(12, 12, 40, 40), Box(12, 52, 40, 80)),
        (),
        "accepted",
        "",
        "",
        0,
        0,
    )
    pseudo = (
        PseudoPage(page.page_id, "ske", (line,)),
        PseudoPage(rejected.page_id, "ske", (replace(line, boxes=(), status="no_foreground"),)),
    )
    dataset = SegmentationDataset(target_records((page, rejected), pseudo), 128)
    assert len(dataset) == 2
    accepted = dataset[SampleKey(0, 21)]
    ignored = dataset[SampleKey(1, 21)]
    assert accepted[0].shape == (3, 128, 128)
    assert accepted[1].shape == accepted[2].shape == (2, 64, 64)
    assert accepted[1].count_nonzero() > 0 and accepted[2].count_nonzero() > 0
    assert ignored[1].count_nonzero() == ignored[2].count_nonzero() == 0
    torch.testing.assert_close(accepted[0], ignored[0], atol=0, rtol=0)
    for first, repeated in zip(accepted, dataset[SampleKey(0, 21)]):
        torch.testing.assert_close(first, repeated, atol=0, rtol=0)
        assert torch.isfinite(first).all()
    with pytest.raises(ValueError, match="exactly once"):
        target_records((page, rejected), pseudo[:1])


def test_unlabeled_pages_and_invalid_training_geometry_are_explicit(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    Image.new("RGB", (64, 64), "white").save(image_path)
    unlabeled = read_gbachd_page(image_path, None, "test")
    assert not unlabeled.annotated
    with pytest.raises(ValueError, match="annotated"):
        evaluate_pages((unlabeled,), (PagePrediction(unlabeled.page_id, ()),), 0.5)
    annotations = [
        {"points": [-1, 1, 20, 1, 20, 60, -1, 60], "transcription": "甲"},
        {"points": [30, 5, 50, 50, 30, 50, 50, 5], "transcription": "乙"},
    ]
    page = read_gbachd_page(image_path, annotations, "train")
    assert len(page.annotation_issues) == 2
    assert page.lines[0].ignore_reason is None
    assert min(x for x, y in page.lines[0].polygon) == 0
    assert page.lines[1].ignore_reason == "invalid_polygon"


def test_geometry_association_and_complete_cer_accounting(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    Image.new("RGB", (64, 64), "white").save(image_path)
    polygons = (box_polygon(Box(1, 1, 20, 30)), box_polygon(Box(30, 1, 50, 30)))
    annotations = [
        {"points": [v for point in polygon for v in point], "transcription": text}
        for polygon, text in zip(polygons, ("甲乙", "丙丁"))
    ]
    page = read_gbachd_page(image_path, annotations, "test")
    wrong_text = LinePrediction(polygons[0], (), "丙丁", ())
    extra = LinePrediction(box_polygon(Box(1, 40, 20, 60)), (), "外", ())
    prediction = PagePrediction(page.page_id, (wrong_text, extra))
    assert associate_lines((wrong_text.polygon,), polygons, 0.5) == ((0, 0),)
    metrics = evaluate_pages((page,), (prediction,), 0.5)
    assert metrics["edits"] == 5  # Two substitutions, two deletions, one insertion.
    assert metrics["cer"] == 1.25
    assert edit_distance("𠀀|#", "𠀀#") == 1
    with pytest.raises(ValueError, match="every requested page"):
        evaluate_pages((page,), (), 0.5)


def test_checkpoint_restores_optimizer_rng_and_rejects_wrong_vocabulary(tmp_path: Path) -> None:
    torch.manual_seed(19)
    model = nn.Sequential(nn.Linear(3, 4), nn.Dropout(0.3), nn.Linear(4, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    inputs = torch.arange(12, dtype=torch.float32).reshape(4, 3)

    def step(network: nn.Module, optim: torch.optim.Optimizer) -> None:
        optim.zero_grad()
        network(inputs).square().mean().backward()
        optim.step()

    step(model, optimizer)
    identity = checkpoint_identity("test", Vocabulary(("A", "B")), "data", "config")
    path = tmp_path / "state.pt"
    context = DistributedContext(0, 1, torch.device("cpu"))
    precision = Precision.FP32
    save_distributed_checkpoint(
        path, model, optimizer, gradient_scaler(precision), identity, 1, 1, context, precision
    )
    step(model, optimizer)
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    restored = nn.Sequential(nn.Linear(3, 4), nn.Dropout(0.3), nn.Linear(4, 2))
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.01, momentum=0.9)
    assert restore_distributed_checkpoint(
        path, restored, restored_optimizer, gradient_scaler(precision), identity, context, precision
    ) == (1, 1)
    step(restored, restored_optimizer)
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, expected[key], atol=0, rtol=0)
    with pytest.raises(ValueError, match="identity"):
        restore_distributed_checkpoint(
            path,
            restored,
            restored_optimizer,
            gradient_scaler(precision),
            replace(identity, vocabulary_sha256="wrong"),
            context,
            precision,
        )

    for runtime, mode, message in (
        (replace(context, world_size=2), precision, "world size"),
        (context, Precision.BF16, "precision"),
        (replace(context, device=torch.device("cuda")), precision, "original device"),
    ):
        with pytest.raises(ValueError, match=message):
            restore_distributed_checkpoint(
                path,
                restored,
                restored_optimizer,
                gradient_scaler(precision),
                identity,
                runtime,
                mode,
            )


@pytest.mark.data
def test_prepared_tasks_have_disjoint_pixels_and_no_target_character_truth() -> None:
    root = Path(__file__).resolve().parents[1] / "data/prepared/v2"
    if not root.exists():
        pytest.skip("Run kesar prepare for the original local datasets")
    for task in ("mth", "gbachd"):
        seen: set[str] = set()
        for name in (
            "source_train",
            "source_val",
            "source_test",
            "target_train",
            "target_val",
            "target_test",
        ):
            pages = read_pages(root / task / f"{name}.jsonl")
            hashes = {page.pixel_sha256 for page in pages}
            assert not seen & hashes
            seen |= hashes
            if name.startswith("target"):
                assert all(not page.characters for page in pages)
        if task == "gbachd":
            assert all(not page.annotated for page in read_pages(root / task / "target_test.jsonl"))
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["tasks"]["mth"]["counts"]["target_test"] == 660
    assert manifest["tasks"]["gbachd"]["counts"]["target_test"] == 1000
    assert len(manifest["verified_duplicate_exclusions"]) == 6
    assert len(manifest["tasks"]["mth"]["excluded_target_train"]) == 8


def test_verified_duplicate_removal_preserves_tests_and_checks_image_identity(
    tmp_path: Path,
) -> None:
    first_image, second_image = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (64, 64), "white").save(first_image)
    Image.new("RGB", (64, 64), "gray").save(second_image)
    first = read_gbachd_page(first_image, [], "train")
    second = read_gbachd_page(second_image, [], "test")
    document = {
        "schema": 1,
        "pairs": [
            {
                "members": [
                    {"page_id": page.page_id, "image_sha256": page.image_sha256}
                    for page in (first, second)
                ]
            }
        ],
    }
    catalogue = tmp_path / "duplicates.json"
    catalogue.write_text(json.dumps(document))
    assert verified_duplicate_exclusions((first, second), catalogue) == {first.page_id}
    assert verified_duplicate_exclusions((replace(first, split="test"), second), catalogue) == set()
    assert verified_duplicate_exclusions((first, replace(second, split="train")), catalogue) == {
        second.page_id
    }
    with pytest.raises(ValueError, match="does not match"):
        verified_duplicate_exclusions((replace(first, image_sha256="changed"), second), catalogue)
