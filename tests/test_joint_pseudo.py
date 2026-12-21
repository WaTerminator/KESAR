"""Exercise T5 eligibility, masked crops and training-map rendering without a checkpoint."""

from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from torch import nn

from kesar.character_geometry import TextDirection
from kesar.data.datasets import target_records
from kesar.data.images import read_rgb
from kesar.data.quadrilateral_records import QuadrilateralSegmentationRecord, quadrilateral_record
from kesar.data.quadrilateral_targets import render_quadrilateral_targets
from kesar.data.vocabulary import build_vocabulary
from kesar.inference.config import INITIAL_DECODE
from kesar.inference.scores import PageScores
from kesar.inference.structure_regions import StructureProcedure
from kesar.inference.submitted_structure import RectifiedLine
from kesar.models.recognition import Recognizer
from kesar.training.candidate_batches import predicted_indices, target_probabilities
from kesar.training.config import OSRScope
from kesar.training.joint_pseudo import (
    JointPage,
    ProposedLine,
    finish_joint_page,
    prepare_line,
    rectified_joint_pseudo,
)
from kesar.training.pseudo import rectangular_joint_pseudo
from kesar.training.recipes import JointTeacher
from kesar.types import Box, RejectReason
from tests.test_teacher_plans import target_page


class WhiteCropClassifier(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Reject black borders from masked polygons.
        assert torch.all(images == 1)
        return torch.zeros(len(images), 2)


def test_target_columns_keep_repeated_tokens_and_full_vocabulary_mass() -> None:
    device = torch.device("cpu")
    pixels = np.array([0, 64, 255], dtype=np.uint8).reshape(3, 1, 1, 1)
    columns = np.array([[0, 1, 0], [1, 2, 0], [2, 2, 2]], dtype=np.int64)
    head = nn.Linear(1, 3, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[-1.0], [2.0], [3.0]]))
    model = cast(Recognizer, nn.Sequential(nn.Flatten(), head).eval())
    logits = model(torch.tensor(pixels).float() / 255)
    expected = logits.softmax(dim=1).gather(1, torch.tensor(columns))
    actual = target_probabilities(pixels, columns, model, device, 2)
    np.testing.assert_allclose(actual, expected.detach().numpy(), atol=1e-7)
    assert predicted_indices(pixels, model, device, 2) == [0, 2, 2]
    with torch.no_grad():
        head.weight[2, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="full-vocabulary"):
        target_probabilities(pixels, columns, model, device, 2)
    with pytest.raises(FloatingPointError, match="ABM"):
        predicted_indices(pixels, model, device, 2)


def test_legacy_vertical_t5_masks_wide_lines_and_refuses_validation(tmp_path: Path) -> None:
    page = target_page(tmp_path)
    wide = replace(page.lines[0], polygon=((1, 10), (89, 10), (89, 40), (1, 40)))
    page = replace(page, lines=(wide,))
    image = read_rgb(page.image_path)
    scores = PageScores(np.zeros((2, 64, 48), dtype=np.float32), 96, 128, 2.0)
    teacher = JointTeacher("ske_refresh", StructureProcedure.RESPONSE_SUPPORTED)
    args = (
        image,
        scores,
        teacher,
        None,
        build_vocabulary((page,)),
        torch.device("cpu"),
        INITIAL_DECODE,
    )
    pseudo = rectangular_joint_pseudo(page, *args)
    assert pseudo.groups == () and pseudo.ignored == (wide.polygon,)
    assert pseudo.lines[0].status == "unsupported_layout"
    with pytest.raises(ValueError, match="line-only training"):
        rectangular_joint_pseudo(replace(page, split="val"), *args)


@pytest.mark.parametrize("scope", list(OSRScope))
def test_horizontal_partition_and_background_mask(tmp_path: Path, scope: OSRScope) -> None:
    classifier = cast(Recognizer, WhiteCropClassifier())
    image = np.full((24, 64, 3), 255, dtype=np.uint8)
    image[:4] = 0
    mask = image[:, :, 0] != 0
    teacher = JointTeacher("osr", StructureProcedure.RECTIFIED_QUADS, scope)
    boxes = (Box(4, 1, 60, 23),)

    frame = RectifiedLine(image, image[:, :, 0], mask.astype(np.uint8) * 255, np.eye(3), 24, True)
    page = target_page(tmp_path)
    lines = tuple(
        replace(page.lines[0], line_id=str(i), text=text)
        for i, text in enumerate(("甲乙", "乙", "甲乙甲"))
    )
    page = replace(page, lines=lines)
    vocab = build_vocabulary((page,))
    prepared = JointPage(
        page,
        tuple(
            prepare_line(line, frame, boxes, vocab.encode(line.text), image, mask, teacher, 96)
            for line in lines
        ),
    )
    split, intact, rejected = finish_joint_page(
        prepared,
        teacher,
        classifier,
        torch.device("cpu"),
        replace(INITIAL_DECODE, recognition_batch=4),
    ).lines
    assert split.geometry and split.geometry.direction == TextDirection.HORIZONTAL
    assert tuple(q.bounds for q in split.geometry.quadrilaterals) == (
        Box(4, 1, 32, 23),
        Box(32, 1, 60, 23),
    )
    assert intact.geometry and tuple(q.bounds for q in intact.geometry.quadrilaterals) == boxes
    assert ("score=" in intact.detail) == (scope == OSRScope.ALL_LINES)
    assert rejected.status == RejectReason.NO_FEASIBLE_PARTITION
    assert not rejected.boxes
    assert not image[:4].any()


def test_rectified_local_osr_preserves_unsolved_span_through_rendering(tmp_path: Path) -> None:
    page = target_page(tmp_path)
    line = replace(page.lines[0], text="乙" * 7)
    page = replace(page, lines=(line,))
    image = np.full((128, 96, 3), 255, dtype=np.uint8)
    frame = RectifiedLine(image, image[:, :, 0], None, np.eye(3), 96, False)
    boxes = tuple(Box(30, y, 58, y + 20) for y in (10, 35, 60, 85))
    teacher = JointTeacher("osr", StructureProcedure.RECTIFIED_QUADS, OSRScope.LCS_LOCAL)
    # A seven-character unanchored gap exceeds the local search limit.
    item = prepare_line(line, frame, boxes, (1,) * 7, image, None, teacher, 96)
    pseudo = finish_joint_page(
        JointPage(page, (item,)),
        teacher,
        cast(Recognizer, WhiteCropClassifier()),
        torch.device("cpu"),
        INITIAL_DECODE,
    )
    (record,) = target_records((page,), (pseudo,), osr_scope=teacher.osr_scope)
    assert isinstance(record, QuadrilateralSegmentationRecord)
    assert tuple(q.bounds for q in record.groups[0].quadrilaterals) == boxes
    maps, mask = render_quadrilateral_targets(96, 128, record.groups, record.confidence)
    assert maps[0].max() > 0 and mask[20, 40] == pytest.approx(pseudo.lines[0].supervision_weight)
    for scope in (OSRScope.ALL_LINES, OSRScope.COUNT_MISMATCH):
        with pytest.raises(ValueError, match="cover every character"):
            target_records((page,), (pseudo,), osr_scope=scope)


def test_count_mismatch_keeps_boundaries_between_split_and_merge_requests(tmp_path: Path) -> None:
    page = target_page(tmp_path)
    image = np.full((80, 40, 3), 255, dtype=np.uint8)
    boxes = (Box(1, 0, 36, 29), Box(3, 37, 39, 80))
    lines = tuple(
        replace(page.lines[0], line_id=str(i), text=text)
        for i, text in enumerate(("甲乙", "甲甲", "乙"))
    )
    page = replace(page, lines=lines)
    vocab = build_vocabulary((page,))
    teacher = JointTeacher("osr", StructureProcedure.RESPONSE_SUPPORTED, OSRScope.COUNT_MISMATCH)
    frame = (25, 6)

    def prepare(plan: JointTeacher) -> JointPage:
        return JointPage(
            page,
            tuple(
                prepare_line(line, frame, proposals, vocab.encode(line.text), image, None, plan, 96)
                for line, proposals in zip(lines, (boxes[:1], boxes, boxes), strict=True)
            ),
        )

    prepared = prepare(teacher)
    middle = prepared.lines[1]
    assert isinstance(middle, ProposedLine) and middle.recombination is None
    model = cast(Recognizer, WhiteCropClassifier())
    device = torch.device("cpu")
    split, kept, merged = finish_joint_page(prepared, teacher, model, device, INITIAL_DECODE).lines
    unrestricted = replace(teacher, osr_scope=OSRScope.ALL_LINES)
    original = finish_joint_page(prepare(unrestricted), unrestricted, model, device, INITIAL_DECODE)
    assert (split, merged) == (original.lines[0], original.lines[2])
    assert len(split.boxes) == 2 and merged.boxes == (Box(26, 6, 64, 86),)
    # Uniform logits make the unrestricted DP break the tie with a (3, 1) partition.
    assert kept.boxes != original.lines[1].boxes
    assert kept.boxes == (Box(26, 6, 61, 35), Box(28, 43, 64, 86))
    assert kept.status == "accepted" and kept.supervision_weight == 1
    assert "score=" not in kept.detail


def test_t5_cannot_train_on_equal_gap_substitutes_or_as_negative_background(tmp_path: Path) -> None:
    page = target_page(tmp_path)
    image = read_rgb(page.image_path)
    native = np.zeros((2, 64, 48), dtype=np.float32)
    scores = PageScores(native, 96, 128, 2.0)
    vocab = build_vocabulary((page,))
    for stage in ("osr", "ske_refresh"):
        teacher = JointTeacher(stage, StructureProcedure.RECTIFIED_QUADS)
        model = cast(Recognizer, WhiteCropClassifier()) if stage == "osr" else None

        pseudo = rectified_joint_pseudo(
            page, image, scores, teacher, model, vocab, torch.device("cpu"), INITIAL_DECODE
        )
        assert pseudo.lines[0].status == "no_foreground"
        record = quadrilateral_record(page, pseudo)
        maps, mask = render_quadrilateral_targets(96, 128, record.groups, record.confidence)
        assert not maps.any() and mask[32, 47] == 0 and mask[0, 0] == 1
        with pytest.raises(ValueError, match="line-only training"):
            rectified_joint_pseudo(
                replace(page, split="val"),
                image,
                scores,
                teacher,
                model,
                vocab,
                torch.device("cpu"),
                INITIAL_DECODE,
            )
