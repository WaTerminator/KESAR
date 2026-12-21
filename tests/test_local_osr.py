"""Exercise local alignment, candidate batching and the final box sequence."""

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from torch import nn

from kesar.inference.config import INITIAL_DECODE
from kesar.inference.structure_regions import StructureProcedure
from kesar.models.recognition import Recognizer
from kesar.reasoning.local_osr import Window, local_windows
from kesar.training.config import OSRScope
from kesar.training.joint_pseudo import JointPage, finish_joint_page, prepare_line
from kesar.training.recipes import JointTeacher
from kesar.types import Box
from tests.test_teacher_plans import target_page
from tools.analysis.joint_evidence import check_local_repair


def test_local_gaps_preserve_equal_and_long_spans() -> None:
    assert not local_windows((0, 1, 2), (0, 9, 2), 4)
    assert not local_windows((0,) * 4, (1,) * 7, 4)
    assert local_windows((0,) * 4, (1,) * 6, 4) == (Window(0, 4, 0, 6),)
    # A single correct prediction between two gaps cannot be borrowed twice.
    assert local_windows((0,), (1, 0, 2), 4) == (Window(0, 1, 0, 2),)
    # Duplicate tokens use the same rightmost direct match as ABM at distance one.
    assert local_windows((0, 0, 1), (0, 1), 4) == (Window(0, 2, 0, 1),)
    # A split after the final matched character needs one left neighbor.
    assert local_windows((0, 1), (0, 1, 2), 4) == (Window(1, 2, 1, 3),)


class GrayLevelClassifier(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        levels = torch.arange(8, device=images.device)
        return -(images.mean(dim=(1, 2, 3))[:, None] * 255 / 30 - levels).abs()


def test_equal_total_can_hide_a_split_and_a_merge(tmp_path: Path) -> None:
    # Recognize 0 X 3 Y Z 5. The anchors 0, 3 and 5 must keep their exact box coordinates.
    page = target_page(tmp_path)
    line = replace(page.lines[0], text="abcdef")
    page = replace(page, lines=(line,))
    image = np.zeros((60, 20, 3), dtype=np.uint8)
    for i, token in enumerate((0, 6, 3, 6, 7, 5)):
        image[10 * i : 10 * (i + 1)] = token * 30
    boxes = tuple(Box(i, 10 * i, 16, 10 * (i + 1)) for i in range(6))
    teacher = JointTeacher("osr", StructureProcedure.RESPONSE_SUPPORTED, OSRScope.LCS_LOCAL)
    item = prepare_line(line, (0, 0), boxes, tuple(range(6)), image, None, teacher, 96)
    result = finish_joint_page(
        JointPage(page, (item,)),
        teacher,
        cast(Recognizer, GrayLevelClassifier()),
        torch.device("cpu"),
        replace(INITIAL_DECODE, recognition_batch=2),
    ).lines[0]
    assert result.boxes == (
        boxes[0],
        Box(1, 10, 16, 15),
        Box(1, 15, 16, 20),
        boxes[2],
        Box(3, 30, 16, 50),
        boxes[5],
    )
    assert json.loads(result.detail.removeprefix("OSR local "))["windows"] == [
        [1, 2, 1, 3],
        [3, 5, 4, 5],
    ]
    source = replace(result, boxes=boxes, detail="SKE")
    check_local_repair(source, result, tuple(range(6)), JointTeacher.max_fragments)
    changed = replace(result, boxes=(*result.boxes[:3], boxes[3], *result.boxes[4:]))
    with pytest.raises(ValueError, match="outside local OSR"):
        check_local_repair(source, changed, tuple(range(6)), JointTeacher.max_fragments)
