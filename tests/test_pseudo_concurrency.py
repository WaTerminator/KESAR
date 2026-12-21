from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kesar.data.adapters import read_gbachd_page
from kesar.data.targets import render_reference_targets
from kesar.data.vocabulary import Vocabulary
from kesar.geometry import box_polygon
from kesar.inference.config import INITIAL_DECODE
from kesar.inference.scores import PageScores
from kesar.reasoning.structure import INITIAL_STRUCTURE
from kesar.training.pseudo import generate_structure_pseudo
from kesar.types import Box


def test_structure_threads_preserve_boxes_rejections_order_and_frozen_maps(tmp_path: Path) -> None:
    path = tmp_path / "page.png"
    Image.new("RGB", (64, 128), "white").save(path)
    boxes = (Box(10, 10, 30, 30), Box(10, 45, 30, 65), Box(10, 80, 30, 100))
    maps, _ = render_reference_targets(64, 128, (boxes,), ())
    polygon = box_polygon(Box(1, 1, 40, 120))
    page = read_gbachd_page(
        path,
        [{"points": [v for point in polygon for v in point], "transcription": "甲乙丙"}],
        "train",
    )
    empty = replace(
        page,
        page_id="empty",
        lines=(replace(page.lines[0], polygon=box_polygon(Box(45, 1, 63, 120))),),
    )
    ignored = replace(
        page, page_id="ignored", lines=(replace(page.lines[0], ignore_reason="invalid_polygon"),)
    )
    cases = (page, empty, ignored) * 5
    scores = PageScores(maps, 64, 128, 1.0)
    original = maps.copy()
    vocabulary = Vocabulary(tuple(sorted("甲乙丙")))

    def generate(index: int) -> object:
        return generate_structure_pseudo(
            cases[index], scores, "ske", vocabulary, INITIAL_DECODE, INITIAL_STRUCTURE
        )

    expected = tuple(map(generate, range(len(cases))))
    with ThreadPoolExecutor(max_workers=8) as pool:
        actual = tuple(pool.map(generate, range(len(cases))))
    assert actual == expected
    accepted = generate_structure_pseudo(
        page, scores, "ske", vocabulary, INITIAL_DECODE, INITIAL_STRUCTURE
    )
    assert len(accepted.groups) == 1 and len(accepted.groups[0]) == 3
    assert accepted.lines[0].detail == "SKE edits=(); count_error=0.0"
    rejected = generate_structure_pseudo(
        empty, scores, "ske", vocabulary, INITIAL_DECODE, INITIAL_STRUCTURE
    )
    assert rejected.lines[0].status == "no_foreground" and not rejected.groups
    raw = generate_structure_pseudo(
        empty, scores, "raw", vocabulary, INITIAL_DECODE, INITIAL_STRUCTURE
    )
    assert raw.lines[0].status == "no_foreground"
    np.testing.assert_array_equal(maps, original)
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = pool.submit(
            generate_structure_pseudo,
            replace(page, split="val"),
            scores,
            "ske",
            vocabulary,
            INITIAL_DECODE,
            INITIAL_STRUCTURE,
        )
        with pytest.raises(ValueError, match="training pages"):
            result.result()
