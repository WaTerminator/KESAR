"""Image-supported behavior of the submitted SKE path without teacher responses."""

import numpy as np

from kesar.geometry import RGBImage
from kesar.inference.scores import PageScores
from kesar.inference.submitted_structure import rectified_line_proposal, submitted_page_region
from kesar.types import Polygon

LINE: Polygon = ((20, 10), (44, 10), (44, 110), (20, 110))


def test_submitted_count_branch_retains_visible_glyphs_with_no_response() -> None:
    image: RGBImage = np.full((120, 64, 3), 255, dtype=np.uint8)
    for center in (35, 85):
        image[center - 6 : center + 7, 30:34] = 0
        image[center - 2 : center + 2, 24:41] = 0
    scores = PageScores(np.zeros((2, 60, 32), dtype=np.float32), 64, 120, 2.0)
    image.flags.writeable = False
    scores.native.flags.writeable = False

    result = rectified_line_proposal(image, submitted_page_region(scores), LINE, "AB")

    assert result.equal_gap_used
    assert result.shape_count == 0
    assert result.confidence == 0.5
    assert len(result.boxes) == 2
    assert len(result.geometry.quadrilaterals) == 2
    for box, center in zip(result.boxes, (35, 85), strict=True):
        assert box.x0 <= 32 < box.x1 and box.y0 <= center < box.y1
        assert 0 <= box.x0 < box.x1 <= 64 and 0 <= box.y0 < box.y1 <= 120


def test_submitted_count_branch_does_not_invent_ink_on_a_blank_line() -> None:
    image: RGBImage = np.full((120, 64, 3), 255, dtype=np.uint8)
    scores = PageScores(np.zeros((2, 60, 32), dtype=np.float32), 64, 120, 2.0)

    result = rectified_line_proposal(image, submitted_page_region(scores), LINE, "AB")

    assert result.equal_gap_used
    assert result.shape_count == 0
    assert result.boxes == ()
    assert result.geometry.quadrilaterals == ()
