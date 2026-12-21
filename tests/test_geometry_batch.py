"""Preserve scalar geometry and assignment behavior when batching GEOS work."""

import numpy as np
import pytest

from kesar.evaluation import associate_lines
from kesar.geometry import assign_boxes_to_polygons, box_polygon, pairwise_polygon_iou, polygon_iou
from kesar.types import Box


def test_batch_iou_is_exact_for_overlaps_disjoint_and_nonrectangular_shapes() -> None:
    polygons = (
        box_polygon(Box(0, 0, 10, 10)),
        box_polygon(Box(5, 0, 15, 10)),
        box_polygon(Box(30, 0, 40, 10)),
        ((0.0, 0.0), (12.0, 2.0), (8.0, 14.0), (4.0, 5.0), (0.0, 12.0)),
    )
    expected = np.asarray([[polygon_iou(a, b) for b in polygons] for a in polygons])
    np.testing.assert_array_equal(pairwise_polygon_iou(polygons, polygons), expected)
    assert associate_lines(polygons, polygons, 0.5) == tuple((i, i) for i in range(4))
    assert pairwise_polygon_iou((), polygons).shape == (0, 4)
    with pytest.raises(ValueError, match="valid polygons"):
        pairwise_polygon_iou((polygons[0],), (((0, 0), (10, 10), (0, 10), (10, 0)),))


def test_center_assignment_preserves_unique_boundaries_ambiguity_and_polygon_shape() -> None:
    polygons = (
        box_polygon(Box(0, 0, 10, 10)),
        box_polygon(Box(10, 0, 20, 10)),
        ((30.0, 0.0), (40.0, 0.0), (40.0, 10.0), (35.0, 5.0), (30.0, 10.0)),
    )
    first = Box(2, 2, 4, 4)
    boundary = Box(0, -1, 2, 1)
    ambiguous = Box(9, 4, 11, 6)
    outside = Box(24, 4, 26, 6)
    concavity = Box(34, 7, 36, 9)
    second = Box(14, 4, 16, 6)
    boxes = (second, first, ambiguous, boundary, outside, concavity)
    assert assign_boxes_to_polygons(polygons, boxes) == ((first, boundary), (second,), ())
    assert assign_boxes_to_polygons(polygons, ()) == ((), (), ())
    assert assign_boxes_to_polygons((), boxes) == ()


def test_center_assignment_preserves_order_across_chunks() -> None:
    polygon = box_polygon(Box(0, 0, 2000, 10))
    boxes = tuple(Box(x, 0, x + 1, 2) for x in reversed(range(1025)))
    assert assign_boxes_to_polygons((polygon,), boxes) == (boxes,)
