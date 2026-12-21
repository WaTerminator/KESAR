"""Render Gaussian region/affinity targets and supervision masks."""

import cv2
import numpy as np
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.strtree import STRtree

from kesar.data.supervision import WeightedPolygon
from kesar.geometry import FloatImage, box_polygon, polygon_mask
from kesar.types import Box, PageRecord, Polygon


def source_groups(page: PageRecord) -> tuple[tuple[Box, ...], ...]:
    if not page.annotated or not page.characters:
        raise ValueError(
            f"Character-supervised targets require character annotations: {page.page_id}"
        )
    shapes = [ShapelyPolygon(line.polygon) for line in page.lines]
    tree = STRtree(shapes)
    groups: list[list[Box]] = [[] for _ in shapes]
    unassigned: list[tuple[Box, ...]] = []
    for character in page.characters:
        indices = tree.query(Point(character.box.center), predicate="covered_by")
        if len(indices) == 1:
            groups[int(indices[0])].append(character.box)
        else:
            # Region supervision remains valid; ambiguous line membership must
            # not invent an affinity connection to another character.
            unassigned.append((character.box,))
    return tuple(
        tuple(sorted(group, key=lambda b: (b.center[1], b.center[0]))) for group in groups if group
    ) + tuple(unassigned)


def reference_gaussian() -> FloatImage:
    """The reference 200-pixel, sigma-45 circular Gaussian, normalized to one."""
    coordinates = np.arange(200, dtype=np.float64) - 100
    radius_squared = coordinates[:, None] ** 2 + coordinates[None, :] ** 2
    return np.asarray(
        np.exp(-radius_squared / (2 * 45**2)) * (radius_squared <= 100**2), dtype=np.float32
    )


def _enlarged_quad(
    polygon: Polygon, width: int, height: int, expansion: tuple[float, float]
) -> FloatImage:
    points = np.asarray(polygon, dtype=np.float64)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Gaussian projection requires four finite clockwise points")
    # Diagonal intersection remains well defined for a skewed affinity quad.
    diagonal = np.column_stack((points[2] - points[0], points[3] - points[1]))
    if abs(float(np.linalg.det(diagonal))) < 1e-9:
        raise ValueError(f"Degenerate Gaussian quadrilateral: {polygon}")
    fraction = np.linalg.solve(diagonal, points[1] - points[0])[0]
    center = points[0] + fraction * (points[2] - points[0])
    directions = np.asarray(((-1, -1), (1, -1), (1, 1), (-1, 1)))
    expanded = points + directions * np.abs(points - center) * np.asarray(expansion)
    # Reference coordinates are integers and clipped before the warp.
    return np.asarray(np.clip(expanded, (0, 0), (width, height)).astype(np.int32), dtype=np.float32)


def _project_gaussian(
    canvas: FloatImage, polygon: Polygon, expansion: tuple[float, float], gaussian: FloatImage
) -> None:
    height, width = canvas.shape
    points = _enlarged_quad(polygon, width, height, expansion)
    left, top = points.min(axis=0).astype(np.int32)
    right, bottom = points.max(axis=0).astype(np.int32)
    if right <= left or bottom <= top:
        return
    source = np.asarray(((0, 0), (200, 0), (200, 200), (0, 200)), dtype=np.float32)
    transform = cv2.getPerspectiveTransform(
        source, points - np.asarray((left, top), dtype=np.float32)
    )
    warped = cv2.warpPerspective(gaussian, transform, (int(right - left), int(bottom - top)))
    canvas[top:bottom, left:right] = np.maximum(canvas[top:bottom, left:right], warped)


def render_reference_targets(
    width: int,
    height: int,
    groups: tuple[tuple[Box, ...], ...],
    ignored: tuple[Polygon, ...],
    *,
    weights: tuple[WeightedPolygon, ...] = (),
) -> tuple[FloatImage, FloatImage]:
    """Render full-resolution maps before shared augmentation and downsampling.

    Groups are vertical text in reading order. Region expansion is (0.2, 0.3)
    and affinity expansion is (0.4, 0.4), as in the submitted configuration.
    Invalid/unknown line polygons are excluded from both channel losses.
    Optional line confidence weights share the existing polygon geometry.
    Overlaps take the minimum weight and ignored polygons always take precedence;
    this preserves the rewrite's line-isolation contract rather than the original
    caller's sequential rectangular confidence fills.
    """
    if width < 1 or height < 1:
        raise ValueError("Target dimensions must be positive")
    maps = np.zeros((2, height, width), dtype=np.float32)
    valid = np.ones((height, width), dtype=np.float32)
    gaussian = reference_gaussian()
    for group in groups:
        for box in group:
            _project_gaussian(maps[0], box_polygon(box), (0.2, 0.3), gaussian)
        for first, second in zip(group, group[1:]):
            if second.center[1] <= first.center[1]:
                continue
            affinity = (
                ((2 * first.x0 + first.center[0]) / 3, first.center[1]),
                ((2 * first.x1 + first.center[0]) / 3, first.center[1]),
                ((2 * second.x1 + second.center[0]) / 3, second.center[1]),
                ((2 * second.x0 + second.center[0]) / 3, second.center[1]),
            )
            extents = np.ptp(np.asarray(affinity), axis=0)
            if float(extents.min()) >= 3:
                _project_gaussian(maps[1], affinity, (0.4, 0.4), gaussian)
    for weighted in weights:
        inside = polygon_mask(weighted.polygon, width, height)
        valid[inside] = np.minimum(valid[inside], weighted.weight)
    for polygon in ignored:
        valid[polygon_mask(polygon, width, height)] = 0
    return maps, valid
