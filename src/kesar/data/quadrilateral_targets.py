"""Project character and affinity quadrilaterals without rectangularizing them."""

from dataclasses import dataclass
from math import atan, cos, isfinite, sin, sqrt
from warnings import warn

import cv2
import numpy as np

from kesar.character_geometry import CharacterGeometry, Quadrilateral, QuadVertices, TextDirection
from kesar.geometry import FloatImage
from kesar.types import Polygon


class CollapsedGaussianTargetError(ValueError):
    """Integer expansion cannot represent a two-dimensional target."""


@dataclass(frozen=True)
class ConfidenceRegion:
    polygon: Polygon
    weight: float

    def __post_init__(self) -> None:
        if not isfinite(self.weight) or not 0 <= self.weight <= 1:
            raise ValueError(f"Confidence must lie in [0, 1]: {self.weight}")
        if len(self.polygon) < 3 or any(
            not all(isfinite(value) for value in point) for point in self.polygon
        ):
            raise ValueError(f"Invalid confidence polygon: {self.polygon}")


def submitted_gaussian() -> FloatImage:
    """Retain the original float32 density rounding before peak normalization."""
    offset = np.arange(200, dtype=np.float64) - 100
    distance = offset[:, None] ** 2 / 45**2 + offset[None, :] ** 2 / 45**2
    density = np.asarray(1 / 2 / np.pi / 45**2 * np.exp(-1 / 2 * distance), dtype=np.float32)
    circle = cv2.circle(np.zeros((200, 200), dtype=np.float32), (100, 100), 100, (1,), -1)
    density *= np.asarray(circle, dtype=np.float32)
    return np.asarray(density / density.max(), dtype=np.float32)


def enlarge_quadrilateral(
    vertices: QuadVertices,
    width: int,
    height: int,
    expansion: tuple[float, float],
    direction: TextDirection,
) -> FloatImage:
    """Submitted diagonal expansion, including its corner order and rounding.

    The slope epsilon is retained for behavioral comparison. Degenerate or
    nonfinite geometry raises instead of entering the original silent except.
    """
    points = np.asarray(vertices, dtype=np.float32)
    points = np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)
    first_slope = (points[2, 1] - points[0, 1]) / (points[2, 0] - points[0, 0] + 10e-8)
    second_slope = (points[1, 1] - points[3, 1]) / (points[1, 0] - points[3, 0] + 10e-8)
    if first_slope == second_slope:
        raise ValueError(f"Parallel quadrilateral diagonals: {vertices}")
    first_offset = points[0, 1] - first_slope * points[0, 0]
    second_offset = points[3, 1] - second_slope * points[3, 0]
    x = (second_offset - first_offset) / (first_slope - second_slope)
    center = np.asarray((x, first_slope * x + first_offset), dtype=np.float32)
    if not np.isfinite(center).all():
        raise ValueError(f"Non-finite expansion center: {vertices}")
    ex, ey = expansion[::-1] if direction == TextDirection.HORIZONTAL else expansion
    expanded: list[tuple[int, int]] = []
    for index, (point, signs) in enumerate(zip(points, ((-1, -1), (1, -1), (1, 1), (-1, 1)))):
        # Preserve endpoint order because the submitted slope includes epsilon.
        delta = point - center if index in (1, 2) else center - point
        angle = abs(atan(delta[1] / (delta[0] + 10e-8)))
        distance = sqrt(delta[1] ** 2 + delta[0] ** 2)
        dx = abs(cos(angle) * ex * distance)
        dy = abs(sin(angle) * ey * distance)
        expanded.append(
            (
                int(np.clip(point[0] + signs[0] * dx, 0, width)),
                int(np.clip(point[1] + signs[1] * dy, 0, height)),
            )
        )
    return np.asarray(expanded, dtype=np.float32)


def affinity_vertices(
    first: Quadrilateral, second: Quadrilateral, direction: TextDirection
) -> QuadVertices:
    """Use all character corners, including perspective and rotation."""
    a, b = (
        np.asarray(first.vertices, dtype=np.float32),
        np.asarray(second.vertices, dtype=np.float32),
    )
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    if direction == TextDirection.VERTICAL:
        corners = (
            (a[0] + a[-1] + ac) / 3,
            (a[1:3].sum(axis=0) + ac) / 3,
            (b[1:3].sum(axis=0) + bc) / 3,
            (b[0] + b[-1] + bc) / 3,
        )
    else:
        corners = (
            (a[:2].sum(axis=0) + ac) / 3,
            (b[:2].sum(axis=0) + bc) / 3,
            (b[2:].sum(axis=0) + bc) / 3,
            (a[2:].sum(axis=0) + ac) / 3,
        )
    vertices = tuple((float(point[0]), float(point[1])) for point in corners)
    return vertices[0], vertices[1], vertices[2], vertices[3]


def projected_gaussian(
    vertices: QuadVertices,
    width: int,
    height: int,
    expansion: tuple[float, float],
    direction: TextDirection,
    gaussian: FloatImage,
) -> tuple[int, int, FloatImage]:
    points = enlarge_quadrilateral(vertices, width, height, expansion, direction)
    left, top = (int(value) for value in points.min(axis=0))
    right, bottom = (int(value) for value in points.max(axis=0))
    if right <= left or bottom <= top or abs(cv2.contourArea(points)) < 1e-8:
        raise CollapsedGaussianTargetError(
            f"Degenerate expanded Gaussian target: {vertices} -> {points.tolist()}"
        )
    square = np.asarray(((0, 0), (200, 0), (200, 200), (0, 200)), dtype=np.float32)
    transform = cv2.getPerspectiveTransform(square, points - np.asarray((left, top), np.float32))
    patch = np.asarray(
        cv2.warpPerspective(gaussian, transform, (right - left, bottom - top)), np.float32
    )
    return left, top, patch


def render_confidence_mask(
    width: int, height: int, regions: tuple[ConfidenceRegion, ...]
) -> FloatImage:
    """Preserve ordered confidence fills; ignored regions cannot be reopened."""
    mask = np.ones((height, width), dtype=np.float32)
    for region in regions:
        cv2.fillPoly(mask, [np.asarray(region.polygon, dtype=np.int32)], (region.weight,))
    for region in regions:
        if region.weight == 0:
            cv2.fillPoly(mask, [np.asarray(region.polygon, dtype=np.int32)], (0,))
    return mask


def _zero_area_affinity(points: FloatImage) -> bool:
    """Recognize collinearity at the precision of the stored control points.

    Roundoff can give a rotated zero-area link a tiny nonzero shoelace area.
    One coordinate ULP times the L1 perimeter bounds that area uncertainty;
    this is a numerical validity check, not a minimum glyph/link size rule.
    """
    coordinates = np.asarray(points, dtype=np.float64)
    perimeter = float(np.abs(coordinates - np.roll(coordinates, -1, axis=0)).sum())
    coordinate_ulp = float(np.spacing(np.abs(points).max()))
    return abs(cv2.contourArea(points)) <= max(1e-8, coordinate_ulp * perimeter)


def render_quadrilateral_targets(
    width: int,
    height: int,
    groups: tuple[CharacterGeometry, ...],
    confidence: tuple[ConfidenceRegion, ...],
) -> tuple[FloatImage, FloatImage]:
    if min(width, height) < 1:
        raise ValueError(f"Invalid target dimensions: {width}x{height}")
    maps = np.zeros((2, height, width), dtype=np.float32)
    gaussian = submitted_gaussian()
    for index, group in enumerate(groups):
        affinities = tuple(
            affinity_vertices(a, b, group.direction)
            for a, b in zip(group.quadrilaterals, group.quadrilaterals[1:])
        )
        for channel, geometries, expansion in (
            (0, tuple(quad.vertices for quad in group.quadrilaterals), (0.2, 0.3)),
            (1, affinities, (0.4, 0.4)),
        ):
            for position, vertices in enumerate(geometries):
                points = np.asarray(vertices, dtype=np.float32)
                if channel == 1 and np.min(points.max(axis=0) - points.min(axis=0)) < 3:
                    continue
                if channel == 1 and _zero_area_affinity(points):
                    # Coincident axial centers can produce a zero-area link
                    # between valid characters. Rotation gives its AABB a
                    # nonzero extent; expanding it can paint most of a page.
                    warn(
                        f"Omitting zero-area derived affinity: group={index}, "
                        f"index={position}, vertices={vertices}; character targets retained",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                try:
                    left, top, patch = projected_gaussian(
                        vertices,
                        width,
                        height,
                        expansion,
                        group.direction,
                        gaussian,
                    )
                except ValueError as error:
                    if channel == 1 and isinstance(error, CollapsedGaussianTargetError):
                        # A valid thin link can lose its area during integer
                        # expansion. Do not invent a wider positive target.
                        warn(
                            f"Omitting affinity collapsed by integer expansion: "
                            f"group={index}, index={position}: {error}; character targets retained",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        continue
                    raise ValueError(
                        f"Invalid target: group={index}, channel={channel}, index={position}: {error}"
                    ) from error
                view = maps[channel, top : top + patch.shape[0], left : left + patch.shape[1]]
                np.maximum(view, patch, out=view)
    return maps, render_confidence_mask(width, height, confidence)
