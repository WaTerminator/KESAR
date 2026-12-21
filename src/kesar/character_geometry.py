"""Character control points, independent of rectangular crop envelopes."""

from dataclasses import dataclass
from math import isfinite

from kesar.types import Box
from kesar.types import TextDirection as TextDirection

Point = tuple[float, float]
QuadVertices = tuple[Point, Point, Point, Point]


@dataclass(frozen=True)
class Quadrilateral:
    """Four ordered page-space control points, without a half-open +1 offset."""

    vertices: QuadVertices

    def __post_init__(self) -> None:
        if len(self.vertices) != 4 or any(
            len(point) != 2 or not all(isfinite(value) for value in point)
            for point in self.vertices
        ):
            raise ValueError(f"Expected four finite character vertices: {self.vertices}")
        area = sum(
            first[0] * second[1] - second[0] * first[1]
            for first, second in zip(self.vertices, self.vertices[1:] + self.vertices[:1])
        )
        if abs(area) <= 1e-8:
            raise ValueError(f"Degenerate character quadrilateral: {self.vertices}")

    @property
    def bounds(self) -> Box:
        """Continuous envelope for spatial indexing; never a training target."""
        xs, ys = zip(*self.vertices)
        return Box(min(xs), min(ys), max(xs), max(ys))


@dataclass(frozen=True)
class CharacterGeometry:
    quadrilaterals: tuple[Quadrilateral, ...]
    direction: TextDirection

    def __post_init__(self) -> None:
        if not isinstance(self.direction, TextDirection):
            raise ValueError(f"Unknown text direction: {self.direction!r}")


def pixel_envelope(quad: Quadrilateral, width: int, height: int) -> Box:
    """Adapt submitted inclusive control points for a bounded rectangular crop."""
    bounds = quad.bounds
    if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > width or bounds.y1 > height:
        raise ValueError(f"Character quadrilateral outside {width}x{height}: {quad.vertices}")
    return Box(bounds.x0, bounds.y0, min(width, bounds.x1 + 1), min(height, bounds.y1 + 1))
