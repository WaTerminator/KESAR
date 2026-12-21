"""Geometry."""

from math import ceil, floor, isfinite

import cv2
import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry import Polygon as ShapelyPolygon

from kesar.types import Box, Polygon

FloatImage = NDArray[np.float32]


RGBImage = NDArray[np.uint8]


BoolImage = NDArray[np.bool_]


def union_boxes(boxes: tuple[Box, ...]) -> Box:
    if not boxes:
        raise ValueError("Cannot union an empty box sequence")
    return Box(
        min(b.x0 for b in boxes),
        min(b.y0 for b in boxes),
        max(b.x1 for b in boxes),
        max(b.y1 for b in boxes),
    )


def box_polygon(box: Box) -> Polygon:
    return ((box.x0, box.y0), (box.x1, box.y0), (box.x1, box.y1), (box.x0, box.y1))


def polygon_bounds(polygon: Polygon) -> Box:
    return Box(
        min(p[0] for p in polygon),
        min(p[1] for p in polygon),
        max(p[0] for p in polygon),
        max(p[1] for p in polygon),
    )


def validate_polygon(polygon: Polygon, width: int, height: int) -> None:
    if len(polygon) < 3 or any(not isfinite(v) for point in polygon for v in point):
        raise ValueError("Polygon requires at least three finite points")
    shape = ShapelyPolygon(polygon)
    if not shape.is_valid or shape.area <= 0:
        raise ValueError(f"Invalid polygon topology: {polygon}")
    if any(x < 0 or y < 0 or x > width or y > height for x, y in polygon):
        raise ValueError(f"Polygon exceeds image extent {width} x {height}: {polygon}")


def polygon_mask(polygon: Polygon, width: int, height: int) -> BoolImage:
    mask = np.zeros((height, width), dtype=np.uint8)
    vertices = np.rint(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
    cv2.fillPoly(mask, [vertices], (1,))
    return np.asarray(mask != 0, dtype=np.bool_)


def integer_bounds(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    if box.x0 < 0 or box.y0 < 0 or box.x1 > width or box.y1 > height:
        raise ValueError(f"Box exceeds image extent {width} x {height}: {box}")
    return floor(box.x0), floor(box.y0), min(width, ceil(box.x1)), min(height, ceil(box.y1))


def crop_character(image: RGBImage, box: Box, size: int, mask: BoolImage | None) -> FloatImage:
    if size < 1:
        raise ValueError("Character crop size must be positive")
    height, width = image.shape[:2]
    x0, y0, x1, y1 = integer_bounds(box, width, height)
    crop = image[y0:y1, x0:x1].copy()
    if mask is not None:
        if mask.shape != (height, width):
            raise ValueError("Character mask does not match image dimensions")
        crop[~mask[y0:y1, x0:x1]] = 255
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    # The reference crops directly to 96 x 96, without aspect-ratio letterboxing.
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.asarray(resized, dtype=np.float32)[None] / 255.0


def polygon_iou(first: Polygon, second: Polygon) -> float:
    a, b = ShapelyPolygon(first), ShapelyPolygon(second)
    if not a.is_valid or not b.is_valid:
        raise ValueError("IoU requires valid polygons")
    union = a.union(b).area
    return float(a.intersection(b).area / union) if union > 0 else 0.0


def pairwise_polygon_iou(
    first: tuple[Polygon, ...], second: tuple[Polygon, ...]
) -> NDArray[np.float64]:
    """Compute the scalar IoU definition in GEOS batches without rebuilding shapes."""
    if not first or not second:
        return np.zeros((len(first), len(second)), dtype=np.float64)
    a = np.asarray([ShapelyPolygon(polygon) for polygon in first], dtype=object)
    b = np.asarray([ShapelyPolygon(polygon) for polygon in second], dtype=object)
    if not np.all(shapely.is_valid(a)) or not np.all(shapely.is_valid(b)):
        raise ValueError("IoU requires valid polygons")
    union = np.asarray(shapely.area(shapely.union(a[:, None], b[None, :])), dtype=np.float64)
    intersection = np.asarray(
        shapely.area(shapely.intersection(a[:, None], b[None, :])), dtype=np.float64
    )
    return np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)


def assign_boxes_to_polygons(
    polygons: tuple[Polygon, ...], boxes: tuple[Box, ...]
) -> tuple[tuple[Box, ...], ...]:
    """Keep a box only when exactly one polygon covers its center, including boundaries."""
    groups: list[list[Box]] = [[] for _ in polygons]
    if polygons and boxes:
        shapes = np.asarray([ShapelyPolygon(polygon) for polygon in polygons], dtype=object)
        # Bound the pairwise predicate matrix while retaining original box order.
        for start in range(0, len(boxes), 512):
            chunk = boxes[start : start + 512]
            centers = shapely.points(np.asarray([box.center for box in chunk], dtype=np.float64))
            covered = np.asarray(shapely.covers(shapes[:, None], centers[None, :]), dtype=np.bool_)
            unique = covered.sum(axis=0) == 1
            rows, columns = np.nonzero(covered & unique[None, :])
            for row, column in zip(rows, columns):
                groups[row].append(chunk[column])
    return tuple(tuple(group) for group in groups)
