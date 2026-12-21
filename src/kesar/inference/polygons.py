"""CRAFT polygon decoding with explicit weak-support connection rules."""

from math import atan2, cos, sin, sqrt

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon
from skimage.segmentation import watershed

from kesar.geometry import FloatImage
from kesar.inference.character_regions import character_boxes as character_boxes
from kesar.inference.character_regions import seeded_character_boxes as seeded_character_boxes
from kesar.types import Polygon

LINE_CONNECTION_RULE = "weak_extent_serial_v1"


def _line_labels(
    text: FloatImage, connections: FloatImage, low: float, high: float, link: float
) -> NDArray[np.int32]:
    """Keep weak extents without letting weak bridges merge parallel lines.

    Inputs are transposed: the reading direction is the x axis. Independent
    region/affinity thresholds establish confident cores. The legacy sum mask
    supplies their extent, not an unconditional license to merge them.

    A weak component may join multiple cores only when *all* cores form a
    serial chain: consecutive x intervals do not overlap and their y intervals
    overlap. Ambiguous components grow from separate markers by watershed.
    Cores without a high region peak supply extent but are not independent
    markers. This retains low-confidence parts attached to a confident line.
    """
    strong = (text > low) | (connections > link)
    weak = strong | (text + connections > 0.57)
    count, cores, statistics, _ = cv2.connectedComponentsWithStats(
        np.asarray(strong, dtype=np.uint8), connectivity=4
    )
    peaks = np.asarray(ndimage.maximum(text, cores, index=np.arange(count)))
    eligible = peaks >= high
    eligible[0] = False
    markers = np.where(eligible[cores], cores, 0).astype(np.int32)
    weak_count, weak_labels = cv2.connectedComponents(
        np.asarray(weak, dtype=np.uint8), connectivity=4
    )
    weak_ids = np.asarray(ndimage.maximum(weak_labels, cores, index=np.arange(count)))
    remap = np.arange(count, dtype=np.int32)
    for weak_id in range(1, weak_count):
        members = np.flatnonzero((weak_ids == weak_id) & eligible)
        if len(members) < 2:
            continue
        ordered = sorted(
            (int(member) for member in members),
            key=lambda member: int(statistics[member, cv2.CC_STAT_LEFT]),
        )
        for first, second in zip(ordered[:-1], ordered[1:]):
            x, y, width, height = (int(value) for value in statistics[first, :4])
            next_x, next_y, _, next_height = (int(value) for value in statistics[second, :4])
            if x + width > next_x or min(y + height, next_y + next_height) <= max(y, next_y):
                break
        else:
            remap[members] = ordered[0]
    labels = watershed(-(text + connections), remap[markers], connectivity=1, mask=weak)  # type: ignore[no-untyped-call]
    return np.asarray(labels, dtype=np.int32)


def _dilated_component(
    mask: NDArray[np.uint8], area: int, bounds: tuple[int, int, int, int]
) -> NDArray[np.uint8]:
    x, y, width, height = bounds
    iterations = int(sqrt(area * min(width, height) / (width * height)) * 2)
    left, right = max(0, x - iterations), min(mask.shape[1], x + width + iterations + 1)
    top, bottom = max(0, y - iterations), min(mask.shape[0], y + height + iterations + 1)
    result = mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1 + iterations, 1 + iterations))
    result[top:bottom, left:right] = cv2.dilate(
        result[top:bottom, left:right], kernel, iterations=1
    )
    return result


def _curve_polygon(
    rectangle: FloatImage, labels: NDArray[np.int32], component: int
) -> FloatImage | None:
    """Seven pivot sections with reference 1.45 expansion and edge search.

    CRAFT uses its enclosing rectangle when the curve lacks reliable pivots.
    Degenerate transforms and invalid curves take that same declared path.
    """
    width = int(np.linalg.norm(rectangle[0] - rectangle[1]) + 1)
    height = int(np.linalg.norm(rectangle[1] - rectangle[2]) + 1)
    if min(width, height) < 5:
        return None
    destination = np.asarray(((0, 0), (width, 0), (width, height), (0, height)), dtype=np.float32)
    transform = np.asarray(cv2.getPerspectiveTransform(rectangle, destination), dtype=np.float64)
    if abs(float(np.linalg.det(transform))) < 1e-12:
        return None
    inverse = np.linalg.inv(transform)
    warped = cv2.warpPerspective(
        labels.astype(np.float32), transform, (width, height), flags=cv2.INTER_NEAREST
    )
    mask = warped == component
    contours = []
    for column in range(width):
        rows = np.flatnonzero(mask[:, column])
        if len(rows) >= 2:
            contours.append((column, int(rows[0]), int(rows[-1])))
    if not contours or max(bottom - top + 1 for _, top, bottom in contours) > height * 0.75:
        return None
    section_width = width / 15
    sections: list[list[tuple[int, int, int]]] = [[] for _ in range(15)]
    for item in contours:
        sections[min(14, int(item[0] / section_width))].append(item)
    if any(not section for section in sections):
        return None
    centers = np.asarray(
        [
            (
                np.mean([item[0] for item in section]),
                np.mean([(item[1] + item[2]) / 2 for item in section]),
            )
            for section in sections
        ]
    )
    pivots = [max(sections[index], key=lambda item: item[2] - item[1]) for index in range(1, 15, 2)]
    heights = [bottom - top + 1 for _, top, bottom in pivots]
    if section_width < max(heights) * 0.25:
        return None
    half_height = float(np.median(heights)) * 1.45 / 2
    pivot_centers = [(float(column), (top + bottom) / 2) for column, top, bottom in pivots]
    segments = []
    for index, (x, y) in enumerate(pivot_centers):
        dx, dy = centers[index * 2 + 2] - centers[index * 2]
        angle = -atan2(float(dy), float(dx)) if dx != 0 else 0.0
        vertical, horizontal = half_height * cos(angle), half_height * sin(angle)
        segments.append(np.asarray((x - horizontal, y - vertical, x + horizontal, y + vertical)))
    start_deltas = [
        pivot_centers[1][0] - pivot_centers[0][0],
        pivot_centers[2][0] - pivot_centers[1][0],
    ]
    end_deltas = [
        pivot_centers[-2][0] - pivot_centers[-1][0],
        pivot_centers[-3][0] - pivot_centers[-2][0],
    ]
    if any(abs(value) < 1e-9 for value in start_deltas + end_deltas):
        return None
    start_gradient = (pivot_centers[1][1] - pivot_centers[0][1]) / start_deltas[0] + (
        pivot_centers[2][1] - pivot_centers[1][1]
    ) / start_deltas[1]
    end_gradient = (pivot_centers[-2][1] - pivot_centers[-1][1]) / end_deltas[0] + (
        pivot_centers[-3][1] - pivot_centers[-2][1]
    ) / end_deltas[1]
    edges = []
    for base, gradient, direction in (
        (segments[0], start_gradient, -1),
        (segments[-1], end_gradient, 1),
    ):
        for ratio in np.arange(0.5, 4, 0.5):
            dx = 2 * half_height * float(ratio)
            edge = base + direction * np.asarray((dx, gradient * dx, dx, gradient * dx))
            line = np.zeros(mask.shape, dtype=np.uint8)
            cv2.line(
                line, (int(edge[0]), int(edge[1])), (int(edge[2]), int(edge[3])), (1,), thickness=1
            )
            if not np.any(mask & (line > 0)) or ratio >= 3:
                edges.append(edge)
                break
    if len(edges) != 2:
        return None
    start, end = edges
    vertices = [
        start[:2],
        *(segment[:2] for segment in segments),
        end[:2],
        end[2:],
        *(segment[2:] for segment in reversed(segments)),
        start[2:],
    ]
    homogeneous = np.column_stack((np.asarray(vertices), np.ones(len(vertices)))) @ inverse.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-9):
        return None
    return np.asarray(homogeneous[:, :2] / homogeneous[:, 2:3], dtype=np.float32)


def line_polygons(
    region: FloatImage,
    affinity: FloatImage,
    low: float,
    high: float,
    link: float,
    minimum_area: int,
) -> tuple[Polygon, ...]:
    # The reference transposes vertical text into the horizontal CRAFT decoder.
    text, connections = region.T.copy(), affinity.T.copy()
    active_text, active_link = text > low, connections > link
    labels = _line_labels(text, connections, low, high, link)
    polygons: list[Polygon] = []
    for component, window in enumerate(ndimage.find_objects(labels), start=1):
        if window is None:
            continue
        ys, xs = window
        area = int(np.count_nonzero(labels[window] == component))
        if area < minimum_area or float(text[labels == component].max()) < high:
            continue
        mask = np.asarray(labels == component, dtype=np.uint8) * 255
        mask[active_link & ~active_text] = 0
        bounds = (xs.start, ys.start, xs.stop - xs.start, ys.stop - ys.start)
        dilated = _dilated_component(mask, area, bounds)
        rows, columns = np.nonzero(dilated)
        if len(columns) < 3:
            continue
        points = np.column_stack((columns, rows)).astype(np.int32)
        rectangle = np.asarray(cv2.boxPoints(cv2.minAreaRect(points)), dtype=np.float32)
        width, height = (
            float(np.linalg.norm(rectangle[0] - rectangle[1])),
            float(np.linalg.norm(rectangle[1] - rectangle[2])),
        )
        if min(width, height) <= 0:
            continue
        if abs(1 - max(width, height) / (min(width, height) + 1e-5)) <= 0.1:
            left, right, top, bottom = (
                int(columns.min()),
                int(columns.max()),
                int(rows.min()),
                int(rows.max()),
            )
            rectangle = np.asarray(
                ((left, top), (right, top), (right, bottom), (left, bottom)), dtype=np.float32
            )
        rectangle = np.roll(rectangle, -int(rectangle.sum(axis=1).argmin()), axis=0)
        curve = _curve_polygon(rectangle, np.asarray(labels, dtype=np.int32), component)
        vertices = (rectangle if curve is None else curve)[:, ::-1]
        vertices = np.clip(vertices, (0, 0), (region.shape[1] - 1, region.shape[0] - 1))
        shape = ShapelyPolygon(vertices)
        if not shape.is_valid:
            vertices = np.clip(
                rectangle[:, ::-1], (0, 0), (region.shape[1] - 1, region.shape[0] - 1)
            )
            shape = ShapelyPolygon(vertices)
        if shape.is_valid and shape.area > 0:
            polygons.append(tuple((float(x), float(y)) for x, y in vertices))
    return tuple(polygons)
