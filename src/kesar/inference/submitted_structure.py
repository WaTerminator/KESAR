"""Rectify line annotations for the submitted SKE geometry procedure."""

from dataclasses import dataclass
from math import pi
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

from kesar.character_geometry import (
    CharacterGeometry,
    Quadrilateral,
    TextDirection,
    pixel_envelope,
)
from kesar.geometry import RGBImage
from kesar.inference.scores import PageScores
from kesar.reasoning.submitted_structure import ByteImage, QuadArray, submitted_structure
from kesar.types import Box, Polygon

Perspective: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class RectifiedLine:
    image: RGBImage
    region: ByteImage
    mask: ByteImage | None
    transform: Perspective
    width: int
    horizontal: bool


@dataclass(frozen=True)
class RectifiedProposal:
    geometry: CharacterGeometry
    boxes: tuple[Box, ...]
    confidence: float
    shape_count: int
    equal_gap_used: bool


def rectify_annotated_line(image: RGBImage, region: RGBImage, polygon: Polygon) -> RectifiedLine:
    """Honor the submitted loader's four-point versus polygon dispatch."""
    if len(polygon) != 4:
        return rectify_submitted_line(image, region, polygon)
    if image.shape != region.shape or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Line rectification requires aligned RGB pixels and response maps")
    points = np.asarray(polygon, dtype=np.float32)
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite line quadrilateral: {polygon}")
    center = sum(points) / 4
    angles: list[float] = []
    for vector in points - center:
        angle = float(np.arccos(min(1, vector[0] / (np.linalg.norm(vector) + 10e-8))))
        angles.append(2 * pi - angle if vector[1] < 0 else angle)
    corners = np.roll(points[np.argsort(angles)], 2, axis=0)
    width = max(
        int(np.linalg.norm(corners[0] - corners[1])), int(np.linalg.norm(corners[2] - corners[3]))
    )
    height = max(
        int(np.linalg.norm(corners[0] - corners[3])), int(np.linalg.norm(corners[1] - corners[2]))
    )
    if min(width, height) < 1:
        raise ValueError(f"Degenerate four-point line annotation: {polygon}")
    destination = np.asarray(((0, 0), (width, 0), (width, height), (0, height)), dtype=np.float32)
    matrix = np.asarray(cv2.getPerspectiveTransform(corners, destination), dtype=np.float64)
    return RectifiedLine(
        np.asarray(cv2.warpPerspective(image, matrix, (width, height)), dtype=np.uint8),
        np.asarray(cv2.warpPerspective(region, matrix, (width, height))[:, :, 0], dtype=np.uint8),
        None,
        matrix,
        width,
        height / width <= 0.5,
    )


def rectified_line_proposal(
    image: RGBImage, region: RGBImage, polygon: Polygon, text: str
) -> RectifiedProposal:
    """Keep inverse-mapped control points as the canonical supervision geometry."""
    rectified = rectify_annotated_line(image, region, polygon)
    result = submitted_structure(
        rectified.region,
        rectified.image,
        rectified.mask,
        text,
        rectified.width,
        rectified.horizontal,
    )
    height, width = image.shape[:2]
    geometry = project_line_geometry(rectified, result.quadrilaterals, width, height)
    return RectifiedProposal(
        geometry,
        tuple(pixel_envelope(quad, width, height) for quad in geometry.quadrilaterals),
        result.confidence,
        result.shape_count,
        result.equal_gap_used,
    )


def project_line_geometry(
    rectified: RectifiedLine, quads: QuadArray, width: int, height: int
) -> CharacterGeometry:
    """Project line control points once, retaining the reading axis for affinities."""
    inverse = np.linalg.pinv(rectified.transform)
    quadrilaterals: list[Quadrilateral] = []
    for quad in quads:
        points = cv2.perspectiveTransform(quad[None], inverse)[0]
        points[:, 0] = points[:, 0].clip(0, width)
        points[:, 1] = points[:, 1].clip(0, height)
        vertices = tuple((float(point[0]), float(point[1])) for point in points)
        quadrilaterals.append(Quadrilateral((vertices[0], vertices[1], vertices[2], vertices[3])))
    return CharacterGeometry(
        tuple(quadrilaterals),
        TextDirection.HORIZONTAL if rectified.horizontal else TextDirection.VERTICAL,
    )


def submitted_page_region(scores: PageScores) -> RGBImage:
    """Quantize before page resize, preserving the submitted teacher-map ordering."""
    if not np.isfinite(scores.native).all():
        raise ValueError("Submitted SKE requires finite teacher scores")
    region = np.asarray(scores.native[0].clip(0, 1) * 255, dtype=np.uint8)
    return np.asarray(
        cv2.resize(
            cv2.cvtColor(region, cv2.COLOR_GRAY2RGB), (scores.page_width, scores.page_height)
        ),
        dtype=np.uint8,
    )


def _clockwise_corners(polygon: QuadArray) -> NDArray[np.intp]:
    corners = np.asarray(cv2.boxPoints(cv2.minAreaRect(polygon)), dtype=np.intp)
    center = sum(corners) / 4
    angles: list[float] = []
    for vector in corners - center:
        theta = float(np.arccos(min(1, vector[0] / (np.linalg.norm(vector) + 10e-8))))
        angles.append(2 * pi - theta if vector[1] < 0 else theta)
    return np.asarray(np.roll(corners[np.argsort(angles)], 2, axis=0), dtype=np.intp)


def rectify_submitted_line(image: RGBImage, region: RGBImage, polygon: Polygon) -> RectifiedLine:
    """Share the identical perspective transform between pixels and score maps."""
    if image.shape != region.shape or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Submitted rectification requires equally sized RGB pixels and scores")
    points = np.asarray(polygon, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Submitted rectification requires a finite line polygon")
    corners = _clockwise_corners(points)
    width = int(np.linalg.norm(corners[0] - corners[1]) + 1)
    height = int(np.linalg.norm(corners[1] - corners[2]) + 1)
    destination = np.asarray(((0, 0), (width, 0), (width, height), (0, height)), dtype=np.float32)
    transform = np.asarray(
        cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32), destination),
        dtype=np.float64,
    )
    projected: list[tuple[int, int]] = []
    for u, v in points:
        denominator = transform[2, 0] * u + transform[2, 1] * v + transform[2, 2]
        if denominator == 0:
            raise ValueError("Submitted line perspective has a zero homogeneous denominator")
        x = (transform[0, 0] * u + transform[0, 1] * v + transform[0, 2]) / denominator
        y = (transform[1, 0] * u + transform[1, 1] * v + transform[1, 2]) / denominator
        projected.append((int(x), int(y)))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(projected, dtype=np.int32)], (255,))
    warped_image = cv2.warpPerspective(image, transform, (width, height))
    mapped = cv2.warpPerspective(region, transform, (width, height))
    pixels = np.asarray(cv2.bitwise_and(warped_image, warped_image, mask=mask), dtype=np.uint8)
    mapped = cv2.bitwise_and(mapped, mapped, mask=mask)
    widths = [
        int(xs.max() - xs.min())
        for index in range(0, height, 20)
        for xs in (np.flatnonzero(mask[index] == 255),)
        if len(xs)
    ]
    effective_width = int(np.mean(widths)) if widths else width
    if effective_width <= 0:
        raise ValueError(f"Submitted rectified polygon has no usable width: {polygon}")
    return RectifiedLine(
        pixels,
        np.asarray(mapped[:, :, 0], dtype=np.uint8),
        mask,
        transform,
        effective_width,
        height / width <= 0.5,
    )
