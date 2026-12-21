"""Decode line polygons and associate ordered character boxes."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from kesar.geometry import assign_boxes_to_polygons
from kesar.inference.character_regions import decode_character_boxes
from kesar.inference.config import DecodeConfig
from kesar.inference.polygons import line_polygons
from kesar.inference.scores import PageScores, project_boxes
from kesar.types import Box, Polygon


@dataclass(frozen=True)
class DetectedLine:
    polygon: Polygon
    boxes: tuple[Box, ...]


def decode_lines(
    scores: NDArray[np.float32] | PageScores, config: DecodeConfig
) -> tuple[DetectedLine, ...]:
    maps = scores.native if isinstance(scores, PageScores) else scores
    if maps.ndim != 3 or maps.shape[0] != 2 or not np.isfinite(maps).all():
        raise ValueError("Decoder requires finite 2 x H x W scores")
    region, affinity = maps
    polygons = line_polygons(
        region,
        affinity,
        config.region_low,
        config.region_high,
        config.affinity,
        config.minimum_component_area,
    )
    boxes = decode_character_boxes(region, config)
    assignments = assign_boxes_to_polygons(polygons, boxes)
    scale = scores.pixels_per_score if isinstance(scores, PageScores) else 1.0
    width = scores.page_width if isinstance(scores, PageScores) else maps.shape[2]
    height = scores.page_height if isinstance(scores, PageScores) else maps.shape[1]
    lines: list[DetectedLine] = []
    for polygon, group in zip(polygons, assignments):
        scaled_polygon = tuple(
            (min(float(width), x * scale), min(float(height), y * scale)) for x, y in polygon
        )
        scaled_boxes = project_boxes(tuple(group), scale, width, height)
        lines.append(DetectedLine(scaled_polygon, scaled_boxes))
    return tuple(
        sorted(
            lines,
            key=lambda line: (
                -max(point[0] for point in line.polygon),
                min(point[1] for point in line.polygon),
            ),
        )
    )
