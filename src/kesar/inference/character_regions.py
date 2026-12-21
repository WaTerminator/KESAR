"""Image-only character components, optional core separation and exact crop extents."""

from math import sqrt

import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

from kesar.geometry import FloatImage
from kesar.inference.config import CharacterDecoder, DecodeConfig
from kesar.types import Box


def character_boxes(region: FloatImage, threshold: float, minimum_area: int) -> tuple[Box, ...]:
    count, _, statistics, _ = cv2.connectedComponentsWithStats(
        np.asarray(region > threshold, dtype=np.uint8), connectivity=4
    )
    boxes: list[Box] = []
    for component in range(1, count):
        area = int(statistics[component, cv2.CC_STAT_AREA])
        if area < minimum_area:
            continue
        bounds = tuple(int(value) for value in statistics[component, :4])
        boxes.append(
            _dilated_box(
                area,
                (bounds[0], bounds[1], bounds[2], bounds[3]),
                (region.shape[0], region.shape[1]),
            )
        )
    return tuple(sorted(boxes, key=lambda box: (box.center[1], box.center[0])))


def seeded_character_boxes(
    region: FloatImage, threshold: float, core_threshold: float, minimum_area: int
) -> tuple[Box, ...]:
    """Split touching character components using independent confident cores.

    This experimental decoder changes character proposals only. Weak components
    with fewer than two cores retain their original extent. A split is accepted
    only if every resulting part satisfies the same minimum area requirement.
    Watershed runs inside the component window; dilation retains page clipping.
    No transcript, reference line geometry or recognition output is required.
    """
    if not 0 <= threshold < core_threshold <= 1 or minimum_area < 1:
        raise ValueError("Seeded decoding requires ordered thresholds and positive minimum area")
    count, labels, statistics, _ = cv2.connectedComponentsWithStats(
        np.asarray(region > threshold, dtype=np.uint8), connectivity=4
    )
    shape = (region.shape[0], region.shape[1])
    boxes: list[Box] = []
    for component in range(1, count):
        area = int(statistics[component, cv2.CC_STAT_AREA])
        if area < minimum_area:
            continue
        x, y, width, height = (int(value) for value in statistics[component, :4])
        local_region = region[y : y + height, x : x + width]
        mask = labels[y : y + height, x : x + width] == component
        core_count, cores = cv2.connectedComponents(
            np.asarray((local_region > core_threshold) & mask, dtype=np.uint8), connectivity=8
        )
        parts: list[Box] = []
        if core_count > 2:
            partition = np.asarray(
                watershed(-local_region, cores, mask=mask, compactness=0.0005),  # type: ignore[no-untyped-call]
                dtype=np.int32,
            )
            areas = np.bincount(partition.ravel(), minlength=core_count)
            if np.all(areas[1:] >= minimum_area):
                for label, window in enumerate(ndimage.find_objects(partition), start=1):
                    if window is None:
                        raise RuntimeError("Seeded character partition lost an eligible core")
                    rows, columns = window
                    bounds = (
                        x + columns.start,
                        y + rows.start,
                        columns.stop - columns.start,
                        rows.stop - rows.start,
                    )
                    parts.append(_dilated_box(int(areas[label]), bounds, shape))
        boxes.extend(parts or [_dilated_box(area, (x, y, width, height), shape)])
    return tuple(sorted(boxes, key=lambda box: (box.center[1], box.center[0])))


def _dilated_box(area: int, bounds: tuple[int, int, int, int], shape: tuple[int, int]) -> Box:
    """Return the exact extent of `_dilated_component` without a full-page mask.

    A rectangular kernel expands each component extremum independently. OpenCV's
    default anchor makes even-sized kernels asymmetric by one pixel; preserve
    that convention and clip the result at the same image boundary.
    """
    x, y, width, height = bounds
    iterations = int(sqrt(area * min(width, height) / (width * height)) * 2)
    before, after = iterations // 2, (iterations + 1) // 2
    return Box(
        float(max(0, x - before)),
        float(max(0, y - before)),
        float(min(shape[1], x + width + after)),
        float(min(shape[0], y + height + after)),
    )


def decode_character_boxes(region: FloatImage, config: DecodeConfig) -> tuple[Box, ...]:
    """Apply the explicit crop policy shared by deployment and ABM supervision."""
    if config.character_decoder == CharacterDecoder.COMPONENTS:
        return character_boxes(region, config.character_threshold, config.minimum_component_area)
    if config.character_decoder == CharacterDecoder.SEEDED:
        return seeded_character_boxes(
            region,
            config.character_threshold,
            config.structure_foreground,
            config.minimum_component_area,
        )
    raise ValueError(f"Unknown character decoder: {config.character_decoder!r}")
