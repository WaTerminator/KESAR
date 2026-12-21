"""Watershed proposals for line-supervised structural reasoning."""

from enum import StrEnum

import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

from kesar.geometry import BoolImage, FloatImage
from kesar.inference.config import DecodeConfig
from kesar.types import Box


class StructureProcedure(StrEnum):
    RESPONSE_SUPPORTED = "response_supported_v1"
    RECTIFIED_QUADS = "submitted_rectified_quads_v2"


def validate_structure_procedure(stage: str, procedure: StructureProcedure) -> None:
    if procedure not in (
        StructureProcedure.RESPONSE_SUPPORTED,
        StructureProcedure.RECTIFIED_QUADS,
    ):
        raise ValueError(f"Unknown structure procedure: {procedure!r}")
    if procedure == StructureProcedure.RECTIFIED_QUADS and stage != "ske":
        raise ValueError("Rectified quadrilateral geometry requires the SKE stage")


def character_candidates(
    region: FloatImage,
    mask: BoolImage,
    config: DecodeConfig,
) -> tuple[Box, ...]:
    """Decode watershed candidates inside a line mask without forcing a count."""
    if region.shape != mask.shape:
        raise ValueError("Region scores and mask dimensions differ")
    foreground = (region > config.structure_foreground) & mask
    background = (region < config.structure_background) | ~mask
    count, markers = cv2.connectedComponents(np.asarray(foreground, dtype=np.uint8), connectivity=8)
    if count <= 1:
        return ()
    markers = markers + 1
    markers[~(foreground | background)] = 0
    labels = watershed(-region, markers, mask=mask, compactness=0.0005)  # type: ignore[no-untyped-call]
    labels = np.maximum(labels - 1, 0)
    boxes: list[Box] = []
    for index, window in enumerate(ndimage.find_objects(labels), start=1):
        if (
            window is None
            or np.count_nonzero(labels[window] == index) < config.minimum_component_area
        ):
            continue
        ys, xs = window
        boxes.append(Box(float(xs.start), float(ys.start), float(xs.stop), float(ys.stop)))
    return tuple(sorted(boxes, key=lambda box: (box.center[1], box.center[0])))
