"""Submitted SKE rectangle rules, including pixel contrast and count confidence.

Coordinates here retain the submitted inclusive convention. Page projection and
conversion to the public half-open box contract belong to the inference adapter.
These rules are distinct from the newer response-supported heuristic.
"""

from dataclasses import dataclass
from math import ceil
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.segmentation import watershed

from kesar.geometry import RGBImage

ByteImage: TypeAlias = NDArray[np.uint8]
QuadArray: TypeAlias = NDArray[np.float32]


@dataclass(frozen=True)
class InclusiveRectangle:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def quad(self) -> tuple[tuple[float, float], ...]:
        return (
            (self.left, self.top),
            (self.right, self.top),
            (self.right, self.bottom),
            (self.left, self.bottom),
        )


@dataclass(frozen=True)
class SubmittedStructure:
    quadrilaterals: QuadArray
    confidence: float
    shape_count: int
    equal_gap_used: bool


def _contains_ink(image: RGBImage, box: InclusiveRectangle) -> bool:
    """Use the submitted central 60% RGB range test; contrast is not a classifier."""
    cx, cy = (box.left + box.right) / 2, (box.top + box.bottom) / 2
    half_width, half_height = box.width * 0.6 / 2, box.height * 0.6 / 2
    x0, x1 = int(cx - half_width), ceil(cx + half_width)
    y0, y1 = int(cy - half_height), ceil(cy + half_height)
    pixels = image[y0 : y1 + 1, x0 : x1 + 1]
    if not pixels.size:
        raise ValueError(f"Submitted contrast crop is empty: {box}, image={image.shape}")
    return bool(np.max(pixels.max(axis=(0, 1)) - pixels.min(axis=(0, 1))) > 30)


def _dominant_rectangle(
    labels: NDArray[np.int32], label: int, box: InclusiveRectangle, line_width: int
) -> InclusiveRectangle:
    x0, x1, y0, y1 = int(box.left), int(box.right), int(box.top), int(box.bottom)
    horizontal_step, vertical_step = int(box.width / 8), int(box.height / 8)
    lefts: list[int] = []
    rights: list[int] = []
    tops: list[int] = []
    bottoms: list[int] = []
    for step in (3, 4, 5):
        xs = np.flatnonzero(labels[y0 + step * vertical_step] == label)
        if len(xs) and (int(xs[-1]) - int(xs[0])) / line_width >= 0.3:
            lefts.append(int(xs[0]))
            rights.append(int(xs[-1]))
        ys = np.flatnonzero(labels[:, x0 + step * horizontal_step] == label)
        if len(ys):
            tops.append(int(ys[0]))
            bottoms.append(int(ys[-1]))
    return InclusiveRectangle(
        max(0, int(np.mean(lefts))) if lefts else x0,
        max(0, int(np.mean(tops))) if tops else y0,
        min(labels.shape[1], ceil(float(np.mean(rights)))) if rights else x1,
        min(labels.shape[0], ceil(float(np.mean(bottoms)))) if bottoms else y1,
    )


def _adjacent_union(
    previous: InclusiveRectangle, current: InclusiveRectangle
) -> InclusiveRectangle | None:
    if abs(current.top - previous.top) >= 5 or abs(current.bottom - previous.bottom) >= 5:
        return None
    if abs(current.left - previous.right) < 5:
        return InclusiveRectangle(previous.left, previous.top, current.right, current.bottom)
    if abs(current.right - previous.left) < 5:
        return InclusiveRectangle(current.left, current.top, previous.right, previous.bottom)
    return None


def _split_tall(box: InclusiveRectangle) -> tuple[InclusiveRectangle, ...]:
    if box.width <= 0:
        raise ValueError(f"Submitted dominant rectangle has zero width: {box}")
    count = max(1, int(box.height / box.width))
    step = box.height // count
    return tuple(
        InclusiveRectangle(
            box.left,
            box.top + index * step,
            box.right,
            box.top + (index + 1) * step if index + 1 < count else box.bottom,
        )
        for index in range(count)
    )


def _shape_proposals(
    region: ByteImage, image: RGBImage, mask: ByteImage | None, count: int, width: int
) -> tuple[InclusiveRectangle, ...]:
    scores = np.asarray(region, dtype=np.float32) / 255
    foreground = np.asarray(scores > 0.6, dtype=np.uint8)
    background = np.asarray(scores < 0.05, dtype=np.uint8)
    components, markers = cv2.connectedComponents(foreground, connectivity=8)
    markers = markers + 1
    markers[1 - (foreground + background) == 1] = 0
    labels = np.asarray(
        watershed(-scores, markers, mask=mask, compactness=0.0005),  # type: ignore[no-untyped-call]
        dtype=np.int32,
    )
    normal_height = max(min(region.shape[0] / count, width * 1.2), width / 2)
    normal_ratio = normal_height / width
    regular: list[InclusiveRectangle] = []
    small: list[InclusiveRectangle] = []
    split: list[InclusiveRectangle] = []
    for label in range(2, components + 1):
        ys, xs = np.where(labels == label)
        if not len(xs):
            continue
        extent = InclusiveRectangle(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        if extent.width / width < 0.15 or extent.height / extent.width < 0.15:
            continue
        box = _dominant_rectangle(labels, label, extent, width)
        joined = _adjacent_union(regular[-1], box) if regular else None
        if joined is not None:
            regular[-1] = joined
        elif box.height / normal_height < 0.2 or box.width / width < normal_ratio * 0.65:
            small.append(box)
        elif box.height / box.width > 2:
            split.extend(part for part in _split_tall(box) if _contains_ink(image, part))
        elif _contains_ink(image, box):
            regular.append(box)
    average_height = (sum(box.height for box in regular) + normal_height) / (len(regular) + 1)
    average_width = (sum(box.width for box in regular) + width) / (len(regular) + 1)
    for box in small:
        cx, cy = int((box.left + box.right) / 2), int((box.top + box.bottom) / 2)
        expanded = InclusiveRectangle(
            int(max(cx - average_width // 2, 0)),
            int(max(cy - average_height // 2, 0)),
            int(min(cx + average_width // 2, region.shape[1])),
            int(min(cy + average_height // 2, region.shape[0])),
        )
        if _contains_ink(image, expanded):
            regular.append(expanded)
    return tuple(sorted((*regular, *split), key=lambda box: (box.top, box.left)))


def _equal_gap(
    image: RGBImage, mask: ByteImage | None, text: str
) -> tuple[InclusiveRectangle, ...]:
    height, width = image.shape[:2]
    proposals: list[InclusiveRectangle] = []
    for index, character in enumerate(text):
        if character == " ":
            continue
        if height / width < 0.8:
            box = InclusiveRectangle(
                index * (width / len(text)), 0, (index + 1) * (width / len(text)), height
            )
        else:
            top, bottom = index * (height / len(text)), (index + 1) * (height / len(text))
            xs = (
                np.flatnonzero(mask[int((top + bottom) / 2)] == 255)
                if mask is not None
                else np.empty(0, dtype=np.int64)
            )
            left, right = (int(xs.min()), int(xs.max())) if len(xs) else (0, width)
            box = InclusiveRectangle(left, top, right, bottom)
        if _contains_ink(image, box):
            proposals.append(box)
    return tuple(proposals)


def shape_proposals(
    region: ByteImage,
    image: RGBImage,
    mask: ByteImage | None,
    text: str,
    width: int,
) -> tuple[InclusiveRectangle, ...]:
    """Return the evidence-backed proposals before any equal-gap substitution."""
    if not text or width <= 0:
        raise ValueError("Submitted SKE requires a nonempty transcript and positive line width")
    if (
        region.ndim != 2
        or (mask is not None and mask.shape != region.shape)
        or image.shape != (*region.shape, 3)
    ):
        raise ValueError("Submitted SKE requires aligned score, RGB and mask arrays")
    if (
        region.dtype != np.uint8
        or image.dtype != np.uint8
        or (mask is not None and mask.dtype != np.uint8)
    ):
        raise ValueError("Submitted SKE inputs must use the original uint8 quantization")
    return _shape_proposals(region, image, mask, len(text), width)


def ordered_quads(boxes: tuple[InclusiveRectangle, ...], horizontal: bool) -> QuadArray:
    quads: QuadArray = np.asarray([box.quad() for box in boxes], dtype=np.float32).reshape(-1, 4, 2)
    if len(quads):
        index = np.argsort(quads[:, 0, 0 if horizontal else 1])
        quads = quads[index]
    return quads


def count_confidence(shape_count: int, length: int) -> float:
    return (length - min(length, abs(length - shape_count))) / length


def submitted_structure(
    region: ByteImage,
    image: RGBImage,
    mask: ByteImage | None,
    text: str,
    width: int,
    horizontal: bool,
) -> SubmittedStructure:
    """Apply the submitted SKE procedure to one rectified, masked training line."""
    boxes = shape_proposals(region, image, mask, text, width)
    shape_count = len(boxes)
    confidence = count_confidence(shape_count, len(text))
    equal_gap_used = confidence <= 0.5
    if equal_gap_used:
        boxes = _equal_gap(image, mask, text)
        confidence = 0.5
    return SubmittedStructure(
        ordered_quads(boxes, horizontal), float(confidence), shape_count, equal_gap_used
    )
