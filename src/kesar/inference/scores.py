"""Native model score maps and their page-coordinate mapping."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from kesar.types import Box


def project_boxes(boxes: tuple[Box, ...], scale: float, width: int, height: int) -> tuple[Box, ...]:
    """Map native half-open coordinates to the page, clipping the outer edge."""
    return tuple(
        Box(
            box.x0 * scale,
            box.y0 * scale,
            min(float(width), box.x1 * scale),
            min(float(height), box.y1 * scale),
        )
        for box in boxes
    )


@dataclass(frozen=True)
class PageScores:
    native: NDArray[np.float32]
    page_width: int
    page_height: int
    pixels_per_score: float

    def page_maps(self) -> NDArray[np.float32]:
        return (
            np.stack(
                [
                    cv2.resize(
                        channel, (self.page_width, self.page_height), interpolation=cv2.INTER_LINEAR
                    )
                    for channel in self.native
                ]
            )
            .clip(0, 1)
            .astype(np.float32)
        )


def read_scores(path: Path) -> PageScores:
    with np.load(path) as data:
        return PageScores(
            np.asarray(data["scores"], dtype=np.float32),
            int(data["page_width"]),
            int(data["page_height"]),
            float(data["pixels_per_score"]),
        )
