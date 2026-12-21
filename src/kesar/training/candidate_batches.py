"""Page-local recognition batches for joint teachers, independent of OCR decoding."""

from collections.abc import Iterator

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from kesar.geometry import BoolImage, RGBImage, integer_bounds
from kesar.models.recognition import Recognizer
from kesar.types import Box

Pixels = NDArray[np.uint8]


def candidate_pixels(
    image: RGBImage, boxes: tuple[Box, ...], size: int, mask: BoolImage | None
) -> Pixels:
    """Resize once per crop, but convert to grayscale and mask once per image or line."""
    if size < 1:
        raise ValueError("Character crop size must be positive")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    if mask is not None:
        if mask.shape != gray.shape:
            raise ValueError("Character mask does not match image dimensions")
        # gray is a new line-local array. Another line may overlap the source view.
        gray[~mask] = 255
    pixels = np.empty((len(boxes), 1, size, size), dtype=np.uint8)
    for row, box in enumerate(boxes):
        x0, y0, x1, y1 = integer_bounds(box, width, height)
        cv2.resize(
            gray[y0:y1, x0:x1], (size, size), dst=pixels[row, 0], interpolation=cv2.INTER_LINEAR
        )
    return pixels


def _logits(
    pixels: Pixels, model: Recognizer, device: torch.device, batch_size: int
) -> Iterator[torch.Tensor]:
    if batch_size < 1:
        raise ValueError("Recognition batch size must be positive")
    if model.training:
        raise ValueError("Pseudo-label recognition requires evaluation mode")
    for start in range(0, len(pixels), batch_size):
        block = torch.from_numpy(pixels[start : start + batch_size]).to(device)
        yield model(block.float().div_(255.0))


@torch.inference_mode()
def predicted_indices(
    pixels: Pixels, model: Recognizer, device: torch.device, batch_size: int
) -> list[int]:
    """ABM only needs the winning class, never a vocabulary-sized probability row."""
    winners: list[torch.Tensor] = []
    for logits in _logits(pixels, model, device, batch_size):
        finite = torch.isfinite(logits).all(dim=1)
        winners.append(logits.argmax(dim=1).masked_fill_(~finite, -1))
    if not winners:
        return []
    result: list[int] = torch.cat(winners).tolist()
    if -1 in result:
        raise FloatingPointError("Nonfinite ABM recognition logits")
    return result


@torch.inference_mode()
def target_probabilities(
    pixels: Pixels,
    target_ids: NDArray[np.int64],
    model: Recognizer,
    device: torch.device,
    batch_size: int,
) -> NDArray[np.float32]:
    """Normalize and check the full vocabulary on device before gathering target columns."""
    if target_ids.ndim != 2 or len(target_ids) != len(pixels) or not target_ids.size:
        raise ValueError("OSR requires transcript indices for each candidate")
    first, last = int(target_ids.min()), int(target_ids.max())
    indices = torch.from_numpy(target_ids).to(device)
    projected: list[torch.Tensor] = []
    valid: list[torch.Tensor] = []
    offset = 0
    for logits in _logits(pixels, model, device, batch_size):
        if first < 0 or last >= logits.shape[1]:
            raise ValueError("OSR transcript index outside the recognition vocabulary")
        probabilities = logits.softmax(dim=1).float()
        low, high = torch.aminmax(probabilities)
        sums = probabilities.sum(dim=1, dtype=torch.float64)
        valid.append((low >= 0) & (high <= 1) & ((sums - 1.0).abs() <= 1e-5).all())
        stop = offset + len(logits)
        projected.append(probabilities.gather(1, indices[offset:stop]))
        offset = stop
    if not torch.stack(valid).all().item():
        raise FloatingPointError("OSR requires finite, normalized full-vocabulary probabilities")
    return np.asarray(torch.cat(projected).cpu().numpy(), dtype=np.float32)
