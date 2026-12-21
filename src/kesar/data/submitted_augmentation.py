"""Replayable SKE adaptation transforms matching the submitted image pipeline."""

import random
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from kesar.data.augmentation import CropWindow, SegmentationAugmentation
from kesar.geometry import FloatImage, RGBImage


@dataclass(frozen=True)
class PhotometricTransform:
    order: tuple[int, ...]
    brightness: float
    contrast: float
    saturation: float
    hue: float


@dataclass(frozen=True)
class SubmittedTransform:
    input_height: int
    input_width: int
    scale: float
    angle: float
    crop: CropWindow
    color: PhotometricTransform


def sample_submitted_transform(
    height: int, width: int, policy: SegmentationAugmentation, seed: int
) -> SubmittedTransform:
    """Isolate both original RNG streams; return every sampled transformation.

    The old global worker RNG sequence is not reproduced across shuffled epochs.
    A given sample seed does reproduce its Python/Torch draws without modifying
    training RNG state. Dependencies determine the torchvision sampling details.
    """
    if min(height, width) < 2 or policy not in (
        SegmentationAugmentation.SOURCE_ADAPTATION,
        SegmentationAugmentation.TARGET_ADAPTATION,
    ):
        raise ValueError("Submitted transforms require nonempty adaptation images")
    rng = random.Random(seed)
    scale = rng.sample((0.5, 0.8, 1.0, 1.2, 1.5), 1)[0]
    angle = rng.random() * 40 - 20
    scaled = Image.new("L", (round(width * scale), round(height * scale)))
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        if policy == SegmentationAugmentation.SOURCE_ADAPTATION:
            side = min(scaled.size)
            coordinates = transforms.RandomCrop.get_params(scaled, (side, side))
        else:
            scale_range, ratio_range = (
                ((0.09, 1.0), (0.75, 1.33)) if rng.random() < 0.5 else ((1.0, 1.0), (1.0, 1.0))
            )
            coordinates = transforms.RandomResizedCrop.get_params(scaled, scale_range, ratio_range)
        order, brightness, contrast, saturation, hue = transforms.ColorJitter.get_params(
            (0.875, 1.125), (0.5, 1.5), (0.5, 1.5), (-0.2, 0.2)
        )
    if brightness is None or contrast is None or saturation is None or hue is None:
        raise RuntimeError("Submitted SKE requires all four color-jitter factors")
    color = PhotometricTransform(
        tuple(int(index) for index in order), brightness, contrast, saturation, hue
    )
    return SubmittedTransform(height, width, scale, angle, CropWindow(*coordinates), color)


def apply_submitted_transform(
    image: RGBImage,
    maps: FloatImage,
    confidence: FloatImage,
    size: int,
    transform: SubmittedTransform,
) -> tuple[Tensor, Tensor, Tensor]:
    """Transform image, both full-resolution targets and line confidence together.

    Confidence uses linear scaling followed by nearest rotation/crop. Targets
    retain bicubic overshoot, as in the original; clipping would change loss.
    Input normalization remains in Segmenter, after these RGB intensities.
    """
    height, width = confidence.shape
    if (
        image.shape != (height, width, 3)
        or maps.shape != (2, height, width)
        or (height, width) != (transform.input_height, transform.input_width)
        or size < 32
        or size % 32
    ):
        raise ValueError("Submitted transform requires aligned inputs and a stride-32 patch")
    if (
        not np.isfinite(maps).all()
        or not np.isfinite(confidence).all()
        or np.any(confidence < 0)
        or np.any(confidence > 1)
    ):
        raise ValueError("Submitted maps must be finite and confidence must lie in [0, 1]")
    scaled = [
        cv2.resize(array, None, fx=transform.scale, fy=transform.scale)
        for array in (image, maps[0], maps[1], confidence)
    ]
    scaled_height, scaled_width = scaled[0].shape[:2]
    window = transform.crop
    if (
        min(window.top, window.left) < 0
        or min(window.height, window.width) <= 0
        or window.top + window.height > scaled_height
        or window.left + window.width > scaled_width
    ):
        raise ValueError("Submitted crop lies outside its scaled image")
    rotation = cv2.getRotationMatrix2D((scaled_width / 2, scaled_height / 2), transform.angle, 1)
    cropped: list[Image.Image] = []
    for index, array in enumerate(scaled):
        rotated = cv2.warpAffine(
            array,
            rotation,
            (scaled_width, scaled_height),
            flags=cv2.INTER_NEAREST if index == 3 else cv2.INTER_LINEAR,
        )
        cropped.append(
            TF.resized_crop(
                Image.fromarray(rotated),
                window.top,
                window.left,
                window.height,
                window.width,
                [size, size],
                interpolation=InterpolationMode.NEAREST
                if index == 3
                else InterpolationMode.BICUBIC,
            )
        )
    color = transform.color
    if sorted(color.order) != [0, 1, 2, 3]:
        raise ValueError("Color-jitter order must contain each operation once")
    pixels = cropped[0]
    operations = (TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue)
    factors = (color.brightness, color.contrast, color.saturation, color.hue)
    for index in color.order:
        pixels = operations[index](pixels, factors[index])
    targets = np.stack(
        [
            cv2.resize(np.asarray(value), (size // 2, size // 2), interpolation=cv2.INTER_CUBIC)
            for value in cropped[1:3]
        ]
    )
    weights = cv2.resize(
        np.asarray(cropped[3]), (size // 2, size // 2), interpolation=cv2.INTER_NEAREST
    )
    return (
        cast(Tensor, TF.pil_to_tensor(pixels)).float() / 255,
        torch.from_numpy(targets),
        torch.from_numpy(np.stack((weights, weights))),
    )


def augment_submitted_segmentation(
    image: RGBImage,
    maps: FloatImage,
    confidence: FloatImage,
    size: int,
    policy: SegmentationAugmentation,
    seed: int,
) -> tuple[Tensor, Tensor, Tensor]:
    transform = sample_submitted_transform(image.shape[0], image.shape[1], policy, seed)
    return apply_submitted_transform(image, maps, confidence, size, transform)
