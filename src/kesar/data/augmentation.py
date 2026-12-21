"""Deterministic geometric and photometric augmentation with aligned targets."""

from dataclasses import dataclass
from enum import StrEnum
from math import exp, log, sqrt
from typing import cast

import cv2
import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torchvision import transforms
from torchvision.transforms import functional as TF

from kesar.geometry import FloatImage, RGBImage


class SegmentationAugmentation(StrEnum):
    SOURCE_PRETRAINING = "source_pretraining"
    SOURCE_ADAPTATION = "source_adaptation"
    TARGET_ADAPTATION = "target_adaptation"


class CharacterAugmentation(StrEnum):
    SOURCE = "source"
    PSEUDO = "pseudo"


@dataclass(frozen=True)
class CropWindow:
    top: int
    left: int
    height: int
    width: int


def _resized_crop_window(height: int, width: int, rng: np.random.Generator) -> CropWindow:
    if rng.random() < 0.5:
        for _ in range(10):
            area = height * width * rng.uniform(0.09, 1.0)
            ratio = exp(rng.uniform(log(0.75), log(1.33)))
            crop_width, crop_height = round(sqrt(area * ratio)), round(sqrt(area / ratio))
            if 0 < crop_width <= width and 0 < crop_height <= height:
                return CropWindow(
                    int(rng.integers(height - crop_height + 1)),
                    int(rng.integers(width - crop_width + 1)),
                    crop_height,
                    crop_width,
                )
        # Match RandomResizedCrop's documented center-crop case after retries.
        ratio = width / height
        crop_width, crop_height = width, height
        if ratio < 0.75:
            crop_height = round(width / 0.75)
        elif ratio > 1.33:
            crop_width = round(height * 1.33)
        return CropWindow(
            (height - crop_height) // 2, (width - crop_width) // 2, crop_height, crop_width
        )
    side = min(height, width)
    return CropWindow((height - side) // 2, (width - side) // 2, side, side)


def _color_jitter(
    image: RGBImage, limits: tuple[float, float, float, float], rng: np.random.Generator
) -> Tensor:
    result = Image.fromarray(image)
    factors = tuple(
        float(rng.uniform(-limit, limit))
        if index == 3
        else float(rng.uniform(max(0, 1 - limit), 1 + limit))
        for index, limit in enumerate(limits)
    )
    operations = (TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue)
    for index in rng.permutation(4):
        result = operations[index](result, factors[index])
    return cast(Tensor, TF.pil_to_tensor(result)).float() / 255


def augment_segmentation(
    image: RGBImage,
    maps: FloatImage,
    valid: FloatImage,
    size: int,
    policy: SegmentationAugmentation,
    seed: int,
) -> tuple[Tensor, Tensor, Tensor]:
    if image.shape[:2] != valid.shape or maps.shape != (2, *valid.shape):
        raise ValueError("Image, two heatmaps and validity mask must share spatial coordinates")
    if size < 32 or size % 32:
        raise ValueError("Segmentation patch size must be a positive multiple of 32")
    rng = np.random.default_rng(seed)
    pretraining = policy == SegmentationAugmentation.SOURCE_PRETRAINING
    scales = (0.8, 1.0, 1.2) if pretraining else (0.5, 0.8, 1.0, 1.2, 1.5)
    scale = float(rng.choice(scales))
    height, width = valid.shape
    scaled_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    arrays = [cv2.resize(image, scaled_size, interpolation=cv2.INTER_LINEAR)]
    arrays.extend(
        cv2.resize(channel, scaled_size, interpolation=cv2.INTER_LINEAR) for channel in maps
    )
    arrays.append(cv2.resize(valid, scaled_size, interpolation=cv2.INTER_NEAREST))
    height, width = arrays[0].shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), float(rng.uniform(-20, 20)), 1.0)
    arrays = [
        cv2.warpAffine(
            array,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST if index >= 3 else cv2.INTER_LINEAR,
            borderValue=(0,),
        )
        for index, array in enumerate(arrays)
    ]
    if policy == SegmentationAugmentation.TARGET_ADAPTATION:
        window = _resized_crop_window(height, width, rng)
    else:
        side = min(height, width)
        window = CropWindow(
            int(rng.integers(height - side + 1)), int(rng.integers(width - side + 1)), side, side
        )
    cropped = [
        cv2.resize(
            array[
                window.top : window.top + window.height, window.left : window.left + window.width
            ],
            (size, size),
            interpolation=cv2.INTER_NEAREST if index >= 3 else cv2.INTER_CUBIC,
        )
        for index, array in enumerate(arrays)
    ]
    limits = (0.2, 0.2, 0.2, 0.2) if pretraining else (0.125, 0.5, 0.5, 0.2)
    pixels = _color_jitter(np.asarray(cropped[0], dtype=np.uint8), limits, rng)
    target = np.stack(
        [
            cv2.resize(channel, (size // 2, size // 2), interpolation=cv2.INTER_CUBIC)
            for channel in cropped[1:3]
        ]
    ).clip(0, 1)
    mask = cv2.resize(cropped[3], (size // 2, size // 2), interpolation=cv2.INTER_NEAREST)
    masks = np.stack((mask, mask)).astype(np.float32)
    return (
        pixels,
        torch.from_numpy(target.astype(np.float32)),
        torch.from_numpy(masks),
    )


def character_transform(policy: CharacterAugmentation) -> transforms.Compose:
    """Keep normalization in the model; erase with its pre-normalization mean."""
    if policy not in (CharacterAugmentation.SOURCE, CharacterAugmentation.PSEUDO):
        raise ValueError(f"Unsupported character augmentation: {policy}")
    common = [
        transforms.RandomApply(
            [transforms.Pad(5, fill=255 if policy == CharacterAugmentation.SOURCE else 181)], p=0.5
        ),
        transforms.RandomApply(
            [transforms.Pad(5, fill=255 if policy == CharacterAugmentation.SOURCE else 181)], p=0.5
        ),
        transforms.RandomResizedCrop(96, scale=(0.8, 1.0), ratio=(0.8, 1.25)),
    ]
    if policy == CharacterAugmentation.SOURCE:
        operations = [
            transforms.RandomRotation(15, fill=255),
            transforms.RandomPerspective(0.4, p=0.4, fill=255),
            *common,
            transforms.GaussianBlur(7, (0.1, 3)),
        ]
        erase_scale = (0.02, 0.4)
    else:
        operations = common
        erase_scale = (0.02, 0.6)
    return transforms.Compose(
        [
            *operations,
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.8)], p=0.8),
            transforms.ConvertImageDtype(torch.float32),
            transforms.RandomErasing(p=0.5, scale=erase_scale, ratio=(0.3, 3.3), value=0.713),
        ]
    )


def augment_character(image: Tensor, transform: transforms.Compose, seed: int) -> Tensor:
    if image.dtype != torch.uint8 or image.ndim != 3 or image.shape[0] != 1:
        raise ValueError("Character augmentation requires a 1 x H x W uint8 crop")
    # Isolate CPU RNG without touching CUDA streams or the training RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        return cast(Tensor, transform(image))
