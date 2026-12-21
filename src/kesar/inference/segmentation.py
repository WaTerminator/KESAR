"""Resize pages, run segmentation and preserve native score coordinates."""

import cv2
import numpy as np
import torch

from kesar.geometry import RGBImage
from kesar.inference.scores import PageScores
from kesar.models.segmentation import Segmenter


def segment_image(
    image: RGBImage, model: Segmenter, device: torch.device, short_side: int
) -> PageScores:
    height, width = image.shape[:2]
    if short_side < 32 or min(height, width) < 1:
        raise ValueError("Reference page inference requires nonempty images and short_side >= 32")
    scale = short_side / min(height, width)
    target_height, target_width = int(height * scale), int(width * scale)
    resized = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    tensor = (
        torch.from_numpy(np.asarray(resized.transpose(2, 0, 1), dtype=np.float32).copy())
        .unsqueeze(0)
        .to(device)
        / 255
    )
    model.eval()
    with torch.inference_mode():
        scores = (
            model(tensor)[0, :, : target_height // 2, : target_width // 2].float().cpu().numpy()
        )
    return PageScores(np.asarray(scores, dtype=np.float32), width, height, 2 / scale)
