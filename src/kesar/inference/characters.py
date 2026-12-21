"""Construct candidate crops and score them with the recognition model."""

import numpy as np
import torch
from numpy.typing import NDArray

from kesar.data.vocabulary import Vocabulary
from kesar.geometry import BoolImage, RGBImage, crop_character
from kesar.inference.character_regions import decode_character_boxes
from kesar.inference.config import DecodeConfig
from kesar.inference.scores import PageScores, project_boxes
from kesar.inference.structure_regions import character_candidates as character_candidates
from kesar.models.recognition import Recognizer
from kesar.types import Box, CharacterPrediction, PageCharacterPrediction


def score_characters(
    image: RGBImage,
    boxes: tuple[Box, ...],
    mask: BoolImage | None,
    model: Recognizer,
    device: torch.device,
    size: int,
    batch_size: int,
) -> NDArray[np.float32]:
    if batch_size < 1:
        raise ValueError("Recognition batch size must be positive")
    model.eval()
    outputs: list[NDArray[np.float32]] = []
    with torch.inference_mode():
        for start in range(0, len(boxes), batch_size):
            crops = np.stack(
                [
                    crop_character(image, box, size, mask)
                    for box in boxes[start : start + batch_size]
                ]
            )
            tensor = torch.from_numpy(crops).to(device)
            # Normalize over every class before indexing the target transcript.
            outputs.append(model(tensor).softmax(dim=1).float().cpu().numpy())
    if not outputs:
        return np.empty((0, model.network.fc.out_features), dtype=np.float32)
    return np.asarray(np.concatenate(outputs), dtype=np.float32)


def predict_raw_characters(
    page_id: str,
    image: RGBImage,
    scores: PageScores,
    model: Recognizer,
    vocabulary: Vocabulary,
    device: torch.device,
    config: DecodeConfig,
) -> PageCharacterPrediction:
    """Classify every native candidate without consulting reference or detected lines.

    Recognition batches span the page. They need not be bitwise equivalent to
    per-line deployment batches; complete-page inference is evaluated separately.
    """
    if image.shape[:2] != (scores.page_height, scores.page_width):
        raise ValueError(f"Image and score-map page dimensions differ: {page_id}")
    if (
        scores.native.ndim != 3
        or scores.native.shape[0] != 2
        or not np.isfinite(scores.native).all()
    ):
        raise ValueError(f"Raw character decoding requires finite 2 x H x W scores: {page_id}")
    native = decode_character_boxes(scores.native[0], config)
    boxes = project_boxes(native, scores.pixels_per_score, scores.page_width, scores.page_height)
    probabilities = score_characters(
        image, boxes, None, model, device, config.character_size, config.recognition_batch
    )
    indices = probabilities.argmax(axis=1)
    return PageCharacterPrediction(
        page_id,
        tuple(
            CharacterPrediction(box, vocabulary.tokens[int(index)], float(probabilities[i, index]))
            for i, (box, index) in enumerate(zip(boxes, indices))
        ),
    )
