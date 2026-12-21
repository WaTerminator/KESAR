"""Image-only page recognition using a segmentation/recognition pair."""

import torch

from kesar.data.vocabulary import Vocabulary
from kesar.geometry import RGBImage
from kesar.inference.characters import score_characters
from kesar.inference.config import DecodeConfig
from kesar.inference.lines import decode_lines
from kesar.inference.scores import PageScores
from kesar.inference.segmentation import segment_image
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.types import LinePrediction, PagePrediction


def predict_page(
    page_id: str,
    image: RGBImage,
    segmenter: Segmenter,
    recognizer: Recognizer,
    vocabulary: Vocabulary,
    device: torch.device,
    config: DecodeConfig,
) -> PagePrediction:
    scores = segment_image(image, segmenter, device, config.short_side)
    return predict_from_scores(page_id, image, scores, recognizer, vocabulary, device, config)


def predict_from_scores(
    page_id: str,
    image: RGBImage,
    scores: PageScores,
    recognizer: Recognizer,
    vocabulary: Vocabulary,
    device: torch.device,
    config: DecodeConfig,
) -> PagePrediction:
    """Keep deployment's per-line recognition batches when reusing native maps."""
    if image.shape[:2] != (scores.page_height, scores.page_width):
        raise ValueError(f"Image and score-map page dimensions differ: {page_id}")
    lines: list[LinePrediction] = []
    for line in decode_lines(scores, config):
        probabilities = score_characters(
            image,
            line.boxes,
            None,
            recognizer,
            device,
            config.character_size,
            config.recognition_batch,
        )
        indices = probabilities.argmax(axis=1)
        lines.append(
            LinePrediction(
                line.polygon,
                line.boxes,
                "".join(vocabulary.tokens[int(index)] for index in indices),
                tuple(float(probabilities[i, index]) for i, index in enumerate(indices)),
            )
        )
    return PagePrediction(page_id, tuple(lines))
