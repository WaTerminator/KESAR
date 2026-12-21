"""Shard prediction work and restore deterministic page order across ranks."""

from dataclasses import dataclass

import numpy as np
import torch

from kesar.data.characters import CharacterSet
from kesar.data.images import read_rgb
from kesar.data.vocabulary import Vocabulary
from kesar.inference.config import INITIAL_DECODE, DecodeConfig
from kesar.inference.lines import decode_lines
from kesar.inference.page import predict_page
from kesar.inference.scores import PageScores
from kesar.inference.segmentation import segment_image
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.runtime.distributed import DistributedContext, gather_objects, shard_indices
from kesar.types import LinePrediction, PagePrediction, PageRecord


@dataclass(frozen=True)
class CropClassification:
    index: int
    class_index: int
    probability: float


def distributed_crop_classifications(
    model: Recognizer, samples: CharacterSet, context: DistributedContext, batch_size: int
) -> tuple[CropClassification, ...]:
    """Retain ordered predictions for an independent source-validation replay."""
    if batch_size < 1 or len(samples.labels) == 0:
        raise ValueError("Crop classification requires positive batch size and nonempty samples")
    model.eval()
    indices = shard_indices(len(samples.labels), context)
    local: list[CropClassification] = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            selected = list(indices[start : start + batch_size])
            images = torch.from_numpy(
                np.asarray(samples.crops[selected], dtype=np.float32) / 255
            ).to(context.device)
            probabilities = model(images).softmax(dim=1)
            if not torch.isfinite(probabilities).all():
                raise FloatingPointError("Source validation produced nonfinite class probabilities")
            confidence, predicted = probabilities.max(dim=1)
            local.extend(
                CropClassification(index, int(label), float(probability))
                for index, label, probability in zip(
                    selected, predicted.cpu().tolist(), confidence.cpu().tolist()
                )
            )
    merged = tuple(
        sorted(
            (item for shard in gather_objects(local, context) for item in shard),
            key=lambda item: item.index,
        )
    )
    if tuple(item.index for item in merged) != tuple(range(len(samples.labels))):
        raise ValueError("Source validation must predict every crop exactly once")
    return merged


def ordered_predictions(
    pages: tuple[PageRecord, ...], local: tuple[PagePrediction, ...], context: DistributedContext
) -> tuple[PagePrediction, ...]:
    merged = tuple(prediction for shard in gather_objects(local, context) for prediction in shard)
    by_id = {prediction.page_id: prediction for prediction in merged}
    if (
        len(merged) != len(pages)
        or len(by_id) != len(pages)
        or set(by_id) != {page.page_id for page in pages}
    ):
        raise ValueError("Distributed validation must predict every requested page exactly once")
    return tuple(by_id[page.page_id] for page in pages)


def detection_prediction(page_id: str, scores: PageScores, decode: DecodeConfig) -> PagePrediction:
    return PagePrediction(
        page_id,
        tuple(
            LinePrediction(line.polygon, line.boxes, "", ())
            for line in decode_lines(scores, decode)
        ),
    )


def detection_predictions(
    pages: tuple[PageRecord, ...],
    model: Segmenter,
    context: DistributedContext,
    decode: DecodeConfig = INITIAL_DECODE,
) -> tuple[PagePrediction, ...]:
    model.eval()
    local: list[PagePrediction] = []
    for index in shard_indices(len(pages), context):
        page = pages[index]
        scores = segment_image(read_rgb(page.image_path), model, context.device, decode.short_side)
        local.append(detection_prediction(page.page_id, scores, decode))
    return ordered_predictions(pages, tuple(local), context)


def ocr_predictions(
    pages: tuple[PageRecord, ...],
    segmenter: Segmenter,
    recognizer: Recognizer,
    vocabulary: Vocabulary,
    context: DistributedContext,
    decode: DecodeConfig = INITIAL_DECODE,
) -> tuple[PagePrediction, ...]:
    segmenter.eval()
    recognizer.eval()
    local = tuple(
        predict_page(
            pages[index].page_id,
            read_rgb(pages[index].image_path),
            segmenter,
            recognizer,
            vocabulary,
            context.device,
            decode,
        )
        for index in shard_indices(len(pages), context)
    )
    return ordered_predictions(pages, local, context)


def distributed_character_accuracy(
    model: Recognizer, samples: CharacterSet, context: DistributedContext, batch_size: int
) -> float:
    model.eval()
    indices = shard_indices(len(samples.labels), context)
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            selected = list(indices[start : start + batch_size])
            images = torch.from_numpy(
                np.asarray(samples.crops[selected], dtype=np.float32) / 255
            ).to(context.device)
            labels = torch.from_numpy(samples.labels[selected]).to(context.device)
            correct += int((model(images).argmax(dim=1) == labels).sum())
    counts = gather_objects((correct, len(indices)), context)
    total = sum(count for _, count in counts)
    if total != len(samples.labels) or total == 0:
        raise ValueError("Recognition validation must cover a nonempty dataset exactly once")
    return sum(count for count, _ in counts) / total
