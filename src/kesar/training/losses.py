"""Masked segmentation objectives and distributed hard-negative selection."""

from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor


class SegmentationObjective(StrEnum):
    VALID_PIXELS = "valid_pixels_v1"
    SUBMITTED = "submitted_v3_bounded_v1"


@dataclass(frozen=True)
class OhemParameters:
    negative_ratio: float
    minimum_negatives: int

    def __post_init__(self) -> None:
        if self.negative_ratio <= 0 or self.minimum_negatives < 0:
            raise ValueError("OHEM requires a positive ratio and nonnegative background budget")


SOURCE_PRETRAINING_OHEM = (OhemParameters(1.0, 55000), OhemParameters(1.0, 73000))


SOURCE_ADAPTATION_OHEM = (OhemParameters(1.5, 70000), OhemParameters(1.6, 80000))


TARGET_ADAPTATION_OHEM = (OhemParameters(0.5, 50000), OhemParameters(0.5, 50000))


def _reference_inputs(prediction: Tensor, target: Tensor, valid: Tensor) -> None:
    if prediction.ndim != 4 or prediction.shape != target.shape or target.shape != valid.shape:
        raise ValueError(
            "Reference regression requires equal N x 2 x H x W prediction, target and mask"
        )
    if prediction.shape[0] == 0 or prediction.shape[1] != 2:
        raise ValueError("Reference regression requires a nonempty two-channel batch")
    if not torch.isfinite(target).all() or not torch.isfinite(valid).all():
        raise ValueError("Reference targets and masks must be finite")
    if torch.any(valid < 0) or torch.any(valid > 1):
        raise ValueError("Reference mask weights must lie in [0, 1]")


def _mined_loss(
    squared: Tensor,
    weights: Tensor,
    positives: Tensor,
    negatives: Tensor,
    requested: int,
) -> Tensor:
    positive_count = int(positives.sum().item())
    positive = (squared[positives] * weights[positives]).sum() / max(1, positive_count)
    values = squared[negatives] * weights[negatives]
    count = min(values.numel(), max(0, requested))
    negative = values.topk(count, sorted=False).values.mean() if count else squared.sum() * 0
    return positive + negative


def supervised_segmentation_loss(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Reference Maploss_v2 on the global batch, with bounded valid negatives.

    The legacy loss mined each DDP replica's batch, so changing GPU count
    changed the objective. The caller gathers the global batch before mining.
    The minimum budget applies only to background-only or scarce-negative
    batches, matching v2; unlike v3 it is not always a lower bound.
    """
    _reference_inputs(prediction, target, valid)
    losses: list[Tensor] = []
    for channel, parameters in enumerate(SOURCE_PRETRAINING_OHEM):
        weights = valid[:, channel]
        labels = target[:, channel]
        positives = (labels > 0.1) & (weights > 0)
        negatives = (labels <= 0.1) & (weights > 0)
        positive_count, negative_count = int(positives.sum()), int(negatives.sum())
        requested = int(parameters.negative_ratio * positive_count)
        if positive_count == 0 or negative_count < requested:
            requested = parameters.minimum_negatives * prediction.shape[0]
        losses.append(
            _mined_loss(
                (prediction[:, channel] - labels).square(),
                weights,
                positives,
                negatives,
                requested,
            )
        )
    return torch.stack(losses).sum()


def adaptation_segmentation_loss(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    source_samples: int,
) -> Tensor:
    """Reference hard-negative mining for mixed source/target batches."""
    _reference_inputs(prediction, target, valid)
    if not 0 <= source_samples <= prediction.shape[0]:
        raise ValueError("Source split lies outside the mixed segmentation batch")
    losses: list[Tensor] = []
    for sample in range(prediction.shape[0]):
        settings = SOURCE_ADAPTATION_OHEM if sample < source_samples else TARGET_ADAPTATION_OHEM
        for channel, parameters in enumerate(settings):
            labels, weights = target[sample, channel], valid[sample, channel]
            positives = (labels >= 0.1) & (weights > 0)
            negatives = (labels < 0.1) & (weights > 0)
            positive_count, negative_count = int(positives.sum()), int(negatives.sum())
            requested = int(
                max(parameters.minimum_negatives, parameters.negative_ratio * positive_count)
            )
            if negative_count < parameters.negative_ratio * positive_count:
                requested = parameters.minimum_negatives
            losses.append(
                _mined_loss(
                    (prediction[sample, channel] - labels).square(),
                    weights,
                    positives,
                    negatives,
                    requested,
                )
            )
    return torch.stack(losses).sum() / prediction.shape[0]
