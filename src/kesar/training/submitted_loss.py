"""Submitted SKE v3 mining semantics, with explicit bounds for small images."""

from torch import Tensor

from kesar.training.losses import (
    SOURCE_ADAPTATION_OHEM,
    TARGET_ADAPTATION_OHEM,
    OhemParameters,
    _reference_inputs,
)


def _submitted_channel_loss(
    prediction: Tensor,
    target: Tensor,
    weights: Tensor,
    parameters: tuple[OhemParameters, ...],
) -> Tensor:
    positive_loss = prediction.new_zeros(())
    negative_loss = prediction.new_zeros(())
    for scores, labels, confidence, mining in zip(prediction, target, weights, parameters):
        error = (scores - labels).square() * confidence
        positive = (labels >= 0.1).float()
        negative = (labels < 0.1).float()
        positive_count = positive.sum()
        positives, negatives = int(positive_count), int(negative.sum())
        # A tensor divisor follows the original CUDA division kernel. Replacing
        # it by a Python scalar can change the scalar loss by one rounding unit.
        divisor = positive_count if positives else 1e-12
        positive_loss = positive_loss + (error * positive).sum() / divisor
        scarce = positives > 0 and negatives < mining.negative_ratio * positives
        requested: int | Tensor = mining.minimum_negatives
        if not scarce and mining.negative_ratio * positives > mining.minimum_negatives:
            requested = mining.negative_ratio * positive_count
        # The original mines the entire plane, including zeroed positives and
        # ignored pixels. Preserve its requested (possibly fractional) divisor.
        # Only a request larger than the plane is changed: bound both k and
        # divisor by its size instead of reproducing an out-of-range topk error.
        denominator = requested if float(requested) <= error.numel() else error.numel()
        count = int(denominator)
        if count:
            selected = (error * negative).flatten().topk(count, sorted=not scarce).values
            negative_loss = negative_loss + selected.sum() / denominator
    return (positive_loss + negative_loss) / prediction.shape[0]


def submitted_adaptation_segmentation_loss(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    source_samples: int,
    *,
    target_region_minimum_negatives: int = TARGET_ADAPTATION_OHEM[0].minimum_negatives,
) -> Tensor:
    """Count every labeled pixel; apply confidence to errors before plane top-k.

    Masked pixels still contribute to the original positive/negative counts and
    zero padding in the mined plane. This differs from valid-pixel normalization.
    Region and affinity terms are summed after their per-channel batch means.
    The optional minimum is the original target-region OHEM hyperparameter;
    it affects both selection and its divisor, not a post-mining loss weight.
    """
    _reference_inputs(prediction, target, valid)
    if not 0 <= source_samples <= prediction.shape[0]:
        raise ValueError("Source split lies outside the SKE adaptation batch")
    if type(target_region_minimum_negatives) is not int or target_region_minimum_negatives < 0:
        raise ValueError("Target region minimum negatives must be a nonnegative integer")
    target_parameters = (
        OhemParameters(TARGET_ADAPTATION_OHEM[0].negative_ratio, target_region_minimum_negatives),
        TARGET_ADAPTATION_OHEM[1],
    )
    channels: list[Tensor] = []
    for channel in range(2):
        parameters = tuple(
            SOURCE_ADAPTATION_OHEM[channel]
            if sample < source_samples
            else target_parameters[channel]
            for sample in range(prediction.shape[0])
        )
        channels.append(
            _submitted_channel_loss(
                prediction[:, channel], target[:, channel], valid[:, channel], parameters
            )
        )
    return channels[0] + channels[1]
