"""Edge regressions for the deliberately bounded submitted OHEM objective."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kesar.runtime.distributed import DistributedContext
from kesar.training.config import read_reference_config
from kesar.training.engine import segmentation_training_loss
from kesar.training.losses import OhemParameters
from kesar.training.submitted_loss import (
    _submitted_channel_loss,
    submitted_adaptation_segmentation_loss,
)


def test_small_plane_does_not_overrun_topk() -> None:
    target = torch.ones((1, 2, 4, 4))
    prediction = torch.zeros_like(target, requires_grad=True)
    valid = torch.ones_like(target)
    loss = submitted_adaptation_segmentation_loss(prediction, target, valid, 0)
    assert loss.item() == 2
    loss.backward()
    assert torch.equal(prediction.grad, torch.full_like(target, -2 / 16))


def test_ignored_positive_counts_are_preserved_but_have_no_gradient() -> None:
    target = torch.ones((1, 2, 4, 4))
    prediction = torch.zeros_like(target, requires_grad=True)
    valid = torch.ones_like(target)
    valid[:, :, :2] = 0
    loss = submitted_adaptation_segmentation_loss(prediction, target, valid, 0)
    assert loss.item() == 1
    loss.backward()
    assert prediction.grad is not None
    assert torch.all(prediction.grad[:, :, :2] == 0)
    assert torch.all(prediction.grad[:, :, 2:] == -2 / 16)


def test_fractional_budget_keeps_original_divisor() -> None:
    target = torch.tensor([[1.0] * 7 + [0.0] * 5])
    prediction = target.clone().requires_grad_()
    with torch.no_grad():
        prediction[0, 7:] = 1
    loss = _submitted_channel_loss(
        prediction, target, torch.ones_like(target), (OhemParameters(0.5, 0),)
    )
    assert loss.item() == torch.tensor(3 / 3.5).item()
    loss.backward()
    assert prediction.grad is not None
    assert torch.count_nonzero(prediction.grad) == 3


def test_configured_region_minimum_reaches_only_target_region_gradients() -> None:
    root = Path(__file__).resolve().parents[1]
    untuned = read_reference_config(root / "configs/gbachd.json")
    assert untuned.structure.target_region_minimum_negatives == 50000
    longtail = read_reference_config(root / "configs/gbachd-longtail.json")
    assert longtail.structure.target_region_minimum_negatives == 70000
    assert longtail.abductive_recognition.epochs == 45
    assert longtail.recognition.epochs == 25
    baseline = untuned.structure
    doubled = replace(baseline, target_region_minimum_negatives=100000)
    # Four source plus twenty target samples split over four replicas yield one
    # source and five target samples here, matching the real production route.
    context = DistributedContext(0, 4, torch.device("cpu"))
    prediction = torch.linspace(0.01, 0.9, 384 * 384).reshape(1, 1, 384, 384)
    prediction = prediction.expand(6, 2, -1, -1).clone().requires_grad_()
    target = torch.zeros_like(prediction)
    target[:, :, :32] = 0.8
    weights = torch.ones_like(prediction)
    weights[:, :, 32:40] = 0
    batch = (prediction, target, weights)
    original = segmentation_training_loss(torch.nn.Identity(), batch, baseline, context)
    changed = segmentation_training_loss(torch.nn.Identity(), batch, doubled, context)
    before = torch.autograd.grad(original, prediction)[0]
    after = torch.autograd.grad(changed, prediction)[0]
    assert torch.equal(after[0], before[0])
    assert torch.equal(after[:, 1], before[:, 1])
    assert torch.equal(after[1:, 0, :32], before[1:, 0, :32])
    assert not after[:, :, 32:40].any()
    selected_before = (before[1:, 0] != 0) & (target[1:, 0] < 0.1)
    assert torch.equal(after[1:, 0][selected_before], before[1:, 0][selected_before] / 2)
    assert ((after[1:, 0] != 0) & (before[1:, 0] == 0)).any()


def test_region_minimum_cannot_be_silently_ignored_by_another_objective() -> None:
    root = Path(__file__).resolve().parents[1]
    mth = read_reference_config(root / "configs/mth.json")
    with pytest.raises(ValueError, match="require submitted v3"):
        replace(mth.structure, target_region_minimum_negatives=100000)
    gbachd = read_reference_config(root / "configs/gbachd.json")
    with pytest.raises(ValueError, match="nonnegative integer"):
        replace(gbachd.structure, target_region_minimum_negatives=-1)
