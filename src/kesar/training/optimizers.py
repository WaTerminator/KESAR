"""AdamW construction and epoch learning-rate updates."""

from math import isfinite

from torch import nn
from torch.optim import AdamW, Optimizer

from kesar.training.config import StageConfig


def build_optimizer(model: nn.Module, config: StageConfig) -> AdamW:
    """Construct the single-group AdamW optimizer used across stages."""
    return AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)


def set_learning_rate(optimizer: Optimizer, learning_rate: float) -> None:
    """Apply the scheduled epoch learning rate."""
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("The scheduled learning rate must be finite and positive")
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
