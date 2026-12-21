"""Single-channel ResNet34 character recognition model."""

from typing import cast

import torch
from torch import Tensor, nn
from torchvision.models import ResNet34_Weights, resnet34

from kesar.models.initialization import Initialization


class Recognizer(nn.Module):
    """A grayscale ResNet34 backbone and an explicitly sized vocabulary head.

    ImageNet initialization sums RGB stem weights for single-channel grayscale intensities.
    """

    def __init__(self, classes: int, initialization: Initialization) -> None:
        super().__init__()
        if classes < 1:
            raise ValueError("Recognizer requires at least one class")
        network = resnet34(
            weights=ResNet34_Weights.IMAGENET1K_V1
            if initialization == Initialization.IMAGENET
            else None
        )
        convolution = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if initialization == Initialization.IMAGENET:
            with torch.no_grad():
                convolution.weight.copy_(network.conv1.weight.sum(dim=1, keepdim=True))
        network.conv1 = convolution
        network.fc = nn.Linear(network.fc.in_features, classes)
        self.network = network

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("Recognizer expects N x 1 x H x W grayscale intensities in [0, 1]")
        return cast(Tensor, self.network((images - 0.713) / 0.225))
