"""ResNet50/U-Net++ segmentation with independent region and affinity scores."""

from typing import cast

import segmentation_models_pytorch as smp
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from kesar.models.initialization import Initialization


class Segmenter(nn.Module):
    """Reference U-Net++ features and learned stride-two CRAFT score head."""

    input_mean: Tensor
    input_std: Tensor

    def __init__(self, initialization: Initialization) -> None:
        super().__init__()
        self.network = smp.UnetPlusPlus(
            encoder_name="resnet50",
            encoder_weights="imagenet" if initialization == Initialization.IMAGENET else None,
            encoder_depth=5,
            decoder_channels=(256, 128, 64, 32, 16),
            in_channels=3,
            classes=32,
            activation=None,
        )
        # Preserve the reference model's learned downsampling and score head.
        self.score_head = nn.Sequential(
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, 1),
        )
        for layer in self.score_head.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        self.register_buffer("input_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Segmenter expects N x 3 x H x W RGB intensities in [0, 1]")
        height, width = images.shape[-2:]
        if height < 32 or width < 32:
            raise ValueError("Segmentation input dimensions must be at least 32")
        padded = F.pad(images, (0, (-width) % 32, 0, (-height) % 32), value=0.0)
        features = self.network((padded - self.input_mean) / self.input_std)
        maps = self.score_head(features)
        return cast(Tensor, maps[:, :, : (height + 1) // 2, : (width + 1) // 2])
