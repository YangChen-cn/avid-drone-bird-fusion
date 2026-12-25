"""Small, randomly initialised CNNs for a first controlled comparison."""
import torch
from torch import nn


def encoder(channels):
    layers = []
    for width in (12, 24, 48, 64):
        layers.extend([nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU()])
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())


class Classifier(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ("rgb", "ir", "fusion"):
            raise ValueError(mode)
        self.mode = mode
        if mode != "ir":
            self.rgb = encoder(3)
        if mode != "rgb":
            self.ir = encoder(1)
        if mode == "fusion":
            self.gate = nn.Sequential(nn.Linear(128, 2), nn.Softmax(dim=1))
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        # x is N x 4 x 64 x 64, with the infrared channel last in channel order.
        if self.mode == "rgb":
            return self.head(self.rgb(x[:, :3]))
        if self.mode == "ir":
            return self.head(self.ir(x[:, 3:]))
        r, t = self.rgb(x[:, :3]), self.ir(x[:, 3:])
        weights = self.gate(torch.cat([r, t], dim=1))
        return self.head(weights[:, :1] * r + weights[:, 1:] * t)
