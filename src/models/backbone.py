import torch
from torch import nn
from torchvision.models import resnet18


class ResNet18Backbone(nn.Module):
    OUT_CHANNELS = {
        "layer1": 64,
        "layer2": 128,
        "layer3": 256,
        "layer4": 512,
    }

    def __init__(self, feature_layer: str = "layer3"):
        super().__init__()
        if feature_layer not in self.OUT_CHANNELS:
            raise ValueError(f"Unsupported feature_layer: {feature_layer}")

        # Project rule: never use ImageNet or external pretrained weights.
        backbone = resnet18(weights=None)
        self.feature_layer = feature_layer
        self.out_channels = self.OUT_CHANNELS[feature_layer]

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        if self.feature_layer == "layer1":
            return x

        x = self.layer2(x)
        if self.feature_layer == "layer2":
            return x

        x = self.layer3(x)
        if self.feature_layer == "layer3":
            return x

        return self.layer4(x)
