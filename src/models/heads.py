import torch
from torch import nn


class DetectionHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_anchors: int,
        num_classes: int,
        dropout_prob: float = 0.0,
    ):
        super().__init__()
        if dropout_prob < 0.0 or dropout_prob >= 1.0:
            raise ValueError("dropout_prob must be in [0.0, 1.0).")

        self.num_anchors = num_anchors
        self.num_classes = num_classes

        shared_layers: list[nn.Module] = [
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ]
        if dropout_prob > 0.0:
            shared_layers.append(nn.Dropout2d(p=dropout_prob))
        self.shared = nn.Sequential(*shared_layers)
        self.objectness = nn.Conv2d(in_channels, num_anchors, kernel_size=1)
        self.classification = nn.Conv2d(in_channels, num_anchors * num_classes, kernel_size=1)
        self.bbox_regression = nn.Conv2d(in_channels, num_anchors * 4, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, feature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feature = self.shared(feature)
        objectness = self.objectness(feature)
        class_logits = self.classification(feature)
        bbox_deltas = self.bbox_regression(feature)

        return (
            self._flatten_objectness(objectness),
            self._flatten_class_logits(class_logits),
            self._flatten_bbox_deltas(bbox_deltas),
        )

    def _flatten_objectness(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = tensor.shape
        return tensor.permute(0, 2, 3, 1).reshape(batch_size, height * width * self.num_anchors, 1)

    def _flatten_class_logits(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = tensor.shape
        tensor = tensor.view(batch_size, self.num_anchors, self.num_classes, height, width)
        return tensor.permute(0, 3, 4, 1, 2).reshape(
            batch_size,
            height * width * self.num_anchors,
            self.num_classes,
        )

    def _flatten_bbox_deltas(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = tensor.shape
        tensor = tensor.view(batch_size, self.num_anchors, 4, height, width)
        return tensor.permute(0, 3, 4, 1, 2).reshape(
            batch_size,
            height * width * self.num_anchors,
            4,
        )
