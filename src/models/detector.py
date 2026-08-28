import torch
from torch import nn

from src.models.anchors import AnchorGenerator
from src.models.backbone import ResNet18Backbone
from src.models.heads import DetectionHead


class TrafficSignDetector(nn.Module):
    def __init__(
        self,
        image_size: int | tuple[int, int],
        num_classes: int,
        anchor_sizes: list[list[float]],
        feature_layer: str = "layer3",
        backbone_name: str = "resnet18",
        pretrained: bool = False,
        head_dropout_prob: float = 0.0,
    ):
        super().__init__()
        if backbone_name != "resnet18":
            raise ValueError("Only resnet18 backbone is supported at this stage.")
        if pretrained:
            raise ValueError("pretrained must be false; external weights are not allowed.")

        self.backbone = ResNet18Backbone(feature_layer=feature_layer)
        self.anchor_generator = AnchorGenerator(image_size=image_size, anchor_sizes=anchor_sizes)
        self.head = DetectionHead(
            in_channels=self.backbone.out_channels,
            num_anchors=self.anchor_generator.num_anchors_per_location,
            num_classes=num_classes,
            dropout_prob=head_dropout_prob,
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        objectness, class_logits, bbox_deltas = self.head(features)
        anchors = self.anchor_generator(
            feature_map_size=features.shape[-2:],
            device=features.device,
            dtype=features.dtype,
        )
        return {
            "objectness": objectness,
            "class_logits": class_logits,
            "bbox_deltas": bbox_deltas,
            "anchors": anchors,
        }
