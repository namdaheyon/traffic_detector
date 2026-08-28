import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.losses.detection_loss import DetectionLoss
from src.models.detector import TrafficSignDetector


def test_detector_output_and_loss_shapes():
    model = TrafficSignDetector(
        image_size=224,
        num_classes=10,
        anchor_sizes=[[17, 17], [22, 34], [34, 22], [45, 45], [67, 67]],
        feature_layer="layer3",
        backbone_name="resnet18",
        pretrained=False,
        head_dropout_prob=0.1,
    )
    images = torch.randn(2, 3, 224, 224)
    outputs = model(images)

    assert outputs["objectness"].shape == (2, 980, 1)
    assert outputs["class_logits"].shape == (2, 980, 10)
    assert outputs["bbox_deltas"].shape == (2, 980, 4)
    assert outputs["anchors"].shape == (980, 4)

    targets = [
        {
            "boxes": torch.tensor([[52.0, 52.0, 132.0, 132.0]], dtype=torch.float32),
            "labels": torch.tensor([0], dtype=torch.long),
        },
        {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.long),
        },
    ]
    loss_fn = DetectionLoss(pos_iou_threshold=0.5, neg_iou_threshold=0.4)
    losses = loss_fn(outputs, targets)

    assert losses["loss"].ndim == 0
    assert torch.isfinite(losses["loss"])


def test_detector_rectangular_input_shapes():
    model = TrafficSignDetector(
        image_size=(64, 96),
        num_classes=10,
        anchor_sizes=[[10, 12]],
        feature_layer="layer3",
        backbone_name="resnet18",
        pretrained=False,
    )
    images = torch.randn(1, 3, 64, 96)
    outputs = model(images)

    assert outputs["objectness"].shape == (1, 24, 1)
    assert outputs["class_logits"].shape == (1, 24, 10)
    assert outputs["bbox_deltas"].shape == (1, 24, 4)
    assert outputs["anchors"].shape == (24, 4)


if __name__ == "__main__":
    test_detector_output_and_loss_shapes()
    test_detector_rectangular_input_shapes()
    print("shape test passed")
