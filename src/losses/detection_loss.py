import torch
from torch import nn

from src.utils.box_ops import box_iou, encode_boxes


class DetectionLoss(nn.Module):
    def __init__(
        self,
        pos_iou_threshold: float = 0.5,
        neg_iou_threshold: float = 0.4,
        objectness_loss_weight: float = 1.0,
        classification_loss_weight: float = 1.0,
        bbox_loss_weight: float = 1.0,
    ):
        super().__init__()
        if neg_iou_threshold >= pos_iou_threshold:
            raise ValueError("neg_iou_threshold must be lower than pos_iou_threshold.")
        for name, weight in (
            ("objectness_loss_weight", objectness_loss_weight),
            ("classification_loss_weight", classification_loss_weight),
            ("bbox_loss_weight", bbox_loss_weight),
        ):
            if weight < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        self.pos_iou_threshold = pos_iou_threshold
        self.neg_iou_threshold = neg_iou_threshold
        self.objectness_loss_weight = objectness_loss_weight
        self.classification_loss_weight = classification_loss_weight
        self.bbox_loss_weight = bbox_loss_weight
        self.objectness_loss = nn.BCEWithLogitsLoss()
        self.classification_loss = nn.CrossEntropyLoss()
        self.bbox_loss = nn.SmoothL1Loss()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        objectness = outputs["objectness"].squeeze(-1)
        class_logits = outputs["class_logits"]
        bbox_deltas = outputs["bbox_deltas"]
        anchors = outputs["anchors"]

        batch_size = objectness.shape[0]
        objectness_losses = []
        classification_losses = []
        bbox_losses = []
        positive_count = 0
        negative_count = 0

        for batch_index in range(batch_size):
            target = targets[batch_index]
            gt_boxes = target["boxes"].to(device=anchors.device, dtype=anchors.dtype)
            gt_labels = target["labels"].to(device=anchors.device, dtype=torch.long)

            image_objectness = objectness[batch_index]
            image_class_logits = class_logits[batch_index]
            image_bbox_deltas = bbox_deltas[batch_index]

            if gt_boxes.numel() == 0:
                objectness_target = torch.zeros_like(image_objectness)
                objectness_losses.append(self.objectness_loss(image_objectness, objectness_target))
                classification_losses.append(_zero_loss(image_class_logits))
                bbox_losses.append(_zero_loss(image_bbox_deltas))
                negative_count += image_objectness.numel()
                continue

            ious = box_iou(anchors, gt_boxes)
            max_iou, matched_indices = ious.max(dim=1)
            positive_mask = max_iou >= self.pos_iou_threshold
            best_anchor_indices = ious.argmax(dim=0)
            best_gt_indices = torch.arange(gt_boxes.shape[0], device=anchors.device)
            positive_mask[best_anchor_indices] = True
            matched_indices[best_anchor_indices] = best_gt_indices
            negative_mask = (max_iou < self.neg_iou_threshold) & (~positive_mask)
            valid_mask = positive_mask | negative_mask

            objectness_target = torch.zeros_like(image_objectness)
            objectness_target[positive_mask] = 1.0

            if valid_mask.any():
                objectness_losses.append(
                    self.objectness_loss(
                        image_objectness[valid_mask],
                        objectness_target[valid_mask],
                    )
                )
            else:
                objectness_losses.append(_zero_loss(image_objectness))

            if positive_mask.any():
                matched_boxes = gt_boxes[matched_indices[positive_mask]]
                matched_labels = gt_labels[matched_indices[positive_mask]]
                target_deltas = encode_boxes(anchors[positive_mask], matched_boxes)
                classification_losses.append(
                    self.classification_loss(image_class_logits[positive_mask], matched_labels)
                )
                bbox_losses.append(self.bbox_loss(image_bbox_deltas[positive_mask], target_deltas))
            else:
                classification_losses.append(_zero_loss(image_class_logits))
                bbox_losses.append(_zero_loss(image_bbox_deltas))

            positive_count += int(positive_mask.sum().item())
            negative_count += int(negative_mask.sum().item())

        objectness_loss = torch.stack(objectness_losses).mean()
        classification_loss = torch.stack(classification_losses).mean()
        bbox_loss = torch.stack(bbox_losses).mean()
        total_loss = (
            self.objectness_loss_weight * objectness_loss
            + self.classification_loss_weight * classification_loss
            + self.bbox_loss_weight * bbox_loss
        )

        return {
            "loss": total_loss,
            "objectness_loss": objectness_loss,
            "classification_loss": classification_loss,
            "bbox_loss": bbox_loss,
            "positive_anchors": torch.tensor(positive_count, device=anchors.device),
            "negative_anchors": torch.tensor(negative_count, device=anchors.device),
        }


def _zero_loss(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0
