import torch


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    try:
        from torchvision.ops import nms as torchvision_nms

        return torchvision_nms(boxes, scores, iou_threshold)
    except Exception:
        return python_nms(boxes, scores, iou_threshold)


def python_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True)

    keep: list[torch.Tensor] = []
    while order.numel() > 0:
        current = order[0]
        keep.append(current)
        if order.numel() == 1:
            break

        rest = order[1:]
        xx1 = torch.maximum(x1[current], x1[rest])
        yy1 = torch.maximum(y1[current], y1[rest])
        xx2 = torch.minimum(x2[current], x2[rest])
        yy2 = torch.minimum(y2[current], y2[rest])

        width = (xx2 - xx1).clamp(min=0)
        height = (yy2 - yy1).clamp(min=0)
        intersection = width * height
        union = areas[current] + areas[rest] - intersection
        iou = intersection / union.clamp(min=1e-6)
        order = rest[iou <= iou_threshold]

    return torch.stack(keep).to(dtype=torch.long)
