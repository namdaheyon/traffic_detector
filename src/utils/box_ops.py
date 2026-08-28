import torch


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    x_center, y_center, width, height = boxes.unbind(dim=-1)
    half_width = width / 2.0
    half_height = height / 2.0
    return torch.stack(
        (
            x_center - half_width,
            y_center - half_height,
            x_center + half_width,
            y_center + half_height,
        ),
        dim=-1,
    )


def xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    width = x2 - x1
    height = y2 - y1
    x_center = x1 + width / 2.0
    y_center = y1 + height / 2.0
    return torch.stack((x_center, y_center, width, height), dim=-1)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

    area1 = _box_area(boxes1)
    area2 = _box_area(boxes2)

    left_top = torch.maximum(boxes1[:, None, :2], boxes2[:, :2])
    right_bottom = torch.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    width_height = (right_bottom - left_top).clamp(min=0)
    intersection = width_height[..., 0] * width_height[..., 1]

    union = area1[:, None] + area2 - intersection
    return intersection / union.clamp(min=1e-6)


def encode_boxes(anchors: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    anchors_xywh = xyxy_to_xywh(anchors)
    gt_xywh = xyxy_to_xywh(gt_boxes)

    anchor_x, anchor_y, anchor_w, anchor_h = anchors_xywh.unbind(dim=-1)
    gt_x, gt_y, gt_w, gt_h = gt_xywh.unbind(dim=-1)

    eps = torch.finfo(anchors.dtype).eps
    anchor_w = anchor_w.clamp(min=eps)
    anchor_h = anchor_h.clamp(min=eps)
    gt_w = gt_w.clamp(min=eps)
    gt_h = gt_h.clamp(min=eps)

    dx = (gt_x - anchor_x) / anchor_w
    dy = (gt_y - anchor_y) / anchor_h
    dw = torch.log(gt_w / anchor_w)
    dh = torch.log(gt_h / anchor_h)
    return torch.stack((dx, dy, dw, dh), dim=-1)


def decode_boxes(anchors: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    anchors_xywh = xyxy_to_xywh(anchors)
    anchor_x, anchor_y, anchor_w, anchor_h = anchors_xywh.unbind(dim=-1)
    dx, dy, dw, dh = deltas.unbind(dim=-1)

    dw = dw.clamp(max=10.0)
    dh = dh.clamp(max=10.0)

    pred_x = dx * anchor_w + anchor_x
    pred_y = dy * anchor_h + anchor_y
    pred_w = torch.exp(dw) * anchor_w
    pred_h = torch.exp(dh) * anchor_h
    return xywh_to_xyxy(torch.stack((pred_x, pred_y, pred_w, pred_h), dim=-1))


def clip_boxes(boxes: torch.Tensor, image_size: int | tuple[int, int]) -> torch.Tensor:
    if isinstance(image_size, int):
        height, width = image_size, image_size
    else:
        height, width = int(image_size[0]), int(image_size[1])

    clipped = boxes.clone()
    clipped[..., 0::2] = clipped[..., 0::2].clamp(min=0, max=width)
    clipped[..., 1::2] = clipped[..., 1::2].clamp(min=0, max=height)
    return clipped


def _box_area(boxes: torch.Tensor) -> torch.Tensor:
    width_height = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0)
    return width_height[:, 0] * width_height[:, 1]
