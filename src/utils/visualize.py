from pathlib import Path

import cv2
import torch


def draw_detections(
    image_bgr,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor | None,
    class_names: list[str],
):
    output = image_bgr.copy()
    boxes_cpu = boxes.detach().cpu()
    labels_cpu = labels.detach().cpu()
    scores_cpu = scores.detach().cpu() if scores is not None else None

    for index, box in enumerate(boxes_cpu):
        x1, y1, x2, y2 = [int(round(value)) for value in box.tolist()]
        label_id = int(labels_cpu[index].item())
        class_name = class_names[label_id] if 0 <= label_id < len(class_names) else str(label_id)

        caption = class_name
        if scores_cpu is not None:
            caption = f"{caption} {float(scores_cpu[index]):.2f}"

        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text_y = max(0, y1 - 8)
        cv2.putText(
            output,
            caption,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return output


def save_detections(
    image_bgr,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor | None,
    class_names: list[str],
    output_path: str | Path,
) -> None:
    output = draw_detections(image_bgr, boxes, labels, scores, class_names)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), output):
        raise RuntimeError(f"Failed to write visualization: {output_path}")
