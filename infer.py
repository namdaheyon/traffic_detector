import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from src.models.anchors import DEFAULT_ANCHOR_SIZES
from src.models.detector import TrafficSignDetector
from src.utils.box_ops import clip_boxes, decode_boxes
from src.utils.config import ImageSize, image_size_hw, parse_image_size
from src.utils.nms import nms
from src.utils.visualize import save_detections


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run traffic sign detector inference.")
    parser.add_argument("--config", default="configs/traffic_sign_resnet18_cpu.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", default=None, help="Single input image.")
    parser.add_argument("--image-dir", default=None, help="Input image directory.")
    parser.add_argument("--output-dir", default="runs/inference")
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--nms-iou-threshold", type=float, default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--class-agnostic-nms",
        dest="class_agnostic_nms",
        action="store_true",
        default=None,
        help="Run NMS across all classes to suppress duplicate class predictions.",
    )
    group.add_argument(
        "--classwise-nms",
        dest="class_agnostic_nms",
        action="store_false",
        help="Run NMS separately for each class.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def read_classes(class_file: str | Path) -> list[str]:
    with Path(class_file).open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def build_model(config: dict) -> TrafficSignDetector:
    return TrafficSignDetector(
        image_size=parse_image_size(config["image_size"]),
        num_classes=int(config["num_classes"]),
        anchor_sizes=config.get("anchor_sizes", DEFAULT_ANCHOR_SIZES),
        feature_layer=config.get("feature_layer", "layer3"),
        backbone_name=config.get("backbone", "resnet18"),
        pretrained=bool(config.get("pretrained", False)),
    )


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path, device: torch.device) -> None:
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)


def iter_input_images(image: str | None, image_dir: str | None) -> list[Path]:
    if image is None and image_dir is None:
        raise ValueError("Provide either --image or --image-dir.")
    if image is not None and image_dir is not None:
        raise ValueError("Use only one of --image or --image-dir.")

    if image is not None:
        return [Path(image)]

    root = Path(image_dir)
    return sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def preprocess_image(
    image_bgr: np.ndarray,
    image_size: ImageSize,
    device: torch.device,
) -> torch.Tensor:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_height, image_width = image_size_hw(image_size)
    resized = cv2.resize(image_rgb, (image_width, image_height), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor.to(device)


@torch.no_grad()
def run_inference_on_image(
    model: torch.nn.Module,
    image_bgr: np.ndarray,
    image_size: ImageSize,
    score_threshold: float,
    nms_iou_threshold: float,
    device: torch.device,
    class_agnostic_nms: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_tensor = preprocess_image(image_bgr, image_size=image_size, device=device)
    outputs = model(input_tensor)

    anchors = outputs["anchors"]
    bbox_deltas = outputs["bbox_deltas"][0]
    objectness = outputs["objectness"][0].squeeze(-1)
    class_logits = outputs["class_logits"][0]

    boxes = decode_boxes(anchors, bbox_deltas)
    boxes = clip_boxes(boxes, image_size)

    objectness_scores = objectness.sigmoid()
    class_probs = class_logits.softmax(dim=-1)
    class_scores, labels = class_probs.max(dim=-1)
    scores = objectness_scores * class_scores

    keep = scores >= score_threshold
    boxes = boxes[keep]
    labels = labels[keep]
    scores = scores[keep]

    if boxes.numel() == 0:
        return boxes, labels, scores

    if class_agnostic_nms:
        keep_indices = nms(boxes, scores, nms_iou_threshold)
    else:
        keep_indices = classwise_nms(boxes, labels, scores, nms_iou_threshold)
    boxes = boxes[keep_indices]
    labels = labels[keep_indices]
    scores = scores[keep_indices]

    original_height, original_width = image_bgr.shape[:2]
    input_height, input_width = image_size_hw(image_size)
    scale_x = original_width / input_width
    scale_y = original_height / input_height
    boxes[:, [0, 2]] *= scale_x
    boxes[:, [1, 3]] *= scale_y
    boxes = clip_boxes(boxes, (original_height, original_width))
    return boxes, labels, scores


def classwise_nms(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float,
) -> torch.Tensor:
    kept_indices = []
    for label in labels.unique():
        label_indices = torch.where(labels == label)[0]
        kept_for_label = nms(boxes[label_indices], scores[label_indices], iou_threshold)
        kept_indices.append(label_indices[kept_for_label])

    if not kept_indices:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    keep = torch.cat(kept_indices)
    return keep[scores[keep].argsort(descending=True)]


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    score_threshold = (
        float(args.score_threshold)
        if args.score_threshold is not None
        else float(config.get("score_threshold", 0.4))
    )
    nms_iou_threshold = (
        float(args.nms_iou_threshold)
        if args.nms_iou_threshold is not None
        else float(config.get("nms_iou_threshold", 0.5))
    )
    class_agnostic_nms = (
        bool(config.get("class_agnostic_nms", False))
        if args.class_agnostic_nms is None
        else bool(args.class_agnostic_nms)
    )
    print(
        "[INFO] inference thresholds: "
        f"score={score_threshold} nms_iou={nms_iou_threshold} "
        f"class_agnostic_nms={class_agnostic_nms}"
    )

    class_names = read_classes(config.get("class_file", "data/classes.txt"))
    model = build_model(config).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = iter_input_images(args.image, args.image_dir)

    for image_path in image_paths:
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"[WARN] Could not read image: {image_path}")
            continue

        boxes, labels, scores = run_inference_on_image(
            model=model,
            image_bgr=image_bgr,
            image_size=parse_image_size(config["image_size"]),
            score_threshold=score_threshold,
            nms_iou_threshold=nms_iou_threshold,
            device=device,
            class_agnostic_nms=class_agnostic_nms,
        )
        output_path = output_dir / image_path.name
        save_detections(image_bgr, boxes, labels, scores, class_names, output_path)
        print(f"[DONE] {image_path} -> {output_path} ({len(boxes)} detections)")


if __name__ == "__main__":
    main()
