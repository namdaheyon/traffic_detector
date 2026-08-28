import argparse
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets.detection_dataset import TrafficSignDetectionDataset, detection_collate_fn
from src.models.anchors import DEFAULT_ANCHOR_SIZES
from src.models.detector import TrafficSignDetector
from src.utils.box_ops import box_iou, clip_boxes, decode_boxes
from src.utils.config import ImageSize, parse_image_size
from src.utils.nms import nms
from src.utils.progress import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the traffic sign detector.")
    parser.add_argument("--config", default="configs/traffic_sign_resnet18_cpu.yaml")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Model checkpoint. Defaults to <checkpoint_dir>/best.pt from config.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
        help="Dataset split to evaluate when --image-dir/--label-dir are not provided.",
    )
    parser.add_argument("--image-dir", default=None, help="Override evaluation image directory.")
    parser.add_argument("--label-dir", default=None, help="Override evaluation label directory.")
    parser.add_argument("--class-file", default=None, help="Override class name file.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--nms-iou-threshold", type=float, default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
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
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)


def resolve_dataset_dirs(args: argparse.Namespace, config: dict) -> tuple[str, str]:
    image_dir = args.image_dir or config.get(f"{args.split}_image_dir")
    label_dir = args.label_dir or config.get(f"{args.split}_label_dir")
    if image_dir is None or label_dir is None:
        raise ValueError(
            "Evaluation image/label directories are missing. "
            "Set them in the config or pass --image-dir and --label-dir."
        )
    return str(image_dir), str(label_dir)


def resolve_checkpoint(args: argparse.Namespace, config: dict) -> Path:
    if args.checkpoint is not None:
        return Path(args.checkpoint)
    return Path(config.get("checkpoint_dir", "checkpoints")) / "best.pt"


@torch.no_grad()
def postprocess_single_image(
    outputs: dict[str, torch.Tensor],
    image_index: int,
    image_size: ImageSize,
    score_threshold: float,
    nms_iou_threshold: float,
    class_agnostic_nms: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    anchors = outputs["anchors"]
    bbox_deltas = outputs["bbox_deltas"][image_index]
    objectness = outputs["objectness"][image_index].squeeze(-1)
    class_logits = outputs["class_logits"][image_index]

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
    return boxes[keep_indices], labels[keep_indices], scores[keep_indices]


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


def match_predictions(
    pred_boxes: torch.Tensor,
    pred_labels: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    iou_threshold: float,
    num_classes: int,
) -> dict[str, torch.Tensor | int]:
    true_positives = torch.zeros(num_classes, dtype=torch.long)
    false_positives = torch.zeros(num_classes, dtype=torch.long)
    false_negatives = torch.zeros(num_classes, dtype=torch.long)

    matched_gt = torch.zeros(len(gt_boxes), dtype=torch.bool)
    order = pred_scores.argsort(descending=True)

    for pred_index in order:
        pred_label = int(pred_labels[pred_index])
        same_class_gt = torch.where((gt_labels == pred_label) & (~matched_gt))[0]

        if same_class_gt.numel() == 0:
            false_positives[pred_label] += 1
            continue

        ious = box_iou(pred_boxes[pred_index].unsqueeze(0), gt_boxes[same_class_gt]).squeeze(0)
        best_iou, best_local_index = ious.max(dim=0)

        if float(best_iou) >= iou_threshold:
            gt_index = same_class_gt[best_local_index]
            matched_gt[gt_index] = True
            true_positives[pred_label] += 1
        else:
            false_positives[pred_label] += 1

    for gt_label in gt_labels[~matched_gt]:
        false_negatives[int(gt_label)] += 1

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "matched_gt_count": int(matched_gt.sum().item()),
    }


def compute_average_precision(
    predictions: list[dict],
    ground_truths: dict[int, torch.Tensor],
    total_gt: int,
    iou_threshold: float,
) -> float:
    if total_gt == 0:
        return 0.0
    if not predictions:
        return 0.0

    predictions = sorted(predictions, key=lambda item: item["score"], reverse=True)
    matched_by_image = {
        image_id: torch.zeros(len(boxes), dtype=torch.bool)
        for image_id, boxes in ground_truths.items()
    }
    true_positives = torch.zeros(len(predictions), dtype=torch.float32)
    false_positives = torch.zeros(len(predictions), dtype=torch.float32)

    for index, prediction in enumerate(predictions):
        image_id = prediction["image_id"]
        gt_boxes = ground_truths.get(image_id)

        if gt_boxes is None or gt_boxes.numel() == 0:
            false_positives[index] = 1.0
            continue

        ious = box_iou(prediction["box"].unsqueeze(0), gt_boxes).squeeze(0)
        best_iou, best_gt_index = ious.max(dim=0)

        if float(best_iou) >= iou_threshold and not matched_by_image[image_id][best_gt_index]:
            true_positives[index] = 1.0
            matched_by_image[image_id][best_gt_index] = True
        else:
            false_positives[index] = 1.0

    tp_cumsum = torch.cumsum(true_positives, dim=0)
    fp_cumsum = torch.cumsum(false_positives, dim=0)
    recalls = tp_cumsum / max(total_gt, 1)
    precisions = tp_cumsum / (tp_cumsum + fp_cumsum).clamp(min=1e-6)

    recall_curve = torch.cat(
        (torch.tensor([0.0]), recalls, torch.tensor([1.0])),
        dim=0,
    )
    precision_curve = torch.cat(
        (torch.tensor([0.0]), precisions, torch.tensor([0.0])),
        dim=0,
    )

    for index in range(precision_curve.numel() - 1, 0, -1):
        precision_curve[index - 1] = torch.maximum(
            precision_curve[index - 1],
            precision_curve[index],
        )

    changing_points = torch.where(recall_curve[1:] != recall_curve[:-1])[0]
    ap = torch.sum(
        (recall_curve[changing_points + 1] - recall_curve[changing_points])
        * precision_curve[changing_points + 1]
    )
    return float(ap.item())


def safe_divide(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    image_size: ImageSize,
    num_classes: int,
    score_threshold: float,
    nms_iou_threshold: float,
    iou_threshold: float,
    class_agnostic_nms: bool,
) -> dict:
    model.eval()

    total_true_positives = torch.zeros(num_classes, dtype=torch.long)
    total_false_positives = torch.zeros(num_classes, dtype=torch.long)
    total_false_negatives = torch.zeros(num_classes, dtype=torch.long)
    total_ground_truths = torch.zeros(num_classes, dtype=torch.long)
    total_successes = 0

    predictions_by_class: dict[int, list[dict]] = defaultdict(list)
    ground_truths_by_class: dict[int, dict[int, torch.Tensor]] = defaultdict(dict)
    image_id = 0

    for images, targets in tqdm(dataloader, desc="eval"):
        images = images.to(device)
        outputs = model(images)

        for batch_index, target in enumerate(targets):
            pred_boxes, pred_labels, pred_scores = postprocess_single_image(
                outputs=outputs,
                image_index=batch_index,
                image_size=image_size,
                score_threshold=score_threshold,
                nms_iou_threshold=nms_iou_threshold,
                class_agnostic_nms=class_agnostic_nms,
            )
            pred_boxes = pred_boxes.detach().cpu()
            pred_labels = pred_labels.detach().cpu()
            pred_scores = pred_scores.detach().cpu()
            gt_boxes = target["boxes"].detach().cpu()
            gt_labels = target["labels"].detach().cpu()

            for class_id in range(num_classes):
                class_gt_boxes = gt_boxes[gt_labels == class_id]
                ground_truths_by_class[class_id][image_id] = class_gt_boxes
                total_ground_truths[class_id] += int(class_gt_boxes.shape[0])

            for pred_box, pred_label, pred_score in zip(pred_boxes, pred_labels, pred_scores):
                predictions_by_class[int(pred_label)].append(
                    {
                        "image_id": image_id,
                        "score": float(pred_score),
                        "box": pred_box,
                    }
                )

            matched = match_predictions(
                pred_boxes=pred_boxes,
                pred_labels=pred_labels,
                pred_scores=pred_scores,
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                iou_threshold=iou_threshold,
                num_classes=num_classes,
            )
            total_true_positives += matched["true_positives"]
            total_false_positives += matched["false_positives"]
            total_false_negatives += matched["false_negatives"]
            total_successes += int(matched["matched_gt_count"])
            image_id += 1

    class_metrics = []
    for class_id in range(num_classes):
        tp = int(total_true_positives[class_id])
        fp = int(total_false_positives[class_id])
        fn = int(total_false_negatives[class_id])
        gt_count = int(total_ground_truths[class_id])
        ap = compute_average_precision(
            predictions=predictions_by_class[class_id],
            ground_truths=ground_truths_by_class[class_id],
            total_gt=gt_count,
            iou_threshold=iou_threshold,
        )
        class_metrics.append(
            {
                "class_id": class_id,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "gt": gt_count,
                "precision": safe_divide(tp, tp + fp),
                "recall": safe_divide(tp, tp + fn),
                "ap": ap,
            }
        )

    total_tp = int(total_true_positives.sum().item())
    total_fp = int(total_false_positives.sum().item())
    total_fn = int(total_false_negatives.sum().item())
    total_gt = int(total_ground_truths.sum().item())
    ap_values = [metric["ap"] for metric in class_metrics if metric["gt"] > 0]

    return {
        "num_images": image_id,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "gt": total_gt,
        "precision": safe_divide(total_tp, total_tp + total_fp),
        "recall": safe_divide(total_tp, total_tp + total_fn),
        "map50": sum(ap_values) / len(ap_values) if ap_values else 0.0,
        "detection_success_rate": safe_divide(total_successes, total_gt),
        "class_metrics": class_metrics,
    }


def print_results(metrics: dict, class_names: list[str], iou_threshold: float) -> None:
    ap_label = "AP@0.5" if abs(iou_threshold - 0.5) < 1e-9 else f"AP@{iou_threshold:.2f}"
    map_label = "mAP@0.5" if abs(iou_threshold - 0.5) < 1e-9 else f"mAP@{iou_threshold:.2f}"

    print("")
    print(f"[RESULT] Evaluation metrics @ IoU {iou_threshold:.2f}")
    print(f"images: {metrics['num_images']}")
    print(f"ground_truths: {metrics['gt']}")
    print(f"tp: {metrics['tp']}  fp: {metrics['fp']}  fn: {metrics['fn']}")
    print(f"precision: {metrics['precision']:.4f}")
    print(f"recall: {metrics['recall']:.4f}")
    print(f"{map_label}: {metrics['map50']:.4f}")
    print(f"detection_success_rate: {metrics['detection_success_rate']:.4f}")
    print("")
    print("[CLASS METRICS]")
    print(f"class_id  class_name                  gt    tp    fp    fn  precision  recall  {ap_label}")
    for metric in metrics["class_metrics"]:
        class_id = metric["class_id"]
        class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
        print(
            f"{class_id:>8}  {class_name:<24} "
            f"{metric['gt']:>4}  {metric['tp']:>4}  {metric['fp']:>4}  {metric['fn']:>4}  "
            f"{metric['precision']:>9.4f}  {metric['recall']:>6.4f}  {metric['ap']:>6.4f}"
        )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    image_dir, label_dir = resolve_dataset_dirs(args, config)
    checkpoint_path = resolve_checkpoint(args, config)
    class_file = args.class_file or config.get("class_file", "data/classes.txt")
    class_names = read_classes(class_file)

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
    image_size = parse_image_size(config["image_size"])
    class_agnostic_nms = bool(config.get("class_agnostic_nms", False))

    dataset = TrafficSignDetectionDataset(
        image_dir=image_dir,
        label_dir=label_dir,
        image_size=image_size,
        transform=None,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No evaluation images found in {image_dir}.")

    dataloader = DataLoader(
        dataset,
        batch_size=int(args.batch_size or config["batch_size"]),
        shuffle=False,
        num_workers=int(args.num_workers if args.num_workers is not None else config["num_workers"]),
        collate_fn=detection_collate_fn,
    )

    print(f"[INFO] split: {args.split}")
    print(f"[INFO] image_dir: {image_dir}")
    print(f"[INFO] label_dir: {label_dir}")
    print(f"[INFO] checkpoint: {checkpoint_path}")
    print(f"[INFO] score_threshold: {score_threshold:.4f}")
    print(f"[INFO] nms_iou_threshold: {nms_iou_threshold:.4f}")
    print(f"[INFO] class_agnostic_nms: {class_agnostic_nms}")

    model = build_model(config).to(device)
    load_checkpoint(model, checkpoint_path, device)

    metrics = evaluate(
        model=model,
        dataloader=dataloader,
        device=device,
        image_size=image_size,
        num_classes=int(config["num_classes"]),
        score_threshold=score_threshold,
        nms_iou_threshold=nms_iou_threshold,
        iou_threshold=float(args.iou_threshold),
        class_agnostic_nms=class_agnostic_nms,
    )
    print_results(metrics, class_names, iou_threshold=float(args.iou_threshold))


if __name__ == "__main__":
    main()
