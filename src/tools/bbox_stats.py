import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print YOLO bbox width/height statistics scaled to a model image size."
    )
    parser.add_argument("--label-dir", default="data/labels/train")
    parser.add_argument("--class-file", default="data/classes.txt")
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Model input size used to convert normalized YOLO width/height to pixels.",
    )
    parser.add_argument(
        "--kmeans-counts",
        default="3,4,5,6",
        help="Comma-separated anchor counts to print from IoU k-means. Use '' to disable.",
    )
    parser.add_argument(
        "--kmeans-restarts",
        type=int,
        default=30,
        help="Number of random restarts for each IoU k-means anchor count.",
    )
    parser.add_argument(
        "--kmeans-seed",
        type=int,
        default=42,
        help="Random seed for IoU k-means anchor initialization.",
    )
    return parser.parse_args()


def read_classes(class_file: Path) -> list[str]:
    with class_file.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def read_scaled_boxes(
    label_dir: Path,
    image_size: int,
) -> list[tuple[int, float, float]]:
    boxes: list[tuple[int, float, float]] = []
    for label_path in sorted(label_dir.glob("*.txt")):
        with label_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                values = line.strip().split()
                if not values:
                    continue
                if len(values) != 5:
                    print(f"[WARN] Invalid label line {label_path}:{line_number}")
                    continue

                class_id = int(values[0])
                width = float(values[3]) * image_size
                height = float(values[4]) * image_size
                if width > 0 and height > 0:
                    boxes.append((class_id, width, height))
    return boxes


def format_percentiles(values: np.ndarray) -> str:
    percentiles = np.percentile(values, [5, 10, 25, 50, 75, 90, 95])
    return (
        f"min={values.min():.1f} "
        f"p5={percentiles[0]:.1f} "
        f"p10={percentiles[1]:.1f} "
        f"p25={percentiles[2]:.1f} "
        f"p50={percentiles[3]:.1f} "
        f"p75={percentiles[4]:.1f} "
        f"p90={percentiles[5]:.1f} "
        f"p95={percentiles[6]:.1f} "
        f"max={values.max():.1f}"
    )


def print_stats(name: str, widths: np.ndarray, heights: np.ndarray) -> None:
    areas = widths * heights
    ratios = widths / np.maximum(heights, 1e-9)
    print(f"\n[{name}] boxes={len(widths)}")
    print(f"width      {format_percentiles(widths)}")
    print(f"height     {format_percentiles(heights)}")
    print(f"area       {format_percentiles(areas)}")
    print(f"w/h ratio  {format_percentiles(ratios)}")


def parse_kmeans_counts(value: str) -> list[int]:
    if not value.strip():
        return []

    counts = []
    for item in value.split(","):
        stripped = item.strip()
        if not stripped:
            continue
        count = int(stripped)
        if count <= 0:
            raise ValueError("--kmeans-counts values must be positive integers.")
        counts.append(count)
    return counts


def box_wh_iou(boxes: np.ndarray, centers: np.ndarray) -> np.ndarray:
    box_values = boxes[:, None, :]
    center_values = centers[None, :, :]
    intersections = (
        np.minimum(box_values[..., 0], center_values[..., 0])
        * np.minimum(box_values[..., 1], center_values[..., 1])
    )
    box_areas = box_values[..., 0] * box_values[..., 1]
    center_areas = center_values[..., 0] * center_values[..., 1]
    unions = box_areas + center_areas - intersections
    return intersections / np.maximum(unions, 1e-9)


def kmeans_anchors(
    box_sizes: np.ndarray,
    anchor_count: int,
    restarts: int,
    seed: int,
    max_iterations: int = 100,
) -> tuple[np.ndarray, float]:
    if anchor_count > len(box_sizes):
        raise ValueError("anchor count cannot be greater than the number of boxes.")

    rng = np.random.default_rng(seed)
    best_centers: np.ndarray | None = None
    best_score = -1.0

    for _ in range(restarts):
        centers = box_sizes[
            rng.choice(len(box_sizes), size=anchor_count, replace=False)
        ].copy()
        previous_assignments: np.ndarray | None = None

        for _ in range(max_iterations):
            ious = box_wh_iou(box_sizes, centers)
            assignments = ious.argmax(axis=1)

            new_centers = centers.copy()
            for index in range(anchor_count):
                cluster = box_sizes[assignments == index]
                if len(cluster) > 0:
                    new_centers[index] = np.median(cluster, axis=0)

            if (
                previous_assignments is not None
                and np.array_equal(assignments, previous_assignments)
            ):
                centers = new_centers
                break

            centers = new_centers
            previous_assignments = assignments

        avg_best_iou = float(box_wh_iou(box_sizes, centers).max(axis=1).mean())
        if avg_best_iou > best_score:
            best_score = avg_best_iou
            best_centers = centers.copy()

    if best_centers is None:
        raise RuntimeError("Failed to compute k-means anchors.")

    order = np.argsort(best_centers[:, 0] * best_centers[:, 1])
    return best_centers[order], best_score


def print_kmeans_anchors(
    widths: np.ndarray,
    heights: np.ndarray,
    counts: list[int],
    restarts: int,
    seed: int,
) -> None:
    if not counts:
        return

    box_sizes = np.stack([widths, heights], axis=1)
    print("\n[k-means anchors]")
    print("IoU k-means over bbox width/height. Values are [width, height] pixels.")

    for anchor_count in counts:
        centers, avg_best_iou = kmeans_anchors(
            box_sizes=box_sizes,
            anchor_count=anchor_count,
            restarts=restarts,
            seed=seed + anchor_count,
        )
        print(f"\nk={anchor_count} avg_best_iou={avg_best_iou:.3f}")
        print("anchor_sizes:")
        for width, height in centers:
            print(f"  - [{round(float(width))}, {round(float(height))}]")


def main() -> None:
    args = parse_args()
    label_dir = Path(args.label_dir)
    class_file = Path(args.class_file)

    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory does not exist: {label_dir}")

    classes = read_classes(class_file)
    boxes = read_scaled_boxes(label_dir=label_dir, image_size=args.image_size)
    if not boxes:
        print(f"[INFO] No boxes found under {label_dir}")
        return

    widths = np.array([box[1] for box in boxes], dtype=np.float32)
    heights = np.array([box[2] for box in boxes], dtype=np.float32)
    kmeans_counts = parse_kmeans_counts(args.kmeans_counts)
    print(f"[INFO] label_dir={label_dir}")
    print(f"[INFO] image_size={args.image_size}")
    print_stats("all", widths, heights)

    by_class: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for class_id, width, height in boxes:
        by_class[class_id].append((width, height))

    print("\n[class medians]")
    print("id class count width_p50 height_p50 ratio_p50")
    for class_id in sorted(by_class):
        class_boxes = np.array(by_class[class_id], dtype=np.float32)
        class_widths = class_boxes[:, 0]
        class_heights = class_boxes[:, 1]
        ratios = class_widths / np.maximum(class_heights, 1e-9)
        class_name = classes[class_id] if 0 <= class_id < len(classes) else str(class_id)
        print(
            f"{class_id} {class_name} {len(class_boxes)} "
            f"{np.median(class_widths):.1f} "
            f"{np.median(class_heights):.1f} "
            f"{np.median(ratios):.2f}"
        )

    print_kmeans_anchors(
        widths=widths,
        heights=heights,
        counts=kmeans_counts,
        restarts=args.kmeans_restarts,
        seed=args.kmeans_seed,
    )


if __name__ == "__main__":
    main()
