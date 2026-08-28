import argparse
import sys
from pathlib import Path

import cv2

try:
    from tqdm import tqdm
except ImportError:
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.utils.progress import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw YOLO labels on images.")
    parser.add_argument("--image-dir", default="data/images/train")
    parser.add_argument("--label-dir", default="data/labels/train")
    parser.add_argument("--class-file", default="data/classes.txt")
    parser.add_argument("--output-dir", default="runs/check_labels")
    return parser.parse_args()


def read_classes(class_file: Path) -> list[str]:
    with class_file.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def iter_images(image_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def read_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    labels: list[tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return labels

    with label_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            values = line.strip().split()
            if len(values) != 5:
                print(f"[WARN] Invalid label line {label_path}:{line_number}")
                continue
            class_id = int(values[0])
            x_center, y_center, width, height = map(float, values[1:])
            labels.append((class_id, x_center, y_center, width, height))
    return labels


def yolo_to_xyxy(
    label: tuple[int, float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int, int]:
    class_id, x_center, y_center, width, height = label
    box_width = width * image_width
    box_height = height * image_height
    center_x = x_center * image_width
    center_y = y_center * image_height

    x1 = int(round(center_x - box_width / 2.0))
    y1 = int(round(center_y - box_height / 2.0))
    x2 = int(round(center_x + box_width / 2.0))
    y2 = int(round(center_y + box_height / 2.0))

    x1 = max(0, min(image_width - 1, x1))
    y1 = max(0, min(image_height - 1, y1))
    x2 = max(0, min(image_width - 1, x2))
    y2 = max(0, min(image_height - 1, y2))
    return class_id, x1, y1, x2, y2


def draw_labels(
    image,
    labels: list[tuple[int, float, float, float, float]],
    classes: list[str],
):
    image_height, image_width = image.shape[:2]
    for label in labels:
        class_id, x1, y1, x2, y2 = yolo_to_xyxy(label, image_width, image_height)
        class_name = classes[class_id] if 0 <= class_id < len(classes) else str(class_id)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            class_name,
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return image


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    label_dir = Path(args.label_dir)
    output_dir = Path(args.output_dir)
    class_file = Path(args.class_file)

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    classes = read_classes(class_file)
    image_paths = iter_images(image_dir)

    if not image_paths:
        print(f"[INFO] No images found under {image_dir}")
        return

    missing_labels = 0
    for image_path in tqdm(image_paths, desc="check-labels"):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[WARN] Could not read image: {image_path}")
            continue

        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels += 1
            print(f"[WARN] Missing label: {label_path}")

        labels = read_yolo_labels(label_path)
        output_image = draw_labels(image, labels, classes)
        output_path = output_dir / image_path.name
        if not cv2.imwrite(str(output_path), output_image):
            print(f"[WARN] Failed to write output: {output_path}")

    print(
        f"[DONE] Wrote checked images to {output_dir}. "
        f"Missing labels: {missing_labels}"
    )


if __name__ == "__main__":
    main()
