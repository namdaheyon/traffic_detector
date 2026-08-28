import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.augmentations import build_train_augmentation
from src.datasets.detection_dataset import TrafficSignDetectionDataset
from src.utils.config import parse_image_size
from src.utils.visualize import draw_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save before/after train augmentation samples with bbox overlays."
    )
    parser.add_argument("--config", default="configs/traffic_sign_resnet18_cpu.yaml")
    parser.add_argument("--output-dir", default="runs/check_augmentations")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def read_classes(class_file: str | Path) -> list[str]:
    with Path(class_file).open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def tensor_to_bgr(image_tensor: torch.Tensor) -> np.ndarray:
    image_rgb = image_tensor.permute(1, 2, 0).detach().cpu().numpy()
    image_rgb = np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def put_title(image_bgr: np.ndarray, title: str) -> None:
    cv2.putText(
        image_bgr,
        title,
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        image_bgr,
        title,
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def choose_indices(dataset_size: int, num_samples: int, seed: int) -> list[int]:
    count = min(dataset_size, max(0, num_samples))
    indices = list(range(dataset_size))
    random.Random(seed).shuffle(indices)
    return indices[:count]


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_size = parse_image_size(config["image_size"])
    class_names = read_classes(config.get("class_file", "data/classes.txt"))
    augmentation = build_train_augmentation(config.get("augmentation", {}))

    original_dataset = TrafficSignDetectionDataset(
        image_dir=config["train_image_dir"],
        label_dir=config["train_label_dir"],
        image_size=image_size,
        transform=None,
    )
    augmented_dataset = TrafficSignDetectionDataset(
        image_dir=config["train_image_dir"],
        label_dir=config["train_label_dir"],
        image_size=image_size,
        transform=augmentation,
    )

    if len(original_dataset) == 0:
        raise RuntimeError(f"No training images found in {config['train_image_dir']}")

    saved_count = 0
    for index in choose_indices(len(original_dataset), args.num_samples, args.seed):
        original_image, original_target = original_dataset[index]
        augmented_image, augmented_target = augmented_dataset[index]

        original_bgr = draw_detections(
            tensor_to_bgr(original_image),
            original_target["boxes"],
            original_target["labels"],
            scores=None,
            class_names=class_names,
        )
        augmented_bgr = draw_detections(
            tensor_to_bgr(augmented_image),
            augmented_target["boxes"],
            augmented_target["labels"],
            scores=None,
            class_names=class_names,
        )
        put_title(original_bgr, "original")
        put_title(augmented_bgr, "augmented")

        combined = np.concatenate([original_bgr, augmented_bgr], axis=1)
        image_name = original_dataset.image_paths[index].stem
        output_path = output_dir / f"{saved_count:03d}_{image_name}.jpg"
        if not cv2.imwrite(str(output_path), combined):
            raise RuntimeError(f"Failed to write augmentation preview: {output_path}")
        print(f"[DONE] saved {output_path}")
        saved_count += 1

    print(f"[DONE] saved {saved_count} augmentation previews to {output_dir}")


if __name__ == "__main__":
    main()
