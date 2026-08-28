import argparse
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.utils.progress import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split paired image/YOLO-label files into train/val/test."
    )
    parser.add_argument("--image-dir", default="data/images/all")
    parser.add_argument("--label-dir", default="data/labels/all")
    parser.add_argument("--output-image-root", default="data/images")
    parser.add_argument("--output-label-root", default="data/labels")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-by-prefix",
        action="store_true",
        help="Keep frames from the same source video in one split.",
    )
    parser.add_argument(
        "--prefix-parts",
        type=int,
        default=0,
        help="When grouping, use the first N underscore-separated tokens if > 0.",
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move files instead of copying them.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    ratios = [train_ratio, val_ratio, test_ratio]
    if any(value < 0 for value in ratios):
        raise ValueError("Split ratios must be non-negative.")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")


def iter_image_label_pairs(image_dir: Path, label_dir: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            print(f"[WARN] Skipping image without label: {image_path}")
            continue
        pairs.append((image_path, label_path))
    return pairs


def get_group_key(image_path: Path, group_by_prefix: bool, prefix_parts: int) -> str:
    if not group_by_prefix:
        return image_path.stem

    match = re.match(r"(.+)_frame_\d+$", image_path.stem)
    if match:
        return match.group(1)

    if prefix_parts > 0:
        parts = image_path.stem.split("_")
        return "_".join(parts[:prefix_parts])

    return image_path.stem


def assign_splits(
    pairs: list[tuple[Path, Path]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    group_by_prefix: bool,
    prefix_parts: int,
) -> dict[str, list[tuple[Path, Path]]]:
    grouped: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for image_path, label_path in pairs:
        group_key = get_group_key(image_path, group_by_prefix, prefix_parts)
        grouped[group_key].append((image_path, label_path))

    group_items = list(grouped.items())
    rng = random.Random(seed)
    rng.shuffle(group_items)

    total_groups = len(group_items)
    train_end = int(total_groups * train_ratio)
    val_end = train_end + int(total_groups * val_ratio)

    split_groups = {
        "train": group_items[:train_end],
        "val": group_items[train_end:val_end],
        "test": group_items[val_end:],
    }

    splits: dict[str, list[tuple[Path, Path]]] = {"train": [], "val": [], "test": []}
    for split_name, items in split_groups.items():
        for _, group_pairs in items:
            splits[split_name].extend(group_pairs)
    return splits


def transfer_file(source: Path, destination: Path, move: bool, overwrite: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not overwrite:
            return
        destination.unlink()

    if move:
        shutil.move(str(source), str(destination))
    else:
        shutil.copy2(source, destination)


def write_split(
    split_name: str,
    pairs: list[tuple[Path, Path]],
    output_image_root: Path,
    output_label_root: Path,
    move: bool,
    overwrite: bool,
) -> int:
    for image_path, label_path in tqdm(pairs, desc=f"write-{split_name}"):
        image_destination = output_image_root / split_name / image_path.name
        label_destination = output_label_root / split_name / label_path.name
        transfer_file(image_path, image_destination, move=move, overwrite=overwrite)
        transfer_file(label_path, label_destination, move=move, overwrite=overwrite)
    return len(pairs)


def main() -> None:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    image_dir = Path(args.image_dir)
    label_dir = Path(args.label_dir)
    output_image_root = Path(args.output_image_root)
    output_label_root = Path(args.output_label_root)

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory does not exist: {label_dir}")

    pairs = iter_image_label_pairs(image_dir, label_dir)
    if not pairs:
        print("[INFO] No paired image/label files found.")
        return

    splits = assign_splits(
        pairs=pairs,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        group_by_prefix=args.group_by_prefix,
        prefix_parts=args.prefix_parts,
    )

    counts = {}
    for split_name in ("train", "val", "test"):
        counts[split_name] = write_split(
            split_name=split_name,
            pairs=splits[split_name],
            output_image_root=output_image_root,
            output_label_root=output_label_root,
            move=args.move,
            overwrite=args.overwrite,
        )

    action = "Moved" if args.move else "Copied"
    print(
        f"[DONE] {action} files. "
        f"train={counts['train']}, val={counts['val']}, test={counts['test']}"
    )


if __name__ == "__main__":
    main()
