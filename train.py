import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets.augmentations import build_train_augmentation
from src.datasets.detection_dataset import TrafficSignDetectionDataset, detection_collate_fn
from src.losses.detection_loss import DetectionLoss
from src.models.anchors import DEFAULT_ANCHOR_SIZES
from src.models.detector import TrafficSignDetector
from src.utils.config import format_image_size, parse_image_size
from src.utils.progress import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the traffic sign detector.")
    parser.add_argument("--config", default="configs/traffic_sign_resnet18_cpu.yaml")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--use-augmentation",
        dest="use_augmentation",
        action="store_true",
        default=None,
        help="Enable train-time data augmentation regardless of config.",
    )
    group.add_argument(
        "--no-augmentation",
        dest="use_augmentation",
        action="store_false",
        help="Disable train-time data augmentation regardless of config.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def move_targets_to_device(
    targets: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    moved_targets = []
    for target in targets:
        moved_targets.append(
            {
                "boxes": target["boxes"].to(device),
                "labels": target["labels"].to(device),
            }
        )
    return moved_targets


def build_model(config: dict) -> TrafficSignDetector:
    return TrafficSignDetector(
        image_size=parse_image_size(config["image_size"]),
        num_classes=int(config["num_classes"]),
        anchor_sizes=config.get("anchor_sizes", DEFAULT_ANCHOR_SIZES),
        feature_layer=config.get("feature_layer", "layer3"),
        backbone_name=config.get("backbone", "resnet18"),
        pretrained=bool(config.get("pretrained", False)),
        head_dropout_prob=float(config.get("head_dropout_prob", 0.0)),
    )


def save_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    config: dict,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
            "config": config,
        },
        checkpoint_path,
    )


def batch_confidence(outputs: dict[str, torch.Tensor]) -> float:
    objectness_scores = outputs["objectness"].squeeze(-1).sigmoid()
    class_scores = outputs["class_logits"].softmax(dim=-1).amax(dim=-1)
    scores = objectness_scores * class_scores
    per_image_best_scores = scores.detach().amax(dim=1)
    return float(per_image_best_scores.mean().cpu())


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    loss_fn: DetectionLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> float:
    model.train()
    running_loss = 0.0
    progress = tqdm(dataloader, desc=f"epoch {epoch}")

    for images, targets in progress:
        images = images.to(device)
        targets = move_targets_to_device(targets, device)

        outputs = model(images)
        losses = loss_fn(outputs, targets)
        loss = losses["loss"]
        confidence = batch_confidence(outputs)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        running_loss += float(loss.detach().cpu())
        progress.set_postfix(
            loss=f"{float(loss.detach().cpu()):.4f}",
            obj=f"{float(losses['objectness_loss'].detach().cpu()):.4f}",
            cls=f"{float(losses['classification_loss'].detach().cpu()):.4f}",
            box=f"{float(losses['bbox_loss'].detach().cpu()):.4f}",
            conf=f"{confidence:.3f}",
        )

    return running_loss / max(1, len(dataloader))


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    dataloader: DataLoader,
    loss_fn: DetectionLoss,
    device: torch.device,
) -> float:
    if len(dataloader.dataset) == 0:
        return 0.0

    model.eval()
    running_loss = 0.0
    for images, targets in tqdm(dataloader, desc="val"):
        images = images.to(device)
        targets = move_targets_to_device(targets, device)
        outputs = model(images)
        losses = loss_fn(outputs, targets)
        running_loss += float(losses["loss"].detach().cpu())
    return running_loss / max(1, len(dataloader))


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")
    image_size = parse_image_size(config["image_size"])
    print(f"[INFO] image_size: {format_image_size(image_size)}")

    use_augmentation = (
        bool(config.get("use_augmentation", False))
        if args.use_augmentation is None
        else bool(args.use_augmentation)
    )
    train_transform = (
        build_train_augmentation(config.get("augmentation", {})) if use_augmentation else None
    )
    print(f"[INFO] train augmentation: {'enabled' if use_augmentation else 'disabled'}")
    print("[INFO] val/test augmentation: disabled")

    train_dataset = TrafficSignDetectionDataset(
        image_dir=config["train_image_dir"],
        label_dir=config["train_label_dir"],
        image_size=image_size,
        transform=train_transform,
    )
    val_dataset = TrafficSignDetectionDataset(
        image_dir=config["val_image_dir"],
        label_dir=config["val_label_dir"],
        image_size=image_size,
        transform=None,
    )

    if len(train_dataset) == 0:
        raise RuntimeError(
            f"No training images found in {config['train_image_dir']}. "
            "Prepare data before running training."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
        collate_fn=detection_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
        collate_fn=detection_collate_fn,
    )

    model = build_model(config).to(device)
    loss_fn = DetectionLoss(
        pos_iou_threshold=float(config.get("pos_iou_threshold", 0.5)),
        neg_iou_threshold=float(config.get("neg_iou_threshold", 0.4)),
        objectness_loss_weight=float(config.get("objectness_loss_weight", 1.0)),
        classification_loss_weight=float(config.get("classification_loss_weight", 1.0)),
        bbox_loss_weight=float(config.get("bbox_loss_weight", 1.0)),
    )
    print(
        "[INFO] loss weights: "
        f"objectness={loss_fn.objectness_loss_weight} "
        f"classification={loss_fn.classification_loss_weight} "
        f"bbox={loss_fn.bbox_loss_weight}"
    )
    learning_rate = float(config["learning_rate"])
    weight_decay = float(config.get("weight_decay", 0.0))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    print(f"[INFO] optimizer: AdamW lr={learning_rate} weight_decay={weight_decay}")

    checkpoint_dir = Path(config.get("checkpoint_dir", "checkpoints"))
    output_dir = Path(config.get("output_dir", "runs/train"))
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    early_stopping_patience = int(config.get("early_stopping_patience", 0))
    early_stopping_min_delta = float(config.get("early_stopping_min_delta", 0.0))
    if early_stopping_patience > 0:
        print(
            "[INFO] early stopping: "
            f"patience={early_stopping_patience} min_delta={early_stopping_min_delta}"
        )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, int(config["epochs"]) + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device, epoch)
        val_loss = evaluate_loss(model, val_loader, loss_fn, device) if len(val_dataset) > 0 else 0.0
        print(f"[EPOCH {epoch}] train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        save_checkpoint(
            checkpoint_path=checkpoint_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            loss=val_loss if len(val_dataset) > 0 else train_loss,
            config=config,
        )

        metric_loss = val_loss if len(val_dataset) > 0 else train_loss
        if metric_loss < best_val_loss - early_stopping_min_delta:
            best_val_loss = metric_loss
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path=checkpoint_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                loss=metric_loss,
                config=config,
            )
        else:
            epochs_without_improvement += 1
            if early_stopping_patience > 0:
                print(
                    "[INFO] no improvement: "
                    f"{epochs_without_improvement}/{early_stopping_patience}"
                )

        if (
            early_stopping_patience > 0
            and epochs_without_improvement >= early_stopping_patience
        ):
            print(
                f"[EARLY STOP] Stopping at epoch {epoch}. "
                f"Best loss: {best_val_loss:.4f}"
            )
            break

    print(f"[DONE] Training complete. Best loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
