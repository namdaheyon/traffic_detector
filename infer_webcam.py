import argparse
import time
from pathlib import Path

import cv2
import torch

from infer import build_model, load_checkpoint, load_config, read_classes, run_inference_on_image
from src.utils.box_ops import box_iou
from src.utils.config import ImageSize, format_image_size, image_size_hw, parse_image_size
from src.utils.visualize import draw_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real-time webcam inference.")
    parser.add_argument("--config", default="configs/traffic_sign_resnet18_cpu.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--camera-index", type=int, default=4)
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--nms-iou-threshold", type=float, default=None)
    parser.add_argument(
        "--smoothing-alpha",
        type=float,
        default=None,
        help="EMA weight for previous boxes. 0 disables smoothing.",
    )
    parser.add_argument(
        "--smoothing-iou-threshold",
        type=float,
        default=None,
        help="Minimum IoU needed to match boxes between webcam frames.",
    )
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


def resolve_threshold(value: float | None, config: dict, key: str, default: float) -> float:
    if value is not None:
        return float(value)
    return float(config.get(key, default))


def open_camera(camera_index: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not open webcam with camera index {camera_index}. "
            "Check that the camera is connected and not being used by another app."
        )
    return capture


def configure_camera(capture: cv2.VideoCapture, image_size: ImageSize) -> tuple[int, int]:
    image_height, image_width = image_size_hw(image_size)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(image_width))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(image_height))

    actual_width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    actual_height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    return actual_height, actual_width


def draw_fps(image_bgr, fps: float) -> None:
    text = f"FPS: {fps:.1f}"
    origin = (12, 30)
    cv2.putText(
        image_bgr,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        image_bgr,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def smooth_detections(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    previous: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    alpha: float,
    iou_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if alpha <= 0.0 or previous is None or boxes.numel() == 0:
        return boxes, labels, scores

    previous_boxes, previous_labels, _ = previous
    if previous_boxes.numel() == 0:
        return boxes, labels, scores

    smoothed_boxes = boxes.clone()
    for index, label in enumerate(labels):
        same_label_indices = torch.where(previous_labels == label)[0]
        if same_label_indices.numel() == 0:
            continue

        ious = box_iou(boxes[index : index + 1], previous_boxes[same_label_indices]).squeeze(0)
        best_iou, best_position = ious.max(dim=0)
        if float(best_iou.detach().cpu()) < iou_threshold:
            continue

        previous_index = same_label_indices[best_position]
        smoothed_boxes[index] = alpha * previous_boxes[previous_index] + (1.0 - alpha) * boxes[index]

    return smoothed_boxes, labels, scores


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    score_threshold = resolve_threshold(
        args.score_threshold,
        config,
        key="score_threshold",
        default=0.4,
    )
    nms_iou_threshold = resolve_threshold(
        args.nms_iou_threshold,
        config,
        key="nms_iou_threshold",
        default=0.5,
    )
    class_agnostic_nms = (
        bool(config.get("class_agnostic_nms", False))
        if args.class_agnostic_nms is None
        else bool(args.class_agnostic_nms)
    )
    smoothing_alpha = (
        float(config.get("webcam_smoothing_alpha", 0.0))
        if args.smoothing_alpha is None
        else float(args.smoothing_alpha)
    )
    smoothing_iou_threshold = (
        float(config.get("webcam_smoothing_iou_threshold", 0.3))
        if args.smoothing_iou_threshold is None
        else float(args.smoothing_iou_threshold)
    )
    if not 0.0 <= smoothing_alpha < 1.0:
        raise ValueError("--smoothing-alpha must be in [0.0, 1.0).")
    if not 0.0 <= smoothing_iou_threshold <= 1.0:
        raise ValueError("--smoothing-iou-threshold must be in [0.0, 1.0].")

    class_names = read_classes(config.get("class_file", "data/classes.txt"))
    model = build_model(config).to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()

    image_size = parse_image_size(config["image_size"])
    try:
        capture = open_camera(args.camera_index)
    except RuntimeError as error:
        print(f"[ERROR] {error}")
        raise SystemExit(1)
    actual_camera_size = configure_camera(capture, image_size)
    window_name = "Traffic Sign Detector"
    print(
        "[INFO] webcam inference started "
        f"(camera_index={args.camera_index}, image_size={format_image_size(image_size)}, "
        f"camera_size={format_image_size(actual_camera_size)}, "
        f"score_threshold={score_threshold}, nms_iou_threshold={nms_iou_threshold}, "
        f"class_agnostic_nms={class_agnostic_nms}, smoothing_alpha={smoothing_alpha})"
    )
    if actual_camera_size != image_size:
        print(
            "[WARN] webcam did not use the requested model aspect ratio. "
            "The frame is still resized for inference, but the display may look different."
        )
    print("[INFO] press q to quit")

    fps = 0.0
    last_report_time = time.perf_counter()
    previous_detections: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    try:
        while True:
            loop_start = time.perf_counter()
            ok, frame_bgr = capture.read()
            if not ok:
                print("[WARN] Could not read a frame from the webcam. Stopping.")
                break

            boxes, labels, scores = run_inference_on_image(
                model=model,
                image_bgr=frame_bgr,
                image_size=image_size,
                score_threshold=score_threshold,
                nms_iou_threshold=nms_iou_threshold,
                device=device,
                class_agnostic_nms=class_agnostic_nms,
            )
            boxes, labels, scores = smooth_detections(
                boxes=boxes,
                labels=labels,
                scores=scores,
                previous=previous_detections,
                alpha=smoothing_alpha,
                iou_threshold=smoothing_iou_threshold,
            )
            previous_detections = (
                boxes.detach(),
                labels.detach(),
                scores.detach(),
            )

            display_bgr = draw_detections(frame_bgr, boxes, labels, scores, class_names)

            elapsed = time.perf_counter() - loop_start
            instant_fps = 1.0 / elapsed if elapsed > 0 else 0.0
            fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)
            draw_fps(display_bgr, fps)

            now = time.perf_counter()
            if now - last_report_time >= 1.0:
                print(f"[INFO] FPS: {fps:.1f}, detections: {len(boxes)}")
                last_report_time = now

            cv2.imshow(window_name, display_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        print("[INFO] webcam inference stopped")


if __name__ == "__main__":
    main()
