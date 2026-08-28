import argparse
from datetime import datetime
from pathlib import Path

import cv2


# Uncomment one SAVE_CLASS line to change the default recording target.
# SAVE_CLASS = "bicycle_only" #자전거 전용
# SAVE_CLASS = "traffic_signal" #신호등
# SAVE_CLASS = "child_zone"#어린이 보호구역
# SAVE_CLASS = "crosswalk" #횡단보도
# SAVE_CLASS = "danger" #위험
SAVE_CLASS = "no_bicycle" #자전거 금지
# SAVE_CLASS = "no_entry" #통행금지
# SAVE_CLASS = "no_pedestrian_crossing" #사람 건너지 마세요 
# SAVE_CLASS = "railroad_crossing" #기찻길
# SAVE_CLASS = "road_work" #공사

DEFAULT_SAVE_ROOT = "data/videos"
DEFAULT_CLASSES_FILE = "data/classes.txt"
DEFAULT_CLASS_NAMES = [
    "child_zone",
    "crosswalk",
    "bicycle_only",
    "traffic_signal",
    "no_pedestrian_crossing",
    "no_entry",
    "no_bicycle",
    "road_work",
    "danger",
    "railroad_crossing",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record class-organized traffic sign videos from a webcam.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python record_video.py\n"
            "  python record_video.py --class-name road_work\n"
            "  python record_video.py --class-name crosswalk --camera-index 1\n"
            "  python record_video.py --class-name no_entry --camera-index 1 "
            "--width 1280 --height 720 --fps 30\n\n"
            "Keys while the preview window is open:\n"
            "  r  start recording\n"
            "  s  start/stop recording\n"
            "  q  quit"
        ),
    )
    parser.add_argument(
        "--class-name",
        default=None,
        help=f"Class folder to save into. Defaults to SAVE_CLASS ({SAVE_CLASS}).",
    )
    parser.add_argument(
        "--save-root",
        default=DEFAULT_SAVE_ROOT,
        help="Root directory for class video folders.",
    )
    parser.add_argument(
        "--classes-file",
        default=DEFAULT_CLASSES_FILE,
        help="Class list used as a fallback for validation.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=4,
        help="OpenCV camera index. External webcams are often 1 or 2.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested capture width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested capture height.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Requested capture FPS and output video FPS.",
    )
    return parser.parse_args()


def read_classes_file(classes_file: Path) -> list[str]:
    if not classes_file.is_file():
        return []

    class_names: list[str] = []
    for line in classes_file.read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if not name:
            continue
        parts = name.split()
        if len(parts) >= 2 and parts[0].isdigit():
            name = parts[1]
        class_names.append(name)
    return class_names


def discover_valid_classes(save_root: Path, classes_file: Path) -> list[str]:
    class_names: list[str] = []

    if save_root.is_dir():
        class_names.extend(sorted(path.name for path in save_root.iterdir() if path.is_dir()))

    class_names.extend(read_classes_file(classes_file))

    if not class_names:
        class_names.extend(DEFAULT_CLASS_NAMES)

    unique_class_names: list[str] = []
    seen = set()
    for name in class_names:
        if name not in seen:
            unique_class_names.append(name)
            seen.add(name)
    return unique_class_names


def validate_class_name(class_name: str, valid_classes: list[str]) -> None:
    if class_name in valid_classes:
        return

    print(f"[ERROR] Unknown class name: {class_name}")
    print("[INFO] Available classes:")
    for name in valid_classes:
        print(f"  - {name}")
    raise SystemExit(1)


def open_camera(camera_index: int, width: int, height: int, fps: float) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not open webcam with camera index {camera_index}. "
            "Check that the camera is connected and not being used by another app."
        )

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    return capture


def make_output_path(output_dir: Path, class_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"{class_name}_{timestamp}.mp4"
    if not output_path.exists():
        return output_path

    for index in range(1, 1000):
        candidate = output_dir / f"{class_name}_{timestamp}_{index:03d}.mp4"
        if not candidate.exists():
            return candidate

    raise RuntimeError(f"Could not create a unique filename in {output_dir}")


def create_writer(output_path: Path, fps: float, frame_size: tuple[int, int]) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not open VideoWriter for: {output_path}")
    return writer


def draw_status(frame, recording: bool, output_path: Path | None) -> None:
    if recording:
        cv2.putText(
            frame,
            "REC",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 0),
            5,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "REC",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
            cv2.LINE_AA,
        )
        if output_path is not None:
            cv2.putText(
                frame,
                output_path.name,
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )


def print_capture_settings(
    capture: cv2.VideoCapture,
    requested_width: int,
    requested_height: int,
    requested_fps: float,
) -> None:
    actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = capture.get(cv2.CAP_PROP_FPS)
    print(
        "[INFO] requested capture settings: "
        f"width={requested_width}, height={requested_height}, fps={requested_fps:g}"
    )
    print(
        "[INFO] applied capture settings: "
        f"width={actual_width}, height={actual_height}, fps={actual_fps:.2f}"
    )


def main() -> None:
    args = parse_args()

    if args.width <= 0:
        raise ValueError("--width must be greater than 0")
    if args.height <= 0:
        raise ValueError("--height must be greater than 0")
    if args.fps <= 0:
        raise ValueError("--fps must be greater than 0")

    save_root = Path(args.save_root)
    classes_file = Path(args.classes_file)
    class_name = args.class_name or SAVE_CLASS
    valid_classes = discover_valid_classes(save_root, classes_file)
    validate_class_name(class_name, valid_classes)

    output_dir = save_root / class_name
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        capture = open_camera(
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
    except RuntimeError as error:
        print(f"[ERROR] {error}")
        raise SystemExit(1)

    print(f"[INFO] camera_index: {args.camera_index}")
    print(f"[INFO] save_root: {save_root}")
    print(f"[INFO] selected class: {class_name}")
    print(f"[INFO] output directory: {output_dir}")
    print_capture_settings(capture, args.width, args.height, args.fps)
    print("[INFO] controls: r=start recording, s=start/stop recording, q=quit")

    window_name = "Record Traffic Sign Video"
    writer: cv2.VideoWriter | None = None
    output_path: Path | None = None
    writer_size: tuple[int, int] | None = None
    recording = False

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("[WARN] Could not read a frame from the webcam. Stopping.")
                break

            frame_height, frame_width = frame.shape[:2]
            if recording and writer is not None and writer_size is not None:
                if writer_size == (frame_width, frame_height):
                    writer.write(frame)
                else:
                    writer.write(cv2.resize(frame, writer_size))

            display_frame = frame.copy()
            draw_status(display_frame, recording, output_path)
            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("r"), ord("s")) and not recording:
                output_path = make_output_path(output_dir, class_name)
                writer_size = (frame_width, frame_height)
                try:
                    writer = create_writer(output_path, args.fps, writer_size)
                except RuntimeError as error:
                    print(f"[ERROR] {error}")
                    writer = None
                    output_path = None
                    writer_size = None
                    continue

                recording = True
                print(f"[INFO] recording started: {output_path}")
                print(
                    "[INFO] output video settings: "
                    f"width={writer_size[0]}, height={writer_size[1]}, fps={args.fps:g}"
                )

            elif key == ord("r"):
                print("[INFO] Already recording.")

            elif key == ord("s"):
                if writer is not None:
                    writer.release()
                print(f"[DONE] recording saved: {output_path}")
                writer = None
                output_path = None
                writer_size = None
                recording = False

            elif key == ord("q"):
                if recording and writer is not None:
                    writer.release()
                    print(f"[DONE] recording saved: {output_path}")
                break

    finally:
        if writer is not None:
            writer.release()
        capture.release()
        cv2.destroyAllWindows()
        print("[INFO] recorder stopped")


if __name__ == "__main__":
    main()
