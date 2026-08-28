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


VIDEO_EXTENSIONS = {".mp4", ".avi"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract frames from class-organized traffic sign videos."
    )
    parser.add_argument("--video-dir", default="data/videos", help="Input video root.")
    parser.add_argument("--output-dir", default="data/raw", help="Output image root.")
    parser.add_argument(
        "--frame-interval",
        type=int,
        default=5,
        help="Save one frame every N frames.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing extracted frames.",
    )
    return parser.parse_args()


def iter_video_files(video_dir: Path) -> list[Path]:
    videos: list[Path] = []
    for class_dir in sorted(p for p in video_dir.iterdir() if p.is_dir()):
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                videos.append(path)
    return videos


def extract_video_frames(
    video_path: Path,
    video_root: Path,
    output_root: Path,
    frame_interval: int,
    overwrite: bool,
) -> int:
    class_name = video_path.parent.name
    class_output_dir = output_root / class_name
    class_output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"[WARN] Could not open video: {video_path}")
        return 0

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    saved_count = 0
    frame_index = 0
    desc = str(video_path.relative_to(video_root))

    with tqdm(total=frame_count if frame_count > 0 else None, desc=desc) as progress:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % frame_interval == 0:
                output_name = f"{video_path.stem}_frame_{frame_index:06d}.jpg"
                output_path = class_output_dir / output_name
                if overwrite or not output_path.exists():
                    if cv2.imwrite(str(output_path), frame):
                        saved_count += 1
                    else:
                        print(f"[WARN] Failed to write frame: {output_path}")

            frame_index += 1
            progress.update(1)

    capture.release()
    return saved_count


def main() -> None:
    args = parse_args()
    video_dir = Path(args.video_dir)
    output_dir = Path(args.output_dir)

    if args.frame_interval <= 0:
        raise ValueError("--frame-interval must be greater than 0")
    if not video_dir.exists():
        raise FileNotFoundError(f"Video directory does not exist: {video_dir}")

    videos = iter_video_files(video_dir)
    if not videos:
        print(f"[INFO] No .mp4 or .avi files found under {video_dir}")
        return

    total_saved = 0
    for video_path in videos:
        total_saved += extract_video_frames(
            video_path=video_path,
            video_root=video_dir,
            output_root=output_dir,
            frame_interval=args.frame_interval,
            overwrite=args.overwrite,
        )

    print(f"[DONE] Processed {len(videos)} videos, saved {total_saved} frames.")


if __name__ == "__main__":
    main()
