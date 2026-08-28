from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset #내 데이터셋을 모델 학습에 사용 할 수 있는 형태로 만들기 위한 기본 클래스 


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class TrafficSignDetectionDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        label_dir: str,
        image_size: int | tuple[int, int],
        transform=None,
    ):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.image_size = self._normalize_image_size(image_size)
        self.transform = transform #어그멘 테이션을 할지 말지 결정 

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory does not exist: {self.image_dir}")
        if not self.label_dir.exists():
            raise FileNotFoundError(f"Label directory does not exist: {self.label_dir}")

        self.image_paths = sorted(
            path
            for path in self.image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    @staticmethod #클래스 내부의 함수이지만 클래스의 변수를 필요로 하지 않아서 데코레이터를 사용 ,-> 는 리턴 값 암시 
    def _normalize_image_size(image_size: int | tuple[int, int]) -> tuple[int, int]:
        if isinstance(image_size, int):
            return image_size, image_size
        if len(image_size) != 2:
            raise ValueError("image_size must be an int or (height, width).")
        return int(image_size[0]), int(image_size[1])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        image_path = self.image_paths[index]
        label_path = self.label_dir / f"{image_path.stem}.txt" #stem 은 파일 이름에서 확장자를 빼고 가져 오는 것 

        image = Image.open(image_path).convert("RGB")
        resized_height, resized_width = self.image_size
        image = image.resize((resized_width, resized_height), Image.BILINEAR)
        image_array = np.asarray(image, dtype=np.uint8).copy()

        boxes, labels = self._read_yolo_labels(
            label_path=label_path,
            image_width=resized_width,
            image_height=resized_height,
        )

        if self.transform is not None:
            transformed = self.transform(
                image=image_array,
                bboxes=boxes.tolist(),
                class_labels=labels.tolist(),
            )#tolist()텐서를 리스트로 만듦 
            image_array = transformed["image"]
            boxes, labels = self._to_target_tensors(
                boxes=transformed["bboxes"],
                labels=transformed["class_labels"],
                image_width=image_array.shape[1],
                image_height=image_array.shape[0],
            )

        image_array = image_array.astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).contiguous()

        target = {
            "boxes": boxes,
            "labels": labels,
        }
        return image_tensor, target

    @staticmethod
    def _read_yolo_labels(
        label_path: Path,
        image_width: int,
        image_height: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        boxes: list[list[float]] = []
        labels: list[int] = []

        if not label_path.exists():
            return (
                torch.zeros((0, 4), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.long),
            )

        with label_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) != 5:
                    raise ValueError(f"Invalid YOLO label at {label_path}:{line_number}")

                class_id = int(parts[0])
                x_center, y_center, width, height = map(float, parts[1:])

                x1 = (x_center - width / 2.0) * image_width
                y1 = (y_center - height / 2.0) * image_height
                x2 = (x_center + width / 2.0) * image_width
                y2 = (y_center + height / 2.0) * image_height

                x1 = min(max(x1, 0.0), float(image_width))
                y1 = min(max(y1, 0.0), float(image_height))
                x2 = min(max(x2, 0.0), float(image_width))
                y2 = min(max(y2, 0.0), float(image_height))

                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append([x1, y1, x2, y2])
                labels.append(class_id)

        if not boxes:
            return (
                torch.zeros((0, 4), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.long),
            )

        return (
            torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
        )

    @staticmethod
    def _to_target_tensors(
        boxes,
        labels,
        image_width: int,
        image_height: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid_boxes: list[list[float]] = []
        valid_labels: list[int] = []

        for box, label in zip(boxes, labels):
            x1, y1, x2, y2 = map(float, box)
            x1 = min(max(x1, 0.0), float(image_width))
            y1 = min(max(y1, 0.0), float(image_height))
            x2 = min(max(x2, 0.0), float(image_width))
            y2 = min(max(y2, 0.0), float(image_height))

            if x2 <= x1 or y2 <= y1:
                continue

            valid_boxes.append([x1, y1, x2, y2])
            valid_labels.append(int(label))

        if not valid_boxes:
            return (
                torch.zeros((0, 4), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.long),
            )

        return (
            torch.tensor(valid_boxes, dtype=torch.float32),
            torch.tensor(valid_labels, dtype=torch.long),
        )


def detection_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    images, targets = zip(*batch)
    return torch.stack(list(images), dim=0), list(targets)
