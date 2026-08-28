import torch
from torch import nn


DEFAULT_ANCHOR_SIZES = [[24, 24], [32, 48], [48, 32], [64, 64], [96, 96]]


class AnchorGenerator(nn.Module):
    def __init__(self, image_size: int | tuple[int, int], anchor_sizes: list[list[float]]):
        super().__init__()
        self.image_size = self._normalize_image_size(image_size)
        sizes = self._validate_anchor_sizes(anchor_sizes)
        self.register_buffer("anchor_sizes", sizes, persistent=False)

    @staticmethod
    def _normalize_image_size(image_size: int | tuple[int, int]) -> tuple[int, int]:
        if isinstance(image_size, int):
            return image_size, image_size
        if len(image_size) != 2:
            raise ValueError("image_size must be an int or (height, width).")
        return int(image_size[0]), int(image_size[1])

    @staticmethod
    def _validate_anchor_sizes(anchor_sizes: list[list[float]]) -> torch.Tensor:
        if not anchor_sizes:
            raise ValueError("anchor_sizes must contain at least one [width, height] pair.")

        normalized = []
        for size in anchor_sizes:
            if len(size) != 2:
                raise ValueError("Each anchor size must be [width, height].")
            width, height = float(size[0]), float(size[1])
            if width <= 0 or height <= 0:
                raise ValueError("Anchor width and height must be positive.")
            normalized.append([width, height])
        return torch.tensor(normalized, dtype=torch.float32)

    @property
    def num_anchors_per_location(self) -> int:
        return int(self.anchor_sizes.shape[0])

    def forward(
        self,
        feature_map_size: tuple[int, int],
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        feature_height, feature_width = int(feature_map_size[0]), int(feature_map_size[1])
        image_height, image_width = self.image_size

        if device is None:
            device = self.anchor_sizes.device

        stride_y = image_height / feature_height
        stride_x = image_width / feature_width

        shifts_y = (torch.arange(feature_height, device=device, dtype=dtype) + 0.5) * stride_y
        shifts_x = (torch.arange(feature_width, device=device, dtype=dtype) + 0.5) * stride_x
        grid_y, grid_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")

        sizes = self.anchor_sizes.to(device=device, dtype=dtype)
        widths = sizes[:, 0]
        heights = sizes[:, 1]

        x_center = grid_x[..., None]
        y_center = grid_y[..., None]
        half_width = widths / 2.0
        half_height = heights / 2.0

        anchors = torch.stack(
            (
                x_center - half_width,
                y_center - half_height,
                x_center + half_width,
                y_center + half_height,
            ),
            dim=-1,
        )
        return anchors.reshape(-1, 4)
