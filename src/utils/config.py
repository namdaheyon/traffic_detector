from typing import Any


ImageSize = int | tuple[int, int]


def parse_image_size(value: Any) -> ImageSize:
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("image_size must be positive.")
        return value

    if isinstance(value, str):
        normalized = value.lower().replace(" ", "")
        if "x" in normalized:
            width_text, height_text = normalized.split("x", maxsplit=1)
            width = int(width_text)
            height = int(height_text)
            return _validate_hw(height, width)
        return parse_image_size(int(normalized))

    if isinstance(value, dict):
        if "height" not in value or "width" not in value:
            raise ValueError("image_size dict must contain height and width.")
        return _validate_hw(int(value["height"]), int(value["width"]))

    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError("image_size list/tuple must be [height, width].")
        return _validate_hw(int(value[0]), int(value[1]))

    raise TypeError("image_size must be an int, 'WIDTHxHEIGHT' string, dict, or [height, width].")


def image_size_hw(image_size: ImageSize) -> tuple[int, int]:
    if isinstance(image_size, int):
        return image_size, image_size
    return int(image_size[0]), int(image_size[1])


def format_image_size(image_size: ImageSize) -> str:
    height, width = image_size_hw(image_size)
    return f"{width}x{height}"


def _validate_hw(height: int, width: int) -> tuple[int, int]:
    if height <= 0 or width <= 0:
        raise ValueError("image_size height and width must be positive.")
    return height, width
