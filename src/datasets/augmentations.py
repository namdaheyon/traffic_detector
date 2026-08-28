import cv2


def build_train_augmentation(config: dict | None = None):
    try:
        import albumentations as A
    except ImportError as error:
        raise ImportError(
            "Albumentations is required when use_augmentation is enabled. "
            "Install project dependencies with: pip install -r requirements.txt"
        ) from error

    config = config or {}
    min_visibility = float(config.get("min_visibility", 0.25))
    blur_limit = int(config.get("blur_limit", 3))
    if blur_limit % 2 == 0:
        blur_limit += 1
    blur_limit = max(3, blur_limit)

    return A.Compose(
        [
            A.HorizontalFlip(p=float(config.get("horizontal_flip_prob", 0.5))),
            A.ShiftScaleRotate(
                shift_limit=float(config.get("shift_limit", 0.04)),
                scale_limit=float(config.get("scale_limit", 0.08)),
                rotate_limit=float(config.get("rotate_limit", 8.0)),
                border_mode=cv2.BORDER_CONSTANT,
                p=float(config.get("shift_scale_rotate_prob", 0.5)),
            ),
            A.HueSaturationValue(
                hue_shift_limit=float(config.get("hue_shift_limit", 8.0)),
                sat_shift_limit=float(config.get("sat_shift_limit", 18.0)),
                val_shift_limit=float(config.get("val_shift_limit", 12.0)),
                p=float(config.get("hsv_prob", 0.3)),
            ),
            A.RandomBrightnessContrast(
                brightness_limit=float(config.get("brightness_limit", 0.15)),
                contrast_limit=float(config.get("contrast_limit", 0.15)),
                p=float(config.get("brightness_contrast_prob", 0.4)),
            ),
            A.RandomGamma(
                gamma_limit=_to_pair(config.get("gamma_limit", [80, 125])),
                p=float(config.get("gamma_prob", 0.25)),
            ),
            A.RandomShadow(
                shadow_roi=tuple(config.get("shadow_roi", [0.0, 0.0, 1.0, 1.0])),
                num_shadows_limit=tuple(config.get("num_shadows_limit", [1, 2])),
                shadow_dimension=int(config.get("shadow_dimension", 5)),
                shadow_intensity_range=tuple(
                    config.get("shadow_intensity_range", [0.55, 0.85])
                ),
                p=float(config.get("shadow_prob", 0.2)),
            ),
            A.GaussNoise(
                std_range=tuple(config.get("noise_std_range", [0.01, 0.05])),
                mean_range=tuple(config.get("noise_mean_range", [0.0, 0.0])),
                per_channel=bool(config.get("noise_per_channel", True)),
                p=float(config.get("noise_prob", 0.2)),
            ),
            A.ToGray(
                num_output_channels=3,
                p=float(config.get("grayscale_prob", 0.1)),
            ),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=blur_limit, p=1.0),
                    A.MotionBlur(blur_limit=blur_limit, p=1.0),
                ],
                p=float(config.get("blur_prob", 0.15)),
            ),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["class_labels"],
            min_visibility=min_visibility,
        ),
    )


def _to_pair(value) -> tuple[float, float]:
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError("Expected a pair of values.")
        return float(value[0]), float(value[1])
    value = float(value)
    return value, value
