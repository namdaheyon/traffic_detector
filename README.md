# Traffic Sign Detector

PyTorch-based traffic sign detection project for a small custom dataset.
The detector is an anchor-based PyTorch model with a ResNet18 backbone, an
objectness head, a classification head, and a bbox regression head.

## Current Scope

- Class list and CPU/GPU config files
- Video frame extraction and HSV + contour based automatic bbox labeling
- YOLO label visualization and train/val/test dataset splitting
- ResNet18 anchor-based detector training and inference

Segmentation, oriented boxes, contour post-processing, and pretrained weights
are intentionally not used.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` does not force CUDA-specific packages, so it can be used on
CPU-only Ubuntu 22.04 machines.

## Data Layout

Put videos into class folders:

```text
data/videos/child_zone/
data/videos/crosswalk/
data/videos/bicycle_only/
data/videos/traffic_signal/
data/videos/no_pedestrian_crossing/
data/videos/no_entry/
data/videos/no_bicycle/
data/videos/road_work/
data/videos/danger/
data/videos/railroad_crossing/
```

Class IDs are defined by line order in `data/classes.txt` and should not be
renumbered:

```text
0 child_zone
1 crosswalk
2 bicycle_only
3 traffic_signal
4 no_pedestrian_crossing
5 no_entry
6 no_bicycle
7 road_work
8 danger
9 railroad_crossing
```

## Extract Frames

```bash
python src/tools/extract_frames.py \
  --video-dir data/videos \
  --output-dir data/raw \
  --frame-interval 5
```

Use `--overwrite` if existing frame images should be replaced.

## Auto Label With HSV

This copies raw images into `data/images/all` and writes YOLO labels to
`data/labels/all`.

```bash
python src/tools/auto_label_hsv.py \
  --raw-dir data/raw \
  --image-output-dir data/images/all \
  --label-output-dir data/labels/all \
  --class-file data/classes.txt \
  --min-area 500
```

Images without a detected red, blue, or yellow contour are logged and should be
checked manually.

## Check Labels

```bash
python src/tools/check_labels.py \
  --image-dir data/images/all \
  --label-dir data/labels/all \
  --class-file data/classes.txt \
  --output-dir runs/check_labels
```

Open images in `runs/check_labels` to verify that boxes cover the signs.

## Split Dataset

Default behavior copies files and keeps the originals in `data/images/all` and
`data/labels/all`.

```bash
python src/tools/split_dataset.py \
  --image-dir data/images/all \
  --label-dir data/labels/all \
  --output-image-root data/images \
  --output-label-root data/labels \
  --train-ratio 0.8 \
  --val-ratio 0.1 \
  --test-ratio 0.1 \
  --seed 42
```

To avoid placing frames from the same source video into different splits, use:

```bash
python src/tools/split_dataset.py \
  --image-dir data/images/all \
  --label-dir data/labels/all \
  --output-image-root data/images \
  --output-label-root data/labels \
  --group-by-prefix \
  --seed 42
```

Use `--move` only when the staged files should be moved instead of copied.

## Train

CPU:

```bash
python train.py --config configs/traffic_sign_resnet18_cpu.yaml
```

GPU:

```bash
python train.py --config configs/traffic_sign_resnet18_gpu.yaml
```

The training script automatically selects CUDA when available and otherwise
runs on CPU. ResNet18 is created with `weights=None`; no pretrained checkpoint
is downloaded or used.

Train-time data augmentation is enabled by `use_augmentation: true` in the
config and is applied only to the training dataset. Validation and test samples
are not augmented. Override the config from the command line when needed:

```bash
python train.py \
  --config configs/traffic_sign_resnet18_cpu.yaml \
  --no-augmentation
```

To visually check that augmented boxes still match the transformed image:

```bash
python src/tools/check_augmentations.py \
  --config configs/traffic_sign_resnet18_cpu.yaml \
  --output-dir runs/check_augmentations \
  --num-samples 8
```

## Webcam Inference

Use `infer_webcam.py` for real-time demos. It opens the default webcam, runs
the detector on each frame, draws bbox, class name, score, and FPS, and exits
when `q` is pressed.

```bash
python infer_webcam.py \
  --config configs/traffic_sign_resnet18_cpu.yaml \
  --checkpoint checkpoints/best.pt \
  --camera-index 0
```

Optional thresholds can be overridden from the command line:

```bash
python infer_webcam.py \
  --config configs/traffic_sign_resnet18_cpu.yaml \
  --checkpoint checkpoints/best.pt \
  --camera-index 0 \
  --score-threshold 0.4 \
  --nms-iou-threshold 0.5
```

## Image Debug Inference

`infer.py` remains available for debugging a single image or an image folder.

Single image:

```bash
python infer.py \
  --config configs/traffic_sign_resnet18_cpu.yaml \
  --checkpoint checkpoints/best.pt \
  --image sample.jpg \
  --output-dir runs/inference
```

Image folder:

```bash
python infer.py \
  --config configs/traffic_sign_resnet18_cpu.yaml \
  --checkpoint checkpoints/best.pt \
  --image-dir data/images/test \
  --output-dir runs/inference
```

## Shape Test

```bash
python3 tests/test_shapes.py
```

This runs a small CPU forward/loss check without requiring a real dataset.
