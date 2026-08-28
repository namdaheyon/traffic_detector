# AGENTS.md

# Project: Traffic Sign Detector

이 프로젝트는 어린이용 도로 교통 표지판을 대상으로 하는 PyTorch 기반 객체 검출 프로젝트이다.

목표는 직접 구현한 anchor-based detector를 사용하여 이미지 또는 영상 프레임에서 교통 표지판의 위치와 클래스를 검출하는 것이다.

이 프로젝트는 Ubuntu 22.04 CPU-only 노트북과 GPU 환경 모두에서 실행될 수 있어야 한다. 로컬 노트북에서는 코드 작성, 데이터 전처리, 프레임 추출, 자동 라벨링, 라벨 확인, 작은 샘플 forward/loss 테스트를 수행한다. GPU 환경에서는 실제 학습을 수행할 수 있어야 한다.

## 핵심 목표

최종 모델 구조는 다음과 같다.

* ResNet18 backbone
* Anchor-based detection head
* Objectness head
* Classification head
* Bbox regression head

각 anchor마다 다음 3가지를 예측한다.

1. objectness: 이 anchor에 물체가 있는가
2. classification: 있다면 어떤 표지판 클래스인가
3. bbox regression: anchor box를 GT bbox에 맞추기 위한 offset

즉, 이 프로젝트는 classification과 bounding box detection을 모두 포함한다.

## 현재 구현 범위

처음에는 다음만 구현한다.

* 일반 axis-aligned bounding box detection
* class classification
* score filtering
* NMS
* 영상에서 프레임 추출
* HSV + contour 기반 자동 bbox 라벨링
* YOLO bbox 형식 라벨 사용
* CPU/GPU 자동 선택
* CPU용 config와 GPU용 config 분리

처음에는 다음은 구현하지 않는다.

* segmentation
* oriented bounding box
* contour.py 기반 표지판 모양 테두리 후처리
* mask prediction
* polygon prediction
* 외부 pretrained weight 사용

표지판 모양에 맞는 외곽선 검출은 나중에 필요할 때 추가한다.

## 검출 대상 클래스

`data/classes.txt` 기준으로 다음 10개 클래스를 사용한다.

0. child_zone
1. crosswalk
2. bicycle_only
3. traffic_signal
4. no_pedestrian_crossing
5. no_entry
6. no_bicycle
7. road_work
8. danger
9. railroad_crossing

## 데이터셋 제작 방식

영상으로 데이터를 수집한다.

영상은 클래스별 폴더에 저장한다.

```text
data/videos/
  child_zone/
  crosswalk/
  bicycle_only/
  traffic_signal/
  no_pedestrian_crossing/
  no_entry/
  no_bicycle/
  road_work/
  danger/
  railroad_crossing/
```

`extract_frames.py`를 사용하여 영상에서 일정 간격으로 프레임 이미지를 추출한다.

추출된 이미지는 클래스별 raw 이미지 폴더에 저장한다.

```text
data/raw/
  child_zone/
  crosswalk/
  bicycle_only/
  traffic_signal/
  no_pedestrian_crossing/
  no_entry/
  no_bicycle/
  road_work/
  danger/
  railroad_crossing/
```

프레임을 매 장마다 저장하지 말고, 기본적으로 5프레임 또는 10프레임마다 저장하도록 한다.

기본값은 다음을 사용한다.

```text
frame_interval = 5
```

같은 영상에서 나온 거의 비슷한 프레임이 train과 val에 동시에 들어가면 안 된다.

가능하면 영상 단위로 train/val/test를 나눈다.

예:

```text
child_zone_001.mp4 → train
child_zone_002.mp4 → train
child_zone_003.mp4 → val
```

## 자동 라벨링 방식

자동 라벨링은 다음 흐름으로 구현한다.

1. `data/raw/클래스명/` 폴더에서 이미지를 읽는다.
2. 폴더명을 기준으로 `class_id`를 결정한다.
3. OpenCV로 이미지를 HSV 색공간으로 변환한다.
4. 빨강, 파랑, 노랑 영역을 thresholding한다.
5. contour를 찾는다.
6. 너무 작은 contour는 제거한다.
7. 가장 적절한 contour의 boundingRect를 구한다.
8. YOLO bbox 형식으로 label txt 파일을 저장한다.
9. 라벨 확인 코드를 통해 bbox가 제대로 생성되었는지 시각화한다.

자동 라벨링 결과는 다음 위치에 저장한다.

```text
data/images/train/
data/images/val/
data/images/test/

data/labels/train/
data/labels/val/
data/labels/test/
```

## 라벨 형식

처음에는 YOLO bbox 형식을 사용한다.

각 이미지에 대응되는 `.txt` 파일은 다음 형식을 가진다.

```text
class_id x_center y_center width height
```

모든 좌표는 이미지 크기에 대해 0~1로 정규화된 값이다.

예시:

```text
0 0.512 0.438 0.210 0.230
```

의미:

* class_id = 0
* bbox 중심 x = 이미지 너비의 51.2%
* bbox 중심 y = 이미지 높이의 43.8%
* bbox 너비 = 이미지 너비의 21.0%
* bbox 높이 = 이미지 높이의 23.0%

## Dataset과 라벨링의 차이

라벨링은 정답 txt 파일을 만드는 과정이다.

Dataset은 이미지와 라벨 txt를 PyTorch 학습 코드에서 읽을 수 있게 만드는 코드이다.

`detection_dataset.py`는 다음 형태를 반환해야 한다.

```text
image: Tensor [3, H, W]

target:
  boxes: Tensor [N, 4], xyxy 형식
  labels: Tensor [N]
```

여기서 N은 한 이미지 안에 있는 객체 개수이다.

`boxes`는 다음 형식을 사용한다.

```text
[x1, y1, x2, y2]
```

## 모델 출력 형태

모델은 다음 3가지를 출력한다.

```text
objectness: [B, num_anchors, 1]
class_logits: [B, num_anchors, num_classes]
bbox_deltas: [B, num_anchors, 4]
```

의미:

* B: batch size
* num_anchors: 전체 anchor 개수
* num_classes: 클래스 개수
* objectness: 각 anchor에 물체가 있는지 없는지
* class_logits: 각 anchor의 클래스 점수
* bbox_deltas: 각 anchor를 수정하기 위한 offset

bbox regression head는 bbox 좌표를 직접 예측하는 것이 아니라 anchor를 수정할 offset을 예측한다.

최종 bbox는 다음 과정으로 얻는다.

```text
anchor + predicted bbox_deltas → decode_boxes() → predicted bbox
```

## ResNet18 사용 규칙

모델 구조는 torchvision의 ResNet18을 사용한다.

단, pretrained weight는 절대 사용하지 않는다.

ResNet18은 반드시 다음 방식으로 생성한다.

```python
resnet18(weights=None)
```

ImageNet pretrained weight, 외부 pretrained checkpoint, 다른 사전학습 가중치는 사용하지 않는다.

이 프로젝트의 데이터셋만으로 처음부터 학습한다.

## CPU/GPU 실행 규칙

이 프로젝트는 CPU-only 환경과 GPU 환경 모두에서 실행 가능해야 한다.

모든 코드는 CUDA가 없어도 동작해야 한다.

`train.py`와 `infer.py`에서는 다음 방식으로 device를 자동 선택한다.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

코드에서 `.cuda()`를 직접 호출하지 않는다.

모델과 tensor는 항상 `.to(device)`를 사용하여 이동한다.

예:

```python
model = model.to(device)
images = images.to(device)
```

CPU 환경에서는 작은 image_size, batch_size, num_workers를 사용할 수 있게 한다.

GPU 환경에서는 config 파일만 바꾸어 더 큰 batch_size와 image_size로 학습할 수 있게 한다.

가능하면 config를 다음처럼 분리한다.

```text
configs/
  traffic_sign_resnet18_cpu.yaml
  traffic_sign_resnet18_gpu.yaml
```

CPU용 기본 설정:

```yaml
image_size: 224
batch_size: 2
num_workers: 0
epochs: 5
pretrained: false
```

GPU용 기본 설정:

```yaml
image_size: 320
batch_size: 16
num_workers: 2
epochs: 100
pretrained: false
```

나중에 GPU 메모리가 부족하면 batch_size를 줄이면 된다.

## Anchor 설정

이 프로젝트에서는 표지판의 실제 bbox 크기와 비율이 촬영 조건에 따라 달라질 수 있다.

따라서 처음부터 표지판이 정사각형에 가깝다고 가정하지 않는다.

초기 anchor는 단순하게 시작하되, 자동 라벨링 또는 수동 라벨링이 끝난 뒤 bbox width, height 통계를 확인하여 조정한다.

처음에는 anchor size를 1~3개 정도만 사용한다.

초기 실험용 설정:

```text
input_size = 320
feature_stride = 16
feature_map = 20 x 20
anchor_sizes = [[80, 80]]
```

다만 이 값은 고정값이 아니라 초기 실험용 값이다.

라벨링된 bbox 통계를 확인한 뒤 필요하면 다음처럼 수정할 수 있어야 한다.

```text
anchor_sizes = [[60, 80], [80, 100], [100, 120]]
```

anchor size는 config에서 width, height를 직접 지정하는 방식으로 구현한다.

aspect ratio를 별도 계산으로 강제하지 않는다.

표지판이 반드시 정사각형이라고 가정하지 않는다.

anchor는 표지판이 나올 위치를 제한하는 장치가 아니다.

anchor는 feature map의 모든 grid 위치에 반복해서 배치되는 기준 박스이다.

따라서 표지판 위치가 이미지 어디든 자유롭게 나와도 anchor-based detection은 사용할 수 있다.

이 프로젝트에서는 복잡한 anchor 설계보다, 적은 수의 anchor로 시작하고 데이터 통계를 보며 조정하는 방식을 사용한다.

## bbox 관련 함수

`src/utils/box_ops.py`에는 다음 함수를 구현한다.

* `xywh_to_xyxy`
* `xyxy_to_xywh`
* `box_iou`
* `encode_boxes`
* `decode_boxes`
* `clip_boxes`

각 함수의 역할:

### xywh_to_xyxy

YOLO 형식 또는 중심점 형식의 bbox를 xyxy 형식으로 변환한다.

```text
[x_center, y_center, width, height]
→
[x1, y1, x2, y2]
```

### xyxy_to_xywh

xyxy 형식을 중심점 형식으로 변환한다.

```text
[x1, y1, x2, y2]
→
[x_center, y_center, width, height]
```

### box_iou

두 bbox 집합 사이의 IoU를 계산한다.

IoU는 다음 의미이다.

```text
IoU = 겹친 면적 / 합쳐진 전체 면적
```

### encode_boxes

학습 중에 anchor와 GT bbox를 비교하여 정답 bbox offset을 만든다.

```text
anchor + GT bbox → target bbox_deltas
```

### decode_boxes

추론 중에 anchor와 모델이 예측한 offset을 이용하여 최종 bbox를 만든다.

```text
anchor + predicted bbox_deltas → predicted bbox
```

### clip_boxes

bbox가 이미지 밖으로 나가지 않도록 좌표를 이미지 범위 안으로 제한한다.

## Loss 구성

`src/losses/detection_loss.py`에서는 anchor와 GT bbox를 IoU로 matching하고 loss를 계산한다.

기본 matching 기준:

```text
IoU >= 0.5 → positive anchor
IoU < 0.4 → negative anchor
0.4 <= IoU < 0.5 → ignore anchor
```

loss는 다음 3개를 사용한다.

```text
objectness loss: BCEWithLogitsLoss
classification loss: CrossEntropyLoss
bbox regression loss: SmoothL1Loss
```

적용 대상:

```text
positive anchor:
  objectness loss 사용
  classification loss 사용
  bbox regression loss 사용

negative anchor:
  objectness loss만 사용

ignore anchor:
  모든 loss에서 제외
```

objectness는 물체 있음/없음의 이진 분류이므로 BCEWithLogitsLoss를 사용한다.

classification은 여러 클래스 중 하나를 고르는 문제이므로 CrossEntropyLoss를 사용한다.

bbox regression은 연속값 offset을 맞히는 문제이므로 SmoothL1Loss를 사용한다.

## 추론 후처리

추론 과정은 다음 순서를 따른다.

1. 모델이 objectness, class_logits, bbox_deltas를 출력한다.
2. bbox_deltas를 decode하여 predicted boxes를 만든다.
3. objectness score와 class probability를 이용해 최종 score를 계산한다.
4. score threshold보다 낮은 박스를 제거한다.
5. NMS로 겹치는 박스를 제거한다.
6. 최종 bbox와 class name을 이미지에 표시한다.

기본 threshold:

```text
score_threshold = 0.4
nms_iou_threshold = 0.5
```

## 추천 디렉토리 구조

```text
traffic_sign_detector/
│
├── AGENTS.md
├── README.md
├── requirements.txt
├── train.py
├── infer.py
├── eval.py
│
├── configs/
│   ├── traffic_sign_resnet18_cpu.yaml
│   └── traffic_sign_resnet18_gpu.yaml
│
├── data/
│   ├── classes.txt
│   │
│   ├── videos/
│   │   ├── child_zone/
│   │   ├── crosswalk/
│   │   ├── bicycle_only/
│   │   ├── traffic_signal/
│   │   ├── no_pedestrian_crossing/
│   │   ├── no_entry/
│   │   ├── no_bicycle/
│   │   ├── road_work/
│   │   ├── danger/
│   │   └── railroad_crossing/
│   │
│   ├── raw/
│   │   ├── child_zone/
│   │   ├── crosswalk/
│   │   ├── bicycle_only/
│   │   ├── traffic_signal/
│   │   ├── no_pedestrian_crossing/
│   │   ├── no_entry/
│   │   ├── no_bicycle/
│   │   ├── road_work/
│   │   ├── danger/
│   │   └── railroad_crossing/
│   │
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
│
├── runs/
│   ├── check_labels/
│   ├── train/
│   └── inference/
│
├── checkpoints/
│
├── src/
│   ├── datasets/
│   │   └── detection_dataset.py
│   │
│   ├── models/
│   │   ├── backbone.py
│   │   ├── detector.py
│   │   ├── heads.py
│   │   └── anchors.py
│   │
│   ├── losses/
│   │   └── detection_loss.py
│   │
│   ├── utils/
│   │   ├── box_ops.py
│   │   ├── nms.py
│   │   └── visualize.py
│   │
│   └── tools/
│       ├── extract_frames.py
│       ├── auto_label_hsv.py
│       ├── split_dataset.py
│       └── check_labels.py
```

## 각 파일 역할

### configs/traffic_sign_resnet18_cpu.yaml

CPU 환경용 설정 파일이다.

기본값:

```yaml
image_size: 224
batch_size: 2
num_workers: 0
epochs: 5
pretrained: false
```

### configs/traffic_sign_resnet18_gpu.yaml

GPU 환경용 설정 파일이다.

기본값:

```yaml
image_size: 320
batch_size: 16
num_workers: 2
epochs: 100
pretrained: false
```

### src/tools/extract_frames.py

영상에서 일정 간격으로 프레임을 추출한다.

입력:

```text
data/videos/클래스명/*.mp4
data/videos/클래스명/*.avi
```

출력:

```text
data/raw/클래스명/*.jpg
```

기능:

* 클래스별 video folder 순회
* frame_interval마다 이미지 저장
* 저장 파일명에 원본 영상 이름과 frame index 포함
* 이미 존재하는 파일은 덮어쓰기 여부를 옵션으로 처리

### src/tools/auto_label_hsv.py

클래스별 raw 이미지 폴더를 읽고 HSV + contour 방식으로 bbox를 자동 생성한다.

입력:

```text
data/raw/클래스명/*.jpg
```

출력:

```text
data/images/{train,val,test}/
data/labels/{train,val,test}/
```

기능:

* 폴더명으로 class_id 결정
* HSV thresholding
* contour 검출
* boundingRect 계산
* YOLO bbox txt 저장
* 너무 작은 contour 제거
* 라벨이 없는 이미지는 별도 로그 출력

### src/tools/split_dataset.py

이미지와 라벨을 train/val/test로 나눈다.

가능하면 영상 단위로 분리할 수 있게 설계한다.

### src/tools/check_labels.py

YOLO label txt가 제대로 생성되었는지 시각화한다.

기능:

* 이미지 읽기
* label txt 읽기
* bbox 그리기
* class name 표시
* 결과 이미지를 저장하거나 화면에 표시

### src/datasets/detection_dataset.py

PyTorch Dataset이다.

기능:

* image와 label txt 읽기
* YOLO normalized xywh 라벨을 pixel xyxy 형식으로 변환
* image를 Tensor [3, H, W]로 변환
* target dict 반환

반환 형식:

```python
image, target
```

target:

```python
{
    "boxes": Tensor[N, 4],
    "labels": Tensor[N]
}
```

### src/models/backbone.py

torchvision의 ResNet18을 backbone으로 사용한다.

단, pretrained weight는 사용하지 않는다.

`weights=None`으로 생성한다.

`avgpool`과 `fc`는 사용하지 않는다.

feature map만 출력한다.

처음에는 `layer3` 출력 사용을 기본으로 한다.

### src/models/anchors.py

feature map 크기와 anchor size를 기준으로 anchor box를 생성한다.

anchor size는 config에서 직접 지정한다.

예:

```text
[[80, 80]]
```

또는:

```text
[[60, 80], [80, 100], [100, 120]]
```

표지판이 정사각형이라고 가정하지 않는다.

출력 형식은 xyxy box이다.

### src/models/heads.py

feature map에 붙는 detection head를 구현한다.

출력:

```text
objectness
class_logits
bbox_deltas
```

anchor 수를 A, 클래스 수를 C라고 할 때:

```text
objectness output channel = A
classification output channel = A * C
bbox regression output channel = A * 4
```

### src/models/detector.py

backbone, heads, anchors를 하나로 묶은 전체 detection model이다.

출력 형태:

```text
objectness: [B, num_anchors, 1]
class_logits: [B, num_anchors, num_classes]
bbox_deltas: [B, num_anchors, 4]
anchors: [num_anchors, 4]
```

### src/utils/box_ops.py

bbox 변환, IoU, encode, decode, clipping 함수를 구현한다.

### src/losses/detection_loss.py

anchor와 GT bbox를 matching하고 detection loss를 계산한다.

### src/utils/nms.py

NMS를 구현한다.

가능하면 torchvision.ops.nms를 사용할 수 있게 하되, 직접 구현도 가능하게 둔다.

### src/utils/visualize.py

bbox와 class name을 이미지에 표시하는 시각화 함수를 구현한다.

### train.py

학습 루프를 구현한다.

기능:

* config 읽기
* Dataset/DataLoader 생성
* model 생성
* device 자동 선택
* model과 tensor를 `.to(device)`로 이동
* loss 계산
* optimizer step
* epoch별 loss 출력
* checkpoint 저장

### infer.py

추론 코드를 구현한다.

기능:

* 이미지 또는 폴더 입력
* model checkpoint 로드
* device 자동 선택
* bbox decode
* score filtering
* NMS
* bbox와 class name 시각화
* 결과 저장

### eval.py

나중에 평가 코드를 넣는다.

처음에는 비워두거나 간단한 placeholder로 둔다.

## command line argument 규칙

각 실행 스크립트는 argparse를 사용하여 command line argument를 받을 수 있게 한다.

예:

```bash
python src/tools/extract_frames.py \
  --video-dir data/videos \
  --output-dir data/raw \
  --frame-interval 5
```

```bash
python src/tools/check_labels.py \
  --image-dir data/images/train \
  --label-dir data/labels/train \
  --class-file data/classes.txt \
  --output-dir runs/check_labels
```

```bash
python train.py \
  --config configs/traffic_sign_resnet18_cpu.yaml
```

```bash
python train.py \
  --config configs/traffic_sign_resnet18_gpu.yaml
```

경로를 코드 내부에 하드코딩하지 않는다.

좋지 않은 예:

```python
image_dir = "/home/user/project/data/images/train"
```

좋은 예:

```python
parser.add_argument("--image-dir", default="data/images/train")
```

또는 config 파일에서 경로를 읽는다.

## 코드 작성 규칙

* Python과 PyTorch를 사용한다.
* OpenCV는 영상 프레임 추출, 자동 라벨링, 라벨 확인에 사용한다.
* 모델 구조는 torchvision의 ResNet18을 사용할 수 있다.
* 단, pretrained weight는 사용하지 않는다.
* ResNet18은 `weights=None`으로 생성한다.
* ImageNet 등으로 사전학습된 가중치는 사용하지 않는다.
* CPU와 GPU 환경 모두에서 실행 가능하게 작성한다.
* CUDA가 없어도 모든 코드가 동작해야 한다.
* `.cuda()`를 직접 호출하지 않는다.
* 항상 `torch.device("cuda" if torch.cuda.is_available() else "cpu")`와 `.to(device)`를 사용한다.
* 코드는 함수 단위로 나눈다.
* 너무 긴 파일 하나에 모든 기능을 몰아넣지 않는다.
* 각 스크립트는 command line argument를 받을 수 있게 한다.
* 경로는 코드 안에 고정하지 말고, 가능하면 config 파일 또는 command line argument로 지정한다.
* 중간 결과를 확인할 수 있도록 print 또는 logging을 넣는다.
* 자동 라벨링 결과는 반드시 `check_labels.py`로 확인할 수 있게 한다.
* 데이터 파일을 임의로 삭제하지 않는다.
* 사용자가 요청하지 않는 한 segmentation, OBB, contour 후처리는 구현하지 않는다.
* 가능하면 간단한 shape test를 추가한다.

## 구현 순서

한 번에 전체 detector를 완성하려 하지 말고 다음 순서로 진행한다.

1. 디렉토리 구조 생성
2. `data/classes.txt` 생성
3. CPU/GPU config 파일 생성
4. `requirements.txt` 생성
5. `src/tools/extract_frames.py` 구현
6. `src/tools/auto_label_hsv.py` 구현
7. `src/tools/check_labels.py` 구현
8. `src/tools/split_dataset.py` 구현
9. `src/datasets/detection_dataset.py` 구현
10. `src/models/backbone.py` 구현
11. `src/models/anchors.py` 구현
12. `src/models/heads.py` 구현
13. `src/models/detector.py` 구현
14. `src/utils/box_ops.py` 구현
15. `src/losses/detection_loss.py` 구현
16. `src/utils/nms.py` 구현
17. `src/utils/visualize.py` 구현
18. `train.py` 구현
19. `infer.py` 구현
20. `eval.py` placeholder 구현
