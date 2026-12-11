# IT 응용수학 로보틱스 — 분리수거 인식(YOLO11s-seg) 모델·코드

재활용품(6클래스)을 카메라 사진에서 **분할(segmentation)** 해서 분류하는 모델과, 학습·평가·시연 코드입니다.
클래스 순서(모든 모델 공통): `0 pet, 1 can, 2 glass, 3 paper, 4 other, 5 vinyl`

## 폴더 구조
```
models/   모델 3개. 각 폴더에 best.pt(가중치) + thresholds.json(클래스별 기준값)이 "한 쌍"
  v4b/  mix_1210t/  mix_1210a/
code/     촬영 후 처리·라벨링·학습·평가·합성 스크립트 (.py)
app/      시연 앱 코드 (카메라→검출→그림자 제거→겹침 분리→치수→판정). 가중치는 models/에서 복사
results/  비교표(csv·md), 학습 곡선, 학습 데이터 구성표, 대표 예측 그림
requirements.txt
```
사진·데이터셋(`dataset_*`, `synth_*`, `cam_*`)과 `runs/`는 용량 때문에 올리지 않았습니다.

## 모델 3개 비교 (mask mAP50 / mAP50-95)
같은 test 3곳, imgsz 640, conf·iou 기본값. "겹침"은 사진 한 장에 물체가 겹쳐 있는 경우입니다
(1209는 장면 번호 114 이상, 1130·AI Hub는 라벨 2개 이상).

| test | 구분 | 사진 수 | v4b | mix_1210t | mix_1210a |
|---|---|---|---|---|---|
| 우리 카메라 1209 | 전체 | 99 | **0.966 / 0.859** | 0.937 / 0.846 | 0.915 / 0.823 |
| 우리 카메라 1209 | 겹침 | 28 | **0.919 / 0.766** | 0.843 / 0.696 | 0.799 / 0.641 |
| 우리 카메라 1209 | 단일 | 71 | 0.993 / 0.940 | 0.995 / 0.969 | 0.995 / 0.969 |
| 우리 카메라 1130 | 전체 | 88 | 0.845 / **0.755** | **0.857** / 0.708 | 0.848 / 0.699 |
| 우리 카메라 1130 | 겹침 | 46 | 0.849 / **0.757** | **0.853** / 0.698 | 0.848 / 0.693 |
| AI Hub | 전체 | 792 | **0.971 / 0.949** | 0.969 / 0.946 | 0.956 / 0.931 |
| AI Hub | 겹침 | 35 | 0.760 / 0.682 | **0.807 / 0.708** | 0.733 / 0.686 |

전체 표(클래스별 포함)는 `results/model_comparison.md`, `results/scores_by_class.csv`.

### 모델 설명
- **v4b**: `mix_v3`에서 이어서 40에폭 추가 학습한 모델. 우리 카메라 데이터에 오래 맞춰져 있음.
- **mix_1210t**: yolo11s-seg에서 처음부터 50에폭. 우리 카메라 1956(repeat 3) + AI Hub 3686 + 합성 1300.
- **mix_1210a**: 위와 같되 AI Hub를 1500장으로 줄임(우리 1956 + AI Hub 1500 + 합성 1300).
- 학습 데이터 구성은 `results/train_composition.md`.

### 어떤 모델을 시연에 쓸까 (추천)
**v4b를 추천합니다.** 우리 카메라 test(특히 1209 겹침)에서 가장 높습니다. 클래스별 기준값은 pet 0.451, can 0.644 등입니다. mix_1210t·a는 기준값 pet이 0.88·0.82로 높게 잡혀서(val에서 pet 신뢰도가 낮게 퍼짐),
1130 test에서 pet 정답의 16~22%가 other로 빠집니다(mix_1210a 16%, mix_1210t 22%). 비닐(vinyl)은 mix_1210t가 1130에서 더 낫습니다(0.610 대 0.454, 정답 11개뿐이라 참고용).
AI Hub를 줄인 mix_1210a는 기대와 달리 mix_1210t보다 낮았습니다. 원인은 확정하지 못했습니다.
test가 작아서(1209 겹침 28장, 1130 겹침 46장) 0.01~0.03 차이는 우연일 수 있습니다.

## 실행 방법
### 1) 설치
```powershell
python -m venv .venv ; .\.venv\Scripts\activate
pip install -r requirements.txt
```
### 2) 시연 앱에서 모델 쓰기
1. 쓸 모델 폴더(예: `models/v4b/`)의 `best.pt`와 `thresholds.json`을 **한 쌍으로** `app/weights/`에 복사 (기존 파일은 백업).
   두 파일은 같은 모델에서 나온 것이어야 합니다.
2. `app/config.py`에서 `DETECTOR = "YOLO"`, 가중치·기준값 경로가 `weights/best.pt`·`weights/thresholds.json`인지 확인.
3. 실행 (자세한 단계는 `app/README.md`):
```powershell
cd app
python test_synthetic.py                         # 카메라 없이 합성 장면 검사
python main.py --source synthetic --detector C   # 합성 장면 화면
python main.py --source camera --detector YOLO   # 카메라 실시간
```
카메라(Orbbec Femto Mega)는 `pip install --no-deps pyorbbecsdk2`가 필요합니다. 녹화는 `python record.py recordings/scene01.npz`.
### 3) 사진 한 장·폴더에 바로 돌려 보기
```powershell
python -c "from ultralytics import YOLO; YOLO(r'models/v4b/best.pt').predict(r'사진폴더', conf=0.25, imgsz=640, save=True)"
```
### 4) 학습 (데이터셋이 있는 PC에서)
`code/06_train_mix.py`가 데이터셋을 만들고 학습합니다 (`--out` 폴더는 지우고 다시 만드니 새 이름을 쓰세요).
```powershell
python code/06_train_mix.py --aihub dataset_v2 --aihub-max 1500 --cam cam_1209_crop cam_1130_crop --synth synth_train_1210 --out dataset_mix_1210a --repeat 3 --model yolo11s-seg.pt --epochs 50 --batch 16 --device 0 --workers 2 --name mix_1210a
```
- 데이터만 만들려면 `--build-only`. 메모리가 부족하면 `--workers 1`, 다른 프로그램을 닫으세요.
- 겹침 합성: `code/14_compose.py`(기본), `code/14_compose_v2.py`(3개 겹침·비닐 겹침·유리/페트 등 추가 모드).
### 5) 기준값 만들기·평가
```powershell
python code/12_thresholds.py --model runs/mix_1210a/weights/best.pt --data dataset_mix_1210a --source cam --out thresholds.json
python code/evaluate_overlap.py dataset_mix_1210t   # 전체/겹침/단일, 클래스별 점수 csv (runs/eval_1210a/)
```
`evaluate_overlap.py`는 저장소 루트(데이터셋이 있는 곳)에서 실행합니다. 모델 경로는 파일 안 `models` 변수를 고치세요.

## 알아둘 점
- 촬영(사진 저장) 프로그램은 이 저장소에 없습니다. 시연 앱의 `app/record.py`는 녹화용입니다.
- 12/10 시연 중 촬영한 사진은 평가에 쓰지 않았습니다(이 PC에 없었음).
- 겹침 평가의 한계, 놓친 사진 예시는 `results/miss_*.jpg`, `results/cmp_overlap_0.jpg` 참고.


## 사진 찍기와 시연 실행

> **중요: 저장소 맨 위의 `app\`과 `train\`이 최신 코드입니다.** 이 폴더(`models_and_results_1211\`) 안의 `app\`은 12/1일 자 옛 스냅샷이라
> `demo_app.py`, `pick_roi.py`, `bench.py`가 없습니다. 시연·촬영은 **저장소 루트의 `app\`, `train\`** 을 쓰세요.
> 이 폴더에서 가져다 쓸 것은 `models\`(가중치·기준값)와 `results\`입니다.

### 1) 한 번만 하는 준비 (카메라가 연결된 PC)
- 카메라: Orbbec Femto Mega, 트레이 위 약 65 cm에서 내려다보는 구도. 12V 어댑터 + USB-C를 **USB 3.0 포트에 직접** 연결(허브·연장선 X), Orbbec Viewer는 끄기.
- `pip install --no-deps pyorbbecsdk2` (`--no-deps` 필수, 빼면 opencv와 충돌). 기준 버전은 `train\README.md` 참고(pyorbbecsdk2 2.1.3).
- 카메라마다 1회: `python train\setup_metadata.py` (관리자 권한 [예]) — 안 하면 Color·Depth 시각이 어긋납니다.
- 연결 확인: `python train\00_check_device.py`, `python train\02_view_aligned.py`

### 2) 시연용 모델 넣기
`models\v4b\`의 `best.pt`와 `thresholds.json`을 **한 쌍으로** 저장소 루트 `app\weights\`에 복사합니다(폴더가 없으면 만들기, 기존 파일은 백업).
```powershell
mkdir app\weights
copy models_and_results_1211\models\v4b\best.pt app\weights\best.pt
copy models_and_results_1211\models\v4b\thresholds.json app\weights\thresholds.json
```
`app\config.py`에서 `YOLO_WEIGHTS`, `THRESHOLDS_PATH`가 `weights\best.pt`, `weights\thresholds.json`을 가리키고 `DETECTOR = "YOLO"`인지 확인합니다.
두 파일은 같은 모델에서 나온 쌍이어야 합니다(다른 모델의 기준값을 섞지 마세요).

### 3) 시연 장소에서 (트레이 고정 후)
1. **트레이 영역(ROI)**: `python app\pick_roi.py <rgb 사진>` → 나온 `ROI = (...)` 줄을 `app\config.py`에 붙여 넣기.
2. **바닥 평면 `plane.json` 다시 만들기**: 트레이에 아무것도 없는 상태에서
   ```powershell
   cd app
   python record.py recordings/empty_tray.npz
   python fit_plane.py recordings/empty_tray.npz      # → plane.json
   ```
   `카메라 높이`가 약 650 mm 근처인지 확인하세요(아니면 경고). **카메라나 트레이를 움직였으면 이 단계를 다시 해야 합니다.**
   `demo_app.py`는 분석(A)을 처음 켤 때 `plane.json`을 읽으므로(코드상 `demo_app.py` 150~159행), `plane.json`을 새로 만들었으면 **앱을 껐다 다시 켜세요.**
3. **실행**
   ```powershell
   cd app
   python demo_app.py                  # 카메라 연결. 없으면 "연결 안 됨" 화면이 뜸(종료되지 않음)
   python demo_app.py --fake-camera    # 카메라 없이 합성 장면으로 버튼·촬영 연습
   python main.py --source camera --detector YOLO   # 실시간 판정 화면(q 종료, s 중간 결과 저장)
   ```
   `demo_app.py` 키: `C` 촬영(저장), `A` 분석 켜기/끄기, `P` 저장 영상 재생, `N`/`B` 다음/이전 영상, `R` 카메라 다시 연결,
   `F` 화면 고정, `V`/`D`/`M` RGB·Depth·마스크 표시, `Q`/`ESC` 종료.

### 4) C 키 촬영 — 저장 위치와 이름
`C`를 누르면 `app\recordings\<날짜>_<번호>\` 폴더에 다음이 저장됩니다(`demo_app.py` 도움말 기준).
`rgb.png`, `depth.png`(16비트, mm), `depth_visualization.png`, `detection.json`, `metadata.json`.
이 폴더는 `python main.py --source recordings/<폴더>` 로 다시 분석할 수 있습니다.

### 5) 학습용 촬영 프로그램 (`train\04_capture.py`)
`train\femto_utils.py`와 같은 폴더에서 실행합니다.
```powershell
cd train
python 04_capture.py --group A --out cam_1211      # A = 학습용 물체, B = 평가용으로 빼 둔 물체
```
- 옵션: `--out`(저장 폴더, 기본 `cam_MMDD`), `--color 1280x720`(중간에 바꾸지 말 것), `--depth`, `--fps`.
- 키: `SPACE`/`s` 저장, `n` 다음 장면, `0`~`3` 겹침 단계 L0~L3(0 = 안 겹침), `e` 빈 배경 모드, `q`/`ESC` 종료.
- 저장 구조: `color\A_s001_L0_01.jpg`(원본), `depth\*.png`(mm, 16비트), `preview\*.jpg`, `shots.csv`(note 칸에 물체 메모), `camera.json`.
- 평가용 물체는 반드시 `--group B`로 찍어서 학습에 섞이지 않게 하세요(`06_train_mix.py`가 B_ 사진을 test로 보냅니다).
- IR 저장이 들어간 촬영 버전(`04_capture_before_ir.py`, `13_ir_stats.py`)은 이 저장소와 제 작업 PC에 없습니다. 노트북에 있다면 그쪽을 쓰세요.
