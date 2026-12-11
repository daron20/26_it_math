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

