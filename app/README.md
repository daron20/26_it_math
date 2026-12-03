# 2조 분리수거 검출 — 뒤쪽 파이프라인 (YOLO 없이 먼저 도는 버전)

YOLO 학습이 끝나기 전에 **검출 뒤쪽 전체**(그림자 제거 → 겹침 분리 → 치수 → 판정 → 화면)를 먼저 만들어 둔 코드입니다.
검출기 자리에 가짜 검출기(A·B·C)를 끼워 돌리다가, YOLO가 나오면 **설정 한 줄만 바꿔서** 합칩니다.

```
detect(Frame) ─▶ ① 그림자·배경 제거 ─▶ ② 겹침 분리 ─▶ 치수 H·W·L ─▶ 판정 ─▶ 화면
   ▲ A / B / C / YOLO 중 아무거나 (모두 Frame → list[Detection])
```

## 위치·실행 환경
- 코드 위치: `C:\Users\user\Desktop\recycle` (2026-11-30 `팀공유 대시보드\recycle_pipeline`에서 옮김)
- Anaconda 환경 `it_lecture` (Python 3.12, numpy, OpenCV, ultralytics 확인됨)
- PowerShell을 열 때마다:
  ```powershell
  cd C:\Users\user\Desktop\recycle
  conda activate it_lecture
  $env:PYTHONIOENCODING="utf-8"     # 한글 출력 깨짐 방지
  ```

## 파일 하나씩 따로 확인하기
모든 단계 파일은 **혼자 실행**하면 그 단계 결과만 보여 줍니다. 그림은 `debug_out/<파일이름>/`에 따로 저장됩니다.
- 옵션 없이 실행하면 합성 장면으로 돌아갑니다 (녹화·카메라 없이 바로).
- `--source recordings/scene01.npz`를 붙이면 녹화한 실제 데이터로 돌아갑니다 (`plane.json` 필요).
- `--detector A|B|C|YOLO`를 붙이면 검출기를 고릅니다 (기본: 합성은 C, 녹화는 B).

| 실행 | 보여 주는 것 | 저장되는 그림 |
|---|---|---|
| `python common.py` | 모듈끼리 주고받는 자료 모양 (Frame·Detection·Measure·Result) | — |
| `python camera.py` | 카메라 연결, 해상도, 가운데 거리, Depth 유효 비율 | `camera/` rgb·depth·overlay |
| `python source.py` | 녹화가 제대로 읽히는지, 프레임 수, K, 결측 비율 | `source/` rgb·depth_avg·overlay |
| `python plane.py` | 바닥 평면 (카메라 높이, 기울기), 바닥 노이즈 | `plane/height.png` |
| `python detectors.py --detector A` | 검출기 1개 결과 (클래스·신뢰도·면적), 검출 시간 | `detectors/A.png` |
| `python filtering.py` | ① 그림자 제거, ② 겹침 분리 전/후 개수·면적 | `filtering/0~2_*.png` |
| `python measure.py` | 물체별 H·W·L (합성은 정답과 나란히) | — |
| `python judge.py` | 판정 규칙 예시 (정상 / 신뢰도 낮음 / unknown / 측정 보류) | — |
| `python viz.py` | 최종 결과 화면 그림 | `viz/final.png` |
| `python pipeline.py --detector A` | 처음~끝 1회, 물체별 JSON, 판정 시간 | `pipeline/` 단계별 |

각 파일 맨 아래 `if __name__ == "__main__":` 부분이 이 확인용 코드입니다 (도우미는 `demo_util.py`). `main.py`로 돌릴 때는 쓰이지 않습니다.

## 바로 해 보기 (녹화 없이)
```powershell
python test_synthetic.py                         # 크기를 아는 합성 장면으로 검증 → "모든 검사 통과"
python main.py --source synthetic --detector C   # 결과 창 보기 (q 종료)
```
중간 결과 그림(높이맵, 필터링 전/후 마스크, 최종 화면)은 `debug_out/`에 저장됩니다.

## 카메라 준비 (PC당 1회) — 공통자료 `02_펨토메가_연결가이드` 기준
```powershell
conda activate it_lecture
pip install --no-deps pyorbbecsdk2      # --no-deps 필수 (빼면 opencv 충돌)
```
- 카메라 연결: 12V 어댑터 + USB-C를 **USB 3.0 포트에 직접** (허브·연장선 X), Orbbec Viewer는 끄기
- 메타데이터 등록: 가이드 폴더의 `python setup_metadata.py` (카메라마다 1회, 관리자 [예]) — 안 하면 Color·Depth 시각이 어긋남
- 연결 확인: 가이드의 `00_check_device.py`, `02_view_aligned.py`

## 오늘 촬영 순서
1. **빈 트레이 먼저** 녹화 → 바닥 평면
   ```powershell
   python record.py recordings/empty_tray.npz      # 화면 가운데 거리 ≈ 700 mm 확인 → 스페이스
   python fit_plane.py recordings/empty_tray.npz   # → plane.json
   ```
   빈 트레이 높이 1~99%가 `H_MIN_MM`(8 mm)보다 크게 나오면 경고가 뜹니다 → 값 조정.
   **카메라나 트레이를 움직이면 이 단계를 다시 해야 합니다.**
2. 물체 장면 녹화 (손을 치운 뒤 스페이스, 같은 이름이면 `_01`, `_02`가 자동으로 붙음)
   ```powershell
   python record.py recordings/scene01.npz
   ```
3. 실행
   ```powershell
   python main.py --source recordings/scene01.npz --detector B   # 녹화로 (필터링·치수 확인)
   python main.py --source camera --detector B                   # 실시간 (q 종료, s 중간 결과 저장)
   python main.py --source camera --detector A                   # COCO YOLO로 판정·화면까지
   ```
   - **기본 검출기는 A**(`config.DETECTOR = "A"`)입니다. `--detector`를 빼면 A로 돕니다.

## 지금 기본 구성: 기존 YOLO(A) + Depth 보완
- **A** = COCO 사전학습 `weights/yolo11n-seg.pt` (받아 둠. 없으면 처음 실행 때 그 폴더로 자동으로 받음)
  - 클래스 매핑(임시): bottle→페트, cup→종이컵, wine glass·vase→유리병, 나머지→기타 (`COCO_NAME_MAP`)
  - 트레이 장면에서 나올 배경·손 클래스(person, dining table 등)는 버림 (`COCO_IGNORE`)
  - 화면의 30%보다 큰 마스크(트레이 전체 등)는 버림 (`MAX_MASK_AREA_RATIO`)
- **Depth 보완** (`DEPTH_FALLBACK = True`)
  - COCO에는 캔·구겨진 종이컵 같은 클래스가 없어서 A가 놓칩니다.
  - A가 놓친 "바닥 위 덩어리"를 Depth로 찾아 `unknown` → **확인 필요**로 덧붙입니다. 그래서 물체가 화면에서 사라지지 않습니다.
  - A가 낸 클래스·신뢰도·마스크는 바꾸지 않습니다. 학습한 YOLO로 바꿔도 같이 적용됩니다.
  - 한계: Depth가 비는 투명 물체는 Depth 보완으로도 못 찾습니다.
- 속도 (이 PC CPU, 1280×720): 첫 프레임은 모델을 불러오느라 약 3초, 이후 **1회 판정 약 210~230 ms** (YOLO 52 ms + Depth 처리)
- ⚠ 실제 병·캔 사진으로는 아직 시험하지 못했습니다. 실제 사진(버스 예제)으로 마스크 위치가 맞는지, 무시 목록이 동작하는지만 확인했습니다. → 오늘 녹화로 확인 필요

녹화 형식 (record.py가 만드는 것은 (1))
- (1) `.npz` 1개: `rgb (N,H,W,3) BGR`, `depth (N,H,W) uint16 mm (Color에 정렬)`, `K = [fx, fy, cx, cy]`
- (2) 폴더: `rgb_0000.png`, `depth_0000.png`(16비트 mm, **Color에 정렬된 것**), `K.json`

카메라 설정은 `config.py`의 `CAM_COLOR_RES`(1280×720), `CAM_DEPTH_RES`(640×576 NFOV), `CAM_FPS`(15).

⚠ NFOV(640×576)는 **0.5 m보다 가까우면 Depth 0**입니다. 카메라가 트레이 위 70 cm면 **높이 20 cm 넘는 물체 윗면**은 0.5 m 안쪽이라 "측정 보류"가 날 수 있습니다. 실제로 확인한 뒤 카메라 높이를 올릴지, WFOV(512×512, 최소 0.25 m)로 바꿀지 팀에서 정해야 합니다.

## YOLO 학습이 끝나면 (합치는 법)
1. 가중치를 `weights/best.pt`에 둔다 (`config.YOLO_WEIGHTS`)
2. `config.YOLO_NAME_MAP`에 학습 때 쓴 클래스 이름 → 우리 클래스 이름이 맞는지 확인
3. `config.DETECTOR = "YOLO"` (또는 `--detector YOLO`) — **나머지 코드는 손대지 않음**

## 파일
| 파일 | 하는 일 | 담당(참고) |
|---|---|---|
| `config.py` | 바꿀 수 있는 값 전부 (`# [수정]`) | 전원 |
| `common.py` | `Frame`, `Detection` (CLAUDE.md 약속 그대로) + `Measure`, `Result` | 김기정 |
| `source.py` | 녹화 저장/재생, 여러 프레임 평균, 합성 테스트 장면, 한글 경로 이미지 입출력 | 서정빈 |
| `camera.py` | Femto Mega 실시간 입력 → Frame (D2C 정렬, K 읽기) | 서정빈 |
| `record.py` | 카메라 미리보기 + 스페이스로 녹화(.npz) | 엄주은·서정빈 |
| `plane.py` | Depth→3D, RANSAC 바닥 평면, 높이맵 | 서정빈·오대현 |
| `detectors.py` | 검출기 A / B / C / YOLO, Depth 보완, `get_detector()` | 박찬울 |
| `filtering.py` | ① 그림자·배경 제거, ② 겹침 분리 | 오대현 |
| `measure.py` | H(98퍼센타일), W·L(AABB·OBB 둘 다), 측정 보류 | 서정빈 |
| `judge.py` | 클래스 → 수거함, 확인 필요 | 김기정 |
| `viz.py` | 결과 화면(한글), 중간 결과 저장 | 김기정 |
| `pipeline.py` | 위를 한 줄로 연결 (`run_once`) | 김기정 |
| `main.py` / `fit_plane.py` / `test_synthetic.py` | 실행(녹화·합성·카메라) / 바닥 평면 / 검증 | — |
| `demo_util.py` | 파일을 혼자 실행할 때 쓰는 공통 도우미 (입력 준비, 결과 폴더) | — |

## 합성 장면 검증 결과 (2026-11-30)
| 물체 | 정답 L×W×H | OBB L×W | H | 비고 |
|---|---|---|---|---|
| 누운 페트(20° 회전) | 180×70×65 | 181.0×70.1 | 66.7 | AABB는 191×126 → 비스듬하면 AABB가 크게 나옴 |
| 캔 | 66×66×122 | 65.3×65.3 | 123.7 | |
| 종이컵 | 80×80×90 | 80.1×79.6 | 91.7 | |
| 투명 유리병 | — | — | — | Depth 14% → **측정 보류** (B는 못 찾음) |
| 붙은 상자 B / A | 80×80×110 / 100×80×40 | 77×77 / 96×76 | 112 / 42 | ②로 1→2 분리. 경계 픽셀을 버려서 3~4 mm 작게 나옴 |

- H가 1~2 mm 크게 나오는 건 98퍼센타일 + 노이즈 영향 (실측에서 다시 확인)
- 합성 장면은 물체 **윗면만** 그린다 (옆면 없음). 실제 데이터에서는 옆면·flying pixel 때문에 오차가 더 클 수 있음 → 실측표로 확인

## 아직 정해지지 않은 것 (TODO — 임의로 정하지 않음)
- 트레이(배경) 종류, 거치대 방식, 촬영 장소
- 치수: AABB vs OBB 최종 선택 (지금 화면은 `WL_METHOD_SHOW = "OBB"`), 원통형 오차가 크면 원기둥 피팅
- 투명·검은 물체 Depth 결측 처리 (지금은 유효 Depth 30% 미만이면 "측정 보류"만)
- 트레이 1회 판정 시간 목표값 (지금: A+Depth 보완 약 210~230 ms, B만 약 140 ms — CPU, 합성 1280×720)
- 일회용 컵을 페트와 같은 수거함에 넣어도 되는지 → `config.BIN_MAP`
- `config.YOLO_NAME_MAP`: 학습 데이터 클래스 이름 확정 후 채우기
- 카메라 높이 70 cm + NFOV 최소 0.5 m → 키 큰 물체 Depth 결측 여부 (카메라 높이 / WFOV 선택)
- `camera.py`·`record.py`는 가이드 예제 API대로 작성했지만 **실제 카메라로는 아직 안 돌려 봄** (2026-11-30)

## 알려진 한계
- ② 겹침 분리: 세운 컵처럼 "테두리 안에 낮은 바닥"이 있는 모양은 상자 포함 검사로 나누지 않게 막아 둠. 실제 데이터로 `SPLIT_JUMP_MM` 조정 필요
- 검출기 B는 Depth가 비는 투명 물체를 놓침 (그래서 최종은 RGB 기반 YOLO)
- 결과 화면에서 물체가 붙어 있으면 글자가 겹칠 수 있음

## 다음 단계 (아이디어는 여기 한 줄로만)
- 
