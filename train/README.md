# Femto Mega 연결 가이드 — Windows · Python

IT응용수학 PBL · 2026 가을 · 팀당 1대
기준: pyorbbecsdk2 2.1.3 (Orbbec SDK 2.10.6)
동작 확인: 2026-11-11 · Windows 10 · Python 3.12 · NumPy 2.5 · OpenCV 5.0 · Femto Mega (펌웨어 1.2.7, USB 3.2) — 예제 3개 실행

---

## 0. 준비물

| 항목 | 내용 |
|---|---|
| 카메라 | Orbbec Femto Mega · USB-C 케이블 · 12V 전원 어댑터 |
| PC | Windows 10/11 64-bit · USB 3.0 포트 (USB-C 또는 파란색 USB-A) |
| Python | 64-bit 3.8 – 3.14 · 수업 환경 `it_lecture` (Python 3.12) |

## 1. 연결

1. 12V 어댑터 → 카메라
2. USB-C 케이블 → PC의 USB 3.0 포트에 직접 (허브 · 연장선 X)
3. 카메라 부팅 대기 후 진행

| 전원 | Depth | Color |
|---|---|---|
| 12V 어댑터 + USB-C (권장) | 전체 모드 | 최대 3840×2160 |
| USB-C 하나로 전원 · 데이터 | 640×576 이하 | 1920×1080 이하 |

## 2. 설치 (PC당 1회)

**A. 수업 환경 `it_lecture` (권장)**

```powershell
conda activate it_lecture
pip install --no-deps pyorbbecsdk2
python -c "import pyorbbecsdk as ob; print(ob.__version__)"
```

- `--no-deps` 필수 — 빼면 `opencv-python`이 같이 설치되어 기존 `opencv-contrib-python`과 충돌
- NumPy · OpenCV: `it_lecture`에 이미 있음

**B. 새 환경**

```powershell
conda create -n femto python=3.12 -y
conda activate femto
pip install pyorbbecsdk2
```

- NumPy · OpenCV 자동 설치

## 3. 메타데이터 등록 (Windows · 카메라마다 1회)

- 미등록 시: 프레임 타임스탬프 이상 → Color · Depth 동기화 오차 (보기 자체는 동작)
- 카메라를 연결한 상태에서 실행 → 관리자 권한 창 **[예]**
- 다른 카메라를 연결하면 다시 실행

```powershell
python setup_metadata.py
```

수동 방법 (관리자 PowerShell, `conda activate` 후):

```powershell
cd (python -c "import pyorbbecsdk, os; print(os.path.join(os.path.dirname(pyorbbecsdk.__file__), 'shared'))")
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\obsensor_metadata_win10.ps1 -op install_all
```

## 4. 실행

```powershell
cd <이 폴더>
python 00_check_device.py
python 01_view_rgbd.py
python 02_view_aligned.py
```

| 파일 | 내용 | 조작 |
|---|---|---|
| `00_check_device.py` | 장치 이름 · S/N · 펌웨어 · 연결 방식 · 지원 해상도 | — |
| `01_view_rgbd.py` | Color · Depth 나란히 (정렬 없음) | 마우스 위치 거리 (mm) · `q` 종료 |
| `02_view_aligned.py` | Depth → Color 정렬 (D2C) 겹쳐 보기 · Color 내부 파라미터 출력 | 마우스 위치 거리 (mm) · `o` 겹치기 · `[` `]` 투명도 · `q` 종료 |
| `femto_utils.py` | 공통 함수 — 프레임 변환 · 컬러맵 | — |
| `setup_metadata.py` | 3. 메타데이터 등록 | — |

옵션 예:

```powershell
python 01_view_rgbd.py --depth 512x512 --fps 15
python 02_view_aligned.py --color 1920x1080
python 01_view_rgbd.py --near 400 --far 1200
```

- `--depth` · `--color`: 해상도 · `--fps`: 프레임 속도 · `--near` `--far`: 컬러맵 범위 (mm)
- 실행 폴더에 생기는 `Log/`: SDK 로그 (삭제 가능)

## 5. Depth · Color 모드 (데이터시트)

| Depth 모드 | 해상도 | 화각 (H × V) | 측정 거리 | FPS |
|---|---|---|---|---|
| NFOV Unbinned (기본) | 640×576 | 75° × 65° | 0.5 – 3.86 m | 5 · 15 · 25 · 30 |
| NFOV Binned | 320×288 | 75° × 65° | 0.5 – 5.46 m | 5 · 15 · 25 · 30 |
| WFOV Binned | 512×512 | 120° × 120° | 0.25 – 2.88 m | 5 · 15 · 25 · 30 |
| WFOV Unbinned | 1024×1024 | 120° × 120° | 0.25 – 2.21 m | 5 · 15 |

- Color: 1280×720 · 1920×1080 (기본) · 2560×1440 · 3840×2160 (16:9, 80° × 51°) · 1280×960 (4:3, 65° × 51°)
- 1024×1024 · 2560×1440 이상: 12V 어댑터 필요
- 실제 지원 목록: `00_check_device.py` 출력 기준

## 6. 문제 해결

| 증상 | 확인 |
|---|---|
| `카메라 없음` | USB 3.0 포트 직접 연결 · 케이블 · 12V 어댑터 · 부팅 대기 · Orbbec Viewer 등 카메라를 쓰는 프로그램 종료 |
| 연결 방식 `USB2…` | USB 3.0 포트로 이동 |
| `시작 실패` | 해상도 · fps 조합 확인 (`00_check_device.py` 목록) · 고해상도는 12V 어댑터 |
| Color · Depth 어긋남 · 타임스탬프 이상 | 3. 메타데이터 등록 |
| 1024×1024 · 2560×1440 이상 시작 실패 | 12V 어댑터 연결 |
| 가까운 물체 Depth 0 | NFOV 최소 0.5 m → 거리 확보 또는 WFOV (최소 0.25 m) |
| `pip install` 실패 | 64-bit Python 3.8 – 3.14 확인 |
| `it_lecture`에서 OpenCV 오류 | `--no-deps` 없이 설치한 경우 → 아래 복구 |

```powershell
pip show opencv-contrib-python
pip uninstall -y opencv-python
pip install --force-reinstall --no-deps opencv-contrib-python==<위에서 확인한 버전>
```

## 7. 참고

- pyorbbecsdk (예제 `examples/beginner/01–09`): https://github.com/orbbec/pyorbbecsdk
- Orbbec SDK v2 · Orbbec Viewer (Windows): https://github.com/orbbec/OrbbecSDK_v2/releases
- Femto Mega 데이터시트: https://www.orbbec.com/products/tof-camera/femto-mega/
