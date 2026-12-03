# 실시간 시연 프로그램 실행 순서 (카메라를 켜면 바로 결과가 나오는 화면)

`python main.py --source camera --detector YOLO` 가 시연 프로그램입니다. 화면에는 물체마다 박스 · 클래스 · 신뢰도 · 치수(L×W×H) · 수거함 · 분리배출 안내가 나옵니다.
⚠ 카메라 연결 코드(`camera.py`, `record.py`)는 가이드 예제대로 짰지만 **실제 카메라로는 아직 시험하지 못했습니다.** 아래 1~3단계에서 막히면 화면을 그대로 알려 주세요.

## 한 번만 하는 준비 (카메라가 연결된 PC에서)
1. 카메라 연결: 12V 어댑터 + USB-C를 **USB 3.0 포트에 직접** (허브·연장선 X), Orbbec Viewer 는 끄기
2. 패키지: `pip install --no-deps pyorbbecsdk2` (it_lecture 환경, `--no-deps` 필수)
3. 메타데이터: 가이드 폴더의 `python setup_metadata.py` (카메라마다 1회, 관리자 [예])
4. 연결 확인: `python camera.py` → `debug_out\camera\rgb.png` 가 저장되고 Depth 유효 비율이 출력됨

## 시연 장소에서 (카메라 높이 65 cm, 트레이 고정)
1. **트레이 영역 정하기**: `python pick_roi.py debug_out\camera\rgb.png` → 검은 트레이를 드래그 → 나온 `ROI = (...)` 줄을 `config.py`에 붙여 넣기
2. **빈 트레이 녹화**: 트레이에 아무것도 없는 상태에서
   ```
   python record.py recordings/empty_tray.npz
   python fit_plane.py recordings/empty_tray.npz
   ```
   - `카메라 높이`가 약 650 mm 근처인지, `빈 트레이 높이 1~99%`가 8 mm 안쪽인지 확인 (아니면 경고가 뜸)
   - **카메라나 트레이를 움직였으면 이 단계를 다시 해야 합니다.**
3. **실행**: `python main.py --source camera --detector YOLO` (q 종료, s 중간 결과 저장)

## 화면을 바꾸고 싶을 때 (`config.py`)
| 설정 | 뜻 |
|---|---|
| `VIEW_STYLE` | `"demo"` 시연 화면 / `"debug"` 예전 화면 |
| `COMPACT_ABOVE` | 물체가 이 개수보다 많으면 설명 칸을 접고 태그에 치수만 (글자 겹침 방지) |
| `CLASS_COLOR` | 클래스별 색 |
| `DISPOSAL_TIP` | 분리배출 안내 문구 (⚠ 환경부·지자체 기준과 맞는지 팀에서 확인) |
| `DEMOTED_NEED_CHECK` | 기준값 미달 물체를 기타 수거함(False) / 확인 필요(True) |
| `ROI` | 트레이 영역 (위 1단계) |

## 속도가 느릴 때
- `python bench.py --detector YOLO --source "recordings/A_*"` 로 단계별 시간을 재세요 (GPU 가 있는 PC면 YOLO 단계가 크게 줄어듭니다).
- `LIVE_AVG_FRAMES`(여러 프레임 평균)를 1~2로 줄이면 빨라집니다 (Depth 노이즈는 늘어남).
- 물체가 많을수록 치수·판정 단계가 느려집니다.

## 이 수정본에서 바뀐 파일 (앞의 6클래스 패치 위에 덮어쓰기)
`config.py`(화면·안내문·ROI 설정 추가), `viz.py`(시연 화면), `source.py`(`crop_frame`), `main.py`·`fit_plane.py`·`demo_util.py`·`bench.py`(ROI 적용), 새 파일 `pick_roi.py`, `bench.py`
