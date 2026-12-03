# app (recycle) — 쓰레기 판정 프로그램과 시연

Femto Mega 카메라 영상 → YOLO11s-seg 검출 → 그림자 제거 → 겹침 분리 → 바닥 평면(RANSAC) → 높이·가로세로 → 클래스별 판정 → 화면 표시.
모든 파일이 `import config`처럼 같은 폴더의 파일을 불러 쓰므로 **핵심 파일은 한 폴더에 같이 있어야 합니다.** 실행은 이 폴더에서 합니다.

## 폴더 구성
| 위치 | 내용 |
|---|---|
| (이 폴더 바로 아래) | 핵심 파이프라인과 시연 코드 |
| `analysis/` | 발표 근거·진단 스크립트. 실행: `python -m analysis.ablation` 처럼 이 폴더에서 `-m`으로 |
| `tests/` | 테스트. 실행: `python -m tests.test_yolo_adapter` |
| `_archive/` | 옛 백업과 중복 파일 (안 씀) |

## 핵심 파이프라인
| 파일 | 하는 일 |
|---|---|
| config.py | 모든 설정값(임계값, ROI, 화면, 분리배출 안내문) |
| common.py | 공통 자료형(Frame, Detection, Measure, Result) |
| source.py | 입력 장면(녹화·재생·프레임 평균·합성) |
| camera.py | Femto Mega 실시간 입력. 내부 파라미터는 SDK에서 읽음 |
| detectors.py | 검출기(A/B/C와 YOLO) |
| filtering.py | 그림자·배경 제거(8 mm), 겹침 분리(25 mm) |
| plane.py | 바닥 평면 |
| measure.py | 높이 H와 W·L |
| judge.py | 클래스와 치수로 최종 판정 |
| pipeline.py | 위 단계를 묶는 본체 |
| viz.py | 결과 그림 |
| demo_util.py | 공용 보조 함수 |
| main.py | 실행 진입점: `python main.py --source camera --detector YOLO` |

## 시연·현장
| 파일 | 하는 일 |
|---|---|
| demo_app.py | 시연 프로그램 |
| pick_roi.py | 트레이 영역(ROI) 드래그로 지정 |
| record.py | 카메라 녹화 |
| fit_plane.py | 빈 트레이로 바닥 평면 맞추기 (카메라·트레이를 움직이면 다시) |
| from_cam.py | 촬영 폴더를 녹화 폴더 형식으로 변환 |
| bench.py | 단계별 처리 시간 측정 |
| plane.json | 현재 바닥 평면 값 |
| weights/ | best.pt, thresholds.json (가중치는 용량 때문에 저장소에 없음) |

실행 순서 상세는 `LIVE_시연_순서.md`, 전체 설명은 `README.md`를 보세요.

## analysis/ (발표 근거·진단)
| 파일 | 하는 일 |
|---|---|
| ablation.py | 그림자·겹침 제거 전후 비교 |
| param_evidence.py | 파라미터 값의 근거 |
| plane_check.py | 바닥 평면 점검 |
| diag_mask.py | 마스크 진단 |
| regress_patch.py | 패치 전후 회귀 확인 |
| stage_figs.py | 단계별 그림 |

## tests/
| 파일 | 하는 일 |
|---|---|
| test_transparent.py | 투명 물체 |
| test_yolo_adapter.py | YOLO 연결 |
| test_demo_app.py | 시연 앱 |

`test_synthetic.py`(합성 장면)만은 `measure.py`가 불러 쓰므로 이 폴더 바로 아래에 둡니다.
