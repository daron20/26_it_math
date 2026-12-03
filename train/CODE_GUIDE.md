# train (trash) — 모델 만들기: 카메라 → 촬영 → 라벨링 → 학습

번호가 곧 실행 순서입니다. `femto_utils.py`가 00~04 스크립트와 같은 폴더에 있어야 하고, 실행은 이 폴더에서 합니다.
**학습(06)은 GPU가 있는 데스크톱에서 합니다.**

## 1. 카메라 설정·확인
| 파일 | 하는 일 |
|---|---|
| 00_check_device.py | 카메라 연결 확인 |
| 01_view_rgbd.py | RGB·Depth 화면 보기 |
| 02_view_aligned.py | 정렬된 화면 보기 |
| femto_utils.py | 00~04가 같이 쓰는 카메라 보조 코드 |
| setup_metadata.py | 카메라마다 1회 메타데이터 설정 |
| 03_yolo_live.py | 실시간 YOLO 예측 확인 (`python 03_yolo_live.py --model best_mix_v2.pt`) |

## 2. 촬영
| 파일 | 하는 일 |
|---|---|
| 04_capture.py | 사진 촬영 |

## 3. 라벨링·전처리
| 파일 | 하는 일 |
|---|---|
| 05_label_single.py | 한 물체 라벨링 |
| 05b_label_multi.py | 여러 물체 라벨링(SAM 반자동) |
| 09_prep.py | 전처리 |
| 10_crop.py, 10b_crop_each.py | 자르기 |

## 4. 데이터셋·학습·임계값
| 파일 | 하는 일 |
|---|---|
| 11_build_aihub_v2.py | AI Hub JSON → 6클래스(캔·유리·페트·비닐·종이·other) YOLO-seg 데이터셋 |
| 06_train_mix.py | AI Hub + 직접 촬영 사진을 합쳐 학습 |
| 12_thresholds.py | 클래스별 임계값 계산 |

## 5. 분석 (`analysis/`)
| 파일 | 하는 일 |
|---|---|
| 07_analyze.py | 결과 분석 |
| 08_depth_check.py | Depth 확인 (옆면 카메라용, 오래됨) |
| pet_errors.py | 페트 오검출 확인 |

## 저장소에 없는 것
용량이 커서 올리지 않습니다: 가중치(`*.pt`), `dataset_*`, `runs/`, 압축 파일. 사진은 `images/`에 있습니다.
