# 26_it_math — 분리수거 RGB-D 쓰레기 분류 (IT 응용수학 로보틱스)

한강공원 혼합 쓰레기를 6클래스(캔·유리·페트·비닐·종이·other)로 1차 분류하는 Vision AI 시스템.
Orbbec Femto Mega(위 65 cm 내려다보는 구도)의 RGB-D와 YOLO11s-seg를 쓰고, Depth로 물체의 높이와 크기를 재서 판정을 보정합니다.

| 폴더 | 내용 |
|---|---|
| [app/](app/CODE_GUIDE.md) | 판정 프로그램과 시연 (검출 → 그림자·겹침 제거 → 치수 → 판정) |
| [train/](train/CODE_GUIDE.md) | 모델 만들기 (카메라 확인 → 촬영 → 라벨링 → 데이터셋 → 학습 → 임계값) |
| images/ | 촬영 사진과 발표 그림. `trash/`는 촬영 사진, `recycle/`은 발표 그림 |

각 폴더의 `CODE_GUIDE.md`에 파일별 역할이 있습니다.
가중치(`*.pt`), 큰 데이터셋, 학습 결과는 용량 때문에 저장소에 없습니다.
