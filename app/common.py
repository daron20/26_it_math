# -*- coding: utf-8 -*-
"""
common.py — 모듈 사이 약속(데이터 형태).

이 형태는 CLAUDE.md "모듈 사이 약속"과 같다. 바꾸려면 팀에 먼저 공유한다.
- Frame:     카메라/녹화 재생 → 모든 모듈
- Detection: 검출기 → 필터링·치수·판정
- Measure:   치수 측정 결과 (이 파일에서 새로 정의. 판정·화면이 받음)
- Result:    판정까지 끝난 물체 1개의 최종 결과 (화면 출력·로봇팔 전달용)
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

# 허용하는 클래스 이름 (검출기는 이 중 하나만 내보낸다)
# 6클래스: pet→페트, can→캔, glass→유리병, paper→종이, other→기타, vinyl→비닐  (+ Depth 보완용 unknown)
CLASSES = ("페트", "캔", "유리병", "종이", "기타", "비닐", "unknown")


@dataclass
class Frame:                 # 카메라/녹화 재생 → 모든 모듈
    rgb: np.ndarray          # (H, W, 3) uint8  ※ OpenCV 관례대로 BGR 순서로 저장한다
    depth: np.ndarray        # (H, W) uint16, mm, Color에 정렬됨. 0 = 값 없음
    K: tuple                 # (fx, fy, cx, cy)


@dataclass
class Detection:             # 검출기 → 필터링·치수·판정
    obj_id: int
    cls: str                 # '페트' | '캔' | '유리병' | '종이' | '기타' | '비닐' | 'unknown'
    conf: float              # 0~1
    mask: np.ndarray         # (H, W) bool
    raw_cls: str = ""        # 클래스별 기준값을 적용했을 때 '원래 모델이 낸 클래스'. 기준값을 안 쓰면 ""
                             #   cls != raw_cls 이면 기준값 미달로 '기타'로 내려간 것 (예: cls='기타', raw_cls='페트')


@dataclass
class Measure:               # 치수 측정 → 판정·화면
    status: str              # "측정 완료" | "측정 보류"
    H: Optional[float] = None        # 높이 mm (바닥 평면 기준 98퍼센타일)
    L_aabb: Optional[float] = None   # 긴 변 mm (화면 축 정렬 상자)
    W_aabb: Optional[float] = None   # 짧은 변 mm
    L_obb: Optional[float] = None    # 긴 변 mm (회전 허용 최소 상자)
    W_obb: Optional[float] = None    # 짧은 변 mm
    valid_ratio: float = 0.0         # 마스크 중 유효 Depth 비율
    n_points: int = 0                # 측정에 쓴 점 개수
    reason: str = ""                 # 측정 보류 이유


@dataclass
class Result:                # 판정 결과 1개 (물체 1개)
    det: Detection
    meas: Measure
    bin: str                 # 수거함 이름 또는 "확인 필요"
    note: str = ""           # 판정 이유 (예: "신뢰도 0.42 < 0.5")


# ──────────────────────────────────────────────
# 혼자 실행: python common.py  → 모듈 사이에 주고받는 자료 모양 보기
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from dataclasses import fields
    for c in (Frame, Detection, Measure, Result):
        print(f"{c.__name__}: " + ", ".join(f.name for f in fields(c)))
    print("우리 클래스:", CLASSES)
