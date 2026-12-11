# -*- coding: utf-8 -*-
"""
judge.py — 판정: 클래스 → 수거함.

규칙 (CLAUDE.md 우선순위: 분류 > 치수)
  - 클래스가 'unknown'(검출기 B 등)이면            → "확인 필요"
  - (기준값 파일이 있을 때) 클래스별 기준값 미달 → '기타'로 내려감 → config.DEMOTED_NEED_CHECK 에 따라 기타 수거함 또는 "확인 필요"
  - (기준값 파일이 없을 때) 신뢰도가 CONF_MIN 미만이면 → "확인 필요"
  - 그 외                                          → BIN_MAP[클래스]
  - 치수가 "측정 보류"여도 수거함 판정은 바꾸지 않는다 (note에만 적음)

TODO: 일회용 플라스틱 컵을 페트와 같은 수거함에 넣어도 되는지 (환경부 기준 확인) → config.BIN_MAP
TODO: 치수를 판정에 쓸지(예: 너무 큰 물체는 확인 필요) — 아직 정해지지 않음
"""
import config
from common import Detection, Measure, Result


def judge(det: Detection, meas: Measure) -> Result:
    notes = []
    if det.cls == "unknown":
        bin_name = config.NEED_CHECK
        notes.append("클래스 모름")
    elif det.raw_cls:                                  # 클래스별 기준값을 이미 적용한 검출 (detectors.py)
        if det.raw_cls != det.cls:                     # 기준값 미달로 '기타'로 내려간 물체
            bin_name = config.NEED_CHECK if config.DEMOTED_NEED_CHECK else config.BIN_MAP.get(det.cls, config.NEED_CHECK)
            notes.append(f"기준값 미달 {det.raw_cls} {det.conf:.2f} → {det.cls}")
        else:
            bin_name = config.BIN_MAP.get(det.cls, config.NEED_CHECK)
    elif det.conf < config.CONF_MIN:                   # 기준값 파일을 안 쓰는 경우의 예전 규칙
        bin_name = config.NEED_CHECK
        notes.append(f"신뢰도 {det.conf:.2f} < {config.CONF_MIN}")
    else:
        bin_name = config.BIN_MAP.get(det.cls, config.NEED_CHECK)
    if meas.status != "측정 완료":
        notes.append(f"측정 보류({meas.reason})")
    return Result(det=det, meas=meas, bin=bin_name, note=", ".join(notes))


# ──────────────────────────────────────────────
# 혼자 실행: 판정 규칙 확인 (입력 없이, 예시 경우만으로)
#   python judge.py
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np
    ok = Measure(status="측정 완료", H=120.0, L_obb=66.0, W_obb=66.0, valid_ratio=0.9, n_points=3000)
    hold = Measure(status="측정 보류", valid_ratio=0.14, n_points=50, reason="유효 Depth 14% < 30%")
    m = np.zeros((4, 4), bool)
    cases = [
        ("정상: 캔, 신뢰도 높음", Detection(0, "캔", 0.91, m), ok),
        ("신뢰도 낮음", Detection(1, "페트", 0.31, m), ok),
        ("클래스 모름 (Depth 보완)", Detection(2, "unknown", 0.0, m), ok),
        ("투명 유리병 (Depth 부족)", Detection(3, "유리병", 0.88, m), hold),
        ("기타", Detection(4, "기타", 0.75, m), ok),
        ("기준값 미달(페트→기타)", Detection(5, "기타", 0.41, m, raw_cls="페트"), ok),
        ("기준값 통과(비닐)", Detection(6, "비닐", 0.62, m, raw_cls="비닐"), ok),
    ]
    print(f"CONF_MIN = {config.CONF_MIN}, BIN_MAP = {config.BIN_MAP}\n")
    for title, det, meas in cases:
        r = judge(det, meas)
        print(f"  {title:<24} {det.cls:<8} {det.conf:.2f} → 수거함 [{r.bin}]  {r.note}")
