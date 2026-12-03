# -*- coding: utf-8 -*-
"""test_transparent.py — 투명 물체(페트병) 몸통이 Depth에서 바닥으로 재질 때의 처리를 시험한다."""
import sys
import numpy as np

import config
from common import Detection
from filtering import remove_shadow_bg, split_overlap
from measure import measure


def check(c, msg):
    print(("  OK  " if c else " FAIL ") + msg)
    if not c:
        sys.exit(1)


H, W = 200, 300
hmap = np.zeros((H, W))                        # 바닥 높이 0
mask = np.zeros((H, W), bool)
mask[40:160, 100:140] = True                   # 병 전체 마스크 (길쭉)
hmap[40:70, 100:140] = 40                      # 위쪽 라벨/뚜껑 부분만 높게 측정
hmap[140:160, 105:135] = 35                    # 아래 뚜껑
# 몸통(70~140)은 바닥(0)으로 측정됨 → 지워지는 상황

for cls in ("페트", "종이"):
    d = Detection(obj_id=0, cls=cls, conf=0.95, mask=mask.copy(), raw_cls="")
    out = remove_shadow_bg([d], hmap)
    out = split_overlap(out, hmap)
    area = sum(int(o.mask.sum()) for o in out)
    if cls == "페트":
        check(len(out) == 1 and area >= 0.9 * mask.sum(), f"페트: 몸통이 바닥으로 재져도 마스크 유지, 1개 ({len(out)}개, {area}/{int(mask.sum())}px)")
    else:
        check(len(out) >= 1 and area < 0.7 * mask.sum(), f"종이(불투명): 기존처럼 바닥 제거·분리 적용 ({len(out)}개, {area}px)")

# 그림자(작은 부분)는 투명 클래스여도 계속 제거
m2 = np.zeros((H, W), bool); m2[50:150, 100:160] = True
h2 = np.full((H, W), 0.0); h2[50:150, 100:140] = 50      # 병 몸통 높게, 오른쪽 20px은 그림자(바닥 높이)
d2 = Detection(obj_id=0, cls="페트", conf=0.9, mask=m2, raw_cls="")
o2 = remove_shadow_bg([d2], h2)
check(len(o2) == 1 and o2[0].mask.sum() < m2.sum() * 0.8, f"페트: 그림자 조금은 계속 제거 ({int(o2[0].mask.sum())}/{int(m2.sum())}px)")

# 기준값 미달로 기타가 된 페트(raw_cls=페트)도 같은 취급
d3 = Detection(obj_id=0, cls="기타", conf=0.3, mask=mask.copy(), raw_cls="페트")
o3 = split_overlap(remove_shadow_bg([d3], hmap), hmap)
check(len(o3) == 1 and o3[0].mask.sum() >= 0.9 * mask.sum(), "기준값 미달(기타, raw=페트)도 마스크 유지")


# 반짝이는 캔: 마스크 전체가 바닥 높이로 읽히면 마스크는 유지하되 높이는 "측정 보류"
cfg_keep = config.DEPTH_UNRELIABLE_CLASSES
config.DEPTH_UNRELIABLE_CLASSES = ("페트", "유리병", "비닐", "캔")
hm = np.random.default_rng(0).normal(0, 3, (H, W))          # 마스크 전체가 바닥 높이 근처
dc = Detection(obj_id=0, cls="캔", conf=0.94, mask=mask.copy(), raw_cls="")
oc = remove_shadow_bg([dc], hm)
check(len(oc) == 1 and oc[0].mask.sum() >= 0.9 * mask.sum(), "캔: 통째로 바닥 높이로 읽혀도 마스크가 지워지지 않음")
yy, xx = np.mgrid[0:H, 0:W]
pts = np.stack([xx * 1.0, yy * 1.0, 650 - hm], axis=2)
mc = measure(oc[0], pts, hm, (np.array([0.0, 0.0, -1.0]), -650.0))
check(mc.status == "측정 보류" and "바닥 높이" in mc.reason, f"캔: 높이를 믿을 수 없으면 측정 보류 ({mc.status}, {mc.reason})")
hm2 = hm.copy(); hm2[mask] = 60 + np.random.default_rng(1).normal(0, 1, mask.sum())
pts2 = np.stack([xx * 1.0, yy * 1.0, 650 - hm2], axis=2)
dc2 = Detection(obj_id=0, cls="캔", conf=0.94, mask=mask.copy(), raw_cls="")
mc2 = measure(remove_shadow_bg([dc2], hm2)[0], pts2, hm2, (np.array([0.0, 0.0, -1.0]), -650.0))
check(mc2.status == "측정 완료" and 55 < mc2.H < 66, f"캔: 높이가 제대로 읽히면 정상 측정 (H={mc2.H:.0f} mm)")
config.DEPTH_UNRELIABLE_CLASSES = cfg_keep

# 기능 끄기
config.DEPTH_UNRELIABLE_CLASSES = ()
d4 = Detection(obj_id=0, cls="페트", conf=0.95, mask=mask.copy(), raw_cls="")
o4 = split_overlap(remove_shadow_bg([d4], hmap), hmap)
check(sum(int(o.mask.sum()) for o in o4) < 0.7 * mask.sum(), "빈 튜플로 끄면 예전 동작")
print("\n모든 검사 통과")
