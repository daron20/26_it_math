# -*- coding: utf-8 -*-
"""
test_yolo_adapter.py — 학습한 YOLO 모델 자리에 '가짜 모델'을 끼워서 6클래스·기준값 연결을 검증한다.
실제 가중치 없이 돈다:  python test_yolo_adapter.py   → "모든 검사 통과"
확인하는 것
  1) 6클래스 이름(pet, can, glass, paper, other, vinyl)이 우리 클래스(페트, 캔, 유리병, 종이, 기타, 비닐)로 바뀌는지
  2) 기준값 미달 예측이 기타로 내려가고 raw_cls 에 원래 클래스가 남는지
  3) 필터링(그림자 제거·겹침 분리)을 거쳐도 raw_cls 가 유지되는지
  4) 판정: 기준값 통과는 그 수거함, 미달은 기타 수거함(또는 확인 필요), other 자신은 그대로
  5) 기준값 파일이 없을 때 예전 방식으로 동작하는지
  6) 모델이 낸 예측 조건(det_conf·agnostic_nms·imgsz)이 기준값 파일과 같은지
"""
import numpy as np

import config
from common import CLASSES, Detection, Frame, Measure
from detectors import UltralyticsDetector, load_thresholds
from judge import judge

NAMES = {0: "pet", 1: "can", 2: "glass", 3: "paper", 4: "other", 5: "vinyl"}
THR = {"names": list(NAMES.values()),
       "thr": {"pet": 0.28, "can": 0.22, "glass": 0.44, "paper": 0.53, "vinyl": 0.37, "other": 0.10},
       "det_conf": 0.10, "agnostic_nms": True, "imgsz": 640}


class _T:                                   # ultralytics 의 값 묶음 흉내
    def __init__(self, v): self.v = v
    def tolist(self): return list(self.v)


class _Boxes:
    def __init__(self, conf, cls): self.conf, self.cls = _T(conf), _T(cls)


class _Masks:
    def __init__(self, xy): self.xy = xy


class _Res:
    def __init__(self, items):
        self.names = NAMES
        self.masks = _Masks([np.array(it[2], np.float32) for it in items])
        self.boxes = _Boxes([it[1] for it in items], [it[0] for it in items])


class FakeYOLO:
    def __init__(self, items): self.items, self.kw = items, None
    def predict(self, img, **kw):
        self.kw = kw
        return [_Res(self.items)]


def square(x, y, s=40):
    return [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]


def make(items, thr):
    det = UltralyticsDetector.__new__(UltralyticsDetector)       # 가중치 파일 없이 만들기
    det.model, det.name_map, det.default_cls = FakeYOLO(items), config.YOLO_NAME_MAP, config.YOLO_DEFAULT_CLS
    det.ignore, det.thr, det.other_name = set(), thr, "other"
    return det


ok_all = True


def check(cond, msg):
    global ok_all
    print(("  OK   " if cond else "  FAIL ") + msg)
    ok_all &= bool(cond)


frame = Frame(rgb=np.zeros((240, 320, 3), np.uint8), depth=np.zeros((240, 320), np.uint16), K=(300, 300, 160, 120))
meas = Measure(status="측정 완료", H=100.0, L_obb=60.0, W_obb=60.0, valid_ratio=0.9, n_points=3000)
items = [(0, 0.90, square(10, 10)),    # pet 높은 신뢰도 → 통과
         (0, 0.15, square(80, 10)),    # pet 기준값 0.28 미달 → 기타로
         (2, 0.50, square(150, 10)),   # glass 0.50 ≥ 0.44 통과
         (2, 0.30, square(10, 100)),   # glass 0.30 < 0.44 미달
         (3, 0.60, square(80, 100)),   # paper 통과
         (5, 0.40, square(150, 100)),  # vinyl 0.40 ≥ 0.37 통과
         (4, 0.20, square(220, 100))]  # other 는 기준값 없음 → 그대로

print("[1] 기준값 있음")
det = make(items, THR)
dets = det(frame)
check(len(dets) == 7, f"검출 {len(dets)}개")
check(det.model.kw == {"conf": 0.10, "imgsz": 640, "agnostic_nms": True, "verbose": False}, f"예측 조건 {det.model.kw}")
got = [(d.cls, d.raw_cls) for d in dets]
want = [("페트", "페트"), ("기타", "페트"), ("유리병", "유리병"), ("기타", "유리병"), ("종이", "종이"), ("비닐", "비닐"), ("기타", "기타")]
check(got == want, f"클래스/원래 클래스 {got}")
check(all(d.cls in CLASSES for d in dets), "모든 클래스가 CLASSES 안에 있음")

print("[2] 판정 (DEMOTED_NEED_CHECK=False)")
config.DEMOTED_NEED_CHECK = False
bins = [judge(d, meas).bin for d in dets]
check(bins == ["페트·플라스틱", "일반쓰레기", "유리병", "일반쓰레기", "종이", "비닐", "일반쓰레기"], f"수거함 {bins}")
check(all("신뢰도" not in judge(d, meas).note for d in dets), "예전 CONF_MIN 규칙이 섞이지 않음 (pet 0.90, vinyl 0.40 도 기준값만 적용)")
r = judge(dets[1], meas)
check("기준값 미달 페트" in r.note, f"미달 이유 표시: {r.note}")
print("[2b] 판정 (DEMOTED_NEED_CHECK=True)")
config.DEMOTED_NEED_CHECK = True
bins2 = [judge(d, meas).bin for d in dets]
check(bins2[1] == config.NEED_CHECK and bins2[3] == config.NEED_CHECK and bins2[6] == "일반쓰레기", f"미달만 확인 필요: {bins2}")
config.DEMOTED_NEED_CHECK = False

print("[3] 필터링을 거쳐도 raw_cls 유지")
import filtering
from plane import height_map
hmap = np.full((240, 320), 50.0)           # 모든 곳이 8mm 이상 → 마스크 유지
d1 = filtering.remove_shadow_bg(dets, hmap)
d2 = filtering.split_overlap(d1, hmap)
check(all(a.raw_cls == b.raw_cls for a, b in zip(dets, d1)) and len(d1) == 7, "① 그림자 제거 후 raw_cls 유지")
check(len(d2) >= 7 and all(x.raw_cls for x in d2), "② 겹침 분리 후 raw_cls 유지")

print("[4] 기준값 없음 → 예전 방식")
det0 = make(items, None)
dets0 = det0(frame)
check(det0.model.kw.get("conf") == config.DET_CONF_MIN and "agnostic_nms" not in det0.model.kw, f"예측 조건 {det0.model.kw}")
check(all(d.raw_cls == "" for d in dets0), "raw_cls 비어 있음")
r_low = judge(Detection(0, "페트", 0.31, np.zeros((4, 4), bool)), meas)
check(r_low.bin == config.NEED_CHECK, "신뢰도 0.31 < CONF_MIN → 확인 필요 (예전 규칙)")

print("[5] 기준값 파일 읽기")
import json, tempfile, os
p = os.path.join(tempfile.mkdtemp(), "thresholds.json")
json.dump(THR, open(p, "w", encoding="utf-8"), ensure_ascii=False)
check(load_thresholds(p)["thr"]["glass"] == 0.44, "thresholds.json 읽기")
check(load_thresholds(p + ".none") is None, "파일 없으면 None (경고만)")

print("\n" + ("모든 검사 통과" if ok_all else "실패한 검사가 있어요"))
raise SystemExit(0 if ok_all else 1)
