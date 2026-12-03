# -*- coding: utf-8 -*-
"""
diag_mask.py — 사진 한 장에서 물체마다 "마스크 안 Depth가 어떤 상태인지" 숫자로 본다.
(마스크가 통째로 지워지거나 높이가 이상하게 나올 때 원인 찾기용)

사용 (recycle 폴더에서):
  python diag_mask.py A_s002_L0_078
  python diag_mask.py A_s002_L0_078 A_s002_L0_087      # 비교
  python diag_mask.py --synthetic                        # 시험

보는 법
  Depth 유효 %     : 마스크 안에서 Depth 값이 있는 픽셀 비율 (낮으면 센서가 못 본 것)
  바닥높이(<H_MIN) : 유효 픽셀 중 높이가 H_MIN_MM(8 mm) 미만인 비율 (높으면 '바닥으로 읽힘' → 제거 대상)
  높이 5/50/95%    : 유효 픽셀 높이 분포 (mm)
"""
import argparse
from pathlib import Path

import numpy as np

import config
from demo_util import demo_input
from detectors import get_detector
from plane import deproject, height_map


def diagnose(name, frame, plane, detector):
    points = deproject(frame.depth, frame.K)
    hmap = height_map(points, plane)
    dets = detector(frame)
    print(f"\n=== {name}  (검출 {len(dets)}개, H_MIN_MM={config.H_MIN_MM})")
    print(f"{'클래스':<8}{'신뢰도':>6}{'마스크px':>10}{'Depth유효%':>11}{'바닥높이%':>10}{'높이5%':>8}{'50%':>7}{'95%':>7}")
    for d in dets:
        m = d.mask
        n = int(m.sum())
        if n == 0:
            continue
        h = hmap[m]
        ok = ~np.isnan(h)
        if ok.sum() == 0:
            print(f"{d.cls:<8}{d.conf:>6.2f}{n:>10}{0:>10.0f}%{'-':>10}")
            continue
        hv = h[ok]
        floor = (hv < config.H_MIN_MM).mean() * 100
        p5, p50, p95 = np.percentile(hv, [5, 50, 95])
        print(f"{d.cls:<8}{d.conf:>6.2f}{n:>10}{ok.mean() * 100:>10.0f}%{floor:>9.0f}%{p5:>8.1f}{p50:>7.1f}{p95:>7.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--root", default=str(config.RECORD_DIR))
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    if a.synthetic:
        frame, plane, gt, _ = demo_input("synthetic")
        diagnose("synthetic", frame, plane, get_detector("C", plane=plane, gt=gt))
    for n in a.names:
        frame, plane, _, _ = demo_input(str(Path(a.root) / n))
        diagnose(n, frame, plane, get_detector(config.DETECTOR, plane=plane))
    if not a.synthetic and not a.names:
        raise SystemExit("사진 이름을 주세요 (예: python diag_mask.py A_s002_L0_078)")


if __name__ == "__main__":
    main()
