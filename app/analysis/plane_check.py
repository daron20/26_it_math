# -*- coding: utf-8 -*-
"""
plane_check.py — 사진마다 바닥 평면을 따로 맞춰 보고, "평면 하나를 모든 사진에 써도 되는지" 확인한다.
(plane.json 은 건드리지 않는다. 저장하지 않고 숫자만 출력.)

사용 (recycle 폴더에서):
  python plane_check.py                          # recordings 안의 모든 사진
  python plane_check.py --names A_s002_L0_036 A_s003_L0_02     # 일부만
  python plane_check.py --ref A_s002_L0_036      # 기준 사진을 지정 (기본: plane.json)

보는 법
  높이(mm)      : 카메라에서 바닥까지의 거리. 사진마다 5 mm 안쪽이면 같은 평면으로 봐도 됨
  기울기(°)     : 바닥 법선이 카메라 축과 이루는 각
  기준과 차이(°): 기준 평면과 이 사진 평면이 이루는 각. 1° 안쪽이면 OK
  바닥 비율     : 기준 평면으로 봤을 때 바닥 높이(±H_MIN_MM)에 있는 점의 비율. 너무 낮으면 평면이 안 맞거나 물체가 많은 것
  판정          : 기준 평면을 이 사진에 써도 되는지(OK / 확인)
"""
import argparse
import json
from pathlib import Path

import numpy as np

import config
from plane import deproject, fit_floor_plane, height_map, load_plane
from source import load_recording


def angle_deg(n1, n2):
    c = abs(float(np.dot(n1, n2)) / (np.linalg.norm(n1) * np.linalg.norm(n2)))
    return float(np.degrees(np.arccos(min(c, 1.0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(config.RECORD_DIR))
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--ref", help="기준 사진 이름 (없으면 plane.json 을 기준으로)")
    a = ap.parse_args()

    root = Path(a.root)
    dirs = [root / n for n in a.names] if a.names else sorted(p for p in root.iterdir() if p.is_dir() and (p / "rgb_0000.png").exists())
    if not dirs:
        raise SystemExit(f"사진 폴더가 없어요: {root}")

    fits = {}
    for p in dirs:
        try:
            f = load_recording(p)[0]
            n, d, ratio = fit_floor_plane(f.depth, f.K)
        except Exception as e:
            print(f"[건너뜀] {p.name}: {type(e).__name__}: {e}")
            continue
        fits[p.name] = (f, n, d)

    if a.ref:
        if a.ref not in fits:
            raise SystemExit(f"기준 사진을 못 읽었어요: {a.ref}")
        _, rn, rd = fits[a.ref]
        ref_txt = f"사진 {a.ref}"
    else:
        rn, rd = load_plane()
        ref_txt = f"plane.json ({config.PLANE_PATH})"
    print(f"기준 평면: {ref_txt}  (높이 {rd:.0f} mm, 기울기 {np.degrees(np.arccos(min(abs(rn[2]), 1))):.1f}°)\n")
    print(f"{'사진':<22}{'높이(mm)':>9}{'기울기(°)':>10}{'기준과 차이(°)':>15}{'높이 차(mm)':>12}{'바닥 비율':>10}  판정")
    for name, (f, n, d) in fits.items():
        tilt = float(np.degrees(np.arccos(min(abs(n[2]), 1.0))))
        diff = angle_deg(n, rn)
        h = height_map(deproject(f.depth, f.K), (rn, rd))
        h = h[~np.isnan(h)]
        ratio = float((np.abs(h) < config.H_MIN_MM).mean()) if len(h) else 0.0
        dd = abs(d - rd)
        ok = diff < 1.0 and dd < 5.0 and ratio > 0.3
        print(f"{name:<22}{d:>9.0f}{tilt:>10.1f}{diff:>15.2f}{dd:>12.1f}{ratio:>10.0%}  {'OK' if ok else '확인'}")
    print("\n'확인'이 붙은 사진은 평면이 다르거나 물체가 많아 바닥이 적게 보이는 경우예요. 그 사진은 기준 평면을 쓰지 않는 게 안전해요.")


if __name__ == "__main__":
    main()
