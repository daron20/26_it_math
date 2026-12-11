# -*- coding: utf-8 -*-
"""
from_cam.py — 우리가 찍은 사진(cam_폴더의 color/depth/camera.json)을 파이프라인이 읽는 녹화 폴더로 바꾼다.

파이프라인(recycle)이 읽는 폴더 모양:  rgb_0000.png, depth_0000.png(16비트 mm, Color에 정렬), K.json {"fx","fy","cx","cy"}
우리 cam_폴더 모양:                   color/<이름>.jpg, depth/<이름>.png, camera.json  (크롭한 폴더면 crop_rois.csv 도)

사용 예 (recycle 폴더에서):
  python from_cam.py --src ..\\trash\\cam_1130_crop --name A_s004_L0_001 --fit-plane
  python from_cam.py --src ..\\trash\\cam_1125 --name A_s003_L0_02 A_s006_L0_04 --out recordings
그다음:
  python pipeline.py --source recordings\\A_s004_L0_001 --detector YOLO
  python main.py     --source recordings\\A_s004_L0_001 --detector YOLO

옵션
  --src         cam_ 폴더 (color, depth, camera.json 이 들어 있는 곳)
  --name        사진 이름 (확장자 없이). 여러 개 가능. 폴더마다 recordings\\<이름>\\ 이 만들어짐
  --out         저장할 곳 (기본 recordings)
  --fit-plane   첫 사진의 Depth에서 가장 큰 평면(바닥)을 찾아 plane.json 으로 저장.
                빈 트레이 녹화가 없을 때의 임시 방법. 물체가 많이 쌓인 사진은 피하고, 카메라를 움직였으면 다시 해야 함.
크롭한 사진(crop_rois.csv 에 이름이 있으면): 카메라 중심 cx, cy 를 잘린 만큼(x0, y0) 옮겨서 K.json 에 적는다.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import config
from plane import deproject, fit_floor_plane, height_map, save_plane
from source import imread_kr, imwrite_kr


def read_roi(src: Path, name: str):
    """crop_rois.csv 에서 이 사진의 (x0, y0). 없으면 None."""
    p = src / "crop_rois.csv"
    if not p.exists():
        return None
    with open(p, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("file") == name:
                return int(row["x0"]), int(row["y0"])
    return None


def main():
    ap = argparse.ArgumentParser(description="cam_ 사진 → 파이프라인 녹화 폴더")
    ap.add_argument("--src", required=True)
    ap.add_argument("--name", required=True, nargs="+")
    ap.add_argument("--out", default="recordings")
    ap.add_argument("--fit-plane", action="store_true")
    a = ap.parse_args()

    src, out_root = Path(a.src), Path(a.out)
    cam_path = src / "camera.json"
    if not cam_path.exists():
        raise SystemExit(f"camera.json 이 없어요: {cam_path}")
    cam = json.loads(cam_path.read_text(encoding="utf-8"))
    for k in ("fx", "fy", "cx", "cy"):
        if k not in cam:
            raise SystemExit(f"camera.json 에 {k} 가 없어요: {cam_path}")

    first = None
    for name in a.name:
        cp, dp = src / "color" / f"{name}.jpg", src / "depth" / f"{name}.png"
        if not cp.exists() or not dp.exists():
            print(f"[건너뜀] {name}: color 또는 depth 파일이 없어요 ({cp.exists()=}, {dp.exists()=})")
            continue
        rgb = imread_kr(cp, cv2.IMREAD_COLOR)
        depth = imread_kr(dp, cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16:
            print(f"[건너뜀] {name}: depth 가 16비트 PNG 가 아니에요")
            continue
        if rgb.shape[:2] != depth.shape[:2]:
            print(f"[건너뜀] {name}: color {rgb.shape[:2]} 와 depth {depth.shape[:2]} 크기가 달라요 (Color에 정렬된 Depth가 필요)")
            continue
        K = dict(fx=cam["fx"], fy=cam["fy"], cx=cam["cx"], cy=cam["cy"])
        roi = read_roi(src, name)
        if roi is not None:
            K["cx"] -= roi[0]
            K["cy"] -= roi[1]
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        imwrite_kr(out / "rgb_0000.png", rgb)
        imwrite_kr(out / "depth_0000.png", depth)
        (out / "K.json").write_text(json.dumps({k: float(v) for k, v in K.items()}, indent=1), encoding="utf-8")
        valid = float((depth > 0).mean())
        print(f"[저장] {out}  크기 {rgb.shape[1]}×{rgb.shape[0]}  유효 Depth {valid:.0%}"
              + (f"  (크롭 x0={roi[0]}, y0={roi[1]} → cx={K['cx']:.1f}, cy={K['cy']:.1f})" if roi else ""))
        if first is None:
            first = (name, depth, (K["fx"], K["fy"], K["cx"], K["cy"]))

    if first is None:
        raise SystemExit("저장된 사진이 없어요")

    if a.fit_plane:
        name, depth, K = first
        n, d, ratio = fit_floor_plane(depth, K)
        save_plane(n, d)
        h = height_map(deproject(depth, K), (n, d))
        h = h[~np.isnan(h)]
        floor = h[np.abs(h) < config.H_MIN_MM]
        tilt = np.degrees(np.arccos(min(abs(n[2]), 1.0)))
        print(f"\n바닥 평면 저장: {config.PLANE_PATH}  (기준 사진 {name})")
        print(f"  카메라 높이 {d:.0f} mm, 기울기 {tilt:.1f}°, 바닥 점 비율 {ratio:.0%}, 높이 1~99% {np.percentile(h, 1):.0f} ~ {np.percentile(h, 99):.0f} mm")
        if ratio < 0.4:
            print("  ⚠ 바닥 점이 적어요. 물체가 많거나 Depth 가 많이 비었을 수 있어요 → 물체가 적은 사진으로 다시 해 보세요")
        if not (200 <= d <= 1200):
            print("  ⚠ 카메라 높이가 이상해요 (20~120 cm 밖). 바닥이 아닌 평면을 잡았을 수 있어요")


if __name__ == "__main__":
    sys.exit(main())
