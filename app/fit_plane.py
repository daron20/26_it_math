# -*- coding: utf-8 -*-
"""
fit_plane.py — 빈 트레이 녹화로 바닥 평면을 구해 plane.json에 저장한다. (오프라인, 카메라 위치가 바뀔 때마다 1번)

사용:  python fit_plane.py recordings/empty_tray.npz
"""
import sys

import numpy as np

import config
from plane import deproject, fit_floor_plane, height_map, save_plane
from source import average_frames, crop_frame, imwrite_kr, load_recording
from viz import height_to_color


def main():
    if len(sys.argv) < 2:
        raise SystemExit("사용: python fit_plane.py <빈 트레이 녹화 경로>")
    frames = load_recording(sys.argv[1])
    frame = crop_frame(average_frames(frames), config.ROI)  # 여러 장 평균으로 노이즈 감소 (+ 트레이 영역만)
    n, d, ratio = fit_floor_plane(frame.depth, frame.K)
    save_plane(n, d)
    print(f"바닥 평면 저장: {config.PLANE_PATH}")
    print(f"  n = {n.round(4)},  d(카메라 높이) = {d:.1f} mm,  바닥 점 비율 = {ratio:.0%}")

    # 확인용: 빈 트레이의 높이맵은 거의 0이어야 한다. 남은 굴곡이 H_MIN_MM보다 크면 기준을 올려야 함
    h = height_map(deproject(frame.depth, frame.K), (n, d))
    p1, p99 = np.nanpercentile(h, [1, 99])
    print(f"  빈 트레이 높이 1~99%: {p1:.1f} ~ {p99:.1f} mm  (H_MIN_MM = {config.H_MIN_MM})")
    if p99 > config.H_MIN_MM:
        print("  ⚠ 트레이 굴곡/노이즈가 H_MIN_MM보다 큼 → config.H_MIN_MM을 올리거나 트레이를 확인")
    imwrite_kr(config.DEBUG_DIR / "empty_tray_height.png", height_to_color(h, vmax=30))


if __name__ == "__main__":
    main()
