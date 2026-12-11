# -*- coding: utf-8 -*-
"""
record.py — Femto Mega로 장면을 녹화한다 (RGB·Depth(Color 정렬)·K를 .npz 1개에 함께 저장).

사용:
    python record.py recordings/empty_tray.npz      # 빈 트레이 (바닥 평면용) ← 가장 먼저
    python record.py recordings/scene01.npz         # 물체 장면

키:
    스페이스  REC_FRAMES장 녹화해서 저장 (같은 이름이 있으면 _01, _02 …를 붙임)
    o        Depth 겹쳐 보기 켜기/끄기
    q / ESC  종료

화면 가운데 + 표시 위치의 거리(mm)가 나온다 → 카메라~트레이 약 700 mm인지 확인.
트레이가 고정이라 물체를 놓은 뒤 손을 치우고 녹화한다 (손이 찍히면 안 됨).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import config
from camera import FemtoCamera
from source import imwrite_kr, save_recording
from viz import _draw_texts, height_to_color


def next_free(path: Path) -> Path:
    """같은 이름이 있으면 덮어쓰지 않고 _01, _02 …를 붙인다."""
    if not path.exists():
        return path
    for i in range(1, 1000):
        p = path.with_name(f"{path.stem}_{i:02d}{path.suffix}")
        if not p.exists():
            return p
    raise RuntimeError("저장할 이름을 못 찾음")


def depth_overlay(rgb, depth, alpha=0.5, near=400, far=900):
    """Depth를 색으로 바꿔 Color 위에 겹친다 (정렬이 맞는지 눈으로 확인)."""
    d = np.clip(depth.astype(np.float32), near, far)
    d8 = (255 - (d - near) * 255.0 / (far - near)).astype(np.uint8)
    col = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
    out = rgb.copy()
    valid = depth > 0
    out[valid] = cv2.addWeighted(rgb, 1 - alpha, col, alpha, 0)[valid]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="저장 경로 (.npz)")
    ap.add_argument("--frames", type=int, default=config.REC_FRAMES)
    args = ap.parse_args()
    out = Path(args.out)

    overlay = True
    with FemtoCamera() as cam:
        print("스페이스: 녹화 / o: 겹쳐 보기 / q: 종료")
        for frame in cam:
            h, w = frame.depth.shape
            z = int(frame.depth[h // 2, w // 2])
            view = depth_overlay(frame.rgb, frame.depth) if overlay else frame.rgb.copy()
            cv2.drawMarker(view, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
            valid = (frame.depth > 0).mean()
            view = _draw_texts(view, [(10, 10, f"가운데 거리 {z} mm | 유효 Depth {valid:.0%} | 스페이스: {args.frames}장 녹화 → {out.name}",
                                       (255, 255, 255), 20)])
            cv2.imshow("record (space: rec, o: overlay, q: quit)", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("o"):
                overlay = not overlay
            if key == ord(" "):
                frames = []
                while len(frames) < args.frames:
                    f = cam.read()
                    if f is not None:
                        frames.append(f)
                path = next_free(out)
                save_recording(frames, path)
                # 확인용 미리보기 그림도 같이 저장
                imwrite_kr(path.with_suffix(".png"), frames[-1].rgb)
                print(f"저장: {path}  ({len(frames)}장, K={tuple(round(x, 2) for x in frames[0].K)})")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
