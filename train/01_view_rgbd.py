"""2단계 · Color + Depth 나란히 보기 (정렬 없음).

실행:  python 01_view_rgbd.py
옵션:  --depth 640x576   Depth 해상도 (640x576 NFOV · 512x512 WFOV 등, 기본 = SDK 기본값)
       --color 1280x720  Color 해상도 (기본 = SDK 기본값)
       --fps 30          프레임 속도 (기본 = SDK 기본값)
       --near 250 --far 2500   Depth 컬러맵 범위 (mm)
키:    q / ESC 종료
마우스: Depth 화면 위에 올리면 그 점의 거리 (mm)
"""
import argparse
import sys

import cv2
import numpy as np
from pyorbbecsdk import Config, OBFormat, OBFrameAggregateOutputMode, OBSensorType

from femto_utils import (FAR_MM, NEAR_MM, FpsMeter, colorize, depth_to_mm, fit, frame_to_bgr, open_pipeline,
                         parse_res, pick_profile, profile_text, put)

PANEL_W, PANEL_H = 640, 480
WIN = "Femto Mega - Color | Depth  (q: quit)"
mouse = [-1, -1]


def on_mouse(event, x, y, flags, param):
    mouse[0], mouse[1] = x, y


def main():
    ap = argparse.ArgumentParser(description="Femto Mega Color + Depth 보기")
    ap.add_argument("--depth", default="", help="예: 640x576 · 320x288 · 512x512 · 1024x1024")
    ap.add_argument("--color", default="", help="예: 1280x720 · 1920x1080")
    ap.add_argument("--fps", type=int, default=0, help="예: 30 · 15 · 5")
    ap.add_argument("--near", type=int, default=NEAR_MM)
    ap.add_argument("--far", type=int, default=FAR_MM)
    args = ap.parse_args()

    pipeline = open_pipeline()
    if pipeline is None:
        return 1
    dw, dh = parse_res(args.depth)
    cw, ch = parse_res(args.color)
    depth_p = pick_profile(pipeline, OBSensorType.DEPTH_SENSOR, dw, dh, args.fps, (OBFormat.Y16,))
    color_p = pick_profile(pipeline, OBSensorType.COLOR_SENSOR, cw, ch, args.fps, (OBFormat.MJPG, OBFormat.UNKNOWN_FORMAT))
    config = Config()
    config.enable_stream(depth_p)
    config.enable_stream(color_p)
    config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)  # Color · Depth 둘 다 있을 때만
    try:
        pipeline.enable_frame_sync()                       # Color · Depth 시각 맞추기
    except Exception as e:
        print("프레임 동기화 켜기 실패 → README 3. 메타데이터 등록 확인:", e)
    try:
        pipeline.start(config)
    except Exception as e:
        print("시작 실패:", e, "→ 해상도 · fps 조합 확인 (python 00_check_device.py) · 고해상도는 12V 어댑터")
        return 1
    print("Depth", profile_text(depth_p), "| Color", profile_text(color_p))

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    fps = FpsMeter()
    try:
        while True:
            frames = pipeline.wait_for_frames(1000)
            if frames is None:
                continue
            cf, df = frames.get_color_frame(), frames.get_depth_frame()
            if cf is None or df is None:
                continue
            color = frame_to_bgr(cf)
            if color is None:
                continue
            depth = depth_to_mm(df)

            cpan, _, _, _ = fit(color, PANEL_W, PANEL_H)
            dpan, s, ox, oy = fit(colorize(depth, args.near, args.far), PANEL_W, PANEL_H, nearest=True)
            mx, my = mouse[0] - PANEL_W, mouse[1]          # Depth 패널 기준 좌표
            if 0 <= mx < PANEL_W and 0 <= my < PANEL_H:
                u, v = int((mx - ox) / s), int((my - oy) / s)
                if 0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]:
                    z = depth[v, u]
                    cv2.drawMarker(dpan, (mx, my), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
                    put(dpan, f"({u}, {v})  " + (f"{z:.0f} mm" if z > 0 else "no depth"), (10, PANEL_H - 14), 0.7)
            put(cpan, f"Color {cf.get_width()}x{cf.get_height()}", (10, 26))
            put(dpan, f"Depth {df.get_width()}x{df.get_height()}   {fps.tick():.1f} FPS", (10, 26))

            cv2.imshow(WIN, np.hstack([cpan, dpan]))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
