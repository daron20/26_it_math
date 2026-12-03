"""3단계 · Depth를 Color에 정렬(D2C)해서 겹쳐 보기.

정렬 후 Depth는 Color와 같은 해상도 · 같은 픽셀 격자 → Color의 (u, v)에서 바로 거리를 읽을 수 있다.

실행:  python 02_view_aligned.py
옵션:  --color 1280x720  Color 해상도 (기본 1280x720)
       --depth 640x576   Depth 해상도 (기본 = SDK 기본값)
       --fps 30          프레임 속도
       --near 250 --far 2500   Depth 컬러맵 범위 (mm)
키:    q / ESC 종료 · o 겹치기 켜기/끄기 · [ ] 겹치기 투명도
마우스: 화면 위에 올리면 그 점의 거리 (mm)
"""
import argparse
import sys

import cv2
import numpy as np
from pyorbbecsdk import AlignFilter, Config, OBFormat, OBFrameAggregateOutputMode, OBSensorType, OBStreamType

from femto_utils import (FAR_MM, NEAR_MM, FpsMeter, colorize, depth_to_mm, fit, frame_to_bgr, open_pipeline,
                         parse_res, pick_profile, profile_text, put)

VIEW_W, VIEW_H = 1280, 720
WIN = "Femto Mega - Depth aligned to Color  (q: quit, o: overlay, [ ]: alpha)"
mouse = [-1, -1]


def on_mouse(event, x, y, flags, param):
    mouse[0], mouse[1] = x, y


def main():
    ap = argparse.ArgumentParser(description="Femto Mega Depth → Color 정렬 보기")
    ap.add_argument("--color", default="1280x720", help="예: 1280x720 · 1920x1080")
    ap.add_argument("--depth", default="", help="예: 640x576 · 512x512")
    ap.add_argument("--fps", type=int, default=0, help="예: 30 · 15")
    ap.add_argument("--near", type=int, default=NEAR_MM)
    ap.add_argument("--far", type=int, default=FAR_MM)
    args = ap.parse_args()

    pipeline = open_pipeline()
    if pipeline is None:
        return 1
    dw, dh = parse_res(args.depth)
    cw, ch = parse_res(args.color)
    depth_p = pick_profile(pipeline, OBSensorType.DEPTH_SENSOR, dw, dh, args.fps, (OBFormat.Y16,))
    color_p = pick_profile(pipeline, OBSensorType.COLOR_SENSOR, cw, ch, args.fps,
                           (OBFormat.RGB, OBFormat.MJPG, OBFormat.UNKNOWN_FORMAT))
    config = Config()
    config.enable_stream(depth_p)
    config.enable_stream(color_p)
    config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    try:
        pipeline.enable_frame_sync()
    except Exception as e:
        print("프레임 동기화 켜기 실패 → README 3. 메타데이터 등록 확인:", e)
    try:
        pipeline.start(config)
    except Exception as e:
        print("시작 실패:", e, "→ 해상도 · fps 조합 확인 (python 00_check_device.py) · 고해상도는 12V 어댑터")
        return 1
    print("Depth", profile_text(depth_p), "| Color", profile_text(color_p))

    align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)     # D2C: Depth → Color 격자
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    fps, overlay, alpha, k = FpsMeter(), True, 0.5, None
    try:
        while True:
            frames = pipeline.wait_for_frames(1000)
            if frames is None:
                continue
            aligned = align.process(frames)
            if aligned is None:
                continue
            aligned = aligned.as_frame_set()
            cf, df = aligned.get_color_frame(), aligned.get_depth_frame()
            if cf is None or df is None:
                continue
            color = frame_to_bgr(cf)
            if color is None:
                continue
            depth = depth_to_mm(df)                                  # Color와 같은 크기 (H, W), mm
            if depth.shape[:2] != color.shape[:2]:
                depth = cv2.resize(depth, (color.shape[1], color.shape[0]), interpolation=cv2.INTER_NEAREST)
            if k is None:                                            # 스트림이 시작된 뒤에 읽는다
                k = pipeline.get_camera_param().rgb_intrinsic
                print(f"Color 내부 파라미터  fx={k.fx:.2f} fy={k.fy:.2f} cx={k.cx:.2f} cy={k.cy:.2f}  ({k.width}x{k.height})")

            view = color.copy()
            if overlay:
                valid = depth > 0
                mixed = cv2.addWeighted(color, 1 - alpha, colorize(depth, args.near, args.far), alpha, 0)
                view[valid] = mixed[valid]
            disp, s, ox, oy = fit(view, VIEW_W, VIEW_H)
            mx, my = mouse
            if 0 <= mx < VIEW_W and 0 <= my < VIEW_H:
                u, v = int((mx - ox) / s), int((my - oy) / s)
                if 0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]:
                    z = depth[v, u]
                    cv2.drawMarker(disp, (mx, my), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
                    put(disp, f"({u}, {v})  " + (f"{z:.0f} mm" if z > 0 else "no depth"), (12, VIEW_H - 16), 0.8)
            put(disp, f"D2C  Color {cf.get_width()}x{cf.get_height()}   {fps.tick():.1f} FPS   overlay "
                      + (f"{alpha:.1f}" if overlay else "off"), (12, 30), 0.7)

            cv2.imshow(WIN, disp)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("o"):
                overlay = not overlay
            elif key == ord("["):
                alpha = max(0.1, alpha - 0.1)
            elif key == ord("]"):
                alpha = min(0.9, alpha + 0.1)
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
