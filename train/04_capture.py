"""5단계 · 학습/평가용 사진 촬영 (YOLO 없이 가볍게). Color + Color에 정렬한 Depth를 장면 이름과 함께 저장.

femto_utils.py 와 같은 폴더에 두고 실행한다.

실행:  python 04_capture.py --group A      (A = 학습용 물체로 찍을 때)
       python 04_capture.py --group B      (B = 평가용으로 빼 둔 물체로 찍을 때)
옵션:  --out cam_1125        저장 폴더 (기본: cam_오늘날짜)
       --color 1280x720      Color 해상도 (중간에 바꾸지 말 것)
       --depth 640x576 --fps 30
키:    SPACE / s   지금 화면 저장 (같은 장면에서 물체 위치·방향을 바꿔 가며 2~3장)
       n           다음 장면 (물체 조합을 바꿀 때)
       0 1 2 3     겹침 단계 L0~L3 지정 (0 = 안 겹침)
       e           빈 배경 모드 켜기/끄기 (물체 없이 배경만 찍을 때)
       q / ESC     종료
화면:  왼쪽 Color (가운데 + 지점의 거리 표시), 오른쪽 Depth (검은 곳 = 측정 안 됨)

저장 구조:
  cam_1125/
  ├─ color/    A_s001_L0_01.jpg ...   ← 라벨링 · 학습 · 평가에 쓰는 원본
  ├─ depth/    A_s001_L0_01.png ...   ← Color와 같은 크기, 값 = mm (16비트)
  ├─ preview/  A_s001_L0_01.jpg ...   ← 찍은 순간 화면 (확인용)
  ├─ shots.csv                        ← 한 장에 한 줄. note 칸에 물체 메모를 나중에 적기
  └─ camera.json                      ← Color 내부 파라미터 (나중에 mm 크기 계산용)
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
from pyorbbecsdk import AlignFilter, Config, OBFormat, OBFrameAggregateOutputMode, OBSensorType, OBStreamType

from femto_utils import (FAR_MM, NEAR_MM, colorize, depth_to_mm, fit, frame_to_bgr, open_pipeline, parse_res,
                         pick_profile, profile_text, put)

PANEL_W, PANEL_H = 640, 360
WIN = "Capture  (space: save, n: next scene, 0-3: overlap, e: empty bg, q: quit)"
LOG_HEADER = ["file", "group", "scene", "overlap", "shot", "time", "center_mm", "depth_valid_pct", "note"]


def imwrite(path, img, ext, params=()):
    """한글 경로에서도 저장되게 imencode + tofile"""
    cv2.imencode(ext, img, list(params))[1].tofile(path)


def next_scene_no(color_dir, group):
    """이미 저장된 장면 번호의 다음 번호 (프로그램을 껐다 켜도 이어서 번호가 붙음)"""
    nums = []
    for f in os.listdir(color_dir):
        p = f.split("_")
        if len(p) >= 2 and p[0] == group and p[1].startswith("s") and p[1][1:].isdigit():
            nums.append(int(p[1][1:]))
    return max(nums) + 1 if nums else 1


def main():
    ap = argparse.ArgumentParser(description="Femto Mega 촬영 (Color + 정렬 Depth)")
    ap.add_argument("--group", default="A", help="A = 학습용 물체, B = 평가용 물체")
    ap.add_argument("--out", default="cam_" + time.strftime("%m%d"))
    ap.add_argument("--color", default="1280x720")
    ap.add_argument("--depth", default="")
    ap.add_argument("--fps", type=int, default=0)
    ap.add_argument("--near", type=int, default=NEAR_MM)
    ap.add_argument("--far", type=int, default=FAR_MM)
    args = ap.parse_args()

    group = args.group.replace("_", "").strip() or "A"
    dirs = {k: os.path.join(args.out, k) for k in ("color", "depth", "preview")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    log_path = os.path.join(args.out, "shots.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(LOG_HEADER)

    # ---- 카메라 열기 (02_view_aligned.py 와 같은 방식) ----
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
        print("시작 실패:", e, "→ python 00_check_device.py 로 해상도 · fps 조합 확인")
        return 1
    print("Depth", profile_text(depth_p), "| Color", profile_text(color_p))

    align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
    scene = next_scene_no(dirs["color"], group)
    level, empty, shot, n_saved, flash, intr_saved = 0, False, 0, 0, 0, False
    print(f"그룹 {group} · 장면 {scene:03d}부터 시작. SPACE 저장, n 다음 장면, 0~3 겹침 단계, e 빈 배경, q 종료")

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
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
            depth = depth_to_mm(df)
            if depth.shape[:2] != color.shape[:2]:
                depth = cv2.resize(depth, (color.shape[1], color.shape[0]), interpolation=cv2.INTER_NEAREST)

            if not intr_saved:                                    # 스트림이 시작된 뒤에 한 번만 저장
                k = pipeline.get_camera_param().rgb_intrinsic
                with open(os.path.join(args.out, "camera.json"), "w", encoding="utf-8") as f:
                    json.dump({"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy,
                               "width": k.width, "height": k.height,
                               "color_profile": profile_text(color_p), "depth_profile": profile_text(depth_p)},
                              f, indent=2)
                intr_saved = True

            # 가운데 21x21 영역의 거리 (카메라 높이 맞추기용)
            h, w = depth.shape[:2]
            patch = depth[h // 2 - 10:h // 2 + 11, w // 2 - 10:w // 2 + 11]
            vals = patch[patch > 0]
            center = float(np.median(vals)) if vals.size else 0.0
            valid = float((depth > 0).mean()) * 100

            cpan, _, _, _ = fit(color, PANEL_W, PANEL_H)
            dpan, _, _, _ = fit(colorize(depth, args.near, args.far), PANEL_W, PANEL_H, nearest=True)
            for pan in (cpan, dpan):
                cv2.drawMarker(pan, (PANEL_W // 2, PANEL_H // 2), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
            tag = "BG" if empty else f"L{level}"
            put(cpan, f"{group}  scene {scene:03d}  {tag}  shot {shot}   saved {n_saved}", (10, 26), 0.6)
            put(cpan, f"center {center:.0f} mm" if center else "center: no depth", (10, PANEL_H - 14), 0.6)
            put(dpan, f"depth valid {valid:.0f}%", (10, 26), 0.6)
            view = np.hstack([cpan, dpan])
            if flash > 0:                                         # 저장하면 초록 테두리가 잠깐 깜빡임
                cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (0, 255, 0), 8)
                flash -= 1

            cv2.imshow(WIN, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord(" "), ord("s")):
                shot += 1
                n_saved += 1
                name = f"{group}_s{scene:03d}_{tag}_{shot:02d}"
                imwrite(os.path.join(dirs["color"], name + ".jpg"), color, ".jpg", (cv2.IMWRITE_JPEG_QUALITY, 95))
                imwrite(os.path.join(dirs["depth"], name + ".png"),
                        np.clip(np.round(depth), 0, 65535).astype(np.uint16), ".png")
                imwrite(os.path.join(dirs["preview"], name + ".jpg"), view, ".jpg")
                with open(log_path, "a", newline="", encoding="utf-8-sig") as f:
                    csv.writer(f).writerow([name, group, f"s{scene:03d}", tag, shot,
                                            time.strftime("%Y-%m-%d %H:%M:%S"), f"{center:.0f}", f"{valid:.0f}", ""])
                flash = 4
                print("저장:", name)
            elif key == ord("n"):
                scene += 1
                shot = 0
                print(f"→ 장면 {scene:03d}")
            elif ord("0") <= key <= ord("3"):
                level, empty = key - ord("0"), False
            elif key == ord("e"):
                empty = not empty
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
    print(f"이번에 저장한 장수: {n_saved} → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
