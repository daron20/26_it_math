"""5단계 · 학습/평가용 사진 촬영 (YOLO 없이 가볍게). Color + Color에 정렬한 Depth를 장면 이름과 함께 저장.
(2026-12 추가) IR 영상도 같이 저장 — 투명 페트 vs 유리 구분 실험용. 원본은 04_capture_before_ir.py

femto_utils.py 와 같은 폴더에 두고 실행한다.

실행:  python 04_capture.py --group A      (A = 학습용 물체로 찍을 때)
       python 04_capture.py --group B      (B = 평가용으로 빼 둔 물체로 찍을 때)
옵션:  --out cam_1125        저장 폴더 (기본: cam_오늘날짜)
       --color 1280x720      Color 해상도 (중간에 바꾸지 말 것)
       --depth 640x576 --fps 30
       --no-ir               IR 저장 끄기 (예전과 똑같이 Color + Depth만)
키:    SPACE / s   지금 화면 저장 (같은 장면에서 물체 위치·방향을 바꿔 가며 2~3장)
       n           다음 장면 (물체 조합을 바꿀 때)
       0 1 2 3     겹침 단계 L0~L3 지정 (0 = 안 겹침)
       e           빈 배경 모드 켜기/끄기 (물체 없이 배경만 찍을 때)
       i           오른쪽 화면을 Depth ↔ IR 로 바꿔 보기 (저장 내용은 같음)
       q / ESC     종료
화면:  왼쪽 Color (가운데 + 지점의 거리 표시), 오른쪽 Depth (검은 곳 = 측정 안 됨)

저장 구조:
  cam_1125/
  ├─ color/    A_s001_L0_01.jpg ...   ← 라벨링 · 학습 · 평가에 쓰는 원본
  ├─ depth/    A_s001_L0_01.png ...   ← Color와 같은 크기, 값 = mm (16비트)
  ├─ preview/  A_s001_L0_01.jpg ...   ← 찍은 순간 화면 (확인용)
  ├─ ir/        A_s001_L0_01.png ...   ← (추가) IR 원본 16비트. Depth 카메라 해상도(예 640x576), Color와 정렬 안 됨
  ├─ ir_view/   A_s001_L0_01.jpg ...   ← (추가) IR을 눈으로 보기 쉽게 8비트로 늘린 것 (확인용, 분석엔 ir/ 사용)
  ├─ depth_raw/ A_s001_L0_01.png ...   ← (추가) 정렬 전 Depth(mm, 16비트). IR과 픽셀이 1:1로 같은 위치
  ├─ shots.csv                        ← 한 장에 한 줄. note 칸에 물체 메모를 나중에 적기
  └─ camera.json                      ← Color 내부 파라미터 (나중에 mm 크기 계산용)
                                         + (추가) ir_profile, depth_intrinsic, depth_to_color (IR→Color 좌표 변환용)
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


def ir_to_array(ir_frame):
    """IR 프레임 → (H, W) 배열. Femto Mega는 보통 Y16(16비트), 혹시 8비트면 uint8 그대로."""
    w, h = ir_frame.get_width(), ir_frame.get_height()
    buf = np.frombuffer(ir_frame.get_data(), dtype=np.uint8)
    if buf.size == w * h:
        return buf.reshape(h, w).copy()
    return buf.view(np.uint16)[:w * h].reshape(h, w).copy()


def ir_to_view(ir):
    """IR → 8비트 회색 (상위 1% 밝기를 255로 맞춰 늘림). 눈으로 확인하는 용도."""
    hi = float(np.percentile(ir, 99)) or 1.0
    return np.clip(ir.astype(np.float32) * (255.0 / hi), 0, 255).astype(np.uint8)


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
    ap.add_argument("--no-ir", action="store_true", help="IR 저장 끄기")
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
    # IR은 Depth와 같은 센서(ToF)라서 해상도 · fps를 Depth와 똑같이 맞춘다
    ir_p = None
    if not args.no_ir:
        try:
            ir_p = pick_profile(pipeline, OBSensorType.IR_SENSOR, depth_p.get_width(), depth_p.get_height(),
                                depth_p.get_fps(), (OBFormat.Y16, OBFormat.Y8))
        except Exception as e:
            print("IR 스트림을 찾지 못함 → IR 없이 촬영:", e)

    def make_config(with_ir):
        config = Config()
        config.enable_stream(depth_p)
        config.enable_stream(color_p)
        if with_ir:
            config.enable_stream(ir_p)
        config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        return config

    try:
        pipeline.enable_frame_sync()
    except Exception as e:
        print("프레임 동기화 켜기 실패 → README 3. 메타데이터 등록 확인:", e)
    try:
        pipeline.start(make_config(ir_p is not None))
    except Exception as e:
        if ir_p is None:
            print("시작 실패:", e, "→ python 00_check_device.py 로 해상도 · fps 조합 확인")
            return 1
        print("IR까지 켜서 시작 실패:", e, "→ IR 없이 다시 시작")
        ir_p = None
        try:
            pipeline.start(make_config(False))
        except Exception as e2:
            print("시작 실패:", e2, "→ python 00_check_device.py 로 해상도 · fps 조합 확인")
            return 1
    print("Depth", profile_text(depth_p), "| Color", profile_text(color_p),
          "| IR", profile_text(ir_p) if ir_p is not None else "꺼짐")
    if ir_p is not None:
        for k in ("ir", "ir_view", "depth_raw"):
            dirs[k] = os.path.join(args.out, k)
            os.makedirs(dirs[k], exist_ok=True)

    align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
    scene = next_scene_no(dirs["color"], group)
    level, empty, shot, n_saved, flash, intr_saved = 0, False, 0, 0, 0, False
    show_ir, ir_missing = False, 0
    print(f"그룹 {group} · 장면 {scene:03d}부터 시작. SPACE 저장, n 다음 장면, 0~3 겹침 단계, e 빈 배경, q 종료")

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            frames = pipeline.wait_for_frames(1000)
            if frames is None:
                continue
            # IR과 정렬 전 Depth는 정렬(align) 하기 전에 numpy로 복사해 둔다 (IR은 Depth 카메라 시점 그대로)
            ir_img = raw_depth = None
            if ir_p is not None:
                irf, rdf = frames.get_ir_frame(), frames.get_depth_frame()
                if irf is not None and rdf is not None:
                    ir_img, raw_depth = ir_to_array(irf), depth_to_mm(rdf)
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
                cam = pipeline.get_camera_param()
                k = cam.rgb_intrinsic
                info = {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy,
                        "width": k.width, "height": k.height,
                        "color_profile": profile_text(color_p), "depth_profile": profile_text(depth_p)}
                if ir_p is not None:                              # 기존 키는 그대로, IR용 키만 덧붙임
                    info["ir_profile"] = profile_text(ir_p)
                    info["ir_note"] = ("ir/, depth_raw/ = Depth camera pixels (not aligned to color). "
                                       "ir/ = raw 16-bit. depth_raw/ = mm. P_color = R * P_depth + t (mm)")
                    try:
                        dk = cam.depth_intrinsic
                        info["depth_intrinsic"] = {"fx": dk.fx, "fy": dk.fy, "cx": dk.cx, "cy": dk.cy,
                                                   "width": dk.width, "height": dk.height}
                        info["depth_to_color"] = {
                            "R": np.asarray(cam.transform.rot, dtype=float).reshape(3, 3).tolist(),
                            "t_mm": np.asarray(cam.transform.transform, dtype=float).reshape(3).tolist()}
                    except Exception as e:
                        print("Depth 내부 파라미터 / 변환 읽기 실패 (IR 저장은 계속):", e)
                with open(os.path.join(args.out, "camera.json"), "w", encoding="utf-8") as f:
                    json.dump(info, f, indent=2)
                intr_saved = True

            # 가운데 21x21 영역의 거리 (카메라 높이 맞추기용)
            h, w = depth.shape[:2]
            patch = depth[h // 2 - 10:h // 2 + 11, w // 2 - 10:w // 2 + 11]
            vals = patch[patch > 0]
            center = float(np.median(vals)) if vals.size else 0.0
            valid = float((depth > 0).mean()) * 100

            cpan, _, _, _ = fit(color, PANEL_W, PANEL_H)
            if show_ir and ir_img is not None:
                dpan, _, _, _ = fit(cv2.cvtColor(ir_to_view(ir_img), cv2.COLOR_GRAY2BGR), PANEL_W, PANEL_H)
            else:
                dpan, _, _, _ = fit(colorize(depth, args.near, args.far), PANEL_W, PANEL_H, nearest=True)
            for pan in (cpan, dpan):
                cv2.drawMarker(pan, (PANEL_W // 2, PANEL_H // 2), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
            tag = "BG" if empty else f"L{level}"
            put(cpan, f"{group}  scene {scene:03d}  {tag}  shot {shot}   saved {n_saved}", (10, 26), 0.6)
            put(cpan, f"center {center:.0f} mm" if center else "center: no depth", (10, PANEL_H - 14), 0.6)
            if show_ir and ir_img is not None:
                put(dpan, "IR (depth camera view, not aligned)", (10, 26), 0.6)
            else:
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
                if ir_img is not None:
                    imwrite(os.path.join(dirs["ir"], name + ".png"), ir_img, ".png")
                    imwrite(os.path.join(dirs["ir_view"], name + ".jpg"), ir_to_view(ir_img), ".jpg")
                    imwrite(os.path.join(dirs["depth_raw"], name + ".png"),
                            np.clip(np.round(raw_depth), 0, 65535).astype(np.uint16), ".png")
                elif ir_p is not None:
                    ir_missing += 1
                    print("  ※ 이 장은 IR 프레임이 없어 IR 저장 못 함")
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
            elif key == ord("i"):
                show_ir = not show_ir
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
    print(f"이번에 저장한 장수: {n_saved} → {args.out}")
    if ir_p is not None and ir_missing:
        print(f"  IR이 빠진 장수: {ir_missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
