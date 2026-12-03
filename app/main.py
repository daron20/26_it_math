# -*- coding: utf-8 -*-
"""
main.py — 전체 실행 (녹화 재생 또는 합성 장면 → 결과 화면).

사용 예
  python main.py --source synthetic --detector B        # 녹화 없이 합성 장면으로 시험
  python main.py --source synthetic --detector C        # 합성 정답 마스크로 (그림자·겹침 시험)
  python main.py --source recordings/scene01.npz --detector A
  python main.py --source camera --detector B            # Femto Mega 실시간 (plane.json 필요)
  python main.py                                         # config.py 값 그대로

창이 뜨면 q로 종료. 중간 결과 그림은 config.DEBUG_DIR에 저장된다 (실시간은 s 키를 누를 때만).
"""
import argparse
import json
import time

import cv2

import config
from detectors import get_detector
from pipeline import results_to_dicts, run_once
from plane import fit_floor_plane, load_plane
from source import crop_frame, iter_averaged, iter_live_averaged, load_recording, make_synthetic
from viz import draw_results, save_debug


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(config.SOURCE), help='녹화 경로 | "synthetic" | "camera"')
    ap.add_argument("--detector", default=config.DETECTOR, help="A | B | C | YOLO")
    ap.add_argument("--no-window", action="store_true", help="결과 창을 띄우지 않음")
    args = ap.parse_args()

    # 1) 입력과 바닥 평면 준비 — 어느 입력이든 결국 Frame이 차례로 나오는 stream을 만든다
    gt, camera = None, None
    live = args.source == "camera"
    if args.source == "synthetic":
        frames, empty, gt, _ = make_synthetic()
        n, d, ratio = fit_floor_plane(empty.depth, empty.K)   # 합성은 빈 트레이도 같이 만들어짐
        plane = (n, d)
        print(f"[합성] 바닥 평면 n={n.round(4)}, d={d:.1f} mm (바닥 점 비율 {ratio:.0%})")
        stream = iter_averaged(frames, config.AVG_FRAMES)
    else:
        if not config.PLANE_PATH.exists():
            raise SystemExit(f"바닥 평면 파일이 없음: {config.PLANE_PATH}\n"
                             f"먼저 빈 트레이 녹화 → python record.py recordings/empty_tray.npz → python fit_plane.py recordings/empty_tray.npz")
        plane = load_plane()
        if live:
            from camera import FemtoCamera                    # 카메라 쓸 때만 pyorbbecsdk 필요
            camera = FemtoCamera().start()
            stream = iter_live_averaged(camera, config.LIVE_AVG_FRAMES)
            print(f"카메라 실시간, 최근 {config.LIVE_AVG_FRAMES}장 평균")
        else:
            frames = load_recording(args.source)
            stream = iter_averaged(frames, config.AVG_FRAMES)
            print(f"녹화 {len(frames)}장, {config.AVG_FRAMES}장씩 평균")
    print(f"검출기 {args.detector}")

    # 2) 검출기 고르기 (여기만 바뀌고 아래는 그대로)
    detector = get_detector(args.detector, plane=plane, gt=gt)
    label = args.detector + ("+Depth보완" if config.DEPTH_FALLBACK and args.detector in ("A", "YOLO") else "")

    # 3) 매 프레임 처리
    show = config.SHOW_WINDOW and not args.no_window
    prev = time.perf_counter()
    fps = None
    try:
        for k, frame in enumerate(stream):
            frame = crop_frame(frame, config.ROI)           # 트레이 영역만 (설정이 None 이면 전체)
            results, dbg = run_once(frame, detector, plane)
            now = time.perf_counter()
            fps = 1.0 / max(now - prev, 1e-6) if k > 0 else None
            prev = now

            img = draw_results(frame, results, fps=fps, detector_name=label, ms=dbg["ms"],
                              title="LIVE · RGB-D" if live else "REPLAY · RGB-D")
            # 실시간일 때는 매 프레임 저장하면 디스크가 차므로 s 키를 누를 때만 저장
            if config.SAVE_DEBUG and not live:
                save_debug(f"{args.detector}_{k:03d}", frame, dbg["hmap"], dbg["stages"], img)
            if not live:
                print(f"\n[프레임 묶음 {k}] 1회 판정 {dbg['ms']:.0f} ms")
                for row in results_to_dicts(results):
                    print(json.dumps(row, ensure_ascii=False))
            if show:
                cv2.imshow("result (q: quit, s: save)", img)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    save_debug(f"live_{args.detector}_{k:05d}", frame, dbg["hmap"], dbg["stages"], img)
                    print(f"[{k}] 중간 결과 저장 · 1회 판정 {dbg['ms']:.0f} ms")
                    for row in results_to_dicts(results):
                        print(json.dumps(row, ensure_ascii=False))
    finally:
        if camera is not None:
            camera.stop()

    if show:
        if not live:
            print("\n창에서 아무 키나 누르면 종료")
            cv2.waitKey(0)
        cv2.destroyAllWindows()
    if config.SAVE_DEBUG:
        print(f"중간 결과 그림: {config.DEBUG_DIR}")


if __name__ == "__main__":
    main()
