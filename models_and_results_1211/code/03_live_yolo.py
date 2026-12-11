"""4단계 · Femto Mega 실시간 + YOLO-seg 예측 (부드러운 화면 버전).

화면은 카메라 속도로 계속 나오고, YOLO 예측은 뒤에서 따로 돌면서 끝날 때마다 마스크를 갱신한다.
그래서 마스크가 물체를 조금(예측 시간만큼) 늦게 따라온다.
femto_utils.py 와 같은 폴더에 두고 실행한다.

실행:  python 03_live_yolo.py
옵션:  --model best_aihub_v1.pt   학습한 모델 (.pt 파일 또는 OpenVINO로 변환한 폴더)
       --imgsz 640               예측 크기. 480 · 416 으로 줄이면 빨라짐 (작은 물체는 놓칠 수 있음)
       --conf 0.25               이 이상이면 표시
       --conf-ok 0.50            이보다 낮으면 CHECK(확인 필요)  (--thr 를 주면 안 씀)
       --thr thresholds.json     12_thresholds.py 가 정한 클래스별 기준값. 기준보다 낮은 예측은 other 로 표시
                                 (화면에 "other<-pet 0.41" 처럼 원래 답도 같이 보여 줌)
       --table-mm 700            바닥(트레이)까지의 거리. 주면 물체 높이(mm)도 표시
       --device 0                GPU가 있을 때만
       --color 1280x720 --depth 640x576 --fps 30
키:    s  지금 화면 저장 (모델 확인용. 학습용 사진은 04_capture.py로 찍기)
       q / ESC  종료
"""
import argparse
import csv
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
from pyorbbecsdk import AlignFilter, Config, OBFormat, OBFrameAggregateOutputMode, OBSensorType, OBStreamType
from ultralytics import YOLO

from femto_utils import (FpsMeter, depth_to_mm, frame_to_bgr, open_pipeline, parse_res, pick_profile, profile_text,
                         put)

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]
COLORS = [(255, 128, 0), (0, 200, 255), (0, 220, 0), (200, 0, 200), (0, 0, 255), (255, 255, 0)]   # BGR
WIN = "Femto Mega + YOLO  (s: save, q: quit)"


def imwrite(path, img, ext=".png", params=()):
    """한글 경로에서도 저장되게 imencode + tofile"""
    cv2.imencode(ext, img, list(params))[1].tofile(path)


def measure(result, depth, table_mm):
    """검출된 물체마다 (클래스, 신뢰도, 폴리곤, 중앙 거리, 위쪽 거리, 높이).
    거리 = 마스크 안의 유효한 Depth 값. 위쪽 거리 = 하위 10% (카메라에 가장 가까운 면)."""
    out = []
    if result.masks is None:
        return out
    h, w = depth.shape[:2]
    for poly, c, p in zip(result.masks.xy, result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        if len(poly) < 3:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        vals = depth[(m > 0) & (depth > 0)]
        if vals.size < 20:                       # 투명 물체 등은 Depth가 비는 경우가 있다
            med = top = height = None
        else:
            med, top = float(np.median(vals)), float(np.percentile(vals, 10))
            height = max(0.0, table_mm - top) if table_mm else None
        out.append((int(c), float(p), np.asarray(poly), med, top, height))
    return out


OTHER = NAMES.index("other")


def apply_thr(dets, thr):
    """기준값보다 낮은 예측은 other 로. 반환 튜플 끝에 원래 클래스(바뀐 경우만, 아니면 None)"""
    out = []
    for cid, p, poly, med, top, height in dets:
        orig = None
        if thr is not None and cid != OTHER and cid < len(NAMES) and p < thr.get(NAMES[cid], 0.0):
            orig, cid = cid, OTHER
        out.append((cid, p, poly, med, top, height, orig))
    return out


def label_of(cid, orig):
    name = NAMES[cid] if cid < len(NAMES) else str(cid)
    return f"{name}<-{NAMES[orig]}" if orig is not None else name


def draw(color, dets, conf_ok):
    """현재 Color 프레임 위에 마지막 예측 결과(마스크 반투명 + 윤곽 + 글자)를 그린다"""
    view = color.copy()
    if not dets:
        return view
    overlay = view.copy()
    for cid, p, poly, med, top, height, orig in dets:
        cv2.fillPoly(overlay, [np.round(poly).astype(np.int32)], COLORS[cid % len(COLORS)])
    view = cv2.addWeighted(overlay, 0.4, view, 0.6, 0)
    for cid, p, poly, med, top, height, orig in dets:
        pts = np.round(poly).astype(np.int32)
        cv2.polylines(view, [pts], True, COLORS[cid % len(COLORS)], 2)
        txt = f"{label_of(cid, orig)} {p:.2f}"
        txt += f" {med:.0f}mm" if med else " no-depth"
        if height is not None:
            txt += f" h{height:.0f}"
        if p < conf_ok:
            txt += " CHECK"
        x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
        put(view, txt, (max(x, 8), max(y - 6, 20)), 0.6)
    return view


class Detector(threading.Thread):
    """뒤에서 계속 돌면서 가장 최근 프레임만 예측한다 (밀린 프레임은 버림)"""

    def __init__(self, model, conf, imgsz, table_mm, device="", thr=None):
        super().__init__(daemon=True)
        self.model, self.conf, self.imgsz, self.table_mm = model, conf, imgsz, table_mm
        self.thr = thr                                   # 클래스별 기준값 (None 이면 안 씀)
        self.kw = {"device": device} if device else {}
        self.lock = threading.Lock()
        self.job, self.dets, self.ms, self.n_done = None, [], 0.0, 0
        self.running = True

    def submit(self, color, depth):
        with self.lock:
            self.job = (color, depth)

    def latest(self):
        with self.lock:
            return self.dets, self.ms, self.n_done

    def run(self):
        while self.running:
            with self.lock:
                job, self.job = self.job, None
            if job is None:
                time.sleep(0.005)
                continue
            color, depth = job
            t0 = time.perf_counter()
            r = self.model.predict(color, conf=self.conf, imgsz=self.imgsz, verbose=False,
                                   agnostic_nms=self.thr is not None, **self.kw)[0]   # 기준값을 쓰면 물체당 답 하나
            dets = apply_thr(measure(r, depth, self.table_mm), self.thr)
            with self.lock:
                self.dets, self.ms, self.n_done = dets, (time.perf_counter() - t0) * 1000, self.n_done + 1


def main():
    ap = argparse.ArgumentParser(description="Femto Mega 실시간 + YOLO-seg")
    ap.add_argument("--model", default="best_aihub_v1.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--conf-ok", type=float, default=0.50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--table-mm", type=float, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--color", default="1280x720")
    ap.add_argument("--depth", default="")
    ap.add_argument("--fps", type=int, default=0)
    ap.add_argument("--save-dir", default="live_check")
    ap.add_argument("--thr", default="", help="12_thresholds.py 가 만든 thresholds.json")
    args = ap.parse_args()

    if not os.path.exists(args.model):           # .pt 파일 또는 OpenVINO 폴더
        print("모델이 없어요:", args.model, "→ --model 경로 확인")
        return 1
    model = YOLO(args.model, task="segment")
    os.makedirs(args.save_dir, exist_ok=True)
    csv_path = os.path.join(args.save_dir, "detections.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(["scene", "class", "conf", "median_mm", "top_mm", "height_mm", "check"])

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
        print("프레임 동기화 켜기 실패:", e)
    try:
        pipeline.start(config)
    except Exception as e:
        print("시작 실패:", e)
        return 1
    print("Depth", profile_text(depth_p), "| Color", profile_text(color_p))

    thr = None
    if args.thr:
        cfg = json.load(open(args.thr, encoding="utf-8"))
        if cfg.get("names") and cfg["names"] != NAMES:
            print("  ! thresholds.json 의 클래스 이름이 이 코드와 달라요:", cfg["names"])
        thr = cfg["thr"]
        args.conf = float(cfg.get("det_conf", args.conf))
        args.conf_ok = 0.0                                   # other 가 확인 필요 역할을 대신함
        print("클래스별 기준값:", thr, "| 표시 최소 신뢰도", args.conf)
    det = Detector(model, args.conf, args.imgsz, args.table_mm, args.device, thr)
    det.start()
    align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    fps, n_saved = FpsMeter(), 0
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

            det.submit(color, depth)                         # 예측은 뒤에서 (기다리지 않음)
            dets, ms, n_done = det.latest()
            view = draw(color, dets, args.conf_ok)
            status = f"camera {fps.tick():.1f} FPS   model {ms:.0f} ms" if n_done else "model loading..."
            put(view, f"{status}   objects {len(dets)}   saved {n_saved}", (12, 30), 0.7)
            cv2.imshow(WIN, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                n_saved += 1
                scene = time.strftime("%H%M%S") + f"_{n_saved:03d}"
                base = os.path.join(args.save_dir, scene)
                imwrite(base + "_color.jpg", color, ".jpg", (cv2.IMWRITE_JPEG_QUALITY, 95))
                imwrite(base + "_depth.png", np.clip(np.round(depth), 0, 65535).astype(np.uint16))
                imwrite(base + "_pred.jpg", view, ".jpg")
                with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    if not dets:
                        w.writerow([scene, "(none)", "", "", "", "", ""])
                    for cid, p, poly, med, top, height, orig in dets:
                        w.writerow([scene, label_of(cid, orig), f"{p:.2f}",
                                    f"{med:.0f}" if med else "", f"{top:.0f}" if top else "",
                                    f"{height:.0f}" if height is not None else "", "CHECK" if p < args.conf_ok else ""])
                print("저장:", base + "_*")
    except KeyboardInterrupt:
        pass
    finally:
        det.running = False
        pipeline.stop()
        cv2.destroyAllWindows()
    print("저장한 장면:", n_saved, "→", args.save_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
