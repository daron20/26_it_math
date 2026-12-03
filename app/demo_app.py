# -*- coding: utf-8 -*-
"""
demo_app.py — 시연 프로그램 (1차): 카메라 상태 · RGB/Depth 동시 화면 · 촬영 저장 · 저장된 영상 재생 · (선택) 분석.

실행
  python demo_app.py                  # 카메라를 찾아 연결. 없으면 "연결 안 됨" 화면이 뜸 (종료되지 않음)
  python demo_app.py --fake-camera    # 카메라 없이 합성 장면으로 화면·버튼·촬영을 연습
  python demo_app.py --source recordings/scene01.npz   # 시작하자마자 저장된 영상 재생

화면의 버튼은 마우스로 누르거나 키보드로 같은 일을 할 수 있다.
  C 촬영(저장)   A 분석 켜기/끄기   P 저장된 영상 재생   N/B 다음/이전 영상   R 카메라 다시 연결
  F 화면 고정    V RGB 표시         D Depth 표시         M 마스크 표시         Q/ESC 종료

촬영하면 recordings/<날짜>_<번호>/ 에 저장된다.
  rgb.png · depth.png(16비트, mm) · depth_visualization.png · detection.json · metadata.json
  → 이 폴더는 `python main.py --source recordings/<폴더>` 로 다시 분석할 수 있다.

분석(A)은 바닥 평면(plane.json)과 학습 가중치가 있어야 한다. 없으면 이유가 화면에 나오고 나머지는 그대로 동작한다.
"""
import argparse
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import config
from source import crop_frame, imwrite_kr, load_recording

W, H = 1280, 720                 # 창 크기 (1:1 로 보이도록 고정)
TOP = 48                         # 위 제목 줄 높이
PW, PH = 640, 360                # RGB / Depth 화면 크기
LOW_Y = TOP + PH                 # 아래 영역 시작 y
NEAR_MM, FAR_MM = 350, 900       # Depth 색칠 범위 (가까움=붉음, 멈=푸름). 검정 = 측정 실패
REPLAY_FPS = 8                   # 여러 장짜리 녹화를 재생하는 속도
NO_FRAME_SEC = 2.0               # 이 시간 동안 프레임이 없으면 "끊김"으로 표시
LIST_ROWS = 10                   # '검출된 물체' 목록이 한 번에 보여 주는 줄 수 (나머지는 휠·[ ] 로 넘김)
TAG_NUMBER_ONLY_ABOVE = 10       # 물체가 이보다 많으면 RGB 화면 태그는 번호만 (자세한 내용은 아래 목록)
APP_STAGE = "1차"

BG = (22, 18, 18)
PANEL = (34, 28, 26)
WHITE, GRAY, DIM = (240, 240, 240), (165, 165, 170), (110, 110, 118)
GREEN, RED, BLUE, AMBER = (110, 200, 90), (80, 80, 235), (235, 165, 70), (60, 190, 240)


# ──────────────────────────────────────────────
# 그리기 도우미
# ──────────────────────────────────────────────
def draw_texts(img, items):
    """items: [(x, y, 글자, BGR색, 크기)] · 중앙 정렬 [(cx, cy, 글자, 색, 크기, "c")] · 오른쪽 끝 맞춤 [(x, y, 글자, 색, 크기, "r")]. 배경 상자 없음."""
    from viz import _font
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    for it in items:
        x, y, text, color, size = it[:5]
        f = _font(size)
        if len(it) > 5 and it[5] == "c":
            x0, y0, x1, y1 = dr.textbbox((0, 0), text, font=f)
            x, y = x - (x1 - x0) / 2 - x0, y - (y1 - y0) / 2 - y0
        elif len(it) > 5 and it[5] == "r":                     # x 가 글자의 오른쪽 끝
            x0, y0, x1, y1 = dr.textbbox((0, 0), text, font=f)
            x = x - (x1 - x0) - x0
        dr.text((x, y), text, font=f, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def fit_into(img, w, h, bg=PANEL):
    """그림을 비율 그대로 (w, h) 칸 안에 맞춘다. (칸 그림, (배율, 왼쪽 여백, 위 여백))"""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    out = np.full((h, w, 3), bg, np.uint8)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, (s, ox, oy)


def depth_color(depth):
    """Depth(mm) → 색 그림. 값이 없는 곳(측정 실패)은 검정."""
    d = np.clip(depth.astype(np.float32), NEAR_MM, FAR_MM)
    d8 = (255 - (d - NEAR_MM) * 255.0 / (FAR_MM - NEAR_MM)).astype(np.uint8)
    col = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
    col[depth == 0] = 0
    return col


def bgr_of(cls):
    r, g, b = config.CLASS_COLOR.get(cls, (150, 150, 150))
    return (b, g, r)


# ──────────────────────────────────────────────
# 카메라 대용 (--fake-camera): 합성 장면을 계속 내보내서 화면·촬영을 연습한다
# ──────────────────────────────────────────────
class FakeCamera:
    def __init__(self):
        from source import make_synthetic
        self.frames, self.empty, _, _ = make_synthetic()
        self.i = 0
        self.t = 0.0

    def read(self, timeout_ms=200):
        dt = 1 / 15 - (time.perf_counter() - self.t)
        if dt > 0:
            time.sleep(dt)
        self.t = time.perf_counter()
        f = self.frames[self.i % len(self.frames)]
        self.i += 1
        return f

    def stop(self):
        pass


# ──────────────────────────────────────────────
# 분석 (별도 스레드: 느려도 화면이 멈추지 않게)
# ──────────────────────────────────────────────
class Analyzer(threading.Thread):
    def __init__(self, app):
        super().__init__(daemon=True)
        self.app = app
        self.enabled = False
        self.state = "꺼짐"           # 꺼짐 | 준비 중 | 켜짐 | 오류
        self.error = ""
        self.results = []
        self.ms = None
        self.roi_off = (0, 0)
        self.name = ""
        self._det = None
        self._plane = None
        self._last_id = -1
        self._gen = 0                 # 영상(사진)이 바뀔 때마다 올림 → 이전 영상의 늦게 끝난 분석 결과는 버린다
        self._stop = False

    def reset(self):
        """다른 영상으로 바뀌었을 때: 이전 영상의 결과를 지우고, 진행 중이던 분석 결과는 버리게 한다."""
        self._gen += 1
        self.results, self.ms, self._last_id = [], None, -1

    def stop(self):
        self._stop = True

    def _prepare(self):
        from detectors import get_detector
        from plane import fit_floor_plane, load_plane
        if self.app.fake:
            n, d, _ = fit_floor_plane(self.app.cam.empty.depth, self.app.cam.empty.K)
            plane, name = (n, d), "B"
        else:
            if not config.PLANE_PATH.exists():
                raise RuntimeError("plane.json 이 없음 → 빈 트레이 녹화 후 fit_plane.py 필요")
            plane, name = load_plane(), config.DETECTOR
        self._det = get_detector(name, plane=plane)
        self._plane = plane
        self.name = name

    def run(self):
        from pipeline import run_once
        while not self._stop:
            if not self.enabled:
                time.sleep(0.1)
                continue
            frame, fid = self.app.snapshot()
            if frame is None or fid == self._last_id:
                time.sleep(0.05)
                continue
            gen = self._gen
            try:
                if self._det is None:
                    self.state = "준비 중"
                    self._prepare()
                self.state = "켜짐"
                cf = crop_frame(frame, config.ROI)
                results, dbg = run_once(cf, self._det, self._plane)
                if gen != self._gen:                    # 분석하는 사이에 다른 사진으로 넘어감 → 이 결과는 버림
                    continue
                if config.ROI is not None:
                    self.roi_off = (max(0, int(config.ROI[0])), max(0, int(config.ROI[1])))
                else:
                    self.roi_off = (0, 0)
                self.results, self.ms, self._last_id = results, dbg["ms"], fid
            except Exception as e:                       # 모델·평면 문제는 화면에 이유를 보이고 분석만 끈다
                self.error = f"{type(e).__name__}: {e}"
                self.state, self.enabled = "오류", False
                self.results = []


# ──────────────────────────────────────────────
# 앱
# ──────────────────────────────────────────────
class App:
    BUTTONS = [  # (키, 이름) — 위에서 아래, 2열
        ("c", "촬영 (C)"), ("a", "분석 (A)"),
        ("p", "저장된 영상 재생 (P)"), ("n", "다음 영상 (N)"),
        ("r", "카메라 다시 연결 (R)"), ("f", "화면 고정 (F)"),
        ("v", "RGB 표시 (V)"), ("d", "Depth 표시 (D)"),
        ("m", "마스크 표시 (M)"), ("q", "종료 (Q)"),
    ]

    def __init__(self, fake=False):
        self.fake = fake
        self.cam = None
        self.mode = "NO_CAMERA"          # NO_CAMERA | LIVE | REPLAY
        self.cam_msg = "아직 연결을 시도하지 않았습니다."
        self.frame = None
        self.frame_id = 0
        self.last_t = None
        self.lock = threading.Lock()
        self.fps = None
        self._arrivals = []
        self.frozen = False
        self.show = {"v": True, "d": True, "m": True}
        self.toast = ("", 0.0)
        self.mouse = (-1, -1)
        self.btn_rects = {}
        self.list_off, self.sel, self.row_rects = 0, None, []
        self.depth_map_info = (1.0, 0, 0)
        self.recs, self.rec_i, self.rec_frames, self.rec_k, self.rec_t = [], -1, [], 0, 0.0
        self.analyzer = Analyzer(self)
        self.analyzer.start()
        self.quit = False

    # ── 보조 ────────────────────────────────
    def say(self, msg, sec=5.0):
        self.toast = (msg, time.time() + sec)
        print(msg)

    def snapshot(self):
        with self.lock:
            return self.frame, self.frame_id

    def set_frame(self, f):
        with self.lock:
            self.frame = f
            self.frame_id += 1
        self.last_t = time.time()

    # ── 카메라 연결 ──────────────────────────
    def disconnect(self):
        if self.cam is not None:
            try:
                self.cam.stop()
            except Exception:
                pass
        self.cam = None

    def connect(self):
        self.disconnect()
        self._arrivals, self.fps = [], None
        if self.fake:
            self.cam = FakeCamera()
            self.mode, self.cam_msg = "LIVE", "가상 카메라(합성 장면)"
            self.frozen = False
            self.say("가상 카메라 연결 (--fake-camera)")
            return
        try:
            from camera import FemtoCamera
            self.cam = FemtoCamera().start()
        except ImportError:
            self.cam, self.mode = None, "NO_CAMERA"
            self.cam_msg = "pyorbbecsdk 가 설치되지 않았습니다.  pip install --no-deps pyorbbecsdk2"
        except RuntimeError as e:
            self.cam, self.mode, self.cam_msg = None, "NO_CAMERA", str(e)
        except Exception as e:
            self.cam, self.mode = None, "NO_CAMERA"
            self.cam_msg = f"카메라 시작 실패: {type(e).__name__}: {e}"
        else:
            self.mode, self.cam_msg, self.frozen = "LIVE", "", False
            self.say("카메라 연결됨")
            return
        self.say("카메라 연결 안 됨 — 저장된 영상 재생(P)도 가능")

    # ── 저장된 영상 ──────────────────────────
    def scan_recordings(self):
        root = Path(config.RECORD_DIR)
        items = []
        if root.exists():
            for p in sorted(root.iterdir()):
                if p.suffix == ".npz" or (p.is_dir() and ((p / "rgb.png").exists() or any(p.glob("rgb_*.png")))):
                    items.append(p)
        self.recs = items

    def open_recording(self, step=0):
        self.scan_recordings()
        if not self.recs:
            self.say(f"저장된 영상이 없습니다: {config.RECORD_DIR}")
            return False
        self.rec_i = (self.rec_i + step) % len(self.recs) if self.rec_i >= 0 else 0
        p = self.recs[self.rec_i]
        try:
            self.rec_frames = load_recording(p)
        except Exception as e:
            self.say(f"영상을 읽지 못함: {p.name} ({e})")
            return False
        self.rec_k, self.rec_t = 0, 0.0
        self.mode, self.frozen = "REPLAY", False
        self.analyzer.reset()
        self.set_frame(self.rec_frames[0])
        self.say(f"재생: {p.name} ({len(self.rec_frames)}장) {self.rec_i + 1}/{len(self.recs)}")
        return True

    def open_path(self, path):
        p = Path(path)
        try:
            self.rec_frames = load_recording(p)
        except Exception as e:
            self.say(f"영상을 읽지 못함: {p} ({e})")
            return
        self.recs, self.rec_i, self.rec_k, self.rec_t = [p], 0, 0, 0.0
        self.mode = "REPLAY"
        self.analyzer.reset()
        self.set_frame(self.rec_frames[0])

    # ── 프레임 가져오기 ──────────────────────
    def tick(self):
        now = time.perf_counter()
        if self.mode == "LIVE" and self.cam is not None:
            try:
                f = self.cam.read(200)
            except Exception as e:
                self.disconnect()
                self.mode, self.cam_msg = "NO_CAMERA", f"연결이 끊겼습니다: {type(e).__name__}: {e}"
                self.say("카메라 연결이 끊겼습니다")
                return
            if f is not None and not self.frozen:
                self.set_frame(f)
                self._arrivals = (self._arrivals + [time.perf_counter()])[-15:]        # 최근 15장이 도착한 시각
                if len(self._arrivals) >= 3:
                    self.fps = (len(self._arrivals) - 1) / max(self._arrivals[-1] - self._arrivals[0], 1e-6)
        elif self.mode == "REPLAY" and self.rec_frames and not self.frozen:
            if len(self.rec_frames) > 1 and now - self.rec_t > 1.0 / REPLAY_FPS:
                self.rec_k = (self.rec_k + 1) % len(self.rec_frames)
                self.rec_t = now
                self.set_frame(self.rec_frames[self.rec_k])
            self.fps = None
        else:
            time.sleep(0.02)

    # ── 촬영 저장 ───────────────────────────
    def capture(self):
        if self.mode != "LIVE":
            self.say("촬영은 카메라가 연결된 LIVE 화면에서만 됩니다")
            return None
        frame, _ = self.snapshot()
        if frame is None:
            self.say("아직 받은 프레임이 없습니다")
            return None
        root = Path(config.RECORD_DIR)
        day = datetime.now().strftime("%Y%m%d")
        n = 1
        while (root / f"{day}_{n:03d}").exists():
            n += 1
        out = root / f"{day}_{n:03d}"
        out.mkdir(parents=True, exist_ok=True)
        imwrite_kr(out / "rgb.png", frame.rgb)
        imwrite_kr(out / "depth.png", frame.depth)                  # uint16 mm 그대로
        imwrite_kr(out / "depth_visualization.png", depth_color(frame.depth))
        an = self.analyzer
        objs = []
        if an.state == "켜짐" and an.results:
            from pipeline import results_to_dicts
            objs = results_to_dicts(an.results)
        (out / "detection.json").write_text(json.dumps(
            {"analysis_on": an.state == "켜짐", "detector": an.name, "roi_offset": list(an.roi_off), "objects": objs},
            ensure_ascii=False, indent=2), encoding="utf-8")
        h, w = frame.depth.shape
        valid = float((frame.depth > 0).mean())
        meta = {
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "source": "fake_camera" if self.fake else "femto_mega",
            "app_stage": APP_STAGE,
            "K": [float(v) for v in frame.K],
            "rgb_shape": list(frame.rgb.shape), "depth_shape": [h, w],
            "depth_unit": "mm (uint16, Color에 정렬)",
            "depth_valid_ratio": round(valid, 4),
            "center_distance_mm": int(frame.depth[h // 2, w // 2]),
            "roi": None if config.ROI is None else list(config.ROI),
            "frozen_frame": self.frozen,
            "weights": Path(config.YOLO_WEIGHTS).name, "thresholds": Path(config.THRESHOLDS_PATH).name,
            "camera_height_note": "시연 설정 65 cm",
        }
        (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self.say(f"저장 완료: {out.name}  (rgb · depth · 시각화 · detection · metadata)")
        return out

    # ── 키·버튼 처리 ─────────────────────────
    def handle(self, key):
        k = key.lower()
        if k in ("q", "esc"):
            self.quit = True
        elif k == "c":
            self.capture()
        elif k == "a":
            an = self.analyzer
            if an.enabled:
                an.enabled, an.state = False, "꺼짐"
            else:
                an.error, an.enabled = "", True
                if an.results and an._last_id == self.frame_id:      # 같은 사진을 이미 분석했으면 결과를 바로 다시 보여줌
                    an.state = "켜짐"
                else:
                    an.state, an._last_id = "준비 중", -1             # 새로 분석 (같은 사진이라도 다시 하게 함)
        elif k == "p":
            if self.mode == "REPLAY":                      # 재생 중에 다시 누르면 라이브로 돌아감
                self.go_live()
            else:
                self.open_recording(0)
        elif k == "n":
            self.open_recording(1)
        elif k == "b":
            self.open_recording(-1)
        elif k == "r":
            self.go_live(force=True)
        elif k == "f":
            self.frozen = not self.frozen
        elif k == "[":
            self.scroll_list(-LIST_ROWS)
        elif k == "]":
            self.scroll_list(LIST_ROWS)
        elif k == "x":
            self.sel = None
        elif k in self.show:
            self.show[k] = not self.show[k]

    def scroll_list(self, n):
        total = len(self.analyzer.results)
        self.list_off = max(0, min(self.list_off + n, max(0, total - LIST_ROWS)))

    def go_live(self, force=False):
        if self.cam is not None and not force:
            self.mode, self.frozen = "LIVE", False
        else:
            self.connect()

    def on_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)
        if event == cv2.EVENT_MOUSEWHEEL and 400 <= x < 880 and y >= LOW_Y:     # 물체 목록 위에서 휠
            try:
                delta = cv2.getMouseWheelDelta(flags)
            except AttributeError:
                delta = flags >> 16
            if delta:
                self.scroll_list(-3 if delta > 0 else 3)
        elif event == cv2.EVENT_LBUTTONDOWN:
            for key, (x0, y0, x1, y1) in self.btn_rects.items():
                if x0 <= x < x1 and y0 <= y < y1:
                    self.handle(key)
                    return
            for i, (x0, y0, x1, y1) in self.row_rects:                         # 목록의 줄을 누르면 RGB 화면에서 강조
                if x0 <= x < x1 and y0 <= y < y1:
                    self.sel = None if self.sel == i else i
                    return

    # ── 화면 만들기 ──────────────────────────
    def _rgb_panel(self, frame):
        T = []
        if frame is None or not self.show["v"]:
            img = np.full((PH, PW, 3), PANEL, np.uint8)
            msg = "RGB OFF" if frame is not None else ""
            return img, [(PW // 2, PH // 2, msg, DIM, 22, "c")] if msg else []
        img, (s, ox, oy) = fit_into(frame.rgb, PW, PH)
        an = self.analyzer
        if an.state == "켜짐" and an.results:
            ih, iw = frame.rgb.shape[:2]
            rx, ry = an.roi_off
            for i, r in enumerate(an.results):
                m = r.det.mask
                mh, mw = m.shape
                if ry + mh > ih or rx + mw > iw:        # 다른 크기 사진의 결과가 남아 있으면 그리지 않음
                    continue
                full = np.zeros((ih, iw), np.uint8)
                full[ry:ry + mh, rx:rx + mw] = m.astype(np.uint8)
                small = cv2.resize(full, (int(iw * s), int(ih * s)), interpolation=cv2.INTER_NEAREST).astype(bool)
                col = bgr_of(r.det.cls)
                region = img[oy:oy + small.shape[0], ox:ox + small.shape[1]]
                if self.show["m"]:
                    region[small] = (region[small] * 0.55 + np.array(col) * 0.45).astype(np.uint8)
                cnts, _ = cv2.findContours(small.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(region, cnts, -1, col, 2)
                ys, xs = np.nonzero(small)
                if len(xs):
                    from viz import _tag_text
                    many = len(an.results) > TAG_NUMBER_ONLY_ABOVE
                    chosen = self.sel == i
                    if chosen:
                        cv2.drawContours(region, cnts, -1, (255, 255, 255), 3)
                    txt = f"{i + 1:02d}" if (many and not chosen) else f"{i + 1:02d} {_tag_text(r)}"
                    T.append((ox + int(xs.min()), max(2, oy + int(ys.min()) - 18), txt, (255, 255, 255) if chosen else col, 13))
        if config.ROI is not None:
            x0, y0, x1, y1 = config.ROI
            cv2.rectangle(img, (ox + int(x0 * s), oy + int(y0 * s)), (ox + int(x1 * s), oy + int(y1 * s)), (230, 200, 60), 1)
        return img, T

    def _depth_panel(self, frame):
        if frame is None or not self.show["d"]:
            img = np.full((PH, PW, 3), PANEL, np.uint8)
            msg = "DEPTH OFF" if frame is not None else ""
            self.depth_map_info = (1.0, 0, 0)
            return img, [(PW // 2, PH // 2, msg, DIM, 22, "c")] if msg else []
        img, info = fit_into(depth_color(frame.depth), PW, PH)
        self.depth_map_info = info
        T = []
        mx, my = self.mouse
        s, ox, oy = info
        px, py = mx - PW, my - TOP                              # Depth 칸 안의 마우스 위치
        fx, fy = int((px - ox) / s), int((py - oy) / s)
        h, w = frame.depth.shape
        if 0 <= px < PW and 0 <= py < PH and 0 <= fx < w and 0 <= fy < h:
            z = int(frame.depth[fy, fx])
            cv2.drawMarker(img, (px, py), (255, 255, 255), cv2.MARKER_CROSS, 18, 1)
            T.append((min(px + 12, PW - 130), max(2, py - 26), f"{z} mm" if z else "측정 실패", WHITE, 15))
        img[PH - 28:PH] = (img[PH - 28:PH] * 0.35).astype(np.uint8)
        T.append((8, PH - 24, f"검정 = 측정 실패   붉음 {NEAR_MM}mm → 푸름 {FAR_MM}mm", WHITE, 13))
        return img, T

    def render(self):
        frame, _ = self.snapshot()
        c = np.full((H, W, 3), BG, np.uint8)
        cv2.rectangle(c, (0, 0), (W, TOP), (40, 32, 28), -1)
        T = [(16, 9, "WASTE SORTING SYSTEM", WHITE, 22), (290, 15, "RGB-D 기반 혼합 폐기물 선별 시스템", GRAY, 16)]

        # 화면 2개
        rimg, rT = self._rgb_panel(frame)
        dimg, dT = self._depth_panel(frame)
        c[TOP:TOP + PH, 0:PW] = rimg
        c[TOP:TOP + PH, PW:W] = dimg
        T += [(x, TOP + y, t, col, sz, *rest) for (x, y, t, col, sz, *rest) in rT]
        T += [(PW + x, TOP + y, t, col, sz, *rest) for (x, y, t, col, sz, *rest) in dT]
        cv2.line(c, (PW, TOP), (PW, TOP + PH), (70, 62, 58), 2)
        T += [(10, TOP + 6, "RGB", WHITE, 15), (PW + 10, TOP + 6, "DEPTH", WHITE, 15)]

        # 카메라 없음 안내 (프로그램은 계속 돈다)
        if self.mode == "NO_CAMERA":
            cv2.rectangle(c, (0, TOP), (W, TOP + PH), (30, 24, 40), -1)
            T += [(W // 2, TOP + 70, "카메라 연결 안 됨", RED, 40, "c"),
                  (W // 2, TOP + 125, "Femto Mega 카메라를 찾을 수 없습니다.", WHITE, 22, "c"),
                  (W // 2, TOP + 165, self.cam_msg[:90], AMBER, 16, "c"),
                  (W // 2, TOP + 215, "확인: ① USB 3.0 포트에 직접 연결  ② 12V 어댑터  ③ Orbbec Viewer 종료  ④ setup_metadata.py 실행", GRAY, 16, "c"),
                  (W // 2, TOP + 280, "R: 다시 연결        P: 저장된 영상으로 시연", WHITE, 22, "c")]

        # 제목 줄 오른쪽: 모드 배지 + 알림
        badge = {"LIVE": ("LIVE", GREEN), "REPLAY": ("REPLAY", BLUE), "NO_CAMERA": ("NO CAMERA", RED)}[self.mode]
        T.append((W - 150, 12, "● " + badge[0], badge[1], 20))
        if time.time() < self.toast[1]:
            T.append((W - 175, 16, self.toast[0][:46], AMBER, 15, "r"))

        # 아래: 상태 / 검출 물체 / 버튼
        cv2.rectangle(c, (0, LOW_Y), (400, H), PANEL, -1)
        cv2.rectangle(c, (400, LOW_Y), (880, H), (28, 24, 22), -1)
        cv2.rectangle(c, (880, LOW_Y), (W, H), PANEL, -1)
        T += self._status_texts(frame)
        T += self._object_texts()
        T += self._draw_buttons(c)
        return draw_texts(c, T)

    def _status_texts(self, frame):
        y0 = LOW_Y + 8
        T = [(14, y0, "카메라 / 시스템 상태", WHITE, 17)]
        now = time.time()
        age = None if self.last_t is None else now - self.last_t
        live = self.mode == "LIVE"
        if self.mode == "LIVE":
            cam, ccol = ("연결됨" if (age is not None and age < NO_FRAME_SEC) else "연결됨 · 프레임 없음"), GREEN
            if age is None or age >= NO_FRAME_SEC:
                ccol = AMBER
        elif self.mode == "REPLAY":
            cam, ccol = "연결 안 됨 · 저장된 영상 재생 중", BLUE
        else:
            cam, ccol = "연결 안 됨", RED
        rgb_s = dep_s = ali_s = "-"
        rgb_c = dep_c = ali_c = DIM
        valid = ctr = None
        if frame is not None:
            h, w = frame.depth.shape
            valid = float((frame.depth > 0).mean())
            ctr = int(frame.depth[h // 2, w // 2])
            ok = (not live) or (age is not None and age < NO_FRAME_SEC)
            rgb_s, rgb_c = ("정상 %dx%d" % (frame.rgb.shape[1], frame.rgb.shape[0]) if ok else "끊김"), (GREEN if ok else AMBER)
            dep_s, dep_c = (("정상 · 유효 %.0f%%" % (valid * 100)) if valid > 0.05 else "값 거의 없음"), (GREEN if valid > 0.05 else AMBER)
            same = frame.depth.shape == frame.rgb.shape[:2]
            ali_s, ali_c = ("정렬됨 (Color 기준)" if same else "크기 다름"), (GREEN if same else AMBER)
        rows = [("카메라", cam, ccol), ("RGB 스트림", rgb_s, rgb_c), ("Depth 스트림", dep_s, dep_c), ("RGB-D 정렬", ali_s, ali_c),
                ("마지막 프레임", (f"재생 중 ({self.rec_k + 1}/{len(self.rec_frames)}장)" + ("  (고정)" if self.frozen else "")) if self.mode == "REPLAY"
                 else ("-" if age is None else f"{age:.1f}초 전" + ("  (고정)" if self.frozen else "")), GRAY),
                ("FPS", "-" if self.fps is None else f"{self.fps:.1f}", GRAY),
                ("가운데 거리", "-" if not ctr else f"{ctr} mm", GRAY)]
        an = self.analyzer
        if an.state == "켜짐":
            ana = f"켜짐 · 검출 {len(an.results)}개 · {an.ms:.0f} ms" if an.ms else "켜짐"
            acol = GREEN
        elif an.state == "오류":
            ana, acol = "오류 → " + an.error[:34], RED
        else:
            ana, acol = an.state, GRAY
        rows.append(("분석", ana, acol))
        for i, (k, v, col) in enumerate(rows):
            y = y0 + 30 + i * 28
            T.append((14, y, k, GRAY, 15))
            T.append((140, y, v, col, 15))
        return T

    def _object_texts(self):
        from viz import _dims_text, _tag_text
        an = self.analyzer
        self.row_rects = []
        res = an.results if an.state == "켜짐" else []
        total = len(res)
        self.list_off = max(0, min(self.list_off, max(0, total - LIST_ROWS)))
        head = "검출된 물체" + (f" ({total}개)" if total else "")
        T = [(414, LOW_Y + 8, head, WHITE, 17)]
        if total > LIST_ROWS:
            lo, hi = self.list_off + 1, min(total, self.list_off + LIST_ROWS)
            T.append((868, LOW_Y + 11, f"{lo}–{hi} / {total}   휠 또는 [ ] 로 넘김", AMBER, 13, "r"))
        if an.state != "켜짐":
            T.append((414, LOW_Y + 50, "분석(A)을 켜면 여기에 물체별 결과가 나옵니다.", DIM, 15))
            return T
        if not res:
            T.append((414, LOW_Y + 50, "검출된 물체 없음", GRAY, 15))
            return T
        for row in range(LIST_ROWS):
            i = self.list_off + row
            if i >= total:
                break
            r = res[i]
            y = LOW_Y + 38 + row * 26
            if self.sel == i:
                T.append((404, y - 2, "▶", WHITE, 15))
            self.row_rects.append((i, (400, y - 3, 880, y + 23)))
            T.append((424, y, f"{i + 1:02d}", GRAY, 15))
            T.append((456, y, _tag_text(r), bgr_of(r.det.cls), 15))
            T.append((610, y, _dims_text(r.meas), WHITE, 15))
            T.append((785, y, r.bin, AMBER if r.bin == config.NEED_CHECK else GRAY, 15))
        return T

    def _draw_buttons(self, c):
        T = []
        self.btn_rects = {}
        bw, bh, gx, gy = 185, 50, 10, 10
        x0, y0 = 890, LOW_Y + 10
        an = self.analyzer
        for i, (key, label) in enumerate(self.BUTTONS):
            col, row = i % 2, i // 2
            x, y = x0 + col * (bw + gx), y0 + row * (bh + gy)
            on = None
            if key == "a":
                on = an.enabled
            elif key == "f":
                on = self.frozen
            elif key in self.show:
                on = self.show[key]
            elif key == "p":
                on = self.mode == "REPLAY"
            fill = (80, 110, 60) if on else (60, 52, 48)
            if key == "q":
                fill = (60, 50, 110)
            if key == "c" and self.mode != "LIVE":
                fill = (44, 40, 38)
            cv2.rectangle(c, (x, y), (x + bw, y + bh), fill, -1)
            cv2.rectangle(c, (x, y), (x + bw, y + bh), (110, 100, 94), 1)
            tcol = DIM if (key == "c" and self.mode != "LIVE") else WHITE
            suffix = ("  ON" if on else "  OFF") if (on is not None and key in ("a", "f", "v", "d", "m")) else ""
            T.append((x + bw // 2, y + bh // 2, label.replace(" (", suffix + " (") if suffix else label, tcol, 15, "c"))
            self.btn_rects[key] = (x, y, x + bw, y + bh)
        return T

    # ── 실행 ────────────────────────────────
    def run(self):
        win = "WASTE SORTING SYSTEM"          # 창 이름에 한글을 쓰면 윈도우에서 창이 2개 뜸
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        try:
            while not self.quit:
                self.tick()
                cv2.imshow(win, self.render())
                k = cv2.waitKey(1) & 0xFF
                if k == 27:
                    self.handle("esc")
                elif k != 255:
                    self.handle(chr(k))
        finally:
            self.analyzer.stop()
            self.disconnect()
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake-camera", action="store_true", help="카메라 없이 합성 장면으로 화면·촬영 연습")
    ap.add_argument("--source", default=None, help="시작하자마자 재생할 저장 영상 (.npz 또는 폴더)")
    ap.add_argument("--no-connect", action="store_true", help="시작할 때 카메라를 찾지 않음")
    args = ap.parse_args()
    app = App(fake=args.fake_camera)
    if args.source:
        app.open_path(args.source)
    elif not args.no_connect:
        app.connect()
    app.run()


if __name__ == "__main__":
    main()