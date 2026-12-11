# -*- coding: utf-8 -*-
"""
viz.py — 결과 화면과 중간 결과 그림.

  draw_results : 최종 화면 (마스크 색칠 + 물체별 클래스·신뢰도·수거함·L×W×H·측정 상태 + FPS)
  save_debug   : 중간 결과 저장 (높이맵, 필터링 전/① 후/② 후 마스크, 최종 화면)

OpenCV의 putText는 한글을 못 그려서 PIL(맑은 고딕)로 글자를 그린다.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config
from source import imwrite_kr

# 물체마다 다른 색 (BGR)
PALETTE = [(66, 135, 245), (60, 200, 90), (240, 160, 40), (200, 70, 200), (40, 200, 220),
           (230, 80, 80), (150, 150, 255), (120, 220, 160), (255, 200, 120), (180, 120, 60)]

_font_cache = {}


def _font(size):
    if size not in _font_cache:
        try:
            _font_cache[size] = ImageFont.truetype(config.FONT_PATH, size)
        except OSError:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


def _draw_texts(img_bgr, items):
    """items: [(x, y, 글자, BGR색, 크기)] → 한글 포함 글자를 배경 상자와 함께 그린다."""
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    for x, y, text, color, size in items:
        f = _font(size)
        x0, y0, x1, y1 = dr.textbbox((x, y), text, font=f)
        dr.rectangle((x0 - 3, y0 - 2, x1 + 3, y1 + 2), fill=(0, 0, 0))
        dr.text((x, y), text, font=f, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _fmt_dims(m):
    if m.status != "측정 완료":
        return "측정 보류"
    if config.WL_METHOD_SHOW == "AABB":
        L, W = m.L_aabb, m.W_aabb
    else:
        L, W = m.L_obb, m.W_obb
    return f"{L:.0f}×{W:.0f}×{m.H:.0f} mm ({config.WL_METHOD_SHOW})"


def overlay_masks(img_bgr, masks, alpha=0.45):
    """마스크들을 반투명 색으로 칠하고 테두리를 그린다."""
    out = img_bgr.copy()
    for i, m in enumerate(masks):
        c = PALETTE[i % len(PALETTE)]
        out[m] = (out[m] * (1 - alpha) + np.array(c) * alpha).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, c, 2)
    return out


def draw_results(frame, results, fps=None, detector_name="", ms=None):
    """최종 결과 화면 (BGR 이미지)."""
    img = overlay_masks(frame.rgb, [r.det.mask for r in results])
    texts = []
    for i, r in enumerate(results):
        ys, xs = np.nonzero(r.det.mask)
        x, y = int(xs.min()), int(ys.min())
        c = PALETTE[i % len(PALETTE)]
        name = r.det.cls if not r.det.raw_cls or r.det.raw_cls == r.det.cls else f"{r.det.cls}←{r.det.raw_cls}"
        texts.append((x, max(0, y - 44), f"#{r.det.obj_id} {name} {r.det.conf:.2f} → {r.bin}", c, 16))
        texts.append((x, max(0, y - 22), _fmt_dims(r.meas), c, 16))
    head = f"검출기 {detector_name} | 물체 {len(results)}개"
    if fps is not None:
        head += f" | 화면 {fps:.1f} FPS"
    if ms is not None:
        head += f" | 1회 판정 {ms:.0f} ms"
    texts.append((10, 10, head, (255, 255, 255), 20))
    return _draw_texts(img, texts)


def height_to_color(hmap, vmax=250.0):
    """높이맵 → 컬러 그림 (Depth 없음은 검정)."""
    h = np.nan_to_num(hmap, nan=0)
    h8 = np.clip(h / vmax * 255, 0, 255).astype(np.uint8)
    col = cv2.applyColorMap(h8, cv2.COLORMAP_TURBO)
    col[np.isnan(hmap)] = 0
    return col


def save_debug(prefix: str, frame, hmap, stages: dict, final_img):
    """
    stages: {"0_검출": dets, "1_그림자제거": dets, "2_겹침분리": dets}
    DEBUG_DIR/<prefix>_*.png 로 저장한다.
    """
    out = Path(config.DEBUG_DIR)
    imwrite_kr(out / f"{prefix}_height.png", height_to_color(hmap))
    for name, dets in stages.items():
        img = overlay_masks(frame.rgb, [d.mask for d in dets])
        img = _draw_texts(img, [(10, 10, f"{name}: {len(dets)}개", (255, 255, 255), 20)])
        imwrite_kr(out / f"{prefix}_{name}.png", img)
    imwrite_kr(out / f"{prefix}_final.png", final_img)


# ──────────────────────────────────────────────
# 혼자 실행: 최종 결과 화면 그림 만들기
#   python viz.py                     # 합성 장면 + 정답 마스크
#   python viz.py --detector A        # COCO YOLO
#   python viz.py --source recordings/scene01.npz --detector A
# → debug_out/viz/final.png, height.png
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from demo_util import demo_args, demo_detector_name, demo_input, demo_out
    from detectors import get_detector
    from pipeline import run_once

    args = demo_args("결과 화면 확인")
    frame, plane, gt, _ = demo_input(args.source)
    name = demo_detector_name(args)
    results, dbg = run_once(frame, get_detector(name, plane=plane, gt=gt), plane)
    out = demo_out("viz")
    imwrite_kr(out / "final.png", draw_results(frame, results, detector_name=name, ms=dbg["ms"]))
    imwrite_kr(out / "height.png", height_to_color(dbg["hmap"]))
    print(f"물체 {len(results)}개 → 그림 저장: {out}")
