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


def draw_results_debug(frame, results, fps=None, detector_name="", ms=None):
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



# ──────────────────────────────────────────────
# 시연 화면: 박스 + 클래스 색 태그 + 오른쪽 설명 칸(치수·수거함·분리배출 안내)
# ──────────────────────────────────────────────
def _rgb_of(cls):
    return tuple(config.CLASS_COLOR.get(cls, (150, 150, 150)))


def _tag_text(r):
    d = r.det
    if d.cls == "unknown":
        return "확인 필요"
    if d.raw_cls and d.raw_cls != d.cls:                 # 기준값 미달로 기타로 내려간 물체
        return f"{d.cls}←{d.raw_cls} {d.conf:.2f}"
    return f"{d.cls} {d.conf:.2f}"


def _dims_text(m):
    if m.status != "측정 완료":
        return "측정 보류"
    L, W = (m.L_aabb, m.W_aabb) if config.WL_METHOD_SHOW == "AABB" else (m.L_obb, m.W_obb)
    return f"{L:.0f}×{W:.0f}×{m.H:.0f} mm"


def _hit(rect, others, margin=4):
    x0, y0, x1, y1 = rect
    return any(x0 < b[2] + margin and x1 > b[0] - margin and y0 < b[3] + margin and y1 > b[1] - margin for b in others)


def draw_demo(frame, results, fps=None, detector_name="", ms=None, title="LIVE · RGB-D"):
    """시연용 화면. 물체가 많으면(config.COMPACT_ABOVE 초과) 설명 칸 없이 태그에 치수만 붙인다."""
    H, W = frame.rgb.shape[:2]
    s = max(0.75, min(1.6, W / 1280.0))
    img = frame.rgb.copy()
    boxes = []
    for r in results:                                     # 마스크·윤곽·박스는 OpenCV 로
        col = _rgb_of(r.det.cls)[::-1]                     # BGR
        m = r.det.mask
        img[m] = (img[m] * 0.62 + np.array(col) * 0.38).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, col, max(1, int(2 * s)))
        ys, xs = np.nonzero(m)
        box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        boxes.append(box)
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), col, max(2, int(3 * s)))

    base = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    f_tag, f_txt, f_head = _font(int(20 * s)), _font(int(17 * s)), _font(int(18 * s))
    top_h, bot_h = int(34 * s), int(32 * s)
    pad = int(6 * s)

    def tsize(text, font):
        x0, y0, x1, y1 = dr.textbbox((0, 0), text, font=font)
        return x1 - x0, y1 - y0

    compact = len(results) > config.COMPACT_ABOVE
    occupied = []                                          # 이미 글자가 놓인 자리 (겹침 피하기)
    order = sorted(range(len(results)), key=lambda i: -int(results[i].det.mask.sum()))   # 큰 물체부터 자리를 잡는다
    for i in order:
        r, (bx0, by0, bx1, by1) = results[i], boxes[i]
        col = _rgb_of(r.det.cls)
        tag = _tag_text(r) + (f" · {_dims_text(r.meas)}" if compact else "")
        tw, th = tsize(tag, f_tag)
        tw, th = tw + 2 * pad, th + 2 * pad
        # 태그 자리 후보: 박스 위 · 박스 안쪽 위 · 박스 아래 · 안쪽 위에서 조금씩 아래로
        cands = [(bx0, by0 - th), (bx0, by0), (bx0, by1), (bx0, by0 + th), (bx0, by0 + 2 * th)]
        trect = None
        for (tx, ty) in cands:
            tx = min(max(0, tx), W - tw)
            ty = min(max(top_h, ty), H - bot_h - th)
            rect = (tx, ty, tx + tw, ty + th)
            if not _hit(rect, occupied):
                trect = rect
                break
        if trect is None:                                  # 자리가 없으면 겹쳐도 그린다
            tx, ty = min(max(0, bx0), W - tw), min(max(top_h, by0 - th), H - bot_h - th)
            trect = (tx, ty, tx + tw, ty + th)
        dr.rectangle(trect, fill=col + (255,))
        dr.text((trect[0] + pad, trect[1] + pad - 2), tag, font=f_tag, fill=(255, 255, 255, 255))
        occupied.append(trect)

        if compact:
            continue
        lines = [(_dims_text(r.meas), (255, 255, 255)),
                 (f"수거함  {r.bin}", col if r.bin != config.NEED_CHECK else _rgb_of("unknown")),
                 (config.DISPOSAL_TIP.get(r.det.cls, ""), (200, 205, 215))]
        lines = [(t, c) for t, c in lines if t]
        sizes = [tsize(t, f_txt) for t, _ in lines]
        pw, ph = max(w for w, _ in sizes) + 2 * pad + 2, sum(h for _, h in sizes) + (len(lines) + 1) * pad
        gap = int(6 * s)
        pc = [(bx1 + gap, by0), (bx0 - gap - pw, by0), (bx0, by1 + gap), (bx1 + gap, by1 - ph), (bx0, by0 - th - gap - ph)]
        prect = None
        for (px, py) in pc:
            rect = (px, py, px + pw, py + ph)
            if rect[0] >= 0 and rect[2] <= W and rect[1] >= top_h and rect[3] <= H - bot_h and not _hit(rect, occupied + boxes_except(boxes, i)):
                prect = rect
                break
        if prect is None:                                  # 자리가 없으면 설명 칸 대신 태그에 치수만 붙임
            continue
        dr.rounded_rectangle(prect, radius=int(6 * s), fill=(14, 20, 34, 225))
        y = prect[1] + pad
        for (t, c), (_, h) in zip(lines, sizes):
            dr.text((prect[0] + pad + 1, y - 2), t, font=f_txt, fill=tuple(c) + (255,))
            y += h + pad
        occupied.append(prect)

    # 위·아래 띠
    dr.rectangle((0, 0, W, top_h), fill=(10, 14, 24, 235))
    dr.text((pad * 2, int(6 * s)), title, font=f_head, fill=(94, 200, 214, 255))
    dr.rectangle((0, H - bot_h, W, H), fill=(10, 14, 24, 235))
    foot = (f"{fps:.1f} FPS  ·  " if fps is not None else "") + f"검출 {len(results)}"
    dr.text((pad * 2, H - bot_h + int(5 * s)), foot, font=f_head, fill=(200, 210, 225, 255))
    info = (f"{detector_name}" if detector_name else "") + (f"  ·  판정 {ms:.0f} ms" if ms is not None else "")
    if info:
        iw, _ = tsize(info, f_txt)
        dr.text((W - iw - pad * 2, H - bot_h + int(7 * s)), info, font=f_txt, fill=(130, 140, 160, 255))
    return cv2.cvtColor(np.array(Image.alpha_composite(base, ov).convert("RGB")), cv2.COLOR_RGB2BGR)


def boxes_except(boxes, i):
    """설명 칸이 다른 물체의 박스를 가리지 않게 하려고, 자기 박스를 뺀 나머지 박스들."""
    return [b for k, b in enumerate(boxes) if k != i]


def draw_results(frame, results, fps=None, detector_name="", ms=None, title="LIVE · RGB-D"):
    """최종 결과 화면 (BGR 이미지). config.VIEW_STYLE 이 "demo"면 시연 화면, "debug"면 예전 화면."""
    if config.VIEW_STYLE == "debug":
        return draw_results_debug(frame, results, fps=fps, detector_name=detector_name, ms=ms)
    return draw_demo(frame, results, fps=fps, detector_name=detector_name, ms=ms, title=title)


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
