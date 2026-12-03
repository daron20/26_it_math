# -*- coding: utf-8 -*-
"""
stage_figs.py — 발표 슬라이드용: 사진 1장이 파이프라인 단계를 거치며 어떻게 바뀌는지 6장 그림으로 만든다.

  입력 RGB → ① 검출·분류 → ② 그림자·배경 제거 → ③ 겹침 분리 → 높이맵(Depth) → 최종 판정

사용 (recycle 폴더에서):
  python stage_figs.py --names A_s002_L0_036 A_s003_L0_02
  python stage_figs.py --names A_s002_L0_036 --out figs
  python stage_figs.py --synthetic                      # 카메라·사진 없이 시험 (합성 장면)

결과: figs\\이름\\1_입력.png ... 6_최종.png (슬라이드에 하나씩 넣기) 와 figs\\이름_단계별.png (6장 한 판)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import config
from demo_util import demo_input
from detectors import get_detector
from pipeline import run_once
from source import imwrite_kr
from viz import _draw_texts, draw_results, height_to_color, overlay_masks

PW = 640                                   # 그림 한 장의 너비


def _fit(img):
    h, w = img.shape[:2]
    return cv2.resize(img, (PW, int(h * PW / w)), interpolation=cv2.INTER_AREA)


def _tagged(frame, dets):
    img = overlay_masks(frame.rgb, [d.mask for d in dets])
    items = []
    for d in dets:
        ys, xs = np.nonzero(d.mask)
        if len(xs):
            name = d.cls if not d.raw_cls or d.raw_cls == d.cls else f"{d.cls}←{d.raw_cls}"
            items.append((int(xs.min()), max(0, int(ys.min()) - 22), f"{name} {d.conf:.2f}", (255, 255, 255), 16))
    return _draw_texts(img, items)


def make_panels(frame, plane, det):
    results, dbg = run_once(frame, det, plane)
    st = dbg["stages"]
    d0, d1, d2 = st["0_검출"], st["1_그림자제거"], st["2_겹침분리"]
    a0, a1 = sum(int(d.mask.sum()) for d in d0), sum(int(d.mask.sum()) for d in d1)
    final = draw_results(frame, results, detector_name=config.DETECTOR, ms=dbg["ms"])
    panels = [
        ("1_입력", "입력 (RGB)", frame.rgb),
        ("2_검출분류", f"① 검출·분류 (RGB 모델): {len(d0)}개", _tagged(frame, d0)),
        ("3_그림자제거", f"② 그림자·배경 제거 (Depth): 마스크 {a0:,}→{a1:,} px", _tagged(frame, d1)),
        ("4_겹침분리", f"③ 겹침 분리 (Depth): {len(d1)}→{len(d2)}개", _tagged(frame, d2)),
        ("5_높이맵", "높이맵 (바닥 기준, 검정=측정 실패)", height_to_color(dbg["hmap"])),
        ("6_최종", f"④ 치수·판정 결과 ({dbg['ms']:.0f} ms)", final),
    ]
    return panels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--root", default=str(config.RECORD_DIR))
    ap.add_argument("--out", default="figs")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    cases = []
    if a.synthetic:
        frame, plane, gt, _ = demo_input("synthetic")
        cases.append(("synthetic", frame, plane, get_detector("C", plane=plane, gt=gt)))
    for n in a.names:
        frame, plane, _, _ = demo_input(str(Path(a.root) / n))
        cases.append((n, frame, plane, get_detector(config.DETECTOR, plane=plane)))
    if not cases:
        raise SystemExit("--names 로 사진 이름을 주세요 (예: --names A_s002_L0_036)")

    out = Path(a.out)
    for name, frame, plane, det in cases:
        panels = make_panels(frame, plane, det)
        (out / name).mkdir(parents=True, exist_ok=True)
        tiles = []
        for key, title, img in panels:
            cap = _draw_texts(img.copy(), [(10, 8, title, (255, 255, 255), 26)])
            imwrite_kr(out / name / f"{key}.png", cap)
            tiles.append(_fit(cap))
        hh = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30)) for t in tiles]
        sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        imwrite_kr(out / f"{name}_단계별.png", sheet)
        print(f"[저장] {out / (name + '_단계별.png')}  (단계별 그림 6장: {out / name})")


if __name__ == "__main__":
    main()
