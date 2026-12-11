# -*- coding: utf-8 -*-
"""
stage_debug.py — 문제 진단용: 사진 1장이 단계마다 어떻게 바뀌는지 8장으로 저장한다.
(발표용 stage_figs.py 와 같은 파이프라인을 쓰지만, '왜 놓쳤나 / 왜 붙었나'를 보려고 그림을 더 넣음)

  1 입력 RGB
  2 YOLO 원본 예측      ← 기준값 적용 전, 신뢰도 0.05 이상 전부. 종이·컵홀더가 '아예 안 보이는지 / 낮은 점수로는 보이는지' 확인
  3 ① 검출 결과         ← 실제 앱이 쓰는 결과 (기준값 적용 + Depth 보완 unknown)
  4 ② 그림자·배경 제거  ← 빨강 = 이 단계에서 지워진 픽셀
  5 ③ 겹침 분리         ← 흰 선 = 높이가 25mm 넘게 끊기는 곳, '건너뜀' = 투명 클래스라 나누지 않음
  6 높이맵              ← 바닥 기준 높이, 검정 = Depth 측정 실패
  7 Depth만 본 덩어리   ← RGB 없이 높이만으로 나눈 덩어리. 붙은 두 물체가 Depth로는 나뉘는지 확인
  8 최종 판정

사용 (recycle 폴더에서. 먼저 시연 앱에서 C 로 촬영 → recordings\\20261210_001 같은 폴더가 생김):
  python -m analysis.stage_debug --latest 3                    # 가장 최근 촬영 3개
  python -m analysis.stage_debug --names 20261210_001 20261210_002
  python -m analysis.stage_debug --synthetic                   # 카메라·사진 없이 시험

결과: debug_out\\stages\\<이름>\\1_입력.png ... 8_최종.png, <이름>_단계별.png(8장 한 판), 요약.txt
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import config
from demo_util import demo_input
from detectors import DepthOnlyDetector, get_detector
from filtering import _jump_edges, _unreliable
from pipeline import run_once
from source import imwrite_kr
from viz import PALETTE, _draw_texts, draw_results, height_to_color, overlay_masks

PW = 640                                   # 한 판에 넣을 때 그림 한 장 너비
RAW_CONF = 0.05                            # YOLO 원본 예측에서 보여줄 최저 신뢰도


def _fit(img):
    h, w = img.shape[:2]
    return cv2.resize(img, (PW, int(h * PW / w)), interpolation=cv2.INTER_AREA)


def _top_left(m):
    ys, xs = np.nonzero(m)
    return (int(xs.min()), max(0, int(ys.min()) - 22)) if len(xs) else None


def _tagged(rgb, dets, extra=None):
    img = overlay_masks(rgb, [d.mask for d in dets])
    items = []
    for i, d in enumerate(dets):
        p = _top_left(d.mask)
        if p is None:
            continue
        name = d.cls if not d.raw_cls or d.raw_cls == d.cls else f"{d.cls}←{d.raw_cls}"
        txt = f"{i + 1} {name} {d.conf:.2f}" + (extra(d) if extra else "")
        items.append((p[0], p[1], txt, (255, 255, 255), 16))
    return _draw_texts(img, items)


def _find_yolo(det):
    """앱의 검출기(Depth 보완으로 감싼 것 포함)에서 ultralytics 검출기를 꺼낸다. 없으면 None (합성 C·B)."""
    inner = getattr(det, "rgb", det)
    return inner if hasattr(inner, "model") else None


def yolo_raw(frame, ydet):
    """기준값 적용 전 YOLO 예측 전부: [(모델 이름, conf, 폴리곤, 기준값)]"""
    thr = ydet.thr or {}
    res = ydet.model.predict(frame.rgb, conf=RAW_CONF, imgsz=thr.get("imgsz", 640),
                             agnostic_nms=thr.get("agnostic_nms", True), verbose=False)[0]
    out = []
    if res.masks is None:
        return out
    for poly, c, k in zip(res.masks.xy, res.boxes.conf.tolist(), res.boxes.cls.tolist()):
        name = res.names[int(k)]
        if len(poly) >= 3:
            limit = thr.get("thr", {}).get(name, config.DET_CONF_MIN if not thr else thr.get("det_conf", 0.10))
            out.append((name, float(c), poly.astype(np.int32), float(limit)))
    return out


def draw_raw(rgb, raw):
    """통과(기준값 이상) = 색 실선, 미달 = 회색. 글자에 점수/기준값."""
    img = rgb.copy()
    items = []
    for i, (name, c, poly, limit) in enumerate(sorted(raw, key=lambda r: r[1])):
        ok = c >= limit
        col = PALETTE[i % len(PALETTE)] if ok else (160, 160, 160)
        cv2.polylines(img, [poly], True, col, 2 if ok else 1)
        x, y = int(poly[:, 0].min()), max(0, int(poly[:, 1].min()) - 20)
        items.append((x, y, f"{name} {c:.2f}" + ("" if ok else f" <{limit:.2f}"), (255, 255, 255) if ok else (170, 170, 170), 14))
    return _draw_texts(img, items)


def draw_removed(rgb, d0, d1):
    """② 단계: 남은 마스크 + 지워진 픽셀(빨강)"""
    before = np.zeros(rgb.shape[:2], bool)
    after = np.zeros(rgb.shape[:2], bool)
    for d in d0:
        before |= d.mask
    for d in d1:
        after |= d.mask
    img = _tagged(rgb, d1)
    gone = before & ~after
    img[gone] = (img[gone] * 0.3 + np.array([0, 0, 255]) * 0.7).astype(np.uint8)
    return img, int(gone.sum())


def draw_split(rgb, d1, d2, hmap):
    """③ 단계: 나눈 결과 + 마스크 안의 높이 끊김 선(흰색). 투명 클래스는 '건너뜀' 표시."""
    edge = _jump_edges(hmap)
    inside = np.zeros(rgb.shape[:2], bool)
    for d in d1:
        inside |= d.mask
    skipped = [d for d in d1 if _unreliable(d)]
    img = _tagged(rgb, d2, extra=lambda d: " (건너뜀)" if _unreliable(d) else "")
    img[edge & inside] = (255, 255, 255)
    return img, len(skipped)


def make_panels(frame, plane, det):
    results, dbg = run_once(frame, det, plane)
    st, hmap = dbg["stages"], dbg["hmap"]
    d0, d1, d2 = st["0_검출"], st["1_그림자제거"], st["2_겹침분리"]
    log = []

    ydet = _find_yolo(det)
    if ydet is not None:
        raw = yolo_raw(frame, ydet)
        n_ok = sum(c >= lim for _, c, _, lim in raw)
        raw_img = draw_raw(frame.rgb, raw)
        raw_title = f"YOLO 원본 (점수 {RAW_CONF} 이상 {len(raw)}개, 기준값 통과 {n_ok}개, 회색=미달)"
        log.append("[YOLO 원본] " + ", ".join(f"{n} {c:.2f}{'' if c >= lim else '(미달)'}" for n, c, _, lim in
                                              sorted(raw, key=lambda r: -r[1])))
    else:
        raw_img, raw_title = frame.rgb.copy(), "YOLO 원본 (이 검출기는 YOLO가 아님)"

    rem_img, gone = draw_removed(frame.rgb, d0, d1)
    split_img, n_skip = draw_split(frame.rgb, d1, d2, hmap)
    blobs = DepthOnlyDetector(plane)(frame)
    valid = float((~np.isnan(hmap)).mean()) * 100
    final = draw_results(frame, results, detector_name=config.DETECTOR, ms=dbg["ms"])

    log.append(f"[① 검출] {len(d0)}개: " + ", ".join(f"{d.cls}{'←' + d.raw_cls if d.raw_cls and d.raw_cls != d.cls else ''} {d.conf:.2f}" for d in d0))
    log.append(f"[② 그림자·배경 제거] {len(d0)}→{len(d1)}개, 지운 픽셀 {gone:,}")
    log.append(f"[③ 겹침 분리] {len(d1)}→{len(d2)}개, 투명 클래스라 건너뛴 것 {n_skip}개 ({', '.join(config.DEPTH_UNRELIABLE_CLASSES)})")
    log.append(f"[Depth만] 덩어리 {len(blobs)}개, 유효 Depth {valid:.0f}%")
    for r in results:
        m = r.meas
        log.append(f"  최종 {r.det.cls} {r.det.conf:.2f} → {r.bin} | {m.status} | 유효 {m.valid_ratio:.2f}")

    panels = [
        ("1_입력", "입력 (RGB, ROI)", frame.rgb),
        ("2_YOLO원본", raw_title, raw_img),
        ("3_검출", f"① 검출 결과 (기준값 적용 + Depth 보완): {len(d0)}개", _tagged(frame.rgb, d0)),
        ("4_그림자제거", f"② 그림자·배경 제거: 빨강=지운 픽셀 {gone:,}", rem_img),
        ("5_겹침분리", f"③ 겹침 분리: {len(d1)}→{len(d2)}개, 흰선=높이 끊김", split_img),
        ("6_높이맵", f"높이맵 (검정=측정 실패, 유효 {valid:.0f}%)", height_to_color(hmap)),
        ("7_Depth덩어리", f"Depth만 본 덩어리: {len(blobs)}개", overlay_masks(frame.rgb, [b.mask for b in blobs])),
        ("8_최종", f"최종 판정 ({dbg['ms']:.0f} ms)", final),
    ]
    return panels, log


def latest_captures(root: Path, n: int):
    caps = sorted(p for p in root.iterdir() if p.is_dir() and (p / "rgb.png").exists() and (p / "depth.png").exists())
    return [p.name for p in caps[-n:]]


def main():
    ap = argparse.ArgumentParser(description="단계별 진단 그림")
    ap.add_argument("--names", nargs="*", default=[], help="recordings 안 촬영 폴더 이름")
    ap.add_argument("--latest", type=int, default=0, help="가장 최근 촬영 N개")
    ap.add_argument("--root", default=str(config.RECORD_DIR))
    ap.add_argument("--out", default=str(Path(config.DEBUG_DIR) / "stages"))
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    names = list(a.names)
    if a.latest:
        names += latest_captures(Path(a.root), a.latest)
    if not names and not a.synthetic:
        raise SystemExit("--latest 3 또는 --names 20261210_001 처럼 주세요 (시연 앱에서 C로 먼저 촬영)")

    cases = []
    if a.synthetic:
        frame, plane, gt, _ = demo_input("synthetic")
        cases.append(("synthetic", frame, plane, get_detector("C", plane=plane, gt=gt)))
    det, plane0 = None, None
    for n in names:
        frame, plane, _, _ = demo_input(str(Path(a.root) / n))
        if det is None:                                   # 모델은 한 번만 불러옴
            det, plane0 = get_detector(config.DETECTOR, plane=plane), plane
        cases.append((n, frame, plane0, det))

    out = Path(a.out)
    for name, frame, plane, d in cases:
        panels, log = make_panels(frame, plane, d)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        tiles = []
        for key, title, img in panels:
            cap = _draw_texts(img.copy(), [(10, 8, title, (255, 255, 255), 22)])
            imwrite_kr(folder / f"{key}.png", cap)
            tiles.append(_fit(cap))
        hh = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30)) for t in tiles]
        sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
        imwrite_kr(out / f"{name}_단계별.png", sheet)
        (folder / "요약.txt").write_text("\n".join(log), encoding="utf-8")
        print(f"\n=== {name} ===")
        print("\n".join(log))
        print(f"[저장] {out / (name + '_단계별.png')}  (낱장: {folder})")


if __name__ == "__main__":
    main()
