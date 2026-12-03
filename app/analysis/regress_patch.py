# -*- coding: utf-8 -*-
"""
regress_patch.py — 투명·반짝이는 물체 패치 "전/후"를 같은 사진으로 나란히 비교한다. (회귀 확인용)

  전 = config.DEPTH_UNRELIABLE_CLASSES = ()  (패치 기능을 끈 상태, 예전 동작)
  후 = config.DEPTH_UNRELIABLE_CLASSES 그대로 (지금 동작)
검출(YOLO)은 사진마다 1번만 돌리고, 필터링·치수·판정만 두 번 돌리므로 둘의 차이는 패치 때문이다.

사용 (recycle 폴더에서):
  python regress_patch.py                       # recordings 폴더의 모든 사진
  python regress_patch.py A_s002_L0_036 A_s002_L0_078    # 이름 지정
  python regress_patch.py --synthetic           # 합성 장면으로 시험
결과: 화면에 사진별 비교 + regress_patch.csv

보는 법
  CHANGED 표시 = 전/후가 다른 사진. 이 사진들만 눈으로 확인하면 된다.
  바뀌어야 하는 사진(036, 078)이 바뀌었고, 나머지는 SAME 이면 회귀 없음.
  기준: 물체 수·측정 상태가 다르거나, 마스크 면적이 5% 넘게 다르거나, 치수가 5 mm 넘게 다르면 CHANGED.
"""
import argparse
import csv
from pathlib import Path

import config
from demo_util import demo_input
from detectors import get_detector
from filtering import remove_shadow_bg, split_overlap
from judge import judge
from measure import measure
from plane import deproject, height_map


def run_stage(frame, dets0, points, hmap, plane):
    dets1 = remove_shadow_bg(dets0, hmap)
    dets2 = split_overlap(dets1, hmap)
    return [judge(d, measure(d, points, hmap, plane)) for d in dets2]


def summarize(results):
    rows = []
    for r in results:
        m = r.meas
        rows.append({
            "cls": r.det.cls, "conf": round(float(r.det.conf), 2), "px": int(r.det.mask.sum()),
            "status": m.status, "H": None if m.H is None else round(m.H, 1),
            "L": None if m.L_obb is None else round(m.L_obb, 1),
            "W": None if m.W_obb is None else round(m.W_obb, 1), "bin": r.bin,
        })
    return sorted(rows, key=lambda x: (-x["px"], x["cls"]))


def differs(a, b):
    """전/후가 다른 이유 목록 (없으면 SAME)"""
    why = []
    if len(a) != len(b):
        why.append(f"물체 수 {len(a)}→{len(b)}")
        return why
    for x, y in zip(a, b):
        if x["status"] != y["status"]:
            why.append(f"{x['cls']} 상태 {x['status']}→{y['status']}")
        if x["px"] and abs(x["px"] - y["px"]) / x["px"] > 0.05:
            why.append(f"{x['cls']} 마스크 {x['px']}→{y['px']} px")
        for k in ("H", "L", "W"):
            if x[k] is not None and y[k] is not None and abs(x[k] - y[k]) > 5:
                why.append(f"{x['cls']} {k} {x[k]}→{y[k]} mm")
        if x["bin"] != y["bin"]:
            why.append(f"{x['cls']} 수거함 {x['bin']}→{y['bin']}")
    return why


def compare_one(name, frame, plane, detector, writer):
    points = deproject(frame.depth, frame.K)
    hmap = height_map(points, plane)
    dets0 = detector(frame)
    keep = config.DEPTH_UNRELIABLE_CLASSES
    try:
        config.DEPTH_UNRELIABLE_CLASSES = ()          # 전: 패치 끔
        before = summarize(run_stage(frame, dets0, points, hmap, plane))
        config.DEPTH_UNRELIABLE_CLASSES = keep        # 후: 패치 켬
        after = summarize(run_stage(frame, dets0, points, hmap, plane))
    finally:
        config.DEPTH_UNRELIABLE_CLASSES = keep
    why = differs(before, after)
    tag = "CHANGED" if why else "SAME"
    print(f"\n=== {name}  [{tag}]  검출 {len(dets0)}개 → 전 {len(before)}개 / 후 {len(after)}개")
    for lab, rows in (("전", before), ("후", after)):
        for r in rows:
            dim = f"{r['L']}×{r['W']}×{r['H']}" if r["H"] is not None else "-"
            print(f"  {lab} {r['cls']:<4} conf {r['conf']:.2f} {r['px']:>6}px {r['status']:<6} {dim:<16} {r['bin']}")
    if why:
        print("  차이: " + " / ".join(why))
    for lab, rows in (("전", before), ("후", after)):
        for r in rows:
            writer.writerow([name, tag, lab, r["cls"], r["conf"], r["px"], r["status"], r["H"], r["L"], r["W"], r["bin"]])
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--root", default=str(config.RECORD_DIR))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="regress_patch.csv")
    a = ap.parse_args()

    names = list(a.names)
    if not names and not a.synthetic:
        root = Path(a.root)
        names = sorted(p.name if p.is_dir() else p.stem for p in root.iterdir()
                       if p.is_dir() or p.suffix == ".npz")
        names = [n for n in names if not n.lower().startswith("empty")]   # 빈 트레이는 제외
        if not names:
            raise SystemExit(f"{root} 에 녹화가 없어요")

    tags = {}
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["photo", "result", "when", "cls", "conf", "mask_px", "status", "H", "L_obb", "W_obb", "bin"])
        if a.synthetic:
            frame, plane, gt, _ = demo_input("synthetic")
            tags["synthetic"] = compare_one("synthetic", frame, plane, get_detector("C", plane=plane, gt=gt), w)
        for n in names:
            src = Path(a.root) / n
            if not src.exists() and (Path(a.root) / (n + ".npz")).exists():
                src = Path(a.root) / (n + ".npz")
            frame, plane, _, _ = demo_input(str(src))
            tags[n] = compare_one(n, frame, plane, get_detector(config.DETECTOR, plane=plane), w)

    changed = [n for n, t in tags.items() if t == "CHANGED"]
    print("\n" + "=" * 60)
    print(f"사진 {len(tags)}장 중 CHANGED {len(changed)}장, SAME {len(tags) - len(changed)}장")
    if changed:
        print("바뀐 사진: " + ", ".join(changed))
        print("→ 036·078 말고 바뀐 사진이 있으면 그 사진의 '전/후' 줄을 보고 좋아졌는지 나빠졌는지 확인하세요.")
    print(f"저장: {a.out}")


if __name__ == "__main__":
    main()
