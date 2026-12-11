"""12_thresholds.py  -  클래스별 기준값(threshold) 정하기: 기준보다 자신 없는 예측은 other 로 보냄

생각
  모델이 "pet 0.41" 처럼 자신 없게 말한 것은 틀릴 때가 많아요. 그래서 클래스마다 기준값을 두고,
  그보다 낮으면 other(분류 안 됨)로 보내요.  기준값은 "그 클래스라고 한 것 중 맞은 비율(정밀도)"이
  목표(기본 0.90)를 넘는 가장 낮은 값으로 정해요.  낮을수록 other 로 덜 가고, 높을수록 정확해져요.

순서
  1. val 사진(학습에 안 쓴, best.pt 고르는 데만 쓴 사진)으로 기준값을 정해요.   ← 정하기
  2. test 사진(한 번도 안 쓴 사진)에 그 기준값을 적용해서 점수를 매겨요.         ← 확인하기
     test 로 기준값을 정하면 점수가 부풀려지니 반드시 val 로 정해요.

맞음/틀림 판단
  - 예측 상자와 정답 상자가 IoU 0.5 이상 겹치면 같은 물체로 봐요 (한 정답에는 한 예측만, 자신 있는 것부터).
  - 한 물체에는 한 가지 답만 내도록 클래스 구분 없이 겹침을 정리해요 (agnostic NMS).

실행 (06_train_mix.py 가 만든 dataset_mix 와 학습된 모델로, 데스크톱에서)
  python 12_thresholds.py --model runs\\mix_v2\\weights\\best.pt --data dataset_mix --device 0
  python 12_thresholds.py ... --target 0.95          # 더 정확하게 (대신 other 로 더 많이 감)
  python 12_thresholds.py ... --source cam            # 우리 카메라 val 사진만으로 기준값 정하기 (사진이 충분할 때)
옵션: --det-conf 0.10 (이보다 낮은 예측은 아예 없는 것으로)  --iou 0.5  --imgsz 640  --min-n 5
결과: thresholds.json  (03_live_yolo.py --thr thresholds.json 으로 사용)
      thresholds_curve.csv  (클래스별 기준값에 따른 정밀도·재현율, 발표 그래프용)
      thresholds_report.csv (val · test 결과표)
"""
import argparse
import collections
import csv
import glob
import json
import os

import numpy as np

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]
OTHER = NAMES.index("other")


# ---------------- 정답 · 예측 읽기 ----------------
def load_gt(lbl_path, W, H):
    """YOLO-seg 라벨 → [(클래스, [x1,y1,x2,y2] 픽셀)]"""
    out = []
    if not os.path.exists(lbl_path):
        return out
    with open(lbl_path) as f:
        for line in f:
            v = line.split()
            if len(v) < 7:
                continue
            p = np.array(v[1:], dtype=float).reshape(-1, 2) * [W, H]
            out.append((int(v[0]), [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]))
    return out


def list_images(data, sub, source):
    imgs = sorted(glob.glob(os.path.join(data, "images", sub, "*.jpg")) + glob.glob(os.path.join(data, "images", sub, "*.png")))
    if source == "cam":
        imgs = [p for p in imgs if os.path.basename(p).startswith("cam_")]
    elif source == "aihub":
        imgs = [p for p in imgs if not os.path.basename(p).startswith("cam_")]
    return imgs


def predict_set(model, imgs, data, sub, a):
    """사진마다 {"gt": [(c, box)], "pr": [(c, conf, box)]}"""
    kw = {"device": a.device} if a.device else {}
    out = []
    for i in range(0, len(imgs), 16):
        batch = imgs[i:i + 16]
        res = model.predict(batch, conf=a.det_conf, imgsz=a.imgsz, agnostic_nms=True, verbose=False, **kw)
        for ip, r in zip(batch, res):
            H, W = r.orig_shape
            stem = os.path.splitext(os.path.basename(ip))[0]
            gt = load_gt(os.path.join(data, "labels", sub, stem + ".txt"), W, H)
            pr = []
            if r.boxes is not None and len(r.boxes):
                for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    pr.append((int(c), float(p), b))
            out.append({"gt": gt, "pr": pr})
    return out


# ---------------- 맞추기 · 기준값 ----------------
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(item, thr_iou):
    """예측마다 맞은 정답의 클래스(없으면 None), 정답마다 맞은 예측 번호(없으면 -1)"""
    order = sorted(range(len(item["pr"])), key=lambda k: -item["pr"][k][1])
    used = [-1] * len(item["gt"])
    pr_gt = [None] * len(item["pr"])
    for k in order:
        best, bi = thr_iou, -1
        for j, (gc, gb) in enumerate(item["gt"]):
            if used[j] < 0:
                v = iou(item["pr"][k][2], gb)
                if v >= best:
                    best, bi = v, j
        if bi >= 0:
            used[bi] = k
            pr_gt[k] = item["gt"][bi][0]
    return pr_gt, used


def flatten(items, thr_iou):
    """preds: [(예측 클래스, conf, 정답 클래스 or None)],  gts: [(정답 클래스, 맞은 예측 (c, conf) or None)]"""
    preds, gts = [], []
    for it in items:
        pr_gt, used = match(it, thr_iou)
        for (c, p, _), g in zip(it["pr"], pr_gt):
            preds.append((c, p, g))
        for (gc, _), k in zip(it["gt"], used):
            gts.append((gc, (it["pr"][k][0], it["pr"][k][1]) if k >= 0 else None))
    return preds, gts


def choose(preds, c, target, floor, min_n):
    """클래스 c: 정밀도 >= target 을 만족하는 가장 낮은 기준값. 못 맞추면 1.01 (전부 other)"""
    mine = sorted([(p, g == c) for pc, p, g in preds if pc == c], key=lambda t: -t[0])
    best, tp = None, 0
    for k, (p, ok) in enumerate(mine, 1):
        tp += ok
        if p < floor:
            break
        if k >= min_n and tp / k >= target:
            best = p
    return (best if best is not None else 1.01), len(mine)


def final_label(c, p, thr):
    return c if (c == OTHER or p >= thr[NAMES[c]]) else OTHER


def score(preds, gts, thr):
    """기준값 적용 후 클래스별 정밀도 · 재현율 · other 로 보낸 수"""
    n_pred, tp, n_gt, sent = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    for c, p, g in preds:
        L = final_label(c, p, thr)
        n_pred[L] += 1
        tp[L] += (g == L)
    for gc, m in gts:
        n_gt[gc] += 1
        if m is not None and m[0] != OTHER and final_label(m[0], m[1], thr) == OTHER:
            sent[gc] += 1
    rows = []
    for i, name in enumerate(NAMES):
        P = tp[i] / n_pred[i] if n_pred[i] else float("nan")
        R = tp[i] / n_gt[i] if n_gt[i] else float("nan")
        rows.append((name, n_gt[i], n_pred[i], tp[i], P, R, sent[i]))
    moved = sum(1 for c, p, g in preds if c != OTHER and final_label(c, p, thr) == OTHER)
    return rows, (moved / len(preds) if preds else 0.0)


def curve(preds, gts, c):
    n_gt = sum(1 for gc, _ in gts if gc == c)
    out = []
    for t in np.arange(0.05, 0.96, 0.05):
        kept = [(g == c) for pc, p, g in preds if pc == c and p >= t]
        P = sum(kept) / len(kept) if kept else float("nan")
        R = sum(kept) / n_gt if n_gt else float("nan")
        out.append((NAMES[c], round(float(t), 2), len(kept), P, R))
    return out


def show(title, rows, moved):
    print(f"\n[{title}]   other 로 보낸 예측 비율 {moved:.1%}")
    print(f"  {'클래스':6s} {'정답수':>5s} {'예측수':>5s} {'맞음':>5s} {'정밀도':>6s} {'재현율':>6s} {'other로':>6s}")
    for name, ng, npd, t, P, R, s in rows:
        print(f"  {name:6s} {ng:5d} {npd:5d} {t:5d} {P:6.3f} {R:6.3f} {s:6d}")


def main():
    ap = argparse.ArgumentParser(description="클래스별 기준값 정하기 (낮으면 other)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="dataset_mix")
    ap.add_argument("--target", type=float, default=0.90, help="목표 정밀도")
    ap.add_argument("--source", choices=["all", "cam", "aihub"], default="all", help="기준값을 정할 val 사진 종류")
    ap.add_argument("--det-conf", type=float, default=0.10)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--min-n", type=int, default=5, help="기준값 위에 최소 이만큼 예측이 있어야 믿음")
    ap.add_argument("--device", default="")
    ap.add_argument("--out", default="thresholds.json")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.model)

    val_imgs = list_images(a.data, "val", a.source)
    if not val_imgs:
        raise SystemExit(f"{a.data}\\images\\val 에 사진이 없어요 (--source {a.source})")
    print(f"기준값 정하기: val 사진 {len(val_imgs)}장 (--source {a.source})")
    vp, vg = flatten(predict_set(model, val_imgs, a.data, "val", a), a.iou)

    thr, report, curves = {}, [], []
    print(f"\n목표 정밀도 {a.target:.2f}")
    for c, name in enumerate(NAMES):
        if c == OTHER:
            thr[name] = a.det_conf
            continue
        t, n = choose(vp, c, a.target, a.det_conf, a.min_n)
        thr[name] = round(float(t), 3)
        note = "  ← 목표를 못 맞춰서 이 클래스 예측은 전부 other 로 가요 (데이터 보강 필요)" if t > 1 else ""
        print(f"  {name:6s} 기준값 {t:5.2f}  (val 예측 {n}개){note}")
        curves += curve(vp, vg, c)

    rows, moved = score(vp, vg, thr)
    show("val (기준값을 정한 사진)", rows, moved)
    report += [("val",) + r for r in rows]

    for d in sorted(glob.glob(os.path.join(a.data, "images", "test*"))):
        sub = os.path.basename(d)
        imgs = list_images(a.data, sub, "all")
        if not imgs:
            continue
        tp_, tg_ = flatten(predict_set(model, imgs, a.data, sub, a), a.iou)
        rows, moved = score(tp_, tg_, thr)
        show(f"{sub} ({len(imgs)}장, 처음 보는 사진)", rows, moved)
        report += [(sub,) + r for r in rows]

    json.dump({"names": NAMES, "thr": thr, "det_conf": a.det_conf, "agnostic_nms": True, "imgsz": a.imgsz,
               "target_precision": a.target, "calib": f"val ({a.source})", "model": os.path.abspath(a.model)},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    base = os.path.splitext(a.out)[0]
    with open(base + "_curve.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class", "threshold", "n_pred_kept", "precision", "recall"])
        w.writerows(curves)
    with open(base + "_report.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["set", "class", "n_gt", "n_pred", "correct", "precision", "recall", "sent_to_other"])
        w.writerows(report)
    print(f"\n저장: {a.out}, {base}_curve.csv, {base}_report.csv")
    print(f"실시간에 쓰기: python 03_live_yolo.py --model {a.model} --thr {a.out}")


if __name__ == "__main__":
    main()
