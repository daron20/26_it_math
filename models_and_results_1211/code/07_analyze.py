"""
07_analyze.py  -  "모델이 우리 사진에서 왜 틀리는지" 분석

사람이 그린 라벨(정답)과 모델 예측을 비교해서 사진마다 아래 중 하나로 분류해요.
  ok          : 위치도 맞고 클래스도 맞음
  class_wrong : 물체는 찾았는데(마스크 IoU>=0.5) 종류가 틀림
  box_off     : 뭔가 잡긴 했는데 정답과 겹침이 작음(IoU<0.5)
  none        : 모델이 아무것도 못 잡음

사용 (cam_1125, best_aihub_v1.pt 가 있는 폴더에서):
  python 07_analyze.py --dir cam_1125 --model best_aihub_v1.pt

결과:
  cam_1125/analysis.csv        사진별 결과
  cam_1125/analysis_wrong/     틀린 사진 (초록=사람 정답, 빨강=모델 예측)
  화면에 요약표 (클래스별 / 배경별 / 신뢰도별)
"""
import argparse, glob, os, re
import cv2
import numpy as np
import pandas as pd

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]


def read_label(txt, w, h):
    """YOLO-seg 라벨 -> (클래스, 마스크). 물체가 여러 개면 첫 번째 사용."""
    objs = []
    for line in open(txt, encoding="utf-8").read().strip().splitlines():
        p = line.split()
        if len(p) < 7:
            continue
        cls = int(p[0])
        pts = (np.array(p[1:], dtype=float).reshape(-1, 2) * [w, h]).astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        objs.append((cls, m, pts))
    return objs


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / union if union else 0.0


def predict(model, img, conf, imgsz):
    """모델 예측 -> [(클래스, 신뢰도, 마스크, 폴리곤)]"""
    h, w = img.shape[:2]
    r = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
    out = []
    if r.masks is None:
        return out
    for i, poly in enumerate(r.masks.xy):
        if len(poly) < 3:
            continue
        pts = poly.astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        out.append((int(r.boxes.cls[i]), float(r.boxes.conf[i]), m, pts))
    return out


def find_image(color_dir, stem):
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        p = os.path.join(color_dir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def draw(img, gt_pts, gt_cls, pred, title):
    v = img.copy()
    cv2.polylines(v, [gt_pts], True, (0, 200, 0), 3)
    cv2.putText(v, f"GT: {NAMES[gt_cls]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
    if pred is not None:
        cls, cf, _, pts = pred
        cv2.polylines(v, [pts], True, (0, 0, 255), 3)
        nm = NAMES[cls] if cls < len(NAMES) else str(cls)
        cv2.putText(v, f"PRED: {nm} {cf:.2f}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    else:
        cv2.putText(v, "PRED: none", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(v, title, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return v


def table(df, by, title):
    t = df.groupby(by).agg(
        n=("status", "size"),
        ok=("status", lambda s: (s == "ok").mean()),
        class_wrong=("status", lambda s: (s == "class_wrong").mean()),
        box_off=("status", lambda s: (s == "box_off").mean()),
        none=("status", lambda s: (s == "none").mean()),
        iou=("iou", "mean"),
    ).round(2)
    print(f"\n=== {title} ===")
    print(t.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="cam_1125 같은 촬영 폴더")
    ap.add_argument("--model", required=True)
    ap.add_argument("--conf", type=float, default=0.05, help="분석용(낮게 둬야 못 찾음/위치 빗나감이 구분됨)")
    ap.add_argument("--ok-conf", type=float, default=0.5, help="실제 사용 기준 신뢰도")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iou", type=float, default=0.5, help="이 값 이상 겹치면 '찾았다'")
    ap.add_argument("--max-save", type=int, default=150, help="틀린 사진 그림 최대 저장 수")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.model)

    color_dir = os.path.join(a.dir, "color")
    txts = sorted(glob.glob(os.path.join(a.dir, "labels", "*.txt")))
    wrong_dir = os.path.join(a.dir, "analysis_wrong")
    os.makedirs(wrong_dir, exist_ok=True)
    for f in glob.glob(os.path.join(wrong_dir, "*.jpg")):
        os.remove(f)

    rows, saved = [], 0
    for k, txt in enumerate(txts, 1):
        stem = os.path.splitext(os.path.basename(txt))[0]
        ip = find_image(color_dir, stem)
        if ip is None:
            continue
        img = cv2.imread(ip)
        h, w = img.shape[:2]
        gts = read_label(txt, w, h)
        if not gts:                      # 빈 배경 사진은 분석에서 제외
            continue
        gt_cls, gt_mask, gt_pts = gts[0]
        preds = predict(model, img, a.conf, a.imgsz)

        best, best_iou = None, 0.0
        for p in preds:
            iou = mask_iou(gt_mask, p[2])
            if iou > best_iou:
                best, best_iou = p, iou

        if best is None:
            status = "none"
        elif best_iou < a.iou:
            status = "box_off"
        elif best[0] != gt_cls:
            status = "class_wrong"
        else:
            status = "ok"

        m = re.search(r"_s(\d+)_.*?_(\d+)$", stem)
        scene = int(m.group(1)) if m else -1
        shot = int(m.group(2)) if m else -1
        rows.append(dict(
            file=stem, scene=scene, shot=shot, bg=(shot - 1) // 3 + 1 if shot > 0 else -1,
            gt=NAMES[gt_cls], pred=(NAMES[best[0]] if best and best[0] < len(NAMES) else (best[0] if best else "")),
            conf=round(best[1], 3) if best else np.nan, iou=round(best_iou, 3),
            n_pred=len(preds), status=status,
            usable=(best is not None and best[1] >= a.ok_conf and status == "ok"),
        ))
        if status != "ok" and saved < a.max_save:
            cv2.imwrite(os.path.join(wrong_dir, f"{status}_{stem}.jpg"),
                        draw(img, gt_pts, gt_cls, best, f"{status} IoU={best_iou:.2f}"))
            saved += 1
        if k % 50 == 0:
            print(f"  {k}/{len(txts)} 처리")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(a.dir, "analysis.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"\n분석한 사진: {len(df)}장")
    print("전체 결과 비율:")
    print(df.status.value_counts(normalize=True).round(3).to_string())
    print(f"\n실제 사용 기준(신뢰도 {a.ok_conf} 이상 + 정답): {df.usable.mean():.1%}")

    table(df, "gt", "클래스별 (정답 기준)")
    table(df, "bg", "배경별 (사진 번호 1~3=1번 배경, 4~6=2번, 7~9=3번)")
    df["conf_bin"] = pd.cut(df.conf.fillna(0), [-0.01, 0.05, 0.25, 0.5, 0.75, 1.0],
                            labels=["~0.05(없음)", "0.05~0.25", "0.25~0.5", "0.5~0.75", "0.75~1"])
    table(df, "conf_bin", "신뢰도별 (낮은 신뢰도에 틀림이 몰리는지)")

    cw = df[df.status == "class_wrong"]
    if len(cw):
        print("\n=== 클래스 헷갈림 (정답 → 모델) ===")
        print(pd.crosstab(cw["gt"], cw["pred"]).to_string())

    # 같은 물체(scene)에서 배경에 따라 결과가 갈리는지
    sc = df[df.scene > 0].groupby(["scene", "bg"]).status.apply(lambda s: (s == "ok").mean()).unstack()
    if sc.shape[1] > 1:
        diff = (sc.max(axis=1) - sc.min(axis=1)).fillna(0)
        print(f"\n=== 같은 물체인데 배경에 따라 정답률이 20%p 이상 갈린 물체: {(diff >= 0.2).sum()}개 / {len(diff)}개 ===")

    print(f"\n저장: {out_csv}")
    print(f"틀린 사진 그림: {wrong_dir}  ({saved}장)")


if __name__ == "__main__":
    main()