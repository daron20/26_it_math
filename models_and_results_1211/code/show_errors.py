# -*- coding: utf-8 -*-
"""
show_errors.py — pet_errors.csv 에 나온 사진을 열어서 "정답(초록)"과 "페트 예측(빨강)"을 같이 그려 준다.
눈으로 보고 라벨이 빠졌는지·틀렸는지·모델이 틀렸는지 바로 가르려는 용도.

  초록 상자 = 정답 라벨 (클래스 이름 표시)       빨강 상자 = 최종 판정이 페트인 예측 (신뢰도 표시)
  회색 얇은 상자 = 그 밖의 예측 (참고)

실행 (pet_errors.py 를 돌렸던 폴더에서):
  python show_errors.py --model runs\\mix_v3\\weights\\best.pt --thr thresholds.json --data dataset_mix --sub test_cam_1130_crop --device 0
  python show_errors.py --selftest
결과: pet_err_vis\\ 폴더에 사진마다 1장씩. 확인 우선순위 순서로 번호가 붙어 있음 (01_ 이 가장 먼저 볼 것).
      우선순위: 정답 없음 → 혼동 → 쪼개짐 → 부분 겹침
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np

import pet_errors as PE

PRIORITY = {"정답 없음": 0, "혼동": 1, "쪼개짐": 2, "쪼개짐(다른 클래스 물체 위)": 2, "부분 겹침": 3}


def imread(path):
    data = np.fromfile(str(path), dtype=np.uint8)          # 한글 경로도 읽기
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        buf.tofile(str(path))


def draw(img, item, thr, cls_idx, T, note=""):
    out = img.copy()
    for gc, b in item["gt"]:
        x1, y1, x2, y2 = (int(v) for v in b)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 3)
        cv2.putText(out, f"GT {T.NAMES[gc]}", (x1 + 4, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
    for c, p, b in item["pr"]:
        x1, y1, x2, y2 = (int(v) for v in b)
        if T.final_label(c, p, thr) == cls_idx:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(out, f"{T.NAMES[cls_idx]} {p:.2f}", (x1 + 4, y2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), (160, 160, 160), 1)
    if note:
        cv2.rectangle(out, (0, 0), (out.shape[1], 34), (30, 30, 30), -1)
        cv2.putText(out, note, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def selftest():
    T = PE.load_thr_module()
    pet = T.NAMES.index("pet")
    thr = {n: 0.35 for n in T.NAMES}
    img = np.full((300, 600, 3), 230, np.uint8)
    item = {"gt": [(T.NAMES.index("glass"), [20, 20, 200, 250])], "pr": [(pet, 0.9, [30, 30, 190, 240])]}
    out = draw(img, item, thr, pet, T, "selftest")
    assert out.shape == img.shape and (out != img).any()
    print("selftest 통과")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--thr", default="thresholds.json")
    ap.add_argument("--data", default="dataset_mix")
    ap.add_argument("--sub", default="test_cam_1130_crop")
    ap.add_argument("--cls", default="pet")
    ap.add_argument("--csv", default="pet_errors.csv")
    ap.add_argument("--det-conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="")
    ap.add_argument("--out", default="pet_err_vis")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.model:
        raise SystemExit("--model 이 필요해요 (또는 --selftest)")

    import json
    T = PE.load_thr_module()
    cls_idx = T.NAMES.index(a.cls)
    thr = json.load(open(a.thr, encoding="utf-8"))["thr"]

    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    photos = {}
    for r in rows:
        photos.setdefault(r["photo"], []).append(f"{r['kind']} {r['conf']}" + (f" (정답 {r['gt_class']})" if r["gt_class"] else ""))
    order = sorted(photos, key=lambda p: (min(PRIORITY.get(k.split(" ")[0], 9) for k in photos[p]), p))

    imgs = [Path(a.data) / "images" / a.sub / p for p in order]
    miss = [str(p) for p in imgs if not p.exists()]
    if miss:
        raise SystemExit("없는 사진: " + ", ".join(miss[:3]) + " ...  (--sub / --data 확인)")

    from ultralytics import YOLO
    model = YOLO(a.model)
    T_args = argparse.Namespace(det_conf=a.det_conf, imgsz=a.imgsz, device=a.device)
    items = T.predict_set(model, [str(p) for p in imgs], a.data, a.sub, T_args)

    outdir = Path(a.out)
    outdir.mkdir(exist_ok=True)
    for i, (name, ip, it) in enumerate(zip(order, imgs, items), 1):
        img = imread(ip)
        if img is None:
            print("읽기 실패:", ip)
            continue
        note = " | ".join(photos[name])[:110]
        imwrite(outdir / f"{i:02d}_{name}", draw(img, it, thr, cls_idx, T, note))
    print(f"{len(order)}장 저장: {outdir}\\  (01_ 부터 순서대로 보세요)")
    print("초록=정답 라벨, 빨강=페트 예측. 맨 위 줄에 오류 종류가 적혀 있어요.")


if __name__ == "__main__":
    main()
