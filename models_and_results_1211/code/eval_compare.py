# -*- coding: utf-8 -*-
"""
eval_compare.py — 여러 모델을 '같은 test 사진'(dataset_mix)으로 채점해서 나란히 비교한다. (학습은 하지 않음)

사용 (trash 폴더에서):
  python eval_compare.py --models best_mix_v2.pt runs\\mix_v3\\weights\\best.pt --tags v2 v3 --data dataset_mix --device 0
  (v2 가중치 위치는 본인 폴더에 맞게: runs\\mix_v2\\weights\\best.pt 등)

출력: 표 + compare_scores.csv, compare_by_class.csv (현재 폴더).
  각 test 폴더의 사진 수·물체 수도 같이 보여 준다 (비교할 때 시험 문제가 같은지 확인).

주의: 06_train_mix.py 는 실행할 때마다 train/val/test 를 새로 나눈다. 그래서 예전 점수표(mix_v2)와 새 점수표(mix_v3)는
      서로 다른 시험지로 본 것이다. 이 스크립트는 지금 dataset_mix 의 test 로 두 모델을 다시 채점한다.
      단, v2 가 학습에 쓴 사진이 지금 test 에 섞여 있을 수 있어 v2 쪽이 유리할 수 있다(그래도 v3 가 비슷하거나 낫다면 v3 가 확실히 나은 것).
"""
import argparse
import csv
import os
import sys
from pathlib import Path

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]


def count_set(data, sub):
    lab = Path(data) / "labels" / sub
    n_img = len(list((Path(data) / "images" / sub).glob("*"))) if (Path(data) / "images" / sub).exists() else 0
    n_obj, per = 0, {}
    for f in lab.glob("*.txt") if lab.exists() else []:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.split():
                n_obj += 1
                c = int(line.split()[0])
                per[NAMES[c]] = per.get(NAMES[c], 0) + 1
    return n_img, n_obj, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tags", nargs="+", default=None)
    ap.add_argument("--data", default="dataset_mix")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    tags = args.tags or [Path(m).stem for m in args.models]
    assert len(tags) == len(args.models), "--tags 개수가 --models 와 같아야 해요"
    for m in args.models:
        if not os.path.exists(m):
            sys.exit(f"모델 파일이 없어요: {m}")

    subs = sorted(p.stem.replace("data_", "") for p in Path(args.data).glob("data_test_*.yaml"))
    if not subs:
        sys.exit(f"{args.data} 안에 data_test_*.yaml 이 없어요 (06_train_mix.py 로 만든 dataset_mix 폴더인지 확인)")

    print("\n[test 구성]  사진 수 / 물체 수 / 클래스별 물체")
    for sub in subs:
        n_img, n_obj, per = count_set(args.data, sub)
        print(f"  {sub:22s} {n_img:4d}장 {n_obj:4d}개  {per}")

    from ultralytics import YOLO
    rows, byc = [], []
    kw = {"device": args.device} if args.device else {}
    for tag, w in zip(tags, args.models):
        model = YOLO(w)
        for sub in subs:
            if count_set(args.data, sub)[0] == 0:
                continue
            m = model.val(data=os.path.join(args.data, f"data_{sub}.yaml"), split="test", imgsz=args.imgsz,
                          batch=args.batch, plots=False, verbose=False, workers=args.workers,
                          project=os.path.abspath(os.path.join("runs", "eval")), name=f"cmp_{tag}_{sub}", exist_ok=True, **kw)
            rows.append((tag, sub, m.seg.map50, m.seg.mp, m.seg.mr))
            for i, c in enumerate(m.ap_class_index):
                byc.append((tag, sub, NAMES[int(c)] if int(c) < len(NAMES) else str(c),
                            float(m.seg.ap50[i]), float(m.seg.p[i]), float(m.seg.r[i])))

    print(f"\n{'모델':8s} {'test':22s} {'mask mAP50':>10s} {'P':>6s} {'R':>6s}")
    for r in sorted(rows, key=lambda x: (x[1], x[0])):
        print(f"{r[0]:8s} {r[1]:22s} {r[2]:10.3f} {r[3]:6.3f} {r[4]:6.3f}")
    print(f"\n[클래스별]  {'모델':8s} {'test':22s} {'클래스':6s} {'mAP50':>6s} {'P':>6s} {'R':>6s}")
    for r in sorted(byc, key=lambda x: (x[1], x[2], x[0])):
        print(f"           {r[0]:8s} {r[1]:22s} {r[2]:6s} {r[3]:6.3f} {r[4]:6.3f} {r[5]:6.3f}")
    with open("compare_scores.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["model", "test", "mask_mAP50", "P", "R"]); w.writerows(rows)
    with open("compare_by_class.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["model", "test", "class", "mask_mAP50", "P", "R"]); w.writerows(byc)
    print("\n저장: compare_scores.csv, compare_by_class.csv")


if __name__ == "__main__":
    main()
