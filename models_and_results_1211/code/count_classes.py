# -*- coding: utf-8 -*-
"""
count_classes.py — 학습 데이터(dataset_mix)에 클래스별로 물체가 몇 개 들어 있는지 센다. (읽기만 함)

사용 (데스크톱 trash 폴더에서, 06_train_mix.py --build-only 로 dataset_mix 를 만든 뒤):
  python count_classes.py --data dataset_mix

출력: train / val / test 마다 클래스별 [물체 수 · 사진 수], 그리고 train 에서 우리 카메라(cam_*)와 AI Hub 비율.
  - 우리 카메라 사진은 파일 이름이 cam_ 으로 시작하고, _r1 _r2 는 --repeat 로 복사한 것(같은 물체가 여러 번 센다).
"""
import argparse
import collections
import glob
import os

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]


def count(lbl_dir):
    inst = collections.defaultdict(collections.Counter)      # 출처 -> 클래스 -> 물체 수
    imgs = collections.defaultdict(collections.Counter)      # 출처 -> 클래스 -> 사진 수
    for p in glob.glob(os.path.join(lbl_dir, "*.txt")):
        src = "cam" if os.path.basename(p).startswith("cam_") else "aihub"
        seen = set()
        with open(p) as f:
            for line in f:
                v = line.split()
                if v:
                    c = int(v[0])
                    inst[src][c] += 1
                    seen.add(c)
        for c in seen:
            imgs[src][c] += 1
    return inst, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_mix")
    a = ap.parse_args()
    for sub in sorted(os.listdir(os.path.join(a.data, "labels"))):
        d = os.path.join(a.data, "labels", sub)
        if not os.path.isdir(d):
            continue
        inst, imgs = count(d)
        n_files = len(glob.glob(os.path.join(d, "*.txt")))
        print(f"\n[{sub}]  사진 {n_files}장")
        print(f"  {'클래스':8s} {'물체 합계':>9s} {'(AI Hub':>9s} {'우리':>6s})  {'사진 수':>7s}")
        tot = sum(sum(c.values()) for c in inst.values())
        for i, n in enumerate(NAMES):
            ia, ic = inst["aihub"][i], inst["cam"][i]
            ph = imgs["aihub"][i] + imgs["cam"][i]
            share = f"{100 * (ia + ic) / tot:4.0f}%" if tot else ""
            print(f"  {n:8s} {ia + ic:9d} {ia:9d} {ic:6d}  {ph:7d}   {share}")
        if sub == "train" and tot:
            cam = sum(inst["cam"].values())
            print(f"  → 우리 카메라 물체 비중: {100 * cam / tot:.0f}%  (AI Hub {tot - cam}개 / 우리 {cam}개, repeat 복사 포함)")
            cnt = [sum(inst[s][i] for s in inst) for i in range(len(NAMES))]
            nz = [c for c in cnt if c]
            if nz:
                print(f"  → 가장 많은 클래스 / 가장 적은 클래스 = {max(nz) / min(nz):.1f} 배  (0개인 클래스: {[NAMES[i] for i, c in enumerate(cnt) if c == 0]})")


if __name__ == "__main__":
    main()
