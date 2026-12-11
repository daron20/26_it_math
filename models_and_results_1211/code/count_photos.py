# -*- coding: utf-8 -*-
"""
count_photos.py — 우리가 직접 찍은 사진을 "라벨 기준"으로 묶어서 센다. (모델·GPU 필요 없음, 라벨 txt 만 읽음)

묶음(사진 1장당 1개):
  단일-<클래스>     물체 1개 (클래스별로 따로 셈)
  같은클래스-떨어짐  물체 여러 개, 전부 같은 클래스, 서로 안 닿음
  같은클래스-겹침    물체 여러 개, 전부 같은 클래스, 상자가 서로 닿거나 겹침
  섞임-떨어짐       클래스가 2개 이상 섞임, 서로 안 닿음
  섞임-겹침         클래스가 2개 이상 섞임, 상자가 서로 닿거나 겹침
  라벨없음/빈라벨    라벨 파일이 없거나 0줄
"겹침"은 상자(bbox) 기준 근사입니다 (sort_photos.py 의 기준과 완전히 같지는 않을 수 있음).

실행 (code\\trash 폴더에서):
  python count_photos.py                                   # cam_1130_crop\\labels
  python count_photos.py --labels cam_1130_crop\\labels cam_1125\\labels
  python count_photos.py --data dataset_mix               # train/val/test 별로도 센다 (cam_ 사진만)
  python count_photos.py --selftest
결과: 화면 표 + photo_groups.csv (사진마다 묶음·클래스별 물체 수)
"""
import argparse
import collections
import csv
import glob
import os

import numpy as np

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]


def read_boxes(path):
    out = []
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        for line in f:
            v = line.split()
            if len(v) < 7:
                continue
            p = np.array(v[1:], dtype=float).reshape(-1, 2)
            out.append((int(v[0]), p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
    return out


def touch(a, b):
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0 and min(a[4], b[4]) - max(a[2], b[2]) >= 0


def group_of(objs):
    if objs is None:
        return "라벨없음"
    if len(objs) == 0:
        return "빈라벨"
    if len(objs) == 1:
        return f"단일-{NAMES[objs[0][0]]}"
    classes = {o[0] for o in objs}
    overlap = any(touch(objs[i], objs[j]) for i in range(len(objs)) for j in range(i + 1, len(objs)))
    kind = "같은클래스" if len(classes) == 1 else "섞임"
    return f"{kind}-{'겹침' if overlap else '떨어짐'}"


ORDER = [f"단일-{n}" for n in NAMES] + ["같은클래스-떨어짐", "같은클래스-겹침", "섞임-떨어짐", "섞임-겹침", "빈라벨", "라벨없음"]


def summarize(label_files):
    rows, cnt, per_cls = [], collections.Counter(), collections.Counter()
    for lp in label_files:
        objs = read_boxes(lp)
        g = group_of(objs)
        cnt[g] += 1
        by = collections.Counter(NAMES[o[0]] for o in (objs or []))
        per_cls.update(by)
        rows.append([os.path.basename(lp), g, len(objs or [])] + [by.get(n, 0) for n in NAMES])
    return rows, cnt, per_cls


def show(title, cnt, per_cls):
    total = sum(cnt.values())
    print(f"\n[{title}]  사진 {total}장, 물체 {sum(per_cls.values())}개")
    for g in ORDER:
        if cnt.get(g):
            print(f"  {g:<14}{cnt[g]:>5}장")
    print("  클래스별 물체 수: " + ", ".join(f"{n} {per_cls.get(n, 0)}" for n in NAMES))


def selftest():
    import tempfile
    d = tempfile.mkdtemp()

    def w(name, lines):
        open(os.path.join(d, name), "w").write("\n".join(lines))

    sq = lambda c, x, y: f"{c} {x} {y} {x + .1} {y} {x + .1} {y + .1} {x} {y + .1}"
    w("a.txt", [sq(0, .1, .1)])                                  # 단일-pet
    w("b.txt", [sq(0, .1, .1), sq(0, .6, .6)])                   # 같은클래스-떨어짐
    w("c.txt", [sq(0, .1, .1), sq(0, .15, .15)])                 # 같은클래스-겹침
    w("d.txt", [sq(0, .1, .1), sq(1, .7, .7)])                   # 섞임-떨어짐
    w("e.txt", [sq(0, .1, .1), sq(2, .15, .1)])                  # 섞임-겹침
    w("f.txt", [])                                               # 빈라벨
    rows, cnt, per = summarize(sorted(glob.glob(os.path.join(d, "*.txt"))) + [os.path.join(d, "none.txt")])
    want = {"단일-pet": 1, "같은클래스-떨어짐": 1, "같은클래스-겹침": 1, "섞임-떨어짐": 1, "섞임-겹침": 1, "빈라벨": 1, "라벨없음": 1}
    assert dict(cnt) == want, dict(cnt)
    print("selftest 통과")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="*", default=["cam_1130_crop/labels"])
    ap.add_argument("--data", default=None, help="dataset_mix 폴더를 주면 train/val/test 별로도 센다")
    ap.add_argument("--out", default="photo_groups.csv")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    allrows = []
    for folder in a.labels:
        files = sorted(glob.glob(os.path.join(folder, "*.txt")))
        if not files:
            print(f"라벨이 없어요: {folder}")
            continue
        rows, cnt, per = summarize(files)
        show(folder, cnt, per)
        allrows += [[folder] + r for r in rows]

    if a.data:
        for sub in sorted(os.listdir(os.path.join(a.data, "labels"))):
            files = [f for f in sorted(glob.glob(os.path.join(a.data, "labels", sub, "*.txt")))
                     if os.path.basename(f).startswith("cam_")]
            if files:
                rows, cnt, per = summarize(files)
                show(f"{a.data} / {sub} (우리 사진만)", cnt, per)

    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["folder", "photo", "group", "n_objects"] + NAMES)
        w.writerows(allrows)
    print(f"\n저장: {a.out}")


if __name__ == "__main__":
    main()
