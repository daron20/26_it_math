# -*- coding: utf-8 -*-
"""
view_labels.py — 라벨링한 사진 위에 라벨(마스크)을 겹쳐서 눈으로 확인한다. (읽기만 하고 라벨은 건드리지 않음)

사용 (trash 폴더에서):
  python view_labels.py --dir cam_1209_crop --from 114 --to 125     # 장면 번호 범위
  python view_labels.py --dir cam_1209_crop --name A_s114_L0_01     # 사진 1장
  python view_labels.py --dir cam_1209_crop --from 114 --to 125 --show   # 저장하고 창으로도 보기 (아무 키 = 다음, q = 끝)

결과: <dir>\\label_check\\<사진이름>.png  (사진마다)  +  contact_sheet.png (한 장에 모아보기)
색: pet 파랑 · can 노랑 · glass 초록 · paper 보라 · other 회색 · vinyl 주황. 번호는 라벨 파일의 줄 순서.
"""
import argparse
import glob
import os
import re

import cv2
import numpy as np

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]
COLORS = [(255, 160, 0), (0, 200, 255), (0, 255, 0), (255, 0, 255), (200, 200, 200), (0, 128, 255)]  # BGR


def imread(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def draw(img, label_path):
    H, W = img.shape[:2]
    fill, line_img = img.copy(), img.copy()
    n = 0
    with open(label_path) as f:
        for i, l in enumerate(x.split() for x in f if x.strip()):
            c = int(l[0])
            p = (np.array(l[1:], float).reshape(-1, 2) * [W, H]).astype(np.int32)
            cv2.fillPoly(fill, [p], COLORS[c])
            cv2.polylines(line_img, [p], True, COLORS[c], 2)
            x, y = p.min(0)
            cv2.putText(line_img, f"{i + 1}:{NAMES[c]}", (int(x), max(15, int(y) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS[c], 2)
            n += 1
    return cv2.addWeighted(fill, 0.35, line_img, 0.65, 0), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--from", dest="s0", type=int, default=None)
    ap.add_argument("--to", dest="s1", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    names = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(a.dir, "labels", "*.txt")))
    if a.name:
        names = [n for n in names if n == a.name]
    elif a.s0 is not None:
        def scene(n):
            m = re.match(r"^[AB]_s(\d+)_", n)
            return int(m.group(1)) if m else -1
        names = [n for n in names if a.s0 <= scene(n) <= (a.s1 if a.s1 is not None else 10 ** 6)]
    out_dir = os.path.join(a.dir, "label_check")
    os.makedirs(out_dir, exist_ok=True)
    tiles = []
    for n in names:
        lp = os.path.join(a.dir, "labels", n + ".txt")
        cp = next(iter(glob.glob(os.path.join(a.dir, "color", n + ".*"))), None)
        if cp is None or os.path.getsize(lp) == 0:
            continue
        out, cnt = draw(imread(cp), lp)
        cv2.putText(out, f"{n}  objects: {cnt}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
        cv2.putText(out, f"{n}  objects: {cnt}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1)
        imwrite(os.path.join(out_dir, n + ".png"), out)
        h, w = out.shape[:2]
        tiles.append(cv2.resize(out, (640, int(640 * h / w))))
        if a.show:
            cv2.imshow("label check (q = quit)", out)
            if cv2.waitKey(0) & 0xFF in (ord("q"), 27):
                break
    if a.show:
        cv2.destroyAllWindows()
    shown = len(tiles)
    if tiles:
        th = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        imwrite(os.path.join(out_dir, "contact_sheet.png"), sheet)
    print(f"{len(names)}개 라벨 중 {shown}장 확인 그림 저장: {out_dir}")


if __name__ == "__main__":
    main()
