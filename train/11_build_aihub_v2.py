"""11_build_aihub_v2.py  -  동료가 준 AI Hub 데이터(JSON 폴리곤) → 6클래스 YOLO-seg 학습 데이터(dataset_v2)

최종 클래스 (번호는 모든 스크립트에서 같아요)
  0 pet    페트병 · 플라스틱 · 일회용 음료수 컵
  1 can    음료캔 · 커피캔 · 참치캔
  2 glass  유리병
  3 paper  종이곽 · 종이 · 종이컵        (예전 papercup 3번 → paper 3번, 기존 라벨 그대로 써도 됨)
  4 other  스티로폼 · 분류 안 되는 것    (학습 후 12_thresholds.py 기준값보다 낮은 예측도 other로 보냄)
  5 vinyl  투명 비닐 · 과자봉지

동료 데이터는 other 안에 종이 / 스티로폼 / 비닐이 섞여 있어서, manifest.csv 의 source_category(분류)로 다시 나눠요.
  페트병 → pet,  캔류 → can,  유리병 → glass,  종이류 → paper,  스티로폼 → other,  비닐 → vinyl

하는 일
  1. 물체(object_group) 단위로 train 70% / val 15% / test 15%  (같은 물체의 여러 각도는 반드시 같은 묶음)
  2. 클래스마다 최대 --cap 장  (소분류를 돌아가며 고르고, 물체마다 1장씩 먼저 → 같은 물체 사진만 몰리지 않게)
  3. 사진 긴 변을 --max-side 로 줄여 저장 (USB 용량 절약)
  4. JSON 픽셀 폴리곤 → YOLO 라벨(0~1 비율)
  5. --v1 dataset_v1 을 주면 예전 데이터에서 '동료 데이터에 없는 물체'만 더함
     (일회용음료수잔 → pet, 신문지 → paper 등. 같은 물체가 두 번 들어가지 않게 물체 번호로 거름)
  6. 클래스별 미리보기 그림 preview_<클래스>.jpg, 개수표 summary.csv, 나누기 기록 split.csv, data.yaml

실행 (trash 폴더에서)
  python 11_build_aihub_v2.py --src "C:\\Users\\82106\\Downloads\\AIHub_전달용_20261126_125422" --dry          # 개수만 보기
  python 11_build_aihub_v2.py --src "C:\\Users\\82106\\Downloads\\AIHub_전달용_20261126_125422" --v1 dataset_v1
  옵션: --out dataset_v2  --cap 1000 (0=전부)  --max-side 1280  --keep-risk (자동검사 위험 사진도 포함)
        --seed 42  --threads 4  --overwrite (이미 있는 out 폴더를 지우고 다시)
"""
import argparse
import collections
import csv
import glob
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]
COLORS = [(255, 128, 0), (0, 200, 255), (0, 220, 0), (200, 0, 200), (0, 0, 255), (255, 255, 0)]   # BGR

# 동료 데이터: 분류(source_category) → 클래스.  소분류(subtype)로 따로 바꾸고 싶으면 SUB_MAP 에 적기
CAT_MAP = {"페트병": 0, "캔류": 1, "유리병": 2, "종이류": 3, "스티로폼": 4, "비닐": 5}
SUB_MAP = {}            # 예: {"에어캡": 4}  → 에어캡만 other 로

# 예전 dataset_v1: 소분류 → 클래스
V1_MAP = {"페트병": 0, "일회용음료수잔": 0,
          "맥주캔": 1, "음료수캔": 1, "커피캔": 1,
          "기타술병": 2, "맥주병": 2, "박카스병": 2, "소주병": 2, "음료수병": 2,
          "상자류": 3, "신문지": 3, "음료수곽": 3,
          "스티로폼": 4, "포장용기": 4,
          "포장제": 5}

SPLITS = ("train", "val", "test")
STATUS_RANK = {"approved": 0, "pending": 1}
INSP_RANK = {"normal": 0, "bottle": 1, "risk": 2}


def read_csv_any(path):
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise SystemExit("CSV를 읽지 못했어요: " + path)


def imread(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def load_colleague(src, keep_risk):
    rows = read_csv_any(os.path.join(src, "manifest.csv"))
    recs, dropped = [], collections.Counter()
    for r in rows:
        cls = SUB_MAP.get(r["subtype"], CAT_MAP.get(r["source_category"]))
        if cls is None:
            dropped["분류 모름:" + r["source_category"]] += 1
            continue
        if r.get("inspection_group") == "risk" and not keep_risk:
            dropped["자동검사 위험(risk)"] += 1
            continue
        img = os.path.join(src, *r["image"].replace("\\", "/").split("/"))
        lbl = os.path.join(src, *r["label"].replace("\\", "/").split("/"))
        stem = os.path.splitext(os.path.basename(img))[0]
        recs.append(dict(src="colleague", name="ah_" + stem, img=img, lbl=lbl, cls=cls, sub=r["subtype"],
                         grp=r["object_group"], status=r.get("review_status", ""),
                         insp=r.get("inspection_group", ""), split=None))
    return recs, dropped


def load_v1(v1, colleague_groups):
    path = os.path.join(v1, "split.csv")
    if not os.path.exists(path):
        print("  ! dataset_v1/split.csv 가 없어서 예전 데이터는 건너뛰어요")
        return [], collections.Counter()
    recs, dropped = [], collections.Counter()
    for r in read_csv_any(path):
        cls = V1_MAP.get(r["subclass"])
        if cls is None:
            dropped["v1 분류 모름:" + r["subclass"]] += 1
            continue
        if r["obj_id"] in colleague_groups:
            dropped["v1 동료 데이터와 같은 물체"] += 1
            continue
        img = os.path.join(v1, "images", r["split"], r["name"] + ".jpg")
        lbl = os.path.join(v1, "labels", r["split"], r["name"] + ".txt")
        if not (os.path.exists(img) and os.path.exists(lbl)):
            dropped["v1 파일 없음"] += 1
            continue
        recs.append(dict(src="v1", name=r["name"], img=img, lbl=lbl, cls=cls, sub=r["subclass"],
                         grp=r["obj_id"], status="v1", insp="", split=r["split"]))
    return recs, dropped


def assign_splits(recs, ratios, seed):
    """동료 데이터: 소분류마다 물체 단위로 나눔 (v1 은 예전 나누기 그대로)"""
    rng = random.Random(seed)
    by_sub = collections.defaultdict(set)
    for r in recs:
        if r["split"] is None:
            by_sub[(r["cls"], r["sub"])].add(r["grp"])
    where = {}
    for key in sorted(by_sub):
        ids = sorted(by_sub[key])
        rng.shuffle(ids)
        n_tr, n_va = round(len(ids) * ratios[0]), round(len(ids) * ratios[1])
        for k, g in enumerate(ids):
            where[g] = "train" if k < n_tr else ("val" if k < n_tr + n_va else "test")
    for r in recs:
        if r["split"] is None:
            r["split"] = where[r["grp"]]


def pick(recs, cap, ratios, seed):
    """(클래스, 묶음)마다 cap×비율 장까지. 소분류를 돌아가며, 소분류 안에서는 물체마다 1장씩 먼저"""
    if cap <= 0:
        return list(recs)
    rng = random.Random(seed + 1)
    pool = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for r in recs:
        pool[(r["cls"], r["split"])][r["sub"]][r["grp"]].append(r)
    out = []
    for (cls, sp), subs in sorted(pool.items()):
        limit = round(cap * ratios[SPLITS.index(sp)])
        queues = []
        for sub in sorted(subs):
            groups = list(subs[sub].values())
            rng.shuffle(groups)
            for g in groups:                                   # 사람이 승인한 것 · 일반 사진부터
                g.sort(key=lambda r: (STATUS_RANK.get(r["status"], 1), INSP_RANK.get(r["insp"], 1), r["name"]))
            order, rnd = [], 0
            while True:                                        # 1바퀴: 물체마다 1장, 2바퀴: 2번째 장 ...
                got = [g[rnd] for g in groups if len(g) > rnd]
                if not got:
                    break
                order += got
                rnd += 1
            queues.append(order)
        chosen, k = [], 0
        while len(chosen) < limit and any(queues):
            q = queues[k % len(queues)]
            if q:
                chosen.append(q.pop(0))
            k += 1
        out += chosen
    return out


def json_to_lines(lbl, cls, W, H):
    with open(lbl, encoding="utf-8") as f:
        d = json.load(f)
    sx = W / float(d.get("width") or W)        # JSON 크기와 실제 사진 크기가 다르면 맞춤
    sy = H / float(d.get("height") or H)
    lines = []
    for o in d.get("objects", []):
        pts = np.asarray(o.get("polygon", []), dtype=np.float64).reshape(-1, 2)
        if len(pts) < 3:
            continue
        pts = pts * [sx / W, sy / H]
        pts = np.clip(pts, 0, 1)
        lines.append(f"{cls} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in pts))
    return lines


def v1_lines(lbl, cls):
    out = []
    with open(lbl) as f:
        for line in f:
            v = line.split()
            if len(v) >= 7:
                out.append(f"{cls} " + " ".join(v[1:]))
    return out


def write_one(r, out, max_side):
    img = imread(r["img"])
    if img is None:
        return r, "사진 읽기 실패", 0
    H, W = img.shape[:2]
    try:
        lines = json_to_lines(r["lbl"], r["cls"], W, H) if r["src"] == "colleague" else v1_lines(r["lbl"], r["cls"])
    except Exception as e:                                    # 깨진 JSON
        return r, f"라벨 읽기 실패({type(e).__name__})", 0
    if not lines:
        return r, "폴리곤 없음", 0
    s = max_side / max(H, W)
    if s < 1:
        img = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(
        os.path.join(out, "images", r["split"], r["name"] + ".jpg"))
    with open(os.path.join(out, "labels", r["split"], r["name"] + ".txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return r, "", len(lines)


def preview(out, done, n=12, tile=320, seed=3):
    rng = random.Random(seed)
    for c, name in enumerate(NAMES):
        mine = [r for r in done if r["cls"] == c]
        if not mine:
            continue
        tiles = []
        for r in rng.sample(mine, min(n, len(mine))):
            ip = os.path.join(out, "images", r["split"], r["name"] + ".jpg")
            img = imread(ip)
            h, w = img.shape[:2]
            with open(os.path.join(out, "labels", r["split"], r["name"] + ".txt")) as f:
                for line in f:
                    v = line.split()
                    p = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
                    cv2.polylines(img, [p], True, (0, 0, 0), max(4, w // 120))
                    cv2.polylines(img, [p], True, (0, 255, 0), max(2, w // 250))
            s = tile / max(h, w)
            img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))))
            canvas = np.zeros((tile, tile, 3), np.uint8)
            canvas[:img.shape[0], :img.shape[1]] = img
            cv2.putText(canvas, r["sub"].encode("ascii", "ignore").decode() or r["src"], (5, tile - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(canvas)
        tiles += [np.zeros((tile, tile, 3), np.uint8)] * (-len(tiles) % 4)
        grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imencode(".jpg", grid)[1].tofile(os.path.join(out, f"preview_{name}.jpg"))


def table(recs, title):
    t = collections.defaultdict(collections.Counter)
    for r in recs:
        t[r["cls"]][r["split"]] += 1
    print(f"\n[{title}]  클래스별 사진 수 (train / val / test / 합계)")
    tot = collections.Counter()
    for c in range(len(NAMES)):
        x = t[c]
        tot.update(x)
        print(f"  {c} {NAMES[c]:6s} {x['train']:5d} / {x['val']:4d} / {x['test']:4d} / {sum(x.values()):5d}")
    print(f"  합계     {tot['train']:5d} / {tot['val']:4d} / {tot['test']:4d} / {sum(tot.values()):5d}")
    return t


def main():
    ap = argparse.ArgumentParser(description="동료 AI Hub 데이터 → 6클래스 YOLO-seg 데이터셋")
    ap.add_argument("--src", required=True, help="동료 폴더 (manifest.csv 가 있는 곳)")
    ap.add_argument("--out", default="dataset_v2")
    ap.add_argument("--v1", default="", help="예전 dataset_v1 폴더 (동료 데이터에 없는 물체만 더함)")
    ap.add_argument("--cap", type=int, default=1000, help="클래스당 최대 사진 수 (train+val+test 합). 0=전부")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--keep-risk", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dry", action="store_true", help="개수만 보고 파일은 안 만듦")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if not os.path.exists(os.path.join(a.src, "manifest.csv")):
        raise SystemExit(f"{a.src} 에 manifest.csv 가 없어요. 동료 폴더 경로를 확인하세요.")
    recs, dropped = load_colleague(a.src, a.keep_risk)
    groups = {r["grp"] for r in recs}
    if a.v1:
        v1recs, d2 = load_v1(a.v1, groups)
        recs += v1recs
        dropped.update(d2)
    assign_splits(recs, a.ratios, a.seed)
    print(f"후보 사진 {len(recs)}장 (동료 {sum(r['src'] == 'colleague' for r in recs)}, v1 {sum(r['src'] == 'v1' for r in recs)})")
    for k, v in sorted(dropped.items()):
        print(f"  뺀 것: {k} {v}장")
    table(recs, "후보 전체")
    sel = pick(recs, a.cap, a.ratios, a.seed)
    table(sel, f"고른 것 (cap {a.cap})")
    subs = collections.Counter((r["cls"], r["sub"]) for r in sel)
    print("\n[소분류별 고른 사진 수]")
    for c in range(len(NAMES)):
        items = [f"{s} {n}" for (cc, s), n in sorted(subs.items()) if cc == c]
        print(f"  {NAMES[c]:6s}: " + ", ".join(items))
    if a.dry:
        print("\n(--dry: 파일은 만들지 않았어요)")
        return

    if os.path.exists(a.out):
        if not a.overwrite:
            raise SystemExit(f"{a.out} 폴더가 이미 있어요. 지우고 다시 만들려면 --overwrite 를 붙이세요.")
        shutil.rmtree(a.out)
    for sp in SPLITS:
        os.makedirs(os.path.join(a.out, "images", sp))
        os.makedirs(os.path.join(a.out, "labels", sp))

    t0, done, fail, inst = time.time(), [], collections.Counter(), collections.Counter()
    with ThreadPoolExecutor(max_workers=max(1, a.threads)) as ex:
        for i, (r, err, n) in enumerate(ex.map(lambda r: write_one(r, a.out, a.max_side), sel)):
            if err:
                fail[err] += 1
            else:
                done.append(r)
                inst[r["cls"]] += n
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(sel)}  {time.time() - t0:.0f}초")
    if fail:
        print("  저장 못 한 사진:", dict(fail))

    with open(os.path.join(a.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
        f.write("".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    with open(os.path.join(a.out, "split.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["name", "source", "class", "subtype", "object_group", "split", "review_status", "inspection"])
        for r in done:
            w.writerow([r["name"], r["src"], NAMES[r["cls"]], r["sub"], r["grp"], r["split"], r["status"], r["insp"]])
    t = table(done, "저장한 것")
    with open(os.path.join(a.out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class", "train", "val", "test", "total_images", "instances"])
        for c in range(len(NAMES)):
            x = t[c]
            w.writerow([NAMES[c], x["train"], x["val"], x["test"], sum(x.values()), inst[c]])
    preview(a.out, done)
    mb = sum(os.path.getsize(p) for p in glob.glob(os.path.join(a.out, "**", "*"), recursive=True) if os.path.isfile(p)) / 1e6
    print(f"\n끝: {len(done)}장, {mb:.0f} MB, {time.time() - t0:.0f}초 → {a.out}")
    print("  미리보기 preview_*.jpg 를 열어 클래스가 맞는지 꼭 확인하세요.")


if __name__ == "__main__":
    main()
