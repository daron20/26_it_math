"""7단계 · AI Hub(dataset_v2) + 우리 카메라 사진(cam_*)을 합쳐서 한 모델로 학습하고, 사진 종류별로 채점.

클래스 6개: 0 pet · 1 can · 2 glass · 3 paper · 4 other · 5 vinyl  (11_build_aihub_v2.py 와 같은 번호)

6클래스 실행 예 (데스크톱 GPU):
    python 06_train_mix.py --aihub dataset_v2 --cam cam_1125 cam_1130_crop --cam-map 4:5 --model yolo11s-seg.pt --epochs 50 --batch 16 --device 0 --name mix_v2

05_label_single.py로 라벨링한 폴더를 읽는다 (labels 폴더에 라벨이 있는 사진만 사용, x로 뺀 사진은 제외).
우리 사진은 '장면(=물체) 단위'로 train / val / test 를 나눈다. B 그룹(평가용 물체) 장면은 모두 test.

실행 예 (노트북 CPU · 밤새 돌리기):
    python 06_train_mix.py --cam cam_1125 --model best_aihub_v1.pt --epochs 15 --aihub-max 600
실행 예 (데스크톱 GPU):
    python 06_train_mix.py --cam cam_1125 cam_1126 --model yolo11s-seg.pt --epochs 50 --batch 16 --device 0
데이터만 만들어 보기:
    python 06_train_mix.py --cam cam_1125 --build-only

옵션:
  --aihub dataset_v1      AI Hub 데이터셋 폴더 (images/train·val·test, labels/...). [추가] none 이면 AI Hub 없이 우리 사진만 (split.csv 만들기용)
  --cam cam_1125 ...      우리 사진 폴더 (여러 개 가능: 옆 사진 폴더, 위 사진 폴더)
  --chunk 15              한 장면에 사진이 많으면(물체를 바꿔 가며 찍었으면) 번호 15개씩 끊어서 따로 장면으로 봄 (0 = 안 끊음)
  --cam-map 4:5           우리 사진 라벨의 클래스 번호를 바꿔서 넣음 (원본 라벨은 그대로). 예: 예전 other(4)로 단 비닐 → vinyl(5)
  --synth synth_cp ...    [추가] 14_compose.py 로 만든 합성 폴더 (color/ + labels/). train 에만 들어가고 val·test 에는 안 들어감
  --test-scenes ...       테스트로 쓸 장면을 직접 지정 (예: cam_1125/A_s003 cam_1125/A_s025). 안 주면 자동으로 고름
  --test-ratio 0.2        자동으로 고를 때 클래스마다 테스트로 뺄 장면 비율
  --repeat 3              우리 train 사진을 몇 배로 늘릴지 (AI Hub에 묻히지 않게)
  --aihub-max 0           AI Hub train에서 쓸 최대 장수 (0 = 전부). CPU로 빨리 돌릴 때 600 정도
  --model                 시작 모델. best_aihub_v1.pt (이어서 학습, 빠름) 또는 yolo11s-seg.pt (처음부터)
  --baseline              비교할 기존 모델 (기본: 없음. 클래스 수가 같은 모델만 의미 있어요)
  --epochs 30 --imgsz 640 --batch 8 --device "" (GPU면 0) --workers 2 --name mix_v1
"""
import argparse
import collections
import csv
import glob
import os
import random
import shutil
import sys
import time

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]


def scene_of(stem):            # A_s001_L0_01 -> A_s001
    p = stem.split("_")
    return f"{p[0]}_{p[1]}" if len(p) >= 2 else stem


def shot_of(stem):             # A_s002_L0_094 -> 94  (번호가 없으면 None)
    t = stem.split("_")[-1]
    return int(t) if t.isdigit() else None


def parse_map(text):
    """'4:5,3:3' -> {4: 5, 3: 3}"""
    out = {}
    for part in (text or "").replace(" ", "").split(","):
        if part:
            a, b = part.split(":")
            out[int(a)] = int(b)
    return out


def first_class(lbl_path, cmap=None):
    with open(lbl_path) as f:
        for line in f:
            v = line.split()
            if v:
                c = int(v[0])
                return (cmap or {}).get(c, c)
    return None                 # 빈 라벨 = 물체 없음 (빈 배경)


def collect_cam(cam_dirs, chunk=0, cmap=None):
    """우리 사진 폴더들 → {장면ID: {"items": [(이미지, 라벨, 출력이름)], "cls": 대표 클래스, "group": A/B}}
    chunk>0 이면 사진 번호가 chunk 보다 큰 장면을 번호 chunk개씩 끊어 여러 장면으로 나눔
    (장면 전환 없이 물체를 바꿔 가며 찍은 폴더용. 이웃 묶음끼리는 같은 물체가 있을 수 있어 완벽하진 않아요)"""
    scenes = {}
    for cd in cam_dirs:
        cam = os.path.basename(os.path.normpath(cd))
        stems = []
        for lp in sorted(glob.glob(os.path.join(cd, "labels", "*.txt"))):
            stem = os.path.splitext(os.path.basename(lp))[0]
            if os.path.exists(os.path.join(cd, "color", stem + ".jpg")):
                stems.append((stem, lp))
        max_shot = collections.defaultdict(int)
        for stem, _ in stems:
            max_shot[scene_of(stem)] = max(max_shot[scene_of(stem)], shot_of(stem) or 0)
        for stem, lp in stems:
            ip = os.path.join(cd, "color", stem + ".jpg")
            sc = scene_of(stem)
            if chunk > 0 and max_shot[sc] > chunk and shot_of(stem) is not None:
                sc = f"{sc}_k{(shot_of(stem) - 1) // chunk:02d}"
            sid = f"{cam}/{sc}"
            s = scenes.setdefault(sid, {"items": [], "classes": [], "group": stem.split("_")[0], "cam": cam})
            s["items"].append((ip, lp, f"{cam}_{stem}"))
            c = first_class(lp, cmap)
            if c is not None:
                s["classes"].append(c)
    for s in scenes.values():
        s["cls"] = collections.Counter(s["classes"]).most_common(1)[0][0] if s["classes"] else None
    return scenes


def split_scenes(scenes, test_scenes, test_ratio, val_ratio, seed):
    """장면 단위로 train / val / test. 빈 배경 장면은 train, B 그룹은 test."""
    rng = random.Random(seed)
    split = {}
    by_cls = collections.defaultdict(list)
    for sid, s in sorted(scenes.items()):
        if s["cls"] is None:
            split[sid] = "train"
        elif test_scenes is not None:
            split[sid] = "test" if sid in test_scenes else None
        elif s["group"] == "B":
            split[sid] = "test"
        else:
            by_cls[(s["cam"], s["cls"])].append(sid)
    if test_scenes is not None:                       # 직접 지정한 경우: 나머지에서 val만 뽑음
        rest = [sid for sid, v in split.items() if v is None]
        rng.shuffle(rest)
        n_val = round(len(rest) * val_ratio)
        for k, sid in enumerate(rest):
            split[sid] = "val" if k < n_val else "train"
    for key, ids in sorted(by_cls.items()):           # 폴더 · 클래스마다 따로 나눠야 test에 골고루 들어감
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * test_ratio)) if n >= 3 else 0
        n_val = max(1, round(n * val_ratio)) if n >= 6 else 0
        for k, sid in enumerate(ids):
            split[sid] = "test" if k < n_test else ("val" if k < n_test + n_val else "train")
    return split


def copy_pair(img, lbl, out_dir, sub, name, cmap=None):
    shutil.copy(img, os.path.join(out_dir, "images", sub, name + os.path.splitext(img)[1].lower()))
    dst = os.path.join(out_dir, "labels", sub, name + ".txt")
    if not cmap:
        shutil.copy(lbl, dst)
        return
    with open(lbl) as f, open(dst, "w") as g:          # 클래스 번호만 바꿔서 씀 (원본 라벨은 그대로)
        for line in f:
            v = line.split()
            if v:
                g.write(" ".join([str(cmap.get(int(v[0]), int(v[0])))] + v[1:]) + "\n")


def write_yaml(path, root, test_sub):
    text = f"path: {os.path.abspath(root)}\ntrain: images/train\nval: images/val\ntest: images/{test_sub}\nnames:\n"
    text += "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def build(args):
    out = args.out
    if os.path.exists(out):
        shutil.rmtree(out)                            # 예전 파일이 섞이지 않게 새로 만듦
    test_subs = ["test_aihub"] + [f"test_{os.path.basename(os.path.normpath(c))}" for c in args.cam]
    for sub in ["train", "val"] + test_subs:
        os.makedirs(os.path.join(out, "images", sub))
        os.makedirs(os.path.join(out, "labels", sub))
    rows = []

    # ---- AI Hub (이미 나눠진 dataset_v1 그대로) ----
    rng = random.Random(args.seed)
    for sp_in, sp_out in ([] if args.aihub in ("", "none") else (("train", "train"), ("val", "val"), ("test", "test_aihub"))):
        imgs = sorted(glob.glob(os.path.join(args.aihub, "images", sp_in, "*.jpg")))
        if sp_in == "train" and args.aihub_max and len(imgs) > args.aihub_max:
            imgs = sorted(rng.sample(imgs, args.aihub_max))
        for ip in imgs:
            stem = os.path.splitext(os.path.basename(ip))[0]
            lp = os.path.join(args.aihub, "labels", sp_in, stem + ".txt")
            if os.path.exists(lp):
                copy_pair(ip, lp, out, sp_out, stem)
                rows.append(("aihub", stem, sp_out))

    # ---- 우리 사진 (장면 단위로 나눔) ----
    cmap = parse_map(args.cam_map)
    scenes = collect_cam(args.cam, args.chunk, cmap)
    split = split_scenes(scenes, set(args.test_scenes) if args.test_scenes else None,
                         args.test_ratio, args.val_ratio, args.seed)
    for sid, s in sorted(scenes.items()):
        sp = split[sid]
        for ip, lp, name in s["items"]:
            if sp == "train":
                for k in range(max(1, args.repeat)):
                    copy_pair(ip, lp, out, "train", name if k == 0 else f"{name}_r{k}", cmap)
            elif sp == "val":
                copy_pair(ip, lp, out, "val", name, cmap)
            else:
                copy_pair(ip, lp, out, f"test_{s['cam']}", name, cmap)
            rows.append((sid, name, sp))

    # ---- 합성 사진 (14_compose.py) : train 에만 넣는다 ----
    for sd in args.synth:
        n_syn = 0
        tag = os.path.basename(os.path.normpath(sd))
        for lp in sorted(glob.glob(os.path.join(sd, "labels", "*.txt"))):
            stem = os.path.splitext(os.path.basename(lp))[0]
            ip = os.path.join(sd, "color", stem + ".jpg")
            if os.path.exists(ip):
                copy_pair(ip, lp, out, "train", f"{tag}_{stem}")
                rows.append((f"synth/{tag}", f"{tag}_{stem}", "train"))
                n_syn += 1
        print(f"[합성] {sd}: {n_syn}장 → train")

    write_yaml(os.path.join(out, "data.yaml"), out, test_subs[-1])
    for sub in test_subs:
        write_yaml(os.path.join(out, f"data_{sub}.yaml"), out, sub)
    with open(os.path.join(out, "split.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["source_or_scene", "name", "split"])
        w.writerows(rows)

    # ---- 요약 ----
    print("\n[우리 사진 장면 나누기]")
    for cam in sorted({s["cam"] for s in scenes.values()}):
        table = collections.defaultdict(collections.Counter)
        for sid, s in scenes.items():
            if s["cam"] == cam:
                table["empty(BG)" if s["cls"] is None else NAMES[s["cls"]]][split[sid]] += 1
        print(f"  {cam}: 클래스별 장면 수 (train / val / test)")
        for k in sorted(table):
            c = table[k]
            print(f"    {k:10s} {c['train']:3d} / {c['val']:3d} / {c['test']:3d}")
        tests = sorted(sid for sid, s in scenes.items() if s["cam"] == cam and split[sid] == "test")
        print(f"  {cam} 테스트 장면 (이 물체들은 따로 보관 · 다음 촬영에서도 테스트용으로만):")
        print("    " + " ".join(tests) if tests else "    (없음)")
    print("\n[이미지 수]")
    for sub in ["train", "val"] + test_subs:
        print(f"  {sub:22s} {len(os.listdir(os.path.join(out, 'images', sub))):5d}장")
    return test_subs


BY_CLASS = []


def evaluate(weights, out, test_subs, args, tag):
    from ultralytics import YOLO
    model = YOLO(weights)
    res = []
    for sub in test_subs:
        if not os.listdir(os.path.join(out, "images", sub)):
            continue
        kw = {"device": args.device} if args.device else {}
        m = model.val(data=os.path.join(out, f"data_{sub}.yaml"), split="test", imgsz=args.imgsz,
                      batch=args.batch, plots=False, verbose=False, workers=args.workers,
                      project=os.path.abspath(os.path.join("runs", "eval")), name=f"{tag}_{sub}", exist_ok=True, **kw)
        res.append((tag, sub, m.seg.map50, m.seg.mp, m.seg.mr))
        for i, c in enumerate(m.ap_class_index):              # 클래스별 점수
            BY_CLASS.append((tag, sub, NAMES[int(c)] if int(c) < len(NAMES) else c,
                             float(m.seg.ap50[i]), float(m.seg.p[i]), float(m.seg.r[i])))
    return res


def main():
    ap = argparse.ArgumentParser(description="AI Hub + 우리 사진 합쳐서 학습 · 채점")
    ap.add_argument("--aihub", default="dataset_v2")
    ap.add_argument("--cam", nargs="+", default=["cam_1125"])
    ap.add_argument("--out", default="dataset_mix")
    ap.add_argument("--test-scenes", nargs="*", default=None)
    ap.add_argument("--chunk", type=int, default=15)
    ap.add_argument("--cam-map", default="")
    ap.add_argument("--synth", nargs="*", default=[], help="[추가] 14_compose.py 합성 폴더 (train 에만 들어감)")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--aihub-max", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="best_aihub_v1.pt")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="mix_v1")
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    for p in ([] if args.aihub in ("", "none") else [args.aihub]) + args.cam + args.synth:
        if not os.path.isdir(p):
            print("폴더가 없어요:", p)
            return 1
    t0 = time.time()
    test_subs = build(args)
    print(f"데이터 만들기 {time.time() - t0:.0f}초 → {args.out}")
    if args.build_only:
        return 0

    from ultralytics import YOLO
    kw = {"device": args.device} if args.device else {}
    model = YOLO(args.model)
    model.train(data=os.path.join(args.out, "data.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                patience=max(5, args.epochs // 3), workers=args.workers, seed=args.seed,
                degrees=30, flipud=0.0, fliplr=0.5,          # 옆 사진이 섞여 있어서 위아래 뒤집기는 끔
                project=os.path.abspath("runs"), name=args.name, exist_ok=True, **kw)
    save_dir = str(model.trainer.save_dir)              # 학습 결과 폴더 (ultralytics가 정한 실제 위치)
    best = os.path.join(save_dir, "weights", "best.pt")

    print("\n채점 중...")
    results = evaluate(best, args.out, test_subs, args, args.name)
    if args.baseline and os.path.exists(args.baseline) and os.path.abspath(args.baseline) != os.path.abspath(best):
        results = evaluate(args.baseline, args.out, test_subs, args, "baseline") + results
    print(f"\n{'모델':12s} {'test':22s} {'mask mAP50':>10s} {'P':>6s} {'R':>6s}")
    for tag, sub, mp50, p, r in results:
        print(f"{tag:12s} {sub:22s} {mp50:10.3f} {p:6.3f} {r:6.3f}")
    with open(os.path.join(save_dir, "scores.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "test", "mask_mAP50", "P", "R"])
        w.writerows(results)
    print(f"\n[클래스별]  {'모델':10s} {'test':22s} {'클래스':6s} {'mAP50':>6s} {'P':>6s} {'R':>6s}")
    for tag, sub, name, ap50, p, r in BY_CLASS:
        print(f"           {tag:10s} {sub:22s} {name:6s} {ap50:6.3f} {p:6.3f} {r:6.3f}")
    with open(os.path.join(save_dir, "scores_by_class.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "test", "class", "mask_mAP50", "P", "R"])
        w.writerows(BY_CLASS)
    print(f"\n새 모델: {best}\n점수표: {os.path.join(save_dir, 'scores.csv')}  |  총 {(time.time() - t0) / 60:.0f}분")
    return 0


if __name__ == "__main__":
    sys.exit(main())