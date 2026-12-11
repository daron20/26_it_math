"""8단계 · copy-paste 합성 (오프라인): 라벨이 있는 '물체 1개' 사진을 오려서 검은 트레이 위에 새 장면으로 만든다.

왜: 끝끼리 맞닿은 병·캔은 모델이 하나로 보고(013~015 장면), 가려져 둘로 보이는 물체는 둘로 센다.
    붙은 물체를 '따로' 가르치는 사진과, 가려져 조각난 물체를 '하나'로 가르치는 사진을 이 스크립트로 만든다.

만드는 장면 3가지 (--mix 로 비율 조절, 기본 touch 0.45 / occlude 0.35 / apart 0.20)
  touch   서로 다른 물체를 맞닿게 붙임 (끝끼리 일렬 · 나란히 · 아무 방향). 라벨 = 물체마다 따로
  occlude 한 물체의 가운데를 다른 물체로 가려서 눈에 보이는 부분이 두 조각이 되게 함.
          라벨 = 가려진 물체는 '보이는 두 조각을 얇은 다리(3px)로 이어 폴리곤 1개', 가린 물체는 따로
  apart   떨어져 있는 물체 1~3개 (붙이기를 배우다가 "떨어져 있으면 그냥 따로"를 잊지 않게)

실행 순서 (눈으로 확인하는 순서가 중요해요. 라벨이 틀리면 학습이 조용히 망가져요):
  1) python 06_train_mix.py --cam cam_1125 ... --build-only           # dataset_mix/split.csv 가 만들어짐 (장면 나누기)
  2) python 14_compose.py --cam cam_1125 --split-csv dataset_mix/split.csv --n 30 --preview 30 --out synth_try
     → synth_try\\preview\\ 그림을 열어 라벨이 맞는지 본다 (초록 윤곽 = 정답 폴리곤)
  3) python 14_compose.py --cam cam_1125 --split-csv dataset_mix/split.csv --n 1500 --out synth_cp --preview 40
  4) python 06_train_mix.py ... --synth synth_cp                       # 합성 사진은 train에만 들어감

옵션:
  --cam 폴더...        물체를 오려 올 사진 폴더 (color/ 와 labels/ 가 있는 곳). 라벨이 '한 줄(물체 1개)'인 사진만 씀
  --cam-map 4:5        06_train_mix.py 와 같은 뜻 (클래스 번호 바꿔 읽기). 폴더마다 다르게: --cam-map cam_1125=4:5  (cam_1209_crop 은 그대로)
                       한 번 합성할 때 물체와 배경은 항상 '같은 폴더'에서만 가져온다 (카메라 높이가 달라 크기가 안 맞는 걸 막기 위해)
  --cam-weights cam_1209_crop=3,cam_1125=1   폴더별로 얼마나 자주 쓸지 (안 주면 사진 수에 비례)
  --split-csv 파일      06이 만든 split.csv. train 으로 나뉜 사진만 씀 → val/test 물체가 합성에 섞이지 않는다 (꼭 권장)
  --exclude 폴더/장면   쓰지 않을 장면 (예: cam_1209/A_s120). 여러 개 가능
  --bg 폴더/파일...     배경으로 쓸 빈 트레이 사진. 안 주면 '빈 라벨 사진'(BG) → 그래도 없으면 물체를 지워서 만든 배경
  --n 1500             만들 장수      --seed 0      --out synth_cp
  --mix touch=0.45,occlude=0.35,apart=0.2
  --scale 0.9,1.1      물체 크기 흔들기 (같은 카메라 높이의 사진끼리 합성할 때)
  --classes 0,1,2      이 클래스 번호만 오려 씀 (cam-map 적용 후 번호)
  --aihub dataset_v2   [추가] AI Hub 의 '물체 1개' 사진(train 만)도 오려서 우리 검은 트레이 위에 붙임. 크기는 우리 사진의 같은 클래스 크기에 맞춰 줄이고 늘림.
                       AI Hub other(4)는 기본으로 뺌(--classes 에 4 를 넣으면 포함). 노트북에 AI Hub 가 없으면 데스크톱에서 실행
  --aihub-per-class 150  클래스마다 읽어 올 AI Hub 물체 수      --aihub-ratio 0.5  물체를 고를 때 AI Hub 에서 가져올 확률
  --preview 30         앞 30장은 정답 윤곽을 그린 그림을 preview/ 에 저장

결과:  out/color/CP_s00001_L0_01.jpg · out/labels/CP_s00001_L0_01.txt · out/synth_log.csv · out/preview/
주의:  B 그룹(평가용 물체, 파일 이름이 B_ 로 시작) 사진은 절대 쓰지 않는다.
"""
import argparse
import csv
import glob
import math
import os
import sys

import cv2
import numpy as np

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]
COLORS = [(66, 135, 245), (60, 200, 90), (240, 160, 40), (200, 70, 200), (40, 200, 220), (230, 80, 80)]
BRIDGE_PX = 3                        # 가려져 둘로 보이는 조각을 잇는 다리 굵기
MIN_PIECE_PX = 200                   # 이보다 작은 조각은 버림


# ──────────────────────────────────────────────
# 입출력
# ──────────────────────────────────────────────
def imread(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, img, params=()):
    ext = os.path.splitext(path)[1]
    cv2.imencode(ext, img, list(params))[1].tofile(path)


def image_size(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        img = imread(path)
        return (img.shape[1], img.shape[0]) if img is not None else None


def parse_map(text):
    out = {}
    for part in (text or "").replace(" ", "").split(","):
        if part:
            a, b = part.split(":")
            out[int(a)] = int(b)
    return out


def parse_cam_maps(entries):
    """['4:5'] -> 모든 폴더에 적용 / ['cam_1125=4:5'] -> 그 폴더만. 돌려주는 것: (전체 적용 맵, {폴더이름: 맵})"""
    glob_map, per = {}, {}
    for e in entries or []:
        if "=" in e:
            k, v = e.split("=", 1)
            per[k.strip()] = parse_map(v)
        else:
            glob_map.update(parse_map(e))
    return glob_map, per


def scene_of(stem):
    p = stem.split("_")
    return f"{p[0]}_{p[1]}" if len(p) >= 2 else stem


def read_label_lines(path):
    """YOLO-seg 라벨 → [(클래스, 정규화 폴리곤 Nx2)]"""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            v = line.split()
            if len(v) >= 7:
                xy = np.array(v[1:], dtype=float)
                if len(xy) % 2 == 0:
                    out.append((int(v[0]), xy.reshape(-1, 2)))
    return out


# ──────────────────────────────────────────────
# 물체 라이브러리 (단일 물체 사진)
# ──────────────────────────────────────────────
class Item:
    def __init__(self, img, cls, poly_n, size, name, scene, cam=""):
        self.img, self.cls, self.poly_n, self.size, self.name, self.scene, self.cam = img, cls, poly_n, size, name, scene, cam
        w, h = size
        pts = (poly_n * [w, h]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        self.elong = max(rw, rh) / max(1.0, min(rw, rh))
        self.long_px = max(rw, rh)
        self.ref_frac = None          # AI Hub 물체만: 배경 폭 대비 목표 긴 변 비율 (우리 사진의 같은 클래스 중앙값)
        self.aihub = False


def build_library(cam_dirs, cmaps, allowed, excluded, classes):
    items, bgs, skipped = [], {}, {"multi": 0, "B": 0, "split": 0, "excluded": 0}
    glob_map, per_map = cmaps
    for cd in cam_dirs:
        cam = os.path.basename(os.path.normpath(cd))
        cmap = per_map.get(cam, glob_map)
        bgs.setdefault(cam, [])
        for lp in sorted(glob.glob(os.path.join(cd, "labels", "*.txt"))):
            stem = os.path.splitext(os.path.basename(lp))[0]
            ip = os.path.join(cd, "color", stem + ".jpg")
            if not os.path.exists(ip):
                continue
            name, scene = f"{cam}_{stem}", f"{cam}/{scene_of(stem)}"
            if stem.startswith("B_"):
                skipped["B"] += 1
                continue
            if allowed is not None and name not in allowed:
                skipped["split"] += 1
                continue
            if scene in excluded:
                skipped["excluded"] += 1
                continue
            objs = read_label_lines(lp)
            if not objs:
                if os.path.getsize(lp) == 0:
                    bgs[cam].append(ip)                              # 빈 라벨 = 빈 트레이 사진
                continue
            if len(objs) != 1:
                skipped["multi"] += 1
                continue
            cls, poly = objs[0]
            cls = cmap.get(cls, cls)
            if classes and cls not in classes:
                continue
            size = image_size(ip)
            if size:
                items.append(Item(ip, cls, poly, size, name, scene, cam))
    return items, bgs, skipped


def build_aihub_items(aihub_dir, per_class, classes, rng, own_items):
    """AI Hub 단일 물체 사진(train 만)을 오려 쓸 재료로 읽는다.
    크기: AI Hub 는 카메라 거리가 달라서 사진 그대로 붙이면 크기가 안 맞는다.
    → 우리 사진에서 같은 클래스의 '긴 변 / 사진 폭' 중앙값에 맞춰 크기를 정한다."""
    fr = {}
    for it in own_items:
        fr.setdefault(it.cls, []).append(it.long_px / it.size[0])
    allf = [v for vs in fr.values() for v in vs]
    if not allf:
        return [], {}
    glob_med = float(np.median(allf))
    med = {c: float(np.median(v)) for c, v in fr.items()}
    cand = {}
    lps = sorted(glob.glob(os.path.join(aihub_dir, "labels", "train", "*.txt")))
    skipped = {"multi": 0, "tiny": 0, "noimg": 0}
    order = rng.permutation(len(lps))
    for i in order:
        lp = lps[int(i)]
        stem = os.path.splitext(os.path.basename(lp))[0]
        objs = read_label_lines(lp)
        if len(objs) != 1:
            skipped["multi"] += 1
            continue
        cls, poly = objs[0]
        if classes and cls not in classes:
            continue
        if not classes and cls == 4:                                 # AI Hub other 는 종이·스티로폼·비닐이 섞여 있어서 기본으로는 뺌
            continue
        if len(cand.get(cls, [])) >= per_class:
            continue
        ip = os.path.join(aihub_dir, "images", "train", stem + ".jpg")
        if not os.path.exists(ip):
            skipped["noimg"] += 1
            continue
        size = image_size(ip)
        if not size:
            skipped["noimg"] += 1
            continue
        area = abs(cv2.contourArea((poly * [size[0], size[1]]).astype(np.float32)))
        if area < 0.01 * size[0] * size[1]:                          # 사진에서 너무 작게 찍힌 물체는 오려도 해상도가 모자람
            skipped["tiny"] += 1
            continue
        it = Item(ip, cls, poly, size, f"aihub_{stem}", f"aihub/{stem}", "aihub")
        it.aihub = True
        it.ref_frac = med.get(cls, glob_med)
        cand.setdefault(cls, []).append(it)
    return [it for v in cand.values() for it in v], skipped


# ──────────────────────────────────────────────
# 오려 붙이기 도구
# ──────────────────────────────────────────────
class Obj:
    """오려 낸 물체 (사각 조각 img + 마스크 mask) 와 놓인 위치(x0, y0)"""

    def __init__(self, img, mask, cls, src):
        self.img, self.mask, self.cls, self.src = img, mask, cls, src
        self.x0 = self.y0 = 0
        self.alpha = 1.0          # [v2] 반투명(비닐) 붙이기용
        self.rule = None          # [v2] (최소 보임비율, 최대 보임비율, 최소 조각수, 최대 조각수)
        self.lmap = None          # [v2] 컵+홀더 한 덩어리: 부분 번호 맵 (1..k), parts = [클래스,...]
        self.parts = None

    @property
    def h(self):
        return self.mask.shape[0]

    @property
    def w(self):
        return self.mask.shape[1]


def load_cutout(item, bg_w, rng, scale_rng, margin=6):
    img = imread(item.img)
    h, w = img.shape[:2]
    poly = (item.poly_n * [w, h]).astype(np.int32)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [poly], 1)
    ys, xs = np.nonzero(m)
    x0, x1 = max(0, xs.min() - margin), min(w, xs.max() + 1 + margin)
    y0, y1 = max(0, ys.min() - margin), min(h, ys.max() + 1 + margin)
    img, m = img[y0:y1, x0:x1].copy(), m[y0:y1, x0:x1].copy()
    if item.ref_frac is not None:                                    # AI Hub: 우리 사진의 같은 클래스 크기에 맞춤
        s = (item.ref_frac * bg_w / max(1.0, item.long_px)) * rng.uniform(*scale_rng) * rng.uniform(0.85, 1.15)
        s = min(s, 0.7 * bg_w / max(1.0, (x1 - x0), (y1 - y0)))     # 화면보다 커지지 않게
    else:
        s = (bg_w / w) * rng.uniform(*scale_rng)
    if abs(s - 1) > 0.01:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        m = (cv2.resize(m * 255, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
    if rng.random() < 0.5:                                           # 좌우 뒤집기
        img, m = np.ascontiguousarray(img[:, ::-1]), np.ascontiguousarray(m[:, ::-1])
    a, b = rng.uniform(0.88, 1.12), rng.uniform(-12, 12)             # 밝기 · 대비 살짝
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return Obj(img, m.astype(bool), item.cls, item.name)


def rotated(obj, angle_deg):
    h, w = obj.mask.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c) + 2, int(h * c + w * s) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    img = cv2.warpAffine(obj.img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(obj.mask.astype(np.uint8) * 255, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0) > 127
    out = Obj(img, m, obj.cls, obj.src)
    out.alpha, out.parts = obj.alpha, obj.parts
    if obj.lmap is not None:
        out.lmap = cv2.warpAffine(obj.lmap, M, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)
        out.mask = out.lmap > 0
    return out


class PairItem:
    """[v2] 한 사진에 물체가 여러 부분(컵+홀더 등)으로 라벨된 것을 한 덩어리로 오려 쓰는 재료"""

    def __init__(self, img, parts, size, name):
        self.img, self.parts, self.size, self.name = img, parts, size, name      # parts = [(클래스, 정규화 폴리곤)]


def load_pair_cutout(pair, bg_w, rng, scale_rng, margin=6):
    img = imread(pair.img)
    h, w = img.shape[:2]
    lm = np.zeros((h, w), np.uint8)
    for k, (c, poly) in enumerate(pair.parts, 1):
        cv2.fillPoly(lm, [(poly * [w, h]).astype(np.int32)], k)
    ys, xs = np.nonzero(lm)
    x0, x1 = max(0, xs.min() - margin), min(w, xs.max() + 1 + margin)
    y0, y1 = max(0, ys.min() - margin), min(h, ys.max() + 1 + margin)
    img, lm = img[y0:y1, x0:x1].copy(), lm[y0:y1, x0:x1].copy()
    s = (bg_w / w) * rng.uniform(*scale_rng)
    if abs(s - 1) > 0.01:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        lm = cv2.resize(lm, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    if rng.random() < 0.5:
        img, lm = np.ascontiguousarray(img[:, ::-1]), np.ascontiguousarray(lm[:, ::-1])
    a, b = rng.uniform(0.88, 1.12), rng.uniform(-12, 12)
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    o = Obj(img, lm > 0, pair.parts[0][0], pair.name)
    o.lmap, o.parts = lm, [c for c, _ in pair.parts]
    return o


def axis_info(mask):
    """마스크의 중심(x, y), 긴 축 방향 벡터, 짧은 축 방향 벡터, 긴 축 길이, 짧은 축 폭"""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    if len(pts) < 5:
        return c, np.array([1.0, 0.0]), np.array([0.0, 1.0]), 1.0, 1.0
    _, vec = np.linalg.eigh(np.cov((pts - c).T))
    major, minor = vec[:, 1], vec[:, 0]
    pm, pn = (pts - c) @ major, (pts - c) @ minor
    return c, major, minor, float(pm.max() - pm.min()), float(pn.max() - pn.min())


def angle_of(v):
    return math.atan2(v[1], v[0])


def axis_diff(a, b):
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def aligned_to(obj, target_angle):
    """obj의 긴 축이 target_angle(라디안, 방향 무시)과 나란하도록 돌린다. 회전 방향을 몰라도 되게 양쪽을 다 해 보고 고른다."""
    cur = angle_of(axis_info(obj.mask)[1])
    delta = math.degrees(target_angle - cur)
    best = None
    for sgn in (1, -1):
        cand = rotated(obj, sgn * delta)
        d = axis_diff(angle_of(axis_info(cand.mask)[1]), target_angle)
        if best is None or d < best[0]:
            best = (d, cand)
    return best[1]


def centroid_local(obj):
    ys, xs = np.nonzero(obj.mask)
    return xs.mean(), ys.mean()


def put_centroid(obj, cx, cy):
    lx, ly = centroid_local(obj)
    obj.x0, obj.y0 = int(round(cx - lx)), int(round(cy - ly))


def inside(obj, W, H, pad=6):
    return obj.x0 >= pad and obj.y0 >= pad and obj.x0 + obj.w <= W - pad and obj.y0 + obj.h <= H - pad


def inter_count(a, b):
    x0, y0 = max(a.x0, b.x0), max(a.y0, b.y0)
    x1, y1 = min(a.x0 + a.w, b.x0 + b.w), min(a.y0 + a.h, b.y0 + b.h)
    if x1 <= x0 or y1 <= y0:
        return 0
    ma = a.mask[y0 - a.y0:y1 - a.y0, x0 - a.x0:x1 - a.x0]
    mb = b.mask[y0 - b.y0:y1 - b.y0, x0 - b.x0:x1 - b.x0]
    return int((ma & mb).sum())


def full_mask(obj, W, H):
    out = np.zeros((H, W), bool)
    x0, y0 = max(obj.x0, 0), max(obj.y0, 0)
    x1, y1 = min(obj.x0 + obj.w, W), min(obj.y0 + obj.h, H)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = obj.mask[y0 - obj.y0:y1 - obj.y0, x0 - obj.x0:x1 - obj.x0]
    return out


def slide_until_contact(moving, fixed, start, direction, rng, step=4, max_steps=400):
    """moving 의 중심을 start 에서 direction 으로 밀어서 fixed 와 막 닿는 곳에 둔다. 성공하면 True.
    (닿는 곳에서 -2~+3 px 흔들어 '살짝 겹침 ~ 살짝 뜸'도 만든다)"""
    sx, sy = start
    ux, uy = direction

    def at(t):
        put_centroid(moving, sx + ux * t, sy + uy * t)
        return inter_count(moving, fixed)

    t = 0
    while at(t) > 0:
        t += step
        if t > step * max_steps:
            return False
    for _ in range(step):                                        # 1px 단위로 되돌아와서 정확한 접점 찾기
        if t - 1 >= 0 and at(t - 1) == 0:
            t -= 1
    t = max(0, t + int(rng.choice([-2, -1, 0, 0, 1, 2, 3])))
    at(t)
    return True


def render(bg, objs):
    """배경 위에 순서대로 붙임 (가장자리는 살짝 번지게)"""
    out = bg.astype(np.float32).copy()
    H, W = bg.shape[:2]
    for o in objs:
        x0, y0 = max(o.x0, 0), max(o.y0, 0)
        x1, y1 = min(o.x0 + o.w, W), min(o.y0 + o.h, H)
        if x1 <= x0 or y1 <= y0:
            continue
        sl = (slice(y0 - o.y0, y1 - o.y0), slice(x0 - o.x0, x1 - o.x0))
        m = cv2.erode(o.mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        a = np.clip(cv2.GaussianBlur(m, (0, 0), 1.0), 0, 1)[sl][..., None] * float(getattr(o, "alpha", 1.0))
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + o.img[sl].astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def visible_masks(objs, W, H):
    """뒤에 붙인 물체가 앞 물체를 가린다 → 보이는 부분만 남긴 마스크"""
    fulls = [full_mask(o, W, H) for o in objs]
    vis = []
    for i, f in enumerate(fulls):
        v = f.copy()
        for g in fulls[i + 1:]:
            v &= ~g
        vis.append(v)
    return fulls, vis


# ──────────────────────────────────────────────
# 마스크 → 라벨 폴리곤 (조각이 여러 개면 얇은 다리로 이어 1개로)
# ──────────────────────────────────────────────
def mask_to_label(mask, eps=0.0015):
    """돌려주는 것: (폴리곤 Nx2 | None, 살린 조각 수, 살린 조각 합친 마스크)"""
    m = mask.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_PIECE_PX]
    if not keep:
        return None, 0, None
    out = np.zeros_like(m)
    for i in keep:
        out[lab == i] = 1
    kept = out.astype(bool)
    if len(keep) > 1:
        pts = {}
        for i in keep:
            cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cs, key=cv2.contourArea).reshape(-1, 2)
            pts[i] = c[::max(1, len(c) // 300)]
        done = {max(keep, key=lambda i: stats[i, cv2.CC_STAT_AREA])}
        todo = set(keep) - done
        while todo:
            best = None
            for a in done:
                for b in todo:
                    d = ((pts[a][:, None, :] - pts[b][None, :, :]) ** 2).sum(-1)
                    ia, ib = np.unravel_index(d.argmin(), d.shape)
                    if best is None or d[ia, ib] < best[0]:
                        best = (d[ia, ib], b, pts[a][ia], pts[b][ib])
            _, b, p, q = best
            cv2.line(out, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), 1, thickness=BRIDGE_PX)
            done.add(b)
            todo.discard(b)
    cs, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None, 0, None
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True).reshape(-1, 2)
    return (c.astype(float) if len(c) >= 3 else None), len(keep), kept


def poly_ok(poly, kept, W, H, min_iou=0.93):
    """폴리곤을 다시 칠했을 때 의도한 마스크와 거의 같은지 확인 (다리 때문에 늘어난 만큼은 허용)"""
    r = np.zeros((H, W), np.uint8)
    cv2.fillPoly(r, [np.round(poly).astype(np.int32)], 1)
    r = r.astype(bool)
    inter = (r & kept).sum()
    union = (r | kept).sum()
    return union > 0 and inter / union >= min_iou


def label_text(cls, poly, W, H):
    xy = np.clip(poly / [W, H], 0, 1)
    return f"{cls} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in xy)


# ──────────────────────────────────────────────
# 장면 만들기
# ──────────────────────────────────────────────
class Composer:
    def __init__(self, items, bgs, rng, scale_rng, aihub_ratio=0.0, pairs=None, cls_w=None):
        self.items, self.rng, self.scale_rng = items, rng, scale_rng
        self.pairs = pairs or []          # [v2] 컵+홀더 한 덩어리 재료
        self.cls_w = cls_w or {}
        self.own = [it for it in items if not it.aihub]
        self.aihub_ratio = aihub_ratio
        self.by_cls = {}
        for it in items:
            self.by_cls.setdefault(it.cls, []).append(it)
        self.bgs = bgs
        self._bg_cache = {}

    def pick(self, exclude_src=(), want_elong=False, avoid_cls=None, only_cls=None, not_cls=None):
        for _ in range(30):
            if only_cls is not None:
                if only_cls not in self.by_cls:
                    return None
                cls = only_cls
            else:
                ks = sorted(self.by_cls)
                if not_cls is not None:
                    ks = [k for k in ks if k != not_cls] or ks
                pw = np.array([self.cls_w.get(k, 1.0) for k in ks], float)
                cls = ks[int(self.rng.choice(len(ks), p=pw / pw.sum()))]   # 클래스를 골고루 (--cls-weights 로 가중)
            if avoid_cls is not None and cls == avoid_cls and len(self.by_cls) > 1:
                continue
            pool = self.by_cls[cls]
            own = [p for p in pool if not p.aihub]
            ext = [p for p in pool if p.aihub]
            if own and ext:                                          # 우리 사진 / AI Hub 를 비율대로
                pool = ext if self.rng.random() < self.aihub_ratio else own
            if want_elong:
                el = [p for p in pool if p.elong >= 2.0]
                pool = el or pool
            it = pool[int(self.rng.integers(len(pool)))]
            if it.name not in exclude_src:
                return it
        return it

    def background(self):
        if self.bgs:
            path = self.bgs[int(self.rng.integers(len(self.bgs)))]
            if path not in self._bg_cache:
                if len(self._bg_cache) > 12:
                    self._bg_cache.clear()
                self._bg_cache[path] = imread(path)
            return self._bg_cache[path].copy()
        # 빈 트레이 사진이 없으면: 물체 사진에서 물체를 지워서 배경으로 씀
        it = self.own[int(self.rng.integers(len(self.own)))]
        if it.name not in self._bg_cache:
            if len(self._bg_cache) > 12:
                self._bg_cache.clear()
            img = imread(it.img)
            h, w = img.shape[:2]
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [(it.poly_n * [w, h]).astype(np.int32)], 255)
            m = cv2.dilate(m, np.ones((15, 15), np.uint8))
            self._bg_cache[it.name] = cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)
        return self._bg_cache[it.name].copy()

    def cutout(self, item, bg_w, angle=None):
        o = load_cutout(item, bg_w, self.rng, self.scale_rng)
        return rotated(o, self.rng.uniform(0, 360) if angle is None else angle)

    # ---- touch ----
    def attach(self, anchor, W, H, only_cls=None):
        """anchor 물체에 맞닿게 새 물체를 붙여서 돌려준다 (실패하면 None)"""
        rng = self.rng
        item = self.pick(want_elong=rng.random() < 0.6, only_cls=only_cls)
        if item is None:
            return None
        b = self.cutout(item, W)
        ac, amaj, amin, aL, aW = axis_info(anchor.mask)
        ac = ac + [anchor.x0, anchor.y0]                              # 마스크 안 좌표 → 화면 좌표
        kind = rng.choice(["end", "side", "free"], p=[0.45, 0.25, 0.30])
        if kind in ("end", "side") and axis_info(b.mask)[3] / max(1.0, axis_info(b.mask)[4]) > 1.3:
            b = aligned_to(b, angle_of(amaj) + (rng.uniform(-0.12, 0.12)))
        if kind == "end":
            u = amaj * rng.choice([-1, 1])
            lateral = amin * rng.uniform(-0.12, 0.12) * aW
        elif kind == "side":
            u = amin * rng.choice([-1, 1])
            lateral = amaj * rng.uniform(-0.25, 0.25) * aL
        else:
            th = rng.uniform(0, 2 * math.pi)
            u = np.array([math.cos(th), math.sin(th)])
            lateral = np.array([0.0, 0.0])
        start = ac + lateral
        if not slide_until_contact(b, anchor, start, u, rng):
            return None
        return b

    def make_touch(self, W, H):
        rng = self.rng
        n = int(rng.choice([2, 2, 2, 3]))
        a = self.cutout(self.pick(want_elong=rng.random() < 0.6), W)
        put_centroid(a, W * rng.uniform(0.35, 0.65), H * rng.uniform(0.35, 0.65))
        objs = [a]
        for _ in range(n - 1):
            anchor = objs[-1] if rng.random() < 0.7 else objs[int(rng.integers(len(objs)))]
            b = self.attach(anchor, W, H)
            if b is None:
                return None
            objs.append(b)
        if not all(inside(o, W, H) for o in objs):
            return None
        return objs

    # ---- occlude ----
    def make_occlude(self, W, H, cls_t=None, cls_o=None):
        rng = self.rng
        it = self.pick(want_elong=True, only_cls=cls_t)
        if it is None:
            return None
        t = self.cutout(it, W)
        c0 = np.array([W * rng.uniform(0.35, 0.65), H * rng.uniform(0.35, 0.65)])
        put_centroid(t, *c0)
        tc, tmaj, tmin, tL, tW = axis_info(t.mask)
        tc = tc + [t.x0, t.y0]
        # 가리는 물체는 대부분 다른 클래스 (같은 클래스끼리 가로지르면 '두 물체'와 구분이 안 돼서 20%만)
        io = self.pick(exclude_src=(t.src,), want_elong=rng.random() < 0.5,
                       avoid_cls=t.cls if rng.random() < 0.8 else None, only_cls=cls_o)
        if io is None:
            return None
        o = self.cutout(io, W)
        if axis_info(o.mask)[3] / max(1.0, axis_info(o.mask)[4]) > 1.3:
            o = aligned_to(o, angle_of(tmin) + rng.uniform(-0.6, 0.6))      # 가리는 물체는 대체로 가로질러 놓임
        oc, _, _, oL, oW = axis_info(o.mask)
        pos = tc + tmaj * rng.uniform(-0.2, 0.2) * tL + tmin * rng.uniform(-0.1, 0.1) * tW
        put_centroid(o, *pos)
        if not (inside(t, W, H) and inside(o, W, H)):
            return None
        return [t, o]

    # ---- [v2] 물체 3개가 서로 겹침 ----
    def make_occlude3(self, W, H):
        rng = self.rng
        it = self.pick(want_elong=True)
        if it is None:
            return None
        t = self.cutout(it, W)
        put_centroid(t, W * rng.uniform(0.35, 0.65), H * rng.uniform(0.35, 0.65))
        tc, tmaj, tmin, tL, tW = axis_info(t.mask)
        tc = tc + [t.x0, t.y0]

        def occluder(avoid=True):
            ii = self.pick(exclude_src=(t.src,), want_elong=rng.random() < 0.5, avoid_cls=t.cls if (avoid and rng.random() < 0.8) else None)
            o = self.cutout(ii, W)
            if axis_info(o.mask)[3] / max(1.0, axis_info(o.mask)[4]) > 1.3:
                o = aligned_to(o, angle_of(tmin) + rng.uniform(-0.6, 0.6))
            return o

        o1, o2 = occluder(), occluder()
        if rng.random() < 0.5:        # A: 한 물체를 두 군데에서 가림 (양쪽 / 가운데 → 보이는 조각 2~3개)
            put_centroid(o1, *(tc - tmaj * rng.uniform(0.12, 0.3) * tL + tmin * rng.uniform(-0.1, 0.1) * tW))
            put_centroid(o2, *(tc + tmaj * rng.uniform(0.12, 0.3) * tL + tmin * rng.uniform(-0.1, 0.1) * tW))
            if inter_count(o1, t) < 200 or inter_count(o2, t) < 200:
                return None
            t.rule, o1.rule = (0.30, 0.85, 2, 9), (0.80, 1.01, 1, 1)
        else:                         # B: 가운데를 o1 이 가리고, 그 o1 의 한쪽을 o2 가 다시 걸쳐서 가림 (t < o1 < o2)
            put_centroid(o1, *(tc + tmaj * rng.uniform(-0.2, 0.2) * tL + tmin * rng.uniform(-0.1, 0.1) * tW))
            oc, omaj, omin, oL, oW = axis_info(o1.mask)
            oc = oc + [o1.x0, o1.y0]
            th = rng.uniform(0, 2 * math.pi)
            put_centroid(o2, *(oc + np.array([math.cos(th), math.sin(th)]) * rng.uniform(0.3, 0.55) * (oL + axis_info(o2.mask)[3]) / 2))
            if inter_count(o1, t) < 200 or inter_count(o2, o1) < 200:
                return None
            t.rule, o1.rule = (0.35, 0.90, 2, 9), (0.55, 0.97, 1, 1)
        if not all(inside(o, W, H) for o in (t, o1, o2)):
            return None
        return [t, o1, o2]

    # ---- [v2] 비닐이 다른 물체를 반투명하게 덮음 ----
    def make_vinyl_over(self, W, H):
        rng = self.rng
        li, vi = self.pick(want_elong=rng.random() < 0.5, not_cls=5), self.pick(only_cls=5)
        if li is None or vi is None or li.cls == 5:
            return None
        low, v = self.cutout(li, W), self.cutout(vi, W)
        put_centroid(low, W * rng.uniform(0.35, 0.65), H * rng.uniform(0.35, 0.65))
        lc = np.array(centroid_local(low)) + [low.x0, low.y0]
        ext = lambda o: math.sqrt(float(o.mask.sum()))
        for _ in range(30):
            th = rng.uniform(0, 2 * math.pi)
            put_centroid(v, *(lc + np.array([math.cos(th), math.sin(th)]) * rng.uniform(0.15, 0.7) * (ext(low) + ext(v)) / 2))
            cov = inter_count(v, low) / max(1, int(low.mask.sum()))
            if 0.25 <= cov <= 0.65:
                break
        else:
            return None
        v.alpha = float(rng.uniform(0.7, 0.9))
        low.rule, v.rule = (0.35, 0.90, 1, 3), (0.97, 1.01, 1, 1)
        if not (inside(low, W, H) and inside(v, W, H)):
            return None
        return [low, v]

    # ---- [v2] 비닐 위에 물체가 올려져 있음 ----
    def make_vinyl_under(self, W, H):
        rng = self.rng
        vi, oi = self.pick(only_cls=5), self.pick(want_elong=rng.random() < 0.5, not_cls=5)
        if vi is None or oi is None or oi.cls == 5:
            return None
        v, o = self.cutout(vi, W), self.cutout(oi, W)
        put_centroid(v, W * rng.uniform(0.35, 0.65), H * rng.uniform(0.35, 0.65))
        ys, xs = np.nonzero(v.mask)
        for _ in range(40):
            k = int(rng.integers(len(xs)))
            put_centroid(o, xs[k] + v.x0, ys[k] + v.y0)
            ov = inter_count(o, v)
            if ov / max(1, int(o.mask.sum())) >= 0.6 and 0.08 <= ov / max(1, int(v.mask.sum())) <= 0.5:
                break
        else:
            return None
        v.rule = (0.50, 0.95, 1, 3)
        if not (inside(v, W, H) and inside(o, W, H)):
            return None
        return [v, o]

    # ---- [v2] 유리병 ↔ 페트병을 가깝게 · 겹치게 ----
    def make_glass_pet(self, W, H):
        rng = self.rng
        if 0 not in self.by_cls or 2 not in self.by_cls:
            return None
        a_cls, b_cls = (2, 0) if rng.random() < 0.5 else (0, 2)
        if rng.random() < 0.5:                      # 맞닿게
            ai = self.pick(only_cls=a_cls, want_elong=True)
            a = self.cutout(ai, W)
            put_centroid(a, W * rng.uniform(0.35, 0.65), H * rng.uniform(0.35, 0.65))
            b = self.attach(a, W, H, only_cls=b_cls)
            if b is None:
                return None
            objs = [a, b]
        else:                                       # 한쪽이 다른 쪽을 가림
            objs = self.make_occlude(W, H, cls_t=a_cls, cls_o=b_cls)
            if not objs:
                return None
            objs[0].rule = (0.40, 0.90, 2, 9)
        if rng.random() < 0.3:
            ex = self.attach(objs[-1], W, H)
            if ex is not None:
                objs.append(ex)
        if not all(inside(o, W, H) for o in objs):
            return None
        return objs

    # ---- [v2] 컵 + 컵홀더 (라벨은 둘로 나눔) ----
    def make_cupholder(self, W, H):
        rng = self.rng
        if not self.pairs:
            return None
        pr = self.pairs[int(rng.integers(len(self.pairs)))]
        o = rotated(load_pair_cutout(pr, W, rng, self.scale_rng), rng.uniform(0, 360))
        put_centroid(o, W * rng.uniform(0.3, 0.7), H * rng.uniform(0.3, 0.7))
        if not inside(o, W, H):
            return None
        objs = [o]
        if rng.random() < 0.35:
            for _try in range(25):
                e = self.cutout(self.pick(), W)
                put_centroid(e, W * rng.uniform(0.15, 0.85), H * rng.uniform(0.15, 0.85))
                if not inside(e, W, H):
                    continue
                grown = Obj(e.img, cv2.dilate(e.mask.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool), e.cls, e.src)
                grown.x0, grown.y0 = e.x0, e.y0
                if inter_count(grown, o) == 0:
                    objs.append(e)
                    break
        return objs

    # ---- apart ----
    def make_apart(self, W, H):
        rng = self.rng
        n = int(rng.choice([1, 2, 2, 3]))
        objs = []
        for _ in range(n):
            for _try in range(25):
                o = self.cutout(self.pick(), W)
                put_centroid(o, W * rng.uniform(0.15, 0.85), H * rng.uniform(0.15, 0.85))
                if not inside(o, W, H):
                    continue
                grown = Obj(o.img, cv2.dilate(o.mask.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool), o.cls, o.src)
                grown.x0, grown.y0 = o.x0, o.y0
                if all(inter_count(grown, p) == 0 for p in objs):
                    objs.append(o)
                    break
            else:
                return None
        return objs


def finalize(mode, objs, bg, W, H):
    """장면 이미지와 라벨을 만든다. 조건이 안 맞으면 None
    [v2] 물체마다 o.rule=(최소 보임비율, 최대 보임비율, 최소 조각수, 최대 조각수) 를 줄 수 있다. 없으면 기본(거의 다 보임, 1조각).
         o.lmap 이 있는 물체(컵+홀더)는 부분마다 따로 라벨을 만든다."""
    fulls, vis = visible_masks(objs, W, H)
    lines, info = [], []
    for i, (o, f, v) in enumerate(zip(objs, fulls, vis)):
        rule = o.rule
        if rule is None and mode == "occlude" and i == 0:
            rule = (0.40, 0.90, 2, 99)
        if rule is None:
            rule = (0.93, 1.01, 1, 1)
        lo, hi, pmin, pmax = rule
        if o.lmap is not None:
            for k, c in enumerate(o.parts, 1):
                tmp = Obj(o.img, o.lmap == k, c, o.src)
                tmp.x0, tmp.y0 = o.x0, o.y0
                pf = full_mask(tmp, W, H)
                if pf.sum() == 0:
                    return None
                pv = pf & v
                if pv.sum() / pf.sum() < 0.93:
                    return None
                poly, npc, kept = mask_to_label(pv)
                if poly is None or npc != 1 or not poly_ok(poly, kept, W, H):
                    return None
                lines.append(label_text(c, poly, W, H))
                info.append((c, o.src, npc, poly))
            continue
        ratio = v.sum() / max(1, f.sum())
        if not (lo <= ratio <= hi):
            return None
        poly, npc, kept = mask_to_label(v)
        if poly is None or not (pmin <= npc <= pmax):
            return None
        if not poly_ok(poly, kept, W, H):
            return None
        lines.append(label_text(o.cls, poly, W, H))
        info.append((o.cls, o.src, npc, poly))
    return render(bg, objs), lines, info


def draw_preview(img, mode, info, W, H):
    out = img.copy()
    for cls, src, npc, poly in info:
        col = COLORS[cls % len(COLORS)]
        cv2.polylines(out, [np.round(poly).astype(np.int32)], True, col, 2)
        x, y = int(poly[:, 0].min()), max(14, int(poly[:, 1].min()) - 4)
        cv2.putText(out, f"{NAMES[cls] if cls < len(NAMES) else cls}" + (f" ({npc} pieces)" if npc > 1 else ""),
                    (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    cv2.putText(out, mode, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description="copy-paste 합성 (붙이기 · 가리기 · 떨어뜨리기)")
    ap.add_argument("--cam", nargs="+", required=True)
    ap.add_argument("--cam-map", nargs="*", default=[])
    ap.add_argument("--cam-weights", default="")
    ap.add_argument("--split-csv", default="")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--bg", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="synth_cp")
    ap.add_argument("--mix", default="touch=0.45,occlude=0.35,apart=0.2")
    ap.add_argument("--scale", default="0.9,1.1")
    ap.add_argument("--classes", default="")
    ap.add_argument("--preview", type=int, default=30)
    ap.add_argument("--aihub", default="", help="AI Hub 폴더(images/train, labels/train). 한 물체 사진을 오려서 우리 배경 위에 붙임")
    ap.add_argument("--aihub-per-class", type=int, default=150, help="클래스마다 읽어 올 AI Hub 물체 사진 수")
    ap.add_argument("--aihub-ratio", type=float, default=0.5, help="물체를 고를 때 AI Hub 에서 가져올 확률(우리 사진이 있는 클래스). 기본 0.5")
    ap.add_argument("--cls-weights", default="", help="[v2] 클래스를 뽑는 가중치. 예: 0=2,2=2 (pet·glass 를 2배 자주)")
    ap.add_argument("--pair-scenes", nargs="*", default=[], help="[v2] 컵+홀더처럼 한 사진에 여러 부분이 라벨된 장면. 예: cam_1209_crop/A_s137 cam_1209_crop/A_s138 cam_1209_crop/A_s136")
    args = ap.parse_args()

    for p in args.cam:
        if not os.path.isdir(p):
            print("폴더가 없어요:", p)
            return 1
    allowed = None
    if args.split_csv:
        with open(args.split_csv, encoding="utf-8-sig") as f:
            allowed = {r["name"] for r in csv.DictReader(f) if r["split"] == "train"}
        print(f"split.csv: train 사진 {len(allowed)}장만 사용 (val/test 물체는 합성에 안 들어감)")
    else:
        print("[주의] --split-csv 가 없어서 val/test 로 빠질 장면의 물체도 합성에 들어갈 수 있어요. 점수가 부풀려질 수 있으니 권장하지 않아요.")
    cmaps = parse_cam_maps(args.cam_map)
    classes = {int(c) for c in args.classes.split(",") if c.strip()} or None
    items, bgs, skipped = build_library(args.cam, cmaps, allowed, set(args.exclude), classes)
    if args.aihub:
        if not os.path.isdir(os.path.join(args.aihub, "labels", "train")):
            print("AI Hub 폴더에 labels/train 이 없어요:", args.aihub)
            return 1
        ah, ah_skip = build_aihub_items(args.aihub, args.aihub_per_class, classes, np.random.default_rng(args.seed + 1), items)
        cnt = {}
        for it in ah:
            cnt[it.cls] = cnt.get(it.cls, 0) + 1
        print("[AI Hub] 오려 쓸 물체: " + ", ".join(f"{NAMES[c]} {n}장" for c, n in sorted(cnt.items())) +
              f" | 뺀 것: 여러 물체 {ah_skip['multi']} · 너무 작음 {ah_skip['tiny']} · 사진 없음 {ah_skip['noimg']}")
        items = items + ah
    extra_bgs = []
    for extra in args.bg:
        extra_bgs += sorted(glob.glob(os.path.join(extra, "*.jpg"))) if os.path.isdir(extra) else [extra]
    for cd in args.cam:                                              # 폴더가 조용히 빠지는 걸 막는 경고
        cam = os.path.basename(os.path.normpath(cd))
        if allowed is not None and not any(n.startswith(cam + "_") for n in allowed):
            print(f"[경고] {cam}: split.csv 에 이 폴더 사진이 하나도 없어요. split.csv 가 예전에 만든 것이거나 이 폴더를 빼고 만든 것일 수 있어요.\n"
                  f"       → 06_train_mix.py 를 --cam {' '.join(args.cam)} 로 --build-only 다시 돌려서 split.csv 를 새로 만드세요.")
        elif not any(it.cam == cam for it in items) and not bgs.get(cam):
            print(f"[경고] {cam}: 합성에 쓸 사진이 0장이에요 (라벨이 한 줄인 단일 물체 사진 + train 으로 나뉜 사진이 필요해요)")
    cams = sorted({it.cam for it in items if not it.aihub})
    usable = []
    for cam in cams:
        its = [it for it in items if it.cam == cam]       # (AI Hub 물체는 cam='aihub' 라 여기선 안 셈)
        cnt = {}
        for it in its:
            cnt[it.cls] = cnt.get(it.cls, 0) + 1
        nb = len(bgs.get(cam, [])) + len(extra_bgs)
        print(f"[{cam}] 오려 쓸 물체 사진: " + ", ".join(f"{NAMES[c] if c < len(NAMES) else c} {n}장" for c, n in sorted(cnt.items()))
              + f" | 배경 {nb}장" + ("" if nb else " (없음 → 물체를 지워서 만든 배경)"))
        if len(cnt) < 2 and not classes:                              # --classes 로 일부러 한 클래스만 고른 경우는 허용
            print(f"   → 클래스가 1개뿐이라 {cam} 은(는) 합성에서 뺐어요 (2개 이상 필요)")
            continue
        usable.append(cam)
    print(f"빼 둔 사진: 물체 여러 개 {skipped['multi']} · B그룹 {skipped['B']} · train 아님 {skipped['split']} · 제외 장면 {skipped['excluded']}")
    if not usable:
        print("합성에 쓸 수 있는 폴더가 없어요. --cam 폴더나 --split-csv 를 확인해 주세요.")
        return 1

    pairs = []
    pscenes = set(args.pair_scenes)
    for cd in args.cam:
        cam = os.path.basename(os.path.normpath(cd))
        for lp in sorted(glob.glob(os.path.join(cd, "labels", "*.txt"))):
            stem = os.path.splitext(os.path.basename(lp))[0]
            if f"{cam}/{scene_of(stem)}" not in pscenes or stem.startswith("B_"):
                continue
            if allowed is not None and f"{cam}_{stem}" not in allowed:
                continue
            ip = os.path.join(cd, "color", stem + ".jpg")
            objs_ = read_label_lines(lp)
            if len(objs_) >= 2 and os.path.exists(ip) and image_size(ip):
                pairs.append(PairItem(ip, objs_, image_size(ip), f"{cam}_{stem}"))
    if pscenes:
        print(f"[v2] 컵+홀더(여러 부분) 재료 {len(pairs)}장: " + ", ".join(p.name for p in pairs))
    cls_w = {int(k): float(v) for k, v in (x.split("=") for x in args.cls_weights.split(",") if "=" in x)}

    mix = {}
    for part in args.mix.split(","):
        k, v = part.split("=")
        mix[k.strip()] = float(v)
    ALL_MODES = ("touch", "occlude", "apart", "occlude3", "vinyl_over", "vinyl_under", "cupholder", "glass_pet")
    modes = [m for m in ALL_MODES if mix.get(m, 0) > 0]
    probs = np.array([mix[m] for m in modes])
    probs = probs / probs.sum()
    scale_rng = tuple(float(x) for x in args.scale.split(","))

    rng = np.random.default_rng(args.seed)
    ah_items = [it for it in items if it.aihub]
    comps = {cam: Composer([it for it in items if it.cam == cam] + ah_items, bgs.get(cam, []) + extra_bgs, rng, scale_rng, args.aihub_ratio,
                                     [p for p in pairs if p.name.startswith(cam + "_")], cls_w) for cam in usable}
    wts = {cam: float(len(comps[cam].own)) for cam in usable}
    for part in args.cam_weights.split(","):
        if "=" in part:
            k, v = part.split("=")
            if k.strip() in wts:
                wts[k.strip()] = float(v)
    cam_p = np.array([wts[c] for c in usable], float)
    cam_p = cam_p / cam_p.sum()
    print("폴더별 사용 비율: " + ", ".join(f"{c} {p:.0%}" for c, p in zip(usable, cam_p)))
    for sub in ("color", "labels", "preview"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    log = open(os.path.join(args.out, "synth_log.csv"), "w", newline="", encoding="utf-8-sig")
    w = csv.writer(log)
    w.writerow(["name", "mode", "cam", "classes", "pieces", "sources"])

    made = {m: 0 for m in modes}
    tries = {m: 0 for m in modes}
    k = 0
    attempts = 0
    while k < args.n and attempts < args.n * 60:
        attempts += 1
        open_modes = [m for m, p in zip(modes, probs) if made[m] < math.ceil(args.n * p)]   # 목표 비율을 채울 때까지만 뽑음
        if not open_modes:
            break
        mode = str(rng.choice(open_modes))
        cam = str(rng.choice(usable, p=cam_p))
        comp = comps[cam]
        bg = comp.background()
        H, W = bg.shape[:2]
        tries[mode] += 1
        objs = {"touch": comp.make_touch, "occlude": comp.make_occlude, "apart": comp.make_apart, "occlude3": comp.make_occlude3,
                "vinyl_over": comp.make_vinyl_over, "vinyl_under": comp.make_vinyl_under, "cupholder": comp.make_cupholder,
                "glass_pet": comp.make_glass_pet}[mode](W, H)
        if not objs:
            continue
        res = finalize(mode, objs, bg, W, H)
        if res is None:
            continue
        img, lines, info = res
        k += 1
        name = f"CP_s{k:05d}_L0_01"
        imwrite(os.path.join(args.out, "color", name + ".jpg"), img, (cv2.IMWRITE_JPEG_QUALITY, 93))
        with open(os.path.join(args.out, "labels", name + ".txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        if k <= args.preview:
            imwrite(os.path.join(args.out, "preview", name + ".jpg"), draw_preview(img, mode, info, W, H))
        w.writerow([name, mode, cam, " ".join(NAMES[c] if c < len(NAMES) else str(c) for c, *_ in info),
                    " ".join(str(n) for _, _, n, _ in info), " ".join(s for _, s, _, _ in info)])
        made[mode] += 1
        if k % 100 == 0:
            print(f"  {k}/{args.n} ...")
    log.close()
    print(f"\n만든 장면 {k}장 → {args.out}")
    for m in modes:
        print(f"  {m:8s} {made[m]:5d}장  (시도 {tries[m]}번 중 성공 {made[m]}번)")
    if k < args.n:
        print("[알림] 목표 장수를 못 채웠어요. 물체 사진이 너무 적거나 크기가 안 맞을 수 있어요.")
    print(f"미리보기: {os.path.join(args.out, 'preview')} (정답 윤곽을 꼭 눈으로 확인하세요)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
