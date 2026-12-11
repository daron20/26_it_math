"""6단계(확장) · 한 사진에 물체가 여러 개인 사진 라벨링 (SAM 반자동).

05_label_single.py와 같은 폴더 구조(04_capture.py로 찍은 cam_MMDD)를 읽어서,
사진 한 장에 있는 물체를 하나씩 SAM으로 칠하고 클래스를 붙인 뒤
한 줄에 물체 하나씩 YOLO-seg 라벨(labels/사진이름.txt)로 저장한다.
물체가 하나뿐인 사진도 그대로 쓸 수 있다 (물체 하나 하고 Enter).

실행:  python 05b_label_multi.py --dir cam_1130 --sam ..\\mobile_sam.pt
옵션:  --auto depth     자동 박스 후보 = Depth로 '바닥보다 솟은 덩어리' 전부 (기본, 위에서 찍은 사진용)
       --auto yolo      자동 박스 후보 = YOLO 모델(--yolo)이 찾은 물체 전부
       --auto both      YOLO 후보 + YOLO와 겹치지 않는 Depth 후보
       --yolo best_mix_v1.pt
       --min-h 8        바닥보다 몇 mm 솟아야 물체로 볼지 (납작한 뚜껑·누운 컵이 안 잡히면 낮추기)
       --step 3         장면마다 1·4·7…번째 사진만
       --scenes 65-113  [추가] 장면 번호 65~113번만 (남은 사진 중에서)
       --redo           이미 만든 라벨도 다시
       --report         라벨링 없이, 자동 박스가 얼마나 맞았는지 요약만

화면:  색칠 + 번호 = 이미 추가한 물체 · 밝게 칠한 것 = 지금 고치는 물체
       흰 사각형 = 지금 물체에 준 박스 · 회색 사각형 = 아직 안 본 자동 박스 후보

키 / 마우스 (지금 물체에 적용):
  0 1 2 3 4 5     클래스 (pet can glass paper other vinyl) — 물체마다 사람이 정함
  a / Tab         지금 물체를 추가하고 다음 자동 후보로
  d               지금 물체 버리기 (잘못 잡은 후보) → 다음 후보로
  u               마지막에 추가한 물체를 다시 꺼내서 고치기
  m               [추가] 방금 추가한 물체를 그 바로 앞에 추가한 물체와 한 물체로 합치기
                  (다른 물체에 가려져 둘로 보이는 '같은 물체'의 조각들: 조각마다 a로 연달아 추가한 뒤 m)
  마우스 드래그   박스를 새로 그림 (후보가 없을 때는 새 물체)
  왼쪽 클릭       '여기는 물체' 점 · 오른쪽 클릭 '여기는 물체 아님' 점
  r               지금 물체를 처음 자동 박스로 되돌리기
  Enter / SPACE   이 사진 저장하고 다음 사진 (지금 물체도 클래스가 있으면 같이 추가)
  e               물체 없는 사진으로 저장 (빈 배경인데 BG로 안 찍은 경우)
  x               이 사진 빼기 · b 이전 사진 다시 · q / ESC 종료 (다음에 이어서)

겹친 물체: 두 마스크가 겹치는 부분은 Depth를 보고 '더 위에 있는 물체'에게 준다.
           누가 누구 위에 있는지는 objects.csv의 above 칸에 남는다 (겹침 순서 L1~L3 검증용).

기록 파일 (모두 --dir 폴더 안):
  labels_log.csv          물체마다 한 줄 (05와 같은 형식)
  auto_check_multi.csv    물체마다 자동 박스(Depth/YOLO)와 얼마나 겹쳤는지
  photos_multi.csv        사진마다 물체 수와 '헛잡은' 자동 후보 수
  objects.csv             물체마다 넓이 · 거리 · 바닥에서 높이 · 위에 있는 물체
"""
import argparse
import collections
import csv
import glob
import os
import re
import sys
import time

import cv2
import numpy as np

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]
COLORS = [(255, 128, 0), (0, 200, 255), (0, 220, 0), (200, 0, 200), (0, 0, 255), (255, 255, 0)]   # BGR
DISP_W = 1120
WIN = "Multi label  (0-5 class, a add, d drop, u undo, Enter save photo, drag box, click +pt, right -pt, x skip, b back, q quit)"


# ---------- 파일 ----------
def imread(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def tag_of(name):             # A_s001_L0_01 -> L0 (빈 배경은 BG)
    p = name.split("_")
    return p[2] if len(p) >= 3 else ""


def append_csv(path, header, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)


# ---------- 자동 박스 ----------
def fit_floor(depth, margin=0.08):
    """사진 가장자리 Depth로 바닥 평면(z = a·u + b·v + c)을 맞춤 → 픽셀마다 바닥 거리(mm). 못 하면 None"""
    if depth is None:
        return None
    h, w = depth.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    bw = max(2, int(min(h, w) * margin))
    border = np.zeros((h, w), bool)
    border[:bw, :] = border[-bw:, :] = border[:, :bw] = border[:, -bw:] = True
    sel = border & (depth > 0)
    if sel.sum() < 200:
        return None
    A = np.c_[xs[sel], ys[sel], np.ones(int(sel.sum()))].astype(np.float64)
    z = depth[sel].astype(np.float64)
    coef = np.linalg.lstsq(A, z, rcond=None)[0]
    res = np.abs(z - A @ coef)                         # 가장자리에 걸친 물체 점은 빼고 다시 맞춤
    keep = res < 3 * np.median(res) + 2
    coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
    return (coef[0] * xs + coef[1] * ys + coef[2]).astype(np.float32)


def fit_floor_ransac(depth, iters=200, tol=4.0):
    """사진 전체에서 '가장 넓은 평면'(검은 매트나 책상)을 RANSAC으로 찾아 바닥으로 삼음. 못 하면 None"""
    if depth is None:
        return None
    h, w = depth.shape[:2]
    ys, xs = np.mgrid[0:h:4, 0:w:4]
    z = depth[0:h:4, 0:w:4].astype(np.float64)
    ok = z > 0
    X = np.c_[xs[ok], ys[ok], np.ones(int(ok.sum()))].astype(np.float64)
    Z = z[ok]
    if len(Z) < 300:
        return None
    rng = np.random.default_rng(0)
    best, best_n = None, 0
    for _ in range(iters):
        idx = rng.choice(len(Z), 3, replace=False)
        try:
            c = np.linalg.solve(X[idx], Z[idx])
        except np.linalg.LinAlgError:
            continue
        n = int((np.abs(Z - X @ c) < tol).sum())
        if n > best_n:
            best, best_n = c, n
    if best is None:
        return None
    inl = np.abs(Z - X @ best) < tol
    best = np.linalg.lstsq(X[inl], Z[inl], rcond=None)[0]
    yy, xx = np.mgrid[0:h, 0:w]
    return (best[0] * xx + best[1] * yy + best[2]).astype(np.float32)


def depth_boxes(depth, floor, min_h=8.0, max_n=12):
    """바닥보다 min_h mm 이상 솟은 덩어리 전부 → 박스 목록 (큰 것부터)"""
    if depth is None or floor is None:
        return []
    h, w = depth.shape[:2]
    m = (((floor - depth) > min_h) & (depth > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        x, y, bw_, bh_, area = (int(v) for v in stats[i, :5])
        if area < 0.001 * h * w:
            continue
        if bw_ > 0.9 * w and bh_ > 0.9 * h:              # 사진 전체 = 바닥을 잘못 잡은 것
            continue
        if area > 0.15 * h * w or bw_ * bh_ > 0.4 * h * w:   # 물체치고 너무 큼 = 매트·책상 가장자리를 잘못 잡은 것
            continue
        pad = 0.08 * max(bw_, bh_)
        out.append((area, [max(0.0, x - pad), max(0.0, y - pad), min(w - 1.0, x + bw_ + pad), min(h - 1.0, y + bh_ + pad)]))
    out.sort(key=lambda t: -t[0])
    return [b for _, b in out[:max_n]]


def yolo_boxes(model, color, conf):
    """YOLO가 찾은 물체 전부 → [(박스, 클래스, 신뢰도)] (신뢰도 높은 것부터)"""
    r = model.predict(color, conf=conf, imgsz=640, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    out = [([float(v) for v in r.boxes.xyxy[k].tolist()], int(r.boxes.cls[k]), float(r.boxes.conf[k]))
           for k in range(len(r.boxes))]
    out.sort(key=lambda t: -t[2])
    return out


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def build_cands(mode, dlist, ylist):
    """화면에 보여 줄 자동 후보 [(박스, 출처, YOLO클래스, YOLO신뢰도)]"""
    ys = [(b, "yolo", c, cf) for b, c, cf in ylist]
    ds = [(b, "depth", None, None) for b in dlist]
    if mode == "depth":
        return ds
    if mode == "yolo":
        return ys
    return ys + [d for d in ds if all(box_iou(d[0], y[0]) < 0.3 for y in ys)]


# ---------- SAM · 마스크 ----------
def run_sam(sam, color, box, pos, neg):
    kw = {}
    if box is not None:
        kw["bboxes"] = [list(map(float, box))]
    pts = list(pos) + list(neg)
    if pts:
        kw["points"] = [[list(map(float, p)) for p in pts]]
        kw["labels"] = [[1] * len(pos) + [0] * len(neg)]
    if not kw:
        return None
    r = sam(color, verbose=False, **kw)[0]
    if r.masks is None or len(r.masks.data) == 0:
        return None
    return r.masks.data[0].cpu().numpy() > 0.5


def mask_to_poly(mask, eps=0.002):
    """마스크 → 작은 구멍을 메운 가장 큰 덩어리의 바깥 윤곽 (픽셀 좌표). 없으면 None"""
    if mask is None or not mask.any():
        return None
    h, w = mask.shape
    m = mask.astype(np.uint8)
    k = max(5, round(0.01 * max(h, w)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 50:
        return None
    c = cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True).reshape(-1, 2)
    return c.astype(float) if len(c) >= 3 else None


def mask_to_poly_merged(mask, eps=0.002, min_frac=0.02):
    """[추가] 가려져서 여러 조각이 된 물체용. 큰 조각들을 얇은 다리(3px)로 이어서 폴리곤 1개로 만든다.
    YOLO 라벨은 '한 줄 = 물체 1개'라서, 조각마다 따로 저장하면 한 물체가 둘로 세어진다.
    min_frac: 전체 면적의 이 비율보다 작은 조각은 노이즈로 보고 버린다.
    돌려주는 것: (폴리곤 또는 None, 이은 조각 수)"""
    if mask is None or not mask.any():
        return None, 0
    h, w = mask.shape
    m = mask.astype(np.uint8)
    k = max(5, round(0.01 * max(h, w)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return None, 0
    keep = [i + 1 for i, a in enumerate(areas) if a >= max(50, min_frac * areas.sum())]
    if not keep:
        return None, 0
    out = np.zeros_like(m)
    for i in keep:
        out[lab == i] = 1
    if len(keep) > 1:
        pts = {}
        for i in keep:
            cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cs, key=cv2.contourArea).reshape(-1, 2)
            pts[i] = c[:: max(1, len(c) // 400)]
        done = {max(keep, key=lambda i: areas[i - 1])}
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
            cv2.line(out, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), 1, thickness=3)
            done.add(b)
            todo.discard(b)
    cs, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None, 0
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 50:
        return None, 0
    c = cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True).reshape(-1, 2)
    return (c.astype(float) if len(c) >= 3 else None), len(keep)


def poly_box(poly):
    return [float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max())]


def resolve_overlaps(masks, depth):
    """두 마스크가 겹치는 픽셀은 한 물체에게만 준다.
    겹친 곳의 Depth가 '겹친 곳 바로 옆' 어느 물체의 Depth와 더 비슷한지로 위에 있는 물체를 정한다.
    Depth가 없으면 먼저 추가한 물체에게 준다.  → (새 마스크 목록, {위 물체: {아래 물체들}})"""
    masks = [m.copy() for m in masks]
    above = collections.defaultdict(set)
    valid = depth > 0 if depth is not None else None
    ker = np.ones((31, 31), np.uint8)
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            inter = masks[i] & masks[j]
            k = int(inter.sum())
            if k == 0:
                continue
            win = i
            if valid is not None and k >= 30:
                ring = cv2.dilate(inter.astype(np.uint8), ker).astype(bool) & ~inter
                ri, rj, ro = masks[i] & ring & valid, masks[j] & ring & valid, inter & valid
                if ri.sum() > 20 and rj.sum() > 20 and ro.sum() > 20:
                    zo, zi, zj = np.median(depth[ro]), np.median(depth[ri]), np.median(depth[rj])
                    win = i if abs(zo - zi) <= abs(zo - zj) else j
            lose = j if win == i else i
            masks[lose] &= ~inter
            if k >= 30:
                above[win].add(lose)
    return masks, above


# ---------- 화면 ----------
def put(img, text, org, scale=0.6):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, 1)
    x, y = org
    y0, y1 = max(y - th - 6, 0), min(y + base + 4, img.shape[0])
    x0, x1 = max(x - 5, 0), min(x + tw + 5, img.shape[1])
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.putText(img, text, org, font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def overlay(view, mask, col, alpha):
    md = cv2.resize(mask.astype(np.uint8), (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    over = view.copy()
    over[md] = col
    return cv2.addWeighted(over, alpha, view, 1 - alpha, 0)


def render(color, s, objs, cur, cands_left, lines, msg, drag):
    view = cv2.resize(color, (round(color.shape[1] * s), round(color.shape[0] * s)), interpolation=cv2.INTER_AREA)
    for c in cands_left:                                   # 아직 안 본 자동 후보
        x1, y1, x2, y2 = (int(round(v * s)) for v in c[0])
        cv2.rectangle(view, (x1, y1), (x2, y2), (170, 170, 170), 1)
    for k, ob in enumerate(objs):                          # 이미 추가한 물체
        view = overlay(view, ob["mask"], COLORS[ob["cls"]], 0.30)
        cv2.polylines(view, [np.round(ob["poly"] * s).astype(np.int32)], True, COLORS[ob["cls"]], 1)
        bx = poly_box(ob["poly"])
        put(view, f"{k + 1} {NAMES[ob['cls']]}", (int(bx[0] * s), max(16, int(bx[1] * s) - 4)), 0.5)
    col = COLORS[cur["cls"]] if cur["cls"] is not None else (255, 255, 255)
    if cur["mask"] is not None:                            # 지금 고치는 물체
        view = overlay(view, cur["mask"], col, 0.50)
    if cur["poly"] is not None:
        cv2.polylines(view, [np.round(cur["poly"] * s).astype(np.int32)], True, col, 2)
    if cur["box"] is not None:
        x1, y1, x2, y2 = (int(round(v * s)) for v in cur["box"])
        cv2.rectangle(view, (x1, y1), (x2, y2), (255, 255, 255), 2)
    for p in cur["pos"]:
        cv2.circle(view, (int(p[0] * s), int(p[1] * s)), 6, (0, 255, 0), -1)
    for p in cur["neg"]:
        cv2.circle(view, (int(p[0] * s), int(p[1] * s)), 6, (0, 0, 255), -1)
    if drag is not None:
        cv2.rectangle(view, drag[0], drag[1], (0, 255, 255), 2)
    for k, t in enumerate(lines):
        put(view, t, (10, 26 + 26 * k), 0.6)
    if msg:
        put(view, msg, (10, view.shape[0] - 14), 0.7)
    return view


def make_cur(c=None):
    if c is None:
        return dict(box=None, start=None, pos=[], neg=[], cls=None, mask=None, poly=None,
                    src="manual", ycls=None, yconf=None)
    return dict(box=list(c[0]), start=list(c[0]), pos=[], neg=[], cls=None, mask=None, poly=None,
                src=c[1], ycls=c[2], yconf=c[3])


def prompt_of(cur):
    used = []
    if cur["box"] is not None and cur["box"] != cur["start"]:
        used.append("box")
    if cur["pos"] or cur["neg"]:
        used.append("points")
    if used:
        return "+".join(used)
    return "auto" if cur["start"] is not None else ""


# ---------- 요약 ----------
def latest(rows):
    """같은 사진을 다시 라벨링했으면 마지막 저장분만"""
    last = {}
    for r in rows:
        last[r["file"]] = max(last.get(r["file"], ""), r["save_id"])
    return [r for r in rows if r["save_id"] == last[r["file"]]]


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pct(a, b):
    return f"{100 * a / b:4.0f}%" if b else "   -"


def report(d):
    objs = latest(read_csv(os.path.join(d, "auto_check_multi.csv")))
    photos = latest(read_csv(os.path.join(d, "photos_multi.csv")))
    if not objs:
        print("아직 기록이 없어요:", os.path.join(d, "auto_check_multi.csv"))
        return
    f = lambda r, k: float(r[k]) if r[k] != "" else 0.0
    n = len(objs)
    dep = [r for r in objs if f(r, "iou_depth") >= 0.7]
    has_y = any(r["iou_yolo"] != "" for r in objs)
    print(f"\n[자동 박스가 얼마나 맞았나]  사진 {len(photos)}장 · 물체 {n}개 (사람이 최종 저장한 물체와 비교)")
    print(f"  Depth 후보가 물체와 잘 맞음 (IoU≥0.7)  {len(dep):4d}개 {pct(len(dep), n)}")
    if has_y:
        yf = [r for r in objs if f(r, "iou_yolo") >= 0.5]
        yc = [r for r in yf if r["yolo_cls"] == r["class"]]
        print(f"  YOLO가 물체를 찾음 (IoU≥0.5)          {len(yf):4d}개 {pct(len(yf), n)}")
        print(f"    └ 그중 클래스도 맞음                {len(yc):4d}개 {pct(len(yc), len(yf))}")
    auto = [r for r in objs if r["prompt"] == "auto"]
    print(f"  자동 박스를 손대지 않고 그대로 저장    {len(auto):4d}개 {pct(len(auto), n)}")
    if photos:
        de = sum(int(p["depth_extra"] or 0) for p in photos)
        print(f"  Depth가 헛잡은 후보 (물체 아닌 곳)    사진당 평균 {de / len(photos):.2f}개")
        if has_y:
            ye = sum(int(p["yolo_extra"] or 0) for p in photos)
            print(f"  YOLO가 헛잡은 후보                    사진당 평균 {ye / len(photos):.2f}개")

    def table(key, title):
        by = collections.defaultdict(list)
        for r in objs:
            by[r[key]].append(r)
        print(f"\n  {title}  (물체 수 / Depth 맞음" + (" / YOLO 찾음 / YOLO 클래스 맞음)" if has_y else ")"))
        for k in sorted(by):
            rs = by[k]
            line = f"    {k:9s} {len(rs):4d} / {pct(sum(f(r, 'iou_depth') >= 0.7 for r in rs), len(rs))}"
            if has_y:
                yf = [r for r in rs if f(r, "iou_yolo") >= 0.5]
                line += f" / {pct(len(yf), len(rs))} / {pct(sum(r['yolo_cls'] == r['class'] for r in yf), len(yf))}"
            print(line)
    table("class", "클래스별")
    table("tag", "겹침 단계별")
    if has_y:
        wrong = collections.Counter((r["class"], r["yolo_cls"]) for r in objs
                                    if f(r, "iou_yolo") >= 0.5 and r["yolo_cls"] != r["class"])
        if wrong:
            print("\n  YOLO가 헷갈린 것 (정답 → 예측)")
            for (h, y), k in wrong.most_common(6):
                print(f"    {h:9s} → {y:9s} {k:4d}개")


# ---------- 메인 ----------
def main():
    ap = argparse.ArgumentParser(description="한 사진 여러 물체 SAM 반자동 라벨링")
    ap.add_argument("--dir", default="cam_" + time.strftime("%m%d"))
    ap.add_argument("--sam", default="mobile_sam.pt")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--scenes", default=None, help="[추가] 이 장면 번호 범위만 라벨링 (예: 65-113). 안 주면 전부")
    ap.add_argument("--auto", choices=["depth", "yolo", "both"], default="depth")
    ap.add_argument("--yolo", default="best_aihub_v1.pt")
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    ap.add_argument("--min-h", type=float, default=8.0)
    ap.add_argument("--floor", choices=["ransac", "border"], default="ransac",
                    help="바닥 찾는 방법: ransac=사진에서 가장 넓은 평면(기본), border=가장자리")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        report(args.dir)
        return 0

    color_dir, depth_dir = os.path.join(args.dir, "color"), os.path.join(args.dir, "depth")
    lbl_dir = os.path.join(args.dir, "labels")
    os.makedirs(lbl_dir, exist_ok=True)
    names = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(color_dir, "*.jpg")))
    if args.step > 1:
        def shot_no(n):
            t = n.rsplit("_", 1)[-1]
            return int(t) if t.isdigit() else 1
        names = [n for n in names if tag_of(n) == "BG" or (shot_no(n) - 1) % args.step == 0]
    if args.scenes:                                    # [추가] 이 장면 번호 범위의 사진만 (예: --scenes 65-113)
        lo, _, hi = args.scenes.partition("-")
        lo, hi = int(lo), int(hi or lo)

        def scene_no(n):
            mm = re.match(r"^[AB]_s(\d+)_", n)
            return int(mm.group(1)) if mm else -1
        names = [n for n in names if tag_of(n) == "BG" or lo <= scene_no(n) <= hi]
    if not names:
        print("사진이 없어요:", color_dir)
        return 1
    skip_path = os.path.join(args.dir, "skipped.txt")
    skipped = set(open(skip_path, encoding="utf-8").read().split()) if os.path.exists(skip_path) else set()
    P = lambda f: os.path.join(args.dir, f)

    from ultralytics import SAM
    sam = SAM(args.sam)
    det, det_names = None, []
    if args.auto in ("yolo", "both"):
        if not os.path.exists(args.yolo):
            print("YOLO 모델이 없어요:", args.yolo, "→ --yolo 경로 확인")
            return 1
        from ultralytics import YOLO
        det = YOLO(args.yolo)
        det_names = [det.names[k] for k in sorted(det.names)]
    print(f"사진 {len(names)}장 | 자동 후보: {args.auto} | SAM: {args.sam}")

    def save_skipped():
        with open(skip_path, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(skipped)))

    def done(name):
        return (os.path.exists(os.path.join(lbl_dir, name + ".txt")) or name in skipped) and not args.redo

    def yname(c):
        return "" if c is None else (det_names[c] if c < len(det_names) else str(c))

    ui = {"down": None, "cur": None, "obj": make_cur(), "dirty": False, "s": 1.0}

    def on_mouse(event, x, y, flags, param):
        s, o = ui["s"], ui["obj"]
        if event == cv2.EVENT_LBUTTONDOWN:
            ui["down"], ui["cur"] = (x, y), (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and ui["down"] is not None:
            ui["cur"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and ui["down"] is not None:
            (x0, y0), ui["down"] = ui["down"], None
            if abs(x - x0) + abs(y - y0) > 10:
                o["box"] = [min(x0, x) / s, min(y0, y) / s, max(x0, x) / s, max(y0, y) / s]
                o["pos"], o["neg"] = [], []
            else:
                o["pos"].append((x / s, y / s))
            ui["dirty"] = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            o["neg"].append((x / s, y / s))
            ui["dirty"] = True

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    i, n_photos, n_objs, quit_all = 0, 0, 0, False
    while i < len(names) and not quit_all:
        name = names[i]
        if done(name):
            i += 1
            continue
        lbl_path = os.path.join(lbl_dir, name + ".txt")
        color = imread(os.path.join(color_dir, name + ".jpg"))
        if color is None:
            print("못 읽음:", name)
            i += 1
            continue
        H, W = color.shape[:2]
        tag = tag_of(name)
        if tag == "BG":
            open(lbl_path, "w").close()
            append_csv(P("labels_log.csv"), ["file", "class", "prompt", "time"],
                       [[name, "", "empty", time.strftime("%H:%M:%S")]])
            n_photos += 1
            i += 1
            continue

        dp = os.path.join(depth_dir, name + ".png")
        depth = imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) if os.path.exists(dp) else None
        floor = fit_floor_ransac(depth) if args.floor == "ransac" else fit_floor(depth)
        if floor is None:
            floor = fit_floor(depth)
        dlist = depth_boxes(depth, floor, args.min_h)          # 항상 계산 (Depth 자동 박스 성적 기록용)
        ylist = yolo_boxes(det, color, args.yolo_conf) if det is not None else []
        cands = build_cands(args.auto, dlist, ylist)
        objs, ci = [], 0

        def next_cand():
            nonlocal ci
            while ci < len(cands):
                c = cands[ci]
                ci += 1
                if all(box_iou(c[0], poly_box(ob["poly"])) < 0.5 for ob in objs):
                    cur = make_cur(c)
                    cur["ci"] = ci - 1
                    return cur
            return make_cur()

        ui.update(s=DISP_W / W, obj=next_cand(), down=None, cur=None, dirty=True)
        msg, action = "", None

        while True:
            o = ui["obj"]
            if ui["dirty"]:
                ui["dirty"] = False
                o["mask"] = run_sam(sam, color, o["box"], o["pos"], o["neg"]) if (o["box"] or o["pos"] or o["neg"]) else None
                o["poly"] = mask_to_poly(o["mask"])
                if o["poly"] is None and (o["box"] or o["pos"]):
                    msg = "no mask: drag a box around the object"
            left = cands[ci:]
            yinfo = f"  yolo: {yname(o['ycls'])} {o['yconf']:.2f}" if o["ycls"] is not None else ""
            cur_txt = ("current: " + (NAMES[o["cls"]] if o["cls"] is not None else "? press 0-5")
                       + f" [{prompt_of(o) or 'drag a box'}] ({o['src']})" + yinfo) if (o["box"] or o["pos"]) \
                else "current: none (drag a box for another object, or Enter to save)"
            lines = [f"{i + 1}/{len(names)}  {name}  [{tag}]  added: {len(objs)}  auto left: {len(left)}", cur_txt]
            drag = (ui["down"], ui["cur"]) if ui["down"] is not None else None
            cv2.imshow(WIN, render(color, ui["s"], objs, o, left, lines, msg, drag))
            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                key = ord("q")
            if key == 255:
                continue
            msg = ""
            ready = o["poly"] is not None and o["cls"] is not None

            if ord("0") <= key <= ord("5"):
                o["cls"] = key - ord("0")
            elif key in (ord("a"), 9):                         # 추가
                if o["poly"] is None:
                    msg = "no mask to add: drag a box first"
                elif o["cls"] is None:
                    msg = "set class first: press 0-5"
                else:
                    o["prompt"] = prompt_of(o)
                    objs.append(o)
                    ui.update(obj=next_cand(), dirty=True)
            elif key == ord("d"):                              # 버리기
                ui.update(obj=next_cand(), dirty=True)
            elif key == ord("u"):                              # 되돌리기
                if not objs:
                    msg = "nothing to undo"
                elif o["cls"] is not None or prompt_of(o) not in ("auto", ""):
                    msg = "current object is being edited: press a to add or d to drop it first"
                else:
                    if o.get("ci") is not None:                # 손대지 않은 자동 후보는 나중에 다시 보여 줌
                        ci = o["ci"]
                    ui.update(obj=objs.pop(), dirty=False)
            elif key == ord("m"):                              # [추가] 가려져 둘로 보이는 같은 물체의 조각 합치기
                if len(objs) < 2:
                    msg = "merge: add 2 pieces first (a, a), then press m"
                elif objs[-1]["cls"] != objs[-2]["cls"]:
                    msg = "merge: the last 2 objects have different classes"
                else:
                    b = objs.pop()
                    keep = objs[-1]
                    keep["mask"] = keep["mask"] | b["mask"]
                    mp = mask_to_poly_merged(keep["mask"])[0]
                    if mp is not None:
                        keep["poly"] = mp
                    keep["prompt"] = (keep["prompt"] or "") + "+merge"
                    msg = f"merged: object {len(objs)} is now one object with 2 pieces (joined when saved)"
            elif key == ord("r"):
                o.update(box=list(o["start"]) if o["start"] else None, pos=[], neg=[])
                ui["dirty"] = True
            elif key in (13, 32):                              # 사진 저장
                if o["poly"] is not None and o["cls"] is None:
                    msg = "current object has no class: press 0-5, or d to drop it"
                    continue
                if ready:
                    o["prompt"] = prompt_of(o)
                    objs.append(o)
                if not objs:
                    msg = "no objects: add one, or press e for an empty photo"
                    continue
                action = "save"
                break
            elif key == ord("e"):
                objs, action = [], "save"
                break
            elif key == ord("x"):
                action = "skip"
                break
            elif key == ord("b"):
                action = "back"
                break
            elif key in (ord("q"), 27):
                quit_all = True
                break

        if action == "save":
            save_id = time.strftime("%Y%m%d%H%M%S") + f"{int(time.time() * 1000) % 1000:03d}"
            masks, above = resolve_overlaps([ob["mask"] for ob in objs], depth)
            kept = []
            for k, (ob, m) in enumerate(zip(objs, masks)):
                poly, npc = mask_to_poly_merged(m)      # [수정] 가려져 둘로 나뉜 조각도 버리지 않고 하나로 잇는다
                if poly is None:
                    print(f"  {name}: {k + 1}번 물체가 다른 물체에 완전히 가려져서 뺐어요")
                    continue
                if npc > 1:
                    print(f"  {name}: {k + 1}번 물체는 가려져서 {npc}조각 -> 하나로 이어서 저장")
                kept.append((k, ob, m, poly))
            new_no = {k: j + 1 for j, (k, *_) in enumerate(kept)}
            with open(lbl_path, "w") as f:
                for _, ob, _, poly in kept:
                    f.write(str(ob["cls"]) + " " + " ".join(f"{x / W:.6f} {y / H:.6f}" for x, y in poly) + "\n")
            skipped.discard(name)
            save_skipped()
            t = time.strftime("%H:%M:%S")
            log_rows, chk_rows, obj_rows, finals = [], [], [], []
            for k, ob, m, poly in kept:
                fb = poly_box(poly)
                finals.append(fb)
                bd = max(dlist, key=lambda b: box_iou(b, fb), default=None)
                by = max(ylist, key=lambda y: box_iou(y[0], fb), default=None)
                if by is not None and box_iou(by[0], fb) < 0.5:   # 이 물체를 YOLO가 못 찾은 것
                    by = None
                log_rows.append([name, NAMES[ob["cls"]], ob["prompt"], t])
                chk_rows.append([save_id, name, tag, new_no[k], NAMES[ob["cls"]], ob["prompt"], ob["src"],
                                 "" if bd is None else f"{box_iou(bd, fb):.3f}",
                                 "" if det is None else ("0.000" if by is None else f"{box_iou(by[0], fb):.3f}"),
                                 "" if by is None else yname(by[1]),
                                 "" if by is None else f"{by[2]:.3f}"])
                dm = m & (depth > 0) if depth is not None else None
                dmed = f"{np.median(depth[dm]):.0f}" if dm is not None and dm.sum() > 20 else ""
                htop = ""
                if floor is not None and dm is not None and dm.sum() > 20:
                    htop = f"{np.percentile((floor - depth)[dm], 90):.0f}"
                obj_rows.append([save_id, name, tag, new_no[k], NAMES[ob["cls"]], int(m.sum()),
                                 int(ob["mask"].sum() - m.sum()), dmed, htop,
                                 ";".join(str(new_no[j]) for j in sorted(above.get(k, ())) if j in new_no)])
            d_extra = sum(all(box_iou(b, fb) < 0.5 for fb in finals) for b in dlist)
            y_extra = sum(all(box_iou(y[0], fb) < 0.5 for fb in finals) for y in ylist)
            if not kept:
                log_rows = [[name, "", "empty", t]]
            append_csv(P("labels_log.csv"), ["file", "class", "prompt", "time"], log_rows)
            append_csv(P("auto_check_multi.csv"),
                       ["save_id", "file", "tag", "obj", "class", "prompt", "start_src",
                        "iou_depth", "iou_yolo", "yolo_cls", "yolo_conf"], chk_rows)
            append_csv(P("photos_multi.csv"),
                       ["save_id", "file", "tag", "n_obj", "n_depth_cand", "n_yolo_cand", "depth_extra", "yolo_extra"],
                       [[save_id, name, tag, len(kept), len(dlist), len(ylist), d_extra, y_extra if det else ""]])
            append_csv(P("objects.csv"),
                       ["save_id", "file", "tag", "obj", "class", "area_px", "hidden_px", "depth_mm", "top_height_mm", "above"],
                       obj_rows)
            n_photos += 1
            n_objs += len(kept)
            i += 1
        elif action == "skip":
            skipped.add(name)
            save_skipped()
            if os.path.exists(lbl_path):
                os.remove(lbl_path)
            i += 1
        elif action == "back":
            j = i - 1
            while j >= 0 and tag_of(names[j]) == "BG":
                j -= 1
            if j < 0:
                continue
            prev = os.path.join(lbl_dir, names[j] + ".txt")
            if os.path.exists(prev):
                os.remove(prev)
            skipped.discard(names[j])
            save_skipped()
            i = j

    cv2.destroyAllWindows()
    labeled = glob.glob(os.path.join(lbl_dir, "*.txt"))
    cnt = collections.Counter()
    per = collections.Counter()
    for p in labeled:
        with open(p) as f:
            ls = [l.split() for l in f if l.strip()]
        per[len(ls)] += 1
        for v in ls:
            cnt[NAMES[int(v[0])]] += 1
    print(f"이번에 저장 사진 {n_photos}장 · 물체 {n_objs}개 | 전체 라벨 파일 {len(labeled)}개 | "
          f"남은 사진 {sum(1 for n in names if not done(n))}장")
    print("클래스별 물체 수:", dict(sorted(cnt.items())))
    print("사진당 물체 수:", {f"{k}개": v for k, v in sorted(per.items())})
    report(args.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())