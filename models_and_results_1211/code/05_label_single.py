"""6단계 · 물체 하나짜리 사진 라벨링 (SAM 반자동).

04_capture.py로 찍은 폴더(cam_1125)를 읽어서, 사진마다 SAM으로 물체 마스크를 만들고 클래스를 붙여
YOLO-seg 라벨(labels/사진이름.txt)로 저장한다. 빈 배경(BG) 사진은 빈 라벨로 자동 처리한다.
카메라는 필요 없다 (찍어 둔 사진만 읽음).

실행:  python 05_label_single.py --dir cam_1125
옵션:  --sam mobile_sam.pt   기본. CPU에서도 빠름. GPU가 있으면 --sam sam_b.pt 가 더 정확
       --redo               이미 만든 라벨도 처음부터 다시 확인
       --step 3             장면마다 1·4·7·10…번째 사진만 라벨링 (배경마다 3장씩 찍었을 때 배경별 1장)
       --auto yolo          자동 박스를 지금 YOLO 모델(--yolo)이 찾은 위치로 (옆에서 찍은 사진에 추천)
       --auto both          YOLO가 못 찾으면 Depth로 (기본 depth = Depth만)
       --yolo best_aihub_v1.pt   자동 박스에 쓸 모델
       --report             라벨링 없이, 지금까지 YOLO가 어떻게 틀렸는지 요약만 출력

YOLO 자동 박스를 쓰면 화면 위에 'yolo: can 0.83'처럼 모델의 예측이 같이 나오고,
사진마다 모델이 맞혔는지(못 찾음 / 위치 빗나감 / 클래스 틀림)를 auto_check.csv에 기록한다.

화면:  색칠된 영역 = SAM 마스크 · 흰 사각형 = SAM에 준 박스 · 초록 점 = 물체 · 빨간 점 = 물체 아님
       처음에는 Depth로 '바닥보다 솟은 곳'을 찾아 박스를 자동으로 잡는다
       (투명하거나 납작한 물체는 못 찾을 수 있음 → 박스를 직접 그리기)

키 / 마우스:
  Enter / SPACE   맞으면 저장하고 다음 사진
  마우스 드래그   박스를 새로 그림 → SAM 다시
  왼쪽 클릭       '여기는 물체' 점 추가 → SAM 다시 (빠진 부분이 있을 때)
  오른쪽 클릭     '여기는 물체 아님' 점 추가 → SAM 다시 (바닥이 같이 칠해졌을 때)
  r               점 · 박스 지우고 자동으로 다시
  0 1 2 3 4 5     클래스 (pet can glass paper other vinyl). 같은 장면은 기억해서 한 번만 누르면 됨
                  shots.csv note 칸에 P1 C1 G1 K1 O1 처럼 적어 두었으면 자동으로 들어감
  x               이 사진은 빼기 (흔들림 · 잘못 찍음)
  b               이전 사진으로 돌아가기 (그 사진은 다시 라벨링)
  q / ESC         종료 (다음에 실행하면 이어서)
"""
import argparse
import collections
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]
COLORS = [(255, 128, 0), (0, 200, 255), (0, 220, 0), (200, 0, 200), (0, 0, 255), (255, 255, 0)]   # BGR
PREFIX = {"P": 0, "C": 1, "G": 2, "K": 3, "O": 4}      # note 칸 물체 번호의 첫 글자 → 클래스
DISP_W = 1120                                           # 화면에 보여 줄 폭 (노트북 화면에 맞춤)
WIN = "Label  (Enter: save, drag: box, click: +point, right: -point, 0-5: class, x: skip, b: back, q: quit)"


# ---------- 파일 ----------
def imread(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def scene_key(name):          # A_s001_L0_01 -> A_s001
    p = name.split("_")
    return f"{p[0]}_{p[1]}" if len(p) >= 2 else name


def tag_of(name):             # A_s001_L0_01 -> L0 (빈 배경은 BG)
    p = name.split("_")
    return p[2] if len(p) >= 3 else ""


def load_notes(csv_path):
    """shots.csv note 칸 → {장면: 클래스}. 'P1' 처럼 한 종류만 적힌 장면만 사용"""
    out = {}
    if not os.path.exists(csv_path):
        return out
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            toks = (row.get("note") or "").split()
            cls = {PREFIX.get(t[0].upper()) for t in toks if t and t[0].upper() in PREFIX}
            if len(cls) == 1:
                out[scene_key(row["file"])] = cls.pop()
    return out


def write_label(path, cls, poly, w, h):
    """YOLO-seg 한 줄: 클래스 x1 y1 x2 y2 ... (0~1). poly=None 이면 빈 파일 (물체 없음)"""
    with open(path, "w") as f:
        if poly is not None:
            f.write(str(cls) + " " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in poly) + "\n")


# ---------- 자동 박스 · SAM ----------
def depth_box(depth, min_h=8.0, margin=0.08):
    """바닥보다 min_h mm 이상 솟은 가장 큰 덩어리의 박스 [x1,y1,x2,y2]. 못 찾으면 None.
    바닥은 사진 가장자리의 Depth로 평면(z = a·u + b·v + c)을 맞춰서 구한다 (카메라가 조금 기울어도 됨)."""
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
    res = np.abs(z - A @ coef)                         # 가장자리에 걸친 물체 점은 한 번 빼고 다시 맞춤
    keep = res < 3 * np.median(res) + 2
    coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
    floor = coef[0] * xs + coef[1] * ys + coef[2]
    m = (((floor - depth) > min_h) & (depth > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))   # 측정 안 된 점(구멍) 메우기
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))      # 작은 잡음 지우기
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.001 * h * w:
        return None
    x, y, bw_, bh_ = (int(v) for v in stats[i, :4])
    pad = 0.08 * max(bw_, bh_)
    return [max(0.0, x - pad), max(0.0, y - pad), min(w - 1.0, x + bw_ + pad), min(h - 1.0, y + bh_ + pad)]


def run_sam(sam, color, box, pos, neg):
    """박스 · 점 프롬프트로 SAM 마스크 1개 (H, W) bool. 프롬프트가 없거나 실패하면 None"""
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
    """마스크 → 작은 구멍을 메운 가장 큰 덩어리의 바깥 윤곽 1개 (픽셀 좌표). 없으면 None"""
    if mask is None:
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


def yolo_box(model, color, conf):
    """지금 YOLO 모델이 찾은 것 중 신뢰도가 가장 높은 물체 → (박스, 클래스 번호, 신뢰도). 없으면 (None, None, None)"""
    r = model.predict(color, conf=conf, imgsz=640, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return None, None, None
    k = int(r.boxes.conf.argmax())
    return [float(v) for v in r.boxes.xyxy[k].tolist()], int(r.boxes.cls[k]), float(r.boxes.conf[k])


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def report(path):
    """auto_check.csv → YOLO가 우리 사진에서 무엇을 어떻게 틀렸는지 요약"""
    if not os.path.exists(path):
        print("아직 기록이 없어요:", path, "(--auto yolo 또는 both로 라벨링하면 생겨요)")
        return
    rows = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows[r["file"]] = r                             # 같은 사진을 다시 했으면 마지막 기록만
    rows = [r for r in rows.values() if r["yolo_cls"] != ""]   # YOLO를 돌린 사진만
    n = len(rows)
    if n == 0:
        print("YOLO를 돌린 기록이 없어요.")
        return
    found = [r for r in rows if r["yolo_cls"] != "none"]
    ok_box = [r for r in found if float(r["auto_iou"]) >= 0.7]
    off_box = [r for r in found if float(r["auto_iou"]) < 0.5]
    cls_ok = [r for r in ok_box if r["yolo_cls"] == r["human_cls"]]
    print(f"\n[지금 YOLO 모델이 우리 사진에서 어땠나]  사진 {n}장 (사람이 정한 라벨과 비교)")
    print(f"  1. 물체를 아예 못 찾음      {n - len(found):4d}장 ({100 * (n - len(found)) / n:4.0f}%)")
    print(f"  2. 찾았지만 위치가 빗나감   {len(off_box):4d}장 ({100 * len(off_box) / n:4.0f}%)  ← 뒤의 다른 물체나 배경을 잡음")
    print(f"  3. 위치는 맞음 (IoU≥0.7)    {len(ok_box):4d}장 ({100 * len(ok_box) / n:4.0f}%)")
    if ok_box:
        print(f"     └ 그중 클래스도 맞음     {len(cls_ok):4d}장 ({100 * len(cls_ok) / len(ok_box):4.0f}%)  ← 종류 구분 실력")
    print("\n  사람이 정한 클래스별 (장수 / 못 찾음 / 위치 맞고 클래스도 맞음)")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["human_cls"]].append(r)
    for c in sorted(by):
        rs = by[c]
        nf = sum(r["yolo_cls"] == "none" for r in rs)
        good = sum(r["yolo_cls"] == c and r["auto_iou"] != "" and float(r["auto_iou"]) >= 0.7 for r in rs)
        print(f"    {c:9s} {len(rs):4d} / {nf:4d} / {good:4d}")
    wrong = collections.Counter((r["human_cls"], r["yolo_cls"]) for r in ok_box if r["yolo_cls"] != r["human_cls"])
    if wrong:
        print("\n  가장 많이 헷갈린 것 (정답 → 모델 예측)")
        for (h, y), k in wrong.most_common(6):
            print(f"    {h:9s} → {y:9s} {k:4d}장")
    confs = [float(r["yolo_conf"]) for r in found]
    if confs:
        print(f"\n  모델 신뢰도 평균 {np.mean(confs):.2f} (0.5 미만이면 모델이 자신 없어하는 것)")


# ---------- 화면 ----------
def put(img, text, org, scale=0.6):
    """어두운 띠 위에 흰 글자 (영문만)"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, 1)
    x, y = org
    y0, y1 = max(y - th - 6, 0), min(y + base + 4, img.shape[0])
    x0, x1 = max(x - 5, 0), min(x + tw + 5, img.shape[1])
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.putText(img, text, org, font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def render(color, s, mask, poly, box, pos, neg, cls, header, msg, drag):
    view = cv2.resize(color, (round(color.shape[1] * s), round(color.shape[0] * s)), interpolation=cv2.INTER_AREA)
    col = COLORS[cls] if cls is not None else (255, 255, 255)
    if mask is not None:
        md = cv2.resize(mask.astype(np.uint8), (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        over = view.copy()
        over[md] = col
        view = cv2.addWeighted(over, 0.45, view, 0.55, 0)
    if poly is not None:
        cv2.polylines(view, [np.round(poly * s).astype(np.int32)], True, col, 2)
    if box is not None:
        x1, y1, x2, y2 = (int(round(v * s)) for v in box)
        cv2.rectangle(view, (x1, y1), (x2, y2), (255, 255, 255), 1)
    for p in pos:
        cv2.circle(view, (int(p[0] * s), int(p[1] * s)), 6, (0, 255, 0), -1)
    for p in neg:
        cv2.circle(view, (int(p[0] * s), int(p[1] * s)), 6, (0, 0, 255), -1)
    if drag is not None:
        cv2.rectangle(view, drag[0], drag[1], (0, 255, 255), 2)
    put(view, header, (10, 26), 0.6)
    if msg:
        put(view, msg, (10, view.shape[0] - 14), 0.7)
    return view


def main():
    ap = argparse.ArgumentParser(description="물체 하나짜리 사진 SAM 반자동 라벨링")
    ap.add_argument("--dir", default="cam_" + time.strftime("%m%d"))
    ap.add_argument("--sam", default="mobile_sam.pt")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--step", type=int, default=1, help="장면마다 N장 중 1장만 (기본 1 = 전부)")
    ap.add_argument("--auto", choices=["depth", "yolo", "both"], default="depth")
    ap.add_argument("--yolo", default="best_aihub_v1.pt")
    ap.add_argument("--yolo-conf", type=float, default=0.10)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    check_path = os.path.join(args.dir, "auto_check.csv")
    if args.report:
        report(check_path)
        return 0

    color_dir, depth_dir = os.path.join(args.dir, "color"), os.path.join(args.dir, "depth")
    lbl_dir = os.path.join(args.dir, "labels")
    os.makedirs(lbl_dir, exist_ok=True)
    names = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(color_dir, "*.jpg")))
    if args.step > 1:                                      # 사진 번호(맨 끝 숫자)가 1, 1+N, 1+2N … 인 것만
        def shot_no(n):
            t = n.rsplit("_", 1)[-1]
            return int(t) if t.isdigit() else 1
        names = [n for n in names if tag_of(n) == "BG" or (shot_no(n) - 1) % args.step == 0]
    if not names:
        print("사진이 없어요:", color_dir)
        return 1
    skip_path = os.path.join(args.dir, "skipped.txt")      # labels 폴더 밖에 둠 (YOLO가 라벨로 오해하지 않게)
    skipped = set(open(skip_path, encoding="utf-8").read().split()) if os.path.exists(skip_path) else set()
    log_path = os.path.join(args.dir, "labels_log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(["file", "class", "prompt", "time"])
    cls_of_scene = load_notes(os.path.join(args.dir, "shots.csv"))
    print(f"사진 {len(names)}장 | note에서 클래스를 읽은 장면 {len(cls_of_scene)}개 | SAM: {args.sam}")

    from ultralytics import SAM
    sam = SAM(args.sam)
    det = None
    if args.auto in ("yolo", "both"):
        if not os.path.exists(args.yolo):
            print("YOLO 모델이 없어요:", args.yolo, "→ --yolo 경로 확인")
            return 1
        from ultralytics import YOLO
        det = YOLO(args.yolo)
        det_names = [det.names[k] for k in sorted(det.names)]
        print("자동 박스: YOLO", args.yolo, "(못 찾으면 Depth)" if args.auto == "both" else "")
    if not os.path.exists(check_path):
        with open(check_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(["file", "auto_src", "yolo_cls", "yolo_conf", "human_cls", "auto_iou", "prompt"])

    def save_skipped():
        with open(skip_path, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(skipped)))

    def log(name, cls, prompt):
        with open(log_path, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow([name, "" if cls is None else NAMES[cls], prompt, time.strftime("%H:%M:%S")])

    def done(name):
        return (os.path.exists(os.path.join(lbl_dir, name + ".txt")) or name in skipped) and not args.redo

    ui = {"down": None, "cur": None, "box": None, "pos": [], "neg": [], "dirty": False, "s": 1.0}

    def on_mouse(event, x, y, flags, param):
        s = ui["s"]
        if event == cv2.EVENT_LBUTTONDOWN:
            ui["down"], ui["cur"] = (x, y), (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and ui["down"] is not None:
            ui["cur"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and ui["down"] is not None:
            (x0, y0), ui["down"] = ui["down"], None
            if abs(x - x0) + abs(y - y0) > 10:              # 드래그 = 새 박스 (점은 지움)
                ui["box"] = [min(x0, x) / s, min(y0, y) / s, max(x0, x) / s, max(y0, y) / s]
                ui["pos"], ui["neg"] = [], []
            else:                                           # 클릭 = 물체 점
                ui["pos"].append((x / s, y / s))
            ui["dirty"] = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            ui["neg"].append((x / s, y / s))
            ui["dirty"] = True

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    i, n_new, quit_all = 0, 0, False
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
        if tag_of(name) == "BG":                           # 빈 배경 = 물체 없음 = 빈 라벨
            write_label(lbl_path, None, None, W, H)
            log(name, None, "empty")
            n_new += 1
            i += 1
            continue

        dp = os.path.join(depth_dir, name + ".png")
        depth = imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) if os.path.exists(dp) else None
        ybox = ycls = yconf = None
        if det is not None:
            ybox, ycls, yconf = yolo_box(det, color, args.yolo_conf)
        if ybox is not None:
            start, auto_src = ybox, "yolo"
        elif args.auto in ("depth", "both"):
            start = depth_box(depth)
            auto_src = "depth" if start is not None else "none"
        else:
            start, auto_src = None, "none"
        ui.update(s=DISP_W / W, box=start, pos=[], neg=[], down=None, cur=None, dirty=True)
        auto_box = list(ui["box"]) if ui["box"] is not None else None
        if det is None:
            yinfo = ""
        elif ycls is None:
            yinfo = "  yolo: none"
        else:
            yinfo = f"  yolo: {det_names[ycls] if ycls < len(det_names) else ycls} {yconf:.2f}"
        prompt, mask, poly, msg = "auto", None, None, ""
        key_scene = scene_key(name)

        while True:
            if ui["dirty"]:
                ui["dirty"] = False
                mask = run_sam(sam, color, ui["box"], ui["pos"], ui["neg"])
                poly = mask_to_poly(mask)
                used = []
                if ui["box"] is not None and ui["box"] != auto_box:
                    used.append("box")
                if ui["pos"] or ui["neg"]:
                    used.append("points")
                prompt = "+".join(used) or "auto"
                if poly is None:
                    msg = "no mask: drag a box around the object"
                elif msg.startswith("no mask"):
                    msg = ""                               # 다시 잡히면 예전 경고는 지움
            cls = cls_of_scene.get(key_scene)
            header = (f"{i + 1}/{len(names)}  {name}  class: " + (NAMES[cls] if cls is not None else "? press 0-5")
                      + f"  [{prompt}]" + yinfo)
            drag = (ui["down"], ui["cur"]) if ui["down"] is not None else None
            cv2.imshow(WIN, render(color, ui["s"], mask, poly, ui["box"], ui["pos"], ui["neg"], cls, header, msg, drag))
            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                key = ord("q")
            if key == 255:
                continue
            msg = ""
            if key in (13, 32):                            # Enter / SPACE = 저장
                if cls is None:
                    msg = "set class first: press 0-5"
                elif poly is None:
                    msg = "no mask: drag a box around the object"
                else:
                    write_label(lbl_path, cls, poly, W, H)
                    skipped.discard(name)
                    save_skipped()
                    log(name, cls, prompt)
                    final_box = [poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()]
                    with open(check_path, "a", newline="", encoding="utf-8-sig") as f:
                        csv.writer(f).writerow([
                            name, auto_src,
                            "" if det is None else ("none" if ycls is None else
                                                    (det_names[ycls] if ycls < len(det_names) else ycls)),
                            "" if yconf is None else f"{yconf:.3f}",
                            NAMES[cls],
                            "" if ybox is None else f"{box_iou(ybox, final_box):.3f}",
                            prompt])
                    n_new += 1
                    i += 1
                    break
            elif ord("0") <= key <= ord("5"):
                cls_of_scene[key_scene] = key - ord("0")
            elif key == ord("r"):
                ui.update(box=auto_box, pos=[], neg=[], dirty=True)
                prompt = "auto"
            elif key == ord("x"):
                skipped.add(name)
                save_skipped()
                if os.path.exists(lbl_path):
                    os.remove(lbl_path)
                log(name, None, "skipped")
                i += 1
                break
            elif key == ord("b"):                          # 이전 사진 (빈 배경은 건너뛰고)
                j = i - 1
                while j >= 0 and tag_of(names[j]) == "BG":
                    j -= 1
                if j < 0:
                    msg = "this is the first photo"
                    continue
                prev = os.path.join(lbl_dir, names[j] + ".txt")
                if os.path.exists(prev):
                    os.remove(prev)
                    n_new = max(0, n_new - 1)
                skipped.discard(names[j])
                save_skipped()
                i = j
                break
            elif key in (ord("q"), 27):
                quit_all = True
                break

    cv2.destroyAllWindows()
    labeled = glob.glob(os.path.join(lbl_dir, "*.txt"))
    cnt = {}
    for p in labeled:
        with open(p) as f:
            v = f.readline().split()
        k = NAMES[int(v[0])] if v else "empty(BG)"
        cnt[k] = cnt.get(k, 0) + 1
    print(f"이번에 저장 {n_new}장 | 전체 라벨 {len(labeled)}장 | 뺀 사진 {len(skipped)}장 | 남은 사진 "
          f"{sum(1 for n in names if not done(n))}장")
    print("클래스별:", dict(sorted(cnt.items())))
    if det is not None:
        report(check_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
