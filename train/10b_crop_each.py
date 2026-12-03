"""10b_crop_each.py  -  사진을 한 장씩 보면서 직접 자르기 (창이 꺼지지 않고 다음 사진이 계속 나와요)

사진마다 마우스로 영역을 드래그 → Enter 로 저장 → 다음 사진이 바로 열려요.
원본은 그대로, 잘린 사진·Depth·변환된 라벨은 새 폴더(--dst)에 저장돼요.

키 (영어 입력 상태에서)
  드래그         자를 영역 정하기 (다시 드래그하면 새로 정함)
  Enter / Space  지금 영역으로 저장하고 다음 사진
                 (처음 열릴 때 '바로 앞 사진의 영역'이 이미 그려져 있어서, 같으면 Enter 만 누르면 돼요)
  f              자르지 않고 원본 그대로 저장
  n              이 사진은 건너뛰기 (저장 안 함)
  b              바로 앞 사진으로 돌아가 다시 자르기
  q / Esc        끝내기 (저장한 것은 그대로, 다시 실행하면 이어서)

실행 (trash 폴더에서)
  python 10b_crop_each.py --src cam_1130 --dst cam_1130_crop2
  python 10b_crop_each.py --src cam_1130 --dst cam_1130_crop2 --step 3     # 3장마다 1장만 (라벨링 --step 3 과 같은 사진)
  python 10b_crop_each.py --src cam_1130 --dst cam_1130_crop2 --redo       # 이미 자른 사진도 다시

저장되는 것
  dst/color, dst/depth       잘린 사진 (RGB·Depth는 같은 영역)
  dst/labels                 원본 labels/ 가 있으면 잘린 좌표로 변환 (절반 넘게 잘린 물체는 뺌)
  dst/crop_rois.csv          사진마다 자른 영역 (x0,y0,x1,y1)  ← 나중에 높이 계산·추론에 필요, 지우지 마세요
  dst/shots.csv 등           복사

주의
  - 사진마다 크기가 달라져요. YOLO 학습·05b 라벨링은 크기가 달라도 괜찮아요.
  - Depth 높이 계산(RANSAC)을 할 때는 crop_rois.csv 의 x0,y0 만큼 카메라 중심(cx,cy)을 옮겨야 해요.
"""
import argparse, csv, glob, os, shutil
import cv2
import numpy as np


def imread(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), flags)


def imwrite(p, img, ext):
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError("저장 실패: " + p)
    buf.tofile(p)


def convert_label(lines, W, H, roi, min_keep=0.5, min_area=30):
    """YOLO-seg 라벨 줄 → 잘린 좌표계 줄. 반환: (새 줄, 뺀 개수)"""
    x0, y0, x1, y1 = roi
    cw, ch = x1 - x0, y1 - y0
    out, dropped = [], 0
    for ln in lines:
        t = ln.split()
        if len(t) < 7:
            continue
        pts = np.array(t[1:], dtype=np.float64).reshape(-1, 2) * [W, H]
        full = np.zeros((H, W), np.uint8)
        cv2.fillPoly(full, [np.round(pts).astype(np.int32)], 1)
        a_full = int(full.sum())
        part = full[y0:y1, x0:x1]
        a_part = int(part.sum())
        if a_full == 0 or a_part < min_area or a_part < min_keep * a_full:
            dropped += 1
            continue
        cs, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 0.003 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(c) < 3:
            dropped += 1
            continue
        out.append(t[0] + " " + " ".join(f"{px / cw:.6f} {py / ch:.6f}" for px, py in c))
    return out, dropped


def save_one(src, dst, stem, roi):
    """한 장을 roi 로 잘라 저장(색·Depth·라벨). roi=None 이면 원본 그대로. 반환: (실제 roi, 뺀 라벨 수)"""
    img = imread(os.path.join(src, "color", stem + ".jpg"))
    H, W = img.shape[:2]
    if roi is None:
        roi = [0, 0, W, H]
    x0, y0, x1, y1 = [int(v) for v in roi]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    roi = [x0, y0, x1, y1]
    imwrite(os.path.join(dst, "color", stem + ".jpg"), img[y0:y1, x0:x1], ".jpg")
    dp = os.path.join(src, "depth", stem + ".png")
    if os.path.exists(dp):
        d = imread(dp, cv2.IMREAD_UNCHANGED)
        if d is not None and d.shape[:2] == (H, W):
            imwrite(os.path.join(dst, "depth", stem + ".png"), d[y0:y1, x0:x1], ".png")
    dropped = 0
    lp = os.path.join(src, "labels", stem + ".txt")
    if os.path.exists(lp):
        lines = [l for l in open(lp, encoding="utf-8").read().splitlines() if l.strip()]
        new, dropped = convert_label(lines, W, H, roi)
        open(os.path.join(dst, "labels", stem + ".txt"), "w", encoding="utf-8").write("\n".join(new) + ("\n" if new else ""))
    return roi, dropped, (W, H)


class Picker:
    """창 하나를 계속 열어 두고 드래그로 영역을 고르는 도구"""

    def __init__(self, title):
        self.title = title
        self.p0 = self.p1 = None
        self.drag = False
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(title, self.on_mouse)

    def on_mouse(self, ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.p0, self.p1, self.drag = (x, y), (x, y), True
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag:
            self.p1 = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and self.drag:
            self.p1, self.drag = (x, y), False

    def rect(self):
        if self.p0 is None:
            return None
        x0, x1 = sorted([self.p0[0], self.p1[0]])
        y0, y1 = sorted([self.p0[1], self.p1[1]])
        return [x0, y0, x1, y1]

    def alive(self):
        try:
            return cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False


def ask_roi(pk, img, header, init_roi, scale):
    """반환: ('save', roi) | ('full', None) | ('skip', None) | ('back', None) | ('quit', None)"""
    h, w = img.shape[:2]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img
    if init_roi:
        pk.p0 = (int(init_roi[0] * scale), int(init_roi[1] * scale))
        pk.p1 = (int(init_roi[2] * scale), int(init_roi[3] * scale))
    else:
        pk.p0 = pk.p1 = None
    pk.drag = False
    while True:
        view = small.copy()
        r = pk.rect()
        if r and r[2] - r[0] > 2 and r[3] - r[1] > 2:
            dim = (view * 0.35).astype(np.uint8)
            dim[r[1]:r[3], r[0]:r[2]] = view[r[1]:r[3], r[0]:r[2]]
            view = dim
            cv2.rectangle(view, (r[0], r[1]), (r[2], r[3]), (0, 255, 255), 2)
            txt = f"{int((r[2] - r[0]) / scale)} x {int((r[3] - r[1]) / scale)}"
            cv2.putText(view, txt, (r[0] + 6, max(18, r[1] + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.rectangle(view, (0, 0), (view.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(view, header, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(pk.title, view)
        k = cv2.waitKey(30) & 0xFF
        if not pk.alive():
            return "quit", None
        if k in (13, 32):
            r = pk.rect()
            if r is None or r[2] - r[0] < 50 * scale or r[3] - r[1] < 50 * scale:
                continue                                     # 영역이 없거나 너무 작으면 무시
            return "save", [int(r[0] / scale), int(r[1] / scale), int(r[2] / scale), int(r[3] / scale)]
        if k in (ord("f"), ord("F")):
            return "full", None
        if k in (ord("n"), ord("N")):
            return "skip", None
        if k in (ord("b"), ord("B")):
            return "back", None
        if k in (ord("q"), ord("Q"), 27):
            return "quit", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--step", type=int, default=1, help="N장마다 1장 (기본 1 = 전부)")
    ap.add_argument("--redo", action="store_true", help="이미 자른 사진도 다시")
    a = ap.parse_args()

    names = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(a.src, "color", "*.jpg")))
    if not names:
        raise SystemExit(f"{a.src}\\color 에 jpg 가 없어요")
    names = names[::max(1, a.step)]
    for sub in ("color", "depth", "labels"):
        os.makedirs(os.path.join(a.dst, sub), exist_ok=True)
    for f in ("shots.csv", "labels_log.csv", "skipped.txt", "camera.json"):
        sp, dp = os.path.join(a.src, f), os.path.join(a.dst, f)
        if os.path.exists(sp) and not os.path.exists(dp):
            shutil.copy2(sp, dp)

    roi_csv = os.path.join(a.dst, "crop_rois.csv")
    new_file = not os.path.exists(roi_csv)
    rois = {}
    if not new_file:
        for r in csv.DictReader(open(roi_csv, encoding="utf-8-sig")):
            rois[r["file"]] = [int(r[k]) for k in ("x0", "y0", "x1", "y1")]
    fh = open(roi_csv, "a", newline="", encoding="utf-8-sig")
    cw = csv.writer(fh)
    if new_file:
        cw.writerow(["file", "x0", "y0", "x1", "y1", "src_w", "src_h"])

    todo = [n for n in names if a.redo or not os.path.exists(os.path.join(a.dst, "color", n + ".jpg"))]
    print(f"전체 {len(names)}장 중 할 사진 {len(todo)}장 (이미 한 {len(names) - len(todo)}장 건너뜀)")
    if not todo:
        return

    pk = Picker("Crop each (drag, Enter save, f full, n skip, b back, q quit)")
    last = next(iter(reversed(list(rois.values()))), None)
    i, done, dropped_total, order = 0, 0, 0, []
    while 0 <= i < len(todo):
        stem = todo[i]
        img = imread(os.path.join(a.src, "color", stem + ".jpg"))
        if img is None:
            print("읽기 실패:", stem)
            i += 1
            continue
        h, w = img.shape[:2]
        scale = min(1.0, 1400 / w, 800 / h)
        init = rois.get(stem) or last
        hdr = f"{i + 1}/{len(todo)} {stem}   Enter save | f full | n skip | b back | q quit"
        act, roi = ask_roi(pk, img, hdr, init, scale)
        if act == "quit":
            break
        if act == "skip":
            i += 1
            continue
        if act == "back":
            i = max(0, i - 1)
            continue
        use = roi if act == "save" else None
        real, dropped, (W, H) = save_one(a.src, a.dst, stem, use)
        rois[stem] = real
        last = real
        cw.writerow([stem] + real + [W, H])
        fh.flush()
        done += 1
        dropped_total += dropped
        i += 1
    cv2.destroyAllWindows()
    fh.close()
    print(f"끝. 이번에 {done}장 저장" + (f", 잘려서 뺀 라벨 {dropped_total}개" if dropped_total else ""))
    print(f"이어서 라벨링: python 05b_label_multi.py --dir {a.dst} --sam mobile_sam.pt --auto depth --step 1")


if __name__ == "__main__":
    main()
