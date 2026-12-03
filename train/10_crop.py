"""10_crop.py  -  검은 트레이(매트) 영역만 잘라서 새 폴더로 복사 + 지금까지 만든 라벨도 같이 변환

원본은 그대로 두고 새 폴더(--dst)에 만들어요. 라벨링을 이어서 하면 돼요.

하는 일
  1. 자를 영역 정하기   사진이 한 장 뜨면 마우스로 드래그 → Enter (또는 SPACE).  roi.json 에 저장돼요.
                         다음부터는 roi.json 을 그대로 써요.  직접 숫자로 줄 수도 있어요: --roi 80,30,1160,690
  2. color / depth 자르기  RGB와 Depth를 똑같은 영역으로 자름 (정렬 유지, Depth는 mm 값 그대로)
  3. 라벨 변환          labels/*.txt 를 잘린 사진 기준 좌표로 바꿈
                         - 잘린 경계에 걸친 물체는 경계까지만 남김
                         - 물체의 절반 이상이 잘려 나간 것은 라벨에서 뺌 (목록은 crop_report.csv)
  4. camera.json        cx, cy 를 잘린 만큼 옮기고 crop_roi 를 기록 (RANSAC · 높이 계산용)
  5. 그 밖의 파일       shots.csv · labels_log.csv · skipped.txt 복사

실행 (trash 폴더에서)
  python 10_crop.py --src cam_1130 --dst cam_1130_crop
  python 05b_label_multi.py --dir cam_1130_crop --sam mobile_sam.pt --auto depth --step 3   # 이어서 라벨링

주의
  - 같은 영역(roi)으로 모든 사진을 자르므로, 트레이가 많이 움직인 사진은 가장자리 물체가 잘릴 수 있어요.
  - 나중에 추론할 때도 같은 영역으로 잘라서 모델에 넣어야 해요 (roi.json 을 같이 보관하세요).
  - auto_check_multi.csv · objects.csv 같은 통계 파일은 복사하지 않아요 (좌표가 달라져서 틀려요).
"""
import argparse, csv, glob, json, os, shutil
import cv2
import numpy as np


def imread(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), flags)


def imwrite(p, img, ext):
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError("저장 실패: " + p)
    buf.tofile(p)


def pick_roi(img):
    h, w = img.shape[:2]
    scale = min(1.0, 1280 / w, 720 / h)
    small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
    r = cv2.selectROI("자를 영역: 드래그 후 Enter (취소 c)", small, showCrosshair=False)
    cv2.destroyAllWindows()
    x, y, bw, bh = r
    if bw < 10 or bh < 10:
        return None
    return [int(x / scale), int(y / scale), int((x + bw) / scale), int((y + bh) / scale)]


def convert_label(lines, W, H, roi, min_keep=0.5, min_area=30):
    """YOLO-seg 라벨 줄들 → 잘린 좌표계 줄들. 반환: (새 줄 목록, 뺀 개수, 잘려서 줄어든 개수)"""
    x0, y0, x1, y1 = roi
    cw, ch = x1 - x0, y1 - y0
    out, dropped, shrunk = [], 0, 0
    for ln in lines:
        t = ln.split()
        if len(t) < 7:
            continue
        cls = t[0]
        pts = np.array(t[1:], dtype=np.float64).reshape(-1, 2) * [W, H]
        full = np.zeros((H, W), np.uint8)
        cv2.fillPoly(full, [np.round(pts).astype(np.int32)], 1)
        a_full = int(full.sum())
        part = full[y0:y1, x0:x1]
        a_part = int(part.sum())
        if a_full == 0 or a_part < min_area or a_part < min_keep * a_full:
            dropped += 1
            continue
        if a_part < 0.98 * a_full:
            shrunk += 1
        cs, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        eps = 0.003 * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(c) < 3:
            dropped += 1
            continue
        flat = " ".join(f"{px / cw:.6f} {py / ch:.6f}" for px, py in c)
        out.append(f"{cls} {flat}")
    return out, dropped, shrunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--roi", default=None, help="x0,y0,x1,y1 (픽셀). 없으면 roi.json 또는 마우스로 고름")
    ap.add_argument("--pick", type=int, default=None, help="영역 고를 때 보여 줄 사진 번호(정렬 순서, 기본: 가운데)")
    a = ap.parse_args()

    color_files = sorted(glob.glob(os.path.join(a.src, "color", "*.jpg")))
    if not color_files:
        raise SystemExit(f"{a.src}\\color 에 jpg 가 없어요")
    os.makedirs(a.dst, exist_ok=True)
    roi_path = os.path.join(a.dst, "roi.json")

    first = imread(color_files[0])
    H, W = first.shape[:2]

    if a.roi:
        roi = [int(v) for v in a.roi.split(",")]
    elif os.path.exists(roi_path):
        roi = json.load(open(roi_path))["roi"]
        print("저장된 roi 사용:", roi)
    else:
        k = a.pick if a.pick is not None else len(color_files) // 2
        roi = pick_roi(imread(color_files[min(k, len(color_files) - 1)]))
        if roi is None:
            raise SystemExit("영역을 고르지 않아 끝냈어요")
    x0, y0, x1, y1 = roi
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    roi = [x0, y0, x1, y1]
    if x1 - x0 < 50 or y1 - y0 < 50:
        raise SystemExit(f"영역이 너무 작아요: {roi}")
    json.dump({"roi": roi, "src_size": [W, H], "src": a.src}, open(roi_path, "w"))
    print(f"자를 영역 {roi}  →  {x1 - x0} x {y1 - y0}  (원본 {W} x {H})")

    for sub in ("color", "depth", "labels"):
        os.makedirs(os.path.join(a.dst, sub), exist_ok=True)

    n_img = n_depth = 0
    for p in color_files:
        stem = os.path.splitext(os.path.basename(p))[0]
        img = imread(p)
        imwrite(os.path.join(a.dst, "color", stem + ".jpg"), img[y0:y1, x0:x1], ".jpg")
        n_img += 1
        dp = os.path.join(a.src, "depth", stem + ".png")
        if os.path.exists(dp):
            d = imread(dp, cv2.IMREAD_UNCHANGED)
            if d is not None and d.shape[:2] == (H, W):
                imwrite(os.path.join(a.dst, "depth", stem + ".png"), d[y0:y1, x0:x1], ".png")
                n_depth += 1
            elif d is not None:
                print("  ! depth 크기가 달라 건너뜀:", stem, d.shape)
    print(f"color {n_img}장, depth {n_depth}장 잘라 저장")

    rep = []
    tot_in = tot_out = 0
    for lp in sorted(glob.glob(os.path.join(a.src, "labels", "*.txt"))):
        stem = os.path.splitext(os.path.basename(lp))[0]
        lines = [l for l in open(lp, encoding="utf-8").read().splitlines() if l.strip()]
        new, dropped, shrunk = convert_label(lines, W, H, roi)
        open(os.path.join(a.dst, "labels", stem + ".txt"), "w", encoding="utf-8").write("\n".join(new) + ("\n" if new else ""))
        tot_in += len(lines)
        tot_out += len(new)
        if dropped or shrunk:
            rep.append([stem, len(lines), len(new), dropped, shrunk])
    with open(os.path.join(a.dst, "crop_report.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "orig_objects", "kept", "dropped(mostly_outside)", "clipped"])
        w.writerows(rep)
    print(f"라벨 {tot_in}개 → {tot_out}개 변환 (영향받은 사진 {len(rep)}장, 자세한 건 crop_report.csv)")
    if tot_in - tot_out:
        print(f"  ! 영역 밖으로 거의 나가서 뺀 물체 {tot_in - tot_out}개: 이런 사진은 라벨이 비는 물체가 있을 수 있으니 확인하세요")

    for name in ("shots.csv", "labels_log.csv", "skipped.txt"):
        sp = os.path.join(a.src, name)
        if os.path.exists(sp):
            shutil.copy2(sp, os.path.join(a.dst, name))

    cj = os.path.join(a.src, "camera.json")
    if os.path.exists(cj):
        cam = json.load(open(cj, encoding="utf-8"))
        for k in ("cx", "ppx"):
            if k in cam:
                cam[k] = cam[k] - x0
        for k in ("cy", "ppy"):
            if k in cam:
                cam[k] = cam[k] - y0
        for k, v in (("width", x1 - x0), ("height", y1 - y0)):
            if k in cam:
                cam[k] = v
        cam["crop_roi"] = roi
        json.dump(cam, open(os.path.join(a.dst, "camera.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("camera.json: cx, cy 이동 + crop_roi 기록")
    print(f"\n끝. 이어서 라벨링:  python 05b_label_multi.py --dir {a.dst} --sam mobile_sam.pt --auto depth --step 3")


if __name__ == "__main__":
    main()
