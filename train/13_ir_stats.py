"""실험 · 투명 페트 vs 유리가 IR / Depth 숫자로 갈리는지 '분류기 만들기 전에' 확인하는 스크립트.

04_capture.py 로 IR까지 저장한 폴더(cam_XXXX/ 안에 color, depth, ir, depth_raw, camera.json)를 읽는다.
병 하나를 고르면 IR 밝기 · 테두리 밝기 · Depth 측정 실패 비율 같은 숫자를 출력하고 CSV에 한 줄 쌓는다.
페트 몇 개, 유리 몇 개를 쌓은 뒤 --summary 로 두 그룹이 얼마나 떨어져 있는지 본다.

실행 예:
  python 13_ir_stats.py --root cam_1209 --name A_s001_L0_01 --label pet
      → IR 화면이 뜨면 병 주위를 마우스로 박스 → Enter (취소는 c)
  python 13_ir_stats.py --root cam_1209 --name A_s001_L0_01 --label glass --bbox 300,200,380,330
      → 박스를 숫자로 (기본: IR 화면 좌표)
  python 13_ir_stats.py --root cam_1209 --name A_s001_L0_01 --label pet --grid color
      → Color 사진 위에서 박스 고르기 (IR을 Color 시점으로 옮겨서 계산)
  python 13_ir_stats.py --root cam_1209 --name A_s001_L0_01 --label pet --mask m.png
      → Color 크기 마스크(흰색 = 병) 사용. 라벨링한 폴리곤을 마스크로 만들었을 때
  python 13_ir_stats.py --summary cam_1209/ir_stats.csv
      → 라벨(pet / glass)별 평균 ± 표준편차, 두 그룹이 얼마나 갈리는지(Cohen's d) 출력

출력 숫자 (박스/마스크 안 = 병, 바깥 띠 = 바로 옆 바닥):
  ir_mean, ir_std    병 안 IR 평균 · 표준편차 (반사가 고르면 std 작음)
  ir_ratio           병 안 IR 평균 / 바닥 IR 평균  → 카메라 노출 차이를 없앤 '상대 밝기'
  edge_ratio         병 테두리 띠 IR 평균 / 병 안쪽 IR 평균 (유리는 두꺼워 테두리가 더 밝을 수도 → 확인 대상)
  grad_ratio         병 안 IR 경계 세기(Sobel) / 바닥 경계 세기
  hot_frac           병 안에서 바닥보다 2배 이상 밝은 점 비율 (반짝이는 반사)
  depth_invalid      병 안 Depth 측정 실패(0) 비율 (투명할수록 ToF가 실패하거나 바닥을 봄)
  height_mm          바닥 Depth 중앙값 - 병 Depth 중앙값 (투명해서 바닥을 보면 실제 높이보다 작게 나옴)

주의: 이건 '갈리는지 보는' 실험이다. IR로 구분된다는 보장은 없다.
      박스로 고르면 병 바깥 바닥도 섞이므로 박스를 병에 딱 맞게 그릴 것. 마스크가 더 정확.
      --grid color 는 렌즈 왜곡을 무시하고, Depth가 없는 점은 주변 바닥 깊이로 채워 옮기므로 몇 픽셀 어긋날 수 있다.
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

FIELDS = ["name", "label", "grid", "area_px", "ir_mean", "ir_std", "bg_mean", "ir_ratio", "edge_ratio",
          "grad_ratio", "hot_frac", "depth_invalid", "height_mm"]
KEY_FEATURES = ["ir_ratio", "ir_std", "edge_ratio", "grad_ratio", "hot_frac", "depth_invalid", "height_mm"]


def imread(path, flags=cv2.IMREAD_UNCHANGED):
    """한글 경로에서도 읽히게 fromfile + imdecode"""
    if not os.path.exists(path):
        sys.exit(f"파일 없음: {path}")
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def to_view(img):
    """16비트 IR → 8비트 회색 (상위 1%를 255로)"""
    hi = float(np.percentile(img, 99)) or 1.0
    return np.clip(img.astype(np.float32) * (255.0 / hi), 0, 255).astype(np.uint8)


def parse_box(text):
    x1, y1, x2, y2 = [int(v) for v in text.split(",")]
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def box_mask(shape, box):
    m = np.zeros(shape[:2], np.uint8)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = 255
    return m


def select_box(img, title):
    print("마우스로 병 주위를 드래그 → Enter (또는 Space). 취소 c")
    x, y, w, h = cv2.selectROI(title, img, showCrosshair=True)
    cv2.destroyWindow(title)
    if w == 0 or h == 0:
        sys.exit("박스를 고르지 않아 종료")
    return x, y, x + w, y + h


def ir_to_color_grid(ir, depth_raw, cam, color_hw):
    """IR(Depth 카메라 시점) → Color 시점으로 옮김. 각 IR 점을 Depth로 3D로 올린 뒤 Color 카메라에 다시 찍는다.

    Depth가 0인 점(투명 병에서 흔함)은 전체 유효 Depth 중앙값(≈ 바닥)으로 채워서 옮긴다 → 병 위에서 몇 픽셀 어긋날 수 있음.
    """
    if "depth_intrinsic" not in cam or "depth_to_color" not in cam:
        sys.exit("camera.json 에 depth_intrinsic / depth_to_color 가 없음 → 새 04_capture.py 로 찍은 폴더인지 확인. "
                 "아니면 --grid ir 로 IR 화면에서 고르기")
    dk, R, t = cam["depth_intrinsic"], np.array(cam["depth_to_color"]["R"]), np.array(cam["depth_to_color"]["t_mm"])
    h, w = ir.shape
    z = depth_raw.astype(np.float32).ravel()
    valid = z > 0
    if not valid.any():
        sys.exit("depth_raw 가 전부 0 → IR을 Color로 옮길 수 없음. --grid ir 사용")
    z[~valid] = np.median(z[valid])
    v, u = np.mgrid[0:h, 0:w]
    u, v = u.ravel().astype(np.float32), v.ravel().astype(np.float32)
    P = np.stack([(u - dk["cx"]) / dk["fx"] * z, (v - dk["cy"]) / dk["fy"] * z, z])   # 3 x N (mm)
    Pc = R @ P + t.reshape(3, 1)
    ch, cw = color_hw
    sx, sy = cw / cam["width"], ch / cam["height"]          # camera.json 해상도와 저장 해상도가 다를 때 대비
    uc = np.round((Pc[0] / Pc[2] * cam["fx"] + cam["cx"]) * sx).astype(int)
    vc = np.round((Pc[1] / Pc[2] * cam["fy"] + cam["cy"]) * sy).astype(int)
    vals = ir.ravel().astype(np.float32)
    order = np.argsort(-Pc[2])                              # 먼 점부터 찍고 가까운 점이 덮어쓰게
    out = np.zeros((ch, cw), np.float32)
    hit = np.zeros((ch, cw), np.uint8)
    for du in (0, 1):                                       # Color가 더 촘촘해서 2x2로 찍어 구멍을 줄임
        for dv in (0, 1):
            uu, vv = uc[order] + du, vc[order] + dv
            ok = (uu >= 0) & (uu < cw) & (vv >= 0) & (vv < ch)
            out[vv[ok], uu[ok]] = vals[order][ok]
            hit[vv[ok], uu[ok]] = 1
    holes = (hit == 0).astype(np.uint8)
    if holes.any():
        out = cv2.inpaint(out, holes, 3, cv2.INPAINT_TELEA)
    out[holes.astype(bool) & (cv2.dilate(hit, np.ones((15, 15), np.uint8)) == 0)] = 0   # 아예 시야 밖은 0
    return out


def compute_stats(ir, depth, mask):
    """mask(255 = 병) 안/밖 숫자 계산. ir, depth 는 같은 시점 · 같은 크기."""
    m = mask > 0
    if m.sum() < 30:
        sys.exit("마스크가 너무 작음 (30픽셀 미만)")
    k = np.ones((3, 3), np.uint8)
    inner = cv2.erode(mask, k, iterations=5) > 0                  # 병 안쪽
    edge = m & ~inner                                             # 병 테두리 띠 (약 5픽셀)
    ring = (cv2.dilate(mask, k, iterations=20) > 0) & ~(cv2.dilate(mask, k, iterations=5) > 0)  # 바로 옆 바닥 띠
    ring &= ir > 0
    irf = ir.astype(np.float32)
    gx, gy = cv2.Sobel(irf, cv2.CV_32F, 1, 0), cv2.Sobel(irf, cv2.CV_32F, 0, 1)
    grad = np.hypot(gx, gy)

    def mean(a, sel):
        return float(a[sel].mean()) if sel.any() else float("nan")

    ir_mean, bg_mean = mean(irf, m), mean(irf, ring)
    inner_mean = mean(irf, inner) if inner.any() else ir_mean
    d_in, d_bg = depth[m], depth[ring]
    d_in_ok, d_bg_ok = d_in[d_in > 0], d_bg[d_bg > 0]
    height = float(np.median(d_bg_ok) - np.median(d_in_ok)) if d_in_ok.size and d_bg_ok.size else float("nan")
    return {
        "area_px": int(m.sum()),
        "ir_mean": ir_mean,
        "ir_std": float(irf[m].std()),
        "bg_mean": bg_mean,
        "ir_ratio": ir_mean / bg_mean if bg_mean > 0 else float("nan"),
        "edge_ratio": mean(irf, edge) / inner_mean if inner_mean > 0 else float("nan"),
        "grad_ratio": mean(grad, m) / mean(grad, ring) if mean(grad, ring) > 0 else float("nan"),
        "hot_frac": float((irf[m] > 2 * bg_mean).mean()) if bg_mean > 0 else float("nan"),
        "depth_invalid": float((d_in <= 0).mean()),
        "height_mm": height,
    }


def save_debug(path, view8, mask):
    """확인용 그림: IR 위에 병(초록)과 바닥 띠(파랑) 표시"""
    img = cv2.cvtColor(view8, cv2.COLOR_GRAY2BGR)
    k = np.ones((3, 3), np.uint8)
    ring = (cv2.dilate(mask, k, iterations=20) > 0) & ~(cv2.dilate(mask, k, iterations=5) > 0)
    img[ring] = (img[ring] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, (0, 255, 0), 1)
    cv2.imencode(".png", img)[1].tofile(path)


def summary(csv_path):
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)          # 값이 전부 nan인 칸 경고 숨김
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("CSV가 비어 있음")
    labels = sorted({r["label"] for r in rows})
    data = {lb: {k: np.array([float(r[k]) for r in rows if r["label"] == lb]) for k in KEY_FEATURES} for lb in labels}
    print(f"{'feature':<14}" + "".join(f"{lb + ' (n=' + str(sum(r['label'] == lb for r in rows)) + ')':>24}" for lb in labels)
          + ("   Cohen's d" if len(labels) == 2 else ""))
    for k in KEY_FEATURES:
        line = f"{k:<14}"
        for lb in labels:
            a = data[lb][k]
            line += f"{np.nanmean(a):>14.3f} ± {np.nanstd(a):<7.3f}"
        if len(labels) == 2:
            a, b = data[labels[0]][k], data[labels[1]][k]
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            if a.size > 1 and b.size > 1:
                pooled = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
                if pooled > 0:
                    line += f"   {(a.mean() - b.mean()) / pooled:+.2f}"
                else:
                    line += "   (두 그룹 모두 값이 하나로 고정)" if a.mean() != b.mean() else "   0"
            else:
                line += "   (값 부족)"
        print(line)
    if len(labels) == 2:
        print("\nCohen's d 읽는 법: |d| < 0.5 거의 안 갈림, 0.8 정도 꽤 갈림, 2 이상이면 숫자 하나로도 꽤 나뉨.")
        print("그룹당 최소 10개(물체를 바꿔서) 이상 쌓은 뒤 보고, 같은 병을 여러 장 찍은 건 부풀려질 수 있음에 주의.")


def main():
    ap = argparse.ArgumentParser(description="IR/Depth 통계로 투명 페트 vs 유리 갈리는지 확인")
    ap.add_argument("--root", help="촬영 폴더 (예: cam_1209)")
    ap.add_argument("--name", help="파일 이름 (확장자 없이, 예: A_s001_L0_01)")
    ap.add_argument("--label", default="", help="pet / glass 등 (요약 때 그룹 이름)")
    ap.add_argument("--grid", choices=["ir", "color"], default="ir", help="박스를 어느 화면 좌표로 고를지")
    ap.add_argument("--bbox", help="x1,y1,x2,y2 (--grid 좌표). 없으면 마우스로 고름")
    ap.add_argument("--mask", help="Color 크기 마스크 png (흰색 = 병). 주면 --grid color 로 계산")
    ap.add_argument("--csv", help="결과를 쌓을 CSV (기본: <root>/ir_stats.csv)")
    ap.add_argument("--summary", help="쌓인 CSV를 라벨별로 요약만 하고 끝")
    args = ap.parse_args()

    if args.summary:
        summary(args.summary)
        return 0
    if not args.root or not args.name:
        ap.error("--root 와 --name 이 필요 (또는 --summary)")

    p = lambda sub, ext: os.path.join(args.root, sub, args.name + ext)
    ir = imread(p("ir", ".png"))
    if args.mask:
        args.grid = "color"

    if args.grid == "ir":
        depth = imread(p("depth_raw", ".png"))
        view8 = to_view(ir)
        box = parse_box(args.bbox) if args.bbox else select_box(view8, "IR - pick bottle")
        mask = box_mask(ir.shape, box)
        ir_use = ir
    else:
        with open(os.path.join(args.root, "camera.json"), encoding="utf-8") as f:
            cam = json.load(f)
        color = imread(p("color", ".jpg"), cv2.IMREAD_COLOR)
        depth = imread(p("depth", ".png"))                        # Color에 정렬된 Depth
        ir_use = ir_to_color_grid(ir, imread(p("depth_raw", ".png")), cam, color.shape[:2])
        view8 = to_view(ir_use)
        if args.mask:
            mask = imread(args.mask, cv2.IMREAD_GRAYSCALE)
            if mask.shape != color.shape[:2]:
                sys.exit(f"마스크 크기 {mask.shape} ≠ Color 크기 {color.shape[:2]}")
            mask = np.where(mask > 127, 255, 0).astype(np.uint8)
        else:
            box = parse_box(args.bbox) if args.bbox else select_box(color, "Color - pick bottle")
            mask = box_mask(color.shape, box)

    st = compute_stats(ir_use, depth, mask)
    print(f"\n[{args.name}] label={args.label or '-'} grid={args.grid}")
    for k in FIELDS[3:]:
        v = st[k]
        print(f"  {k:<14} {v:.3f}" if isinstance(v, float) else f"  {k:<14} {v}")

    dbg_dir = os.path.join(args.root, "ir_stats_debug")
    os.makedirs(dbg_dir, exist_ok=True)
    save_debug(os.path.join(dbg_dir, f"{args.name}_{args.label or 'x'}.png"), view8, mask)

    csv_path = args.csv or os.path.join(args.root, "ir_stats.csv")
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        w.writerow([args.name, args.label, args.grid] + [
            f"{st[k]:.4f}" if isinstance(st[k], float) else st[k] for k in FIELDS[3:]])
    print(f"→ {csv_path} 에 한 줄 추가, 확인 그림: {dbg_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
