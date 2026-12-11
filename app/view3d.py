# -*- coding: utf-8 -*-
"""
view3d.py — 3D 점군과 치수 상자를 눈으로 확인하는 시각화 프로그램.

measure.py가 "숫자"로 내는 H·W·L을 3D로 그려서 확인한다.
  - 회색/컬러 점 : 장면 전체 점군 (RGB 색)
  - 물체 점      : 클래스 색으로 칠한 마스크 안 점 (치수에 실제로 쓴 점)
  - 초록 상자    : 지금 measure.py 방식 = 바닥 위 OBB 발자국 × 높이 H  (우리가 쓰는 상자)
  - 빨간 상자    : (--compare) 점만 보고 아무 방향으로 돌린 3D 상자(PCA)
                   → 카메라가 윗면 껍질만 보기 때문에 얇게/비뚤게 나오는 것을 비교용으로 보여 줌

좌표는 "바닥 좌표"로 바꿔서 그린다: x·y = 바닥 평면 위 위치(mm), z = 바닥에서의 높이(mm).
그래서 위에서 내려다보면 카메라 화면과 같은 방향이고, z축이 곧 높이다.

사용 예 (recycle 폴더에서)
  python view3d.py --source recordings/scene01.npz                 # YOLO, 창 띄우기
  python view3d.py --source recordings/scene01.npz --compare       # 빨간 3D 상자도 같이
  python view3d.py --source recordings/scene01.npz --obj 2 5       # 2·5번 물체만
  python view3d.py --source recordings/scene01.npz --png           # 창 대신 그림 저장(발표용)
  python view3d.py                                                 # 합성 장면(정답 마스크 C)

그리는 도구: open3d가 있으면 open3d(마우스로 돌리기 편함), 없으면 matplotlib.
  pip install open3d      (Python 3.8~3.12 지원. 안 되면 matplotlib로 자동 전환)
"""
import argparse

import numpy as np

import config
from measure import _footprint_rect, measure
from pipeline import run_once
from plane import deproject, floor_basis, height_map

# 클래스 색 (RGB 0~1)
CLASS_COLOR = {
    "페트": (0.20, 0.60, 1.00), "캔": (1.00, 0.55, 0.10), "유리병": (0.10, 0.80, 0.60),
    "종이": (0.85, 0.70, 0.40), "기타": (0.60, 0.60, 0.60), "비닐": (0.80, 0.30, 0.90),
    "unknown": (1.00, 1.00, 0.20),
}
GREEN, RED = (0.1, 0.9, 0.2), (1.0, 0.15, 0.15)
# 상자 12개 모서리 (꼭짓점 0~3 = 바닥, 4~7 = 위)
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def to_floor(points, hmap, plane):
    """카메라 3D 점 (H,W,3) → 바닥 좌표 (H,W,3): (e1 위치, e2 위치, 높이)."""
    e1, e2 = floor_basis(plane[0])
    return np.stack([points @ e1.astype(np.float32), points @ e2.astype(np.float32), hmap], axis=-1)


def used_points(det, hmap):
    """measure.py와 같은 규칙으로 '치수에 쓴 점' 마스크."""
    has_depth = det.mask & ~np.isnan(hmap)
    if (det.raw_cls or det.cls) in config.DEPTH_UNRELIABLE_CLASSES:
        return has_depth
    return has_depth & (np.nan_to_num(hmap, nan=0) > config.H_MIN_MM)


def floor_box(xy, H):
    """바닥 OBB 발자국 × 높이 H → 꼭짓점 8개 (바닥 좌표)."""
    fp = _footprint_rect(xy.astype(np.float64))
    if fp is None:
        return None
    box = fp[4]                                       # (4,2) 바닥 위 꼭짓점
    bottom = np.c_[box, np.zeros(4)]
    top = np.c_[box, np.full(4, H)]
    return np.vstack([bottom, top])


def pca_box(p):
    """비교용: 점만 보고 주성분 방향으로 돌린 3D 상자 → 꼭짓점 8개."""
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    q = (p - c) @ vt.T                                # 주축 좌표
    lo, hi = q.min(axis=0), q.max(axis=0)
    corners = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                        [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])
    return corners @ vt + c, hi - lo                  # 꼭짓점, 세 변 길이


def build_scene(frame, results, plane, hmap, only=None, compare=False, stride=4):
    """그릴 것들을 모은다: 장면 점, 물체별 점·상자, 설명 줄."""
    points = deproject(frame.depth, frame.K)
    fl = to_floor(points, hmap, plane)

    # 장면 점 (듬성듬성)
    sub = fl[::stride, ::stride].reshape(-1, 3)
    col = frame.rgb[::stride, ::stride, ::-1].reshape(-1, 3) / 255.0   # BGR → RGB
    ok = ~np.isnan(sub).any(axis=1)
    scene = (sub[ok], col[ok] * 0.6 + 0.2)            # 조금 흐리게 (물체가 눈에 띄도록)

    objs, lines = [], []
    for r in results:
        d, m = r.det, r.meas
        if only and d.obj_id not in only:
            continue
        use = used_points(d, hmap)
        p = fl[use]
        p = p[~np.isnan(p).any(axis=1)]
        color = CLASS_COLOR.get(d.cls, (1, 1, 1))
        item = {"id": d.obj_id, "cls": d.cls, "pts": p, "color": color, "fbox": None, "pbox": None}
        if m.status == "측정 완료" and len(p) >= 3:
            item["fbox"] = floor_box(p[:, :2], m.H)
            txt = f"#{d.obj_id} {d.cls}: 바닥상자 L {m.L_obb:.0f} × W {m.W_obb:.0f} × H {m.H:.0f} mm"
            if compare:
                item["pbox"], ext = pca_box(p)
                e = np.sort(ext)[::-1]
                txt += f"  |  3D PCA상자 {e[0]:.0f} × {e[1]:.0f} × {e[2]:.0f} mm"
        else:
            txt = f"#{d.obj_id} {d.cls}: {m.status} ({m.reason})"
        lines.append(txt)
        objs.append(item)
    return scene, objs, lines


# ───────────────────────── 그리기: open3d ─────────────────────────
def show_open3d(scene, objs):
    import open3d as o3d
    geoms = []
    sp, sc = scene
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sp / 1000.0))
    pc.colors = o3d.utility.Vector3dVector(sc)
    geoms.append(pc)
    for o in objs:
        if len(o["pts"]):
            op = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(o["pts"] / 1000.0 + [0, 0, 0.001]))
            op.paint_uniform_color(o["color"])
            geoms.append(op)
        for key, c in (("fbox", GREEN), ("pbox", RED)):
            if o[key] is not None:
                ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(o[key] / 1000.0),
                                          o3d.utility.Vector2iVector(EDGES))
                ls.colors = o3d.utility.Vector3dVector([c] * len(EDGES))
                geoms.append(ls)
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05))  # 빨강 x, 초록 y, 파랑 z(높이)
    o3d.visualization.draw_geometries(geoms, window_name="view3d — 마우스 왼쪽: 회전, 휠: 확대, q: 종료")


# ───────────────────────── 그리기: matplotlib ─────────────────────────
def show_matplotlib(scene, objs, title, png_path=None):
    import matplotlib
    if png_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    sp, sc = scene
    keep = np.random.default_rng(0).permutation(len(sp))[:30000]   # 너무 많으면 느림
    ax.scatter(sp[keep, 0], sp[keep, 1], sp[keep, 2], c=sc[keep], s=0.5, depthshade=False)
    for o in objs:
        p = o["pts"]
        if len(p):
            k = p[np.random.default_rng(o["id"]).permutation(len(p))[:4000]]
            ax.scatter(k[:, 0], k[:, 1], k[:, 2], color=o["color"], s=1.5, depthshade=False)
        for key, c in (("fbox", GREEN), ("pbox", RED)):
            b = o[key]
            if b is not None:
                for i, j in EDGES:
                    ax.plot(*zip(b[i], b[j]), color=c, linewidth=1.5)
        if o["fbox"] is not None:
            top = o["fbox"][4:].mean(axis=0)
            ax.text(top[0], top[1], top[2] + 10, f"#{o['id']} {o['cls']}", color="black", fontsize=9)
    allp = np.vstack([sp] + [o["pts"] for o in objs if len(o["pts"])])
    rng = np.ptp(allp, axis=0)
    ax.set_box_aspect((rng[0], rng[1], max(rng[2], 1) * 2))         # 높이를 2배로 과장해 보기 쉽게
    ax.set_xlabel("바닥 x (mm)"); ax.set_ylabel("바닥 y (mm)"); ax.set_zlabel("높이 (mm, 2배 과장)")
    ax.set_title(title)
    ax.view_init(elev=35, azim=-60)
    if png_path:
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        print(f"그림 저장: {png_path}")
    else:
        plt.show()


def main():
    from demo_util import demo_detector_name, demo_input, demo_out
    from detectors import get_detector

    ap = argparse.ArgumentParser(description="3D 점군과 치수 상자 보기")
    ap.add_argument("--source", default="synthetic", help='"synthetic" | 녹화 경로(.npz 또는 폴더)')
    ap.add_argument("--detector", default=None, help="A | B | C | YOLO (빼면 합성=C, 녹화=YOLO)")
    ap.add_argument("--obj", type=int, nargs="*", help="이 번호의 물체만 그림")
    ap.add_argument("--compare", action="store_true", help="비교용 3D PCA 상자(빨강)도 그림")
    ap.add_argument("--backend", default="auto", choices=["auto", "open3d", "matplotlib"])
    ap.add_argument("--png", action="store_true", help="창 대신 debug_out/view3d/에 그림 저장")
    ap.add_argument("--stride", type=int, default=4, help="장면 점을 몇 픽셀마다 하나씩 그릴지")
    args = ap.parse_args()
    if args.detector is None:
        args.detector = "C" if args.source == "synthetic" else "YOLO"

    frame, plane, gt, _ = demo_input(args.source)
    detector = get_detector(args.detector, plane=plane, gt=gt)
    results, dbg = run_once(frame, detector, plane)
    hmap = dbg["hmap"]

    scene, objs, lines = build_scene(frame, results, plane, hmap, set(args.obj or []), args.compare, args.stride)
    print(f"검출기 {args.detector}, 물체 {len(objs)}개")
    for t in lines:
        print("  " + t)
    print("초록 = 지금 measure.py 상자(바닥 OBB × H)" + (",  빨강 = 점만 보고 돌린 3D 상자(비교용)" if args.compare else ""))

    backend = args.backend
    if args.png:
        backend = "matplotlib"
    elif backend == "auto":
        try:
            import open3d  # noqa: F401
            backend = "open3d"
        except ImportError:
            backend = "matplotlib"
            print("open3d가 없어 matplotlib로 그립니다 (pip install open3d 하면 마우스로 돌리기 더 편함)")

    title = f"{args.source} · {args.detector} · 물체 {len(objs)}개"
    if backend == "open3d":
        show_open3d(scene, objs)
    else:
        png = None
        if args.png:
            from pathlib import Path
            png = demo_out("view3d") / f"{Path(str(args.source)).stem}_3d.png"
        show_matplotlib(scene, objs, title, png)


if __name__ == "__main__":
    main()
