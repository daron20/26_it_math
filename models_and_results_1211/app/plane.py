# -*- coding: utf-8 -*-
"""
plane.py — 바닥 평면(RANSAC)과 높이맵.

[오프라인] 빈 트레이를 1번 찍어서 바닥 평면 (n, d)를 구해 plane.json에 저장한다.
[매 프레임] Depth → 3D 점 → "바닥에서 몇 mm 위인지" 높이맵을 만든다.

평면 표기:  높이(p) = n · p + d
  - p: 카메라 좌표계 3D 점 (mm).  x 오른쪽, y 아래, z 앞(바닥 방향)
  - n: 단위 법선. 카메라 쪽을 향하게 부호를 맞춘다 → 바닥 위 물체의 높이가 양수
  - d: 카메라 원점의 높이 (= 카메라~바닥 거리, 약 700 mm)
"""
import json

import numpy as np

import config


def deproject(depth: np.ndarray, K: tuple) -> np.ndarray:
    """
    Depth(mm) → 픽셀마다 3D 점 (H, W, 3). Depth 0(값 없음)인 곳은 nan.
    핀홀 모델: X = (u - cx) * Z / fx,  Y = (v - cy) * Z / fy
    """
    fx, fy, cx, cy = K
    h, w = depth.shape
    z = depth.astype(np.float32)
    z[depth == 0] = np.nan
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack([x, y, z], axis=-1)


def _plane_from_points(p3: np.ndarray):
    """점 3개로 평면 (n, d). 세 점이 한 줄 위면 None."""
    n = np.cross(p3[1] - p3[0], p3[2] - p3[0])
    norm = np.linalg.norm(n)
    if norm < 1e-6:
        return None
    n = n / norm
    return n, -float(n @ p3[0])


def _orient(n, d):
    """카메라 원점의 높이(d)가 양수가 되도록 부호를 맞춘다."""
    return (-n, -d) if d < 0 else (n, d)


def fit_floor_plane(depth: np.ndarray, K: tuple, seed: int = 0):
    """
    빈 트레이 Depth로 바닥 평면을 RANSAC으로 구한다.
      1) 유효 점 중 RANSAC_SAMPLE개를 무작위로 뽑는다 (속도)
      2) 점 3개로 평면 후보 → 거리 RANSAC_THRESH_MM 안의 점(inlier) 수를 센다 → 반복
      3) 가장 좋은 후보의 inlier 전체로 최소제곱(SVD) 다시 맞춤
    돌려주는 것: n (3,), d (float), inlier 비율
    """
    rng = np.random.default_rng(seed)
    pts = deproject(depth, K).reshape(-1, 3)
    pts = pts[~np.isnan(pts[:, 2])]
    if len(pts) < 100:
        raise ValueError("유효 Depth가 너무 적어 바닥 평면을 구할 수 없음")
    if len(pts) > config.RANSAC_SAMPLE:
        pts = pts[rng.choice(len(pts), config.RANSAC_SAMPLE, replace=False)]

    best_count, best = -1, None
    for _ in range(config.RANSAC_ITERS):
        cand = _plane_from_points(pts[rng.choice(len(pts), 3, replace=False)])
        if cand is None:
            continue
        n, d = cand
        count = int((np.abs(pts @ n + d) < config.RANSAC_THRESH_MM).sum())
        if count > best_count:
            best_count, best = count, (n, d)

    # inlier 전체로 다시 맞춤: 중심을 빼고 SVD → 가장 작은 특이값의 벡터가 법선
    n, d = best
    inl = pts[np.abs(pts @ n + d) < config.RANSAC_THRESH_MM]
    centroid = inl.mean(axis=0)
    _, _, vt = np.linalg.svd(inl - centroid, full_matrices=False)
    n = vt[-1]
    d = -float(n @ centroid)
    n, d = _orient(n, d)
    return n, d, len(inl) / len(pts)


def save_plane(n, d, path=None):
    path = path or config.PLANE_PATH
    path.write_text(json.dumps({"n": [float(x) for x in n], "d": float(d)}, indent=2), encoding="utf-8")


def load_plane(path=None):
    path = path or config.PLANE_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    return np.array(data["n"], dtype=np.float64), float(data["d"])


def height_map(points: np.ndarray, plane) -> np.ndarray:
    """3D 점 (H,W,3) → 바닥 기준 높이 (H,W) mm. Depth 없는 곳은 nan."""
    n, d = plane
    return points @ n.astype(np.float32) + np.float32(d)


def floor_basis(n):
    """
    바닥 평면 위의 서로 수직인 두 축 (e1, e2).
    e1은 카메라 x축(화면 가로)을 평면에 투영한 방향 → AABB가 "화면 기준 정렬 상자"가 된다.
    """
    e1 = np.array([1.0, 0.0, 0.0]) - n * n[0]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


# ──────────────────────────────────────────────
# 혼자 실행: 바닥 평면과 높이맵 보기
#   python plane.py                                  # 합성 빈 트레이로 평면 맞추기
#   python plane.py --source recordings/scene01.npz  # plane.json으로 이 장면의 높이맵
# → debug_out/plane/height.png (색 = 바닥에서의 높이, 검정 = Depth 없음)
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from demo_util import demo_args, demo_input, demo_out
    from source import imwrite_kr
    from viz import height_to_color

    args = demo_args("바닥 평면·높이맵 확인", detector=False)
    frame, (n, d), _, _ = demo_input(args.source)
    tilt = np.degrees(np.arccos(min(abs(n[2]), 1.0)))
    print(f"바닥 평면 n = {np.round(n, 4)}, d = {d:.1f} mm  → 카메라 높이 {d:.0f} mm, 기울기 {tilt:.2f}°")
    hmap = height_map(deproject(frame.depth, frame.K), (n, d))
    h = hmap[~np.isnan(hmap)]
    floor = h[np.abs(h) < config.H_MIN_MM]
    print(f"바닥 점(|높이| < {config.H_MIN_MM} mm) {floor.size / h.size:.0%}, 바닥 높이 표준편차 {floor.std():.1f} mm")
    print(f"높이 1% {np.percentile(h, 1):.1f} mm / 99% {np.percentile(h, 99):.1f} mm / 최대 {h.max():.1f} mm")
    out = demo_out("plane")
    imwrite_kr(out / "height.png", height_to_color(hmap))
    print(f"그림 저장: {out / 'height.png'}")
