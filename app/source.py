# -*- coding: utf-8 -*-
"""
source.py — 입력: 녹화 저장/재생, 여러 프레임 평균, 합성 테스트 장면.

카메라 입력과 녹화 재생은 둘 다 Frame을 내보낸다 → 뒤쪽 모듈은 어느 쪽인지 몰라도 된다.

지원하는 녹화 형식 2가지
  (1) .npz 파일 1개:  rgb (N,H,W,3) uint8 BGR / depth (N,H,W) uint16 mm / K (4,) = fx,fy,cx,cy
  (2) 폴더:           rgb_0000.png, depth_0000.png(16비트, mm), K.json {"fx","fy","cx","cy"}
      → Orbbec Viewer 등으로 PNG를 뽑았을 때 이 이름으로 맞춰 넣으면 된다.

Femto Mega 실시간 입력은 camera.py (FemtoCamera). Depth는 Color에 정렬(D2C)된 상태로 Frame이 된다.
녹화는 record.py가 이 파일의 save_recording으로 저장한다 → 형식 (1).
"""
import json
import warnings
from pathlib import Path

import cv2
import numpy as np

from common import Frame


# ──────────────────────────────────────────────
# 한글 경로용 이미지 읽기/쓰기
#   Windows의 cv2.imread / cv2.imwrite는 경로에 한글이 있으면 조용히 실패한다.
#   그래서 파일을 바이트로 읽고 쓴 뒤 OpenCV로 해석한다.
# ──────────────────────────────────────────────
def imread_kr(path, flags=cv2.IMREAD_COLOR):
    path = Path(path)
    if not path.exists():
        return None
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)


def imwrite_kr(path, img) -> bool:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))
    return ok


# ──────────────────────────────────────────────
# 녹화 저장 / 불러오기
# ──────────────────────────────────────────────
def save_recording(frames: list, path) -> None:
    """Frame 리스트를 .npz 1개로 저장한다 (RGB·Depth·K를 함께)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        rgb=np.stack([f.rgb for f in frames]),
        depth=np.stack([f.depth for f in frames]),
        K=np.array(frames[0].K, dtype=np.float64),
    )


def load_recording(path) -> list:
    """녹화(.npz 또는 폴더)를 읽어 Frame 리스트로 돌려준다."""
    path = Path(path)
    if path.suffix == ".npz":
        data = np.load(path)
        K = tuple(float(x) for x in data["K"])
        return [Frame(rgb=r, depth=d.astype(np.uint16), K=K) for r, d in zip(data["rgb"], data["depth"])]

    if path.is_dir() and (path / "rgb.png").exists() and (path / "depth.png").exists():
        # demo_app.py 의 촬영 저장 구조: rgb.png, depth.png(16비트 mm), metadata.json(K 포함)
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        fx, fy, cx, cy = (float(v) for v in meta["K"])
        rgb = imread_kr(path / "rgb.png", cv2.IMREAD_COLOR)
        depth = imread_kr(path / "depth.png", cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None:
            raise FileNotFoundError(f"rgb.png / depth.png 를 읽지 못함: {path}")
        return [Frame(rgb=rgb, depth=depth.astype(np.uint16), K=(fx, fy, cx, cy))]

    if path.is_dir():
        k = json.loads((path / "K.json").read_text(encoding="utf-8"))
        K = (float(k["fx"]), float(k["fy"]), float(k["cx"]), float(k["cy"]))
        frames = []
        for rgb_path in sorted(path.glob("rgb_*.png")):
            idx = rgb_path.stem.split("_")[-1]
            depth_path = path / f"depth_{idx}.png"
            rgb = imread_kr(rgb_path, cv2.IMREAD_COLOR)
            depth = imread_kr(depth_path, cv2.IMREAD_UNCHANGED)   # 16비트 그대로 읽기
            if rgb is None or depth is None:
                raise FileNotFoundError(f"짝이 맞지 않음: {rgb_path} / {depth_path}")
            frames.append(Frame(rgb=rgb, depth=depth.astype(np.uint16), K=K))
        return frames

    raise FileNotFoundError(f"녹화를 찾을 수 없음: {path}")


# ──────────────────────────────────────────────
# 여러 프레임 평균 (트레이가 고정이라 물체가 멈춰 있음 → Depth 노이즈 감소)
# ──────────────────────────────────────────────
def crop_frame(frame: Frame, roi) -> Frame:
    """
    트레이 영역(x0, y0, x1, y1)만 남긴다. 카메라 중심(cx, cy)을 잘린 만큼 옮기므로 3D 계산(높이·치수)은 그대로 맞다.
    roi 가 None 이면 그대로. 화면 밖으로 나간 값은 화면 안으로 맞춘다.
    """
    if roi is None:
        return frame
    h, w = frame.depth.shape
    x0, y0, x1, y1 = (int(v) for v in roi)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    assert x1 - x0 > 10 and y1 - y0 > 10, f"ROI 가 너무 작거나 화면 밖이에요: {roi} (화면 {w}×{h})"
    fx, fy, cx, cy = frame.K
    return Frame(rgb=frame.rgb[y0:y1, x0:x1].copy(), depth=frame.depth[y0:y1, x0:x1].copy(), K=(fx, fy, cx - x0, cy - y0))


def average_frames(frames: list) -> Frame:
    """
    여러 Frame을 하나로 합친다.
    - Depth: 픽셀마다 0(값 없음)을 뺀 중앙값. 모든 프레임에서 0이면 0으로 둔다.
    - RGB:   마지막 프레임 그대로 (분류 입력은 그대로 두는 게 안전)
    """
    if len(frames) == 1:
        return frames[0]
    stack = np.stack([f.depth for f in frames]).astype(np.float32)
    stack[stack == 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # 전부 nan인 픽셀 경고 무시
        med = np.nanmedian(stack, axis=0)
    depth = np.nan_to_num(med, nan=0).round().astype(np.uint16)
    return Frame(rgb=frames[-1].rgb, depth=depth, K=frames[-1].K)


def iter_averaged(frames: list, n: int):
    """프레임을 n개씩 묶어 평균낸 Frame을 차례로 내보낸다 (n=1이면 그대로)."""
    n = max(1, n)
    for i in range(0, len(frames) - n + 1, n):
        yield average_frames(frames[i:i + n])


def iter_live_averaged(camera, n: int):
    """
    카메라 실시간: 새 프레임이 올 때마다 "최근 n장"을 평균낸 Frame을 내보낸다.
    (녹화 재생의 iter_averaged와 달리 프레임을 건너뛰지 않음 → 화면이 매 프레임 갱신)
    Femto Mega 입력 자체는 camera.py의 FemtoCamera.
    """
    from collections import deque
    buf = deque(maxlen=max(1, n))
    for f in camera:
        buf.append(f)
        yield average_frames(list(buf))


# ──────────────────────────────────────────────
# 합성 테스트 장면 (치수를 정확히 아는 가짜 장면)
#   - 학습용 데이터가 아니라, 코드가 맞게 도는지 확인하는 고정 테스트 입력이다.
#   - 물체 옆면은 그리지 않고 윗면만 그린다(위에서 보는 구도라 치수 검증엔 충분).
# ──────────────────────────────────────────────
SYN_W, SYN_H = 1280, 720
SYN_K = (750.0, 750.0, 640.0, 360.0)        # 가짜 내부 파라미터 (fx, fy, cx, cy)
SYN_CAM_HEIGHT = 700.0                      # 카메라~바닥 거리 mm (CLAUDE.md: 약 70 cm)
SYN_TILT_DEG = 2.0                          # 거치대가 살짝 기울었다고 가정 → 평면 맞춤 시험

# 물체 목록: 바닥 좌표(mm, 카메라 바로 아래가 원점). 정답 치수도 여기서 나온다.
#   kind: box(cx,cy,L,W,H,각도) / cyl(cx,cy,반지름,H)
#   hole: Depth가 비는 비율 (투명·검은 물체 흉내)
SYN_OBJECTS = [
    dict(name="누운 페트(상자 근사)", cls="페트", kind="box", c=(-220, -90), L=180, W=70, H=65, ang=20, hole=0.0, color=(60, 180, 60)),
    dict(name="캔", cls="캔", kind="cyl", c=(10, -110), r=33, H=122, hole=0.0, color=(200, 200, 200)),
    dict(name="종이컵", cls="종이", kind="cyl", c=(210, -80), r=40, H=90, hole=0.0, color=(230, 230, 250)),
    dict(name="투명 유리병", cls="유리병", kind="cyl", c=(-170, 140), r=35, H=200, hole=0.97, color=(150, 120, 60)),
    # 붙어 있는 두 상자: 검출기가 하나로 묶어 줘도 ② 겹침 분리가 높이 차로 나눠야 한다
    #   높은 상자(B)가 화면 중심 쪽에 있어서, 위에서 보면 B 윗면 바로 옆에 A 윗면이 이어져 보인다(높이 70 mm 끊김).
    #   대신 A 윗면 일부(약 17 mm)는 B에 가려진다 → A의 L은 실제보다 짧게 재지는 게 정상(occluded)
    dict(name="붙은 상자 B(높음)", cls="기타", kind="box", c=(100, 140), L=80, W=80, H=110, ang=0, hole=0.0, color=(40, 80, 160), group="pair"),
    dict(name="붙은 상자 A(낮음)", cls="기타", kind="box", c=(190, 140), L=100, W=80, H=40, ang=0, hole=0.0, color=(40, 120, 200), group="pair", occluded=True),
]


def _floor_basis(n):
    """바닥 평면 위의 서로 수직인 두 축 e1, e2 (e1은 화면 x축 방향과 최대한 맞춤)."""
    e1 = np.array([1.0, 0.0, 0.0]) - n * n[0]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


def _inside(obj, x, y):
    """바닥 좌표 (x, y)가 물체 윗면 안에 들어가는지 (배열 연산)."""
    dx, dy = x - obj["c"][0], y - obj["c"][1]
    if obj["kind"] == "cyl":
        return dx ** 2 + dy ** 2 <= obj["r"] ** 2
    a = np.deg2rad(obj["ang"])
    u = dx * np.cos(a) + dy * np.sin(a)
    v = -dx * np.sin(a) + dy * np.cos(a)
    return (np.abs(u) <= obj["L"] / 2) & (np.abs(v) <= obj["W"] / 2)


def make_synthetic(n_frames: int = 5, noise_mm: float = 1.5, seed: int = 0):
    """
    합성 장면을 만든다.
    돌려주는 것:
      frames      — 물체가 있는 Frame n_frames개 (노이즈 다름)
      empty       — 빈 트레이 Frame (바닥 평면 맞춤용)
      gt          — {"masks": (N,H,W) bool, "cls": (N,) str}  가짜 검출기 C용 정답 마스크
                    (붙은 두 상자는 일부러 마스크 1개로 합쳐 둠 → 겹침 분리 시험)
                    (페트 마스크에는 일부러 그림자 영역을 붙여 둠 → ① 필터링 시험)
      truth       — 물체별 정답 치수 리스트
    """
    rng = np.random.default_rng(seed)
    fx, fy, cx, cy = SYN_K
    t = np.deg2rad(SYN_TILT_DEG)
    # 바닥 평면 n·p + d = 높이.  카메라 원점의 높이 = d (양수), 바닥은 0
    n = np.array([0.0, np.sin(t), -np.cos(t)])
    d = SYN_CAM_HEIGHT
    e1, e2 = _floor_basis(n)

    # 픽셀마다 광선 방향 r = ((u-cx)/fx, (v-cy)/fy, 1) → 점 = z * r
    u, v = np.meshgrid(np.arange(SYN_W), np.arange(SYN_H))
    r = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, dtype=float)], axis=-1)
    nr = r @ n                                           # n·r (모두 음수: 아래를 봄)

    def depth_at_height(h):
        """광선이 높이 h인 평면과 만나는 z(mm)와 그 점의 바닥 좌표."""
        z = (h - d) / nr
        p = r * z[..., None]
        return z, p @ e1, p @ e2

    z_floor, _, _ = depth_at_height(0.0)
    depth_clean = z_floor.copy()
    obj_id = np.full((SYN_H, SYN_W), -1, dtype=int)

    # 물체 윗면: 광선이 윗면 평면과 만난 점이 윗면 안이면 그 깊이 (더 가까운 것이 앞)
    for i, obj in enumerate(SYN_OBJECTS):
        z_top, x, y = depth_at_height(obj["H"])
        hit = _inside(obj, x, y) & (z_top < depth_clean)
        depth_clean[hit] = z_top[hit]
        obj_id[hit] = i

    # RGB: 회색 트레이 + 물체 색 + 페트 옆 그림자
    rgb = np.full((SYN_H, SYN_W, 3), 150, np.uint8)
    rgb += rng.integers(0, 6, rgb.shape, dtype=np.uint8)
    shadow = np.zeros((SYN_H, SYN_W), bool)
    _, xf, yf = depth_at_height(0.0)
    pet = SYN_OBJECTS[0]
    shadow_obj = dict(pet, c=(pet["c"][0] + 25, pet["c"][1] + 25))   # 오른쪽 아래로 밀린 그림자
    shadow = _inside(shadow_obj, xf, yf) & (obj_id == -1)
    rgb[shadow] = (90, 90, 90)
    for i, obj in enumerate(SYN_OBJECTS):
        rgb[obj_id == i] = obj["color"]

    # 정답 마스크 (C용)
    masks, clss = [], []
    pair = np.zeros((SYN_H, SYN_W), bool)
    for i, obj in enumerate(SYN_OBJECTS):
        m = obj_id == i
        if obj.get("group") == "pair":
            pair |= m
            continue
        if i == 0:
            m = m | shadow                 # 일부러 그림자를 마스크에 포함 (RGB 검출기가 흔히 하는 실수)
        masks.append(m)
        clss.append(obj["cls"])
    masks.append(pair)
    clss.append("기타")
    gt = {"masks": np.stack(masks), "cls": np.array(clss)}

    def to_frame(depth_mm, with_holes):
        dm = depth_mm + rng.normal(0, noise_mm, depth_mm.shape)
        dm = np.clip(dm, 0, 65535).round().astype(np.uint16)
        if with_holes:
            for i, obj in enumerate(SYN_OBJECTS):
                if obj["hole"] > 0:
                    m = (obj_id == i) & (rng.random(dm.shape) < obj["hole"])
                    dm[m] = 0                                  # Depth 결측
        dm[rng.random(dm.shape) < 0.002] = 0                   # 여기저기 작은 결측
        return dm

    frames = [Frame(rgb=rgb.copy(), depth=to_frame(depth_clean, True), K=SYN_K) for _ in range(n_frames)]
    empty_rgb = np.full((SYN_H, SYN_W, 3), 150, np.uint8)
    empty = Frame(rgb=empty_rgb, depth=to_frame(z_floor, False), K=SYN_K)

    truth = []
    for obj in SYN_OBJECTS:
        if obj["kind"] == "cyl":
            L = W = 2 * obj["r"]
        else:
            L, W = max(obj["L"], obj["W"]), min(obj["L"], obj["W"])
        truth.append(dict(name=obj["name"], cls=obj["cls"], c=obj["c"], L=L, W=W, H=obj["H"], hole=obj["hole"],
                          occluded=obj.get("occluded", False)))
    return frames, empty, gt, truth


# ──────────────────────────────────────────────
# 혼자 실행: 입력이 제대로 읽히는지 보기
#   python source.py                                  # 합성 장면
#   python source.py --source recordings/scene01.npz  # 녹화 파일
# → debug_out/source/ 에 RGB·Depth 그림, 평균 전후 결측 비율 출력
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import config
    from demo_util import demo_out

    ap = argparse.ArgumentParser(description="입력(녹화·합성) 확인")
    ap.add_argument("--source", default="synthetic")
    args = ap.parse_args()
    out = demo_out("source")

    frames = make_synthetic()[0] if args.source == "synthetic" else load_recording(args.source)
    f0 = frames[0]
    h, w = f0.depth.shape
    print(f"프레임 {len(frames)}장 | RGB {f0.rgb.shape} {f0.rgb.dtype} | Depth {f0.depth.shape} {f0.depth.dtype}")
    print(f"K = fx {f0.K[0]:.1f}, fy {f0.K[1]:.1f}, cx {f0.K[2]:.1f}, cy {f0.K[3]:.1f}")
    valid = f0.depth[f0.depth > 0]
    print(f"Depth 1장: 유효 {valid.size / f0.depth.size:.1%}, 범위 {valid.min()}~{valid.max()} mm, 가운데 {f0.depth[h // 2, w // 2]} mm")
    avg = average_frames(frames[:config.AVG_FRAMES])
    print(f"{min(len(frames), config.AVG_FRAMES)}장 평균 후: 유효 {(avg.depth > 0).mean():.1%}")

    imwrite_kr(out / "rgb.png", f0.rgb)
    d8 = cv2.convertScaleAbs(avg.depth, alpha=255.0 / max(int(valid.max()), 1))
    dcol = cv2.applyColorMap(d8, cv2.COLORMAP_JET)
    dcol[avg.depth == 0] = 0
    imwrite_kr(out / "depth_avg.png", dcol)
    imwrite_kr(out / "rgb_depth_overlay.png", cv2.addWeighted(f0.rgb, 0.5, dcol, 0.5, 0))
    print(f"그림 저장: {out}  (Depth 검정 = 결측)")
