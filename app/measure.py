# -*- coding: utf-8 -*-
"""
measure.py — 물체 1개의 실제 크기 H·W·L (mm).

  H : 마스크 안 점들의 "바닥 평면 기준 높이"의 98퍼센타일 (맨 위 튀는 점 몇 개는 무시)
  W·L: 점들을 바닥 평면에 수직으로 내려(투영) 위에서 본 발자국 모양을 만든 뒤
       - AABB: 화면 가로·세로 축에 맞춘 상자   (물체가 비스듬하면 실제보다 크게 나옴)
       - OBB : 회전을 허용한 가장 작은 상자     (cv2.minAreaRect)
       둘 다 계산해 두고 비교한다. (TODO: 실측표 비교 후 최종 선택 — 정건우·서정빈)
       원통형 오차가 크면 원기둥 피팅을 검토 (TODO)

  유효 Depth가 부족하면 숫자를 지어내지 않고 status="측정 보류".
"""
import cv2
import numpy as np

import config
from common import Detection, Measure
from plane import floor_basis


def _footprint_rect(xy: np.ndarray):
    """
    바닥 좌표 점들 (N,2) → (AABB 긴변, 짧은변, OBB 긴변, 짧은변, OBB 상자 꼭짓점 4개)
    점을 FOOTPRINT_CELL_MM 격자 그림으로 바꾼 뒤 외딴 점을 지우고(모폴로지 열기)
    가장 큰 덩어리만 쓴다 → 경계에서 튀는 점(flying pixel) 몇 개에 치수가 흔들리지 않는다.
    """
    cell = config.FOOTPRINT_CELL_MM
    origin = xy.min(axis=0)
    ij = np.floor((xy - origin) / cell).astype(np.int32)
    w, h = ij.max(axis=0) + 1
    img = np.zeros((h, w), np.uint8)
    img[ij[:, 1], ij[:, 0]] = 1
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))   # 점 사이 빈칸 메우기
    if config.FOOTPRINT_OPEN > 0:
        k = 2 * config.FOOTPRINT_OPEN + 1
        img = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    # 격자는 "어떤 점을 남길지" 고르는 데만 쓴다.
    # 상자는 남은 실제 점으로 잰다 (격자 칸으로 재면 비스듬한 물체에서 계단 모양 때문에 수 mm 커짐)
    keep = labels[ij[:, 1], ij[:, 0]] == big
    pts = xy[keep].astype(np.float32)
    if len(pts) < 3:
        return None

    # AABB: 바닥 좌표 축(화면 가로·세로에 맞춘 축) 기준 폭
    ax, ay = np.ptp(pts[:, 0]), np.ptp(pts[:, 1])
    # OBB: 회전을 허용한 가장 작은 상자
    (_, _), (ow, oh), _ = rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)                                  # 바닥 좌표(mm) 꼭짓점 4개
    return max(ax, ay), min(ax, ay), max(ow, oh), min(ow, oh), box


def n_pts_flat_low(use, has_depth) -> bool:
    """납작한 물체인데 '바닥보다 높은 점'이 유효 점의 절반도 안 되면 True"""
    return int(use.sum()) < 0.5 * int(has_depth.sum())


def measure(det: Detection, points: np.ndarray, hmap: np.ndarray, plane) -> Measure:
    """
    det    : 필터링을 거친 검출 1개
    points : deproject 결과 (H,W,3) mm, Depth 없음은 nan
    hmap   : 높이맵 (H,W) mm
    plane  : (n, d)
    """
    mask = det.mask
    n_mask = int(mask.sum())
    if n_mask == 0:
        return Measure(status="측정 보류", reason="빈 마스크")

    has_depth = mask & ~np.isnan(hmap)
    valid_ratio = float(has_depth.sum()) / n_mask
    # 치수에 쓸 점: Depth가 있고 바닥보다 확실히 높은 점
    use = has_depth & (np.nan_to_num(hmap, nan=0) > config.H_MIN_MM)
    if (det.raw_cls or det.cls) in config.DEPTH_UNRELIABLE_CLASSES:
        use = has_depth                    # 투명 물체: 몸통이 바닥 높이로 재져도 그 점들의 위치가 몸통 자리이므로 치수에 포함
    elif (det.raw_cls or det.cls) in getattr(config, "FLAT_CLASSES", ()) and n_pts_flat_low(use, has_depth):
        use = has_depth                    # 펼친 종이 등: 대부분 바닥 높이 → 바닥 높이 점까지 써서 가로·세로를 잰다 (높이는 작게 나옴)
    n_pts = int(use.sum())

    if valid_ratio < config.VALID_RATIO_MIN:
        return Measure(status="측정 보류", valid_ratio=valid_ratio, n_points=n_pts,
                       reason=f"유효 Depth {valid_ratio:.0%} < {config.VALID_RATIO_MIN:.0%}")
    if n_pts < config.VALID_POINTS_MIN:
        return Measure(status="측정 보류", valid_ratio=valid_ratio, n_points=n_pts,
                       reason=f"유효 점 {n_pts}개 < {config.VALID_POINTS_MIN}개")

    # H: 바닥 기준 높이의 98퍼센타일
    H = float(np.percentile(hmap[use], config.H_PERCENTILE))
    if (det.raw_cls or det.cls) in config.DEPTH_UNRELIABLE_CLASSES and H < config.H_MIN_MM:
        # 반짝이는 캔·투명 병 등: 마스크 전체가 바닥 높이(또는 그 아래)로만 읽힘 → 높이를 믿을 수 없어 숫자를 내지 않는다
        return Measure(status="측정 보류", valid_ratio=valid_ratio, n_points=n_pts,
                       reason=f"Depth가 바닥 높이로만 읽힘(높이 {H:.0f} mm < {config.H_MIN_MM:.0f} mm)")

    # W·L: 점을 바닥 평면에 투영 → 바닥 위 2D 좌표 (e1, e2 축)
    n, _ = plane
    e1, e2 = floor_basis(n)
    p = points[use].astype(np.float64)
    xy = np.stack([p @ e1, p @ e2], axis=1)
    fp = _footprint_rect(xy)
    if fp is None:
        return Measure(status="측정 보류", valid_ratio=valid_ratio, n_points=n_pts, reason="발자국 모양을 못 만듦")
    # numpy float32 → 파이썬 float (JSON 저장·출력이 되게)
    L_a, W_a, L_o, W_o = (float(x) for x in fp[:4])
    return Measure(status="측정 완료", H=H, L_aabb=L_a, W_aabb=W_a, L_obb=L_o, W_obb=W_o,
                   valid_ratio=valid_ratio, n_points=n_pts)


# ──────────────────────────────────────────────
# 혼자 실행: 물체별 치수 H·W·L 보기 (검출 → ①② → 치수)
#   python measure.py                          # 합성 장면: 정답 치수와 나란히 비교
#   python measure.py --source recordings/scene01.npz --detector B
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from demo_util import demo_args, demo_detector_name, demo_input
    from detectors import get_detector
    from filtering import remove_shadow_bg, split_overlap
    from judge import judge
    from plane import deproject, height_map

    args = demo_args("치수 측정 확인")
    frame, plane, gt, truth = demo_input(args.source)
    name = demo_detector_name(args)
    points = deproject(frame.depth, frame.K)
    hmap = height_map(points, plane)
    dets = split_overlap(remove_shadow_bg(get_detector(name, plane=plane, gt=gt)(frame), hmap), hmap)
    print(f"검출기 {name}, 물체 {len(dets)}개  (단위 mm)")
    print(f"  {'#':<3}{'클래스':<8}{'AABB L×W':>14}{'OBB L×W':>14}{'H':>8}{'유효 Depth':>10}  상태")
    results = []
    for d in dets:
        m = measure(d, points, hmap, plane)
        results.append(judge(d, m))
        if m.status == "측정 완료":
            print(f"  {d.obj_id:<3}{d.cls:<8}{m.L_aabb:>8.1f}×{m.W_aabb:<5.1f}{m.L_obb:>8.1f}×{m.W_obb:<5.1f}"
                  f"{m.H:>8.1f}{m.valid_ratio:>10.0%}  {m.status}")
        else:
            print(f"  {d.obj_id:<3}{d.cls:<8}{'':>36}{(m.valid_ratio or 0):>10.0%}  {m.status} ({m.reason})")
    if truth is not None:
        from test_synthetic import match, report
        print("\n정답과 비교 (합성 장면)")
        report(match(results, truth, points, plane))
