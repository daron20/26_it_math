# -*- coding: utf-8 -*-
"""
filtering.py — 검출기 마스크를 Depth로 다듬는 두 단계.

① remove_shadow_bg : 그림자·배경 제거
   RGB 검출기는 그림자나 바닥 무늬까지 마스크에 넣는 실수를 한다.
   Depth로 보면 그 픽셀들은 "바닥 높이"이므로 뺀다.
   단, Depth가 없는 픽셀(투명·검은 물체)은 바닥인지 알 수 없으므로 빼지 않고 남긴다.
   → 클래스·신뢰도는 바꾸지 않는다. 마스크만 다듬는다.

② split_overlap : 겹침 분리
   한 마스크 안에서 높이가 갑자기 끊기면(SPLIT_JUMP_MM 이상) 서로 다른 물체로 보고 나눈다.
   나뉜 조각은 원래 클래스·신뢰도를 그대로 물려받는다 (CLAUDE.md: 클래스는 바꾸지 않음).
"""
import cv2
import numpy as np

import config
from common import Detection


def _unreliable(d) -> bool:
    """투명·얇아서 Depth를 믿기 어려운 클래스인지 (모델이 처음 낸 클래스 기준)."""
    return (d.raw_cls or d.cls) in config.DEPTH_UNRELIABLE_CLASSES


def _flat(d) -> bool:
    """바닥에 납작하게 놓여 높이가 거의 0인 클래스인지 (펼친 종이 등). config.FLAT_CLASSES"""
    return (d.raw_cls or d.cls) in getattr(config, "FLAT_CLASSES", ())


# ──────────────────────────────────────────────
# ① 그림자·배경 제거
# ──────────────────────────────────────────────
def remove_shadow_bg(dets: list, hmap: np.ndarray) -> list:
    """
    hmap: 바닥 기준 높이맵 (H,W) mm, Depth 없음은 nan
    각 마스크에서 "Depth가 있고 바닥 높이(H_MIN_MM 미만)인 픽셀"만 뺀다.
    빼고 나서 너무 작아진 마스크(FILTER_MIN_AREA_PX 미만)는 바닥을 잘못 잡은 것으로 보고 버린다.
    """
    if not getattr(config, "SHADOW_BG_ENABLE", True):
        return dets                  # 꺼짐: 마스크를 손대지 않고 그대로 넘긴다
    valid = ~np.isnan(hmap)
    is_floor = valid & (np.nan_to_num(hmap, nan=0) < config.H_MIN_MM)
    out = []
    for d in dets:
        m = d.mask & ~is_floor
        if _unreliable(d) and d.mask.sum() > 0 and m.sum() < config.DEPTH_UNRELIABLE_KEEP_FRAC * d.mask.sum():
            m = d.mask.copy()        # 투명 물체 몸통이 바닥으로 측정돼 대부분 지워짐 → 모델이 그린 마스크를 그대로 둔다
        elif _flat(d) and d.mask.sum() > 0 and m.sum() < getattr(config, "FLAT_KEEP_FRAC", 0.6) * d.mask.sum():
            m = d.mask.copy()        # 펼친 종이 등 납작한 물체는 원래 바닥 높이 → 지우지 않고 모델 마스크를 그대로 둔다
        # 경계에 붙은 1~2 px 부스러기 정리
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        if m.sum() < config.FILTER_MIN_AREA_PX:
            continue
        out.append(Detection(obj_id=d.obj_id, cls=d.cls, conf=d.conf, mask=m, raw_cls=d.raw_cls))
    return out


# ──────────────────────────────────────────────
# ② 겹침 분리
# ──────────────────────────────────────────────
def _jump_edges(hmap: np.ndarray, step: int = 2) -> np.ndarray:
    """
    이웃 픽셀(가로·세로로 step칸 떨어진)과 높이 차가 SPLIT_JUMP_MM보다 큰 곳을 True로 표시.
    실제 Depth는 경계에서 1~2 px에 걸쳐 변하므로 바로 옆이 아니라 2칸 떨어진 픽셀과 비교한다.
    """
    h = hmap
    edge = np.zeros(h.shape, bool)
    with np.errstate(invalid="ignore"):                       # nan 비교 경고 무시 (nan이면 False)
        dx = np.abs(h[:, step:] - h[:, :-step]) > config.SPLIT_JUMP_MM
        dy = np.abs(h[step:, :] - h[:-step, :]) > config.SPLIT_JUMP_MM
    for s in range(step + 1):                                  # 두 픽셀 사이 칸까지 경계로 칠함
        edge[:, s:s + dx.shape[1]] |= dx
        edge[s:s + dy.shape[0], :] |= dy
    return edge


def _is_multipart(mask) -> bool:
    """마스크가 (얇은 다리로 이어졌거나 떨어진) 큰 조각 2개 이상인지. 모델이 '가려져 둘로 보이는 한 물체'로 냈을 때 True.
    폭 SPLIT_NECK_PX 보다 넓게 맞닿은 두 물체(붙은 상자)는 열기(open) 뒤에도 한 덩어리라서 False → 기존처럼 높이로 나눈다."""
    k = int(getattr(config, "SPLIT_NECK_PX", 7))
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    return sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= config.SPLIT_MIN_AREA_PX) >= 2


def _bbox(m):
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max(), ys.max()


def _contains(outer, inner):
    """inner 상자가 outer 상자 안에 완전히 들어가면 True."""
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def split_overlap(dets: list, hmap: np.ndarray) -> list:
    """
    마스크 안에서 높이 끊김 선을 잘라낸 뒤, 4-연결 요소로 나눈다.
    큰 조각(SPLIT_MIN_AREA_PX 이상)이 2개 이상이면 나눈다.

    예외: 한 조각의 상자가 다른 조각의 상자 안에 쏙 들어가면 나누지 않는다.
          (세워 둔 컵을 위에서 보면 "테두리(높음)"와 "안쪽 바닥(낮음)"이 끊겨 보이는데, 이건 물체 1개다)
    잘린 경계선 픽셀은 어느 조각에도 넣지 않는다(폭 1~3 px라 치수에 영향 작음).
    """
    if not config.SPLIT_ENABLE:
        return dets
    edge = _jump_edges(hmap)
    out = []
    for d in dets:
        if _unreliable(d):                                     # 투명 물체는 높이가 들쭉날쭉해 쪼개지므로 나누지 않음 (모델의 구분을 믿음)
            out.append(d)
            continue
        if getattr(config, "SPLIT_KEEP_MULTIPART", True) and _is_multipart(d.mask):
            out.append(d)                                      # 가려져 둘로 보이는 한 물체로 학습된 마스크 → 다시 쪼개지 않음
            continue
        cut = (d.mask & ~edge).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cut, connectivity=4)
        pieces = [labels == k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= config.SPLIT_MIN_AREA_PX]

        nested = False
        if len(pieces) >= 2:
            boxes = [_bbox(p) for p in pieces]
            nested = any(_contains(boxes[i], boxes[j]) for i in range(len(boxes)) for j in range(len(boxes)) if i != j)

        if len(pieces) < 2 or nested:
            out.append(d)                                      # 나누지 않음
            continue
        for p in pieces:                                       # 클래스·신뢰도는 그대로 물려받음
            out.append(Detection(obj_id=d.obj_id, cls=d.cls, conf=d.conf, mask=p, raw_cls=d.raw_cls))

    for i, d in enumerate(out):                                # 번호 다시 매기기
        d.obj_id = i
    return out


# ──────────────────────────────────────────────
# 혼자 실행: ① 그림자·배경 제거, ② 겹침 분리 전/후 보기
#   python filtering.py                       # 합성 장면 + 정답 마스크(C: 그림자 붙은 페트, 붙은 상자 2개)
#   python filtering.py --detector A
#   python filtering.py --source recordings/scene01.npz --detector B
# → debug_out/filtering/0_검출.png, 1_그림자제거.png, 2_겹침분리.png, height.png
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from demo_util import demo_args, demo_detector_name, demo_input, demo_out, print_dets
    from detectors import get_detector
    from plane import deproject, height_map
    from source import imwrite_kr
    from viz import _draw_texts, height_to_color, overlay_masks

    args = demo_args("필터링 ①② 확인")
    frame, plane, gt, _ = demo_input(args.source)
    name = demo_detector_name(args)
    hmap = height_map(deproject(frame.depth, frame.K), plane)
    d0 = get_detector(name, plane=plane, gt=gt)(frame)
    d1 = remove_shadow_bg(d0, hmap)
    d2 = split_overlap(d1, hmap)
    print(f"검출기 {name}")
    print_dets("0 검출", d0)
    print_dets("1 그림자·배경 제거 후", d1)
    print_dets("2 겹침 분리 후", d2)

    out = demo_out("filtering")
    imwrite_kr(out / "height.png", height_to_color(hmap))
    for title, dets in (("0_검출", d0), ("1_그림자제거", d1), ("2_겹침분리", d2)):
        img = overlay_masks(frame.rgb, [d.mask for d in dets])
        imwrite_kr(out / f"{title}.png", _draw_texts(img, [(10, 10, f"{title}: {len(dets)}개", (255, 255, 255), 20)]))
    print(f"그림 저장: {out}")
