# -*- coding: utf-8 -*-
"""
detectors.py — 바꿔 끼울 수 있는 검출기들.

모든 검출기는 같은 모양이다:   detector(frame: Frame) -> list[Detection]
그래서 뒤쪽(필터링·치수·판정·화면)은 어떤 검출기가 들어와도 그대로 돈다.

  A    : COCO 사전학습 YOLO-seg 그대로 + 임시 클래스 매핑     (판정·화면 시험용)
  B    : Depth만으로 마스크 (바닥 위 픽셀 → 연결 요소), cls='unknown'  (필터링·치수 시험용)
  C    : SAM으로 만든 정답 마스크 읽기                         (치수 정확도 검증용)
  YOLO : 우리가 학습한 가중치                                  (최종)

YOLO 학습이 끝나면 할 일: config.YOLO_WEIGHTS 경로, config.YOLO_NAME_MAP 확인 → config.DETECTOR = "YOLO"
"""
import os
from pathlib import Path

import cv2
import numpy as np

import config
from common import CLASSES, Detection, Frame
from plane import deproject, height_map


# ──────────────────────────────────────────────
# A / YOLO 공통: ultralytics YOLO-seg
# ──────────────────────────────────────────────
class UltralyticsDetector:
    """
    ultralytics YOLO-seg 가중치로 검출한다. A(COCO)와 YOLO(우리 학습)가 이 클래스를 같이 쓴다.
    name_map: 모델의 클래스 이름 → 우리 클래스 이름
    """

    def __init__(self, weights, name_map: dict, default_cls: str, ignore=(), thr: dict = None):
        from ultralytics import YOLO   # 필요할 때만 불러온다 (B·C만 쓸 땐 설치 안 해도 됨)
        weights = str(weights)
        if not Path(weights).exists():
            # 없으면 ultralytics가 파일 이름으로 공식 가중치를 받는다 → 정해 둔 폴더에 저장되게 그 폴더에서 받음
            Path(weights).parent.mkdir(parents=True, exist_ok=True)
            cwd = os.getcwd()
            os.chdir(Path(weights).parent)
            try:
                YOLO(Path(weights).name)
            finally:
                os.chdir(cwd)
        self.model = YOLO(weights)
        self.name_map = name_map
        self.default_cls = default_cls
        self.ignore = set(ignore)
        # 클래스별 기준값 (12_thresholds.py 가 만든 thresholds.json 의 내용). 없으면 None → 예전 방식(DET_CONF_MIN)
        self.thr = thr
        self.other_name = "other"        # 기준값 미달 예측이 내려가는 클래스 (모델 쪽 이름)

    def __call__(self, frame: Frame) -> list:
        h, w = frame.rgb.shape[:2]
        # ultralytics는 numpy 이미지를 BGR로 받는다 (Frame.rgb도 BGR로 저장함)
        if self.thr is not None:
            # 기준값을 만들 때와 같은 조건으로 예측해야 기준값이 맞는다: 낮은 det_conf, 클래스 무관 NMS, 같은 imgsz
            res = self.model.predict(frame.rgb, conf=self.thr.get("det_conf", 0.10), imgsz=self.thr.get("imgsz", 640),
                                     agnostic_nms=self.thr.get("agnostic_nms", True), verbose=False)[0]
        else:
            res = self.model.predict(frame.rgb, conf=config.DET_CONF_MIN, verbose=False)[0]
        dets = []
        if res.masks is None:
            return dets
        names = res.names
        # masks.xy: 원본 이미지 크기 좌표의 폴리곤 → 원본 크기 마스크로 다시 그림 (크기 어긋남 방지)
        for poly, c, k in zip(res.masks.xy, res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            name = names[int(k)]
            if len(poly) < 3 or name in self.ignore:          # 배경·손 클래스는 버림
                continue
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [poly.astype(np.int32)], 1)
            if m.sum() > config.MAX_MASK_AREA_RATIO * h * w:   # 너무 큰 마스크(트레이 전체 등)는 버림
                continue
            raw = self.name_map.get(name, self.default_cls)
            assert raw in CLASSES, f"알 수 없는 클래스 이름: {raw}"
            cls, raw_cls = raw, ""
            if self.thr is not None:
                raw_cls = raw
                # 기준값 미달이면 other(기타)로. other 자신과 기준값이 없는 이름은 그대로 둔다.
                if name != self.other_name and float(c) < self.thr["thr"].get(name, 0.0):
                    cls = self.name_map.get(self.other_name, self.default_cls)
            dets.append(Detection(obj_id=len(dets), cls=cls, conf=float(c), mask=m.astype(bool), raw_cls=raw_cls))
        return dets


# ──────────────────────────────────────────────
# B: Depth만으로 마스크
# ──────────────────────────────────────────────
class DepthOnlyDetector:
    """
    바닥 평면보다 H_MIN_MM 이상 높은 픽셀만 남기고 → 작은 점 노이즈 제거 → 연결 요소마다 물체 1개.
    무엇인지는 모르므로 cls='unknown', conf=1.0.
    한계: 서로 붙은 물체는 한 덩어리가 됨(② 겹침 분리가 나눔), 투명 물체는 Depth가 비어 놓칠 수 있음.
    """

    def __init__(self, plane):
        self.plane = plane

    def __call__(self, frame: Frame) -> list:
        hmap = height_map(deproject(frame.depth, frame.K), self.plane)
        fg = np.nan_to_num(hmap, nan=0) > config.H_MIN_MM
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.B_OPEN_KERNEL, config.B_OPEN_KERNEL))
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)        # 물체 안 작은 구멍 메우기
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        dets = []
        for lab in range(1, n):                              # 0은 배경
            if stats[lab, cv2.CC_STAT_AREA] < config.B_MIN_AREA_PX:
                continue
            dets.append(Detection(obj_id=len(dets), cls="unknown", conf=1.0, mask=labels == lab))
        return dets


# ──────────────────────────────────────────────
# C: SAM 정답 마스크
# ──────────────────────────────────────────────
class SamGtDetector:
    """
    미리 만들어 둔 정답 마스크를 그대로 돌려준다 (트레이 고정 → 장면 1개당 1세트).
    파일 형식(.npz): masks (N,H,W) bool, cls (N,) str, conf (N,) float [없으면 1.0]
    용도: 검출 오차를 빼고 "치수 측정 자체가 얼마나 정확한지"만 잴 때.
    """

    def __init__(self, gt_path=None, gt: dict = None):
        if gt is None:
            data = np.load(gt_path, allow_pickle=False)
            gt = {k: data[k] for k in data.files}
        self.masks = gt["masks"].astype(bool)
        self.cls = [str(c) for c in gt["cls"]]
        self.conf = gt.get("conf", np.ones(len(self.cls)))

    def __call__(self, frame: Frame) -> list:
        assert self.masks.shape[1:] == frame.depth.shape, "정답 마스크 크기가 프레임과 다름"
        return [Detection(obj_id=i, cls=c, conf=float(p), mask=m.copy())
                for i, (m, c, p) in enumerate(zip(self.masks, self.cls, self.conf))]


# ──────────────────────────────────────────────
# Depth 보완: RGB 검출기 + (놓친 물체는 Depth로)
# ──────────────────────────────────────────────
class DepthFallbackDetector:
    """
    RGB 검출기(A 또는 YOLO)를 먼저 돌리고, Depth 검출기(B)가 찾은 덩어리 중
    RGB 마스크와 거의 안 겹치는 것(FALLBACK_OVERLAP 미만)만 cls='unknown'으로 덧붙인다.
      - RGB 검출 결과(클래스·신뢰도·마스크)는 전혀 바꾸지 않는다.
      - 덧붙인 물체는 판정에서 "확인 필요"가 된다 → 놓친 물체가 화면에서 사라지지 않음.
    """

    def __init__(self, rgb_detector, plane):
        self.rgb = rgb_detector
        self.depth = DepthOnlyDetector(plane)

    def __call__(self, frame: Frame) -> list:
        dets = self.rgb(frame)
        covered = np.zeros(frame.depth.shape, bool)
        for d in dets:
            covered |= d.mask
        for blob in self.depth(frame):
            overlap = (blob.mask & covered).sum() / max(blob.mask.sum(), 1)
            if overlap < config.FALLBACK_OVERLAP:
                dets.append(Detection(obj_id=len(dets), cls="unknown", conf=0.0, mask=blob.mask))
        return dets


# ──────────────────────────────────────────────
# 클래스별 기준값 파일
# ──────────────────────────────────────────────
def load_thresholds(path):
    """12_thresholds.py 가 만든 thresholds.json 을 읽는다. 없으면 None(예전 방식으로 동작, 경고만 출력)."""
    import json
    path = Path(path)
    if not path.exists():
        print(f"[경고] 기준값 파일 없음: {path} → 클래스별 기준값 없이 DET_CONF_MIN={config.DET_CONF_MIN}, CONF_MIN={config.CONF_MIN} 로 동작")
        return None
    data = json.load(open(path, encoding="utf-8"))
    assert "thr" in data, f"기준값 파일 형식이 달라요: {path}"
    return data


# ──────────────────────────────────────────────
# 이름으로 고르기
# ──────────────────────────────────────────────
def get_detector(name: str, plane=None, gt: dict = None):
    """config.DETECTOR 이름에 맞는 검출기를 만든다. 돌려주는 것은 frame → list[Detection] 함수."""
    if name == "A":
        det = UltralyticsDetector(config.COCO_WEIGHTS, config.COCO_NAME_MAP, config.COCO_DEFAULT_CLS,
                                  ignore=config.COCO_IGNORE)
    elif name == "YOLO":
        if not config.YOLO_WEIGHTS.exists():
            raise FileNotFoundError(f"학습 가중치 없음: {config.YOLO_WEIGHTS}  (아직이면 DETECTOR를 A나 B로)")
        thr = load_thresholds(config.THRESHOLDS_PATH)
        det = UltralyticsDetector(config.YOLO_WEIGHTS, config.YOLO_NAME_MAP, config.YOLO_DEFAULT_CLS, thr=thr)
    elif name == "B":
        assert plane is not None, "검출기 B는 바닥 평면이 필요함 (plane.json)"
        return DepthOnlyDetector(plane)
    elif name == "C":
        return SamGtDetector(config.SAM_GT_PATH, gt=gt)
    else:
        raise ValueError(f"알 수 없는 검출기: {name}")

    # A·YOLO: Depth 보완을 켜 두면 놓친 물체를 Depth로 덧붙인다
    if config.DEPTH_FALLBACK and plane is not None:
        return DepthFallbackDetector(det, plane)
    return det


# ──────────────────────────────────────────────
# 혼자 실행: 검출기 하나만 돌려 보기
#   python detectors.py --detector A                                  # 합성 장면 + COCO YOLO
#   python detectors.py --detector B --source recordings/scene01.npz  # 녹화 + Depth만
# → debug_out/detectors/<검출기>.png (마스크 그림), 물체 목록 출력
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import time
    from demo_util import demo_args, demo_detector_name, demo_input, demo_out, print_dets
    from source import imwrite_kr
    from viz import _draw_texts, overlay_masks

    args = demo_args("검출기 확인")
    frame, plane, gt, _ = demo_input(args.source)
    name = demo_detector_name(args)
    det = get_detector(name, plane=plane, gt=gt)
    print(f"검출기 {name} → {type(det).__name__}")
    det(frame)                                            # 첫 실행은 모델 불러오기 때문에 느림 → 한 번 버림
    t0 = time.perf_counter()
    dets = det(frame)
    print(f"검출 시간 {(time.perf_counter() - t0) * 1000:.0f} ms")
    print_dets("검출", dets)
    img = overlay_masks(frame.rgb, [d.mask for d in dets])
    texts = [(10, 10, f"검출기 {name}: {len(dets)}개", (255, 255, 255), 20)]
    for d in dets:
        ys, xs = d.mask.nonzero()
        texts.append((int(xs.min()), max(0, int(ys.min()) - 22), f"#{d.obj_id} {d.cls} {d.conf:.2f}", (255, 255, 0), 16))
    out = demo_out("detectors")
    imwrite_kr(out / f"{name}.png", _draw_texts(img, texts))
    print(f"그림 저장: {out / (name + '.png')}")
