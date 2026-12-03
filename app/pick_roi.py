# -*- coding: utf-8 -*-
"""
pick_roi.py — 시연 때 쓸 '고정 트레이 영역'을 사진 위에서 마우스로 드래그해서 고른다.

사용:
  python camera.py                               # 카메라를 켜서 debug_out/camera/rgb.png 를 저장 (시연 때와 같은 자리·높이로)
  python pick_roi.py debug_out\\camera\\rgb.png     # 창이 열리면 검은 트레이가 들어오게 드래그 → Enter (취소는 c)
출력: config.py 의 ROI 줄.  config.py 의 ROI = (...) 를 이 값으로 바꾸면 main.py·fit_plane.py·bench.py 가 모두 같은 영역을 쓴다.

주의
  - 카메라와 트레이를 한 번 정해 두면 움직이지 마세요. 움직였으면 ROI 와 바닥 평면(plane.json)을 다시 구해야 한다.
  - 학습 사진을 트레이만 남기게 잘랐으므로, 시연 화면도 트레이만 잘라 넣는 편이 모델이 본 사진과 비슷하다.
  - 가장자리의 책상·다리가 많이 들어오면 바닥 평면 맞추기가 흔들린다 → 트레이 안쪽으로 약간 줄이세요.
"""
import sys

import cv2
import numpy as np


def main():
    if len(sys.argv) < 2:
        raise SystemExit("사용: python pick_roi.py <color 사진 경로>")
    data = np.fromfile(sys.argv[1], dtype=np.uint8)                 # 한글 경로도 읽히게
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"사진을 못 읽었어요: {sys.argv[1]}")
    H, W = img.shape[:2]
    scale = min(1.0, 1280 / W, 720 / H)
    show = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
    x, y, w, h = cv2.selectROI("트레이 영역을 드래그하고 Enter (취소 c)", show, showCrosshair=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise SystemExit("영역을 고르지 않았어요")
    x0, y0, x1, y1 = (int(round(v / scale)) for v in (x, y, x + w, y + h))
    print(f"사진 {W}×{H}  →  선택 영역 {x1 - x0}×{y1 - y0}")
    print(f"\nconfig.py 에 넣을 줄:   ROI = ({x0}, {y0}, {x1}, {y1})")


if __name__ == "__main__":
    main()
