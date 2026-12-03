# -*- coding: utf-8 -*-
"""
bench.py — 사진 한 장을 처리하는 속도를 단계별로 잰다.

잴 때 지킨 것
  - 처음 몇 번(--warmup)은 모델을 불러오고 메모리를 잡는 시간이라 평균에서 뺀다.
  - 사진마다 --repeat 번 반복해서 평균·중앙값·95퍼센타일(느린 쪽)을 낸다. 평균 하나만 보면 가끔 느려지는 걸 놓친다.
  - 단계별로 따로 잰다: RGB 검출(YOLO) / Depth 보완 / ① 그림자·배경 제거 / ② 겹침 분리 / 치수·판정.
  - 어떤 장치(GPU/CPU)·해상도로 쟀는지 같이 출력한다. 장치가 다르면 비교할 수 없다.
  ※ 카메라에서 영상을 받아 오는 시간과 여러 프레임 평균(LIVE_AVG_FRAMES)은 안 들어 있다. 실시간 FPS는 main.py 화면에서 따로 본다.

사용 (recycle 폴더에서):
  python bench.py --detector YOLO --source "recordings/A_*"            # from_cam.py 로 만든 녹화 폴더들 (따옴표 필요)
  python bench.py --detector C                                          # 합성 장면 (모델 없이)
  python bench.py --detector YOLO --source "recordings/A_*" --repeat 10 --warmup 3
"""
import argparse
import glob
import statistics
import time

import numpy as np

import config
from detectors import DepthFallbackDetector, get_detector
from filtering import remove_shadow_bg, split_overlap
from judge import judge
from measure import measure
from plane import deproject, height_map, load_plane


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic", help='"synthetic" | 녹화 폴더 경로(와일드카드 가능, 따옴표로 감싸기)')
    ap.add_argument("--detector", default=None)
    ap.add_argument("--repeat", type=int, default=5, help="사진 1장당 반복 횟수")
    ap.add_argument("--warmup", type=int, default=3, help="처음 몇 번은 재지 않음")
    a = ap.parse_args()

    from source import average_frames, crop_frame, load_recording, make_synthetic
    if a.source == "synthetic":
        frames, empty, gt, _ = make_synthetic()
        from plane import fit_floor_plane
        n, d, _ = fit_floor_plane(empty.depth, empty.K)
        plane, items = (n, d), [("합성", average_frames(frames))]
        name = a.detector or "C"
    else:
        gt = None
        plane = load_plane()
        folders = sorted(glob.glob(a.source))
        if not folders:
            raise SystemExit(f"녹화 폴더를 못 찾았어요: {a.source}")
        items = [(f, crop_frame(average_frames(load_recording(f)[:config.AVG_FRAMES]), config.ROI)) for f in folders]
        name = a.detector or "B"
    det = get_detector(name, plane=plane, gt=gt)
    rgb_det = det.rgb if isinstance(det, DepthFallbackDetector) else det     # RGB 검출만 따로 재기 위해

    try:
        import torch
        dev = f"GPU {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU"
    except Exception:
        dev = "알 수 없음"
    h, w = items[0][1].rgb.shape[:2]
    print(f"장치 {dev} | 검출기 {name} | 사진 {len(items)}장 × 반복 {a.repeat}회 (워밍업 {a.warmup}회 제외) | 입력 {w}×{h}\n")

    for _ in range(a.warmup):                       # 워밍업: 결과는 버림
        fr = items[0][1]
        pts = deproject(fr.depth, fr.K)
        hm = height_map(pts, plane)
        d0 = det(fr)
        d1 = split_overlap(remove_shadow_bg(d0, hm), hm)
        [judge(d, measure(d, pts, hm, plane)) for d in d1]

    stages = ["rgb_detect", "depth_fallback", "filter1", "filter2", "measure_judge", "total"]
    rec = {s: [] for s in stages}
    per_photo, n_objs = [], []
    for fname, fr in items:
        tot_photo = []
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            pts = deproject(fr.depth, fr.K)
            hm = height_map(pts, plane)
            t1 = time.perf_counter()
            dr = rgb_det(fr)
            t2 = time.perf_counter()
            d0 = det(fr) if rgb_det is not det else dr          # 합친 검출기 전체 (RGB + Depth 보완)
            t3 = time.perf_counter()
            d1 = remove_shadow_bg(d0, hm)
            t4 = time.perf_counter()
            d2 = split_overlap(d1, hm)
            t5 = time.perf_counter()
            res = [judge(d, measure(d, pts, hm, plane)) for d in d2]
            t6 = time.perf_counter()
            # 합친 검출기 전체 시간 = t3-t2 (RGB를 한 번 더 돌린 시간)에서 RGB 단독 시간을 빼서 Depth 보완 시간을 추정
            ms = lambda x: x * 1000
            rgb_ms = ms(t2 - t1)
            whole_ms = ms(t3 - t2) if rgb_det is not det else rgb_ms
            rec["rgb_detect"].append(rgb_ms)
            rec["depth_fallback"].append(max(0.0, whole_ms - rgb_ms) if rgb_det is not det else 0.0)
            rec["filter1"].append(ms(t4 - t3)); rec["filter2"].append(ms(t5 - t4)); rec["measure_judge"].append(ms(t6 - t5))
            tot = ms(t1 - t0) + whole_ms + ms(t6 - t3)         # 높이맵 + 검출(RGB+Depth 보완) + 필터링 + 치수·판정
            rec["total"].append(tot); tot_photo.append(tot)
        per_photo.append((fname, statistics.median(tot_photo), len(res)))
        n_objs.append(len(res))

    label = {"rgb_detect": "RGB 검출(YOLO 등)", "depth_fallback": "Depth 보완(놓친 물체)", "filter1": "① 그림자·배경 제거",
             "filter2": "② 겹침 분리", "measure_judge": "치수 측정 + 판정", "total": "합계(한 장)"}
    print(f"{'단계':<22}{'평균':>9}{'중앙값':>9}{'95%':>9}   (ms)")
    for s in stages:
        v = rec[s]
        print(f"{label[s]:<20}{statistics.mean(v):>9.1f}{statistics.median(v):>9.1f}{pct(v, 95):>9.1f}")
    m = statistics.median(rec["total"])
    print(f"\n한 장 중앙값 {m:.0f} ms → 약 {1000 / m:.1f} 장/초  |  물체 수 평균 {statistics.mean(n_objs):.1f}개 (물체가 많을수록 치수·판정이 느려져요)")
    if len(per_photo) > 1:
        print("\n사진별 중앙값 (느린 순 5개):")
        for f, v, n in sorted(per_photo, key=lambda t: -t[1])[:5]:
            print(f"  {v:7.0f} ms  물체 {n:>2}개  {f}")


if __name__ == "__main__":
    main()
