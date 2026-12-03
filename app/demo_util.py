# -*- coding: utf-8 -*-
"""
demo_util.py — 각 파일을 "혼자" 실행해서 확인할 때 같이 쓰는 도우미.

각 모듈 맨 아래 `if __name__ == "__main__":` 부분이 이 파일을 쓴다.
  python plane.py                                  # 합성 장면으로 (녹화 없이 바로)
  python plane.py --source recordings/scene01.npz  # 녹화한 실제 데이터로 (plane.json 필요)
결과 그림은 debug_out/<파일이름>/ 에 따로 저장된다.

본 실행(main.py)에는 쓰이지 않는다. 파이프라인 동작에 영향 없음.
"""
import argparse
from pathlib import Path

import config

# [수정] 혼자 실행할 때 기본 검출기: 합성 장면은 정답 마스크(C), 실제 녹화는 Depth만(B)
DEFAULT_DET_SYNTHETIC = "C"
DEFAULT_DET_RECORDING = "B"


def demo_args(desc: str, detector=True):
    """공통 옵션: --source, --detector(필요한 파일만)."""
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--source", default="synthetic", help='"synthetic"(기본) | 녹화 경로(.npz 또는 폴더)')
    if detector:
        ap.add_argument("--detector", default=None, help="A | B | C | YOLO (빼면 합성=C, 녹화=B)")
    return ap.parse_args()


def demo_input(source: str):
    """
    입력 1장을 준비한다 (여러 프레임은 평균해서 1장으로).
    돌려주는 것: frame, plane(n, d), gt(합성일 때만, 아니면 None), truth(합성일 때만 정답 치수, 아니면 None)
    """
    from source import average_frames, crop_frame, load_recording, make_synthetic
    from plane import fit_floor_plane, load_plane

    if source == "synthetic":
        frames, empty, gt, truth = make_synthetic()
        n, d, _ = fit_floor_plane(empty.depth, empty.K)
        print(f"[입력] 합성 장면 {len(frames)}장 평균")
        return average_frames(frames), (n, d), gt, truth

    if not config.PLANE_PATH.exists():
        raise SystemExit(f"바닥 평면 파일이 없음: {config.PLANE_PATH}  → 먼저 python fit_plane.py recordings/empty_tray.npz")
    frames = load_recording(source)
    print(f"[입력] 녹화 {source} — {len(frames)}장 중 앞 {min(len(frames), config.AVG_FRAMES)}장 평균")
    return crop_frame(average_frames(frames[:config.AVG_FRAMES]), config.ROI), load_plane(), None, None


def demo_detector_name(args):
    if getattr(args, "detector", None):
        return args.detector
    return DEFAULT_DET_SYNTHETIC if args.source == "synthetic" else DEFAULT_DET_RECORDING


def demo_out(name: str) -> Path:
    """이 파일 전용 결과 폴더 debug_out/<name>/ (없으면 만든다)."""
    out = Path(config.DEBUG_DIR) / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def print_dets(title: str, dets):
    """검출 목록을 한 줄씩 출력."""
    print(f"{title}: {len(dets)}개")
    for d in dets:
        ys, xs = d.mask.nonzero()
        box = f"x {xs.min()}~{xs.max()}, y {ys.min()}~{ys.max()}" if len(xs) else "빈 마스크"
        print(f"  #{d.obj_id} {d.cls:<6} conf {d.conf:.2f}  면적 {int(d.mask.sum()):>7} px  ({box})")
