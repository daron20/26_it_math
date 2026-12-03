# -*- coding: utf-8 -*-
"""ablation.py - 그림자·배경 제거 / 겹침 분리가 가장 크게 작용한 사진 찾기
사용: python ablation.py --source "recordings/A_*" --detector YOLO --top 5
출력: debug_out/ablation/ 아래에 단계별 상위 사진의 전/후 이미지 + ablation.csv
"""
import argparse
import csv
import glob
from pathlib import Path

import config
from detectors import get_detector
from filtering import remove_shadow_bg, split_overlap
from plane import deproject, height_map, load_plane
from source import average_frames, crop_frame, imwrite_kr, load_recording
from viz import _draw_texts, height_to_color, overlay_masks


def area(dets):
    return int(sum(d.mask.sum() for d in dets))


def run_one(det, plane, folder):
    fr = crop_frame(average_frames(load_recording(folder)[:config.AVG_FRAMES]), config.ROI)
    hm = height_map(deproject(fr.depth, fr.K), plane)
    d0 = det(fr)                       # 모델 + Depth 보완 직후
    d1 = remove_shadow_bg(d0, hm)      # 그림자·배경 제거 후
    d2 = split_overlap(d1, hm)         # 겹침 분리 후
    return fr, hm, d0, d1, d2


def save(path, rgb, dets, title):
    img = overlay_masks(rgb, [d.mask for d in dets])
    imwrite_kr(path, _draw_texts(img, [(10, 10, f"{title}: {len(dets)}개", (255, 255, 255), 20)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--detector", default="YOLO")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()

    plane = load_plane()
    det = get_detector(a.detector, plane=plane, gt=None)
    folders = sorted(glob.glob(a.source))
    print(f"사진 {len(folders)}장 분석 시작")

    rows = []
    for i, f in enumerate(folders, 1):
        try:
            fr, hm, d0, d1, d2 = run_one(det, plane, f)
        except Exception as e:
            print(f"  건너뜀 {f}: {e}")
            continue
        a0, a1 = area(d0), area(d1)
        rows.append(dict(
            folder=f, n_raw=len(d0), n_after_shadow=len(d1), n_after_split=len(d2),
            area_raw=a0, area_after_shadow=a1,
            shadow_removed_pct=round(100 * (1 - a1 / a0), 2) if a0 else 0.0,
            split_gain=len(d2) - len(d1),
        ))
        print(f"  [{i}/{len(folders)}] {Path(f).name}: 그림자 제거 -{rows[-1]['shadow_removed_pct']}% | 분리 +{rows[-1]['split_gain']}개")

    out = Path("debug_out") / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ablation.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    print(f"\n평균: 그림자 제거로 마스크 면적 {sum(r['shadow_removed_pct'] for r in rows) / n:.1f}% 감소, "
          f"겹침 분리로 물체 {sum(r['split_gain'] for r in rows) / n:+.2f}개/장")
    print(f"겹침 분리가 작동한 사진: {sum(1 for r in rows if r['split_gain'] > 0)}/{n}장")

    picks = {
        "1_shadow": sorted(rows, key=lambda r: -r["shadow_removed_pct"])[:a.top],
        "2_split": sorted(rows, key=lambda r: -r["split_gain"])[:a.top],
    }
    for stage, lst in picks.items():
        for rank, r in enumerate(lst, 1):
            fr, hm, d0, d1, d2 = run_one(det, plane, r["folder"])
            tag = f"{stage}_{rank}_{Path(r['folder']).name}"
            save(out / f"{tag}_a_전.png", fr.rgb, d0, "제거 전")
            if stage == "1_shadow":
                save(out / f"{tag}_b_후.png", fr.rgb, d1, "그림자 제거 후")
                imwrite_kr(out / f"{tag}_c_높이.png", height_to_color(hm))
            else:
                save(out / f"{tag}_b_후.png", fr.rgb, d2, "겹침 분리 후")
    print(f"\n이미지 저장 위치: {out.resolve()}")


if __name__ == "__main__":
    main()