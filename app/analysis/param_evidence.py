# -*- coding: utf-8 -*-
"""
param_evidence.py — 파이프라인의 수치(8 mm, 4 mm, 25 mm, 98퍼센타일, 30% 등)가 실제 사진에서 어떤 근거를 갖는지 확인한다.
수치를 바꾸지 않고, 사진 데이터가 그 수치를 뒷받침하는지 숫자와 그림으로 보여 준다.

사용 (recycle 폴더에서):
  python param_evidence.py --names A_s002_L0_036 A_s003_L0_02 ... [--labels ..\\trash\\cam_1130_crop\\labels]
  python param_evidence.py --synthetic            # 시험용 (합성 장면)

--names  : recordings 안의 사진 이름들 (test 사진에서 10~30장 정도 권장)
--labels : (선택) 정답 라벨 폴더. 주면 '겹침 분리 높이 차' 별로 물체 개수가 정답과 얼마나 맞는지도 계산함

확인하는 것과 연결되는 수치
  ① 바닥 노이즈          → RANSAC_THRESH_MM(4), H_MIN_MM(8)
  ② 겹침 분리 높이 차    → SPLIT_JUMP_MM(25)
  ③ 높이 퍼센타일        → H_PERCENTILE(98)
  ④ 유효 Depth 비율      → VALID_RATIO_MIN(0.3)
결과: evidence\\*.png 4장 + evidence\\요약.txt
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np

import config
from common import CLASSES
from demo_util import demo_input
from detectors import get_detector
from filtering import remove_shadow_bg, split_overlap
from plane import deproject, height_map

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def setup_font():
    for p in (config.FONT_PATH, "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(p).exists():
            font_manager.fontManager.addfont(p)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_cases(a):
    cases = []
    if a.synthetic:
        frame, plane, gt, _ = demo_input("synthetic")
        cases.append(("synthetic", frame, plane, get_detector("C", plane=plane, gt=gt)))
    for n in a.names:
        frame, plane, _, _ = demo_input(str(Path(a.root) / n))
        cases.append((n, frame, plane, get_detector(config.DETECTOR, plane=plane)))
    return cases


def gt_count(labels_dir, name):
    p = Path(labels_dir) / f"{name}.txt"
    if not p.exists():
        return None
    return sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--root", default=str(config.RECORD_DIR))
    ap.add_argument("--labels")
    ap.add_argument("--out", default="evidence")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    cases = load_cases(a)
    if not cases:
        raise SystemExit("--names 로 사진 이름을 주세요")
    setup_font()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    # 사진마다: 검출, 높이맵, ①그림자 제거까지
    data = []
    for name, frame, plane, det in cases:
        points = deproject(frame.depth, frame.K)
        hmap = height_map(points, plane)
        d0 = det(frame)
        d1 = remove_shadow_bg(d0, hmap)
        data.append(dict(name=name, frame=frame, hmap=hmap, d0=d0, d1=d1))
    say(f"사진 {len(data)}장, 검출 물체 {sum(len(x['d0']) for x in data)}개\n")

    # ── ① 바닥 노이즈 → RANSAC_THRESH_MM, H_MIN_MM
    res = []
    for x in data:
        covered = np.zeros(x["hmap"].shape, bool)
        for d in x["d0"]:
            covered |= d.mask
        h = x["hmap"][~covered & ~np.isnan(x["hmap"])]
        res.append(h[np.abs(h) < 40])
    res = np.concatenate(res) if res else np.array([])
    if len(res):
        med = float(np.median(res))
        sigma = float(1.4826 * np.median(np.abs(res - med)))
        p99 = float(np.percentile(np.abs(res - med), 99))
        say("① 바닥 노이즈 (물체 마스크 밖, 바닥 ±40 mm 안의 점)")
        say(f"   점 {len(res):,}개, 중앙값 {med:+.1f} mm, 표준편차(σ, MAD 기준) {sigma:.1f} mm, 절댓값 99% {p99:.1f} mm")
        say(f"   현재 RANSAC 거리 {config.RANSAC_THRESH_MM} mm = {config.RANSAC_THRESH_MM / max(sigma, 1e-6):.1f}σ,  H_MIN {config.H_MIN_MM} mm = {config.H_MIN_MM / max(sigma, 1e-6):.1f}σ")
        say(f"   바닥 점 중 H_MIN 안쪽에 들어오는 비율 {np.mean(np.abs(res - med) < config.H_MIN_MM):.1%}  (이 비율이 높을수록 바닥이 물체로 잘못 잡히지 않음)")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(res, bins=np.arange(-40, 41, 1), color="#6b7280")
        for v, lab, col in ((config.RANSAC_THRESH_MM, f"RANSAC 거리 ±{config.RANSAC_THRESH_MM:g} mm", "#2563eb"),
                            (config.H_MIN_MM, f"바닥/물체 경계 H_MIN {config.H_MIN_MM:g} mm", "#dc2626")):
            ax.axvline(v, color=col, lw=2, label=lab)
            ax.axvline(-v, color=col, lw=2)
        ax.set_xlabel("바닥 평면에서의 높이 (mm)")
        ax.set_ylabel("점 개수")
        ax.set_title(f"바닥 높이 분포 (σ≈{sigma:.1f} mm)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "1_바닥노이즈.png", dpi=150)
        plt.close(fig)
    say()

    # ── ② 겹침 분리 높이 차 → SPLIT_JUMP_MM
    jumps = [10, 15, 20, 25, 30, 40, 60, 100]
    gts = [gt_count(a.labels, x["name"]) for x in data] if a.labels else [None] * len(data)
    have_gt = all(g is not None for g in gts) and a.labels
    old = config.SPLIT_JUMP_MM
    counts = {}
    for j in jumps:
        config.SPLIT_JUMP_MM = j
        counts[j] = [len(split_overlap(copy.copy(x["d1"]), x["hmap"])) for x in data]
    config.SPLIT_JUMP_MM = old
    say("② 겹침 분리 높이 차(SPLIT_JUMP_MM)별 물체 개수")
    hdr = f"   {'높이 차(mm)':>10}{'전체 개수':>10}"
    if have_gt:
        hdr += f"{'정답 대비 평균 오차':>18}{'개수 일치 사진':>14}"
    say(hdr + (f"      (정답 총 {sum(gts)}개)" if have_gt else "      (분리 전 총 %d개)" % sum(len(x["d1"]) for x in data)))
    errs = {}
    for j in jumps:
        row = f"   {j:>10}{sum(counts[j]):>10}"
        if have_gt:
            e = np.abs(np.array(counts[j]) - np.array(gts))
            errs[j] = float(e.mean())
            row += f"{e.mean():>18.2f}{np.mean(e == 0):>14.0%}"
        row += "   ← 현재" if j == old else ""
        say(row)
    if not have_gt:
        say("   (--labels 폴더를 주면 정답 개수와 비교해서 어느 값이 맞는지 볼 수 있어요)")
    fig, ax = plt.subplots(figsize=(7, 4))
    if have_gt:
        ax.plot(jumps, [errs[j] for j in jumps], "o-", color="#2563eb")
        ax.set_ylabel("사진당 물체 개수 오차(평균)")
    else:
        ax.plot(jumps, [sum(counts[j]) for j in jumps], "o-", color="#2563eb")
        ax.set_ylabel("분리 후 전체 물체 개수")
    ax.axvline(old, color="#dc2626", ls="--", label=f"현재 {old:g} mm")
    ax.set_xlabel("겹침 분리 높이 차 SPLIT_JUMP_MM (mm)")
    ax.set_title("겹침 분리 높이 차에 따른 결과")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "2_겹침분리_높이차.png", dpi=150)
    plt.close(fig)
    say()

    # ── ③ 높이 퍼센타일 → H_PERCENTILE
    diffs = {"최댓값": [], "99": [], "98": [], "95": []}
    for x in data:
        for d in x["d1"]:
            if (d.raw_cls or d.cls) in config.DEPTH_UNRELIABLE_CLASSES:
                continue
            hv = x["hmap"][d.mask & ~np.isnan(x["hmap"]) & (np.nan_to_num(x["hmap"], nan=0) > config.H_MIN_MM)]
            if len(hv) < config.VALID_POINTS_MIN:
                continue
            for k, v in (("최댓값", hv.max()), ("99", np.percentile(hv, 99)), ("98", np.percentile(hv, 98)), ("95", np.percentile(hv, 95))):
                diffs[k].append(float(v))
    say("③ 높이 계산 방법별 값 (불투명 물체, 물체 하나당)")
    if diffs["98"]:
        mx, p98, p95 = np.array(diffs["최댓값"]), np.array(diffs["98"]), np.array(diffs["95"])
        say(f"   물체 {len(p98)}개: 최댓값과 98퍼센타일의 차 중앙값 {np.median(mx - p98):.1f} mm, 최대 {np.max(mx - p98):.1f} mm")
        say(f"   98퍼센타일과 95퍼센타일의 차 중앙값 {np.median(p98 - p95):.1f} mm")
        say("   → 최댓값이 98퍼센타일보다 훨씬 크면 경계에서 튀는 점(flying pixel) 때문. 차가 작으면 퍼센타일 선택은 큰 영향이 없음")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(mx - p98, bins=20, color="#6b7280")
        ax.set_xlabel("최댓값 − 98퍼센타일 높이 (mm)")
        ax.set_ylabel("물체 개수")
        ax.set_title("튀는 점이 높이에 미치는 영향")
        fig.tight_layout()
        fig.savefig(out / "3_높이퍼센타일.png", dpi=150)
        plt.close(fig)
    else:
        say("   (측정 가능한 불투명 물체가 없음)")
    say()

    # ── ④ 유효 Depth 비율 → VALID_RATIO_MIN
    ratios = {"투명(페트·유리병·비닐)": [], "불투명(캔·종이·기타)": []}
    for x in data:
        for d in x["d0"]:
            if d.cls == "unknown" or d.mask.sum() == 0:
                continue
            r = float((d.mask & ~np.isnan(x["hmap"])).sum() / d.mask.sum())
            key = "투명(페트·유리병·비닐)" if (d.raw_cls or d.cls) in config.DEPTH_UNRELIABLE_CLASSES else "불투명(캔·종이·기타)"
            ratios[key].append(r)
    say("④ 마스크 안 유효 Depth 비율 (VALID_RATIO_MIN 보다 낮으면 '측정 보류')")
    ths = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    for k, v in ratios.items():
        if not v:
            continue
        v = np.array(v)
        say(f"   {k}: {len(v)}개, 중앙값 {np.median(v):.0%}, 하위 10% {np.percentile(v, 10):.0%}, 최소 {v.min():.0%}")
        say("      측정 보류 비율: " + ", ".join(f"{t:.0%}→{np.mean(v < t):.0%}" for t in ths))
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, v in ratios.items():
        if v:
            ax.hist(v, bins=np.linspace(0, 1, 21), alpha=0.6, label=f"{k} ({len(v)}개)")
    ax.axvline(config.VALID_RATIO_MIN, color="#dc2626", ls="--", label=f"현재 {config.VALID_RATIO_MIN:.0%}")
    ax.set_xlabel("마스크 안 유효 Depth 비율")
    ax.set_ylabel("물체 개수")
    ax.set_title("유효 Depth 비율 분포")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "4_유효Depth비율.png", dpi=150)
    plt.close(fig)
    say()

    (out / "요약.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[저장] {out}\\ (그림 4장 + 요약.txt)")


if __name__ == "__main__":
    main()
