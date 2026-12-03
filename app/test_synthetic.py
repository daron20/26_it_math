# -*- coding: utf-8 -*-
"""
test_synthetic.py — 크기를 정확히 아는 합성 장면으로 뒤쪽 파이프라인이 맞게 도는지 확인한다.

확인하는 것
  1) 바닥 평면(RANSAC)이 맞게 구해지는지 (카메라 높이 700 mm, 기울기 2°)
  2) 검출기 B: 물체를 Depth만으로 찾는지, 붙은 두 상자를 ② 겹침 분리가 나누는지
  3) 검출기 C(정답 마스크): ① 그림자 제거 후 치수가 정답과 맞는지, 투명 병이 "측정 보류"인지
  4) 판정: unknown → 확인 필요, 클래스 있으면 수거함

사용:  python test_synthetic.py      (마지막 줄에 "모든 검사 통과"가 나오면 OK)
"""
import numpy as np

import config
from detectors import get_detector
from pipeline import run_once
from plane import deproject, fit_floor_plane, floor_basis
from source import SYN_CAM_HEIGHT, SYN_TILT_DEG, average_frames, make_synthetic
from viz import draw_results, save_debug

TOL_MM = 4.0          # 치수 허용 오차 (합성 노이즈 1.5 mm, 격자 2 mm 고려)
failures = []


def check(ok, msg):
    print(("  OK   " if ok else "  FAIL ") + msg)
    if not ok:
        failures.append(msg)


def center_xy(mask, points, plane):
    """마스크 점들의 바닥 좌표 중심 (정답 물체와 짝지을 때 사용)."""
    e1, e2 = floor_basis(plane[0])
    p = points[mask]
    p = p[~np.isnan(p[:, 2])]
    if len(p) == 0:
        return None
    return np.array([np.median(p @ e1), np.median(p @ e2)])


def match(results, truth, points, plane):
    """정답 물체마다 가장 가까운 결과를 찾는다 (중심 거리 40 mm 이내)."""
    pairs = []
    for t in truth:
        best, best_d = None, 40.0
        for r in results:
            c = center_xy(r.det.mask, points, plane)
            if c is None:
                continue
            dist = np.linalg.norm(c - np.array(t["c"]))
            if dist < best_d:
                best, best_d = r, dist
        pairs.append((t, best))
    return pairs


def report(pairs):
    print(f"  {'물체':<14}{'정답 L×W×H':>16}{'AABB L×W':>14}{'OBB L×W':>14}{'H':>8}  상태 / 수거함")
    for t, r in pairs:
        truth = f"{t['L']:.0f}×{t['W']:.0f}×{t['H']:.0f}"
        if r is None:
            print(f"  {t['name']:<14}{truth:>16}{'— 못 찾음 —':>36}")
            continue
        m = r.meas
        if m.status == "측정 완료":
            print(f"  {t['name']:<14}{truth:>16}{m.L_aabb:>8.1f}×{m.W_aabb:<5.1f}{m.L_obb:>8.1f}×{m.W_obb:<5.1f}{m.H:>8.1f}  {m.status} / {r.bin}")
        else:
            print(f"  {t['name']:<14}{truth:>16}{'':>36}  {m.status}({m.reason}) / {r.bin}")


def check_dims(pairs, require_found):
    for t, r in pairs:
        if r is None:
            check(t["name"] not in require_found, f"{t['name']}: 검출됨")
            continue
        m = r.meas
        if t["hole"] > 0.9:
            check(m.status == "측정 보류", f"{t['name']}: Depth 결측 → 측정 보류 (유효 {m.valid_ratio:.0%})")
            continue
        check(m.status == "측정 완료", f"{t['name']}: 측정 완료")
        if m.status != "측정 완료":
            continue
        check(abs(m.H - t["H"]) <= TOL_MM, f"{t['name']}: H {m.H:.1f} vs {t['H']}")
        check(abs(m.W_obb - t["W"]) <= TOL_MM, f"{t['name']}: W(OBB) {m.W_obb:.1f} vs {t['W']}")
        if t["occluded"]:
            check(m.L_obb < t["L"], f"{t['name']}: 일부 가려짐 → L(OBB) {m.L_obb:.1f} < {t['L']} (정상)")
        else:
            check(abs(m.L_obb - t["L"]) <= TOL_MM, f"{t['name']}: L(OBB) {m.L_obb:.1f} vs {t['L']}")


def main():
    config.SHOW_WINDOW = False
    frames, empty, gt, truth = make_synthetic()
    frame = average_frames(frames[:config.AVG_FRAMES])

    print("\n[1] 바닥 평면")
    n, d, ratio = fit_floor_plane(empty.depth, empty.K)
    plane = (n, d)
    tilt = np.degrees(np.arccos(abs(n[2])))
    check(abs(d - SYN_CAM_HEIGHT) < 3, f"카메라 높이 {d:.1f} mm (정답 {SYN_CAM_HEIGHT})")
    check(abs(tilt - SYN_TILT_DEG) < 0.2, f"기울기 {tilt:.2f}° (정답 {SYN_TILT_DEG})")
    points = deproject(frame.depth, frame.K)

    print("\n[2] 검출기 B (Depth만)")
    res, dbg = run_once(frame, get_detector("B", plane=plane), plane)
    print(f"  검출 {len(dbg['stages']['0_검출'])}개 → ① 후 {len(dbg['stages']['1_그림자제거'])}개 → ② 후 {len(res)}개, {dbg['ms']:.0f} ms")
    pairs = match(res, truth, points, plane)
    report(pairs)
    check_dims(pairs, require_found={"누운 페트(상자 근사)", "캔", "종이컵", "붙은 상자 B(높음)", "붙은 상자 A(낮음)"})
    check(all(r.bin == config.NEED_CHECK for r in res), "B는 클래스를 모르므로 전부 '확인 필요'")
    save_debug("test_B", frame, dbg["hmap"], dbg["stages"], draw_results(frame, res, detector_name="B", ms=dbg["ms"]))

    print("\n[3] 검출기 C (정답 마스크: 페트에 그림자 포함, 붙은 상자는 마스크 1개)")
    res, dbg = run_once(frame, get_detector("C", gt=gt), plane)
    s = dbg["stages"]
    pet_before = s["0_검출"][0].mask.sum()
    pet_after = s["1_그림자제거"][0].mask.sum()
    check(pet_after < pet_before * 0.9, f"① 그림자 제거: 페트 마스크 {pet_before} → {pet_after} px")
    check(len(s["2_겹침분리"]) == len(s["1_그림자제거"]) + 1, f"② 겹침 분리: {len(s['1_그림자제거'])}개 → {len(s['2_겹침분리'])}개 (붙은 상자 1→2)")
    pairs = match(res, truth, points, plane)
    report(pairs)
    check_dims(pairs, require_found={t["name"] for t in truth})
    bins = {t["name"]: r.bin for t, r in pairs if r is not None}
    check(bins.get("캔") == config.BIN_MAP["캔"], f"판정: 캔 → {bins.get('캔')}")
    save_debug("test_C", frame, dbg["hmap"], dbg["stages"], draw_results(frame, res, detector_name="C", ms=dbg["ms"]))

    print(f"\n그림 저장: {config.DEBUG_DIR}")
    if failures:
        print(f"\n실패 {len(failures)}개:")
        for f in failures:
            print("  - " + f)
        raise SystemExit(1)
    print("\n모든 검사 통과")


if __name__ == "__main__":
    main()
