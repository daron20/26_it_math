# -*- coding: utf-8 -*-
"""
pipeline.py — Frame 1장을 받아 판정까지 한 번에 처리한다.

    detect → ① 그림자·배경 제거 → ② 겹침 분리 → 치수 측정 → 판정

검출기는 인자로 받으므로 A/B/C/YOLO 무엇이든 그대로 들어간다.
main.py(화면), test_synthetic.py(검증), 나중의 평가 코드가 모두 이 함수를 같이 쓴다.
"""
import time

from common import Frame
from filtering import remove_shadow_bg, split_overlap
from judge import judge
from measure import measure
from plane import deproject, height_map


def run_once(frame: Frame, detector, plane):
    """
    돌려주는 것:
      results : list[Result]  (물체별 최종 결과)
      debug   : 중간 결과 dict (높이맵, 단계별 검출, 걸린 시간 ms)
    """
    t0 = time.perf_counter()
    points = deproject(frame.depth, frame.K)          # 픽셀마다 3D 점
    hmap = height_map(points, plane)                  # 바닥 기준 높이 (mm)

    dets0 = detector(frame)                           # 검출·분류 (Depth는 분류 입력에 안 씀)
    dets1 = remove_shadow_bg(dets0, hmap)             # ① 필터링
    dets2 = split_overlap(dets1, hmap)                # ② 필터링
    results = [judge(d, measure(d, points, hmap, plane)) for d in dets2]
    ms = (time.perf_counter() - t0) * 1000

    debug = {"hmap": hmap, "stages": {"0_검출": dets0, "1_그림자제거": dets1, "2_겹침분리": dets2}, "ms": ms}
    return results, debug


def results_to_dicts(results) -> list:
    """로봇팔 쪽에 넘기거나 로그로 남길 수 있는 단순한 형태 (마스크 제외)."""
    out = []
    for r in results:
        m = r.meas
        out.append({
            "obj_id": r.det.obj_id, "cls": r.det.cls, "conf": round(r.det.conf, 3), "bin": r.bin,
            "status": m.status,
            "H": None if m.H is None else round(m.H, 1),
            "L_aabb": None if m.L_aabb is None else round(m.L_aabb, 1),
            "W_aabb": None if m.W_aabb is None else round(m.W_aabb, 1),
            "L_obb": None if m.L_obb is None else round(m.L_obb, 1),
            "W_obb": None if m.W_obb is None else round(m.W_obb, 1),
            "valid_ratio": round(m.valid_ratio, 2), "note": r.note,
        })
    return out


# ──────────────────────────────────────────────
# 혼자 실행: 한 장면을 처음부터 끝까지 1번 (창 없이)
#   python pipeline.py --detector A
#   python pipeline.py --source recordings/scene01.npz --detector A
# → 물체별 결과 JSON 출력, debug_out/pipeline/ 에 단계별 그림
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import json
    from demo_util import demo_args, demo_detector_name, demo_input, demo_out
    from detectors import get_detector
    from viz import draw_results, save_debug

    args = demo_args("파이프라인 1회 실행")
    frame, plane, gt, _ = demo_input(args.source)
    name = demo_detector_name(args)
    det = get_detector(name, plane=plane, gt=gt)
    run_once(frame, det, plane)                       # 첫 실행(모델 불러오기)은 시간 측정에서 뺌
    results, dbg = run_once(frame, det, plane)
    stages = " → ".join(f"{k} {len(v)}개" for k, v in dbg["stages"].items())
    print(f"검출기 {name} | {stages} | 1회 판정 {dbg['ms']:.0f} ms")
    for row in results_to_dicts(results):
        print(json.dumps(row, ensure_ascii=False))
    out = demo_out("pipeline")
    save_debug(f"pipeline/{name}", frame, dbg["hmap"], dbg["stages"],
               draw_results(frame, results, detector_name=name, ms=dbg["ms"]))
    print(f"그림 저장: {out}")
