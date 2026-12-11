# -*- coding: utf-8 -*-
"""
pet_errors.py — "페트라고 최종 판정했는데 틀린 것"이 어디서 왔는지 세 가지로 나눈다.

  1) 혼동     : 정답이 다른 클래스인 물체를 페트라고 함 (예: 유리병·비닐을 페트로)
  2) 쪼개짐   : 이미 맞은 정답 물체 위에 또 페트 예측이 있음 (한 물체를 둘로 나눔 / 중복)
  3) 정답 없음 : 어떤 정답과도 안 겹침 (배경·그림자 오검출, 또는 라벨이 빠진 물체일 수 있음)
  (+ 부분 겹침: 정답과 조금만 겹침 — 상자 어긋남. 따로 센다)

12_thresholds.py 와 같은 방식(같은 맞춤 규칙·IoU 0.5·agnostic NMS·기준값 적용)으로 센다.
그래서 mix_v3 보고서의 "페트 예측 131개, 정밀도 0.779"와 같은 숫자에서 출발한다.

실행 (데스크톱 또는 모델이 있는 곳에서, 12_thresholds.py 와 같은 폴더):
  python pet_errors.py --model runs\\mix_v3\\weights\\best.pt --thr thresholds.json --data dataset_mix --sub test_cam_1130_crop --device 0
  python pet_errors.py --selftest            # 모델 없이 분류 규칙만 시험
옵션: --class pet (다른 클래스도 같은 방식으로: can, glass, paper, vinyl)  --show 15 (예시 사진 이름 몇 개 보여줌)
결과: pet_errors.csv  (틀린 예측마다 사진 이름·신뢰도·분류·정답 클래스)
"""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path


def load_thr_module():
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("thr12", here / "12_thresholds.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def categorize(T, item, thr, cls_idx, iou_thr=0.5, part_iou=0.1):
    """사진 1장 → 틀린 '그 클래스' 최종 예측 목록 [(분류, conf, 정답클래스 or None)]
    T = 12_thresholds 모듈 (match, iou, final_label, NAMES)"""
    pr_gt, used = T.match(item, iou_thr)
    # 맞은 정답이 있는 예측 번호 → 정답 클래스
    out = []
    for k, (c, p, box) in enumerate(item["pr"]):
        if T.final_label(c, p, thr) != cls_idx:
            continue                                  # 최종 판정이 이 클래스가 아님
        g = pr_gt[k]
        if g == cls_idx:
            continue                                  # 맞음
        if g is not None:
            out.append(("혼동", p, g))                # 다른 클래스 정답에 맞음
            continue
        # 어떤 정답에도 못 맞음 → 정답과 얼마나 겹치나
        best_iou, best_j = 0.0, -1
        for j, (gc, gb) in enumerate(item["gt"]):
            v = T.iou(box, gb)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j < 0 or best_iou < part_iou:
            out.append(("정답 없음", p, None))
        else:
            gc = item["gt"][best_j][0]
            # 겹친 정답이 이미 다른 예측에 맞았고, 그 정답이 같은 클래스면 쪼개짐/중복
            if used[best_j] >= 0 and gc == cls_idx:
                out.append(("쪼개짐", p, gc))
            elif used[best_j] >= 0:
                out.append(("쪼개짐(다른 클래스 물체 위)", p, gc))
            else:
                out.append(("부분 겹침", p, gc))
    return out


def selftest():
    T = load_thr_module()
    names = T.NAMES
    pet, glass = names.index("pet"), names.index("glass")
    thr = {n: 0.35 for n in names}
    # 정답 3개: 페트 A, 페트 B, 유리병 C
    A, B, C = [0, 0, 100, 100], [200, 0, 300, 100], [400, 0, 500, 100]
    item = {
        "gt": [(pet, A), (pet, B), (glass, C)],
        "pr": [
            (pet, 0.9, A),                        # 맞음
            (pet, 0.6, [10, 10, 90, 90]),         # A 위의 중복 → 쪼개짐
            (pet, 0.8, B),                        # 맞음
            (pet, 0.7, C),                        # 정답은 유리병 → 혼동
            (pet, 0.5, [600, 0, 700, 100]),       # 정답 없음
            (pet, 0.2, [800, 0, 900, 100]),       # 기준값 미달 → 최종 판정이 페트가 아님 (센 안 함)
        ],
    }
    got = categorize(T, item, thr, pet)
    kinds = sorted(k for k, _, _ in got)
    want = sorted(["쪼개짐", "혼동", "정답 없음"])
    print("분류 결과:", kinds)
    assert kinds == want, f"기대 {want}"
    print("selftest 통과")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--thr", default="thresholds.json")
    ap.add_argument("--data", default="dataset_mix")
    ap.add_argument("--sub", default="test_cam_1130_crop")
    ap.add_argument("--cls", default="pet")
    ap.add_argument("--det-conf", type=float, default=0.10)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="")
    ap.add_argument("--show", type=int, default=10)
    ap.add_argument("--out", default="pet_errors.csv")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.model:
        raise SystemExit("--model 이 필요해요 (또는 --selftest)")

    T = load_thr_module()
    cls_idx = T.NAMES.index(a.cls)
    thr = json.load(open(a.thr, encoding="utf-8"))["thr"]
    imgs = T.list_images(a.data, a.sub, "all")
    if not imgs:
        subs = sorted(p.name for p in Path(a.data, "images").glob("*"))
        raise SystemExit(f"{a.data}\\images\\{a.sub} 에 사진이 없어요. 있는 폴더: {subs}")

    from ultralytics import YOLO
    model = YOLO(a.model)
    T_args = argparse.Namespace(det_conf=a.det_conf, imgsz=a.imgsz, device=a.device)
    items = T.predict_set(model, imgs, a.data, a.sub, T_args)

    n_pred = n_ok = 0
    n_gt = sum(1 for it in items for gc, _ in it["gt"] if gc == cls_idx)
    errors = []
    for ip, it in zip(imgs, items):
        pr_gt, _ = T.match(it, a.iou)
        for k, (c, p, _) in enumerate(it["pr"]):
            if T.final_label(c, p, thr) == cls_idx:
                n_pred += 1
                n_ok += (pr_gt[k] == cls_idx)
        for kind, p, g in categorize(T, it, thr, cls_idx, a.iou):
            errors.append((os.path.basename(ip), kind, round(p, 2), None if g is None else T.NAMES[g]))

    wrong = n_pred - n_ok
    print(f"\n[{a.sub}] {a.cls}: 정답 {n_gt}개, 최종 예측 {n_pred}개, 맞음 {n_ok}개, 틀림 {wrong}개 "
          f"(정밀도 {n_ok / n_pred:.3f})" if n_pred else "예측이 없어요")
    kinds = {}
    for _, k, _, _ in errors:
        kinds[k] = kinds.get(k, 0) + 1
    print(f"틀린 {len(errors)}개의 내역 (맞춤 규칙 때문에 위 '틀림'과 1~2개 어긋날 수 있음):")
    for k, v in sorted(kinds.items(), key=lambda t: -t[1]):
        print(f"  {k:<14}{v:>4}개")
    conf_to = {}
    for _, k, _, g in errors:
        if k == "혼동":
            conf_to[g] = conf_to.get(g, 0) + 1
    if conf_to:
        print("혼동의 정답 클래스: " + ", ".join(f"{g} {v}개" for g, v in sorted(conf_to.items(), key=lambda t: -t[1])))
    for kind in ("정답 없음", "쪼개짐"):
        ex = sorted({n for n, k, _, _ in errors if k.startswith(kind)})[:a.show]
        if ex:
            print(f"\n'{kind}' 사진 예시 (눈으로 확인):")
            for n in ex:
                print("  " + n)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["photo", "kind", "conf", "gt_class"])
        w.writerows(errors)
    print(f"\n저장: {a.out}")
    print("읽는 법: '정답 없음'이 많으면 그 사진을 열어 정말 배경인지, 라벨이 빠진 물체인지 보세요. "
          "'쪼개짐'이 많으면 047처럼 한 물체를 둘로 나누는 문제입니다.")


if __name__ == "__main__":
    main()
