"""
08_depth_check.py  -  클래스별로 Depth가 얼마나 잡히는지 확인

물체 마스크(사람이 그린 라벨) 안쪽에서
  valid     : Depth 값이 있는 픽셀 비율 (0이면 "구멍")
  core      : 마스크를 안쪽으로 줄인 영역(가장자리 제외)에서의 비율
  dist_mm   : 물체까지 거리 중앙값
  near      : 거리 500mm 미만(카메라 최소 거리 안쪽) 픽셀 비율
을 재서 클래스별 / 배경별 / 거리별 표로 보여줘요.

사용 (trash 폴더에서):
  python 08_depth_check.py --dir cam_1125
옆에서 찍은 폴더(cam_1125)와 위에서 찍은 폴더(cam_1126)를 각각 돌려서 비교하세요.

결과: <dir>/depth_check.csv + 화면 표
"""
import argparse, glob, os, re
import cv2
import numpy as np
import pandas as pd

NAMES = ["pet", "can", "glass", "paper", "other", "vinyl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--erode", type=int, default=5, help="가장자리 제외 폭(픽셀)")
    a = ap.parse_args()

    rows = []
    for dp in sorted(glob.glob(os.path.join(a.dir, "depth", "*.png"))):
        stem = os.path.splitext(os.path.basename(dp))[0]
        lp = os.path.join(a.dir, "labels", stem + ".txt")
        if not os.path.exists(lp):
            continue
        txt = open(lp, encoding="utf-8").read().split()
        if len(txt) < 7:                      # 빈 배경 사진
            continue
        d = cv2.imread(dp, cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        h, w = d.shape[:2]
        cls = int(txt[0])
        pts = (np.array(txt[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        core = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=a.erode).astype(bool)
        m = m.astype(bool)
        valid = d > 0
        if m.sum() == 0:
            continue
        dv = d[m & valid]
        mt = re.search(r"_s(\d+)_.*?_(\d+)$", stem)
        scene = int(mt.group(1)) if mt else -1
        shot = int(mt.group(2)) if mt else -1
        rows.append(dict(
            file=stem, scene=scene, bg=(shot - 1) // 3 + 1 if shot > 0 else -1,
            cls=NAMES[cls],
            valid=valid[m].mean(),
            core=valid[core].mean() if core.sum() else np.nan,
            dist_mm=float(np.median(dv)) if len(dv) else np.nan,
            near=float((dv < 500).mean()) if len(dv) else np.nan,
            bg_valid=valid[~m].mean(),
        ))

    df = pd.DataFrame(rows)
    if df.empty:
        print("분석할 사진이 없어요. depth/ 와 labels/ 가 있는지 확인하세요.")
        return
    df.to_csv(os.path.join(a.dir, "depth_check.csv"), index=False, encoding="utf-8-sig")
    print(f"분석한 사진: {len(df)}장\n")

    def tab(by, title):
        t = df.groupby(by).agg(
            n=("valid", "size"),
            valid=("valid", "mean"),
            core=("core", "mean"),
            valid_min=("valid", "min"),
            holes_over_30pct=("valid", lambda s: (s < 0.7).mean()),   # 마스크의 30% 이상이 구멍인 사진 비율
            dist_cm=("dist_mm", lambda s: s.median() / 10),
            near=("near", "mean"),
            bg_valid=("bg_valid", "mean"),
        ).round(2)
        print(f"=== {title} ===")
        print(t.to_string(), "\n")

    tab("cls", "클래스별 (valid=마스크 안 Depth 잡힘 비율, holes_over_30pct=구멍이 30% 넘는 사진 비율, near=500mm 안쪽 비율)")
    tab("bg", "배경별")
    df["dist_bin"] = pd.cut(df.dist_mm / 10, [0, 30, 40, 50, 60, 80, 200],
                            labels=["~30cm", "30~40", "40~50", "50~60", "60~80", "80cm~"])
    tab("dist_bin", "물체 거리별")
    print("읽는 법: valid가 1에 가까우면 Depth를 믿고 써도 돼요. 0.7 미만이면 구멍이 많아서 보정이 필요해요.")
    print(f"저장: {os.path.join(a.dir, 'depth_check.csv')}")


if __name__ == "__main__":
    main()
