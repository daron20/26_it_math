"""09_prep.py  -  찍어 온 사진 전처리 (라벨링 전에 한 번)

하는 일 (아무 옵션 없이 실행하면 '미리보기'만 하고 파일은 건드리지 않아요):
  1. 번호 자리수 맞추기   A_s002_L0_11 -> A_s002_L0_011
       (자리수가 달라서 100번이 11번보다 먼저 정렬되던 문제 해결)  --apply 를 붙이면 실제로 바꿈
  2. 거의 같은 사진 솎기  바로 앞 사진과 거의 안 달라진 사진은 _dup/ 폴더로 옮김 (지우지 않음)
       --thin 0.02   (숫자가 클수록 더 많이 솎음. 0이면 안 함)
  3. 훑어보기 판         sheets/ 폴더에 장면별 썸네일 모음 그림 생성 (사진 번호가 적힘)
  4. 요약               장면별 사진 수 · 촬영 시간 · 거리값(center_mm)

실행 (사진 폴더가 있는 곳에서):
  python 09_prep.py --dir cam_1130                    # 미리보기
  python 09_prep.py --dir cam_1130 --apply --thin 0.02   # 실제로 정리

되돌리기: _dup/ 안의 사진을 color/ depth/ preview/ 로 옮기면 돼요. 번호 바꾸기 전 이름은 rename_log.csv 에 남아요.
"""
import argparse, csv, glob, os, re, shutil
import cv2
import numpy as np

SUBS = ["color", "depth", "preview"]
PAT = re.compile(r"^(.*_)(\d+)$")


def imread(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), flags)


def stems(d):
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(d, "color", "*.jpg")))


def find_files(d, stem):
    out = []
    for sub in SUBS:
        out += glob.glob(os.path.join(d, sub, stem + ".*"))
    return out


def pad_plan(names, width):
    plan = {}
    for n in names:
        m = PAT.match(n)
        if m:
            new = m.group(1) + m.group(2).zfill(width)
            if new != n:
                plan[n] = new
    return plan


def rename_all(d, plan):
    # 1단계: 임시 이름으로 (이름 충돌 방지) → 2단계: 최종 이름
    log = []
    for stem, new in plan.items():
        for p in find_files(d, stem):
            tmp = p + ".tmp_ren"
            os.rename(p, tmp)
            log.append((tmp, p.replace(stem, new)))
    for tmp, final in log:
        os.rename(tmp, final)
    lp = os.path.join(d, "rename_log.csv")
    new_file = not os.path.exists(lp)
    with open(lp, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["old", "new"])
        w.writerows(plan.items())
    sp = os.path.join(d, "shots.csv")                                   # shots.csv 의 file 칸도 같이 바꿈
    if os.path.exists(sp):
        with open(sp, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        if rows and "file" in rows[0]:
            k = rows[0].index("file")
            for r in rows[1:]:
                r[k] = plan.get(r[k], r[k])
            rows[1:] = sorted(rows[1:], key=lambda r: r[k])
            with open(sp, "w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerows(rows)


def small(d, stem):
    im = imread(os.path.join(d, "color", stem + ".jpg"), cv2.IMREAD_GRAYSCALE)
    return None if im is None else cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def thin(d, names, thr):
    """같은 장면에서 마지막으로 남긴 사진과 비교해 거의 안 달라졌으면 솎음. → 솎은 이름 목록"""
    drop, last, last_scene = [], None, None
    for n in names:
        sc = "_".join(n.split("_")[:2])
        cur = small(d, n)
        if cur is None:
            continue
        if sc != last_scene or last is None:
            last, last_scene = cur, sc
            continue
        if float(np.abs(cur - last).mean()) < thr:
            drop.append(n)
        else:
            last = cur
    return drop


def sheets(d, names, cols=5, rows=4, tw=320):
    out = os.path.join(d, "sheets")
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "*.jpg")):
        os.remove(f)
    by = {}
    for n in names:
        by.setdefault("_".join(n.split("_")[:2]), []).append(n)
    cnt = 0
    for sc, ns in by.items():
        per = cols * rows
        for pi in range(0, len(ns), per):
            chunk = ns[pi:pi + per]
            th = round(tw * 9 / 16)
            canvas = np.zeros((rows * th, cols * tw, 3), np.uint8)
            for k, n in enumerate(chunk):
                im = imread(os.path.join(d, "color", n + ".jpg"))
                if im is None:
                    continue
                im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
                cv2.putText(im, n.split("_", 2)[2], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                r, c = divmod(k, cols)
                canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = im
            cv2.imwrite(os.path.join(out, f"{sc}_p{pi // per + 1:02d}.jpg"), canvas)
            cnt += 1
    return cnt


def summary(d, names):
    by = {}
    for n in names:
        by.setdefault("_".join(n.split("_")[:2]), []).append(n)
    cen = {}
    sp = os.path.join(d, "shots.csv")
    if os.path.exists(sp):
        with open(sp, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                try:
                    cen.setdefault("_".join(r["file"].split("_")[:2]), []).append(float(r["center_mm"]))
                except (KeyError, ValueError):
                    pass
    print(f"\n{'장면':8s}{'사진수':>6s}   가운데 거리(mm) 최소 / 중앙 / 최대")
    for sc, ns in by.items():
        c = cen.get(sc)
        s = f"{min(c):.0f} / {np.median(c):.0f} / {max(c):.0f}" if c else "-"
        print(f"{sc:8s}{len(ns):6d}   {s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--apply", action="store_true", help="번호 바꾸기 · 솎기를 실제로 실행")
    ap.add_argument("--thin", type=float, default=0.0, help="거의 같은 사진 솎기 기준 (예: 0.02)")
    ap.add_argument("--width", type=int, default=3, help="번호 자리수")
    a = ap.parse_args()

    names = stems(a.dir)
    if not names:
        print("사진이 없어요:", os.path.join(a.dir, "color"))
        return
    print(f"사진 {len(names)}장")

    plan = pad_plan(names, a.width)
    print(f"번호 자리수 맞추기 대상: {len(plan)}장" + ("" if plan else "  (이미 맞음)"))
    if plan:
        for k, v in list(plan.items())[:3]:
            print(f"   {k} -> {v}")
        if a.apply:
            rename_all(a.dir, plan)
            names = stems(a.dir)
            print("   번호를 바꿨어요 (shots.csv 도 같이)")

    if a.thin > 0:
        drop = thin(a.dir, names, a.thin)
        print(f"거의 같은 사진: {len(drop)}장 ({100 * len(drop) / len(names):.0f}%) → " + ("_dup/ 로 옮김" if a.apply else "(미리보기)"))
        if a.apply and drop:
            for n in drop:
                for p in find_files(a.dir, n):
                    dst = os.path.join(a.dir, "_dup", os.path.basename(os.path.dirname(p)))
                    os.makedirs(dst, exist_ok=True)
                    shutil.move(p, os.path.join(dst, os.path.basename(p)))
            names = stems(a.dir)

    summary(a.dir, names)
    n = sheets(a.dir, names)
    print(f"\n훑어보기 판 {n}장 → {os.path.join(a.dir, 'sheets')}  (열어서 빼고 싶은 사진 번호를 적어 두세요)")
    if not a.apply:
        print("\n※ 미리보기였어요. 실제로 정리하려면 --apply 를 붙이세요.")


if __name__ == "__main__":
    main()