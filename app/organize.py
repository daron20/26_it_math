"""코드 폴더 정리 스크립트 (기본은 미리보기, --apply 를 붙여야 실제로 옮김).
- 삭제는 하지 않고 전부 _archive/ 또는 하위 폴더로 '이동'만 한다 (되돌리기 가능).
- 사용:  recycle 폴더 안에서  python organize.py recycle        (미리보기)
                              python organize.py recycle --apply
        trash   폴더 안에서  python organize.py trash          (미리보기)
                              python organize.py trash --apply
- 이미지 폴더를 GitHub 올릴 폴더로 모으기 (code\\github_images\\ 에 생김). 기본은 '복사', --move 를 주면 이동:
        python organize.py images            (미리보기: 폴더별 파일 수·용량·100MB 초과 파일)
        python organize.py images --apply
"""
import shutil, sys
from pathlib import Path

PLAN = {
    "recycle": {
        "_archive/old_versions": ["filtering_before.py", "measure_before.py", "plane_old.json", "regress_patch.csv"],
        "_archive/dup": ["pet_errors.py"],                       # trash 쪽과 동일 파일
        "analysis": ["ablation.py", "param_evidence.py", "plane_check.py", "diag_mask.py",
                     "regress_patch.py", "stage_figs.py"],       # 발표 근거/진단용
        "tests": ["test_transparent.py", "test_yolo_adapter.py", "test_demo_app.py"],
        # test_synthetic.py 는 measure.py 가 불러 쓰므로 그대로 둠
    },
    "trash": {
        "_archive/dup": ["03_live_yolo.py"],                     # 03_yolo_live.py 와 거의 같은 사본
        "analysis": ["07_analyze.py", "08_depth_check.py", "confusion_matrix.py", "count_photos.py",
                     "eval_compare.py", "pr.py", "show_errors.py", "pet_errors.py"],
        "_archive/junk": ["test_check.png", "skipped_backup.txt"],
    },
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_DIRS = {"trash": ["cam_1125", "cam_1130", "cam_1130_crop", "camera_1119"],
            "recycle": ["figs_before", "figs_after", "figs_after_all", "figs_can"]}

def images():
    apply, move = "--apply" in sys.argv, "--move" in sys.argv
    code = Path(__file__).resolve().parent.parent          # recycle/trash 의 부모 = code 폴더
    out = code / "github_images"
    total = 0
    for proj, dirs in IMG_DIRS.items():
        for d in dirs:
            src = code / proj / d
            if not src.exists():
                print(f"  (없음, 건너뜀) {proj}/{d}"); continue
            files = [p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]
            size = sum(p.stat().st_size for p in files)
            big = [p.name for p in files if p.stat().st_size > 100 * 1024 * 1024]
            total += size
            print(f"  {proj}/{d}: 이미지 {len(files)}장, {size/1e6:.0f} MB" + (f"  !100MB 초과 {big}" if big else ""))
            if apply:
                for p in files:
                    dst = out / proj / d / p.relative_to(src)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if dst.exists(): continue
                    (shutil.move if move else shutil.copy2)(str(p), str(dst))
    print(f"\n합계 {total/1e6:.0f} MB (GitHub 저장소는 1GB 안쪽 권장, 파일당 100MB 한도)")
    print(("완료: " + str(out)) if apply else "미리보기였습니다. 실행하려면 --apply (이동은 --apply --move).")

def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "images":
        return images()
    if len(sys.argv) < 2 or sys.argv[1] not in PLAN:
        sys.exit(__doc__)
    apply = "--apply" in sys.argv
    root = Path.cwd()
    for dest, names in PLAN[sys.argv[1]].items():
        for n in names:
            src = root / n
            if not src.exists():
                print(f"  (없음, 건너뜀) {n}"); continue
            dst = root / dest / n
            print(f"  {n}  ->  {dest}/")
            if apply:
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    print("    ! 이미 있어서 건너뜀"); continue
                shutil.move(str(src), str(dst))
    print("\n" + ("완료." if apply else "미리보기였습니다. 옮기려면 --apply 를 붙이세요."))

main()
