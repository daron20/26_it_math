"""08_eval_compare.py - 여러 모델을 같은 test 폴더들로 클래스별 비교.
사용: python 08_eval_compare.py --data dataset_mix --models runs\\mix_v3\\weights\\best.pt runs\\segment\\mix_v4b\\weights\\best.pt
"""
import argparse, yaml
from pathlib import Path
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset_mix')
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--device', default='0')
    ap.add_argument('--tests', nargs='*', default=None, help='예: test_cam_1209_crop test_aihub (생략하면 test_* 전부)')
    a = ap.parse_args()

    root = Path(a.data).resolve()
    base = yaml.safe_load(next(root.glob('*.yaml')).read_text(encoding='utf-8'))
    names = base['names']; names = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
    tests = a.tests or sorted(p.name for p in (root / 'images').iterdir() if p.name.startswith('test'))
    rows = {}
    for t in tests:
        y = root / f'_eval_{t}.yaml'
        y.write_text(yaml.safe_dump({'path': str(root), 'train': f'images/{t}', 'val': f'images/{t}', 'names': dict(enumerate(names))}, allow_unicode=True), encoding='utf-8')
        for mp in a.models:
            r = YOLO(mp).val(data=str(y), device=a.device, imgsz=640, verbose=False, plots=False)
            per = dict(zip(r.names.values() if isinstance(r.names, dict) else r.names, r.seg.maps)) if hasattr(r, 'seg') else {}
            rows[(t, mp)] = (r.seg.map, r.seg.map50, per, r.box.map)
        y.unlink()

    print('\n==== 마스크 mAP50-95 (클래스별) ====')
    for t in tests:
        print(f'\n[{t}]')
        print(f'{"model":46s}{"전체":>7s}{"박스":>7s}' + ''.join(f'{n:>8s}' for n in names))
        for mp in a.models:
            m, m50, per, bx = rows[(t, mp)]
            print(f'{mp[-46:]:46s}{m:7.3f}{bx:7.3f}' + ''.join(f'{per.get(n, float("nan")):8.3f}' for n in names))


if __name__ == '__main__':
    main()
