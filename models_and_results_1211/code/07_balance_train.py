"""07_balance_train.py - dataset_mix 의 train 을 클래스 균형에 맞게 '반복 목록'으로 만들고 학습까지.
사진을 복사하지 않고, train 목록(txt)에 우리 사진 경로를 여러 번 적는 방식입니다.
(학습 때마다 증강이 다르게 걸려서 복사본도 서로 다른 사진처럼 학습됩니다)

사용:
  python 07_balance_train.py --data dataset_mix --target 500 --cap 6            # 목록만 만들고 숫자 확인
  python 07_balance_train.py --data dataset_mix --target 500 --cap 6 --train --model runs\\mix_v3\\weights\\best.pt --name mix_v4a --device 0
"""
import argparse, math, re
from collections import Counter
from pathlib import Path
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset_mix')
    ap.add_argument('--target', type=int, default=500, help='클래스별 우리 카메라 물체 목표 개수')
    ap.add_argument('--cap', type=int, default=6, help='사진 한 장을 최대 몇 번까지 반복할지')
    ap.add_argument('--own-prefix', default='cam_', help='우리 사진 파일명 접두어')
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--model', default='runs/mix_v3/weights/best.pt')
    ap.add_argument('--name', default='mix_v4a')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='0')
    a = ap.parse_args()

    root = Path(a.data).resolve()
    ycands = sorted(root.glob('*.yaml'))
    if not ycands: raise SystemExit(f'{root} 안에 yaml 이 없어요')
    cfg = yaml.safe_load(ycands[0].read_text(encoding='utf-8'))
    names = cfg['names']; names = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
    img_dir = root / 'images' / 'train'
    lab_dir = root / 'labels' / 'train'
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))

    def classes_of(p):
        lf = lab_dir / (p.stem + '.txt')
        if not lf.exists(): return []
        return [int(l.split()[0]) for l in lf.read_text().splitlines() if l.strip()]

    info = [(p, classes_of(p), p.name.startswith(a.own_prefix) or a.own_prefix in p.name) for p in imgs]
    own = Counter(c for p, cs, o in info if o for c in cs)
    print('우리 카메라 물체 수(반복 전):', {names[c]: own[c] for c in sorted(own)})
    need = {c: min(a.cap, max(1.0, a.target / own[c])) for c in own}
    print('클래스별 필요 배수:', {names[c]: round(need[c], 2) for c in sorted(need)})

    lines, total = [], Counter()
    for p, cs, o in info:
        f = 1
        if o and cs:
            # 이 사진에 든 클래스 중 가장 부족한 쪽에 맞춤. 단, 풍부한 클래스(배수1)는 끌어올리지 않음
            f = max(1, round(max(need[c] for c in set(cs))))
        for _ in range(f): lines.append(str(p))
        for c in cs: total[c] += f * (1 if True else 0)
    print('균형 후 train 물체 수(AI Hub + 우리 반복 포함):', {names[c]: total[c] for c in sorted(total)})
    print('균형 후 train 사진 수:', len(lines))
    if max(total.values()) / max(1, min(total.values())) > 2.5:
        print('※ 최대/최소 비율이 아직 2.5배 넘음 -> --target 을 올리거나 --cap 을 올려 보세요')

    (root / 'train_bal.txt').write_text('\n'.join(lines), encoding='utf-8')
    cfg2 = dict(cfg); cfg2['path'] = str(root); cfg2['train'] = 'train_bal.txt'
    for k in ('val', 'test'):
        if k in cfg2 and isinstance(cfg2[k], str): cfg2[k] = cfg2[k]
    yp = root / 'data_bal.yaml'
    yp.write_text(yaml.safe_dump(cfg2, allow_unicode=True), encoding='utf-8')
    print('저장:', yp)

    if a.train:
        from ultralytics import YOLO
        m = YOLO(a.model)
        m.train(data=str(yp), epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, device=a.device, name=a.name,
                copy_paste=0.3, mosaic=1.0, close_mosaic=5, scale=0.3, degrees=20, fliplr=0.5, flipud=0.5,
                hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, patience=15)


if __name__ == '__main__':
    main()
