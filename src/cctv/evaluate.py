"""Evaluate a detector on the 100 hand-labelled project images (labeling/eval_set).

  python -m cctv.evaluate <pred.csv> [--name teacher]   -> reports/eval/<name>.md + <name>_counts.csv

pred.csv columns: image (eval_name), class_id, confidence, x1, y1, x2, y2 (pixels).
Ground truth: labeling/eval_set/labels/<stem>.txt in YOLO format; an image without a .txt has no vehicles.
Reports mAP@50 for the 8 classes and for the 4 analysis groups, and the per-image count error at several
confidence thresholds (the counts are what the traffic analysis uses).
"""
import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from cctv import config

EVAL_DIR = config.ROOT / 'labeling' / 'eval_set'
GROUPS = {'car_like': ['Car', 'Van', 'Pickup'], 'motorcycle': ['Motorcycle'],
          'heavy': ['Bus', 'Truck'], 'small_public': ['Tuktuk', 'Songthaew']}


def load_gt():
    man = pd.read_csv(EVAL_DIR / 'manifest.csv')
    rows = []
    for r in man.itertuples():
        w, h = Image.open(EVAL_DIR / 'images' / r.eval_name).size
        lab = EVAL_DIR / 'labels' / (Path(r.eval_name).stem + '.txt')
        for line in (lab.read_text().splitlines() if lab.exists() else []):
            if line.strip():
                k, cx, cy, bw, bh = line.split()
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                rows.append((r.eval_name, int(k), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    gt = pd.DataFrame(rows, columns=['image', 'class_id', 'x1', 'y1', 'x2', 'y2'])
    return man, gt


def map50(gt, pred, images, names, iou_thr=0.5):
    """COCO mAP at one IoU threshold (default 0.5) and AP per class, for boxes whose class_id indexes `names`."""
    fid = {f: i for i, f in enumerate(images)}
    coco_gt = COCO()
    coco_gt.dataset = {'images': [{'id': i} for i in fid.values()],
                       'categories': [{'id': k} for k in range(len(names))],
                       'annotations': [{'id': j + 1, 'image_id': fid[r.image], 'category_id': int(r.class_id), 'iscrowd': 0,
                                        'bbox': [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1], 'area': (r.x2 - r.x1) * (r.y2 - r.y1)}
                                       for j, r in enumerate(gt.itertuples())]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
        if pred.empty:
            return 0.0, {n: 0.0 for n in names}
        dt = coco_gt.loadRes([{'image_id': fid[r.image], 'category_id': int(r.class_id), 'score': float(r.confidence),
                               'bbox': [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1]} for r in pred.itertuples()])
        E = COCOeval(coco_gt, dt, 'bbox')
        E.params.iouThrs = np.array([iou_thr]); E.params.maxDets = [300]
        E.evaluate(); E.accumulate()
    pr = E.eval['precision'][0, :, :, 0, -1]
    per = {n: (round(float(pr[:, k][pr[:, k] > -1].mean()), 4) if (pr[:, k] > -1).any() else None) for k, n in enumerate(names)}
    valid = [v for v in per.values() if v is not None]
    return round(float(np.mean(valid)), 4) if valid else 0.0, per


def to_groups(df):
    gid = {config.CLASSES.index(c): g for g, (_, cs) in enumerate(GROUPS.items()) for c in cs}
    return df.assign(class_id=df.class_id.map(gid))


def count_table(man, gt, pred, conf):
    """per-image vehicle counts (total + groups): ground truth vs predictions at confidence >= conf"""
    def counts(df):
        g = to_groups(df).assign(group=lambda d: d.class_id.map(dict(enumerate(GROUPS))))
        c = g.pivot_table(index='image', columns='group', values='x1', aggfunc='count').reindex(man.eval_name).reindex(columns=list(GROUPS))
        c = c.fillna(0).astype(int)
        c['total'] = c.sum(axis=1)
        return c
    return counts(gt), counts(pred[pred.confidence >= conf])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('pred'); ap.add_argument('--name', default='teacher')
    a = ap.parse_args(argv)
    man, gt = load_gt()
    pred = pd.read_csv(a.pred)
    images = list(man.eval_name)
    m8, per8 = map50(gt, pred, images, config.CLASSES)
    m4, per4 = map50(to_groups(gt), to_groups(pred), images, list(GROUPS))
    m8_30, _ = map50(gt, pred, images, config.CLASSES, 0.3)
    m4_30, per4_30 = map50(to_groups(gt), to_groups(pred), images, list(GROUPS), 0.3)
    night = set(man[man.night].eval_name)
    m_day, _ = map50(gt[~gt.image.isin(night)], pred[~pred.image.isin(night)], [i for i in images if i not in night], config.CLASSES)
    m_night, _ = map50(gt[gt.image.isin(night)], pred[pred.image.isin(night)], [i for i in images if i in night], config.CLASSES)

    lines = [f'# Evaluation on the hand-labelled project set: {a.name}', '',
             f'* images: {len(images)} ({len(night)} night) | ground-truth boxes: {len(gt):,} | predictions: {len(pred):,}',
             f'* **mAP@50, 8 classes: {m8}** (day {m_day}, night {m_night})', f'* **mAP@50, 4 groups: {m4}**',
             f'* mAP@30 (the hand-drawn boxes are looser than the model boxes, median area x1.5): 8 classes {m8_30}, 4 groups {m4_30}', '',
             '| class | GT boxes | AP@50 |', '|---|---|---|']
    lines += [f'| {c} | {(gt.class_id == k).sum()} | {per8[c]} |' for k, c in enumerate(config.CLASSES)]
    lines += ['', '| group | AP@50 | AP@30 |', '|---|---|---|'] + [f'| {g} | {per4[g]} | {per4_30[g]} |' for g in GROUPS]
    lines += ['', '## Count error per image (what the traffic analysis uses)', '',
              '| conf | MAE total | bias total | ' + ' | '.join(f'MAE {g}' for g in GROUPS) + ' | corr total |',
              '|---' * (3 + len(GROUPS) + 1) + '|']
    best = None
    for conf in [0.2, 0.3, 0.4, 0.5, 0.6]:
        g, p = count_table(man, gt, pred, conf)
        err = p - g
        mae = err.abs().mean()
        corr = np.corrcoef(g.total, p.total)[0, 1]
        lines.append(f'| {conf} | {mae.total:.2f} | {err.total.mean():+.2f} | ' + ' | '.join(f'{mae[k]:.2f}' for k in GROUPS) + f' | {corr:.3f} |')
        if best is None or mae.total < best[1]:
            best = (conf, mae.total, g.join(p, rsuffix='_pred'))
    lines += ['', f'* lowest total-count MAE at conf {best[0]} (mean true count per image {best[2].total.mean():.1f})']
    out = config.REPORTS / 'eval'
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{a.name}.md').write_text('\n'.join(lines), encoding='utf-8')
    best[2].to_csv(out / f'{a.name}_counts.csv')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main())
