"""Pseudo-labels for the student model, from the teacher's predictions on 6,000 project images.

  python -m cctv.pseudo_label [teacher_out_dir]   -> data/silver/pseudo_labels.csv + reports/pseudo_labels.md

* label  : teacher confidence >= HI (precision about 0.77 on the hand-labelled set, IoU 0.3, class-agnostic)
* ignore : LO <= confidence < HI and not overlapping a label box. These regions are greyed out in the student's
           training images, so the student is neither taught that they are background nor forced to call them vehicles.
Duplicate boxes of different classes on the same vehicle (IoU > 0.7) keep the most confident one.
Thresholds were chosen on the hand-labelled set (cctv.evaluate) only, never on the student's own results.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cctv import config

HI, LO, DUP_IOU, MIN_SIDE = 0.4, 0.15, 0.7, 3
TEACHER = config.ROOT / 'data' / 'models' / 'teacher' / 'teacher_out'
OUT = config.SILVER / 'pseudo_labels.csv'


def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1); ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


def select(g):
    """one image: drop cross-class duplicates, then split into label / ignore boxes"""
    g = g[g.confidence >= LO].sort_values('confidence', ascending=False)
    g = g[((g.x2 - g.x1) >= MIN_SIDE) & ((g.y2 - g.y1) >= MIN_SIDE)]
    if g.empty:
        return g.assign(kind=[])
    B = g[['x1', 'y1', 'x2', 'y2']].values
    m = iou(B, B); keep = np.ones(len(g), bool)
    for i in range(len(g)):
        if keep[i]:
            keep[i + 1:] &= m[i, i + 1:] <= DUP_IOU
    g, m = g[keep], m[np.ix_(keep, keep)]
    lab = (g.confidence >= HI).values
    near_label = (m[:, lab] > 0.5).any(axis=1) if lab.any() else np.zeros(len(g), bool)
    kind = np.where(lab, 'label', np.where(near_label, 'drop', 'ignore'))
    return g.assign(kind=kind)[kind != 'drop']


def main(argv=None):
    src = Path(argv[0]) if argv else TEACHER
    pred = pd.read_csv(src / 'pseudo_pred.csv')
    images = pd.read_csv(config.ROOT / 'labeling' / 'pseudo_select.csv')
    out = pd.concat([select(g) for _, g in pred.groupby('image')], ignore_index=True)
    out.to_csv(OUT, index=False)

    lab = out[out.kind == 'label']
    per = lab.groupby('image').size().reindex(out.image.unique(), fill_value=0)
    night = set(images[images.night].rel_path.map(lambda p: '_'.join(Path(p).stem.split('_')[i] for i in (0, -2, -1))))
    cls = lab.class_id.map(dict(enumerate(config.CLASSES))).value_counts()
    lines = ['# Pseudo-labels (teacher -> student)', '',
             f'* teacher predictions on {len(images):,} project images (60 per camera, spread over the day)',
             f'* label boxes (conf >= {HI}): **{len(lab):,}** | ignore regions ({LO} <= conf < {HI}, greyed out): {(out.kind == "ignore").sum():,}',
             f'* images with at least one label box: {(per > 0).sum():,} / {len(images):,} | boxes per image: median {per.median():.0f}, max {per.max()}',
             f'* night images: {len(night)} | label boxes per night image: {lab[lab.image.isin(night)].groupby("image").size().mean():.1f} '
             f'(day: {lab[~lab.image.isin(night)].groupby("image").size().mean():.1f})', '',
             '| class | label boxes | share |', '|---|---|---|']
    lines += [f'| {c} | {cls.get(c, 0):,} | {cls.get(c, 0) / len(lab):.1%} |' for c in config.CLASSES]
    (config.REPORTS / 'pseudo_labels.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
