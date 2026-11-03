"""Builds notebooks/train_student_kaggle.ipynb  (usage: python tools/build_student_nb.py <out.ipynb>)

Student model (self-training, step 2): COCO-pretrained YOLO26m again (not initialised from the teacher, no midterm weights),
trained on the labelled midterm images + 6,000 pseudo-labelled project images (cctv.pseudo_label)
  -> predict the 100 hand-labelled evaluation images and ALL 61k project images (input of the traffic analysis).
"""
import sys

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Student model — Bangkok CCTV project (2110531 DSDE)

Self-training step 2. The teacher (COCO YOLO26m trained on the labelled midterm images) labelled 6,000 project images;
boxes with confidence >= 0.4 are used as labels and uncertain boxes (0.15-0.4) are greyed out in the image.
The student starts again from COCO weights and learns from the midterm labels **and** the project cameras themselves.

Outputs (`/kaggle/working/student_out/`): `best.pt`, training curves, validation mAP on 3 held-out midterm cameras,
predictions on the 100 hand-labelled evaluation images (with and without TTA) and on all 61k project images (`all_pred.parquet`).
""")

code(r"""
import glob, os, shutil, subprocess, sys, traceback
def _log_exc(shell, etype, evalue, tb, tb_offset=None):
    with open('progress.log', 'a') as fh:
        fh.write(''.join(traceback.format_exception(etype, evalue, tb)))
    shell.showtraceback((etype, evalue, tb), tb_offset=tb_offset)
get_ipython().set_custom_exc((BaseException,), _log_exc)
def plog(msg):
    with open('progress.log', 'a') as fh:
        print(msg, file=fh)
whl = glob.glob('/kaggle/input/**/ultralytics-8.4.163-py3-none-any.whl', recursive=True)
if whl:   # Kaggle without internet: wheels + yolo26m.pt from the private dataset dsde-midterm-offline-pkgs
    PKG_DIR = os.path.dirname(whl[0])
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps'] + glob.glob(f'{PKG_DIR}/*.whl'), check=True)
    for f in ['yolo26m.pt', 'yolo26n.pt']:
        shutil.copy(f'{PKG_DIR}/{f}', f)
else:
    PKG_DIR = None
plog('install ok')
""")

code(r"""
import json, math, random, re, time, zipfile, contextlib, io
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, torch, cv2
from ultralytics import YOLO
from ultralytics.utils import USER_CONFIG_DIR
if PKG_DIR and not (USER_CONFIG_DIR / 'Arial.ttf').exists():
    shutil.copy(f'{PKG_DIR}/Arial.ttf', USER_CONFIG_DIR / 'Arial.ttf')
T0 = time.time(); N_GPU = torch.cuda.device_count()
SMOKE = os.environ.get('SMOKE_TEST') == '1'
if os.path.exists('/kaggle/input') and N_GPU == 0 and not SMOKE:
    raise RuntimeError('No GPU in this Kaggle session')
print('GPUs', [torch.cuda.get_device_name(i) for i in range(N_GPU)])
""")

md("## Config")
code(r"""
MODEL, IMGSZ, EPOCHS, PATIENCE, BATCH_PER_GPU, SEED = 'yolo26m.pt', 960, 30, 10, 8, 42
VAL_CAMS = ['1066', '182', '222']     # held-out midterm cameras for early stopping
PHOTO_FRAC = 0.5                      # share of training images that get one domain-matched photometric copy
CONF, CONF_ALL = 0.01, 0.1            # eval predictions kept down to 0.01; full-run predictions down to 0.1
TTA_ALL = False                       # full 61k run without TTA (about 3x faster); the eval set is scored both ways
PSEUDO_REPEAT = 1                     # copies of each pseudo-labelled image
PRED_BATCH = int(os.environ.get('PRED_BATCH', 32))
CLASSES = ['Car', 'Motorcycle', 'Bus', 'Truck', 'Tuktuk', 'Van', 'Pickup', 'Songthaew']
if SMOKE:
    MODEL, IMGSZ, EPOCHS, PRED_BATCH = 'yolo26n.pt', 320, 1, 8
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

KAGGLE = os.path.exists('/kaggle/input')
WORK = Path('/kaggle/working') if KAGGLE else Path('.')
OUT = WORK / 'student_out'; OUT.mkdir(parents=True, exist_ok=True)
TMP = Path('/tmp/student'); TMP.mkdir(parents=True, exist_ok=True)

def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True))
    return Path(hits[0]) if hits else None

# midterm data (labelled) and project data (unlabelled)
if KAGGLE:
    # Kaggle may mount a dataset zip as a file or already extracted: support both, and log what is there
    for root, dirs, fs in os.walk('/kaggle/input', followlinks=True):
        if root.count(os.sep) <= 5:
            plog(f'{root}: {sorted(dirs)[:8]} {[f for f in fs if not f.endswith(".jpg")][:8]}')
    def data_dir(marker, zip_name, dest):
        hits = [Path(r) for r, d, f in os.walk('/kaggle/input', followlinks=True) if marker in f or marker in d]
        if hits:
            return hits[0]
        z = find(zip_name)
        assert z is not None, f'{marker} / {zip_name} not found in /kaggle/input'
        zipfile.ZipFile(z).extractall(TMP / dest)
        return next(Path(r) for r, d, f in os.walk(TMP / dest) if marker in f or marker in d)
    MID = data_dir('train.csv', '2110531-dsde-2026-1.zip', 'midterm')
    PROJ_IMG = data_dir('cctv_images', 'cctv_images.zip', 'project') / 'cctv_images'
    while PROJ_IMG.is_dir() and not any(x.suffix == '.jpg' for x in next(PROJ_IMG.iterdir()).iterdir()):
        PROJ_IMG = next(PROJ_IMG.iterdir())       # cctv_images/cctv_images/<cam>/*.jpg
else:   # local run (from project/ or project/notebooks/): midterm data next door
    ROOT = Path('..') if Path('../labeling').exists() else Path('.')
    MID = ROOT / '../midterm/data/raw'; PROJ_IMG = ROOT / 'data/raw/cctv_images'
# File names contain Thai text whose encoding differs between unzip tools, so project images are matched by
# (camera id, timestamp) parsed from the name instead of by the full file name.
KEY_RE = re.compile(r'(\d+)_.*_(\d{8})_(\d{6})\.jpe?g$', re.IGNORECASE)
def key_of(name):
    m = KEY_RE.search(str(name).replace(chr(92), '/').split('/')[-1])
    return f'{m.group(1)}_{m.group(2)}_{m.group(3)}' if m else None
PROJ_INDEX = {key_of(p.name): p for p in PROJ_IMG.rglob('*.jpg')}
EVAL = pd.read_csv(find('eval_manifest.csv') if KAGGLE else ROOT / 'labeling/eval_set/manifest.csv')
PSEUDO = pd.read_csv(find('pseudo_select.csv') if KAGGLE else ROOT / 'labeling/pseudo_select.csv')
PLAB = pd.read_csv(find('pseudo_labels.csv') if KAGGLE else ROOT / 'data/silver/pseudo_labels.csv', dtype={'image': str})
if SMOKE:
    PSEUDO = PSEUDO.groupby('camera_id').head(2)
MID_IMG = next(p for p in [MID / 'train' / 'train', MID / 'train'] if p.is_dir() and any(p.glob('*.jpg')))
EVAL['path'] = EVAL.rel_path.map(key_of).map(PROJ_INDEX); PSEUDO['path'] = PSEUDO.rel_path.map(key_of).map(PROJ_INDEX)
assert EVAL.path.notna().all() and PSEUDO.path.notna().all(), 'project images not found'
print(MID_IMG, PROJ_IMG, len(PROJ_INDEX), 'project images |', len(EVAL), 'eval |', len(PSEUDO), 'pseudo'); plog(f'paths {MID_IMG} {PROJ_IMG} {len(PROJ_INDEX)}')
""")

md("## Midterm training data: cleaning, repeat-factor sampling, domain-matched photometric copies")
code(r"""
W, H = 352, 288
df = pd.read_csv(MID / 'train.csv')
files = sorted(p.name for p in MID_IMG.glob('*.jpg')); cam = lambda f: f.split('_')[0]

def box_iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1); ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)

c = df[df.image_id.isin(files)].copy()
for k, lim in [('x1', W), ('x2', W), ('y1', H), ('y2', H)]:
    c[k] = c[k].clip(0, lim)
c = c[~c.duplicated(['image_id', 'class_id', 'x1', 'y1', 'x2', 'y2'])]
c = c[((c.x2 - c.x1) >= 2) & ((c.y2 - c.y1) >= 2)]
bw, bh = c.x2 - c.x1, c.y2 - c.y1
c = c[~((np.minimum(bw, bh) <= 3) & (np.maximum(bw / bh, bh / bw) >= 4) & (c.class_id != 1))]   # label slivers
drop = []
for f, g in c.groupby('image_id'):
    if len(g) > 1:
        iou = np.triu(box_iou(g[['x1', 'y1', 'x2', 'y2']].values, g[['x1', 'y1', 'x2', 'y2']].values), 1)
        drop += [g.index[j] for i, j in zip(*np.where(iou > 0.9)) if g.class_id.iloc[i] == g.class_id.iloc[j]]
c = c.drop(index=list(set(drop))); by = dict(tuple(c.groupby('image_id')))
print('boxes', len(df), '->', len(c))

def photometric(im, rng):
    # domain-matched: project images are darker and lower contrast than the midterm images
    im = im.astype(np.float32); m = im.mean()
    im = (im - m) * rng.uniform(0.70, 0.90) + m
    im = 255 * np.clip(im / 255, 0, 1) ** rng.uniform(1.05, 1.30)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.3, 1.0))
    if rng.random() < 0.3:
        im = cv2.imdecode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(35, 85))])[1], cv2.IMREAD_COLOR)
    return im

Y = TMP / 'yolo'; shutil.rmtree(Y, ignore_errors=True); (Y / 'images').mkdir(parents=True); (Y / 'labels').mkdir()
def write(src, stem, transform=None):
    im = cv2.imread(str(MID_IMG / src))
    cv2.imwrite(str(Y / 'images' / f'{stem}.jpg'), transform(im) if transform else im)
    g = by.get(src)
    (Y / 'labels' / f'{stem}.txt').write_text('' if g is None else '\n'.join(
        f'{r.class_id} {(r.x1 + r.x2) / 2 / W:.6f} {(r.y1 + r.y2) / 2 / H:.6f} {(r.x2 - r.x1) / W:.6f} {(r.y2 - r.y1) / H:.6f}' for r in g.itertuples()))
    return str(Y / 'images' / f'{stem}.jpg')

f_c = c.groupby('class_id').image_id.nunique() / len(files); r_c = np.maximum(1, np.sqrt(0.15 / f_c)).clip(upper=4)
rng = np.random.default_rng(SEED); train, val = [], []
for f in files:
    p = write(f, Path(f).stem)
    if cam(f) in VAL_CAMS:
        val.append(p); continue
    r = r_c[by[f].class_id.unique()].max() if f in by else 1
    n = int(math.floor(r) + (rng.random() < r - math.floor(r)))
    train += [p] + [write(f, f'{Path(f).stem}__rep{k}', lambda im: photometric(im, rng)) for k in range(1, n)]
    if rng.random() < PHOTO_FRAC:
        train.append(write(f, f'{Path(f).stem}__dom', lambda im: photometric(im, rng)))
(Y / 'train.txt').write_text('\n'.join(train)); (Y / 'val.txt').write_text('\n'.join(val))
(Y / 'data.yaml').write_text(f"path: {Y}\ntrain: train.txt\nval: val.txt\nnc: 8\nnames: {CLASSES}\n")
# pseudo-labelled project images: label boxes -> YOLO labels, ignore boxes -> greyed out (YOLO letterbox grey 114)
pl = dict(tuple(PLAB.groupby('image'))); n_pl = 0
for key in PSEUDO.rel_path.map(key_of):
    im = cv2.imread(str(PROJ_INDEX[key])); h, w = im.shape[:2]
    g = pl.get(key, PLAB.iloc[:0])
    lab = g[g.kind == 'label']
    mask = np.zeros((h, w), bool)          # grey = ignore regions minus every label box (labelled vehicles stay intact)
    for r in g[g.kind == 'ignore'].itertuples():
        mask[max(0, int(r.y1) - 1):int(r.y2) + 2, max(0, int(r.x1) - 1):int(r.x2) + 2] = True
    for r in lab.itertuples():
        mask[max(0, int(r.y1)):int(r.y2) + 1, max(0, int(r.x1)):int(r.x2) + 1] = False
    im[mask] = 114
    for k in range(PSEUDO_REPEAT):
        stem = f'pl_{key}__{k}'
        cv2.imwrite(str(Y / 'images' / f'{stem}.jpg'), im)
        (Y / 'labels' / f'{stem}.txt').write_text('\n'.join(
            f'{r.class_id} {(r.x1 + r.x2) / 2 / w:.6f} {(r.y1 + r.y2) / 2 / h:.6f} {(r.x2 - r.x1) / w:.6f} {(r.y2 - r.y1) / h:.6f}' for r in lab.itertuples()))
        train.append(str(Y / 'images' / f'{stem}.jpg')); n_pl += 1
(Y / 'train.txt').write_text('\n'.join(train))
print('train images', len(train), f'({n_pl} pseudo-labelled) | val images', len(val)); plog(f'data train {len(train)} pseudo {n_pl} val {len(val)}')
""")

md("## Train")
code(r"""
args = dict(data=str(Y / 'data.yaml'), imgsz=IMGSZ, epochs=EPOCHS, patience=PATIENCE, seed=SEED, deterministic=True,
            cos_lr=True, close_mosaic=10, cache='ram', workers=4, plots=True, project=str(TMP / 'runs'), name='student', exist_ok=True,
            fraction=0.1 if SMOKE else 1.0)
try:
    YOLO(MODEL).train(batch=BATCH_PER_GPU * max(N_GPU, 1), device=list(range(N_GPU)) if N_GPU > 1 else (0 if N_GPU else 'cpu'), **args)
except Exception as e:
    print('multi-GPU failed, retrying on 1 device:', repr(e)[:200])
    YOLO(MODEL).train(batch=BATCH_PER_GPU, device=0 if N_GPU else 'cpu', **args)
run = TMP / 'runs' / 'student'
for fn in ['weights/best.pt', 'results.csv', 'args.yaml', 'confusion_matrix_normalized.png', 'results.png']:
    if (run / fn).exists():
        shutil.copy(run / fn, OUT / Path(fn).name)
plog(f'trained in {(time.time() - T0) / 3600:.2f} h')
""")

md("## Validation (3 held-out midterm cameras, pycocotools mAP@50) and project predictions")
code(r"""
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
model = YOLO(str(OUT / 'best.pt'))

def predict(paths, names, augment=True, conf=CONF):
    rows = []
    for i in range(0, len(paths), PRED_BATCH):
        for name, r in zip(names[i:i + PRED_BATCH], model.predict([str(p) for p in paths[i:i + PRED_BATCH]], imgsz=IMGSZ, conf=conf,
                                                                  max_det=300, augment=augment, verbose=False, device=0 if N_GPU else 'cpu')):
            b = r.boxes
            for (x1, y1, x2, y2), k, s in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()):
                rows.append((name, int(k), float(s), float(x1), float(y1), float(x2), float(y2)))
    return pd.DataFrame(rows, columns=['image', 'class_id', 'confidence', 'x1', 'y1', 'x2', 'y2'])

def map50(gt, pred, imgs):
    fid = {f: i for i, f in enumerate(imgs)}; gt = gt[gt.image_id.isin(fid)]; pred = pred[pred.image.isin(fid)]
    ds = {'images': [{'id': i} for i in fid.values()], 'categories': [{'id': k} for k in range(8)],
          'annotations': [{'id': k + 1, 'image_id': fid[r.image_id], 'category_id': int(r.class_id), 'bbox': [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1],
                           'area': (r.x2 - r.x1) * (r.y2 - r.y1), 'iscrowd': 0} for k, r in enumerate(gt.itertuples())]}
    dets = [{'image_id': fid[r.image], 'category_id': int(r.class_id), 'score': r.confidence, 'bbox': [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1]} for r in pred.itertuples()]
    if not dets:
        return 0.0, {}
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(); cg.dataset = ds; cg.createIndex(); E = COCOeval(cg, cg.loadRes(dets), 'bbox'); E.evaluate(); E.accumulate(); E.summarize()
    pr = E.eval['precision'][0, :, :, 0, 2]
    return round(float(E.stats[1]), 4), {CLASSES[k]: (round(float(pr[:, k][pr[:, k] > -1].mean()), 4) if (pr[:, k] > -1).any() else None) for k in range(8)}

vfiles = [f for f in files if cam(f) in VAL_CAMS]
vp = predict([MID_IMG / f for f in vfiles], vfiles); vp.to_csv(OUT / 'val_pred.csv', index=False)
m, per = map50(df, vp, vfiles)
ep = predict(list(EVAL.path), list(EVAL.eval_name)); ep.to_csv(OUT / 'eval_pred.csv', index=False)
predict(list(EVAL.path), list(EVAL.eval_name), augment=False).to_csv(OUT / 'eval_pred_notta.csv', index=False)
plog(f'eval done {(time.time() - T0) / 3600:.2f} h')
# all project images (the traffic analysis input), in parts of 5,000 so progress is visible in progress.log
keys = sorted(k for k in PROJ_INDEX if k)
if SMOKE:
    keys = keys[:40]
parts = []
for i in range(0, len(keys), 5000):
    parts.append(predict([PROJ_INDEX[k] for k in keys[i:i + 5000]], keys[i:i + 5000], augment=TTA_ALL, conf=CONF_ALL))
    plog(f'all images {min(i + 5000, len(keys))}/{len(keys)} {(time.time() - T0) / 3600:.2f} h')
allp = pd.concat(parts, ignore_index=True); allp.to_parquet(OUT / 'all_pred.parquet', index=False)
meta = {'model': MODEL, 'imgsz': IMGSZ, 'epochs': EPOCHS, 'val_cams': VAL_CAMS, 'val_map50': m, 'val_ap': per,
        'train_images': len(train), 'pseudo_images': n_pl, 'photo_frac': PHOTO_FRAC, 'eval_images': len(EVAL),
        'all_images': len(keys), 'all_boxes': len(allp), 'all_boxes_conf_0.4': int((allp.confidence >= 0.4).sum()),
        'tta_all': TTA_ALL, 'hours': round((time.time() - T0) / 3600, 2), 'gpus': N_GPU}
json.dump(meta, open(OUT / 'metrics.json', 'w'), indent=2); plog(json.dumps(meta)); print(json.dumps(meta, indent=1))
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}, 'language_info': {'name': 'python'}}
nbf.write(nb, sys.argv[1]); print('wrote', sys.argv[1])
