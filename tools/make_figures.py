"""Figures for the slides -> reports/figures/*.png   (python tools/make_figures.py, with PYTHONPATH=src)

Diagrams (architecture, Airflow DAG, self-training) and data figures (domain shift, scraping sources,
pseudo-label example, hand labels vs model). Figures that need the student model are made by later steps.
"""
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from cctv import config  # noqa: E402

OUT = config.REPORTS / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
MID_IMG = config.ROOT.parent / 'midterm' / 'data' / 'raw' / 'train' / 'train'
TEACHER = config.DATA / 'models' / 'teacher' / 'teacher_out'
EVAL = config.ROOT / 'labeling' / 'eval_set'

# reference categorical palette (fixed order) + text / surface tokens
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#6250d6', '#e34948'
INK, INK2, MUTED, SURFACE, LINE = '#0b0b0b', '#52514e', '#8a8984', '#fcfcfb', '#d9d8d3'
TINT = {BLUE: '#e3eefb', ORANGE: '#fde8df', AQUA: '#dff4ec', YELLOW: '#fdf1d6', VIOLET: '#e9e6fa', MUTED: '#efeeea'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK, 'axes.edgecolor': LINE,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'figure.facecolor': SURFACE,
                     'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', (OUT / name).relative_to(config.ROOT))


def box(ax, x, y, w, h, title, sub='', color=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.06', fc=TINT[color], ec=color, lw=1.6))
    ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha='center', va='center', fontsize=11.5, weight='bold', color=INK)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha='center', va='center', fontsize=8.8, color=INK2, linespacing=1.3)


def arrow(ax, a, b, color=MUTED, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=14, lw=1.4, color=color, connectionstyle=f'arc3,rad={rad}'))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis('off')
    return fig, ax


def architecture():
    fig, ax = canvas(14, 6.2)
    ax.text(0.1, 5.85, 'Data architecture: medallion layers, orchestrated by Airflow', fontsize=15, weight='bold')
    for x, t, c in [(0.2, 'Sources', MUTED), (3.1, 'Bronze', ORANGE), (6.0, 'Silver', BLUE), (8.9, 'Gold', AQUA), (11.8, 'Serve', VIOLET)]:
        ax.text(x + 1.15, 5.25, t, ha='center', fontsize=12, weight='bold', color=c)
    box(ax, 0.2, 3.6, 2.3, 1.3, 'CCTV images', '61,319 JPG, 100 cameras\n25-31 Aug 2026', MUTED)
    box(ax, 0.2, 0.3, 2.3, 1.3, 'Web / APIs', 'Open-Meteo, OSM, Wikipedia,\nWikidata, Air4Thai', MUTED)
    box(ax, 3.1, 3.6, 2.3, 1.3, 'Image catalogue', 'size, brightness,\ncontrast, dHash', ORANGE)
    box(ax, 3.1, 1.9, 2.3, 1.3, 'Image QC', 'placeholder, frozen,\nblank -> 98.2% usable', ORANGE)
    box(ax, 6.0, 3.6, 2.3, 1.3, 'Detector (Kaggle GPU)', 'YOLO26m student\non usable images', MUTED)
    box(ax, 6.0, 1.9, 2.3, 1.3, 'Detections + counts', 'boxes, 4 groups, PCU,\nvehicles in view / image', BLUE)
    box(ax, 6.0, 0.3, 2.3, 1.3, 'External data', 'weather, PM2.5,\nroads, districts', BLUE)
    box(ax, 8.9, 2.3, 2.3, 2.2, 'camera x hour', 'mean vehicles, PCU/lane,\nrelative index,\n+ weather, road, district\n(DuckDB + Parquet)', AQUA)
    box(ax, 8.9, 0.3, 2.3, 1.4, 'Quality gate', '8 data checks\n(validate_gold)', AQUA)
    box(ax, 11.8, 3.0, 2.0, 1.5, 'Streamlit', 'dashboard\n7 tabs', VIOLET)
    box(ax, 11.8, 1.0, 2.0, 1.5, 'Insights', 'slides + video', VIOLET)
    for a, b in [((2.5, 4.25), (3.1, 4.25)), ((4.25, 3.6), (4.25, 3.2)), ((5.4, 2.7), (6.0, 3.9)), ((7.15, 3.6), (7.15, 3.2)),
                 ((2.5, 0.95), (6.0, 0.95)), ((8.3, 2.7), (8.9, 3.1)), ((8.3, 0.95), (8.9, 2.6)),
                 ((10.05, 2.3), (10.05, 1.7)), ((11.2, 3.6), (11.8, 3.75)), ((11.2, 2.9), (11.8, 1.75))]:
        arrow(ax, a, b)
    save(fig, '01_architecture.png')


def airflow_dag():
    fig, ax = canvas(14, 5.6)
    ax.text(0.1, 5.25, 'Airflow DAG  cctv_pipeline', fontsize=15, weight='bold')
    ax.text(0.1, 4.95, 'idempotent tasks: ingest / qc skip when up to date, scrapers read their cache, retries on API calls', fontsize=9.5, color=INK2)
    W, H = 1.9, 0.7
    c0, c1, c2, c4, c5 = 0.2, 2.6, 5.0, 9.8, 12.0
    nodes = {'check_raw': (c0, 2.2, ORANGE), 'ingest': (c1, 4.0, ORANGE), 'qc': (c2, 4.0, ORANGE), 'summary': (c2, 2.2, BLUE),
             'get_predictions': (c0, 0.2, VIOLET), 'evaluate_model': (c1, 0.2, VIOLET),
             'aggregate': (c4, 2.2, AQUA), 'validate_gold': (c5, 2.2, AQUA), 'analyze': (c5, 1.0, AQUA)}
    for n, (x, y, c) in nodes.items():
        box(ax, x, y, W, H, n, '', c)
    # the 9 scraper tasks (one per source in cctv.scrape.run_all.SCRAPERS) drawn as one stacked group
    box(ax, c1, 1.25, W, 2.45, 'scrape  x9', 'weather_air, osm_roads,\nwikipedia, osm_pois,\nosm_context, osm_places,\nwikidata,\nwikidata_images,\nair4thai', BLUE)
    ax.text(c1 + W / 2, 1.05, 'parallel, retries = 3', ha='center', fontsize=8.5, color=BLUE)
    nodes['scrape'] = (c1, 2.2, BLUE)
    L = lambda n: (nodes[n][0], nodes[n][1] + H / 2)
    R = lambda n: (nodes[n][0] + W, nodes[n][1] + H / 2)
    for a, b in [('check_raw', 'ingest'), ('ingest', 'qc'), ('check_raw', 'scrape'), ('scrape', 'summary'), ('get_predictions', 'evaluate_model'),
                 ('evaluate_model', 'aggregate'), ('summary', 'aggregate'), ('qc', 'aggregate'), ('aggregate', 'validate_gold')]:
        arrow(ax, R(a), L(b))
    arrow(ax, (c5 + W / 2, 2.2), (c5 + W / 2, 1.0 + H))
    ax.text(c4, 0.35, '18 tasks · gate: 8 data-quality checks', fontsize=9.5, color=INK2)
    save(fig, '02_airflow_dag.png')


def self_training():
    fig, ax = canvas(14, 4.9)
    ax.text(0.1, 4.6, 'Self-training: a new model for new cameras (no midterm weights)', fontsize=15, weight='bold')
    box(ax, 0.2, 1.6, 2.4, 1.6, 'Midterm labels', '20 other cameras\n~3,800 images\n+ darker / low-contrast copies', ORANGE)
    box(ax, 3.3, 1.6, 2.4, 1.6, 'Teacher', 'YOLO26m from COCO\nval mAP@50 0.51\n(3 held-out cameras)', BLUE)
    box(ax, 6.4, 1.6, 2.4, 1.6, 'Pseudo-labels', '6,000 project images\nconf >= 0.4 -> label\n0.15-0.4 -> grey out', YELLOW)
    box(ax, 9.5, 1.6, 2.4, 1.6, 'Student', 'YOLO26m from COCO\nmidterm + pseudo\n-> detect all 61k', AQUA)
    box(ax, 6.4, 0.05, 2.4, 1.1, '100 hand labels', 'evaluation only\n(1 per camera, 20 night)', MUTED)
    box(ax, 12.3, 1.75, 1.5, 1.3, 'Dashboard', 'counts per\ncamera-hour', VIOLET)
    for a, b in [((2.6, 2.4), (3.3, 2.4)), ((5.7, 2.4), (6.4, 2.4)), ((8.8, 2.4), (9.5, 2.4)), ((11.9, 2.4), (12.3, 2.4))]:
        arrow(ax, a, b)
    arrow(ax, (1.4, 3.2), (10.7, 3.2), color=ORANGE, rad=-0.15)
    ax.text(6.05, 3.55, 'midterm labels again', ha='center', fontsize=9, color=ORANGE)
    arrow(ax, (6.4, 0.6), (4.5, 1.6), color=MUTED); arrow(ax, (8.8, 0.6), (10.7, 1.6), color=MUTED)
    ax.text(3.2, 0.45, 'score teacher', fontsize=9, color=INK2); ax.text(9.5, 0.45, 'score student', fontsize=9, color=INK2)
    save(fig, '03_self_training.png')


def domain_shift():
    qc = pd.read_parquet(config.BRONZE / 'images_qc.parquet')
    qc = qc[qc.usable]
    mids = sorted(glob.glob(str(MID_IMG / '*.jpg')))
    rng = np.random.default_rng(0)
    sample = [mids[i] for i in rng.choice(len(mids), min(800, len(mids)), replace=False)]
    ms = np.array([(g.mean(), g.std()) for g in (np.asarray(Image.open(f).convert('L'), np.float32) for f in sample)])
    fig = plt.figure(figsize=(14, 6.4))
    fig.suptitle('Domain shift: the project cameras are new, darker and lower-contrast', x=0.01, ha='left', fontsize=15, weight='bold')
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1], hspace=0.35, wspace=0.15)
    proj = qc[~qc.night].sample(2, random_state=3)
    imgs = [(Image.open(sample[0]), 'midterm camera'), (Image.open(sample[5]), 'midterm camera')] + \
           [(Image.open(config.RAW_IMAGES / r), 'project camera') for r in proj.rel_path]
    for i, (im, t) in enumerate(imgs):
        a = fig.add_subplot(gs[0, i]); a.imshow(im); a.axis('off')
        a.set_title(t, fontsize=11, color=ORANGE if 'midterm' in t else BLUE)
    for j, (col, k, label) in enumerate([(0, 'mean', 'brightness (mean grey level)'), (1, 'std', 'contrast (grey-level std)')]):
        a = fig.add_subplot(gs[1, j * 2:j * 2 + 2])
        bins = np.linspace(0, 255 if k == 'mean' else 110, 50)
        a.hist(ms[:, col], bins=bins, density=True, color=ORANGE, alpha=0.75, label=f'midterm (mean {ms[:, col].mean():.0f})', edgecolor=SURFACE, lw=0.5)
        a.hist(qc[k], bins=bins, density=True, color=BLUE, alpha=0.6, label=f'project (mean {qc[k].mean():.0f})', edgecolor=SURFACE, lw=0.5)
        a.set_xlabel(label); a.set_yticks([]); a.legend(frameon=False, loc='upper right')
    save(fig, '04_domain_shift.png')


def scraping_table():
    rows = [['Open-Meteo archive (ERA5)', 'REST API', 'hourly weather: rain, temperature,\nhumidity, wind', '16,800 rows'],
            ['Open-Meteo air quality (CAMS)', 'REST API', 'hourly PM2.5, PM10, CO, NO2', '16,800 rows'],
            ['OpenStreetMap\nOverpass + Nominatim','REST API, 1 batched query,\n1 req/s reverse geocoding', 'road class, lanes, one-way,\nmax speed, district', '100 cameras'],
            ['Wikipedia: districts of Bangkok', 'HTML table scraping', 'district population, Thai name,\npostal code', '50 districts']]
    fig, ax = plt.subplots(figsize=(13, 3.6)); ax.axis('off')
    ax.set_title('Web scraping: 3 external sources joined to every camera-hour', loc='left', fontsize=15, weight='bold')
    t = ax.table(cellText=rows, colLabels=['Source', 'Method', 'What it adds', 'Size'], loc='center', cellLoc='left',
                 colWidths=[0.28, 0.24, 0.32, 0.12])
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 2.6)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(LINE)
        if r == 0:
            cell.set_text_props(weight='bold', color=INK); cell.set_facecolor(TINT[BLUE])
    fig.text(0.01, -0.02, 'Raw responses cached with request URL and time (re-runs are offline). Air4Thai was tested first but only serves data from 1 Sep 2026.',
             fontsize=9, color=INK2)
    save(fig, '05_scraping_sources.png')


def _draw(im, boxes, color, width=2, scale=2):
    im = im.convert('RGB').resize((im.width * scale, im.height * scale)); d = ImageDraw.Draw(im)
    for x1, y1, x2, y2 in boxes:
        d.rectangle([x1 * scale, y1 * scale, x2 * scale, y2 * scale], outline=color, width=width)
    return im


def pseudo_example():
    pl = pd.read_csv(config.SILVER / 'pseudo_labels.csv', dtype={'image': str})
    key = '112_20260825_181041'
    f = glob.glob(str(config.RAW_IMAGES / '112' / f'*{key[4:]}.jpg'))[0]
    im = Image.open(f).convert('RGB'); g = pl[pl.image == key]
    lab, ign = g[g.kind == 'label'], g[g.kind == 'ignore']
    a = np.asarray(im).copy(); mask = np.zeros(a.shape[:2], bool)
    for r in ign.itertuples():
        mask[max(0, int(r.y1) - 1):int(r.y2) + 2, max(0, int(r.x1) - 1):int(r.x2) + 2] = True
    for r in lab.itertuples():
        mask[max(0, int(r.y1)):int(r.y2) + 1, max(0, int(r.x1)):int(r.x2) + 1] = False
    a[mask] = 114
    hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.6))
    fig.suptitle('Pseudo-label: what the student is trained on', x=0.01, ha='left', fontsize=15, weight='bold')
    axs[0].imshow(im); axs[0].set_title('project image (camera 112, 18:10)', fontsize=11)
    axs[1].imshow(_draw(Image.fromarray(a), lab[['x1', 'y1', 'x2', 'y2']].values, hexrgb(AQUA)))
    axs[1].set_title(f'{len(lab)} label boxes (conf >= 0.4), {len(ign)} uncertain regions greyed out', fontsize=11)
    for x in axs:
        x.axis('off')
    save(fig, '06_pseudo_label_example.png')


def labels_vs_model():
    sys.path.insert(0, str(config.ROOT / 'src'))
    from cctv.evaluate import load_gt
    man, gt = load_gt()
    p = pd.read_csv(TEACHER / 'eval_pred.csv'); p = p[p.confidence >= 0.3]
    names = ['595_20260831_070541.jpg', '1076_20260831_155106.jpg', '604_20260830_113559.jpg', man[man.night].eval_name.iloc[0]]
    hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.9))
    fig.suptitle('Evaluation set: hand labels (green) vs teacher boxes (orange)', x=0.01, ha='left', fontsize=15, weight='bold')
    for a, n in zip(axs, names):
        im = _draw(Image.open(EVAL / 'images' / n), gt[gt.image == n][['x1', 'y1', 'x2', 'y2']].values, hexrgb(AQUA), 3)
        im = _draw(im, p[p.image == n][['x1', 'y1', 'x2', 'y2']].values * 2, hexrgb(ORANGE), 2, scale=1)
        a.imshow(im); a.axis('off'); a.set_title(f'{"night, " if n in set(man[man.night].eval_name) else ""}camera {n.split("_")[0]}', fontsize=10)
    fig.text(0.01, -0.03, 'Hand-drawn boxes are about 1.5x larger than model boxes, so mAP@50 under-states the model; mAP@30 and count error are also reported.',
             fontsize=9.5, color=INK2)
    save(fig, '07_labels_vs_model.png')


def qc_overview():
    qc = pd.read_parquet(config.BRONZE / 'images_qc.parquet')
    flags = ['placeholder', 'frozen', 'low_contrast', 'duplicate_ts', 'decode_error']
    n = {f: int(qc[f].sum()) for f in flags}
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.set_title(f'Image QC: {qc.usable.mean():.1%} of {len(qc):,} images usable', loc='left', fontsize=15, weight='bold')
    y = np.arange(len(flags))[::-1]
    ax.barh(y, [n[f] for f in flags], color=ORANGE, height=0.55)
    for yi, f in zip(y, flags):
        ax.text(n[f] + 8, yi, f'{n[f]:,}', va='center', fontsize=10, color=INK)
    ax.set_yticks(y, ['placeholder (blank / test pattern)', 'frozen (same frame repeated)', 'low contrast (no signal)', 'duplicate timestamp', 'decode error'])
    ax.set_xlabel('images removed'); ax.grid(axis='x', color=LINE, lw=0.6); ax.set_axisbelow(True)
    save(fig, '08_qc_overview.png')


if __name__ == '__main__':
    for f in [architecture, airflow_dag, self_training, domain_shift, scraping_table, pseudo_example, labels_vs_model, qc_overview]:
        try:
            f()
        except Exception as e:  # one missing input should not stop the other figures
            print('skipped', f.__name__, '-', repr(e)[:200])
