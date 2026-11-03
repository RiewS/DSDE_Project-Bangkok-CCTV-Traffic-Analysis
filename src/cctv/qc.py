"""Step 2 - quality control of the raw images (bronze -> bronze/images_qc.parquet + reports/qc/).

  python -m cctv.qc

Flags per image (an image is `usable` when none of the blocking flags is set):
  decode_error*     file cannot be decoded
  bad_name*         camera id / timestamp cannot be parsed from the file name
  duplicate_ts*     same camera and same timestamp as another file
  placeholder*      exact same picture appears on >= 2 cameras (white 'no image' frame, gst test pattern)
  low_contrast*     grey std < QC_LOW_CONTRAST_STD   (blank / "no signal" frame)
  frozen*           practically identical to the previous frame (camera stream stuck)
  too_dark / too_bright / outside_hours / odd_size      informative only
  night             capture after NIGHT_FROM_HOUR (for day/night analysis)
Outages: gaps > QC_GAP_MINUTES between two consecutive frames of a camera.
"""
import sys

import matplotlib
import numpy as np
import pandas as pd

from cctv import config

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

BLOCKING = ['decode_error', 'bad_name', 'duplicate_ts', 'placeholder', 'low_contrast', 'frozen']


def flag(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(['camera_id', 'ts']).copy()
    df['decode_error'] = ~df.decode_ok
    df['bad_name'] = ~df.parse_ok
    df['duplicate_ts'] = df.duplicated(['camera_id', 'ts'], keep='first') & df.ts.notna()
    sig = df.dhash + '_' + df['mean'].round(1).astype(str) + '_' + df['std'].round(1).astype(str)
    df['placeholder'] = df.decode_ok & sig.map(df.assign(sig=sig).groupby('sig').camera_id.nunique()).ge(2)
    df['low_contrast'] = df.decode_ok & (df['std'] < config.QC_LOW_CONTRAST_STD)
    df['too_dark'] = df.decode_ok & (df['mean'] < config.QC_DARK_MEAN)
    df['too_bright'] = df.decode_ok & (df['mean'] > config.QC_BRIGHT_MEAN)
    same_hash = df.dhash.eq(df.groupby('camera_id').dhash.shift())
    df['frozen'] = df.decode_ok & same_hash & (df.diff_prev < config.QC_FROZEN_DIFF)
    modal = df.groupby('camera_id')[['width', 'height']].transform(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    df['odd_size'] = df.decode_ok & ((df.width != modal.width) | (df.height != modal.height))
    hhmm = df.ts.dt.strftime('%H:%M')
    df['outside_hours'] = (hhmm < config.DAY_START) | (hhmm > config.DAY_END)
    df['night'] = df.hour >= config.NIGHT_FROM_HOUR
    df['gap_min'] = df.groupby('camera_id').ts.diff().dt.total_seconds() / 60
    # the cameras are only captured 06:00-21:00: the first frame of a day has no 'previous' frame on that day
    df.loc[df.groupby(['camera_id', 'date']).cumcount() == 0, 'gap_min'] = np.nan
    df['usable'] = ~df[BLOCKING].any(axis=1)
    return df


def camera_report(df: pd.DataFrame, cams: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby('camera_id')
    rep = pd.DataFrame({
        'images': g.size(), 'usable': g.usable.sum(),
        **{f: g[f].sum() for f in BLOCKING + ['too_dark', 'too_bright', 'odd_size', 'outside_hours']},
        'median_interval_min': g.gap_min.median().round(1),
        'outages': g.gap_min.apply(lambda s: int((s > config.QC_GAP_MINUTES).sum())),
        'outage_hours': g.gap_min.apply(lambda s: round(float(s[s > config.QC_GAP_MINUTES].sum()) / 60, 1)),
        'first': g.ts.min(), 'last': g.ts.max(), 'mean_brightness': g['mean'].mean().round(1)})
    rep['usable_pct'] = (rep.usable / rep.images * 100).round(1)
    rep = rep.join(cams.set_index('camera_id')[['image_count_reported', 'location_en', 'latitude', 'longitude']])
    rep['count_matches_info'] = rep.images == rep.image_count_reported
    return rep.reset_index().sort_values('usable_pct')


def system_outages(df: pd.DataFrame, min_share: float = 0.5) -> pd.DataFrame:
    """10-minute slots in capture hours where fewer than `min_share` of the cameras delivered a frame
    (scraper / platform down for everybody, not a single camera)."""
    n_cam = df.camera_id.nunique()
    got = df.assign(slot=df.ts.dt.floor('10min')).groupby('slot').camera_id.nunique()
    days = pd.date_range(df.ts.min().normalize(), df.ts.max().normalize(), freq='D')
    slots = pd.DatetimeIndex([d + pd.Timedelta(minutes=m) for d in days for m in range(6 * 60, 21 * 60, 10)])
    got = got.reindex(slots, fill_value=0)
    low = got[got < min_share * n_cam]
    if low.empty:
        return pd.DataFrame(columns=['start', 'end', 'minutes', 'cameras_reporting'])
    run = (low.index.to_series().diff() != pd.Timedelta(minutes=10)).cumsum()
    return pd.DataFrame([{'start': g.index[0], 'end': g.index[-1] + pd.Timedelta(minutes=10),
                          'minutes': 10 * len(g), 'cameras_reporting': int(g.mean())} for _, g in low.groupby(run)])


def figures(df: pd.DataFrame, rep: pd.DataFrame, out):
    # availability: usable frames per camera x hour-of-week
    d = df.assign(slot=df.ts.dt.floor('h'))
    piv = d.pivot_table(index='camera_id', columns='slot', values='usable', aggfunc='sum', fill_value=0)
    piv = piv.loc[rep.sort_values('usable_pct').camera_id]
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(piv.values, aspect='auto', cmap='viridis', interpolation='nearest')
    ax.set_yticks(range(0, len(piv), 5)); ax.set_yticklabels(piv.index[::5], fontsize=7)
    ticks = [i for i, c in enumerate(piv.columns) if c.hour == 6]
    ax.set_xticks(ticks); ax.set_xticklabels([piv.columns[i].strftime('%a %d') for i in ticks])
    ax.set_title('Usable frames per camera and hour (dark = missing / frozen / blank)'); ax.set_xlabel('time'); ax.set_ylabel('camera')
    plt.tight_layout(); plt.savefig(out / 'availability_heatmap.png', dpi=110); plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(17, 3.8))
    df.gap_min.clip(upper=60).plot.hist(bins=60, ax=axes[0], title='Minutes between consecutive frames (clipped at 60)')
    df['std'].plot.hist(bins=80, ax=axes[1], title='Grey-level std (contrast)')
    axes[1].axvline(config.QC_LOW_CONTRAST_STD, color='r', ls='--')
    df.diff_prev.clip(upper=40).plot.hist(bins=80, ax=axes[2], title='Mean abs diff to previous frame (clipped)', logy=True)
    axes[2].axvline(config.QC_FROZEN_DIFF, color='r', ls='--')
    plt.tight_layout(); plt.savefig(out / 'qc_distributions.png', dpi=110); plt.close()


def samples(df: pd.DataFrame, out, n=6):
    from PIL import Image
    items = []
    for f in ['placeholder', 'low_contrast', 'frozen']:
        sub = df[df[f]]
        for r in sub.sample(min(n, len(sub)), random_state=42).itertuples():
            items.append((f, r))
    if not items:
        return
    cols = n; rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 2.4))
    for ax in np.ravel(axes):
        ax.axis('off')
    for ax, (f, r) in zip(np.ravel(axes), items):
        ax.imshow(Image.open(config.RAW_IMAGES / r.rel_path)); ax.set_title(f'{f}\n{r.camera_id} {r.ts:%m-%d %H:%M}', fontsize=7)
    plt.tight_layout(); plt.savefig(out / 'qc_flag_examples.png', dpi=100); plt.close()


def main():
    imgs = pd.read_parquet(config.BRONZE / 'images.parquet')
    cams = pd.read_parquet(config.BRONZE / 'cameras.parquet')
    df = flag(imgs)
    df.to_parquet(config.BRONZE / 'images_qc.parquet', index=False)
    out = config.REPORTS / 'qc'; out.mkdir(parents=True, exist_ok=True)
    rep = camera_report(df, cams); rep.to_csv(out / 'qc_per_camera.csv', index=False)
    figures(df, rep, out); samples(df, out)
    so = system_outages(df); so.to_csv(out / 'system_outages.csv', index=False)
    tot = {f + (' (blocking)' if f in BLOCKING else ''): int(df[f].sum()) for f in BLOCKING + ['too_dark', 'too_bright', 'odd_size', 'outside_hours', 'night']}
    lines = ['# Image quality report', '',
             f'* images: {len(df):,} from {df.camera_id.nunique()} cameras, {df.ts.min()} -> {df.ts.max()}',
             f'* usable: {int(df.usable.sum()):,} ({df.usable.mean():.1%})',
             f'* median interval between frames: {df.gap_min.median():.1f} min; outages (> {config.QC_GAP_MINUTES} min): '
             f'{int((df.gap_min > config.QC_GAP_MINUTES).sum())} totalling {df.gap_min[df.gap_min > config.QC_GAP_MINUTES].sum() / 60:.1f} h',
             f'* image sizes: {df.groupby(["width", "height"]).size().to_dict()}', '', '| flag | images |', '|---|---|']
    lines += [f'| {k} | {v:,} |' for k, v in tot.items()]
    lines += ['', '## System-wide outages (< 50% of cameras reporting in a 10-min slot)', '',
              so.to_markdown(index=False) if len(so) else 'none']
    lines += ['', '## 10 cameras with the lowest usable share', '',
              rep.head(10)[['camera_id', 'images', 'usable_pct', 'frozen', 'low_contrast', 'outages', 'outage_hours', 'location_en']].to_markdown(index=False)]
    (out / 'qc_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines[:12]))


if __name__ == '__main__':
    sys.exit(main())
