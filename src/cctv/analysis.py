"""DS analyses on the gold layer: camera clustering (k-means on daily traffic shape), anomalous camera-hours,
(cctv.effects) peak hours with bootstrap CIs and the rain effect (fixed-effects regression), and (cctv.discoveries)
commuter vs leisure cameras, rain effect by time of day and the shared citywide pattern ("virtual sensors").

  python -m cctv.analysis [--include-low-coverage]
     -> data/gold/camera_clusters.parquet, cluster_profiles.parquet, anomalies.parquet (+ DuckDB tables)
        reports/analysis.md, reports/figures/13_camera_clusters.png, 14_anomalies.png

Clustering: each camera is described by its weekday traffic *shape*, the mean relative index for every hour 06-20,
divided by the camera's own mean (so a busy and a quiet road with the same rhythm fall in the same cluster).
k is chosen by the silhouette score (k = 2..6); clusters are named from their profile (morning / evening peak ...).

Anomalies: a camera-hour is compared with the same camera at the same hour of day on the other days of the same
type (weekday / weekend), robust z = (PCU - median) / (1.4826 * MAD). |z| >= 3.5 is flagged, together with the
weather at that time, so a rainy-hour drop or an unusual jam can be looked at in the dashboard. The baseline needs
>= MIN_DAYS days of the same type, so with one week of data only weekdays (5 days) are checked, not the weekend (2 days).
"""
import argparse
import sys

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

from cctv import config, context_effects, discoveries, effects, story

HOURS = list(range(6, 21))
MIN_HOURS = 10            # a camera needs a weekday value for at least 10 of the 15 hours to be clustered
Z_THRESHOLD = 3.5
MIN_DAYS = 4              # baseline needs the same camera-hour on at least 4 days
SEED = 42


def load(include_low):
    h = pd.read_parquet(config.GOLD / 'camera_hour.parquet')
    cams = pd.read_parquet(config.GOLD / 'cameras.parquet')
    return (h if include_low else h[~h.low_coverage]), cams


def weekday_profiles(h):
    p = h[~h.is_weekend].groupby(['camera_id', 'hour']).rel_index.mean().unstack().reindex(columns=HOURS)
    p = p[p.notna().sum(axis=1) >= MIN_HOURS]
    p = p.interpolate(axis=1, limit_direction='both')
    shape = p.div(p.mean(axis=1).replace(0, np.nan), axis=0).dropna()
    return p.loc[shape.index], shape


def name_cluster(profile):
    """a readable name from the mean shape of a cluster (values relative to the camera mean = 1)"""
    am = profile.loc[7:9].mean(); pm = profile.loc[16:19].mean(); mid = profile.loc[11:14].mean(); eve = profile.loc[19:20].mean()
    if max(am, pm, mid) - min(am, pm, mid) < 0.15:
        return 'flat all day'
    if am >= pm and am >= mid:
        return 'morning peak'
    if pm >= am and pm >= mid:
        return 'evening peak' + (', busy late' if eve > 1.1 else '')
    return 'midday peak'


def cluster_cameras(shape):
    X = shape.values
    scores = {k: silhouette_score(X, KMeans(k, n_init=20, random_state=SEED).fit_predict(X)) for k in range(2, min(7, len(X)))}
    k = max(scores, key=scores.get)
    km = KMeans(k, n_init=20, random_state=SEED).fit(X)
    centres = pd.DataFrame(km.cluster_centers_, columns=HOURS)
    names = {c: name_cluster(centres.loc[c]) for c in centres.index}
    # same name twice (e.g. two evening-peak shapes): tell them apart by how sharp the peak is
    for n in set(names.values()):
        same = [c for c in names if names[c] == n]
        if len(same) > 1:
            for c in sorted(same, key=lambda c: centres.loc[c].max(), reverse=True):
                names[c] = f'{n} ({"sharp" if c == same[0] else "mild"})' if len(same) == 2 else f'{n} #{same.index(c) + 1}'
    out = pd.DataFrame({'camera_id': shape.index, 'cluster': km.labels_, 'silhouette': silhouette_samples(X, km.labels_).round(3)})
    out['cluster_name'] = out.cluster.map(names)
    prof = centres.reset_index(names='cluster').melt('cluster', var_name='hour', value_name='relative_level')
    prof['cluster_name'] = prof.cluster.map(names)
    return out, prof, scores, k


def anomalies(h):
    h = h.copy()
    # baseline = the same camera, same hour AND same day type (weekday / weekend): comparing a Tuesday with a Sunday
    # would flag every weekday as "busier" and every Sunday as "quieter"
    g = h.groupby(['camera_id', 'hour', 'is_weekend']).mean_pcu
    h['baseline'] = g.transform('median')
    h['mad'] = g.transform(lambda s: (s - s.median()).abs().median())
    h['n_days'] = g.transform('size')
    # MAD floor: 10% of the baseline (at least 0.5 PCU), so very steady camera-hours are not flagged for tiny changes
    scale = 1.4826 * np.maximum(h['mad'], np.maximum(0.1 * h.baseline, 0.5))
    h['robust_z'] = ((h.mean_pcu - h.baseline) / scale).round(2)
    h.loc[h.n_days < MIN_DAYS, 'robust_z'] = np.nan      # too few same-type days (a week has only 2 weekend days)
    a = h[(h.robust_z.abs() >= Z_THRESHOLD) & (h.n_days >= MIN_DAYS)].copy()
    a['direction'] = np.where(a.robust_z > 0, 'busier than usual', 'quieter than usual')
    cols = ['camera_id', 'date', 'hour', 'ts_hour', 'mean_pcu', 'baseline', 'robust_z', 'direction', 'n_images',
            'mean_total', 'precipitation', 'is_raining', 'district_en', 'road_class']
    return a[cols].sort_values('robust_z', key=np.abs, ascending=False), h


def figures(prof, clusters, cams, anom, h):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    series = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
    out = config.REPORTS / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={'width_ratios': [1.3, 1]})
    fig.suptitle('Camera clusters: k-means on the weekday traffic shape', x=0.01, ha='left', fontsize=15, weight='bold')
    order = clusters.cluster_name.value_counts().index
    for i, name in enumerate(order):
        p = prof[prof.cluster_name == name]
        n = (clusters.cluster_name == name).sum()
        a1.plot(p.hour, p.relative_level, lw=2, color=series[i], marker='o', ms=5, label=f'{name} ({n} cameras)')
    a1.axhline(1, color='#8a8984', lw=0.8, ls='--')
    a1.set_xlabel('hour of day (weekdays)'); a1.set_ylabel('traffic relative to the camera mean')
    a1.legend(frameon=False, loc='upper left', fontsize=9.5); a1.set_xticks(HOURS)
    m = clusters.merge(cams[['camera_id', 'latitude', 'longitude']], on='camera_id')
    for i, name in enumerate(order):
        s = m[m.cluster_name == name]
        a2.scatter(s.longitude, s.latitude, s=46, color=series[i], edgecolor='#fcfcfb', lw=1.5, label=name)
    a2.set_title('where the clusters are', fontsize=11, loc='left'); a2.set_xticks([]); a2.set_yticks([])
    a2.set_aspect('equal')
    fig.savefig(out / '13_camera_clusters.png', dpi=200, bbox_inches='tight'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.set_title(f'Anomalous camera-hours: |robust z| >= {Z_THRESHOLD} vs the same camera and hour on other weekdays',
                 loc='left', fontsize=15, weight='bold')
    ax.scatter(h.ts_hour, h.robust_z.clip(-12, 12), s=6, color='#c9c8c2', label='all camera-hours')
    busy, quiet = anom[anom.robust_z > 0], anom[anom.robust_z < 0]
    ax.scatter(busy.ts_hour, busy.robust_z.clip(upper=12), s=26, color='#eb6834', label=f'busier than usual ({len(busy)})')
    ax.scatter(quiet.ts_hour, quiet.robust_z.clip(lower=-12), s=26, color='#2a78d6', label=f'quieter than usual ({len(quiet)})')
    ax.axhline(Z_THRESHOLD, color='#8a8984', lw=0.8, ls='--'); ax.axhline(-Z_THRESHOLD, color='#8a8984', lw=0.8, ls='--')
    ax.set_ylabel('robust z (clipped at ±12)'); ax.legend(frameon=False, loc='upper right', ncol=3)
    fig.savefig(out / '14_anomalies.png', dpi=200, bbox_inches='tight'); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--include-low-coverage', action='store_true', help='use camera-hours with < 3 snapshots too (test data)')
    a = ap.parse_args(argv)
    h, cams = load(a.include_low_coverage)
    _, shape = weekday_profiles(h)
    clusters, prof, scores, k = cluster_cameras(shape)
    clusters = clusters.merge(cams[['camera_id', 'location_en', 'district_en', 'road_class']], on='camera_id', how='left')
    anom, hz = anomalies(h)
    clusters.to_parquet(config.GOLD / 'camera_clusters.parquet', index=False)
    prof.to_parquet(config.GOLD / 'cluster_profiles.parquet', index=False)
    anom.to_parquet(config.GOLD / 'anomalies.parquet', index=False)
    with duckdb.connect(str(config.GOLD / 'cctv.duckdb')) as con:
        for name, df in {'camera_clusters': clusters, 'cluster_profiles': prof, 'anomalies': anom}.items():
            con.register('_df', df); con.execute(f'CREATE OR REPLACE TABLE {name} AS SELECT * FROM _df'); con.unregister('_df')
        effect_lines = effects.run(h, con) + discoveries.run(h, cams, con) + context_effects.run(h, cams, con) + story.run(h, cams, con)
    figures(prof, clusters, cams, anom, hz)

    summary = clusters.groupby('cluster_name').agg(cameras=('camera_id', 'size'), silhouette=('silhouette', 'mean'),
                                                     top_road_class=('road_class', lambda s: s.mode().iat[0] if s.notna().any() else None)).reset_index()
    rain = anom.groupby('direction').is_raining.mean()
    lines = ['# DS analyses', '', '## Camera clusters (k-means on the weekday traffic shape)', '',
             f'* cameras clustered: {len(clusters)} (need weekday data for >= {MIN_HOURS} of the hours 06-20)',
             f'* silhouette by k: {", ".join(f"k={kk}: {v:.3f}" for kk, v in scores.items())} -> **k = {k}**', '',
             summary.round(3).to_markdown(index=False), '',
             '![clusters](figures/13_camera_clusters.png)', '',
             '## Anomalous camera-hours', '',
             f'* robust z against the same camera and hour of day on the other days of the same type (weekday / weekend, >= {MIN_DAYS} days); '
             f'flagged if |z| >= {Z_THRESHOLD}. Weekend camera-hours are not checked (only 2 weekend days, baseline needs {MIN_DAYS}).',
             f'* camera-hours checked: {int((hz.n_days >= MIN_DAYS).sum()):,} | flagged: **{len(anom)}** '
             f'({(anom.robust_z > 0).sum()} busier, {(anom.robust_z < 0).sum()} quieter)',
             f'* share raining when flagged: busier {rain.get("busier than usual", float("nan")):.0%}, quieter {rain.get("quieter than usual", float("nan")):.0%} '
             f'(all camera-hours: {h.is_raining.mean():.0%})', '',
             '### Top 10', '', anom.head(10).drop(columns=['ts_hour']).to_markdown(index=False), '',
             '![anomalies](figures/14_anomalies.png)'] + effect_lines
    (config.REPORTS / 'analysis.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines[:12]))


if __name__ == '__main__':
    sys.exit(main())
