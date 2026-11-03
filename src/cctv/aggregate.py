"""Detections -> per-image vehicle counts (silver) -> camera x hour traffic table, enriched (gold, Parquet + DuckDB).

  python -m cctv.aggregate <pred> [--conf 0.3] [--model student] [--images keys.csv]

<pred>: model predictions (.parquet / .csv) with columns image (key 'cam_YYYYMMDD_HHMMSS'), class_id, confidence, x1..y2.
--images: only these images were predicted (a csv with rel_path or key); default = every usable image (full run).
Only images that pass QC (bronze images_qc.usable) are counted; an image with no detection counts as 0 vehicles.

Outputs
  data/silver/detections.parquet    boxes with confidence >= conf, with camera, time, class, group, PCU
  data/silver/image_counts.parquet  one row per usable image: vehicles in view (total, 4 groups), PCU
  data/gold/camera_hour.parquet     one row per camera x date x hour, joined with weather, air quality, road, district
  data/gold/cctv.duckdb             the tables above + cameras dimension + analysis views
  reports/gold_summary.md

A CCTV snapshot shows the vehicles *in view* at one moment (a density, not a flow), so the hourly value is the mean
over the hour's snapshots. Cameras differ in zoom and field of view, so comparisons between cameras use the relative
index (camera-hour PCU / that camera's 90th percentile of per-image PCU) rather than raw counts.
"""
import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from cctv import config

GROUPS = {'car_like': ['Car', 'Van', 'Pickup'], 'motorcycle': ['Motorcycle'],
          'heavy': ['Bus', 'Truck'], 'small_public': ['Tuktuk', 'Songthaew']}
# passenger car units, approximate values in use for Thai urban roads (assumption, stated in the report)
PCU = {'Car': 1.0, 'Van': 1.0, 'Pickup': 1.0, 'Motorcycle': 0.33, 'Bus': 2.0, 'Truck': 2.5, 'Tuktuk': 0.75, 'Songthaew': 1.5}
MIN_IMAGES_PER_HOUR = 3        # an hour with fewer usable snapshots is kept but flagged low_coverage
EXT = config.SILVER / 'external'


def key_of(camera_id, ts):
    return f'{camera_id}_{pd.Timestamp(ts):%Y%m%d_%H%M%S}'


def load_pred(path):
    path = Path(path)
    p = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path, dtype={'image': str})
    return p.rename(columns={'image': 'key'})


def image_universe(qc, images_csv=None):
    """usable images that were predicted, with their key"""
    u = qc[qc.usable].copy()
    u['key'] = [key_of(c, t) for c, t in zip(u.camera_id, u.ts)]
    if images_csv:
        sel = pd.read_csv(images_csv, dtype=str)
        keys = sel.key if 'key' in sel else sel.rel_path.str.extract(r'(\d+)_.*_(\d{8})_(\d{6})\.jpe?g$').agg('_'.join, axis=1)
        u = u[u.key.isin(set(keys))]
    return u[['key', 'camera_id', 'ts', 'date', 'night']]


def build_detections(pred, images, conf, model):
    cls_group = {c: g for g, cs in GROUPS.items() for c in cs}
    d = pred[(pred.confidence >= conf) & pred.key.isin(set(images.key))].merge(images, on='key')
    d['class_name'] = d.class_id.map(dict(enumerate(config.CLASSES)))
    d['group'] = d.class_name.map(cls_group)
    d['pcu'] = d.class_name.map(PCU)
    d['model'] = model
    return d[['key', 'camera_id', 'ts', 'class_id', 'class_name', 'group', 'pcu', 'confidence', 'x1', 'y1', 'x2', 'y2', 'model']]


def build_image_counts(det, images):
    c = det.pivot_table(index='key', columns='group', values='pcu', aggfunc='count').reindex(columns=list(GROUPS))
    c = c.reindex(images.key).fillna(0).astype(int)
    c['total'] = c.sum(axis=1)
    c['pcu'] = det.groupby('key').pcu.sum().reindex(images.key).fillna(0).round(2)
    out = images.set_index('key').join(c).reset_index()
    out['hour'] = out.ts.dt.hour
    out['weekday'] = out.ts.dt.day_name()
    out['is_weekend'] = out.ts.dt.dayofweek >= 5
    return out


def build_camera_hour(counts):
    cols = list(GROUPS) + ['total', 'pcu']
    g = counts.groupby(['camera_id', 'date', 'hour'])
    h = g[cols].mean().round(3).add_prefix('mean_').join(g.total.max().rename('max_total')).join(g.size().rename('n_images'))
    h = h.join(g.night.mean().gt(0.5).rename('night')).join(g.is_weekend.first()).join(g.weekday.first()).reset_index()
    h['ts_hour'] = pd.to_datetime(h.date) + pd.to_timedelta(h.hour, unit='h')
    h['low_coverage'] = h.n_images < MIN_IMAGES_PER_HOUR
    # relative traffic index: comparable between cameras with different zoom / field of view
    p90 = counts.groupby('camera_id').pcu.quantile(0.9).clip(lower=1).rename('cam_p90_pcu')
    h = h.merge(p90, on='camera_id')
    h['rel_index'] = (h.mean_pcu / h.cam_p90_pcu).round(3)
    h['share_motorcycle'] = (h.mean_motorcycle / h.mean_total.where(h.mean_total > 0)).round(3)
    h['share_heavy'] = (h.mean_heavy / h.mean_total.where(h.mean_total > 0)).round(3)
    return h


def camera_dim():
    cams = pd.read_parquet(config.BRONZE / 'cameras.parquet')
    roads = pd.read_parquet(EXT / 'camera_roads.parquet')
    dist = pd.read_parquet(EXT / 'bangkok_districts.parquet')
    from cctv.scrape.wikipedia_districts import norm
    d = cams[['camera_id', 'location_en', 'location_detail_en', 'latitude', 'longitude']].merge(roads, on='camera_id', how='left')
    d['district_key'] = d.district_en.map(lambda x: norm(x) if isinstance(x, str) else None)
    d = d.merge(dist[['district_key', 'district_th', 'population']].rename(columns={'population': 'district_population'}),
                on='district_key', how='left')
    # lanes are missing in OSM for some roads: fill with the median of the same road class, and keep a flag
    d['lanes_imputed'] = d.lanes.isna()
    d['lanes'] = d.lanes.fillna(d.groupby('road_class').lanes.transform('median')).fillna(d.lanes.median())
    return d.drop(columns=['osm_display_name'])


def enrich(h, cams):
    w = pd.read_parquet(EXT / 'weather_hourly.parquet').drop(columns=['grid_lat', 'grid_lon'])
    a = pd.read_parquet(EXT / 'air_quality_hourly.parquet').drop(columns=['grid_lat', 'grid_lon'])
    h = h.merge(w, on=['camera_id', 'ts_hour'], how='left').merge(a, on=['camera_id', 'ts_hour'], how='left')
    h = h.merge(cams[['camera_id', 'road_class', 'lanes', 'district_en']], on='camera_id', how='left')
    h['pcu_per_lane'] = (h.mean_pcu / h.lanes).round(3)
    h['is_raining'] = h.precipitation >= 0.5
    return h


VIEWS = {
    # mean relative index by hour of day, weekday vs weekend
    'v_hourly_profile': """SELECT hour, is_weekend, count(*) AS camera_hours, round(avg(rel_index), 3) AS rel_index,
        round(avg(mean_total), 2) AS vehicles_in_view, round(avg(share_motorcycle), 3) AS share_motorcycle
        FROM camera_hour WHERE NOT low_coverage GROUP BY ALL ORDER BY is_weekend, hour""",
    # busiest cameras at the morning (07-09) and evening (17-19) peaks
    'v_camera_peaks': """SELECT c.camera_id, c.location_en, c.district_en, c.road_class,
        round(avg(rel_index) FILTER (WHERE hour BETWEEN 7 AND 8 AND NOT is_weekend), 3) AS am_peak,
        round(avg(rel_index) FILTER (WHERE hour BETWEEN 17 AND 18 AND NOT is_weekend), 3) AS pm_peak,
        round(avg(mean_pcu), 2) AS mean_pcu, round(avg(pcu_per_lane), 2) AS pcu_per_lane
        FROM camera_hour h JOIN cameras c USING (camera_id) WHERE NOT low_coverage GROUP BY ALL ORDER BY pm_peak DESC NULLS LAST""",
    # rain effect within the same camera and hour of day
    'v_rain_effect': """SELECT is_raining, count(*) AS camera_hours, round(avg(rel_index), 3) AS rel_index,
        round(avg(share_motorcycle), 3) AS share_motorcycle
        FROM camera_hour WHERE NOT low_coverage AND precipitation IS NOT NULL GROUP BY ALL""",
    'v_district_hour': """SELECT district_en, hour, count(DISTINCT camera_id) AS cameras, round(avg(rel_index), 3) AS rel_index
        FROM camera_hour WHERE NOT low_coverage AND district_en IS NOT NULL GROUP BY ALL ORDER BY district_en, hour""",
}


def write_duckdb(tables):
    path = config.GOLD / 'cctv.duckdb'
    con = duckdb.connect(str(path))
    for name, df in tables.items():
        con.register('_df', df)
        con.execute(f'CREATE OR REPLACE TABLE {name} AS SELECT * FROM _df')
        con.unregister('_df')
    for name, sql in VIEWS.items():
        con.execute(f'CREATE OR REPLACE VIEW {name} AS {sql}')
    out = {name: con.execute(f'SELECT * FROM {name}').df() for name in VIEWS}
    con.close()
    return path, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('pred'); ap.add_argument('--conf', type=float, default=0.3)
    ap.add_argument('--model', default='student'); ap.add_argument('--images', default=None)
    a = ap.parse_args(argv)

    qc = pd.read_parquet(config.BRONZE / 'images_qc.parquet')
    images = image_universe(qc, a.images)
    det = build_detections(load_pred(a.pred), images, a.conf, a.model)
    counts = build_image_counts(det, images)
    cams = camera_dim()
    h = enrich(build_camera_hour(counts), cams)
    det.to_parquet(config.SILVER / 'detections.parquet', index=False)
    counts.to_parquet(config.SILVER / 'image_counts.parquet', index=False)
    h.to_parquet(config.GOLD / 'camera_hour.parquet', index=False)
    cams.to_parquet(config.GOLD / 'cameras.parquet', index=False)
    db, views = write_duckdb({'cameras': cams, 'image_counts': counts, 'camera_hour': h})

    md = lambda df: df.to_markdown(index=False)
    lines = [f'# Gold layer: camera x hour traffic ({a.model}, confidence >= {a.conf})', '',
             f'* usable images counted: {len(counts):,} / {int(qc.usable.sum()):,} usable ({len(qc):,} total) | detections kept: {len(det):,}',
             f'* camera-hours: {len(h):,} ({int(h.low_coverage.sum()):,} flagged low_coverage, < {MIN_IMAGES_PER_HOUR} snapshots)',
             f'* vehicles in view per image: mean {counts.total.mean():.1f}, median {counts.total.median():.0f}, max {counts.total.max()}',
             f'* weather / air-quality join coverage: {h.temperature_2m.notna().mean():.1%} / {h.pm2_5.notna().mean():.1%}; '
             f'lanes imputed for {int(cams.lanes_imputed.sum())} cameras',
             f'* PCU weights (assumption): {PCU}', f'* DuckDB: `{db.relative_to(config.ROOT).as_posix()}` (tables cameras, image_counts, camera_hour; views {", ".join(VIEWS)})',
             '', '## Hourly profile (v_hourly_profile)', '', md(views['v_hourly_profile']),
             '', '## Rain effect (v_rain_effect)', '', md(views['v_rain_effect']),
             '', '## Top 10 cameras at the weekday evening peak (v_camera_peaks)', '', md(views['v_camera_peaks'].head(10))]
    (config.REPORTS / 'gold_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines[:8]))


if __name__ == '__main__':
    sys.exit(main())
