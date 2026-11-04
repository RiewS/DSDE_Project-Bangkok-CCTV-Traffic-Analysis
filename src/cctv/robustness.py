"""Robustness of the headline results to two limitations of the data: the PCU weights (assumed) and the single week.

  python -m cctv.robustness
     -> reports/robustness.md

1. PCU weights: the traffic index is recomputed with other plausible weights for motorcycles, heavy vehicles and
   tuk-tuk / songthaew, and with every vehicle counted as 1 ("vehicles in view"). We report whether the weekday /
   weekend peak hours, the camera-level index and the rain effect change.
2. One week: the peak hour is computed for every day separately (5 weekdays, 2 weekend days), so the claim
   "peak at 17:00" can be stated as "in N of 5 weekdays" instead of relying only on the bootstrap over cameras
   (which resamples cameras, not days).
"""
import sys

import numpy as np
import pandas as pd

from cctv import config, effects
from cctv.aggregate import PCU

SETS = {
    'base (car 1, moto 0.33, bus 2, truck 2.5, tuktuk 0.75, songthaew 1.5)': PCU,
    'motorcycle 0.25 (lower end of Thai highway values)': {**PCU, 'Motorcycle': 0.25},
    'motorcycle 0.50 (typical urban upper value)': {**PCU, 'Motorcycle': 0.50},
    'bus / truck 1.5': {**PCU, 'Bus': 1.5, 'Truck': 1.5},
    'bus / truck 3.0 / 3.5': {**PCU, 'Bus': 3.0, 'Truck': 3.5},
    'tuktuk / songthaew 1.0 / 1.0': {**PCU, 'Tuktuk': 1.0, 'Songthaew': 1.0},
    'every vehicle = 1 (vehicles in view)': {k: 1.0 for k in PCU},
}


def image_pcu(det, keys, weights):
    pcu = det.class_name.map(weights).groupby(det.key).sum()
    return pcu.reindex(keys).fillna(0).values


def camera_hour_index(counts, pcu, h):
    """rel_index per camera-hour for the given image-level PCU, restricted to the rows of h (non low-coverage)"""
    c = counts[['camera_id', 'date', 'hour']].assign(pcu=pcu)
    g = c.groupby(['camera_id', 'date', 'hour']).pcu.mean().rename('mean_pcu').reset_index()
    p90 = c.groupby('camera_id').pcu.quantile(0.9).clip(lower=1)
    g['rel_index'] = g.mean_pcu / g.camera_id.map(p90)
    keep = h[['camera_id', 'date', 'hour']].drop_duplicates()
    g = g.merge(keep, on=['camera_id', 'date', 'hour'])
    return g


def peaks_of(h2):
    _, peaks, _ = effects.peak_hours(h2)
    return {(r.day_type, r.window): r.peak_hour for r in peaks.itertuples()}


def per_day_peaks(h):
    """the busiest hour of each day (mean index over cameras), morning 06-11 and evening 14-20"""
    d = h.groupby(['date', 'hour']).rel_index.mean().unstack().reindex(columns=range(6, 21))
    rows = []
    for date, r in d.iterrows():
        wk = pd.Timestamp(date).dayofweek >= 5
        rows.append({'date': str(date), 'day': pd.Timestamp(date).day_name()[:3], 'type': 'weekend' if wk else 'weekday',
                     'morning_peak': int(r[list(effects.AM)].idxmax()), 'evening_peak': int(r[list(effects.PM)].idxmax())})
    return pd.DataFrame(rows)


def main():
    h = pd.read_parquet(config.GOLD / 'camera_hour.parquet')
    h = h[~h.low_coverage].copy(); h['camera_id'] = h.camera_id.astype(str); h['date'] = h.date.astype(str)
    counts = pd.read_parquet(config.SILVER / 'image_counts.parquet')
    counts['camera_id'] = counts.camera_id.astype(str); counts['date'] = counts.date.astype(str)
    det = pd.read_parquet(config.SILVER / 'detections.parquet', columns=['key', 'class_name'])
    base_idx = None
    rows = []
    for name, w in SETS.items():
        g = camera_hour_index(counts, image_pcu(det, counts.key, w), h)
        h2 = h.drop(columns=['rel_index']).merge(g[['camera_id', 'date', 'hour', 'rel_index']], on=['camera_id', 'date', 'hour'])
        pk = peaks_of(h2)
        rain = effects.rain_effect(h2)
        r = rain[(rain.variable == 'rel_index') & (rain.rain == 'any rain (>= 0.5 mm)')].iloc[0]
        if base_idx is None:
            base_idx = h2.set_index(['camera_id', 'date', 'hour']).rel_index
        corr = np.corrcoef(base_idx, h2.set_index(['camera_id', 'date', 'hour']).rel_index.reindex(base_idx.index))[0, 1]
        rows.append({'weights': name, 'weekday AM': pk[('weekday', 'morning')], 'weekday PM': pk[('weekday', 'evening')],
                     'weekend AM': pk[('weekend', 'morning')], 'weekend PM': pk[('weekend', 'evening')],
                     'corr with base index': round(corr, 4), 'rain effect (% of dry)': round(100 * r.relative_to_dry, 1),
                     'rain p': round(r.p_value, 4)})
    sens = pd.DataFrame(rows)
    days = per_day_peaks(h)
    wk = days[days.type == 'weekday']
    lines = ['# Robustness checks', '',
             '## 1. PCU weights', '',
             'The traffic index (`rel_index`) is recomputed with other weights. A peak hour that does not move, and a correlation close to 1 '
             'with the base index, mean the conclusions do not depend on the assumed weights.', '', sens.to_markdown(index=False), '',
             '## 2. Peak hour of each day (one week only)', '', days.to_markdown(index=False), '',
             f'* weekday evening peak at {int(wk.evening_peak.mode().iat[0])}:00 in {int((wk.evening_peak == wk.evening_peak.mode().iat[0]).sum())} of {len(wk)} weekdays; '
             f'weekday morning peak at {int(wk.morning_peak.mode().iat[0])}:00 in {int((wk.morning_peak == wk.morning_peak.mode().iat[0]).sum())} of {len(wk)}.']
    (config.REPORTS / 'robustness.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main())
