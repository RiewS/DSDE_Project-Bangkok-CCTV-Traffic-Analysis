"""Two findings that use scraped data as the explanation (written to data/gold + reports/analysis.md, shown in the dashboard Insights tab).

F5  The cameras can see Bangkok's weekday truck curfew: trucks per 100 other vehicles ramp up ~2x between 06-08 h and 10-12 h on weekdays only (see trucks()).
    Supporting check (not a headline, the direction is expected): rain lowers traffic. OLS on log(1 + vehicles in view), daytime 07-18 h, camera + date-hour fixed effects (so only cameras in
    different weather cells in the SAME hour are compared), image brightness + contrast as visibility controls, SE clustered by weather cell (9).
    Checks: dose-response, visibility channel, major vs minor roads.
F6  Offices near a camera and the motorcycle weekend drop (OSM offices within 300 m; weekend / Mon-Thu, 09-17 h, Friday 28 Aug excluded).
    Also records the pre-registered place hypotheses (docs/prereg_osm_context.md) with their results, null ones included.

"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from cctv import config

EXT = config.SILVER / 'external'
FRI = '2026-08-28'


def _save(tables, con):
    for name, df in tables.items():
        df.to_parquet(config.GOLD / f'{name}.parquet', index=False)
        con.register('_df', df); con.execute(f'CREATE OR REPLACE TABLE {name} AS SELECT * FROM _df'); con.unregister('_df')


def _rain_panel(h):
    w = pd.read_parquet(EXT / 'weather_hourly.parquet')[['camera_id', 'grid_lat', 'grid_lon']].drop_duplicates()
    cells = w.assign(cell=w.groupby(['grid_lat', 'grid_lon']).ngroup())[['camera_id', 'cell']]
    q = pd.read_parquet(config.BRONZE / 'images_qc.parquet')
    q = q[q.usable].assign(hour=lambda x: np.floor(x.hour).astype(int)).groupby(['camera_id', 'date', 'hour']).agg(bright=('mean', 'mean'), contrast=('std', 'mean')).reset_index()
    q['date'] = q.date.astype(str)
    d = h.assign(date=h.date.astype(str)).merge(cells, on='camera_id').merge(q, on=['camera_id', 'date', 'hour'], how='left')
    d = d[d.hour.between(7, 18) & d.precipitation.notna() & ~d.low_coverage.astype(bool)].dropna(subset=['bright', 'contrast']).copy()
    d['rain'] = (d.precipitation >= 0.5).astype(int); d['dh'] = d.date + '_' + d.hour.astype(str)
    for k, c in {'tot': 'mean_total', 'car': 'mean_car_like', 'moto': 'mean_motorcycle'}.items():
        d[f'y_{k}'] = np.log1p(d[c])
    d['dose'] = pd.cut(d.precipitation, [-1, 0.5, 1.5, 3, 100], labels=['dry', 'light (0.5-1.5 mm)', 'moderate (1.5-3 mm)', 'heavy (3+ mm)'])
    return d


def _fit(f, d):
    return smf.ols(f, d).fit(cov_type='cluster', cov_kwds={'groups': d.cell.astype('category').cat.codes})


def _eff(m, term):
    ci = m.conf_int().loc[term]
    return {'effect_pct': 100 * m.params[term], 'ci_low': 100 * ci[0], 'ci_high': 100 * ci[1], 'p_value': m.pvalues[term], 'n': int(m.nobs)}


def rain(h, cams):
    d = _rain_panel(h)
    rows = []
    for y, lab in [('y_tot', 'all vehicles'), ('y_car', 'cars / vans / pickups'), ('y_moto', 'motorcycles')]:
        for design, f in [('1 same camera, hour of day and date', f'{y} ~ rain + bright + contrast + C(camera_id) + C(hour) + C(date)'),
                          ('2 only cameras in the same hour (date-hour fixed effect)', f'{y} ~ rain + bright + contrast + C(camera_id) + C(dh)')]:
            rows.append({'group': lab, 'design': design, **_eff(_fit(f, d), 'rain')})
    robust = pd.DataFrame(rows)
    m = _fit('y_tot ~ C(dose, Treatment("dry")) + bright + contrast + C(camera_id) + C(dh)', d)
    dose = pd.DataFrame([{'rain': k.split('T.')[1].rstrip(']'), **_eff(m, k)} for k in m.params.index if 'dose' in k])
    dose = pd.concat([pd.DataFrame([{'rain': 'dry', 'effect_pct': 0.0, 'ci_low': 0.0, 'ci_high': 0.0, 'p_value': np.nan, 'n': int((d.dose == 'dry').sum())}]), dose], ignore_index=True)
    vis = [{'check': f'rain -> image {v}', 'effect': _fit(f'{v} ~ rain + C(camera_id) + C(dh)', d).params['rain'], 'p_value': _fit(f'{v} ~ rain + C(camera_id) + C(dh)', d).pvalues['rain'], 'mean_level': d[v].mean()}
           for v in ['bright', 'contrast']]
    d = d.merge(cams[['camera_id', 'road_class']].rename(columns={'road_class': 'rc'}), on='camera_id')
    d['major'] = d.rc.isin(['motorway', 'trunk', 'primary']); d['rain_major'] = d.rain * d.major; d['rain_minor'] = d.rain * ~d.major
    road = []
    for y, lab in [('y_tot', 'all vehicles'), ('y_car', 'cars / vans / pickups'), ('y_moto', 'motorcycles')]:
        m = _fit(f'{y} ~ rain_major + rain_minor + bright + contrast + C(camera_id) + C(dh)', d)
        diff = m.t_test('rain_major = rain_minor')
        for k, lbl in [('rain_minor', 'minor roads (secondary and smaller)'), ('rain_major', 'major roads (motorway / trunk / primary)')]:
            road.append({'group': lab, 'roads': lbl, **_eff(m, k), 'p_difference': float(diff.pvalue)})
    return {'rain_robust': robust, 'rain_dose': dose, 'rain_visibility': pd.DataFrame(vis), 'rain_roads': pd.DataFrame(road)}


WEEKDAYS = ['2026-08-25', '2026-08-26', '2026-08-27', '2026-08-28', '2026-08-31']   # Mon-Fri of the week (Fri 28 Aug included: the measure is a ratio, the day is not an outlier for it)
DAYTYPES = {'Mon-Fri': WEEKDAYS, 'Saturday': ['2026-08-29'], 'Sunday': ['2026-08-30']}


def trucks(h, cams):
    """Trucks per 100 other vehicles (cars, vans, pickups, motorcycles) by hour, and the morning ramp 06-08 h -> 10-12 h with camera-bootstrap CIs.
    Buses and small public vehicles are left out of the denominator (buses are not covered by the truck restriction)."""
    det = pd.read_parquet(config.SILVER / 'detections.parquet', columns=['key', 'class_name'])
    im = pd.read_parquet(config.SILVER / 'image_counts.parquet', columns=['key', 'camera_id', 'ts', 'date', 'night'])
    im = im[~im.night.astype(bool)].copy(); im['ts'] = pd.to_datetime(im.ts); im['hour'] = im.ts.dt.hour; im['date'] = im.date.astype(str)
    im = im.merge(det.groupby(['key', 'class_name']).size().unstack(fill_value=0), left_on='key', right_index=True, how='left').fillna(0)
    im['Other'] = im.Car + im.Van + im.Pickup + im.Motorcycle
    x = im.groupby(['camera_id', 'date', 'hour'])[['Truck', 'Other']].mean().reset_index()
    ids = np.array(sorted(x.camera_id.unique())); pos = {c: i for i, c in enumerate(ids)}
    rng = np.random.default_rng(7)

    def sums(dates, lo, hi):
        s = x[x.date.isin(dates) & x.hour.between(lo, hi)].groupby('camera_id')[['Truck', 'Other']].sum().reindex(ids).fillna(0)
        return s.Truck.values, s.Other.values

    def change(dates, wa, wb, idx):
        (ta, oa), (tb, ob) = sums(dates, *wa), sums(dates, *wb)
        return np.log((tb[idx].sum() + .5) / (ob[idx].sum() + .5)) - np.log((ta[idx].sum() + .5) / (oa[idx].sum() + .5))

    def with_ci(f, n=1500):
        full = np.arange(len(ids)); pt = f(full); bs = np.array([f(rng.integers(0, len(ids), len(ids))) for _ in range(n)])
        return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5), bs
    hourly = []
    for lab, dates in DAYTYPES.items():
        g = x[x.date.isin(dates)].groupby('hour')[['Truck', 'Other']].sum()
        hourly += [{'day_type': lab, 'hour': int(hr), 'trucks_per_100_other': 100 * r.Truck / r.Other} for hr, r in g.iterrows() if 6 <= hr <= 20]
    rows, boots = [], {}
    for window, (wa, wb) in {'morning: 06-08 h to 10-12 h': ((6, 8), (10, 12)), 'evening: 12-14 h to 17-19 h': ((12, 14), (17, 19))}.items():
        for lab, dates in DAYTYPES.items():
            pt, lo, hi, bs = with_ci(lambda idx, d=dates: change(d, wa, wb, idx)); boots[(window, lab)] = bs
            rows.append({'window': window, 'day_type': lab, 'log_change': pt, 'ci_low': lo, 'ci_high': hi, 'times': float(np.exp(pt)), 'cameras': len(ids)})
        d = boots[(window, 'Mon-Fri')] - boots[(window, 'Sunday')]
        rows.append({'window': window, 'day_type': 'Mon-Fri minus Sunday', 'log_change': float(d.mean()), 'ci_low': float(np.percentile(d, 2.5)), 'ci_high': float(np.percentile(d, 97.5)), 'times': np.nan, 'cameras': len(ids)})
        d = boots[(window, 'Mon-Fri')] - boots[(window, 'Saturday')]
        rows.append({'window': window, 'day_type': 'Mon-Fri minus Saturday', 'log_change': float(d.mean()), 'ci_low': float(np.percentile(d, 2.5)), 'ci_high': float(np.percentile(d, 97.5)), 'times': np.nan, 'cameras': len(ids)})
    ramp = pd.DataFrame(rows)
    # by road class (OSM) and distance from the centre
    c = cams[['camera_id', 'road_class']].copy(); c['roads'] = np.where(c.road_class.isin(['motorway', 'trunk', 'primary']), 'major roads (OSM primary or above)', 'smaller roads')
    zone_rows = []
    for g, sub in c.groupby('roads'):
        sel = np.array([pos[i] for i in sub.camera_id if i in pos])
        res = {}
        for lab, dates in {'Mon-Fri': WEEKDAYS, 'weekend': DAYTYPES['Saturday'] + DAYTYPES['Sunday']}.items():
            pt, lo, hi, bs = with_ci(lambda idx, d=dates, s=sel: change(d, (6, 8), (10, 12), s[idx % len(s)]), n=1000); res[lab] = (pt, lo, hi, bs)
        zone_rows.append({'roads': g, 'cameras': len(sel), 'weekday_ramp': res['Mon-Fri'][0], 'weekday_ci_low': res['Mon-Fri'][1], 'weekday_ci_high': res['Mon-Fri'][2],
                          'weekend_ramp': res['weekend'][0], 'weekend_ci_low': res['weekend'][1], 'weekend_ci_high': res['weekend'][2], 'weekday_minus_weekend': res['Mon-Fri'][0] - res['weekend'][0],
                          '_boot': res['Mon-Fri'][3] - res['weekend'][3]})
    zr = pd.DataFrame(zone_rows); diff = zr._boot.iloc[0] - zr._boot.iloc[1]   # first group is alphabetical: 'major roads' < 'smaller roads'
    zr['difference_major_minus_smaller'] = float(diff.mean()); zr['diff_ci_low'] = float(np.percentile(diff, 2.5)); zr['diff_ci_high'] = float(np.percentile(diff, 97.5))
    return {'truck_hourly': pd.DataFrame(hourly), 'truck_ramp': ramp, 'truck_roads': zr.drop(columns='_boot')}


def office(h, cams):
    d = h.assign(date=h.date.astype(str))
    d = d[(d.date != FRI) & ~d.low_coverage.astype(bool) & d.hour.between(9, 17)]
    wk = d[~d.is_weekend.astype(bool)]

    def ratio(days, col):
        return np.log(d[d.date.isin(days)].groupby('camera_id')[col].mean() / wk.groupby('camera_id')[col].mean())
    r = pd.DataFrame({'moto_sat': ratio(['2026-08-29'], 'mean_motorcycle'), 'moto_sun': ratio(['2026-08-30'], 'mean_motorcycle'),
                      'moto': ratio(['2026-08-29', '2026-08-30'], 'mean_motorcycle'), 'car': ratio(['2026-08-29', '2026-08-30'], 'mean_car_like')}).replace([np.inf, -np.inf], np.nan).reset_index()
    poi = pd.read_parquet(EXT / 'camera_pois.parquet')[['camera_id', 'office', 'retail', 'food']]
    r = r.merge(cams[['camera_id', 'lanes', 'road_class', 'district_en']], on='camera_id').merge(poi, on='camera_id')
    r['rc'] = np.where(r.road_class.isin(['motorway', 'trunk', 'primary']), 'major', 'minor'); r['office_l'] = np.log1p(r.office)
    rows = []
    for y, lab in [('moto', 'motorcycles'), ('moto_sat', 'motorcycles, Saturday only'), ('moto_sun', 'motorcycles, Sunday only'), ('car', 'cars / vans / pickups')]:
        g = r.dropna(subset=[y, 'lanes'])
        m = smf.ols(f'{y} ~ office_l + lanes + C(rc)', g).fit(cov_type='cluster', cov_kwds={'groups': g.district_en.fillna('NA').astype('category').cat.codes})
        rows.append({'outcome': lab, 'coef_per_log_office': m.params['office_l'], 'p_value': m.pvalues['office_l'], 'n': int(m.nobs)})
    r['office_group'] = pd.cut(r.office, [-1, 0, 2, 6, 10_000], labels=['none', '1-2', '3-6', '7 or more'])
    bins = r.groupby('office_group', observed=True).agg(cameras=('camera_id', 'size'), motorcycles=('moto', lambda s: float(np.exp(s.mean()))), cars=('car', lambda s: float(np.exp(s.mean())))).reset_index()
    return {'office_motorcycle_camera': r[['camera_id', 'office', 'moto', 'car']].assign(moto_ratio=lambda x: np.exp(x.moto), car_ratio=lambda x: np.exp(x.car)),
            'office_motorcycle_bins': bins, 'office_motorcycle_stats': pd.DataFrame(rows)}


def prereg(h, cams):
    """the four place hypotheses fixed in docs/prereg_osm_context.md before the data were scraped"""
    p = EXT / 'camera_context.parquet'
    if not p.exists():
        return {}
    d = h.assign(date=h.date.astype(str)); d = d[(d.date != FRI) & ~d.low_coverage.astype(bool)]
    wk, we = d[~d.is_weekend.astype(bool)], d[d.is_weekend.astype(bool)]
    m_ = lambda x, c, lo, hi: x[x.hour.between(lo, hi)].groupby('camera_id')[c].mean()
    o = pd.DataFrame({'O1': np.log(m_(we, 'mean_pcu', 9, 17) / m_(wk, 'mean_pcu', 9, 17)), 'O2': np.log(m_(wk, 'rel_index', 7, 8) / m_(wk, 'rel_index', 11, 14))}).reset_index()
    ctx = pd.read_parquet(p); poi = pd.read_parquet(EXT / 'camera_pois.parquet')[['camera_id', 'office']]
    x = o.merge(cams[['camera_id', 'lanes', 'road_class']], on='camera_id').merge(ctx, on='camera_id').merge(poi, on='camera_id')
    x['rc'] = np.where(x.road_class.isin(['motorway', 'trunk', 'primary']), 'major', 'minor')
    x['school_l'], x['mall_l'], x['office_l'], x['hospital_any'] = np.log1p(x.school), np.log1p(x.mall), np.log1p(x.office), (x.hospital > 0).astype(int)
    hyp = [('H1', 'schools near the camera -> bigger morning bump', 'O2', 'school_l', +1), ('H2', 'malls -> higher weekend traffic', 'O1', 'mall_l', +1),
           ('H3', 'a hospital within 500 m -> higher weekend traffic', 'O1', 'hospital_any', +1), ('H4', 'offices -> lower weekend traffic (all vehicles)', 'O1', 'office_l', -1)]
    rows = []
    for k, lab, y, xv, sign in hyp:
        m = smf.ols(f'{y} ~ {xv} + lanes + C(rc)', x.dropna(subset=[y, xv, 'lanes'])).fit(cov_type='HC3')
        rows.append({'id': k, 'hypothesis': lab, 'expected_sign': '+' if sign > 0 else '-', 'coef': m.params[xv], 'p_value': m.pvalues[xv], 'sign_as_expected': bool(np.sign(m.params[xv]) == sign)})
    t = pd.DataFrame(rows).sort_values('p_value').reset_index(drop=True)
    t['p_holm'] = np.minimum(1, np.maximum.accumulate([(len(t) - i) * p_ for i, p_ in enumerate(t.p_value)]))
    t['supported'] = (t.p_holm < 0.05) & t.sign_as_expected
    return {'context_prereg': t.sort_values('id').reset_index(drop=True)}


def run(h, cams, con):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        tabs = {**rain(h, cams), **trucks(h, cams), **office(h, cams), **prereg(h, cams)}
    _save(tabs, con)
    r, dz, rd, ob, st = tabs['rain_robust'], tabs['rain_dose'], tabs['rain_roads'], tabs['office_motorcycle_bins'], tabs['office_motorcycle_stats']
    L = ['', '## D10 Rain: robustness checks (supporting, not a headline finding because the direction is expected)', '',
         'OLS on log(1 + vehicles in view), daytime 07-18 h, camera fixed effects, brightness and contrast as visibility controls, SE clustered by weather cell (9 cells). '
         'Design 2 compares only cameras in the same hour, so city-wide shocks (the Friday surge, time of day) cannot drive it.', '',
         r.round(3).to_markdown(index=False), '', '**Dose-response** (design 2, all vehicles, vs dry hours)', '', dz.round(3).to_markdown(index=False), '',
         '**Major vs minor roads** (design 2)', '', rd.round(3).to_markdown(index=False), '', '**Is it the camera seeing worse?**', '', tabs['rain_visibility'].round(3).to_markdown(index=False), '',
         '## D12 Truck curfew (F5)', '',
         'Trucks per 100 other vehicles (cars, vans, pickups, motorcycles) in view, daytime. Change in log terms between two time windows with 95% camera-bootstrap ranges. '
         'A truck restriction predicts a morning ramp on weekdays and none on the exempt days.', '', tabs['truck_ramp'].round(3).to_markdown(index=False), '',
         tabs['truck_roads'].round(3).to_markdown(index=False), '',
         '## D11 Offices near a camera and the motorcycle weekend drop (F6)', '',
         'Weekend / Mon-Thu vehicles in view, 09-17 h, per camera, Friday 28 Aug excluded; OSM offices within 300 m. OLS with lanes and road class, SE clustered by district.', '',
         ob.round(3).to_markdown(index=False), '', st.round(4).to_markdown(index=False), '']
    if 'context_prereg' in tabs:
        L += ['### Pre-registered place hypotheses (docs/prereg_osm_context.md; Holm over 4)', '', tabs['context_prereg'].round(4).to_markdown(index=False), '']
    return L
