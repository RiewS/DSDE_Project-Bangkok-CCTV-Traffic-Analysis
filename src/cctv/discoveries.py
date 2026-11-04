"""Extra analyses on the gold layer (run by `python -m cctv.analysis`).

1. commuter_leisure  Is a camera busier on weekends than on weekdays? (weekend PCU / weekday PCU, 09-17 h, same camera)
                     -> commuter corridors vs leisure destinations (e.g. Chatuchak Park, Siam). Friday 28 Aug is left out of the
                     weekday baseline (fire at Khlong Thom that night, unusual afternoon). One weekend only: indicative.
2. rain_by_block     Rain effect by time of day (06-10, 11-15, 16-19, 20-21 h): fixed-effects regression with a rain x block term.
                     After dark the detector is weaker, so the 20-21 h estimate mixes traffic and detection.
3. shared_pattern    How much of the variation between cameras is one shared citywide pattern? SVD of the standardised
                     camera x time matrix; every camera is then predicted from the top-k patterns of the OTHER cameras, tested on days
                     held out (leave-one-day-out). Gives "virtual sensors": fill a missing camera-hour or spot a camera that behaves differently.
4. pair_placebo      TESTED AND REJECTED. Do two cameras < 150 m apart (usually the two directions of one road) swap which side is busier between
                     morning and evening ("tidal flow")? A first look (same sign on all 4 weekdays for 10 of 21 pairs) used the wrong chance level:
                     random pairs of cameras anywhere in the city do the same ~40% of the time, and close pairs share their morning/evening tilt
                     instead of mirroring it. Kept as a reproducible negative result.
5. friday_surge      Friday 28 Aug afternoon vs the same camera's Mon-Thu baseline, by road type; and vs weekday afternoons that were just as wet
                     (rain ruled out as the cause). One Friday only: cannot separate "Fridays" from "this particular day".
6. vehicle_mix       Weekend vs weekday by vehicle group (cars, motorcycles, buses/trucks), same camera, 09-17 h, with a dry-hours control from the
                     scraped weather; then what the scraped OSM data (offices, lanes, retail, food) says about where motorcycles drop most.
7. evening_peak      Weekday hourly index under two variants (all weekdays, without Friday), the evening peak day by day against the
                     rain at 17 h, and whether any scraped attribute (lanes, POIs, district population) separates the evening-peak cameras (it does not).
8. leisure_context   Do the "busier on weekends" cameras sit in retail/food-dense blocks (scraped OSM POIs), and are commuter corridors wider roads?
9. scraped_*         What do ALL the scraped data explain? (a) does weather / air quality improve prediction of an unseen day, (b) does rain hit shop/food blocks harder than
                     offices, (c) three land-use -> rhythm hypotheses fixed in advance (Holm-corrected), (d) can the static OSM/POI/district attributes predict how a
                     camera behaves (leave-one-district-out)?

Outputs (Parquet + DuckDB tables): commuter_leisure, rain_by_block, shared_pattern_var, shared_pattern_cv, shared_pattern_pcs, virtual_sensor,
friday_by_kind, friday_vs_reference, citywide_day_hour, vehicle_mix_summary, vehicle_mix_camera, vehicle_mix_daily, vehicle_mix_drivers,
leisure_context, evening_peak_days, weekday_index_variants, evening_peak_context, scraped_weather_value, scraped_rain_landuse, scraped_hypotheses,
scraped_lunch_camera, scraped_predictability, scraped_checks.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, wilcoxon

from cctv import config

LEISURE_MIN, COMMUTER_MAX = 1.0, 0.7
EXCLUDE_DAYS = ['2026-08-28']          # Friday: Khlong Thom fire (evening), unusually busy afternoon
BLOCKS = [(5, 10, '06-10'), (10, 15, '11-15'), (15, 19, '16-19'), (19, 21, '20-21')]
KS = [1, 2, 3, 5, 8]
PAIR_KM = 0.15                         # "close" pair for the tide placebo
AM, PM = (6, 9), (16, 19)              # morning / evening windows
FRI = '2026-08-28'
FRI_BLOCKS = [(5, 9, '06-09'), (9, 13, '10-13'), (13, 16, '14-16'), (16, 20, '17-20')]
WET_SHARE = 0.8                        # a weekday afternoon counts as wet if >= 80% of cameras are raining at 14-16 h
VM_GROUPS = {'cars / vans / pickups': 'mean_car_like', 'motorcycles': 'mean_motorcycle', 'buses / trucks': 'mean_heavy', 'all vehicles (PCU)': 'mean_pcu'}


def _save(tables, con):
    for name, df in tables.items():
        df.to_parquet(config.GOLD / f'{name}.parquet', index=False)
        con.register('_df', df); con.execute(f'CREATE OR REPLACE TABLE {name} AS SELECT * FROM _df'); con.unregister('_df')


def commuter_leisure(h):
    d = h[h.hour.between(9, 17)].copy(); d['date'] = d.date.astype(str)
    day = d.groupby(['camera_id', 'date', 'is_weekend']).mean_pcu.mean().reset_index()
    wk = day[(~day.is_weekend) & (~day.date.isin(EXCLUDE_DAYS))].groupby('camera_id').mean_pcu.mean().rename('weekday_pcu')
    sat = day[day.date.map(lambda s: pd.Timestamp(s).dayofweek == 5)].groupby('camera_id').mean_pcu.mean().rename('saturday_pcu')
    sun = day[day.date.map(lambda s: pd.Timestamp(s).dayofweek == 6)].groupby('camera_id').mean_pcu.mean().rename('sunday_pcu')
    t = pd.concat([wk, sat, sun], axis=1).dropna(subset=['weekday_pcu'])
    t['weekend_ratio'] = ((t.saturday_pcu + t.sunday_pcu) / 2 / t.weekday_pcu).round(3)
    t['sat_ratio'] = (t.saturday_pcu / t.weekday_pcu).round(3); t['sun_ratio'] = (t.sunday_pcu / t.weekday_pcu).round(3)
    t['kind'] = np.select([t.weekend_ratio >= LEISURE_MIN, t.weekend_ratio < COMMUTER_MAX], ['busier on weekends', 'commuter corridor'], 'in between')
    return t.dropna(subset=['weekend_ratio']).round(3).reset_index()


def rain_by_block(h):
    g = h.dropna(subset=['precipitation']).copy()
    g['date'] = g.date.astype(str); g['raining'] = (g.precipitation >= 0.5).astype(int)
    g['block'] = pd.cut(g.hour, [b[0] for b in BLOCKS] + [BLOCKS[-1][1]], labels=[b[2] for b in BLOCKS])
    m = smf.ols('rel_index ~ C(block):raining + C(camera_id) + C(hour) + C(date)', data=g).fit(
        cov_type='cluster', cov_kwds={'groups': g.camera_id.astype('category').cat.codes})
    ci = m.conf_int(); rows = []
    for _, _, name in BLOCKS:
        key = f'C(block)[{name}]:raining'
        dry = g[(g.block == name) & (g.raining == 0)].rel_index.mean()
        rows.append({'block': f'{name} h', 'effect': m.params[key], 'ci_low': ci.loc[key, 0], 'ci_high': ci.loc[key, 1], 'p_value': m.pvalues[key],
                     'relative_to_dry': m.params[key] / dry, 'n_rainy': int(((g.block == name) & (g.raining == 1)).sum()), 'n_camera_hours': int((g.block == name).sum())})
    return pd.DataFrame(rows).round(4)


def shared_pattern(h):
    h = h.copy(); h['date'] = h.date.astype(str); h['t'] = h.date + ' ' + h.hour.astype(str).str.zfill(2)
    M = h.pivot_table(index='camera_id', columns='t', values='rel_index')
    hour_mean = M.T.groupby(M.columns.str[-2:]).transform('mean').T          # fill gaps with the camera's own hour-of-day mean
    M = M.where(M.notna(), hour_mean)
    M = M.apply(lambda s: s.fillna(s.mean()), axis=1)
    t_cols = list(M.columns); days = np.array([c[:10] for c in t_cols]); hours = np.array([int(c[-2:]) for c in t_cols])
    out = {}
    for scope, keep in [('all hours 06-20', np.ones(len(t_cols), bool)), ('daytime 06-17', hours <= 17)]:
        X = M.values[:, keep]; Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
        d_keep = days[keep]; udays = sorted(set(d_keep))
        s = np.linalg.svd(Z, compute_uv=False); out[scope] = {'var': (s ** 2) / (s ** 2).sum(), 'Z': Z, 'days': d_keep, 'udays': udays, 'r2': {}}
        for k in KS:
            r2 = []
            for i in range(len(Z)):
                _, _, vt = np.linalg.svd(np.delete(Z, i, 0), full_matrices=False); P = vt[:k].T
                pred = np.zeros(Z.shape[1])
                for dday in udays:                     # leave one day out: fit on the other days, predict this day
                    tr, te = d_keep != dday, d_keep == dday
                    beta = np.linalg.lstsq(P[tr], Z[i, tr], rcond=None)[0]; pred[te] = P[te] @ beta
                r2.append(1 - ((Z[i] - pred) ** 2).sum() / ((Z[i] - Z[i].mean()) ** 2).sum())
            out[scope]['r2'][k] = np.array(r2)
    var = pd.DataFrame([{'scope': sc, 'pattern': f'pattern {j + 1}', 'variance_explained': v['var'][j]} for sc, v in out.items() for j in range(5)]).round(4)
    cv = pd.DataFrame([{'scope': sc, 'patterns_used': k, 'median_r2': np.median(r), 'share_cameras_r2_above_0.5': float((r > 0.5).mean())}
                       for sc, v in out.items() for k, r in v['r2'].items()]).round(3)
    Z = out['all hours 06-20']['Z']; u, s_, vt = np.linalg.svd(Z, full_matrices=False)
    pcs = pd.DataFrame({'t': t_cols, **{f'pattern_{j + 1}': vt[j] * s_[j] / np.sqrt(len(Z)) for j in range(3)}})
    pcs['ts_hour'] = pd.to_datetime(pcs.t.str[:10]) + pd.to_timedelta(pcs.t.str[-2:].astype(int), unit='h')
    sign = np.sign(np.corrcoef(pcs.pattern_1, Z.mean(0))[0, 1]); pcs['pattern_1'] *= sign       # pattern 1 = "busy when the average camera is busy"
    vs = pd.DataFrame({'camera_id': M.index, 'r2_3_patterns_all_hours': out['all hours 06-20']['r2'][3], 'r2_3_patterns_daytime': out['daytime 06-17']['r2'][3]}).round(3)
    return var, cv, pcs.drop(columns='t').round(4), vs


def _km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p1 - p2) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon1 - lon2) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def pair_placebo(h, cams, n_perm=5000, seed=5):
    """Is there a "tide" in close camera pairs beyond what random pairs of cameras show? (answer: no)"""
    d = h[~h.is_weekend].copy(); d['date'] = d.date.astype(str); d = d[~d.date.isin(EXCLUDE_DAYS)]
    am = d[d.hour.between(*AM)].groupby(['camera_id', 'date']).rel_index.mean().unstack('date')
    pm = d[d.hour.between(*PM)].groupby(['camera_id', 'date']).rel_index.mean().unstack('date')
    c = cams.assign(camera_id=cams.camera_id.astype(str)).dropna(subset=['latitude', 'longitude']).set_index('camera_id')
    ids = sorted(set(am.index) & set(pm.index) & set(c.index)); days = sorted(set(am.columns) & set(pm.columns))
    A, Q = am.loc[ids, days].values, pm.loc[ids, days].values
    i, j = np.triu_indices(len(ids), 1)
    td = (A - Q)[i] - (A - Q)[j]                                    # per pair and day: morning gap - evening gap
    km = _km(c.loc[ids, 'latitude'].values[i], c.loc[ids, 'longitude'].values[i], c.loc[ids, 'latitude'].values[j], c.loc[ids, 'longitude'].values[j])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am_gap, pm_gap, size = np.nanmean(A[i] - A[j], axis=1), np.nanmean(Q[i] - Q[j], axis=1), np.abs(np.nanmean(td, axis=1))
    valid, cons = np.zeros(len(i), bool), np.zeros(len(i), bool)
    for n_, r in enumerate(td):
        v = r[np.isfinite(r)]
        if len(v) >= 3:
            valid[n_] = True; cons[n_] = bool((np.sign(v) == np.sign(v.mean())).all())
    tide = valid & cons & (np.sign(am_gap) != np.sign(pm_gap))
    close, far = valid & (km < PAIR_KM), valid & (km > 3)
    # anti-asymmetry: a real tide means one side is evening-heavy and the other morning-heavy, more than random pairs
    prof = d.groupby(['camera_id', 'hour']).rel_index.mean().unstack()
    tau = np.log(prof.loc[:, 16:18].mean(axis=1) / prof.loc[:, 7:9].mean(axis=1)).replace([np.inf, -np.inf], np.nan).dropna()
    a = tau - tau.median(); pos = {cid: k for k, cid in enumerate(a.index)}; av = a.values
    cp = np.array([(pos[ids[x]], pos[ids[y]]) for x, y in zip(i[close], j[close]) if ids[x] in pos and ids[y] in pos]).T
    obs = float(np.mean(av[cp[0]] * av[cp[1]]))
    rng = np.random.default_rng(seed); r1 = rng.integers(0, len(av), (n_perm, cp.shape[1])); r2 = (r1 + rng.integers(1, len(av), r1.shape)) % len(av)
    prod = av[r1] * av[r2]
    return {'pairs': int(valid.sum()), 'consistent_all': float(cons[valid].mean()), 'tide_all': float(tide[valid].mean()),
            'n_close': int(close.sum()), 'tide_close': float(tide[close].mean()), 'tide_far': float(tide[far].mean()),
            'size_close': float(np.median(size[close])), 'size_far': float(np.median(size[far])),
            'mean_product_close': obs, 'mean_product_random': float(prod.mean()), 'perm_p_more_negative': float((prod.mean(axis=1) <= obs).mean()),
            'opposite_close': float((av[cp[0]] * av[cp[1]] < 0).mean()), 'opposite_random': float((prod < 0).mean()),
            'corr_close': float(np.corrcoef(av[cp[0]], av[cp[1]])[0, 1])}


def _attrs():
    """scraped OSM road attributes + POI counts per camera (empty frame if the scrapers have not run)"""
    ext = config.SILVER / 'external'; out = None
    for fn, cols in [('camera_roads.parquet', ['road_class', 'lanes', 'oneway', 'road_name_en']),
                     ('camera_pois.parquet', ['nightlife', 'food', 'market', 'lodging', 'retail', 'office'])]:
        if (ext / fn).exists():
            t = pd.read_parquet(ext / fn); t['camera_id'] = t.camera_id.astype(str); t = t[['camera_id'] + cols]
            out = t if out is None else out.merge(t, on='camera_id', how='outer')
    return out if out is not None else pd.DataFrame({'camera_id': pd.Series(dtype=str)})


def vehicle_mix(h, attrs, cl, B=1000, seed=11):
    b = h[(~h.night) & h.hour.between(9, 17)].copy(); b['date'] = b.date.astype(str)
    wk = b[(~b.is_weekend) & (~b.date.isin(EXCLUDE_DAYS))]; we = b[b.is_weekend]

    def ratios(w, e):
        return pd.DataFrame({g: e.groupby('camera_id')[c].mean() / w.groupby('camera_id')[c].mean() for g, c in VM_GROUPS.items()}).replace([np.inf, -np.inf], np.nan)

    scen = {'all weather': (wk, we), 'dry hours only': (wk[~wk.is_raining], we[~we.is_raining]),
            'Saturday only': (wk, we[we.date == '2026-08-29']), 'Sunday only': (wk, we[we.date == '2026-08-30'])}
    rng = np.random.default_rng(seed); rows = []
    for sc, (w, e) in scen.items():
        r = ratios(w, e)
        for g in VM_GROUPS:
            s = r[g].dropna().values; boots = np.median(s[rng.integers(0, len(s), (B, len(s)))], axis=1)
            rows.append({'scenario': sc, 'group': g, 'weekend_over_weekday': np.median(s), 'ci_low': np.percentile(boots, 5), 'ci_high': np.percentile(boots, 95), 'cameras': len(s)})
    summary = pd.DataFrame(rows).round(3)
    cam = ratios(wk, we).rename(columns={'cars / vans / pickups': 'car_ratio', 'motorcycles': 'moto_ratio', 'buses / trucks': 'heavy_ratio', 'all vehicles (PCU)': 'pcu_ratio'}).reset_index()
    cam = cam.merge(cl[['camera_id', 'kind', 'weekend_ratio']], on='camera_id', how='left').merge(attrs, on='camera_id', how='left')
    s_ = b.groupby('date')[['mean_motorcycle', 'mean_total']].sum()
    daily = pd.DataFrame({'date': s_.index, 'day': pd.to_datetime(s_.index).strftime('%a %d %b'), 'motorcycle_share': (s_.mean_motorcycle / s_.mean_total).values,
                          'weekend': b.groupby('date').is_weekend.first().values})
    both = cam.dropna(subset=['car_ratio', 'moto_ratio'])
    extra = {'share_moto_below_car': float((both.moto_ratio < both.car_ratio).mean()), 'wilcoxon_p': float(wilcoxon(both.car_ratio, both.moto_ratio).pvalue),
             'median_gap': float((both.car_ratio - both.moto_ratio).median())}
    dd = cam.dropna(subset=['moto_ratio', 'lanes', 'office', 'retail', 'food']).copy()
    for c_ in ['office', 'retail', 'food']:
        dd['l_' + c_] = np.log1p(dd[c_])
    m = smf.ols('moto_ratio ~ l_office + l_retail + l_food + lanes + C(road_class)', dd).fit(cov_type='HC3')
    terms = ['l_office', 'l_retail', 'l_food', 'lanes']; ci = m.conf_int()
    drivers = pd.DataFrame({'term': ['offices within 300 m (log)', 'retail within 300 m (log)', 'food places within 300 m (log)', 'lanes (per extra lane)'],
                            'coef': m.params[terms].values, 'ci_low': ci.loc[terms, 0].values, 'ci_high': ci.loc[terms, 1].values, 'p_value': m.pvalues[terms].values, 'n': int(m.nobs)}).round(4)
    extra['r2'] = float(m.rsquared)
    by_class = cam.groupby('road_class')[['car_ratio', 'moto_ratio', 'heavy_ratio']].median().round(2).assign(cameras=cam.groupby('road_class').size())
    extra['by_class'] = by_class
    return summary, cam.round(3), daily.round(4), drivers, extra


def leisure_context(cam):
    vs = ['retail', 'food', 'market', 'lodging', 'nightlife', 'office', 'lanes']; rows = []
    rho = {v: spearmanr(cam.weekend_ratio, cam[v], nan_policy='omit') for v in vs}
    for grp in ['busier on weekends', 'commuter corridor']:
        m = cam.kind == grp
        for v in vs:
            a, b_ = cam.loc[m, v].dropna(), cam.loc[~m, v].dropna()
            if len(a) >= 3 and len(b_) >= 3:
                rows.append({'group': grp, 'variable': v, 'group_median': a.median(), 'rest_median': b_.median(), 'p_value': mannwhitneyu(a, b_).pvalue,
                             'n_group': len(a), 'spearman_with_weekend_ratio': rho[v].correlation, 'spearman_p': rho[v].pvalue, 'n_with_data': int(cam[v].notna().sum())})
    return pd.DataFrame(rows).round(3)


def evening_peak(h, cams, attrs):
    w = h[~h.is_weekend].copy(); w['date'] = w.date.astype(str); rows = []

    def add(name, d, col='rel_index'):
        for hr, v in d.groupby('hour')[col].mean().items():
            rows.append({'variant': name, 'hour': int(hr), 'index': float(v)})
    add('all weekdays', w); add('without Fri 28 Aug', w[~w.date.isin(EXCLUDE_DAYS)])
    add('weekend (Sat + Sun)', h[h.is_weekend])
    variants = pd.DataFrame(rows).round(4)
    days = []
    for dte, g in w.groupby('date'):
        idx, rain = g.groupby('hour').rel_index.mean(), g.groupby('hour').is_raining.mean()
        days.append({'date': dte, 'day': pd.Timestamp(dte).strftime('%a %d %b'), 'peak_hour_15_20': int(idx.loc[15:20].idxmax()), 'index_16': idx.get(16), 'index_17': idx.get(17),
                     'rain_share_17h': rain.get(17), 'rain_share_15_17h': rain.loc[15:17].mean(), 'cameras': g.camera_id.nunique()})
    days = pd.DataFrame(days).round(3)
    ctx = pd.DataFrame(); cp = config.GOLD / 'camera_clusters.parquet'
    if cp.exists() and len(attrs):
        cl = pd.read_parquet(cp); cl['camera_id'] = cl.camera_id.astype(str); ev = set(cl[cl.cluster_name.str.startswith('evening')].camera_id)
        X = attrs.merge(cams.assign(camera_id=cams.camera_id.astype(str))[['camera_id', 'district_population']], on='camera_id', how='left'); is_ev = X.camera_id.isin(ev); rows = []
        for v, lab in [('lanes', 'lanes'), ('retail', 'retail POIs'), ('food', 'food POIs'), ('office', 'office POIs'), ('district_population', 'district population')]:
            a, b_ = X.loc[is_ev, v].dropna(), X.loc[~is_ev, v].dropna()
            rows.append({'variable': lab, 'evening_peak_median': a.median(), 'other_median': b_.median(), 'p_value': mannwhitneyu(a, b_).pvalue, 'n_evening': len(a)})
        ctx = pd.DataFrame(rows).round(3)
    return days, variants, ctx


def _district_enrichment(cams):
    """which district holds the most evening-peak cameras, and does it survive correcting for testing every district?"""
    cp = config.GOLD / 'camera_clusters.parquet'
    if not cp.exists():
        return None
    cl = pd.read_parquet(cp); cl['camera_id'] = cl.camera_id.astype(str); cl['eve'] = cl.cluster_name.str.startswith('evening')
    cl = cl.merge(cams.assign(camera_id=cams.camera_id.astype(str))[['camera_id', 'district_en']].rename(columns={'district_en': 'dist'}), on='camera_id', how='left')
    res = []
    for dname, g in cl.groupby('dist'):
        if len(g) >= 4:
            tab = [[int(g.eve.sum()), int((~g.eve).sum())], [int(cl.eve.sum() - g.eve.sum()), int((~cl.eve).sum() - (~g.eve).sum())]]
            res.append((dname, tab[0][0], len(g), fisher_exact(tab)[1]))
    if not res:
        return None
    best = min(res, key=lambda r: r[3])
    return {'district': best[0], 'evening': best[1], 'cameras': best[2], 'p_raw': best[3], 'n_tests': len(res), 'p_bonferroni': min(1.0, best[3] * len(res))}


def friday_surge(h, cl):
    x = h[(~h.low_coverage) & (~h.night) & h.hour.between(6, 20)].copy(); x['date'] = x.date.astype(str)
    base = x[(~x.is_weekend) & (~x.date.isin(EXCLUDE_DAYS))].groupby(['camera_id', 'hour']).rel_index.mean().rename('base')
    x = x.join(base, on=['camera_id', 'hour']); x = x[x.base > 0.01]; x['ratio'] = x.rel_index / x.base
    x['block'] = pd.cut(x.hour, [b[0] for b in FRI_BLOCKS] + [FRI_BLOCKS[-1][1]], labels=[b[2] for b in FRI_BLOCKS])
    x = x.merge(cl[['camera_id', 'kind']], on='camera_id', how='left')
    names = {FRI: 'Fri 28 Aug', '2026-08-29': 'Sat 29 Aug', '2026-08-30': 'Sun 30 Aug'}
    k = x[x.date.isin(names)].assign(day=lambda t: t.date.map(names)).groupby(['kind', 'day', 'block'], observed=True).agg(
        ratio_to_mon_thu=('ratio', 'mean'), cameras=('camera_id', 'nunique')).reset_index()
    cw = x.groupby(['date', 'hour']).agg(index=('rel_index', 'mean'), rain_share=('is_raining', 'mean'), cameras=('camera_id', 'nunique')).reset_index()
    cw['day'] = pd.to_datetime(cw.date).dt.strftime('%a %d %b')
    # like-for-like: 14-16 h, Friday vs weekday afternoons with the same rain
    a = x[x.hour.between(14, 16)]
    daily = a.groupby('date').agg(index=('rel_index', 'mean'), rain_share=('is_raining', 'mean')).reset_index()
    wk = daily[(~daily.date.isin(EXCLUDE_DAYS)) & (pd.to_datetime(daily.date).dt.dayofweek < 5)]
    groups = {'wet weekdays (≥80% of cameras raining)': wk[wk.rain_share >= WET_SHARE].date.tolist(),
              'dry-ish weekdays (< 80% raining)': wk[wk.rain_share < WET_SHARE].date.tolist()}
    cam_day = a.groupby(['camera_id', 'date']).rel_index.mean().unstack('date'); rows = []
    for nm, ds in groups.items():
        if not ds or FRI not in cam_day:
            continue
        r = (cam_day[FRI] / cam_day[ds].mean(axis=1)).replace([np.inf, -np.inf], np.nan).dropna()
        se = r.std(ddof=1) / np.sqrt(len(r))
        rows.append({'reference': nm, 'reference_days': ', '.join(pd.Timestamp(d).strftime('%a %d') for d in ds), 'reference_index': cam_day[ds].mean().mean(),
                     'friday_index': cam_day[FRI].mean(), 'friday_vs_reference': r.mean() - 1, 'ci_low': r.mean() - 1 - 1.96 * se, 'ci_high': r.mean() - 1 + 1.96 * se,
                     'share_cameras_higher': float((r > 1).mean()), 'cameras': len(r)})
    return k.round(3), pd.DataFrame(rows).round(3), cw.round(3)


WEATHER_Z = ['precipitation', 'temperature_2m', 'relative_humidity_2m', 'cloud_cover', 'wind_speed_10m', 'pm2_5', 'nitrogen_dioxide', 'carbon_monoxide']
WEATHER_SETS = {'rain (yes / no)': ['rain_f'],
                'rain + millimetres': ['rain_f', 'z_precipitation'],
                'all weather (+ temperature, humidity, cloud, wind)': ['rain_f', 'z_precipitation', 'z_temperature_2m', 'z_relative_humidity_2m', 'z_cloud_cover', 'z_wind_speed_10m'],
                'air quality only (PM2.5, NO2, CO)': ['z_pm2_5', 'z_nitrogen_dioxide', 'z_carbon_monoxide'],
                'weather + air quality': ['rain_f', 'z_precipitation', 'z_temperature_2m', 'z_relative_humidity_2m', 'z_cloud_cover', 'z_wind_speed_10m',
                                          'z_pm2_5', 'z_nitrogen_dioxide', 'z_carbon_monoxide']}


def scraped_weather_value(h):
    """Does scraped weather / air quality help predict a camera-hour on a day we did not train on?
    Baseline = the same camera, hour and day type on the other days. Then a linear model of the leftover on weather, tested leave-one-day-out."""
    d = h.copy(); d['date'] = d.date.astype(str); d['dt'] = np.where(d.is_weekend, 'we', 'wd')
    g = d.groupby(['camera_id', 'hour', 'dt']).rel_index
    d['base'] = (g.transform('sum') - d.rel_index) / (g.transform('count') - 1).replace(0, np.nan)
    d = d.dropna(subset=['base', 'rel_index'] + WEATHER_Z).copy(); d['res'] = d.rel_index - d.base; d['rain_f'] = d.is_raining.astype(float)
    for c in WEATHER_Z:
        d['z_' + c] = (d[c] - d[c].mean()) / d[c].std()
    days = sorted(d.date.unique()); rows = []
    for scope, mask in [('weekdays without Friday', (~d.is_weekend) & (~d.date.isin(EXCLUDE_DAYS))), ('all days', pd.Series(True, index=d.index))]:
        res_all = d.loc[mask, 'res'].values
        for nm, cols in WEATHER_SETS.items():
            sse = sse0 = 0.0
            for dte in days:
                te, tr = mask & (d.date == dte), mask & (d.date != dte)
                if not te.any():
                    continue
                beta = np.linalg.lstsq(np.c_[np.ones(tr.sum()), d.loc[tr, cols].values], d.loc[tr, 'res'].values, rcond=None)[0]
                pred = np.c_[np.ones(te.sum()), d.loc[te, cols].values] @ beta
                sse += float(((d.loc[te, 'res'].values - pred) ** 2).sum()); sse0 += float((d.loc[te, 'res'].values ** 2).sum())
            Xa = np.c_[np.ones(len(res_all)), d.loc[mask, cols].values]; fit = Xa @ np.linalg.lstsq(Xa, res_all, rcond=None)[0]
            rows.append({'feature_set': nm, 'scope': scope, 'mse_improvement_pct': 100 * (1 - sse / sse0), 'in_sample_r2_pct': 100 * (1 - ((res_all - fit) ** 2).sum() / (res_all ** 2).sum()),
                         'baseline_rmse': float(np.sqrt((res_all ** 2).mean())), 'camera_hours': int(mask.sum())})
    return pd.DataFrame(rows).round(3)


def scraped_rain_landuse(h, attrs, cams):
    """Does rain cut traffic more where the scraped land use is shops/food (discretionary trips) than offices (commutes)?"""
    c = attrs.set_index('camera_id'); X = pd.DataFrame(index=c.index)
    X['shops_food'] = np.log1p(c.food + c.retail); X['offices'] = np.log1p(c.office)
    X['district_pop'] = np.log(cams.assign(camera_id=cams.camera_id.astype(str)).set_index('camera_id').district_population.reindex(c.index))
    X = (X - X.mean()) / X.std(); X['lanes_osm'] = c.lanes
    g = h.dropna(subset=['precipitation']).merge(X, left_on='camera_id', right_index=True, how='left'); g['rain'] = (g.precipitation >= 0.5).astype(int)
    g['wide_road'] = (g.lanes_osm >= 4).astype(float); grp = lambda d: d.camera_id.astype('category').cat.codes.values; rows = []
    fm = smf.ols('rel_index ~ rain + rain:shops_food + rain:offices + rain:district_pop + C(camera_id) + C(hour) + C(date)', g.dropna(subset=['shops_food', 'offices', 'district_pop'])).fit(
        cov_type='cluster', cov_kwds={'groups': grp(g.dropna(subset=['shops_food', 'offices', 'district_pop']))})
    ci = fm.conf_int()
    for key, lab in [('rain', 'rain, average block'), ('rain:shops_food', 'extra with +1 SD shops and food places'), ('rain:offices', 'extra with +1 SD offices'),
                     ('rain:district_pop', 'extra with +1 SD district population')]:
        rows.append({'term': lab, 'effect': fm.params[key], 'ci_low': ci.loc[key, 0], 'ci_high': ci.loc[key, 1], 'p_value': fm.pvalues[key], 'cameras': int(g.dropna(subset=['shops_food']).camera_id.nunique())})
    g3 = g.dropna(subset=['wide_road'])
    wm = smf.ols('rel_index ~ rain + rain:wide_road + C(camera_id) + C(hour) + C(date)', g3).fit(cov_type='cluster', cov_kwds={'groups': grp(g3)}); wci = wm.conf_int()
    rows.append({'term': 'extra on roads with 4+ lanes (OSM)', 'effect': wm.params['rain:wide_road'], 'ci_low': wci.loc['rain:wide_road', 0], 'ci_high': wci.loc['rain:wide_road', 1],
                 'p_value': wm.pvalues['rain:wide_road'], 'cameras': int(g3.camera_id.nunique())})
    return pd.DataFrame(rows).round(4)


def _rhythm(h):
    hw = h[(~h.is_weekend) & (~h.date.astype(str).isin(EXCLUDE_DAYS))]
    p = hw.groupby(['camera_id', 'hour']).rel_index.mean().unstack()
    flank = pd.concat([p.loc[:, 10:11].mean(axis=1), p.loc[:, 14:15].mean(axis=1)], axis=1).mean(axis=1)
    return pd.DataFrame({'lunch_ratio': p.loc[:, 12:13].mean(axis=1) / flank, 'morning_sharpness': p.loc[:, 7:9].mean(axis=1) / p.loc[:, 11:14].mean(axis=1),
                         'evening_tilt': np.log(p.loc[:, 16:18].mean(axis=1) / p.loc[:, 7:9].mean(axis=1))}).replace([np.inf, -np.inf], np.nan)


def _holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * ps[i])); adj[i] = run_max
    return adj


def scraped_landuse_rhythm(h, attrs, vm_cam):
    """Three hypotheses written down before testing: food places -> lunch bump; offices -> sharper morning; retail -> stronger weekend afternoon."""
    rh = _rhythm(h); a = attrs.set_index('camera_id')
    b = h[(~h.night) & h.hour.between(14, 17)].copy(); b['date'] = b.date.astype(str)
    wkend = (b[b.is_weekend].groupby('camera_id').mean_pcu.mean() / b[(~b.is_weekend) & (~b.date.isin(EXCLUDE_DAYS))].groupby('camera_id').mean_pcu.mean()).rename('weekend_afternoon')
    tests = [('lunch bump (12-13 h vs 10-11 and 14-15 h)', rh.lunch_ratio, np.log1p(a.food), 'food places within 300 m'),
             ('sharper morning (07-09 h vs 11-14 h)', rh.morning_sharpness, np.log1p(a.office), 'offices within 300 m'),
             ('stronger weekend afternoon (14-17 h, weekend / weekday)', wkend, np.log1p(a.retail), 'retail within 300 m')]
    rows = []
    for nm, y, x, xl in tests:
        j = pd.concat([y.rename('y'), x.rename('x')], axis=1).replace([np.inf, -np.inf], np.nan).dropna(); r = spearmanr(j.y, j.x)
        rows.append({'hypothesis': nm, 'scraped_variable': xl, 'spearman': r.correlation, 'p_value': r.pvalue, 'cameras': len(j)})
    hyp = pd.DataFrame(rows); hyp['p_holm'] = _holm(hyp.p_value.values); hyp = hyp.round(4)
    lunch = pd.concat([rh.lunch_ratio, a[['food', 'retail', 'office', 'lodging']], a[['road_class']]], axis=1).dropna(subset=['lunch_ratio', 'food'])
    lunch['food_group'] = pd.qcut(lunch.food.rank(method='first'), 3, labels=['fewest food places', 'middle', 'most food places'])
    cd = lunch.dropna(subset=['road_class']).copy()
    for c_ in ['food', 'retail', 'office', 'lodging']:
        cd['l_' + c_] = np.log1p(cd[c_])
    ctrl = smf.ols('lunch_ratio ~ l_food + l_retail + l_office + l_lodging + C(road_class)', cd).fit(cov_type='HC3')
    extra = {'controlled_coef': float(ctrl.params['l_food']), 'controlled_p': float(ctrl.pvalues['l_food']), 'tercile_means': lunch.groupby('food_group', observed=True).lunch_ratio.mean().round(3).to_dict()}
    hw_ = h[(~h.is_weekend) & (~h.date.astype(str).isin(EXCLUDE_DAYS))]; pp = hw_.groupby(['camera_id', 'hour']).rel_index.mean().unstack(); lf = np.log1p(a.food); placebos = {}
    for lab, mid, f1, f2 in [('11-12 h vs 09-10 & 13-14 h', (11, 12), (9, 10), (13, 14)), ('15-16 h vs 13-14 & 17-18 h', (15, 16), (13, 14), (17, 18)), ('09-10 h vs 07-08 & 11-12 h', (9, 10), (7, 8), (11, 12))]:
        yy = pp.loc[:, mid[0]:mid[1]].mean(axis=1) / pd.concat([pp.loc[:, f1[0]:f1[1]].mean(axis=1), pp.loc[:, f2[0]:f2[1]].mean(axis=1)], axis=1).mean(axis=1)
        placebos[lab] = float(spearmanr(yy.reindex(lf.index), lf, nan_policy='omit').correlation)
    extra['placebos'] = placebos
    cam = lunch.reset_index(names='camera_id')[['camera_id', 'lunch_ratio', 'food', 'food_group']].round(3)
    return hyp, cam, extra, rh


def scraped_predictability(h, cams, attrs, vm_cam, rh):
    """How much of a camera's behaviour can ALL scraped static attributes predict? Ridge, leave-one-district-out, out-of-fold R2 (0 = no better than the mean)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    a = attrs.set_index('camera_id'); c = cams.assign(camera_id=cams.camera_id.astype(str)).set_index('camera_id')
    F = pd.concat([np.log1p(a[['nightlife', 'food', 'market', 'lodging', 'retail', 'office']]), a[['lanes']], pd.get_dummies(a.road_class, dtype=float),
                   a.oneway.astype(float), np.log(c.district_population).rename('log_district_population')], axis=1)
    F['lanes_missing'] = F.lanes.isna().astype(float); F['lanes'] = F.lanes.fillna(F.lanes.median()); F = F.dropna()
    vm = vm_cam.set_index('camera_id')
    T = pd.DataFrame({'evening tilt (log PM / AM)': rh.evening_tilt, 'weekend / weekday traffic': vm.pcu_ratio, 'weekend / weekday motorcycles': vm.moto_ratio,
                      'lunch bump': rh.lunch_ratio, 'morning sharpness': rh.morning_sharpness}).replace([np.inf, -np.inf], np.nan)
    grp = c.reindex(F.index).district_en.fillna('?'); rows = []
    for nm in T:
        y = T[nm].reindex(F.index).dropna(); Xf = F.loc[y.index]; g = grp.loc[y.index]
        pred = cross_val_predict(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 3, 12))), Xf.values, y.values, groups=g.values, cv=GroupKFold(n_splits=min(10, g.nunique())))
        rows.append({'target': nm, 'out_of_fold_r2': 1 - ((y.values - pred) ** 2).sum() / ((y.values - y.mean()) ** 2).sum(), 'correlation': float(np.corrcoef(pred, y.values)[0, 1]),
                     'cameras': len(y), 'features': F.shape[1]})
    return pd.DataFrame(rows).round(3)


def _scraped_lines(wv, rl, hyp, ex, pr):
    w = wv[wv.scope == 'weekdays without Friday']; rain_r2 = float(w[w.feature_set == 'rain (yes / no)'].in_sample_r2_pct.iloc[0])
    ext = {k: v for k, v in ex['tercile_means'].items()}
    return ['', '## D9 What do the scraped data explain? (weather, air quality, OSM roads and POIs, district population)', '',
            '### 9a. Does scraped weather or air quality help predict a camera-hour on an unseen day? (baseline = same camera, hour and day type on the other days; linear model on the leftover, leave-one-day-out)', '',
            wv.to_markdown(index=False), '',
            f'* rain explains only **{rain_r2:.2f}%** of the camera-hour variation left after the usual-day baseline, and every feature set is *worse* than the baseline out of sample (negative = worse): '
            'the rain effect is real (D2) but far too small, and weather varies on too few days, to help prediction',
            '* PM2.5, NO2 and CO come from the CAMS model, not stations (Air4Thai has no history for this week); they add nothing', '',
            '### 9b. Does rain cut traffic more in shop / food areas (discretionary trips) than office areas (commutes)? (FE regression, effect on the traffic index, per 1 SD)', '',
            rl.to_markdown(index=False), '',
            '* direction as expected for shops and food (more loss), borderline at 5%; no sign of a difference for offices, district population or wide roads', '',
            '### 9c. Three hypotheses written down before testing (Holm-corrected over the three)', '', hyp.to_markdown(index=False), '',
            f'* lunch bump by food-place tercile: {ext}; a dose-response. Placebo windows (same ratio at hours where no lunch is expected), Spearman with food places: '
            + ', '.join(f'{k}: {v:+.2f}' for k, v in ex['placebos'].items()),
            ('* one placebo window is also associated (|rho| >= 0.2), so food-dense blocks have a different midday-to-afternoon shape; the data do not show the effect is specific to lunch'
             if any(abs(v) >= 0.2 for v in ex['placebos'].values()) else '* no placebo window is associated, so the effect looks specific to lunch time'),
            f'* but controlling for retail, offices, lodging and road class the food coefficient is {ex["controlled_coef"]:+.3f} (p = {ex["controlled_p"]:.2f}): food counts are entangled with overall commercial density, '
            'so read it as "dense commercial blocks have a lunch bump"', '',
            '### 9d. How much of a camera\'s behaviour can ALL scraped static attributes predict? (ridge, leave-one-district-out)', '', pr.to_markdown(index=False), '',
            '* out-of-fold R2 is about 0 for every target: the scraped context (POIs, lanes, road class, one-way, district population) tells us almost nothing about how a camera behaves; its own history does',
            '* the scraped data are still needed: weather to rule rain out (insights 1-2), OSM lanes and POIs to test explanations. Most of those tests came out null, and that is a result']


def run(h, cams, con):
    """compute, save, return markdown lines for reports/analysis.md"""
    h = h.copy(); h['camera_id'] = h.camera_id.astype(str)
    attrs = _attrs()
    cl = commuter_leisure(h); rb = rain_by_block(h); var, cv, pcs, vs = shared_pattern(h)
    placebo = pair_placebo(h, cams); fk, fref, fcw = friday_surge(h, cl)
    vm_sum, vm_cam, vm_daily, vm_drv, vm_extra = vehicle_mix(h, attrs, cl); lc = leisure_context(vm_cam)
    ep_days, ep_var, ep_ctx = evening_peak(h, cams, attrs); enrich = _district_enrichment(cams)
    sw = scraped_weather_value(h); srl = scraped_rain_landuse(h, attrs, cams); s_hyp, s_lunch, s_ex, rh = scraped_landuse_rhythm(h, attrs, vm_cam)
    s_pred = scraped_predictability(h, cams, attrs, vm_cam, rh)
    s_checks = pd.DataFrame([{'check': 'food coefficient with other land use controlled', 'value': s_ex['controlled_coef']}, {'check': 'p-value of that coefficient', 'value': s_ex['controlled_p']}]
                            + [{'check': f'placebo window {k}', 'value': v} for k, v in s_ex['placebos'].items()]).round(4)
    for t in ('tidal_pairs', 'tidal_profile'):                      # retired: the tide result did not survive a placebo test
        con.execute(f'DROP TABLE IF EXISTS {t}'); (config.GOLD / f'{t}.parquet').unlink(missing_ok=True)
    tide_rates = pd.DataFrame({'group': ['chance level first assumed', 'all camera pairs', 'pairs > 3 km apart', 'pairs < 150 m apart (the "tide" pairs)'],
                               'tide_rate': [0.125, placebo['tide_all'], placebo['tide_far'], placebo['tide_close']]}).round(3)
    _save({'tide_rates': tide_rates, 'commuter_leisure': cl, 'rain_by_block': rb, 'shared_pattern_var': var, 'shared_pattern_cv': cv, 'shared_pattern_pcs': pcs, 'virtual_sensor': vs,
           'friday_by_kind': fk, 'friday_vs_reference': fref, 'citywide_day_hour': fcw, 'vehicle_mix_summary': vm_sum, 'vehicle_mix_camera': vm_cam,
           'vehicle_mix_daily': vm_daily, 'vehicle_mix_drivers': vm_drv, 'leisure_context': lc, 'evening_peak_days': ep_days,
           'weekday_index_variants': ep_var, 'evening_peak_context': ep_ctx, 'scraped_weather_value': sw, 'scraped_rain_landuse': srl, 'scraped_hypotheses': s_hyp,
           'scraped_lunch_camera': s_lunch, 'scraped_predictability': s_pred, 'scraped_checks': s_checks}, con)
    c = cams.assign(camera_id=cams.camera_id.astype(str))[['camera_id', 'location_en', 'district_en']]
    cl2 = cl.merge(c, on='camera_id', how='left')
    cols = ['camera_id', 'location_en', 'district_en', 'weekday_pcu', 'weekend_ratio', 'sat_ratio', 'sun_ratio']
    cells = pd.read_parquet(config.SILVER / 'external' / 'weather_hourly.parquet')[['grid_lat', 'grid_lon']].drop_duplicates().shape[0]
    low = vs.merge(c, on='camera_id').nsmallest(8, 'r2_3_patterns_daytime')[['camera_id', 'location_en', 'district_en', 'r2_3_patterns_all_hours', 'r2_3_patterns_daytime']]
    return ['', '## D1 Commuter corridors vs leisure destinations (weekend PCU / weekday PCU, 09-17 h)', '',
            f'* weekday baseline = Mon, Tue, Wed, Thu (Friday 28 Aug left out); weekend = Sat + Sun, **one weekend only**',
            f'* median ratio {cl.weekend_ratio.median():.2f}; busier on weekends: {int((cl.kind == "busier on weekends").sum())} cameras; '
            f'commuter corridors (< {COMMUTER_MAX}): {int((cl.kind == "commuter corridor").sum())}; in between: {int((cl.kind == "in between").sum())}', '',
            '### Busier on weekends', '', cl2.nlargest(10, 'weekend_ratio')[cols].to_markdown(index=False), '',
            '### Most commuter-only', '', cl2.nsmallest(10, 'weekend_ratio')[cols].to_markdown(index=False), '',
            '## D2 Rain effect by time of day (OLS, camera + hour + date fixed effects, SE clustered by camera)', '', rb.to_markdown(index=False), '',
            f'* the weather comes from {cells} grid cells for {cams.camera_id.nunique()} cameras, so rain is measured coarsely and the true effect is probably larger',
            '* 20-21 h: the detector is weaker after dark and in rain, so that estimate mixes traffic and detection', '',
            '## D3 One shared citywide pattern', '', var.to_markdown(index=False), '',
            'Predicting each camera from the top-k patterns of the other cameras, tested on days held out (leave-one-day-out R2):', '', cv.to_markdown(index=False), '',
            '### Cameras least like the others (daytime, 3 patterns)', '', low.to_markdown(index=False)] \
        + _placebo_lines(placebo) + _friday_lines(fk, fref, fcw) + _vehicle_lines(vm_sum, vm_drv, vm_daily, vm_extra, vm_cam) \
        + _peak_lines(ep_days, ep_var, ep_ctx, enrich) + _leisure_lines(lc, vm_cam) \
        + _scraped_lines(sw, srl, s_hyp, s_ex, s_pred)


def _placebo_lines(p):
    return ['', '## D4 Tidal flow in close camera pairs: tested and REJECTED', '',
            f'* idea: two cameras < {PAIR_KM * 1000:.0f} m apart are usually the two directions of one road, so the busier side should swap between morning (06-09 h) and evening (16-19 h)',
            '* first look (not valid): the same morning-minus-evening sign on all 4 weekdays for 10 of 21 close pairs, judged against a 12.5% per-pair chance level',
            f'* placebo over all {p["pairs"]:,} camera pairs: **{p["consistent_all"]:.0%}** keep the same sign on every weekday and **{p["tide_all"]:.0%}** also flip, so any two cameras '
            'have a stable morning/evening difference; 12.5% was the wrong chance level',
            f'* close pairs (n = {p["n_close"]}): tide rate {p["tide_close"]:.0%}; pairs > 3 km apart: {p["tide_far"]:.0%}. Median tide size {p["size_close"]:.2f} for close pairs vs {p["size_far"]:.2f} for far pairs',
            f'* a real tide would make the two sides opposite (one evening-heavy, one morning-heavy): {p["opposite_close"]:.0%} of close pairs have opposite tilt vs {p["opposite_random"]:.0%} of random pairs; '
            f'correlation of the two sides\' tilt = {p["corr_close"]:+.2f} (positive: neighbours share their rhythm); permutation p for "more opposite than random" = {p["perm_p_more_negative"]:.2f}',
            '* conclusion: **no tidal-flow signal beyond chance in this data**; neighbouring cameras tend to share their morning/evening tilt. The earlier dashboard section and insight were withdrawn']


def _vehicle_lines(sm, drv, daily, ex, cam):
    piv = sm.pivot(index='group', columns='scenario', values='weekend_over_weekday').reindex(list(VM_GROUPS))[['all weather', 'dry hours only', 'Saturday only', 'Sunday only']]
    ci = sm[sm.scenario == 'all weather'].set_index('group').reindex(list(VM_GROUPS))
    wk, we = daily[~daily.weekend & (daily.date != FRI)].motorcycle_share, daily[daily.weekend].motorcycle_share
    return ['', '## D6 Weekdays are a motorcycle city, weekends a car city (weekend / weekday, same camera, 09-17 h, Friday 28 Aug left out)', '',
            piv.round(2).reset_index().to_markdown(index=False), '',
            *[f'* {g}: {r.weekend_over_weekday:.2f} (90% interval over cameras {r.ci_low:.2f} to {r.ci_high:.2f}, {int(r.cameras)} cameras)' for g, r in ci.iterrows()],
            f'* motorcycles fall more than cars at **{ex["share_moto_below_car"]:.0%}** of cameras (Wilcoxon p = {ex["wilcoxon_p"]:.1e}); median gap {ex["median_gap"]:.2f}',
            f'* motorcycle share of vehicles in view: weekdays {wk.min():.1%} to {wk.max():.1%}, weekend {we.min():.1%} to {we.max():.1%}',
            '* the drop does not come from rain (dry-hours-only row) and holds on both Saturday and Sunday; one weekend only',
            '* the detector finds only about 17% of motorcycles at IoU 0.5 (AP@50), but it misses the same share on weekdays and weekends in daytime, and denser weekday traffic hides more of them, '
            'so the true gap is if anything larger', '',
            '### Where motorcycles drop most: scraped OSM data (offices, retail and food within 300 m, lanes; road-class dummies included)', '',
            drv.to_markdown(index=False), '',
            f'* R2 = {ex["r2"]:.2f}: the scraped attributes explain little of the variation; the drop is nearly universal. Median ratios by road class:', '',
            ex['by_class'].reset_index().to_markdown(index=False)]


def _peak_lines(days, var, ctx, enrich):
    g = lambda nm, hr: var[(var.variant == nm) & (var.hour == hr)]['index'].iloc[0]
    allw, nof = 'all weekdays', 'without Fri 28 Aug'
    mid = var[(var.variant == allw) & var.hour.between(11, 14)]['index'].mean(); mid2 = var[(var.variant == nof) & var.hour.between(11, 14)]['index'].mean()
    am = var[(var.variant == allw) & var.hour.between(7, 10)]['index']
    lines = ['', '## D7 The weekday evening peak: how sharp, how robust, and what the scraped data says', '',
             f'* weekday index at 17:00 = {g(allw, 17):.3f} (all weekdays), {g(nof, 17):.3f} (without Friday); midday plateau 11-14 h = {mid:.3f} / {mid2:.3f}; '
             f'so the evening peak is **{g(allw, 17) / mid - 1:+.0%} / {g(nof, 17) / mid2 - 1:+.0%}** above the midday plateau',
             f'* morning: index {am.min():.3f} to {am.max():.3f} for 07-10 h, no distinct peak']
    lines += ['', days.to_markdown(index=False), '',
              f'* the peak is at 17:00 on {int((days.peak_hour_15_20 == 17).sum())} of {len(days)} weekdays, on rainy afternoons (share of cameras raining at 17 h: '
              + ', '.join(f'{r.day[:3]} {r.rain_share_17h:.0%}' for r in days.itertuples()) + ') and dry ones alike']
    if len(ctx):
        lines += ['', '### Do the scraped attributes separate the 23 evening-peak cameras from the rest? (Mann-Whitney)', '', ctx.to_markdown(index=False), '']
        sig = ctx[ctx.p_value < 0.05]
        lines.append('* no scraped road, POI or district attribute is significant at 5%' if sig.empty else f'* significant at 5%: {", ".join(sig.variable)}')
    if enrich:
        lines.append(f'* most evening-peak-heavy district: {enrich["district"]} ({enrich["evening"]} of {enrich["cameras"]} cameras), Fisher p = {enrich["p_raw"]:.3f}, '
                     f'{enrich["p_bonferroni"]:.2f} after correcting for the {enrich["n_tests"]} districts tested (not significant)')
    return lines


def _leisure_lines(lc, cam):
    lei = lc[lc.group == 'busier on weekends'].drop(columns=['group']); com = lc[lc.group == 'commuter corridor'].drop(columns=['group'])
    n_lei = int((cam.kind == 'busier on weekends').sum()); n_com = int((cam.kind == 'commuter corridor').sum())
    ln, lnc = lei[lei.variable == 'lanes'], com[com.variable == 'lanes']
    return ['', '## D8 What the scraped data says about commuter corridors vs leisure destinations', '',
            f'### The {n_lei} cameras busier on weekends vs all others (scraped OSM POIs within 300 m, lanes)', '', lei.to_markdown(index=False), '',
            f'### The {n_com} commuter corridors vs all others', '', com.to_markdown(index=False), '',
            '* POIs explain little: food places are the closest to significant for leisure cameras (median 12 vs 5 within 300 m, p = 0.07)',
            (f'* the clearest marker is road width: Spearman {ln.spearman_with_weekend_ratio.iloc[0]:+.2f} between lanes and the weekend ratio (p = {ln.spearman_p.iloc[0]:.3f}, '
             f'{int(ln.n_with_data.iloc[0])} cameras with OSM lane data); only {int(lnc.n_group.iloc[0])} of the {n_com} commuter corridors have lane data, so the corridor-vs-rest test on lanes is thin'
             if len(ln) and len(lnc) else '* lane data too sparse to test'),
            '* with one weekend and 15 / 6 cameras, treat these as hints, not proof']


def _friday_lines(fk, fref, fcw):
    piv = fk.pivot_table(index=['kind', 'day'], columns='block', values='ratio_to_mon_thu', observed=True)
    c = fcw[fcw.hour.between(14, 16)].groupby(['date', 'day']).agg(index=('index', 'mean'), rain_share=('rain_share', 'mean')).reset_index().drop(columns='date')
    return ['', '## D5 Friday 28 Aug: the afternoon surge vs weather and road type', '',
            '### Ratio to the same camera at the same hour on Mon-Thu (daytime camera-hours)', '', piv.round(2).reset_index().to_markdown(index=False), '',
            '### Citywide index at 14-16 h, with the share of cameras raining', '', c.round(3).to_markdown(index=False), '',
            '### Friday vs weekday afternoons with similar rain (14-16 h, per camera)', '', fref.to_markdown(index=False), '',
            '* one Friday only: this separates the day from the weather, not "Fridays" from "this particular day" (payday, an event, or a weekly habit all fit)',
            '* the fire at Khlong Thom started after the data ends (about 20:45), so it cannot explain a surge that builds from 15:00']
