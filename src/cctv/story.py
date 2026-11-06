"""Tables for the Insights storyline (data/gold/story_*.parquet + reports/analysis.md section S).

Act I   who is on the road, when and where
  S1 rhythm     hourly traffic by vehicle type relative to its own midday level (11-14 h = 1.0): the rush hour is a motorcycle rush
  S2 rush       per-camera morning / evening rush of motorcycles vs cars, with per-day consistency
  S3 reliab     Saturday vs Sunday weekend ratio per camera (is the commuter / leisure label repeatable?)
Act II  what to do with it
  S4 targets    where and when a campaign reaches motorcyclists (weekday 07-09 / 16-18) and weekend crowds (weekend 11-17)
  S5 zones      crowded spots next to rail (leave the car), walkable zones (OSM walkways, crossings, destinations, rail) with
                station-measured PM2.5 (Air4Thai, Sep-Oct 2026)
  S6 guide      notable landmarks (Wikidata sitelinks), attractions, parks, markets and food places around the leisure spots, plus
                weekend car traffic by hour (calmest / busiest 2 h) and the nearest rail station for each spot

Inputs: data/gold/camera_hour.parquet, cameras.parquet, commuter_leisure.parquet, office_motorcycle_camera.parquet and the scraped
tables in data/silver/external (camera_context, camera_pois, camera_places, camera_walk, wikidata_landmarks, air4thai_*).
"""
import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from cctv import config

EXT = config.SILVER / 'external'
WEEKDAYS = ['2026-08-25', '2026-08-26', '2026-08-27', '2026-08-31']     # Tue-Thu + Mon (Fri 28 Aug left out: unusually busy)
SAT, SUN = '2026-08-29', '2026-08-30'
VEH = {'mean_car_like': 'cars / vans / pickups', 'mean_motorcycle': 'motorcycles', 'mean_heavy': 'buses / trucks'}
PLACE_TYPES = re.compile(r'wat|temple|palace|museum|park|market|mall|shopping|monument|shrine|tower|church|mosque|historic|archaeolog|zoo|garden|'
                         r'square|tourist|stadium|theatre|theater|gallery|bridge|chinatown|memorial|landmark|street|canal|pier|station', re.I)
NOT_PLACES = re.compile(r'business|enterprise|company|season|attack|district|subdistrict|city|human|organization|government|ministry|embassy|'
                        r'school|university|hospital|hotel|bank|event|election|film|album|band|sport', re.I)


def _dist_m(lat, lon, la, lo):
    return np.hypot((np.asarray(la) - lat) * 111_320, (np.asarray(lo) - lon) * 111_320 * np.cos(np.radians(lat)))


def _save(tables, con):
    for name, df in tables.items():
        df.to_parquet(config.GOLD / f'{name}.parquet', index=False)
        con.register('_df', df); con.execute(f'CREATE OR REPLACE TABLE {name} AS SELECT * FROM _df'); con.unregister('_df')


def rhythm(h):
    d = h.assign(day=np.where(h.date.isin([SAT, SUN]), 'Weekend', np.where(h.date.isin(WEEKDAYS), 'Weekday', None))).dropna(subset=['day'])
    rows = []
    for day, g in d.groupby('day'):
        prof = g[g.hour.between(6, 20)].groupby('hour')[list(VEH)].mean()
        base = g[g.hour.between(11, 14)][list(VEH)].mean()
        for col, lab in VEH.items():
            for hr, v in prof[col].items():
                rows.append({'day': day, 'vehicle': lab, 'hour': int(hr), 'vs_midday': float(v / base[col]), 'in_view': float(v)})
    return pd.DataFrame(rows)


def rush(h):
    def ratio(sub, col, a, b):
        x = sub[sub.hour.between(*a)].groupby('camera_id')[col].mean() / sub[sub.hour.between(*b)].groupby('camera_id')[col].mean()
        return np.log(x.replace([np.inf, 0], np.nan))
    rows = []
    for win, a in {'morning 07-08 h': (7, 8), 'evening 17 h': (17, 17)}.items():
        for scope, dates in {'Weekday': WEEKDAYS, 'Weekend': [SAT, SUN], **{d: [d] for d in WEEKDAYS}}.items():
            s = h[h.date.isin(dates)]
            m, c = ratio(s, 'mean_motorcycle', a, (11, 14)), ratio(s, 'mean_car_like', a, (11, 14))
            dd = (m - c).dropna()
            if len(dd) < 20:
                continue
            rows.append({'window': win, 'scope': scope, 'cameras': len(dd), 'motorcycles_vs_midday': float(np.exp(m.median())), 'cars_vs_midday': float(np.exp(c.median())),
                         'share_cams_moto_above_cars': float((dd > 0).mean()), 'wilcoxon_p': float(stats.wilcoxon(dd).pvalue)})
    return pd.DataFrame(rows)


def peak_hours(h):
    """each camera's busiest weekday hour between 15 and 19 h, for cars and for motorcycles"""
    w = h[h.date.isin(WEEKDAYS) & h.hour.between(15, 19)]
    rows = []
    for col, lab in [('mean_car_like', 'cars / vans / pickups'), ('mean_motorcycle', 'motorcycles')]:
        pk = w.groupby(['camera_id', 'hour'])[col].mean().unstack().idxmax(axis=1)
        rows += [{'vehicle': lab, 'peak_hour': int(hr), 'cameras': int(n)} for hr, n in pk.value_counts().sort_index().items()]
    return pd.DataFrame(rows)


def reliability(h):
    d = h[h.hour.between(9, 17)]
    wk = d[d.date.isin(WEEKDAYS)].groupby('camera_id').mean_pcu.mean()
    r = pd.DataFrame({'sat_ratio': d[d.date == SAT].groupby('camera_id').mean_pcu.mean() / wk, 'sun_ratio': d[d.date == SUN].groupby('camera_id').mean_pcu.mean() / wk}).dropna().reset_index()
    rho = stats.spearmanr(r.sat_ratio, r.sun_ratio)
    r['spearman'], r['spearman_p'] = rho.statistic, rho.pvalue
    return r


def air_quality(cams):
    st_p, hr_p = EXT / 'air4thai_stations.parquet', EXT / 'air4thai_pm25_hourly.parquet'
    if not (st_p.exists() and hr_p.exists()):
        return None, None
    st, hr = pd.read_parquet(st_p), pd.read_parquet(hr_p)
    day = hr.assign(date=hr.ts.dt.date).groupby(['stationID', 'date']).pm25.agg(['mean', 'count']).reset_index()
    day = day[day['count'] >= 18]
    s = day.groupby('stationID')['mean'].agg(pm25_mean='mean', days='size', days_over_thai=lambda x: float((x > 37.5).mean()), days_over_who=lambda x: float((x > 15).mean())).reset_index()
    s = st.merge(s, on='stationID')
    rows = []
    for r in cams.itertuples():
        dd = _dist_m(r.latitude, r.longitude, s.lat, s.lon); i = int(np.argmin(dd))
        rows.append({'camera_id': r.camera_id, 'aq_station': s.nameEN.iloc[i], 'aq_station_km': float(dd[i] / 1000), 'pm25_sepoct': float(s.pm25_mean.iloc[i]),
                     'days_over_who': float(s.days_over_who.iloc[i]), 'days_over_thai': float(s.days_over_thai.iloc[i])})
    return pd.DataFrame(rows), s


def landmark_filter(wd):
    """Wikidata items that a visitor would call a landmark: no rail stations (chapter 5's job) and no ordinary roads (unless famous, >= 10 Wikipedia editions, e.g. Patpong)"""
    wd = wd[wd.type.fillna('').str.contains(PLACE_TYPES) & ~wd.type.fillna('').str.contains(NOT_PLACES) & wd.name_en.notna()]
    tp = wd.type.fillna('') + ' ' + wd.name_en.fillna('')
    return wd[~tp.str.contains(r'station', case=False) & ~(tp.str.contains(r'(?:street|road)', case=False) & (wd.sitelinks < 10))]


def places_tables(cams):
    pl = pd.read_parquet(EXT / 'camera_places.parquet') if (EXT / 'camera_places.parquet').exists() else pd.DataFrame(columns=['camera_id', 'kind', 'name', 'name_en', 'cuisine', 'dist_m'])
    wd = pd.read_parquet(EXT / 'wikidata_landmarks.parquet') if (EXT / 'wikidata_landmarks.parquet').exists() else pd.DataFrame(columns=['qid', 'name_en', 'type', 'lat', 'lon', 'sitelinks'])
    wd = landmark_filter(wd)
    lm = []
    for r in cams.itertuples():
        dd = _dist_m(r.latitude, r.longitude, wd.lat, wd.lon)
        lm.append(wd[dd <= 500].assign(camera_id=r.camera_id, dist_m=dd[dd <= 500].round(0)))
    lm = pd.concat(lm, ignore_index=True) if lm else pd.DataFrame()
    counts = pl.pivot_table(index='camera_id', columns='kind', values='name', aggfunc='size', fill_value=0) if len(pl) else pd.DataFrame(index=cams.camera_id)
    counts.columns = [f'n_{c.split(" ")[0].replace("/", "")}' for c in counts.columns]
    notable = lm[lm.sitelinks >= 3].groupby('camera_id').size().rename('n_notable') if len(lm) else pd.Series(dtype=int, name='n_notable')
    return pl, lm, counts.join(notable, how='outer').fillna(0).reset_index().rename(columns={'index': 'camera_id'})


def guide_traffic(h, z, lei):
    """weekend car traffic by hour at each leisure spot: when is it calmest, when does it peak, and the nearest train"""
    we = h[h.date.isin([SAT, SUN]) & h.hour.between(7, 20) & h.camera_id.isin(lei)]
    wd = h[h.date.isin(WEEKDAYS) & h.hour.between(7, 20) & h.camera_id.isin(lei)]
    t = we.groupby(['camera_id', 'hour']).mean_car_like.mean().rename('cars_we').reset_index()
    t = t.merge(wd.groupby(['camera_id', 'hour']).mean_car_like.mean().rename('cars_wd').reset_index(), on=['camera_id', 'hour'], how='left')
    t['vs_peak'] = t.cars_we / t.groupby('camera_id').cars_we.transform('max')
    rows = []
    for cid, g in t.groupby('camera_id'):
        g = g.set_index('hour').cars_we
        day = g[(g.index >= 9) & (g.index <= 18)]                       # outings happen in the daytime: compare 2-hour blocks between 09 and 19 h
        blocks = {a: day.reindex([a, a + 1]).mean() for a in range(9, 18)}
        blocks = {a: v for a, v in blocks.items() if np.isfinite(v)}
        if len(blocks) < 4:
            continue
        calm, busy = min(blocks, key=blocks.get), max(blocks, key=blocks.get)
        rows.append({'camera_id': cid, 'calm_start': calm, 'busy_start': busy, 'calm_cars': blocks[calm], 'busy_cars': blocks[busy], 'calm_vs_busy': blocks[calm] / blocks[busy] - 1})
    sm = pd.DataFrame(rows).merge(z[['camera_id', 'location_en', 'weekend_ratio', 'nearest_rail', 'dist_rail_m']], on='camera_id', how='left')
    cars = z.merge(h[h.date.isin([SAT, SUN]) & h.hour.between(11, 17)].groupby('camera_id').mean_car_like.mean().rename('cars_we_day').reset_index(), on='camera_id', how='left')
    cars = cars.merge(h[h.date.isin(WEEKDAYS) & h.hour.between(11, 17)].groupby('camera_id').mean_car_like.mean().rename('cars_wd_day').reset_index(), on='camera_id', how='left')
    sm['cars_change_weekend'] = sm.camera_id.map(cars.set_index('camera_id').pipe(lambda d: d.cars_we_day / d.cars_wd_day - 1))
    return t, sm


def hero_landmarks(guide, gs, n=3):
    """the n best-known landmarks of the guide: most Wikipedia editions among landmarks within 500 m of the 10 spots shown in the guide,
    one per spot, only places a visitor can go to (no roads), with a freely licensed photo.  gs = guide_traffic summary (one row per spot)"""
    ip = EXT / 'landmark_images.parquet'
    if not ip.exists():
        return pd.DataFrame()
    img = pd.read_parquet(ip).rename(columns={'name_en': 'landmark'})[['landmark', 'qid', 'path', 'author', 'licence', 'page']]
    shown = gs.sort_values('weekend_ratio', ascending=False).head(10).camera_id
    c = guide[(guide.kind == 'notable landmark (Wikidata)') & guide.camera_id.isin(shown)].rename(columns={'name': 'landmark'})
    c = c.merge(img, on='landmark', how='inner')
    c = c[~c.landmark.str.contains(r'\b(?:Road|Street)\b', case=False)]
    c = c.sort_values(['sitelinks', 'dist_m'], ascending=[False, True]).drop_duplicates('camera_id').drop_duplicates('landmark').head(n)
    c = c.merge(gs[['camera_id', 'calm_start', 'busy_start', 'nearest_rail', 'dist_rail_m', 'cars_change_weekend']], on='camera_id', how='left')
    return c.rename(columns={'sitelinks': 'wikipedia_editions', 'dist_m': 'landmark_dist_m'})[['landmark', 'qid', 'wikipedia_editions', 'camera_id', 'location_en', 'landmark_dist_m', 'path', 'author', 'licence', 'page',
                                                                                                'calm_start', 'busy_start', 'nearest_rail', 'dist_rail_m', 'cars_change_weekend']]


def run(h, cams, con):
    h = h.assign(date=h.date.astype(str))
    h = h[~h.low_coverage.astype(bool)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ry, ru, rel, ph = rhythm(h), rush(h), reliability(h), peak_hours(h)
        wk, we = h[h.date.isin(WEEKDAYS)], h[h.date.isin([SAT, SUN])]
        win = lambda d, col, lo, hi: d[d.hour.between(lo, hi)].groupby('camera_id')[col].mean()
        ctx = pd.read_parquet(EXT / 'camera_context.parquet'); poi = pd.read_parquet(EXT / 'camera_pois.parquet')
        cl = pd.read_parquet(config.GOLD / 'commuter_leisure.parquet')[['camera_id', 'weekend_ratio', 'kind']]
        base = cams[['camera_id', 'location_en', 'district_en', 'latitude', 'longitude', 'road_class', 'lanes', 'lanes_imputed']].merge(ctx[['camera_id', 'dist_rail_m', 'nearest_rail', 'dist_siam_km']], on='camera_id', how='left') \
            .merge(poi[['camera_id', 'office', 'food', 'retail']], on='camera_id', how='left').merge(cl, on='camera_id', how='left')
        # S4 campaign targets
        t = base.assign(moto_wd_peak=lambda d: d.camera_id.map((win(wk, 'mean_motorcycle', 7, 9) + win(wk, 'mean_motorcycle', 16, 18)) / 2),
                        moto_we_peak=lambda d: d.camera_id.map((win(we, 'mean_motorcycle', 7, 9) + win(we, 'mean_motorcycle', 16, 18)) / 2),
                        cars_we_day=lambda d: d.camera_id.map(win(we, 'mean_car_like', 11, 17)), cars_wd_day=lambda d: d.camera_id.map(win(wk, 'mean_car_like', 11, 17)))
        # S5 crowding, walking, air
        crowd = wk[wk.hour.between(7, 19)].groupby('camera_id').pcu_per_lane.mean().rename('pcu_per_lane_wd')
        crowd_we = we[we.hour.between(7, 19)].groupby('camera_id').pcu_per_lane.mean().rename('pcu_per_lane_we')
        z = base.merge(crowd, on='camera_id', how='left').merge(crowd_we, on='camera_id', how='left')
        pl, lm, pc = places_tables(cams)
        z = z.merge(pc, on='camera_id', how='left')
        if (EXT / 'camera_walk.parquet').exists():
            z = z.merge(pd.read_parquet(EXT / 'camera_walk.parquet').drop(columns='radius_m'), on='camera_id', how='left')
        aq, aq_st = air_quality(cams)
        if aq is not None:
            z = z.merge(aq, on='camera_id', how='left')
        for c in ['footway_m', 'sidewalk_m', 'crossings', 'n_food', 'n_attraction', 'n_park', 'n_market', 'n_mall', 'n_temple', 'n_historic', 'n_notable']:
            if c not in z:
                z[c] = 0.0
            z[c] = z[c].fillna(0)
        z['walk_infra_m'] = z.footway_m + z.sidewalk_m
        z['destinations'] = z.n_food + z.n_attraction + z.n_park + z.n_market + z.n_mall + z.n_temple + z.n_historic
        z['rail_access'] = 1 - np.clip(z.dist_rail_m.fillna(5000), 0, 2000) / 2000
        pr = lambda s: s.rank(pct=True) * 100
        z['walk_score'] = (pr(z.walk_infra_m) + pr(z.crossings) + pr(z.destinations) + pr(z.rail_access)) / 4
        q75 = z.pcu_per_lane_wd.quantile(0.75)
        z['crowded'] = z.pcu_per_lane_wd >= q75
        z['transit_hotspot'] = z.crowded & (z.dist_rail_m <= 500)
        pm_med = z.pm25_sepoct.median() if 'pm25_sepoct' in z else np.nan
        z['walk_zone'] = (z.walk_score >= z.walk_score.quantile(0.75)) & ((z.pm25_sepoct <= pm_med) if 'pm25_sepoct' in z else True)
        # S6 weekend guide: the leisure spots and what is around them
        lei = z[(z.kind == 'busier on weekends') | z.weekend_ratio.rank(ascending=False).le(10)].camera_id
        guide = pl[pl.camera_id.isin(lei)].copy() if len(pl) else pl
        if len(lm):
            lmg = lm[lm.camera_id.isin(lei) & (lm.sitelinks >= 3)].assign(kind='notable landmark (Wikidata)', name=lambda d: d.name_en)
            guide = pd.concat([guide, lmg[['camera_id', 'kind', 'name', 'name_en', 'sitelinks', 'dist_m']]], ignore_index=True)
        guide = guide.merge(z[['camera_id', 'location_en', 'weekend_ratio']], on='camera_id', how='left')
        gt, gs = guide_traffic(h, z, set(lei))
        hero = hero_landmarks(guide, gs)
        # does the scraped context separate leisure from commuter cameras? (exploratory)
        cmp_rows = []
        for v in ['n_notable', 'n_attraction', 'n_food', 'destinations', 'walk_infra_m']:
            a, b = z[z.kind == 'busier on weekends'][v], z[z.kind == 'commuter corridor'][v]
            if len(a) >= 3 and len(b) >= 3:
                cmp_rows.append({'variable': v, 'leisure_median': float(a.median()), 'commuter_median': float(b.median()), 'rest_median': float(z[z.kind == 'in between'][v].median()),
                                 'spearman_with_weekend_ratio': float(stats.spearmanr(z[v], z.weekend_ratio, nan_policy='omit').statistic),
                                 'spearman_p': float(stats.spearmanr(z[v], z.weekend_ratio, nan_policy='omit').pvalue), 'n_leisure': len(a), 'n_commuter': len(b)})
        tabs = {'story_rhythm': ry, 'story_rush': ru, 'story_peak_hours': ph, 'story_reliability': rel, 'story_targets': t, 'story_zones': z, 'story_guide': guide, 'story_guide_traffic': gt, 'story_guide_summary': gs, 'story_guide_hero': hero, 'story_context_test': pd.DataFrame(cmp_rows)}
        if aq_st is not None:
            tabs['story_aq_stations'] = aq_st
    _save(tabs, con)
    am = ru[(ru.window.str.startswith('morning')) & (ru.scope == 'Weekday')].iloc[0]; pm = ru[(ru.window.str.startswith('evening')) & (ru.scope == 'Weekday')].iloc[0]
    L = ['', '## S Storyline tables (Insights tab)', '',
         f'* **S1-S2 rush hour = motorcycle rush.** Weekday 07-08 h vs 11-14 h: motorcycles {am.motorcycles_vs_midday:.2f}x, cars {am.cars_vs_midday:.2f}x; '
         f'motorcycles rise more than cars at {am.share_cams_moto_above_cars:.0%} of {am.cameras} cameras (Wilcoxon p = {am.wilcoxon_p:.1e}). '
         f'17 h: motorcycles {pm.motorcycles_vs_midday:.2f}x, cars {pm.cars_vs_midday:.2f}x ({pm.share_cams_moto_above_cars:.0%}, p = {pm.wilcoxon_p:.1e}).', '',
         ru.round(3).to_markdown(index=False), '',
         f'* **S3 repeatability of the weekend label:** Spearman between Saturday and Sunday weekend ratios = {rel.spearman.iloc[0]:.2f} (p = {rel.spearman_p.iloc[0]:.1e}, {len(rel)} cameras).',
         f'* **S5 zones:** crowded = weekday PCU per lane >= {q75:.2f} (top quartile); transit hotspots (crowded and rail <= 500 m) = {int(z.transit_hotspot.sum())}; '
         f'walk-campaign zones (walk score top quartile and PM2.5 at or below the median) = {int(z.walk_zone.sum())}.', '']
    if len(cmp_rows):
        L += ['**Does scraped context separate leisure from commuter cameras?** (exploratory)', '', pd.DataFrame(cmp_rows).round(3).to_markdown(index=False), '']
    return L
