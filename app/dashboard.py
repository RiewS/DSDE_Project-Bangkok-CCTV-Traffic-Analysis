"""Bangkok CCTV traffic dashboard (Streamlit).

  streamlit run app/dashboard.py

Reads the gold layer written by `python -m cctv.aggregate` (data/gold/cctv.duckdb) and the bronze QC table.
"""
import re
import sys
from pathlib import Path

import altair as alt
import duckdb
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cctv import config  # noqa: E402

_PREFIX = re.compile(r'^(?:footbridge|central barrier|the flyover|flyover|near|in front of|opposite|below/under|beside)\s+(?:near\s+|in front of\s+|of\s+)?', re.I)


def short_loc(s, n=30):
    """'Footbridge in front of Chatuchak Park on Kamphaeng Phet Road' -> 'Chatuchak Park' (the full text stays in tooltips)"""
    if not isinstance(s, str) or not s:
        return ''
    s, prev = re.sub(r'\s+', ' ', s.strip()), None
    while prev != s:
        prev, s = s, _PREFIX.sub('', s)
    m = re.search(r'police box on (.+)$', s, re.I)                  # "the police box" alone says nothing: keep the road
    if m:
        return f'Police box, {m.group(1)}'[:n]
    return s.split(' on ')[0].strip()[:n]


GROUPS = ['car_like', 'motorcycle', 'heavy', 'small_public']
GROUP_LABEL = {'car_like': 'Car / van / pickup', 'motorcycle': 'Motorcycle', 'heavy': 'Bus / truck', 'small_public': 'Tuktuk / songthaew'}
# categorical slots 1-4 in fixed order (validated reference palette); sequential = one blue ramp
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
SEQ_BLUE = [[205, 226, 251], [134, 182, 239], [57, 135, 229], [37, 106, 191], [16, 66, 129]]
GROUP_BOX = {'car_like': (42, 120, 214), 'motorcycle': (235, 104, 52), 'heavy': (27, 175, 122), 'small_public': (237, 161, 0)}

st.set_page_config(page_title='Bangkok CCTV Traffic', layout='wide')


@st.cache_data
def load():
    db = config.GOLD / 'cctv.duckdb'
    with duckdb.connect(str(db), read_only=True) as con:
        h = con.execute('SELECT * FROM camera_hour').df()
        cams = con.execute('SELECT * FROM cameras').df()
        counts = con.execute('SELECT * FROM image_counts').df()
    qc = pd.read_parquet(config.BRONZE / 'images_qc.parquet')
    h['date'] = pd.to_datetime(h.date).dt.date
    counts['date'] = pd.to_datetime(counts.date).dt.date
    return h, cams, counts, qc


@st.cache_data
def load_analysis():
    """outputs of `python -m cctv.analysis` (None if it has not run yet)"""
    files = {n: config.GOLD / f'{n}.parquet' for n in ['camera_clusters', 'cluster_profiles', 'anomalies', 'peak_profile', 'peak_hours', 'rain_effect']}
    if not all(f.exists() for f in files.values()):
        return None
    out = {n: pd.read_parquet(f) for n, f in files.items()}
    for n in ['commuter_leisure', 'rain_by_block', 'shared_pattern_var', 'shared_pattern_cv', 'shared_pattern_pcs', 'virtual_sensor',
              'friday_by_kind', 'friday_vs_reference', 'citywide_day_hour', 'vehicle_mix_summary', 'vehicle_mix_camera', 'vehicle_mix_daily',
              'vehicle_mix_drivers', 'leisure_context', 'evening_peak_days', 'weekday_index_variants', 'evening_peak_context',
              'scraped_weather_value', 'scraped_hypotheses', 'scraped_lunch_camera', 'scraped_predictability', 'scraped_checks']:   # added later: optional
        if (config.GOLD / f'{n}.parquet').exists():
            out[n] = pd.read_parquet(config.GOLD / f'{n}.parquet')
    return out


if not (config.GOLD / 'cctv.duckdb').exists():
    st.error('No gold data yet: run `python -m cctv.aggregate <predictions>` first.')
    st.stop()
h_all, cams, counts_all, qc = load()
model = pd.read_parquet(config.SILVER / 'detections.parquet', columns=['model']).model.iloc[0] if (config.SILVER / 'detections.parquet').exists() else '?'

st.title('Bangkok CCTV traffic, 25–31 Aug 2026 · V2')
st.caption(f'{cams.shape[0]} BMA cameras, a snapshot every ~10 minutes, 06:00–21:00. Vehicles detected by a YOLO26m model '
           f'trained for this project ({model}). A snapshot shows the vehicles *in view* (density, not flow).')

# ---- filters: one row above every chart ----
f1, f2, f3, f4 = st.columns([2, 1.2, 1.2, 1])
dates = sorted(h_all.date.unique())
d_from, d_to = f1.select_slider('Dates', options=dates, value=(dates[0], dates[-1]), format_func=lambda d: f'{d:%a %d %b}')
daytype = f2.radio('Days', ['All', 'Weekdays', 'Weekend'], horizontal=True)
districts = f3.multiselect('District', sorted(cams.district_en.dropna().unique()), placeholder='All districts')
hide_low = f4.toggle('Hide low-coverage hours', value=True, help='camera-hours with fewer than 3 usable snapshots')


def apply_filters(df):
    m = (df.date >= d_from) & (df.date <= d_to)
    if daytype != 'All':
        m &= df.is_weekend == (daytype == 'Weekend')
    if districts:
        m &= df.camera_id.isin(cams[cams.district_en.isin(districts)].camera_id)
    return df[m]


h = apply_filters(h_all)
if hide_low:
    h = h[~h.low_coverage]
counts = apply_filters(counts_all)
if h.empty:
    st.warning('No data for these filters.')
    st.stop()

daytype_filtered = daytype != 'All'
tab_over, tab_ins, tab_map, tab_cam, tab_pat, tab_fac, tab_qc = st.tabs(['Overview', 'Insights', 'Map', 'Camera', 'Patterns', 'Factors', 'Data & model'])
an = load_analysis()


def render_commuter_leisure():
    """map of weekend / weekday traffic per camera + ranking bars (shown in the Insights tab)"""
    cx = an['commuter_leisure'].merge(cams[['camera_id', 'latitude', 'longitude', 'location_en', 'district_en']], on='camera_id', how='left')
    st.caption('Weekend ÷ weekday traffic (PCU, 09–17 h) for the same camera. Weekday baseline = Mon–Thu (Friday 28 Aug left out); weekend = Sat + Sun. '
               'One weekend only, so treat single cameras as indicative.')
    kcol = {'busier on weekends': [235, 104, 52], 'in between': [201, 200, 194], 'commuter corridor': [42, 120, 214]}
    cx['color'] = cx.kind.map(kcol); cx['label'] = cx.location_en.fillna('camera ' + cx.camera_id); cx['ratio'] = cx.weekend_ratio.round(2)
    l1, l2 = st.columns([1.3, 1])
    l1.pydeck_chart(pdk.Deck(
        layers=[pdk.Layer('ScatterplotLayer', cx, get_position='[longitude, latitude]', get_fill_color='color', get_radius=260, radius_min_pixels=6,
                          radius_max_pixels=16, stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=2, pickable=True)],
        initial_view_state=pdk.ViewState(latitude=cx.latitude.mean(), longitude=cx.longitude.mean(), zoom=10.3),
        tooltip={'text': '{label}\n{district_en}\nweekend ÷ weekday: {ratio}\n{kind}'}, map_style=None))
    l1.caption('Orange = busier on weekends (ratio ≥ 1.0) · blue = commuter corridor (< 0.7) · grey = in between.')
    khex = {'busier on weekends': '#eb6834', 'in between': '#c9c8c2', 'commuter corridor': '#2a78d6'}
    rank = pd.concat([cx.nlargest(8, 'weekend_ratio'), cx.nsmallest(8, 'weekend_ratio')]).drop_duplicates('camera_id')
    rank['name'] = rank.camera_id + ' · ' + rank.label.map(short_loc)
    l2.markdown('**Most weekend-like (top) and most commuter-only (bottom) cameras**')
    l2.altair_chart(alt.layer(
        alt.Chart(rank).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y('name:N', sort='-x', title=None, axis=alt.Axis(labelOverlap=False, labelLimit=170)), x=alt.X('weekend_ratio:Q', title='weekend ÷ weekday traffic'),
            color=alt.Color('kind:N', scale=alt.Scale(domain=list(khex), range=list(khex.values())), legend=None),
            tooltip=['label', 'district_en', alt.Tooltip('weekend_ratio:Q', format='.2f', title='weekend ÷ weekday'), 'kind']),
        alt.Chart(pd.DataFrame({'x': [1]})).mark_rule(color='gray', strokeDash=[4, 3]).encode(x='x:Q')).properties(height=26 * len(rank) + 30), width='stretch')
    l2.caption('Dashed line = 1.0: the weekend is as busy as a weekday.')

# ---------------- Overview ----------------
with tab_over:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Cameras', h.camera_id.nunique())
    k2.metric('Snapshots analysed', f'{len(counts):,}')
    k3.metric('Vehicles in view per snapshot', f'{counts.total.mean():.1f}')
    k4.metric('Motorcycle share', f'{counts.motorcycle.sum() / max(counts.total.sum(), 1):.0%}')

    c1, c2 = st.columns(2)
    prof = (h.assign(day=np.where(h.is_weekend, 'Weekend', 'Weekday'))
            .groupby(['hour', 'day']).agg(rel_index=('rel_index', 'mean'), cameras=('camera_id', 'nunique')).reset_index())
    hover = alt.selection_point(fields=['hour'], nearest=True, on='pointerover', empty=False)
    base = alt.Chart(prof).encode(x=alt.X('hour:O', title='Hour of day'))
    line = base.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=64)).encode(
        y=alt.Y('rel_index:Q', title='Traffic index (1 = camera\'s busy level)'),
        color=alt.Color('day:N', scale=alt.Scale(domain=['Weekday', 'Weekend'], range=SERIES[:2]), legend=alt.Legend(title=None, orient='top')),
        tooltip=['hour', 'day', alt.Tooltip('rel_index:Q', format='.2f', title='index'), 'cameras'])
    rule = base.mark_rule(color='gray', opacity=0.4).encode(opacity=alt.condition(hover, alt.value(0.4), alt.value(0))).add_params(hover)
    c1.subheader('When is traffic heaviest?')
    layers = line + rule
    if an is not None and not daytype_filtered and not districts and (d_from, d_to) == (dates[0], dates[-1]):
        # 95% CI from the camera bootstrap (cctv.effects), only meaningful for the unfiltered week
        band = an['peak_profile'].rename(columns={'day_type': 'day'}).assign(day=lambda d: d.day.str.capitalize())
        layers = alt.Chart(band).mark_area(opacity=0.18).encode(
            x='hour:O', y='ci_low:Q', y2='ci_high:Q',
            color=alt.Color('day:N', scale=alt.Scale(domain=['Weekday', 'Weekend'], range=SERIES[:2]), legend=None)) + layers
    c1.altair_chart(layers.properties(height=320), width='stretch')
    if an is not None:
        pk = an['peak_hours']
        c1.caption('Peaks (bootstrap over cameras): ' + '; '.join(
            f"{r.day_type} {r.window} {r.peak_hour:02d}:00 (90% range {r.peak_hour_90pct_range})" for r in pk.itertuples()))
    c1.caption('Index = camera-hour PCU / that camera\'s 90th-percentile snapshot PCU, averaged over cameras, so cameras with a wide or narrow view weigh the same.')

    mix = counts.groupby('hour')[GROUPS].mean().reset_index().melt('hour', var_name='group', value_name='vehicles')
    mix['group'] = mix.group.map(GROUP_LABEL)
    c2.subheader('Vehicle mix by hour')
    c2.altair_chart(alt.Chart(mix).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2, stroke='white', strokeWidth=1).encode(
        x=alt.X('hour:O', title='Hour of day'), y=alt.Y('vehicles:Q', title='Vehicles in view per snapshot'),
        color=alt.Color('group:N', scale=alt.Scale(domain=[GROUP_LABEL[g] for g in GROUPS], range=SERIES), legend=alt.Legend(title=None, orient='top')),
        order=alt.Order('group_order:Q'),
        tooltip=['hour', 'group', alt.Tooltip('vehicles:Q', format='.2f')]).transform_calculate(
        group_order=f"indexof({[GROUP_LABEL[g] for g in GROUPS]}, datum.group)").properties(height=320), width='stretch')

    st.subheader('Day x hour heat map')
    dh = h.groupby(['date', 'hour']).rel_index.mean().reset_index()
    dh['day'] = pd.to_datetime(dh.date).dt.strftime('%a %d')
    st.altair_chart(alt.Chart(dh).mark_rect(stroke='white', strokeWidth=1).encode(
        x=alt.X('hour:O', title='Hour of day'), y=alt.Y('day:N', title=None, sort=sorted(dh.day.unique(), key=lambda s: s[-2:])),
        color=alt.Color('rel_index:Q', scale=alt.Scale(range=['#cde2fb', '#104281']), legend=alt.Legend(title='index')),
        tooltip=['day', 'hour', alt.Tooltip('rel_index:Q', format='.2f', title='index')]).properties(height=260), width='stretch')

# ---------------- Map ----------------
with tab_map:
    m1, m2 = st.columns([1, 3])
    hour = m1.slider('Hour of day', 6, 20, 18)
    metric = m1.radio('Colour by', ['Traffic index', 'PCU per lane', 'Motorcycle share'])
    col = {'Traffic index': 'rel_index', 'PCU per lane': 'pcu_per_lane', 'Motorcycle share': 'share_motorcycle'}[metric]
    pts = h[h.hour == hour].groupby('camera_id')[[col, 'mean_total']].mean().reset_index().merge(
        cams[['camera_id', 'latitude', 'longitude', 'location_en', 'district_en', 'road_class']], on='camera_id')
    if pts.empty:
        m2.info('No camera has data for this hour.')
    else:
        q = pts[col].rank(pct=True).fillna(0)
        pts['color'] = [SEQ_BLUE[min(int(v * 5), 4)] for v in q]
        pts['label'] = pts.location_en.fillna('camera ' + pts.camera_id)
        pts['value'] = pts[col].round(2)
        m2.pydeck_chart(pdk.Deck(
            layers=[pdk.Layer('ScatterplotLayer', pts, get_position='[longitude, latitude]', get_fill_color='color',
                              get_radius=260, radius_min_pixels=6, radius_max_pixels=18, stroked=True, get_line_color=[255, 255, 255],
                              line_width_min_pixels=2, pickable=True)],
            initial_view_state=pdk.ViewState(latitude=pts.latitude.mean(), longitude=pts.longitude.mean(), zoom=10.5),
            tooltip={'text': '{label}\n{district_en} · {road_class}\n' + metric + ': {value}\nvehicles in view: {mean_total}'},
            map_style=None))
        m1.caption('Darker = higher (5 quantile steps of the selected measure at this hour).')
        top = pts.nlargest(10, col).assign(name=lambda d: d.camera_id + ' · ' + d.label.map(short_loc))
        m1.markdown(f'**Top 10 cameras at {hour:02d}:00**')
        m1.altair_chart(alt.Chart(top).mark_bar(color=SERIES[0], cornerRadiusEnd=3).encode(
            y=alt.Y('name:N', sort='-x', title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)), x=alt.X('value:Q', title=metric),
            tooltip=['label', 'district_en', alt.Tooltip('value:Q', title=metric)]).properties(height=270), width='stretch')

# ---------------- Camera ----------------
with tab_cam:
    opts = cams.assign(label=cams.camera_id + ' · ' + cams.location_en.fillna('(no English name)')).set_index('camera_id').label
    cam = st.selectbox('Camera', opts.index, format_func=opts.get, index=int(np.argmax(opts.index == h.groupby('camera_id').mean_pcu.mean().idxmax())))
    info = cams.set_index('camera_id').loc[cam]
    hc = h_all[(h_all.camera_id == cam)].sort_values('ts_hour')
    a1, a2, a3, a4 = st.columns(4)
    a1.metric('District', info.district_en or '-')
    a2.metric('Road', f'{info.road_class or "-"} · {int(info.lanes) if pd.notna(info.lanes) else "?"} lanes')
    a3.metric('Vehicles in view (mean)', f'{hc.mean_total.mean():.1f}')
    a4.metric('Busiest hour', f'{int(hc.groupby("hour").rel_index.mean().idxmax()):02d}:00' if len(hc) else '-')

    s = hc.melt(id_vars=['ts_hour'], value_vars=[f'mean_{g}' for g in GROUPS], var_name='group', value_name='vehicles')
    s['group'] = s.group.str[5:].map(GROUP_LABEL)
    st.altair_chart(alt.Chart(s).mark_line(strokeWidth=2).encode(
        x=alt.X('ts_hour:T', title=None), y=alt.Y('vehicles:Q', title='Vehicles in view (hourly mean)'),
        color=alt.Color('group:N', scale=alt.Scale(domain=[GROUP_LABEL[g] for g in GROUPS], range=SERIES), legend=alt.Legend(title=None, orient='top')),
        tooltip=[alt.Tooltip('ts_hour:T', format='%a %d %H:00', title='hour'), 'group', alt.Tooltip('vehicles:Q', format='.1f')]
    ).properties(height=280), width='stretch')

    snaps = counts_all[counts_all.camera_id == cam].sort_values('ts')
    if len(snaps):
        pick = st.select_slider('Snapshot', options=list(snaps.key), value=snaps.loc[snaps.total.idxmax(), 'key'],
                                format_func=lambda k: f'{pd.to_datetime(k.split("_", 1)[1], format="%Y%m%d_%H%M%S"):%a %d %H:%M}')
        row = qc[(qc.camera_id == cam) & (qc.ts == pd.to_datetime(pick.split('_', 1)[1], format='%Y%m%d_%H%M%S'))]
        if len(row) and (config.RAW_IMAGES / row.rel_path.iloc[0]).exists():
            det = pd.read_parquet(config.SILVER / 'detections.parquet', filters=[('key', '==', pick)])
            im = Image.open(config.RAW_IMAGES / row.rel_path.iloc[0]).convert('RGB')
            scale = 2
            im = im.resize((im.width * scale, im.height * scale))
            d = ImageDraw.Draw(im)
            for r in det.itertuples():
                d.rectangle([r.x1 * scale, r.y1 * scale, r.x2 * scale, r.y2 * scale], outline=GROUP_BOX[r.group], width=2)
            i1, i2 = st.columns([2, 1])
            i1.image(im, width='stretch')
            cnt = det.groupby(['class_name', 'group']).size().rename('boxes').reset_index().assign(group=lambda d: d.group.map(GROUP_LABEL))
            i2.altair_chart(alt.Chart(cnt).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y('class_name:N', sort='-x', title=None), x=alt.X('boxes:Q', title='boxes in this snapshot', axis=alt.Axis(tickMinStep=1)),
                color=alt.Color('group:N', scale=alt.Scale(domain=[GROUP_LABEL[g] for g in GROUPS], range=SERIES), legend=None),
                tooltip=['class_name', 'boxes']).properties(height=34 * len(cnt) + 40), width='stretch')
            i2.caption('Box colours follow the 4 groups in the chart above.')
        else:
            st.info('Raw image not available on this machine (data/raw is not in git).')

# ---------------- Factors ----------------
with tab_fac:
    st.subheader('Does rain change traffic?')
    # compare each rainy camera-hour with the same camera at the same hour of day on dry days
    dry = h[~h.is_raining].groupby(['camera_id', 'hour'])[['rel_index', 'share_motorcycle']].mean()
    wet = h[h.is_raining].join(dry, on=['camera_id', 'hour'], rsuffix='_dry').dropna(subset=['rel_index_dry'])
    r1, r2, r3 = st.columns(3)
    r1.metric('Rainy camera-hours (≥0.5 mm)', f'{len(wet):,}')
    if len(wet):
        r2.metric('Traffic index vs same camera & hour when dry', f'{(wet.rel_index - wet.rel_index_dry).mean():+.2f}')
        r3.metric('Motorcycle share change', f'{(wet.share_motorcycle - wet.share_motorcycle_dry).mean():+.1%}')
    st.caption('Paired comparison (same camera, same hour of day), so the result is not driven by when or where it rained.')
    if an is not None and len(an['rain_effect']):
        re_ = an['rain_effect'].copy()
        dry_mean = (re_.effect / re_.relative_to_dry).replace([np.inf, -np.inf], np.nan)          # the dry-weather level behind each % change
        re_['pct'] = re_.relative_to_dry * 100; re_['lo'] = re_.ci_low / dry_mean * 100; re_['hi'] = re_.ci_high / dry_mean * 100
        re_['category'] = re_.rain.str.replace(r' \(.*\)', '', regex=True).str.replace('any rain', 'any')
        re_['significant'] = np.where(re_.p_value < 0.05, 'p < 0.05', 'not significant')
        st.markdown('**How much rain changes traffic** (whole week; same camera, hour of day and date; dot = change vs dry, line = 95% CI clustered by camera)')
        outcomes = list(re_.outcome.drop_duplicates()); rcols = st.columns(len(outcomes))
        for oc, rc_ in zip(outcomes, rcols):
            d_ = re_[re_.outcome == oc]
            fb = alt.Chart(d_).encode(y=alt.Y('category:N', sort=['any', 'light', 'moderate', 'heavy'], title=None, axis=alt.Axis(labelOverlap=False)))
            colr = alt.Color('significant:N', scale=alt.Scale(domain=['p < 0.05', 'not significant'], range=[SERIES[1], '#9aa0a6']), legend=None)
            rc_.markdown(f'**{oc}**')
            rc_.altair_chart(alt.layer(
                fb.mark_rule(strokeWidth=2).encode(x=alt.X('lo:Q', title='change vs dry (%)'), x2='hi:Q', color=colr),
                fb.mark_point(size=90, filled=True, opacity=1).encode(x='pct:Q', color=colr, tooltip=[
                    'rain', alt.Tooltip('pct:Q', format='+.1f', title='change %'), alt.Tooltip('p_value:Q', format='.4f'), alt.Tooltip('n_rainy:Q', title='rainy camera-hours')]),
                fb.mark_rule(color='gray', strokeDash=[4, 3]).encode(x=alt.datum(0))).properties(height=170), width='stretch')
        st.caption('Orange = statistically clear (p < 0.05); grey = not distinguishable from no change. Rows: any rain, light (0.5–2 mm), moderate (2–5 mm), heavy (> 5 mm). '
                   'Heavy rain has only 65 camera-hours, so its interval is wide. Bus/truck share does not move with rain until heavy rain. '
                   'Motorcycle counts drop more than car counts mostly on Friday and after dark; in daytime without Friday the two fall about the same.')
    if an is not None and 'rain_by_block' in an:
        rb = an['rain_by_block']
        st.markdown('**Rain by time of day** (same regression with a rain × time-of-day term; change in the traffic index when it rains, 95% CI clustered by camera)')
        rbase = alt.Chart(rb).encode(y=alt.Y('block:N', sort=list(rb.block), title=None))
        st.altair_chart(alt.layer(
            rbase.mark_rule(strokeWidth=2, color=SERIES[0]).encode(x=alt.X('ci_low:Q', title='Change in traffic index when raining (vs dry, same camera / hour / date)'), x2='ci_high:Q'),
            rbase.mark_point(size=110, filled=True, color=SERIES[0]).encode(x='effect:Q', tooltip=[
                'block', alt.Tooltip('effect:Q', format='.3f'), alt.Tooltip('relative_to_dry:Q', format='.1%', title='vs dry'), 'n_rainy']),
            alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color='gray', strokeDash=[4, 3]).encode(x='x:Q')).properties(height=190), width='stretch')
        st.caption('Rain barely changes the morning commute (06–10 h) but trims midday traffic. The 20–21 h estimate is the largest but mixes traffic with '
                   'weaker detection after dark and in rain. Weather comes from only 9 grid cells for 100 cameras, so rain is measured coarsely '
                   'and the true effect is probably larger.')

    f1c, f2c = st.columns(2)
    rc = h.groupby('road_class').agg(pcu_per_lane=('pcu_per_lane', 'mean'), cameras=('camera_id', 'nunique')).reset_index()
    f1c.subheader('Load per lane by road class')
    f1c.altair_chart(alt.Chart(rc).mark_bar(color=SERIES[0], cornerRadiusEnd=4).encode(
        y=alt.Y('road_class:N', sort='-x', title=None), x=alt.X('pcu_per_lane:Q', title='PCU in view per lane'),
        tooltip=['road_class', alt.Tooltip('pcu_per_lane:Q', format='.2f'), 'cameras']).properties(height=260), width='stretch')

    pm = h.dropna(subset=['pm2_5']).assign(pm_bin=lambda d: pd.qcut(d.pm2_5, 5, duplicates='drop'))
    pmb = pm.groupby('pm_bin', observed=True).agg(rel_index=('rel_index', 'mean'), pm=('pm2_5', 'mean'), n=('rel_index', 'size')).reset_index()
    f2c.subheader('Traffic vs PM2.5 (model estimate)')
    f2c.altair_chart(alt.Chart(pmb).mark_line(strokeWidth=2, color=SERIES[0], point=alt.OverlayMarkDef(size=64)).encode(
        x=alt.X('pm:Q', title='PM2.5 (µg/m³), quintile mean'), y=alt.Y('rel_index:Q', title='Traffic index'),
        tooltip=[alt.Tooltip('pm:Q', format='.1f'), alt.Tooltip('rel_index:Q', format='.2f'), 'n']).properties(height=260), width='stretch')
    f2c.caption('PM2.5 comes from the CAMS model via Open-Meteo (Air4Thai has no history for this week); correlation, not causation.')

    st.subheader('Districts')
    dd = h.groupby('district_en').agg(rel_index=('rel_index', 'mean'), cameras=('camera_id', 'nunique')).reset_index().merge(
        cams.drop_duplicates('district_en')[['district_en', 'district_population']], on='district_en', how='left')
    dd['district'] = dd.district_en.str.replace(' District', '', regex=False)
    dbar = alt.Chart(dd).encode(y=alt.Y('district:N', sort='-x', title=None), x=alt.X('rel_index:Q', title='Traffic index (average over cameras and hours)'))
    bars = dbar.mark_bar(color=SERIES[0], cornerRadiusEnd=3).encode(
        tooltip=['district', alt.Tooltip('rel_index:Q', format='.2f', title='index'), 'cameras', alt.Tooltip('district_population:Q', format=',.0f', title='population')])
    labels = dbar.mark_text(align='left', dx=4, fontSize=11, color='gray').encode(text=alt.Text('cameras:Q', format='d'))
    st.altair_chart((bars + labels).properties(height=24 * len(dd) + 30), width='stretch')
    st.caption('Number at the end of each bar = cameras in the district.')

# ---------------- Patterns (k-means clusters, anomalies) ----------------
with tab_pat:
    if an is None:
        st.info('Run `python -m cctv.analysis` to compute camera clusters and anomalies.')
    else:
        cl, prof, anom = an['camera_clusters'], an['cluster_profiles'], an['anomalies']
        order = list(cl.cluster_name.value_counts().index)
        colors = SERIES + ['#e87ba4', '#008300']
        st.subheader('Cameras with the same daily rhythm')
        st.caption('k-means on each camera\'s weekday traffic shape (hourly index ÷ the camera\'s own mean), k chosen by silhouette score. '
                   'Busy and quiet roads with the same rhythm fall in the same cluster.')
        p1, p2 = st.columns([1.3, 1])
        prof = prof.merge(cl.cluster_name.value_counts().rename('cameras'), left_on='cluster_name', right_index=True)
        prof['label'] = prof.cluster_name + ' (' + prof.cameras.astype(str) + ')'
        labels = [prof[prof.cluster_name == n].label.iloc[0] for n in order]
        p1.altair_chart(alt.Chart(prof).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=50)).encode(
            x=alt.X('hour:O', title='Hour of day (weekdays)'), y=alt.Y('relative_level:Q', title='Traffic ÷ camera mean', scale=alt.Scale(zero=False)),
            color=alt.Color('label:N', scale=alt.Scale(domain=labels, range=colors[:len(labels)]), legend=alt.Legend(title=None, orient='top')),
            tooltip=['cluster_name', 'hour', alt.Tooltip('relative_level:Q', format='.2f')]).properties(height=320), width='stretch')
        pts = cl.merge(cams[['camera_id', 'latitude', 'longitude']], on='camera_id')
        rgb = lambda hx: [int(hx[i:i + 2], 16) for i in (1, 3, 5)]
        pts['color'] = pts.cluster_name.map({n: rgb(colors[i]) for i, n in enumerate(order)})
        pts['label'] = pts.location_en.fillna('camera ' + pts.camera_id)
        p2.pydeck_chart(pdk.Deck(
            layers=[pdk.Layer('ScatterplotLayer', pts, get_position='[longitude, latitude]', get_fill_color='color', get_radius=260,
                              radius_min_pixels=6, radius_max_pixels=16, stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=2, pickable=True)],
            initial_view_state=pdk.ViewState(latitude=pts.latitude.mean(), longitude=pts.longitude.mean(), zoom=10.3),
            tooltip={'text': '{label}\n{cluster_name}\n{district_en} · {road_class}'}, map_style=None))
        st.caption(' · '.join(f'{n}: {int((cl.cluster_name == n).sum())} cameras, mean silhouette {cl[cl.cluster_name == n].silhouette.mean():.2f}' for n in order)
                   + '  (silhouette: 1 = clearly in its group, 0 = on the border)')

        if 'shared_pattern_var' in an:
            sv, scv, spc, vsn = an['shared_pattern_var'], an['shared_pattern_cv'], an['shared_pattern_pcs'], an['virtual_sensor']
            st.subheader('How much of Bangkok moves together?')
            st.caption('Each camera\'s week is standardised; the first pattern is the citywide rhythm. Then every camera is predicted from the top patterns of the '
                       'OTHER cameras, tested on days held out (R²). "Daytime" leaves out the evening drop, which is partly the detector after dark.')
            v1, v2 = st.columns([1.2, 1])
            pcs_long = spc.melt('ts_hour', var_name='pattern', value_name='level')
            pcs_long['pattern'] = pcs_long.pattern.str.replace('_', ' ')
            v1.altair_chart(alt.Chart(pcs_long).mark_line(strokeWidth=1.6).encode(
                x=alt.X('ts_hour:T', title=None), y=alt.Y('level:Q', title='pattern strength'),
                color=alt.Color('pattern:N', scale=alt.Scale(range=SERIES[:3]), legend=alt.Legend(title=None, orient='top')),
                tooltip=[alt.Tooltip('ts_hour:T', format='%a %d %H:00'), 'pattern', alt.Tooltip('level:Q', format='.2f')]).properties(height=260), width='stretch')
            top = sv[sv.pattern == 'pattern 1'].set_index('scope').variance_explained
            v2.metric('Variance in the first citywide pattern', f"{top['all hours 06-20']:.0%} (all hours)  ·  {top['daytime 06-17']:.0%} (daytime)")
            v2.markdown('**How well the other cameras predict one camera (median R², days held out)**')
            v2.altair_chart(alt.Chart(scv).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60)).encode(
                x=alt.X('patterns_used:O', title='citywide patterns used'), y=alt.Y('median_r2:Q', title='median R²', scale=alt.Scale(domain=[0, 1])),
                color=alt.Color('scope:N', scale=alt.Scale(range=SERIES[:2]), legend=alt.Legend(title=None, orient='top')),
                tooltip=['scope', 'patterns_used', alt.Tooltip('median_r2:Q', format='.2f')]).properties(height=190), width='stretch')
            odd = vsn.merge(cams[['camera_id', 'location_en']], on='camera_id', how='left').nsmallest(6, 'r2_3_patterns_daytime')
            odd['name'] = odd.camera_id + ' · ' + odd.location_en.map(short_loc)
            v2.markdown('**Cameras least like the citywide rhythm (daytime, 3 patterns)**')
            v2.altair_chart(alt.Chart(odd).mark_bar(color=SERIES[1], cornerRadiusEnd=3).encode(
                y=alt.Y('name:N', sort='x', title=None, axis=alt.Axis(labelOverlap=False, labelLimit=170)), x=alt.X('r2_3_patterns_daytime:Q', title='R² (lower = more different)'),
                tooltip=['location_en', alt.Tooltip('r2_3_patterns_daytime:Q', format='.2f', title='R²')]).properties(height=170), width='stretch')
            st.caption('Most of the cross-camera similarity is the day/night shape; in daytime a typical camera is only about 40% predictable from the others. '
                       'The least predictable cameras include leisure destinations (Chatuchak Park, Siam, Aoo Tong Nok), the same ones that are busier on weekends.')

        if 'citywide_day_hour' in an and len(an['citywide_day_hour']):
            fcw, fref, fk = an['citywide_day_hour'], an['friday_vs_reference'], an['friday_by_kind']
            st.subheader('Friday 28 Aug: the afternoon surge is not the rain')
            st.caption('Citywide traffic index (daytime cameras) by hour. Friday starts climbing at 15:00 (0.76 at 15 h and 0.84 at 16 h, vs at most 0.73 on any other weekday) '
                       'and peaks higher at 17 h (0.87 vs 0.69–0.79). Mon 31 Aug was just as wet and did not.')
            g1, g2 = st.columns([1.2, 1])
            sub = fcw[fcw.hour.between(11, 19)].copy(); sub['fri'] = sub.day.str.startswith('Fri')
            others = alt.Chart(sub[~sub.fri]).mark_line(strokeWidth=1.3, opacity=0.8).encode(
                x=alt.X('hour:Q', title='hour of day', scale=alt.Scale(domain=[11, 19])), y=alt.Y('index:Q', title='citywide index', scale=alt.Scale(zero=False)),
                color=alt.Color('day:N', scale=alt.Scale(range=['#4c78a8', '#72b7b2', '#54a24b', '#b279a2', '#9d755d', '#9aa0a6']),
                                legend=alt.Legend(title=None, orient='top', columns=3)),
                tooltip=['day', 'hour', alt.Tooltip('index:Q', format='.2f'), alt.Tooltip('rain_share:Q', format='.0%', title='cameras raining')])
            fri = alt.Chart(sub[sub.fri]).mark_line(strokeWidth=4, color=SERIES[1]).encode(
                x='hour:Q', y='index:Q', tooltip=['day', 'hour', alt.Tooltip('index:Q', format='.2f'), alt.Tooltip('rain_share:Q', format='.0%', title='cameras raining')])
            g1.altair_chart((others + fri).properties(height=300), width='stretch')
            g1.caption('Orange, thick = Fri 28 Aug.')
            if len(fref):
                wet = fref[fref.reference.str.startswith('wet')]
                if len(wet):
                    w = wet.iloc[0]
                    g2.metric('Fri 14–16 h vs similarly wet weekday afternoons', f'{w.friday_vs_reference:+.0%}',
                              help=f'{w.reference_days}; per-camera ratio, 95% CI {w.ci_low:+.0%} to {w.ci_high:+.0%}, higher at {w.share_cameras_higher:.0%} of {int(w.cameras)} cameras')
                    g2.caption(f'95% CI {w.ci_low:+.0%} to {w.ci_high:+.0%} · higher at {w.share_cameras_higher:.0%} of {int(w.cameras)} cameras · compared with {w.reference_days}')
            if len(fk):
                kk = fk[fk.day == 'Fri 28 Aug'].copy(); kk['block'] = kk.block.astype(str)
                khx = {'busier on weekends': '#eb6834', 'in between': '#c9c8c2', 'commuter corridor': '#2a78d6'}
                g2.markdown('**Friday vs the same camera on Mon–Thu, by road type**')
                g2.altair_chart(alt.layer(
                    alt.Chart(kk).mark_bar(cornerRadiusEnd=2).encode(
                        x=alt.X('block:N', title='time of day (h)', axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset('kind:N'),
                        y=alt.Y('ratio_to_mon_thu:Q', title='× the Mon–Thu level', scale=alt.Scale(domain=[0.8, 1.5])), y2=alt.datum(1),
                        color=alt.Color('kind:N', scale=alt.Scale(domain=list(khx), range=list(khx.values())), legend=alt.Legend(title=None, orient='top', columns=1)),
                        tooltip=['kind', 'block', alt.Tooltip('ratio_to_mon_thu:Q', format='.2f', title='× Mon–Thu'), 'cameras']),
                    alt.Chart(pd.DataFrame({'y': [1]})).mark_rule(color='gray', strokeDash=[4, 3]).encode(y='y:Q')).properties(height=260), width='stretch')
                g2.caption('Bars start at 1.0 (= a normal Mon–Thu level); above = busier than usual.')
            st.caption('Every road type rises (leisure destinations most, +40% at 14–16 h, more than they do on a Saturday). One Friday only, so this separates the day from the weather, '
                       'not "Fridays" from "this particular day". The Khlong Thom fire started after the data ends, so it cannot explain a surge that builds from 15:00.')

        st.subheader('Unusual hours')
        st.caption('Each weekday camera-hour vs the same camera at the same hour on the other weekdays (robust z = (PCU − median) / (1.4826 × MAD)); '
                   '|z| ≥ 3.5 is flagged. Weekends are not checked (only 2 days). Open a flagged hour in the Camera tab to see the snapshots.')
        u1, u2, u3 = st.columns(3)
        u1.metric('Flagged camera-hours', len(anom))
        u2.metric('Busier than usual', int((anom.robust_z > 0).sum()))
        u3.metric('Quieter than usual', int((anom.robust_z < 0).sum()))
        show = anom.assign(when=pd.to_datetime(anom.ts_hour).dt.strftime('%a %d %H:00')).merge(
            cams[['camera_id', 'location_en']], on='camera_id', how='left')
        show['location'] = show.location_en.fillna('camera ' + show.camera_id)
        show['day'] = pd.to_datetime(show.ts_hour).dt.strftime('%a %d'); show['hour_of_day'] = pd.to_datetime(show.ts_hour).dt.hour
        dcol = alt.Color('direction:N', scale=alt.Scale(domain=['busier than usual', 'quieter than usual'], range=[SERIES[1], SERIES[0]]),
                         legend=alt.Legend(title=None, orient='top'))
        dm = show.groupby(['day', 'hour_of_day', 'direction']).size().rename('cameras').reset_index()
        day_order = sorted(show.day.unique(), key=lambda s: s[-2:])
        w1, w2 = st.columns([1.2, 1])
        w1.markdown('**When the unusual hours happen** (dot size = number of cameras flagged in that hour)')
        w1.altair_chart(alt.Chart(dm).mark_circle(opacity=0.85).encode(
            x=alt.X('hour_of_day:O', title='hour of day'), y=alt.Y('day:N', sort=day_order, title=None), color=dcol,
            size=alt.Size('cameras:Q', scale=alt.Scale(range=[40, 700]), legend=None),
            tooltip=['day', 'hour_of_day', 'direction', 'cameras']).properties(height=230), width='stretch')
        big = show.reindex(show.robust_z.abs().sort_values(ascending=False).index).head(10).assign(name=lambda d: d.when + ' · ' + d.camera_id + ' ' + d.location.map(lambda s: short_loc(s, 20)))
        w2.markdown('**The 10 most extreme camera-hours**')
        w2.altair_chart(alt.Chart(big).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y('name:N', sort=alt.EncodingSortField('robust_z', order='descending'), title=None, axis=alt.Axis(labelOverlap=False, labelLimit=230)),
            x=alt.X('robust_z:Q', title='robust z (how unusual)'), color=dcol.legend(None),
            tooltip=['when', 'location', 'direction', alt.Tooltip('robust_z:Q', format='.1f'), alt.Tooltip('mean_pcu:Q', format='.1f', title='PCU'),
                     alt.Tooltip('baseline:Q', format='.1f', title='usual PCU'), alt.Tooltip('precipitation:Q', title='rain mm'), 'district_en']).properties(height=290), width='stretch')
        with st.expander('All flagged camera-hours (raw list, for looking one up)'):
            st.dataframe(show[['when', 'camera_id', 'location', 'direction', 'robust_z', 'mean_pcu', 'baseline', 'n_images', 'precipitation', 'district_en']]
                         .rename(columns={'mean_pcu': 'PCU', 'baseline': 'usual PCU', 'precipitation': 'rain mm'}), hide_index=True, width='stretch')

# ---------------- Insights (the findings we present) ----------------
with tab_ins:
    need = ['vehicle_mix_summary', 'weekday_index_variants', 'leisure_context', 'scraped_lunch_camera', 'scraped_hypotheses', 'scraped_checks', 'scraped_weather_value', 'scraped_predictability']
    if an is None or not all(n in an for n in need):
        st.info('Run `python -m cctv.analysis` to build the insights.')
    else:
        ext_dir = config.SILVER / 'external'

        def n_rows(*fns):
            try:
                return sum(len(pd.read_parquet(ext_dir / fn)) for fn in fns)
            except Exception:
                return None
        src = [('Camera images analysed', len(counts_all)), ('Weather rows · Open-Meteo', n_rows('weather_hourly.parquet')), ('Air-quality rows · CAMS model', n_rows('air_quality_hourly.parquet')),
               ('OSM road + place records', n_rows('camera_roads.parquet', 'camera_pois.parquet')), ('Districts · Wikipedia', n_rows('bangkok_districts.parquet'))]
        for col, (lab, n_) in zip(st.columns(5), src):
            col.metric(lab, f'{n_:,}' if n_ else '–')
        st.caption('Four findings we stand behind, each naming the scraped data it uses. Every one compares a camera with itself (weekend vs weekday, one hour vs another), so a detector that misses '
                   'a constant share of vehicles cancels out. The detector is weak at strict box overlap (mAP@50 0.21–0.26) but its per-image counts correlate 0.85 with hand counts. '
                   'One week of data (5 weekdays, 2 weekend days).')

        # ---- 1. vehicle mix ----
        vm, vc, vd, vdr = an['vehicle_mix_summary'], an['vehicle_mix_camera'], an['vehicle_mix_daily'], an['vehicle_mix_drivers']
        st.subheader('1 · Weekdays are a motorcycle city; weekends are a car city')
        st.caption('Scraped data used: Open-Meteo rain (dry-hours check) · OpenStreetMap lanes and offices within 300 m.')
        scen = st.radio('Weekend ÷ weekday traffic, 09–17 h, same camera', ['all weather', 'dry hours only', 'Saturday only', 'Sunday only'], horizontal=True, key='vm_scenario')
        order_g = ['cars / vans / pickups', 'motorcycles', 'buses / trucks']
        gcol = dict(zip(order_g, SERIES[:3]))
        a1, a2 = st.columns(2)
        sel = vm[(vm.scenario == scen) & vm.group.isin(order_g)]
        bars = alt.Chart(sel).encode(x=alt.X('group:N', sort=order_g, title=None, axis=alt.Axis(labelAngle=0)))
        a1.altair_chart(alt.layer(
            bars.mark_bar(cornerRadiusEnd=3, size=70).encode(
                y=alt.Y('weekend_over_weekday:Q', title='weekend ÷ weekday', scale=alt.Scale(domain=[0, 1.2])),
                color=alt.Color('group:N', scale=alt.Scale(domain=order_g, range=[gcol[g] for g in order_g]), legend=None),
                tooltip=['group', alt.Tooltip('weekend_over_weekday:Q', format='.2f', title='weekend ÷ weekday'), alt.Tooltip('ci_low:Q', format='.2f', title='90% low'),
                         alt.Tooltip('ci_high:Q', format='.2f', title='90% high'), 'cameras']),
            bars.mark_rule(strokeWidth=2).encode(y='ci_low:Q', y2='ci_high:Q'),
            alt.Chart(pd.DataFrame({'y': [1]})).mark_rule(color='gray', strokeDash=[4, 3]).encode(y='y:Q')).properties(height=300), width='stretch')
        a1.caption('Median over 100 cameras, whisker = 90% interval. Dashed line = as busy as a weekday. Cars hold up; motorcycles and trucks do not.')
        vc2 = vc.dropna(subset=['car_ratio', 'moto_ratio']).merge(cams[['camera_id', 'location_en']], on='camera_id', how='left')
        vc2['label'] = vc2.location_en.fillna('camera ' + vc2.camera_id)
        dots = alt.Chart(vc2).mark_circle(size=55, opacity=0.65, color=SERIES[1]).encode(
            x=alt.X('car_ratio:Q', title='cars: weekend ÷ weekday', scale=alt.Scale(domain=[0.3, 1.8])),
            y=alt.Y('moto_ratio:Q', title='motorcycles: weekend ÷ weekday', scale=alt.Scale(domain=[0.3, 1.8])),
            tooltip=['label', alt.Tooltip('car_ratio:Q', format='.2f'), alt.Tooltip('moto_ratio:Q', format='.2f')])
        diag = alt.Chart(pd.DataFrame({'a': [0.3, 1.8], 'b': [0.3, 1.8]})).mark_line(color='gray', strokeDash=[4, 3]).encode(x='a:Q', y='b:Q')
        a2.altair_chart((dots + diag).properties(height=300), width='stretch')
        a2.caption(f'Each dot is a camera. Below the dashed line = motorcycles fell more than cars: **{(vc2.moto_ratio < vc2.car_ratio).mean():.0%}** of cameras.')
        b1, b2 = st.columns(2)
        vd = vd.assign(group=np.where(vd.weekend, 'weekend', np.where(vd.date == '2026-08-28', 'Friday', 'weekday')))
        b1.markdown('**Motorcycle share of vehicles in view**')
        b1.altair_chart(alt.Chart(vd).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X('day:N', sort=list(vd.day), title=None, axis=alt.Axis(labelAngle=-40, labelOverlap=False, labelFontSize=10)), y=alt.Y('motorcycle_share:Q', title='share', axis=alt.Axis(format='%'), scale=alt.Scale(domain=[0, 0.35])),
            color=alt.Color('group:N', scale=alt.Scale(domain=['weekday', 'Friday', 'weekend'], range=[SERIES[0], '#9aa0a6', SERIES[1]]), legend=alt.Legend(title=None, orient='top')),
            tooltip=['day', alt.Tooltip('motorcycle_share:Q', format='.1%')]).properties(height=240), width='stretch')
        lan = vc.dropna(subset=['lanes', 'moto_ratio']).assign(lane_group=lambda d: pd.cut(d.lanes, [0, 2, 3, 4, 20], labels=['1–2', '3', '4', '5+']))
        lg = lan.groupby('lane_group', observed=True).agg(moto=('moto_ratio', 'median'), cameras=('moto_ratio', 'size')).reset_index()
        b2.markdown('**Motorcycles by road width (OSM lanes)**')
        b2.altair_chart(alt.Chart(lg).mark_bar(color=SERIES[1], cornerRadiusEnd=3).encode(
            x=alt.X('lane_group:N', title='lanes', sort=['1–2', '3', '4', '5+'], axis=alt.Axis(labelAngle=0)), y=alt.Y('moto:Q', title='weekend ÷ weekday', scale=alt.Scale(domain=[0, 1])),
            tooltip=['lane_group', alt.Tooltip('moto:Q', format='.2f'), 'cameras']).properties(height=240), width='stretch')
        dr = vdr.set_index('term')
        ln, of = dr.loc['lanes (per extra lane)'], dr.loc['offices within 300 m (log)']
        st.caption(f'Weekend motorcycle traffic drops on every road class (median 0.66–0.79) and in dry hours too (0.76), so it is not the weather. '
                   f'The scraped OSM data adds a little: wider roads lose more motorcycles (p = {ln.p_value:.3f}) and so do blocks with more offices (p = {of.p_value:.2f}, weak); '
                   f'retail and food counts add nothing. The detector finds few motorcycles at strict overlap, but it misses the same share on both day types and denser weekday traffic hides more, '
                   f'so the true gap is if anything larger. One weekend only.')

        # ---- 2. evening peak ----
        st.subheader('2 · The weekday evening peak at 17:00 is real but modest; the morning has no peak')
        st.caption('Scraped data used: Open-Meteo rain at 17:00 · OpenStreetMap lanes, shops, food places and district population (they do not explain who peaks in the evening).')
        wv, ed = an['weekday_index_variants'], an['evening_peak_days']
        vcolor = {'all weekdays': SERIES[0], 'without Fri 28 Aug': SERIES[2], 'weekend (Sat + Sun)': '#9aa0a6'}
        e1, e2 = st.columns([1.3, 1])
        wl = wv[wv.hour.between(6, 20) & wv.variant.isin(vcolor)]
        e1.altair_chart(alt.layer(
            alt.Chart(wl).mark_line(strokeWidth=2.4, point=alt.OverlayMarkDef(size=40)).encode(
                x=alt.X('hour:Q', title='hour of day', scale=alt.Scale(domain=[6, 20])), y=alt.Y('index:Q', title='traffic index', scale=alt.Scale(zero=False)),
                color=alt.Color('variant:N', scale=alt.Scale(domain=list(vcolor), range=list(vcolor.values())), legend=alt.Legend(title=None, orient='top', columns=2)),
                strokeDash=alt.StrokeDash('variant:N', scale=alt.Scale(domain=list(vcolor), range=[[1, 0], [6, 3], [1, 0]]), legend=None),
                tooltip=['variant', 'hour', alt.Tooltip('index:Q', format='.3f')]),
            alt.Chart(pd.DataFrame({'h': [17]})).mark_rule(color='gray', strokeDash=[4, 3]).encode(x='h:Q')).properties(height=320), width='stretch')
        e1.caption('The peak stays at 17:00 whether Friday is in or out. Weekends peak around noon.')
        ed = ed.assign(raining=np.where(ed.rain_share_17h >= 0.5, 'raining at 17:00', 'dry at 17:00'), label='peak ' + ed.peak_hour_15_20.astype(str) + ':00')
        eb = alt.Chart(ed).encode(x=alt.X('day:N', sort=list(ed.day), title=None, axis=alt.Axis(labelAngle=0)))
        e2.markdown('**Index at 17:00 each weekday**')
        e2.altair_chart(alt.layer(
            eb.mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y('index_17:Q', title='traffic index at 17:00', scale=alt.Scale(domain=[0, 1])),
                color=alt.Color('raining:N', scale=alt.Scale(domain=['dry at 17:00', 'raining at 17:00'], range=[SERIES[3], SERIES[0]]), legend=alt.Legend(title=None, orient='top')),
                tooltip=['day', alt.Tooltip('index_17:Q', format='.2f'), alt.Tooltip('index_16:Q', format='.2f', title='index at 16:00'), 'label']),
            eb.mark_text(dy=-8, fontSize=11, color='gray').encode(y='index_17:Q', text='label:N')).properties(height=320), width='stretch')
        g17 = lambda v, hr: float(wv[(wv.variant == v) & (wv.hour == hr)]['index'].iloc[0])
        mid = lambda v: float(wv[(wv.variant == v) & wv.hour.between(11, 14)]['index'].mean())
        st.caption(f'At 17:00 the index is {g17("all weekdays", 17):.2f} ({g17("without Fri 28 Aug", 17):.2f} without Friday), '
                   f'**{g17("all weekdays", 17) / mid("all weekdays") - 1:+.0%}** ({g17("without Fri 28 Aug", 17) / mid("without Fri 28 Aug") - 1:+.0%}) above the midday plateau: a bump, not a spike. '
                   f'It is the peak on {int((ed.peak_hour_15_20 == 17).sum())} of {len(ed)} weekdays and on rainy and dry afternoons alike. The morning is flat from 07:00 to 11:00 '
                   f'(index 0.64–0.68), so there is no clean morning peak. Scraped road, POI and district attributes do **not** separate the evening-peak cameras from the rest (all p > 0.05): '
                   f'we can say when, not why.')

        # ---- 3. commuter vs leisure ----
        st.subheader('3 · Commuter corridors vs leisure destinations')
        st.caption('Scraped data used: OpenStreetMap shops, food places and lanes.')
        render_commuter_leisure()
        lc = an['leisure_context']; vcl = vc.dropna(subset=['weekend_ratio'])
        d1, d2 = st.columns(2)
        lanes_g = vcl.dropna(subset=['lanes']).assign(lane_group=lambda d: pd.cut(d.lanes, [0, 2, 3, 4, 20], labels=['1–2', '3', '4', '5+']))
        lgp = lanes_g.groupby('lane_group', observed=True).agg(ratio=('weekend_ratio', 'median'), cameras=('weekend_ratio', 'size')).reset_index()
        d1.markdown('**Wider roads lose more on weekends (OSM lanes)**')
        d1.altair_chart(alt.layer(
            alt.Chart(lgp).mark_bar(color=SERIES[0], cornerRadiusEnd=3).encode(
                x=alt.X('lane_group:N', title='lanes', sort=['1–2', '3', '4', '5+'], axis=alt.Axis(labelAngle=0)), y=alt.Y('ratio:Q', title='weekend ÷ weekday (PCU)', scale=alt.Scale(domain=[0, 1.1])),
                tooltip=['lane_group', alt.Tooltip('ratio:Q', format='.2f'), 'cameras']),
            alt.Chart(pd.DataFrame({'y': [1]})).mark_rule(color='gray', strokeDash=[4, 3]).encode(y='y:Q')).properties(height=260), width='stretch')
        poi = vcl.assign(kind=vcl.kind.fillna('in between')).groupby('kind')[['retail', 'food']].median().reset_index().melt('kind', var_name='place type', value_name='median count')
        poi['n'] = poi.kind.map(vcl.kind.fillna('in between').value_counts())
        d2.markdown('**Shops and food places within 300 m (OSM), by camera type**')
        kinds = ['busier on weekends', 'in between', 'commuter corridor']
        d2.altair_chart(alt.Chart(poi).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X('kind:N', sort=kinds, title=None, axis=alt.Axis(labelAngle=0, labelLimit=120)), xOffset='place type:N', y=alt.Y('median count:Q', title='median places nearby'),
            color=alt.Color('place type:N', scale=alt.Scale(domain=['retail', 'food'], range=[SERIES[1], SERIES[2]]), legend=alt.Legend(title=None, orient='top')),
            tooltip=['kind', 'place type', 'median count', 'n']).properties(height=260), width='stretch')
        lrow = lc[(lc.group == 'busier on weekends') & (lc.variable == 'food')].iloc[0]; lan_row = lc[lc.variable == 'lanes'].iloc[0]
        st.caption(f'The scraped POIs hint that leisure cameras sit in shop- and food-dense blocks (food: median {lrow.group_median:.0f} vs {lrow.rest_median:.0f}, p = {lrow.p_value:.2f}, not significant). '
                   f'Road width is the clearer marker: Spearman {lan_row.spearman_with_weekend_ratio:+.2f} between lanes and the weekend ratio (p = {lan_row.spearman_p:.3f}, {int(lan_row.n_with_data)} cameras with lane data; '
                   f'only 3 of the 6 corridors have OSM lanes). With one weekend, name only the strongest cameras (Aoo Tong Nok, Chatuchak Park, Siam) and treat the rest as hints.')

        # ---- 4. lunch bump (scraped-only finding) ----
        st.subheader('4 · Blocks with more food places have a lunch-hour bump')
        st.caption('Scraped data used: OpenStreetMap food places within 300 m. This one comes from the scraped data alone.')
        hyp, lcam, chk, wvs, prd = an['scraped_hypotheses'], an['scraped_lunch_camera'], an['scraped_checks'], an['scraped_weather_value'], an['scraped_predictability']
        c1, c2 = st.columns(2)
        terc = lcam.groupby('food_group', observed=True).agg(lunch=('lunch_ratio', 'mean'), cameras=('lunch_ratio', 'size')).reset_index()
        tord = ['fewest food places', 'middle', 'most food places']
        c1.markdown('**Weekday lunch ratio by number of food places within 300 m**')
        c1.altair_chart(alt.layer(
            alt.Chart(terc).mark_bar(color=SERIES[2], cornerRadiusEnd=3, size=60).encode(
                x=alt.X('food_group:N', sort=tord, title=None, axis=alt.Axis(labelAngle=0, labelLimit=140)), y=alt.Y('lunch:Q', title='12–13 h ÷ 10–11 h & 14–15 h', scale=alt.Scale(domain=[0.9, 1.1])), y2=alt.datum(1),
                tooltip=['food_group', alt.Tooltip('lunch:Q', format='.3f'), 'cameras']),
            alt.Chart(pd.DataFrame({'y': [1]})).mark_rule(color='gray', strokeDash=[4, 3]).encode(y='y:Q')).properties(height=280), width='stretch')
        dots4 = alt.Chart(lcam.assign(log_food=np.log1p(lcam.food))).mark_circle(size=55, opacity=0.6, color=SERIES[2]).encode(
            x=alt.X('log_food:Q', title='food places within 300 m (log scale)', axis=alt.Axis(labelExpr="round(exp(datum.value)-1)")), y=alt.Y('lunch_ratio:Q', title='lunch ratio', scale=alt.Scale(zero=False)),
            tooltip=['camera_id', 'food', alt.Tooltip('lunch_ratio:Q', format='.2f')])
        c2.markdown('**Each dot is a camera**')
        c2.altair_chart((dots4 + dots4.transform_regression('log_food', 'lunch_ratio').mark_line(color=SERIES[1], strokeWidth=3)).properties(height=280), width='stretch')
        h1 = hyp.iloc[0]; cc = chk.set_index('check').value; pl = chk[chk.check.str.startswith('placebo')]
        st.caption(f'Spearman {h1.spearman:+.2f} between food places and the lunch ratio (p = {h1.p_value:.3f}; {h1.p_holm:.3f} after correcting for the three hypotheses we fixed in advance; the other two, '
                   f'offices → sharper morning and retail → stronger weekend afternoon, found nothing). Caveats: with retail, offices, lodging and road class controlled the food effect is p = {cc["p-value of that coefficient"]:.2f}, '
                   f'so it is "dense commercial blocks", not food specifically; and a placebo window at 15–16 h is also associated ({pl.value.min():+.2f}), so we cannot say the effect is specific to lunch.')
        w_ = wvs[(wvs.scope == 'weekdays without Friday') & (wvs.feature_set == 'rain (yes / no)')].iloc[0]
        st.caption(f'**What the scraped data could not do:** rain is real but explains only {w_.in_sample_r2_pct:.1f}% of the variation left after the usual-day baseline, and weather or air quality do not improve '
                   f'predictions for an unseen day. All the scraped place and road attributes together predict how a camera behaves with out-of-fold R² between {prd.out_of_fold_r2.min():+.2f} and {prd.out_of_fold_r2.max():+.2f} '
                   '(about zero). They were needed to rule explanations out and to test the weekday-weekend map, not to forecast. Details: `reports/analysis.md`, section D9.')

# ---------------- Data & model ----------------
with tab_qc:
    q1, q2, q3, q4 = st.columns(4)
    q1.metric('Images collected', f'{len(qc):,}')
    q2.metric('Usable after QC', f'{qc.usable.mean():.1%}')
    q3.metric('Placeholder / frozen frames', f'{int(qc.placeholder.sum() + qc.frozen.sum()):,}')
    q4.metric('Camera-hours with < 3 snapshots', f'{int(h_all.low_coverage.sum()):,}')
    if (config.REPORTS / 'qc' / 'availability_heatmap.png').exists():
        st.image(str(config.REPORTS / 'qc' / 'availability_heatmap.png'), caption='Image availability per camera and time (QC)')
    for name in ['student', 'teacher']:
        p = config.REPORTS / 'eval' / f'{name}.md'
        if p.exists():
            with st.expander(f'Model evaluation on 100 hand-labelled images: {name}', expanded=name == 'student'):
                st.markdown(p.read_text(encoding='utf-8'))
    with st.expander('Camera-hour table (download)'):
        st.dataframe(h, width='stretch')
        st.download_button('Download CSV', h.to_csv(index=False).encode(), 'camera_hour.csv', 'text/csv')
