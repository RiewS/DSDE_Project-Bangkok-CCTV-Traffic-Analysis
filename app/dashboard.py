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
from scipy import stats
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
              'scraped_weather_value', 'scraped_hypotheses', 'scraped_lunch_camera', 'scraped_predictability', 'scraped_checks',
              'rain_robust', 'rain_dose', 'rain_visibility', 'rain_roads', 'truck_hourly', 'truck_ramp', 'truck_roads', 'story_rhythm', 'story_rush', 'story_peak_hours', 'story_reliability', 'story_targets', 'story_zones', 'story_guide', 'story_guide_traffic', 'story_guide_summary', 'story_context_test', 'story_aq_stations', 'office_motorcycle_camera', 'office_motorcycle_bins', 'office_motorcycle_stats', 'context_prereg']:   # added later: optional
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
    kcol = {'busier on weekends': [201, 133, 0], 'in between': [139, 145, 154], 'commuter corridor': [144, 133, 233]}
    cx['color'] = cx.kind.map(kcol); cx['label'] = cx.location_en.fillna('camera ' + cx.camera_id); cx['ratio'] = cx.weekend_ratio.round(2)
    l1, l2 = st.columns([1.3, 1])
    l1.pydeck_chart(pdk.Deck(
        layers=[pdk.Layer('ScatterplotLayer', cx, get_position='[longitude, latitude]', get_fill_color='color', get_radius=260, radius_min_pixels=6,
                          radius_max_pixels=16, stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=2, pickable=True)],
        initial_view_state=pdk.ViewState(latitude=cx.latitude.mean(), longitude=cx.longitude.mean(), zoom=10.3),
        tooltip={'text': '{label}\n{district_en}\nweekend ÷ weekday: {ratio}\n{kind}'}, map_style=None))
    l1.caption('Yellow = busier at weekends (ratio ≥ 1.0) · violet = commuter corridor (< 0.7) · grey = in between. Hover a dot for its name.')
    khex = {'busier on weekends': '#c98500', 'in between': '#8b919a', 'commuter corridor': '#9085e9'}
    rank = pd.concat([cx.nlargest(8, 'weekend_ratio'), cx.nsmallest(8, 'weekend_ratio')]).drop_duplicates('camera_id')
    rank['name'] = rank.camera_id + ' · ' + rank.label.map(short_loc)
    l2.markdown('**The 8 most weekend-like and 8 most commuter-only cameras**')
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

        # ---------- design tokens: one meaning per colour across the whole tab ----------
        DAY = {'Weekday': '#9085e9', 'Weekend': '#c98500'}                                   # day type = violet / yellow (validated on the dark surface)
        VEH = {'cars / vans / pickups': SERIES[0], 'motorcycles': SERIES[1], 'buses / trucks': SERIES[2]}   # vehicle type = same colours as the Overview tab
        HOT, WALK, GREYC = '#d55181', '#199e70', '#6b7280'                                    # chapter-5 emphasis hues (each used alone against grey)
        INK, SOFT = '#e6e8eb', '#9aa0a6'
        st.markdown("""<style>
        .act{font-size:.8rem;letter-spacing:.14em;text-transform:uppercase;color:#c3c6cc;margin:3.4rem 0 .2rem;padding-top:.8rem;border-top:1px solid #3a3f48}
        .kicker{font-size:.76rem;letter-spacing:.1em;text-transform:uppercase;color:#9aa0a6;margin:2.6rem 0 -.5rem}
        .sowhat{font-size:1.1rem;line-height:1.6;margin:.1rem 0 1rem}
        .limit{font-size:.92rem;line-height:1.5;color:#b4b9c1;border-left:3px solid #596070;padding:.2rem .9rem;margin:.8rem 0 .4rem}
        .bridge{font-size:1rem;font-style:italic;color:#c3c6cc;margin:1.4rem 0 .2rem}
        .use{font-size:.98rem;line-height:1.55;border-left:3px solid #c98500;padding:.3rem .9rem;margin:.6rem 0 .8rem;background:rgba(201,133,0,.06)}
        .ctitle{font-weight:600;margin:.2rem 0 .1rem}.csub{font-size:.85rem;color:#9aa0a6;margin-bottom:.3rem}
        .card{border:1px solid #3a3f48;border-radius:8px;padding:.7rem .9rem;margin-bottom:.8rem;font-size:.92rem;line-height:1.5}
        .card b.t{font-size:1rem}
        </style>""", unsafe_allow_html=True)

        CH = [dict(act='Who is on the road, when and where', title='Motorcycles, Bus and Trucks drops on weekend', lvl=3, why='9 cameras in 10, dry hours too, both weekend days'),
              dict(title='Motorcycles stay home at weekends where offices are', lvl=2, why='repeats on Saturday and Sunday; offices come from volunteer-mapped OSM'),
              dict(title='Work roads empty out at weekends; leisure spots fill up', lvl=2, why='the city-wide drop is solid; single cameras repeat only moderately'),
              dict(act='What to do with it', title='Campaign timing: motorcyclists on weekday work roads, crowds at weekend leisure spots', lvl=0, why='uses chapters 1–3'),
              dict(title='Crowded roads next to rail, and where walking meets cleaner air', lvl=0, why='traffic + OSM rail, walkways and places + Air4Thai station PM2.5'),
              dict(title='A weekend guide that says when to go and how, not only where', lvl=0, why='weekend car traffic by hour + OSM rail + Wikidata / OSM places'),
              dict(act='The daily rhythm', title='The rush hour is a motorcycle rush', lvl=3, why='morning rush at 8 cameras in 10, on every weekday'),
              dict(title='The cameras can see a weekday truck curfew', lvl=2, why='clear on all 5 weekdays, absent at weekends; the rule\'s hours are unverified')]
        dots = lambda s: '●' * s + '○' * (3 - s)
        day_scale = alt.Scale(domain=list(DAY), range=list(DAY.values()))

        def chapter(n, sowhat, sources):
            c = CH[n - 1]
            if c.get('act'):
                st.markdown(f'<div class="act">{c["act"]}</div>', unsafe_allow_html=True)
            tag = f'evidence {dots(c["lvl"])}' if c['lvl'] else 'what to do with it · ' + c['why']
            st.markdown(f'<div class="kicker">Chapter {n} of {len(CH)} &nbsp;·&nbsp; {tag}</div>', unsafe_allow_html=True)
            st.subheader(c['title'])
            st.markdown(f'<div class="sowhat">{sowhat}</div>', unsafe_allow_html=True)
            st.caption(f'Data used: {sources}')

        def limit(text):
            st.markdown(f'<div class="limit"><b>Watch out:</b> {text}</div>', unsafe_allow_html=True)

        def use(text):
            st.markdown(f'<div class="use"><b>Use it:</b> {text}</div>', unsafe_allow_html=True)

        def bridge(text):
            st.markdown(f'<div class="bridge">→ {text}</div>', unsafe_allow_html=True)

        def ctitle(title, sub=None, where=st):
            where.markdown(f'<div class="ctitle">{title}</div>' + (f'<div class="csub">{sub}</div>' if sub else ''), unsafe_allow_html=True)

        def ref(y=None, x=None):
            if y is not None:
                return alt.Chart(pd.DataFrame({'y': [y]})).mark_rule(color='#6b7280', strokeWidth=1, strokeDash=[3, 3]).encode(y='y:Q')
            return alt.Chart(pd.DataFrame({'x': [x]})).mark_rule(color='#6b7280', strokeWidth=1, strokeDash=[3, 3]).encode(x='x:Q')

        def dumbbell(d, a, b, xtitle, fmt='.1f'):
            """ranked weekday-vs-weekend dumbbell; d already sorted and named ('name'), a = weekday column, b = weekend column"""
            order = list(d.name)
            long = d.melt(id_vars=['name'], value_vars=[a, b], var_name='days', value_name='v').assign(days=lambda x: x.days.map({a: 'Weekday', b: 'Weekend'}))
            lab = d.assign(xm=lambda x: x[[a, b]].max(axis=1), lab=lambda x: (x[b] / x[a] - 1).map(lambda v: f'{v:+.0%}'))
            y = alt.Y('name:N', sort=order, title=None, axis=alt.Axis(labelLimit=230, ticks=False, domain=False, labelOverlap=False, labelFontSize=11))
            xmax = float(lab.xm.max()) * 1.25
            return alt.layer(
                alt.Chart(d).mark_rule(strokeWidth=2.5, color='#6b7280').encode(y=y, x=alt.X(f'{a}:Q', title=xtitle, scale=alt.Scale(domain=[0, xmax])), x2=f'{b}:Q'),
                alt.Chart(long).mark_circle(size=140, opacity=1).encode(y=y, x='v:Q', color=alt.Color('days:N', scale=day_scale, legend=alt.Legend(title=None, orient='top')),
                                                                        tooltip=['name', 'days', alt.Tooltip('v:Q', format=fmt)]),
                alt.Chart(lab).mark_text(align='left', dx=12, fontSize=12, fontWeight='bold', color=INK).encode(y=y, x='xm:Q', text='lab:N')).properties(height=31 * len(d) + 50)

        def cam_map(df, tooltip, zoom=10.2, where=st, layers_extra=()):
            where.pydeck_chart(pdk.Deck(
                layers=[pdk.Layer('ScatterplotLayer', df, get_position='[longitude, latitude]', get_fill_color='color', get_radius='radius', radius_min_pixels=4,
                                  radius_max_pixels=18, stroked=True, get_line_color=[20, 20, 20], line_width_min_pixels=1, pickable=True), *layers_extra],
                initial_view_state=pdk.ViewState(latitude=13.76, longitude=100.54, zoom=zoom), tooltip={'text': tooltip}, map_style=None))

        hexrgb = lambda hx: [int(hx[i:i + 2], 16) for i in (1, 3, 5)]
        has_story = all(k in an for k in ['story_rhythm', 'story_rush', 'story_targets', 'story_zones', 'story_guide', 'story_reliability', 'story_peak_hours'])

        # ---------- key takeaways: the whole story on one screen ----------
        def _num(f, default='–'):
            try:
                return f()
            except Exception:
                return default
        _vk = h_all[~h_all.low_coverage.astype(bool) & (h_all.date.astype(str) != '2026-08-28') & h_all.hour.between(9, 17)]
        _vm = _vk.groupby(_vk.is_weekend.astype(bool))[['mean_car_like', 'mean_motorcycle']].mean()
        _ob = an.get('office_motorcycle_bins'); _cl = an.get('commuter_leisure')
        _ru = an.get('story_rush'); _gs = an.get('story_guide_summary'); _zn = an.get('story_zones'); _tr = an.get('truck_ramp'); _tg = an.get('story_targets')
        _am = _ru[(_ru.window.str.startswith('morning')) & (_ru.scope == 'Weekday')].iloc[0] if _ru is not None else None
        _tm = _num(lambda: (lambda t: t.moto_wd_peak.sum() / t.moto_we_peak.sum() - 1)(_tg.dropna(subset=['moto_wd_peak', 'moto_we_peak']).nlargest(10, 'moto_wd_peak')))
        KT = [('Who is on the road, when and where', [
                  (_num(lambda: f'{_vm.loc[True, "mean_motorcycle"] / _vm.loc[False, "mean_motorcycle"] - 1:+.0%}'), 'Motorcycles, Bus and Trucks drops on weekend',
                   _num(lambda: f'motorcycles −30% at weekends.'), 1),
                  (_num(lambda: f'{100 * _ob[_ob.office_group == "none"].motorcycles.iloc[0]:.0f}→{100 * _ob[_ob.office_group != "none"].motorcycles.mean():.0f}%'), 'Motorcycles stay home where offices are',
                   'weekend motorcycle level: no office nearby → any office', 2),
                  (_num(lambda: f'{_cl.weekend_ratio.median():.0%}'), 'Work roads empty out; leisure spots fill up',
                   _num(lambda: f'median traffic kept at weekends; {int((_cl.kind == "busier on weekends").sum())} spots get busier'), 3)]),
              ('What to do with it', [
                  (_num(lambda: f'{_tm:+.0%}'), 'Reach riders on weekday rush hours', 'more motorcycles at the 10 busiest work-road spots than at weekends', 4),
                  (_num(lambda: f'{int(_zn.transit_hotspot.sum())} · {int(_zn.walk_zone.sum())}'), 'Train for crowded roads, walk where air is clean',
                   'crowded roads next to rail · walkable spots with cleaner air', 5),
                  (_num(lambda: f'{_gs.cars_change_weekend.median():+.0%}'), 'Weekend guide: go calm, go by train',
                   _num(lambda: f'cars at leisure spots; calm hours have {abs(_gs.calm_vs_busy.median()):.0%} fewer'), 6)]),
              ('The daily rhythm', [
                  (_num(lambda: f'×{_am.motorcycles_vs_midday:.2f}'), 'The rush hour is a motorcycle rush', _num(lambda: f'motorcycles at 07–08 h vs midday; cars ×{_am.cars_vs_midday:.2f}'), 7),
                  (_num(lambda: f'×{np.exp(_tr[(_tr.window.str.startswith("morning")) & (_tr.day_type == "Mon-Fri")].log_change.iloc[0]):.1f}'), 'Cameras can see a weekday truck curfew',
                   'trucks, late vs early morning; none at weekends', 8)])]
        st.markdown("""<style>
        .kt{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px;margin:.4rem 0 .6rem}
        .ktc{border:1px solid #3a3f48;border-radius:10px;padding:.8rem 1rem .5rem;background:rgba(255,255,255,.02)}
        .kth{font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:#9aa0a6;margin-bottom:.5rem}
        .kti{display:flex;gap:.85rem;align-items:baseline;padding:.5rem 0;border-top:1px solid #2d3139}
        .kti:first-of-type{border-top:0}
        .ktn{flex:0 0 5.6rem;font-size:1.55rem;font-weight:700;line-height:1.1;white-space:nowrap}
        .ktt{font-weight:600;font-size:.96rem;line-height:1.3}
        .kts{font-size:.8rem;color:#9aa0a6;line-height:1.35}
        .kte{color:#7d838c;white-space:nowrap}
        </style>""", unsafe_allow_html=True)
        st.markdown('#### Key takeaways')
        html = '<div class="kt">'
        for act, items in KT:
            html += f'<div class="ktc"><div class="kth">{act}</div>'
            for big, title, sub, n in items:
                lvl = CH[n - 1]['lvl']
                html += (f'<div class="kti"><div class="ktn">{big}</div><div><div class="ktt">{title}</div>'
                         f'<div class="kts">{sub} <span class="kte">· #{n}{" " + dots(lvl) if lvl else ""}</span></div></div></div>')
            html += '</div>'
        st.markdown(html + '</div>', unsafe_allow_html=True)
        st.caption('One week (Tue 25 – Mon 31 Aug 2026), 100 cameras · #n = chapter below · ●●● strong, ●●○ moderate; chapters 4–6 are uses of the findings · '
                   'every comparison sets a camera against itself, so a detector that misses a constant share of vehicles cancels out.')

        # =====================================================================================================================
        # 1 · weekdays motorcycles, weekends cars
        # =====================================================================================================================
        vm, vc, vd, vdr = an['vehicle_mix_summary'], an['vehicle_mix_camera'], an['vehicle_mix_daily'], an['vehicle_mix_drivers']
        order_g = ['cars / vans / pickups', 'motorcycles', 'buses / trucks']
        vh = h_all[~h_all.low_coverage.astype(bool) & (h_all.date.astype(str) != '2026-08-28') & h_all.hour.between(7, 18)].assign(days=lambda d: np.where(d.is_weekend.astype(bool), 'Weekend', 'Weekday'))
        vt = vh[vh.hour.between(9, 17)].groupby('days')[['mean_car_like', 'mean_motorcycle', 'mean_heavy']].mean().rename(columns={'mean_car_like': order_g[0], 'mean_motorcycle': order_g[1], 'mean_heavy': order_g[2]})
        chg = {g: vt.loc['Weekend', g] / vt.loc['Weekday', g] - 1 for g in order_g}
        vc2 = vc.dropna(subset=['car_ratio', 'moto_ratio']); share_cams = float((vc2.moto_ratio < vc2.car_ratio).mean())
        chapter(1, f'Compare weekday with a weekend: the number of cars is hardly changes ({chg[order_g[0]]:+.0%}), but motorcycles drop by <b>{abs(chg[order_g[1]]):.0%}</b> '
                   f'and buses and trucks by {abs(chg[order_g[2]]):.0%}.', 'camera counts · Open-Meteo rain (dry-hours check) · OpenStreetMap lanes')
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Motorcycles', f'{chg[order_g[1]]:+.0%}'); m2.metric('Cars/Vans/Pickups', f'{chg[order_g[0]]:+.0%}'); m3.metric('Buses/Trucks', f'{chg[order_g[2]]:+.0%}'); m4.metric('Cameras where fell more', f'{share_cams:.0%}')
        st.caption('Change from weekday to weekend in vehicles in view, 09–17 h, averaged over 100 cameras.')
        g1, g2 = st.columns(2)
        with g1:
            ctitle('Vehicles in view per camera snapshot', '09–17 h; each row is one vehicle type, weekday → weekend')
            dm = pd.DataFrame({'vehicle': order_g, 'Weekday': [vt.loc['Weekday', g] for g in order_g], 'Weekend': [vt.loc['Weekend', g] for g in order_g]})
            xmax = float(dm[['Weekday', 'Weekend']].max().max()); dm['xlab'] = xmax * 1.22; dm['lab'] = [f'{chg[g]:+.0%}' for g in order_g]
            long = dm.melt('vehicle', value_vars=['Weekday', 'Weekend'], var_name='days', value_name='in_view')
            yv = alt.Y('vehicle:N', sort=order_g, title=None, axis=alt.Axis(labelLimit=170, labelFontSize=13, ticks=False, domain=False))
            hi = long[long.in_view == long.groupby('vehicle').in_view.transform('max')]; lo = long[long.in_view != long.groupby('vehicle').in_view.transform('max')]
            g1.altair_chart(alt.layer(
                alt.Chart(dm).mark_rule(strokeWidth=3, color='#6b7280').encode(y=yv, x=alt.X('Weekday:Q', title='vehicles in view', scale=alt.Scale(domain=[0, xmax * 1.32])), x2='Weekend:Q'),
                alt.Chart(long).mark_circle(size=230, opacity=1).encode(y=yv, x='in_view:Q', color=alt.Color('days:N', scale=day_scale, legend=alt.Legend(title=None, orient='top')), tooltip=['vehicle', 'days', alt.Tooltip('in_view:Q', format='.2f')]),
                alt.Chart(hi).mark_text(align='left', dx=14, fontSize=12, color=INK).encode(y=yv, x='in_view:Q', text=alt.Text('in_view:Q', format='.1f')),
                alt.Chart(lo).mark_text(align='right', dx=-14, fontSize=12, color=INK).encode(y=yv, x='in_view:Q', text=alt.Text('in_view:Q', format='.1f')),
                alt.Chart(dm).mark_text(align='left', fontSize=17, fontWeight='bold', color=INK).encode(y=yv, x='xlab:Q', text='lab:N')).properties(height=260), width='stretch')
        with g2:
            ctitle('Motorcycles per 100 cars, through the day', 'the gap is there from morning to evening')
            mo = vh.groupby(['days', 'hour'])[['mean_motorcycle', 'mean_car_like']].sum().reset_index(); mo['per100'] = 100 * mo.mean_motorcycle / mo.mean_car_like
            g2.altair_chart(alt.Chart(mo).mark_line(strokeWidth=2.5).encode(
                x=alt.X('hour:Q', title='hour of day', axis=alt.Axis(tickMinStep=1, format='d')), y=alt.Y('per100:Q', title='motorcycles per 100 cars', scale=alt.Scale(zero=True)),
                color=alt.Color('days:N', scale=day_scale, legend=alt.Legend(title=None, orient='top')), tooltip=['days', 'hour', alt.Tooltip('per100:Q', format='.0f')]).properties(height=260), width='stretch')
        limit('One weekend only. Friday 28 Aug is left out because it was unusually busy. The detector is weak on motorcycles at strict box overlap, but it misses a similar share on both day types, so the real gap is if anything larger.')
        with st.expander('Does it hold up? Four checks'):
            scens = ['all weather', 'dry hours only', 'Saturday only', 'Sunday only']
            vmv = lambda s, g: float(vm[(vm.scenario == s) & (vm.group == g)].weekend_over_weekday.iloc[0])
            ctitle('Share of weekday traffic that is still there at weekends', 'same camera; whisker = 90% range across 100 cameras; 1.0 = as busy as a weekday')
            sel = vm[vm.scenario.isin(scens) & vm.group.isin(order_g)]
            bars = alt.Chart(sel).encode(x=alt.X('scenario:N', sort=scens, title=None, axis=alt.Axis(labelAngle=0, labelLimit=100)), xOffset=alt.XOffset('group:N', sort=order_g))
            st.altair_chart(alt.layer(
                bars.mark_bar(cornerRadiusEnd=3, size=22).encode(y=alt.Y('weekend_over_weekday:Q', title='weekend ÷ weekday', scale=alt.Scale(domain=[0, 1.2])),
                                                                color=alt.Color('group:N', sort=order_g, scale=alt.Scale(domain=order_g, range=list(VEH.values())), legend=alt.Legend(title=None, orient='top')),
                                                                tooltip=['scenario', 'group', alt.Tooltip('weekend_over_weekday:Q', format='.2f'), alt.Tooltip('ci_low:Q', format='.2f'), alt.Tooltip('ci_high:Q', format='.2f'), 'cameras']),
                bars.mark_rule(strokeWidth=1.5, color='#c3c6cc').encode(y='ci_low:Q', y2='ci_high:Q'), ref(y=1)).properties(height=280), width='stretch')
            dr = vdr.set_index('term'); ln = dr.loc['lanes (per extra lane)']
            st.markdown(f'- **Not the weather:** motorcycles keep {vmv("all weather", "motorcycles"):.2f} of their weekday traffic in all weather and {vmv("dry hours only", "motorcycles"):.2f} in dry hours only.\n'
                        f'- **Not one odd day:** {vmv("Saturday only", "motorcycles"):.2f} on Saturday and {vmv("Sunday only", "motorcycles"):.2f} on Sunday, against {vmv("all weather", "cars / vans / pickups"):.2f} for cars.\n'
                        f'- **Not one kind of road:** the drop appears on every road class (median 0.66–0.79); wider roads (OSM lanes) lose more motorcycles (p = {ln.p_value:.3f}).\n'
                        f'- **Not a few cameras:** motorcycles fell more than cars at {share_cams:.0%} of cameras.')
        bridge('So who are the missing weekend motorcyclists? Chapter 2 looks at <i>where</i> they disappear.')

        # =====================================================================================================================
        # 2 · offices
        # =====================================================================================================================
        if 'office_motorcycle_camera' in an:
            oc, ob, os_, pre = an['office_motorcycle_camera'], an['office_motorcycle_bins'], an['office_motorcycle_stats'].set_index('outcome'), an.get('context_prereg')
            b0, b1 = ob[ob.office_group == 'none'].iloc[0], ob[ob.office_group != 'none']
            chapter(2, f'Where no office is mapped nearby, weekend motorcycle traffic is {b0.motorcycles:.0%} of the weekday level. Wherever there is at least one office it falls to about <b>{b1.motorcycles.mean():.0%}</b>. '
                       f'Cars show no such step. The motorcycle is Bangkok\'s commuter vehicle.', 'camera counts · OpenStreetMap offices within 300 m of each camera')
            p1, p2 = st.columns([1.15, 1])
            with p1:
                ctitle('Where weekend motorcycles disappear', 'each dot is a camera; brighter = bigger weekend drop in motorcycles; bigger dot = more offices within 300 m')
                om = oc.merge(cams[['camera_id', 'latitude', 'longitude', 'location_en']], on='camera_id', how='left')
                bins = pd.cut(om.moto_ratio, [0, 0.55, 0.7, 0.85, 9], labels=['drops by half or more', 'drops 30–45%', 'drops 15–30%', 'little change'])
                ramp = {'drops by half or more': '#ff8a4c', 'drops 30–45%': '#d9662f', 'drops 15–30%': '#9a5a3c', 'little change': '#5f6368'}
                om['color'] = bins.astype(str).map(lambda k: hexrgb(ramp.get(k, '#5f6368'))); om['radius'] = 90 + 70 * np.sqrt(om.office)
                om['label'] = om.location_en.map(short_loc); om['pct'] = (100 * (om.moto_ratio - 1)).round(0).astype('Int64').astype(str) + '%'
                cam_map(om, '{label}\nmotorcycles weekend vs weekday: {pct}\noffices within 300 m: {office}', where=p1)
                p1.caption('Colour = weekend change in motorcycles: ' + ' · '.join(f'{k}' for k in ramp) + ' (brightest first).')
            with p2:
                ctitle('Weekend traffic as a share of weekday traffic', 'by number of offices within 300 m; 100% = as busy as a weekday')
                ob_long = ob.melt(['office_group', 'cameras'], value_vars=['motorcycles', 'cars'], var_name='vehicle', value_name='ratio').assign(vehicle=lambda d: d.vehicle.map({'motorcycles': 'motorcycles', 'cars': 'cars / vans / pickups'}))
                ob_long['pct'] = 100 * ob_long.ratio; ob_long['lab'] = np.where(ob_long.vehicle == 'motorcycles', ob_long.pct.round().astype(int).astype(str) + '%', '')
                vb = alt.Chart(ob_long).encode(x=alt.X('office_group:N', sort=['none', '1-2', '3-6', '7 or more'], title='offices within 300 m', axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset('vehicle:N', sort=['cars / vans / pickups', 'motorcycles']))
                p2.altair_chart(alt.layer(
                    vb.mark_bar(cornerRadiusEnd=3, size=22).encode(y=alt.Y('pct:Q', title='weekend as % of weekday', scale=alt.Scale(domain=[0, 115])),
                                                                   color=alt.Color('vehicle:N', sort=['cars / vans / pickups', 'motorcycles'], scale=alt.Scale(domain=['cars / vans / pickups', 'motorcycles'], range=[VEH['cars / vans / pickups'], VEH['motorcycles']]), legend=alt.Legend(title=None, orient='top')),
                                                                   tooltip=['office_group', 'vehicle', alt.Tooltip('pct:Q', format='.0f'), 'cameras']),
                    vb.mark_text(dy=-9, fontSize=13, fontWeight='bold', color=INK).encode(y='pct:Q', text='lab:N'), ref(y=100)).properties(height=330), width='stretch')
                p2.caption('Cameras per group: ' + ' · '.join(f'{r.office_group} = {int(r.cameras)}' for r in ob.itertuples()) + '.')
            limit('It is a step (any office vs none), not a gradient, and OpenStreetMap is volunteer-mapped, so "none" may partly mean "not mapped". It was one of 10 exploratory tests (still significant after correcting for 10).')
            with st.expander('Checks, and the place ideas we ruled out'):
                st.markdown(f'- **Motorcycles:** coefficient per log office {os_.loc["motorcycles", "coef_per_log_office"]:+.3f} (p = {os_.loc["motorcycles", "p_value"]:.3f}, standard errors clustered by district).\n'
                            f'- **Repeats on each weekend day:** Saturday alone p = {os_.loc["motorcycles, Saturday only", "p_value"]:.2f}, Sunday alone p = {os_.loc["motorcycles, Sunday only", "p_value"]:.3f}.\n'
                            f'- **Cars do not move:** p = {os_.loc["cars / vans / pickups", "p_value"]:.2f}.')
                if pre is not None:
                    ctitle('Place ideas fixed in advance (`docs/prereg_osm_context.md`)', 'none survives correction for four tests; schools even have the wrong sign')
                    pt = pre.assign(Result=lambda d: np.where(d.supported, 'supported', 'not supported'))[['id', 'hypothesis', 'p_value', 'p_holm', 'Result']].rename(columns={'id': 'ID', 'hypothesis': 'Idea', 'p_value': 'p', 'p_holm': 'p corrected'})
                    st.dataframe(pt.round(2), hide_index=True, width='stretch')
        bridge('Motorcyclists are commuters. Add the cars and every other vehicle, and the same split shows up on the map as work roads and leisure spots.')

        # =====================================================================================================================
        # 3 · work roads vs leisure
        # =====================================================================================================================
        lc = an['leisure_context']; cl = an['commuter_leisure']
        rel = an['story_reliability'] if has_story else None
        n_lei, n_com = int((cl.kind == 'busier on weekends').sum()), int((cl.kind == 'commuter corridor').sum())
        chapter(3, f'Across the city, a camera keeps a median <b>{cl.weekend_ratio.median():.0%}</b> of its weekday traffic at weekends. '
                   f'{n_com} work roads lose more than 30%, while {n_lei} spots get <i>busier</i> at weekends. '
                   '<span style="color:#c98500">Yellow</span> = busier at weekends, <span style="color:#9085e9">violet</span> = work road.', 'camera counts · OpenStreetMap shops, food places and lanes')
        q1, q2, q3, q4 = st.columns(4)
        q1.metric('Median weekend ÷ weekday', f'{cl.weekend_ratio.median():.2f}'); q2.metric('Busier at weekends', f'{n_lei} cameras'); q3.metric('Work roads (lose > 30%)', f'{n_com} cameras')
        if rel is not None:
            q4.metric('Saturday–Sunday agreement', f'ρ = {rel.spearman.iloc[0]:.2f}')
        render_commuter_leisure()
        if rel is not None:
            with st.expander('Is a single camera\'s label repeatable? Saturday vs Sunday'):
                ctitle('Each dot is a camera: weekend ÷ weekday on Saturday (x) and on Sunday (y)', 'dots near the diagonal behave the same on both days')
                rr = rel.merge(cams[['camera_id', 'location_en']], on='camera_id', how='left').assign(label=lambda d: d.location_en.map(short_loc))
                diag = alt.Chart(pd.DataFrame({'a': [0.3, 1.6], 'b': [0.3, 1.6]})).mark_line(color='#6b7280', strokeDash=[3, 3]).encode(x='a:Q', y='b:Q')
                st.altair_chart((alt.Chart(rr).mark_circle(size=60, opacity=0.7, color=DAY['Weekend']).encode(
                    x=alt.X('sat_ratio:Q', title='Saturday ÷ weekday', scale=alt.Scale(domain=[0.3, 1.6])), y=alt.Y('sun_ratio:Q', title='Sunday ÷ weekday', scale=alt.Scale(domain=[0.3, 1.6])),
                    tooltip=['label', alt.Tooltip('sat_ratio:Q', format='.2f'), alt.Tooltip('sun_ratio:Q', format='.2f')]) + diag).properties(height=320), width='stretch')
                st.markdown(f'Rank correlation between the two days: **ρ = {rel.spearman.iloc[0]:.2f}** (p = {rel.spearman_p.iloc[0]:.1e}). The city-wide drop is solid, but a single camera\'s label repeats only moderately, '
                            'so name only the strongest spots (Aoo Tong Nok, Chatuchak Park, Siam / Pathum Wan).')
                lanes_g = an['vehicle_mix_camera'].dropna(subset=['weekend_ratio', 'lanes']); lan_row = lc[lc.variable == 'lanes'].iloc[0]
                st.markdown(f'Road width is the clearest scraped marker: Spearman {lan_row.spearman_with_weekend_ratio:+.2f} between OSM lanes and the weekend ratio (p = {lan_row.spearman_p:.3f}): wide roads are work roads.')
        limit('One weekend only. The city-wide pattern is solid; any single camera is a moderate result.')
        bridge('Now that we know <i>who</i> is on the road, <i>when</i> and <i>where</i>, what can a city team or a campaign do with it?')

        # =====================================================================================================================
        # 4 · campaign timing
        # =====================================================================================================================
        if has_story:
            tg = an['story_targets'].copy(); tg['name'] = tg.camera_id + ' · ' + tg.location_en.map(short_loc)
            tm = tg.dropna(subset=['moto_wd_peak', 'moto_we_peak']).nlargest(10, 'moto_wd_peak')
            tc = tg.dropna(subset=['cars_we_day', 'cars_wd_day']).assign(gain=lambda d: d.cars_we_day / d.cars_wd_day)
            tc = tc[tc.gain >= 1].nlargest(10, 'cars_we_day')
            mgain = tm.moto_wd_peak.sum() / tm.moto_we_peak.sum() - 1
            chapter(4, f'To reach motorcyclists, go on <b>weekdays at 07–09 and 16–18</b>, on work roads: at the 10 busiest motorcycle spots a weekday rush hour shows <b>{mgain:+.0%}</b> more motorcycles '
                       'than the same hours at the weekend. To reach families and leisure crowds in cars, go to the leisure spots <b>at weekends</b>.', 'chapters 1–3 · camera counts by hour')
            c1, c2 = st.columns(2)
            with c1:
                ctitle('Motorcyclists: the 10 busiest spots in the weekday rush', 'motorcycles in view per snapshot, average of 07–09 h and 16–18 h; label = weekend vs weekday')
                c1.altair_chart(dumbbell(tm, 'moto_wd_peak', 'moto_we_peak', 'motorcycles in view'), width='stretch')
            with c2:
                ctitle('Weekend crowds: spots where cars are busier at weekends', 'cars in view per snapshot, 11–17 h; the 10 busiest of the cameras that gain cars at weekends; label = weekend vs weekday')
                c2.altair_chart(dumbbell(tc, 'cars_wd_day', 'cars_we_day', 'cars in view'), width='stretch')
            use('a motorcycle-safety, helmet or delivery-rider message belongs on weekday-rush roadside media at the left-hand spots, not at weekends. '
                'A family, shopping or tourism message belongs at the right-hand spots on Saturday and Sunday afternoons.')
            limit('"In view per snapshot" counts how many vehicles are on screen at once (density), not how many different people pass. It is a fair way to compare spots and hours, not an audience size.')
            bridge('Busy is not always good. Where is the road most crowded, and where could people leave the car, or walk?')

        # =====================================================================================================================
        # 5 · crowded roads next to rail, walking and air
        # =====================================================================================================================
        if has_story:
            z = an['story_zones'].copy(); z['label'] = z.location_en.map(short_loc)
            hot = z[z.transit_hotspot].sort_values('pcu_per_lane_wd', ascending=False)
            has_aq = 'pm25_sepoct' in z and z.pm25_sepoct.notna().any()
            rho = stats.spearmanr(z.walk_score, z.pm25_sepoct) if has_aq else None
            chapter(5, f'<b>{len(hot)} of the most crowded roads</b> (top quarter of traffic per lane) sit within 500 m of a BTS / MRT station: the obvious places to ask drivers to take the train. '
                       + (f'For walking, there is a catch: <b>the most walkable blocks have the dirtiest air</b> (rank correlation {rho.statistic:+.2f} between our walk score and station PM2.5), '
                          f'so only {int(z.walk_zone.sum())} highly walkable spots also have cleaner-than-median air.' if has_aq else ''),
                    'camera counts · OSM lanes, rail stations, walkways, crossings and places · Air4Thai station PM2.5 (Sep–Oct 2026)')
            k1, k2, k3 = st.columns(3)
            k1.metric('Crowded roads within 500 m of rail', f'{len(hot)}')
            if has_aq:
                k2.metric('Walk score vs PM2.5', f'ρ = {rho.statistic:+.2f}'); k3.metric('Walkable + cleaner air', f'{int(z.walk_zone.sum())} spots')
            w1, w2 = st.columns(2)
            with w1:
                ctitle('Crowded roads next to a rail station', 'pink = top-quarter traffic per lane and a station within 500 m; grey = all other cameras')
                zm = z.assign(color=lambda d: [hexrgb(HOT) if t else hexrgb(GREYC) for t in d.transit_hotspot], radius=lambda d: np.where(d.transit_hotspot, 260, 150),
                              ppl=lambda d: d.pcu_per_lane_wd.round(1), rail=lambda d: d.nearest_rail.fillna('–') + ' (' + d.dist_rail_m.round(0).astype('Int64').astype(str) + ' m)')
                cam_map(zm, '{label}\ntraffic per lane (PCU): {ppl}\nnearest station: {rail}', where=w1)
                ht = hot[['label', 'nearest_rail', 'dist_rail_m', 'pcu_per_lane_wd']].rename(columns={'label': 'Camera', 'nearest_rail': 'Nearest station', 'dist_rail_m': 'Station (m)', 'pcu_per_lane_wd': 'Traffic per lane'})
                w1.dataframe(ht.round(1), hide_index=True, width='stretch', height=min(36 * len(ht) + 40, 420))
            with w2:
                if has_aq:
                    ctitle('Walkable blocks and their air', 'each dot is a camera; right = more walkable, up = dirtier air; green = walkable and cleaner than the median')
                    zz = z.assign(group=np.where(z.walk_zone, 'walkable + cleaner air', 'other cameras'))
                    w2.altair_chart(alt.layer(
                        alt.Chart(zz).mark_circle(size=70, opacity=0.85).encode(x=alt.X('walk_score:Q', title='walk score (0–100)'), y=alt.Y('pm25_sepoct:Q', title='PM2.5, Sep–Oct mean (µg/m³)', scale=alt.Scale(zero=False)),
                                                                                color=alt.Color('group:N', scale=alt.Scale(domain=['walkable + cleaner air', 'other cameras'], range=[WALK, GREYC]), legend=alt.Legend(title=None, orient='top')),
                                                                                tooltip=['label', alt.Tooltip('walk_score:Q', format='.0f'), alt.Tooltip('pm25_sepoct:Q', format='.1f'), 'aq_station', alt.Tooltip('aq_station_km:Q', format='.1f')]),
                        alt.Chart(zz).transform_regression('walk_score', 'pm25_sepoct').mark_line(color=INK, strokeWidth=2).encode(x='walk_score:Q', y='pm25_sepoct:Q')).properties(height=330), width='stretch')
                    wz = z[z.walk_score >= z.walk_score.quantile(0.75)].sort_values('pm25_sepoct')[['label', 'walk_score', 'pm25_sepoct', 'days_over_who', 'nearest_rail']]
                    wz = wz.rename(columns={'label': 'Camera', 'walk_score': 'Walk score', 'pm25_sepoct': 'PM2.5', 'days_over_who': 'Days > WHO 15', 'nearest_rail': 'Nearest station'})
                    w2.caption('The most walkable quarter of cameras, cleanest air first:')
                    w2.dataframe(wz.round({'Walk score': 0, 'PM2.5': 1, 'Days > WHO 15': 2}), hide_index=True, width='stretch', height=min(36 * len(wz) + 40, 420),
                                 column_config={'Days > WHO 15': st.column_config.ProgressColumn('Days > WHO 15', format='percent', min_value=0, max_value=1)})
            use('a "leave the car, take the train" message fits the pink spots (Victory Monument, Sam Yan, Lat Phrao and Ratchada–Sutthisan sit next to BTS / MRT stations). '
                'A "walk more" campaign should start in the green spots, where walkways, crossings and places to go meet cleaner air, rather than in the walkable but dirtier centre.')
            limit('Traffic per lane uses OSM lane counts (filled by road class where missing) and the camera\'s view, not a measured capacity. The walk score is built from OSM, which maps walkways unevenly. '
                  'Air4Thai history starts on 1 Sep 2026, so PM2.5 describes Sep–Oct (rainy season), not the CCTV week; the nearest station is a median 1 km away. Rankings are relative, not absolute.')
            with st.expander('How the walk score is built'):
                st.markdown('- Average of four percentile ranks (0–100) within 500 m of the camera: **walkway length** (OSM footways, pedestrian streets, paths, steps and roads tagged with sidewalks), '
                            '**pedestrian crossings**, **places to go** (food, shops of the mall / market kind, parks, attractions, temples, historic sites) and **rail access** (distance to the nearest BTS / MRT / rail station, full marks within 0 m, zero at 2 km).\n'
                            '- "Cleaner air" = the PM2.5 of the camera\'s nearest Air4Thai station is at or below the median of all cameras. WHO 15 = the share of days above the WHO 24-hour guideline of 15 µg/m³.')
            bridge('Leisure spots fill up at weekends. What is there to see and eat around them?')

        # =====================================================================================================================
        # 6 · weekend guide
        # =====================================================================================================================
        if has_story and 'story_guide_summary' in an:
            gd = an['story_guide'].copy(); ct = an.get('story_context_test'); gt, gs = an['story_guide_traffic'], an['story_guide_summary'].set_index('camera_id')
            lei = cl[cl.kind == 'busier on weekends'].sort_values('weekend_ratio', ascending=False).merge(cams[['camera_id', 'location_en', 'latitude', 'longitude']], on='camera_id', how='left')
            lei = lei[lei.camera_id.isin(gs.index)]
            cars_up = float(gs.cars_change_weekend.median()); calm = float(gs.calm_vs_busy.median()); n_train = int((gs.dist_rail_m <= 600).sum())
            chapter(6, f'Weekends are <b>not</b> empty here: at these {len(lei)} spots there are a median <b>{cars_up:+.0%} more cars</b> than on weekdays, so a guide has to say <i>when</i> and <i>how</i> to go, not only where. '
                       f'At a typical spot the calmest 2 hours between 09 and 19 h have <b>{abs(calm):.0%} fewer cars</b> than the busiest 2 hours, and {n_train} of {len(gs)} have a BTS / MRT station within 600 m. '
                       'Each card shows when to go, how to get there and what is around it (Wikidata and OpenStreetMap).',
                    'chapter 3 · camera counts by hour · OSM rail stations · Wikidata landmarks (Wikipedia editions as a fame proxy) · OSM attractions, parks, markets, temples and food places')
            rr = lei.assign(name=lambda d: d.location_en.map(lambda x: short_loc(x, 34)))
            ht = gt[gt.camera_id.isin(lei.camera_id)].merge(rr[['camera_id', 'name']], on='camera_id'); order_s = list(rr.name)
            ctitle('When is it calmest to go? Weekend car traffic at each leisure spot, by hour', 'bright = busiest hour at that spot (100%), dark = calm; spots ordered by how much busier they get at weekends')
            st.altair_chart(alt.layer(
                alt.Chart(ht).mark_rect(stroke='#1a1a19', strokeWidth=1.5).encode(
                    x=alt.X('hour:O', title='hour of day (Sat + Sun average)', axis=alt.Axis(labelAngle=0)), y=alt.Y('name:N', sort=order_s, title=None, axis=alt.Axis(labelLimit=230, ticks=False, domain=False, labelOverlap=False)),
                    color=alt.Color('vs_peak:Q', title="% of the spot's weekend peak", scale=alt.Scale(domain=[0.2, 1], range=['#173a63', '#2a78d6', '#9cc3f2']), legend=alt.Legend(orient='top', format='.0%', gradientLength=240)),
                    tooltip=['name', 'hour', alt.Tooltip('cars_we:Q', title='cars in view, weekend', format='.1f'), alt.Tooltip('vs_peak:Q', title='% of peak', format='.0%')])).properties(height=24 * len(order_s) + 40), width='stretch')
            st.caption('Read across a row: the bright hours are the ones to avoid by car, the dark hours are the calm ones to choose.')
            gcols = st.columns(2)
            hh = lambda a: f'{a:02d}–{a + 2:02d} h'
            for i, r in enumerate(lei.head(10).itertuples()):
                g = gd[gd.camera_id == r.camera_id]; m = gs.loc[r.camera_id]
                lm_ = g[g.kind == 'notable landmark (Wikidata)'].sort_values('sitelinks', ascending=False).drop_duplicates('name').name.head(4).tolist()
                sights = g[g.kind.isin(['attraction', 'historic site', 'park', 'market', 'mall', 'temple / place of worship'])].sort_values('dist_m')
                sights = sights.assign(nm=sights.name_en.fillna(sights.name)).drop_duplicates('nm').nm.dropna().head(4).tolist()
                food = g[g.kind == 'food']; cz = food.cuisine.dropna().str.split(';').explode().str.strip().str.replace('_', ' ').value_counts().head(3).index.tolist()
                train = f'{m.nearest_rail}, {m.dist_rail_m:.0f} m' + ('' if m.dist_rail_m <= 600 else ' <i>(far: plan a bus or taxi)</i>')
                gcols[i % 2].markdown(f'<div class="card"><b class="t">{short_loc(r.location_en, 40)}</b> &nbsp;<span style="color:#c98500">cars at weekends {m.cars_change_weekend:+.0%} vs weekdays</span><br>'
                                      f'<b>Go when:</b> calmest {hh(int(m.calm_start))} · busiest {hh(int(m.busy_start))} ({abs(m.calm_vs_busy):.0%} fewer cars when calm)<br>'
                                      f'<b>Go by:</b> train to {train}<br>'
                                      f'<b>Landmarks:</b> {", ".join(lm_) if lm_ else "–"}<br><b>Also nearby:</b> {", ".join(sights) if sights else "–"}<br>'
                                      f'<b>Food:</b> {len(food)} mapped places' + (f' (mostly {", ".join(cz)})' if cz else '') + '</div>', unsafe_allow_html=True)
            use('a weekend-outing or "eat local" guide for these spots should lead with <i>timing and the train</i>: suggest the calm window on each card, name the nearest BTS / MRT station, and promote the rest of the day as the time to avoid driving. '
                'This keeps the extra weekend cars down instead of adding to them.')
            msg = ''
            if ct is not None and len(ct):
                nr = ct.set_index('variable')
                msg = (f' Leisure spots do have more famous places nearby (median {nr.loc["n_notable", "leisure_median"]:.0f} notable landmarks within 500 m vs {nr.loc["n_notable", "commuter_median"]:.1f} at work roads), '
                       f'but across all 100 cameras the landmark count barely predicts the weekend ratio (ρ = {nr.loc["n_notable", "spearman_with_weekend_ratio"]:+.2f}, p = {nr.loc["n_notable", "spearman_p"]:.2f}).')
            limit('Calm windows come from one weekend (Sat 29 + Sun 30 Aug), so treat them as typical patterns, not guarantees. A camera sees one road, not the whole district, and "cars in view" is density at that point. '
                  'Open data has no ratings: the food list is what is mapped nearby, not a quality guide. Wikipedia editions measure fame, not current popularity.' + msg)
            bridge('Back to the daily rhythm: when in the day do these vehicles move?')

        # =====================================================================================================================
        # 7 · the rush hour is a motorcycle rush
        # =====================================================================================================================
        wv, ed = an['weekday_index_variants'], an['evening_peak_days']
        g17 = lambda v, hr: float(wv[(wv.variant == v) & (wv.hour == hr)]['index'].iloc[0])
        mid = lambda v: float(wv[(wv.variant == v) & wv.hour.between(11, 14)]['index'].mean())
        bump = g17('all weekdays', 17) / mid('all weekdays') - 1
        if has_story:
            ry, ru, ph = an['story_rhythm'], an['story_rush'], an['story_peak_hours']
            am = ru[(ru.window.str.startswith('morning')) & (ru.scope == 'Weekday')].iloc[0]; pm = ru[(ru.window.str.startswith('evening')) & (ru.scope == 'Weekday')].iloc[0]
            chapter(7, f'All traffic together rises only {bump:+.0%} at 17:00 and has no morning peak. Split it by vehicle and the rush hour appears: motorcycles surge to '
                       f'<b>{am.motorcycles_vs_midday:.2f}×</b> their midday level at 07–08 and {pm.motorcycles_vs_midday:.2f}× at 17:00, while cars stay at {am.cars_vs_midday:.2f}× and {pm.cars_vs_midday:.2f}×. '
                       'Trucks do the opposite and fill the middle of the day.', 'camera counts by vehicle type and hour')
            r1, r2, r3 = st.columns(3)
            r1.metric('Motorcycles at 07–08 vs midday', f'×{am.motorcycles_vs_midday:.2f}'); r2.metric('Cars at 07–08 vs midday', f'×{am.cars_vs_midday:.2f}'); r3.metric('Cameras with a motorcycle morning rush', f'{am.share_cams_moto_above_cars:.0%}')
            ctitle('Traffic through the day, relative to each vehicle\'s own midday level', '1.0 = the 11–14 h average for that vehicle type; weekday vs weekend')
            st.altair_chart(alt.layer(
                alt.Chart().mark_line(strokeWidth=2.5).encode(x=alt.X('hour:Q', title='hour of day', axis=alt.Axis(tickMinStep=2, format='d')), y=alt.Y('vs_midday:Q', title='vs midday', scale=alt.Scale(domain=[0.2, 1.6])),
                                                              color=alt.Color('day:N', scale=day_scale, legend=alt.Legend(title=None, orient='top')), tooltip=['vehicle', 'day', 'hour', alt.Tooltip('vs_midday:Q', format='.2f')]),
                alt.Chart().mark_rule(color='#6b7280', strokeWidth=1, strokeDash=[3, 3]).encode(y=alt.datum(1)), data=ry).properties(height=240, width=260)
                .facet(column=alt.Column('vehicle:N', sort=order_g, title=None, header=alt.Header(labelFontSize=13, labelFontWeight='bold'))), width='content')
            pc1, pc2 = st.columns(2)
            with pc1:
                ctitle('Each camera\'s busiest weekday hour between 15:00 and 20:00', 'cars spread out; motorcycles bunch at 17:00')
                pc1.altair_chart(alt.Chart(ph).mark_bar(cornerRadiusEnd=3, size=20).encode(
                    x=alt.X('peak_hour:O', title='peak hour'), xOffset=alt.XOffset('vehicle:N', sort=['cars / vans / pickups', 'motorcycles']), y=alt.Y('cameras:Q', title='cameras'),
                    color=alt.Color('vehicle:N', scale=alt.Scale(domain=['cars / vans / pickups', 'motorcycles'], range=[VEH['cars / vans / pickups'], VEH['motorcycles']]), legend=alt.Legend(title=None, orient='top')),
                    tooltip=['vehicle', 'peak_hour', 'cameras']).properties(height=260), width='stretch')
            with pc2:
                ctitle('All traffic: a gentle 17:00 bump', 'traffic index, 1.0 = a camera\'s busy level; average of 100 cameras')
                wl = wv[wv.hour.between(6, 20) & wv.variant.isin(['all weekdays', 'weekend (Sat + Sun)'])].assign(days=lambda d: np.where(d.variant == 'all weekdays', 'Weekday', 'Weekend'))
                band = pd.DataFrame({'a': [11], 'b': [14], 'mid': [12.5], 't': ['midday']})
                pc2.altair_chart(alt.layer(
                    alt.Chart(band).mark_rect(opacity=0.13, color='#9aa0a6').encode(x=alt.X('a:Q', scale=alt.Scale(domain=[6, 20])), x2='b:Q'),
                    alt.Chart(band).mark_text(baseline='top', dy=6, fontSize=11, color=SOFT).encode(x='mid:Q', y=alt.value(0), text='t:N'),
                    alt.Chart(wl).mark_line(strokeWidth=2.5).encode(x=alt.X('hour:Q', title='hour of day', axis=alt.Axis(tickMinStep=1, format='d')), y=alt.Y('index:Q', title='traffic index', scale=alt.Scale(domain=[0.2, 0.9])),
                                                                     color=alt.Color('days:N', scale=day_scale, legend=alt.Legend(title=None, orient='top')), tooltip=['days', 'hour', alt.Tooltip('index:Q', format='.2f')])).properties(height=260), width='stretch')
            ns = int((ru[ru.window.str.startswith('evening') & ru.scope.str.startswith('2026')].wilcoxon_p < 0.05).sum()); nd = int(ru.window.str.startswith('evening').sum() - 2)
            use('Bangkok\'s car traffic is already spread over the afternoon (car peaks split between 15:00, 16:00 and 17:00), which fits staggered working hours. '
                'The pressure point is motorcyclists at 07–08 and 17:00: that is where flexible start / finish times, or safety enforcement, would bite.')
            limit(f'The morning motorcycle rush holds on every weekday with morning data; the evening one is clear on {ns} of {nd} weekdays only. We see <i>when</i> people move, not <i>why</i>: '
                  'whether offices really avoid 17:00 cannot be read from cameras. A school-run idea for the 15:00 car peak was tested and found nothing (p = 0.62).')
            with st.expander('Day-by-day numbers'):
                dd_ = ru.rename(columns={'motorcycles_vs_midday': 'motorcycles ×', 'cars_vs_midday': 'cars ×', 'share_cams_moto_above_cars': 'cameras with moto > cars', 'wilcoxon_p': 'p'})
                st.dataframe(dd_.round(3), hide_index=True, width='stretch',
                             column_config={'cameras with moto > cars': st.column_config.ProgressColumn('cameras with moto > cars', format='percent', min_value=0, max_value=1)})
            bridge('One more thing the hourly counts reveal, this time about trucks.')

        # =====================================================================================================================
        # 8 · truck curfew
        # =====================================================================================================================
        if 'truck_ramp' in an:
            th, tr, trd = an['truck_hourly'], an['truck_ramp'], an['truck_roads']
            mr = tr[(tr.window.str.startswith('morning')) & tr.day_type.isin(['Mon-Fri', 'Saturday', 'Sunday'])].assign(times=lambda d: np.exp(d.log_change))
            g_ = lambda d: mr[mr.day_type == d].iloc[0]
            chapter(8, f'On weekdays, trucks become about <b>{g_("Mon-Fri").times:.0f}× more common</b> (relative to other vehicles) between early and late morning. '
                       'At weekends they do not. This is what a rush-hour truck restriction looks like from a camera.', 'camera counts by class · reported Bangkok truck rules (Thai news and car sites) · OpenStreetMap road class')
            n1, n2, n3 = st.columns(3)
            n1.metric('Mon–Fri', f'×{g_("Mon-Fri").times:.1f}'); n2.metric('Saturday', f'×{g_("Saturday").times:.1f}'); n3.metric('Sunday', f'×{g_("Sunday").times:.1f}')
            st.caption('Trucks per 100 other vehicles at 10–12 h compared with 06–08 h. ×1.0 = no change. Buses are left out because they are not restricted.')
            ctitle('Trucks per 100 other vehicles, by hour', 'other vehicles = cars, vans, pickups and motorcycles')
            th = th.assign(day=lambda d: d.day_type.replace({'Mon-Fri': 'Mon–Fri'}))
            bands = pd.DataFrame({'a': [6, 10], 'b': [8, 12], 'mid': [7, 11], 't': ['early morning', 'late morning']})
            dcol = {'Mon–Fri': DAY['Weekday'], 'Saturday': DAY['Weekend'], 'Sunday': DAY['Weekend']}
            st.altair_chart(alt.layer(
                alt.Chart(bands).mark_rect(opacity=0.12, color='#9aa0a6').encode(x=alt.X('a:Q', scale=alt.Scale(domain=[6, 20])), x2='b:Q'),
                alt.Chart(bands).mark_text(baseline='top', dy=5, fontSize=11, color=SOFT).encode(x='mid:Q', y=alt.value(0), text='t:N'),
                alt.Chart(th).mark_line(strokeWidth=2.6).encode(x=alt.X('hour:Q', title='hour of day', axis=alt.Axis(tickMinStep=1, format='d')), y=alt.Y('trucks_per_100_other:Q', title='trucks per 100 other vehicles', scale=alt.Scale(domain=[0, 9])),
                                                                 color=alt.Color('day:N', sort=list(dcol), scale=alt.Scale(domain=list(dcol), range=list(dcol.values())), legend=alt.Legend(title=None, orient='top')),
                                                                 strokeDash=alt.StrokeDash('day:N', scale=alt.Scale(domain=list(dcol), range=[[1, 0], [1, 0], [6, 4]]), legend=None), tooltip=['day', 'hour', alt.Tooltip('trucks_per_100_other:Q', format='.1f')])).properties(height=300), width='stretch')
            limit('We could not reach an official announcement. The rule reported by Thai news and car sites (6+ wheel trucks banned about 06–09 and 16–20, Sundays exempt) is context, not proof: the chart is what the cameras show.')
            with st.expander('Details, checks and limits'):
                dm_ = tr[(tr.window.str.startswith('morning')) & (tr.day_type == 'Mon-Fri minus Sunday')].iloc[0]; r0 = trd.iloc[0]
                st.markdown(f'- **Weekday vs Sunday:** the ramp differs by {dm_.log_change:+.2f} in log terms (95% range {dm_.ci_low:+.2f} to {dm_.ci_high:+.2f}); it shows on each of the five weekdays separately.\n'
                            f'- **Timing:** it builds from about 08:20 and keeps rising to about 10:20, which fits two reported lifting times (09:00 for 6-wheel, 10:00 for 10-wheel trucks).\n'
                            f'- **Where:** stronger on major roads (OSM primary or above) than on smaller streets by {r0.difference_major_minus_smaller:+.2f} ({r0.diff_ci_low:+.2f} to {r0.diff_ci_high:+.2f}).\n'
                            '- **Detector:** the truck class is its weakest (AP 0.09), so levels are unreliable; the comparison holds because the same bias applies on every day.\n'
                            '- **Saturday** shows no ramp although one source covers Saturday; the **evening** fall happens on every day, so we do not claim it for the rule.')

        # ---------- what we tested and dropped, and the data ----------
        with st.expander('What we tested and dropped'):
            st.markdown('- **Lunch-hour bump near food places:** real but small, and it fades once shops and offices are counted; a placebo hour shows it too. Common sense rather than insight, so it is not in the story (details: `reports/analysis.md`, D5–D9).\n'
                        '- **Rain:** traffic drops about 3% in rain, more with heavier rain; expected, so kept as a check, not a chapter (D10).\n'
                        '- **Schools, malls, hospitals** near a camera do not explain its rhythm (four ideas fixed in advance, none supported); **school run** does not explain the 15:00 car peak.\n'
                        '- **Tidal flow** (inbound and outbound swapping between morning and evening) is no more common than chance.\n'
                        '- **Air quality and weather** do not help predict traffic on an unseen day.')
        with st.expander('The scraped data behind the story'):
            src = [('Camera images analysed', len(counts_all)), ('Weather rows · Open-Meteo', n_rows('weather_hourly.parquet')), ('Station PM2.5 rows · Air4Thai', n_rows('air4thai_pm25_hourly.parquet')),
                   ('OSM roads, places, walkways', n_rows('camera_roads.parquet', 'camera_pois.parquet', 'camera_context.parquet', 'camera_places.parquet', 'camera_walk.parquet')),
                   ('Wikidata landmarks', n_rows('wikidata_landmarks.parquet')), ('Districts · Wikipedia', n_rows('bangkok_districts.parquet'))]
            for col, (lab, n_) in zip(st.columns(6), src):
                col.metric(lab, f'{n_:,}' if n_ else '–')
            st.caption('The detector is weak at strict box overlap (mAP@50 0.21–0.26) but its per-image counts correlate 0.85 with hand counts. One week of data (5 weekdays, 2 weekend days).')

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
