"""Bangkok CCTV traffic dashboard (Streamlit).

  streamlit run app/dashboard.py

Reads the gold layer written by `python -m cctv.aggregate` (data/gold/cctv.duckdb) and the bronze QC table.
"""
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
    return {n: pd.read_parquet(f) for n, f in files.items()} if all(f.exists() for f in files.values()) else None


if not (config.GOLD / 'cctv.duckdb').exists():
    st.error('No gold data yet: run `python -m cctv.aggregate <predictions>` first.')
    st.stop()
h_all, cams, counts_all, qc = load()
model = pd.read_parquet(config.SILVER / 'detections.parquet', columns=['model']).model.iloc[0] if (config.SILVER / 'detections.parquet').exists() else '?'

st.title('Bangkok CCTV traffic, 25–31 Aug 2026 · V1')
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
tab_over, tab_map, tab_cam, tab_pat, tab_fac, tab_qc = st.tabs(['Overview', 'Map', 'Camera', 'Patterns', 'Factors', 'Data & model'])
an = load_analysis()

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
        m1.dataframe(pts.nlargest(10, col)[['label', 'value']].rename(columns={'label': 'Top cameras', 'value': metric}), hide_index=True)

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
            i2.dataframe(det.groupby('class_name').size().rename('boxes').reset_index(), hide_index=True)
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
        re_ = an['rain_effect']
        st.markdown('**Regression** (whole week): outcome ~ rain + camera + hour of day + date fixed effects, 95% CI clustered by camera')
        st.dataframe(re_.assign(**{'change vs dry': (re_.relative_to_dry * 100).round(1).astype(str) + '%',
                                   '95% CI': re_.ci_low.round(3).astype(str) + ' to ' + re_.ci_high.round(3).astype(str)})
                     [['outcome', 'rain', 'effect', '95% CI', 'change vs dry', 'p_value', 'n_rainy']],
                     hide_index=True, width='stretch')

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
    st.dataframe(dd.sort_values('rel_index', ascending=False).rename(columns={'district_en': 'District', 'rel_index': 'Traffic index',
                 'cameras': 'Cameras', 'district_population': 'Population'}), hide_index=True, width='stretch')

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
        st.dataframe(cl.groupby('cluster_name').agg(cameras=('camera_id', 'size'), silhouette=('silhouette', 'mean'),
                     main_road_class=('road_class', lambda s: s.mode().iat[0] if s.notna().any() else None)).round(3).reset_index(),
                     hide_index=True)

        st.subheader('Unusual hours')
        st.caption('Each camera-hour vs the same camera at the same hour on the other days (robust z = (PCU − median) / (1.4826 × MAD)); '
                   '|z| ≥ 3.5 is flagged. Open a flagged hour in the Camera tab to see the snapshots.')
        u1, u2, u3 = st.columns(3)
        u1.metric('Flagged camera-hours', len(anom))
        u2.metric('Busier than usual', int((anom.robust_z > 0).sum()))
        u3.metric('Quieter than usual', int((anom.robust_z < 0).sum()))
        show = anom.assign(when=pd.to_datetime(anom.ts_hour).dt.strftime('%a %d %H:00')).merge(
            cams[['camera_id', 'location_en']], on='camera_id', how='left')
        st.dataframe(show[['when', 'camera_id', 'location_en', 'direction', 'robust_z', 'mean_pcu', 'baseline', 'n_images', 'precipitation', 'district_en']]
                     .rename(columns={'mean_pcu': 'PCU', 'baseline': 'usual PCU', 'precipitation': 'rain mm', 'location_en': 'location'}),
                     hide_index=True, width='stretch')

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
