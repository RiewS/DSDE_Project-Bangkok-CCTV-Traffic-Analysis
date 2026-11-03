"""Source 2 - OpenStreetMap (Overpass API + Nominatim, free, ODbL).

  python -m cctv.scrape.osm   -> data/silver/external/camera_roads.parquet

For every camera:
* Overpass (one request for all cameras): the road ways within 60 m of each camera -> main road = the highest-ranked highway class nearby,
  with its name, number of lanes, one-way flag, max speed, and the number of distinct roads (junction indicator).
* Nominatim reverse geocoding (1 request / second, as required by its usage policy): district (khet) and subdistrict.
"""
import sys

import pandas as pd

from cctv.scrape.common import SILVER_EXT, cached_get, load_cameras

RANK = {'motorway': 1, 'trunk': 2, 'primary': 3, 'secondary': 4, 'tertiary': 5, 'unclassified': 6, 'residential': 7,
        'motorway_link': 8, 'trunk_link': 8, 'primary_link': 8, 'secondary_link': 8, 'tertiary_link': 8, 'service': 9}


def _dist_m(lat, lon, pts):
    """distance (m) from (lat, lon) to the closest vertex of a way geometry"""
    import numpy as np
    p = np.array([[g['lat'], g['lon']] for g in pts])
    dy = (p[:, 0] - lat) * 111_320
    dx = (p[:, 1] - lon) * 111_320 * np.cos(np.radians(lat))
    return float(np.sqrt(dx ** 2 + dy ** 2).min())


def roads_for_cameras(cams, radius=60):
    """One Overpass request for all cameras (a union of 'around' clauses), then assign ways to cameras locally."""
    parts = ''.join(f'way(around:{radius},{r.latitude},{r.longitude})[highway];' for r in cams.itertuples())
    q = f'[out:json][timeout:180];({parts});out tags geom;'
    res = cached_get('osm_overpass', 'https://overpass-api.de/api/interpreter', method='POST', data={'data': q}, timeout=240)
    ways = [e for e in res.get('elements', []) if e.get('tags', {}).get('highway') in RANK and e.get('geometry')]
    out = {}
    for r in cams.itertuples():
        near = [w['tags'] for w in ways if _dist_m(r.latitude, r.longitude, w['geometry']) <= radius]
        if not near:
            out[r.camera_id] = {'road_class': None}
            continue
        main = min(near, key=lambda t: RANK[t['highway']])
        lanes = pd.to_numeric(main.get('lanes'), errors='coerce')
        out[r.camera_id] = {'road_class': main['highway'], 'road_rank': RANK[main['highway']],
                            'road_name_th': main.get('name'), 'road_name_en': main.get('name:en'),
                            'lanes': None if pd.isna(lanes) else int(lanes), 'oneway': main.get('oneway') == 'yes',
                            'maxspeed': main.get('maxspeed'), 'n_roads_nearby': len({t.get('name') or t['highway'] for t in near}),
                            'has_motorway_or_trunk': any(RANK[t['highway']] <= 2 for t in near)}
    print(f'overpass: {len(ways)} road ways around {len(cams)} cameras')
    return out


def district_of(lat, lon):
    res = cached_get('osm_nominatim', 'https://nominatim.openstreetmap.org/reverse',
                     params={'lat': lat, 'lon': lon, 'format': 'jsonv2', 'accept-language': 'en', 'zoom': 16}, sleep=1.1)
    a = res.get('address', {})
    district = a.get('city_district') or a.get('suburb') or a.get('county') or a.get('state_district')
    return {'district_en': district, 'subdistrict_en': a.get('quarter') or a.get('neighbourhood'), 'osm_display_name': res.get('display_name')}


def main():
    cams = load_cameras()
    roads = roads_for_cameras(cams)
    rows = []
    for r in cams.itertuples():
        rows.append({'camera_id': r.camera_id, **roads[r.camera_id], **district_of(r.latitude, r.longitude)})
        if len(rows) % 20 == 0:
            print(f'  {len(rows)}/{len(cams)} cameras', flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(SILVER_EXT / 'camera_roads.parquet', index=False)
    print(f'cameras: {len(df)} | road found: {df.road_class.notna().sum()} | districts: {df.district_en.nunique()}')
    print(df.road_class.value_counts().to_dict())


if __name__ == '__main__':
    sys.exit(main())
