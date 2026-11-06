"""Source 2c - OpenStreetMap trip-generator places around each camera (Overpass API, free, ODbL).

  python -m cctv.scrape.osm_context [--radius 500]   -> data/silver/external/camera_context.parquet

One bounding-box query (all cameras + margin) for: schools / kindergartens, universities / colleges, hospitals, malls / department stores,
rail stations (BTS / MRT / ARL / SRT) and bus stops. Per camera: counts within `radius` metres, distance (m) to the nearest rail station,
and distance (km) to the city centre (Siam Square). The hypotheses these feed are fixed in docs/prereg_osm_context.md.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from cctv.scrape.common import SILVER_EXT, cached_get, load_cameras

SIAM = (13.7456, 100.5347)
CATS = {
    'school': lambda t: t.get('amenity') in {'school', 'kindergarten'},
    'university': lambda t: t.get('amenity') in {'university', 'college'},
    'hospital': lambda t: t.get('amenity') == 'hospital',
    'mall': lambda t: t.get('shop') in {'mall', 'department_store'},
    'rail_station': lambda t: t.get('railway') == 'station' or t.get('station') in {'subway', 'light_rail'} or t.get('public_transport') == 'station' and t.get('railway'),
    'bus_stop': lambda t: t.get('highway') == 'bus_stop',
}


def fetch(cams, margin=0.012):
    s, w = cams.latitude.min() - margin, cams.longitude.min() - margin
    n, e = cams.latitude.max() + margin, cams.longitude.max() + margin
    b = f'({s},{w},{n},{e})'
    q = ('[out:json][timeout:240];('
         f'nwr{b}[amenity~"^(school|kindergarten|university|college|hospital)$"];'
         f'nwr{b}[shop~"^(mall|department_store)$"];'
         f'nwr{b}[railway=station];nwr{b}[station~"^(subway|light_rail)$"];'
         f'node{b}[highway=bus_stop];'
         ');out center tags;')
    return cached_get('osm_context', 'https://overpass-api.de/api/interpreter', method='POST', data={'data': q}, timeout=300).get('elements', [])


def point(e):
    return (e['lat'], e['lon']) if 'lat' in e else (e['center']['lat'], e['center']['lon'])


def dist_m(lat, lon, la, lo):
    return np.hypot((la - lat) * 111_320, (lo - lon) * 111_320 * np.cos(np.radians(lat)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--radius', type=int, default=500)
    a = ap.parse_args(argv)
    cams = load_cameras()
    els = [(point(e), e.get('tags', {})) for e in fetch(cams)]
    rows = []
    for r in cams.itertuples():
        d = [(dist_m(r.latitude, r.longitude, *p), t) for p, t in els]
        row = {'camera_id': r.camera_id}
        for name, test in CATS.items():
            ds = [x for x, t in d if test(t)]
            row[name] = int(sum(x <= a.radius for x in ds))
            if name == 'rail_station':
                rs = sorted([(x, t) for x, t in d if test(t)], key=lambda z: z[0])
                row['dist_rail_m'] = float(rs[0][0]) if rs else np.nan
                row['nearest_rail'] = (rs[0][1].get('name:en') or rs[0][1].get('name')) if rs else None
        row['dist_siam_km'] = float(dist_m(r.latitude, r.longitude, *SIAM) / 1000)
        rows.append(row)
    df = pd.DataFrame(rows); df['radius_m'] = a.radius
    df.to_parquet(SILVER_EXT / 'camera_context.parquet', index=False)
    print(f'{len(els)} OSM elements in the camera bounding box; radius {a.radius} m')
    print(df.drop(columns=['camera_id', 'radius_m']).describe().loc[['mean', '50%', 'max']].round(1).to_string())
    print('cameras with >=1 within radius:', {k: int((df[k] > 0).sum()) for k in CATS})


if __name__ == '__main__':
    sys.exit(main())
