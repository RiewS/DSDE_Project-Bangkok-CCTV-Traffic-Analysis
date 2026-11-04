"""Source 2b - OpenStreetMap points of interest around each camera (Overpass API, free, ODbL).

  python -m cctv.scrape.osm_pois [--radius 300]   -> data/silver/external/camera_pois.parquet

Counts, within `radius` metres of each camera, of: nightlife (bar, pub, nightclub, biergarten), food (restaurant, cafe,
fast food, food court), markets (amenity=marketplace), retail (shop=*), offices (office=*), lodging (hotel, hostel, guest house).
Used as an open proxy for neighbourhood activity: nightlife + food = night economy, offices = daytime business hub.
OSM is volunteer-mapped, so counts are indicative (coverage differs between districts).
"""
import argparse
import sys

import numpy as np
import pandas as pd

from cctv.scrape.common import SILVER_EXT, cached_get, load_cameras

CATEGORIES = {
    'nightlife': ('amenity', {'bar', 'pub', 'nightclub', 'biergarten'}),
    'food': ('amenity', {'restaurant', 'cafe', 'fast_food', 'food_court'}),
    'market': ('amenity', {'marketplace'}),
    'lodging': ('tourism', {'hotel', 'hostel', 'guest_house'}),
}


def fetch(cams, radius):
    clauses = []
    for r in cams.itertuples():
        a = f'(around:{radius},{r.latitude},{r.longitude})'
        clauses += [f'nwr{a}[amenity~"^(bar|pub|nightclub|biergarten|restaurant|cafe|fast_food|food_court|marketplace)$"];',
                    f'nwr{a}[shop];', f'nwr{a}[office];', f'nwr{a}[tourism~"^(hotel|hostel|guest_house)$"];']
    q = '[out:json][timeout:240];(' + ''.join(clauses) + ');out center tags;'
    res = cached_get('osm_pois', 'https://overpass-api.de/api/interpreter', method='POST', data={'data': q}, timeout=300)
    return res.get('elements', [])


def point(e):
    return (e['lat'], e['lon']) if 'lat' in e else (e['center']['lat'], e['center']['lon'])


def count_for_camera(lat, lon, elements, radius):
    rows = []
    for e in elements:
        la, lo = point(e)
        d = np.hypot((la - lat) * 111_320, (lo - lon) * 111_320 * np.cos(np.radians(lat)))
        if d <= radius:
            rows.append(e['tags'])
    out = {name: sum(t.get(key) in vals for t in rows) for name, (key, vals) in CATEGORIES.items()}
    out['retail'] = sum('shop' in t for t in rows)
    out['office'] = sum('office' in t for t in rows)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--radius', type=int, default=300)
    a = ap.parse_args(argv)
    cams = load_cameras()
    els = fetch(cams, a.radius)
    df = pd.DataFrame([{'camera_id': r.camera_id, **count_for_camera(r.latitude, r.longitude, els, a.radius)} for r in cams.itertuples()])
    df['night_economy'] = df.nightlife + df.food
    df['radius_m'] = a.radius
    df.to_parquet(SILVER_EXT / 'camera_pois.parquet', index=False)
    print(f'{len(els)} OSM elements around {len(cams)} cameras (radius {a.radius} m)')
    print(df.drop(columns=['camera_id', 'radius_m']).describe().loc[['mean', '50%', 'max']].round(1).to_string())


if __name__ == '__main__':
    sys.exit(main())
