"""Source 2d - OpenStreetMap named places and walking infrastructure around each camera (Overpass API, free, ODbL).

  python -m cctv.scrape.osm_places [--radius 500]
     -> data/silver/external/camera_places.parquet   one row per (camera, named place within radius)
        data/silver/external/camera_walk.parquet     per camera: footway length, pedestrian crossings, roads with sidewalks

Places: tourist attractions, museums, galleries, viewpoints, historic sites, temples and other places of worship, parks,
malls / department stores, markets, restaurants / cafes / food courts. Names come with name:en and wikidata tags where mapped.
Walking: metres of highway=footway / pedestrian / path / steps / living_street, and highway=crossing nodes. OSM is volunteer-mapped,
so walking infrastructure in particular is incomplete; treat it as a relative indicator between cameras.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from cctv.scrape.common import SILVER_EXT, cached_get, load_cameras

OVERPASS = 'https://overpass-api.de/api/interpreter'


def kind_of(t):
    am, to, le, sh, hi = t.get('amenity'), t.get('tourism'), t.get('leisure'), t.get('shop'), t.get('historic')
    if to in {'attraction', 'museum', 'gallery', 'viewpoint', 'zoo', 'theme_park', 'aquarium'}:
        return 'attraction'
    if hi:
        return 'historic site'
    if am == 'place_of_worship':
        return 'temple / place of worship'
    if le in {'park', 'garden'}:
        return 'park'
    if sh in {'mall', 'department_store'}:
        return 'mall'
    if am == 'marketplace':
        return 'market'
    if am in {'restaurant', 'cafe', 'food_court', 'fast_food'}:
        return 'food'
    return None


def dist_m(lat, lon, la, lo):
    return np.hypot((np.asarray(la) - lat) * 111_320, (np.asarray(lo) - lon) * 111_320 * np.cos(np.radians(lat)))


def fetch_places(cams, radius):
    cl = []
    for r in cams.itertuples():
        a = f'(around:{radius},{r.latitude},{r.longitude})'
        cl += [f'nwr{a}[tourism~"^(attraction|museum|gallery|viewpoint|zoo|theme_park|aquarium)$"];', f'nwr{a}[historic][name];',
               f'nwr{a}[amenity=place_of_worship][name];', f'nwr{a}[leisure~"^(park|garden)$"][name];', f'nwr{a}[shop~"^(mall|department_store)$"];',
               f'nwr{a}[amenity=marketplace];', f'nwr{a}[amenity~"^(restaurant|cafe|food_court|fast_food)$"][name];']
    q = '[out:json][timeout:300];(' + ''.join(cl) + ');out center tags;'
    return cached_get('osm_places', OVERPASS, method='POST', data={'data': q}, timeout=360).get('elements', [])


def fetch_walk(cams, radius):
    cl = []
    for r in cams.itertuples():
        a = f'(around:{radius},{r.latitude},{r.longitude})'
        cl += [f'way{a}[highway~"^(footway|pedestrian|path|steps|living_street)$"];', f'node{a}[highway=crossing];', f'way{a}[sidewalk~"^(both|left|right|yes|separate)$"];']
    q = '[out:json][timeout:300];(' + ''.join(cl) + ');out geom tags;'
    return cached_get('osm_walk', OVERPASS, method='POST', data={'data': q}, timeout=360).get('elements', [])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--radius', type=int, default=500)
    a = ap.parse_args(argv)
    cams = load_cameras()
    # ---- named places ----
    els = fetch_places(cams, a.radius)
    pts = []
    for e in els:
        t = e.get('tags', {}); k = kind_of(t)
        if not k:
            continue
        la, lo = (e['lat'], e['lon']) if 'lat' in e else (e['center']['lat'], e['center']['lon'])
        pts.append({'osm_id': f"{e['type']}/{e['id']}", 'kind': k, 'name': t.get('name'), 'name_en': t.get('name:en'), 'wikidata': t.get('wikidata'),
                    'cuisine': t.get('cuisine'), 'lat': la, 'lon': lo})
    P = pd.DataFrame(pts).drop_duplicates('osm_id')
    rows = []
    for r in cams.itertuples():
        dd = dist_m(r.latitude, r.longitude, P.lat, P.lon)
        sub = P[dd <= a.radius].assign(camera_id=r.camera_id, dist_m=dd[dd <= a.radius].round(0))
        rows.append(sub)
    places = pd.concat(rows, ignore_index=True)
    places.to_parquet(SILVER_EXT / 'camera_places.parquet', index=False)
    # ---- walking infrastructure ----
    W = fetch_walk(cams, a.radius)
    walk = []
    for r in cams.itertuples():
        foot = cross = side = 0.0
        for e in W:
            t = e.get('tags', {})
            if e['type'] == 'node':
                if t.get('highway') == 'crossing' and dist_m(r.latitude, r.longitude, e['lat'], e['lon']) <= a.radius:
                    cross += 1
                continue
            g = e.get('geometry') or []
            if len(g) < 2:
                continue
            la = np.array([p['lat'] for p in g]); lo = np.array([p['lon'] for p in g])
            inside = dist_m(r.latitude, r.longitude, la, lo) <= a.radius
            seg_in = inside[1:] & inside[:-1]
            if not seg_in.any():
                continue
            seg = np.hypot(np.diff(la) * 111_320, np.diff(lo) * 111_320 * np.cos(np.radians(r.latitude)))[seg_in].sum()
            if t.get('highway') in {'footway', 'pedestrian', 'path', 'steps', 'living_street'}:
                foot += seg
            if t.get('sidewalk') in {'both', 'left', 'right', 'yes', 'separate'}:
                side += seg * (2 if t.get('sidewalk') == 'both' else 1)
        walk.append({'camera_id': r.camera_id, 'footway_m': round(foot), 'sidewalk_m': round(side), 'crossings': int(cross), 'radius_m': a.radius})
    walk = pd.DataFrame(walk)
    walk.to_parquet(SILVER_EXT / 'camera_walk.parquet', index=False)
    print(f'{len(P):,} named places in radius {a.radius} m; {len(places):,} camera-place pairs')
    print(places.groupby('kind').camera_id.size().to_string())
    print(walk.drop(columns=['camera_id', 'radius_m']).describe().loc[['mean', '50%', 'max']].round(0).to_string())


if __name__ == '__main__':
    sys.exit(main())
