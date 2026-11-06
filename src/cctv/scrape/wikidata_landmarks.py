"""Source 6 - Wikidata landmarks near the cameras (SPARQL endpoint, free, CC0).

  python -m cctv.scrape.wikidata_landmarks   -> data/silver/external/wikidata_landmarks.parquet

Every Wikidata item with coordinates inside the camera bounding box, with its English / Thai label, what it is (instance of),
and its number of Wikipedia language editions (sitelinks). Sitelinks are used as an open proxy for how well known a place is:
the Grand Palace has dozens, a local shrine none.
"""
import sys

import pandas as pd

from cctv.scrape.common import SILVER_EXT, cached_get, load_cameras

ENDPOINT = 'https://query.wikidata.org/sparql'


def main(argv=None):
    cams = load_cameras(); m = 0.006
    sw, ne = f'Point({cams.longitude.min() - m} {cams.latitude.min() - m})', f'Point({cams.longitude.max() + m} {cams.latitude.max() + m})'
    q = f"""SELECT ?item ?en ?th ?typeLabel ?coord ?links WHERE {{
      SERVICE wikibase:box {{ ?item wdt:P625 ?coord . bd:serviceParam wikibase:cornerSouthWest "{sw}"^^geo:wktLiteral . bd:serviceParam wikibase:cornerNorthEast "{ne}"^^geo:wktLiteral . }}
      ?item wikibase:sitelinks ?links . FILTER(?links >= 1)
      OPTIONAL {{ ?item rdfs:label ?en FILTER(lang(?en) = "en") }}
      OPTIONAL {{ ?item rdfs:label ?th FILTER(lang(?th) = "th") }}
      OPTIONAL {{ ?item wdt:P31 ?type . ?type rdfs:label ?typeLabel FILTER(lang(?typeLabel) = "en") }}
    }}"""
    res = cached_get('wikidata', ENDPOINT, params={'query': q, 'format': 'json'}, timeout=180)
    rows = []
    for b in res['results']['bindings']:
        lon, lat = b['coord']['value'].replace('Point(', '').rstrip(')').split()
        rows.append({'qid': b['item']['value'].rsplit('/', 1)[1], 'name_en': b.get('en', {}).get('value'), 'name_th': b.get('th', {}).get('value'),
                     'type': b.get('typeLabel', {}).get('value'), 'lat': float(lat), 'lon': float(lon), 'sitelinks': int(b['links']['value'])})
    d = pd.DataFrame(rows)
    d = d.groupby('qid').agg(name_en=('name_en', 'first'), name_th=('name_th', 'first'), type=('type', lambda s: '; '.join(sorted({x for x in s if x})[:3])),
                             lat=('lat', 'first'), lon=('lon', 'first'), sitelinks=('sitelinks', 'max')).reset_index()
    d.to_parquet(SILVER_EXT / 'wikidata_landmarks.parquet', index=False)
    print(f'{len(d):,} Wikidata items with >= 1 Wikipedia edition in the camera box; >= 10 editions: {(d.sitelinks >= 10).sum()}')
    print(d.nlargest(12, 'sitelinks')[['name_en', 'type', 'sitelinks']].to_string(index=False))


if __name__ == '__main__':
    sys.exit(main())
