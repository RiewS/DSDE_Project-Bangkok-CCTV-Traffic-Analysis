"""Source 7 - photos of the best-known landmarks near the cameras (Wikidata P18 -> Wikimedia Commons).

  python -m cctv.scrape.wikidata_images [--top 15]
     -> data/raw/external/landmark_images/<qid>.jpg      (640 px wide thumbnails)
        data/silver/external/landmark_images.parquet     (file, author, licence, Commons page: shown as the photo credit)

Candidates: the landmarks in wikidata_landmarks.parquet that pass cctv.story.landmark_filter, lie within 500 m of a camera and have the most
Wikipedia language editions. Each item's main image (property P18) is looked up on Wikimedia Commons; only freely licensed files are kept.
Author and licence are stored so the dashboard can credit every photo.
"""
import argparse
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

from cctv.scrape.common import RAW_EXT, SILVER_EXT, cached_get, load_cameras
from cctv.story import landmark_filter

WIKIDATA = 'https://www.wikidata.org/w/api.php'
COMMONS = 'https://commons.wikimedia.org/w/api.php'
IMG_DIR = RAW_EXT / 'landmark_images'
# Wikimedia's robot policy asks every client to identify the project and where to reach it (plain 'project/1.0' agents get 403)
WIKIMEDIA_UA = 'dsde-cctv-project/1.0 (https://github.com/RiewS/DSDE_Project-Bangkok-CCTV-Traffic-Analysis; Chulalongkorn University course project 2110531) python-requests'


def download(url, tries=6):
    """GET with back-off: on 429 / 5xx wait for Retry-After (or 10, 20, 40 ... s) and try again"""
    for k in range(tries):
        r = requests.get(url, headers={'User-Agent': WIKIMEDIA_UA}, timeout=90)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get('Retry-After', 10 * 2 ** k)))
            continue
        r.raise_for_status()
        return r.content
    raise RuntimeError(f'could not download {url} after {tries} tries')


def near_any_camera(wd, cams, radius=500):
    keep = np.zeros(len(wd), dtype=bool)
    for r in cams.itertuples():
        d = np.hypot((wd.lat.values - r.latitude) * 111_320, (wd.lon.values - r.longitude) * 111_320 * np.cos(np.radians(r.latitude)))
        keep |= d <= radius
    return wd[keep]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=12)
    a = ap.parse_args(argv)
    cams = load_cameras()
    wd = near_any_camera(landmark_filter(pd.read_parquet(SILVER_EXT / 'wikidata_landmarks.parquet')), cams)
    cand = wd.sort_values('sitelinks', ascending=False).drop_duplicates('name_en').head(a.top)
    ents = cached_get('wikidata', WIKIDATA, params={'action': 'wbgetentities', 'ids': '|'.join(cand.qid), 'props': 'claims', 'format': 'json'})['entities']
    files = {q: e['claims']['P18'][0]['mainsnak']['datavalue']['value'] for q, e in ents.items() if e.get('claims', {}).get('P18')}
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in cand.itertuples():
        if r.qid not in files:
            continue
        title = 'File:' + files[r.qid]
        info = cached_get('commons', COMMONS, params={'action': 'query', 'titles': title, 'prop': 'imageinfo', 'iiprop': 'url|extmetadata', 'iiurlwidth': 640, 'format': 'json'})
        ii = next(iter(info['query']['pages'].values())).get('imageinfo', [{}])[0]
        meta = ii.get('extmetadata', {})
        lic = meta.get('LicenseShortName', {}).get('value', '')
        if not ii.get('thumburl') or not re.search(r'CC|public domain|PD', lic, re.I):      # keep only freely licensed photos
            continue
        path = IMG_DIR / f'{r.qid}.jpg'
        if not path.exists():
            path.write_bytes(download(ii['thumburl']))
            time.sleep(3)                                                               # be polite to upload.wikimedia.org (it answers 429 to bursts)
        strip = lambda x: re.sub(r'<[^>]+>', '', x or '').strip()
        rows.append({'qid': r.qid, 'name_en': r.name_en, 'sitelinks': int(r.sitelinks), 'file': files[r.qid], 'path': str(path.relative_to(RAW_EXT.parent.parent)).replace('\\', '/'),
                     'author': strip(meta.get('Artist', {}).get('value')), 'licence': lic, 'page': ii.get('descriptionurl')})
    out = pd.DataFrame(rows)
    out.to_parquet(SILVER_EXT / 'landmark_images.parquet', index=False)
    print(f'{len(cand)} candidate landmarks, {len(out)} with a freely licensed Commons photo:')
    print(out[['name_en', 'sitelinks', 'licence', 'author']].to_string(index=False))


if __name__ == '__main__':
    sys.exit(main())
