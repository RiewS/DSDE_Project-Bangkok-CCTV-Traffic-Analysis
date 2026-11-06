"""Run every scraper and write a short summary (reports/scraping_summary.md).

  python -m cctv.scrape.run_all
"""
import inspect
import sys

import pandas as pd

from cctv import config
from cctv.scrape import air4thai, openmeteo, osm, osm_context, osm_places, osm_pois, wikidata_images, wikidata_landmarks, wikipedia_districts
from cctv.scrape.common import SILVER_EXT

# name -> module; the Airflow DAG runs one task per entry (scrape.<name>)
SCRAPERS = {'weather_air': openmeteo, 'osm_roads': osm, 'wikipedia': wikipedia_districts, 'osm_pois': osm_pois, 'osm_context': osm_context,
            'osm_places': osm_places, 'wikidata': wikidata_landmarks, 'wikidata_images': wikidata_images, 'air4thai': air4thai}


def run_one(name):
    """run one scraper; argparse-based ones get an empty argv so they never read the caller's (e.g. Airflow's) command line"""
    m = SCRAPERS[name]
    return m.main([]) if inspect.signature(m.main).parameters else m.main()


def main():
    for name in SCRAPERS:
        run_one(name)
    write_summary()


def extra_rows():
    """table rows for the scrapers added for the Insights storyline (skipped if not scraped yet)"""
    spec = [('OpenStreetMap Overpass: places of interest', 'REST API (1 batched query)', 'camera_pois.parquet', 'offices, shops, food within 300 m (chapter 2)'),
            ('OpenStreetMap Overpass: trip generators + rail', 'REST API (1 bounding-box query)', 'camera_context.parquet', 'schools, malls, hospitals, nearest BTS / MRT (chapter 5)'),
            ('OpenStreetMap Overpass: named places + walkways', 'REST API (2 batched queries)', 'camera_places.parquet', 'weekend guide, walk score (chapters 5-6)'),
            ('OpenStreetMap Overpass: walking infrastructure', 'derived from the walkway query', 'camera_walk.parquet', 'footways, sidewalks, crossings (chapter 5)'),
            ('Wikidata SPARQL: landmarks', 'SPARQL endpoint (bounding box)', 'wikidata_landmarks.parquet', 'famous places near leisure spots (chapter 6)'),
            ('Wikimedia Commons: landmark photos (via Wikidata P18)', 'MediaWiki API + image download', 'landmark_images.parquet', 'photo + credit for the best-known landmarks (chapter 6)'),
            ('Air4Thai (Pollution Control Dept.): station PM2.5', 'REST API (79 stations, 1 req/s)', 'air4thai_pm25_hourly.parquet', 'air near walkable blocks (chapter 5)')]
    rows = []
    for name, how, fn, use in spec:
        if (SILVER_EXT / fn).exists():
            rows.append(f'| {name} | {how} | {fn} | {len(pd.read_parquet(SILVER_EXT / fn)):,} | {use} |')
    return rows


def write_summary():
    """reports/scraping_summary.md from the scraped tables (also a separate Airflow task after the scrapers)"""
    w = pd.read_parquet(SILVER_EXT / 'weather_hourly.parquet')
    a = pd.read_parquet(SILVER_EXT / 'air_quality_hourly.parquet')
    r = pd.read_parquet(SILVER_EXT / 'camera_roads.parquet')
    d = pd.read_parquet(SILVER_EXT / 'bangkok_districts.parquet')
    lines = ['# External data (web scraping / APIs)', '',
             '| Source | Method | Output | Rows | Used for |', '|---|---|---|---|---|',
             f'| Open-Meteo historical weather (ERA5) | REST API | weather_hourly.parquet | {len(w):,} | rain / temperature vs traffic |',
             f'| Open-Meteo air quality (CAMS) | REST API | air_quality_hourly.parquet | {len(a):,} | PM2.5 vs traffic |',
             f'| OpenStreetMap Overpass + Nominatim | REST API (1 batched query + 1 req/s) | camera_roads.parquet | {len(r):,} | road class, lanes, district |',
             f'| Wikipedia: districts of Bangkok | HTML table scraping | bangkok_districts.parquet | {len(d):,} | district population |',
             *extra_rows(),
             '', '* Air4Thai (Pollution Control Department) history only starts on 2026-09-01, after the CCTV week (25-31 Aug 2026): the hourly',
             '  PM2.5 during the CCTV week comes from the CAMS model via Open-Meteo; Air4Thai station PM2.5 (Sep-Oct) describes the *typical* air',
             "  near each camera (Insights chapter 5). Its server omits two Let's Encrypt intermediates, shipped in src/cctv/scrape/certs/.",
             f'* Weather grid cells covering the cameras: {w[["grid_lat", "grid_lon"]].drop_duplicates().shape[0]}; '
             f'air-quality grid cells: {a[["grid_lat", "grid_lon"]].drop_duplicates().shape[0]}.',
             f'* Road class of the cameras: {r.road_class.value_counts().to_dict()}',
             f'* Cameras per district (top 5): {r.district_en.value_counts().head(5).to_dict()}',
             '* Raw responses are cached in data/raw/external/<source>/ with the request URL and time (re-runs are offline).']
    (config.REPORTS / 'scraping_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main())
