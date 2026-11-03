"""Run every scraper and write a short summary (reports/scraping_summary.md).

  python -m cctv.scrape.run_all
"""
import sys

import pandas as pd

from cctv import config
from cctv.scrape import openmeteo, osm, wikipedia_districts
from cctv.scrape.common import SILVER_EXT


def main():
    openmeteo.main()
    osm.main()
    wikipedia_districts.main()
    write_summary()


def write_summary():
    """reports/scraping_summary.md from the scraped tables (also a separate Airflow task after the 3 scrapers)"""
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
             '', '* Air4Thai (Pollution Control Department) was tested first: its public history API only serves data from',
             '  2026-09-01 onwards, after the CCTV week (25-31 Aug 2026), so PM2.5 comes from the CAMS model via Open-Meteo.',
             f'* Weather grid cells covering the cameras: {w[["grid_lat", "grid_lon"]].drop_duplicates().shape[0]}; '
             f'air-quality grid cells: {a[["grid_lat", "grid_lon"]].drop_duplicates().shape[0]}.',
             f'* Road class of the cameras: {r.road_class.value_counts().to_dict()}',
             f'* Cameras per district (top 5): {r.district_en.value_counts().head(5).to_dict()}',
             '* Raw responses are cached in data/raw/external/<source>/ with the request URL and time (re-runs are offline).']
    (config.REPORTS / 'scraping_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main())
