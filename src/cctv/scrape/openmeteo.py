"""Source 1 - Open-Meteo (https://open-meteo.com, free API, no key).

  python -m cctv.scrape.openmeteo   -> data/silver/external/weather_hourly.parquet
                                       data/silver/external/air_quality_hourly.parquet

* Historical weather (ERA5 reanalysis): temperature, humidity, precipitation, rain, cloud cover, wind, weather code.
* Air quality (CAMS): PM2.5, PM10, CO, NO2. Air4Thai (Pollution Control Dept.) was tried first, but its public
  history API only returns data from 2026-09-01 onwards, after the CCTV period (25-31 Aug 2026).
Values are requested at every camera's coordinates and returned per camera (cameras in the same model grid cell
share values; the grid cell centre is kept as grid_lat / grid_lon).
"""
import sys

import pandas as pd

from cctv.scrape.common import SILVER_EXT, cached_get, load_cameras

START, END = '2026-08-25', '2026-08-31'
WEATHER_VARS = ['temperature_2m', 'relative_humidity_2m', 'precipitation', 'rain', 'cloud_cover', 'wind_speed_10m', 'weather_code']
AIR_VARS = ['pm2_5', 'pm10', 'carbon_monoxide', 'nitrogen_dioxide']


def _fetch(source, url, cams, variables, batch=50):
    frames = []
    for i in range(0, len(cams), batch):
        part = cams.iloc[i:i + batch]
        res = cached_get(source, url, params={
            'latitude': ','.join(f'{v:.5f}' for v in part.latitude), 'longitude': ','.join(f'{v:.5f}' for v in part.longitude),
            'start_date': START, 'end_date': END, 'hourly': ','.join(variables), 'timezone': 'Asia/Bangkok'})
        res = res if isinstance(res, list) else [res]
        for cam, r in zip(part.camera_id, res):
            h = pd.DataFrame(r['hourly'])
            h['camera_id'] = cam
            h['grid_lat'], h['grid_lon'] = r['latitude'], r['longitude']
            frames.append(h)
    df = pd.concat(frames, ignore_index=True)
    df['time'] = pd.to_datetime(df['time'])
    return df.rename(columns={'time': 'ts_hour'})


def main():
    cams = load_cameras()
    w = _fetch('open_meteo_weather', 'https://archive-api.open-meteo.com/v1/archive', cams, WEATHER_VARS)
    w.to_parquet(SILVER_EXT / 'weather_hourly.parquet', index=False)
    a = _fetch('open_meteo_air', 'https://air-quality-api.open-meteo.com/v1/air-quality', cams, AIR_VARS)
    a.to_parquet(SILVER_EXT / 'air_quality_hourly.parquet', index=False)
    print(f'weather: {len(w):,} rows, {w.camera_id.nunique()} cameras, {w[["grid_lat", "grid_lon"]].drop_duplicates().shape[0]} grid cells, '
          f'rain hours > 0.5 mm: {(w.precipitation > 0.5).sum() // w.camera_id.nunique()} per camera (avg)')
    print(f'air quality: {len(a):,} rows, {a[["grid_lat", "grid_lon"]].drop_duplicates().shape[0]} grid cells, '
          f'PM2.5 range {a.pm2_5.min():.1f}-{a.pm2_5.max():.1f} ug/m3')


if __name__ == '__main__':
    sys.exit(main())
