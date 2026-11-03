# External data (web scraping / APIs)

| Source | Method | Output | Rows | Used for |
|---|---|---|---|---|
| Open-Meteo historical weather (ERA5) | REST API | weather_hourly.parquet | 16,800 | rain / temperature vs traffic |
| Open-Meteo air quality (CAMS) | REST API | air_quality_hourly.parquet | 16,800 | PM2.5 vs traffic |
| OpenStreetMap Overpass + Nominatim | REST API (1 batched query + 1 req/s) | camera_roads.parquet | 100 | road class, lanes, district |
| Wikipedia: districts of Bangkok | HTML table scraping | bangkok_districts.parquet | 50 | district population |

* Air4Thai (Pollution Control Department) was tested first: its public history API only serves data from
  2026-09-01 onwards, after the CCTV week (25-31 Aug 2026), so PM2.5 comes from the CAMS model via Open-Meteo.
* Weather grid cells covering the cameras: 9; air-quality grid cells: 5.
* Road class of the cameras: {'primary': 56, 'secondary': 32, 'tertiary': 5, 'motorway': 4, 'trunk': 3}
* Cameras per district (top 5): {'Chatuchak District': 16, 'Dusit District': 13, 'Phra Nakhon District': 10, 'Thon Buri District': 7, 'Din Daeng District': 7}
* Raw responses are cached in data/raw/external/<source>/ with the request URL and time (re-runs are offline).