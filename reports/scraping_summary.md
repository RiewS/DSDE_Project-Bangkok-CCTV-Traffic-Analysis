# External data (web scraping / APIs)

| Source | Method | Output | Rows | Used for |
|---|---|---|---|---|
| Open-Meteo historical weather (ERA5) | REST API | weather_hourly.parquet | 16,800 | rain / temperature vs traffic |
| Open-Meteo air quality (CAMS) | REST API | air_quality_hourly.parquet | 16,800 | PM2.5 vs traffic |
| OpenStreetMap Overpass + Nominatim | REST API (1 batched query + 1 req/s) | camera_roads.parquet | 100 | road class, lanes, district |
| Wikipedia: districts of Bangkok | HTML table scraping | bangkok_districts.parquet | 50 | district population |
| OpenStreetMap Overpass: places of interest | REST API (1 batched query) | camera_pois.parquet | 100 | offices, shops, food within 300 m (chapter 2) |
| OpenStreetMap Overpass: trip generators + rail | REST API (1 bounding-box query) | camera_context.parquet | 100 | schools, malls, hospitals, nearest BTS / MRT (chapter 5) |
| OpenStreetMap Overpass: named places + walkways | REST API (2 batched queries) | camera_places.parquet | 3,875 | weekend guide, walk score (chapters 5-6) |
| OpenStreetMap Overpass: walking infrastructure | derived from the walkway query | camera_walk.parquet | 100 | footways, sidewalks, crossings (chapter 5) |
| Wikidata SPARQL: landmarks | SPARQL endpoint (bounding box) | wikidata_landmarks.parquet | 1,834 | famous places near leisure spots (chapter 6) |
| Wikimedia Commons: landmark photos (via Wikidata P18) | MediaWiki API + image download | landmark_images.parquet | 12 | photo + credit for the best-known landmarks (chapter 6) |
| Air4Thai (Pollution Control Dept.): station PM2.5 | REST API (79 stations, 1 req/s) | air4thai_pm25_hourly.parquet | 115,656 | air near walkable blocks (chapter 5) |

* Air4Thai (Pollution Control Department) history only starts on 2026-09-01, after the CCTV week (25-31 Aug 2026): the hourly
  PM2.5 during the CCTV week comes from the CAMS model via Open-Meteo; Air4Thai station PM2.5 (Sep-Oct) describes the *typical* air
  near each camera (Insights chapter 5). Its server omits two Let's Encrypt intermediates, shipped in src/cctv/scrape/certs/.
* Weather grid cells covering the cameras: 9; air-quality grid cells: 5.
* Road class of the cameras: {'primary': 56, 'secondary': 32, 'tertiary': 5, 'motorway': 4, 'trunk': 3}
* Cameras per district (top 5): {'Chatuchak District': 16, 'Dusit District': 13, 'Phra Nakhon District': 10, 'Thon Buri District': 7, 'Din Daeng District': 7}
* Raw responses are cached in data/raw/external/<source>/ with the request URL and time (re-runs are offline).