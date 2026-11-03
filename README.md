# Bangkok CCTV Image Analysis — 2110531 DSDE Project (2026/1)

Turns raw Bangkok CCTV images (100 cameras, 25–31 Aug 2026, every 10 min) into structured traffic data,
analyses temporal / spatial patterns, and presents them in a dashboard.

## Pipeline status
| Step | Module | Output | Status |
|---|---|---|---|
| Ingest images | `python -m cctv.ingest` | `data/bronze/cameras.parquet`, `images.parquet` | done |
| Image QC | `python -m cctv.qc` | `data/bronze/images_qc.parquet`, `reports/qc/` | done |
| Web scraping | `python -m cctv.scrape.run_all` | `data/silver/external/*.parquet`, `reports/scraping_summary.md` | done |
| Vehicle detection (new model) | Kaggle notebook | `data/silver/detections.parquet` | todo |
| Aggregate + enrich | | `data/gold/` (DuckDB) | todo |
| Orchestration | Airflow DAG | | todo |
| Dashboard | Streamlit | | todo |

Run any step with `PYTHONPATH=src` from this folder (conda env `dsde`, see `requirements.txt`).

## Data
* `data/raw/cctv_images/<camera_id>/*.jpg`, `data/raw/cctv_info.csv` (from the course Google Drive, not in git)
* External sources: Open-Meteo (weather, air quality), OpenStreetMap (roads, districts), Wikipedia (district population).
  Raw responses are cached in `data/raw/external/`.
