# Bangkok CCTV Image Analysis — 2110531 DSDE Project (2026/1)

Turns raw Bangkok CCTV images (100 cameras, 25–31 Aug 2026, every 10 min, 61,319 images) into structured traffic data,
analyses temporal / spatial patterns, and presents them in a dashboard.

Progress summary for the team (Thai): [docs/progress_th.md](docs/progress_th.md) · Slide outline: [docs/slides_outline.md](docs/slides_outline.md) · Figures: [reports/figures/](reports/figures/) · To-do & improvements: [docs/todo_improvements.md](docs/todo_improvements.md)

## Pipeline status
| Step | Module | Output | Status |
|---|---|---|---|
| Ingest images | `python -m cctv.ingest` | `data/bronze/cameras.parquet`, `images.parquet` | done |
| Image QC | `python -m cctv.qc` | `data/bronze/images_qc.parquet`, [reports/qc/](reports/qc/qc_summary.md) | done |
| Web scraping | `python -m cctv.scrape.run_all` | `data/silver/external/*.parquet`, [reports/scraping_summary.md](reports/scraping_summary.md) | done |
| Evaluation set | hand-labelled, `labeling/eval_set/` | 100 images (1 per camera, 20 night), 1,153 boxes | done |
| Teacher model | [notebooks/train_teacher_kaggle.ipynb](notebooks/train_teacher_kaggle.ipynb) (Kaggle, 2×T4) | [reports/eval/teacher.md](reports/eval/teacher.md) | done |
| Pseudo-labels | `python -m cctv.pseudo_label` | `data/silver/pseudo_labels.csv`, [reports/pseudo_labels.md](reports/pseudo_labels.md) | done |
| Student model + detect all images | [notebooks/train_student_kaggle.ipynb](notebooks/train_student_kaggle.ipynb) | `all_pred.parquet` | running |
| Aggregate + enrich | `python -m cctv.aggregate <all_pred.parquet> --conf 0.3` | `data/silver/image_counts.parquet`, `data/gold/camera_hour.parquet`, `data/gold/cctv.duckdb`, [reports/gold_summary.md](reports/gold_summary.md) | code done, tested on teacher predictions; rerun on student |
| DS analyses | `python -m cctv.analysis` | k-means camera clusters (daily traffic shape, k by silhouette), anomalous camera-hours (robust z), peak hours with camera-bootstrap CIs, rain effect (OLS with camera + hour + date fixed effects, clustered SE); `data/gold/camera_clusters.parquet`, `anomalies.parquet`, [reports/analysis.md](reports/analysis.md) | done (on teacher test data) |
| Orchestration | Airflow DAG `cctv_pipeline` ([airflow/](airflow/dags/cctv_pipeline.py)): `cd airflow && docker compose up -d --build` → http://localhost:8080 (local login admin / admin) | check_raw → ingest → qc; scrape ×3 → summary; get_predictions → evaluate; → aggregate → validate_gold (8 data-quality checks) → analyze | done, test run passed |
| Dashboard | `streamlit run app/dashboard.py` | 6 tabs: overview, map, camera, patterns (clusters + anomalies), factors, data & model | done (on teacher test data) |

Run any step with `PYTHONPATH=src` from this folder (conda env `dsde`, see `requirements.txt`).

## Vehicle detection (a new model, no midterm weights)
The project cameras differ from the midterm cameras (100 new cameras, darker and lower contrast), so the model is trained by
**self-training**:

1. **Teacher**: YOLO26m from COCO weights, trained on the labelled midterm images plus domain-matched photometric copies
   (lower contrast, darker gamma, blur, JPEG noise). Validation on 3 held-out midterm cameras: mAP@50 0.51.
2. **Pseudo-labels**: the teacher labels 6,000 project images (60 per camera, spread over the day). Boxes with
   confidence ≥ 0.4 become labels (56,621 boxes); uncertain boxes (0.15–0.4) are greyed out in the image.
3. **Student**: YOLO26m from COCO weights again, trained on the midterm labels + pseudo-labelled project images,
   then run on all 61k project images.

Both models are scored on the 100 hand-labelled project images (`python -m cctv.evaluate <pred.csv> --name <model>`):
mAP@50 / mAP@30 for 8 classes and 4 analysis groups (car-like, motorcycle, heavy, small public transport),
and the per-image count error. The hand-drawn boxes are looser than the model's boxes, so mAP@30 is also reported.

## Open issues (status 3 Nov 2026) — please review
1. **Low score on the 100 hand-labelled images.** Teacher mAP@50 0.18 / mAP@30 0.27 (8 classes), 0.20 / 0.37 (4 groups).
   Part of it is label style (hand-drawn boxes are about 1.5× larger than the model's boxes), part is real domain shift:
   small far-away vehicles are found only 18% of the time. If the student does not improve, options are a second
   self-training round (student becomes the teacher) or different thresholds.
2. **Pickup is predicted as Car.** Pickup is 7% of the hand labels but only 0.9% of the pseudo-labels; Tuktuk / Songthaew
   are very rare. → analyse by the 4 groups and state this limitation in the slides.
3. **Under-counting.** At confidence 0.4 the teacher misses about 3 of 11.5 vehicles per image; count correlation is 0.83,
   so trends per hour / camera are usable. → pick the threshold with the lowest count error, or calibrate counts on the eval set.
4. **Not started yet:** count calibration,
   slides + 15-min video.
5. **Admin:** confirm the group on myCourseVille (deadline was 31 Oct).

## Gold layer (camera x hour)
A snapshot shows the vehicles *in view* at one moment (a density, not a flow), so each camera-hour is the mean over its
snapshots (about 6 per hour). Columns: mean vehicles in view (total + 4 groups), PCU, PCU per lane (OSM lanes),
`rel_index` = PCU / the camera's 90th-percentile PCU (comparable across cameras with different zoom),
motorcycle / heavy share, weather (rain, temperature), PM2.5, road class, district.
DuckDB views: `v_hourly_profile`, `v_camera_peaks`, `v_rain_effect`, `v_district_hour`.
PCU weights are an assumption: Car/Van/Pickup 1, Motorcycle 0.33, Bus 2, Truck 2.5, Tuktuk 0.75, Songthaew 1.5.

## Data
* Raw images: download from **[Google Drive](https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni?usp=sharing)**
  and put them at `data/raw/cctv_images/<camera_id>/*.jpg` and `data/raw/cctv_info.csv` (not in git, 1.6 GB)
* External sources: Open-Meteo (weather, air quality), OpenStreetMap (roads, districts), Wikipedia (district population).
  Raw responses are cached in `data/raw/external/`.
