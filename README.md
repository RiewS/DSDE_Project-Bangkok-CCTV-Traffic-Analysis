# Bangkok CCTV Image Analysis — 2110531 DSDE Project (2026/1)

Turns raw Bangkok CCTV images (100 cameras, 25–31 Aug 2026, every 10 min, 61,319 images) into structured traffic data,
analyses temporal / spatial patterns, and presents them in a dashboard.

**Team GGWP:** Chinnakrit Ongsritrakul 6870061721 · Pherawat Puttabucha 6870195121

| Submission | Link |
|---|---|
| Video presentation (15 min) | https://youtu.be/bLTYlTOw6mo |
| Slides (PDF / PPTX) + data and model outputs | [Google Drive: DSDE_Project_CCTV_outputs](https://drive.google.com/drive/folders/1Nqz5PRFNuiPH359ddhSRVwZeoUTjGgte) |
| Raw images (100 cameras) | [Google Drive: 100_cameras](https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni?usp=sharing) |
| Source code | this repository |

Slides (copy in repo): [slides/](slides/) · How to record the video (Thai): [docs/recording_guide.md](docs/recording_guide.md) · Progress summary for the team (Thai): [docs/progress_th.md](docs/progress_th.md) · Slide outline: [docs/slides_outline.md](docs/slides_outline.md) · Figures: [reports/figures/](reports/figures/) · To-do & improvements: [docs/todo_improvements.md](docs/todo_improvements.md)

## Pipeline status
| Step | Module | Output | Status |
|---|---|---|---|
| Ingest images | `python -m cctv.ingest` | `data/bronze/cameras.parquet`, `images.parquet` | done |
| Image QC | `python -m cctv.qc` | `data/bronze/images_qc.parquet`, [reports/qc/](reports/qc/qc_summary.md) | done |
| Web scraping | `python -m cctv.scrape.run_all` | `data/silver/external/*.parquet`, [reports/scraping_summary.md](reports/scraping_summary.md) | done |
| Evaluation set | hand-labelled, `labeling/eval_set/` | 100 images (1 per camera, 20 night), 1,153 boxes | done |
| Teacher model | [notebooks/train_teacher_kaggle.ipynb](notebooks/train_teacher_kaggle.ipynb) (Kaggle, 2×T4) | [reports/eval/teacher.md](reports/eval/teacher.md) | done |
| Pseudo-labels | `python -m cctv.pseudo_label` | `data/silver/pseudo_labels.csv`, [reports/pseudo_labels.md](reports/pseudo_labels.md) | done |
| Student model + detect all images | [notebooks/train_student_kaggle.ipynb](notebooks/train_student_kaggle.ipynb) (5.9 h, 2×T4) | `all_pred.parquet` (61,319 images), [reports/eval/student.md](reports/eval/student.md) | done |
| Aggregate + enrich | `python -m cctv.aggregate <all_pred.parquet> --conf 0.2` | `data/silver/image_counts.parquet`, `data/gold/camera_hour.parquet`, `data/gold/cctv.duckdb`, [reports/gold_summary.md](reports/gold_summary.md) | done: student, conf 0.2, 60,221 images, 10,580 camera-hours |
| DS analyses | `python -m cctv.analysis` | k-means camera clusters (daily traffic shape, k by silhouette), anomalous camera-hours (robust z), peak hours with camera-bootstrap CIs, rain effect (OLS with camera + hour + date fixed effects, clustered SE); `data/gold/camera_clusters.parquet`, `anomalies.parquet`, [reports/analysis.md](reports/analysis.md) | done (student data) |
| Orchestration | Airflow DAG `cctv_pipeline` ([airflow/](airflow/dags/cctv_pipeline.py), how to run: [airflow/README.md](airflow/README.md)): `cd airflow && docker compose up -d --build` → http://localhost:8080 (local login admin / admin) | check_raw → ingest → qc; scrape ×3 → summary; get_predictions → evaluate; → aggregate → validate_gold (8 data-quality checks) → analyze | done, full run `student_full_1` passed (12 tasks) |
| Dashboard V2 | `streamlit run app/dashboard.py` | 7 tabs: overview, **insights** (a storyline: key takeaways, then 8 chapters in 3 acts: who and where, when, what to do, each naming the scraped data it uses), map, camera, patterns, factors, data & model | done (student data) |
| Dashboard V1 | `streamlit run app/dashboard_v1.py --server.port 8502` | the original 6 tabs (git tag `v1`), kept for comparison | done |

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

## Known limitations
1. **Detection quality is moderate.** Student mAP@50 0.23 (8 classes) / 0.26 (4 groups), up about 30% from the teacher;
   mAP@30 0.42 (4 groups). Part of the gap is label style (hand-drawn boxes are ~1.5× larger than model boxes).
   Small far-away vehicles are still the main miss.
2. **Pickup is predicted as Car** (val AP 0.24); Tuktuk / Songthaew are rare. → analyse by the 4 groups, state it in the slides.
3. **Under-counting.** Full run (no TTA, conf 0.2): count MAE 2.9 vehicles / image (true mean 11.5), bias −1.3,
   correlation 0.85 → trends are usable; a count calibration on the eval set would remove the bias.
4. **Night hours (19–21).** Traffic drops sharply after 18:00; part of the drop may be the detector at night.

Possible future improvements: [docs/todo_improvements.md](docs/todo_improvements.md)

## Model results (100 hand-labelled project images)
| | Teacher | Student | Student, no TTA (used for the full run) |
|---|---|---|---|
| mAP@50, 8 classes | 0.179 | **0.227** | 0.209 |
| mAP@50, 4 groups | 0.201 | **0.261** | 0.212 |
| mAP@30, 4 groups | 0.367 | **0.422** | 0.375 |
| count MAE per image (best conf) | 3.21 | 2.91 | **2.88** (conf 0.2) |
| count correlation | 0.834 | **0.859** | 0.850 |

Insights draft (Thai): [docs/insights_draft.md](docs/insights_draft.md)

## Gold layer (camera x hour)
A snapshot shows the vehicles *in view* at one moment (a density, not a flow), so each camera-hour is the mean over its
snapshots (about 6 per hour). Columns: mean vehicles in view (total + 4 groups), PCU, PCU per lane (OSM lanes),
`rel_index` = PCU / the camera's 90th-percentile PCU (comparable across cameras with different zoom),
motorcycle / heavy share, weather (rain, temperature), PM2.5, road class, district.
DuckDB views: `v_hourly_profile`, `v_camera_peaks`, `v_rain_effect`, `v_district_hour`.
PCU weights are an assumption: Car/Van/Pickup 1, Motorcycle 0.33, Bus 2, Truck 2.5, Tuktuk 0.75, Songthaew 1.5.

## Data
* Model weights, predictions and gold tables: **[Drive: DSDE_Project_CCTV_outputs](https://drive.google.com/drive/folders/1Nqz5PRFNuiPH359ddhSRVwZeoUTjGgte)** → `cctv_project_outputs.zip`, unzip inside the project folder (134 MB)
* Raw images: download from **[Google Drive](https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni?usp=sharing)**
  and put them at `data/raw/cctv_images/<camera_id>/*.jpg` and `data/raw/cctv_info.csv` (not in git, 1.6 GB)
* External sources: Open-Meteo (weather, air quality), OpenStreetMap (roads, districts), Wikipedia (district population).
  Raw responses are cached in `data/raw/external/`.
