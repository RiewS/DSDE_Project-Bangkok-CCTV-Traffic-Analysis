> **Update 16 Nov 2026: superseded.** The blockers below are resolved (student run, gold on 61k images, Insights tab, Airflow 18 tasks all pass). Slides exist (`slides/`, deck link in `docs/recording_guide.md`). What is left and how to record: **[docs/recording_guide.md](recording_guide.md)**.

# Video readiness check (3 Nov 2026)

Checked against `2110531_2026s1_Project_Grad.pdf` (slides 6-10) and the repo state at commit `505e8ed`.

**Verdict: not ready to record yet.** The pipeline, scraping, QC, Airflow and dashboard code exist, but every number and
dashboard view is still from the *teacher* model on 6,000 images. Record after the student results are in (A1 in `todo_improvements.md`).

## What the video must contain (PDF slide 9) vs. what we have

| Requirement | Status | Evidence / gap |
|---|---|---|
| 15 min, YouTube unlisted/public, quality is a key factor | not started | script: `docs/video_script.md` |
| 1. Explain the data, incl. additional sources | ready | 61,319 imgs / 100 cams; Open-Meteo x2, OSM, Wikipedia (`reports/scraping_summary.md`) |
| 2. Each required component + diagram of how they connect + analysis results | partly | diagrams ready (`01_architecture`, `02_airflow_dag`, `03_self_training`); results are teacher-only |
| 3. Demo of interesting results | blocked | dashboard needs gold data built from the student predictions; no Insights tab |
| Component 1 Data Engineering (not counting scraping) | ready | ingest, QC, medallion layers, DuckDB, Airflow DAG with 8-check gate |
| Component 2 Data Science | ready (rerun needed) | k-means clusters, robust-z anomalies, bootstrap peaks, FE rain regression |
| Component 3 BI dashboard | ready (rerun needed) | Streamlit, 6 tabs |
| Component 4 Insights | not started | needs final numbers; D1 Insights tab is open |
| Source code + slides PDF + Drive link (viewer: anyone) | slides missing | no deck yet; Drive upload (A6) open |
| Share in Discord `#project-showroom` with short description | not done | A7 |
| Group created in MCV (due 31 Oct) | unconfirmed | A8, **past due, check now** |

## Blockers, in order

1. **Student model result** (Kaggle, expected ~19:00-20:00 on 3 Nov). Needed for: teacher-vs-student table, `all_pred.parquet`, gold on all 61k images.
2. **Nothing runnable on this machine:** no `data/` folder, no `streamlit` installed, no Docker on PATH, no Kaggle CLI. The demo has to be recorded on a machine that has
   the raw images + gold (`data/gold/cctv.duckdb`, `data/bronze/images_qc.parquet`, `data/silver/*`) and Docker Desktop for Airflow.
3. **Slides PDF** (outline exists, 12 figures exist, 4 screenshots exist, dashboard/Airflow re-captures needed after the student run).
4. **Insights** (3-5 statements with numbers) from the final `reports/analysis.md`.
5. GitHub repo is private; PDF asks for source code. Make it public (A9) or put a zip on Drive.
6. `git fetch` from this machine failed (no GitHub credentials), so I could not confirm that `origin/main` matches the local copy.

## Content risks to handle on camera (be upfront, it scores better than hiding)

* Teacher mAP@50 is only 0.18 (8 classes) / 0.20 (4 groups); small far vehicles found 18%. Say why (loose hand boxes, domain shift) and show that
  the count correlation is 0.83, which is what the analysis uses. If the student is not better, say so and show count calibration (B4).
* Counts are *density in view*, not flow; PCU weights are assumptions.
* Rain effect: all CIs cross 0 on teacher data. Do **not** claim rain reduces traffic unless the student data gives a CI that excludes 0.
* Peak hours on teacher data (weekday AM 7h, PM 16h, camera-bootstrap 90% range 7-11 and 16-17) are provisional.
* Only one week of data, so no seasonality claims.

## Re-record checklist (after the student finishes)

1. Download `all_pred.parquet` (+ `best.pt`) from the Kaggle output.
2. `PYTHONPATH=src python -m cctv.evaluate <student_pred.csv> --name student` then compare with `reports/eval/teacher.md`.
3. `PYTHONPATH=src python -m cctv.aggregate all_pred.parquet --conf <best conf>` then `python -m cctv.analysis`.
4. Trigger the Airflow DAG once (`cctv_pipeline`), screenshot Graph, Grid and `validate_gold` log.
5. `streamlit run app/dashboard.py`, click through the demo in `docs/video_script.md` once without recording.
6. Update every ⏳ number in the script from `reports/*.md`.
7. Record, upload to YouTube (unlisted), open the link in a private window to confirm it plays.
8. Share Drive folder as "Anyone with the link: Viewer", test it in a private window, submit on MCV, post in Discord.
