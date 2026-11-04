# 15-minute video: script, demo run-sheet, recording setup

Timing follows `docs/slides_outline.md` (18 slides, about 15:00). Target 14:30-14:50 so the cut stays under 15:00.
⏳ = replace with the final value from `reports/` after the student run. Facts already in `reports/` are filled in.
Speaking pace: about 130 words/min, so the budget is about 1,900 words in total. Split speakers by section if there are 2-3 of you.

## Script

**1. Title (0:20)**
"Hello, we are <names>, <IDs>. Our project for 2110531 turns raw Bangkok CCTV images into structured traffic data, analyses it, and shows it in a dashboard."

**2. Problem and goal (0:40)**
"Bangkok has thousands of traffic cameras, but they give pictures, not numbers. Our question: when and where is traffic dense, which vehicles, and what factors such as rain or road type go with it?"

**3. Data (0:40)**
"The raw data is 61,319 images from 100 BMA cameras, 25 to 31 August 2026, about one image every 10 minutes between 06:00 and 21:00. Cameras differ in angle, zoom, lighting and night quality. We added external data from three sources, which I show shortly."

**4. Architecture (1:00)** (`01_architecture.png`)
"We use a medallion layout. Bronze: the images indexed with QC flags. Silver: per-image vehicle counts and the scraped data. Gold: a camera-by-hour table in DuckDB that the dashboard reads. Airflow runs it end to end. The next four sections follow the four required components."

### Component 1: Data engineering

**5. Cleansing / QC (1:00)** (`08_qc_overview.png`, `qc_flag_examples.png`)
"We read every image and computed size, brightness, contrast and a hash. We flag 537 placeholder or test images, 599 frozen frames, and 515 low-contrast or no-signal frames. 98.2% of images are usable. We also found a system outage on 27 August between 06:00 and 08:50."

**6. Availability (0:30)** (`availability_heatmap.png`)
"This heat map shows which camera has images at which time. It is why camera-hours with fewer than 3 snapshots get a `low_coverage` flag instead of being trusted."

**7. Web scraping (0:45)** (`05_scraping_sources.png`)
"Four endpoints, three kinds of information: Open-Meteo weather and Open-Meteo air quality through APIs, OpenStreetMap for road class, lanes and district, and a Wikipedia HTML table for district population. Responses are cached, so reruns work offline. We first tried Air4Thai, but its history only starts on 1 September, after our week, so PM2.5 comes from the CAMS model."
*(Scraping is a separate required task, not Component 1. Say it as "additional data", not as DE.)*

**8. Workflow, Airflow (1:00)** (`02_airflow_dag.png`, then live Airflow Graph/Grid)
"The DAG `cctv_pipeline` has 11 tasks: check raw, ingest, QC; three scrapers in parallel with retries; get predictions, evaluate, aggregate, then a data-quality gate with 8 checks, then analysis. Tasks are idempotent. If the gate fails, nothing reaches the dashboard."

### Component 2: Data science

**9. Why a new model (0:45)** (`04_domain_shift.png`)
"The course rule is no reuse of midterm weights, and the new cameras are darker and lower in contrast: brightness 132 to 115, contrast 60 to 47. So we train a new detector."

**10. Self-training (1:15)** (`03_self_training.png`, `06_pseudo_label_example.png`)
"Teacher: YOLO26m from COCO weights, trained on midterm labels plus copies darkened and blurred to look like the new cameras. The teacher labelled 6,000 project images; boxes with confidence at least 0.4 became 56,621 labels, uncertain boxes are greyed out so they do not teach 'background'. Student: a fresh YOLO26m trained on midterm labels plus those pseudo-labels, then run on all 61k images."

**11. Evaluation (1:15)** (`07_labels_vs_model.png` + table)
"We hand-labelled 100 images, one per camera, 20 at night, 1,153 boxes, never used for training. Teacher: mAP@50 0.18 for 8 classes, 0.20 for 4 groups. Part of that is label style, our boxes are 1.5 times larger than the model's, so we also report mAP@30. Student: ⏳ mAP@50 ⏳ / mAP@30 ⏳. What the analysis needs is the count per image: correlation 0.83 and mean error 3.2 vehicles on about 11.5 at confidence 0.2 for the teacher; student ⏳. Known limits: pickups are predicted as cars, tuk-tuk and songthaew are rare, so we analyse four groups."

**12. From boxes to traffic (0:45)**
"One image is a snapshot, so it measures density, not flow. We average about 6 snapshots per camera-hour, convert vehicles to PCU (car 1, motorcycle 0.33, bus 2, truck 2.5; these weights are an assumption), and use `rel_index` = PCU divided by that camera's own 90th percentile, so zoomed-in and zoomed-out cameras are comparable."

**13. Patterns (1:00)** (`13_camera_clusters.png`, `14_anomalies.png`)
"K-means on each camera's daily shape, k chosen by silhouette: two clusters, silhouette 0.28, so weak structure; the groups overlap. Robust z-scores flag camera-hours that are unusual for that camera and hour: 88 of 7,096, 72 busier and 16 quieter than usual. Friday 28 August stands out with 34 of them, all busier. The Khlong Thom fire started after our data ends, so it cannot explain that."
*(Silhouette is below 0.25-0.3: say "weak structure". Do not oversell clusters.)*

### Component 3: BI dashboard

**14. Dashboard demo (2:00)** — live screen recording, see run-sheet below.

### Component 4: Insights

**15. When: the evening peak is a bump, the morning has none (0:40)** (Insights tab, weekday chart)
"Weekday traffic peaks at 17:00. The index there is 0.77, only about 15% above the midday plateau, and 12% without Friday, so it is a bump, not a spike. It is the peak on four of five weekdays, on rainy and dry afternoons alike, using our scraped Open-Meteo weather. The morning has no clear peak: 07:00 to 11:00 is flat, 0.64 to 0.68. We also checked whether the scraped road and shop data explain which cameras peak in the evening. They do not, so we can say when, not why."

**16. What: weekdays are motorcycles, weekends are cars (0:50)** (Insights tab, bars + scatter)
"The biggest weekday-weekend difference is the vehicle mix. Same camera, 9 to 5: weekend car traffic is 0.97 of a weekday, motorcycles 0.71, buses and trucks 0.65. Motorcycles fall more than cars at 91% of cameras. It is not the weather: in dry hours only it is 0.97, 0.76 and 0.68, and rain itself trims traffic by only 3 to 4%. With scraped OpenStreetMap data, wider roads lose more motorcycles; shops and food places add nothing. The detector sees only a share of motorcycles, but the same share on both kinds of day, so the real gap is if anything larger."

**17. Where: commuter corridors vs leisure destinations (0:45)** (Insights tab, map)
"Weekend over weekday traffic for each camera. The median road keeps 89%. Commuter corridors such as Narathiwas and Vibhavadi lose a third to a half. Destination roads hold or grow: Aoo Tong Nok 1.27, Chatuchak Park, Siam. In the scraped OpenStreetMap data, leisure cameras have more food places nearby but not significantly; road width is the clearer sign. It is one weekend only, so we name only the strongest cameras."

**18. Limits and next (0:45)**
"Our hand boxes are loose, and at night the model finds only 61% of vehicles, so our findings use daytime hours and compare each camera with itself. PCU weights are assumptions, but seven weight sets give the same peak. It is one week, with one weekend. The scraped data explain little: rain accounts for half a percent of what is left, and road and shop data together cannot predict how a camera behaves. They were needed to rule things out. One idea failed: that the two sides of a road swap which is busier. Random camera pairs do it 40% of the time, so we dropped it. Next: more labels, tracking to measure flow, real-time data."

**19. Summary and links (0:15)**
"Code on GitHub, data and slides on Drive. Thank you."

## Dashboard demo run-sheet (2:00, rehearse first)

Start `streamlit run app/dashboard.py` before recording. Browser zoom 110%, hide bookmarks bar. Keep the mouse slow.

| Time | Tab | Say / do |
|---|---|---|
| 0:00 | Overview | "Traffic over the day, and the vehicle mix." Point to the evening bump. (0:15) |
| 0:15 | **Insights** | Section 1: click "dry hours only", hover one dot below the diagonal. Section 2: point at 17:00 and the flat morning. Section 3: click Aoo Tong Nok on the map. Section 4: one sentence, "the one finding that comes from scraped data alone: blocks with more food places have a lunch bump". Point at the closing line on what the scraped data could not do. (0:55) |
| 1:10 | Map | Evening hour, one sentence on which areas are darker. (0:15) |
| 1:25 | Camera | Pick the pre-chosen camera; show the hourly chart and the real image with boxes. Say what the model detected vs. misses. (0:25) |
| 1:50 | Patterns / Factors | One sentence each, no demo: "clusters and unusual hours; rain, PM2.5 and road class". (0:08) |
| 1:58 | Data & model | One sentence: QC share and model scores are in the app too. |

Every chart is a chart (no tables); the only tables are in collapsed panels. If time is short, drop the Map step.

Pre-pick the demo camera and hour **before** recording and write them here: Insights map camera 301 (แยกอู่ทองนอก, ratio 1.27), Camera-tab camera ⏳, hour ⏳.
Choose a camera whose image shows boxes correctly, not the best-looking one by luck.

## Recording setup

* ffmpeg is installed on this machine (`C:\ffmpeg\bin`). Easy path: record in OBS or Google Slides present + Meet/Zoom to a file, then trim.
* 1920x1080, 30 fps, mic check, close notifications (Windows Focus assist), hide personal tabs.
* Record slides section by section (one take per section), join with ffmpeg:
  ```bash
  ffmpeg -f concat -safe 0 -i parts.txt -c copy final.mp4
  ```
  (`parts.txt` lines: `file 'part01.mp4'`)
* Check final length < 15:00 (`ffprobe -v error -show_entries format=duration -of csv=p=0 final.mp4`).
* YouTube: Unlisted, title "Bangkok CCTV Traffic Analysis | 2110531 DSDE Project 2026/1", paste the GitHub + Drive links in the description, open it in a private window.

## Discord post (`#project-showroom`) draft

> **Bangkok CCTV Traffic Analysis** (group ⏳)
> We turned 61k BMA CCTV images (100 cameras, 25-31 Aug 2026) into traffic data: self-trained YOLO26m (teacher to student), medallion pipeline in DuckDB orchestrated by Airflow,
> 3+ scraped sources (weather, air quality, OSM, Wikipedia), Streamlit dashboard, and insights on weekday vs weekend vehicle mix (motorcycles vs cars), the evening peak, and commuter vs leisure roads.
> Video: ⏳ YouTube link · Code/slides: ⏳ Drive link
