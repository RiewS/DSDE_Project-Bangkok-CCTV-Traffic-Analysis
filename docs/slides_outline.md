# โครงสไลด์ + สคริปต์วิดีโอ 15 นาที

รูปทั้งหมดอยู่ใน `reports/figures/` (สร้างใหม่ได้ด้วย `PYTHONPATH=src python tools/make_figures.py`)
ส่วนรูปที่มี 📸 ต้องแคปหน้าจอเอง (ดูรายการท้ายไฟล์)
ช่อง ⏳ คือรอผลของ student / ข้อมูลครบ 61k ภาพก่อน

| # | สไลด์ | เนื้อหา | รูป | เวลา |
|---|---|---|---|---|
| 1 | **Title** | Bangkok CCTV Traffic Analysis, ชื่อสมาชิก, รหัส, 2110531 DSDE | — | 0:20 |
| 2 | **Problem & goal** | กทม. มีกล้อง CCTV เยอะแต่ไม่มีตัวเลขจราจร → เปลี่ยนภาพเป็นข้อมูล: ช่วงไหนรถหนาแน่น, ที่ไหน, ประเภทรถ, ปัจจัยที่มีผล (ฝน, PM2.5, ประเภทถนน) | ภาพกล้อง 2–3 ภาพ | 0:40 |
| 3 | **Data** | 61,319 ภาพ, 100 กล้อง, 25–31 ส.ค. 2026, ประมาณทุก 10 นาที, 06:00–21:00 และข้อมูลภายนอก 3 แหล่ง | `04_domain_shift.png` (ภาพบน) | 0:40 |
| 4 | **Architecture** | medallion bronze → silver → gold, Parquet + DuckDB, orchestrated by Airflow | `01_architecture.png` | 1:00 |
| **DE** | | | | |
| 5 | **Data cleansing (QC)** | ตรวจทุกภาพ: placeholder 537, frozen 599, low contrast 515 → ใช้ได้ 98.2%, ระบบล่ม 27 ส.ค. 06:00–08:50 | `08_qc_overview.png`, `reports/qc/qc_flag_examples.png` | 1:00 |
| 6 | **Data availability** | heat map ว่ากล้องไหนมีภาพช่วงไหน → เหตุผลที่ต้องมี flag `low_coverage` | `reports/qc/availability_heatmap.png` | 0:30 |
| 7 | **Web scraping** | 3 แหล่ง (API ×2 + HTML table), cache response ไว้, Air4Thai ไม่มีข้อมูลย้อนหลัง | `05_scraping_sources.png` | 0:45 |
| 8 | **Workflow (Airflow)** | DAG 11 task: idempotent, retry, data-quality gate 8 ข้อ | `02_airflow_dag.png` + 📸 Airflow Graph/Grid | 1:00 |
| **DS** | | | | |
| 9 | **Why a new model** | กฎ: ห้ามใช้ weight จาก midterm และกล้องใหม่มืดกว่า (brightness 132 → 115, contrast 60 → 47) | `04_domain_shift.png` (histogram) | 0:45 |
| 10 | **Self-training** | teacher → pseudo-label (conf ≥ 0.4, ถมสีเทาส่วนที่ไม่แน่ใจ) → student | `03_self_training.png`, `06_pseudo_label_example.png` | 1:15 |
| 11 | **Evaluation** | 100 ภาพที่ label เอง (กล้องละ 1 ภาพ, กลางคืน 20), mAP@50/@30, ความคลาดเคลื่อนการนับ ⏳ teacher vs student | `07_labels_vs_model.png` + ⏳ ตารางผล | 1:15 |
| 12 | **From boxes to traffic** | snapshot = ความหนาแน่น (ไม่ใช่ flow), 4 กลุ่ม, PCU, `rel_index` (เทียบข้ามกล้อง) | สูตร + ตัวอย่าง 1 กล้อง | 0:45 |
| **BI** | | | | |
| 12b | **Patterns (DS)** | k-means จัดกลุ่มกล้องตามรูปแบบจราจรรายวัน (เลือก k ด้วย silhouette) + ตรวจหาช่วงผิดปกติด้วย robust z ⏳ | `13_camera_clusters.png`, `14_anomalies.png` | 1:00 |
| 13 | **Dashboard demo** | Overview → Map → Camera → Patterns → Factors (**demo จริงในวิดีโอ**) | 📸 ⏳ dashboard 4 แท็บ | 2:00 |
| **Insights** | | | | |
| 14 | **When** | peak เช้า/เย็น พร้อม 95% CI (bootstrap สุ่มกล้องซ้ำ), วันธรรมดา − เสาร์-อาทิตย์ รายชั่วโมง ⏳ | `15_peak_hours.png` | 0:45 |
| 15 | **Where & what** | กล้องที่หนาแน่นที่สุด, ประเภทถนน, สัดส่วนมอเตอร์ไซค์ ⏳ | ⏳ map + ranking | 0:45 |
| 16 | **Why** | ฝน: regression แบบ fixed effects (กล้อง + ชั่วโมง + วัน) และ SE แบบ cluster ตามกล้อง แยกความแรงของฝน, PM2.5 (correlation ไม่ใช่ causation) ⏳ | `16_rain_effect.png` | 0:45 |
| 17 | **Limitations & next** | กรอบที่ label เองหลวม, Pickup ถูกทายเป็น Car, Tuktuk/Songthaew มีน้อย, นับรถขาด, PCU เป็นค่าประมาณ, ข้อมูลแค่ 1 สัปดาห์ → ต่อไป: label เพิ่ม, tracking เพื่อวัด flow, ใช้กับข้อมูล real-time | — | 0:45 |
| 18 | **Summary + links** | GitHub, Drive, dashboard | — | 0:15 |

รวมประมาณ 15:00

## 📸 รูปที่ต้องแคปหน้าจอเอง

| รูป | แคปจากไหน | ตอนไหน |
|---|---|---|
| Airflow **Graph** view (ทุก task เป็นสีเขียว) | http://localhost:8080 → `cctv_pipeline` → รอบที่รันล่าสุด → Graph | ได้เลย (รอบ `test_teacher_1`) แต่ควรแคปใหม่หลังรันด้วยผล student |
| Airflow **Grid** view (สีของแต่ละ task, เห็นว่า ingest/qc ถูกข้าม) | หน้าเดียวกัน → Grid | เหมือนข้างบน |
| Airflow log ของ `validate_gold` (PASS 8 ข้อ) | คลิก task → Logs | เหมือนข้างบน |
| Dashboard ทั้ง 4 แท็บ | `streamlit run app/dashboard.py` → http://localhost:8501 | ⏳ หลังรัน gold ด้วยผล student |
| Kaggle notebook (GPU 2×T4, เวลาที่ใช้) | หน้า kernel บน kaggle.com | ได้เลย |
| makesense.ai ตอนกำลัง label (ถ้ามี) | — | เลือกได้ |

## หลักการทำสไลด์
* 1 สไลด์ = 1 ประเด็น หัวเรื่องเป็นประโยคที่บอกข้อสรุป เช่น "Traffic peaks at 08:00 and 18:00 on weekdays" ไม่ใช่แค่ "Hourly profile"
* ทุกตัวเลขในสไลด์ต้องมาจาก `reports/` (ตรวจย้อนได้)
* ข้อจำกัดให้พูดตรง ๆ (สไลด์ 17) ได้คะแนนดีกว่าซ่อน
