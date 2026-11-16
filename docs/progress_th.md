# สรุปความคืบหน้าโปรเจกต์ (อัปเดต 4 พ.ย. 2026)

**โจทย์:** Bangkok CCTV Image Analysis คือเอาภาพ CCTV ของ กทม. 61,319 ภาพ จาก 100 กล้อง (25–31 ส.ค. 2026 ประมาณทุก 10 นาที)
มาแปลงเป็นข้อมูลจราจร วิเคราะห์ แล้วทำ dashboard
**ส่ง:** 6 ธ.ค. 2026 ได้แก่ วิดีโอ YouTube 15 นาที, สไลด์ PDF, source code และลิงก์ Drive
**เครื่องมือที่เลือก:** Streamlit (dashboard) และ Airflow (workflow)

> **สถานะ:** ฝั่งโค้ดเสร็จครบทุก component และรันด้วยข้อมูลจริงครบแล้ว **ที่เหลือส่วนใหญ่เป็นงานนำเสนอ** (insights, สไลด์, วิดีโอ, ส่งงาน)
> * **16 พ.ย.: สไลด์ 20 หน้าเสร็จแล้ว (`slides/`) → วิธีอัดวิดีโอ + สิ่งที่ยังขาด: [docs/recording_guide.md](recording_guide.md)**
> * งานที่เหลือ + การแบ่งงาน: [docs/todo_improvements.md](todo_improvements.md)
> * ร่าง insights 5 ข้อ: [docs/insights_draft.md](insights_draft.md)
> * โครงสไลด์ 18 หน้า + เวลาพูด: [docs/slides_outline.md](slides_outline.md)

## ภาพรวม pipeline

```
ภาพ raw ─▶ ingest + QC ─▶ (bronze) ─▶ detect รถด้วยโมเดลใหม่ ─▶ นับรถต่อภาพ (silver)
                                                                     │
ข้อมูลภายนอก (scrape 3 แหล่ง) ────────────────────────────────▶ camera × hour (gold, DuckDB) ─▶ วิเคราะห์ ─▶ Streamlit
```
ทั้งหมดรันด้วย Airflow DAG `cctv_pipeline` (12 task) รอบล่าสุด `student_full_1` ผ่านครบ

## ทำเสร็จแล้ว

| # | งาน | ทำอะไร / ผลที่ได้ | ไฟล์ |
|---|---|---|---|
| 1 | **Ingest + QC ภาพ** | อ่านทุกภาพ เก็บขนาด ความสว่าง/contrast และ hash แล้วติดธงภาพเสีย ได้แก่ placeholder (537 ภาพ), ภาพค้าง (599), ภาพไม่มีสัญญาณ (515) **ภาพที่ใช้ได้ 98.2%** และพบว่าระบบล่มทั้งหมดเมื่อ 27 ส.ค. 06:00–08:50 | `src/cctv/ingest.py`, `qc.py`, `reports/qc/` |
| 2 | **Web scraping 3 แหล่ง** | Open-Meteo (อากาศ ฝน และ PM2.5 รายชั่วโมง), OpenStreetMap (ประเภทถนน จำนวนเลน และเขต), Wikipedia (ประชากรรายเขต แบบ HTML table) response ถูก cache ไว้ จึงรันซ้ำแบบ offline ได้ ส่วน Air4Thai ไม่มีข้อมูลย้อนหลังของสัปดาห์นี้ | `src/cctv/scrape/`, `reports/scraping_summary.md` |
| 3 | **ชุดทดสอบ 100 ภาพ** | label เองด้วย makesense.ai กล้องละ 1 ภาพ เป็นกลางคืน 20 ภาพ รวม 1,153 กรอบ ใช้วัดผลอย่างเดียว ไม่ใช้เทรน | `labeling/eval_set/` |
| 4 | **Teacher model** | YOLO26m เริ่มจาก COCO (ตามกฎ ห้ามใช้ weight จาก midterm) เทรนด้วยข้อมูล midterm และสำเนาภาพที่ปรับให้มืดลงและ contrast ต่ำลง ให้เหมือนกล้องชุดใหม่ ใช้ Kaggle 2×T4 นาน 1.85 ชม. | `notebooks/train_teacher_kaggle.ipynb`, `reports/eval/teacher.md` |
| 5 | **Pseudo-label** | teacher ทำนาย 6,000 ภาพของโปรเจกต์ กรอบที่ conf ≥ 0.4 ใช้เป็น label ได้ 56,621 กรอบ ส่วนที่ไม่แน่ใจ (0.15–0.4) ถูกถมสีเทา | `src/cctv/pseudo_label.py`, `reports/pseudo_labels.md` |
| 6 | **Student model** | เริ่มจาก COCO ใหม่ เทรนด้วยข้อมูล midterm + pseudo-label แล้ว detect ภาพทั้ง 61,319 ภาพ ใช้เวลา 5.9 ชม. **mAP ดีขึ้นประมาณ 30% เมื่อเทียบกับ teacher** (ตารางข้างล่าง) | `notebooks/train_student_kaggle.ipynb`, `reports/eval/student*.md` |
| 7 | **Gold layer** | นับรถต่อภาพ (conf 0.2) เป็นรถรวม + 4 กลุ่ม + PCU แล้วรวมเป็นกล้อง × ชั่วโมง 10,580 แถว join กับอากาศ, PM2.5, ถนน, เลน, เขต เก็บใน DuckDB | `src/cctv/aggregate.py`, `reports/gold_summary.md` |
| 8 | **งานวิเคราะห์ DS** | k-means จัดกลุ่มกล้อง, ชั่วโมงผิดปกติ (robust z), peak hour + bootstrap CI, ผลของฝนแบบ fixed-effects regression | `src/cctv/analysis.py`, `effects.py`, `reports/analysis.md` |
| 9 | **Airflow** | DAG 12 task ใน Docker: check_raw → ingest → qc, scrape 3 แหล่ง (รันพร้อมกัน, retry) → summary, get_predictions (ดึงผลจาก Kaggle) → evaluate → aggregate → validate_gold (ตรวจคุณภาพข้อมูล 8 ข้อ) → analyze | `airflow/` |
| 10 | **Streamlit dashboard** | 6 แท็บ: Overview, Map, Camera (มีภาพจริงพร้อมกรอบ), Patterns (กลุ่มกล้อง + ชั่วโมงผิดปกติ), Factors (ฝน, ถนน, PM2.5, เขต), Data & model | `app/dashboard.py` |
| 11 | **รูปสำหรับสไลด์** | 16 รูป + ภาพแคป 4 ภาพ | `reports/figures/` |

### ผลโมเดล (100 ภาพที่ label เอง)

| | Teacher | Student | Student ไม่ใช้ TTA (ใช้กับรอบเต็ม 61k ภาพ) |
|---|---|---|---|
| mAP@50, 8 คลาส | 0.179 | **0.227** | 0.209 |
| mAP@50, 4 กลุ่ม | 0.201 | **0.261** | 0.212 |
| mAP@30, 4 กลุ่ม | 0.367 | **0.422** | 0.375 |
| นับรถคลาดเคลื่อนต่อภาพ (MAE) | 3.21 | 2.91 | **2.88** |
| correlation จำนวนรถ | 0.834 | **0.859** | 0.850 |

### ผลวิเคราะห์หลัก (รายละเอียดใน [docs/insights_draft.md](insights_draft.md))
1. วันธรรมดา peak **07:00** และ **17:00** (17:00 สูงสุดของวัน มั่นคง 99% ใน bootstrap)
2. เสาร์-อาทิตย์ peak **11–12 น.** ไม่มี peak เช้า และวันธรรมดาหนาแน่นกว่าแทบทุกชั่วโมง ยกเว้นเที่ยง
3. ฝนตก: รถในภาพ **−3.9%** และมอเตอร์ไซค์ **−4.3%** (p < 0.001) ยิ่งฝนหนักมอเตอร์ไซค์ยิ่งลดมาก
4. กล้องแบ่งได้ 2 กลุ่ม: **midday peak 77 กล้อง** และ **evening peak 23 กล้อง**
5. ชั่วโมงผิดปกติ 138 ชั่วโมง ศุกร์ 28 ส.ค. ช่วงเย็นผิดปกติหลายกล้อง

**ทำไมต้องใช้ teacher → student (self-training):** อาจารย์ไม่ให้ใช้ weight จาก midterm และกล้องชุด project
เป็นกล้องคนละชุดกับ midterm (TA เตือนไว้) ภาพมืดกว่า และ contrast ต่ำกว่า ถ้าเทรนด้วยข้อมูล midterm อย่างเดียวจะพลาดเยอะ
จึงให้ teacher ช่วย label ภาพของกล้องใหม่ให้ student ได้เรียน

**วิเคราะห์อย่างไร:** เทรนโมเดลด้วย 8 คลาส แต่ตอนวิเคราะห์รวมเป็น 4 กลุ่ม ได้แก่ รถเก๋ง/ตู้/กระบะ, มอเตอร์ไซค์, รถใหญ่ (บัส/บรรทุก)
และตุ๊กตุ๊ก/สองแถว ภาพ snapshot บอกจำนวนรถที่อยู่ในภาพ ณ เวลานั้น (ความหนาแน่น ไม่ใช่จำนวนรถที่วิ่งผ่าน) แต่ละกล้องซูมไม่เท่ากัน
จึงเทียบข้ามกล้องด้วย `rel_index` = PCU ของชั่วโมงนั้น ÷ PCU ระดับสูง (P90) ของกล้องตัวเดียวกัน

## ปัญหาที่อยากให้ช่วยดู

1. **โมเดลยังนับรถขาด** เฉลี่ย 1.3 จาก 11.5 คันต่อภาพ แต่ correlation 0.85 จึงยังดูแนวโน้มได้ → แผนคือ calibrate (todo B1)
2. **Pickup ถูกทายเป็น Car** (AP 0.24) และตุ๊กตุ๊ก/สองแถวมีน้อย จึงใช้ผลแบบ 4 กลุ่มเป็นหลัก และเขียนข้อจำกัดนี้ในสไลด์
3. **ช่วงกลางคืน (19–21 น.)** ตัวเลขลดลงมาก ส่วนหนึ่งอาจเพราะโมเดลตรวจภาพกลางคืนได้ยากกว่า ต้องพูดเป็นข้อจำกัด
4. **ค่า PCU** ที่ตั้งไว้เป็นค่าประมาณ (Car 1, Motorcycle 0.33, Bus 2, Truck 2.5, Tuktuk 0.75, Songthaew 1.5) ถ้ามีแหล่งอ้างอิงช่วยบอก (แก้ใน `src/cctv/aggregate.py`)
5. **กล้องกลุ่ม evening peak** อยู่ถนนไหน และ **ศุกร์ 28 ส.ค. ช่วงเย็น** เกิดอะไรขึ้น → ใช้เล่าเป็น insight ได้
6. **Admin:** ยืนยันกลุ่มใน myCourseVille (กำหนด 31 ต.ค. เลยมาแล้ว)

## งานที่เพื่อนเริ่มทำได้เลย

1. **อ่าน [docs/insights_draft.md](insights_draft.md)** แล้วเลือก 3–5 ข้อที่จะใส่ในสไลด์ ถ้าตีความข้อไหนไม่ตรงกันให้แจ้ง
2. **ทำสไลด์** ใน Google Slides / Canva ตาม [docs/slides_outline.md](slides_outline.md) โดยใช้รูปจาก `reports/figures/`
   (รูป 13–16 อัปเดตเป็นข้อมูลจริงแล้ว)
3. **ร่างสคริปต์พูด** ส่วนที่ตัวเองรับผิดชอบ
4. ตามดูข้อ 5 ใน "ปัญหาที่อยากให้ช่วยดู"

## แผนถึง 6 ธ.ค.

| ช่วง | งาน | ใคร |
|---|---|---|
| 4–9 พ.ย. | calibrate จำนวนรถ, แท็บ Insights, อัปโหลดไฟล์ขึ้น Drive, แคปหน้าจอ dashboard | |
| 4–16 พ.ย. | เลือก insights + ทำสไลด์ | |
| 17–23 พ.ย. | (ถ้ามีเวลา) label ภาพไว้เทรนเพิ่ม 200–300 ภาพ → เทรน student รอบใหม่ | |
| 24–30 พ.ย. | สคริปต์ + อัดวิดีโอ 15 นาที | |
| 1–6 ธ.ค. | ตรวจทาน, README, Discord #project-showroom, เปลี่ยน repo เป็น Public, ส่งใน MCV | |

## วิธีรันบนเครื่องตัวเอง

> **16 พ.ย.: ทุกไฟล์ที่ต้องใช้อยู่ใน [Drive](https://drive.google.com/drive/folders/1Nqz5PRFNuiPH359ddhSRVwZeoUTjGgte) แล้ว** (`cctv_project_outputs.zip`, `cctv_raw_extras.zip`, `cctv_images.zip`, สไลด์ และ `README.txt` ที่บอกว่าต้องแตกไฟล์ไว้ตรงไหน) แตกไฟล์ตาม README แล้วเปิด dashboard และรัน Airflow ได้ครบ โดยไม่ต้องมี Kaggle token

1. โหลดภาพ raw จาก [Google Drive](https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni?usp=sharing)
   แล้วแตกไฟล์ไว้ที่ `data/raw/cctv_images/` และ `data/raw/cctv_info.csv`
2. `pip install -r requirements.txt` (Python 3.11 ขึ้นไป)
3. **ทางที่ 1: Airflow (แนะนำ, คู่มือละเอียด: [airflow/README.md](../airflow/README.md))** `cd airflow && docker compose up -d --build` → http://localhost:8080 (admin / admin) → Trigger DAG `cctv_pipeline`
   ด้วย config `{"conf": 0.2}` ระบบจะโหลดผล student จาก Kaggle ให้เอง (ต้องมี Kaggle token ที่ `~/.kaggle/`)
4. **ทางที่ 2: รันทีละขั้น** (ตั้ง `PYTHONPATH=src` ก่อน):
   ```bash
   python -m cctv.ingest
   python -m cctv.qc
   python -m cctv.scrape.run_all
   python -m cctv.aggregate data/models/student/student_out/all_pred.parquet --conf 0.2
   python -m cctv.analysis
   streamlit run app/dashboard.py
   ```
5. **ถ้าแค่อยากเปิด dashboard:** โหลด `cctv_project_outputs.zip` จาก [Drive](https://drive.google.com/drive/folders/1Nqz5PRFNuiPH359ddhSRVwZeoUTjGgte) แล้วแตกไฟล์ในโฟลเดอร์ project
   จากนั้นรัน `streamlit run app/dashboard.py` (ไม่ต้องมีภาพ raw ยกเว้นตอนดูภาพ snapshot ในแท็บ Camera)

**หมายเหตุ Windows:** ถ้า Docker Desktop เปิดไม่ขึ้นและขึ้น error ว่า `dockerInference` ให้ปิด Docker แล้วเปลี่ยนชื่อโฟลเดอร์
`%LOCALAPPDATA%\Docker\run` เป็นชื่ออื่น (เช่น `run.old`) แล้วเปิด Docker ใหม่
