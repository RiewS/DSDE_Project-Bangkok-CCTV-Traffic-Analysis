# สรุปความคืบหน้าโปรเจกต์ (อัปเดต 3 พ.ย. 2026)

**โจทย์:** Bangkok CCTV Image Analysis คือเอาภาพ CCTV ของ กทม. 61,319 ภาพ จาก 100 กล้อง (25–31 ส.ค. 2026 ประมาณทุก 10 นาที)
มาแปลงเป็นข้อมูลจราจร วิเคราะห์ แล้วทำ dashboard
**ส่ง:** 6 ธ.ค. 2026 ได้แก่ วิดีโอ YouTube 15 นาที, สไลด์ PDF, source code และลิงก์ Drive
**เครื่องมือที่เลือก:** Streamlit (dashboard) และ Airflow (workflow)

## ภาพรวม pipeline

```
ภาพ raw ─▶ ingest + QC ─▶ (bronze) ─▶ detect รถด้วยโมเดลใหม่ ─▶ นับรถต่อภาพ (silver)
                                                                     │
ข้อมูลภายนอก (scrape 3 แหล่ง) ────────────────────────────────▶ camera × hour (gold, DuckDB) ─▶ Streamlit
```

## ทำเสร็จแล้ว

| # | งาน | ทำอะไร / ผลที่ได้ | ไฟล์ |
|---|---|---|---|
| 1 | **Ingest + QC ภาพ** | อ่านทุกภาพ เก็บขนาด ความสว่าง/contrast และ hash แล้วติดธงภาพเสีย ได้แก่ ภาพ placeholder สีขาวหรือภาพทดสอบ (537 ภาพ), ภาพค้าง (599), ภาพมืดหรือไม่มีสัญญาณ (515) **ภาพที่ใช้ได้ 98.2%** และพบว่าระบบล่มทั้งหมดเมื่อ 27 ส.ค. 06:00–08:50 | `src/cctv/ingest.py`, `qc.py`, `reports/qc/` |
| 2 | **Web scraping 3 แหล่ง** | Open-Meteo (อากาศ ฝน และ PM2.5 รายชั่วโมง), OpenStreetMap (ประเภทถนน จำนวนเลน และเขต), Wikipedia (ประชากรรายเขต แบบ HTML table) ไฟล์ response ถูก cache ไว้ จึงรันซ้ำแบบ offline ได้ ส่วน Air4Thai ลองแล้วแต่ไม่มีข้อมูลย้อนหลังของสัปดาห์นี้ | `src/cctv/scrape/`, `reports/scraping_summary.md` |
| 3 | **ชุดทดสอบ 100 ภาพ** | label เองด้วย makesense.ai เลือกกล้องละ 1 ภาพ เป็นกลางคืน 20 ภาพ รวม 1,153 กรอบ ใช้วัดผลโมเดลอย่างเดียว ไม่ใช้เทรน | `labeling/eval_set/` |
| 4 | **Teacher model** | YOLO26m เริ่มจาก COCO (ตามกฎ ห้ามใช้ weight จาก midterm) เทรนด้วยข้อมูล midterm และทำสำเนาภาพที่ปรับให้มืดลงและ contrast ต่ำลง ให้เหมือนกล้องชุดใหม่ เทรนบน Kaggle 2×T4 ใช้เวลา 1.85 ชม. | `notebooks/train_teacher_kaggle.ipynb`, `reports/eval/teacher.md` |
| 5 | **Pseudo-label** | ให้ teacher ทำนาย 6,000 ภาพของโปรเจกต์ (กล้องละ 60 ภาพ กระจายทั้งวัน) กรอบที่ conf ≥ 0.4 ใช้เป็น label ได้ 56,621 กรอบ กรอบที่ไม่แน่ใจ (0.15–0.4) ถูกถมสีเทาในภาพ | `src/cctv/pseudo_label.py`, `reports/pseudo_labels.md` |
| 6 | **Student model** (กำลังรันบน Kaggle) | เริ่มจาก COCO ใหม่ เทรนด้วยข้อมูล midterm รวมกับภาพ pseudo-label แล้ว detect ภาพทั้ง 61k ภาพในรอบเดียว คาดว่าจะเสร็จประมาณ 19:00 | `notebooks/train_student_kaggle.ipynb` |
| 7 | **Gold layer** | นับรถต่อภาพเป็นรถรวมและ 4 กลุ่ม แปลงเป็น PCU แล้วรวมเป็นตาราง camera × ชั่วโมง join กับข้อมูลอากาศ, PM2.5, ประเภทถนน, เลน และเขต เก็บไว้ใน DuckDB พร้อม 4 view | `src/cctv/aggregate.py`, `reports/gold_summary.md` |
| 9 | **Airflow** | DAG `cctv_pipeline` ใน Docker (`airflow/`) ลำดับงาน: check_raw → ingest → qc, scrape 3 แหล่ง (รันพร้อมกัน, retry 3 ครั้ง) → summary, get_predictions (ดึงผล student จาก Kaggle) → evaluate → aggregate → validate_gold (ตรวจคุณภาพข้อมูล 8 ข้อ) รันทดสอบผ่านทุก task เปิดได้ที่ http://localhost:8080 | `airflow/` |
| 8 | **Streamlit dashboard** | 5 แท็บ: Overview (ช่วงไหนรถหนาแน่น และสัดส่วนประเภทรถ), Map (แผนที่กล้องรายชั่วโมง), Camera (กราฟรายกล้องและภาพจริงพร้อมกรอบ), Factors (ฝน, ประเภทถนน, PM2.5, เขต), Data & model (ผล QC และผลโมเดล) | `app/dashboard.py` |

**ทำไมต้องใช้ teacher → student (self-training):** อาจารย์ไม่ให้ใช้ weight จาก midterm และกล้องชุด project
เป็นกล้องคนละชุดกับ midterm (TA เตือนไว้) ภาพมืดกว่า และ contrast ต่ำกว่า ถ้าเทรนด้วยข้อมูล midterm อย่างเดียวจะพลาดเยอะ
จึงให้ teacher ช่วย label ภาพของกล้องใหม่ให้ student ได้เรียน

**วิเคราะห์อย่างไร:** เทรนโมเดลด้วย 8 คลาส แต่ตอนวิเคราะห์รวมเป็น 4 กลุ่ม ได้แก่ รถเก๋ง/ตู้/กระบะ, มอเตอร์ไซค์, รถใหญ่ (บัส/บรรทุก)
และตุ๊กตุ๊ก/สองแถว ภาพ snapshot บอกจำนวนรถที่อยู่ในภาพ ณ เวลานั้น (ความหนาแน่น ไม่ใช่จำนวนรถที่วิ่งผ่าน) แต่ละกล้องซูมไม่เท่ากัน
จึงเทียบข้ามกล้องด้วย `rel_index` = PCU ของชั่วโมงนั้น ÷ PCU ระดับสูง (P90) ของกล้องตัวเดียวกัน

## ปัญหาที่อยากให้ช่วยดู

1. **คะแนนบน 100 ภาพยังต่ำ:** teacher ได้ mAP@50 0.18 แบบ 8 คลาส และ mAP@30 0.37 แบบ 4 กลุ่ม สาเหตุส่วนหนึ่งคือกรอบที่ label
   หลวมกว่ากรอบของโมเดลประมาณ 1.5 เท่า อีกส่วนคือรถคันเล็กไกล ๆ ที่โมเดลเจอแค่ 18% ต้องรอดูว่า student จะดีขึ้นแค่ไหน
2. **Pickup ถูกทายเป็น Car** และตุ๊กตุ๊ก/สองแถวมีน้อยมาก จึงใช้ผลแบบ 4 กลุ่มเป็นหลัก และเขียนข้อจำกัดนี้ในสไลด์
3. **นับรถขาด:** ที่ conf 0.4 นับขาดประมาณ 3 จาก 11.5 คันต่อภาพ แต่ correlation 0.83 จึงยังดูแนวโน้มได้ จะเลือก conf ที่นับได้แม่นที่สุด
4. **ค่า PCU** ที่ตั้งไว้เป็นค่าประมาณ ได้แก่ Car 1, Motorcycle 0.33, Bus 2, Truck 2.5, Tuktuk 0.75, Songthaew 1.5 ถ้ามีแหล่งอ้างอิงที่ดีกว่าช่วยบอกที
5. **Admin:** ยืนยันกลุ่มใน myCourseVille แล้วหรือยัง (กำหนดส่งคือ 31 ต.ค.)

## รูปและสไลด์

* **รูปสำหรับสไลด์ 8 รูป** อยู่ใน [reports/figures/](../reports/figures/) เช่น architecture, Airflow DAG, self-training, domain shift, scraping, ตัวอย่าง pseudo-label,
  กรอบที่ label เองเทียบกับกรอบของโมเดล และสรุป QC ทั้งหมดสร้างใหม่ได้ด้วย `PYTHONPATH=src python tools/make_figures.py`
* **งานที่เหลือ + สิ่งที่ improve ได้** (เรียงตามความสำคัญ, เสนอการแบ่งงาน): [docs/todo_improvements.md](todo_improvements.md)
* **โครงสไลด์ 18 หน้า + เวลาพูดแต่ละหน้า (รวม 15 นาที)** อยู่ใน [docs/slides_outline.md](slides_outline.md) ในไฟล์บอกว่าแต่ละหน้าใช้รูปไหน
  และมีรายการ 📸 รูปที่ต้องแคปหน้าจอเอง

## งานที่เพื่อนเริ่มทำได้เลย (ไม่ต้องรอผล student)

1. **ทำสไลด์ DE + DS (หน้า 1–12)** ใน Google Slides / Canva ตาม `docs/slides_outline.md` ใช้รูปจาก `reports/figures/`
2. **หาแหล่งอ้างอิงค่า PCU** สำหรับถนนในไทย (กรมทางหลวง / งานวิจัย) ถ้าได้ค่าที่ต่างจากที่ตั้งไว้ แก้ตัวแปร `PCU` ใน `src/cctv/aggregate.py`
3. **แคปหน้าจอ Airflow** (Graph / Grid / log ของ validate_gold) ต้องรัน `cd airflow && docker compose up -d --build` ก่อน แล้วเข้า http://localhost:8080 (admin / admin)
4. **ร่างสคริปต์พูด** ของส่วนที่ตัวเองรับผิดชอบ

## ยังเหลือ (แผนถึง 6 ธ.ค.)

| สัปดาห์ | งาน | ใคร |
|---|---|---|
| 3–9 พ.ย. | ผล student → รัน gold ใหม่ด้วยข้อมูล 61k ภาพ → เลือก conf | |
| 10–23 พ.ย. | วิเคราะห์ DS: ช่วง peak, รูปแบบรายกล้อง (clustering), ผลของฝน, สัดส่วนมอเตอร์ไซค์ และปรับ dashboard | |
| 24–30 พ.ย. | Insights + สไลด์ | |
| 1–6 ธ.ค. | อัดวิดีโอ 15 นาที, README, โพสต์ใน Discord #project-showroom, ส่งงาน | |

## วิธีรันบนเครื่องตัวเอง

1. โหลดภาพ raw จาก [Google Drive](https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni?usp=sharing)
   แล้วแตกไฟล์ไว้ที่ `data/raw/cctv_images/` และ `data/raw/cctv_info.csv`
2. `pip install -r requirements.txt` (Python 3.11 ขึ้นไป)
3. รันตามลำดับ (ตั้ง `PYTHONPATH=src` ก่อน):
   ```bash
   python -m cctv.ingest
   python -m cctv.qc
   python -m cctv.scrape.run_all
   python -m cctv.aggregate <predictions.parquet> --conf 0.3
   streamlit run app/dashboard.py
   ```
   ไฟล์ predictions ได้จาก Kaggle notebook ของ student (`all_pred.parquet`) ผมจะอัปโหลดขึ้น Drive ให้เมื่อรันเสร็จ
