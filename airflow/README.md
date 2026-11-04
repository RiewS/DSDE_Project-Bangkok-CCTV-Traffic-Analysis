# Airflow (Docker): วิธีเปิดและสิ่งที่อยู่ข้างใน

## ในโฟลเดอร์นี้มีอะไร

| ไฟล์ | คืออะไร |
|---|---|
| `docker-compose.yaml` | สั่งสร้าง container เดียวชื่อ `cctv-airflow` (Airflow 2.10.5 แบบ standalone มีทั้ง scheduler และ webserver ในตัว ใช้ SQLite เก็บ metadata) เปิดที่ port 8080 |
| `Dockerfile` | ต่อยอดจาก image `apache/airflow:2.10.5-python3.12` แล้วติดตั้ง library ของ pipeline |
| `requirements-airflow.txt` | library ใน container: pandas, pyarrow (เวอร์ชันต้องตรงกับในเครื่อง), duckdb, scikit-learn, statsmodels, kaggle ฯลฯ **ไม่มี ultralytics** เพราะ detect รันบน Kaggle |
| `dags/cctv_pipeline.py` | DAG 12 task (ดูรูป `reports/figures/02_airflow_dag.png`) |
| `logs/` | log ของแต่ละ task (ไม่อยู่ใน git) |

**container มองเห็นอะไรบ้าง (volume mounts)**
* `..` → `/opt/project`: ทั้งโปรเจกต์ รวม `src/` และ `data/` ผลที่ container เขียนจะอยู่ใน `data/` ของเครื่องเราโดยตรง
* `./dags` → DAG, `./logs` → log
* `airflow-db` (named volume): ฐานข้อมูลของ Airflow ทำให้ประวัติการรันไม่หายตอน rebuild
* `~/.kaggle` → `/home/airflow/.kaggle` (อ่านอย่างเดียว): Kaggle token สำหรับให้ task `get_predictions` ดาวน์โหลดผลของ student

## เปิดใช้งาน

ต้องมีก่อน: **Docker Desktop** (เปิดอยู่), ภาพ raw ใน `data/raw/` และ Kaggle token ที่ `C:\Users\<user>\.kaggle\` (ถ้าไม่มี token ให้แตก
`cctv_project_outputs.zip` จาก Drive ในโฟลเดอร์ project ก่อน task `get_predictions` จะเจอไฟล์ในเครื่องเองโดยไม่ต้องโหลด)

```bash
cd airflow
docker compose up -d --build        # ครั้งแรกใช้เวลา build 3-5 นาที ครั้งต่อไปใช้ docker compose start
```
1. เปิด http://localhost:8080 → login **admin / admin** (login สำหรับทดสอบในเครื่องเท่านั้น)
2. เลือก DAG `cctv_pipeline` → กดปุ่ม ▶ (Trigger DAG w/ config) → ใส่ `{"conf": 0.2}` → Trigger
3. ดูความคืบหน้าในแท็บ **Graph** หรือ **Grid** ถ้าทุก task เป็นสีเขียว แปลว่าผ่าน ส่วน ingest/qc ที่เป็นสีชมพูคือถูกข้าม เพราะข้อมูลเป็นปัจจุบันอยู่แล้ว
   รอบเต็มใช้เวลาประมาณ 5 นาที (ถ้า ingest/qc ถูกข้าม)
4. log ของแต่ละ task: คลิก task → Logs (เช่น `validate_gold` จะขึ้น PASS 8 บรรทัด)

**พารามิเตอร์ (ใส่ตอน Trigger)**

| key | ค่าเริ่มต้น | ใช้ทำอะไร |
|---|---|---|
| `conf` | 0.3 | เกณฑ์ conf ที่ใช้นับรถ **ให้ใส่ 0.2** (ค่าที่นับได้แม่นที่สุด ดู `reports/eval/student_notta.md`) |
| `full_refresh` | false | true = บังคับรัน ingest และ qc ใหม่ (อ่านภาพทั้ง 61k ภาพใหม่ ใช้เวลานาน) |
| `pred_path` | (ว่าง) | ใช้ไฟล์ predictions อื่น ค่าเริ่มต้นคือ `data/models/student/student_out/all_pred.parquet` |
| `model` | student | ชื่อโมเดลที่จะแสดงใน dashboard |
| `images` | (ว่าง) | ใช้ตอนทดสอบด้วย predictions บางส่วนเท่านั้น |

**คำสั่ง CLI ที่ใช้บ่อย (แทนการกดในเว็บ)**
```bash
docker exec cctv-airflow airflow dags trigger cctv_pipeline -c '{"conf": 0.2}'
docker exec cctv-airflow airflow dags list-runs -d cctv_pipeline
docker exec cctv-airflow airflow tasks test cctv_pipeline analyze 2026-11-03     # รัน task เดียว (ไม่บันทึกประวัติ)
```

## ปิด

```bash
docker compose stop      # ปิด container (ประวัติการรันยังอยู่) เปิดใหม่ด้วย docker compose start
docker compose down      # ลบ container แต่ยังเก็บ volume ไว้ (ประวัติยังอยู่)
docker compose down -v   # ลบ volume ด้วย ประวัติการรันจะหายหมด
```

## ปัญหาที่เจอแล้วและวิธีแก้

| อาการ | สาเหตุ | แก้ |
|---|---|---|
| Docker Desktop เปิดไม่ขึ้น ขึ้น error `dockerInference ... cannot be accessed` | ไฟล์ socket จากรอบก่อนค้างอยู่ (เจอหลังปิดหรือเปิดเครื่องใหม่) | ปิด Docker → เปลี่ยนชื่อโฟลเดอร์ `%LOCALAPPDATA%\Docker\run` เป็น `run.old` → เปิด Docker ใหม่ |
| task fail `Repetition level histogram size mismatch` | pyarrow ใน container กับในเครื่องคนละเวอร์ชัน | ให้ `pyarrow==` ใน `requirements-airflow.txt` ตรงกับ `python -c "import pyarrow; print(pyarrow.__version__)"` แล้ว `docker compose up -d --build` |
| DAG ไม่รัน ค้างอยู่ที่ queued | DAG ถูก pause | กดสวิตช์หน้าชื่อ DAG ให้เปิด หรือ `docker exec cctv-airflow airflow dags unpause cctv_pipeline` |
| `unable to open database file` | volume เป็นของ root | `docker compose down -v` แล้ว `up -d --build` ใหม่ (Dockerfile แก้เรื่องสิทธิ์ไว้แล้ว) |
| `get_predictions` fail: kernel is not complete | ไม่มี `all_pred.parquet` ในเครื่อง และ Kaggle ยังรันไม่เสร็จหรือไม่มี token | แตก zip จาก Drive หรือใส่ `pred_path` |
