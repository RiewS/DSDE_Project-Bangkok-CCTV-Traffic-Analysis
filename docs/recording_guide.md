# คู่มืออัดวิดีโอ 15 นาที (อัปเดต 16 พ.ย. 2026)

**สไลด์:** https://claude.ai/artifact/M89NHsBX2WkwhkU2XkkjDo (เจ้าของต้องกด Share ให้ก่อน เพื่อนถึงจะเปิดได้)
**ไฟล์ร่างใน git:** `slides/Bangkok_CCTV_Traffic_Analysis_draft.pdf` / `.pptx` (export 16 พ.ย. 09:14 มี diagram 7 แท็บและลิงก์ Drive แล้ว ยังขาดชื่อ + รหัส และลิงก์ YouTube)
**บทพูด:** อยู่ใน speaker notes ของทุกสไลด์ (ภาษาอังกฤษ พร้อมเวลา) ตัวเต็มอยู่ที่ `docs/video_script.md`

## วิดีโอประกอบด้วยอะไร

วิดีโอ**ไม่ใช่** dashboard อย่างเดียว ประกอบด้วย 3 ส่วน:

| ส่วน | อัดอะไร | สไลด์ | เวลา |
|---|---|---|---|
| A. เล่าเรื่อง (ส่วนใหญ่ของวิดีโอ) | เปิดสไลด์เต็มจอ (Present) แล้วพูดตาม notes | 1–14, 16–20 | ~12 นาที |
| B. Airflow จริง (สั้น ๆ) | หลังพูดสไลด์ 8 จบ สลับไปหน้า Airflow Graph ~10 วินาที | 8 | 0:10 |
| C. Demo dashboard จริง | สไลด์ 15 ขึ้นมา 2 วินาที แล้วสลับไปอัด dashboard | 15 | 2:00 |

**ทำไมต้องมีสไลด์:** โจทย์ (slide 9 ของ PDF โปรเจกต์) ให้อธิบายข้อมูล อธิบายแต่ละ component **พร้อม diagram ว่าเชื่อมกันยังไง** และผลการวิเคราะห์
diagram, ตารางผลโมเดล และตัวเลข insight พูดผ่าน dashboard ไม่ได้ dashboard จึงเป็นแค่ component ที่ 3 ส่วนสไลด์ PDF ต้องส่งแยกด้วย

## ก่อนอัด: เปิดอะไรไว้บ้าง (เครื่อง RiewS เท่านั้น เพราะมีภาพ raw, Docker และข้อมูลครบ)

1. **Docker Desktop**: ถ้าเปิดไม่ขึ้น ให้เปลี่ยนชื่อโฟลเดอร์ `%LOCALAPPDATA%\Docker\run` เป็น `run.old` (ดู `airflow/README.md`)
2. **Airflow**: `cd airflow && docker compose up -d` → http://localhost:8080 (admin / admin) → `cctv_pipeline` → รอบ `ginphat_update_1` (ผ่านครบ 18 task) → แท็บ **Graph**
3. **Dashboard**: `streamlit run app/dashboard.py` → http://localhost:8501 รอจนแท็บ **Insights** ขึ้นกราฟ (ถ้าขึ้น "Run python -m cctv.analysis" ให้ปิดแล้วเปิด streamlit ใหม่)
4. **สไลด์**: เปิดลิงก์สไลด์ → Present (เต็มจอ)
5. Browser zoom 110%, ซ่อน bookmarks bar, ปิด notification (Focus assist), ปิดแท็บส่วนตัว
6. เลือกกล้องสำหรับ demo ในแท็บ Camera **ก่อน**อัด: ต้องเป็นกล้องที่โมเดลวาดกรอบถูก ส่วนแท็บ Insights ใช้กล้อง 301 (แยกอู่ทองนอก)

## ลำดับการอัด (อัดทีละส่วน แล้วต่อด้วย ffmpeg)

| ไฟล์ | สไลด์ | ใครพูด (เสนอ) | หมายเหตุ |
|---|---|---|---|
| part01 | 1–4 Title, Problem, Data, Architecture | คนที่ 1 | 2:40 |
| part02 | 5–8 QC, Availability, Scraping, Airflow + **สลับไป Airflow Graph 10 วิ** | คนที่ 1 | 3:15 |
| part03 | 9–14 Why new model → Patterns | คนที่ 1 | 5:00 |
| part04 | 15 + **demo dashboard** ตามตาราง run-sheet ใน `docs/video_script.md` | คนที่ 2 | 2:00 |
| part05 | 16–18 Insights When / What / Where | คนที่ 2 | 2:15 |
| part06 | 19–20 Limits, Summary | คนที่ 2 | 1:00 |

รวมประมาณ 15:00 ถ้าเกิน ให้ตัดเวลาที่สไลด์ 6 (availability) และสไลด์ 13 (boxes) ก่อน

```bash
ffmpeg -f concat -safe 0 -i parts.txt -c copy final.mp4
ffprobe -v error -show_entries format=duration -of csv=p=0 final.mp4
```
(`parts.txt` มีบรรทัดละไฟล์: `file 'part01.mp4'`) อัดด้วย OBS ที่ 1920×1080, 30 fps

## ห้ามพูด (เพื่อนตรวจกับข้อมูลแล้ว ใส่ไว้ใน notes ของสไลด์ที่เกี่ยวข้องด้วย)
* "peak เช้าอยู่ที่ 07:00" → ให้พูดว่า "ช่วงเช้าราบ"
* "peak เย็นแหลม" → ให้พูดว่า "เป็นเนิน สูงกว่าเที่ยง +15%"
* "ขาเข้า-ขาออกสลับกัน" → ทดสอบแล้วไม่ผ่าน
* "ฝนทำให้คนเลิกขี่มอเตอร์ไซค์"
* "กล้อง 15 ตัวนี้คือจุดหมายพักผ่อน" → พูดชื่อเฉพาะ อู่ทองนอก, สวนจตุจักร, สยาม
* "ไฟไหม้คลองถมทำให้รถหนาแน่นบ่ายศุกร์" → ไฟเริ่มหลังช่วงข้อมูลจบแล้ว

## ยังขาด (ต้องเติมก่อนส่ง)

| ที่ไหน | ขาดอะไร | ใคร |
|---|---|---|
| สไลด์ 1 | ชื่อ + รหัสนักศึกษาของทั้งสองคน (ตอนนี้เป็น `[Name 1, student ID] · [Name 2, student ID]`) | RiewS |
| สไลด์ 20 | ลิงก์ YouTube (ได้หลังอัปโหลด) | RiewS |
| สไลด์ 20 | ~~ลิงก์ Drive~~ ✅ ใส่แล้ว | — |
| `docs/video_script.md` + โพสต์ Discord | ชื่อกลุ่ม, ลิงก์ YouTube, ลิงก์ Drive | คนอัปโหลด |
| สไลด์ 4 | ~~diagram เขียนว่า dashboard 5 แท็บ~~ ✅ แก้เป็น 7 แล้ว | — |

## หลังอัด
1. อัปโหลด YouTube แบบ **Unlisted** ตั้งชื่อ "Bangkok CCTV Traffic Analysis | 2110531 DSDE Project 2026/1" ใส่ลิงก์ GitHub และ Drive ในคำอธิบาย แล้วเปิดเช็กในหน้าต่าง private
2. เติมลิงก์ YouTube ในสไลด์ 20 → Export PDF ใหม่ → ใส่ใน Drive และแทนไฟล์ draft ใน `slides/`
3. เปลี่ยน repo GitHub เป็น Public
4. ส่งใน MCV: ลิงก์ YouTube + PDF สไลด์ + ลิงก์ GitHub + ลิงก์ Drive
5. โพสต์ใน Discord `#project-showroom` (มีร่างไว้ท้าย `docs/video_script.md`)
