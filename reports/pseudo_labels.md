# Pseudo-labels (teacher -> student)

* teacher predictions on 6,000 project images (60 per camera, spread over the day)
* label boxes (conf >= 0.4): **56,621** | ignore regions (0.15 <= conf < 0.4, greyed out): 12,552
* images with at least one label box: 5,704 / 6,000 | boxes per image: median 8, max 47
* night images: 1340 | label boxes per night image: 5.9 (day: 10.9)

| class | label boxes | share |
|---|---|---|
| Car | 38,301 | 67.6% |
| Motorcycle | 13,880 | 24.5% |
| Bus | 1,048 | 1.9% |
| Truck | 2,100 | 3.7% |
| Tuktuk | 237 | 0.4% |
| Van | 445 | 0.8% |
| Pickup | 537 | 0.9% |
| Songthaew | 73 | 0.1% |