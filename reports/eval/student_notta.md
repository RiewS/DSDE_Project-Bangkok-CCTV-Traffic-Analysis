# Evaluation on the hand-labelled project set: student_notta

* images: 100 (20 night) | ground-truth boxes: 1,153 | predictions: 1,632
* **mAP@50, 8 classes: 0.209** (day 0.2293, night 0.2104)
* **mAP@50, 4 groups: 0.2117**
* mAP@30 (the hand-drawn boxes are looser than the model boxes, median area x1.5): 8 classes 0.2888, 4 groups 0.375

| class | GT boxes | AP@50 |
|---|---|---|
| Car | 652 | 0.3911 |
| Motorcycle | 346 | 0.1667 |
| Bus | 25 | 0.5952 |
| Truck | 20 | 0.0821 |
| Tuktuk | 7 | 0.1485 |
| Van | 19 | 0.1733 |
| Pickup | 80 | 0.1148 |
| Songthaew | 4 | 0.0 |

| group | AP@50 | AP@30 |
|---|---|---|
| car_like | 0.4034 | 0.6777 |
| motorcycle | 0.1667 | 0.4852 |
| heavy | 0.2437 | 0.3042 |
| small_public | 0.033 | 0.033 |

## Count error per image (what the traffic analysis uses)

| conf | MAE total | bias total | MAE car_like | MAE motorcycle | MAE heavy | MAE small_public | corr total |
|---|---|---|---|---|---|---|---|
| 0.2 | 2.88 | -1.26 | 1.96 | 1.47 | 0.42 | 0.13 | 0.850 |
| 0.3 | 3.06 | -1.96 | 2.06 | 1.41 | 0.40 | 0.11 | 0.848 |
| 0.4 | 3.40 | -2.50 | 2.20 | 1.44 | 0.44 | 0.10 | 0.833 |
| 0.5 | 3.68 | -3.08 | 2.34 | 1.51 | 0.44 | 0.11 | 0.824 |
| 0.6 | 4.13 | -3.73 | 2.61 | 1.54 | 0.43 | 0.11 | 0.809 |

* lowest total-count MAE at conf 0.2 (mean true count per image 11.5)