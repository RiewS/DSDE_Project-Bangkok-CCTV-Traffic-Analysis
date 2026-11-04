# Evaluation on the hand-labelled project set: student

* images: 100 (20 night) | ground-truth boxes: 1,153 | predictions: 2,091
* **mAP@50, 8 classes: 0.2274** (day 0.2428, night 0.2505)
* **mAP@50, 4 groups: 0.2606**
* mAP@30 (the hand-drawn boxes are looser than the model boxes, median area x1.5): 8 classes 0.3127, 4 groups 0.422

| class | GT boxes | AP@50 |
|---|---|---|
| Car | 652 | 0.4108 |
| Motorcycle | 346 | 0.1743 |
| Bus | 25 | 0.5947 |
| Truck | 20 | 0.0932 |
| Tuktuk | 7 | 0.1881 |
| Van | 19 | 0.2327 |
| Pickup | 80 | 0.1253 |
| Songthaew | 4 | 0.0 |

| group | AP@50 | AP@30 |
|---|---|---|
| car_like | 0.4243 | 0.6961 |
| motorcycle | 0.1743 | 0.4987 |
| heavy | 0.275 | 0.3243 |
| small_public | 0.169 | 0.169 |

## Count error per image (what the traffic analysis uses)

| conf | MAE total | bias total | MAE car_like | MAE motorcycle | MAE heavy | MAE small_public | corr total |
|---|---|---|---|---|---|---|---|
| 0.2 | 3.09 | +0.01 | 1.98 | 1.48 | 0.53 | 0.18 | 0.854 |
| 0.3 | 2.95 | -0.79 | 1.92 | 1.46 | 0.49 | 0.14 | 0.856 |
| 0.4 | 2.91 | -1.49 | 1.91 | 1.41 | 0.47 | 0.12 | 0.859 |
| 0.5 | 3.13 | -2.15 | 2.05 | 1.38 | 0.42 | 0.12 | 0.848 |
| 0.6 | 3.46 | -2.90 | 2.24 | 1.44 | 0.42 | 0.10 | 0.839 |

* lowest total-count MAE at conf 0.4 (mean true count per image 11.5)