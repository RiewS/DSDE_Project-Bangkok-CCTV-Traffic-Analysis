# Evaluation on the hand-labelled project set: teacher

* images: 100 (20 night) | ground-truth boxes: 1,153 | predictions: 2,287
* **mAP@50, 8 classes: 0.1786** (day 0.1871, night 0.2307)
* **mAP@50, 4 groups: 0.2011**
* mAP@30 (the hand-drawn boxes are looser than the model boxes, median area x1.5): 8 classes 0.2674, 4 groups 0.3668

| class | GT boxes | AP@50 |
|---|---|---|
| Car | 652 | 0.3971 |
| Motorcycle | 346 | 0.1475 |
| Bus | 25 | 0.4566 |
| Truck | 20 | 0.0791 |
| Tuktuk | 7 | 0.0359 |
| Van | 19 | 0.165 |
| Pickup | 80 | 0.135 |
| Songthaew | 4 | 0.0123 |

| group | AP@50 | AP@30 |
|---|---|---|
| car_like | 0.4094 | 0.6824 |
| motorcycle | 0.1475 | 0.4631 |
| heavy | 0.226 | 0.2649 |
| small_public | 0.0214 | 0.0567 |

## Count error per image (what the traffic analysis uses)

| conf | MAE total | bias total | MAE car_like | MAE motorcycle | MAE heavy | MAE small_public | corr total |
|---|---|---|---|---|---|---|---|
| 0.2 | 3.21 | -0.51 | 2.00 | 1.54 | 0.61 | 0.22 | 0.834 |
| 0.3 | 3.30 | -1.84 | 2.07 | 1.57 | 0.57 | 0.17 | 0.826 |
| 0.4 | 3.77 | -2.95 | 2.33 | 1.60 | 0.52 | 0.16 | 0.803 |
| 0.5 | 4.14 | -3.78 | 2.50 | 1.70 | 0.50 | 0.14 | 0.797 |
| 0.6 | 4.86 | -4.70 | 2.87 | 1.89 | 0.46 | 0.12 | 0.783 |

* lowest total-count MAE at conf 0.2 (mean true count per image 11.5)