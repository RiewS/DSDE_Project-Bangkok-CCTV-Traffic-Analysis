# DS analyses

## Camera clusters (k-means on the weekday traffic shape)

* cameras clustered: 100 (need weekday data for >= 10 of the hours 06-20)
* silhouette by k: k=2: 0.280, k=3: 0.214, k=4: 0.175, k=5: 0.188, k=6: 0.166 -> **k = 2**

| cluster_name   |   cameras |   silhouette | top_road_class   |
|:---------------|----------:|-------------:|:-----------------|
| evening peak   |        23 |        0.232 | primary          |
| midday peak    |        77 |        0.295 | primary          |

![clusters](figures/13_camera_clusters.png)

## Anomalous camera-hours

* robust z against the same camera and hour of day on the other days (>= 4 days); flagged if |z| >= 3.5
* camera-hours checked: 10,125 | flagged: **138** (100 busier, 38 quieter)
* share raining when flagged: busier 36%, quieter 37% (all camera-hours: 35%)

### Top 10

|   camera_id | date       |   hour |   mean_pcu |   baseline |   robust_z | direction         |   n_images |   mean_total |   precipitation | is_raining   | district_en                   | road_class   |
|------------:|:-----------|-------:|-----------:|-----------:|-----------:|:------------------|-----------:|-------------:|----------------:|:-------------|:------------------------------|:-------------|
|         913 | 2026-08-28 |     18 |     15.233 |      5.758 |      11.1  | busier than usual |          6 |       15.333 |             0   | False        | Samphanthawong District       | primary      |
|         556 | 2026-08-28 |     15 |     12.578 |      3.658 |      10.37 | busier than usual |          6 |       12.667 |             2.6 | True         | Dusit District                | secondary    |
|         224 | 2026-08-31 |     19 |     27.84  |      9.235 |       9.34 | busier than usual |          6 |       30.833 |             0.9 | True         | Chatuchak District            | primary      |
|         170 | 2026-08-31 |     17 |     14.798 |      4.692 |       8.54 | busier than usual |          6 |       15.833 |             0.5 | True         | Phaya Thai District           | primary      |
|        1368 | 2026-08-28 |     18 |     12.637 |      5.582 |       8.52 | busier than usual |          6 |       11.5   |             0   | False        | Dusit District                | secondary    |
|         228 | 2026-08-29 |     10 |     15.557 |      7.14  |       7.95 | busier than usual |          6 |       15.667 |             0.2 | False        | Pom Prap Sattru Phai District | tertiary     |
|         556 | 2026-08-28 |     19 |      7.273 |      1.775 |       7.42 | busier than usual |          6 |        8     |             0   | False        | Dusit District                | secondary    |
|         224 | 2026-08-28 |     19 |     24.01  |      9.235 |       7.42 | busier than usual |          6 |       26.5   |             0   | False        | Chatuchak District            | primary      |
|         556 | 2026-08-28 |     16 |     10.105 |      4.692 |       7.3  | busier than usual |          6 |       10.5   |             0.6 | True         | Dusit District                | secondary    |
|        1076 | 2026-08-28 |     16 |     19.577 |      9.518 |       7.13 | busier than usual |          6 |       19.167 |             0.7 | True         | Thon Buri District            | primary      |

![anomalies](figures/14_anomalies.png)

## C2 Peak hours (bootstrap over cameras, B = 1000)

| day_type   | window   |   peak_hour |   index_at_peak |   bootstrap_share_same_hour | peak_hour_90pct_range   |
|:-----------|:---------|------------:|----------------:|----------------------------:|:------------------------|
| weekday    | morning  |           7 |           0.678 |                       0.666 | 7-11                    |
| weekday    | evening  |          17 |           0.771 |                       0.994 | 17-17                   |
| weekend    | morning  |          11 |           0.634 |                       1     | 11-11                   |
| weekend    | evening  |          14 |           0.618 |                       0.993 | 14-14                   |

* weekday − weekend gap: CI excludes 0 at hours [6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20]; largest gap +0.299 at 7:00

![peaks](figures/15_peak_hours.png)

## C3 Rain effect (OLS with camera + hour + date fixed effects, SE clustered by camera)

| outcome          | variable         | rain                 |   effect |   ci_low |   ci_high |   p_value |   relative_to_dry |   n_camera_hours |   n_rainy |
|:-----------------|:-----------------|:---------------------|---------:|---------:|----------:|----------:|------------------:|-----------------:|----------:|
| traffic index    | rel_index        | any rain (>= 0.5 mm) |  -0.0199 |  -0.0281 |   -0.0116 |    0      |           -0.0352 |            10125 |      3498 |
| traffic index    | rel_index        | light (0.5-2 mm)     |  -0.0208 |  -0.0299 |   -0.0117 |    0      |           -0.0368 |            10125 |      2616 |
| traffic index    | rel_index        | moderate (2-5 mm)    |  -0.0167 |  -0.0288 |   -0.0046 |    0.0068 |           -0.0296 |            10125 |       817 |
| traffic index    | rel_index        | heavy (>5 mm)        |  -0.008  |  -0.0462 |    0.0302 |    0.6812 |           -0.0142 |            10125 |        65 |
| vehicles in view | mean_total       | any rain (>= 0.5 mm) |  -0.4387 |  -0.5882 |   -0.2892 |    0      |           -0.0385 |            10125 |      3498 |
| vehicles in view | mean_total       | light (0.5-2 mm)     |  -0.4461 |  -0.6134 |   -0.2788 |    0      |           -0.0391 |            10125 |      2616 |
| vehicles in view | mean_total       | moderate (2-5 mm)    |  -0.4165 |  -0.6159 |   -0.217  |    0      |           -0.0365 |            10125 |       817 |
| vehicles in view | mean_total       | heavy (>5 mm)        |  -0.282  |  -0.9404 |    0.3765 |    0.4013 |           -0.0247 |            10125 |        65 |
| motorcycle share | share_motorcycle | any rain (>= 0.5 mm) |  -0.0117 |  -0.0175 |   -0.0059 |    0.0001 |           -0.0429 |            10108 |      3493 |
| motorcycle share | share_motorcycle | light (0.5-2 mm)     |  -0.0103 |  -0.0164 |   -0.0042 |    0.0009 |           -0.0378 |            10108 |      2611 |
| motorcycle share | share_motorcycle | moderate (2-5 mm)    |  -0.0168 |  -0.0252 |   -0.0084 |    0.0001 |           -0.0616 |            10108 |       817 |
| motorcycle share | share_motorcycle | heavy (>5 mm)        |  -0.0216 |  -0.0385 |   -0.0048 |    0.0119 |           -0.0792 |            10108 |        65 |
| bus/truck share  | share_heavy      | any rain (>= 0.5 mm) |   0.0013 |  -0.001  |    0.0036 |    0.2595 |            0.0223 |            10108 |      3493 |
| bus/truck share  | share_heavy      | light (0.5-2 mm)     |   0.0011 |  -0.0013 |    0.0034 |    0.3781 |            0.018  |            10108 |      2611 |
| bus/truck share  | share_heavy      | moderate (2-5 mm)    |   0.0028 |  -0.0008 |    0.0065 |    0.1326 |            0.0477 |            10108 |       817 |
| bus/truck share  | share_heavy      | heavy (>5 mm)        |  -0.0095 |  -0.0174 |   -0.0015 |    0.0198 |           -0.1611 |            10108 |        65 |

![rain](figures/16_rain_effect.png)