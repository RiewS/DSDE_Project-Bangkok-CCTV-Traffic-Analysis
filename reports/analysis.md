# DS analyses

## Camera clusters (k-means on the weekday traffic shape)

* cameras clustered: 100 (need weekday data for >= 10 of the hours 06-20)
* silhouette by k: k=2: 0.185, k=3: 0.169, k=4: 0.102, k=5: 0.103, k=6: 0.106 -> **k = 2**

| cluster_name   |   cameras |   silhouette | top_road_class   |
|:---------------|----------:|-------------:|:-----------------|
| evening peak   |        27 |        0.016 | primary          |
| midday peak    |        73 |        0.248 | primary          |

![clusters](figures/13_camera_clusters.png)

## Anomalous camera-hours

* robust z against the same camera and hour of day on the other days (>= 4 days); flagged if |z| >= 3.5
* camera-hours checked: 2,439 | flagged: **104** (67 busier, 37 quieter)
* share raining when flagged: busier 31%, quieter 35% (all camera-hours: 33%)

### Top 10

|   camera_id | date       |   hour |   mean_pcu |   baseline |   robust_z | direction         |   n_images |   mean_total |   precipitation | is_raining   | district_en                   | road_class   |
|------------:|:-----------|-------:|-----------:|-----------:|-----------:|:------------------|-----------:|-------------:|----------------:|:-------------|:------------------------------|:-------------|
|        1060 | 2026-08-27 |     18 |      15.74 |     0.9975 |      19.89 | busier than usual |          1 |         14   |             0   | False        | Pom Prap Sattru Phai District | secondary    |
|        1103 | 2026-08-31 |     13 |      35.81 |    11.405  |      14.43 | busier than usual |          1 |         34   |             4.5 | True         | Thon Buri District            | primary      |
|        1195 | 2026-08-26 |      6 |      18.89 |     5.16   |      13.93 | busier than usual |          1 |         22   |             0   | False        | Thon Buri District            | primary      |
|         371 | 2026-08-31 |      6 |      10.65 |     0.665  |      13.47 | busier than usual |          1 |         14   |             0.1 | False        | Phra Nakhon District          | secondary    |
|        1071 | 2026-08-25 |     18 |       9.74 |     1.5    |      11.12 | busier than usual |          2 |         10.5 |             0   | False        | Chatuchak District            | primary      |
|         915 | 2026-08-26 |     12 |      22.66 |     8.82   |      10.58 | busier than usual |          1 |         21   |             0   | False        | Thon Buri District            | primary      |
|          32 | 2026-08-26 |     21 |      10    |     2.33   |      10.35 | busier than usual |          1 |         10   |             0   | False        | Thon Buri District            | primary      |
|         277 | 2026-08-25 |     19 |      33.4  |    13.32   |      10.17 | busier than usual |          1 |         33   |             0   | False        | Ratchathewi District          | primary      |
|         939 | 2026-08-26 |     19 |       8    |     0.5    |      10.12 | busier than usual |          1 |          8   |             0.3 | False        | Bang Kapi District            | primary      |
|         230 | 2026-08-26 |      6 |      13    |     3.33   |       9.81 | busier than usual |          1 |         13   |             0   | False        | Dusit District                | secondary    |

![anomalies](figures/14_anomalies.png)

## C2 Peak hours (bootstrap over cameras, B = 1000)

| day_type   | window   |   peak_hour |   index_at_peak |   bootstrap_share_same_hour | peak_hour_90pct_range   |
|:-----------|:---------|------------:|----------------:|----------------------------:|:------------------------|
| weekday    | morning  |           7 |           0.688 |                       0.625 | 7-11                    |
| weekday    | evening  |          16 |           0.778 |                       0.528 | 16-17                   |
| weekend    | morning  |          11 |           0.644 |                       0.7   | 10-11                   |
| weekend    | evening  |          14 |           0.625 |                       0.65  | 14-17                   |

* weekday − weekend gap: CI excludes 0 at hours [6, 7, 8, 15, 16, 17, 18, 19, 20]; largest gap +0.324 at 7:00

![peaks](figures/15_peak_hours.png)

## C3 Rain effect (OLS with camera + hour + date fixed effects, SE clustered by camera)

| outcome          | variable         | rain                 |   effect |   ci_low |   ci_high |   p_value |   relative_to_dry |   n_camera_hours |   n_rainy |
|:-----------------|:-----------------|:---------------------|---------:|---------:|----------:|----------:|------------------:|-----------------:|----------:|
| traffic index    | rel_index        | any rain (>= 0.5 mm) |  -0.0147 |  -0.0331 |    0.0037 |    0.1177 |           -0.0273 |             4950 |      1637 |
| traffic index    | rel_index        | light (0.5-2 mm)     |  -0.0123 |  -0.0329 |    0.0083 |    0.2408 |           -0.0229 |             4950 |      1236 |
| traffic index    | rel_index        | moderate (2-5 mm)    |  -0.0224 |  -0.0565 |    0.0116 |    0.1969 |           -0.0418 |             4950 |       373 |
| traffic index    | rel_index        | heavy (>5 mm)        |  -0.0742 |  -0.1923 |    0.0439 |    0.2182 |           -0.1381 |             4950 |        28 |
| vehicles in view | mean_total       | any rain (>= 0.5 mm) |  -0.2696 |  -0.6529 |    0.1136 |    0.1679 |           -0.0254 |             4950 |      1637 |
| vehicles in view | mean_total       | light (0.5-2 mm)     |  -0.3083 |  -0.6954 |    0.0788 |    0.1185 |           -0.0291 |             4950 |      1236 |
| vehicles in view | mean_total       | moderate (2-5 mm)    |  -0.1083 |  -0.7566 |    0.54   |    0.7434 |           -0.0102 |             4950 |       373 |
| vehicles in view | mean_total       | heavy (>5 mm)        |  -0.128  |  -2.2489 |    1.993  |    0.9059 |           -0.0121 |             4950 |        28 |
| motorcycle share | share_motorcycle | any rain (>= 0.5 mm) |  -0.0034 |  -0.0193 |    0.0125 |    0.6726 |           -0.0138 |             4754 |      1584 |
| motorcycle share | share_motorcycle | light (0.5-2 mm)     |  -0.0059 |  -0.022  |    0.0102 |    0.4728 |           -0.0239 |             4754 |      1190 |
| motorcycle share | share_motorcycle | moderate (2-5 mm)    |   0.0053 |  -0.0209 |    0.0314 |    0.6925 |            0.0213 |             4754 |       366 |
| motorcycle share | share_motorcycle | heavy (>5 mm)        |   0.0343 |  -0.0241 |    0.0927 |    0.2501 |            0.1387 |             4754 |        28 |
| bus/truck share  | share_heavy      | any rain (>= 0.5 mm) |   0.004  |  -0.0031 |    0.0111 |    0.2706 |            0.0637 |             4754 |      1584 |
| bus/truck share  | share_heavy      | light (0.5-2 mm)     |   0.0048 |  -0.0029 |    0.0125 |    0.2179 |            0.0772 |             4754 |      1190 |
| bus/truck share  | share_heavy      | moderate (2-5 mm)    |   0.0014 |  -0.0122 |    0.0149 |    0.8445 |            0.0217 |             4754 |       366 |
| bus/truck share  | share_heavy      | heavy (>5 mm)        |  -0.0168 |  -0.0441 |    0.0106 |    0.2293 |           -0.2678 |             4754 |        28 |

![rain](figures/16_rain_effect.png)