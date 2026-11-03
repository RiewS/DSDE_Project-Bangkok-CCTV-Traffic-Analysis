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