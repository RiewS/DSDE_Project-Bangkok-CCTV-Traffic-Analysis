# Gold layer: camera x hour traffic (teacher, confidence >= 0.3)

* usable images counted: 6,000 / 60,221 usable (61,319 total) | detections kept: 65,098
* camera-hours: 4,950 (4,861 flagged low_coverage, < 3 snapshots)
* vehicles in view per image: mean 10.8, median 9, max 54
* weather / air-quality join coverage: 100.0% / 100.0%; lanes imputed for 26 cameras
* PCU weights (assumption): {'Car': 1.0, 'Van': 1.0, 'Pickup': 1.0, 'Motorcycle': 0.33, 'Bus': 2.0, 'Truck': 2.5, 'Tuktuk': 0.75, 'Songthaew': 1.5}
* DuckDB: `data/gold/cctv.duckdb` (tables cameras, image_counts, camera_hour; views v_hourly_profile, v_camera_peaks, v_rain_effect, v_district_hour)

## Hourly profile (v_hourly_profile)

|   hour | is_weekend   |   camera_hours |   rel_index |   vehicles_in_view |   share_motorcycle |
|-------:|:-------------|---------------:|------------:|-------------------:|-------------------:|
|      6 | False        |              2 |       0.504 |              13.67 |              0.067 |
|      7 | False        |              4 |       0.575 |              10.67 |              0.308 |
|      8 | False        |              6 |       0.717 |              17    |              0.292 |
|      9 | False        |              4 |       0.503 |               7.48 |              0.184 |
|     10 | False        |              5 |       0.645 |              11.37 |              0.244 |
|     11 | False        |              4 |       0.494 |              14    |              0.423 |
|     12 | False        |              3 |       0.682 |              16.78 |              0.209 |
|     13 | False        |              3 |       0.715 |              18.53 |              0.226 |
|     14 | False        |              3 |       0.723 |              10.89 |              0.111 |
|     15 | False        |              2 |       0.688 |              13.5  |              0.131 |
|     16 | False        |              6 |       0.727 |              10.22 |              0.311 |
|     18 | False        |              4 |       0.818 |              15.5  |              0.289 |
|     19 | False        |              9 |       0.383 |               6.59 |              0.266 |
|     20 | False        |              7 |       0.24  |               4.99 |              0.15  |
|      6 | True         |              1 |       0.539 |               6.33 |              0.105 |
|      7 | True         |              5 |       0.293 |               5.6  |              0.343 |
|      8 | True         |              2 |       0.507 |              10.67 |              0.254 |
|      9 | True         |              1 |       0.546 |               3.33 |              0.2   |
|     10 | True         |              1 |       0.582 |               3.67 |              0.273 |
|     11 | True         |              2 |       0.511 |               8.17 |              0.108 |
|     12 | True         |              2 |       0.679 |              14.33 |              0.208 |
|     13 | True         |              1 |       0.726 |              19.67 |              0.186 |
|     14 | True         |              2 |       0.621 |               6    |              0.104 |
|     15 | True         |              2 |       0.474 |              10    |              0.252 |
|     16 | True         |              2 |       0.523 |               6.5  |              0.212 |
|     18 | True         |              2 |       0.088 |               2.83 |              0.515 |
|     19 | True         |              2 |       0.146 |               3.17 |              0.222 |
|     20 | True         |              2 |       0.154 |               2.83 |              0.059 |

## Rain effect (v_rain_effect)

| is_raining   |   camera_hours |   rel_index |   share_motorcycle |
|:-------------|---------------:|------------:|-------------------:|
| False        |             57 |       0.533 |              0.243 |
| True         |             32 |       0.506 |              0.243 |

## Top 10 cameras at the weekday evening peak (v_camera_peaks)

|   camera_id | location_en                                                               | district_en          | road_class   |   am_peak |   pm_peak |   mean_pcu |   pcu_per_lane |
|------------:|:--------------------------------------------------------------------------|:---------------------|:-------------|----------:|----------:|-----------:|---------------:|
|         170 | Footbridge near  Nawati Somdet Ya Hospital on Phahon Yothin Road          | Phaya Thai District  | primary      |   nan     |     1.559 |       5.19 |           1.73 |
|         137 | Footbridge near Big C Extra Entrance to Soi Lat Phrao 7 on Lat Phrao Road | Chatuchak District   | primary      |   nan     |     0.918 |       8.08 |           2.69 |
|          11 | Traffic Lights near Soi Rajavithi  6 on Rajavithi  Road                   | Ratchathewi District | primary      |   nan     |     0.75  |      34.14 |          17.07 |
|         301 | Aoo Tong Nok Intersection                                                 | Dusit District       | secondary    |   nan     |     0.044 |       2.78 |           0.7  |
|         225 | Footbridge near The Criminal Court on  Ratchadaphisek Road                | Chatuchak District   | primary      |   nan     |   nan     |      14.49 |           3.62 |
|         277 | Footbridge near Soi Rang Nam on Phayathai Road                            | Ratchathewi District | primary      |     0.851 |   nan     |      32.19 |          10.73 |
|        1408 | Central barrier in front of Cyber World Tower on Thiam Ruam Mit Road      | Huai Khwang District | primary      |   nan     |   nan     |       6.08 |           1.52 |
|         176 | Footbridge in front of Chatuchak Park on Phahon Yothin Road               | Chatuchak District   | primary      |   nan     |   nan     |       2.8  |           0.93 |
|         619 | Pathum Wan  Intersection                                                  | Pathum Wan District  | primary      |   nan     |   nan     |       2.44 |           2.44 |
|         178 | Footbridge in front of  PHYATHAI HOSPITAL 2 on Phahon Yothin Road         | Phaya Thai District  | primary      |   nan     |   nan     |      16.56 |           5.52 |