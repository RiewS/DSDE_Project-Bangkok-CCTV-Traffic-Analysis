# Gold layer: camera x hour traffic (student, confidence >= 0.2)

* usable images counted: 60,221 / 60,221 usable (61,319 total) | detections kept: 694,561
* camera-hours: 10,580 (455 flagged low_coverage, < 3 snapshots)
* vehicles in view per image: mean 11.5, median 10, max 70
* weather / air-quality join coverage: 100.0% / 100.0%; lanes imputed for 26 cameras
* PCU weights (assumption): {'Car': 1.0, 'Van': 1.0, 'Pickup': 1.0, 'Motorcycle': 0.33, 'Bus': 2.0, 'Truck': 2.5, 'Tuktuk': 0.75, 'Songthaew': 1.5}
* DuckDB: `data/gold/cctv.duckdb` (tables cameras, image_counts, camera_hour; views v_hourly_profile, v_camera_peaks, v_rain_effect, v_district_hour)

## Hourly profile (v_hourly_profile)

|   hour | is_weekend   |   camera_hours |   rel_index |   vehicles_in_view |   share_motorcycle |
|-------:|:-------------|---------------:|------------:|-------------------:|-------------------:|
|      6 | False        |            397 |       0.499 |              10.02 |              0.258 |
|      7 | False        |            397 |       0.678 |              14.56 |              0.318 |
|      8 | False        |            397 |       0.651 |              14.26 |              0.336 |
|      9 | False        |            496 |       0.639 |              13.04 |              0.301 |
|     10 | False        |            496 |       0.638 |              12.56 |              0.283 |
|     11 | False        |            496 |       0.666 |              12.9  |              0.277 |
|     12 | False        |            496 |       0.673 |              13.13 |              0.266 |
|     13 | False        |            495 |       0.668 |              12.91 |              0.25  |
|     14 | False        |            494 |       0.675 |              13.18 |              0.252 |
|     15 | False        |            496 |       0.699 |              13.77 |              0.255 |
|     16 | False        |            497 |       0.733 |              14.47 |              0.263 |
|     17 | False        |            496 |       0.77  |              16.1  |              0.297 |
|     18 | False        |            496 |       0.578 |              12.28 |              0.284 |
|     19 | False        |            496 |       0.345 |               7.16 |              0.246 |
|     20 | False        |            495 |       0.276 |               5.84 |              0.243 |
|      6 | True         |            199 |       0.281 |               5.49 |              0.299 |
|      7 | True         |            199 |       0.379 |               7.54 |              0.301 |
|      8 | True         |            199 |       0.479 |               9.48 |              0.267 |
|      9 | True         |            199 |       0.538 |              10.71 |              0.275 |
|     10 | True         |            200 |       0.588 |              11.36 |              0.244 |
|     11 | True         |            198 |       0.634 |              12.39 |              0.244 |
|     12 | True         |            199 |       0.664 |              12.96 |              0.237 |
|     13 | True         |            199 |       0.624 |              12.11 |              0.225 |
|     14 | True         |            199 |       0.618 |              11.87 |              0.208 |
|     15 | True         |            199 |       0.524 |               9.95 |              0.167 |
|     16 | True         |            199 |       0.575 |              11.21 |              0.191 |
|     17 | True         |            199 |       0.566 |              11.42 |              0.212 |
|     18 | True         |            199 |       0.377 |               7.55 |              0.225 |
|     19 | True         |            199 |       0.252 |               5.15 |              0.226 |
|     20 | True         |            199 |       0.251 |               5.16 |              0.232 |

## Rain effect (v_rain_effect)

| is_raining   |   camera_hours |   rel_index |   share_motorcycle |
|:-------------|---------------:|------------:|-------------------:|
| True         |           3498 |       0.599 |              0.245 |
| False        |           6627 |       0.564 |              0.273 |

## Top 10 cameras at the weekday evening peak (v_camera_peaks)

|   camera_id | location_en                                                                                               | district_en          | road_class   |   am_peak |   pm_peak |   mean_pcu |   pcu_per_lane |
|------------:|:----------------------------------------------------------------------------------------------------------|:---------------------|:-------------|----------:|----------:|-----------:|---------------:|
|         141 | Footbridge in front of PTT Public Company Limited near Soi Vibhavadi Rangsit 11 on Vibhavadi Rangsit Road | Chatuchak District   | trunk        |     0.594 |     1.346 |       8.2  |           2.73 |
|         176 | Footbridge in front of Chatuchak Park on Phahon Yothin Road                                               | Chatuchak District   | primary      |     0.46  |     1.143 |       7.16 |           2.39 |
|        1076 | Footbridge near Soi Thoet Thai 21 on Ratchaphruek Road                                                    | Thon Buri District   | primary      |     0.345 |     1.054 |       8.55 |           2.85 |
|         196 | Footbridge in front of Makro on Narathiwas Road                                                           | Sathon District      | primary      |     0.454 |     1.046 |       6.6  |           1.32 |
|         250 | Footbridge near Soi Phetchaburi 38 on Phetchaburi Road                                                    | Huai Khwang District | primary      |     0.592 |     1.031 |      17.38 |           5.79 |
|         170 | Footbridge near  Nawati Somdet Ya Hospital on Phahon Yothin Road                                          | Phaya Thai District  | primary      |     0.321 |     1.018 |       2.92 |           0.97 |
|         135 | Footbridge in front of Toyota Sure on  Ratchadaphisek Road                                                | Chatuchak District   | primary      |     0.785 |     0.988 |      18.28 |           4.57 |
|         219 | Footbridge near Soi Ratchadaphisek 14 on Ratchadaphisek Road                                              | Din Daeng District   | primary      |     0.797 |     0.985 |      13.02 |           3.25 |
|          82 | Footbridge near Soi Ratchaprarop 3 on Ratchaprarop Road                                                   | Ratchathewi District | secondary    |     0.325 |     0.975 |      13.25 |           3.31 |
|         599 | Surasak Intersection                                                                                      | Bang Rak District    | secondary    |     0.651 |     0.957 |      17    |           4.25 |