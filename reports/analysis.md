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

* robust z against the same camera and hour of day on the other days of the same type (weekday / weekend, >= 4 days); flagged if |z| >= 3.5. Weekend camera-hours are not checked (only 2 weekend days, baseline needs 4).
* camera-hours checked: 7,096 | flagged: **88** (72 busier, 16 quieter)
* share raining when flagged: busier 36%, quieter 56% (all camera-hours: 35%)

### Top 10

|   camera_id | date       |   hour |   mean_pcu |   baseline |   robust_z | direction         |   n_images |   mean_total |   precipitation | is_raining   | district_en             | road_class   |
|------------:|:-----------|-------:|-----------:|-----------:|-----------:|:------------------|-----------:|-------------:|----------------:|:-------------|:------------------------|:-------------|
|         224 | 2026-08-31 |     19 |     27.84  |      9.79  |      12.44 | busier than usual |          6 |       30.833 |             0.9 | True         | Chatuchak District      | primary      |
|         556 | 2026-08-28 |     15 |     12.578 |      3.658 |      12.03 | busier than usual |          6 |       12.667 |             2.6 | True         | Dusit District          | secondary    |
|         224 | 2026-08-28 |     19 |     24.01  |      9.79  |       9.8  | busier than usual |          6 |       26.5   |             0   | False        | Chatuchak District      | primary      |
|         118 | 2026-08-31 |     13 |     14.78  |      6.148 |       9.47 | busier than usual |          6 |       23.833 |             2.2 | True         | Din Daeng District      | primary      |
|         619 | 2026-08-28 |     16 |      9.16  |      3.165 |       8.09 | busier than usual |          6 |        9.833 |             0.7 | True         | Pathum Wan District     | primary      |
|         913 | 2026-08-28 |     17 |     21.615 |      7.632 |       7.88 | busier than usual |          6 |       23.333 |             0.1 | False        | Samphanthawong District | primary      |
|        1368 | 2026-08-28 |     18 |     12.637 |      5.87  |       7.78 | busier than usual |          6 |       11.5   |             0   | False        | Dusit District          | secondary    |
|         556 | 2026-08-28 |     16 |     10.105 |      4.545 |       7.5  | busier than usual |          6 |       10.5   |             0.6 | True         | Dusit District          | secondary    |
|         556 | 2026-08-28 |     19 |      7.273 |      1.718 |       7.49 | busier than usual |          6 |        8     |             0   | False        | Dusit District          | secondary    |
|        1070 | 2026-08-25 |     16 |     19.21  |      9.27  |       7.23 | busier than usual |          6 |       20.167 |             2.8 | True         | Chatuchak District      | primary      |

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

## D1 Commuter corridors vs leisure destinations (weekend PCU / weekday PCU, 09-17 h)

* weekday baseline = Mon, Tue, Wed, Thu (Friday 28 Aug left out); weekend = Sat + Sun, **one weekend only**
* median ratio 0.89; busier on weekends: 15 cameras; commuter corridors (< 0.7): 6; in between: 79

### Busier on weekends

|   camera_id | location_en                                                 | district_en                   |   weekday_pcu |   weekend_ratio |   sat_ratio |   sun_ratio |
|------------:|:------------------------------------------------------------|:------------------------------|--------------:|----------------:|------------:|------------:|
|         301 | Aoo Tong Nok Intersection                                   | Dusit District                |         5.372 |           1.266 |       1.292 |       1.24  |
|         239 | Footbridge near Triamudomsuksa School on Phayathai Road     | Pathum Wan District           |         6.077 |           1.161 |       1.049 |       1.273 |
|         176 | Footbridge in front of Chatuchak Park on Phahon Yothin Road | Chatuchak District            |         7.55  |           1.122 |       1.165 |       1.08  |
|         619 | Pathum Wan  Intersection                                    | Pathum Wan District           |         2.284 |           1.122 |       0.934 |       1.31  |
|         228 | In front of Klang Hospital on Luang Road                    | Pom Prap Sattru Phai District |         8.302 |           1.081 |       1.436 |       0.726 |
|         556 | Vajira Intersection                                         | Dusit District                |         4.192 |           1.041 |       0.818 |       1.264 |
|        1103 | 17/5000 Ratchada-Ratchaphruek Intersection                  | Thon Buri District            |        18.425 |           1.03  |       1.081 |       0.978 |
|         411 | Phra Athit Road                                             | Phra Nakhon District          |         4.966 |           1.028 |       1.023 |       1.034 |
|         395 | Sao Chingcha Intersection                                   | Phra Nakhon District          |        11.141 |           1.021 |       1.107 |       0.934 |
|         256 | Footbridge near Soi Phetchaburi 27 on Phetchaburi Road      | Ratchathewi District          |        18.34  |           1.012 |       1.21  |       0.813 |

### Most commuter-only

|   camera_id | location_en                                                                                               | district_en          |   weekday_pcu |   weekend_ratio |   sat_ratio |   sun_ratio |
|------------:|:----------------------------------------------------------------------------------------------------------|:---------------------|--------------:|----------------:|------------:|------------:|
|         196 | Footbridge in front of Makro on Narathiwas Road                                                           | Sathon District      |         8.305 |           0.55  |       0.608 |       0.493 |
|         206 | Footbridge near Soi Narathiwas 20 on Narathiwas Road                                                      | Yan Nawa District    |         5.546 |           0.579 |       0.446 |       0.712 |
|        1361 | In front of The Bank of Thailand: BOT on Sam Sen Road                                                     | Phra Nakhon District |         7.451 |           0.634 |       0.62  |       0.648 |
|         141 | Footbridge in front of PTT Public Company Limited near Soi Vibhavadi Rangsit 11 on Vibhavadi Rangsit Road | Chatuchak District   |         9.408 |           0.646 |       0.64  |       0.652 |
|         170 | Footbridge near  Nawati Somdet Ya Hospital on Phahon Yothin Road                                          | Phaya Thai District  |         3.315 |           0.671 |       0.666 |       0.675 |
|        1063 | Opposite Chitralada Palace                                                                                | Dusit District       |         3.878 |           0.689 |       0.862 |       0.517 |
|         188 | Footbridge near Soi Rama 3 Soi68 on Rama 3 Road                                                           | Yan Nawa District    |        14.633 |           0.703 |       0.829 |       0.577 |
|        1368 | Lan Phra Rup Intersection                                                                                 | Dusit District       |         9.58  |           0.712 |       0.859 |       0.564 |
|          18 | Saphan Daeng Intersection                                                                                 | Dusit District       |        11.982 |           0.735 |       0.837 |       0.633 |
|         158 | Footbridge near Soi Charoen Nakhon 46 on Charoen Nakhon Road                                              | Khlong San District  |        13.268 |           0.739 |       0.8   |       0.678 |

## D2 Rain effect by time of day (OLS, camera + hour + date fixed effects, SE clustered by camera)

| block   |   effect |   ci_low |   ci_high |   p_value |   relative_to_dry |   n_rainy |   n_camera_hours |
|:--------|---------:|---------:|----------:|----------:|------------------:|----------:|-----------------:|
| 06-10 h |  -0.0057 |  -0.0209 |    0.0094 |    0.4588 |           -0.0099 |       519 |             3179 |
| 11-15 h |  -0.0219 |  -0.0316 |   -0.0121 |    0      |           -0.033  |      1756 |             3471 |
| 16-19 h |  -0.0153 |  -0.0308 |    0.0002 |    0.0532 |           -0.0281 |      1126 |             2781 |
| 20-21 h |  -0.094  |  -0.1174 |   -0.0705 |    0      |           -0.3366 |        97 |              694 |

* the weather comes from 9 grid cells for 100 cameras, so rain is measured coarsely and the true effect is probably larger
* 20-21 h: the detector is weaker after dark and in rain, so that estimate mixes traffic and detection

## D3 One shared citywide pattern

| scope           | pattern   |   variance_explained |
|:----------------|:----------|---------------------:|
| all hours 06-20 | pattern 1 |               0.4884 |
| all hours 06-20 | pattern 2 |               0.1001 |
| all hours 06-20 | pattern 3 |               0.0486 |
| all hours 06-20 | pattern 4 |               0.0299 |
| all hours 06-20 | pattern 5 |               0.0194 |
| daytime 06-17   | pattern 1 |               0.3303 |
| daytime 06-17   | pattern 2 |               0.0928 |
| daytime 06-17   | pattern 3 |               0.0745 |
| daytime 06-17   | pattern 4 |               0.0368 |
| daytime 06-17   | pattern 5 |               0.0276 |

Predicting each camera from the top-k patterns of the other cameras, tested on days held out (leave-one-day-out R2):

| scope           |   patterns_used |   median_r2 |   share_cameras_r2_above_0.5 |
|:----------------|----------------:|------------:|-----------------------------:|
| all hours 06-20 |               1 |       0.5   |                         0.5  |
| all hours 06-20 |               2 |       0.574 |                         0.67 |
| all hours 06-20 |               3 |       0.612 |                         0.75 |
| all hours 06-20 |               5 |       0.618 |                         0.79 |
| all hours 06-20 |               8 |       0.621 |                         0.73 |
| daytime 06-17   |               1 |       0.295 |                         0.11 |
| daytime 06-17   |               2 |       0.324 |                         0.23 |
| daytime 06-17   |               3 |       0.412 |                         0.33 |
| daytime 06-17   |               5 |       0.428 |                         0.3  |
| daytime 06-17   |               8 |       0.413 |                         0.39 |

### Cameras least like the others (daytime, 3 patterns)

|   camera_id | location_en                                                 | district_en          |   r2_3_patterns_all_hours |   r2_3_patterns_daytime |
|------------:|:------------------------------------------------------------|:---------------------|--------------------------:|------------------------:|
|         500 | Pra Tu Num Intersection                                     | Ratchathewi District |                     0.441 |                  -0.001 |
|         301 | Aoo Tong Nok Intersection                                   | Dusit District       |                     0.552 |                   0.003 |
|          32 | Bang Yi Rue Intersection  on Phetkasem Road                 | Thon Buri District   |                     0.438 |                   0.019 |
|         939 |                                                             | Bang Kapi District   |                     0.318 |                   0.026 |
|         239 | Footbridge near Triamudomsuksa School on Phayathai Road     | Pathum Wan District  |                     0.094 |                   0.032 |
|         619 | Pathum Wan  Intersection                                    | Pathum Wan District  |                     0.044 |                   0.053 |
|         576 | Bang Lamphu Intersection                                    | Phra Nakhon District |                     0.458 |                   0.137 |
|         177 | Footbridge in front of Chatuchak Park on Phahon Yothin Road | Chatuchak District   |                     0.093 |                   0.148 |

## D4 Tidal flow in close camera pairs: tested and REJECTED

* idea: two cameras < 150 m apart are usually the two directions of one road, so the busier side should swap between morning (06-09 h) and evening (16-19 h)
* first look (not valid): the same morning-minus-evening sign on all 4 weekdays for 10 of 21 close pairs, judged against a 12.5% per-pair chance level
* placebo over all 4,753 camera pairs: **54%** keep the same sign on every weekday and **40%** also flip, so any two cameras have a stable morning/evening difference; 12.5% was the wrong chance level
* close pairs (n = 21): tide rate 43%; pairs > 3 km apart: 41%. Median tide size 0.09 for close pairs vs 0.19 for far pairs
* a real tide would make the two sides opposite (one evening-heavy, one morning-heavy): 38% of close pairs have opposite tilt vs 51% of random pairs; correlation of the two sides' tilt = +0.53 (positive: neighbours share their rhythm); permutation p for "more opposite than random" = 0.91
* conclusion: **no tidal-flow signal beyond chance in this data**; neighbouring cameras tend to share their morning/evening tilt. The earlier dashboard section and insight were withdrawn

## D5 Friday 28 Aug: the afternoon surge vs weather and road type

### Ratio to the same camera at the same hour on Mon-Thu (daytime camera-hours)

| kind               | day        |   06-09 |   10-13 |   14-16 |   17-20 |
|:-------------------|:-----------|--------:|--------:|--------:|--------:|
| busier on weekends | Fri 28 Aug |    0.96 |    1.13 |    1.4  |    1.24 |
| busier on weekends | Sat 29 Aug |    0.87 |    1.16 |    1.08 |    0.86 |
| busier on weekends | Sun 30 Aug |    0.85 |    1.08 |    1.04 |    0.96 |
| commuter corridor  | Fri 28 Aug |    0.94 |    1.04 |    1.28 |    1.08 |
| commuter corridor  | Sat 29 Aug |    0.56 |    0.87 |    0.74 |    0.54 |
| commuter corridor  | Sun 30 Aug |    0.54 |    0.77 |    0.7  |    0.41 |
| in between         | Fri 28 Aug |    0.99 |    1.03 |    1.09 |    1.13 |
| in between         | Sat 29 Aug |    0.75 |    1.02 |    0.84 |    0.78 |
| in between         | Sun 30 Aug |    0.61 |    0.88 |    0.81 |    0.68 |

### Citywide index at 14-16 h, with the share of cameras raining

| day        |   index |   rain_share |
|:-----------|--------:|-------------:|
| Tue 25 Aug |   0.706 |        0.816 |
| Wed 26 Aug |   0.696 |        0.184 |
| Thu 27 Aug |   0.66  |        0.077 |
| Fri 28 Aug |   0.771 |        1     |
| Sat 29 Aug |   0.587 |        1     |
| Sun 30 Aug |   0.557 |        0.783 |
| Mon 31 Aug |   0.678 |        1     |

### Friday vs weekday afternoons with similar rain (14-16 h, per camera)

| reference                              | reference_days   |   reference_index |   friday_index |   friday_vs_reference |   ci_low |   ci_high |   share_cameras_higher |   cameras |
|:---------------------------------------|:-----------------|------------------:|---------------:|----------------------:|---------:|----------:|-----------------------:|----------:|
| wet weekdays (≥80% of cameras raining) | Tue 25, Mon 31   |             0.692 |          0.772 |                 0.135 |    0.08  |     0.189 |                   0.72 |       100 |
| dry-ish weekdays (< 80% raining)       | Wed 26, Thu 27   |             0.678 |          0.772 |                 0.162 |    0.107 |     0.217 |                   0.8  |       100 |

* one Friday only: this separates the day from the weather, not "Fridays" from "this particular day" (payday, an event, or a weekly habit all fit)
* the fire at Khlong Thom started after the data ends (about 20:45), so it cannot explain a surge that builds from 15:00

## D6 Weekdays are a motorcycle city, weekends a car city (weekend / weekday, same camera, 09-17 h, Friday 28 Aug left out)

| group                 |   all weather |   dry hours only |   Saturday only |   Sunday only |
|:----------------------|--------------:|-----------------:|----------------:|--------------:|
| cars / vans / pickups |          0.97 |             0.97 |            0.98 |          0.91 |
| motorcycles           |          0.71 |             0.76 |            0.74 |          0.68 |
| buses / trucks        |          0.65 |             0.68 |            0.79 |          0.52 |
| all vehicles (PCU)    |          0.89 |             0.91 |            0.93 |          0.82 |

* cars / vans / pickups: 0.97 (90% interval over cameras 0.92 to 0.98, 100 cameras)
* motorcycles: 0.71 (90% interval over cameras 0.70 to 0.73, 100 cameras)
* buses / trucks: 0.65 (90% interval over cameras 0.61 to 0.69, 100 cameras)
* all vehicles (PCU): 0.89 (90% interval over cameras 0.87 to 0.90, 100 cameras)
* motorcycles fall more than cars at **91%** of cameras (Wilcoxon p = 4.6e-16); median gap 0.24
* motorcycle share of vehicles in view: weekdays 26.6% to 27.5%, weekend 21.8% to 22.1%
* the drop does not come from rain (dry-hours-only row) and holds on both Saturday and Sunday; one weekend only
* the detector finds only about 17% of motorcycles at IoU 0.5 (AP@50), but it misses the same share on weekdays and weekends in daytime, and denser weekday traffic hides more of them, so the true gap is if anything larger

### Where motorcycles drop most: scraped OSM data (offices, retail and food within 300 m, lanes; road-class dummies included)

| term                           |    coef |   ci_low |   ci_high |   p_value |   n |
|:-------------------------------|--------:|---------:|----------:|----------:|----:|
| offices within 300 m (log)     | -0.036  |  -0.0773 |    0.0053 |    0.0879 |  74 |
| retail within 300 m (log)      |  0.023  |  -0.0558 |    0.1018 |    0.5671 |  74 |
| food places within 300 m (log) | -0.0225 |  -0.1074 |    0.0625 |    0.6043 |  74 |
| lanes (per extra lane)         | -0.0529 |  -0.0929 |   -0.013  |    0.0094 |  74 |

* R2 = 0.17: the scraped attributes explain little of the variation; the drop is nearly universal. Median ratios by road class:

| road_class   |   car_ratio |   moto_ratio |   heavy_ratio |   cameras |
|:-------------|------------:|-------------:|--------------:|----------:|
| motorway     |        0.97 |         0.66 |          0.66 |         4 |
| primary      |        0.98 |         0.73 |          0.61 |        56 |
| secondary    |        0.89 |         0.71 |          0.77 |        32 |
| tertiary     |        0.99 |         0.71 |          1.01 |         5 |
| trunk        |        1.01 |         0.79 |          0.61 |         3 |

## D7 The weekday evening peak: how sharp, how robust, and what the scraped data says

* weekday index at 17:00 = 0.770 (all weekdays), 0.746 (without Friday); midday plateau 11-14 h = 0.670 / 0.667; so the evening peak is **+15% / +12%** above the midday plateau
* morning: index 0.638 to 0.678 for 07-10 h, no distinct peak

| date       | day        |   peak_hour_15_20 |   index_16 |   index_17 |   rain_share_17h |   rain_share_15_17h |   cameras |
|:-----------|:-----------|------------------:|-----------:|-----------:|-----------------:|--------------------:|----------:|
| 2026-08-25 | Tue 25 Aug |                16 |      0.732 |      0.694 |            0     |               0.602 |       100 |
| 2026-08-26 | Wed 26 Aug |                17 |      0.705 |      0.759 |            0     |               0.007 |       100 |
| 2026-08-27 | Thu 27 Aug |                17 |      0.685 |      0.787 |            0.96  |               0.394 |        99 |
| 2026-08-28 | Fri 28 Aug |                17 |      0.843 |      0.867 |            0     |               0.667 |       100 |
| 2026-08-31 | Mon 31 Aug |                17 |      0.698 |      0.743 |            0.788 |               0.929 |       100 |

* the peak is at 17:00 on 4 of 5 weekdays, on rainy afternoons (share of cameras raining at 17 h: Tue 0%, Wed 0%, Thu 96%, Fri 0%, Mon 79%) and dry ones alike

### Do the scraped attributes separate the 23 evening-peak cameras from the rest? (Mann-Whitney)

| variable            |   evening_peak_median |   other_median |   p_value |   n_evening |
|:--------------------|----------------------:|---------------:|----------:|------------:|
| lanes               |                   3.5 |              4 |     0.978 |          16 |
| retail POIs         |                   8   |              7 |     0.997 |          23 |
| food POIs           |                   6   |              6 |     0.944 |          23 |
| office POIs         |                   1   |              1 |     0.798 |          23 |
| district population |              119708   |          78175 |     0.052 |          23 |

* no scraped road, POI or district attribute is significant at 5%
* most evening-peak-heavy district: Chatuchak District (8 of 16 cameras), Fisher p = 0.009, 0.12 after correcting for the 13 districts tested (not significant)

## D8 What the scraped data says about commuter corridors vs leisure destinations

### The 15 cameras busier on weekends vs all others (scraped OSM POIs within 300 m, lanes)

| variable   |   group_median |   rest_median |   p_value |   n_group |   spearman_with_weekend_ratio |   spearman_p |   n_with_data |
|:-----------|---------------:|--------------:|----------:|----------:|------------------------------:|-------------:|--------------:|
| retail     |             15 |             7 |     0.162 |        15 |                         0.122 |        0.228 |           100 |
| food       |             12 |             5 |     0.066 |        15 |                         0.144 |        0.154 |           100 |
| market     |              0 |             0 |     0.967 |        15 |                        -0.003 |        0.974 |           100 |
| lodging    |              1 |             1 |     0.248 |        15 |                         0.08  |        0.428 |           100 |
| nightlife  |              0 |             0 |     0.337 |        15 |                         0.035 |        0.728 |           100 |
| office     |              1 |             1 |     0.816 |        15 |                        -0.116 |        0.252 |           100 |
| lanes      |              3 |             4 |     0.273 |         9 |                        -0.369 |        0.001 |            74 |

### The 6 commuter corridors vs all others

| variable   |   group_median |   rest_median |   p_value |   n_group |   spearman_with_weekend_ratio |   spearman_p |   n_with_data |
|:-----------|---------------:|--------------:|----------:|----------:|------------------------------:|-------------:|--------------:|
| retail     |            5   |             8 |     0.705 |         6 |                         0.122 |        0.228 |           100 |
| food       |            4.5 |             6 |     0.994 |         6 |                         0.144 |        0.154 |           100 |
| market     |            0   |             0 |     0.567 |         6 |                        -0.003 |        0.974 |           100 |
| lodging    |            0.5 |             1 |     0.57  |         6 |                         0.08  |        0.428 |           100 |
| nightlife  |            0   |             0 |     0.547 |         6 |                         0.035 |        0.728 |           100 |
| office     |            2   |             1 |     0.278 |         6 |                        -0.116 |        0.252 |           100 |
| lanes      |            5   |             3 |     0.013 |         3 |                        -0.369 |        0.001 |            74 |

* POIs explain little: food places are the closest to significant for leisure cameras (median 12 vs 5 within 300 m, p = 0.07)
* the clearest marker is road width: Spearman -0.37 between lanes and the weekend ratio (p = 0.001, 74 cameras with OSM lane data); only 3 of the 6 commuter corridors have lane data, so the corridor-vs-rest test on lanes is thin
* with one weekend and 15 / 6 cameras, treat these as hints, not proof

## D9 What do the scraped data explain? (weather, air quality, OSM roads and POIs, district population)

### 9a. Does scraped weather or air quality help predict a camera-hour on an unseen day? (baseline = same camera, hour and day type on the other days; linear model on the leftover, leave-one-day-out)

| feature_set                                        | scope                   |   mse_improvement_pct |   in_sample_r2_pct |   baseline_rmse |   camera_hours |
|:---------------------------------------------------|:------------------------|----------------------:|-------------------:|----------------:|---------------:|
| rain (yes / no)                                    | weekdays without Friday |                -1.219 |              0.461 |           0.153 |           5651 |
| rain + millimetres                                 | weekdays without Friday |                -1.579 |              0.488 |           0.153 |           5651 |
| all weather (+ temperature, humidity, cloud, wind) | weekdays without Friday |                -4.167 |              1.173 |           0.153 |           5651 |
| air quality only (PM2.5, NO2, CO)                  | weekdays without Friday |                -5.081 |              1.335 |           0.153 |           5651 |
| weather + air quality                              | weekdays without Friday |                -4.896 |              2.08  |           0.153 |           5651 |
| rain (yes / no)                                    | all days                |                -1.969 |              0.103 |           0.166 |          10112 |
| rain + millimetres                                 | all days                |                -2.184 |              0.103 |           0.166 |          10112 |
| all weather (+ temperature, humidity, cloud, wind) | all days                |                -2.539 |              1.082 |           0.166 |          10112 |
| air quality only (PM2.5, NO2, CO)                  | all days                |                -3.292 |              0.542 |           0.166 |          10112 |
| weather + air quality                              | all days                |                -3.588 |              1.565 |           0.166 |          10112 |

* rain explains only **0.46%** of the camera-hour variation left after the usual-day baseline, and every feature set is *worse* than the baseline out of sample (negative = worse): the rain effect is real (D2) but far too small, and weather varies on too few days, to help prediction
* PM2.5, NO2 and CO come from the CAMS model, not stations (Air4Thai has no history for this week); they add nothing

### 9b. Does rain cut traffic more in shop / food areas (discretionary trips) than office areas (commutes)? (FE regression, effect on the traffic index, per 1 SD)

| term                                   |   effect |   ci_low |   ci_high |   p_value |   cameras |
|:---------------------------------------|---------:|---------:|----------:|----------:|----------:|
| rain, average block                    |  -0.0199 |  -0.0283 |   -0.0115 |    0      |       100 |
| extra with +1 SD shops and food places |  -0.0107 |  -0.0222 |    0.0007 |    0.066  |       100 |
| extra with +1 SD offices               |  -0.003  |  -0.0142 |    0.0083 |    0.6072 |       100 |
| extra with +1 SD district population   |  -0.0069 |  -0.0174 |    0.0035 |    0.1934 |       100 |
| extra on roads with 4+ lanes (OSM)     |  -0.0043 |  -0.0233 |    0.0147 |    0.6587 |       100 |

* direction as expected for shops and food (more loss), borderline at 5%; no sign of a difference for offices, district population or wide roads

### 9c. Three hypotheses written down before testing (Holm-corrected over the three)

| hypothesis                                              | scraped_variable         |   spearman |   p_value |   cameras |   p_holm |
|:--------------------------------------------------------|:-------------------------|-----------:|----------:|----------:|---------:|
| lunch bump (12-13 h vs 10-11 and 14-15 h)               | food places within 300 m |     0.3008 |    0.0024 |       100 |   0.0071 |
| sharper morning (07-09 h vs 11-14 h)                    | offices within 300 m     |    -0.1131 |    0.2625 |       100 |   0.525  |
| stronger weekend afternoon (14-17 h, weekend / weekday) | retail within 300 m      |     0.1065 |    0.2915 |       100 |   0.525  |

* lunch bump by food-place tercile: {'fewest food places': 0.956, 'middle': 1.025, 'most food places': 1.053}; a dose-response. Placebo windows (same ratio at hours where no lunch is expected), Spearman with food places: 11-12 h vs 09-10 & 13-14 h: +0.00, 15-16 h vs 13-14 & 17-18 h: -0.22, 09-10 h vs 07-08 & 11-12 h: +0.10
* one placebo window is also associated (|rho| >= 0.2), so food-dense blocks have a different midday-to-afternoon shape; the data do not show the effect is specific to lunch
* but controlling for retail, offices, lodging and road class the food coefficient is +0.051 (p = 0.14): food counts are entangled with overall commercial density, so read it as "dense commercial blocks have a lunch bump"

### 9d. How much of a camera's behaviour can ALL scraped static attributes predict? (ridge, leave-one-district-out)

| target                        |   out_of_fold_r2 |   correlation |   cameras |   features |
|:------------------------------|-----------------:|--------------:|----------:|-----------:|
| evening tilt (log PM / AM)    |           -0.098 |        -0.05  |       100 |         15 |
| weekend / weekday traffic     |           -0.036 |        -0.122 |       100 |         15 |
| weekend / weekday motorcycles |           -0.004 |         0.182 |       100 |         15 |
| lunch bump                    |            0.023 |         0.157 |       100 |         15 |
| morning sharpness             |            0.034 |         0.201 |       100 |         15 |

* out-of-fold R2 is about 0 for every target: the scraped context (POIs, lanes, road class, one-way, district population) tells us almost nothing about how a camera behaves; its own history does
* the scraped data are still needed: weather to rule rain out (insights 1-2), OSM lanes and POIs to test explanations. Most of those tests came out null, and that is a result

## D10 Rain: robustness checks (supporting, not a headline finding because the direction is expected)

OLS on log(1 + vehicles in view), daytime 07-18 h, camera fixed effects, brightness and contrast as visibility controls, SE clustered by weather cell (9 cells). Design 2 compares only cameras in the same hour, so city-wide shocks (the Friday surge, time of day) cannot drive it.

| group                 | design                                                   |   effect_pct |   ci_low |   ci_high |   p_value |    n |
|:----------------------|:---------------------------------------------------------|-------------:|---------:|----------:|----------:|-----:|
| all vehicles          | 1 same camera, hour of day and date                      |       -3.195 |   -4.344 |    -2.047 |     0     | 8140 |
| all vehicles          | 2 only cameras in the same hour (date-hour fixed effect) |       -2.537 |   -5.623 |     0.548 |     0.107 | 8140 |
| cars / vans / pickups | 1 same camera, hour of day and date                      |       -2.003 |   -3.429 |    -0.577 |     0.006 | 8140 |
| cars / vans / pickups | 2 only cameras in the same hour (date-hour fixed effect) |       -1.292 |   -4.679 |     2.095 |     0.455 | 8140 |
| motorcycles           | 1 same camera, hour of day and date                      |       -4.279 |   -5.173 |    -3.386 |     0     | 8140 |
| motorcycles           | 2 only cameras in the same hour (date-hour fixed effect) |       -2.524 |   -4.295 |    -0.752 |     0.005 | 8140 |

**Dose-response** (design 2, all vehicles, vs dry hours)

| rain                |   effect_pct |   ci_low |   ci_high |   p_value |    n |
|:--------------------|-------------:|---------:|----------:|----------:|-----:|
| dry                 |        0     |    0     |     0     |   nan     | 5438 |
| light (0.5-1.5 mm)  |       -3.229 |   -6.506 |     0.048 |     0.053 | 8140 |
| moderate (1.5-3 mm) |       -4.758 |   -9.114 |    -0.402 |     0.032 | 8140 |
| heavy (3+ mm)       |       -6.438 |  -12.206 |    -0.669 |     0.029 | 8140 |

**Major vs minor roads** (design 2)

| group                 | roads                                    |   effect_pct |   ci_low |   ci_high |   p_value |    n |   p_difference |
|:----------------------|:-----------------------------------------|-------------:|---------:|----------:|----------:|-----:|---------------:|
| all vehicles          | minor roads (secondary and smaller)      |       -1.443 |   -5.264 |     2.377 |     0.459 | 8140 |          0.321 |
| all vehicles          | major roads (motorway / trunk / primary) |       -2.985 |   -6.138 |     0.167 |     0.063 | 8140 |          0.321 |
| cars / vans / pickups | minor roads (secondary and smaller)      |       -0.725 |   -5.529 |     4.079 |     0.767 | 8140 |          0.675 |
| cars / vans / pickups | major roads (motorway / trunk / primary) |       -1.524 |   -4.785 |     1.737 |     0.36  | 8140 |          0.675 |
| motorcycles           | minor roads (secondary and smaller)      |        0.967 |   -2.015 |     3.949 |     0.525 | 8140 |          0.006 |
| motorcycles           | major roads (motorway / trunk / primary) |       -3.953 |   -5.841 |    -2.064 |     0     | 8140 |          0.006 |

**Is it the camera seeing worse?**

| check                  |   effect |   p_value |   mean_level |
|:-----------------------|---------:|----------:|-------------:|
| rain -> image bright   |   -0.115 |     0.544 |      117.463 |
| rain -> image contrast |   -0.095 |     0.751 |       46.274 |

## D12 Truck curfew (F5)

Trucks per 100 other vehicles (cars, vans, pickups, motorcycles) in view, daytime. Change in log terms between two time windows with 95% camera-bootstrap ranges. A truck restriction predicts a morning ramp on weekdays and none on the exempt days.

| window                      | day_type               |   log_change |   ci_low |   ci_high |   times |   cameras |
|:----------------------------|:-----------------------|-------------:|---------:|----------:|--------:|----------:|
| morning: 06-08 h to 10-12 h | Mon-Fri                |        0.723 |    0.627 |     0.828 |   2.061 |       100 |
| morning: 06-08 h to 10-12 h | Saturday               |        0.106 |   -0.032 |     0.252 |   1.112 |       100 |
| morning: 06-08 h to 10-12 h | Sunday                 |       -0.293 |   -0.445 |    -0.127 |   0.746 |       100 |
| morning: 06-08 h to 10-12 h | Mon-Fri minus Sunday   |        1.016 |    0.821 |     1.204 | nan     |       100 |
| morning: 06-08 h to 10-12 h | Mon-Fri minus Saturday |        0.616 |    0.433 |     0.789 | nan     |       100 |
| evening: 12-14 h to 17-19 h | Mon-Fri                |       -0.793 |   -0.894 |    -0.702 |   0.453 |       100 |
| evening: 12-14 h to 17-19 h | Saturday               |       -0.511 |   -0.693 |    -0.343 |   0.6   |       100 |
| evening: 12-14 h to 17-19 h | Sunday                 |       -0.426 |   -0.661 |    -0.209 |   0.653 |       100 |
| evening: 12-14 h to 17-19 h | Mon-Fri minus Sunday   |       -0.367 |   -0.611 |    -0.122 | nan     |       100 |
| evening: 12-14 h to 17-19 h | Mon-Fri minus Saturday |       -0.281 |   -0.47  |    -0.069 | nan     |       100 |

| roads                              |   cameras |   weekday_ramp |   weekday_ci_low |   weekday_ci_high |   weekend_ramp |   weekend_ci_low |   weekend_ci_high |   weekday_minus_weekend |   difference_major_minus_smaller |   diff_ci_low |   diff_ci_high |
|:-----------------------------------|----------:|---------------:|-----------------:|------------------:|---------------:|-----------------:|------------------:|------------------------:|---------------------------------:|--------------:|---------------:|
| major roads (OSM primary or above) |        63 |          0.866 |            0.787 |             0.947 |          0.015 |           -0.102 |             0.12  |                   0.851 |                            0.304 |         0.091 |          0.528 |
| smaller roads                      |        37 |          0.399 |            0.305 |             0.511 |         -0.154 |           -0.268 |            -0.006 |                   0.553 |                            0.304 |         0.091 |          0.528 |

## D11 Offices near a camera and the motorcycle weekend drop (F6)

Weekend / Mon-Thu vehicles in view, 09-17 h, per camera, Friday 28 Aug excluded; OSM offices within 300 m. OLS with lanes and road class, SE clustered by district.

| office_group   |   cameras |   motorcycles |   cars |
|:---------------|----------:|--------------:|-------:|
| none           |        30 |         0.769 |  0.97  |
| 1-2            |        41 |         0.663 |  0.915 |
| 3-6            |        16 |         0.673 |  0.902 |
| 7 or more      |        13 |         0.663 |  0.966 |

| outcome                    |   coef_per_log_office |   p_value |   n |
|:---------------------------|----------------------:|----------:|----:|
| motorcycles                |               -0.0683 |    0.0015 | 100 |
| motorcycles, Saturday only |               -0.0406 |    0.0661 | 100 |
| motorcycles, Sunday only   |               -0.0908 |    0.0034 | 100 |
| cars / vans / pickups      |               -0.006  |    0.7269 | 100 |

### Pre-registered place hypotheses (docs/prereg_osm_context.md; Holm over 4)

| id   | hypothesis                                        | expected_sign   |    coef |   p_value | sign_as_expected   |   p_holm | supported   |
|:-----|:--------------------------------------------------|:----------------|--------:|----------:|:-------------------|---------:|:------------|
| H1   | schools near the camera -> bigger morning bump    | +               | -0.0251 |    0.7378 | False              |   0.8599 | False       |
| H2   | malls -> higher weekend traffic                   | +               |  0.0257 |    0.1584 | True               |   0.6338 | False       |
| H3   | a hospital within 500 m -> higher weekend traffic | +               |  0.0321 |    0.2866 | True               |   0.8599 | False       |
| H4   | offices -> lower weekend traffic (all vehicles)   | -               | -0.011  |    0.3978 | True               |   0.8599 | False       |


## S Storyline tables (Insights tab)

* **S1-S2 rush hour = motorcycle rush.** Weekday 07-08 h vs 11-14 h: motorcycles 1.38x, cars 1.00x; motorcycles rise more than cars at 81% of 100 cameras (Wilcoxon p = 2.9e-10). 17 h: motorcycles 1.31x, cars 1.13x (63%, p = 3.1e-03).

| window          | scope      |   cameras |   motorcycles_vs_midday |   cars_vs_midday |   share_cams_moto_above_cars |   wilcoxon_p |
|:----------------|:-----------|----------:|------------------------:|-----------------:|-----------------------------:|-------------:|
| morning 07-08 h | Weekday    |       100 |                   1.381 |            0.996 |                        0.81  |        0     |
| morning 07-08 h | Weekend    |       100 |                   0.844 |            0.619 |                        0.85  |        0     |
| morning 07-08 h | 2026-08-25 |        98 |                   1.26  |            0.9   |                        0.714 |        0     |
| morning 07-08 h | 2026-08-26 |        98 |                   1.407 |            1.084 |                        0.714 |        0     |
| morning 07-08 h | 2026-08-31 |        99 |                   1.488 |            0.991 |                        0.808 |        0     |
| evening 17 h    | Weekday    |       100 |                   1.314 |            1.132 |                        0.63  |        0.003 |
| evening 17 h    | Weekend    |       100 |                   0.824 |            0.919 |                        0.44  |        0.006 |
| evening 17 h    | 2026-08-25 |        97 |                   1.15  |            1.091 |                        0.536 |        0.415 |
| evening 17 h    | 2026-08-26 |        97 |                   1.44  |            1.142 |                        0.67  |        0     |
| evening 17 h    | 2026-08-27 |        99 |                   1.5   |            1.24  |                        0.677 |        0     |
| evening 17 h    | 2026-08-31 |        99 |                   1.104 |            1.095 |                        0.444 |        0.302 |

* **S3 repeatability of the weekend label:** Spearman between Saturday and Sunday weekend ratios = 0.48 (p = 3.2e-07, 100 cameras).
* **S5 zones:** crowded = weekday PCU per lane >= 4.99 (top quartile); transit hotspots (crowded and rail <= 500 m) = 14; walk-campaign zones (walk score top quartile and PM2.5 at or below the median) = 3.

**Does scraped context separate leisure from commuter cameras?** (exploratory)

| variable     |   leisure_median |   commuter_median |   rest_median |   spearman_with_weekend_ratio |   spearman_p |   n_leisure |   n_commuter |
|:-------------|-----------------:|------------------:|--------------:|------------------------------:|-------------:|------------:|-------------:|
| n_notable    |                4 |               1   |             1 |                         0.093 |        0.359 |          15 |            6 |
| n_attraction |                2 |               1   |             1 |                         0.024 |        0.812 |          15 |            6 |
| n_food       |               26 |               7.5 |            12 |                         0.063 |        0.53  |          15 |            6 |
| destinations |               50 |              14.5 |            18 |                         0.083 |        0.41  |          15 |            6 |
| walk_infra_m |            10379 |            7230   |          8140 |                         0.082 |        0.418 |          15 |            6 |
