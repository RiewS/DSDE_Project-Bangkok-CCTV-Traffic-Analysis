# Image quality report

* images: 61,319 from 100 cameras, 2026-08-25 06:00:00 -> 2026-08-31 21:01:19
* usable: 60,221 (98.2%)
* median interval between frames: 10.0 min; outages (> 20 min): 85 totalling 110.2 h
* image sizes: {(246, 205): 33, (348, 261): 608, (352, 288): 60174, (400, 266): 504}

| flag | images |
|---|---|
| decode_error (blocking) | 0 |
| bad_name (blocking) | 0 |
| duplicate_ts (blocking) | 0 |
| placeholder (blocking) | 537 |
| low_contrast (blocking) | 515 |
| frozen (blocking) | 599 |
| too_dark | 0 |
| too_bright | 504 |
| odd_size | 537 |
| outside_hours | 0 |
| night | 10,816 |

## System-wide outages (< 50% of cameras reporting in a 10-min slot)

| start               | end                 |   minutes |   cameras_reporting |
|:--------------------|:--------------------|----------:|--------------------:|
| 2026-08-26 06:30:00 | 2026-08-26 06:40:00 |        10 |                  46 |
| 2026-08-27 06:00:00 | 2026-08-27 07:20:00 |        80 |                   3 |
| 2026-08-27 07:30:00 | 2026-08-27 08:50:00 |        80 |                   3 |

## 10 cameras with the lowest usable share

|   camera_id |   images |   usable_pct |   frozen |   low_contrast |   outages |   outage_hours | location_en                                                                     |
|------------:|---------:|-------------:|---------:|---------------:|----------:|---------------:|:--------------------------------------------------------------------------------|
|         150 |      631 |         79.9 |      123 |              4 |         0 |            0   | Footbridge near Samsenwittayalai School on Rama 6 Road                          |
|         938 |      612 |         83   |       98 |              7 |         2 |            1.9 |                                                                                 |
|         939 |      613 |         83   |       96 |             10 |         2 |            1.9 |                                                                                 |
|         206 |      610 |         83.1 |       95 |              8 |         1 |            0.3 | Footbridge near Soi Narathiwas 20 on Narathiwas Road                            |
|         395 |      614 |         87.5 |       71 |              6 |         1 |            1.5 | Sao Chingcha Intersection                                                       |
|        1804 |      629 |         96   |       18 |              5 |         0 |            0   | On Nut Road                                                                     |
|         432 |      627 |         96.3 |       17 |              6 |         0 |            0   | Pathum Wan  Intersection                                                        |
|         595 |      611 |         98   |        6 |              6 |         1 |            1.5 | Ban Khaek Juncion                                                               |
|         169 |      609 |         98.2 |        0 |             11 |         1 |            1.5 | Footbridge in front of Wat Sao  Hin  Near Soi Wong Sawang 3 on Wong Sawang Road |
|        1132 |      612 |         98.2 |        6 |              5 |         1 |            1.5 | The flyover in front of Wat Suwan                                               |