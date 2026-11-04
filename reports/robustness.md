# Robustness checks

## 1. PCU weights

The traffic index (`rel_index`) is recomputed with other weights. A peak hour that does not move, and a correlation close to 1 with the base index, mean the conclusions do not depend on the assumed weights.

| weights                                                               |   weekday AM |   weekday PM |   weekend AM |   weekend PM |   corr with base index |   rain effect (% of dry) |   rain p |
|:----------------------------------------------------------------------|-------------:|-------------:|-------------:|-------------:|-----------------------:|-------------------------:|---------:|
| base (car 1, moto 0.33, bus 2, truck 2.5, tuktuk 0.75, songthaew 1.5) |            7 |           17 |           11 |           14 |                 1      |                     -3.5 |        0 |
| motorcycle 0.25 (lower end of Thai highway values)                    |            7 |           17 |           11 |           14 |                 0.9993 |                     -3.4 |        0 |
| motorcycle 0.50 (typical urban upper value)                           |            7 |           17 |           11 |           14 |                 0.9976 |                     -3.7 |        0 |
| bus / truck 1.5                                                       |            7 |           17 |           11 |           14 |                 0.995  |                     -3.6 |        0 |
| bus / truck 3.0 / 3.5                                                 |           11 |           17 |           11 |           14 |                 0.9956 |                     -3.4 |        0 |
| tuktuk / songthaew 1.0 / 1.0                                          |            7 |           17 |           11 |           14 |                 0.9998 |                     -3.5 |        0 |
| every vehicle = 1 (vehicles in view)                                  |            7 |           17 |           11 |           14 |                 0.9608 |                     -4.4 |        0 |

## 2. Peak hour of each day (one week only)

| date       | day   | type    |   morning_peak |   evening_peak |
|:-----------|:------|:--------|---------------:|---------------:|
| 2026-08-25 | Tue   | weekday |             11 |             16 |
| 2026-08-26 | Wed   | weekday |              8 |             17 |
| 2026-08-27 | Thu   | weekday |             11 |             17 |
| 2026-08-28 | Fri   | weekday |             10 |             17 |
| 2026-08-29 | Sat   | weekend |             11 |             14 |
| 2026-08-30 | Sun   | weekend |             11 |             14 |
| 2026-08-31 | Mon   | weekday |              7 |             17 |

* weekday evening peak at 17:00 in 4 of 5 weekdays; weekday morning peak at 11:00 in 2 of 5.