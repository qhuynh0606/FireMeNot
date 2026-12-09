# Error analysis: random-forest-tiles (test, threshold 0.456)

| | Count | Share |
|---|---|---|
| Missed smoke (false negatives) | 38 | 12.0% of smoke images |
| False alarms (false positives) | 174 | 75.7% of no-smoke images |

**When the misses happen:**

- 3 of 38 missed-smoke images (8%) are from the first 5 minutes after smoke appears, when the plume is smallest.
- 11 (29%) are 5–15 minutes in.
- 24 are later than 15 minutes.

**Fires with the most errors:**

| Fire | Camera | Frames | Missed smoke | False alarms |
|---|---|---|---|---|
| 20180614_Hope_wc-e-mobo-c | wc-e-mobo-c | 71 | 8 | 27 |
| 20190803_OtaySouth_lp-s-mobo | lp-s-mobo | 69 | 3 | 27 |
| 20240724_GroveFire_tp-w-mobo-c | tp-w-mobo-c | 70 | 3 | 27 |
| 20160718_FIRE_mw-e-mobo-c | mw-e-mobo-c | 71 | 6 | 23 |
| 20161113_FIRE_bm-n-mobo-c | bm-n-mobo-c | 71 | 4 | 24 |
| 20180726_FIRE_so-n-mobo-c | so-n-mobo-c | 71 | 2 | 23 |
| 20190529_94Fire_lp-s-mobo-c | lp-s-mobo-c | 71 | 3 | 16 |
| 20200806_SpringsFire_lp-w-mobo-m | lp-w-mobo-m | 52 | 9 | 7 |

Look at `missed_smoke.png` and `false_alarms.png` to see what these images have in common (faint or distant plumes, haze, clouds, glare, night frames) and describe it in the report.
