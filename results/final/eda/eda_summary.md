# Exploratory data analysis

| Item | Value |
|---|---|
| Images | 3,930 |
| Fires | 50 |
| Cameras | 44 |
| Smoke / no smoke | 1,954 / 1,976 (49.7% smoke) |
| Frames per fire (min / median / max) | 43 / 81 / 81 |
| Time-of-day split | midday 2,371, evening 955, morning 442, night 162 |

| Split | Fires | Images | Smoke share |
|---|---|---|---|
| train | 34 | 2,661 | 49.6% |
| val | 8 | 643 | 49.6% |
| test | 8 | 626 | 50.5% |

Average whole-image statistics (no smoke → smoke):

- Mean brightness: 0.419 → 0.417
- Mean colour saturation (low = grey): 0.302 → 0.291
- Edge strength: 0.037 → 0.037

Whole-image averages change by less than 5% when smoke appears: a young plume covers a small part of the frame. That's why the models also use region-by-region (4×4 grid) features.

