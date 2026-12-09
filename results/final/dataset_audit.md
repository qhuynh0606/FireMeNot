# FIgLib Dataset Audit

Dataset folder: `data/figlib`

## Overview
| Item | Value |
|---|---|
| Images | 3,930 |
| Fire events | 50 |
| Cameras | 44 |
| Smoke (label 1) | 49.7% |
| No smoke (label 0) | 50.3% |
| Frames at exactly ignition (offset 0, labeled no smoke) | 41 |
| Early-smoke frames for TC-01 (1–300 s after ignition) | 240 |
| Frames per event (min / median / max) | 43 / 81 / 81 |

## Frames by time of day (TC-04)
| Period | Images |
|---|---|
| morning | 442 |
| midday | 2,371 |
| evening | 955 |
| night | 162 |

## Checks
- ✅ All image files follow the FIgLib naming pattern (0 don't)
- ✅ Every fire event has both smoke and no-smoke frames (0 don't)
- ⏭️ Duplicate check not run (add `--duplicates`)
- ✅ Sampled 200 images; 0 unreadable
  - Original sizes: 3072×2048 (138), 2048×1536 (62)
  - Color modes: {'RGB': 200}

## Splits
| Split | Fire events | Images | Smoke share |
|---|---|---|---|
| train | 34 | 2,661 | 49.6% |
| val | 8 | 643 | 49.6% |
| test | 8 | 626 | 50.5% |

- ✅ No fire event appears in more than one split
- ✅ Every image is in a split (0 aren't)

**Result: PASS**
