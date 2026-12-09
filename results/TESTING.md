# Test suite results

Checked on December 8, 2026 against `main` at commit `dd62800` (the code in the final release).
Run from the repo root with `pytest -rs`.

| Environment | Passed | Skipped | Failed |
|---|---|---|---|
| With PyTorch (Python 3.13, torch 2.15, scikit-learn 1.9) | 90 | 0 | 0 |
| Without PyTorch (only `requirements.txt`, the same setup as the GitHub Actions check) | 85 | 5 | 0 |

`ruff check .` reports no problems.

## Skipped tests (without PyTorch)

All 5 skips are expected. They need PyTorch, which is only in `requirements-cnn.txt`.

| Test | Why it is skipped |
|---|---|
| `tests/test_contracts.py` (2 cases) | `cnn-transfer` needs PyTorch |
| `tests/test_prototype.py:247` | CNN test, needs PyTorch |
| `tests/test_prototype.py:260` | CNN test, needs PyTorch |
| `tests/test_prototype.py:273` | CNN test, needs PyTorch |

With PyTorch installed, all 5 run and pass. They use random weights
(`FIREMENOT_RANDOM_WEIGHTS=1`), so they check that the code runs, not how accurate the model is.

## What the tests do not cover

- `scripts/train_cnn_diff.py` and `src/models/cnn_finetune.py` (the final cnn-diff model)
- `scripts/time_to_detection.py` and `scripts/tc02_hard_negatives.py` (PRs #6 and #8)

These were checked by hand: the cnn-diff scripts ran end to end on demo data and in the Colab
notebook run of December 6. Model accuracy itself is measured by the evaluation scripts, not by
the unit tests. See `results/final/`.
