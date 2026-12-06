"""End-to-end checks for QA's scripts and plots on a tiny fake FIgLib dataset."""

import csv

import numpy as np
import pytest

from scripts import audit_dataset, compare_models, evaluate_model
from src.evaluation.metrics import evaluate, evaluate_by_group
from src.evaluation.plots import (
    plot_confusion_matrix,
    plot_group_recall,
    plot_model_comparison,
    plot_roc_curves,
)


def test_evaluate_by_group():
    out = evaluate_by_group([1, 1, 0, 0], [1, 0, 0, 1], ["a", "a", "b", "b"])
    assert out["a"]["recall"] == pytest.approx(0.5)
    assert out["b"]["specificity"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        evaluate_by_group([1], [1, 0], ["a"])


def test_plots_write_files(tmp_path):
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.1, 0.4, 0.8, 0.35, 0.9, 0.2])
    r = evaluate(y, y_prob=p)
    paths = [
        plot_confusion_matrix(r, "demo", tmp_path / "cm.png"),
        plot_roc_curves({"demo": (y, p)}, tmp_path / "roc.png"),
        plot_model_comparison({"a": r, "b": r}, tmp_path / "cmp.png"),
        plot_group_recall({"x": r, "y": r}, tmp_path / "grp.png", "demo", 0.6),
    ]
    for path in paths:
        assert path.exists() and path.stat().st_size > 1000


def test_audit_runs(fake_figlib, tmp_path):
    report = tmp_path / "audit.md"
    code = audit_dataset.main(["--data", str(fake_figlib), "--report", str(report),
                               "--index-out", str(tmp_path / "idx.csv"),
                               "--duplicates", "--check-images", "5"])
    text = report.read_text(encoding="utf-8")
    assert code == 0, text
    assert "| Images | 80 |" in text
    assert "| Fire events | 10 |" in text
    assert "No duplicate images" in text


def test_audit_flags_duplicates(fake_figlib, tmp_path):
    src = next(fake_figlib.rglob("*.jpg"))
    copy_dir = fake_figlib / "20200101_FIRE_dup-cam"
    copy_dir.mkdir()
    (copy_dir / src.name).write_bytes(src.read_bytes())
    code = audit_dataset.main(["--data", str(fake_figlib), "--report", str(tmp_path / "a.md"),
                               "--index-out", str(tmp_path / "idx.csv"), "--duplicates"])
    assert code == 2


def test_evaluate_model_with_real_pipeline(fake_figlib, tmp_path):
    """The Dataset lead's pipeline is implemented now, so no stand-ins are needed."""
    evaluate_model.main(["--data", str(fake_figlib), "--model", "logistic-regression",
                         "--out", str(tmp_path), "--index", ""])
    log = list(csv.DictReader((tmp_path / "metrics.csv").open()))
    assert log[0]["model"] == "logistic-regression"
    assert "STAND-INS" not in log[0]["notes"]


def test_evaluate_model_with_stand_ins(fake_figlib, tmp_path):
    results = evaluate_model.main(["--data", str(fake_figlib), "--model", "majority-baseline",
                                   "--stand-ins", "--out", str(tmp_path), "--index", ""])
    assert results is None  # main() returns nothing; check the files instead
    out = tmp_path / "majority-baseline_val"
    for name in ("report.md", "predictions.csv", "roc.png", "confusion_t0.50.png"):
        assert (out / name).exists(), name
    log = list(csv.DictReader((tmp_path / "metrics.csv").open()))
    assert log[0]["model"] == "majority-baseline" and log[0]["split"] == "val"
    assert "STAND-INS" in log[0]["notes"]
    assert "TC-01" in (out / "report.md").read_text(encoding="utf-8")


def test_evaluate_predictions_file_and_compare(fake_figlib, tmp_path):
    # Make a "CNN trained elsewhere" predictions file for the val split
    evaluate_model.main(["--data", str(fake_figlib), "--model", "majority-baseline",
                         "--stand-ins", "--out", str(tmp_path), "--index", ""])
    val_rows = list(csv.DictReader((tmp_path / "majority-baseline_val" / "predictions.csv").open()))
    preds = tmp_path / "cnn_val.csv"
    with preds.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "prob"])
        for r in val_rows:
            w.writerow([r["path"], 0.9 if r["label"] == "1" else 0.1])

    evaluate_model.main(["--data", str(fake_figlib), "--predictions", str(preds), "--name", "cnn-transfer",
                         "--stand-ins", "--out", str(tmp_path), "--index", "", "--tune-recall", "0.9"])
    report = (tmp_path / "cnn-transfer_val" / "report.md").read_text(encoding="utf-8")
    assert "100.0%" in report

    assert compare_models.main(["--split", "val", "--results", str(tmp_path)]) == 0
    cmp = (tmp_path / "comparison_val" / "comparison.md").read_text(encoding="utf-8")
    assert "cnn-transfer" in cmp and "majority-baseline" in cmp
    assert (tmp_path / "comparison_val" / "model_comparison.png").exists()


def test_predictions_from_wrong_split_rejected(fake_figlib, tmp_path):
    from src.preprocessing.index import build_index

    records, _ = build_index(fake_figlib)
    from src.preprocessing.pipeline import make_splits

    train_events = set(make_splits([r.event_id for r in records])["train"])
    preds = tmp_path / "bad.csv"
    with preds.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "prob"])
        for r in records:
            if r.event_id in train_events:
                w.writerow([r.path, 0.5])
    with pytest.raises(SystemExit, match="not in this split"):
        evaluate_model.main(["--data", str(fake_figlib), "--predictions", str(preds),
                             "--stand-ins", "--out", str(tmp_path), "--index", ""])


def test_test_split_guarded(fake_figlib, tmp_path):
    with pytest.raises(SystemExit):
        evaluate_model.main(["--data", str(fake_figlib), "--model", "majority-baseline",
                             "--split", "test", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        evaluate_model.main(["--data", str(fake_figlib), "--model", "majority-baseline",
                             "--split", "test", "--final", "--stand-ins", "--out", str(tmp_path)])
