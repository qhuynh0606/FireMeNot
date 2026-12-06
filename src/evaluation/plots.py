"""Charts for PR reviews, the report, and the presentation.

Owner: QA & Evaluation Lead
All functions save a PNG and return its path. They never call plt.show(), so they
work on servers and in CI.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SMOKE_COLOR = "#C8553D"
CLEAR_COLOR = "#3D6FC8"


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusion_matrix(results: dict, title: str, path) -> Path:
    """2×2 confusion matrix from evaluate() output; the missed-smoke cell is highlighted."""
    cells = np.array([[results["tn"], results["fp"]], [results["fn"], results["tp"]]])
    names = [["True negative", "False alarm"], ["MISSED SMOKE", "Smoke caught"]]
    total = max(cells.sum(), 1)

    # correct cells pale grey, false alarm white, missed smoke pale red
    fills = [["#EDEDED", "#FFFFFF"], ["#F6D5CE", "#EDEDED"]]
    fig, ax = plt.subplots(figsize=(5, 4.4))
    for i in range(2):
        for j in range(2):
            missed = (i, j) == (1, 0)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=fills[i][j],
                                       edgecolor="#9A9A9A", linewidth=1))
            ax.text(j, i, f"{names[i][j]}\n{cells[i, j]:,}\n({cells[i, j] / total:.1%})",
                    ha="center", va="center", fontsize=11,
                    color=SMOKE_COLOR if missed else "black",
                    fontweight="bold" if missed else "normal")
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(1.5, -0.5)
    ax.set_xticks([0, 1], ["Predicted\nno smoke", "Predicted\nsmoke"])
    ax.set_yticks([0, 1], ["Actual\nno smoke", "Actual\nsmoke"])
    ax.set_title(title)
    return _save(fig, path)


def plot_roc_curves(curves: dict[str, tuple], path, title: str = "ROC curves") -> Path:
    """curves: {model_name: (y_true, y_prob)}. One line per model, AUC in the legend."""
    from sklearn.metrics import roc_auc_score, roc_curve

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, (y_true, y_prob) in curves.items():
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC {roc_auc_score(y_true, y_prob):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="Random guess")
    ax.set_xlabel("False alarm rate (1 − specificity)")
    ax.set_ylabel("Smoke caught (recall)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    return _save(fig, path)


def plot_model_comparison(rows: dict[str, dict], path, minimum: float = 0.70,
                          title: str = "Model comparison") -> Path:
    """Grouped bars of recall / specificity / accuracy per model, with the QA pass line."""
    metrics = [("recall", "Recall"), ("specificity", "Specificity"), ("accuracy", "Accuracy")]
    colors = [SMOKE_COLOR, CLEAR_COLOR, "#6B6B6B"]
    models = list(rows)
    x = np.arange(len(models))
    width = 0.26

    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(models) + 2), 4.5))
    for k, ((key, label), color) in enumerate(zip(metrics, colors, strict=True)):
        vals = [np.nan_to_num(rows[m].get(key, np.nan)) for m in models]
        bars = ax.bar(x + (k - 1) * width, vals, width, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in vals], fontsize=8, padding=2)
    ax.axhline(minimum, color="black", linestyle="--", linewidth=1, label=f"QA minimum ({minimum:.0%})")
    ax.set_xticks(x, models)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9, frameon=False)
    return _save(fig, path)


def plot_group_recall(by_group: dict[str, dict], path, title: str, overall: float | None = None) -> Path:
    """Recall per group (e.g. per camera or time of day) as horizontal bars."""
    names = [g for g, r in by_group.items() if not np.isnan(r["recall"])]
    vals = [by_group[g]["recall"] for g in names]
    fig, ax = plt.subplots(figsize=(6, max(2.5, 0.35 * len(names) + 1.2)))
    ax.barh(names, vals, color=SMOKE_COLOR)
    if overall is not None:
        ax.axvline(overall, color="black", linestyle="--", linewidth=1, label=f"Overall {overall:.0%}")
        ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Recall (smoke caught)")
    ax.set_title(title)
    ax.invert_yaxis()
    return _save(fig, path)


def plot_sequence_timeline(result, path, title: str | None = None) -> Path:
    """P(smoke) for every frame of one fire, with the ignition moment and the alert marked.

    `result` is a src.app.predict.SequenceResult.
    """
    frames = [f for f in result.frames if not f.get("warmup")]
    if not frames:
        fig, ax = plt.subplots(figsize=(8, 1.5))
        ax.axis("off")
        ax.text(0.5, 0.5, f"{result.fire}: sequence is shorter than the model's warm-up", ha="center")
        return _save(fig, path)
    minutes = np.array([f["offset_s"] for f in frames]) / 60
    probs = np.array([f["confidence"] for f in frames])

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvspan(minutes.min(), 0, color=CLEAR_COLOR, alpha=0.07, label="Before smoke appears")
    ax.axvspan(0, minutes.max(), color=SMOKE_COLOR, alpha=0.07, label="Smoke visible")
    ax.plot(minutes, probs, color="black", linewidth=1.6, marker="o", markersize=3)
    ax.axhline(result.threshold, color="grey", linestyle="--", linewidth=1,
               label=f"Threshold {result.threshold:.2f}")
    if result.alert_offset_s is not None:
        ax.axvline(result.alert_offset_s / 60, color=SMOKE_COLOR, linewidth=2,
                   label=f"Alert at {result.alert_offset_s / 60:+.0f} min")
    ax.set_xlabel("Minutes relative to smoke first appearing")
    ax.set_ylabel("P(smoke)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title or result.fire)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8, frameon=False)
    return _save(fig, path)
