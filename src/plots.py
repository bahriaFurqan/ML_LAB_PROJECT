"""Reusable report figures (matplotlib). Every function saves a PNG if `path` is given."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from . import config as C

TEXT = "#1f1f1e"
MUTED = "#6b6a64"
GRID = "#e4e3de"


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "legend.frameon": False,
        "font.size": 10,
    })


def _save(fig, path):
    if path is not None:
        fig.savefig(path)


def plot_confusion(y_true, y_pred, title="Confusion matrix", path=None, normalize=True):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(C.NUM_CLASSES)))
    shown = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.grid(False)
    for i in range(C.NUM_CLASSES):
        for j in range(C.NUM_CLASSES):
            txt = f"{shown[i, j]:.2f}\n({cm[i, j]})" if normalize else f"{cm[i, j]}"
            color = "white" if shown[i, j] > (0.5 if normalize else shown.max() / 2) else TEXT
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color=color)
    ax.set_xticks(range(C.NUM_CLASSES), C.CLASS_NAMES)
    ax.set_yticks(range(C.NUM_CLASSES), C.CLASS_NAMES)
    ax.set_xlabel("Predicted VA group")
    ax.set_ylabel("True VA group")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="Row-normalised recall" if normalize else "Count")
    _save(fig, path)
    return fig


def plot_roc(y_true, y_proba, title="ROC curves (one-vs-rest)", path=None):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for k, name in enumerate(C.CLASS_NAMES):
        fpr, tpr, _ = roc_curve((y_true == k).astype(int), y_proba[:, k])
        ax.plot(fpr, tpr, lw=2, color=C.SERIES_COLORS[k], label=f"{name}  (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=MUTED, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    _save(fig, path)
    return fig


def plot_pr(y_true, y_proba, title="Precision-recall curves (one-vs-rest)", path=None):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for k, name in enumerate(C.CLASS_NAMES):
        p, r, _ = precision_recall_curve((y_true == k).astype(int), y_proba[:, k])
        ax.plot(r, p, lw=2, color=C.SERIES_COLORS[k], label=f"{name}  (AP {auc(r, p):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right")
    _save(fig, path)
    return fig


def plot_history(history: dict, best_epoch: int | None = None, path=None):
    ep = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].plot(ep, history["train_loss"], lw=2, color=C.SERIES_COLORS[0], label="Train")
    axes[0].plot(ep, history["val_loss"], lw=2, color=C.SERIES_COLORS[1], label="Validation")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(ep, history["val_macro_f1"], lw=2, color=C.SERIES_COLORS[0], label="Macro-F1")
    axes[1].plot(ep, history["val_qwk"], lw=2, color=C.SERIES_COLORS[1], label="QWK")
    axes[1].set_title("Validation metrics")
    axes[1].legend()
    axes[2].plot(ep, history["lr"], lw=2, color=C.SERIES_COLORS[0])
    axes[2].set_title("Learning rate (OneCycle)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        if best_epoch:
            ax.axvline(best_epoch, ls="--", lw=1, color=MUTED)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_model_comparison(df, metrics=("macro_f1", "qwk", "balanced_accuracy"),
                          title="Model comparison (test set)", path=None):
    """df: one row per model, index = model name, columns include `metrics`."""
    n_models, n_metrics = len(df), len(metrics)
    width = 0.8 / n_metrics
    x = np.arange(n_models)
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * n_models + 2), 4.4))
    for i, m in enumerate(metrics):
        bars = ax.bar(x + (i - (n_metrics - 1) / 2) * width, df[m].values, width * 0.92,
                      color=C.SERIES_COLORS[i], label=m)
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2, color=MUTED)
    ax.set_xticks(x, df.index, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(ncol=n_metrics, loc="upper left")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_importance(imp: dict, title="Permutation importance (drop in macro-F1)", path=None, top=20):
    items = sorted(imp.items(), key=lambda kv: kv[1][0])[-top:]
    names = [k for k, _ in items]
    means = [v[0] for _, v in items]
    stds = [v[1] for _, v in items]
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(items) + 1.2))
    ax.barh(names, means, xerr=stds, color=C.SERIES_COLORS[0], height=0.7,
            error_kw=dict(ecolor=MUTED, lw=1))
    ax.set_xlabel("Mean drop in macro-F1")
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_error_distance(y_true, y_pred, title="Ordinal error distance", path=None):
    d = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    counts = np.bincount(d, minlength=C.NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    bars = ax.bar(range(C.NUM_CLASSES), counts / counts.sum(), color=C.SERIES_COLORS[0], width=0.6)
    ax.bar_label(bars, labels=[f"{c / counts.sum():.1%}" for c in counts], fontsize=8.5, color=MUTED)
    ax.set_xticks(range(C.NUM_CLASSES), ["exact", "1 class off", "2 classes off", "3 classes off"])
    ax.set_ylabel("Share of test samples")
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, path)
    return fig
