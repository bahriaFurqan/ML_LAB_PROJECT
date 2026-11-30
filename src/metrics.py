"""Evaluation metrics for the 4-class ordinal problem."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    roc_auc_score,
)

from . import config as C


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """macro-F1 is the primary metric (classes are imbalanced).
    QWK (quadratic weighted kappa) and MAE reward near-miss ordinal predictions.
    """
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
        "mae_classes": mean_absolute_error(y_true, y_pred),
        # share of predictions that are exact or only one VA group away
        "within_one_accuracy": np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= 1),
    }
    if y_proba is not None:
        try:
            m["roc_auc_ovr"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="macro",
                labels=list(range(C.NUM_CLASSES)),
            )
        except ValueError:
            m["roc_auc_ovr"] = float("nan")
    return {k: float(v) for k, v in m.items()}


def report(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, target_names=C.CLASS_NAMES, digits=4)


def format_metrics(m: dict) -> str:
    return "  ".join(f"{k}={v:.4f}" for k, v in m.items())


def permutation_importance(predict_fn, X: np.ndarray, y: np.ndarray, feature_names,
                           n_repeats: int = 5, seed: int = C.SEED) -> dict:
    """Drop in macro-F1 when one feature column is shuffled (model-agnostic)."""
    rng = np.random.default_rng(seed)
    base = f1_score(y, predict_fn(X), average="macro")
    result = {}
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - f1_score(y, predict_fn(Xp), average="macro"))
        result[name] = (float(np.mean(drops)), float(np.std(drops)))
    return result
